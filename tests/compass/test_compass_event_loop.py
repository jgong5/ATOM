# SPDX-License-Identifier: MIT
"""`CompassEventLoop` against the co-hosted clock authority.

Three LPs as in a one-engine run. The frontend is the loop under test; the
engine waits in NER(+inf), and so does the traffic LP unless a test drives it.
The daemon timers are the real ones: the API server's metrics refresh loop,
and uvicorn's server tick and keep-alive timeout.
"""

import asyncio
import contextlib
import errno
import http.client
import importlib.util
import json
import logging
import math
import os
import queue
import signal
import socket
import threading
import time
import uuid
import warnings
from types import SimpleNamespace

import fastapi
import pytest
import uvicorn

from atom.compass import carriers, clock_transport
from atom.compass.clock import (
    NER,
    ClockAuthority,
    LpId,
    prefill_decode_table,
    single_engine_table,
)
from atom.entrypoints.openai import api_server
from atom.utils import clock
from atom.utils.clock import LPRuntime
from atom.utils.compass_loop import (
    INTAKE_ORDER_ENV,
    CompassEventLoop,
    CompassSelector,
    HttpChannel,
    Station,
    charge,
    intake_order,
    wrap_decode,
    wrap_encode,
)

TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)
TRAFFIC, FRONTEND, ENGINE = LpId("traffic"), LpId("frontend"), LpId("engine")
HTTP = "traffic->frontend:http"
INF = math.inf


class _Watched:
    """The frontend's connection: each request, each grant, and each NER sent
    while a released request was unread."""

    def __init__(self, conn) -> None:
        self.conn, self.sent, self.grants, self.unread = conn, [], [], []
        self.rt = None

    def send(self, msg) -> None:
        if self.rt.inline_pending():
            self.unread.append(msg)
        self.sent.append(msg)
        if len(self.sent) > 1000:
            raise RuntimeError("1000 time requests: a timer keeps the run alive")
        self.conn.send(msg)

    def recv(self):
        g, released = self.conn.recv()
        self.grants.append(g)
        return g, released


@pytest.fixture
def run(monkeypatch):
    endpoint = f"inproc:test-compass-loop-{uuid.uuid4().hex}"
    server = clock_transport.serve(ClockAuthority(TABLE), endpoint)
    clock_transport.connect(ENGINE, endpoint).send((NER, INF, [], INF))
    conn = _Watched(clock_transport.connect(FRONTEND, endpoint))
    conn.rt = rt = LPRuntime(FRONTEND, TABLE, conn)
    rt.start_run()
    clock.install(rt)
    # Every loop the test builds, uvicorn's included, is stopped after 20 wall
    # seconds, and the test fails: a loop that never stops cannot hang it.
    loops, fired, init = [], [], CompassEventLoop.__init__

    def tracked(self):
        init(self)
        loops.append(self)

    def stop_all():
        fired.append(True)
        for loop in loops:
            if not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)

    monkeypatch.setattr(CompassEventLoop, "__init__", tracked)
    guard = threading.Timer(20, stop_all)
    guard.start()
    try:
        yield SimpleNamespace(rt=rt, conn=conn, endpoint=endpoint)
    finally:
        guard.cancel()
        clock.install(None)
        server.close()
    assert not fired, "a loop ran 20 wall seconds without stopping"


def _idle_traffic(run) -> None:
    clock_transport.connect(TRAFFIC, run.endpoint).send((NER, INF, [], INF))


def _until(cond) -> None:
    deadline = time.monotonic() + 10
    while not cond():
        assert time.monotonic() < deadline, "not reached in 10 wall seconds"
        time.sleep(0.001)


def _traffic(run, stamps: queue.Queue, before_ner, n=1) -> threading.Thread:
    """The traffic LP: stamps `n` requests at 0, then `before_ner()`, then idles."""

    def body():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for _ in range(n):
            stamps.put(rt.stamp_send(HTTP))
        before_ner()
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=body, name="traffic", daemon=True)
    thread.start()
    return thread


def _stamp(scope):
    """Stands in for the request carrier: ``x-test-stamp: <arrival> <seq>``."""
    for name, value in scope["headers"]:
        if name == b"x-test-stamp":
            arrival, seq = value.split()
            return float(arrival), int(seq)
    return None


async def _no_body():
    """An ASGI ``receive`` for a request with an empty body."""
    return {"type": "http.request", "body": b"", "more_body": False}


def test_a_60_second_sleep_ends_at_lp_60_with_no_wall_wait(run):
    _idle_traffic(run)
    loop = CompassEventLoop()
    wall = time.monotonic()
    loop.run_until_complete(asyncio.sleep(60))
    wall, lp = time.monotonic() - wall, loop.time()
    loop.run_forever()  # nothing is left: the finish grants +inf and the loop stops
    loop.close()
    print(f"\n  asyncio.sleep(60): {lp} LP seconds in {wall:.4f} wall seconds")
    assert lp == 60.0 and wall < 5.0
    assert run.conn.sent == [(NER, 60.0, [], INF), (NER, INF, [], INF)]
    assert run.rt.now == INF


def test_the_metrics_refresh_is_a_daemon_and_the_finish_stops_the_loop(run):
    _idle_traffic(run)
    refreshed, late = [], []

    async def refresh():
        loop = asyncio.get_running_loop()
        refreshed.append(loop.time())
        # A plain callback, a daemon because the periodic job schedules it.
        loop.call_later(4, lambda: late.append(loop.time()))

    async def serve():
        asyncio.create_task(api_server._periodic(5, refresh))
        await asyncio.sleep(12)  # the last essential timer
        await asyncio.Event().wait()  # serves until stopped, as uvicorn does

    # asyncio.run, as uvicorn calls it: a stop ends the main task early.
    with pytest.raises(RuntimeError, match="Event loop stopped before Future"):
        asyncio.run(serve(), loop_factory=CompassEventLoop)
    # The timers due at 14 and 15 never run, not even at +inf.
    assert refreshed == [5.0, 10.0] and late == [9.0]
    assert run.conn.sent == [
        (NER, 12.0, [], 5.0),
        (NER, 12.0, [], 9.0),
        (NER, 12.0, [], 10.0),
        (NER, 12.0, [], 14.0),
        (NER, INF, [], 14.0),
    ]
    assert run.conn.grants == [5.0, 9.0, 10.0, 12.0, INF]


def test_no_time_is_asked_while_a_station_job_is_open(run):
    _idle_traffic(run)
    loop = CompassEventLoop()

    async def go():
        later = asyncio.ensure_future(asyncio.sleep(1))  # a timer to jump to

        def do_preprocess():
            time.sleep(0.2)  # open across the loop's next select

        await loop.run_in_executor(None, do_preprocess)
        done = loop.time()
        await later
        return done

    assert loop.run_until_complete(go()) == 0.0
    assert len(loop.executor.station.jobs) == 1  # the default executor's station
    loop.run_forever()
    loop.close()


def test_closing_the_loop_before_the_finish_is_refused(run):
    _idle_traffic(run)
    loop = CompassEventLoop()
    loop.run_until_complete(asyncio.sleep(1))
    with pytest.raises(RuntimeError, match=r"before the \+inf grant"):
        loop.close()


def test_a_request_released_before_it_is_read_is_handed_over_at_its_arrival(run):
    stamps, handled, got = queue.Queue(), [], {}

    async def app(scope, receive, send):
        handled.append(asyncio.get_running_loop().time())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    server = uvicorn.Server(
        uvicorn.Config(
            HttpChannel(app, _stamp),
            host="127.0.0.1",
            port=0,
            loop="atom.utils.compass_loop:CompassEventLoop",
            lifespan="off",
            log_level="warning",
        )
    )
    traffic = _traffic(run, stamps, before_ner=lambda: None)
    arrival, seq = stamps.get(timeout=10)

    def released():
        with run.rt.lock:
            return run.rt.is_released(HTTP, seq)

    def client():
        _until(lambda: server.started and released())
        port = server.servers[0].sockets[0].getsockname()[1]
        got["conn"] = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        got["conn"].request("GET", "/", headers={"x-test-stamp": f"{arrival!r} {seq}"})
        # The connection stays open, so its keep-alive timer stays set.
        got["body"] = got["conn"].getresponse().read()

    thread = threading.Thread(target=client, name="client", daemon=True)
    thread.start()
    try:
        server.run()  # the finish ends it with nothing pending
    finally:
        thread.join(10)
        traffic.join(10)
        if "conn" in got:
            got["conn"].close()
    assert got["body"] == b"ok" and handled == [arrival]
    assert run.conn.unread == []
    # The server tick and the keep-alive timeout never move the clock.
    assert max(g for g in run.conn.grants if g < INF) == arrival
    assert run.conn.grants[-1] == INF


def test_an_unstamped_generation_request_in_the_run_is_refused_naming_its_endpoint(
    run,
):
    """While a stamped completion is released and unread, an unstamped one and
    an unstamped ``/health`` arrive. The completion is answered 400 by name and
    reaches no app; ``/health`` and the stamped completion are served."""
    stamps, served, got = queue.Queue(), [], {}

    async def app(scope, receive, send):
        served.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    server = uvicorn.Server(
        uvicorn.Config(
            HttpChannel(app, api_server._tracestate_stamp),
            host="127.0.0.1",
            port=0,
            loop="atom.utils.compass_loop:CompassEventLoop",
            lifespan="off",
            log_level="warning",
        )
    )
    traffic = _traffic(run, stamps, before_ner=lambda: None)
    arrival, seq = stamps.get(timeout=10)

    def released():
        with run.rt.lock:
            return run.rt.is_released(HTTP, seq)

    def ask(method, path, headers):
        port = server.servers[0].sockets[0].getsockname()[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(
                method, path, body=b"{}" if method == "POST" else None, headers=headers
            )
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def client():
        _until(lambda: server.started and released())
        got["unstamped"] = ask("POST", "/v1/completions", {})
        got["health"] = ask("GET", "/health", {})
        stamp = carriers.tracestate_with(None, arrival, seq)
        got["stamped"] = ask("POST", "/v1/completions", {"tracestate": stamp})

    thread = threading.Thread(target=client, name="client", daemon=True)
    thread.start()
    try:
        server.run()  # the finish ends it once the stamped request is served
    finally:
        thread.join(10)
        traffic.join(10)
    assert served == ["/health", "/v1/completions"]
    assert run.rt.refusals == ["http:unstamped POST /v1/completions"]
    assert got["health"] == got["stamped"] == (200, b"ok")
    status, body = got["unstamped"]
    message = json.loads(body)["error"]["message"]
    assert status == 400 and "POST /v1/completions carries no Compass stamp" in message
    assert "traffic LP" in message


def test_the_finish_shuts_uvicorn_down_with_no_error_and_no_join_warning(
    run, caplog, monkeypatch
):
    _idle_traffic(run)
    # An earlier server may have left uvicorn's log config: no propagation, WARNING.
    monkeypatch.setattr(logging.getLogger("uvicorn"), "propagate", True)
    server = uvicorn.Server(
        uvicorn.Config(
            fastapi.FastAPI(),
            host="127.0.0.1",
            port=0,
            loop="atom.utils.compass_loop:CompassEventLoop",
            lifespan="on",
            log_config=None,
        )
    )
    with (
        caplog.at_level(logging.INFO, "uvicorn.error"),
        warnings.catch_warnings(record=True) as warned,
    ):
        warnings.simplefilter("always")
        try:
            server.run()
            stopped = None
        except RuntimeError as e:  # the loop stopped with uvicorn's task pending
            stopped = str(e)
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    joins = [str(w.message) for w in warned if w.category is RuntimeWarning]
    assert (stopped, errors, joins) == (None, [], [])
    assert run.rt.now == INF and "Application shutdown complete." in caplog.messages


def test_the_api_server_s_lifespan_starts_and_stops_inside_the_run(
    run, caplog, monkeypatch
):
    """ATOM's lifespan hands tracing's setup and flush to a thread as the server
    starts and as it leaves; the loop is in its run by then, so both are station
    jobs, and the server starts, reaches the finish and shuts down."""
    _idle_traffic(run)
    monkeypatch.setattr(logging.getLogger("uvicorn"), "propagate", True)
    # The process-wide collector settings startup makes, kept out of the test run.
    for name in (
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "freeze_gc_heap",
        "arm_reclaim_watch",
    ):
        monkeypatch.setattr(api_server, name, lambda *_: None)
    server = uvicorn.Server(
        uvicorn.Config(
            fastapi.FastAPI(lifespan=api_server.lifespan),
            host="127.0.0.1",
            port=0,
            loop="atom.utils.compass_loop:CompassEventLoop",
            lifespan="on",
            log_config=None,
        )
    )
    with caplog.at_level(logging.INFO, "uvicorn.error"):
        try:
            server.run()
            stopped = None
        except RuntimeError as e:
            stopped = str(e)
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert (stopped, errors) == (None, [])
    assert "Application startup complete." in caplog.messages
    assert run.rt.now == INF and "Application shutdown complete." in caplog.messages


def test_a_request_read_before_its_release_is_held_until_it(run):
    stamps, handled = queue.Queue(), []
    traffic = _traffic(
        run, stamps, before_ner=lambda: _until(lambda: run.rt.arrived[HTTP])
    )
    arrival, seq = stamps.get(timeout=10)

    async def app(scope, receive, send):
        handled.append(asyncio.get_running_loop().time())

    scope = {
        "type": "http",
        "headers": [(b"x-test-stamp", f"{arrival!r} {seq}".encode())],
    }
    loop = CompassEventLoop()
    try:
        loop.run_until_complete(HttpChannel(app, _stamp)(scope, _no_body, None))
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    assert handled == [arrival]
    assert run.conn.grants == [arrival, INF] and run.conn.unread == []


@pytest.mark.parametrize("done", [True, False], ids=["done", "no-done"])
def test_the_done_event_ends_the_response_and_the_app_s_later_sends_are_dropped(
    run, done
):
    """The client returns a request at its body's end, which the traffic LP
    holds its clock for once the ``[DONE]`` is released: the body message that
    ends in ``[DONE]`` ends the body, whatever the app sends after it. A stream
    with no ``[DONE]`` ends where the app ends it."""
    stamps, wire, finished = queue.Queue(), [], []

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        stamps.put(rt.stamp_send(HTTP))
        _until(lambda: run.rt.arrived[HTTP])
        while rt.next_event(INF) < INF:  # the stream's events reach it
            pass
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    arrival, seq = stamps.get(timeout=10)
    last = b"data: [DONE]\n\n" if done else b'data: {"end": 1}\n\n'

    async def app(scope, receive, send):
        await receive()
        sse = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": sse})
        for body, more in ((b"data: {}\n\n", True), (last, True), (b"", False)):
            await send({"type": "http.response.body", "body": body, "more_body": more})
        finished.append(True)

    async def send(message):
        wire.append(message)

    scope = {
        "type": "http",
        "headers": [(b"x-test-stamp", f"{arrival!r} {seq}".encode())],
    }
    loop = CompassEventLoop()
    try:
        loop.run_until_complete(HttpChannel(app, _stamp)(scope, _no_body, send))
        loop.run_forever()
    finally:
        thread.join(10)
    loop.close()
    assert finished == [True]
    bodies = [(m["body"], m["more_body"]) for m in wire[1:]]
    stamped = [carriers.sse_stamp(b.decode().partition("\n")[0]) for b, _ in bodies]
    assert all(s is not None for s in stamped[:2])
    assert [b.partition(b"\n")[2] for b, _ in bodies[:2]] == [b"data: {}\n\n", last]
    # The app's own end, an empty body, goes out only with no [DONE] before it.
    ends = [True, False] if done else [True, True, False]
    assert [more for _, more in bodies] == ends


def test_a_body_that_arrives_after_the_next_timer_is_handed_on_at_its_release(run):
    stamps, handled = queue.Queue(), []
    traffic = _traffic(
        run, stamps, before_ner=lambda: _until(lambda: run.rt.arrived[HTTP])
    )
    arrival, seq = stamps.get(timeout=10)
    loop = CompassEventLoop()
    rest = loop.create_future()  # the body's last part, sent late
    parts = [
        {"type": "http.request", "body": b"a", "more_body": True},
        {"type": "http.request", "body": b"b", "more_body": False},
    ]

    async def receive():
        if len(parts) == 1:
            await rest
        return parts.pop(0) if parts else {"type": "http.disconnect"}

    async def app(scope, receive, send):
        got = [await receive()]
        while got[-1]["more_body"]:
            got.append(await receive())
        handled.append((loop.time(), b"".join(m["body"] for m in got)))

    def deliver():
        # The rest of the body comes once the clock passes the arrival, or
        # after 0.3 wall seconds with the clock standing at it.
        def released():
            with run.rt.lock:
                return run.rt.is_released(HTTP, seq)

        _until(released)
        end = time.monotonic() + 0.3
        while run.rt.now <= arrival and time.monotonic() < end:
            time.sleep(0.001)
        loop.call_soon_threadsafe(rest.set_result, None)

    async def go():
        async def tick():  # the frontend's next timers, as its 0.1 s tick
            while not handled:
                await asyncio.sleep(0.1)

        ticker = asyncio.ensure_future(tick())
        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", f"{arrival!r} {seq}".encode())],
        }
        await HttpChannel(app, _stamp)(scope, receive, None)
        await ticker

    thread = threading.Thread(target=deliver, name="body", daemon=True)
    thread.start()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(10)
        traffic.join(10)
    loop.close()
    assert handled == [(arrival, b"ab")]
    assert run.conn.unread == []


def test_requests_with_one_arrival_are_handed_over_in_seq_order(run):
    stamps, handled = queue.Queue(), []
    traffic = _traffic(run, stamps, before_ner=lambda: None, n=2)
    (arrival, _), (again, _) = stamps.get(timeout=10), stamps.get(timeout=10)
    assert arrival == again

    async def app(scope, receive, send):
        handled.append(_stamp(scope)[1])

    def read(seq):
        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", b"%r %d" % (arrival, seq))],
        }
        return HttpChannel(app, _stamp)(scope, _no_body, None)

    async def go():
        await asyncio.sleep(arrival)  # both are released, neither is read yet
        first = asyncio.ensure_future(read(1))
        for _ in range(3):  # the loop selects with seq 0 still unread
            await asyncio.sleep(0)
        await asyncio.gather(first, read(0))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    assert handled == [0, 1]
    assert run.conn.grants == [arrival, INF] and run.conn.unread == []


def test_requests_with_one_arrival_reach_the_app_in_seq_order_whatever_body_ends_first(
    run,
):
    stamps, entered = queue.Queue(), []
    traffic = _traffic(run, stamps, before_ner=lambda: None, n=2)
    (arrival, _), (again, _) = stamps.get(timeout=10), stamps.get(timeout=10)
    assert arrival == again

    async def app(scope, receive, send):
        entered.append(_stamp(scope)[1])

    def read(seq):
        async def receive():  # seq 0's body takes more socket reads than seq 1's
            for _ in range(3 if seq == 0 else 0):
                await asyncio.sleep(0)
            return {"type": "http.request", "body": b"x", "more_body": False}

        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", b"%r %d" % (arrival, seq))],
        }
        return HttpChannel(app, _stamp)(scope, receive, None)

    async def go():
        await asyncio.sleep(arrival)
        await asyncio.gather(read(0), read(1))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    print(f"\n  app entered in seq order {entered}")
    assert entered == [0, 1]
    assert run.conn.grants == [arrival, INF] and run.conn.unread == []


@pytest.mark.parametrize("order", [1, -1], ids=["entry-last", "entry-first"])
def test_a_stamp_split_over_two_tracestate_lines_holds_the_served_app(
    run, monkeypatch, order
):
    stamps, handled = queue.Queue(), []
    traffic = _traffic(
        run, stamps, before_ner=lambda: _until(lambda: run.rt.arrived[HTTP])
    )
    arrival, seq = stamps.get(timeout=10)

    async def app(scope, receive, send):
        handled.append(asyncio.get_running_loop().time())

    monkeypatch.setattr(api_server, "app", app)
    lines = [b"vendor=x", carriers.tracestate_with(None, arrival, seq).encode()]
    scope = {"type": "http", "headers": [(b"tracestate", v) for v in lines[::order]]}
    loop = CompassEventLoop()
    try:
        loop.run_until_complete(api_server._served_app()(scope, _no_body, None))
        assert handled == [arrival]
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    assert run.conn.grants == [arrival, INF] and run.conn.unread == []


def test_compass_off_keeps_uvloop_and_on_names_a_loop_uvicorn_builds(run):
    clock.install(None)
    off = "uvloop" if importlib.util.find_spec("uvloop") else "auto"
    assert api_server._loop_impl() == off
    assert api_server._served_app() is api_server.app
    clock.install(run.rt)
    config = uvicorn.Config(lambda *_: None, loop=api_server._loop_impl())
    assert config.get_loop_factory() is CompassEventLoop


def test_select_returns_nothing_only_once_its_timeout_has_passed_on_the_lp_clock(
    run, monkeypatch
):
    _idle_traffic(run)
    calls, select = [], CompassSelector.select

    def recorded(self, timeout=None):
        t0 = self.loop.time()
        got = select(self, timeout)
        calls.append((t0, timeout, got, self.loop.time()))
        return got

    monkeypatch.setattr(CompassSelector, "select", recorded)
    loop = CompassEventLoop()

    async def go():
        later = asyncio.ensure_future(asyncio.sleep(1))

        def do_preprocess():
            time.sleep(0.2)  # open across the loop's next select

        await loop.run_in_executor(None, do_preprocess)
        await later

    loop.run_until_complete(go())
    loop.run_forever()
    loop.close()
    early = [
        c for c in calls if not c[2] and c[3] < c[0] + (INF if c[1] is None else c[1])
    ]
    assert calls and early == []


def test_a_stall_warns_once_across_diag_s_periods_and_unrelated_fd_events(run, caplog):
    _idle_traffic(run)
    run.rt.diag_s = 0.05
    loop = CompassEventLoop()
    stop = threading.Event()

    def poke():  # an unrelated fd event every 10 ms: a self-pipe write
        while not stop.wait(0.01):
            loop.call_soon_threadsafe(lambda: None)

    async def go():
        def do_preprocess():
            time.sleep(0.5)  # open for ten diag_s periods

        poker = threading.Thread(target=poke, daemon=True)
        poker.start()
        try:
            await loop.run_in_executor(None, do_preprocess)
        finally:
            stop.set()
            poker.join()

    with caplog.at_level(logging.WARNING, logger="atom"):
        loop.run_until_complete(go())
    loop.run_forever()
    loop.close()
    warned = [
        r.getMessage() for r in caplog.records if "still waiting" in r.getMessage()
    ]
    assert len(warned) == 1 and "station job 0 is open" in warned[0]


def test_http_channel_refuses_a_plain_asyncio_loop():
    scope = {"type": "http", "headers": [(b"x-test-stamp", b"0.5 0")]}
    with pytest.raises(TypeError, match="on a CompassEventLoop, not on"):
        asyncio.run(HttpChannel(None, _stamp)(scope, None, None))


CONTROL = "frontend->engine:control#dp0"


def _frontend_on_tcp(monkeypatch, poke, main):
    """Runs `main(loop)` on a frontend whose clock connection is tcp, so its
    loop serves its sockets while its next-event request is out.

    The frontend has an essential timer at 1. Traffic idles from the start; the
    engine joins only once `poke(loop)`, called while the frontend's request is
    out, has returned, so no grant reaches the frontend before then. Returns
    the frontend's runtime, the engine's control releases, and the loop's LP
    time at the finish.
    """
    authority = clock_transport.serve(ClockAuthority(TABLE), "tcp://127.0.0.1:0")
    # Kept referenced: a dropped connection closes its socket, ending the run.
    traffic = clock_transport.connect(TRAFFIC, authority.endpoint)
    traffic.send((NER, INF, [], INF))
    engine = clock_transport.connect(ENGINE, authority.endpoint)
    rt = LPRuntime(
        FRONTEND, TABLE, clock_transport.connect(FRONTEND, authority.endpoint)
    )
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    loop = CompassEventLoop()
    loop.call_at(1.0, lambda: None)
    released = []

    def engine_lp():
        _until(lambda: rt.asked)
        poke(loop)
        g = None
        while g != INF:
            engine.send((NER, INF, [], INF))
            g, got = engine.recv()
            released.extend(got[CONTROL])

    thread = threading.Thread(target=engine_lp, daemon=True)
    thread.start()
    # A loop the finish does not stop is stopped after 20 wall seconds.
    guard = threading.Timer(20, lambda: loop.call_soon_threadsafe(loop.stop))
    guard.start()
    try:
        main(loop)
        thread.join(10)
        return rt, released, loop.ended and loop.ended[0]
    finally:
        guard.cancel()
        authority.close()
        if loop.ended:
            loop.close()


def test_a_send_while_the_request_is_out_is_refused_naming_its_channel(monkeypatch):
    """A client hangs up while the frontend's request is out, and the handler
    stamps a control send, as the frontend's abort of that request does. The
    send is refused and the run goes on to its finish."""
    client, peer = socket.socketpair()
    refused, handling = [], threading.Event()

    def main(loop):
        def hang_up():
            loop.remove_reader(peer)
            handling.set()
            try:
                loop.rt.stamp_send(CONTROL)
            except RuntimeError as e:
                refused.append(str(e))

        loop.add_reader(peer, hang_up)
        loop.run_forever()

    def poke(loop):
        client.send(b"x")
        handling.wait(10)

    try:
        rt, released, end = _frontend_on_tcp(monkeypatch, poke, main)
    finally:
        client.close()
        peer.close()
    assert len(refused) == 1 and CONTROL in refused[0]
    assert rt.refusals == [
        f"clock:stamp_send on {CONTROL} while a next-event request is out"
    ]
    assert released == [] and end == 1.0


def test_a_keep_alive_timer_set_while_the_request_is_out_holds_no_finish(
    monkeypatch,
):
    """An unstamped GET is served while the frontend's request is out, as
    ``/health`` is before the traffic LP joins, and its connection stays open,
    so uvicorn's keep-alive timer is set. The run still finishes at the
    frontend's essential timer."""
    served, got = [], {}

    async def app(scope, receive, send):
        served.append(clock.installed().asked)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, lifespan="off", log_level="warning"
        )
    )

    def poke(loop):
        _until(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        got["conn"] = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        got["conn"].request("GET", "/health")
        got["body"] = got["conn"].getresponse().read()

    try:
        _, _, end = _frontend_on_tcp(
            monkeypatch, poke, lambda loop: loop.run_until_complete(server.serve())
        )
    finally:
        if "conn" in got:
            got["conn"].close()
    assert got["body"] == b"ok" and served == [True]
    # The timer at 1 fires at the server tick that reaches it within asyncio's
    # clock resolution; the keep-alive timer, due at 5, never moves the clock.
    assert end == pytest.approx(1.0)


def test_a_stamped_cancel_hangs_its_request_up_at_its_arrival_never_the_socket(run):
    """Request 0 is stamped at 0 and its socket closes as soon as its body is
    read; the cancel naming it is stamped at 1. The app serving request 0
    reads ``http.disconnect`` at the cancel's arrival, and the cancel reaches
    no app: it is answered 204."""
    stamps = queue.Queue()

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        stamps.put(rt.stamp_send(HTTP))
        rt.advance_to(1.0)
        stamps.put(rt.stamp_send(HTTP))
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    arrival, seq = TABLE.lookahead(HTTP), 0
    cancel_at, cancel = 1.0 + arrival, 1
    loop = CompassEventLoop()
    served, answered = [], []

    async def app(scope, receive, send):
        served.append((await receive())["body"])
        served.append(((await receive())["type"], loop.time()))

    def wire(body: bytes):
        parts = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return parts.pop(0) if parts else {"type": "http.disconnect"}

        return receive

    async def answer(message):
        answered.append(message)

    def scope(a, s):
        return {"type": "http", "headers": [(b"x-test-stamp", b"%r %d" % (a, s))]}

    async def go():
        channel = HttpChannel(app, _stamp)
        await asyncio.gather(
            channel(scope(arrival, seq), wire(b"{}"), None),
            channel(scope(cancel_at, cancel), wire(carriers.cancel_body(seq)), answer),
        )

    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(10)
    loop.close()
    assert [stamps.get(timeout=10) for _ in range(2)] == [
        (arrival, seq),
        (cancel_at, cancel),
    ]
    assert served == [b"{}", ("http.disconnect", cancel_at)]
    assert answered == [
        {"type": "http.response.start", "status": 204},
        {"type": "http.response.body", "body": b""},
    ]


def test_a_cancel_on_the_relay_hangs_its_request_up_at_its_arrival_never_the_socket():
    """Behind a router LP, frontend-D's requests come in on ``relay``, each
    stamped in its body. Request 0 is relayed at 0 and its socket closes as
    soon as its body is read; the cancel the router hands on for it, relay seq
    1, is stamped at 1. The app serving request 0 reads ``http.disconnect`` at
    the cancel's arrival, and the cancel reaches no app: it is answered 204."""
    table = prefill_decode_table(
        admission_s=0.54e-3,
        ipc_s=0.001,
        stream_s=0.002,
        router_s=2.0**-12,
        kv_write_req_s=2.0**-10,
        router_in_s=2.0**-14,
    )
    relay, router, me = "router->frontend-D:relay", LpId("router"), LpId("frontend-D")
    endpoint = f"inproc:test-compass-loop-{uuid.uuid4().hex}"
    server = clock_transport.serve(ClockAuthority(table), endpoint)
    for lp in table.registry.ids():
        if lp not in (router, me):
            clock_transport.connect(lp, endpoint).send((NER, INF, [], INF))
    rt = LPRuntime(me, table, clock_transport.connect(me, endpoint))
    rt.start_run()
    clock.install(rt)
    stamps = queue.Queue()

    def hop():
        rt = LPRuntime(router, table, clock_transport.connect(router, endpoint))
        rt.start_run()
        stamps.put(rt.stamp_send(relay))
        rt.advance_to(1.0)
        stamps.put(rt.stamp_send(relay))
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=hop, name="router", daemon=True)
    thread.start()
    arrival, seq = table.lookahead(relay), 0
    cancel_at, cancel = 1.0 + arrival, 1
    loop = CompassEventLoop()
    guard = threading.Timer(20, loop.call_soon_threadsafe, (loop.stop,))
    served, answered = [], []
    request = b'{"kv_transfer_params": {"compass": "a:%r;s:%d"}}' % (arrival, seq)
    cancelled = (
        b'{"compass_cancel": %d, "kv_transfer_params": {"compass": "a:%r;s:%d"}}'
    )

    async def app(scope, receive, send):
        served.append((await receive())["body"])
        served.append(((await receive())["type"], loop.time()))

    def wire(body: bytes):
        parts = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return parts.pop(0) if parts else {"type": "http.disconnect"}

        return receive

    async def answer(message):
        answered.append(message)

    async def go():
        channel = HttpChannel(app, _stamp)
        scope = {"type": "http", "headers": []}
        await asyncio.gather(
            channel(scope, wire(request), None),
            channel(scope, wire(cancelled % (seq, cancel_at, cancel)), answer),
        )

    guard.start()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        guard.cancel()
        thread.join(10)
        clock.install(None)
        server.close()
    loop.close()
    assert [stamps.get(timeout=10) for _ in range(2)] == [
        (arrival, seq),
        (cancel_at, cancel),
    ]
    assert served == [request, ("http.disconnect", cancel_at)]
    assert answered == [
        {"type": "http.response.start", "status": 204},
        {"type": "http.response.body", "body": b""},
    ]


def _relayed_to_decode(sends, bodies):
    """frontend-D behind a router LP: the router stamps a relay send at each
    LP time in `sends`; frontend-D's `HttpChannel` serves a request per send,
    relay seq `k` with body ``bodies(k, arrival)``, to an app that records
    the seq it reads and the loop time it is entered at. Returns those
    records in entry order and the relay channel's lookahead."""
    table = prefill_decode_table(
        admission_s=0.54e-3,
        ipc_s=0.001,
        stream_s=0.002,
        router_s=2.0**-12,
        kv_write_req_s=2.0**-10,
        router_in_s=2.0**-14,
    )
    relay, router, me = "router->frontend-D:relay", LpId("router"), LpId("frontend-D")
    endpoint = f"inproc:test-compass-loop-{uuid.uuid4().hex}"
    server = clock_transport.serve(ClockAuthority(table), endpoint)
    for lp in table.registry.ids():
        if lp not in (router, me):
            clock_transport.connect(lp, endpoint).send((NER, INF, [], INF))
    rt = LPRuntime(me, table, clock_transport.connect(me, endpoint))
    rt.start_run()
    clock.install(rt)

    def hop():
        rt = LPRuntime(router, table, clock_transport.connect(router, endpoint))
        rt.start_run()
        for at in sends:
            rt.advance_to(at)
            rt.stamp_send(relay)
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=hop, name="router", daemon=True)
    thread.start()
    lookahead = table.lookahead(relay)
    loop = CompassEventLoop()
    guard = threading.Timer(20, loop.call_soon_threadsafe, (loop.stop,))
    entered = []

    async def app(scope, receive, send):
        body = (await receive())["body"]
        entered.append((carriers.relay_stamp(body)[1], loop.time()))

    def wire(body: bytes):
        parts = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return parts.pop(0) if parts else {"type": "http.disconnect"}

        return receive

    async def go():
        channel = HttpChannel(app, _stamp)
        scope = {"type": "http", "headers": []}
        await asyncio.gather(
            *(
                channel(scope, wire(bodies(k, at + lookahead)), None)
                for k, at in enumerate(sends)
            )
        )

    guard.start()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        guard.cancel()
        thread.join(10)
        clock.install(None)
        server.close()
    loop.close()
    return entered, lookahead


def test_relays_in_flight_together_take_decode_s_loop_one_service_at_a_time():
    """Prefill writes each relayed response's relay service time beside its
    stamp; frontend-D charges it on its loop at the request's turn. Relays 0-2
    arrive at one instant, serving 4, 2 and no ms: they take the loop
    smallest service first, each after those ahead of it, so relay 0 enters
    6 ms past its arrival, as relays queued on r256's decode frontend (#3720).
    Relay 3 arrives alone a second later and enters its own 3 ms past its
    arrival, as the term's lone time delayed it before."""
    service = {0: 4e-3, 1: 2e-3, 3: 3e-3}

    def bodies(k, arrival):
        params = {"compass": f"a:{arrival!r};s:{k}"}
        if k in service:
            params[carriers.RELAY_SERVICE] = service[k]
        return json.dumps({"kv_transfer_params": params}).encode()

    entered, lookahead = _relayed_to_decode([0.0, 0.0, 0.0, 1.0], bodies)
    t0, t1 = lookahead, 1.0 + lookahead
    print(f"\n  entered {entered}")
    assert [k for k, _ in entered] == [2, 1, 0, 3]
    assert [t for _, t in entered] == pytest.approx(
        [t0, t0 + 2e-3, t0 + 2e-3 + 4e-3, t1 + 3e-3]
    )


def test_a_released_request_whose_accept_ran_out_of_descriptors_is_still_read(
    run, monkeypatch
):
    """The traffic LP's request is released before its connection reaches the
    frontend, and the frontend's accept fails for want of a file descriptor, as
    a c=512 cell's 756 cancels on top of its open streams made it fail.
    asyncio takes the listening socket off the loop and serves it again a
    second later: on the LP clock, which stands still while the request is
    unread, that second never came and the run hung. It comes on the wall."""
    stamps, failed, read = queue.Queue(), [], []
    traffic = _traffic(run, stamps, before_ner=lambda: None)
    arrival, seq = stamps.get(timeout=10)
    accept, exhausted = socket.socket.accept, threading.Event()
    exhausted.set()

    def out_of_descriptors(sock):
        # Every accept fails until the client, on the wall, closes streams and
        # frees descriptors, 0.2 s after the first failure.
        if not exhausted.is_set():
            return accept(sock)
        if not failed:
            threading.Timer(0.2, exhausted.clear).start()
        failed.append(time.monotonic())
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(socket.socket, "accept", out_of_descriptors)

    class Frontend(asyncio.Protocol):
        def data_received(self, data):
            if read:  # the request's bytes came in more than one read
                return
            rt = clock.installed()
            rt.check_arrival(HTTP, arrival, seq)
            with rt.lock:
                rt.count_done_locked(HTTP, seq)
            read.append(time.monotonic())

    listener = socket.create_server(("127.0.0.1", 0))

    def client():
        _until(lambda: seq in run.rt.released[HTTP])
        with socket.create_connection(listener.getsockname()) as sock:
            sock.sendall(b"request")
            _until(lambda: read)

    sending = threading.Thread(target=client, daemon=True)
    sending.start()
    loop = CompassEventLoop()
    loop.set_exception_handler(lambda loop, context: None)  # asyncio logs the EMFILE
    try:
        server = loop.run_until_complete(loop.create_server(Frontend, sock=listener))
        loop.run_forever()
    finally:
        traffic.join(10)
        sending.join(10)
    server.close()
    loop.close()
    # The first accept failed for the whole backlog; one retry, a wall second on.
    assert len(read) == 1 and 1.0 <= read[0] - failed[0] < 10.0
    assert run.conn.grants == [arrival, INF] and run.conn.unread == []


def _intake_run_file(monkeypatch, tmp_path, intake) -> None:
    """A run file whose host entry states `intake` as its http_intake, or
    with no host entry for None."""
    from atom.compass import run as compass_run

    run = {"bound_s": 600.0}
    if intake is not None:
        terms = ("fixed_s", "per_byte_s", "idle_s")
        run["host"] = {"http_intake": dict(zip(terms, intake))}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(path))


def _burst(run, monkeypatch, n, app, sizes=None, receives=None, jitters=None):
    """`n` stamped requests at one arrival, through the served app, each with a
    body of ``sizes[seq]`` bytes, or read from ``receives(seq)``, and the
    intake jitter ``jitters[seq]`` in its stamp, if given; returns the arrival
    once the loop has finished."""
    stamps = queue.Queue()
    traffic = _traffic(run, stamps, before_ner=lambda: None, n=n)
    arrival = stamps.get(timeout=10)[0]
    for _ in range(n - 1):
        assert stamps.get(timeout=10)[0] == arrival
    monkeypatch.setattr(api_server, "app", app)
    served = api_server._served_app()

    def read(seq):
        async def receive():
            body = b"x" * (sizes[seq] if sizes else 0)
            return {"type": "http.request", "body": body}

        jitter = None if jitters is None else jitters[seq]
        tracestate = carriers.tracestate_with(None, arrival, seq, jitter).encode()
        scope = {"type": "http", "headers": [(b"tracestate", tracestate)]}
        return served(scope, receives(seq) if receives else receive, None)

    async def go():
        await asyncio.sleep(arrival)
        await asyncio.gather(*(read(seq) for seq in range(n)))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    return arrival


@pytest.mark.parametrize("intake", [(2e-3, 1e-6), None], ids=["probed", "unstated"])
def test_a_burst_reaches_the_app_one_intake_charge_at_a_time(
    run, monkeypatch, tmp_path, intake
):
    _intake_run_file(monkeypatch, tmp_path, intake)
    sizes, entered = {0: 1000, 1: 3000}, []

    async def app(scope, receive, send):
        entered.append(asyncio.get_running_loop().time())

    arrival = _burst(run, monkeypatch, 2, app, sizes)
    fixed, per_byte = intake or (0.0, 0.0)
    first = arrival + fixed + sizes[0] * per_byte
    print(f"\n  app entered at {entered}")
    assert entered == pytest.approx([first, first + fixed + sizes[1] * per_byte])


def test_a_same_instant_burst_reaches_the_app_smallest_body_first_whatever_ends_first(
    run, monkeypatch, tmp_path
):
    # The real frontend reads a burst's sockets at once, so its small bodies
    # are in first, and its loop then takes each one in at its intake's cost.
    # Request 0's body, the largest, is read first on the wall; requests 1 and
    # 3 tie, and keep seq order.
    fixed, per_byte = 2e-3, 1e-6
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte))
    sizes, entered = [3000, 1000, 2000, 1000], []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]
        entered.append((seq, asyncio.get_running_loop().time()))

    def receives(seq):
        async def receive():
            for _ in range(seq):  # a later seq's body takes more socket reads
                await asyncio.sleep(0)
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return receive

    arrival = _burst(run, monkeypatch, 4, app, receives=receives)
    order, at, t = [1, 3, 2, 0], [], arrival
    for seq in order:
        t += fixed + per_byte * sizes[seq]
        at.append(t)
    print(f"\n  app entered {entered}")
    assert [seq for seq, _ in entered] == order
    assert [t for _, t in entered] == pytest.approx(at)


#: One burst's intake jitters, in bytes, as two seeds of the traffic LP might
#: draw them, per seq; None: no seed.
JITTERS = {
    "no seed": None,
    "seed a": {0: 0.0, 1: 2500.0, 2: 0.0, 3: 100.0},
    "seed b": {0: 10.0, 1: 0.0, 2: 1800.0, 3: 0.0},
}


@pytest.mark.parametrize(
    "draw, order",
    [("no seed", [1, 3, 2, 0]), ("seed a", [3, 2, 0, 1]), ("seed b", [1, 3, 0, 2])],
)
def test_an_intake_jitter_orders_a_burst_as_if_each_body_were_that_much_longer(
    run, monkeypatch, tmp_path, draw, order
):
    # Bodies of 3000, 1000, 2000 and 1500 bytes, the largest read first on the
    # wall. With no seed they take the exact intake order, smallest first; a
    # seed's jitters order them by body + jitter: seed a 3000, 3500, 2000,
    # 1600 bytes; seed b 3010, 1000, 3800, 1500. Each draw gives one order and
    # one set of times, every run; each request is charged its own body.
    fixed, per_byte = 2e-3, 1e-6
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte))
    sizes, entered = [3000, 1000, 2000, 1500], []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]
        entered.append((seq, asyncio.get_running_loop().time()))

    def receives(seq):
        async def receive():
            for _ in range(seq):  # a later seq's body takes more socket reads
                await asyncio.sleep(0)
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return receive

    arrival = _burst(run, monkeypatch, 4, app, receives=receives, jitters=JITTERS[draw])
    at, t = [], arrival
    for seq in order:
        t += fixed + per_byte * sizes[seq]
        at.append(t)
    print(f"\n  {draw}: app entered {entered}")
    assert [seq for seq, _ in entered] == order
    assert [t for _, t in entered] == pytest.approx(at)


def _entered_in_turns(run, monkeypatch, tmp_path, sizes, jitters=None):
    """The (seq, LP time) each request of a same-instant burst of bodies of
    `sizes` bytes enters the app at, its larger bodies read first on the wall,
    under an intake of 2 ms + 1 us a byte; and that arrival."""
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-6))
    entered = []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]
        entered.append((seq, asyncio.get_running_loop().time()))

    def receives(seq):
        async def receive():
            for _ in range(seq):  # a later seq's body takes more socket reads
                await asyncio.sleep(0)
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return receive

    arrival = _burst(
        run, monkeypatch, len(sizes), app, receives=receives, jitters=jitters
    )
    return entered, arrival


@pytest.mark.parametrize("draw", list(JITTERS))
def test_under_send_order_a_burst_reaches_the_app_as_sent_whatever_its_bodies(
    run, monkeypatch, tmp_path, draw
):
    # COMPASS_HTTP_INTAKE_ORDER=send: neither the bodies (3000, 1000, 2000 and
    # 1500 bytes, which smallest-first takes as 1, 3, 2, 0) nor a seed's
    # jitters order the turns; the burst enters in seq order, the traffic LP's
    # send order, each request still charged its own body's intake.
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    sizes = [3000, 1000, 2000, 1500]
    entered, arrival = _entered_in_turns(
        run, monkeypatch, tmp_path, sizes, JITTERS[draw]
    )
    at, t = [], arrival
    for seq in range(4):
        t += 2e-3 + 1e-6 * sizes[seq]
        at.append(t)
    print(f"\n  {draw}: app entered {entered}")
    assert [seq for seq, _ in entered] == [0, 1, 2, 3]
    assert [t for _, t in entered] == pytest.approx(at)


@pytest.mark.parametrize("value", [None, "", "body"])
def test_body_order_is_the_default_order(run, monkeypatch, tmp_path, value):
    # Unset, empty or ``body``: smallest body first, as with no switch at all.
    if value is None:
        monkeypatch.delenv(INTAKE_ORDER_ENV, raising=False)
    else:
        monkeypatch.setenv(INTAKE_ORDER_ENV, value)
    sizes = [3000, 1000, 2000, 1000]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes)
    at, t = [], arrival
    for seq in [1, 3, 2, 0]:
        t += 2e-3 + 1e-6 * sizes[seq]
        at.append(t)
    assert [seq for seq, _ in entered] == [1, 3, 2, 0]
    assert [t for _, t in entered] == pytest.approx(at)


@pytest.mark.parametrize("gil", [None, "1"], ids=["no lock", "lock never held"])
def test_lock_order_is_body_order_while_the_lock_is_free(
    run, monkeypatch, tmp_path, gil
):
    # COMPASS_HTTP_INTAKE_ORDER=lock with no interpreter lock, or with one no
    # tokenizer job holds: smallest body first, as ``body``.
    from atom.utils.compass_loop import GIL_ENV

    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock")
    if gil is None:
        monkeypatch.delenv(GIL_ENV, raising=False)
    else:
        monkeypatch.setenv(GIL_ENV, gil)
    sizes = [3000, 1000, 2000, 1000]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes)
    at, t = [], arrival
    for seq in [1, 3, 2, 0]:
        t += 2e-3 + 1e-6 * sizes[seq]
        at.append(t)
    assert [seq for seq, _ in entered] == [1, 3, 2, 0]
    assert [t for _, t in entered] == pytest.approx(at)


def test_lock_order_takes_a_burst_as_sent_while_the_lock_is_held(
    run, monkeypatch, tmp_path
):
    # The lock held at every turn's instant: (arrival, seq) order, as ``send``,
    # each request charged its own body's intake.
    from atom.utils.compass_loop import GIL_ENV

    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock")
    monkeypatch.setenv(GIL_ENV, "1")
    monkeypatch.setattr(Station, "held_at", lambda self, t: True)
    sizes = [3000, 1000, 2000, 1500]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes)
    at, t = [], arrival
    for seq in range(4):
        t += 2e-3 + 1e-6 * sizes[seq]
        at.append(t)
    assert [seq for seq, _ in entered] == [0, 1, 2, 3]
    assert [t for _, t in entered] == pytest.approx(at)


def _turns_loop(held):
    """A stand-in loop for `CompassEventLoop.next_turn`: a station whose lock
    is `held`, three requests and a cancel waiting."""
    import heapq

    station = Station(1, gil=True)
    station.held_at = lambda t: held
    turns = [
        ((1.0, 0.3, 0, "c"), "a"),  # smallest body, sent last
        ((2.0, 0.1, 1, "c"), "b"),
        ((3.0, 0.2, 2, "c"), "c"),
        ((math.inf, 0.0, 3, "c"), "cancel"),  # a cancel: after every other
    ]
    heapq.heapify(turns)
    return SimpleNamespace(
        executor=SimpleNamespace(station=station), turns=turns, time=lambda: 5.0
    )


@pytest.mark.parametrize(
    "held, want",
    [(False, ["a", "b", "c", "cancel"]), (True, ["b", "c", "a", "cancel"])],
    ids=["lock free", "lock held"],
)
def test_next_turn_takes_the_first_sent_while_the_lock_is_held(monkeypatch, held, want):
    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock")
    fake = _turns_loop(held)
    got = [CompassEventLoop.next_turn(fake)[1] for _ in range(4)]
    assert got == want


def test_next_turn_is_the_heap_s_first_outside_lock_order(monkeypatch):
    monkeypatch.delenv(INTAKE_ORDER_ENV, raising=False)
    fake = _turns_loop(True)
    assert [CompassEventLoop.next_turn(fake)[1] for _ in range(4)] == [
        "a",
        "b",
        "c",
        "cancel",
    ]


def test_a_station_lock_is_held_inside_its_sections_only():
    station = Station(1, gil=True)
    station.hold(1.0, 1.0)
    station.hold(3.0, 0.5)
    assert [station.held_at(t) for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)] == [
        False,
        True,
        True,
        False,
        False,
        True,
        False,
    ]


def _readdone_loop(held, starved):
    """`_turns_loop` with the loop's `starved` flag set, and held back by 10 ms
    (starved) or none."""
    fake = _turns_loop(held)
    fake.starved = starved
    fake.starved_s = 10e-3 if starved else 0.0
    return fake


@pytest.mark.parametrize(
    "held, starved, want",
    [
        (False, False, ["a", "b", "c", "cancel"]),
        (True, False, ["a", "b", "c", "cancel"]),
        (False, True, ["b", "c", "a", "cancel"]),
        (True, True, ["b", "c", "a", "cancel"]),
    ],
    ids=["free", "held by a section, not starved", "starved", "held and starved"],
)
def test_readdone_order_takes_the_first_sent_only_while_the_loop_is_starved(
    monkeypatch, held, starved, want
):
    # COMPASS_HTTP_INTAKE_ORDER=lock_readdone: a lock a tokenizer section holds
    # at the turn's instant leaves the turn in body (read completion) order;
    # only a loop the lock starved takes the first sent.
    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock_readdone")
    fake = _readdone_loop(held, starved)
    assert [CompassEventLoop.next_turn(fake)[1] for _ in range(4)] == want


@pytest.mark.parametrize(
    "held_s, interval, want",
    [
        (4e-3, 5e-3, ["a", "b", "c", "cancel"]),
        (6e-3, 5e-3, ["b", "c", "a", "cancel"]),
        (4e-3, 2e-3, ["b", "c", "a", "cancel"]),
    ],
    ids=["4 ms under a 5 ms interval", "6 ms over 5 ms", "4 ms over 2 ms"],
)
def test_readdone_starved_means_held_back_past_the_switch_interval(
    monkeypatch, held_s, interval, want
):
    # A lock that held the last intake charge back by less than the
    # interpreter's switch interval is a hand-off, not starvation: body order.
    import sys as _sys

    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock_readdone")
    monkeypatch.setattr(_sys, "getswitchinterval", lambda: interval)
    fake = _readdone_loop(False, True)
    fake.starved_s = held_s
    assert [CompassEventLoop.next_turn(fake)[1] for _ in range(4)] == want


def test_readdone_order_without_the_lock_is_body_order(monkeypatch):
    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock_readdone")
    fake = _readdone_loop(True, True)
    fake.executor.station.gil = False
    assert [CompassEventLoop.next_turn(fake)[1] for _ in range(4)] == [
        "a",
        "b",
        "c",
        "cancel",
    ]


@pytest.mark.parametrize("starved", [False, True], ids=["not starved", "starved"])
def test_lock_order_is_unchanged_beside_readdone(monkeypatch, starved):
    # ``lock`` keeps its rule: as sent while a section holds the lock, whatever
    # the starved flag (without ps).
    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock")
    monkeypatch.delenv("COMPASS_HTTP_INTAKE_READ", raising=False)
    fake = _readdone_loop(True, starved)
    assert [CompassEventLoop.next_turn(fake)[1] for _ in range(4)] == [
        "b",
        "c",
        "a",
        "cancel",
    ]


def test_readdone_order_is_body_order_while_a_section_holds_the_lock(
    run, monkeypatch, tmp_path
):
    # A burst under lock_readdone with a lock held at every turn's instant but
    # never starving the loop (no tokenizer job): smallest body first, as
    # ``body``, each request charged its own body's intake.
    from atom.utils.compass_loop import GIL_ENV

    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock_readdone")
    monkeypatch.setenv(GIL_ENV, "1")
    monkeypatch.setattr(Station, "held_at", lambda self, t: True)
    sizes = [3000, 1000, 2000, 1500]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes)
    at, t = [], arrival
    for seq in [1, 3, 2, 0]:
        t += 2e-3 + 1e-6 * sizes[seq]
        at.append(t)
    assert [seq for seq, _ in entered] == [1, 3, 2, 0]
    assert [t for _, t in entered] == pytest.approx(at)


def test_readdone_is_a_known_intake_order(monkeypatch):
    from atom.utils.compass_loop import intake_order

    monkeypatch.setenv(INTAKE_ORDER_ENV, "lock_readdone")
    assert intake_order() == "lock_readdone"


def _accept_ps_ends(monkeypatch, read, entries, intake=(2e-3, 1e-6, 2e-3)):
    """`HttpChannel._accept_ps` on released requests `entries` = [(seq,
    arrival, bytes)], under COMPASS_HTTP_INTAKE_READ=`read`; returns each seq's
    time its body is in."""
    from atom.utils.compass_loop import HttpChannel, INTAKE_READ_ENV

    monkeypatch.setenv(INTAKE_READ_ENV, read)
    ch = HttpChannel.__new__(HttpChannel)
    ch.intake = intake
    ch.shared = True
    ch.heads_shared = read == "ps_heads"
    ch.head_end = -math.inf
    ch.reading_ps = {}
    readies = {}
    for seq, arrival, nbytes in entries:
        fut = SimpleNamespace(value=None)
        fut.done = lambda f=fut: f.value is not None
        fut.set_result = lambda v, f=fut: setattr(f, "value", v)
        readies[seq] = fut
        ch.reading_ps["c", seq] = [arrival, 0.0, fut, nbytes, 0.0]
    rt = SimpleNamespace(lock=contextlib.nullcontext(), is_released=lambda c, s: True)
    ch._accept_ps(SimpleNamespace(rt=rt))
    return {seq: f.value for seq, f in readies.items()}


def test_ps_heads_reads_heads_with_the_bodies_from_their_arrival(monkeypatch):
    # Two requests at t=0, 3000 and 1000 bytes, fixed 2 ms + 1 us a byte: under
    # ps_heads each one's 5 ms / 3 ms of work share the loop from t=0, so the
    # small one is in at 6 ms (2 x 3 ms) and the large one at 8 ms; under ps the
    # heads go first in seq order (2 ms, 4 ms), then the bodies share.
    got = _accept_ps_ends(monkeypatch, "ps_heads", [(0, 0.0, 3000), (1, 0.0, 1000)])
    assert got[1] == pytest.approx(6e-3)
    assert got[0] == pytest.approx(8e-3)
    ps = _accept_ps_ends(monkeypatch, "ps", [(0, 0.0, 3000), (1, 0.0, 1000)])
    # ps: heads at 2 and 4 ms; the large body reads alone 2-4 ms, then both
    # share their last 1 ms each: both in at 6 ms.
    assert ps[0] == pytest.approx(6e-3)
    assert ps[1] == pytest.approx(6e-3)


def test_ps_heads_orders_a_burst_by_size_whatever_its_send_order(monkeypatch):
    sizes = [3000, 1000, 2000, 1500, 500]
    got = _accept_ps_ends(monkeypatch, "ps_heads", [(k, 0.0, b) for k, b in enumerate(sizes)])
    assert sorted(got, key=got.get) == [4, 1, 3, 2, 0]


def test_ps_heads_is_a_known_read(monkeypatch):
    from atom.utils.compass_loop import INTAKE_READ_ENV, intake_read

    monkeypatch.setenv(INTAKE_READ_ENV, "ps_heads")
    assert intake_read() == "ps_heads"
    monkeypatch.setenv(INTAKE_READ_ENV, "heads")
    with pytest.raises(ValueError):
        intake_read()


@pytest.mark.parametrize("value", ["fifo", "Send", "size"])
def test_an_unknown_intake_order_is_refused(monkeypatch, value):
    monkeypatch.setenv(INTAKE_ORDER_ENV, value)
    with pytest.raises(ValueError, match=INTAKE_ORDER_ENV):
        intake_order()
    with pytest.raises(ValueError, match="body, send"):
        HttpChannel(None, lambda scope: None)


def test_a_request_released_inside_an_intake_takes_its_place_among_those_waiting(
    run, monkeypatch, tmp_path
):
    # Requests 0 and 1 arrive together. Request 2 arrives inside request 0's
    # intake with an empty body, which takes 0.2 wall seconds to come: it is
    # in before request 1's, 1 ms after it arrives. The loop is not idle until
    # request 2 waits for its turn, so request 1's turn waits for it too, and
    # request 2 goes first, whatever the wall.
    fixed, per_byte = 2e-3, 1e-6
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte))
    sends, stamps = [0.0, 0.0, 1e-3], queue.Queue()

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for at in sends:
            rt.advance_to(at)
            stamps.put(rt.stamp_send(HTTP))
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    arrivals = [at + TABLE.lookahead(HTTP) for at in sends]
    sizes, entered = [1000, 2000, 0], []

    async def app(scope, receive, send):
        entered.append((_stamp(scope)[1], asyncio.get_running_loop().time()))

    def request(seq):
        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", b"%r %d" % (arrivals[seq], seq))],
        }

        async def receive():
            if seq == 2:
                loop, body = asyncio.get_running_loop(), asyncio.Event()
                threading.Timer(0.2, loop.call_soon_threadsafe, (body.set,)).start()
                await body.wait()
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return scope, receive, None

    async def go():
        channel = HttpChannel(app, _stamp)
        await asyncio.gather(*(channel(*request(seq)) for seq in range(len(sends))))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(10)
    loop.close()
    assert [stamps.get(timeout=10) for _ in sends] == list(zip(arrivals, range(3)))
    t, at = arrivals[0], []
    for seq in (0, 2, 1):
        t += fixed + per_byte * sizes[seq]
        at.append(t)
    print(f"\n  app entered {entered}")
    assert [seq for seq, _ in entered] == [0, 2, 1]
    assert [t for _, t in entered] == pytest.approx(at)


def test_a_burst_s_bodies_leave_the_socket_while_a_tokenizer_job_is_open(
    run, monkeypatch, tmp_path
):
    # Each intake costs 2 ms and each body comes in two socket reads. Request
    # 0's tokenizer job holds its real thread until request 2's body is read
    # to its end, for at most 2 wall seconds. Request 2's turn waits on the
    # wall for job 0, but its body may not: a client whose send stalls on an
    # unread socket drops the connection at its TCP_USER_TIMEOUT (aiperf's
    # 30 s), which aborted cell A's c=256 warmup burst. Each request still
    # reaches the app one intake charge after the one before.
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 0.0))
    read_out, seen, entered = threading.Event(), [], []

    async def app(scope, receive, send):
        loop, seq = asyncio.get_running_loop(), api_server._tracestate_stamp(scope)[1]
        entered.append((seq, loop.time()))

        def do_preprocess():
            if seq == 0:
                seen.append(read_out.wait(2))

        await loop.run_in_executor(None, do_preprocess)

    def receives(seq):
        parts = [b"a", b"b"]

        async def receive():
            await asyncio.sleep(0)  # a socket read
            chunk = parts.pop(0)
            if seq == 2 and not parts:
                read_out.set()
            return {"type": "http.request", "body": chunk, "more_body": bool(parts)}

        return receive

    arrival = _burst(run, monkeypatch, 3, app, receives=receives)
    assert seen == [True]
    assert [s for s, _ in entered] == [0, 1, 2]
    assert [t for _, t in entered] == pytest.approx(
        [arrival + 2e-3, arrival + 4e-3, arrival + 6e-3]
    )


def test_with_no_intake_a_burst_s_tokenizer_jobs_still_run_in_turn_order(
    run, monkeypatch, tmp_path
):
    # Host laws with no http_intake charge no intake, and each body is read
    # before its turn: what paces the turns is the wait for the idle loop alone.
    # Each handler yields to the loop fewer times than the one before it, so
    # without that wait request 2's tokenizer job would run first. The segment
    # tokenizer's cache makes a job's charge depend on the jobs run before it.
    _intake_run_file(monkeypatch, tmp_path, None)
    ran = []

    async def app(scope, receive, send):
        loop, seq = asyncio.get_running_loop(), api_server._tracestate_stamp(scope)[1]
        for _ in range(3 - seq):
            await asyncio.sleep(0)

        def do_preprocess():
            ran.append(seq)

        await loop.run_in_executor(None, do_preprocess)

    _burst(run, monkeypatch, 3, app)
    assert ran == [0, 1, 2]


def test_a_body_outside_the_intake_hull_is_charged_nothing_and_named(
    run, monkeypatch, tmp_path
):
    from atom.compass import run as compass_run

    intake = {"fixed_s": 2e-3, "per_byte_s": 1e-6, "idle_s": 2e-3, "bytes": [500, 2000]}
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 600.0, "host": {"http_intake": intake}}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    entered, named = [], []

    async def app(scope, receive, send):
        loop = asyncio.get_running_loop()
        entered.append(loop.time())
        named.append(list(loop.rt.refusals))

    arrival = _burst(run, monkeypatch, 2, app, {0: 1000, 1: 3000})
    first = arrival + 2e-3 + 1000 * 1e-6
    assert entered == pytest.approx([first, first])
    assert named[1] == [
        "http:intake of a 3000-byte body, outside the 500 to 2000 bytes its "
        + "http_intake was fitted on"
    ]


def test_a_request_that_finds_no_intake_on_the_loop_is_charged_the_idle_one(
    run, monkeypatch, tmp_path
):
    # Requests 0 and 1 arrive together; request 2 arrives after both intakes
    # have ended, and request 3 while request 2's is still being charged.
    fixed, per_byte, idle = 2e-3, 1e-6, 5e-4
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte, idle))
    sends, stamps = [0.0, 0.0, 1.0, 1.0001], queue.Queue()

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for at in sends:
            rt.advance_to(at)
            stamps.put(rt.stamp_send(HTTP))
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    arrivals = [at + TABLE.lookahead(HTTP) for at in sends]
    sizes, entered = [1000, 3000, 2000, 4000], {}

    async def app(scope, receive, send):
        entered[_stamp(scope)[1]] = asyncio.get_running_loop().time()

    def request(seq):
        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", b"%r %d" % (arrivals[seq], seq))],
        }

        async def receive():
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return scope, receive, None

    async def go():
        channel = HttpChannel(app, _stamp)
        await asyncio.gather(*(channel(*request(seq)) for seq in range(len(sends))))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(10)
    loop.close()
    assert [stamps.get(timeout=10) for _ in sends] == list(zip(arrivals, range(4)))
    e0 = arrivals[0] + idle + sizes[0] * per_byte
    e1 = e0 + fixed + sizes[1] * per_byte
    e2 = arrivals[2] + idle + sizes[2] * per_byte
    e3 = e2 + fixed + sizes[3] * per_byte
    print(f"\n  app entered at {entered}")
    assert [entered[seq] for seq in range(4)] == pytest.approx([e0, e1, e2, e3])


def test_an_intake_waits_for_the_open_tokenizer_job_so_its_result_is_not_late(
    run, monkeypatch, tmp_path
):
    # Each intake costs 2 ms; each request's tokenizer job is charged 1 ms, and
    # the first one's real thread takes 0.3 wall seconds. Job 0 completes at
    # 3 ms, inside request 1's intake, so its result runs when that intake
    # ends, at 4 ms, not once the clock has run on through every intake.
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-9))  # empty bodies
    entry = {"fixed_s": 1e-3, "tokens_per_s": 1.0}
    encode, done = wrap_encode(list, entry), []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]

        def do_preprocess():
            time.sleep(0.3 if seq == 0 else 0)
            encode()

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, do_preprocess)
        done.append((seq, loop.time()))

    arrival = _burst(run, monkeypatch, 3, app)
    print(f"\n  tokenizer results at {done}")
    expected = [(0, 4e-3), (1, 6e-3), (2, 7e-3)]
    assert [s for s, _ in done] == [s for s, _ in expected]
    assert [t for _, t in done] == pytest.approx([arrival + t for _, t in expected])


def test_a_tokenizer_result_due_when_an_intake_starts_runs_before_its_charge(
    run, monkeypatch, tmp_path
):
    # Each intake costs 2 ms and each tokenizer job is charged nothing; the
    # first one's real thread takes 0.3 wall seconds. Job 0 completes at 2 ms,
    # the instant request 1's intake starts, so its result runs then, before
    # that intake is charged, not when the intake ends at 4 ms.
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-9))  # empty bodies
    entry = {"fixed_s": 0.0, "tokens_per_s": 1.0}
    encode, done = wrap_encode(list, entry), []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]

        def do_preprocess():
            time.sleep(0.3 if seq == 0 else 0)
            encode()

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, do_preprocess)
        done.append((seq, loop.time()))

    arrival = _burst(run, monkeypatch, 2, app)
    print(f"\n  tokenizer results at {done}")
    assert [t for _, t in sorted(done)] == pytest.approx(
        [arrival + 2e-3, arrival + 4e-3]
    )


@pytest.mark.parametrize("delay_s", [0.0, 0.1], ids=["fast", "slow"])
@pytest.mark.parametrize("hops", [0, 1, 2, 4])
def test_a_burst_tokenizer_results_do_not_depend_on_loop_turns_or_thread_speed(
    run, monkeypatch, tmp_path, hops, delay_s
):
    # Each intake costs 2 ms and each tokenizer job 1 ms. Each handler yields
    # to the loop `hops` times before it submits its job, as a web framework's
    # awaits do, and job 0's real thread takes `delay_s` wall seconds. Neither
    # moves a result: each job is submitted when its own intake ends and placed
    # before the next intake is charged, so job 0's result runs when request
    # 1's intake ends, at 4 ms, job 1's when request 2's ends, at 6 ms, and
    # job 2's at its completion, 7 ms.
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-9))  # empty bodies
    entry = {"fixed_s": 1e-3, "tokens_per_s": 1.0}
    encode, done = wrap_encode(list, entry), []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]
        for _ in range(hops):
            await asyncio.sleep(0)

        def do_preprocess():
            time.sleep(delay_s if seq == 0 else 0)
            encode()

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, do_preprocess)
        done.append((seq, loop.time()))

    arrival = _burst(run, monkeypatch, 3, app)
    print(f"\n  tokenizer results at {done}")
    assert [t for _, t in sorted(done)] == pytest.approx(
        [arrival + 4e-3, arrival + 6e-3, arrival + 7e-3]
    )


@pytest.mark.parametrize("tick", [None, 0.1, 9.0, 20.0], ids=lambda t: f"tick{t}")
@pytest.mark.parametrize("probes", [0, 1, 2], ids=lambda n: f"{n}probes")
def test_tokenizer_results_due_at_one_instant_resume_in_submission_order(
    run, probes, tick
):
    # Jobs 1 and 3 are charged alike, so their results are due at one instant.
    # A server tick may be pending, and each health probe served before the
    # burst leaves its keep-alive timer, cancelled when its connection closed,
    # in the loop's heap. Neither may decide which of the two resumes first.
    _idle_traffic(run)
    loop = CompassEventLoop()
    entry = {"fixed_s": 0.0, "tokens_per_s": 1.0}
    encode, tokens, resumed = wrap_encode(list, entry), [5, 2, 3, 2, 4, 1, 6, 7], []
    # A server per job, whatever the host's pool width: every job starts at 0.
    loop.executor.station = Station(len(tokens))

    async def request(k):
        def do_preprocess():
            encode(range(tokens[k]))

        await loop.run_in_executor(None, do_preprocess)
        resumed.append(k)

    async def burst():
        pending = tick and loop.call_later(tick, lambda: None)
        for _ in range(probes):
            loop.call_later(1e6, lambda: None).cancel()
        await asyncio.gather(*map(request, range(len(tokens))))
        if pending:
            pending.cancel()

    loop.run_until_complete(burst())
    loop.run_forever()
    loop.close()
    assert resumed == sorted(range(len(tokens)), key=lambda k: (tokens[k], k))


@pytest.mark.parametrize("delay_s", [0.0, 0.3], ids=["fast", "slow"])
def test_an_on_loop_tokenizer_call_places_open_encode_jobs_first(run, caplog, delay_s):
    # An encode job charged 1 ms, whose real thread takes `delay_s` wall
    # seconds; a decode on the loop thread at 0 charged 5 ms; a 3 ms timer
    # whose callback decodes 5 ms more. The job completes inside the first
    # decode, so its result runs when that decode ends, at 5 ms, before the
    # timer's decode, however long its thread took. The slow thread outlasts
    # diag_s, so the wait warns once.
    _idle_traffic(run)
    loop = CompassEventLoop()
    loop.executor.station = Station(1, diag_s=0.1)
    encode = wrap_encode(list, {"fixed_s": 1e-3, "tokens_per_s": 1.0})
    decode = wrap_decode(
        lambda ids: "",
        {"fixed_s": 5e-3, "tokens_per_s": 1.0},
    )
    seen = {}

    async def request():
        def do_preprocess():
            time.sleep(delay_s)
            encode()

        await loop.run_in_executor(None, do_preprocess)
        seen["result"] = loop.time()

    async def on_loop():
        time.sleep(0.05)  # noqa: ASYNC251 - wall only: a fast thread is done by now
        await asyncio.sleep(0)
        decode([])
        seen["decode"] = loop.time()

    async def at_3ms():
        await asyncio.sleep(3e-3)
        for _ in range(3):  # past the callbacks that hand a result to its coroutine
            await asyncio.sleep(0)
        decode([])
        seen["timer"] = loop.time()

    async def go():
        await asyncio.gather(request(), on_loop(), at_3ms())

    with caplog.at_level(logging.WARNING, logger="atom"):
        loop.run_until_complete(go())
    loop.run_forever()
    loop.close()
    print(f"\n  {delay_s} s thread: {seen}")
    assert seen == pytest.approx({"result": 5e-3, "decode": 5e-3, "timer": 10e-3})
    warned = [r for r in caplog.records if "event-loop charge waits" in r.getMessage()]
    assert len(warned) == (delay_s > 0.1)


def test_an_off_owner_charge_is_refused_before_it_places_the_loop_s_jobs(run):
    # Another thread with no job of its own charges while the loop's tokenizer
    # job is open. It is refused at once: it neither waits for the job nor
    # places it, so no timer is set off the loop. The loop places it once it runs.
    _idle_traffic(run)
    loop = CompassEventLoop()
    loop.executor.start_run()
    release, refused, seen = threading.Event(), [], {}

    def do_preprocess():  # a service job, by name
        release.wait()

    job = loop.executor.submit(do_preprocess)

    def off_owner():
        try:
            charge(0.1)
        except RuntimeError as e:
            refused.append(str(e))

    thread = threading.Thread(target=off_owner, name="EngineCoreOutputThread-DP0")
    thread.start()
    thread.join(5)
    seen["waited"] = thread.is_alive()
    release.set()
    thread.join(5)
    loop.executor.serial.submit(lambda: None).result(5)  # the job's thread is done
    station = loop.executor.station
    seen["placed"], seen["timers"] = station.final, len(loop._scheduled)
    seen["left_for_the_loop"] = not loop.executor.done.empty()
    loop.run_forever()
    loop.close()
    assert seen == {
        "waited": False,
        "placed": 0,
        "timers": 0,
        "left_for_the_loop": True,
    }
    assert "only the clock owner" in refused[0]
    assert run.rt.refusals == ["clock:advance_to from EngineCoreOutputThread-DP0"]
    assert station.final == 1 and job.done() and run.rt.now == INF


class _Scripted:
    """A clock connection that answers each request with the next scripted grant."""

    def __init__(self, *grants) -> None:
        self.grants = list(grants)

    def send(self, msg) -> None:
        pass

    def recv(self):
        return self.grants.pop(0)


def _loop_after(frames):
    """A frontend's loop whose engine output has brought `frames` frames, each
    read and handled, and whose next request is released and not read yet."""
    out = "engine->frontend:output#dp0"
    grant = {out: [(k, k + 0.5) for k in range(frames)], HTTP: [(0, frames + 0.5)]}
    rt = LPRuntime(FRONTEND, TABLE, _Scripted((frames + 1.0, grant), (INF, {})))
    for k in range(frames):
        rt.check_arrival(out, k + 0.5, k)
    with rt.lock:
        for k in range(frames):
            rt.count_done_locked(out, k)
    rt.advance_to(frames + 1.0)
    clock.install(rt)
    return rt, CompassEventLoop()


def test_naming_the_unread_request_costs_the_same_however_many_frames_came_before():
    """While a released request is unread, the loop names it at each idle point
    (`CompassEventLoop.unread`)."""
    costs = []
    for frames in (10, 50_000):
        rt, loop = _loop_after(frames)
        try:
            assert loop.unread() == (0, HTTP)
            best = math.inf
            for _ in range(3):
                start = time.perf_counter()
                for _ in range(200):
                    loop.unread()
                best = min(best, time.perf_counter() - start)
            costs.append(best / 200 * 1e6)
        finally:
            rt.next_event(INF)
            loop.close()
            clock.install(None)
    assert (
        costs[1] < 5 * costs[0] + 5
    ), f"{costs[0]:.1f} us after 10 frames, {costs[1]:.1f} us after 50,000"


def test_a_stop_s_inf_grant_to_the_loop_s_own_charge_ends_its_run(monkeypatch):
    """A charge on the loop, a TAR, that a stop elsewhere answers with ``+inf``
    ends the loop's run as that grant to a select's request would: its clock
    stops at the charge's start and, with no uvicorn on it, the loop stops."""
    sent = []
    rt = LPRuntime(FRONTEND, TABLE, SimpleNamespace(send=sent.append, recv=lambda: (INF, {})))
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    loop = CompassEventLoop()
    loop.call_soon(charge, 0.5)
    loop.run_forever()
    assert sent == [("TAR", 0.5, [], INF)]
    assert (rt.now, rt.in_run, loop.ended[0], loop.stopped) == (INF, False, 0.0, None)
    loop.close()


def test_a_stop_signal_after_the_run_s_end_cancels_what_uvicorn_still_serves(
    run, caplog, monkeypatch
):
    """A stop elsewhere, frontend-P's, ends this frontend's run at the ``+inf``
    grant with a request still open, which no grant can finish now: uvicorn's
    shutdown would wait on it for ever. The stop signal the server takes then
    cancels it, as uvicorn's graceful timeout would, so the server leaves, and
    the loop names that signal and what it cancelled (`after_end`)."""
    monkeypatch.setattr(logging.getLogger("uvicorn"), "propagate", True)
    stamps, entered, loops = queue.Queue(), threading.Event(), []

    async def app(scope, receive, send):
        loops.append(asyncio.get_running_loop())
        entered.set()
        await asyncio.Event().wait()  # an engine output no grant will bring

    server = uvicorn.Server(
        uvicorn.Config(
            HttpChannel(app, _stamp),
            host="127.0.0.1",
            port=0,
            loop="atom.utils.compass_loop:CompassEventLoop",
            lifespan="off",
            log_config=None,
        )
    )
    # The traffic LP stamps the request, then idles: once the app holds it,
    # every LP waits and the run finishes, +inf to the frontend.
    traffic = _traffic(run, stamps, before_ner=lambda: None)
    arrival, seq = stamps.get(timeout=10)

    def client():
        _until(lambda: server.started and run.rt.is_released(HTTP, seq))
        port = server.servers[0].sockets[0].getsockname()[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", "/", headers={"x-test-stamp": f"{arrival!r} {seq}"})
        assert entered.wait(10)
        _until(lambda: "Waiting for connections to close. (CTRL+C to force quit)"
               in caplog.messages)
        os.kill(os.getpid(), signal.SIGTERM)
        with contextlib.suppress(OSError, http.client.HTTPException):
            conn.getresponse().read()
        conn.close()

    thread = threading.Thread(target=client, daemon=True)
    thread.start()
    with caplog.at_level(logging.INFO, "uvicorn.error"):
        server.run()
    thread.join(10)
    traffic.join(10)
    assert not thread.is_alive()
    assert run.rt.now == INF
    assert (loops[0].stopped, loops[0].after_end) == (
        None,
        {"signal": "SIGTERM", "cancelled": 1},
    )


# ---------------------------------------------------------------------------
# COMPASS_HTTP_INTAKE_UVLOOP=1: the intake follows a uvloop loop's iterations.


def _uvloop_entered(run, monkeypatch, tmp_path, sizes, value="1", new=False):
    """The (seq, LP time) each request of a same-instant burst of bodies of
    `sizes` bytes enters the app at under COMPASS_HTTP_INTAKE_UVLOOP=`value`
    and the send order, an intake of 2 ms + 1 us a byte, every request on an
    established connection (`new` False) or a new one; and that arrival."""
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, value)
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: new)
    return _entered_in_turns(run, monkeypatch, tmp_path, sizes)


def test_under_uvloop_a_small_burst_is_read_in_one_poll_and_goes_on_at_its_end(
    run, monkeypatch, tmp_path
):
    # One poll phase reads the four bodies (each under the h11 mark) as sent,
    # charging each read its intake; the four go on together at its end, in
    # that order, where one turn a request let each go on at its own charge.
    sizes = [3000, 1000, 2000, 1500]
    entered, arrival = _uvloop_entered(run, monkeypatch, tmp_path, sizes)
    end = arrival + sum(2e-3 + 1e-6 * s for s in sizes)
    print(f"\n  app entered {entered}")
    assert [seq for seq, _ in entered] == [0, 1, 2, 3]
    assert [t for _, t in entered] == pytest.approx([end] * 4)


@pytest.mark.parametrize("value", ["0", ""])
def test_uvloop_off_keeps_one_turn_a_request(run, monkeypatch, tmp_path, value):
    sizes = [3000, 1000, 2000, 1500]
    entered, arrival = _uvloop_entered(run, monkeypatch, tmp_path, sizes, value)
    at, t = [], arrival
    for s in sizes:
        t += 2e-3 + 1e-6 * s
        at.append(t)
    assert [seq for seq, _ in entered] == [0, 1, 2, 3]
    assert [t for _, t in entered] == pytest.approx(at)


@pytest.mark.parametrize(
    "splits", [(4, 1), (1, 4)], ids=["first split", "second split"]
)
def test_under_uvloop_requests_going_on_together_read_their_bodies_in_turn_order(
    run, monkeypatch, tmp_path, splits
):
    # Requests 0 and 1 are read in one poll phase and go on together. One's
    # body came off the harness's socket in four messages, the other's in one;
    # each app takes its body as one message, as uvicorn's receive hands over
    # every byte buffered, so an app that awaits once more on each receive
    # (Starlette's BaseHTTPMiddleware) has read both in turn order, whatever
    # the wall's split. Replayed as split, the one-message body was read first.
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV

    sizes, done = [4000, 1000], []

    async def app(scope, receive, send):
        seq = api_server._tracestate_stamp(scope)[1]
        got, more = 0, True
        while more:
            message = await receive()
            await asyncio.sleep(0)  # the middleware's own await on a receive
            got += len(message.get("body", b""))
            more = message.get("more_body", False)
        done.append((seq, got))

    def receives(seq):
        left = [sizes[seq] // splits[seq]] * splits[seq]

        async def receive():
            n = left.pop()
            more = bool(left)
            return {"type": "http.request", "body": b"x" * n, "more_body": more}

        return receive

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-6))
    _burst(run, monkeypatch, 2, app, receives=receives)
    print(f"\n  bodies read {done}")
    assert done == [(0, 4000), (1, 1000)]


def test_one_message_joins_a_split_body_and_keeps_one_ended_by_a_disconnect():
    from atom.utils.compass_loop import _one_message

    one = [{"type": "http.request", "body": b"ab", "more_body": False}]
    assert _one_message(one) is one
    split = [
        {"type": "http.request", "body": b"ab", "more_body": True},
        {"type": "http.request", "body": b"cd", "more_body": False},
    ]
    whole = {"type": "http.request", "body": b"abcd", "more_body": False}
    assert _one_message(split) == [whole]
    cut = [split[0], {"type": "http.disconnect"}]
    assert _one_message(cut) is cut


def test_under_uvloop_a_body_past_one_read_takes_one_read_an_iteration(
    run, monkeypatch, tmp_path
):
    # Request 0's 600000-byte body takes three reads, 256000 + 256000 + 88000
    # bytes, one an iteration; request 1's 1000 bytes are read in the first
    # poll phase, after request 0's first read, and it goes on at its end while
    # request 0 is still being read.
    sizes = [600000, 1000]
    entered, arrival = _uvloop_entered(run, monkeypatch, tmp_path, sizes)
    t1 = arrival + (2e-3 + 1e-6 * 256000) + (2e-3 + 1e-6 * 1000)
    t3 = t1 + 1e-6 * 256000 + 1e-6 * 88000
    print(f"\n  app entered {entered}")
    assert [seq for seq, _ in entered] == [1, 0]
    assert [t for _, t in entered] == pytest.approx([t1, t3])


def test_under_uvloop_the_idle_charge_and_a_request_released_inside_a_poll(
    run, monkeypatch, tmp_path
):
    # Requests 0 and 1 arrive together and are read in one poll phase: 0 finds
    # no intake under way (idle_s), 1 follows it (fixed_s); both go on at its
    # end. Request 2 arrives a second later on an idle loop (idle_s); request 3
    # arrives inside request 2's read and is read in the next poll (fixed_s).
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    fixed, per_byte, idle = 2e-3, 1e-6, 5e-4
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte, idle))
    sends, stamps = [0.0, 0.0, 1.0, 1.0001], queue.Queue()

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for at in sends:
            rt.advance_to(at)
            stamps.put(rt.stamp_send(HTTP))
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    arrivals = [at + TABLE.lookahead(HTTP) for at in sends]
    sizes, entered = [1000, 3000, 2000, 4000], {}

    async def app(scope, receive, send):
        entered[_stamp(scope)[1]] = asyncio.get_running_loop().time()

    def request(seq):
        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", b"%r %d" % (arrivals[seq], seq))],
        }

        async def receive():
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return scope, receive, None

    async def go():
        channel = HttpChannel(app, _stamp)
        await asyncio.gather(*(channel(*request(seq)) for seq in range(len(sends))))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(10)
    loop.close()
    assert [stamps.get(timeout=10) for _ in sends] == list(zip(arrivals, range(4)))
    e1 = arrivals[0] + idle + sizes[0] * per_byte + fixed + sizes[1] * per_byte
    e2 = arrivals[2] + idle + sizes[2] * per_byte
    e3 = e2 + fixed + sizes[3] * per_byte
    print(f"\n  app entered at {entered}")
    assert [entered[seq] for seq in range(4)] == pytest.approx([e1, e1, e2, e3])


def test_under_uvloop_a_request_released_unread_is_read_in_the_next_poll_however_late(
    run, monkeypatch, tmp_path
):
    # Request 0's 600000-byte body takes three reads, one a poll phase; request
    # 1 arrives inside the first and is read in the second, though its bytes
    # reach the loop half a wall second after the clock released it: the loop
    # is not idle while it is unread, so the second phase waits for it. Before,
    # the phases went on without it and read it in whichever phase came after
    # its bytes, here after all three.
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    fixed, per_byte = 2e-3, 1e-6
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte))
    sends, stamps = [0.0, 1e-4], queue.Queue()

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for at in sends:
            rt.advance_to(at)
            stamps.put(rt.stamp_send(HTTP))
        rt.next_event(INF)
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    arrivals = [at + TABLE.lookahead(HTTP) for at in sends]
    sizes, entered = [600000, 1000], {}

    async def app(scope, receive, send):
        entered[_stamp(scope)[1]] = asyncio.get_running_loop().time()

    def request(seq):
        scope = {
            "type": "http",
            "headers": [(b"x-test-stamp", b"%r %d" % (arrivals[seq], seq))],
        }

        async def receive():
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        return scope, receive, None

    loop = CompassEventLoop()

    async def go():
        channel = HttpChannel(app, _stamp)
        late = loop.create_future()
        threading.Timer(0.5, loop.call_soon_threadsafe, (late.set_result, None)).start()

        async def second():
            await late  # its bytes come half a wall second on
            await channel(*request(1))

        await asyncio.gather(channel(*request(0)), second())

    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(10)
    loop.close()
    assert [stamps.get(timeout=10) for _ in sends] == list(zip(arrivals, range(2)))
    first = arrivals[0] + fixed + 256000 * per_byte
    e1 = first + 256000 * per_byte + fixed + sizes[1] * per_byte
    e0 = e1 + 88000 * per_byte
    print(f"\n  app entered at {entered}")
    assert [entered[seq] for seq in range(2)] == pytest.approx([e0, e1])


def test_under_uvloop_each_read_takes_the_interpreter_lock(run, monkeypatch, tmp_path):
    # COMPASS_TOKENIZER_GIL=1: a poll phase's reads are the loop's own work and
    # hold the lock, each waiting for it as a turn's intake does; here the lock
    # is taken 1 ms before each section can start.
    from atom.utils.compass_loop import GIL_ENV

    monkeypatch.setenv(GIL_ENV, "1")
    monkeypatch.setattr(Station, "hold", lambda self, t, d: t + 1e-3 + d)
    sizes = [3000, 1000]
    entered, arrival = _uvloop_entered(run, monkeypatch, tmp_path, sizes)
    end = arrival + sum(1e-3 + 2e-3 + 1e-6 * s for s in sizes)
    assert [seq for seq, _ in entered] == [0, 1]
    assert [t for _, t in entered] == pytest.approx([end] * 2)


def test_uv_reads_take_one_read_past_the_h11_mark_and_none_while_paused():
    from atom.utils.compass_loop import H11_HIGH_WATER, UV_READ_BYTES, uv_reads

    assert UV_READ_BYTES == 256000 and H11_HIGH_WATER == 65536
    assert uv_reads(0) == []
    assert uv_reads(1500) == [1500]
    assert uv_reads(65536) == [65536]
    assert uv_reads(200000) == [200000]
    assert uv_reads(600000) == [256000]
    assert uv_reads(30000, unconsumed=30000) == [30000]
    assert uv_reads(1000, unconsumed=65537) == []


@pytest.mark.parametrize("value", ["2", "yes", "on"])
def test_an_unknown_uvloop_value_is_refused(monkeypatch, value):
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, intake_uvloop

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, value)
    with pytest.raises(ValueError, match=INTAKE_UVLOOP_ENV):
        intake_uvloop()


def test_under_uvloop_relays_still_take_decode_s_loop_one_service_at_a_time(monkeypatch):
    # The switch covers HTTP requests only: decode's relayed ones keep their
    # turns, each relay's service charged behind those ahead of it.
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    service = {0: 4e-3, 1: 2e-3, 3: 3e-3}

    def bodies(k, arrival):
        params = {"compass": f"a:{arrival!r};s:{k}"}
        if k in service:
            params[carriers.RELAY_SERVICE] = service[k]
        return json.dumps({"kv_transfer_params": params}).encode()

    entered, lookahead = _relayed_to_decode([0.0, 0.0, 0.0, 1.0], bodies)
    t0, t1 = lookahead, 1.0 + lookahead
    assert [k for k, _ in entered] == [2, 1, 0, 3]
    assert [t for _, t in entered] == pytest.approx(
        [t0, t0 + 2e-3, t0 + 2e-3 + 4e-3, t1 + 3e-3]
    )


def test_under_uvloop_new_connections_are_accepted_one_a_poll_phase(
    run, monkeypatch, tmp_path
):
    # Three requests at once on new connections: the first poll phase accepts
    # request 0 and reads nothing; each later one accepts the next and reads
    # the one accepted before it, so each goes on one read after the last.
    sizes = [1000, 1000, 1000]
    entered, arrival = _uvloop_entered(run, monkeypatch, tmp_path, sizes, new=True)
    t1 = arrival + 2e-3 + 1e-3
    assert [seq for seq, _ in entered] == [0, 1, 2]
    assert [t for _, t in entered] == pytest.approx([t1, t1 + 3e-3, t1 + 6e-3])


def test_without_the_router_pool_a_connection_idle_up_to_50_s_is_reused_the_last_first(monkeypatch):
    # COMPASS_ROUTER_POOL unset: the uvloop intake keeps the router's pool
    # itself, with atomesh's 50 s idle drop (strictly longer expires) and no
    # server-side close; the connection idled last goes first.
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, ROUTER_POOL_ENV, ROUTER_POOL_IDLE_S

    assert ROUTER_POOL_IDLE_S == 50.0
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.delenv(ROUTER_POOL_ENV, raising=False)
    channel = HttpChannel(lambda *a: None, _stamp)
    k = [("ch", i) for i in range(6)]
    assert channel._connection(0.0, k[0]) is True and channel._connection(0.0, k[1]) is True
    channel.uv_pool.give(channel.uv_conns.pop(k[0]), 1.0)
    channel.uv_pool.give(channel.uv_conns.pop(k[1]), 2.0)
    assert channel._connection(51.0, k[2]) is False and channel.uv_conns[k[2]] == 1
    assert channel._connection(52.0, k[3]) is True  # connection 0 idle 51 s: dropped
    channel.uv_pool.give(channel.uv_conns.pop(k[2]), 60.0)
    assert channel._connection(110.0, k[4]) is False  # idle exactly 50 s: kept
    assert channel._connection(110.0, k[5]) is True


def test_under_the_router_pool_its_mark_is_the_connection(monkeypatch):
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, ROUTER_POOL_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(ROUTER_POOL_ENV, "1")
    channel = HttpChannel(lambda *a: None, _stamp)
    channel.pool_marks[("ch", 0)] = (False, 3)
    channel.pool_marks[("ch", 1)] = (True, 4)
    assert channel._connection(0.0, ("ch", 0)) is False
    assert channel._connection(0.0, ("ch", 1)) is True
    assert channel._connection(0.0, ("ch", 2)) is True  # no mark: new
    assert channel.uv_conns == {}  # its own pool stays unused


def test_under_uvloop_and_the_router_pool_a_pooled_burst_is_read_in_one_phase(
    run, monkeypatch, tmp_path
):
    # The router pool gives every request an established connection (its marks
    # drive the accept model): the burst is read in one poll phase.
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, ROUTER_POOL_ENV, RouterPool

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(ROUTER_POOL_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(RouterPool, "take", lambda self, t: (False, 0))
    sizes = [1000, 1000, 1000]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes)
    end = arrival + 3 * (2e-3 + 1e-3)
    assert [seq for seq, _ in entered] == [0, 1, 2]
    assert [t for _, t in entered] == pytest.approx([end] * 3)


def test_under_uvloop_and_the_router_pool_an_empty_pool_accepts_one_a_phase(
    run, monkeypatch, tmp_path
):
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, ROUTER_POOL_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(ROUTER_POOL_ENV, "1")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    sizes = [1000, 1000, 1000]
    entered, arrival = _entered_in_turns(run, monkeypatch, tmp_path, sizes)
    t1 = arrival + 2e-3 + 1e-3
    assert [t for _, t in entered] == pytest.approx([t1, t1 + 3e-3, t1 + 6e-3])


def test_under_uvloop_steps_the_two_later_steps_take_their_share_on_the_loop(
    run, monkeypatch, tmp_path
):
    # COMPASS_HTTP_INTAKE_UVLOOP_STEPS=0.25,0.25: each first read takes half of
    # fixed_s (1 ms), the template result's resume and the tokenizer result's a
    # quarter each (0.5 ms), on the loop as they run, behind what is due first:
    # both reads (to 2 ms), both template resumes (to 3 ms), then each tokenizer
    # resume, which hands its request on (3.5 and 4 ms).
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, INTAKE_UVLOOP_STEPS_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_UVLOOP_STEPS_ENV, "0.25,0.25")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 0.0))
    sent = {}

    async def app(scope, receive, send):
        loop, seq = asyncio.get_running_loop(), api_server._tracestate_stamp(scope)[1]

        def apply_chat_template():
            return None

        def do_preprocess():
            return None

        await loop.run_in_executor(None, apply_chat_template)
        await loop.run_in_executor(None, do_preprocess)
        sent[seq] = loop.time()

    arrival = _burst(run, monkeypatch, 2, app)
    assert [sent[k] for k in range(2)] == pytest.approx([arrival + 3.5e-3, arrival + 4e-3])


@pytest.mark.parametrize("value", ["0.5", "0.6,0.6", "a,b", "-0.1,0.2"])
def test_bad_uvloop_step_shares_are_refused(monkeypatch, value):
    from atom.utils.compass_loop import INTAKE_UVLOOP_STEPS_ENV, intake_uvloop_steps

    monkeypatch.setenv(INTAKE_UVLOOP_STEPS_ENV, value)
    with pytest.raises(ValueError, match=INTAKE_UVLOOP_STEPS_ENV):
        intake_uvloop_steps()


@pytest.mark.parametrize("value, want", [("pooled", False), ("new", True)])
def test_a_stated_uvloop_connection_rule_overrides_the_router_pool(monkeypatch, value, want):
    from atom.utils.compass_loop import INTAKE_UVLOOP_CONN_ENV, INTAKE_UVLOOP_ENV, ROUTER_POOL_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_UVLOOP_CONN_ENV, value)
    monkeypatch.setenv(ROUTER_POOL_ENV, "1")
    channel = HttpChannel(lambda *a: None, _stamp)
    channel.pool_marks[("ch", 0)] = (not want, 0)
    assert channel._connection(1.0, ("ch", 0)) is want
    assert channel._connection(100.0, ("ch", 1)) is want


def test_an_unknown_uvloop_connection_rule_is_refused(monkeypatch):
    from atom.utils.compass_loop import INTAKE_UVLOOP_CONN_ENV, intake_uvloop_conn

    monkeypatch.setenv(INTAKE_UVLOOP_CONN_ENV, "reuse")
    with pytest.raises(ValueError, match=INTAKE_UVLOOP_CONN_ENV):
        intake_uvloop_conn()


def test_under_uvloop_steps_a_poll_phase_waits_for_the_ready_phase_s_steps(
    run, monkeypatch, tmp_path
):
    # Two requests on new connections, steps 0.25,0.25 of a 2 ms fixed_s: phase
    # 1 accepts request 0, phase 2 accepts 1 and reads 0 (1 ms); request 0's
    # template and tokenizer steps (0.5 ms each) run before phase 3 reads
    # request 1, so 0 is handed on at 2 ms and 1 at 4 ms.
    from atom.utils.compass_loop import INTAKE_UVLOOP_ENV, INTAKE_UVLOOP_STEPS_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.setenv(INTAKE_UVLOOP_STEPS_ENV, "0.25,0.25")
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: True)
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 0.0))
    sent = {}

    async def app(scope, receive, send):
        loop, seq = asyncio.get_running_loop(), api_server._tracestate_stamp(scope)[1]

        def apply_chat_template():
            return None

        def do_preprocess():
            return None

        await loop.run_in_executor(None, apply_chat_template)
        await loop.run_in_executor(None, do_preprocess)
        sent[seq] = loop.time()

    arrival = _burst(run, monkeypatch, 2, app)
    assert [sent[k] for k in range(2)] == pytest.approx([arrival + 2e-3, arrival + 4e-3])


# ---- COMPASS_HTTP_INTAKE_UVLOOP_BYTES (#3720 item 56) ----


@pytest.mark.parametrize("value", ["0.5,0.5", "a,b,c", "-0.1,0.6,0.5", "0.2,0.3,0.6", "1", "nan,0.5,0.5"])
def test_bad_uvloop_byte_shares_are_refused(monkeypatch, value):
    from atom.utils.compass_loop import INTAKE_UVLOOP_BYTES_ENV, intake_uvloop_bytes

    monkeypatch.setenv(INTAKE_UVLOOP_BYTES_ENV, value)
    with pytest.raises(ValueError, match=INTAKE_UVLOOP_BYTES_ENV):
        intake_uvloop_bytes()


def test_uvloop_byte_shares_are_off_unless_set(monkeypatch):
    from atom.utils.compass_loop import INTAKE_UVLOOP_BYTES_ENV, INTAKE_UVLOOP_ENV, intake_uvloop_bytes

    monkeypatch.delenv(INTAKE_UVLOOP_BYTES_ENV, raising=False)
    assert intake_uvloop_bytes() is None
    monkeypatch.setenv(INTAKE_UVLOOP_BYTES_ENV, "")
    assert intake_uvloop_bytes() is None
    monkeypatch.setenv(INTAKE_UVLOOP_BYTES_ENV, "0.25,0.5,0.25")
    assert intake_uvloop_bytes() == (0.25, 0.5, 0.25)
    monkeypatch.delenv(INTAKE_UVLOOP_ENV, raising=False)
    assert HttpChannel(lambda *a: None, _stamp).uv_bytes is None  # only under the uvloop intake
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    assert HttpChannel(lambda *a: None, _stamp).uv_bytes == (0.25, 0.5, 0.25)


def _bytes_run(run, monkeypatch, tmp_path, value, sizes, steps=None, steps3=None):
    """One burst of len(sizes) requests under the uvloop intake (fixed_s 2 ms, per_byte_s 1 us/B, idle 2 ms), established
    connections, COMPASS_HTTP_INTAKE_UVLOOP_BYTES=`value` (None: unset); returns (app entered, template resumed, sent) by
    seq, relative to the arrival."""
    from atom.utils.compass_loop import INTAKE_UVLOOP_BYTES_ENV, INTAKE_UVLOOP_ENV, INTAKE_UVLOOP_STEPS_ENV

    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    if value is None:
        monkeypatch.delenv(INTAKE_UVLOOP_BYTES_ENV, raising=False)
    else:
        monkeypatch.setenv(INTAKE_UVLOOP_BYTES_ENV, value)
    if steps is None:
        monkeypatch.delenv(INTAKE_UVLOOP_STEPS_ENV, raising=False)
    else:
        monkeypatch.setenv(INTAKE_UVLOOP_STEPS_ENV, steps)
    from atom.utils.compass_loop import INTAKE_UVLOOP_STEPS3_ENV

    if steps3 is None:
        monkeypatch.delenv(INTAKE_UVLOOP_STEPS3_ENV, raising=False)
    else:
        monkeypatch.setenv(INTAKE_UVLOOP_STEPS3_ENV, steps3)
    monkeypatch.setenv(INTAKE_ORDER_ENV, "send")
    monkeypatch.setattr(HttpChannel, "_connection", lambda self, arrival, key: False)
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-6, 2e-3))
    got = {}

    async def app(scope, receive, send):
        loop, seq = asyncio.get_running_loop(), api_server._tracestate_stamp(scope)[1]
        entered = loop.time()

        def apply_chat_template():
            return None

        def do_preprocess():
            return None

        await loop.run_in_executor(None, apply_chat_template)
        resumed = loop.time()
        await loop.run_in_executor(None, do_preprocess)
        got[seq] = (entered, resumed, loop.time())

    arrival = _burst(run, monkeypatch, len(sizes), app, dict(enumerate(sizes)))
    return {k: tuple(x - arrival for x in v) for k, v in got.items()}


@pytest.mark.parametrize(
    "value, want", [(None, (3e-3, 3e-3, 3e-3)), ("0.25,0.5,0.25", (2.75e-3, 2.75e-3, 3e-3))], ids=["unset", "0.25,0.5,0.25"]
)
def test_under_uvloop_bytes_a_bodys_per_byte_moves_to_its_ready_and_tokenizer_steps(run, monkeypatch, tmp_path, value, want):
    # One 1000-byte body, per_byte_s 1 us/B (1 ms in all): unset, its read takes idle 2 ms + 1 ms and the app goes on at 3
    # ms; with 0.25,0.5,0.25 the read takes 2 + 0.25 ms, the ready step 0.5 ms (app at 2.75 ms), the tokenizer-result
    # step 0.25 ms: handed on at 3 ms either way (the request's charge conserved).
    got = _bytes_run(run, monkeypatch, tmp_path, value, [1000])
    assert got[0] == pytest.approx(want)


@pytest.mark.parametrize("value", [None, "0.2,0.7,0.1"], ids=["unset", "0.2,0.7,0.1"])
def test_under_uvloop_bytes_the_charge_is_conserved_and_steps_add_their_fixed_share(run, monkeypatch, tmp_path, value):
    # Bodies of 300000 B (two reads: 256000, then 44000 in a later phase) and 1000 B, STEPS 0.25,0.25 of fixed 2 ms: the
    # last request is handed on at the same instant with and without the byte shares (each request's loop work is the
    # same, only placed later); unset, the small body's app waits behind the big body's whole per-byte first read
    # (256 ms), with 0.2 on the reads only behind a fifth of it.
    got = _bytes_run(run, monkeypatch, tmp_path, value, [300000, 1000], steps="0.25,0.25")
    total = 2 * 2e-3 + 1e-6 * (300000 + 1000)
    assert max(v[2] for v in got.values()) == pytest.approx(total)
    if value is None:
        assert got[1][0] > 0.256
    else:
        assert got[1][0] < 0.06


def test_under_uvloop_bytes_the_tokenizer_step_charges_its_requests_bytes():
    from types import SimpleNamespace

    from atom.utils.compass_loop import SimExecutor

    ex = SimExecutor.__new__(SimExecutor)
    ex.kinds, ex.body_bytes = {1: "do_preprocess", 2: "apply_chat_template", 3: "do_preprocess"}, {1: 1000, 2: 1000, 3: 500}
    ex.loop = SimpleNamespace(uv_step_s=None, uv_bytes_d=2e-7)
    assert ex._uv_step(1) == pytest.approx(2e-4)
    assert ex._uv_step(2) == 0.0  # the template step carries no byte share
    ex.loop = SimpleNamespace(uv_step_s=(1e-3, 3e-3), uv_bytes_d=2e-7)
    assert ex._uv_step(3) == pytest.approx(3e-3 + 1e-4)
    ex.kinds, ex.body_bytes = {4: "do_preprocess"}, {}
    ex.loop = SimpleNamespace(uv_step_s=(1e-3, 3e-3), uv_bytes_d=None)
    assert ex._uv_step(4) == 3e-3  # unset: STEPS alone, as before


# ---- COMPASS_HTTP_INTAKE_UVLOOP_STEPS3 (#3720 item 56) ----


@pytest.mark.parametrize("value", ["0.5,0.5", "a,b,c", "-0.1,0.2,0.2", "0.5,0.3,0.3", "1.5,0,0"])
def test_bad_uvloop_steps3_shares_are_refused(monkeypatch, value):
    from atom.utils.compass_loop import INTAKE_UVLOOP_STEPS3_ENV, INTAKE_UVLOOP_STEPS_ENV, intake_uvloop_steps3

    monkeypatch.delenv(INTAKE_UVLOOP_STEPS_ENV, raising=False)
    monkeypatch.setenv(INTAKE_UVLOOP_STEPS3_ENV, value)
    with pytest.raises(ValueError, match=INTAKE_UVLOOP_STEPS3_ENV):
        intake_uvloop_steps3()


def test_uvloop_steps3_is_off_unless_set_and_not_beside_steps(monkeypatch):
    from atom.utils.compass_loop import INTAKE_UVLOOP_STEPS3_ENV, INTAKE_UVLOOP_STEPS_ENV, intake_uvloop_steps3

    monkeypatch.delenv(INTAKE_UVLOOP_STEPS_ENV, raising=False)
    monkeypatch.delenv(INTAKE_UVLOOP_STEPS3_ENV, raising=False)
    assert intake_uvloop_steps3() is None
    monkeypatch.setenv(INTAKE_UVLOOP_STEPS3_ENV, "0.25,0.25,0.25")
    assert intake_uvloop_steps3() == (0.25, 0.25, 0.25)
    monkeypatch.setenv(INTAKE_UVLOOP_STEPS_ENV, "0.25,0.25")
    with pytest.raises(ValueError, match="both set"):
        intake_uvloop_steps3()


@pytest.mark.parametrize(
    "value, want",
    [(None, (2.0e-3, 2.5e-3, 3.0e-3)), ("0.25,0.5,0.25", (1.75e-3, 2.25e-3, 3.0e-3))],
    ids=["steps3", "steps3+bytes"],
)
def test_under_uvloop_steps3_the_ready_step_takes_its_share_of_fixed_s(run, monkeypatch, tmp_path, value, want):
    # One 1000-byte body, fixed_s = idle_s 2 ms, per_byte_s 1 us/B, STEPS3 0.25,0.25,0.25: the first read takes 0.5 ms of
    # fixed + its bytes (1 ms), the ready step 0.5 ms (app at 2 ms), the template step 0.5 ms (2.5 ms), the tokenizer step
    # 0.5 ms (3 ms). With BYTES 0.25,0.5,0.25 too: read 0.5 + 0.25, ready 0.5 + 0.5 (app at 1.75 ms), template 0.5 (2.25
    # ms), tokenizer 0.5 + 0.25 (3 ms). Handed on at fixed + per-byte = 3 ms in both (conserved).
    got = _bytes_run(run, monkeypatch, tmp_path, value, [1000], steps3="0.25,0.25,0.25")
    assert got[0] == pytest.approx(want)

