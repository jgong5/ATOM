# SPDX-License-Identifier: MIT
"""``--api-server-count N`` on a simulated server: each front-end worker's loop
priced in the one frontend LP (`atom.utils.compass_loop.Lanes`).

A real server above one worker runs N processes on the public port, each its
own event loop, and a hub that owns the engine (``frontend_workers.py``); the
kernel spreads connections over the workers' ``SO_REUSEPORT`` sockets. A
simulated one serves the port from its one process (`compass_run.api_servers`)
and prices each worker's loop as a lane: what a request costs its worker's
loop queues behind that worker's earlier work only, and the workers run side
by side. At one worker there is no lane, and the loop is as it was.

Without a driver, as `test_compass_event_loop.py`: the lanes' bookkeeping; a
loop's steps under a busy worker; bursts and relays taken in on several
workers; streamed events charged on their worker; and a smoke, a frontend
streaming 96 requests at one and at four workers, whose per-worker split and
latencies it prints.
"""

import asyncio
import json
import math
import queue
import statistics
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from atom.compass import carriers, clock_transport
from atom.compass import run as compass_run
from atom.compass.clock import (
    NER,
    ClockAuthority,
    LpId,
    prefill_decode_table,
    single_engine_table,
)
from atom.entrypoints.openai import api_server
from atom.utils import clock, compass_loop
from atom.utils.clock import LPRuntime
from atom.utils.compass_loop import (
    ASSIGN_ENV,
    LANE,
    POOL_IDLE_ENV,
    SEED_ENV,
    CompassEventLoop,
    HttpChannel,
    Lanes,
    set_api_servers,
    wrap_decode,
    wrap_encode,
)

TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)
TRAFFIC, FRONTEND, ENGINE = LpId("traffic"), LpId("frontend"), LpId("engine")
HTTP = "traffic->frontend:http"
INF = math.inf


@pytest.fixture
def workers():
    """Sets the workers the next loop prices; one again after the test."""
    yield set_api_servers
    set_api_servers(1)


@pytest.fixture
def run(monkeypatch, workers):
    """Traffic, frontend and engine on a co-hosted authority, the frontend's
    runtime installed; the engine idles."""
    endpoint = f"inproc:test-api-lanes-{uuid.uuid4().hex}"
    server = clock_transport.serve(ClockAuthority(TABLE), endpoint)
    clock_transport.connect(ENGINE, endpoint).send((NER, INF, [], INF))
    rt = LPRuntime(FRONTEND, TABLE, clock_transport.connect(FRONTEND, endpoint))
    rt.start_run()
    clock.install(rt)
    try:
        yield SimpleNamespace(rt=rt, endpoint=endpoint)
    finally:
        clock.install(None)
        server.close()


def _by_index(monkeypatch) -> None:
    """Connection `c` lands on worker ``c mod n``, a request `s` on ``s mod n``."""
    monkeypatch.setattr(Lanes, "_hashed", lambda self, kind, i: i % self.n)


def _idle_traffic(run) -> None:
    clock_transport.connect(TRAFFIC, run.endpoint).send((NER, INF, [], INF))


# --- the lanes' bookkeeping ---------------------------------------------------


@pytest.mark.parametrize("n", [0, -1, 1.5, "4"])
def test_a_worker_count_below_one_or_not_whole_is_refused(workers, n):
    with pytest.raises(ValueError, match="--api-server-count"):
        workers(n)


def test_lanes_price_workers_above_one_only():
    with pytest.raises(ValueError, match="above one"):
        Lanes(1, "frontend")


def test_new_connections_spread_by_hash_and_a_request_reuses_the_latest_idle_one(
    monkeypatch,
):
    monkeypatch.delenv(ASSIGN_ENV, raising=False)
    lanes = Lanes(4, "frontend-D")
    got = [lanes.assign(seq, 0.0) for seq in range(8)]
    assert got == lanes.worker_of_conn and len(lanes.worker_of_conn) == 8
    assert sum(lanes.requests) == 8
    lanes.release(3, 1.0)
    lanes.release(5, 2.0)
    # The most recently idled connection first, as hyper's pool takes it.
    assert lanes.assign(8, 3.0) == got[5] and lanes.conn_of[8] == 5
    assert lanes.assign(9, 3.0) == got[3] and lanes.conn_of[9] == 3
    assert lanes.assign(10, 3.0) == lanes.worker_of_conn[8]
    # One marked new opens a connection even with one idle.
    lanes.release(10, 4.0)
    lanes.assign(11, 4.0, new=True)
    assert lanes.conn_of[11] == 9 and lanes.idle == [(8, 4.0)]


def test_a_connection_idle_past_the_pool_s_timeout_is_not_reused(monkeypatch):
    monkeypatch.setenv(POOL_IDLE_ENV, "50")
    lanes = Lanes(2, "frontend")
    lanes.assign(0, 0.0)
    lanes.release(0, 1.0)
    lanes.assign(1, 60.0)
    assert lanes.conn_of[1] == 1 and lanes.idle == []


@pytest.mark.parametrize("value", ["-1", "inf", "nan", "soon"])
def test_a_pool_timeout_that_is_no_finite_number_from_0_is_refused(monkeypatch, value):
    monkeypatch.setenv(POOL_IDLE_ENV, value)
    with pytest.raises(ValueError, match=POOL_IDLE_ENV):
        Lanes(2, "frontend")


def test_under_request_each_request_is_hashed_alone_and_opens_nothing(monkeypatch):
    monkeypatch.setenv(ASSIGN_ENV, "request")
    lanes = Lanes(4, "frontend")
    got = [lanes.assign(seq, 0.0) for seq in range(64)]
    assert got == [Lanes(4, "frontend")._hashed("request", s) for s in range(64)]
    assert set(got) == {0, 1, 2, 3} and lanes.worker_of_conn == []
    assert "connections" not in lanes.summary()


def test_an_unknown_assignment_is_refused(monkeypatch):
    monkeypatch.setenv(ASSIGN_ENV, "round_robin")
    with pytest.raises(ValueError, match=ASSIGN_ENV):
        Lanes(2, "frontend")


def test_the_seed_and_the_lp_name_move_the_spread_and_nothing_else_does(monkeypatch):
    def spread(name, seed=None):
        if seed is None:
            monkeypatch.delenv(SEED_ENV, raising=False)
        else:
            monkeypatch.setenv(SEED_ENV, seed)
        lanes = Lanes(4, name)
        return [lanes.assign(s, 0.0) for s in range(32)]

    assert spread("frontend-D") == spread("frontend-D")
    assert spread("frontend-D") != spread("frontend-D", "7")
    assert spread("frontend-D") != spread("frontend-D0")
    # 32 connections over 4 workers: every worker gets some.
    assert set(spread("frontend-D")) == {0, 1, 2, 3}


def test_a_worker_s_charges_queue_on_its_loop_and_other_workers_run_alongside():
    lanes = Lanes(2, "frontend")
    assert lanes.reserve(0, 0.0, 1.0) == 1.0
    assert lanes.reserve(0, 0.5, 1.0) == 2.0
    assert lanes.reserve(1, 0.5, 1.0) == 1.5
    assert lanes.reserve(0, 3.0, 0.5) == 3.5
    assert lanes.busy_s == [2.5, 1.0]


def test_under_the_lock_each_worker_holds_its_own():
    lanes = Lanes(2, "frontend")
    lanes.start(4, gil=True)
    assert [s.gil for s in lanes.stations] == [True, True]
    # A tokenizer job's locked section on worker 0 delays worker 0 alone.
    lanes.stations[0].hold(0.0, 2.0)
    assert lanes.reserve(0, 0.0, 1.0) == 3.0
    assert lanes.reserve(1, 0.0, 1.0) == 1.0


def test_the_summary_states_each_worker_s_requests_and_busy_seconds(monkeypatch):
    monkeypatch.delenv(ASSIGN_ENV, raising=False)
    _by_index(monkeypatch)
    lanes = Lanes(2, "frontend")
    for seq in range(3):
        lanes.reserve(lanes.assign(seq, 0.0), 0.0, 0.25)
    assert lanes.summary() == {
        "count": 2,
        "assign": "conn",
        "requests": [2, 1],
        "busy_s": [0.5, 0.25],
        "connections": 3,
    }


def test_the_run_summary_states_each_frontend_s_workers_since_the_last_client_run():
    hand_ins = {
        "frontend-D": {
            compass_run.API_SERVERS: {
                "count": 2,
                "assign": "conn",
                "requests": [5, 7],
                "busy_s": [1.5, 2.0],
                "connections": 9,
            }
        },
        "frontend-P": {},
    }
    since = {
        "frontend-D": {
            compass_run.API_SERVERS: {"requests": [2, 3], "busy_s": [0.5, 0.5]}
        }
    }
    assert compass_run.api_servers_seen(hand_ins, since) == {
        "frontend-D": {
            "count": 2,
            "assign": "conn",
            "requests": [3, 4],
            "busy_s": [1.0, 1.5],
            "connections": 9,
        }
    }
    assert compass_run.api_servers_seen({"frontend": {}}, {}) == {}


# --- the API server's count ---------------------------------------------------


def test_a_real_server_keeps_its_count_and_starts_its_workers(monkeypatch, workers):
    monkeypatch.delenv(compass_run.ENV, raising=False)
    args = SimpleNamespace(api_server_count=4)
    compass_run.api_servers(args)
    assert args.api_server_count == 4 and compass_loop.api_servers() == 1


def test_a_simulated_server_serves_its_workers_from_one_process(
    monkeypatch, tmp_path, workers
):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 1.0}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    args = SimpleNamespace(api_server_count=4)
    compass_run.api_servers(args)
    assert args.api_server_count == 1 and compass_loop.api_servers() == 4


def test_the_count_is_taken_off_the_api_server_s_main_as_its_engine_is_built(
    monkeypatch, tmp_path, workers
):
    """`run.frontend` runs inside ``main``'s engine construction: the count is
    read off ``main``'s frame, which then starts no worker."""
    from pathlib import Path

    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 1.0}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    monkeypatch.setenv(compass_run.API_SERVERS_ENV, "1")  # put back after

    def main():
        args = SimpleNamespace(api_server_count=4)
        building()
        return args

    def building():
        compass_run._take_api_servers(True, (Path(__file__), "main"))

    assert main().api_server_count == 1 and compass_loop.api_servers() == 4
    workers(1)
    compass_run._take_api_servers(True, (Path(__file__), "absent"))
    assert compass_loop.api_servers() == 1


def test_a_loop_of_one_worker_has_no_lanes_and_one_of_four_has_four(run, workers):
    _idle_traffic(run)
    loop = CompassEventLoop()
    assert loop.lanes is None
    loop.run_forever()
    loop.close()


# --- on the loop ----------------------------------------------------------------


def test_a_request_s_step_waits_for_its_busy_worker_and_the_others_run_on(run, workers):
    """A task's step whose worker is busy to 5 runs at 5; another worker's,
    and the hub's, at once."""
    _idle_traffic(run)
    workers(2)
    loop = CompassEventLoop()

    async def on(k):
        LANE.set(k)
        await asyncio.sleep(0)
        return loop.time()

    async def main():
        loop.lanes.free[0] = 5.0
        return await asyncio.gather(on(0), on(1), on(None))

    try:
        assert loop.run_until_complete(main()) == [5.0, 0.0, 0.0]
        loop.run_forever()
    finally:
        loop.close()


def test_a_charge_on_the_loop_reserves_its_worker_and_leaves_the_clock(run, workers):
    _idle_traffic(run)
    workers(2)
    loop = CompassEventLoop()
    decode = wrap_decode(lambda ids: "x" * len(ids), {"fixed_s": 0.5})

    async def on(k):
        LANE.set(k)
        decode([1, 2])
        at = loop.time()
        await asyncio.sleep(0)
        return at, loop.time()

    async def main():
        return await asyncio.gather(on(0), on(0), on(1))

    try:
        got = loop.run_until_complete(main())
        loop.run_forever()
    finally:
        loop.close()
    # Charged at 0 each, the two on worker 0 one after the other: each
    # task's next step comes at its own charge's end, worker 1's beside them.
    assert got == [(0.0, 0.5), (0.0, 1.0), (0.0, 0.5)]
    assert loop.lanes.busy_s == [1.0, 0.5] and run.rt.now == INF


def test_a_tokenizer_job_goes_on_its_worker_s_station(run, workers):
    """Two encodes on worker 0's one-server station queue; worker 1's runs
    beside them: each worker has its own pool."""
    _idle_traffic(run)
    workers(2)
    loop = CompassEventLoop()
    loop.executor._max_workers = 1
    encode = wrap_encode(list, {"fixed_s": 1.0})

    async def on(k):
        LANE.set(k)

        def do_preprocess():
            encode(range(3))

        await loop.run_in_executor(None, do_preprocess)
        return loop.time()

    async def main():
        await asyncio.sleep(0)  # the run starts at the loop's first select
        return await asyncio.gather(on(0), on(0), on(1))

    try:
        assert loop.run_until_complete(main()) == [1.0, 2.0, 1.0]
        loop.run_forever()
    finally:
        loop.close()


def _intake_run_file(monkeypatch, tmp_path, intake, per_event=None) -> None:
    run = {"bound_s": 600.0, "host": {}}
    if intake is not None:
        run["host"]["http_intake"] = dict(zip(("fixed_s", "per_byte_s"), intake))
    if per_event is not None:
        run["host"]["http_stream"] = {"per_event_s": per_event}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(path))


def _traffic(run, stamps: queue.Queue, n: int) -> threading.Thread:
    """The traffic LP: stamps `n` requests at 0, then idles to the finish,
    taking the stream back."""

    def body():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for _ in range(n):
            stamps.put(rt.stamp_send(HTTP))
        while rt.next_event(INF) < INF:
            pass
        rt.close()

    thread = threading.Thread(target=body, name="traffic", daemon=True)
    thread.start()
    return thread


def _burst(run, monkeypatch, n, app, sizes):
    """`n` stamped requests at one arrival, each of ``sizes[seq]`` bytes,
    through the served app; returns their arrival."""
    stamps = queue.Queue()
    traffic = _traffic(run, stamps, n)
    arrival = stamps.get(timeout=10)[0]
    for _ in range(n - 1):
        assert stamps.get(timeout=10)[0] == arrival
    monkeypatch.setattr(api_server, "app", app)
    served = api_server._served_app()

    def read(seq):
        async def receive():
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        tracestate = carriers.tracestate_with(None, arrival, seq).encode()
        scope = {"type": "http", "headers": [(b"tracestate", tracestate)]}
        return served(scope, receive, None)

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
    return arrival, loop


@pytest.mark.parametrize("n", [1, 4])
def test_a_burst_takes_each_worker_s_intakes_one_at_a_time_side_by_side(
    run, monkeypatch, tmp_path, workers, n
):
    """Eight requests at one instant, smallest body first: each worker takes
    its own in one after another, the workers side by side; at one worker the
    loop takes all eight in turn, as before."""
    _by_index(monkeypatch)
    workers(n)
    fixed, per_byte = 2e-3, 1e-6
    _intake_run_file(monkeypatch, tmp_path, (fixed, per_byte))
    sizes = {s: 1000 * (8 - s) for s in range(8)}  # seq 7 smallest
    entered = []

    async def app(scope, receive, send):
        entered.append((LANE.get(), asyncio.get_running_loop().time()))

    arrival, loop = _burst(run, monkeypatch, 8, app, sizes)
    order = sorted(sizes, key=lambda s: (sizes[s], s))
    # Turn k opens connection k, on worker k mod n.
    want, at = [], [arrival] * n
    for k, seq in enumerate(order):
        w = k % n
        at[w] += fixed + per_byte * sizes[seq]
        want.append((None if n == 1 else w, at[w]))
    print(f"\n  entered {entered}")
    assert sorted(entered, key=lambda e: e[1]) == pytest.approx(
        sorted(want, key=lambda e: e[1])
    )
    if n > 1:
        assert loop.lanes.requests == [2, 2, 2, 2]


@pytest.mark.parametrize("n", [1, 2])
def test_streamed_events_are_charged_on_their_worker_s_loop(
    run, monkeypatch, tmp_path, workers, n
):
    """Two requests stream three events each, 1 ms an event: at two workers
    each one's events go out a millisecond apart side by side, at one they
    share the loop."""
    _by_index(monkeypatch)
    workers(n)
    _intake_run_file(monkeypatch, tmp_path, None, per_event=1e-3)
    stamped = {0: [], 1: []}

    async def app(scope, receive, send):
        sse = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": sse})
        for body in (b"data: {}\n\n",) * 3 + (b"data: [DONE]\n\n",):
            await send({"type": "http.response.body", "body": body, "more_body": True})

    stamps = queue.Queue()
    traffic = _traffic(run, stamps, 2)
    got = [stamps.get(timeout=10) for _ in range(2)]

    def serve(seq):
        async def send(message):
            if message["type"] == "http.response.body":
                line = message["body"].decode().partition("\n")[0]
                if (stamp := carriers.sse_stamp(line)) is not None:
                    stamped[seq].append(stamp[0])

        tracestate = carriers.tracestate_with(None, *got[seq]).encode()
        scope = {"type": "http", "headers": [(b"tracestate", tracestate)]}
        return HttpChannel(app, api_server._tracestate_stamp)(scope, _no_body, send)

    async def go():
        await asyncio.sleep(got[0][0])
        await asyncio.gather(*(serve(seq) for seq in range(2)))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    t0, stream = got[0][0], TABLE.lookahead("frontend->traffic:stream")
    print(f"\n  stamped {stamped}")
    if n == 2:
        events = [t0 + 1e-3, t0 + 2e-3, t0 + 3e-3, t0 + 3e-3]
        assert stamped[0] == pytest.approx([t + stream for t in events])
        assert stamped[1] == pytest.approx([t + stream for t in events])
    else:
        ends = sorted(stamped[0][:3] + stamped[1][:3])
        assert ends == pytest.approx([t0 + k * 1e-3 + stream for k in range(1, 7)])


async def _no_body():
    return {"type": "http.request", "body": b"", "more_body": False}


def _relayed_to_decode(sends, bodies):
    """frontend-D behind a router LP, as `test_compass_event_loop` drives it:
    a relay send at each LP time in `sends`, relay seq `k` with body
    ``bodies(k, arrival)``; returns each request's (seq, worker, time) as the
    app is entered, the relay's lookahead and the loop."""
    table = prefill_decode_table(
        admission_s=0.54e-3,
        ipc_s=0.001,
        stream_s=0.002,
        router_s=2.0**-12,
        kv_write_req_s=2.0**-10,
        router_in_s=2.0**-14,
    )
    relay, router, me = "router->frontend-D:relay", LpId("router"), LpId("frontend-D")
    endpoint = f"inproc:test-api-lanes-{uuid.uuid4().hex}"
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
        entered.append((carriers.relay_carried(body)[0][1], LANE.get(), loop.time()))

    def wire(body: bytes):
        parts = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return parts.pop(0) if parts else {"type": "http.disconnect"}

        return receive

    async def go():
        channel = HttpChannel(app, api_server._tracestate_stamp)
        scope = {"type": "http", "headers": []}
        return await asyncio.gather(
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
    return entered, lookahead, loop


def test_relays_in_flight_together_take_each_decode_worker_s_loop_apart(
    monkeypatch, workers
):
    """Relays 0-3 reach a decode server of two workers at one instant, serving
    4, 3, 2 and 1 ms: smallest service first, turn k opens connection k, on
    worker k mod 2. Each worker serves its relays one after another, and the
    two side by side, where one loop took 10 ms for all four
    (`test_compass_event_loop.test_relays_in_flight_together_take_decode_s_loop_one_service_at_a_time`).
    Relay 4 a second later reuses the connection idled last."""
    _by_index(monkeypatch)
    workers(2)
    service = {0: 4e-3, 1: 3e-3, 2: 2e-3, 3: 1e-3, 4: 1e-3}

    def bodies(k, arrival):
        params = {"compass": f"a:{arrival!r};s:{k}", carriers.RELAY_SERVICE: service[k]}
        return json.dumps({"kv_transfer_params": params}).encode()

    entered, lookahead, loop = _relayed_to_decode([0.0] * 4 + [1.0], bodies)
    t0, t1 = lookahead, 1.0 + lookahead
    print(f"\n  entered {entered}")
    assert [(k, w) for k, w, _ in entered] == [(3, 0), (2, 1), (1, 0), (0, 1), (4, 1)]
    assert [t for *_, t in entered] == pytest.approx(
        [t0 + 1e-3, t0 + 2e-3, t0 + 4e-3, t0 + 6e-3, t1 + 1e-3]
    )
    assert loop.lanes.requests == [2, 3]
    assert loop.lanes.busy_s == pytest.approx([4e-3, 7e-3])


# --- smoke ----------------------------------------------------------------------

#: The smoke's frontend: 96 requests, one every 10 ms, each a 200 kB body read
#: in at 1.2 ms + 12 ns a byte (r256's decode intake, #3720), tokenized on its
#: worker's pool, then 60 events 20 ms apart, as engine steps would stream them,
#: each event decoded on the loop (30 us) and written (300 us).
SMOKE = SimpleNamespace(
    requests=96,
    gap_s=0.010,
    body=200_000,
    intake=(1.2e-3, 12e-9),
    encode_s=2e-3,
    events=60,
    step_s=0.020,
    decode_s=30e-6,
    per_event_s=300e-6,
)


def smoke(run, monkeypatch, tmp_path, n: int, spec=SMOKE) -> dict:
    """A frontend of `n` workers serving `spec`'s requests from the traffic
    LP: each one's time to its first event and to its ``[DONE]``, each as the
    stream's stamps give it, the LP time at the finish, the wall seconds and
    the workers' summary."""
    if n > 1:
        set_api_servers(n)
    _intake_run_file(monkeypatch, tmp_path, spec.intake, per_event=spec.per_event_s)
    decode = wrap_decode(lambda ids: "x" * len(ids), {"fixed_s": spec.decode_s})
    encode = wrap_encode(list, {"fixed_s": spec.encode_s})
    sent = queue.Queue()

    def traffic():
        rt = LPRuntime(TRAFFIC, TABLE, clock_transport.connect(TRAFFIC, run.endpoint))
        rt.start_run()
        for k in range(spec.requests):
            rt.advance_to(k * spec.gap_s)
            sent.put((k * spec.gap_s, *rt.stamp_send(HTTP)))
        while rt.next_event(INF) < INF:
            pass
        rt.close()

    thread = threading.Thread(target=traffic, name="traffic", daemon=True)
    thread.start()
    events = {}

    async def app(scope, receive, send):
        await receive()

        def do_preprocess():
            encode(range(16))

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, do_preprocess)
        sse = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": sse})
        for _ in range(spec.events):
            await asyncio.sleep(spec.step_s)
            decode([7])
            await send(
                {
                    "type": "http.response.body",
                    "body": b"data: {}\n\n",
                    "more_body": True,
                }
            )
        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})

    channel = HttpChannel(app, api_server._tracestate_stamp)

    async def serve(k):
        # Read ahead of its release, as a request whose bytes come early is.
        issued, seq = k * spec.gap_s, k
        arrival = issued + TABLE.lookahead(HTTP)

        async def send(message):
            if message["type"] == "http.response.body":
                line = message["body"].decode().partition("\n")[0]
                if (stamp := carriers.sse_stamp(line)) is not None:
                    events.setdefault(seq, [issued]).append(stamp[0])

        async def receive():
            return {"type": "http.request", "body": b"x" * spec.body}

        tracestate = carriers.tracestate_with(None, arrival, seq).encode()
        scope = {"type": "http", "headers": [(b"tracestate", tracestate)]}
        await channel(scope, receive, send)

    async def go():
        await asyncio.gather(*(serve(k) for k in range(spec.requests)))

    wall = time.monotonic()
    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        thread.join(30)
    loop.close()
    wall = time.monotonic() - wall
    stamped = [sent.get(timeout=1) for _ in range(spec.requests)]
    assert stamped == [
        (k * spec.gap_s, k * spec.gap_s + TABLE.lookahead(HTTP), k)
        for k in range(spec.requests)
    ]
    done = {s: e for s, e in events.items() if len(e) == spec.events + 2}
    first = [e[1] - e[0] for e in done.values()]
    last = [e[-1] - e[0] for e in done.values()]
    return {
        "completed": len(done),
        "ttft_s": first,
        "e2e_s": last,
        "end": max(e[-1] for e in done.values()),
        "wall_s": wall,
        "workers": loop.lanes.summary() if loop.lanes is not None else None,
    }


def _p(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


@pytest.mark.parametrize("n", [1, 4])
def test_smoke_a_streaming_frontend_completes_every_request(
    run, monkeypatch, tmp_path, workers, n
):
    """96 requests, one every 10 ms, through a frontend at one and at four
    workers. Its loop's work, per request 3.6 ms of intake and 19.8 ms of
    decodes and event writes, is 2.3 s a second at 100 requests a second
    streaming: one loop falls behind, four keep up."""
    got = smoke(run, monkeypatch, tmp_path, n)
    w = got["workers"]
    print(
        f"\n  workers {n}: completed {got['completed']}/{SMOKE.requests}, "
        f"TTFT p50/p90 {_p(got['ttft_s'], 0.5) * 1e3:.1f}/{_p(got['ttft_s'], 0.9) * 1e3:.1f} ms, "
        f"e2e p50/p90 {_p(got['e2e_s'], 0.5):.3f}/{_p(got['e2e_s'], 0.9):.3f} s, "
        f"LP end {got['end']:.3f} s, wall {got['wall_s']:.1f} s"
        + (
            f"\n  split: requests {w['requests']}, busy_s "
            f"{[round(b, 3) for b in w['busy_s']]}, connections {w.get('connections')}"
            if w
            else ""
        )
    )
    assert got["completed"] == SMOKE.requests
    least = SMOKE.events * SMOKE.step_s
    assert min(got["e2e_s"]) >= least
    if n == 1:
        # One loop is the bottleneck: the last requests wait behind the backlog.
        assert _p(got["e2e_s"], 0.9) > 1.5 * least
    else:
        assert sum(w["requests"]) == SMOKE.requests and min(w["requests"]) > 0
        assert _p(got["e2e_s"], 0.9) < 1.25 * least
        assert statistics.mean(w["busy_s"]) > 0


# --- a real server's record at several workers ------------------------------


@pytest.fixture
def recording(monkeypatch, tmp_path):
    """A real run recording its steps, everything a recording worker patches
    put back after the test; the record's directory."""
    from concurrent.futures import ThreadPoolExecutor

    from starlette.applications import Starlette
    from starlette.requests import Request

    from atom.compass import parity
    from atom.entrypoints.openai.frontend_workers import RemoteCoreManager
    from atom.model_engine import segment_tokenizer
    from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager
    from atom.model_engine.llm_engine import InputOutputProcessor

    for owner, name in (
        (Request, "body"),
        (Starlette, "__call__"),
        (InputOutputProcessor, "preprocess_fanout"),
        (CoreManager, "add_request"),
        (DisaggCoreManager, "add_request"),
        (RemoteCoreManager, "add_request"),
        (CoreManager, "_mark_seq_prefill_complete"),
        (CoreManager, "_deliver_terminal_output"),
        (ThreadPoolExecutor, "submit"),
        (segment_tokenizer.SegmentTokenizer, "_encode_cached"),
        (segment_tokenizer, "_shared_chars"),
    ):
        monkeypatch.setattr(owner, name, vars(owner)[name])
    import sys

    from atom.entrypoints.openai import chat_encoders

    render = chat_encoders.apply_chat_template
    for module in list(sys.modules.values()):
        if getattr(module, "__dict__", {}).get("apply_chat_template") is render:
            monkeypatch.setattr(module, "apply_chat_template", render)
    monkeypatch.delenv(compass_run.ENV, raising=False)
    monkeypatch.setenv(parity.ENV, str(tmp_path / "steps"))
    return tmp_path / "steps"


@pytest.fixture
def tok(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    words = ["hi", "there", "user"]
    vocab = {"[UNK]": 0} | {w: i + 1 for i, w in enumerate(words)}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    saved = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    saved.save_pretrained(tmp_path / "model")
    return AutoTokenizer.from_pretrained(tmp_path / "model")


def test_a_recorded_worker_writes_its_own_files_and_stamps_its_hand_offs(
    recording, tok
):
    """Worker 2 of a recorded real server: its tokenizer calls and stamps go to
    files of its own beside the hub's; its hand-off of a request to the hub is
    the request's ``send``, carrying the handler's response id, and each row
    its receive thread takes in an ``out``."""
    from atom.entrypoints.openai.frontend_workers import RemoteCoreManager
    from atom.model_engine.llm_engine import InputOutputProcessor
    from atom.model_engine.request import RequestOutput
    from atom.sampling_params import SamplingParams

    compass_run.frontend_worker(tok, 2)
    tok.encode("hi there user", add_special_tokens=False)
    manager = RemoteCoreManager.__new__(RemoteCoreManager)
    manager._seq_id_to_callback, sent, rows = {}, [], []
    manager._index_bytes = b"2"
    manager._send = lambda *parts: sent.append(parts)
    processor = InputOutputProcessor(
        SimpleNamespace(hf_config=SimpleNamespace(model_type="llama")), tok, 16
    )
    seq = processor.preprocess("hi there", SamplingParams())
    seq.stream_callback = rows.append
    request_id = "chatcmpl-7"  # noqa: F841 -- the API server's handler holds it
    manager.add_request([seq])
    output = RequestOutput(request_id=seq.id, output_tokens=[1], finished=False)
    manager._seq_id_to_callback[seq.id](output)
    compass_run._move_line_files()  # as the worker exits
    assert seq.external_request_id == "chatcmpl-7" and rows == [output]
    assert len(sent) == 1
    names = sorted(p.name for p in recording.iterdir())
    assert names == ["intake.w2.stamps", "tokenizer.w2.jsonl"]
    kinds = [
        line.split()[2]
        for line in (recording / "intake.w2.stamps").read_text().splitlines()
    ]
    # The test's own preprocess is stamped as a pool job's would be.
    assert kinds == ["prep", "send", "out"]
    head, *calls = (recording / "tokenizer.w2.jsonl").read_text().splitlines()
    assert json.loads(head)["backend"] == "fast" and len(calls) >= 1


def test_a_recorded_worker_records_once_it_says_it_serves(recording, tok, monkeypatch):
    """Imported in front-end worker 3's process of a recorded real server, the
    module installs the worker's record: its `FrontendEngine` notes the
    tokenizer, and the worker's ready message starts the record."""
    import multiprocessing

    from atom.entrypoints.openai.frontend_workers import (
        FrontendEngine,
        RemoteCoreManager,
    )

    monkeypatch.setattr(FrontendEngine, "__init__", FrontendEngine.__init__)
    monkeypatch.setattr(
        RemoteCoreManager, "announce_ready", RemoteCoreManager.announce_ready
    )
    unpatched = FrontendEngine.__init__
    compass_run._record_in_worker()  # the main process: nothing
    assert FrontendEngine.__init__ is unpatched
    monkeypatch.setattr(multiprocessing.current_process(), "name", "ATOM-APIServer-3")
    compass_run._record_in_worker()
    assert FrontendEngine.__init__ is not unpatched
    manager = RemoteCoreManager.__new__(RemoteCoreManager)
    manager._index_bytes, hello = b"3", []
    manager._send = lambda *parts: hello.append(parts)
    manager.compass_worker = (tok, 3)
    manager._output_socket = SimpleNamespace(recv_multipart=lambda **kw: [])
    manager.announce_ready()
    compass_run._move_line_files()
    assert len(hello) == 1
    assert sorted(p.name for p in recording.iterdir()) == [
        "intake.w3.stamps",
        "tokenizer.w3.jsonl",
    ]


def test_a_simulated_or_unrecorded_worker_records_nothing(
    recording, tok, monkeypatch, tmp_path
):
    from atom.compass import parity

    monkeypatch.delenv(parity.ENV)
    compass_run.frontend_worker(tok, 0)
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"bound_s": 1.0}))
    monkeypatch.setenv(parity.ENV, str(recording))
    monkeypatch.setenv(compass_run.ENV, str(path))
    compass_run.frontend_worker(tok, 0)
    assert not recording.exists()


def test_a_server_s_stamps_hold_its_workers_requests_and_its_hub_s_rows(tmp_path):
    """The hub stamps the engine's rows as they reach it and its own sends;
    each worker its requests, its hand-offs and the rows it takes in. Read as
    the server's, each request and each row is counted once."""
    from atom.compass.backends.step_linear_fit import _stamps, worker_stamps

    hub, w0, w1 = (
        tmp_path / "intake.stamps",
        tmp_path / "intake.w0.stamps",
        tmp_path / "intake.w1.stamps",
    )
    hub.write_text("30 1 send 29 0 0 0\n50 1 out 49 0 0 0\n")
    w0.write_text(
        "10 5 app 10 0 0 0\n12 5 body 11 99 0 0\n20 5 send 19 0 0 0\n60 6 out 59 0 0 0\n"
    )
    w1.write_text("15 7 app 15 0 0 0\n25 7 send 24 0 0 0\n")
    assert worker_stamps(hub) == [w0, w1] and worker_stamps(w0) == []
    kinds = [(e[2], e[6]) for e in _stamps(hub)]
    assert kinds == [
        ("app", 5),
        ("body", 5),
        ("app", 7),
        ("send", 5),
        ("send", 7),
        ("out", 1),
    ]
    assert [e[2] for e in _stamps(w0)] == ["app", "body", "send", "out"]


def test_compass_fit_host_fits_a_loop_s_terms_over_each_worker_s_stamps(
    tmp_path, monkeypatch
):
    """A decode server of two workers: ``http_stream`` is the loop's CPU per
    event fitted over both workers' windows, each its own loop's."""
    import numpy as np
    from test_http_stream_term import PER_EVENT, _record, _windows

    from atom.compass.fit import host as fit_host_cli

    monkeypatch.setattr(
        fit_host_cli, "fit_host", lambda samples: ({}, {"unfitted": {}})
    )
    steps = tmp_path / "decode" / "steps"
    steps.mkdir(parents=True)
    sizes = np.random.default_rng(3).integers(10_000, 2_000_000, 24)
    windows = [(e, r, r * int(b)) for (e, r, _), b in zip(_windows(24, 4), sizes)]
    _record(steps / "intake.w0.stamps", windows[:12])
    _record(steps / "intake.w1.stamps", windows[12:])
    (steps / compass_run.INTAKE_RECORD).write_text("")  # the hub's: no request
    for name in (
        compass_run.TOKENIZER_RECORD,
        "tokenizer.w0.jsonl",
        "tokenizer.w1.jsonl",
    ):
        (steps / name).write_text(
            json.dumps({"backend": "fast", "fingerprint": "sha256:0"}) + "\n"
        )
    host, report = fit_host_cli.host_laws([], [tmp_path / "decode"])
    assert host["http_stream"]["per_event_s"] == pytest.approx(PER_EVENT, rel=0.02)
    assert report["http_stream"]["windows"] == 24


def test_a_worker_s_lines_left_in_its_temp_file_refuse_the_fit(tmp_path):
    from atom.compass.fit import host as fit_host_cli

    steps = tmp_path / "decode" / "steps"
    steps.mkdir(parents=True)
    (steps / compass_run.INTAKE_RECORD).write_text("")
    (steps / ("intake.w3.stamps" + compass_run.LOCAL)).write_text("/tmp/x\n")
    samples = [SimpleNamespace(provenance={"run": "r", "config": {}}, stage=None)]
    with pytest.raises(ValueError, match=r"steps/intake.w3.stamps does not hold"):
        fit_host_cli.host_laws(samples, [tmp_path / "decode"])


def test_a_recorded_hub_stamps_its_hand_offs_received_and_its_flushes(recording, tok):
    """A recorded server's hub, should it start one: each message its request
    thread takes off its socket is an ``hrecv`` sized by its bytes, each
    flush of a step to the workers an ``hflush`` sized by its rows; a step
    with nothing for the workers is not stamped."""
    import zmq

    from atom.entrypoints.openai.frontend_workers import FrontendHub
    from atom.utils import make_zmq_socket

    compass_run.tokenizer(tok, None)  # the server's own record, as main installs it
    hub = FrontendHub(SimpleNamespace(max_pool_tokens=None), 2)
    try:
        hub._send_to_worker = lambda *parts: None  # no worker reads here
        push = make_zmq_socket(
            zmq.Context.instance(), hub.request_address, zmq.PUSH, bind=False
        )
        push.send_multipart([b"H", b"0", b"1234"])
        assert hub._request_socket.poll(5000)
        hub._request_socket.recv_multipart(copy=False)
        hub._local.pending = {0: [(1, "a"), (2, "b")], 1: [(3, "c")]}
        hub.flush()
        hub.flush()  # nothing pending
        push.close(linger=0)
    finally:
        hub.close()
    compass_run._move_line_files()
    rows = [
        line.split()
        for line in (recording / compass_run.INTAKE_RECORD).read_text().splitlines()
    ]
    assert [(r[2], int(r[4])) for r in rows] == [("hrecv", 6), ("hflush", 3)]
    assert set(compass_run.HUB_KINDS) == {"hrecv", "hflush", "wrecv"}


def test_a_recorded_worker_stamps_each_step_the_hub_sends_it(
    recording, tok, monkeypatch
):
    import multiprocessing

    from atom.entrypoints.openai.frontend_workers import (
        FrontendEngine,
        RemoteCoreManager,
    )

    monkeypatch.setattr(FrontendEngine, "__init__", FrontendEngine.__init__)
    monkeypatch.setattr(
        RemoteCoreManager, "announce_ready", RemoteCoreManager.announce_ready
    )
    monkeypatch.setattr(multiprocessing.current_process(), "name", "ATOM-APIServer-1")
    compass_run._record_in_worker()
    manager = RemoteCoreManager.__new__(RemoteCoreManager)
    manager._index_bytes, manager.compass_worker = b"1", (tok, 1)
    manager._send = lambda *parts: None
    got = [[b"O", b"x" * 10]]
    manager._output_socket = SimpleNamespace(recv_multipart=lambda **kw: got.pop())
    manager.announce_ready()
    manager._output_socket.recv_multipart(copy=False)
    compass_run._move_line_files()
    rows = (recording / "intake.w1.stamps").read_text().splitlines()
    assert [(r.split()[2], int(r.split()[4])) for r in rows] == [("wrecv", 11)]


# --- a worker's context never reaches another request -----------------------


class RequestResponseCycle:
    """Stands in for uvicorn's per-request cycle (`compass_loop.NEW_REQUEST`)."""

    async def run_asgi(self):
        return asyncio.get_running_loop().time(), LANE.get()


async def _elsewhere():
    return asyncio.get_running_loop().time(), LANE.get()


def test_a_new_request_s_task_and_its_transport_s_reads_name_no_worker(run, workers):
    """A request on worker 1, busy to 5, resumes its connection's reads and
    starts the next request's task, as uvicorn does once a response ends: the
    new task starts at once, on no worker, and a read handled later names
    none; a task of the request's own still waits for its worker."""
    import socket

    _idle_traffic(run)
    workers(2)
    loop = CompassEventLoop()
    a, b = socket.socketpair()
    read = []

    async def request():
        LANE.set(1)
        loop.lanes.free[1] = 5.0
        loop._add_reader(a.fileno(), lambda: read.append(LANE.get()) or a.recv(9))
        nxt = loop.create_task(RequestResponseCycle().run_asgi())
        own = loop.create_task(_elsewhere())
        b.send(b"x")
        return await nxt, await own

    try:
        got = loop.run_until_complete(request())
        loop.remove_reader(a.fileno())
        loop.run_forever()
    finally:
        a.close()
        b.close()
        loop.close()
    assert got == ((0.0, None), (5.0, 1))
    assert read and set(read) == {None}


def test_a_request_whose_task_came_from_a_busy_worker_is_still_taken_in(
    run, monkeypatch, tmp_path, workers
):
    """The task serving a request inherits worker 1, busy to LP 100, from the
    request its connection served before: the request is taken in at its
    arrival on its own worker all the same. Before, its turn waited for worker
    1 while the LP clock stood still for the unhandled request: the run hung
    (c128 under the c512 kit, 2026-12-02)."""
    _by_index(monkeypatch)
    workers(2)
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 0.0))
    stamps = queue.Queue()
    traffic = _traffic(run, stamps, 1)
    arrival, seq = stamps.get(timeout=10)
    entered = []

    async def app(scope, receive, send):
        entered.append((LANE.get(), asyncio.get_running_loop().time()))

    async def leaked():
        LANE.set(1)
        loop.lanes.free[1] = 100.0
        tracestate = carriers.tracestate_with(None, arrival, seq).encode()
        scope = {"type": "http", "headers": [(b"tracestate", tracestate)]}
        return await HttpChannel(app, api_server._tracestate_stamp)(
            scope, _no_body, None
        )

    loop = CompassEventLoop()
    guard = threading.Timer(20, loop.call_soon_threadsafe, (loop.stop,))
    guard.start()
    try:
        loop.run_until_complete(leaked())
        loop.run_forever()
    finally:
        guard.cancel()
        traffic.join(10)
    loop.close()
    assert entered == [(0, pytest.approx(arrival + 2e-3))]
