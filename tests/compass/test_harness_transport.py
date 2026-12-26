# SPDX-License-Identifier: MIT
"""compass_harness's transport times aiperf's records on the stamps ATOM writes.

A stub server streams SSE events stamped by ``stamp_split_events`` with known
arrivals; a stand-in traffic LP publishes each request's send stamp and collects
the stream reports on the adapter sockets. Requests go through aiperf's own
``InferenceClient``, which looks the ``http`` transport up in aiperf's plugin
registry, and aiperf's TTFT and request-latency metrics read the records. Skips
by name as ``test_harness_pacing.py`` does.
"""

import asyncio
import json
import math
import os
import queue
import select
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

import pytest


def _missing() -> str | None:
    try:
        metadata.version("compass-harness")
        import compass_harness  # noqa: F401  checks aiperf against its pinned source
    except metadata.PackageNotFoundError as e:
        return f"{e.name} is not installed"
    except RuntimeError as e:
        return str(e)
    return None


if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 7e1332c4 and compass-harness: {_why}",
        allow_module_level=True,
    )

from aiperf.plugin import plugins

# isort: split
import aiperf
import zmq
import zmq.asyncio
from aiohttp import web
from aiperf.common.enums import CreditPhase, ModelSelectionStrategy
from aiperf.common.messages import InferenceResultsMessage
from aiperf.common.models import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
    ParsedResponseRecord,
    RequestInfo,
)
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.request_latency_metric import RequestLatencyMetric
from aiperf.metrics.types.ttft_metric import TTFTMetric
from aiperf.workers.inference_client import InferenceClient
from compass_harness.timesource import EPOCH_NS
from compass_harness.transport import (
    ADDRESS_ENV,
    CompassTransport,
    addresses,
    credit_key,
)

from compass.core.carriers import (
    answer_header,
    cancel_body,
    stamp_split_events,
    stream_channels,
    tracestate_jitter,
    tracestate_stamp,
)
from compass.core.clock import (
    NER,
    ChannelTable,
    ClockAbort,
    ClockAuthority,
    LpId,
    LpRegistry,
)
from compass.core.clock_transport import MalformedMessage, connect, serve
from compass.core.runfile import CLOCK_ENV
from compass.engines.atom.topology import single_engine_table
from compass.pricing.step.ingress import RUN_ENV
from compass_harness import fingerprint

# Per request: its send stamp, then the arrival of each token event; [DONE]
# leaves with the last token, as ATOM coalesces them.
SENDS = {0: (2.0, 0), 1: (2.5, 1), 2: (7.25, 2)}
TOKENS = {0: [2.75, 3.0, 4.5], 1: [3.5, 3.625], 2: [9.0, 9.5, 9.75, 10.0]}


def _chunk(text: str) -> str:
    delta = {"choices": [{"index": 0, "delta": {"content": text}}]}
    return f"data: {json.dumps({'object': 'chat.completion.chunk', **delta})}\n\n"


class _Frontend:
    """Stand-in for the frontend LP's runtime: hands out the scripted stamps."""

    me = LpId("frontend")
    table = single_engine_table(admission_s=0.54e-3, ipc_s=0.0, stream_s=0.0)

    def __init__(self) -> None:
        self.arrival, self.seq = 0.0, 0

    def stamp_send(self, ch: str) -> tuple[float, int]:
        assert ch == "frontend->traffic:stream"
        self.seq += 1
        return self.arrival, self.seq - 1


class Harness:
    """A stub ATOM server, a stand-in traffic LP and aiperf's inference client."""

    def __init__(
        self, tmp_path, monkeypatch, timeout: float = 30.0, url: str | None = None
    ) -> None:
        self.prefix = str(tmp_path / "lp")
        monkeypatch.setenv(ADDRESS_ENV, self.prefix)
        self.frontend = _Frontend()
        self.timeout = timeout
        self.url = url  # where requests go, if not to the stub
        self.tracestate: dict[int, str] = {}
        self.body_bytes: dict[int, int] = {}
        self.unstamped: set[int] = set()
        self.undone: set[int] = set()
        self.refused: set[int] = set()
        self.started: list[int] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        num = int(request.headers["X-Request-ID"])
        self.tracestate[num] = request.headers["tracestate"]
        self.body_bytes[num] = len(await request.read())
        if num in self.refused:  # answered 400 at its first token's time
            self.frontend.arrival = TOKENS[num][0]
            channel = stream_channels(self.frontend)[0]
            name, value = answer_header(*self.frontend.stamp_send(channel), channel)
            return web.json_response(
                {}, status=400, headers={name.decode(): value.decode()}
            )
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        stream, final = stream_channels(self.frontend)
        for i, arrival in enumerate(TOKENS[num]):
            self.frontend.arrival = arrival
            text = _chunk(f"t{i}")
            if num in self.unstamped and i == 1:
                await resp.write(text.encode())
                continue
            if i == len(TOKENS[num]) - 1 and num not in self.undone:
                text += "data: [DONE]\n\n"
            *events, tail = text.split("\n\n")
            stamped = stamp_split_events(events, tail, self.frontend, stream, final)
            await resp.write(stamped.encode())
            await asyncio.sleep(0.01)
        await resp.write_eof()
        return resp

    async def __aenter__(self):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.handle)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = self.runner.addresses[0][1]

        self.ctx = zmq.asyncio.Context()
        self.ctx.setsockopt(zmq.LINGER, 0)
        stamps, reports = addresses(self.prefix)
        self.pub = self.ctx.socket(zmq.XPUB)
        self.pub.bind(stamps)
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.bind(reports)

        endpoint = ModelEndpointInfo(
            models=ModelListInfo(
                models=[ModelInfo(name="m")],
                model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
            ),
            endpoint=EndpointInfo(
                type="chat",
                base_urls=[self.url or f"http://127.0.0.1:{port}"],
                streaming=True,
                timeout=self.timeout,
            ),
        )
        self.client = InferenceClient(model_endpoint=endpoint, service_id="worker_0")
        await self.client.initialize()
        assert await self.pub.recv() == b"\x01"  # the worker has subscribed
        return self

    async def __aexit__(self, *exc) -> None:
        await self.client.stop()
        await self.runner.cleanup()
        self.ctx.destroy(linger=0)

    async def stamp(self, num: int) -> None:
        await self.pub.send_pyobj((_key(num), *SENDS[num]))

    async def send(self, num: int):
        info = RequestInfo(
            model_endpoint=self.client.model_endpoint,
            credit_num=num,
            credit_phase=CreditPhase.PROFILING,
            phase_index=0,
            conversation_id=f"c{num}",
            turn_index=0,
            x_request_id=str(num),
            x_correlation_id=f"x{num}",
            drop_perf_ns=time.perf_counter_ns(),
            credit_issued_ns=time.time_ns(),
            payload_bytes=b'{"model": "m", "messages": [], "stream": true}',
        )
        record = await self.client.send_request(
            info, transport_start_callback=self.started.append
        )
        # The hop to the record processor re-validates the record.
        wire = InferenceResultsMessage(service_id="worker_0", record=record)
        return InferenceResultsMessage.model_validate_json(
            wire.model_dump_json()
        ).record

    def metric(self, record, metric_cls) -> int:
        parsed = self.client.endpoint.extract_response_data(record)
        return metric_cls().parse_record(
            ParsedResponseRecord(request=record, responses=parsed), MetricRecordDict()
        )


def _key(num: int) -> tuple:
    return credit_key(CreditPhase.PROFILING, 0, num)


def _run(coro):
    """Run `coro`, failing rather than hanging when a stamp or report never comes."""
    return asyncio.run(asyncio.wait_for(coro, 30))


def _ns(seconds: float) -> int:
    return round(seconds * 1e9) + EPOCH_NS


def test_the_http_transport_is_compass_transport():
    from aiperf.plugin.enums import PluginType

    assert plugins.get_class(PluginType.TRANSPORT, "http") is CompassTransport


def test_aiperf_ttft_and_latency_are_the_stamped_differences(tmp_path, monkeypatch):
    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            for num in SENDS:
                await h.stamp(num)
            records = [await h.send(num) for num in SENDS]
            reports = [
                await h.pull.recv_pyobj()
                for _ in range(sum(map(len, TOKENS.values())) + 3)
            ]
            return h, records, reports

    h, records, reports = _run(run())
    assert len(h.started) == len(SENDS)  # aiperf's other callbacks reach its send
    rows = []
    for num, record in zip(SENDS, records):
        sent, seq = SENDS[num]
        first, finish = TOKENS[num][0], TOKENS[num][-1]
        assert record.error is None
        assert tracestate_stamp(h.tracestate[num]) == (sent, seq)
        ttft = h.metric(record, TTFTMetric)
        latency = h.metric(record, RequestLatencyMetric)
        rows.append((num, sent, first, finish, ttft / 1e9, latency / 1e9))
        assert ttft == _ns(first) - _ns(sent)
        assert latency == _ns(finish) - _ns(sent)
        assert record.credit_drop_latency is None
        assert record.request_info.credit_issued_ns is None
        assert record.trace_data is None  # no wall timing of the real socket
        assert record.response_body_eof_perf_ns is None
        assert record.timestamp_ns == _ns(sent)  # the run duration's anchor
    print("\ncredit  sent  first  finish  aiperf TTFT  aiperf latency")
    for row in rows:
        print("{:6d} {:5.3f} {:6.3f} {:7.3f} {:12.3f} {:15.3f}".format(*row))

    expected, seq = [], 0
    for num, tokens in TOKENS.items():
        for arrival in tokens:
            expected.append((_key(num), seq, arrival, False))
            seq += 1
        expected.append((_key(num), seq, tokens[-1], True))
        seq += 1
    assert reports == expected


def test_the_stamp_may_reach_the_worker_before_or_after_its_credit(
    tmp_path, monkeypatch
):
    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            await h.stamp(0)
            await asyncio.sleep(0.05)
            before = await h.send(0)
            pending = asyncio.ensure_future(h.send(1))
            await asyncio.sleep(0.05)
            assert not pending.done()
            await h.stamp(1)
            return before, await pending

    for record, num in zip(_run(run()), (0, 1)):
        assert record.error is None
        assert record.start_perf_ns == _ns(SENDS[num][0])


def test_a_seeded_stamp_s_intake_jitter_rides_in_the_request_s_tracestate(
    tmp_path, monkeypatch
):
    """A stamp that ends ``"jitter", <bytes>`` (a seeded traffic LP's) puts the
    jitter in the request's compass entry; one without names none."""

    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            await h.pub.send_pyobj((_key(0), *SENDS[0], "jitter", 48123.5))
            await h.stamp(1)
            return h, [await h.send(num) for num in (0, 1)]

    h, records = _run(run())
    assert [r.error for r in records] == [None, None]
    assert [r.start_perf_ns for r in records] == [_ns(SENDS[n][0]) for n in (0, 1)]
    assert tracestate_stamp(h.tracestate[0]) == SENDS[0]
    assert tracestate_jitter(h.tracestate[0]) == 48123.5
    assert tracestate_stamp(h.tracestate[1]) == SENDS[1]
    assert ";j:" not in h.tracestate[1]


def test_behind_an_ingress_a_worker_reports_its_body_and_times_from_the_ingress(
    tmp_path, monkeypatch
):
    """A run file that states an encoding ingress: the worker reports the bytes
    of the body it sends before it has its stamp, and its record starts at the
    stamp's ``start``, the request's arrival at the ingress, so aiperf's TTFT
    and latency hold the hop; the request carries its arrival past it."""
    term = {"fixed_s": 0.1, "per_byte_s": 1e-6, "workers": 4}
    (tmp_path / "run.json").write_text(json.dumps({"bound_s": 1.0, "ingress": term}))
    monkeypatch.setenv(RUN_ENV, str(tmp_path / "run.json"))
    start = 1.25  # SENDS[0]'s arrival, 2.0, less its ingress hop

    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            sending = asyncio.ensure_future(h.send(0))
            size = await h.pull.recv_pyobj()
            assert not sending.done()
            await h.pub.send_pyobj((_key(0), *SENDS[0], "start", start))
            return h, size, await sending

    h, size, record = _run(run())
    assert record.error is None
    assert size == (_key(0), h.body_bytes[0])
    assert tracestate_stamp(h.tracestate[0]) == SENDS[0]
    assert record.start_perf_ns == record.timestamp_ns == _ns(start)
    assert h.metric(record, TTFTMetric) == _ns(TOKENS[0][0]) - _ns(start)
    assert h.metric(record, RequestLatencyMetric) == _ns(TOKENS[0][-1]) - _ns(start)


def test_an_unstamped_event_fails_its_request_by_name(tmp_path, monkeypatch):
    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            h.unstamped.add(2)
            await h.stamp(2)
            return await h.send(2)

    record = _run(run())
    assert (
        "request 2 (credit ('profiling', 0, 2)): SSE event 1 carries no compass stamp"
        in (record.error.message)
    )
    # Only stamped times remain: the send and the one stamped event.
    assert record.start_perf_ns == _ns(SENDS[2][0])
    assert [r.perf_ns for r in record.responses] == [_ns(TOKENS[2][0])]
    assert record.end_perf_ns == _ns(TOKENS[2][0])
    assert record.recv_start_perf_ns is None


def test_a_stream_without_a_stamped_done_fails_its_request_by_name(
    tmp_path, monkeypatch
):
    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            h.undone.add(1)
            await h.stamp(1)
            return await h.send(1)

    record = _run(run())
    assert record.error.message == (
        "request 1 (credit ('profiling', 0, 1)): the stream ended without a "
        "stamped [DONE] event"
    )
    assert [r.perf_ns for r in record.responses] == [_ns(t) for t in TOKENS[1]]


def test_a_refused_request_reports_its_answer_s_stamp_final_and_ends_there(
    tmp_path, monkeypatch
):
    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            h.refused.add(1)
            await h.stamp(1)
            return await h.send(1), await h.pull.recv_pyobj()

    record, report = _run(run())
    assert record.error.code == 400
    stream = "frontend->traffic:stream"
    assert report == (_key(1), 0, TOKENS[1][0], True, stream)
    assert record.start_perf_ns == _ns(SENDS[1][0])
    assert record.end_perf_ns == _ns(TOKENS[1][0]) and record.responses == []


def test_a_stamp_after_its_request_timed_out_leaves_later_requests_served(
    tmp_path, monkeypatch
):
    async def run():
        async with Harness(tmp_path, monkeypatch, timeout=0.2) as h:
            late = await h.send(0)
            await h.stamp(0)
            await h.stamp(1)
            return late, await h.send(1)

    late, served = _run(run())
    assert "credit ('profiling', 0, 0): no send stamp from the traffic LP" in (
        late.error.message
    )
    assert served.error is None
    assert served.start_perf_ns == _ns(SENDS[1][0])


def test_a_changed_pinned_function_refuses_the_run_by_name(tmp_path):
    # Another gate shard may be writing bytecode into __pycache__ as this copies.
    shutil.copytree(
        Path(aiperf.__file__).parent,
        tmp_path / "aiperf",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    fingerprint.check(tmp_path)
    path = tmp_path / "aiperf" / "transports" / "aiohttp_client.py"
    text = path.read_text()
    path.write_text(
        text.replace("first_token_acquired = False", "first_token_acquired = True", 1)
    )
    # A timing_manager's imports, against the changed copy.
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aiperf.plugin import plugins; import aiperf.timing.phase.runner",
        ],
        env={
            **os.environ,
            "PYTHONPATH": f"{tmp_path}:{os.environ.get('PYTHONPATH', '')}",
        },
        capture_output=True,
        check=False,
        text=True,
    )
    assert run.returncode != 0
    assert run.stderr.rstrip().endswith(
        "RuntimeError: compass_harness was built against other aiperf source; these "
        "functions changed: aiperf.transports.aiohttp_client:AioHttpClient._request"
    )


class CancelHarness(Harness):
    """`Harness` whose server also records each cancel posted to it and answers 204."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.cancels = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if "X-Request-ID" in request.headers:
            return await super().handle(request)
        self.cancels.append((request.headers["tracestate"], await request.read()))
        return web.Response(status=204)


def test_the_worker_that_sent_a_request_posts_its_stamped_cancel(tmp_path, monkeypatch):
    """Credit 0 was sent with http seq 0; the traffic LP then publishes a
    cancel for it, stamped ``(11.0, 3)``. The worker posts it to credit 0's URL
    and reports it written; it reads the answer before it stops."""

    async def run():
        async with CancelHarness(tmp_path, monkeypatch) as h:
            await h.stamp(0)
            await h.send(0)
            for _ in range(len(TOKENS[0]) + 1):
                await h.pull.recv_pyobj()
            await h.pub.send_pyobj((_key(0), 11.0, 3, "cancel"))
            await h.pub.send_pyobj((_key(1), 11.0, 4, "cancel"))  # not this worker's
            written = await h.pull.recv_pyobj()
        return written, h.cancels

    written, cancels = _run(run())
    assert written == (_key(0),)
    assert cancels == [("compass=a:11.0;s:3", cancel_body(SENDS[0][1]))]


def test_a_cancel_naming_a_url_is_posted_there_on_its_request_s_path(
    tmp_path, monkeypatch
):
    """Behind a router that is no LP the traffic LP publishes credit 0's
    cancel with frontend-P's URL: the worker posts it there, on credit 0's
    path, and credit 0's URL, the router's, gets none."""

    async def run():
        prefill = []

        async def take(request: web.Request) -> web.Response:
            prefill.append((request.path, request.headers["tracestate"]))
            prefill.append(await request.read())
            return web.Response(status=204)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", take)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        try:
            async with CancelHarness(tmp_path, monkeypatch) as h:
                await h.stamp(0)
                await h.send(0)
                for _ in range(len(TOKENS[0]) + 1):
                    await h.pull.recv_pyobj()
                await h.pub.send_pyobj((_key(0), 11.0, 3, "cancel", url))
                written = await h.pull.recv_pyobj()
        finally:
            await runner.cleanup()
        return written, h.cancels, prefill

    written, routed, prefill = _run(run())
    assert written == (_key(0),)
    assert routed == []
    assert prefill == [
        ("/v1/chat/completions", "compass=a:11.0;s:3"),
        cancel_body(SENDS[0][1]),
    ]


def _listener(answer) -> str:
    """The URL of a listener that hands each connection it accepts to `answer`,
    on a thread of its own."""
    listener = socket.create_server(("127.0.0.1", 0))

    def accept():
        while True:
            conn, _ = listener.accept()
            threading.Thread(target=answer, args=(conn,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}"


def _reset(conn: socket.socket) -> None:
    """End `conn` with a reset."""
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    conn.close()


def _reset_unread(conn: socket.socket) -> None:
    """Reset `conn` once its request is in, unread, as Linux resets a connection
    its listener's full backlog dropped."""
    conn.recv(1, socket.MSG_PEEK)
    _reset(conn)


def _run_file(tmp_path, monkeypatch, endpoint: str) -> None:
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"bound_s": 60.0, "clock_endpoint": endpoint}))
    monkeypatch.setenv(RUN_ENV, str(run))
    monkeypatch.delenv(CLOCK_ENV, raising=False)


REQUEST, CANCEL = "traffic->router:http", "traffic->router:cancel"


def _clock(tmp_path, monkeypatch):
    """A clock served over TCP for LPs traffic and router, a decode lead's
    channels between them, which the run file names; and the two connected."""
    traffic, router = LpId("traffic"), LpId("router")
    registry = LpRegistry()
    for lp in (traffic, router):
        registry.register(lp)
    table = ChannelTable(registry)
    for name in (REQUEST, CANCEL):
        table.declare(name, traffic, router, 0.5, "inline")
    table.declare("router->traffic:stream", router, traffic, 0.25, "inline")
    server = serve(ClockAuthority(table), "tcp://127.0.0.1:0")
    _run_file(tmp_path, monkeypatch, server.endpoint)
    return server, connect(traffic, server.endpoint), connect(router, server.endpoint)


def _waits(*lps) -> queue.Queue:
    """A queue each of `lps`'s next reply goes to, or what its wait raised."""
    waited = queue.Queue()

    def wait(lp):
        try:
            waited.put(lp.recv())
        except (ClockAbort, MalformedMessage, OSError) as ended:  # or the close
            waited.put(ended)

    for lp in lps:
        threading.Thread(target=wait, args=(lp,), daemon=True).start()
    return waited


def test_a_send_reset_before_it_is_read_ends_the_run_naming_it(tmp_path, monkeypatch):
    """The router LP was released request 0, whose connection is reset before a
    byte of it is read, as a full listen backlog resets one: it would wait for
    it for ever. Its worker tells the clock, which refuses every LP, the
    router's wait included, naming the request's channel, its seq and the
    reset."""
    server, traffic, router = _clock(tmp_path, monkeypatch)

    async def run():
        async with Harness(tmp_path, monkeypatch, url=_listener(_reset_unread)) as h:
            await h.stamp(0)
            return await h.send(0)

    try:
        traffic.send((NER, math.inf, [(REQUEST, 0, 2.0)], math.inf))  # SENDS[0]
        router.send((NER, math.inf, [], math.inf))
        assert router.recv() == (2.0, {REQUEST: [(0, 2.0)]})
        waited = _waits(router, traffic)
        record = _run(run())
        try:
            ended = [waited.get(timeout=10) for _ in range(2)]
        except queue.Empty:
            pytest.fail("no LP was told that request 0 cannot reach the router")
    finally:
        server.close()  # first: it ends each wait still reading a connection
        traffic.close()
        router.close()
    assert record.status is None and record.error is not None
    why = record.error.message
    assert "Connection reset" in why or "Disconnected" in why, why
    reason = f"{REQUEST} seq 0 cannot arrive: traffic's send of it failed with no response: {why}"
    assert [type(e) for e in ended] == [ClockAbort, ClockAbort], ended
    assert [e.reason for e in ended] == [reason, reason]


def test_a_request_its_own_cancel_hangs_up_tells_the_clock_nothing(
    tmp_path, monkeypatch
):
    """A frontend hangs request 0 up at its cancel's arrival, before it has
    answered: its send failed with no response, but its worker sent that cancel,
    so nothing was lost and the clock hears nothing."""
    clock = socket.create_server(("127.0.0.1", 0))
    _run_file(tmp_path, monkeypatch, f"tcp://127.0.0.1:{clock.getsockname()[1]}")
    held = queue.Queue()

    def answer(conn: socket.socket) -> None:
        stream, head = conn.makefile("rb"), b""
        while (line := stream.readline()) not in (b"\r\n", b""):
            head += line.lower()
        size = int(head.split(b"content-length:")[1].split(b"\r\n")[0])
        if b"compass_cancel" not in stream.read(size):
            return held.put(conn)  # request 0, answered nothing
        _reset(held.get(timeout=10))
        conn.sendall(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
        conn.close()

    async def run():
        async with Harness(tmp_path, monkeypatch, url=_listener(answer)) as h:
            await h.stamp(0)
            sending = asyncio.ensure_future(h.send(0))
            while held.empty():
                await asyncio.sleep(0.01)
            await h.pub.send_pyobj((_key(0), 11.0, 3, "cancel"))
            return await sending, await h.pull.recv_pyobj()

    try:
        record, written = _run(run())
        told = select.select([clock], [], [], 0)[0]
    finally:
        clock.close()
    assert written == (_key(0),)
    assert record.status is None and record.error is not None
    assert told == []


def test_a_cancel_reset_before_it_is_read_ends_the_run_naming_its_channel(
    tmp_path, monkeypatch
):
    """Request 0 is answered; at a grace deadline the traffic LP stamps its
    cancel, seq 3 on a decode lead's cancel channel, and the worker's post of
    it is reset before a byte is read. The router would wait for that cancel
    for ever: the worker tells the clock, which refuses every LP naming the
    cancel's channel, and still reports the cancel written."""
    server, traffic, router = _clock(tmp_path, monkeypatch)

    async def run():
        async with Harness(tmp_path, monkeypatch) as h:
            await h.stamp(0)
            await h.send(0)
            for _ in range(len(TOKENS[0]) + 1):
                await h.pull.recv_pyobj()
            url = _listener(_reset_unread)
            await h.pub.send_pyobj((_key(0), 11.0, 3, "cancel", url, CANCEL))
            return await h.pull.recv_pyobj()

    try:
        waited = _waits(router)
        written = _run(run())
        try:
            ended = waited.get(timeout=10)
        except queue.Empty:
            pytest.fail("no LP was told that cancel 3 cannot reach the router")
    finally:
        server.close()  # first: it ends a wait still reading a connection
        traffic.close()
        router.close()
    assert written == (_key(0),)
    assert isinstance(ended, ClockAbort), ended
    lost = (
        f"{CANCEL} seq 3 cannot arrive: traffic's send of it failed with no response: "
    )
    assert ended.reason.startswith(lost), ended.reason
    assert ended.reason.endswith(
        (
            "ConnectionResetError(104, 'Connection reset by peer')",
            "BrokenPipeError(32, 'Broken pipe')",
        )
    ), ended.reason
