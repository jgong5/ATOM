# SPDX-License-Identifier: MIT
"""compass_harness's traffic LP against the Clock Authority.

The trace tests serve a Clock Authority in this process with an idle engine
LP and a stand-in frontend LP. The frontend thread also stands in for the
aiperf worker: it reads the published stamps, reports each stream event it
sends and hands each final event's credit return to the router. aiperf's
strategy is a stand-in that schedules the next turn a fixed delay after a
return, on a ``ClockPacedLoopScheduler`` paced by the traffic LP. The hold
tests replace the authority with a scripted runtime, so a return can be put
on either side of its final event's release. The stop tests serve a run's
recording authority over TCP and stop it as a SIGTERM does. The shutdown
tests run aiperf's own system controller, as plugin discovery resolves it,
on the router's messages, which another test sends from a forked process
on one CPU. Skips by name as ``test_harness_pacing.py`` does.
"""

import asyncio
import collections
import contextlib
import heapq
import json
import math
import multiprocessing
import os
import re
import shutil
import socket
import threading
import time
import uuid
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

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
        f"needs agentx-harness 56a0cf70 and compass-harness: {_why}",
        allow_module_level=True,
    )

from aiperf.plugin import plugins  # plugin discovery, as in aiperf

# isort: split
import aiperf
import zmq
import zmq.asyncio
from aiperf.common.enums import (
    CreditPhase,
    LifecycleState,
    make_result_producer_capability,
)
from aiperf.common.exceptions import LifecycleOperationError
from aiperf.common.hooks import AIPerfHook
from aiperf.common.messages import (
    BaseServiceErrorMessage,
    ConnectionProbeMessage,
    Message,
    ProfileCancelCommand,
    RegisterServiceCommand,
)
from aiperf.common.mixins import HooksMixin
from aiperf.common.models import ErrorDetails
from aiperf.controller.result_join_coordinator import ResultJoinCoordinator
from aiperf.controller.system_controller import SystemController
from aiperf.credit.sticky_router import StickyCreditRouter
from aiperf.plugin.enums import PluginType, ServiceType
from aiperf.transports.aiohttp_transport import AioHttpTransport
from aiperf.zmq.pub_client import ZMQPubClient
from compass_harness.aiperf_start import Sent
from compass_harness.controller import CompassSystemController
from compass_harness.router import CompassCreditRouter, send_rank
from compass_harness.scheduler import ClockPacedLoopScheduler
from compass_harness.strategy import ClockPhaseRunner
from compass_harness.timesource import ClockTimer
from compass_harness.traffic_lp import (
    CONN_POOL_ENV,
    HTTP,
    INTAKE_JITTER_BYTES,
    INTAKE_JITTER_SIGMA,
    KEEPALIVE_SLACK_S,
    PREFILL_URL_ENV,
    SEND_ORDER_ENV,
    STREAM,
    ConnPool,
    SendAfterCancel,
    TrafficLP,
    UnansweredRequests,
    conn_pool_on,
    send_order_aiperf,
)
from compass_harness.transport import CompassTransport, addresses, credit_key

from compass.core import clock_transport
from compass.core import loop as compass_loop
from compass.core.clock import NER, ClockAbort, ClockAuthority, LpId
from compass.core.runtime import LPRuntime, Straggler
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import ENV as RUN_ENV
from compass.engines.atom.topology import prefill_decode_table, single_engine_table
from compass.pricing.step.ingress import Ingress
from compass_harness import ADDRESS_ENV, fingerprint, traffic_lp

#: The run file's table keys, as the deployment writes them.
RUN = {"admission_s": 0.54e-3, "ipc_s": 2.0**-10, "stream_s": 2.0**-9}
TABLE = single_engine_table(**RUN)
FRONTEND, ENGINE = LpId("frontend"), LpId("engine")
INF = math.inf
ADMIT = TABLE.lookahead(HTTP)
STREAM_S = TABLE.lookahead(STREAM)
#: Each request's stream events, as offsets from its admission; the last is final.
EVENTS = (0.5, 1.0)
DELAY = 0.25  # the stand-in strategy's gap between a return and the next turn


def _credit(num: int, conversation: str | None = None, turn: int = 0):
    """Credit `num`, as aiperf numbers them, sending `conversation`'s `turn`:
    by default trace `num`'s first."""
    return SimpleNamespace(
        id=num,
        phase=CreditPhase.PROFILING,
        phase_index=0,
        conversation_id=f"trace-{num}" if conversation is None else conversation,
        turn_index=turn,
        cache_bust_marker=None,
    )


def _key(num: int) -> tuple:
    return credit_key(CreditPhase.PROFILING, 0, num)


def _turn(num: int, session: str, final: bool = True, turn: int = 0):
    """Credit `num` sending `turn` of root conversation `session`, with what
    aiperf's sticky router reads of it."""
    return SimpleNamespace(
        **vars(_credit(num, session, turn)),
        x_correlation_id=session,
        parent_correlation_id=None,
        agent_depth=0,
        is_final_turn=final,
        has_forks=False,
    )


def _sent(session: str, final: bool = True) -> Sent:
    """What the pool's copy of aiperf's router reads of a turn of root
    conversation `session`, with two workers registered."""
    return Sent(session, None, session, 0, final, False, 2)


class _Refusing(AioHttpTransport):
    """aiperf's send of a request the frontend refuses: its error record."""

    async def send_request(self, request_info, payload, *, first_token_callback=None):
        return self.refusal


class _Worker(CompassTransport, _Refusing):
    """The worker's transport, over aiperf's send of a refused request."""


async def _refused(rt, key, seq, push) -> None:
    """The frontend's 400 for request `key`, `seq` on HTTP, sent through its
    loop's stamping, and the worker's transport taking aiperf's error record
    of it, which keeps the response headers; its reports go to `push`."""
    wire = []

    async def socket(message):
        wire.append(message)

    compass_loop._TRIGGER.set((HTTP, seq))
    send = compass_loop._stamping_events(socket, rt, generation=True)
    json_type = [(b"content-type", b"application/json")]
    await send({"type": "http.response.start", "status": 400, "headers": json_type})
    await send({"type": "http.response.body", "body": b"{}"})
    headers = {k.decode(): v.decode() for k, v in wire[0]["headers"]}

    async def report(obj):
        push.send_pyobj(obj)

    worker = _Worker.__new__(_Worker)  # no sockets: they are stood in for here
    worker.refusal = SimpleNamespace(
        error="400", trace_data=SimpleNamespace(response_headers=headers)
    )
    worker._sizes, worker._sending, worker._sent = False, {}, {}
    worker._stamps = {key: asyncio.get_running_loop().create_future()}
    worker._stamps[key].set_result((rt.now, seq, None, rt.now, False))
    worker._push = SimpleNamespace(send_pyobj=report)
    worker.model_endpoint = SimpleNamespace(endpoint=SimpleNamespace(timeout=10))
    worker.get_url = lambda info: "http://frontend"
    info = SimpleNamespace(
        credit_phase=key[0], phase_index=key[1], credit_num=key[2], x_request_id="r"
    )
    await worker.send_request(info, b"{}")


class Frontend(threading.Thread):
    """The frontend LP, and the worker that carries its stream to the traffic LP."""

    def __init__(self, endpoint, prefix, loop, held, drop=(), refuse=()) -> None:
        super().__init__(name="frontend", daemon=True)
        self.endpoint, self.loop, self.held, self.drop = endpoint, loop, held, drop
        self.refuse = refuse
        self.stamps, self.reports = addresses(prefix)
        self.rt = None

    def run(self) -> None:
        self.rt = rt = LPRuntime(
            FRONTEND, TABLE, clock_transport.connect(FRONTEND, self.endpoint)
        )
        rt.start_run()
        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.connect(self.stamps)
        sub.subscribe(b"")
        push = ctx.socket(zmq.PUSH)
        push.connect(self.reports)
        keys, handled, due = {}, set(), []
        while True:
            for seq in sorted(rt.released[HTTP] - handled):
                while seq not in keys:
                    key, _, stamped = sub.recv_pyobj()
                    keys[stamped] = key
                handled.add(seq)
                if keys[seq] in self.refuse:  # answered 400 before it streams
                    asyncio.run(_refused(rt, keys[seq], seq, push))
                    ret = SimpleNamespace(credit=_credit(keys[seq][2]), error="400")
                    self.loop.call_soon_threadsafe(
                        asyncio.ensure_future, self.held("worker_0", ret)
                    )
                    continue
                for i, offset in enumerate(EVENTS):
                    final = i == len(EVENTS) - 1
                    if not (final and keys[seq] in self.drop):
                        heapq.heappush(due, (rt.now + offset, keys[seq], final))
            while due and due[0][0] <= rt.now:
                _, key, final = heapq.heappop(due)
                arrival, seq = rt.stamp_send(STREAM)
                push.send_pyobj((key, seq, arrival, final))
                if final:
                    ret = SimpleNamespace(credit=_credit(key[2]), error=None)
                    self.loop.call_soon_threadsafe(
                        asyncio.ensure_future, self.held("worker_0", ret)
                    )
            if rt.next_event(due[0][0] if due else INF) == INF:
                rt.close()
                ctx.destroy(linger=0)
                return


async def _trace(
    endpoint, prefix, monkeypatch, *, requests, drop=(), logged=None, refuse=()
):
    """Run `requests` turns, each `DELAY` after the last one's return."""
    comms = SimpleNamespace(create_pub_client=lambda address: None)
    monkeypatch.setattr(
        StickyCreditRouter, "__init__", lambda s, **kw: setattr(s, "comms", comms)
    )
    sent = []
    monkeypatch.setattr(
        StickyCreditRouter, "send_credit", lambda self, credit: _record(sent, credit)
    )
    logged = [] if logged is None else logged
    monkeypatch.setattr(
        CompassCreditRouter, "exception", lambda self, msg: logged.append(msg)
    )
    router = CompassCreditRouter(run=None, service_id="timing_manager")
    router._workers = {"worker_0": None}
    traffic = router.traffic
    scheduler = ClockPacedLoopScheduler()
    times = {}

    async def issue(num):
        times[num] = {"sent": traffic.now()}
        await router.send_credit(_credit(num))

    async def on_return(worker_id, ret):
        num = ret.credit.id
        times[num]["returned"] = traffic.now()
        if num + 1 < requests:
            scheduler.schedule_later(DELAY, issue(num + 1))
        else:
            router.mark_credits_complete()

    router.set_return_callback(on_return)
    frontend = Frontend(
        endpoint,
        prefix,
        asyncio.get_running_loop(),
        router._on_return_callback,
        drop,
        refuse,
    )
    frontend.start()
    await router.wait_for_workers(5)
    await issue(0)
    try:
        await traffic.done
    finally:
        frontend.join(10)
    return SimpleNamespace(
        traffic=traffic, frontend=frontend, times=times, sent=sent, logged=logged
    )


async def _record(sent, credit) -> None:
    sent.append(credit.id)


@pytest.fixture
def ca(tmp_path, monkeypatch):
    endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
    server = clock_transport.serve(ClockAuthority(TABLE), endpoint)
    clock_transport.connect(ENGINE, endpoint).send((NER, INF, [], INF))
    run_file = tmp_path / "run.json"
    run_file.write_text(json.dumps({"clock_endpoint": endpoint, "bound_s": 1e6, **RUN}))
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", None)
    try:
        yield SimpleNamespace(endpoint=endpoint, prefix=str(tmp_path / "lp"))
    finally:
        server.close()


def _run(coro):
    """Run `coro`, failing rather than hanging when the run never finishes."""
    return asyncio.run(asyncio.wait_for(coro, 30))


def test_a_three_request_trace_ends_by_the_finish(ca, monkeypatch):
    run = _run(_trace(ca.endpoint, ca.prefix, monkeypatch, requests=3))
    assert run.traffic.rt.now == INF and run.frontend.rt.now == INF
    assert run.sent == [0, 1, 2] and run.logged == []
    print("\nrequest  sent    first token  final   next turn")
    sent = 0.0
    for num in range(3):
        admitted = sent + ADMIT
        first = admitted + EVENTS[0] + STREAM_S
        final = admitted + EVENTS[-1] + STREAM_S
        assert run.times[num] == {"sent": sent, "returned": final}
        print(f"{num:7d} {sent:7.4f} {first:12.4f} {final:7.4f} {final + DELAY:10.4f}")
        sent = final + DELAY


def test_a_dropped_response_is_named_at_the_finish(ca, monkeypatch):
    logged = []
    named = re.escape(
        "the run finished with requests [('profiling', 0, 1)] sent but never given "
        "their final response"
    )
    with pytest.raises(UnansweredRequests, match=named):
        _run(
            _trace(
                ca.endpoint,
                ca.prefix,
                monkeypatch,
                requests=3,
                drop={_key(1)},
                logged=logged,
            )
        )
    # The router logged it too.
    (message,) = logged
    assert re.search(named, message)


def test_a_request_refused_before_it_streams_returns_at_its_answer_s_stamp(
    ca, monkeypatch
):
    logged = []
    try:
        run = _run(
            _trace(
                ca.endpoint,
                ca.prefix,
                monkeypatch,
                requests=3,
                refuse={_key(1)},
                logged=logged,
            )
        )
    finally:
        assert logged == []
    assert run.traffic.rt.now == INF and run.sent == [0, 1, 2]
    sent = ADMIT + EVENTS[-1] + STREAM_S + DELAY
    refused = sent + ADMIT + STREAM_S  # answered as it is admitted
    assert run.times[1] == {"sent": sent, "returned": refused}
    assert run.times[2]["sent"] == refused + DELAY


class IdleEngine(threading.Thread):
    """The engine LP with nothing to run: its only clock wait is a daemon
    deadline every second, as its metrics push is. It records each finite grant."""

    def __init__(self, endpoint) -> None:
        super().__init__(name="engine", daemon=True)
        self.endpoint, self.grants = endpoint, []

    def run(self) -> None:
        rt = LPRuntime(ENGINE, TABLE, clock_transport.connect(ENGINE, self.endpoint))
        while (g := rt.next_event(INF, rt.now + 1.0)) != INF:
            self.grants.append(g)


async def _wait_for_return(endpoint, prefix, monkeypatch, grace, sent):
    """Send request 0 if `sent`, and wait for its return as aiperf's phase
    runner does, with a `grace` deadline; then finish. A pacing timer due past
    the deadline is pending meanwhile and cancelled after it, as the phase's
    end cancels a turn scheduled past it."""
    traffic = TrafficLP.from_env()
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", traffic)
    returned = asyncio.Event()

    async def on_return(worker_id, ret):
        returned.set()

    loop = asyncio.get_running_loop()
    frontend = Frontend(endpoint, prefix, loop, traffic.hold(on_return))
    frontend.start()
    await traffic.subscribed(1)
    if sent:
        traffic.send(_key(0))
    pacing = ClockTimer(grace + 100.0, lambda: None)
    # The deadline wait reads nothing else of its runner.
    timed_out = await ClockPhaseRunner._wait_for_event_with_timeout(
        SimpleNamespace(info=lambda message: None),
        name="profiling phase credits returned",
        event=returned,
        timeout=grace,
        task_to_cancel=None,
    )
    pacing.cancel()
    at = traffic.now()
    traffic.finish()
    await traffic.done
    frontend.join(10)
    return timed_out, at


#: Request 0's final event reaches the traffic LP here: the client run's end.
END = ADMIT + EVENTS[-1] + STREAM_S


@pytest.mark.parametrize(
    ("grace", "sent", "waited", "end"),
    [
        (300.0, True, (False, END), END),
        (0.75, True, (True, 0.75), END),
        (5.0, False, (True, 5.0), 5.0),
    ],
    ids=["withdrawn", "fired", "idle"],
)
def test_a_grace_deadline_keeps_no_lp_running_past_the_last_request_s_end(
    grace, sent, waited, end, tmp_path, monkeypatch
):
    """aiperf waits for request 0's return with a grace deadline while the
    idle engine ticks every second. At 300 s the return comes first and aiperf
    withdraws the deadline: every LP is granted ``+inf`` at the request's end,
    with no tick granted past it. At 0.75 s the deadline falls inside the
    request and fires there. With no request sent, the deadline is the only
    work, and the clock runs to it. The pacing timer due past the deadline
    moves no LP past it in any case."""
    authority = ClockAuthority(TABLE)
    endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
    server = clock_transport.serve(authority, endpoint)
    run_file = tmp_path / "run.json"
    run_file.write_text(json.dumps({"clock_endpoint": endpoint, "bound_s": 1e6, **RUN}))
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))
    engine = IdleEngine(endpoint)
    engine.start()
    prefix = str(tmp_path / "lp")
    try:
        got = _run(_wait_for_return(endpoint, prefix, monkeypatch, grace, sent))
    finally:
        engine.join(10)
        server.close()
    assert got == waited
    assert max(clock for _, clock in authority.final_clocks) == end
    assert engine.grants == [float(k) for k in range(1, math.floor(end) + 1)]


def test_a_client_bound_at_a_stop_names_its_open_request(tmp_path):
    """The frontend, the engine and the traffic LP each hold a TCP connection,
    as a deployment's processes do. The frontend takes request 0, then stops
    the run; the engine takes its ``+inf`` and leaves, ending its connection."""
    run = {**RUN, "bound_s": 100.0, "client_runs": None, "out_dir": str(tmp_path)}
    authority = compass_run._RecordingAuthority(run)
    server = clock_transport.serve(authority, "tcp://127.0.0.1:0")

    def runtime(lp, cls=LPRuntime):
        return cls(lp, TABLE, clock_transport.connect(lp, server.endpoint))

    frontend = runtime(FRONTEND, compass_run._StoppingClock)
    engine = runtime(ENGINE)
    engine.ask_next_event(INF, 50.0)
    frontend.ask_next_event(INF)

    def stop():
        frontend.take_grant()  # request 0's admission
        frontend.end_run()  # the stop, as the frontend's event loop makes it
        engine.take_grant()
        engine.conn.close()  # the engine's process leaves

    async def client():
        traffic = TrafficLP(runtime(compass_run.TRAFFIC), str(tmp_path / "lp"))
        traffic.send(_key(0))
        await traffic.done

    stopper = threading.Thread(target=stop, daemon=True)
    stopper.start()
    try:
        with pytest.raises(UnansweredRequests) as raised:
            _run(client())
    finally:
        stopper.join(10)
        server.close()
    assert str(raised.value) == (
        f"the run finished with requests [{_key(0)}] sent but never given their "
        "final response"
    )
    assert engine.now == INF and not authority.stopped_whole


def test_a_client_stopped_mid_stream_names_its_open_request(tmp_path):
    """The frontend admits request 0 and sends its first stream event, which
    the traffic LP reads; the stop comes before the frontend asks for time
    again, so the authority has not released that event."""
    run = {**RUN, "bound_s": 100.0, "out_dir": str(tmp_path)}
    server = clock_transport.serve(
        compass_run._RecordingAuthority(run), "tcp://127.0.0.1:0"
    )
    prefix, paced = str(tmp_path / "lp"), STREAM_S / 2

    def connect(lp):
        return clock_transport.connect(lp, server.endpoint)

    traffic = LPRuntime(compass_run.TRAFFIC, TABLE, connect(compass_run.TRAFFIC))
    engine = connect(ENGINE)  # held: a closed connection ends the run
    engine.send((NER, INF, [], 50.0))

    def stop():
        frontend = compass_run._StoppingClock(FRONTEND, TABLE, connect(FRONTEND))
        frontend.next_event(INF)  # request 0's admission
        arrival, seq = frontend.stamp_send(STREAM)
        with zmq.Context() as ctx, ctx.socket(zmq.PUSH) as push:
            push.connect(addresses(prefix)[1])
            push.send_pyobj((_key(0), seq, arrival, False))  # its worker's report
            while seq not in traffic.arrived[STREAM]:
                time.sleep(0.01)
        frontend.end_run()  # the stop, as the frontend's event loop makes it

    async def client():
        lp = TrafficLP(traffic, prefix)
        lp.send(_key(0))
        while traffic.now < paced:  # a pacing timer, as the scheduler keeps one
            await lp.wait(paced)
        while 0 not in traffic.arrived[STREAM]:  # the hold waits for this task
            await asyncio.sleep(0)
        await lp.done

    stopper = threading.Thread(target=stop, daemon=True)
    stopper.start()
    try:
        with pytest.raises(UnansweredRequests, match=re.escape(f"[{_key(0)}]")):
            _run(client())
    finally:
        stopper.join(10)
        server.close()


class ScriptedRuntime:
    """The traffic LP's runtime with its grants scripted instead of asked for.

    Each script entry ``(G, seqs)`` is the next grant and the stream seqs it
    releases; a clock call whose target or daemon deadline comes first is
    granted that.
    """

    def __init__(self, script, stream=STREAM) -> None:
        self.now, self.script, self.seq = 0.0, list(script), 0
        self.stream, self.released = stream, collections.defaultdict(set)
        self.calls = []

    def stamp_send(self, ch, at=None):
        self.seq += 1
        return self.now + ADMIT if at is None else at, self.seq - 1

    def check_arrival(self, ch, arrival, seq) -> None:
        pass

    def next_event(self, t, t_daemon=INF):
        t = min(t, t_daemon)
        self.calls.append(t)
        if self.script and self.script[0][0] <= t:
            self.now, seqs = self.script.pop(0)
            self.released[self.stream] |= seqs
        else:
            self.now = t
        return self.now

    def close(self) -> None:
        pass


@pytest.mark.parametrize("order", ["before", "after"])
def test_a_return_before_or_after_its_final_release_schedules_from_the_final(
    order, tmp_path, monkeypatch
):
    """Credit 0's final event, stream seq 0, arrives at 1.0; its return is
    passed to aiperf at 1.0 whichever side of the release it reaches the hold.
    Credit 9 stays open throughout, so only the wait for aiperf to block keeps
    the owner from asking for time before the next turn is scheduled."""

    async def main():
        rt = ScriptedRuntime([(1.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        monkeypatch.setattr(ClockPacedLoopScheduler, "clock", traffic)
        scheduler = ClockPacedLoopScheduler()
        sends = {}

        async def issue(num):
            sends[num] = traffic.now()
            traffic.send(_key(num))

        async def on_return(worker_id, ret):
            scheduler.schedule_later(DELAY, issue(ret.credit.id + 1))

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(9))
        await issue(0)
        if order == "after":
            while rt.now < 1.0:  # the release
                await asyncio.sleep(0.001)
        push.send_pyobj((_key(0), 0, 1.0, True))
        if order == "after":
            while 0 not in traffic._reports[STREAM]:  # the owner holds for the return
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.01)
        await held("worker_0", SimpleNamespace(credit=_credit(0), error=None))
        while 1 not in sends:
            await asyncio.sleep(0.001)
        push.close(linger=0)
        if traffic.done.done():
            traffic.done.exception()  # UnansweredRequests: 9 and 1 are open
        else:
            traffic.done.cancel()
        return sends, rt.calls

    sends, calls = _run(main())
    assert sends == {0: 0.0, 1: 1.0 + DELAY}
    # Nothing asks for time between the release and the return.
    assert calls[:2] == [INF, 1.0 + DELAY]


@pytest.mark.parametrize("order", ["before", "after"])
def test_an_errored_return_counts_its_released_final_as_returned(order, tmp_path):
    """aiohttp can raise after ``[DONE]``: the return carries an error although
    the final event was reported. Either side of the release, it is passed once
    and the run reaches the finish."""

    async def main():
        rt = ScriptedRuntime([(1.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        push.send_pyobj((_key(0), 0, 1.0, True))
        if order == "after":
            while rt.now < 1.0 or 0 not in traffic._reports[STREAM]:
                await asyncio.sleep(0.001)
        error = SimpleNamespace(credit=_credit(0), error="ClientPayloadError")
        await held("worker_0", error)
        traffic.finish()
        await asyncio.wait_for(traffic.done, 5)
        push.close(linger=0)
        return passed, rt.calls

    passed, calls = _run(main())
    assert passed == [0] and calls == [INF, INF]


def test_a_request_failing_mid_stream_fails_the_hold_by_name(tmp_path, monkeypatch):
    """Credit 0's worker reported seq 0, then its request failed: the released
    final, seq 1, is never reported."""
    monkeypatch.setattr("compass_harness.traffic_lp.DIAG_S", 0.05)

    async def main():
        rt = ScriptedRuntime([(1.0, {0, 1})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        push.send_pyobj((_key(0), 0, 1.0, False))
        await held("worker_0", SimpleNamespace(credit=_credit(0), error="TimeoutError"))
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)

    with pytest.raises(UnansweredRequests) as failed:
        _run(main())
    print(f"\n{failed.value}")
    assert str(failed.value) == (
        "requests [('profiling', 0, 0)] failed mid-stream: released stream seqs [1] "
        "were not reported after 0.05 wall seconds"
    )


def test_a_slow_report_with_no_errored_request_keeps_the_hold_waiting(
    tmp_path, monkeypatch
):
    """Credit 0's worker reports its released final, seq 0, six ``DIAG_S``
    periods late and its request did not error: the hold waits for it."""
    monkeypatch.setattr("compass_harness.traffic_lp.DIAG_S", 0.05)

    async def main():
        rt = ScriptedRuntime([(1.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.error)

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        await asyncio.sleep(0.3)
        push.send_pyobj((_key(0), 0, 1.0, True))
        await held("worker_0", SimpleNamespace(credit=_credit(0), error=None))
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
        return passed, rt.calls

    passed, calls = _run(main())
    assert passed == [None] and calls[-1] == INF


def test_a_grant_resolves_only_the_clock_waits_it_makes_due(tmp_path):
    """Waits for 2 and 5, with a grant at 1 that comes before the time asked,
    as an arrival's does: each wait resolves at the grant that reaches its
    time, and each clock call asks for the earliest one pending."""

    async def main():
        rt = ScriptedRuntime([(1.0, set())])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        resolved = {}

        async def waiter(t):
            await traffic.wait(t)
            resolved[t] = traffic.now()

        await asyncio.gather(waiter(2.0), waiter(5.0))
        traffic.done.cancel()
        return resolved, rt.calls

    resolved, calls = _run(main())
    assert resolved == {2.0: 2.0, 5.0: 5.0}
    assert calls == [2.0, 2.0, 5.0]


def test_due_waits_resolve_in_the_order_asked_and_a_withdrawn_one_asks_nothing(
    tmp_path,
):
    """At 5, waits are asked for 4, then 3, then 2, the last withdrawn: the
    first two are due at once and resolve in the order asked, not by time.
    Then waits for 7 and 6, the 6 withdrawn: the clock is asked for 7 alone."""

    async def main():
        rt = ScriptedRuntime([])
        rt.now = 5.0
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        order = []
        first, second, dropped = traffic.wait(4.0), traffic.wait(3.0), traffic.wait(2.0)
        for name, fut in (("4.0", first), ("3.0", second)):
            fut.add_done_callback(lambda _, name=name: order.append(name))
        traffic.withdraw(dropped)
        await asyncio.wait_for(asyncio.gather(first, second), 5)
        later, sooner = traffic.wait(7.0), traffic.wait(6.0)
        traffic.withdraw(sooner)
        await asyncio.wait_for(later, 5)
        traffic.done.cancel()
        return order, rt.calls, dict(traffic._waiters)

    order, calls, left = _run(main())
    assert order == ["4.0", "3.0"] and calls == [7.0] and left == {}


def _looks(loop_tasks):
    """A look at the loop's tasks by `loop_tasks` and one over
    `asyncio.all_tasks`, and the list each call appends the pair to: the ready
    tasks, and whether one the last look saw has ended."""
    looks, alive = [], set()

    def look():
        nonlocal alive
        ready, ended = loop_tasks.look()
        me = asyncio.current_task()
        tasks = {t for t in asyncio.all_tasks() if t is not me and not t.done()}
        theirs = sorted(
            t.get_name() for t in tasks if t._fut_waiter is None or t._fut_waiter.done()
        )
        looks.append(((sorted(ready), ended), (theirs, any(t.done() for t in alive))))
        alive = tasks

    return look, looks


def test_the_hold_s_look_finds_what_a_look_over_asyncio_all_tasks_finds():
    """The hold's look keeps each task as its last read found it; at every look
    it returns what a look over `asyncio.all_tasks` returns: the ready tasks
    and whether one it saw last time has ended. Tasks park on events and wake,
    one parks again on another event, one is cancelled, one is created ready
    and yields once before it ends."""
    from compass_harness.traffic_lp import _LoopTasks

    async def twice(first, then):
        await first.wait()
        await then.wait()

    async def main():
        loop_tasks = _LoopTasks(asyncio.get_running_loop())
        gates = [asyncio.Event() for _ in range(50)]
        blocked = [asyncio.ensure_future(gate.wait()) for gate in gates]
        first, then = asyncio.Event(), asyncio.Event()
        again = asyncio.ensure_future(twice(first, then))
        await asyncio.sleep(0)
        look, looks = _looks(loop_tasks)
        look()
        blocked[3].cancel()  # ends at its next step
        gates[7].set()  # its wakeup is queued
        first.set()  # `again` wakes, then parks on `then`
        fresh = asyncio.ensure_future(asyncio.sleep(0))  # ready, not yet run
        look()
        await asyncio.sleep(0)
        look()
        await asyncio.sleep(0)
        look()
        then.set()
        look()
        for gate in gates:
            gate.set()
        await asyncio.gather(*blocked, again, fresh, return_exceptions=True)
        look()
        loop_tasks.close()
        return looks

    looks = _run(main())
    assert [ours for ours, _ in looks] == [theirs for _, theirs in looks]
    assert [ended for (_, ended), _ in looks] == [False, False, True, True, False, True]


def test_a_task_parked_on_a_pending_future_is_read_once_whatever_the_clock_calls(
    tmp_path,
):
    """Hundreds of aiperf's tasks wait on futures nothing completes while a
    pacer waits on the clock twenty times: the hold reads each parked task at
    the look after it parked and never again, so a look costs what changed
    since the last one, not every task on the loop."""
    parked, calls = 500, 20
    reads = {}

    class Counted(asyncio.Task):
        @property
        def _fut_waiter(self):
            reads[self] = reads.get(self, 0) + 1
            return asyncio.Task._fut_waiter.__get__(self)

    async def main():
        asyncio.get_running_loop().set_task_factory(
            lambda loop, coro, **kwargs: Counted(coro, loop=loop, **kwargs)
        )
        never = asyncio.Event()
        waiting = [asyncio.ensure_future(never.wait()) for _ in range(parked)]
        await asyncio.sleep(0)
        rt = ScriptedRuntime([])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))

        async def pacer():
            for t in range(1, calls + 1):
                await traffic.wait(float(t))
            traffic.finish()

        await asyncio.wait_for(asyncio.gather(pacer(), traffic.done), 5)
        for task in waiting:
            task.cancel()
        return [reads.get(task, 0) for task in waiting], rt.calls

    read, asked = _run(main())
    assert asked == [float(t) for t in range(1, calls + 1)] + [INF]
    assert set(read) == {1}


def test_tasks_parked_on_the_clock_stay_out_of_every_look_s_pass(tmp_path, monkeypatch):
    """Hundreds of idle watchdogs wait on the clock past every time asked while
    a pacer waits on it twenty times: no look's pass over the kept futures
    reads their waits, so a look costs the same with them parked as without."""
    parked, calls = 500, 20
    passes = []

    class Passes(dict):
        def values(self):
            passes.append(len(self))
            return super().values()

    async def main():
        rt = ScriptedRuntime([])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        traffic._loop_tasks._waiting = Passes()
        monkeypatch.setattr(ClockPacedLoopScheduler, "clock", traffic)
        timers = [ClockTimer(10.0 * calls, lambda: None) for _ in range(parked)]

        async def pacer():
            for t in range(1, calls + 1):
                await traffic.wait(float(t))
            for timer in timers:
                timer.cancel()
            traffic.finish()

        await asyncio.wait_for(asyncio.gather(pacer(), traffic.done), 5)
        return rt.calls

    asked = _run(main())
    assert asked == [float(t) for t in range(1, calls + 1)] + [INF]
    assert len(passes) >= calls and max(passes) < 10


def test_the_look_finds_a_task_on_a_clock_wait_however_the_wait_completes():
    """Tasks park on clock waits: one wait resolves, one fails, one is
    cancelled, and one task is cancelled, which cancels its wait. At every look
    the hold's look returns what a look over `asyncio.all_tasks` returns: the
    ready tasks and whether one it saw last time has ended."""
    from compass_harness.traffic_lp import _ClockWait, _LoopTasks

    async def park(wait):
        await wait

    async def main():
        loop_tasks = _LoopTasks(asyncio.get_running_loop())
        waits = [_ClockWait(loop_tasks) for _ in range(5)]
        tasks = [asyncio.ensure_future(park(wait)) for wait in waits]
        await asyncio.sleep(0)
        look, looks = _looks(loop_tasks)
        look()
        waits[0].set_result(None)
        look()
        await asyncio.sleep(0)
        look()
        waits[1].set_exception(RuntimeError("failed"))
        waits[2].cancel()
        tasks[3].cancel()
        look()
        await asyncio.sleep(0)
        look()
        waits[4].set_result(None)
        await asyncio.gather(*tasks, return_exceptions=True)
        look()
        loop_tasks.close()
        return looks, waits

    looks, waits = _run(main())
    assert [ours for ours, _ in looks] == [theirs for _, theirs in looks]
    readies = [bool(ready) for (ready, _), _ in looks]
    assert readies == [False, True, False, True, False, False]
    assert waits[3].cancelled()


def test_a_task_factory_set_after_the_traffic_lp_s_fails_the_hold_by_name(tmp_path):
    """The hold sees a new task through the task factory the traffic LP sets on
    its loop; a factory set after it would hide new tasks from the hold, so the
    hold's next look fails the run instead of asking for time."""

    async def main():
        rt = ScriptedRuntime([])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        asyncio.get_running_loop().set_task_factory(None)
        traffic.wait(1.0)
        with pytest.raises(RuntimeError, match="task factory was replaced"):
            await asyncio.wait_for(traffic.done, 5)
        return rt.calls

    assert _run(main()) == []


def test_a_task_ending_while_the_hold_waits_on_a_return_has_its_callbacks_run_first(
    tmp_path,
):
    """aiperf's return callback yields, so the hold waits for it, then starts a
    task that ends at its first step, as a turn the replay barrier holds does:
    that task's done callbacks run before the traffic LP asks for time again."""

    async def main():
        rt = ScriptedRuntime([(1.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        calls_at_done = []

        async def ends_at_once():
            pass

        async def on_return(worker_id, ret):
            await asyncio.sleep(0)
            ended = asyncio.ensure_future(ends_at_once())
            ended.add_done_callback(lambda _: calls_at_done.append(len(rt.calls)))

        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        push.send_pyobj((_key(0), 0, 1.0, True))
        await traffic.hold(on_return)(
            "worker_0", SimpleNamespace(credit=_credit(0), error=None)
        )
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
        return calls_at_done

    # The final event's grant answers the first clock call; the task ends in its hold.
    assert _run(main()) == [1]


def test_a_task_ending_while_the_owner_idles_has_its_callbacks_run_first(tmp_path):
    """The owner idles with no request open, no clock wait and no finish; a
    task sends a request and ends in one step, so its done callbacks queue
    behind the owner's wake: they run before the traffic LP asks for time."""

    async def main():
        rt = ScriptedRuntime([(1.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        calls_at_done = []
        await asyncio.sleep(0.05)  # the owner settles, then idles

        async def sends():
            traffic.send(_key(0))

        sent = asyncio.ensure_future(sends())
        sent.add_done_callback(lambda _: calls_at_done.append(len(rt.calls)))
        await asyncio.sleep(0.05)
        traffic.done.cancel()
        return calls_at_done

    assert _run(main()) == [0]


class ScriptedConn:
    """A Clock Authority connection whose grants are scripted: grant ``k``
    releases stream seq ``k`` at ``k + 1``, then ``+inf`` ends the run. Each
    clock call records how many released stream seqs the runtime still holds."""

    def __init__(self, grants: int) -> None:
        self.rt, self.grants, self.k, self.held_at_call = None, grants, 0, []

    def send(self, msg) -> None:
        self.held_at_call.append(len(self.rt.released[STREAM]))

    def recv(self):
        if self.k == self.grants:
            return INF, {}
        self.k += 1
        return float(self.k), {STREAM: [(self.k - 1, float(self.k))]}


def test_a_pass_scans_only_the_open_stream_events(tmp_path):
    """Many requests, each with one final stream event, run through a real
    runtime's grants: at every clock call the runtime holds no released event
    the traffic LP has already handled."""
    n = 200

    async def main():
        conn = ScriptedConn(n)
        conn.rt = rt = LPRuntime(LpId("traffic"), TABLE, conn)
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        for num in range(n):
            traffic.send(_key(num))
            await held("worker_0", SimpleNamespace(credit=_credit(num), error=None))
            push.send_pyobj((_key(num), num, float(num + 1), True))
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 10)
        finally:
            push.close(linger=0)
        return passed, conn.held_at_call, rt

    passed, held_at_call, rt = _run(main())
    assert passed == list(range(n)) and rt.now == INF
    assert held_at_call == [0] * (n + 1)


def _settled(tmp_path, rt, reports, *args, **kwargs) -> tuple[list, list]:
    """Credit 0's stream event `reports`, as its worker sends them, all taken
    before the first grant, through a traffic LP on `rt`, `args` and `kwargs`
    its other arguments: the credit and clock of each return it passes, and
    the clock at each settle's read of the report socket."""

    async def main():
        traffic = TrafficLP(rt, str(tmp_path / "lp"), *args, **kwargs)
        reads, take_queued = [], traffic._take_queued

        def counted():
            if asyncio.current_task() is traffic.done:  # a settle's, not the reader's
                reads.append(rt.now)
            take_queued()

        traffic._take_queued = counted
        passed = []

        async def on_return(worker_id, ret):
            passed.append((ret.credit.id, rt.now))

        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        for report in reports:
            push.send_pyobj(report)
        # The reader takes them; no request is open.
        while sum(map(len, traffic._reports.values())) < len(reports):
            await asyncio.sleep(0.001)
        traffic.send(_key(0))
        await traffic.hold(on_return)(
            "worker_0", SimpleNamespace(credit=_credit(0), error=None)
        )
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 10)
        finally:
            push.close(linger=0)
        return passed, reads

    return _run(main())


def test_a_settle_whose_released_events_are_all_reported_reads_no_socket(tmp_path):
    """Credit 0's twenty stream events, the last final, are all reported before
    the first grant; each grant releases one. No settle reads the report socket,
    as no released event lacks its report, and the return still passes."""
    n = 20
    conn = ScriptedConn(n)
    conn.rt = rt = LPRuntime(LpId("traffic"), TABLE, conn)
    reports = [(_key(0), seq, float(seq + 1), seq == n - 1) for seq in range(n)]
    assert _settled(tmp_path, rt, reports) == ([(0, float(n))], [])
    assert rt.now == INF


class ReportedDuringTheCall(ScriptedConn):
    """Grant ``k`` releases stream seq ``k - 1`` of request 0, the last one
    final; that event's report reaches the traffic LP's socket while the owner
    is blocked in the clock call, as a worker's report usually does. Each grant
    also puts a marker on the event loop, and each clock call records how many
    markers have run: the loop's turns since the first grant."""

    def __init__(self, grants: int) -> None:
        super().__init__(grants)
        self.push = self.pull = None
        self.turns, self.turns_at_call = [], []

    def send(self, msg) -> None:
        super().send(msg)
        self.turns_at_call.append(len(self.turns))

    def recv(self):
        if self.k < self.grants:
            seq = self.k
            last = seq == self.grants - 1
            self.push.send_pyobj((_key(0), seq, float(seq + 1), last))
            while not self.pull.get(zmq.EVENTS) & zmq.POLLIN:
                time.sleep(0.001)
            asyncio.get_running_loop().call_soon(self.turns.append, seq)
        return super().recv()


def test_a_report_in_the_socket_at_its_grant_counts_without_a_turn_of_the_event_loop(
    tmp_path, monkeypatch
):
    """The owner takes each report already in its socket and asks for its next
    time with no turn of the event loop between, while a pacing timer waits on
    the clock for a time past every grant; only the final event's grant, whose
    return aiperf must take, waits for one."""
    n = 20

    async def main():
        conn = ReportedDuringTheCall(n)
        conn.rt = rt = LPRuntime(LpId("traffic"), TABLE, conn)
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        monkeypatch.setattr(ClockPacedLoopScheduler, "clock", traffic)
        scheduler = ClockPacedLoopScheduler()
        scheduler.schedule_later(10.0 * n, _nothing())
        conn.pull = traffic._pull
        conn.push = zmq.Context.instance().socket(zmq.PUSH)
        conn.push.connect(addresses(str(tmp_path / "lp"))[1])
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        traffic.send(_key(0))
        await traffic.hold(on_return)(
            "worker_0", SimpleNamespace(credit=_credit(0), error=None)
        )
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 10)
        finally:
            conn.push.close(linger=0)
            scheduler.cancel_all()
        return passed, conn.turns_at_call

    passed, turns_at_call = _run(main())
    assert passed == [0]
    # Call k follows grant k; the loop first turns in the final event's hold,
    # after grant n.
    assert turns_at_call == [0] * n + [n]


def test_a_raising_return_callback_does_not_stop_later_returns(tmp_path, caplog):
    async def main():
        traffic = TrafficLP(ScriptedRuntime([]), str(tmp_path / "lp"))
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)
            if ret.credit.id == 0:
                raise RuntimeError("boom")

        held = traffic.hold(on_return)
        for num in (0, 1):
            await held("w", SimpleNamespace(credit=_credit(num), error="refused"))
        while len(passed) < 2:
            await asyncio.sleep(0.001)
        traffic.done.cancel()
        return passed

    assert _run(main()) == [0, 1]
    assert "a return callback raised" in caplog.text


def test_a_second_send_credit_call_site_refuses_the_package(tmp_path):
    # Another gate shard may be writing bytecode into __pycache__ as this copies.
    shutil.copytree(
        Path(aiperf.__file__).parent,
        tmp_path / "aiperf",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    fingerprint.check(tmp_path)
    path = tmp_path / "aiperf" / "timing" / "intervals.py"
    path.write_text(
        path.read_text() + "\n\nasync def _resend(router, credit):\n"
        "    await router.send_credit(credit=credit)\n"
    )
    with pytest.raises(
        RuntimeError, match=re.escape("2 .send_credit( call sites, not 1")
    ):
        fingerprint.check(tmp_path)


def test_the_timing_manager_builds_the_compass_router():
    from aiperf.timing import manager

    assert manager.StickyCreditRouter is CompassCreditRouter


def test_a_1p1d_run_file_sends_to_frontend_p_and_reads_from_frontend_d(
    tmp_path, monkeypatch
):
    """Behind a prefill-decode router, requests enter at frontend-P and the
    stream comes back from frontend-D, over the channels the run file's table
    declares; prefill's refusals come on a channel of their own."""
    pd = {"router_s": 2.0**-12, "kv_write_req_s": 2.0**-10}
    endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
    table = prefill_decode_table(**RUN, **pd)
    server = clock_transport.serve(ClockAuthority(table), endpoint)
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps({"clock_endpoint": endpoint, "bound_s": 1e6, **RUN, **pd})
    )
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))

    async def main():
        traffic = TrafficLP.from_env()
        try:
            traffic.send(_key(0))
            traffic._stamp_sends()  # as the hold does once aiperf has caught up
            traffic.rt.check_arrival("frontend-D->traffic:stream", 1.0, 0)
            return traffic.rt.send_log, traffic.rt.unreleased, traffic.streams
        finally:
            for task in (*traffic._tasks, traffic.done):
                task.cancel()
            traffic._pub.close(linger=0)
            traffic._pull.close(linger=0)

    try:
        sent, unreleased, streams = _run(main())
    finally:
        server.close()
    http = "traffic->frontend-P:http"
    assert sent == [(http, 0, table.lookahead(http))]
    assert unreleased == {("frontend-D->traffic:stream", 0): 1.0}
    assert streams == ("frontend-D->traffic:stream", "frontend-P->traffic:answer")


def test_behind_the_router_lp_requests_cancels_and_the_stream_cross_it(
    tmp_path, monkeypatch
):
    """With a router LP the traffic LP sends to it and reads the stream from it,
    and aiperf's cancel of a request open at the grace deadline, 2.0, is
    stamped to it on the request's channel, for the request's worker."""
    pd = {"router_s": 2.0**-12, "kv_write_req_s": 2.0**-10, "router_in_s": 2.0**-14}
    endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
    server = clock_transport.serve(
        ClockAuthority(prefill_decode_table(**RUN, **pd)), endpoint
    )
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps({"clock_endpoint": endpoint, "bound_s": 1e6, **RUN, **pd})
    )
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))
    sent = []

    class Runtime(ScriptedRuntime):
        def stamp_send(self, ch):
            sent.append(ch)
            return super().stamp_send(ch)

    monkeypatch.setattr(
        traffic_lp,
        "LPRuntime",
        lambda *_: Runtime([(2.0, set())], "router->traffic:stream"),
    )

    async def main():
        traffic = TrafficLP.from_env()
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)

        async def worker():
            published = [await sub.recv_pyobj() for _ in range(2)]
            push.send_pyobj((_key(0),))
            await held("w", SimpleNamespace(credit=_credit(0), error=None))
            return published

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
            sub.close(linger=0)
        return traffic.http, traffic.stream, await worker

    try:
        http, stream, published = _run(main())
    finally:
        server.close()
    assert (http, stream) == ("traffic->router:http", "router->traffic:stream")
    assert sent == [http, http]
    assert published[1] == (_key(0), 2.0 + ADMIT, 1, "cancel")


#: frontend-P's URL, as a launcher names it.
PREFILL_URL = "http://127.0.0.1:8010"


@pytest.mark.parametrize(
    "router_in_s, channels, to",
    [
        (
            None,
            ("traffic->frontend-P:http", "frontend-D->traffic:stream"),
            (PREFILL_URL,),
        ),
        (2.0**-14, ("traffic->router:http", "router->traffic:stream"), ()),
    ],
    ids=["plain-router", "router-lp"],
)
def test_only_behind_a_plain_router_a_cancel_carries_frontend_p_s_url(
    router_in_s, channels, to, tmp_path, monkeypatch
):
    """With frontend-P's URL named, aiperf's cancel of a request open at the
    grace deadline, 2.0, is stamped on the request's channel and published with
    that URL behind a PD router that is no LP, which answers a cancel 400, and
    without it behind the router LP, which hands it on."""
    pd = {"router_s": 2.0**-12, "kv_write_req_s": 2.0**-10}
    if router_in_s is not None:
        pd["router_in_s"] = router_in_s
    endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
    server = clock_transport.serve(
        ClockAuthority(prefill_decode_table(**RUN, **pd)), endpoint
    )
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps({"clock_endpoint": endpoint, "bound_s": 1e6, **RUN, **pd})
    )
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))
    monkeypatch.setenv(PREFILL_URL_ENV, PREFILL_URL)
    stream = channels[1]
    monkeypatch.setattr(
        traffic_lp, "LPRuntime", lambda *_: ScriptedRuntime([(2.0, set())], stream)
    )

    async def main():
        traffic = TrafficLP.from_env()
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)

        async def worker():
            published = [await sub.recv_pyobj() for _ in range(2)]
            push.send_pyobj((_key(0),))
            await held("w", SimpleNamespace(credit=_credit(0), error=None))
            return published

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
            sub.close(linger=0)
        return traffic.http, await worker

    try:
        http, published = _run(main())
    finally:
        server.close()
    assert http == channels[0]
    assert published[1] == (_key(0), 2.0 + ADMIT, 1, "cancel", *to)


def test_a_1p1d_hold_settles_the_frontend_d_stream(tmp_path):
    """Behind a prefill-decode router the hold reads frontend-D's stream: the
    released final is reported, its return passed, and the run finishes."""
    stream = "frontend-D->traffic:stream"

    async def main():
        rt = ScriptedRuntime([(1.0, {0})], stream)
        traffic = TrafficLP(rt, str(tmp_path / "lp"), stream=stream)
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        push.send_pyobj((_key(0), 0, 1.0, True))
        await held("worker_0", SimpleNamespace(credit=_credit(0), error=None))
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
        return passed, rt.released

    passed, released = _run(main())
    assert passed == [0] and released == {stream: set()}


def test_a_cancel_closes_the_open_requests_and_drops_their_later_events(tmp_path):
    """Credits 0 and 1 are open at the grace deadline, 2.0. The cancel stamps
    one http send per credit for its worker; their cancelled returns, which
    the worker sends 50 ms after writing the cancels, are passed before the
    next clock call. Credit 0's event read past the cancel is recorded with no
    arrival check, and the event released after it that no worker reports is
    dropped, so the run finishes with nothing open."""

    class Runtime(ScriptedRuntime):
        def next_event(self, t, t_daemon=INF):
            passed_at.append(list(passed))
            return super().next_event(t, t_daemon)

    passed, passed_at = [], []

    async def main():
        rt = Runtime([(1.0, {0}), (3.0, {1, 2})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)

        async def worker():
            published = [await sub.recv_pyobj() for _ in range(4)]
            for key, *_ in published[2:]:
                push.send_pyobj((key,))
            push.send_pyobj((_key(0), 1, 2.5, False))
            await asyncio.sleep(0.05)
            for num in (1, 0):
                await held("w", SimpleNamespace(credit=_credit(num), error=None))
            return published

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        traffic.send(_key(1))
        push.send_pyobj((_key(0), 0, 1.0, False))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
            sub.close(linger=0)
        return await worker, rt.calls

    published, calls = _run(main())
    assert published[2:] == [
        (_key(0), 2.0 + ADMIT, 2, "cancel"),
        (_key(1), 2.0 + ADMIT, 3, "cancel"),
    ]
    assert calls == [2.0, 2.0, INF, INF]
    assert passed_at == [[], [], [0, 1], [0, 1]]


def test_returns_whose_finals_share_a_grant_pass_in_stream_order(tmp_path):
    """Credits 0 and 1 end in one grant, stream seqs 0 and 1. Credit 1's return
    reaches the hold first and credit 0's 50 ms later; both are passed in
    stream order, so the next turns aiperf schedules from them keep it."""

    async def main():
        rt = ScriptedRuntime([(1.0, {0, 1})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        traffic.send(_key(1))
        push.send_pyobj((_key(0), 0, 1.0, True))
        push.send_pyobj((_key(1), 1, 1.0, True))
        await held("w", SimpleNamespace(credit=_credit(1), error=None))
        while rt.now < 1.0 or 1 not in traffic._reports[STREAM]:
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.05)
        await held("w", SimpleNamespace(credit=_credit(0), error=None))
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
        return passed

    assert _run(main()) == [0, 1]


def _stamped(tmp_path, instants, seed=None, **lp) -> list[tuple]:
    """aiperf sends the turns ``instants[k]`` lists, each (conversation, turn),
    at ``k`` s in the order listed, numbering each one's credit as it sends it.
    Each stamp as a worker reads it, its turn in place of its key: (arrival,
    seq, conversation, turn), then ``"jitter", <bytes>`` if it has one, by seq.
    `lp`: more arguments for the traffic LP."""

    async def main():
        prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
        # A stream event released at 100 s that no worker reports holds the
        # traffic LP there, its requests open, while the stamps are read.
        traffic = TrafficLP(ScriptedRuntime([(100.0, {0})]), prefix, seed=seed, **lp)
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(addresses(prefix)[0])
        sub.subscribe(b"")
        await traffic.subscribed(1)
        turns = {}
        for at, sends in enumerate(instants):
            while traffic.now() < at:
                await traffic.wait(float(at))
            for conversation, turn in sends:
                credit = _credit(len(turns), conversation, turn)
                turns[_key(credit.id)] = conversation, turn
                traffic.send(_key(credit.id), send_rank(credit))
        stamps = [await sub.recv_pyobj() for _ in turns]
        traffic.done.cancel()
        sub.close(linger=0)
        return sorted(
            (arrival, seq, *turns[key], *more) for key, arrival, seq, *more in stamps
        )

    return _run(main())


#: Turns aiperf sends at one instant, as (conversation, turn): two sessions'
#: next turns, a subagent's first and a new session's first.
BURST = (("s2", 9), ("s1", 4), ("s1::sa:0", 0), ("s3", 0))


def test_one_instant_s_turns_take_the_same_seqs_whatever_order_aiperf_sends_them_in(
    tmp_path,
):
    """aiperf sends one instant's turns in the order its tasks happen to run,
    which follows the wall clock, and numbers their credits in that order:
    each turn's seq follows its conversation and turn instead."""
    runs = [
        _stamped(tmp_path, [sends])
        for sends in (BURST, BURST[::-1], BURST[2:] + BURST[:2])
    ]
    assert runs[1] == runs[0] and runs[2] == runs[0]
    assert runs[0] == [
        (ADMIT, 0, "s1", 4),
        (ADMIT, 1, "s1::sa:0", 0),
        (ADMIT, 2, "s2", 9),
        (ADMIT, 3, "s3", 0),
    ]


def test_a_seed_draws_one_instant_s_order_the_same_whatever_order_aiperf_sends_in(
    tmp_path,
):
    """Seeds 1 and 2 each give the burst's turns an order of their own,
    neither the one their ranks give, whatever order aiperf sends them in; the
    seqs and their arrival stay as they were."""
    plain = _stamped(tmp_path, [BURST])
    one = [_stamped(tmp_path, [sends], "1") for sends in (BURST, BURST[::-1])]
    two = _stamped(tmp_path, [BURST], "2")
    assert one[0] == one[1]
    assert len({tuple(s[2:] for s in run) for run in (plain, one[0], two)}) == 3
    assert [s[:2] for s in plain] == [s[:2] for s in one[0]] == [s[:2] for s in two]


def _jitters(stamps) -> dict[tuple, float]:
    """Each turn's intake jitter in `_stamped`'s stamps, by (conversation, turn)."""
    assert all(s[4] == "jitter" and len(s) == 6 for s in stamps)
    return {(s[2], s[3]): s[5] for s in stamps}


def test_a_seed_gives_each_turn_one_intake_jitter_whatever_order_aiperf_sends_in(
    tmp_path,
):
    """Seed 1 gives each of the burst's turns an intake jitter its stamp
    carries, drawn by its conversation and turn alone: the stamps are the same,
    jitters and all, whichever order aiperf sends the turns in, and at
    whichever instant."""
    runs = [
        _stamped(tmp_path, [sends], "1")
        for sends in (BURST, BURST[::-1], BURST[2:] + BURST[:2])
    ]
    assert runs[1] == runs[0] and runs[2] == runs[0]
    later = _jitters(_stamped(tmp_path, [[("x", 0)], BURST], "1"))
    assert {k: later[k] for k in BURST} == _jitters(runs[0])
    print(f"\n  seed 1 jitters (bytes): {_jitters(runs[0])}")
    assert all(0 < j < math.inf for j in _jitters(runs[0]).values())


def test_each_seed_draws_its_own_jitters_and_no_seed_draws_none(tmp_path):
    """Seeds 1 and 2 give each turn a jitter of their own, so the frontend
    orders the burst two ways; with no seed, or a median of 0, no stamp carries
    one, and the frontend takes the exact intake order."""
    one, two = (_jitters(_stamped(tmp_path, [BURST], seed)) for seed in ("1", "2"))
    assert all(one[k] != two[k] for k in BURST)
    assert sorted(BURST, key=one.get) != sorted(BURST, key=two.get)
    for stamps in (
        _stamped(tmp_path, [BURST]),
        _stamped(tmp_path, [BURST], "1", jitter_median=0.0),
    ):
        assert [len(s) for s in stamps] == [4] * len(BURST)
    with pytest.raises(ValueError, match="no count of bytes"):
        TrafficLP(None, str(tmp_path / "lp-x"), seed="1", jitter_median=-1.0)


def test_the_intake_jitter_is_log_normal_about_the_median_it_names():
    """Over many turns a seed's jitters have the median asked for, 48 kB by
    default, and the real burst's spread of send offsets in their logs; each
    draw is the same every time, and apart from the seq order's draw."""
    lp = SimpleNamespace(seed="7", jitter_median=INTAKE_JITTER_BYTES)
    ranks = [(0, "profiling", f"t{i}", i % 5, "") for i in range(4000)]
    draws = [TrafficLP.jitter(lp, rank) for rank in ranks]
    assert draws == [TrafficLP.jitter(lp, rank) for rank in ranks]
    logs = [math.log(d) for d in draws]
    median = sorted(draws)[len(draws) // 2]
    sigma = (sum((x - sum(logs) / len(logs)) ** 2 for x in logs) / len(logs)) ** 0.5
    print(f"\n  median {median:.0f} B, log sigma {sigma:.3f}")
    assert median == pytest.approx(INTAKE_JITTER_BYTES, rel=0.06)
    assert sigma == pytest.approx(INTAKE_JITTER_SIGMA, rel=0.04)
    halved = SimpleNamespace(seed="7", jitter_median=INTAKE_JITTER_BYTES / 2)
    assert [TrafficLP.jitter(halved, r) for r in ranks[:5]] == pytest.approx(
        [d / 2 for d in draws[:5]]
    )
    assert (
        TrafficLP.jitter(SimpleNamespace(seed=None, jitter_median=1.0), ranks[0])
        is None
    )


def test_turns_sent_at_a_later_instant_take_later_seqs_seeded_or_not(tmp_path):
    """Traces z and y send a turn at 0 s, b and a at 1 s: each instant's turns
    are stamped at the end of its own hold, so their ranks order them only
    within it."""
    instants = [[("z", 3), ("y", 1)], [("b", 0), ("a", 5)]]
    assert _stamped(tmp_path, instants) == [
        (ADMIT, 0, "y", 1),
        (ADMIT, 1, "z", 3),
        (1.0 + ADMIT, 2, "a", 5),
        (1.0 + ADMIT, 3, "b", 0),
    ]
    seeded = _stamped(tmp_path, instants, "1")
    assert [s[:2] for s in seeded] == [
        (ADMIT, 0),
        (ADMIT, 1),
        (1.0 + ADMIT, 2),
        (1.0 + ADMIT, 3),
    ]
    assert {s[2] for s in seeded[:2]} == {"y", "z"}


def test_a_cancel_closes_one_instant_s_requests_in_their_seqs_order(tmp_path):
    """aiperf sends trace b's turn, then trace a's, at 0 s, and cancels both
    at the grace deadline, 2.0: a's request takes seq 0 and its cancel seq 2,
    b's seq 1 and 3, whichever aiperf sent first."""

    async def main():
        prefix = str(tmp_path / "lp")
        traffic = TrafficLP(ScriptedRuntime([(2.0, set())]), prefix)
        stamps, reports = addresses(prefix)
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)

        async def worker():
            published = [await sub.recv_pyobj() for _ in range(4)]
            for key, *_ in published[2:]:
                push.send_pyobj((key,))
            return published

        worker = asyncio.ensure_future(worker())
        for num, conversation in enumerate("ba"):
            traffic.send(_key(num), send_rank(_credit(num, conversation)))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        published = await worker
        traffic.done.cancel()  # the hold waits for their returns
        push.close(linger=0)
        sub.close(linger=0)
        return published

    a, b = _key(1), _key(0)
    assert _run(main()) == [
        (a, ADMIT, 0),
        (b, ADMIT, 1),
        (a, 2.0 + ADMIT, 2, "cancel"),
        (b, 2.0 + ADMIT, 3, "cancel"),
    ]


def test_every_cancel_of_a_burst_reaches_a_worker_that_lags_behind_it(tmp_path):
    """10,000 requests are open at the grace deadline, their send stamps read
    as each instant's are published. The worker reads nothing while the cancel
    burst is published, then reports each cancel it gets written: every one
    reaches it and `cancel` returns. Two c=512 runs on a loaded node hung
    there (#3819): PUB's high-water mark dropped the last 114 of 769 cancels
    to every worker, whose cancels were never written, so `cancel`, the hold
    and the clock waited forever."""
    n, per_instant = 10_000, 400

    async def main():
        prefix = str(tmp_path / "lp")
        traffic = TrafficLP(ScriptedRuntime([]), prefix)
        stamps, reports = addresses(prefix)
        # A blocking socket: while the worker reads, the loop, and with it the
        # owner's clock calls, waits.
        sub = zmq.Context.instance().socket(zmq.SUB)
        sub.setsockopt(zmq.RCVTIMEO, 2000)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.setsockopt(zmq.SNDHWM, 0)  # the reports wait for the loop, unread
        push.connect(reports)
        try:
            for first in range(0, n, per_instant):
                for num in range(first, first + per_instant):
                    traffic.send(_key(num))
                t = 1.0 + first // per_instant
                while traffic.now() < t:
                    await traffic.wait(t)
                for _ in range(per_instant):
                    sub.recv_pyobj()
            cancelling = asyncio.ensure_future(traffic.cancel())
            while not traffic.cancelled:  # the burst is out once they are closed
                await asyncio.wait({cancelling}, timeout=0.05)
            got = []
            with contextlib.suppress(zmq.Again):
                while len(got) < n:
                    key, *_, kind = sub.recv_pyobj()
                    got.append((key, kind))
                    push.send_pyobj((key,))
            # Not one lost, or `cancel` waits for its report forever.
            assert got == [(_key(num), "cancel") for num in range(n)]
            await asyncio.wait_for(cancelling, 10)
        finally:
            traffic.done.cancel()  # the hold waits for their returns
            push.close(linger=0)
            sub.close(linger=0)

    _run(main())


def test_a_cancel_not_written_is_named_while_it_waits(tmp_path, monkeypatch, caplog):
    """A cancel its worker never reports written keeps `cancel` waiting, and
    the log names it every ``DIAG_S`` wall seconds."""
    monkeypatch.setattr(traffic_lp, "DIAG_S", 0.05)

    async def main():
        traffic = TrafficLP(ScriptedRuntime([]), str(tmp_path / "lp"))
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        traffic.send(_key(1))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        cancelling = asyncio.ensure_future(traffic.cancel())
        push.send_pyobj((_key(0),))
        try:
            await asyncio.wait({cancelling}, timeout=0.5)
            return cancelling.done()
        finally:
            cancelling.cancel()
            traffic.done.cancel()
            push.close(linger=0)

    assert not _run(main())
    named = [r.getMessage() for r in caplog.records if "cancels of" in r.getMessage()]
    assert named and f"cancels of [{_key(1)}] not reported written" in named[-1]


def test_a_cancel_waits_for_a_released_final_s_return_before_it_stamps(tmp_path):
    """Credits 0 and 1 are open; the grant at the grace deadline, 2.0, releases
    credit 0's final, whose return reaches the hold 50 ms after aiperf cancels.
    The cancel waits for that return, so credit 0 completes and only credit 1
    gets a cancel."""

    async def main():
        rt = ScriptedRuntime([(2.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)
        passed, cancels = [], []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)

        async def worker():
            while True:
                key, *_, kind = await sub.recv_pyobj()
                if kind == "cancel":
                    cancels.append(key)
                    push.send_pyobj((key,))
                    ret = SimpleNamespace(credit=_credit(key[2]), error=None)
                    await held("w", ret)

        async def late_return():
            await asyncio.sleep(0.05)
            await held("w", SimpleNamespace(credit=_credit(0), error=None))

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        traffic.send(_key(1))
        push.send_pyobj((_key(0), 0, 2.0, True))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        late = asyncio.ensure_future(late_return())
        await traffic.cancel()
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            worker.cancel()
            late.cancel()
            push.close(linger=0)
            sub.close(linger=0)
        return cancels, passed

    cancels, passed = _run(main())
    assert cancels == [_key(1)]
    assert passed == [0, 1]


#: An encoding ingress of two threads, its terms dyadic so its sums are exact.
INGRESS = {
    "fixed_s": 0.5,
    "per_byte_s": 2.0**-10,
    "workers": 2,
    "router_per_byte_s": 2.0**-13,
}


async def _behind_an_ingress(tmp_path, sizes, script, then=None):
    """aiperf sends credits 0, 1, ... at 0 s, one a trace, behind `INGRESS`;
    no stamp is published before every size is reported, which a worker does
    for credit k once 0.1 s has passed, with `sizes[k]` bytes, None for an
    errored return in its place. `then(traffic, sub, push)` runs after the
    stamps are read. The stamps, by seq, and what `then` returns."""
    prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
    rt = ScriptedRuntime(script)
    traffic = TrafficLP(rt, prefix, ingress=Ingress(INGRESS, ADMIT))
    stamps, reports = addresses(prefix)
    sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
    sub.connect(stamps)
    sub.subscribe(b"")
    await traffic.subscribed(1)
    push = zmq.Context.instance().socket(zmq.PUSH)
    push.connect(reports)

    async def on_return(worker_id, ret):
        pass

    held = traffic.hold(on_return)
    for num in range(len(sizes)):
        traffic.send(_key(num), send_rank(_credit(num)))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(sub.recv_pyobj(), 0.1)
        for num, size in enumerate(sizes):
            if size is None:
                await held("w", SimpleNamespace(credit=_credit(num), error="refused"))
            else:
                push.send_pyobj((_key(num), size))
        published = sorted([await sub.recv_pyobj() for _ in sizes], key=lambda s: s[2])
        more = then and await then(traffic, sub, push)
    finally:
        traffic.done.cancel()
        push.close(linger=0)
        sub.close(linger=0)
    return published, more


def test_behind_an_ingress_requests_reach_the_router_past_its_threads(tmp_path):
    """Credits 0, 1 and 2 at 0 s with 1, 2 and 0.5 KiB bodies: none is
    stamped before its worker reports its size; each reaches the ingress at the
    channel's lookahead, where its record starts, and the receiver once a
    thread has held it 0.5 s plus 1 s a KiB and the router has parsed it, 1/8 s
    a KiB. The third waits for the first thread to come free."""
    published, _ = _run(_behind_an_ingress(tmp_path, [1024, 2048, 512], [(100.0, {0})]))
    first = ADMIT + 0.5 + 1.0  # the first thread comes free
    expected = [first + 0.125, ADMIT + 0.5 + 2.0 + 0.25, first + 0.5 + 0.5 + 0.0625]
    assert published == [
        (_key(num), at, num, "start", ADMIT) for num, at in enumerate(expected)
    ]


def test_behind_an_ingress_a_request_that_failed_unsent_takes_no_thread(tmp_path):
    """Credit 0's request failed before its worker sent it, so no size comes:
    its return lets the hold stamp it at the lookahead, and credit 1 takes the
    first thread."""
    published, _ = _run(_behind_an_ingress(tmp_path, [None, 1024], [(100.0, {0})]))
    assert published == [
        (_key(0), ADMIT, 0, "start", ADMIT),
        (_key(1), ADMIT + 0.5 + 1.0 + 0.125, 1, "start", ADMIT),
    ]


def test_behind_an_ingress_a_cancel_arrives_no_earlier_than_its_request(tmp_path):
    """aiperf cancels credits 0 and 1 at its grace deadline, 2.0: credit 1,
    with 4 KiB, reaches the router about 5.0 s, so its cancel does too, one seq
    later; credit 0 was there by then, and its cancel takes the lookahead. The
    grant at 2.0 releases an event of credit 0's, which holds the traffic LP at
    2.0 until it is reported, once aiperf is cancelling."""

    async def then(traffic, sub, push):
        while traffic.now() < 2.0:
            await asyncio.sleep(0.001)
        cancelling = asyncio.ensure_future(traffic.cancel())
        await asyncio.sleep(0)  # the cancel waits for the hold
        push.send_pyobj((_key(0), 0, 2.0, False))
        cancels = [await sub.recv_pyobj() for _ in range(2)]
        for key, *_ in cancels:
            push.send_pyobj((key,))
        await cancelling
        return cancels

    published, cancels = _run(
        _behind_an_ingress(tmp_path, [64, 4096], [(2.0, {0})], then)
    )
    last = ADMIT + 0.5 + 4.0 + 0.5
    assert [at for _, at, *_ in published] == [ADMIT + 0.5 + 0.0625 + 2.0**-7, last]
    assert cancels == [
        (_key(0), 2.0 + ADMIT, 2, "cancel"),
        (_key(1), last, 3, "cancel"),
    ]


def test_a_run_file_with_an_ingress_gives_the_traffic_lp_its_queue(
    tmp_path, monkeypatch
):
    """Behind the router LP the ingress sits in front of it, its lookahead the
    channel's into the router; the arrival the runtime logs is past the hop.
    A run file with none builds none, and its send is the lookahead's."""
    pd = {"router_s": 2.0**-12, "kv_write_req_s": 2.0**-10, "router_in_s": 2.0**-14}
    table = prefill_decode_table(**RUN, **pd)
    http = "traffic->router:http"
    sent = {}
    for name, more in (("plain", {}), ("ingress", {"ingress": INGRESS})):
        endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
        server = clock_transport.serve(ClockAuthority(table), endpoint)
        run_file = tmp_path / f"{name}.json"
        run = {"clock_endpoint": endpoint, "bound_s": 1e6, **RUN, **pd, **more}
        run_file.write_text(json.dumps(run))
        monkeypatch.setenv(RUN_ENV, str(run_file))
        monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / f"lp-{name}"))

        async def main():
            traffic = TrafficLP.from_env()
            try:
                traffic.send(_key(0))
                traffic._take((_key(0), 1024))  # its worker's report
                traffic._stamp_sends()  # as the hold does once aiperf has caught up
                return traffic.ingress, traffic.rt.send_log
            finally:
                for task in (*traffic._tasks, traffic.done):
                    task.cancel()
                traffic._pub.close(linger=0)
                traffic._pull.close(linger=0)

        try:
            sent[name] = _run(main())
        finally:
            server.close()
    assert sent["plain"] == (None, [(http, 0, table.lookahead(http))])
    ingress, log = sent["ingress"]
    assert ingress.lookahead_s == table.lookahead(http)
    assert log == [(http, 0, table.lookahead(http) + 0.5 + 1.0 + 0.125)]


class StragglerRuntime(ScriptedRuntime):
    """``check_arrival`` with ``LPRuntime``'s rule: a report of an unreleased seq
    whose arrival the LP has already passed is a straggler."""

    def check_arrival(self, ch, arrival, seq) -> None:
        if seq not in self.released[ch] and arrival < self.now:
            raise Straggler(f"{ch} seq {seq} arrives at {arrival}, now {self.now}")


def test_a_cancelled_request_s_report_read_after_its_seq_is_dropped(tmp_path):
    """Credits 0 and 1 are cancelled at 2.0 and their returns passed. The grant
    at 3.0 releases credit 0's stream seq 1 with no request open, so the hold
    drops it; its report (arrival 2.5) is read after that and the run
    finishes."""

    async def main():
        rt = StragglerRuntime([(1.0, {0}), (3.0, {1})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)
        passed = []

        async def on_return(worker_id, ret):
            passed.append(ret.credit.id)

        held = traffic.hold(on_return)

        async def worker():
            published = [await sub.recv_pyobj() for _ in range(4)]
            for key, *_ in published[2:]:
                push.send_pyobj((key,))
            await asyncio.sleep(0.05)
            for num in (0, 1):
                await held("w", SimpleNamespace(credit=_credit(num), error=None))

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        traffic.send(_key(1))
        push.send_pyobj((_key(0), 0, 1.0, False))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        await worker
        while traffic.now() < 3.0:
            await traffic.wait(3.0)
        push.send_pyobj((_key(0), 1, 2.5, False))
        await asyncio.sleep(0.1)
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
            sub.close(linger=0)
        return passed

    assert _run(main()) == [0, 1]


def test_a_send_after_a_cancel_fails_the_run_by_name(tmp_path, monkeypatch):
    """Credit 0 is cancelled at 2.0, the grace deadline of a phase before the
    last, and aiperf then sends credit 5. Credit 0's worker stopped reading, so
    the grant at 3.0 releases its stream seq 0 and no one reports it: the send
    is refused and the run fails naming both, instead of holding for seq 0."""
    monkeypatch.setattr("compass_harness.traffic_lp.DIAG_S", 0.05)

    async def main():
        rt = ScriptedRuntime([(3.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)

        async def worker():
            _, (key, *_) = [await sub.recv_pyobj() for _ in range(2)]
            push.send_pyobj((key,))
            await held("w", SimpleNamespace(credit=_credit(0), error=None))

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        await worker
        refused = None
        try:
            traffic.send(_key(5))
        except SendAfterCancel as e:
            refused = e
        try:
            with pytest.raises(SendAfterCancel) as failed:
                await asyncio.wait_for(traffic.done, 2)
        finally:
            push.close(linger=0)
            sub.close(linger=0)
        return refused, failed.value

    refused, failed = _run(main())
    assert failed is refused
    assert str(refused) == (
        f"request {_key(5)} sent after a cancel closed requests [{_key(0)}]: their "
        f"stream seqs released later on {STREAM} are never reported, so the hold "
        "would wait forever"
    )


def test_a_report_the_reader_rejects_fails_the_run(tmp_path):
    """Credit 0 is open and its stream seq 0 released at 1.0, unreported. A
    report of seq 1 with arrival 0.5, read after that grant, is a straggler:
    the run fails with it instead of holding for seq 0 forever."""

    async def main():
        rt = StragglerRuntime([(1.0, {0})])
        traffic = TrafficLP(rt, str(tmp_path / "lp"))
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(str(tmp_path / "lp"))[1])
        traffic.send(_key(0))
        while traffic.now() < 1.0:
            await traffic.wait(1.0)
        push.send_pyobj((_key(0), 1, 0.5, False))
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)

    with pytest.raises(Straggler, match="seq 1 arrives at 0.5, now 1.0"):
        _run(main())


def test_a_failed_traffic_lp_tells_aiperf_the_run_failed(tmp_path, monkeypatch):
    """The reader rejects a report, as above, under the router. The router
    publishes an error the controller keeps as an exit error, then the cancel
    the records manager finishes on, whose log line names the error."""
    from aiperf.controller.result_join_coordinator import ResultJoinCoordinator
    from aiperf.controller.system_controller import SystemController
    from aiperf.records.records_manager import RecordsManager

    sent, cancelled = [], asyncio.Event()

    class Bus:
        async def publish(self, message):
            message.to_json_bytes()  # as the pub client sends it
            sent.append(message)
            if isinstance(message, ProfileCancelCommand):
                cancelled.set()

    def init(self, **kw):
        self.comms = SimpleNamespace(create_pub_client=lambda address: Bus())

    monkeypatch.setattr(StickyCreditRouter, "__init__", init)
    monkeypatch.setattr(CompassCreditRouter, "exception", lambda self, msg: None)

    async def main():
        rt = StragglerRuntime([(1.0, {0})])
        lp = str(tmp_path / "lp")
        monkeypatch.setattr(TrafficLP, "from_env", classmethod(lambda cls: cls(rt, lp)))
        traffic = CompassCreditRouter(run=None, service_id="timing_manager").traffic
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(lp)[1])
        traffic.send(_key(0))
        while traffic.now() < 1.0:
            await traffic.wait(1.0)
        push.send_pyobj((_key(0), 1, 0.5, False))
        try:
            await cancelled.wait()
        finally:
            push.close(linger=0)

    _run(main())
    error, cancel = sent
    assert isinstance(cancel, ProfileCancelCommand)
    assert cancel.service_id == error.service_id == "timing_manager"

    async def shutdown_check():
        pass

    controller = SimpleNamespace(
        _exit_errors=[],
        _result_join_coordinator=ResultJoinCoordinator(),
        error=lambda msg: None,
        _check_and_trigger_shutdown=shutdown_check,
    )
    asyncio.run(SystemController._process_service_error_message(controller, error))
    (exit_error,) = controller._exit_errors
    assert exit_error.error_details.type == "Straggler"
    assert "seq 1 arrives at 0.5, now 1.0" in exit_error.error_details.message

    async def process_results(phase, cancelled):
        pass

    warned = []
    records = SimpleNamespace(
        warning=warned.append,
        _records_tracker=SimpleNamespace(mark_phase_cancelled=lambda phase: None),
        _process_results=process_results,
    )
    asyncio.run(RecordsManager._on_profile_cancel_command(records, cancel))
    (line,) = warned
    assert re.search(
        r'"reason_detail":"traffic LP: Straggler\(.* seq 1 arrives at 0.5, now 1.0',
        line,
    )


def _failed_timing_manager(bus: str, heard) -> None:
    """A timing manager's process on one CPU, whose router fails the run once
    `heard` says that the bus reads what it publishes."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

    async def main():
        client = ZMQPubClient(bus, bind=False)
        await client.initialize()
        probe = ConnectionProbeMessage(service_id="tm", target_service_id="tm")
        while not heard.is_set():
            await client.publish(probe)
            await asyncio.sleep(0.01)
        router = SimpleNamespace(_bus=client, service_id="timing_manager")
        await CompassCreditRouter._fail(router, RuntimeError("planted"))
        await asyncio.Event().wait()

    asyncio.run(main())


def test_a_failed_traffic_lp_s_messages_leave_a_process_on_one_cpu(tmp_path):
    """`publish` returns before ZeroMQ's own thread has sent the message, and on
    one CPU that thread has yet to run when `_fail` returns. Three trials: a
    process that ends there still gets both messages out now and then."""
    fork = multiprocessing.get_context("fork")
    for trial in range(3):
        bus, heard, got = f"ipc://{tmp_path}/bus{trial}", fork.Event(), []
        process = fork.Process(
            target=_failed_timing_manager, args=(bus, heard), daemon=True
        )
        with zmq.Context.instance().socket(zmq.SUB) as sub:
            sub.bind(bus)
            sub.subscribe(b"")
            process.start()
            try:
                while len(got) < 2 and sub.poll(10_000):
                    message = Message.from_json(sub.recv_multipart()[1])
                    heard.set()
                    if not isinstance(message, ConnectionProbeMessage):
                        got.append(type(message))
            finally:
                process.kill()
                process.join()
        assert got == [BaseServiceErrorMessage, ProfileCancelCommand], trial


#: The records manager's results, as the controller's handler reads them.
RESULTS = SimpleNamespace(
    service_id="records_manager",
    results=SimpleNamespace(
        errors=[],
        fatal_errors=[],
        results=SimpleNamespace(records=["a record"], error_summary=None),
    ),
)


async def _nothing(*args) -> None:
    pass


async def _controller(monkeypatch, stop):
    """aiperf's system controller as plugin discovery resolves it, past each
    service's registration and the configure step; the records manager
    advertises ``profile``. Its own handlers and shutdown barrier run, and it
    stops by `stop`."""
    cls = plugins.get_class(PluginType.SERVICE, ServiceType.SYSTEM_CONTROLLER)
    ctl = cls.__new__(cls)
    HooksMixin.__init__(ctl)  # its hooks and logger, as BaseService builds them
    ctl.service_id, ctl.stop, ctl._exit_errors = "system_controller", stop, []
    ctl._processed_command_ids, ctl.publish = set(), _nothing
    ctl.service_manager = SimpleNamespace(service_id_map={}, service_map={})
    ctl._result_join_coordinator = ResultJoinCoordinator()
    ctl._shutdown_lock, ctl._shutdown_triggered = asyncio.Lock(), False
    for name, produces in (("records_manager", ("profile",)), ("timing_manager", ())):
        await ctl._handle_register_service_command(
            RegisterServiceCommand(
                service_id=name,
                service_type=ServiceType(name),
                state=LifecycleState.RUNNING,
                capabilities=tuple(map(make_result_producer_capability, produces)),
            )
        )
    monkeypatch.setattr(SystemController, "_profile_configure_all_services", _nothing)
    await ctl._profile_configure_all_services()
    return ctl


def _router_bus(monkeypatch, publish) -> None:
    """Each router built from here publishes by `publish` and logs nothing."""
    comms = SimpleNamespace(
        create_pub_client=lambda a: SimpleNamespace(publish=publish)
    )
    monkeypatch.setattr(
        StickyCreditRouter, "__init__", lambda s, **kw: setattr(s, "comms", comms)
    )
    monkeypatch.setattr(CompassCreditRouter, "exception", lambda self, msg: None)


async def _deliver(ctl, message) -> None:
    """`message` through aiperf's bus to each of `ctl`'s hooks on its type."""
    message = Message.from_json(message.to_json_bytes())
    for hook in ctl.get_hooks(AIPerfHook.ON_MESSAGE):
        if message.message_type in hook.resolve_params(ctl):
            await hook.func(message)


def test_aiperf_loads_the_compass_system_controller():
    found = plugins.get_class(PluginType.SERVICE, ServiceType.SYSTEM_CONTROLLER)
    assert found is CompassSystemController


#: The engine's work, which it holds past the moment every result is in.
HELD = 50.0


class HoldingEngine(threading.Thread):
    """The engine LP with work to `HELD`, which it holds in wall time until
    `release` is set. It keeps its next grant, or the refusal that ended the
    run, as `got`."""

    def __init__(self, endpoint) -> None:
        super().__init__(name="engine", daemon=True)
        self.endpoint, self.got = endpoint, None
        self.holding, self.release = threading.Event(), threading.Event()

    def run(self) -> None:
        rt = LPRuntime(ENGINE, TABLE, clock_transport.connect(ENGINE, self.endpoint))
        rt.next_event(HELD)
        self.holding.set()
        self.release.wait(10)
        try:
            self.got = rt.next_event(INF)
        except ClockAbort as abort:
            self.got = abort


class TimingManager(threading.Thread):
    """aiperf's timing manager: the router on its own event loop, the traffic
    LP's clock owner. aiperf has sent everything, so the traffic LP asks for
    time until its ``+inf`` grant."""

    def __init__(self) -> None:
        super().__init__(name="timing_manager", daemon=True)
        self.loop, self.router = asyncio.new_event_loop(), None

    def run(self) -> None:
        async def serve():
            self.router = CompassCreditRouter(run=None, service_id="timing_manager")
            self.router.traffic.finish()
            await asyncio.Event().wait()

        with contextlib.suppress(RuntimeError):  # the loop stopped
            self.loop.run_until_complete(serve())

    def kill(self) -> None:
        """aiperf's SIGKILL: the traffic LP's clock connection ends wherever
        the loop is, and the loop stops."""
        fd = os.dup(self.router.traffic.rt.conn.fileno())
        with socket.socket(fileno=fd) as sock, contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        self.loop.call_soon_threadsafe(self.loop.stop)


def test_aiperf_s_shutdown_waits_for_the_traffic_lp_s_inf_grant(tmp_path, monkeypatch):
    """Every result reaches aiperf's controller while the engine holds work,
    so the traffic LP still waits for its ``+inf`` grant, its event loop
    blocked in that wait. The controller stops only once the router reports
    the traffic LP done, and its stop kills the timing manager as aiperf's
    does. Nothing ends the run: the engine is granted ``+inf``, and the
    traffic LP's final-response check runs and passes."""
    run = {**RUN, "bound_s": 100.0, "out_dir": str(tmp_path)}
    server = clock_transport.serve(
        compass_run._RecordingAuthority(run), "tcp://127.0.0.1:0"
    )
    frontend = clock_transport.connect(FRONTEND, server.endpoint)
    frontend.send((NER, INF, [], INF))  # idle throughout
    lp = str(tmp_path / "lp")

    def traffic(cls):
        conn = clock_transport.connect(compass_run.TRAFFIC, server.endpoint)
        return cls(LPRuntime(compass_run.TRAFFIC, TABLE, conn), lp)

    monkeypatch.setattr(TrafficLP, "from_env", classmethod(traffic))
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", None)
    tm, engine, kills = TimingManager(), HoldingEngine(server.endpoint), []

    async def main():
        loop, killed = asyncio.get_running_loop(), asyncio.Event()

        async def publish(message):  # from the timing manager's process
            loop.call_soon_threadsafe(asyncio.ensure_future, _deliver(ctl, message))

        _router_bus(monkeypatch, publish)

        async def stop():
            kills.append(tm.router.traffic.done.done())
            tm.kill()
            killed.set()

        ctl = await _controller(monkeypatch, stop)
        tm.start()
        engine.start()
        assert await asyncio.to_thread(engine.holding.wait, 10)
        await ctl._on_process_records_result_message(RESULTS)  # every result is in
        engine.release.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(killed.wait(), 10)
        return ctl

    try:
        ctl = _run(main())
    finally:
        if not kills:
            tm.loop.call_soon_threadsafe(tm.loop.stop)
        tm.join(10)
        engine.join(10)
        frontend.close()
        server.close()
    assert engine.got == INF
    assert kills == [True]  # once, after the traffic LP was done
    done = tm.router.traffic.done
    assert done.result() is None and tm.router.traffic.now() == INF
    assert ctl._exit_errors == []


def test_a_failing_traffic_lp_still_fails_aiperf_s_run(tmp_path, monkeypatch):
    """Request 0 is open at the ``+inf`` grant, so the traffic LP fails its
    final-response check. The router's service error unregisters the timing
    manager from the traffic domain, so aiperf stops on the records manager's
    results and exits 1 naming the open request."""
    sent, stops, rt, lp = [], [], ScriptedRuntime([]), str(tmp_path / "lp")
    cancelled = asyncio.Event()

    async def publish(message):
        sent.append(message)
        if isinstance(message, ProfileCancelCommand):
            cancelled.set()

    async def stop():
        stops.append("stop")

    _router_bus(monkeypatch, publish)
    monkeypatch.setattr(TrafficLP, "from_env", classmethod(lambda cls: cls(rt, lp)))

    async def timing_manager():
        traffic = CompassCreditRouter(run=None, service_id="timing_manager").traffic
        traffic.send(_key(0))
        traffic.finish()
        await cancelled.wait()

    _run(timing_manager())

    async def controller():
        ctl = await _controller(monkeypatch, stop)
        for message in sent:  # the service error, then the cancel
            await _deliver(ctl, message)
        assert stops == []  # the records manager's results are not in yet
        await ctl._on_process_records_result_message(RESULTS)
        return ctl

    ctl = asyncio.run(controller())
    assert stops == ["stop"]
    (error,) = ctl._exit_errors
    assert error.error_details.type == "UnansweredRequests"
    assert str(_key(0)) in error.error_details.message


@pytest.mark.parametrize("shutdown", [True, False])
def test_an_error_before_every_start_answer_stops_aiperf_once(monkeypatch, shutdown):
    """The traffic LP fails at its first request, before aiperf's Start
    Profiling answers are in. With the shutdown under way the start step
    returns, as raising would cancel it. With none under way it raises, aiperf
    stops on that, and the results that arrive next do not stop it again."""
    stops = []

    async def stop():
        stops.append("stop")

    async def main():
        ctl = await _controller(monkeypatch, stop)
        ctl.id = "system_controller"

        async def answers(*args, **kwargs):
            error = ErrorDetails.from_exception(RuntimeError("first request"))
            await _deliver(
                ctl, BaseServiceErrorMessage(service_id="timing_manager", error=error)
            )
            if shutdown:
                await ctl._on_process_records_result_message(RESULTS)
            return []

        ctl.send_command_and_wait_until_first_error = answers
        raised = pytest.raises(LifecycleOperationError)
        with contextlib.nullcontext() if shutdown else raised:
            await ctl._start_profiling_all_services()
        if not shutdown:
            await ctl._on_process_records_result_message(RESULTS)
        return ctl

    ctl = asyncio.run(main())
    assert stops == ["stop"] * shutdown
    (error,) = ctl._exit_errors
    assert error.error_details.message == "RuntimeError('first request')"


def test_a_conn_pool_hands_out_its_oldest_kept_alive_connection_per_worker():
    """As aiohttp's connector does: the oldest idle connection first, those
    idle past the keepalive closed on the way, one pool per worker; with
    force_close every request opens a new one."""
    pool = ConnPool(300.0)
    assert pool.take("w0", 0.0) is False  # nothing idle yet
    pool.release("w0", 10.0)
    pool.release("w0", 20.0)
    pool.release("w1", 15.0)
    assert pool.take("w0", 309.9) is True  # idle 299.9 s: kept, takes 10.0's
    assert pool.take("w0", 320.5) is False  # 20.0's idle 300.5 s: closed
    assert pool.take("w1", 314.5) is True and pool.take("w1", 314.5) is False
    pool.release(None, 1.0)  # a request with no worker routed gives nothing back
    assert pool.idle.keys() == {"w0", "w1"}
    shut = ConnPool(300.0, force_close=True)
    shut.release("w0", 1.0)
    assert shut.take("w0", 2.0) is False
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="keepalive"):
            ConnPool(bad)


def test_a_send_at_exactly_the_keepalive_opens_a_new_connection():
    """aiperf's idle cap resends a turn at its previous request's end plus the
    keepalive: that connection counts as closed however the clock rounds the
    sum, as the real client's do (#752 DPA4 c8: 7 of 7 such sends opened a new
    one); one idle a little less than the keepalive is still kept."""
    for end in (0.1, 7.3, 1234.5678, 299.9999999):
        pool = ConnPool(300.0)
        pool.release("w0", end)
        assert pool.take("w0", end + 300.0) is False
        pool.release("w0", end)
        assert pool.take("w0", end + 300.0 - 10 * KEEPALIVE_SLACK_S) is True


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("1", True)])
def test_the_conn_pool_is_on_only_for_1(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv(CONN_POOL_ENV, raising=False)
    else:
        monkeypatch.setenv(CONN_POOL_ENV, value)
    assert conn_pool_on() is on


@pytest.mark.parametrize("value", ["0", "yes", "300"])
def test_any_other_conn_pool_value_is_refused(monkeypatch, value):
    monkeypatch.setenv(CONN_POOL_ENV, value)
    with pytest.raises(ValueError, match=CONN_POOL_ENV):
        conn_pool_on()


def test_a_send_with_no_kept_alive_connection_on_its_worker_is_stamped_new(tmp_path):
    """Credits 0 (session a) and 1 (session b, open throughout) go to workers
    0 and 1 at 0 s; 0 ends at 1.0 s (stream seq 0), and worker 0 holds the
    only idle connection. At 2 s credits 3 and 2, new sessions, are sent in
    that order, and are routed in seq order: 2 goes to the least loaded
    worker, 0, and takes 0's connection; 3 goes to worker 1 and opens a new
    one, as 0 and 1 did. Without a pool no stamp names a connection."""

    async def main(pooled):
        prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
        # Stream seq 1, released at 100 s and never reported, holds the
        # traffic LP there while the stamps are read.
        rt = ScriptedRuntime([(1.0, {0}), (100.0, {1})])
        traffic = TrafficLP(rt, prefix)
        if pooled:
            traffic.conn_pool = ConnPool(300.0)

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(addresses(prefix)[0])
        sub.subscribe(b"")
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(prefix)[1])
        await traffic.subscribed(1)
        traffic.send(_key(0), sent=_sent("a"))
        traffic.send(_key(1), sent=_sent("b"))
        stamps = [await sub.recv_pyobj() for _ in range(2)]
        push.send_pyobj((_key(0), 0, 1.0, True))
        await held("worker_0", SimpleNamespace(credit=_credit(0), error=None))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        traffic.send(_key(3), sent=_sent("d"))
        traffic.send(_key(2), sent=_sent("c"))
        stamps += [await sub.recv_pyobj() for _ in range(2)]
        traffic.done.cancel()
        sub.close(linger=0)
        push.close(linger=0)
        stamped = {key[2]: (seq, *more) for key, _, seq, *more in stamps}
        return stamped, {key[2]: w for key, w in traffic._workers.items()}

    assert _run(main(True)) == (
        {0: (0, "new", True), 1: (1, "new", True), 2: (2,), 3: (3, "new", True)},
        {1: 1, 2: 0, 3: 1},
    )
    assert _run(main(False)) == ({0: (0,), 1: (1,), 2: (2,), 3: (3,)}, {})


def test_the_router_hands_the_pool_each_credit_and_each_child_entry(ca, monkeypatch):
    """With the pool on, the router builds it from aiperf's own keepalive,
    hands the traffic LP what the pool's copy of aiperf's router reads of each
    credit it sends, and moves that copy's sticky entries as aiperf's branch
    orchestrator moves its own."""
    from aiperf.common.environment import Environment

    monkeypatch.setenv(CONN_POOL_ENV, "1")
    comms = SimpleNamespace(create_pub_client=lambda address: None)
    monkeypatch.setattr(
        StickyCreditRouter, "__init__", lambda s, **kw: setattr(s, "comms", comms)
    )
    monkeypatch.setattr(
        StickyCreditRouter, "register_child_routing", lambda self, parent: None
    )
    upstream = []

    async def send(self, credit):
        upstream.append(credit.id)

    monkeypatch.setattr(StickyCreditRouter, "send_credit", send)

    async def main():
        router = CompassCreditRouter(run=None, service_id="timing_manager")
        router._workers = {"worker_0": None, "worker_1": None}
        pool = router.traffic.conn_pool
        assert pool.keepalive_s == Environment.HTTP.KEEPALIVE_TIMEOUT
        await router.send_credit(_turn(0, "a", final=False))
        await router.send_credit(_turn(1, "b"))
        pool.router.sticky["a"] = [0, 1, False]
        router.register_child_routing("a")
        router.traffic.done.cancel()
        return dict(router.traffic._sent), pool.router.sticky["a"]

    assert _run(main()) == (
        {_key(0): _sent("a", final=False), _key(1): _sent("b")},
        [0, 2, False],
    )
    assert upstream == [0, 1]


@pytest.mark.parametrize("pick", ["worker_0", "worker_1"])
def test_a_pooled_request_s_connection_follows_no_worker_aiperf_picks(
    tmp_path, monkeypatch, pick
):
    """aiperf's router picks a new session's worker by when, on the wall
    clock, each return reached it and by the wall time of each worker's last
    send, so two runs of one configuration see different picks (DEPA2 c64,
    #4917). The pool routes each request on its own copy of that choice, in
    seq order on the traffic LP's view, so its stamps are the same whichever
    worker aiperf picks: credits 0 (session a) and 1 (session b, open
    throughout) go to workers 0 and 1 at 0 s; 0 ends at 1.0 s; at 2 s credit
    2 (session c) goes to the least loaded worker, 0, and takes 0's
    connection."""
    comms = SimpleNamespace(create_pub_client=lambda address: None)
    monkeypatch.setattr(
        StickyCreditRouter, "__init__", lambda s, **kw: setattr(s, "comms", comms)
    )
    monkeypatch.setattr(StickyCreditRouter, "_track_credit_sent", lambda *a: None)
    picks = {0: "worker_0", 1: "worker_1", 2: pick}

    async def upstream(self, credit):  # aiperf tracks its pick before an await
        self._track_credit_sent(picks[credit.id], credit.id)

    monkeypatch.setattr(StickyCreditRouter, "send_credit", upstream)
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", None)
    monkeypatch.setenv(CONN_POOL_ENV, "1")

    async def main():
        prefix = str(tmp_path / f"lp-{uuid.uuid4().hex[:8]}")
        # Stream seq 1, released at 100 s and never reported, holds the
        # traffic LP there while the stamps are read.
        traffic = TrafficLP(ScriptedRuntime([(1.0, {0}), (100.0, {1})]), prefix)
        monkeypatch.setattr(TrafficLP, "from_env", lambda: traffic)
        router = CompassCreditRouter(run=None, service_id="timing_manager")
        router._workers = {"worker_0": None, "worker_1": None}

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(addresses(prefix)[0])
        sub.subscribe(b"")
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(addresses(prefix)[1])
        await traffic.subscribed(1)
        await router.send_credit(_turn(0, "a"))
        await router.send_credit(_turn(1, "b"))
        stamps = [await sub.recv_pyobj() for _ in range(2)]
        push.send_pyobj((_key(0), 0, 1.0, True))
        await held(picks[0], SimpleNamespace(credit=_credit(0, "a"), error=None))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await router.send_credit(_turn(2, "c"))
        stamps.append(await sub.recv_pyobj())
        traffic.done.cancel()
        sub.close(linger=0)
        push.close(linger=0)
        return {key[2]: (seq, *more) for key, _, seq, *more in stamps}

    assert _run(main()) == {0: (0, "new", True), 1: (1, "new", True), 2: (2,)}


def test_in_aiperf_order_one_instant_s_turns_take_seqs_as_aiperf_sent_them(tmp_path):
    """With aiperf_order the burst's turns take their seqs in the order aiperf
    sent them, its credit issue order, whatever their ranks or a seed say; the
    seqs and their arrival stay as they were, and a seed still draws jitters."""
    for sends in (BURST, BURST[::-1], BURST[2:] + BURST[:2]):
        for seed in (None, "1"):
            got = _stamped(tmp_path, [sends], seed, aiperf_order=True)
            assert [s[2:4] for s in got] == list(sends)
            assert [s[:2] for s in got] == [(ADMIT, k) for k in range(len(BURST))]
            assert all(len(s) == (6 if seed else 4) for s in got)


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("aiperf", True)])
def test_aiperf_send_order_is_on_only_for_aiperf(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv(SEND_ORDER_ENV, raising=False)
    else:
        monkeypatch.setenv(SEND_ORDER_ENV, value)
    assert send_order_aiperf() is on


@pytest.mark.parametrize("value", ["credit", "rank", "AIPERF"])
def test_any_other_send_order_value_is_refused(monkeypatch, value):
    monkeypatch.setenv(SEND_ORDER_ENV, value)
    with pytest.raises(ValueError, match=SEND_ORDER_ENV):
        send_order_aiperf()


def test_in_aiperf_order_the_scheduler_s_fire_order_comes_before_credit_order(tmp_path):
    """aiperf issues credits 0..3 at one instant, but its scheduler fired the
    timers of 2, 0 and 3 in that order (its tasks' awaits then reordered the
    issue), and no timer fired credit 1's: seqs go 2, 0, 3, then 1."""

    async def main():
        prefix = str(tmp_path / "lp")
        traffic = TrafficLP(ScriptedRuntime([(100.0, {0})]), prefix, aiperf_order=True)
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(addresses(prefix)[0])
        sub.subscribe(b"")
        await traffic.subscribed(1)
        for num, fired in ((0, 7), (1, None), (2, 5), (3, 9)):
            traffic.send(_key(num), None, fired)
        stamps = [await sub.recv_pyobj() for _ in range(4)]
        traffic.done.cancel()
        sub.close(linger=0)
        return [key[2] for key, _, seq, *_ in sorted(stamps, key=lambda s: s[2])]

    assert _run(main()) == [2, 0, 3, 1]
