# SPDX-License-Identifier: MIT
"""Same-instant loop work against the threads that post to the loop (#3720).

A frontend loop hears of a station job's end and of an output frame's
callbacks from other threads: `SimExecutor._serve` posts ``place`` and
`CompassEventLoop.job_end` posts the ``call_at`` of the frame's callbacks.
Where a request's resume falls among the loop work due at one LP instant must
follow the LP clock and a stable key, never the loop turn a thread's post
lands in.

The case is the c120 seq 902 one, frontend-D at 605.1617: a relayed decode
request's tokenizer job, which charges nothing (its prompt comes as token ids),
is submitted just before an output frame arrives; another coroutine, some loop
turns later, charges the loop across that arrival; the frame wakes a batch of
stream handlers that charge an event, then a final message, a few turns
apart. Each case runs with a fast and a slow serve thread and a fast and a
slow output thread, wall delays only, and compares where the request sends:
a fast serve thread has posted ``place`` before the request yields; a slow one
ends only once the loop starts its next charge; a slow output thread ends its
frame's job 0.3 wall seconds late.

Off, as on the base, the cases marked `FLIP` send at two places: a job's
result timer, due once placed, is set in the loop turn the fast thread's post
lands in, or at the next charge, and fires the turn after; the output thread's
speed moves nothing, since the clock owner waits for its frame's job to end.
Under ``COMPASS_LOOP_PLACE_ON_LOOP=1`` every case sends at one place whatever
the threads take, the slow serve thread's place off, and the debug wall sleep
after each submit (``COMPASS_DEBUG_SUBMIT_WALL_S``) forces the fast one off.
"""

import asyncio
import math
import pickle
import threading
import time
import uuid

import pytest
import zmq
from aiter_stub import stubbed_aiter

from atom.compass import clock_transport
from atom.compass.clock import NER, ClockAuthority, LpId, single_engine_table
from atom.entrypoints.openai import api_server
from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.request import RequestOutput
from atom.utils import clock, get_open_zmq_ipc_path, make_zmq_socket, zmq_shim
from atom.utils.clock import LPRuntime, WrappedSocket
from atom.utils.compass_loop import (
    DEBUG_SUBMIT_WALL_ENV,
    PLACE_ON_LOOP_ENV,
    CompassEventLoop,
    wrap_decode,
)

with stubbed_aiter():
    from atom.model_engine.engine_core_mgr import CoreManager

IPC = 0.001
TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=IPC, stream_s=0.002)
OUT = "engine->frontend:output#dp0"
INF = math.inf
#: The request submits its job `LEAD_S` before the frame arrives; the charge
#: after it spans the arrival. The handlers charge an event, then a final
#: message `HANDLER_HOPS` loop turns later (frontend-D's 6.48 and 58.12 us).
LEAD_S, SPAN_S, EVENT_S, FINAL_S = 5e-6, 16.2e-6, 6.48e-6, 58.12e-6
HANDLERS, HANDLER_HOPS = 3, 2
SLOW_OUT_S = 0.3  # wall seconds a slow output thread's job takes
DELAYS = [(serve, out) for serve in ("fast", "slow") for out in ("fast", "slow")]
FLIP = pytest.mark.xfail(
    strict=True,
    reason="base: a station result's timer is set in the loop turn the serve "
    "thread's place() post lands in (compass_loop.py:286)",
)


def _until(cond) -> None:
    deadline = time.monotonic() + 10
    while not cond():
        assert time.monotonic() < deadline, "not reached in 10 wall seconds"
        time.sleep(0.001)


def _posted(loop, callback) -> bool:
    """Is a handle for `callback` in the loop's ready queue?"""
    try:
        return any(getattr(h, "_callback", None) == callback for h in tuple(loop._ready))
    except RuntimeError:  # a thread appended during the copy
        return False


def _decode(seconds):
    return wrap_decode(lambda ids: "", {"fixed_s": seconds, "tokens_per_s": 1.0})


def _scenario(
    monkeypatch, serve: str, out: str, span_hops, hops=0, handler_hops=HANDLER_HOPS
) -> list:
    """The loop work the request's send falls among, in the order it ran: the
    send, the span's end and each handler's two charges, with LP times.

    With `span_hops` a number, the request submits its job `LEAD_S` before the
    frame arrives and a charge `span_hops` loop turns later spans the arrival;
    with None there is no span, and the request submits at the arrival, `hops`
    loop turns after its timer. A handler's final message is `handler_hops`
    loop turns after its event."""
    endpoint = f"inproc:test-post-order-{uuid.uuid4().hex}"
    server = clock_transport.serve(ClockAuthority(TABLE), endpoint)
    clock_transport.connect(LpId("traffic"), endpoint).send((NER, INF, [], INF))
    frontend = LPRuntime(
        LpId("frontend"), TABLE, clock_transport.connect(LpId("frontend"), endpoint)
    )
    monkeypatch.setattr(clock, "_installed", frontend)
    address = get_open_zmq_ipc_path()
    clock.name_endpoints(0, "", "", address)
    ctx, raw = zmq_shim._Context(), zmq.Context()
    loop = CompassEventLoop()
    span, event, final = _decode(SPAN_S), _decode(EVENT_S), _decode(FINAL_S)
    queues = [asyncio.Queue() for _ in range(HANDLERS)]
    charging = threading.Event()  # the loop's first charge after the job is next
    seen = []

    def deliver(i):
        def callback(out):
            if i == HANDLERS - 1 and out == "slow":
                time.sleep(SLOW_OUT_S)  # wall only: the frame's job ends late
            loop.call_soon_threadsafe(queues[i].put_nowait, out)

        return callback

    mgr = CoreManager.__new__(CoreManager)
    mgr.ctx, mgr.label, mgr._lb_lock, mgr._seq_load = ctx, "fe", threading.Lock(), {}
    # The router state a first token releases: none, the plain load policy.
    mgr._prefix_router = mgr._backlog = mgr._dp_policy = None
    mgr._dp_session_affinity_enabled = False
    mgr._seq_id_to_callback = {i: deliver(i) for i in range(HANDLERS)}
    mgr._flush_stream_batch_fn = api_server.flush_stream_batch
    stop_at = f"inproc://post-order-stop-{uuid.uuid4().hex}"
    thread = mgr._create_output_thread(
        0, make_zmq_socket(ctx, address, zmq.PULL, bind=True), stop_at
    )
    thread.start()
    push = raw.socket(zmq.PUSH)
    push.connect(address)
    engine = LPRuntime(LpId("engine"), TABLE, None)
    engine.start_run()
    frame = [(i, RequestOutput(i, [1], False)) for i in range(HANDLERS)]
    WrappedSocket(engine, push, OUT).send(
        pickle.dumps((EngineCoreRequestType.STREAM, frame))
    )
    clock_transport.connect(LpId("engine"), endpoint).send(
        (NER, INF, engine.send_log, INF)
    )

    async def request():
        def do_preprocess():  # charges nothing: a relayed prompt is token ids
            if serve == "slow":
                assert charging.wait(10)

        ex = loop.executor
        await asyncio.sleep(IPC if span_hops is None else IPC - LEAD_S)
        for _ in range(hops):
            await asyncio.sleep(0)
        job = loop.run_in_executor(None, do_preprocess)
        if serve == "fast":  # wall only: its thread is done, its post landed
            _until(lambda: not ex.done.empty() and (ex.on_loop or _posted(loop, ex.place)))
        await job
        seen.append(("send", loop.time()))

    async def spanning():
        await asyncio.sleep(IPC - LEAD_S)  # set after the request's: runs after it
        for _ in range(span_hops):
            await asyncio.sleep(0)
        charging.set()
        span([])
        seen.append(("span", loop.time()))

    async def handler(i):
        await queues[i].get()
        charging.set()
        event([])
        seen.append((f"event{i}", loop.time()))
        for _ in range(handler_hops):
            await asyncio.sleep(0)
        final([])
        seen.append((f"final{i}", loop.time()))

    async def main():
        spans = [] if span_hops is None else [spanning()]
        await asyncio.gather(request(), *spans, *map(handler, range(HANDLERS)))

    frontend.start_run()
    task = loop.create_task(main())
    guard = threading.Timer(20, loop.call_soon_threadsafe, (loop.stop,))
    guard.start()
    try:
        loop.run_forever()
    finally:
        guard.cancel()
        stop = ctx.socket(zmq.PAIR)
        stop.connect(stop_at)
        stop.send(b"")
        thread.join(5)
        loop.close()
        ctx.destroy(linger=0)
        raw.destroy(linger=0)
        server.close()
    task.result()
    assert frontend.now == INF
    return seen


def _runs(monkeypatch, on_loop: bool, delays=DELAYS, **kw) -> dict:
    if on_loop:
        monkeypatch.setenv(PLACE_ON_LOOP_ENV, "1")
    else:
        monkeypatch.delenv(PLACE_ON_LOOP_ENV, raising=False)
    return {delay: _scenario(monkeypatch, *delay, **kw) for delay in delays}


def _show(label: str, runs: dict) -> None:
    for (serve, out), seen in runs.items():
        names = [name for name, _ in seen]
        print(
            f"\n  {label} {serve} serve thread, {out} output thread: send at "
            f"{dict(seen)['send'] * 1e6:.2f} us, position {names.index('send')}: "
            f"{names}"
        )


def _same_whatever_the_threads(monkeypatch, label, **kw) -> None:
    runs = _runs(monkeypatch, False, **kw)
    _show(f"off, {label}", runs)
    assert len({tuple(seen) for seen in runs.values()}) == 1


def _on_the_loop_as_a_slow_thread_off(monkeypatch, label, **kw) -> None:
    slow = _runs(monkeypatch, False, [("slow", "fast")], **kw)["slow", "fast"]
    runs = _runs(monkeypatch, True, **kw)
    _show(f"on, {label}", runs)
    assert all(seen == slow for seen in runs.values())


@pytest.mark.parametrize(
    "span_hops", [0, 1, 2, 3, 4, pytest.param(5, marks=FLIP), pytest.param(6, marks=FLIP)]
)
def test_a_request_s_send_beside_a_span_does_not_follow_thread_speed(
    monkeypatch, span_hops
):
    _same_whatever_the_threads(
        monkeypatch, f"span {span_hops} turns on:", span_hops=span_hops
    )


@pytest.mark.parametrize(
    "handler_hops", [2, pytest.param(3, marks=FLIP), 4, 5, 6, 7]
)
def test_a_request_s_send_beside_a_handler_batch_does_not_follow_thread_speed(
    monkeypatch, handler_hops
):
    _same_whatever_the_threads(
        monkeypatch,
        f"final {handler_hops} turns after event:",
        span_hops=None,
        handler_hops=handler_hops,
    )


@pytest.mark.parametrize("span_hops", range(7))
def test_placed_on_the_loop_a_request_sends_beside_a_span_as_after_a_slow_thread(
    monkeypatch, span_hops
):
    _on_the_loop_as_a_slow_thread_off(
        monkeypatch, f"span {span_hops} turns on:", span_hops=span_hops
    )


@pytest.mark.parametrize("handler_hops", range(2, 8))
def test_placed_on_the_loop_a_request_sends_beside_a_batch_as_after_a_slow_thread(
    monkeypatch, handler_hops
):
    _on_the_loop_as_a_slow_thread_off(
        monkeypatch,
        f"final {handler_hops} turns after event:",
        span_hops=None,
        handler_hops=handler_hops,
    )


@pytest.mark.parametrize("on_loop", [False, True], ids=["off", "on"])
def test_a_wall_sleep_after_each_submit_forces_the_fast_thread_s_place_off_only(
    monkeypatch, on_loop
):
    # A thread left to its own speed ("free"), the loop sleeping 50 wall ms
    # after the submit: its post lands before the request yields, as a fast
    # thread's. Off, the request sends where a fast thread's would; on, where a
    # slow thread's would off.
    kw = {"span_hops": None, "handler_hops": 3}
    fast, slow = _runs(monkeypatch, False, [("fast", "fast"), ("slow", "fast")], **kw).values()
    assert fast != slow
    monkeypatch.setenv(DEBUG_SUBMIT_WALL_ENV, "0.05")
    runs = _runs(monkeypatch, on_loop, [("free", "fast")], **kw)
    _show(f"{'on' if on_loop else 'off'}, submit sleep 0.05 s:", runs)
    assert runs["free", "fast"] == (slow if on_loop else fast)
