# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's engine output send on a channel socket: a frame sent with `SNDMORE`
and tracked, then the rest by `send_multipart`, reaches the reader as one
message, and the caller may reuse the first frame's buffer once its tracker is
done."""

import math
import threading
import uuid
from types import SimpleNamespace

import pytest
import zmq

from compass.core import clock_transport, zmq_shim
from compass.core import runtime as clock
from compass.core.clock import ChannelTable, ClockAuthority, LpId, LpRegistry
from compass.core.loop import CompassEventLoop

FRONTEND, ENGINE = LpId("frontend"), LpId("engine")
REQ, OUT = "frontend->engine:request#dp0", "engine->frontend:output#dp0"
OUTPUTS = b"o" * (1 << 17)  # past pyzmq's copy threshold, so sent zero-copy


def _table():
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(REQ, FRONTEND, ENGINE, 0.001, "inline")
    table.declare(OUT, ENGINE, FRONTEND, 0.001, "inline")
    return table


def _send_msg_tracking_payload(socket, buffers):
    """vLLM's `EngineCoreProc._send_msg_tracking_payload`."""
    more_flag = zmq.SNDMORE if len(buffers) > 1 else 0
    tracker = socket.send(buffers[0], more_flag, copy=False, track=True)
    if more_flag:
        socket.send_multipart(buffers[1:], copy=False)
    return tracker


def test_the_engine_s_tracked_three_frame_output_reaches_the_frontend_s_pull_as_one_message(
    monkeypatch,
):
    table = _table()
    authority = ClockAuthority(table)
    endpoint = f"inproc:test-zmq-sndmore-{uuid.uuid4().hex}"
    server = clock_transport.serve(authority, endpoint)
    rt = clock.LPRuntime(FRONTEND, table, clock_transport.connect(FRONTEND, endpoint))
    monkeypatch.setattr(clock, "_installed", rt)
    req_addr, out_addr = (f"inproc://{k}-{uuid.uuid4().hex}" for k in ("in", "out"))
    clock.name_endpoints(0, req_addr, "", out_addr)
    ctx = zmq_shim.Context()
    push = zmq.Socket(ctx, zmq.PUSH)
    sent = []

    def engine():
        ert = clock.LPRuntime(ENGINE, table, clock_transport.connect(ENGINE, endpoint))
        wpush = clock.WrappedSocket(ert, push, OUT)
        push.connect(out_addr)
        ert.start_run()
        try:
            b0 = bytearray(OUTPUTS)
            tracker = _send_msg_tracking_payload(wpush, [b0, b"aux1", b"aux2"])
            sent.append(tracker.done)
            b0[:] = bytes(len(b0))  # vLLM's next encode_into, once the tracker is done
            sent.append(type(_send_msg_tracking_payload(wpush, [b"one"])))
        finally:
            ert.next_event(math.inf)
            ert.close()

    thread = threading.Thread(target=engine, daemon=True)
    loop = CompassEventLoop()

    async def frontend():
        actx = zmq_shim.asyncio.Context(ctx)
        pull = actx.socket(zmq.PULL)
        pull.bind(out_addr)
        thread.start()
        rt.start_run()
        got = []
        for _ in range(2):
            got.append([f.bytes for f in await pull.recv_multipart(copy=False)])
        at = loop.time()
        pull.close(linger=0)
        return got, at

    try:
        result = loop.run_until_complete(frontend())
        loop.run_forever()  # the finish grants +inf and stops the loop
        loop.close()
        thread.join(10)
    finally:
        server.close()
        push.close(linger=0)
    assert result == ([[OUTPUTS, b"aux1", b"aux2"], [b"one"]], 0.001)
    assert sent == [True, zmq.MessageTracker]
    assert authority.final_clocks is not None and rt.now == math.inf


@pytest.mark.parametrize("begun_on", ["socket", "shadow"])
def test_a_message_begun_with_sndmore_ends_on_the_asyncio_push_and_arrives_whole(
    monkeypatch, begun_on
):
    """Two messages, each begun on the shim's asyncio PUSH or on its shadow."""
    table = _table()
    authority = ClockAuthority(table)
    endpoint = f"inproc:test-zmq-sndmore-{uuid.uuid4().hex}"
    server = clock_transport.serve(authority, endpoint)
    rt = clock.LPRuntime(FRONTEND, table, clock_transport.connect(FRONTEND, endpoint))
    monkeypatch.setattr(clock, "_installed", rt)
    req_addr, out_addr = (f"inproc://{k}-{uuid.uuid4().hex}" for k in ("in", "out"))
    clock.name_endpoints(0, req_addr, "", out_addr)
    ctx = zmq_shim.Context()
    engine_in = zmq.Socket(ctx, zmq.PULL)
    engine_in.bind(req_addr)
    got = []

    def engine():
        ert = clock.LPRuntime(ENGINE, table, clock_transport.connect(ENGINE, endpoint))
        ert.start_run()
        pull = clock.WrappedSocket(ert, engine_in, REQ)
        got.extend((pull.recv_multipart(), ert.now) for _ in range(2))
        ert.next_event(math.inf)
        ert.close()

    thread = threading.Thread(target=engine, daemon=True)
    loop = CompassEventLoop()

    async def frontend():
        push = zmq_shim.asyncio.Context(ctx).socket(zmq.PUSH)
        push.connect(req_addr)
        shadow = zmq_shim.Socket.shadow(push)
        rt.start_run()
        trackers = []
        for a, b in ((b"a", b"b"), (b"c", b"d")):
            if begun_on == "shadow":
                shadow.send(a, zmq.SNDMORE)
            else:
                held = push.send(a, zmq.SNDMORE, copy=False, track=True)
                assert held.done()
                trackers.append(await held)
            trackers.append(await push.send(b, copy=False, track=True))
        push.close(linger=0)
        return trackers

    thread.start()
    try:
        trackers = loop.run_until_complete(frontend())
        loop.run_forever()  # the finish grants +inf and stops the loop
        loop.close()
        thread.join(10)
    finally:
        server.close()
        engine_in.close(linger=0)
    assert got == [([b"a", b"b"], 0.001), ([b"c", b"d"], 0.001)]
    assert {type(t) for t in trackers} == {zmq.MessageTracker}
    assert authority.final_clocks is not None and rt.now == math.inf


def test_a_send_without_flags_hands_the_raw_socket_none():
    seen = []
    raw = SimpleNamespace(
        type=zmq.PUSH, send_multipart=lambda frames, **kw: seen.append(kw)
    )
    push = clock.WrappedSocket(clock.LPRuntime(ENGINE, _table(), None), raw, OUT)
    push.send(b"plain")
    push.send(b"flagged", zmq.NOBLOCK)
    assert seen == [{}, {"flags": zmq.NOBLOCK}]
