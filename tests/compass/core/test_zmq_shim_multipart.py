# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's engine handshake and multipart messages on channel sockets: the sync
shadow of an asyncio ROUTER reads the engine's READY, and every frame after the
header reaches the reader."""

import math
import threading
import uuid

import pytest
import zmq

from compass.core import clock_transport, zmq_shim
from compass.core import runtime as clock
from compass.core.clock import ChannelTable, ClockAuthority, LpId, LpRegistry
from compass.core.loop import CompassEventLoop

FRONTEND, ENGINE = LpId("frontend"), LpId("engine")
REQ, OUT = "frontend->engine:request#dp0", "engine->frontend:output#dp0"


def _table():
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(REQ, FRONTEND, ENGINE, 0.001, "inline")
    table.declare(OUT, ENGINE, FRONTEND, 0.001, "inline")
    return table


def test_a_shadow_reads_the_engine_s_ready_then_a_three_frame_request_reaches_the_dealer(
    monkeypatch,
):
    table = _table()
    authority = ClockAuthority(table)
    endpoint = f"inproc:test-zmq-multipart-{uuid.uuid4().hex}"
    server = clock_transport.serve(authority, endpoint)
    rt = clock.LPRuntime(FRONTEND, table, clock_transport.connect(FRONTEND, endpoint))
    monkeypatch.setattr(clock, "_installed", rt)
    req_addr, out_addr = (f"inproc://{k}-{uuid.uuid4().hex}" for k in ("in", "out"))
    clock.name_endpoints(0, req_addr, "", out_addr)
    ctx = zmq_shim.Context()
    dealer, push = zmq.Socket(ctx, zmq.DEALER), zmq.Socket(ctx, zmq.PUSH)
    got = []

    def engine():
        ert = clock.LPRuntime(ENGINE, table, clock_transport.connect(ENGINE, endpoint))
        wdealer = clock.WrappedSocket(ert, dealer, REQ)
        dealer.connect(req_addr)
        push.connect(out_addr)
        wdealer.send(b"READY")  # before its run: unstamped
        ert.start_run()
        got.append((wdealer.recv_multipart(), ert.now))
        clock.WrappedSocket(ert, push, OUT).send_multipart([b"outputs", b"aux"])
        ert.next_event(math.inf)
        ert.close()

    thread = threading.Thread(target=engine, daemon=True)
    loop = CompassEventLoop()

    async def frontend():
        actx = zmq_shim.asyncio.Context(ctx)
        router, pull = actx.socket(zmq.ROUTER), actx.socket(zmq.PULL)
        router.bind(req_addr)
        pull.bind(out_addr)
        thread.start()
        shadow = zmq_shim.Socket.shadow(router)
        assert isinstance(shadow, clock.WrappedSocket) and shadow.buf is router.buf
        assert shadow.poll(timeout=5000)
        identity, ready = shadow.recv_multipart()
        rt.start_run()
        await router.send_multipart((identity, b"ADD", b"request", b"aux"), copy=False)
        outputs = [f.bytes for f in await pull.recv_multipart(copy=False)]
        at = loop.time()
        router.close(linger=0)
        pull.close(linger=0)
        return ready, outputs, at

    try:
        result = loop.run_until_complete(frontend())
        loop.run_forever()  # the finish grants +inf and stops the loop
        loop.close()
        thread.join(10)
    finally:
        server.close()
        dealer.close(linger=0)
        push.close(linger=0)
    assert result == (b"READY", [b"outputs", b"aux"], 0.002)
    assert got == [([b"ADD", b"request", b"aux"], 0.001)]
    assert authority.final_clocks is not None and rt.now == math.inf


def test_a_one_frame_read_takes_one_frame_and_refuses_more():
    ctx = zmq.Context()
    pull, push = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
    addr = f"inproc://one-{uuid.uuid4().hex}"
    pull.bind(addr)
    push.connect(addr)
    rt = clock.LPRuntime(ENGINE, _table(), None)
    rx, tx = clock.WrappedSocket(rt, pull, REQ), clock.WrappedSocket(rt, push, REQ)
    tx.send(b"one")
    tx.send_multipart([b"a", b"b"])
    assert rx.recv() == b"one"
    with pytest.raises(RuntimeError, match="2-frame message"):
        rx.recv()
    for s in (pull, push):
        s.close(linger=0)
    ctx.term()
