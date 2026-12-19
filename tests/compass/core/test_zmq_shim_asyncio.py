# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.core.zmq_shim.asyncio`: pyzmq's with no runtime; under one, an
asyncio socket on a recorded address carries its channel, and its reads and
poller wait on the LP clock, as vLLM's API server reads its engines' output."""

import math
import threading
import uuid

import zmq
import zmq.asyncio

from compass.core import clock_transport, zmq_shim
from compass.core import runtime as clock
from compass.core.clock import ChannelTable, ClockAuthority, LpId, LpRegistry
from compass.core.loop import CompassEventLoop

FRONTEND, ENGINE = LpId("frontend"), LpId("engine")
REQ, OUT = "frontend->engine:request#dp0", "engine->frontend:output#dp0"


def test_without_a_runtime_the_asyncio_names_are_pyzmqs():
    assert zmq_shim.asyncio is zmq.asyncio
    names = ("Context", "Poller", "Socket")
    # The shim's own module, held from a run, also hands out pyzmq's after it.
    for space in (zmq_shim.asyncio, zmq_shim._asyncio):
        assert [getattr(space, n) for n in names] == [
            getattr(zmq.asyncio, n) for n in names
        ]


def test_an_asyncio_push_reaches_a_sync_pull_and_replies_wait_on_the_lp_clock(
    monkeypatch,
):
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(REQ, FRONTEND, ENGINE, 0.001, "inline")
    table.declare(OUT, ENGINE, FRONTEND, 0.001, "inline")
    authority = ClockAuthority(table)
    endpoint = f"inproc:test-zmq-asyncio-{uuid.uuid4().hex}"
    server = clock_transport.serve(authority, endpoint)
    rt = clock.LPRuntime(FRONTEND, table, clock_transport.connect(FRONTEND, endpoint))
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    req_addr, out_addr = (f"inproc://{k}-{uuid.uuid4().hex}" for k in ("in", "out"))
    clock.name_endpoints(0, req_addr, "", out_addr)
    ctx = zmq_shim.Context()  # vLLM's asyncio context shadows its sync one
    engine_in, engine_out = zmq.Socket(ctx, zmq.PULL), zmq.Socket(ctx, zmq.PUSH)
    engine_in.bind(req_addr)
    engine_out.bind(out_addr)
    got = []

    def engine():
        ert = clock.LPRuntime(ENGINE, table, clock_transport.connect(ENGINE, endpoint))
        ert.start_run()
        pull = clock.WrappedSocket(ert, engine_in, REQ)
        push = clock.WrappedSocket(ert, engine_out, OUT)
        got.append((pull.recv(), ert.now))
        push.send(b"first")
        ert.advance_to(0.005)
        push.send(b"second")
        ert.next_event(math.inf)
        ert.close()

    thread = threading.Thread(target=engine, daemon=True)
    thread.start()
    loop = CompassEventLoop()

    async def frontend():
        actx = zmq_shim.asyncio.Context(ctx)
        push, pull = actx.socket(zmq.PUSH), actx.socket(zmq.PULL)
        push.connect(req_addr)
        pull.connect(out_addr)
        assert isinstance(pull, zmq_shim.asyncio.Socket)
        assert isinstance(pull, clock.AsyncWrappedSocket)
        assert isinstance(pull.recv(flags=zmq.NOBLOCK).exception(), zmq.Again)
        await push.send_multipart([b"request"])
        poller = zmq_shim.asyncio.Poller()
        poller.register(pull, zmq.POLLIN)
        times = [await poller.poll(1), loop.time()]  # times out at LP 0.001
        first = await pull.recv_multipart(copy=False)
        times.append(loop.time())
        events = dict(await poller.poll())
        second = pull.recv(flags=zmq.NOBLOCK).result()
        times.append(loop.time())
        push.close(linger=0)
        pull.close(linger=0)
        return first[0].bytes, events == {pull: zmq.POLLIN}, second, times

    try:
        result = loop.run_until_complete(frontend())
        loop.run_forever()  # the finish grants +inf and stops the loop
        loop.close()
        thread.join(10)
    finally:
        server.close()
        engine_in.close(linger=0)
        engine_out.close(linger=0)
    assert got == [(b"request", 0.001)]
    assert result == (b"first", True, b"second", [[], 0.001, 0.002, 0.006])
    assert authority.final_clocks is not None and rt.now == math.inf
