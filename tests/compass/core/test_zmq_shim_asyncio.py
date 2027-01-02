# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.core.zmq_shim.asyncio`: pyzmq's with no runtime; under one, an
asyncio socket on a recorded address carries its channel, and its reads and
poller wait on the LP clock, as vLLM's API server reads its engines' output."""

import asyncio
import fcntl
import math
import os
import pickle
import signal
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
import zmq
import zmq.asyncio

from compass.core import clock_transport, zmq_shim
from compass.core import loop as compass_loop
from compass.core import runtime as clock
from compass.core.clock import TAR, ChannelTable, ClockAuthority, LpId, LpRegistry
from compass.core.loop import CompassEventLoop
from compass.core.step_table import StepTable
from tests.compass.clock.test_lp_runtime import FakeConn

FRONTEND, ENGINE = LpId("frontend"), LpId("engine")
REQ, OUT = "frontend->engine:request#dp0", "engine->frontend:output#dp0"


@pytest.fixture(autouse=True)
def _bound():
    """Fails a test still running after 60 s, from outside its event loop, and
    again every 10 s: on its way out of the first failure `asyncio.run` waits
    for a read that swallows its cancel, then `ctx.term` for that read's open
    socket, and only another failure ends each wait."""

    def hung(*_):
        pytest.fail("still running after its 60 s bound")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.setitimer(signal.ITIMER_REAL, 60, 10)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)


def test_without_a_runtime_the_asyncio_names_are_pyzmqs():
    names = ("Context", "Poller", "Socket")
    assert [getattr(zmq_shim.asyncio, n) for n in names] == [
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


@pytest.mark.parametrize("noblock", [False, True], ids=["await", "noblock"])
def test_a_frame_released_while_in_flight_is_handed_over_before_a_later_one(noblock):
    """Two engines send to one asyncio PULL, as on a DP output socket; the
    earlier frame, on the second channel, is released before it is sent."""
    out1, engine1 = "engine1->frontend:output#dp1", LpId("engine1")
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE, engine1):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(OUT, ENGINE, FRONTEND, 0.001, "inline")
    table.declare(out1, engine1, FRONTEND, 0.001, "inline")
    rt = clock.LPRuntime(
        FRONTEND, table, FakeConn((0.003, {OUT: [(0, 0.002)], out1: [(0, 0.001)]}))
    )
    sender = clock.LPRuntime(ENGINE, table, FakeConn())
    rt.start_run()
    sender.start_run()
    ctx, addr = zmq.Context(), f"inproc://test-zmq-asyncio-{uuid.uuid4().hex}"

    def tx(ch, stamp):  # stamped as the channel's relay hands it over
        ws = clock.WrappedSocket(sender, ctx.socket(zmq.PUSH), ch)
        ws.relay = SimpleNamespace(take_stamp=lambda: stamp)
        ws.raw.connect(addr)
        return ws

    async def frontend():
        pull = zmq.asyncio.Context(ctx).socket(zmq.PULL)
        pull.bind(addr)
        later, earlier = tx(OUT, (0.002, 0)), tx(out1, (0.001, 0))
        timer = threading.Timer(0.2, earlier.send, (b"earlier",))
        try:
            rx = clock.AsyncWrappedSocket(rt, pull, OUT, out1)
            later.send(b"later")
            rt.next_event(math.inf)  # releases both
            timer.start()
            if noblock:
                return [rx.recv(flags=zmq.NOBLOCK).result() for _ in range(2)]
            return [await rx.recv() for _ in range(2)]
        finally:
            if timer.is_alive():
                timer.join()
            for s in (pull, later.raw, earlier.raw):
                s.close(linger=0)

    try:
        assert asyncio.run(frontend()) == [b"earlier", b"later"]
    finally:
        ctx.term()


def _closing(monkeypatch, conn, case):
    """Runs `case(pull, rt)` on an asyncio loop, `pull` the shim's asyncio PULL
    connected to the recorded output address, so the socket of `OUT`."""
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(OUT, ENGINE, FRONTEND, 0.001, "inline")
    rt = clock.LPRuntime(FRONTEND, table, conn)
    rt.start_run()
    monkeypatch.setattr(clock, "_installed", rt)
    in_addr, out_addr = (f"inproc://{k}-{uuid.uuid4().hex}" for k in ("in", "out"))
    clock.name_endpoints(0, in_addr, "", out_addr)
    ctx = zmq.Context()

    async def run():
        pull = zmq_shim.asyncio.Context(ctx).socket(zmq.PULL)
        try:
            pull.connect(out_addr)
            assert isinstance(pull, clock.AsyncWrappedSocket) and pull in rt.wakes
            return await case(pull, rt)
        finally:
            pull.close(linger=0)  # `ctx.term` blocks while it is open

    try:
        return asyncio.run(run())
    finally:
        ctx.term()


def test_a_closed_asyncio_socket_leaves_no_wakeup_for_a_release(monkeypatch):
    async def case(pull, rt):
        fd = pull.wake.fd
        pull.close(linger=0)
        pull.close(linger=0)
        assert pull not in rt.wakes
        for _ in range(2):  # the loop closes the eventfd
            await asyncio.sleep(0)
        with pytest.raises(OSError):
            os.fstat(fd)
        rt.next_event(math.inf)  # releases the frame on OUT
        return rt.released[OUT]

    assert _closing(monkeypatch, FakeConn((0.003, {OUT: [(0, 0.002)]})), case) == {0}


def test_closing_under_a_pending_read_ends_it_cancelled(monkeypatch):
    async def case(pull, rt):
        errors = []
        asyncio.get_running_loop().set_exception_handler(lambda _, c: errors.append(c))
        read = pull.recv_multipart()
        for _ in range(3):  # the read waits in pyzmq's poller
            await asyncio.sleep(0)
        assert not read.done()
        pull.close(linger=0)  # as vLLM's shutdown, before it cancels the reader
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
        await asyncio.sleep(0)  # pyzmq unwatches the eventfd, then it closes
        return errors, pull in rt.wakes

    assert _closing(monkeypatch, FakeConn(), case) == ([], False)


def test_a_descriptor_opened_after_a_close_under_a_pending_read_is_watched(
    monkeypatch,
):
    async def case(pull, rt):
        loop, old = asyncio.get_running_loop(), pull.wake.fd
        spare = os.eventfd(0, os.EFD_NONBLOCK)

        async def fires():
            """The number of a new eventfd, the lowest free one from `old` up,
            once the loop has seen a write to it."""
            fd, seen = fcntl.fcntl(spare, fcntl.F_DUPFD, old), asyncio.Event()
            loop.add_reader(fd, lambda: (os.eventfd_read(fd), seen.set()))
            try:
                os.eventfd_write(fd, 1)
                await asyncio.wait_for(seen.wait(), 5)
            finally:
                loop.remove_reader(fd)
                os.close(fd)
            return fd

        try:
            read = pull.recv()
            for _ in range(3):  # the read waits in pyzmq's poller
                await asyncio.sleep(0)
            assert not read.done()
            pull.close(linger=0)
            await asyncio.sleep(0)  # pyzmq unwatches the eventfd in the one after
            at_once, later = await fires(), await fires()
            assert at_once > old == later
            assert read.cancelled()
        finally:
            os.close(spare)

    _closing(monkeypatch, FakeConn(), case)


def test_a_blocking_read_is_refused_only_while_another_is_pending(monkeypatch):
    async def case(pull, rt):
        ctx = zmq.Context.shadow(pull.context.underlying)
        engine = clock.LPRuntime(ENGINE, rt.table, FakeConn())  # outside its run
        push = clock.WrappedSocket(engine, ctx.socket(zmq.PUSH), OUT)
        try:
            push.raw.bind(pull.get(zmq.LAST_ENDPOINT))
            read = pull.recv()
            for again in (pull.recv, pull.recv_multipart):
                with pytest.raises(RuntimeError, match="another is pending"):
                    again()
            assert isinstance(pull.recv(flags=zmq.NOBLOCK).exception(), zmq.Again)
            read.cancel()
            with pytest.raises(asyncio.CancelledError):
                await read
            read = pull.recv()  # after one cancelled
            push.send(b"0")
            got = [await read]
            push.send(b"1")
            return [*got, await pull.recv()]  # after one that ended
        finally:
            push.close(linger=0)

    assert _closing(monkeypatch, FakeConn(), case) == [b"0", b"1"]


def _pushing(case):
    """Runs `case(push, rt, peer, addr)` on an asyncio loop: `push` the asyncio
    PUSH of `REQ`, bound at `addr` as SGLang's tokenizer manager binds its own,
    `peer` a PULL not yet connected to it. A send that waits for room gives up
    after 5 s, with `zmq.Again`."""
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(REQ, FRONTEND, ENGINE, 0.001, "inline")
    rt = clock.LPRuntime(FRONTEND, table, FakeConn())
    ctx, addr = zmq.Context(), f"inproc://in-{uuid.uuid4().hex}"

    async def run():
        aio = zmq.asyncio.Context(ctx).socket(zmq.PUSH)
        push = clock.AsyncWrappedSocket(rt, aio, REQ)
        peer = ctx.socket(zmq.PULL)
        push.raw.sndtimeo = peer.rcvtimeo = 5000
        push.raw.bind(addr)
        try:
            await case(push, rt, peer, addr)
        finally:
            push.close(linger=0)
            peer.close(linger=0)

    try:
        asyncio.run(run())
    finally:
        ctx.term()


def test_a_send_before_the_run_waits_for_its_peer_to_connect():
    async def case(push, rt, peer, addr):
        connects = threading.Timer(0.2, peer.connect, (addr,))
        connects.start()
        try:
            await push.send(b"early")
        finally:
            connects.join()
        assert peer.recv_multipart()[1] == b"early"

    _pushing(case)


@pytest.mark.parametrize("ended", [False, True], ids=["in_run", "after_its_end"])
def test_a_send_whose_only_peer_closed_raises_at_once(ended):
    async def case(push, rt, peer, addr):
        peer.connect(addr)
        rt.start_run()
        await push.send(b"live")
        assert peer.recv_multipart()[1] == b"live"
        peer.close(linger=0)
        while push.raw.poll(10, zmq.POLLOUT):
            pass  # zmq drops a closed peer from another thread
        if ended:
            rt.end_run()
        start = time.monotonic()
        with pytest.raises(zmq.Again):
            push.send(b"late")
        assert time.monotonic() - start < 4

    _pushing(case)


# Exact in binary: the intake's and a token's charge, and when the requests come.
INTAKE, TOKEN, STARTS = 2.0**-10, 2.0**-19, (2.0**-6, 2.0**-5)


class _Grants:
    """A clock authority that grants a charge in full and a wait up to the next of
    `frames`, ``(seq, arrival)`` each, releasing those due; `table` has its steps."""

    def __init__(self, frames):
        self.frames, self.table, self.now = frames, StepTable("frontend"), 0.0
        self.released = lambda: None

    def send(self, msg):
        self.kind, self.t = msg[:2]

    def recv(self):
        arrivals = [a for _, a in self.frames if self.kind != TAR]
        upto = min([self.t, *arrivals])
        due = [f for f in self.frames if f[1] <= upto]
        self.frames = [f for f in self.frames if f[1] > upto]
        self.table.record(FRONTEND, self.now, upto, "step")
        self.now = upto
        if due:
            self.released()
        return upto, {OUT: due} if due else {}


def _steps(monkeypatch, bytes_come: str) -> str:
    """The step table of a frontend that takes in two requests, `INTAKE` each, while
    an output arrives in each, charged `TOKEN` as it is read. After each intake a
    timer is set at each of eight loop iterations, as a request's tokenizer job is
    timed from the one that submits it. `bytes_come`: when, on the wall, both
    outputs' bytes reach the socket, or each's, its arrival time the same."""
    monkeypatch.setattr(compass_loop, "_parts", {})
    parts = dict.fromkeys(compass_loop.PARTS, lambda: None)
    compass_loop.register(**parts | {"daemon_timers": frozenset()})
    registry = LpRegistry()
    for lp in (FRONTEND, ENGINE):
        registry.register(lp)
    table = ChannelTable(registry)
    table.declare(OUT, ENGINE, FRONTEND, 0.001, "inline")
    stamps = [(0, STARTS[0] + INTAKE / 2), (1, STARTS[1] + INTAKE / 2)]
    grants, unsent = _Grants(stamps), iter(stamps)
    rt = clock.LPRuntime(FRONTEND, table, grants)
    monkeypatch.setattr(clock, "_installed", rt)
    ctx, addr = zmq.Context(), f"inproc://{uuid.uuid4().hex}"
    loop = CompassEventLoop()

    async def frontend():
        pull, push = zmq.asyncio.Context(ctx).socket(zmq.PULL), ctx.socket(zmq.PUSH)
        pull.bind(addr)
        push.connect(addr)
        rx = clock.AsyncWrappedSocket(rt, pull, OUT)

        def send():
            seq, arrival = next(unsent)
            push.send_multipart([pickle.dumps((OUT, arrival, seq)), b"token"])

        async def read():
            for _ in stamps:
                await rx.recv()
                compass_loop.charge(TOKEN)

        async def request():
            if bytes_come == "as the intake is about to start":
                send()
            await asyncio.sleep(0)
            compass_loop.charge(INTAKE)
            for job in range(1, 9):
                await asyncio.sleep(0)
                loop.call_later(job * TOKEN * 8, lambda: None)

        reader = asyncio.ensure_future(read())
        for _ in range(4):  # it waits since before the run, as a server's does
            await asyncio.sleep(0)
        rt.start_run()
        if bytes_come == "before the intake":
            send()
            send()
        elif bytes_come == "once released":
            grants.released = send
        for start in STARTS:
            loop.call_at(start, lambda: loop.create_task(request()))
        await reader
        rx.close(linger=0)
        push.close(linger=0)

    try:
        loop.run_until_complete(frontend())
        loop.run_forever()  # the finish grants +inf and stops the loop
    finally:
        loop.close()
        ctx.term()
    return grants.table.text()


def test_when_an_outputs_bytes_come_on_the_wall_moves_no_step(monkeypatch):
    early, racing, late = (
        _steps(monkeypatch, when)
        for when in (
            "before the intake",
            "as the intake is about to start",
            "once released",
        )
    )
    for start in STARTS:  # each output is charged once its arrival's intake ends
        taken = start + INTAKE
        assert f"frontend {taken!r} {taken + TOKEN!r} step" in late
    assert early == late
    assert racing == late
