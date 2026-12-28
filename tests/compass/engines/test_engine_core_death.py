# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An engine core that dies ends its run's other processes, each with an error
that names it: vLLM's API server while the engine core still owes the answer
that starts its run, and once the run is on, the event loop an API server runs
on and the standalone authority."""

import asyncio
import json
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import compass.engines
from compass.core import clock_transport, loop, recording, runfile
from compass.core import runtime as clock
from compass.core.clock import ClockAbort, LpId
from compass.core.clock_transport import stream
from compass.engines.vllm import plugin
from compass.tools import authority
from tests.compass.held_ports import held_ports

FRONTEND, ENGINE = LpId("frontend"), LpId("engine")


def test_a_server_whose_engine_core_dies_before_its_answer_leaves():
    async def serve(dies: bool):
        ends, answer = asyncio.Event(), asyncio.get_running_loop().create_future()
        reader = asyncio.create_task(ends.wait())
        client = SimpleNamespace(
            resources=SimpleNamespace(output_queue_task=reader),
            _ensure_output_queue_task=lambda: None,
        )

        async def unanswered(self, method, *args, engine):
            return await answer

        asking = asyncio.create_task(
            plugin._answered(unanswered)(client, plugin.START_RUN, engine=b"\0\0")
        )
        await asyncio.sleep(0)
        ends.set() if dies else answer.set_result("started")
        return await asyncio.wait_for(asking, 10)

    assert asyncio.run(serve(dies=False)) == "started"
    with pytest.raises(RuntimeError, match="engine core died before .*start_run"):
        asyncio.run(serve(dies=True))


def test_the_api_servers_client_raises_once_an_engine_core_dies(monkeypatch):
    async def unanswered(self, method, *args, engine):
        await asyncio.Event().wait()

    class Coordinator:
        pass

    core_client = MagicMock()
    core_client.AsyncMPClient = SimpleNamespace(_call_utility_async=unanswered)
    coordinator = MagicMock(DPCoordinator=Coordinator)
    modules = {
        "vllm": MagicMock(),
        "vllm.entrypoints.generate": MagicMock(),
        "vllm.entrypoints.generate.beam_search": MagicMock(),
        "vllm.entrypoints.launchers": MagicMock(),
        "vllm.entrypoints.launchers.api_server": MagicMock(),
        "vllm.renderers": MagicMock(),
        "vllm.v1.engine": MagicMock(coordinator=coordinator, core_client=core_client),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(loop, "_parts", {})
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    monkeypatch.setattr(clock, "_installed", None)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # put back after
    plugin._frontend({"engine": "vllm", "clock_endpoint": "tcp://127.0.0.1:1"})
    assert clock.installed().me == FRONTEND

    async def ask():
        client = MagicMock()
        client.resources.output_queue_task = asyncio.create_task(asyncio.sleep(0))
        call = core_client.AsyncMPClient._call_utility_async
        await asyncio.wait_for(call(client, "get_stats", engine=b"\0\0"), 10)

    with pytest.raises(RuntimeError, match="engine core died before .*get_stats"):
        asyncio.run(ask())


def _leaving(target, *args) -> tuple[threading.Thread, list]:
    """`target` on a thread of its own, and the error it leaves with."""
    left = []

    def run():
        try:
            target(*args)
        except BaseException as e:  # noqa: BLE001 - the test's subject
            left.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, left


@pytest.mark.parametrize("waits_in", ["select", "charge"])
def test_an_engine_core_that_dies_in_the_run_ends_the_server_and_the_authority(
    tmp_path, monkeypatch, waits_in
):
    monkeypatch.setattr(loop, "_parts", {})
    parts = dict.fromkeys(loop.PARTS, lambda: None)
    loop.register(**parts | {"daemon_timers": frozenset()})
    run = {"engine": "vllm", "bound_s": 600.0, "out_dir": str(tmp_path)}
    run |= {"admission_s": 2.0**-11, "ipc_s": 2.0**-14, "stream_s": 2.0**-12}
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(runfile.ENV, str(tmp_path / "run.json"))
    table, _ = compass.engines.topology(run)
    torn_down, runtimes = [], []
    threads = set(threading.enumerate())

    def connected(lp):
        deadline = time.monotonic() + 10
        while True:
            try:
                return clock_transport.connect(lp, endpoint)
            except OSError:
                assert time.monotonic() < deadline, "no authority in 10 seconds"
                time.sleep(0.05)

    async def serve():
        if waits_in == "charge":  # in a callback, which keeps its error to itself
            asyncio.get_running_loop().call_soon(clock.installed().advance_to, 0.5)
        try:
            await asyncio.sleep(1.0)
        finally:
            await asyncio.sleep(0.01)  # vLLM's own shutdown awaits too
            torn_down.append(True)

    def server():
        rt = clock.LPRuntime(FRONTEND, table, connected(FRONTEND))
        clock.install(rt)
        rt.start_run()
        runtimes.append(rt)
        with asyncio.Runner(loop_factory=loop.CompassEventLoop) as runner:
            runner.run(serve())

    with held_ports(1) as [port]:
        endpoint = f"tcp://127.0.0.1:{port}"
        argv = ["--compass-run", str(tmp_path / "run.json")]
        clocks = _leaving(authority.main, [*argv, "--compass-clock-endpoint", endpoint])
        try:
            engine = connected(ENGINE)
            serving = _leaving(server)
            deadline = time.monotonic() + 10
            while not (runtimes and runtimes[0].calls):
                assert time.monotonic() < deadline, f"no request: {serving[1]}"
                time.sleep(0.01)
            engine.close()
            for thread, left in (serving, clocks):
                thread.join(10)
                assert not thread.is_alive(), "still up 10 s after its engine core"
                assert "engine closed its connection" in str(left[0])
        finally:
            clock.install(None)
            if endpoint in stream._SERVED:
                stream._SERVED[endpoint].close()
        for thread in set(threading.enumerate()) - threads:
            thread.join(10)
            assert not thread.is_alive(), f"{thread.name} outlives its authority"
        socket.create_server(("127.0.0.1", port)).close()
    assert isinstance(serving[1][0], ClockAbort) and torn_down
    assert isinstance(clocks[1][0], SystemExit)  # a string: exit status 1
    assert (tmp_path / recording.STEP_TABLE_FILE).exists()
