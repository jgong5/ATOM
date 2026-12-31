# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The event loop's engine data comes from the parts its adapter registers: a
second engine's job names and timers replace ATOM's, and the core logs to its
own logger, which hangs under ATOM's in every ATOM process."""

import asyncio
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from compass.core import loop as compass_loop
from compass.core import runtime
from compass.core.clock import LpId
from compass.core.clock_transport import service, stream
from compass.engines.atom.topology import single_engine_table

ROOT = Path(__file__).resolve().parents[3]


def generate():
    """A second engine's executor job."""


def do_preprocess():
    """Named as ATOM's tokenization job."""


def _periodic():
    """Named as ATOM's periodic job."""


def _register_other(monkeypatch):
    monkeypatch.setattr(compass_loop, "_parts", {})
    parts = dict.fromkeys(compass_loop.PARTS, print)
    parts.update(
        service_jobs=frozenset({"generate"}),
        module_service_jobs=frozenset(),
        uv_step_jobs={},
        daemon_timers=frozenset(),
        admit_params_dir=Path("."),
        early_handoff_header=None,
    )
    compass_loop.register(**parts)


def test_a_second_adapter_s_job_is_served_and_atom_s_refused(monkeypatch):
    assert compass_loop.classify(do_preprocess) == "service"
    assert compass_loop.classify(generate) == "refuse"
    _register_other(monkeypatch)
    assert compass_loop.classify(generate) == "service"
    assert compass_loop.classify(do_preprocess) == "refuse"


def test_a_second_adapter_s_timers_keep_the_run_alive_where_atom_s_do_not(
    monkeypatch,
):
    assert compass_loop._is_daemon(_periodic)
    _register_other(monkeypatch)
    assert not compass_loop._is_daemon(_periodic)


@pytest.fixture
def asking(monkeypatch):
    """A frontend's loop, and its select: the times it asks for, the earliest that
    keeps the run alive and the earliest daemon one."""
    sent = []
    conn = SimpleNamespace(send=sent.append, recv=lambda: (math.inf, {}))
    table = single_engine_table(admission_s=1e-3, ipc_s=1e-3, stream_s=1e-3)
    rt = runtime.LPRuntime(LpId("frontend"), table, conn)
    monkeypatch.setattr(runtime, "_installed", rt)
    loop = compass_loop.CompassEventLoop()

    def select():
        rt.start_run()
        loop._selector.select(None)
        [(_, t, _, t_daemon)] = sent
        return t, t_daemon

    yield loop, select
    rt.now = math.inf
    loop.close()


def test_a_select_compares_no_timer_of_a_burst_with_another(monkeypatch, asking):
    """The timers of a burst have one time, and so one hash."""
    loop, select = asking
    for _ in range(64):
        loop.call_at(5.0, _periodic)
        loop.call_at(5.0, print)
    compared, equal = [], asyncio.TimerHandle.__eq__

    def counted(one, other):
        compared.append(one)
        return equal(one, other)

    monkeypatch.setattr(asyncio.TimerHandle, "__eq__", counted)
    assert select() == (5.0, 5.0)
    assert len(compared) == 0


def test_a_timer_with_a_gone_daemon_timer_s_id_keeps_the_run_alive(asking):
    loop, select = asking
    gone = {id(loop.call_at(4.0, _periodic)) for _ in range(64)}
    loop._scheduled.clear()
    assert gone & {id(loop.call_at(5.0, print)) for _ in range(64)}
    assert select() == (5.0, math.inf)


def test_the_core_logs_to_its_own_logger():
    loggers = {m.logger.name for m in (compass_loop, runtime, service, stream)}
    assert loggers == {"compass"}


def test_an_engine_process_logs_the_core_through_atom_s_logger():
    """An engine process imports ATOM's run module, as `engine_core` does, and
    never registers the loop's parts: the core's lines still take ATOM's level
    and handler."""
    script = (
        "import logging\n"
        "from compass.engines.atom import run\n"
        "print(logging.getLogger('compass').parent.name)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "atom"
