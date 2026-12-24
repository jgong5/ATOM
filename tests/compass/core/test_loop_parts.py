# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The event loop's engine data comes from the parts its adapter registers: a
second engine's job names and timers replace ATOM's, and the core logs to its
own logger, which hangs under ATOM's in every ATOM process."""

import os
import subprocess
import sys
from pathlib import Path

from compass.core import loop as compass_loop
from compass.core import runtime
from compass.core.clock_transport import service, stream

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
