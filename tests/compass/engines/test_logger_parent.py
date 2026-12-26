# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whose handler the `compass` logger's lines reach, each case in a process of its own."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LOADED = """
import logging, sys
import compass.engines.{engine}
from compass.pricing import StepLinearLaw

parent = logging.getLogger("compass").parent
hull = dict(equal=dict(), facets=[[0.0, 0.0, -1.0]])
rows = dict(step=0.5, rows=0.1, context=0.0)
vector = dict(coefficients=rows, hull=hull, long_context=False)
StepLinearLaw(dict(provenance="by hand", decode=dict(eager=vector)))
assert "compass.engines.atom" in sys.modules  # what the law reads its routes from
assert logging.getLogger("compass").parent is parent
print(parent.name)
"""
ATOM = """
import logging
import compass.engines.atom.run

print(logging.getLogger("compass").parent.name)
"""
#: The model's TP1 worker, started as an engine core starts it.
WORKER = """
import sys
from compass.engines.atom.drive.on_arch import declare

declare("gfx950")
from atom.config import Config
from atom.model_engine.async_proc import AsyncIOProcManager
from compass.engines.atom.runner import COMPASS_RUNNER_QUALNAME as runner

workers = AsyncIOProcManager(lambda: None, 1, runner, Config(sys.argv[1]))
try:
    workers.call_func("freeze_gc_heap", wait_out=True)  # answered once built
    workers.call_func("exit")
finally:
    workers.exit()
"""
#: A `compass` line as ATOM's console prints it, and with no handler.
OURS = ("[compass", "no handler: compass")
#: Python's fallback also names a line's logger, from the level ATOM prints at.
UNHANDLED = """
import logging

logging.root.setLevel("INFO")
logging.lastResort.setLevel("INFO")
logging.lastResort.setFormatter(logging.Formatter("no handler: %(name)s"))
"""


def _printed(script: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_step_law_leaves_the_compass_loggers_parent(engine):
    assert _printed(LOADED.format(engine=engine)) == engine


def test_a_process_of_an_atom_run_logs_under_atom():
    assert _printed(ATOM) == "atom"


def test_a_worker_with_no_main_module_logs_its_first_line_under_atom(
    monkeypatch, tmp_path
):
    config = Path(__file__).parents[1] / "qwen3_0_6b_config.json"
    (tmp_path / "config.json").symlink_to(config)
    (tmp_path / "sitecustomize.py").write_text(UNHANDLED)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    # Past the bound the worker takes the signal too: it is in the same group.
    argv = ["timeout", "-k", "10", "300", sys.executable, "-c", WORKER, tmp_path]
    out = subprocess.run(argv, capture_output=True, text=True, check=False)
    lines = out.stderr.splitlines()
    first = next((x for x in lines if x.startswith(OURS)), out.stderr)
    assert first.startswith("[compass"), first
