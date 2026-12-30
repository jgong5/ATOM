# SPDX-License-Identifier: MIT
"""`run._no_gil_yields`: in a simulated run the engine loop's `yield_gil` (``time.sleep(0)``) is a no-op, in
engine_core and in pp_engine_core's head loop, which imports it by name (jgong5/ATOM#6597 item 5)."""

import time

import pytest

from atom.compass import run as compass_run
from atom.model_engine import engine_core, pp_engine_core


def test_a_run_s_engine_loops_do_not_yield_the_gil(monkeypatch):
    real = engine_core.yield_gil
    for module in (engine_core, pp_engine_core):
        monkeypatch.setattr(module, "yield_gil", real)
    compass_run._no_gil_yields()
    assert engine_core.yield_gil is pp_engine_core.yield_gil is not real

    def sleep(seconds):
        raise AssertionError(f"slept {seconds}")

    monkeypatch.setattr(time, "sleep", sleep)
    assert engine_core.yield_gil() is None
    with pytest.raises(AssertionError, match="slept 0"):
        real()
