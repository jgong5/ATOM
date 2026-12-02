# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated run does not hold a step for its tier loads (ATOM #3772's
`ATOM_OFFLOAD_LOAD_WAIT_HOLD`), and still starts them ahead of `schedule()`.

A load of a simulated Store lands at a time on the run's clock, which a wait
on the real clock cannot advance: held, the step would only spend up to one
forward's wall time and end at its bound with the load still pending. A real
run holds as before.

ATOM's own engine step and hook run over the engine, scheduler and worker
doubles of `tests/test_offload_load_event_wait.py`, the load never landing.
"""

import time
from types import SimpleNamespace

import pytest

from atom.utils import clock
from tests.test_offload_load_event_wait import (  # noqa: F401
    _engine,
    _fire,
    _no_doorbell,
    _stats,
    _step,
    engine_core,
)

TICK_S = 0.3  # the last forward's wall time: the hold's bound


@pytest.mark.parametrize("simulated", [False, True])
def test_a_simulated_step_starts_its_loads_and_does_not_hold_for_them(
    engine_core, monkeypatch, seq_factory, simulated  # noqa: F811
):
    if simulated:
        monkeypatch.setattr(
            clock, "_installed", SimpleNamespace(read_clock=time.monotonic)
        )
    sched, _, _ = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, tick_s=TICK_S, delay=None)

    t0 = time.monotonic()
    _step(engine_core, engine)
    elapsed = time.monotonic() - t0

    stats = _stats(engine)
    # Started and shipped ahead of schedule() either way.
    assert (stats.steps, stats.loads) == (1, 1)
    assert mgr.calls[0] == "process_kvconnector_output"
    if simulated:
        assert elapsed < TICK_S / 2 and stats.waits == 0
    else:
        assert elapsed >= TICK_S * 0.9 and stats.waits == 1 and stats.timed_out == 1
