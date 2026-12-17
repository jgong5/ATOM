# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An LP runtime's lifecycle observers, and the runtime as an engine-free module.

`LPRuntime.observe` registers `fn(runtime)` for ``start`` (the LP enters its
run), ``step`` (its step loop's idle point before each step it takes) and
``hand_in`` (before its last hand-in); observers run in registration order, and
one that raises fails the run. The runtime lives in `compass.core.runtime`,
which imports nothing of ATOM; `atom.utils.clock` is the same module.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from compass.core import runtime
from compass.core.clock import ChannelTable, LpId, LpRegistry
from compass.core.runtime import HAND_IN, START, STEP

ROOT = Path(__file__).resolve().parents[3]
INF = float("inf")


def _runtime(monkeypatch, grants: list) -> runtime.LPRuntime:
    """An installed engine LP's runtime whose clock calls are granted `grants`
    in turn, releasing nothing."""
    me = LpId("engine")
    registry = LpRegistry()
    registry.register(me)
    conn = SimpleNamespace(send=lambda request: None, recv=lambda: (grants.pop(0), {}))
    rt = runtime.LPRuntime(me, ChannelTable(registry), conn)
    monkeypatch.setattr(runtime, "_installed", rt)
    return rt


def test_observers_run_at_their_events_in_registration_order(monkeypatch):
    """Two observers of each event run in the order they were registered: the
    start's as the LP enters its run, the step's at each idle point of its run
    after the wait that grants the step's time, none at the ``+inf`` grant that
    finishes it, and the hand-in's when its owner announces its last hand-in."""
    rt = _runtime(monkeypatch, [1.0, INF])
    seen = []
    for event in (START, STEP, HAND_IN):
        for k in (1, 2):
            rt.observe(event, lambda r, e=event, k=k: seen.append((e, k, r.now)))
    assert runtime.idle(lambda: 1.0) is False  # before its run: nothing waits
    rt.start_run()
    assert runtime.idle(lambda: 1.0) is False
    assert runtime.idle(lambda: 2.0) is True
    rt.notify(HAND_IN)
    assert seen == [
        (START, 1, 0.0),
        (START, 2, 0.0),
        (STEP, 1, 1.0),
        (STEP, 2, 1.0),
        (HAND_IN, 1, INF),
        (HAND_IN, 2, INF),
    ]


def test_an_event_that_is_not_one_is_refused_by_name(monkeypatch):
    rt = _runtime(monkeypatch, [])
    with pytest.raises(ValueError, match="no lifecycle event 'stop'; there are start"):
        rt.observe("stop", lambda r: None)


@pytest.mark.parametrize("event", [START, STEP])
def test_an_observer_that_raises_fails_the_run_where_its_event_came(monkeypatch, event):
    """An observer's exception reaches the code that reached its event, the
    LP's entry into its run or its step loop, and no later observer runs."""
    rt = _runtime(monkeypatch, [1.0])
    later = []

    def broken(r):
        raise RuntimeError(f"{event} observer")

    rt.observe(event, broken)
    rt.observe(event, later.append)
    with pytest.raises(RuntimeError, match=f"{event} observer"):
        rt.start_run()
        runtime.idle(lambda: 1.0)
    assert later == []


def test_the_old_name_is_the_moved_module():
    import atom.utils.clock as old
    from atom.utils import clock

    assert old is clock is runtime
    with mock.patch("atom.utils.clock.DIAG_S", 1.5):
        assert runtime.DIAG_S == 1.5


def test_the_runtime_and_the_carriers_import_no_atom_module():
    """The named result: a process importing the runtime and the carriers
    holds no `atom` module."""
    script = (
        "import sys, compass.core.runtime, compass.core.carriers; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'atom'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert out.stdout.strip() == "[]"
