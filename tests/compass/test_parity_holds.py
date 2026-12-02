# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded real run's offload load-wait holds (ROCm/ATOM #3772,
`atom.compass.parity.holds`), and the `E` host label they leave.

A hold runs in the next forward's `E`, and a simulated run prices it on its
own clock (`atom.compass.kv.load_wait`), so the record stamps each hold and
the labels take it out of `E`: ATOM's own step holds on the real clock over
the doubles of `tests/test_offload_load_event_wait.py`, and records planted
as `test_backend_step_labels.py` plants them carry holds in their gaps.
"""

import json
import time

import pytest
from test_backend_step_labels import pulled
from test_backend_step_linear_fit import _steps, _timed_record

from atom.compass.backends.step_labels import label, label_run
from atom.compass.parity import holds
from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload import load_wait
from tests.test_offload_load_event_wait import (  # noqa: F401
    _engine,
    _fire,
    _no_doorbell,
    _step,
    engine_core,
)


@pytest.fixture
def stamping(monkeypatch, tmp_path):
    """`holds` installed into ``dp0.holds.jsonl``, and ATOM's class and the
    module's state as they were after the test."""
    monkeypatch.setattr(
        load_wait.OffloadLoadWait,
        "_wait_for_loads",
        load_wait.OffloadLoadWait._wait_for_loads,
    )
    monkeypatch.setattr(holds, "_held", None)
    path = tmp_path / f"dp0{holds.SUFFIX}"
    holds.install(path)
    return path


def test_atom_s_held_step_is_stamped_and_written_at_the_engine_s_exit(
    engine_core, monkeypatch, seq_factory, stamping  # noqa: F811
):
    """ATOM's hook on the real clock: the step holds 50 ms for its load, and
    the hold's line spans it; the file appears only when written."""
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, tick_s=2.0, delay=0.05)
    try:
        t0 = time.monotonic_ns()
        _step(engine_core, engine)
        t1 = time.monotonic_ns()
    finally:
        mgr.stop()
    assert mgr.forwards == [[seq.id]]
    assert not stamping.exists()
    holds.write()
    [line] = [json.loads(x) for x in stamping.read_text().splitlines()]
    start, end = line["t_hold_ns"]
    assert t0 <= start < end <= t1
    assert 0.05e9 <= end - start < 1e9
    assert (line["loads"], line["pending"]) == (1, 0)
    holds.write()  # again, whole: the same lines
    assert len(stamping.read_text().splitlines()) == 1


def test_an_engine_without_atom_s_load_wait_writes_no_file(stamping):
    progress_doorbell.install(None)
    holds.write()
    assert not stamping.exists()
    progress_doorbell.install(lambda: None)
    holds.write()  # the hook is installed and held nothing: an empty file
    assert stamping.read_text() == ""


def _holds(record, spans):
    record.with_suffix(holds.SUFFIX).write_text(
        "".join(
            json.dumps({"t_hold_ns": list(s), "loads": 1, "pending": 0}) + "\n"
            for s in spans
        )
    )


def test_a_hold_in_a_forward_s_gap_leaves_its_e(tmp_path):
    """Holds between a line's predecessor's exit and its entry leave that
    line's `E`, summed; every other label and every other line keep theirs."""
    record = _timed_record(tmp_path / "dp0.jsonl", _steps(19), {30})[0]
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    pulls = pulled(record)
    before = label(record)[0]
    n = next(i for i in range(2, len(lines)) if "E" in before[i].host)
    e0, e1 = pulls[n - 1], lines[n]["t_enter_ns"]
    a = (e0 + (e1 - e0) // 4, e0 + (e1 - e0) // 3)
    b = (e0 + (e1 - e0) // 2, e0 + 2 * (e1 - e0) // 3)
    _holds(record, [a, b, (lines[0]["t_exit_ns"] - 9, lines[0]["t_exit_ns"] - 1)])

    after = label(record)[0]
    held = (a[1] - a[0]) + (b[1] - b[0])
    assert after[n].host["E"] == pytest.approx(before[n].host["E"] - held * 1e-9)
    assert after[n].host["E"] > 0
    for i, (x, y) in enumerate(zip(before, after)):
        if i != n:
            assert x.host == y.host
        assert {k: v for k, v in x.host.items() if k != "E"} == {
            k: v for k, v in y.host.items() if k != "E"
        }


def test_a_dp_rank_s_hold_leaves_only_its_own_e(tmp_path):
    """Two DP ranks labelled together: rank 1 held before forward n; its `E`
    loses the hold, rank 0's keeps its own."""
    from test_backend_step_labels import _pair

    records, pulls = _pair(tmp_path / "steps", parts=((3,), (2,)))
    before = label_run(records)
    lines = [json.loads(x) for x in records[1].read_text().splitlines()]
    n = next(i for i in range(2, len(lines)) if "E" in before[1][0][i].host)
    start = max(p[n - 1] for p in pulls)
    hold = (start + 10, start + 10 + (lines[n]["t_enter_ns"] - start) // 2)
    _holds(records[1], [hold])

    after = label_run(records)
    assert after[0][0][n].host == before[0][0][n].host
    assert after[1][0][n].host["E"] == pytest.approx(
        before[1][0][n].host["E"] - (hold[1] - hold[0]) * 1e-9
    )
