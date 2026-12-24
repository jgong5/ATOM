# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded real run's offload load-wait holds (ROCm/ATOM #3772,
`compass.engines.atom.parity.holds`), and the `E` host label they leave.

A hold runs in the next forward's `E`, and a simulated run prices it on its
own clock (`compass.engines.atom.kv.load_wait`), so the record stamps each hold and
the labels take it out of `E`: ATOM's own step holds over the doubles of
`tests/test_offload_load_event_wait.py`, on their simulated clock; a recorded
engine (`test_recording_stamps_held.py`'s) writes its holds when it stops; and
records planted as `test_backend_step_labels.py` plants them carry holds in
their gaps.
"""

import json
import signal
from types import SimpleNamespace

import pytest
from test_backend_step_labels import _pair, pulled
from test_backend_step_linear_fit import _steps, _timed_record
from test_pd_dummy_pricing import _line
from test_recording_stamps_held import STEPS, _recorded_engine

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload import load_wait
from atom.model_engine.engine_core import EngineCore
from atom.model_engine.sequence import SequenceStatus, get_exit_sequence
from compass.engines.atom import run as compass_run
from compass.engines.atom.parity import holds
from compass.pricing.step.step_labels import (
    DP_PEER_CUT_ENV,
    _dummy_hosts,
    dp_peer_cuts,
    join_holds,
    label,
    label_run,
)
from tests.test_offload_load_event_wait import (  # noqa: F401
    _engine,
    _fire,
    _no_doorbell,
    _step,
    engine_core,
    sim,
)


@pytest.fixture
def unstamped(monkeypatch):
    """ATOM's class and the module's state put back as they were after the
    test, whoever installed the stamp."""
    monkeypatch.setattr(
        load_wait.OffloadLoadWait,
        "_wait_for_loads",
        load_wait.OffloadLoadWait._wait_for_loads,
    )
    monkeypatch.setattr(holds, "_held", None)


@pytest.fixture
def stamping(unstamped, tmp_path):
    """`holds` installed into ``dp0.holds.jsonl``."""
    path = tmp_path / f"dp0{holds.SUFFIX}"
    holds.install(path)
    return path


def test_atom_s_held_step_is_stamped_and_written_when_asked(
    engine_core, sim, monkeypatch, seq_factory, stamping  # noqa: F811
):
    """ATOM's hook on the engine's clock: the step holds 50 ms for its load,
    and the hold's line spans exactly that; the file appears only when
    written, and whole each time."""
    monkeypatch.setattr(
        holds, "time", SimpleNamespace(monotonic_ns=lambda: round(sim.now * 1e9))
    )
    sched, _, (seq,) = _fire(monkeypatch, seq_factory)
    engine, mgr = _engine(engine_core, sched, sim, tick_s=2.0, delay=0.05)
    t0 = round(sim.now * 1e9)
    _step(engine_core, engine)

    assert mgr.forwards == [[seq.id]]
    assert not stamping.exists()
    holds.write()
    [line] = [json.loads(x) for x in stamping.read_text().splitlines()]
    start, end = line["t_hold_ns"]
    assert start == t0 and end - start == pytest.approx(50_000_000, abs=1)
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


def test_a_recorded_engine_writes_its_holds_beside_its_record_when_it_stops(
    tmp_path, monkeypatch, unstamped
):
    """`run.engine` installs the stamp on a recorded real engine, into
    ``dp<rank>.holds.jsonl`` beside its record; its loop's exit writes it, and
    so does its SIGTERM, before ATOM's handler runs."""
    path = tmp_path / f"dp0{holds.SUFFIX}"
    engine = _recorded_engine(tmp_path, monkeypatch)
    progress_doorbell.install(lambda: None)  # as ATOM's load wait installs it
    enqueue = engine.runner_mgr.enqueue

    def step(msg):
        enqueue(msg)
        if engine.runner_mgr.steps == STEPS:
            engine.input_queue.put([get_exit_sequence()])

    engine.runner_mgr.rpc_broadcast_mq.enqueue = step
    engine.input_queue.put(
        [SimpleNamespace(id=0, status=SequenceStatus.WAITING, left=STEPS)]
    )
    with compass_run.engine_loop(engine):
        EngineCore.busy_loop(engine)
    assert path.read_text() == ""

    path.unlink()
    handled = []
    compass_run._stop_recording(
        engine, lambda *a: handled.append(path.exists()), signal.SIGTERM, None
    )
    assert handled == [True]


def _holds(record, spans):
    record.with_suffix(holds.SUFFIX).write_text(
        "".join(
            json.dumps({"t_hold_ns": list(s), "loads": 1, "pending": 0}) + "\n"
            for s in spans
        )
    )


def _hosts(samples):
    return [s.host for s in samples]


def _but_e(hosts):
    return [{k: v for k, v in h.items() if k != "E"} for h in hosts]


def test_a_hold_in_a_forward_s_gap_leaves_its_e(tmp_path):
    """Holds between a line's predecessor's exit and its entry leave that
    line's `E`, summed; every other label and every other line keep theirs. An
    empty holds file labels as none."""
    record = _timed_record(tmp_path / "dp0.jsonl", _steps(19), {30})[0]
    lines = [json.loads(x) for x in record.read_text().splitlines()]
    pulls = pulled(record)
    before = label(record)[0]
    _holds(record, [])
    assert _hosts(label(record)[0]) == _hosts(before)

    n = next(i for i in range(2, len(lines)) if "E" in before[i].host)
    e0, e1 = pulls[n - 1], lines[n]["t_enter_ns"]
    a = (e0 + (e1 - e0) // 4, e0 + (e1 - e0) // 3)
    b = (e0 + (e1 - e0) // 2, e0 + 2 * (e1 - e0) // 3)
    _holds(record, [a, b, (lines[0]["t_exit_ns"] - 9, lines[0]["t_exit_ns"] - 1)])

    after = label(record)[0]
    held = (a[1] - a[0]) + (b[1] - b[0])
    assert after[n].host["E"] == pytest.approx(before[n].host["E"] - held * 1e-9)
    assert after[n].host["E"] > 0
    assert _but_e(_hosts(after)) == _but_e(_hosts(before))
    assert [h for i, h in enumerate(_hosts(after)) if i != n] == [
        h for i, h in enumerate(_hosts(before)) if i != n
    ]


def test_a_dp_rank_s_hold_leaves_only_its_own_e_and_its_peer_s_wait_in_the_cut(
    tmp_path, monkeypatch
):
    """Two DP ranks labelled together, each `W_pre` less its wait for a peer:
    rank 1 held before forward n and so reached the forward's DP collective
    `late` ns after rank 0, which waited there for it. Rank 1's `E` loses the
    hold; rank 0's wait stays its peer cut, and nothing else of either rank
    moves."""
    monkeypatch.setenv(DP_PEER_CUT_ENV, "1")
    records, pulls = _pair(tmp_path / "steps", parts=((3,), (2,)))
    lines = [json.loads(x) for x in records[1].read_text().splitlines()]
    plain = label_run(records)
    n = next(i for i in range(2, len(lines)) if "E" in plain[1][0][i].host)
    s = lines[n]
    late = (s["t_launch_ns"][0] - s["t_gate_ns"][1]) // 2
    s["t_enter_ns"] += late
    s["t_gate_ns"] = [t + late for t in s["t_gate_ns"]]
    records[1].write_text("".join(json.dumps(x) + "\n" for x in lines))
    zero = [json.loads(x) for x in records[0].read_text().splitlines()]
    assert late > 0 and dp_peer_cuts([zero, lines]) == [{n: late}, {}]
    before = label_run(records)
    start = max(p[n - 1] for p in pulls)
    hold = (start + 10, start + 10 + late)
    assert hold[1] < s["t_enter_ns"]
    _holds(records[1], [hold])

    after = label_run(records)
    assert _hosts(after[0][0]) == _hosts(before[0][0])
    assert after[1][0][n].host["E"] == pytest.approx(
        before[1][0][n].host["E"] - late * 1e-9
    )
    assert _but_e(_hosts(after[1][0])) == _but_e(_hosts(before[1][0]))
    assert [h for i, h in enumerate(_hosts(after[1][0])) if i != n] == [
        h for i, h in enumerate(_hosts(before[1][0])) if i != n
    ]


def test_a_dummy_s_engine_loop_leaves_out_its_rank_s_holds(tmp_path):
    """A DP dummy's `E` (`_dummy_hosts`, under the dummy-loop switch) leaves
    out the holds its rank's record stamps in the gap before it; its `E_out`
    and its forward's segments keep theirs."""
    lines = [_line(0, False, 0, pull=400), _line(1, True, 1000, pull=1350)]
    starts, busy = [450, 1400], [False, True]
    [(step, _, plain, _)] = _dummy_hosts(lines, {1: 8}, frozenset(), None, starts, busy)
    record = tmp_path / "dp1.jsonl"
    _holds(record, [(500, 700)])
    join_holds(lines, record.with_suffix(holds.SUFFIX))
    [(_, _, host, _)] = _dummy_hosts(lines, {1: 8}, frozenset(), None, starts, busy)

    assert step == 1 and plain["E"] == pytest.approx((1000 - 450) * 1e-9)
    assert host["E"] == pytest.approx((1000 - 450 - 200) * 1e-9)
    assert _but_e([host]) == _but_e([plain])
