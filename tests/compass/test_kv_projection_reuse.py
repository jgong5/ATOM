# SPDX-License-Identifier: MIT
"""The KV projections' reuse on the KV_CALL_NIC_PS fluid: `settle_ps` keeps its
count of writes with bytes left instead of recounting every write at each end,
and a fluid's clone shares its Store windows and takes its original's current
`next_end` answer. ``COMPASS_KV_PROJ_CHECK`` computes each the long way too and
raises on any difference."""

import dataclasses

import pytest
import test_kv_note_projection as notes
import test_kv_stop_projection as stops
from test_m31_kv_serve import ENVS, LAW, ONE, PS, SERVE, job

from compass.engines.atom.kv import transfer
from compass.engines.atom.kv.transfer import PROJ_CHECK, NicPS, Wire, settle_ps


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def on_the_wire():
    """Two transfers' writes decided to 1.0: eight calls on the wire, a Store get
    window among them."""
    jobs = [job(SERVE, 0.0, 16, [1, 2, 3, 4]), job(SERVE, 0.3, 16, [5, 6, 7, 8])]
    nic = NicPS(PS)
    nic.gets.add(0.8, 1.6)
    settle_ps(jobs, 1.0, False, LAW, True, nic, Wire(), 16)
    assert len(nic.flows) == 8
    return nic, {id(j): j for j in jobs}


def test_a_clone_shares_the_windows_and_takes_the_current_answer_unwalked(
    monkeypatch,
):
    monkeypatch.setattr(transfer, "_PROJ_CHECK", False)  # the check walks it again
    nic, remap = on_the_wire()
    answer, walks, wstate = nic.next_end(), [], NicPS._wstate
    monkeypatch.setattr(NicPS, "_wstate", lambda s, t: walks.append(t) or wstate(s, t))
    c = nic.clone(remap)
    assert c.next_end() == answer and walks == []
    assert c.gets is nic.gets and c.puts is nic.puts
    nic.gets.add(1.2, 2.0)  # a window joins: the original's answer is not current
    c = nic.clone(remap)
    assert c.next_end() == nic.next_end() != answer and walks


class Iterated(list):
    """A write list that counts each pass over it."""

    def __init__(self, items, passes):
        super().__init__(items)
        self.passes = passes

    def __iter__(self):
        self.passes.append(1)
        return super().__iter__()


def test_settle_ps_counts_the_writes_with_bytes_left_once_not_at_each_end(
    monkeypatch,
):
    monkeypatch.setattr(transfer, "_PROJ_CHECK", False)  # the check recounts them
    jobs, passes = [job(SERVE, 0.0, 48, [1, 2, 3, 4]) for _ in range(3)], []
    for j in jobs:
        j.writes = Iterated(j.writes, passes)
    settle_ps(jobs, 100.0, False, LAW, True, NicPS(PS), Wire(), 16)
    assert all(g > 0 for j in jobs for g in j.gapped)  # each write's tasks read at ends
    # each job's writes once for the count and once for the asks: none at an end
    assert len(passes) == 2 * len(jobs)


def test_under_the_check_each_shortcut_is_the_long_way_s_on_a_stage_s_run(clean):
    clean.setattr(transfer, "_PROJ_CHECK", True)
    clean.setattr(transfer, "_PROJ_COUNTS", {})
    for setup in stops.SETUPS.values():
        stops.drive(clean, 0, **setup)  # stops: `first_done` on a clone
        notes.drive(clean, 0, **setup)  # notes: `project_ps` on a clone
    names = {"settle_ps.tasks", "NicPS.next_end.inherited", "NicPS.clone.windows"}
    assert names <= set(transfer._PROJ_COUNTS)


def test_the_check_raises_on_a_wrong_answer_changed_windows_or_kept_count(clean):
    clean.setattr(transfer, "_PROJ_CHECK", True)
    nic, remap = on_the_wire()
    answer = nic.next_end()
    c = nic.clone(remap)
    c._ne_val = (answer[0] + 1.0, answer[1])  # as if it took a stale answer
    with pytest.raises(RuntimeError, match=f"{PROJ_CHECK}: a clone took next_end"):
        c.next_end()
    c = nic.clone(remap)
    c.check_shared_windows()
    c.gets.add(5.0, 6.0)  # as if the clone's pass added a window
    with pytest.raises(RuntimeError, match="changed the Store windows it shares"):
        c.check_shared_windows()
    b = job(ONE, 0.0, 4, [1])

    def launched(e):  # a write's bytes changed outside `end_call`
        b.writes[0][1] = 0.0
        return e

    a = job(dataclasses.replace(SERVE, writes=1), 0.0, 8, [0], launched=launched)
    with pytest.raises(RuntimeError, match="writes with bytes left at .*: kept 2"):
        settle_ps([a, b], 100.0, False, LAW, True, NicPS(PS), Wire(), 16)
