# SPDX-License-Identifier: MIT
"""`NicPS.next_end` with a horizon, `settle_ps`' next event: None once its walk
has passed the horizon with no end, the walk kept and resumed by a later call on
the same fluid. Every answer is the whole walk's, the exact tie at the horizon
included (a boundary at exactly the horizon where a flow's bytes round to 0);
``COMPASS_KV_PROJ_CHECK`` compares each cut, resumed and taken answer with a
whole walk."""

import math
import random

import pytest
import test_kv_note_projection as notes
import test_kv_stop_projection as stops
from test_m31_kv_serve import ENVS, PS

from compass.engines.atom.kv import transfer
from compass.engines.atom.kv.transfer import PROJ_CHECK, NicPS


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


@pytest.fixture
def unchecked(monkeypatch):
    monkeypatch.setattr(transfer, "_PROJ_CHECK", False)  # the check walks again


class FixedRate:
    """A law whose rate is one number, whatever is on the wire."""

    def __init__(self, r: float) -> None:
        self.r = r

    def rate(self, n, gets=0, puts=0) -> float:
        return self.r


def whole(nic):
    """The whole walk from tl, on a fresh copy of the fluid with nothing held."""
    c = NicPS(nic.law)
    c.tl, c.seq, c.gets, c.puts = nic.tl, nic.seq, nic.gets, nic.puts
    c.flows = {s: list(f) for s, f in nic.flows.items()}
    return c.next_end()


def tie_case(rng):
    """A fluid whose one flow's end, read at 0, lies past the boundary `nxt`, yet
    whose bytes at `nxt` round to 0."""
    for _ in range(200000):
        r, nxt = rng.uniform(0.3, 7.0), rng.uniform(0.2, 9.0)
        f0 = r * nxt
        if f0 / r > nxt and not f0 - r * (nxt - 0.0) > 0:
            nic = NicPS(FixedRate(r))
            nic.tl, nic.seq = 0.0, 1
            nic.gets.add(nxt, nxt + 1.0)  # a window boundary at exactly nxt
            nic.flows[0] = [f0, 0.0, 0.0, None, 0, f0]
            return nic, nxt
    raise AssertionError("no tie found")


def fluid(rng, flows=10):
    nic = NicPS(PS)
    nic.tl, nic.seq = 0.0, 10
    for _ in range(rng.randint(1, flows)):
        a = rng.uniform(0, 5)
        (nic.gets if rng.random() < 0.5 else nic.puts).add(a, a + rng.uniform(0.01, 2))
    for s in range(rng.randint(1, flows)):
        b = rng.uniform(1, 20)
        nic.flows[s] = [b, rng.uniform(0, 3), 0.0, None, 0, b]
    return nic


def test_the_exact_tie_at_the_horizon_is_an_end_not_a_cut(unchecked):
    nic, nxt = tie_case(random.Random(3))
    want = whole(nic)
    assert want == (nxt, 0)  # the whole walk ends the flow at exactly the boundary
    assert nic.next_end(nxt) == want  # a cut at the horizon would read None
    nic, _ = tie_case(random.Random(3))
    assert nic.next_end(nxt / 2) is None  # no end by a smaller horizon: cut there
    assert nic.next_end(nxt) == want  # resumed at exactly the horizon: the end


def test_random_fluids_and_horizons_agree_with_the_whole_walk(unchecked):
    rng, cut = random.Random(7), 0
    for _ in range(2000):
        nic = fluid(rng)
        want = whole(nic)
        for h in [
            *sorted(rng.uniform(0, 12) for _ in range(rng.randint(1, 4))),
            math.inf,
        ]:
            got = nic.next_end(h)
            assert (got is None and want[0] > h) or got == want
            cut += got is None
    assert cut  # some walks stopped at their horizon


def test_a_cut_walk_resumed_takes_the_whole_walk_s_steps_once(unchecked, monkeypatch):
    rng, steps, wstate = random.Random(11), [], NicPS._wstate
    monkeypatch.setattr(NicPS, "_wstate", lambda s, t: steps.append(t) or wstate(s, t))
    walked = []
    while len(walked) < 3:  # a whole walk of three boundary steps or more
        del steps[:]
        nic = fluid(rng, flows=6)
        want, walked = whole(nic), steps[:]
    del steps[:]
    assert nic.next_end(walked[1]) is None  # past its second boundary: cut
    assert nic.next_end() == want and steps == walked  # resumed, not walked again


def test_a_clone_s_taken_answer_is_checked_whatever_the_horizon(monkeypatch):
    monkeypatch.setattr(transfer, "_PROJ_CHECK", True)
    monkeypatch.setattr(transfer, "_PROJ_COUNTS", {})
    rng = random.Random(5)
    for i in range(300):
        nic = fluid(rng, flows=6)
        want = nic.next_end()  # the original's answer, held
        h = want[0] / 4  # a horizon well before the end: a cut would skip the check
        assert nic.clone({id(None): None}).next_end(h) == want
        assert transfer._PROJ_COUNTS["NicPS.next_end.inherited"] == i + 1
        bad = nic.clone({id(None): None})
        bad._ne_val = (want[0] * 0.5, want[1])  # as if it took a wrong answer
        with pytest.raises(RuntimeError, match=f"{PROJ_CHECK}: a clone took next_end"):
            bad.next_end(h)


def test_without_the_check_a_taken_answer_is_returned_never_a_cut(unchecked):
    rng = random.Random(9)
    for _ in range(300):
        nic = fluid(rng, flows=6)
        want = nic.next_end()
        assert nic.clone({id(None): None}).next_end(want[0] / 4) == want


def test_the_check_raises_on_a_wrong_cut_or_resumed_answer(monkeypatch):
    monkeypatch.setattr(transfer, "_PROJ_CHECK", True)
    nic = fluid(random.Random(13), flows=6)
    want = whole(nic)
    nic._ne_horizon_check(want[0] / 2, None)  # no end by half its end: right
    with pytest.raises(RuntimeError, match=f"{PROJ_CHECK}: next_end said no end by"):
        nic._ne_horizon_check(want[0], None)
    with pytest.raises(RuntimeError, match="next_end's resumed walk gave"):
        nic._ne_horizon_check(want[0], (want[0], want[1] + 1))


def test_under_the_check_a_stage_s_cut_walks_are_the_whole_walk_s(clean):
    clean.setattr(transfer, "_PROJ_CHECK", True)
    clean.setattr(transfer, "_PROJ_COUNTS", {})
    for setup in stops.SETUPS.values():
        stops.drive(clean, 1, **setup)  # stops: `first_done` on a clone
        notes.drive(clean, 1, **setup)  # notes: `project_ps` on a clone
    assert "NicPS.next_end.horizon" in transfer._PROJ_COUNTS
