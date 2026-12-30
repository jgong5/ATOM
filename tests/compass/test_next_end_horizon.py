# SPDX-License-Identifier: MIT
"""NicPS.next_end with a horizon (#6597, the stages' KV projection): its answers against a whole walk, the exact tie at
the horizon included (a boundary at exactly the horizon where a flow's bytes round to 0, so the whole walk ends it at
exactly that time, which settle_ps takes before an event there). Loads transfer.py alone (stdlib only)."""

import importlib.util
import math
import random
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "_transfer_alone", Path(__file__).resolve().parents[2] / "atom" / "compass" / "kv" / "transfer.py"
)
tr = importlib.util.module_from_spec(_SPEC)
sys.modules["_transfer_alone"] = tr
_SPEC.loader.exec_module(tr)


class FixedRate:
    """A law whose rate is one number, whatever is on the wire."""

    def __init__(self, r: float) -> None:
        self.r = r

    def rate(self, n, gets=0, puts=0) -> float:
        return self.r


def whole(nic):
    c = tr.NicPS(nic.law)
    c.tl, c.seq, c.gets, c.puts, c.back = nic.tl, nic.seq, nic.gets, nic.puts, dict(nic.back)
    c.flows = {s: list(f) for s, f in nic.flows.items()}
    return c.next_end()


def tie_case(rng):
    """A fluid whose one flow's end, read at 0, lies past the boundary `nxt`, yet whose bytes at `nxt` round to 0."""
    for _ in range(200000):
        r, nxt = rng.uniform(0.3, 7.0), rng.uniform(0.2, 9.0)
        f0 = r * nxt
        if f0 / r > nxt and not f0 - r * (nxt - 0.0) > 0:
            nic = tr.NicPS(FixedRate(r))
            nic.tl, nic.seq = 0.0, 1
            nic.gets.add(nxt, nxt + 1.0)  # a window boundary at exactly nxt
            nic.flows[0] = [f0, 0.0, 0.0, None, 0, f0]
            return nic, nxt
    raise AssertionError("no tie found")


def test_the_exact_tie_at_the_horizon_is_an_end_not_a_cut():
    nic, nxt = tie_case(random.Random(3))
    want = whole(nic)
    assert want == (nxt, 0)  # the whole walk ends the flow at exactly the boundary
    assert nic.next_end(nxt) == want  # cut at the horizon, it would read None: the event at nxt first
    nic2, _ = tie_case(random.Random(3))
    assert nic2.next_end(nxt / 2) is None  # passed a smaller horizon with no end: cut there
    assert nic2.next_end(nxt) == want  # resumed at exactly the horizon: the end, not None


def test_random_fluids_and_horizons_agree_with_the_whole_walk():
    rng = random.Random(7)
    law = tr.PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
                   call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
    for _ in range(2000):
        nic = tr.NicPS(law)
        nic.tl, nic.seq = 0.0, 10
        for _ in range(rng.randint(1, 10)):
            a = rng.uniform(0, 5)
            (nic.gets if rng.random() < 0.5 else nic.puts).add(a, a + rng.uniform(0.01, 2))
        for s in range(rng.randint(1, 10)):
            b = rng.uniform(1, 20)
            nic.flows[s] = [b, rng.uniform(0, 3), 0.0, None, 0, b]
        want = whole(nic)
        for h in [*sorted(rng.uniform(0, 12) for _ in range(rng.randint(1, 4))), math.inf]:
            got = nic.next_end(h)
            assert (got is None and want[0] > h) or got == want




def _checked_module():
    """transfer.py loaded alone with COMPASS_KV_PROJ_CHECK=1 (it reads the switch at import)."""
    import os

    os.environ["COMPASS_KV_PROJ_CHECK"] = "1"
    try:
        spec = importlib.util.spec_from_file_location("_transfer_checked", Path(tr.__file__))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_transfer_checked"] = mod
        spec.loader.exec_module(mod)
    finally:
        del os.environ["COMPASS_KV_PROJ_CHECK"]
    return mod


def _fluid(mod, rng):
    law = mod.PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
                    call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
    nic = mod.NicPS(law)
    nic.tl, nic.seq = 0.0, 10
    for _ in range(rng.randint(1, 6)):
        a = rng.uniform(0, 5)
        (nic.gets if rng.random() < 0.5 else nic.puts).add(a, a + rng.uniform(0.01, 2))
    for s in range(rng.randint(1, 6)):
        b = rng.uniform(1, 20)
        nic.flows[s] = [b, rng.uniform(0, 3), 0.0, None, 0, b]
    return nic


def test_a_clones_taken_answer_is_checked_whatever_the_horizon():
    mod = _checked_module()
    rng = random.Random(5)
    for _ in range(300):
        nic = _fluid(mod, rng)
        want = nic.next_end()  # the original's answer, cached
        c = nic.clone({id(None): None})
        h = want[0] / 4  # a horizon well before the end: a cut would skip the check
        before = mod._PROJ_COUNTS.get("NicPS.next_end.inherited", 0)
        assert c.next_end(h) == want  # the taken answer, walked whole and compared
        assert mod._PROJ_COUNTS.get("NicPS.next_end.inherited", 0) == before + 1
        bad = nic.clone({id(None): None})
        bad._ne_val = (want[0] * 0.5, want[1])  # a wrong taken answer (as a broken d6 would hand over)
        try:
            bad.next_end(h)
        except RuntimeError as e:
            assert "took next_end" in str(e)
        else:
            raise AssertionError("a wrong taken answer went unchecked under a horizon")


def test_without_the_check_a_cached_answer_is_returned_never_a_cut():
    rng = random.Random(9)
    for _ in range(300):
        nic = _fluid(tr, rng)
        want = nic.next_end()
        c = nic.clone({id(None): None})
        assert c.next_end(want[0] / 4) == want  # the taken answer at the key's first test: no walk, so no cut


if __name__ == "__main__":
    test_the_exact_tie_at_the_horizon_is_an_end_not_a_cut()
    test_random_fluids_and_horizons_agree_with_the_whole_walk()
    test_a_clones_taken_answer_is_checked_whatever_the_horizon()
    test_without_the_check_a_cached_answer_is_returned_never_a_cut()
    print("4/4 pass")
