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


if __name__ == "__main__":
    test_the_exact_tie_at_the_horizon_is_an_end_not_a_cut()
    test_random_fluids_and_horizons_agree_with_the_whole_walk()
    print("2/2 pass")
