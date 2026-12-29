# SPDX-License-Identifier: MIT
"""The grant scan's early exit (#4414, ported onto the second landing's
authority): `ClockAuthority._due` answers ``n < _lbts(i)`` at every call, the
LBTS a due grant's ceiling reads is the full sum, and a run's replies are those
of the full sum."""

import pytest

from atom.compass.clock import NER, TAR, ClockAuthority

from .deployments import DEPLOYMENTS
from .harness import SyntheticRun
from .participants import DESIGN_WORKLOAD
from .test_fast_mode import TRIGGER, E, F, R, _loop_table
from .test_synthetic_deployments import orders

DUE = ClockAuthority._due
GRANTED = ClockAuthority._lbts_granted


@pytest.mark.parametrize("name", sorted(DEPLOYMENTS))
def test_every_due_answer_is_the_full_sum_s_and_the_replies_are_the_same(name, monkeypatch):
    asked = []

    def checked(self, i, n):
        due = DUE(self, i, n)
        assert due == (n < self._lbts(i))
        asked.append(due)
        return due

    for order in orders(name):
        monkeypatch.setattr(ClockAuthority, "_due", checked)
        new = SyntheticRun(name, DESIGN_WORKLOAD, order).run()
        monkeypatch.setattr(ClockAuthority, "_due", lambda self, i, n: n < self._lbts(i))
        old = SyntheticRun(name, DESIGN_WORKLOAD, order).run()
        assert new.reply_log == old.reply_log and new.steps == old.steps
    assert True in asked and False in asked


#: test_fast_mode's floored frontend: the engine granted past its frontend's
#: clock on a term the floor raises, then a pending trigger bounding the floor
#: until its release voids it. Each call is (LP, kind, t, log, floor).
FLOORED = (
    ((R, TAR, 100.0, [], None), (E, TAR, 7.0, [], None), (F, TAR, 5.0, [], 8.0)),
    (
        (R, TAR, 4.0, [], None),
        (E, TAR, 7.5, [], None),
        (F, TAR, 5.0, [], 20.0),
        (R, TAR, 100.0, [(TRIGGER, 0, 7.0)], None),
        (F, NER, 9.0, [], 20.0),
    ),
)


def _floored_replies():
    out = []
    for calls in FLOORED:
        ca = ClockAuthority(_loop_table(), ceilings=True)
        for lp, kind, t, log, floor in calls:
            for i, g, released in ca.on_request(lp, kind, t, log, floor=floor):
                out.append((str(i), g, dict(released), released.ceiling, released.wide))
    return out


def test_on_floored_rows_with_ceilings_due_and_the_granted_lbts_are_the_full_sums(
    monkeypatch,
):
    monkeypatch.setenv("COMPASS_CA_TAR_CUT", "0")  # no refined EIT hides a term
    seen, kept = [], []

    def checked(self, i, n):
        due = DUE(self, i, n)
        assert due == (n < self._lbts(i))
        seen.append((due, bool(self._floor and self._floored[i])))
        return due

    def granted(self, i):
        got, hint = GRANTED(self, i), self._hint
        full = self._lbts(i)
        want = max(full, hint[1]) if hint is not None and hint[0] == i else full
        assert got == want
        kept.append(self._least is not None and self._least[0] is i)
        return got

    monkeypatch.setattr(ClockAuthority, "_lbts_granted", granted)
    monkeypatch.setattr(ClockAuthority, "_due", checked)
    new = _floored_replies()
    monkeypatch.setattr(ClockAuthority, "_due", lambda self, i, n: n < self._lbts(i))
    old = _floored_replies()
    assert new == old
    # Due and held, each on a row a floor raises; a ceiling read the scan's sum.
    assert {(True, True), (False, True)} <= set(seen)
    assert True in kept
