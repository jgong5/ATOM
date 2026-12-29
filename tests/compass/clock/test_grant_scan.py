# SPDX-License-Identifier: MIT
"""The grant scan's early exit (#4414, ported onto the second landing's
authority): `ClockAuthority._due` answers ``n < _lbts(i)`` at every call, and a
run's replies are those of the full sum."""

import pytest

from atom.compass.clock import ClockAuthority

from .deployments import DEPLOYMENTS
from .harness import SyntheticRun
from .participants import DESIGN_WORKLOAD
from .test_synthetic_deployments import orders

DUE = ClockAuthority._due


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
