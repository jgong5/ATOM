# SPDX-License-Identifier: MIT
"""`cost.idle_group_dummy` prices a producer's idle-group dummy at the step linear law's ``idle_group_s``
(`cost.IDLE_GROUP`), estimated and unvalidated, its detail the law's provenance. A law stating none gives no price,
whatever ``COMPASS_IDLE_DP_GROUP_S``, which nothing reads, says; `StepLinearLaw` refuses a term that is not a positive
number of seconds.
"""

import math

import pytest
from test_backend_step_linear import law

from atom.compass.backends import Method, StepLinearLaw
from atom.compass.backends.cost import IDLE_GROUP, idle_group_dummy


class _View:
    prefill = ()
    dp_dummy = True
    group_dummies = 2


def test_no_term_gives_no_price_whatever_the_old_variable_says(monkeypatch):
    monkeypatch.setenv("COMPASS_IDLE_DP_GROUP_S", "0.0075")
    assert idle_group_dummy(_View(), 2, None, "the law", "step_linear") is None


def test_the_term_prices_that_many_seconds_estimated_from_the_law():
    got = idle_group_dummy(_View(), 2, 0.0538, "the law", "step_linear")
    assert [t.seconds for t in got.terms] == [0.0538]
    said = got.terms[0].provenance
    assert (said.method, said.validated, said.detail) == (
        Method.ESTIMATED,
        False,
        "the law",
    )


def test_other_steps_are_still_not_idle_group_dummies():
    one_rank = type("V", (_View,), {"group_dummies": 1})()
    assert idle_group_dummy(one_rank, 2, 0.0538, "the law", "step_linear") is None


def test_the_law_reads_its_term():
    assert StepLinearLaw({**law(), IDLE_GROUP: 0.0538}).idle_group == 0.0538
    assert StepLinearLaw(law()).idle_group is None


@pytest.mark.parametrize("term", [0, -0.01, math.nan, math.inf, True, "0.05"])
def test_the_law_refuses_a_term_that_is_not_a_positive_number(term):
    with pytest.raises(ValueError, match=f"the law's {IDLE_GROUP} is"):
        StepLinearLaw({**law(), IDLE_GROUP: term})
