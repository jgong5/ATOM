# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A prefill vector's opt-in `more_rows` and `many_rows` (#6255): a step's
requests past its first, the first two of them in the one and those beyond in
the other, each at its own coefficient, on every pipeline stage. They are no
hull axes: a law with them prices every other term, and labels every step, as
the same law without them. No device."""

import dataclasses

import pytest
from test_backend_step_linear import IN_HULL, backend, law, view

from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step.step_linear import EXTRAPOLATED, SOURCE

# Seconds a request at each stage: the first two past the first, those beyond.
STAGES = {0: (2.27e-3, 0.60e-3), 1: (2.55e-3, 0.92e-3), 2: (2.47e-3, 1.29e-3)}
RATIO = 0.804  # stage 3's coefficients over stage 0's


def _prompts(n, **stated):
    return dataclasses.replace(view(*[(40, 40, False)] * n), **stated)


def _vector(more, many, **columns):
    vector = law()["prefill"]
    columns = {"more_rows": more, "many_rows": many, **columns}
    return {**vector, "coefficients": {**vector["coefficients"], **columns}}


def _staged():
    """`law` with the columns, and a prefill vector for each later stage."""
    first, *later = (_vector(*seconds) for seconds in STAGES.values())
    scaled = {f: RATIO * c for f, c in first["coefficients"].items()}
    later.append({**first, "coefficients": scaled})
    stages = {str(k): vector for k, vector in enumerate(later, 1)}
    return StepLinearLaw({**law(), "prefill": first, "stage_prefill": stages})


def _seconds(read, batch, **kwargs):
    terms = StepLinearBackend(read, **kwargs).price(batch).terms
    return {t.name: t.seconds for t in terms}


@pytest.mark.parametrize("output", [True, False, None])
@pytest.mark.parametrize(
    "n, more, many", [(1, 0, 0), (2, 1, 0), (3, 2, 0), (4, 2, 1), (10, 2, 7)]
)
def test_they_count_the_requests_past_the_first(n, more, many, output):
    terms = _seconds(_staged(), _prompts(n, produces_output=output))
    assert terms["prefill.more_rows"] == more * STAGES[0][0]
    assert terms["prefill.many_rows"] == many * STAGES[0][1]


INSIDE = [*IN_HULL, _prompts(10)]
OUTSIDE = [
    view((5000, 5000, False), (40, 40, False)),  # past the longest step fitted
    view(*[(8, 40, False)] * 5),  # cached context, which no step fitted held
]


@pytest.mark.parametrize(
    "batch, label", [(b, SOURCE) for b in INSIDE] + [(b, EXTRAPOLATED) for b in OUTSIDE]
)
def test_the_other_terms_and_the_label_are_the_laws_without_them(batch, label):
    terms = StepLinearBackend(_staged()).price(batch).terms
    mine = {"prefill.more_rows", "prefill.many_rows"}
    others = [t for t in terms if t.name not in mine]
    assert others == list(backend().price(batch).terms)
    assert {t.provenance.source for t in terms} == {label}


def test_each_stage_prices_them_by_its_own_vector():
    staged, batch = _staged(), _prompts(10)
    for stage, (more, many) in STAGES.items():
        terms = _seconds(staged.at_stage(stage), batch)
        assert terms["prefill.more_rows"] == 2 * more
        assert terms["prefill.many_rows"] == 7 * many
    first = _seconds(staged.at_stage(0), batch)
    scaled = {name: pytest.approx(RATIO * s) for name, s in first.items()}
    assert _seconds(staged.at_stage(3), batch) == scaled


def test_each_column_meets_its_own_coefficient_beside_its_neighbours():
    vector = _vector(*STAGES[0], seqs=3e-3, out=5e-3, peer_small=7e-3)
    vector["hull"] = {"facets": [[-1, 0, 0, 0, 0, 0]]}  # over seqs and out too
    # a rank's five prompts beside a peer's few tokens
    batch = _prompts(5, moe_routed_rows=210, dp_rank=0, produces_output=True)
    terms = _seconds(StepLinearLaw({**law(), "prefill": vector}), batch, dp=2)
    counts = {"seqs": 5, "out": 1, "more_rows": 2, "many_rows": 2, "peer_small": 1}
    for column, count in counts.items():
        assert terms[f"prefill.{column}"] == count * vector["coefficients"][column]
