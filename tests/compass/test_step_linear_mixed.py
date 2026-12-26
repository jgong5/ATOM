# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An engine that batches prefill and decode rows in one eager step has a step
linear law of the mixed form: one vector prices prefill and mixed steps, and one
of two prices a decode step by its row count.

Samples are written from known coefficients; the fit finds them, and the
backend prices steps the fit did not see from the law it wrote.
"""

import copy
import math

import numpy as np
import pytest

from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step.accuracy import run_accuracy
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    EXTRAPOLATED,
    SOURCE,
    DecodeOperators,
    Operators,
    engine_context,
)
from compass.pricing.step.step_linear_fit import fit, mark_held_out

#: Seconds per unit of each feature, by the vector that prices it.
PREFILL = {"step": 9e-3, "rows": 4e-6, "attention": 1, "products": 1}
NARROW = {"step": 6e-3, "rows": 2e-4, "context": 5e-8, "engine_context": 3e-8}
NARROW |= {"launched_context": 1e-8, "products": 1}
WIDE = {"step": 8e-3, "rows": 4e-5, "context": 7e-8, "engine_context": 2e-8}
WIDE |= {"launched_context": 2e-8, "products": 1}
COSTS = {
    "launch": 1e-4,
    "group": 1e-5,
    "own_tile": 3e-6,
    "cached_tile": 2e-6,
    "past_end_group": 4e-6,
    "returning_group": 1e-7,
}
#: Two layers' attention and matrix products on a card that runs one group at a time.
OPERATORS = {
    **dict.fromkeys(Operators.COUNTS, 1),
    "layers": 2,
    "attention_s": COSTS,
    "products_s": [2e-7 * rows for rows in range(1, 16385)],
    "decode": {
        "kv_heads": 2,
        "engines": 4,
        "products_s": [4e-3 + 1e-3 * (rows // 8) for rows in range(1, 65)],
    },
}
FORM = {"form": "mixed", "operators": OPERATORS}


def _busiest(contexts) -> float:
    """The busiest of four engines' share of the context, for two KV heads, each work
    group of 256 tokens dealt in turn."""
    parts, loads = range(math.ceil(max(contexts) / 256)), [0] * 4
    groups = [(c, part) for _ in range(2) for part in parts for c in contexts]
    for i, (context, part) in enumerate(groups):
        loads[i % 4] += min(max(context - 256 * part, 0), 256)
    return max(loads) * 4 / 2


def _seconds(chunks, contexts) -> float:
    """The price of a step of prefill `chunks`, (query, cached), and one-token
    decode rows at `contexts`, written out apart from the law's own counts."""
    n, held = len(contexts), sum(contexts)
    if not chunks:
        c = NARROW if n <= 5 else WIDE
        seconds = c["step"] + c["rows"] * n + c["context"] * held
        seconds += c["engine_context"] * _busiest(contexts) + 4e-3 + 1e-3 * (n // 8)
        return seconds + c["launched_context"] * n * max(contexts)
    tiles = max(math.ceil(q / 128) for q, _ in chunks)
    attention = COSTS["launch"] + tiles * n * COSTS["returning_group"]
    for q, cached in chunks:
        own = math.ceil(q / 128)
        attention += COSTS["own_tile"] * own * (own + 1) / 2
        attention += own * COSTS["group"] + (tiles - own) * COSTS["past_end_group"]
        attention += tiles * COSTS["cached_tile"] * math.ceil(cached / 32) / 4
    rows = sum(q for q, _ in chunks) + n
    return PREFILL["step"] + PREFILL["rows"] * rows + 2 * (attention + 2e-7 * rows)


def _view(chunks, contexts) -> BatchView:
    rows = [RequestShape(q, q + h, False) for q, h in chunks]
    return BatchView((*rows, *(RequestShape(1, c, True) for c in contexts)))


def _run(run, kinds=("prefill", "mixed", "narrow", "wide"), n=240, longest=30000):
    """`n` samples of one run, its steps' kinds in turn, no row's context past
    `longest`."""
    rng = np.random.default_rng(run)
    out = []
    for step in range(n):
        kind = kinds[step % len(kinds)]
        most = {"prefill": (0, 1), "mixed": (1, 13), "narrow": (1, 6), "wide": (6, 13)}
        contexts = rng.integers(100, longest, rng.integers(*most[kind])).tolist()
        chunks = []
        if kind in ("prefill", "mixed"):
            for _ in range(rng.integers(1, 4)):
                q = int(rng.integers(16, 4096))
                chunks.append((q, int(rng.integers(0, longest - q))))
        provenance = {"source": "test", "run": f"run{run}", "requests": []}
        view, seconds = _view(chunks, contexts), _seconds(chunks, contexts)
        out.append(Sample(step, 0, view, seconds, None, {}, False, provenance))
    return out


@pytest.fixture(scope="module")
def law():
    return fit(_run(1) + _run(2), FORM)[0]


def _price(law, chunks, contexts):
    """The step's seconds under `law` and its terms' one source."""
    cost = StepLinearBackend(StepLinearLaw(law)).price(_view(chunks, contexts))
    (source,) = {t.provenance.source for t in cost.terms}
    return cost.seconds, source


INSIDE = {
    "prefill": ([(3000, 12000), (1000, 12000)], []),
    "mixed": ([(3000, 12000), (1000, 12000)], [14000] * 6),
    "5 rows": ([], [6000, 20000, 9000, 14000, 11000]),
    "6 rows": ([], [6000, 22000, 9000, 14000, 11000, 10000]),
}


def test_the_fit_finds_the_known_coefficients_and_prices_each_kind_of_step(law):
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-6)
    assert set(law["decode"]) == {"eager", "eager_wide"}
    for key, known in (("eager", NARROW), ("eager_wide", WIDE)):
        assert law["decode"][key]["coefficients"] == pytest.approx(known, rel=1e-6)
    for name, step in INSIDE.items():
        seconds, source = _price(law, *step)
        assert seconds == pytest.approx(_seconds(*step), rel=1e-6), name
        assert source == SOURCE, name


def test_the_busiest_engine_holds_the_groups_the_queue_deals_it():
    # Four rows on four engines: each row's groups run on its own. A fifth row turns
    # the deal by one, so a long row's groups pass over all four.
    assert engine_context([1024, 256, 256, 256], 1, 4) == 4 * 1024
    assert engine_context([1024, 256, 256, 256, 256], 1, 4) == 4 * 512
    # One row's three groups a KV head: the second head's start on the fourth engine.
    assert engine_context([600], 1, 4) == 4 * 256
    assert engine_context([600], 2, 4) == 4 * (256 + 256) / 2


@pytest.mark.parametrize(
    "contexts, tied",
    [
        # Rows of one length, or of one count, tell no cause from another.
        (
            lambda i: [4096 * (1 + i % 7)] * (6 + i % 5),
            "context, engine_context, launched_context",
        ),
        (lambda i: [100 + 37 * i, *[90 * (i % 7 + 1)] * 5], "rows"),
    ],
)
def test_a_vector_whose_steps_leave_a_column_tied_is_not_fitted(contexts, tied):
    samples = []
    for i in range(60):
        rows, told = contexts(i), {"source": "test", "run": "run9", "requests": []}
        view, seconds = _view([], rows), _seconds([], rows)
        samples.append(Sample(i, 0, view, seconds, None, {}, False, told))
    law = fit(_run(1, ("prefill", "narrow")) + samples, FORM)[0]
    assert set(law["decode"]) == {"eager"}
    assert f"steps' {tied} do not vary apart" in law["unfitted"]["eager_wide"]


def test_a_step_past_the_measured_range_is_marked_and_a_missing_kind_refused(law):
    assert _price(law, [(16000, 9000)], [])[1] == EXTRAPOLATED
    assert _price(law, [], [12000] * 40)[1] == EXTRAPOLATED
    for missing, gone, kept in (
        ("eager", "5 rows", "6 rows"),
        ("eager_wide", "6 rows", "5 rows"),
    ):
        less = copy.deepcopy(law)
        del less["decode"][missing]
        assert _price(less, *INSIDE[kept])[1] == SOURCE
        with pytest.raises(
            CostRefused, match=f"no decode vector for rung {missing}\\)"
        ):
            _price(less, *INSIDE[gone])


def test_every_fitted_step_lies_inside_its_own_vectors_hull():
    # Few prompt lengths, cached in blocks of 16 tokens under a token budget, as
    # served: many prefill steps lie on a facet through the corner they share.
    rng = np.random.default_rng(9)
    prompts, samples = [500, 8000, 24000, 72000], []
    for step in range(240):
        contexts = rng.choice(prompts, rng.integers(0, 2) * rng.integers(1, 17))
        prompt = int(rng.choice(prompts))
        cached = 16 * int(rng.integers(0, prompt // 16 + 1))
        query = min(prompt - cached, 16384 - len(contexts))
        if query < 2:
            continue
        chunks, held = [(query, cached)], contexts.tolist()
        provenance = {"source": "test", "run": "run1", "requests": []}
        view, seconds = _view(chunks, held), _seconds(chunks, held)
        samples.append(Sample(step, 0, view, seconds, None, {}, False, provenance))
    law = fit(samples + _run(1, ("narrow", "wide")), FORM)[0]
    backend = StepLinearBackend(StepLinearLaw(law))
    outside = [
        s.step
        for s in samples
        if any(t.provenance.source != SOURCE for t in backend.price(s.view).terms)
    ]
    assert outside == []


def test_a_backend_is_graded_with_its_two_eager_vectors_apart(law):
    run = _run(3, ("narrow", "wide"))
    report = run_accuracy([run], StepLinearBackend(StepLinearLaw(law)))
    bands = report["graded"]["decode"]["bands"]
    assert set(bands) == {"decode rung eager", "decode rung eager_wide"}


def test_a_law_without_the_mixed_features_refuses_the_step_and_keeps_one_vector():
    runs = _run(1, ("prefill", "narrow")) + _run(2, ("prefill", "narrow"))
    base = fit(runs)[0]
    assert set(base["decode"]) == {"eager"}
    c = base["decode"]["eager"]["coefficients"]
    seconds, _ = _price(base, *INSIDE["6 rows"])
    assert seconds == pytest.approx(c["step"] + c["context"] * 72000)
    with pytest.raises(CostRefused, match="mixing prefill and decode rows"):
        _price(base, *INSIDE["mixed"])


def test_a_vectors_steps_stay_on_one_side_of_the_paged_attention_bound(law):
    at, past = _run(3, ("wide",), 2), _run(3, ("wide",), 2)
    for samples, context in ((at, 131072), (past, 131073)):
        object.__setattr__(samples[0], "view", _view([], [context] * 6))
    fit(_run(1) + at, FORM)
    with pytest.raises(
        ValueError, match="decode eager_wide vector's steps lie on both"
    ):
        fit(_run(1) + past, FORM)
    # A step past the bound whose tokens and seconds the fitted steps span.
    chunks, contexts = INSIDE["mixed"][0], [131073] + [100] * 9
    assert _price(law, chunks, [sum(contexts) // 10] * 10)[1] == SOURCE
    assert _price(law, chunks, contexts)[1] == EXTRAPOLATED
    far = copy.deepcopy(law)
    far["decode"]["eager_wide"]["long_context"] = True
    assert _price(far, *INSIDE["6 rows"])[1] == EXTRAPOLATED


def test_held_out_runs_validate_each_vector_and_grade_every_step():
    # Decode steps above the split alone: no step may be looked up as `eager`.
    runs = _run(1, ("prefill", "mixed", "wide")) + _run(2, ("prefill", "mixed", "wide"))
    law, report = fit(runs, FORM)
    mark_held_out(law, report, runs, FORM)
    for figures in report["figures"].values():
        assert {k: v["steps"] for k, v in figures.items()} == {
            "prefill": 160,
            "decode": 80,
        }
    backend = StepLinearBackend(StepLinearLaw(law))
    for name in ("prefill", "mixed", "6 rows"):
        cost = backend.price(_view(*INSIDE[name]))
        assert all(t.provenance.validated for t in cost.terms), name


def test_the_mixed_form_refuses_what_it_cannot_hold(law):
    with pytest.raises(ValueError, match="does not take padded"):
        fit(_run(1), {**FORM, "padded": True})
    for kinds in (("prefill",), ("narrow",)):
        with pytest.raises(ValueError, match="no operators are given"):
            fit(_run(1, kinds), {"form": "mixed"})
    with pytest.raises(CostRefused, match="16385 rows.*timed at up to 16384"):
        _price(law, [(16384, 0)], [9000])
    with pytest.raises(CostRefused, match="65 rows.*timed at up to 64"):
        _price(law, [], [9] * 65)
    for vector in ("prefill", "eager"):
        untimed = copy.deepcopy(law)
        del {**untimed["decode"], **untimed}[vector]["operators"]
        with pytest.raises(ValueError, match=f"{vector} vector states no operators"):
            StepLinearLaw(untimed)
    for change in ({"engines": 0}, {"products_s": []}, {"products_s": [-1.0]}):
        with pytest.raises(ValueError, match="the decode operators state"):
            DecodeOperators(OPERATORS["decode"] | change)
    unstated = copy.deepcopy(law)
    del unstated["prefill"]["long_context"]
    with pytest.raises(ValueError, match="states its long_context as None"):
        StepLinearLaw(unstated)
    both = copy.deepcopy(law)
    both["decode"]["8"] = both["decode"]["eager"]
    with pytest.raises(ValueError, match="under eager and eager_wide, and no other"):
        StepLinearLaw(both)
