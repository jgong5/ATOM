# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An engine that batches prefill and decode rows in one eager step has a step
linear law of the mixed form: one vector prices its prompts, with their decode rows
or, where the law takes a step's rows by their tokens, one apart for those, and one
every decode step.

Samples are written from known coefficients; the fit finds them, and the
backend prices steps the fit did not see from the law it wrote.
"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step.accuracy import run_accuracy
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    BY_TOKENS,
    ENGINE_COLUMNS,
    EXTRAPOLATED,
    SCHEDULED,
    SOURCE,
    Operators,
    engine_counts,
    engine_key,
)
from compass.pricing.step.step_linear_fit import _hull, fit, mark_held_out

#: Seconds per unit of each feature, by the vector that prices it.
KNOWN = {
    "prefill": (9e-3, 4e-7, 2e-4, 4e-10, 5e-10, 6e-8, 7e-7, 9e-7, 1),
    "prefill_ones": (1e-2, 5e-7, 1e-4, 5e-10, 4e-10, 7e-8, 6e-7, 8e-7, 3e-8, 1),
    "eager": (6e-3, 2e-4, 5e-8, 3e-8, 6e-8, 1),
}
KNOWN = {key: dict(zip(ENGINE_COLUMNS[key], c)) for key, c in KNOWN.items()}
OPERATORS = {
    "layers": 2,
    "products_s": [2e-7 * rows for rows in range(1, 16385)],
    "step_products_s": [4e-3 + 1e-3 * (rows // 8) for rows in range(1, 65)],
}
#: The query tokens that fill the card.
FILL = 1024
FORM = {"form": "mixed", "operators": OPERATORS, "order": BY_TOKENS}
FORM["slots"] = {"prefill": {"at_once": FILL}}
K = 4


def _seconds(view, k=K, slot=1.0) -> float:
    """The known price of `view`, its slot columns' coefficients times `slot`."""
    known = dict(KNOWN[engine_key(view, BY_TOKENS)])
    for name in {"slot", "query_square", "query_cached", "history"} & {*known}:
        known[name] *= slot
    counts = engine_counts(view, Operators(OPERATORS), k, BY_TOKENS, FILL)
    return float(np.dot(list(known.values()), counts))


def _view(chunks, contexts, graph=None) -> BatchView:
    rows = [RequestShape(q, q + h, False) for q, h in chunks]
    decode = (RequestShape(1, c, True) for c in contexts)
    return BatchView((*rows, *decode), graph_rows=graph)


def _run(run, kinds=("prefill", "mixed", "decode"), n=360, rows=13, slot=1.0):
    """`n` samples of one serve, its steps' kinds in turn, of under `rows` rows of each
    sort."""
    rng, out = np.random.default_rng(run), []
    for step in range(n):
        kind, chunks, contexts = kinds[step % len(kinds)], [], []
        if kind != "prefill":
            contexts = rng.integers(100, 30000, rng.integers(1, rows)).tolist()
        if kind != "decode":
            for _ in range(rng.integers(1, rows)):
                q = int(rng.integers(16, 1024))
                chunks.append((q, int(rng.integers(0, 30000 - q))))
        told = {"source": f"serve{run}", "run": f"run{run}", "requests": []}
        view = _view(chunks, contexts)
        seconds = _seconds(view, slot=slot)
        out.append(Sample(step, 0, view, seconds, None, {}, False, told))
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
    "prefill": ([(900, 12000), (400, 9000), (500, 11000), (600, 14000)], []),
    "prefill_ones": ([(900, 12000), (400, 9000), (500, 11000)], [14000] * 6),
    "eager": ([], [6000, 20000, 9000, 14000, 11000, 12000]),
}


#: (N_Q, N_KV) as scheduled; less N_Q, their cached tokens are 8, 4, 4, 0, 3 and 5: the
#: longest is 5 where the one-token rows weigh nothing, and their work 51, or 3 at the 17
#: query tokens that fill the card.
UNEVEN = [(1, 9), (1, 5), (6, 10), (2, 2), (4, 7), (3, 8)]
LASTS = [(1, 9, False), (1, 5, False), *UNEVEN[2:]]


@pytest.mark.parametrize(
    "order, rows, graph, k, key, counts",
    [
        # Every second row's sum, twice the larger: 1 + 36 + 16 over 1 + 4 + 9.
        (
            SCHEDULED,
            UNEVEN,
            None,
            4,
            "prefill",
            (17, 6, 106, 88, 30, 8, 8 - 63 / 17, 34),
        ),
        # By N_Q: 1, 1, 2, 3, 4, 6, the ones weighing nothing: 9 + 36 over 4 + 16.
        (BY_TOKENS, UNEVEN, None, 4, "prefill_ones", (17, 6, 90, 78, 18, 5, 2, 12, 34)),
        # The same with two prompts' last tokens for the decode rows.
        (BY_TOKENS, LASTS, None, 4, "prefill_ones", (17, 6, 90, 78, 18, 5, 2, 12, 34)),
        (BY_TOKENS, UNEVEN[2:], None, 2, "prefill", (15, 4, 90, 78, 18, 5, 2, 30)),
        # Four contexts, 9, 5, 10 and 2, in a graph of six rows: 9 + 10 + 1 a side.
        (SCHEDULED, [9, 5, 10, 2], 6, 4, "graph", (6, 28, 32, 40, 600)),
        (BY_TOKENS, [9, 5, 10, 2], None, 2, "eager", (4, 26, 14, 38, 400)),
    ],
)
def test_a_vectors_columns_are_those_worked_by_hand(order, rows, graph, k, key, counts):
    given = {"layers": 2, "products_s": [*range(1, 18)]}
    operators = Operators(given | {"step_products_s": [*range(100, 700, 100)]})
    decode = isinstance(rows[0], int)
    rows = [(1, c) for c in rows] if decode else rows
    shapes = [RequestShape(q, c, *(told or [q == 1])) for q, c, *told in rows]
    view = BatchView(tuple(shapes), graph_rows=graph)
    assert engine_key(view, order) == key
    assert engine_counts(view, operators, k, order, 17) == (1, *counts)


def test_the_fit_finds_the_known_k_and_coefficients_and_prices_each_step(law):
    assert KNOWN.keys() == law.keys() & KNOWN.keys() | law["decode"].keys()
    for kind, told in law["slots"].items():
        assert told["k"] == K, kind
        p90 = told["held_out_p90"]
        assert [*p90] == ["1", "2", "4", "8"] + ["16"] * (kind == "prefill")
        assert p90["4"] < 1e-6 and all(p90[k] > 0.01 for k in p90 if k != "4")
    for key, known in KNOWN.items():
        vector = law["decode"].get(key) or law[key]
        assert vector["coefficients"] == pytest.approx(known, rel=1e-5), key
        assert vector["slot"] == K
        # Seven features or more vary there, past the most qhull takes.
        pairs = key != "eager"
        assert vector["hull"]["kind"] == ("pairwise" if pairs else "exact")
        assert vector.get("order") == (None if key == "eager" else BY_TOKENS)
        assert vector["fit"]["vif"].keys() == {*known} - {"step", "products"}
        seconds, source = _price(law, *INSIDE[key])
        assert seconds == pytest.approx(_seconds(_view(*INSIDE[key])), rel=1e-6)
        assert source == SOURCE, key


def test_a_k_no_two_loads_tell_or_that_gains_under_a_point_is_1():
    one = fit(_run(1), FORM)[0]["slots"]
    assert one["decode"] == {
        "k": 1,
        "why": "no two loads of 100 steps price each other: 120 of serve1",
    }
    short = fit(_run(1) + _run(2, n=297), FORM)[0]["slots"]  # 99 decodes, 198 prompts
    assert short["decode"]["k"] == 1 and short["prefill"]["k"] == K
    assert short["decode"]["why"].endswith("120 of serve1, 99 of serve2")
    # Each load's prompt steps are of a vector the other has no step of.
    apart = _run(1, ("prefill",), n=120) + _run(2, ("mixed",), n=120)
    told = fit(apart, FORM)[0]["slots"]["prefill"]
    assert told["k"] == 1 and told["why"].endswith("120 of serve1, 120 of serve2")
    weak = fit(_run(1, slot=0.01) + _run(2, slot=0.01), FORM)[0]["slots"]
    for told in weak.values():
        p90 = told["held_out_p90"]
        assert told["k"] == 1 and p90["4"] < p90["1"] < p90["4"] + 0.01


@pytest.mark.parametrize("kind, other", [("prefill", "decode"), ("decode", "prefill")])
def test_a_k_stated_for_one_kind_is_kept_and_the_others_picked(kind, other):
    told = {"k": 2, "why": "stated"}
    slots = fit(_run(1) + _run(2), FORM | {"slots": {kind: told}})[0]["slots"]
    assert told.items() <= slots[kind].items() and slots[other]["k"] == K
    assert slots["prefill"]["at_once"] == FILL  # picked too, where none is stated


@pytest.mark.parametrize("twelves, k", [(50, 4), (49, 2)])
def test_a_larger_k_needs_100_steps_that_tell_it_from_a_smaller(twelves, k):
    # Six rows are in pairs at 2 and at 4; twelve are in fours at 4, and are few enough
    # for the p90 over all of the steps not to see them.
    rng, samples = np.random.default_rng(3), []
    for step in range(1400):
        rows = 12 if step < 2 * twelves else 6
        view = _view([], rng.integers(100, 30000, rows).tolist())
        told = {"source": f"serve{step % 2}", "run": "run", "requests": []}
        samples.append(Sample(step, 0, view, _seconds(view), None, {}, False, told))
    told = fit(samples, FORM)[0]["slots"]["decode"]
    assert told["held_out_p90"]["2"] < told["held_out_p90"]["4"] + 0.01
    assert told["k"] == k
    if k == 4:
        by = told["beaten"]["2"]
        assert (by["by"], by["steps"]) == (4, 100)
        assert by["p90"][0] > by["p90"][1] + 0.01


def test_a_load_is_priced_by_the_vectors_solved_on_the_others():
    # Each load's law misses the other's steps by the 2 ms between the two.
    one, two = _run(1, ("decode",)), _run(2, ("decode",))
    two = [replace(s, device_s=s.device_s + 2e-3) for s in two]
    told = fit(one + two, FORM)[0]["slots"]["decode"]
    misses = [2e-3 / s.device_s for s in one + two]
    assert told["k"] == K
    assert told["held_out_p90"]["4"] == pytest.approx(np.percentile(misses, 90))


def test_a_law_takes_the_products_alone_of_an_operators_file():
    samples = _run(1) + _run(2)
    timed = {"heads": 32, "attention_timed": "another way"}
    whole = fit(samples, FORM | {"operators": timed | OPERATORS})[0]
    assert json.dumps(whole) == json.dumps(fit(samples, FORM)[0])


def test_steps_whose_columns_hold_one_another_have_the_pairwise_hull():
    # Rows that all divide k: the slot is the context and its padding.
    samples = [
        s
        for s in _run(1, ("decode",)) + _run(2, ("decode",))
        if len(s.view.requests) in (1, 2, 4)
    ]
    form = FORM | {"slots": {"decode": {"k": K}, "prefill": {"k": 1}}}
    law = fit(samples, form)[0]
    assert law["decode"]["eager"]["hull"]["kind"] == "pairwise"
    for contexts in ([9000], [9000, 12000], [9000, 20000, 14000, 3000]):
        seconds, source = _price(law, [], contexts)
        assert seconds == pytest.approx(_seconds(_view([], contexts)), rel=1e-6)
        assert source == SOURCE


def test_a_step_past_the_measured_range_is_marked_and_a_missing_kind_refused(law):
    assert _price(law, [(16000, 9000)], [])[1] == EXTRAPOLATED
    assert _price(law, [], [12000] * 40)[1] == EXTRAPOLATED
    assert _price(law, [], [131073] + [100] * 5)[1] == EXTRAPOLATED
    for missing in KNOWN:
        less = copy.deepcopy(law)
        (less["decode"] if missing == "eager" else less).pop(missing)
        for key, step in INSIDE.items():
            if key != missing:
                assert _price(less, *step)[1] == SOURCE
        with pytest.raises(CostRefused, match=f"vector under {missing}\\)"):
            _price(less, *INSIDE[missing])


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
        view = _view([(query, cached)], contexts.tolist())
        told = {"source": "test", "run": "run1", "requests": []}
        samples.append(Sample(step, 0, view, _seconds(view), None, {}, False, told))
    backend = StepLinearBackend(StepLinearLaw(fit(samples, FORM)[0]))
    outside = [
        s.step
        for s in samples
        if any(t.provenance.source != SOURCE for t in backend.price(s.view).terms)
    ]
    assert outside == []


def test_a_backend_is_graded_by_the_vector_of_each_step(law):
    report = run_accuracy([_run(3)], StepLinearBackend(StepLinearLaw(law)))
    graded = report["graded"]
    assert set(graded["decode"]["bands"]) == {"decode rung eager"}
    bands = graded["prefill"]["bands"]
    assert any(b.endswith(", beside one-token rows") for b in bands)
    assert not all(b.endswith(", beside one-token rows") for b in bands)


def test_a_law_without_the_mixed_features_refuses_the_step_and_keeps_one_vector():
    base = fit(_run(1, ("prefill", "decode")) + _run(2, ("prefill", "decode")))[0]
    assert set(base["decode"]) == {"eager"}
    c = base["decode"]["eager"]["coefficients"]
    seconds, _ = _price(base, *INSIDE["eager"])
    assert seconds == pytest.approx(c["step"] + c["context"] * 72000)
    with pytest.raises(CostRefused, match="mixing prefill and decode rows"):
        _price(base, *INSIDE["prefill_ones"])


def test_held_out_runs_validate_each_vector_and_grade_every_step():
    runs = _run(1) + _run(2)
    law, report = fit(runs, FORM)
    form = FORM | {"slots": law["slots"]}
    mark_held_out(law, report, runs, form)
    for figures in report["figures"].values():
        steps = {k: v["steps"] for k, v in figures.items()}
        assert steps == {"prefill": 240, "decode": 120}
    backend = StepLinearBackend(StepLinearLaw(law))
    for name, step in INSIDE.items():
        cost = backend.price(_view(*step))
        assert all(t.provenance.validated for t in cost.terms), name


def test_short_prompts_beside_8_or_more_one_token_rows_are_graded_apart():
    runs = _run(1, rows=8) + _run(2, rows=8)  # at most 7 decode rows
    # A step of 504 + 8 tokens is no longer under 512.
    short = [(400, 8)] * 3 + [(400, 7)] * 2 + [(504, 8)] * 4
    for step, (query, ones) in enumerate(short, 360):
        view = _view([(query, 4000)], [9000 + step] * ones)
        for run in (1, 2):
            told = {"source": f"serve{run}", "run": f"run{run}", "requests": []}
            runs.append(Sample(step, 0, view, _seconds(view), None, {}, False, told))
    law, report = fit(runs, FORM)
    mark_held_out(law, report, runs, FORM | {"slots": law["slots"]})
    for bands in report["held_out"].values():
        steps = {b: v["steps"] for b, v in bands.items() if "8 or more" in b}
        assert steps == {"prefill tokens 0-512, beside 8 or more one-token rows": 3}


def test_the_hull_of_a_set_is_that_of_its_distinct_points_in_any_order():
    points = np.random.default_rng(4).integers(0, 9, (60, 4)).astype(float)
    names = ("a", "b", "c", "d")
    hull = _hull(points, names, flat=True)
    assert hull["kind"] == "exact"
    assert _hull(np.concatenate([points[::-1], points]), names, flat=True) == hull


def test_the_mixed_form_refuses_what_it_cannot_hold(law):
    with pytest.raises(ValueError, match="does not take padded"):
        fit(_run(1), {**FORM, "padded": True})
    with pytest.raises(ValueError, match="does not take a slot's k for prompts"):
        fit(_run(1), FORM | {"slots": {"prompts": {"k": 1}}})
    for kinds in (("prefill",), ("decode",)):
        with pytest.raises(ValueError, match="no operators are given"):
            fit(_run(1, kinds), {"form": "mixed", "order": BY_TOKENS})
    with pytest.raises(CostRefused, match="16385 rows.*timed at up to 16384"):
        _price(law, [(16384, 0)], [9000])
    with pytest.raises(CostRefused, match="65 rows.*timed at up to 64"):
        _price(law, [], [9] * 65)


def _old_prompts(law):
    law["prefill"]["coefficients"] = dict.fromkeys(
        ("step", "rows", "attention", "products"), 1
    )


def _no_longest_context(law):
    law["prefill"]["coefficients"].pop("longest_cached")


def _no_longest_excess(law):
    del law["prefill"]["coefficients"]["longest_excess"], law["prefill"]["at_once"]


def _two_orders(law):
    law["prefill"]["order"] = SCHEDULED


def _old_decode(law):
    law.pop("prefill"), law.pop("prefill_ones")
    names = ("step", "rows", "context", "launched_context")
    law["decode"]["eager"]["coefficients"] = dict.fromkeys(names, 1)


@pytest.mark.parametrize(
    "change, match",
    [
        (_old_prompts, "prefill vector is over .*attention, .* fit the law again"),
        (_old_decode, "eager vector is over .*launched_context, .* fit the law again"),
        (
            lambda law: law["decode"].update(eager_wide=law["decode"]["eager"]),
            "eager_wide vector is over .*no such vector: fit the law again",
        ),
        (lambda law: law.pop("operators"), "the law states no operators"),
        (_no_longest_context, "has it over .*longest_cached.*: fit the law again"),
        (_no_longest_excess, "has it over .*longest_excess.*: fit the law again"),
        (_two_orders, "rows in two orders"),
        (lambda law: law["prefill"].pop("order"), "order"),
        (lambda law: law["decode"]["eager"].pop("slot"), "slot"),
    ],
)
def test_a_law_of_an_engine_that_is_not_over_its_vectors_is_refused(law, change, match):
    changed = copy.deepcopy(law)
    change(changed)
    with pytest.raises(ValueError, match=match):
        StepLinearLaw(changed)


def test_a_decode_vector_states_how_far_the_other_columns_hold_each():
    samples = _run(1, ("decode",))
    form = FORM | {"slots": {"decode": {"k": K}, "prefill": {"k": 1}}}
    apart = fit(samples, form)[0]["decode"]["eager"]["fit"]["vif"]
    for sample in samples:  # one length a step: no padding, and the slot the context
        contexts = [r.context_tokens for r in sample.view.decode]
        view = _view([], contexts[:1] * len(contexts))
        object.__setattr__(sample, "view", view)
    tied = fit(samples, form)[0]["decode"]["eager"]["fit"]["vif"]
    assert apart["context"] < 1000 < tied["context"] <= 1 / np.finfo(float).eps
