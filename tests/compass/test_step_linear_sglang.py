# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's step linear law: one vector for its prompts, with or without decode rows
beside them, one for decodes in graphs of every size and one for those in none."""

import copy
import dataclasses

import numpy as np
import pytest

from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.engines.sglang.fit import FORM as STATED
from compass.pricing import StepLinearBackend, StepLinearLaw
from compass.pricing.step import serve_fit
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    ENGINE_COLUMNS,
    SCHEDULED,
    SOURCE,
    Operators,
    engine_columns,
    engine_counts,
    engine_key,
)
from compass.pricing.step.step_linear_fit import fit

OPERATORS = {
    "layers": 2,
    "products_s": [2e-7 * rows for rows in range(1, 4097)],
}
ROWS = [50_000, 1500, 1500, 1500, 1500]
FORM = {"form": "mixed", "operators": OPERATORS, "order": SCHEDULED}
#: Seconds per unit of each feature.
PREFILL = (9e-3, 4e-6, 2e-4, 4e-9, 5e-9, 6e-7, 1e-6, 2e-6, 1)
GRAPH = (1e-3, 5e-6, 5e-8, 3e-8, 6e-8, 1)
EAGER = (3e-3, 2e-5, 4e-8, 3e-8, 6e-8, 1)
PREFILL = dict(zip(engine_columns("prefill", SCHEDULED), PREFILL))
GRAPH, EAGER = (dict(zip(ENGINE_COLUMNS["eager"], c)) for c in (GRAPH, EAGER))
KNOWN = {"prefill": PREFILL, "graph": GRAPH, "eager": EAGER}
#: The query tokens that fill the card.
FILL = 512


def _seconds(view, k=4, fill=FILL):
    """The known price of `view`."""
    counts = engine_counts(view, Operators(OPERATORS), k, SCHEDULED, fill)
    return float(np.dot(list(KNOWN[engine_key(view, SCHEDULED)].values()), counts))


def _decode(contexts, graph_rows=None):
    rows = tuple(RequestShape(1, c, True) for c in contexts)
    return BatchView(rows, graph_rows=graph_rows)


def _prompt(*chunks):
    return BatchView(tuple(RequestShape(q, q + cached, False) for q, cached in chunks))


def _run(run):
    """A serve of prompts, some with decode rows ahead of them, some alone behind a long
    cached context, and decodes, these with fewer rows than their graph or none, from
    known coefficients."""
    rng, out = np.random.default_rng(run), []
    for step in range(400):
        if step % 2:
            graph = (4, 8, 16, None)[step // 2 % 4]
            n = int(rng.integers((graph or 40) // 2 + 1, graph or 80))
            contexts = rng.integers(1, 3000, n).tolist()
            contexts[0] = [90_000, 140_000, 2000][step // 8 % 3]
            view = _decode(contexts, graph)
        else:
            chunks = rng.integers(2, 500, (rng.integers(1, 9), 2)).tolist()
            view = _prompt(*[(1, 700)] * (step // 2 % 3), *chunks)
            if step % 5 == 0:
                view = _prompt(rng.integers((2, 20_000), (3000, 120_000)).tolist())
        told = {"source": f"serve{run}", "run": f"run{run}", "requests": []}
        out.append(Sample(step, 0, view, _seconds(view), None, {}, False, told))
    return out


@pytest.fixture(scope="module")
def law():
    return fit(_run(1) + _run(2), FORM)[0]


def _price(law, view):
    cost = StepLinearBackend(StepLinearLaw(law)).price(view)
    (source,) = {t.provenance.source for t in cost.terms}
    return cost.seconds, source


def test_one_vector_serves_every_prompt_one_every_graph_size_and_one_no_graph(law):
    assert {kind: told["k"] for kind, told in law["slots"].items()} == {
        "decode": 4,
        "prefill": 4,
    }
    assert law["prefill"]["coefficients"] == pytest.approx(PREFILL, rel=1e-5)
    assert "prefill_ones" not in law and {*law["decode"]} == {"graph", "eager"}
    for key, vector in law["decode"].items():
        assert vector["coefficients"] == pytest.approx(KNOWN[key], rel=1e-5), key
    # A decode row beside prompts weighs in the slots where the scheduler puts it.
    mixed = [*[(1, 700)] * 2, (300, 250), (200, 300), (250, 200), (300, 300)]
    price, source = _price(law, _prompt(*mixed))
    assert price == pytest.approx(_seconds(_prompt(*mixed)), rel=1e-6)
    assert source == SOURCE
    assert price != _price(law, _prompt(mixed[0], mixed[2], mixed[1], *mixed[3:]))[0]
    # Five rows run in the graph of eight, as rows of one token; past the largest graph
    # a step has its own.
    price, source = _price(law, _decode(ROWS, 8))
    assert price == pytest.approx(_seconds(_decode(ROWS + [1] * 3, 8)), rel=1e-6)
    assert source == SOURCE and price != _price(law, _decode(ROWS))[0]
    assert price == _price(law, _decode(ROWS + [1] * 3, 8))[0]
    graphs = fit([s for s in _run(1) if s.view.graph_rows or s.view.prefill], FORM)[0]
    with pytest.raises(CostRefused, match="no decode vector under eager"):
        _price(graphs, _decode(ROWS))


def test_sglangs_prompts_take_plain_sums_where_the_rule_would_pick_4(law):
    stated = fit(_run(1) + _run(2), STATED | {"operators": OPERATORS})[0]
    assert stated["slots"]["prefill"]["k"] == stated["prefill"]["slot"] == 1
    assert stated["slots"]["prefill"]["why"] == STATED["slots"]["prefill"]["why"]
    assert stated["slots"]["decode"] == law["slots"]["decode"]
    assert stated["decode"] == law["decode"]


def test_a_prompt_step_costs_its_longest_context_beside_the_longer_of_it_and_its_work():
    form = STATED | {"operators": OPERATORS}
    stated = fit(_run(1) + _run(2), form)[0]
    told = stated["slots"]["prefill"]
    assert told["at_once"] == stated["prefill"]["at_once"] == FILL
    assert told["at_once_p90"][str(FILL)] == min(told["at_once_p90"].values())
    for chunks, longest in {
        ((128, 60_000),): (60_000, 45_000),
        ((512, 60_000),): (60_000, 0),
        ((3000, 60_000),): (60_000, 0),
        ((64, 60_000), (64, 20_000)): (60_000, 50_000),
        ((1, 60_000), (1, 1024)): (60_000, 60_000 - 61_024 / 512),
        ((300, 0), (200, 0)): (0, 0),
    }.items():
        view = _prompt(*chunks)
        counts = engine_counts(view, Operators(OPERATORS), 1, SCHEDULED, FILL)
        columns = engine_columns("prefill", SCHEDULED)
        told = dict(zip(columns, counts))
        counted = told["longest_cached"], told["longest_excess"]
        assert counted == pytest.approx(longest)
        assert _price(stated, view)[0] == pytest.approx(_seconds(view, 1), rel=0.05)
    # One recording says nothing of what fills the card, and the law says so.
    alone = fit(_run(1), form)[0]
    assert alone["slots"]["prefill"]["at_once"] == alone["prefill"]["at_once"] == 0
    assert alone["prefill"]["coefficients"]["longest_excess"] == 0
    del stated["prefill"]["at_once"]
    with pytest.raises(ValueError, match="one of longest_excess and at_once"):
        StepLinearLaw(stated)
    stated["prefill"]["at_once"] = -1
    with pytest.raises(ValueError, match="prefill vector's at_once is -1"):
        StepLinearLaw(stated)


@pytest.mark.parametrize("missing", ["longest_cached", "longest_excess"])
def test_a_law_without_one_of_the_two_longest_columns_is_refused(law, missing):
    old = copy.deepcopy(law)
    del old["prefill"]["coefficients"][missing]
    if missing == "longest_excess":
        del old["prefill"]["at_once"]
    with pytest.raises(ValueError, match=f"it over .*{missing}.*: fit the law again"):
        StepLinearLaw(old)


@pytest.mark.parametrize("runs, k", [((1, 2), 4), ((1,), 1)])
def test_an_at_once_stated_without_a_k_is_kept(runs, k):
    form = FORM | {"slots": {"prefill": {"at_once": 64}}}
    law = fit([s for run in runs for s in _run(run)], form)[0]
    assert law["slots"]["prefill"]["at_once"] == law["prefill"]["at_once"] == 64
    assert law["prefill"]["slot"] == k and "at_once_p90" not in law["slots"]["prefill"]


def test_the_at_once_is_picked_on_loads_the_solve_did_not_see():
    samples = []
    for run in 13, 14:  # each step's seconds off by 5%, by which 512 fits its own best
        rng = np.random.RandomState(508 + run)  # NumPy keeps its stream
        for s in [s for s in _run(run) if s.view.prefill][:120]:
            seconds = s.device_s * float(rng.lognormal(0, 0.05))
            samples.append(dataclasses.replace(s, device_s=seconds))
    form = STATED | {"operators": OPERATORS}
    fitted = {}
    for at_once in 512, 1024:
        slots = {"prefill": {"k": 1, "at_once": at_once}}
        law = fit(samples, form | {"slots": slots})[0]
        errors = [abs(_price(law, s.view)[0] / s.device_s - 1) for s in samples]
        fitted[at_once] = np.percentile(errors, 90)
    assert fitted[512] < fitted[1024] - 0.005
    told = fit(samples, form)[0]["slots"]["prefill"]
    assert told["at_once_p90"]["1024"] < told["at_once_p90"]["512"] - 0.003
    assert told["at_once"] == 1024


def test_the_check_of_a_serves_elapsed_times_prices_its_longest_contexts(law):
    decodes = [s.view for s in _run(1) if not s.view.prefill]
    past = max(decodes, key=lambda view: view.requests[0].context_tokens)
    assert past.requests[0].context_tokens == 140_000
    assert _price(law, past)[1] == SOURCE
    sample = Sample(1, 0, past, 1.0, None, {}, False, {})
    step = dict.fromkeys(("now", "read_s", "evicted_s", "launch_end", "arrived"), 0)
    rank = [(step | {"kind": "free", "device_s": 1, "elapsed_s": 1}, sample)] * 3
    host = {"decode": dict.fromkeys(serve_fit.SEGMENTS, (0, 0, 0))}

    def charge(start, launch, device, end, graph):
        return start, end + device

    found = serve_fit.elapsed([rank], law, host, lambda view: "decode", charge)
    assert found == {"decode": [(1, pytest.approx(_price(law, past)[0]))]}


def test_a_step_past_the_products_timed_is_refused(law):
    short = copy.deepcopy(law)
    short["operators"]["products_s"] = short["operators"]["products_s"][:7]
    with pytest.raises(CostRefused, match="8 rows"):
        _price(short, _decode(ROWS, 8))
