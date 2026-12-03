# SPDX-License-Identifier: MIT
"""Under COMPASS_FIT_PROPOSE_TOKENS=1 the draft law's `propose` vector adds
`tokens`, an output prefill's prefill tokens, and a run prices the pass by them.

A drafter whose output prefill's propose pass runs over every token the step
computes (Qwen3.8-Flash-Next's MTP: 3.7 ms at 1-2k tokens, 20.1 ms at a full
16k step) otherwise fits one constant near the long passes' and drops the short
ones as outliers."""

import json

import pytest
from test_backend_step_linear_fit import _record, _steps, traced
from test_step_linear_draft import PROPOSE, SHARE

from atom.compass.backends import (
    BatchView,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from atom.compass.backends.step_linear_fit import (
    PROPOSE_TOKENS_ENV,
    env_options,
    fit,
    label_records,
)

#: What each prefill token adds to a propose pass, in seconds.
PER_TOKEN = 1e-6


def _propose(rows) -> float:
    """A prefill step's propose pass: `PROPOSE` plus `PER_TOKEN` a prefill token."""
    tokens = sum(q for q, _, decode in rows if not decode)
    return PROPOSE[0] + PROPOSE[1] * len(rows) + PER_TOKEN * tokens


def _output_prefills(path, steps: int = 1600):
    """An MTP record of `steps` of `_steps(3)`, whose prefills all produce
    output and run `_propose` after their draft."""
    plan = [
        (rows, rung, s, 0 if rows[0][2] else _propose(rows))
        for rows, rung, s in _steps(3, n=steps)
    ]
    _record(path, [(r, g, s * (1 + SHARE) + p) for r, g, s, p in plan])
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line, (_, _, s, propose) in zip(lines, plan):
        line["d_target_ns"] = round(s * 1e9)
        if propose:
            line["d_propose_ns"] = round(propose * 1e9)
    path.write_text("".join(json.dumps(traced(x)) + "\n" for x in lines))
    return path


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    record = _output_prefills(tmp_path_factory.mktemp("tokens") / "dp0.jsonl")
    return label_records([record], 1)[0]


def _fit(samples, **options):
    return fit(samples, {"form": "base", "dp": 1, **options})[0]


def _priced(law, tokens, seqs=1) -> dict:
    """The terms `law`'s draft prices an output prefill's propose pass at,
    `seqs` requests of `tokens` prefill tokens in all, by name."""
    each = tokens // seqs
    rows = tuple(RequestShape(each, each + 100, False) for _ in range(seqs))
    cost = StepLinearBackend(StepLinearLaw(law)).price(
        BatchView(rows, produces_output=True)
    )
    return {
        t.name: t.seconds
        for t in cost.draft_terms
        if t.name.startswith("draft.propose.")
    }


def test_the_switch_is_0_or_1():
    assert env_options({PROPOSE_TOKENS_ENV: "1"}) == {"propose_tokens": True}
    assert env_options({PROPOSE_TOKENS_ENV: "0"}) == {}
    assert env_options({}) == {}
    with pytest.raises(ValueError, match=PROPOSE_TOKENS_ENV):
        env_options({PROPOSE_TOKENS_ENV: "2"})


def test_off_the_propose_vector_is_over_step_and_seqs(samples):
    off = _fit(samples)
    assert set(off["draft"]["propose"]["coefficients"]) == {"step", "seqs"}
    assert "propose over prefill tokens" not in off["provenance"]


def test_on_the_propose_vector_follows_the_prefill_tokens_and_the_rest_is_as_off(
    samples,
):
    off, on = _fit(samples), _fit(samples, propose_tokens=True)
    coefficients = on["draft"]["propose"]["coefficients"]
    assert coefficients == pytest.approx(
        {"step": PROPOSE[0], "seqs": PROPOSE[1], "tokens": PER_TOKEN}, rel=1e-4
    )
    assert on["draft"]["propose"]["fit"]["dropped"] == 0
    assert "draft propose over prefill tokens" in on["provenance"]
    for key in ("prefill", "decode"):
        assert on[key] == off[key]
    rest = lambda law: {k: v for k, v in law["draft"].items() if k != "propose"}
    assert rest(on) == rest(off)

    for tokens, seqs in ((512, 1), (16384, 1), (6000, 3)):
        terms = _priced(on, tokens, seqs)
        assert terms["draft.propose.tokens"] == pytest.approx(
            PER_TOKEN * tokens, rel=1e-4
        )
        assert sum(terms.values()) == pytest.approx(
            PROPOSE[0] + PROPOSE[1] * seqs + PER_TOKEN * tokens, rel=1e-4
        )
    assert "draft.propose.tokens" not in _priced(off, 512)
    # A middle chunk runs no propose pass, whatever its tokens.
    middle = StepLinearBackend(StepLinearLaw(on)).price(
        BatchView((RequestShape(4096, 4096, False),), produces_output=False)
    )
    assert not [t for t in middle.draft_terms if "propose" in t.name]


def test_the_switch_is_refused_above_one_rank(samples):
    with pytest.raises(ValueError, match="data_parallel_size 1"):
        fit(samples, {"form": "base", "dp": 2, "propose_tokens": True})


def test_a_serial_drafter_s_propose_vector_adds_no_tokens(samples):
    law = _fit(samples, propose_tokens=True)
    law["draft"]["forward"] = {
        "coefficients": {
            f: 0.0 for f in ("step", "tokens", "query_square", "query_cached")
        },
        "hull": {
            "equal": {},
            "facets": [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [1, 1, 1, -1e12]],
        },
        "passes": 2,
    }
    with pytest.raises(ValueError, match="serial drafter's propose vector"):
        StepLinearLaw(law)


def test_under_draft_middle_an_output_prefill_s_draft_is_its_propose_over_its_tokens(
    tmp_path,
):
    """GLM-5.3-Flash's MTP (wuhuikx/LLM-Booster#752) fills its draft KV inside
    propose on an output prefill (`COMPASS_FIT_DRAFT_MIDDLE`: that step's draft
    is its propose alone); with the switch too, that propose follows the step's
    prefill tokens, and a middle chunk's draft stays its draft prefill
    vector's."""
    from test_step_linear_draft_middle import MARKER, _kv

    from atom.compass.backends.step_labels import label
    from atom.compass.backends.step_linear_fit import DRAFT_MIDDLE

    base = 2e-3
    plan, k = [], 0
    for rows, rung, s in _steps(3):
        prefill = not rows[0][2]
        output = prefill and k % 2 == 1
        k += prefill
        tokens = sum(q for q, _, d in rows if not d)
        if not prefill:
            plan.append((rows, rung, s, True, 0.1 * s, None, None))
        elif output:
            p = base + PER_TOKEN * tokens
            plan.append((rows, rung, s, True, p, MARKER, p))
        else:
            plan.append((rows, rung, s, False, _kv(rows), None, None))
    path = tmp_path / "dp0.jsonl"
    _record(path, [(r, g, s + d + (m or 0)) for r, g, s, _, d, m, _ in plan])
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line, (_, _, s, out, _, m, p) in zip(lines, plan):
        line.update(produces_output=out, d_target_ns=round(s * 1e9))
        if m is not None:
            line["d_draft_kv_ns"] = round(m * 1e9)
        if p is not None:
            line["d_propose_ns"] = round(p * 1e9)
    path.write_text("".join(json.dumps(traced(x)) + "\n" for x in lines))
    samples = label(path)[0]
    options = {"form": "history", "draft_middle": True}
    off = fit(samples, options)[0]
    on = fit(samples, {**options, "propose_tokens": True})[0]
    assert on["draft"][DRAFT_MIDDLE] == "propose"
    assert on["draft"]["propose"]["coefficients"] == pytest.approx(
        {"step": base, "seqs": 0.0, "tokens": PER_TOKEN}, rel=1e-4, abs=1e-9
    )
    assert set(off["draft"]["propose"]["coefficients"]) == {"step", "seqs"}
    rest = lambda law: {k: v for k, v in law["draft"].items() if k != "propose"}
    assert rest(on) == rest(off)
    for key in ("prefill", "decode"):
        assert on[key] == off[key]
    backend = StepLinearBackend(StepLinearLaw(on))
    for q in (512, 3000, 8000):
        view = (RequestShape(q, q + 20000, False),)
        output = backend.price(BatchView(view, produces_output=True))
        assert output.draft_seconds == pytest.approx(base + PER_TOKEN * q, rel=1e-3)
        assert not [t for t in output.terms if t.name.startswith("draft.")]
        middle = backend.price(BatchView(view, produces_output=False))
        assert middle.draft_seconds == pytest.approx(
            _kv(((q, q + 20000, False),)), rel=1e-3
        )


def test_query_cached_needs_the_tokens_switch_and_is_0_or_1():
    from atom.compass.backends.step_linear_fit import PROPOSE_QUERY_CACHED_ENV

    assert env_options({PROPOSE_QUERY_CACHED_ENV: "1"}) == {
        "propose_query_cached": True
    }
    assert env_options({PROPOSE_QUERY_CACHED_ENV: "0"}) == {}
    with pytest.raises(ValueError, match=PROPOSE_QUERY_CACHED_ENV):
        env_options({PROPOSE_QUERY_CACHED_ENV: "2"})


def test_query_cached_alone_is_refused(samples):
    with pytest.raises(ValueError, match="set propose_tokens too"):
        _fit(samples, propose_query_cached=True)


def test_under_draft_middle_the_propose_vector_adds_query_cached_after_tokens(tmp_path):
    """GLM-5.3-Flash's MTP (wuhuikx/LLM-Booster#752) attends each token of its
    output prefill over its row's history: with both switches the propose
    vector follows the prefill tokens and their query x cached history, and a
    run prices both."""
    from test_step_linear_draft_middle import MARKER, _kv

    from atom.compass.backends.step_labels import label
    from atom.compass.backends.step_linear_fit import DRAFT_MIDDLE

    base, per_qc = 2e-3, 2e-12
    plan, k = [], 0
    for rows, rung, s in _steps(3):
        prefill = not rows[0][2]
        output = prefill and k % 2 == 1
        k += prefill
        tokens = sum(q for q, _, d in rows if not d)
        qc = sum(q * (c - q) for q, c, d in rows if not d)
        if not prefill:
            plan.append((rows, rung, s, True, 0.1 * s, None, None))
        elif output:
            p = base + PER_TOKEN * tokens + per_qc * qc
            plan.append((rows, rung, s, True, p, MARKER, p))
        else:
            plan.append((rows, rung, s, False, _kv(rows), None, None))
    path = tmp_path / "dp0.jsonl"
    _record(path, [(r, g, s + d + (m or 0)) for r, g, s, _, d, m, _ in plan])
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line, (_, _, s, out, _, m, p) in zip(lines, plan):
        line.update(produces_output=out, d_target_ns=round(s * 1e9))
        if m is not None:
            line["d_draft_kv_ns"] = round(m * 1e9)
        if p is not None:
            line["d_propose_ns"] = round(p * 1e9)
    path.write_text("".join(json.dumps(traced(x)) + "\n" for x in lines))
    samples = label(path)[0]
    options = {"form": "history", "draft_middle": True, "propose_tokens": True}
    tok = fit(samples, options)[0]
    on = fit(samples, {**options, "propose_query_cached": True})[0]
    assert list(on["draft"]["propose"]["coefficients"]) == [
        "step",
        "seqs",
        "tokens",
        "query_cached",
    ]
    assert on["draft"]["propose"]["coefficients"] == pytest.approx(
        {"step": base, "seqs": 0.0, "tokens": PER_TOKEN, "query_cached": per_qc},
        rel=1e-3,
        abs=1e-9,
    )
    assert on["draft"][DRAFT_MIDDLE] == "propose"
    assert "draft propose over prefill tokens and query x cached" in on["provenance"]
    rest = lambda law: {k: v for k, v in law["draft"].items() if k != "propose"}
    assert rest(on) == rest(tok)
    for key in ("prefill", "decode"):
        assert on[key] == tok[key]
    backend = StepLinearBackend(StepLinearLaw(on))
    for q, history in ((512, 20000), (3000, 1000), (8000, 60000)):
        view = (RequestShape(q, q + history, False),)
        output = backend.price(BatchView(view, produces_output=True))
        terms = {t.name: t.seconds for t in output.draft_terms}
        assert terms["draft.propose.query_cached"] == pytest.approx(
            per_qc * q * history, rel=1e-3
        )
        assert output.draft_seconds == pytest.approx(
            base + PER_TOKEN * q + per_qc * q * history, rel=1e-3
        )
        assert not [t for t in output.terms if t.name.startswith("draft.")]
