# SPDX-License-Identifier: MIT
"""Under COMPASS_FIT_PREFILL_SHORT=<K> the target law's prefill vector adds
`short`, max(0, K - tokens), and states `short_tokens` K; a run prices the
column from the step's prefill tokens.

A short prefill whose device runs at its host launch's pace (GLM-5.3-Flash's
eager prefill launch, ~70 ms whatever its tokens) otherwise lifts the vector's
intercept and prices the device-bound steps above it high."""

import copy

import pytest
from test_backend_step_linear import law
from test_backend_step_linear_fit import _record, _steps

from atom.compass.backends import (
    BatchView,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from atom.compass.backends.step_linear_fit import (
    PREFILL_SHORT_ENV,
    _columns,
    _prefill_counts,
    env_options,
    fit,
    label_records,
)

K = 2048
SHORT = 2.5e-5
# (tokens, query_square, short) with nothing cached: the box tokens 1..4096,
# query_square 1..4096^2, short 0..K-1.
HULL = {
    "equal": {"query_cached": 0},
    "facets": [
        [-1, 0, 0, 1],
        [1, 0, 0, -4096],
        [0, -1, 0, 1],
        [0, 1, 0, -(4096**2)],
        [0, 0, -1, 0],
        [0, 0, 1, -(K - 1)],
    ],
}


def _short_law(**edit):
    m = law()
    m["prefill"]["coefficients"]["short"] = SHORT
    m["prefill"]["hull"] = HULL
    m["prefill"]["short_tokens"] = K
    m["prefill"].update(edit)
    return m


def _prefill(tokens):
    return BatchView((RequestShape(tokens, tokens, False),))


@pytest.mark.parametrize("tokens,count", [(1000, K - 1000), (K, 0), (4096, 0)])
def test_the_short_term_is_its_coefficient_times_the_tokens_below_k(tokens, count):
    cost = StepLinearBackend(StepLinearLaw(_short_law())).price(_prefill(tokens))
    short = [t for t in cost.terms if t.name == "prefill.short"]
    assert len(short) == 1 and short[0].seconds == pytest.approx(SHORT * count)
    plain = StepLinearBackend(StepLinearLaw(law())).price(_prefill(tokens))
    assert sum(t.seconds for t in cost.terms) == pytest.approx(
        sum(t.seconds for t in plain.terms) + SHORT * count
    )


@pytest.mark.parametrize("bad", [None, 0, -5, 1.5, True, "2048"])
def test_a_short_column_without_a_positive_short_tokens_is_refused(bad):
    m = _short_law()
    if bad is None:
        del m["prefill"]["short_tokens"]
    else:
        m["prefill"]["short_tokens"] = bad
    with pytest.raises(ValueError, match="short_tokens"):
        StepLinearLaw(m)


def test_a_law_without_the_column_prices_as_before():
    m = law()
    assert StepLinearLaw(copy.deepcopy(m)).prefill.short is None


@pytest.mark.parametrize(
    "value,want", [(None, None), ("", None), ("0", None), ("2048", 2048), ("1", 1)]
)
def test_the_switch_reads_a_token_count(value, want):
    env = {} if value is None else {PREFILL_SHORT_ENV: value}
    assert env_options(env).get("prefill_short") == want


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "2k"])
def test_the_switch_refuses_anything_but_0_or_a_positive_count(value):
    with pytest.raises(ValueError, match=PREFILL_SHORT_ENV):
        env_options({PREFILL_SHORT_ENV: value})


def test_the_column_is_the_targets_alone_and_counted_last():
    assert _columns({"prefill_short": K})["short"] == K
    assert _columns({"prefill_short": K}, draft=True)["short"] is None
    assert _columns({})["short"] is None
    with pytest.raises(ValueError, match="positive token count"):
        _columns({"prefill_short": -3})
    view = BatchView((RequestShape(500, 600, False),), produces_output=True)
    cols = _columns({"prefill_short": K})
    got = _prefill_counts(view, "here", "history", 1, False, True, (), False, cols=cols)
    plain = _prefill_counts(
        view, "here", "history", 1, False, True, (), False, cols=_columns({})
    )
    assert got == (*plain, K - 500)


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    record = tmp_path_factory.mktemp("short") / "dp0.jsonl"
    _record(record, _steps(3, n=1600))
    return label_records([record], 1)[0]


def test_a_fit_under_the_switch_states_the_column_and_reads_back(samples):
    plain, _ = fit(samples)
    got, _ = fit(samples, {"prefill_short": K})
    assert "short" not in plain["prefill"]["coefficients"]
    assert "short_tokens" not in plain["prefill"]
    assert "short" in got["prefill"]["coefficients"]
    assert got["prefill"]["short_tokens"] == K
    assert "short prefill below 2048 tokens" in got["provenance"]
    assert StepLinearLaw(got).prefill.short == K
