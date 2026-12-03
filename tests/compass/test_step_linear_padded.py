# SPDX-License-Identifier: MIT
"""The opt-in decode `padded` column and the shared decode solve (#3720,
wuhuikx/LLM-Booster#752).

`padded` is 1 on a decode step whose rows are fewer than its capture rung, a
graph replayed with pad rows, else 0: on GLM-5.3-Flash at TP4 with MTP3 such a
replay runs 11-18 ms longer than the rung's full one, whatever the padding.
`fit` counts it with the function `StepLinearBackend` prices it with.
`decode_shared` (`COMPASS_FIT_DECODE_SHARED=1`) fits the decode rungs in the
shared form's one solve, context and graph_padding shared, under any form, the
prefill vector keeping its form's columns. Each is off unless asked for, and a
fit with both off writes the law it wrote before them.

Records are one rank's, written from a known law. No device.
"""

import json

import numpy as np
import pytest
from test_backend_step_linear_fit import _record

from atom.compass.backends import (
    BatchView,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from atom.compass.backends.step_linear import hull_axes, padded
from atom.compass.backends.step_linear_fit import env_options, fit, label_records

#: Each rung's rows: the rung's own graph runs them, padded below the rung.
ROWS = {4: (3, 4), 8: (5, 8), 16: (9, 16)}
#: Per rung: an intercept and the pad cost; the slopes per rung (per-rung
#: solve) or one for every rung (shared).
STEP = {4: 0.012, 8: 0.015, 16: 0.020}
PAD = {4: 0.004, 8: 0.006, 16: 0.011}
SLOPES = {
    4: {"context": 5e-10, "graph_padding": 2e-11},
    8: {"context": 6e-10, "graph_padding": 3e-11},
    16: {"context": 9e-10, "graph_padding": 1e-11},
}
SHARED = {"context": 7e-10, "graph_padding": 2e-11}


def _view(contexts, rung):
    return BatchView(
        tuple(RequestShape(1, n, True) for n in contexts), capture_rung=rung
    )


def _truth(rung, shared=False):
    slopes = SHARED if shared else SLOPES[rung]
    return {"step": STEP[rung], **slopes, "padded": PAD[rung]}


def _price(view, law):
    rows = view.decode
    x = {
        "step": 1,
        "context": sum(r.context_tokens for r in rows),
        "graph_padding": view.graph_padding,
        "padded": padded(view),
    }
    return sum(c * x[f] for f, c in law.items())


def _steps(seed, n, shared=False):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        rung = (4, 8, 16)[i % 3]
        lo, hi = ROWS[rung]
        width = hi if i % 5 == 0 else int(rng.integers(lo, hi + 1))
        contexts = [int(rng.integers(1_000, 200_000)) for _ in range(width)]
        view = _view(contexts, rung)
        seconds = _price(view, _truth(rung, shared))
        out.append(([(1, c, True) for c in contexts], rung, seconds))
    return out


def _fit(path, steps, **options):
    path.parent.mkdir(exist_ok=True)
    records = [_record(path, steps)]
    return fit(label_records(records, 1)[0], {"form": "base", "dp": 1, **options})[0]


def test_padded_is_1_on_a_graph_replayed_with_pad_rows():
    assert padded(_view([10, 20, 30], 4)) == 1
    assert padded(_view([10, 20, 30, 40], 4)) == 0
    assert padded(_view([10], 1)) == 0
    assert padded(_view([10, 20], None)) == 0


def test_the_backend_prices_padded_on_padded_steps_only_and_no_hull_axis_holds_it():
    coefficients = {
        "step": 0.02,
        "context": 1e-9,
        "graph_padding": 0.0,
        "padded": 0.011,
    }
    law = {
        "provenance": "the test's",
        "decode": {
            "16": {
                "coefficients": coefficients,
                "hull": {"equal": {}, "facets": [[0.0, 0.0, -1.0]]},
            }
        },
    }
    backend = StepLinearBackend(StepLinearLaw(law), 1)
    full = {t.name: t.seconds for t in backend.price(_view([1000] * 16, 16)).terms}
    pads = {t.name: t.seconds for t in backend.price(_view([1000] * 9, 16)).terms}
    assert full["decode.padded"] == 0.0
    assert pads["decode.padded"] == pytest.approx(0.011)
    assert list(StepLinearLaw(law).decode[16].features) == list(coefficients)
    assert hull_axes(tuple(coefficients)) == (1, 2)


def test_padded_is_fitted_per_rung_when_asked_and_off_by_default(tmp_path):
    steps = _steps(0, 240)
    law = _fit(tmp_path / "run" / "dp0.jsonl", steps, padded=True)
    for rung in ROWS:
        got = law["decode"][str(rung)]["coefficients"]
        assert got == pytest.approx(_truth(rung), rel=1e-5)
    backend = StepLinearBackend(StepLinearLaw(law), 1)
    for rows, rung, seconds in steps[:30]:
        priced = backend.price(_view([r[1] for r in rows], rung)).seconds
        assert priced == pytest.approx(seconds, rel=1e-5)
    off = _fit(tmp_path / "off" / "dp0.jsonl", steps)
    assert list(off["decode"]["16"]["coefficients"]) == [
        "step",
        "context",
        "graph_padding",
    ]
    unset = _fit(
        tmp_path / "unset" / "dp0.jsonl", steps, padded=False, decode_shared=False
    )
    assert json.dumps(unset) == json.dumps(off)


def test_the_shared_decode_solve_shares_the_slopes_and_keeps_a_padded_cost_per_rung(
    tmp_path,
):
    steps = _steps(1, 240, shared=True)
    law = _fit(
        tmp_path / "run" / "dp0.jsonl",
        steps,
        padded=True,
        decode_shared=True,
        moe_routing=(64, 4),
    )
    for rung in ROWS:
        got = law["decode"][str(rung)]["coefficients"]
        assert list(got) == ["step", "context", "graph_padding", "padded"]
        assert got == pytest.approx(_truth(rung, shared=True), rel=1e-5)
    # like the shared form's, the solve adopts no MoE column and states no routing
    assert "moe_routing" not in law
    assert law["form"] == "base"
    shared_only = _fit(tmp_path / "s" / "dp0.jsonl", steps, decode_shared=True)
    assert list(shared_only["decode"]["8"]["coefficients"]) == [
        "step",
        "context",
        "graph_padding",
    ]
    with pytest.raises(ValueError, match="shared decode solve fits no row_padding"):
        _fit(tmp_path / "r" / "dp0.jsonl", steps, decode_shared=True, row_padding=True)


def test_the_shared_decode_solve_carries_each_rung_s_moe_tokens_when_asked(tmp_path):
    rng = np.random.default_rng(2)
    moe = {8: 4e-4, 16: 2e-4}
    steps = []
    for i in range(240):
        rung = (8, 16)[i % 2]
        lo, hi = ROWS[rung]
        width = hi if i % 5 == 0 else int(rng.integers(lo, hi + 1))
        contexts = [int(rng.integers(1_000, 200_000)) for _ in range(width)]
        view = _view(contexts, rung)
        seconds = _price(view, _truth(rung, shared=True)) + moe[rung] * width
        steps.append(([(1, c, True) for c in contexts], rung, seconds))
    law = _fit(
        tmp_path / "run" / "dp0.jsonl",
        steps,
        padded=True,
        decode_shared="moe_tokens",
        moe_routing=(64, 4),
    )
    for rung in (8, 16):
        got = law["decode"][str(rung)]["coefficients"]
        assert list(got) == ["step", "context", "graph_padding", "padded", "moe_tokens"]
        assert got == pytest.approx(
            _truth(rung, shared=True) | {"moe_tokens": moe[rung]}, rel=1e-5
        )
    assert law["moe_routing"] == {"experts": 64, "top_k": 4}
    backend = StepLinearBackend(StepLinearLaw(law), 1)
    for rows, rung, seconds in steps[:30]:
        priced = backend.price(_view([r[1] for r in rows], rung)).seconds
        assert priced == pytest.approx(seconds, rel=1e-5)
    with pytest.raises(ValueError, match="moe_routing turns on"):
        _fit(tmp_path / "m" / "dp0.jsonl", steps, decode_shared="moe_tokens")


def test_the_switches_read_from_the_environment():
    got = env_options({"COMPASS_FIT_PADDED": "1", "COMPASS_FIT_DECODE_SHARED": "1"})
    assert got == {"padded": True, "decode_shared": True}
    shared = env_options({"COMPASS_FIT_DECODE_SHARED": "moe_tokens"})
    assert shared == {"decode_shared": "moe_tokens"}
    assert (
        env_options({"COMPASS_FIT_PADDED": "0", "COMPASS_FIT_DECODE_SHARED": ""}) == {}
    )
    for name in ("COMPASS_FIT_PADDED", "COMPASS_FIT_DECODE_SHARED"):
        with pytest.raises(ValueError, match=f"{name}=yes is not 0 or 1"):
            env_options({name: "yes"})
