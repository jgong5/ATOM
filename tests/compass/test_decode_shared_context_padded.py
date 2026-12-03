# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared-context decode solve (`COMPASS_FIT_DECODE_SHARED_CONTEXT`) beside
`padded` (`COMPASS_FIT_PADDED`) and the shared decode solve
(`COMPASS_FIT_DECODE_SHARED`). With `padded` each rung keeps its own pad cost
beside the one context slope and no graph_padding; the shared decode solve,
whose context slope is shared already, is refused beside it.

Records are one rank's, written from a known law, as `test_step_linear_padded`'s.
No device."""

import numpy as np
import pytest
from test_step_linear_padded import PAD, ROWS, STEP, _fit, _price, _steps, _view

from atom.compass.backends import StepLinearBackend, StepLinearLaw

#: Each rung's law: its intercept and pad cost, one context slope, no
#: graph_padding, as the shared-context solve fits it.
TRUTH = {
    rung: {
        "step": STEP[rung],
        "context": 7e-10,
        "graph_padding": 0.0,
        "padded": PAD[rung],
    }
    for rung in ROWS
}


def _steps_at(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        rung = (4, 8, 16)[i % 3]
        lo, hi = ROWS[rung]
        width = hi if i % 5 == 0 else int(rng.integers(lo, hi + 1))
        contexts = [int(rng.integers(1_000, 200_000)) for _ in range(width)]
        seconds = _price(_view(contexts, rung), TRUTH[rung])
        out.append(([(1, c, True) for c in contexts], rung, seconds))
    return out


def test_under_the_shared_context_slope_each_rung_keeps_its_padded_cost(tmp_path):
    steps = _steps_at(3, 240)
    law = _fit(
        tmp_path / "run" / "dp0.jsonl",
        steps,
        padded=True,
        decode_shared_context=True,
    )
    for rung in ROWS:
        got = law["decode"][str(rung)]["coefficients"]
        assert list(got) == ["step", "context", "graph_padding", "padded"]
        assert got == pytest.approx(TRUTH[rung], rel=1e-5, abs=1e-12)
    backend = StepLinearBackend(StepLinearLaw(law), 1)
    for rows, rung, seconds in steps[:30]:
        priced = backend.price(_view([r[1] for r in rows], rung)).seconds
        assert priced == pytest.approx(seconds, rel=1e-5)


@pytest.mark.parametrize("shared", [True, "moe_tokens"])
def test_the_shared_decode_solve_is_refused_beside_the_shared_context_slope(
    tmp_path, shared
):
    with pytest.raises(ValueError, match="already shares the decode context slope"):
        _fit(
            tmp_path / "run" / "dp0.jsonl",
            _steps(0, 60),
            decode_shared=shared,
            decode_shared_context=True,
            moe_routing=(64, 4),
        )
