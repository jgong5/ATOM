# SPDX-License-Identifier: MIT
"""`COMPASS_FIT_DRAFT_MIDDLE`: a drafter whose output prefill fills its draft KV
inside `propose` stamps the pass before `forward_done_event` (`d_draft_kv_ns`)
as an empty marker. Unswitched, those near-zero labels are fitted beside the
middle chunks' draft-KV passes and pull the draft prefill vector off them
(wuhuikx/LLM-Booster#752 GLM-5.3-Flash: a flat ~11 ms over every history, 7-18
ms measured); switched, the vector fits the middle chunks alone and an output
prefill's draft is its `propose` alone."""

import json

import pytest
from test_backend_step_linear_fit import _record, _steps, traced

from atom.compass.backends import (
    BatchView,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from atom.compass.backends.step_labels import label
from atom.compass.backends.step_linear_fit import (
    DRAFT_MIDDLE,
    DRAFT_MIDDLE_ENV,
    env_options,
    fit,
)

#: A middle chunk's draft-KV pass, per token and per token of cached history.
KV = (2e-4, 4e-7, 1.5e-12)
#: An output prefill's propose pass: its whole draft.
PROPOSE = 8e-3
#: The empty marker an output prefill stamps as its draft-KV pass.
MARKER = 6e-6


def _kv(rows):
    return KV[0] + sum(KV[1] * q + KV[2] * q * (k - q) for q, k, _ in rows)


def _glm_like(path):
    """`_steps(3)`'s prefill steps alternate middle chunk / output prefill: a middle chunk's draft is its KV pass, an
    output prefill's draft-KV label the marker and its propose label its whole draft."""
    steps = _steps(3)
    plan, k = [], 0
    for rows, rung, s in steps:
        prefill = not rows[0][2]
        output = prefill and k % 2 == 1
        k += prefill
        if not prefill:
            plan.append((rows, rung, s, True, 0.1 * s, None, None))
        elif output:
            plan.append((rows, rung, s, True, PROPOSE, MARKER, PROPOSE))
        else:
            plan.append((rows, rung, s, False, _kv(rows), None, None))
    _record(path, [(r, g, s + d + (m or 0)) for r, g, s, _, d, m, _ in plan])
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line, (_, _, s, out, _, m, p) in zip(lines, plan):
        line.update(produces_output=out, d_target_ns=round(s * 1e9))
        if m is not None:
            line["d_draft_kv_ns"] = round(m * 1e9)
        if p is not None:
            line["d_propose_ns"] = round(p * 1e9)
    path.write_text("".join(json.dumps(traced(x)) + "\n" for x in lines))
    return path


def _law(path, middle):
    samples = label(path)[0]
    return fit(
        samples, {"form": "history", **({"draft_middle": True} if middle else {})}
    )[0]


def test_the_switch_is_an_env_option():
    assert env_options({DRAFT_MIDDLE_ENV: "1"}) == {"draft_middle": True}
    assert env_options({DRAFT_MIDDLE_ENV: "0"}) == {}
    with pytest.raises(ValueError):
        env_options({DRAFT_MIDDLE_ENV: "yes"})


def test_switched_the_draft_prefill_vector_fits_the_middle_chunks_and_an_output_prefill_prices_propose_alone(
    tmp_path,
):
    path = _glm_like(tmp_path / "dp0.jsonl")
    old, new = _law(path, False), _law(path, True)
    assert (
        old["draft"].get("output_prefill_kv") is True
        and DRAFT_MIDDLE not in old["draft"]
    )
    assert (
        new["draft"][DRAFT_MIDDLE] == "propose"
        and "output_prefill_kv" not in new["draft"]
    )
    rows = ((8192, 8192 + 100000, False),)
    view = tuple(RequestShape(q, k, d) for q, k, d in rows)
    middle = StepLinearBackend(StepLinearLaw(new)).price(
        BatchView(view, produces_output=False)
    )
    assert middle.draft_seconds == pytest.approx(_kv(rows), rel=1e-3)
    output = StepLinearBackend(StepLinearLaw(new)).price(
        BatchView(view, produces_output=True)
    )
    assert output.draft_seconds == pytest.approx(PROPOSE, rel=1e-3)
    assert not [t for t in output.terms if t.name.startswith("draft.")]
    assert output.target_seconds == pytest.approx(
        StepLinearBackend(StepLinearLaw(new))
        .price(BatchView(view, produces_output=True))
        .target_seconds
    )
    # unswitched, the marker labels pull the middle chunk's price off its pass
    stale = StepLinearBackend(StepLinearLaw(old)).price(
        BatchView(view, produces_output=False)
    )
    assert abs(stale.draft_seconds / _kv(rows) - 1) > abs(
        middle.draft_seconds / _kv(rows) - 1
    )


def test_a_law_stating_both_keys_is_refused(tmp_path):
    law = _law(_glm_like(tmp_path / "dp0.jsonl"), True)
    law["draft"]["output_prefill_kv"] = True
    with pytest.raises(ValueError, match="output_prefill_kv and output_prefill_draft"):
        StepLinearLaw(law)
    law["draft"].pop("output_prefill_kv")
    law["draft"][DRAFT_MIDDLE] = "kv"
    with pytest.raises(ValueError, match="is not 'propose'"):
        StepLinearLaw(law)
