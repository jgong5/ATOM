# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DeepSeek-V4.1 P/D producer's record, as the c32 CAL P DEP4 records hold it.

A group that runs a step eagerly (`group_needs_eager`) runs its body eagerly
on every rank, whatever its tokens: `DeepseekV41.predict` says so, as A34's P
step 7804 (one rank's 2523 tokens under the 3072 bucket, three DP dummies) ran
it. A producer's DSpark drafter writes its context K/V and proposes nothing
(`Drafter.context_kv_only`): the device's tail past the target's end is the
target's own work, its middle chunks' draft label their draft-KV pass, and the
draft law's prefill vector is fitted on every forward's draft-KV pass.
"""

import json

import pytest
from test_backend_step_linear_fit import _steps, _timed_record

from atom.compass.backends.launch_features import DeepseekV41
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_labels import PREFILL_LABEL_ENV, context_only, label
from atom.compass.backends.step_linear import dummy_view
from atom.compass.backends.step_linear_fit import _draft_kv, _draft_samples, fit

GRAPHS = {"token": {"prefill": [256, 512, 1024, 2048, 3072]}, "decoder": [[1, True]]}


def test_v41_runs_the_body_eagerly_where_its_group_runs_eagerly():
    v41 = DeepseekV41()
    own = BatchView(
        (RequestShape(2523, 2523, False),),
        produces_output=True,
        dp_rank=0,
        group_max_tokens=2523,
        group_tail=True,
    )
    assert v41.predict(own, GRAPHS)["eager_body"] == 0.0  # a bucket holds it
    eager = BatchView(
        own.requests,
        produces_output=True,
        dp_rank=0,
        group_max_tokens=2523,
        group_tail=True,
        group_needs_eager=True,
    )
    assert v41.predict(eager, GRAPHS) == {"eager_body": 1.0, "eager_tail": 1.0}
    # Its peers' DP dummies beside it, alike.
    peer = BatchView(
        (RequestShape(1, 1, False),),
        dp_rank=1,
        group_max_tokens=2523,
        group_tail=True,
        group_needs_eager=True,
    )
    assert v41.predict(dummy_view(peer), GRAPHS)["eager_body"] == 1.0
    # A decode is neither, eager or not.
    decode = BatchView((RequestShape(6, 1000, True),), group_needs_eager=True)
    assert v41.predict(decode, GRAPHS) == {"eager_body": 0.0, "eager_tail": 0.0}


#: A P record's passes, ns: the draft-KV pass a forward runs before its
#: target's end, and the device's tail past that end (its exit's work).
KV_NS, TAIL_NS = 150_000, 200_000


def _producer(tmp_path, propose=False):
    """Prefill steps (every fourth a middle chunk) stamped as a DSpark P/D
    producer's: its target, its draft-KV pass, the tail past the target; with
    `propose`, a drafter that proposes (an aggregated server's)."""
    steps = [s for s in _steps(3, n=80) if not s[0][0][2]]
    path = _timed_record(tmp_path / "dp0.jsonl", steps)[0]
    lines = [json.loads(x) for x in path.open()]
    for s in lines:
        # A served record's, not a trace run's: no busy-time labels.
        for k in [k for k in s if k.startswith("b_")]:
            del s[k]
        busy = s["d_busy_ns"] + KV_NS + TAIL_NS
        s |= {"d_busy_ns": busy, "d_target_ns": busy - KV_NS - TAIL_NS}
        s["d_draft_kv_ns"] = KV_NS
        if propose and s["produces_output"]:
            s["d_propose_ns"] = TAIL_NS
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path, lines


@pytest.mark.parametrize("propose", [False, True], ids=["producer", "proposes"])
def test_a_context_only_producer_labels_its_tail_as_the_target_s(
    tmp_path, monkeypatch, propose
):
    # As the CAL P fits label a prefill: from its own device window.
    monkeypatch.setenv(PREFILL_LABEL_ENV, "record")
    path, lines = _producer(tmp_path, propose)
    assert context_only(lines) is not propose
    samples = [s for s in label(str(path))[0] if s.cut is None]
    outputs = [s for s in samples if s.view.produces_output]
    middles = [s for s in samples if not s.view.produces_output]
    assert outputs and middles
    busy = {s["step"]: s["d_busy_ns"] * 1e-9 for s in lines}
    for s in outputs:
        assert s.draft_kv_s == pytest.approx(KV_NS * 1e-9)
        if propose:  # the propose pass and what follows it: its draft
            assert s.device_s == pytest.approx(busy[s.step] - TAIL_NS * 1e-9)
            assert s.draft_s == pytest.approx(TAIL_NS * 1e-9)
        else:  # no draft past its draft-KV pass: the whole window is the target's
            assert s.device_s == pytest.approx(busy[s.step])
            assert s.draft_s is None
    for s in middles:
        if propose:
            assert s.draft_s == pytest.approx((KV_NS + TAIL_NS) * 1e-9)
        else:
            assert s.device_s == pytest.approx(busy[s.step] - KV_NS * 1e-9)
            assert s.draft_s == pytest.approx(KV_NS * 1e-9)
    # The draft law's prefill vector: every forward's draft-KV pass, and no tail.
    drafts = _draft_samples(samples)
    if not propose:
        assert {s.step for s in drafts} == {s.step for s in samples}
        assert all(d.device_s == pytest.approx(KV_NS * 1e-9) for d in drafts)
        assert all(_draft_kv(s) == pytest.approx(KV_NS * 1e-9) for s in samples)


def test_a_producer_s_record_fits_its_target_and_draft_kv(tmp_path, monkeypatch):
    """The fit takes a producer's output prefills, which state a draft-KV label
    and no draft label, in the same prefill vector as its middle chunks (the
    draft's columns both), and its draft law on every draft-KV pass: a pass of
    a constant cost fits it, whatever the prompt."""
    monkeypatch.setenv(PREFILL_LABEL_ENV, "record")
    path, _ = _producer(tmp_path)
    samples = label(str(path))[0]
    law, _ = fit(samples)
    assert {"seqs", "out"} <= set(law["prefill"]["coefficients"])
    drafted = law["draft"]["prefill"]["coefficients"]
    assert drafted["tokens"] == pytest.approx(0.0, abs=1e-12)
    assert law["draft"]["output_prefill_kv"]
