# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The launches after a model's LM head, the pick of the ids and the accept of a
verify's drafts, on DeepSeek-V4 with DSpark: 129,280 ids, no Mono."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from test_roofline_kimi_mono_launches import _step, kernel_seconds
from test_roofline_v41_mono import (
    DP_PROMPT,
    DP_VERIFY,
    IDLE,
    PADDED,
    PROMPT,
    VERIFY,
    _decode,
    _dummy,
    _seconds,
)
from test_run_modules_dspark_v4 import built  # noqa: F401

from compass.cost.work import Module, Work
from compass.engines.atom.run.mono_plan import ratio_rule

#: A row's bf16 logits read and its id written; a verify's row in the accept's launch.
PICK, ACCEPT = 129280 * 2 + 4, 16


def _group(step, requests, **change):
    """`step` of a data-parallel group whose busiest rank drafts for `requests`."""
    return dataclasses.replace(step, draft_group_bs=requests, **change)


@pytest.mark.parametrize(
    "name,step,picks,accepts",
    [
        ("tp8", VERIFY, 0, 6),
        ("bf16", VERIFY, 0, 6),
        ("tp8", _step(*[(6, 1024, True)] * 64), 0, 384),
        ("tp8", _decode(12), 0, 0),
        ("tp8", PROMPT, 0, 0),
        ("dpa", DP_VERIFY, 6, 6),  # the bonus row and the five the drafts are held to
        ("dpa", dataclasses.replace(DP_VERIFY, draws=1), 6, 6),
        ("dpa", _group(_decode(12, 96), 12), 12, 0),
        ("dpa", _group(PADDED, 8), 5, 0),  # beside a peer of eight requests
        ("dpa", _group(DP_PROMPT, 1), 1, 0),
        ("dpa", _group(DP_PROMPT, 1, produces_output=False), 0, 0),
        ("dpa", IDLE, 0, 0),
        ("dpa", _dummy(DP_VERIFY), 0, 0),
    ],
)
def test_the_launches_after_a_head_run_on_the_ranks_own_rows(
    built, name, step, picks, accepts  # noqa: F811
):
    seconds = _seconds(built[name], step)
    for kind, moved in ("sampler", picks * PICK), ("accept", accepts * ACCEPT):
        want = kernel_seconds(Work({}, moved)) if moved else 0
        assert seconds.get(f"roofline.{kind}", 0) == pytest.approx(want), kind


def test_a_verify_by_the_ratio_draws_its_bonus_id_in_the_ratios_own_launch():
    """At one TP rank, where a sampler of its own picks an exact match's: the sampler
    stays on a step that draws no id or verifies no draft. Behind a filter the draw reads
    one tile of its 32, the last of 2,304 ids; 163,840 ids leave no short one. It reads
    nothing of a greedy request."""
    walked = [Module("sampler", "sampler", (129280, 1), head=True)]
    walked += [Module(k, k, (129280,)) for k in ("ratio_stats", "ratio_draw")]
    drawn = dataclasses.replace(VERIFY, draws=1)
    stats, two = ({"ratio_stats": n * (PICK - 4)} for n in (5, 6))
    beside = _step((6, 1024, True), (2, 1024, True))
    one_of_two = dataclasses.replace(beside, draws=2, filtered=1)
    for step, rows in (
        (drawn, {**stats, "ratio_draw": PICK - 4}),
        (dataclasses.replace(drawn, filtered=1), {**stats, "ratio_draw": 4608}),
        (one_of_two, {**two, "ratio_draw": PICK - 4 + 4608}),
        (dataclasses.replace(one_of_two, filtered=2), {**two, "ratio_draw": 2 * 4608}),
        # Beside a greedy request
        (dataclasses.replace(one_of_two, draws=1), {**two, "ratio_draw": 4608}),
        (dataclasses.replace(beside, draws=1), {**two, "ratio_draw": PICK - 4}),
        (VERIFY, {"sampler": 6 * PICK}),
        (dataclasses.replace(_decode(3), draws=3), {"sampler": 3 * PICK}),
    ):
        want = {f"roofline.{k}": kernel_seconds(Work({}, b)) for k, b in rows.items()}
        assert _seconds(walked, step) == pytest.approx(want)
    whole = [Module("ratio_draw", "ratio_draw", (163840,))]
    price = _seconds(whole, dataclasses.replace(drawn, filtered=1))
    assert price["roofline.ratio_draw"] == pytest.approx(kernel_seconds(Work({}, 8192)))


@pytest.mark.parametrize(
    "change,armed",
    [
        ({}, True),
        ({"torch_dtype": torch.float16}, True),
        ({"torch_dtype": torch.float32}, False),  # no kernel draws from its Markov head
        ({"pipeline_parallel_size": 2}, False),
        ({"prefill_context_parallel_size": 2}, False),
        ({"sequence_parallel_size": 2}, False),
        ({"enable_rapidserve": True}, False),
        ({"enable_rapidserve": True, "disagg_is_decode": True}, True),
        ({"kv_transfer_config": {"kv_role": "kv_producer"}}, False),
        ({"kv_transfer_config": {"kv_role": "kv_consumer"}}, True),
    ],
)
def test_the_ratio_rule_is_armed_where_atom_arms_it(monkeypatch, change, armed):
    config = SimpleNamespace(
        torch_dtype=torch.bfloat16,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        sequence_parallel_size=1,
        kv_transfer_config={},
        enable_rapidserve=False,
        disagg_is_decode=False,
    )
    vars(config).update(change)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    assert ratio_rule(config) is armed
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "0")
    assert ratio_rule(config) is False
