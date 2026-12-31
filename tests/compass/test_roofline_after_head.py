# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The launches after a model's LM head, the pick of the ids and the accept of a
verify's drafts, on DeepSeek-V4 with DSpark: 129,280 ids, no Mono."""

import dataclasses

import pytest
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

from compass.cost.work import Work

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
