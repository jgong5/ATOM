# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A spread of speed over an instance's data-parallel ranks: each rank's
device seconds over what the machine spec prices, an assumed input stated
with its source, absent by default.

One spec prices every card alike, while cards of one SKU differ. On MI455X
B0 (wuhuikx/LLM-Booster): one BF16 GEMM sustains 109 to 127 TFLOP/s across
one rack's cards at the power cap (578#issuecomment-7455086322), G13's decode
cards average 6% below E17's (578#issuecomment-7575113253), and a DEP16
decode instance's nodes run 7 to 10% apart, the instance stepping at the
slowest (890#issuecomment-7367634354). HBM-bound decode moves less than the
GEMM: an undervolt that lifts the GEMM 3.5 to 9% moves the MoE decode chain 0
to 2.3% (578#issuecomment-7519759392), so a factor is stated for the work it
slows, not read off a GEMM. A DP group's step is already the largest of its
ranks' own (`overrides._group_step_seconds`, its `all_reduce(MAX)`), so a
rank's factor reaches the step where its slowed work is the group's longest:
beside a heavier peer a slow rank sets nothing until it passes the peer.

`SLOWDOWN_ENV` names a JSON file, a person's document like an assumed-values
file (`fit device --assume-values`): its `ranks` hold one entry a DP rank of
the instance, in rank order, each a `factor` (finite, above 0) and its
`source`. A rank under TP takes its slowest card's. Every step a runner prices
under it names `RANK_SLOWDOWN` among its treatments; its terms keep their
methods, as a treatment does (`cost.StepCost`).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from pathlib import Path

from compass.cost.cost import StepCost

#: A run's switch: the path of a rank-speed file; unset or empty, none.
SLOWDOWN_ENV = "COMPASS_RANK_SLOWDOWN"
#: The treatment of a step priced at its rank's factor.
RANK_SLOWDOWN = "rank slowdown"


def load(path: str | Path) -> tuple[float, ...]:
    """The factors `path` states, one a DP rank in rank order; refused,
    naming the entry, where one states no source or a factor that is not a
    finite number above 0, or where the file states no rank."""
    document = json.loads(Path(path).read_text())
    ranks = document.get("ranks")
    if not isinstance(ranks, list) or not ranks:
        raise ValueError(f"{path}: `ranks` states no DP rank's factor")
    factors = []
    for i, entry in enumerate(ranks):
        factor = entry.get("factor") if isinstance(entry, dict) else None
        if factor is None:
            raise ValueError(f"{path}: rank {i} states no `factor`")
        number = isinstance(factor, (int, float)) and not isinstance(factor, bool)
        if not number or not math.isfinite(factor) or factor <= 0:
            raise ValueError(
                f"{path}: rank {i}'s factor {factor!r} is not a number above 0"
            )
        if not str(entry.get("source") or "").strip():
            raise ValueError(f"{path}: rank {i} states no `source`")
        factors.append(float(factor))
    return tuple(factors)


def factor(factors: Sequence[float], dp_rank: int, dp_size: int) -> float:
    """DP rank `dp_rank`'s factor, of a group of `dp_size`; refused where the
    file states another number of ranks."""
    if len(factors) != dp_size:
        raise ValueError(
            f"the rank-speed file states {len(factors)} ranks and the instance "
            f"runs {dp_size} data-parallel ranks: state one factor a rank"
        )
    return factors[dp_rank]


def slowed(cost: StepCost, by: float) -> StepCost:
    """`cost` with every term's seconds, and its parts, `by` times, naming
    `RANK_SLOWDOWN` among its treatments."""

    def scaled(term):
        parts = {k: v * by for k, v in term.by_bound.items()}
        return dataclasses.replace(term, seconds=term.seconds * by, by_bound=parts)

    return StepCost(
        [scaled(t) for t in cost.terms],
        (*cost.treatments, RANK_SLOWDOWN),
        [scaled(t) for t in cost.draft_terms],
    )
