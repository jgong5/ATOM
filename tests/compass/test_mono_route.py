# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's mono decode (ROCm/ATOM #4032) as a step's route.

`backends.mono.route` states ATOM's routing from a step's view and a plan
summary: the c32 recipe's D TP8 (48 rows, the draft's 8 blocks) and the c64
recipe's D DEP8 with MegaMoE (48 rows a rank, MegaMoE's MoE from 37 rows, the
draft's 2 blocks a rank). A replayed decode routes by its rung, an eager one by
its rows; a step beside a prefill, a split or a refused width takes the
original path.
"""

import pytest

from atom.compass.backends import mono
from atom.compass.backends.shape import BatchView, RequestShape

TP8 = {
    "target": {
        "max_rows": 48,
        "verify_rows": 6,
        "mega_from": None,
        "tok_par_from": None,
        "refused": [],
    },
    "draft": {"max_requests": 8, "block_rows": 5, "refused": []},
    "poll_sleep_units": 16,
}
DEP8 = {
    "target": {**TP8["target"], "mega_from": 37},
    "draft": {"max_requests": 2, "block_rows": 5, "refused": []},
    "poll_sleep_units": 16,
}


def decode(rung=None, requests=1, q=6, **kw):
    """A decode step of `requests` requests of `q` rows each, replaying the
    graph of `rung` (None: eager)."""
    rows = tuple(RequestShape(q, 1000 + q, True) for _ in range(requests))
    return BatchView(rows, capture_rung=rung, **kw)


@pytest.mark.parametrize(
    "plan, rung, routed",
    [
        (TP8, 1, ("mono", "mono")),
        (TP8, 8, ("mono", "mono")),
        (TP8, 10, ("std", "std")),
        (TP8, 64, ("std", "std")),
        (DEP8, 2, ("mono", "mono")),
        (DEP8, 3, ("mono", "std")),
        (DEP8, 6, ("mono", "std")),
        (DEP8, 7, ("mega", "std")),
        (DEP8, 8, ("mega", "std")),
        (DEP8, 9, ("std", "std")),
    ],
)
def test_a_replayed_decode_routes_by_its_rung(plan, rung, routed):
    assert mono.route(plan, decode(rung)) == routed


def test_a_step_beside_a_prefill_a_split_or_a_refused_width_takes_the_original_path():
    assert mono.route(DEP8, decode(2, group_prefills=True))[0] == "std"
    prefill = BatchView((RequestShape(100, 100, False),))
    assert mono.route(TP8, prefill)[0] == "std"
    split = decode(2, tbo_tokens=((6,), (6,)))
    assert mono.route(TP8, split)[0] == "std"
    refused = {**TP8, "target": {**TP8["target"], "refused": [12]}}
    assert mono.route(refused, decode(2)) == ("std", "mono")
    no_block = {**TP8, "draft": {**TP8["draft"], "refused": [10]}}
    assert mono.route(no_block, decode(2)) == ("mono", "std")


def test_an_eager_decode_routes_by_its_own_rows_and_its_padding():
    # 3 requests of 6 rows, eager: 18 rows (no captured width needed)
    assert mono.route(TP8, decode(None, requests=3)) == ("mono", "mono")
    # 9 requests: 54 rows, past the widest step
    assert mono.route(TP8, decode(None, requests=9)) == ("std", "std")
    # padded to 9 requests by the DP group
    assert mono.route(DEP8, decode(None, requests=1, target_bs=9))[0] == "std"


def test_no_plan_no_route_and_no_drafter_no_draft_route():
    assert mono.route(None, decode(2)) is None
    assert mono.route({**TP8, "draft": None}, decode(2)) == ("mono", None)
