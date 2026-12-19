# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A data-parallel MoE step beside idle ranks' empty dummies, in both
analytical backends.

ATOM's idle rank forwards an empty batch: every row it runs is a pad row,
which the group's `moe_tokens` does not count and which routes to no expert.
So the busy ranks' real tokens route as they are, with no dummy's row to
fold in. A record from before ran a one-row dummy that its group's
`moe_tokens` counted and that routed token 0 at position 0, so the group's
dummies together reached one token's experts; such a view prices as it did.
Each is checked against a count by hand.
"""

from math import comb

import pytest
from test_backend_step_roofline_v4 import EP2, LINK, _module, _price, machine
from test_bench_ops_real_rows import _Asked
from test_dp_step_max import Recording, decode, dp2, runner  # noqa: F401  dp2
from test_op_graph import g
from test_work import SPEC

from atom.compass.backends import BatchView, RequestShape
from atom.compass.backends.op_graph import OpGraphBackend
from atom.compass.backends.step_roofline import Module, routing_rows
from atom.compass.backends.work import Work, activated_experts, max_rank_load

#: One rank's six one-token decode rows at rung 6, gathered over a group of 8.
ROWS = (RequestShape(1, 900, True),) * 6


def beside_empty(dummies=7):
    """Those rows beside `dummies` idle ranks' empty dummies: the gather's 48
    rows hold only their 6 real tokens."""
    return BatchView(
        ROWS,
        capture_rung=6,
        moe_routed_rows=48,
        moe_tokens=6,
        dp_rank=0,
        group_dummies=dummies,
        empty_dummies=True,
    )


def beside_recorded(dummies=7):
    """Those rows beside `dummies` dummies of a record from before, each a
    scheduled row its group's `moe_tokens` counts."""
    return BatchView(
        ROWS,
        capture_rung=6,
        moe_routed_rows=48,
        moe_tokens=6 + dummies,
        dp_rank=0,
        group_dummies=dummies,
    )


def test_six_real_tokens_beside_seven_empty_dummies_route_six_distinct_tokens():
    assert routing_rows(beside_empty(), 48) == (6, 6)
    # A record's seven one-row dummies: 13 rows route, reaching 7 tokens' experts.
    assert routing_rows(beside_recorded(), 48) == (13, 7)


def test_under_expert_parallelism_the_experts_six_tokens_reach_are_read():
    # EP2, memory-bound: the busiest rank's share of 6 real rows' routes,
    # through the experts 6 tokens reach; MoRI sends this rank's 6 real rows.
    spec = machine(1e18)
    ep2 = Module("experts", "moe", EP2, "fp4", ranks=2, act="fp8", wire=("fp4", "fp8"))
    load, hit = max_rank_load(6, 2, 8, 2), activated_experts(8, 2, 6)
    row = 32 * (0.5 + 2) + 16
    want = Work({"fp8": 2 * load * (64 + 32) * 32}, hit / 2 * 1632 + load / 2 * row)
    sent = 6 * 32 * 2 * (1 - comb(4, 2) / comb(8, 2))
    exchanges = 2e-6 + sent * 0.5 / 2 / LINK + 2e-6 + sent / 2 / LINK

    got = _price([ep2], beside_empty(), spec)["roofline.moe"]
    assert got == pytest.approx(_module(want, spec) + exchanges)


def test_the_op_graph_asks_a_step_at_its_real_rows_beside_empty_dummies():
    asked = _Asked()
    backend = OpGraphBackend(
        SPEC, lambda *s, **_: g(4, 64, 64), kv="bf16", dp=8, price_list=asked
    )

    for view in (beside_empty(), beside_recorded()):
        backend.price(view)

    # The record's seven dummies' rows count as one.
    assert [b[6] for b in asked.bounds] == [6, 7]


def test_a_simulated_rank_states_its_groups_dummies_empty(dp2):  # noqa: F811
    backends = [Recording(), Recording()]
    ranks = [runner(b, dp_size=2, dp_rank=r) for r, b in enumerate(backends)]

    dp2(lambda: ranks[0].forward(decode(40)), ranks[1].dummy_execution)

    busy, idle = (b.views[0] for b in backends)
    assert busy.empty_dummies and idle.empty_dummies
    assert busy.group_dummies == idle.group_dummies == 1
    assert busy.moe_tokens == 1  # the busy rank's row alone
