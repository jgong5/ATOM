# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's mono decode (ROCm/ATOM #4032) as a step's route.

`features.route` states ATOM's routing from a step's view and a plan
summary: the c32 recipe's D TP8 (48 rows, the draft's 8 blocks) and the c64
recipe's D DEP8 with MegaMoE (48 rows a rank, MegaMoE's MoE from 37 rows, the
draft's 2 blocks a rank). A replayed decode routes by its rung, an eager one by
its rows; a step beside a prefill, a split or a refused width takes the
original path. A recorded plan lends a run its refused widths and refuses a
run routed otherwise (`with_recorded`).
"""

import json

import pytest

from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom import features as mono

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
    return BatchView(rows, graph_rows=rung, **kw)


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
    split = decode(2, micro_batch_tokens=((6,), (6,)))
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


def test_features_state_the_route():
    assert mono.features(None) == dict.fromkeys(mono.FEATURES, 0.0)
    assert mono.features(("mega", None)) == {
        "mono_target": 1.0,
        "mono_mega": 1.0,
        "mono_draft": 0.0,
    }
    assert mono.features(("mono", "mono")) == {
        "mono_target": 1.0,
        "mono_mega": 0.0,
        "mono_draft": 1.0,
    }
    assert mono.features(("std", "std")) == dict.fromkeys(mono.FEATURES, 0.0)


def _recorded(plan, **over):
    """`plan` as a recording runner states it (`parity.mono.recorded_plan`):
    each runner bound, with the widths it held; `over` sets ``<side>__<field>``."""
    out = json.loads(json.dumps(plan))
    out["target"] |= {"on": True, "held": [6, 12]}
    out["draft"] |= {"on": True, "held": [5]}
    for k, v in over.items():
        side, field = k.split("__")
        out[side][field] = v
    return out


def test_a_recorded_plan_lends_its_refused_widths_and_refuses_another_plan():
    taken = mono.with_recorded(DEP8, _recorded(DEP8, target__refused=[42]), "law")
    assert taken["target"]["refused"] == [42]
    assert mono.route(taken, decode(7))[0] == "std"
    assert mono.with_recorded(DEP8, None, "law") is DEP8
    with pytest.raises(ValueError, match=r"target.max_rows: recorded 36, here 48"):
        mono.with_recorded(DEP8, _recorded(DEP8, target__max_rows=36), "law")
    with pytest.raises(ValueError, match=r"draft.max_requests: recorded 8, here 2"):
        mono.with_recorded(DEP8, _recorded(DEP8, draft__max_requests=8), "law")
    with pytest.raises(ValueError, match="mono decode on, and this run's deployment"):
        mono.with_recorded(None, _recorded(DEP8), "law")
    with pytest.raises(ValueError, match="mono decode off on its target, and this run"):
        mono.with_recorded(DEP8, _recorded(DEP8, target__on=False), "law")
    with pytest.raises(ValueError, match="poll_sleep_units: recorded 4, here 16"):
        mono.with_recorded(DEP8, {**_recorded(DEP8), "poll_sleep_units": 4}, "law")
    with pytest.raises(ValueError, match="draft: recorded without a DSpark drafter"):
        mono.with_recorded(DEP8, {**_recorded(DEP8), "draft": None}, "law")
    unbound = mono.with_recorded(DEP8, _recorded(DEP8, draft__on=False), "law")
    assert mono.route(unbound, decode(1)) == ("mono", "std")


def test_a_record_mono_never_bound_holds_a_run_it_does_not_serve():
    """Neither of the record's runners bound, and this run routes no step mono."""
    unbound = _recorded(DEP8, target__on=False, draft__on=False)
    assert mono.with_recorded(None, unbound, "law") is None


def test_a_record_whose_draft_alone_bound_refuses_a_run_that_routes_none():
    """The record's draft blocks ran mono, which a run routing none would not."""
    drafted = _recorded(DEP8, target__on=False)
    assert mono.route(mono.routing_of(drafted), decode(1)) == ("std", "mono")
    with pytest.raises(ValueError, match="mono decode on, and this run's deployment"):
        mono.with_recorded(None, drafted, "law")


def test_the_routing_of_a_recorded_plan_leaves_out_what_a_record_adds():
    routing = mono.routing_of(_recorded(DEP8, draft__on=False))
    assert routing["target"] == DEP8["target"]
    assert routing["draft"] == {**DEP8["draft"], "max_requests": 0}
    unbound = mono.routing_of(_recorded(DEP8, target__on=False))
    assert mono.route(unbound, decode(1))[0] == "std"
