# SPDX-License-Identifier: MIT
"""With a reach table, a decode step's routed experts read the weights of the
share of uniform routing's activated experts that live routing reaches at the
step's rung, as the table states it for their routing, uniform routing's where
it states 1, or at the bin that holds the step's real routed rows, before its
rung's; a decode step's routing or rung the table states no share for is
refused by name, and a table that lists no decode routing or whose bins
overlap; a prefill step reads uniform routing's. A `resource_bound` `Par`'s
roofline sums that work, so under a price list its longest listed branch
stands where the roofline over uniform work would have passed it. A run
file's ``--reach`` reaches the backend `run.op_graph` builds.
"""

import json

import pytest
from test_backend_step_linear import view
from test_drive_runfile import build
from test_op_graph import listed, pt
from test_op_work import I32, leaf, t
from test_op_work_v4 import E8M0, F32, FP4, SPEC, close, experts, moe
from test_run_step_grid import deployment

from atom.compass import run as compass_run
from atom.compass.backends.op_graph import OpGraphBackend
from atom.compass.backends.op_work import live_reach, work
from atom.compass.backends.resolver import CostRefused
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.work import activated_experts, price

FUSED_MOE = "aiter.fused_moe_.default"
#: Live routing over 16 experts at top 2 reaches half of uniform's at rung 8.
TABLE = {"decode": [{"experts": 16, "top_k": 2, "rungs": {"8": 0.5}}]}
EIGHT = [(1, 100, True)] * 8
AT_8 = view(*EIGHT, rung=8)
#: Rung 16's points drawn uniformly: the table states 1 there.
UNIFORM_16 = {"decode": [{"experts": 16, "top_k": 2, "rungs": {"16": 1}}]}
#: One request's rows, at most 6, reach uniform routing's experts; rung 1's
#: other steps half of them.
ONE_REQUEST = {
    "decode": [
        {
            "experts": 16,
            "top_k": 2,
            "rungs": {"1": 0.5},
            "bins": [{"rows": [1, 6], "share": 1}],
        }
    ]
}


def routed(rows, local=256, hidden=4096, inter=1024):
    """aiter's fused MoE at fp4, top 2 of `local` experts, each a gate-up of
    `2 * inter` and a down to `hidden`, with an e8m0 scale per 32 weights."""
    return leaf(
        FUSED_MOE,
        [[rows, hidden]],
        hidden_states=t([rows, hidden]),
        w1=t([local, 2 * inter, hidden // 2], FP4, role="weight"),
        w2=t([local, hidden, inter // 2], FP4, role="weight"),
        w1_scale=t([local * 2 * inter, hidden // 32], E8M0, role="weight"),
        w2_scale=t([local * hidden, inter // 32], E8M0, role="weight"),
        topk_weight=t([rows, 2], F32),
        topk_ids=t([rows, 2], I32),
        quant_type=3,
    )


def test_a_decode_step_s_routed_experts_read_the_live_share_at_its_rung():
    hit = activated_experts(16, 2, 8)

    got = work(moe(8, 16), AT_8, 1, "bf16", reach=live_reach(TABLE))

    close(got, experts(8, 16, hit / 2))


@pytest.mark.parametrize(
    "batch,table",
    [
        (view(*EIGHT, rung=16), UNIFORM_16),
        (view((8, 8, False)), TABLE),
    ],
    ids=["stated-uniform", "prefill"],
)
def test_a_rung_stated_at_1_and_a_prefill_step_read_uniform_routing_s(batch, table):
    uniform = work(moe(8, 16), batch, 1, "bf16")

    close(work(moe(8, 16), batch, 1, "bf16", reach=live_reach(table)), uniform)


@pytest.mark.parametrize(
    "batch,table,named",
    [
        (view(*EIGHT, rung=16), TABLE, "16 experts at top 2 at rung 16"),
        (
            AT_8,
            {"decode": [{"experts": 32, "top_k": 2, "rungs": {"8": 0.5}}]},
            "16 experts at top 2 at rung 8",
        ),
    ],
    ids=["another-rung", "another-routing"],
)
def test_a_decode_step_whose_routing_or_rung_the_table_lacks_is_refused(
    batch, table, named
):
    with pytest.raises(CostRefused) as refused:
        work(moe(8, 16), batch, 1, "bf16", reach=live_reach(table))

    (why,) = refused.value.declined
    assert why.reason.endswith(f"no live share for routing over {named}")


def gathered(real):
    """A rung-1 decode step whose DP group's MoE gathers 24 rows, `real` real."""
    one = (RequestShape(6, 100, True),)
    return BatchView(one, graph_rows=1, moe_routed_rows=24, moe_tokens=real)


@pytest.mark.parametrize("real,share", [(6, 1), (18, 0.5)], ids=["6-rows", "18-rows"])
def test_a_decode_step_s_real_rows_read_their_bin_s_share_before_their_rung_s(
    real, share
):
    hit = activated_experts(16, 2, real)

    got = work(moe(24, 16), gathered(real), 1, "bf16", reach=live_reach(ONE_REQUEST))

    close(got, experts(24, 2 * real, hit * share))


def test_a_table_whose_bins_overlap_is_refused():
    bins = [{"rows": [1, 6], "share": 1}, {"rows": [6, 12], "share": 0.8}]
    table = {"decode": [{"experts": 16, "top_k": 2, "rungs": {}, "bins": bins}]}

    with pytest.raises(ValueError, match="bins overlap at 6 rows"):
        live_reach(table)


def test_a_table_that_lists_no_decode_routing_is_refused():
    other = {"experts": 16, "top_k": 2, "bins": [{"rows": [1, 8], "live": 1}]}

    with pytest.raises(ValueError, match="lists no decode routing"):
        OpGraphBackend(SPEC, lambda *_, **__: None, kv="bf16", reach=other)


def test_a_resource_bound_par_s_roofline_sums_the_live_share():
    table = {"decode": [{"experts": 256, "top_k": 2, "rungs": {"8": 0.25}}]}
    pooled = {"par": [routed(8), routed(8)], "join": "resource_bound"}
    each = work(routed(8), AT_8, 1, "bf16", reach=live_reach(table))
    uniform = work(routed(8), AT_8, 1, "bf16")

    cost = OpGraphBackend(SPEC, lambda *_, **__: pooled, kv="bf16", reach=table)

    assert {t.name: t.seconds for t in cost.price(AT_8).terms} == {
        "par.resource_bound": price(each + each, SPEC)
    }
    assert price(each + each, SPEC) < price(uniform + uniform, SPEC)


def test_under_a_list_the_longest_branch_stands_where_only_uniform_s_roofline_passed():
    table = {"decode": [{"experts": 256, "top_k": 2, "rungs": {"8": 0.25}}]}
    pooled = {"par": [routed(8), routed(8)], "join": "resource_bound"}
    live = work(routed(8), AT_8, 1, "bf16", reach=live_reach(table))
    uniform = work(routed(8), AT_8, 1, "bf16")
    floor, passed = price(live + live, SPEC), price(uniform + uniform, SPEC)
    each = (floor + passed) / 2  # each leaf's list price, between the two floors
    points = [
        pt(routed(b), f"decode B={b}", each * 1e9, c)
        for b in (8, 16)
        for c in (100, 1000)
    ]

    def priced(**reach):
        graphs, prices = (lambda *_, **__: pooled), listed(*points)
        backend = OpGraphBackend(SPEC, graphs, kv="bf16", price_list=prices, **reach)
        return {t.name: t.seconds for t in backend.price(AT_8).terms}

    assert priced() == {"par.resource_bound": passed}
    assert priced(reach=table) == {f"op.{FUSED_MOE}.price_list": pytest.approx(each)}


def test_a_run_file_s_reach_table_reaches_the_op_graph_backend(monkeypatch, tmp_path):
    (tmp_path / "reach.json").write_text(json.dumps(TABLE))
    r = deployment(tmp_path)
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *a, **k: lambda *s, **d: None)

    run = build(tmp_path, "--op-graph", "--reach", str(tmp_path / "reach.json"))

    assert run["reach"] == TABLE
    assert compass_run.op_graph(run, r.config, SPEC).reach == {(16, 2): {8: 0.5}}
