# SPDX-License-Identifier: MIT
"""The step bench's MoE routing under expert parallelism: each layer of the
forward context keeps its own routing function, and the top-k ids it returns
are replaced by a uniform draw, the same on every pass and on every rank.

A layer is the attributes `route_uniformly` reads of ATOM's `FusedMoE`, its
own routing function a stand-in called as `FusedMoE.select_experts` calls one.

The op bench's draw at a reach table: within a pool of each rank's experts
sized so the rows reach the table's live share of uniform's experts per rank.
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from compass.engines.atom.bench import routing
from compass.pricing.op import exchange

EXPERTS, K = 16, 2


class _Route:
    """A layer's own routing: every real row to experts 0 to k - 1, rows from
    `valid` on to no expert (-1), and past top-k `shared` columns of id 99, as
    ATOM's buffer holds fused shared experts; each call counted."""

    def __init__(self, valid=None, shared=0):
        self.valid, self.shared, self.calls = valid, shared, 0

    def __call__(self, hidden_states, gating_output, topk, renormalize):
        self.calls += 1
        rows = gating_output.shape[0]
        ids = torch.arange(topk, dtype=torch.int32).repeat(rows, 1)
        ids[rows if self.valid is None else self.valid :] = -1
        shared = torch.full((rows, self.shared), 99, dtype=torch.int32)
        weights = torch.rand(rows, topk)
        self.weights = weights
        return weights, torch.cat([ids, shared], 1)


def _layer(route=None, experts=EXPERTS, k=K):
    return SimpleNamespace(
        expert_layout=SimpleNamespace(num_routed=experts),
        top_k=k,
        custom_routing_function=route if route is not None else _Route(),
    )


def _routed(layer, rows, k=K):
    """The weights and ids `layer` routes `rows` tokens to."""
    return layer.custom_routing_function(
        hidden_states=torch.zeros(rows, 4),
        gating_output=torch.zeros(rows, EXPERTS),
        topk=k,
        renormalize=True,
    )


def _context():
    """A forward context of two MoE layers and an attention layer."""
    return {
        "model.layers.0.mlp.experts": _layer(),
        "model.layers.0.self_attn.attn": SimpleNamespace(kv_cache=None),
        "model.layers.1.mlp.experts": _layer(),
    }


def test_each_layer_routes_each_token_to_distinct_drawn_experts_on_every_pass():
    context = _context()
    own = {n: getattr(m, "custom_routing_function", None) for n, m in context.items()}
    assert routing.route_uniformly(context, 64, "cpu") == 2

    drawn = {}
    for name in ("model.layers.0.mlp.experts", "model.layers.1.mlp.experts"):
        layer = context[name]
        weights, ids = _routed(layer, 8)
        assert torch.equal(weights, own[name].weights)  # the layer's own weights
        assert ids.dtype == torch.int32 and ids.shape == (8, K)
        assert all(len(set(row)) == K for row in ids.tolist())
        assert 0 <= ids.min() and ids.max() < EXPERTS
        # The same ids on every pass, a shorter pass the leading rows.
        assert torch.equal(_routed(layer, 8)[1], ids)
        assert torch.equal(_routed(layer, 3)[1], ids[:3])
        assert own[name].calls == 3
        drawn[name] = ids
    assert not torch.equal(*drawn.values())  # each layer draws its own
    assert context["model.layers.0.self_attn.attn"].kv_cache is None


def test_every_rank_draws_the_same_ids():
    ranks = [_context(), _context()]
    for context in ranks:
        routing.route_uniformly(context, 64, "cpu")

    for name in ("model.layers.0.mlp.experts", "model.layers.1.mlp.experts"):
        a, b = (_routed(context[name], 64)[1] for context in ranks)
        assert torch.equal(a, b)


def test_a_row_routed_to_no_expert_stays_so_and_shared_columns_are_kept():
    layer = _layer(_Route(valid=5, shared=1))
    routing.route_uniformly({"experts": layer}, 64, "cpu")

    _, ids = _routed(layer, 8)

    assert (ids[:5, :K] >= 0).all() and (ids[5:, :K] == -1).all()
    assert (ids[:, K] == 99).all()


def test_the_draw_is_independent_and_uniform_over_the_routed_experts():
    """V4.1-Flash's 384 experts, top-6. Counts over the experts follow
    chi-squared at 383 degrees of freedom, mean 383 and spread 27.7: a draw
    that favours experts lands above the band, one that deals them out in
    turn, as a balanced router does, below it."""
    experts, k, rows = 384, 6, 4096
    ids = routing.uniform_ids(rows, experts, k, 0, "cpu")

    assert all(len(set(row)) == k for row in ids.tolist())
    counts = torch.bincount(ids.flatten(), minlength=experts).double()
    mean = rows * k / experts
    chi2 = float(((counts - mean) ** 2 / mean).sum())
    assert 383 - 6 * 27.7 < chi2 < 383 + 6 * 27.7
    assert torch.equal(routing.uniform_ids(rows, experts, k, 0, "cpu"), ids)
    assert not torch.equal(routing.uniform_ids(rows, experts, k, 1, "cpu"), ids)


def test_a_layer_with_no_routing_function_of_its_own_refuses_naming_it():
    layer = _layer()
    layer.custom_routing_function = None

    with pytest.raises(ValueError, match="model.layers.3.mlp.experts routes with no"):
        routing.route_uniformly({"model.layers.3.mlp.experts": layer}, 64, "cpu")


def test_a_pass_of_more_rows_than_the_draw_holds_refuses():
    layer = _layer()
    routing.route_uniformly({"experts": layer}, 8, "cpu")

    with pytest.raises(ValueError, match="a pass routes 9 rows, and the bench drew 8"):
        _routed(layer, 9)


#: DeepSeek-V4-Pro DPA8-EP8's reach table, as `measure ops --reach` reads it.
TABLE = Path(__file__).resolve().parents[2] / (
    "scripts/compass/reach/deepseek-v4-pro-dpa8-ep8.json"
)


def _per_rank(ids, experts, ranks):
    """The experts `ids` reach on each of `ranks` ranks, each holding
    `experts // ranks` in order."""
    local = experts // ranks
    return [len(ids[ids // local == r].unique()) for r in range(ranks)]


@pytest.mark.parametrize("rows", [16, 64])
def test_a_table_s_draw_reaches_its_bin_s_share_of_uniform_s_experts(rows):
    """V4-Pro's 384 experts over 8 ranks, top-6: over 256 copies, the experts
    a rank's routes reach, on mean, within 3% of the bin's live share of what
    uniform draws of the same rows reach."""
    reach = routing.Reach(TABLE.read_text())
    copies, (experts, k, ep) = 256, (384, 6, 8)
    [ratio] = [r for lo, hi, r in reach.routings[384, 6][0] if lo <= rows <= hi]

    drawn, uniform = [], []
    for seed in range(copies):
        ids, how = reach.draw(rows, rows, seed, "cpu", (384, 6))
        assert all(len(set(row)) == k for row in ids.tolist())
        # every copy draws within a pool of `pool` experts on each rank
        assert max(_per_rank(ids, experts, ep)) <= how["pool"] < experts // ep
        drawn += _per_rank(ids, experts, ep)
        uniform += _per_rank(routing.uniform_ids(rows, experts, k, seed, "cpu"), 384, 8)

    target = ratio * sum(uniform) / len(uniform)
    assert abs(sum(drawn) / len(drawn) / target - 1) < 0.03


def test_pooled_ids_are_seeded_and_draw_a_pool_per_copy():
    a, b = (routing.pooled_ids(64, 16, 2, 4, 2, seed, "cpu") for seed in (0, 1))

    assert torch.equal(routing.pooled_ids(64, 16, 2, 4, 2, 0, "cpu"), a)
    assert _per_rank(a, 16, 4) == [2] * 4
    assert not torch.equal(a.unique(), b.unique())


def test_a_table_refuses_another_run_naming_each_difference_and_overlapping_bins():
    table = json.loads(TABLE.read_text())
    reach = routing.Reach(TABLE.read_text())
    run = {name: table[name] for name in routing.STATED}

    reach.check([(384, 6)], [], **run)
    with pytest.raises(ValueError, match="ep 8, the run 4; drafts 0, the run 1$"):
        reach.check([(384, 6)], [], **run | {"drafts": 1, "ep": 4})
    with pytest.raises(ValueError, match=r"routing \(384, 6\), which the run's MoE"):
        reach.check([(384, 8)], [], **run)
    with pytest.raises(ValueError, match="no bin of the reach table holds 4 rows"):
        reach.draw(4, 4, 0, "cpu", (384, 6))
    overlap = table | {"bins": table["bins"] + [table["bins"][0]]}
    with pytest.raises(ValueError, match="bins overlap at 1 rows"):
        routing.Reach(json.dumps(overlap))


#: A table in the routings form, as DeepSeek-V4.1's DPA4 states one with
#: expert parallelism off: the target's routing, drawn uniformly at rung 32,
#: and its drafter's, each with its decode bins of real rows.
ROUTINGS = {
    "model": "sha256:0",
    "ep": 1,
    "drafts": 5,
    "measured": {"command": "", "scripts": {}, "captures": []},
    "routings": [
        {
            "experts": 384,
            "top_k": 6,
            "decode": [
                {"rows": [6, 47], "live": 0.4, "uniform": 1.0, "steps": 9},
                {"rows": [48, 768], "live": 0.537, "uniform": 1.0, "steps": 9},
            ],
            "uniform": [32],
        },
        {
            "experts": 128,
            "top_k": 3,
            "decode": [{"rows": [5, 640], "live": 0.392, "uniform": 1.0, "steps": 9}],
        },
    ],
}
V41 = {"model": "sha256:0", "ep": 1, "drafts": 5}
#: One bin of 5 to 9 rows, twice.
TWICE = [{"rows": [5, 9], "live": 1.0, "uniform": 2.0, "steps": 1}] * 2


def test_a_routings_table_states_each_routing_s_bins_and_uniform_rungs():
    reach = routing.Reach(json.dumps(ROUTINGS))

    assert reach.routings == {
        (384, 6): ([(6, 47, 0.4), (48, 768, 0.537)], {32}),
        (128, 3): ([(5, 640, 0.392)], set()),
    }
    assert reach.routing_of(6) == (384, 6) and reach.routing_of(3) == (128, 3)
    assert reach.routing_of(8) is None
    assert reach.draws((384, 6), 8) and not reach.draws((384, 6), 32)
    assert reach.draws((128, 3), 32) and not reach.draws((256, 8), 8)
    reach.check([(384, 6)], [(128, 3)], **V41)


def test_the_single_routing_form_keeps_its_text_s_digest_the_key_its_points_hold():
    text = TABLE.read_text()
    reach = routing.Reach(text)

    # the sha256 of the text, as the table's points were keyed before routings
    assert reach.digest == "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    assert reach.digest == exchange.table_digest(text)
    [(experts, k)] = reach.routings
    assert (experts, k) == (384, 6) and reach.routings[384, 6][1] == set()
    assert reach.draws((384, 6), 64)


@pytest.mark.parametrize(
    "table, told",
    [
        (
            ROUTINGS | {"experts": 384, "top_k": 6, "bins": []},
            "holds routings and experts, top_k, bins at its top",
        ),
        (
            ROUTINGS | {"routings": [ROUTINGS["routings"][0] | {"prefill": []}]},
            r"routing \(384, 6\) holds prefill: a routing holds experts, top_k, decode",
        ),
        (
            ROUTINGS | {"routings": [ROUTINGS["routings"][1] | {"decode": TWICE}]},
            r"bins overlap at 5 rows, in its routing \(128, 3\)",
        ),
    ],
)
def test_a_table_of_both_forms_a_key_past_a_routing_s_or_overlapping_bins_refuses(
    table, told
):
    with pytest.raises(ValueError, match=told):
        routing.Reach(json.dumps(table))


@pytest.mark.parametrize(
    "target, drafter, told",
    [
        # a routing the run's MoE layers do not take
        ([(384, 6)], [(256, 3)], r"states the routing \(128, 3\), which the run's"),
        # one both the target's and the drafter's take
        ([(384, 6), (128, 3)], [(128, 3)], r"\(128, 3\), which both the target's"),
        # the two routing one top-k a leaf's routing is told by
        ([(384, 6)], [(128, 3), (96, 6)], "both route top-6"),
    ],
)
def test_a_table_refuses_a_routing_the_run_lacks_or_one_both_sides_take(
    target, drafter, told
):
    reach = routing.Reach(json.dumps(ROUTINGS))

    with pytest.raises(ValueError, match=told):
        reach.check(target, drafter, **V41)


def test_a_table_leaving_a_routing_out_reads_and_draws_it_nowhere():
    target_only = ROUTINGS | {"routings": ROUTINGS["routings"][:1]}
    reach = routing.Reach(json.dumps(target_only))

    reach.check([(384, 6)], [(128, 3)], **V41)
    assert reach.routing_of(3) is None and not reach.draws((128, 3), 8)


def test_a_draw_with_expert_parallelism_off_holds_one_pool_of_the_layer_s_experts():
    """c128's rung 8 at W = 1: 126 real routed rows of the 192 its MoE
    gathers, top-6 of 384 at share 0.537, a pool of 180; and the drafter's 105
    real rows of its pass's 160, top-3 of 128 at share 0.392, a pool of 46."""
    reach = routing.Reach(json.dumps(ROUTINGS))

    ids, how = reach.draw(192, 126, 0, "cpu", (384, 6))
    target = 0.537 * routing.reach(384, 126 * 6)
    assert how == {"bin": [48, 768], "pool": 180, "target": target, "ep": 1}
    assert len(ids.unique()) <= 180
    assert all(len(set(row)) == 6 for row in ids.tolist())

    ids, how = reach.draw(160, 105, 0, "cpu", (128, 3))
    assert (how["bin"], how["pool"]) == ([5, 640], 46)
    assert len(ids.unique()) <= 46 and int(ids.max()) < 128
    with pytest.raises(ValueError, match=r"holds 700 rows, in its routing \(128, 3\)"):
        reach.draw(700, 700, 0, "cpu", (128, 3))


def test_v41_dpa4_s_table_reads_both_routings_and_draws_target_rung_32_uniformly():
    """DeepSeek-V4.1-Flash DPA4's table, as `measure ops --reach` reads it:
    EP off, five drafts, the target's 384 experts at top-6 and the drafter's
    128 at top-3, each from one request's rows in its pass, and the target's
    rung 32 drawn uniformly."""
    text = (TABLE.parent / "deepseek-v4.1-flash-dpa4.json").read_text()
    reach = routing.Reach(text)
    stated = {n: json.loads(text)[n] for n in routing.STATED}

    reach.check([(384, 6)], [(128, 3)], **stated)
    assert (stated["ep"], stated["drafts"]) == (1, 5)
    assert [reach.routings[r][0][0][0] for r in ((384, 6), (128, 3))] == [6, 5]
    assert reach.routing_of(6) == (384, 6) and reach.routing_of(3) == (128, 3)
    assert not reach.draws((384, 6), 32) and reach.draws((384, 6), 24)
    assert all(reach.draws((128, 3), rung) for rung in (1, 2, 4, 8, 16, 24, 32, 48))
    ids, how = reach.draw(192, 126, 0, "cpu", (384, 6))
    assert how["bin"][0] <= 126 <= how["bin"][1] and len(ids.unique()) <= how["pool"]
