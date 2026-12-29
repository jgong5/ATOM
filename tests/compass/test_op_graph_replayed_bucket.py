# SPDX-License-Identifier: MIT
"""A prefill step whose DP group replays a token graph, as ATOM pads every rank
to the group's bucket (`ForwardMode._pad_to_token_graph`): its recorded part
priced off the bucket's graph at the bucket's bound, the group's real gathered
rows its ``real``; its eager regions, and each leaf both graphs hold alike,
off its own graph at its own bound. A group of differing rows and an eager
step price as before, and a block drafter's draft-KV pass keeps its own graph
and bound. A `resource_bound` whose MoE runs pad rows takes its longest
branch. A record's population lists the bucket's target shape the backend
reads such a step at. Through a fitted price list, such a step's MoE reads its
`--real` points at the bucket's gathered rows, the group's real ones stated,
and a finishing step's decoder tail at the prompts its group finishes."""

import json
import re
from dataclasses import replace

import pytest
from test_op_graph import GEMM, g
from test_op_work import I32, leaf, t
from test_work import SPEC

from compass.cost.cost import CostTerm
from compass.cost.provenance import Method, Provenance
from compass.cost.resolver import CostRefused, CostSource
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom.bench import ops as bench
from compass.pricing.op import op_graph
from compass.pricing.op.capture import population_steps
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import LISTED, MOE, TAIL, OpGraphBackend

ATTN = "aiter._fused_norm_rope_attn_rope_cast_fwd.default"


class _Noted(CostSource):
    """A price list answering each leaf a microsecond a token of its bound's
    T, noting each leaf's op, rows, and its bound's T and ``real``, and by
    its op and rows its bound's G."""

    name = LISTED

    def __init__(self):
        self.asked, self.g = [], {}

    def price(self, request):
        op, bound = request[0], request[1]
        rows = op["out"][0][0]
        self.asked.append((op["op"], rows, bound[1], bound[6]))
        self.g[op["op"], rows] = bound[3]
        why = Provenance(Method.MEASURED)
        return CostTerm(f"op.{op['op']}", bound[1] * 1e-6, why)


def _backend(listed=None, **kwargs):
    """A DP 4 backend over a graph of a GEMM and an attention on the shape's
    tokens and a GEMM on 8 rows at any shape, noting each shape it reads, under
    `listed`, `_Noted` by default."""
    shapes, noted = [], listed or _Noted()

    def graph(phase, tokens, seqs, output, *gathered, **_):
        shapes.append((tokens, *gathered))
        attn = leaf(ATTN, [[tokens, 64]], q=t([tokens, 64]))
        return {"seq": [g(tokens, 64, 64), attn, g(8, 64, 64)]}

    built = OpGraphBackend(SPEC, graph, kv="bf16", dp=4, price_list=noted, **kwargs)
    return built, shapes, noted


def _view(group, tokens=300, gathered=1100):
    return BatchView(
        (RequestShape(tokens, tokens, False),),
        moe_routed_rows=gathered,
        moe_tokens=gathered,
        dp_rank=0,
        group_prefills=True,
        group_rows=group,
        produces_output=False,
    )


def test_a_replayed_step_s_recorded_part_follows_its_bucket_and_its_eager_part_itself():
    backend, shapes, noted = _backend()

    backend.price(_view((512,) * 4))

    # its own graph, at its group's 1100 gathered rows, and the bucket's at G's default
    assert sorted(shapes) == [(300, 1100), (512,)]
    assert sorted(noted.asked) == [
        (ATTN, 300, 300, None),  # an eager region: its own tokens
        (GEMM, 8, 300, None),  # held alike: its own bound
        (GEMM, 512, 512, 1100),  # recorded: the bucket's rows, the real ones stated
    ]
    # the bucket's at G's default, which its gather's rows are; its own at its 1100
    assert noted.g == {(ATTN, 300): 1100, (GEMM, 8): 1100, (GEMM, 512): None}


class _Peaked(_Noted):
    """`_Noted`, a leaf at a bound stating its group's most tokens, as MORI's
    exchange reads them, priced a microsecond a token of those."""

    def price(self, request):
        term, peak = super().price(request), request[1][7]
        return term if peak is None else replace(term, seconds=peak * 1e-6)


def test_a_replayed_graph_s_later_step_prices_its_own_leaves_at_its_own_bound():
    backend, _, _ = _backend(listed=_Peaked())
    for peak in (300, 400):  # the graphs' first steps
        backend.price(replace(_view((512,) * 4), group_max_tokens=peak))

    # a later step at the same graphs, its group's most tokens moved: its own
    # leaves at its own bound, which states them; the bucket's states none
    later = backend.price(replace(_view((512,) * 4), group_max_tokens=450))

    assert {t.name: round(t.seconds * 1e6) for t in later.terms} == {
        f"op.{ATTN}.price_list": 450,
        f"op.{GEMM}.price_list": 450 + 512,
    }


def test_a_replayed_step_s_draft_kv_pass_keeps_its_own_graph_and_bound():
    backend, _, noted = _backend(drafts=1, block=True)

    backend.price(replace(_view((512,) * 4), produces_output=True))

    # the target's recorded GEMM alone reads the bucket; the pass, its own T
    assert [a for a in noted.asked if a[2] == 512] == [(GEMM, 512, 512, 1100)]
    assert {a[2] for a in noted.asked} == {300, 512}


@pytest.mark.parametrize(
    "view",
    [
        _view((300, 250, 512, 38)),  # a group of differing rows: no replay
        _view(None, gathered=None),  # one rank's eager step
        _view((512,) * 4, gathered=2048),  # every rank at its bucket: no pad rows
    ],
)
def test_a_step_with_no_pad_rows_prices_off_its_own_graph_as_before(view):
    backend, shapes, noted = _backend()

    backend.price(view)

    assert len(shapes) == 1 and shapes[0][0] == 300
    assert {(rows, t) for _, rows, t, _ in noted.asked} == {(300, 300), (8, 300)}


def test_a_two_stream_region_whose_moe_runs_pad_rows_reads_no_floor():
    ids = t([2048, 6], "torch.int32")
    moe = leaf(MOE, [[2048, 64]], hidden_states=t([2048, 64]), topk_ids=ids)
    region = {"par": [{"seq": [moe]}, g(8, 64, 64)], "join": "resource_bound"}
    bound = ("prefill", 512, 1, None, 0, 0, 1100, None, (), (512,) * 4, None)

    # the bucket's 2048 rows, 1100 real: its longest branch, padded target too
    assert op_graph._pads(region, bound)
    assert op_graph._pads(region, (bound, bound, bound, (frozenset(), frozenset())))
    # every rank's own 512 rows, and a decode: its floor as before
    assert not op_graph._pads(region, bound[:6] + (None,) + bound[7:])
    assert not op_graph._pads(region, ("decode", *bound[1:]))


def test_a_replayed_step_whose_eager_leaf_pairs_with_none_of_its_own_refuses():
    def graph(phase, tokens, seqs, output, *gathered, **_):
        # the bucket's two streams where its own runs one
        body = [g(tokens, 64, 64), leaf(ATTN, [[tokens, 64]], q=t([tokens, 64]))]
        return {"par": body, "join": "max"} if tokens == 512 else {"seq": body}

    backend = OpGraphBackend(SPEC, graph, kv="bf16", dp=4, price_list=_Noted())

    with pytest.raises(CostRefused, match=re.escape(f"its own: ['{ATTN}']")):
        backend.price(_view((512,) * 4))


def test_a_two_stream_region_merges_branch_by_branch():
    at = {"par": [g(512, 64, 64), leaf(ATTN, [[512, 64]]), g(8, 64, 64)]}
    own = {"par": [g(300, 64, 64), leaf(ATTN, [[300, 64]]), g(8, 64, 64)]}
    mine = set()

    got = op_graph._merged(at | {"join": "max"}, own | {"join": "max"}, mine)

    assert got == {"par": [at["par"][0], *own["par"][1:]], "join": "max"}
    assert mine == {id(own["par"][1]), id(own["par"][2])}


def test_a_record_s_replayed_step_lists_the_bucket_shape_its_target_is_read_at(
    tmp_path,
):
    steps = tmp_path / "steps"
    steps.mkdir()
    (tmp_path / "run.json").write_text("{}")
    (steps / "dp0.engine.json").write_text(json.dumps({"prefill_buckets": [256, 512]}))

    def line(step, tokens, gathered):
        rows = [[tokens, tokens, False]]
        return {"step": step, "is_dummy_run": False, "produces_output": False} | {
            "rows": rows,
            "rung": None,
            "moe_rows": gathered,
        }

    # step 0 replays the bucket of 512 (its largest rank's 300 tokens); step
    # 1's 900 pass the largest bucket and run eagerly
    ranks = [
        [line(0, 300, 400), line(1, 300, 1200)],
        [line(0, 100, 400), line(1, 900, 1200)],
    ]
    for r, lines in enumerate(ranks):
        (steps / f"dp{r}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in lines)
        )

    got = [(str(shape), line["step"]) for shape, line in population_steps([tmp_path])]

    assert [at for at in got if at[0] == "prefill T=512 B=1"] == [
        ("prefill T=512 B=1", 0)
    ] * 2
    assert {at[0] for at in got} == {
        "prefill T=300 B=1 G=400",
        "prefill T=100 B=1 G=400",
        "prefill T=512 B=1",
        "prefill T=300 B=1 G=1200",
        "prefill T=900 B=1 G=1200",
    }
    # the shape the backend reads that step's recorded part at
    backend = _backend()[0]
    view = _view((512, 512), gathered=400)
    assert backend._region(view, bucket=512)[0].startswith("prefill T=512 B=1 ")


#: A GEMM whose roofline passes every price the lists below give it.
WIDE = (16384, 16384)


def _experts(rows):
    """aiter's fused MoE over the `rows` its DP group gathers: 64 experts of
    hidden 4096, top 2, in bf16."""
    return leaf(
        MOE,
        [[rows, 4096]],
        hidden_states=t([rows, 4096]),
        w1=t([64, 2048, 4096], role="weight"),
        w2=t([64, 4096, 1024], role="weight"),
        topk_weight=t([rows, 2], "torch.float32"),
        topk_ids=t([rows, 2], I32),
        quant_type=0,
    )


def _point(op, shape, us):
    """`measure ops`' point of `op` at `shape`, `us` microseconds."""
    point = {"shape": shape, "context": None, "op": op["op"], "cold_ns": us * 1e3}
    return point | {"leaf": bench.signature(op), "kernels": ["k"]}


def _fitted(real=True):
    """A list fitted from the MoE's every-row points, a microsecond a gathered
    row, at G off its default and at the bucket of 256's default; the wide GEMM
    at a microsecond; and with `real`, the MoE's `--real` points at G 512 and
    1024, 100 us and 0.2 us a real row."""
    points = [
        _point(_experts(n), f"prefill T={n // 4} B=1 G={n}", n)
        for n in (256, 512, 1024, 2048)
    ]
    points += [_point(_experts(1024), "prefill T=256 B=1", 1024)]
    points += [_point(g(n, *WIDE), f"prefill T={n} B=1", 1) for n in (200, 256, 300)]
    if real:
        points += [
            _point(_experts(n), f"prefill T={n // 4} B=1 G={n} R={r}", 100 + 0.2 * r)
            for n in (512, 1024)
            for r in (128, 256, n)
        ]
    params = fit_ops.fit(points)
    fit_ops.held_out(params)
    return fit_ops.PriceList(params)


def _listed(region, price_list):
    """A DP 4 backend under `price_list` whose graph at any shape is
    `region(tokens, the rows its MoE gathers)`, G's default four times its
    tokens."""

    def graph(phase, tokens, seqs, output, *gathered, **_):
        return region(tokens, gathered[0] if gathered else 4 * tokens)

    return OpGraphBackend(SPEC, graph, kv="bf16", dp=4, price_list=price_list)


def _paired(tokens, rows):
    """The routed experts on the group's rows beside the wide GEMM on the
    rank's tokens, two streams under one resource bound."""
    experts = {"par": [_experts(rows), g(tokens, *WIDE)], "join": "resource_bound"}
    return {"seq": [experts]}


def _terms(cost):
    return {term.name: term.seconds * 1e6 for term in cost.terms}


def test_a_replayed_step_prices_through_a_fitted_list_at_its_bucket():
    # 200 tokens of a group at the bucket of 256, 300 of its 1024 rows real
    view = _view((256,) * 4, tokens=200, gathered=300)
    moe = f"op.{MOE}.price_list"

    # its MoE's --real points at the bucket's 1024 rows: the longest branch,
    # though the two branches' roofline passes it
    assert _terms(_listed(_paired, _fitted()).price(view)) == {
        moe: pytest.approx(100 + 0.2 * 300)
    }
    # a list holding no --real point: every row, the bucket's at G's default
    assert _terms(_listed(_paired, _fitted(real=False)).price(view)) == {
        moe: pytest.approx(1024)
    }


def test_a_finishing_tail_prices_through_a_fitted_list_at_its_finished_prompts():
    def tail(tokens, rows):  # a finishing prompt's decoder tail, `TAIL` rows a rank
        return {"seq": [_experts(4 * TAIL)]}

    # a group of differing rows, one of its prompts finishing: 128 of 512 real
    view = replace(_view((300, 280, 260, 260)), produces_output=True)
    finishing = _listed(tail, _fitted()).price(replace(view, group_finals=1))

    assert _terms(finishing) == {f"op.{MOE}.price_list": pytest.approx(125.6)}
    # where the step states none, at every row
    assert _terms(_listed(tail, _fitted()).price(view)) != _terms(finishing)
