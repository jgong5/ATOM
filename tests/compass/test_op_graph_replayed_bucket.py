# SPDX-License-Identifier: MIT
"""A prefill step whose DP group replays a token graph, as ATOM pads every rank
to the group's bucket (`ForwardMode._pad_to_token_graph`): its recorded part
priced off the bucket's graph at the bucket's bound, the group's real gathered
rows its ``real``; its eager regions, and each leaf both graphs hold alike,
off its own graph at its own bound. A group of differing rows and an eager
step price as before, and a block drafter's draft-KV pass keeps its own graph
and bound. A `resource_bound` whose MoE runs pad rows takes its longest
branch. A record's population lists the bucket's target shape the backend
reads such a step at."""

import json
from dataclasses import replace

import pytest
from test_op_graph import GEMM, g
from test_op_work import leaf, t
from test_work import SPEC

from compass.cost.cost import CostTerm
from compass.cost.provenance import Method, Provenance
from compass.cost.resolver import CostSource
from compass.cost.shape import BatchView, RequestShape
from compass.pricing.op import op_graph
from compass.pricing.op.capture import population_steps
from compass.pricing.op.fit.ops import MOE
from compass.pricing.op.op_graph import LISTED, OpGraphBackend

ATTN = "aiter._fused_norm_rope_attn_rope_cast_fwd.default"


class _Noted(CostSource):
    """A price list answering each leaf a microsecond a token of its bound's
    T, noting each leaf's op, rows, and its bound's T and ``real``."""

    name = LISTED

    def __init__(self):
        self.asked = []

    def price(self, request):
        op, bound = request[0], request[1]
        rows = op["out"][0][0]
        self.asked.append((op["op"], rows, bound[1], bound[6]))
        why = Provenance(Method.MEASURED)
        return CostTerm(f"op.{op['op']}", bound[1] * 1e-6, why)


def _backend(**kwargs):
    """A DP 4 backend over a graph of a GEMM and an attention on the shape's
    tokens and a GEMM on 8 rows at any shape, noting each shape it reads."""
    shapes, noted = [], _Noted()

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
