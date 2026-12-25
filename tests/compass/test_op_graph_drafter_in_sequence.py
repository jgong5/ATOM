# SPDX-License-Identifier: MIT
"""A drafter's decode pass timed in graph order, and its terms priced so.

`measure ops --drafter --in-sequence` times a drafter's decode pass at each
width alone and in graph order, and stores one point of the pass by kind
(`bench.ops._passed`). `fit ops` keeps each kind's in-sequence over alone
ratio by the pass's width, and a run built over that price list prices each
listed draft term of a decode at its kind's ratio at the width of the
drafter's graph (`op_graph.OpGraphBackend`). DeepSeek-V4.1-Flash's DSpark
drafter runs its decode pass 1.09 to 1.17 times its leaves alone (#5676).
"""

from types import SimpleNamespace

import pytest
from test_op_graph import by_name, g, listed, pt
from test_op_graph_block_drafter_width import (
    GATING,
    GEMM,
    anchors,
    commit,
    drafter,
    step,
)
from test_work import SPEC

from compass.engines.atom.bench.ops import _passed, _sequence, signature
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.op import op_graph
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import IN_SEQUENCE

#: DSpark5's decode of 9 rows replayed at rung 16, its block at the rung.
ROWS, RUNG = 9, 16
#: The target's own GEMM, a family apart from the drafter's by its N.
TARGET = g(RUNG, 128, 64)


def points(*passes):
    """The points `measure ops` stores for a decode at `RUNG`: the drafter's
    block's leaves at the rung, its anchors and commit at its rows, each at
    1 to 4 ns, the target's GEMM at 5, at two contexts they do not move with;
    and `passes`."""
    block, own = drafter(RUNG, RUNG)["seq"][1:5], [anchors(ROWS, RUNG), commit(ROWS)]
    at = [(op, f"decode B={RUNG}", ns) for ns, op in enumerate(block, start=1)]
    at += [(op, f"decode T={ROWS} B={RUNG}", ns) for ns, op in enumerate(own, 1)]
    at += [(TARGET, f"decode B={RUNG}", 5)]
    return [pt(op, s, ns, c) for op, s, ns in at for c in (100, 1000)] + [*passes]


def passed(width, gemm=(1100.0, 1200.0, 1300.0), gating=0.0):
    """An in-sequence point of the drafter's decode pass at `width`: its GEMMs
    1000 ns alone and `gemm` in sequence, its MoE gating `gating` alone."""
    kinds = {
        f"op.{GEMM}": {"alone_ns": 1000.0, "sequence_ns": list(gemm)},
        f"op.{GATING}": {"alone_ns": gating, "sequence_ns": [40.0] * 3},
    }
    return {
        "shape": f"decode B={width}",
        "context": 8192,
        "op": IN_SEQUENCE,
        "leaf": '{"op": "compass.in_sequence"}',
        "kinds": kinds,
    }


def run(price_list):
    """The op-level backend a DSpark5 run builds over `price_list`
    (`op_graph.build`), the drafter's graph at a decode `drafter`'s, its
    target's one GEMM."""
    graphs = {True: drafter(ROWS, RUNG), False: {"seq": [TARGET]}}
    deployment = SimpleNamespace(
        machine=SPEC,
        graphs=lambda *_, draft=False, **__: graphs.get(draft, {"seq": []}),
        tp=1,
        ep=1,
        dp=1,
        kv="bf16",
        padded=True,
        split_send_recv=False,
        price_list=price_list,
        drafts=5,
        block_drafter=True,
        reach=None,
    )
    return op_graph.build(None, deployment)


def test_a_drafter_decode_prices_its_listed_terms_at_their_ratio_in_sequence():
    alone = by_name(run(listed(*points())).price(step(ROWS, RUNG)))

    cost = run(listed(*points(passed(RUNG)))).price(step(ROWS, RUNG))

    # The drafter's GEMMs at the median 1200 ns over 1000 alone; its gating,
    # of no time alone, its anchors and the target's GEMM as priced alone.
    gemm = f"draft op.{GEMM}.price_list"
    assert by_name(cost) == alone | {gemm: pytest.approx(1.2 * alone[gemm])}
    assert alone[f"op.{GEMM}.price_list"] == pytest.approx(5e-9)
    [term] = [t for t in cost.draft_terms if t.name == gemm]
    assert term.provenance.detail.endswith("1.2000 times in sequence")


def test_a_drafter_decode_at_a_width_no_pass_was_timed_at_refuses():
    backend = run(listed(*points(passed(8))))

    with pytest.raises(CostRefused, match=r"widths \[8\], not at its graph's 16"):
        backend.price(step(ROWS, RUNG))


def test_a_drafter_s_prefill_is_not_read_in_sequence():
    prefill = BatchView((RequestShape(64, 64, False),), produces_output=True)
    alone = by_name(run(listed(*points())).price(prefill))

    assert by_name(run(listed(*points(passed(8)))).price(prefill)) == alone


def test_fit_ops_refuses_two_passes_at_one_width():
    with pytest.raises(ValueError, match="two in-sequence points"):
        fit_ops.fit(points(passed(RUNG), passed(RUNG)))


#: A decode pass's region: a GEMM, a two-stream MoE region whose first branch
#: runs longer alone, the GEMM twice more, then a collective that refuses on
#: one rank.
MOE = g(2, 512, 64) | {"op": "aiter.fused_moe_.default"}
COLLECTIVE = g(2, 8, 8) | {"op": "atom.model_ops.moe:all_gatherv"}
REGION = {
    "seq": [
        g(2, 64, 64),
        {"par": [{"seq": [MOE, g(2, 32, 64)]}, g(2, 16, 64)], "join": "max"},
        {"repeat": g(2, 64, 64), "count": 2, "index": "l", "start": 0, "step": 1},
        COLLECTIVE,
    ]
}


def test_a_pass_in_sequence_splits_a_par_over_its_longest_branch_alone():
    first, moe, second, side = map(
        signature, (g(2, 64, 64), MOE, g(2, 32, 64), g(2, 16, 64))
    )
    alone = {first: 10.0, moe: 50.0, second: 10.0, side: 20.0}
    records = [
        {"leaf": s, "op": GEMM if s != moe else MOE["op"], "cold_ns": ns}
        for s, ns in alone.items()
    ]
    records.append(
        {"leaf": signature(COLLECTIVE), "op": COLLECTIVE["op"]}
        | {"refused": "a collective"}
    )
    asked = []

    def in_sequence(units, chunk):
        asked.append((units, chunk))
        return [[12.0, 90.0, 11.0, 13.0], [14.0, 84.0, 11.0, 13.0]], [126.0, 122.0]

    stub = SimpleNamespace(kept=dict.fromkeys(alone), in_sequence=in_sequence)
    units = _sequence(REGION)

    point = _passed(stub, "decode B=2", 8192, units, records, "draft")

    # The collective, refused alone, is left out; the GEMM runs three times;
    # the drafter's pass is timed whole, after all the units before each.
    timed = [(first, 0), [[(moe, 0), (second, 0)], [(side, 0)]], (first, 1), (first, 2)]
    assert asked == [(timed, None)]
    # The region's 90 and 84 ns split 50:10 over its longer branch; the
    # shorter branch's GEMM is not the pass's.
    assert point["kinds"] == {
        f"op.{GEMM}": {"alone_ns": 40.0, "sequence_ns": [51.0, 52.0]},
        f"op.{MOE['op']}": {"alone_ns": 50.0, "sequence_ns": [75.0, 70.0]},
    }
    assert fit_ops.in_sequence([point]) == {
        "2": {f"op.{GEMM}": 51.5 / 40, f"op.{MOE['op']}": 72.5 / 50}
    }
    # The region's part alone; the pass whole each round.
    assert point["regions"] == {
        f"op.{GEMM}": {"alone_ns": 10.0, "sequence_ns": [15.0, 14.0]},
        f"op.{MOE['op']}": {"alone_ns": 50.0, "sequence_ns": [75.0, 70.0]},
    }
    assert (point["part"], point["pass_ns"]) == ("draft", [126.0, 122.0])
