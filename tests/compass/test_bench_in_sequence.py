# SPDX-License-Identifier: MIT
"""A pass timed in graph order, measured and reported.

`measure ops --in-sequence` times each shape's pass, the target's decode or
prefill or its drafter's decode, after its leaves alone, and stores one point
of the pass: each unit's time alone and in each round, and each kind's
(`bench.ops._passed`). Nothing prices from it: `fit ops` leaves the point out.
"""

from types import SimpleNamespace

import pytest
from test_op_graph import g, pt

from compass.engines.atom.bench.ops import SEQUENCED, _chunks, _passed, _sequence
from compass.pricing.op.capture import decode, prefill
from compass.pricing.op.exchange import signature
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import IN_SEQUENCE

GEMM = "aiter.gemm_a16w16.default"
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
FIRST, SECOND, SIDE = (signature(x) for x in (g(2, 64, 64), g(2, 32, 64), g(2, 16, 64)))
ALONE = {FIRST: 10.0, signature(MOE): 50.0, SECOND: 10.0, SIDE: 20.0}


def records():
    """The points of the pass's leaves alone, the collective refused."""
    got = [
        {"leaf": s, "op": MOE["op"] if s == signature(MOE) else GEMM, "cold_ns": ns}
        for s, ns in ALONE.items()
    ]
    return got + [
        {
            "leaf": signature(COLLECTIVE),
            "op": COLLECTIVE["op"],
            "refused": "a collective",
        }
    ]


def stub(rounds, whole):
    """A stub that kept every leaf's copies and times a pass as `rounds` and
    `whole`, recording what it was asked."""
    asked = []

    def in_sequence(units, plan):
        asked.append((units, plan))
        return rounds, whole

    return SimpleNamespace(kept=dict.fromkeys(ALONE), in_sequence=in_sequence), asked


def test_a_pass_in_sequence_splits_a_par_over_its_longest_branch_alone():
    timer, asked = stub(
        [[12.0, 90.0, 11.0, 13.0], [14.0, 84.0, 11.0, 13.0]], [126.0, 122.0]
    )

    point = _passed(timer, "decode B=2", 8192, _sequence(REGION), records(), "draft")

    # The collective, refused alone, is left out; the GEMM runs three times;
    # the drafter's pass is timed whole, after all the units before each.
    moe = signature(MOE)
    timed = [(FIRST, 0), [[(moe, 0), (SECOND, 0)], [(SIDE, 0)]], (FIRST, 1), (FIRST, 2)]
    assert asked == [(timed, None)]
    # The region's 90 and 84 ns split 50:10 over its longer branch; the
    # shorter branch's GEMM is not the pass's.
    assert point["kinds"] == {
        f"op.{GEMM}": {"alone_ns": 40.0, "sequence_ns": [51.0, 52.0]},
        f"op.{MOE['op']}": {"alone_ns": 50.0, "sequence_ns": [75.0, 70.0]},
    }
    assert point["regions"] == {
        f"op.{GEMM}": {"alone_ns": 10.0, "sequence_ns": [15.0, 14.0]},
        f"op.{MOE['op']}": {"alone_ns": 50.0, "sequence_ns": [75.0, 70.0]},
    }
    # Each unit: its kind and ns alone, a region as none, then each round's.
    assert point["sequence"] == [
        [GEMM, 10.0, 12.0, 14.0],
        [None, None, 90.0, 84.0],
        [GEMM, 10.0, 11.0, 11.0],
        [GEMM, 10.0, 13.0, 13.0],
    ]
    assert (point["op"], point["part"], point["units"]) == (IN_SEQUENCE, "draft", 4)
    assert point["pass_ns"] == [126.0, 122.0]


@pytest.mark.parametrize("shape", [decode(2), prefill(512, 1)])
def test_a_target_s_pass_is_timed_by_chunk_and_names_its_part(shape):
    timer, asked = stub([[12.0, 90.0, 11.0, 13.0]], [130.0])

    point = _passed(timer, shape, 8192, _sequence(REGION), records(), "target")

    # A prefill's long kernels take its own chunks, rounds and replays.
    assert [plan for _, plan in asked] == [SEQUENCED[shape.phase]]
    assert (point["part"], point["pass_ns"]) == ("target", [130.0])
    # Its key names its part, so a drafter's pass of the same units is another.
    drafted = _passed(timer, shape, 8192, _sequence(REGION), records(), "draft")
    assert point["leaf"] != drafted["leaf"]


def test_a_unit_in_a_chunk_is_timed_after_the_chunk_before_it():
    units = list(range(5))

    assert _chunks(units, 2) == [([], [0, 1]), ([0, 1], [2, 3]), ([2, 3], [4])]
    assert _chunks(units) == [([], units)]


def test_fit_ops_leaves_a_pass_timed_in_graph_order_out():
    alone = [
        pt(g(2, 64, 64), f"decode B={b}", ns, c)
        for b, ns in ((1, 10), (4, 20))
        for c in (100, 1000)
    ]
    timer, _ = stub([[12.0, 90.0, 11.0, 13.0]], [130.0])
    point = _passed(timer, decode(2), 8192, _sequence(REGION), records(), "target")

    assert fit_ops.fit([*alone, point]) == fit_ops.fit(alone)
