# SPDX-License-Identifier: MIT
"""A target's pass timed in graph order, and its decode terms priced so.

`measure ops --in-sequence` without `--drafter` times the target's pass at
each decode rung or prefill alone and in graph order, in chunks, and stores
one point of the pass by kind, naming its part (`bench.ops._passed`). `fit
ops` keeps each kind's in-sequence over alone ratio by a decode's rung apart
from a drafter's, and a run built over that price list prices each listed
target term of a decode at its kind's ratio at the rung of the target's
graph (`op_graph.OpGraphBackend`). DeepSeek-V4.1-Flash's small target decode
kinds run 1.55 to 2.38 times their points alone at c8 (#5608).
"""

from types import SimpleNamespace

import pytest
from test_op_graph import by_name, listed
from test_op_graph_block_drafter_width import GEMM, step
from test_op_graph_drafter_in_sequence import (
    COLLECTIVE,
    MOE,
    REGION,
    ROWS,
    RUNG,
    passed,
    points,
    run,
)

from compass.engines.atom.bench.ops import (
    SEQUENCED,
    _chunks,
    _passed,
    _sequence,
    signature,
)
from compass.engines.atom.capture.forward import decode, prefill
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.op.fit import ops as fit_ops


def target(width, **kw):
    """`passed`'s point of the target's decode pass at `width`, each kind one
    unit outside the pass's regions."""
    point = passed(width, **kw)
    units = [
        [kind.removeprefix("op."), k["alone_ns"], *k["sequence_ns"]]
        for kind, k in point["kinds"].items()
    ]
    return point | {"part": "target", "sequence": units, "regions": {}}


def test_a_target_decode_prices_its_listed_terms_at_their_ratio_in_sequence():
    alone = by_name(run(listed(*points())).price(step(ROWS, RUNG)))

    cost = run(listed(*points(target(RUNG)))).price(step(ROWS, RUNG))

    # The target's GEMM at the median 1200 ns over 1000 alone; every draft
    # term as priced alone.
    gemm = f"op.{GEMM}.price_list"
    assert by_name(cost) == alone | {gemm: pytest.approx(1.2 * alone[gemm])}
    [term] = [t for t in cost.terms if t.name == gemm]
    assert term.provenance.detail.endswith("1.2000 times in sequence")


def test_a_target_and_its_drafter_each_price_at_their_own_ratio():
    alone = by_name(run(listed(*points())).price(step(ROWS, RUNG)))

    both = points(passed(RUNG), target(RUNG, gemm=(1500.0,) * 3))
    cost = by_name(run(listed(*both)).price(step(ROWS, RUNG)))

    gemm, draft = f"op.{GEMM}.price_list", f"draft op.{GEMM}.price_list"
    assert cost[gemm] == pytest.approx(1.5 * alone[gemm])
    assert cost[draft] == pytest.approx(1.2 * alone[draft])


def test_a_target_decode_at_a_rung_no_pass_was_timed_at_refuses():
    backend = run(listed(*points(target(8))))

    with pytest.raises(
        CostRefused, match=r"target's decode pass in sequence at widths \[8\]"
    ):
        backend.price(step(ROWS, RUNG))


def test_a_target_s_prefill_is_not_read_in_sequence():
    prefill = BatchView((RequestShape(64, 64, False),), produces_output=True)
    alone = by_name(run(listed(*points())).price(prefill))

    assert by_name(run(listed(*points(target(8)))).price(prefill)) == alone


def test_fit_ops_keeps_a_target_s_ratios_apart_from_its_drafter_s():
    prefill_pass = target(RUNG) | {"shape": "prefill T=512 B=1"}
    params = fit_ops.fit(
        points(passed(RUNG), target(RUNG, gemm=(1500.0,) * 3), prefill_pass)
    )

    # A prefill's pass is no decode rung's.
    assert params["in_sequence"] == {str(RUNG): {f"op.{GEMM}": 1.2}}
    assert params["target_in_sequence"] == {str(RUNG): {f"op.{GEMM}": 1.5}}


def test_a_target_s_ratios_leave_out_its_regions_and_the_unit_after_each_join():
    # A GEMM, a region whose longest branch runs the MoE, the add the join
    # holds up, the MoE once outside the region, and an add of its own.
    units = [
        [GEMM, 10.0, 12.0, 12.0],
        [None, None, 90.0, 84.0],
        ["aten.add.Tensor", 2.0, 9.0, 9.0],
        [MOE["op"], 50.0, 60.0, 60.0],
        ["aten.add.Tensor", 2.0, 3.0, 3.0],
    ]
    regions = {f"op.{MOE['op']}": {"alone_ns": 50.0, "sequence_ns": [90.0, 84.0]}}
    point = target(RUNG) | {"sequence": units, "regions": regions}

    params = fit_ops.fit(points(point))

    # The add after the join holds its wait, which the list's par.sync prices;
    # the MoE keeps its price, region or not.
    assert params["target_in_sequence"] == {
        str(RUNG): {f"op.{GEMM}": 1.2, "op.aten.add.Tensor": 1.5}
    }
    # Over the whole pass, as `passed` states its GEMMs.
    assert params["target_in_sequence_whole"] == {str(RUNG): {f"op.{GEMM}": 1.2}}


@pytest.mark.parametrize("shape", [decode(2), prefill(512, 1)])
def test_a_target_s_pass_is_timed_by_chunk_and_names_its_part(shape):
    gemm, moe = signature(REGION["seq"][0]), signature(MOE)
    side = signature(REGION["seq"][1]["par"][1])
    second = signature(REGION["seq"][1]["par"][0]["seq"][1])
    alone = {gemm: 10.0, moe: 50.0, second: 10.0, side: 20.0}
    records = [{"leaf": s, "op": GEMM, "cold_ns": ns} for s, ns in alone.items()]
    records.append({"leaf": signature(COLLECTIVE), "op": "x", "refused": "alone"})
    asked = []

    def in_sequence(units, plan):
        asked.append(plan)
        return [[12.0, 90.0, 11.0, 13.0]], [130.0]

    stub = SimpleNamespace(kept=dict.fromkeys(alone), in_sequence=in_sequence)

    point = _passed(stub, shape, 8192, _sequence(REGION), records, "target")

    # A prefill's long kernels take its own chunks, rounds and replays.
    assert asked == [SEQUENCED[shape.phase]]
    assert (point["part"], point["pass_ns"]) == ("target", [130.0])
    # Its key names its part, so a drafter's pass of the same units is another.
    drafted = _passed(stub, shape, 8192, _sequence(REGION), records, "draft")
    assert point["leaf"] != drafted["leaf"]


def test_a_unit_in_a_chunk_is_timed_after_the_chunk_before_it():
    units = list(range(5))

    assert _chunks(units, 2) == [([], [0, 1]), ([0, 1], [2, 3]), ([2, 3], [4])]
    assert _chunks(units) == [([], units)]


def test_a_pass_is_timed_in_sequence_on_every_rank_of_the_layout(monkeypatch):
    from compass.engines.atom.bench import ops, ranks

    seen = {}

    def launch(fn, config, *args):
        seen["fn"], seen["args"] = fn, args
        return [[{"shape": "decode B=4", "op": "x", "cold_ns": ns}] for ns in (1, 2)]

    monkeypatch.setattr(ranks, "launch", launch)
    passes = {"decode B=4": {"region": {"seq": []}, "part": "target"}}

    got = ranks.measure("config", ["todo"], 256, 4, passes)

    # Every rank times the pass, its collectives live beside its peers'.
    assert (seen["fn"].func, seen["fn"].keywords) == (ops.measure, {"passes": passes})
    assert seen["args"] == (["todo"], 256)
    assert got[0]["rank_cold_ns"] == [1, 2]
