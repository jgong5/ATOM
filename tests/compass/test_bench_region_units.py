# SPDX-License-Identifier: MIT
"""A pass's two-stream regions, each with the unit after its join, measured and reported.

`measure ops --region-units` times, after a pass's leaves alone, each `Par` of
the pass with the unit its join holds up, after the `BEFORE` units before it
(`bench.ops._region_rows`), and stores one point of the pass: by region, that
unit's kind, the ns alone of the region's longest branch and of the unit, and
each round's ns (`bench.ops._region_point`). Nothing prices from it: `fit ops`
leaves the point out.
"""

from types import SimpleNamespace

import pytest
from test_bench_in_sequence import (
    ALONE,
    FIRST,
    GEMM,
    MOE,
    REGION,
    SECOND,
    SIDE,
    records,
)
from test_op_graph import g, pt

from compass.engines.atom.bench import ops
from compass.engines.atom.bench.ops import (
    REGION_ROUNDS,
    _passed,
    _region_point,
    _region_rows,
    _sequence,
)
from compass.pricing.op.capture import decode
from compass.pricing.op.exchange import signature
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import REGION_UNITS


def kinded(ns):
    """`alone` as `_alone` states it: each leaf's op and ns."""
    return {s: ("m" if s == "m" else GEMM, x) for s, x in ns.items()}


def test_a_region_is_timed_with_the_unit_its_join_holds_up_after_those_before():
    alone = kinded({"a": 10.0, "m": 50.0, "s": 20.0, "b": 5.0})
    region = [[("m", 0)], [("s", 0)]]
    timed = [("a", 0), region, ("b", 0), ("a", 1), region]
    asked = []

    def total(units):
        asked.append(units)
        # in sequence each unit takes 1 ns past its time alone, a region its
        # longer branch's and 30 ns
        return sum(alone[u[0]][1] + 1 if isinstance(u, tuple) else 80.0 for u in units)

    rows = _region_rows(timed, alone, total)

    # The first region with the GEMM after its join: 80 + 6 ns a round; the
    # last ends the pass, so it is timed alone after the units before it.
    assert rows == [
        [GEMM, 50.0, 5.0, *[86.0] * REGION_ROUNDS],
        [None, 50.0, 0.0, *[80.0] * REGION_ROUNDS],
    ]
    assert asked[:2] == [[("a", 0), region, ("b", 0)], [("a", 0)]]


def test_a_region_is_timed_after_at_most_before_units(monkeypatch):
    monkeypatch.setattr(ops, "BEFORE", 2)
    alone = kinded({"a": 10.0, "m": 50.0})
    timed = [("a", 0), ("a", 1), ("a", 2), [[("m", 0)]]]
    asked = []

    _region_rows(timed, alone, lambda units: asked.append(units) or 0.0)

    assert asked[1] == [("a", 1), ("a", 2)]


def stub(rows):
    """A stub that kept every leaf's copies and times regions as `rows`,
    recording what it was asked."""
    asked = []

    def region_units(timed, alone):
        asked.append((timed, alone))
        return rows

    return SimpleNamespace(kept=dict.fromkeys(ALONE), region_units=region_units), asked


def test_a_pass_s_regions_are_one_point_keyed_by_its_units_and_part():
    rows = [[GEMM, 50.0, 10.0, 70.0, 72.0, 71.0]]
    timer, asked = stub(rows)
    held = {"part": "target"}

    point = _region_point(timer, decode(2), 8192, _sequence(REGION), records(), held)

    # The collective, refused alone, is left out, as `--in-sequence` leaves it.
    moe = signature(MOE)
    timed = [(FIRST, 0), [[(moe, 0), (SECOND, 0)], [(SIDE, 0)]], (FIRST, 1), (FIRST, 2)]
    assert asked[0][0] == timed
    assert asked[0][1][moe] == (MOE["op"], 50.0)
    assert (point["op"], point["part"], point["shape"]) == (
        REGION_UNITS,
        "target",
        str(decode(2)),
    )
    assert point["region_units"] == rows
    assert point["protocol"] == ops.PROTOCOL
    # Its key is not the in-sequence point's of the same pass, nor the
    # drafter's of the same units.
    drafted = _region_point(
        timer, decode(2), 8192, _sequence(REGION), records(), {"part": "draft"}
    )
    in_sequence = _passed(
        SimpleNamespace(
            kept=dict.fromkeys(ALONE),
            in_sequence=lambda units, plan: ([[12.0, 90.0, 11.0, 13.0]], [130.0]),
        ),
        decode(2),
        8192,
        _sequence(REGION),
        records(),
        "target",
    )
    assert len({point["leaf"], drafted["leaf"], in_sequence["leaf"]}) == 3


def test_fit_ops_leaves_a_pass_s_regions_out():
    alone = [
        pt(g(2, 64, 64), f"decode B={b}", ns, c)
        for b, ns in ((1, 10), (4, 20))
        for c in (100, 1000)
    ]
    timer, _ = stub([[GEMM, 50.0, 10.0, 70.0, 72.0, 71.0]])
    point = _region_point(
        timer, decode(2), 8192, _sequence(REGION), records(), {"part": "target"}
    )

    assert fit_ops.fit([*alone, point]) == fit_ops.fit(alone)


def test_region_units_time_passes_on_one_gpu(tmp_path):
    argv = ["--width", "2", "--context", "100", "--region-units", "--llc-mib"]
    argv += ["256", "--gpu", "0,1", "--store", str(tmp_path), "--out", str(tmp_path)]

    with pytest.raises(ValueError, match=r"--region-units.* time passes on one GPU"):
        ops.main(argv)
