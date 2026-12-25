# SPDX-License-Identifier: MIT
"""A pass's kernels timed with their code out of L2, measured and reported.

`measure ops --cold-code` times, after a pass's leaves alone, each kind of its
kernels outside its two-stream regions and past the first after each join: its
most launched leaf's launches behind a kernel over 64 MiB and 32 different
small kernels, against 32 of one, less the same arms without them
(`bench.ops._cold_sites`, `_cold_arms`, `_far`), and stores one point of the
pass (`bench.ops._cold_coded`). Nothing prices from it: `fit ops` leaves the
point out.
"""

from types import SimpleNamespace

import pytest
from test_bench_in_sequence import ALONE, FIRST, GEMM, REGION, records
from test_op_graph import g, pt

from compass.engines.atom.bench import ops
from compass.engines.atom.bench.ops import (
    COLD_LAUNCHES,
    _cold_arms,
    _cold_coded,
    _cold_sites,
    _far,
    _sequence,
)
from compass.pricing.op.capture import decode
from compass.pricing.op.fit import ops as fit_ops
from compass.pricing.op.op_graph import COLD_CODE


def test_a_kind_is_timed_at_its_kernels_outside_regions_past_each_join():
    alone = {
        "g1": ("gemm", 5e3),
        "g2": ("gemm", 5e3),
        "v": ("view", 100.0),
        "n": ("norm", 3e3),
    }
    timed = [
        ("g1", 0),
        [[("g2", 0)], [("n", 0)]],
        ("v", 0),
        ("g1", 1),  # g1 1 joined
        ("n", 1),
        ("g2", 1),
        ("g2", 2),
        ("v", 1),
    ]

    sites = _cold_sites(timed, alone)

    # the view is no kernel; the branches and the GEMM the join holds up are out;
    # g2 is the GEMM launched most of the rest
    assert sites == {"gemm": ("g2", [5, 6], 3), "norm": ("n", [4], 1)}


def test_each_launch_runs_behind_l2_turned_over_and_many_codes_or_one():
    arms = _cold_arms([("a", 0), ("a", 1)])

    head1, head0 = [-1, *range(32)], [-1, *[0] * 32]
    assert arms["far1"] == [*head1, ("a", 0), *head1, ("a", 1)]
    assert arms["far1b"] == head1 * 2
    assert arms["far0"] == [*head0, ("a", 0), *head0, ("a", 1)]
    assert arms["far0b"] == head0 * 2


def test_a_launch_s_cold_code_is_its_far_arm_less_its_near_one():
    ns = {
        "far1": [100.0, 110.0],
        "far1b": [60.0, 60.0],
        "far0": [80.0, 80.0],
        "far0b": [52.0, 52.0],
    }

    # ((M C A) - (M C)) - ((M C0 A) - (M C0)), over 4 launches
    assert _far(ns, 4) == pytest.approx([3.0, 5.5])


def stub(far):
    """A stub that kept every leaf's copies and times a kind's launches as
    `far`, recording the launches it was asked."""
    asked = []

    def cold_code(launches):
        asked.append(launches)
        return far

    return SimpleNamespace(kept=dict.fromkeys(ALONE), cold_code=cold_code), asked


def test_a_pass_s_kinds_are_one_point_keyed_by_its_units_and_part(monkeypatch):
    monkeypatch.setattr(ops, "KERNEL_NS", 5.0)
    timer, asked = stub([400.0, 380.0, 420.0])

    point = _cold_coded(
        timer, decode(2), 8192, _sequence(REGION), records(), {"part": "target"}
    )

    # The GEMM the region's join holds up is out; the one before the region
    # and the last are timed. The region's branches and the refused
    # collective are not.
    assert asked == [[(FIRST, 0), (FIRST, 2)]]
    assert point["kinds"] == {
        GEMM: {
            "leaf": FIRST,
            "launches": 2,
            "alone_ns": 10.0,
            "far_ns": [400.0, 380.0, 420.0],
        }
    }
    assert (point["op"], point["part"], point["protocol"]) == (
        COLD_CODE,
        "target",
        ops.PROTOCOL,
    )
    drafted = _cold_coded(
        timer, decode(2), 8192, _sequence(REGION), records(), {"part": "draft"}
    )
    assert drafted["leaf"] != point["leaf"]


def test_a_kind_s_launches_timed_are_capped(monkeypatch):
    monkeypatch.setattr(ops, "KERNEL_NS", 5.0)
    timer, asked = stub([1.0])
    many = {"seq": [g(2, 64, 64)] * (COLD_LAUNCHES + 4)}
    alone = [{"leaf": FIRST, "op": GEMM, "cold_ns": 10.0}]

    point = _cold_coded(timer, decode(2), 8192, _sequence(many), alone, {"part": "t"})

    assert len(asked[0]) == COLD_LAUNCHES
    assert point["kinds"][GEMM]["launches"] == COLD_LAUNCHES + 4


def test_fit_ops_leaves_a_pass_s_cold_code_out():
    alone = [
        pt(g(2, 64, 64), f"decode B={b}", ns, c)
        for b, ns in ((1, 10), (4, 20))
        for c in (100, 1000)
    ]
    timer, _ = stub([400.0, 380.0, 420.0])
    point = _cold_coded(
        timer, decode(2), 8192, _sequence(REGION), records(), {"part": "target"}
    )

    assert fit_ops.fit([*alone, point]) == fit_ops.fit(alone)


def test_cold_code_times_passes_on_one_gpu(tmp_path):
    argv = ["--width", "2", "--context", "100", "--cold-code", "--llc-mib", "256"]
    argv += ["--gpu", "0,1", "--store", str(tmp_path), "--out", str(tmp_path)]

    with pytest.raises(ValueError, match=r"--cold-code time passes on one GPU"):
        ops.main(argv)
