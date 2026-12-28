# SPDX-License-Identifier: MIT
"""#5878: past its family's own points a price list reads a query across
kernels, off the measured context lines around it, and a prefill fused_moe_
along its class's gathered rows, each only for a kind whose held-out reads on
that path meet the ruled bar (`fit.ops.path_checks`); outside the measured
range, and on a list fitted before, it refuses as before. A banded scorer's
logits width is no part of its family (`fit.ops._widthless`)."""

import json

import pytest

from compass.cost.provenance import Method
from compass.pricing.op.fit import ops

FAMILY = "family"
OP = "op"


def _list(points, dims=("T", "B", "context"), declined=(), answers=True, own=None):
    """A price list of one family whose points are {coordinates: us}, each
    launching the kernel its value names when it is a pair; `answers` says
    whether its kind reads across kernels, None for a list fitted before, and
    `own` whether off its own line, as `answers` by default."""
    held = []
    for c, v in points.items():
        us, kernel = v if isinstance(v, tuple) else (v, "k")
        held.append([list(c), us * 1e3, [kernel]])
    family = {"op": OP, "dims": list(dims), "points": held}
    family |= {"declined": [list(d) for d in declined], "brackets": []}
    params = {"free": {}, "families": {FAMILY: family}}
    if answers is not None:
        own = answers if own is None else own
        params["paths"] = {
            path: {OP: {"points": 9, "answers": ok}}
            for path, ok in (("across", answers), ("own", own))
        }
    return ops.PriceList(params)


def _us(got):
    assert not isinstance(got, str), got
    ns, measured, validated = got
    assert not measured and not validated  # an estimate, held out on no line
    assert got.detail.startswith("read across kernels")
    return ns / 1e3


def test_a_context_past_its_own_t_s_reads_the_nearest_lines_that_hold_it():
    line = {(t, 1, c): t / 10 + c / 1000 for t in (100, 300) for c in (0, 5000)}
    got = _list(line | {(200, 1, 0): 20.0})._lookup(FAMILY, (200, 1, 4000), None)
    assert _us(got) == pytest.approx(24.0)  # not refused as past its 0 to 0
    assert (
        got.detail == "read across kernels off the T 100 and 300 lines at context 4000"
    )


def test_a_declined_gap_reads_its_own_line_less_the_point_far_off_it():
    points = {(8, 1, c): 100.0 for c in (0, 1000, 3000, 4000)} | {(8, 1, 2000): 8.0}
    why = "context = 2000 reads +1150% off its neighbours"
    prices = _list(points, declined=[["context", [8, 1], 1000, 3000, why]])
    got = prices._lookup(FAMILY, (8, 1, 1900), None)
    assert _us(got) == pytest.approx(100.0)
    assert got.detail.endswith("leaving out T 8's context [2000]")
    assert prices._lookup(FAMILY, (8, 1, 2000), None)[:2] == (8000.0, True)


def test_neighbours_that_launched_other_kernels_read_the_line_between_them():
    points = {(8, 1, 0): (10.0, "a"), (8, 1, 1000): (20.0, "b")}
    assert _us(_list(points)._lookup(FAMILY, (8, 1, 500), None)) == pytest.approx(15.0)


@pytest.mark.parametrize("at", [(400, 1, 10), (200, 2, 10), (200, 1, 9000)])
def test_a_query_outside_the_measured_lines_stays_refused(at):
    points = {(t, 1, c): 1.0 for t in (100, 300) for c in (0, 5000)}
    assert isinstance(_list(points)._lookup(FAMILY, at, None), str)


@pytest.mark.parametrize(
    "answers", [False, None], ids=["over the bar", "fitted before"]
)
def test_a_kind_off_the_bar_or_a_list_fitted_before_refuses_as_before(answers):
    line = {(t, 1, c): t / 10 + c / 1000 for t in (100, 300) for c in (0, 5000)}
    prices = _list(line | {(200, 1, 0): 20.0}, answers=answers)
    got = prices._lookup(FAMILY, (200, 1, 4000), None)
    assert isinstance(got, str) and got.endswith("outside the measured 0 to 0")


def _family(points, dims=("T", "B", "context")):
    return {
        "op": OP,
        "dims": list(dims),
        "points": [[list(c), ns, ["k"]] for c, ns in points],
    }


def test_path_checks_hold_each_t_line_out_and_judge_the_kind_by_the_bar(monkeypatch):
    monkeypatch.setattr(ops, "PATH_READS", 1)
    even = [((t, 1, c), 1000 + t + c) for t in (100, 200, 300) for c in (0, 1000)]
    wild = [
        ((t, 1, c), 1000 * (1 + (t == 200)) + c)
        for t in (100, 200, 300)
        for c in (0, 1000)
    ]
    for points, answers in ((even, True), (wild, False)):
        params = {"families": {FAMILY: _family(points)}}
        got = ops.path_checks(params)["across"][OP]
        assert got["answers"] is answers
        assert (
            got["points"] == 6 and got["unread"] == 4
        )  # each end T has no line past it
    assert ops.path_checks(params)["across"][OP]["net_error"] == pytest.approx(-0.4)


def _moe(rows, family_name):
    args = {
        "hidden_states": {
            "shape": [rows, 64],
            "stride": [64, 1],
            "dtype": "torch.bfloat16",
        }
    }
    leaf = {"op": ops.MOE, "args": args, "out": []}
    return json.dumps(["prefill G", leaf]), leaf


def test_a_verdict_on_fewer_reads_than_the_floor_refuses_the_path():
    even = [((t, 1, c), 1000 + t + c) for t in (100, 200, 300) for c in (0, 1000)]
    got = ops.path_checks({"families": {FAMILY: _family(even)}})["across"][OP]
    assert got["mean_error"] == 0 and got["answers"] is False  # 2 reads


def test_a_prefill_moe_reads_along_its_gathered_rows_inside_them_alone():
    families = {}
    for g, us in ((1024, 100.0), (4096, 400.0)):
        name, _ = _moe(g, None)
        families[name] = {"op": ops.MOE, "dims": [], "points": [[[], us * 1e3, ["k"]]]}
    params = {"free": {}, "families": families}
    params["paths"] = {"rows": {ops.MOE: {"points": 2, "answers": True}}}
    prices = ops.PriceList(params)
    line = next(iter(prices._moe_lines().values()))
    ns, read = ops.along_rows(line, 2048)
    assert ns == pytest.approx(200e3) and [r[0] for r in read] == [1024, 4096]
    assert ops.along_rows(line, 8192) is None  # past its rows
    assert ops.path_checks(params)["rows"][ops.MOE]["unread"] == 2


def test_a_banded_scorer_s_width_is_masked_from_its_family():
    leaf = {
        "op": ops.WIDE_KINDS[1],
        "args": {
            "max_model_len": 16384,
            "out_logits": {
                "shape": [640, 16384],
                "stride": [16384, 1],
                "role": "metadata",
            },
            "q_fp8": {"shape": [640, 4096], "stride": [4096, 1], "role": "activation"},
        },
    }
    sig, _ = ops.prefill_leaf(leaf, 768, wide=True)
    assert sig["args"]["max_model_len"] == ops.MASK
    assert sig["args"]["out_logits"]["stride"] == [ops.MASK, ops.MASK]
    assert sig["args"]["q_fp8"]["stride"] == [4096, 1]
    assert ops.prefill_leaf(leaf, 768)[0]["args"]["max_model_len"] == 16384


def test_an_answer_across_kernels_is_an_unvalidated_estimate_naming_itself():
    line = {(t, 1, c): t / 10 + c / 1000 for t in (100, 300) for c in (0, 5000)}
    got = _list(line | {(200, 1, 0): 20.0})._lookup(FAMILY, (200, 1, 4000), None)
    term = ops.PriceList({"free": {}, "families": {}})._term("op", *got, got.detail)
    assert term.provenance.method is Method.ESTIMATED and not term.provenance.validated
    assert term.provenance.detail == got.detail


def _scorer_point(t, width):
    """`measure ops`' point of a prefill scorer at T `t` over a `width`-wide
    logits plane."""
    plane = {"shape": [t, width], "stride": [width, 1], "dtype": "torch.float32"}
    q = {"shape": [t, 128], "stride": [128, 1], "dtype": "torch.float8_e4m3fn"}
    args = {"max_model_len": width, "out_logits": plane | {"role": "metadata"}}
    args["q_fp8"] = q | {"role": "activation"}
    leaf = {"op": ops.WIDE_KINDS[1], "args": args, "out": []}
    return {"shape": f"prefill T={t} B=1", "context": 0, "op": leaf["op"]} | {
        "leaf": json.dumps(leaf, sort_keys=True, separators=(",", ":")),
        "cold_ns": 10.0 * t,
        "kernels": ["k"],
    }


def test_fit_keys_a_scorer_s_widths_in_one_family_over_t():
    params = ops.fit([_scorer_point(t, t // 2) for t in (1000, 2000, 4000)])
    assert params["widthless"] is True
    (family,) = params["families"].values()
    assert family["dims"][0] == "T" and len(family["points"]) == 3


def test_fit_leaves_out_a_point_reading_0_ns_whose_leaf_dispatched_kernels():
    points = [_scorer_point(t, t // 2) for t in (1000, 2000, 4000)]
    points[1]["cold_ns"] = 0.0
    params = ops.fit(points)
    (family,) = params["families"].values()
    assert [c[0] for c, _, _ in family["points"]] == [1000, 4000]
    assert params["left_out"][-1]["shape"] == "prefill T=2000 B=1"


@pytest.mark.parametrize(
    ("answers", "own", "us"), [(True, True, 15.0), (True, False, 13.0)]
)
def test_an_own_line_read_off_the_bar_reads_the_lines_around_it(answers, own, us):
    points = {(8, 1, 0): (10.0, "a"), (8, 1, 1000): (20.0, "b")}
    points |= {(t, 1, c): t + c / 100 for t in (4, 12) for c in (0, 1000)}
    got = _list(points, answers=answers, own=own)._lookup(FAMILY, (8, 1, 500), None)
    assert _us(got) == pytest.approx(us)
    barred = _list(points, answers=False, own=False)._lookup(FAMILY, (8, 1, 500), None)
    assert isinstance(barred, str)


def test_path_checks_hold_out_an_own_line_read_where_kernels_change_along_it(
    monkeypatch,
):
    monkeypatch.setattr(ops, "PATH_READS", 1)
    line = [
        [[8, 1, c], 1000.0 + c, ["a" if c < 2000 else "b"]]
        for c in (0, 1000, 2000, 3000)
    ]
    family = {"op": OP, "dims": ["T", "B", "context"], "points": line}
    got = ops.path_checks({"families": {FAMILY: family}})["own"][OP]
    assert got["points"] == 2 and got["unread"] == 0 and got["mean_error"] == 0
    assert got["answers"] is True


def test_path_checks_hold_out_an_own_line_read_inside_a_gap_the_fit_declined(
    monkeypatch,
):
    monkeypatch.setattr(ops, "PATH_READS", 1)
    # one kernel along the line; context 2000 reads far off its neighbours
    line = [
        [[8, 1, c], 1000.0 + c + (5000.0 if c == 2000 else 0.0), ["a"]]
        for c in (0, 1000, 2000, 3000, 4000)
    ]
    declined = [["context", [8, 1], 1000, 3000, "context = 2000 reads far off"]]
    family = {"op": OP, "dims": ["T", "B", "context"], "points": line}
    family["declined"] = declined
    own = ops.path_checks({"families": {FAMILY: family}})["own"]
    assert OP in own, "no own-line read was held out inside the declined gap"
    got = own[OP]
    # 2000 alone, off its line less it: 3000 ns against 8000 measured
    assert got["points"] == 1 and got["unread"] == 0
    assert got["mean_error"] == pytest.approx(0.625) and got["answers"] is False


def test_a_0_ns_reading_holds_no_relative_error_and_stops_no_fit():
    zeros = [((t, 1, 0), 0.0) for t in (100, 200, 300)]
    got = ops.path_checks({"families": {FAMILY: _family(zeros)}})["across"][OP]
    assert got == {"points": 3, "unread": 3, "answers": False}
