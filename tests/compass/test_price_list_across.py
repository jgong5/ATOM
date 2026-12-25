"""The what-if read of a query the fit declines (`PriceList._across`, #5075): off
the measured lines around it, in place of the roofline a refusal falls to."""

import pytest

from compass.pricing.op.fit import ops

FAMILY = "family"


def _list(points, dims=("T", "B", "context"), declined=()):
    """A price list of one family whose points are {coordinates: us}, each
    launching the kernel its value names when it is a pair."""
    held = []
    for c, v in points.items():
        us, kernel = v if isinstance(v, tuple) else (v, "k")
        held.append([list(c), us * 1e3, [kernel]])
    family = {"op": "op", "dims": list(dims), "points": held}
    family |= {"declined": [list(d) for d in declined], "brackets": []}
    return ops.PriceList({"free": {}, "families": {FAMILY: family}})


def _us(got):
    assert not isinstance(got, str), got
    ns, measured, validated = got
    assert not measured and not validated  # an estimate, held out on no line
    return ns / 1e3


def test_a_context_past_its_own_t_s_reads_the_nearest_lines_that_hold_it():
    line = {(t, 1, c): t / 10 + c / 1000 for t in (100, 300) for c in (0, 5000)}
    got = _list(line | {(200, 1, 0): 20.0})._lookup(FAMILY, (200, 1, 4000), None)
    assert _us(got) == pytest.approx(24.0)  # not refused as past its 0 to 0


def test_a_gap_the_fit_declined_reads_its_own_line_less_the_point_far_off_it():
    points = {(8, 1, c): 100.0 for c in (0, 1000, 3000, 4000)} | {(8, 1, 2000): 8.0}
    gap = ["context", [8, 1], 1000, 3000, "context = 2000 reads +1150% off its neighbours"]
    prices = _list(points, declined=[gap])
    assert _us(prices._lookup(FAMILY, (8, 1, 1900), None)) == pytest.approx(100.0)
    assert prices._lookup(FAMILY, (8, 1, 2000), None)[:2] == (8000.0, True)  # its own


def test_neighbours_that_launched_other_kernels_read_the_line_between_them():
    points = {(8, 1, 0): (10.0, "a"), (8, 1, 1000): (20.0, "b")}
    assert _us(_list(points)._lookup(FAMILY, (8, 1, 500), None)) == pytest.approx(15.0)


def test_rows_whose_cached_tokens_cross_kernels_read_their_mean_s_line():
    points = {(8, 2, 0): (10.0, "a"), (8, 2, 1000): (20.0, "a"), (8, 2, 2000): (40.0, "b")}
    got = _list(points)._lookup(FAMILY, (8, 2, 500), 2000)
    assert _us(got) == pytest.approx(15.0)


def test_a_decode_family_reads_the_nearest_means_of_the_same_b():
    dims = ("B", "mean", "context")
    points = {(2, m, c): m / 10 for m in (800, 1000) for c in (100, 900)}
    points |= {(2, 900, 100): 1.0, (3, 900, 500): 7.0}
    got = _list(points, dims)._lookup(FAMILY, (2, 900, 500), None)
    assert _us(got) == pytest.approx(90.0)


@pytest.mark.parametrize("at", [(400, 1, 10), (200, 2, 10), (200, 1, 9000)])
def test_a_query_no_two_lines_hold_stays_refused(at):
    points = {(t, 1, c): 1.0 for t in (100, 300) for c in (0, 5000)}
    assert isinstance(_list(points)._lookup(FAMILY, at, None), str)


def test_the_switch_refuses_as_before(monkeypatch):
    monkeypatch.setenv(ops.ACROSS_ENV, "0")
    points = {(8, 1, 0): (10.0, "a"), (8, 1, 1000): (20.0, "b")}
    assert "different kernels" in _list(points)._lookup(FAMILY, (8, 1, 500), None)
