# SPDX-License-Identifier: MIT
"""A price list's answer at a query: the gap the fit declined that holds it,
the first the fit lists, or else the interpolation over its family's points.
A lookup reads only the gaps at the query's own coordinates, so its cost does
not grow with the family's gaps."""

import itertools
import random

from compass.pricing.op.fit import ops

DIMS = ["B", "mean", "context"]
AXES = [[1, 2, 4, 8, 16, 32], [250, 500, 1000], [1024, 4096, 16384, 65536]]


def _points(rng):
    """A decode family's points, one corner left out and its kernels split
    along context, as `fit` leaves such families."""
    return {
        c: (rng.uniform(1e3, 1e5), ["split" if c[2] > 16384 else "whole"])
        for c in itertools.product(*AXES)
        if c != (8, 500, 4096)
    }


def _list(points, gaps):
    family = {"dims": DIMS, "declined": gaps}
    family["points"] = [[list(c), ns, k] for c, (ns, k) in points.items()]
    return ops.PriceList({"families": {"f": family}})


def _held_out_gaps(points, rng):
    """Gaps as `held_out` writes them: along a dimension, between a point's
    two neighbours there, at the point's other coordinates."""
    gaps = []
    for c in rng.sample(sorted(points), 25):
        i = rng.randrange(len(DIMS))
        k = AXES[i].index(c[i])
        if 0 < k < len(AXES[i]) - 1:
            rest = list(c[:i] + c[i + 1 :])
            gaps.append(
                [DIMS[i], rest, AXES[i][k - 1], AXES[i][k + 1], f"g{len(gaps)}"]
            )
    return gaps


def _interpolated(points, at, dims):
    """Multilinear over every point, each line rebuilt from all of them."""
    if not dims:
        return points[()]
    x, values = at[0], sorted({c[0] for c in points})
    lo = max((v for v in values if v <= x), default=None)
    hi = min((v for v in values if v >= x), default=None)
    if lo is None or hi is None:
        return f"{dims[0]} = {x} is outside the measured {values[0]} to {values[-1]}"
    ends = []
    for v in sorted({lo, hi}):
        line = {c[1:]: p for c, p in points.items() if c[0] == v}
        end = _interpolated(line, at[1:], dims[1:])
        if isinstance(end, str):
            return f"at {dims[0]} = {v}, {end}"
        ends.append(end)
    if len(ends) == 1:
        return ends[0]
    (a, ka), (b, kb) = ends
    if ka != kb:
        return (
            f"{dims[0]} = {x} lies between {lo} and {hi}, which launched "
            f"different kernels: {ka[0]} and {kb[0]}"
        )
    return a + (b - a) * ((x - lo) / (hi - lo)), ka


def _scan(listed, points, gaps, at):
    """`_lookup`'s answer from a scan of every gap in the fit's order, then of
    every point."""
    near = listed._near("f", at)
    for dim, rest, lo, hi, why in gaps:
        i = DIMS.index(dim)
        others = near[:i] + near[i + 1 :]
        inside = lo < at[i] < hi and at[i] not in AXES[i]
        if inside and all(r in o for r, o in zip(rest, others)):
            where = "".join(
                f" at {d} = {r}" for d, r in zip(DIMS[:i] + DIMS[i + 1 :], rest)
            )
            return f"the fit declined {dim}{where}: {why}"
    got = _interpolated(points, at, DIMS)
    if isinstance(got, str):
        return got
    measured = at in points
    return got[0], measured, not measured and listed._validated("f", at)


def _queries(points, gaps, rng):
    def coord(a):
        k = rng.randrange(len(a) - 1)
        return rng.choice([a[k], (a[k] + a[k + 1]) // 2, a[k] + 1, a[0] - 1, a[-1] + 1])

    yield from points
    for dim, rest, lo, hi, _ in gaps:
        i = DIMS.index(dim)
        yield tuple(rest[:i]) + ((lo + hi) // 2,) + tuple(rest[i:])
    for _ in range(400):
        yield tuple(coord(a) for a in AXES)


def test_a_lookup_answers_as_a_scan_of_every_gap_and_point_would():
    rng = random.Random(5820)
    for _ in range(5):
        points = _points(rng)
        gaps = _held_out_gaps(points, rng)
        listed = _list(points, gaps)
        for at in _queries(points, gaps, rng):
            assert listed._lookup("f", at, None) == _scan(listed, points, gaps, at), at


def test_of_two_gaps_holding_a_query_the_one_the_fit_lists_first_declines_it():
    points = _points(random.Random(1))
    along_b = ["B", [500, 1024], 4, 16, "B's gap"]
    along_context = ["context", [8, 500], 1024, 16384, "context's gap"]
    at = (6, 500, 2048)  # inside both, at both gaps' other coordinates

    for gaps in ([along_b, along_context], [along_context, along_b]):
        why = _list(points, gaps)._lookup("f", at, None)
        assert why.endswith(gaps[0][-1])


class _Counted(int):
    """A gap's low end that counts how often a lookup compares it."""

    compared = 0

    def __lt__(self, other):
        _Counted.compared += 1
        return int(self) < other


def test_a_lookup_compares_only_the_gaps_at_the_query_s_own_coordinates():
    points = _points(random.Random(2))
    elsewhere = [["context", [32, m], _Counted(1024), 4096, "x"] for m in (250, 1000)]
    elsewhere *= 500  # a thousand gaps at another B and mean
    here = ["context", [2, 250], _Counted(1024), 4096, "here"]
    listed = _list(points, [*elsewhere, here])

    _Counted.compared = 0
    assert listed._lookup("f", (2, 250, 2048), None).endswith("here")
    assert _Counted.compared == 1
