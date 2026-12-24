# SPDX-License-Identifier: MIT
"""`fit ops` and `measure ops --plan` over a banded leaf, as DeepSeek-V4.1's
prefill indexer scorer and top-k run: one call of their kernel per band of
rows, the bands growing with the cached tokens, the time on one line across
each band split. A point reads each kernel it launched once, so the price
list interpolates across a band split, holds out a point between two splits
as any other, and the plan halves no band split; a kernel that changes still
declines and is still halved."""

import pytest
from test_op_work import leaf, t

from compass.cost.provenance import Refusal
from compass.engines.atom.bench import ops as bench
from compass.pricing.op.fit import ops as fit_ops

SCORER = "aiter.scorer"
#: The prefill's tokens.
T = 40
#: The cached tokens a band covers: a point at `c` runs ``1 + c // BAND`` bands.
BAND = 1000


def _scorer():
    return leaf(SCORER, [[T, 64]], q=t([T, 64]))


def _point(context, kernel="s"):
    """The scorer's point at `context` cached tokens, a call of `kernel` per
    band, 10 ns a cached token past 40 us."""
    point = {"shape": f"prefill T={T} B=1", "context": context, "op": SCORER}
    point |= {"leaf": bench.signature(_scorer()), "cold_ns": 40e3 + 10.0 * context}
    return point | {"kernels": [kernel] * (1 + context // BAND)}


#: Band splits at 1000, 2000, 3000 and 4000 cached tokens; the kernel changes
#: past 4000.
POINTS = [_point(c) for c in (0, 1000, 2000, 4000)] + [_point(6000, "x")]


def _price(points, mean, top):
    params = fit_ops.fit(points)
    fit_ops.held_out(params)
    bound = ("prefill", T, 1, None, mean, top)
    return params, fit_ops.PriceList(params).price((_scorer(), bound, None))


def test_a_point_between_two_band_splits_is_held_out_and_brackets_its_gaps():
    params, _ = _price(POINTS, 0, 0)

    (f,) = params["families"].values()
    assert f["dims"] == ["T", "B", "context"]
    # 2000 reads 0% off 1000 and 4000; 4000 lies between the kernels 4000 changes at
    assert f["brackets"] == [
        ["context", [T, 1], 0, 2000],
        ["context", [T, 1], 1000, 4000],
    ]
    assert f["declined"] == []


@pytest.mark.parametrize(
    "mean, top, us, validated",
    [
        (1500, 1500, 55, True),  # one band split away from each neighbour
        (3000, 3000, 70, True),  # two band splits between its neighbours
        (500, 3000, 45, False),  # its rows' cached tokens cross three splits
    ],
)
def test_a_query_across_band_splits_interpolates_on_their_line(
    mean, top, us, validated
):
    _, got = _price(POINTS, mean, top)

    assert not isinstance(got, Refusal), got.reason
    assert got.seconds == pytest.approx(us * 1e-6)
    assert got.provenance.validated == validated


@pytest.mark.parametrize(
    "mean, top, why",
    [
        (5000, 5000, "context = 5000 lies between 4000 and 6000, which launched "),
        (3000, 6000, "its rows' cached tokens from 3000 to 6000 cross from s to x"),
    ],
)
def test_a_query_across_a_kernel_change_still_declines(mean, top, why):
    _, got = _price(POINTS, mean, top)

    assert isinstance(got, Refusal)
    assert why in got.reason


def test_a_point_that_changes_kernel_between_band_splits_is_a_hidden_band():
    points = [_point(c) for c in (0, 1000, 4000)] + [_point(2000, "x")]

    params, got = _price(points, 1500, 1500)

    (f,) = params["families"].values()
    why = "context = 2000 launched other kernels than its neighbours"
    assert [d[2:] for d in f["declined"]] == [[1000, 4000, why]]
    assert isinstance(got, Refusal)


def test_a_plan_halves_a_banded_leaf_s_cached_tokens_only_where_its_kernel_changes():
    families = bench._families(POINTS, bench._dependent(POINTS))

    want = bench._densify(families, set())

    assert {(shape.tokens, context) for shape, context in want} == {(T, 5000)}
