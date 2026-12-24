# SPDX-License-Identifier: MIT
"""`fit ops`' price list at a DP step whose MoE gathers off its default rows,
G: a leaf whose signature holds G is priced from its points at G, read among
themselves; any other runs on its own rows and is priced from its family
there, its points measured at any G or at none, prefill and decode alike."""

import json

import pytest
from test_op_work import leaf, t

from compass.cost.provenance import Refusal
from compass.engines.atom.bench import ops as bench
from compass.pricing.op.fit import ops as fit_ops

MOE = "aiter.fused_moe_"


def _attention(rows):
    """An attention leaf over `rows` query rows: it holds no G."""
    return leaf("aiter.attn", [[rows, 64]], q=t([rows, 64]))


def _moe(rows):
    """A fused MoE over the `rows` its DP group gathers, six experts a row."""
    ids = t([rows, 6], "torch.int32")
    return leaf(MOE, [[rows, 64]], x=t([rows, 64]), ids=ids)


def _at(op, shape, ns, context=None):
    """`measure ops`' point of the leaf `op` at `shape`."""
    point = {"shape": shape, "context": context, "op": op["op"], "cold_ns": ns}
    return point | {"leaf": bench.signature(op), "kernels": ["k"]}


def _price(points, op, bound):
    params = fit_ops.fit(points)
    fit_ops.held_out(params)
    return params, fit_ops.PriceList(params).price((op, bound, None))


@pytest.mark.parametrize("g", [None, 77, 300])
def test_a_prefill_leaf_holding_no_g_prices_at_any_g_from_its_points_at_its_rows(g):
    # one point measured at a step stating G, one at a shape stating none,
    # a microsecond a row
    points = [
        _at(_attention(40), "prefill T=40 B=1 G=47", 40e3),
        _at(_attention(100), "prefill T=100 B=1", 100e3),
    ]

    params, got = _price(points, _attention(70), ("prefill", 70, 1, g, 0, 0))

    assert [json.loads(name)[0] for name in params["families"]] == ["prefill"]
    assert not isinstance(got, Refusal), got.reason
    assert got.seconds == pytest.approx(70e-6)


@pytest.mark.parametrize("verifies", ["", " V=0"])
@pytest.mark.parametrize("g, context, us", [(500, 2000, 20), (None, 4000, 40)])
def test_a_decode_leaf_holding_no_g_prices_at_any_g_from_its_width_s_points(
    verifies, g, context, us
):
    # its rung's points at two contexts, and one measured at a step stating G
    # past them, 10 us a thousand tokens, on a decode verifying its drafts or
    # none
    points = [
        _at(_attention(2), f"decode B=2{verifies}", 10e3 * c, 1000 * c) for c in (1, 3)
    ]
    points.append(_at(_attention(2), f"decode B=2 G=500{verifies}", 50e3, 5000))

    _, got = _price(points, _attention(2), ("decode", 2, 2, g, context, context))

    assert not isinstance(got, Refusal), got.reason
    assert got.seconds == pytest.approx(us * 1e-6)


def test_a_prefill_leaf_holding_g_prices_between_its_points_at_g():
    # at two G, a microsecond a gathered row, flat over cached tokens; and
    # once at a shape stating none, where its group gathers four ranks' 50
    points = [_at(_moe(160), "prefill T=40 B=1 G=160", 160e3, c) for c in (None, 1000)]
    points += [
        _at(_moe(400), "prefill T=100 B=1 G=400", 400e3),
        _at(_moe(200), "prefill T=50 B=1", 200e3),
    ]

    params, got = _price(points, _moe(280), ("prefill", 70, 1, 280, 0, 0))

    held = [f for name, f in params["families"].items() if "G" in json.loads(name)[0]]
    assert [f["dims"] for f in held] == [["G"]]
    assert not isinstance(got, Refusal), got.reason
    assert got.seconds == pytest.approx(280e-6)


@pytest.mark.parametrize("verifies", ["", " V=0"])
def test_a_decode_leaf_holding_g_prices_between_its_points_at_g(verifies):
    # its rung's point gathers its group's 16 rows; at two G, a nanosecond a
    # gathered row, flat over context
    points = [_at(_moe(16), f"decode B=2{verifies}", 16e3, c) for c in (1000, 3000)]
    points += [
        _at(_moe(g), f"decode B=2 G={g}{verifies}", 1e3 * g, 1000) for g in (500, 900)
    ]

    _, got = _price(points, _moe(700), ("decode", 2, 2, 700, 2000, 2000))

    assert not isinstance(got, Refusal), got.reason
    assert got.seconds == pytest.approx(700e-6)


def test_a_list_fitted_before_g_keyed_only_leaves_holding_it_refuses_them_to_refit():
    # the MoE at two G and at a shape stating none; attention at a G and at none
    points = [_at(_moe(g), f"prefill T=40 B=1 G={g}", 1e3 * g) for g in (160, 400)]
    points += [
        _at(_moe(200), "prefill T=50 B=1", 200e3),
        _at(_attention(40), "prefill T=40 B=1 G=160", 40e3),
        _at(_attention(100), "prefill T=100 B=1", 100e3),
    ]
    params = fit_ops.fit(points)
    old = fit_ops.PriceList({k: v for k, v in params.items() if k != "g_held_only"})
    moe = (_moe(160), ("prefill", 40, 1, 160, 0, 0), None)
    attention = (_attention(70), ("prefill", 70, 1, 160, 0, 0), None)

    assert not isinstance(fit_ops.PriceList(params).price(moe), Refusal)
    refused = old.price(moe)
    assert isinstance(refused, Refusal)
    assert (
        refused.reason
        == f"{MOE}: the price list keys a leaf holding G as before; refit it"
    )
    assert not isinstance(old.price(attention), Refusal)
