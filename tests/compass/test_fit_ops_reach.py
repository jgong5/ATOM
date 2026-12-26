# SPDX-License-Identifier: MIT
"""`fit ops` over points drawn at a reach table: `--reach FILE` names each
table the points drew their expert ids at, the price list states it, and a
family drawn two ways at one rung refuses."""

import json

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_fit_ops import _leaf, _point, measured  # noqa: F401  a fixture

from compass.pricing.op.exchange import table_digest
from compass.pricing.op.fit import ops
from compass.tools import cli

MEASURED = {"command": "reach.py capture", "captures": ["c8", "c128"]}


def _table(path, drafts=0):
    """A reach table at `path`, its `drafts` telling two tables apart, and its
    digest."""
    table = {"model": "sha256:0", "ep": 1, "drafts": drafts, "measured": MEASURED}
    table["routings"] = [
        {
            "experts": 16,
            "top_k": 2,
            "decode": [{"rows": [1, 64], "live": 1.0, "uniform": 2.0, "steps": 9}],
        }
    ]
    path.write_text(text := json.dumps(table))
    return text, table_digest(text)


def _fit(tmp_path, d, *tables):
    """`compass fit ops` over the directory `d`, given `tables`, and its
    readable copy."""
    out = tmp_path / "fit"
    reach = [a for path in tables for a in ("--reach", str(path))]
    argv = ["fit", "ops", str(d), "--store", str(tmp_path / "store")]
    cli.main(argv + ["--out", str(out), *reach])
    return json.loads((out / "price_list.json").read_text())


def _price(params, b):
    """The price list's seconds for `_point`'s leaf at rung `b`."""
    leaf = json.loads(_leaf(b, 128))
    return ops.PriceList(params).price((leaf, ("decode", None, b, None, 1024, 1024), 0))


def test_fit_ops_states_each_given_table_and_prices_a_rung_at_its_drawn_point(
    measured, tmp_path  # noqa: F811
):
    text, digest = _table(tmp_path / "reach.json")
    points = [_point(b, ns) | {"reach": digest} for b, ns in ((2, 10.0), (8, 16.0))]
    d, _ = measured("m", points)

    got = _fit(tmp_path, d, tmp_path / "reach.json")

    assert got["params"]["reach"] == {digest: {"text": text, "measured": MEASURED}}
    for b, ns in ((2, 10.0), (8, 16.0)):
        assert _price(got["params"], b).seconds == pytest.approx(ns * 1e-9)


def test_fit_ops_refuses_a_point_drawn_at_a_table_no_reach_names(
    measured, tmp_path  # noqa: F811
):
    _, digest = _table(tmp_path / "reach.json")
    _table(tmp_path / "other.json", drafts=5)  # a table no point drew at
    d, _ = measured("m", [_point(2, 10.0) | {"reach": digest}, _point(8, 16.0)])

    for given in ((), (tmp_path / "other.json",)):
        with pytest.raises(SystemExit, match=f"reach table {digest}, which no --reach"):
            _fit(tmp_path, d, *given)


def test_fit_ops_refuses_a_given_table_no_point_drew_at(
    measured, tmp_path  # noqa: F811
):
    _, digest = _table(tmp_path / "reach.json")
    d, _ = measured("m", [_point(2, 10.0), _point(8, 16.0)])

    with pytest.raises(SystemExit, match=f"names the table {digest}, at which no"):
        _fit(tmp_path, d, tmp_path / "reach.json")


def test_uniform_points_alone_fit_as_before_and_state_no_table(
    measured, tmp_path  # noqa: F811
):
    d, _ = measured("m", [_point(2, 10.0), _point(8, 16.0)])

    got = _fit(tmp_path, d)

    assert "reach" not in got["params"]
    (f,) = got["params"]["families"].values()
    assert [p[:2] for p in f["points"]] == [[[2, 1024], 10.0], [[8, 1024], 16.0]]


def test_a_family_drawn_at_two_tables_refuses_naming_both():
    a, b = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    points = [_point(2, 10.0) | {"reach": a}, _point(8, 16.0) | {"reach": b}]

    with pytest.raises(ValueError, match=f"two reach tables: {a} at decode B=2, {b}"):
        ops.fit(points)


def test_a_family_drawn_at_a_table_and_uniformly_at_one_rung_refuses_naming_both():
    a = "sha256:" + "a" * 64
    points = [_point(2, 10.0) | {"reach": a}, _point(2, 18.0)]
    points += [_point(8, 16.0) | {"reach": a}]

    with pytest.raises(
        ValueError,
        match=f"two ways at one rung: at the reach table {a} at decode B=2, "
        "uniformly at decode B=2",
    ):
        ops.fit(points)


def test_a_family_whose_rungs_draw_apart_fits_with_no_table_given():
    # rung 2 drew at the table, rung 8 uniformly, as a routing's uniform rungs do
    a = "sha256:" + "a" * 64
    points = [_point(2, 10.0) | {"reach": a}, _point(8, 16.0)]

    (f,) = ops.fit(points)["families"].values()

    assert [p[:2] for p in f["points"]] == [[[2, 1024], 10.0], [[8, 1024], 16.0]]
