# SPDX-License-Identifier: MIT
"""Two opt-in decode-vector rules of `step_linear_fit`:
`COMPASS_FIT_DECODE_PAD` (``drop``: every decode vector fitted with
`graph_padding` at 0; ``select``: kept only where holding each record out
prices better with it) and `COMPASS_FIT_DECODE_POOL_FROM` (one solve over a
rung and every wider one, written under each). ROCm/ATOM's D TP8 Mono pads no
row to its widest context and runs every step wider than its mono limit on
one standard path (DX 12-05). Unset, a fit is as before.

No device.
"""

import pytest
from test_backend_step_linear_fit import _record, _steps

from atom.compass.backends import step_linear_fit as slf

from atom.compass.backends.step_linear import StepLinearBackend, StepLinearLaw


def _law(records, **options):
    return slf.fit(slf.label_records(records, 1)[0], {"form": "base", "dp": 1, **options})[0]


def _two(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    return [
        _record(tmp_path / "a" / "dp0.jsonl", _steps(3)),
        _record(tmp_path / "b" / "dp0.jsonl", _steps(4)),
    ]


def test_the_switches_read_and_refuse():
    env = {slf.DECODE_PAD_ENV: "drop", slf.DECODE_POOL_ENV: "10"}
    assert slf.env_options(env) == {"decode_pad": "drop", "decode_pool_from": 10}
    assert slf.env_options({slf.DECODE_PAD_ENV: "select"}) == {"decode_pad": "select"}
    assert slf.env_options({slf.DECODE_POOL_ENV: "0"}) == {}
    for bad in ({slf.DECODE_PAD_ENV: "1"}, {slf.DECODE_POOL_ENV: "1"}, {slf.DECODE_POOL_ENV: "x"}):
        with pytest.raises(ValueError):
            slf.env_options(bad)


def test_unset_the_fit_is_as_before(tmp_path):
    records = _two(tmp_path)
    law = _law(records)
    assert law["decode"]["2"]["coefficients"]["graph_padding"] > 0
    assert "graph_padding" not in law["decode"]["2"]["fit"]
    assert "pooled" not in law["decode"]["4"]["fit"]


def test_drop_fits_graph_padding_at_zero_and_its_hull_spans_the_rows_padding(tmp_path):
    records = _two(tmp_path)
    law = _law(records, decode_pad="drop")
    for rung in ("2", "4"):
        vector = law["decode"][rung]
        assert vector["coefficients"]["graph_padding"] == 0.0
        assert "graph_padding" in vector["fit"]["zero"]
        assert vector["fit"]["graph_padding"] == {"rule": "drop"}
        # The hull is the rows' own: their padding varies, so it is no equality.
        assert "graph_padding" not in vector["hull"].get("equal", {})
    # It prices: a step's padding costs nothing.
    backend = StepLinearBackend(StepLinearLaw(law))
    from test_backend_step_linear_fit import _view

    even = backend.price(_view([(1, 3000, True), (1, 3000, True)], 2)).seconds
    uneven = backend.price(_view([(1, 1000, True), (1, 5000, True)], 2)).seconds
    assert even == pytest.approx(uneven)


def test_select_keeps_padding_the_records_price_and_drops_it_where_they_do_not(tmp_path, monkeypatch):
    law = _law(_two(tmp_path), decode_pad="select")
    for rung in ("2", "4"):
        figures = law["decode"][rung]["fit"]["graph_padding"]
        assert figures["rule"] == "select" and figures["picked"] == "graph_padding"
        assert figures["held_out"]["graph_padding"] < figures["held_out"]["none"]
        assert law["decode"][rung]["coefficients"]["graph_padding"] > 0
    import test_backend_step_linear_fit as t

    flat = {k: {**v, "graph_padding": 0.0} for k, v in t.DECODE.items()}
    monkeypatch.setattr(t, "DECODE", flat)
    (tmp_path / "flat").mkdir()
    law = _law(_two(tmp_path / "flat"), decode_pad="select")
    for rung in ("2", "4"):
        assert law["decode"][rung]["fit"]["graph_padding"]["picked"] == "none"
        assert law["decode"][rung]["coefficients"]["graph_padding"] == 0.0


def test_one_record_drops_padding_under_select(tmp_path):
    record = _record(tmp_path / "dp0.jsonl", _steps(5))
    figures = _law([record], decode_pad="select")["decode"]["2"]["fit"]["graph_padding"]
    assert figures["picked"] == "none" and figures["held_out"]["graph_padding"] is None


def test_pooled_rungs_share_one_vector_fitted_on_all_their_steps(tmp_path):
    records = _two(tmp_path)
    law = _law(records, decode_pool_from=2)
    two, four = law["decode"]["2"], law["decode"]["4"]
    assert two["coefficients"] == four["coefficients"]
    assert two["fit"]["pooled"] == four["fit"]["pooled"] == ["2", "4"]
    assert two["fit"]["samples"] == four["fit"]["samples"]
    # The eager rung is no capture rung: fitted alone, as before.
    assert "pooled" not in law["decode"]["eager"]["fit"]
    # A pool from a rung past every fitted one pools nothing.
    alone = _law(records, decode_pool_from=8)
    assert alone["decode"]["2"]["coefficients"] != alone["decode"]["4"]["coefficients"]
    assert all("pooled" not in v["fit"] for v in alone["decode"].values())
    # Both rules together.
    both = _law(records, decode_pool_from=2, decode_pad="drop")
    assert both["decode"]["2"]["coefficients"]["graph_padding"] == 0.0
    assert both["decode"]["2"]["coefficients"] == both["decode"]["4"]["coefficients"]
