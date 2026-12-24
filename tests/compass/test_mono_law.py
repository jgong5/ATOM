# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step linear laws on DeepSeek-V4.1 mono records (#4667, option (d)).

A law fitted on records stating a mono plan keys each decode vector by rung
and the route its steps' lines recorded (``<rung>/<route>``), a draft law's
by the draft's; a step is priced by its rung and its view's route, refused
where that pair has no vector; a rung is filled only from fitted rungs of the
route a step at it takes; records under two plans refuse. A law without a
plan keys by rung alone, as before.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_backend_step_linear_fit import _record
from test_mono_route import DEP8

from compass.cost.features import FeatureProvider
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom import features as launch_features
from compass.engines.atom import features as mono
from compass.engines.atom.drive import lacking
from compass.engines.atom.run import idle_group_s
from compass.pricing.step.calib.engine import proxied
from compass.pricing.step.step_linear import StepLinearBackend, StepLinearLaw
from compass.pricing.step.step_linear_fit import (
    fill_rungs,
    filled_rungs,
    fit,
    label_records,
    mark_held_out,
)

#: DEP8's plan as a recording runner states it (`parity.mono.recorded_plan`).
RECORDED = {
    "target": {**DEP8["target"], "on": True, "held": list(range(1, 49))},
    "draft": {**DEP8["draft"], "on": True, "held": [5, 10]},
    "poll_sleep_units": DEP8["poll_sleep_units"],
}
ROUTING = mono.routing_of(RECORDED)
#: The intercept each (rung, route) runs at: rung 3 by two routes, as a DP
#: decode beside a prefilling peer takes the original path at a mono rung.
STEP = {(2, "mono"): 0.010, (3, "mono"): 0.011, (3, "std"): 0.020, (8, "mega"): 0.030}
CONTEXT, PADDING = 1e-7, 2e-8


def _steps(seed: int, n: int = 240) -> list:
    """Decode steps cycling over `STEP`'s pairs, each with its price and route."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        (rung, route), step = list(STEP.items())[i % len(STEP)]
        rows = [
            (1, int(rng.integers(1, 60000)), True)
            for _ in range(int(rng.integers(1, rung + 1)))
        ]
        context = sum(r[1] for r in rows)
        pad = rung * max(r[1] for r in rows) - context
        out.append((rows, rung, step + CONTEXT * context + PADDING * pad, route))
    return out


def _mono_record(path, steps, recorded=RECORDED):
    """`steps` as a record whose lines state their route's launch features and
    whose host key states `recorded`, a recording runner's plan (none: no key)."""
    _record(path, [s[:3] for s in steps])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line, (*_, route) in zip(lines, steps):
        line["launch"] = mono.features((route, "std"))
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    if recorded is not None:
        graphs = {launch_features.GRAPHS: {mono.KEY: recorded}}
        path.with_suffix(".key.json").write_text(
            json.dumps({"atom": "a", "engine": graphs})
        )
    return path


#: Each view `_view` made, with the route its step took.
_TAKEN = []


class _Taken(FeatureProvider):
    """A deployment's provider taking each view `_view` made on its route."""

    def route(self, view):
        return next((route for v, route in _TAKEN if v is view), None)


def _view(rows, rung, route):
    view = BatchView(tuple(RequestShape(*r) for r in rows), graph_rows=rung)
    _TAKEN.append((view, route))
    return view


def _vector(step: float) -> dict:
    """A decode vector of intercept `step` over a hull holding every step."""
    box = [[1, 0, -1e12], [-1, 0, 0], [0, 1, -1e12], [0, -1, 0]]
    coefficients = {"step": step, "context": 0.0, "graph_padding": 0.0}
    return {"coefficients": coefficients, "hull": {"facets": box}}


def _law(decode: dict, draft: dict | None = None) -> dict:
    law = {"provenance": "p", "mono": ROUTING, "unfitted": {}, "decode": decode}
    if draft is not None:
        law["draft"] = {"provenance": "d", "mono": ROUTING, "decode": draft}
    return law


def test_a_rung_whose_steps_took_two_routes_holds_a_vector_for_each(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    records = [
        _mono_record(tmp_path / run / "dp0.jsonl", _steps(seed))
        for seed, run in enumerate("ab")
    ]
    samples = label_records(records)[0]
    law, report = fit(samples, {"form": "base", "dp": 1})

    assert law["mono"] == ROUTING
    assert sorted(law["decode"]) == ["2/mono", "3/mono", "3/std", "8/mega"]
    for (rung, route), step in STEP.items():
        got = law["decode"][f"{rung}/{route}"]["coefficients"]
        assert got["step"] == pytest.approx(step, rel=1e-6)
        assert got["context"] == pytest.approx(CONTEXT, rel=1e-6)

    backend = StepLinearBackend(StepLinearLaw(law), features=_Taken())
    rows = [(1, 5000, True), (1, 7000, True)]
    for route, step in (("mono", 0.011), ("std", 0.020)):
        view = _view(rows, 3, (route, "std"))
        priced = step + CONTEXT * 12000 + PADDING * 9000
        assert backend.price(view).seconds == pytest.approx(priced, rel=1e-6)
    with pytest.raises(CostRefused, match="for rung 8 on the std route"):
        backend.price(_view(rows, 8, ("std", "std")))
    with pytest.raises(CostRefused, match="for rung 3, stating no mono route"):
        backend.price(_view(rows, 3, None))

    # Held out run by run, each step graded by its own (rung, route) vector.
    mark_held_out(law, report, samples, {"form": "base", "dp": 1})
    for figures in law["figures"].values():
        assert figures["decode"]["steps"] > 200 and figures["decode"]["refused"] == 0
    assert {"decode rung 3/mono", "decode rung 3/std"} <= set(
        next(iter(report["held_out"].values()))
    )


def test_records_under_two_plans_or_one_and_none_refuse(tmp_path):
    other = {**RECORDED, "poll_sleep_units": 4}
    for i, plans in enumerate(((RECORDED, other), (RECORDED, None))):
        records = []
        for j, recorded in enumerate(plans):
            (tmp_path / f"{i}{j}").mkdir()
            path = tmp_path / f"{i}{j}" / "dp0.jsonl"
            records.append(_mono_record(path, _steps(j, 40), recorded))
        with pytest.raises(ValueError, match="routed under 2 DeepSeek-V4.1 mono"):
            fit(label_records(records)[0], {"form": "base", "dp": 1})


def test_a_plan_refuses_the_shared_solves_and_a_decode_stating_no_route(tmp_path):
    record = _mono_record(tmp_path / "dp0.jsonl", _steps(0, 40))
    with pytest.raises(ValueError, match="shared decode solves share slopes"):
        fit(label_records([record])[0], {"form": "shared", "dp": 1})
    # The host key states the plan, and no line states the route it took.
    lines = [json.loads(line) for line in record.read_text().splitlines()]
    record.write_text(
        "".join(json.dumps(line | {"launch": {}}) + "\n" for line in lines)
    )
    with pytest.raises(ValueError, match="states no DeepSeek-V4.1 mono route"):
        fit(label_records([record])[0], {"form": "base", "dp": 1})


def test_a_rung_is_filled_from_its_own_routes_fitted_rungs_alone():
    law = _law(
        {"6/mono": _vector(1.0), "8/mega": _vector(3.0), "9/std": _vector(5.0)},
        {"2/mono": _vector(0.5), "4/std": _vector(0.9)},
    )
    filled = fill_rungs(law, range(1, 11))
    decode, draft = law["decode"], law["draft"]["decode"]

    # Rung 7 takes MegaMoE: rung 8's vector, never a line through mono's rung 6.
    assert decode["7/mega"]["filled"] == {"from": [8, 8], "weight": 0.0}
    assert decode["7/mega"]["coefficients"]["step"] == 3.0
    assert decode["5/mono"]["filled"]["from"] == [6, 6]
    assert decode["10/std"]["filled"]["from"] == [9, 9]
    # The draft's route: blocks of 2 requests run mono, rung 3 up the original.
    assert draft["1/mono"]["filled"]["from"] == [2, 2]
    assert draft["3/std"]["filled"]["from"] == [4, 4]
    assert "7 on the mega route filled" in filled["7/mega"]
    assert filled_rungs(law) == {
        "decode": [1, 2, 3, 4, 5, 7, 10],
        "draft": [1, 3, 5, 6, 7, 8, 9, 10],
    }

    gap = _law({"6/mono": _vector(1.0), "9/std": _vector(5.0)})
    fill_rungs(gap, [7, 8])
    assert not {"7/mega", "8/mega"} & set(gap["decode"])
    assert "its route (mega)" in gap["unfitted"]["7/mega"]


def test_a_law_keys_routes_exactly_where_it_states_a_plan():
    with pytest.raises(ValueError, match="exactly where it states a mono plan"):
        StepLinearLaw(_law({"6": _vector(1.0)}))
    with pytest.raises(ValueError, match="exactly where it states a mono plan"):
        StepLinearLaw({"provenance": "p", "decode": {"6/mono": _vector(1.0)}})
    with pytest.raises(ValueError, match="exactly where it states a mono plan"):
        StepLinearLaw(_law({"6/fast": _vector(1.0)}))
    # A law without a plan prices a step stating a route by its rung alone.
    plain = StepLinearBackend(
        StepLinearLaw({"provenance": "p", "decode": {"6": _vector(1.0)}}),
        features=_Taken(),
    )
    assert plain.price(_view([(1, 100, True)], 6, ("mono", "std"))).seconds == 1.0


def test_a_calibration_proxies_a_rung_from_its_own_routes_rungs():
    law = _law(
        {"6/mono": _vector(1.0), "8/mega": _vector(3.0)}, {"2/mono": _vector(0.5)}
    )
    params, proxy = proxied(law, [5, 7, 9])
    assert proxy == {5: 6, 7: 8}
    assert params["decode"]["7/mega"] is params["decode"]["8/mega"]
    assert "9/std" not in params["decode"]
    # The draft's rung 7 runs the original path, and its law holds no such rung.
    assert set(params["draft"]["decode"]) == {"2/mono"}


def test_a_run_holds_a_mono_law_to_the_route_each_rung_takes(monkeypatch):
    monkeypatch.setattr(lacking, "_ladder", lambda config: [6, 7, 8])
    monkeypatch.setattr(lacking, "schedulable_bound", lambda config: 8)
    consumer = {"kv_role": "kv_consumer", "kv_connector": "mooncake"}
    law = _law({"6/mono": _vector(1.0), "7/mono": _vector(1.0), "8/mega": _vector(3.0)})
    # Rung 7 takes MegaMoE, and a vector of rung 7's mono route prices none of it.
    assert lacking.uncovered_rungs(
        law, SimpleNamespace(kv_transfer_config=consumer)
    ) == [7]

    # An idle DP group's dummy replays the smallest rung, on that rung's route.
    dep8 = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=8),
        enable_dp_attention=True,
        enforce_eager=False,
        capture_sizes=[1, 2],
        max_num_seqs=2,
        max_num_batched_tokens=2**30,
        speculative_config=None,
    )
    assert idle_group_s(_law({"1/mono": _vector(1.0)}), dep8) is None
    with pytest.raises(ValueError, match="no decode vector at rung 1/mono"):
        idle_group_s(_law({"1/std": _vector(1.0)}), dep8)
