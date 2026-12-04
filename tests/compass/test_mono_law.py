# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step linear laws on DeepSeek-V4.1 mono records.

A fit states each decode rung's mono route as its steps took it (their
recorded launch features, else their views' route) and the records' plan; a
rung is filled only from fitted rungs of its own route, never across a mono
boundary; a vector refuses a step a run routes otherwise.
"""

from types import SimpleNamespace

import pytest
from test_backend_step_linear import law as linear_law
from test_backend_step_linear import view as linear_view
from test_mono_route import DEP8, TP8, _recorded, decode

from atom.compass.backends import launch_features, mono
from atom.compass.backends.resolver import CostRefused
from atom.compass.backends.shape import BatchView
from atom.compass.backends.step_linear import StepLinearBackend, StepLinearLaw
from atom.compass.backends.step_linear_fit import _mono_plan, _mono_routes, fill_rungs


def test_a_vector_fitted_on_one_route_refuses_a_step_routed_otherwise():
    held = linear_law()
    held["decode"]["2"]["mono"] = "mono"
    backend = StepLinearBackend(StepLinearLaw(held))
    step = linear_view((1, 400, True), rung=2)
    backend.price(step)  # a view stating no route: as before
    routed = BatchView(step.requests, capture_rung=2, mono=("mono", "mono"))
    backend.price(routed)
    other = BatchView(step.requests, capture_rung=2, mono=("std", "std"))
    with pytest.raises(CostRefused, match="fitted on mono mono-route steps"):
        backend.price(other)
    held["decode"]["2"]["mono"] = "mixed"
    StepLinearBackend(StepLinearLaw(held)).price(other)


def _vector(c, route=None):
    v = {"coefficients": {"step": c}, "hull": {"facets": []}}
    return v | ({"mono": route} if route else {})


def test_no_rung_is_filled_across_a_mono_boundary():
    law = {
        "mono": mono.routing_of(_recorded(TP8)),
        "unfitted": {},
        "decode": {
            "4": _vector(1.0, "mono"),
            "8": _vector(2.0, "mono"),
            "16": _vector(5.0, "std"),
        },
    }
    filled = fill_rungs(law, [1, 2, 4, 6, 8, 10, 12, 16, 32])
    decode = law["decode"]
    assert decode["6"]["coefficients"]["step"] == pytest.approx(1.5)
    assert decode["6"]["mono"] == "mono"
    assert decode["10"]["filled"]["from"] == [16, 16]  # not 8 and 16
    assert decode["10"]["mono"] == "std"
    assert decode["2"]["filled"]["from"] == [4, 4]
    assert "10" in {k.split()[-1] for k in filled}
    gap = {"mono": law["mono"], "unfitted": {}, "decode": {"16": _vector(5.0, "std")}}
    fill_rungs(gap, [4, 16])
    assert "4" not in gap["decode"]
    assert "mono route (mono)" in gap["unfitted"]["4"]


def test_a_law_without_a_mono_plan_fills_as_before():
    law = {"decode": {"8": _vector(2.0), "16": _vector(4.0)}}
    fill_rungs(law, [12])
    assert law["decode"]["12"]["coefficients"]["step"] == pytest.approx(3.0)
    assert "mono" not in law["decode"]["12"]


def _sample(rung, launch, plan=DEP8):
    key = {"engine": {launch_features.GRAPHS: {"mono": _recorded(plan)}}}
    return SimpleNamespace(
        view=decode(rung), launch=launch, provenance={"config": key, "run": "r"}
    )


def test_a_fit_states_each_rungs_route_as_its_steps_took_it():
    samples = [
        _sample(2, mono.features(("mono", "mono"))),
        _sample(3, mono.features(("mono", "std"))),
        _sample(7, {}),  # no recorded route: its view's
    ]
    plan = _mono_plan(samples)
    assert plan == mono.routing_of(_recorded(DEP8))
    assert _mono_routes(samples, plan, draft=False) == {
        "2": {"mono"},
        "3": {"mono"},
        "7": {"mega"},
    }
    assert _mono_routes(samples, plan, draft=True)["3"] == {"std"}
    assert _mono_routes(samples, None, draft=False) == {}
    with pytest.raises(ValueError, match="2 DeepSeek-V4.1 mono plans"):
        _mono_plan([*samples, _sample(2, {}, plan=TP8)])
