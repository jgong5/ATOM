# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`build_backend` builds a run file's step linear law and step grid, at each
site that builds one, as the site's own constructor gave for the same fixture."""

from types import SimpleNamespace

import pytest
from test_backend_step_grid import B37, decode
from test_backend_step_linear import IN_HULL, _installed, law, view
from test_memory_readings import META_8B
from test_registry import same
from test_run_step_grid import KEY, deployment, publish, run_file

from compass.cost.deployment import Deployment
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.pricing import (
    StepGridBackend,
    StepLinearBackend,
    StepLinearLaw,
    build_backend,
)
from compass.pricing.roofline.step_roofline import (
    StepFallbackBackend,
    StepRooflineBackend,
)
from compass.pricing.step.calib import columns
from compass.pricing.step.calib.engine import Law


def test_the_runner_s_step_linear(monkeypatch, tmp_path):
    installed = _installed(monkeypatch, tmp_path, step_linear=law())

    same(installed, StepLinearBackend(StepLinearLaw(law())), IN_HULL)


def test_the_runner_s_step_grid_with_the_roofline_below(monkeypatch, tmp_path):
    r = deployment(tmp_path)
    publish(tmp_path, r)
    run_file(tmp_path, monkeypatch)

    compass_run.runner(r, META_8B)

    assert type(r.compass_backend) is StepFallbackBackend
    assert type(r.compass_backend.first) is StepGridBackend
    assert type(r.compass_backend.roofline) is StepRooflineBackend
    # Rung 48's cell, as the base priced it.
    assert r.forward(decode(B37)).predicted_s == 8897.5e-6


def test_the_least_output_step_of_a_law():
    least = StepLinearBackend(StepLinearLaw(law())).least_output_step_s()

    assert topology.least_output_step({"step_linear": law()}) == least


def test_the_bare_law_that_parity_and_accuracy_price_by():
    """`parity.recurrence` and `step.accuracy` build a law at `Deployment()`."""
    same(
        build_backend({"step_linear": law()}, Deployment()),
        StepLinearBackend(StepLinearLaw(law())),
        IN_HULL,
    )


def test_calib_s_ones_at_a_dp_group():
    built = columns._ones("decode", tuple(columns.DECODE), None, (), None, dp=2)

    same(built, StepLinearBackend(built.law, dp=2), [view((1, 900, True))])


def test_calib_s_law_at_a_dp_group():
    step = Law(law(), None, dp=2)

    same(step.backend, StepLinearBackend(StepLinearLaw(step.params), dp=2))


def test_a_run_file_s_step_grid_entry_naming_a_digest_is_checked(monkeypatch, tmp_path):
    """Only grading reads a bundle back unchecked, at `Deployment.grid_digest`."""
    entry = publish(tmp_path, deployment(tmp_path))
    grid = {"store": str(tmp_path / "store"), **KEY, "digest": entry.digest}
    run_file(tmp_path, monkeypatch, step_grid=grid)
    dp2 = SimpleNamespace(
        data_parallel_size=2, data_parallel_rank=0, pipeline_parallel_rank=0
    )

    with pytest.raises(ValueError, match="this run has data_parallel_size 2"):
        compass_run.runner(deployment(tmp_path, parallel_config=dp2), META_8B)
