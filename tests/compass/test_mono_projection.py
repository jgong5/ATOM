# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated runner's DeepSeek-V4.1 mono route on its steps' views.

`run._mono_plan` gives a runner the plan summary of its engine config on its
machine's arch (`backends.mono.plan_of`), none under
`backends.mono.ROUTE_ENV` ``0``; `projection.batch_view` then states each
step's route on its view (`BatchView.mono`), the view otherwise the one a
runner without a plan builds. ATOM's own scheduler drives the steps.
"""

import dataclasses
from types import SimpleNamespace

from test_mono_route import DEP8, TP8
from test_runner_projection import _drive, runner, view

from atom.compass import run as compass_run
from atom.compass.backends import mono


def test_a_runner_with_a_plan_states_each_steps_route_on_its_view():
    steps = _drive()
    assert any(not s.batch.total_seqs_num_prefill for s in steps)
    for step in steps:
        plain = view(step.batch, runner())
        assert plain.mono is None
        routed_runner = runner()
        routed_runner.compass_mono = TP8
        routed = view(step.batch, routed_runner)
        assert routed.mono == mono.route(TP8, plain)
        assert dataclasses.replace(routed, mono=None) == plain


def test_a_simulated_runner_routes_by_its_configs_plan_on_its_machines_arch(
    monkeypatch,
):
    asked = []

    def plan_of(config, arch):
        asked.append(arch)
        return DEP8

    monkeypatch.setattr(mono, "plan_of", plan_of)
    machine = SimpleNamespace(value=lambda name: {"device.arch": "gfx950"}[name])
    assert compass_run._mono_plan({}, object(), machine) == DEP8
    assert asked == ["gfx950"]
    monkeypatch.setenv(mono.ROUTE_ENV, "0")
    assert compass_run._mono_plan({}, object(), machine) is None
