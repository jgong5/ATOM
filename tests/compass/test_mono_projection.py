# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated runner's DeepSeek-V4.1 mono route on its steps' views.

`run._mono_plan` gives a runner the plan summary of its engine config on its
machine's arch (`run.mono_plan.plan_of`); `projection.batch_view` builds the
view a runner without a plan builds, the deployment's provider under the plan
(`features.Mono`) routes it, and a simulated record's line states its route
(`mono`). ATOM's own scheduler drives the steps.
"""

from types import SimpleNamespace

import pytest
import test_parity_record
from test_mono_route import DEP8, TP8
from test_runner_projection import _drive, runner, view

from compass.cost.records import read
from compass.engines.atom import features as mono
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import mono_plan


def test_a_runner_with_a_plan_builds_the_plain_view_its_provider_routes():
    steps = _drive()
    assert any(not s.batch.total_seqs_num_prefill for s in steps)
    routed_by = mono.provider(None).routed(TP8)
    for step in steps:
        plain = view(step.batch, runner())
        routed_runner = runner()
        routed_runner.compass_mono = TP8
        assert view(step.batch, routed_runner) == plain
        assert routed_by.route(plain) == mono.route(TP8, plain) is not None


def test_a_simulated_runner_routes_by_its_configs_plan_on_its_machines_arch(
    monkeypatch,
):
    asked = []

    def plan_of(config, arch):
        asked.append(arch)
        return DEP8

    monkeypatch.setattr(mono_plan, "plan_of", plan_of)
    machine = SimpleNamespace(value=lambda name: {"device.arch": "gfx950"}[name])
    assert compass_run._mono_plan({}, object(), machine) == DEP8
    assert asked == ["gfx950"]


class _Routed(test_parity_record._Runner):
    """The simulated runner of `test_parity_record`, routing by TP8's plan."""

    def __init__(self, config, rank=0):
        super().__init__(config, rank)
        self.compass_mono = TP8


@pytest.mark.usefixtures("unpriced")
def test_a_simulated_record_states_each_steps_route(tmp_path, monkeypatch):
    monkeypatch.setattr(test_parity_record, "_Runner", _Routed)
    test_parity_record._drive(tmp_path, monkeypatch, {0: [0, 1]})
    lines = read(tmp_path)[0]
    # a replayed decode of two requests (12 rows) runs mono, its draft's block
    # too; a prefill step the original path, its draft's block mono
    assert {tuple(line["mono"]) for line in lines if line["rung"]} == {("mono",) * 2}
    assert {tuple(line["mono"]) for line in lines if not line["rung"]} == {
        ("std", "mono")
    }
