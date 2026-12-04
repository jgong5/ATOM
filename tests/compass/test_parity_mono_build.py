# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono builds: every width built before
it serves (`parity.mono.prebuild`, under `backends.mono.PREBUILD_ENV`) and
every build timed (`parity.mono.install`), which run.json names: a build after
serving began is a JIT compile (`drive.aiter_jit.mono_compiles`), and each DP
rank's prebuild is stated (`aiter_jit.mono_prebuild`).
"""

import json
import time

from test_launch_features_mono import _runner

from atom.compass.backends import mono
from atom.compass.drive import aiter_jit


def test_the_prebuild_builds_every_routed_width_in_order_and_writes_it(
    monkeypatch, tmp_path
):
    from atom.compass.parity import mono as parity_mono

    runner, target, draft = _runner(monkeypatch, tmp_path)
    assert parity_mono.prebuild(runner) is None  # the switch is off
    monkeypatch.setenv(mono.PREBUILD_ENV, "1")
    out = parity_mono.prebuild(runner)
    assert target._mono.calls == list(range(1, 49))
    assert draft._mono.calls == [5, 10]
    assert out["target"]["held"] == list(range(1, 49))
    written = json.loads((tmp_path / "mono_prebuild.dp3.json").read_text())
    assert written["draft"] == {
        "on": True,
        "widths": [5, 10],
        "held": [5, 10],
        "refused": [],
    }
    assert aiter_jit.mono_prebuild(tmp_path) == {"dp3": written}


def test_every_build_is_timed_and_one_after_serving_is_a_jit_compile(
    monkeypatch, tmp_path
):
    from atom.compass.parity import mono as parity_mono
    from atom.mono.runtime import step_kernels

    runner, target, draft = _runner(monkeypatch, tmp_path)
    monkeypatch.setattr(parity_mono, "_SINKS", {})
    monkeypatch.setattr(
        step_kernels.StepKernels, "_gated", lambda self, step: "launchers"
    )
    parity_mono.install(runner)
    gated = step_kernels.StepKernels._gated
    gated(target._mono.runner.kernels, 18)
    serving = time.time_ns()
    gated(draft._mono.runner.kernels, 15)
    lines = (tmp_path / "mono_builds.dp3.jsonl").read_text().splitlines()
    assert [json.loads(x)["runner"] for x in lines] == ["target", "draft"]
    compiles = aiter_jit.mono_compiles(tmp_path, serving)
    assert [c["name"] for c in compiles] == ["mono draft step 15"]
    assert compiles[0]["compiler"] == aiter_jit.MONO
    monkeypatch.setattr(aiter_jit, "_roots", lambda: {})
    builds = aiter_jit.builds_since(serving, tmp_path)
    assert builds["aiter_jit_builds"] == ["mono draft step 15"]
    assert aiter_jit.builds_since(serving) == {}
