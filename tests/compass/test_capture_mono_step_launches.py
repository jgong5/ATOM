# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass trace ops` on DeepSeek-V4.1-Flash with its mono decode on, at
gfx950: at the deployment the high-interactivity (hi) path serves (TP4,
DSpark's five drafts, a bf16 KV cache, the FP4 index cache), and under DP
attention over two ranks, where ATOM's own mono decode binds no peer
embedding and writes its step metadata first.

The hi runner's ring invalidation, begin-step and end-step, its in-graph
post-verify, and the step metadata ATOM's mono decode writes each take the
forward's `BatchStep` and launch a kernel. A leaf holding the step holds its
numpy fields, which no contract does, so the capture would refuse it by name;
each reached launch passes its kernel the step's fields instead.
"""

import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from child_stderr import last_line
from test_capture_ir import MAIN
from test_capture_step_objects import (
    PAGES,
    RATIO,
    _geometry,
    _held,
    _host_step,
    _on_device,
)
from test_capture_v41_flash import CONFIG, TREE
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from compass.engines.atom.capture import driverless, forward
from compass.pricing.op import ir

ENGINE = " -- --kv_cache_dtype bf16 --index-cache-dtype"
HI = " --method dspark --num-speculative-tokens 5 --max-model-len 65536"
#: Each deployment by its TP and `trace` arguments: the hi path's at one
#: request (six rows, a width it serves), and DP attention's.
DEPLOYMENTS = {
    "hi": (4, f"--width 1{ENGINE} fp4{HI}"),
    "dp_attention": (2, f"--width 16{ENGINE} fp8 --enable-dp-attention"),
}
MONO = "atom.models.deepseek_v41.mono"
#: The mono functions that take the forward's step: each the leaf a capture
#: refuses by name when it launches its kernel itself.
STEP_LAUNCHES = (
    f"{MONO}.hi_runner:HiLayers.invalidate",
    f"{MONO}.hi_runner:HiLayers.begin_step",
    f"{MONO}.hi_runner:HiLayers._end_step",
    f"{MONO}.round.post_verify:PostVerify.launch",
    f"{MONO}.step_meta:write_step_meta",
)
LAUNCHER = f"{MONO}.step_meta:_launch_step_meta"


def _trace(root, tp, argv):
    """`trace ops --tp <tp> --arch gfx950` over `argv` in a process of its
    own, on V4.1-Flash's config.json and a shard that holds no tensor."""
    (root / "model").mkdir()
    (root / "model" / "config.json").write_bytes(CONFIG.read_bytes())
    shard = root / "model" / "model-00001-of-00001.safetensors"
    shard.write_bytes(struct.pack("<Q", 2) + b"{}")
    command = ["trace", "ops", "--model", str(root / "model"), "--tp", str(tp)]
    command += ["--arch", "gfx950", "--store", str(root / "store"), *argv.split()]
    return subprocess.run(
        [sys.executable, "-c", MAIN, *command],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
        cwd=TREE,
        env={**os.environ, "PYTHONPATH": str(TREE)},
    )


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    """Each deployment's finished `trace`, all at once."""
    roots = [tmp_path_factory.mktemp(name) for name in DEPLOYMENTS]
    with ThreadPoolExecutor(len(DEPLOYMENTS)) as pool:
        done = pool.map(lambda r, d: _trace(r, *d), roots, DEPLOYMENTS.values())
        return dict(zip(DEPLOYMENTS, done))


@pytest.mark.parametrize("deployment", list(DEPLOYMENTS))
def test_a_mono_capture_refuses_no_launch_for_the_step_it_takes(deployment, traces):
    done = traces[deployment]

    log = done.stdout + done.stderr
    assert "V4.1 mono decode on" in log, log[-4000:]
    # A capture that stops names the leaf it refused on its last line.
    refusal = last_line(done.stderr) if done.returncode else ""
    refused = [
        name
        for name in STEP_LAUNCHES
        if refusal.startswith(f"compass trace ops: {name} ")
    ]
    assert not refused, refusal


def test_the_step_metadata_leaf_holds_the_step_s_tensors_and_scalars(request, tmp_path):
    if "COMPASS_ARCH_DECLARED" not in os.environ:
        # The patches import aiter, which needs an arch declared: once per
        # process, so in a process of its own.
        env = {**os.environ, "COMPASS_ARCH_DECLARED": "1"}
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            + [f"{__file__}::{request.node.name}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-4000:]
        return
    driverless.install(str(tmp_path), "gfx950")
    from atom.models.deepseek_v41.mono.step_meta import KMETA, write_step_meta
    from atom.mono.plan.execution import BLOCKS

    def empty(*shape):
        return torch.empty(*shape, dtype=torch.int32, device="cuda")

    geometry = _geometry()
    window = geometry.window(1, PAGES)
    recorder = forward._Recorder({}, driverless.driverless_mode(ShapeEnv()))
    traces = []
    with forward._patches(recorder):
        # A decode step at each context, its rows' FP4 walk plan split over
        # TP2, as rank 1 writes it.
        for context in forward.CONTEXTS:
            host = _host_step(geometry, context)
            with recorder.fake_mode, recorder:
                step = _on_device(host)
                rows = step.positions.shape[0]
                meta = empty(rows), empty(rows, KMETA)
                plans = {RATIO: empty(BLOCKS + rows, 4)}
                args = step, geometry, window, *meta, plans, (0, rows), 2, 1
                for _ in range(2):  # the untraced steps find the launcher
                    write_step_meta(*args)
                recorder.start()
                recorder.on = True
                write_step_meta(*args)
            recorder.on = False
            traces.append(recorder.items)
        items = forward._affine(f"decode B={rows}", *traces)
        [leaf] = [op for _, op in items if op.kind is ir.NodeKind.OPAQUE_LEAF]
        with recorder.fake_mode:
            replayed = recorder._replay(leaf)

    assert leaf.name == LAUNCHER
    # Each argument the same at both contexts, and none of it the step.
    moving = [(slot, value) for slot, value in leaf.args if not _held(value)]
    assert not moving, moving
    assert replayed == ["triton._step_meta_kernel"]
