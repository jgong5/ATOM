# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a simulated DeepSeek-V4.1-Flash 1P1D under MegaMoE builds on no device:
ROCm/ATOM's P/D recipe, a DEP4 prefill into a DEP8 decode, both sides on
`--moe-backend mega`.

Two MegaMoE steps of a start run before any forward, and a simulated start
runs both. Building each MoE layer asks AITER whether its fused MegaMoE route
serves the layer's layout, which reads the device's arch: a process that
declares its arch answers as that arch, where one without a device has no arch
to read. And each layer's post-load hook lays out MegaMoE's own copies of the
routed experts and releases the checkpoint's, which on the meta device leaves
the parameter storages a real MegaMoE start holds.
"""

import importlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_weights_meta_build import _built
from torch import nn

#: DeepSeek-V4.1-Flash's MoE layout, as its config.json states it.
HIDDEN, INTER, EXPERTS, TOPK, SWIGLU_LIMIT = 5120, 2304, 384, 6, 10.0
#: One DEP8 decode rank's routed experts.
LOCAL = EXPERTS // 8

#: Run where aiter imports as a simulated server's does (`drive.on_arch`).
ROUTE = f"""
from compass.engines.atom.drive.on_arch import declare
declare("gfx950")
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import fused_layout_supported
from atom.model_ops.fused_moe.flydsl_mega_experts import mega_builds_fused_route

print(get_gfx_runtime())
for world in (4, 8):
    layout = dict(world_size=world, model_dim={HIDDEN}, inter_dim={INTER},
        experts={EXPERTS}, topk={TOPK}, quant="a8w4", swiglu_limit={SWIGLU_LIMIT})
    print(mega_builds_fused_route(**layout) == fused_layout_supported(arch="gfx950", **layout))
"""


@pytest.mark.skipif(torch.cuda.is_available(), reason="a driver answers its own arch")
def test_a_declared_process_asks_megamoes_route_as_its_arch_and_lives():
    done = subprocess.run(
        [sys.executable, "-c", ROUTE],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.splitlines()[-3:] == ["gfx950", "True", "True"]


def _meta(*shape, dtype=torch.uint8):
    return nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)


@pytest.fixture
def moe(monkeypatch):
    """ATOM's MoE module, as a start on `--moe-backend mega` with expert
    parallelism, which MegaMoE runs under, and no sequence parallelism sees
    its config. aiter's Triton probe answers the declared arch: there is no
    device to probe at import."""
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "_CACHED_ARCH", arch_info._CACHED_ARCH or "gfx950")
    moe = importlib.import_module("atom.model_ops.moe")
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(moe_backend="mega", enable_expert_parallel=True),
    )
    monkeypatch.setattr(moe, "sp_is_enabled", lambda: False)
    return moe


def _mega_experts(moe):
    """One DEP8 decode rank's MXFP4 experts on MegaMoE, its buffers as ATOM's
    MXFP4 method creates them: w13 gate and up rows, two FP4 values a byte, a
    scale a 32-column block."""
    from aiter import dtypes

    from atom.model_ops.fused_moe.expert_layout import SharedExpertMode

    layer = object.__new__(moe.FusedMoE)
    nn.Module.__init__(layer)
    layer.online_quant, layer.shared_expert_staging = False, None
    layer.w13_bias = layer.w2_bias = None
    layer.local_num_experts = LOCAL
    layer.expert_layout = SimpleNamespace(mode=SharedExpertMode.NONE)
    layer.w13_weight = _meta(LOCAL, 2 * INTER, HIDDEN // 2, dtype=dtypes.fp4x2)
    layer.w13_weight_scale = _meta(LOCAL, 2 * INTER, HIDDEN // 32)
    layer.w2_weight = _meta(LOCAL, HIDDEN, INTER // 2, dtype=dtypes.fp4x2)
    layer.w2_weight_scale = _meta(LOCAL, HIDDEN, INTER // 32)
    method = object.__new__(moe.MegaMxfp4MoEMethod)
    method.static_input_scales = False
    layer.quant_method = method
    return layer


def test_a_mega_moe_layer_built_on_meta_holds_megas_copies_and_the_scales(
    monkeypatch, tmp_path, moe
):
    """The meta build's weights are the parameter storages a real MegaMoE
    start holds, the scales alone; MegaMoE's copies are plain attributes, the
    load residue a real start's readings carry."""

    class Holding(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.experts = _mega_experts(moe)

    runner = _built(monkeypatch, tmp_path, Holding)
    experts = runner.model.tree.experts
    copies = {
        name: getattr(experts, name)
        for name in ("_mega_w1", "_mega_w1_scale", "_mega_w2", "_mega_w2_scale")
    }
    assert all(t.is_meta for t in copies.values())
    assert {name: tuple(t.shape) for name, t in copies.items()} == {
        "_mega_w1": (LOCAL, 2 * INTER, HIDDEN // 2),
        "_mega_w1_scale": (LOCAL * 2 * INTER, HIDDEN // 32),
        "_mega_w2": (LOCAL, HIDDEN, INTER // 2),
        "_mega_w2_scale": (LOCAL * HIDDEN, INTER // 32),
    }
    assert experts.w13_weight.numel() == experts.w2_weight.numel() == 0
    weights = runner.compass_readings.peak_torch.terms[0]
    assert weights.nbytes == LOCAL * 2 * INTER * HIDDEN // 32 + LOCAL * HIDDEN * (
        INTER // 32
    )
