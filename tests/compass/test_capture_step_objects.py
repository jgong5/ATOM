# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's index, window and compress launches hold no per-step object.

`fill_step_indptrs`, `build_window_rows`, `build_indices`,
`rope_quant_window` and `norm_rope_quant_window` take a `BatchStep`, and
`fused_compress_attn` a `CompressPlan`, whose host state moves with the
context: the requests and their positions, numpy arrays, a plan's live
boundary count. Each passes the fields its kernel reads to a launcher, which
is the leaf. A decode of 16 requests runs here through them at both
`CONTEXTS`, as capture traces a decode shape, on steps and plans ATOM's own
producers build at each context. Compass off, `norm_rope_quant_window`'s
kernel launches with the grid and arguments it launched with before.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy
import pytest
import torch
from test_capture_packed_window import _same
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from compass.engines.atom.capture import driverless, forward
from compass.pricing.op import ir
from compass.pricing.op.ir.nodes import Reduced

INDICES = "atom.model_ops.attentions.deepseek_v41.indices"
ROPE_WINDOW = "atom.model_ops.deepseek_v41.rope_window"
#: Each launcher, in the order the forward below reaches it, and the kernels
#: its replay launches.
LAUNCHERS = {
    f"{INDICES}:_launch_indptr_scan": ["triton._indptr_scan_all"],
    f"{ROPE_WINDOW}:_launch_rope_window": ["triton._rope_window_kernel"],
    f"{ROPE_WINDOW}:_launch_norm_rope_window": ["triton._norm_rope_window_kernel"],
    "atom.model_ops.v4_kernels.fused_compress:_launch_fused_compress": [
        "triton._fused_compress_attn_kernel"
    ],
    f"{INDICES}:_launch_indices": ["triton._indices"],
    f"{INDICES}:_launch_window_rows": ["triton._window_rows"],
}
WINDOW_PARAMS = "atom.model_ops.attentions.pool_layout.v4_pool_geometry:WindowParams"
REQUESTS, COLUMNS, PAGES = 16, 8, 64
HEADS, HEAD_DIM, ROPE_DIM, RATIO = 16, 512, 64, 2
#: V4.1-Flash's query latent, which `norm_rope_quant_window` normalizes.
Q_DIM = 1280


def _geometry():
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )

    return V41PoolGeometry(
        4,
        ((1, 1), (2, RATIO)),
        256,
        128,
        HEAD_DIM,
        128,
        layer_ratios=(0, 1, RATIO),
        index_topk=512,
        index_block_rows=8,
    )


def _host_step(geometry, context):
    """A decode step of `REQUESTS` rows at `context` and its compress plans,
    staged on the host into fixed-width buffers as the serving builder stages
    them."""
    from atom.model_ops.attentions.deepseek_v41.metadata import (
        RequestSpan,
        prepare_batch_step,
        visible_buffer_name,
    )
    from atom.model_ops.v4_kernels import make_compress_plans
    from atom.utils import CpuGpuBuffer

    def buffer(*shape):
        return CpuGpuBuffer(*shape, dtype=torch.int32, device="cpu", pin_memory=False)

    ratios = (1, RATIO)
    buffers = {
        "positions": buffer(REQUESTS),
        "cu_seqlens_q": buffer(REQUESTS + 1),
        "batch_id_per_q_token": buffer(REQUESTS),
        "block_tables": buffer(REQUESTS, COLUMNS),
        **{visible_buffer_name(ratio): buffer(REQUESTS) for ratio in ratios},
    }
    pages = -(-context // geometry.block_size)
    spans = tuple(RequestSpan(i, context - 1, i, 1, i) for i in range(REQUESTS))
    step = prepare_batch_step(
        spans,
        "cpu",
        block_tables=[[i * COLUMNS + j for j in range(pages)] for i in range(REQUESTS)],
        buffers=buffers,
        max_q_len=1,
        ratios=ratios,
    )
    step.plans = make_compress_plans(
        numpy.ones(REQUESTS, dtype=numpy.int32),
        numpy.full(REQUESTS, context, dtype=numpy.int32),
        geometry.compress_ratios,
        plan_buffers={
            ratio: {
                "compress": buffer(4 * REQUESTS, 4),
                "write": buffer(4 * REQUESTS, 4),
            }
            for ratio in ratios
        },
        running_bs=REQUESTS,
        max_q_len=1,
        extra_write=0,
    )
    return step


def _on_device(step):
    """`step` with its tensors and its plans' as the device's, faked."""

    def device(tensor):
        return torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device="cuda"
        )

    for name in ("positions", "cu_seqlens_q", "slots", "batch_ids", "block_tables"):
        setattr(step, name, device(getattr(step, name)))
    step.visible = {ratio: device(t) for ratio, t in step.visible.items()}
    for plan in step.plans.values():
        plan.compress_plan_gpu = device(plan.compress_plan_gpu)
        plan.write_plan_gpu = device(plan.write_plan_gpu)
    # The cache's fixed zeros (`PagedAttentionCache.begin_step`).
    step.swa_replay_start = step.swa_cached_until = torch.zeros(
        REQUESTS, dtype=torch.int32, device="cuda"
    )
    return step


def _norms(empty):
    """Q's RMSNorm and the KV row's as `norm_rope_quant_window` reads them, a
    weight built by `empty` and an eps each."""
    return (
        SimpleNamespace(weight=empty(Q_DIM), eps=1e-6),
        SimpleNamespace(weight=empty(HEAD_DIM), eps=1e-5),
    )


def _planes(empty):
    """An FP8 ring's data and scale planes, built by `empty`, as
    `PagedAttentionCache.ring_view` splits them."""
    return tuple(
        empty(PAGES * 1024, width, dtype=torch.uint8)
        for width in (HEAD_DIM, HEAD_DIM // 32)
    )


def _forward(geometry, step):
    """A layer's index, window and compress work on `step`, in a decode's
    order: the indptrs, the ring write, the boundary compress, then the
    selection's indices and the window's rows."""
    from atom.model_ops.attentions.deepseek_v41.indices import (
        build_indices,
        build_window_rows,
        fill_step_indptrs,
    )
    from atom.model_ops.deepseek_v41.rope_window import (
        norm_rope_quant_window,
        rope_quant_window,
    )
    from atom.model_ops.v4_kernels.fused_compress import fused_compress_attn

    def empty(*shape, dtype=torch.int32):
        return torch.empty(*shape, dtype=dtype, device="cuda")

    bf16, f32, window = torch.bfloat16, torch.float32, geometry.window(1, PAGES)
    rope = empty(4096, ROPE_DIM // 2, dtype=bf16)
    indptrs = fill_step_indptrs(
        step,
        geometry,
        {r: (empty(REQUESTS + 1), empty(REQUESTS + 1)) for r in geometry.layer_ratios},
    )
    rope_quant_window(
        empty(REQUESTS, HEADS, HEAD_DIM, dtype=bf16),
        empty(REQUESTS, HEAD_DIM, dtype=bf16),
        rope,
        rope,
        step.positions,
        rope_dim=ROPE_DIM,
        ring=(empty(PAGES * 1024, HEAD_DIM, dtype=bf16), step, window),
    )
    # gfx950's, beside its fused attention: both norms, the row to an FP8 ring
    norm_rope_quant_window(
        empty(REQUESTS, Q_DIM, dtype=bf16),
        empty(REQUESTS, HEAD_DIM, dtype=bf16),
        *_norms(lambda *shape: empty(*shape, dtype=bf16)),
        rope,
        rope,
        step.positions,
        rope_dim=ROPE_DIM,
        ring=(_planes(empty), step, window),
    )
    plan = step.plans[RATIO]
    rows = plan.compress_plan_gpu.shape[0]
    fused_compress_attn(
        kv_in=empty(REQUESTS, HEAD_DIM, dtype=f32),
        score_in=empty(REQUESTS, HEAD_DIM, dtype=f32),
        kv_state=empty(REQUESTS, geometry.compress_ring_slots, HEAD_DIM, dtype=f32),
        score_state=empty(REQUESTS, geometry.compress_ring_slots, HEAD_DIM, dtype=f32),
        plan=plan,
        state_slot_mapping=step.slots,
        ape=empty(RATIO, HEAD_DIM, dtype=f32),
        rms_weight=empty(HEAD_DIM, dtype=f32),
        rms_eps=1e-20,
        cos_cache=rope,
        sin_cache=rope,
        kv_cache=None,
        block_tables=None,
        k_per_block=0,
        overlap=False,
        ratio=RATIO,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_DIM,
        quant_mode="none",
        latent_out=empty(rows, HEAD_DIM, dtype=bf16),
    )
    selected = empty(REQUESTS, geometry.batch_topk(RATIO))
    _, _, _, eptr = build_indices(
        selected, indptrs[RATIO], step, geometry, window, 2, RATIO
    )
    build_window_rows(step, geometry, window, eptr)


def _held(value):
    """Whether `value` is a tensor, a scalar, a tuple of them or a window's
    five scalars, and so the same at both contexts by being itself."""
    if isinstance(value, tuple):
        return all(map(_held, value))
    if isinstance(value, Reduced):
        return value.cls == WINDOW_PARAMS and all(
            type(v) is int for _, v in value.state
        )
    return value is None or isinstance(value, (ir.Tensor, bool, int, float, str))


def _own_process(request):
    """Run the calling test again in a process of its own: the patches and
    the launches import aiter, which needs an arch declared, once per
    process. True in the parent, which then has nothing left to do."""
    if "COMPASS_ARCH_DECLARED" in os.environ:
        return False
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
    return True


@pytest.mark.parametrize("sink", ["ring", "planes"])
def test_compass_off_the_norm_window_launches_with_the_grid_and_arguments_it_had(
    request, tmp_path, monkeypatch, sink
):
    """A decode's row to its FP8 ring at the step's fields the kernel reads,
    or a prefill's to the attention's planes, long enough that Q splits into
    a tile and a tail."""
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    from triton.runtime.jit import JITFunction

    from atom.model_ops.deepseek_v41 import rope_window

    launched = []

    def run(kernel, *args, grid, warmup, **kwargs):
        launched.append((kernel, grid, args, kwargs))

    monkeypatch.setattr(JITFunction, "run", run)
    bf16, geometry, ring = torch.bfloat16, _geometry(), sink == "ring"
    window = geometry.window(1, PAGES)
    q_norm, kv_norm = _norms(lambda *shape: torch.randn(*shape, dtype=bf16))
    cos, sin = (torch.randn(4096, ROPE_DIM // 2, dtype=bf16) for _ in range(2))
    values = scales = None
    if ring:
        step, planes = _host_step(geometry, forward.CONTEXTS[0]), _planes(torch.empty)
        tokens, sinks = REQUESTS, {"ring": (planes, step, window)}
    else:
        tokens = rope_window._NORM_PREFILL_MIN_TOKENS
        rows = torch.empty(tokens, HEAD_DIM + HEAD_DIM // 32, dtype=torch.uint8)
        values = rows[:, :HEAD_DIM].view(torch.float8_e4m3fn)
        scales = rows[:, HEAD_DIM:].view(torch.float8_e8m0fnu)
        sinks = {"values": values, "scales": scales}
    q = torch.randn(tokens, Q_DIM, dtype=bf16)
    kv = torch.randn(tokens, HEAD_DIM, dtype=bf16)
    positions = torch.arange(tokens, dtype=torch.int32)

    got = rope_window.norm_rope_quant_window(
        q, kv, q_norm, kv_norm, cos, sin, positions, rope_dim=ROPE_DIM,
        q_amax_floor=0.5, **sinks,
    )  # fmt: skip

    # Each argument as the kernel took it before its launcher, in its order.
    fields = (step.batch_ids, step.cu_seqlens_q, step.slots) if ring else (None,) * 3
    expected = (
        q, kv, q_norm.weight, kv_norm.weight, got[0], got[1].view(torch.uint8),
        cos, sin, positions,
        values, None if ring else scales.view(torch.uint8),
        0 if ring else values.stride(-2), 0 if ring else scales.stride(-2),
        *(planes if ring else (None, None)), *fields,
        window.ring_start if ring else 0,
        q.stride(0), kv.stride(0), q_norm.eps, kv_norm.eps,
    )  # fmt: skip
    # Q's 1280 columns split into 1024 and a 256-wide tail on a long prefill.
    constants = {
        "KQ": Q_DIM,
        "BLOCK_KQ": 2048 if ring else 1024,
        "SPLIT_Q": not ring,
        "Q_AMAX_FLOOR": 0.5,
        "D": HEAD_DIM,
        "ROPE": ROPE_DIM,
        "RING_SLOTS": window.ring_slots if ring else 1,
        "SLOT_ROWS": window.slot_rows if ring else 0,
        "RING_STRIDE": window.ring_stride if ring else 1,
        "RUN_ROWS": window.run_rows if ring else 0,
        "EMIT_PACKED": not ring,
        "WRITE_RING": ring,
        "PLANAR_RING": ring,
        "num_warps": 4 if ring else 1,
    }
    [(kernel, grid, args, kwargs)] = launched
    assert kernel is rope_window._norm_rope_window_kernel
    assert grid == (tokens,) and kwargs == constants
    assert len(args) == len(expected)
    for slot, (arg, want) in enumerate(zip(args, expected)):
        assert _same(arg, want), (slot, arg, want)


def test_v41_s_step_objects_stay_out_of_the_leaves_that_launch_its_kernels(
    request, tmp_path
):
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    geometry = _geometry()
    recorder = forward._Recorder({}, driverless.driverless_mode(ShapeEnv()))
    traces, steps = [], []
    with forward._patches(recorder):
        for context in forward.CONTEXTS:
            steps.append(_host_step(geometry, context))
            with recorder.fake_mode, recorder:
                step = _on_device(steps[-1])
                for _ in range(2):  # the untraced steps find the launchers
                    _forward(geometry, step)
                recorder.start()
                recorder.on = True
                _forward(geometry, step)
            recorder.on = False
            traces.append(recorder.items)
        items = forward._affine("decode B=16", *traces)
        leaves = [op for _, op in items if op.kind is ir.NodeKind.OPAQUE_LEAF]
        with recorder.fake_mode:
            replays = {op.name: recorder._replay(op) for op in leaves}

    # What the launches no longer take moves: the requests' positions, and a
    # ratio-2 plan's boundary count, every row at one context and none at the
    # other.
    first, second = steps
    assert first.requests != second.requests
    assert first.plans[RATIO].num_compress != second.plans[RATIO].num_compress
    assert [op.name for op in leaves] == list(LAUNCHERS)
    for op in leaves:
        moving = [(slot, value) for slot, value in op.args if not _held(value)]
        assert not moving, (op.name, moving)
    assert replays == LAUNCHERS
