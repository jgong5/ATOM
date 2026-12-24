# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's DSpark draft-KV tail under a drafted capture, with no device.

`fused_draft_kv_tail` takes the forward's `BatchStep`, whose `request_*`
fields are numpy arrays that no graph holds, and passes the fields its kernel
reads to a launcher, which is the leaf (the ruling on #2446, extended by the
ruling on #4392). Compass off, `_fused_draft_kv_tail_kernel` launches with the
grid and arguments it launched with before; `compass trace ops` traces a
drafted decode under `--kv_cache_dtype fp8`, its tail one leaf holding no
step; and `compass measure ops`, rehearsed off the card
(`v41_ops_rehearsal.py`), binds the leaf's ring pointers, each stage's layer
among them and the step's rows by name to the bench cache's.
"""

import os
import shutil
import subprocess
import sys

import pytest
import torch
from test_bench_ops_v41_rehearsal import HARNESS, _run
from test_capture_ir import _ops
from test_capture_mi455_cells import _trace
from test_capture_packed_window import _geometry, _host_step, _same
from test_capture_v41_flash import TEXT
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from compass.engines.atom.capture import driverless

#: A drafted decode of 16 rows writing its stages' FP8 windows.
ATOM = "--kv_cache_dtype fp8 --index-cache-dtype fp8"
ATOM += " --method dspark --num-speculative-tokens 5"
SHAPE, DECODE = "--width 16", "decode B=16"
TAIL = "atom.model_ops.deepseek_v41.dspark:_launch_draft_kv_tail"
#: The step's rows the tail writes to its stages' rings, by slot, and the
#: buffer `measure ops` binds each of them and the ring pointers to.
STEP = {
    "step_positions": "positions",
    "batch_ids": "batch_ids",
    "cu_seqlens_q": "cu_seqlens_q",
    "slots": "slots",
}
NAMES = {slot: f"step.{field}" for slot, field in STEP.items()}
NAMES["window_ptrs"] = "attn_metadata_builder.cache.window_ptrs"
NAMES["window_layers"] = "window_target.layers"
#: The drafter's stages: the cache's layers past the target's, each its ring.
TARGET_LAYERS = TEXT["num_hidden_layers"]
STAGES = tuple(range(TARGET_LAYERS, TARGET_LAYERS + TEXT["num_nextn_predict_layers"]))


#: The test again in a process that declares gfx950 before aiter loads, as
#: Compass's runs declare theirs (`on_arch`): upstream's blockscale
#: quantization reads aiter's fp8 dtype at import, uint8 with no device.
ON_ARCH = ("-m", "compass.engines.atom.drive.on_arch", "gfx950", "-m", "pytest")


def _own_process(request):
    """Run the calling test again in a process of its own, with an arch
    declared there: importing the tail imports aiter, which needs one, once
    per process. True in the parent, which then has nothing left to do."""
    if "COMPASS_ARCH_DECLARED" in os.environ:
        return False
    done = subprocess.run(
        [sys.executable, *ON_ARCH, "-q", "-p", "no:cacheprovider"]
        + [f"{__file__}::{request.node.name}"],
        env={**os.environ, "COMPASS_ARCH_DECLARED": "1"},
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-4000:]
    return True


@pytest.mark.parametrize("window", ["ring", "returned"])
def test_compass_off_the_tail_launches_with_the_grid_and_arguments_it_had(
    request, tmp_path, monkeypatch, window
):
    if _own_process(request):
        return
    driverless.install(str(tmp_path), "gfx950")
    from triton.runtime.jit import JITFunction

    from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan
    from atom.model_ops.deepseek_v41 import dspark

    launched = []

    def run(kernel, *args, grid, warmup, **kwargs):
        launched.append((kernel, grid, args, kwargs))

    monkeypatch.setattr(JITFunction, "run", run)
    geometry = _geometry()
    stages, dim, tokens = 3, geometry.head_dim, 12
    # A decode of three requests run at a width of 12 rows over 4 requests,
    # its 3 stages' rows from one GEMM, rotated by 64 of each row's lanes.
    spans = (
        RequestSpan(0, 40, 0, 6, 2),
        RequestSpan(1, 130, 6, 3, 0),
        RequestSpan(2, 7, 9, 2, 1),
    )
    step = _host_step(spans, is_prefill=False, running_bs=4, running_tokens=tokens)
    kv = torch.randn(1, tokens, stages, dim, dtype=torch.bfloat16)
    norm_weight = torch.ones(stages, dim, dtype=torch.bfloat16)
    cos, sin = (torch.ones(4096, 32, dtype=torch.bfloat16) for _ in range(2))
    ring = geometry.ring_slots
    target = None
    if window == "ring":  # each stage's ring pointers, its layers, rows cached
        ptrs = torch.zeros(geometry.layers, 2, dtype=torch.int64)
        layers = torch.tensor([40, 41, 42])
        target = ptrs, layers, ring, torch.tensor([0, 131, 8, 0], dtype=torch.int32)

    got = dspark.fused_draft_kv_tail(
        kv,
        norm_weight,
        step.positions,
        cos,
        sin,
        1e-6,
        packed=True,
        window=target,
        step=step,
    )

    # Each field read off the step and the window, in the kernel's order.
    rows = (None, None) if target else (got[0], got[1].view(torch.uint8))
    fields = (step.positions, step.batch_ids, step.cu_seqlens_q, step.slots)
    expected = (
        kv.reshape(-1, stages, dim),
        norm_weight,
        step.positions,
        cos,
        sin,
        *rows,
        *(target[:2] if target else (None, None)),
        *(fields if target else (None,) * 4),
        target[3] if target else None,
        tokens,
        cos.shape[0],
        stages * dim,
        dim,
        cos.stride(0),
        1e-6,
    )
    constants = {
        "D": dim,
        "PE_DIM": 64,
        "GROUPS": dim // 32,
        "DEQUANT": False,
        "WINDOW": target is not None,
        "CACHED": target is not None,
        "RING": ring if target else 1,
        "num_warps": 4,
        "num_stages": 2,
    }
    [(kernel, grid, args, kwargs)] = launched
    assert kernel is dspark._fused_draft_kv_tail_kernel
    assert grid == (stages * tokens,) and kwargs == constants
    assert (got is None) == (target is not None)
    assert len(args) == len(expected)
    for slot, (arg, want) in enumerate(zip(args, expected)):
        assert _same(arg, want), (slot, arg, want)


@pytest.fixture(scope="module")
def traced(tmp_path_factory, model_dir):  # noqa: F811
    """The drafted decode traced at gfx1250, and `measure ops` rehearsed off
    the card on its drafter's leaves: its graphs by part, and the
    rehearsal's record of each leaf."""
    root = tmp_path_factory.mktemp("draft_kv_tail")
    graphs = _trace(root, f"{SHAPE} -- {ATOM}")
    graphs = {key[0].split(" eager", 1)[1].strip(): g for key, (g, _) in graphs.items()}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(model_dir / name, root / "model" / name)
    point = [*SHAPE.split(), "--context", "1024", "--llc-mib", "512"]
    atom = ["--model", root / "model", "-tp", "4", "--enforce-eager", "--level", "0"]
    rehearsal = (HARNESS, root / "drafter.json", "--drafter", "--arch", "gfx1250")
    got = _run(
        *rehearsal, *point, "--store", root / "store", "--", *atom, *ATOM.split()
    )
    return graphs, got


def test_a_drafted_decode_s_tail_is_a_leaf_holding_no_step(traced):
    """Before the launcher, the trace exited 1: `fused_draft_kv_tail` has no
    contract a graph can hold, an ndarray in it."""
    graphs, _ = traced
    leaves = _ops(graphs["draft kv"]["region"])

    [tail] = [op for op in leaves if op["op"] == TAIL]
    args = tail["args"]
    assert all(
        v is None or type(v) in (int, float, bool) or "shape" in v
        for v in args.values()
    ), args
    # its rows to the rings the cache allocated, at the step's rows
    roles = {s: args[s]["role"] for s in (*STEP, "window_ptrs")}
    assert roles == {**dict.fromkeys(STEP, "metadata"), "window_ptrs": "kv"}
    rows, stages = args["kv"]["shape"][:2]
    assert args["step_positions"]["shape"] == args["batch_ids"]["shape"] == [rows]
    assert args["window_layers"]["shape"] == [stages] == [len(STAGES)]
    assert args["window_ptrs"]["shape"] == [STAGES[-1] + 1, 2]
    assert args["packed"] and args["values"] is None


def test_measure_ops_binds_the_tail_s_rings_and_rows_by_name(traced):
    """Each slot of the step's rows and ring pointers binds the buffer ATOM
    passes it, by name: the bench cache's ring pointers whole, each stage's
    layer among them as `window_target` gives it, and the step's fields;
    the leaf reaches its launch."""
    _, got = traced
    [tail] = [r for r in got if r["op"] == TAIL and r["shape"] == DECODE]

    assert {s: tail["bound"].get(s) for s in NAMES} == NAMES, tail["why"]
    assert tail["identity"]["window_ptrs"] == "cache.window_ptrs+0"
    assert tail["identity"]["window_layers"] == f"cache.window_ids.{STAGES}+0"
    assert tail["verdict"] == "reaches launch", tail["why"]
