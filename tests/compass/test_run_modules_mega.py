# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over aiter's MegaMoE (`--moe-backend mega`), which runs
the routed experts and their expert-parallel exchange in one kernel.

DeepSeek-V4.1-Flash's published config builds on the meta device as ROCm/ATOM's
P/D recipe serves it, a DEP4 prefill and a DEP8 decode, both on MegaMoE: each
MoE layer is read off MegaMoE's own copies of its experts, at the activation
format its `mega_quant` names, its exchange inside the kernel; a decode step's
MoE is checked against a count by hand. The forms the price does not cover
stay unclassified, and the same build on ATOM's standard MoE backend walks as
it did. The build owns its process because the driverless declarations are
process-global.
"""

import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from math import comb

import pytest
from test_backend_step_roofline_v4 import BOUND

from atom.compass.backends import BatchView, RequestShape
from atom.compass.backends.step_roofline import Module, StepRooflineBackend
from atom.compass.backends.work import (
    Work,
    activated_experts,
    all_to_all,
    max_rank_load,
    price,
)

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = TREE / "tests" / "models" / "deepseek_v41" / "fixtures" / "config.json"
#: V4.1-Flash's routed experts: experts, top k, intermediate, hidden.
EXPERTS, TOPK, INTER, HIDDEN = 384, 6, 2304, 5120
#: One expert's MegaMoE copies: its gate-up and down weights, two FP4 values
#: a byte, and a byte of scale a 32-column block.
HELD = 2 * INTER * HIDDEN // 2 + 2 * INTER * HIDDEN // 32
HELD += HIDDEN * INTER // 2 + HIDDEN * INTER // 32
#: The recipe's DP attention and expert parallelism, on MegaMoE.
DEP = ["--kv_cache_dtype", "fp8", "--enable-dp-attention", "--enable-expert-parallel"]
MEGA = ["--moe-backend", "mega"]

BUILD = """
import dataclasses, json, sys
mode, root = sys.argv[1], sys.argv[2]
tp, args = json.loads(sys.argv[3])
from atom.compass.validate.bound import _build
config, tree = _build(root + "/model", tp, args, "gfx950", root)
from atom.compass.run.modules import walk

def walked():
    return [[m.name, m.kind, m.dims, m.fmt, m.act, m.ranks, m.fused, m.wire]
            for m in walk(tree) if m.kind in ("moe", "unclassified")]

moes = [m for m in tree.modules() if hasattr(m, "moe_parallel_config")]
found = {"built": walked()}
if mode == "dep8":
    method = moes[0].quant_method
    quant = type(method).__dict__["mega_quant"]
    type(method).mega_quant = staticmethod(lambda: "a4w4")
    found["a4w4"] = walked()
    type(method).mega_quant = staticmethod(lambda: "a16w4")
    found["a16w4"] = walked()
    type(method).mega_quant = quant
    # The layout MegaMoE fuses a shared expert into, a replica on every rank.
    from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
    layouts = [m.expert_layout for m in moes]
    for m, layout in zip(moes, layouts):
        m.expert_layout = dataclasses.replace(
            layout, mode=SharedExpertMode.LOCAL_REPLICA, num_fused_shared_experts=1
        )
    found["shared"] = walked()
    for m, layout in zip(moes, layouts):
        m.expert_layout = layout
        m.moe_parallel_config = dataclasses.replace(m.moe_parallel_config, use_ep=False)
    found["no-ep"] = walked()
    for m in moes:
        m.moe_parallel_config = dataclasses.replace(m.moe_parallel_config, use_ep=True)
        del m._mega_w2_scale
    found["no-copies"] = walked()
print(json.dumps(found))
"""
#: Each build: the TP width and ATOM's arguments.
BUILDS = {
    "dep4": (4, DEP + MEGA),
    "dep8": (8, DEP + MEGA),
    "tp8-ep8": (8, ["--kv_cache_dtype", "fp8", "--enable-expert-parallel"] + MEGA),
    "dep8-standard": (8, DEP),
}


@functools.cache
def _built(mode: str) -> dict:
    with tempfile.TemporaryDirectory() as root:
        (pathlib.Path(root) / "model").mkdir()
        (pathlib.Path(root) / "model" / "config.json").write_bytes(CONFIG.read_bytes())
        done = subprocess.run(
            [sys.executable, "-c", BUILD, mode, root, json.dumps(BUILDS[mode])],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    found = json.loads(done.stdout.splitlines()[-1])
    return {
        case: [
            Module(n, k, tuple(d), f, r, x, a, wire=tuple(w))
            for n, k, d, f, a, r, x, w in modules
        ]
        for case, modules in found.items()
    }


def _layers(modules) -> set:
    """`modules` with their names and layers left out, one of each."""
    return {dataclasses.replace(m, name="", layer=-1) for m in modules}


@pytest.mark.parametrize("ranks", [4, 8])
def test_the_recipes_mega_moe_layers_are_routed_experts_with_the_exchange_inside(
    ranks,
):
    modules = _built(f"dep{ranks}")["built"]
    # Each rank holds a share of the experts, at MegaMoE's copies' bytes; its
    # products read fp8 activations (a8w4), which the dispatch sends, and the
    # combine sends bf16 back, inside the kernel.
    dims = (EXPERTS, EXPERTS // ranks, TOPK, INTER, HIDDEN, ranks, ranks, 0, HELD)
    moe = Module("", "moe", dims, "fp4", ranks, True, "fp8", wire=("fp8", "bf16"))

    assert (
        len(modules)
        == json.loads(CONFIG.read_text())["text_config"]["num_hidden_layers"]
    )
    assert _layers(modules) == {moe}


def test_a_mega_moe_reads_activations_at_the_format_its_quant_names():
    a4w4 = _layers(_built("dep8")["a4w4"])

    assert {(m.kind, m.act, m.wire) for m in a4w4} == {("moe", "fp4", ("fp4", "bf16"))}


@pytest.mark.parametrize(
    "mode, case",
    [
        ("dep8", "a16w4"),
        ("dep8", "shared"),
        ("dep8", "no-ep"),
        ("dep8", "no-copies"),
    ],
    ids=[
        "an-activation-format-not-priced",
        "fused-shared-experts",
        "no-expert-parallelism",
        "no-copies",
    ],
)
def test_a_mega_moe_layout_its_price_does_not_cover_is_unclassified(mode, case):
    modules = _built(mode)[case]

    assert {(m.kind, m.name) for m in modules} == {
        ("unclassified", "FusedMoE at layers.0.ffn.experts")
    }


def test_atom_refuses_a_mega_moe_on_one_data_parallel_rank():
    # ATOM's config refuses MegaMoE without data-parallel attention, so no such
    # layer is built for the walk.
    with pytest.raises(AssertionError, match="needs distinct rows on each"):
        _built("tp8-ep8")


def test_the_standard_moe_backend_walks_as_it_did():
    # The same DEP8 build off MegaMoE: aiter's MXFP4 experts over the raw
    # weights, MoRI's dispatch and combine around them.
    modules = _layers(_built("dep8-standard")["built"])

    assert {(m.kind, m.dims[:8], m.fused) for m in modules} == {
        ("moe", (EXPERTS, EXPERTS // 8, TOPK, INTER, HIDDEN, 8, 8, 0), False)
    }


@BOUND
def test_a_dep8_mega_decode_step_by_hand(spec):
    """This rank's two DSpark verify rows of 6 tokens, 40 real tokens among
    the 96 rows the group's padded gather carries: the busiest rank's share
    of the routes and the experts they reach, read once, and each of this
    rank's 12 tokens sent at fp8 to each rank holding one of its experts and
    back in bf16, inside the kernel: one price, the largest of its bounds."""
    (moe,) = _layers(_built("dep8")["built"])
    rows = (RequestShape(6, 4096, True),) * 2
    step = BatchView(rows, capture_rung=2, moe_routed_rows=96, moe_tokens=40)

    load = max_rank_load(40, TOPK, EXPERTS, 8)
    reached = activated_experts(EXPERTS, TOPK, 40) / 8
    flops = 2 * load * (2 * INTER * HIDDEN + HIDDEN * INTER)
    # A routed row's fp8 input, bf16 output, and its 6 top-k ids and weights.
    row = HIDDEN * (1 + 2) + 2 * TOPK * 4
    experts = Work({"fp8": flops}, reached * HELD + load / TOPK * row)
    sent = 12 * HIDDEN * 8 * (1 - comb(EXPERTS - 48, TOPK) / comb(EXPERTS, TOPK))
    exchange = all_to_all(8, sent) + all_to_all(8, 2 * sent)
    (term,) = StepRooflineBackend(spec, [moe]).price(step).terms

    assert term.name == "roofline.moe"
    assert term.seconds == pytest.approx(price(experts + exchange, spec), rel=1e-12)
