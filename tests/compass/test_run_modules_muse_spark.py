# SPDX-License-Identifier: MIT
"""Muse Spark Open's meta build, walked as `compass run --check` walks it
(`run.modules.walked`) at its recipe's TP4, TP8 and TP8 with expert
parallelism: every module classified, each of its own classes at its kind,
and a decode step's residual gates and expert slots priced by hand.

Its config is `muse_spark_open_config.json`:
amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4's config.json at revision
17159bf7d2e7d6c79961efe1530ff40aea608ae2 without its vision and audio
configs, the text stack's entries of its quantization exclude list written as
the globs that enumerate them. It is cut to its first two layers: a
sliding-window RoPE layer whose experts the checkpoint keeps in bf16, then a
full-attention NoPE layer with MXFP4 experts. The build owns its process
because the driverless declarations are process-global.
"""

import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import pytest
from test_backend_step_roofline_mla import MI355X
from test_backend_step_roofline_v4 import _module

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, allreduce, elementwise
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import Module, StepRooflineBackend

TREE = pathlib.Path(__file__).resolve().parents[2]
CONFIG = json.loads(
    pathlib.Path(__file__).with_name("muse_spark_open_config.json").read_text()
)
BUILD = """
import json, sys
from compass.engines.atom.run.modules import walked
found = walked(json.loads(sys.argv[1]), "gfx950")
print(json.dumps([[m.name, m.kind, m.dims, m.fmt, m.act, m.ranks, m.layer]
                  for m in found]))
"""
#: The recipe's layouts: the TP width, and whether the experts are
#: expert-parallel.
LAYOUTS = {"tp4": (4, False), "tp8": (8, False), "tp8ep": (8, True)}
LAYER = "model.language_model.layers.1."


@functools.cache
def _walk(layout: str) -> tuple[Module, ...]:
    tp, ep = LAYOUTS[layout]
    text = CONFIG["text_config"]
    cut = {
        k: text[k][:2] for k in ("layer_types", "layer_rope_theta", "mlp_layer_types")
    }
    config = {**CONFIG, "text_config": {**text, **cut, "num_hidden_layers": 2}}
    with tempfile.TemporaryDirectory() as root:
        model = pathlib.Path(root) / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(config))
        args = ["--model", str(model), "--kv_cache_dtype", "bf16", "-tp", str(tp)]
        args += ["--max-model-len", "32768"] + ["--enable-expert-parallel"] * ep
        done = subprocess.run(
            [sys.executable, "-c", BUILD, json.dumps(args)],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            cwd=TREE,
            env={**os.environ, "PYTHONPATH": str(TREE)},
        )
    assert done.returncode == 0, done.stderr[-4000:]
    return tuple(
        Module(n, k, tuple(d), f, r, act=a, layer=layer)
        for n, k, d, f, a, r, layer in json.loads(done.stdout.splitlines()[-1])
    )


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_module_is_classified_and_each_muse_class_at_its_kind(layout):
    tp, ep = LAYOUTS[layout]
    walked = _walk(layout)
    layer = {
        (m.name.removeprefix(LAYER), m.kind, m.dims, m.fmt, m.act, m.ranks)
        for m in walked
        if m.name.startswith(LAYER)
    }
    q, kv = 128 // tp * 64, 16 // tp * 64
    # The experts at the intermediate a rank holds, top 8 over the tokens:
    # MXFP4 weights and a byte of scale a 32-wide block. Under TP the slots
    # are all-reduced before their norm; under EP the combined rows after it.
    inter, local = (4096, 256 // 8) if ep else (4096 // tp, 256)
    held = 3 * 4096 * inter // 2 + 3 * 4096 * inter // 32
    experts = (256, local, 8, inter, 4096, 8 if ep else tp, 1, 0, held)
    bf16 = ("bf16", "bf16")

    assert not [m.name for m in walked if m.kind == "unclassified"]
    assert layer == {
        ("input_layernorm", "norm", (8192,), *bf16, 1),
        ("self_attn.qk_norm", "norm", (q + kv,), *bf16, 1),
        ("self_attn.gate", "act", (q,), *bf16, 1),
        ("self_attn.qkv_proj", "gemm", (q + 2 * kv, 8192), *bf16, 1),
        ("self_attn.gate_proj", "gemm", (q, 8192), *bf16, 1),
        ("self_attn.o_proj", "gemm", (8192, q), *bf16, tp),
        ("self_attn.attn", "attention", (q // 64, kv // 64, 64), *bf16, 1),
        ("self_attn.attn.kv_write", "kv_write", (q // 64, kv // 64, 64), *bf16, 1),
        ("post_attention_residual_gate", "residual_gate", (8192,), *bf16, 1),
        ("pre_feedforward_layernorm", "norm", (8192,), *bf16, 1),
        ("mlp.gate", "gemm", (256, 8192), "fp32", "fp32", 1),
        ("mlp.pre_expert_proj", "gemm", (4096, 8192), *bf16, 1),
        ("mlp.pre_expert_norm", "norm", (4096,), *bf16, 1),
        ("mlp.post_expert_norm", "norm", (8 * 4096,), *bf16, 1 if ep else tp),
        ("mlp.experts.topk", "launch", (), *bf16, 1),
        ("mlp.experts", "moe", experts, "fp4", "fp4", 8 if ep else 1),
        ("mlp.post_expert_proj", "gemm", (8192, 4096), *bf16, 1),
        ("post_feedforward_layernorm", "norm", (8192,), *bf16, 1),
        ("post_feedforward_residual_gate", "residual_gate", (8192,), *bf16, 1),
    }
    outside = {(m.name, m.kind, m.dims, m.ranks) for m in walked if m.layer < 0}
    assert outside == {
        ("model.language_model.embed_tokens", "embedding", (8192,), tp),
        ("model.language_model.norm", "norm", (8192,), 1),
        ("lm_head", "lm_head", (202048 // tp, 8192), tp),
    }
    # The first layer: RoPE over a 2048-token window, its experts bf16.
    first = {m.kind: m for m in walked if m.layer == 0}
    assert first["attention"].dims == (q // 64, kv // 64, 64, 2048, 1)
    assert first["rotary"].dims == (64,)
    assert first["moe"].fmt == "bf16"


def test_a_tp8_decode_step_prices_its_residual_gates_and_expert_slots_by_hand():
    machine = MachineSpec.from_mapping(json.loads(MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, graph_rows=64)
    walked = _walk("tp8")
    gates = [m for m in walked if m.kind == "residual_gate"]
    slots = [m for m in walked if m.name.endswith("post_expert_norm")]
    cost = StepRooflineBackend(machine, gates + slots).price(step)
    by_name = {t.name: t.seconds for t in cost.terms}
    # Each of a layer's two gates reads and writes 64 rows of the fp32 stream
    # and reads the sub-layer's bf16 output.
    gate = Work({}, 64 * 8192 * (4 + 4 + 2))
    # The slots' norm: one bf16 pass over each token's 8 expert outputs, after
    # their all-reduce over the 8 TP ranks.
    slot = elementwise(64 * 8 * 4096) + allreduce(8, 64 * 8 * 4096 * 2)

    assert len(gates) == 4 and len(slots) == 2
    assert by_name["roofline.residual_gate"] == pytest.approx(
        4 * _module(gate, machine), rel=1e-12
    )
    assert by_name["roofline.norm"] == pytest.approx(
        2 * _module(slot, machine), rel=1e-12
    )
