# SPDX-License-Identifier: MIT
"""Which launch quantizes each fp8 linear's input: its own, or the norm's ahead of
it, which then writes fp8. ATOM reads its fusion switches at import, so each case
builds its model on the meta device in a process of its own."""

import json
import pathlib

import pytest
import torch
from test_run_modules import _ran
from test_run_modules_dspark_draft import M3
from test_run_modules_refused_modes import MXFP8

from compass.cost.work import Module
from compass.engines.atom.run.modules import _feed

HERE = pathlib.Path(__file__).parent
#: What each launch writes in each of two layers: a linear's own by the linear's
#: name, a norm's by the norm's name and the formats.
BUILD = """
import sys
from compass.engines.atom.run.modules import _build, walk
args = ["--kv_cache_dtype", "fp8"]
for m in walk(_build(sys.argv[1] + "/model", 4, args, "gfx950", sys.argv[1])[1]):
    layer, _, name = m.name.removeprefix("model.layers.").partition(".")
    if m.kind == "gemm" and m.act == "fp8" and m.quantized:
        print("@", layer, name.rpartition(".")[2])
    elif m.kind == "norm" and m.dims[1:]:
        both = {m.dims[0]: ":fp8", -m.dims[0]: ":fp8+bf16"}[m.dims[1]]
        print("@", layer, name.rpartition(".")[2] + both)
"""
BLOCK = {"quant_method": "fp8", "weight_block_size": [128, 128]}
CHANNEL = {"dtype": "fp8_e4m3", "qscheme": "per_channel"}
GIVEN = {"weight": CHANNEL, "input_tensors": {**CHANNEL, "is_dynamic": True}}
TOKEN = {"quant_method": "quark", "global_quant_config": GIVEN}
QWEN, NEXT = "qwen3_0_6b", "qwen3_next_80b_a3b"
V3, V32 = "deepseek_v3", "deepseek_v3_2"
LLAMA = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
FUSED = "ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT"
INPUT = "ATOM_ENABLE_DS_INPUT_RMSNORM_QUANT_FUSION"
QK = "ATOM_ENABLE_DS_QKNORM_QUANT_FUSION", "ATOM_ENABLE_DS_QKNORM_FUSION"
REDUCED = "ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION"
GEMMA = "ATOM_FUSED_NORM_PER_TOKEN_QUANT"  # off by default
FULL = {"layer_types": ["full_attention"] * 2}

FOUR = "qkv_proj o_proj gate_up_proj down_proj"
NORMS = "o_proj down_proj input_layernorm:fp8 post_attention_layernorm:fp8"
FED = "q_a_layernorm:fp8 o_proj gate_up_proj down_proj"


@pytest.mark.parametrize(
    "config, changes, quant, off, layers",
    [
        (QWEN, {}, BLOCK, (), [FOUR, FOUR]),
        (QWEN, LLAMA, BLOCK, (), [NORMS, NORMS]),
        (QWEN, LLAMA, BLOCK, (FUSED,), [FOUR, FOUR]),
        # The input norm quantizes with its all-reduce, which layer 0 has none of,
        # or, per token, in a kernel of its own there.
        (V3, {}, BLOCK, (), [f"fused_qkv_a_proj {FED}", f"{FED} input_layernorm:fp8"]),
        (V3, {}, BLOCK, (REDUCED,), [f"fused_qkv_a_proj {FED}"] * 2),
        (V3, {}, TOKEN, (), [f"{FED} input_layernorm:fp8"] * 2),
        (V3, {}, TOKEN, (INPUT, REDUCED), [f"fused_qkv_a_proj {FED}"] * 2),
        (
            V3,
            {},
            TOKEN,
            QK,
            ["q_b_proj o_proj gate_up_proj down_proj input_layernorm:fp8"] * 2,
        ),
        # `in_proj_ba` stays with the input norm's bf16 output.
        (NEXT, {}, BLOCK, (), ["in_proj_ba norm:fp8 input_layernorm:fp8+bf16"] * 2),
        # The activation quantizes for MiniMax-M3's down projection.
        (M3, {}, MXFP8, (), ["qkv_proj o_proj gate_up_proj"] * 2),
        # Its norms quantize per token with an all-reduce: the first has none.
        (
            M3,
            {},
            TOKEN,
            (),
            ["qkv_proj " + NORMS.replace("input_layernorm:fp8 ", ""), NORMS],
        ),
        # A Gemma norm without one leaves the quantizing to a launch of its own.
        (NEXT, FULL, TOKEN, (), ["qkv_proj o_proj"] * 2),
        # The indexer reads the input norm's bf16 output as well.
        (V32, {}, TOKEN, (), [f"{FED} input_layernorm:fp8+bf16"] * 2),
    ],
)
def test_one_launch_quantizes_each_fp8_linears_input(
    config, changes, quant, off, layers, tmp_path
):
    held = config
    if config != M3:
        held = json.loads((HERE / f"{config}_config.json").read_text())
    held = {
        **held,
        "layer_types": None,
        "num_hidden_layers": 2,
        "quantization_config": quant,
        **changes,
    }
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(held))
    lines = _ran([BUILD, str(tmp_path)], {GEMMA: "1", **dict.fromkeys(off, "0")})
    names = [line.split()[1:] for line in lines if line.startswith("@ ")]
    assert [" ".join(n for at, n in names if at == i) for i in "01"] == layers


@pytest.mark.parametrize("runs_bf16, quantized", [(False, (0, 0, 0)), (True, ())])
def test_a_linear_dequantized_at_load_quantizes_no_input(runs_bf16, quantized):
    tree = torch.nn.Module()
    tree.proj = torch.nn.Module()
    tree.proj.runs_bf16 = runs_bf16
    found = [Module("proj", "gemm", (8, 8), "fp8", act="fp8")]
    _feed(tree, found)
    assert found[0].quantized == quantized
