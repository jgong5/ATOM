# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which launch quantizes each fp8 linear's input: its own, or the norm's ahead of
it, which then writes fp8. ATOM reads its fusion switches at import, so each case
builds its model on the meta device in a process of its own."""

import json
import pathlib

import pytest
import torch
from test_backend_step_roofline_v41 import CONFIG as V41
from test_run_modules import _ran
from test_run_modules_dspark_draft import DRAFT, M3
from test_run_modules_refused_modes import MXFP8

from compass.cost.work import Module
from compass.engines.atom.run.modules import _feed

HERE = pathlib.Path(__file__).parent
#: What each launch writes in each layer, a drafter's as `d0`: a linear's own by the
#: linear's name, a norm's by the norm's name and the formats.
BUILD = """
import sys
from compass.engines.atom.run.modules import _build, drafter, walk
args = ["--kv_cache_dtype", "fp8", *sys.argv[3:]]
config, model = _build(sys.argv[1] + "/model", int(sys.argv[2]), args, "gfx950", sys.argv[1])
for m in walk(model, drafter(config)):
    layer = "d" * m.name.startswith("drafter") + str(m.layer)
    name = m.name.rpartition(".")[2]
    if m.kind == "gemm" and m.act == "fp8" and m.quantized:
        print("@", layer, name)
    elif m.kind == "norm" and [abs(w) for w in m.dims[1:]] == [m.dims[0]]:
        both = ":fp8+bf16" if m.dims[1] < 0 else ":fp8"
        print("@", layer, name + both)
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
# Both off by default.
GEMMA = "ATOM_FUSED_NORM_PER_TOKEN_QUANT"
GATED = "ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION"
FULL = {"layer_types": ["full_attention"] * 2}

FOUR = "qkv_proj o_proj gate_up_proj down_proj"
NORMS = "o_proj down_proj input_layernorm:fp8 post_attention_layernorm:fp8"
FED = "q_a_layernorm:fp8 o_proj gate_up_proj down_proj"


def _launches(held, tmp_path, env, *run, arch="gfx950"):
    """The launches of each layer of `held`, by layer, at `run`'s TP and arguments."""
    build = BUILD.replace("gfx950", arch)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps(held))
    found = {}
    for line in _ran([build, str(tmp_path), *run], env):
        if line.startswith("@ "):
            found.setdefault(line.split()[1], []).append(line.split()[2])
    return {layer: " ".join(names) for layer, names in found.items()}


@pytest.mark.parametrize(
    "config, changes, quant, off, layers",
    [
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
        # A bf16 projection has the fused query norm write bf16.
        (
            V3,
            {},
            {**TOKEN, "exclude": ["*_a_proj*"]},
            (),
            ["q_b_proj o_proj gate_up_proj down_proj"] * 2,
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
        # The gate's product quantizes the output projection's input in groups.
        (NEXT, FULL, BLOCK, (), ["input_layernorm:fp8"] * 2),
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
    env = {GEMMA: "1", GATED: "1", **dict.fromkeys(off, "0")}
    assert _launches(held, tmp_path, env, "4") == dict(zip("01", layers))


def test_minimax_m3s_norms_quantize_no_per_token_input_at_tp1(tmp_path):
    held = {**M3, "num_hidden_layers": 2, "quantization_config": TOKEN}
    assert _launches(held, tmp_path, {}, "1") == dict.fromkeys("01", FOUR)


def test_minimax_m3s_sparse_attention_quantizes_its_output_over_an_fp4_cache(tmp_path):
    sparse = {"use_sparse_attention": True, "sparse_attention_freq": [1, 1]}
    sparse = {**M3["sparse_attention_config"], **sparse}
    held = {**M3, "sparse_attention_config": sparse, "quantization_config": MXFP8}
    run = "4", "--kv_cache_dtype", "nvfp4", "--block-size", "128"
    found = _launches(held, tmp_path, {}, *run)
    assert found == dict.fromkeys("01", "qkv_proj gate_up_proj")


def test_a_minimax_m3_drafts_products_quantize_the_context_on_gfx942(tmp_path):
    (tmp_path / "draft").mkdir()
    drafted = json.dumps({**DRAFT, "quantization_config": MXFP8})
    (tmp_path / "draft" / "config.json").write_text(drafted)
    run = "4", "--method", "dspark", "--num-speculative-tokens", "7"
    run += "--draft-model", str(tmp_path / "draft")
    found = _launches(M3, tmp_path, {}, *run, arch="gfx942")
    # MI308X merges no K and V product: each layer's quantizes its own input.
    assert found == {"d-1": "qkv_proj qkv_proj", "d0": FOUR, "d1": FOUR}


def test_deepseek_v41s_kernels_quantize_all_but_its_mlps_inputs(tmp_path):
    run = "4", "--method", "dspark", "--num-speculative-tokens", "5"
    found = _launches(json.loads(V41.read_text()), tmp_path, {}, *run)
    assert found["0"] == "gate_up_proj"
    # The draft, of layers unnumbered here, quantizes ahead of its MLPs.
    assert found["d-1"] == "context_kv main_proj"


def test_qwen38s_hyper_connection_quantizes_for_its_target_alone(tmp_path):
    held = json.loads((HERE / "qwen3_8_flash_next_config.json").read_text())
    # The hyper-connection quantizes only where the GDN's B and A stay in bf16.
    bf16 = ["*in_proj_b", "*in_proj_a", "*lm_head"]
    held["quantization_config"] = {**TOKEN, "exclude": bf16}
    run = "1", "--method", "mtp", "--num-speculative-tokens", "1"
    found = _launches(held, tmp_path, {}, *run)
    assert {at: found[at] for at in ("0", "3", "d0")} == {
        "0": "norm:fp8",
        "3": "o_proj index_qk_proj",
        "d0": "qkv_proj o_proj index_qk_proj gate_up_proj down_proj",
    }


def test_a_linear_dequantized_at_load_quantizes_no_input():
    tree = torch.nn.Module()
    tree.proj = torch.nn.Module()
    tree.proj.runs_bf16 = True
    found = [Module("proj", "gemm", (8, 8), "fp8", act="fp8")]
    _feed(tree, found)
    assert found[0].quantized == ()


def test_a_norm_quantizes_the_merged_gdn_projections_input():
    tree = torch.nn.Module()
    tree.at, tree.at.linear_attn = torch.nn.Module(), torch.nn.Module()
    tree.at.linear_attn.in_proj_qkvzba = torch.nn.Module()
    tree.at.input_layernorm = torch.nn.Module()
    tree.at.input_layernorm.use_fused_quant = True
    linear = Module("at.linear_attn.in_proj_qkvzba", "gemm", (8, 8), "fp8", act="fp8")
    found = [linear, Module("at.input_layernorm", "norm", (8,), "bf16")]
    _feed(tree, found)
    assert (found[0].quantized, found[1].dims) == ((), (8, 8))
