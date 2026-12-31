# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which launch quantizes each fp8 or fp4 linear's input: its own, or the kernel's
ahead of it, which then writes that format. ATOM reads its fusion switches at import,
so each case builds its model on the meta device in a process of its own."""

import json
import pathlib
from dataclasses import replace

import pytest
import torch
from test_backend_step_roofline_dsa import GLM53
from test_backend_step_roofline_v41 import CONFIG as V41
from test_run_modules import _ran
from test_run_modules_dspark_draft import DRAFT, M3
from test_run_modules_minimax_m3 import MXFP4
from test_run_modules_refused_modes import MXFP8, _stub

from compass.cost.shape import BatchView, RequestShape
from compass.cost.work import Module, _work
from compass.engines.atom.run.modules import DESCEND, _classify, _feed

HERE = pathlib.Path(__file__).parent
#: What each launch writes in each layer, a drafter's as `d0`: a norm's by the norm's
#: name and the formats, another kernel's by its name and the bytes a token it saves, a
#: linear's own by the linear's name, and where on some of `STEPS` alone, those: decodes
#: of so many rows, in a graph of as many at `g`, and prefills: dense ones of so many
#: tokens at `p`, and two sparse ones, by the transport they take under DCP.
BUILD = """
import dataclasses, sys
from compass.cost.shape import BatchView, RequestShape as R
from compass.cost.work import _work
from compass.engines.atom.run.modules import _build, drafter, walk
args = ["--kv_cache_dtype", "fp8", *sys.argv[3:]]
STEPS = {str(n): ([R(1, 1024, True)] * n,) for n in (2, 3, 7, 8, 128, 129, 1024, 1025)}
STEPS |= {f"g{n}": (*STEPS[str(n)], n) for n in (128, 129)}
STEPS |= {f"p{n}": ([R(n, n, False)],) for n in (2, 100, 1024, 1025)}
STEPS |= {at: ([R(1024, n, False)],) for at, n in (("kv", 4096), ("q", 300000))}
def runs(m, rows, *graph):
    step, n = BatchView(tuple(rows), *graph), sum(r.query_tokens for r in rows)
    whole, bare = (_work(x, step, n, n) for x in (m, dataclasses.replace(m, quantized=())))
    return whole.launches - bare.launches, (bare.bytes - whole.bytes) / n
config, model = _build(sys.argv[1] + "/model", int(sys.argv[2]), args, "gfx950", sys.argv[1])
for m in walk(model, drafter(config)):
    layer = "d" * m.name.startswith("drafter") + str(m.layer)
    name = m.name.rpartition(".")[2]
    if m.quantized:
        ran = {at: runs(m, *step) for at, step in STEPS.items()}
        on = [at for at, (own, saved) in ran.items() if own or m.saves and saved]
        name += "".join({f"={saved:g}" for own, saved in ran.values() if saved and not own})
        print("@", layer, name + (":" + ",".join(on)) * (len(on) < len(STEPS)))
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
DENSE = "p2,p100,p1024,p1025"
FULL = {"layer_types": ["full_attention"] * 2}

FOUR = "qkv_proj o_proj gate_up_proj down_proj"
NORMS = "o_proj down_proj input_layernorm:fp8 post_attention_layernorm:fp8"
WRITES_FP4 = "o_proj act_fn=1152 input_layernorm=1536 post_attention_layernorm=1536"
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
        # Fused, both norms and the activation write fp4 alone: half a byte a value.
        (QWEN, LLAMA, MXFP4, (), [WRITES_FP4] * 2),
        (QWEN, {}, MXFP4, (), [FOUR] * 2),
        # The activation quantizes for MiniMax-M3's down projection.
        (M3, {}, MXFP8, (), ["qkv_proj o_proj mlp=3072 gate_up_proj"] * 2),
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
        (NEXT, FULL, BLOCK, (), ["gate=1024 input_layernorm:fp8"] * 2),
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


SPARSE = {"use_sparse_attention": True, "sparse_attention_freq": [1, 1]}
M31 = {**M3, "sparse_attention_config": {**M3["sparse_attention_config"], **SPARSE}}
M31["quantization_config"] = MXFP8
FP4_KV = "--kv_cache_dtype", "nvfp4", "--block-size", "128"


def test_minimax_m31s_sparse_decode_quantizes_its_output_from_8_to_128_rows(tmp_path):
    found = _launches(M31, tmp_path, {}, "4", *FP4_KV)
    own = f"qkv_proj o_proj:2,3,7,129,1024,1025,g129,{DENSE},kv,q attn=2048:8,128,g128"
    assert found == dict.fromkeys("01", own + " mlp=3072 gate_up_proj")


def test_minimax_m3s_fused_layers_quantize_at_tp1_on_a_producer(tmp_path):
    # On every step of such an engine, its decodes too. The second layer is an MoE
    # one, whose routed experts read the bf16 its shared one's norm writes as well.
    held = {**M31, "moe_layer_freq": [0, 1], "n_shared_experts": 1}
    held["routed_scaling_factor"] = 2.0
    experts = {"*.experts*": MXFP4["global_quant_config"]}
    held["quantization_config"] = {**MXFP8, "layer_quant_config": experts}
    producer = json.dumps({"kv_role": "kv_producer", "kv_connector": "compass"})
    fused = "1", *FP4_KV, "--kv-transfer-config", producer
    norm = "post_attention_layernorm:fp8"
    assert _launches(held, tmp_path, {}, *fused) == {
        "0": f"qkv_proj o_proj mlp=12288 {norm}",
        "1": f"o_proj shared_experts=3072 input_layernorm:fp8 {norm}+bf16",
    }


# Up to the mailbox's 128 rows a graph's merge leaves it to the linear, as a prefill
# with none does. MI308X has no mailbox, and merges a prefill's partials in fp32.
@pytest.mark.parametrize(
    "arch, own, merged",
    [
        ("gfx950", f"g128,{DENSE},kv", "g129,q"),
        ("gfx942", f"{DENSE},kv,q", "g128,g129"),
    ],
)
def test_the_merge_of_a_context_parallel_mla_quantizes_its_output(
    arch, own, merged, tmp_path
):
    held = {**GLM53, "num_hidden_layers": 2, "quantization_config": TOKEN}
    run = "4", "--block-size", "16", "--decode-context-parallel-size", "4"
    found = _launches(held, tmp_path, {}, *run, arch=arch)
    merge = f"mla_attn=4096:2,3,7,8,128,129,1024,1025,{merged}"
    assert {f"o_proj:{own}", merge} <= set(found["1"].split())


def test_a_minimax_m3_drafts_products_quantize_the_context_on_gfx942(tmp_path):
    (tmp_path / "draft").mkdir()
    drafted = json.dumps({**DRAFT, "quantization_config": MXFP8})
    (tmp_path / "draft" / "config.json").write_text(drafted)
    run = "4", "--method", "dspark", "--num-speculative-tokens", "7"
    run += "--draft-model", str(tmp_path / "draft")
    found = _launches(M3, tmp_path, {}, *run, arch="gfx942")
    # MI308X merges no K and V product: each layer's quantizes its own input.
    assert found == {"d-1": "qkv_proj qkv_proj", "d0": FOUR, "d1": FOUR}


# MI455X's shared expert writes no fp8 with its activation, so its `w2` quantizes.
@pytest.mark.parametrize(
    "arch, mlp", [("gfx950", "shared_experts=576"), ("gfx1250", "w2")]
)
def test_deepseek_v41s_kernels_quantize_all_but_its_mlps_inputs(arch, mlp, tmp_path):
    run = "4", "--method", "dspark", "--num-speculative-tokens", "5"
    found = _launches(json.loads(V41.read_text()), tmp_path, {}, *run, arch=arch)
    # The hyper-connection writes fp8 beside its bf16 output.
    mixed = "attn_hc=-5120 wo_a=2048"
    assert sorted(found["0"].split()) == sorted(f"{mixed} {mlp} gate_up_proj".split())
    # The draft's, unlike the target's, quantizes ahead of its MLPs too.
    first, *rest = (f"attn_hc=-5120 {i}=-5120 wo_a=2048 {mlp}" for i in range(3))
    assert found["d-1"] == " ".join(["context_kv", first, "main_proj", *rest])


def test_qwen38s_hyper_connection_quantizes_for_its_target_alone(tmp_path):
    held = json.loads((HERE / "qwen3_8_flash_next_config.json").read_text())
    # The hyper-connection quantizes only where the GDN's B and A stay in bf16.
    bf16 = ["*in_proj_b", "*in_proj_a", "*lm_head"]
    held["quantization_config"] = {**TOKEN, "exclude": bf16}
    run = "1", "--method", "mtp", "--num-speculative-tokens", "1"
    found = _launches(held, tmp_path, {}, *run)
    # Its kernel takes 3 to 1024 rows, a prefill's too, and writes bf16 as well.
    mix = "mix=-2560:3,7,8,128,129,1024,g128,g129,p100,p1024,kv,q"
    assert {at: found[at] for at in ("0", "3", "d0")} == {
        "0": f"{mix} in_proj_qkvz:2,1025,p2,p1025 norm:fp8",
        "3": f"{mix} qkv_proj:2,1025,p2,p1025 o_proj index_qk_proj",
        "d0": "qkv_proj o_proj index_qk_proj gate_up_proj down_proj",
    }


@pytest.mark.parametrize("runs_bf16, act", [(True, "bf16"), (False, "fp8")])
def test_a_linear_dequantized_at_load_reads_its_input_in_bf16(runs_bf16, act):
    weight = torch.empty(8, 32, dtype=torch.bfloat16, device="meta")
    held = {"weight": weight, "input_size": 32, "native_a8_group_rows": 32}
    linear = _stub("LinearBase", "atom.model_ops.linear", runs_bf16=runs_bf16, **held)
    assert _classify(linear, "proj", None).act == act


# Three rows in a graph of 8: an attention is priced on the three alone.
@pytest.mark.parametrize(
    "held, dims, given, moved",
    [
        # Read at 2 bytes a value, not at the half byte of an input handed over in fp4.
        ("gemm", (8, 32), {"act": "fp4", "quantized": (0, 0, 0)}, (8 * 32 * 1.5, 1)),
        ("act", (4,), {"saves": 4, "quantized": (8, 8, 8)}, (-32, 0)),
        (
            "block_sparse_attention",
            (16, 1, 128, 16, 128, 1, 128),
            {"saves": 4, "quantized": (8, 8, 8)},
            (-12, 0),
        ),
    ],
)
def test_what_a_padded_decode_moves_to_quantize_by_hand(held, dims, given, moved):
    step = BatchView((RequestShape(1, 1024, True),) * 3, 8)
    own = Module("m", held, dims, "fp4", **given)
    own, bare = (_work(m, step, 8, 3) for m in (own, replace(own, quantized=())))
    assert (own.bytes - bare.bytes, own.launches - bare.launches) == moved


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


@pytest.mark.parametrize("gated", [True, False])
def test_a_qwen3_next_attention_is_charged_a_gate_where_it_has_one(gated):
    held = {"attn_output_gate": gated, "q_size": 1024}
    attn = _stub("Qwen3NextAttention", "atom.models.qwen3_next", **held)
    attn.o_proj = torch.nn.Module()
    gate = Module("attn.gate", "act", (1024,)), DESCEND
    assert _classify(attn, "attn", None) == (gate if gated else DESCEND)
