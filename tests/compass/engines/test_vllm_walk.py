# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's walker and projection, without vLLM: Qwen3-8B's layer types as
fixture classes named as vLLM's are, on the meta device; scheduler outputs as
plain namespaces, priced by the step roofline at the CUDA graph vLLM would replay,
which the engine's own dispatch picks where vLLM is installed; and the adapter,
which imports no vLLM module.
"""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

import compass.engines
from compass.cost.deployment import Deployment
from compass.cost.registry import build_backend
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, Logprobs, RequestShape
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import UNCLASSIFIED, Module, _work, allgather
from compass.engines.vllm import project, walk
from compass.pricing.roofline.step_roofline import StepRooflineBackend

L = "vllm.model_executor.layers."
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, INTER, VOCAB = 4096, 32, 8, 128, 12288, 151936
MACHINE = MachineSpec.from_mapping(
    json.loads(
        (Path(__file__).parents[1] / "machines" / "mi355x-node1.json").read_text()
    )
)


def _cls(path: str, *bases: type) -> type:
    module, _, name = path.rpartition(".")
    return type(
        name, bases or (nn.Module,), {"__module__": module, "__qualname__": name}
    )


LinearBase = _cls(L + "linear.LinearBase")
QKV = _cls(L + "linear.QKVParallelLinear", LinearBase)
Merged = _cls(L + "linear.MergedColumnParallelLinear", LinearBase)
Row = _cls(L + "linear.RowParallelLinear", LinearBase)
Embedding = _cls(L + "vocab_parallel_embedding.VocabParallelEmbedding")
LMHead = _cls(L + "vocab_parallel_embedding.ParallelLMHead", Embedding)
RMSNorm = _cls(L + "layernorm.RMSNorm")
GemmaRMSNorm = _cls(L + "layernorm.GemmaRMSNorm")
Rotary = _cls(L + "rotary_embedding.base.RotaryEmbedding")
LongRoPE = _cls(
    L + "rotary_embedding.phi3_long_rope_scaled_rope.Phi3LongRoPEScaledRotaryEmbedding"
)
Attention = _cls(L + "attention.attention.Attention")
SiluAndMul = _cls(L + "activation.SiluAndMul")
Logits = _cls(L + "logits_processor.LogitsProcessor")
QWEN3 = "vllm.model_executor.models.qwen3."
Qwen3Attention = _cls(QWEN3 + "Qwen3Attention")
Qwen3MLP = _cls(QWEN3 + "Qwen3MLP")
Qwen3DecoderLayer = _cls(QWEN3 + "Qwen3DecoderLayer")
Qwen3Model = _cls(QWEN3 + "Qwen3Model")
Qwen3ForCausalLM = _cls(QWEN3 + "Qwen3ForCausalLM")


def _with(cls: type, *shape: int, **attrs) -> nn.Module:
    m = cls()
    if shape:
        m.weight = nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta"))
    m.__dict__.update(attrs)
    return m


def _layer() -> nn.Module:
    """Qwen3's decoder layer, its children in the order vLLM builds them."""
    attn = _with(Qwen3Attention, num_heads=HEADS, num_kv_heads=KV_HEADS)
    q = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    attn.qkv_proj = _with(QKV, q, HIDDEN, tp_size=1)
    attn.o_proj = _with(Row, HIDDEN, HEADS * HEAD_DIM, tp_size=1, reduce_results=True)
    attn.rotary_emb = _with(Rotary, rotary_dim=HEAD_DIM)
    attn.attn = _with(
        Attention,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_size=HEAD_DIM,
        kv_cache_dtype="auto",
        kv_cache_torch_dtype=torch.bfloat16,
        sliding_window=None,
        kv_sharing_target_layer_name=None,
    )
    attn.q_norm = _with(RMSNorm, HEAD_DIM)
    attn.k_norm = _with(RMSNorm, HEAD_DIM)
    mlp = Qwen3MLP()
    mlp.gate_up_proj = _with(Merged, 2 * INTER, HIDDEN, tp_size=1)
    mlp.down_proj = _with(Row, HIDDEN, INTER, tp_size=1, reduce_results=True)
    mlp.act_fn = SiluAndMul()
    layer = Qwen3DecoderLayer()
    layer.self_attn, layer.mlp = attn, mlp
    layer.input_layernorm = _with(RMSNorm, HIDDEN)
    layer.post_attention_layernorm = _with(RMSNorm, HIDDEN)
    return layer


def _qwen3_8b(layers: int = 2) -> nn.Module:
    model = Qwen3Model()
    model.embed_tokens = _with(Embedding, VOCAB, HIDDEN, tp_size=1)
    model.layers = nn.ModuleList(_layer() for _ in range(layers))
    model.norm = _with(RMSNorm, HIDDEN)
    top = Qwen3ForCausalLM()
    top.model = model
    top.lm_head = _with(LMHead, VOCAB, HIDDEN, tp_size=1)
    top.logits_processor = Logits()
    return top


def _expected_layer(i: int) -> list[Module]:
    p = f"model.layers.{i}."
    return [
        Module(p + "self_attn.qkv_proj", "gemm", (6144, HIDDEN), "bf16", layer=i),
        Module(p + "self_attn.o_proj", "gemm", (HIDDEN, 4096), "bf16", layer=i),
        Module(p + "self_attn.rotary_emb", "rotary", (HEAD_DIM,), layer=i),
        Module(
            p + "self_attn.attn",
            "attention",
            (HEADS, KV_HEADS, HEAD_DIM),
            "bf16",
            layer=i,
        ),
        Module(
            p + "self_attn.attn.kv_write",
            "kv_write",
            (HEADS, KV_HEADS, HEAD_DIM),
            "bf16",
            layer=i,
        ),
        Module(p + "self_attn.q_norm", "norm", (HEADS * HEAD_DIM,), layer=i),
        Module(p + "self_attn.k_norm", "norm", (KV_HEADS * HEAD_DIM,), layer=i),
        Module(p + "mlp.gate_up_proj", "gemm", (2 * INTER, HIDDEN), "bf16", layer=i),
        Module(p + "mlp.down_proj", "gemm", (HIDDEN, INTER), "bf16", layer=i),
        Module(p + "mlp.act_fn", "act", (INTER,), layer=i),
        Module(p + "input_layernorm", "norm", (HIDDEN,), layer=i),
        Module(p + "post_attention_layernorm", "norm", (HIDDEN,), layer=i),
    ]


def test_qwen3_8b_walks_to_the_modules_the_roofline_prices():
    assert walk.walk(_qwen3_8b()) == [
        Module("model.embed_tokens", "embedding", (HIDDEN,)),
        *_expected_layer(0),
        *_expected_layer(1),
        Module("model.norm", "norm", (HIDDEN,)),
        Module("lm_head", "lm_head", (VOCAB, HIDDEN), "bf16"),
    ]


@pytest.mark.parametrize("named", [True, False])
def test_an_embedding_that_is_the_head_is_priced_as_both(named):
    # Domyn Edge's `lm_head` is its embedding, and a Gemma 2 has none. Any other tied
    # model's is a `ParallelLMHead` of the embedding's weight.
    tree = _qwen3_8b()
    del tree.lm_head
    if named:
        tree.lm_head = tree.model.embed_tokens
    assert walk.walk(tree) == walk.walk(_qwen3_8b())


@pytest.mark.parametrize("head", [HEAD_DIM, HEAD_DIM + 32])
@pytest.mark.parametrize("offsets, kernels", [(False, 15), (True, 17)])
def test_an_eager_longrope_is_priced_a_floor_a_kernel(offsets, kernels, head):
    # Where the whole head rotates, vLLM joins Q and K each with nothing.
    kernels -= 2 * (head == HEAD_DIM)
    tree = _qwen3_8b()
    for layer in tree.model.layers:
        rope = _with(LongRoPE, rotary_dim=HEAD_DIM, head_size=head)
        rope.use_long_rope = offsets
        layer.self_attn.rotary_emb = rope
    decode = BatchView((RequestShape(1, 512, decode=True),), produces_output=True)
    before = _terms(StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b())), decode)

    def built(eager):
        d = Deployment(machine=MACHINE, modules=walk.walk(tree), fuses=not eager)
        return _terms(build_backend({"step_roofline": True}, d), decode)

    after = built(eager=True)
    assert built(eager=False) == before
    floor = 2 * MACHINE.value("device.kernel_floor_s")
    assert before.pop("roofline.rotary") == pytest.approx(floor)
    assert after.pop("roofline.rotary") == pytest.approx(kernels * floor)
    assert after == before


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("wide", [64, 48])
@pytest.mark.parametrize(
    "graph, moved",
    [
        # The launches of each price and the values a head they move beside V: the
        # padded V, or its fill, then its copy and those of Q's rope part, out and
        # back, and of K's two parts.
        ("cut", [(1, HEAD_DIM)]),
        ("whole", [(1, HEAD_DIM)]),
        (
            "eager",
            [(1, HEAD_DIM), (5, 2 * 32 + 2 * 32 + 2 * (HEAD_DIM - 32) + 32)],
        ),
    ],
)
def test_minicpm3_is_priced_its_cache_write_and_the_launches_beside_it(
    graph, moved, wide, rows
):
    MiniCPM3Attention = _cls("vllm.model_executor.models.minicpm3.MiniCPM3Attention")
    tree, eager = _qwen3_8b(), graph == "eager"

    def terms():
        modules = walk.walk(tree, graph == "whole")
        d = Deployment(machine=MACHINE, modules=modules, fuses=not eager)
        return _terms(build_backend({"step_roofline": True}, d), step)

    step = BatchView((RequestShape(rows, 8192, rows == 1),), produces_output=True)
    before = terms()
    floor = MACHINE.value("device.kernel_floor_s")
    assert before["roofline.kv_write"] >= 2 * floor
    for layer in tree.model.layers:
        layer.self_attn.__class__ = MiniCPM3Attention
        layer.self_attn.__dict__.update(v_head_dim=wide, qk_rope_head_dim=32)
    after = terms()
    # The pad reads V, and where eager writes it over the fill. The cut moves it.
    each = [
        Module("x", "hc_mix", (HEADS * (n + wide), 0), kernels=kernels)
        for kernels, n in [*moved, (1, wide)]
    ]
    want = 2 * _terms(StepRooflineBackend(MACHINE, each), step)["roofline.hc_mix"]
    assert after.pop("roofline.launch") == pytest.approx(want)
    assert after == before
    assert want > 2 * (1 + sum(kernels for kernels, _ in moved)) * floor


@pytest.mark.parametrize("cache", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize(
    "backend, attrs, formats",
    [
        ("ROCM_ATTN", {}, ("bf16", "bf16")),
        ("FLASH_ATTN", {}, ("bf16", "fp8")),
        ("FLASH_ATTN", {"has_sink": True}, ("bf16", "bf16")),
        ("FLASH_ATTN", {"head_size": 32}, ("bf16", "bf16")),
        ("ROCM_AITER_UNIFIED_ATTN", {}, ("fp8", "fp8")),
        ("ROCM_AITER_UNIFIED_ATTN", {"has_sink": True}, ("fp8", "fp8")),
        ("TRITON_ATTN", {}, ("fp8", "fp8")),
    ],
)
def test_an_fp8_cache_is_multiplied_in_its_backends_format(
    backend, attrs, formats, cache
):
    layer = _layer()
    attn = layer.self_attn.attn
    attn.__dict__.update(
        {"has_sink": False, **attrs},
        kv_cache_dtype=cache,
        kv_cache_torch_dtype=torch.uint8,
        get_attn_backend=lambda: NS(get_name=lambda: backend),
    )
    [m] = [m for m in walk.walk(layer) if m.kind == "attention"]
    decode = BatchView((RequestShape(1, 512, decode=True),) * 8)
    prefill = BatchView((RequestShape(512, 512, False),))
    ran = [*_work(m, prefill, 0, 0).flops_by_format]
    ran += _work(m, decode, 0, 0).flops_by_format
    assert tuple(ran) == formats


@pytest.mark.parametrize(
    "cache", ["fp8_e5m2", "fp8_per_token_head", "int4_per_token_head", "nvfp4"]
)
def test_no_other_cache_vllm_holds_as_uint8_is_priced(cache):
    layer = _layer()
    layer.self_attn.attn.__dict__.update(
        kv_cache_dtype=cache,
        kv_cache_torch_dtype=torch.uint8,
        get_attn_backend=lambda: NS(get_name=lambda: "TRITON_ATTN"),
    )
    odd = [m.name for m in walk.walk(layer) if m.kind == UNCLASSIFIED]
    assert odd == ["Attention at self_attn.attn"]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("rows", [1, 2, 2048])
@pytest.mark.parametrize("turns", [True, False])
@pytest.mark.parametrize(
    "graph, moved",
    [("cut", [6]), ("stock", [6, 4]), ("once", [6, 4]), ("eager", [4, 6, 4])],
)
def test_muse_glimmers_gate_and_query_scale_are_the_launches_vllm_makes(
    graph, moved, turns, rows, ranks
):
    layer, wide = _layer(), HEADS * HEAD_DIM // ranks
    attn = layer.self_attn
    if not turns:  # no rope's kernel to fuse the scaling into
        attn.rotary_emb, moved = None, [6, 4] if graph == "cut" else moved
    muse = "vllm.model_executor.models.muse_glimmer.MuseGlimmerAttention"
    attn.__class__, attn.scale_query_by = _cls(muse), 2.0
    attn.attn.num_heads = HEADS // ranks
    attn.attn.num_kv_heads = KV_HEADS if ranks == 1 else 1
    attn.output_gate_proj = _with(QKV, wide, HIDDEN, tp_size=ranks)
    prefill = BatchView((RequestShape(rows, 2048, decode=False),), produces_output=True)
    modules = walk.walk(layer, *GRAPHS[graph])
    d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
    terms = _terms(build_backend({"step_roofline": True}, d), prefill)
    # Bytes an element, over the machine's own bandwidth for them.
    each = [Module("x", "hc_mix", (n * wide // 2, 0)) for n in moved]
    # Q's copy and K's, which are views of one row unless a graph of more serves it.
    if graph == "once" or graph != "cut" and rows > 1:
        each.append(Module("x", "hc_mix", (2 * wide, 0)))
        if ranks == 1:  # K's copy, a view of one head at 2 ranks
            each.append(Module("x", "hc_mix", (2 * KV_HEADS * HEAD_DIM, 0)))
    want = _terms(StepRooflineBackend(MACHINE, each), prefill)["roofline.hc_mix"]
    launched = terms["roofline.launch"] + terms.get("roofline.copy", 0)
    assert launched == pytest.approx(want)
    assert want >= len(each) * MACHINE.value("device.kernel_floor_s")


#: What `walk` is told of a graph: `cut` is the default mode's, `stock` that of mode 1 and
#: `once` that of mode 2.
GRAPHS = {
    "cut": (False, False, True),
    "whole": (True, False, True),
    "stock": (True, True, False),
    "once": (True, True, True),
    "eager": (False, False, False),
}
#: The graphs that call vLLM's norm and rotary ops.
CALLS = ("stock", "once")


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("kv_heads", [KV_HEADS, HEADS])
@pytest.mark.parametrize(
    "model, norms, groups",
    [
        ("qwen3.Qwen3", "q_norm k_norm", 1),
        ("lfm2.Lfm2", "q_layernorm k_layernorm", 1),
        ("some.Query", "query_layernorm key_layernorm", 1),
        ("granite.Granite", "", 1),
        ("k2_horizon.K2Horizon", "q_norm k_norm", 4),
        ("some.LowRank", "q_a_layernorm kv_a_layernorm", 1),
        ("llama4.Llama4", "qk_norm", 1),
        ("muse_glimmer.MuseGlimmer", "qk_norm", 1),
    ],
)
def test_the_default_mode_turns_q_and_k_in_a_kernel_each_unless_of_one_size(
    model, norms, groups, kv_heads, graph
):
    layer = _layer()
    attn = layer.self_attn
    attn.__class__ = _cls(f"vllm.model_executor.models.{model}Attention")
    attn.num_kv_heads = attn.attn.num_kv_heads = kv_heads
    del attn.q_norm, attn.k_norm
    for name in norms.split():
        setattr(attn, name, _with(RMSNorm, HEAD_DIM, n_groups=groups))
    modules = [
        m
        for m in walk.walk(layer, *GRAPHS[graph])
        if m.name.startswith("self_attn.") and m.kind in ("norm", "rotary")
    ]
    qk = [HEADS * HEAD_DIM, kv_heads * HEAD_DIM] if norms else []
    if low_rank := "_a_" in norms:  # norms between the two halves of a projection
        qk = [HEAD_DIM, HEAD_DIM]
    want = [HEAD_DIM, *qk]
    if graph in ("cut", "whole") and "Glimmer" not in model:
        folds = qk and groups == 1 and norms != "qk_norm" and not low_rank
        q, k = qk if folds else (0, 0)
        want = [HEAD_DIM + q + k] if kv_heads == HEADS else [HEAD_DIM + q, k]
        want += [] if folds else qk
    assert [m.dims[0] for m in modules] == want
    decode = BatchView((RequestShape(1, 512, decode=True),))
    price = sum(_terms(StepRooflineBackend(MACHINE, modules), decode).values())
    # A floor each, and their few bytes.
    assert round(price / MACHINE.value("device.kernel_floor_s")) == len(want)


@pytest.mark.parametrize("kv_heads", [KV_HEADS, HEADS])
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_longrope_is_a_kernel_for_q_and_one_for_k_unless_of_one_size(graph, kv_heads):
    layer = _layer()
    attn = layer.self_attn
    attn.num_kv_heads = attn.attn.num_kv_heads = kv_heads
    step = BatchView((RequestShape(1, 512, decode=True),))

    def priced():
        modules = walk.walk(layer, *GRAPHS[graph])
        d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
        ropes = [m for m in modules if m.kind == "rotary"]
        moved = sum(_work(m, step, 1, 1).bytes for m in ropes)
        return _terms(build_backend({"step_roofline": True}, d), step), moved

    plain, moved = priced()
    attn.rotary_emb = _with(LongRoPE, rotary_dim=HEAD_DIM, use_long_rope=False)
    attn.rotary_emb.head_size = HEAD_DIM
    long, still = priced()
    # The default mode takes two for a plain rope too, which modes 1 and 2 call.
    more = 12 if graph == "eager" else graph in CALLS and kv_heads != HEADS
    floors = more * MACHINE.value("device.kernel_floor_s")
    rope = plain.pop("roofline.rotary") + floors
    assert long.pop("roofline.rotary") == pytest.approx(rope)
    assert (long, still) == (plain, moved)


@pytest.mark.parametrize("graph", GRAPHS)
def test_a_norm_over_the_tp_groups_q_or_k_keeps_its_all_gather(graph):
    layer, wide = _layer(), [2 * n * HEAD_DIM for n in (HEADS, KV_HEADS)]
    attn = layer.self_attn
    attn.__dict__.update(tp_size=2, head_dim=HEAD_DIM)
    attn.q_norm, attn.k_norm = (_with(RMSNorm, n) for n in wide)
    modules = walk.walk(layer, *GRAPHS[graph])
    assert [m.dims[0] for m in modules if m.kind == "norm" and m.gathers] == wide


def _launched(attention, graph, rows, each, **attrs):
    """What `attention` launches beside Qwen3's, whose other prices it keeps, and the
    price of `each`: the values a token a launch moves, and the kernels it is made of.
    """
    step = BatchView((RequestShape(rows, 8192, rows == 1),), produces_output=True)
    layer = _layer()

    def terms():
        modules = walk.walk(layer, *GRAPHS[graph])
        d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
        return _terms(build_backend({"step_roofline": True}, d), step)

    before = terms()
    layer.self_attn.__class__ = _cls(f"vllm.model_executor.models.{attention}")
    layer.self_attn.__dict__.update(attrs)
    after = terms()
    launched = after.pop("roofline.launch", 0) + after.pop("roofline.copy", 0)
    assert after == before
    want = 0
    for n, kernels in each:
        alone = [Module("x", "hc_mix", (n, 0), kernels=kernels)]
        want += _terms(StepRooflineBackend(MACHINE, alone), step)["roofline.hc_mix"]
    return launched, pytest.approx(want)


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("graph", GRAPHS)
def test_afmoes_output_gate_is_a_product_and_eagerly_a_sigmoid_too(graph, rows):
    wide = HEADS * HEAD_DIM
    each = [(3 * wide, 1)] + [(2 * wide, 1)] * (graph == "eager")
    gate = {"gate_proj": object()}
    launched, want = _launched("afmoe.AfmoeAttention", graph, rows, each, **gate)
    assert launched == want


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("ranks, kv_heads", [(1, KV_HEADS), (2, 2 * KV_HEADS), (1, 1)])
@pytest.mark.parametrize("graph", GRAPHS)
def test_internlm2s_copies_of_its_joined_qkv_are_the_launches_vllm_makes(
    graph, ranks, kv_heads, rows
):
    q, k = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    each = {
        "cut": [2 * k * ranks],
        "whole": [2 * k],
        "stock": [2 * k, 2 * q, 2 * k],
        "once": [2 * k, 2 * q, 2 * k],
        "eager": [2 * q * ranks, 2 * k * ranks, 2 * k * ranks],
    }[graph]
    if ranks > 1:  # every rank's Q, K and V joined
        each = [*each, 2 * (q + 2 * k) * ranks]
        # The floor of the gather's own copy, a view of one row.
        each += [0] * (rows > 1)
    if kv_heads == 1:  # all views
        each = []
    launched, want = _launched(
        "internlm2.InternLM2Attention",
        graph,
        rows,
        [(n, 1) for n in each],
        tp_size=ranks,
        total_num_kv_heads=kv_heads,
    )
    assert launched == want


@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("model", ["internlm2.InternLM2", "qwen3.Qwen3"])
def test_internlm2_alone_gathers_every_ranks_qkv(model, ranks):
    layer = _layer()
    attn = layer.self_attn
    attn.__class__ = _cls(f"vllm.model_executor.models.{model}Attention")
    attn.__dict__.update(tp_size=ranks, total_num_kv_heads=KV_HEADS * ranks)
    attn.wqkv = _with(QKV, 6144, HIDDEN, tp_size=ranks)
    [m] = [m for m in walk.walk(layer) if m.name == "self_attn.wqkv"]
    decode = BatchView((RequestShape(1, 512, decode=True),) * 8)
    gathers = model == "internlm2.InternLM2" and ranks > 1
    want = allgather(ranks, 8 * ranks * 6144 * 2).comm if gathers else ()
    assert _work(m, decode, 8, 8).comm == want


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize(
    "scaling", [{}, {"llama_4_scaling_beta": 0.0}, {"llama_4_scaling_beta": 0.1}]
)
def test_mistrals_scaling_of_q_is_eight_launches_eagerly_and_one_before_a_called_rope(
    scaling, graph, rows
):
    scales = graph in ("eager", *CALLS) and any(scaling.values())
    # Inductor fuses the eight into one.
    each = [(2 * HEADS * HEAD_DIM, 1 if graph in CALLS else 8)] * scales
    launched, want = _launched("mistral.MistralAttention", graph, rows, each, **scaling)
    assert launched == want


def _scaled_sums(self, h):  # Granite's and MiniCPM's
    h = h + self.self_attn(self.input_layernorm(h)) * 0.5
    return h + self.mlp(self.post_attention_layernorm(h)) * 0.5


def test_a_layers_own_sums_are_launches_where_no_norm_fuses_them():
    prefill = BatchView((RequestShape(2048, 2048, decode=False),), produces_output=True)

    def terms(layer, graph):
        modules = walk.walk(layer, *GRAPHS[graph])
        d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
        return _terms(build_backend({"step_roofline": True}, d), prefill)

    layer = _layer()
    bare = terms(layer, "cut")
    layer.__class__ = type("Layer", (nn.Module,), {"forward": _scaled_sums})
    # Bytes an element, over the machine's own bandwidth for them. Inductor fuses the
    # scalings into the sums.
    for graph, moved in (("eager", (4, 4, 6, 6)), ("once", (6, 6))):
        each = [Module("x", "hc_mix", (n * HIDDEN // 2, 0)) for n in moved]
        want = _terms(StepRooflineBackend(MACHINE, each), prefill)["roofline.hc_mix"]
        assert terms(layer, graph)["roofline.launch"] == pytest.approx(want)
    # A norm's kernel runs each sum, which costs its bytes and no launch.
    norms = [Module("x", "norm", (HIDDEN,), residual=2)] * 2
    bare |= _terms(StepRooflineBackend(MACHINE, norms), prefill)
    assert terms(layer, "cut") == terms(layer, "whole") == bare


def _post_norms(self, h):  # Exaone 4's
    r, h = h, self.self_attn(h)
    h = r + self.input_layernorm(h)
    return h + self.post_attention_layernorm(self.mlp(h))


@pytest.mark.parametrize("graph", GRAPHS)
# ChatGLM's name for it, and none, as in a pipeline's earlier stage.
@pytest.mark.parametrize("final", ["norm", "final_layernorm", None])
@pytest.mark.parametrize(
    "forward, sums, last",
    [
        # Values beside its input and output, of each layer's norms and the last stage's end.
        # The first also writes the embedding, which its kernel looks up.
        (_scaled_sums, [3, 2, 2, 2], [1, 0]),
        # The last addition's kernel runs the final norm.
        (_post_norms, [1, 1, 1, 1], [1]),
    ],
)
def test_a_fused_sum_moves_what_inductors_kernels_do(forward, sums, last, final, graph):
    tree = _qwen3_8b()
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
    norm = tree.model._modules.pop("norm")
    if final:
        setattr(tree.model, final, norm)
        sums = sums[:-1] + last
    walked = walk.walk(tree, *GRAPHS[graph])
    norms = [m for m in walked if m.kind == "norm" and "self_attn" not in m.name]
    if graph in ("eager", *CALLS):  # whose additions are launches of their own
        sums = [0] * len(norms)
    assert [m.residual for m in norms if not m.eager] == sums
    adds = [m.eager for m in walked if m.name.endswith(".add")]
    assert adds == [graph not in CALLS] * 4


def _both_norms(self, h):  # Muse Glimmer's
    h = h + self.post_attention_layernorm(self.self_attn(self.input_layernorm(h)))
    return h + self.post_mlp_layernorm(self.mlp(self.pre_mlp_layernorm(h)))


def _both_handed(self, h, residual):  # Gemma 2's: the norm ahead of a block adds
    if residual is None:
        residual, h = h, self.input_layernorm(h)
    else:
        h, residual = self.input_layernorm(h, residual)
    h = self.post_attention_layernorm(self.self_attn(h))
    h, residual = self.pre_mlp_layernorm(h, residual)
    return self.post_mlp_layernorm(self.mlp(h)), residual


def _both_or_one(self, h, residual):  # openPangu's
    h, residual = self.input_layernorm(h, residual)
    h = self.self_attn(h)
    if self.sandwich_norm:
        h = self.post_attention_layernorm(h)
        h, residual = self.pre_mlp_layernorm(h, residual)
    else:
        h, residual = self.post_attention_layernorm(h, residual)
    h = self.mlp(h)
    if self.sandwich_norm:
        h = self.post_mlp_layernorm(h)
    return h, residual


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize(
    "forward, sums",
    [
        (_both_norms, [3, 2, 2, 1, 0]),
        (_both_handed, [1, 2, 2, 2, 1]),
        (_both_or_one, [1, 2, 2, 2, 1]),
    ],
)
def test_a_blocks_output_norm_runs_in_the_kernel_of_the_next_norm(forward, sums, graph):
    tree = _qwen3_8b()
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
        layer.pre_mlp_layernorm = _with(RMSNorm, HIDDEN)
        layer.post_mlp_layernorm = _with(RMSNorm, HIDDEN)
    if forward is not _both_norms:
        ends = {"forward": lambda self, h, residual: self.norm(h, residual)}
        tree.model.__class__ = type("Model", (nn.Module,), ends)
    walked = walk.walk(tree, *GRAPHS[graph])
    norms = [m for m in walked if m.kind == "norm" and "self_attn" not in m.name]
    # An eager step drops no `eager` row.
    norms = [m for m in norms if graph == "eager" or not m.eager]
    if graph in ("eager", *CALLS):
        assert len(norms) == 9
        return
    ahead = "input_layernorm", "pre_mlp_layernorm"
    want = [f"model.layers.{i}.{n}" for i in (0, 1) for n in ahead]
    assert [m.name for m in norms] == [*want, "model.norm"]
    assert [m.residual for m in norms] == sums


def _embed(self, ids):
    return self.embed_norm(self.embed_tokens(ids))


def _normed(self, ids):  # Muse Glimmer's model: norms the embedding too
    h = self.embed(ids)
    for layer in self.layers:
        h = layer(h)
    return self.norm(h)


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("forward", [_scaled_sums, _post_norms])
def test_an_embeddings_norm_runs_in_the_first_layers_first_norm(
    forward, scaled, ranks, graph
):
    tree = _qwen3_8b()
    tree.model.config = NS(scale_emb=12.0) if scaled else None
    own = {"forward": _normed, "embed": _embed}
    tree.model.__class__ = type("Model", (nn.Module,), own)
    tree.model.embed_tokens.tp_size = ranks
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
    bare = {m.name: m for m in walk.walk(tree, *GRAPHS[graph])}
    norm = tree.model._modules.pop("norm")
    tree.model.embed_norm, tree.model.norm = _with(RMSNorm, HIDDEN), norm
    walked = {m.name: m for m in walk.walk(tree, *GRAPHS[graph])}
    fused = forward is _scaled_sums and graph not in CALLS
    assert walked.pop("model.embed_norm").eager == fused
    # The last addition's kernel runs the final norm where a layer norms what it adds.
    last = forward is _post_norms and graph in ("cut", "whole")
    assert walked["model.norm"].eager == last
    if fused and graph != "eager" and ranks > 1 and not scaled:
        # The normed embedding leaves the kernel, for the sum behind the attention. One
        # that is scaled ahead of its norm leaves it once.
        first = bare["model.layers.0.input_layernorm"]
        bare[first.name] = dataclasses.replace(first, residual=first.residual + 1)
    assert walked == bare


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize(
    "forward, groups", [(_scaled_sums, 1), (_scaled_sums, 4), (_post_norms, 1)]
)
def test_the_first_norms_kernel_looks_the_embedding_up(
    forward, groups, scaled, ranks, graph
):
    tree = _qwen3_8b()
    tree.model.config = NS(scale_emb=12.0) if scaled else None
    tree.model.embed_tokens.tp_size = ranks
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
        layer.input_layernorm.n_groups = groups  # K2 Horizon's of several is a call
    modules = walk.walk(tree, *GRAPHS[graph])
    d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
    decode = BatchView((RequestShape(1, 1024, decode=True),) * 32)
    terms = _terms(build_backend({"step_roofline": True}, d), decode)
    starts = forward is _scaled_sums and groups == 1 and graph in ("cut", "whole")
    assert ("roofline.embedding" in terms) != (starts and ranks == 1)
    # The kernel reads the table for the norm's input, and writes the embedding too. On two
    # ranks it writes only one that it scales.
    firsts = [m.residual for m in modules if m.name.endswith(".input_layernorm")]
    assert firsts[0] - firsts[1] == (starts and (ranks == 1 or scaled))


def _handed(self, h, residual):  # Domyn Edge's, whose names are its own
    if residual is None:
        residual, h = h, self.pre_attention_norm(h)
    else:
        h, residual = self.pre_attention_norm(h, residual)
    h = self.self_attn(h)
    if self.training:  # openPangu's, under its `sandwich_norm`
        h = self.post_attention_layernorm(h)
    h, residual = self.post_attention_layernorm(h, residual)
    return self.mlp(h), residual


def _ends(self, h, residual):
    for layer in self.h:
        h, residual = layer(h, residual)
    h, _ = self.norm(h, residual)
    return h


@pytest.mark.parametrize("graph", GRAPHS)
def test_a_norm_handed_the_residual_reads_it_and_writes_the_sum(graph):
    tree = _qwen3_8b()
    tree.model.embed_tokens.tp_size = 2  # so no norm looks it up
    tree.model.h = tree.model._modules.pop("layers")  # EXAONE's name for them
    for layer in tree.model.h:
        layer.pre_attention_norm = layer._modules.pop("input_layernorm")
    bare = walk.walk(tree, *GRAPHS[graph])
    assert not [m for m in bare if m.residual]
    for layer in tree.model.h:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": _handed})
    tree.model.__class__ = type("Model", (nn.Module,), {"forward": _ends})
    walked = walk.walk(tree, *GRAPHS[graph])
    assert {m.name: m.residual for m in walked if m.residual} == {
        "model.h.0.post_attention_layernorm": 2,
        "model.h.1.pre_attention_norm": 2,
        "model.h.1.post_attention_layernorm": 2,
        # Nothing reads its sum, which Inductor drops from a kernel of its own.
        "model.norm": 1 if graph in ("cut", "whole") else 2,
    }
    assert [dataclasses.replace(m, residual=0) for m in walked] == bare
    # Mistral's own `forward` hands the call to the base's.
    own = {"forward": lambda self, h, residual: super().forward(h, residual)}
    tree.model.__class__ = type("Mistral", (type(tree.model),), own)
    assert walk.walk(tree, *GRAPHS[graph]) == walked


def _launches(tree, change, graph, rows):
    """What `change` adds to the launches of `tree`, whose other prices it keeps."""
    step = BatchView((RequestShape(rows, 8192, rows == 1),))

    def terms():
        modules = walk.walk(tree, *GRAPHS[graph])
        d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
        return _terms(build_backend({"step_roofline": True}, d), step)

    before = terms()
    change(tree)
    after = terms()
    launched = after.pop("roofline.launch", 0) + after.pop("roofline.copy", 0)
    assert after == before
    return launched


def _norms(tree):
    """`tree`'s norms of the hidden states, and those of Q and K."""
    layers, attns = tree.model.layers, [y.self_attn for y in tree.model.layers]
    wide = [n for y in layers for n in (y.input_layernorm, y.post_attention_layernorm)]
    return [*wide, tree.model.norm], [n for a in attns for n in (a.q_norm, a.k_norm)]


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("graph", GRAPHS)
def test_k2_horizons_grouped_norms_cost_the_launch_floors_vllm_makes(
    graph, groups, rows
):
    grouped = _cls("vllm.model_executor.models.k2_horizon.K2HorizonRMSNorm", RMSNorm)

    def change(of):
        def swap(tree):
            for norm in _norms(tree)[of]:
                norm.__class__, norm.n_groups = grouped, groups

        return swap

    floor = MACHINE.value("device.kernel_floor_s") * (groups > 1)
    # A fill, a scaling and an addition, which the first of the 5 norms has not.
    wide = _launches(_qwen3_8b(), change(0), graph, rows)
    assert wide == pytest.approx(14 * floor)
    # Of Q and K each a fill, a scaling the rope does not fuse, and a copy, a view of one
    # row unless the graph of more serves it.
    each = 1 + (graph in ("eager", *CALLS)) + (rows > 1 or GRAPHS[graph][2])
    tree = _qwen3_8b()
    for layer in tree.model.layers:  # whose kernels an ungrouped norm joins
        del layer.self_attn.rotary_emb
    qk = _launches(tree, change(1), graph, rows)
    assert qk == pytest.approx(4 * each * floor)


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_gemma_norms_weight_is_a_launch_floor_unless_fused_and_two_eagerly(
    graph, rows
):
    def swap(tree):
        wide, qk = _norms(tree)
        for norm in wide + qk:
            norm.__class__ = GemmaRMSNorm

    each = {"eager": 2, "stock": 1, "once": 1}.get(graph, 0)
    floor = MACHINE.value("device.kernel_floor_s")
    launched = _launches(_qwen3_8b(), swap, graph, rows)
    assert launched == pytest.approx(9 * each * floor)


@pytest.mark.parametrize("rows", [1, 8192])
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize(
    "factor, value, divides",
    [
        ("normalizer", 12.0, 0),
        ("mup_enabled", True, 0),
        ("mup_enabled", False, 0),
        ("embedding_multiplier", 12.0, 0),
        ("scale_emb", 12.0, 1),
    ],
)
def test_a_model_that_scales_outside_its_layers_launches_it(
    factor, value, divides, graph, ranks, rows
):
    tree = _qwen3_8b()
    tree.model.embed_tokens.tp_size = ranks

    def swap(tree):
        # Gemma's and AFMoE's models hold it themselves, the others' configs do.
        tree.model.config = NS()
        held = factor in ("normalizer", "mup_enabled")
        setattr(tree.model if held else tree.model.config, factor, value)
        if divides:
            tree.scale_width = 9.0

    # The embedding's kernel or the first norm's fuses it, unless an all-reduce is ahead of
    # it and the norm is called.
    scales = bool(value) and (graph == "eager" or ranks > 1 and graph in CALLS)
    each = StepRooflineBackend(MACHINE, [Module("x", "hc_mix", (HIDDEN, HIDDEN))])
    step = BatchView((RequestShape(rows, 8192, rows == 1),))
    want = (scales + divides) * _terms(each, step)["roofline.hc_mix"]
    assert _launches(tree, swap, graph, rows) == pytest.approx(want)


@pytest.mark.parametrize("model", ["muse_glimmer.MuseGlimmer", "llama4.Llama4"])
@pytest.mark.parametrize("eager", [False, True])
def test_a_norm_shared_by_query_and_key_costs_what_one_for_each_does(model, eager):
    def terms(attention, *norms):
        attn = _with(attention, head_dim=128, num_heads=16, num_kv_heads=4)
        for name in norms:
            setattr(attn, name, _with(RMSNorm, 128))
        d = Deployment(machine=MACHINE, modules=walk.walk(attn), fuses=not eager)
        decode = BatchView((RequestShape(1, 512, decode=True),), produces_output=True)
        return _terms(build_backend({"step_roofline": True}, d), decode)

    shared = _cls(f"vllm.model_executor.models.{model}Attention")
    two = terms(Qwen3Attention, "q_norm", "k_norm")
    assert terms(shared, "qk_norm") == two
    assert two["roofline.norm"] >= 2 * MACHINE.value("device.kernel_floor_s")


def test_a_layer_that_shares_anothers_cache_writes_none():
    tree = _qwen3_8b()
    tree.model.layers[1].self_attn.attn.kv_sharing_target_layer_name = "layers.0"
    writes = [m.layer for m in walk.walk(tree) if m.kind == "kv_write"]
    assert writes == [0]


def test_a_row_linear_that_reduces_joins_its_tp_group():
    layer = _layer()
    layer.self_attn.o_proj.tp_size = 2
    layer.mlp.down_proj.reduce_results = False
    by_name = {m.name: m for m in walk.walk(layer)}
    assert by_name["self_attn.o_proj"].ranks == 2
    assert by_name["mlp.down_proj"].ranks == 1


def test_an_unmatched_leaf_is_one_unclassified_module_a_type():
    tree = _qwen3_8b(layers=1)
    Mystery = _cls("vllm.model_executor.layers.mystery.Mystery")
    tree.model.extra, tree.model.more = Mystery(), Mystery()
    tree.model.layers[0].self_attn.attn.sliding_window = 4096
    odd = [m for m in walk.walk(tree) if m.kind == UNCLASSIFIED]
    assert odd == [
        Module("Attention at model.layers.0.self_attn.attn", UNCLASSIFIED),
        Module("Mystery at model.extra", UNCLASSIFIED),
    ]


def test_a_layer_run_several_times_a_forward_is_unclassified():
    # HRM's, which holds an attention for each run beside the linears all of them share.
    layer = _layer()
    attn = layer.self_attn
    attn.__class__ = _cls("vllm.model_executor.models.hrm_text.HrmTextAttention")
    attn.attn_per_step = nn.ModuleDict({"0": attn.attn})
    del attn.attn
    assert UNCLASSIFIED not in [m.kind for m in walk.walk(layer)]  # a single run
    attn.attn_per_step["1"] = _layer().self_attn.attn
    odd = [m for m in walk.walk(layer) if m.kind == UNCLASSIFIED]
    why = "HrmTextAttention at self_attn, which a forward runs 2 times"
    assert odd == [Module(why, UNCLASSIFIED)]


def _new(req_id, prompt, computed=0, **asked):
    params = NS(**{"logprobs": None, "num_logprobs": None} | asked)
    return NS(
        req_id=req_id,
        prefill_token_ids=[0] * prompt,
        num_computed_tokens=computed,
        sampling_params=params,
    )


def _so(new=(), cached=(), finished=(), **scheduled):
    return NS(
        scheduled_new_reqs=list(new),
        scheduled_cached_reqs=NS(
            req_ids=[r for r, _ in cached], num_computed_tokens=[c for _, c in cached]
        ),
        finished_req_ids=set(finished),
        num_scheduled_tokens=scheduled,
    )


def test_projection_keeps_prefill_lengths_across_steps():
    lens = {}
    # a: a chunked prefill of 10; b: a 3-token prompt with 2 cached,
    # whose one token costs what a decode's does.
    first = _so(new=[_new("a", 10), _new("b", 3, computed=2)], a=6, b=1)
    assert project.batch_view(first, lens, {}) == BatchView(
        (RequestShape(6, 6, decode=False), RequestShape(1, 3, decode=True)),
        produces_output=True,
    )
    assert project.scheduled(first) == [("a", 6, 0), ("b", 1, 2)]
    second = _so(cached=[("a", 6), ("b", 3)], a=4, b=1)
    assert project.batch_view(second, lens, {}).requests == (
        RequestShape(4, 10, decode=False),
        RequestShape(1, 4, decode=True),
    )
    third = _so(cached=[("a", 10)], finished=["b"], a=1)
    assert project.batch_view(third, lens, {}).requests == (
        RequestShape(1, 11, decode=True),
    )
    assert lens == {"a": 10}


def test_a_step_with_one_asking_request_states_every_rows_logprobs():
    lens, asks = {}, {}

    def logprobs(*new, cached=(), finished=(), **rows):
        so = _so(new=new, cached=cached, finished=finished, **rows)
        return project.batch_view(so, lens, asks).logprobs

    assert logprobs(_new("a", 4), a=4) is None
    # b asks for its top 5, c for chosen token ids alone.
    b = _new("b", 4, logprobs=5, num_logprobs=5)
    asked = logprobs(b, cached=[("a", 4)], a=1, b=4)
    assert asked == Logprobs(2, project.LOGPROB_PASSES, top=5)
    c = _new("c", 4, num_logprobs=2)
    # b is not of this step, though it still runs.
    asked = logprobs(c, cached=[("a", 5)], a=1, c=4)
    assert asked == Logprobs(2, project.LOGPROB_PASSES)
    assert logprobs(cached=[("a", 6)], finished=["b", "c"], a=1) is None
    assert asks == {}
    # d asks for the whole vocabulary, more than e's 5.
    every = _new("d", 4, logprobs=-1, num_logprobs=VOCAB)
    five = _new("e", 4, logprobs=5, num_logprobs=5)
    assert logprobs(every, five, d=4, e=4).top == -1


def _terms(roofline, view) -> dict[str, float]:
    return {t.name: t.seconds for t in roofline.price(view).terms}


def test_a_step_of_middle_chunks_runs_the_lm_head_on_one_row_a_chunk():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b()))

    def step(prompt, **scheduled):
        lens = {}
        so = _so(new=[_new(r, prompt) for r in scheduled], **scheduled)
        view = project.batch_view(so, lens, {})
        return _terms(roofline, view), project.sampled(so, lens)

    # The same rows cost the same, whether or not they reach their prompt's end.
    for rows in ({"a": 512}, {"a": 512, "b": 512}):
        chunks, sampled = step(1024, **rows)
        assert chunks == step(512, **rows)[0]
        assert chunks["roofline.lm_head"] > 0
        assert not any(sampled)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("graph", GRAPHS)
def test_the_lm_heads_all_gather_ends_in_a_copy_of_two_sampled_rows_or_more(
    graph, ranks
):
    tree = _qwen3_8b()
    tree.lm_head.tp_size = ranks
    modules = walk.walk(tree, *GRAPHS[graph])
    d = Deployment(machine=MACHINE, modules=modules, fuses=graph != "eager")
    roofline = build_backend({"step_roofline": True}, d)
    decode, prefill = RequestShape(1, 512, True), RequestShape(512, 512, False)
    padded = {"graph_rows": 8, "lm_head_unpadded": True}
    for rows, view, copies in [
        ([decode], padded, 0),
        ([prefill], {}, 0),
        ([decode] * 2, {"produces_output": False}, 0),
        ([decode] * 2, {}, 1),
        ([prefill, decode], {}, 1),
        ([prefill] * 2, {}, 1),
    ]:
        copied = _terms(roofline, BatchView(tuple(rows), **view)).get(
            "roofline.copy", 0
        )
        floor = copies * (ranks > 1) * MACHINE.value("device.kernel_floor_s")
        assert copied == pytest.approx(floor)


def test_the_step_roofline_prices_the_projected_steps_and_refuses_unmatched():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b()))
    lens = {}
    prefill = _terms(
        roofline, project.batch_view(_so(new=[_new("a", 512)], a=512), lens, {})
    )
    kinds = ("embedding", "gemm", "rotary", "attention", "norm", "act", "lm_head")
    assert prefill.keys() == {f"roofline.{k}" for k in (*kinds, "kv_write")}
    assert all(s > 0 for s in prefill.values())
    # A decode's attention reads the context the projection carried over.
    near = _terms(roofline, project.batch_view(_so(cached=[("a", 512)], a=1), lens, {}))
    far = project.batch_view(_so(cached=[("a", 8192)], a=1), lens, {})
    assert near["roofline.attention"] < _terms(roofline, far)["roofline.attention"]
    tree = _qwen3_8b(layers=1)
    tree.model.extra = _cls("vllm.model_executor.layers.mystery.Mystery")()
    with pytest.raises(CostRefused, match="Mystery at model.extra"):
        StepRooflineBackend(MACHINE, walk.walk(tree)).price(far)


def _engine(mode, cc=NS, seqs=100, **settings):
    """A vLLM config of `seqs` requests whose graphs go up to 64 rows."""
    sizes = {
        "cudagraph_mode": NS(name=mode),
        "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 32, 100],
        "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 128, 512],
        "max_cudagraph_capture_size": 512,
        "max_decode_cudagraph_capture_tokens": 64,
    }
    return NS(
        compilation_config=cc(**sizes | settings),
        scheduler_config=NS(max_num_seqs=seqs),
        model_config=NS(max_model_len=4096),
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1),
    )


def _step(rows, new=0, computed=0):
    """The projected inputs of a step of `rows` decodes and, where `new` is not
    zero, a prompt's last `new` tokens over its `computed` ones."""
    lens = {f"r{i}": 512 for i in range(rows)}
    step = dict.fromkeys(lens, 1) | ({"p": new} if new else {})
    prompt = [_new("p", computed + new, computed)] if new else []
    return _so(new=prompt, cached=[(r, 512) for r in lens], **step), lens


@pytest.mark.parametrize(
    "mode, step, graph_rows, graph_tokens",
    [
        ("FULL_AND_PIECEWISE", _step(5), 8, None),
        # Past the decode graphs, a decode takes a graph any step may run in.
        ("FULL_AND_PIECEWISE", _step(65), 128, None),
        ("FULL_DECODE_ONLY", _step(33), 64, None),
        ("FULL_DECODE_ONLY", _step(65), None, None),
        ("PIECEWISE", _step(33), 128, None),
        ("NONE", _step(5), None, None),
        ("FULL_AND_PIECEWISE", _step(5, new=200), None, 512),
        ("FULL_AND_PIECEWISE", _step(0, new=513), None, None),
        ("FULL_DECODE_ONLY", _step(5, new=200), None, None),
        # A prompt's one token runs as a decode over a cached context alone.
        ("FULL_DECODE_ONLY", _step(4, new=1, computed=16), None, 8),
        ("FULL_DECODE_ONLY", _step(4, new=1), None, None),
    ],
)
def test_a_step_states_the_graph_it_replays(mode, step, graph_rows, graph_tokens):
    view = project.batch_view(*step, {}, project.graph_sizes(_engine(mode)))
    assert (view.graph_rows, view.graph_tokens) == (graph_rows, graph_tokens)


def test_the_widest_decode_graph_is_of_max_num_seqs():
    graphs = project.graph_sizes(_engine("FULL_DECODE_ONLY", seqs=6))
    assert project.batch_view(*_step(5), {}, graphs).graph_rows == 6


def test_the_step_roofline_prices_a_step_at_its_graph():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b()))
    graphs = project.graph_sizes(_engine("FULL_AND_PIECEWISE"))
    per_token = ("embedding", "gemm", "norm", "act")

    def terms(step, graphs=((), ())):
        priced = _terms(roofline, project.batch_view(*step, {}, graphs))
        return [priced[f"roofline.{k}"] for k in per_token], priced

    for real, full in [
        (_step(33), _step(64)),
        (_step(0, new=200), _step(0, new=512)),
        # Every row one token, one of them a prompt's last.
        (_step(130, new=1, computed=16), _step(512)),
    ]:
        padded, all_padded = terms(real, graphs)
        eager, all_eager = terms(real)
        assert padded == terms(full)[0]
        assert all(p > e for p, e in zip(padded, eager))
        # Attention and the cache write run over the real rows, and vLLM's LM head on
        # those it samples.
        for kind in ("roofline.attention", "roofline.kv_write", "roofline.lm_head"):
            assert all_padded[kind] == all_eager[kind]


@pytest.mark.parametrize("mode", project.MODES)
def test_the_graphs_are_those_vllm_dispatches(mode, monkeypatch):
    cudagraph_utils = pytest.importorskip("vllm.v1.worker.gpu.cudagraph_utils")
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode
    from vllm.v1.worker.utils import get_uniform_decode_token_count

    monkeypatch.setattr(
        cudagraph_utils, "get_pp_group", lambda: NS(is_first_rank=1, is_last_rank=1)
    )
    # Making the pool and capturing need a device; dispatching needs neither.
    pool = NS(get_global_graph_pool=lambda: None)
    monkeypatch.setattr(cudagraph_utils, "current_platform", pool)
    vllm_mode = CUDAGraphMode[mode]
    config = _engine(mode, CompilationConfig, cudagraph_mode=vllm_mode)
    manager = cudagraph_utils.CudaGraphManager(config, None, vllm_mode, {1: 100})
    manager._graphs_captured = True
    graphs = project.graph_sizes(config)

    decodes = [(_step(n), n, 1) for n in range(1, 101)]
    mixed = [
        (_step(n, new=q, computed=c), n + 1, q)
        for n in (0, 1, 4, 63, 64, 99)
        for q in (1, 2, 100, 513)
        for c in (0, 16)
    ]
    for (so, lens), reqs, longest in decodes + mixed:
        view = project.batch_view(so, lens, {}, graphs)
        tokens = sum(so.num_scheduled_tokens.values())
        # `GPUModelRunner.gather_batch_req_state`: one new token over a context.
        eligible = longest == 1 and all(c for _, _, c in project.scheduled(so))
        uniform = get_uniform_decode_token_count(reqs, tokens, longest, eligible)
        picked = manager.dispatch(reqs, tokens, uniform, 0)
        assert (view.graph_rows or view.graph_tokens or tokens) == picked.num_tokens


def test_the_adapter_is_complete_and_imports_no_vllm():
    code = (
        "import sys, compass.engines\n"
        "a = compass.engines.adapter('vllm')\n"
        "print(a.name, sorted(a.clock_modules) != [], a.features)\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'vllm'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split("\n")[:2] == ["vllm True {}", "[]"]
    a = compass.engines.adapter("vllm")
    assert (a.walk, a.project) == (walk.walk, project.batch_view)
