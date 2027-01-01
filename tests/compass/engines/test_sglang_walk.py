# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's walker and projection, without SGLang: Qwen3-8B's layer types as
fixture classes named as SGLang's are, on the meta device; scheduled batches
as plain namespaces, priced by the step roofline; and the adapter, which
imports no SGLang module.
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
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, Logprobs, RequestShape
from compass.cost.spec.machine import MachineSpec
from compass.cost.spec.rules import SpecRefusal
from compass.cost.work import UNCLASSIFIED, Collective, Module, Work, _work, price
from compass.engines.sglang import project, walk
from compass.pricing.roofline.step_roofline import StepRooflineBackend

L = "sglang.srt.layers."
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
Rotary = _cls(L + "rotary_embedding.base.RotaryEmbedding")
Rotary._force_native = False
LongRoPE = _cls(L + "rotary_embedding.rope_variant.Phi3LongRoPEScaledRotaryEmbedding")
Attention = _cls(L + "radix_attention.RadixAttention")
SiluAndMul = _cls(L + "activation.SiluAndMul")
Logits = _cls(L + "logits_processor.LogitsProcessor")
Pooler = _cls(L + "pooler.Pooler")
Qwen3Attention = _cls("sglang.srt.models.qwen3.Qwen3Attention")
Qwen2MLP = _cls("sglang.srt.models.qwen2.Qwen2MLP")
Qwen3DecoderLayer = _cls("sglang.srt.models.qwen3.Qwen3DecoderLayer")
Qwen3Model = _cls("sglang.srt.models.qwen3.Qwen3Model")
Qwen3ForCausalLM = _cls("sglang.srt.models.qwen3.Qwen3ForCausalLM")


def _with(cls: type, *shape: int, **attrs) -> nn.Module:
    m = cls()
    if shape:
        m.weight = nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta"))
    m.__dict__.update(attrs)
    return m


def _group(n: int):
    return NS(world_size=n)


def _method(blocks=None, name="fp8.Fp8LinearMethod"):
    method = _cls("sglang.srt.layers.quantization." + name, object)()
    method.weight_block_size = blocks
    return method


@pytest.fixture(autouse=True)
def _tuned(monkeypatch):
    """SGLang's table of tuned shapes: Llama-3-8B's `down_proj` at TP2, and the shape of
    the DeepSeek linears here, whose norms quantize for a tuned one too."""
    tuned = {(4096, 7168), (512, 512)}
    fp8 = NS(use_aiter_triton_gemm_w8a8_tuned_gfx950=lambda n, k: (n, k) in tuned)
    monkeypatch.setitem(sys.modules, L + "quantization.fp8_utils", fp8)


def _layer() -> nn.Module:
    """Qwen3's decoder layer, its children in the order SGLang builds them."""
    attn = _with(Qwen3Attention, num_heads=HEADS, num_kv_heads=KV_HEADS)
    attn.q_norm = _with(RMSNorm, HEAD_DIM)
    attn.k_norm = _with(RMSNorm, HEAD_DIM)
    q = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    attn.qkv_proj = _with(QKV, q, HIDDEN, tp_group=None)
    attn.o_proj = _with(
        Row, HIDDEN, HEADS * HEAD_DIM, tp_group=None, reduce_results=True
    )
    attn.rotary_emb = _with(Rotary, rotary_dim=HEAD_DIM, head_size=HEAD_DIM)
    attn.attn = _with(
        Attention,
        tp_q_head_num=HEADS,
        tp_k_head_num=KV_HEADS,
        head_dim=HEAD_DIM,
        v_head_dim=HEAD_DIM,
        sliding_window_size=-1,
    )
    mlp = Qwen2MLP()
    mlp.gate_up_proj = _with(Merged, 2 * INTER, HIDDEN, tp_group=None)
    mlp.down_proj = _with(Row, HIDDEN, INTER, tp_group=None, reduce_results=True)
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
    top.pooler = Pooler()
    return top


def _expected_layer(i: int) -> list[Module]:
    p = f"model.layers.{i}."
    dims, write = (HEADS, KV_HEADS, HEAD_DIM), (2 * KV_HEADS * HEAD_DIM * 4, 0)
    attn = Module(p + "self_attn.attn", "attention", dims, "bf16", layer=i, write=write)
    wide = ((HEADS + KV_HEADS + 1) * HEAD_DIM,)  # its kernel norms Q and K too
    rope = Module(p + "self_attn.rotary_emb", "rotary", wide, layer=i, write=write)
    return [
        Module(p + "self_attn.qkv_proj", "gemm", (6144, HIDDEN), "bf16", layer=i),
        Module(p + "self_attn.o_proj", "gemm", (HIDDEN, 4096), "bf16", layer=i),
        dataclasses.replace(rope, launches=(0, 0, 0)),
        dataclasses.replace(attn, name=attn.name + ".kv_write", kind="kv_write"),
        attn,
        Module(p + "mlp.gate_up_proj", "gemm", (2 * INTER, HIDDEN), "bf16", layer=i),
        Module(p + "mlp.down_proj", "gemm", (HIDDEN, INTER), "bf16", layer=i),
        Module(p + "mlp.act_fn", "act", (INTER,), layer=i),
        Module(p + "input_layernorm", "norm", (HIDDEN,), layer=i),
        Module(p + "post_attention_layernorm", "norm", (HIDDEN,), layer=i),
    ]


def test_qwen3_8b_walks_to_the_modules_the_roofline_prices():
    assert walk.walk(_qwen3_8b(), torch.bfloat16) == [
        Module("model.embed_tokens", "embedding", (HIDDEN,)),
        *_expected_layer(0),
        *_expected_layer(1),
        Module("model.norm", "norm", (HIDDEN,)),
        Module("lm_head", "lm_head", (VOCAB, HIDDEN), "bf16"),
    ]


@pytest.mark.parametrize("held", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("named, ranks", [(True, 1), (True, 2), (False, 1)])
def test_a_tied_models_embedding_is_its_head_too(named, ranks, held):
    # MiniCPM sets no `lm_head`; `--rl-on-policy-target` holds the embedding in fp32.
    tied, untied = _qwen3_8b(), _qwen3_8b()
    for tree in tied, untied:
        tree.model.embed_tokens.tp_size = tree.lm_head.tp_size = ranks
    tied.model.embed_tokens.to(held)
    del tied.lm_head
    if named:
        tied.lm_head = tied.model.embed_tokens
    assert walk.walk(tied, torch.bfloat16) == walk.walk(untied, torch.bfloat16)
    # Under the option it casts an fp32 one for the product, compiled or not.
    for tree in tied, untied:
        tree.model.layers[0].self_attn.rotary_emb._force_native = True
    want = [1 + (named and held == torch.float32)]
    walked = walk.walk(tied, torch.bfloat16)
    for modules in walked, walk.compiled(walked, 8):
        assert _kernels(modules, "lm_head") == want
    assert _kernels(walk.walk(untied, torch.bfloat16), "lm_head") == [1]
    # An fp32 product takes that weight, and the last norm's fp32 output, as they are.
    tied.logits_processor.use_fp32_lm_head = True
    walked = walk.walk(tied, torch.bfloat16)
    for modules in walked, walk.compiled(walked, 8):
        assert _kernels(modules, "lm_head") == [1]


@pytest.mark.parametrize("ranks", [1, 2])
def test_an_fp32_head_writes_and_gathers_fp32_logits_of_a_bf16_product(ranks):
    tree = _qwen3_8b()
    tree.lm_head.tp_size = ranks
    bare = walk.walk(tree, torch.bfloat16)
    tree.logits_processor.use_fp32_lm_head = True
    walked = walk.walk(tree, torch.bfloat16)
    view = project.batch_view(_decode(*[512] * 32))
    if ranks == 2:  # the copy its all-gather ends in, a launch of no bytes
        assert (
            walked.pop()
            == bare.pop()
            == Module("lm_head.gather_copy", "copy", head=True)
        )
    assert walked[:-1] == bare[:-1]
    was, logits = _work(bare[-1], view, 32, 32), 32 * VOCAB * 4
    sent = (Collective(2, logits),) * (ranks == 2)  # half of what two ranks hold
    want = dataclasses.replace(was, bytes=was.bytes + logits / 2, comm=sent)
    for modules in walked, walk.compiled(walked, 32):
        assert _work(modules[-1], view, 32, 32) == want
    tree.lm_head.to(torch.float8_e4m3fn)  # its quantization runs the product
    walked = walk.walk(tree, torch.bfloat16)
    assert [m.out for m in walked if m.kind == "lm_head"] == ["bf16"]


def test_a_head_under_another_name_is_the_only_one_and_an_embedding_model_has_none():
    tree = _qwen3_8b()
    tree.output = tree.lm_head  # InternLM 2's
    del tree.lm_head
    walked = walk.walk(tree, torch.bfloat16)
    assert [m.name for m in walked if m.kind == "lm_head"] == ["output"]
    del tree.output, tree.logits_processor  # `LlamaEmbeddingModel`, which has a pooler
    walked = walk.walk(tree, torch.bfloat16)
    assert [m.name for m in walked if m.kind == "lm_head"] == []


# With part of the head not rotated, each rotation of Q and K ends in a join.
@pytest.mark.parametrize("head, kernels", [(HEAD_DIM, 10), (2 * HEAD_DIM, 12)])
def test_an_eager_longrope_is_priced_a_floor_a_kernel(head, kernels):
    tree, plain = _qwen3_8b(), _qwen3_8b()
    for layer in (*tree.model.layers, *plain.model.layers):
        # Of another model than Qwen3, whose plain one's kernel runs its norms too.
        layer.self_attn.__class__ = _cls("sglang.srt.models.llama.LlamaAttention")
    for layer in tree.model.layers:
        rope = _with(LongRoPE, rotary_dim=HEAD_DIM, head_size=head)
        layer.self_attn.rotary_emb = rope
    plain = walk.walk(plain, torch.bfloat16)
    eager = walk.walk(tree, torch.bfloat16)
    row = project.batch_view(_extend([_req("a")], [511], [1]))
    before = _terms(StepRooflineBackend(MACHINE, plain), row)
    after = _terms(StepRooflineBackend(MACHINE, eager), row)
    floor = 2 * MACHINE.value("device.kernel_floor_s")
    assert before.pop("roofline.rotary") == pytest.approx(floor)
    assert after.pop("roofline.rotary") == pytest.approx(kernels * floor)
    assert after == before


@pytest.mark.parametrize(
    ("cache", "stored", "casts"), [("bfloat16", 2, 0), ("float8_e4m3fn", 1, 2)]
)
def test_a_plain_attention_writes_k_and_v_once_a_layer(cache, stored, casts):
    """A Qwen3 decode's write is in its rotary embedding's kernel, a prefill's and any
    other model's a launch of its own, which Triton casts K and V to fp8 ahead of. A
    plain rotary embedding's kernel norms Q and K too, but not a prefill's where SGLang
    is told so, or has none so wide: its three launches are priced in one term."""
    llama, scaled, wide, widest_fused = (_qwen3_8b() for _ in range(4))
    rope = _cls(L + "rotary_embedding.rope_variant.Llama3RotaryEmbedding", Rotary)
    for tree, name, new in (
        (llama, "__class__", _cls("sglang.srt.models.llama.LlamaAttention")),
        (scaled, "rotary_emb", _with(rope, rotary_dim=HEAD_DIM)),
        (wide, "rotary_emb", _with(Rotary, rotary_dim=512)),
        (widest_fused, "rotary_emb", _with(Rotary, rotary_dim=256)),
    ):
        for layer in tree.model.layers:
            setattr(layer.self_attn, name, new)
    decode = project.batch_view(_decode(*[512] * 4))
    fresh = project.batch_view(_extend([_req("a")], [0], [4]))
    prefill = project.batch_view(_extend([_req("a")], [508], [4]))
    turn, write = 4 * HEAD_DIM * 2 * 2, 4 * 2 * KV_HEADS * HEAD_DIM * (2 + stored)
    normed = turn * (HEADS + KV_HEADS + 1)
    off, unified = {"qk_norm_rope": False}, {"backends": ("unified", "triton")}

    def kernels(moved, past=0):  # one a layer
        return 2 * price(Work({}, moved, launches=past), MACHINE)

    own = kernels(write, casts)
    norms = kernels(turn * HEADS) + kernels(turn * KV_HEADS)
    for tree, flags, view, want in (
        (_qwen3_8b(), {}, decode, (0, kernels(normed + write), 0)),
        (_qwen3_8b(), off, decode, (0, kernels(normed + write), 0)),
        (_qwen3_8b(), {}, prefill, (0, kernels(normed), own)),
        (_qwen3_8b(), off, fresh, (0, kernels(normed, 2), own)),
        (_qwen3_8b(), off, prefill, (0, kernels(normed, 2), own)),
        (_qwen3_8b(), unified, prefill, (0, kernels(normed, 2), own)),
        (wide, {}, prefill, (0, kernels(normed + 3 * turn, 2), own)),
        (widest_fused, {}, prefill, (0, kernels(normed + turn), own)),
        (scaled, {}, decode, (norms, kernels(turn), own)),
        (llama, {}, decode, (norms, kernels(turn), own)),
    ):
        modules = walk.walk(tree, getattr(torch, cache), **flags)
        about = [m for m in modules if "self_attn." in m.name and "_proj" not in m.name]
        terms = _terms(StepRooflineBackend(MACHINE, about), view)
        kinds = "norm", "rotary", "kv_write"
        found = [terms.get(f"roofline.{k}", 0) for k in kinds]
        assert found == pytest.approx(want)


MRope = _cls(L + "rotary_embedding.mrope.MRotaryEmbedding", Rotary)


@pytest.mark.parametrize("option", [None, True, False])
@pytest.mark.parametrize("three, past", [(True, 2), (False, 15)])
def test_an_mropes_decode_fuses_its_norms_and_write_and_its_prefill_neither(
    option, three, past
):
    # At a head width no plain rotary embedding's kernel takes; a subclass too.
    size, tree = 96, _qwen3_8b(2)
    of = _cls(L + "rotary_embedding.mrope.YaRNScalingMRotaryEmbedding", MRope)
    for layer, section in zip(tree.model.layers, ([16, 16, 16], None)):
        attn = layer.self_attn
        attn.q_norm, attn.k_norm = _with(RMSNorm, size), _with(RMSNorm, size)
        rope = {"rotary_dim": size, "head_size": size, "mrope_section": section}
        attn.rotary_emb = _with(of, **rope)
        attn.attn.head_dim = attn.attn.v_head_dim = size
    # As SGLang asks its model whether to pass three positions a token.
    tree.__dict__.update({"is_mrope_enabled": True} if three else {})
    walked = walk.walk(tree, torch.bfloat16, qk_norm_rope=option)
    kinds = ("norm", "rotary", "kv_write"), ("rotary",)
    found = [
        (m.layer, m.kind, m.dims, m.write, m.launches)
        for m in walked
        if "self_attn" in m.name and m.kind in kinds[m.layer]
    ]
    write = 2 * KV_HEADS * size * 4, 0
    assert found == [
        (0, "rotary", ((HEADS + KV_HEADS + 1) * size,), write, (0, past, past)),
        (0, "kv_write", (HEADS, KV_HEADS, size), write, ()),
        # Without sections it is another embedding, which nothing fuses.
        (1, "rotary", (size,), (0, 0), ()),
    ]
    sectioned = [m for m in walked if m.layer == 0]
    assert _launched(sectioned, "copy") == [4 * HEADS * size, 4 * KV_HEADS * size]
    assert _launched(sectioned, "copy", rows=8) == []


@pytest.mark.parametrize(
    "three, head, kernels", [(True, 128, 1), (False, 128, 14), (False, 256, 16)]
)
def test_an_mrope_of_one_position_rotates_an_operator_a_kernel(three, head, kernels):
    layer = _layer()
    layer.self_attn.__class__ = _cls("sglang.srt.models.qwen3_moe.Qwen3MoeAttention")
    rope = {"rotary_dim": 128, "head_size": head, "mrope_section": [24, 20, 20]}
    layer.self_attn.rotary_emb = _with(MRope, **rope)
    layer.is_mrope_enabled = three
    walked = walk.walk(layer, torch.bfloat16)

    def ran(modules):
        return [m.kernels for m in modules if m.kind == "rotary"]

    assert ran(walked) == [kernels]
    for rows in (1, 8):
        assert ran(walk.compiled(walked, rows)) == [2]
    layer.self_attn.attn.tp_k_head_num = HEADS  # as wide as Q, so both in one
    walked = walk.walk(layer, torch.bfloat16)
    assert ran(walk.compiled(walked, 8)) == [1]


def _around(attention, **attrs) -> nn.Module:
    """A layer of `attention`, whose rotary embedding Q and K's norms never share."""
    layer = _layer()
    llama3 = _cls(L + "rotary_embedding.rope_variant.Llama3RotaryEmbedding", Rotary)
    layer.self_attn.__class__ = _cls("sglang.srt.models." + attention)
    rope = _with(llama3, rotary_dim=HEAD_DIM, head_size=HEAD_DIM)
    layer.self_attn.rotary_emb = rope
    layer.self_attn.__dict__.update(attrs)
    return layer


def _kernels(modules, kind) -> list[int]:
    return [m.kernels for m in modules if m.kind == kind]


def _launched(modules, *kinds, rows=None) -> list[float]:
    """The bytes each launch of `kinds` moves a token, on a prefill or `rows` decodes."""
    batch = _decode(*[512] * rows) if rows else _extend([_req("a")], [0], [512])
    n, view = rows or 512, project.batch_view(batch)
    works = [_work(m, view, n, 0) for m in modules if m.kind in kinds]
    return [w.bytes / n for w in works if w]


Q, K = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM


@pytest.mark.parametrize(
    "attention",
    [
        "afmoe.AfmoeAttention",
        "exaone4.Exaone4Attention",
        "sdar.SDARAttention",
        "moss_vl.MossVLSelfAttention",
        "muse_glimmer.MuseGlimmerAttention",
        "qwen3.Qwen3Attention",
    ],
)
def test_a_norm_a_head_copies_a_joined_projections_rows_first(attention):
    layer = _around(attention)
    walked = walk.walk(layer, torch.bfloat16)
    assert _launched(walked, "copy", "launch") == [4 * Q, 4 * K]
    assert _launched(walked, "copy", "launch", rows=8) == [4 * Q, 4 * K]
    # One token's slice is contiguous: a view.
    assert _launched(walked, "copy", "launch", rows=1) == []
    # Inductor fuses a helper's copies into its norms, not those of a `forward`.
    own = [4 * Q, 4 * K] if "MossVL" in attention else []
    assert _launched(walk.compiled(walked, 8), "copy", "launch", rows=8) == own
    layer.self_attn.attn.tp_k_head_num = 1  # and one head's is as wide as the slice
    assert _launched(walk.walk(layer, torch.bfloat16), "copy") == [4 * Q]
    del layer.self_attn.qkv_proj  # nor is a projection of Q's own a slice
    assert _launched(walk.walk(layer, torch.bfloat16), "copy") == []


def test_a_layer_that_rotates_nothing_still_copies_what_it_norms():
    layer = _around("muse_glimmer.MuseGlimmerAttention")
    layer.self_attn.rotary_emb = None
    walked = walk.walk(layer, torch.bfloat16)
    assert _launched(walked, "copy", "rotary") == [4 * Q, 4 * K]
    # Nor does one that its config gives no such norms.
    layer.self_attn.qk_norm = None
    assert _launched(walk.walk(layer, torch.bfloat16), "copy") == []
    # A MiniCPM without a rotary embedding, which it then does not set, casts nothing.
    layer = _around("minicpm.MiniCPMAttention")
    del layer.self_attn.rotary_emb
    walked = walk.walk(layer, torch.bfloat16)
    assert _launched(walked, "launch") == []
    assert [m.fmt for m in walked if m.kind == "attention"] == ["bf16"]


@pytest.mark.parametrize("local", [False, True])
def test_an_afmoe_rotates_in_its_local_attention_alone(local):
    layer = _around("afmoe.AfmoeAttention", is_local_attention=local)
    walked = walk.walk(layer, torch.bfloat16)
    assert _kernels(walked, "rotary") == [1] * local
    assert _kernels(walk.compiled(walked, 8), "rotary") == [2] * local
    assert _launched(walked, "copy", rows=2) == [4 * Q, 4 * K]
    assert _launched(walked, "copy", rows=1) == []


def test_a_qwen3s_kernel_that_norms_and_rotates_copies_no_rows():
    for option, prefill in (None, []), (False, [4 * Q, 4 * K]):
        walked = walk.walk(_layer(), torch.bfloat16, qk_norm_rope=option)
        assert _launched(walked, "copy") == prefill
        assert _launched(walked, "copy", rows=8) == []
    # Under `--rl-on-policy-target` a native norm follows, which Inductor fuses it into.
    layer = _layer()
    layer.self_attn.rotary_emb._force_native = True
    walked = walk.walk(layer, torch.bfloat16, backends=("unified", "triton"))
    assert _launched(walked, "copy", rows=8) == [4 * Q, 4 * K]
    assert _launched(walk.compiled(walked, 8), "copy", rows=8) == []


def test_a_minicpm_casts_q_and_k_to_rotate_them_unless_sglang_compiles_the_rotation():
    walked = walk.walk(_around("minicpm.MiniCPMAttention"), torch.bfloat16)
    casts = [6 * Q, 6 * K, 6 * Q, 6 * K]
    assert _launched(walked, "launch") == casts
    assert _launched(walked, "launch", rows=1) == casts
    own = _launched(
        walk.walk(_around("llama.LlamaAttention"), torch.bfloat16), "rotary"
    )
    assert _launched(walked, "rotary") == [2 * n for n in own]
    compiled = walk.compiled(walked, 8)
    assert _launched(compiled, "launch", rows=8) == []
    assert _launched(compiled, "rotary", rows=8) == own
    layer = _around("minicpm.MiniCPMAttention")
    layer.self_attn.attn.tp_k_head_num = HEADS
    wide = walk.compiled(walk.walk(layer, torch.bfloat16), 8)
    assert (_kernels(compiled, "rotary"), _kernels(wide, "rotary")) == ([2], [1])
    layer.self_attn.rotary_emb._force_native = True  # as `--rl-on-policy-target` does
    native = walk.walk(layer, torch.bfloat16)
    assert _launched(native, "launch") == []
    assert (_launched(native, "rotary"), _kernels(native, "rotary")) == (own, [2])
    # A LongRoPE has no hand-written kernel. Its operators could do the casts with its
    # table held in fp32: its products then promote Q and K, and its add can write bf16.
    rope = _with(LongRoPE, rotary_dim=HEAD_DIM, head_size=HEAD_DIM)
    layer.self_attn.rotary_emb = rope
    native = walk.walk(layer, torch.bfloat16)
    assert _launched(native, "launch") == []
    assert (_launched(native, "rotary"), _kernels(native, "rotary")) == (own, [10])


@pytest.mark.parametrize("beta", [0.1, 0.0, None])
def test_a_ministral3_scales_q_by_its_positions(beta):
    layer = _around("ministral3.Ministral3Attention", llama_4_scaling_beta=beta)
    walked = walk.walk(layer, torch.bfloat16)
    # Seven operators over a value a token, then Q's product; none that change nothing.
    want = [0] * 7 + [4 * Q] if beta else []
    assert _launched(walked, "launch") == _launched(walked, "launch", rows=1) == want
    # The first five are a helper's, one kernel with its cast.
    assert _launched(walk.compiled(walked, 8), "launch", rows=8) == want[5:]


def test_a_minicpm3_copies_into_and_out_of_its_latent_attention():
    layer = _around("minicpm3.MiniCPM3AttentionMLA", num_local_heads=40, v_head_dim=64)
    heads = {"tp_q_head_num": 40, "tp_k_head_num": 1, "head_dim": 288}
    layer.self_attn.attn.__dict__.update(heads, v_head_dim=256)
    walked = walk.walk(layer, torch.bfloat16, mla=True)
    latent, rope, out = 4 * 256, 4 * 40 * 32, 4 * 40 * 64
    kinds = "copy", "launch"
    # The two joins write the attention's inputs, whose bytes are its own.
    assert _launched(walked, *kinds) == [latent, rope, 0, 0, out]
    assert _launched(walked, *kinds, rows=8) == [latent, rope, 0, 0, out]
    assert _launched(walked, *kinds, rows=1) == [rope, 0, 0]
    # Its `forward` writes them, so a compiled decode launches them too.
    for native in False, True:
        layer.self_attn.rotary_emb._force_native = native
        walked = walk.walk(layer, torch.bfloat16, mla=True)
        ran = _launched(walk.compiled(walked, 8), *kinds, rows=8)
        assert ran == [latent, rope, 0, 0, out]
        assert _launched(walk.compiled(walked, 1), *kinds, rows=1) == [rope, 0, 0]


@pytest.mark.parametrize("ranks", [1, 2])
def test_an_olmo2_norms_q_and_k_an_operator_a_kernel(ranks):
    layer = _around("olmo2.Olmo2Attention", tp_size=ranks, head_dim=HEAD_DIM)
    layer.self_attn.q_norm = _with(RMSNorm, ranks * Q)
    layer.self_attn.k_norm = _with(RMSNorm, ranks * K)
    walked = walk.walk(layer, torch.bfloat16)
    # A copy inside each norm, of no bytes. Past one rank a gather reads another ahead
    # of it, which Inductor does not fuse.
    copies = [4 * Q, 4 * K] if ranks > 1 else []
    assert _launched(walked, "copy") == [0, 0, *copies]
    assert _launched(walked, "copy", rows=1) == []
    compiled = walk.compiled(walked, 8)
    assert _launched(compiled, "copy", rows=8) == copies
    for modules, own in (walked, 1), (compiled, 2):
        assert [m.kernels for m in modules if m.kind == "rotary"] == [own]
    # The layer's own two norms stay one kernel each.
    for modules, own in (walked, 8), (compiled, 1):
        kernels = [m.kernels for m in modules if m.kind == "norm"]
        assert kernels == [own, own, 1, 1]


@pytest.mark.parametrize("rope, rotation", [(Rotary, 2), (MRope, 14)])
def test_a_qwen3_under_rl_on_policy_target_costs_a_floor_an_operator(rope, rotation):
    tree = _qwen3_8b()
    native = {"rotary_dim": HEAD_DIM, "head_size": HEAD_DIM}
    native["mrope_section"] = [24, 20, 20]
    for layer in tree.model.layers:
        layer.self_attn.rotary_emb = _with(rope, **native, _force_native=True)
    for m in tree.modules():  # as the option has SGLang build it
        if isinstance(m, (RMSNorm, Embedding)) and m is not tree.lm_head:
            m.float()
    walked = walk.walk(tree, torch.bfloat16, backends=("unified", "triton"))
    decode = project.batch_view(_decode(512))

    def launches(modules):  # one row costs little past its floors
        terms = _terms(StepRooflineBackend(MACHINE, modules), decode)
        kinds = "norm", "rotary", "act", "kv_write"
        floor = MACHINE.value("device.kernel_floor_s")
        return [round(terms[f"roofline.{k}"] / floor) for k in kinds]

    # Two layers' Q and K norms, the first's input norm, three more and the last.
    norms = 2 * (8 + 8) + 7 + 3 * 10 + 10
    assert launches(walked) == [norms, 2 * rotation, 2 * 2, 2]
    fused = {(m.kind, m.kernels) for m in walk.compiled(walked, 8) if m.kernels > 1}
    assert fused == {("rotary", 2)}
    # Q's norm reads bf16 and writes fp32; a layer's norm and the embedding are in fp32.
    layer = [6 * Q, 6 * K, 8 * HIDDEN, 8 * HIDDEN]
    want = [8 * HIDDEN, *layer, *layer, 8 * HIDDEN]
    assert _launched(walked, "embedding", "norm") == want


@pytest.mark.parametrize("head, joins", [(HEAD_DIM, 0), (2 * HEAD_DIM, 2)])
@pytest.mark.parametrize("attention", ["llama.LlamaAttention", "qwen3.Qwen3Attention"])
def test_a_native_rotary_embedding_is_spared_what_sglang_could_skip(
    attention, head, joins
):
    layer = _around(attention)
    layer.self_attn.rotary_emb.__dict__.update(head_size=head, _force_native=True)
    for heads, compiled in ((KV_HEADS, 2), (HEADS, 1)):  # K as wide as Q too
        layer.self_attn.attn.tp_k_head_num = heads
        walked = walk.walk(layer, torch.bfloat16)
        assert _kernels(walked, "rotary") == [2 + joins]
        for rows in (1, 2, 3, 8, 32):
            assert _kernels(walk.compiled(walked, rows), "rotary") == [compiled]


def test_a_native_rotary_embedding_a_vision_tower_holds_is_counted():
    tower = nn.Module()
    rope = _with(Rotary, rotary_dim=64, head_size=128, _force_native=True)
    tower.rotary_pos_emb = rope
    assert _kernels(walk.walk(tower, torch.bfloat16), "rotary") == [4]


SCALE = torch.ones((), device="meta")


@pytest.mark.parametrize(
    ("backends", "scale", "launches", "compiled"),
    [
        # A prefill copies K and V to scale them.
        (("unified", "triton"), SCALE, (4, 6, 6), 1),
        (("triton", "aiter"), None, (0, 2, 2), 0),
        (("aiter", "aiter"), SCALE, (0, 0, 0), 0),
    ],
)
def test_an_fp8_write_is_charged_the_kernels_ahead_of_it(
    backends, scale, launches, compiled
):
    layer = _layer()
    layer.self_attn.attn.k_scale = layer.self_attn.attn.v_scale = scale
    modules = walk.walk(layer, torch.float8_e4m3fn, backends=backends)
    assert [m.launches for m in modules if m.kind == "kv_write"] == [launches]
    mla = Module("mla", "latent_attention", launches=(3, 3, 3))
    decode = walk.compiled([*modules, mla], 1)
    assert [m.launches[0] for m in decode if m.launches] == [0, compiled, 3]


def test_a_row_linear_that_reduces_joins_its_tp_group():
    layer = _layer()
    layer.self_attn.o_proj.tp_group = _group(2)
    layer.mlp.down_proj.tp_group = _group(2)
    layer.mlp.down_proj.reduce_results = False
    by_name = {m.name: m for m in walk.walk(layer, torch.bfloat16)}
    assert by_name["self_attn.o_proj"].ranks == 2
    assert by_name["mlp.down_proj"].ranks == 1


def _normed(q: int, k: int) -> list[Module]:
    """The walk of `_layer` with norms `q` and `k` wide, its `head_dim` stated."""
    layer = _layer()
    attn = layer.self_attn
    attn.head_dim = HEAD_DIM
    attn.q_norm, attn.k_norm = _with(RMSNorm, q), _with(RMSNorm, k)
    return walk.walk(layer, torch.bfloat16)


def test_a_norm_as_wide_as_the_ranks_projection_is_priced_at_its_own_width():
    per_head = walk.walk(_layer(), torch.bfloat16)
    assert _normed(HEAD_DIM, HEAD_DIM) == per_head
    # OLMo2's: one weight over every head.
    assert _normed(HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM) == per_head


@pytest.mark.parametrize(
    "q, k, heads, kv_heads",
    [
        ("query_layernorm", "key_layernorm", "num_heads", "num_kv_heads"),
        ("q_layernorm", "k_layernorm", "num_local_q_heads", "num_local_kv_heads"),
        ("q_layernorm", "k_layernorm", "num_local_heads", "num_local_kv_heads"),
    ],
)
def test_a_per_head_norm_under_another_name_spans_the_ranks_projection(
    q, k, heads, kv_heads
):
    # The whole model's counts, unless the rank's go by the same names.
    counts = {"num_heads": 64, "num_kv_heads": 16, heads: 32, kv_heads: 8}
    attn = _with(Qwen3Attention, head_dim=128, **counts)
    # MiniMax-M3's index norm runs over heads of its own.
    for name in (q, k, "index_q_norm"):
        setattr(attn, name, _with(RMSNorm, 128))
    widths = {m.name: m.dims for m in walk.walk(attn)}
    assert widths == {q: (4096,), k: (1024,), "index_q_norm": (128,)}


# An attention's head counts at TP2: `num_heads` and `num_kv_heads` are the rank's own.
RANK = {"total_num_heads": 64, "num_heads": 32, "num_kv_heads": 8}


@pytest.mark.parametrize(
    "attention, heads, widths",
    [
        ("muse_glimmer.MuseGlimmerAttention", RANK, [4096, 1024]),
        ("llama4.Llama4Attention", RANK, [5120]),  # Q and K joined
        ("other.OtherAttention", RANK, []),
        ("muse_glimmer.MuseGlimmerAttention", {}, []),
        ("muse_glimmer.MuseGlimmerAttention", {"num_kv_heads": 8}, []),
        ("llama4.Llama4Attention", {"num_heads": 32}, []),
    ],
)
def test_a_norm_shared_by_query_and_key_is_priced_a_module_a_launch(
    attention, heads, widths
):
    attn = _with(_cls("sglang.srt.models." + attention), **heads)
    attn.qk_norm = _with(RMSNorm, 128)
    tree = nn.ModuleDict({"layers": nn.ModuleList([attn])})
    name = "layers.0.qk_norm"
    refused = [Module(f"RMSNorm at {name}", UNCLASSIFIED)]
    norms = [Module(name, "norm", (w,), layer=0) for w in widths]
    assert walk.walk(tree) == (norms or refused)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    "model, gate",
    [
        ("muse_glimmer.MuseGlimmer", "output_gate_proj"),
        ("minicpm.MiniCPM", "o_gate"),
        ("afmoe.Afmoe", "gate_proj"),
    ],
)
def test_an_output_gate_is_priced_the_launches_the_source_runs(model, gate, ranks):
    layer, wide = _layer(), HEADS * HEAD_DIM // ranks
    attn = layer.self_attn
    attn.__class__ = _cls(f"sglang.srt.models.{model}Attention")
    attn.attn.tp_q_head_num = HEADS // ranks
    setattr(attn, gate, None)  # as MiniCPM's is with no gate
    bare = walk.walk(layer, torch.bfloat16)
    setattr(attn, gate, _with(Merged, wide, HIDDEN, tp_group=None))
    walked = walk.walk(layer, torch.bfloat16)
    launched = [m for m in walked if m not in bare and m.kind != "gemm"]
    view = project.batch_view(_extend([_req("a")], [0], [512]))
    # The sigmoid reads and writes a bf16 element, the product reads two and writes one.
    assert [_work(m, view, 512, 0) for m in launched] == [
        Work({}, 512 * wide * 4),
        Work({}, 512 * wide * 6),
    ]
    assert [m for m in walk.compiled(walked, 32) if m in launched] == launched


@pytest.mark.parametrize("staged, ranks", [(False, 1), (True, 1), (True, 2)])
@pytest.mark.parametrize(
    "named, value, scales",
    [
        ("scale_emb", 12, 1),
        ("embedding_multiplier", 1.0, 1),
        ("mup_enabled", True, 1),
        ("mup_enabled", False, 0),
        ("use_mup", True, 1),
        ("use_mup", False, 0),
        ("hidden_size", HIDDEN, 0),
    ],
)
def test_a_model_scales_its_embedding_where_its_config_says_so(
    named, value, scales, staged, ranks
):
    tree = _qwen3_8b()
    tree.model.embed_tokens.tp_size = ranks
    if staged:
        tree.model.layers[-1].stage = _stage()
    bare = walk.walk(tree, torch.bfloat16)
    tree.model.config = NS(**{named: value})
    walked = walk.walk(tree, torch.bfloat16)
    # It reads and writes a bf16 element.
    assert _launched(walked, "launch", rows=32) == [HIDDEN * 4] * scales
    assert [m for m in walked if m.kind != "launch"] == bare
    # The model's `forward` writes it, but up to the first stage that is one graph, where
    # Inductor fuses it into the lookup. A sum over the ranks stands between.
    ran = _launched(walk.compiled(walked, 32), "launch", rows=32)
    assert ran == [HIDDEN * 4] * (scales and not (staged and ranks == 1))


@pytest.mark.parametrize("ranks", [1, 2])
def test_the_logits_all_gather_ends_in_a_copy_of_two_rows_or_more(ranks):
    tree, (a, b) = _qwen3_8b(), map(_req, "ab")
    tree.lm_head.tp_size = ranks
    walked = walk.walk(tree, torch.bfloat16)
    floor = MACHINE.value("device.kernel_floor_s")
    for copies, batch, *graphs in (
        (0, _extend([a], [0], [512])),
        (1, _extend([a, b], [0, 0], [512, 4])),
        (0, _decode(513)),
        (1, _decode(513, 513)),
        (1, _decode(513), [2]),  # a graph's pad row is one more
    ):
        view = project.batch_view(batch, *graphs)
        for modules in walked, walk.compiled(walked, 2):
            spent = _terms(StepRooflineBackend(MACHINE, modules), view)
            want = copies * (ranks - 1) * floor
            assert spent.get("roofline.copy", 0) == pytest.approx(want)


def _past_norm(tree, tokens, sampled, graph=0) -> list[tuple[int, float]]:
    """The launches past the last norm but the head's own, and the bytes each moves, on a
    prefill of `tokens` or, with `graph`, on `tokens` decodes compiled at that size."""
    modules = walk.walk(tree, torch.bfloat16)
    batch, sizes = _extend([_req("a")], [0], [tokens]), []
    if graph:
        modules = walk.compiled(modules, graph)
        batch, sizes = _decode(*[512] * tokens), [[graph]]
    view = project.batch_view(batch, *sizes)
    names = "divide", "logit_scale", "softcap", "lm_head.gather_copy"
    rows = graph or tokens, graph or sampled
    works = [_work(m, view, *rows) for m in modules if m.name in names]
    return [(1 + w.launches, w.bytes) for w in works if w]


def test_a_minicpm_divides_every_row_of_its_last_norm_compiled_or_not():
    tree = _qwen3_8b()
    assert _past_norm(tree, 512, 1) == []
    tree.scale_width = 10.0
    assert _past_norm(tree, 512, 1) == [(1, 512 * 4 * HIDDEN)]
    assert _past_norm(tree, 512, 0) == [(1, 512 * 4 * HIDDEN)]  # a chunk not the last
    assert _past_norm(tree, 5, 5, graph=8) == [(1, 8 * 4 * HIDDEN)]  # the pads' too


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("scale", [None, 0.25, 1.0])
def test_a_logit_scale_is_a_launch_unless_inductor_writes_the_product(
    scale, fp32, ranks
):
    tree = _qwen3_8b()
    tree.lm_head.tp_size = ranks
    tree.lm_head.weight = nn.Parameter(tree.lm_head.weight[: VOCAB // 2])
    attrs = {"logit_scale": scale, "use_fp32_lm_head": fp32}
    tree.logits_processor.__dict__.update(attrs)
    # The rank's shard, read and written, of the sampled rows. The cast has no price.
    row, runs = (1 + fp32) * 4 * VOCAB // 2, scale is not None
    assert _past_norm(tree, 512, 1) == [(1, row)] * runs
    assert _past_norm(tree, 512, 0) == []
    copy = [(1, 0)] * (ranks - 1)  # the gather's, behind it
    assert _past_norm(tree, 5, 5, graph=8) == [(1, 8 * row)] * (runs and fp32) + copy
    assert _past_norm(tree, 1, 1, graph=1) == []


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_a_soft_cap_is_one_kernel_with_the_cast_and_the_gathers_copy(fp32, ranks):
    tree = _qwen3_8b()
    tree.lm_head.tp_size = ranks
    attrs = {"final_logit_softcapping": 30.0, "vocab_size": VOCAB - 8}
    tree.logits_processor.__dict__.update(attrs, use_fp32_lm_head=fp32)
    cap = (1, 8 * (8 if fp32 else 6) * (VOCAB - 8))  # the head's padding is not read
    assert _past_norm(tree, 5, 5, graph=8) == [cap]
    tree.logits_processor.final_logit_softcapping = None
    assert _past_norm(tree, 5, 5, graph=8) == [(1, 0)] * (ranks == 2)


def _sandwich(self, h):  # Muse Glimmer's
    h = h + self.post_norm(self.self_attn(self.input_layernorm(h)))
    return h + self.post_norm(self.mlp(self.input_layernorm(h)))


def _scaled(self, h):  # MiniCPM's
    h = h + self.self_attn(self.input_layernorm(h)) * 0.5
    h += self.mlp(self.input_layernorm(h)) * 0.5
    return h


def _multiplied(self, h, residual):  # Granite's: its norms add the residual
    h, residual = self.input_layernorm(h, residual)
    h = self.self_attn(h) * 0.5
    h, residual = self.input_layernorm(h, residual)
    return self.mlp(h) * 0.5, residual


def _halved(self, h):  # as DeepSeek's scales fp16 alone
    if h.dtype == torch.float16:
        h = h * 0.5 + h
    return self.mlp(self.self_attn(h))


def _whole(self, h):  # Granite 4.0's, whose stages do the rest
    return self.mlp(self.self_attn(h))


class _Facts:
    def scale(self, h):
        return h * 0.5


def _stage(norm=None, kind="FFN", **declared) -> NS:
    facts = {"read": NS(is_plain_norm=False), "update": NS(is_plain_add=False)}
    facts |= {"kind": NS(name=kind), "previous": None, "terminal": False, **declared}
    return NS(norm=norm, declaration=NS(**facts))


def _post(norm=None) -> NS:
    add = _cls(L + "layer_boundary.residual.post_norm.PostNormAdd", object)()
    add.norm, add.is_plain_add = norm, False
    return _stage(update=add)


APART = _cls(L + "layer_boundary.residual.add_norm.UnfusedNormReadout", object)()
APART.is_plain_norm = False
SCALED = {"read": APART, "output_transform": NS(apply=_Facts().scale)}
GRANITE = [_stage(kind="ATTENTION", **SCALED), _stage(**SCALED, terminal=True)]
NORMED = _stage(output_transform=NS(apply=_with(RMSNorm, HIDDEN)))  # GLM-4's


@pytest.mark.parametrize(
    ("forward", "stages", "moved", "compiled"),
    [
        pytest.param(_sandwich, [], (6, 6), (6, 6), id="sums"),
        pytest.param(_scaled, [], (4, 4, 6, 6), (4, 4, 6, 6), id="scaled-sums"),
        pytest.param(_multiplied, [], (4, 4), (4, 4), id="scalings"),
        pytest.param(_halved, [], (), (), id="branch"),
        # EXAONE 4's, each in one kernel with its norm.
        pytest.param(_halved, [_post()] * 2, (6, 6), (), id="stages"),
        # The attention's scaling and sum run in the next stage's graph, ahead of a norm.
        # The last of the MLP's do not.
        pytest.param(_whole, GRANITE, (4, 4, 6, 6), (4, 6), id="granite-4.0"),
        pytest.param(_whole, [NORMED] * 2, (), (), id="norms"),
    ],
)
def test_a_layers_own_sums_and_scalings_are_launches_over_the_whole_hidden_size(
    forward, stages, moved, compiled
):
    tree = _qwen3_8b(layers=2)
    layer = tree.model.layers[1]
    layer.self_attn.attn.tp_q_head_num = HEADS // 2  # a rank of two
    bare = walk.walk(tree, torch.bfloat16)
    layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
    tree.model.__class__ = layer.__class__  # adds and scales too, but is no layer
    for i, stage in enumerate(stages):
        setattr(layer, f"stage{i}", stage)
    walked = walk.walk(tree, torch.bfloat16)
    view = project.batch_view(_extend([_req("a")], [0], [512]))
    for modules, each in (walked, moved), (walk.compiled(walked, 32), compiled):
        own = [m for m in modules if m.kind == "launch"]
        # Bytes an element: a sum reads two bf16 and writes one, a scaling reads one.
        assert [_work(m, view, 512, 0) for m in own] == [
            Work({}, 512 * HIDDEN * n) for n in each
        ]
        assert {m.layer for m in own} <= {1}
    walked = [m for m in walked if m.kind != "launch"]
    assert [dataclasses.replace(m, residual=0, other=None) for m in walked] == bare


def test_a_compiled_minicpm3_launches_what_its_forwards_write():
    tree = _qwen3_8b(layers=3)
    tree.model.config = NS(scale_emb=12)
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": _scaled})
        attrs = {"num_local_heads": 40, "v_head_dim": 64}
        layer.self_attn = _around("minicpm3.MiniCPM3AttentionMLA", **attrs).self_attn
        layer.self_attn.attn.__dict__.update(head_dim=288, v_head_dim=256)
    compiled = walk.compiled(walk.walk(tree, torch.bfloat16, mla=True), 8)
    # The embedding's scale and, a layer, five copies, two scalings and two sums.
    assert len(_launched(compiled, "launch", "copy", rows=8)) == 1 + 3 * 9


@pytest.mark.parametrize(
    "names, want",
    [
        # Granite 4.0's read the residual and write the sum, once there is one. The last
        # addition is a launch of its own.
        ("input post_attention", [0, 2, 2, 2, 0]),
        # EXAONE 4's write the sum in place of what they norm. The final norm is alone.
        ("post_attention post_feedforward", [1, 1, 1, 1, 0]),
    ],
)
def test_a_compiled_norm_moves_what_the_addition_in_its_graph_does(names, want):
    tree, before = _qwen3_8b(layers=2), None
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": _whole})
        del layer.input_layernorm, layer.post_attention_layernorm
        for name in names.split():
            norm = _with(RMSNorm, HIDDEN)
            setattr(layer, f"{name}_layernorm", norm)
            read = _stage(norm, read=APART, previous=before)
            stage = read if "input" in names else _post(norm)
            setattr(layer, f"{name}_stage", stage)
            before = stage.declaration
    walked = walk.walk(tree, torch.bfloat16)
    view = project.batch_view(_decode(*[512] * 32))

    def moved(modules):
        norms = [m for m in modules if m.kind == "norm" and m.dims == (HIDDEN,)]
        return [_work(m, view, 32, 0).bytes / (32 * HIDDEN) for m in norms]

    assert moved(walked) == [4] * (2 * len(names.split()) + 1)
    assert moved(walk.compiled(walked, 32)) == [4 + 2 * n for n in want]


def _ends(self, h, residual):
    h, _ = self.norm(h, residual)
    return h


@pytest.mark.parametrize("at_exit", [False, True])
def test_a_norm_handed_the_residual_reads_it_and_writes_the_sum(at_exit):
    tree = _qwen3_8b(layers=2)
    before = None
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": _whole})
        for name, plain in ("input", True), ("post_attention", not at_exit):
            norm = getattr(layer, f"{name}_layernorm")
            read, update = NS(is_plain_norm=True), NS(is_plain_add=plain)
            stage = _stage(norm, read=read, update=update, previous=before)
            setattr(layer, f"{name}_stage", stage)
            before = stage.declaration
    before.terminal = True
    tree.model.__class__ = type("Model", (nn.Module,), {"forward": _ends})
    want = {
        "model.layers.0.post_attention_layernorm": 2,
        "model.layers.1.input_layernorm": 2,
        "model.layers.1.post_attention_layernorm": 2,
        "model.norm": 2,
    }
    if at_exit:  # the FFN adds its own output, so the next norm has nothing to add
        del want["model.layers.1.input_layernorm"], want["model.norm"]
    walked = walk.walk(tree, torch.bfloat16)
    assert {m.name: m.residual for m in walked if m.residual} == want
    if not at_exit:  # nothing reads the final norm's sum
        want["model.norm"] = 1
    compiled = walk.compiled(walked, 32)
    assert {m.name: m.residual for m in compiled if m.residual} == want


def test_a_models_own_call_of_its_last_norm_writes_the_sum_compiled_or_not():
    tree = _qwen3_8b()  # as Granite's, whose layers declare no stages
    tree.model.__class__ = type("Model", (nn.Module,), {"forward": _ends})
    walked = walk.walk(tree, torch.bfloat16)
    for modules in walked, walk.compiled(walked, 32):
        assert [m.residual for m in modules if m.name == "model.norm"] == [2]


def _glimmer(self, h):
    h = h + self.post_attn_layernorm(self.self_attn(self.input_layernorm(h)))
    return h + self.post_ffn_layernorm(self.mlp(self.post_attention_layernorm(h)))


def _afmoe(self, h):
    r, h = h, self.self_attn(self.input_layernorm(h))
    h = self.post_attention_layernorm(h)
    r = h = r + h
    h = self.mlp(self.pre_mlp_layernorm(h))
    h = self.post_mlp_layernorm(h)
    return r + h


def _glm4(self, h):
    h = self.self_attn(self.attn_boundary.prepare(h))
    h = self.ffn_boundary.prepare(self.attn_boundary.finish(h))
    return self.ffn_boundary.finish(self.mlp(h))


def _norms_first(self, ids):  # Muse Glimmer's model
    h = self.embed_norm(self.embed_tokens(ids))
    for i, layer in enumerate(self.layers):
        h = layer(h)
    return self.norm(h)


@pytest.mark.parametrize(
    "forward, names, sums",
    [
        # Ahead of the attention and behind it, then of the MLP: each a kernel.
        (_glimmer, "input post_attn post_attention post_ffn", [0] * 10),
        (_afmoe, "input post_attention pre_mlp post_mlp", [0] * 10),
        # The attention's output norm runs in the next stage's graph, ahead of its norm.
        (_glm4, "input post_attention post_mlp post_self_attn", [0, 2, 0, 2, 2, 0, 1]),
    ],
)
def test_a_blocks_output_norm_shares_a_kernel_in_a_stage_alone(forward, names, sums):
    tree, before = _qwen3_8b(layers=2), None
    names = [f"{n}_layernorm" for n in names.split()]
    for layer in tree.model.layers:
        layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
        del layer.input_layernorm, layer.post_attention_layernorm
        for name in names:
            setattr(layer, name, _with(RMSNorm, HIDDEN))
        if forward is not _glm4:
            continue
        first, second, last, after = (getattr(layer, n) for n in names)
        for at, norm, output in ("attn", first, after), ("ffn", second, last):
            facts = {"output_transform": NS(apply=output), "previous": before}
            plain = {"read": NS(is_plain_norm=True), "update": NS(is_plain_add=True)}
            kind = "ATTENTION" if at == "attn" else "FFN"
            stage = _stage(norm, kind, **facts, **plain)
            setattr(layer, f"{at}_boundary", stage)
            before = stage.declaration
    if before:
        before.terminal, ran = True, _ends
    else:
        tree.model.embed_norm, ran = _with(RMSNorm, HIDDEN), _norms_first
    tree.model.__class__ = type("Model", (nn.Module,), {"forward": ran})
    walked = walk.walk(tree, torch.bfloat16)
    eager, norms = (
        [m for m in modules if m.kind == "norm" and ".self_attn." not in m.name]
        for modules in (walked, walk.compiled(walked, 32))
    )
    alone = [m for m in eager if not before or "post_self" not in m.name]
    assert [m.name for m in norms] == [m.name for m in alone]
    assert [m.residual for m in norms] == sums


Gemma = _cls(L + "layernorm.GemmaRMSNorm")
LLAMA = "model", "layers", "input_layernorm", "post_attention_layernorm", "norm"
INTERNLM2 = "model", "layers", "attention_norm", "ffn_norm", "norm"
EXAONE = "transformer", "h", "ln_1", "ln_2", "ln_f"  # and the first Qwen's


@pytest.mark.parametrize(
    "names, norm, forward, first, later",
    [
        # The layers' norms add the residual, once there is one.
        pytest.param(LLAMA, RMSNorm, None, 8, 11, id="llama"),
        pytest.param(INTERNLM2, RMSNorm, None, 8, 11, id="internlm2"),
        pytest.param(EXAONE, RMSNorm, None, 8, 11, id="exaone"),
        pytest.param(LLAMA, RMSNorm, _sandwich, 8, 8, id="sums"),
        pytest.param(EXAONE, RMSNorm, _sandwich, 8, 8, id="qwen"),
        pytest.param(LLAMA, Gemma, None, 1, 1, id="gemma"),
    ],
)
def test_any_model_under_rl_on_policy_target_runs_an_operator_a_kernel(
    names, norm, forward, first, later
):
    tree = _qwen3_8b()
    model, at, *own, last = names
    layers = nn.ModuleList(_around("llama.LlamaAttention") for _ in range(11))
    for layer in layers:
        # GLM-4's third norm, whose output its forward adds. None takes the residual.
        layer.post_self_attn_layernorm = _with(norm, HIDDEN)
        layer.self_attn.rotary_emb._force_native = True
        layer.self_attn.q_norm = _with(norm, HEAD_DIM)
        layer.self_attn.k_norm = _with(norm, HEAD_DIM)
        del layer.input_layernorm, layer.post_attention_layernorm
        for name in own:
            setattr(layer, name, _with(norm, HIDDEN))
        if forward:
            layer.__class__ = type("Layer", (nn.Module,), {"forward": forward})
    inner = tree.model
    del tree.model, inner.layers, inner.norm
    setattr(tree, model, inner)
    setattr(inner, at, layers)
    setattr(inner, last, _with(norm, HIDDEN))
    walked = walk.walk(tree, torch.bfloat16)
    # A layer's Q and K norms and the third come first. Layer 10 is no first layer.
    want = [first] * 4 + [later] + ([first] * 3 + [later] * 2) * 10 + [later]
    assert _kernels(walked, "norm") == want
    assert _kernels(walked, "rotary") == [2] * 11
    assert _kernels(walked, "act") == [2] * 11
    compiled = walk.compiled(walked, 8)
    assert _kernels(compiled, "norm") == [1] * 56
    assert _kernels(compiled, "rotary") == [2] * 11
    layers[-1].self_attn.attn.tp_k_head_num = HEADS  # Q and K as one kernel
    compiled = walk.compiled(walk.walk(tree, torch.bfloat16), 8)
    # The layers of `h`, all alike in a real model, have no number to tell them by.
    assert _kernels(compiled, "rotary") == [1 + (at == "layers")] * 10 + [1]


@pytest.mark.parametrize("layer", ["VocabParallelEmbedding", "ParallelLMHead"])
def test_a_lora_adapter_no_linear_holds_is_unclassified(layer):
    Wrapper = _cls("sglang.srt.lora.layers.BaseLayerWithLoRA")
    wrapped = _cls(f"sglang.srt.lora.layers.{layer}WithLoRA", Wrapper)()
    tree = _qwen3_8b(layers=1)
    owner, name = (
        (tree, "lm_head") if "LMHead" in layer else (tree.model, "embed_tokens")
    )
    wrapped.base_layer = getattr(owner, name)
    setattr(owner, name, wrapped)
    walked = walk.walk(tree, torch.bfloat16)
    odd = [m.name for m in walked if m.kind == UNCLASSIFIED]
    at = name if owner is tree else f"model.{name}"
    assert odd == [f"{layer}WithLoRA at {at}"]
    # Nor is the embedding taken for a head the model does hold.
    assert [m.kind for m in walked].count("lm_head") == (owner is not tree)


def test_a_lightning_layer_of_minicpm_is_unclassified():
    layer = _layer()
    for name, refused in ("MiniCPMAttention", 0), ("MiniCPMLightningMixer", 1):
        layer.self_attn.__class__ = _cls(f"sglang.srt.models.minicpm.{name}")
        walked = walk.walk(layer, torch.bfloat16)
        odd = [m.name for m in walked if m.kind == UNCLASSIFIED]
        assert odd == [f"{name} at self_attn"] * refused


def test_a_norm_as_wide_as_the_groups_projection_gathers_it_first():
    # OLMo2's at TP2: the rank holds half the heads.
    layer = _layer()
    attn, q, k = layer.self_attn, 2 * HEADS * HEAD_DIM, 2 * KV_HEADS * HEAD_DIM
    attn.__class__ = _cls("sglang.srt.models.olmo2.Olmo2Attention")
    attn.head_dim, attn.tp_size = HEAD_DIM, 2
    attn.q_norm, attn.k_norm = _with(RMSNorm, q), _with(RMSNorm, k)
    view = project.batch_view(_extend([_req("a")], [0], [512]))
    for m, width in zip(walk.walk(layer, torch.bfloat16)[:2], (q, k), strict=True):
        assert (m.kind, m.dims, m.ranks) == ("norm", (width,), 2)
        # bf16 rows read and written; half of them sent.
        gather = Collective(2, 512 * width * 2 / 2)
        assert _work(m, view, 512, 0) == Work({}, 512 * width * 4, (gather,))
    attn.q_norm = _with(RMSNorm, 2 * q)
    refused = Module("RMSNorm at self_attn.q_norm", UNCLASSIFIED)
    assert walk.walk(layer, torch.bfloat16)[0] == refused


def test_a_norm_wider_than_the_ranks_projection_is_unclassified():
    # One of an attention that states no TP group.
    walked = _normed(2 * HEADS * HEAD_DIM, 2 * KV_HEADS * HEAD_DIM)
    odd = [m for m in walked if m.name.endswith("q_norm") or m.name.endswith("k_norm")]
    assert odd == [Module("RMSNorm at self_attn.q_norm", UNCLASSIFIED)]


def test_an_unmatched_leaf_is_one_unclassified_module_a_type():
    tree = _qwen3_8b(layers=1)
    Mystery = _cls(L + "mystery.Mystery")
    tree.model.extra, tree.model.more = Mystery(), Mystery()
    tree.model.layers[0].self_attn.attn.sliding_window_size = 4096
    odd = [m for m in walk.walk(tree, torch.bfloat16) if m.kind == UNCLASSIFIED]
    assert odd == [
        Module("RadixAttention at model.layers.0.self_attn.attn", UNCLASSIFIED),
        Module("Mystery at model.extra", UNCLASSIFIED),
    ]
    # SGLang keeps the KV cache's dtype on the runner: without it, attention is
    # unclassified.
    plain = [m for m in walk.walk(_qwen3_8b(layers=1)) if m.kind == UNCLASSIFIED]
    assert plain == [
        Module("RadixAttention at model.layers.0.self_attn.attn", UNCLASSIFIED)
    ]


@pytest.mark.parametrize("weight", ["weight_packed", "qweight"])
def test_a_layer_of_packed_weights_is_unclassified(weight):
    tree = _qwen3_8b(layers=1)
    for m in tree.modules():
        if isinstance(m, LinearBase):  # as SGLang's 4-bit compressed-tensors, or AWQ
            setattr(m, weight, m._parameters.pop("weight"))
    odd = [m.name for m in walk.walk(tree, torch.bfloat16) if m.kind == UNCLASSIFIED]
    linears = ["QKVParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear"]
    assert [name.split()[0] for name in odd] == [*linears, "SiluAndMul"]


@pytest.mark.parametrize(
    "norm, count", [("q_norm", "num_heads"), ("k_norm", "num_kv_heads")]
)
def test_a_per_head_norm_with_no_head_count_is_unclassified(norm, count):
    layer = _layer()
    delattr(layer.self_attn, count)
    odd = [m for m in walk.walk(layer, torch.bfloat16) if m.kind == UNCLASSIFIED]
    assert odd == [Module(f"RMSNorm at self_attn.{norm}", UNCLASSIFIED)]


def test_a_container_with_a_weight_beside_its_linear_is_unclassified():
    # LFM2's convolution, whose weight no child holds.
    conv = _with(_cls("sglang.srt.models.lfm2.Lfm2ShortConv"))
    conv.in_proj = _with(Merged, 3 * HIDDEN, HIDDEN, tp_group=None)
    tree = nn.ModuleDict({"conv": conv})
    assert [m.kind for m in walk.walk(tree)] == ["gemm"]
    conv.conv_weight = nn.Parameter(torch.empty(HIDDEN, 3, device="meta"))
    assert walk.walk(tree) == [Module("Lfm2ShortConv at conv", UNCLASSIFIED)]
    # A wrapper's own weight can be one no text forward reads.
    top = nn.ModuleDict({"model": nn.ModuleDict({"q": conv.in_proj})})
    top.separator = conv.conv_weight
    assert [m.kind for m in walk.walk(top)] == ["gemm"]


def test_a_layer_run_several_times_a_forward_is_unclassified():
    # HRM's, which holds an attention for each run beside the linears all of them share.
    layer = _layer()
    attn = layer.self_attn
    attn.__class__ = _cls("sglang.srt.models.hrm_text.HrmTextAttention")
    attn.attn = nn.ModuleDict({"0": attn.attn})
    attn.o_proj = nn.ModuleList([attn.o_proj, _layer().self_attn.o_proj])
    plain = walk.walk(layer, torch.bfloat16)
    assert UNCLASSIFIED not in [m.kind for m in plain]  # a single run
    attn.attn["1"] = _layer().self_attn.attn
    odd = [m for m in walk.walk(layer, torch.bfloat16) if m.kind == UNCLASSIFIED]
    why = "HrmTextAttention at self_attn, which a forward runs 2 times"
    assert odd == [Module(why, UNCLASSIFIED)]


def test_unmatched_leaves_of_equally_named_classes_are_one_module():
    # SGLang's Transformers backend makes a class object for each norm.
    tree = nn.ModuleList(_cls(L + "mystery.Mystery")() for _ in range(2))
    assert walk.walk(tree) == [Module("Mystery at 0", UNCLASSIFIED)]


def _req(name: str) -> NS:
    return NS(rid=name)


def _extend(reqs, prefix, extend, decoding=(), chunked=None) -> NS:
    return NS(
        forward_mode=NS(is_decode=lambda: False),
        reqs=list(reqs),
        prefix_lens=list(prefix),
        extend_lens=list(extend),
        decoding_reqs=list(decoding) or None,
        chunked_req=chunked,
        return_logprob=False,
    )


def _decode(*seq_lens: int) -> NS:
    return NS(
        forward_mode=NS(is_decode=lambda: True),
        seq_lens_cpu=list(seq_lens),
        return_logprob=False,
    )


def test_a_batch_with_one_asking_request_states_every_rows_logprobs():
    a, b = _req("a"), _req("b")
    for batch in (_extend([a, b], [0, 1], [6, 2]), _decode(7, 4)):
        assert project.batch_view(batch).logprobs is None
        # SGLang keeps a 0 for the request that does not ask.
        batch.return_logprob, batch.top_logprobs_nums = True, [0, 5]
        asked = Logprobs(2, project.LOGPROB_PASSES, top=5)
        assert project.batch_view(batch).logprobs == asked


def test_projection_reads_each_requests_prefix_and_extension():
    a, b = _req("a"), _req("b")
    # a: a prompt of 6 extended in full; b: 2 tokens past a cached prefix of 1.
    assert project.batch_view(_extend([a, b], [0, 1], [6, 2])) == BatchView(
        (RequestShape(6, 6, decode=False), RequestShape(2, 3, decode=False)),
        produces_output=True,
    )
    # A decode batch's lengths include the token each request decodes.
    assert project.batch_view(_decode(7, 4)) == BatchView(
        (RequestShape(1, 7, decode=True), RequestShape(1, 4, decode=True)),
        produces_output=True,
    )
    # A mixed batch: a's chunk beside b's decode.
    mixed = project.batch_view(_extend([a, b], [6, 3], [4, 1], decoding=[b], chunked=a))
    assert mixed == BatchView(
        (RequestShape(4, 10, decode=False), RequestShape(1, 4, decode=True)),
        produces_output=True,
    )


def _terms(roofline, view) -> dict[str, float]:
    return {t.name: t.seconds for t in roofline.price(view).terms}


def test_a_step_of_a_middle_chunk_runs_the_lm_head_on_its_last_row():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b(), torch.bfloat16))
    a = _req("a")
    chunk = _terms(roofline, project.batch_view(_extend([a], [0], [512], chunked=a)))
    # The same rows cost the same, whether or not they reach their prompt's end.
    assert chunk == _terms(roofline, project.batch_view(_extend([a], [0], [512])))
    assert chunk["roofline.lm_head"] > 0


def test_the_step_roofline_prices_the_projected_steps_and_refuses_unmatched():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b(), torch.bfloat16))
    prefill = _terms(roofline, project.batch_view(_extend([_req("a")], [0], [512])))
    kinds = ("embedding", "gemm", "rotary", "attention", "norm", "act", "lm_head")
    assert prefill.keys() == {f"roofline.{k}" for k in (*kinds, "kv_write")}
    assert all(s > 0 for s in prefill.values())
    # A decode's attention reads the context its batch states.
    near = _terms(roofline, project.batch_view(_decode(513)))
    far = project.batch_view(_decode(8193))
    assert near["roofline.attention"] < _terms(roofline, far)["roofline.attention"]
    tree = _qwen3_8b(layers=1)
    tree.model.extra = _cls(L + "mystery.Mystery")()
    with pytest.raises(CostRefused, match="Mystery at model.extra"):
        StepRooflineBackend(MACHINE, walk.walk(tree, torch.bfloat16)).price(far)


def test_sglangs_mla_attention_is_the_latent_kernel_on_prefill_and_decode_rows():
    # MiniCPM3-4B's: 40 heads, a KV latent of 256 and a rope of 32.
    heads = {"tp_q_head_num": 40, "tp_k_head_num": 1}
    attn = _with(
        Attention, head_dim=288, v_head_dim=256, sliding_window_size=-1, **heads
    )
    [m] = walk.walk(attn, torch.bfloat16, mla=True)
    launches = (3, 3, 3)
    assert m == Module(
        "", "latent_attention", (40, 1, 256, 32), "bf16", launches=launches
    )
    steps = {
        # Heads multiplied, causal pairs, query tokens and KV entries read, of each batch.
        (40, 2048 * 6144 + 2048 * 2049 // 2, 2048, 8192): _extend(
            [_req("a")], [6144], [2048]
        ),
        (48, 32 * 8192, 32, 32 * 8192): _decode(*[8192] * 32),
    }
    for (ran, pairs, q, kv), batch in steps.items():
        work = _work(m, project.batch_view(batch), q, 0)
        assert work.flops_by_format == {"bf16": 2 * ran * (2 * 256 + 32) * pairs}
        # Q and each entry are read at both widths, the latent output written.
        assert work.bytes == 2 * ((40 * q + kv) * 288 + 40 * q * 256)
    # A decode's heads run in tiles of 16, a TP2 rank's 20 as 32.
    for own, ran in ((20, 32), (16, 16)):
        rank = dataclasses.replace(m, dims=(own, *m.dims[1:]))
        work = _work(rank, project.batch_view(_decode(8192)), 1, 0)
        assert work.flops_by_format == {"bf16": 2 * ran * (2 * 256 + 32) * 8192}
    # On another backend its two widths are no attention a kind prices.
    roofline = StepRooflineBackend(MACHINE, walk.walk(attn, torch.bfloat16))
    with pytest.raises(CostRefused, match="RadixAttention at the root"):
        roofline.price(project.batch_view(_decode(513)))


def test_an_fp8_cache_leaves_the_latent_kernels_query_and_new_keys_in_bf16():
    m = Module("", "latent_attention", (40, 1, 256, 32), "fp8")
    # A decode's products over the rope are in bf16, its others in fp8.
    work = _work(m, project.batch_view(_decode(*[8192] * 32)), 32, 0)
    pairs = 2 * 48 * 32 * 8192
    assert work.flops_by_format == {"fp8": pairs * 512, "bf16": pairs * 32}
    assert work.bytes == 2 * 40 * 32 * (288 + 256) + 32 * 8192 * 288
    # A prefill's, and a decode's in its batch, are in fp8 over the cached prefix
    # alone, and only that is read from the cache.
    a, b = _req("a"), _req("b")
    batch = _extend([a, b], [6144, 99], [2048, 1], decoding=[b])
    work = _work(m, project.batch_view(batch), 2049, 0)
    cached, new = 2048 * 6144 + 99, 2048 * 2049 // 2 + 1
    assert work.flops_by_format == {"fp8": 80 * 544 * cached, "bf16": 80 * 544 * new}
    assert work.bytes == 2 * 2049 * (40 * (288 + 256) + 288) + (6144 + 99) * 288


def test_deterministic_inference_reads_a_prefills_new_keys_from_the_cache():
    batch = project.batch_view(_extend([_req("a")], [6144], [2048]))
    pairs = 2048 * 6144 + 2048 * 2049 // 2
    for fmt, entry in (("fp8", 1), ("bf16", 2)):
        m = Module("", "latent_attention", (40, 1, 256, 32), fmt)
        unified = dataclasses.replace(m, backends=("unified", "triton"))
        work = _work(unified, batch, 2048, 0)
        assert work.flops_by_format[fmt] == 80 * 544 * pairs
        assert work.bytes == 2 * 2048 * 40 * (288 + 256) + entry * 8192 * 288
        # A bf16 cache holds what the model wrote, and a decode batch differs only in
        # never running Triton's Lean kernel, whose one launch does two's work.
        assert (work == _work(m, batch, 2048, 0)) == (fmt == "bf16")
        decode = project.batch_view(_decode(*[8192] * 32))
        two = dataclasses.replace(_work(m, decode, 32, 0), launches=1)
        assert _work(unified, decode, 32, 0) == two


@pytest.mark.parametrize("cache", [torch.float8_e4m3fn, torch.bfloat16])
def test_on_a_gfx1250_a_latent_batch_multiplies_keys_in_bf16_and_values_in_fp32(cache):
    layer, latent, up = _up_projected(128, 128, ""), (576, 512), (192, 128)
    triton, unified, aiter = ("triton",) * 2, ("unified", "triton"), ("aiter",) * 2
    a, b = _req("a"), _req("b")
    few, many, short = (
        _decode(*[n] * k) for n, k in ((8192, 7), (4096, 8), (4095, 32))
    )
    mixed = _extend([a, b], [0, 99], [8, 1], decoding=[b])
    for backends, batch, graphs, pairs, widths in (
        (triton, few, (), 7 * 8192, latent),
        (triton, short, (), 32 * 4095, latent),
        (unified, many, (32,), 8 * 4096, latent),
        (triton, _extend([a], [0], [8]), (), 36, up),
        (unified, _extend([a], [0], [8]), (), 36, latent),
        (
            triton,
            _extend([a] * 8, [4096] * 8, [8] * 8),
            (),
            8 * (8 * 4096 + 36),
            latent,
        ),
        (triton, mixed, (), 36 + 100, latent),
        # The Lean kernel and aiter's multiply as on another device.
        (triton, many, (), 0, None),
        (triton, short, (32,), 0, None),
        (triton, few, (8,), 0, None),
        (aiter, few, (), 0, None),
    ):
        view, works = project.batch_view(batch, graphs), []
        for gfx1250 in (False, True):
            modules = walk.walk(layer, cache, True, backends, gfx1250=gfx1250)
            [m] = [m for m in modules if m.kind == "latent_attention"]
            works.append(_work(m, view, 0, 0))
        other, work = works
        if widths:
            keys, values = (2 * 128 * width * pairs for width in widths)
            assert work.flops_by_format == {"bf16": keys, "fp32": values}
            work = dataclasses.replace(work, flops_by_format=other.flops_by_format)
        # There a decode's rotary kernel also joins Q and K and writes the cache.
        assert dataclasses.replace(work, launches=other.launches) == other


@pytest.mark.parametrize("backend", ["triton", "unified", "aiter"])
def test_an_fp8_cache_leaves_a_plain_prefills_new_tokens_alone_in_bf16(backend):
    backends = backend, "aiter" if backend == "aiter" else "triton"
    a, b = _req("a"), _req("b")
    extend = _extend([a, b], [6144, 99], [2048, 1], decoding=[b])
    pairs, new = 2048 * 6144 + 99, 2048 * 2049 // 2 + 1
    if backend == "triton":  # it reads the new tokens' K and V as the model wrote them
        prefill = 2049, 8292 + 2049, {"fp8": pairs, "bf16": new}
    else:
        prefill = 2049, 8292, {"fp8": pairs + new}
    decode = 32, 32 * 8192, {"fp8": 32 * 8192}
    modules = walk.walk(_qwen3_8b(1), torch.float8_e4m3fn, False, backends)
    [m] = [m for m in modules if m.kind == "attention"]
    for batch, (q, kv, flops) in ((_decode(*[8192] * 32), decode), (extend, prefill)):
        flops = {fmt: 4 * HEADS * HEAD_DIM * n for fmt, n in flops.items()}
        moved = 2 * HEAD_DIM * (2 * HEADS * q + KV_HEADS * kv)
        assert _work(m, project.batch_view(batch), q, 0) == Work(flops, moved)


@pytest.mark.parametrize("cache", [torch.float8_e4m3fn, torch.bfloat16])
def test_on_a_gfx1250_a_plain_batch_multiplies_as_a_latent_one_does(cache):
    triton, unified, aiter = ("triton",) * 2, ("unified", "triton"), ("aiter",) * 2
    gqa, mha, shard, wide = (51, 3, 128), (16, 16, 128), (48, 3, 128), (32, 8, 256)
    mixed = "aiter", "triton"
    fresh = _extend([_req("a")], [0], [8192])
    cached = _extend([_req("a")] * 64, [4096] * 64, [8] * 64)
    for dims, backends, lean, batch, graphs, kernel in (
        (gqa, triton, True, fresh, (), "standard"),
        (gqa, triton, True, cached, (), "standard"),
        (gqa, triton, None, _decode(16385, 16383, *[16384] * 6), (), "lean"),
        (gqa, mixed, None, _decode(16384, 16382, *[16383] * 6), (), "standard"),
        (gqa, triton, None, _decode(*[4096] * 64), (), "lean"),
        (gqa, triton, None, _decode(*[4095] * 64), (), "standard"),
        (gqa, triton, None, _decode(*[99] * 9), (16,), "lean"),
        (gqa, triton, None, _decode(*[16384] * 8), (8,), "standard"),
        (mha, triton, None, _decode(*[16384] * 2), (), "lean"),
        (mha, triton, None, _decode(*[16383] * 2), (), "standard"),
        (shard, triton, None, _decode(*[65536] * 8), (), "lean"),
        (shard, triton, None, _decode(*[65535] * 8), (), "standard"),
        (shard, triton, None, _decode(*[65536] * 8), (16,), "standard"),
        (gqa, triton, True, _decode(99), (), "lean"),
        (gqa, triton, False, _decode(*[99] * 16), (16,), "standard"),
        (wide, triton, True, _decode(99), (), "standard"),
        ((32, 8, 288), triton, True, _decode(99), (), "lean"),
        (gqa, unified, True, _decode(99), (), "standard"),
        (gqa, aiter, None, fresh, (), "aiter"),
    ):
        view, works = project.batch_view(batch, graphs), []
        for on in (False, True):
            modules = walk.walk(_qwen3_8b(1), cache, False, backends, False, on, lean)
            [m] = [m for m in modules if m.kind == "attention"]
            works.append(_work(dataclasses.replace(m, dims=dims), view, 0, 0))
        other, work = works
        formats = {"standard": ("bf16", "fp32"), "lean": (m.fmt,), "aiter": ("bf16",)}
        flops, formats = sum(other.flops_by_format.values()), formats[kernel]
        flops = dict.fromkeys(formats, flops / len(formats))
        assert work == dataclasses.replace(other, flops_by_format=flops)


def test_an_unpadded_latent_decode_runs_lean_in_its_own_graph_or_by_the_flag():
    m = Module("", "latent_attention", (128, 1, 512, 64), "fp8", upcast=True)
    for lean, rows, standard in (
        (None, 7, True),
        (None, 8, False),
        (None, 9, True),
        (True, 7, False),
        (False, 8, True),
    ):
        view = project.batch_view(_decode(*[99] * rows), [7, 8, 16], False)
        work = _work(dataclasses.replace(m, lean=lean), view, 0, 0)
        assert ("fp32" in work.flops_by_format) == standard


@pytest.mark.parametrize(
    ("kind", "dims"),
    [("latent_attention", (128, 1, 512, 64)), ("attention", (32, 8, 128))],
)
def test_a_gfx1250s_prefill_takes_its_fp32_products_time(kind, dims):
    """On `mi455-b0` alone: no probe has read fp32 on the A0 samples."""
    machines = Path(__file__).parents[1] / "machines"
    a0, b0 = (
        MachineSpec.from_mapping(json.loads((machines / name).read_text()))
        for name in ("mi455-a0.json", "mi455-b0.json")
    )
    m = Module("", kind, dims, "fp8", upcast=True)
    view = project.batch_view(_extend([_req("a")], [0], [8192]))
    work = _work(m, view, 0, 0)
    rate = 315e12 * b0.value("device.compute.derate.fp32")
    seconds = work.flops_by_format["fp32"] / rate
    assert seconds < price(work, b0) < 1.2 * seconds
    with pytest.raises(SpecRefusal, match="device.compute.fp32_flops"):
        price(work, a0)


#: The widths DeepSeek-V3's attention multiplies over up-projected and latent keys.
UP, LATENT = 192 + 128, 2 * 512 + 64
BOTH = {"fp8", "bf16"}


@pytest.mark.parametrize(
    ("backends", "gfx95", "fresh", "cached", "decode"),
    [
        # At an fp8 cache, a latent batch multiplies in both formats on Triton.
        (("triton", "triton"), True, (UP, {"bf16"}), (LATENT, BOTH), BOTH),
        (("unified", "triton"), True, (LATENT, {"fp8"}), (LATENT, {"fp8"}), BOTH),
        (("aiter", "aiter"), True, (UP, {"fp8"}), (UP, {"fp8"}), {"bf16"}),
        (("aiter", "aiter"), False, (UP, {"bf16"}), (UP, {"bf16"}), {"bf16"}),
        (("aiter", "triton"), True, (UP, {"fp8"}), (UP, {"fp8"}), BOTH),
        (("triton", "aiter"), True, (UP, {"bf16"}), (LATENT, BOTH), {"bf16"}),
    ],
)
def test_a_layer_of_two_attentions_prices_the_one_its_batch_runs(
    backends, gfx95, fresh, cached, decode
):
    layer = _cls("sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA")()
    layer.dispatch_attn_forward_method = None
    q = {"tp_q_head_num": 128, "sliding_window_size": -1}
    mqa = {"tp_k_head_num": 1, "head_dim": 576, "v_head_dim": 512}
    mha = {"tp_k_head_num": 128, "head_dim": 192, "v_head_dim": 128}
    layer.attn_mqa = _with(Attention, **q, **mqa)
    layer.attn_mha = _with(Attention, **q, **mha)
    [m] = walk.walk(layer, torch.float8_e4m3fn, True, backends, gfx95)
    a, b = _req("a"), _req("b")
    for batch, pairs, (width, formats) in (
        (_extend([a], [0], [2048]), 2048 * 2049 // 2, fresh),
        (_extend([a], [6144], [2048]), 2048 * 6144 + 2048 * 2049 // 2, cached),
        (_extend([a, b], [0, 99], [8, 1], decoding=[b]), 36 + 100, cached),
        (_decode(8192), 8192, (LATENT, decode)),
    ):
        flops = _work(m, project.batch_view(batch), 0, 0).flops_by_format
        assert sum(flops.values()) == 2 * 128 * width * pairs
        assert {f for f, n in flops.items() if n} == formats
    # Either backend's latent kernel runs a decode of a rank's 8 heads as 16, and
    # Triton's alone one of 20 as 32.
    for heads, ran in ((8, 16), (20, 32 if backends[1] == "triton" else 20)):
        few = dataclasses.replace(m, dims=(heads, *m.dims[1:]))
        flops = _work(few, project.batch_view(_decode(8192)), 0, 0).flops_by_format
        assert sum(flops.values()) == 2 * ran * LATENT * 8192
    # aiter's reduction has no value width of 256.
    layer.attn_mha.v_head_dim = 256
    [m] = walk.walk(layer, torch.float8_e4m3fn, True, backends, gfx95)
    assert m.act == "bf16"


def _up_projected(heads: int, value: int, label: str, sarvam=False) -> nn.Module:
    """An attention of DeepSeek-V3's widths but `value`, its cache asked for as `label`."""
    if sarvam:
        layer = _cls("sglang.srt.models.sarvam_moe.SarvamMoEMLAAttention")()
    else:
        layer = _cls("sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA")()
        layer.dispatch_attn_forward_method = None
    layer.kv_cache_dtype = label
    q = {"tp_q_head_num": heads, "sliding_window_size": -1}
    layer.attn_mqa = _with(
        Attention, **q, tp_k_head_num=1, head_dim=576, v_head_dim=512
    )
    layer.attn_mha = _with(
        Attention, **q, tp_k_head_num=heads, head_dim=192, v_head_dim=value
    )
    layer.kv_b_proj = _with(LinearBase, heads * (128 + value), 512)
    return layer


@pytest.mark.parametrize(
    ("heads", "value", "padded"),
    [(12, 128, 16), (20, 128, 32), (12, 64, 64), (129, 128, None)],
)
def test_aiter_prefills_a_cached_prefix_projected_again_at_its_reductions_heads(
    heads, value, padded
):
    layer, width = _up_projected(heads, value, "fp8_e4m3"), heads * (128 + value)
    a, b = _req("a"), _req("b")
    prefill = project.batch_view(_extend([a, b], [6144, 99], [2048, 1], decoding=[b]))
    decode = project.batch_view(_decode(8192))
    dense = 8292 if (heads, value) == (12, 128) else 2049
    for backends, tokens in ((("aiter", "aiter"), 8292), (("triton", "aiter"), dense)):
        up = walk.walk(layer, torch.float8_e4m3fn, True, backends, True)[-1]
        # The whole context of every request in the batch; a decode batch its token.
        work = _work(up, prefill, 2049, 0)
        assert work.flops_by_format == {"bf16": 2 * tokens * width * 512}
        assert _work(up, decode, 1, 0).flops_by_format == {"bf16": 2 * width * 512}
    # The kernel multiplies at the padded heads, which stay inside it.
    kernel = walk.walk(layer, torch.float8_e4m3fn, True, ("aiter",) * 2, True)[0]
    pairs = 2048 * 6144 + 2048 * 2049 // 2 + 100
    work, ran = _work(kernel, prefill, 2049, 0), padded or heads
    fmt = "fp8" if padded else "bf16"
    assert work.flops_by_format == {fmt: 2 * ran * (192 + value) * pairs}
    q, kv = 2049 * 192, 8292 * (192 + value)
    # Read and written in bf16 at the rank's own heads, a key's rope once.
    spared = 8292 * (heads - 1) * 64
    assert work.bytes == 2 * (heads * (q + kv + 2049 * value) - spared)


@pytest.mark.parametrize(
    ("heads", "value", "label", "prefill", "gfx95", "dense"),
    [
        (12, 128, "fp8_e4m3", "triton", True, True),
        (12, 128, "fp8_e4m3", "unified", True, False),
        (12, 128, "fp8_e4m3", "triton", False, False),
        # Also an fp8_e4m3 cache where the checkpoint asks for one: the latent kernel.
        (12, 128, "auto", "triton", True, False),
        (12, 128, "bf16", "triton", True, False),
        (16, 128, "fp8_e4m3", "triton", True, False),
        (12, 64, "fp8_e4m3", "triton", True, False),
    ],
)
def test_triton_prefills_a_cached_prefix_in_dense_fp8_at_one_shape_on_a_gfx95(
    heads, value, label, prefill, gfx95, dense
):
    layer = _up_projected(heads, value, label)
    dtype = torch.bfloat16 if label == "bf16" else torch.float8_e4m3fn
    kernel, up = walk.walk(layer, dtype, True, (prefill, "triton"), gfx95)
    assert (kernel.act, up.whole) == (("fp8", True) if dense else ("bf16", False))
    if not dense:
        return
    fresh = 2048 * 2049 // 2
    # Q, K, V and the output in bf16; a key's rope is read once, not once a head.
    head, spared = 2048 * 192 + 2048 * 128, 2 * 11 * 64
    for cached, pairs, size in (
        (6144, 2048 * 6144 + fresh, 24 * (head + 8192 * UP) - 8192 * spared),
        (0, fresh, 24 * (head + 2048 * UP) - 2048 * spared),
    ):
        view = project.batch_view(_extend([_req("a")], [cached], [2048]))
        work = _work(kernel, view, 2048, 0)
        assert work.flops_by_format == {"fp8": 2 * 12 * UP * pairs}
        assert work.bytes == size
        flops = _work(up, view, 2048, 0).flops_by_format
        assert flops == {"bf16": 2 * (cached + 2048) * 12 * 256 * 512}


def test_triton_prefills_more_than_131072_cached_tokens_in_chunks():
    layer = _up_projected(12, 128, "fp8_e4m3")
    triton, aiter = (
        walk.walk(layer, torch.float8_e4m3fn, True, (b, b), True)[0]
        for b in ("triton", "aiter")
    )
    # Three requests, the decode among them, take 43690 tokens a chunk each. The chunks
    # add launches alone: Q in fp8 and their states stay inside the module.
    for cached, chunks in (
        ((131070, 1, 1), 0),
        ((131070, 2, 1), 3),
        ((131071, 1, 1), 4),
    ):
        reqs = [_req(n) for n in "abc"]
        view = project.batch_view(_extend(reqs, cached, [8, 1, 1], decoding=reqs[2:]))
        held = sum(cached) + 10
        moved = 2 * (12 * (10 * 192 + held * UP + 10 * 128) - held * 11 * 64)
        # aiter runs one launch at any length.
        assert _work(aiter, view, 10, 0).bytes == moved
        work = _work(triton, view, 10, 0)
        assert work.bytes == moved
        assert work.launches == 7 + (4 * chunks or 2)


@pytest.mark.parametrize(
    ("weight", "name", "scale", "up", "own"),
    [
        ("bfloat16", None, None, 1, 0),
        ("float8_e4m3fn", "weight_scale", (3072, 1), 2, 1),
        # The norm's kernel can quantize the new tokens for a scale a block. DeepSeek's
        # checkpoint has the second name, which SGLang's check misses.
        ("float8_e4m3fn", "weight_scale", (24, 4), 2, 0),
        ("float8_e4m3fn", "weight_scale_inv", (24, 4), 2, 0),
    ],
)
def test_a_dense_fp8_prefill_costs_a_launch_floor_for_each_kernel(
    weight, name, scale, up, own
):
    layer = _up_projected(12, 128, "fp8_e4m3")
    layer.kv_b_proj.to(getattr(torch, weight))
    if scale:
        setattr(layer.kv_b_proj, name, torch.empty(scale))
    floor = MACHINE.value("device.kernel_floor_s")
    # 256 requests take 512 tokens a chunk each, so 131000 cached ones take 256 chunks.
    reqs = [_req(str(n)) for n in range(256)]
    lens = [131000] + [100] * 255, [16] + [1] * 255
    view = project.batch_view(_extend(reqs, *lens, decoding=reqs[1:]))
    fresh, small, most = (
        project.batch_view(_extend(reqs[:1], [cached], [128]))
        for cached in (0, 1024, 131072)
    )
    triton, aiter = (
        walk.walk(layer, torch.float8_e4m3fn, True, (b, b), True)
        for b in ("triton", "aiter")
    )
    # Past the first, the attention launches seven kernels a layer, K's join one of them,
    # and over a prefix four a chunk, or two where one launch attends the prefix and the
    # new tokens; the projection launches `own` for the new tokens' input and `up` a
    # chunk. aiter's quantizes the context it reads back whatever the scale.
    for batch, tokens, past, past_aiter in (
        (view, 271, [7 + 4 * 256, own + up * 256], [11, up - 1]),
        (most, 128, [9, own + up], [11, up - 1]),
        (small, 128, [9, own + up], [11, up - 1]),
        (fresh, 128, [7, own], [8, own]),
    ):
        assert [_work(m, batch, tokens, 0).launches for m in triton] == past
        assert [_work(m, batch, tokens, 0).launches for m in aiter] == past_aiter
        # An input quantized apart is read in bf16, a byte a value more than in fp8.
        context = sum(r.context_tokens for r in batch.requests)
        cached = context - tokens
        for (_, m), rows in (
            (triton, own * tokens + cached * (up - 1)),
            (aiter, context * past_aiter[1]),
        ):
            bare = _work(dataclasses.replace(m, quantized=()), batch, tokens, 0)
            assert _work(m, batch, tokens, 0).bytes - bare.bytes == 512 * rows
    roofline = StepRooflineBackend(MACHINE, triton)
    floors = [(1 + 7 + 4 * 256) * floor, (1 + own + up * 256) * floor]
    assert list(_terms(roofline, view).values()) == pytest.approx(floors)
    # The short prefills' floors exceed the time of the bytes their attention moves.
    for batch, kernels in ((small, 10), (fresh, 8)):
        attended = next(iter(_terms(roofline, batch).values()))
        assert attended == pytest.approx(kernels * floor)


@pytest.mark.parametrize("columns", [1, 4])
@pytest.mark.parametrize("gfx95", [True, False])
def test_an_fp8_linear_multiplies_in_fp8_and_quantizes_its_input_once(gfx95, columns):
    deepseek, qwen = _up_projected(12, 128, "fp8_e4m3"), _layer()
    deepseek.q_b_proj, deepseek.o_proj, deepseek.down_proj = (
        _with(LinearBase, 512, 512) for _ in range(3)
    )
    block, one = gfx95 and columns > 1, (1, 1, 1)
    fused, decode = ((0, 0, 0), (0, 1, 1)) if block else (one, one)
    # Triton projects a prefix on a gfx95 in a launch of its own, and quantizes it in one.
    again = 2 + fused[2] if gfx95 else 1
    for layer, prefill, launches in (
        (deepseek, "triton", ((1, fused[1], again), fused, one, one)),
        (deepseek, "aiter", ((1, fused[1], 1), fused, one, one)),
        (deepseek, "unified", (one, fused, one, one)),
        (qwen, "triton", (decode, one, decode, decode)),
    ):
        for linear in (m for m in layer.modules() if isinstance(m, LinearBase)):
            linear.to(torch.float8_e4m3fn).weight_scale_inv = torch.empty(24, columns)
            linear.quant_method = _method([128, 128] if columns > 1 else None)
        flags = torch.float8_e4m3fn, True, (prefill, "triton"), gfx95
        found = walk.walk(layer, *flags)
        # The kernels ahead of DeepSeek's layers quantize whatever `--fp8-gemm-backend`.
        assert layer is qwen or walk.walk(layer, *flags, fp8_gemm="triton") == found
        # So they do in a decode SGLang compiles.
        assert layer is qwen or walk.compiled(found, 8) == found
        linears = [m for m in found if m.kind == "gemm"]
        for m, kernels in zip(linears, launches, strict=True):
            # SGLang multiplies by `kv_b_proj` in latent space in bf16 on an MI308X. Over
            # a prefix only aiter projects through the linear there.
            latent = m.name == "kv_b_proj" and not gfx95
            steps = (
                (_decode(*[8192] * 8), latent),
                (_extend([_req("a")], [0], [8]), latent and prefill == "unified"),
                (_extend([_req("a")], [8], [8]), latent and prefill != "aiter"),
            )
            for (step, bf16), launched in zip(steps, kernels, strict=True):
                view = project.batch_view(step)
                work = _work(m, view, 8, 0)
                assert list(work.flops_by_format) == ["bf16" if bf16 else "fp8"]
                assert work.launches == launched
                if m.name != "kv_b_proj":
                    # Its own launch reads the input in bf16, a byte a value more.
                    bare = _work(dataclasses.replace(m, quantized=()), view, 8, 0)
                    assert work.bytes - bare.bytes == m.dims[1] * 8 * launched


@pytest.mark.parametrize("scale", ["weight_scale_inv", "weight_scale"])
def test_under_rl_on_policy_target_a_deepseek_quantizes_what_no_aiter_norm_does(scale):
    # aiter norms the latents whatever the option, and norms and quantizes in one kernel
    # for blocks under `weight_scale`.
    layer = _layer()
    layer._gfx95_quant_format = ""
    layer.self_attn = attn = _up_projected(12, 128, "fp8_e4m3")
    attn.rotary_emb = _with(Rotary, rotary_dim=64, head_size=64)
    attn.q_a_layernorm, attn.kv_a_layernorm = _with(RMSNorm, 1536), _with(RMSNorm, 512)
    linears = "fused_qkv_a_proj_with_mqa", "q_b_proj", "o_proj"
    for name in linears:
        linear = _with(LinearBase, 512, 512, quant_method=_method([128, 128]))
        setattr(linear.to(torch.float8_e4m3fn), scale, torch.empty(4, 4))
        setattr(attn, name, linear)
    norms = "input_layernorm", "post_attention_layernorm", "q_a_layernorm"
    tree = nn.ModuleDict({"layers": nn.ModuleList([layer])})
    for native in False, True:
        attn.rotary_emb._force_native = native
        flags = torch.float8_e4m3fn, True, ("unified", "triton"), True
        found = {m.name.rpartition(".")[2]: m for m in walk.walk(tree, *flags)}
        own, view = native and scale == "weight_scale_inv", project.batch_view(
            _decode(1)
        )
        launches = [_work(found[n], view, 1, 0).launches for n in linears]
        assert launches == [own, own, 1]
        want = [8 if own else 1, 11 if native else 1, 1]
        assert [found[n].kernels for n in norms] == want


def _latents(names, scale, native, **held):
    """The input norms' kernels in a layer that holds `held` and DeepSeek's attentions at
    `names`, and, in each attention, the launches that quantize for these linears."""
    linears = "fused_qkv_a_proj_with_mqa", "q_b_proj", "o_proj"
    attns, norms = nn.ModuleList(), nn.ModuleList()
    for _ in names:
        attn = _up_projected(12, 128, "fp8_e4m3")
        attn.rotary_emb = _with(
            Rotary, rotary_dim=64, head_size=64, _force_native=native
        )
        for name in linears:
            linear = _with(LinearBase, 512, 512, quant_method=_method([128, 128]))
            setattr(linear.to(torch.float8_e4m3fn), scale, torch.empty(4, 4))
            setattr(attn, name, linear)
        attns.append(attn)
        norms.append(_with(RMSNorm, HIDDEN))
    layer = _with(nn.Module, **held)
    several = len(names) > 1
    setattr(layer, names[0].partition(".")[0], attns if several else attns[0])
    layer.input_layernorm = norms if several else norms[0]
    tree = nn.ModuleDict({"layers": nn.ModuleList([layer])})
    flags = torch.float8_e4m3fn, True, ("unified", "triton"), True
    found = {m.name.removeprefix("layers.0."): m for m in walk.walk(tree, *flags)}
    view = project.batch_view(_decode(1))
    return [m.kernels for n, m in found.items() if "input_layernorm" in n], [
        [_work(found[f"{n}.{linear}"], view, 1, 0).launches for linear in linears]
        for n in names
    ]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "names", [["attention"], ["self_attn"], ["self_attn.0", "self_attn.1"]]
)
def test_a_layer_that_asks_for_no_format_norms_and_quantizes_apart(names, native):
    norms, launches = _latents(names, "weight_scale", native)
    # Its attention still norms and quantizes what `q_b_proj` reads in one kernel.
    assert launches == [[1, 0, 1]] * len(names)
    assert norms == [8 if native else 1] * len(names)


@pytest.mark.parametrize(
    ("asked", "norm", "launches"),
    [("fp8", 1, [0, 1, 1]), ("fp8_pending", 8, [1, 1, 1])],
)
def test_under_rl_on_policy_target_a_layer_that_asks_for_fp8_gets_one_kernel(
    asked, norm, launches
):
    # GLM-4 MoE Lite's asks for it by the weight's type, DeepSeek's by `weight_scale`.
    held = {"_gfx95_quant_format": asked}
    found = _latents(["self_attn"], "weight_scale_inv", True, **held)
    assert found == ([norm], [launches])


@pytest.mark.parametrize(
    ("model", "scale", "widths", "ranks", "rows", "launches"),
    [
        # `o_proj`, by its output and input, of Qwen3-4B at TP1 and Qwen3-8B at TP2 and TP4.
        ("qwen3.Qwen3", (20, 32), (2560, 4096), 1, 32, (0, 0, 0, 0)),
        ("qwen3.Qwen3", (32, 16), (4096, 2048), 2, 32, (0, 0, 0, 0)),
        ("qwen3.Qwen3", (32, 16), (4096, 2048), 2, 33, (0, 1, 0, 0)),
        ("qwen3.Qwen3", (32, 8), (4096, 1024), 4, 32, (0, 0, 0, 0)),
        ("qwen2.Qwen2", (32, 32), (4096, 4096), 1, 8, (1, 1, 1, 0)),
        ("gemma3_causal.Gemma3", (32, 32), (4096, 4096), 1, 8, (1, 1, 1, 1)),
        ("qwen3.Qwen3", (1,), (4096, 4096), 1, 128, (1, 1, 1, 0)),
        ("llama.Llama", (1,), (4096, 4096), 1, 128, (1, 1, 1, 0)),
        ("llama.Llama", (1,), (4096, 4096), 1, 129, (1, 1, 1, 1)),
        ("llama.Llama", (1,), (4096, 2048), 2, 128, (1, 1, 1, 1)),
    ],
)
def test_a_decode_quantizes_a_linears_input_where_no_other_kernel_does(
    model, scale, widths, ranks, rows, launches
):
    layer = _layer()
    layer.__class__ = _cls(f"sglang.srt.models.{model}DecoderLayer")
    layer.self_attn.o_proj = _with(Row, *widths, reduce_results=True)
    for linear in (m for m in layer.modules() if isinstance(m, LinearBase)):
        linear.to(torch.float8_e4m3fn).weight_scale = torch.empty(scale)
        linear.tp_group = _group(ranks)
        linear.quant_method = _method([128, 128] if len(scale) > 1 else None)
    step = project.batch_view(_decode(*[1024] * rows))

    def launched(gfx95, view=step, compiled=False, prefill="triton", gemm="auto"):
        flags = {"backends": (prefill, "triton"), "fp8_gemm": gemm}
        found = walk.walk(layer, torch.bfloat16, gfx95=gfx95, **flags)
        found = walk.compiled(found, rows) if compiled else found
        linears = [m for m in found if m.kind == "gemm"]
        return tuple(_work(m, view, rows, 0).launches for m in linears)

    assert launched(True) == launches
    # A decode SGLang compiles launches none of the kernels that quantize for a linear.
    assert launched(True, compiled=True) == (1, 1, 1, 1)
    # Nor does one under `--fp8-gemm-backend triton`, for weights in blocks.
    assert launched(True, gemm="aiter") == launches
    triton = (1, 1, 1, 1) if len(scale) > 1 else launches
    assert launched(True, gemm="triton") == triton
    # An MI308X's decode quantizes each input in a launch of its own.
    assert launched(False) == (1, 1, 1, 1)
    # So does a prefill, but of `o_proj`'s where its product quantizes as it multiplies.
    # `--enable-deterministic-inference`, "unified" here, leaves a decode that one alone.
    for cached in (0, 1024):
        prefill = project.batch_view(_extend([_req("a")], [cached], [rows]))
        assert launched(True, prefill) == (1, launches[1], 1, 1)
    assert launched(True, prefill="unified") == (1, launches[1], 1, 1)
    # Nor does another kernel for a product with a bias, or at a scale of the checkpoint's.
    layer.self_attn.o_proj.bias = torch.empty(HIDDEN)
    layer.mlp.down_proj.input_scale = torch.empty(1)
    assert launched(True)[1::2] == (1, launches[3] if len(scale) > 1 else 1)
    # Nor for weights of another quantization method, or in other blocks.
    layer.self_attn.o_proj.bias = layer.mlp.down_proj.input_scale = None
    other = "compressed_tensors.compressed_tensors.CompressedTensorsLinearMethod"
    for method in _method([128, 128], other), _method([1, 32]), _method([32, 32]):
        for linear in (m for m in layer.modules() if isinstance(m, LinearBase)):
            linear.quant_method = method
        assert launched(True) == (1, 1, 1, 1)


@pytest.mark.parametrize(("ranks", "width", "launches"), [(1, 14336, 0), (2, 7168, 1)])
def test_a_llama_decode_quantizes_a_tuned_down_projs_input_apart(
    ranks, width, launches
):
    layer = _layer()
    layer.__class__ = _cls("sglang.srt.models.llama.LlamaDecoderLayer")
    down = layer.mlp.down_proj = _with(Row, HIDDEN, width, reduce_results=False)
    down.to(torch.float8_e4m3fn).weight_scale_inv = torch.empty(32, width // 128)
    down.tp_group, down.quant_method = _group(ranks), _method([128, 128])
    found = walk.walk(layer, torch.bfloat16, gfx95=True)
    [m] = [m for m in found if m.name == "mlp.down_proj"]
    steps = [(_decode(*[600] * rows), rows, launches) for rows in (32, 512)]
    # A prefill's product quantizes its own input up to 32 rows, but not these shapes'.
    steps += [(_extend([_req("a")], [n], [32]), 32, 1) for n in (0, 1024)]
    for batch, rows, n in steps:
        assert _work(m, project.batch_view(batch), rows, 0).launches == n


def test_sglang_has_its_table_of_tuned_shapes_on_a_host_with_no_card(monkeypatch):
    monkeypatch.undo()  # `_tuned`
    fp8 = pytest.importorskip(L + "quantization.fp8_utils")
    tuned = fp8.use_aiter_triton_gemm_w8a8_tuned_gfx950
    assert (tuned(4096, 7168), tuned(4096, 14336)) == (True, False)


@pytest.mark.parametrize(
    ("weight", "device", "sarvam", "fp8"),
    [
        ("float8_e4m3fn", None, False, "query"),
        ("float8_e4m3fn", None, True, ""),
        ("float8_e4m3fn", "gfx1250", False, ""),
        ("float8_e4m3fn", "gfx95", False, "both"),
        ("bfloat16", None, False, ""),
    ],
)
def test_an_mi308xs_captured_decode_multiplies_the_latent_queries_in_fp8(
    weight, device, sarvam, fp8
):
    layer = _up_projected(12, 64, "fp8_e4m3", sarvam).to(getattr(torch, weight))
    flags = {device: True} if device else {}
    up = walk.walk(layer, torch.float8_e4m3fn, True, **flags)[-1]
    query, value = (2 * 4 * 12 * width * 512 for width in (128, 64))
    # A graph of 4 rows, a batch past the largest graph, and graphs off.
    for requests, graphs in ((3, [2, 4]), (4, [2]), (4, ())):
        view = project.batch_view(_decode(*[600] * requests), graphs)
        work = _work(up, view, 4, 0)
        want = {"fp8": query + value} if fp8 == "both" else {"bf16": query + value}
        if fp8 == "query" and view.graph_rows:
            want = {"fp8": query, "bf16": value}
        assert work.flops_by_format == want
        assert work.launches == 1


@pytest.mark.parametrize(
    ("heads", "cache", "backends", "device", "sarvam", "launches", "projected"),
    [
        (12, "fp8", ("triton", "triton"), "gfx95", False, (5, 4, 7, 9), (0, 1)),
        (16, "fp8", ("triton", "triton"), "gfx95", False, (5, 4, 4, 4), (0, 1)),
        (12, "bf16", ("triton", "triton"), "gfx95", False, (4, 3, 2, 3), (0, 1)),
        (12, "fp8", ("triton", "triton"), "gfx95", True, (5, 4, 4, 4), (1, 1)),
        (12, "fp8", ("unified", "triton"), "gfx95", False, (5, 5, 4, 4), (1, 1)),
        (12, "fp8", ("triton", "triton"), "gfx1250", False, (1, 0, 4, 4), (0, 1)),
        (12, "fp8", ("triton", "triton"), "gfx1250", True, (5, 4, 4, 4), (1, 1)),
        (12, "fp8", ("aiter", "aiter"), "gfx95", False, (1, 1, 8, 11), (0, 0)),
        (12, "bf16", ("aiter", "aiter"), "gfx95", False, (1, 1, 6, 7), (0, 0)),
        (129, "fp8", ("aiter", "aiter"), "gfx95", False, (1, 1, 4, 7), (0, 0)),
        (12, "fp8", ("aiter", "aiter"), None, False, (5, 5, 4, 7), (0, 0)),
    ],
)
def test_a_latent_attention_launches_the_kernels_of_its_step(
    heads, cache, backends, device, sarvam, launches, projected
):
    layer = _up_projected(heads, 128, cache + "_e4m3" * (cache == "fp8"), sarvam)
    dtype = torch.float8_e4m3fn if cache == "fp8" else torch.bfloat16
    flags = {device: True} if device else {}
    kernel, up = walk.walk(layer, dtype, True, backends, **flags)
    # A decode of one row, one on Triton's Lean kernel, and a prefill of a prefix or none.
    steps = _decode(1024), _decode(*[4096] * 8)
    steps += tuple(_extend([_req("a")], [cached], [128]) for cached in (0, 1024))
    views = [project.batch_view(s) for s in steps]
    assert tuple(_work(kernel, v, 0, 0).launches for v in views) == launches
    # The latent query's product and the output's, of a prefill in latent space too.
    assert tuple(_work(up, v, 0, 0).launches for v in views) == (1, 1, *projected)


@pytest.mark.parametrize(
    ("backends", "device", "past"),
    [
        # Past the first launch: on a decode, a prefill with nothing cached, one of a prefix.
        (("triton", "triton"), None, (0, 1, 0)),
        (("unified", "triton"), None, (0, 0, 0)),
        (("aiter", "aiter"), None, (0, 1, 1)),
        (("triton", "triton"), "gfx95", (0, 1, 1)),  # in dense fp8
        (("unified", "triton"), "gfx95", (0, 0, 0)),
        (("triton", "triton"), "gfx1250", (1, 1, 1)),
    ],
)
@pytest.mark.parametrize("native", [False, True])
def test_a_deepseeks_latent_norms_share_a_kernel_but_ahead_of_up_projected_keys(
    native, backends, device, past
):
    def norms(*names, sarvam=False):
        layer = _up_projected(12, 128, "fp8_e4m3", sarvam)
        layer.rotary_emb = _with(Rotary, rotary_dim=64, head_size=64)
        layer.rotary_emb._force_native = native
        for name in names:
            setattr(layer, name, _with(RMSNorm, 1536 if name[0] == "q" else 512))
        flags = {device: True} if device else {}
        found = walk.walk(layer, torch.float8_e4m3fn, True, backends, **flags)
        return [m for m in found if m.kind == "norm"]

    (both,) = norms("q_a_layernorm", "kv_a_layernorm")
    prefills = [_extend([_req("a")], [cached], [128]) for cached in (0, 1024)]
    views = [project.batch_view(s) for s in (_decode(1024), *prefills)]
    want = [Work({}, 128 * 4 * (1536 + 512), launches=n) for n in past]
    assert [_work(both, v, 128, 0) for v in views] == want
    assert (both.kernels, walk.compiled([both], 1)) == (1, [both])
    # Without a `q_lora_rank` there is the one, and Sarvam calls each itself.
    own = [8 if native else 1]
    assert _kernels(norms("kv_a_layernorm"), "norm") == own
    apart = norms("q_a_layernorm", "kv_a_layernorm", sarvam=True)
    assert _kernels(apart, "norm") == own * 2


@pytest.mark.parametrize(
    ("backends", "device", "sarvam", "launches"),
    [
        # On a decode, a prefill with nothing cached and one of a prefix; a compiled decode.
        (("triton", "triton"), None, False, (10, 10, 10, 2)),
        (("aiter", "aiter"), None, False, (10, 10, 10, 2)),
        (("triton", "triton"), "gfx95", False, (10, 10, 10, 2)),
        # The kernel that writes a decode's keys rotates them.
        (("aiter", "aiter"), "gfx95", False, (1, 10, 10, 1)),
        (("triton", "triton"), "gfx1250", False, (1, 10, 10, 1)),
        (("triton", "triton"), "gfx1250", True, (10, 10, 10, 2)),
    ],
)
@pytest.mark.parametrize("native", [False, True])
def test_a_deepseeks_rotary_embedding_is_a_launch_an_operator_but_in_its_write(
    native, backends, device, sarvam, launches
):
    def rotary(cls):
        layer = _up_projected(12, 128, "fp8_e4m3", sarvam)
        layer.rotary_emb = _with(cls, rotary_dim=64, head_size=64)
        layer.rotary_emb._force_native = native
        flags = {device: True} if device else {}
        walked = walk.walk(layer, torch.float8_e4m3fn, True, backends, **flags)
        both = walked, walk.compiled(walked, 1)
        return [[m for m in w if m.kind == "rotary"] for w in both]

    name = "rotary_embedding.rope_variant.DeepseekScalingRotaryEmbedding"
    prefills = [_extend([_req("a")], [cached], [128]) for cached in (0, 1024)]
    views = [project.batch_view(s) for s in (_decode(1024), *prefills)]
    (eager,), (fused,) = rotary(_cls(L + name, Rotary))
    steps = [(eager, v) for v in views] + [(fused, views[0])]
    counts = [m.kernels * (1 + _work(m, v, 128, 0).launches) for m, v in steps]
    assert counts == list(launches)
    # A checkpoint without a `rope_scaling` keeps the plain class.
    eager, fused = rotary(Rotary)
    assert _kernels(eager, "rotary") == [2 if native else 1]
    # A kernel that writes the keys rotates them in a compiled decode too.
    assert _kernels(fused, "rotary") == [2 if native else launches[-1]]
    # aiter's rotates Q and K in one kernel, which a compiled decode keeps.
    for walked in rotary(_cls("aiter.rotary_embedding.RotaryEmbedding")):
        assert _kernels(walked, "rotary") == [1]


@pytest.mark.parametrize("cached", [0, 6144])
def test_sarvam_prefills_on_the_latent_kernel(cached):
    layer = _up_projected(12, 128, "fp8_e4m3", sarvam=True)
    kernel, up = walk.walk(layer, torch.float8_e4m3fn, True, ("triton",) * 2, True)
    view = project.batch_view(_extend([_req("a")], [cached], [2048]))
    work, pairs = _work(kernel, view, 2048, 0), 2048 * cached + 2048 * 2049 // 2
    fp8 = 2 * 12 * LATENT * 2048 * cached
    flops = {"fp8": fp8, "bf16": 2 * 12 * LATENT * pairs - fp8}
    assert {"fp8": 0} | work.flops_by_format == flops
    # Q, the output and the keys not read from the cache are in bf16.
    assert work.bytes == 2 * 2048 * 12 * (576 + 512) + (2 * 2048 + cached) * 576
    # The projection is over the new tokens alone.
    flops = _work(up, view, 2048, 0).flops_by_format
    assert flops == {"bf16": 2 * 2048 * 12 * 256 * 512}


def test_the_step_roofline_prices_a_decode_at_the_graph_it_pads_to():
    roofline = StepRooflineBackend(MACHINE, walk.walk(_qwen3_8b(), torch.bfloat16))
    graphs = [1, 2, 4, 8, 16]
    eager = _terms(roofline, project.batch_view(_decode(*[513] * 9)))
    padded = _terms(roofline, project.batch_view(_decode(*[513] * 9), graphs))
    at_graph = _terms(roofline, project.batch_view(_decode(*[513] * 16)))
    # The graph holds the layers and the LM head, so each runs its pad rows; a
    # pad row has a context of one token.
    assert padded["roofline.gemm"] == at_graph["roofline.gemm"] > eager["roofline.gemm"]
    assert padded["roofline.lm_head"] == at_graph["roofline.lm_head"]
    assert padded["roofline.lm_head"] > eager["roofline.lm_head"]

    def size(batch):
        return project.batch_view(batch, graphs).graph_rows

    assert [size(_decode(*[513] * n)) for n in (1, 3, 16, 17)] == [1, 4, 16, None]
    a, b = _req("a"), _req("b")
    assert size(_extend([a, b], [6, 3], [4, 1], decoding=[b])) is None


def test_the_adapter_is_complete_and_imports_no_sglang():
    code = (
        "import sys, compass.engines\n"
        "a = compass.engines.adapter('sglang')\n"
        "print(a.name, sorted(a.clock_modules) != [], a.features)\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'sglang'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split("\n")[:2] == ["sglang True {}", "[]"]
    a = compass.engines.adapter("sglang")
    assert (a.walk, a.project) == (walk.walk, project.batch_view)
