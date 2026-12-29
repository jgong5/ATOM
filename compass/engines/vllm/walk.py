# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's walker: the `Module`s of one rank the step roofline prices, read off
vLLM's model built on the meta device by `compass.engines.walk` over vLLM's
layer types, so it imports no vLLM module."""

from dataclasses import replace

from compass import engines
from compass.cost.work import Module

LAYERS = "vllm.model_executor.layers."
TYPES = engines.LayerTypes(
    embedding=LAYERS + "vocab_parallel_embedding.VocabParallelEmbedding",
    lm_head=LAYERS + "vocab_parallel_embedding.ParallelLMHead",
    linear=LAYERS + "linear.LinearBase",
    row=LAYERS + "linear.RowParallelLinear",
    norms=tuple(LAYERS + "layernorm." + n for n in ("RMSNorm", "GemmaRMSNorm")),
    # LongRoPE's class is no subclass of the plain one. It too reads one table row a
    # token, of the short or the long table, whose scale the build multiplied in.
    # Its kernels are index_select, 2 repeat, and for each of Q and K 2 mul, neg, add
    # and 2 cat; the long table's positions take full_like and add first.
    # Inductor fuses them all, with the copies into the attention's inputs, into one.
    # Read off the code it generates for MiniCPM3-4B in vLLM's default and stock modes.
    rotary={
        LAYERS + "rotary_embedding.base.RotaryEmbedding": lambda rope: 1,
        LAYERS + "rotary_embedding.phi3_long_rope_scaled_rope"
        ".Phi3LongRoPEScaledRotaryEmbedding": lambda rope: 15 + 2 * rope.use_long_rope,
    },
    attention=LAYERS + "attention.attention.Attention",
    acts=(LAYERS + "activation.SiluAndMul",),
    # The logits processor samples from the LM head's output (the LM head is
    # priced), a pipeline's missing layer is another stage's.
    silent=(
        LAYERS + "logits_processor.LogitsProcessor",
        "vllm.model_executor.models.utils.PPMissingLayer",
    ),
    row_ranks=lambda linear: linear.tp_size,
    # Read off the code Inductor generates for a layer in the v0.35.0 image.
    fuses=True,
)
MINICPM3 = "vllm.model_executor.models.minicpm3.MiniCPM3Attention"
INTERNLM2 = "vllm.model_executor.models.internlm2.InternLM2Attention"
MISTRAL = "vllm.model_executor.models.mistral.MistralAttention"
GLIMMER = "vllm.model_executor.models.muse_glimmer.MuseGlimmerAttention"


def walk(tree, whole=False) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order, each
    attention followed by the launches beside it that no module makes. `whole`: Inductor
    compiles the model as one graph, which vLLM's default mode cuts at each attention.
    """
    found = []
    for m in engines.walk(tree, TYPES, _attention):
        if (m.kind, m.fmt) == ("attention", "fp8"):
            m = replace(m, act="fp8", backends=_fp8_products(tree, m))
        found += [m, *_beside(tree, m, whole)] if m.kind == "attention" else [m]
    return found


def _fp8_products(tree, m) -> tuple[str, str]:
    # For a batch with a prefill, then others. FLASH_ATTN's paged decode leaves sinks
    # and heads under 64 to unified, in bf16.
    layer = tree.get_submodule(m.name)
    name = layer.get_attn_backend().get_name()
    if name in ("ROCM_AITER_UNIFIED_ATTN", "TRITON_ATTN"):
        return "fp8", "fp8"
    paged = name == "FLASH_ATTN" and not layer.has_sink and layer.head_size >= 64
    return "bf16", "fp8" if paged else "bf16"


def _beside(tree, m, whole):
    # `Attention.forward` writes K and V, unless the layer reads another one's cache.
    if tree.get_submodule(m.name).kv_sharing_target_layer_name is None:
        yield replace(m, name=f"{m.name}.kv_write", kind="kv_write")
    owner = m.name.rpartition(".")[0]
    qk, kv = (heads * m.dims[2] for heads in m.dims[:2])
    copied = []
    if engines._is(layer := tree.get_submodule(owner), MINICPM3):
        v, rope = (m.dims[0] * d for d in (layer.v_head_dim, layer.qk_rope_head_dim))
        # One graph writes the pad of V for the cache and again for the attention.
        yield Module(f"{owner}.pad", "launch", (v, qk * (1 + whole)), layer=m.layer)
        yield Module(f"{owner}.slice", "launch", (v, v), layer=m.layer)
        # Run eagerly, the pad is a fill and a copy, which writes V once more. Q's rope
        # part is copied out and back, and K's two parts into K, its rope part from one
        # head. Inductor fuses these 4 copies into the rotary embedding's kernel.
        copies = (qk + rope, v + qk + 2 * rope)
        yield Module(
            f"{owner}.copies", "launch", copies, layer=m.layer, kernels=5, eager=True
        )
    if engines._is(layer, INTERNLM2):
        # Its QKV interleaves the heads, so its reshapes copy Q, K and V, each of every
        # rank. Inductor keeps V's alone, which an op it cannot fuse into reads. One graph
        # copies this rank's V, for the cache and again for the attention.
        v = kv if whole else kv * layer.tp_size
        yield Module(f"{owner}.v_copy", "launch", (v, v * (1 + whole)), layer=m.layer)
        copied = [("q", qk * layer.tp_size), ("k", kv * layer.tp_size)]
    if engines._is(layer, GLIMMER):
        # The scaling of Q, which Inductor fuses into its norm's or its rope's kernel.
        yield Module(f"{owner}.scale", "launch", (qk, qk), layer=m.layer, eager=True)
        # Its norm takes one head a row, which copies Q and K; one head of K is a view.
        copied = [("q", qk)] + [("k", kv)] * (m.dims[1] > 1)
    for name, n in copied:
        # In the default mode Inductor fuses these into the norm's or the rope's kernel.
        yield Module(
            f"{owner}.{name}_copy", "launch", (n, n), layer=m.layer, eager=True
        )
    if engines._is(layer, MISTRAL) and getattr(layer, "llama_4_scaling_beta", 0):
        # Six launches make a factor a token, then Q is scaled and cast back. In the
        # default mode Inductor fuses them into the rope's kernel.
        yield Module(
            f"{owner}.scale", "launch", (qk, qk), layer=m.layer, kernels=8, eager=True
        )


def _attention(layer):
    if layer.sliding_window is not None:
        return None
    heads = (layer.num_heads, layer.num_kv_heads, layer.head_size)
    # vLLM holds every quantized cache as uint8: only its name tells the format.
    fp8 = layer.kv_cache_dtype in ("fp8", "fp8_e4m3")
    return heads, "torch.float8_e4m3fn" if fp8 else layer.kv_cache_torch_dtype
