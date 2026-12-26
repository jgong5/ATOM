# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's walker: the `Module`s of one rank the step roofline prices, read
off SGLang's model built on the meta device by `compass.engines.walk` over
SGLang's layer types, so it imports no SGLang module."""

import dataclasses

from compass import engines
from compass.cost.work import ACT, Module

LAYERS = "sglang.srt.layers."
TYPES = engines.LayerTypes(
    embedding=LAYERS + "vocab_parallel_embedding.VocabParallelEmbedding",
    lm_head=LAYERS + "vocab_parallel_embedding.ParallelLMHead",
    linear=LAYERS + "linear.LinearBase",
    row=LAYERS + "linear.RowParallelLinear",
    norms=tuple(LAYERS + "layernorm." + n for n in ("RMSNorm", "GemmaRMSNorm")),
    # LongRoPE's class is no subclass of the plain one. It too reads one table row a
    # token, of the long or the short table, whose scale the build multiplied in.
    rotary=(
        LAYERS + "rotary_embedding.base.RotaryEmbedding",
        LAYERS + "rotary_embedding.rope_variant.Phi3LongRoPEScaledRotaryEmbedding",
    ),
    attention=LAYERS + "radix_attention.RadixAttention",
    acts=(LAYERS + "activation.SiluAndMul",),
    # The logits processor samples from the LM head's output (the LM head is
    # priced), the pooler serves embedding requests, and a pipeline's missing
    # layer is another stage's.
    silent=(
        LAYERS + "logits_processor.LogitsProcessor",
        LAYERS + "pooler.Pooler",
        LAYERS + "utils.common.PPMissingLayer",
    ),
    # A linear's group is None where it is not sharded.
    row_ranks=lambda linear: getattr(linear.tp_group, "world_size", 1),
)


def walk(
    tree, kv_dtype=None, mla=False, backends=("triton", "triton"), gfx95=False
) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order; its
    attention is priced at `kv_dtype`, the KV cache's torch dtype, which SGLang
    keeps on the runner, not the layer (None: the attention is unclassified).
    Under SGLang's MLA backend (`mla`) a layer's `head_dim` is its KV latent, the
    `v_head_dim`, and its rope; without it, no kind prices two widths. `backends`
    is `Module.backends`. A model that builds two attentions a layer runs one of
    them a step, `attn_mqa` over the latent or `attn_mha` over up-projected keys:
    they are one module."""
    mha = {m.attn_mqa: m.attn_mha for m in tree.modules() if hasattr(m, "attn_mha")}

    def attention(layer):
        if layer.sliding_window_size != -1:
            return None
        heads = layer.tp_q_head_num, layer.tp_k_head_num
        size, latent = layer.head_dim, layer.v_head_dim
        if mla:
            rope, up = size - latent, mha.get(layer)
            widths = (up.head_dim - rope, up.v_head_dim) if up else ()
            return (*heads, latent, rope, *widths), kv_dtype, "latent_attention"
        return ((*heads, size), kv_dtype) if latent == size else None

    found = []
    for m in engines.walk(tree, TYPES, attention):
        if m.kind == "latent_attention":
            # On a gfx95 aiter prefills in fp8 where its reduction takes the value width.
            fp8 = gfx95 and backends[0] == "aiter" and m.dims[-1] == 128
            m = dataclasses.replace(m, backends=backends, act="fp8" if fp8 else ACT)
        if not m.name.endswith("attn_mha"):
            found.append(m)
    return found
