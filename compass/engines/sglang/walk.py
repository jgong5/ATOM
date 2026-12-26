# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's walker: the `Module`s of one rank the step roofline prices, read
off SGLang's model built on the meta device by `compass.engines.walk` over
SGLang's layer types, so it imports no SGLang module."""

from compass import engines
from compass.cost.work import Module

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


def walk(tree, kv_dtype=None, mla=False) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order; its
    attention is priced at `kv_dtype`, the KV cache's torch dtype, which SGLang
    keeps on the runner, not the layer (None: the attention is unclassified).
    Under SGLang's MLA backend (`mla`) a layer's `head_dim` is its KV latent, the
    `v_head_dim`, and its rope; without it, no kind prices two widths."""

    def attention(layer):
        if layer.sliding_window_size != -1:
            return None
        heads = layer.tp_q_head_num, layer.tp_k_head_num
        size, latent = layer.head_dim, layer.v_head_dim
        if mla:
            return (*heads, latent, size - latent), kv_dtype, "latent_attention"
        return ((*heads, size), kv_dtype) if latent == size else None

    return engines.walk(tree, TYPES, attention)
