# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's walker: the `Module`s of one rank the step roofline prices, read off
vLLM's model built on the meta device by `compass.engines.walk` over vLLM's
layer types, so it imports no vLLM module."""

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
)


def walk(tree) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order."""
    return engines.walk(tree, TYPES, _attention)


def _attention(layer):
    if layer.sliding_window is not None:
        return None
    heads = (layer.num_heads, layer.num_kv_heads, layer.head_size)
    return heads, layer.kv_cache_torch_dtype
