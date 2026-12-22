# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's walker: the `Module`s of one rank the step roofline prices, read off
SGLang's model built on the meta device.

It matches SGLang's layer types, by the qualified names of their classes and
their bases, never a model class, so it imports no SGLang module: a dense
decoder's embedding, linears, norms, rotary embedding, attention, gated
activation and LM head. A container descends; a leaf of a class it does not
match is one ``unclassified`` `Module` a type, which the runner refuses the
run by, naming its class.
"""

import dataclasses
import re

from compass.cost.work import UNCLASSIFIED, Module

LAYERS = "sglang.srt.layers."
EMBEDDING = LAYERS + "vocab_parallel_embedding.VocabParallelEmbedding"
LM_HEAD = LAYERS + "vocab_parallel_embedding.ParallelLMHead"
LINEAR = LAYERS + "linear.LinearBase"
ROW = LAYERS + "linear.RowParallelLinear"
NORMS = tuple(LAYERS + "layernorm." + n for n in ("RMSNorm", "GemmaRMSNorm"))
ROTARY = LAYERS + "rotary_embedding.base.RotaryEmbedding"
ATTENTION = LAYERS + "radix_attention.RadixAttention"
ACTS = (LAYERS + "activation.SiluAndMul",)
#: What prices nothing: the logits processor samples from the LM head's output
#: (the LM head is priced), the pooler serves embedding requests, and a
#: pipeline's missing layer is another stage's.
SILENT = (
    LAYERS + "logits_processor.LogitsProcessor",
    LAYERS + "pooler.Pooler",
    LAYERS + "utils.common.PPMissingLayer",
)
#: Weight and KV formats a module is priced at, by the torch dtype's name.
FORMATS = {
    "torch.bfloat16": "bf16",
    "torch.float8_e4m3fn": "fp8",
    "torch.float8_e4m3fnuz": "fp8",
}
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
DESCEND, NOTHING = object(), object()


def walk(tree, kv_dtype=None) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order; its
    attention is priced at `kv_dtype`, the KV cache's torch dtype, which SGLang
    keeps on the runner, not the layer (None: the attention is unclassified)."""
    found: list[Module] = []
    seen: set[type] = set()

    def visit(module, name, parent):
        m = _classify(module, name, parent, kv_dtype)
        if isinstance(m, Module):
            layer = LAYER.search(name)
            found.append(
                dataclasses.replace(m, layer=int(layer.group(1)) if layer else -1)
            )
        elif m is DESCEND:
            for child, sub in module.named_children():
                visit(sub, f"{name}.{child}" if name else child, module)
        elif m is None and type(module) not in seen:
            seen.add(type(module))
            found.append(
                Module(f"{type(module).__name__} at {name or 'the root'}", UNCLASSIFIED)
            )

    visit(tree, "", None)
    return found


def _is(module, *names: str) -> bool:
    """Whether `module`'s class is, or derives from, a class of `names`."""
    return any(
        f"{c.__module__}.{c.__qualname__}" in names for c in type(module).__mro__
    )


def _fmt(dtype) -> str | None:
    return FORMATS.get(str(dtype))


def _classify(module, name, parent, kv_dtype):
    """`module`'s `Module`, `NOTHING`, `DESCEND`, or None if unclassified."""
    weight = getattr(module, "weight", None)
    fmt = _fmt(getattr(weight, "dtype", None))
    if _is(module, LM_HEAD):
        return fmt and Module(name, "lm_head", tuple(weight.shape), fmt, module.tp_size)
    if _is(module, EMBEDDING):
        return Module(name, "embedding", (weight.shape[1],), ranks=module.tp_size)
    if _is(module, LINEAR):
        if not fmt or weight.dim() != 2:
            return None
        # A linear's group is None where it is not sharded.
        group = getattr(module.tp_group, "world_size", 1)
        ranks = group if _is(module, ROW) and module.reduce_results else 1
        return Module(name, "gemm", tuple(weight.shape), fmt, ranks)
    if _is(module, *NORMS):
        width = weight.shape[0]
        # A per-head norm runs over every head of its projection.
        if module is getattr(parent, "q_norm", None):
            width *= parent.num_heads
        elif module is getattr(parent, "k_norm", None):
            width *= parent.num_kv_heads
        return Module(name, "norm", (width,))
    if _is(module, ROTARY):
        return Module(name, "rotary", (module.rotary_dim,))
    if _is(module, ATTENTION):
        kv = _fmt(kv_dtype)
        if not kv or module.sliding_window_size != -1:
            return None
        return Module(
            name,
            "attention",
            (module.tp_q_head_num, module.tp_k_head_num, module.head_dim),
            kv,
        )
    if _is(module, *ACTS):
        down = (
            [c for c in parent.children() if _is(c, ROW)] if parent is not None else []
        )
        return (
            Module(name, "act", (down[0].weight.shape[1],)) if len(down) == 1 else None
        )
    if _is(module, *SILENT):
        return NOTHING
    return DESCEND if next(module.children(), None) is not None else None
