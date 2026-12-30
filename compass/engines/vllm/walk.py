# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's walker: the `Module`s of one rank the step roofline prices, read off
vLLM's model built on the meta device by `compass.engines.walk` over vLLM's
layer types, so it imports no vLLM module."""

import inspect
import re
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
    # Inductor fuses them all, with the copies into the attention's inputs, into one where
    # Q and K are of one size, as MiniCPM3-4B's, else into two (`_by_q_and_k`).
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


def walk(tree, whole=False, calls=False, once=False) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order, each
    attention followed by the launches beside it that no module makes. `whole`: Inductor
    compiles the model as one graph, which vLLM's default mode cuts at each attention.
    `calls`: that graph calls vLLM's norm and rotary ops, so Inductor fuses nothing
    into them, where the default mode lowers them first. `once`: one compiled graph
    serves every step, where stock mode compiles a step of one row anew.
    """
    found = []
    for m in engines.walk(tree, TYPES, _attention):
        if (m.kind, m.fmt) == ("attention", "fp8"):
            m = replace(m, act="fp8", backends=_fp8_products(tree, m))
        if m.name == "model.norm" and once and not calls:
            m = replace(m, residual=m.residual // 2)  # Inductor drops the unread sum
        if calls and m.kind == "launch" and m.name.endswith(".add"):
            m = replace(m, eager=False)
        if m.kind == "gemm" and m.name.endswith(".wqkv"):
            layer = tree.get_submodule(m.name.rpartition(".")[0])
            if engines._is(layer, INTERNLM2) and layer.tp_size > 1:
                m = replace(m, ranks=layer.tp_size, gathers=True)
        found.append(m)
        if m.kind == "attention":
            found += _beside(tree, m, whole, calls, once)
        if m.kind == "norm":
            found += _in_norm(tree.get_submodule(m.name), m, not calls, once)
        if m.kind == "embedding" and _scales(
            tree.get_submodule(m.name.rpartition(".")[0])
        ):
            # Inductor fuses it into the embedding's kernel, or after the all-reduce of
            # several TP ranks into the first norm's, unless it calls that norm.
            fused = not (calls and m.ranks > 1)
            found.append(Module(f"{m.name}.scale", "launch", m.dims * 2, eager=fused))
        if m.kind == "lm_head" and m.ranks > 1:
            # Its all-gather ends in a copy of the sampled rows, a view of one, outside
            # what vLLM compiles.
            found.append(Module(f"{m.name}.gather_copy", "copy", head=True))
        if m.name == "model.norm" and hasattr(tree, "scale_width"):
            # Its `forward` divides the norm's output, one launch in every mode.
            found.append(Module("divide", "launch", m.dims * 2))
    if once:
        found = _with_sums(tree, found)
    return _by_q_and_k(tree, found, calls) if once or calls else found


def _with_sums(tree, found):
    # Inductor fuses an addition of a layer's own `forward` into a norm's kernel, which
    # reads the residual too and writes the sum for the next addition. An addition of a
    # norm's output, as Exaone 4's, writes the sum in place of that output, and the last
    # one's kernel runs the final norm. A layer of a norm on both sides, as Muse Glimmer's,
    # runs two in a kernel, which moves what the two are charged already.
    owners = [m.name[:-4] for m in found if m.eager and m.name.endswith(".add")]
    final = [i for i, m in enumerate(found) if m.kind == "norm"][-1:]
    for owner in dict.fromkeys(owners):
        layer = tree.get_submodule(owner)
        mine = [
            i
            for i, m in enumerate(found)
            if m.kind == "norm" and m.name.rpartition(".")[0] == owner
        ]
        if not mine or len(mine) > owners.count(owner):
            continue
        # Whether it norms what it adds to later: the first call to run holds no other.
        source = inspect.getsource(type(layer).forward)
        first = re.search(r"self\.(\w+)\([^()]*\)", source)[1]
        before = engines._is(getattr(layer, first), *TYPES.norms)
        for i in mine:
            found[i] = replace(found[i], residual=1 + before)
        if owner == owners[-1] and final[0] not in mine:
            if before:  # the final norm adds the last sum, which nothing reads
                found[mine[-1]] = replace(found[mine[-1]], residual=1)
            else:
                found[final[0]] = replace(found[final[0]], eager=True)
    return found


def _by_q_and_k(tree, found, calls):
    # The default mode turns Q in one kernel and K in another, or both in one where a rank's
    # are of one size, each with the norm ahead of it. Llama 4's norm follows its rope, and
    # K2 Horizon's of several groups is a kernel of its own; one over the TP group's rows
    # keeps its all-gather. Muse Glimmer's Q, scaled between its norm and its rope, takes
    # two kernels, so an attention's are as many as its modules. A graph that `calls` the
    # norms and the plain rope still lowers a rope of several kernels, LongRoPE, alone.
    for rope in [
        m for m in found if m.kind == "rotary" and (m.kernels > 1 or not calls)
    ]:
        owner = rope.name.rpartition(".")[0]
        mine = [m for m in found if m.name.rpartition(".")[0] == owner]
        heads = [m.dims[:2] for m in mine if m.kind == "attention"]
        if not heads or engines._is(tree.get_submodule(owner), GLIMMER):
            continue
        widths = {"q": rope.dims[0], "k": 0}
        for norm in [m for m in mine if m.kind == "norm" and not (m.gathers or calls)]:
            of, _, rest = norm.name.rpartition(".")[2].partition("_")
            grouped = getattr(tree.get_submodule(norm.name), "n_groups", 1) != 1
            named = rest in ("norm", "layernorm") and of in ("q", "k", "query", "key")
            if named and not grouped:
                widths[of[0]] += norm.dims[0]
                found.remove(norm)
        q, k = heads[0]
        each = [sum(widths.values())] if q == k else widths.values()
        at = found.index(rope)
        found[at : at + 1] = [replace(rope, dims=(n,)) for n in each]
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


def _scales(model):
    # Gemma holds the factor its `forward` scales the embedding by. Granite's,
    # HyperCLOVAX's and MiniCPM's configs do. AFMoE's scales where its `mup_enabled` is set.
    config = getattr(model, "config", None)
    held = hasattr(model, "normalizer") or getattr(model, "mup_enabled", False)
    return held or any(
        hasattr(config, n) for n in ("embedding_multiplier", "scale_emb")
    )


def _in_norm(norm, m, fused, once):
    # What these pass stays in the norm, so each is its floor alone.
    if engines._is(norm, TYPES.norms[1]):
        # It casts its weight and adds 1, which the default mode fuses into the norm.
        yield Module(f"{m.name}.cast", "launch", layer=m.layer, kernels=2, eager=fused)
    # K2 Horizon norms each of several groups of a row by one call of vLLM's kernel. It adds
    # the residual, fills a weight of ones for the kernel and scales the kernel's output, in
    # every mode. The first norm takes no residual.
    if getattr(norm, "n_groups", 1) == 1:
        return
    if (last := m.name.rpartition(".")[2]) in ("q_norm", "k_norm"):
        # It copies Q and K out of their joined rows, one row's a view unless the graph of
        # more serves it. The default mode fuses their scaling into the rope's kernel.
        yield Module(f"{m.name}.fill", "launch", layer=m.layer)
        yield Module(f"{m.name}.scale", "launch", layer=m.layer, eager=fused)
        yield Module(f"{m.name}.copy", "launch" if once else "copy", layer=m.layer)
        return
    first = m.layer == 0 and last == "input_layernorm"
    for name in ["fill", "scale"] + ["add"] * (not first):
        yield Module(f"{m.name}.{name}", "launch", layer=m.layer)


def _beside(tree, m, whole, calls, once):
    # `Attention.forward` writes K and V, unless the layer reads another one's cache.
    if tree.get_submodule(m.name).kv_sharing_target_layer_name is None:
        yield replace(m, name=f"{m.name}.kv_write", kind="kv_write")
    owner = m.name.rpartition(".")[0]
    qk, kv = (heads * m.dims[2] for heads in m.dims[:2])
    copied, kind, fused = [], "launch", not calls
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
    if engines._is(layer, INTERNLM2) and layer.total_num_kv_heads > 1:
        tp = layer.tp_size
        if tp > 1:
            # It gathers every rank's QKV, then joins the ranks' Q, K and V anew.
            n = (qk + 2 * kv) * tp
            yield Module(f"{owner}.join", "launch", (n, n), layer=m.layer)
            # The gather's last step copies its rows, in an op Inductor cannot see into.
            yield Module(f"{owner}.gather_copy", "copy", layer=m.layer)
        # Its QKV interleaves the heads, so its reshapes copy Q, K and V, each of every
        # rank. Inductor keeps V's alone, which an op it cannot fuse into reads. One graph
        # copies this rank's V, for the cache and again for the attention, and this rank's
        # Q and K for a rope it calls.
        v = kv if whole else kv * tp
        yield Module(f"{owner}.v_copy", "launch", (v, v * (1 + whole)), layer=m.layer)
        ranks = 1 if calls else tp
        copied = [("q", qk * ranks), ("k", kv * ranks)]
    if engines._is(layer, GLIMMER):
        # The scaling of Q, which Inductor fuses into its rope's kernel, if the layer has one.
        scale = Module(f"{owner}.scale", "launch", (qk, qk), layer=m.layer)
        yield replace(scale, eager=fused and layer.rotary_emb is not None)
        # Its norm takes one head a row, which copies Q and K; one head of K is a view.
        # So are both on a step of one row, but not in the graph of a longer one.
        copied = [("q", qk)] + [("k", kv)] * (m.dims[1] > 1)
        kind = "launch" if once else "copy"
    for name, n in copied:
        # In the default mode Inductor fuses these into the norm's or the rope's kernel.
        yield Module(f"{owner}.{name}_copy", kind, (n, n), layer=m.layer, eager=fused)
    if engines._is(layer, MISTRAL) and getattr(layer, "llama_4_scaling_beta", 0):
        # Six launches make a factor a token, then Q is scaled and cast back. Inductor
        # fuses them into one, in the default mode into the rope's kernel.
        yield Module(
            f"{owner}.scale", "launch", (qk, qk), layer=m.layer, kernels=8, eager=fused
        )


def _attention(layer):
    if layer.sliding_window is not None:
        return None
    heads = (layer.num_heads, layer.num_kv_heads, layer.head_size)
    # vLLM holds every quantized cache as uint8: only its name tells the format.
    fp8 = layer.kv_cache_dtype in ("fp8", "fp8_e4m3")
    return heads, "torch.float8_e4m3fn" if fp8 else layer.kv_cache_torch_dtype
