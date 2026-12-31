# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's walker: the `Module`s of one rank the step roofline prices, read
off SGLang's model built on the meta device by `compass.engines.walk` over
SGLang's layer types, so it imports no SGLang module."""

import dataclasses
import sys
from math import inf

from compass import engines
from compass.cost.work import (
    ACT,
    ELEMENT_BYTES,
    TRITON_PREFIX_TOKENS,
    Module,
)

LAYERS = "sglang.srt.layers."
TYPES = engines.LayerTypes(
    embedding=LAYERS + "vocab_parallel_embedding.VocabParallelEmbedding",
    lm_head=LAYERS + "vocab_parallel_embedding.ParallelLMHead",
    linear=LAYERS + "linear.LinearBase",
    row=LAYERS + "linear.RowParallelLinear",
    norms=tuple(LAYERS + "layernorm." + n for n in ("RMSNorm", "GemmaRMSNorm")),
    # LongRoPE's class is no subclass of the plain one. It too reads one table row a
    # token, of the long or the short table, whose scale the build multiplied in.
    # Its kernels are gt, any, float, full_like, mul, long and add on the positions,
    # index_select, 2 repeat, and for each of Q and K 2 mul, neg, add and 2 cat.
    # DeepSeek's, a subclass of the plain one, never takes aiter's kernel: index, 2 repeat,
    # and for each of Q and K 2 mul, neg, cat, add and a cast.
    rotary={
        LAYERS + "rotary_embedding.rope_variant"
        ".DeepseekScalingRotaryEmbedding": lambda rope: 15,
        LAYERS + "rotary_embedding.base.RotaryEmbedding": lambda rope: 1,
        LAYERS + "rotary_embedding.rope_variant"
        ".Phi3LongRoPEScaledRotaryEmbedding": lambda rope: 22 - _spared(rope),
    },
    attention=LAYERS + "radix_attention.RadixAttention",
    acts=(LAYERS + "activation.SiluAndMul",),
    # `_around_head` prices what the logits processor launches, the pooler serves
    # embedding requests, and a pipeline's missing layer is another stage's.
    silent=(
        LAYERS + "logits_processor.LogitsProcessor",
        LAYERS + "pooler.Pooler",
        LAYERS + "utils.common.PPMissingLayer",
    ),
    # A linear's group is None where it is not sharded.
    row_ranks=lambda linear: getattr(linear.tp_group, "world_size", 1),
    # A lightning layer runs a linear attention over a state, under the plain one's class.
    refused=(
        "sglang.srt.lora.layers.BaseLayerWithLoRA",
        "sglang.srt.models.minicpm.MiniCPMLightningMixer",
    ),
)
# The head counts SGLang's aiter backend pads a prefill to at a value width: its own
# table (`_MLA_REDUCE_V1_HEADS`), which lacks some that aiter's reduction takes.
REDUCE_HEADS = {
    64: (64,),
    128: (1, 2, 4, 8, 10, 16, 32, 40, 64, 128),
    512: (8, 16, 32, 48, 64, 80, 96, 112, 128),
}
# The layers whose SiLU-and-mul, and the first's norms, quantize a linear's input on a decode.
DECODERS = tuple(
    f"sglang.srt.models.{n}DecoderLayer"
    for n in ("qwen3.Qwen3", "qwen2.Qwen2", "llama.Llama")
)
FP8 = "sglang.srt.layers.quantization.fp8.Fp8LinearMethod"
# (Output, input) widths of `smallm_fp8_blockscale_gfx950`: it quantizes up to 32 rows.
SMALL_M = {(5120, 4096), (4608, 4096), (4096, 2048), (2560, 4096), (4096, 1024)}
MODELS = "sglang.srt.models."
QWEN3 = MODELS + "qwen3.Qwen3Attention"
OLMO2 = MODELS + "olmo2.Olmo2Attention"
MROPE = LAYERS + "rotary_embedding.mrope.MRotaryEmbedding"
# The norms a layer's residual goes through, but for one that adds it itself, and those of
# them that the first layer calls before there is one.
FIRST = "input_layernorm", "attention_norm", "ln_1"
SUMS = *FIRST, "post_attention_layernorm", "ffn_norm", "ln_2", "norm", "ln_f"
LOGIT_SCALE = "logit_scale"
ONE_POSITION = 21  # an M-RoPE's: an index into its table, and ten for each of Q and K
# The kernels Inductor fuses a rotation's own into: one for Q and one for K, a cast to
# bf16 of each where a Qwen3 rotates in fp32, and an M-RoPE's read of its table.
ROTATIONS = {5: 2, 7: 4, 15: 2, ONE_POSITION - 2: 5, ONE_POSITION: 3}


def _norm_copies(layer, q, k, kind="fused copy") -> list:
    """The reshapes of a joined projection's Q and K to one head a row, ahead of their
    norms: views where a rank has one head, or a projection for each."""
    if getattr(layer, "qk_norm", True) is None:  # Muse Glimmer's, off by its config
        return []
    size = layer.attn.head_dim
    return [(kind, w, w) for w in (q, k) if w > size and hasattr(layer, "qkv_proj")]


def _latent_copies(layer, q, k) -> list:
    """V's latent, Q's rope part, Q's and K's rotated ones into the attention's inputs,
    whose bytes are the attention's, and the output's heads."""
    latent, heads = layer.attn.v_head_dim, layer.num_local_heads
    rope, out = heads * (layer.attn.head_dim - latent), heads * layer.v_head_dim
    joins = [("launch", rope, rope), ("launch",), ("launch",)]
    return [("copy", latent, latent), *joins, ("copy", out, out)]


# What an attention's `forward` launches around its rotary embedding, by class: each a kind
# and the bf16 elements a token it reads and writes, for a rank's Q and K `q` and `k` wide.
# A `fused` one is a helper's or a norm's, which Inductor runs in another kernel of theirs.
MINICPM = MODELS + "minicpm.MiniCPMAttention"
MINISTRAL3 = MODELS + "ministral3.Ministral3Attention"
NORMED = (
    "afmoe.Afmoe",
    "exaone4.Exaone4",
    "sdar.SDAR",
    "muse_glimmer.MuseGlimmer",
)
AROUND = {f"{MODELS}{n}Attention": _norm_copies for n in (*NORMED, "qwen3.Qwen3")} | {
    MODELS + "moss_vl.MossVLSelfAttention": lambda *a: _norm_copies(*a, "copy"),
    MODELS + "minicpm3.MiniCPM3AttentionMLA": _latent_copies,
    # Its native norms, each over every head, make their slice of a projection contiguous,
    # past one rank for an all-gather, which ends in a copy that the norm reads. A norm's
    # `Module` holds its gather, and a copy inside a `Module` is a launch of no bytes.
    OLMO2: lambda layer, q, k: (
        [("fused copy",)] * 2 + [("copy", q, q), ("copy", k, k)] * (layer.tp_size > 1)
    ),
    # The casts of Q and K to fp32, in which it rotates them, and back.
    MINICPM: lambda layer, q, k: [
        ("launch", *d) for d in ((q, 2 * q), (k, 2 * k), (2 * q, q), (2 * k, k))
    ],
    # A scale a token by a helper's div, floor, add, log, mul and add, its cast, and Q times
    # it. At 0.0 all eight are work SGLang could skip.
    MINISTRAL3: lambda layer, q, k: (
        [("fused launch",)] * 5 + [("launch",)] * 2 + [("launch", q, q)]
        if layer.llama_4_scaling_beta
        else []
    ),
}


def _spared(rope, native=False, qwen3=False) -> int:
    """The launches `rope` could spare: the joins of Q and of K with an empty part, where
    it rotates the whole head, and under `--rl-on-policy-target` (`native`) the table's
    read, the same in every layer, and a Qwen3's casts, which the rotation could do."""
    return 2 * (rope.rotary_dim == rope.head_size) + native + 2 * qwen3


def _is_mrope(rope) -> bool:
    """Whether `rope` reads three positions a token."""
    return engines._is(rope, MROPE) and rope.mrope_section is not None


def _fused_write(layer, kv_dtype) -> tuple[float, float]:
    """A `layer`'s `Module.write`: a Qwen3 decode's, whose attention norms, rotates and
    writes K and V in one kernel by its `use_fused_qk_norm_rope` or, for an M-RoPE,
    `use_fused_qk_norm_mrope`, off without a card and under `--rl-on-policy-target`."""
    if not engines._is(layer, QWEN3) or getattr(layer.rotary_emb, "_force_native", 0):
        return 0, 0
    rope, size = type(layer.rotary_emb).__name__, layer.attn.head_dim
    fused = rope == "RotaryEmbedding" and size in (64, 128, 256, 512)
    fused = fused or _is_mrope(layer.rotary_emb)
    moved = 2 + ELEMENT_BYTES.get(engines._fmt(kv_dtype), 0)
    return fused * 2 * layer.attn.tp_k_head_num * size * moved, 0


def _around_head(head, model) -> list[Module]:
    """What `model` launches between its last norm and the end of its forward, but its LM
    `head`. The cast of a bf16 head's logits to fp32 has no price: at one TP rank SGLang's
    samplers take bf16 ones, and past one its kernel that copies the gathered can cast."""
    wide, found = 1 + (head.out == "fp32"), []
    logits = getattr(model, "logits_processor", None)
    if hasattr(model, "scale_width"):  # MiniCPM divides all rows, not the sampled
        found.append(Module("divide", "launch", (head.dims[1],) * 2))
    if getattr(logits, "logit_scale", None) is not None:
        # Inductor fuses it into a product it writes itself, which is never one to fp32.
        dims = (wide * head.dims[0],) * 2
        found.append(Module(LOGIT_SCALE, "launch", dims, eager=wide == 1, head=True))
    capped = getattr(logits, "final_logit_softcapping", None)
    if capped:  # one kernel, which casts too
        dims = wide * logits.vocab_size, 2 * logits.vocab_size
        found.append(Module("softcap", "launch", dims, head=True))
    if head.ranks > 1 and not capped:  # the cap's kernel can read what was gathered
        # The logits' all-gather ends in a copy of them, a view of one row.
        found.append(Module(f"{head.name}.gather_copy", "copy", head=True))
    return found


def _native(m, tree, native, adds, fp32, aiter) -> Module:
    """`m` in SGLang's own PyTorch, a kernel an operator, under `--rl-on-policy-target`
    (`native`) or, for OLMo2's norms of Q and K, always. A Qwen3 then holds the weights
    `fp32`, whose cast to bf16, or their output's for what reads it, is counted here.
    `adds`: the layers add their residuals. `aiter`: the norms aiter runs all the same.
    """
    at, _, name = m.name.rpartition(".")
    heads = m.kind == "norm" and name in ("q_norm", "k_norm")
    native = native or heads and engines._is(tree.get_submodule(at), OLMO2)
    if not native or m.kind not in ("norm", "act", "embedding", "lm_head"):
        return m
    wide = f"{m.name}.weight" in fp32
    if m.kind in ("act", "lm_head"):
        kernels = 2 if m.kind == "act" else 1 + (wide and m.out == ACT)
        return dataclasses.replace(m, kernels=kernels)
    own = tree.get_submodule(m.name)
    if own in aiter:
        return m
    if heads and engines._is(own, TYPES.norms[0]):  # a Qwen3's reads bf16, writes fp32
        return dataclasses.replace(m, kernels=8, dims=(m.dims[0] * (2 + wide) // 2,))
    m = dataclasses.replace(m, fmt="fp32" if wide else m.fmt)
    if not engines._is(own, TYPES.norms[0]):  # an embedding, or Gemma's
        return m
    first = name in FIRST and at.endswith(".0")
    add = name in SUMS and not adds and not first
    return dataclasses.replace(m, kernels=8 + add * (3 - wide) - (first and wide))


def compiled(modules, rows) -> list[Module]:
    """`modules` as SGLang launches them in a decode it compiled at a graph size of
    `rows`. The routing of its KV cache, a plain object, leaves the `forward`s of the model,
    the layers and the attentions uncompiled: what one of those writes it launches as ever,
    and each module, stage and helper it calls is a graph of its own.
    Inductor fuses a LongRoPE's kernels into one for Q and one for K and, past two rows,
    one ahead of them for the test of the positions both read (from the code it generates
    at 1 to 5, 7, 8, 32 and 64 rows). An fp8 KV write keeps one cast.
    A compiled decode runs its norms, activations and rotary embeddings in PyTorch, but
    where a kernel that writes the cache rotates. Inductor fuses a norm into one, and an
    activation (at 1 and 8 rows), and a rotation into `ROTATIONS`, a plain or an M-RoPE's
    into one fewer where K is as wide as Q (at 1, 2, 3, 8 and 32 rows), but for a Qwen3's
    in fp32. A tied head's cast of its weight stays one."""
    even = {m.layer: m.dims[0] == m.dims[1] for m in modules if m.kind == "attention"}

    def fused(m):
        m = m.other or m
        past = tuple(min(n, 1 if m.kind == "kv_write" else n) for n in m.launches)
        # Of the kernels that quantize for a linear, it runs DeepSeek's alone.
        if not m.launches and inf not in m.quantized[1:]:
            m = dataclasses.replace(m, quantized=(0,) * len(m.quantized))
        rotary = m.kind == "rotary"
        plain = rotary and m.kernels == 1 and not m.launches and not m.write[0]
        own = 5 if plain else m.kernels
        most = ROTATIONS.get(own, 2 + (rows > 2)) if rotary else 1
        joint = own in (5, ONE_POSITION)
        most += (m.kind == "lm_head") - (joint and even.get(m.layer, False))
        return dataclasses.replace(m, launches=past, kernels=min(own, most))

    alone = rows == 1  # one row's product is Inductor's own in fp32 too
    ran = [fused(m) for m in modules]
    return [m for m in ran if not (m.eager or alone and m.name == LOGIT_SCALE)]


def _launches(m, joined) -> tuple[int, int, int]:
    """`Module.launches`; `joined`: the rotary embedding's kernel joins and writes too."""
    fp8, dense = m.fmt == "fp8", m.act == "fp8"
    # The joins, the write and its cast; the casts of the new latents' parts and the write.
    latent, write = 3 + fp8, 1 + 2 * fp8
    decode = (0 if joined else latent) + (m.backends[1] == "aiter")  # its reduction
    if len(m.dims) == 4 or m.backends[0] == "unified":
        return decode, latent, latent
    if m.backends[0] == "aiter":  # K's join, three casts, a reduction, a prefix's fetch
        return decode, write + 1 + 4 * dense, 2 * write + 1 + 4 * dense
    fresh = write + 1 + 3 * dense  # K's join, which one `torch.cat` would do
    return decode, fresh, fresh if dense else latent


def _quantized(
    m, tree, backends, gfx95, mha, dense, fp8_gemm, native
) -> tuple[float, float, float]:
    """`Module.quantized` of `m`, an fp8 linear; the last four as in `walk`."""
    up, (path, _, name) = tree.get_submodule(m.name), m.name.rpartition(".")
    scale = getattr(up, "weight_scale_inv", getattr(up, "weight_scale", None))
    block = gfx95 and getattr(scale, "ndim", 0) == 2 and scale.shape[1] > 1
    if name == "kv_b_proj":  # its products in latent space quantize theirs
        fresh = inf if m.launches[1] or block else 0
        return inf, fresh, inf if m.launches[2] or dense and block else 0
    # DeepSeek's norms do for its attention but `o_proj`, in one aiter kernel. They
    # miss `weight_scale_inv`, which SGLang could mend, but for a norm in its own PyTorch.
    normed = block and mha and not (native and hasattr(up, "weight_scale_inv"))
    if normed and name not in ("o_proj", "gate_up_proj", "down_proj"):
        return inf, inf, inf
    # Any other's input is quantized by a kernel ahead of it, on a decode, or by its own
    # product up to 32 rows, both only for the weights of SGLang's own fp8 method.
    # `--enable-deterministic-inference`, which alone sets "unified", stops the first.
    # `--fp8-gemm-backend triton` stops both for weights in blocks, not at one scale.
    method = getattr(up, "quant_method", None)
    blocks = getattr(method, "weight_block_size", None)
    fused = (None,) if fp8_gemm == "triton" else (None, [128, 128])
    if not (gfx95 and engines._is(method, FP8) and blocks in fused):
        return 0, 0, 0
    names = {"down_proj": DECODERS, "o_proj": ()}.get(name, DECODERS[:1])
    layer = tree.get_submodule(path.rpartition(".")[0])
    ahead = backends[0] != "unified" and engines._is(layer, *names)
    bare = getattr(up, "bias" if block else "input_scale", None) is None
    if block:
        small = 32 * (bare and m.dims in SMALL_M)
        # No kernel ahead quantizes for a shape in SGLang's table, loaded with the model.
        fp8 = sys.modules[LAYERS + "quantization.fp8_utils"]
        if ahead and not fp8.use_aiter_triton_gemm_w8a8_tuned_gfx950(*m.dims):
            return inf, small, small
        return small, small, small
    # SiLU-and-mul also does at one scale a tensor, on one rank.
    one = bare and scale is not None and scale.numel() == 1 and TYPES.row_ranks(up) == 1
    return 128 * (one and ahead and name == "down_proj"), 0, 0


def _stages(module) -> list:
    """The stages that `module`, a layer, or a model's last layer declares."""
    layer = [module, *getattr(module, "layers", ())][-1]
    return [s for s in vars(layer).values() if hasattr(s, "declaration")]


def _compiled_norm(m, tree) -> Module:
    """`m`, a norm, with the one a compiled decode runs as its `other`, where stages, each
    a graph, run it with an addition, or an attention's output norm with the next norm."""
    own = tree.get_submodule(m.name)
    parent = tree.get_submodule(m.name.rpartition(".")[0])
    if not (stages := _stages(parent)):
        return m
    # Nothing reads the sum that the final norm's kernel makes.
    eager, moved = False, min(m.residual, 1 if hasattr(parent, "layers") else 2)
    for made, norm in ((s.declaration, s.norm) for s in stages):
        if norm is own and engines._is(made.read, engines.UNFUSED_READ):
            moved = 2 * bool(made.previous)
        elif getattr(made.update, "norm", None) is own:
            moved = 1
        elif getattr(getattr(made, "output_transform", None), "apply", None) is own:
            eager = made.kind.name == "ATTENTION"
    return dataclasses.replace(
        m, other=dataclasses.replace(m, eager=eager, residual=moved)
    )


def _scales(model) -> bool:
    """Whether `model` scales its embedding: the configs of Granite and MiniCPM hold the
    factor it always multiplies by, and AFMoE's and TeleFLM's say whether they do."""
    config = getattr(model, "config", None)
    held = any(hasattr(config, n) for n in ("embedding_multiplier", "scale_emb"))
    return held or any(getattr(config, n, False) for n in ("mup_enabled", "use_mup"))


def walk(
    tree,
    kv_dtype=None,
    mla=False,
    backends=("triton", "triton"),
    gfx95=False,
    gfx1250=False,
    lean=None,
    fp8_gemm="auto",
    qk_norm_rope=None,
) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order; its
    attention is priced at `kv_dtype`, the KV cache's torch dtype, which SGLang
    keeps on the runner, not the layer (None: the attention is unclassified).
    Under SGLang's MLA backend (`mla`) a layer's `head_dim` is its KV latent, the
    `v_head_dim`, and its rope; without it, no kind prices two widths. `backends`
    and `lean` are `Module`'s, `fp8_gemm` is `--fp8-gemm-backend`, `qk_norm_rope`
    `--enable-fused-qk-norm-rope`, on where None. A model that builds
    two attentions a layer runs one of them a step, `attn_mqa` over the latent or
    `attn_mha` over up-projected keys: they are one module. A layer without
    `dispatch_attn_forward_method`, which alone picks `attn_mha` on these backends,
    runs `attn_mqa` every step (Sarvam's)."""
    two = "attn_mha", "dispatch_attn_forward_method"
    layers = [m for m in tree.modules() if all(hasattr(m, n) for n in two)]
    mha = {m.attn_mqa: m.attn_mha for m in layers}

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

    # On a gfx95 Triton prefills over a cached prefix in dense fp8 at this shape alone,
    # where `--kv-cache-dtype` names the format (`_can_use_triton_dense_fp8_prefill`).
    shape = (12, 1, 512, 64, 128, 128), kv_dtype, "latent_attention"
    asked = {(getattr(m, "kv_cache_dtype", ""), attention(m.attn_mqa)) for m in layers}
    dense = gfx95 and backends[0] == "triton" and asked == {("fp8_e4m3", shape)}
    native = any(getattr(m, "_force_native", False) for m in tree.modules())
    # A quantized head ignores `--enable-fp32-lm-head`.
    wide = any(getattr(m, "use_fp32_lm_head", False) for m in tree.modules())
    latents = [m for m in layers if hasattr(m, "q_a_layernorm")]
    aiter = [n for m in latents for n in (m.q_a_layernorm, m.kv_a_layernorm)]
    # The kernel that joins and writes a decode's keys rotates them too.
    joined = mha and (gfx1250 or gfx95 and backends[1] == "aiter")
    found = []
    for m in engines.walk(tree, TYPES, attention):
        if m.kind == "lm_head" and wide and m.fmt == ACT:
            m = dataclasses.replace(m, out="fp32")
        at = m.name.removesuffix("kv_a_layernorm")
        first = [n for n in found if n.name == at + "q_a_layernorm"]
        if m.kind == "norm" and first and tree.get_submodule(at.rstrip(".")) in layers:
            # aiter norms both latents in one kernel, on the latent path. A prefill over
            # up-projected keys norms each apart, and so does a gfx1250, on any step.
            up = False, backends[0] != "unified", dense or backends[0] == "aiter"
            found.remove(first[0])
            dims = (first[0].dims[0] + m.dims[0],)
            past = tuple(int(gfx1250 or n) for n in up)
            m = dataclasses.replace(first[0], dims=dims, launches=past)
        if m.kind in ("rotary", "attention"):
            layer = tree.get_submodule(m.name.rpartition(".")[0])
            m = dataclasses.replace(m, write=_fused_write(layer, kv_dtype))
            # None in a layer that rotates nothing, as some of Muse Glimmer's.
            rope = getattr(layer, "rotary_emb", False)
            qwen3 = native and engines._is(layer, QWEN3)
        if m.kind == "rotary" or (m.kind == "attention" and rope is None):
            at = m.name.rpartition(".")[0]
            # The kernel that norms Q and K too: a prefill's is off by the option or
            # deterministic inference, and none is for heads over 256 or an M-RoPE.
            off = qk_norm_rope is False or backends[0] == "unified" or m.dims[0] > 256
            off = off or _is_mrope(rope)
            # A model passes an M-RoPE one position a token unless it says otherwise.
            one = _is_mrope(rope) and not getattr(tree, "is_mrope_enabled", False)
            spared = _spared(rope, native, qwen3) if _is_mrope(rope) else 0
            around = next((f for c, f in AROUND.items() if engines._is(layer, c)), None)
            if around and (off or not m.write[0]):
                heads = layer.attn.tp_q_head_num, layer.attn.tp_k_head_num
                for kind, *dims in around(
                    layer, *(n * layer.attn.head_dim for n in heads)
                ):
                    eager, kind = kind.startswith("fused"), kind.split()[-1]
                    own = Module(f"{at}.{kind}", kind, tuple(dims), eager=eager)
                    found.append(dataclasses.replace(own, layer=m.layer, write=m.write))
            if engines._is(layer, MINICPM):
                m = dataclasses.replace(m, fmt="fp32")
            if m.write[0]:
                norms = [n for n in found if n.name in (f"{at}.q_norm", f"{at}.k_norm")]
                found = [n for n in found if n not in norms]
                dims = (sum(n.dims[0] for n in (m, *norms)),)
                past = 2 * off + (ONE_POSITION - 1 - spared) * one
                m = dataclasses.replace(m, dims=dims, launches=(0, past, past))
            elif _is_mrope(rope):  # one kernel for three positions, but in PyTorch
                own = dataclasses.replace(m, kernels=ONE_POSITION - 2 * qwen3)
                if one or native:
                    m = dataclasses.replace(own, kernels=own.kernels - spared)
                m = dataclasses.replace(m, other=own)
            elif joined and (m.kernels == 15 or m.kernels == 1 and not native):
                past = m.kernels - 1
                m = dataclasses.replace(m, kernels=1, launches=(0, past, past))
            elif native and (m.kind, m.kernels) == ("rotary", 1):
                own = dataclasses.replace(m, kernels=5 + 2 * qwen3)
                spared = _spared(tree.get_submodule(m.name), native, qwen3)
                m = dataclasses.replace(own, kernels=own.kernels - spared, other=own)
        if m.kind in ("attention", "latent_attention"):
            m = dataclasses.replace(m, backends=backends, upcast=gfx1250, lean=lean)
        if m.kind == "attention":  # its kernels cast Q to the cache's format
            write = dataclasses.replace(m, name=f"{m.name}.kv_write", kind="kv_write")
            if m.fmt == "fp8":
                # aiter's write casts K and V itself. Triton casts each ahead of it, divides
                # each by the checkpoint's scale, if any, and on a prefill copies it first.
                fresh, decode = (2 * (b != "aiter") for b in backends)
                if getattr(tree.get_submodule(m.name), "k_scale", None) is not None:
                    fresh, decode = 3 * fresh, 2 * decode
                write = dataclasses.replace(write, launches=(decode, fresh, fresh))
            found.append(write)
            m = dataclasses.replace(m, act=m.fmt)
        if m.kind == "latent_attention":
            # On a gfx95 aiter prefills in fp8, at the next head count in SGLang's
            # table, and in bf16 where that has none.
            counts = REDUCE_HEADS.get(m.dims[-1], ()) if len(m.dims) > 4 else ()
            padded = [h for h in counts if h >= m.dims[0]][:1]
            if dense:
                m = dataclasses.replace(m, act="fp8")
            elif gfx95 and backends[0] == "aiter" and padded:
                m = dataclasses.replace(m, act="fp8", dims=(*m.dims, *padded))
            m = dataclasses.replace(m, launches=_launches(m, joined))
        elif mha and (dense or backends[0] == "aiter") and m.name.endswith("kv_b_proj"):
            # Either projects the context it reads from the cache. The model's own product
            # over the new tokens, which aiter then drops, is not priced.
            chunk = TRITON_PREFIX_TOKENS if dense else 0
            m = dataclasses.replace(m, whole=True, chunk=chunk)
        fp8 = m.kind == "gemm" and m.fmt == "fp8"
        m = dataclasses.replace(m, act="fp8" if fp8 else m.act)
        if m.name.endswith("kv_b_proj"):
            # Two products in latent space, in bf16 but on a gfx95.
            latent = not mha or backends[0] == "unified"
            late = m.act if gfx95 else "bf16"
            launches = 1, latent, not m.whole
            act = late if latent else m.act
            m = dataclasses.replace(m, launches=launches, act=act, latent_act=late)
            if mha and fp8 and not gfx95 and not gfx1250:
                # An MI308X's captured decode takes aiter's fp8 kernel for the queries.
                up = tree.get_submodule(m.name.rpartition(".")[0]).attn_mha
                m = dataclasses.replace(m, captured=up.tp_q_head_num * up.v_head_dim)
        if fp8:
            own = _quantized(m, tree, backends, gfx95, mha, dense, fp8_gemm, native)
            m = dataclasses.replace(m, quantized=own)
            if m.name.endswith("fused_qkv_a_proj_with_mqa") and own[0] == inf:
                layer = tree.get_submodule(m.name.rpartition(".self_attn.")[0])
                aiter.append(layer.input_layernorm)  # one kernel with its quantization
        # AFMoE's full attention holds a rotary embedding that it does not run.
        idle = m.kind == "rotary" and not getattr(layer, "is_local_attention", True)
        if not (idle or m.name.endswith("attn_mha")):
            found.append(m)
        above = m.name.rpartition(".")[0]
        if m.kind == "embedding" and _scales(model := tree.get_submodule(above)):
            # Where the layers have stages, what the model runs ahead of them is one graph:
            # Inductor fuses this into the lookup, but for a sum over the ranks between.
            once = m.ranks == 1 and bool(_stages(model))
            found.append(Module(f"{m.name}.scale", "launch", m.dims * 2, eager=once))
        if m.kind == "lm_head":
            found += _around_head(m, tree.get_submodule(above))
    adds = any(m.name.endswith(".add") for m in found)
    weights = tree.named_parameters(remove_duplicate=False)
    fp32 = {n for n, w in weights if str(w.dtype) == "torch.float32"}
    found = [_native(m, tree, native, adds, fp32, aiter) for m in found]
    return [_compiled_norm(m, tree) if m.kind == "norm" else m for m in found]
