# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deployment's DeepSeek-V4.1 mono plan summary (`features.routing_of`), made by
ATOM's own refusals and build plans from the engine config alone.

A simulated runner never runs a forward, so it never binds a mono runner.
`plan_of` states what ATOM's `install_mono_decode` and its runners would plan
for the deployment (`config.config_refusal`, `hi_gate.refusal`,
`config.atom_refusal`, `build_plan.of_target_config` / `of_draft_config`), or
None where mono does not serve it, and `refusal` why, on a device of the arch
it is given.

`keyed_entry` is what keys a law where mono serves (`step_grid.keyed`): the
inputs ATOM's plans read beyond the keyed engine config, so a key imports none
of ATOM's kernel modules. It is keyed on the arch the config was resolved for
(`arch_of`).

`k3_kernels` names the kernels Kimi-K3's mono decode runs, for the roofline, and
`v41_kernels` DeepSeek-V4.1's, `m3_kernels` MiniMax-M3's, unless `under_pool` drops them.
`mono_layers` names those GLM-5.2's and Qwen3.8's runs, one a layer.
`v4_kernels` names those DeepSeek-V4's runs, one or two a layer.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import functools
import itertools
import logging
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from compass.cost.work import ANY, CONTEXT, UNCLASSIFIED, UNPLACED, Module

logger = logging.getLogger("atom")

#: The architecture whose model mono decodes here.
ARCHITECTURE = "DeepseekV41ForCausalLM"
#: Where a config resolved in a process that declared a device arch states
#: that arch (`drive.run._declared`), for the process it is handed to.
RESOLVED_ARCH = "compass_resolved_arch"
#: By the start of a module's name in a Kimi-K3 full-attention layer, what the
#: layer's own K2 runs, and what the K2 before it runs under the prep fold.
K3_K2 = ("self_attn.o_proj", "post_attention_layernorm", "mlp_", "block_sparse_moe.")
K3_PREP = ("input_layernorm", "self_attention_", "self_attn.fused_qkv_a_proj")
K3_PREP += ("self_attn.q_a_layernorm", "self_attn.kv_a_layernorm", "self_attn.q_b_proj")
#: `refusal` of a deployment whose decodes ATOM's hi monokernels serve.
HI = "the hi monokernels serve it"


def ratio_rule(config) -> bool:
    """Whether `config`'s DSpark drafter, of a draft that can sample, arms the sampled
    block and the probability-ratio verify `ATOM_SPEC_LOSSLESS_SAMPLING` asks for, as
    `DSparkLossless.arm` decides. The draft's Markov weights take the config's dtype.
    A draft narrower than the verify needs no check: `Config` refuses one."""
    from atom.kv_transfer.disaggregation import kv_config_has_producer
    from atom.utils import envs

    return envs.ATOM_SPEC_LOSSLESS_SAMPLING and not (
        config.torch_dtype not in (torch.bfloat16, torch.float16)
        or config.pipeline_parallel_size > 1
        or config.prefill_context_parallel_size > 1
        or config.sequence_parallel_size > 1
        or kv_config_has_producer(config.kv_transfer_config)
        or config.enable_rapidserve
        and not config.disagg_is_decode
    )


def refusal(config, arch: str, **widths) -> str | None:
    """Why mono does not serve `config`'s deployment on a device of `arch`, or
    None: ATOM's `install_mono_decode` refusals, in its order, which import
    none of its kernels. The premises its two paths share
    (`config.config_refusal`, handed `widths`), the hi monokernels serving it
    (`hi_gate.refusal`),
    ATOM's kernels' own (`config.atom_refusal`).

    Every module of those refusals that binds `deployment._takes_weight_updates`
    answers that the runner takes no weight update: a simulated runner answers
    `update_weights` with a refusal, and the ATOM runner it stands for, the only
    one a simulated or recorded run names (`run.frontend`), takes none."""
    if not _v41(config):
        return f"not {ARCHITECTURE}"
    from atom.models.deepseek_v41.mono import config as mono_config
    from atom.models.deepseek_v41.mono import hi_gate
    from atom.mono.runtime import deployment

    folded = _Folded(config)
    with (
        patch.object(deployment, "_gfx", lambda: arch),
        patch.object(deployment, "_takes_weight_updates", lambda c: False),
        patch.object(mono_config, "_takes_weight_updates", lambda c: False),
        patch.object(hi_gate, "_device", lambda: (arch, hi_gate.CUS)),
    ):
        why = mono_config.config_refusal(folded, **widths)
        if why is not None:
            return why
        if hi_gate.mode() != "0":
            drafter = None
            if _dspark(config):
                model = SimpleNamespace(block_backbone=None)
                # `DSparkLossless.arm`: a sampler, or none unless asked for.
                lossless = ratio_rule(config) or None
                drafter = SimpleNamespace(model=model, lossless=lossless)
            host = SimpleNamespace(uva=True, overlap=True)
            builder = SimpleNamespace(engram=SimpleNamespace(host=host))
            ranks = deployment.dp_attention_ranks(folded)
            if not hi_gate.refusal(folded, drafter, builder, ranks):
                return HI
        return mono_config.atom_refusal(folded)


def _target(config):
    """ATOM's build plan of `config`'s target, and the `Deploy` it is of, filled as
    `runner.target_plan` fills it from the loaded model."""
    from atom.model_ops import moe
    from atom.models.deepseek_v41.mono import build_plan
    from atom.utils import envs

    folded = _Folded(config)
    tp = folded.tensor_parallel_size
    dp = folded.parallel_config.data_parallel_size if tp == 1 else 1
    hf = config.hf_config
    spec = getattr(config, "speculative_config", None)
    drafts = 0 if spec is None else int(spec.num_speculative_tokens)
    index_fp4 = config.index_cache_dtype == "fp4"
    ep = bool(config.enable_expert_parallel)
    # `runner.experts_on_mega`: the routed experts' method is MegaMoE's, as
    # ATOM picks it for this config
    with patch.object(moe, "get_current_atom_config", lambda: config):
        mega = moe._mxfp4_moe_method_cls() is moe.MegaMxfp4MoEMethod
    aux = ()
    if _dspark(config):
        draft_config = getattr(spec, "draft_model_hf_config", None) or hf
        aux = tuple(
            int(i) for i in getattr(draft_config, "dspark_target_layer_ids", ())
        )
    deploy = build_plan.Deploy(
        tp=tp,
        dp=dp,
        ep_on=ep,
        mega=mega,
        kv_fp8=config.kv_cache_dtype == "fp8",
        index_fp4=index_fp4,
        index_layout=config.index_cache_layout if index_fp4 else "fp8",
        max_model_len=int(config.max_model_len),
        aux_ids=aux,
        check=bool(envs.ATOM_MONO_CHECK),
        timeline=bool(envs.ATOM_MONO_TIMELINE),
        debug=bool(envs.ATOM_MONO_DEBUG),
        num_speculative_tokens=drafts,
    )
    # `runner.target_plan`: under TP a token-parallel step's row gather needs
    # aiter's custom all-gather (`custom_gather_fits`), which its switch keeps
    if dp <= 1 and not envs.ATOM_USE_CUSTOM_ALL_GATHER:
        deploy = replace(deploy, custom_gather=False)
    return build_plan.of_target_config(hf, deploy), deploy


def plan_of(config, arch: str) -> dict | None:
    """The plan summary (`features.routing_of`) of `config`'s deployment on a device
    of `arch`, None where mono does not serve it, no build refused: ATOM's
    build plans of its HF text config, with `Deploy` filled as `_target` and
    `draft_runner.draft_plan` fill it from the loaded model."""
    if refusal(config, arch) is not None:
        return None
    target, deploy = _target(config)
    widths = range(1, target.max_rows + 1)
    summary = {
        "target": {
            "max_rows": target.max_rows,
            "verify_rows": deploy.num_speculative_tokens + 1,
            "mega_from": next((s for s in widths if target.experts_mega(s)), None),
            "tok_par_from": next((s for s in widths if target.tok_par(s)), None),
            "refused": [],
        },
        "draft": None,
        "poll_sleep_units": poll_sleep_units(config),
    }
    if _dspark(config):
        draft, most = _draft(config, deploy)
        summary["draft"] = {
            "max_requests": most,
            "block_rows": draft.block_rows,
            "refused": [],
        }
    return summary


def _draft(config, deploy):
    """ATOM's build plan of `config`'s DSpark draft on the target's `deploy`, filled as
    `draft_runner.draft_plan` fills it, and the most requests of a pass it serves: a
    draft caching its KV in fp8 is never routed (`MonoDraftModel.block_backbone`)."""
    from atom.models.deepseek_v41.mono import build_plan

    own = ("tp", "dp", "ep_on", "mega", "kv_fp8", "debug")
    deploy = build_plan.Deploy(**{field: getattr(deploy, field) for field in own})
    draft = build_plan.of_draft_config(config.hf_config, deploy)
    return draft, 0 if _draft_kv_fp8(config) else draft.max_rows // draft.block_rows


def keyed_entry(config) -> dict | None:
    """What keys a law where mono serves `config`'s deployment
    (`step_grid.keyed`): the poll spacing its kernels are built with, and what
    ATOM's plans read beyond the keyed engine config -- under TP, whether a
    token-parallel step's row gather has aiter's custom all-gather
    (``custom_all_gather``); a DSpark draft caching its KV in fp8, which mono
    never routes (``draft_kv_fp8``, where it does). The plans' widths follow
    from these, the engine config and ATOM's source, which the key holds too,
    so a key states no width and imports no kernel. ``hi`` where the hi
    monokernels serve it, and mono the decodes they do not. None where mono does
    not serve the deployment, or for a config that is not a whole V4.1 engine
    config (a test's); on the arch the config was resolved for (`arch_of`)."""
    if not _v41(config) or (why := refusal(config, arch_of(config))) not in (None, HI):
        return None
    from atom.utils import envs

    entry = {"poll_sleep_units": poll_sleep_units(config)}
    if _Folded(config).parallel_config.data_parallel_size <= 1:
        entry["custom_all_gather"] = bool(envs.ATOM_USE_CUSTOM_ALL_GATHER)
    if _dspark(config) and _draft_kv_fp8(config):
        entry["draft_kv_fp8"] = True
    if why == HI:
        entry["hi"] = True
    return entry


def k3_kernels(tree, found: list) -> list:
    """`found`, the walk of Kimi-K3's `tree`, with the kernel its mono decode runs
    each module in (`Module.mono`), as ATOM's refusal and binders place them;
    `found` itself where mono does not serve it, and the kernel unnamed where
    mono's kernels do not import, which the price then states.

    A KDA layer runs K1 and K2, a full-attention one K2 alone. Up to the folds'
    widths (`build_plan._fold_fields`) that K2 also runs the layer's V up and gate,
    and the K2 before it what precedes the attention. ATOM runs K's absorb in that
    one too; here it is in the layer's own K2, one module with the V up. The MLA
    decode kernels stay their own. Under decode context parallelism the binders
    refuse both folds, and K1 and K2 run without them."""
    from atom.config import get_current_atom_config
    from atom.models.kimi_k3.mono import config as mono_config
    from atom.mono.runtime.consensus import MonoUnsupported

    config = get_current_atom_config()
    with _deployed(config) as folded:
        if mono_config.config_refusal(folded) is not None:
            return found
    most = mono_config.MAX_ROWS
    try:
        from atom.models.kimi_k3.mono import build_plan, weights
        from atom.models.kimi_k3.mono.folds import MlaFolds
    except ImportError as error:
        return _unread("Kimi-K3", most, found, error)
    # The runner's own order (`K3MonoDecodeRunner`), its buffers on meta.
    folds = MlaFolds()
    folds.inner = getattr(tree, "language_model", tree).model
    folds.dims = mono_config.Dims(config.tensor_parallel_size)
    folds.rank, folds.max_rows, folds.device = 0, most, "meta"
    try:
        folds.plans = weights.bind_model(folds.inner, folds.dims, 0)
        folds._bind_mla_post()
        folds._bind_mla_prep()
    except MonoUnsupported:  # ATOM runs its own modules
        return found
    post, prep = {}, {}
    for c in folds._fold_constants(build_plan.k2_constants(folds.plans)):
        at = [(s, build_plan._fold_fields(c, s)) for s in range(1, most + 1)]
        post[c.layer_id] = max((s for s, f in at if f["mla_post"]), default=0)
        prep[c.layer_id + 1] = max((s for s, f in at if "mla_prep" in f), default=0)

    kernels = {}
    for n, plan in ((p.layer_id, p) for p in folds.plans):
        k2 = f"mono_k2.{n}"
        if plan.mono:
            kernels[n] = {K3_K2: ((most, k2),), "": ((most, f"mono_k1.{n}"),)}
        elif plan.ffn_only:
            up, seam = post[n], prep.get(n, 0)
            kernels[n] = {
                K3_K2: ((most, k2),),
                "self_attn.g_proj": ((up, k2),),
                # Its own launch writes bf16, which K2 reads.
                "self_attn.gate": ((up, k2), (most, f"mla_gate.{n}")),
                K3_PREP: ((seam, f"mono_k2.{n - 1}"),),
                # Past one fold's width alone, the other's half is one launch.
                "self_attn.kv_b_proj": (
                    (min(up, seam), k2),
                    (max(up, seam), f"mla_up.{n}"),
                ),
            }

    # Of a product padded for its own launch, the rows the kernel reads.
    rows = {
        "self_attn.in_proj": folds.dims.nproj,
        "self_attn.fused_qkv_a_proj": weights.mla.QKV_A,
    }

    def placed(m):
        if m.layer not in kernels or m.kind == "mla_attention":
            return m
        name = m.name.split(f"layers.{m.layer}.", 1)[1]
        at = (k for start, k in kernels[m.layer].items() if name.startswith(start))
        own = rows.get(name, 0)
        read = (own, *m.dims[1:]) if 0 < own < m.dims[0] else ()
        # One module that K2 runs on every step served.
        opens = m.layer == min(kernels) and name == "self_attn.o_proj"
        apart = (OPENS,) if opens else ()
        # `step_shape` refuses rows past the scheduled tokens.
        return replace(m, mono=next(at, ()), mono_dims=read, apart=apart, exact=True)

    return [placed(m) for m in found]


def v4_kernels(tree, drafted, found: list) -> list:
    """`found`, the walk of DeepSeek-V4's `tree`, with the kernel its mono decode
    runs each module in, on the steps its profile serves; `found` itself where
    ATOM's own modules serve it. The drafter's passes are never mono's.

    A layer runs as one kernel at one row, else as its attention and its MoE. Each
    rank's kernels fold every column of the streams, and its experts hold no padding,
    so a module reads there what its own launch does."""
    from atom.config import get_current_atom_config
    from atom.models.deepseek_v4.mono import profile as profiles
    from atom.models.deepseek_v4.mono.build import launch_plan
    from atom.utils import envs

    config = get_current_atom_config()
    profile = profiles.select_profile(config, drafted)
    if (
        not envs.ATOM_MONO_ENABLE
        or profiles.deployment_refusal(config, profile, model_args=tree.args)
        or not _v4_binds(tree)
    ):
        return found
    query, widths = profile.tokens_per_seq, profile.auto_request_widths
    ran = widths  # the requests of the steps it serves
    if config.compilation_config.cudagraph_mode.decode_mode().name == "FULL":
        ladder = {n for n in config.capture_sizes if n <= config.max_num_seqs}
        served = profile.capture_request_widths(n for n in widths if n in ladder)
        # In a wider graph the plain profile launches the step's own rows, and the
        # drafted one refuses the step.
        own = profile is profiles.ORDINARY_PROFILE
        ran = range(1, max(served, default=0) + 1) if own else sorted(served)
    steps = tuple((n, query) for n in ran)
    halves = [(n * query, launch_plan(n * query)["launch_shape"] == "two") for n in ran]
    seams = set()  # layers whose first `mhc`, the attention's, is placed

    def placed(m):
        if m.layer < 0:
            return m
        if m.name.endswith(".index_lists"):  # its metadata's launch, in their place
            mono = tuple((n, m.kind) for n, _ in halves)
            return replace(m, mono=mono, steps=steps, live=True, apart=(OPENS,))
        name = m.name.partition(f"layers.{m.layer}.")[2]
        moe = name.startswith("ffn.") or m.kind == "mhc" and m.layer in seams
        if m.kind == "mhc":
            seams.add(m.layer)
        half = f"mono_k2.{m.layer}" if moe else f"mono_k1.{m.layer}"
        mono = tuple((n, half if two else f"mono_layer.{m.layer}") for n, two in halves)
        return replace(m, mono=mono, steps=steps, live=True)

    return [placed(m) for m in found]


def _v4_binds(tree) -> bool:
    """Whether `V4MonoDecodeRunner.from_model` binds `tree`: the refusals of
    `weights.bind_layer` that a tree without weights can meet."""
    import torch
    from aiter.fused_moe import resolve_activation_dtype
    from aiter.ops.flydsl.moe_common import GateMode

    from atom.models import deepseek_v4
    from atom.models.deepseek_v4.mono.config import V4Config

    args, own, tp = tree.args, V4Config(), 8
    same = {
        "dim": own.hidden,
        "n_heads": own.heads * tp,
        "head_dim": own.head_dim,
        "rope_head_dim": own.rope_dim,
        "q_lora_rank": own.q_lora,
        "o_lora_rank": own.o_lora,
        "o_groups": own.o_groups * tp,
        "window_size": own.window,
        "moe_inter_dim": own.inter * tp,
        "n_routed_experts": own.n_experts,
        "n_activated_experts": own.top_k,
        "route_scale": own.route_scale,
        "swiglu_limit": own.swiglu_limit,
        "index_n_heads": own.index_heads,
        "index_head_dim": own.index_head_dim,
        "index_topk": own.index_topk,
        "hc_mult": own.hc_mult,
        "hc_sinkhorn_iters": own.hc_sinkhorn_iters,
        "hc_eps": own.hc_eps,
        "norm_eps": own.eps,
    }

    def binds(block) -> bool:
        attn, shared, experts = block.attn, block.ffn.shared_experts, block.ffn.experts
        if shared is None or block.ffn._fuse_shared_into_routed:
            return False
        method = experts.quant_method
        blocks = [attn.wqkv_a, attn.wq_b, attn.wo_b, shared.gate_up_proj, shared.w2]
        if attn.indexer is not None and not attn.skip_topk:
            blocks.append(attn.indexer.wq_b)
        return (
            attn._is_gfx950
            and attn._wo_a_mxscale
            and attn.q_norm.use_fused_quant
            and attn.q_norm._aiter_e8m0_scale
            and all(m.blockscale_e8m0_scale for m in blocks)
            and not shared.use_fused_clamp_act_mul
            and getattr(method, "is_guinterleave", False)
            and not getattr(method, "use_triton", False)
            and not getattr(method, "use_triton_ep", False)
            and resolve_activation_dtype(
                method.quant_type,
                experts.w13_weight.dtype,
                activation=experts.activation,
                gate_mode=GateMode.INTERLEAVE,
                M=1,
                hidden_dtype=torch.bfloat16,
                gfx="gfx950",
            )
            == torch.float8_e4m3fn
        )

    return (
        not deepseek_v4._V4_USE_REF_QUANT
        and len(tree.model.layers) == 61
        and all(getattr(args, name) == value for name, value in same.items())
        and all(map(binds, tree.model.layers))
    )


def _unread(model: str, most: int, found: list, error, **steps) -> list:
    """`found` with its layers' kernels unnamed, which do not import."""
    logger.warning(
        "%s mono decodes are priced module by module: its kernels do not "
        "import here (%s)",
        model,
        error,
    )
    mark = {"mono": ((most, ""),), **steps}
    return [m if m.layer < 0 else replace(m, **mark) for m in found]


#: What runs each module of a V4.1 layer, by the start of its name, the first that
#: fits: K1, K2 or a launch apart (`v41_kernels`).
V41_PARTS = (
    ("engram.", "engram"),
    ("attn.compressor.", "compress"),
    ("attn.indexer.", "k1"),
    ("attn.indexer", "compress"),  # the index rows of the compressed entries
    ("attn.wo_", "k2"),
    ("attn.", "k1"),
    ("ffn.", "moe"),
    ("streams", "streams"),
    ("tap", "k1"),
    ("", "k2"),  # its attention and its seam
)
#: What one launch runs after the draft's last stage, two of them that stage's own.
V41_DRAFT_HEAD = ("head", "markov", "norm", "confidence_head")
#: What ATOM's own modules launch before the draft's block, and its kernels do without.
V41_DRAFT_READS = ("windows", "lists", "src_lists")
#: The launch that opens a step or a draft pass Mono serves, which every kernel of it waits
#: on: a fence and the words no epoch frees, or Qwen3.8's metadata, a floor's worth.
OPENS = Module("", "launch")


def v41_kernels(tree, drafted, found: list, rest=False) -> list:
    """`found`, the walk of DeepSeek-V4.1's `tree` and its drafter, with the kernel its
    mono decode runs each module in at each row count, as ATOM's plan and runner place
    them, and the `dims` it runs it at; `found` itself where ATOM's own modules serve it.

    A layer runs as one kernel, or as K1 and K2 where its compressor or its scorer is
    launched apart, and consecutive layers of one build as one run kernel. A rank's
    kernels read no pad column of the MoE, compute its share of the shared expert on
    every row of a DP group, and fold the streams' columns it owns: where the rows are
    split instead, that is its rows' share, and the step's price a lower bound. The
    Engram's projection, launched apart or in an earlier layer's kernel, is a kernel of
    its own on the rank's columns.

    A DSpark block's stages run as the target's layers do, each launched alone, and what
    follows them in one launch where the block is greedy, as every one is taken to be
    but under `ATOM_SPEC_LOSSLESS_SAMPLING`, whose sampled block launches it apart, a
    sharded one after a gather of its columns. A block's first state is a launch of its
    own, which writes one stream a row where it reads the peers' embedding shards.
    The write of the draft's KV after a target's step it serves runs in one launch where
    `MonoDraftContext` takes the draft and the windows are fp8. The columns each rank
    then gathers from the others are left out, a lower bound.

    Where the hi monokernels serve the deployment, `_v41_hi` places the verifies they
    run, and `Module.other` holds a target's module as ATOM's own plan places it on the
    `rest` of the decodes. The draft's passes stay hi's after those too. The launch
    that opens a verify stands beside its embedding. The hi
    kernels run a shorter last verify whole (`Module.full`), masking only its pad rows'
    KV writes, which the price counts all the same; a shorter one before it ATOM refuses
    (`check_batch_layout`)."""
    from atom.config import get_current_atom_config
    from atom.models.deepseek_v41.mono.config import MAX_ROWS, STANDALONE_DPA
    from atom.mono.runtime.consensus import MonoUnsupported

    config, steps = get_current_atom_config(), ANY
    opened = functools.partial(_v41_metadata, found, tree, config)
    if (why := refusal(config, arch_of(config))) not in (None, HI):
        wider = refusal(config, arch_of(config), supported_dpa=STANDALONE_DPA)
        return found if wider else opened()  # its indexer alone is Mono's
    hi = why == HI and not rest
    if any(m.kind == UNCLASSIFIED for m in found):  # no step of it is priced
        return found
    try:
        from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
        from atom.models.deepseek_v41.mono import dispatch, runner, weights
        from atom.models.deepseek_v41.mono.kernels.dims import Dims
    except ImportError as error:
        return _unread("DeepSeek-V4.1", MAX_ROWS, found, error, steps=ANY)
    plan, deploy = _target(config)
    # A hi deployment has none, so leaves it no width (`HiDecodeModel`).
    standalone = not rest and dispatch._standalone_indexer(config, plan.dp)
    model = SimpleNamespace(_plan=plan, _standalone_indexer=standalone)
    served = functools.partial(dispatch.MonoDecodeModel.layer_rows_supported, model)
    widest = sum(map(served, range(1, plan.max_rows + 1)))
    try:  # as `V41MonoDecodeRunner._bind`
        runner.refuse_mixed_moe(tree.layers)
        weights.refuse_unsorted_experts(tree.config.n_routed_experts)
        weights.bind_model(tree, Dims(plan.tp, plan.ep), plan.moe_tp)
    except MonoUnsupported:  # ATOM runs its own modules, its indexer past those rows
        return opened(widest, rest, runs=False)
    # `compress_launch` writes this index alone; the model's compressor any other.
    launched = deploy.index_layout == FP4_MFMA
    spans = SimpleNamespace(plan=plan, _run_spans={})
    kernels = collections.defaultdict(list)
    with patch.object(runner, "logger"):  # it logs each width's runs
        for s in () if hi else range(1, widest + 1):
            keys, posts = plan.layer_keys(s), plan.stage_post_keys(s)
            layers = tree.topology, tree.layers, plan.layers, tree.layers, keys, posts
            runs = runner.V41MonoDecodeRunner._runs(spans, s, list(zip(*layers)))
            first = {n: at for at, k in runs.items() for n in range(at, at + k)}
            for n in range(len(plan.layers)):
                runs_in = _v41_layer(plan, s, n, first.get(n, n), launched)
                for part, kernel in runs_in.items():
                    kernels[n, part].append(kernel)
    draft = drafted if _dspark(config) else None
    context = draft and deploy.kv_fp8 and plan.draft_ctx_key(1) is not None
    context = context and runner.MonoDraftContext._refusal(draft) is None
    if hi:
        draft, sliced, split, steps = _v41_hi(tree, config, deploy, draft, kernels)
        context = draft
    else:
        draft = draft and _v41_draft(config, deploy, draft, kernels)
        split = functools.partial(_v41_split, plan)
        found = opened(widest, rest)
    seams = set()  # layers whose first `mhc`, the attention's, is placed

    def placed(m):
        # The last layer's kernel collapses the streams, numbered one past it.
        layer, built, rows, d = min(m.layer, len(tree.layers) - 1), plan, 1, m.dims
        if context and m.draft == CONTEXT:
            mono = ((len(kernels[0, "k1"]), "mono_context"),)
            own = (d[0] // plan.tp, d[1]) if m.name.endswith("main_proj") else ()
            return replace(m, mono=mono, steps=steps, mono_dims=own)
        if hi and m.kind in ("embedding", "accept") and not m.draft:
            most = steps[-1][0] * steps[-1][1]
            # `HiLayers.begin_step`, and `PostVerify.launch` in the place of the accept's.
            apart = (m, OPENS) if m.kind == "embedding" else (OPENS,)
            mono = ((most, m.kind),)
            return replace(m, mono=mono, steps=steps, apart=apart, full=True)
        if m.kind == "replay_launch":  # a prefill's alone
            return m
        verify = hi and m.name in ("norm", "head")
        if m.draft < 0 or (draft is None if m.draft else m.layer < 0 and not verify):
            return m
        name = m.name.partition(f"layers.{layer}.")[2]
        if m.draft:
            built, rows = draft, m.draft
            name = m.name.removeprefix("drafter.").removeprefix("mtp.")
            layer, _, name = name.partition(".")
        dims, dp, share = built.moe_dims, built.dp, built.moe_dims.sh_inter
        sharded = any(map(built.shard, range(1, built.max_rows + 1)))
        if hi:
            sharded = sliced and not m.draft
        part = next(part for start, part in V41_PARTS if name.startswith(start))
        shares = ()
        if name == "attn" and d[8:] and d[5]:
            shares = split(d[3], d[7])
        own = {
            "attn.index_lists": (0,),  # K1 writes none, and K2 reads none
            "attn": d[:8] + (shares and (0, plan.tp, shares)) if d[8:] else (),
            "ffn.shared_experts": (share * dp,),
            "ffn.shared_experts.gate_up_proj": (2 * share, *d[1:2], dp),
            "ffn.shared_experts.w2": (*d[:1], share, dp),
        }.get(name, ())
        if m.draft and (name or layer).startswith(V41_DRAFT_HEAD):
            layer, part, own = -1, "head", (*d, 1) if m.kind == "markov" else ()
            if hi and name.startswith("confidence_head"):  # its head runs none
                own = (0, *d[1:])
        elif verify:  # it picks its ids inside, and gathers no logits
            part, own = "verify", (*d, 1, 0) if m.kind == "lm_head" else ()
        elif m.draft and layer in ("state", "streams"):
            layer, part = -1, layer
        elif m.draft and layer in V41_DRAFT_READS:  # its kernels read the pool
            layer, part, own = "0", "k1", (0, 0)
        elif m.kind == "mhc":
            part = "k2" if layer in seams else "k1"
            seams.add(layer)
            own = (d[0], d[1] // built.tp) if sharded else ()
            last = not (hi or m.draft) and layer == len(plan.layers) - 1
            if part == "k2" and last:
                m = replace(m, apart=_v41_beside(plan, deploy, d[1], context))
        elif part == "engram":
            own = d[0] // plan.tp, d[1]
        elif name == "ffn.experts":
            held = d[8] * dims.inter_real // d[3]
            own = (*d[:3], dims.inter_real, *d[4:8], held, *d[9:])
        at = kernels[layer, part]
        ends = [s for s in range(1, len(at) + 1) if at[s - 1 : s] != at[s : s + 1]]
        if not any(at):
            return m
        mono = tuple((s * rows, at[s - 1]) for s in ends)
        if m.draft and part == "streams":
            # The head gathers the columns it reads.
            left = tuple((n, None if k == "mono_head" else k) for n, k in mono)
            columns = {"gathers": True, "ranks": built.tp, "fused": True}
            gather = Module("", "norm", d[1:], mono=left, draft=m.draft, **columns)
            m = replace(m, apart=(gather,))
        if m.draft and part == "state":
            # As `V41MonoDecodeRunner._bind_embedding` binds the peers' shards.
            peers = built.tp > 1 and built.dp == 1
            opening = replace(m, dims=(d[0], rows * d[0], 1)) if peers else m
            # Of an int64 anchor, each row's position, ring row and key range: 28 bytes.
            meta = Module("", "hc_mix", (4, 14 * rows, 1), draft=m.draft)
            m = replace(m, apart=(opening, replace(OPENS, draft=m.draft), meta))
        return replace(
            m,
            mono=mono,
            steps=() if m.draft else steps,
            mono_dims=() if own == d else own,
        )

    if not hi:
        return [placed(m) for m in found]
    others = v41_kernels(tree, None, found, rest=True)
    return [
        replace(m, other=other) if other.mono and not m.draft else m
        for m, other in zip(map(placed, found), others)
    ]


def _v41_hi(tree, config, deploy, drafted, kernels) -> tuple:
    """What ATOM's hi monokernels run a verify's modules in, put into `kernels`: a launch
    a layer, one for both Engrams' projections and one for the norm and the head, and
    for a `drafted` pass one a stage and one for its head; the launch that builds its
    first state stays apart. With the build plan of that draft, whether a rank folds
    the streams' columns it owns alone at any width, as it is then taken to at each, a
    lower bound, what splits a layer's index keys over the ranks, as `_v41_split`, and
    the `Module.steps` they serve."""
    from atom.models.deepseek_v41.mono import hi_compose, hi_gate, hi_plan
    from atom.models.deepseek_v41.mono.hi.v41 import recipe, schedules

    widths, runs = hi_compose.ROWS, {}
    engrams = tree.config.engram_layer_ids
    for p in hi_plan.plan_layers(tree.topology, engrams, engram_on=True):
        one = dict.fromkeys(("k1", "k2", "compress", "moe"), f"mono_layer.{p.layer_id}")
        runs[p.layer_id] = one | {"engram": "mono_engram"} if p.hi else {}
    runs[p.layer_id]["streams"] = "mono_head"
    runs[-1] = {"verify": "mono_head"}
    for n, at in runs.items():
        kernels |= {(n, part): [name] * widths[-1] for part, name in at.items()}
    draft, most = _draft(config, deploy) if drafted else (None, 0)
    if most:
        for n in range(len(draft.layers)):
            for part in ("k1", "k2", "moe"):
                kernels[f"{n}", part] = [f"mono_layer.mtp.{n}"] * len(widths)
        for part in ("streams", "head"):
            kernels[-1, part] = ["mono_head"] * len(widths)
    columns = "sharded" in {recipe.residual_layout(deploy.tp, rows=s) for s in widths}
    knobs = schedules.knobs(schedules.KV1, widths[0], tokens=hi_gate.MAX_CTX)
    steps = tuple((rows // hi_compose.REQ_ROWS, hi_compose.REQ_ROWS) for rows in widths)

    def split(ratio, cap):
        return () if cap else ((knobs["IDX_PCAP"] // ratio,),) * widths[-1]

    return draft, columns, split, steps


def _v41_split(plan, ratio: int, cap: int) -> tuple:
    """By a step's rows, the counts of a request's index keys past which `plan`'s ranks
    start to split them, or stop, at a layer of `ratio` (`dsa_indexer.plan.row_shares`),
    none at one that scores `cap` candidates; None where they split its rows instead
    (`index_score._own_rows`); () where they split nothing."""
    from atom.mono.dsa_indexer import plan as index

    keys, edges = np.arange(plan.index_bound_max // ratio + 2), []
    splits = not cap and index.splits(plan.tp, ratio)
    steps = np.arange(1, plan.max_rows + 1)[:, None]  # one tree walk for them all
    gains = (keys > index.SPLIT_FROM) & index.split_gains(keys, plan.tp, steps)
    for s, split in enumerate(gains, 1):
        split = split & (splits and plan.post_key(s).index_split)
        cuts = tuple(np.flatnonzero(np.diff(split)).tolist())
        edges.append(None if plan.tok_par(s) else cuts)
    return tuple(edges) if any(e != () for e in edges) else ()


def _v41_metadata(found, tree, config, layers=0, rest=False, runs=True) -> list:
    """`found` with the launch that writes a decode's metadata (`write_step_meta`) beside
    the target's embedding: on the steps of up to `layers` rows, whose layers are Mono's
    where it `runs` them, and past those on the steps whose indexer alone is, which `rest`,
    the steps hi leaves, has not.

    The indexer serves the row counts it built before the first step
    (`MonoIndexer._precompile`), any where it built none: of a step padded to a capture
    size, or of its own rows where another rank prefills (`ForwardMode.decide`).

    It reads a row's position and request, and writes its ring row and key range, and
    each walk plan's 256 tasks, one plan a compression ratio whose full layers score an
    fp4 index. The words of a row's share are left out, a lower bound, and so is the
    launch that writes the rows the indexer pads a step with."""
    from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
    from atom.models.deepseek_v41.mono.config import indexer_enabled
    from atom.models.deepseek_v41.mono.indexer_dispatch import graph_widths
    from atom.models.deepseek_v41.mono.indexer_plan import key_plan
    from atom.mono.dsa_indexer.plan import WALK_ROWS
    from atom.mono.plan.execution import BLOCKS
    from atom.mono.runtime.deployment import dp_attention_ranks
    from compass.engines.atom.runner.overrides import schedulable_ladder

    fp4, dp = config.index_cache_dtype == "fp4", dp_attention_ranks(_Folded(config))
    mfma = fp4 and config.index_cache_layout == FP4_MFMA
    alone = not rest and indexer_enabled(mfma, dp_ranks=dp if dp > 1 else 0)
    ran = layers * runs
    if not (ran or alone):
        return found
    scored = {
        spec.ratio
        for spec, block in zip(tree.topology, tree.layers)
        if block.attn.indexer is not None and spec.candidate_source is None
    }
    meta = Module("", "launch", (6, 10, 2048 * len(scored) * fp4))
    steps, most = set(), 0
    if alone:
        plan = key_plan(tree, config.max_model_len, config.tensor_parallel_size, dp)
        most, sizes = plan.rows, schedulable_ladder(config)
        widths = [w for w in graph_widths(config) if layers < w <= most]
        built = set(map(plan.width, widths)) or set(map(plan.width, range(most + 1)))
        spec = config.speculative_config
        longest = 1 + (spec.num_speculative_tokens or 0 if spec else 0)
        for n, q in itertools.product(range(1, most + 1), range(1, longest + 1)):
            bs = next((s for s in sizes if s >= n), n)
            fits = bs * -(-q // WALK_ROWS) < BLOCKS  # `pieces_fit`
            if fits and layers < bs * q <= most and plan.width(bs * q) in built:
                # A batch of unlike verifies runs at its longest.
                steps |= {(n, q), (bs * q, 0)}
        if dp > 1:  # no layer of Mono's runs beside a rank that prefills
            own = (rows for rows in range(1, most + 1) if plan.width(rows) in built)
            steps |= {(rows,) for rows in own}

    def opens(m):
        apart = {"apart": (m, meta)}
        own = replace(m, mono=((ran, m.kind),), steps=ANY, **apart) if ran else None
        if not steps:
            return own or m
        return replace(
            m, mono=((most, m.kind),), steps=tuple(sorted(steps)), other=own, **apart
        )

    return [opens(m) if m.kind == "embedding" and not m.draft else m for m in found]


def _v41_beside(plan, deploy, hidden: int, context) -> tuple:
    """What `plan`'s runner launches beside its layers' kernels, by the rows it does at.
    Before them, its opening launch.

    After them, the gather of every row of a token-parallel step, the DSpark taps' with
    it, or of every column of a sharded one, whose taps the kernels push. The first are
    stacked before their gather, but not a hidden state that goes alone, and copied out
    of it one by one; the taps pushed are landed by a launch of their own, but where one
    launch writes the draft's context from them, as it does into fp8 windows alone
    (`V41MonoDecodeRunner.write_context`)."""

    def launch(runs, kind, *dims, **group):
        at = [(s, "gather" if runs(s) else None) for s in range(1, plan.max_rows + 1)]
        return Module("", kind, dims, mono=tuple(at), steps=ANY, **group)

    def copy(runs, width):
        return launch(runs, "hc_mix", width, width)

    taps, group = len(deploy.aux_ids), {"ranks": plan.tp, "fused": True}
    held = (1 + taps) * hidden
    rows = launch(plan.tok_par, "norm", held, gathers=True, **group)
    columns = launch(plan.shard, "norm", hidden, gathers=True, **group)
    copies = [copy(plan.tok_par, held // plan.tp)] if taps else []
    copies += [copy(plan.tok_par, hidden)] * (1 + taps)
    if taps and not context:
        copies.append(copy(plan.pushes_taps, taps * hidden))
    return OPENS, rows, columns, *copies


def _v41_layer(plan, s, n, first, launched=False, mark="") -> dict:
    """The kernel each part of `plan`'s layer `n`, in the run of layer `first`, runs in
    at `s` rows; `launched` where its compressor has a kernel."""
    shape, key = plan.layers[n], plan.layer_keys(s)[n]
    k1, k2, pack = f"mono_k1.{mark}{n}", f"mono_k2.{mark}{n}", None
    if shape.compress_ratio and launched:
        pack = f"mono_compress.{mark}{n}"
    if plan.fuses(s, shape, key) and (pack or not shape.compresses):
        k1 = k2 = pack = f"mono_layer.{mark}{first}"
    moe = None if plan.experts_mega(s) else k2
    engram = f"mono_engram.{mark}{n}" if plan.shard(s) else None
    parts = {"k1": k1, "k2": k2, "compress": pack, "moe": moe, "engram": engram}
    # The gather of a sharded step's columns reduces the streams it reads.
    return parts | {"streams": k2 if plan.shard(s) else None}


def _v41_draft(config, deploy, drafted, kernels):
    """The build plan of `config`'s DSpark draft, its kernels by a pass's requests put
    into `kernels`; None where ATOM's own modules run every pass."""
    from atom.models.deepseek_v41.mono import runner, weights
    from atom.models.deepseek_v41.mono.kernels.dims import Dims
    from atom.mono.runtime.consensus import MonoUnsupported

    plan, most = _draft(config, deploy)
    held = copy.copy(drafted.config)
    held.n_routed_experts = held.dspark_n_routed_experts
    held.num_experts_per_tok = held.dspark_num_experts_per_tok
    try:  # as `DraftMonoRunner._bind_draft`
        runner.refuse_mixed_moe(drafted.mtp)
        weights.refuse_unsorted_experts(held.n_routed_experts)
        for block in drafted.mtp:
            weights.bind_layer(block, held, Dims(plan.tp, plan.ep), plan.moe_tp)
    except MonoUnsupported:
        return None
    greedy = drafted.mtp[-1].markov_head.fused_sample
    greedy = greedy and not ratio_rule(config)
    for rows in range(plan.block_rows, most * plan.block_rows + 1, plan.block_rows):
        for n in range(len(plan.layers)):
            for part, kernel in _v41_layer(plan, rows, n, n, mark="mtp.").items():
                kernels[f"{n}", part].append(kernel)
        head = "mono_head" if greedy and plan.draft_head_key(rows) else None
        kernels[-1, "head"].append(head)
        # The last stage's reduction, as its layer's above has it, but in the head.
        kernels[-1, "streams"].append(head or kernels[f"{n}", "streams"][-1])
        kernels[-1, "state"].append("hc_mix")
    return plan


def m3_kernels(tree, found: list) -> list:
    """`found`, the walk of MiniMax-M3's or M3.1's `tree`, with the kernel its mono
    decode runs each module in, as ATOM's refusal and binders place them, and the
    `dims` it runs it at; `found` itself where ATOM's own modules serve it.

    A sparse layer is one kernel. A dense one is a kernel before its attention, that
    attention's own launch and a kernel after it, but M3.1's first layers keep their
    modules' launches. Under indexer context parallelism a kernel projects the other
    ranks' index queries for a long request alone: left out, a lower bound."""
    from atom.config import get_current_atom_config
    from atom.distributed.indexer_cp import indexer_cp_enabled
    from atom.models.minimax_m3.mono import config as sizes
    from atom.models.minimax_m3.mono import dispatch, runner, weights
    from atom.mono.runtime.consensus import MonoUnsupported
    from atom.utils import envs

    with _deployed(get_current_atom_config()) as config:
        if not envs.ATOM_MONO_ENABLE or dispatch._config_refusal(config) is not None:
            return found
    layers, first = getattr(tree, "language_model", tree).model.layers, runner.N_DENSE
    heads = sizes.IndexHeads(sizes.TP) if indexer_cp_enabled() else sizes.ONE_INDEX_HEAD
    try:  # as `MonoDecodeRunner._bind`
        split = runner.dense_prefix_mono(layers)
        bound = {}
        for n in range(first, len(layers)):
            with _m3_caches(layers[n].self_attn.attn.impl):
                bound[n] = weights.SparseMoeLayer.from_layer(layers[n], n, heads)
        for n in range(first if split else 0):
            weights.DenseLayer.from_layer(layers[n], n)
    except MonoUnsupported:  # ATOM runs its own modules
        return found
    alike = {(b.attn_mxfp8, b.fused_shared) for b in bound.values()}
    one, most = bound[first], dispatch.MONO_MAX_ROWS
    impl = one.attn_impl
    if (
        len(alike) > 1
        or not one.index_topk
        or (one.attn_mxfp8 and split)
        or (impl.kv_cache_dtype == "nvfp4" and heads.count > 1)
    ):
        return found

    def placed(m):
        name, own = m.name.partition(f"layers.{m.layer}.")[2], ()
        if m.draft or m.passes:
            return m
        if m.kind == "norm" and m.layer < 0 and m.fused:  # the model's final norm
            alone = replace(m, ranks=1, fused=False)
            return replace(m, mono=((most, m.kind),), apart=(alone, OPENS))
        if m.layer < (0 if split else first):
            return m
        if (layer := bound.get(m.layer)) is None:
            if name == "self_attn.attn":
                return m
            before = name == "input_layernorm" or name.startswith("self_attn.")
            half = "pre" if before and name != "self_attn.o_proj" else "post"
            return replace(m, mono=((most, f"mono_{half}.{m.layer}"),))
        if name == "self_attn.qkv_proj":  # a reused selection's rows: q, k and v
            q_k_v = (sizes.LOCAL_Q_HEADS + 2) * sizes.HEAD_DIM
            own = (sizes.qkv_rows(1) if layer.index_topk else q_k_v, *m.dims[1:])
        elif name == "self_attn.attn" and layer.index_topk:
            kept = impl.local_blocks, sizes.LONG_FROM_BLOCKS
            own = (*m.dims[:7], heads.count, *kept)
        elif name == "input_layernorm" and m.layer == first and not split:
            # `MonoDecodeRunner.run_dense` sums the last dense output, then copies it.
            summed = replace(m, dims=m.dims[:1], residual=0)
            apart = summed, replace(summed, ranks=1, fused=False)
            m = replace(m, again=m.dims, apart=apart)
        own = () if own == m.dims else own
        return replace(m, mono=((most, f"mono_layer.{m.layer}"),), mono_dims=own)

    return [placed(m) for m in found]


def under_pool(config, found: list, blocks: int) -> list:
    """`found`, a placed walk, as ATOM runs it on a KV pool of `blocks`: every module
    alone where MiniMax-M3's `MonoDecodeRunner._bind` refuses the pool, else itself."""
    from compass.engines.atom.features import architecture

    if not (architecture(config) or "").startswith("MiniMaxM3Sparse"):
        return found
    from atom.model_ops.minimax_m3.nvfp4_pages import kv_page_bytes
    from atom.models.minimax_m3.mono import config as sizes

    # In nvfp4 K and V share a page, in fp8 each has a pool of its own.
    nvfp4 = config.kv_cache_dtype == "nvfp4"
    page = kv_page_bytes(1) if nvfp4 else sizes.HEAD_DIM * sizes.SPARSE_BLOCK
    if blocks * page <= 1 << 32:
        return found
    return [replace(m, **UNPLACED) for m in found]


def _m3_caches(impl):
    """A sparse layer's `impl` with the caches a runner allocates it, on meta here."""
    import torch
    from aiter import dtypes

    from atom.model_ops.minimax_m3.nvfp4_pages import INDEX_PAGE_BYTES

    nvfp4 = impl.kv_cache_dtype == "nvfp4"
    dtype, width = (torch.uint8, INDEX_PAGE_BYTES) if nvfp4 else (dtypes.fp8, 1)
    scale = torch.empty(1, dtype=torch.float32, device="meta")
    cache = torch.empty(1, width, dtype=dtype, device="meta")
    held = {"index_cache": cache, "nvfp4_k_scale": scale, "nvfp4_v_scale": scale}
    return patch.multiple(impl, create=True, **held)


def mono_layers(tree, drafted, found: list) -> list:
    """`found`, the walk of `tree` and its drafter, with the kernel each module of
    a layer mono runs as one runs in, and on which decodes (`MONO_LAYERS`)."""
    from atom.config import get_current_atom_config
    from atom.mono.runtime.consensus import MonoUnsupported

    if type(tree).__name__ == "DeepseekV4ForCausalLM":
        laid = any(m.layer >= 0 for m in found)
        return v4_kernels(tree, drafted, found) if laid else found
    if type(tree).__name__ == "DeepseekV41RuntimeModel":
        return v41_kernels(tree, drafted, found)
    if type(tree).__name__.startswith("MiniMaxM3Sparse"):
        return m3_kernels(tree, found)
    if (read := MONO_LAYERS.get(type(tree).__name__)) is None:
        return found
    with _deployed(get_current_atom_config()) as config:
        try:
            layers = read(tree, drafted, config)
        except (MonoUnsupported, ValueError):  # ATOM runs its own modules
            layers = {}
        if read is _glm52:
            found = _dsa_opening(tree, config, found)

    first = min(layers, default=None)

    def placed(m):
        steps, apart, marks = layers.get((m.layer, bool(m.passes)), ((), (), {}))
        summed = m.kind == "norm" and m.fused
        final = summed and layers and m.layer < 0 and not m.passes
        if final:  # on what the last layer's kernel has summed
            steps = layers[first][0]
            marks = {"": {"apart": (replace(m, ranks=1, fused=False, residual=0),)}}
        name = "" if final or not steps else m.name.split(f"layers.{m.layer}.", 1)[1]
        if not steps or name.startswith(apart):
            return m
        most = max(requests * query for requests, query in steps)
        mark = next((mark for at, mark in marks.items() if name.startswith(at)), {})
        if name == "input_layernorm" and summed:
            alone = ()
            if m.layer == first[0]:  # its input summed, then the residual added
                add = Module("", "hc_mix", (2 * m.dims[0], m.dims[0]))
                alone = replace(m, dims=m.dims[:1], residual=0), add
            alone += (replace(m, ranks=1, fused=False, residual=0),) if mark else ()
            mark = {"again": m.dims[:1], "apart": alone} if alone else mark
        mono = ((most, m.kind if final else f"mono_layer.{m.layer}"),)
        return replace(m, mono=mono, steps=steps, **mark)

    return [placed(m) for m in found]


def _dsa_opening(tree, config, found: list) -> list:
    """`found` with the launch, a fence or a reset, that opens a decode whose indexers
    run in the kernel models share (`IndexerRunner.serving`), beside its embedding."""
    from atom.mono.dsa_indexer import dispatch

    if dispatch.config_refusal(config) is not None:
        return found
    try:
        from atom.mono.dsa_indexer import bind
    except ImportError:  # ATOM keeps the indexers' own modules
        return found
    held, tp = bind.indexer_modules(tree.model), config.tensor_parallel_size
    with patch.object(bind, "_takes_weight_updates", lambda c: False):
        if bind._static_refusal(config, tp, 0, held):
            return found
    shape = bind.shape_of(next(iter(held.values())), config.kv_cache_block_size)
    whole, spec = config.decode_context_parallel_size == 1, config.speculative_config
    ix = bind.IndexerBinding(held, shape, tp, config.max_model_len, whole)
    query = 1 + (0 if spec is None else int(spec.num_speculative_tokens))
    steps = tuple(
        (n, q)
        for q in range(1, query + 1)
        for n in range(1, config.max_num_seqs + 1)
        if not bind.kix.unfit(ix.key(n * q, q))
    )
    most = max((n * q for n, q in steps), default=0)
    return [
        (
            replace(m, mono=((most, m.kind),), steps=steps, apart=(m, OPENS))
            if steps and m.kind == "embedding" and not (m.draft or m.passes)
            else m
        )
        for m in found
    ]


def _glm52(tree, _, config) -> dict:
    """GLM-5.2's MoE layers, none of the drafter's. One that selects its own top k
    runs its indexer in its kernel, or before it (`Glm52MonoRunner._refresh_indexer`),
    after the modules that feed it, which its kernel then runs again."""
    from atom.models.glm52.mono import config as mono_config
    from atom.models.glm52.mono import dispatch, runner, weights
    from atom.mono.runtime.consensus import MonoUnsupported

    if mono_config.config_refusal(config) or dispatch._layout_refusal(tree.model):
        return {}
    mono = runner.Glm52MonoRunner(tree, config)
    layers, tp = mono.layers(), config.tensor_parallel_size
    selects = [layer for layer in layers if runner._is_full_indexer_layer(layer)]

    def mapped(layers, **indexer):  # as `Glm52MonoRunner._build` maps them
        form = weights.attention_format(layers[0])
        for layer in layers:
            weights.layer_weights(layer, 0, tp, attention=form, **indexer)
        return form

    if mapped(layers) is weights.AttentionWeight.FP8_PTPC and mono._fused_indexer_on:
        with contextlib.suppress(MonoUnsupported, ValueError):
            mapped(selects, with_indexer=True)
            selects = []
    steps = tuple((n, mono._query_length) for n in mono_config.AGENTX_BATCHES)
    cfg = weights.glm5_tp_config(tp)
    # Of the QKV product the kernel reads its own rows, no padding, no indexer's.
    qkv, rows = "self_attn.fused_qkv_a_proj", (cfg.qkv_a_rows, cfg.hidden)
    again = {
        "input_layernorm": {"again": (cfg.hidden,)},
        qkv: {"again": rows},
        "self_attn.q_a_layernorm": {"again": (cfg.q_lora,)},
    }
    # The kernel holds the index K rows of this bf16 weight in fp8 (`indexer_weights`).
    index = {"self_attn.indexer.wk_weights_proj": {"mono_fp8": weights.INDEX_DIM}}
    plain = steps, (), {qkv: {"mono_dims": rows}, **index}
    selecting = steps, ("self_attn.indexer",), again
    return {
        (layer.layer_idx, False): selecting if layer in selects else plain
        for layer in layers
    }


def _qwen38(tree, drafted, config) -> dict:
    """Qwen3.8's layers but the PLE block before one, on the steps `verify_step`
    takes, and its MTP drafter's, on the passes `DraftRunner.serve` takes, its MLP
    half on the row a request that the LM head samples."""
    from atom.models.qwen38.mono.config import BATCHES, SPEC, config_refusal
    from atom.models.qwen38.mono.draft_fallback import validate_layer

    if config_refusal(config) is not None:
        return {}
    validate_layer(drafted.model.layers[0])  # refused, the target runs native too
    verifies = tuple((n, SPEC) for n in BATCHES)
    ple = verifies, ("ple.",)
    opens = {"attn_hyper_connection.mix": {"apart": (OPENS,)}}  # in any layer's kernel
    passes = verifies + tuple((n, 1) for n in BATCHES)
    served = {(m.layer_idx, False): (*ple, {}) for m in tree.model.layers}
    served[0, False] = *ple, opens
    return served | {(0, True): (passes, (), {"mlp": {"head": True}, **opens})}


#: By model class, by (layer, the drafter's): `Module.steps`, the names run apart, and
#: other fields by the start of a name.
MONO_LAYERS = {
    "GlmMoeDsaForCausalLM": _glm52,
    "Qwen4ExpForConditionalGeneration": _qwen38,
}


@contextlib.contextmanager
def _deployed(config):
    """`config` as mono's refusals read it on the device it was resolved for."""
    from atom.mono.runtime import deployment

    with (
        patch.object(deployment, "_gfx", lambda: arch_of(config)),
        patch.object(deployment, "_takes_weight_updates", lambda c: False),
    ):
        yield _Folded(config)


def poll_sleep_units(config) -> int:
    """``ATOM_MONO_POLL_SLEEP_UNITS`` as `config`'s model runner reads it: the
    value its engine settled (`Config.mono_poll_sleep_units`: ``COPY_SAFE``
    beside a KV connector where unset), else the variable's own."""
    from atom.mono import polling_env

    settled = getattr(config, "mono_poll_sleep_units", None)
    if settled is not None:
        return int(settled)
    return polling_env.units(os.environ.get(polling_env.ENV))


def arch_of(config) -> str:
    """The device arch `config` was resolved for: the one a process that
    declared it states on the config (`RESOLVED_ARCH`), else the one aiter
    finds in this process, a device's or one declared (`driverless`,
    `drive.on_arch`). Refused where it finds none: a law keyed on a guessed
    arch is another arch's."""
    if (arch := getattr(config, RESOLVED_ARCH, None)) is not None:
        return arch
    try:
        from aiter.jit.utils.chip_info import get_gfx

        return get_gfx()
    except Exception as error:  # noqa: BLE001 - aiter's probe raises its own
        raise ValueError(
            "ATOM's mono decode depends on the device arch a deployment's "
            "config was resolved for, and this process neither declares "
            "one nor was handed a config resolved for one: resolve it on the "
            f"machine's arch (drive.run._config with an arch); aiter: {error}"
        ) from None


def _v41(config) -> bool:
    """Whether `config` is a whole engine config of DeepSeek-V4.1: ATOM's
    `Config` of its architecture, with an HF text config holding its layers."""
    from atom.config import Config

    hf = getattr(config, "hf_config", None)
    archs = getattr(hf, "architectures", None) or [None]
    return (
        isinstance(config, Config)
        and archs[0] == ARCHITECTURE
        and hasattr(hf, "num_hidden_layers")
    )


def _dspark(config) -> bool:
    spec = getattr(config, "speculative_config", None)
    return getattr(spec, "method", None) == "dspark"


def _draft_kv_fp8(config) -> bool:
    return getattr(getattr(config, "dspark", None), "draft_kv_dtype", None) == "fp8"


class _Folded:
    """`config` as a worker reads it under DP attention: ATOM's CoreManager
    folds TP into DP (`deployment.dp_attention_ranks` reads TP 1 and the DP
    ranks), whichever form `config` holds."""

    def __init__(self, config) -> None:
        self._config = config
        tp = int(config.tensor_parallel_size)
        pc = config.parallel_config
        dp = int(pc.data_parallel_size)
        if getattr(config, "enable_dp_attention", False) and tp * dp > 1:
            self.tensor_parallel_size, ranks = 1, tp * dp
        else:
            self.tensor_parallel_size, ranks = tp, dp
        self.parallel_config = _Over(pc, data_parallel_size=ranks)

    def __getattr__(self, name):
        return getattr(self._config, name)


class _Over:
    """`base` with the attributes `over` names replaced."""

    def __init__(self, base, **over) -> None:
        self._base = base
        self.__dict__.update(over)

    def __getattr__(self, name):
        return getattr(self._base, name)
