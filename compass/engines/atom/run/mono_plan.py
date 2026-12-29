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

`k3_kernels` names the kernels Kimi-K3's mono decode runs, for the roofline.
`mono_layers` names those GLM-5.2's and Qwen3.8's runs, one a layer.
"""

from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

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


def refusal(config, arch: str) -> str | None:
    """Why mono does not serve `config`'s deployment on a device of `arch`, or
    None: ATOM's `install_mono_decode` refusals, in its order, which import
    none of its kernels. The premises its two paths share
    (`config.config_refusal`), the hi monokernels serving it (`hi_gate.refusal`,
    which compass does not price), ATOM's kernels' own (`config.atom_refusal`).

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
        why = mono_config.config_refusal(folded)
        if why is not None:
            return why
        if hi_gate.mode() != "0":
            drafter = None
            if _dspark(config):
                model = SimpleNamespace(block_backbone=None)
                drafter = SimpleNamespace(model=model, lossless=None)
            host = SimpleNamespace(uva=True, overlap=True)
            builder = SimpleNamespace(engram=SimpleNamespace(host=host))
            ranks = deployment.dp_attention_ranks(folded)
            if not hi_gate.refusal(folded, drafter, builder, ranks):
                return "the hi monokernels serve it, which compass does not price"
        return mono_config.atom_refusal(folded)


def plan_of(config, arch: str) -> dict | None:
    """The plan summary (`features.routing_of`) of `config`'s deployment on a device
    of `arch`, None where mono does not serve it, no build refused: ATOM's
    build plans of its HF text config, with `Deploy` filled as
    `runner.target_plan` and `draft_runner.draft_plan` fill it from the loaded
    model."""
    if refusal(config, arch) is not None:
        return None
    from atom.model_ops import moe
    from atom.models.deepseek_v41.mono import build_plan
    from atom.utils import envs

    folded, dspark = _Folded(config), _dspark(config)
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
    if dspark:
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
    target = build_plan.of_target_config(hf, deploy)
    widths = range(1, target.max_rows + 1)
    summary = {
        "target": {
            "max_rows": target.max_rows,
            "verify_rows": drafts + 1,
            "mega_from": next((s for s in widths if target.experts_mega(s)), None),
            "tok_par_from": next((s for s in widths if target.tok_par(s)), None),
            "refused": [],
        },
        "draft": None,
        "poll_sleep_units": poll_sleep_units(config),
    }
    if dspark:
        # `draft_runner.draft_plan`; a draft caching its KV in fp8 is never
        # routed (`MonoDraftModel.block_backbone`)
        draft = build_plan.of_draft_config(
            hf,
            build_plan.Deploy(
                tp=tp,
                dp=dp,
                ep_on=ep,
                mega=mega,
                kv_fp8=config.kv_cache_dtype == "fp8",
                debug=bool(envs.ATOM_MONO_DEBUG),
            ),
        )
        summary["draft"] = {
            "max_requests": (
                0 if _draft_kv_fp8(config) else draft.max_rows // draft.block_rows
            ),
            "block_rows": draft.block_rows,
            "refused": [],
        }
    return summary


def keyed_entry(config) -> dict | None:
    """What keys a law where mono serves `config`'s deployment
    (`step_grid.keyed`): the poll spacing its kernels are built with, and what
    ATOM's plans read beyond the keyed engine config -- under TP, whether a
    token-parallel step's row gather has aiter's custom all-gather
    (``custom_all_gather``); a DSpark draft caching its KV in fp8, which mono
    never routes (``draft_kv_fp8``, where it does). The plans' widths follow
    from these, the engine config and ATOM's source, which the key holds too,
    so a key states no width and imports no kernel. None where mono does not
    serve the deployment, or for a config that is not a whole V4.1 engine
    config (a test's); on the arch the config was resolved for (`arch_of`)."""
    if not _v41(config) or refusal(config, arch_of(config)) is not None:
        return None
    from atom.utils import envs

    entry = {"poll_sleep_units": poll_sleep_units(config)}
    if _Folded(config).parallel_config.data_parallel_size <= 1:
        entry["custom_all_gather"] = bool(envs.ATOM_USE_CUSTOM_ALL_GATHER)
    if _dspark(config) and _draft_kv_fp8(config):
        entry["draft_kv_fp8"] = True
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
        logger.warning(
            "Kimi-K3 mono decodes are priced module by module: its kernels do not "
            "import here (%s)",
            error,
        )
        return [m if m.layer < 0 else replace(m, mono=((most, ""),)) for m in found]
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
        return replace(m, mono=next(at, ()), mono_dims=read)

    return [placed(m) for m in found]


def mono_layers(tree, drafted, found: list) -> list:
    """`found`, the walk of `tree` and its drafter, with the kernel each module of
    a layer mono runs as one runs in, and on which decodes (`MONO_LAYERS`)."""
    from atom.config import get_current_atom_config
    from atom.mono.runtime.consensus import MonoUnsupported

    if (read := MONO_LAYERS.get(type(tree).__name__)) is None:
        return found
    with _deployed(get_current_atom_config()) as config:
        try:
            layers = read(tree, drafted, config)
        except (MonoUnsupported, ValueError):  # ATOM runs its own modules
            return found

    def placed(m):
        steps, apart, marks = layers.get((m.layer, bool(m.passes)), ((), (), {}))
        name = m.name.split(f"layers.{m.layer}.", 1)[1] if steps else ""
        if not steps or name.startswith(apart):
            return m
        most = max(requests * query for requests, query in steps)
        mark = next((mark for at, mark in marks.items() if name.startswith(at)), {})
        mono = ((most, f"mono_layer.{m.layer}"),)
        return replace(m, mono=mono, steps=steps, **mark)

    return [placed(m) for m in found]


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
    ple = verifies, ("ple.",), {}
    passes = verifies + tuple((n, 1) for n in BATCHES)
    served = {(m.layer_idx, False): ple for m in tree.model.layers}
    return served | {(0, True): (passes, (), {"mlp": {"head": True}})}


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
