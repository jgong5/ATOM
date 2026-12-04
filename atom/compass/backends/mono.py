# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1's mono decode (ROCm/ATOM #4032) as a step's route.

ATOM wraps a V4.1 model whose deployment mono serves (`install_mono_decode`,
``atom/models/deepseek_v41/mono/dispatch.py``) and routes each step itself: a
target decode of up to its plan's ``max_rows`` rows (a graph's padded width,
``bs x (K + 1)`` under DSpark), no rank prefilling, runs on the persistent
mono kernels, whose MoE past ``MAX_MOE_ROWS`` over the DP attention ranks is
the original MegaMoE (`experts_mega`); any other step takes the original path.
The DSpark draft is routed apart: a block of up to its plan's requests. A
width whose build was refused (``StepKernels``) takes the original path too.

A simulated runner never runs a forward, so it never binds a mono runner, and
ATOM's installer is refused there anyway (the runner answers
`update_weights`). This module states the same decision without a device:

* `plan_of` is the deployment's plan summary (`PLAN` below), made by ATOM's
  own refusals and build plans (`config.config_refusal`, `hi_gate.refusal`,
  `config.atom_refusal`, `build_plan.of_target_config` / `of_draft_config`)
  from the engine config alone, or None where mono does not serve it, and
  `refusal` why. The device's arch is a parameter (gfx950 by default, the
  only one mono serves), and the runner's weight-update surface is not read.
* `keyed_entry` is what keys a law where mono serves (`run.step_grid.keyed`):
  the inputs ATOM's plans read beyond the keyed engine config, so a key
  imports none of ATOM's kernel modules.
* `route` is a step's route from its `BatchView` and a plan summary, the one
  rule a record's check (`launch_features.Mono.predict`), a fit
  (`step_linear_fit`) and a run use: ``(target, draft)``, target one of
  `TARGET_ROUTES`, draft one of `DRAFT_ROUTES` or None without a drafter.

A plan summary (`PLAN`), every key always present:

``target``: ``max_rows`` (a rank's rows at most), ``verify_rows`` (a request's
rows, K + 1), ``mega_from`` (the first width whose MoE is MegaMoE, or None),
``tok_par_from`` (the first width run token parallel, or None), ``refused``
(the widths whose build was refused, sorted; a record states them).
``draft``: None without a DSpark drafter, else ``max_requests`` (0 where the
draft never runs mono), ``block_rows``, ``refused`` (rows).
``poll_sleep_units``: ``ATOM_MONO_POLL_SLEEP_UNITS`` as the runner reads it.
"""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace
from unittest.mock import patch

#: The architecture whose model mono decodes here.
ARCHITECTURE = "DeepseekV41ForCausalLM"
#: The one device arch mono's kernels are built for.
ARCH = "gfx950"
#: A step's target routes: the mono kernels; the mono kernels with the original
#: MegaMoE as their MoE (`experts_mega`); the original path.
MONO, MEGA, STD = "mono", "mega", "std"
TARGET_ROUTES = (MONO, MEGA, STD)
DRAFT_ROUTES = (MONO, STD)
#: The launch features a route states (`launch_features.Mono`).
FEATURES = ("mono_target", "mono_mega", "mono_draft")
#: The variable that, set to ``0``, has a simulated run state no route
#: (`BatchView.mono` None): a run as before this module.
ROUTE_ENV = "COMPASS_MONO_ROUTE"
#: The variable that, set to ``1``, has a recording runner build every mono
#: width after ATOM's graph capture (`parity.StepRecording.capture_cudagraph`).
PREBUILD_ENV = "COMPASS_MONO_PREBUILD"
#: The key of the plan summary in a host key's graph sets and in `keyed`.
KEY = "mono"


def refusal(config, arch: str = ARCH) -> str | None:
    """Why mono does not serve `config`'s deployment on a device of `arch`, or
    None (`plan_of`): ATOM's refusals alone, which import none of its kernels."""
    return _held(config, ("refusal", arch), lambda: _refusal(config, arch))


def plan_of(config, arch: str = ARCH) -> dict | None:
    """The plan summary (module docstring) of `config`'s deployment on a
    device of `arch`, None where mono does not serve it, no build refused."""
    if refusal(config, arch) is not None:
        return None
    return _held(config, ("plan", arch), lambda: _summary(config))


def keyed_entry(config) -> dict | None:
    """What keys a law where mono serves `config`'s deployment
    (`run.step_grid.keyed`): the poll spacing its kernels are built
    with, and what ATOM's plans read beyond the keyed engine config -- under
    TP, whether a token-parallel step's row gather has aiter's custom
    all-gather (``custom_all_gather``); a DSpark draft caching its KV in fp8,
    which mono never routes (``draft_kv_fp8``, where it does). The plans'
    widths follow from these, the engine config and ATOM's source, which the
    key holds too, so a key states no width and imports no kernel. None where
    mono does not serve the deployment, or for a config that is not a whole
    V4.1 engine config (a test's); on the arch this process's device has
    (`_device_arch`)."""
    if not _v41(config) or refusal(config, _device_arch()) is not None:
        return None
    from atom.utils import envs

    entry = {"poll_sleep_units": poll_sleep_units(config)}
    if _Folded(config).parallel_config.data_parallel_size <= 1:
        entry["custom_all_gather"] = bool(envs.ATOM_USE_CUSTOM_ALL_GATHER)
    if _dspark(config) and _draft_kv_fp8(config):
        entry["draft_kv_fp8"] = True
    return entry


#: The fields a recorded plan and a run's must agree on, by runner.
AGREED = {
    "target": ("max_rows", "verify_rows", "mega_from", "tok_par_from"),
    "draft": ("max_requests", "block_rows"),
}


def with_recorded(plan: dict | None, recorded: dict | None, where: str) -> dict | None:
    """`plan`, a run's, with the widths `recorded`, a record's plan summary
    (`launch_features.recorded_plan`) found `where`, refused; `plan` as it is
    without one. Refused where the two disagree: mono on in one and off in the
    other (a target runner the record bound none of), or a width or the poll
    spacing apart (`AGREED`): the record's steps were routed otherwise. A
    draft runner the record never bound routes no block mono here either."""
    if recorded is None:
        return plan
    bound = recorded["target"].get("on", True)
    if plan is None or not bound:
        raise ValueError(
            f"{where} was recorded with DeepSeek-V4.1 mono decode "
            f"{'on' if bound else 'off'}, and this run's deployment routes "
            f"{'none' if plan is None else 'by it'}"
        )
    apart = [
        f"{side}.{f}: recorded {recorded[side][f]}, here {plan[side][f]}"
        for side, fields in AGREED.items()
        if (recorded[side] is None) == (plan[side] is None) and plan[side] is not None
        for f in fields
        if recorded[side][f] != plan[side][f]
    ]
    if (recorded["draft"] is None) != (plan["draft"] is None):
        apart.append(
            "draft: recorded with" + ("out" if recorded["draft"] is None else "")
        )
    if recorded["poll_sleep_units"] != plan["poll_sleep_units"]:
        apart.append(
            f"poll_sleep_units: recorded {recorded['poll_sleep_units']}, "
            f"here {plan['poll_sleep_units']}"
        )
    if apart:
        raise ValueError(
            f"{where}'s DeepSeek-V4.1 mono plan is not this run's ({'; '.join(apart)})"
        )
    out = {
        **plan,
        "target": {**plan["target"], "refused": sorted(recorded["target"]["refused"])},
    }
    if plan["draft"] is not None:
        draft = recorded["draft"]
        out["draft"] = {**plan["draft"], "refused": sorted(draft["refused"])}
        if not draft.get("on", True):  # a draft runner that never bound runs none mono
            out["draft"]["max_requests"] = 0
    return out


def routing_of(plan: dict) -> dict:
    """What of the plan summary `plan` (a record's or a run's) routes a step
    (`route`): its widths, refused widths and poll spacing, less what a record
    adds (the widths held, whether a runner bound: a target runner that never
    bound routes no step mono, ``max_rows`` 0, a draft runner no block,
    ``max_requests`` 0)."""
    target, draft = plan["target"], plan["draft"]
    out = {
        "target": {k: target[k] for k in (*AGREED["target"], "refused")},
        "draft": None,
        "poll_sleep_units": plan["poll_sleep_units"],
    }
    out["target"]["refused"] = sorted(target["refused"])
    if not target.get("on", True):  # a target runner that never bound serves none
        out["target"]["max_rows"] = 0
    if draft is not None:
        out["draft"] = {k: draft[k] for k in (*AGREED["draft"], "refused")}
        out["draft"]["refused"] = sorted(draft["refused"])
        if not draft.get("on", True):
            out["draft"]["max_requests"] = 0
    return out


def route(plan: dict | None, view) -> tuple[str, str | None] | None:
    """The step of the `BatchView` `view`'s route under the plan summary
    `plan` (None: no route, mono off): ``(target, draft)``.

    The target is mono (`MONO`, or `MEGA` from ``mega_from`` rows) where ATOM's
    `step_supported` and its runner's prepare take it: no prefill row on this
    rank, no rank of its DP group prefilling, no two-batch split, and its rows
    -- a replayed graph's rung times ``verify_rows``, an eager step's own rows
    padded to ``target_bs`` -- within ``max_rows`` and not a refused width.
    The draft's block runs mono where its requests, the rung (or the eager
    step's padded requests), are within ``max_requests`` and its rows not a
    refused width; None without a drafter."""
    if plan is None:
        return None
    target, draft = plan["target"], plan["draft"]
    rows = _rows(view, target["verify_rows"])
    served = (
        not view.prefill
        and not view.group_prefills
        and view.tbo_tokens is None
        and 0 < rows <= target["max_rows"]
        and rows not in target["refused"]
    )
    mega = target["mega_from"]
    kind = (MEGA if mega is not None and rows >= mega else MONO) if served else STD
    if draft is None:
        return kind, None
    requests = _requests(view)
    block = requests * draft["block_rows"]
    drafted = 0 < requests <= draft["max_requests"] and block not in draft["refused"]
    return kind, MONO if drafted else STD


def rung_route(plan: dict, rung: int) -> tuple[str, str | None]:
    """The route of a decode replaying the graph of `rung` under `plan`: a
    fit's rung without a vector (`step_linear_fit.fill_rungs`)."""
    from atom.compass.backends.shape import BatchView, RequestShape

    q = plan["target"]["verify_rows"]
    view = BatchView((RequestShape(q, q, True),), capture_rung=rung)
    return route(plan, view)


def features(routed: tuple[str, str | None] | None) -> dict[str, float]:
    """The launch features (`FEATURES`) of the route `routed`; all 0 with none."""
    target, draft = routed or (STD, None)
    return {
        "mono_target": float(target in (MONO, MEGA)),
        "mono_mega": float(target == MEGA),
        "mono_draft": float(draft == MONO),
    }


def of_features(launch: dict) -> tuple[str, str]:
    """The route a step's launch features state (a record's `launch`): the
    target's and the draft's, the draft `STD` where it ran none mono."""
    target = (
        MEGA if launch.get("mono_mega") else MONO if launch.get("mono_target") else STD
    )
    return target, MONO if launch.get("mono_draft") else STD


def _rows(view, verify_rows: int) -> int:
    """A step's target rows as ATOM's forward sees them (`input_ids.numel()`):
    a replayed graph's ``rung x verify_rows``; an eager step's own, its pad
    requests (to ``target_bs``) at ``verify_rows`` each."""
    if view.capture_rung is not None:
        return view.capture_rung * verify_rows
    own = sum(r.query_tokens for r in view.requests)
    pad = max(0, (view.target_bs or 0) - len(view.requests))
    return own + pad * verify_rows


def _requests(view) -> int:
    """The draft block's requests: the rung a replay pads to, else the eager
    step's (`target_bs` where it pads)."""
    if view.capture_rung is not None:
        return view.capture_rung
    return max(view.target_bs or 0, len(view.requests))


def _device_arch() -> str:
    """The arch aiter finds this process's device at (a run's declared one,
    `driverless` or a simulated runner's), `ARCH` where it finds none."""
    try:
        from aiter.jit.utils.chip_info import get_gfx

        return get_gfx()
    except Exception:  # noqa: BLE001 - no device to ask: the arch mono serves
        return ARCH


def _v41(config) -> bool:
    """Whether `config` is a whole engine config of DeepSeek-V4.1: its
    architecture, and an HF text config holding its layers."""
    hf = getattr(config, "hf_config", None)
    archs = getattr(hf, "architectures", None) or [None]
    return archs[0] == ARCHITECTURE and hasattr(hf, "num_hidden_layers")


def _held(config, what: tuple, derive):
    """`derive()`, kept on `config` by `what` and the environment it was
    derived under: ATOM reads its switches there."""
    key = (*what, tuple(os.environ.get(k) for k in _ENV))
    held = getattr(config, "__dict__", {}).get(_HELD, {})
    if key not in held:
        got = derive()
        held = {**held, key: got}
        with contextlib.suppress(AttributeError, TypeError):
            object.__setattr__(config, _HELD, held)
        return got
    return held[key]


#: Where a config keeps what `_held` derived of it.
_HELD = "_compass_mono"
#: The variables ATOM's refusals and plans read.
_ENV = (
    "ATOM_MONO_ENABLE",
    "ATOM_DSV41_MONO_HI",
    "ATOM_DSV41_SIDE_STREAMS",
    "ATOM_USE_CUSTOM_ALL_GATHER",
    "ATOM_MONO_POLL_SLEEP_UNITS",
    "ATOM_MONO_CHECK",
    "ATOM_MONO_DEBUG",
    "ATOM_MONO_TIMELINE",
    "ATOM_GFX1250_MONO",
)


def _dspark(config) -> bool:
    spec = getattr(config, "speculative_config", None)
    return getattr(spec, "method", None) == "dspark"


def _draft_kv_fp8(config) -> bool:
    return getattr(getattr(config, "dspark", None), "draft_kv_dtype", None) == "fp8"


def _refusal(config, arch: str) -> str | None:
    """ATOM's `install_mono_decode` refusals, in its order, on `arch`: the
    premises its two paths share (`config.config_refusal`), the hi
    monokernels serving it (`hi_gate.refusal`, which compass does not price),
    ATOM's kernels' own (`config.atom_refusal`)."""
    if not _v41(config):
        return f"not {ARCHITECTURE}"
    from atom.models.deepseek_v41.mono import config as mono_config
    from atom.models.deepseek_v41.mono import hi_gate
    from atom.mono.runtime import deployment

    folded = _Folded(config)
    with (
        patch.object(deployment, "_gfx", lambda: arch),
        patch.object(deployment, "_takes_weight_updates", lambda c: False),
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


def _summary(config) -> dict:
    """The plan summary of a deployment mono serves (`plan_of`), from ATOM's
    build plans of its HF text config, as `runner.target_plan` and
    `draft_runner.draft_plan` make them of the loaded model."""
    from dataclasses import replace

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
    # `moe._mxfp4_moe_method_cls`: MegaMoE's method under `moe_backend` mega
    # and no sequence parallelism (`runner.experts_on_mega`)
    mega = getattr(config, "moe_backend", None) == "mega" and (
        int(getattr(config, "sequence_parallel_size", 1) or 1) <= 1
    )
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


def poll_sleep_units(config) -> int:
    """``ATOM_MONO_POLL_SLEEP_UNITS`` as `config`'s model runner reads it: the
    value its engine settled (`Config.mono_poll_sleep_units`: ``COPY_SAFE``
    beside a KV connector where unset), else the variable's own."""
    from atom.mono import polling_env

    settled = getattr(config, "mono_poll_sleep_units", None)
    if settled is not None:
        return int(settled)
    return polling_env.units(os.environ.get(polling_env.ENV))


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
