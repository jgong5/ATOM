# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono decode runners (ROCm/ATOM #4032).

A recording runner whose model ATOM wrapped for V4.1's mono decode
(`install_mono_decode`) observes its steps with `features.Recording`, its
architecture's provider with the mono route's features (`features.Mono`):
`for_runner` picks it. `Recording` stamps on each step the route its runners
took, and `recorded_plan` states their plans in the host key's graph sets,
which a fit and a run read back (`features.stated`, `run._mono_plan`).
"""

from __future__ import annotations

import sys

from compass.engines.atom.features import (
    LaunchFeatures,
    Recording,
    architecture,
    provider,
)


def for_runner(runner) -> LaunchFeatures:
    """The provider a recording runner observes its steps with: its model's
    architecture's, with the mono route (`Recording`) where ATOM installed
    V4.1's mono decode on its model."""
    base = provider(architecture(getattr(runner, "config", None)))
    return Recording(base) if mono_models(runner)[0] is not None else base


def mono_models(runner) -> tuple:
    """(the V4.1 mono routing wrapper `runner` serves through, its DSpark
    draft's or None): ATOM's `install_mono_decode` puts them on the model and
    the drafter. (None, None) where it wrapped no model."""
    if (held := getattr(runner, "__dict__", {}).get("compass_mono_models")) is not None:
        return held
    # ATOM's installer imports its wrappers; where it never ran, none exists
    # (and importing them would load the mono kernels' modules).
    dispatch = sys.modules.get("atom.models.deepseek_v41.mono.dispatch")
    if dispatch is None:
        return None, None
    target = next(
        (
            m
            for m in _chain(getattr(runner, "model", None))
            if isinstance(m, dispatch.MonoDecodeModel)
        ),
        None,
    )
    if target is None:
        return None, None
    draft = getattr(getattr(runner, "drafter", None), "model", None)
    held = runner.compass_mono_models = (
        target,
        draft if isinstance(draft, dispatch.MonoDraftModel) else None,
    )
    return held


def _chain(model):
    """`model` and the modules it wraps by `.model` or a compiled module's
    `_orig_mod`, outermost first."""
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        yield model
        model = getattr(model, "_orig_mod", None) or vars(model).get(
            "_modules", {}
        ).get("model")


def recorded_plan(runner) -> dict:
    """The plan summary (`features`) of the mono runners `runner` serves
    through: their plans, the widths each holds and refuses, whether it bound
    (``on``), and the poll spacing this process's kernels were built with."""
    from atom.mono import polling

    target, draft = mono_models(runner)
    plan = target._plan
    widths = range(1, plan.max_rows + 1)
    built = target._mono.runner
    summary = {
        "target": {
            "on": bool(target._mono.enabled and built is not None),
            "max_rows": plan.max_rows,
            "verify_rows": _verify_rows(runner),
            "mega_from": next((s for s in widths if plan.experts_mega(s)), None),
            "tok_par_from": next((s for s in widths if plan.tok_par(s)), None),
            "held": sorted(built.kernels._held) if built is not None else [],
            "refused": sorted(built.kernels._refused) if built is not None else [],
        },
        "draft": None,
        "poll_sleep_units": int(polling.POLL_SLEEP_UNITS),
    }
    if draft is not None:
        runner_d = draft._mono.runner
        block = runner_d.plan.block_rows if runner_d is not None else None
        summary["draft"] = {
            "on": bool(draft._mono.enabled and runner_d is not None),
            "max_requests": draft._max_requests,
            "block_rows": block if block is not None else _block_rows(draft),
            "held": sorted(runner_d.kernels._held) if runner_d is not None else [],
            "refused": (
                sorted(runner_d.kernels._refused) if runner_d is not None else []
            ),
        }
    return summary


def _plan_now(runner) -> dict:
    """`recorded_plan` of `runner`, made again only where a runner bound or
    built since: a step reads it after its exit."""
    target, draft = mono_models(runner)
    marks = tuple(
        (
            None
            if m is None or m._mono.runner is None
            else (
                m._mono.enabled,
                len(m._mono.runner.kernels._held),
                len(m._mono.runner.kernels._refused),
            )
        )
        for m in (target, draft)
    )
    held = getattr(runner, "__dict__", {}).get("compass_mono_plan")
    if held is None or held[0] != marks:
        held = runner.compass_mono_plan = (marks, recorded_plan(runner))
    return held[1]


def _verify_rows(runner) -> int:
    spec = getattr(getattr(runner, "config", None), "speculative_config", None)
    return 1 + (0 if spec is None else int(spec.num_speculative_tokens))


def _block_rows(draft) -> int:
    return int(getattr(draft.model, "block_size", 0) or 0)
