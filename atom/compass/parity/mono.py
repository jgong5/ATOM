# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recording runner's DeepSeek-V4.1 mono decode route (ROCm/ATOM #4032).

A recording runner whose model ATOM wrapped for V4.1's mono decode
(`install_mono_decode`) observes its steps with `Recording`, its
architecture's provider with the mono route's features
(`launch_features.Mono`): `for_runner` picks it. `Recording` stamps on each
step the route its runners took, and `recorded_plan` states their plans in the
host key's graph sets, which a fit and a run read back
(`launch_features.stated`, `run._mono_plan`).
"""

from __future__ import annotations

import sys

from atom.compass.backends import mono
from atom.compass.backends.launch_features import (
    LaunchFeatures,
    Mono,
    architecture,
    provider,
)


class Recording(Mono):
    """`Mono` on a recording runner: `install` wraps the runner's routing
    wrapper (`MonoDecodeModel.serves_step`, which its verify head and its
    draft context write ask on every step, a replayed one too, a DP dummy's
    not) and the draft's (`MonoDraftModel.block_backbone`, which a replay does
    not call), and `run_model`, where a step's verdicts start and its
    `running_bs` is read: a step neither wrapper answered replayed the graph
    of that width, which ATOM captured on its mono kernels where the runner
    held them. `recorded` states the runners' plans under `backends.mono.KEY`
    (`recorded_plan`), once the graphs are captured."""

    def install(self, runner) -> None:
        if self.base.features:
            self.base.install(runner)
        target, draft = mono_models(runner)
        seen = runner.compass_mono_seen = {"target": None, "draft": None, "mode": None}
        serves = target.serves_step

        def served(rows, embeds=False):
            got = serves(rows, embeds)
            seen["target"] = (int(rows), bool(got))
            return got

        target.serves_step = served
        if getattr(target, "verify_head", None) is not None:
            target.verify_head.serves_step = served
        if draft is not None:
            backbone = draft.block_backbone

            def drafted(input_ids, positions, num_draft):
                out = backbone(input_ids, positions, num_draft)
                seen["draft"] = (int(input_ids.numel()), bool(draft._served))
                return out

            draft.block_backbone = drafted
        launch = runner.run_model

        def run_model(*args, **kwargs):
            from atom.utils.forward_context import get_forward_context

            seen["target"] = seen["draft"] = None
            try:
                context = get_forward_context().context
            except AssertionError:  # no forward context: a step that settled no mode
                context = None
            seen["mode"] = getattr(context, "forward_mode", None)
            return launch(*args, **kwargs)

        runner.run_model = run_model

    def recorded(self, runner) -> dict:
        return {**self.base.recorded(runner), mono.KEY: recorded_plan(runner)}

    def observe(self, runner) -> dict[str, float]:
        """The step's route as its runners took it: the target's verdict its
        routing wrapper last gave this step, the draft's its block backbone
        gave; where a replay asked neither (a DP dummy's target, a replayed
        draft), the width its graph was captured at (the step's `running_bs`)
        and whether its runner held that width's kernels then, as ATOM's
        capture decided it."""
        observed = self.base.observe(runner) if self.base.features else {}
        seen = runner.compass_mono_seen
        plan = _plan_now(runner)
        mode = seen["mode"]
        bs = None if mode is None else int(mode.running_bs)
        target, t_plan = seen["target"], plan["target"]
        if target is None and bs is not None:
            rows = bs * t_plan["verify_rows"]
            held = (
                t_plan["on"] and rows <= t_plan["max_rows"] and rows in t_plan["held"]
            )
            target = (rows, held)
        draft, d_plan = seen["draft"], plan["draft"]
        if draft is None and bs is not None and d_plan is not None:
            rows = bs * d_plan["block_rows"]
            held = (
                d_plan["on"] and bs <= d_plan["max_requests"] and rows in d_plan["held"]
            )
            draft = (bs, held)
        mega = t_plan["mega_from"]
        kind = mono.STD
        if target is not None and target[1]:
            kind = mono.MEGA if mega is not None and target[0] >= mega else mono.MONO
        drafted = (
            None if d_plan is None else (mono.MONO if draft and draft[1] else mono.STD)
        )
        seen["target"] = seen["draft"] = seen["mode"] = None
        return {**observed, **mono.features((kind, drafted))}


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
    """The plan summary (`backends.mono`) of the mono runners `runner` serves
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
