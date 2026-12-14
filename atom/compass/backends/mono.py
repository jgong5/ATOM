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

`route` states that decision from a step's `BatchView` and the deployment's
plan summary, which `run.mono_plan.plan_of` makes from ATOM's own refusals and
build plans. A plan summary, every key always present:

``target``: ``max_rows`` (a rank's rows at most), ``verify_rows`` (a request's
rows, K + 1), ``mega_from`` (the first width whose MoE is MegaMoE, or None),
``tok_par_from`` (the first width run token parallel, or None), ``refused``
(the widths whose build was refused, sorted).
``draft``: None without a DSpark drafter, else ``max_requests`` (0 where the
draft never runs mono), ``block_rows``, ``refused`` (rows).
``poll_sleep_units``: ``ATOM_MONO_POLL_SLEEP_UNITS`` as the runner reads it.

A recording runner's plan summary (`parity.mono.recorded_plan`, in its host
key's graph sets under `KEY`) also states, per runner, ``on`` (whether it
bound) and ``held`` (the widths it built). `with_recorded` holds a run's plan
to it, and `routing_of` is what of it routes a step.
"""

from __future__ import annotations

from atom.compass.backends.shape import BatchView, RequestShape

#: A step's routes: the mono kernels; the mono kernels with the original
#: MegaMoE as their MoE (`experts_mega`, a target's only); the original path.
MONO, MEGA, STD = "mono", "mega", "std"
ROUTES = (MONO, MEGA, STD)
#: The key of what keys a law where mono serves, in `run.step_grid.keyed`, and
#: of a recording runner's plan summary in its host key's graph sets.
KEY = "mono"
#: The launch features a route states (`launch_features.Mono`).
FEATURES = ("mono_target", "mono_mega", "mono_draft")
#: The fields a recorded plan and a run's must agree on, by runner.
AGREED = {
    "target": ("max_rows", "verify_rows", "mega_from", "tok_par_from"),
    "draft": ("max_requests", "block_rows"),
}


def with_recorded(plan: dict | None, recorded: dict | None, where: str) -> dict | None:
    """`plan`, a run's, with the widths `recorded`, a record's plan summary
    found `where`, refused; `plan` as it is without one, and None where
    neither the run nor the record's runners route mono. Refused where the two
    route otherwise: a record either of whose runners bound against a run that
    routes none, a record whose target runner never bound against one that
    routes by its plan, or a width or the poll spacing apart (`AGREED`). A
    draft runner the record never bound routes no block mono here either."""
    if recorded is None:
        return plan
    target_on = recorded["target"]["on"]
    draft_on = recorded["draft"] is not None and recorded["draft"]["on"]
    if plan is None and not (target_on or draft_on):
        return None
    if plan is None or not target_on:
        raise ValueError(
            f"{where} was recorded with DeepSeek-V4.1 mono decode "
            f"{'on' if plan is None else 'off on its target'}, and this run's "
            f"deployment routes {'none' if plan is None else 'by it'}"
        )
    apart = [
        f"{side}.{f}: recorded {recorded[side][f]}, here {plan[side][f]}"
        for side, fields in AGREED.items()
        if recorded[side] is not None and plan[side] is not None
        for f in fields
        if recorded[side][f] != plan[side][f]
    ]
    if (recorded["draft"] is None) != (plan["draft"] is None):
        without = "out" if recorded["draft"] is None else ""
        apart.append(f"draft: recorded with{without} a DSpark drafter")
    if recorded["poll_sleep_units"] != plan["poll_sleep_units"]:
        apart.append(
            f"poll_sleep_units: recorded {recorded['poll_sleep_units']}, "
            f"here {plan['poll_sleep_units']}"
        )
    if apart:
        raise ValueError(
            f"{where}'s DeepSeek-V4.1 mono plan is not this run's ({'; '.join(apart)})"
        )
    target = {**plan["target"], "refused": sorted(recorded["target"]["refused"])}
    out = {**plan, "target": target}
    if plan["draft"] is not None:
        draft = recorded["draft"]
        out["draft"] = {**plan["draft"], "refused": sorted(draft["refused"])}
        if not draft["on"]:
            out["draft"]["max_requests"] = 0
    return out


def routing_of(recorded: dict) -> dict:
    """What of `recorded`, a record's plan summary, routes a step (`route`):
    its widths, refused widths and poll spacing, less what a record adds. A
    runner the record never bound routed nothing mono: its target
    ``max_rows`` 0, its draft ``max_requests`` 0."""
    target, draft = recorded["target"], recorded["draft"]
    out = {
        "target": {k: target[k] for k in AGREED["target"]},
        "draft": None,
        "poll_sleep_units": recorded["poll_sleep_units"],
    }
    out["target"]["refused"] = sorted(target["refused"])
    if not target["on"]:
        out["target"]["max_rows"] = 0
    if draft is not None:
        out["draft"] = {k: draft[k] for k in AGREED["draft"]}
        out["draft"]["refused"] = sorted(draft["refused"])
        if not draft["on"]:
            out["draft"]["max_requests"] = 0
    return out


def features(routed: tuple[str, str | None] | None) -> dict[str, float]:
    """The launch features (`FEATURES`) of the route `routed`; all 0 with none."""
    target, draft = routed or (STD, None)
    return {
        "mono_target": float(target in (MONO, MEGA)),
        "mono_mega": float(target == MEGA),
        "mono_draft": float(draft == MONO),
    }


def of_features(launch: dict) -> tuple[str, str] | None:
    """The route a recorded step's launch features (`FEATURES`) state, the
    draft's `STD` where its block ran none mono; None where they state none."""
    if "mono_target" not in launch:
        return None
    target = MEGA if launch["mono_mega"] else MONO if launch["mono_target"] else STD
    return target, MONO if launch["mono_draft"] else STD


def rung_route(plan: dict, rung: int) -> tuple[str, str | None]:
    """The route under `plan` of a decode step replaying the graph of `rung`,
    no rank of its group prefilling."""
    rows = plan["target"]["verify_rows"]
    return route(plan, BatchView((RequestShape(rows, rows, True),), capture_rung=rung))


def route(plan: dict | None, view) -> tuple[str, str | None] | None:
    """The step of the `BatchView` `view`'s route under the plan summary
    `plan` (None: no route, mono does not serve the deployment):
    ``(target, draft)``.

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
