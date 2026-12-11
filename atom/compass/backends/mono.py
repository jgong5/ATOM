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
"""

from __future__ import annotations

#: A step's routes: the mono kernels; the mono kernels with the original
#: MegaMoE as their MoE (`experts_mega`, a target's only); the original path.
MONO, MEGA, STD = "mono", "mega", "std"
#: The key of what keys a law where mono serves, in `run.step_grid.keyed`.
KEY = "mono"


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
