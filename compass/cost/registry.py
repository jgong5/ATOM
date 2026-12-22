# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The cost backends a run file can name, and the one function that builds them.

`BUILDERS` maps a run file's key to its builder, `(entry, deployment) ->
CostBackend`, `entry` the run file's value under the key; `compass.pricing`
registers them on import. `priced_key` reads the run file by today's rules:
one priced key, or ``step_roofline: true`` alone; `build_backend` builds it,
and ``step_roofline: true`` beside a key, and ``step_grid`` always, put the
step roofline below it (`StepFallbackBackend`). A run file's
``device_time_factor`` wraps whatever that gives, scaling each forward's
device seconds (`DeviceTimeFactorBackend`). A site that reads its engine
before building checks the rules first with `priced_key`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping

from compass.cost.base import CostBackend
from compass.cost.deployment import Deployment
from compass.cost.device_time_factor import KEY as DEVICE_TIME_FACTOR
from compass.cost.device_time_factor import DeviceTimeFactorBackend
from compass.cost.fallback import StepFallbackBackend

ROOFLINE = "step_roofline"
#: The key whose backend always has the step roofline below it.
GRID = "step_grid"

Builder = Callable[[object, Deployment], CostBackend]
BUILDERS: dict[str, Builder] = {}


def priced_key(run: Mapping) -> str | None:
    """The one priced key the run file `run` names, None for
    ``step_roofline: true`` alone, or a refusal by today's rules."""
    backends = [k for k in BUILDERS if k != ROOFLINE]
    keys = [k for k in backends if k in run]
    fallback = run.get(ROOFLINE, False)
    if not isinstance(fallback, bool):
        raise TypeError(
            f"the run file's {ROOFLINE} is {fallback!r}; it is true, which "
            "prices the steps the backend refuses by the step roofline, or every "
            "step when the run file names no other backend, or false"
        )
    if len(keys) > 1 or not (keys or fallback):
        raise ValueError(
            f"a run file prices its steps from one of {', '.join(backends)}, or "
            f"from {ROOFLINE} alone, and this one has "
            f"{' and '.join(keys) or 'none'}"
        )
    return keys[0] if keys else None


def build_backend(run: Mapping, deployment: Deployment) -> CostBackend:
    """The backend the run file `run` names, built from `deployment`, under its
    `DEVICE_TIME_FACTOR` scaling each forward's device seconds on
    `deployment`'s side."""
    backend = _named(run, deployment)
    if DEVICE_TIME_FACTOR not in run:
        return backend
    return DeviceTimeFactorBackend(backend, run[DEVICE_TIME_FACTOR], deployment.side)


def _named(run: Mapping, deployment: Deployment) -> CostBackend:
    """`build_backend`'s backend before any factor."""
    key = priced_key(run)
    if key is None:
        return BUILDERS[ROOFLINE](True, deployment)
    backend = BUILDERS[key](run[key], deployment)
    if not (run.get(ROOFLINE) or key == GRID):
        return backend
    # Only a roofline alone prices an idle group's dummies (`side`).
    below = dataclasses.replace(deployment, side=None)
    return StepFallbackBackend(backend, BUILDERS[ROOFLINE](True, below))
