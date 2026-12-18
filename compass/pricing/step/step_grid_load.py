# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``step_grid`` builder: a run file's bundle loaded from the artifact
store by key and checked against the deployment before the first step.

The run file's ``step_grid`` is the store's root and the bundle's key fields
(`run.step_grid` documents both, and the member a run reads). Loading
refuses, naming what differs:

- a deployment at data-parallel width above one, since every bundle is
  measured at one;
- a keyed condition of the deployment's engine config, the grid's graph mode,
  a timing scope other than the whole forward, or a value other than
  ``measure steps``' bench window (`step_grid_fit.VALUE`), none included; a
  ladder that is a non-empty prefix of the bundle's is read as the bundle's
  (`at_ladder`);
- the gates, or any reading, through `ArtifactStore.load`, the engine config
  read at the bundle's ladder too;
- a rung of the deployment's ladder between the grid's lowest and highest
  measured rungs that was not measured;
- a scheduler bound above the one the grid was planned for.

Under expert parallelism the bench routed every MoE layer by a uniform draw,
so every step the backend prices from its grid names uniform routing among its
assumed treatments; without it, none.

An entry that also names the bundle's ``digest``, as a run summary records
it, is read back with `read` instead, checking nothing against the
deployment: the run checked it against its own as it started.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from compass.cost.artifacts import (
    ArtifactStore,
    Axis,
    GateState,
    Key,
    Kind,
    Row,
    Topology,
)
from compass.cost.deployment import Deployment
from compass.pricing.step.step_grid import StepGrid, StepGridBackend
from compass.pricing.step.step_grid_fit import VALUE
from compass.pricing.step.step_grid_plan import BOUNDS, SCOPE, at_ladder
from compass.pricing.step.step_grid_residual import Residual
from compass.pricing.step.step_linear import UNIFORM_ROUTING

#: The bundle's member a run reads: a group's step has a single writer.
MEMBER = ("params", Topology().ranks()[0], "json")


def load(spec: Mapping, deployment: Deployment) -> StepGridBackend:
    """The backend the bundle at the run file's key `spec` prices with, its
    `recorded` the bundle's key and digest for the run summary; or a refusal
    naming what differs from `deployment`."""
    if "digest" in spec:
        fields = {k: v for k, v in spec.items() if k != "digest"}
        return read(fields, spec["digest"])
    dp = deployment.dp
    if dp != 1:
        raise ValueError(
            "a step grid bundle is measured at data-parallel width 1, and this "
            f"run has data_parallel_size {dp}"
        )
    fields = dict(spec)
    store = ArtifactStore(fields.pop("store"))
    key = Key.of(Kind.STEP_GRID_BUNDLE, **fields)
    entry = store.read(key)
    ours = deployment.engine
    treatments = (UNIFORM_ROUTING,) if ours["enable_expert_parallel"] else ()
    try:
        member = json.loads(entry.read_member(*MEMBER))
        backend = _backend(member, str(key), treatments)
        grid = backend.grid
        bounds = {name: member["bounds"][name] for name in BOUNDS}
        row = dict(entry.fingerprints[Row.STEP_GRID_BUNDLE].cells)
        recorded = json.loads(row[Axis.ENGINE_CONFIG].value)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{key} does not load: {type(error).__name__}: {error}"
        ) from error
    at = at_ladder(ours, recorded)
    pairs = {
        "graph mode": (grid.graph_mode, "eager" if deployment.eager else "replay"),
        "timing scope": (grid.scope, SCOPE),
        "value": (member["grid"].get("value"), VALUE),
        **{name: (recorded.get(name), value) for name, value in at.items()},
    }
    differ = [
        f"{name} {theirs!r} in the bundle and {here!r} here"
        for name, (theirs, here) in pairs.items()
        if theirs != here
    ]
    if differ:
        raise ValueError(
            f"{key} was measured under other conditions: " + "; ".join(differ)
        )
    store.load(key, conditions=deployment.conditions(at), gates=GateState.of())
    if grid.graph_mode == "replay":
        measured = sorted(rung for rung, cells in grid.decode.items() if cells.points)
        unmeasured = [
            r
            for r in ours["ladder"]
            if measured and measured[0] < r < measured[-1] and r not in measured
        ]
        if unmeasured:
            raise ValueError(
                f"{key} measured the decode rungs {measured}, and not the "
                f"ladder's rungs {unmeasured} between them"
            )
    over = [
        f"{name} {deployment.bounds[name]} is above the {bounds[name]}"
        for name in BOUNDS
        if deployment.bounds[name] > bounds[name]
    ]
    if over:
        raise ValueError(
            f"this run's {'; '.join(over)} the grid of {key} was planned for"
        )
    backend.recorded = {"key": key.values, "digest": entry.digest}
    return backend


def _backend(member: Mapping, bundle: str, treatments=()) -> StepGridBackend:
    """The backend of a bundle's member, under a drafter with the grid read for
    the drafter's value and its residual, naming `treatments` on its steps."""
    grid, residual = StepGrid(member["grid"]), Residual(member["residual"])
    drafter = None
    if grid.draft_width:
        drafter = (
            StepGrid(member["grid"], drafter=True),
            Residual(member["draft_residual"], drafter=True),
        )
    return StepGridBackend(grid, residual, bundle, drafter, treatments)


def read(spec: Mapping, digest: str) -> StepGridBackend:
    """The backend of the bundle a run priced with: the entry in the store the
    run file names that `ArtifactStore.read_recorded` finds by the run file's
    key and `digest`, the one the run summary records, and its member read back
    at the digest the entry states. Refused, naming the key, when the store
    holds no such entry or its member is missing or has changed."""
    fields = dict(spec)
    store = ArtifactStore(fields.pop("store"))
    entry = store.read_recorded(Kind.STEP_GRID_BUNDLE, fields, digest)
    return _backend(json.loads(entry.read_member(*MEMBER)), str(entry.key))
