# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Cost backends: what a simulated step costs, and where that number came from.

The pieces, and the rule each exists to make structural rather than customary:

- `CostBackend` -- `price(batch_view) -> StepCost` plus `describe()`, and a
  `Granularity`, step or op. Takes a projection of the batch, so nothing here
  imports the engine.
- `StepCost` / `CostTerm` -- a total folded from its parts on every read, with
  the parts re-checked on every read, so it cannot drift from them; a breakdown
  that cannot be empty; and no subclass that can shadow either.
- `Provenance` / `Method` / `Refusal` -- every number says how it was obtained
  (analytical, declared, measured or estimated, and whether an estimate is
  validated) and what produced it, with no default that would let one avoid
  saying.
- `Resolver` / `CostSource` -- sources consulted in a fixed order, with every
  refusal on the way down recorded on the answer rather than inferred from it.
- `KvGeometry` / `Parallelism` -- what a KV block costs and how each parallel
  width divides it, so ATOM's own pool sizing and block manager run for real
  against a stand-in model.
- `BatchView` / `RequestShape` -- the projection a backend is priced from, one
  row per request, with the batch-level sums derived from those rows and no way
  to hand them in instead. It lives here so the no-engine-imports scan, which
  reads this package and nothing else, covers it.
- `StepStubBackend` / `Coefficients` -- a stand-in that multiplies stated
  coefficients into a step's shapes, so a longer chunk costs longer and the
  scheduler can be caught reacting to the price. Every number it emits is
  `declared`, in the record and not only in the source.
- `StepLinearLaw` / `StepLinearBackend` -- step-level: a fitted prefill vector
  and a decode vector per capture rung, each with the convex hull it was
  fitted on; its terms are `estimated`, a step outside its hull is priced
  with the extrapolation named in their source, and a term is validated only
  inside the hull of the law's held-out steps.
- `StepGrid` / `StepGridBackend` -- step-level: a grid of measured whole
  forwards, read at a batch's equivalent homogeneous shape, answering inside a
  cell whose every corner was measured, extrapolating a decode cell past the
  KV pool and a residual past its hull, with the extrapolation named in the
  source, and refusing elsewhere.
- `ProvenanceMix` -- the run-level mixture by method and validated, and
  refusals counted by number, by fraction of steps and by fraction of
  predicted seconds. A run with nothing in
  it has no fractions and says so, rather than reporting a reassuring zero.
- `BUILDERS` / `build_backend` -- the backend a run file names, built from a
  `Deployment`; the step roofline, step grid and op graph builders import
  their backends only when they build one.
"""

from dataclasses import replace

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import (
    CostTerm,
    ProvenanceMix,
    StepCost,
    fold_seconds,
    fold_step,
)
from compass.cost.geometry import KvGeometry, Parallelism
from compass.cost.provenance import Method, Provenance, Refusal, combine
from compass.cost.registry import BUILDERS, build_backend
from compass.cost.resolver import (
    CostRefused,
    CostSource,
    Resolution,
    Resolver,
)
from compass.cost.shape import BatchView, RequestShape
from compass.pricing.step.step_grid import StepGrid, StepGridBackend
from compass.pricing.step.step_linear import StepLinearBackend, StepLinearLaw
from compass.pricing.step.step_stub import Coefficients, StepStubBackend


def _step_roofline(entry, d):
    """The step roofline over the deployment's modules; with a callable for
    them, built on its first step. Alone on a P/D producer, an idle group's
    dummies take the treatment the host laws' idle-group period prices."""
    from compass.pricing.roofline.step_roofline import (
        DeferredStepRoofline,
        StepRooflineBackend,
    )

    def built(modules):
        if d.fuses:
            modules = [replace(m, kernels=1) for m in modules if not m.eager]
        return StepRooflineBackend(
            d.machine,
            modules,
            padded=d.padded,
            rectangular=d.rectangular,
            stage_share=d.stage_share,
            tp=d.tp,
            hidden=d.hidden,
            idle_group=(d.dp if d.dp_attention else 1) if d.side == "P" else None,
        )

    if callable(d.modules):
        return DeferredStepRoofline(lambda: built(d.modules()))
    return built(d.modules)


def _step_stub(entry, d):
    """The stub's coefficients over the stage's span of the stack."""
    return StepStubBackend(
        Coefficients(**entry),
        Parallelism(tp_size=d.tp, pp_size=d.pp),
        stack_layers=d.stack_layers,
        stage_share=d.stage_share,
    )


def _step_linear(entry, d):
    """The step linear law; with a stage, as that pipeline stage reads it:
    by the stage's own vector where the law states them
    (`stage_parts.stage_vectors`), else by its part. Under DP attention every
    rank runs at TP 1, and experts shard over the group. A decode is keyed by
    the route the deployment's feature provider takes it on."""
    from compass.pricing.step.stage_parts import stage_part, stage_vectors

    dp = d.dp if d.dp_attention else 1
    if d.stage is None:
        return StepLinearBackend(StepLinearLaw(entry), dp, features=d.features)
    if stage_vectors(entry):
        # A law fitted on a pipelined prefill's stage records prices the whole
        # of that stage's work, which the runner's stage check asks for.
        law = StepLinearLaw(entry)
        backend = StepLinearBackend(law.at_stage(d.stage), dp, features=d.features)
        if law.stage_prefill:
            backend.stage_share = (1.0, 1.0)
        return backend
    law = StepLinearLaw(stage_part(entry, d.pp, d.stage, "run file's step linear law"))
    stage = (d.stage, d.pp) if d.pp > 1 else None
    return StepLinearBackend(law, dp, stage, d.features)


def _step_grid(entry, d):
    """The bundle at the run file's key, checked against the deployment; with
    a graded run's `grid_digest`, the one it priced with, read back unchecked."""
    from compass.pricing.step.step_grid_load import load, read

    return read(entry, d.grid_digest) if d.grid_digest else load(entry, d)


def _op_graph(entry, d):
    from compass.pricing.op.op_graph import build

    return build(entry, d)


BUILDERS.update(
    step_roofline=_step_roofline,
    step_stub=_step_stub,
    step_linear=_step_linear,
    step_grid=_step_grid,
    op_graph=_op_graph,
)

__all__ = [
    "BUILDERS",
    "BatchView",
    "Coefficients",
    "CostBackend",
    "CostRefused",
    "CostSource",
    "CostTerm",
    "Granularity",
    "KvGeometry",
    "Method",
    "Parallelism",
    "Provenance",
    "ProvenanceMix",
    "Refusal",
    "RequestShape",
    "Resolution",
    "Resolver",
    "StepCost",
    "StepGrid",
    "StepGridBackend",
    "StepLinearBackend",
    "StepLinearLaw",
    "StepStubBackend",
    "build_backend",
    "combine",
    "fold_seconds",
    "fold_step",
]
