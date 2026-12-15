# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""External step curves in a run: which of a document's curves are this
process's, checked against its resolved ATOM config, and the backend they
make over the step roofline (`compass.pricing.step.external_curve`).

A prototype for wuhuikx/LLM-Booster#953 item 2. A run file without
`external_curve.KEY` installs exactly what it did before: `install` returns the
roofline it was given, the same object.

With the key, a process reads the curves whose ``applies_to.pd_side`` is its
own side (``P``, ``D``, or null off P/D). None: it runs on the roofline alone,
as without the key. Some: every other fact each states must equal this
process's (`facts`), or the run refuses naming each that differs; the run must
price every step by the roofline alone, a pipeline stage refuses (a curve
prices a whole step, `17` D97), and a ``period`` curve refuses where the run
file charges host time, which the period already holds.
"""

from __future__ import annotations

import dataclasses
import json

from compass.cost.cost import CostTerm, StepCost
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView
from compass.pricing.roofline.step_roofline import StepFallbackBackend
from compass.pricing.step.external_curve import KEY, ExternalCurveBackend, read


class CurveFallback(StepFallbackBackend):
    """`StepFallbackBackend` with external curves first: a step they decline is
    the roofline's, with its treatments, the declines stated on each of its
    terms that carries seconds. The roofline prices some parts at 0 s
    (MiniMax-M3.1's DSpark markov head on gfx1250), and a decline stated on a
    0-second term reads as a refusal priced at nothing (`CostTerm`), which
    `StepFallbackBackend` raises on; a step whose every term is 0 s still
    raises so."""

    def price(self, batch_view: BatchView) -> StepCost:
        try:
            return self.first.price(batch_view)
        except CostRefused as refused:
            declined, cost = refused.declined, self.roofline.price(batch_view)
        carries = any(t.seconds > 0 for t in (*cost.terms, *cost.draft_terms))

        def stated(term: CostTerm) -> CostTerm:
            if carries and term.seconds <= 0:
                return term
            provenance = dataclasses.replace(term.provenance, refusals=declined)
            return dataclasses.replace(term, provenance=provenance)

        return StepCost(
            [stated(t) for t in cost.terms],
            treatments=cost.treatments,
            draft_terms=[stated(t) for t in cost.draft_terms],
        )


#: The facts `applies_to` may state, each as `facts` reads it.
FACTS = (
    "pd_side",
    "architecture",
    "arch",
    "tensor_parallel_size",
    "data_parallel_size",
    "pipeline_parallel_size",
    "enable_dp_attention",
    "enable_expert_parallel",
    "moe_backend",
    "kv_cache_dtype",
    "kv_cache_block_size",
    "speculative",
)


def facts(config, machine) -> dict:
    """This process's facts as `applies_to` states them: its P/D side, the
    model's architecture, the device's arch, its widths, DP attention, expert
    parallelism, MoE backend, KV cache dtype and block size, and under
    speculation ``[method, draft width]``, else null."""
    from compass.engines.atom.run import _pd_side

    hf = config.hf_config
    architectures = getattr(hf, "architectures", None) or [None]
    spec = getattr(config, "speculative_config", None)
    return {
        "pd_side": _pd_side(config),
        "architecture": architectures[0],
        "arch": machine.value("device.arch"),
        "tensor_parallel_size": config.tensor_parallel_size,
        "data_parallel_size": config.parallel_config.data_parallel_size,
        "pipeline_parallel_size": getattr(config, "pipeline_parallel_size", 1),
        "enable_dp_attention": bool(config.enable_dp_attention),
        "enable_expert_parallel": bool(config.enable_expert_parallel),
        "moe_backend": getattr(config, "moe_backend", None),
        "kv_cache_dtype": config.kv_cache_dtype,
        "kv_cache_block_size": config.kv_cache_block_size,
        "speculative": [spec.method, spec.num_speculative_tokens] if spec else None,
    }


def _same(a, b) -> bool:
    """Equal as JSON states them, so a tuple and a list of one value agree."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def mine(curves, held: dict) -> list:
    """The curves of `curves` for the process whose facts are `held`, each
    stating facts it holds; one stating a fact `FACTS` lacks, or that differs,
    refuses, naming each."""
    own = [c for c in curves if c.applies_to["pd_side"] == held["pd_side"]]
    for curve in own:
        unknown = sorted(set(curve.applies_to) - set(FACTS))
        if unknown:
            raise ValueError(
                f"external curve {curve.name!r} states {', '.join(unknown)}, "
                f"which is not one of the facts a process states: {', '.join(FACTS)}"
            )
        differ = [
            f"{k} {v!r} (this process: {held[k]!r})"
            for k, v in sorted(curve.applies_to.items())
            if not _same(v, held[k])
        ]
        if differ:
            raise ValueError(
                f"external curve {curve.name!r} is for this process's side, and "
                f"its deployment differs: {'; '.join(differ)}"
            )
    return own


def install(run: dict, config, machine, roofline, alone: bool):
    """The backend a run prices with: `roofline` itself without `KEY` or with
    no curve for this process; else this process's curves over it, inside a
    `CurveFallback` over it. `alone` says the run file names no backend
    but the roofline. Refuses as the module says."""
    if KEY not in run:
        return roofline
    curves = mine(read(run[KEY]), facts(config, machine))
    if not curves:
        return roofline
    if not alone:
        raise ValueError(
            "external curves price over the step roofline alone: this run file "
            "names another backend, whose own measurements would answer first"
        )
    if getattr(config, "pipeline_parallel_size", 1) > 1:
        raise ValueError(
            "an external curve prices a whole step, and this process is one "
            "pipeline stage"
        )
    if "host" in run and any(c.value == "period" for c in curves):
        named = ", ".join(c.name for c in curves if c.value == "period")
        raise ValueError(
            f"external curves {named} state a step period, host time included, "
            "and this run file's host laws charge host time beside it"
        )
    return CurveFallback(ExternalCurveBackend(curves, roofline), roofline)
