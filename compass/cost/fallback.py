# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The step-level fallback to the roofline.

`StepFallbackBackend` asks a backend first and the roofline only for a step
that backend refuses, so a law with no vector for a step still prices it. The
roofline's terms, its draft's too, carry what the first backend declined,
which shows the fall-through in the record; the step is answered unless the
roofline refuses it too. Both backends
are step-level: there is no fallback across granularities, so a first backend
of another granularity is refused at construction. On a pipeline stage it
states the first backend's `stage_share`, since the roofline prices the stage
whichever answers, and none where the first prices a whole step; it prices
the stage's all-gather by the first backend, or by the roofline where the
first prices none.
"""

from __future__ import annotations

import dataclasses

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import CostTerm, StepCost
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView


class StepFallbackBackend(CostBackend):
    """`first`, and the roofline for a step `first` refuses."""

    def __init__(self, first: CostBackend, roofline: CostBackend) -> None:
        if first.granularity is not roofline.granularity:
            raise ValueError(
                f"a {first.granularity.value}-level backend cannot fall back to "
                f"a {roofline.granularity.value}-level one: fallback runs only "
                "inside one granularity"
            )
        self.first = first
        self.roofline = roofline

    @property
    def granularity(self) -> Granularity:
        return self.first.granularity

    @property
    def stage_share(self) -> tuple[float, float] | None:
        """A pipeline stage's share of the stack, the first backend's; None
        where the first prices a whole step."""
        return getattr(self.first, "stage_share", None)

    @property
    def stage(self) -> tuple[int, int] | None:
        """The pipeline stage the first backend prices, its rank and the
        pipeline's width; None where the first states none."""
        return getattr(self.first, "stage", None)

    @property
    def law(self):
        """The law the first backend prices by, None where it has none: what a
        runner reads off a law beside its prices (a group's waits, copy
        contention, a stage's drafter) holds under the fallback too."""
        return getattr(self.first, "law", None)

    def all_gather_s(self, rows: int) -> float:
        """A pipeline stage's all-gather of a sharded tensor, priced by the
        first backend, or by the roofline where the first prices none."""
        return getattr(self.first, "all_gather_s", self.roofline.all_gather_s)(rows)

    def price(self, batch_view: BatchView) -> StepCost:
        """The first backend's step, or the roofline's with the first's
        declines stated on each of its terms that carries seconds. The roofline
        prices some parts at 0 s, such as a drafter's on a step it runs nothing
        on, and a decline stated on a 0-second term reads as a refusal priced at
        nothing (`CostTerm`); a step whose every term is 0 s still raises so."""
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
            draft_terms=[stated(t) for t in cost.draft_terms],
        )

    def describe(self) -> str:
        return f"{self.first.describe()}; below it, {self.roofline.describe()}"

    def least_output_step_s(self) -> float:
        """The lesser of its two backends': either may price a step."""
        return min(
            self.first.least_output_step_s(), self.roofline.least_output_step_s()
        )
