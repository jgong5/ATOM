# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A what-if: each forward's device seconds times a factor, by its kind or side.

The run file's `KEY` maps ``prefill``, ``decode`` or both to a factor above 0
and not 1 (`checked`). `DeviceTimeFactorBackend` prices a step by the backend
it wraps and multiplies every term of it, the target's and the drafter's, by
the factor its forward takes, each such term then `declared`, its note naming
the factor. A forward takes its P/D side's factor (`Deployment.side`). With no
side, a forward with a prefill row takes the prefill factor, a middle chunk
among them; a DP rank's dummy forward takes the prefill factor at a step its
group prefills and the decode factor at any other; every other forward takes
the decode factor. A kind or side the key does not name keeps its device time.

Host segments, hops, the KV link and the Store are priced outside a backend,
and so is a pipeline stage's all-gather of what it receives, which this
backend answers as the one it wraps: each keeps its price.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import CostTerm, StepCost
from compass.cost.json_file import finite
from compass.cost.provenance import Method
from compass.cost.shape import BatchView

#: The run-file key, a what-if.
KEY = "device_time_factor"
#: The kinds it names a factor for, each a P/D side's too.
KINDS = ("prefill", "decode")
#: The kind of each P/D side (`Deployment.side`).
SIDES = {"P": "prefill", "D": "decode"}


def checked(factors: object, key: str = KEY) -> dict[str, float]:
    """`factors`, the run file's `key`, as each kind it names with its factor;
    refused, naming `key` and why, unless it names one or both of `KINDS` and
    nothing else, each factor as `checked_factor` takes it."""
    if not isinstance(factors, Mapping) or not factors:
        raise ValueError(
            f"{key} is {factors!r}; it maps prefill, decode or both to a factor"
        )
    if other := [k for k in factors if k not in KINDS]:
        raise ValueError(
            f"{key} names {', '.join(map(repr, other))}; it takes "
            f"{' and '.join(KINDS)}"
        )
    return {k: checked_factor(factors[k], key, k) for k in KINDS if k in factors}


def checked_factor(factor: object, key: str = KEY, kind: str | None = None) -> float:
    """`factor`, of the run file's `key`, `kind`'s where `kind` names it, as a
    float; refused, naming both, unless a finite number above 0 and not 1,
    which would take no effect."""
    number = isinstance(factor, (int, float)) and not isinstance(factor, bool)
    if not (number and finite(factor) and factor > 0 and factor != 1):
        named = f"{kind}={factor!r}" if kind else repr(factor)
        raise ValueError(
            f"{key} {named}: a factor is a number above 0, and not 1, which "
            "would take no effect"
        )
    return float(factor)


class DeviceTimeFactorBackend(CostBackend):
    """`inner`, each forward's device seconds times its factor of `factors`,
    the run file's `KEY`, on the P/D `side` given, or by kind with none."""

    def __init__(
        self, inner: CostBackend, factors: object, side: str | None = None
    ) -> None:
        self.inner = inner
        self.factors = checked(factors)
        self.side = side

    def __getattr__(self, name: str):
        """What a caller reads of the backend beside its price, as a
        fallback's ``first``, a law's ``law`` or a pipeline stage's
        ``stage_share``, ``stage`` and ``all_gather_s``: the inner backend's."""
        if name == "inner":  # not set yet, as while a copy is built
            raise AttributeError(name)
        return getattr(self.inner, name)

    @property
    def granularity(self) -> Granularity:
        return self.inner.granularity

    def _kind(self, view: BatchView) -> str:
        """The kind whose factor `view`'s forward takes."""
        if self.side is not None:
            return SIDES[self.side]
        prefills = view.group_prefills if view.dp_dummy else bool(view.prefill)
        return "prefill" if prefills else "decode"

    def price(self, batch_view: BatchView) -> StepCost:
        """The inner backend's step, each term times the factor its forward
        takes and declared; as it is where that kind has none."""
        cost = self.inner.price(batch_view)
        kind = self._kind(batch_view)
        if (factor := self.factors.get(kind)) is None:
            return cost
        note = f"device seconds times {kind}={factor:g}, a {KEY} what-if"

        def scaled(term: CostTerm) -> CostTerm:
            said = term.provenance
            provenance = dataclasses.replace(
                said,
                method=Method.DECLARED,
                validated=False,
                note=f"{said.note}; {note}" if said.note else note,
            )
            return dataclasses.replace(
                term,
                seconds=term.seconds * factor,
                provenance=provenance,
                by_bound={k: s * factor for k, s in term.by_bound.items()},
            )

        return StepCost(
            [scaled(t) for t in cost.terms],
            cost.treatments,
            [scaled(t) for t in cost.draft_terms],
            [s * factor for s in cost.segments],
        )

    def describe(self) -> str:
        named = ", ".join(f"{k}={f:g}" for k, f in self.factors.items())
        return f"{self.inner.describe()}; its device seconds times {named}"

    def least_output_step_s(self) -> float:
        """The inner backend's times the least factor this one applies, 1 for
        a kind not named: its side's alone, or with no side either kind's."""
        kinds = [SIDES[self.side]] if self.side is not None else KINDS
        least = min(self.factors.get(k, 1.0) for k in kinds)
        return self.inner.least_output_step_s() * least
