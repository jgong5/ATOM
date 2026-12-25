# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The interface a cost backend implements.

Two methods. `price` prices one step; `describe` says what this backend is,
in a line that goes into the run record so a result can be read a month later.

`batch_view` is a projection of the scheduled batch, prepared by the caller --
plain numbers and sequences, no engine objects. That is the whole reason this
package imports nothing from the rest of ATOM: a backend is then testable on a
machine with no accelerator and no engine, and the fields it depends on are
visible in the projection rather than reachable by attribute from anywhere in
the scheduler. The projection's shape belongs to the caller that builds it, so
it is not named here.

Whoever defines that shape inherits an obligation with it, because the
no-engine-imports property belongs to a package and not to a type. The test
that enforces it reads the files under this package and nothing else: a
projection defined here is covered automatically, and one defined anywhere
else is covered by nobody until its own package's tests assert the same thing
over its own sources. A projection that reaches an engine type for one field
is a projection that can only be built where the engine imports, which defeats
the reason it exists.

`least_output_step_s` states the least device time the backend charges a
step that produces output, 0 s unless a backend states more: a decode lead
(`compass.engines.atom.topology.mark_decode_lead`) holds a prefill engine's
finishing outputs that far past its pull.

`granularity` says what the backend prices as one unit, a whole step or the
ops in it, which is a different axis from where each answer inside it came
from. An op-level backend still answers an unpriced leaf analytically; the
granularity records the unit and the provenance records what happened.
"""

from __future__ import annotations

import abc
import enum
import os
from collections.abc import Mapping
from typing import Any

from compass.cost.cost import StepCost

#: The step-linear prefill terms of a rank's attention over its rows' cached
#: history (`step_linear`'s query_cached, history and query_square columns).
HISTORY_TERMS = frozenset(
    {"prefill.query_cached", "prefill.history", "prefill.query_square"}
)
#: ``k`` of the phase-wise group rule (unset or 0: off): a DP group's prefill
#: step waits on each rank, beyond its own price, ``k`` x (the group's largest
#: seconds of attention over cached history less the rank's own)
#: (`phase_waits`, `runner.overrides.history_phase_wait`).
PHASE_MAX_ENV = "COMPASS_PREFILL_PHASE_MAX"


def phase_max() -> float:
    """The phase-wise group rule's ``k`` this process's environment states
    (`PHASE_MAX_ENV`), 0 when off."""
    return float(os.environ.get(PHASE_MAX_ENV) or 0)


def phase_waits(history: Mapping, k: float) -> dict:
    """By rank of `history`, each rank's seconds of attention over its rows'
    cached history, its wait under the phase-wise group rule: ``k`` x (the
    group's largest less its own)."""
    top = max(history.values(), default=0.0)
    return {rank: k * (top - own) for rank, own in history.items()}


class Granularity(enum.Enum):
    """What a backend prices as one unit."""

    STEP = "step"
    OP = "op"


class CostBackend(abc.ABC):
    """Turns a projected batch into a duration with its decomposition."""

    #: The names of its target terms that price a rank's attention over its
    #: rows' cached history, which a DP group's prefill waits for apart from
    #: the rest under the phase-wise group rule (`phase_waits`): the
    #: step-linear model's, unless a backend states its own.
    history_terms: frozenset[str] = HISTORY_TERMS

    @property
    @abc.abstractmethod
    def granularity(self) -> Granularity:
        """What this backend prices as one unit."""

    @abc.abstractmethod
    def price(self, batch_view: Any) -> StepCost:
        """Price one step.

        Returns a `StepCost`, which carries its breakdown by construction.
        Raises `CostRefused` when nothing can price the step: a backend asked
        about something it has no basis for refuses by name and does not
        substitute a number, however plausible one would look.
        """

    @abc.abstractmethod
    def describe(self) -> str:
        """One line naming this backend and what it is answering from."""

    def least_output_step_s(self) -> float:
        """The least device seconds this backend charges a step that produces
        output; 0 s, nothing stated, unless a backend states more."""
        return 0.0
