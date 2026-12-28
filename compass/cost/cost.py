# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The cost of one step, and the parts it was built from.

A `StepCost` does not store a total. `seconds` is folded from `terms` on every
read, and the breakdown is re-checked on every read rather than only at
construction, so the whole cannot come to disagree with its parts by any route
that leaves the object itself in place. Subclassing is refused where it would
shadow the total, the terms or the rows, because a subclass needs no bypass at
all to return one number while its breakdown says another.

An empty breakdown is refused outright. The failure behind that is the mean of
an empty sample, which is not an error, is not approximately zero, and is
exactly 0.0 -- a precise and entirely fictional answer that reads as a fast
step rather than as a missing model. The same shape is refused one layer up:
`ProvenanceMix` will not divide by an empty run, because "nothing fell back"
and "nothing recorded" would otherwise be the same number, and it is the
reassuring one.

Every addition of seconds in this module goes through `fold_seconds`: a left
fold from 0.0 over values in the order given, with `fold_step` as its one-step
form for running totals. The only `+` outside them counts whole steps and
reasons, which are integers. Float addition is not associative, so two readers
who sum the same terms in different orders get different bits, and a run that
has to be reproducible cannot leave that to whoever writes the next summing
loop. Routing every sum through one function is what makes the order a
property of the module rather than a coincidence that holds until someone
adds a `+`.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.shape import BatchView


def fold_seconds(values: Iterable[float]) -> float:
    """Sum in the given order, left fold from 0.0.

    The only summation this package performs, so that a total and a check of
    that total agree bit for bit.
    """
    total = 0.0
    for value in values:
        total += value
    return total


def fold_step(total: float, value: float) -> float:
    """One step of the same fold, for a running total kept across calls."""
    return fold_seconds((total, value))


def fold_parts(parts: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Seconds by name, each name's folded in the order given."""
    grouped: dict[str, list[float]] = {}
    for p in parts:
        for name, seconds in p.items():
            grouped.setdefault(name, []).append(seconds)
    return {name: fold_seconds(s) for name, s in grouped.items()}


@dataclass(frozen=True)
class CostTerm:
    """One labelled part of a step's cost.

    Terms are flat. A backend that wants a hierarchy spells it in the name --
    `attention.decode` under `attention` -- rather than nesting, because the
    consumers of a breakdown want to group and sum, not to walk a tree.

    `by_bound` is a roofline term's seconds by the part of its prices that set
    them (`work.parts`), summing to `seconds`; empty when no roofline part
    sets them, as for a measured price or an overlapped step.
    """

    name: str
    seconds: float
    provenance: Provenance
    by_bound: Mapping[str, float] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("a cost term must be named")
        if not isinstance(self.provenance, Provenance):
            raise TypeError(
                f"{self.name}: provenance is required, got {self.provenance!r}"
            )
        if not math.isfinite(self.seconds):
            raise ValueError(f"{self.name}: {self.seconds} is not a finite duration")
        if self.seconds < 0.0:
            raise ValueError(f"{self.name}: {self.seconds} s is negative")
        if self.provenance.fell_through and self.seconds <= 0.0:
            raise ValueError(
                f"{self.name}: a refusal was priced at {self.seconds} s. Something "
                "declined and the stand-in charged nothing, which removes the step "
                "from the schedule while still reporting it as priced."
            )
        parts = fold_seconds(self.by_bound.values())
        if self.by_bound and not math.isclose(parts, self.seconds, rel_tol=1e-9):
            raise ValueError(
                f"{self.name}: its parts {dict(self.by_bound)} sum to {parts} s, "
                f"not its {self.seconds} s"
            )

    @property
    def refusals(self) -> tuple[Refusal, ...]:
        return self.provenance.refusals


def _checked(terms: Sequence[CostTerm]) -> tuple[CostTerm, ...]:
    """The breakdown, or the reason it is not one. Run at build and at read."""
    terms = tuple(terms)
    if not terms:
        raise ValueError(
            "a step cost with no terms is an aggregate with no decomposition; "
            "name at least one part, even if the model has only one"
        )
    seen: set[str] = set()
    for term in terms:
        if not isinstance(term, CostTerm):
            raise TypeError(f"not a cost term: {term!r}")
        if term.name in seen:
            raise ValueError(
                f"duplicate term {term.name!r}: a breakdown is read by name"
            )
        seen.add(term.name)
    return terms


def _every(cost: StepCost) -> tuple[CostTerm, ...]:
    """`cost.terms` then `cost.draft_terms`, checked."""
    return _checked((*cost.terms, *cost.draft_terms))


def _by_method(every: Sequence[CostTerm]) -> dict[tuple[Method, bool], float]:
    """`every`'s seconds by (method, validated), each group folded in order."""
    grouped: dict[tuple[Method, bool], list[float]] = {}
    for term in every:
        key = (term.provenance.method, term.provenance.validated)
        grouped.setdefault(key, []).append(term.seconds)
    return {key: fold_seconds(vals) for key, vals in grouped.items()}


@dataclass(frozen=True)
class StepCost:
    """What one step costs, and what that cost is made of.

    Construct it from its parts. There is no constructor that takes a total,
    because a total that can be set independently of the parts is a total that
    will eventually disagree with them.

    `treatments` names each assumed treatment the step was priced under: a
    factor that moves cost and that no feature of the query carries. It
    belongs to the query, so no term's method changes with it.

    `terms` are the target's device work; `draft_terms` a speculative
    drafter's, which runs after the target's. A name is used once across both.

    `segments`, where the backend states them (an op-level step), are the
    target's seconds in run order cut at its DP group's exchanges: before the
    first, the first exchange's own, from it to the next, and so on past the
    last, 2n + 1 for n exchanges (`exchange_waits`).
    """

    terms: tuple[CostTerm, ...]
    treatments: tuple[str, ...]
    draft_terms: tuple[CostTerm, ...]
    segments: tuple[float, ...]

    def __init__(
        self,
        terms: Sequence[CostTerm],
        treatments: Sequence[str] = (),
        draft_terms: Sequence[CostTerm] = (),
        segments: Sequence[float] = (),
    ) -> None:
        object.__setattr__(self, "terms", tuple(terms))
        object.__setattr__(self, "treatments", tuple(treatments))
        object.__setattr__(self, "draft_terms", tuple(draft_terms))
        object.__setattr__(self, "segments", tuple(map(float, segments)))
        _every(self)

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Refuse a subclass that shadows anything this class reports.

        Overriding a reader needs no bypass and defeats every check here: the
        object is valid, the breakdown is real, and the answer returned has
        nothing to do with it. `seconds` is the obvious one; `fell_back` is
        the dangerous one, because hiding it makes a run report no fallback
        steps over steps a fallback priced.

        The protected set is read off this class rather than listed, so a
        reader added later is covered the day it is added and not the day
        somebody remembers to extend a tuple.
        """
        super().__init_subclass__(**kwargs)
        owned = {
            name
            for name in (*vars(StepCost), *StepCost.__annotations__)
            if not name.startswith("_")
        }
        shadowed = sorted(owned & set(cls.__dict__))
        if shadowed:
            raise TypeError(
                f"{cls.__name__} redefines {', '.join(shadowed)}; an answer that does "
                "not come from the terms is the thing this class exists to prevent"
            )

    @property
    def seconds(self) -> float:
        """The total, folded from the terms in their stored order."""
        return fold_seconds(term.seconds for term in _every(self))

    @property
    def target_seconds(self) -> float:
        """The fold of `terms`."""
        return fold_seconds(t.seconds for t in _every(self)[: len(self.terms)])

    @property
    def draft_seconds(self) -> float:
        """The fold of `draft_terms`."""
        return fold_seconds(t.seconds for t in _every(self)[len(self.terms) :])

    @property
    def refusals(self) -> tuple[Refusal, ...]:
        """Every refusal behind this step, term order then chain order."""
        return tuple(r for term in _every(self) for r in term.refusals)

    @property
    def fell_back(self) -> bool:
        """Whether a fallback priced some term after a source declined it."""
        return any(t.provenance.fell_through for t in _every(self))

    @property
    def fallback_seconds(self) -> float:
        """Seconds priced by a fallback after something declined.

        Reported alongside the count because they answer different questions:
        a run can fall back on 2% of its steps and 40% of its time.
        """
        return fold_seconds(
            t.seconds for t in _every(self) if t.provenance.fell_through
        )

    def seconds_by_method(self) -> Mapping[tuple[Method, bool], float]:
        """Seconds grouped by (method, validated), terms in stored order.

        Each group is the fold of its own terms, in the order they appear in
        the breakdown. Grouping re-associates, so folding these group totals
        is a *different* sum from `seconds` and is not bit-equal to it: three
        terms of 0.1, 0.2 and 0.15 whose first and third share a group fold
        flat to 0.45000000000000007 and grouped to 0.45. The mixture is for
        reporting how the time was obtained. `rows()` is the view that
        re-folds to the total, and is what a reader checks a total against.
        """
        return _by_method(_every(self))

    def rows(self) -> tuple[tuple[str, float, str], ...]:
        """The breakdown as an artifact writes it: name, seconds, provenance."""
        return tuple((t.name, t.seconds, str(t.provenance)) for t in _every(self))


#: The most segments a rank's step states to its DP group (`exchange_waits`):
#: a finishing V4.1-Flash prefill meets 80 exchanges, 161 segments.
SEGMENTS = 510


class GroupRefused(ValueError):
    """A DP group step whose ranks' segments do not meet (`exchange_waits`)."""


def exchange_waits(
    segments: Mapping[int, Sequence[float]],
    idle: Iterable[int] = (),
    tail: bool = False,
) -> dict[int, float]:
    """By rank, what each rank of a DP group waits beyond its own seconds when
    the group meets at each of its exchanges (lockstep Ruling, #5075): the sum
    over segments of the largest rank's seconds, each exchange's own price
    among them, less the rank's own sum. `segments` are each rank's
    (`StepCost.segments`), `idle` the DP dummies, `tail` whether some rank
    finishes a prompt (`BatchView.group_tail`).

    The group meets the exchanges of its rank that meets the most of them.
    Where `tail` holds, a rank whose graph skips the finishing layers joins
    their exchanges with nothing to run; a dummy, whose graph holds them,
    runs only as many as the rank that meets the most. Ranks that are not
    dummies meeting two numbers of exchanges with no `tail`, or more than two
    with one, or a rank stating no segments, raise `GroupRefused`."""
    if any(not s or len(s) % 2 == 0 for s in segments.values()):
        raise GroupRefused("a rank of the DP group states no segments")
    met, idle = {rank: len(s) // 2 for rank, s in segments.items()}, set(idle)
    busy = {met[rank] for rank in met if rank not in idle} or set(met.values())
    if len(busy) > (2 if tail else 1):
        raise GroupRefused(
            f"the DP group's ranks meet {sorted(met.values())} exchanges"
        )
    n = max(busy)
    legs = [
        (*s[: 2 * n + 1], *(0.0,) * (2 * n + 1 - len(s))) for s in segments.values()
    ]
    top = fold_seconds(max(leg) for leg in zip(*legs))
    return {rank: top - fold_seconds(s) for rank, s in segments.items()}


#: The treatment of a DP dummy forward that replays no graph beside a peer
#: holding a request, priced 0 s.
EAGER_DP_DUMMY = "eager DP dummy"
#: The treatment of a decode that replays no graph while a DP peer prefills, 0 s.
EAGER_DECODE_BESIDE_PREFILL = "eager decode beside prefill"


def eager_beside_peer(view: BatchView, source: str) -> StepCost | None:
    """0 s, under its treatment, for a DP dummy forward or a decode while a peer
    prefills that replays no graph; None for any other step. The group's
    device-end max already carries the peer it waits on, which a dummy of a
    group every rank of which is idle (`idle_group`) does not have."""
    if view.prefill or view.graph_rows is not None:
        return None
    if view.dp_dummy:
        name, treatment = "dp_dummy", EAGER_DP_DUMMY
        note = "real DP records give an eager dummy its busiest peer's device time"
    elif view.group_prefills:
        name, treatment = "decode_beside_prefill", EAGER_DECODE_BESIDE_PREFILL
        note = "unchecked: ends before its slowest prefilling peer; #2655 removes it"
    else:
        return None
    said = Provenance(Method.DECLARED, "0 s", source, note=note)
    return StepCost([CostTerm(name, 0.0, said)], (treatment,))


#: The treatment of a decode-phase DP dummy whose whole group is idle, priced
#: at the law's `IDLE_GROUP` where the law holds no vector for its rung.
IDLE_DP_GROUP = "idle DP group dummy"


#: The step linear law's term (`fit.host.idle_group`) for the device seconds an `IDLE_DP_GROUP` step takes: the mean
#: over its records' DP ranks of each rank's median of such steps' forward entry to exit, at the law's top beside
#: ``decode``. Unpriced, a producer's idle group steps without the clock moving, while its sends wait on the clock for
#: their own time, and the run never advances.
IDLE_GROUP = "idle_group_s"


def idle_group(view: BatchView, dp: int) -> bool:
    """Whether `view` is a decode-phase DP dummy forward that every rank of its
    group of `dp` runs (`group_dummies`), no rank holding a request: a P/D
    producer's group stepping while its sends finish, whose decodes are all
    such steps once its requests leave at their first token."""
    return not view.prefill and view.dp_dummy and dp >= 2 and view.group_dummies >= dp


def idle_group_dummy(
    view: BatchView, dp: int, seconds: float | None, detail: str, source: str
) -> StepCost | None:
    """`seconds`, a law's `IDLE_GROUP` fitted on the records `detail` names,
    estimated and unvalidated, as no held-out hull bounds it, under its
    treatment, for a dummy of an idle group of `dp` (`idle_group`), whether it
    replays a graph or runs eagerly. A record's dummies give no rung vector a
    sample, so no law fitted on that side holds one for their rung; None for
    any other step, or without a term."""
    if seconds is None or not idle_group(view, dp):
        return None
    said = Provenance(Method.ESTIMATED, detail, source)
    return StepCost([CostTerm("idle_dp_group", seconds, said)], (IDLE_DP_GROUP,))


#: The host laws' term (`fit.host.idle_period`) for the seconds an idle-group dummy step (`IDLE_DP_GROUP`) takes in all,
#: from its forward's entry to the engine loop's next input pull, as its records time it: its device time stays
#: `IDLE_GROUP`'s, and the rest is its engine loop after the forward (`HostDeviceRecurrence`: its ``E_out``, or its
#: ``W_post`` where the host laws run no ``E_out``). Such a step then asks the host laws for no segment, so a producer's
#: host entry, which holds no decode law (its decodes are all these steps), no longer refuses it and charges its loop 0.
#: Host laws without it refuse the step's segments. #734's cell B P (DP2): the real loop takes 5.42 ms a step on the
#: calibration records (mean over 11 lanes of cal and hi, whole-group idle steps back to back; p50 5.15, p99 8.9 ms),
#: the forward 4.5 ms of it.
IDLE_GROUP_PERIOD = "idle_group_period_s"


#: The treatment of a DP rank's dummy forward at a prefill step that produces output, whose draft law prices no draft
#: there because its prefill vector prices the draft-KV pass among the target's terms (``output_prefill_kv``) and a
#: dummy runs none (`step_linear`): under `DP_DUMMY_NO_DRAFT_ENV` it keeps its target's own price, its draft 0 s, where
#: the step would otherwise be refused as one that prices no draft and charged 0 s of device. A real dummy's draft-KV
#: window there is microseconds (#734's cell B P: 6 us beside a 574 ms target).
DP_DUMMY_NO_DRAFT = "DP dummy with no draft"
#: A run's switch (opt-in; unset or ``0``: as before), ``1`` to price `DP_DUMMY_NO_DRAFT`'s steps.
DP_DUMMY_NO_DRAFT_ENV = "COMPASS_DP_DUMMY_NO_DRAFT"


def dp_dummy_no_draft() -> bool:
    """Whether `DP_DUMMY_NO_DRAFT_ENV` is on; raises on a value but 0 or 1."""
    value = os.environ.get(DP_DUMMY_NO_DRAFT_ENV, "0") or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{DP_DUMMY_NO_DRAFT_ENV}={value} is not 0 or 1")
    return value == "1"


#: How a run summary groups seconds: a method each, estimated seconds split
#: into validated (`estimated`) and not (`unvalidated`).
GROUPS = ("analytical", "declared", "measured", "estimated", "unvalidated")


def group(method: Method, validated: bool) -> str:
    """The `GROUPS` entry of a (method, validated) key."""
    unvalidated = method is Method.ESTIMATED and not validated
    return "unvalidated" if unvalidated else method.value


class ProvenanceMix:
    """The mixture a run reports, accumulated one step at a time.

    Steps a fallback priced after a source declined are counted three ways:
    how many, what fraction of steps, and what fraction of predicted seconds.
    The reason counts say which measurement would close the gap.

    A mix with nothing in it has no fractions. Returning 0.0 would make a run
    that recorded no steps indistinguishable from one no fallback priced, and
    of the two readings the wrong one is the reassuring one. Ask `is_empty`
    first, or let the refusal say so.
    """

    def __init__(self) -> None:
        self.steps = 0
        self.seconds = 0.0
        self.fallback_steps = 0
        self.fallback_seconds = 0.0
        #: Steps with a term its source extrapolated past its support domain.
        self.extrapolated_steps = 0
        self._method_seconds: dict[tuple[Method, bool], float] = {}
        self._method_steps: dict[tuple[Method, bool], int] = {}
        self._reasons: dict[tuple[str, str], int] = {}
        #: Steps priced under each assumed treatment, by its name.
        self.treatments: Counter[str] = Counter()

    def record(self, step: StepCost) -> None:
        # One check of the breakdown; each reading below is the one `step`'s
        # reader of that name folds from it.
        every = _every(step)
        self.steps += 1
        self.treatments.update(step.treatments)
        self.seconds = fold_step(self.seconds, fold_seconds(t.seconds for t in every))
        self.extrapolated_steps += any(t.provenance.extrapolated for t in every)
        fell = [t for t in every if t.provenance.fell_through]
        if fell:
            self.fallback_steps += 1
            self.fallback_seconds = fold_step(
                self.fallback_seconds, fold_seconds(t.seconds for t in fell)
            )
        for key, seconds in _by_method(every).items():
            self._method_seconds[key] = fold_step(
                self._method_seconds.get(key, 0.0), seconds
            )
            self._method_steps[key] = self._method_steps.get(key, 0) + 1
        refusals = (r for term in every for r in term.refusals)
        for key in dict.fromkeys((r.source, r.reason) for r in refusals):
            self._reasons[key] = self._reasons.get(key, 0) + 1

    @property
    def is_empty(self) -> bool:
        return self.steps == 0

    @property
    def fallback_step_fraction(self) -> float:
        if self.steps == 0:
            raise ValueError(
                "no steps were recorded, so there is no fallback fraction of them; "
                "0.0 here would read as a run no fallback priced"
            )
        return self.fallback_steps / self.steps

    @property
    def fallback_second_fraction(self) -> float:
        if self.seconds <= 0.0:
            raise ValueError(
                f"no predicted seconds were recorded over {self.steps} step(s), so "
                "there is no fallback fraction of them; 0.0 here would read as a "
                "run no fallback priced"
            )
        return self.fallback_seconds / self.seconds

    def seconds_by_method(self) -> Mapping[tuple[Method, bool], float]:
        """Seconds by (method, validated)."""
        return dict(self._method_seconds)

    def steps_by_method(self) -> Mapping[tuple[Method, bool], int]:
        """Steps with at least one term of each (method, validated)."""
        return dict(self._method_steps)

    def reasons(self) -> Mapping[tuple[str, str], int]:
        """Distinct (source, reason) pairs with the number of steps each hit."""
        return dict(self._reasons)
