# SPDX-License-Identifier: MIT
"""Published step curves of a deployment, stated assumed: a declared answer
inside each curve's measured hull, the step roofline everywhere else.

A prototype for wuhuikx/LLM-Booster#953 item 2 (the MI455X scenarios), behind
`compass run --external-curves FILE` and the run file's `KEY`. Nothing here
runs unless a run file names that key.

The step grid (design `17`) prices from points Compass measured on its own
bench, with `07` D43's fingerprint; a curve here is what another team
published of its own deployment on the device: a step time measured on its
real server at a few batch shapes, or a linear fit it made over such steps.
Compass did not measure it, at Compass's stack, so the answer is `declared`
(`02` D11: an input observed on another subject, here another engine config
and stack), its note naming the source and the measurement that replaces it.

A document holds `curves`, each one grid kind of one side of a deployment:

- ``name``, unique in the document;
- ``kind``: ``decode``, ``prefill_output`` or ``prefill_no_output``, the step
  grid's three kinds (`17` D100); a step of another kind, or of mixed phases,
  is declined;
- ``applies_to``: the resolved engine facts a process must have for the curve
  to be its own (`engines.atom.run.external_curves.facts`). ``pd_side`` (``P``,
  ``D`` or null) selects the processes it is for; every other fact must then
  equal the process's, or the run refuses, naming each fact that differs;
- ``value``: ``period``, the server's step cycle, host time included, which
  only a run that charges no host time may take, or ``device``, the forward's
  device time;
- ``form``: ``{"points": {"axis": A, "at": [[x, seconds], ...]}}``, piecewise
  linear along one coordinate through the measured points, x strictly
  increasing; or ``{"linear": {"intercept_s": c, A: slope_s, ...}}``, the
  source's own linear fit over coordinates;
- ``hull``: ``{A: [lo, hi], ...}``, inclusive, over every coordinate the form
  reads and any other it bounds; a step whose coordinate lies outside it is
  declined, never extrapolated. A points form's hull lies inside its points;
- ``hull_origin``: per hull coordinate, ``measured``, or ``assumed: <why>``
  where the source states no range;
- ``source``: ``url``, ``by``, ``posted``, ``stack``, ``machine``,
  ``deployment`` and ``how`` (what the number is and how it was taken), each
  non-empty;
- ``assumed``: why the curve stands in, and ``successor``: what replaces it.

The coordinates of a step, on its own rank (`COORDINATES`): ``requests``, its
rows; ``rung``, its replayed graph's width, else its rows; ``tokens``, the
query tokens it computes; ``context_mtokens``, its rows' context, millions;
``mean_context_ktokens``, a row's mean context, thousands; and
``cached_ktokens``, its rows' cached context, thousands. Under a DP group each
rank prices its own rows, and the group runs at its slowest rank, so a curve
fitted on the busiest rank's rows prices each rank at its own.

A step the curve answers is one total. Under a drafter the roofline's target
and draft split of the same batch divides it (`SPLIT`), an assumed treatment
each step names, so the step still carries the draft term every speculative
step owes (`14` D83).
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import CostTerm, StepCost
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView
from compass.pricing.roofline.step_roofline import StepFallbackBackend

#: The run file's key, and `compass run`'s flag, of a document of curves.
KEY = "external_curves"
#: The document's version field and the version this reads.
VERSION = ("external_step_curves", 1)
#: The grid kinds a curve prices (`17` D100).
KINDS = ("decode", "prefill_output", "prefill_no_output")
#: What a curve's value is.
VALUES = ("period", "device")
#: The source fields every curve states.
SOURCE = ("url", "by", "posted", "stack", "machine", "deployment", "how")
#: A curve's fields.
FIELDS = (
    "name",
    "kind",
    "applies_to",
    "value",
    "form",
    "hull",
    "hull_origin",
    "source",
    "assumed",
    "successor",
)
#: The name every answer and decline is sourced to.
NAME = "external-curve"
#: The treatment a step under a drafter is priced under.
SPLIT = "external curve: target and draft split at the step roofline's ratio"


def _requests(view: BatchView) -> float:
    return float(len(view.requests))


def _rung(view: BatchView) -> float:
    return float(view.capture_rung or len(view.requests))


def _tokens(view: BatchView) -> float:
    return float(sum(r.query_tokens for r in view.requests))


def _context(view: BatchView) -> float:
    return sum(r.context_tokens for r in view.requests) / 1e6


def _mean_context(view: BatchView) -> float:
    return sum(r.context_tokens for r in view.requests) / len(view.requests) / 1e3


def _cached(view: BatchView) -> float:
    return sum(r.cached_tokens for r in view.requests) / 1e3


#: Each coordinate a curve may read or bound, from a rank's view.
COORDINATES = {
    "requests": _requests,
    "rung": _rung,
    "tokens": _tokens,
    "context_mtokens": _context,
    "mean_context_ktokens": _mean_context,
    "cached_ktokens": _cached,
}


class CurveRefusal(ValueError):
    """A curves document that does not read, naming the curve and the field."""


def _need(ok: bool, where: str, why: str) -> None:
    if not ok:
        raise CurveRefusal(f"{where}: {why}")


def _number(value, where: str) -> float:
    _need(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        where,
        f"{value!r} is not a number",
    )
    _need(math.isfinite(value), where, f"{value!r} is not finite")
    return float(value)


@dataclass(frozen=True)
class Curve:
    """One published curve, read and checked (`read`)."""

    name: str
    kind: str
    applies_to: Mapping
    value: str
    axis: str | None
    points: tuple[tuple[float, float], ...]
    intercept_s: float
    slopes: Mapping[str, float]
    hull: Mapping[str, tuple[float, float]]
    hull_origin: Mapping[str, str]
    source: Mapping[str, str]
    assumed: str
    successor: str

    @property
    def reads(self) -> tuple[str, ...]:
        """The coordinates the form reads."""
        return (self.axis,) if self.axis else tuple(self.slopes)

    def at(self, coords: Mapping[str, float]) -> float:
        """The form at `coords`, inside the hull (`outside`)."""
        if self.axis:
            xs = [x for x, _ in self.points]
            x = coords[self.axis]
            i = min(max(bisect.bisect_left(xs, x), 1), len(xs) - 1)
            (x0, y0), (x1, y1) = self.points[i - 1], self.points[i]
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return self.intercept_s + sum(s * coords[a] for a, s in self.slopes.items())

    def outside(self, coords: Mapping[str, float]) -> str | None:
        """Why `coords` lie outside the hull, by coordinate and side, or None."""
        for axis, (lo, hi) in self.hull.items():
            if coords[axis] < lo:
                return f"{axis} below the curve's hull [{lo:g}, {hi:g}]"
            if coords[axis] > hi:
                return f"{axis} above the curve's hull [{lo:g}, {hi:g}]"
        return None

    def note(self) -> str:
        """A declared answer's note: the assumption, its origin and successor."""
        s = self.source
        return (
            f"assumed: {self.assumed}; origin: {s['url']} ({s['by']}, "
            f"{s['posted']}; {s['machine']}; {s['stack']}; {s['deployment']}; "
            f"{s['how']}); successor: {self.successor}"
        )


def _form(raw, where: str):
    _need(isinstance(raw, Mapping) and len(raw) == 1, where, "one of points, linear")
    (name, body), = raw.items()
    _need(name in ("points", "linear"), where, f"{name!r} is not points or linear")
    _need(isinstance(body, Mapping), where, f"{name} is not a mapping")
    if name == "points":
        _need(set(body) == {"axis", "at"}, where, "points states axis and at")
        axis = body["axis"]
        _need(axis in COORDINATES, where, f"axis {axis!r} is not a coordinate")
        at = body["at"]
        _need(isinstance(at, Sequence) and len(at) >= 2, where, "at holds 2+ points")
        points = []
        for p in at:
            _need(isinstance(p, Sequence) and len(p) == 2, where, f"{p!r} is no [x, s]")
            x, s = (_number(v, where) for v in p)
            _need(s > 0, where, f"a point's seconds {s} are not positive")
            points.append((x, s))
        xs = [x for x, _ in points]
        _need(all(a < b for a, b in zip(xs, xs[1:])), where, "x strictly increases")
        return axis, tuple(points), 0.0, {}
    _need("intercept_s" in body, where, "linear states intercept_s")
    slopes = {k: _number(v, f"{where}.{k}") for k, v in body.items()}
    intercept = slopes.pop("intercept_s")
    _need(bool(slopes), where, "linear reads at least one coordinate")
    for axis in slopes:
        _need(axis in COORDINATES, where, f"{axis!r} is not a coordinate")
    return None, (), intercept, slopes


def _curve(raw, where: str) -> Curve:
    _need(isinstance(raw, Mapping), where, "a curve is a mapping")
    _need(set(raw) == set(FIELDS), where, f"a curve states exactly {', '.join(FIELDS)}")
    name = raw["name"]
    where = f"curve {name!r}"
    _need(isinstance(name, str) and name.strip(), where, "name is empty")
    _need(raw["kind"] in KINDS, where, f"kind {raw['kind']!r} is not one of {KINDS}")
    _need(raw["value"] in VALUES, where, f"value {raw['value']!r} is not one of {VALUES}")
    applies = raw["applies_to"]
    _need(
        isinstance(applies, Mapping) and "pd_side" in applies,
        where,
        "applies_to states pd_side",
    )
    _need(applies["pd_side"] in ("P", "D", None), where, "pd_side is P, D or null")
    axis, points, intercept, slopes = _form(raw["form"], f"{where} form")
    hull = {}
    _need(isinstance(raw["hull"], Mapping), where, "hull is a mapping")
    for a, span in raw["hull"].items():
        _need(a in COORDINATES, where, f"hull axis {a!r} is not a coordinate")
        _need(isinstance(span, Sequence) and len(span) == 2, where, f"hull {a} is [lo, hi]")
        lo, hi = (_number(v, f"{where} hull {a}") for v in span)
        _need(lo <= hi, where, f"hull {a} has lo {lo} above hi {hi}")
        hull[a] = (lo, hi)
    reads = (axis,) if axis else tuple(slopes)
    for a in reads:
        _need(a in hull, where, f"the form reads {a}, which the hull does not bound")
    if axis:
        lo, hi = hull[axis]
        _need(
            points[0][0] <= lo and hi <= points[-1][0],
            where,
            f"hull {axis} [{lo:g}, {hi:g}] leaves the points "
            f"[{points[0][0]:g}, {points[-1][0]:g}]: a points form interpolates only",
        )
    origin = raw["hull_origin"]
    _need(
        isinstance(origin, Mapping) and set(origin) == set(hull),
        where,
        "hull_origin states each hull coordinate",
    )
    for a, said in origin.items():
        _need(
            said == "measured"
            or (isinstance(said, str) and said.startswith("assumed: ") and said[9:].strip()),
            where,
            f"hull_origin {a} is measured or 'assumed: <why>'",
        )
    source = raw["source"]
    _need(isinstance(source, Mapping), where, "source is a mapping")
    for f in SOURCE:
        _need(
            isinstance(source.get(f), str) and source[f].strip(),
            where,
            f"source states {f}",
        )
    for f in ("assumed", "successor"):
        _need(isinstance(raw[f], str) and raw[f].strip(), where, f"{f} is empty")
    return Curve(
        name=name,
        kind=raw["kind"],
        applies_to=dict(applies),
        value=raw["value"],
        axis=axis,
        points=points,
        intercept_s=intercept,
        slopes=slopes,
        hull=hull,
        hull_origin=dict(origin),
        source={f: source[f] for f in SOURCE},
        assumed=raw["assumed"],
        successor=raw["successor"],
    )


def _overlap(a: Curve, b: Curve) -> bool:
    """Whether two curves' hulls can hold one step: on every coordinate both
    bound, their spans meet."""
    shared = a.hull.keys() & b.hull.keys()
    return all(
        a.hull[k][0] <= b.hull[k][1] and b.hull[k][0] <= a.hull[k][1] for k in shared
    )


def read(document) -> tuple[Curve, ...]:
    """The curves of `document`, each checked, or a `CurveRefusal` naming the
    first that does not read. Two curves of one kind and one ``applies_to``
    whose hulls can hold one step refuse: a step is answered by one source."""
    _need(isinstance(document, Mapping), "the document", "is not a mapping")
    field, version = VERSION
    _need(
        document.get(field) == version,
        "the document",
        f"states {field} {document.get(field)!r}, and this reads {version}",
    )
    _need(set(document) == {field, "curves"}, "the document", f"states {field} and curves")
    raw = document["curves"]
    _need(isinstance(raw, Sequence) and raw, "the document", "holds no curve")
    curves = tuple(_curve(c, f"curve {i}") for i, c in enumerate(raw))
    names = [c.name for c in curves]
    _need(len(set(names)) == len(names), "the document", "names a curve twice")
    for i, a in enumerate(curves):
        for b in curves[i + 1 :]:
            alike = a.kind == b.kind and a.applies_to == b.applies_to
            _need(
                not (alike and _overlap(a, b)),
                f"curves {a.name!r} and {b.name!r}",
                "one kind of one deployment, and their hulls meet",
            )
    return curves


def kind_of(view: BatchView) -> str | None:
    """The grid kind of `view`'s step, or None where it is none of them: a DP
    dummy, a forward that runs no attention, mixed phases, decode rows of two
    widths, or a prefill not saying whether it samples."""
    if view.dp_dummy or view.skips_attention:
        return None
    if len(view.decode) == len(view.requests):
        widths = {r.query_tokens for r in view.decode}
        return "decode" if len(widths) == 1 else None
    if view.decode or view.produces_output is None:
        return None
    return "prefill_output" if view.produces_output else "prefill_no_output"


class ExternalCurveBackend(CostBackend):
    """The curves `curves` of this process's deployment inside their hulls,
    over `roofline`, which splits an answer between target and draft
    (`SPLIT`). Placed first in a `CurveFallback` over the same
    roofline, which prices every step this declines."""

    def __init__(self, curves: Sequence[Curve], roofline: CostBackend) -> None:
        if roofline.granularity is not Granularity.STEP:
            raise ValueError("external curves split by a step-level roofline")
        if not curves:
            raise ValueError("an external curve backend holds at least one curve")
        self.curves = tuple(curves)
        self.roofline = roofline

    @property
    def granularity(self) -> Granularity:
        return Granularity.STEP

    def _decline(self, view: BatchView, why: str) -> CostRefused:
        return CostRefused(view, (Refusal(NAME, why),))

    def price(self, batch_view: BatchView) -> StepCost:
        view = batch_view
        kind = kind_of(view)
        if kind is None:
            raise self._decline(view, "a step of no curve kind")
        mine = [c for c in self.curves if c.kind == kind]
        if not mine:
            raise self._decline(view, f"no curve of kind {kind}")
        coords = {a: f(view) for a, f in COORDINATES.items()}
        reasons = []
        for curve in mine:
            if why := curve.outside(coords):
                reasons.append(f"{kind}: {why}")
                continue
            seconds = curve.at(coords)
            if not (math.isfinite(seconds) and seconds > 0):
                reasons.append(f"{kind}: curve {curve.name} is not positive there")
                continue
            return self._answer(view, curve, coords, seconds)
        raise CostRefused(view, tuple(Refusal(NAME, r) for r in reasons))

    def _answer(self, view, curve: Curve, coords, seconds: float) -> StepCost:
        try:
            split = self.roofline.price(view)
        except CostRefused as refused:
            why = f"{curve.kind}: the step roofline, which splits the answer, refuses"
            raise CostRefused(view, (Refusal(NAME, why),)) from refused
        total = split.seconds
        draft = split.draft_seconds / total if split.draft_terms and total > 0 else 0.0
        at = ", ".join(f"{a}={coords[a]:g}" for a in curve.reads)
        provenance = Provenance(
            Method.DECLARED,
            f"{curve.kind} {curve.value} at {at}",
            f"{NAME}:{curve.name}",
            note=curve.note(),
        )
        term = CostTerm(f"external.{curve.name}", seconds * (1.0 - draft), provenance)
        if not split.draft_terms:
            return StepCost((term,), treatments=(f"external curve {curve.name}",))
        drafted = CostTerm(f"external.{curve.name}.draft", seconds * draft, provenance)
        return StepCost(
            (term,),
            treatments=(f"external curve {curve.name}", SPLIT),
            draft_terms=(drafted,),
        )

    def describe(self) -> str:
        each = ", ".join(f"{c.name} ({c.kind}, {c.value})" for c in self.curves)
        return f"external step curves, declared: {each}"

    def least_output_step_s(self) -> float:
        """The roofline's: a curve states no floor below its hull."""
        return self.roofline.least_output_step_s()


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
