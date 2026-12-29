# SPDX-License-Identifier: MIT
"""One run's labelled steps priced by a backend and graded: the report
`validate.cost` gives on a record, whose docstring states its rules, given the
run's samples rather than read from its directory. The step linear fit grades
each held-out run with it (`step_linear_fit.fold_figures`).

Beside the graded group, which leaves out every step a declared term prices,
the report's `PRICED` group holds every step the backend priced, graded and
declared together, as a simulated run charges them, and under a law its
``filled`` names, per kind, the steps priced at a rung the fit filled
(#3796): a filled vector prices the steps no record reached, and the graded
group alone does not show what they cost.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping

import numpy as np

from compass.cost.base import Granularity
from compass.cost.cost import GROUPS, GroupRefused, exchange_waits
from compass.cost.cost import group as method_group
from compass.cost.deployment import Deployment
from compass.cost.fallback import StepFallbackBackend
from compass.cost.features import FeatureProvider, provider
from compass.cost.provenance import Method, Refusal
from compass.cost.registry import build_backend
from compass.cost.resolver import CostRefused
from compass.pricing.step import step_linear_fit
from compass.pricing.step.launch import ENGINE
from compass.pricing.step.step_grid import StepGridBackend
from compass.pricing.step.step_linear import (
    StepLinearBackend,
    dummy_view,
    eager_waits,
    key_parts,
)
from compass.pricing.step.step_linear_fit import PAUSE_S, WARM_FACTOR, _band

WITHIN = 0.10
#: The report's groups a step enters, by its terms: a declared one only its own
#: and `PRICED`, which every priced step enters (#3796).
GRADED = {
    "validated": ("graded", "validated", "priced"),
    "unvalidated": ("graded", "unvalidated", "priced"),
    "declared": ("declared", "priced"),
}
#: The group of every step the backend priced, graded or declared, warm and
#: refused steps left out as from every group: what a simulated run charges.
PRICED = "priced"


class RecordedRoutes(FeatureProvider):
    """The route each sample's step took, as its recorded launch features state
    it (`route_of`), looked up by the sample's view."""

    def __init__(self, samples):
        records = provider(ENGINE)
        self.taken = {id(s.view): records.route_of(s.launch) for s in samples}

    def route(self, view):
        return self.taken.get(id(view))


def _is_grid(backend) -> bool:
    """Whether `backend` is a step grid, bare or the first one a fallback asks."""
    first = backend.first if isinstance(backend, StepFallbackBackend) else backend
    return isinstance(first, StepGridBackend)


def _leading_slow(
    priced: list[tuple], law: dict | None, fitted: bool = True
) -> set[int]:
    """Steps leading their vector's (vector, band, step, seconds, price) rows, each
    slow by the scatter `law` fitted the vector on, or by the scatter here where
    `law` records none or is None, as for an op graph; slow about the centre the
    law fitted. On rows of a run the law was not `fitted` on, slow about their
    own median instead where that median is itself slow or fast from the
    fitted centre by that bound, as a warm step runs slow against the rest of
    its own record: about the fitted centre a record the law prices off
    throughout leads slow throughout, and grades none of its steps (#3720's
    r256: store_bL's rung 32, fitted MAD 0.8%, priced every step 7.5% low, and
    each one was named warm). An eager prefill step is one of the prefill
    vector's, slow by its scatter, whichever of its two vectors prices it, as
    the fit names its warm steps."""
    out = set()
    for key in sorted({p[0] for p in priced}):
        mine = [p for p in priced if p[0] == key]
        # The fit's residual: price less seconds, over the price.
        with np.errstate(divide="ignore"):
            error = np.array([1.0 - p[3] / p[4] for p in mine])
        centre = np.median(error)
        mad = 1.4826 * np.median(np.abs(error - centre))
        vector = {}
        if law is not None:
            vector = law[key] if key.startswith("prefill") else law["decode"][key]
        fit = vector.get("fit", {})
        mad = fit.get("mad", mad)
        bound = max(step_linear_fit.MAD_K * mad, step_linear_fit.MAD_FLOOR)
        if "mad" in fit and (fitted or abs(centre - fit["centre"]) <= bound):
            centre = fit["centre"]
        slow = (error < 0) & (np.abs(error - centre) > bound)
        for p, s in zip(mine, slow):
            if not s:
                break
            out.add(p[2])
    return out


def _summary(steps: list[tuple], set_aside: int = 0) -> dict:
    """(band, step, real, priced) rows of one kind as the report's figures,
    with `set_aside`, how many more of the kind's steps were left out as warm."""
    real = np.array([s[2] for s in steps])
    priced = np.array([s[3] for s in steps])
    error = priced / real - 1.0
    largest = int(np.argmax(np.abs(priced - real)))
    rest = np.arange(len(steps)) != largest
    bands = {}
    for band in sorted({s[0] for s in steps}):
        e = error[[s[0] == band for s in steps]]
        p10, p50, p90 = np.percentile(e, (10, 50, 90))
        bands[band] = {
            "steps": len(e),
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "within_10pct": float(np.mean(np.abs(e) <= WITHIN)),
        }
    return {
        "steps": len(steps),
        "set_aside": set_aside,
        "real_s": float(real.sum()),
        "priced_s": float(priced.sum()),
        "on_totals": float(priced.sum() / real.sum() - 1.0),
        "held_out_step": steps[largest][1],
        "held_out": (
            float(priced[rest].sum() / real[rest].sum() - 1.0) if rest.any() else None
        ),
        "median": float(np.median(error)),
        "bands": bands,
    }


def _rank(rows: list[tuple], buses: list[str] | None) -> dict:
    """The (real, priced) rows of the graded steps one rank was priced as."""
    real, priced = np.array(rows).T
    return {
        "buses": buses,
        "steps": len(rows),
        "on_totals": float(priced.sum() / real.sum() - 1.0),
        "median": float(np.median(priced / real - 1.0)),
    }


def run_accuracy(
    run, backend, steps=None, dummies=None, cards=None, fitted=None
) -> dict:
    """`validate.cost.cost_accuracy`'s report but its ``record``, on `run`, one run's ranks'
    samples as `step_labels.label_run` labels them: `dummies` holds each rank's
    steps run as dummy forwards, read from its samples when None, and `cards`
    each rank's number, in rank order, to its cards' buses, rank i numbered i
    with none named when None. `fitted` says whether the law was fitted on
    the steps graded, which leads their warm steps about its fit's centre
    (`_leading_slow`); None reads it from the law, fitted on the run when its
    ``runs`` names the run. A caller grading steps held out of a fit on the
    same record, a law fitted on some of its segments and graded on the
    others, passes False: the law's ``runs`` names the record either way.
    Each group's figures per kind count under ``set_aside`` its steps left
    out as warm, and so does the report's ``set_aside``, by group and kind,
    a kind no step of which is left in too."""
    cards = cards or dict.fromkeys(range(len(run)))
    number = list(cards)
    law = backend if isinstance(backend, Mapping) else None
    if law is not None:
        backend = build_backend({"step_linear": law}, Deployment())
    # A law fitted under a mono plan bands and looks up its steps by route too.
    routed = isinstance(backend, StepLinearBackend) and backend.law.mono is not None
    if routed:
        # A recorded step is priced on the route it took.
        backend = copy.copy(backend)
        backend.features = RecordedRoutes(s for rank in run for s in rank)
    mixed = isinstance(backend, StepLinearBackend) and backend.law.mixed
    form = step_linear_fit.MIXED_FORM if mixed else "base"
    cols = {"order": backend.law.order} if mixed else None
    joined, cut, _ = step_linear_fit._groups(
        run, form, steps=steps, dummies=dummies, cols=cols, routed=routed
    )
    views = [{s.step: s.view for s in rank} for rank in run]
    drafts = [{s.step: s.draft_s for s in rank} for rank in run]
    grid = _is_grid(backend)
    groups = {g: {} for g in ("graded", PRICED, "validated", "unvalidated", "declared")}
    declined: dict[str, dict] = {}
    fell: dict[str, dict] = {}
    warm, priced, extrapolated = [], [], 0
    for group in joined:
        key, _, seconds, step, *_ = next(iter(group.values()))
        # A rank that ran the prefill step as a dummy forward holds its dummy's
        # row (`step_linear_fit._groups`), priced at its view as a run prices it.
        peer = next(views[i][step] for i in group if step in views[i])
        mine = {i: views[i].get(step) or dummy_view(peer) for i in group}
        try:
            costs = {i: backend.price(mine[i]) for i in group}
        except CostRefused as refused:
            band = _band(key, max((r[1] for r in group.values()), key=lambda c: c[1]))
            _count(declined, band, seconds, refused.declined)
            continue
        # Each rank with what it waits for its group at an eager prefill step,
        # or at an op-level prefill step's exchanges, as a run charges it.
        waits = eager_waits({i: c.terms for i, c in costs.items()})
        if (
            len(costs) > 1
            and getattr(backend, "granularity", None) is Granularity.OP
            and any(v.group_prefills for v in mine.values())
        ):
            segments = {i: c.segments for i, c in costs.items()}
            try:
                idle = {i for i in mine if mine[i].dp_dummy}
                tail = any(v.group_tail for v in mine.values())
                waits = exchange_waits(segments, idle, tail)
            except GroupRefused as why:
                band = _band(
                    key, max((r[1] for r in group.values()), key=lambda c: c[1])
                )
                _count(declined, band, seconds, [Refusal("exchange waits", str(why))])
                continue
        prices = {i: c.target_seconds + waits[i] for i, c in costs.items()}
        top = step_linear_fit.priced_rank({i: (prices[i], group[i][1]) for i in costs})
        extrapolated += any(t.provenance.extrapolated for t in costs[top].terms)
        # A step a dummy is priced highest on is banded, and its draft priced, at
        # its busiest forwarding rank: a dummy's draft is none of its labels.
        busiest = max((i for i in group if step in views[i]), key=lambda i: group[i][1])
        real = top if step in views[top] else busiest
        band, price = _band(key, group[real][1]), prices[top]
        # Each term of a fallback's answer carries what declined the step.
        if costs[top].refusals:
            _count(fell, band, seconds, dict.fromkeys(costs[top].refusals))
        labels = [drafts[i][step] for i in group if step in drafts[i]]
        draft = None
        # A draft priced among the target's terms (`draft.` ones, no draft
        # terms) is graded with the target: an output prefill's draft-KV pass
        # under `output_prefill_kv`, whose draft label holds only the drafter's
        # rest, which no vector prices (step_linear's module text). A law that
        # prices no draft at all grades its label against 0 s.
        mine = costs[real].draft_terms
        in_target = not mine and any(
            t.name.startswith("draft.") for t in costs[real].terms
        )
        if None not in labels and not in_target:
            draft = (min(labels), costs[real].draft_seconds, _group(mine))
        target = _group(costs[top].terms)
        priced.append((key, band, step, seconds, price, target, draft, costs[top], top))
    # A run the law was fitted on leads warm where the fit named it warm.
    if fitted is None:
        names = {s.provenance["run"] for rank in run for s in rank}
        fitted = law is not None and bool(names & set(law.get("runs", ())))
    leading = set() if grid else _leading_slow(priced, law, fitted)
    parts: dict[str, list] = {}
    by_rank: dict[str, dict] = {}
    aside: dict[str, Counter] = {g: Counter() for g in groups}
    for key, band, step, seconds, price, target, draft, cost, top in priced:
        kind = "prefill" if key.startswith("prefill") else "decode"
        if (
            step in leading
            or seconds > WARM_FACTOR * price
            or seconds - price > PAUSE_S
        ):
            warm.append(
                {
                    "step": step,
                    "band": band,
                    "real_s": seconds,
                    "priced_s": price,
                }
            )
            for group in GRADED[target]:
                aside[group][kind] += 1
            for group in GRADED[draft[2]] if draft is not None else ():
                aside[group]["draft"] += 1
            continue
        for group in GRADED[target]:
            groups[group].setdefault(kind, []).append((band, step, seconds, price))
        if "graded" in GRADED[target]:
            by_rank.setdefault(kind, {}).setdefault(top, []).append((seconds, price))
        parts.setdefault(kind, []).append((seconds, cost))
        if draft is not None:
            for group in GRADED[draft[2]]:
                groups[group].setdefault("draft", []).append((band, step, *draft[:2]))
    name = backend.describe() if law is None else backend.law.fitted_on
    report = {"backend": name, "cut": cut}
    for group, kinds in groups.items():
        report[group] = {
            kind: _summary(rows, aside[group][kind])
            for kind, rows in sorted(kinds.items(), reverse=True)
        }
    report["set_aside"] = {
        group: dict(sorted(n.items(), reverse=True)) for group, n in aside.items() if n
    }
    report["filled"] = _filled(groups[PRICED], law)
    report["warm"] = warm
    report["fallback"], report["refused"] = fell, declined
    report["extrapolated"] = extrapolated
    report["ranks"] = {
        kind: {
            number[i]: _rank(rows, cards[number[i]])
            for i, rows in sorted(mine.items(), key=lambda m: number[m[0]])
        }
        for kind, mine in sorted(by_rank.items(), reverse=True)
        if len(run) > 1
    }
    report["methods"], report["terms"] = {}, {}
    for kind, priced_steps in sorted(parts.items(), reverse=True):
        real, methods, terms = np.array([s for s, _ in priced_steps]), Counter(), {}
        for i, (_, cost) in enumerate(priced_steps):
            for t in cost.terms:
                methods[
                    method_group(t.provenance.method, t.provenance.validated)
                ] += t.seconds
                name = t.name.removeprefix("op.").removesuffix(".price_list")
                terms.setdefault(name, np.zeros(len(priced_steps)))[i] += t.seconds
        report["methods"][kind] = {g: methods[g] for g in GROUPS if g in methods}
        report["terms"][kind] = {
            name: {
                "on_totals": float(s.sum() / real.sum()),
                **dict(
                    zip(("p10", "p50", "p90"), np.percentile(s / real, (10, 50, 90)))
                ),
            }
            for name, s in sorted(terms.items())
        }
    return report


def _filled(priced: dict, law: dict | None) -> dict:
    """Per kind of `priced`, the `PRICED` group's (band, step, real, price)
    rows, the steps priced at a decode rung `law` filled
    (`step_linear_fit.filled_rungs`, a draft's at its draft law's): their
    ``steps``, ``real_s`` and ``priced_s``, their ``share`` of the kind's real
    seconds and the ``rungs``, ascending. A kind with none, and every kind
    under a backend that is no law, is left out."""
    if law is None:
        return {}
    named = step_linear_fit.filled_rungs(law)
    out = {}
    for kind, rows in priced.items():
        rungs = set(named["draft" if kind == "draft" else "decode"])
        on = [r for r in rows if _rung(r[0]) in rungs]
        if on:
            out[kind] = {
                "steps": len(on),
                "real_s": float(sum(r[2] for r in on)),
                "priced_s": float(sum(r[3] for r in on)),
                "share": float(sum(r[2] for r in on) / sum(r[2] for r in rows)),
                "rungs": sorted({_rung(r[0]) for r in on}),
            }
    return out


def _rung(band: str) -> int | None:
    """The rung a ``decode rung <key>`` band names (`step_linear.decode_key`),
    else None."""
    head, _, key = band.rpartition(" ")
    return key_parts(key)[0] if head == "decode rung" else None


def _count(into: dict, band: str, seconds: float, refusals) -> None:
    """Count a step of `seconds` in `band` of `into`, with its `refusals`."""
    r = into.setdefault(band, {"steps": 0, "real_s": 0.0, "reasons": Counter()})
    r["steps"] += 1
    r["real_s"] += seconds
    r["reasons"]["; ".join(f"{d.source}: {d.reason}" for d in refusals)] += 1


def _validated(term) -> bool:
    """Whether `term` is validated: any answer but an estimated one outside
    its hull, which the run summary counts as unvalidated."""
    p = term.provenance
    return method_group(p.method, p.validated) != "unvalidated"


def _group(terms: list) -> str:
    """The `GRADED` key of a step priced by `terms`: declared when one is,
    validated when there are some and each is, else unvalidated."""
    if any(t.provenance.method is Method.DECLARED for t in terms):
        return "declared"
    return "validated" if terms and all(map(_validated, terms)) else "unvalidated"


#: The cost-accuracy gate, and the figures of a held-out run's kind it holds.
GATE, GATED = 0.05, ("on_totals", "held_out", "median")
