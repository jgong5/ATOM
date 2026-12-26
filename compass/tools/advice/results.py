# SPDX-License-Identifier: MIT
"""The results of the search `compass advice` makes: each point's metrics, its
SLO mark, the frontier and the result table, written into OUT as `RESULTS`.

A simulated point's metrics come from its run directory. InferenceX's are
`report.curves.metrics`': throughput per GPU of the input and output tokens,
p90 interactivity, p90 E2E-normalized interactivity and p90 TTFT. The search
adds two over the same records (`curves.profiled`): the throughput per GPU of
the tokens the engine computed, the input and output tokens less
``usage_prompt_cache_read_tokens``, with no value unless every record states
it; and the p90 end-to-end latency, of ``request_latency``. Its run summary
gives the pricing-method shares of its predicted seconds under
`backends.cost.GROUPS`, its steps a law extrapolated as a share of its steps,
and whether it is a coverage report. No search point is graded: one with a
refusal is a coverage report, every other ungraded. Its row keeps its client,
the aiperf version its aiperf export states (`client`), None where it states
none.

- The SLO mark of a point with metrics: "met" when it meets SPACE's SLO, p90
  interactivity at least ``min_interactivity_p90`` and p90 TTFT at most
  ``max_ttft_p90_s``, a bound left out bounding nothing; else each bound it
  misses with its value against the bound, a bound with no value missed. Its
  row keeps whether it met, ``slo_met``.
- The frontier: the points no other dominates on throughput per GPU and p90
  interactivity, each higher better.
- A point with a refusal, a coverage report, is off the frontier, its mark
  beside its refusal: its row names what it lacks, each refusal with its
  count, and, under step linear laws, the commands that calibrate its
  configuration anew, as the check names them for a missing law, or, once its
  candidate's latest calibration has ended, why none can; under the step
  roofline alone, no command.
  At an earlier candidate's law key, by model, platform and engine config, the
  row names that candidate's calibration instead, as the check names it, with
  the command measuring its readings into the store that calibration publishes
  into, unless the point was looked up there; there, once that calibration has
  ended, why none can. So is a point the search did not simulate, with its
  candidate's state or its own and why, and the commands that make what it
  lacks; a point whose simulation failed, with why; and one whose run directory
  cannot be read. These three have no metrics and no mark.

A point run under SPACE's ``seeds`` reads each seed's run directory as above:
its metrics, pricing-method shares and extrapolated share are their means over
the seeds, None where a seed has none, its SLO mark and the frontier read
those means, and its row keeps each seed's own, ``seeds``, which the table
shows after each metric's mean; a seed's coverage report makes it one, its
refusal named by the seed. A seed that failed or whose directory cannot be
read leaves the point with no metrics, why named by the seed. The run its row
names is its first seed's.

A P/D point's row also names its shape, the arguments its router ran with,
the words after ``--router --`` in the server command its point's record
(`simulate.RAN`) holds, and per side its share, the concurrency over the
side's instances, beside the side's covered load (`_covered`). A share past
its covered load refuses nothing. A row whose laws a side pair entry names
states, for each side they serve, its law verdict and each figure past the
reuse check's gate, as the check words them, reported and not refused.

The table has a row per point, in SPACE's order. A pd point sized is shown
by the P/D points its rounds planned, in their order, each row named
``<candidate>-<x>p<y>d-c<n>`` with that shape; a pd point refused, by its
own row, its refusal there.

`sizing` writes each sized pd point's search into OUT as `SIZING`: each input's
value and source, each judged deployment's checks, the one that binds and
whether it is stable, N*, and each round's deployments and why
(`size.Search.record`), no metric. Its lines add each simulated deployment,
in the order the rounds ran it, joined by its point's name with its row's
metrics and SLO mark (`met`), then the smallest simulated deployment meeting
the SLO, with its bracket and whether it is at the top edge
(`size.Search.pivot`), or that none meets it. Nothing is an answer, a
recommendation or a runner-up.

`cells` does so for a budget space's cells, each its `size.Cell`: its
record, no metric, in `SIZING` by concurrency; its lines, its levels or none
within 1 + s, the margins in force with their client, below
`bounds.BOUNDED_FROM`, or where a simulated point's client is not the
margins', that no bound skips (`size.Cell.unbound`), its pairs' inputs and
judged deployments, its rounds, each simulated deployment with its layouts, counts,
GPUs of the budget, placement and checks, joined by its point's name with
its row's metrics and SLO mark, B* with its throughput per GPU read from its
row, each level its closed-loop bound skipped with its inputs, each bound a
simulated point passed with both values, each other deployment with why it
was not simulated, a bounded one with its estimate, and where the walk
stopped at the ceiling, each open deployment by its bound, highest first,
then each level's simulated points, how many met and how many are open. With
the pairs lacking a law bounded (`Lacking`), each layout lacking a law is
open, its highest bound above B* or no bound holding in its cell, with its
pair's commands, highest bound
first; with no bound, a pair of it having no start on the step roofline; or
bounded out, with the deployment holding its highest bound; or past 1 + s,
with its least binding ratio; each in the record too. Last, among the
simulated points meeting the SLO with no refusal, the one with the most
throughput per GPU, every one tied named, or, where none meets it, the one
with no refusal with the lowest TTFT p90. A cell's outcomes, whether each
simulated point met the SLO with no refusal, its throughput per GPU and its
client, are read from the rows (`outcomes`).
"""

import json
import shlex
from pathlib import Path
from typing import Any, NamedTuple

from compass.cost.artifacts import machine_platform
from compass.cost.cost import GROUPS
from compass.cost.json_file import read_json, read_jsonl
from compass.cost.records import (
    BORROWED,
    EXPORT,
    RUN_FILE,
    SIDE_LAW,
    _candidate,
    _ended,
    _env,
    calibrating,
    started_store,
)
from compass.engines.atom import run as compass_run
from compass.engines.atom.advice import check
from compass.engines.atom.drive import lacking
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.run.step_grid import keyed
from compass.pricing.step.accuracy import GATE
from compass.tools.advice import bounds, simulate, size
from compass.tools.report import curves

#: The results, in OUT.
RESULTS = "results.json"
#: Each sized pd point's search, in OUT.
SIZING = "sizing.json"
#: Each metric of a point: its column's label and how the table shows it.
METRICS = {
    "throughput per GPU": ("throughput per GPU (tok/s/GPU)", "{:.1f}"),
    "computed throughput per GPU": (
        "computed throughput per GPU (tok/s/GPU)",
        "{:.1f}",
    ),
    "p90 interactivity": ("p90 interactivity (tok/s/user)", "{:.2f}"),
    "p90 E2E-normalized interactivity": (
        "p90 E2E-normalized interactivity (tok/s/user)",
        "{:.2f}",
    ),
    "p90 TTFT": ("p90 TTFT (s)", "{:.3f}"),
    "p90 E2E latency": ("p90 E2E latency (s)", "{:.3f}"),
}
#: InferenceX's metrics, as `curves.metrics` gives them.
INFERENCEX = (
    "throughput per GPU",
    "p90 interactivity",
    "p90 E2E-normalized interactivity",
    "p90 TTFT",
)
#: What the frontier ranks on, each higher better.
RANKED = ("throughput per GPU", "p90 interactivity")
#: Each SLO bound: the metric it bounds, whether from below, and its unit.
BOUNDS = {
    "min_interactivity_p90": ("p90 interactivity", True, "tok/s/user"),
    "max_ttft_p90_s": ("p90 TTFT", False, "s"),
}
#: The tokens a record served, and those of its prompt the prefix cache held.
SERVED = ("input_sequence_length", "output_sequence_length")
CACHED = "usage_prompt_cache_read_tokens"
#: The table's columns, by their row fields, and their labels.
COLUMNS = {
    "configuration": "configuration",
    "concurrency": "concurrency",
    **{name: label for name, (label, _) in METRICS.items()},
    "slo_mark": "SLO mark",
    "frontier": "on the frontier",
    "grading": "grading state",
    "method_shares": "pricing-method shares",
    "extrapolated_share": "extrapolated share of steps",
    "refusal": "refusal reason",
    "shape": "shape",
    "router": "router arguments",
    "shares": "share per instance, beside its covered load",
    "paired": f"verdict on a side pair's laws, figures past {GATE:.0%}",
}


def results(expansion: dict, judged: dict, found: dict, outcome: dict, out: Path):
    """The results of the search in `out` of `expansion`'s points, from the
    `check.check` verdicts `judged`, the `check.states` entries `found` and
    the `simulate.simulate` outcome `outcome`: its ``slo``, the ``backend``
    that priced it and its ``rows``, written into `out` as `RESULTS`."""
    candidates = {c["name"]: c for c in expansion["candidates"]}
    slo, rows, calibrations = expansion["slo"], [], {}
    for point in expansion["points"]:
        row = _row(
            expansion, judged, found, outcome, candidates, calibrations, point, out
        )
        if row["grading"]:
            missed = _missed(row, slo)
            row["slo_met"], row["slo_mark"] = not missed, "; ".join(missed) or "met"
        rows.append(row)
    ranked = [r for r in rows if not r["refusal"] and None not in _ranked(r)]
    for r in ranked:
        r["frontier"] = not any(_dominates(o, r) for o in ranked)
    written = {"slo": slo, "backend": expansion["backend"], "rows": rows}
    (out / RESULTS).write_text(json.dumps(written, indent=1) + "\n")
    return written


def lines(written: dict) -> list[str]:
    """`results`' `written` as lines: the SLO, the table, then each command
    that makes what a point lacks with the points it serves."""
    slo = written["slo"]
    bounds = [
        f"{metric} {'at least' if below else 'at most'} {slo[bound]:g} {unit}"
        for bound, (metric, below, unit) in BOUNDS.items()
        if bound in slo
    ]
    out = [f"SLO: {', '.join(bounds) or 'none'}", " | ".join(COLUMNS.values())]
    out += [" | ".join(_shown(r, c) for c in COLUMNS) for r in written["rows"]]
    made = {}
    for r in written["rows"]:
        for command in r["made_by"]:
            made.setdefault((r["configuration"], command), []).append(r)
    return out + [f"{_named(held)}, made by: {c}" for (_, c), held in made.items()]


def met(written: dict, point: dict, search) -> dict:
    """Each deployment `search` planned for the pd `point` whose row in the
    results `written` has an SLO mark: whether it met the SLO, None for a
    coverage report, whose refusal keeps it from meeting."""
    rows = {r["point"]: r for r in written["rows"]}
    marked = {d: rows[size.named(point, d)] for d in search.planned()}
    return {
        d: None if r["refusal"] else r["slo_met"]
        for d, r in marked.items()
        if r["slo_met"] is not None
    }


def sizing(searches: dict, written: dict, out: Path) -> list[str]:
    """Each pd point's search in `searches`, by its name, its point and its
    `size.Search`, with why it was refused or None, written into `out` as
    `SIZING`; and its lines, its simulated deployments joined with their rows
    in the results `written`."""
    held, said, rows = {}, [], {r["point"]: r for r in written["rows"]}
    for name, (point, search, refused) in searches.items():
        record = search.record()
        held[name] = record | ({"refused": refused} if refused else {})
        said += [f"sizing {name}:", *size.lines(record)]
        if refused:
            said.append(f"refused: {refused}")
            continue
        said.append("simulated, in the order the rounds ran them:")
        for d in search.planned():
            r = rows[size.named(point, d)]
            gpus = search.row(*d).gpus
            said.append(f"  {r['point']}, {gpus} GPUs: {_joined(r)}")
        outcomes = met(written, point, search)
        if (pivot := search.pivot(outcomes)) is None:
            said.append("no simulated deployment meets the SLO")
            continue
        missed = "; ".join(
            f"{size.named(point, d)} {why}" for d, why in search.bracket(outcomes)
        )
        edge = "at the top edge" if search.edge(outcomes) else "not at the top edge"
        said.append(
            "the smallest simulated deployment meeting the SLO: "
            f"{size.named(point, pivot)}, {search.row(*pivot).gpus} GPUs, "
            + (f"not bracketed: {missed}" if missed else "bracketed")
            + f", {edge}"
        )
    (out / SIZING).write_text(json.dumps(held, indent=1) + "\n")
    return said


def outcomes(written: dict, cell) -> dict:
    """Each deployment the budget `cell` planned whose row in the results
    `written` has an SLO mark, by ``(pair, (x, y))``: whether it met the SLO
    with no refusal, its throughput per GPU, and its client."""
    rows, held = {r["point"]: r for r in written["rows"]}, {}
    for key in cell.planned():
        r = rows[cell.named(key)]
        if r["slo_met"] is not None:
            met = r["slo_met"] and not r["refusal"]
            held[key] = (met, r["throughput per GPU"], r["client"])
    return held


class Lacking(NamedTuple):
    """A concurrency's pairs with a side lacking a law, bounded from a search
    of the same space on the step roofline: `cell`, a `size.Cell` over those
    it started, at their step prices lowered by the roofline's margin, never
    walked, or None; why each other has no start there, by pair; each pair's
    sides lacking a law, ``{side: layout}``; each pair's state, holding the
    commands that make what it lacks; and the budget, its ``gpus`` and
    ``nodes``."""

    cell: Any
    unstarted: dict
    sides: dict
    states: dict
    budget: dict


def cells(searched: dict, written: dict, out: Path, lacking=None) -> list[str]:
    """Each budget cell in `searched`, its `size.Cell` by concurrency, and
    each concurrency's pairs lacking a law in `lacking`, its `Lacking`,
    written into `out` as `SIZING`; and its lines, its simulated deployments
    joined with their rows in the results `written`, each skip with its bound
    or ratio and inputs, B*'s throughput per GPU read from its row, the last
    naming those meeting the SLO with the most throughput per GPU, or that
    none meets it."""
    rows, held, said = {r["point"]: r for r in written["rows"]}, {}, []
    lacking = lacking or {}
    for c in [*searched, *(n for n in lacking if n not in searched)]:
        cell, lack = searched.get(c), lacking.get(c)
        got = outcomes(written, cell) if cell else {}
        record = held[f"c{c}"] = cell.record(got) if cell else {"concurrency": c}
        best = record.get("best")
        if cell:
            said += _walked(c, record, rows)
        else:
            b = lack.budget
            said.append(
                f"cell c{c} within {b['gpus']} GPUs on {b['nodes']} nodes:"
                " no pair searchable"
            )
        if lack:
            star = (rows[best]["throughput per GPU"] or 0.0) if best else None
            record["lacking"] = _unlaid(lack, best, star, got)
            if lack.cell:
                record["lacking_pairs"] = {
                    pair: search.record() for pair, search in lack.cell.searches.items()
                }
            said += _unlaid_lines(record["lacking"])
        if not cell or record["none_meets"]:
            said.append(
                _lowest([rows[one["point"]] for one in record.get("simulated", [])])
            )
        else:
            meeting = {cell.named(k): o[1] or 0.0 for k, o in got.items() if o[0]}
            top = max(meeting.values())
            tied = [o for o in record["simulated"] if meeting.get(o["point"]) == top]
            said.append(_most(tied, rows, record["budget"]))
    (out / SIZING).write_text(json.dumps(held, indent=1) + "\n")
    return said


def _walked(c: int, record: dict, rows: dict) -> list[str]:
    """A walked cell's lines from its `record`, its simulated deployments
    joined with their `rows`: its levels, or none within 1 + s; the margins
    in force, each with its client, and why no bound holds where none does;
    its pairs' inputs and judged deployments; its rounds; each
    simulated deployment; B*; each level its closed-loop bound skips, with
    its inputs; each bound a simulated point passed; each deployment not
    simulated with why, a bounded one with its estimate; the ceiling
    (`_stopped`)."""
    budget, levels = record["budget"], ", ".join(map(str, record["levels"]))
    margins = record["margins"]
    s = 1 + margins["stability"]["value"]
    said = [
        f"cell c{c} within {budget['gpus']} GPUs on {budget['nodes']} nodes: "
        + (f"levels {levels}" if levels else f"no level, none within 1 + s, {s:.2f}"),
        "the margins in force:",
        *(
            f"  {k} {m['value']:g}: worst {m['worst']}, {m['where']}; {m['source']};"
            + (f" client aiperf {m['client']}" if m["client"] else " no client")
            for k, m in margins.items()
        ),
    ]
    neither = "neither the closed-loop nor the estimate's bound skips anything"
    if c < bounds.BOUNDED_FROM:
        said.append(
            f"below c = {bounds.BOUNDED_FROM}, the least concurrency their margins"
            f" were measured at, {neither}"
        )
    elif unbound := record["unbound"]:
        said.append(f"no bound {unbound}: {neither}")
    for pair, one in record["pairs"].items():
        said += [f"pair {pair}:", *(f"  {line}" for line in size.lines(one))]
    said.append("rounds:")
    for k, taken in enumerate(record["rounds"], 1):
        said.append(f"  round {k}: " + ", ".join(f"{p} ({w})" for p, w in taken))
    said.append("simulated, in the order the rounds ran them:")
    for one in record["simulated"]:
        said += [
            f"  {_deployed(one, budget)}",
            f"    {_joined(rows[one['point']])}",
        ]
    if best := record["best"]:
        said.append(
            f"B*: {best}'s throughput per GPU, "
            f"{_shown(rows[best], 'throughput per GPU')} tok/s/GPU"
        )
    for one in record["skipped_levels"]:
        said.append(
            f"level {one['gpus']}'s deployments not simulated skipped: C {one['C']},"
            f" Z {one['Z']:.4g} s, ISL {one['ISL']:,.0f}, OSL {one['OSL']:,.0f}, G "
            f"{one['gpus']}, margin {one['margin']:g}: its closed-loop bound C x (ISL"
            f" + OSL) / (Z x G) x (1 + margin), {one['bound']:,.0f}, at most B*, "
            f"{one['best']}'s" + (", unproven" if one["unproven"] else "")
        )
    for one in record["violations"]:
        got = _shown(rows[one["point"]], "throughput per GPU")
        said.append(
            f"{one['point']} passed its {one['bound']} bound: throughput per GPU "
            f"{got} over {one['value']:,.0f}, {size.above(one['ratio'], 1.0)} times"
        )
    said.append("not simulated, each with why:")
    each = 1 + margins["estimate"]["value"]
    for one in record["not_simulated"]:
        estimate = ""
        if bound := one.get("bounds"):
            estimate = f"; estimated {bound['estimate'] / each:,.0f} a GPU"
        elif "estimate" in one:
            estimate = f"; estimated {one['estimate']:,.0f} a GPU"
        said.append(f"  {_deployed(one, budget)}: {one['why']}{estimate}")
    if ceiling := record["ceiling"]:
        said += _stopped(ceiling, record["best"], record["unbound"])
    return said


def _stopped(ceiling: dict, best: str | None, unbound: str | None) -> list[str]:
    """The lines of a walk stopped at its `ceiling`: each open deployment
    with its bound, or its estimate where no bound holds, why `unbound`
    says, highest first, then each level's simulated points, how many met,
    how many are open and their range; `best`, B*'s point."""
    each = "estimate" if unbound else "bound"
    if unbound:
        held = f"no bound {unbound}, each with its estimate"
    elif best:
        held = f"each bound above B*, {best}'s"
    else:
        held = "no B* closing any, each with its bound"
    stop = f"the walk stopped at the {ceiling['points']}-point ceiling"
    said = [
        f"{stop}: each open deployment is not proven",
        f"  {len(ceiling['open'])} open, {held}, highest first:",
    ]
    said += [
        f"    {o['point']}, level {o['gpus']}: {o[each]:,.0f}" for o in ceiling["open"]
    ]
    for one in ceiling["levels"]:
        line = f"  level {one['gpus']}: {one['simulated'] or 'none'} simulated"
        if one["simulated"]:
            line += f", {one['met'] or 'none'} met"
        line += f", {one['open'] or 'none'} open"
        if spread := one[f"{each}s"]:
            line += f", {each}s {spread[0]:,.0f} to {spread[1]:,.0f}"
        said.append(line)
    return said


def _unlaid(
    lack: Lacking, best: str | None, star: float | None, outcomes=None
) -> list[dict]:
    """Each layout lacking a law in `lack`, open while a deployment using it
    within the stability margin has its bound above B* `star`, `best`'s, or
    with no B*, with the deployment holding its highest bound and that pair's
    commands; else with a pair the step-roofline search did not start, no
    bound, with why; else bounded out, with that deployment and B*'s point;
    else past 1 + s, with its least binding ratio. Open first, highest bound
    first, then no bound, bounded out and past 1 + s. Where no bound holds,
    below `bounds.BOUNDED_FROM` or under the walked cell's `outcomes`' clients
    (`size.Cell.unbound`), an open layout states why, no bound."""
    cell, laid = lack.cell, {}
    unbound = cell.unbound(outcomes or {}) if cell else None
    for pair, sides in lack.sides.items():
        for side, name in sides.items():
            laid.setdefault((side, name), []).append(pair)
    held = []
    for (side, name), pairs in laid.items():
        one = {"side": side, "layout": name}
        keys = [k for k in (cell.placed if cell else ()) if k[0] in pairs]
        within = [k for k in keys if bounds.within(cell.bound(k).ratio, cell.margins)]
        top = max(within, key=lambda k: cell.bound(k).least, default=None)
        unstarted = {p: lack.unstarted[p] for p in pairs if p in lack.unstarted}
        if top and (star is None or unbound or cell.bound(top).least > star):
            state = lack.states[top[0]]
            made = state["made_by"] or state.get("resumed_by", []) or state["why"]
            one |= {"state": "open", "pair": top[0], "pair_state": state["state"]}
            if unbound:
                one |= {"point": cell.named(top), "unbound": unbound}
            else:
                one |= _bounded(cell, top)
            one |= {"made_by": made}
        elif unstarted:
            one |= {"state": "no bound", "unstarted": unstarted}
        elif top:
            one |= {"state": "bounded out", "best": best} | _bounded(cell, top)
        else:
            low = min(keys, key=lambda k: cell.bound(k).ratio)
            r = cell.row(low)
            s = 1 + cell.margins["stability"].value
            one |= {"state": "past 1 + s", "point": cell.named(low), "s": s}
            one |= {"binds": r.binds, "ratio": r.ratios[r.binds]}
        held.append(one)
    order = ("open", "no bound", "bounded out", "past 1 + s")
    return sorted(held, key=lambda o: (order.index(o["state"]), -o.get("bound", 0)))


def _bounded(cell, key) -> dict:
    """The deployment at `key` in `cell` and its bounds, the lesser first."""
    b = cell.bound(key)
    return {
        "point": cell.named(key),
        "bound": b.least,
        "closed-loop": b.closed_loop,
        "estimate": b.estimate,
    }


def _unlaid_lines(laid: list) -> list[str]:
    """The lines of `_unlaid`'s `laid`."""
    said = ["each layout lacking a law, at step roofline prices lowered by its margin:"]
    for one in laid:
        at = f"  {one['side']} {one['layout']}: {one['state']}"
        if "bound" in one:
            at += (
                f", highest bound {one['bound']:,.0f} at {one['point']} (closed-loop "
                f"{one['closed-loop']:,.0f}, estimate {one['estimate']:,.0f})"
            )
        if one["state"] == "open":
            if "bound" not in one:
                at += f", no bound {one['unbound']}, at {one['point']}"
            said.append(f"{at}; its pair {one['pair']}, {one['pair_state']}:")
            said += [f"    {c}" for c in one["made_by"]]
        elif one["state"] == "no bound":
            said += [at] + [f"    pair {p}: {w}" for p, w in one["unstarted"].items()]
        elif one["state"] == "bounded out":
            said.append(f"{at}, at most B*, {one['best']}'s")
        else:
            said.append(
                f"{at}, {one['s']:.2f}: its least binding ratio {one['binds']} "
                f"{size.above(one['ratio'], one['s'])} at {one['point']}"
            )
    return said


def _deployed(one: dict, budget: dict) -> str:
    """A cell's deployment `one`: its point, counts, layouts, GPUs of the
    `budget`, placement and checks."""
    where = "; ".join(
        f"node {n}: {', '.join(held)}"
        for n, held in enumerate(one["placement"])
        if held
    )
    checks = ", ".join(f"{k} {v:.2f}" for k, v in one["ratios"].items())
    return f"{_sides(one, budget)}, {where}; {checks}; {one['binds']} binds"


def _sides(one: dict, budget: dict) -> str:
    """A cell's deployment `one`: its point, counts, layouts and GPUs of the
    `budget`."""
    (x, y), sides = one["counts"].values(), one["layouts"]
    return (
        f"{one['point']}: {x}P{y}D P {sides['prefill']} + D {sides['decode']}, "
        f"{one['gpus']} of {budget['gpus']} GPUs"
    )


def _most(tied: list[dict], rows: dict, budget: dict) -> str:
    """The simulated deployments `tied` at the most throughput per GPU among
    those meeting the SLO with no refusal, each with its point, counts,
    layouts and GPUs of the `budget`, and its row's throughput per GPU and
    p90 TTFT."""
    named = "; ".join(
        f"{_sides(one, budget)}, throughput per GPU "
        f"{_shown(rows[one['point']], 'throughput per GPU')} tok/s/GPU, p90 TTFT "
        f"{_shown(rows[one['point']], 'p90 TTFT')} s"
        for one in tied
    )
    tie = ", tied" if len(tied) > 1 else ""
    return f"the most throughput per GPU meeting the SLO{tie}: {named}"


def _joined(row: dict) -> str:
    """A simulated point's metrics and SLO mark, as the table shows them,
    and its refusal."""
    got = ", ".join(f"{m} {_shown(row, m)}" for m in METRICS)
    refusal = f"; {row['refusal']}" if row["refusal"] else ""
    return f"{got}; SLO mark {row['slo_mark'] or 'none'}{refusal}"


def _lowest(simulated: list[dict]) -> str:
    """That no simulated point meets the SLO, and among `simulated` with no
    refusal, the one with the lowest TTFT p90 and that value."""
    clean = [r for r in simulated if not r["refusal"] and r["p90 TTFT"] is not None]
    if not clean:
        return "no simulated point meets the SLO, and none ran with no refusal"
    low = min(clean, key=lambda r: r["p90 TTFT"])
    return (
        "no simulated point meets the SLO: the lowest TTFT p90 with no refusal, "
        f"{_shown(low, 'p90 TTFT')} s, is {low['point']}'s"
    )


def _row(
    expansion, judged, found, outcome, candidates, calibrations, point, out: Path
) -> dict:
    """`point`'s row: its metrics once its run directory reads, or why it is
    out, with the commands that make what it lacks, a coverage report's from
    the calibrations of earlier rows in `calibrations` (`_calibrating`)."""
    name, configuration = point["name"], point["candidate"]
    laws = judged["candidates"][configuration]["points"][name]["law"]
    row = {
        "point": name,
        "configuration": configuration,
        "concurrency": point["concurrency"],
        **dict.fromkeys(METRICS),
        "slo_met": None,
        "slo_mark": None,
        "frontier": False,
        "grading": None,
        "method_shares": None,
        "extrapolated_share": None,
        "refusal": None,
        "shape": None,
        "router": None,
        "shares": None,
        "paired": _paired(laws),
        "made_by": [],
        "laws": {side: v["run"] for side, v in laws.items() if "run" in v},
        "run": None,
        "seeds": None,
        "client": None,
    }
    if (shape := candidates[configuration]["deployment"]) != "single":
        # A pd point sizing planned shows its counts; one refused, none.
        counts = point["counts"]
        row["shape"] = "{prefill}p{decode}d".format(**counts) if counts else shape
        row["shares"] = _shares(point, laws) if counts else None
    state = found[configuration]
    held = state["points"].get(name, state)
    if held["state"] != "searchable":
        why = f"{held['state']}: {'; '.join(held['why'])}"
        return row | {"refusal": why, "made_by": held["made_by"]}
    ran = simulate.runs(outcome["points"][name])
    failed = []
    for seed, one in ran.items():
        if one["state"] != "finished":
            tried = f"failed after {one['tries']} tries" if one["tries"] else "not run"
            seeded = "" if seed is None else f"seed {seed} "
            failed.append(f"{seeded}{tried}: {'; '.join(one['why'])}")
    if failed:
        return row | {"refusal": "; ".join(failed)}
    measured = {}
    for seed, one in ran.items():
        run = Path(one["run"])
        try:
            measured[seed] = _measured(run) | {"run": str(run)}
        except (OSError, ValueError) as unread:
            return row | {"refusal": f"no metrics in {run}: {unread}"}
    row |= measured[None] if None in measured else _pooled(measured)
    # A seeded point's runs ran one deployment: its first seed's stands for it.
    run = Path(next(iter(measured.values()))["run"])
    if row["shape"]:
        row["router"] = _router(run)
    if row["refusal"] and expansion["backend"] == compass_run.STEP_LINEAR:
        candidate = candidates[configuration]
        row["made_by"] = _calibrating(
            expansion, judged, candidate, point, run, out, calibrations
        )
    return row | {"run": str(run)}


def _paired(laws: dict) -> dict | None:
    """Each side whose law verdict in `laws` names a side pair entry
    (``pair``, `reuse.law`): its ``verdict`` and the ``figures`` past the
    reuse check's gate that verdict reports; None where no side's names one."""
    paired = {
        side: {"verdict": v["verdict"], "figures": v.get("figures", [])}
        for side, v in laws.items()
        if "pair" in v
    }
    return paired or None


def _shares(point: dict, laws: dict) -> dict:
    """Each side of the P/D `point`: its ``share``, the concurrency over the
    side's instances, and its ``covered`` load under its law verdict in
    `laws` (`_covered`), None with no law verdict, as under the step
    roofline."""
    return {
        side: {
            "share": point["concurrency"] / n,
            "covered": _covered(laws[side], side) if side in laws else None,
        }
        for side, n in point["counts"].items()
    }


def _covered(law: dict, side: str) -> int | None:
    """The covered load of `side` under its law verdict `law`: the
    ``covered`` the side pair entry the verdict names (``pair``) states for
    `side`, the most requests a point of the pair's records held in flight.
    None where the verdict names no entry, and where the entry states none
    for `side`."""
    if "pair" not in law:
        return None
    return read_json(law["pair"]).get("covered", {}).get(side)


def _router(run: Path) -> str:
    """The arguments the router of the deployment run into `run` ran with:
    the words after ``--router --`` in the server command its point's record
    holds, "not stated" where there is no record."""
    try:
        server = read_json(run / simulate.RAN)["ran"]["server"]
    except (OSError, ValueError, KeyError):
        return "not stated"
    return shlex.join(server[server.index("--router") + 2 :])


def _pooled(measured: dict) -> dict:
    """A seeded point's fields from its runs' `measured` (`_measured`), by
    seed: each metric's, each method's share's and the extrapolated share's
    mean over the seeds, None where a seed has none; a coverage report where
    a seed is one, its refusal each such seed's; its client where every seed
    states the same, else None; and ``seeds``, `measured`."""
    each = list(measured.values())

    def mean(values: list):
        return None if None in values else sum(values) / len(values)

    pooled = {k: mean([m[k] for m in each]) for k in (*METRICS, "extrapolated_share")}
    shares = [m["method_shares"] for m in each]
    methods = (
        None if None in shares else {g: mean([s[g] for s in shares]) for g in GROUPS}
    )
    refused = [f"seed {s}: {m['refusal']}" for s, m in measured.items() if m["refusal"]]
    clients = {m["client"] for m in each}
    return pooled | {
        "client": clients.pop() if len(clients) == 1 else None,
        "method_shares": methods,
        "grading": "coverage report" if refused else "ungraded",
        "refusal": "; ".join(refused) or None,
        "seeds": measured,
    }


def _measured(run: Path) -> dict:
    """The metrics and the trust of the simulated point run into `run`, from
    its client export and its run summary, its refusals as its reason, and
    its client (`_client`)."""
    got = curves.metrics(run, simulated=True)
    records = curves.profiled(read_jsonl(run / curves.RECORDS))
    served = sum(
        n
        for r in records
        for k in SERVED
        if (n := curves._metric(r, k, int)) is not None
    )
    cached = [curves._metric(r, CACHED, int) for r in records]
    throughput, computed = got["throughput per GPU"], None
    if throughput is not None and None not in cached:
        # The computed tokens' share of the served ones, so curves' window and GPUs.
        computed = throughput * (1 - sum(cached) / served) if served else throughput
    latency = curves._positive(curves._metric(r, "request_latency") for r in records)
    summary = read_json(run / compass_run.SUMMARY_FILE)
    schedule = summary["schedule"]
    by_method, steps = schedule["seconds_by_method"], schedule["refusals"]["steps"]
    extrapolated = schedule["extrapolated_steps"]
    refused = [f"{why}, {n} times" for why, n in schedule["refusals"]["reasons"]]
    return {
        **{k: got[k] for k in INFERENCEX},
        "computed throughput per GPU": computed,
        "p90 E2E latency": curves.percentile([v / 1000 for v in latency], 90),
        "method_shares": (
            {g: by_method[g]["fraction_of_predicted_seconds"] for g in GROUPS}
            if by_method
            else None
        ),
        "extrapolated_share": (
            extrapolated / steps if steps and extrapolated is not None else None
        ),
        "grading": "coverage report" if summary["coverage_report"] else "ungraded",
        "refusal": (
            f"coverage report: {'; '.join(refused)}"
            if summary["coverage_report"]
            else None
        ),
        "client": _client(run),
    }


def client(row: dict) -> str | None:
    """The client a result `row`'s point ran, read from its run's aiperf
    export (`_client`), so a row written before rows held it counts: each
    seed's where it was seeded, None where they differ or it has no run."""
    runs = [s["run"] for s in row["seeds"].values()] if row["seeds"] else [row["run"]]
    ran = {_client(Path(r)) for r in runs if r}
    return ran.pop() if len(ran) == 1 else None


def _client(run: Path) -> str | None:
    """The aiperf version the aiperf export in `run` states, the client that
    drove its point; None where it states none or `run` holds none."""
    export = run / EXPORT
    return read_json(export).get("aiperf_version") if export.is_file() else None


def _calibrating(
    expansion, judged, candidate, point, run: Path, out: Path, calibrations: dict
) -> list[str]:
    """The commands that calibrate `candidate`'s law anew, as the check names
    them for a missing one: on 1P1D each side's fits after a record of the
    deployment; else the `calibrate.sh` command of `point`'s instance into
    the candidate's latest calibration directory (`check.calibrating`), its
    clients on SPACE's traces, resolved under its variables on the device arch
    of the machine its run file states and run under them, publishing into the
    store a calibration started there names, as its resume must. Once that
    calibration has ended, why no command serves instead.

    That calibration joins `calibrations` at its law key, by model, platform
    and engine config, unless an earlier row's calibration is there, since a
    store refuses a second law at a key: the point is then made by that one,
    named as the check names it (`check.BORROWED`), and by the command
    measuring its readings into the store it publishes into
    (`check._readings_by`), unless the check's verdicts `judged` looked the
    candidate up in that store; there, once that calibration has ended, why no
    command serves instead."""
    if candidate["deployment"] != "single":
        fits = lacking.FITS.values()
        return [
            SIDE_LAW.format(fit=f, side=side)
            for side in point["instances"]
            for f in fits
        ]
    (one,) = point["instances"].values()
    machine = compass_run._machine(read_json(run / RUN_FILE))
    traces = {"TRACES": expansion["workload"]["traces"]}
    with _env(one["env"] | traces):
        config = drive_run._config(one["args"], machine.value("device.arch"))
        key = [config.model, machine_platform(machine), keyed(config)]
        made, ended = calibrating(out, candidate["name"])
        latest = ended or made
        lender = calibrations.setdefault(json.dumps(key, sort_keys=True), latest)
        started = started_store(lender)
        into = started or str(lender / "store")
        # The point's own calibration, or one whose store it was looked up in.
        store = judged["candidates"][candidate["name"]]["store"]
        reads = lender == latest or Path(into) == Path(store)
        if reads and _ended(lender):
            why = (
                f"the calibration in {lender} has ended, so calibrate.sh records "
                "nothing more there, and its records taken again in a new directory "
                "fit the same vectors, which refuse these steps again"
            )
            return [f"no calibrate.sh command: {why}"]
        if lender == latest:
            return [lacking.calibration(made, one["args"], config, started, one["env"])]
        borrowed = [BORROWED.format(_candidate(lender), lender, into)]
        return borrowed + ([] if reads else [check._readings_by(lender, into, one)])


def _meets(value, slo: dict, bound: str) -> bool:
    """Whether `value` meets `slo`'s `bound`: always when `slo` states no such
    bound, never when there is no value."""
    if bound not in slo:
        return True
    _, below, _ = BOUNDS[bound]
    return value is not None and (value >= slo[bound] if below else value <= slo[bound])


def _missed(row: dict, slo: dict) -> list[str]:
    """Each bound of `slo` that `row` misses, with its value, as the table
    shows it, against the bound: ``p90 TTFT 7.200 s over 5 s``; a bound with
    no value is missed."""
    missed = []
    for bound, (metric, below, unit) in BOUNDS.items():
        if _meets(row[metric], slo, bound):
            continue
        if row[metric] is None:
            missed.append(f"{metric} no value, bound {slo[bound]:g} {unit}")
        else:
            side = "under" if below else "over"
            value = _shown({metric: row[metric]}, metric)
            missed.append(f"{metric} {value} {unit} {side} {slo[bound]:g} {unit}")
    return missed


def _ranked(row: dict) -> tuple:
    return tuple(row[k] for k in RANKED)


def _dominates(a: dict, b: dict) -> bool:
    """Whether point `a` is at least as good as `b` on both, and better on one."""
    ours, theirs = _ranked(a), _ranked(b)
    return ours != theirs and all(x >= y for x, y in zip(ours, theirs))


def _shown(row: dict, column: str) -> str:
    """`row`'s `column` as the table shows it: a seeded row's metric as its
    seeds' mean, then each seed's value."""
    value = row[column]
    if column in METRICS and (seeds := row.get("seeds")):
        each = ", ".join(
            f"s{seed} {_shown(one, column)}" for seed, one in seeds.items()
        )
        return f"{_shown({column: value}, column)} ({each})"
    if value is None:
        return "-"
    if column in METRICS:
        return METRICS[column][1].format(value)
    if column == "method_shares":
        shares = [f"{g} {s:.1%}" for g, s in value.items() if s]
        return ", ".join(shares) or "none"
    if column == "extrapolated_share":
        return f"{value:.1%}"
    if column == "shares":
        return "; ".join(
            f"{side} {round(s['share'], 1):g}, covered "
            f"{'unknown' if s['covered'] is None else s['covered']}"
            for side, s in value.items()
        )
    if column == "paired":
        return "; ".join(
            f"{side} {v['verdict']}"
            + (f" ({'; '.join(v['figures'])})" if v["figures"] else "")
            for side, v in value.items()
        )
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _named(rows: list[dict]) -> str:
    """One configuration's `rows` by name: ``S1 at concurrency 1, 2 and 4``."""
    at = [str(r["concurrency"]) for r in rows]
    listed = at[0] if len(at) == 1 else f"{', '.join(at[:-1])} and {at[-1]}"
    return f"{rows[0]['configuration']} at concurrency {listed}"
