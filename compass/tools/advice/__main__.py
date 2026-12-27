# SPDX-License-Identifier: MIT
"""`compass advice`: a user's configuration space, expanded.

    compass advice SPACE OUT [--layouts] [--roofline ROOF_OUT]

SPACE is the space file, expanded by `space.expand`; OUT, made when absent,
gets `CANDIDATES`, the expansion: SPACE's path, its model, machine, store,
frozen commit, calibration config, workload, SLO and backend, its candidates
and their points, each point with each side's number of instances; and
`check.REUSE`, the reuse check's verdicts on each point's laws and memory
readings (`check.check`); and `check.STATES`, each candidate's state and each
of its points', every command that makes what one lacks, after a start of each
point that could be searched (`check.states`). It prints the head the check
took, or why the tree is refused, then each candidate with its ATOM basis,
each departure with its reason, its verdicts, its state and the ranks of each
point it lists (`check.ranks`). Then each
searchable point is simulated into its run directory under `simulate.RUNS`, a
finished one skipped, and `simulate.SIMULATED` gets each point's outcome
(`simulate.simulate`), printed with the CPU seconds the points took. Last,
`results.RESULTS` gets the results (`results.results`), printed: the SLO, the
result table, a row per point with its SLO mark, and each command that makes
what a point lacks, recommending none; and `dashboard.FILE` gets the dashboard
(`dashboard.write`), with the reference layer in the file ``--reference``
names, when given (`dashboard.reference`). When SPACE differs from the search
OUT holds only in its SLO, the results and the dashboard alone are made again,
from the verdicts, states and outcomes OUT holds, and nothing is checked or
simulated; a search that did not end holds no outcomes, so the next is whole.
Beside SPACE and the store and laws the check reads, it reads OUT's last
search: an SLO-only rerun takes its `CANDIDATES`, `check.REUSE`,
`check.STATES` and `simulate.SIMULATED` as they are, and each point's run
directory is read to skip a finished point, for its metrics and for the
dashboard. It writes nothing when SPACE or the reference layer refuses.

A pd point, whose counts it sizes, runs no simulation of its own. Before
the check, SPACE's traces are replayed at each pd point's concurrency
(`replay.lanes`, refused as SPACE is), and each pd candidate's probe file,
the designed steps' values at each of its points' concurrency
(`size.probe`), is written into OUT's `PROBES` and named in its
``size_probe``, which `CANDIDATES` holds; the check starts the point 1P1D
under it. Its inputs are then read from that start's records
(`size_inputs.inputs`), refusing its candidate where one is missing or where
a side's instance cannot hold the longest prompt the lanes send
(`size_inputs.check_ceilings`), and its
search (`size.Search`) plans the first round from N*, refusing the point
where no deployment is stable. Each round's deployments join as P/D points
(`_planned`), judged as their pd point (`check.sized`), simulated, and their
result rows' SLO marks (`results.met`) plan the next round, until one adds
nothing; `simulate.SIMULATED` gets every point's outcome. `results.SIZING`
gets each pd point's search, printed with its simulated points and the
smallest meeting the SLO (`results.sizing`). An SLO-only rerun of a space
holding a pd point plans its rounds again from the outcomes OUT holds,
simulating only the points they add.

A budget space is searched in two phases. Phase one judges each side's
layouts (`check.layouts`), written into OUT's `check.LAYOUTS` and printed;
with ``--layouts`` nothing more runs, and a space with no budget refuses
it. Phase two takes each pair of layouts searchable or lacking a law whose
1P1D fits the budget as a pd candidate (`space.pairs`), its points checked
and started as above from the configs phase one resolved, each pair's state
added to `check.LAYOUTS`: a pair with a side lacking a law gets its side
pair's command and no start. Each started pair's point plans no rounds of
its own: per concurrency, one cell (`size.Cell`) over those points' searches
plans rounds of P/D points across the pairs, simulated as a pd point's are,
the outcomes it reads its rows' (`results.outcomes`), until a round adds
nothing; `results.SIZING` gets each cell, printed with its simulated points
(`results.cells`). Each cell bounds its deployments under the margins in
force (`_margins`): `bounds.MARGINS`, each widened by the one SPACE's
``margins`` states, with its source. A rerun of a budget space differing
from OUT's search only in its SLO or its margins keeps the layouts, the
pairs and their starts, and plans each cell's rounds again from the
outcomes OUT holds, simulating only the points they add.

``--roofline ROOF_OUT`` names the same budget space's search on the step
roofline at the same head, refused by name where SPACE states no budget or
is priced by the step roofline, where ROOF_OUT's expansion differs from
SPACE's but in its backend, or its `check.LAYOUTS` states another head.
Each pair with a side lacking a law is sized from ROOF_OUT's start of it,
each step price lowered by the roofline's margin in force
(`bounds.lowered`), and judged and bounded in a cell of its own under the
margins in force, never walked, so `results.cells` bounds each layout
lacking a law against the walked cell's B*; a pair ROOF_OUT holds no start
of gets ROOF_OUT's state and line, and no bound.
"""

import argparse
import json
import sys
from pathlib import Path

from compass.cost import node
from compass.cost.records import LAYOUTS, REUSE, STATES
from compass.cost.refusal import SizeRefusal
from compass.engines.atom.advice import size_inputs
from compass.engines.atom.advice.check import (
    check,
    layouts,
    ranks,
    states,
)
from compass.engines.atom.run import STEP_ROOFLINE
from compass.tools.advice import bounds, dashboard, replay, results, simulate, size
from compass.tools.advice.check import layout_lines, lines, sized, state_lines
from compass.tools.advice.space import LMCACHE_PORTS, expand, pairs
from compass.tools.cli import refusing

PROG = "compass advice"
#: The expansion, in OUT.
CANDIDATES = "candidates.json"
#: Each pd candidate's probe file, ``<candidate>.json``, in OUT.
PROBES = "probes"
#: The states of the layouts phase two pairs.
PAIRED = ("searchable", "lacking a law")


@node.sigterm_raises(PROG)
def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=PROG)
    parser.add_argument("space", type=Path, help="the space file")
    parser.add_argument("out", type=Path, help="the search's directory")
    parser.add_argument(
        "--reference",
        type=Path,
        help="a reference layer for the dashboard: its source and its curves",
    )
    parser.add_argument(
        "--layouts",
        action="store_true",
        help="a budget space's phase one alone: each side's layouts judged",
    )
    parser.add_argument(
        "--roofline",
        type=Path,
        help="the same budget space's search on the step roofline at the same head,"
        " whose starts bound each layout lacking a law",
    )
    args = parser.parse_args(argv)
    # Whole, so each path and command naming OUT holds from any directory.
    args.out = args.out.resolve()
    expansion = expand(args.space)
    budgeted = "budget" in expansion
    if args.layouts and not budgeted:
        raise ValueError(
            f"--layouts: {args.space} states no budget, so it generates no layouts"
        )
    roof = _roofline(args, expansion) if args.roofline else None
    layer = dashboard.reference(args.reference) if args.reference else None
    lanes = {} if budgeted else _lanes(expansion)
    args.out.mkdir(parents=True, exist_ok=True)
    earlier = seen = None
    if budgeted and not args.layouts:
        earlier = _only_slo_changed(expansion, args.out)
    if earlier:
        # The layouts, the pairs and their starts kept: OUT's expansion.
        expansion = earlier[0] | {k: expansion[k] for k in ("slo", "margins")}
        listed = json.loads((args.out / LAYOUTS).read_text())
    elif budgeted:
        listed, seen = layouts(expansion, args.out)
        print("\n".join(layout_lines(listed)))
        print(f"each side's layouts in {args.out / LAYOUTS}")
        if args.layouts:
            return
        paired = {
            side: {(o["name"], o["mtp"]) for o in laid if o["state"] in PAIRED}
            for side, laid in listed["sides"].items()
        }
        candidates, points = pairs(expansion, paired)
        expansion |= {"candidates": candidates, "points": points}
    if roof and roof[LAYOUTS]["head"] != listed["head"]:
        raise ValueError(
            f"--roofline {args.roofline}: its {LAYOUTS} states head "
            f"{_commit(roof[LAYOUTS])}, this search's {_commit(listed)}"
        )
    if budgeted:
        lanes = _lanes(expansion)
    _probes(expansion, lanes, args.out)
    if not budgeted:
        earlier = _only_slo_changed(expansion, args.out)
    written = args.out / CANDIDATES
    written.write_text(json.dumps(expansion, indent=1) + "\n")
    if earlier:
        again = "nothing checked or simulated"
        if lanes:
            again = "nothing checked, each pd point's rounds planned again"
        if budgeted:
            again = "nothing checked, each cell's rounds planned again"
        print(
            f"{args.space} differs from the search in {args.out} only in its SLO"
            f"{' or its margins' if budgeted else ''}: "
            f"its results again, {again}"
        )
        judged, found, outcome = earlier[1:]
    else:
        judged, found, outcome = _search(expansion, args.out, seen)
        if budgeted:
            _paired(listed, found, args.out)
    walk = _cells if budgeted else _sizing
    walked, shown = walk(expansion, judged, found, outcome, lanes, args.out)
    held = results.results(
        expansion | {"points": shown}, judged, found, outcome, args.out
    )
    if budgeted:
        lacking = _lacking(expansion, found, lanes, listed, roof) if roof else {}
        print("\n".join(results.cells(walked, held, args.out, lacking)))
    elif lanes:
        print("\n".join(results.sizing(walked, held, args.out)))
    print("\n".join(results.lines(held)))
    print(f"the results in {args.out / results.RESULTS}")
    print(f"the dashboard in {dashboard.write(args.out, written, layer)}")
    candidates, points = len(expansion["candidates"]), len(expansion["points"])
    print(f"{candidates} candidates and {points} points in {written}")


def _search(expansion: dict, out: Path, seen=None) -> tuple[dict, dict, dict]:
    """Check and simulate `expansion` into `out`, from the configs a phase
    one resolved into `seen`, printing each step: its verdicts, states and
    outcomes."""
    # A search stopped before its outcomes holds none, so the next is whole.
    for name in (simulate.SIMULATED, results.RESULTS, results.SIZING, dashboard.FILE):
        (out / name).unlink(missing_ok=True)
    judged, verdicts = check(expansion, out, seen), out / REUSE
    found = states(expansion, judged, out)
    if head := judged["head"]:
        print(
            f"the reuse check at {head['commit']} ({head['ref']}), ATOM digest "
            f"{head['atom']}: verdicts in {verdicts}"
        )
    else:
        print(f"the reuse check refuses: {judged['refused']['reason']}")
    for candidate in expansion["candidates"]:
        print(f"{candidate['name']}: {candidate['deployment']}, {candidate['basis']}")
        for what, reason in candidate["departures"].items():
            print(f"  {what} departs: {reason}")
        if not judged["refused"]:
            print("\n".join(lines(judged["candidates"][candidate["name"]])))
        print("\n".join(state_lines(found[candidate["name"]])))
        listed = found[candidate["name"]]["points"]
        if held := [p for p in expansion["points"] if p["name"] in listed]:
            print("  ranks: " + ", ".join(f"{p['name']} {ranks(p)}" for p in held))
    searchable = sum(
        v["state"] == "searchable" for s in found.values() for v in s["points"].values()
    )
    print(f"{searchable} points searchable, each state in {out / STATES}")
    # A pd point is sized, and the points its rounds plan simulated.
    listed = [p for p in expansion["points"] if p["counts"] is not None]
    outcome = simulate.simulate(expansion | {"points": listed}, judged, found, out)
    print(f"each simulated point in {out / simulate.SIMULATED}:")
    print("\n".join(simulate.lines(outcome)))
    return judged, found, outcome


def _lanes(expansion: dict) -> dict:
    """The replay's lanes of `expansion`'s traces at each pd point's
    concurrency, by concurrency; none without a pd point."""
    at = sorted({p["concurrency"] for p in expansion["points"] if p["counts"] is None})
    if not at:
        return {}
    chains = replay.chains(expansion["workload"]["traces"])
    return {c: replay.lanes(chains, c) for c in at}


def _probes(expansion: dict, lanes: dict, out: Path) -> None:
    """Write each pd candidate's probe file into `out`'s `PROBES`, the
    designed steps' values at each of its points' concurrency from `lanes`,
    and name it in the candidate's ``size_probe``."""
    for candidate in expansion["candidates"]:
        if candidate["deployment"] != "pd":
            continue
        at = out / PROBES / f"{candidate['name']}.json"
        at.parent.mkdir(exist_ok=True)
        mine = [p for p in expansion["points"] if p["candidate"] == candidate["name"]]
        at.write_text(json.dumps(size.probe(*(lanes[p["concurrency"]] for p in mine))))
        candidate["size_probe"] = str(at)


def _sizing(
    expansion: dict, judged: dict, found: dict, outcome: dict, lanes: dict, out: Path
) -> tuple[dict, list]:
    """Size each pd point of `expansion` (`_searches`) and walk its rounds:
    each round's points judged as their pd point, those the outcomes
    `outcome` lacks simulated into `out` and joined to it, then the next
    round planned from the SLO marks of their result rows, until a round adds
    nothing. Each pd point's point, search and refusal, by its name; and the
    points the results show, each pd point sized replaced by the points its
    rounds planned, in their order."""
    searches = _searches(expansion, found, lanes)
    for name, (point, search, _) in searches.items():
        try:
            search.plan()
        except ValueError as refusal:
            searches[name] = point, search, _refuse(found, point, refusal)
    rounds = {n: s.rounds[0] for n, (_, s, refused) in searches.items() if not refused}
    ports = {p["lmcache_port"] for p in expansion["points"] if "lmcache_port" in p}
    planned, shown = {}, expansion["points"]
    while rounds:
        new = []
        for name, taken in rounds.items():
            point, search, _ = searches[name]
            given = [(point, p.deployment, p.why) for p in taken]
            ones = _round(
                judged, found, given, ports, f"{name}: round {len(search.rounds)}"
            )
            planned.setdefault(name, []).extend(ones)
            new += ones
        shown = [q for p in expansion["points"] for q in planned.get(p["name"], [p])]
        written = _ran(expansion, judged, found, outcome, new, shown, out)
        walked, rounds = rounds, {}
        for name in walked:
            point, search, _ = searches[name]
            if taken := search.plan(results.met(written, point, search)):
                rounds[name] = taken
    return searches, shown


def _cells(
    expansion: dict, judged: dict, found: dict, outcome: dict, lanes: dict, out: Path
) -> tuple[dict, list]:
    """Walk each concurrency's cell of the budget space `expansion` over its
    started pairs' searches (`_searches`): each round's points judged as their
    pair's pd point, those the outcomes `outcome` lack simulated into `out` and
    joined to it, then the next round planned from their rows, until a round
    adds nothing. Each cell by its concurrency; and the points the results
    show: each pair's point not searchable, then each cell's planned points in
    the order its rounds took them. A pair whose estimate refuses a
    deployment is refused at that point, out of its cell. Each cell bounds
    under the margins in force (`_margins`)."""
    searches, margins = _searches(expansion, found, lanes), _margins(expansion)
    candidates = {c["name"]: c for c in expansion["candidates"]}
    cells, by_pair = {}, {}
    for n in expansion["workload"]["concurrency"]:
        held = {}
        for point, search, _ in searches.values():
            if point["concurrency"] != n:
                continue
            try:
                search.row(1, 1)
            except ValueError as refusal:
                _refuse(found, point, refusal)
                continue
            held[point["candidate"]] = search
            by_pair[point["candidate"], n] = point
        if held:
            sides = {pair: candidates[pair]["values"] for pair in held}
            cells[n] = size.Cell(held, sides, expansion["budget"], margins)
    rounds = {n: taken for n, cell in cells.items() if (taken := cell.plan())}
    ports = {p["lmcache_port"] for p in expansion["points"] if "lmcache_port" in p}
    planned = {n: [] for n in cells}
    left = [p for p in expansion["points"] if _state(found, p) != "searchable"]
    shown = left
    while rounds:
        new = []
        for n, taken in rounds.items():
            given = [(by_pair[t.pair, n], t.deployment, t.why) for t in taken]
            ones = _round(
                judged, found, given, ports, f"cell c{n}: round {len(cells[n].rounds)}"
            )
            planned[n] += ones
            new += ones
        shown = left + [q for n in cells for q in planned[n]]
        written = _ran(expansion, judged, found, outcome, new, shown, out)
        walked, rounds = rounds, {}
        for n in walked:
            if taken := cells[n].plan(results.outcomes(written, cells[n])):
                rounds[n] = taken
    return cells, shown


def _round(judged: dict, found: dict, given: list, ports: set, head: str) -> list:
    """The P/D points of a round's deployments `given`, each its pd point,
    ``(prefill, decode)`` and why, each judged as its pd point
    (`check.sized`), printed after `head` with why."""
    ones = [_planned(point, deployment, ports) for point, deployment, _ in given]
    said = ", ".join(f"{q['name']} ({why})" for q, (*_, why) in zip(ones, given))
    print(f"{head}: {said}")
    for one, (point, *_) in zip(ones, given):
        sized(judged, found, point, one)
    return ones


def _ran(expansion, judged, found, outcome: dict, new: list, shown: list, out: Path):
    """Simulate the points of `new` that `outcome` lacks, join their
    outcomes to it and write them all, as a rerun reads them; then the
    results of the points `shown`, written."""
    if fresh := [p for p in new if p["name"] not in outcome["points"]]:
        done = simulate.simulate(expansion | {"points": fresh}, judged, found, out)
        print("\n".join(simulate.lines(done)))
        outcome |= done | {"points": outcome["points"] | done["points"]}
        text = json.dumps(outcome, indent=1) + "\n"
        (out / simulate.SIMULATED).write_text(text)
    return results.results(expansion | {"points": shown}, judged, found, outcome, out)


def _state(found: dict, point: dict) -> str:
    """`point`'s state in `found`, or its candidate's."""
    held = found[point["candidate"]]
    return held["points"].get(point["name"], held)["state"]


def _refuse(found: dict, point: dict, refusal: ValueError) -> str:
    """Refuse `point` in `found` with the estimate's `refusal`: why."""
    why = str(refusal)
    found[point["candidate"]]["points"][point["name"]] = {
        "state": "refused",
        "why": [why],
        "made_by": [],
    }
    return why


def _paired(listed: dict, found: dict, out: Path) -> None:
    """Add each pair's state in `found`, its candidate's, to phase one's
    `listed`, written into `out`'s `LAYOUTS`, and print it."""
    for name, state in found.items():
        listed["pairs"][name] = {"state": state["state"], "why": state["why"]}
        why = f": {'; '.join(state['why'])}" if state["why"] else ""
        print(f"pair {name}: {state['state']}{why}")
    (out / LAYOUTS).write_text(json.dumps(listed, indent=1) + "\n")


def _searches(expansion: dict, found: dict, lanes: dict) -> dict:
    """Each pd point of `expansion` whose state in `found` is searchable,
    its inputs read from its start's records (`size_inputs.inputs`) and the
    replay's `lanes` at its concurrency: its point, its search, which has
    planned no round, and None, by its name. An input's refusal refuses its
    candidate in `found`, leaving its points out, as does a side whose
    instance cannot hold the longest prompt the lanes send at that
    concurrency (`size_inputs.check_ceilings`)."""
    candidates = {c["name"]: c for c in expansion["candidates"]}
    traces, searches = expansion["workload"]["traces"], {}
    for point in expansion["points"]:
        name, held = point["name"], found[point["candidate"]]
        state = held["points"].get(name, held)
        if point["counts"] is not None or state["state"] != "searchable":
            continue
        candidate, at = candidates[point["candidate"]], Path(state["start"])
        lanes_at = lanes[point["concurrency"]]
        try:
            got = size_inputs.inputs(at, expansion["machine"], candidate, point)
            size_inputs.check_ceilings(at, point, _longest(lanes_at))
        except SizeRefusal as refusal:
            why = {"why": [str(refusal)], "made_by": [], "points": {}}
            found[candidate["name"]] = {"state": "refused"} | why
            searches = {
                k: v
                for k, v in searches.items()
                if v[0]["candidate"] != candidate["name"]
            }
            continue
        search = size.Search(size.inputs(got, lanes_at, traces))
        searches[name] = point, search, None
    return searches


def _longest(lanes) -> int:
    """The longest prompt the replay's `lanes` send, warm-up included."""
    return max(e.request.isl for e in lanes.events)


def _roofline(args, expansion: dict) -> dict:
    """The step-roofline search ``--roofline`` names, its expansion, states
    and layouts by `CANDIDATES`, `STATES` and `LAYOUTS`; refused by name with
    ``--layouts``, where SPACE, expanded as `expansion`, states no budget or
    is priced by the step roofline, or where that search is not on the step
    roofline or its expansion differs from SPACE's but in its backend."""
    where, space = f"--roofline {args.roofline}", args.space
    if args.layouts or "budget" not in expansion:
        raise ValueError(f"{where}: {space} runs no budget search's phase two")
    if expansion["backend"] == STEP_ROOFLINE:
        raise ValueError(f"{where}: {space} is priced by the step roofline itself")
    held = {
        n: json.loads((args.roofline / n).read_text())
        for n in (CANDIDATES, STATES, LAYOUTS)
    }
    was, now = held[CANDIDATES], json.loads(json.dumps(expansion))
    if was["backend"] != STEP_ROOFLINE:
        raise ValueError(f"{where}: its search is priced by {was['backend']}")
    # Phase two's pairs and SPACE's own path are no part of what it expands.
    apart = [
        k
        for k in sorted({*was, *now} - {"space", "backend", "candidates", "points"})
        if was.get(k) != now.get(k)
    ]
    if apart:
        raise ValueError(
            f"{where}: its expansion differs from {space}'s in {', '.join(apart)}, "
            "not in its backend alone"
        )
    return held


def _commit(listed: dict) -> str:
    """The commit of the head a phase one's `listed` states, or none."""
    return listed["head"]["commit"] if listed["head"] else "none"


def _margins(expansion: dict) -> dict:
    """The margins in force for the budget space `expansion`: `bounds.MARGINS`,
    each one its ``margins`` widens at that value, its source naming the
    space beside the code's."""
    held, space = dict(bounds.MARGINS), expansion["space"]
    for name, value in expansion["margins"].items():
        if value > (code := held[name]).value:
            widened = f"{space} widens it from {code.value:g}; {code.source}"
            held[name] = code._replace(value=value, source=widened)
    return held


def _lacking(expansion: dict, found: dict, lanes: dict, listed: dict, roof: dict):
    """By concurrency, the pairs of `expansion` with a side whose layout
    phase one's `listed` holds lacking a law, a `results.Lacking`, their
    states in `found`: each the step-roofline search `roof` (`_roofline`)
    started sized from that start (`_lowered`), in a `size.Cell` of their
    own under the margins in force (`_margins`), never walked; each other
    with why `roof` holds no start of it. Empty without such a pair."""
    lacking = {
        side: {o["name"] for o in laid if o["state"] == "lacking a law"}
        for side, laid in listed["sides"].items()
    }
    candidates = {c["name"]: c for c in expansion["candidates"]}
    sides = {
        pair: lacked
        for pair, c in candidates.items()
        if (lacked := {s: v for s, v in c["values"].items() if v in lacking[s]})
    }
    if not sides:
        return {}
    held, margins = {}, _margins(expansion)
    for n in expansion["workload"]["concurrency"]:
        searches, unstarted = {}, {}
        for pair in sides:
            try:
                searches[pair] = _lowered(roof, candidates[pair], n, lanes[n], margins)
            except ValueError as why:
                unstarted[pair] = str(why)
        cell = None
        if searches:
            values = {pair: candidates[pair]["values"] for pair in searches}
            cell = size.Cell(searches, values, expansion["budget"], margins)
        states = {pair: found[pair] for pair in sides}
        given = cell, unstarted, sides, states, expansion["budget"]
        held[n] = results.Lacking(*given)
    return held


def _lowered(roof: dict, candidate: dict, n: int, lanes, margins: dict) -> size.Search:
    """`candidate`'s search at concurrency `n` on the replay's `lanes`, sized
    from the step-roofline search `roof`'s start of it (`size_inputs.inputs`),
    each step price lowered by the roofline's margin in `margins`
    (`bounds.lowered`).
    Refused with `roof`'s state and line where it holds no start of it, or
    with the refusal of an input, of a side's prompt ceiling
    (`size_inputs.check_ceilings`) or of the estimate."""
    pair, expansion = candidate["name"], roof[CANDIDATES]
    if (held := roof[STATES].get(pair)) is None:
        laid = {(s, o["name"]): o for s, h in roof[LAYOUTS]["sides"].items() for o in h}
        why = [
            f"{side} {name} {_line(laid[side, name])}"
            for side, name in candidate["values"].items()
            if laid[side, name]["state"] != "searchable"
        ]
        raise ValueError(
            f"the step-roofline search has no pair {pair}: " + "; ".join(why)
        )
    name = f"{pair}-c{n}"
    if (state := held["points"].get(name, held))["state"] != "searchable":
        raise ValueError(f"the step-roofline search's start of {name}: {_line(state)}")
    point = next(p for p in expansion["points"] if p["name"] == name)
    at, machine = Path(state["start"]), expansion["machine"]
    got = size_inputs.inputs(at, machine, candidate, point)
    size_inputs.check_ceilings(at, point, _longest(lanes))
    given = size.inputs(got, lanes, expansion["workload"]["traces"])
    mu, itl = bounds.lowered(given.mu.value, given.itl.value, margins)
    m = f", lowered by the roofline's margin {margins['roofline'].value:g}"
    search = size.Search(
        given._replace(
            mu=size.Given(mu, given.mu.source + m),
            itl=size.Given(itl, given.itl.source + m),
        )
    )
    search.row(1, 1)
    return search


def _line(state: dict) -> str:
    """A state, its reasons and commands."""
    return ": ".join([state["state"], *state["why"], *state["made_by"]])


def _planned(point: dict, deployment: tuple, ports: set) -> dict:
    """The P/D point a round plans at `deployment`, ``(prefill, decode)``,
    for the pd `point`: its instances, named ``<candidate>-<x>p<y>d-c<n>``
    (`size.named`), with those counts; on a point offloading to an lmcache
    server, the first of `LMCACHE_PORTS` that `ports`, those taken, lacks,
    then taken, as points run at once each reach their own server."""
    x, y = deployment
    counts = {"prefill": x, "decode": y}
    planned = point | {"name": size.named(point, deployment), "counts": counts}
    if "lmcache_port" in point:
        planned["lmcache_port"] = next(p for p in LMCACHE_PORTS if p not in ports)
        ports.add(planned["lmcache_port"])
    return planned


def _only_slo_changed(expansion: dict, out: Path) -> tuple | None:
    """The expansion, verdicts, states and outcomes of the search `out`
    holds, when `expansion` differs from it in its SLO alone, or a budget
    space's in its SLO or its margins alone, which judge and bound the
    outcomes OUT holds; else None. A budget space's candidates and points
    are its pairs, which the check's phase one gives, so they are left out
    of the comparison."""
    held = [out / n for n in (CANDIDATES, REUSE, STATES, simulate.SIMULATED)]
    if not all(path.is_file() for path in held):
        return None
    was, now = json.loads(held[0].read_text()), json.loads(json.dumps(expansion))
    if "budget" in now:
        was, now = (
            {k: v for k, v in one.items() if k not in ("candidates", "points")}
            for one in (was, now)
        )
    apart = [was.pop(k, None) != now.pop(k, None) for k in ("slo", "margins")]
    if not any(apart) or was != now:
        return None
    return tuple(json.loads(path.read_text()) for path in held)


if __name__ == "__main__":
    refusing(PROG, main, sys.argv[1:])
