# SPDX-License-Identifier: MIT
"""`compass advice`: a user's configuration space, expanded.

    compass advice SPACE OUT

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
(`size_inputs.inputs`), refusing its candidate where one is missing, and its
search (`size.Search`) plans the first round from N*, refusing the point
where no deployment is stable. Each round's deployments join as P/D points
(`_planned`), judged as their pd point (`check.sized`), simulated, and their
result rows' SLO marks (`results.met`) plan the next round, until one adds
nothing; `simulate.SIMULATED` gets every point's outcome. `results.SIZING`
gets each pd point's search, printed with its simulated points and the
smallest meeting the SLO (`results.sizing`). An SLO-only rerun of a space
holding a pd point plans its rounds again from the outcomes OUT holds,
simulating only the points they add.
"""

import argparse
import json
import sys
from pathlib import Path

from compass.engines.atom.advice import size_inputs
from compass.engines.atom.advice.check import (
    REUSE,
    ROUTER,
    STATES,
    check,
    lines,
    ranks,
    sized,
    state_lines,
    states,
)
from compass.tools.advice import dashboard, replay, results, simulate, size
from compass.tools.advice.space import LMCACHE_PORTS, expand
from compass.tools.cli import refusing

PROG = "compass advice"
#: The expansion, in OUT.
CANDIDATES = "candidates.json"
#: Each pd candidate's probe file, ``<candidate>.json``, in OUT.
PROBES = "probes"


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=PROG)
    parser.add_argument("space", type=Path, help="the space file")
    parser.add_argument("out", type=Path, help="the search's directory")
    parser.add_argument(
        "--reference",
        type=Path,
        help="a reference layer for the dashboard: its source and its curves",
    )
    args = parser.parse_args(argv)
    # Whole, so each path and command naming OUT holds from any directory.
    args.out = args.out.resolve()
    expansion = expand(args.space)
    layer = dashboard.reference(args.reference) if args.reference else None
    lanes = _lanes(expansion)
    args.out.mkdir(parents=True, exist_ok=True)
    _probes(expansion, lanes, args.out)
    earlier = _only_slo_changed(expansion, args.out)
    written = args.out / CANDIDATES
    written.write_text(json.dumps(expansion, indent=1) + "\n")
    if earlier:
        again = "nothing checked or simulated"
        if lanes:
            again = "nothing checked, each pd point's rounds planned again"
        print(
            f"{args.space} differs from the search in {args.out} only in its SLO: "
            f"its results again, {again}"
        )
        judged, found, outcome = earlier
    else:
        judged, found, outcome = _search(expansion, args.out)
    searches, shown = _sizing(expansion, judged, found, outcome, lanes, args.out)
    held = results.results(
        expansion | {"points": shown}, judged, found, outcome, args.out
    )
    if lanes:
        print("\n".join(results.sizing(searches, held, args.out)))
    print("\n".join(results.lines(held)))
    print(f"the results in {args.out / results.RESULTS}")
    print(f"the dashboard in {dashboard.write(args.out, written, layer)}")
    candidates, points = len(expansion["candidates"]), len(expansion["points"])
    print(f"{candidates} candidates and {points} points in {written}")


def _search(expansion: dict, out: Path) -> tuple[dict, dict, dict]:
    """Check and simulate `expansion` into `out`, printing each step: its
    verdicts, states and outcomes."""
    # A search stopped before its outcomes holds none, so the next is whole.
    for name in (simulate.SIMULATED, results.RESULTS, results.SIZING, dashboard.FILE):
        (out / name).unlink(missing_ok=True)
    judged, verdicts = check(expansion, out), out / REUSE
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
    rounds = {n: s.rounds[0] for n, (_, s, refused) in searches.items() if not refused}
    ports = {p["lmcache_port"] for p in expansion["points"] if "lmcache_port" in p}
    planned, shown = {}, expansion["points"]
    while rounds:
        new = []
        for name, taken in rounds.items():
            point, search, _ = searches[name]
            ones = [_planned(point, p.deployment, ports) for p in taken]
            said = ", ".join(f"{q['name']} ({p.why})" for q, p in zip(ones, taken))
            print(f"{name}: round {len(search.rounds)}: {said}")
            for one in ones:
                sized(judged, found, point, one)
            planned.setdefault(name, []).extend(ones)
            new += ones
        if fresh := [p for p in new if p["name"] not in outcome["points"]]:
            done = simulate.simulate(expansion | {"points": fresh}, judged, found, out)
            print("\n".join(simulate.lines(done)))
            outcome |= done | {"points": outcome["points"] | done["points"]}
            # Every point's outcome, as a rerun reads them.
            text = json.dumps(outcome, indent=1) + "\n"
            (out / simulate.SIMULATED).write_text(text)
        shown = [q for p in expansion["points"] for q in planned.get(p["name"], [p])]
        written = results.results(
            expansion | {"points": shown}, judged, found, outcome, out
        )
        walked, rounds = rounds, {}
        for name in walked:
            point, search, _ = searches[name]
            if taken := search.plan(results.met(written, point, search)):
                rounds[name] = taken
    return searches, shown


def _searches(expansion: dict, found: dict, lanes: dict) -> dict:
    """Each pd point of `expansion` whose state in `found` is searchable,
    its inputs read from its start's records (`size_inputs.inputs`) and the
    replay's `lanes` at its concurrency, and its search's first round planned:
    its point, search and None, by its name. An input's refusal refuses its
    candidate in `found`, leaving its points out; the estimate's refuses the
    point there, kept with why."""
    candidates = {c["name"]: c for c in expansion["candidates"]}
    traces, searches = expansion["workload"]["traces"], {}
    for point in expansion["points"]:
        name, held = point["name"], found[point["candidate"]]
        state = held["points"].get(name, held)
        if point["counts"] is not None or state["state"] != "searchable":
            continue
        candidate = candidates[point["candidate"]]
        try:
            got = size_inputs.inputs(
                Path(state["start"]), expansion["machine"], candidate, point, ROUTER
            )
        except size_inputs.SizeRefusal as refusal:
            why = {"why": [str(refusal)], "made_by": [], "points": {}}
            found[candidate["name"]] = {"state": "refused"} | why
            searches = {
                k: v
                for k, v in searches.items()
                if v[0]["candidate"] != candidate["name"]
            }
            continue
        search = size.Search(size.inputs(got, lanes[point["concurrency"]], traces))
        refused = None
        try:
            search.plan()
        except ValueError as refusal:
            refused = str(refusal)
            held["points"][name] = {"state": "refused", "why": [refused], "made_by": []}
        searches[name] = point, search, refused
    return searches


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
    """The verdicts, states and outcomes of the search `out` holds, when
    `expansion` differs from it in its SLO alone; else None."""
    held = [out / n for n in (CANDIDATES, REUSE, STATES, simulate.SIMULATED)]
    if not all(path.is_file() for path in held):
        return None
    was, now = json.loads(held[0].read_text()), json.loads(json.dumps(expansion))
    if was.pop("slo") == now.pop("slo") or was != now:
        return None
    return tuple(json.loads(path.read_text()) for path in held[1:])


if __name__ == "__main__":
    refusing(PROG, main, sys.argv[1:])
