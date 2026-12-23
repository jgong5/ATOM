# SPDX-License-Identifier: MIT
"""The margins a budget cell's bounds take, measured over simulated points.

    python -m compass.tools.advice.margins [--budget OUT]... \
        [--backtest FILE --summaries DIR...] --out FILE

Each OUT is a budget search `compass advice` made: each of its cells rebuilt
as `compass advice` builds it, from OUT's expansion and states and the starts
they name (`__main__._searches`, `size.Cell`), beside its result rows. FILE
is the sizing backtest's ``backtest.json`` (`size.backtest`), each counted
point's record beside its row in the summaries the DIRs hold, which states
its throughput per GPU (``y``) and its TTFT p90; such a point meets the SLO
as the backtest calls a point stable, TTFT p90 at most `size.STABLE_TTFT_S`.

Each point is printed with its deployment, its GPUs, its binding check and
ratio, its SLO mark, and its simulated throughput per GPU over its estimate
(`size.Cell.throughput`, or the record's row) and over its level's
closed-loop bound B1 (`bounds.closed_loop`, no margin); a point with no
throughput, or with a refusal, with why, and it enters no margin. Then, over
the others, each with its point, output and concurrency:

- the stability margin: the largest binding ratio less 1 among the points
  that met the SLO;
- the estimate's margin: the worst simulated over estimated throughput less
  1 among the points at `bounds.BOUNDED_FROM` and up within 1 + s, s the
  larger of the stability margin and `bounds.MARGINS`' (``stability``);
- the closed-loop margin: the worst simulated over B1 less 1 among the
  points at `bounds.BOUNDED_FROM` and up, below which neither bound skips.

Each is 0 at least. FILE, the ``--out``, gets the points and the margins as
JSON. It sets no margin.
"""

import argparse
import json
import sys
from pathlib import Path

from compass.cost.records import STATES
from compass.tools.advice import __main__ as advice
from compass.tools.advice import bounds, replay, results, size

#: Each margin's name in a line, and what it is the worst of.
SAID = {
    "stability": ("the stability margin", "the largest binding ratio meeting the SLO"),
    "estimate": (
        "the estimate's margin",
        "the worst simulated over estimated throughput within 1 + s at c >= {}",
    ),
    "closed-loop": ("the closed-loop margin", "the worst simulated over B1 at c >= {}"),
}


def budget(out: Path) -> list[dict]:
    """Each point a cell of the budget search in `out` planned, in its
    results' order: its estimate from its cell rebuilt as `compass advice`
    builds it, beside its result row."""
    expansion = json.loads((out / advice.CANDIDATES).read_text())
    if "budget" not in expansion:
        raise ValueError(f"{out}: a search of a space with no budget")
    found = json.loads((out / STATES).read_text())
    rows = json.loads((out / results.RESULTS).read_text())["rows"]
    searches = advice._searches(expansion, found, advice._lanes(expansion))
    candidates = {c["name"]: c for c in expansion["candidates"]}
    keys = {}
    for c in expansion["workload"]["concurrency"]:
        held = {}
        for point, search, _ in searches.values():
            if point["concurrency"] != c:
                continue
            try:
                search.row(1, 1)
            except ValueError:
                # Refused out of its cell, as `compass advice` refuses it.
                continue
            held[point["candidate"]] = search
        if held:
            sides = {pair: candidates[pair]["values"] for pair in held}
            cell = size.Cell(held, sides, expansion["budget"])
            keys |= {cell.named(k): (cell, k) for k in cell.placed}
    reported = []
    for row in (r for r in rows if r["point"] in keys):
        cell, key = keys[row["point"]]
        (x, y), sides, judged = key[1], cell.sides[key[0]], cell.row(key)
        one = {
            "point": row["point"],
            "output": str(out),
            "concurrency": cell.concurrency,
            "deployment": f"{x}P{y}D P {sides['prefill']} + D {sides['decode']}",
            "gpus": judged.gpus,
            "binds": judged.binds,
            "ratio": judged.ratios[judged.binds],
            "met": bool(row["slo_met"]) and not row["refusal"],
            "slo_mark": row["slo_mark"],
            "refusal": row["refusal"],
        }
        loop = bounds.closed_loop(cell.lanes, judged.gpus)
        reported.append(
            _rated(one, row["throughput per GPU"], cell.throughput(key), loop)
        )
    return reported


def backtest(path: Path, dirs: list) -> list[dict]:
    """Each point of the backtest's record `path`, in its order, beside its
    row in the summaries `dirs` hold."""
    summaries = {}
    for summary in sorted(f for d in map(Path, dirs) for f in d.glob("*.jsonl")):
        for line in summary.read_text().splitlines():
            row = json.loads(line)
            if row["tag"] in summaries:
                raise ValueError(f"{summary}: tag {row['tag']} is another row's")
            summaries[row["tag"]] = row
    reported = []
    for entry in json.loads(path.read_text()):
        if (tag := entry["tag"]) not in summaries:
            raise ValueError(f"{path}: no summary row is {tag}")
        s = summaries[tag]
        ttft = {"p90 TTFT": s["ttft_ms"][2] / 1e3, "p90 interactivity": None}
        missed = results._missed(ttft, {"max_ttft_p90_s": size.STABLE_TTFT_S})
        one = {
            "point": tag,
            "output": str(path),
            "concurrency": s["conc"],
            "deployment": entry["model"],
            "gpus": s["gpus"],
            "binds": None,
            "ratio": None,
            "met": not missed,
            "slo_mark": "; ".join(missed) or "met",
            "refusal": entry.get("refused"),
        }
        if one["refusal"]:
            reported.append(_rated(one, None, None, None))
            continue
        (row,) = entry["rows"]
        got = {k: entry["inputs"][k]["value"] for k in ("Z", "ISL", "OSL")}
        lanes = replay.Lanes(
            None, entry["concurrency"], (), got["Z"], got["ISL"], got["OSL"], None
        )
        one |= {
            "deployment": f"{row['deployment']} {entry['model']}",
            "binds": row["binds"],
            "ratio": row["ratios"][row["binds"]],
        }
        estimate = row["rate"] * (lanes.isl + lanes.osl) / row["gpus"]
        loop = bounds.closed_loop(lanes, row["gpus"])
        reported.append(_rated(one, s["y"], estimate, loop))
    return reported


def _rated(one: dict, throughput, estimate, loop) -> dict:
    """The point `one` with its simulated throughput per GPU, its estimate
    and its B1, and the first over each, None without a throughput."""
    one |= {"throughput": throughput, "estimate": estimate, "closed_loop": loop}
    rated = throughput is not None
    return one | {
        "over_estimate": throughput / estimate if rated else None,
        "over_closed_loop": throughput / loop if rated else None,
    }


def margins(points: list, stability: float) -> dict:
    """The stability, the estimate's and the closed-loop margins over
    `points`, those with a throughput and no refusal, the last two over those
    at `bounds.BOUNDED_FROM` and up, by name, s the larger of the stability
    margin and `stability`."""
    counted = [p for p in points if p["throughput"] is not None and not p["refusal"]]
    held = {"stability": _worst([p for p in counted if p["met"]], "ratio")}
    s = max(held["stability"]["value"], stability)
    bounded = [p for p in counted if p["concurrency"] >= bounds.BOUNDED_FROM]
    within = [p for p in bounded if p["ratio"] <= 1 + s]
    held["estimate"] = _worst(within, "over_estimate") | {"s": s}
    held["closed-loop"] = _worst(bounded, "over_closed_loop")
    return held


def _worst(points: list, ratio: str) -> dict:
    """The point of `points` with the largest `ratio`: that ratio less 1, 0
    at least, the ratio, and the point's name, output and concurrency."""
    if not points:
        return dict.fromkeys(("ratio", "point", "output", "concurrency")) | {
            "value": 0.0
        }
    p = max(points, key=lambda p: p[ratio])
    named = {k: p[k] for k in ("point", "output", "concurrency")}
    return {"value": max(p[ratio] - 1, 0.0), "ratio": p[ratio]} | named


def lines(points: list, held: dict) -> list[str]:
    """Each point of `points` and each margin of `held` as a line."""
    said = []
    for p in points:
        head = f"{p['point']} ({p['output']}), c{p['concurrency']}: {p['deployment']}"
        head += f", {p['gpus']} GPUs"
        if p["binds"]:
            head += f"; {p['binds']} {p['ratio']:.2f}"
        if p["throughput"] is not None:
            head += (
                f"; {p['throughput']:,.1f} tok/s/GPU, {p['over_estimate']:.3f} of its"
                f" estimate {p['estimate']:,.1f}, {p['over_closed_loop']:.3f} of B1"
                f" {p['closed_loop']:,.1f}"
            )
        head += f"; SLO mark {p['slo_mark'] or 'none'}"
        if p["refusal"]:
            head += f"; in no margin: {p['refusal']}"
        said.append(head)
    for name, m in held.items():
        called, what = SAID[name]
        line = f"{called} {m['value']:.3f}: {what.format(bounds.BOUNDED_FROM)}"
        if name == "estimate":
            line += f", s {m['s']:.3f}"
        if m["point"] is None:
            said.append(f"{line}: no point")
            continue
        said.append(
            f"{line}, {m['ratio']:.3f}, {m['point']} ({m['output']}),"
            f" c{m['concurrency']}"
        )
    return said


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="python -m compass.tools.advice.margins")
    parser.add_argument(
        "--budget",
        type=Path,
        action="append",
        default=[],
        metavar="OUT",
        help="a budget search's directory",
    )
    parser.add_argument(
        "--backtest", type=Path, metavar="FILE", help="the backtest's backtest.json"
    )
    parser.add_argument(
        "--summaries", nargs="+", default=[], metavar="DIR", help="its summaries"
    )
    parser.add_argument("--out", type=Path, required=True, help="the JSON written")
    args = parser.parse_args(argv)
    if bool(args.backtest) != bool(args.summaries):
        raise ValueError("--backtest and --summaries: each needs the other")
    if not args.budget and not args.backtest:
        raise ValueError("no --budget and no --backtest: no point to read")
    points = [p for out in args.budget for p in budget(out.resolve())]
    if args.backtest:
        points += backtest(args.backtest.resolve(), args.summaries)
    held = margins(points, bounds.MARGINS["stability"].value)
    print("\n".join(lines(points, held)))
    text = json.dumps({"points": points, "margins": held}, indent=1)
    args.out.write_text(text + "\n")


if __name__ == "__main__":
    from compass.cost.refusal import refusing

    refusing("python -m compass.tools.advice.margins", main, sys.argv[1:])
