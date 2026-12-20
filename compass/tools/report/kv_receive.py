# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each KV receive of a recorded deployment's decode side, from its write-done
to the first forward holding its request, split by stage:
`python -m atom.compass.report.kv_receive OUT`

OUT is a real deployment's directory, its decode instances as `deploy.sh` lays
them out, recorded with the parity record on (`atom.compass.parity.writes`).
Each stamp is its DP rank's worker clock, the latest of its TP workers', as
the engine takes a receive once every worker has reported it. ``completion``
runs from the last write-done to the return of `_complete_recv`; ``report``
from there to the return of the `get_finished` that first reported it;
``admission`` from there to the entry of the first forward holding it;
``total`` from write-done to that entry, the only one a record without
receives files gives. ``colanding`` counts the other write-dones that landed
on its DP rank in the `COLANDING_S` before its own.

OUT/`FILE` gets, under ``instances`` by name and under ``all``, how many
receives were split and the p50, p90 and p99 in ms of each stage, the same
under ``by_colanding`` for each bin of ``colanding`` (0, 1, 2-3, 4-7, ...);
each receive's row under ``receives``; and under ``unsplit`` how many were not
split, by why.
"""

import bisect
import json
import sys
from pathlib import Path

from compass.cost.json_file import read_jsonl
from compass.cost.records import _side
from compass.engines.atom.report.split import STEPS
from compass.tools.validate.curves import percentile

FILE = "kv_receive.json"
STAGES = ("completion", "report", "admission", "total")
COLANDING_S = 0.1


def _latest(lines, field, at=lambda t: t) -> dict:
    """Each request's latest `field` over the `lines` holding it, `at` taking
    a value to its time; None where one of them is None."""
    held = {}
    for line in lines:
        if field in line:
            held.setdefault(line["request_id"], []).append(line[field])
    return {r: None if None in ts else max(map(at, ts)) for r, ts in held.items()}


def _rank(steps: Path, dp: int, unsplit: dict) -> list[dict]:
    """The rows of DP rank `dp`'s receives in `steps`; each one not split is
    counted in `unsplit`, by why."""
    writes, receives = (
        [line for path in sorted(steps.glob(name)) for line in read_jsonl(path)]
        for name in (f"dp{dp}.tp*.writes.jsonl", f"dp{dp}.tp*.receives.jsonl")
    )
    done = _latest(writes, "t_write_done_ns")
    complete = _latest(receives, "t_complete_ns", lambda t: t[-1])
    report = _latest(receives, "t_report_ns")
    failed = {
        line["request_id"]
        for line in writes + receives
        if line.get("success") is False or line.get("failed")
    }
    first = {}
    with open(steps / f"dp{dp}.jsonl", "rb") as lines:
        for line in lines:
            step = json.loads(line)
            for request, *_ in step["batch"]:
                first.setdefault(request, step["t_enter_ns"])
    landed, rows = sorted(done.values()), []
    for request, t in done.items():
        stamps = [t, complete.get(request), report.get(request), first.get(request)]
        why = None
        if request in failed:
            why = "failed"
        elif receives and stamps[2] is None:
            why = "never reported"
        elif stamps[3] is None:
            why = "no forward holds it"
        elif stamps[3] < t:
            why = "a forward held it before its write-done"
        if why:
            unsplit[why] = unsplit.get(why, 0) + 1
            continue
        row = {"dp_rank": dp, "request_id": request, "write_done_ns": t}
        for stage, a, b in zip(STAGES, stamps, stamps[1:]):
            row[stage] = None if a is None or b is None else (b - a) / 1e6
        row["total"] = (stamps[3] - t) / 1e6
        since = bisect.bisect_left(landed, t - COLANDING_S * 1e9)
        row["colanding"] = bisect.bisect_left(landed, t) - since
        rows.append(row)
    return rows


def _summary(rows: list[dict], bins: bool = True) -> dict:
    """How many `rows`, each stage's p50, p90 and p99 over them
    (`percentile`); with `bins`, the same by bin of ``colanding``."""
    out = {"receives": len(rows)}
    for stage in STAGES:
        xs = [row[stage] for row in rows if row[stage] is not None]
        out[stage] = [percentile(xs, p) for p in (50, 90, 99)] if xs else None
    if bins:
        held = {}
        for row in sorted(rows, key=lambda row: row["colanding"]):
            low = 2 ** (row["colanding"].bit_length() - 1)
            label = str(row["colanding"]) if low < 2 else f"{low}-{2 * low - 1}"
            held.setdefault(label, []).append(row)
        out["by_colanding"] = {k: _summary(v, False) for k, v in held.items()}
    return out


def split(run) -> dict:
    """`run`'s receives, split as the module says."""
    instances, rows, unsplit = {}, [], {}
    for path in _side(Path(run), "decode"):
        steps = path / STEPS
        ranks = {int(p.name.split(".")[0][2:]) for p in steps.glob("dp*.writes.jsonl")}
        held = [
            {"instance": path.name} | row
            for dp in sorted(ranks)
            for row in _rank(steps, dp, unsplit)
        ]
        instances[path.name] = _summary(held)
        rows += held
    if not rows:
        raise ValueError(f"{run} holds no decode instance's receive to split")
    return {
        "instances": instances,
        "all": _summary(rows),
        "receives": rows,
        "unsplit": unsplit,
    }


def write(run) -> dict:
    """Write `run`'s split to its `FILE`; that document."""
    out = split(run)
    (Path(run) / FILE).write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m atom.compass.report.kv_receive OUT")
    out = write(sys.argv[1])
    print(json.dumps({k: out[k] for k in ("instances", "all", "unsplit")}, indent=1))
