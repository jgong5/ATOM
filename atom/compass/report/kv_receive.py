# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each KV receive of a recorded P/D deployment's decode side, from its
write-done to the first forward holding its request, split by stage:
`python -m atom.compass.report.kv_receive OUT`

OUT is a real deployment's directory, its decode instances laid out as
`deploy.sh` lays them out, recorded with the parity record on. Each decode DP
rank's workers stamp its receives (`atom.compass.parity.writes`) on the clock
its step record runs on. A receive is read at four stamps, each the latest of
its rank's TP workers', since the engine takes a receive only once every
worker has reported it:

- write-done, when its last producer rank's write-done arrived;
- ``completion``, from there to the return of the `_complete_recv` call that
  published it;
- ``report``, from there to the return of the `get_finished` call that first
  handed it to the engine;
- ``admission``, from there to the entry of the first forward holding its
  request.

``total`` runs from write-done to that entry. A record whose workers wrote no
receives files gives ``total`` alone. Each receive also counts ``colanding``,
the other write-dones that landed on its DP rank in the `COLANDING_S` before
its own, and ``forwards_passed``, the forwards its rank entered after its
report, or without one its write-done, before the one holding it.

The split goes to OUT/`FILE`, one JSON document: under ``instances``, by
instance name, and under ``all``, how many receives were split and the p50,
p90 and p99 of each stage in ms and of ``forwards_passed``, and under
``by_colanding`` the same for the receives of each bin of ``colanding``: 0, 1,
2-3, 4-7 and on; ``receives``, each one's row; and ``unsplit``, how many
receives were not split, by why.
"""

import bisect
import json
import sys
from pathlib import Path

from atom.compass.backends.json_file import read_jsonl
from atom.compass.report.split import STEPS, _side

FILE = "kv_receive.json"
STAGES = ("completion", "report", "admission", "total")
COLANDING_S = 0.1
QUANTILES = (0.5, 0.9, 0.99)


def _latest(lines, field, at=lambda t: t) -> dict:
    """Each request's latest `field` over the `lines` holding it, `at` taking
    a value to its time; None where any of them is None."""
    latest = {}
    for line in lines:
        if field not in line:
            continue
        request, t = line["request_id"], line[field]
        t = None if t is None else at(t)
        if request not in latest:
            latest[request] = t
        elif t is None or latest[request] is None:
            latest[request] = None
        else:
            latest[request] = max(t, latest[request])
    return latest


def _forwards(path: Path) -> tuple[list, dict]:
    """The entry of each forward in the step record at `path`, in order, and
    of the first holding each request."""
    enters, first = [], {}
    with open(path, "rb") as lines:
        for line in lines:
            step = json.loads(line)
            enters.append(step["t_enter_ns"])
            for request, *_ in step["batch"]:
                first.setdefault(request, step["t_enter_ns"])
    return enters, first


def _rank(steps: Path, dp: int, unsplit: dict) -> list[dict]:
    """The rows of DP rank `dp`'s receives in `steps`, counting each receive
    not split in `unsplit`, by why."""
    writes, receives = (
        [line for path in sorted(steps.glob(name)) for line in read_jsonl(path)]
        for name in (f"dp{dp}.tp*.writes.jsonl", f"dp{dp}.tp*.receives.jsonl")
    )
    failed = {
        line["request_id"]
        for line in writes + receives
        if line.get("success") is False or line.get("failed")
    }
    done = _latest(writes, "t_write_done_ns")
    complete = _latest(receives, "t_complete_ns", lambda t: t[-1])
    report = _latest(receives, "t_report_ns")
    if not (steps / f"dp{dp}.jsonl").exists():
        raise ValueError(f"{steps} holds no step record of DP rank {dp}")
    enters, first = _forwards(steps / f"dp{dp}.jsonl")
    landed = sorted(done.values())
    rows = []
    for request, t in done.items():
        why = None
        if request in failed:
            why = "failed"
        elif receives and report.get(request) is None:
            why = "never reported"
        elif request not in first:
            why = "no forward holds it"
        elif first[request] < t:
            why = "a forward held it before its write-done"
        if why:
            unsplit[why] = unsplit.get(why, 0) + 1
            continue
        stamps = [t, complete.get(request), report.get(request), first[request]]
        row = {"dp_rank": dp, "request_id": request, "write_done_ns": t}
        for stage, a, b in zip(STAGES, stamps, stamps[1:]):
            row[stage] = None if a is None or b is None else (b - a) / 1e6
        row["total"] = (first[request] - t) / 1e6
        since = t - COLANDING_S * 1e9
        row["colanding"] = bisect.bisect_left(landed, t) - bisect.bisect_left(
            landed, since
        )
        start = stamps[2] if receives else t
        row["forwards_passed"] = bisect.bisect_left(
            enters, first[request]
        ) - bisect.bisect_right(enters, start)
        rows.append(row)
    return rows


def _summary(rows: list[dict], by_colanding: bool = True) -> dict:
    """How many `rows`, and the `QUANTILES` of each stage and of
    `forwards_passed` over them, nearest rank; with `by_colanding`, the same by
    its bin."""
    out = {"receives": len(rows)}
    for key in (*STAGES, "forwards_passed"):
        xs = sorted(row[key] for row in rows if row[key] is not None)
        n = len(xs)
        out[key] = [xs[min(n - 1, int(q * n))] for q in QUANTILES] if xs else None
    if by_colanding:
        bins = {}
        for row in sorted(rows, key=lambda row: row["colanding"]):
            n = row["colanding"]
            low = 2 ** (n.bit_length() - 1)
            label = str(n) if n < 2 else f"{low}-{2 * low - 1}"
            bins.setdefault(label, []).append(row)
        out["by_colanding"] = {k: _summary(v, False) for k, v in bins.items()}
    return out


def split(run) -> dict:
    """`run`'s receives, split as the module says."""
    run, instances, rows, unsplit = Path(run), {}, [], {}
    decodes = _side(run, "decode")
    if not decodes:
        raise ValueError(f"{run} holds no decode instance")
    for path in decodes:
        steps = path / STEPS
        ranks = {int(p.name.split(".")[0][2:]) for p in steps.glob("dp*.writes.jsonl")}
        if not ranks:
            raise ValueError(f"{steps} holds no writes file")
        held = [
            {"instance": path.name} | row
            for dp in sorted(ranks)
            for row in _rank(steps, dp, unsplit)
        ]
        instances[path.name] = _summary(held)
        rows += held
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
