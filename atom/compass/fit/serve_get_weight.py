# SPDX-License-Identifier: MIT
"""A Store get's weight on its stage's NIC for the P->D calls, fitted on a
record's KV writes and Store loads (#3720 item 46; ``COMPASS_KV_SERVE_STORE_GETS``,
the link's ``serve_get_weight``).

On MiniMax-M3.1's CAL records a P->D call moves 25-50 % slower with one or more
of its rank's Store gets in flight on the same NIC, at equal P->D load (the
mirror of item 50's term on the get). Under ``COMPASS_KV_SERVE_SHARE_NIC`` a
call's bytes move at the call rate over the transfers in flight at its ask;
this term adds ``w`` a get of the rank in service then. The module replays the
link's serve model with compass's own `StageServe` / `settle_shared` (its
``extra``) on each record's transfer arrivals and stages' forwards, every
stage (the last one at the link's ``serve_device_wait_last`` when given), for
each candidate weight, with each load window's get from the record, and picks
the weight with the lowest mean absolute error of the transfers' durations
(write request receipt to last RDMA end) over segments weighted alike, with a
leave-one-segment-out check. Nothing here reads a target record.

Gets: a record with ``SAVE_STAMPS`` load intervals and ``[OFFLOAD-LOAD-PROF]``
lines (``get_ms``) gives each load's get as ``[start, start + get_ms]``; one
without, a replay file of rows ``{rank, start, end, get_ms, chunks}`` (item 22's
``cal2_lp.jsonl``).
"""

from __future__ import annotations

import collections
import dataclasses
import heapq
import json
import math
import os
import re
import statistics
from pathlib import Path

from atom.compass.fit.serve_last_wait import STAGE_FILES, STALL_S
from atom.compass.kv.transfer import DeviceQueue, NicGets, ServeModel, StageServe, settle_shared

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
_KV = re.compile(r"(\w+)=(\S+)")
_PROF = re.compile(r"\[OFFLOAD-LOAD-PROF\] rank=(\d+) (.*)$")


def stamped_gets(steps: str | Path, log: str | Path) -> dict:
    """Each rank's gets ``(start, end)`` from the record's SAVE_STAMPS loads,
    in end order matched by request to its ``[OFFLOAD-LOAD-PROF]`` lines."""
    steps = Path(steps)
    d = steps / "save_stamps"
    pids = sorted(int(f.split(".")[0]) for f in os.listdir(d) if f.endswith(".jsonl"))
    prof = collections.defaultdict(lambda: collections.defaultdict(collections.deque))
    for line in open(log, errors="replace"):
        m = _PROF.search(line)
        if m:
            kv = dict(_KV.findall(m[2]))
            prof[int(m[1])][kv.get("req")].append(kv)
    out = {}
    for k, pid in enumerate(pids):
        loads = [x for x in map(json.loads, open(d / f"{pid}.jsonl")) if x["kind"] == "load"]
        gets = []
        for x in sorted(loads, key=lambda x: x["t_end_ns"]):
            q = prof[k][str(x["req"])]
            p = q.popleft() if q else None
            if p is None or int(p.get("chunks", 0)) == 0 or p.get("status") != "ok":
                continue
            a = x["t_start_ns"] / 1e9
            gets.append((a, a + float(p["get_ms"]) / 1e3))
        out[k] = sorted(gets)
    return out


def replayed_gets(path: str | Path) -> dict:
    """Each rank's gets from a replay file's rows ``{rank, start, get_ms}``."""
    out = collections.defaultdict(list)
    for line in open(path):
        x = json.loads(line)
        if None in (x.get("rank"), x.get("start"), x.get("get_ms")) or not x.get("chunks"):
            continue
        out[int(x["rank"])].append((x["start"], x["start"] + float(x["get_ms"]) / 1e3))
    return {k: sorted(v) for k, v in out.items()}


@dataclasses.dataclass
class Stage:
    k: int
    transfers: list  # (arrival, end, bytes)
    forwards: list
    keep: list
    gets: list


def read_stages(steps: str | Path, gets: dict, lo: float = -math.inf, hi: float = math.inf) -> list[Stage]:
    steps = Path(steps)
    out = []
    for k, name in enumerate(STAGE_FILES):
        fw, stalls = [], []
        for line in open(steps / f"{name}.jsonl"):
            d = json.loads(line)
            if d.get("is_dummy_run") or not d.get("t_launch_ns") or d["t_launch_ns"][0] is None:
                continue
            l0, l1 = d["t_launch_ns"][0] / 1e9, d["t_launch_ns"][1] / 1e9
            d0 = (d.get("t_launch_event_ns") or d["t_launch_ns"][0]) / 1e9
            fw.append((l0, l1, d0, d0 + (d.get("d_busy_ns") or 0) / 1e9))
            if l1 - l0 > STALL_S:
                stalls.append((l0, l1))
        fw.sort()
        by = collections.defaultdict(lambda: [math.inf, 0.0, 0])
        for line in open(steps / f"{name}.tp0.writes.jsonl"):
            w = json.loads(line)
            if not w.get("rdma") or not w.get("success", True):
                continue
            t = by[w["transfer_id"]]
            t[0] = min(t[0], w["t_receipt_ns"] / 1e9)
            t[1] = max(t[1], max(b for a, b, n in w["rdma"]) / 1e9)
            t[2] += sum(n for a, b, n in w["rdma"])
        tr = sorted((a, e, nb) for a, e, nb in by.values() if nb > 0 and lo - 30.0 <= a <= hi + 30.0)
        keep = [i for i, (a, e, nb) in enumerate(tr) if lo <= a <= hi and not any(l0 < e and l1 > a for l0, l1 in stalls)]
        out.append(Stage(k, tr, fw, keep, gets.get(k, [])))
    return out


def replay(st: Stage, serve: ServeModel, w: float, last_wait: float | None) -> list:
    """Each transfer's end on the stage under `settle_shared` with ``extra`` =
    `w` x the stage rank's gets in service (the last stage queued at
    `last_wait` when given, unqueued otherwise, as compass prices it)."""
    last = st.k == len(STAGE_FILES) - 1
    if last and last_wait is not None:
        serve = dataclasses.replace(serve, device_wait=last_wait)
    q = DeviceQueue()
    if not last or last_wait is not None:
        for f in st.forwards:
            q.add(*f)
    gets = NicGets()
    for s, e in st.gets:
        gets.add(s, e)
    extra = (lambda e: w * gets.in_service(e)) if w else None
    jobs = [StageServe(serve, a, nb) for a, e, nb in st.transfers]
    # settle_shared over growing prefixes, each job taken at its arrival as a
    # serving stage takes it; decided to the end at once.
    live, ended = [], []
    for j in jobs:
        settle_shared(live, j.a, q, ended, extra)
        keep = []
        for x in live:
            if x.done is not None:
                ended.append(x.done)
            else:
                keep.append(x)
        live = keep + [j]
    settle_shared(live, math.inf, q, ended, extra)
    return [j.done for j in jobs]


def mae(st: Stage, ends: list) -> float:
    return statistics.mean(abs(ends[i] - st.transfers[i][1]) for i in st.keep)


def fit(segments: dict, serve: ServeModel, last_wait: float | None, grid=GRID) -> dict:
    """`segments`: name -> [Stage]. Segment MAE = mean over its stages' kept
    transfers; LOSO and the pass rule as `serve_last_wait.fit` (baseline w = 0)."""
    def seg_mae(stages, w):
        errs = []
        for st in stages:
            ends = replay(st, serve, w, last_wait)
            errs += [abs(ends[i] - st.transfers[i][1]) for i in st.keep]
        return statistics.mean(errs)

    table = {w: {n: seg_mae(s, w) for n, s in segments.items()} for w in grid}
    base = table[grid[0]] if grid[0] == 0.0 else {n: seg_mae(s, 0.0) for n, s in segments.items()}
    loso = {}
    for n in segments:
        others = [o for o in segments if o != n]
        pick = min(grid, key=lambda w: statistics.mean(table[w][o] for o in others))
        loso[n] = (pick, table[pick][n])
    better = sum(1 for n in segments if loso[n][1] < base[n])
    fold = statistics.mean(v[1] for v in loso.values())
    full = min(grid, key=lambda w: statistics.mean(table[w].values()))
    return dict(
        weight=full,
        base=base,
        table={str(w): v for w, v in table.items()},
        loso={k: {"pick": p, "mae": m} for k, (p, m) in loso.items()},
        fold_mean=fold,
        base_mean=statistics.mean(base.values()),
        better=better,
        passed=fold < statistics.mean(base.values()) and better > len(segments) / 2,
    )
