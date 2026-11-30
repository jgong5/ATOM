# SPDX-License-Identifier: MIT
"""The last pipeline stage's wait on its device queue for its KV writes'
gathers, fitted on a record's KV writes (#3720 item 46;
``COMPASS_KV_SERVE_LAST_WAIT``, the link's ``serve_device_wait_last``).

A serving prefill stage's write calls wait `ServeModel.device_wait` of the
device work its host had enqueued by each call's ask (`DeviceQueue`); the link
states one wait for every stage, and compass queued no forward on the last
stage, whose writes therefore waited for nothing. On MiniMax-M3.1's CAL records
the last stage's writes spend the same share of their span between calls as
the head's (0.41-0.51), at the same per-call rate, and the serve model priced
its transfers 0.34-0.81 of the record's. This module replays the link's serve
model on a record's own writes, with compass's own `StageServe` and
`settle_shared` (``COMPASS_KV_SERVE_SHARE_NIC``) on the record's transfer
arrivals and each stage's forwards (launch, then the launch event plus its
device busy), for each candidate wait on the last stage only, and picks the
one with the lowest mean absolute error of the last stage's transfers'
durations (write request receipt to last RDMA end) over segments weighted
alike, with a leave-one-segment-out check. Forwards launching over a second
(a stall) cut the transfers they overlap. Nothing here reads a target record.
"""

from __future__ import annotations

import collections
import dataclasses
import heapq
import json
import math
import statistics
from pathlib import Path

from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe

#: The stage files of a pipelined prefill record, stage 0 first.
STAGE_FILES = ("dp0", "pp1.dp0", "pp2.dp0", "pp3.dp0")
#: The candidate waits, a share of the device backlog.
GRID = (0.0, 0.025, 0.05, 0.1, 0.15)
#: A forward launching longer than this stalls; the transfers it overlaps are cut.
STALL_S = 1.0


@dataclasses.dataclass
class Segment:
    """One record segment's last-stage transfers and that stage's forwards."""

    name: str
    transfers: list  # (arrival, end, bytes) on the stage, sorted by arrival
    forwards: list  # (l0, l1, d0, d1) on the stage, sorted
    keep: list  # indices of `transfers` scored


def read_segment(name: str, steps: str | Path, stage: int, lo: float = -math.inf, hi: float = math.inf) -> Segment:
    """The transfers of `stage` arriving in ``[lo, hi]`` (step clock, seconds)
    and its forwards, from a record's prefill ``steps`` directory."""
    steps = Path(steps)
    fw, stalls = [], []
    for line in open(steps / f"{STAGE_FILES[stage]}.jsonl"):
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
    for line in open(steps / f"{STAGE_FILES[stage]}.tp0.writes.jsonl"):
        w = json.loads(line)
        if not w.get("rdma") or not w.get("success", True):
            continue
        t = by[w["transfer_id"]]
        t[0] = min(t[0], w["t_receipt_ns"] / 1e9)
        t[1] = max(t[1], max(b for a, b, n in w["rdma"]) / 1e9)
        t[2] += sum(n for a, b, n in w["rdma"])
    tr = sorted((a, e, nb) for a, e, nb in by.values() if nb > 0 and lo - 30.0 <= a <= hi + 30.0)
    keep = [i for i, (a, e, nb) in enumerate(tr) if lo <= a <= hi and not any(l0 < e and l1 > a for l0, l1 in stalls)]
    return Segment(name, tr, fw, keep)


def replay(seg: Segment, serve: ServeModel, wait: float, queued: bool = True) -> list:
    """Each transfer's end on the last stage, its calls sharing the stage's
    NIC over the transfers in flight at each ask (`settle_shared`'s rule), each
    call waiting `wait` of the backlog of the stage's forwards when `queued`."""
    serve = dataclasses.replace(serve, device_wait=wait)
    q = DeviceQueue()
    if queued:
        for f in seg.forwards:
            q.add(*f)
    jobs = [StageServe(serve, a, nb) for a, e, nb in seg.transfers]
    arr = [a for a, *_ in seg.transfers]
    heap = [(j.next_ask(), i) for i, j in enumerate(jobs) if j.done is None]
    heapq.heapify(heap)
    active, nxt = set(), 0  # arrived by the ask and not ended before it (asks come in order)
    while heap:
        e, i = heapq.heappop(heap)
        while nxt < len(arr) and arr[nxt] <= e:
            active.add(nxt)
            nxt += 1
        active = {j for j in active if jobs[j].done is None or jobs[j].done > e}
        jobs[i].step(q, 1.0 / max(1, len(active)))
        if jobs[i].done is None:
            heapq.heappush(heap, (jobs[i].next_ask(), i))
    return [j.done for j in jobs]


def mae(seg: Segment, ends: list) -> float:
    """Mean absolute error (s) of the kept transfers' durations."""
    return statistics.mean(abs((ends[i] - seg.transfers[i][0]) - (seg.transfers[i][1] - seg.transfers[i][0])) for i in seg.keep)


def fit(segments: list[Segment], serve: ServeModel, grid=GRID) -> dict:
    """The full-segment pick and a leave-one-segment-out report: per wait, each
    segment's MAE; per held-out segment, the wait picked on the others and its
    MAE beside the unqueued last stage's (compass before the switch); the pass
    rule (#3720 item 46): fold-mean held-out MAE below the unqueued one's and
    lower in at least 3 segments of 5 (in more than half of them)."""
    base = {s.name: mae(s, replay(s, serve, 0.0, queued=False)) for s in segments}
    table = {w: {s.name: mae(s, replay(s, serve, w)) for s in segments} for w in grid}
    loso = {}
    for s in segments:
        others = [o.name for o in segments if o is not s]
        pick = min(grid, key=lambda w: statistics.mean(table[w][o] for o in others))
        loso[s.name] = (pick, table[pick][s.name])
    better = sum(1 for s in segments if loso[s.name][1] < base[s.name])
    fold = statistics.mean(v[1] for v in loso.values())
    full = min(grid, key=lambda w: statistics.mean(table[w].values()))
    return dict(
        wait=full,
        base=base,
        table={str(w): v for w, v in table.items()},
        loso={k: {"pick": p, "mae": m} for k, (p, m) in loso.items()},
        fold_mean=fold,
        base_mean=statistics.mean(base.values()),
        better=better,
        passed=fold < statistics.mean(base.values()) and better > len(segments) / 2,
    )
