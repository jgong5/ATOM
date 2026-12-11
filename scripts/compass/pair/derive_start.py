# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""derive_start.py: a side pair's start inputs, derived from its real 1P1D records. Standard library only; it reads
the records and writes OUT alone, one gzipped JSON document.

  derive_start.py aps POINT OUT.json.gz
      The aiperf start export: one row per request of the point's aiperf export (artifacts/profile_export.jsonl, or
      .jsonl.gz), warm-up and profiling: phase, conversation, turn, credit issued and request start (ns), worker,
      bytes sent, input tokens, HTTP sending and connecting (ms), connection reused, TTFT (ms), cancelled, agent
      depth, correlation id. `point` holds POINT as given.
  derive_start.py conv CACHE_DIR OUT.json.gz
      The conversation sizes of an aiperf dataset cache entry (manifest.json, index.dat): each conversation's turns
      and its serialized size, what a worker decodes on a session-cache miss. `cache` holds CACHE_DIR as given.
      `aps_fit.py` reads it beside the export of the point that ran on that dataset.
  derive_start.py wakes RECORD [RECORD...] --out OUT.json.gz
      The wakes `pwfit.py` reads: every request a record's prefill instance received, RECORD a record dir holding
      real/prefill and its point dirs. Its handoff stamps (steps/dp<r>.handoff.jsonl: line k of rank r is the k-th
      route to r), prompt tokens, the point whose client sends span it, the prefill group's state at receipt
      (sleeping: no step running on any rank and none exited in the SLEEP_MS before), its rank's first step entered
      after receipt (admit: it holds the request; gdummy: every rank a dummy; pdummy: its rank a dummy beside a
      peer's rows; busy: its rank runs other rows), the step that first holds it and that first chunk's class:
      whole, trunc (cut at the last chunk grid line below what is left, the cost-balance cut) or chunk.
"""

import argparse
import bisect
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from derive_common import jl, metric, profiling

SLEEP_MS = 20.0
# a point's receipts: from its first client send less LEAD to its last plus TAIL
LEAD_NS, TAIL_NS = 5 * 10**9, 30 * 10**9
# the floor atom/model_engine/dynamic_chunking.py::chunk_alignment puts under the KV block size
MIN_CHUNK_ALIGNMENT = 64
RANK = re.compile(r"dp(\d+)\.jsonl")


def dump(out, obj):
    with gzip.open(out, "wt") as f:
        json.dump(obj, f)


def aps(point: Path, out):
    art = point / "artifacts"
    export = art / "profile_export.jsonl"
    if not export.exists():
        export = art / "profile_export.jsonl.gz"
    rows = []
    for d in jl(export):
        m = d["metadata"]
        rows.append(
            {
                "ph": m.get("benchmark_phase"),
                "conv": m.get("conversation_id"),
                "turn": m.get("turn_index"),
                "c": m.get("credit_issued_ns"),
                "s": m.get("request_start_ns"),
                "w": m.get("worker_id"),
                "kb": metric(d, "http_req_data_sent"),
                "isl": metric(d, "input_sequence_length"),
                "snd": metric(d, "http_req_sending"),
                "con": metric(d, "http_req_connecting"),
                "reuse": metric(d, "http_req_connection_reused"),
                "ttft": metric(d, "time_to_first_token"),
                "canc": m.get("was_cancelled"),
                "depth": m.get("agent_depth"),
                "corr": m.get("x_correlation_id"),
            }
        )
    dump(out, {"point": str(point), "n": len(rows), "rows": rows})
    no_bytes, no_credit = (sum(r[k] is None for r in rows) for k in ("kb", "c"))
    print(
        f"{point} {len(rows)} rows; {no_bytes} without bytes; {no_credit} without credit"
    )


def conv(cache: Path, out):
    meta = json.loads(
        json.loads((cache / "manifest.json").read_text())["dataset_metadata_json"]
    )
    offsets = json.loads((cache / "index.dat").read_text()).get("offsets") or {}
    sizes = {
        c["conversation_id"]: [
            len(c["turns"]),
            (offsets.get(c["conversation_id"]) or {}).get("size"),
        ]
        for c in meta["conversations"]
    }
    dump(out, {"cache": str(cache), "n": len(sizes), "conv": sizes})
    no_size = sum(v[1] is None for v in sizes.values())
    print(f"{cache} {len(sizes)} conversations; {no_size} without size")


def point_windows(record: Path):
    """(first send - LEAD, last send + TAIL, point name) of each point dir holding a client export, in time order."""
    wins = []
    for pt in sorted(record.iterdir()):
        raw = pt / "artifacts" / "profile_export_raw.jsonl"
        if raw.exists() or raw.with_name(raw.name + ".gz").exists():
            sends = [r["send_ns"] for r in profiling(pt).values()]
            if sends:
                wins.append((min(sends) - LEAD_NS, max(sends) + TAIL_NS, pt.name))
    return sorted(wins)


def record_wakes(record: Path):
    side = record / "real" / "prefill"
    st = side / "steps"
    if not st.is_dir():
        raise SystemExit(
            f"refused: {record} holds no real/prefill/steps, a 1P1D record's prefill side"
        )
    grid = max(
        json.loads((side / "run.json").read_text())["engine"]["kv_cache_block_size"],
        MIN_CHUNK_ALIGNMENT,
    )
    ranks = sorted(int(m[1]) for p in st.iterdir() if (m := RANK.fullmatch(p.name)))
    wins = point_windows(record)
    hand = {
        r: [d for d in jl(st / f"dp{r}.handoff.jsonl") if "t_recv_ns" in d]
        for r in ranks
    }
    received, count = {}, defaultdict(int)
    for i, route in enumerate(jl(st / "routes.jsonl")):
        r = route["rank"][0] if isinstance(route["rank"], list) else route["rank"]
        k = count[r]
        count[r] += 1
        if k < len(hand[r]):
            received[i] = (r, hand[r][k])
    steps, first = {}, {}
    for r in ranks:
        held = []
        with open(st / f"dp{r}.jsonl") as f:
            for line in f:
                # a step line without stamps is not a step that ran; skip it unparsed
                if '"t_enter_ns"' not in line:
                    continue
                s = json.loads(line)
                batch = s.get("batch") or []
                held.append(
                    (
                        s["t_enter_ns"],
                        s["t_exit_ns"],
                        s["step"],
                        bool(s.get("is_dummy_run")),
                        [b[0] for b in batch],
                    )
                )
                for b in batch:
                    first.setdefault(b[0], (s["step"], s["t_enter_ns"], b[1], b[2]))
        steps[r] = sorted(held)
    entries = {r: [s[0] for s in steps[r]] for r in ranks}
    exits = sorted(s[1] for r in ranks for s in steps[r])
    by_step = {(r, s[2]): s for r in ranks for s in steps[r]}
    rows = []
    for i, (r, h) in received.items():
        t = h["t_recv_ns"]
        running = False
        for q in ranks:
            k = bisect.bisect_right(entries[q], t) - 1
            running |= k >= 0 and steps[q][k][1] > t
        k = bisect.bisect_right(exits, t) - 1
        idle_ms = (t - exits[k]) / 1e6 if k >= 0 else None
        sleeping = not running and (idle_ms is None or idle_ms > SLEEP_MS)
        k = bisect.bisect_right(entries[r], t)
        nxt = steps[r][k] if k < len(steps[r]) else None
        kind = None
        if nxt:
            peers = [by_step.get((q, nxt[2])) for q in ranks if q != r]
            if i in nxt[4]:
                kind = "admit"
            elif nxt[3] and all(p is None or p[3] for p in peers):
                kind = "gdummy"
            else:
                kind = "pdummy" if nxt[3] else "busy"
        row = {
            "run": record.name,
            "point": next((name for lo, hi, name in wins if lo <= t <= hi), None),
            "seq": i,
            "rank": r,
            "prompt": h.get("prompt_tokens"),
            "recv": t,
            "in_put": h.get("t_in_put_ns"),
            "in_get": h.get("t_in_get_ns"),
            "pull": h.get("t_pull_ns"),
            "sleeping": sleeping,
            "running": running,
            "idle_ms": idle_ms,
            "first_kind": kind,
            "first_entry": nxt[0] if nxt else None,
            "first_step": nxt[2] if nxt else None,
        }
        if i in first:
            step, entry, q, ctx = first[i]
            start = ctx - q
            remaining = (h.get("prompt_tokens") or ctx) - start
            cut = (remaining - 1) // grid * grid
            cls = "whole" if q >= remaining else "trunc" if q == cut else "chunk"
            row.update(
                admit_step=step,
                admit_entry=entry,
                q=q,
                start=start,
                remaining=remaining,
                cls=cls,
            )
        rows.append(row)
    return rows


def wakes(records, out):
    rows = [row for record in records for row in record_wakes(record)]
    dump(out, rows)
    print("rows", len(rows), "sleeping", sum(r["sleeping"] for r in rows))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("aps")
    p.add_argument("point", type=Path)
    p.add_argument("out")
    p = sub.add_parser("conv")
    p.add_argument("cache", type=Path)
    p.add_argument("out")
    p = sub.add_parser("wakes")
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "aps":
        aps(a.point, a.out)
    elif a.what == "conv":
        conv(a.cache, a.out)
    else:
        wakes(a.records, a.out)


if __name__ == "__main__":
    main()
