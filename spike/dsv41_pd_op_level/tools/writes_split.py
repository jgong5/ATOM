# SPDX-License-Identifier: MIT
"""writes_split.py RECORD...: each Mooncake P/D record's producer KV writes, as `rdma_link.py nic` reads them
(`nic_writes`, `in_flight`, writes under STARTUP_S, receipt to write-done), split by the write line's own stamps
(`compass/engines/atom/parity/writes.py`) into: queue, the write request's receipt to a send worker's start on it
(`t_serve_ns`); KV wait, the worker's waits for its chunks' KV (`chunks`: wait_chunk's enter to return); and the
rest, its RDMA calls and notify. The queue is split at the exit of the producer step that names the request
done (its prefill's last chunk, `named` in its rank's steps): before it, the KV was not computed yet; after it, the
write waited for a send worker. Binned by the writes beside it on its decode rank's NIC at its midpoint, as `nic`
counts them; and per producer rank, the writes queued at once. Stdlib only."""

import json
import statistics as st
import sys
from pathlib import Path

STARTUP_S = 1.0
BINS = ((0, 0), (1, 1), (2, 3), (4, 10**9))


def named_done(steps):
    """{request id: exit s of the step naming it done} of one producer rank's step lines."""
    done = {}
    if steps.is_file():
        with open(steps) as f:
            for line in f:
                if '"named": [[' not in line:
                    continue
                s = json.loads(line)
                for nm in s.get("named") or ():
                    done.setdefault(nm[0], s["t_exit_ns"] / 1e9)
    return done


def writes(record):
    """(producer rank, decode rank, receipt, serve start, KV wait, done, prefill done) in s, of each joined producer
    write; prefill done None where its rank's steps name none."""
    served, into, named = [], {}, {}
    for path in sorted(Path(record).rglob("*.writes.jsonl")):
        rank = path.relative_to(record).as_posix().removesuffix(".writes.jsonl")
        for line in path.read_text().splitlines():
            w = json.loads(line)
            key = (w.get("request_id"), w.get("write_nonce"))
            if "t_write_done_ns" in w:
                into.setdefault(key, set()).add(rank)
            elif (
                w.get("rdma")
                and w.get("t_receipt_ns") is not None
                and w.get("success", True)
            ):
                served.append((rank, key, w))
    out = []
    for rank, key, w in served:
        if rank not in named:  # prefill/steps/dp<r>.tp0 -> prefill/steps/dp<r>.jsonl
            named[rank] = named_done(Path(record) / (rank.rsplit(".", 1)[0] + ".jsonl"))
        ranks = into.get(key, set())
        if len(ranks) != 1:
            continue
        rdma, receipt = w["rdma"], w["t_receipt_ns"]
        end = (w.get("t_notify_ns") or [0, rdma[-1][1]])[1]
        serve = (w.get("t_serve_ns") or [receipt])[0]
        kv = sum(c[1] - c[0] for c in w.get("chunks") or ())
        out.append(
            (
                rank,
                next(iter(ranks)),
                receipt / 1e9,
                serve / 1e9,
                kv / 1e9,
                end / 1e9,
                named[rank].get(w.get("request_id")),
            )
        )
    return out


def beside(ws):
    """Writes beside each on its decode rank's NIC at its midpoint, each from receipt to done (`in_flight`)."""
    by = {}
    for i, w in enumerate(ws):
        by.setdefault(w[1], []).append(i)
    out = [0] * len(ws)
    for q in by.values():
        for i in q:
            mid = (ws[i][2] + ws[i][5]) / 2
            out[i] = sum(1 for j in q if j != i and ws[j][2] <= mid <= ws[j][5])
    return out


def ms(xs):
    return f"{st.median(xs) * 1e3:.1f}" if xs else "-"


def main():
    for record in sys.argv[1:]:
        ws = [w for w in writes(record) if 0 < w[5] - w[2] < STARTUP_S]
        if not ws:
            print(f"{record}: no scored write")
            continue
        n, b = len(ws), beside(ws)
        print(
            f"{record}: {n} scored writes, {len({w[0] for w in ws})} producer ranks; beside >= 1 "
            f"{sum(x >= 1 for x in b)} ({sum(x >= 1 for x in b) / n:.0%}), >= 2 {sum(x >= 2 for x in b)} "
            f"({sum(x >= 2 for x in b) / n:.0%}); {sum(w[6] is not None for w in ws)} joined to their prefill's "
            "done; p50 ms of total / queue / KV wait / rest, and the queue before / after the prefill's done"
        )
        for lo, hi in BINS:
            sel = [w for w, x in zip(ws, b) if lo <= x <= hi]
            name = f"{lo}+" if hi > 10**6 else f"{lo}" if lo == hi else f"{lo}-{hi}"
            print(
                f"  {name} beside: {len(sel)} writes; {ms([w[5] - w[2] for w in sel])} / "
                f"{ms([w[3] - w[2] for w in sel])} / {ms([w[4] for w in sel])} / "
                f"{ms([w[5] - w[3] - w[4] for w in sel])}; queue share of the total "
                f"{sum(w[3] - w[2] for w in sel) / max(1e-12, sum(w[5] - w[2] for w in sel)):.0%}; queue "
                f"{ms([max(0, min(w[3], w[6]) - w[2]) for w in sel if w[6] is not None])} before / "
                f"{ms([max(0, w[3] - max(w[2], w[6])) for w in sel if w[6] is not None])} after"
            )


if __name__ == "__main__":
    main()
