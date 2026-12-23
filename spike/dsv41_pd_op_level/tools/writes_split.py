# SPDX-License-Identifier: MIT
"""writes_split.py RECORD...: each Mooncake P/D record's producer KV writes split, as `rdma_link.py nic` reads
them (`nic_writes`, `in_flight`, writes under STARTUP_S), into the wait from the write request's receipt to its
first RDMA call and the transfer from that call's start to its write-done; binned by the writes beside it on its
decode rank's NIC at its midpoint, both as `nic` counts them (receipt to done) and over the transfers alone
(first call to done). Stdlib only."""

import json
import statistics as st
import sys
from pathlib import Path

STARTUP_S = 1.0
BINS = ((0, 0), (1, 1), (2, 3), (4, 10**9))


def writes(record):
    served, into = [], {}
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
        ranks = into.get(key, set())
        if len(ranks) != 1:
            continue
        rdma, receipt = w["rdma"], w["t_receipt_ns"]
        end = (w.get("t_notify_ns") or [0, rdma[-1][1]])[1]
        first = min(c[0] for c in rdma)
        out.append(
            (
                next(iter(ranks)),
                receipt / 1e9,
                first / 1e9,
                end / 1e9,
                sum(c[2] for c in rdma),
            )
        )
    return out


def beside(ws, start):
    """Writes beside each on its decode rank's NIC at its midpoint, each write from `start` (1: receipt, 2: first
    call) to its done."""
    by = {}
    for i, w in enumerate(ws):
        by.setdefault(w[0], []).append(i)
    out = [0] * len(ws)
    for q in by.values():
        for i in q:
            mid = (ws[i][start] + ws[i][3]) / 2
            out[i] = sum(1 for j in q if j != i and ws[j][start] <= mid <= ws[j][3])
    return out


def ms(xs):
    return f"{st.median(xs) * 1e3:.1f}" if xs else "-"


def main():
    for record in sys.argv[1:]:
        ws = [w for w in writes(record) if 0 < w[3] - w[1] < STARTUP_S]
        if not ws:
            print(f"{record}: no scored write")
            continue
        by_nic, by_xfer = beside(ws, 1), beside(ws, 2)
        n = len(ws)
        print(
            f"{record}: {n} scored writes; beside >= 1 (as nic counts) {sum(b >= 1 for b in by_nic)} "
            f"({sum(b >= 1 for b in by_nic) / n:.0%}), >= 2 {sum(b >= 2 for b in by_nic)} "
            f"({sum(b >= 2 for b in by_nic) / n:.0%}); over transfers alone >= 1 {sum(b >= 1 for b in by_xfer)} "
            f"({sum(b >= 1 for b in by_xfer) / n:.0%}), >= 2 {sum(b >= 2 for b in by_xfer)} "
            f"({sum(b >= 2 for b in by_xfer) / n:.0%})"
        )
        for label, counts in (("as nic counts", by_nic), ("transfers alone", by_xfer)):
            for lo, hi in BINS:
                sel = [w for w, b in zip(ws, counts) if lo <= b <= hi]
                name = f"{lo}+" if hi > 10**6 else f"{lo}" if lo == hi else f"{lo}-{hi}"
                print(
                    f"  {label}, {name} beside: {len(sel)} writes; p50 ms total {ms([w[3] - w[1] for w in sel])}, "
                    f"wait {ms([w[2] - w[1] for w in sel])}, transfer {ms([w[3] - w[2] for w in sel])}; "
                    f"MiB p50 {st.median(w[4] for w in sel) / 2**20 if sel else 0:.1f}"
                )


if __name__ == "__main__":
    main()
