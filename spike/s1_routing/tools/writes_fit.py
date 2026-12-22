#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The KV link a real P/D record's Mooncake writes attained, as a network file.

    writes_fit.py RECORD [--out NETWORK.json] [--name NAME]

RECORD is a deploy.sh record directory (or one instance's): every producer rank's
``steps/*.writes.jsonl`` under it (atom/compass/parity/writes.py). A write is one
line: its ``rdma`` calls ``[start, end, bytes]``, its bytes their sum, its time
from its first call's start to its last call's end, its NIC ``hca``. Monotonic
clocks are system-wide, so writes of different ranks on one node compare.

Printed: writes per NIC; each write's concurrency, the writes in flight on its
own NIC at its midpoint, and the per-write rate at each; the fit
``latency + bytes / bandwidth`` (relative least squares, as rdma_link.py's
`link`) over the writes no other write overlapped on their NIC (solo), per NIC
and over all. With --out, a network file whose values are the solo fit over
all NICs, the rate the ports negotiated (sysfs) and the derate the fit's
bandwidth is of it, its record the sha256 over the writes files read.
The consumer's NIC is not in a producer's line, so a write two P ranks sent into
one D NIC at once counts as solo here.
"""

import argparse
import hashlib
import json
import statistics
from datetime import date
from pathlib import Path


def fit(rows):
    """(latency s, bandwidth B/s) of t = latency + n / bandwidth over (n, t)."""
    a, b = [1 / t for _, t in rows], [n / t for n, t in rows]
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    saa, sab, sbb, sa, sb = dot(a, a), dot(a, b), dot(b, b), sum(a), sum(b)
    det = saa * sbb - sab * sab
    return (sa * sbb - sb * sab) / det, det / (saa * sb - sab * sa)


def q(xs):
    if len(xs) < 2:
        return xs * 3 if xs else [float("nan")] * 3
    d = statistics.quantiles(xs, n=10, method="inclusive")
    return [statistics.median(xs), d[0], d[-1]]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("record")
    p.add_argument("--out")
    p.add_argument("--name", default="g08-cross-rail-record")
    a = p.parse_args()
    files = sorted(Path(a.record).rglob("*.writes.jsonl"))
    digest, writes = hashlib.sha256(), []
    for f in files:
        data = f.read_bytes()
        digest.update(data)
        for line in data.decode().splitlines():
            w = json.loads(line)
            calls = w.get("rdma") or []
            if not calls or w.get("hca") is None:
                continue
            s, e, n = (
                min(c[0] for c in calls),
                max(c[1] for c in calls),
                sum(c[2] for c in calls),
            )
            if e > s and n > 0:
                writes.append({"file": f.name, "hca": w["hca"], "s": s, "e": e, "n": n})
    if not writes:
        raise SystemExit(
            f"no producer writes under {a.record} ({len(files)} writes files)"
        )
    by_hca = {}
    for w in writes:
        by_hca.setdefault(w["hca"], []).append(w)
    for ws in by_hca.values():
        ws.sort(key=lambda w: w["s"])
        for w in ws:
            mid = (w["s"] + w["e"]) / 2
            w["k"] = sum(1 for o in ws if o["s"] <= mid < o["e"])
            w["solo"] = not any(
                o is not w and o["s"] < w["e"] and w["s"] < o["e"] for o in ws
            )
    print(f"{len(writes)} writes from {len(files)} files, sha256:{digest.hexdigest()}")
    for h, ws in sorted(by_hca.items()):
        sizes = q([w["n"] / 2**20 for w in ws])
        print(
            f"  {h}: {len(ws)} writes, MiB p50/p10/p90 {sizes[0]:.1f}/{sizes[1]:.1f}/{sizes[2]:.1f}, files {sorted({w['file'] for w in ws})}"
        )
    print(
        "in flight on the write's NIC at its midpoint: writes, rate GB/s p50 (p10..p90)"
    )
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 1 << 30)):
        ws = [w for w in writes if lo <= w["k"] <= hi]
        if ws:
            r = q([w["n"] / (w["e"] - w["s"]) for w in ws])
            tag = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 1 << 30 else f"{lo}+")
            print(f"  {tag:>4}: {len(ws):6d}  {r[0]:.2f} ({r[1]:.2f}..{r[2]:.2f})")
    rows = lambda ws: [(w["n"], (w["e"] - w["s"]) / 1e9) for w in ws]
    solo = [w for w in writes if w["solo"]]
    for h, ws in sorted(by_hca.items()):
        s = [w for w in ws if w["solo"]]
        if len(s) >= 3:
            lat, bw = fit(rows(s))
            print(
                f"  solo fit {h}: {len(s)} writes, latency {lat * 1e3:.3f} ms, bandwidth {bw / 1e9:.2f} GB/s"
            )
    if len(solo) < 3:
        raise SystemExit("fewer than 3 solo writes: no fit")
    lat, bw = fit(rows(solo))
    per_nic = [
        fit(rows([w for w in ws if w["solo"]]))
        for ws in by_hca.values()
        if sum(w["solo"] for w in ws) >= 3
    ]
    print(
        f"solo fit, all NICs: {len(solo)} writes, latency {lat * 1e3:.3f} ms, bandwidth {bw / 1e9:.2f} GB/s"
    )
    if not a.out:
        return
    rates = [
        float(Path(f"/sys/class/infiniband/{h}/ports/1/rate").read_text().split()[0])
        * 1e9
        / 8
        for h in by_hca
    ]
    port = max(rates)
    band = lambda xs: (
        {"p10": min(xs), "p90": max(xs)}
        if len(xs) > 1
        else {"p10": xs[0], "p90": xs[0]}
    )
    origin = {"origin": "probed", "record": f"sha256:{digest.hexdigest()}"}
    doc = {
        "schema_version": 1,
        "name": a.name,
        "provenance": {
            "authored_by": "compass agent for perzhang (cell B, #3720), b_g08/writes_fit.py",
            "date": date.today().isoformat(),
            "origin": "probed",
            "origins": {
                "interconnect.inter_node.link_bandwidth_bytes_per_s": origin
                | band([port]),
                "interconnect.inter_node.link_latency_s": origin
                | band(
                    [
                        min(lat, *(x[0] for x in per_nic)),
                        max(lat, *(x[0] for x in per_nic)),
                    ]
                ),
                "interconnect.inter_node.derate": origin
                | band(
                    [
                        min(bw, *(x[1] for x in per_nic)) / port,
                        max(bw, *(x[1] for x in per_nic)) / port,
                    ]
                ),
            },
            "notes": (
                f"The KV writes of the real record {Path(a.record).resolve()}: {len(writes)} Mooncake writes, "
                f"{len(solo)} with no other write in flight on their NIC; latency + bytes / bandwidth fitted on "
                f"relative error over those (writes_fit.py), the band over the NICs' own fits; the rate is the "
                f"ports' negotiated rate (sysfs). A write's time runs from its first _rdma_write call's start to "
                f"its last call's end. The consumer NIC is not recorded, so a fan-in into one D NIC counts as solo."
            ),
        },
        "interconnect": {
            "inter_node": {
                "link_bandwidth_bytes_per_s": port,
                "link_latency_s": lat,
                "derate": bw / port,
            }
        },
    }
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
