# SPDX-License-Identifier: MIT
"""check_control.py AAC_OPS.jsonl.gz CRUSOE_POINTS_TAR: whether this cluster's MI355X times match AAC's, on the
control unit (c128_r1_prefill_s0, which AAC measured): for each point both measured (same shape, context and leaf),
this cluster's cold ns over AAC's. Per op kind, holding together the top 95% of AAC's summed cold ns over the
matched points: n and the median ratio. PASS when the overall median and every such kind with 10 or more points
sit within 0.98 to 1.02 (#5384 step 0.4's rule); exit 0 on PASS, 1 on FAIL, 2 when too few points match.
Stdlib only."""

import gzip
import io
import json
import statistics as st
import sys
import tarfile
from collections import defaultdict

LO, HI, SHARE, MIN_N = 0.98, 1.02, 0.95, 10


def points(lines):
    out = {}
    for line in lines:
        r = json.loads(line)
        if "refused" in r or not r.get("cold_ns"):
            continue
        out[r["shape"], str(r["context"]), r["leaf"]] = (r["op"], r["cold_ns"])
    return out


def main(ref, tar_path):
    with gzip.open(ref, "rt") as f:
        aac = points(f)
    with tarfile.open(tar_path) as tar:
        member = tar.extractfile("out/round1/ops.jsonl")
        here = points(io.TextIOWrapper(member))
    ratio, total = defaultdict(list), defaultdict(float)
    for k, (op, ns) in here.items():
        if k in aac:
            ratio[op].append(ns / aac[k][1])
            total[op] += aac[k][1]
    n = sum(map(len, ratio.values()))
    print(f"{len(here)} points here, {len(aac)} at AAC, {n} matched")
    if n < 100:
        print("FAIL: too few matched points to judge")
        return 2
    every = [x for v in ratio.values() for x in v]
    overall = st.median(every)
    ok = LO <= overall <= HI
    print(
        f"overall median ratio {overall:.4f} ({'in' if ok else 'OUT of'} {LO} to {HI})"
    )
    kept, acc, whole = [], 0.0, sum(total.values())
    for op in sorted(total, key=total.get, reverse=True):
        if acc >= SHARE * whole:
            break
        acc += total[op]
        m = st.median(ratio[op])
        judged = len(ratio[op]) >= MIN_N
        bad = judged and not LO <= m <= HI
        ok &= not bad
        kept.append(op)
        print(
            f"  {op}: n {len(ratio[op])}, share {total[op] / whole:.1%}, median {m:.4f}{'  OUT' if bad else ''}"
        )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
