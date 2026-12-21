# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#!/usr/bin/env python3
# cmptol5153.py RUN_A/sim RUN_B/sim: where two runs are not byte-identical, how far apart: per client record the largest
# |start| / |end| difference (ns) and metric differences (relative); steps line by line (ids masked); metrics files
# line by line, the same series in the same order, numbers compared with a relative tolerance.
import gzip, json, os, re, sys, collections, glob
A, B = sys.argv[1], sys.argv[2]
def client(d):
    out, seen = {}, collections.Counter()
    for l in open(os.path.join(d, "artifacts/profile_export.jsonl")):
        r = json.loads(l); m = r["metadata"]
        k0 = (m.get("conversation_id"), m.get("turn_index"), m.get("benchmark_phase"))
        k = k0 + (seen[k0],); seen[k0] += 1
        out[k] = (m.get("request_start_ns"), m.get("request_end_ns"),
                  {n: (v.get("value") if isinstance(v, dict) else v) for n, v in r.get("metrics", {}).items()})
    return out
ca, cb = client(A), client(B)
ds = de = 0; mrel = 0.0; nd = 0; worst = None
for k in ca.keys() & cb.keys():
    a, b = ca[k], cb[k]
    d1, d2 = abs((a[0] or 0) - (b[0] or 0)), abs((a[1] or 0) - (b[1] or 0))
    if d1 or d2 or a[2] != b[2]:
        nd += 1
    ds, de = max(ds, d1), max(de, d2)
    for n in a[2].keys() | b[2].keys():
        x, y = a[2].get(n), b[2].get(n)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and x != y:
            r = abs(x - y) / max(abs(x), abs(y), 1e-30)
            if r > mrel:
                mrel, worst = r, (k, n, x, y)
print(f"client: A {len(ca)} B {len(cb)} only-one-side {len(ca.keys() ^ cb.keys())} differing {nd}; max |d start| {ds} ns, max |d end| {de} ns; max metric rel diff {mrel:.3g} {worst if worst else ''}")
MASK = re.compile(r'chatcmpl-[0-9a-f-]+|"[0-9a-f]{16}"')
bad = 0
for pa in sorted(glob.glob(os.path.join(A, "**/steps/*.jsonl"), recursive=True)):
    pb = os.path.join(B, os.path.relpath(pa, A))
    la = [MASK.sub("ID", l) for l in open(pa)] if "cost" not in pa else open(pa).readlines()
    lb = [MASK.sub("ID", l) for l in open(pb)] if "cost" not in pb else open(pb).readlines()
    if la != lb:
        bad += 1; i = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
        print(f"steps {os.path.relpath(pa, A)}: lines {len(la)} vs {len(lb)}, first difference at line {i}")
print("steps: identical" if not bad else f"steps: {bad} files differ")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
for pa in sorted(glob.glob(os.path.join(A, "metrics-*.om.gz"))):
    pb = os.path.join(B, os.path.basename(pa))
    xa, xb = gzip.open(pa, "rt").read().splitlines(), gzip.open(pb, "rt").read().splitlines()
    shape = len(xa) == len(xb) and all(NUM.sub("#", x) == NUM.sub("#", y) for x, y in zip(xa, xb))
    rel = 0.0
    if shape:
        for x, y in zip(xa, xb):
            if x != y:
                for u, v in zip(NUM.findall(x), NUM.findall(y)):
                    fu, fv = float(u), float(v)
                    if fu != fv:
                        rel = max(rel, abs(fu - fv) / max(abs(fu), abs(fv), 1e-30))
    print(f"{os.path.basename(pa)}: lines {len(xa)} vs {len(xb)}, same series and order {shape}, max number rel diff {rel:.3g}")
