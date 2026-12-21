# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#!/usr/bin/env python3
# firstdiff5153.py RUN_A/sim RUN_B/sim: the client records (aiperf profile_export) of two runs ordered by request start:
# the earliest records whose start or end differ, with both runs' values (ns from the first start), and the records
# that start at the same instant as the first differing one.
import collections, json, os, sys
def client(d):
    out, seen = {}, collections.Counter()
    for l in open(os.path.join(d, "artifacts/profile_export.jsonl")):
        r = json.loads(l); m = r["metadata"]
        k0 = (m.get("conversation_id"), m.get("turn_index"), m.get("benchmark_phase"))
        k = k0 + (seen[k0],); seen[k0] += 1
        out[k] = (m.get("request_start_ns") or 0, m.get("request_end_ns") or 0, m.get("x_request_id") or m.get("request_id"))
    return out
A, B = client(sys.argv[1]), client(sys.argv[2])
t0 = min(v[0] for v in A.values())
keys = sorted(A.keys() | B.keys(), key=lambda k: min(x[k][0] for x in (A, B) if k in x))
n = 0
for k in keys:
    a, b = A.get(k), B.get(k)
    if a is None or b is None or a[:2] != b[:2]:
        f = lambda v: None if v is None else (v[0] - t0, v[1] - t0)
        print(k, "A", f(a), "B", f(b))
        n += 1
        if n >= int(sys.argv[3] if len(sys.argv) > 3 else 12):
            break
