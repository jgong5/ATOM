# SPDX-License-Identifier: MIT
"""fit_admit.py OUT CONFIG : admitorder (wuhuikx/LLM-Booster#752), CAL real records only. Fits the head lag of
COMPASS_HTTP_ADMIT: a request's head reaches the P frontend `head_s_per_byte` x its body bytes after its client send (beyond a
constant), the router handing it on once it has read and parsed the whole body. Data: the requests of each burst CONFIG's
`params.admit.runs` names, {record: [point, ...]}, in that order, each the intake segment OUT/derived/<record>/<point>/seg.json.gz
(derive_admit.py seg: client send `cs` on the client's monotonic clock, the P app stamp `app` mapped to it, body bytes), named
<record>_<point up to its ':'>. Estimator: the alpha on a grid (0..40 ns/B, step 0.25) maximising the mean over bursts of
Spearman(cs + alpha x bytes, app); per-burst argmax; LOSO (each burst left out); 90% CI from a block bootstrap (requests resampled
within each burst, 400 reps, seed 752). Writes OUT/params/head.json. Stdlib only.
"""

import gzip
import hashlib
import json
import random
import statistics as st
import sys
from pathlib import Path

from derive_common import derived

runs = json.loads(Path(sys.argv[2]).read_text())["params"]["admit"]["runs"]
srcs = [
    (f"{record}_{point.split(':')[0]}", str(derived(sys.argv[1], record, point, "seg")))
    for record, points in runs.items()
    for point in points
]
if len(dict(srcs)) < len(srcs):
    sys.exit(f"refused: {sys.argv[2]}'s admit points {runs} name one burst twice")
out = Path(sys.argv[1], "params", "head.json")
out.parent.mkdir(exist_ok=True)


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def sp(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = st.mean(a), st.mean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return num / den if den else 0.0


B = {}
for name, p in srcs:
    with gzip.open(p, "rt") as fh:
        D = json.load(fh)
    R = [d for d in D["rows"] if d.get("app") and d.get("cs")]
    B[name] = [(d["cs"], d["bytes"], d["app"]) for d in R]
GRID = [i * 0.25 for i in range(161)]


def curve(rows):
    return [sp([c + a * b for c, b, _ in rows], [x for _, _, x in rows]) for a in GRID]


def best(curves):
    m = [st.mean(c[i] for c in curves) for i in range(len(GRID))]
    i = max(range(len(GRID)), key=lambda i: m[i])
    return GRID[i], m[i]


C = {n: curve(r) for n, r in B.items()}
alpha, val = best(list(C.values()))
per = {n: GRID[max(range(len(GRID)), key=lambda i: c[i])] for n, c in C.items()}
loso = {n: best([c for m, c in C.items() if m != n])[0] for n in C}
rng = random.Random(752)
boot = []
for _ in range(400):
    cs = [curve([r[rng.randrange(len(r))] for _ in r]) for r in B.values()]
    boot.append(best(cs)[0])
boot.sort()
ci = (boot[int(0.05 * len(boot))], boot[int(0.95 * len(boot)) - 1])


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


res = {
    "head_s_per_byte": alpha * 1e-9,
    "fit": {
        "estimator": "argmax mean Spearman(cs + alpha*bytes, app) over bursts",
        "grid_ns_per_byte": [0, 40, 0.25],
        "mean_rho": round(val, 4),
        "rho_at_0": round(st.mean(c[0] for c in C.values()), 4),
        "per_burst_ns_per_byte": per,
        "per_burst_rho_at_fit": {n: round(C[n][GRID.index(alpha)], 4) for n in C},
        "per_burst_rho_at_0": {n: round(C[n][0], 4) for n in C},
        "loso_ns_per_byte": loso,
        "ci90_ns_per_byte": list(ci),
        "boot": 400,
        "seed": 752,
        "n": {n: len(r) for n, r in B.items()},
        "inputs": {n: {"path": p, "sha256": sha256(p)} for n, p in srcs},
    },
}
with open(out, "w") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res, indent=1))
