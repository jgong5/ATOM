# SPDX-License-Identifier: MIT
"""fit_loop.py OUT CONFIG HOST_LAWS : admitorder (wuhuikx/LLM-Booster#752), CAL real records only (PLAN_admit AMENDMENT 6).
The prefill API loop's work at response time, beyond F10's http_intake, the term HOST_LAWS holds, the prefill side's host laws
entry `fit.sh` published (its params member): per W-s window (CONFIG's `params.loop.window_s`) of each record CONFIG's
`params.loop.runs` names, {record: point}, y = the loop thread's CPU (OUT/<record>/real/prefill/steps/intake.stamps' CPU clock) -
F10's intake price of the requests it took in (fixed_s, or idle_s where the request's app start came after the previous body end;
+ per_byte_s x body bytes); fitted by non-negative least squares on [n responses, their prompt tokens] (the requests of the point's
cohort, OUT/derived/<record>/<point>/cohort.json.gz, whose prefill finished, 'done', in the window), optionally + a per-second
baseline (kept only if >= 5% of the fitted excess); each record's windows weighted 1 / its count; LOSO by record; 90% CI from 400
within-record window bootstraps (seed 752). Writes OUT/params/loop.json. Stdlib only."""

import bisect
import gzip
import hashlib
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

from derive_common import derived

#: The member `compass fit host` publishes a host laws entry's params in.
PARAMS = "params.dp0of1.pp0of1.pcp0of1.tp0of1.json"
law = Path(sys.argv[3], PARAMS)
intake = json.loads(law.read_text()).get("http_intake")
if not intake:
    sys.exit(f"refused: {law} holds no http_intake")
FIX, PB, IDLE = intake["fixed_s"], intake["per_byte_s"], intake["idle_s"]
loop = json.loads(Path(sys.argv[2]).read_text())["params"]["loop"]
W = float(loop["window_s"])
srcs = [
    (
        record,
        (
            f"{sys.argv[1]}/{record}/real/prefill/steps",
            str(derived(sys.argv[1], record, point, "cohort")),
        ),
    )
    for record, point in loop["runs"].items()
]
out = Path(sys.argv[1], "params", "loop.json")
out.parent.mkdir(exist_ok=True)


def windows(steps, coh):
    with open(steps + "/intake.stamps") as fh:
        rows = [line.split() for line in fh]
    rows = [w for w in rows if len(w) >= 7]
    LOOP = Counter(w[1] for w in rows if w[2] == "app").most_common(1)[0][0]
    pts = []
    for w in rows:
        if w[1] != LOOP:
            continue
        pts.append((int(w[0]), int(w[5])))
        if w[2] in ("recv", "body", "wait", "send"):
            pts.append((int(w[3]), int(w[6])))
    pts.sort()
    T = [p[0] for p in pts]
    cpu_at = lambda t: pts[max(bisect.bisect_right(T, t) - 1, 0)][1]
    lo, hi = pts[0][0], pts[-1][0]
    nb = int((hi - lo) / 1e9 / W)
    win = [
        {
            "cpu": (cpu_at(lo + int((k + 1) * W * 1e9)) - cpu_at(lo + int(k * W * 1e9)))
            / 1e9,
            "law": 0.0,
            "n": 0,
            "resp": 0,
            "tok": 0,
        }
        for k in range(nb)
    ]

    def kb(t):
        k = int((t - lo) / 1e9 / W)
        return k if 0 <= k < nb else None

    # F10's price per request: app (start) -> its body (start order); idle_s if it came after the previous body end
    apps = sorted(int(w[3]) for w in rows if w[1] == LOOP and w[2] == "app")
    bodies = sorted(
        (int(w[3]), int(w[0]), int(w[4]))
        for w in rows
        if w[1] == LOOP and w[2] == "body"
    )
    last_end = -1
    for s, e, size in bodies:
        i = bisect.bisect_right(apps, s) - 1
        a = apps[i] if i >= 0 else s
        k = kb(e)
        if k is not None:
            win[k]["law"] += (IDLE if a >= last_end else FIX) + PB * size
            win[k]["n"] += 1
        last_end = max(last_end, e)
    with gzip.open(coh, "rt") as fh:
        cohort = json.load(fh)["rows"]
    for r in cohort:
        if r.get("P", 0) != 0 or not r.get("done"):
            continue
        k = kb(r["done"])
        if k is not None:
            win[k]["resp"] += 1
            win[k]["tok"] += r.get("prompt") or 0
    return [w for w in win if w["n"] or w["resp"]]


def nnls(X, y, wt):
    # small active-set NNLS by enumeration of supports (<= 3 columns)
    m = len(X[0])
    best = None
    for r in range(m, 0, -1):
        for S in itertools.combinations(range(m), r):
            A = [
                [sum(wt[k] * X[k][i] * X[k][j] for k in range(len(X))) for j in S]
                for i in S
            ]
            b = [sum(wt[k] * X[k][i] * y[k] for k in range(len(X))) for i in S]
            n = len(S)
            for i in range(n):
                p = max(range(i, n), key=lambda q: abs(A[q][i]))
                A[i], A[p] = A[p], A[i]
                b[i], b[p] = b[p], b[i]
                for q in range(n):
                    if q != i and A[i][i]:
                        f = A[q][i] / A[i][i]
                        A[q] = [x - f * c for x, c in zip(A[q], A[i])]
                        b[q] -= f * b[i]
            c = [b[i] / A[i][i] if A[i][i] else 0.0 for i in range(n)]
            if any(v < 0 for v in c):
                continue
            coef = [0.0] * m
            for j, v in zip(S, c):
                coef[j] = v
            sse = sum(
                wt[k] * (y[k] - sum(coef[j] * X[k][j] for j in range(m))) ** 2
                for k in range(len(X))
            )
            if best is None or sse < best[0]:
                best = (sse, coef)
    return best[1] if best else [0.0] * m


def fit(recs, base):
    X, y, wt = [], [], []
    for win in recs.values():
        for w in win:
            X.append([w["resp"], w["tok"] / 1e3] + ([W] if base else []))
            y.append(w["cpu"] - w["law"])
            wt.append(1.0 / len(win))
    return nnls(X, y, wt)


R = {name: windows(*spec) for name, spec in srcs}
full = fit(R, True)
excess = {n: sum(w["cpu"] - w["law"] for w in win) for n, win in R.items()}
base_share = sum(full[2] * W * len(win) for win in R.values()) / max(
    sum(excess.values()), 1e-9
)
use_base = base_share >= 0.05
c = full if use_base else fit(R, False)
loso = {n: fit({m: v for m, v in R.items() if m != n}, use_base) for n in R}
rng = random.Random(752)
boot = []
for _ in range(400):
    boot.append(
        fit(
            {n: [win[rng.randrange(len(win))] for _ in win] for n, win in R.items()},
            use_base,
        )
    )
ci = lambda j: (
    sorted(b[j] for b in boot)[int(0.05 * len(boot))],
    sorted(b[j] for b in boot)[int(0.95 * len(boot)) - 1],
)


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


res = {
    "response_s": c[0],
    "response_token_s": c[1] / 1e3,
    "baseline_s_per_s": (c[2] if use_base else 0.0),
    "fit": {
        "window_s": W,
        "records": {
            n: {
                "windows": len(win),
                "loop_cpu_s": round(sum(w["cpu"] for w in win), 2),
                "f10_price_s": round(sum(w["law"] for w in win), 2),
                "excess_s": round(excess[n], 2),
                "responses": sum(w["resp"] for w in win),
                "response_tokens": sum(w["tok"] for w in win),
            }
            for n, win in R.items()
        },
        "baseline_share": round(base_share, 4),
        "baseline_kept": use_base,
        "with_baseline": [full[0], full[1] / 1e3, full[2]],
        "loso": {
            n: {"response_s": v[0], "response_token_s": v[1] / 1e3}
            for n, v in loso.items()
        },
        "ci90": {
            "response_s": list(ci(0)),
            "response_token_s": [x / 1e3 for x in ci(1)],
        },
        "boot": 400,
        "seed": 752,
        "law": {"path": str(law), "sha256": sha256(law)},
        "inputs": {
            n: {
                p: sha256(p + ("/intake.stamps" if i == 0 else ""))
                for i, p in enumerate(spec)
            }
            for n, spec in srcs
        },
    },
}
with open(out, "w") as fh:
    json.dump(res, fh, indent=1)
print(
    json.dumps({k: v for k, v in res.items() if k != "fit"}),
    json.dumps(
        {
            k: res["fit"][k]
            for k in (
                "baseline_share",
                "baseline_kept",
                "with_baseline",
                "loso",
                "ci90",
            )
        }
    ),
)
for n, r in res["fit"]["records"].items():
    print(n, r)
