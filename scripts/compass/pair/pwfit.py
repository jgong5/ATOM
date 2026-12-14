# SPDX-License-Identifier: MIT
"""pwfit.py OUT STORE_ENTRY : pbaddpf step 2, COMPASS_P_WAKE fit (CAL only: runs/cal points + runs/addp pbadd; no Cell C).

The wakes are OUT/derived/wakes.json.gz (derive_start.py wakes over the records a pair config's `params.p_wake.records`
names); the lookup law is STORE_ENTRY's, the Mooncake Store run-file entry the records' Store is priced by. Writes the params the `=>` line
prints, at its precision, to OUT/params/p_wake.json, the file COMPASS_P_WAKE takes.

Model (one sleeping-group wake of a P DP member, the engine's input pull at `pull`): the request's Store lookup, offered by the
engine's input thread, answers L(n) after its offer (the entry's lookup law: lookup_s = [L0, per_key], keys = n // its
chunk_tokens); the tick's prefillable probe runs `a` after the pull and its Phase 2 lookup check `b(n) = b0 + b1 * n` after the
pull. With the offer at the pull (the engine's get waits for the input thread's offer: 'slow get', in_get - in_put >= 0.2 ms):
  C  L <= a          the probe sees the answer: own cost exchanged at the first tick (an odd remainder <= 32768 is cut)
  A  a < L <= b(n)   the probe sees it in flight (no cost: vacuous FIRE), Phase 2 sees it answered: admitted whole
  B  L > b(n)        Phase 2 defers it: the group runs a dummy first
A 'fast get' (the engine takes the request before the offer is made) is outside this deterministic model (residual); its B
outcomes bound b(n) from above: b(n) < (in_put + c_off(n) - pull) + L(n), c_off(n) = the slow gets' median in_get - in_put.
Wakes: lead receipts (sleeping group, nothing received on it in the previous 20 ms) of fresh requests (the admitting chunk starts
at 0) holding a lookup (n >= 513). Prints the per-segment outcome table, the feasible (a, kappa) region with b(n) = L(n) + kappa,
the chosen values and LOSO over the segments with such wakes."""

import gzip
import hashlib
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

wakes, entry = Path(sys.argv[1], "derived", "wakes.json.gz"), Path(sys.argv[2])
store = json.loads(entry.read_text())
(L0, LK), KEY = store["lookup_s"], store["chunk_tokens"]
L = lambda n: L0 + LK * (n // KEY)
with gzip.open(wakes, "rt") as fh:
    R = json.load(fh)
R.sort(key=lambda r: (r["run"], r["recv"]))
prev = {}
W = []
for r in R:
    p = prev.get(r["run"])
    lead = r["sleeping"] and (p is None or (r["recv"] - p) / 1e6 > 20)
    prev[r["run"]] = r["recv"]
    n = r["prompt"] or 0
    if (
        not lead
        or n < 513
        or r["first_kind"] not in ("admit", "gdummy")
        or r.get("start") is None
        or r["start"] > 0
    ):
        continue
    if None in (r["in_put"], r["in_get"], r["pull"]):
        continue
    out = (
        "B"
        if r["first_kind"] == "gdummy"
        else ("C" if r.get("cls") == "trunc" else "A")
    )
    W.append(
        {
            "seg": r["point"] or "?",
            "n": n,
            "out": out,
            "odd": (r.get("remaining") or 0) % 2 == 1
            and (r.get("remaining") or 0) <= 32768,
            "slow": (r["in_get"] - r["in_put"]) / 1e9 >= 0.0002,
            "put": (r["in_put"] - r["recv"]) / 1e9,
            "get": (r["in_get"] - r["in_put"]) / 1e9,
            "pull": (r["pull"] - r["recv"]) / 1e9,
            "rank": r["rank"],
        }
    )
segs = sorted({w["seg"] for w in W})
print(
    "fresh lookup-holding lead wakes per segment: slow get A/C/B (C among odd remainders) | fast get A/C/B"
)
for s in segs:
    v = [w for w in W if w["seg"] == s]
    a = Counter(w["out"] for w in v if w["slow"])
    b = Counter(w["out"] for w in v if not w["slow"])
    print(
        f"  {s:8s} n {len(v):3d} | slow {a['A']:3d}/{a['C']:2d}/{a['B']:2d} (odd {sum(1 for w in v if w['slow'] and w['odd'])}) | fast {b['A']:3d}/{b['C']:2d}/{b['B']:2d}"
    )


def fit(ws):
    slow = [w for w in ws if w["slow"]]
    A = [w for w in slow if w["out"] == "A"]
    # a < L for every A (and an odd A is evidence the probe missed the answer); C asks a >= L: count the conflicts
    a_hi = min(L(w["n"]) for w in A) if A else float("inf")
    # kappa >= 0 for every A (b >= L); B slow asks kappa < 0: conflicts
    coff = defaultdict(list)
    for w in slow:
        coff[w["n"] // 8192].append(w["get"])
    cmed = {k: st.median(v) for k, v in coff.items()}
    ub = [
        w["put"]
        + cmed.get(w["n"] // 8192, st.median([x["get"] for x in slow]))
        - w["pull"]
        for w in ws
        if not w["slow"] and w["out"] == "B"
    ]
    k_hi = min(ub) if ub else float("inf")
    k_hi_med = st.median(ub) if ub else float("inf")
    return {
        "a_lo": 0.0,
        "a_hi": a_hi,
        "k_lo": 0.0,
        "k_hi": k_hi,
        "k_hi_med": k_hi_med,
        "nA": len(A),
        "nC": sum(w["out"] == "C" for w in slow),
        "nBslow": sum(w["out"] == "B" for w in slow),
        "nBfast": len(ub),
    }


def predict(ws, a, kappa):
    ok = n = 0
    for w in ws:
        if not w["slow"]:
            continue
        p = "C" if L(w["n"]) <= a else ("A" if L(w["n"]) <= L(w["n"]) + kappa else "B")
        n += 1
        ok += p == w["out"] or (p == "A" and w["out"] == "C" and not w["odd"])
    return ok, n


F = fit(W)
a_hat = 0.0
k_hat = min(F["k_hi_med"] / 2, F["k_hi"]) if F["k_hi_med"] != float("inf") else 0.0
print(
    f"\nall segments: slow-get A {F['nA']}, C {F['nC']}, B {F['nBslow']}; fast-get B {F['nBfast']}"
)
print(
    f"  feasible a in [0, {F['a_hi'] * 1e3:.3f} ms) (every slow-get A has L > a); chosen a = {a_hat * 1e3:.3f} ms"
)
print(
    f"  feasible kappa = b(n) - L(n) in [0, {F['k_hi'] * 1e3:.3f} ms) (tightest fast-get B), median fast-get bound {F['k_hi_med'] * 1e3:.3f} ms; "
    f"chosen kappa = {k_hat * 1e3:.3f} ms (half the median bound)"
)
# the params as this line prints them, which is how dsv41_cal1 was written into the tree
params = {
    "probe_s": float(f"{a_hat:.6f}"),
    "phase2_s": float(f"{L0 + k_hat:.9f}"),
    "phase2_per_token_s": float(f"{LK / KEY:.6e}"),
}
print(
    f"  => probe_s = {params['probe_s']:.6f}, phase2_s = {params['phase2_s']:.9f}, "
    f"phase2_per_token_s = {params['phase2_per_token_s']:.6e}"
)
ok, n = predict(W, a_hat, k_hat)
print(f"  in-sample slow-get outcome agreement {ok}/{n}")
print(
    "\nLOSO (fit on the other segments, predict the held-out segment's slow-get wakes):"
)
for s in segs:
    tr = [w for w in W if w["seg"] != s]
    te = [w for w in W if w["seg"] == s]
    f = fit(tr)
    kk = min(f["k_hi_med"] / 2, f["k_hi"]) if f["k_hi_med"] != float("inf") else 0.0
    ok, n = predict(te, 0.0, kk)
    print(
        f"  hold out {s:8s}: a in [0, {f['a_hi'] * 1e3:.3f}) ms, kappa {kk * 1e3:.3f} ms (bound {f['k_hi'] * 1e3:.3f}) | held-out slow-get agreement {ok}/{n}"
    )
fast = [w for w in W if not w["slow"]]
c = Counter((w["rank"], w["out"]) for w in fast)
print(
    f"\nresidual (fast get, outside the model): {len(fast)} of {len(W)} wakes; outcomes by rank {dict(sorted(c.items()))}"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


out = Path(sys.argv[1], "params", "p_wake.json")
out.parent.mkdir(exist_ok=True)
fitted = {
    "lookup_s": [L0, LK],
    "chunk_tokens": KEY,
    "inputs": {str(f): sha256(f) for f in (wakes, entry)},
}
with open(out, "w") as fh:
    json.dump(params | {"fit": fitted}, fh, indent=1)
print(out, "written")
