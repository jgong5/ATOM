"""#5384 lever (d) estimate 2: est_relay.py's relay cut (98.3 ms, floor 5 ms), then also the sim's write-request
pickup lag removed (prefill takes decode's kv_write_req at its next step-boundary poll in the sim; the reals' writes
asked after prefill's exit are done in 3-4 ms at p50, so a real producer serves them off the step loop). Lags: the
sim's c128 per-write (P takes the request) - (D sends it), sim_c128_kv_events.txt. Two static bounds: every request
less the lags' median, and the lags matched to the requests by rank of their KV stage (comonotonic)."""
import collections
import pickle
import sys

CUT = (0.10304960164485978 - 0.0047) * 1e3
FLOOR = 5.0


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


lags = []
with open(sys.argv[2]) as f:
    for line in f:
        x = line.split()
        if "kv_write_req" in x[4]:
            lags.append((float(x[2]) - float(x[1])) * 1e3)
with open(sys.argv[1], "rb") as f:
    runs = pickle.load(f)
reals = [n for n in runs if n != "sim"]
real90 = {n: pct([x["ttft"] for x in runs[n].values()], 90) for n in reals}
sim = list(runs["sim"].values())
print(f"pickup lag ms p10/p50/p90 {pct(lags, 10):.1f}/{pct(lags, 50):.1f}/{pct(lags, 90):.1f} over {len(lags)} writes")
med = pct(lags, 50)
order = sorted(range(len(sim)), key=lambda i: sim[i]["kv_wire"])
lq = sorted(lags)
matched = collections.defaultdict(float)
for rank, i in enumerate(order):
    matched[i] = lq[min(len(lq) - 1, int(rank * len(lq) / len(order)))]
for label, lag_of in (("median lag", lambda i: med), ("rank-matched lags", lambda i: matched[i])):
    ttft, kvs = [], []
    for i, x in enumerate(sim):
        kv = x["kv_wire"]
        kv2 = max(kv - CUT, min(kv, FLOOR))
        kv3 = max(kv2 - lag_of(i), min(kv2, FLOOR))
        ttft.append(x["ttft"] - (kv - kv3))
        kvs.append(kv3)
    est = pct(ttft, 90)
    d = {n: est / v - 1 for n, v in real90.items()}
    print(f"c128 relay cut + {label}: KV stage p50/p90 {pct(kvs, 50):.1f}/{pct(kvs, 90):.1f} ms; TTFT p90 {est:.1f} ms; "
          + ", ".join(f"vs {n} {100 * v:+.1f}%" for n, v in d.items()))
