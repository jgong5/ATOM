"""#5384 lever (d) estimate: the new-list sims' TTFT p90 with P's relay refit (103.0 ms -> 4.7 ms fixed, under
COMPASS_RELAY_LATENCY=fixed a latency of fixed - router_s, 101.5 -> 3.2 ms), by stage substitution: each sim
request's KV stage (P return -> D has the KV) less the latency cut, floored at FLOOR ms (the reals' wire after P's
exit when decode's write request is in first), its TTFT less the same; a static what-if (no feedback). Against each
real's own TTFT p90. stage_rows pickles: ttft_split's {cell: {run: {request: {stage: ms}}}}."""
import pickle
import sys

CUT = (0.10304960164485978 - 0.0047) * 1e3  # ms


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


for cell, path in (("c8", sys.argv[1]), ("c128", sys.argv[2])):
    with open(path, "rb") as f:
        runs = pickle.load(f)
    reals = [n for n in runs if n != "sim"]
    real90 = {n: pct([x["ttft"] for x in runs[n].values()], 90) for n in reals}
    sim = runs["sim"]
    base = pct([x["ttft"] for x in sim.values()], 90)
    print(f"== {cell}: sim TTFT p90 {base:.1f} ms; reals " + ", ".join(f"{n} {v:.1f}" for n, v in real90.items()))
    for floor in (3.0, 5.0, 9.0):
        ttft, kvs = [], []
        for x in sim.values():
            kv = x["kv_wire"]
            kv2 = max(kv - CUT, min(kv, floor))
            ttft.append(x["ttft"] - (kv - kv2))
            kvs.append(kv2)
        est = pct(ttft, 90)
        d = {n: est / v - 1 for n, v in real90.items()}
        print(
            f"   floor {floor:.0f} ms: KV stage p50/p90 {pct(kvs, 50):.1f}/{pct(kvs, 90):.1f} ms; TTFT p90 {est:.1f} ms; "
            + ", ".join(f"vs {n} {100 * v:+.1f}%" for n, v in d.items())
            + ("; within 10% of both" if all(abs(v) <= 0.10 for v in d.values()) else "; NOT within 10% of both")
        )
    for n in reals:
        print(f"   {n} KV stage p50/p90 {pct([x['kv_wire'] for x in runs[n].values()], 50):.1f}/{pct([x['kv_wire'] for x in runs[n].values()], 90):.1f} ms")
    print(f"   sim KV stage p50/p90 {pct([x['kv_wire'] for x in sim.values()], 50):.1f}/{pct([x['kv_wire'] for x in sim.values()], 90):.1f} ms")
