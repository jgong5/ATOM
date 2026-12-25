"""#5384 combined static stage substitution: the new-list sims' TTFT p90 with (a2)'s P-queue rows (pwait) and (d)'s KV rows
(kv_wire) substituted per request, against each real's own TTFT p90. Args: STAGE_ROWS_DIR A2_ROWS_DIR D_ROWS_DIR."""
import pickle
import sys

MED_LAG = 17.6  # ms, the sim's c128 write-request pickup lag at p50
FLOOR = 5.0


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


srows, a2dir, ddir = sys.argv[1:4]
for cell in ("c8", "c128"):
    with open(f"{srows}/{cell}.pkl", "rb") as f:
        runs = pickle.load(f)
    with open(f"{a2dir}/pwait_rows_{cell}.pkl", "rb") as f:
        a2 = pickle.load(f)
    with open(f"{ddir}/kvlaw_rows_{cell}.pkl", "rb") as f:
        dd = pickle.load(f)
    if cell == "c128":
        dd["relay_medlag"] = {k: {**v, "kv_wire": max(v["kv_wire"] - MED_LAG, min(v["kv_wire"], FLOOR))} for k, v in dd["relay"].items()}
    reals = [n for n in runs if n != "sim"]
    real90 = {n: pct([x["ttft"] for x in runs[n].values()], 90) for n in reals}
    sim = runs["sim"]
    print(f"== {cell}: sim TTFT p90 {pct([x['ttft'] for x in sim.values()], 90):.1f}; " + ", ".join(f"{n} {v:.1f}" for n, v in real90.items()))
    for pv in ["(none)", *a2]:
        for kv in ["(none)", *dd]:
            t = []
            for k, x in sim.items():
                y = x["ttft"]
                if pv != "(none)" and k in a2[pv]:
                    y -= x["pwait"] - a2[pv][k]["pwait"]
                if kv != "(none)" and k in dd[kv]:
                    y -= x["kv_wire"] - dd[kv][k]["kv_wire"]
                t.append(y)
            est = pct(t, 90)
            d = {n: est / v - 1 for n, v in real90.items()}
            print(f"   pwait {pv:16s} kv {kv:14s} TTFT p90 {est:7.1f}  " + "  ".join(f"vs {n} {100 * v:+5.1f}%" for n, v in d.items())
                  + ("  within 10%" if all(abs(v) <= 0.10 for v in d.values()) else ""))
