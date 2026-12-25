"""#5384 lever (d): per request, the new-list sims' KV stage under (d)'s laws, by stage substitution, for lever (a2)'s
static substitution: {stage_rows key: {"kv_wire": ms, "d_admit": ms}} per cell and variant.
  relay: P's relay 103.0 -> 4.7 ms fixed (latency 101.5 -> 3.2 ms): kv_wire less 98.3 ms, floored at min(kv_wire, 5 ms);
  relay_pickup (c128 only, the sim's per-write lags known there): also less the write-request pickup lag of the sim's c128
  writes, matched to the requests by rank of their KV stage (the upper bound of est_pickup.py), same floor.
d_admit is unchanged under both (the laws act before decode has the KV)."""
import pickle
import sys

CUT = (0.10304960164485978 - 0.0047) * 1e3
FLOOR = 5.0
rows_dir, events, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
lags = []
with open(events) as f:
    for line in f:
        x = line.split()
        if "kv_write_req" in x[4]:
            lags.append((float(x[2]) - float(x[1])) * 1e3)
lags.sort()
for cell in ("c8", "c128"):
    with open(f"{rows_dir}/{cell}.pkl", "rb") as f:
        sim = pickle.load(f)["sim"]
    relay = {}
    for k, x in sim.items():
        kv = x["kv_wire"]
        relay[k] = {"kv_wire": max(kv - CUT, min(kv, FLOOR)), "d_admit": x["d_admit"]}
    out = {"relay": relay}
    if cell == "c128":
        order = sorted(relay, key=lambda k: sim[k]["kv_wire"])
        both = {}
        for rank, k in enumerate(order):
            lag = lags[min(len(lags) - 1, int(rank * len(lags) / len(order)))]
            kv2 = relay[k]["kv_wire"]
            both[k] = {"kv_wire": max(kv2 - lag, min(kv2, FLOOR)), "d_admit": sim[k]["d_admit"]}
        out["relay_pickup"] = both
    with open(f"{out_dir}/kvlaw_rows_{cell}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(cell, {v: len(d) for v, d in out.items()})
