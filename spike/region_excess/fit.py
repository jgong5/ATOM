"""fit.py LOG... -- [HELD_OUT.json...]: from run.sh's measure ops --fork-join logs, a region's cost past the pass's
one-stream twin as a + k * s, s the side branch's ns alone: a the mean of what a sleep as long adds, k the least
squares slope of what the real side branch adds past a; then each held-out rung's reading against the rule, from
#5980's per-rung files (twin_B<b>.json: per_region_ns, branches_ns)."""
import json
import statistics
import sys

args = sys.argv[1:]
cut = args.index("--") if "--" in args else len(args)
rows = {}
for path in args[:cut]:
    for line in open(path, errors="replace"):
        if line.startswith("FORK_JOIN "):
            d = json.loads(line.split(" ", 1)[1])
            side = d["branches_ns"][0][1] / 1e3
            real = statistics.median(d["per_region_ns"]) / 1e3
            slept = statistics.median(d["slept_per_region_ns"]) / 1e3
            rows[d["shape"]] = side, real, slept
a = statistics.mean(r[2] for r in rows.values())
k = sum(s * (r - a) for s, r, _ in rows.values()) / sum(s * s for s, _, _ in rows.values())
print(f"a = {a:.2f} us, k = {k:.3f}")
for shape, (s, r, _) in rows.items():
    print(f"fitted {shape}: side {s:.1f}, measured {r:.2f}, rule {a + k * s:.2f}")
for path in args[cut + 1 :]:
    d = json.load(open(path))
    s, r = d["branches_ns"][0][1] / 1e3, statistics.median(d["per_region_ns"]) / 1e3
    print(f"held out {d['shape']}: side {s:.1f}, measured {r:.2f}, rule {a + k * s:.2f}, {a + k * s - r:+.2f}")
