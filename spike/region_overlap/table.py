"""table.py X: run.sh's PLAN=time outputs in X as the two tables.

1. By rung, HIP's scheduling (d its default, z node by node, f by segment) and
   process (a, b): us a region past the one-stream twin with each side branch,
   median and range over the rounds; with each side branch's us alone and
   nodes a region.
2. By probe variant, scheduling and process: us a region past the variant's
   twin, the median over the builds within 3 us of its fastest (a build whose
   side stream shares the launch queue runs about 20 us a region longer,
   #5587), with how many builds that kept."""

import glob
import json
import os
import statistics
import sys

ARMS = ("forked", "slept", "sleepn", "spin", "stream")
X = sys.argv[1]


def cell(v):
    return f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})"


print(
    "rung | mode | proc | "
    + " | ".join(ARMS)
    + " | side alone, us | side nodes | nodes: forked, twin, slept, sleepn"
)
rows = []
for path in glob.glob(os.path.join(X, "[dzf][ab]_t*.log")):
    tag = os.path.basename(path)[: -len(".log")]
    with open(path, errors="replace") as f:
        lines = [x for x in f if x.startswith("FORK_JOIN ")]
    for line in lines:
        d = json.loads(line.split(" ", 1)[1])
        rung = int(d["shape"].split("B=")[1].split()[0])
        rows.append((rung, "dzf".index(tag[0]), tag[1], d))
for rung, m, proc, d in sorted(rows, key=lambda r: r[:3]):
    arms = d["arms"]
    got = [cell([x / 1e3 for x in arms[k]["per_region_ns"]]) for k in ARMS]
    alone = ", ".join(f"{k} {v / 1e3:.1f}" for k, v in d["side_alone_ns"].items())
    print(
        f"{rung} | {'dzf'[m]} | {proc} | "
        + " | ".join(got)
        + f" | {alone} | {d['side_nodes']} | "
        + ", ".join(
            str(arms[k]["nodes"]) for k in ("forked", "twin", "slept", "sleepn")
        )
    )
print()
print("variant | mode | proc | us a region | builds kept | each build")
for path in sorted(glob.glob(os.path.join(X, "probe_[dzf][ab].json"))):
    tag = os.path.basename(path)[len("probe_") : -len(".json")]
    by = {}
    with open(path) as f:
        got_rows = json.load(f)["rows"]
    for r in got_rows:
        by.setdefault(r["variant"], []).append(r["per_region_us"])
    for v, xs in by.items():
        kept = [x for x in xs if x <= min(xs) + 3]
        each = ", ".join(f"{x:.2f}" for x in xs)
        print(
            f"{v} | {tag[0]} | {tag[1]} | {statistics.median(kept):.2f} | {len(kept)} of {len(xs)} | {each}"
        )
