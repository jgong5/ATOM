"""table2.py X: run2.sh's outputs in X as one table. By rung and process (a, b):
us a region past the one-stream twin with the region on two streams (forked),
on one stream (inline, both branches in turn) and with a sleep as long as its
side branch (slept), median and range over the rounds; inline less forked; and
the side branch alone. Equal forked and inline: the two branches add."""

import glob
import json
import os
import statistics
import sys

X = sys.argv[1]


def med(v):
    return statistics.median(v) / 1e3


print("rung | proc | forked | inline | slept | inline - forked | side alone")
rows = []
for path in glob.glob(os.path.join(X, "i[ab]_t*.log")):
    proc = os.path.basename(path)[1]
    with open(path, errors="replace") as f:
        lines = [x for x in f if x.startswith("FORK_JOIN ")]
    for line in lines:
        d = json.loads(line.split(" ", 1)[1])
        rung = int(d["shape"].split("B=")[1].split()[0])
        rows.append((rung, proc, d))
for rung, proc, d in sorted(rows, key=lambda r: r[:2]):
    arms = d["arms"]
    got = {}
    for k in ("forked", "inline", "slept"):
        v = arms[k]["per_region_ns"]
        got[k] = f"{med(v):.2f} ({min(v) / 1e3:.2f} to {max(v) / 1e3:.2f})"
    diff = med(arms["inline"]["per_region_ns"]) - med(arms["forked"]["per_region_ns"])
    side = d["side_alone_ns"].get("forked", 0) / 1e3
    print(
        f"{rung} | {proc} | {got['forked']} | {got['inline']} | {got['slept']} | "
        f"{diff:+.2f} | {side:.1f}"
    )
