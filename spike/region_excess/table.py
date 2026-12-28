"""table.py LOG...: the FORK_JOIN lines of measure ops --fork-join logs as one row a rung: each region's ns past the
pass's one-stream twin with its own side branch and with sleeps in its place, median and range over the rounds, and
each past the probe's 13.6 us."""
import json
import statistics
import sys

PROBE = 13.6
print("rung | side branch alone, us | with its side branch | with sleeps | excess, side branch | excess, sleeps")
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        if not line.startswith("FORK_JOIN "):
            continue
        d = json.loads(line.split(" ", 1)[1])
        real = [x / 1e3 for x in d["per_region_ns"]]
        slept = [x / 1e3 for x in d["slept_per_region_ns"]]
        side = ", ".join(f"{b[1] / 1e3:.1f}" for b in d["branches_ns"])
        cell = lambda v: f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})"  # noqa: E731
        excess = lambda v: f"{statistics.median(v) - PROBE:+.2f}"  # noqa: E731
        rung = d["shape"].split("B=")[1].split()[0]
        print(f"{rung} | {side} | {cell(real)} | {cell(slept)} | {excess(real)} | {excess(slept)}")
