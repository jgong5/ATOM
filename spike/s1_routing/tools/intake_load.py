"""intake_load.py RECORD SIDE FIXED_S PER_BYTE_S: how busy a real record's SIDE (prefill or decode) API loop was against
what its host law's HTTP intake charges a simulated loop. From RECORD/real/SIDE/steps/intake.stamps (each line `end_ns
thread kind start_ns size cpu_end_ns cpu_start_ns`): the bodies' count and sizes; per stamp kind its count, wall
seconds and, on the loop's thread (the `app` stamps'), CPU seconds; the loop thread's CPU over the stamps' span; and the
law's charge, FIXED_S + PER_BYTE_S x bytes a body, summed and over the same span. Stdlib only."""

import collections
import statistics
import sys
from pathlib import Path

record, side, fixed, per_byte = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
rows = []
with open(record / "real" / side / "steps" / "intake.stamps") as f:
    for line in f:
        r = line.split()
        if len(r) == 7:
            rows.append((int(r[3]), int(r[0]), r[2], int(r[4]), int(r[6]), int(r[5]), int(r[1])))
loops = {r[6] for r in rows if r[2] == "app"}
span = (max(r[1] for r in rows) - min(r[0] for r in rows)) * 1e-9
kinds = collections.defaultdict(lambda: [0, 0.0, 0.0])
for s, e, k, _, c0, c1, t in rows:
    kinds[k][0] += 1
    kinds[k][1] += (e - s) * 1e-9
    if t in loops:
        kinds[k][2] += (c1 - c0) * 1e-9
sizes = sorted(r[3] for r in rows if r[2] == "body")
loop_cpu = {}
for t in loops:
    cs = [x for r in rows if r[6] == t for x in (r[4], r[5])]
    loop_cpu[t] = (max(cs) - min(cs)) * 1e-9
charge = sum(fixed + per_byte * b for b in sizes)
print(f"{record.name}/{side}: span {span:.0f} s, {len(sizes)} bodies, {len(sizes) / span:.2f}/s")
print(f"  body bytes p50 {sizes[len(sizes) // 2]:,} p90 {sizes[int(0.9 * (len(sizes) - 1))]:,} max {sizes[-1]:,} mean {statistics.fmean(sizes):,.0f}")
for k, (n, wall, cpu) in sorted(kinds.items()):
    print(f"  {k:6s} n {n:8d}  wall {wall:9.1f} s  loop CPU {cpu:9.1f} s  wall mean {wall / n * 1e3:8.2f} ms")
for t, c in loop_cpu.items():
    print(f"  loop thread {t}: CPU {c:.1f} s over the span, {c / span:.1%}")
print(f"  law's intake charge {charge:.1f} s, {charge / span:.1%} of the span (fixed {fixed * 1e3:.3f} ms, {per_byte * 1e9:.2f} ns/B)")
