# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""node_prefill.py A B: two node_prefill.sh OUTs side by side, B the reference: each
span's mean clocks, power and temperatures, and the profiled prefill's time by kernel.
"""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sides = [Path(p) for p in sys.argv[1:]]
kernels, prefill = [], []
for side in sides:
    print((side / "state.txt").read_text())
    samples = [list(map(float, s.split())) for s in (side / "samples.txt").open()]
    print(
        f"{'span':<9} {'s':>6} {'sclk MHz':>8} {'mclk':>5} {'W':>4} {'C':>3} {'HBM C':>5}"
    )
    for line in (side / "spans.txt").open():
        name, start, end, *rest = line.split(maxsplit=3)
        if name == "warm-up":
            continue
        start, end = float(start), float(end)
        inside = [s[1:] for s in samples if len(s) == 6 and start + 0.5 < s[0] < end]
        sclk, mclk, watt, junction, hbm = (sum(v) / len(inside) for v in zip(*inside))
        print(
            f"{name:<9} {end - start:>6.2f} {sclk / 1e6:>8.0f} {mclk / 1e6:>5.0f} {watt / 1e6:>4.0f}"
            f" {junction / 1e3:>3.0f} {hbm / 1e3:>5.0f}  {rest[0].strip()}"
        )
        if name == "prefill":
            prefill.append(end - start)
    spent, count = Counter(), Counter()
    (trace,) = (side / "trace").glob("*.json.gz")
    for e in json.loads(gzip.decompress(trace.read_bytes()))["traceEvents"]:
        if e.get("cat") == "kernel":
            spent[e["name"]] += e["dur"] / 1e6
            count[e["name"]] += 1
    kernels.append((spent, count))
    print()

(a, launches), (b, others) = kernels
assert (
    launches == others
), f"different launches: {(launches - others) + (others - launches)}"
gap = a.total() - b.total()
print(f"{'A s':>7} {'B s':>7} {'A/B':>5} {'of gap':>6} {'launches':>8}  kernel")
for name, _ in a.most_common(12):
    ratio, share = a[name] / b[name], (a[name] - b[name]) / gap
    print(
        f"{a[name]:>7.3f} {b[name]:>7.3f} {ratio:>5.3f} {share:>6.1%} {launches[name]:>8}  {name[:110]}"
    )
print(
    f"{a.total():>7.3f} {b.total():>7.3f} {a.total() / b.total():>5.3f}  every kernel, {launches.total()} launches"
)
print(
    f"unprofiled prefill: {prefill[0]:.2f} s and {prefill[1]:.2f} s, {prefill[0] / prefill[1]:.3f}x"
)
