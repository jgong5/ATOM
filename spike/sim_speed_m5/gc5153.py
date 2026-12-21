# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""gc5153.py DIR START END: per process, its collections over [START, END] (unix seconds) from ``_gc5153``'s
lines: counts and seconds by generation, the lines nearest at or before START and at or after END."""

import glob
import os
import sys

d, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
rows = []
for p in sorted(glob.glob(os.path.join(d, "*.gc"))):
    argv, gs = "", []
    for line in open(p):
        if line.startswith("P "):
            argv = line.split(" ", 3)[3].strip()
        elif line.startswith("G "):
            f = line.split()
            gs.append((float(f[1]), [float(x) for x in f[2:9]], f[9] if len(f) > 9 else ""))
    if not gs:
        continue
    g0 = ([g for g in gs if g[0] <= a] or gs[:1])[-1]
    g1 = ([g for g in gs if g[0] >= b] or gs[-1:])[0]
    dv = [y - x for x, y in zip(g0[1], g1[1])]
    rows.append((dv[1] + dv[3] + dv[5], os.path.basename(p)[:-3], dv, g1[2], argv[:90], g1[0] - g0[0]))
for tot, pid, dv, who, argv, span in sorted(rows, reverse=True):
    print(f"{pid:>7} {tot:7.2f} s in {span:5.0f} s: gen0 {dv[0]:8.0f} {dv[1]:6.2f} s, gen1 {dv[2]:6.0f} {dv[3]:6.2f} s, "
          f"gen2 {dv[4]:4.0f} {dv[5]:6.2f} s; collected {dv[6]:.0f}; by {who}  {argv}")
