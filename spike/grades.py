# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4699: cell P's five gated metrics of simulated runs against their
real runs: `python3 -I spike/grades.py REAL_RUN:SIM_RESULT ...`

REAL_RUN is a kit run (`m3cells/runs/p/p_c32`), SIM_RESULT a directory holding
`one_real.py`'s output as `one_real.txt` (`spike/sim.sh`'s results). The real
GPU hit rate is `m3cells/drafts/hits_real.py`'s, as cell P's report takes it.
Each error is simulated over real, minus 1; the GPU hit rate in points. Bars:
10% on the first four, 2 points on the hit rate.
"""

import json
import subprocess
import sys

HITS = "/share_nfs/xingjche/agent_team/m3cells/drafts/hits_real.py"
METRICS = ("throughput per GPU", "p90 interactivity", "median TPOT", "p90 TTFT")

print("| Real run | Simulated | " + " | ".join(METRICS) + " | GPU hit rate | Verdict |")
print("|---" * (len(METRICS) + 4) + "|")
for arg in sys.argv[1:]:
    real, sim = arg.split(":")
    with open(f"{sim}/one_real.txt") as f:
        last = f.read().strip().splitlines()[-1]
    grades = json.loads(last)
    r, s = grades["real"], next(v for k, v in grades.items() if k != "real")
    hits = json.loads(
        subprocess.run(
            ["python3", "-I", HITS, real], capture_output=True, text=True, check=True
        ).stdout
    )
    cells, ok = [], True
    for m in METRICS:
        e = s[m] / r[m] - 1
        ok &= abs(e) <= 0.10
        cells.append(f"{e:+.1%}" + ("" if abs(e) <= 0.10 else " OUT"))
    pt = 100 * (s["GPU hit rate"] - hits["GPU hit rate"])
    ok &= abs(pt) <= 2
    cells.append(f"{pt:+.2f} pt")
    print(
        f"| {real.rstrip('/').split('/')[-1]} | {sim.rstrip('/').split('/')[-1]} | "
        + " | ".join(cells)
        + f" | {'pass' if ok else 'FAIL'} |"
    )
