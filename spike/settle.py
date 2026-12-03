# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step a client run's reach counts from, past its start: SECONDS (default
180) after the run's first group decode step whose group rows reach ROWS, a
quarter of the run's concurrency. A run whose lanes all prefill first (c=256
decodes nothing for 11 minutes) then starts them decoding together, and those
first minutes reach fewer experts than the run's later steps.

    python3 spike/settle.py STEPS[:A-B] ROWS [SECONDS]

prints STEPS:S-B, the window to pass `reach.py`. A group decode step is as
`reach.py` reads it: every rank recorded it, each decodes or is a dummy, and
one at least decodes; its time is rank 0's `t_enter_ns`.
"""

import json
import sys
from pathlib import Path

RANKS = 8


def settle(arg, rows, seconds=180.0):
    d, _, window = arg.partition(":")
    lo, hi = map(int, window.split("-")) if window else (0, 1 << 62)
    per = []
    for r in range(RANKS):
        steps = {}
        for line in map(json.loads, open(Path(d) / f"dp{r}.jsonl")):
            if lo <= line["step"] < hi:
                rs = line["rows"]
                k = "dummy" if line["is_dummy_run"] else "decode" if all(x[2] for x in rs) else "other"
                steps[line["step"]] = (k, sum(x[0] for x in rs), line["t_enter_ns"])
        per.append(steps)
    start = None
    for s in sorted(set.intersection(*(set(p) for p in per))):
        got = [p[s] for p in per]
        if any(g[0] == "other" for g in got) or all(g[0] == "dummy" for g in got):
            continue
        t = got[0][2]
        if start is None and sum(g[1] for g in got if g[0] == "decode") >= rows:
            start = t
        if start is not None and t - start >= seconds * 1e9:
            return f"{d}:{s}-{hi}"
    sys.exit(f"{arg}: no group decode step {seconds:g} s after one of {rows} rows")


if __name__ == "__main__":
    print(settle(sys.argv[1], int(sys.argv[2]), *map(float, sys.argv[3:4])))
