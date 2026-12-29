# SPDX-License-Identifier: MIT
"""split.py TREE KIND [STEP]: the two lanes' plans for a step, by est.tsv (stdlib only).

TREE: hpstk0 (the stack) or hpsnp0 (the snapshot). Points go to lanes longest first, each to the lane with less work
so far (the classic longest-first rule): both lanes end near each other, and a lane's order is longest first. On a
tree with the token-ids store, step `timed` warms c1, c16 and c64 first in their lane unless the prep step did
(PREP_WARMED=1: the store the step starts from holds them). Prints both plans, lane A's lines then lane B's, each line
"LANE KIND POINT TREE TAG TIMEOUT_S" (lane.sh's plan with its lane in front); the timeout is twice the estimate.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # no __pycache__ beside the scripts (a VER copy is checked by its MD5SUMS) or in a tree
sys.path.insert(0, str(HERE))
from table import tag, tsv

WARM = ("c1", "c16", "c64")


def plan(tree, warm):
    est = tsv(HERE / "est.tsv")
    col = 1 if tree.startswith("hpsnp") else 0
    pts = sorted(est, key=lambda p: (-int(est[p][col]), p))
    load, lanes = {"A": 0, "B": 0}, {"A": [], "B": []}
    for p in pts:
        m = int(est[p][col])
        w = m if warm and p in WARM else 0
        ln = min(load, key=lambda k: (load[k], k))
        load[ln] += m + w
        lanes[ln].append((p, m, w))
    out = []
    for ln in ("A", "B"):
        for p, m, w in lanes[ln]:
            if w:
                out.append(f"{ln} warm {p} {tree} {tag(p, 'warm')} {2 * m * 60}")
            out.append(f"{ln} timed {p} {tree} {tag(p, 'time')} {2 * m * 60}")
    return out, load


if __name__ == "__main__":
    tree = sys.argv[1]
    has_store = not tree.startswith("hpsnp")
    lines, load = plan(tree, has_store and os.environ.get("PREP_WARMED") != "1")
    print("\n".join(lines))
    print(
        f"# lane A ~{load['A']} min, lane B ~{load['B']} min of runs", file=sys.stderr
    )
