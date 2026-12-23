"""model_row.py GRADE GRADES791 GRADES1223: the DeepSeek-V4.1 row over the 20 roofline points, old and new.

The 14 DPA4/DEPA2 points (aac_grade791.sh's lines; GRADE, #791's grade/, gives its published rows) and the six
1P1D/2P1D points on the 12-23 configuration (aac_grade1223.sh's lines). A point's value is the mean of its draws. Per
metric, the mean absolute signed error over the 20 points, then the points with all three within 10%. The old arm is
also shown with #791's published DPA4/DEPA2 rows in place of the reruns. 2P2D has no roofline run here and is not in it.
Host Python, stdlib only.
"""

import json
import sys
from pathlib import Path

KEYS = ("TTFT P90", "TPOT P90", "thr/GPU")
OLD = {"3d18e7b51", "c2old"}


def main(argv) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    grade, g791, g1223 = argv
    draws = {}
    for path in (g791, g1223):
        for line in Path(path).read_text().splitlines():
            g = json.loads(line)
            if g["point"].startswith("cellb_"):  # the 1P1D/2P1D points run on 12-23
                continue
            arm = "old" if g["arm"] in OLD else "new"
            draws.setdefault(g["point"], {}).setdefault(arm, []).append(g)
    published = {
        f.stem: json.loads(f.read_text().splitlines()[0])
        for f in Path(grade).glob("*.jsonl")
    }
    cols = {"old": {}, "new": {}, "old, #791's rows": {}}
    for p, arms in draws.items():
        for arm in ("old", "new"):
            cols[arm][p] = {
                k: sum(g[k] for g in arms[arm]) / len(arms[arm]) for k in KEYS
            }
        cols["old, #791's rows"][p] = (
            {k: published[p][k] for k in KEYS} if p in published else cols["old"][p]
        )
    print(
        "| DeepSeek-V4.1 (points) | TTFT P90 MAE | TPOT P90 MAE | thr/GPU MAE | All three within 10% |"
    )
    print("|---|--:|--:|--:|--:|")
    for name, col in cols.items():
        n = len(col)
        mae = [sum(abs(v[k]) for v in col.values()) / n for k in KEYS]
        within = sum(all(abs(v[k]) <= 10 for k in KEYS) for v in col.values())
        print(
            f"| {name} ({n}) | "
            + " | ".join(f"{m:.1f}" for m in mae)
            + f" | {within} of {n} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
