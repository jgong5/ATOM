"""summaries.py VIEWS GRADE GRADES791 GRADES1223 REALS1223: each roofline rerun's client summary beside its reals' mean.

One row a run: its requests, TTFT p90 (s), TPOT p90 (ms) and tok/s per GPU (one_real.py's `p90 TTFT`, `TPOT p90 ms`,
`throughput per GPU`), each beside the mean of the point's reals. A grade line holds the run's signed error against
that mean, error = 100 * (run - mean) / mean, so the run's value is mean * (1 + error / 100).
  VIEWS, GRADE  #791's views/ and grade/: the DPA4/DEPA2 reals' metrics (grade791.py's `real_metrics`, `real_paths`)
  GRADES791     aac_grade791.sh's grades.jsonl (its 1P1D/2P1D lines are skipped: those points run on 12-23)
  GRADES1223    aac_grade1223.sh's grades_c2.jsonl
  REALS1223     grade1223.py's print of the 12-23 reals' metrics (run with no POINT=SIM)
Host Python, stdlib only.
"""

import json
import sys
from pathlib import Path

from grade791 import METRICS, real_metrics, real_paths

ARMS = {"3d18e7b51": "old", "fb7ec3a15": "new", "c2old": "old", "c2new": "new"}


def lines(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def row(name: str, g: dict, reals: list) -> str:
    req = sum(r["requests"] for r in reals) / len(reals)
    cells = [f"{g['requests']} / {req:.0f}"]
    for key, metric in METRICS.items():
        mean = sum(r[metric] for r in reals) / len(reals)
        run = mean * (1 + g[key] / 100)
        fmt = ".3f" if key == "TTFT P90" else ".2f" if key == "TPOT P90" else ",.0f"
        cells.append(f"{run:{fmt}} / {mean:{fmt}}")
    return f"| {name} | " + " | ".join(cells) + " |"


def main(argv) -> int:
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    views, grade, g791, g1223, r1223 = argv
    known = real_metrics(Path(views))
    published = {
        f.stem: json.loads(f.read_text().splitlines()[0])
        for f in Path(grade).glob("*.jsonl")
    }
    print(
        "| Run (point, arm, draw) | requests run / reals | TTFT p90 s run / reals | TPOT p90 ms run / reals"
        " | tok/s per GPU run / reals |"
    )
    print("|---|--:|--:|--:|--:|")
    order = {"dpa4": 0, "depa2": 1}
    rows = [g for g in lines(g791) if g["point"].partition("_")[0] in order]
    rows.sort(
        key=lambda g: (
            order[g["point"].partition("_")[0]],
            int(g["point"].partition("_")[2]),
            ARMS[g["arm"]] == "new",
            g["rep"],
        )
    )
    for g in rows:
        reals = [
            known[p] for p in real_paths(g["point"], published[g["point"]]["reals"])
        ]
        print(row(f"{g['point']} {ARMS[g['arm']]} {g['rep']}", g, reals))
    by_point = {}
    for r in lines(r1223):
        by_point.setdefault(r["point"], []).append(
            {"requests": r["requests"], **{m: r[k] for k, m in METRICS.items()}}
        )
    for g in sorted(lines(g1223), key=lambda g: (g["point"], ARMS[g["arm"]] == "new")):
        print(row(f"12-23 {g['point']} {ARMS[g['arm']]} 1", g, by_point[g["point"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
