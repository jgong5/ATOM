#!/usr/bin/env python3
"""table.py SCORE: #5228's table, from spike/score.py's output SCORE over the arm (b) refit's runs (spike/run.sh arm b at
inputs whose laws hold the additive refit, spike/laws.sh with HOSTS_FROM): per cell and point the signed errors (TTFT
p90 / TPOT p90 / tok/s per GPU, % of the graded reals' mean) of #4923's arms (a) and (b) (spike/arms4923.tsv, #5034's
table) beside the refit's first run (b1), then the mean absolute error per arm over the points, per cell and in all.
"""

import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("a", "b", "refit")


def rows(path: Path, keep, at: int) -> dict:
    """(cell, point) -> the three errors from column `at` on, of the lines `keep` takes."""
    out = {}
    for line in path.read_text().splitlines():
        f = line.split("\t")
        if not line.startswith("#") and len(f) >= at + 3 and keep(f):
            out[(f[0], f[1])] = [float(x) for x in f[at : at + 3]]
    return out


def main(argv):
    given = {a: rows(HERE / "arms4923.tsv", lambda f, a=a: f[2] == a, 4) for a in "ab"}
    given["refit"] = rows(Path(argv[0]), lambda f: f[2].endswith("_b1"), 3)
    print(
        "| cell | point | (a) max | (b) additive | (b) refit |\n|---|---|---|---|---|"
    )
    for cell, point in given["a"]:
        e = [
            (
                "/".join(f"{x:+.2f}" for x in given[a][(cell, point)])
                if (cell, point) in given[a]
                else "-"
            )
            for a in ARMS
        ]
        print(f"| {cell} | {point} | " + " | ".join(e) + " |")
    print("\n| cell (points) | (a) max | (b) additive | (b) refit |\n|---|---|---|---|")
    cells = list(dict.fromkeys(c for c, _ in given["a"]))
    for cell in [*cells, None]:
        keys = [k for k in given["a"] if cell in (None, k[0])]
        mae = [
            (
                "/".join(
                    f"{statistics.mean(abs(given[a][k][i]) for k in keys):.1f}"
                    for i in range(3)
                )
                if all(k in given[a] for k in keys)
                else "-"
            )
            for a in ARMS
        ]
        print(f"| {cell or 'all'} ({len(keys)}) | " + " | ".join(mae) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
