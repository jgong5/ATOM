"""tables1223.py GRADES.jsonl: the seven DeepSeek-V4.1 P/D points on #4925's 12-23 configuration, as Markdown.

GRADES holds aac_grade1223.sh's lines (one roofline run a point and arm: c2old, c2new). Each metric is the signed error
in % against the mean of the point's reals. Beside the two roofline arms, the 12-23 law arm as wuhuikx/LLM-Booster#823
publishes it (seed means; 2P2D the dashboard's -4.4%, never rerun here). Then the mean absolute error of 1P1D/2P1D.
Host Python, stdlib only.
"""

import json
import sys

KEYS = ("TTFT P90", "TPOT P90", "thr/GPU")
#: #823's 12-23 tables (law arm: IRSW4 plus the three corrections), TTFT p90 / TPOT p90 / tok/s per GPU.
LAW = {
    "c307": (-1.3, -1.5, 0.0),
    "c256": (1.2, 0.3, 0.1),
    "r240": (2.4, 0.5, -0.5),
    "w1c16": (5.8, -0.4, 0.0),
    "w1c64": (1.6, -1.5, -0.1),
    "p2c128": (3.1, -0.8, -0.2),
    "c600_2p2d": (-4.4, 0.6, -0.1),
}
NAMES = {
    "c307": "1P1D c307",
    "c256": "1P1D c256",
    "r240": "1P1D r240",
    "w1c16": "1P1D w1 c16",
    "w1c64": "1P1D w1 c64",
    "p2c128": "2P1D c128",
    "c600_2p2d": "2P2D c600, law arm only, no roofline run",
}


def main(argv) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    runs = {}
    with open(argv[0]) as f:
        for line in f:
            g = json.loads(line)
            runs.setdefault(g["point"], {})[g["arm"]] = g
    print("| Point | " + " | ".join(f"{k} law / old / new" for k in KEYS) + " |")
    print("|---|" + "--:|" * len(KEYS))
    mae = {k: {"law": [], "old": [], "new": []} for k in KEYS}
    for p, name in NAMES.items():
        old, new = runs.get(p, {}).get("c2old"), runs.get(p, {}).get("c2new")
        cells = []
        for i, k in enumerate(KEYS):
            o = f"{old[k]:+.1f}" if old else "-"
            n = f"{new[k]:+.1f}" if new else "-"
            cells.append(f"{LAW[p][i]:+.1f} / {o} / {n}")
            if p != "c600_2p2d" and old and new:
                mae[k]["law"].append(abs(LAW[p][i]))
                mae[k]["old"].append(abs(old[k]))
                mae[k]["new"].append(abs(new[k]))
        print(f"| {name} | " + " | ".join(cells) + " |")
    print()
    n = len(mae[KEYS[0]]["old"])
    avg = lambda v: f"{sum(v) / len(v):.1f}" if v else "-"
    print(
        "| Deployment (points) | "
        + " | ".join(f"{k} MAE law / old / new" for k in KEYS)
        + " |"
    )
    print("|---|" + "--:|" * len(KEYS))
    print(
        f"| 1P1D/2P1D ({n}) | "
        + " | ".join(
            f"{avg(mae[k]['law'])} / {avg(mae[k]['old'])} / {avg(mae[k]['new'])}"
            for k in KEYS
        )
        + " |"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
