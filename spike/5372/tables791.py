"""tables791.py GRADE GRADES.jsonl...: #5372's per-point table of wuhuikx/LLM-Booster#791's DeepSeek-V4.1 points.

GRADE is #791's grade/ (its published rows); each GRADES.jsonl holds aac_grade791.sh's lines (a rerun's grade, its arm
and repeat). Per point and metric (TTFT P90, TPOT P90, thr/GPU: signed % against the mean of the point's reals) it
prints #791's published error, the old arm's reruns (3d18e7b51) and the new arm's (fb7ec3a15): one rerun as its value,
several as their mean and range. Then each deployment's mean absolute error, old (published) and new (the reruns'
means). Host Python, stdlib only.
"""

import json
import sys
from pathlib import Path

OLD, NEW = "3d18e7b51", "fb7ec3a15"
KEYS = ("TTFT P90", "TPOT P90", "thr/GPU")
MODELS = {"dpa4": "DPA4", "depa2": "DEPA2"}
ORDER = ["dpa4", "depa2"]


def point_key(p: str):
    cell, _, tail = p.partition("_")
    digits = "".join(ch for ch in tail if ch.isdigit())
    return ORDER.index(cell), int(digits or 0), tail


def cell(vals) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:+.1f}"
    m = sum(vals) / len(vals)
    return f"{m:+.1f} [{min(vals):+.1f}, {max(vals):+.1f}]"


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    grade = Path(argv[0])
    published = {
        f.stem: json.loads(f.read_text().splitlines()[0]) for f in grade.glob("*.jsonl")
    }
    runs = {}
    for path in argv[1:]:
        for line in Path(path).read_text().splitlines():
            g = json.loads(line)
            if g["point"].partition("_")[0] not in MODELS:  # 1P1D/2P1D: tables1223.py
                continue
            runs.setdefault(g["point"], {}).setdefault(g["arm"], {})[g["rep"]] = g
    points = sorted(runs, key=point_key)
    print(
        "| Point | "
        + " | ".join(f"{k} pub / old / new" for k in KEYS)
        + " | Reruns old, new |"
    )
    print("|---|" + "--:|" * len(KEYS) + "--:|")
    mae = {}
    for p in points:
        old = list(runs[p].get(OLD, {}).values())
        new = list(runs[p].get(NEW, {}).values())
        row = []
        for k in KEYS:
            pub = published[p][k]
            row.append(
                f"{pub:+.1f} / {cell([g[k] for g in old])} / {cell([g[k] for g in new])}"
            )
            model = p.partition("_")[0]
            if new:
                m = mae.setdefault((model, k), {"pub": [], "old": [], "new": []})
                m["pub"].append(abs(pub))
                m["new"].append(abs(sum(g[k] for g in new) / len(new)))
                if old:
                    m["old"].append(abs(sum(g[k] for g in old) / len(old)))
        print(f"| {p} | " + " | ".join(row) + f" | {len(old)}, {len(new)} |")
    print()
    print(
        "| Deployment (points) | "
        + " | ".join(f"{k} MAE pub / old / new" for k in KEYS)
        + " |"
    )
    print("|---|" + "--:|" * len(KEYS))
    for model in ORDER:
        if (model, KEYS[0]) not in mae:
            continue
        cells = []
        for k in KEYS:
            m = mae[(model, k)]
            avg = lambda v: f"{sum(v) / len(v):.1f}" if v else "-"
            cells.append(f"{avg(m['pub'])} / {avg(m['old'])} / {avg(m['new'])}")
        n = len(mae[(model, KEYS[0])]["new"])
        print(f"| {MODELS[model]} ({n}) | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
