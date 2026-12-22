"""table.py S: S1's result table from the per-point searches under S/points/<arm>-s<seed>/ (search.sh), each one
`compass advice` over one arm and one seed, read from its results.json without simulating again: per arm, each
metric's mean over its seeds, then each seed's value, and each seed's SLO mark. Markdown on stdout, the rows as
JSON in S/table.json."""

import json
import re
import statistics
import sys
from pathlib import Path

METRICS = ("throughput per GPU", "p90 interactivity", "p90 TTFT", "p90 E2E latency")
S = Path(sys.argv[1])
arms: dict = {}
for f in sorted(S.glob("points/*-s*/results.json")):
    arm, seed = re.fullmatch(r"(.+)-s(\d+)", f.parent.name).groups()
    (row,) = json.loads(f.read_text())["rows"]
    arms.setdefault(arm, {})[int(seed)] = row
rows = []
print(
    "| arm | " + " | ".join(f"{m} mean (each seed)" for m in METRICS) + " | SLO marks |"
)
print("|---|" + "---|" * (len(METRICS) + 1))
for arm, seeds in arms.items():
    cells, out = [], {"arm": arm, "seeds": {}}
    for m in METRICS:
        vals = {s: r.get(m) for s, r in sorted(seeds.items())}
        got = [v for v in vals.values() if v is not None]
        mean = statistics.fmean(got) if got else None
        out[m] = {"mean": mean, "seeds": vals}
        each = ", ".join("-" if v is None else f"{v:.4g}" for v in vals.values())
        cells.append(f"{'-' if mean is None else f'{mean:.4g}'} ({each})")
    marks = ", ".join(
        f"s{s} {r.get('slo_mark') or '-'}" for s, r in sorted(seeds.items())
    )
    out["slo_marks"] = {s: r.get("slo_mark") for s, r in seeds.items()}
    rows.append(out)
    print(f"| {arm} | " + " | ".join(cells) + f" | {marks} |")
(S / "table.json").write_text(json.dumps(rows, indent=1) + "\n")
