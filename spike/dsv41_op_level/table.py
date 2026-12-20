# SPDX-License-Identifier: MIT
"""The go/no-go table (step 0.7) from `reprice.py`'s outputs.

    python3 table.py NAME=DIR/<real>.json...

NAME is the cell (c8, c128); each JSON one fresh real's re-pricing. Per cell,
stage and label, pooled over the cell's reals: steps, refused steps (the
real's, every stage), the roofline share of priced seconds, total error and
per-step p50 (p10, p90), and pass: no refused step, roofline share at most
5%, total and p50 error each within 5%. Per-step percentiles pool as the
reals' step-weighted mean. Stdlib only.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

GATE, ROOFLINE = 0.05, 0.05


def main(argv: list[str]) -> None:
    rows = defaultdict(list)
    for arg in argv:
        cell, path = arg.split("=", 1)
        r = json.loads(Path(path).read_text())
        refused = sum(b["steps"] for b in r["refused"].values())
        for key, g in r["gates"].items():
            stage, label = key.split()
            share = (r["methods_by_stage"].get(stage) or {}).get("roofline_share")
            if label == "draft":
                share = (r["methods"].get("draft") or {}).get("roofline_share")
            rows[cell, stage, label].append((g, refused, share))
    print(
        "| cell | stage | label | steps | refused | roofline share | total error | p50 (p10, p90) | pass |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for (cell, stage, label), held in sorted(rows.items()):
        steps = sum(g["steps"] for g, _, _ in held)
        real = sum(g["real_s"] for g, _, _ in held)
        priced = sum(g["priced_s"] for g, _, _ in held)
        total = priced / real - 1.0
        p = {
            k: sum(g[f"step_{k}"] * g["steps"] for g, _, _ in held) / steps
            for k in ("p10", "p50", "p90")
        }
        refused = sum(r for _, r, _ in held)
        shares = [s for _, _, s in held if s is not None]
        share = sum(shares) / len(shares) if shares else None
        ok = (
            refused == 0
            and share is not None
            and share <= ROOFLINE
            and abs(total) <= GATE
            and abs(p["p50"]) <= GATE
        )
        print(
            f"| {cell} | {stage} | {label} | {steps} | {refused} | "
            + (f"{share:.1%}" if share is not None else "-")
            + f" | {total:+.1%} | {p['p50']:+.1%} ({p['p10']:+.1%}, {p['p90']:+.1%}) | {'yes' if ok else 'no'} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
