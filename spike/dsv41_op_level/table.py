# SPDX-License-Identifier: MIT
"""The go/no-go table (step 0.7) from `reprice.py`'s outputs.

    python3 table.py NAME=DIR/<real>.json...

NAME is the cell (c8, c128); each JSON one fresh real's re-pricing. Per cell,
stage and label, pooled over the cell's reals: steps, refused steps (the
real's, every stage), the roofline share of priced seconds, total error and
per-step p50 (p10, p90), and pass: no refused step, roofline share at most
5%, total and p50 error each within 5%. The percentiles are taken over the
reals' steps together and the roofline share over their summed seconds.
Then, per cell and stage, the target op kinds with the largest share of the
real seconds (each JSON's `terms`, `on_totals`), the mean over the cell's
reals, `TOP` of them. Stdlib only.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

GATE, ROOFLINE = 0.05, 0.05
TOP = 5


def percentile(values: list[float], q: float) -> float:
    """numpy's default (linear) percentile of `values` at `q` in [0, 1]."""
    v = sorted(values)
    at = q * (len(v) - 1)
    lo = int(at)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (at - lo)


def main(argv: list[str]) -> None:
    rows, kinds = defaultdict(list), defaultdict(list)
    for arg in argv:
        cell, path = arg.split("=", 1)
        r = json.loads(Path(path).read_text())
        for stage, held in r["terms"].items():
            kinds[cell, stage].append({k: v["on_totals"] for k, v in held.items()})
        refused = sum(b["steps"] for b in r["refused"].values())
        for key, g in r["gates"].items():
            stage, label = key.split()
            rows[cell, stage, label].append((g, refused))
    print(
        "| cell | stage | label | steps | refused | roofline share | total error | p50 (p10, p90) | pass |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for (cell, stage, label), held in sorted(rows.items()):
        gates = [g for g, _ in held]
        errors = [e for g in gates for e in g["errors"]]
        total = sum(g["priced_s"] for g in gates) / sum(g["real_s"] for g in gates) - 1
        p10, p50, p90 = (percentile(errors, q) for q in (0.1, 0.5, 0.9))
        refused = sum(r for _, r in held)
        roofline = sum(g["methods"]["roofline_s"] for g in gates)
        priced = roofline + sum(g["methods"]["price_list_s"] for g in gates)
        share = roofline / priced if priced else None
        ok = (
            refused == 0
            and share is not None
            and share <= ROOFLINE
            and abs(total) <= GATE
            and abs(p50) <= GATE
        )
        print(
            f"| {cell} | {stage} | {label} | {len(errors)} | {refused} | "
            + (f"{share:.1%}" if share is not None else "-")
            + f" | {total:+.1%} | {p50:+.1%} ({p10:+.1%}, {p90:+.1%}) | {'yes' if ok else 'no'} |"
        )
    print("\n| cell | stage | target op kind | share of real seconds |")
    print("|---|---|---|---|")
    for (cell, stage), held in sorted(kinds.items()):
        mean = {k: sum(h.get(k, 0.0) for h in held) / len(held) for k in set().union(*held)}
        for kind in sorted(mean, key=mean.get, reverse=True)[:TOP]:
            print(f"| {cell} | {stage} | `{kind}` | {mean[kind]:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
