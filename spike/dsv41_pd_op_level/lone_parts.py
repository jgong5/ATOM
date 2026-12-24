# SPDX-License-Identifier: MIT
"""lone_parts.py RECORD LO HI K OUT: a prefill part's lone single-row steps whose MoE routes LO to HI rows, cut into K
records OUT/<part>_lone<j>, for `measure ops --plan --reach` units at P's live prefill reach.

A lone step: one DP rank runs a single prefill row while every other rank runs a dummy forward, as the 0-512 token
band's steps mostly are on P; its G, the rows its group's MoE routes (``moe_rows``), is that row's tokens. The steps
are sorted by G and record j takes every K-th from the j-th, so each record spans the range. Stdlib only; prints each
record's steps and G span.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parts import ranks, write


def lone(lines: dict) -> dict[int, int]:
    """Each lone single-row prefill step's G."""
    by = {}
    for held in lines.values():
        for line in held:
            by.setdefault(line["step"], []).append(line)
    found = {}
    for step, held in by.items():
        busy = [line for line in held if not line["is_dummy_run"]]
        if len(busy) != 1 or len(busy) == len(held):
            continue
        rows = busy[0].get("rows") or []
        if len(rows) == 1 and not rows[0][2] and busy[0].get("moe_rows"):
            found[step] = busy[0]["moe_rows"]
    return found


def main(part, lo, hi, k, out):
    lines = ranks(part)
    steps = {s: g for s, g in lone(lines).items() if lo <= g <= hi}
    order = sorted(steps, key=lambda s: (steps[s], s))
    for j in range(k):
        picked = set(order[j::k])
        if not picked:
            continue
        into = out / f"{part.parent.name}_lone{j}"
        n = write(part, into, lines, picked)
        span = sorted(steps[s] for s in picked)
        print(f"{into}: {len(picked)} steps, {n} rank lines, G {span[0]} to {span[-1]}")


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        Path(sys.argv[5]),
    )
