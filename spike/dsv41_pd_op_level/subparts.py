# SPDX-License-Identifier: MIT
"""subparts.py PART M E OUT: a prefill part (parts.py plan's) sampled into M small records of about E steps each,
OUT/<part>_s<j>, so a measure-ops unit's round 1 publishes in well under an hour: its steps sorted by their most
tokens on a rank, M * E of them taken evenly spaced over that order, and record j holding every M-th of those from
the j-th, so each record spans the part's whole token range and the first records of a queue cover it before the
later ones densify it. Stdlib only; prints each record's steps and token span."""

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parts import ranks, write


def main(part, m, e, out):
    lines = ranks(part)
    tokens = defaultdict(int)
    for held in lines.values():
        for line in held:
            rows = line.get("rows")
            if not line["is_dummy_run"] and rows and not all(r[2] for r in rows):
                tokens[line["step"]] = max(
                    tokens[line["step"]], sum(r[0] for r in rows)
                )
    order = sorted(tokens, key=lambda s: (tokens[s], s))
    total = min(len(order), m * e)
    picks = [order[k * len(order) // total] for k in range(total)]
    for j in range(m):
        steps = set(picks[j::m])
        if not steps:
            continue
        n = write(part, out / f"{part.name}_s{j}", lines, steps)
        span = sorted(tokens[s] for s in steps)
        print(
            f"{out / f'{part.name}_s{j}'}: {len(steps)} steps, {n} rank lines, tokens {span[0]} to {span[-1]}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
