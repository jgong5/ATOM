# SPDX-License-Identifier: MIT
"""Median device time of the target's forward (`d_target_ns`) per decode rung
and prefill token band, compared across records: step 0.7's reuse verdict
(old reals against the tip's) and #3667's ratio (a `--level 3` real over a
`--level 0` record).

    python3 dtarget.py A=RECORD[,RECORD...] B=RECORD[,RECORD...]

Each side pools the rank lines of its records that ran a forward: a decode
line (every row decoding) at its rung, any other at its query tokens' band,
the power of two at or above them. Prints per band each side's steps and
median in ms, and A's median over B's less one. Stdlib only.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def band(line: dict) -> str:
    rows = line["rows"]
    if all(r[2] for r in rows):
        return f"decode rung {line.get('rung') or len(rows)}"
    tokens = sum(r[0] for r in rows)
    return f"prefill <= {1 << max(0, tokens - 1).bit_length()}"


def side(records: list[str]) -> dict:
    held = defaultdict(list)
    for record in records:
        for path in sorted(Path(record, "steps").glob("dp*[0-9].jsonl")):
            for text in path.read_text().splitlines():
                line = json.loads(text)
                if (
                    not line["is_dummy_run"]
                    and line.get("rows")
                    and line.get("d_target_ns")
                ):
                    held[band(line)].append(line["d_target_ns"] / 1e6)
    return held


def order(name: str) -> tuple:
    kind, *_, n = name.split()
    return kind != "decode", int(n)


def main(argv: list[str]) -> None:
    sides = {}
    for arg in argv:
        name, records = arg.split("=", 1)
        sides[name] = side(records.split(","))
    (a, ha), (b, hb) = sides.items()
    print(
        f"band | {a} steps | {a} median ms | {b} steps | {b} median ms | {a} over {b} - 1"
    )
    for key in sorted(set(ha) | set(hb), key=order):
        ma = statistics.median(ha[key]) if ha.get(key) else None
        mb = statistics.median(hb[key]) if hb.get(key) else None
        ratio = f"{ma / mb - 1:+.1%}" if ma and mb else "-"
        fa, fb = (f"{m:.3f}" if m else "-" for m in (ma, mb))
        print(
            f"{key} | {len(ha.get(key, []))} | {fa} | {len(hb.get(key, []))} | {fb} | {ratio}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
