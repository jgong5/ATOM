# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4809, never lands: the table of `run_4809.sh`'s records in OUT.

    python spike/summary_4809.py OUT

One row a case: its first pass's outcome, wall seconds, peak process count and
peak RSS, and the second pass's outcome and wall seconds. Below it, per failed
case, its crash line and the end of its report; then, for each log under the
pass's pytest temp dir, the first traceback's innermost frame and exception.
"""

import json
import re
import sys
from pathlib import Path

FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (\S+)')


def records(out: Path, name: str) -> dict:
    path = out / f"{name}.jsonl"
    if not path.exists():
        return {}
    return {r["nodeid"]: r for r in map(json.loads, path.read_text().splitlines())}


def first_traceback(text: str):
    """The innermost frame and the exception line of the first traceback."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Traceback (most recent call last)"):
            frame = None
            for rest in lines[i + 1 :]:
                m = FRAME.match(rest)
                if m:
                    frame = m.groups()
                elif rest and not rest.startswith(" "):
                    return frame, rest.strip()
            return frame, "(traceback not closed)"
    return None


def main(out: Path) -> None:
    rows = []
    for one, two in (("single1", "single2"), ("pd1", "pd2")):
        first, second = records(out, one), records(out, two)
        for nodeid, r in first.items():
            again = second.get(nodeid, {})
            rows.append((nodeid, r, again))
    print("| case | pass 1 | wall s | peak procs | peak RSS GiB | pass 2 | wall s |")
    print("|---|---|---|---|---|---|---|")
    for nodeid, r, again in rows:
        print(
            f"| {nodeid} | {r['outcome']} | {r['wall_s']} | {r['peak_procs']} "
            f"| {r['peak_rss_mib'] / 1024:.1f} | {again.get('outcome', '-')} "
            f"| {again.get('wall_s', '-')} |"
        )
    for nodeid, r, again in rows:
        for label, rec in (("pass 1", r), ("pass 2", again)):
            if rec.get("outcome") == "failed":
                print(f"\n=== {nodeid} ({label}): {rec['crash']}")
                print("\n".join(rec["tail"].splitlines()[-40:]))
    for bt in sorted(out.glob("bt_*")):
        print(f"\n=== first tracebacks under {bt.name}")
        for log in sorted(bt.rglob("*.log")):
            found = first_traceback(log.read_text(errors="replace"))
            if found:
                frame, exc = found
                where = f"{frame[0]}:{frame[1]} in {frame[2]}" if frame else "?"
                print(f"{log.relative_to(bt)}: {where}: {exc[:300]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
