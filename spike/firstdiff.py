#!/usr/bin/env python3
"""firstdiff.py A B: where two of spike/run.sh's runs of one point first part. For each engine cost table
(dp<r>.cost.jsonl), step record (steps/dp<r>.jsonl) and frontend station trace (station.trace, under
COMPASS_STATION_TRACE=1) both runs' sim/ hold, at the same path, its first line that differs: its number and, for a JSON
line, its step, each run's t_s and the keys whose values differ, each with both values (200 characters at most);
otherwise both lines. Request ids (chatcmpl-<hex>), which each run draws at random, are masked before comparing.
Prints "same" for a file that does not differ. Stdlib only.
"""
import json
import re
import sys
from pathlib import Path


def masked(line: str) -> str:
    return re.sub(r"chatcmpl-[0-9a-f]+", "chatcmpl-*", line)


def first_diff(a: Path, b: Path) -> str:
    n = 0
    with a.open() as fa, b.open() as fb:
        for n, (la, lb) in enumerate(zip(map(masked, fa), map(masked, fb)), 1):
            if la != lb:
                break
        else:
            return "same" if fa.read() == fb.read() else f"one ends first, after line {n}"
    try:
        ja, jb = json.loads(la), json.loads(lb)
    except ValueError:
        return f"line {n}:\n  A {la.rstrip()[:400]}\n  B {lb.rstrip()[:400]}"
    keys = sorted(k for k in ja.keys() | jb.keys() if ja.get(k) != jb.get(k))
    vals = "".join(f"\n  {k}: A {str(ja.get(k))[:200]} B {str(jb.get(k))[:200]}" for k in keys)
    return f"line {n}: step {ja.get('step')}, t_s A {ja.get('t_s')!r} B {jb.get('t_s')!r}, differ: {', '.join(keys)}{vals}"


def main(argv):
    a, b = Path(argv[0]) / "sim", Path(argv[1]) / "sim"
    files = sorted({*a.rglob("*.cost.jsonl"), *a.glob("steps/dp*.jsonl"), *a.rglob("station.trace")})
    for f in files:
        rel = f.relative_to(a)
        print(f"{rel}: " + (first_diff(f, b / rel) if (b / rel).is_file() else "not in B"))
    return 0 if files else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
