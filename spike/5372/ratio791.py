"""ratio791.py REAL_STEPS SIM_STEPS: a deployment's decode steps, the step roofline's price over the measured time.

REAL_STEPS is a real record's steps/ (dp<r>.jsonl), SIM_STEPS a simulated run's at the same deployment (dp<r>.jsonl and
dp<r>.cost.jsonl). `validate.bound` refuses a data-parallel record's decode steps (its drafter's MoE needs the group's
batch, which a real step line does not state), so decode is compared by batch instead: per decode-only, non-dummy step
of N rows on a rank, the measured target time (`d_target_ns`, plus `d_draft_kv_ns`, as `validate.bound` compares it)
and the simulated target price (`device_s`); per N, the ratio of the two medians; then those ratios' median and range
over the N both sides hold, each N weighted by its real steps. Prints one JSON line. Host Python, stdlib only.
"""

import json
import statistics
import sys
from pathlib import Path


def decode_rows(line: dict):
    rows = line.get("rows") or []
    if line.get("is_dummy_run") or not rows or not all(r[2] for r in rows):
        return None
    return len(rows)


def real(steps: Path) -> dict:
    out = {}
    for f in sorted(steps.glob("dp*.jsonl")):
        if f.name.count(".") != 1:
            continue
        for text in f.open():
            line = json.loads(text)
            n = decode_rows(line)
            if n and line.get("d_target_ns"):
                out.setdefault(n, []).append(
                    (line["d_target_ns"] + line.get("d_draft_kv_ns", 0)) / 1e9
                )
    return out


def sim(steps: Path) -> dict:
    out = {}
    for f in sorted(steps.glob("dp*.jsonl")):
        if f.name.count(".") != 1:
            continue
        rows = {}
        for text in f.open():
            line = json.loads(text)
            n = decode_rows(line)
            if n:
                rows[line["step"]] = n
        cost = f.with_name(f.stem + ".cost.jsonl")
        for text in cost.open():
            if '"step"' not in text[:12]:
                continue
            c = json.loads(text)
            n = rows.get(c["step"])
            if n and c.get("device_s") and not c.get("refused"):
                out.setdefault(n, []).append(c["device_s"])
    return out


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    r, s = real(Path(argv[0])), sim(Path(argv[1]))
    common = sorted(set(r) & set(s))
    ratios = []
    for n in common:
        ratios += [statistics.median(s[n]) / statistics.median(r[n])] * len(r[n])
    print(
        json.dumps(
            {
                "real": argv[0],
                "sim": argv[1],
                "batches": len(common),
                "real_steps": sum(len(r[n]) for n in common),
                "sim_steps": sum(len(s[n]) for n in common),
                "priced_over_measured": (
                    {
                        "min": min(ratios),
                        "median": statistics.median(ratios),
                        "max": max(ratios),
                    }
                    if ratios
                    else None
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
