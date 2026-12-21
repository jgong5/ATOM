# SPDX-License-Identifier: MIT
"""A fresh real's JIT check (step 0.3's validity): each compile run.json
times (`jit_compiles`), placed against the client's profiling window, from
its first profiling request's send to its last's end, on the host's wall
clock, which both stamp.

    python3 valid.py RUN...

Prints per run the window, then each compile inside it or the count before
and after it; a compile inside the window voids the real. A run whose
run.json names `aiter_jit_builds`, the compiles its server ran or began once
it served, is marked as `validate` refuses it (`step_labels.refusal`): it is
not graded either. Stdlib only. The stall rule is
`python -m compass.tools.validate.stalls RUN`'s report.
"""

import json
import sys
from pathlib import Path


def window(run: Path) -> tuple[int, int]:
    starts, ends = [], []
    for text in (run / "artifacts/profile_export.jsonl").read_text().splitlines():
        m = json.loads(text).get("metadata", {})
        if m.get("benchmark_phase") == "profiling":
            starts.append(m["request_start_ns"])
            ends.append(m.get("request_end_ns") or m["request_start_ns"])
    return min(starts), max(ends)


def main(argv: list[str]) -> None:
    for name in argv:
        run = Path(name)
        lo, hi = window(run)
        held = json.loads((run / "run.json").read_text())
        compiles = held.get("jit_compiles") or []
        inside = [c for c in compiles if c["last_ns"] >= lo and c["first_ns"] <= hi]
        before = sum(c["last_ns"] < lo for c in compiles)
        print(
            f"{run}: window {(hi - lo) / 1e9:.0f} s; compiles {len(compiles)}: {before} before, "
            f"{len(inside)} inside, {len(compiles) - before - len(inside)} after"
        )
        if built := held.get("aiter_jit_builds"):
            print(f"  validate refuses: its server ran a JIT compile of {built} while it served")
        for c in inside:
            print(
                f"  inside: {c['compiler']} {c['name']} at {(c['first_ns'] - lo) / 1e9:.1f} s {c.get('artifact', '')[-60:]}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
