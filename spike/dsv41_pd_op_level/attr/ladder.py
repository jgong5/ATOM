"""ladder.py GATHER_POINTS STEP=ROOT/LIST...: Table 1, P side, as a ladder of fixes per real: each step's list (a
re-pricing's <list>_<cell>/<real>.json and .steps.jsonl under ROOT) graded at 5 % on total, p50 and roofline share,
with its move from the step before in points; a step named `+gather` takes the step before's per-step prices plus
the Engram UVA gather's cold time at the priced rank's tokens (lever (m)'s points, piecewise linear in T, the first
segment's line below them, never below 0), its roofline share the step before's over the larger price. Stdlib only.
"""

import bisect
import json
import statistics
import sys
from pathlib import Path

REALS = ("c8_r1", "c8_r2", "c128_r1", "c128_r2")


def gather_at(points):
    xs, ys = points["T"], [ns * 1e-9 for ns in points["cold_ns"]]

    def at(t):
        if t <= 0:
            return 0.0
        j = min(max(bisect.bisect_left(xs, t), 1), len(xs) - 1)
        return max(
            0.0, ys[j - 1] + (ys[j] - ys[j - 1]) * (t - xs[j - 1]) / (xs[j] - xs[j - 1])
        )

    return at


def graded(root, lst, real):
    cell = real.split("_")[0]
    g = json.load(open(Path(root) / f"{lst}_{cell}" / f"{real}.json"))["gates"][
        "prefill target"
    ]
    return g["total_error"], g["step_p50"], g["methods"]["roofline_share"]


def with_gather(root, lst, real, at, share):
    cell = real.split("_")[0]
    rows = [
        json.loads(x)
        for x in open(Path(root) / f"{lst}_{cell}" / f"{real}.steps.jsonl")
    ]
    real_s = sum(r["real"] for r in rows)
    priced = [r["priced"] + at(r["tokens"]) for r in rows]
    total = sum(priced) / real_s - 1
    p50 = statistics.median(p / r["real"] - 1 for p, r in zip(priced, rows))
    roof = share * sum(r["priced"] for r in rows) / sum(priced)
    return total, p50, roof


def main(points, steps):
    at = gather_at(json.load(open(points)))
    ok = lambda x: "pass" if abs(x) <= 0.05 else "fail"
    print(
        "| real | step | total | p50 | roofline share | moves (total, p50) | pass total / p50 / share |"
    )
    print("|---|---|---|---|---|---|---|")
    for real in REALS:
        last = None
        for spec in steps:
            name, root_list = spec.split("=", 1)
            if name.startswith("+gather"):
                root, lst = root_list.rsplit("/", 1)
                got = with_gather(root, lst, real, at, last[2])
            else:
                root, lst = root_list.rsplit("/", 1)
                try:
                    got = graded(root, lst, real)
                except OSError:
                    print(f"| {real} | {name} | missing | | | | |")
                    continue
            move = (
                ""
                if last is None
                else f"{100 * (got[0] - last[0]):+.1f}, {100 * (got[1] - last[1]):+.1f}"
            )
            print(
                f"| {real} | {name} | {got[0]:+.2%} | {got[1]:+.1%} | {got[2]:.2%} | {move} | "
                f"{ok(got[0])} / {ok(got[1])} / {ok(got[2])} |"
            )
            if not name.startswith("("):
                last = got


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
