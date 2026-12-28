# SPDX-License-Identifier: MIT
"""End-to-end figures of one cell at p90 (steps 0.6 and 0.8), from aiperf's
exports, beside `python -m compass.tools.validate CELL`, which grades them:
its verdict reads the distance to each real (`validate.runs._grade`), so none
is given here, but for c128's 1800 s TTFT p90 (`--scatter`).

    python3 grade.py RUN... [--window 150] [--scatter SECONDS]

Each RUN is a run directory of one cell, with its client's
``artifacts/profile_export_aiperf.json``: a real (named real*, a
`compass record` --out; give only those `valid.py` finds valid), or a
simulated run (a `compass run` --out). Per metric: TTFT p90 and TPOT
p90 (aiperf's time_to_first_token and inter_token_latency, p90), request and
output token throughput (avg); each real's value, their mean and spread
(max over min less one), and each simulated run's error against the reals'
mean. Then TTFT p90 per window of the profiling phase,
from its first request's send, and where the client first starts a
session past the trace's last (session_num at or past the trace count).

With ``--scatter SECONDS``, c128's 1800 s TTFT p90 by the owner's ruling on
#5075 (2026-12-28, (a) with a bound on the scatter): each run's TTFT p90 over
the requests it sends in its first SECONDS of profiling, the reals the 1800 s
runs and the 3600 s runs read over that one window, every simulation of the
round given; it passes when the simulations' mean lies within `TARGET` of the
reals' mean and each simulation lies between the lowest real less `TARGET`
and the highest real plus `TARGET` (`scatter_bound`). Every other figure is
graded run by run, as `validate.runs._grade` does. Stdlib only.
"""

import json
import sys
from pathlib import Path

#: The end-to-end target, `validate.runs.TARGET`.
TARGET = 0.10
METRICS = {
    "TTFT p90 (ms)": ("time_to_first_token", "p90"),
    "TPOT p90 (ms)": ("inter_token_latency", "p90"),
    "request throughput (req/s)": ("request_throughput", "avg"),
    "output token throughput (tok/s)": ("output_token_throughput", "avg"),
}


def metrics(run: Path) -> dict:
    export = json.loads((run / "artifacts/profile_export_aiperf.json").read_text())
    return {name: export[k][stat] for name, (k, stat) in METRICS.items()}


def p90(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, round(0.9 * (len(v) - 1)))]


def scatter_bound(reals: list[float], sims: list[float], target=TARGET) -> dict:
    """The owner's ruling on #5075's c128 1800 s TTFT p90: pass where the mean
    of `sims` lies within `target` of the mean of `reals`, and each of `sims`
    between the lowest real less `target` and the highest real plus `target`,
    so a high run and a low run cannot cancel in the mean."""
    mean = sum(sims) / len(sims) / (sum(reals) / len(reals)) - 1.0
    band = min(reals) * (1.0 - target), max(reals) * (1.0 + target)
    outside = [s for s in sims if not band[0] <= s <= band[1]]
    passes = abs(mean) <= target and not outside
    verdict = "pass" if passes else "fail"
    return {"mean_error": mean, "band": band, "outside": outside, "verdict": verdict}


def ttft_p90_within(run: Path, seconds: float) -> float | None:
    """`run`'s TTFT p90 over the profiling requests it sends in its first
    `seconds`, from its first request's send."""
    rows = []
    for text in (run / "artifacts/profile_export.jsonl").read_text().splitlines():
        r = json.loads(text)
        m, x = r.get("metadata", {}), r.get("metrics", {})
        if m.get("benchmark_phase") == "profiling" and "time_to_first_token" in x:
            rows.append((m["request_start_ns"], x["time_to_first_token"]["value"]))
    if not rows:
        return None
    t0 = min(start for start, _ in rows)
    return p90([v for start, v in rows if (start - t0) / 1e9 < seconds])


def windows(run: Path, width: float, traces: int) -> tuple[list, float | None]:
    rows = []
    for text in (run / "artifacts/profile_export.jsonl").read_text().splitlines():
        r = json.loads(text)
        m, x = r.get("metadata", {}), r.get("metrics", {})
        if m.get("benchmark_phase") == "profiling" and "time_to_first_token" in x:
            rows.append(
                (
                    m["request_start_ns"],
                    x["time_to_first_token"]["value"],
                    m.get("session_num"),
                )
            )
    if not rows:
        return [], None
    t0 = min(r[0] for r in rows)
    bins = {}
    for start, ttft, _ in rows:
        bins.setdefault(int((start - t0) / 1e9 // width), []).append(ttft)
    wrapped = [(s - t0) / 1e9 for s, _, n in rows if n is not None and n >= traces]
    return [(k * width, len(v), p90(v)) for k, v in sorted(bins.items())], min(
        wrapped, default=None
    )


def main(argv: list[str]) -> None:
    width, scatter = 150.0, None
    if "--window" in argv:
        at = argv.index("--window")
        width, argv = float(argv[at + 1]), argv[:at] + argv[at + 2 :]
    if "--scatter" in argv:
        at = argv.index("--scatter")
        scatter, argv = float(argv[at + 1]), argv[:at] + argv[at + 2 :]
    runs = [Path(a) for a in argv]
    reals = [d for d in runs if d.name.startswith("real")]
    sims = [d for d in runs if d not in reals]
    if not reals:
        raise SystemExit("no real*/ run given")
    if scatter is not None:
        read = {d.name: ttft_p90_within(d, scatter) for d in runs}
        got = scatter_bound([read[d.name] for d in reals], [read[d.name] for d in sims])
        lo, hi = got["band"]
        print(
            f"TTFT p90 (ms) over the first {scatter:.0f} s: "
            + ", ".join(f"{k} {v:.0f}" for k, v in read.items())
        )
        print(
            f"scatter bound: simulations' mean {got['mean_error']:+.1%} against the reals', "
            f"band {lo:.0f} to {hi:.0f} ms, outside {got['outside']}: {got['verdict']}"
        )
        return
    workload = json.loads((reals[0] / "artifacts/workload.json").read_text())
    traces = len(workload["traces_sha256"])
    got = {d.name: metrics(d) for d in runs}
    print(
        f"cell {reals[0].parent}: reals {[d.name for d in reals]}, simulated {[d.name for d in sims]}"
    )
    print(
        "metric | "
        + " | ".join(d.name for d in reals)
        + " | real mean | real spread | "
        + " | ".join(f"{d.name} (error against the mean)" for d in sims)
    )
    for name in METRICS:
        values = [got[d.name][name] for d in reals]
        mean = sum(values) / len(values)
        spread = max(values) / min(values) - 1.0
        cols = [f"{v:.4g}" for v in values] + [f"{mean:.4g}", f"{spread:.1%}"]
        for d in sims:
            e = got[d.name][name] / mean - 1.0
            cols.append(f"{got[d.name][name]:.4g} ({e:+.1%})")
        print(f"{name} | " + " | ".join(cols))
    for d in runs:
        bins, wrap = windows(d, width, traces)
        text = ", ".join(f"{t:.0f}s:{p:.0f}({n})" for t, n, p in bins if p is not None)
        where = (
            f"{wrap:.0f} s into profiling"
            if wrap is not None
            else "not within the window"
        )
        print(f"{d.name} TTFT p90 ms per {width:.0f} s window (requests): {text}")
        print(f"{d.name}: first session past the {traces} traces starts {where}")


if __name__ == "__main__":
    main(sys.argv[1:])
