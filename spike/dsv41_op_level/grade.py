# SPDX-License-Identifier: MIT
"""End-to-end grades of one cell at p90 (steps 0.6 and 0.8), from aiperf's
exports, beside `python -m compass.tools.validate CELL`: the pin's `validate`
grades TTFT and TPOT at p50 and the mean, and #5148 brings the p90 grades.

    python3 grade.py CELL [--window 150]

CELL holds real*/ (each a `compass record` --out with its client's export)
and the simulated runs (each a `compass run` --out), any other directory
with ``artifacts/profile_export_aiperf.json``. Per metric: TTFT p90 and TPOT
p90 (aiperf's time_to_first_token and inter_token_latency, p90), request and
output token throughput (avg); each real's value, their mean and spread
(max over min less one), and each simulated run's error against the reals'
mean, within 10% or not. Then TTFT p90 per window of the profiling phase,
from its first request's send, and where the client first starts a
session past the trace's last (session_num at or past the trace count).
Stdlib only.
"""

import json
import sys
from pathlib import Path

METRICS = {
    "TTFT p90 (ms)": ("time_to_first_token", "p90"),
    "TPOT p90 (ms)": ("inter_token_latency", "p90"),
    "request throughput (req/s)": ("request_throughput", "avg"),
    "output token throughput (tok/s)": ("output_token_throughput", "avg"),
}
TARGET = 0.10


def metrics(run: Path) -> dict:
    export = json.loads((run / "artifacts/profile_export_aiperf.json").read_text())
    return {name: export[k][stat] for name, (k, stat) in METRICS.items()}


def p90(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, round(0.9 * (len(v) - 1)))]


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
    cell = Path(argv[0])
    width = float(argv[argv.index("--window") + 1]) if "--window" in argv else 150.0
    runs = sorted(
        d
        for d in cell.iterdir()
        if (d / "artifacts/profile_export_aiperf.json").is_file()
    )
    reals = [d for d in runs if d.name.startswith("real")]
    sims = [d for d in runs if d not in reals]
    if not reals:
        raise SystemExit(f"{cell} holds no real*/ run with an aiperf export")
    workload = json.loads((reals[0] / "artifacts/workload.json").read_text())
    traces = len(workload["traces_sha256"])
    got = {d.name: metrics(d) for d in runs}
    print(
        f"cell {cell}: reals {[d.name for d in reals]}, simulated {[d.name for d in sims]}"
    )
    print(
        "metric | "
        + " | ".join(d.name for d in reals)
        + " | real mean | real spread | "
        + " | ".join(f"{d.name} (error, within 10%)" for d in sims)
    )
    for name in METRICS:
        values = [got[d.name][name] for d in reals]
        mean = sum(values) / len(values)
        spread = max(values) / min(values) - 1.0
        cols = [f"{v:.4g}" for v in values] + [f"{mean:.4g}", f"{spread:.1%}"]
        for d in sims:
            e = got[d.name][name] / mean - 1.0
            cols.append(
                f"{got[d.name][name]:.4g} ({e:+.1%}, {'yes' if abs(e) <= TARGET else 'NO'})"
            )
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
