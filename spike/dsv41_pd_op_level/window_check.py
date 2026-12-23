# SPDX-License-Identifier: MIT
"""window_check.py PREFILL_RECORD START END OFFSET_NS [--win S]: whether a prefill side's steps and intake inside a
wall-clock window [START, END) (ISO, UTC) ran slower than the same run elsewhere, as a perturbation on its node
(#5384's c128_r2, 12-23 17:52-17:54Z) would make them.

Steps: each rank's step lines (steps/dp<r>.jsonl) with rows, binned by DP rank, log2 of the step's tokens and log2
of its largest context; a step's ratio is its time over its bin's median outside the window. The window's ratios
(n, median, mean, the share above the outside ratios' p90) stand beside every other window of the same length that
tiles the run: the run's own spread of window medians, and the window's rank among them. Intake: the same for the
frontend's tokenizer passes (intake.stamps prep and tmpl), each window's median time. OFFSET_NS is the node's wall
clock less its monotonic clock, the clock the records stamp. Stdlib only."""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def ns(iso):
    return int(
        datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp() * 1e9
    )


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))]


def steps(record):
    out = []
    for path in sorted((record / "steps").glob("dp*[0-9].jsonl")):
        rank = int(path.stem[2:])
        with open(path) as f:
            for line in f:
                if '"batch": []' in line:
                    continue
                s = json.loads(line)
                b = s.get("batch") or ()
                if not b or "t_enter_ns" not in s:
                    continue
                tok, ctx = sum(r[1] for r in b), max(r[2] for r in b)
                out.append(
                    (
                        s["t_enter_ns"],
                        s["t_exit_ns"] - s["t_enter_ns"],
                        (
                            rank,
                            int(math.log2(max(tok, 1))),
                            int(math.log2(max(ctx, 1))),
                        ),
                    )
                )
    return out


def windows(times, t0, t1, win):
    """Every window of `win` ns tiling [min, max] of times, aligned so that one starts at t0."""
    lo, hi = min(times), max(times)
    k0 = math.floor((lo - t0) / win)
    return [
        (t0 + k * win, t0 + (k + 1) * win)
        for k in range(k0, math.ceil((hi - t0) / win))
    ]


def report(name, rows, t0, t1, win):
    """rows: (t, value) with value a ratio or a time; the target window [t0, t1) against every tiling window."""
    inside = [v for t, v in rows if t0 <= t < t1]
    outside = [v for t, v in rows if not t0 <= t < t1]
    meds = []
    for a, b in windows([t for t, _ in rows], t0, t1, win):
        if (a, b) == (t0, t0 + win):
            continue
        vs = [v for t, v in rows if a <= t < b]
        if len(vs) >= 5:
            meds.append(st.median(vs))
    if not inside or not meds:
        print(f"{name}: inside {len(inside)}, windows {len(meds)}: nothing to compare")
        return
    m = st.median(inside)
    rank = sum(x < m for x in meds) / len(meds)
    p90 = pct(outside, 0.9)
    print(
        f"{name}: window n {len(inside)} median {m:.4g} mean {st.mean(inside):.4g}, above outside p90 "
        f"{sum(v > p90 for v in inside) / len(inside):.0%} (10% expected); outside n {len(outside)} median "
        f"{st.median(outside):.4g}; other {win / 1e9:.0f} s windows' medians ({len(meds)}): p5 {pct(meds, 0.05):.4g} "
        f"p50 {pct(meds, 0.5):.4g} p95 {pct(meds, 0.95):.4g} min {min(meds):.4g} max {max(meds):.4g}; the window's "
        f"median ranks at {rank:.0%}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record", type=Path)
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("offset", type=int)
    ap.add_argument(
        "--win",
        type=float,
        default=None,
        help="tiling window, s (default: the target's length)",
    )
    a = ap.parse_args()
    t0, t1 = ns(a.start) - a.offset, ns(a.end) - a.offset
    win = int(a.win * 1e9) if a.win else t1 - t0
    rows = steps(a.record)
    out = defaultdict(list)
    for t, d, k in rows:
        if not t0 <= t < t1:
            out[k].append(d)
    med = {k: st.median(v) for k, v in out.items() if len(v) >= 5}
    ratios = [(t, d / med[k]) for t, d, k in rows if k in med]
    print(
        f"steps with rows {len(rows)}, binned {len(ratios)}, bins {len(med)}; run {min(t for t, *_ in rows)}..{max(t for t, *_ in rows)} mono ns"
    )
    report("step time / bin median", ratios, t0, t1, win)
    stamps = defaultdict(list)
    with open(a.record / "steps" / "intake.stamps") as f:
        for w in map(str.split, f):
            if len(w) >= 7 and w[2] in ("prep", "tmpl"):
                stamps[w[2]].append((int(w[3]), (int(w[0]) - int(w[3])) / 1e6))
    for kind, rs in stamps.items():
        report(f"intake {kind} ms", rs, t0, t1, win)


if __name__ == "__main__":
    main()
