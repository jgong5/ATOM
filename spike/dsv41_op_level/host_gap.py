# SPDX-License-Identifier: MIT
"""#5569: what fills DeepSeek-V4.1-Flash's DPA4 prefill target forward outside
its kernels, and a rule that prices it.

    python3 host_gap.py --traced CELL=RECORD [...] \
        --real CELL:NAME=RECORD,STEPS,GATES [...] [--jobs N]

A traced RECORD is a `compass record --trace` real: its ranks' step lines and,
under RECORD/trace/dp<r>_tp0/, a kineto trace per DP rank over a window. Each
rank's n-th ``ATOM::forward`` there is its line at one offset for all ranks:
of those where the first forwards' tokens match, the one whose whole window
matches, then whose forward intervals match the lines' best. A forward's
target rows are its kernels, copies and memory sets launched from its
``ATOM::run_model`` to the target's end mark outside any drafter pass, on a
stream that runs kernels (`parity.busy.forwards`' rule); its draft-KV pass's
rows, launched inside that pass's mark, lie inside the target's window on a
forward that samples, whose ``d_target`` leaves that pass out.

Per prefill group step (a rank's rows hold a prefill), per rank that ran a
forward, its ``d_target`` less the union of its target rows, each collective
started at its latest rank's start, splits into ``DP sync`` (the collectives'
wait for the latest rank no other row covers), ``launch`` (idle before a row
whose launch call had not returned, the host in no synchronize call when the
device went idle), ``host sync`` (the same, the host in one), ``queued`` (idle
before a row already queued: a wait on another stream, its copies included),
``head`` and ``tail`` (from the window's start event to the first row, and
from the last row to the end mark, each no earlier than the host reached it or
the device's earlier rows ended) and ``rest`` (what those leave: the draft-KV
pass's own idle, and the record's window less the one rebuilt here). Printed
over the rank-steps, and on the gate's terms: per group step the least
running rank's ``d_target`` (the label) less the busiest rank's union, split
on the busiest rank, ``ranks`` the label less the busiest rank's ``d_target``.

The rule, fitted on the traced windows alone: a prefill group step's target
price is the larger of its op-level price times 1 + a + b (n - 1), n its ranks
that ran a forward (a and b: the busiest rank's DP sync over its union, least
squares weighted by the union), and its label rank's host launch end less its
device window's start, plus tau (the median of that bound's shortfall on the
label rank of a step with 1 ms or more of launch gaps there). A window starts
at its line's launch event as the device ran it: chained from the rank's
previous line (its start, ``d_busy``, then this line's ``d_gap``), and no
earlier than the host recorded it.

Each graded real (RECORD its record; STEPS #5075's `attr_reprice.py` rows,
whose target rows are the gate's steps in its order with their label rank;
GATES `reprice.py`'s JSON of the price list graded, whose ``prefill target``
errors give each step's price) prints its prefill target total error and
per-step p50 as graded, with the DP sync term, with the launch bound, and
with both. Stdlib only.
"""

import argparse
import gzip
import json
import re
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

COLLECTIVE = re.compile(
    r"cross_device_reduce|allgather|all_gather|all_?reduce|allReduce|\bar_ll"
    r"|reduce_scatter|nccl|mono_step_begin"
)
SYNC = re.compile(r"Synchronize|^hipMemcpy$|^hipMemcpyWithStream$")
DRAFT, KV, DONE = "compass::d_", "compass::d_draft_kv_ns", "compass::target_done"
PARTS = ("DP sync", "launch", "host sync", "queued", "head", "tail", "rest")
#: A label rank's launch gaps from which its step is launch-bound, in s.
LAUNCH_BOUND = 1e-3


def forwards(path):
    """One rank's forwards (tokens, run_model's start, the target's end mark,
    rows (start, end, launch return, ``t`` or ``kv``, a collective)), its
    synchronize calls, and every row's start and running latest end."""
    with gzip.open(path, "rt") as fh:
        ev = json.load(fh)["traceEvents"]
    ann = sorted(
        (e["ts"], e["ts"] + e["dur"], e["name"])
        for e in ev
        if e.get("cat") == "user_annotation"
    )
    calls, syncs, rows, computes = {}, [], [], set()
    for e in ev:
        cat, args = e.get("cat"), e.get("args", {})
        if cat in ("cuda_runtime", "cuda_driver") and "correlation" in args:
            calls[args["correlation"]] = (e["ts"], e["ts"] + e["dur"])
            if SYNC.search(e["name"]):
                syncs.append((e["ts"], e["ts"] + e["dur"]))
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            stream = args.get("stream")
            rows.append(
                (e["ts"], e["ts"] + e["dur"], args["correlation"], e["name"], stream)
            )
            if cat == "kernel":
                computes.add(stream)
    del ev
    rows = [r for r in rows if r[4] in computes and r[2] in calls]
    fws = [a for a in ann if a[2].startswith("ATOM::forward")]
    out = []
    for f0, f1, name in fws:
        inner = ann[bisect_right(ann, (f0,)) : bisect_right(ann, (f1, f1 + 1))]
        drafts = [a for a in inner if a[2].startswith(DRAFT)]
        done = [a[0] for a in inner if a[2] == DONE] or [a[0] for a in drafts]
        out.append(
            {
                "tokens": int(re.search(r"tokens=(\d+)", name).group(1)),
                "run": min(
                    (a[0] for a in inner if a[2] == "ATOM::run_model"), default=f0
                ),
                "end": min(done or [f1]),
                "drafts": drafts,
                "rows": [],
            }
        )
    starts = [a[0] for a in fws]
    for s, e, corr, name, _ in rows:
        launch, ret = calls[corr]
        i = bisect_right(starts, launch) - 1
        if i < 0 or not out[i]["run"] <= launch <= fws[i][1]:
            continue
        inside = [d[2] for d in out[i]["drafts"] if d[0] <= launch <= d[1]]
        if inside == [KV]:
            out[i]["rows"].append((s, e, ret, "kv", False))
        elif not inside and launch < out[i]["end"]:
            out[i]["rows"].append((s, e, ret, "t", bool(COLLECTIVE.search(name))))
    for f in out:
        f["rows"].sort()
        del f["drafts"]
    spans, ends = sorted((r[0], r[1]) for r in rows), []
    for _, b in spans:
        ends.append(max(b, ends[-1] if ends else b))
    return out, sorted(syncs), ([a for a, _ in spans], ends)


def union(spans):
    total, end = 0.0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total, end = total + b - a, b
        elif b > end:
            total, end = total + b - end, b
    return total


def offset(fws, lines):
    """The line of every rank's first traced forward, the window's length,
    and how many forwards' tokens miss their lines there."""
    n = min(len(f) for f in fws)
    tok = [
        [0 if x["is_dummy_run"] else sum(r[0] for r in x.get("rows") or []) for x in ls]
        for ls in lines
    ]
    want = [[x["tokens"] for x in f[:n]] for f in fws]
    probe = min(60, n)
    cands = set.intersection(
        *(
            {k for k in range(len(t) - n + 1) if t[k : k + probe] == w[:probe]}
            for t, w in zip(tok, want)
        )
    )
    if not cands:
        raise SystemExit("no common first line for the ranks' traces")

    def misses(k):
        return sum(a != b for t, w in zip(tok, want) for a, b in zip(t[k:], w))

    def misfit(k):
        return sum(
            abs(
                (fws[0][i + 1]["run"] - fws[0][i]["run"]) * 1e3
                - (lines[0][k + i + 1]["t_enter_ns"] - lines[0][k + i]["t_enter_ns"])
            )
            for i in range(min(200, n - 1))
        )

    k = min(cands, key=lambda k: (misses(k), misfit(k)))
    return k, n, misses(k)


def window_starts(lines):
    """{step: its launch event's device time on the host clock, ns}."""
    out, prev = {}, None
    for x in lines:
        if "t_launch_event_ns" not in x or "d_busy_ns" not in x:
            prev = None
            continue
        at = x["t_launch_event_ns"]
        if prev is not None and "d_gap_ns" in x:
            at = max(at, prev[0] + prev[1] + x["d_gap_ns"])
        out[x["step"]] = at
        prev = at, x["d_busy_ns"]
    return out


def split(f, line, latest, syncs, device):
    """One rank-step's d_target less its target rows' union, by part, in s."""
    out, t = dict.fromkeys(PARTS, 0.0), [r for r in f["rows"] if r[3] == "t"]
    calls = iter(latest)
    raw = union([r[:2] for r in t])
    aligned = [(min(max(r[0], next(calls)), r[1]) if r[4] else r[0], r[1]) for r in t]
    busy = union(aligned)
    out["DP sync"] = raw - busy
    sampled = line.get("produces_output") and "d_draft_kv_ns" in line
    m = [r for r in f["rows"] if r[3] == "t" or sampled]
    kv = [r for r in m if r[3] == "kv"]
    end = None
    for s, e, ret, _, _ in m:
        if end is not None and s > end:
            if kv and kv[0][0] <= s <= max(r[1] for r in kv):
                out["rest"] += s - end
            elif ret <= end:
                out["queued"] += s - end
            else:
                i = bisect_right(syncs, (end,)) - 1
                blocked = i >= 0 and syncs[i][1] >= end - 5
                out["host sync" if blocked else "launch"] += s - end
        end = e if end is None else max(end, e)
    starts, ends = device
    j = bisect_left(starts, t[0][0]) - 1
    out["head"] = max(0.0, t[0][0] - max(ends[j] if j >= 0 else 0, f["run"]))
    out["tail"] = max(0.0, f["end"] - end)
    kv_s = line["d_draft_kv_ns"] / 1e3 if sampled and kv else 0.0
    d = line["d_target_ns"] / 1e3
    rebuilt = end - t[0][0] + out["head"] + out["tail"] - kv_s
    out["rest"] += d - rebuilt + union([r[:2] for r in m]) - raw - kv_s
    return {k: v / 1e6 for k, v in out.items()} | {"d": d / 1e6, "busy": busy / 1e6}


def window(cell, record, jobs, sync, tau):
    """Print a traced window's split; add its fit samples to `sync` (ranks
    that ran a forward, the busiest rank's DP sync and union) and `tau`."""
    record = Path(record)
    steps = sorted((record / "steps").glob("dp[0-9].jsonl"))
    lines = [[json.loads(x) for x in p.read_text().splitlines()] for p in steps]
    traces = [
        next(p.glob("*.pt.trace.json.gz"))
        for p in sorted((record / "trace").glob("dp*_tp0"))
    ]
    with Pool(jobs) as pool:
        got = pool.map(forwards, traces)
    fws, fire = [g[0] for g in got], [window_starts(ls) for ls in lines]
    k, n, missed = offset(fws, lines)
    print(
        f"\n== traced {cell}: {n} forwards a rank from step {lines[0][k]['step']}, {missed} off their lines' tokens"
    )
    tot, gate, held = defaultdict(float), defaultdict(float), 0
    for i in range(n):
        group = [(fws[r][i], lines[r][k + i]) for r in range(len(lines))]
        live = [
            r
            for r, (_, x) in enumerate(group)
            if not x["is_dummy_run"] and x.get("rows") and "d_target_ns" in x
        ]
        if all(all(row[2] for row in group[r][1]["rows"]) for r in live):
            continue
        calls = [[r for r in f["rows"] if r[3] == "t" and r[4]] for f, _ in group]
        if len({len(c) for c in calls}) != 1:
            print(
                f"   step {group[0][1]['step']} left out: its ranks' collectives {[len(c) for c in calls]}"
            )
            continue
        latest = [max(c[j][0] for c in calls) for j in range(len(calls[0]))]
        parts = {r: split(*group[r], latest, got[r][1], got[r][2]) for r in live}
        held += 1
        tot["rank-steps"] += len(parts)
        for p in parts.values():
            for key, v in p.items():
                tot[key] += v
        b = max(parts, key=lambda r: parts[r]["busy"])
        label = min(parts, key=lambda r: parts[r]["d"])
        gate["d"] += parts[label]["d"]
        gate["busy"] += parts[b]["busy"]
        gate["ranks"] += parts[label]["d"] - parts[b]["d"]
        for key in PARTS:
            gate[key] += parts[b][key]
        sync.append((len(live), parts[b]["DP sync"], parts[b]["busy"]))
        x = group[label][1]
        if parts[label]["launch"] >= LAUNCH_BOUND:
            bound = (x["t_launch_ns"][1] - fire[label][x["step"]]) / 1e9
            tau.append(parts[label]["d"] - bound)
    print(f"   {held} prefill group steps, {int(tot['rank-steps'])} rank-steps")
    for what, d in (("rank-steps", tot), ("gate's terms", gate)):
        out = d["d"] - d["busy"]
        print(
            f"   {what}: d_target {d['d']:.2f} s, union {d['busy']:.2f} s,"
            f" outside {out:.2f} s ({100 * out / d['d']:.1f} points)"
        )
        for key in PARTS + (("ranks",) if d is gate else ()):
            print(
                f"      {key:<10} {d[key]:7.3f} s {100 * d[key] / d['d']:5.1f} points"
            )


def fit(sync, tau):
    """a, b and tau: least squares of the DP sync share on n - 1, weighted by
    the union, and the median launch-bound shortfall (0 without one)."""
    s0 = sum(u for _, _, u in sync)
    s1 = sum(u * (n - 1) for n, _, u in sync)
    s2 = sum(u * (n - 1) ** 2 for n, _, u in sync)
    w0 = sum(w for _, w, _ in sync)
    w1 = sum(w * (n - 1) for n, w, _ in sync)
    det = s0 * s2 - s1 * s1
    a, b = (
        ((w0 * s2 - w1 * s1) / det, (s0 * w1 - s1 * w0) / det)
        if det
        else (w0 / s0, 0.0)
    )
    t = statistics.median(tau) if tau else 0.0
    print(
        f"\n== the rule: DP sync share a + b (n - 1), a {a:.4f}, b {b:.4f} over"
        f" {len(sync)} steps; tau {t * 1e3:.3f} ms over {len(tau)} launch-bound steps"
    )
    for n in sorted({x[0] for x in sync}):
        u = sum(x[2] for x in sync if x[0] == n)
        w = sum(x[1] for x in sync if x[0] == n)
        c = sum(1 for x in sync if x[0] == n)
        print(
            f"   n={n}: {c} steps, measured {w / u:.2%}, the rule {a + b * (n - 1):.2%}"
        )
    return a, b, t


def graded(name, record, steps_jsonl, gates_json, rule):
    """Print one graded real's prefill target re-priced with the rule; return
    its (total, p50) as graded and with the rule."""
    a, b, t = rule
    lines, fire = {}, {}
    for p in sorted(Path(record, "steps").glob("dp[0-9].jsonl")):
        ls = [json.loads(x) for x in p.read_text().splitlines()]
        r = int(p.name[2])
        lines |= {(r, x["step"]): x for x in ls}
        fire |= {(r, s): v for s, v in window_starts(ls).items()}
    rows = Path(steps_jsonl).read_text().splitlines()
    rows = [x for x in map(json.loads, rows) if x["label"] == "target"]
    errs = json.loads(Path(gates_json).read_text())["gates"]["prefill target"]["errors"]
    assert len(rows) == len(errs), (name, len(rows), len(errs))
    real = [x["real"] for x in rows]
    price = [r * (1 + e) for r, e in zip(real, errs)]
    synced, bound = [], []
    for x, p in zip(rows, price):
        s, lab = x["step"], int(x["labelled_at"])
        n = sum(not lines[r, s]["is_dummy_run"] for r in range(4) if (r, s) in lines)
        synced.append(p * (1 + a + b * (n - 1)))
        bound.append((lines[lab, s]["t_launch_ns"][1] - fire[lab, s]) / 1e9 + t)
    both = [max(v, c) for v, c in zip(synced, bound)]

    def grade(v):
        return sum(v) / sum(real) - 1, statistics.median(
            p / r - 1 for p, r in zip(v, real)
        )

    binds = sum(c > v for c, v in zip(bound, synced))
    over = sum(c > r * 1.05 for c, r in zip(bound, real))
    print(
        f"\n== {name}: {len(rows)} prefill target steps; the launch bound binds at {binds}, passes its real by 5% at {over}"
    )
    launch = [max(p, c) for p, c in zip(price, bound)]
    for what, v in (
        ("as graded", price),
        ("DP sync term", synced),
        ("launch bound", launch),
        ("both: the rule", both),
    ):
        total, p50 = grade(v)
        print(f"   {what:<15} total {total:+.1%}  p50 {p50:+.1%}")
    return grade(price), grade(both)


def main():
    p = argparse.ArgumentParser(prog="host_gap.py")
    p.add_argument("--traced", action="append", required=True, metavar="CELL=RECORD")
    p.add_argument(
        "--real", action="append", required=True, metavar="CELL:NAME=RECORD,STEPS,GATES"
    )
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    sync, tau = [], []
    for spec in args.traced:
        window(*spec.split("=", 1), args.jobs, sync, tau)
    rule = fit(sync, tau)
    table = []
    for spec in args.real:
        name, paths = spec.split("=", 1)
        table.append((name, *graded(name, *paths.split(","), rule)))
    print(
        "\n| real | as graded, total / p50 | with the rule | within 5% |\n|---|---|---|---|"
    )
    for name, (t0, m0), (t1, m1) in table:
        ok = "yes" if max(abs(t1), abs(m1)) <= 0.05 else "no"
        print(f"| {name} | {t0:+.1%} / {m0:+.1%} | {t1:+.1%} / {m1:+.1%} | {ok} |")


if __name__ == "__main__":
    main()
