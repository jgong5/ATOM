# SPDX-License-Identifier: MIT
"""#5519: which conditions DeepSeek-V4.1-Flash's DSpark drafter prefill points miss.

    python3 draft_prefill.py --kernels KERNEL_MAP \
        --real CELL:NAME=RECORD,STEPS,GATES [--real ...] \
        [--traced CELL=RECORD ...] [--jobs N]

A prefill step's drafter pass is the propose CUDA graph at the DP group's
width W, the least power of two at or above the most rows a rank's batch
holds: the graph a decode step's drafter runs at that W. A rank's drafter
label is its line's `d_busy` less `d_target` (and its draft-KV pass on a step
that produces output); the gate grades the least of a step's ranks that ran
no dummy forward, as `step_labels` and `accuracy` do. Per graded real (RECORD
its `compass record` directory; STEPS #5075's `attr_reprice.py` rows, whose
draft rows are the gate's steps in its order, each with the rank it was priced
at, of the price list graded where #5075 has them, a count of rows another
list priced printed; GATES `reprice.py`'s JSON of the price list graded, whose
``prefill draft`` errors give each step's price), with the real's own decode
drafter label at a width (the median over its decode steps at it: the graph
as the real runs it after a target decode):

- the gate: steps, total error, per-step p50;
- its excess (real less priced seconds) split: a step whose label passes
  `STALL` times that decode median at its W (a stall: the drafter's window
  waited on a rank that reached it late); the prefill premium, its label less
  that median; the group width, that median less the median at the width of
  the rank it was priced at; the points at W, that median less its price;
- re-priced, stalls cut: as graded; at the store's price for its group's W
  (the median price of the real's steps priced at that width); with the
  prefill premium (times its W's prefill label p50 over its decode median);
  with both; at its decode median at its group's W; total and p50 each.

Per traced real (`compass record --trace`, kineto traces under RECORD/trace):
the drafter label median by stage and W against the graded reals' (profiler
on and off); then, at the step's rank the gate grades (the shortest drafter
pass of a rank that ran no dummy), each op kind's seconds a pass after a
target prefill and after a target decode (kernels by KERNEL_MAP, a kind its
most frequent op; each collective's wait for the peers carved out, as #5075's
attribution does) beside the graded steps' priced terms a pass at that width,
a kind holding 5% of the prefill pass's seconds starred. Stdlib only.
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

#: A drafter label past this many times its decode median at W waited on a late rank.
STALL = 3.0
COLLECTIVE = re.compile(
    r"cross_device_reduce|allgather|all_gather|all_?reduce|allReduce|\bar_ll"
    r"|reduce_scatter|nccl|mono_step_begin"
)
PROPOSE, GRAPH = "compass::d_propose_ns", re.compile(r"propose_dspark\[bs=\d+/(\d+)")
WAIT = "(wait for the peers)"


def width(rows: int) -> int:
    return 1 << max(rows - 1, 0).bit_length()


def errors(price, real) -> tuple[float, float]:
    """Total error and per-step p50, as the gates take them."""
    return sum(price) / sum(real) - 1, statistics.median(
        p / r - 1 for p, r in zip(price, real)
    )


def steps(record: Path) -> dict:
    """{step: (stage, W, least drafter label in s, each rank's own width)} of a
    record's group steps."""
    ranks = [
        [json.loads(x) for x in p.read_text().splitlines()]
        for p in sorted((record / "steps").glob("dp[0-9].jsonl"))
    ]
    out = {}
    for group in zip(*ranks):
        live = [x for x in group if not x["is_dummy_run"] and x.get("rows")]
        labels = [
            x["d_busy_ns"]
            - x["d_target_ns"]
            - (x.get("d_draft_kv_ns", 0) if x.get("produces_output") else 0)
            for x in live
            if "d_propose_ns" in x and "d_target_ns" in x
        ]
        if not live or not labels:
            continue
        decode = {all(r[2] for r in x["rows"]) for x in live}
        stage = (
            "mixed" if len(decode) > 1 else "decode" if decode == {True} else "prefill"
        )
        own = [width(len(x.get("rows") or [1])) for x in group]
        out[group[0]["step"]] = (stage, max(own), min(labels) / 1e9, own)
    return out


def decode_medians(st: dict) -> dict:
    by = defaultdict(list)
    for stage, w, label, _ in st.values():
        if stage == "decode":
            by[w].append(label)
    return {w: statistics.median(v) for w, v in by.items()}


def graded(name, record, steps_jsonl, gates_json):
    """Print one graded real's decomposition and re-pricings; return its steps
    and its drafter's priced terms per pass by W."""
    st = steps(Path(record))
    dec = decode_medians(st)
    rows = [json.loads(x) for x in Path(steps_jsonl).read_text().splitlines()]
    rows = [r for r in rows if r["label"] == "draft"]
    errs = json.loads(Path(gates_json).read_text())["gates"]["prefill draft"]["errors"]
    assert len(rows) == len(errs), (name, len(rows), len(errs))
    real = [r["real"] for r in rows]
    price = [r * (1 + e) for r, e in zip(real, errs)]
    off = sum(abs(r["real"] - st[r["step"]][2]) > 1e-6 for r in rows)
    other = sum(abs(r["price"] / p - 1) > 1e-3 for r, p in zip(rows, price))
    wg = [st[r["step"]][1] for r in rows]
    wo = [st[r["step"]][3][r["priced_at"]] for r in rows]
    # the store's price of the drafter graph at W: steps priced at that width
    at = defaultdict(list)
    for p, x in zip(price, wo):
        at[x].append(p)
    at = {x: statistics.median(v) for x, v in at.items()}
    stall = [x in dec and r > STALL * dec[x] for r, x in zip(real, wg)]
    excess = sum(real) - sum(price)
    parts = defaultdict(float)
    for r, p, g, o, s in zip(real, price, wg, wo, stall):
        if s:
            parts["stall"] += r - p
        elif g not in dec or o not in dec:
            parts["no decode reference"] += r - p
        else:
            parts["prefill premium"] += r - dec[g]
            parts["group width"] += dec[g] - dec[o]
            parts["points at W"] += dec[o] - p
    kept = [i for i, s in enumerate(stall) if not s]
    pre = defaultdict(list)  # W -> the kept steps' labels
    for i in kept:
        pre[wg[i]].append(real[i])
    premium = {x: statistics.median(v) / dec[x] for x, v in pre.items() if x in dec}

    def priced_at(f):
        return errors([f(i) for i in kept], [real[i] for i in kept])

    print(
        f"\n== {name}: {len(rows)} prefill draft steps ({off} labels off the gate's,"
        f" {other} rows priced by another list)"
    )
    print(
        f"   gate: total {errors(price, real)[0]:+.1%}  p50 {errors(price, real)[1]:+.1%}"
        f"   excess {excess * 1e3:.1f} ms"
    )
    for k, v in parts.items():
        print(f"   {k:<20} {v * 1e3:8.1f} ms  {v / excess:6.1%} of the excess")
    for i in (i for i, s in enumerate(stall) if s):
        print(
            f"   stall: step {rows[i]['step']} W={wg[i]} label {real[i] * 1e3:.2f} ms,"
            f" price {price[i] * 1e3:.3f} ms"
        )
    for what, f in (
        ("stalls cut, as graded", lambda i: price[i]),
        ("at the group's W", lambda i: at.get(wg[i], price[i])),
        ("with the prefill premium", lambda i: price[i] * premium.get(wg[i], 1)),
        (
            "at the group's W, with it",
            lambda i: at.get(wg[i], price[i]) * premium.get(wg[i], 1),
        ),
        ("at its decode label there", lambda i: dec.get(wg[i], price[i])),
    ):
        t, p50 = priced_at(f)
        print(f"   {what:<31} total {t:+.1%}  p50 {p50:+.1%}")
    print("   W   steps  priced at own W  label p50  decode p50  store price at W (us)")
    for x in sorted(set(wg)):
        i = [j for j in kept if wg[j] == x]
        if i:
            print(
                f"   {x:<3} {len(i):5d} {sum(wo[j] == x for j in i):16d}"
                f" {statistics.median(real[j] for j in i) * 1e6:10.1f}"
                f" {dec.get(x, 0) * 1e6:11.1f} {at.get(x, 0) * 1e6:11.1f}"
            )
    terms = defaultdict(lambda: defaultdict(float))  # W -> kind -> priced seconds
    count = defaultdict(int)
    for r, x in zip(rows, wo):
        count[x] += 1
        for t, s in r["terms"].items():
            kind = t.split("|")[0].removeprefix("draft op.").removesuffix(".price_list")
            terms[x][kind] += s
    return st, {x: {k: s / count[x] for k, s in d.items()} for x, d in terms.items()}


def forwards(path) -> list:
    """Each forward of one rank's trace: (stage, or ``dummy``
    for a DP dummy forward, W, drafter kernels as (start, end, name))."""
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    ann = sorted(
        (e["ts"], e["ts"] + e["dur"], e["name"])
        for e in events
        if e.get("cat") == "user_annotation"
    )
    launch = {
        e["args"]["correlation"]: e["ts"]
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver")
        and "correlation" in e.get("args", {})
    }
    gpu = sorted(
        (launch[e["args"]["correlation"]], e["ts"], e["ts"] + e["dur"], e["name"])
        for e in events
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        and e["args"].get("correlation") in launch
    )
    out = []
    for f0, f1, name in (a for a in ann if a[2].startswith("ATOM::forward")):
        inner = ann[bisect_left(ann, (f0,)) : bisect_right(ann, (f1, f1, "￿"))]
        prop = [a for a in inner if a[2] == PROPOSE]
        graph = [GRAPH.match(a[2]) for a in inner]
        graph = [m for m in graph if m]
        if not prop or not graph:
            out.append(None)
            continue
        p0, p1 = prop[0][:2]
        ks = gpu[bisect_left(gpu, (p0,)) : bisect_right(gpu, (p1, float("inf")))]
        out.append(
            (
                (
                    "dummy"
                    if " tokens=0 " in name
                    else "decode" if "prefill=0" in name else "prefill"
                ),
                int(graph[0].group(1)),
                sorted(k[1:] for k in ks),
            )
        )
    return out


def traced(cell, record, kmap, graded_steps, priced, jobs):
    record = Path(record)
    st = steps(record)
    print(
        f"\n== traced {cell}: drafter label p50 (us), profiler on (this record) against off (graded)"
    )
    for key in sorted({(s, w) for s, w, *_ in st.values() if s != "mixed"}):
        mine = [x for s, w, x, _ in st.values() if (s, w) == key]
        theirs = [
            statistics.median([x for s, w, x, _ in g.values() if (s, w) == key] or [0])
            for g in graded_steps
        ]
        if len(mine) >= 20:
            print(
                f"   {key[0]:<7} W={key[1]:<3} n={len(mine):5d} on {statistics.median(mine) * 1e6:7.1f}   off "
                + " ".join(f"{t * 1e6:7.1f}" for t in theirs)
            )
    paths = sorted(record.glob("trace/dp*_tp0/*.pt.trace.json.gz"))
    with Pool(jobs) as pool:
        ranks = pool.map(forwards, paths)
    seconds = defaultdict(lambda: defaultdict(float))  # (stage, W) -> kind -> s
    passes = defaultdict(int)
    for group in zip(*ranks):
        # a DP dummy's forward names no prefill: the group's stage is any rank's
        if None in group or len({g[1] for g in group}) != 1:
            continue
        w = group[0][1]
        stage = "prefill" if any(g[0] == "prefill" for g in group) else "decode"
        # each rank's collectives in order: the n-th is one call on every rank
        calls = [[k for k in g[2] if COLLECTIVE.search(k[2])] for g in group]
        if not all(g[2] for g in group) or len({len(c) for c in calls}) != 1:
            continue
        latest = [max(c[n][0] for c in calls) for n in range(len(calls[0]))]
        ks = [g[2] for g in group]
        # the gate's rank: the shortest drafter pass of a rank that ran no dummy
        least = min(
            (r for r, g in enumerate(group) if g[0] != "dummy"),
            key=lambda r: ks[r][-1][1] - ks[r][0][0],
        )
        mine = iter(latest)
        passes[stage, w] += 1
        for k0, k1, name in ks[least]:
            wait = 0.0
            if COLLECTIVE.search(name):
                wait = min(max(next(mine) - k0, 0), k1 - k0)
                seconds[stage, w][WAIT] += wait / 1e6
            seconds[stage, w][kmap.get(name, "unmapped: " + name[:40])] += (
                k1 - k0 - wait
            ) / 1e6
    for w in sorted({w for _, w in passes}):
        pre, dec = passes["prefill", w], passes["decode", w]
        if not pre or w not in priced:
            continue
        a = {k: v / pre for k, v in seconds["prefill", w].items()}
        b = {k: v / dec for k, v in seconds["decode", w].items()} if dec else {}
        c = priced[w]
        print(
            f"\n   {cell} W={w}: per pass (us) at the gate's rank; {pre} prefill and {dec} decode passes traced"
        )
        print(
            f"   {'kind':<62} {'prefill':>8} {'decode':>8} {'priced':>8} {'pf/pr':>6} {'pf/dec':>6}"
        )
        total = sum(a.values())
        for k in sorted(
            set(a) | set(b) | set(c), key=lambda k: -max(a.get(k, 0), c.get(k, 0))
        ):
            x, y, z = (d.get(k, 0) * 1e6 for d in (a, b, c))
            if max(x, z) >= 2:
                flag = "*" if x >= 0.05 * total * 1e6 else " "
                print(
                    f"   {flag}{k[:61]:<61} {x:8.1f} {y:8.1f} {z:8.1f} {x / z if z else float('nan'):6.2f} "
                    f"{x / y if y else float('nan'):6.2f}"
                )
        print(
            f"    {'total':<61} {total * 1e6:8.1f} {sum(b.values()) * 1e6:8.1f} {sum(c.values()) * 1e6:8.1f}"
        )


def main():
    p = argparse.ArgumentParser(prog="draft_prefill.py")
    p.add_argument("--kernels", required=True, help="#5075's kernel_map.json")
    p.add_argument(
        "--real", action="append", required=True, metavar="CELL:NAME=RECORD,STEPS,GATES"
    )
    p.add_argument("--traced", action="append", default=[], metavar="CELL=RECORD")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    kmap = {
        k: max(v, key=v.get)
        for k, v in json.loads(Path(args.kernels).read_text()).items()
    }
    cells = defaultdict(list)
    for spec in args.real:
        name, paths = spec.split("=", 1)
        cells[name.split(":")[0]].append(graded(name, *paths.split(",")))
    for spec in args.traced:
        cell, record = spec.split("=", 1)
        got = cells[cell]
        priced = defaultdict(lambda: defaultdict(float))
        for _, per_w in got:
            for w, d in per_w.items():
                for k, v in d.items():
                    priced[w][k] += v / len(got)
        traced(cell, record, kmap, [s for s, _ in got], priced, args.jobs)


if __name__ == "__main__":
    main()
