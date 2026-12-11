# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #4699: each matched request's way from its prefill's return to the
decode side's first forward holding it, real against simulated, by stage:

  python3 -I spike/kv_split.py REAL SIM [--json OUT]

REAL is a graded real run's deployment directory (`runs/p/p_c32/real`), SIM
the simulated run's (`spike/sim.sh`'s OUT), with `spike/hook`'s stamps beside
it in SIM.spike_log. Requests are matched one to one by (source trace, outer
index, turn) over the profiling phase, as `m3cells/drafts/ttft_diag.py` does.
On the decode side's clock, each request's ``kv`` (`report.split`'s
``kv_transfer_s``) is split into:

  arrive   prefill return -> decode engine intake (router relay, HTTP)
           real: ``t_in_get_ns`` of the rank's handoff line of its prompt
           length, the engine loop taking it in; sim: ``add``
  admit    -> admission, the tick the scheduler allocated it (delayer-gated)
           real: the write-done line's ``t_load_ns``; sim: ``alloc``
  write    -> write-done at decode (write request, RDMA, notify)
           real: ``t_write_done_ns``; sim: ``due``'s time
  report   -> the KV poll that hands it to the engine
           real: ``t_report_ns``; sim: ``report``
  fire     -> the tick that resolved it: the DP group's dummy right before
           its first forward when there is one (a FIRE with a rank admitting,
           `Scheduler._group_prefill_tick`), else that forward itself (a
           vacuous FIRE). Waiting for the delayer.
  next     -> entry of the first forward holding it. Waiting for the next
           decode forward after the FIRE.

and the brief's KV landed -> first decode (``landed>first``, report + fire +
next) with its wait for the delayer (``landed>fire``, report + fire).

A tick is a step line; DP ranks step in lockstep (equal line counts), and a
group dummy is a tick where every rank's step is a dummy with no batch. For
the simulated run the hook's ``resolve`` stamp checks the inferred FIRE tick.
Also how many matched requests ran on the same decode DP rank in both runs.
Also, for the requests that waited (``admit`` or ``fire`` over 0), the ticks
waited and the mean tick length, and the delayer's FIRE reasons (simulated,
from ``dl``). Prints markdown.
"""

import bisect
import collections
import glob
import json
import sys

STAGES = ("arrive", "admit", "write", "report", "fire", "next")


def lines(path):
    with open(path) as f:
        yield from f


def pct(xs, q):
    xs = sorted(xs)
    return (
        xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))] if xs else float("nan")
    )


def requests(path):
    """Profiling requests by (trace, outer, turn): response id, kv s, ttft s."""
    out = {}
    with open(path) as f:
        doc = json.load(f)
    for r in doc["requests"]:
        if r.get("phase") != "profiling" or r.get("status") != "success":
            continue
        if r.get("kv_transfer_s") is None or r.get("ttft_s") is None:
            continue
        s = r.get("source", {})
        key = (s.get("source_trace_id"), s.get("source_outer_idx"), r.get("turn_index"))
        out[key] = (r["response_id"], r["kv_transfer_s"], r["ttft_s"])
    return out


def ticks(steps, simulated):
    """Per rank: each step's entry (s) and whether it is a dummy with no batch;
    each request's first step index; response id by request; context at it."""
    ranks = sorted(
        int(p.split("/dp")[-1].split(".")[0])
        for p in glob.glob(f"{steps}/dp[0-9].jsonl")
    )
    t, dummy, first, name, ctx = {}, {}, {}, {}, {}
    for r in ranks:
        ts, ds = [], []
        costs = lines(f"{steps}/dp{r}.cost.jsonl") if simulated else None
        if costs:
            next(costs)  # version line
        with open(f"{steps}/dp{r}.jsonl") as f:
            for k, line in enumerate(f):
                s = json.loads(line)
                if costs:
                    ts.append(json.loads(next(costs))["t_s"])
                else:
                    ts.append(s["t_enter_ns"] / 1e9)
                ds.append(s["is_dummy_run"] and not s["batch"])
                for req, q, c in s["batch"]:
                    if (r, req) not in first:
                        first[r, req], ctx[r, req] = k, c - q
                for req, _key, *resp in s["named"]:
                    if resp:
                        name[resp[0]] = (r, req)
        t[r], dummy[r] = ts, ds
    n = {len(v) for v in t.values()}
    assert len(n) == 1, f"ranks step unequal counts {n}"
    group = [all(dummy[r][k] for r in ranks) for k in range(n.pop())]
    return ranks, t, group, first, name, ctx


def real_stamps(run, ranks, ctx):
    steps = f"{run}/decode/steps"
    out = collections.defaultdict(dict)
    for r in ranks:
        for line in lines(f"{steps}/dp{r}.tp0.writes.jsonl"):
            w = json.loads(line)
            if w.get("success") and "t_write_done_ns" in w:
                o = out[r, w["request_id"]]
                o["admit"] = w["t_load_ns"] / 1e9
                o["write"] = w["t_write_done_ns"] / 1e9
        for line in lines(f"{steps}/dp{r}.tp0.receives.jsonl"):
            v = json.loads(line)
            if not v["failed"] and v["t_report_ns"]:
                out[r, v["request_id"]]["report"] = v["t_report_ns"] / 1e9
        intake = collections.defaultdict(list)
        for line in lines(f"{steps}/dp{r}.handoff.jsonl"):
            h = json.loads(line)
            if "prompt_tokens" in h:
                intake[h["prompt_tokens"]].append(h["t_in_get_ns"] / 1e9)
        for (rr, req), o in out.items():
            if rr != r or "admit" not in o or (r, req) not in ctx:
                continue
            ts = sorted(intake.get(ctx[r, req], ()))
            i = bisect.bisect_right(ts, o["admit"])
            if i:
                o["arrive"] = ts[i - 1]
    return out


def sim_stamps(logdir):
    out = collections.defaultdict(dict)
    reasons, resolved = collections.Counter(), {}
    for path in glob.glob(f"{logdir}/engine-D*.jsonl"):
        events = [json.loads(line) for line in lines(path)]
        # the process's DP rank: its delayer's
        r = next(e[2] for e in events if e[0] == "dl")
        for e in events:
            ev, t = e[0], e[1]
            if ev == "add":
                out[r, e[2]].setdefault("arrive", t)
            elif ev == "alloc":
                out[r, e[2]]["admit"] = t
            elif ev == "due":
                out[r, e[2]]["write"] = e[3]
            elif ev == "report":
                for req in e[2]:
                    out[r, req].setdefault("report", t)
            elif ev == "resolve":
                resolved[r, e[2]] = t
            elif ev == "dl" and r == 0:
                reasons[",".join(e[4]) or "-"] += 1
    return out, reasons, resolved


def side(run, simulated, logdir=None):
    ranks, t, group, first, name, ctx = ticks(f"{run}/decode/steps", simulated)
    if simulated:
        stamps, reasons, resolved = sim_stamps(logdir)
    else:
        stamps, reasons, resolved = real_stamps(run, ranks, ctx), None, {}
    rows, checks = {}, []
    for resp, (r, req) in name.items():
        o = stamps.get((r, req))
        if (
            not o
            or (r, req) not in first
            or not {"arrive", "admit", "write", "report"} <= set(o)
        ):
            continue
        k = first[r, req]
        fk = k - 1 if k and group[k - 1] and t[r][k - 1] >= o["report"] else k
        o = dict(o, first=t[r][k], fire=t[r][fk], first_k=k, fire_k=fk, rank=r)
        if (r, req) in resolved:
            checks.append(
                resolved[r, req] <= o["fire"] + 1e-9
                and (fk == k or resolved[r, req] >= t[r][fk - 1])
            )
        # ticks waited for admission and for the FIRE, and their mean length
        ts = t[r]
        a0, a1 = bisect.bisect_left(ts, o["arrive"]), bisect.bisect_left(ts, o["admit"])
        o["admit_ticks"] = a1 - a0
        o["fire_ticks"] = fk - bisect.bisect_left(ts, o["report"])
        rows[resp] = o
    return rows, reasons, (sum(checks), len(checks)), t, group


def stages(o, kv):
    p_ret = o["first"] - kv
    pts = [
        p_ret,
        o["arrive"],
        o["admit"],
        o["write"],
        o["report"],
        o["fire"],
        o["first"],
    ]
    return {s: 1000 * (b - a) for s, a, b in zip(STAGES, pts, pts[1:])}


def main(real, sim, out=None):
    R, S = requests(f"{real}/request_split.json"), requests(f"{sim}/request_split.json")
    rr, _, _, rt, rg = side(real, False)
    sr, reasons, check, st, sg = side(sim, True, sim.rstrip("/") + ".spike_log")
    keys = [k for k in sorted(set(R) & set(S)) if R[k][0] in rr and S[k][0] in sr]
    print(
        f"Matched {len(set(R) & set(S))} profiling requests; {len(keys)} with every decode-side stamp on both sides."
    )
    same = sum(rr[R[k][0]]["rank"] == sr[S[k][0]]["rank"] for k in keys)
    print(
        f"On the same decode DP rank in both runs: {same} of {len(keys)} (chance: a quarter)."
    )
    print(
        f"Simulated FIRE tick inferred from the group dummy agrees with the hook's resolve stamp: {check[0]} of {check[1]}.\n"
    )
    data = {}
    for side_name, M, rows in (("real", R, rr), ("sim", S, sr)):
        data[side_name] = {k: stages(rows[M[k][0]], M[k][1]) for k in keys}
        for k in keys:
            data[side_name][k]["kv"] = 1000 * M[k][1]
            data[side_name][k]["ttft"] = 1000 * M[k][2]
            o = rows[M[k][0]]
            data[side_name][k].update(
                admit_ticks=o["admit_ticks"], fire_ticks=o["fire_ticks"]
            )
            d = data[side_name][k]
            # the brief's split of KV landed -> first decode: waiting for the
            # delayer's FIRE (the poll included) and for the next forward
            d["landed>first"] = d["report"] + d["fire"] + d["next"]
            d["landed>fire"] = d["report"] + d["fire"]
    cols = ("kv",) + STAGES + ("landed>first", "landed>fire")
    print("Each stage over the matched requests, ms, real / simulated:\n")
    print("| Stage | p50 | p90 | p99 | mean | sim - real, mean |")
    print("|---|---|---|---|---|---|")
    for c in cols:
        a = [data["real"][k][c] for k in keys]
        b = [data["sim"][k][c] for k in keys]
        print(
            f"| {c} | {pct(a,.5):.0f} / {pct(b,.5):.0f} | {pct(a,.9):.0f} / {pct(b,.9):.0f} | "
            f"{pct(a,.99):.0f} / {pct(b,.99):.0f} | {sum(a)/len(a):.0f} / {sum(b)/len(b):.0f} | {(sum(b)-sum(a))/len(a):+.0f} |"
        )
    print("\nEach run's own top 10% by kv (its own tail), stage means, ms:\n")
    print("| Stage | real tail | sim tail | sim - real |")
    print("|---|---|---|---|")
    n = max(1, len(keys) // 10)
    tails = {s: sorted(keys, key=lambda k: -data[s][k]["kv"])[:n] for s in data}
    for c in cols[:-2] + ("ttft",):
        a = sum(data["real"][k][c] for k in tails["real"]) / n
        b = sum(data["sim"][k][c] for k in tails["sim"]) / n
        print(f"| {c} | {a:.0f} | {b:.0f} | {b-a:+.0f} |")
    print(
        "\nDelayer waits, over the requests that waited (> 0 ticks): ticks waited and ms per tick, real / simulated:\n"
    )
    print(
        "| Wait | requests | ticks p50 | ticks p90 | ms/tick p50 | ms/tick p90 | ms p90 |"
    )
    print("|---|---|---|---|---|---|---|")
    for c, tk in (("admit", "admit_ticks"), ("fire", "fire_ticks")):
        cells = []
        for s in ("real", "sim"):
            w = [data[s][k] for k in keys if data[s][k][tk] > 0]
            cells.append(
                (
                    len(w),
                    pct([x[tk] for x in w], 0.5),
                    pct([x[tk] for x in w], 0.9),
                    pct([x[c] / x[tk] for x in w], 0.5),
                    pct([x[c] / x[tk] for x in w], 0.9),
                    pct([x[c] for x in w], 0.9),
                )
            )
        a, b = cells
        print(
            f"| {c} | {a[0]} / {b[0]} | {a[1]} / {b[1]} | {a[2]} / {b[2]} | {a[3]:.1f} / {b[3]:.1f} | "
            f"{a[4]:.1f} / {b[4]:.1f} | {a[5]:.0f} / {b[5]:.0f} |"
        )
    # tick length over the whole profiling window, by kind
    print(
        "\nDecode ticks in the profiling window: count, group dummies, tick length p50 / p90 ms (real / simulated):"
    )
    for s, t, g, rows, M in (("real", rt, rg, rr, R), ("sim", st, sg, sr, S)):
        a = min(rows[M[k][0]]["first"] - M[k][1] for k in keys)
        b = max(rows[M[k][0]]["first"] for k in keys)
        ts = t[0]
        i, j = bisect.bisect_left(ts, a), bisect.bisect_left(ts, b)
        d = [1000 * (ts[x + 1] - ts[x]) for x in range(i, j - 1)]
        dg = [1000 * (ts[x + 1] - ts[x]) for x in range(i, j - 1) if g[x]]
        print(
            f"- {s}: {j - i} ticks over {b - a:.0f} s, {sum(g[i:j])} group dummies; "
            f"tick p50 {pct(d,.5):.1f} p90 {pct(d,.9):.1f} ms; group dummy p50 {pct(dg,.5):.1f} ms"
        )
    if reasons:
        print(
            "\nSimulated delayer outcomes on decode rank 0 (whole run):",
            dict(reasons.most_common()),
        )
    if out:
        with open(out, "w") as f:
            json.dump(
                {
                    s: {"|".join(map(str, k)): v for k, v in d.items()}
                    for s, d in data.items()
                },
                f,
            )


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(
        a[0],
        a[1],
        sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None,
    )
