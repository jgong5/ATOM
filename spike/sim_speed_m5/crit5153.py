# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""crit5153.py TRACE_DIR START END [--json OUT]: the critical path of a simulated run over
[START, END] (ISO ...Z, or epoch seconds), from _trace5153's lines, split by process and segment.

The walk starts at the last request the clock authority served before END that made a grant, and
goes back one hop at a time. A hop ends at a served request Q from LP B and starts where B took
the grant it held before it sent that request:
  transport down  the grant's put on the serve side -> B took it (R)
  LP work         B took it -> B sent the request (S), less its settle waits in between
  message wait    B's blocking settle waits in that span (released frames not yet arrived)
  transport up    B sent it -> it reached submit
  CA queue        reached submit -> took the serve lock
  CA serve        took the lock -> replies put
The hop before is the request that released B's grant. With no LP-side lines (atomesh's router)
a hop's LP work runs from the grant's put to the request's arrival and holds both transports.
Hops are contiguous, so the segments add up to the span walked; the walk stops at START.
Prints one table by LP group and one by process: seconds, share of the span, and seconds per
simulated second (the span's grant advance).
"""

import collections
import glob
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

SEGS = ("lp_work", "msg_wait", "transport", "ca_queue", "ca_serve")


def when(s: str) -> float:
    s = s.strip().rstrip(";,")
    try:
        return float(s)
    except ValueError:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def aiperf_window(log: str) -> tuple[float, float]:
    """The aiperf window as #4921 times it: "Phase warmup started" to "Phase profiling complete", in the
    log's own stamps (UTC in the container), to the millisecond."""
    ph = {}
    for line in open(log, errors="replace"):
        e = re.search(r"Phase (warmup|profiling) \(\w+\) (started|complete)", line)
        if e and e.groups() not in ph:
            ph[e.groups()] = line[:23]
    t0 = ph.get(("warmup", "started")) or ph.get(("profiling", "started"))
    t1 = ph.get(("profiling", "complete"))
    if t0 is None or t1 is None:
        sys.exit(f"{log}: no warmup start or profiling complete line")
    f = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    return f(t0), f(t1)


def num(s: str) -> float:
    s = s.strip("'\"")
    return {"inf": math.inf, "+inf": math.inf, "-inf": -math.inf}.get(s, None) if s in ("inf", "+inf", "-inf") else float(s)


def load(d: str):
    Q, S, R, M = [], collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    proc = {}  # addr -> "pid argv"
    K = collections.defaultdict(list)  # pid -> [(t, ident, stack)]: samples of every thread
    OWN, PID = {}, {}  # pid -> {thread ident: the address it sends for}; address -> pid
    for f in glob.glob(os.path.join(d, "*.trace")):
        pid, argv = os.path.basename(f).split(".")[0], ""
        owners, stacks = {}, {}
        with open(f, errors="replace") as fh:
            for line in fh:
                p = line.split()
                if not p:
                    continue
                k = p[0]
                try:
                    if k == "Q":
                        grants = [(a, num(g)) for a, _, g in (x.rpartition("=") for x in p[7:])]
                        Q.append((float(p[1]), float(p[2]), float(p[3]), p[4], p[5], grants))
                        proc.setdefault(p[4], f"{pid}(CA side)")
                    elif k == "S":
                        S[p[2]].append((float(p[1]), p[3]))
                    elif k == "R":
                        R[p[3]].append((float(p[1]), float(p[2]), num(p[4])))
                    elif k == "M":
                        M[p[3]].append((float(p[1]), float(p[2])))
                    elif k == "B":
                        proc[p[2]] = f"{pid} {argv}"
                        PID[p[2]] = pid
                    elif k == "O":
                        owners[p[2]] = p[3]
                    elif k == "D":
                        stacks[p[1]] = p[2] if len(p) > 2 else ""
                    elif k == "P":
                        argv = os.path.basename(p[3]) if len(p) > 3 else ""
                        argv = " ".join(p[3:6])[-60:]
                except (ValueError, IndexError):
                    continue  # a line cut by the process's end
        OWN[pid] = owners
    PPID = {}  # pid -> its parent's pid, from compass/core/_sample5153.py's <pid>.stk files
    CPU = collections.defaultdict(list)  # pid -> [(t, cpu_s)]
    WR = collections.defaultdict(list)  # pid -> [(t, ident, name, calls, secs)]: _sample5153 wrap timers, cumulative
    for f in glob.glob(os.path.join(d, "*.stk")):
        pid, stacks = os.path.basename(f).split(".")[0], {}
        with open(f, errors="replace") as fh:
            for line in fh:
                p = line.split()
                try:
                    if p[0] == "K":
                        K[pid].append((float(p[1]), p[2], p[3]))
                    elif p[0] == "C":
                        CPU[pid].append((float(p[1]), float(p[2])))
                    elif p[0] == "W":
                        WR[pid].append((float(p[1]), p[2], p[3], int(p[4]), float(p[5])))
                    elif p[0] == "D":
                        stacks[p[1]] = p[2] if len(p) > 2 else ""
                    elif p[0] == "P":
                        PPID[pid] = p[3]
                except (ValueError, IndexError):
                    continue
        K[pid] = sorted((t, ident, stacks.get(sid, "?")) for t, ident, sid in K[pid])
    Q.sort(key=lambda q: q[2])
    for x in (S, R, M):
        for v in x.values():
            v.sort()
    load.CPU = CPU
    load.WR = WR
    return Q, S, R, M, proc, K, OWN, PID, PPID


#: A leaf frame where a thread blocks (its C call does not show): waiting, not working.
IDLE_LEAF = re.compile(
    r"(threading\.py:(wait|_wait_for_tstate_lock|join)|queue\.py:get|selectors\.py:select"
    r"|socket\.py:(readinto|accept)|connection\.py:_recv\w*|runtime\.py:poll|poll\.py:poll"
    r"|base_events\.py:_run_once|thread\.py:_worker|utils/garbage\.py:run|loop\.py:select"
    r"|loop\.py:place)$"
)


def idle(stack: str) -> bool:
    return bool(IDLE_LEAF.search(stack.rsplit(";", 1)[-1]))


def group(addr: str) -> str:
    return re.sub(r"\d+", "N", addr)


def main(argv):
    if argv[2] == "--aiperf":
        d, (t0, t1) = argv[1], aiperf_window(argv[3])
    else:
        d, t0, t1 = argv[1], when(argv[2]), when(argv[3])
    print(f"window {datetime.fromtimestamp(t0, timezone.utc):%FT%T.%f}Z .. {datetime.fromtimestamp(t1, timezone.utc):%T.%f}Z ({t1 - t0:.3f} s)")
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    Q, S, R, M, proc, K, OWN, PID, PPID = load(d)
    kt = {p: [x[0] for x in v] for p, v in K.items()}
    kids = collections.defaultdict(list)  # pid -> its child processes that were sampled (model runners)
    for p, pp in PPID.items():
        kids[pp].append(p)
    # group -> (role, idle, stack) -> samples taken in the group's critical-path LP work; role "owner" is the
    # LP's clock owner, "other" any other thread of its process
    on_path = collections.defaultdict(collections.Counter)
    # The k-th request each address sent <-> the k-th the CA served from it; the k-th grant the
    # CA made it <-> the k-th reply it took.
    req_k, grant_of = collections.Counter(), {}  # Q index -> its k; (addr, j) -> Q index of its j-th grant
    q_k = [0] * len(Q)
    gcount = collections.Counter()
    grants_by = collections.defaultdict(list)  # addr -> [(t_done, Q index)]
    for i, (ta, tl, td, a, kind, grants) in enumerate(Q):
        q_k[i] = req_k[a]
        req_k[a] += 1
        for b, g in grants:
            grants_by[b].append((td, i, g))
    have_lp = {a for a in R if R[a]}
    mism = collections.Counter()
    for a in have_lp:
        if len(R[a]) != len(grants_by[a]):
            mism[a] = (len(R[a]), len(grants_by[a]))
        if len(S[a]) != req_k[a]:
            mism[a + ":S"] = (len(S[a]), req_k[a])

    import bisect

    gt = {a: [x[0] for x in v] for a, v in grants_by.items()}
    rt = {a: [x[1] for x in v] for a, v in R.items()}

    seg = collections.defaultdict(lambda: dict.fromkeys(SEGS, 0.0))  # by addr
    hops = collections.Counter()
    first = next((i for i in range(len(Q) - 1, -1, -1) if Q[i][2] <= t1 and Q[i][5]), None)
    if first is None:
        sys.exit("no served request with a grant before END")
    tail = t1 - Q[first][2]
    i, g_end, g_start = first, max(g for _, g in Q[first][5] if g < math.inf), None
    span_lo = None

    def add(a, s, lo, hi):
        lo2 = max(lo, t0)
        if hi > lo2:
            seg[a][s] += hi - lo2

    while True:
        ta, tl, td, b, kind, grants = Q[i]
        add("CA", "ca_serve", tl, td)
        add("CA", "ca_queue", ta, tl)
        if ta <= t0:
            span_lo = t0
            break
        k = q_k[i]
        if b in have_lp and k < len(S[b]):
            ts = S[b][k][0]
            add(b, "transport", ts, ta)
            # B's last reply taken before it sent this request
            j = bisect.bisect_right(rt[b], ts) - 1
            if j < 0:
                span_lo = ts
                break
            tcall, tgot, g = R[b][j]
            # its grant: the j-th the CA made B
            if j >= len(grants_by[b]):
                span_lo = tgot
                break
            gtd, gi, gg = grants_by[b][j]
            waits = sum(max(0.0, min(e, ts) - max(s0, tgot, t0)) for s0, e in M.get(b, ()) if e > tgot and s0 < ts)
            add(b, "msg_wait", 0.0, 0.0)
            seg[b]["msg_wait"] += waits
            add(b, "lp_work", tgot, ts)
            seg[b]["lp_work"] -= waits
            pb = PID.get(b)
            if pb in kt:
                lo, hi = bisect.bisect_left(kt[pb], max(tgot, t0)), bisect.bisect_right(kt[pb], ts)
                own = OWN.get(pb, {})
                for _, ident, st in K[pb][lo:hi]:
                    role = "owner" if own.get(ident) == b else "other"
                    on_path[group(b)][(role, idle(st), st)] += 1
            for pk in kids.get(pb, ()):
                if pk in kt:
                    lo, hi = bisect.bisect_left(kt[pk], max(tgot, t0)), bisect.bisect_right(kt[pk], ts)
                    for _, ident, st in K[pk][lo:hi]:
                        on_path[group(b)][("child", idle(st), st)] += 1
            add(b, "transport", gtd, tgot)
        else:
            j = bisect.bisect_right(gt.get(b, []), ta) - 1
            if j < 0:
                span_lo = ta
                break
            gtd, gi, gg = grants_by[b][j]
            add(b, "lp_work", gtd, ta)
        hops[b] += 1
        g_start = gg
        if gtd <= t0:
            span_lo = t0
            break
        i = gi
    span = t1 - max(span_lo, t0)
    sim = (g_end - g_start) if g_start is not None and g_end < math.inf else float("nan")
    rows = []
    for a, v in seg.items():
        rows.append((a, v))

    def table(key, title):
        agg = collections.defaultdict(lambda: dict.fromkeys(SEGS, 0.0))
        hp = collections.Counter()
        for a, v in rows:
            kk = key(a)
            for s in SEGS:
                agg[kk][s] += v[s]
            hp[kk] += hops[a]
        print(f"\n{title}: span {span:.1f} s wall (tail after the last grant {tail:.2f} s), "
              f"{sim:.2f} sim s, {span / sim if sim == sim and sim else float('nan'):.3f} wall s per sim s, "
              f"{sum(hops.values())} hops")
        print(f"{'':28s}" + "".join(f"{s:>11s}" for s in SEGS) + f"{'total':>10s}{'share':>8s}{'s/sim-s':>9s}{'hops':>8s}")
        tot = dict.fromkeys(SEGS, 0.0)
        for kk, v in sorted(agg.items(), key=lambda x: -sum(x[1].values())):
            t = sum(v.values())
            for s in SEGS:
                tot[s] += v[s]
            print(f"{kk[:28]:28s}" + "".join(f"{v[s]:11.1f}" for s in SEGS)
                  + f"{t:10.1f}{t / span:8.1%}{t / sim if sim else float('nan'):9.3f}{hp[kk]:8d}")
        t = sum(tot.values())
        print(f"{'sum':28s}" + "".join(f"{tot[s]:11.1f}" for s in SEGS) + f"{t:10.1f}{t / span:8.1%}")
        print(f"{'share':28s}" + "".join(f"{tot[s] / span:11.1%}" for s in SEGS))
        return agg

    by_group = table(group, "by LP group")
    by_proc = table(lambda a: "CA" if a == "CA" else f"{proc.get(a, '?').split()[0]} {group(a)}", "by process")
    # CPU seconds per simulated second over the window, by LP group as g08's lpsum.py groups them: an LP's
    # process; "runner-<group>" its children; "client" the traffic LP's process and its children; the rest
    # "other". The CA is in whichever process serves it (the frontend's here).
    CPU = load.CPU
    grp_of = {}
    for a, p in PID.items():
        grp_of.setdefault(p, "client" if group(a) == "traffic" else group(a))
    for p, pp in PPID.items():
        if p not in grp_of and pp in grp_of:
            grp_of[p] = "client" if grp_of[pp] == "client" else f"runner-{grp_of[pp]}"
    def cpu_at(v, t):
        i = bisect.bisect_left([x[0] for x in v], t)
        return v[min(i, len(v) - 1)][1] if v else 0.0
    cpu_g = collections.Counter()
    for p, v in CPU.items():
        if v and v[-1][0] >= t0 and v[0][0] <= t1:
            cpu_g[grp_of.get(p, "other")] += cpu_at(v, t1) - cpu_at(v, t0)
    if cpu_g:
        tot = sum(cpu_g.values())
        print(f"\nCPU s per sim s over the window: total {tot / sim:.3f} (parallelism {tot / span:.2f}): "
              + ", ".join(f"{g} {c / sim:.3f}" for g, c in cpu_g.most_common()))
    WR = getattr(load, "WR", {})
    if WR:
        owners = {p: set(o) for p, o in OWN.items()}
        wr = collections.defaultdict(lambda: [0, 0.0, 0.0])  # (group, name) -> calls, secs, owner secs
        for p, v in WR.items():
            last = {}
            for t, ident, name, calls, secs in v:  # cumulative: value at t1 less value at t0
                a = last.setdefault((ident, name), [None, None])
                if t <= t0:
                    a[0] = (calls, secs)
                if t <= t1:
                    a[1] = (calls, secs)
            for (ident, name), (a0, a1) in last.items():
                if a1 is None:
                    continue
                c0, s0 = a0 or (0, 0.0)
                row = wr[(grp_of.get(p, "other"), name)]
                row[0] += a1[0] - c0
                row[1] += a1[1] - s0
                if ident in owners.get(p, ()):
                    row[2] += a1[1] - s0
        print("\nwrapped calls over the window (_sample5153 COMPASS_TRACE_WRAP, exact wall):"
              "\n  group                     name                                         calls     secs  owner_s  s/sim-s")
        for (g, name), (c, s, o) in sorted(wr.items(), key=lambda x: -x[1][1]):
            print(f"  {g:25s} {name[:44]:44s} {c:9d} {s:8.1f} {o:8.1f} {s / sim:8.4f}")
    busy = sum(q[2] - q[1] for q in Q if t0 <= q[1] <= t1)
    print(f"\nCA serve busy {busy:.1f} s of {t1 - t0:.1f} s window ({busy / (t1 - t0):.1%}); "
          f"{sum(1 for q in Q if t0 <= q[0] <= t1)} requests served in the window")
    def tops(c, n, k_incl, k_leaf, skip=()):
        incl, leaf = collections.Counter(), collections.Counter()
        for st, m in c.items():
            fr = st.split(";")
            for x in set(fr):
                incl[x] += m
            leaf[fr[-1]] += m
        whole = sum(c.values())  # frames in every sample of this subset say nothing: left out
        for x, m in [x for x in incl.most_common(k_incl + 40) if not (skip and x[1] == whole)][:k_incl]:
            print(f"    {m / n:6.1%}  {x}")
        print("   leaf:")
        for x, m in leaf.most_common(k_leaf):
            print(f"    {m / n:6.1%}  {x}")

    for gname, c in sorted(on_path.items(), key=lambda x: -sum(x[1].values())):
        own = {k: m for k, m in c.items() if k[0] == "owner"}
        n = sum(own.values())
        if not n:
            continue
        busy = collections.Counter({st: m for (r, i, st), m in own.items() if not i})
        wait = collections.Counter({st: m for (r, i, st), m in own.items() if i})
        oth = collections.Counter({st: m for (r, i, st), m in c.items() if r == "other" and not i})
        kid = collections.Counter({st: m for (r, i, st), m in c.items() if r == "child" and not i})
        nb, nw, no, nk = sum(busy.values()), sum(wait.values()), sum(oth.values()), sum(kid.values())
        print(f"\n{gname}: {n} clock-owner samples in its critical-path LP work: busy {nb / n:.1%}, blocked "
              f"{nw / n:.1%}; other threads of the process busy in {no} samples ({no / n:.2f} per owner sample), "
              f"child processes' threads busy in {nk} ({nk / n:.2f} per owner sample)")
        if nb:
            print(f"  owner busy ({nb}), inclusive, share of owner samples:")
            tops(busy, n, 20, 10, skip=True)
        if nw:
            print(f"  owner blocked ({nw}), inclusive:")
            tops(wait, n, 10, 5, skip=True)
        if no:
            print(f"  other threads busy ({no}), inclusive, per owner sample:")
            tops(oth, n, 20, 10, skip=True)
        if nk:
            print(f"  child processes busy ({nk}), inclusive, per owner sample:")
            tops(kid, n, 25, 12, skip=True)
    if out_json and on_path:
        with open(out_json + ".folded", "w") as fh:
            for gname, c in on_path.items():
                for (role, i, st), m in c.items():
                    fh.write(f"{gname};{role}{'-blocked' if i else ''};{st} {m}\n")
    if mism:
        print("count mismatches (LP side vs CA side):", dict(list(mism.items())[:10]))
    if out_json:
        json.dump({"span_s": span, "sim_s": sim, "tail_s": tail, "hops": dict(hops),
                   "by_addr": {a: v for a, v in rows}, "by_group": by_group, "ca_busy_s": busy,
                   "mismatch": {k: list(v) for k, v in mism.items()}}, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
