# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""crit.py RUN [--json OUT]: one traced K2P run's critical path, its calls and its CPU, by role (jgong5/ATOM#5855).

RUN is a spike/timed.sh run of queue.sh's `trace` setting: RUN/frames holds _trace5855's <pid>.trace and
_sample5855's <pid>.stk files, RUN/sim the run (its aiperf.log, client_wall.json). Stdlib only.

The window is aiperf's, "Phase warmup started" to "Phase profiling complete" (#4921's spike/window.py), split at
"Phase profiling started" into warmup and profiling. Outside it, the client's own wall: launch to warmup (pre) and
profiling complete to return (post).

**Critical path** (#5151's crit5153.py walk): from the last request the authority served before the window's end that
made a grant, back one hop at a time. A hop ends at a request Q of LP B and starts where B took the grant it held:
  transport   the grant's put -> B took it, and B's send -> Q reached the serve side
  lp_work     B took the grant -> B sent Q, less msg_wait
  msg_wait    B's blocking settle polls in that span (released frames not yet on its socket)
  ca_queue    Q reached the serve side -> took its lock;  ca_serve  took it -> replies put
The hop before is the request whose serving made B's grant. An LP with no LP-side lines (atomesh's router) has its
LP work from the grant's put to the request's arrival, both transports in it.

**Calls.** Each reply B took is a call. Silent: it released no message and B logged no send before its next request
(local steps included). Re-ask: silent, and that next request asks the same kind, target and daemon deadline as the
one before it. Zero-advance: its grant equals B's previous grant. Local steps are the grants B answered itself below a
ceiling and reported with its next request; silent steps are those no send followed. On the path, a hop is silent
when the grant it started from answered an NER (an idle point or a timer) and the call was silent: a silent TAR's
grant ends an event the LP priced, which may change its own state, so its hop counts as work.

**Roles**: engine-P-pp0 the P head, engine-P-pp<k> P stage k, engine-D the D engine, mooncake_store the Store,
frontend-P / frontend-D, router, traffic the client, CA the authority. A process's CPU (_sample5855's C lines) goes to
the role of the LP it binds, or "<role> workers" for its children (stage workers, D TP workers).

**On-path stacks**: the clock-owner thread's samples inside each on-path hop's LP work, busy (leaf not a blocking
wait) or blocked, with the inclusive share of each frame and of the named functions in NAMED.
"""

import bisect
import collections
import glob
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

SEGS = ("lp_work", "msg_wait", "transport", "ca_queue", "ca_serve")
PHASES = ("warmup", "profiling")
NAMED = (
    "spans_average",
    "_get_price",
    "first_done",
    "project_ps",
    "settle_ps",
    "_next_stop",
    "pd_note",
    "mooncake_store_server.py",
    "drain",
    "_poll_kv_transfer_progress",
    "process_completions",
    "take_grant",
    "_ca_send",
    "settle",
    "_step_through",
    "encode",
    "decode",
    "tokeniz",
    "gc",
    "prometheus",
    "metrics.py",
    "scheduler.py",
    "stage_stream.py",
    "_ipc_forward",
    "fe_fastpaths.py",
    "starlette",
    "json",
)
IDLE_LEAF = re.compile(
    r"(threading\.py:(wait|_wait_for_tstate_lock|join)|queue\.py:get|selectors\.py:select"
    r"|socket\.py:(readinto|accept)|connection\.py:_recv\w*|runtime\.py:poll|poll\.py:poll"
    r"|base_events\.py:_run_once|thread\.py:_worker|utils/garbage\.py:run|loop\.py:select"
    r"|loop\.py:place|service\.py:get|service\.py:recv|stream\.py:get|stream\.py:_receive)$"
)
UTC = timezone.utc
#: Each busy clock-owner sample goes to the first bucket that matches: (name, frames anywhere in the stack, leaf
#: file parts). The first three are the hot spots #5758's profiles name; "logging" is a log record written on the
#: clock owner's thread; "pp_handoff" a pipeline stage's IPC handoff (taking its input's frame, freeing the slot,
#: sending its output's); "pp_forward" the rest of a stage's forward call, to its worker and its clock work;
#: "stream_write" a decode frontend's write of one streamed chunk; "clock" is the LP side of a call.
BUCKETS = (
    ("store_get_price", ("transfer.py:spans_average", ":_get_price"), ()),
    ("kv_projection", (":first_done", ":project_ps", ":settle_ps", ":_next_stop"), ()),
    ("store_model", ("mooncake_store_server.py",), ()),
    ("logging", ("logging/__init__.py",), ()),
    (
        "pp_handoff",
        (
            "runner/pp_send.py:_ipc_send",
            "runner/pp_send.py:_ipc_receive",
            "runner/pp_send.py:_ipc_free",
        ),
        (),
    ),
    ("pp_forward", ("runner/pp_send.py:_ipc_forward",), ()),
    ("stream_write", ("fe_fastpaths.py:send_chunk_fast",), ()),
    ("tokenize", ("tokeniz", "token_ids"), ()),
    ("metrics", ("prometheus", "run/metrics.py"), ()),
    (
        "clock",
        (),
        (
            "core/runtime.py",
            "clock_transport/",
            "core/clock/",
            "core/loop.py",
            "core/carriers.py",
        ),
    ),
)


def bucket(st: str) -> str:
    leaf = st.rsplit(";", 1)[-1]
    for name, anywhere, leaves in BUCKETS:
        if any(x in st for x in anywhere) or any(x in leaf for x in leaves):
            return name
    return "other"


def role(addr: str) -> str:
    lp = addr.split("/")[0]
    if lp == "CA":
        return "authority"
    m = re.match(r"engine-P\d*-pp(\d+)$", lp)
    if m:
        return "P head" if m[1] == "0" else f"P stage {m[1]}"
    for pre, name in (
        ("engine-P", "P engine"),
        ("engine-D", "D engine"),
        ("frontend-P", "P frontend"),
        ("frontend-D", "D frontend"),
        ("mooncake_store", "Store"),
        ("traffic", "client"),
        ("router", "router"),
    ):
        if lp.startswith(pre):
            return name
    return lp


def num(s: str):
    return None if s == "-" else float(s)


def load(d: str):
    Q, S, R, M = (
        [],
        collections.defaultdict(list),
        collections.defaultdict(list),
        collections.defaultdict(list),
    )
    PID, ARGV, OWN, ca_pid = {}, {}, collections.defaultdict(dict), None
    for f in glob.glob(os.path.join(d, "*.trace")):
        pid = os.path.basename(f).split(".")[0]
        with open(f, errors="replace") as fh:
            for line in fh:
                p = line.split()
                if not p:
                    continue
                try:
                    k = p[0]
                    if k == "Q":
                        g = []
                        for x in p[7:]:
                            a, _, gn = x.rpartition("=")
                            gv, _, n = gn.rpartition(":")
                            g.append((a, float(gv), int(n)))
                        Q.append((float(p[1]), float(p[2]), float(p[3]), p[4], p[5], g))
                        ca_pid = pid
                    elif k == "S":
                        S[p[2]].append(
                            (
                                float(p[1]),
                                p[3],
                                num(p[4]),
                                num(p[5]),
                                int(p[6]),
                                int(p[7]),
                                int(p[8]),
                                int(p[9]),
                            )
                        )
                    elif k == "R":
                        R[p[3]].append(
                            (float(p[1]), float(p[2]), num(p[4]), int(p[5]), num(p[6]))
                        )
                    elif k == "M":
                        M[p[3]].append((float(p[1]), float(p[2])))
                    elif k == "B":
                        PID[p[2]] = pid
                    elif k == "O":
                        OWN[pid][p[2]] = p[3]
                    elif k == "P":
                        ARGV[pid] = " ".join(p[3:])[:160]
                except (ValueError, IndexError):
                    continue  # a line cut by the process's end
    K, CPU, PPID, STK = {}, collections.defaultdict(list), {}, {}
    for f in glob.glob(os.path.join(d, "*.stk")):
        pid, stacks, ks = os.path.basename(f).split(".")[0], {}, []
        with open(f, errors="replace") as fh:
            for line in fh:
                p = line.split()
                try:
                    if p[0] == "K":
                        ks.append((float(p[1]), p[2], int(p[3])))
                    elif p[0] == "C":
                        CPU[pid].append((float(p[1]), float(p[2])))
                    elif p[0] == "D":
                        stacks[int(p[1])] = p[2] if len(p) > 2 else ""
                    elif p[0] == "P":
                        PPID[pid] = p[3]
                        ARGV.setdefault(pid, " ".join(p[4:])[:160])
                except (ValueError, IndexError):
                    continue
        ks.sort()
        K[pid], STK[pid] = ks, stacks
    Q.sort(key=lambda q: q[2])
    for x in (S, R, M):
        for v in x.values():
            v.sort()
    return Q, S, R, M, PID, ARGV, OWN, ca_pid, K, CPU, PPID, STK


def window(run: str):
    """aiperf's phases from #4921's spike/window.py, and the client's launch and return."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))
    import window as w  # spike/window.py

    sim = os.path.join(run, "sim")
    ph = w.phases(w.aiperf_log(sim))
    t = {k: v.replace(tzinfo=UTC).timestamp() for k, v in ph.items()}
    with open(os.path.join(sim, "client_wall.json")) as fh:
        cw = json.load(fh)
    return {
        "client_start": cw["start"],
        "warmup": t[("warmup", "started")],
        "profiling": t[("profiling", "started")],
        "end": t[("profiling", "complete")],
        "client_end": cw["end"],
    }


def main(argv):
    run = argv[1]
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    W = window(run)
    t0, p0, t1 = W["warmup"], W["profiling"], W["end"]
    Q, S, R, M, PID, _, OWN, ca_pid, K, CPU, PPID, STK = load(
        os.path.join(run, "frames")
    )
    print(
        f"run {run}: window {datetime.fromtimestamp(t0, UTC):%FT%T.%f}Z .. {datetime.fromtimestamp(t1, UTC):%T.%f}Z"
        f" ({t1 - t0:.1f} s: warmup {p0 - t0:.1f}, profiling {t1 - p0:.1f}); client pre-window "
        f"{t0 - W['client_start']:.1f} s, post-window {W['client_end'] - t1:.1f} s"
    )

    # simulated time at a wall time: the largest finite grant put by then
    qt, gmax, m = [], [], -math.inf
    for q in Q:
        for _, g, _ in q[5]:
            if g < math.inf and g > m:
                m = g
        qt.append(q[2])
        gmax.append(m)

    def sim_at(t):
        i = bisect.bisect_right(qt, t) - 1
        return gmax[i] if i >= 0 else 0.0

    spans = {"warmup": (t0, p0), "profiling": (p0, t1)}
    simph = {ph: sim_at(b) - sim_at(a) for ph, (a, b) in spans.items()}
    simph["window"] = sum(simph.values())
    wallph = {ph: b - a for ph, (a, b) in spans.items()}
    wallph["window"] = t1 - t0

    # ---- the walk ----
    req_k, q_k = collections.Counter(), [0] * len(Q)
    grants_by = collections.defaultdict(list)  # addr -> [(t_done, Q index, G, nrel)]
    for i, (ta, tl, td, a, kind, grants) in enumerate(Q):
        q_k[i] = req_k[a]
        req_k[a] += 1
        for b, g, n in grants:
            grants_by[b].append((td, i, g, n))
    have_lp = {a for a in R if R[a]}
    mism = {a: (len(S[a]), req_k[a]) for a in have_lp if len(S[a]) != req_k[a]}
    rt = {a: [x[1] for x in v] for a, v in R.items()}
    gt = {a: [x[0] for x in v] for a, v in grants_by.items()}
    m_s = {a: [x[0] for x in v] for a, v in M.items()}
    m_e = {a: [x[1] for x in v] for a, v in M.items()}

    def polls(b, lo, hi):
        """B's settle polls inside [lo, hi], cut to it (one owner thread: they do not overlap)."""
        if b not in M:
            return []
        i0, i1 = bisect.bisect_right(m_e[b], lo), bisect.bisect_left(m_s[b], hi)
        return [(max(s0, lo), min(e, hi)) for s0, e in M[b][i0:i1]]

    kt = {p: [x[0] for x in v] for p, v in K.items()}
    kids = collections.defaultdict(list)
    for p, pp in PPID.items():
        kids[pp].append(p)

    seg = {
        ph: collections.defaultdict(lambda: dict.fromkeys(SEGS, 0.0)) for ph in PHASES
    }
    hops = {ph: collections.Counter() for ph in PHASES}
    silent_on = {
        ph: collections.defaultdict(lambda: [0, 0, 0.0, 0.0]) for ph in PHASES
    }  # hops, re-asks, s, s re-ask
    # (role, phase, silent) -> (who, idle, stack) -> samples; and that key's on-path LP work seconds
    on_path = collections.defaultdict(collections.Counter)
    lpw_on = collections.Counter()

    # (phase, role, silent) -> segment -> on-path seconds of the hops of that role, the CA's included
    path_rs = collections.defaultdict(lambda: dict.fromkeys(SEGS, 0.0))

    def add(a, s, lo, hi, into):
        for ph, (a0, a1) in spans.items():
            d = min(hi, a1) - max(lo, a0)
            if d > 0:
                seg[ph][a][s] += d
                into[ph][s] += d

    first = next(
        (i for i in range(len(Q) - 1, -1, -1) if Q[i][2] <= t1 and Q[i][5]), None
    )
    i = first
    while True:
        ta, tl, td, b, _, grants = Q[i]
        cost = {ph: dict.fromkeys(SEGS, 0.0) for ph in PHASES}
        add("CA", "ca_serve", tl, td, cost)
        add("CA", "ca_queue", ta, tl, cost)
        if ta <= t0:
            break
        k = q_k[i]
        silent = reask = False
        if b in have_lp and k < len(S[b]):
            ts = S[b][k][0]
            add(b, "transport", ts, ta, cost)
            # B's last reply before it sent Q, and the grant put last before B took it (matched by time:
            # a refusal or a finish carries no grant)
            j = bisect.bisect_right(rt[b], ts) - 1
            if j < 0:
                break
            tcall, tgot, g, nrel, _ = R[b][j]
            jg = bisect.bisect_right(gt.get(b, []), tgot) - 1
            if jg < 0:
                break
            gtd, gi, _, _ = grants_by[b][jg]
            waits = polls(b, tgot, ts)
            for s0, e in waits:
                add(b, "msg_wait", s0, e, cost)
            add(b, "lp_work", tgot, ts, cost)
            for s0, e in waits:  # lp_work less the waits
                for ph, (a0, a1) in spans.items():
                    d = min(e, a1) - max(s0, a0)
                    if d > 0:
                        seg[ph][b]["lp_work"] -= d
                        cost[ph]["lp_work"] -= d
            add(b, "transport", gtd, tgot, cost)
            nxt, prev = S[b][k], (S[b][k - 1] if k > 0 else None)
            silent = nrel == 0 and nxt[4] == 0 and prev is not None and prev[1] == "NER"
            reask = silent and prev is not None and nxt[1:4] == prev[1:4]
            pb = PID.get(b)
            ph_of = "profiling" if ts > p0 else "warmup"
            key = (role(b), ph_of, silent)
            lpw_on[key] += max(0.0, ts - max(tgot, t0)) - sum(
                max(0.0, e - max(s0, t0)) for s0, e in waits
            )
            if pb in kt:
                lo, hi = bisect.bisect_left(kt[pb], max(tgot, t0)), bisect.bisect_right(
                    kt[pb], ts
                )
                own = OWN.get(pb, {})
                for _, ident, sid in K[pb][lo:hi]:
                    st = STK[pb].get(sid, "?")
                    who = "owner" if own.get(ident) == b else "other"
                    on_path[key][
                        (who, bool(IDLE_LEAF.search(st.rsplit(";", 1)[-1])), st)
                    ] += 1
            for pk in kids.get(pb, ()):
                if pk in kt:
                    lo, hi = bisect.bisect_left(
                        kt[pk], max(tgot, t0)
                    ), bisect.bisect_right(kt[pk], ts)
                    for _, ident, sid in K[pk][lo:hi]:
                        st = STK[pk].get(sid, "?")
                        on_path[key][
                            ("child", bool(IDLE_LEAF.search(st.rsplit(";", 1)[-1])), st)
                        ] += 1
        else:
            j = bisect.bisect_right(gt.get(b, []), ta) - 1
            if j < 0:
                break
            gtd, gi, _, _ = grants_by[b][j]
            add(b, "lp_work", gtd, ta, cost)
        hop_ph = "profiling" if ta > p0 else "warmup"
        hops[hop_ph][b] += 1
        if silent:
            silent_on[hop_ph][role(b)][0] += 1
            silent_on[hop_ph][role(b)][1] += reask
            for ph in PHASES:  # the seconds fall in each phase they cover
                silent_on[ph][role(b)][2] += sum(cost[ph].values())
                silent_on[ph][role(b)][3] += sum(cost[ph].values()) if reask else 0.0
        for ph in PHASES:
            for sg, v in cost[ph].items():
                path_rs[(ph, role(b), silent)][sg] += v
        if gtd <= t0 or gi >= i:  # the walk only goes back
            break
        i = gi

    # ---- tables ----
    J = {"window": W, "wall": wallph, "sim": simph, "mismatch": mism}

    def by(keyf, ph_list):
        agg = collections.defaultdict(lambda: dict.fromkeys(SEGS, 0.0))
        hp = collections.Counter()
        for ph in ph_list:
            for a, v in seg[ph].items():
                kk = keyf(a)
                for s in SEGS:
                    agg[kk][s] += v[s]
                hp[kk] += hops[ph][a]
        return agg, hp

    def table(title, keyf, ph_list):
        agg, hp = by(keyf, ph_list)
        wall = sum(wallph[p] for p in ph_list)
        sim = sum(simph[p] for p in ph_list)
        tot = dict.fromkeys(SEGS, 0.0)
        print(
            f"\n{title}: {wall:.1f} wall s, {sim:.1f} sim s, {wall / sim:.3f} wall s per sim s, "
            f"{sum(hp.values())} hops"
        )
        print(
            f"{'':26s}"
            + "".join(f"{s:>10s}" for s in SEGS)
            + f"{'total':>9s}{'share':>8s}{'s/sim-s':>9s}"
            f"{'hops':>9s}"
        )
        rows = {}
        for kk, v in sorted(agg.items(), key=lambda x: -sum(x[1].values())):
            t = sum(v.values())
            for s in SEGS:
                tot[s] += v[s]
            rows[kk] = {**v, "total": t, "hops": hp[kk]}
            print(
                f"{kk[:26]:26s}"
                + "".join(f"{v[s]:10.1f}" for s in SEGS)
                + f"{t:9.1f}{t / wall:8.1%}"
                f"{t / sim:9.4f}{hp[kk]:9d}"
            )
        t = sum(tot.values())
        print(
            f"{'sum':26s}"
            + "".join(f"{tot[s]:10.1f}" for s in SEGS)
            + f"{t:9.1f}{t / wall:8.1%}"
        )
        print(f"{'share':26s}" + "".join(f"{tot[s] / wall:10.1%}" for s in SEGS))
        return rows

    proc_of = {
        a: (f"{PID[a]} " if a in PID else "") + role(a)
        for a in seg["warmup"].keys() | seg["profiling"].keys()
    }
    J["path"] = {}
    for name, phl in (
        ("window", PHASES),
        ("warmup", ("warmup",)),
        ("profiling", ("profiling",)),
    ):
        J["path"][name] = table(f"critical path by role, {name}", role, phl)
    J["path_by_lp"] = table(
        "critical path by LP and process, window", lambda a: proc_of.get(a, a), PHASES
    )

    busy = {
        ph: sum(min(q[2], b) - max(q[1], a) for q in Q if q[2] > a and q[1] < b)
        for ph, (a, b) in spans.items()
    }
    served = {ph: sum(1 for q in Q if a <= q[0] < b) for ph, (a, b) in spans.items()}
    print(
        "\nauthority serve side busy: "
        + ", ".join(
            f"{ph} {busy[ph]:.1f} s of {wallph[ph]:.1f} ({busy[ph] / wallph[ph]:.1%}), {served[ph]} requests"
            for ph in PHASES
        )
    )
    J["ca"] = {"busy": busy, "served": served}

    # ---- calls by role, over each phase ----
    calls = {ph: collections.defaultdict(collections.Counter) for ph in PHASES}
    adv = collections.defaultdict(
        list
    )  # (phase, role) -> each silent call's simulated advance
    for b in R:
        rr, ss = R[b], S[b]
        st = [x[0] for x in ss]
        in_run = False  # the call before was silent: this one extends a run of them
        for j, (tcall, tgot, g, nrel, ceil) in enumerate(rr):
            ph = "profiling" if tgot > p0 else "warmup" if tgot >= t0 else None
            if ph is None or tgot > t1:
                in_run = False
                continue
            c = calls[ph][role(b)]
            c["calls"] += 1
            idx = bisect.bisect_right(st, tgot)
            nxt = ss[idx] if idx < len(ss) else None
            prev = ss[idx - 1] if idx > 0 else None
            if j > 0 and g == rr[j - 1][2]:
                c["zero_advance"] += 1
            if nrel:
                c["released"] += 1
            silent_call = nxt is not None and nrel == 0 and nxt[4] == 0
            # idle: a silent call that answered an NER (an idle point or a timer); consecutive ones merge
            idle_call = silent_call and prev is not None and prev[1] == "NER"
            if idle_call and not in_run:
                c["silent_runs"] += 1
            in_run = idle_call
            if idle_call:
                c["idle"] += 1
            if silent_call:
                c["silent"] += 1
                if prev is not None and nxt[1:4] == prev[1:4]:
                    c["re_ask"] += 1
                # what the silent call's grant was: its own target, its daemon deadline, or neither (a
                # ceiling's or an offered arrival's); and the simulated time it moved
                woke = "other"
                if prev is not None and g == prev[2]:
                    woke = "target"
                elif prev is not None and g == prev[3]:
                    woke = "daemon"
                c[f"silent_{prev[1] if prev else '?'}_{woke}"] += 1
                if j > 0 and g < math.inf and rr[j - 1][2] is not None:
                    adv[(ph, role(b))].append(g - rr[j - 1][2])
        for x in ss:
            ph = "profiling" if x[0] > p0 else "warmup" if x[0] >= t0 else None
            if ph is None or x[0] > t1:
                continue
            c = calls[ph][role(b)]
            c[f"req_{x[1]}"] += 1
            c["steps"] += x[5]
            c["silent_steps"] += x[7]
            c["sends"] += x[4]
    J["calls"] = {ph: {r: dict(c) for r, c in v.items()} for ph, v in calls.items()}
    J["silent_advance"] = {}
    for (ph, r), v in sorted(adv.items()):
        v.sort()
        q = [v[min(len(v) - 1, int(f * len(v)))] for f in (0.1, 0.5, 0.9)]
        J["silent_advance"][f"{r}|{ph}"] = q + [len(v)]
    J["path_rs"] = {"|".join(map(str, k)): v for k, v in path_rs.items()}
    # every call's LP work, on the path or not: a reply taken to the next request sent, less settle polls; the
    # busiest LP's is the wall's floor were every LP to run beside the others
    lp_total = {ph: collections.Counter() for ph in PHASES}
    lp_silent = {ph: collections.Counter() for ph in PHASES}  # of it, in idle calls
    for b in R:
        st = [x[0] for x in S[b]]
        for _, tgot, _, nrel, _ in R[b]:
            if not t0 <= tgot <= t1:
                continue
            idx = bisect.bisect_right(st, tgot)
            if idx >= len(st):
                continue
            ts = st[idx]
            w = sum(e - s0 for s0, e in polls(b, tgot, ts))
            ph = "profiling" if tgot > p0 else "warmup"
            lp_total[ph][role(b)] += ts - tgot - w
            ask = S[b][idx - 1] if idx > 0 else None  # the request this reply answered
            if nrel == 0 and S[b][idx][4] == 0 and ask is not None and ask[1] == "NER":
                lp_silent[ph][role(b)] += ts - tgot - w
    J["lp_total"] = {ph: dict(v) for ph, v in lp_total.items()}
    J["lp_silent"] = {ph: dict(v) for ph, v in lp_silent.items()}
    for ph in PHASES:
        print(
            f"\nLP work by role, on the path or not, {ph} ({wallph[ph]:.1f} wall s): "
            + ", ".join(
                f"{r} {v:.1f} ({lp_silent[ph][r]:.1f} in idle calls)"
                for r, v in lp_total[ph].most_common()
            )
        )
    J["silent_on_path"] = {
        ph: {r: v for r, v in d.items()} for ph, d in silent_on.items()
    }
    for ph in PHASES:
        print(
            f"\nsilent calls, {ph}: what woke each (own target, daemon deadline, other) and its simulated advance"
            " p10 / p50 / p90"
        )
        for r, c in sorted(calls[ph].items(), key=lambda x: -x[1]["silent"]):
            w = ", ".join(
                f"{k[7:]} {v}"
                for k, v in sorted(c.items())
                if k.startswith("silent_")
                and k not in ("silent_steps", "silent_runs")
                and v
            )
            a = J["silent_advance"].get(f"{r}|{ph}")
            if a:
                print(f"  {r:14s} {w}; advance {a[0]:.6f} / {a[1]:.6f} / {a[2]:.6f}")
    for ph in PHASES:
        print(
            f"\ncalls by role, {ph} ({simph[ph]:.1f} sim s); on the path: silent hops, re-asks, their seconds"
        )
        print(
            f"{'':14s}{'calls':>9s}{'silent':>9s}{'idle':>9s}{'runs':>9s}{'re-ask':>9s}{'0-adv':>8s}{'rel':>9s}{'steps':>9s}{'s.silent':>9s}"
            f"{'sends':>9s}  requests by kind{'':14s}on path: hops  re-ask  s  s(re-ask)"
        )
        for r, c in sorted(calls[ph].items(), key=lambda x: -x[1]["calls"]):
            kinds = " ".join(
                f"{k[4:]}={v}" for k, v in sorted(c.items()) if k.startswith("req_")
            )
            so = silent_on[ph].get(r, [0, 0, 0.0, 0.0])
            print(
                f"{r[:14]:14s}{c['calls']:9d}{c['silent']:9d}{c['idle']:9d}{c['silent_runs']:9d}{c['re_ask']:9d}{c['zero_advance']:8d}"
                f"{c['released']:9d}{c['steps']:9d}{c['silent_steps']:9d}{c['sends']:9d}  {kinds[:30]:30s}"
                f"{so[0]:8d}{so[1]:8d}{so[2]:7.1f}{so[3]:7.1f}"
            )

    # ---- CPU by role ----
    lp_of_pid = collections.defaultdict(set)
    for a, p in PID.items():
        lp_of_pid[p].add(role(a))

    def prole(p):
        if p in lp_of_pid:
            return "+".join(sorted(lp_of_pid[p]))
        if p == ca_pid:
            return "authority"
        pp = PPID.get(p)
        if pp in lp_of_pid:
            return "+".join(sorted(lp_of_pid[pp])) + " workers"
        if pp == ca_pid:
            return "authority children"
        return "other"

    def cpu_at(v, t):
        i = bisect.bisect_right([x[0] for x in v], t) - 1
        return v[i][1] if i >= 0 else 0.0

    cpu = {ph: collections.Counter() for ph in PHASES}
    cpu_pid = {ph: collections.Counter() for ph in PHASES}
    for p, v in CPU.items():
        for ph, (a, b) in spans.items():
            c = cpu_at(v, b) - cpu_at(v, a)
            cpu[ph][prole(p)] += c
            cpu_pid[ph][p] += c
    J["cpu"] = {ph: dict(c) for ph, c in cpu.items()}
    J["cpu_pid"] = {
        ph: {f"{p} {prole(p)}": c for p, c in v.most_common(12)}
        for ph, v in cpu_pid.items()
    }
    for ph in PHASES:
        tot = sum(cpu[ph].values())
        print(
            f"\nCPU s per sim s, {ph}: total {tot / simph[ph]:.3f} ({tot / wallph[ph]:.2f} cores busy); "
            + ", ".join(f"{r} {c / simph[ph]:.3f}" for r, c in cpu[ph].most_common())
        )
        print(
            "  busiest processes: "
            + ", ".join(
                f"{p} {prole(p)} {c / simph[ph]:.3f}"
                for p, c in cpu_pid[ph].most_common(6)
            )
        )

    # ---- on-path stacks ----
    J["stacks"] = {}
    merged = collections.defaultdict(collections.Counter)
    for key, c in on_path.items():
        merged[key[:2]].update(c)
        merged[key[:2] + ("lpw",)][None] += lpw_on[key]
    keys = list(on_path) + [k for k in merged if len(k) == 2]
    for key in sorted(keys, key=lambda k: -sum((on_path.get(k) or merged[k]).values())):
        c = on_path[key] if len(key) == 3 else merged[key]
        lpw = lpw_on[key] if len(key) == 3 else merged[key + ("lpw",)][None]
        own = {k: m for k, m in c.items() if k[0] == "owner"}
        n = sum(own.values())
        if not n:
            continue
        busy_s = collections.Counter(
            {st: m for (w, idle, st), m in own.items() if not idle}
        )
        nb = sum(busy_s.values())
        incl = collections.Counter()
        for st, m in busy_s.items():
            for x in set(st.split(";")):
                incl[x] += m
        named = {
            name: sum(m for st, m in busy_s.items() if name in st) / n for name in NAMED
        }
        kid = sum(m for (w, idle, st), m in c.items() if w == "child" and not idle)
        name = "|".join(str(x) for x in key)
        bk = collections.Counter({"blocked": n - nb})
        for st, m in busy_s.items():
            bk[bucket(st)] += m
        J["stacks"][name] = {
            "owner_samples": n,
            "lp_work_s": lpw,
            "busy": nb / n,
            "named": named,
            "child_busy_per_owner": kid / n,
            "buckets_s": {b: m / n * lpw for b, m in bk.items()},
            "top": [(x, m / n) for x, m in incl.most_common(40)],
        }
        if len(key) == 3:
            continue
        print(
            f"\n{key[0]}, {key[1]}: {lpw:.1f} s of on-path LP work, {n} clock-owner samples in it, busy {nb / n:.1%};"
            f" children busy {kid / n:.2f} per owner sample"
        )
        print(
            "  named (share of owner samples, busy; seconds): "
            + ", ".join(
                f"{k} {v:.1%} {v * lpw:.1f}"
                for k, v in sorted(named.items(), key=lambda x: -x[1])
                if v >= 0.01
            )
        )
        print(
            "  buckets (seconds): "
            + ", ".join(f"{b} {m / n * lpw:.1f}" for b, m in bk.most_common())
        )
        for x, m in [y for y in incl.most_common(60) if y[1] < nb][:14]:
            print(f"    {m / n:6.1%}  {x}")
    if mism:
        print(
            "count mismatches (LP-side requests vs served):",
            dict(list(mism.items())[:10]),
        )
    if out_json:
        with open(out_json, "w") as fh:
            json.dump(J, fh, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv)
