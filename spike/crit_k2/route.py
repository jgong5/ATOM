# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""route.py POINT=CRIT.json...: jgong5/ATOM#5855's route to real over simulated 2 at every K2P point (stdlib only).

Each CRIT.json is crit.py's for a traced K2P run at cbc774a235 (the tip 9527c3c3b0 with #5813); POINT names it (c64,
c128, c160). Each measure's saving is the on-path seconds it takes out of that run's critical path, an upper bound:
the path may move to work no measure removes. A measure's seconds come from `crit.py`'s on-path segments
(`path_rs`, by phase, role and whether the hop's call was idle) and sample buckets (`stacks`, the clock owner's
busy samples in on-path LP work). Drafted measures, each behind a drafted issue, disjoint by construction:

  get_price     Store get pricing over every ended span (bucket store_get_price, every role; #5758's c160 profile)
  kv_project    the KV-transfer projection left after #5813 (bucket kv_projection, every role)
  store_model   the Store master's model (bucket store_model, every role; #5814)
  logging       log records written on a clock owner's thread (bucket logging, every role; ATOM's own logs)
  silent        idle hops whole (a call that answered an NER, released nothing and sent nothing before the next
                request), less the four buckets above inside them: an LP woken to raise its clock and nothing else
  pp_out        PP merge's part outside the measures above: the P pipeline's (head's and stages') working hops'
                authority, sockets and settle waits, and their LP side of each call (bucket clock) and inter-stage
                handoff (bucket pp_handoff: `_ipc_send`, `_ipc_receive`, `_ipc_free`). The stage's forward call to its
                worker stays: one process keeps it.

No fix is drafted for the rest of the authority, socket and clock work (spec_rest: every other role's working hops'
authority, sockets, settle waits and bucket clock). It is listed apart, and a reach that takes it is speculative.

Bounds beside the serial measures, not added to them:
  pp_merge      PP merge whole: pp_out and the stages' idle hops whole (no stage LP of its own to wake). It shares
                the stages' idle hops with `silent` and its working-hop authority, sockets and clock with spec's
                step; the handoff bucket it shares with nothing. The head's idle polls stay.
  pd_overlap    the decode side (D engine, D frontend) beside the prefill side, after a set of serial measures: the
                decode side's working hops whole less what those measures already took from them, hidden behind
                what is left of the rest, at most the smaller of the two
  concurrency   every LP beside the others: the window's wall floors at the busiest role's LP work (on the path or
                not, less the hot spots and its idle calls' work) or the authority's serve, whichever is larger

Each point's client wall today (POINTS) is split into the window's phases and the fixed client time outside it.
#5813 takes WU5813 / PR5813 of each phase (#5841's K2P c256: warmup -19%, window wall per simulated s -14%), then
each measure its fraction of the phase's wall in the traced run of REF[point]. c64 has no timed run at c4d0c03241:
its first step is the traced run itself. Every wall here, today's, the traces' and the reals', is aiperf 0.12's
workload. The tip's harness runs aiperf 0.16 (#5788), whose workload differs in shape, not only in volume: it holds
one session slot per subagent tree and staggers trajectories, so requests sit deeper in their sessions and read more
KV back from the Store (#5758's re-measure, after #5287). Scaling by request or input counts gets even the direction
wrong, so MEASURED_016 gives #5758's tip runs on 0.16 (#5813 in), and each reach is carried from them: the traced
run's window-level share of each measure taken out of the measured window, the client time outside it kept.
"""

import json
import sys

PHASES = ("warmup", "profiling")
#: point: real client minutes (#823, spike/send_floor/real_k2.tsv), today's client wall s, window s, warmup s, and
#: today's run: its source, tree, node and CPUs, lane clock and store (#5824's table; c64 #5692's)
POINTS = {
    "c64": (
        19.2,
        1001.8,
        None,
        None,
        (
            "#5692 K2_c64_r1 at 3a0ae0034e without the timing settings, gpu-45 0-15, 4,559 MHz; its first step is "
            "the traced run itself, the timing settings, #5703 and #5813 together"
        ),
    ),
    "c120": (
        18.9,
        1534.1,
        1386.1,
        358.1,
        "#5824 K2_c120_cold at c4d0c03241, gpu-55 0-15, 5,000 MHz, an empty store (no warm run); c128's shares",
    ),
    "c128": (
        24.3,
        1510.8,
        1369.3,
        329.6,
        "#5824 K2_c128_warm2 at c4d0c03241, gpu-44 0-15, 4,827 MHz, warm (+14 store files)",
    ),
    "c140": (
        25.2,
        1884.3,
        1740.8,
        452.0,
        "#5824 K2_c140_warm2 at c4d0c03241, gpu-44 64-79, 4,310 MHz, warm (+83); c160's shares",
    ),
    "c160": (
        26.1,
        2027.1,
        1882.0,
        470.8,
        "#5824 K2_c160_warm2 at c4d0c03241, gpu-44 0-15, 4,655 MHz, warm (+70)",
    ),
    "c256": (
        39.1,
        1751.7,
        1610.9,
        904.4,
        "#5824 K2_c256_warm at c4d0c03241, gpu-55 0-15, 5,003 MHz, warm (+13); c160's shares",
    ),
}
REF = {
    "c64": "c64",
    "c120": "c128",
    "c128": "c128",
    "c140": "c160",
    "c160": "c160",
    "c256": "c160",
}
WU5813, PR5813 = 0.19, 0.14
#: #5758's tip runs on aiperf 0.16 with #5841 (#5813) in, 9ccde12c37, mi355-gpu-44 socket 0 (issuecomment-8068433224):
#: client wall s, window s (warmup and profiling, from the client log)
MEASURED_016 = {
    "c120": (1290.0, 1145.0),
    "c128": (1242.0, 1097.0),
    "c140": (1374.0, 1231.0),
    "c160": (1692.0, 1548.0),
    "c256": (1608.0, 1457.0),
}
MEASURES = (
    "get_price",
    "kv_project",
    "store_model",
    "logging",
    "silent",
    "pp_out",
    "spec_rest",
)
HOT = {
    "get_price": "store_get_price",
    "kv_project": "kv_projection",
    "store_model": "store_model",
    "logging": "logging",
}
PIPE = ("P head", "P stage 1", "P stage 2", "P stage 3")
DSIDE = ("D engine", "D frontend")
COMM = ("ca_serve", "ca_queue", "transport", "msg_wait")
DRAFTED = (
    ("#5813", ()),
    ("+ hot spots", ("get_price", "kv_project", "store_model")),
    ("+ logging", ("logging",)),
    ("+ idle calls", ("silent",)),
    ("+ PP merge", ("pp_out",)),
)


def savings(J):
    """{phase: {measure or part: on-path seconds}} from one crit.py JSON; `d_taken` holds, per measure, what it
    takes from the decode side's working hops, and `d_whole` those hops whole."""
    out = {}
    for ph in PHASES:
        m = dict.fromkeys(
            MEASURES
            + ("pp_comm", "pp_clock", "pp_handoff", "pp_stage_idle", "d_whole"),
            0.0,
        )
        d_taken = dict.fromkeys(MEASURES, 0.0)
        for key, v in J["stacks"].items():
            parts = key.split("|")
            if len(parts) != 3 or parts[1] != ph:
                continue
            role, idle = parts[0], parts[2] == "True"
            b = v["buckets_s"]
            for name, bk in HOT.items():
                m[name] += b.get(bk, 0.0)
                if role in DSIDE and not idle:
                    d_taken[name] += b.get(bk, 0.0)
            if idle:
                m["silent"] -= sum(b.get(bk, 0.0) for bk in HOT.values())
            elif role in PIPE:
                m["pp_clock"] += b.get("clock", 0.0)
                m["pp_handoff"] += b.get("pp_handoff", 0.0)
            else:
                m["spec_rest"] += b.get("clock", 0.0)
                if role in DSIDE:
                    d_taken["spec_rest"] += b.get("clock", 0.0)
        for key, seg in J["path_rs"].items():
            p, role, idle = key.split("|")
            if p != ph:
                continue
            comm = sum(seg[x] for x in COMM)
            if idle == "True":
                m["silent"] += sum(seg.values())
                if role in PIPE and role != "P head":
                    m["pp_stage_idle"] += sum(seg.values())
            elif role in PIPE:
                m["pp_comm"] += comm
            else:
                m["spec_rest"] += comm
                if role in DSIDE:
                    d_taken["spec_rest"] += comm
                    m["d_whole"] += sum(seg.values())
        m["pp_out"] = m["pp_comm"] + m["pp_clock"] + m["pp_handoff"]
        m["pp_merge"] = m["pp_out"] + m["pp_stage_idle"]
        m["d_taken"] = d_taken
        wall = J["wall"][ph]
        hot = {r: 0.0 for r in J["lp_total"][ph]}
        for key, v in J["stacks"].items():
            parts = key.split("|")
            if (
                len(parts) == 3
                and parts[1] == ph
                and parts[2] == "False"
                and parts[0] in hot
            ):
                hot[parts[0]] += sum(v["buckets_s"].get(bk, 0.0) for bk in HOT.values())
        # with the idle calls skipped as well, an LP's floor is its LP work less the hot spots and its idle calls'
        quiet = J.get("lp_silent", {}).get(ph, {})
        busiest = max(
            (
                (r, v - hot.get(r, 0.0) - quiet.get(r, 0.0))
                for r, v in J["lp_total"][ph].items()
            ),
            key=lambda x: x[1],
        )
        floor = max(busiest[1], J["ca"]["busy"][ph])
        m["concurrency"] = max(0.0, wall - floor)
        m["_floor"] = (busiest[0], busiest[1], J["ca"]["busy"][ph])
        m["wall"] = wall
        out[ph] = m
    return out


def pd_overlap(m, done):
    """The decode side beside the prefill side after the serial measures `done`, for one phase's savings `m`."""
    d_left = m["d_whole"] - sum(m["d_taken"][x] for x in done)
    rest = m["wall"] - sum(m[x] for x in done) - d_left
    return max(0.0, min(d_left, rest))


def calls_table(name, J):
    """Each role's calls over the window: how many; silent (no message in, no send before the next request); idle,
    the silent ones that answered an NER (an idle point or a timer), and in how many runs (a run of consecutive idle
    calls merges into one, so the rest are mergeable); the grants it answered itself below a ceiling (local steps)
    and how many no send followed; and its idle hops' seconds on the critical path. Then the authority's serving.
    """
    print(
        f"\n{name}: calls and grants by role over the window ({J['sim']['window']:.0f} sim s)"
    )
    print(
        f"{'role':12s}{'calls':>9s}{'silent':>9s}{'idle':>9s}{'share':>7s}{'runs':>9s}{'mergeable':>10s}"
        f"{'steps':>9s}{'silent':>9s}{'path s':>8s}"
    )
    fields = ("calls", "silent", "idle", "silent_runs", "steps", "silent_steps")
    rows = {}
    for ph in PHASES:
        for r, c in J["calls"][ph].items():
            row = rows.setdefault(r, [0] * len(fields))
            for i, f in enumerate(fields):
                row[i] += c.get(f, 0)
    on = {
        r: sum(J["silent_on_path"][ph].get(r, [0, 0, 0.0])[2] for ph in PHASES)
        for r in rows
    }
    for r, (n, sil, idle, runs, st, sst) in sorted(
        rows.items(), key=lambda x: -x[1][0]
    ):
        print(
            f"{r:12s}{n:9d}{sil:9d}{idle:9d}{idle / max(n, 1):7.0%}{runs:9d}{idle - runs:10d}{st:9d}{sst:9d}"
            f"{on[r]:8.1f}"
        )
    ca, ph_wall = J["ca"], J["wall"]
    print(
        f"{'authority':12s} serves {sum(ca['served'].values())} requests, busy "
        f"{sum(ca['busy'].values()):.1f} s of {ph_wall['window']:.1f} s; on the path "
        f"{sum(J['path']['window'].get('authority', {}).get(x, 0.0) for x in ('ca_serve', 'ca_queue')):.1f} s"
    )


def main(argv):
    runs = {}
    for a in argv[1:]:
        name, _, path = a.partition("=")
        with open(path) as fh:
            runs[name] = json.load(fh)
    S = {k: savings(J) for k, J in runs.items()}
    for k, J in runs.items():
        calls_table(k, J)
    print(
        "\nMeasures: on-path seconds taken out (upper bound) and share of the phase's wall, per traced run"
    )
    print(
        f"{'measure':14s}"
        + "".join(f"{k + ' ' + ph[:4]:>20s}" for k in runs for ph in PHASES)
    )
    serial = tuple(x for _, add in DRAFTED for x in add)
    rows = [(x, lambda m, x=x: m[x]) for x in serial] + [
        ("= drafted", lambda m: sum(m[x] for x in serial)),
        ("spec_rest", lambda m: m["spec_rest"]),
        ("pp_merge", lambda m: m["pp_merge"]),
        ("  pp_comm", lambda m: m["pp_comm"]),
        ("  pp_clock", lambda m: m["pp_clock"]),
        ("  pp_handoff", lambda m: m["pp_handoff"]),
        ("  pp_stage_idle", lambda m: m["pp_stage_idle"]),
        ("pd_overlap", lambda m: pd_overlap(m, serial)),
        ("  d_whole", lambda m: m["d_whole"]),
        ("  d_taken", lambda m: sum(m["d_taken"][x] for x in serial)),
        ("concurrency", lambda m: m["concurrency"]),
    ]
    for name, f in rows:
        print(
            f"{name:14s}"
            + "".join(
                f"{f(S[k][ph]):10.1f} {f(S[k][ph]) / runs[k]['wall'][ph]:8.1%}"
                for k in runs
                for ph in PHASES
            )
        )
    print(
        f"{'wall':14s}"
        + "".join(f"{runs[k]['wall'][ph]:10.1f} {'':8s}" for k in runs for ph in PHASES)
    )
    print(
        "  pd_overlap and d_taken after the drafted measures; with spec_rest as well, the decode side's working"
        " hops lose "
        + ", ".join(
            f"{k} {sum(S[k][ph]['d_taken'][x] for x in serial + ('spec_rest',)):.1f} s {ph[:4]}"
            for k in runs
            for ph in PHASES
        )
    )
    for k in runs:
        for ph in PHASES:
            r, lp, ca = S[k][ph]["_floor"]
            print(
                f"  {k} {ph}: busiest role {r} {lp:.1f} s LP work less the hot spots, authority serve {ca:.1f} s"
            )
        W = runs[k]["window"]
        print(
            f"  {k}: client pre-window (start-up) {W['warmup'] - W['client_start']:.1f} s, "
            f"post-window (tail) {W['client_end'] - W['end']:.1f} s"
        )

    def phases(p, wall, win, wu, ref):
        """Fixed client seconds outside the window and each phase's seconds after #5813."""
        J = runs[ref]
        if win is None:  # the traced run itself: #5813 already in
            W = J["window"]
            fixed = (W["warmup"] - W["client_start"]) + (W["client_end"] - W["end"])
            return fixed, {x: J["wall"][x] for x in PHASES}
        return wall - win, {
            "warmup": wu * (1 - WU5813),
            "profiling": (win - wu) * (1 - PR5813),
        }

    def proj(fixed, ph, s, done, pd=False):
        return fixed + sum(
            ph[x]
            * (
                1
                - (sum(s[x][m] for m in done) + (pd_overlap(s[x], done) if pd else 0))
                / s[x]["wall"]
            )
            for x in PHASES
        )

    def cell(real, sim):
        return f"{sim:6.0f} {real / sim:4.2f}{'*' if real / sim >= 2 else ' '}"

    def table(title, points):
        print(f"\n{title}")
        print(
            f"{'point':6s}{'real s':>7s}{'target':>7s}{'today':>13s}"
            + "".join(f"{n:>13s}" for n, _ in DRAFTED)
            + f"{'+ P/D':>13s}   {'0.16 tip':>8s} {'drafted':>7s} {'+ P/D':>5s}   {'spec s':>7s}{'+ spec':>13s}{'+ P/D':>13s}"
        )
        for p, (real_min, wall, win, wu, src), ref in points:
            if ref not in runs:
                continue
            s, real = S[ref], real_min * 60
            fixed, ph = phases(p, wall, win, wu, ref)
            cells, done = [], ()
            for _, add in DRAFTED:
                done = done + tuple(add)
                cells.append(cell(real, proj(fixed, ph, s, done)))
            drafted = proj(fixed, ph, s, done)
            pd = proj(fixed, ph, s, done, pd=True)
            cells.append(cell(real, pd))
            m16 = MEASURED_016.get(p)

            def carry(done, pd=False, m16=m16, s=s):
                cw, win = m16
                took = sum(
                    sum(s[x][m] for m in done) + (pd_overlap(s[x], done) if pd else 0)
                    for x in PHASES
                )
                return (cw - win) + win * (1 - took / sum(s[x]["wall"] for x in PHASES))

            r16 = (
                f"{real / m16[0]:8.2f} {real / carry(done):7.2f} {real / carry(done, True):5.2f}"
                if m16
                else f"{'-':>8s} {'-':>7s} {'-':>5s}"
            )
            spec = done + ("spec_rest",)
            spec_s = drafted - proj(fixed, ph, s, spec)
            print(
                f"{p:6s}{real:7.0f}{real / 2:7.0f}{wall:7.0f} {real / wall:4.2f} "
                + "".join(cells)
                + f"   {r16}   {spec_s:7.0f}"
                + cell(real, proj(fixed, ph, s, spec))
                + cell(real, proj(fixed, ph, s, spec, pd=True))
            )
            short = real / 2 - drafted
            print(
                f"{'':6s}fixed outside the window {fixed:.0f} s; after the drafted measures "
                + (
                    f"short of 2 by {-short:.0f} s"
                    if short < 0
                    else f"{short:.0f} s under the target"
                )
                + f"; source: {src}; shares: traced {ref}"
            )

    print(
        "\nReal over simulated per point, client wall, aiperf 0.12's workload (today, then each drafted measure"
        " added; * = reaches 2). '+ P/D': the decode side beside the prefill side after the drafted measures."
        " '0.16': #5758's tip run on aiperf 0.16 (#5813 in), then the drafted reach and with P/D carried from it by the"
        " traced run's window-level shares. 'spec s':"
        " the authority, socket and clock seconds no drafted fix takes out (speculative), then the reach with them"
    )
    table(
        "From each point's timed run",
        [(p, v, REF[p]) for p, v in POINTS.items()],
    )
    own = []
    for p in runs:
        if p in POINTS:
            W = runs[p]["window"]
            own.append(
                (
                    p,
                    (
                        POINTS[p][0],
                        W["client_end"] - W["client_start"],
                        None,
                        None,
                        "its own traced run (cbc774a235, untimed, trace on)",
                    ),
                    p,
                )
            )
    table("From each traced run's own client wall (#5813 already in)", own)


if __name__ == "__main__":
    main(sys.argv)
