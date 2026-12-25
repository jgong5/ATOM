# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""route.py POINT=CRIT.json...: jgong5/ATOM#5855's route to real over simulated 2 at every K2P point (stdlib only).

Each CRIT.json is crit.py's for a traced K2P run at cbc774a235 (the tip 9527c3c3b0 with #5813); POINT names it (c64,
c128, c160). Each measure's saving is the on-path seconds it takes out of that run's critical path, an upper bound:
the path may move to work no measure removes. A measure's seconds come from `crit.py`'s on-path segments
(`path_rs`, by phase, role and whether the hop's call was silent) and sample buckets (`stacks`, the clock-owner's
busy samples in on-path LP work):

  get_price     the P head pricing Store gets over every ended span (bucket store_get_price; #5758's c160 profile)
  kv_project    the KV-transfer projection left after #5813 (bucket kv_projection, every role)
  store_model   the P head's Store master (bucket store_model; #5814)
  logging       log records written on a clock owner's thread (bucket logging; ATOM's own logs)
  silent        idle hops whole (a silent call that answered an NER: no message in, no send before the next
                request), less the four buckets above inside them: an LP woken to raise its clock and nothing else,
                which skipping a provably empty poll, wider lookahead or a promise makes unneeded
  ca            the authority's serve and queue on the other hops
  transport     the socket hops of the other hops, and settle waits
  clock_lp      the LP side of each other call (bucket clock)
Disjoint by construction, so they add. Structural, each an alternative to some of the above, not added to them:
  pp_merge      the P pipeline (head and stages) as one process: transport, ca, settle waits, clock_lp and the PP
                sends (bucket pp_send) of every P-pipeline hop, and the stages' idle hops whole (no stage LP of its
                own to wake); the head's idle polls stay
  pd_overlap    the decode side (D engine, D frontend) beside the prefill side, after every measure above: what is
                left of D's on-path hops, hidden behind what is left of the rest, at most the smaller (its own column,
                added to every measure above)
  concurrency   every LP beside the others, after every measure above: the window's wall floors at the busiest
                role's LP work (on the path or not, less the hot spots and its idle calls' work) or the
                authority's serve, whichever is larger

Each point's client wall today (POINTS: #5758's timed runs at c4d0c03241, the tip without #5813; c64 #5671's at
3a0ae0034e) is split into the window's phases and the fixed client time outside it. #5813 takes WU5813 / PR5813 of
each phase (#5841's K2P c256: warmup -19%, window wall per simulated s -14%), then each measure its fraction of the
phase's wall in the traced run of REF[point]. Outside the window, `startup` (aiperf loading and building its dataset
before warmup, about 105 s, as long in the real) and `tail` (profiling complete to the client's return) are listed
apart: they change the client, not the simulator.
"""

import json
import sys

PHASES = ("warmup", "profiling")
#: point: real client minutes (#823, spike/send_floor/real_k2.tsv), today's client wall s, window s, warmup s, source
POINTS = {
    "c64": (
        19.2,
        1001.8,
        None,
        None,
        "today: #5671 at 3a0ae0034e, no timing settings",
    ),
    "c120": (18.9, 1534.1, 1386.1, 358.1, "#5758 K2_c120_cold at c4d0c03241"),
    "c128": (24.3, 1540.9, 1396.9, 332.2, "#5758 K2_c128_warm at c4d0c03241"),
    "c140": (25.2, 1777.6, 1635.8, 398.8, "#5758 K2_c140_warm at c4d0c03241"),
    "c160": (26.1, 2087.4, 1947.0, 492.8, "#5758 K2_c160_warm at c4d0c03241"),
    "c256": (39.1, 1751.7, 1610.9, 904.4, "#5758 K2_c256_warm at c4d0c03241"),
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
MEASURES = (
    "get_price",
    "kv_project",
    "store_model",
    "logging",
    "silent",
    "ca",
    "transport",
    "clock_lp",
)
HOT = {
    "get_price": "store_get_price",
    "kv_project": "kv_projection",
    "store_model": "store_model",
    "logging": "logging",
}
PIPE = ("P head", "P stage 1", "P stage 2", "P stage 3")
DSIDE = ("D engine", "D frontend")


def savings(J):
    """{phase: {measure: on-path seconds}} and the structural bounds, from one crit.py JSON."""
    out = {}
    for ph in PHASES:
        m = dict.fromkeys(MEASURES + ("pp_merge",), 0.0)
        for key, v in J["stacks"].items():
            parts = key.split("|")
            if len(parts) != 3 or parts[1] != ph:
                continue
            role, silent = parts[0], parts[2] == "True"
            b = v["buckets_s"]
            for name, bk in HOT.items():
                m[name] += b.get(bk, 0.0)
            if silent:
                m["silent"] -= sum(b.get(bk, 0.0) for bk in HOT.values())
            else:
                m["clock_lp"] += b.get("clock", 0.0)
            if role in PIPE and not (silent and role != "P head"):
                m["pp_merge"] += b.get("clock", 0.0) + b.get("pp_send", 0.0)
        for key, seg in J["path_rs"].items():
            p, role, silent = key.split("|")
            if p != ph:
                continue
            comm = (
                seg["ca_serve"] + seg["ca_queue"] + seg["transport"] + seg["msg_wait"]
            )
            if role in PIPE:  # one process: no socket or authority between its parts
                m["pp_merge"] += comm
                if (
                    silent == "True" and role != "P head"
                ):  # and no stage of its own to wake
                    m["pp_merge"] += seg["lp_work"]
            if silent == "True":
                m["silent"] += sum(seg.values())
                continue
            m["ca"] += seg["ca_serve"] + seg["ca_queue"]
            m["transport"] += seg["transport"] + seg["msg_wait"]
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
        # with the silent calls skipped as well, an LP's floor is its LP work after its other calls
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
        # the decode side beside the prefill side: what is left of D's hops once its idle ones go, hidden behind
        # what is left of everything else, at most the smaller of the two
        d_left = sum(
            sum(seg.values())
            for key, seg in J["path_rs"].items()
            if key.split("|")[0] == ph
            and key.split("|")[1] in DSIDE
            and key.split("|")[2] == "False"
        )
        rest = wall - sum(m[x] for x in MEASURES) - d_left
        m["pd_overlap"] = max(0.0, min(d_left, rest))
        m["_floor"] = (busiest[0], busiest[1], J["ca"]["busy"][ph])
        out[ph] = m
    return out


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
        "Measures: on-path seconds taken out (upper bound) and share of the phase's wall, per traced run"
    )
    print(
        f"{'measure':13s}"
        + "".join(f"{k + ' ' + ph[:4]:>20s}" for k in runs for ph in PHASES)
    )
    for m in MEASURES + ("pp_merge", "pd_overlap", "concurrency"):
        print(
            f"{m:13s}"
            + "".join(
                f"{S[k][ph][m]:10.1f} {S[k][ph][m] / runs[k]['wall'][ph]:8.1%}"
                for k in runs
                for ph in PHASES
            )
        )
    print(
        f"{'wall':13s}"
        + "".join(f"{runs[k]['wall'][ph]:10.1f} {'':8s}" for k in runs for ph in PHASES)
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
    steps = (
        ("#5813", ()),
        ("+ hot spots", ("get_price", "kv_project", "store_model")),
        ("+ logging", ("logging",)),
        ("+ idle calls", ("silent",)),
        ("+ ca, transport, clock", ("ca", "transport", "clock_lp")),
    )
    print(
        "\nReal over simulated per point, client wall (today, then each step added; ** = reaches 2)"
    )
    print(
        f"{'point':6s}{'real s':>8s}{'target':>8s}{'today':>14s}"
        + "".join(f"{n:>22s}" for n, _ in steps)
        + f"{'+ P/D overlap':>22s}{'all overlap':>22s}{'ref':>6s}"
    )

    def project(p, real_min, wall, win, wu, src, ref):
        if ref not in runs:
            return
        J, s = runs[ref], S[ref]
        real = real_min * 60
        if win is None:
            # no timed run at c4d0c03241: start from the traced run itself (#5813 already in), its own phases
            # and client time outside the window
            W = J["window"]
            fixed = (W["warmup"] - W["client_start"]) + (W["client_end"] - W["end"])
            ph = dict(J["wall"])
            ph.pop("window", None)
            src += f"; projected from the traced {ref} run ({fixed + sum(ph.values()):.0f} s client wall)"
        else:
            fixed = wall - win
            ph = {"warmup": wu * (1 - WU5813), "profiling": (win - wu) * (1 - PR5813)}
        cells, done = [], set()
        for name, add in steps:
            done |= set(add)
            proj = fixed + sum(
                ph[x] * (1 - sum(s[x][m] for m in done) / J["wall"][x]) for x in PHASES
            )
            cells.append(
                f"{proj:9.0f} {real / proj:5.2f}{'**' if real / proj >= 2 else '  '}   "
            )
        pd = fixed + sum(
            ph[x]
            * (1 - (sum(s[x][m] for m in done) + s[x]["pd_overlap"]) / J["wall"][x])
            for x in PHASES
        )
        cells.append(f"{pd:9.0f} {real / pd:5.2f}{'**' if real / pd >= 2 else '  '}   ")
        conc = fixed + sum(
            ph[x] * (1 - s[x]["concurrency"] / J["wall"][x]) for x in PHASES
        )
        cells.append(
            f"{conc:9.0f} {real / conc:5.2f}{'**' if real / conc >= 2 else '  '}   "
        )
        print(
            f"{p:6s}{real:8.0f}{real / 2:8.0f}{wall:9.0f} {real / wall:4.2f}"
            + "".join(f"{c:>22s}" for c in cells)
            + f"{ref:>6s}"
        )
        print(f"{'':6s}fixed outside the window {fixed:.0f} s; source: {src}")

    for p, (real_min, wall, win, wu, src) in POINTS.items():
        project(p, real_min, wall, win, wu, src, REF[p])
    print(
        "\nThe same, from each traced run's own client wall (cbc774a235, untimed, trace on, 44 socket 1)"
    )
    for p in runs:
        if p in POINTS:
            W = runs[p]["window"]
            own = W["client_end"] - W["client_start"]
            project(p, POINTS[p][0], own, None, None, "its own traced run", p)


if __name__ == "__main__":
    main(sys.argv)
