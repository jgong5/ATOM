#!/usr/bin/env python3
"""table.py HOST RESULTS.tsv REALS_WINDOW.tsv [K_DIR...]: the spike's two tables, in markdown.

RESULTS.tsv: spike/timed.sh's rows (tag, cell, point, head, client rc, deploy rc, window, warmup, startup, wall,
run-queue share, outside share, sibling share, peak RSS GiB, and from later heads profiled requests and GPU prefix hit
rate), beside the run dirs (RUNS). REALS_WINDOW.tsv: spike/window.py over spike/reals.tsv's real runs (cell, point,
run, window=, warmup=, startup=, ...; requests= and gpu_hit= where spike/hits.py --real added them). K_DIR: spike/k.sh's
run dirs (k.json).
Per cell and point: real s, the mean aiperf window of its graded reals; sim s, the median window of its counted runs
(rc 0 and outside load on the set over the window at most 2 busy cores, the Ruling of 2026-12-16 06:39 UTC; also a run
whose client ends rc 0 with a complete window and whose deploy rc 1 comes only from the cut metrics hand-in, marked *,
the Ruling of 2026-12-18 03:18 UTC), each listed; real / sim; startup on each side (real mean, sim median); profiled
requests and GPU prefix hit rate on each side (real mean, sim median), where known; heads; the largest run-queue share
and outside load; HOST (its CPU model and the set's cores). Then per K: each instance's wall, sims per hour
(K x 3600 / slowest wall), peak RSS per instance, run-queue share and outside load over the whole run.
"""
import json
import os
import re
import statistics as st
import sys

SET_CPUS = 16  # each lane's timing set: node3 64-71,104-111; node2 0-15
CUT = re.compile(r"TimeoutError: no lp-(\S+)\.json in ")
MARK = ("* client rc 0 with a complete window, deploy rc 1 only from the cut metrics hand-in (#5064): the "
        "deployment's stop killed an engine inside its metrics hand-in, so sim/authority.log ends in the authority's "
        "TimeoutError for that engine's lp file and its metrics .part file stays. Counted by the Ruling of 2026-12-18 "
        "03:18 UTC on #4921.")

def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cut_hand_in(run):
    """The run's only failure is the cut metrics hand-in: the authority's last line is its TimeoutError for an engine's
    lp-<engine>.json, and that engine's metrics-<engine>.om.gz.part was left in sim/."""
    try:
        last = open(os.path.join(run, "sim", "authority.log"), errors="replace").read().split("\n")
    except OSError:
        return False
    m = CUT.match(next((x for x in reversed(last) if x.strip()), ""))
    return bool(m) and os.path.isfile(os.path.join(run, "sim", f"metrics-{m[1]}.om.gz.part"))


def main():
    host, res, reals, kdirs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    runs = os.path.dirname(os.path.abspath(res))
    real = {}
    for line in open(reals):
        f = line.rstrip("\n").split("\t")
        if line.startswith("#") or len(f) < 4:
            continue
        kv = dict(x.split("=", 1) for x in f[3:] if "=" in x)
        if num(kv.get("window")) is not None:
            real.setdefault((f[0], f[1]), []).append(
                (num(kv["window"]), num(kv.get("startup")), num(kv.get("requests")), num(kv.get("gpu_hit"))))
    sim, void = {}, {}
    for line in open(res):
        f = line.rstrip("\n").split("\t")
        if len(f) < 14:
            continue
        tag, cell, point, head, crc, drc, win, warm, start, wall, rq, outside = f[:12]
        out = num(outside) * SET_CPUS if num(outside) is not None else None
        cut = crc == "0" and drc == "1" and cut_hand_in(os.path.join(runs, tag))
        ok = (crc == drc == "0" or cut) and num(win) is not None and (out is None or out <= 2)
        (sim if ok else void).setdefault((cell, point), []).append(
            {"tag": tag, "head": head, "win": num(win), "cut": cut, "start": num(start), "rq": num(rq), "out": out,
             "req": num(f[14]) if len(f) > 15 else None, "hit": num(f[15]) if len(f) > 15 else None})
    print("| cell | point | real s (n) | sim s, median (runs) | real / sim | startup real s | startup sim s "
          "| requests real / sim | GPU hit real / sim | head | run-queue share, max | outside cores, max | host |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(set(sim) | set(real), key=lambda k: (k[0], int((re.search(r"c(\d+)$", k[1]) or [0, 0])[1]), k[1])):
        r, s = real.get(key, []), sim.get(key, [])
        rw = st.mean(x[0] for x in r) if r else None
        rs = [x[1] for x in r if x[1] is not None]
        pair = []
        for i, k, fmt in ((2, "req", "%.0f"), (3, "hit", "%.3f")):
            a = [x[i] for x in r if x[i] is not None]
            b = [x[k] for x in s if x[k] is not None]
            pair.append((fmt % st.mean(a) if a else "-") + " / " + (fmt % st.median(b) if b else "-"))
        sw = st.median(x["win"] for x in s) if s else None
        ss = [x["start"] for x in s if x["start"] is not None]
        rqs = [x["rq"] for x in s if x["rq"] is not None]
        outs = [x["out"] for x in s if x["out"] is not None]
        cells = [
            key[0], key[1], f"{rw:.1f} ({len(r)})" if r else "-",
            f"{sw:.1f} ({', '.join('%.1f%s' % (x['win'], '*' * x['cut']) for x in s)})" if s else "-",
            f"{rw / sw:.3f}" if r and s else "-", f"{st.mean(rs):.0f}" if rs else "-",
            f"{st.median(ss):.0f}" if ss else "-", *pair, ", ".join(sorted({x["head"][:9] for x in s})) or "-",
            f"{max(rqs):.4f}" if rqs else "-", f"{max(outs):.2f}" if outs else "-", host if s else "-",
        ]
        print("| " + " | ".join(cells) + " |")
    if any(x["cut"] for v in sim.values() for x in v):
        print("\n" + MARK)
    if void:
        print("\nNot counted (rc non-zero, no window, or outside load above 2 busy cores): "
              + "; ".join(f"{c} {p}: " + ", ".join("%s outside %s" % (x["tag"], x["out"]) for x in v) for (c, p), v in sorted(void.items())))
    if kdirs:
        print("\n| K | per-instance wall s | slowest s | sims per hour | peak RSS GiB per instance | run-queue share "
              "| outside cores | host |")
        print("|---|---|---|---|---|---|---|---|")
        for d in kdirs:
            k = json.load(open(os.path.join(d, "k.json")))
            walls = ", ".join("%.0f" % w for w in k["walls_s"])
            rss = ", ".join("%.2f" % v for _, v in sorted(k["rss_peak_gib"].items()))
            print(f"| {k['k']} | {walls} | {k['slowest_s']:.0f} | {k['sims_per_hour']:.2f} | {rss} | {k['rq_share']} | {k['outside_share'] * SET_CPUS:.2f} | {host} |")


if __name__ == "__main__":
    main()
