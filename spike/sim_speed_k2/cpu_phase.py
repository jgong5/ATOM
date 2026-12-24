# SPDX-License-Identifier: MIT
"""cpu_phase.py RUN PROCMON [TOP]: the CPU seconds of each process of run RUN (a queue.sh run directory) in its warmup
and its profiling phase, from PROCMON (procmon.py's rows), over each phase's simulated seconds: the phases' wall bounds
from RUN/sim/client/aiperf.log's phase lines (UTC; the day from RUN/sim/client_wall.json), their simulated length
from its `elapsed=`. Prints the TOP (default 15) processes by profiling-phase CPU, then the whole run's totals; every
process's row goes to RUN/cpu_phase.json. For jgong5/ATOM#5758 (spike-only, stdlib only)."""

import bisect
import datetime as dt
import json
import re
import sys

PHASE = re.compile(r"^(\d\d:\d\d:\d\d\.\d+) NOTICE +Phase (warmup|profiling) \(\w+\) (started|complete)\b")
ELAPSED = re.compile(r"elapsed=([\d.]+)s")


def phases(run: str) -> dict:
    day0 = json.load(open(f"{run}/sim/client_wall.json"))["start"]
    base = dt.datetime.fromtimestamp(day0, dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    out, last = {}, day0 - 60
    for line in open(f"{run}/sim/client/aiperf.log", errors="replace"):
        m = PHASE.match(line)
        if not m:
            continue
        h, mi, s = m.group(1).split(":")
        t = base.timestamp() + int(h) * 3600 + int(mi) * 60 + float(s)
        while t < last - 3600:
            t += 86400
        last = t
        ph = out.setdefault(m.group(2), {})
        ph[m.group(3)] = t
        e = ELAPSED.search(line)
        if m.group(3) == "complete" and e:
            ph["sim_s"] = float(e.group(1))
    return out


def roles(info: dict) -> dict:
    """pid -> role: under the API server whose command has --pipeline-parallel-size, P, else D: ``<side> frontend``
    for the server, ``<side> engine <k>`` for its k-th child by start (P's engine 0 is the PP head) and
    ``<side> worker <k>.<j>`` below that, counting only multiprocessing's spawned children; the rest by command (the clock authority's run process, the Store, the
    router, the client, the spike's own)."""
    kids: dict = {}
    for p, r in sorted(info.items(), key=lambda x: x[1]["t"]):
        kids.setdefault(str(r["ppid"]), []).append(p)
    out = {}
    for p, r in info.items():
        cmd = r["cmd"]
        if "api_server" in cmd and "-m atom.entrypoints" in cmd:
            side = "P" if "--pipeline-parallel-size" in cmd else "D"
            out[p] = f"{side} frontend"
            spawned = [c for c in kids.get(p, []) if "spawn_main" in info[c]["cmd"]]
            for k, c in enumerate(spawned):
                out[c] = f"{side} engine {k}"
                for j, w in enumerate(kids.get(c, [])):
                    out[w] = f"{side} worker {k}.{j}"
    for p, r in info.items():
        if p in out:
            continue
        cmd = r["cmd"]
        for key, name in (("compass.engines.atom.run --compass-run", "authority (run process)"), ("mooncake_store", "Store"),
                          ("atomesh", "router"), ("aiperf", "client"), ("py-spy", "spike: py-spy"), ("sample.py", "spike: sampler")):
            if key in cmd:
                out[p] = name
                break
        else:
            out[p] = "other"
    return out


def main() -> None:
    run, pm = sys.argv[1], sys.argv[2]
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    rows, info = [], {}
    for line in open(pm):
        r = json.loads(line)
        (rows.append(r) if "cpu" in r else info.__setitem__(str(r["pid"]), r))
    ts = [r["t"] for r in rows]

    def at(t: float, pid: str) -> float:
        """CPU seconds of pid at wall time t, linear between the samples either side."""
        i = bisect.bisect_left(ts, t)
        a, b = rows[max(i - 1, 0)], rows[min(i, len(rows) - 1)]
        ca, cb = a["cpu"].get(pid), b["cpu"].get(pid)
        if ca is None and cb is None:
            # not alive at t: all it did before t, or nothing
            before = [r["cpu"][pid] for r in rows[:i] if pid in r["cpu"]]
            return before[-1] if before else 0.0
        if ca is None or b["t"] == a["t"]:
            return cb if cb is not None else ca
        if cb is None:
            return ca
        return ca + (cb - ca) * (t - a["t"]) / (b["t"] - a["t"])

    ph = phases(run)
    role = roles(info)
    pids = sorted({p for r in rows for p in r["cpu"]}, key=int)
    table = []
    for p in pids:
        row = {"pid": int(p), "nspid": info.get(p, {}).get("nspid"), "ppid": info.get(p, {}).get("ppid"),
               "role": role.get(p, "other"), "cmd": info.get(p, {}).get("cmd", "?")}
        for name, b in ph.items():
            row[name] = round(at(b["complete"], p) - at(b["started"], p), 2)
        table.append(row)
    table.sort(key=lambda r: -r.get("profiling", 0))
    json.dump({"phases": ph, "procs": table}, open(f"{run}/cpu_phase.json", "w"), indent=1)
    print(" ".join(f"{n}: wall {b['complete'] - b['started']:.1f} s, sim {b.get('sim_s', 0):.1f} s" for n, b in ph.items()))
    w, p = ph.get("warmup", {}), ph.get("profiling", {})
    tot = {n: sum(r.get(n, 0) for r in table) for n in ph}

    def line(name, wu, pr):
        return (f"{name:>24} {wu:>12.1f} {wu / max(w.get('sim_s', 1), 1e-9):>7.3f} {pr:>12.1f} "
                f"{pr / max(p.get('sim_s', 1), 1e-9):>7.3f} {pr / max(tot.get('profiling', 1), 1e-9):>6.1%}")

    head = f"{'':>24} {'warmup CPU s':>12} {'/sim s':>7} {'window CPU s':>12} {'/sim s':>7} {'share':>6}"
    print(head + "  pid")
    for r in table[:top]:
        print(line(r["role"], r.get("warmup", 0), r.get("profiling", 0)) + f"  {r['pid']}")
    print(head + "  (by role, a worker's under its engine)")
    groups: dict = {}
    for r in table:
        g = r["role"].rsplit(".", 1)[0].replace("worker", "workers of engine") if "worker" in r["role"] else r["role"]
        a = groups.setdefault(g, [0.0, 0.0])
        a[0] += r.get("warmup", 0)
        a[1] += r.get("profiling", 0)
    for g, (wu, pr) in sorted(groups.items(), key=lambda x: -x[1][1]):
        print(line(g, wu, pr))
    for n, b in ph.items():
        wall = b["complete"] - b["started"]
        print(f"total {n}: CPU {tot[n]:.1f} s, {tot[n] / b.get('sim_s', 1):.3f} CPU s a sim s, "
              f"{tot[n] / wall:.2f} cores busy over {wall:.1f} wall s, wall/sim {wall / b.get('sim_s', 1):.3f}")


if __name__ == "__main__":
    main()
