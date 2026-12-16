#!/usr/bin/env python3
"""sample.py OUT.json CPUS SIBLINGS [INTERVAL_S]: run beside a timed run inside its container, until SIGTERM, then
write OUT.json. sample.py --window OUT.json START END: add the same shares over [START, END] (ISO, UTC) to OUT.json,
from its series, as "window": the aiperf window the run is measured over, without the startup and the client's
dataset load before it, whose parallel trace loader alone waits on the run queue most of its CPU time.

Every INTERVAL_S (default 2) it reads, for every task of every process the container sees but itself:
  - /proc/<pid>/task/<tid>/schedstat: CPU time and run-queue wait, kept per task at its last reading less its
    first reading when the task was already there at start, so a task that exits loses at most one interval;
  - /proc/<pid>/stat: resident set, summed per instance (the SPIKE_TAG its environment holds, else its session);
and, at start and end, the busy time of CPUS (e.g. 64-71,104-111) and of SIBLINGS, their hyperthread siblings, from
/proc/stat, and the container's own CPU time from its cgroup (v2 cpu.stat, else v1 cpuacct.usage), so what ran on the
set outside the container is their difference; the siblings run nothing of the container's.
rq_share = run-queue wait / CPU time over the container's tasks; outside_cores = the set's busy time outside the
container / wall: the brief voids a run whose outside_cores over the aiperf window exceeds 2 and logs rq_share and the
siblings' load. Every interval also appends the
cumulative totals to "series" ([t, cpu_s, wait_s, set busy s, container cpu s, sibling busy s]).
"""
import datetime as dt
import json
import os
import signal
import sys
import time

HZ = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def cpus(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def set_busy(want):
    busy = 0
    for line in open("/proc/stat"):
        name, *v = line.split()
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in want:
            v = list(map(int, v))
            busy += v[0] + v[1] + v[2] + v[5] + v[6] + v[7]  # user nice system irq softirq steal
    return busy / HZ


def own_cpu():
    try:
        for line in open("/sys/fs/cgroup/cpu.stat"):
            k, v = line.split()
            if k == "usage_usec":
                return int(v) / 1e6
    except OSError:
        return int(open("/sys/fs/cgroup/cpuacct/cpuacct.usage").read()) / 1e9
    return 0.0


def tag_of(pid, sid):
    try:
        for kv in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
            if kv.startswith(b"SPIKE_TAG="):
                return kv[10:].decode()
    except OSError:
        pass
    return f"sid{sid}"


def main():
    out, want, sib = sys.argv[1], cpus(sys.argv[2]), cpus(sys.argv[3])
    step = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    me = os.getpid()
    series = []
    tasks, base, rss_peak, total_peak, first = {}, {}, {}, 0, True
    t0, busy0, sib0, own0 = time.time(), set_busy(want), set_busy(sib), own_cpu()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    while True:
        rss = {}
        for pid in os.listdir("/proc"):
            if not pid.isdigit() or int(pid) == me:
                continue
            try:
                st = open(f"/proc/{pid}/stat").read()
                f = st[st.rindex(")") + 2:].split()
                tag = tag_of(pid, f[3])
                rss[tag] = rss.get(tag, 0) + int(f[21]) * PAGE
                for tid in os.listdir(f"/proc/{pid}/task"):
                    tst = open(f"/proc/{pid}/task/{tid}/stat").read()
                    born = tst[tst.rindex(")") + 2:].split()[19]
                    run, wait, _ = map(int, open(f"/proc/{pid}/task/{tid}/schedstat").read().split())
                    if first:
                        base[(tid, born)] = (run, wait)
                    tasks[(tid, born)] = (run, wait)
            except (OSError, ValueError, IndexError):
                continue
        for k, v in rss.items():
            rss_peak[k] = max(rss_peak.get(k, 0), v)
        total_peak = max(total_peak, sum(rss.values()))
        first = False
        series.append([round(time.time(), 2),
                       round(sum(r - base.get(k, (0, 0))[0] for k, (r, _) in tasks.items()) / 1e9, 2),
                       round(sum(w - base.get(k, (0, 0))[1] for k, (_, w) in tasks.items()) / 1e9, 2),
                       round(set_busy(want) - busy0, 2), round(own_cpu() - own0, 2), round(set_busy(sib) - sib0, 2)])
        if stop:
            break
        time.sleep(step)
    wall = time.time() - t0
    cpu = sum(r - base.get(k, (0, 0))[0] for k, (r, _) in tasks.items()) / 1e9
    wait = sum(w - base.get(k, (0, 0))[1] for k, (_, w) in tasks.items()) / 1e9
    own = own_cpu() - own0
    outside = set_busy(want) - busy0 - own
    sib_busy = set_busy(sib) - sib0
    json.dump({"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "wait_s": round(wait, 1),
               "rq_share": round(wait / cpu, 4) if cpu else None, "tasks": len(tasks),
               "container_cpu_s": round(own, 1), "outside_cpu_s": round(outside, 1),
               "outside_share": round(outside / (wall * len(want)), 4) if wall else None,
               "outside_cores": round(outside / wall, 2) if wall else None,
               "sibling_cpu_s": round(sib_busy, 1),
               "sibling_share": round(sib_busy / (wall * len(sib)), 4) if wall else None,
               "rss_peak_bytes": rss_peak, "rss_peak_total_bytes": total_peak, "n_cpus": len(want),
               "n_siblings": len(sib), "series": series}, open(out, "w"))


def window(out, start, end):
    d = json.load(open(out))
    a, b = (dt.datetime.fromisoformat(x.rstrip("Z")).replace(tzinfo=dt.timezone.utc).timestamp() for x in (start, end))
    s = d["series"]
    i = max((k for k, row in enumerate(s) if row[0] <= a), default=0)
    j = min((k for k, row in enumerate(s) if row[0] >= b), default=len(s) - 1)
    t, cpu, wait, busy, own, sib = (s[j][n] - s[i][n] for n in range(6))
    d["window"] = {"start": start, "end": end, "span_s": round(t, 1), "cpu_s": round(cpu, 1), "wait_s": round(wait, 1),
                   "rq_share": round(wait / cpu, 4) if cpu else None,
                   "outside_share": round((busy - own) / (t * d["n_cpus"]), 4) if t else None,
                   "outside_cores": round((busy - own) / t, 2) if t else None,
                   "sibling_share": round(sib / (t * d["n_siblings"]), 4) if t else None}
    json.dump(d, open(out, "w"))
    print(json.dumps(d["window"]))


if __name__ == "__main__":
    window(*sys.argv[2:5]) if sys.argv[1] == "--window" else main()
