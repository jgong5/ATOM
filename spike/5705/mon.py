# SPDX-License-Identifier: MIT
"""mon.py OUT PERIOD SLOT=CPUS ...: the outside load on each slot of #5809's pair, on the AAC node's host, at nice 19.
dsv41speed/bin/mon38.py's lines (sumD.py reads them), less docker: a slot's own processes are this user's whose
affinity lies inside it (each cell runs under taskset on its slot; rootless podman runs them as this user). Every
PERIOD s one JSON line: t; per slot busy (busy CPUs over its CPUs), mine (its processes' CPU), others (busy - mine),
ccd ([CCD, busy] per 8-core CCD, both SMT threads: CPU n is on CCD (n % 128) // 8), rss_gib; numa MemFree; load1."""
import json
import os
import sys
import time

out, period = sys.argv[1], float(sys.argv[2])
HZ, PAGE, UID = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE"), os.getuid()


def cpuset(text):
    ids = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        ids.update(range(int(a), int(b or a) + 1))
    return ids


slots = [(s.split("=")[0], cpuset(s.split("=")[1])) for s in sys.argv[3:]]


def stat():
    busy, total = {}, {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and not line.startswith("cpu "):
            p = line.split(); n = int(p[0][3:]); v = [int(x) for x in p[1:]]
            total[n] = sum(v[:8]); busy[n] = total[n] - v[3] - v[4]
    return busy, total


def procs():
    """pid -> (slot, cpu seconds, rss bytes) for this user's processes pinned inside a slot."""
    res = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.stat(f"/proc/{pid}").st_uid != UID:
                continue
            st = open(f"/proc/{pid}/stat").read()
            f = st[st.rindex(")") + 2:].split()
            allowed = next(cpuset(x.split()[1]) for x in open(f"/proc/{pid}/status") if x.startswith("Cpus_allowed_list:"))
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        slot = next((name for name, ids in slots if allowed <= ids), None)
        if slot:
            res[pid] = (slot, (int(f[11]) + int(f[12])) / HZ, int(f[21]) * PAGE)
    return res


def numa():
    res = {}
    for n in (0, 1):
        for line in open(f"/sys/devices/system/node/node{n}/meminfo"):
            if "MemFree:" in line:
                res[n] = round(int(line.split()[-2]) / 1048576.0, 1)
    return res


pb, pt = stat()
pp, t0 = procs(), time.time()
while True:
    time.sleep(period)
    t1 = time.time()
    b, tt = stat()
    pc = procs()
    rec = {"t": round(t1, 1), "slots": {}, "numa": numa(), "load1": float(open("/proc/loadavg").read().split()[0])}
    for name, ids in slots:
        per = {}
        for n in ids:
            per.setdefault((n % 128) // 8, 0.0)
            if tt[n] > pt[n]:
                per[(n % 128) // 8] += (b[n] - pb[n]) / (tt[n] - pt[n])
        busy = sum(per.values())
        mine = sum(cpu - pp.get(pid, (None, 0.0, 0))[1] for pid, (s, cpu, _) in pc.items() if s == name) / (t1 - t0)
        rec["slots"][name] = {"busy": round(busy, 3), "mine": round(max(0.0, mine), 3), "others": round(max(0.0, busy - mine), 3),
                              "ccd": [[c, round(v, 2)] for c, v in sorted(per.items())],
                              "rss_gib": round(sum(r for s, _, r in pc.values() if s == name) / 2**30, 1)}
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    pb, pt, pp, t0 = b, tt, pc, t1
