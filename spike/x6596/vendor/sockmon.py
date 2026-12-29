# sockmon.py OUT CPUS SIBS: every 5 s one JSON line to OUT: unix time, busy cores on this lane's socket outside the
# lane's CPUS+SIBS, busy cores on the whole node, and the lane CPUs' mean scaling_cur_freq (MHz). For the tables'
# per-run note on neighbour load and clocks (owner's ruling 2026-12-18); summarised over the aiperf window afterwards.
# jgong5/ATOM#6596: OURS, an optional 4th argument, the cores of this spike's own samplers: left out of
# socket_busy_outside and reported apart as ours_busy.
import json, os, sys, time
def parse(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out
out, cpus, sibs = sys.argv[1], parse(sys.argv[2]), parse(sys.argv[3])
ours = parse(sys.argv[4]) if len(sys.argv) > 4 else []
pkg = lambda c: int(open(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id").read())
allc = sorted(int(d[3:]) for d in os.listdir("/sys/devices/system/cpu") if d[3:].isdigit())
mine = set(cpus) | set(sibs) | set(ours); sock = pkg(cpus[0]); sockc = [c for c in allc if pkg(c) == sock and c not in mine]
def stat():
    r = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split(); v = list(map(int, f[1:9])); idle = v[3] + v[4]; r[int(f[0][3:])] = (sum(v) - idle, sum(v))
    return r
def freq(c):
    try: return int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read()) / 1000
    except OSError: return None
prev = stat()
with open(out, "a") as fh:
    while True:
        time.sleep(5)
        cur = stat()
        busy = {c: (cur[c][0] - prev[c][0]) / max(1, cur[c][1] - prev[c][1]) for c in cur if c in prev}
        prev = cur
        fq = {c: freq(c) for c in cpus}; mhz = [m for m in fq.values() if m is not None] or [0]
        hot = [fq[c] for c in cpus if fq[c] is not None and busy.get(c, 0) >= 0.5]
        wb = [(fq[c], busy.get(c, 0)) for c in cpus if fq[c] is not None]; ws = sum(b for _, b in wb)
        fh.write(json.dumps({"t": round(time.time(), 1), "socket": sock, "socket_busy_outside": round(sum(busy.get(c, 0) for c in sockc), 2),
                             "node_busy": round(sum(busy.values()), 2), "lane_busy": round(sum(busy.get(c, 0) for c in cpus), 2), "ours_busy": round(sum(busy.get(c, 0) for c in ours), 2),
                             "lane_mhz": round(sum(mhz) / len(mhz)),
                             "lane_mhz_busy": round(sum(hot) / len(hot)) if hot else None,
                             "lane_mhz_w": round(sum(f * b for f, b in wb) / ws) if ws > 0.05 else None}) + "\n"); fh.flush()
