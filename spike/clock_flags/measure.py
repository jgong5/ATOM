# SPDX-License-Identifier: MIT
"""The clock-flag spike's measurements (stdlib only).

measure.py sample OUT STOP: in the timing container, every 2 s until the file STOP exists, each thread's on-CPU and
    run-queue wait (/proc/*/task/*/schedstat) of every process this PID namespace shows but its own, and a row of
    OUT's .jsonl: the wall time, those summed over every thread seen, each at its last reading, the container's CPU
    time (its cgroup: cpuacct on cgroup v1 as on node2, cpu.stat on v2 as on g08), and the busy time of its CPUs and
    of their sibling threads (/proc/stat; g08 has no sibling threads, so 0 there). Then OUT, the
    figures over the whole span (load): "cpu_s", "wait_s", "wait_share", and the load in busy cores, "own_cores" the
    container's, "outside_cores" the rest on its CPUs, "sibling_cores" all on the siblings.
measure.py result RUN [SOCKMON]: RUN/result.json from a finished run.sh RUN (its bulky files are kept: the step
    tables and engine steps are compared and checked after it, spike/x6596/node.sh):
    window_s   the graded client run's aiperf window, its first "Phase warmup (warmup) started" to its last "Phase
               profiling (profiling) complete" (aiperf 0.16 names them "Phase agentic.warmup (warmup)" and "Phase
               agentic.profiling (profiling)"; the run's aiperf.log, wall stamps, full or time-of-day), as the speed
               spike #4315 times a run; warmup_s and profiling_s its two parts; window_start and window_end its stamps;
    window_load  the load figures over that window, from sample's rows (RUN.logs/load.jsonl) interpolated to its ends;
    sim_s, client_wall_s, calls, grants: from the graded client run's summary (RUN/client-<last>/summary.json): its
               simulated span, the authority's wall over it, its clock-authority calls (cost.requests_total) and
               grants (schedule.grants_total);
    step_table the authority's step_table.txt, sha256 and lines; steps: each engine step record file (steps/*.jsonl),
               its sha256, the per-run request ids and early-handoff transfer ids (uuid4) ATOM gives renumbered by
               first appearance over all of them;
    summary    aiperf's profile_export_aiperf.csv, sha256; errors: clock errors and tracebacks in the logs;
    records    the client's per-request records (artifacts/profile_export.jsonl) as a sorted multiset, aiperf's
               per-run random ids dropped (the batch S vs T0's bst_post.py), sha256 and count;
    keys       the run file's clock keys (RUN/run_file.json), each absent one as null;
    socket     with SOCKMON (vendor/sockmon.py's rows beside the run): over the window, the busy cores on the run's
               socket outside its CPUs, their siblings and the samplers' own cores, mean and max; those own cores'
               busy cores, mean; and its CPUs' busy-weighted clock (MHz).
measure.py table RUN...: per run, its raw counters; then per cell and setting, each figure against the cell's default
    runs. A run whose outside load on its CPUs over the aiperf window exceeds 2 busy cores is void and left out of the
    second table; its run-queue wait and the load on the sibling threads are logged, not void rules.
"""

import bisect
import hashlib
import json
import os
import re
import statistics
import sys
import time
from datetime import date, datetime
from pathlib import Path

ID = re.compile(rb"(?:chatcmpl|early)-[0-9a-f]{32}|xfer-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
# the run-file keys a setting flips, each as `compass/engines/atom/drive/runfile.py` writes it
KEYS = ("local_grants", "wide_local_grants", "select_serve", "decode_lead", "store_paired", "stream_bypass",
        "ids_by_ref", "rare_full_gc", "decode_idle_floor", "kv_early_handoff")
# aiperf's per-run random ids, dropped from a record before it is hashed
RANDOM = {"x_request_id", "x_correlation_id", "root_correlation_id", "parent_correlation_id", "worker_id",
          "record_processor_id"}
ERROR = re.compile(r"BackdatedEvent|Straggler|ClockAbort|ServeError|Traceback")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) - ")
SHORT = re.compile(r"^(\d\d:\d\d:\d\d\.\d+) +[A-Z]+ ")
PHASE = re.compile(r"Phase (?:\w+\.)?(warmup|profiling) \((\w+)\) (started|complete)")
VOID = 2.0  # busy cores of outside load


def cpus(text):
    out = []
    for part in text.strip().split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def busy():
    """Each CPU's busy time so far, in clock ticks: all but idle and iowait."""
    out = {}
    for line in open("/proc/stat"):
        f = line.split()
        if f[0][:3] == "cpu" and f[0][3:].isdigit():
            n = list(map(int, f[1:9]))
            out[int(f[0][3:])] = sum(n) - n[3] - n[4]
    return out


def usage():
    """The container's CPU time so far, in seconds (cgroup v1, else v2)."""
    try:
        return int(open("/sys/fs/cgroup/cpuacct/cpuacct.usage").read()) / 1e9
    except FileNotFoundError:
        return next(int(v) for k, v in map(str.split, open("/sys/fs/cgroup/cpu.stat")) if k == "usage_usec") / 1e6


def sample(out, stop):
    v1 = "/sys/fs/cgroup/cpuset/cpuset.cpus"
    mine = cpus(text := open(v1 if os.path.exists(v1) else "/sys/fs/cgroup/cpuset.cpus.effective").read())
    sib = sorted({s for c in mine for s in cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
                                                .read())} - set(mine))
    tick, seen, me, rows = os.sysconf("SC_CLK_TCK"), {}, str(os.getpid()), open(Path(out).with_suffix(".jsonl"), "w")

    def row():
        b = busy()
        r = [time.time(), *(sum(v[i] for v in seen.values()) / 1e9 for i in (0, 1)), usage(),
             sum(b[c] for c in mine) / tick, sum(b[c] for c in sib) / tick]
        print(json.dumps(r), file=rows, flush=True)
        return r

    first = row()
    while True:
        for pid in filter(str.isdigit, os.listdir("/proc")):
            if pid == me:
                continue
            try:
                for tid in os.listdir(f"/proc/{pid}/task"):
                    cpu, wait = open(f"/proc/{pid}/task/{tid}/schedstat").read().split()[:2]
                    seen[tid] = (int(cpu), int(wait))
            except OSError:
                pass
        last = row()
        if os.path.exists(stop):
            break
        time.sleep(2)
    json.dump({**load(first, last), "cpus": text.strip(), "siblings": ",".join(map(str, sib))}, open(out, "w"))


def load(a, b):
    """The figures between two of sample's rows."""
    wall, cpu, wait, own, mine, sib = (y - x for x, y in zip(a, b))
    return {"cpu_s": cpu, "wait_s": wait, "wait_share": wait / cpu if cpu else None, "sampled_s": wall,
            "own_cores": own / wall, "outside_cores": (mine - own) / wall, "sibling_cores": sib / wall}


def at(rows, t):
    """sample's row at wall time t, interpolated between the two rows around it."""
    i = bisect.bisect([r[0] for r in rows], t)
    if not 0 < i < len(rows):
        raise ValueError(f"no sample around {t}")
    a, b = rows[i - 1], rows[i]
    return [x + (y - x) * (t - a[0]) / (b[0] - a[0]) for x, y in zip(a, b)]


def sha(path, lines=False):
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for line in f:
            h.update(line)
            n += 1
    return [h.hexdigest(), n] if lines else h.hexdigest()


def stamps(log):
    """Each line's wall time (s since the epoch, the host's zone), or None: a full stamp, else a time of day dated
    from the log's mtime, walked back over every midnight the log crosses (as #4921's spike/window.py reads one)."""
    lines = open(log, errors="replace").read().splitlines()
    shorts = [SHORT.match(x) for x in lines]
    day = datetime.fromtimestamp(os.path.getmtime(log)).date()
    if not any(STAMP.match(x) for x in lines):
        day = date.fromordinal(day.toordinal() - sum(1 for a, b in zip(shorts, shorts[1:]) if a and b and b[1] < a[1]))
    last = None
    for x, sh in zip(lines, shorts):
        m = STAMP.match(x)
        if m:
            t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S.%f")
        elif sh:
            t = datetime.combine(day, datetime.strptime(sh[1], "%H:%M:%S.%f").time())
            if last and t < last:
                day = date.fromordinal(day.toordinal() + 1)
                t = datetime.combine(day, t.time())
        else:
            yield x, None
            continue
        last = t
        yield x, t.timestamp()


def window(log):
    marks = {}
    for line, t in stamps(log):
        e = PHASE.search(line) if t is not None else None
        key = e and {("warmup", "started"): "w", ("profiling", "started"): "p",
                     ("profiling", "complete"): "e"}.get((e[1], e[3]))
        if key and e[1] == e[2] and (key == "e" or key not in marks):
            marks[key] = t
    return {"window_s": marks["e"] - marks["w"], "warmup_s": marks["p"] - marks["w"],
            "profiling_s": marks["e"] - marks["p"], "window_start": marks["w"], "window_end": marks["e"]}


def steps(run):
    ids, out = {}, {}
    for f in sorted(run.glob("**/steps/*.jsonl")):
        h = hashlib.sha256()
        with open(f, "rb") as lines:
            for line in lines:
                h.update(ID.sub(lambda m: b"R%d" % ids.setdefault(m[0], len(ids)), line))
        out[str(f.relative_to(run))] = h.hexdigest()
    return out


def aiperf_log(run):
    return next(p for p in (run / "artifacts" / "logs" / "aiperf.log", run / "client" / "aiperf.log",
                            run / "client" / "logs" / "aiperf.log") if p.is_file())


def records(run):
    out = []
    with open(run / "artifacts" / "profile_export.jsonl", "rb") as f:
        for line in f:
            r = json.loads(line)
            md = r.get("metadata", {})
            for k in [k for k in md if k in RANDOM or k.endswith("_correlation_id")]:
                del md[k]
            out.append(json.dumps(r, sort_keys=True))
    out.sort()
    return [hashlib.sha256("\n".join(out).encode()).hexdigest(), len(out)]


def socket_load(sockmon, a, b):
    rows = [r for r in map(json.loads, open(sockmon)) if a <= r["t"] <= b]
    busy = [r["socket_busy_outside"] for r in rows]
    mhz = [r["lane_mhz_w"] for r in rows if r.get("lane_mhz_w")]
    ours = [r.get("ours_busy", 0) for r in rows]
    return {"rows": len(rows), "outside_mean": round(sum(busy) / len(busy), 2) if busy else None,
            "outside_max": max(busy) if busy else None,
            "ours_mean": round(sum(ours) / len(ours), 2) if ours else None, "mhz": round(sum(mhz) / len(mhz)) if mhz else None}


def result(run, sockmon=None):
    run = Path(run)
    last = max(run.glob("client-*/summary.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    s = json.load(open(last))
    art = run / "artifacts"
    logs = [p for p in [*run.glob("*.log"), *run.glob("*/*.log"), *Path(f"{run}.logs").glob("*.log")] if p.is_file()]
    w = window(aiperf_log(run))
    rows = [json.loads(line) for line in open(f"{run}.logs/load.jsonl")]
    out = {**w, "window_load": load(at(rows, w["window_start"]), at(rows, w["window_end"])),
           "sim_s": s["client_run"]["end"] - s["client_run"]["start"], "client_wall_s": s["cost"]["wall_seconds"],
           "calls": s["cost"]["requests_total"], "grants": s["schedule"]["grants_total"],
           "step_table": sha(run / "step_table.txt", lines=True), "steps": steps(run),
           "summary": sha(art / "profile_export_aiperf.csv"), "records": records(run),
           "keys": {k: json.load(open(run / "run_file.json")).get(k) for k in KEYS},
           "socket": socket_load(sockmon, w["window_start"], w["window_end"]) if sockmon else None,
           "errors": sum(1 for p in logs for line in open(p, errors="replace") if ERROR.search(line))}
    json.dump(out, open(run / "result.json", "w"), indent=1)


def table(runs):
    rows = []
    for r in map(Path, runs):
        if (r / "result.json").is_file():
            rows.append({**json.load(open(r / "timing.json")), **json.load(open(r / "result.json")), "run": r.name})
    print("| Run | Cell | Setting | Head | Window s | Warmup s | Profiling s | Sim span s | Authority wall s | Calls "
          "| Grants | Step table sha256, rows | Steps sha256 | Summary sha256 | Errors | Run-queue wait / CPU, window "
          "(whole run) | Own, outside, sibling cores, window |")
    print("|" + "---|" * 17)
    for x in rows:
        wl, st = x["window_load"], hashlib.sha256(json.dumps(x["steps"], sort_keys=True).encode()).hexdigest()
        print(f"| {x['run']} | {x['cell']} | {x['setting']} | {x['head'][:10]} | {x['window_s']:,.1f} | "
              f"{x['warmup_s']:,.1f} | {x['profiling_s']:,.1f} | {x['sim_s']:,.1f} | {x['client_wall_s']:,.1f} | "
              f"{x['calls']:,} | {x['grants']:,} | {x['step_table'][0][:12]}, {x['step_table'][1]:,} | "
              f"{st[:12]} | {x['summary'][:12]} | {x['errors']} | {wl['wait_share']:.2%} "
              f"({x['wait_share']:.2%}) | {wl['own_cores']:.2f}, {wl['outside_cores']:.2f}, "
              f"{wl['sibling_cores']:.2f} |")
    print()
    print("| Cell | Setting | Runs (void) | Sim wall s, median [min, max] | Change from default | Authority calls "
          "| Grants | Step table identical | Engine steps identical | Client summary identical |")
    print("|" + "---|" * 10)
    by = {}
    for x in rows:
        by.setdefault(x["cell"], {}).setdefault(x["setting"], []).append(x)
    for cell, settings in by.items():
        ok = lambda xs: [x for x in xs if x["window_load"]["outside_cores"] <= VOID and x["client_rc"] == 0
                         and x["server_rc"] == 0]
        base = ok(settings.get("default", []))
        ref = statistics.median(x["window_s"] for x in base) if base else None
        for setting, xs in settings.items():
            good = ok(xs)
            if not good:
                print(f"| {cell} | {setting} | 0 ({len(xs)}) | | | | | | | |")
                continue
            walls = [x["window_s"] for x in good]
            med = statistics.median(walls)
            same = lambda k: "yes" if base and all(x[k] == base[0][k] for x in good) else "no"
            span = lambda k: f"{min(x[k] for x in good):,}" + (
                f" to {max(x[k] for x in good):,}" if len({x[k] for x in good}) > 1 else "")
            change = f"{(med / ref - 1) * 100:+.1f}%" if ref else ""
            print(f"| {cell} | {setting} | {len(good)} ({len(xs) - len(good)}) | {med:,.0f} [{min(walls):,.0f}, "
                  f"{max(walls):,.0f}] | {change} | {span('calls')} | {span('grants')} | {same('step_table')} | "
                  f"{same('steps')} | {same('summary')} |")


if __name__ == "__main__":
    {"sample": sample, "result": result, "table": lambda *r: table(r)}[sys.argv[1]](*sys.argv[2:])
