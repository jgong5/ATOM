#!/usr/bin/env python3
"""window.py RUN_DIR...: each run's aiperf window and deployment startup, one tab-separated line a run.

window: "Phase warmup (warmup) started" to "Phase profiling (profiling) complete" in the run's aiperf.log (the profiling
start when the run has no warmup phase), as #4315 measured it; aiperf stamps wall time in real and simulated runs alike.
startup: deploy.sh's "deployment up ... after N s" in the record's logs/driver.log when there is one; else spike/timed.sh's
own startup_s (a timed run: timed.json in the run dir or beside it); else the first "[atom HH:MM:SS]" stamp of server.log (or prefill*.log, prefill*/server.log and the decode side's) to
server.json's mtime, as `compass record` and `compass run` leave them.
"""
import datetime as dt
import glob
import json
import os
import re
import sys

FULL = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) - ")
SHORT = re.compile(r"^(\d\d:\d\d:\d\d\.\d+) +[A-Z]+ ")
ATOM = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\]")


def aiperf_log(run):
    for p in ("artifacts/logs/aiperf.log", "client/aiperf.log", "client/logs/aiperf.log"):
        if os.path.isfile(os.path.join(run, p)):
            return os.path.join(run, p)
    return None


def phases(path):
    """{(phase, event): first datetime}; short stamps take the log's mtime date, rolling over midnight."""
    day = dt.datetime.fromtimestamp(os.path.getmtime(path), dt.timezone.utc).date()
    lines = open(path, errors="replace").read().splitlines()
    shorts = [SHORT.match(x) for x in lines]
    if not any(FULL.match(x) for x in lines):  # short stamps only: walk back from the mtime's date
        n = sum(1 for a, b in zip(shorts, shorts[1:]) if a and b and b[1] < a[1])
        day -= dt.timedelta(days=n)
    out, last = {}, None
    for x, s in zip(lines, shorts):
        m = FULL.match(x)
        if m:
            t = dt.datetime.fromisoformat(m[1])
        elif s:
            t = dt.datetime.combine(day, dt.time.fromisoformat(s[1]))
            if last and t < last:
                day += dt.timedelta(days=1)
                t += dt.timedelta(days=1)
        else:
            continue
        last = t
        e = re.search(r"Phase (warmup|profiling) \(\w+\) (started|complete)", x)
        if e:
            out.setdefault((e[1], e[2]), t)
    return out


def startup(run):
    for drv in (os.path.join(run, "..", "logs", "driver.log"), os.path.join(run, "logs", "driver.log")):
        if os.path.isfile(drv):
            m = re.search(r"deployment up at \S+ after (\d+) s", open(drv, errors="replace").read())
            if m:
                return float(m[1]), "driver.log"
    t = next((p for p in (os.path.join(run, "timed.json"), os.path.join(run, "..", "timed.json")) if os.path.isfile(p)), "")
    if t:
        return json.load(open(t))["startup_s"], "timed.json"
    sj = os.path.join(run, "server.json")
    logs = [os.path.join(run, "server.log")]
    for side in ("prefill", "decode"):  # a P/D run's servers log as SIDE*.log or SIDE*/server.log
        logs += sorted(glob.glob(os.path.join(run, side + "*.log")) + glob.glob(os.path.join(run, side + "*", "server.log")))
    if not os.path.isfile(sj):
        return None, "no server.json"
    ready = dt.datetime.fromtimestamp(os.path.getmtime(sj), dt.timezone.utc).replace(tzinfo=None)
    firsts = []
    for p in logs:
        if os.path.isfile(p):
            for x in open(p, errors="replace"):
                m = ATOM.match(x)
                if m:
                    t = dt.datetime.combine(ready.date(), dt.time.fromisoformat(m[1]))
                    firsts.append(t - dt.timedelta(days=1) if t > ready else t)
                    break
    if not firsts:
        return None, "no [atom] stamp"
    return (ready - min(firsts)).total_seconds(), "server.log to server.json"


def main():
    for run in sys.argv[1:]:
        log = aiperf_log(run)
        if not log:
            print(f"{run}\tNO aiperf.log")
            continue
        ph = phases(log)
        start = ph.get(("warmup", "started")) or ph.get(("profiling", "started"))
        end = ph.get(("profiling", "complete"))
        s, how = startup(run)
        if not (start and end):
            print(f"{run}\tINCOMPLETE\tstart={start}\tend={end}")
            continue
        warm = (ph[("warmup", "complete")] - start).total_seconds() if ("warmup", "complete") in ph else 0.0
        print(f"{run}\twindow={(end - start).total_seconds():.1f}\twarmup={warm:.1f}"
              f"\tstartup={'-' if s is None else f'{s:.0f}'}\tstartup_from={how}\tstart={start:%FT%T}Z\tend={end:%FT%T}Z")


if __name__ == "__main__":
    main()
