# SPDX-License-Identifier: MIT
"""The send-floor spike's figures (stdlib only).

result.py RUN [--sockmon FILE]: RUN/result.json from a finished spike/timed.sh run RUNS/TAG:
    setting     from RUN/env.txt's switches but those the cell holds on in every setting (HELD): default, send-floor,
                pp-quiet or tar-cut (spike/send_floor/queue.sh), else every switch on, joined by "+"
    window_s, warmup_s, start, end   the aiperf window (#4921's spike/window.py line in RUN/timed.log)
    wall_s, startup_s, client_rc, deploy_rc   RUN/timed.json
    outside_cores, rq_share   over the window (RUN/sample.json "window")
    socket_outside   busy cores on the lane's socket outside its CPUs over the window, mean and max, and lane_mhz,
                     its CPUs' busy-weighted clock (sockmon.py's rows, spike/send_floor/lane.sh), when FILE is given
    calls, grants    the graded client run's clock-authority requests and grants (its client-<last>/summary.json:
                     cost.requests_total, schedule.grants_total)
    step_table       sha256 and rows of the authority's step_table.txt; steps: one sha256 over every engine step
                     record (steps/*.jsonl) with ATOM's per-run request, early-handoff and transfer ids renumbered by first use
    summary          sha256 of aiperf's profile_export_aiperf.csv (the client summary)
    errors           clock errors and tracebacks in the logs; aborts: each line naming a send below a send floor
    profiling_s      the graded profiling phase alone, "Phase profiling (profiling) started" to its "complete" (#4921's
                     spike/window.py on the run's aiperf.log)
result.py --realsim REAL RUN...: each point's real over simulated wall time; REAL holds a line a point, "POINT
    REAL_MIN OLD_SIM_MIN [REAL_WINDOW_MIN]": #823's real and K2's simulated minutes, both the client's whole run (warmup
    in, the deployment's startup out; each real's aiperf.log spans 0.4 to 0.7 min less, from client start through the
    window), and, when given, the real's #4921 window (warmup start to profiling complete, from its aiperf.log), which
    prints beside the run's own window (RUN/result.json window_s) as a second ratio, the client's start-up out.
result.py --table RUN...: the PR's table, one row per point and setting; each setting's round k against that point's
    default of round k (tags end in _r<k>; a round's runs share one host and one set of CPUs); then one line a run.
"""

import hashlib
import json
import re
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

ID = re.compile(
    rb"(?:chatcmpl|early)-[0-9a-f]{32}|xfer-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
)
ERROR = re.compile(r"BackdatedEvent|Straggler|ClockAbort|ServeError|Traceback")
ABORT = re.compile(r"below \S+ send floor")
SWITCHES = {
    "COMPASS_SEND_FLOOR": "send-floor",
    "COMPASS_PP_QUIET": "pp-quiet",
    "COMPASS_CA_TAR_CUT": "tar-cut",
}
# a cell's own switches, on whatever the setting: K2S keeps K2's TAR cut, as its COMPASS_NER_WIDE=1 needs it
HELD = {"K2S": ("COMPASS_CA_TAR_CUT",)}


def sha(path, lines=False):
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for line in f:
            h.update(line)
            n += 1
    return [h.hexdigest(), n] if lines else h.hexdigest()


def steps(sim):
    ids, h = {}, hashlib.sha256()
    for f in sorted(sim.glob("**/steps/*.jsonl")):
        h.update(str(f.relative_to(sim)).encode())
        with open(f, "rb") as lines:
            for line in lines:
                h.update(
                    ID.sub(lambda m: b"R%d" % ids.setdefault(m[0], len(ids)), line)
                )
    return h.hexdigest()


def grep(paths, pattern):
    out = []
    for p in paths:
        with open(p, errors="replace") as f:
            out += [line.strip()[:300] for line in f if pattern.search(line)]
    return out


def profiling(sim):
    """The profiling phase's wall seconds, by #4921's spike/window.py, or None."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import window

    log = window.aiperf_log(str(sim))
    ph = window.phases(log) if log else {}
    a, b = ph.get(("profiling", "started")), ph.get(("profiling", "complete"))
    return round((b - a).total_seconds(), 1) if a and b else None


def utc(stamp):
    return (
        datetime.fromisoformat(stamp.rstrip("Z"))
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def result(run, sockmon=None):
    run, sim = Path(run), Path(run) / "sim"
    env = dict(
        x.split("=", 1) for x in (run / "env.txt").read_text().splitlines() if "=" in x
    )
    log = (run / "timed.log").read_text()
    head = re.search(r": (\S+) (\S+), tree \S+ \((\w+)\), CPUs ([^\s,]+)", log)
    held = HELD.get(head[1], ())
    on = [SWITCHES[k] for k in SWITCHES if env.get(k) == "1" and k not in held]
    # queue.sh's pp-quiet brings the TAR cut it requires; a run with the floor on too names all three
    setting = (
        "pp-quiet"
        if on in (["pp-quiet"], ["pp-quiet", "tar-cut"])
        else "+".join(on) or "default"
    )
    w = dict(
        kv.split("=", 1)
        for kv in re.findall(r"\b(?:window|warmup|start|end)=[^\s;]+", log)
    )
    win = json.loads((run / "sample.json").read_text()).get("window", {})
    last = max(
        sim.glob("client-*/summary.json"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    s = json.loads(last.read_text())
    logs = [
        p
        for p in (*run.glob("*.log"), *sim.glob("*.log"), *sim.glob("*/*.log"))
        if p.is_file()
    ]
    out = {
        "tag": run.name,
        "cell": head[1],
        "point": head[2],
        "head": head[3],
        "cpus": head[4],
        "host": socket.gethostname().split(".")[0],
        "setting": setting,
        "window_s": float(w["window"]),
        "warmup_s": float(w["warmup"]),
        "profiling_s": profiling(sim),
        "client_wall_s": (
            json.loads((sim / "client_wall.json").read_text())["client_wall_s"]
            if (sim / "client_wall.json").is_file()
            else None
        ),
        "start": w["start"],
        "end": w["end"],
        **json.loads((run / "timed.json").read_text()),
        "outside_cores": win.get("outside_cores"),
        "rq_share": win.get("rq_share"),
        "calls": s["cost"]["requests_total"],
        "grants": s["schedule"]["grants_total"],
        "step_table": sha(sim / "step_table.txt", lines=True),
        "steps": steps(sim),
        "summary": sha(sim / "artifacts" / "profile_export_aiperf.csv"),
        "errors": len(grep(logs, ERROR)),
        "aborts": grep(logs, ABORT),
    }
    if sockmon:
        t0, t1 = utc(out["start"]), utc(out["end"])
        with open(sockmon) as f:
            rows = [r for r in map(json.loads, f) if t0 <= r["t"] <= t1]
        busy = [r["socket_busy_outside"] for r in rows]
        mhz = [r["lane_mhz_w"] for r in rows if r.get("lane_mhz_w")]
        out["socket_outside"] = (
            [round(sum(busy) / len(busy), 2), max(busy)] if busy else None
        )
        out["lane_mhz"] = round(sum(mhz) / len(mhz)) if mhz else None
    (run / "result.json").write_text(json.dumps(out, indent=1))
    print(
        f"{out['tag']}: window {out['window_s']} s, calls {out['calls']:,}, aborts {len(out['aborts'])}"
    )


def row(cell, point, setting, xs, base):
    """One table row: `xs` and `base` map round -> result, the setting's and the point's default's."""
    ks = sorted(xs)
    by = lambda f, fmt: " / ".join(fmt(xs[k][f]) for k in ks)
    if setting == "default":
        change = whole = steps = summary = "-"
    else:
        rel = lambda f: " / ".join(
            f"{(xs[k][f] / base[k][f] - 1) * 100:+.1f}%" if k in base else "-"
            for k in ks
        )
        same = lambda f: all(k in base and xs[k][f] == base[k][f] for k in ks)
        change, whole = rel("window_s"), rel("wall_s")
        steps = "yes" if same("step_table") and same("steps") else "no"
        summary = "yes" if same("summary") else "no"
    grants = " to ".join(f"{g:,}" for g in sorted({xs[k]["grants"] for k in ks}))
    aborts = sum(len(xs[k]["aborts"]) for k in ks)
    return (
        f"| {cell} {point} | {setting} | {by('window_s', lambda v: f'{v:.1f}')} | {change} | {whole} | "
        f"{by('calls', lambda v: f'{v:,}')} | {grants} | {steps} | {summary} | {aborts} |"
    )


def table(runs):
    rows = [
        json.loads((Path(r) / "result.json").read_text())
        for r in runs
        if (Path(r) / "result.json").is_file()
    ]
    points = {}
    for x in rows:
        x["round"] = int(x["tag"].rsplit("_r", 1)[1])
        points.setdefault((x["cell"], x["point"]), {}).setdefault(x["setting"], {})[
            x["round"]
        ] = x
    print(
        "| point | setting | window s, by round | change from default | whole run, change | authority calls "
        "| grants | step tables identical | client summary identical | aborts |"
    )
    print("|" + "---|" * 10)
    for (cell, point), by in points.items():
        for setting in sorted(by, key=lambda s: (s != "default", s)):
            print(row(cell, point, setting, by[setting], by.get("default", {})))
    print()
    for x in sorted(
        rows,
        key=lambda x: (
            x["cell"],
            x["point"],
            x["round"],
            x["setting"] != "default",
            x["setting"],
        ),
    ):
        sock = "/".join(map(str, x.get("socket_outside") or ["n/a"]))
        print(
            f"{x['tag']} {x['host']} cpus={x['cpus']} head={x['head'][:10]} window={x['window_s']} "
            f"warmup={x['warmup_s']} wall={x['wall_s']} {x['start']}..{x['end']} calls={x['calls']} "
            f"grants={x['grants']} steps={x['step_table'][0][:12]}/{x['steps'][:12]} summary={x['summary'][:12]} "
            f"rc={x['client_rc']}/{x['deploy_rc']} errors={x['errors']} aborts={len(x['aborts'])} "
            f"outside_set={x['outside_cores']} rq_share={x['rq_share']} outside_socket={sock} "
            f"MHz={x.get('lane_mhz') or 'n/a'}"
        )


def realsim(real, runs):
    """Real over simulated wall time per point. The simulated figure is the client's wall, launch to return, warmup in
    and the deployment's startup out (K2P's client_wall.json), as K2's sims were timed for #823's simulated minutes, so
    real over simulated compares like for like with #824's ratio; the profiling phase alone is listed beside it.
    """
    with open(real) as f:
        reals = {
            x[0]: [float(v) for v in x[1:]]
            for x in map(str.split, f)
            if x and x[0][0] != "#"
        }
    rows = {}
    for r in runs:
        x = json.loads((Path(r) / "result.json").read_text())
        rows[x["point"]] = x
    print(
        "| point | real, #823 (min) | simulated at the tip, client wall (min) | real / simulated | #824: real / "
        "simulated, K2 at a9d2c1ab4 (min) | window, real / simulated (s) | simulated profiling phase (min) | host, CPUs |"
    )
    print("|" + "---|" * 8)
    for point in sorted(rows, key=lambda p: int(p.lstrip("c"))):
        x, rl = rows[point], reals.get(point)
        cw = x.get("client_wall_s")
        sim = f"{cw / 60:.1f}" if cw else "-"
        ratio = f"{rl[0] / (cw / 60):.2f}" if rl and cw else "-"
        old = f"{rl[0] / rl[1]:.2f} ({rl[0]} / {rl[1]})" if rl else "-"
        prof = f"{x['profiling_s'] / 60:.1f}" if x.get("profiling_s") else "-"
        win = (
            f"{rl[2] * 60 / x['window_s']:.2f} ({rl[2] * 60:.0f} / {x['window_s']:.0f})"
            if rl and len(rl) > 2 and x.get("window_s")
            else "-"
        )
        print(
            f"| {point} | {rl[0] if rl else '-'} | {sim} | {ratio} | {old} | {win} | {prof} | {x['host']}, {x['cpus']} |"
        )


if __name__ == "__main__":
    if sys.argv[1] == "--table":
        table(sys.argv[2:])
    elif sys.argv[1] == "--realsim":
        realsim(sys.argv[2], sys.argv[3:])
    else:
        result(sys.argv[1], sys.argv[3] if sys.argv[2:3] == ["--sockmon"] else None)
