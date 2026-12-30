# SPDX-License-Identifier: MIT
"""post6597.py RUN CONTEND KEY=VALUE...: one finished run's facts and its verdict under rules.py (stdlib only).

Runs on the node after spike/send_floor/result.py (RUN/result.json), the batch S vs T0's bst_post.py (RUN/bst.json)
and causality.py (RUN/causality.json). Writes RUN/post.json and prints one line. KEY=VALUE from the lane: kind, lane,
tree, sha, try, store_before, store_after, has_tokstore (0/1), other_same_socket (0/1: the other lane shares this
lane's socket, so its busy cores leave the socket's outside load); causality=FILE, the causality JSON to read (default
RUN/causality.json: node/rejudge.sh reads a re-judged one).
CONTEND is contend_bst.py's 30 s rows; their socket outside load less the other lane's, over the aiperf window, is the
QUIET figure (mean and max); a run with no rows in its window is void.
segment=DIR point=P out=FILE [sched=FILE] tree_dir=T: an earlier client segment of the run's server (HPP.sh's
RUN/sim/seg_<conc>), posted as point P to FILE: its window from DIR's aiperf log (T's spike/window.py), its client wall
and export from DIR, its lane clock and run_delay from CONTEND's rows in that window, its LP main threads' run_delay
from FILE (schedpost over the segment), its own set's outside load from sample.py --window over a copy of the run's
sample.json (OUT.sample.json beside FILE); rc, errors, aborts and causality are the run's. The store's growth is the
run's, over both segments, so a segment is never judged cold.
"""

import gzip
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ beside the scripts (a VER copy is checked by its MD5SUMS) or in a tree
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else {}


def utc(stamp):
    return (
        datetime.fromisoformat(stamp.rstrip("Z"))
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def socket_foreign(contend, start, end, same):
    if not (start and end and Path(contend).is_file()):
        return None, None
    a, b = utc(start), utc(end)
    with open(contend) as f:
        rows = [r for r in map(json.loads, f) if "t" in r and a < r["t"] <= b + 30]
    xs = [max(0.0, r["sock_out"] - (r["other"] if same else 0.0)) for r in rows]
    return (round(sum(xs) / len(xs), 2), round(max(xs), 2)) if xs else (None, None)


def lp_delay(sched):
    """The LP main thread that waited runnable longest over the window (schedpost's sched.json), its share of wall."""
    rows = [
        x
        for x in ((sched.get("window") or {}).get("threads") or [])
        if rules.LP_MAIN.match(str(x.get("role")))
    ]
    top = max(rows, key=lambda x: x["run_delay_per_wall"], default=None)
    return {
        "lp_run_delay_max": top["run_delay_per_wall"] if top else None,
        "lp_run_delay_role": top["role"] if top else None,
    }


def offload_profile(run):
    """(state, lines) of a run's P OFFLOAD_PROFILE: "on" / "off" by P's words, the PREFILL_ENV line timed.sh writes in
    RUN/env.txt (rules.offload_profile_of_words; None without it); and its [OFFLOAD-PERF] / [OFFLOAD-SAVE-PROF] /
    [OFFLOAD-LOAD-PROF] lines in P's own logs, the files under RUN/sim/prefill*/ (its server.log, or server.log.gz once
    gzipped; a segment's are its server's), counted to 1000 a file: what P really ran with, words from the container's
    own env included. None unless such a file was read (RUN/sim/prefill.log, deploy.sh's command log, is not one): a
    missing or moved log is never read as no lines. A re-judge of a copy without them (RES's) keeps the count the
    node's post (RUN/post.json) took."""
    words = None
    env = Path(run) / "env.txt"
    if env.is_file():
        for line in env.read_text(errors="replace").splitlines():
            if line.startswith("PREFILL_ENV="):
                words = line[len("PREFILL_ENV="):]
    sim = Path(run) / "sim"
    logs = sorted(f for d in sorted(sim.glob("prefill*")) if d.is_dir() for f in d.rglob("*")
                  if f.is_file() and (f.name.endswith(".log") or f.name.endswith(".log.gz")))
    lines = None
    for f in logs:
        n = 0
        with (gzip.open(f, "rb") if f.name.endswith(".gz") else open(f, "rb")) as h:
            for line in h:
                if rules.OFFLOAD_LINES.search(line):
                    n += 1
                    if n == 1000:
                        break
        lines = (lines or 0) + n
    if lines is None:
        earlier = load(Path(run) / "post.json").get("offload_profile_lines")
        lines = earlier if isinstance(earlier, int) else None
    return rules.offload_profile_of_words(words), lines


def segment(kv, res, contend):
    """An earlier client segment: (res, export, window stats, requests) with the segment's own figures."""
    sys.path.insert(0, str(Path(kv["tree_dir"]) / "spike"))
    import window

    d = Path(kv["segment"])
    ph = window.phases(window.aiperf_log(str(d)))
    a, b = ph.get(("warmup", "started")) or ph.get(("profiling", "started")), ph.get(("profiling", "complete"))
    pa, pb = ph.get(("profiling", "started")), ph.get(("profiling", "complete"))
    seg = {
        **res,
        "point": kv["point"],
        "client_wall_s": load(d / "client_wall.json").get("client_wall_s"),
        "window_s": round((b - a).total_seconds(), 1) if a and b else None,
        "profiling_s": round((pb - pa).total_seconds(), 1) if pa and pb else None,
        "start": f"{a:%FT%T}" if a else None,
        "end": f"{b:%FT%T}" if b else None,
    }
    rows = []
    if a and b and Path(contend).is_file():
        t0, t1 = utc(seg["start"]), utc(seg["end"])
        with open(contend) as f:
            rows = [r for r in map(json.loads, f) if "t" in r and t0 < r["t"] <= t1 + 30]
    # the lane set's own outside load over the segment's window: sample.py --window over a copy of the run's
    # sample.json (the run's own file keeps OUT's window, which result.py read for the last segment)
    seg["outside_cores"] = None
    sj = Path(kv["_run"]) / "sample.json"
    if a and b and sj.is_file():
        cp = Path(kv["out"]).with_suffix(".sample.json")
        shutil.copyfile(sj, cp)
        w = subprocess.run(
            [sys.executable, "-B", "-I", str(Path(kv["tree_dir"]) / "spike" / "sample.py"), "--window", str(cp),
             f"{a:%FT%T}Z", f"{b:%FT%T}Z"],
            capture_output=True, text=True, check=False,
        )
        if w.returncode == 0 and w.stdout.strip():
            seg["outside_cores"] = json.loads(w.stdout.strip().splitlines()[-1]).get("outside_cores")
    mhz = [r["mhz"] for r in rows if r.get("mhz")]
    timed = [r for r in rows if "run_delay_s" in r]
    tw = sum(r["dt"] for r in timed)
    win = {
        "lane_mhz_mean": round(sum(mhz) / len(mhz)) if mhz else None,
        "run_delay_per_wall": round(sum(r["run_delay_s"] for r in timed) / tw, 4) if tw else None,
        "other_lane_mean": round(sum(r.get("other", 0) for r in rows) / len(rows), 2) if rows else None,
        "foreign_mean": round(sum(r.get("foreign", 0) for r in rows) / len(rows), 2) if rows else None,
    }
    n = None
    if (d / "artifacts" / "profile_export.jsonl").is_file():
        with open(d / "artifacts" / "profile_export.jsonl", "rb") as f:
            n = sum(1 for _ in f)
    return seg, load(d / "artifacts" / "profile_export_aiperf.json"), win, n


def main():
    run, contend = Path(sys.argv[1]), sys.argv[2]
    kv = dict(a.split("=", 1) for a in sys.argv[3:])
    res, bst, cau = (
        load(run / "result.json"),
        load(run / "bst.json"),
        load(kv.get("causality") or run / "causality.json"),
    )
    exp = load(run / "sim" / "artifacts" / "profile_export_aiperf.json")
    win = (bst.get("contention") or {}).get("window") or {}
    nreq = ((bst.get("hashes") or {}).get("records") or {}).get("n")
    sched = load(run / "sched.json")
    if kv.get("segment"):
        kv["_run"] = str(run)
        res, exp, win, nreq = segment(kv, res, contend)
        sched = load(kv["sched"]) if kv.get("sched") else {}
        kv["store_after"] = kv.get("store_before")
    mean, peak = socket_foreign(
        contend, res.get("start"), res.get("end"), kv.get("other_same_socket") == "1"
    )
    try:
        growth = int(kv["store_after"]) - int(kv["store_before"])
    except (KeyError, TypeError, ValueError):
        growth = None
    r = {
        "tag": run.name,
        "kind": kv.get("kind"),
        "lane": kv.get("lane"),
        "tree": kv.get("tree"),
        "sha": kv.get("sha"),
        "hp_manifest_sha256": kv.get("hp_manifest"),
        "image": kv.get("image"),
        "image_id": kv.get("image_id"),
        "label": rules.label(kv.get("sha")),
        "try": kv.get("try"),
        "point": res.get("point"),
        "host": res.get("host"),
        "cpus": res.get("cpus"),
        "client_wall_s": res.get("client_wall_s"),
        "window_s": res.get("window_s"),
        "warmup_s": res.get("warmup_s"),
        "profiling_s": res.get("profiling_s"),
        "start": res.get("start"),
        "end": res.get("end"),
        "rc": [res.get("client_rc"), res.get("deploy_rc")],
        "errors": res.get("errors"),
        "aborts": len(res.get("aborts") or []),
        "causality_ok": bool(cau.get("ok")),
        "aiperf_version": exp.get("aiperf_version"),
        "requests": nreq,
        "has_tokstore": kv.get("has_tokstore") == "1",
        "store_growth": growth,
        "socket_foreign_mean": mean,
        "socket_foreign_max": peak,
        "other_lane_mean": win.get("other_lane_mean"),
        "foreign_mean": win.get("foreign_mean"),
        "set_outside_cores": res.get("outside_cores"),
        "lane_mhz": win.get("lane_mhz_mean"),
        "run_delay_per_wall": win.get("run_delay_per_wall"),
        **lp_delay(sched),
        "memory": bst.get("memory"),
        "hashes": bst.get("hashes"),
        **dict(zip(("offload_profile", "offload_profile_lines"), offload_profile(run))),
    }
    if kv.get("segment"):
        r.update(tag=kv.get("tag", r["tag"]), segment_of=run.name, hashes=None)
    r["verdict"] = rules.verdict(r)
    Path(kv.get("out", run / "post.json")).write_text(json.dumps(r, indent=1))
    v = r["verdict"]
    state = "counted" if v["counted"] else ("void" if v["void"] else "not counted")
    print(
        f"{r['tag']}: {state}; client wall {r['client_wall_s']} s, window {r['window_s']} s, socket outside "
        f"{mean}/{peak}, MHz {r['lane_mhz']}, run_delay {r['run_delay_per_wall']} (LP main {r['lp_run_delay_max']}), store +{growth}"
        + (f"; void: {'; '.join(v['void_why'])}" if v["void"] else "")
        + (f"; not counted: {'; '.join(v['bad'])}" if v["bad"] else "")
        + (f"; provisional: {'; '.join(v['provisional'])}" if v["provisional"] else "")
    )


if __name__ == "__main__":
    main()
