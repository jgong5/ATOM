# SPDX-License-Identifier: MIT
"""test_rules.py: each pre-registered rule seen to fire, on stub runs (stdlib only; python3 -B -I test_rules.py, in the
git clone, never in an AAC VER directory or a run copy).

post6597.py turns stub run directories (result.json, bst.json, causality.json, sched.json, the client's export and
contend rows) into post.json; table.py reads them with reals.tsv and k2.tsv. Prints one line a check and "N/N pass".
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # rules.py, imported below: python3 -I leaves this directory off sys.path
sys.dont_write_bytecode = True  # no __pycache__ beside the scripts (put.sh's copies are checked by MD5SUMS)
SNAP = "5d22db8ea6bd082330631cc6f122c836e87e31f2"
ok, n = 0, 0


def check(cond, what):
    global ok, n
    n += 1
    ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {what}")


def run(
    res,
    tag,
    point,
    wall,
    window,
    *,
    kind="timed",
    sha="f" * 40,
    rc=(0, 0),
    causal=True,
    aiperf="0.12.0",
    sock=1.6,
    other=1.5,
    same=1,
    mhz=4900,
    lp_delay=0.01,
    store=(100, 100),
    tok=1,
    requests=4000,
):
    d = Path(res) / tag
    (d / "sim" / "artifacts").mkdir(parents=True)
    start, end = "2026-12-29T03:00:00", "2026-12-29T03:20:00"
    (d / "result.json").write_text(
        json.dumps(
            {
                "point": point,
                "host": "mi355-gpu-44",
                "cpus": "0-15",
                "client_wall_s": wall,
                "window_s": window,
                "warmup_s": 100.0,
                "profiling_s": window - 100,
                "start": start,
                "end": end,
                "client_rc": rc[0],
                "deploy_rc": rc[1],
                "errors": 0,
                "aborts": [],
                "outside_cores": 0.1,
            }
        )
    )
    (d / "bst.json").write_text(
        json.dumps(
            {
                "contention": {
                    "window": {
                        "other_lane_mean": other,
                        "foreign_mean": 3.0,
                        "lane_mhz_mean": mhz,
                        "run_delay_per_wall": 0.09,
                    }
                },
                "hashes": {"records": {"n": requests}, "steps": "s", "summary": "u"},
            }
        )
    )
    (d / "causality.json").write_text(json.dumps({"ok": causal}))
    (d / "sim" / "artifacts" / "profile_export_aiperf.json").write_text(
        json.dumps({"aiperf_version": aiperf})
    )
    (d / "sched.json").write_text(
        json.dumps(
            {
                "window": {
                    "threads": [
                        {"role": "P engine 0", "run_delay_per_wall": lp_delay},
                        {"role": "D worker 0.1", "run_delay_per_wall": 0.3},
                    ]
                }
            }
        )
    )
    t0 = 1798513200.0  # 2026-12-29T03:00:00Z
    c = Path(res) / f"{tag}.contend.jsonl"
    c.write_text(
        "".join(
            json.dumps({"t": t0 + 30 * i, "dt": 30.0, "sock_out": sock, "other": other, "foreign": 3.0, "mhz": mhz, "run_delay_s": 2.7, "cpu_s": 40.0}) + "\n"
            for i in range(1, 40)
        )
    )
    out = subprocess.run(
        [
            sys.executable,
            "-B",
            "-I",
            str(HERE / "post6597.py"),
            str(d),
            str(c),
            f"kind={kind}",
            "lane=A",
            "tree=hpsnp0",
            f"sha={sha}",
            "try=1",
            f"store_before={store[0]}",
            f"store_after={store[1]}",
            f"has_tokstore={tok}",
            f"other_same_socket={same}",
            "image=localhost/xingjche_6597:aiter_c2f06e016",
            "image_id=bc18206e899c",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads((d / "post.json").read_text()), out


with tempfile.TemporaryDirectory() as t:
    res = Path(t) / "res"
    stub = Path(t) / "reals.tsv"  # K2's c128 (two recordings) and c160 figures
    stub.write_text("c128\tcellb2\t24.3\t1319.7\tk2-log\nc128\trr2\t24.3\t1310.1\tk2-log\nc160\tcellb3\t26.1\t1417.8\tk2-log\n")
    os.environ["REALS"] = str(stub)
    r, _ = run(res, "HP_c128_time", "c128", 1200.0, 1100.0)
    check(
        r["verdict"]["counted"] and not r["verdict"]["provisional"],
        "a quiet, warm, causal 0.12.0 run counts",
    )
    check(
        r["image_id"] == "bc18206e899c" and r["image"].endswith("aiter_c2f06e016"),
        "the run records its container's image and id",
    )
    check(
        r["socket_foreign_mean"] == 0.1,
        "the other lane on the socket leaves the quiet figure (1.6 - 1.5)",
    )
    r, _ = run(Path(t) / "x1", "q", "c128", 1200.0, 1100.0, sock=2.2)
    check(
        r["verdict"]["void"] and "socket outside" in r["verdict"]["void_why"][0],
        "socket outside the lanes 0.7 > 0.44: void",
    )
    r, _ = run(Path(t) / "x2", "q", "c128", 1200.0, 1100.0, same=0)
    check(
        r["verdict"]["void"],
        "a lane alone on its socket reads the whole outside load (1.6): void",
    )
    r, _ = run(
        Path(t) / "x3", "q", "c128", 1200.0, 1100.0, store=(100, 600), requests=4000
    )
    check(
        r["verdict"]["void"] and "cold" in r["verdict"]["void_why"][0],
        "500 new store files over 4000 requests: cold, void",
    )
    r, _ = run(Path(t) / "x4", "q", "c128", 1200.0, 1100.0, store=(100, 600), tok=0)
    check(r["verdict"]["counted"], "a tree without the store is never cold")
    r, _ = run(Path(t) / "x5", "q", "c128", 1200.0, 1100.0, mhz=4300, lp_delay=0.05)
    pv = r["verdict"]["provisional"]
    check(
        r["verdict"]["counted"] and len(pv) == 2 and "P engine 0" in pv[1],
        "4300 MHz and 5% LP main run_delay: counted, provisional twice",
    )
    r, _ = run(Path(t) / "x6", "q", "c128", 1200.0, 1100.0, causal=False)
    check(
        not r["verdict"]["counted"] and not r["verdict"]["void"],
        "causality not OK: not counted, not rerun",
    )
    r, _ = run(Path(t) / "x7", "q", "c128", 1200.0, 1100.0, aiperf="0.16.0")
    check(not r["verdict"]["counted"], "aiperf 0.16.0: not counted")
    r, _ = run(Path(t) / "x8", "q", "c128", 1200.0, 1100.0, sha=SNAP)
    check(r["label"] == "snapshot", "a run of wip/p2/hp is labelled snapshot")
    import rules

    check(rules.label("7ac2c640b236bd03a0ce310c59c61f51f4c5c674") == "snapshot+speed-ups"
          and rules.label("29f9334e76efaf1a69a7c55930a20241d8e1031c") == "snapshot+speed-ups without #5841"
          and rules.label("0" * 40) == "stack", "a run of the speed-up tree names it, and of its reverts which")
    # the table: c128 real 24.3 min = 1458 s over 1200 s -> 1.22; c160 1566 s over 1800 s -> 0.87 (window 1417.8/1500)
    run(res, "HP_c160_time", "c160", 1800.0, 1500.0)
    tb = subprocess.run(
        [sys.executable, "-B", "-I", str(HERE / "table.py"), str(res)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    row = {
        ln.split("|")[1].strip(): ln for ln in tb.splitlines() if ln.startswith("| c")
    }
    check(
        "| 1.22 |" in row["c128"] and "| 1.20 |" in row["c128"],
        "c128: 1458 s over 1200 s is 1.22, window 1314.9/1100 is 1.20",
    )
    check(
        "| 0.87 |" in row["c160"] and "below 1" in row["c160"],
        "c160: 0.87 by client wall, below 1",
    )
    check(tb.rstrip().endswith("below 1: c160"), "the points below 1: c160 alone")
    check("no counted run" in row["c1"], "a point without a counted run says so")
    tp = subprocess.run(
        [
            sys.executable,
            "-B",
            "-I",
            str(HERE / "table.py"),
            "--trace-plan",
            "hpsnpT",
            str(res),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    check(
        tp[:4] == ["trace", "c160", "hpsnpT", "HP_c160_trac"],
        "the trace plan: one traced c160 run on the traced tree",
    )
    # the critical path's shares: c160's traced run
    tr, _ = run(res, "HP_c160_trac", "c160", 2400.0, 2000.0, kind="trace")
    crit = {
        "wall": {"window": 1000.0},
        "path": {
            "window": {
                "Store": {"lp_work": 100.0, "transport": 20.0},
                "P stage 2": {"transport": 80.0, "lp_work": 50.0},
                "D engine": {"lp_work": 300.0},
                "P head": {"lp_work": 200.0, "ca_queue": 10.0},
            }
        },
        "stacks": {
            "D engine|profiling": {"buckets_s": {"clock": 150.0, "other": 50.0}},
            "D engine|warmup": {"buckets_s": {"clock": 100.0}},
            "P head|profiling": {
                "buckets_s": {"kv_projection": 120.0, "store_model": 80.0}
            },
            "P stage 2|profiling": {"buckets_s": {"pp_handoff": 50.0}},
        },
    }
    (res / "HP_c160_trac" / "crit.json").write_text(json.dumps(crit))
    sh = subprocess.run(
        [sys.executable, "-B", "-I", str(HERE / "table.py"), "--shares", str(res)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines = [ln for ln in sh.splitlines() if ln.startswith("| ") and "%" in ln]
    check(
        lines[0].startswith("| 25.0% ")
        and "| D engine | lp_work | clock | #6216" in lines[0],
        "the largest share: D engine's clock work, 25.0%, #6216",
    )
    check(
        any("| P head | lp_work | kv_projection | none of" in ln for ln in lines),
        "P head's KV projection: none of the three",
    )
    check(
        any("| P head | lp_work | store_model | #5814" in ln for ln in lines),
        "the head's Store model: #5814",
    )
    check(
        any("| Store | lp_work | - | #5814" in ln for ln in lines),
        "the Store LP's work: #5814",
    )
    check(
        any("| P stage 2 | transport | - | #6212" in ln for ln in lines),
        "a stage's transport: #6212 (closed)",
    )
    check("6 largest of 9 cells" in sh, "six shares shown of the path's nine cells")
    # c120's server runs c160 first: that segment is posted as point c160 (HPP.sh, lane.sh)
    run(Path(t) / "r2", "HP_c120_time", "c120", 1000.0, 950.0)
    seg = Path(t) / "r2" / "HP_c120_time" / "sim" / "seg_c160"
    (seg / "artifacts" / "logs").mkdir(parents=True)
    (seg / "client_wall.json").write_text(json.dumps({"client_wall_s": 1500.0}))
    (seg / "artifacts" / "profile_export_aiperf.json").write_text(json.dumps({"aiperf_version": "0.12.0"}))
    (seg / "artifacts" / "profile_export.jsonl").write_text("{}\n" * 4000)
    (seg / "artifacts" / "logs" / "aiperf.log").write_text(
        "2026-12-29 03:01:00.000 - PhaseRunner - NOTICE - Phase warmup (warmup) started | target\n"
        "2026-12-29 03:05:00.000 - PhaseRunner - NOTICE - Phase profiling (profiling) started | target\n"
        "2026-12-29 03:21:00.000 - PhaseRunner - NOTICE - Phase profiling (profiling) complete | x\n")
    tree = Path(t) / "tree"
    (tree / "spike").mkdir(parents=True)
    (tree / "spike" / "window.py").write_text(subprocess.run(
        ["git", "-C", str(HERE), "show", "2890659183:spike/window.py"], capture_output=True, text=True, check=True).stdout)
    (tree / "spike" / "sample.py").write_text(subprocess.run(
        ["git", "-C", str(HERE), "show", "2890659183:spike/sample.py"], capture_output=True, text=True, check=True).stdout)
    out = Path(t) / "r2" / "HP_c120_time" / "post_c160.json"
    sp = subprocess.run(
        [sys.executable, "-B", "-I", str(HERE / "post6597.py"), str(Path(t) / "r2" / "HP_c120_time"),
         str(Path(t) / "r2" / "HP_c120_time.contend.jsonl"), "kind=timed", "lane=A", "tree=hpsnp0", f"sha={SNAP}",
         "try=1", "store_before=0", "has_tokstore=0", "other_same_socket=1", f"segment={seg}", "point=c160",
         f"out={out}", f"tree_dir={tree}", "tag=HP_c160_time", "image=localhost/xingjche_6597:aiter_c2f06e016", "image_id=bc18206e899c"], capture_output=True, text=True, check=False)
    print(sp.stderr[-800:]) if sp.returncode else None
    p = json.loads(out.read_text())
    check(p["point"] == "c160" and p["window_s"] == 1200.0 and p["client_wall_s"] == 1500.0 and p["requests"] == 4000,
          "the c160 segment: its own window (1,200 s), client wall and requests")
    check(p["tag"] == "HP_c160_time" and p["segment_of"] == "HP_c120_time" and p["verdict"]["counted"], "posted as c160, counted")
    (Path(t) / "r3" / "HP_c160_time").mkdir(parents=True)
    (Path(t) / "r3" / "HP_c160_time" / "post.json").write_text(out.read_text())
    tb = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(Path(t) / "r3")], capture_output=True, text=True, check=True).stdout
    row = next(ln for ln in tb.splitlines() if ln.startswith("| c160 "))
    check("| 1.04 |" in row and "first segment of HP_c120_time" in row and "snapshot" in row,
          "the table: c160 1566 s over 1500 s is 1.04, marked as c120's first segment, snapshot")
    # one tree at a time: a second tree's run refuses without --sha; a result set aside as TAG.old<stamp> is not read
    mt = Path(t) / "mt"
    run(mt, "HP_c128_time", "c128", 1200.0, 1100.0, sha=SNAP)
    run(mt, "HP_c128_time.old20261229T030000", "c128", 600.0, 600.0, sha=SNAP)
    run(Path(t) / "mt2", "HP_c128_time", "c128", 900.0, 900.0)
    two = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(mt), str(Path(t) / "mt2")], capture_output=True, text=True, check=False)
    check(two.returncode != 0 and "name one with --sha" in two.stderr, "runs of two trees without --sha: refused")
    one = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), "--sha", SNAP, str(mt), str(Path(t) / "mt2")], capture_output=True, text=True, check=True).stdout
    row = next(ln for ln in one.splitlines() if ln.startswith("| c128 "))
    check("| 20.0 |" in row and "snapshot" in row, "--sha picks the snapshot's c128 (20.0 min), not the other tree's nor the .old result")
    # a speed-up run not shown identical to the snapshot (retime_cmp's RES/retime_cmp_<sfx>.json) is flagged and warned
    SPD = "7ac2c640b236bd03a0ce310c59c61f51f4c5c674"
    sp = Path(t) / "sp"
    run(sp, "HP_c128_spd1", "c128", 1200.0, 1100.0, sha=SPD)
    tb = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(sp)], capture_output=True, text=True, check=True).stdout
    check("WARNING: speed-up runs not shown identical" in tb and "c128 none" in tb
          and "not shown identical to the snapshot (retime_cmp: none)" in next(ln for ln in tb.splitlines() if ln.startswith("| c128 ")),
          "a speed-up run without retime_cmp's verdict: flagged and warned")
    st = json.loads((sp / "HP_c128_spd1" / "post.json").read_text()).get("hashes", {}).get("step_table", [None])[0]
    (sp / "retime_cmp_spd1.json").write_text(json.dumps({"sha": SPD, "points": {"c128": "UNSETTLED"}, "step_tables": {"c128": st}}))
    tb = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(sp)], capture_output=True, text=True, check=True).stdout
    check("c128 UNSETTLED" in tb, "an UNSETTLED one: warned")
    (sp / "retime_cmp_spd1.json").write_text(json.dumps({"sha": SPD, "points": {"c128": "SAME"}, "step_tables": {"c128": "other"}}))
    tb = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(sp)], capture_output=True, text=True, check=True).stdout
    check("judged on another run" in tb, "SAME for another run of the point (a rerun since): warned")
    (sp / "retime_cmp_spd1.json").write_text(json.dumps({"sha": SPD, "points": {"c128": "SAME"}, "step_tables": {"c128": st}}))
    tb = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(sp)], capture_output=True, text=True, check=True).stdout
    check("WARNING" not in tb and "snapshot+speed-ups" in tb, "a SAME one: no warning, labelled snapshot+speed-ups")
    # a named exception (rules.IDENTITY_EXCEPTIONS) covers its state of its run only; the general rule still warns
    import contextlib
    import io

    import table as tbl

    ex = (SPD, "c140")
    check(rules.IDENTITY_EXCEPTIONS == {}, "no named exception: c140's gave way to its alternate reference")
    saved, tbl.SHA = dict(rules.IDENTITY_EXCEPTIONS), None

    def shown(state, exc):
        rules.IDENTITY_EXCEPTIONS.clear()
        rules.IDENTITY_EXCEPTIONS.update(exc)
        (sp / "retime_cmp_spd1.json").write_text(json.dumps({"sha": SPD, "points": {"c128": state}, "step_tables": {"c128": st}}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tbl.table([str(sp)])
        return buf.getvalue()

    tb = shown("VOID", {(SPD, "c128"): ("VOID", st, "a test reason")})
    check("WARNING" not in tb and "NOTE: published by named exception (rules.IDENTITY_EXCEPTIONS): c128 VOID" in tb
          and "by named exception: a test reason" in next(ln for ln in tb.splitlines() if ln.startswith("| c128 ")),
          "its named state of its named run: flagged with the reason, noted, no warning")
    tb = shown("UNSETTLED", {(SPD, "c128"): ("VOID", st, "a test reason")})
    check("WARNING" in tb and "c128 UNSETTLED" in tb and "NOTE" not in tb, "another state of that run: warned as any other")
    tb = shown("VOID", {(SPD, "c128"): ("VOID", "another run's table", "a test reason")})
    check("WARNING" in tb and "c128 VOID" in tb and "NOTE" not in tb, "the named state of another run of the point: warned")
    tb = shown("VOID", {})
    check("WARNING" in tb and "c128 VOID" in tb, "no exception: a VOID one warned")
    # a named alternate reference (rules.ALT_REFERENCES): the old tree's rerun the speed-up run matches stands as SAME
    check(list(rules.ALT_REFERENCES) == [ex] and rules.ALT_REFERENCES[ex][:3] == ("HP_c140_id0a", SNAP, "543fddeace2dae87541508456c55f25c24b7f12484ba39f61fac5ec3bf9352cc")
          and "#5375" in rules.ALT_REFERENCES[ex][4],
          "the one alternate reference: the speed-up head's c140 against the old tree's HP_c140_id0a")
    saved_alt = dict(rules.ALT_REFERENCES)
    sp_post = json.loads((sp / "HP_c128_spd1" / "post.json").read_text())
    sp_post["hashes"] = {"step_table": ["newtree", 4321], "steps": "st1", "summary": "su1", "records": {"n": 4000, "sha256": "re1"}}
    (sp / "HP_c128_spd1" / "post.json").write_text(json.dumps(sp_post))
    st = "newtree"

    def rerun(tag, **kw):
        d = sp / "ident" / tag
        d.mkdir(parents=True, exist_ok=True)
        p = {**sp_post, "tag": tag, "sha": SNAP, "hashes": {**sp_post["hashes"], "step_table": ["oldtree", sp_post["hashes"]["step_table"][1]]}}
        for k, v in kw.items():
            p["hashes"][k] = v
        (d / "post.json").write_text(json.dumps(p))

    def alt(tag, exc=None, ref_st="oldtree"):
        rules.ALT_REFERENCES.clear()
        rules.ALT_REFERENCES.update({(SPD, "c128"): (tag, SNAP, ref_st, st, "two outcomes here; matches the named rerun")})
        rules.IDENTITY_EXCEPTIONS.clear()
        rules.IDENTITY_EXCEPTIONS.update(exc or {})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tbl.table([str(sp), str(sp / "ident")])
        return buf.getvalue()

    (sp / "retime_cmp_spd1.json").write_text(json.dumps({"sha": SPD, "points": {"c128": "VOID"}, "step_tables": {"c128": st}}))
    rerun("HP_c128_id0a")
    tb = alt("HP_c128_id0a")
    row = next(ln for ln in tb.splitlines() if ln.startswith("| c128 "))
    check("WARNING" not in tb and "byte-identical to HP_c128_id0a: two outcomes here" in row and "NOTE: identical to a named alternate reference (rules.ALT_REFERENCES): c128 against HP_c128_id0a" in tb
          and "| 20.0 |" in row, "the named rerun matching: SAME against it, noted, figures still the timed run's")
    rerun("HP_c128_id0b", summary="another")
    tb = alt("HP_c128_id0b")
    check("WARNING" in tb and "c128 VOID" in tb and "HP_c128_id0b does not match" in tb, "a rerun with another client summary: warned")
    tb = alt("HP_c128_id0a", ref_st="another table")
    check("WARNING" in tb and "does not match" in tb, "the named rerun's step table not the one named: warned")
    tb = alt("HP_c128_id9z")
    check("WARNING" in tb and "HP_c128_id9z not found" in tb, "the named rerun not in the results read: warned")
    rules.ALT_REFERENCES.clear()
    rules.ALT_REFERENCES.update(saved_alt)
    rules.IDENTITY_EXCEPTIONS.clear()
    rules.IDENTITY_EXCEPTIONS.update(saved)
    # a traced run that is not causal supplies no shares
    bad = Path(t) / "bad"
    run(bad, "HP_c160_time", "c160", 1800.0, 1500.0)
    run(bad, "HP_c160_trac", "c160", 2400.0, 2000.0, kind="trace", causal=False)
    (bad / "HP_c160_trac" / "crit.json").write_text(json.dumps(crit))
    sh2 = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), "--shares", str(bad)], capture_output=True, text=True, check=True).stdout
    check("c160: below 1, no valid traced run" in sh2 and "| 25.0% " not in sh2, "a non-causal traced run supplies no shares")
    # the speed-up head's traced run (the snapshot's layout: the trace does not time WrappedSocket.settle) carries the
    # msg_wait caveat too
    sut = Path(t) / "sut"
    run(sut, "HP_c160_spd1", "c160", 1800.0, 1500.0, sha="7ac2c640b236bd03a0ce310c59c61f51f4c5c674")
    run(sut, "HP_c160_trc1", "c160", 2400.0, 2000.0, kind="trace", sha="7ac2c640b236bd03a0ce310c59c61f51f4c5c674")
    (sut / "HP_c160_trc1" / "crit.json").write_text(json.dumps(crit))
    sh3 = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), "--sha", "7ac2c640b236bd03a0ce310c59c61f51f4c5c674", "--shares", str(sut)],
                         capture_output=True, text=True, check=True).stdout
    check("traced run HP_c160_trc1" in sh3 and "(snapshot+speed-ups: its trace has no settle timing, so msg_wait stays inside lp_work" in sh3,
          "the speed-up head's traced run: its shares, with the snapshot layout's msg_wait caveat")
    # the c160 segment's own-set outside load is read over its own window (03:01 to 03:21), not c120's
    series, busy, own = [], 0.0, 0.0
    for k in range(31):
        tt = 1798513200.0 + 60 * k  # 03:00 + k min
        if k > 1:
            busy += 60 * (1.0 + (3.0 if 1 <= k - 1 < 21 else 0.0))
            own += 60 * 1.0
        series.append([tt, own, 0.0, busy, own, 0.0])
    (Path(t) / "r2" / "HP_c120_time" / "sample.json").write_text(json.dumps({"n_cpus": 16, "n_siblings": 16, "series": series}))
    out2 = Path(t) / "r2" / "HP_c120_time" / "post_c160b.json"
    subprocess.run(
        [sys.executable, "-B", "-I", str(HERE / "post6597.py"), str(Path(t) / "r2" / "HP_c120_time"),
         str(Path(t) / "r2" / "HP_c120_time.contend.jsonl"), "kind=timed", "sha=" + SNAP, "store_before=0",
         "has_tokstore=0", "other_same_socket=1", f"segment={seg}", "point=c160", f"out={out2}", f"tree_dir={tree}",
         "tag=HP_c160_time", "image_id=bc18206e899c"],
        capture_output=True, text=True, check=True)
    p2 = json.loads(out2.read_text())
    check(p2["set_outside_cores"] == 3.0 and p2["verdict"]["void"], "the c160 segment's own set, 3 busy cores outside over its window: void")
    r9, _ = run(Path(t) / "x9", "q", "c128", 1200.0, 1100.0)
    r9["image_id"] = "a7e30cd6b000"
    import rules

    check(not rules.verdict(r9)["counted"], "a run in another image is not counted")
    # a re-judged post (node/rejudge.sh: post.v8.json) is read in place of the run's post.json
    rj = Path(t) / "rj"
    run(rj, "HP_c128_time", "c128", 1200.0, 1100.0, causal=False)
    pj = json.loads((rj / "HP_c128_time" / "post.json").read_text())
    pj["causality_ok"], pj["verdict"] = True, rules.verdict({**pj, "causality_ok": True})
    (rj / "HP_c128_time" / "post.v8.json").write_text(json.dumps(pj))
    tb = subprocess.run([sys.executable, "-B", "-I", str(HERE / "table.py"), str(rj)], capture_output=True, text=True, check=True).stdout
    row = next(ln for ln in tb.splitlines() if ln.startswith("| c128 "))
    check("| 1.22 |" in row, "the table reads the re-judged post.v8.json in place of post.json")
    # node/retime_cmp.py on gpu-44: --rows refuses beside #6596's round driver (its gap between runs too), --own reads
    # beside it, only the new step table, and settles a table that differs in line 1's law-store tree name alone
    import hashlib

    fb, rr, ru = Path(t) / "fakebin", Path(t) / "rc_res", Path(t) / "rc_runs"
    fb.mkdir()
    (fb / "podman").write_text('#!/bin/sh\n[ -n "$FAKE_PODMAN" ] && printf "%s\\n" "$FAKE_PODMAN"\nexit 0\n')
    (fb / "pgrep").write_text('#!/bin/sh\nfor a; do p=$a; done\nprintf "%s\\n" "$FAKE_PS" | grep -E -- "$p"\n')  # the real pattern, ERE
    for f in fb.iterdir():
        f.chmod(0o755)
    ls = "/tmp/xingjche_spk/4921/in_{}/hppkg/law_store"
    tables = {"HP_c001_time": "hpsnp0", "HP_c001_spd1": "hpsnp1", "HP_c016_time": "hpsnp0", "HP_c016_spd1": "hpsnp1"}
    for tag, tree in tables.items():
        body = b'configuration {"store": "' + ls.format(tree).encode() + b'"}\n' + b"row 1\nrow 2\n"
        if tag == "HP_c016_spd1":
            body = body.replace(b"row 2", b"row 3")
        (ru / tag / "sim").mkdir(parents=True)
        (ru / tag / "sim" / "step_table.txt").write_bytes(body)
    for tag in ("HP_c001_time", "HP_c001_spd1", "HP_c016_time", "HP_c016_spd1", "HP_c064_time", "HP_c064_spd1"):
        f = ru / tag / "sim" / "step_table.txt"
        st = [hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "e" * 64, 3]
        (rr / tag).mkdir(parents=True)
        (rr / tag / "post.json").write_text(json.dumps({
            "tag": tag, "sha": SNAP if tag.endswith("_time") else SPD, "rc": [0, 0], "hp_manifest_sha256": "m",
            "verdict": {"counted": True, "void": False},
            "hashes": {"step_table": st, "steps": "s", "summary": "u", "records": "r"}}))
    (ru / "HP_c001_time" / "sim" / "step_table.txt").unlink()  # lane.sh removes a run's directory before its rerun
    n6596 = "111 bash /media/NVME/var/tmp/xingjche_qle/spk/4922/x6596/bin/9077c3f2ca/node.sh round /x/plan_r1.txt 64-79"
    d6597 = "222 bash /shared/amdgpu/home/xingjche_qle/agent_team/s6597/v9t/node/drive.sh timed v9t 1 2"

    def rcmp(mode, ps, ctrs=""):
        env = {**os.environ, "PATH": f"{fb}:{os.environ['PATH']}", "FAKE_PS": ps, "FAKE_PODMAN": ctrs}
        return subprocess.run([sys.executable, "-B", "-I", str(HERE / "node" / "retime_cmp.py"), str(rr), "spd1", mode, str(ru)],
                              capture_output=True, text=True, check=False, env=env)

    x = rcmp("--rows", n6596)
    check(x.returncode != 0 and "REFUSED" in x.stderr and "node.sh" in x.stderr and not (rr / "retime_cmp_spd1.json").exists(),
          "--rows: #6596's node.sh alive with no container up (between its runs): refused, nothing written")
    x = rcmp("--own", d6597)
    check(x.returncode != 0 and "drive.sh" in x.stderr, "--own: a #6597 driver still up: refused")
    x = rcmp("--own", n6596, "xingjche_6596_run")
    js = json.loads((rr / "retime_cmp_spd1.json").read_text()) if (rr / "retime_cmp_spd1.json").exists() else {}
    check(x.returncode == 0 and js.get("points", {}).get("c1") == "SAME" and js["points"].get("c16") == "VOID"
          and js["points"].get("c64") == "SAME" and js["points"].get("c120") == "PENDING" and "SETTLED 2/8" in x.stdout
          and "VOID (own: no row read; settle with rows mode after #6596" in x.stdout,
          "--own beside #6596: c1 SAME (law-store name alone; the old run's file gone), c16 VOID, c64 SAME unread (no table there), the rest PENDING")
    (ru / "HP_c001_spd1" / "sim" / "step_table.txt").unlink()  # a later turn: c1's table, settled SAME before, is not read
    x = rcmp("--own", "")
    js = json.loads((rr / "retime_cmp_spd1.json").read_text())
    check(x.returncode == 0 and js["points"]["c1"] == "SAME" and "not read again" in x.stdout and js["points"]["c16"] == "VOID",
          "--own again: c1's step table, SAME before for the same raw sha256, not read again; c16 read again (VOID)")
print(f"{ok}/{n} pass")
sys.exit(0 if ok == n else 1)
