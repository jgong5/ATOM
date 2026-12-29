# SPDX-License-Identifier: MIT
"""test_rules.py: each pre-registered rule seen to fire, on stub runs (stdlib only; python3 -I test_rules.py).

post6597.py turns stub run directories (result.json, bst.json, causality.json, sched.json, the client's export and
contend rows) into post.json; table.py reads them with reals.tsv and k2.tsv. Prints one line a check and "N/N pass".
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
            json.dumps({"t": t0 + 30 * i, "sock_out": sock, "other": other}) + "\n"
            for i in range(1, 40)
        )
    )
    out = subprocess.run(
        [
            sys.executable,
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
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads((d / "post.json").read_text()), out


with tempfile.TemporaryDirectory() as t:
    res = Path(t) / "res"
    r, _ = run(res, "HP_c128_time", "c128", 1200.0, 1100.0)
    check(
        r["verdict"]["counted"] and not r["verdict"]["provisional"],
        "a quiet, warm, causal 0.12.0 run counts",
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
    # the table: c128 real 24.3 min = 1458 s over 1200 s -> 1.22; c160 1566 s over 1800 s -> 0.87 (window 1417.8/1500)
    run(res, "HP_c160_time", "c160", 1800.0, 1500.0)
    tb = subprocess.run(
        [sys.executable, "-I", str(HERE / "table.py"), str(res)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    row = {
        ln.split("|")[1].strip(): ln for ln in tb.splitlines() if ln.startswith("| c")
    }
    check(
        "| 1.22 |" in row["c128"] and "| 1.2 |" in row["c128"],
        "c128: 1458 s over 1200 s is 1.22, window 1314.9/1100 is 1.2",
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
        [sys.executable, "-I", str(HERE / "table.py"), "--shares", str(res)],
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
print(f"{ok}/{n} pass")
sys.exit(0 if ok == n else 1)
