# SPDX-License-Identifier: MIT
"""`scripts/compass/fit/dsv41_irsw4/`: the fit tools behind DeepSeek-V4.1 Cell B / Cell C's IRSW4 calibration (wuhuikx/LLM-Booster#752),
each run on a tiny synthetic fixture. The expected numbers were computed by the tools' original versions (the ones
the shipped params record by sha256, README.md) on these same fixtures, so a reformat or a path change that moved any
fitted value fails here. CPU only, stdlib fixtures, a few seconds."""

import ast
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "scripts" / "compass" / "fit" / "dsv41_irsw4"
REL = 1e-9  # Python's float sum differs in the last bits across versions (3.12's compensated sum)


def run(*args, env=None, cwd=None, check=True):
    p = subprocess.run(
        [str(a) for a in args],
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
        cwd=cwd,
        timeout=300,
        check=False,
    )
    if check and p.returncode:
        raise AssertionError(f"{args} rc={p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def py(tool, *args, **kw):
    return run(sys.executable, TOOLS / tool, *args, **kw)


def write_gz(path: Path, obj) -> Path:
    with gzip.open(path, "wt") as fh:
        json.dump(obj, fh)
    return path


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=REL, abs_tol=1e-300)
    return a == b


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- fit_admit.py / fit_loop.py / mk_admit_params.py (COMPASS_HTTP_ADMIT dsv41_cal2) ---------------------------------


def burst(seed, n=8, alpha=6.0):
    """A CAL burst's requests: client send cs (ns), body bytes, P app stamp = cs + alpha x bytes + jitter."""
    rnd = random.Random(seed)
    rows = []
    for k in range(n):
        cs, size = k * 20_000 + rnd.randrange(5_000), rnd.randrange(1_000, 40_000)
        rows.append(
            {"cs": cs, "bytes": size, "app": cs + alpha * size + rnd.randrange(30_000)}
        )
    rows.append({"cs": None, "bytes": 1, "app": 5})  # no client send: left out
    return {"rows": rows}


def test_fit_admit_head_lag(tmp_path):
    a = write_gz(tmp_path / "a.json.gz", burst(1))
    b = write_gz(tmp_path / "b.json.gz", burst(2, alpha=9.0))
    out = tmp_path / "head.json"
    py("fit_admit.py", out, f"a={a}", f"b={b}")
    got = json.loads(out.read_text())
    fit = got["fit"]
    assert close(got["head_s_per_byte"], 7.25e-09)
    assert fit["per_burst_ns_per_byte"] == {"a": 5.5, "b": 7.25}
    assert fit["loso_ns_per_byte"] == {"a": 7.25, "b": 5.5}
    assert fit["mean_rho"] == 1.0 and fit["rho_at_0"] == 0.619
    assert fit["ci90_ns_per_byte"] == [4.5, 7.25]
    assert fit["n"] == {"a": 8, "b": 8}
    assert fit["inputs"]["a"] == {"path": str(a), "sha256": sha(a)}


def loop_record(tmp_path: Path, name: str, seed: int):
    """A P loop's intake.stamps (t, loop, kind, t2, size, cpu, cpu2) and its cohort: requests every 0.25 s for 12 s,
    the loop's CPU charged for each intake (F10's idle price) and each response (0.5 ms + 70 ns a prompt token).
    """
    rnd = random.Random(seed)
    steps = tmp_path / name / "steps"
    steps.mkdir(parents=True)
    lines, cohort, cpu, t = [], [], 0, 0
    for k in range(48):
        t = k * 250_000_000 + rnd.randrange(1_000_000)
        size = rnd.randrange(10_000, 400_000)
        tokens = rnd.randrange(200, 8_000)
        lines.append(f"{t} 7 app {t} 0 {cpu} {cpu}")
        start, cpu0 = t + 100_000, cpu
        cpu += int(1_763_226 + 6.24 * size) + rnd.randrange(
            20_000
        )  # F10 idle_s + per byte
        end = start + 2_000_000
        lines.append(f"{end} 7 body {start} {size} {cpu} {cpu0}")
        done = end + rnd.randrange(50_000_000, 150_000_000)
        cpu += int(500_000 + 70 * tokens) + rnd.randrange(50_000)
        lines.append(f"{done} 7 send {done - 1_000} 0 {cpu} {cpu}")
        lines.append(f"{done} 9 app {done} 0 0 0")  # another thread: ignored
        cohort.append({"P": 0, "done": done, "prompt": tokens})
    cohort.append({"P": 1, "done": t, "prompt": 5})  # another instance: ignored
    (steps / "intake.stamps").write_text("\n".join(lines) + "\n")
    return steps, write_gz(tmp_path / f"coh_{name}.json.gz", {"rows": cohort})


def test_fit_loop_response_terms(tmp_path):
    s1, c1 = loop_record(tmp_path, "cal", 3)
    s2, c2 = loop_record(tmp_path, "hi", 4)
    out = tmp_path / "loop.json"
    py("fit_loop.py", out, "2", f"cal={s1},{c1}", f"hi={s2},{c2}")
    got = json.loads(out.read_text())
    assert close(got["response_s"], 0.0005316048780768617)
    assert close(got["response_token_s"], 7.104279772231906e-08)
    assert got["baseline_s_per_s"] == 0.0 and got["fit"]["baseline_kept"] is False
    assert close(
        got["fit"]["ci90"],
        {
            "response_s": [0.0005144422368505842, 0.0005485189437599539],
            "response_token_s": [6.708344543305388e-08, 7.461054719830687e-08],
        },
    )
    assert got["fit"]["records"]["cal"]["windows"] == 5
    assert got["fit"]["records"]["cal"]["responses"] == 40
    assert got["fit"]["inputs"]["cal"] == {
        str(s1): sha(s1 / "intake.stamps"),
        str(c1): sha(c1),
    }


def test_mk_admit_params_provenance(tmp_path):
    head = {"head_s_per_byte": 6e-9, "fit": {"x": 1}}
    loop = {"response_s": 5e-4, "response_token_s": 6e-8, "fit": {"y": 2}}
    (tmp_path / "h.json").write_text(json.dumps(head))
    (tmp_path / "l.json").write_text(json.dumps(loop))
    out = tmp_path / "p.json"
    py("mk_admit_params.py", tmp_path / "h.json", tmp_path / "l.json", out)
    got = json.loads(out.read_text())
    assert got["name"] == "dsv41_cal2" and got["head_s_per_byte"] == 6e-9
    assert got["loop"] == {"response_s": 5e-4, "response_token_s": 6e-8}
    assert got["fit"] == {"x": 1} and got["loop_fit"] == {"y": 2}
    assert got["fit_tool_sha256"] == {
        "fit_admit.py": sha(TOOLS / "fit_admit.py"),
        "fit_loop.py": sha(TOOLS / "fit_loop.py"),
    }
    shipped = json.loads(
        (ROOT / "atom/compass/admit_params/dsv41_cal2.json").read_text()
    )
    assert list(got) == list(shipped)  # the shipped file's layout, key for key


# --- aps_fit.py / mk_aps_params.py (COMPASS_HARNESS_AIPERF_START dsv41_cal2) -----------------------------------------


def aiperf_export(tmp_path: Path):
    """aiperf per-request rows (credit c, start s in ns, KB, conversation, turn, correlation, worker, depth, phase) of
    4 workers serving credits FIFO, and the conversations' meta (turns, serialized bytes).
    """
    rnd = random.Random(5)
    convs = [f"t{i}" for i in range(6)] + [f"t{i}::fa:00{i}" for i in range(3)]
    convs += [f"t{i}::side" for i in range(3)]
    meta = {c: [rnd.randrange(2, 30), rnd.randrange(50_000, 900_000)] for c in convs}
    credits = [
        (k * 200_000, "warmup") for k in range(30)
    ]  # an instant cluster (gaps < 0.5 ms)
    credits += [(1_000_000_000, "profiling")]
    for t0 in (2_000_000_000, 3_000_000_000):  # two idle-cap release bursts
        credits += [
            (t0 + k * 150_000 + rnd.randrange(30_000), "profiling") for k in range(55)
        ]
    free, seen, rows = [0] * 4, set(), []
    for k, (c, ph) in enumerate(credits):
        w, conv = k % 4, convs[rnd.randrange(len(convs))]
        depth = 0 if "::" not in conv else 1
        kb = rnd.randrange(20, 900)
        miss = (conv, w) not in seen
        seen.add((conv, w))
        mb = kb * 1024 / 1e6
        cost = 0.0003 + 0.0004 * mb + (0.0018 * meta[conv][1] / 1e6 if miss else 0.0)
        s = max(c, free[w]) + int(cost * 1e9) + rnd.randrange(40_000)
        free[w] = s + int(0.0025 * mb * 1e9)
        rows.append(
            {
                "c": c,
                "s": s,
                "kb": kb,
                "conv": conv,
                "turn": rnd.randrange(0, 5),
                "corr": conv,
                "w": w,
                "depth": depth,
                "ph": ph,
            }
        )
    rows.append(
        {
            "c": None,
            "s": 1,
            "kb": 1,
            "conv": "x",
            "turn": 0,
            "corr": "x",
            "w": 0,
            "depth": 0,
            "ph": "warmup",
        }
    )
    rec = write_gz(tmp_path / "rec.json.gz", {"rows": rows})
    conv = write_gz(tmp_path / "conv.json.gz", {"conv": meta})
    return rec, conv


def test_aps_fit_and_params(tmp_path):
    rec, conv = aiperf_export(tmp_path)
    shutil.copy(rec, tmp_path / "r.json.gz")
    shutil.copy(conv, tmp_path / "c.json.gz")
    out = tmp_path / "fit.json"
    flags = [
        "--miss-feats",
        "mb,convmb",
        "--miss-yield",
        "--boot",
        "2",
        "--seed",
        "752",
    ]
    py(
        "aps_fit.py",
        out,
        "r.json.gz:c.json.gz",
        *flags,
        "--jobs",
        "1",
        "--boot-sweeps",
        "1",
        cwd=tmp_path,
    )
    got = json.loads(out.read_text())
    assert got["n"] == 141 and got["miss_yield"] is True
    assert got["n_by_class"] == {
        "root/hit": 59,
        "root/miss": 24,
        "fa/hit": 25,
        "fa/miss": 10,
        "other/hit": 11,
        "other/miss": 12,
    }
    assert close(got["gap_s"], 0.00016072151094890513)
    assert close(got["release_gap_s"], 0.00015017450925925926)
    assert close(got["post_s_per_mb"], 0.0024160329576404745)
    assert close(got["rmse_s"], 0.0035500650498744997)
    assert close(
        got["cost"]["root/miss"],
        {
            "a_s": 8.277601813973817e-05,
            "b_s_per_mb": 0.0002093367146579574,
            "convmb_s": 0.0008138767354125784,
        },
    )
    assert close(
        got["ci90"]["post_s_per_mb"], [0.0024180585599024177, 0.0024745937743733057]
    )
    assert got["boot"] == {
        "n": 2,
        "blocks": "(record, worker)",
        "seed": 752,
        "sweeps": 1,
    }

    params = tmp_path / "p.json"
    py("mk_aps_params.py", out, "dsv41_test", params, cwd=tmp_path)
    p = json.loads(params.read_text())
    assert (
        p["fitted_by"]
        == "aps_fit.py --miss-feats mb,convmb --miss-yield --boot 2 --seed 752"
    )
    assert p["fit_tool_sha256"] == sha(TOOLS / "aps_fit.py")
    assert p["inputs_sha256"] == {"r.json.gz": sha(rec), "c.json.gz": sha(conv)}
    assert p["gap_s"] == got["gap_s"] and p["cost"] == got["cost"]
    shipped = (
        ROOT / "compass_harness/compass_harness/aiperf_start_params/dsv41_cal2.json"
    )
    assert list(p) == list(json.loads(shipped.read_text()))


def test_aps_fit_boot_sweeps_reach_the_workers(tmp_path):
    """--boot-sweeps is the bootstrap's own (1 reproduces the shipped dsv41_cal2's ci90, README.md): the same seed
    with 1 and 3 sweeps a resample gives other intervals and the same point fit."""
    rec, conv = aiperf_export(tmp_path)
    outs = {}
    for sweeps in ("1", "3"):
        outs[sweeps] = tmp_path / f"f{sweeps}.json"
        py(
            "aps_fit.py",
            outs[sweeps],
            f"{rec}:{conv}",
            "--miss-feats",
            "mb,convmb",
            "--miss-yield",
            "--boot",
            "2",
            "--jobs",
            "2",
            "--boot-sweeps",
            sweeps,
        )
    one, three = (json.loads(outs[s].read_text()) for s in ("1", "3"))
    assert (
        one["cost"] == three["cost"] and one["post_s_per_mb"] == three["post_s_per_mb"]
    )
    assert one["boot"]["sweeps"] == 1 and three["boot"]["sweeps"] == 3
    assert one["ci90"]["root/miss"] != three["ci90"]["root/miss"]


# --- pwfit.py (COMPASS_P_WAKE dsv41_cal1) -----------------------------------------------------------------------------


def wakes(tmp_path: Path):
    rnd = random.Random(6)
    rows = []
    for k in range(40):
        run_, point = ("cal", "c16") if k % 2 else ("addp", "pbadd")
        recv = k * 500_000_000
        slow = k % 5 != 0
        put = recv + rnd.randrange(50_000, 300_000)
        get = put + (
            rnd.randrange(250_000, 900_000) if slow else -rnd.randrange(10_000, 100_000)
        )
        prompt = rnd.randrange(600, 30_000)
        kind = "gdummy" if (not slow and k % 3) else "admit"
        rows.append(
            {
                "run": run_,
                "recv": recv,
                "sleeping": True,
                "prompt": prompt,
                "first_kind": kind,
                "start": 0,
                "in_put": put,
                "in_get": get,
                "pull": recv + rnd.randrange(100_000, 400_000),
                "cls": "trunc" if k % 7 == 0 else "whole",
                "remaining": prompt,
                "point": point,
                "rank": k % 2,
            }
        )
    return write_gz(tmp_path / "wakes.json.gz", rows)


def test_pwfit_params_line(tmp_path):
    out = py("pwfit.py", wakes(tmp_path)).stdout
    line = next(x for x in out.splitlines() if x.strip().startswith("=> probe_s"))
    assert (
        line.strip()
        == "=> probe_s = 0.000000, phase2_s = 0.000629762, phase2_per_token_s = 8.800349e-09"
    )
    assert "LOSO" in out and "hold out c16" in out and "hold out pbadd" in out


def test_pwfit_per_token_term_is_the_shipped_one():
    """phase2_per_token_s is the CAL lookup law's per-key term over 256 tokens: pwfit's constant, printed as the tree's
    P_WAKE_PARAMS['dsv41_cal1'] states it."""
    src = (ROOT / "atom/compass/run/__init__.py").read_text()
    node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") == "P_WAKE_PARAMS"
    )
    shipped = ast.literal_eval(node.value)["dsv41_cal1"]
    tool = ast.parse((TOOLS / "pwfit.py").read_text())
    consts = next(
        n
        for n in tool.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "elts", None)
    )
    l0, lk = ast.literal_eval(consts.value)
    assert f"{lk / 256:.6e}" == f"{shipped['phase2_per_token_s']:.6e}"
    assert shipped["probe_s"] == 0.0 and shipped["phase2_s"] > l0


# --- digest.py / fit_host.sh / fit_steps.sh -----------------------------------------------------------------------------


def test_digest_is_the_trees_atom_digest():
    from atom.compass.run import atom_digest

    got = run(
        sys.executable,
        TOOLS / "digest.py",
        "atom",
        "atom/compass/run/__init__.py",
        cwd=ROOT,
    ).stdout.strip()
    assert got == atom_digest()


def fake_tree(tmp_path: Path) -> Path:
    """A tree whose `compass` CLI (the script and atom.compass.cli) records its argv and publishes token abc123."""
    t = tmp_path / "tree" / "ATOM"
    (t / "atom/compass/run").mkdir(parents=True)
    (t / "scripts/compass").mkdir(parents=True)
    (t / "atom/__init__.py").write_text("")
    (t / "atom/compass/__init__.py").write_text("")
    (t / "atom/compass/run/__init__.py").write_text("COMPASS_ONLY = {}\n")
    cli = (
        "import json, os, sys\n"
        "def main(argv):\n"
        "    out = argv[argv.index('--out') + 1]\n"
        "    os.makedirs(out)\n"
        "    env = {k: v for k, v in os.environ.items() if k.startswith('COMPASS_')}\n"
        "    json.dump({'argv': argv, 'env': env}, open(os.path.join(out, 'argv.json'), 'w'))\n"
        "    print('published', argv[1], 'abc123')\n"
    )
    (t / "atom/compass/cli.py").write_text(cli)
    script = t / "scripts/compass/compass"
    script.write_text(
        f"#!/bin/sh\nexec {sys.executable} -c 'import sys; from atom.compass.cli import main; main(sys.argv[1:])' \"$@\"\n"
    )
    script.chmod(0o755)
    (t / ".compass-commit").write_text("0123456789abcdef\n")
    return t


def fake_runs(tmp_path: Path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    for rec in ("cal", "hi", "caladdps"):
        (runs / rec / "real/prefill").mkdir(parents=True)
    (store / "probe_record").mkdir(parents=True)
    (store / "probe_record/x.json").write_text("{}")
    return runs, store


def test_fit_host_sh_runs_the_r3kps_fit(tmp_path):
    tree = fake_tree(tmp_path)
    runs, store = fake_runs(tmp_path)
    env = {
        "RUNS": str(runs),
        "STORE": str(store),
        "PYTHONPATH": str(tree),
        "EXPECT_ATOM_DIGEST": "",
    }
    out = tmp_path / "fit"
    kv = ["COMPASS_FIT_DUMMY_LOOP=1", "COMPASS_FIT_SAVE_POLL=1"]
    p = run(
        TOOLS / "fit_host.sh",
        out,
        tree,
        "burst",
        *kv,
        env={**env, "COMPASS_FIT_STRAY": "1"},
    )
    assert p.stdout.strip().endswith("token=abc123")
    assert (out / "DONE").read_text().startswith("rc=0 ")
    assert (
        out / "env.txt"
    ).read_text() == f"T={tree} (0123456789abcdef) MODE=burst ENV: {' '.join(kv)}\n"
    assert (out / "store/probe_record/x.json").is_file() and (
        store / "probe_record"
    ).is_dir()
    got = json.loads((out / "host/argv.json").read_text())
    argv = got["argv"]
    assert argv[:4] == [
        "fit",
        "host",
        f"{runs}/cal/real/prefill",
        f"{runs}/hi/real/prefill",
    ]
    assert argv.count("--client-run") == 11 and argv.count("--intake-burst-run") == 4
    assert argv[argv.index("--store") + 1] == f"{out}/store"
    assert (
        got["env"]["COMPASS_FIT_GRADED_ONLY"] == "1"
        and "COMPASS_FIT_STRAY" not in got["env"]
    )
    assert got["env"]["COMPASS_FIT_SAVE_POLL"] == "1"
    again = run(TOOLS / "fit_host.sh", out, tree, "burst", env=env, check=False)
    assert again.returncode == 1 and "exists" in again.stdout
    plain = run(TOOLS / "fit_host.sh", tmp_path / "plain", tree, "plain", env=env)
    assert (
        "--intake-burst-run"
        not in json.loads((tmp_path / "plain/host/argv.json").read_text())["argv"]
    )
    assert plain.returncode == 0
    wrong = run(
        TOOLS / "fit_host.sh",
        tmp_path / "w",
        tree,
        "burst",
        env={**env, "EXPECT_ATOM_DIGEST": "0" * 64},
        check=False,
    )
    assert (
        wrong.returncode == 1
        and "digest" in wrong.stdout
        and not (tmp_path / "w").exists()
    )


def test_fit_steps_sh_runs_the_r3kpsC_fit(tmp_path):
    tree = fake_tree(tmp_path)
    runs, store = fake_runs(tmp_path)
    env = {"RUNS": str(runs), "STORE": str(store), "MODEL": "/m/dsv41"}
    out = tmp_path / "fit"
    p = run(
        TOOLS / "fit_steps.sh", out, tree, "COMPASS_FIT_COPY_CONTENTION=load", env=env
    )
    assert p.stdout.strip() == "rc=0 token=abc123" == (out / "DONE").read_text().strip()
    got = json.loads((out / "steps/argv.json").read_text())
    argv = got["argv"]
    assert argv[:6] == ["fit", "steps", "--backend", "step-linear", "--form", "history"]
    assert argv[argv.index("--model") + 1] == "/m/dsv41"
    assert argv.count("--client-run") == 11 and argv.count("--ladder-run") == 2
    i = argv.index("--contention-run")
    assert argv[i + 1 : i + 3] == [
        f"{runs}/caladdps/real/prefill",
        f"{runs}/caladdps/c307:900/artifacts/client_run.json",
    ]
    assert got["env"]["COMPASS_FIT_COPY_CONTENTION"] == "load"
    assert got["env"]["COMPASS_FIT_PREFILL_SEQS_HINGE"] == "12"
    env_txt = (out / "env.txt").read_text()
    assert env_txt.startswith(
        f"FT={tree} (0123456789abcdef) env: COMPASS_ACCEPT_JIT_BUILDS=1 "
    )
    assert "COMPASS_FIT_COPY_CONTENTION=load" in env_txt
    plain = run(TOOLS / "fit_steps.sh", tmp_path / "off", tree, env=env)
    assert plain.returncode == 0
    assert (
        "--contention-run"
        not in json.loads((tmp_path / "off/steps/argv.json").read_text())["argv"]
    )


# --- graft_law.py / repro_compare.py ------------------------------------------------------------------------------------


def entry(d: Path, params: dict, path_in_report: str):
    d.mkdir(parents=True)
    member = "params.dp0of1.pp0of1.pcp0of1.tp0of1.json"
    (d / member).write_text(json.dumps(params))
    (d / "report.dp0of1.pp0of1.pcp0of1.tp0of1.json").write_text(
        json.dumps({"record": path_in_report})
    )
    (d / "entry.json").write_text(
        json.dumps(
            {
                "members": {member: "sha256:" + sha(d / member)},
                "provenance": {
                    "produced_at": path_in_report[-4:],
                    "produced_by": f"fit {path_in_report}",
                },
            }
        )
    )


def law_set(root: Path, name: str, host_fixed: float, step_load: float) -> Path:
    law = root / name
    entry(
        law / "host_laws/CPU-aaa-tokH",
        {"http_intake": {"fixed_s": 7e-4}, "fixed": host_fixed},
        "/rec/cal",
    )
    entry(
        law / "host_laws/CPU-aaa-tokD", {"http_intake": {"fixed_s": 1e-3}}, "/rec/cal"
    )
    entry(law / "step_linear_law/sha-bbb-tokS", {"load": step_load}, "/rec/cal")
    (law / "platform_readings/x").mkdir(parents=True)
    (law / "platform_readings/x/r.json").write_text("{}")
    (law / "FIT_ENV.txt").write_text("T=parent fit\n")
    (root / f"{name}.laws").write_text("tokS tokD tokH\n")
    return law


def fit_dir(root: Path, kind: str, name: str, token: str, params: dict, rc=0) -> Path:
    f = root / name
    entry(
        f / f"store/{kind}/{'CPU-aaa' if kind == 'host_laws' else 'sha-bbb'}-{token}",
        params,
        "/rec/cal",
    )
    (f / "DONE").write_text(f"rc={rc} 12 s token={token}\n")
    (f / "env.txt").write_text(f"T=/tree ({name}) MODE=burst ENV: X=1 \n")
    return f


def test_graft_law_host_then_step(tmp_path):
    laws = tmp_path / "laws"
    parent = law_set(laws, "base", 1.0, 0.0)
    host = fit_dir(
        tmp_path,
        "host_laws",
        "hostfit",
        "tokH",
        {"http_intake": {"fixed_s": 7e-4}, "fixed": 2.0},
    )
    py(
        "graft_law.py",
        parent,
        laws / "mid",
        host,
        "--kind",
        "host_laws",
        "--token",
        "tokH",
        "--same",
        "http_intake",
    )
    mid = laws / "mid"
    assert (laws / "mid.laws").read_bytes() == (laws / "base.laws").read_bytes()
    assert (mid / "FIT_ENV.txt").read_bytes() == (host / "env.txt").read_bytes()
    new = mid / "host_laws/CPU-aaa-tokH"
    for f in new.iterdir():
        assert (
            f.read_bytes()
            == (host / "store/host_laws/CPU-aaa-tokH" / f.name).read_bytes()
        )
    assert (mid / "host_laws/CPU-aaa-tokD/entry.json").read_bytes() == (
        parent / "host_laws/CPU-aaa-tokD/entry.json"
    ).read_bytes()
    manifest = json.loads((laws / "mid.graft.json").read_text())
    assert (
        manifest["token"] == "tokH" and manifest["fit_done"] == "rc=0 12 s token=tokH"
    )
    assert manifest["differs_from_parent"] == [
        "FIT_ENV.txt",
        "host_laws/CPU-aaa-tokH/entry.json",
        "host_laws/CPU-aaa-tokH/params.dp0of1.pp0of1.pcp0of1.tp0of1.json",
    ]
    assert manifest["tool_sha256"] == sha(TOOLS / "graft_law.py")

    step = fit_dir(tmp_path, "step_linear_law", "c07", "tokS", {"load": 8.127e-12})
    label = "P step law tokS refit by c2fix_f2p fit_f2p.sh c07"
    py(
        "graft_law.py",
        mid,
        laws / "child",
        step,
        "--kind",
        "step_linear_law",
        "--token",
        "tokS",
        "--fit-env",
        "append",
        "--label",
        label,
    )
    want = (
        (mid / "FIT_ENV.txt").read_text()
        + "\n"
        + label
        + ": T=/tree (c07) MODE=burst ENV: X=1 \n"
    )
    assert (laws / "child/FIT_ENV.txt").read_text() == want
    assert json.loads(
        (
            laws
            / "child/step_linear_law/sha-bbb-tokS/params.dp0of1.pp0of1.pcp0of1.tp0of1.json"
        ).read_text()
    ) == {"load": 8.127e-12}


def test_graft_law_refusals(tmp_path):
    laws = tmp_path / "laws"
    parent = law_set(laws, "base", 1.0, 0.0)
    moved = fit_dir(
        tmp_path, "host_laws", "moved", "tokH", {"http_intake": {"fixed_s": 9e-4}}
    )
    failed = fit_dir(
        tmp_path,
        "host_laws",
        "failed",
        "tokH",
        {"http_intake": {"fixed_s": 7e-4}},
        rc=1,
    )
    other = fit_dir(tmp_path, "host_laws", "other", "tokX", {})
    cases = [
        (moved, ["--token", "tokH", "--same", "http_intake"], "differs"),
        (failed, ["--token", "tokH"], "rc=1"),
        (other, ["--token", "tokX"], "0 entries"),
    ]
    for fit, extra, why in cases:
        p = py(
            "graft_law.py",
            parent,
            laws / "out",
            fit,
            "--kind",
            "host_laws",
            *extra,
            check=False,
        )
        assert p.returncode and why in p.stderr, p.stderr
        assert not (laws / "out").exists()
    ok = fit_dir(
        tmp_path, "host_laws", "ok", "tokH", {"http_intake": {"fixed_s": 7e-4}}
    )
    py(
        "graft_law.py",
        parent,
        laws / "out",
        ok,
        "--kind",
        "host_laws",
        "--token",
        "tokH",
    )
    p = py(
        "graft_law.py",
        parent,
        laws / "out",
        ok,
        "--kind",
        "host_laws",
        "--token",
        "tokH",
        check=False,
    )
    assert p.returncode and "exists" in p.stderr


def test_repro_compare_law_and_json(tmp_path):
    a = law_set(tmp_path / "a", "L", 1.0, 8.127e-12)
    b = law_set(tmp_path / "b", "L", 1.0, 8.127e-12)
    shutil.rmtree(b / "host_laws/CPU-aaa-tokH")
    entry(
        b / "host_laws/CPU-aaa-tokH",
        {"http_intake": {"fixed_s": 7e-4}, "fixed": 1.0},
        "/copy/rec/cal",
    )
    (b / "FIT_ENV.txt").write_text("T=parent fit\n")
    p = py("repro_compare.py", "law", a, b, "--map", "/rec=/copy/rec", check=False)
    assert p.returncode == 0, p.stdout
    assert "NORMALIZED host_laws/CPU-aaa-tokH/entry.json" in p.stdout
    assert "IDENTICAL  host_laws/CPU-aaa-tokD/entry.json" in p.stdout
    assert p.stdout.strip().endswith(
        "VERDICT SAME {'IDENTICAL': 9, 'NORMALIZED': 2, 'DIFFERENT': 0}"
    )
    shutil.rmtree(b / "step_linear_law/sha-bbb-tokS")
    entry(b / "step_linear_law/sha-bbb-tokS", {"load": 8.1270001e-12}, "/rec/cal")
    p = py("repro_compare.py", "law", a, b, "--map", "/rec=/copy/rec", check=False)
    assert (
        p.returncode == 1
        and "DIFFERENT  step_linear_law/sha-bbb-tokS/params" in p.stdout
    )
    assert (
        py(
            "repro_compare.py",
            "law",
            a,
            b,
            "--map",
            "/rec=/copy/rec",
            "--rtol",
            "1e-6",
            check=False,
        ).returncode
        == 0
    )

    ja, jb = tmp_path / "a.json", tmp_path / "b.json"
    ja.write_text(json.dumps({"x": 1.5, "path": "/rec/r.json.gz", "tool": "aaa"}))
    jb.write_text(json.dumps({"x": 1.5, "path": "/copy/rec/r.json.gz", "tool": "bbb"}))
    assert py("repro_compare.py", "json", ja, ja).stdout.startswith("IDENTICAL")
    p = py(
        "repro_compare.py",
        "json",
        ja,
        jb,
        "--map",
        "/rec=/copy/rec",
        "--ignore",
        "tool",
    )
    assert p.stdout.startswith("NORMALIZED")
    p = py("repro_compare.py", "json", ja, jb, "--map", "/rec=/copy/rec", check=False)
    assert p.returncode == 1 and "/tool" in p.stdout


# --- rekey.py ------------------------------------------------------------------------------------------------------------

ATOM_OLD = "7d7bd41e399d309fca9acf621a4947589ca913d3dedde74b5bed2323f2d0f1c3"
STACK_OLD = "rocm 7.2.4 / aiter 95d211284 / rccl 2.27.7"
PARAMS = "params.dp0of1.pp0of1.pcp0of1.tp0of1.json"
HEAD = {"PYTHONPATH": str(ROOT)}  # rekey.py runs on the head it re-keys for: this tree


def old_entry(store: Path, kind: str, name: str, key: dict, params: dict):
    """A 752/dev store entry, as its fits wrote it: a key without fit_src, one fingerprint row."""
    d = store / kind / name
    d.mkdir(parents=True)
    (d / PARAMS).write_text(json.dumps(params))
    cells = {
        f: {"kind": "stated", "value": v}
        for f, v in key.items()
        if f not in ("atom_src", "source_root", "form")
    }
    cells["atom_src"] = {"kind": "atom_py", "value": ATOM_OLD}
    root = {
        "dirty": None,
        "method": ".compass-commit",
        "name": "atom",
        "revision": "f" * 40,
        "revision_kind": "commit",
        "root": "/tree/ATOM/atom",
    }
    entry = {
        "fingerprints": {kind: {"cells": cells, "row": kind}},
        "gates": [],
        "key": key,
        "kind": kind,
        "members": {PARAMS: "sha256:" + sha(d / PARAMS)},
        "notes": "",
        "provenance": {
            "produced_at": "2026-11-25T11:54:07+00:00",
            "produced_by": f"compass fit ({kind}, test)",
            "source_roots": [
                root,
                {
                    "dirty": 0,
                    "method": "git describe --tags --always --dirty",
                    "name": "aiter",
                    "revision": "v0.1.29-159-g95d211284",
                    "revision_kind": "describe",
                    "root": "/app/aiter",
                },
            ],
        },
        "schema_version": 2,
        "topology": {"dp": 1, "pcp": 1, "pp": 1, "tp": 1},
    }
    (d / "entry.json").write_text(json.dumps(entry))


def test_rekey_moves_a_store_to_a_head_digest(tmp_path):
    """rekey.py re-keys a 752/dev law store for a head that keys laws with fit_src (#4291, the integration branch):
    each step and host entry's atom digest and stack move, its key gains fit_src, nothing is refitted. It needs that
    head's atom.compass; on a tree without fit_src (752/dev, this branch's base) it cannot run, and says why.
    """
    try:
        from atom.compass.backends.step_linear_fit import fit_src
    except ImportError:
        p = py(
            "rekey.py",
            tmp_path / "o",
            tmp_path / "n",
            "0" * 64,
            "s",
            "--",
            check=False,
            env=HEAD,
        )
        assert p.returncode and "fit_src" in p.stderr
        pytest.skip(
            "this tree has no step_linear_fit.fit_src: rekey.py targets a head that keys laws with it (#4291)"
        )
    old, new = tmp_path / "old", tmp_path / "new"
    common = {
        "device": "MI355X gfx950",
        "engine_config": json.dumps(
            {"data_parallel_size": 2, "tensor_parallel_size": 1}
        ),
        "model": "sha256:" + "8" * 64,
        "software_stack": STACK_OLD,
        "torch": "2.10.0+rocm7.2.4.git3d3aa833",
    }
    step_key = {
        **common,
        "form": "history",
        "ptl": "disabled",
        "source_root": f"atom_py-{ATOM_OLD}",
    }
    host_key = {
        **common,
        "atom_src": ATOM_OLD,
        "host_cpu": "AMD EPYC 9575F 64-Core Processor",
    }
    step_law = {
        "platform": {"device": "MI355X gfx950", "software_stack": STACK_OLD},
        "form": "history",
        "decode": {"1": [0.01]},
    }
    host_law = {
        "key": {"atom": ATOM_OLD, "software_stack": STACK_OLD},
        "laws": {"prefill": {"E": [0.001, 0.0, 0.0]}},
    }
    old_entry(old, "step_linear_law", "sha256-8888-1ef15307edea", step_key, step_law)
    old_entry(old, "host_laws", "AMD-EPYC-7d7bd41e-78e61d86647c", host_key, host_law)
    (old / "jit/x").mkdir(parents=True)
    (old / "jit/x/k.hsaco").write_bytes(b"\x7fELF")
    atom, stack = "a" * 64, "rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7"
    out = py(
        "rekey.py",
        old,
        new,
        atom,
        stack,
        "1ef15307edea",
        "--",
        "78e61d86647c",
        env=HEAD,
    )
    out = out.stdout.splitlines()
    tokens = out[-1].split()
    assert tokens[0] == "TOKENS" and len(tokens) == 3
    assert out[0] == f"step_linear_law 1ef15307edea -> {tokens[1]}"
    assert out[1] == f"host_laws 78e61d86647c -> {tokens[2]}"
    assert (new / "jit/x/k.hsaco").read_bytes() == b"\x7fELF"
    (step,) = (new / "step_linear_law").glob(f"*-{tokens[1]}")
    (host,) = (new / "host_laws").glob(f"*-{tokens[2]}")
    se, he = (json.loads((d / "entry.json").read_text()) for d in (step, host))
    sp, hp = (json.loads((d / PARAMS).read_text()) for d in (step, host))
    assert (
        se["key"]["source_root"] == f"atom_py-{atom}"
        and se["key"]["software_stack"] == stack
    )
    assert sp == {
        **step_law,
        "platform": {**step_law["platform"], "software_stack": stack},
    }
    assert (
        se["key"]["fit_src"]
        == fit_src(sp)
        == fit_src(step_law | {"platform": sp["platform"]})
    )
    assert (
        he["key"]["atom_src"] == atom
        and hp["key"]["atom"] == atom
        and hp["laws"] == host_law["laws"]
    )
    assert he["key"]["fit_src"] == hp["key"]["fit_src"] == fit_src(host_law)
    assert "re-keyed without a refit by #4291" in he["provenance"]["produced_by"]


def test_rekey_host_terms_give_a_store_dp_member_its_wake(tmp_path):
    """With HOST_TERMS, rekey.py writes host-law terms into each host entry before its fit_src: the head reads the DP
    wake from the host laws (#4437), and a DP member of a Mooncake Store engine refuses laws re-keyed without it, as
    IRSW4's were fitted while runs set it by variable. A host entry that holds a term at another value refuses.
    """
    from types import SimpleNamespace

    from atom.compass.backends.step_linear_fit import fit_src
    from atom.compass.run import dp_wake_s

    host_key = {
        "device": "MI355X gfx950",
        "engine_config": json.dumps(
            {"data_parallel_size": 2, "tensor_parallel_size": 1}
        ),
        "model": "sha256:" + "8" * 64,
        "software_stack": STACK_OLD,
        "torch": "2.10.0+rocm7.2.4.git3d3aa833",
        "atom_src": ATOM_OLD,
        "host_cpu": "AMD EPYC 9575F 64-Core Processor",
    }
    host_law = {
        "key": {"atom": ATOM_OLD, "software_stack": STACK_OLD},
        "laws": {"prefill": {"E": [0.001, 0.0, 0.0]}},
    }
    terms = {"idle_group_period_s": 0.00542, "dp_wake_s": 0.00134}
    member = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=2),
        kv_transfer_config={"kv_connector": "mooncake_store"},
    )
    stack = "rocm 7.2.4 / aiter 82b6b4f19 / rccl 2.27.7"

    def rekeyed(old, name, env, check=True):
        p = py(
            "rekey.py",
            old,
            tmp_path / name,
            "a" * 64,
            stack,
            "--",
            "78e61d86647c",
            env={**HEAD, **env},
            check=check,
        )
        if not check:
            return p
        (d,) = (tmp_path / name / "host_laws").glob(f"*-{p.stdout.split()[-1]}")
        return json.loads((d / "entry.json").read_text()), json.loads(
            (d / PARAMS).read_text()
        )

    old_entry(
        tmp_path / "old",
        "host_laws",
        "AMD-EPYC-7d7bd41e-78e61d86647c",
        host_key,
        host_law,
    )
    bare_entry, bare = rekeyed(tmp_path / "old", "bare", {})
    with pytest.raises(ValueError, match="hold no dp_wake_s"):
        dp_wake_s(bare, member)
    entry, params = rekeyed(
        tmp_path / "old", "terms", {"HOST_TERMS": json.dumps(terms)}
    )
    assert (
        dp_wake_s(params, member) == 0.00134
        and params["idle_group_period_s"] == 0.00542
    )
    assert params["laws"] == host_law["laws"] and params["key"]["atom"] == "a" * 64
    assert (
        entry["key"]["fit_src"] == params["key"]["fit_src"] == fit_src(host_law | terms)
    )
    assert entry["key"]["fit_src"] != bare_entry["key"]["fit_src"]
    assert "host terms" in entry["provenance"]["produced_by"]

    held = {**host_law, "dp_wake_s": 0.002}
    old_entry(
        tmp_path / "held", "host_laws", "AMD-EPYC-7d7bd41e-78e61d86647c", host_key, held
    )
    p = rekeyed(
        tmp_path / "held", "refused", {"HOST_TERMS": json.dumps(terms)}, check=False
    )
    assert p.returncode and "dp_wake_s is 0.002, not 0.00134" in p.stderr
