# SPDX-License-Identifier: MIT
"""`scripts/compass/pair/fit.sh` on a synthetic record set laid out as `dsv41.json`'s records name it, from a tree
whose `compass` writes down the command and the COMPASS_ environment it is given: the four `compass fit` commands
fit.sh builds from `dsv41.json`, each IRSW4's word for word, and what it refuses before any fit runs. CPU only, stdlib
fixtures, a few seconds."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "scripts" / "compass" / "pair"
CONFIG = PAIR / "dsv41.json"
MODEL = "/m/dsv41"
FITS = ("prefill/host", "prefill/steps", "decode/host", "decode/steps")

# The commands IRSW4 ran: the `produced_by` of each entry of its law set v2gA_h0bsq_r3kpsC (wuhuikx/LLM-Booster#799's
# package, laws/), by token; its records were under IRSW4_RUNS and its checkpoint at IRSW4_MODEL.
IRSW4 = {
    "prefill/host": (  # 78e61d86647c
        "compass fit host /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/hi/real/prefill --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/sd/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/sp/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/b40/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/b48/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/pb64/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c64:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c32:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c16:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c8:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/hi/c256:900/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/hi/c307:900/artifacts/client_run.json "
        "--intake-burst-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/sd/artifacts/client_run.json "
        "--intake-burst-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/b40/artifacts/client_run.json "
        "--intake-burst-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/b48/artifacts/client_run.json "
        "--intake-burst-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/pb64/artifacts/client_run.json "
        "--stated-hop router_s=0.0015 --stated-hop kv_write_req_s=0.000106 --store "
        "/var/tmp/perzhang_cellb2/fits/intake/parksave_on_cd5fd/store --out "
        "/var/tmp/perzhang_cellb2/fits/intake/parksave_on_cd5fd/host"
    ),
    "prefill/steps": (  # 1ef15307edea
        "compass fit steps --backend step-linear --form history --model "
        "/models/dsv41 --cold-peer-rows "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/hi/real/prefill --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/sd/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/sp/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/b40/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/b48/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/pb64/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c64:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c32:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c16:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/c8:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/hi/c256:900/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/hi/c307:900/artifacts/client_run.json "
        "--ladder-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/ldl/artifacts/client_run.json 64 "
        "--ladder-run /var/tmp/perzhang_cellb2/runs/cal/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/cal/ldl2/artifacts/client_run.json 64 "
        "--contention-run /var/tmp/perzhang_cellb2/runs/caladdps/real/prefill "
        "/var/tmp/perzhang_cellb2/runs/caladdps/c307:900/artifacts/client_run.json "
        "--peer-share --keep-peer-tail --store "
        "/var/tmp/perzhang_cellb2/c2fix_f2p/fits/c07/store --out "
        "/var/tmp/perzhang_cellb2/c2fix_f2p/fits/c07/steps"
    ),
    "decode/host": (  # 81218f891e9b
        "compass fit host /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/hi/real/decode --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/sd/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/sp/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/b40/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/b48/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/pb64/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c64:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c32:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c16:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c8:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/decode "
        "/var/tmp/perzhang_cellb2/runs/hi/c256:900/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/decode "
        "/var/tmp/perzhang_cellb2/runs/hi/c307:900/artifacts/client_run.json --store "
        "/var/tmp/perzhang_cellb2/fits/v2g/hD_h0/store --out "
        "/var/tmp/perzhang_cellb2/fits/v2g/hD_h0/host"
    ),
    "decode/steps": (  # 9d1144915c99
        "compass fit steps --backend step-linear --form history --model "
        "/models/dsv41 --cold-peer-rows "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/hi/real/decode --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/sd/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/sp/artifacts/client_run.json --client-run "
        "/var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/b40/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/b48/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/pb64/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c64:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c32:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c16:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/c8:600/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/decode "
        "/var/tmp/perzhang_cellb2/runs/hi/c256:900/artifacts/client_run.json "
        "--client-run /var/tmp/perzhang_cellb2/runs/hi/real/decode "
        "/var/tmp/perzhang_cellb2/runs/hi/c307:900/artifacts/client_run.json "
        "--ladder-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/ldl/artifacts/client_run.json 64 "
        "--ladder-run /var/tmp/perzhang_cellb2/runs/cal/real/decode "
        "/var/tmp/perzhang_cellb2/runs/cal/ldl2/artifacts/client_run.json 64 --store "
        "/var/tmp/perzhang_cellb2/fits/v2g/sD_A/store --out "
        "/var/tmp/perzhang_cellb2/fits/v2g/sD_A/steps"
    ),
}
IRSW4_RUNS, IRSW4_MODEL = "/var/tmp/perzhang_cellb2/runs", "/models/dsv41"
# The COMPASS_ environment each ran under: the prefill fits' env.txt in the package's provenance/fits/ (the host
# fit's names its ENV arguments, to which fit_host_q.sh adds COMPASS_FIT_GRADED_ONLY and COMPASS_ACCEPT_JIT_BUILDS),
# and fit_v2g.sh's jobs hD_h0 and sD_A for the decode fits (the package's tools/orig/; LLM-Booster#799 comment
# 7452110254, section 2).
IRSW4_ENV = {
    "prefill/host": "COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_FIT_GRADED_ONLY=1 "
    "COMPASS_FIT_HOST_QUEUE=8:prefill.E,prefill.W_pre,prefill.E_out;"
    "16:prefill.W_inputs,prefill.W_launch,prefill.W_post;4:dummy.E "
    "COMPASS_FIT_HOST_EQUAL_RUNS="
    "prefill.E,prefill.W_pre,prefill.E_out,prefill.W_launch,prefill.W_post "
    "COMPASS_FIT_DUMMY_LOOP=1 COMPASS_FIT_ADMIT_PARK=1 COMPASS_FIT_SAVE_POLL=1",
    "prefill/steps": "COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_FIT_COPY_CONTENTION=load "
    "COMPASS_FIT_GRADED_ONLY=1 COMPASS_FIT_MOE_FOLDS=covered "
    "COMPASS_FIT_PREFILL_SEQS_HINGE=12 COMPASS_PREFILL_LABEL=record",
    "decode/host": "COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_FIT_GRADED_ONLY=1",
    "decode/steps": "COMPASS_ACCEPT_JIT_BUILDS=1 COMPASS_FIT_MOE_FOLDS=covered "
    "COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1",
}


def run(*args, env=None, cwd=None):
    return subprocess.run(
        [str(a) for a in args],
        capture_output=True,
        text=True,
        env={**os.environ, "MODEL": MODEL, **(env or {})},
        cwd=cwd,
        timeout=300,
        check=False,
    )


def fake_tree(tmp_path: Path) -> Path:
    """A tree whose `compass` CLI (the script and compass.tools.cli) records its argv and COMPASS_ environment and
    publishes token abc123, or fails a fit of the kind FAKE_FAIL names."""
    t = tmp_path / "tree" / "ATOM"
    (t / "atom").mkdir(parents=True)
    (t / "compass/tools").mkdir(parents=True)
    (t / "compass/engines/atom/run").mkdir(parents=True)
    (t / "scripts/compass").mkdir(parents=True)
    (t / "atom/__init__.py").write_text("")
    (t / "compass/__init__.py").write_text("")
    (t / "compass/engines/atom/run/__init__.py").write_text("COMPASS_ONLY = {}\n")
    cli = (
        "import json, os, sys\n"
        "def main(argv):\n"
        "    out = argv[argv.index('--out') + 1]\n"
        "    os.makedirs(out)\n"
        "    env = {k: v for k, v in os.environ.items() if k.startswith('COMPASS_')}\n"
        "    json.dump({'argv': argv, 'env': env}, open(os.path.join(out, 'argv.json'), 'w'))\n"
        "    if os.environ.get('FAKE_FAIL') == argv[1]:\n"
        "        sys.exit(3)\n"
        "    print('published', argv[1], 'abc123')\n"
    )
    (t / "compass/tools/cli.py").write_text(cli)
    script = t / "scripts/compass/compass"
    script.write_text(
        f"#!/bin/sh\nPYTHONPATH={t} exec {sys.executable} -c "
        "'import sys; from compass.tools.cli import main; main(sys.argv[1:])' \"$@\"\n"
    )
    script.chmod(0o755)
    return t


def recorded(tmp_path: Path) -> tuple[Path, Path]:
    """A fake tree, and OUT holding every point of every record dsv41.json lists, each a client run and an empty JIT
    gate, beside both sides of its record, run at the tree's ATOM digest."""
    tree = fake_tree(tmp_path)
    got = run(
        sys.executable,
        PAIR / "digest.py",
        "atom",
        "compass/engines/atom/run/__init__.py",
        cwd=tree,
    )
    run_json = json.dumps({"host_key": {"atom": got.stdout.strip()}})
    out = tmp_path / "out"
    for record, points in json.loads(CONFIG.read_text())["records"]["points"].items():
        for side in ("prefill", "decode"):
            (out / record / "real" / side).mkdir(parents=True)
            (out / record / "real" / side / "run.json").write_text(run_json)
        for p in points:
            (out / record / p["point"] / "artifacts").mkdir(parents=True)
            (out / record / p["point"] / "artifacts/client_run.json").write_text("{}")
            (out / record / f"jit_{p['point']}.txt").write_text("")
    return tree, out


def given(out: Path, name: str) -> dict:
    return json.loads((out / "fit" / name / "out/argv.json").read_text())


def irsw4(name: str, out: Path) -> list:
    """IRSW4's command for `name`, its records, checkpoint, store and output read as this run's."""
    words = (
        IRSW4[name].replace(IRSW4_RUNS, str(out)).replace(IRSW4_MODEL, MODEL).split(" ")
    )
    words[words.index("--store") + 1] = str(out / "store")
    words[words.index("--out") + 1] = str(out / "fit" / name / "out")
    assert words[0] == "compass"
    return words[1:]


def test_fit_sh_builds_irsw4s_four_fits_from_dsv41_json(tmp_path):
    tree, out = recorded(tmp_path)
    stray = {"COMPASS_FIT_STRAY": "1", "COMPASS_REPLAY_STALLS": "1"}
    p = run(PAIR / "fit.sh", out, CONFIG, tree, env=stray)
    assert p.returncode == 0, p.stderr
    assert [line.split(": ")[0] for line in p.stdout.splitlines()] == list(FITS)
    for name in FITS:
        assert (out / "fit" / name / "DONE").read_text().endswith(" s token=abc123\n")
        got = given(out, name)
        assert got["argv"] == irsw4(name, out), name
        assert got["env"] == dict(
            w.split("=", 1) for w in IRSW4_ENV[name].split()
        ), name
    assert (out / "store").is_dir()


def test_a_point_whose_jit_gate_names_a_file_is_left_out_of_every_fit(tmp_path):
    tree, out = recorded(tmp_path)
    (out / "cal/jit_b40.txt").write_text("a.so\nb.so\n")
    p = run(PAIR / "fit.sh", out, CONFIG, tree)
    assert p.returncode == 0, p.stderr
    assert p.stderr.count("left out: cal/b40, whose JIT gate names 2 files") == 1
    for name in FITS:
        argv = given(out, name)["argv"]
        assert str(out / "cal/b40/artifacts/client_run.json") not in argv, name
        assert argv.count("--client-run") == 10, name


def test_a_record_whose_every_client_run_is_gated_is_named_by_no_fit(tmp_path):
    tree, out = recorded(tmp_path)
    for p in json.loads(CONFIG.read_text())["records"]["points"]["hi"]:
        (out / f"hi/jit_{p['point']}.txt").write_text("a.so\n")
    p = run(PAIR / "fit.sh", out, CONFIG, tree)
    assert p.returncode == 0, p.stderr
    for name in FITS:
        argv = given(out, name)["argv"]
        assert not [w for w in argv if w.startswith(str(out / "hi"))], name
        assert str(out / "cal/real" / name.split("/")[0]) in argv, name


def test_a_gated_record_stays_the_server_of_its_ungated_ladder_run(tmp_path):
    tree, out = recorded(tmp_path)
    fits = json.loads(CONFIG.read_text())["fits"]
    for p in [*fits["prefill"]["steps"]["client_runs"]["cal"], "ldl"]:
        (out / f"cal/jit_{p}.txt").write_text("a.so\n")
    p = run(PAIR / "fit.sh", out, CONFIG, tree)
    assert p.returncode == 0, p.stderr
    for name in FITS:
        side, kind = name.split("/")
        argv, cal = given(out, name)["argv"], str(out / "cal/real" / side)
        if kind == "steps":
            i = argv.index("--ladder-run")
            assert argv[i + 1 : i + 3] == [
                cal,
                str(out / "cal/ldl2/artifacts/client_run.json"),
            ], name
            assert (
                argv.count("--ladder-run") == 1
                and cal in argv[: argv.index("--client-run")]
            ), name
        else:
            assert cal not in argv, name


def test_fit_sh_stops_at_the_first_fit_that_fails(tmp_path):
    tree, out = recorded(tmp_path)
    p = run(PAIR / "fit.sh", out, CONFIG, tree, env={"FAKE_FAIL": "steps"})
    assert p.returncode == 3
    assert (out / "fit/prefill/steps/DONE").read_text().startswith("rc=3 ")
    assert not (out / "fit/decode/host/DONE").exists()


def test_fit_sh_refuses_before_any_fit_runs(tmp_path):
    tree, out = recorded(tmp_path)

    def refused(why, *tree_arg, config=CONFIG):
        p = run(PAIR / "fit.sh", out, config, *tree_arg)
        assert p.returncode == 1 and why in p.stderr, p.stderr
        assert not (out / "fit").exists()

    # TREE defaults to the tree fit.sh lives in, which is not the records' digest.
    refused(f"{ROOT}'s ATOM digest is ")
    stray = json.loads(CONFIG.read_text())
    stray["fits"]["decode"]["host"]["burst_run"] = {"cal": ["sd"]}
    (tmp_path / "stray.json").write_text(json.dumps(stray))
    refused("decode/host fit holds ['burst_run']", tree, config=tmp_path / "stray.json")
    gone = out / "hi/c307:900/artifacts/client_run.json"
    gone.unlink()
    refused(f"prefill/host reads {gone}, which does not exist", tree)
    gone.write_text("{}")
    other = out / "caladdps/real/prefill"
    (other / "run.json").write_text(json.dumps({"host_key": {"atom": "0" * 64}}))
    refused(f"and {other} ran at {'0' * 64}", tree)
    (other / "run.json").write_text((out / "cal/real/prefill/run.json").read_text())
    kept = out / "fit/prefill/host"
    kept.mkdir(parents=True)
    for name, text in (
        ("DONE", "rc=0 1 s token=abc123\n"),
        ("argv.txt", "fit\nhost\n"),
        ("env.txt", ""),
    ):
        (kept / name).write_text(text)
    p = run(PAIR / "fit.sh", out, CONFIG, tree)
    assert (
        p.returncode == 1
        and f"{kept} fitted another command or environment" in p.stderr
    )
    assert sorted(f.name for f in (out / "fit").rglob("*")) == [
        "DONE",
        "argv.txt",
        "env.txt",
        "host",
        "prefill",
    ]


def test_a_rerun_keeps_each_fit_that_finished_and_takes_the_others_again(tmp_path):
    tree, out = recorded(tmp_path)
    p = run(PAIR / "fit.sh", out, CONFIG, tree, env={"FAKE_FAIL": "steps"})
    assert p.returncode == 3
    p = run(PAIR / "fit.sh", out, CONFIG, tree)
    assert p.returncode == 0, p.stderr
    assert "prefill/host: kept, rc=0 " in p.stderr
    assert [line.split(": ")[0] for line in p.stdout.splitlines()] == list(FITS[1:])
    for name in FITS:
        assert (out / "fit" / name / "DONE").read_text().startswith("rc=0 "), name
        assert given(out, name)["argv"] == irsw4(name, out), name
