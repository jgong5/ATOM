# SPDX-License-Identifier: MIT
"""`scripts/compass/pair/calibrate.sh` and `record.sh` in a stub tree: `deploy.sh` logs its words, writes each
instance's server.json and metrics, and at its SIGTERM each instance's run.json and the decode side's acceptance;
`client.sh` logs its words, aiperf arguments, traces and the requests in flight as it starts; a warm run writes RAILS
PD_RAIL_READY lines and serves until its SIGTERM, any other leaves 2 in flight for 0.3 s, writes its export and its
dataset cache entry, and touches a JIT file at the point JIT_POINT names; STORE_RESET logs the capacity it is given; `compass` logs its words and publishes an entry a
fit; design.py and the params tools log their words and write their outputs. fit.sh, write_pair.py, digest.py,
derive_common.py, `compass` and `_lib.sh` are the tree's. CPU only, stdlib fixtures."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "scripts" / "compass" / "pair"
CONFIG = PAIR / "dsv41.json"
RECORDS = json.loads(CONFIG.read_text())["records"]
UNIT = RECORDS["store_unit_bytes"]
DEPLOY = """#!/usr/bin/env python3
import json, os, signal, sys, time
from pathlib import Path
argv, env = sys.argv[1:], os.environ
out, drift = Path(argv[0]), env.get("DRIFT")
open(env["LOG"], "a").write("deploy " + " ".join(argv[1:]) + "\\n")
sides = {}
for side, end in (("prefill", "--decode"), ("decode", "--router")):
    words = dict(w.split("=", 1) for w in env.get(side.upper() + "_ENV", "").split())
    keyed = {k: v for k, v in (dict(env) | words).items() if k in env["KEYED"].split()}
    sides[side] = {"args": argv[argv.index("--", argv.index("--" + side)) + 1 : argv.index(end)], "env": keyed}
    (out / side).mkdir(parents=True)
    (out / side / "metrics").write_text("atom:requests_running 0\\n")
    (out / side / "server.json").write_text(json.dumps({"url": f"file://{out / side}"}))
def stop(*_):
    for side, engine in sides.items():
        if drift == "engine" and side == "decode":
            engine = {**engine, "args": []}
        key = {"atom": "0" if drift == "digest" else env["DIGEST"], "engine": engine}
        ran = {"source": {"revision": "cafe"}, "host_key": key, "device": [{"arch": "gfx950"}]}
        (out / side / "run.json").write_text(json.dumps(ran))
    (out / "decode" / "steps").mkdir()
    dist = {"2": 1} if drift == "acceptance" else {"2": 1, "3": 1}
    (out / "decode" / "steps" / "dp0.acceptance.json").write_text(json.dumps({"distribution": dist}))
    open(env["LOG"], "a").write("stop\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(out / "server.json").write_text(json.dumps({"pid": os.getpid()}))
while True:
    time.sleep(1)
"""
CLIENT = """#!/bin/bash
out=$1 name=${1##*/} real=${1%/*}/real
shift
n=$(cat "$real"/*/metrics | awk '{s += $NF} END {print s + 0}')
echo "client $name $* [$AIPERF_EXTRA_ARGS] ${TRACES##*/} inflight=$n" >>"$LOG"
[[ $name != warm ]] || { trap 'exit 0' TERM; yes PD_RAIL_READY | head -"$RAILS" >"$real/prefill/server.log"; while :; do sleep 0.1; done; }
[[ $name != "${GATE%%=*}" ]] || until [[ -e ${GATE#*=} ]]; do sleep 0.1; done
for f in "$real"/*/metrics; do echo "atom:requests_running 2" >"$f"; done
(sleep 0.3; for f in "$real"/*/metrics; do echo "atom:requests_running 0" >"$f"; done) &
[[ $name != "$JIT_POINT" ]] || touch "$JIT_ROOT/$name.so"
mkdir -p "$out/artifacts" "$AIPERF_DATASET_MMAP_CACHE_DIR/k" && echo {} >"$AIPERF_DATASET_MMAP_CACHE_DIR/k/manifest.json"
c=$(sed 's/.*--concurrency \\([0-9]*\\).*/\\1/' <<<"$*") u=$([[ $DRIFT != unnamed ]] || echo 1)
echo "{\\"arguments\\": {\\"phases.profiling.concurrency\\": $c}, \\"unnamed\\": [$u]}" >"$out/artifacts/client_run.json"
"""
CLI = """import hashlib, os, sys
from pathlib import Path
def main():
    argv = sys.argv[1:]
    open(os.environ["LOG"], "a").write("compass " + " ".join(argv[: argv.index("--")] if "--" in argv else argv) + "\\n")
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True)
    if argv[0] == "fit":
        token = hashlib.sha256(str(out).encode()).hexdigest()[:12]
        kind = {"steps": "step_linear_law", "host": "host_laws"}[argv[1]]
        Path(argv[argv.index("--store") + 1], kind, f"e-{token}").mkdir(parents=True)
        Path(argv[argv.index("--store") + 1], kind, f"e-{token}", "entry.json").write_text("{}")
        print("published", argv[1], token)
"""
TOOL = """import json, os, sys
from pathlib import Path
name, argv = Path(sys.argv[0]).name, sys.argv[1:]
open(os.environ["LOG"], "a").write(" ".join([name, *argv]) + "\\n")
PARAMS = {"fit_admit.py": "head", "fit_loop.py": "loop", "mk_admit_params.py": "admit", "aps_fit.py": "aps_fit",
          "mk_aps_params.py": "aiperf_start", "pwfit.py": "p_wake"}
if name == "design.py":
    plan = {s: {"traces": 3, "concurrency": 3} for s in ("sd", "sp", "b40", "b48", "ldp", "ldl", "ldl2", "pb64")}
    Path(argv[0]).mkdir()
    Path(argv[0], "plan.json").write_text(json.dumps({"segments": plan | {"pbadd": {"traces": 5, "concurrency": 1}}}))
else:
    out = Path(argv[0], "params", PARAMS[name] + ".json") if name in PARAMS else Path(argv[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("{}")
"""
ATOM = {
    "__init__.py": "",
    "compass/__init__.py": "",
    "compass/cli.py": CLI,
    "compass/run/__init__.py": "COMPASS_ONLY = {}\n",
    "compass/run/step_grid.py": "def keyed(config):\n    return config\n",
    "compass/drive/__init__.py": "",
    "compass/drive/run.py": "import os\nREAL = 'mooncake'\n"
    "def side_args(side, args, connector):\n    return args\n"
    "def side_vars(side, env):\n"
    "    return dict(w.split('=', 1) for w in env.get(side.upper() + '_ENV', '').split())\n"
    "def _config(args, arch):\n"
    "    return {'args': args, 'env': {k: v for k, v in os.environ.items() if k in os.environ['KEYED'].split()}}\n",
    "compass/drive/runfile.py": "from types import SimpleNamespace\n"
    "def _engine_args(argv):\n"
    "    at = argv.index('--spec-decode-acceptance-length') + 1\n"
    "    return SimpleNamespace(spec_decode_acceptance_length=float(argv[at]))\n",
    "compass/drive/aiter_jit.py": "import os\nfrom pathlib import Path\nCOMPILES = 'jit_compiles'\n"
    "def builds_since(ns):\n"
    "    made = [p for p in Path(os.environ['JIT_ROOT']).iterdir() if p.stat().st_mtime_ns >= ns]\n"
    "    return {COMPILES: [{'compiler': 'aiter', 'name': p.stem, 'artifact': str(p)} for p in made]}\n",
    "compass/artifacts/__init__.py": "import enum\nfrom pathlib import Path\n"
    "class Kind(enum.Enum):\n    STEP_LINEAR_LAW, HOST_LAWS = 'step_linear_law', 'host_laws'\n"
    "class ArtifactStore:\n    def __init__(self, root):\n        self.root = Path(root)\n"
    "    def key_from_token(self, kind, token):\n        [key] = (self.root / kind.value).glob('*' + token)\n"
    "        return key\n    def directory_for(self, key):\n        return key\n",
}
TOOLS = ("design.py", "derive_start.py", "derive_admit.py", "fit_admit.py", "fit_loop.py", "mk_admit_params.py")
TOOLS += ("aps_fit.py", "mk_aps_params.py", "pwfit.py")
SIDES = {"PREFILL_ARGS": "-tp 2 --enable-dp-attention", "DECODE_ARGS": "-tp 4 --spec-decode-acceptance-length 3.51"}


def _setup(tmp_path, **more) -> dict:
    """The stub tree under tmp_path/ATOM and the environment its scripts run in."""
    tree = tmp_path / "ATOM"
    (tree / "scripts/compass/pair").mkdir(parents=True)
    for name in ("_lib.sh", "compass"):
        shutil.copy(ROOT / "scripts/compass" / name, tree / "scripts/compass" / name)
    for name in ("record.sh", "calibrate.sh", "fit.sh", "write_pair.py", "digest.py", "derive_common.py"):
        shutil.copy(PAIR / name, tree / "scripts/compass/pair" / name)
    for name in TOOLS:
        (tree / "scripts/compass/pair" / name).write_text(TOOL)
    for name, text in ATOM.items():
        (tree / "atom" / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / "atom" / name).write_text(text)
    (tree / ".compass-commit").write_text("cafe\n")
    for path, text in (
        (tree / "scripts/compass/deploy.sh", DEPLOY),
        (tree / "scripts/compass/client.sh", CLIENT),
        (tmp_path / "reset", '#!/bin/bash\necho "store $1" >>"$LOG"\n'),
        (tmp_path / "bin/python3", f'#!/bin/sh\nexec {sys.executable} -S "$@"\n'),
    ):
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    (tmp_path / "jit").mkdir()
    digest = [sys.executable, PAIR / "digest.py", "atom", "atom/compass/run/__init__.py"]
    env = {k: v for k, v in os.environ.items() if k not in ("STORE", "CLIENT_ARGS", "PYTHONPATH")}
    return env | SIDES | {
        "PATH": f"{tmp_path / 'bin'}:{env['PATH']}",
        "LOG": str(tmp_path / "log"),
        "DIGEST": subprocess.run(digest, cwd=tree, capture_output=True, text=True, check=True).stdout.strip(),
        "MODEL": "/m",
        "TRACES": "/cc/traces.jsonl",
        "HARNESS_PYTHON": "/py",
        "PREFILL_GPU": "4,5",
        "DECODE_GPU": "0,1,2,3",
        "PREFILL_ENV": "ATOM_X=1",
        "KEYED": "ATOM_X",
        "ROUTER_ARGS": "--dp-aware",
        "STORE_RESET": str(tmp_path / "reset"),
        "RAILS": "8",
        "STORE_ENTRY": "/entry.json",
        "JIT_ROOT": str(tmp_path / "jit"),
        "JIT_POINT": "",
        "DRIFT": "",
        **more,
    }


def _logged(tmp_path, *first) -> list[str]:
    log = tmp_path / "log"
    return [line for line in log.read_text().splitlines() if line.split()[0] in first] if first else log.read_text()


def _served(record: str, store: str) -> list[str]:
    """What dsv41.json's `record` is served as: the Store mounted at the first point's capacity, the deployment, the
    warm run, and each point with its seed, the Store emptied or shrunk before it unless it keeps it, nothing in
    flight as it starts; then the stop."""
    points = RECORDS["points"][record]
    lines = [f"store {points[0]['store'] * UNIT}"]
    lines.append(f"deploy record --kv-over-network --store {store} --prefill --gpu 4,5 -- --model /m -tp 2 ")
    lines[-1] += "--enable-dp-attention --decode --gpu 0,1,2,3 -- --model /m -tp 4 --spec-decode-acceptance-length 3.51 "
    lines[-1] += "--router -- --dp-aware"
    lines.append("client warm --agentx --concurrency 8 --duration 1800 [] traces.jsonl inflight=0")
    for p in points:
        name, seed = p["point"], f"--random-seed {p['seed']}"
        lines += [] if p.get("keep_store") else [f"store {p['store'] * UNIT}"]
        if "warmup" in p:
            c, s = name[1:].split(":")
            lines.append(f"client {name} --agentx --concurrency {c} --duration {s} --warmup-per-lane {p['warmup']} ")
            lines[-1] += f"[{seed}] traces.jsonl inflight=0"
        else:
            n, c = (5, 1) if name == "pbadd" else (3, 3)
            lines.append(f"client {name} --traces 0-{n - 1} --concurrency {c} --duration 3600 [{seed} ")
            lines[-1] += "--trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0 --apply-chat-template "
            lines[-1] += f"--num-conversations {n}] {name}.jsonl inflight=0"
    return [*lines, "stop"]


def _status(o: Path) -> list[str]:
    lines = (o / "status").read_text().splitlines()
    return [re.sub(r" \d+ s\b", " N s", line.split(" ", 1)[1]) for line in lines]


def _took(*steps) -> list[str]:
    return [line for s in steps for line in (f"start {s}", f"end {s} N s")]


def test_dsv41_s_records_point_by_point_then_fits_and_pair_json_and_a_killed_run_resumed(tmp_path):
    env, o = _setup(tmp_path, JIT_POINT="b40"), tmp_path / "o"
    cmd, store = ["bash", tmp_path / "ATOM/scripts/compass/pair/calibrate.sh", o, CONFIG], o / "store"
    first = subprocess.Popen(cmd, cwd=tmp_path, env=env | {"GATE": f"c256:900={tmp_path / 'gate'}"})
    for _ in range(600):
        if first.poll() is not None or (tmp_path / "log").exists() and "client c256:900" in _logged(tmp_path):
            break
        time.sleep(0.1)
    first.send_signal(signal.SIGTERM)
    assert first.wait(timeout=60) == 1
    hi = _served("hi", store)
    cut = hi.index(next(line for line in hi if line.startswith("client c256:900"))) + 1
    killed = ("compass", "design.py", "store", "deploy", "client", "stop")
    assert _logged(tmp_path, *killed) == [
        f"compass measure memory --gpu 4,5 --store {store} --out {o}/memory_prefill",
        f"compass measure memory --gpu 0,1,2,3 --store {store} --out {o}/memory_decode",
        f"design.py {o}/design {CONFIG} --prefill -tp 2 --enable-dp-attention --decode -tp 4 "
        "--spec-decode-acceptance-length 3.51",
        *_served("cal", store),
        *hi[:cut],
        "stop",
    ]
    (tmp_path / "log").unlink()

    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)

    assert r.returncode == 0, r.stderr
    served = [*hi, *_served("caladdps", store), *_served("addp", store)]
    assert _logged(tmp_path, "compass", "design.py", "store", "deploy", "client", "stop")[: len(served)] == served
    assert [p.name for p in (o / "cal").glob("jit_*.txt") if p.stat().st_size] == ["jit_b40.txt"]
    fits = _logged(tmp_path, "compass")
    assert [line.split()[:3] for line in fits] == [["compass", "fit", k] for k in ("host", "steps") * 2]
    assert all(f"{o}/cal/b40/" not in line for line in fits) and "/cal/b48/" in fits[0]
    laws = ("prefill/steps", "prefill/host", "decode/steps", "decode/host")
    token = {f: (o / "fit" / f / "DONE").read_text().split("token=")[1].strip() for f in laws}
    tools = _logged(tmp_path, "derive_start.py", "derive_admit.py", "fit_loop.py", "pwfit.py")
    assert f"derive_start.py conv {o}/hi/c307:900/dataset_mmap/k {o}/derived/hi/c307_900/conv.json.gz" in tools
    assert f"derive_start.py wakes {o}/cal {o}/addp --out {o}/derived/wakes.json.gz" in tools
    seg = f"{o}/cal/real/prefill/steps {o}/derived/cal/c64_600/cohort.json.gz 300 --out {o}/derived/cal/c64_600"
    assert f"derive_admit.py seg cal/c64:600 {seg}/seg.json.gz" in tools
    assert tools[-2:] == [
        f"fit_loop.py {o} {CONFIG} {store}/host_laws/e-{token['prefill/host']}",
        f"pwfit.py {o} /entry.json",
    ]
    pair = json.loads((store / "pairs" / "o.json").read_text())
    assert pair["tokens"] == [token[f] for f in laws]
    assert pair["run_switches"]["COMPASS_P_WAKE"] == f"{o}/params/p_wake.json"
    assert pair["covered"] == {"prefill": 307, "decode": 307}
    assert _status(o) == [
        *_took("memory_prefill", "memory_decode", "design", "record_cal"),
        "start record_hi",
        "fail record_hi N s: stopped by a signal",
        *_took("record_hi", "record_caladdps", "record_addp", "fit", "derive", "params", "pair"),
        "end calibration",
    ]
    assert (o / "hi" / "check.txt").read_text().endswith("check: passed\n")


@pytest.mark.parametrize(
    "point, change, refusal",
    [
        ({"store": 400}, None, f"hi's c256:900 grows the Store from {307 * UNIT} to {400 * UNIT} B"),
        ({"keep_store": True}, None, f"hi's c256:900 keeps the Store the point before left, at {307 * UNIT} B, not"),
        ({}, "warmup", "hi's c256:900 is neither c<C>:<S> with a warmup nor a segment"),
        ({"seeds": 1}, None, "hi's c256:900 holds ['seeds'], which record.sh does not read"),
    ],
)
def test_record_sh_refuses_a_record_it_cannot_serve_before_anything_starts(tmp_path, point, change, refusal):
    env, config = _setup(tmp_path), json.loads(CONFIG.read_text())
    config["records"]["points"]["hi"][1] |= point
    config["records"]["points"]["hi"][1].pop(change, None)
    (tmp_path / "c.json").write_text(json.dumps(config))
    cmd = ["bash", tmp_path / "ATOM/scripts/compass/pair/record.sh", tmp_path / "o", tmp_path / "c.json", "hi"]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 2 and f"record: {refusal}" in r.stderr, r.stderr
    assert not (tmp_path / "log").exists() and not (tmp_path / "o" / "hi").exists()


@pytest.mark.parametrize(
    "drift, failed",
    [
        ("", None),
        ("engine", "FAIL decode's engine key is not {'args': ['--model', '/m', '-tp', '4', "),
        ("digest", "FAIL prefill ran at ATOM digest 0, not "),
        ("acceptance", "FAIL dp0.acceptance.json: mean acceptance length 3.000, not 3.51"),
        ("unnamed", "FAIL c307:900: 1 requests got no response id"),
    ],
)
def test_the_record_s_check(tmp_path, drift, failed):
    env = _setup(tmp_path, DRIFT=drift)
    cmd = ["bash", tmp_path / "ATOM/scripts/compass/pair/record.sh", tmp_path / "o", CONFIG, "check"]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)
    check = (tmp_path / "o" / "check" / "check.txt").read_text()
    assert r.returncode == (1 if failed else 0), r.stdout + r.stderr
    assert check.endswith("check: passed\n") if failed is None else failed in check, check
    assert "prefill: commit cafe, ATOM digest " in check
