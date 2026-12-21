# SPDX-License-Identifier: MIT
"""`scripts/compass/pair/calibrate.sh` and `record.sh` in a stub tree: `deploy.sh` logs its words, writes each
instance's server.json and metrics, and at its SIGTERM each instance's run.json and the decode side's acceptance;
`client.sh` logs its words, aiperf arguments, traces and the requests in flight as it starts; a warm run writes RAILS
PD_RAIL_READY lines 2 s in and serves until its SIGTERM, logging the lines then, any other leaves 2 in flight for 0.3 s, writes its export and its
dataset cache entry, and touches a JIT file at the point JIT_POINT names; STORE_RESET logs the capacity it is given;
`compass` logs its words and publishes an entry a fit; design.py and the params tools log their words and write their
outputs; the `atom` modules the scripts import stand in for the engine key, the JIT roots and the store. fit.sh,
write_pair.py, digest.py, derive_common.py, `compass` and `_lib.sh` are the tree's. CPU only, stdlib fixtures.
"""

import fcntl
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
from atom.compass.artifacts.provenance import git_tree_root, module_root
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
if env.get("RAILS_AT_START"):
    (out / "prefill" / "server.log").write_text("PD_RAIL_READY\\n" * int(env["RAILS"]))
def stop(*_):
    for side, engine in sides.items():
        if drift == "engine" and side == "decode":
            engine = {**engine, "args": []}
        key = {"atom": "0" if drift == "digest" else env["DIGEST"], "engine": engine}
        source = git_tree_root("atom", module_root("atom")).as_json()
        source |= {"dirty": 1} if drift == "dirty" else {}
        ran = {"source": source, "host_key": key, "device": [{"arch": "gfx950"}]}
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
rails() { cat "$real/prefill/server.log" 2>/dev/null | grep -c PD_RAIL_READY; }
started() { [[ -d $out/client ]] && echo "at $(rails) rails" || echo "before it started"; }
[[ $name != warm ]] || { trap 'echo "warm stopped $(started)" >>"$LOG"; exit 0' TERM; sleep 1; }
mkdir "$out/client"
n=$(cat "$real"/*/metrics | awk '{s += $NF} END {print s + 0}')
echo "client $name $* [$AIPERF_EXTRA_ARGS] ${TRACES##*/} inflight=$n" >>"$LOG"
[[ $name != warm ]] || { sleep 2; yes PD_RAIL_READY | head -"$RAILS" >>"$real/prefill/server.log"
    while :; do sleep 0.1; done; }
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
SWITCHES = tuple(json.loads(CONFIG.read_text())["run_switches"])
ATOM = {
    "__init__.py": "",
    "compass/__init__.py": "",
    "compass/cli.py": CLI,
    "compass/run/__init__.py": f"COMPASS_ONLY = {{}}\nRUN_SWITCHES = {SWITCHES!r}\n",
    "compass/run/step_grid.py": "def keyed(config):\n    return config\n",
    "compass/drive/__init__.py": "",
    "compass/drive/run.py": """import os
REAL = "mooncake"
def side_args(side, args, connector):
    return args
def side_vars(side, env):
    return dict(w.split("=", 1) for w in env.get(side.upper() + "_ENV", "").split())
def _config(args, arch):
    keyed = os.environ["KEYED"].split()
    return {"args": args, "env": {k: v for k, v in os.environ.items() if k in keyed}}
""",
    "compass/drive/runfile.py": """from types import SimpleNamespace
def _engine_args(argv):
    at = argv.index("--spec-decode-acceptance-length") + 1
    return SimpleNamespace(spec_decode_acceptance_length=float(argv[at]))
""",
    "compass/artifacts/__init__.py": """import enum
from .rules import ArtifactRefusal
from .store import ArtifactStore
class Kind(enum.Enum):
    STEP_LINEAR_LAW, HOST_LAWS = "step_linear_law", "host_laws"
""",
    "compass/artifacts/store.py": """from pathlib import Path
from .rules import ArtifactRefusal, Rule
class ArtifactStore:
    def __init__(self, root):
        self.root = Path(root)
    def key_from_token(self, kind, token):
        found = [*(self.root / kind.value).glob("*" + token)]
        if len(found) != 1:
            raise ArtifactRefusal(Rule.RESOLUTION, token, "name one entry")
        return found[0]
    def directory_for(self, key):
        return key
""",
}
#: The step labels' JIT gate, as record.sh reads it.
STEP_LABELS = """import os
from pathlib import Path
COMPILES = "jit_compiles"
def builds_since(ns):
    made = [p for p in Path(os.environ["JIT_ROOT"]).iterdir() if p.stat().st_mtime_ns >= ns]
    return {COMPILES: [{"compiler": "aiter", "name": p.stem, "artifact": str(p)} for p in made]}
"""
#: The pair tools the stub tree's TOOL stands in for, and the tree's own it runs.
TOOLS = "design derive_start derive_admit fit_admit fit_loop mk_admit_params aps_fit mk_aps_params pwfit"
TREES = "record.sh calibrate.sh fit.sh write_pair.py digest.py derive_common.py"
P_ARGS, D_ARGS = (
    "-tp 2 --enable-dp-attention",
    "-tp 4 --spec-decode-acceptance-length 3.51",
)


def _setup(tmp_path, **more) -> dict:
    """The stub tree under tmp_path/ATOM and the environment its scripts run in."""
    tree = tmp_path / "ATOM"
    (tree / "scripts/compass/pair").mkdir(parents=True)
    for name in ("_lib.sh", "compass"):
        shutil.copy(ROOT / "scripts/compass" / name, tree / "scripts/compass" / name)
    for name in TREES.split():
        shutil.copy(PAIR / name, tree / "scripts/compass/pair" / name)
    for name in TOOLS.split():
        (tree / "scripts/compass/pair" / f"{name}.py").write_text(TOOL)
    for name, text in ATOM.items():
        (tree / "atom" / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / "atom" / name).write_text(text)
    for name in ("rules.py", "provenance.py"):
        shutil.copy(
            ROOT / "compass/cost/artifacts" / name, tree / "atom/compass/artifacts"
        )
    # rules.py's refusal is the cost layer's.
    (tree / "compass/cost").mkdir(parents=True)
    shutil.copy(ROOT / "compass/cost/refusal.py", tree / "compass/cost")
    (tree / "compass/pricing/step").mkdir(parents=True)
    (tree / "compass/pricing/step/step_labels.py").write_text(STEP_LABELS)
    (tree / ".compass-commit").write_text("cafe\n")
    # The ATOM digest reads Compass's run package by its path.
    run_init = tree / "compass/engines/atom/run/__init__.py"
    run_init.parent.mkdir(parents=True)
    run_init.write_text(ATOM["compass/run/__init__.py"])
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
    digest = [
        sys.executable,
        PAIR / "digest.py",
        "atom",
        "compass/engines/atom/run/__init__.py",
    ]
    digest = subprocess.run(
        digest, cwd=tree, capture_output=True, text=True, check=True
    )
    env = dict(os.environ)
    for name in ("STORE", "CLIENT_ARGS", "PYTHONPATH"):
        env.pop(name, None)
    return env | {
        "PATH": f"{tmp_path / 'bin'}:{env['PATH']}",
        "LOG": str(tmp_path / "log"),
        "DIGEST": digest.stdout.strip(),
        "MODEL": "/m",
        "TRACES": "/cc/traces.jsonl",
        "HARNESS_PYTHON": "/py",
        "PREFILL_GPU": "4,5",
        "DECODE_GPU": "0,1,2,3",
        "PREFILL_ARGS": P_ARGS,
        "DECODE_ARGS": D_ARGS,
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


def _run(tmp_path, env, script, *args, timeout=300):
    cmd = ["bash", tmp_path / "ATOM/scripts/compass/pair" / script, *args]
    return subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _logged(tmp_path, *first) -> list[str]:
    """The stub log's lines whose first word is one of `first`."""
    lines = (tmp_path / "log").read_text().splitlines()
    return [line for line in lines if line.split()[0] in first]


def _served(record: str, store: str) -> list[str]:
    """What dsv41.json's `record` is served as: the Store mounted at the first point's
    capacity, the deployment, the warm run, and each point with its seed, the Store
    emptied or shrunk before it unless it keeps it, nothing in flight as it starts;
    then the stop."""
    points = RECORDS["points"][record]
    pair = f"--prefill --gpu 4,5 -- --model /m {P_ARGS} --decode --gpu 0,1,2,3 -- "
    pair += f"--model /m {D_ARGS} --router -- --dp-aware"
    lines = [f"store {points[0]['store'] * UNIT}"]
    lines.append(f"deploy record --kv-over-network --store {store} {pair}")
    lines.append("client warm --agentx --concurrency 8 --duration 1800 [] ")
    lines[-1] += "traces.jsonl inflight=0"
    lines.append("warm stopped at 8 rails")
    for p in points:
        name, seed = p["point"], f"--random-seed {p['seed']}"
        lines += [] if p.get("keep_store") else [f"store {p['store'] * UNIT}"]
        if "warmup" in p:
            c, s = name[1:].split(":")
            sent = f"--agentx --concurrency {c} --duration {s} "
            sent += f"--warmup-per-lane {p['warmup']} [{seed}] traces.jsonl"
        else:
            n, c = (5, 1) if name == "pbadd" else (3, 3)
            sent = f"--traces 0-{n - 1} --concurrency {c} --duration 3600 [{seed} "
            sent += "--trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0 "
            sent += f"--apply-chat-template --num-conversations {n}] {name}.jsonl"
        lines.append(f"client {name} {sent} inflight=0")
    return [*lines, "stop"]


def _status(o: Path) -> list[str]:
    """OUT/status's lines, each stamp dropped and its seconds read as N."""
    lines = (o / "status").read_text().splitlines()
    return [re.sub(r" \d+ s\b", " N s", line.split(" ", 1)[1]) for line in lines]


def _until(held) -> None:
    """Polls `held` for 30 s, an exception or False as not yet."""
    for _ in range(300):
        try:
            if held():
                return
        except OSError:
            pass
        time.sleep(0.1)
    raise AssertionError("not in 30 s")


def _took(*steps) -> list[str]:
    return [line for s in steps for line in (f"start {s}", f"end {s} N s")]


def test_dsv41_s_records_point_by_point_then_the_fits_and_pair_json_resumed(tmp_path):
    env, o, log = _setup(tmp_path, JIT_POINT="b40"), tmp_path / "o", tmp_path / "log"
    cmd = ["bash", tmp_path / "ATOM/scripts/compass/pair/calibrate.sh", o, CONFIG]
    gate = {"GATE": f"c256:900={tmp_path / 'gate'}"}
    first = subprocess.Popen(cmd, cwd=tmp_path, env=env | gate)
    try:
        _until(lambda: first.poll() is not None or "client c256:900" in log.read_text())
    finally:
        first.send_signal(signal.SIGTERM)
    assert first.wait(timeout=60) == 1
    store, hi = o / "store", _served("hi", f"{o}/store")
    words = ("compass", "design.py", "store", "deploy", "client", "warm", "stop")
    cut = next(k for k, line in enumerate(hi) if "client c256:900" in line) + 1
    assert _logged(tmp_path, *words) == [
        f"compass measure memory --gpu 4,5 --store {store} --out {o}/memory_prefill",
        f"compass measure memory --gpu 0,1,2,3 --store {store} --out {o}/memory_decode",
        f"design.py {o}/design {CONFIG} --prefill {P_ARGS} --decode {D_ARGS}",
        *_served("cal", str(store)),
        *hi[:cut],
        "stop",
    ]
    log.unlink()
    # The stub clients' sleeps, which hold OUT's lock as any step's child does, end.
    with open(o / "inputs") as held:
        _until(lambda: not fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB))

    r = _run(tmp_path, env, "calibrate.sh", o, CONFIG)

    assert r.returncode == 0, r.stderr
    served = [*hi, *_served("caladdps", str(store)), *_served("addp", str(store))]
    assert _logged(tmp_path, *words)[: len(served)] == served
    gated = [p.name for p in (o / "cal").glob("jit_*.txt") if p.stat().st_size]
    assert gated == ["jit_b40.txt"]
    fits = _logged(tmp_path, "compass")
    assert [line.split()[2] for line in fits] == ["host", "steps", "host", "steps"]
    assert all(f"{o}/cal/b40/" not in line for line in fits)
    assert f"{o}/cal/b48/" in fits[0]
    laws = ("prefill/steps", "prefill/host", "decode/steps", "decode/host")
    token = {f: (o / "fit" / f / "DONE").read_text().split("token=")[1] for f in laws}
    token = {f: t.strip() for f, t in token.items()}
    tools = _logged(
        tmp_path, "derive_start.py", "derive_admit.py", "fit_loop.py", "pwfit.py"
    )
    derived = o / "derived"
    hi_conv = f"{o}/hi/c307:900/dataset_mmap/k {derived}/hi/c307_900/conv.json.gz"
    assert f"derive_start.py conv {hi_conv}" in tools
    assert (
        f"derive_start.py wakes {o}/cal {o}/addp --out {derived}/wakes.json.gz" in tools
    )
    seg = f"{o}/cal/real/prefill/steps {derived}/cal/c64_600/cohort.json.gz 300"
    seg += f" --out {derived}/cal/c64_600/seg.json.gz"
    assert f"derive_admit.py seg cal/c64:600 {seg}" in tools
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
        *_took("record_hi", "record_caladdps", "record_addp", "fit", "derive"),
        *_took("params", "pair"),
        "end calibration",
    ]
    assert (o / "hi" / "check.txt").read_text().endswith("check: passed\n")


@pytest.mark.parametrize(
    "point, refusal",
    [
        ({"store": 400}, f"grows the Store from {307 * UNIT} to {400 * UNIT} B"),
        (
            {"keep_store": True},
            f"keeps the Store the point before left, at {307 * UNIT}",
        ),
        ({"warmup": None}, "is neither c<C>:<S> with a warmup nor a segment"),
        ({"seeds": 1}, "holds ['seeds'], which record.sh does not read"),
    ],
)
def test_record_sh_refuses_a_record_it_cannot_serve_before_it_starts(
    tmp_path, point, refusal
):
    env, config = _setup(tmp_path), json.loads(CONFIG.read_text())
    hi = config["records"]["points"]["hi"][1]
    hi |= point
    if hi["warmup"] is None:
        del hi["warmup"]
    (tmp_path / "c.json").write_text(json.dumps(config))
    r = _run(tmp_path, env, "record.sh", tmp_path / "o", tmp_path / "c.json", "hi")
    assert r.returncode == 2 and f"record: hi's c256:900 {refusal}" in r.stderr
    assert not (tmp_path / "log").exists() and not (tmp_path / "o" / "hi").exists()


@pytest.mark.parametrize(
    "drift, failed",
    [
        ("", None),
        (
            "engine",
            "decode's engine key is not {'args': ['--model', '/m', '-tp', '4', ",
        ),
        ("digest", "prefill ran at ATOM digest 0, not "),
        ("dirty", "prefill ran at commit cafe, dirty 1, not at commit cafe"),
        ("acceptance", "dp0.acceptance.json: mean acceptance length 3.000, not 3.51"),
        ("unnamed", "c307:900: 1 requests got no response id"),
    ],
)
def test_the_record_s_check(tmp_path, drift, failed):
    env = _setup(tmp_path, DRIFT=drift)
    r = _run(tmp_path, env, "record.sh", tmp_path / "o", CONFIG, "check")
    check = (tmp_path / "o" / "check" / "check.txt").read_text()
    assert r.returncode == (1 if failed else 0), r.stdout + r.stderr
    assert "prefill: commit cafe, ATOM digest " in check
    assert f"FAIL {failed}" in check if failed else check.endswith("check: passed\n")


def test_the_record_s_check_on_a_git_checkout(tmp_path):
    env, tree = _setup(tmp_path), tmp_path / "ATOM"
    (tree / ".compass-commit").unlink()
    (tree / ".gitignore").write_text("__pycache__/\n")
    git = ["git", "-C", tree, "-c", "user.name=t", "-c", "user.email=t@t"]
    for words in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "stub"]):
        subprocess.run([*git, *words], check=True)
    head = [*git, "rev-parse", "HEAD^{tree}"]
    head = subprocess.run(head, capture_output=True, text=True, check=True).stdout
    r = _run(tmp_path, env, "record.sh", tmp_path / "o", CONFIG, "check")
    check = (tmp_path / "o" / "check" / "check.txt").read_text()
    assert r.returncode == 0, check
    assert f"prefill: tree {head.strip()}, ATOM digest " in check


def test_record_sh_stops_the_warm_run_once_its_client_started(tmp_path):
    env = _setup(tmp_path, RAILS_AT_START="1")
    r = _run(tmp_path, env, "record.sh", tmp_path / "o", CONFIG, "check", timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    warm = [
        line for line in _logged(tmp_path, "client", "warm") if " warm " in f" {line}"
    ]
    assert warm[0].startswith("client warm ") and warm[1:] == [
        "warm stopped at 8 rails"
    ]
