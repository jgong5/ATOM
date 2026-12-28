# SPDX-License-Identifier: MIT
"""``scripts/compass/client.sh`` drives one client run against the server a
``compass record`` or ``compass run`` ``--out`` names, and writes its export
with ``compass.tools.parity.client_run``.

Stand-ins on ``PATH``: a ``curl`` the server's ``/health`` answers, and a
harness Python whose probes answer as one holding this tree's compass-harness,
its aiperf plugin installed when ``$HARNESS_PLUGIN`` is set, and whose aiperf
saves how it ran to ``$SEEN``, writes the export and raw records ``$SPEC``
holds, its dataset the trace files it was given, then prints ``$SPEC``'s
``log`` and exits its ``rc``. Each
breaks the step ``$BREAK`` names; ``hang`` makes aiperf write its pid to
``$SEEN`` and sleep; ``ended`` makes it write ``$SPEC``'s first raw record
as its record processors flush them, its payload stripped, and every one's
metadata as its metrics, write its pid to ``$SEEN``, sleep, and leave on
SIGINT, writing ``$SEEN.int``, with no export of its own. With ``--stop``, a stand-in compass command
serves a ``sleep``. Nothing needs a driver, a server or aiperf.
"""

import gzip
import json
import os
import runpy
import signal
import subprocess
import sys
import time
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
from test_parity_client_run import ARGUMENTS, CONFIG, PARAMETERS, raw, sse
from test_smoke_cell import _alive
from test_validate_runs import GRADED, _four, _recorded

from compass.core.carriers import EPOCH_NS
from compass.core.runfile import SERVED_MODEL_NAME
from compass.cost.records import NAME, RAW
from compass.tools.validate.__main__ import WORKLOAD, _odd_workloads
from compass.tools.validate.runs import CLIENT_RUN, grade

TREE = Path(__file__).resolve().parents[2]
SCRIPT = TREE / "scripts/compass/client.sh"
#: The clock axes a simulated server's export states.
AXES = {"records_epoch_ns": EPOCH_NS, "series_origin_s": 0}
#: compass-harness's stamp of a simulated second in aiperf's records, its
#: module run alone: importing its package installs its aiperf import hook.
TIMESOURCE = TREE / "compass_harness/compass_harness/timesource.py"
sim_ns = runpy.run_path(str(TIMESOURCE))["sim_ns"]
HARNESS = r"""
import json, os, sys, time
from pathlib import Path
a, brk = sys.argv[1:], os.environ.get("BREAK")
if "import compass_harness" in a[1]:
    tree = "/elsewhere" if brk == "elsewhere" else os.environ["PYTHONPATH"].split(":")[0]
    print(tree + "/compass_harness/x.py")
if "entry_points" in a[1] and brk == "probe":
    sys.exit("no metadata")
if "entry_points" in a[1] and (brk == "plugin" or "HARNESS_PLUGIN" in os.environ):
    print("compass_harness.plugin:Plugin")
if "profile" not in a:
    sys.exit()
if brk == "aiperf":
    sys.exit(3)
if brk == "ended":
    parts = Path(a[a.index("--artifact-dir") + 1]) / "raw_records"
    parts.mkdir(parents=True)
    spec = json.loads(Path(os.environ["SPEC"]).read_text())
    stripped = [{k: v for k, v in r.items() if k != "payload"} for r in spec["raw"]]
    for k, r in enumerate(stripped):
        r["metadata"] = r["metadata"] | {"x_request_id": f"x{k}"}
    (parts / "raw_records_p.jsonl").write_text(json.dumps(stripped[0]) + "\n")
    metrics = "".join(json.dumps({"metadata": r["metadata"]}) + "\n" for r in stripped)
    (parts.parent / "profile_export.jsonl").write_text(metrics)
    Path(os.environ["SEEN"] + ".t").write_text(str(os.getpid()))
    os.rename(os.environ["SEEN"] + ".t", os.environ["SEEN"])
    try:
        time.sleep(600)
    except KeyboardInterrupt:
        Path(os.environ["SEEN"] + ".int").write_text("")
        sys.exit(1)
if brk == "hang":
    Path(os.environ["SEEN"] + ".t").write_text(str(os.getpid()))
    os.rename(os.environ["SEEN"] + ".t", os.environ["SEEN"])
    time.sleep(600)
Path(os.environ["SEEN"]).write_text(json.dumps([a, dict(os.environ), os.getcwd()]))
spec = json.loads(Path(os.environ["SPEC"]).read_text())
art = Path(a[a.index("--artifact-dir") + 1])
art.mkdir()
(art / "profile_export_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in spec["raw"]))
dataset = {"name": "main", "type": "file", "format": "weka_trace"}
dataset |= {"random_seed": 20260707, "path": a[a.index("--input-file") + 1]}
config = spec["config"] | {"datasets": [dataset]}
export = {"input_config": config, "benchmark_id": "000000000000"}
(art / "profile_export_aiperf.json").write_text(json.dumps(export))
print(spec.get("log", ""), end="")
sys.exit(spec.get("rc", 0))
"""
#: Serves a `sleep` until SIGTERM, then writes run.json and exits.
COMMAND = """
import json, signal, subprocess, sys
from pathlib import Path
out, server = Path(sys.argv[1]), subprocess.Popen(["sleep", "600"])
def stop(*_):
    server.kill()
    (out / "run.json").write_text("{}")
    sys.exit()
signal.signal(signal.SIGTERM, stop)
(out / "s").write_text(json.dumps({"url": "http://h:1", "pid": server.pid}))
(out / "s").rename(out / "server.json")
signal.pause()
"""
GOOD = ["--traces", "1-2", "--concurrency", "3"]
#: A simulated server's server.json, its run file under the test's directory.
SIM = {"url": "http://127.0.0.1:40165", "pid": 0, "run_file": "sim/run_file.json"}


def _setup(tmp_path, server=None, ids=("a", "b"), run=None):
    bin_, out, traces = tmp_path / "bin", tmp_path / "out", tmp_path / "traces.jsonl"
    bin_.mkdir(), out.mkdir()
    (bin_ / "curl").write_text('#!/bin/sh\n[ "$BREAK" != health ]\n')
    (bin_ / "harness").write_text(f"#!{sys.executable}{HARNESS}")
    for f in bin_.iterdir():
        f.chmod(0o755)
    records = [
        raw([sse(("data", json.dumps({"id": i})))], f"t{k}") for k, i in enumerate(ids)
    ]
    (tmp_path / "spec.json").write_text(json.dumps({"config": CONFIG, "raw": records}))
    if "run_file" in (server or {}):
        # client.sh reads it: `run`, by default a run file naming no model.
        written = tmp_path / server["run_file"]
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(json.dumps(run or {}))
        server = server | {"run_file": str(written)}
    if server is not None:
        (out / "server.json").write_text(json.dumps(server))
    traces.write_text("".join(f'{{"id": "s{k}"}}\n' for k in range(4)))
    plugin = {"HARNESS_PLUGIN": "1"} if "run_file" in (server or {}) else {}
    return out, os.environ | plugin | {
        "PATH": f"{bin_}:{os.environ['PATH']}",
        "MODEL": "/m",
        "TRACES": str(traces),
        "HARNESS_PYTHON": str(bin_ / "harness"),
        "SEEN": str(tmp_path / "seen.json"),
        "SPEC": str(tmp_path / "spec.json"),
    }


def _client(*args, env):
    return subprocess.run(
        ["bash", SCRIPT, *map(str, args)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    "args, unset, refusal",
    [
        ([], None, "no OUT"),
        (["--traces", "2-1", "--concurrency", "3"], None, "--traces takes A-B"),
        (["--traces", "1-2"], None, "--traces and --concurrency are required"),
        ([*GOOD, "--duration"], None, "--duration takes whole seconds"),
        ([*GOOD, "--no-warmup"], None, "unknown argument --no-warmup"),
        (GOOD, "TRACES", "TRACES is not set"),
    ],
)
def test_bad_arguments_refuse_before_anything_runs(tmp_path, args, unset, refusal):
    out, env = _setup(tmp_path, SIM)
    done = _client(*([out] if args else []), *args, env=env | {unset or "_": ""})
    assert done.returncode == 2, done.stdout + done.stderr
    assert done.stderr.startswith(f"client: {refusal}")
    assert not (out / "client").exists()


def test_an_out_with_no_server_json_names_it(tmp_path):
    out, env = _setup(tmp_path)
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert done.stderr.startswith(f"client: server: no {out}/server.json")


@pytest.mark.parametrize("simulated", [True, False])
def test_a_run_file_makes_the_client_simulated(tmp_path, simulated):
    server = SIM if simulated else {k: SIM[k] for k in ("url", "pid")}
    out, env = _setup(tmp_path, server)
    stale = {"ATOM_COMPASS_RUN": "/stale", "ATOM_COMPASS_CLOCK_ENDPOINT": "tcp://h:1"}
    stale["AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID"] = "false"
    done = _client(out, *GOOD, env=env | stale)
    assert done.returncode == 0, done.stdout + done.stderr

    argv, aiperf_env, cwd = json.loads((tmp_path / "seen.json").read_text())
    assert (argv[:2] == ["-m", "aiperf"]) == simulated
    assert simulated or "uuid.UUID(int=0)" in argv[1]
    assert aiperf_env.get("ATOM_COMPASS_RUN") == (
        str(tmp_path / SIM["run_file"]) if simulated else None
    )
    assert "ATOM_COMPASS_CLOCK_ENDPOINT" not in aiperf_env
    # aiperf then sends each request's X-Correlation-ID as its X-Session-ID too.
    assert aiperf_env["AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID"] == "true"
    assert aiperf_env["AIPERF_DATASET_MMAP_BASE_PATH"] == cwd == str(out / "client")
    line = " ".join(argv)
    assert "--url 127.0.0.1:40165 " in line and " --concurrency 3 " in line
    assert " --export-level raw " in line
    assert "--trajectory-start-" not in line and "--warmup-" not in line
    assert sorted(os.listdir(out / "client/traces")) == ["00001.json", "00002.json"]
    assert json.loads((out / "artifacts" / NAME).read_text()) == {
        "requests": {
            "a": {"trace": "t0", "sampling": PARAMETERS},
            "b": {"trace": "t1", "sampling": PARAMETERS},
        },
        "warmup": {},
        "unnamed": [],
        "traces": ["s1", "s2"],
        "sessions": {"s1": 1, "s2": 2},
        "arguments": ARGUMENTS,
    } | (AXES if simulated else {})


@pytest.mark.parametrize(
    "server, run, sent",
    [
        (SIM, {SERVED_MODEL_NAME: "/models/dsv41"}, "/models/dsv41"),
        (SIM, {}, "/m"),
        ({k: SIM[k] for k in ("url", "pid")}, None, "/m"),
    ],
    ids=["simulated-named", "simulated", "real"],
)
def test_each_request_names_the_run_file_s_served_name_else_model_its_tokenizer_model(
    tmp_path, server, run, sent
):
    """A simulated server's run file states the name ATOM's
    --served-model-name gave its servers, which answer 400 to any other: each
    request names it, and a run whose staged model path is longer sends the
    same bytes. Without it, and against a real server, MODEL as before. The
    tokenizer is MODEL's directory either way, and the workload names neither."""
    out, env = _setup(tmp_path, server, run=run)
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr

    argv = json.loads((tmp_path / "seen.json").read_text())[0]
    assert argv[argv.index("--model") + 1] == sent
    assert argv[argv.index("--tokenizer") + 1] == env["MODEL"] == "/m"
    hashed = json.loads((out / "artifacts/workload.json").read_text())["aiperf_args"]
    assert not {"--model", "--tokenizer", sent} & set(hashed)


def test_a_simulated_server_whose_run_file_cannot_be_read_refuses(tmp_path):
    out, env = _setup(tmp_path, SIM)
    (tmp_path / SIM["run_file"]).unlink()
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "client: server: cannot read its run file, " in done.stderr
    assert not (out / "client").exists()


@pytest.mark.parametrize("deployed", [True, False])
def test_a_deploy_sh_out_names_its_prefill_instance_to_aiperf(tmp_path, deployed):
    """Behind a router that is no LP the traffic LP posts each cancel to the
    prefill instance, whose URL a deploy.sh OUT's prefill/server.json names;
    the caller's own value never reaches aiperf."""
    out, env = _setup(tmp_path, SIM)
    if deployed:
        (out / "prefill").mkdir()
        server = {"url": "http://10.0.0.5:8010", "pid": 1}
        (out / "prefill/server.json").write_text(json.dumps(server))
    stale = {"COMPASS_HARNESS_PREFILL_URL": "http://stale:1"}
    done = _client(out, *GOOD, env=env | stale)
    assert done.returncode == 0, done.stdout + done.stderr

    _, aiperf_env, _ = json.loads((tmp_path / "seen.json").read_text())
    named = aiperf_env.get("COMPASS_HARNESS_PREFILL_URL")
    assert named == ("http://10.0.0.5:8010" if deployed else None)


def test_an_out_holding_a_copy_of_a_deployments_server_json_names_its_prefill(tmp_path):
    """A caller that runs each client in an OUT of its own, a copy of deploy.sh's
    server.json there alone, still has each cancel posted to the prefill
    instance, whose server.json deploy.sh wrote beside the run file: posted to a
    router that is no LP, a cancel is answered 400 and never reaches frontend-P,
    which waits for it for ever."""
    deploy = tmp_path / "deploy"
    (deploy / "prefill").mkdir(parents=True)
    (deploy / "prefill/server.json").write_text(
        json.dumps({"url": "http://p:9", "pid": 1})
    )
    out, env = _setup(tmp_path, SIM | {"run_file": str(deploy / "run_file.json")})
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr

    _, aiperf_env, _ = json.loads((tmp_path / "seen.json").read_text())
    assert aiperf_env.get("COMPASS_HARNESS_PREFILL_URL") == "http://p:9"


@pytest.mark.parametrize("simulated", [True, False])
@pytest.mark.parametrize("order", [{}, {"send_order": "aiperf"}], ids=["", "aiperf"])
@pytest.mark.parametrize("seed", [{}, {"send_order_seed": "7"}], ids=["", "seed"])
def test_a_simulated_run_s_export_names_its_send_order_and_its_workload_not(
    tmp_path, simulated, order, seed
):
    """The order and its seed reach aiperf, whose traffic LP orders a simulated
    server's sends at one instant by them; a real run has no such order, so the
    workload a cell's runs share leaves them out."""
    server = SIM if simulated else {k: SIM[k] for k in ("url", "pid")}
    out, env = _setup(tmp_path, server)
    named = order | seed
    given = {f"COMPASS_HARNESS_{name.upper()}": value for name, value in named.items()}
    done = _client(out, *GOOD, env=env | given)
    assert done.returncode == 0, done.stdout + done.stderr

    def stated(path):
        read = json.loads((out / path).read_text())
        return {k: v for k, v in read.items() if k.startswith("send_order")}

    _, aiperf_env, _ = json.loads((tmp_path / "seen.json").read_text())
    assert given.items() <= aiperf_env.items()
    assert stated(f"artifacts/{NAME}") == (named if simulated else {})
    assert stated(WORKLOAD) == {}


@pytest.mark.parametrize("simulated", [True, False])
def test_a_simulated_run_s_export_states_its_records_epoch_and_its_series_origin(
    tmp_path, simulated
):
    """aiperf's records stamp a simulated server's clock EPOCH_NS past its 0,
    and its Prometheus series from 0: the export states both, so a reader
    aligns the two without copying the constant. A real run's records and
    series are both on the wall clock, so its export states neither."""
    server = SIM if simulated else {k: SIM[k] for k in ("url", "pid")}
    out, env = _setup(tmp_path, server)
    spec, sent = json.loads((tmp_path / "spec.json").read_text()), [12.5, 30.25]
    for record, at in zip(spec["raw"], sent):
        record["metadata"]["request_start_ns"] = sim_ns(at)
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr

    export = json.loads((out / "artifacts" / NAME).read_text())
    if not simulated:
        assert not export.keys() & AXES.keys()
        return
    assert {k: export.get(k) for k in AXES} == AXES
    with gzip.open(out / "artifacts" / (RAW + ".gz"), "rt") as f:
        stamps = [json.loads(line)["metadata"]["request_start_ns"] for line in f]
    assert [(ns - export["records_epoch_ns"]) / 1e9 for ns in stamps] == sent


def test_validate_runs_grades_a_simulated_export_stating_the_axes_as_before(tmp_path):
    *real, simulated = (_recorded(c) for c in _four(tmp_path))
    _recorded(simulated, **GRADED)
    report = grade(real, simulated)

    path = simulated / CLIENT_RUN
    path.write_text(json.dumps(json.loads(path.read_text()) | AXES))
    assert grade(real, simulated) == report


#: The nightly's client arguments and aiperf timeouts client.sh has no default for.
NIGHTLY = (
    "--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75"
    " --warmup-requests-per-lane 10 --warmup-grace-period 1800"
    " --trace-idle-gap-cap-seconds 300"
)
TIMEOUTS = {
    "AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT": "300",
    "AIPERF_HTTP_TCP_USER_TIMEOUT": "900000",
    "AIPERF_DATASET_CONFIGURATION_TIMEOUT": "1800",
    "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT": "1800",
}


@pytest.mark.parametrize(
    "seed", ["", " --random-seed 42", " --random-seed=42", "\n--random-seed 42"]
)
def test_extra_arguments_follow_the_clients_own_and_their_seed_replaces_its(
    tmp_path, seed
):
    out, env = _setup(tmp_path, SIM)
    extra = {"AIPERF_EXTRA_ARGS": NIGHTLY + seed}
    done = _client(out, *GOOD, env=env | TIMEOUTS | extra)
    assert done.returncode == 0, done.stdout + done.stderr

    argv, aiperf_env, _ = json.loads((tmp_path / "seen.json").read_text())
    assert argv[-len((NIGHTLY + seed).split()) :] == (NIGHTLY + seed).split()
    line = " ".join(argv)
    assert line.count("--random-seed") == 1
    assert ("--random-seed 20260707" in line) == (not seed)
    assert aiperf_env.items() >= TIMEOUTS.items()


def test_a_failed_export_names_its_step(tmp_path):
    out, env = _setup(tmp_path, SIM, ids=("a", "a"))
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "two requests got response id a" in done.stderr
    assert done.stderr.splitlines()[-1].startswith("client: export: ")
    assert not (out / "artifacts" / NAME).exists()


#: aiperf's console from a c=1 record on node 18 that failed the scenario's
#: coverage check, its exit errors panel cut to the lines read here.
COVERAGE = """\
04:52:16.360 ERROR    Profiling metric coverage below the required 95.0% for phase \
'profiling': TTFT=87.5%, inter-token latency=93.0% over the configured 1800.0s \
duration. Neither latency signal extended into the final 90.0s before the nominal \
profiling end; check inference server logs for a stalled or unavailable server. \
(records_manager.py:1834)
╭─ AIPerf System Exit Errors ──────────────────────────────────────────────────╮
│ • Service: records_manager                                                   │
│    Operation: profile_results_validation                                     │
│    Error: ProfileMetricCoverageError                                         │
│    Reason: Profiling metric coverage below the required 95.0% for phase      │
╰──────────────────────────────────────────────────────────────────────────────╯
"""
#: Another exit error's entry, as aiperf printed it on node 18.
NO_RESULTS = """\
│ • Service: system_controller                                                 │
│    Operation: export_results                                                 │
│    Error: Unknown                                                            │
│    Reason: No profile results to export. A required service likely failed    │
"""


def test_aiperfs_coverage_check_alone_fails_no_client_run(tmp_path):
    out, env = _setup(tmp_path, SIM)
    spec = json.loads((tmp_path / "spec.json").read_text())
    spec |= {"log": COVERAGE, "rc": 1}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (out / "artifacts" / NAME).exists()
    assert (
        "client: aiperf failed its coverage check alone: Profiling metric coverage "
        "below the required 95.0% for phase 'profiling': TTFT=87.5%, inter-token "
        "latency=93.0% over the configured 1800.0s duration"
    ) in done.stdout.splitlines()


@pytest.mark.parametrize(
    "log, rc",
    [
        (COVERAGE.replace("╰", NO_RESULTS + "╰", 1), 1),
        (COVERAGE, 2),
        (COVERAGE.replace("ProfileMetricCoverageError", "Unknown"), 1),
        ("", 1),
    ],
    ids=["another error beside it", "another exit status", "another error", "none"],
)
def test_any_other_aiperf_failure_fails_the_client_run(tmp_path, log, rc):
    out, env = _setup(tmp_path, SIM)
    spec = json.loads((tmp_path / "spec.json").read_text())
    spec |= {"log": log, "rc": rc}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    last = done.stderr.splitlines()[-1]
    assert fnmatchcase(last, f"client: aiperf: exited {rc}; see */client/aiperf.log")
    assert not (out / "artifacts" / NAME).exists()


def test_stop_stops_the_command_once_the_export_is_written(tmp_path):
    out, env = _setup(tmp_path)
    (tmp_path / "compass_command.py").write_text(COMMAND)
    command = subprocess.Popen([sys.executable, tmp_path / "compass_command.py", out])
    while not (out / "server.json").exists():
        assert command.poll() is None
        time.sleep(0.1)
    done = _client(out, *GOOD, "--stop", env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert command.wait(timeout=10) == 0
    assert (out / "run.json").exists() and (out / "artifacts" / NAME).exists()


def test_a_failed_aiperf_still_stops_the_command_and_names_its_own_failure(tmp_path):
    out, env = _setup(tmp_path)
    env["BREAK"] = "aiperf"
    (tmp_path / "compass_command.py").write_text(COMMAND)
    command = subprocess.Popen([sys.executable, tmp_path / "compass_command.py", out])
    while not (out / "server.json").exists():
        assert command.poll() is None
        time.sleep(0.1)
    done = _client(out, *GOOD, "--stop", env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    last = done.stderr.splitlines()[-1]
    assert fnmatchcase(last, "client: aiperf: exited 3; see */client/aiperf.log")
    assert command.wait(timeout=10) == 0 and (out / "run.json").exists()


@pytest.mark.parametrize("writes_run", [True, False])
def test_stop_sets_the_exports_server_stopped_only_once_the_command_wrote_its_run(
    tmp_path, writes_run
):
    out, env = _setup(tmp_path)
    no_run = COMMAND.replace('(out / "run.json").write_text("{}")', "pass")
    (tmp_path / "compass_command.py").write_text(COMMAND if writes_run else no_run)
    command = subprocess.Popen([sys.executable, tmp_path / "compass_command.py", out])
    while not (out / "server.json").exists():
        assert command.poll() is None
        time.sleep(0.1)
    done = _client(out, *GOOD, "--stop", env=env)
    assert command.wait(timeout=10) == 0
    assert done.returncode == (0 if writes_run else 1), done.stdout + done.stderr
    export = json.loads((out / "artifacts" / NAME).read_text())
    assert export.get("server_stopped") is (True if writes_run else None)


#: The step `$BREAK` breaks, and the refusal it gets.
REFUSALS = {
    "health": "server: http://h:1/health does not answer",
    "server.json": "server: */server.json names no url and pid",
    "probe": "harness: * cannot list aiperf's plugins",
    "plugin": "harness: the server is real, and * has compass-harness installed",
    "elsewhere": "harness: compass_harness resolved to /elsewhere/*",
    "client": "out: */client exists; one client run per server --out",
    "traces": "traces: * holds 2 of traces 2 to 9",
    "unreadable": "traces: cannot read */none",
    "aiperf": "aiperf: exited 3; see */client/aiperf.log",
}
#: The server's parent's last argument, and the refusal `--stop` gets.
STOP_REFUSALS = {
    "sh": "stop: process *, the server's parent, is no compass command",
    "compass": "stop: the command left without writing */run.json",
}


@pytest.mark.parametrize("step", REFUSALS)
def test_each_refusal_exits_1_naming_its_step(tmp_path, step):
    out, env = _setup(tmp_path, {"url": "http://h:1", "pid": 0})
    args, env["BREAK"] = [*GOOD], step
    if step == "server.json":
        (out / step).write_text("{}")
    if step == "client":
        (out / step).mkdir()
    if step == "traces":
        args[1] = "2-9"
    if step == "unreadable":
        env["TRACES"] = str(tmp_path / "none")
    done = _client(out, *args, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    last = done.stderr.splitlines()[-1]
    assert fnmatchcase(last, "client: " + REFUSALS[step]), done.stderr


def test_a_simulated_server_refuses_a_harness_python_without_the_plugin(tmp_path):
    """compass_harness imports from PYTHONPATH alone; without its installed
    plugin aiperf runs unpaced and the simulated server waits at time 0."""
    out, env = _setup(tmp_path, SIM)
    del env["HARNESS_PLUGIN"]
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    last = done.stderr.splitlines()[-1]
    assert fnmatchcase(last, "client: harness: the server is simulated, and *")
    assert last.endswith(" has no compass-harness installed"), done.stderr
    assert not (out / "client").exists() and not (tmp_path / "seen.json").exists()


@pytest.mark.parametrize("parent", STOP_REFUSALS)
def test_stop_refuses_a_parent_that_is_no_compass_command_or_writes_no_run(
    tmp_path, parent
):
    """The server is a shell's `sleep`; the shell's cmdline ends in `parent`,
    and SIGTERM ends it without a run.json."""
    out, env = _setup(tmp_path)
    shell = ["sh", "-c", "sleep 600 & echo $!; wait", parent]
    with subprocess.Popen(shell, stdout=subprocess.PIPE, start_new_session=True) as sh:
        server = {"url": "http://h:1", "pid": int(sh.stdout.readline())}
        (out / "server.json").write_text(json.dumps(server))
        try:
            done = _client(out, *GOOD, "--stop", env=env)
        finally:
            os.killpg(sh.pid, signal.SIGKILL)
    assert done.returncode == 1, done.stdout + done.stderr
    last = done.stderr.splitlines()[-1]
    assert fnmatchcase(last, "client: " + STOP_REFUSALS[parent]), done.stderr


#: An API server that says it is ready and leaves, and any other Python as is.
PYTHON3 = f"""#!/bin/sh
[ "$2" = atom.entrypoints.openai.api_server ] && echo "Uvicorn running" && exit
exec {sys.executable} "$@"
"""


@pytest.mark.parametrize("extra", ["", NIGHTLY])
def test_its_workload_is_the_one_cctraces_sim_writes_for_the_same_cell(tmp_path, extra):
    out, env = _setup(tmp_path, SIM)
    env["AIPERF_EXTRA_ARGS"] = extra
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    argv = json.loads((tmp_path / "seen.json").read_text())[0]
    workload = json.loads((out / "artifacts" / "workload.json").read_text())
    assert workload["aiperf_args"] == argv[argv.index("raw") + 1 :]

    # cctraces_sim.sh hashes the workload into run.json before its server starts.
    (tmp_path / "bin" / "python3").write_text(PYTHON3)
    (tmp_path / "bin" / "python3").chmod(0o755)
    (tmp_path / "run_file.json").write_text("{}")
    cell = {"FIRST_SESSION": "1", "SESSIONS": "2", "CONCURRENCY": "3", "WAIT_S": "5"}
    subprocess.run(
        ["bash", TREE / "scripts/compass/cctraces_sim.sh", "run_file.json", "cell"],
        cwd=tmp_path,
        env=env | cell,
        capture_output=True,
        timeout=120,
        check=False,
    )
    run = json.loads((tmp_path / "cell" / "run.json").read_text())
    assert workload == run["workload"]


#: A real server's server.json: no run file.
REAL = {k: SIM[k] for k in ("url", "pid")}
AGENTX = ["--agentx", "--concurrency", "3"]
RECIPE = ["--recipe", "--concurrency", "3"]


@pytest.mark.parametrize("agentx", [True, False], ids=["agentx", "base"])
@pytest.mark.parametrize("server", [SIM, REAL], ids=["simulated", "real"])
def test_only_agentx_against_a_real_server_leaves_aiperfs_scrape_on(
    tmp_path, agentx, server
):
    """aiperf scrapes the server's /metrics unless given --no-server-metrics.
    --agentx gives it a simulated server's client alone, whose compass-harness
    refuses the scrape, and out of the hashed arguments; base mode gives it
    both clients, in them, as its graded runs recorded."""
    out, env = _setup(tmp_path, server)
    done = _client(out, *(AGENTX if agentx else GOOD), env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    argv = json.loads((tmp_path / "seen.json").read_text())[0]
    scraped = agentx and server is REAL
    assert argv.count("--no-server-metrics") == (0 if scraped else 1)
    hashed = json.loads((out / "artifacts/workload.json").read_text())["aiperf_args"]
    assert ("--no-server-metrics" in hashed) is not agentx


def test_a_real_and_a_simulated_agentx_run_write_one_workload(tmp_path):
    """The cell grader refuses a cell whose runs ran different workloads; a
    real and a simulated --agentx run differ only in aiperf's scrape, which
    changes what it writes, not what it sends."""
    cell, runs = tmp_path / "cell", {"real1": REAL, "step_linear": SIM}
    cell.mkdir()
    for name, server in runs.items():
        (tmp_path / name).mkdir()
        out, env = _setup(tmp_path / name, server)
        done = _client(out, *AGENTX, env=env)
        assert done.returncode == 0, done.stdout + done.stderr
        (cell / name).symlink_to(out)
    # A run's run.json names no workload; client.sh's workload.json states it.
    assert _odd_workloads(cell, {n: {} for n in runs}) == {}
    real, simulated = ((cell / n / WORKLOAD).read_text() for n in runs)
    assert real == simulated


def test_both_clients_strip_payloads_and_gzip_the_raw_records_once_exported(tmp_path):
    out, env = _setup(tmp_path, SIM)
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    seen = [json.loads((tmp_path / "seen.json").read_text())[1]]
    (tmp_path / "bin" / "python3").write_text(PYTHON3)
    (tmp_path / "bin" / "python3").chmod(0o755)
    (tmp_path / "run_file.json").write_text("{}")
    cell = {"FIRST_SESSION": "1", "SESSIONS": "2", "CONCURRENCY": "3", "WAIT_S": "5"}
    done = subprocess.run(
        ["bash", TREE / "scripts/compass/cctraces_sim.sh", "run_file.json", "cell"],
        cwd=tmp_path,
        env=env | cell,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    seen.append(json.loads((tmp_path / "seen.json").read_text())[1])

    spec = json.loads((tmp_path / "spec.json").read_text())
    for aiperf_env, art in zip(seen, (out / "artifacts", tmp_path / "cell/artifacts")):
        assert aiperf_env["AIPERF_RECORD_STRIP_PAYLOAD_BYTES"] == "true"
        assert (art / NAME).exists(), done.stdout + done.stderr
        assert not (art / RAW).exists()
        with gzip.open(art / (RAW + ".gz"), "rt") as f:
            assert [json.loads(line) for line in f] == spec["raw"]


def test_sigterm_during_aiperf_leaves_it_not_running(tmp_path):
    out, env = _setup(tmp_path, SIM)
    seen = tmp_path / "seen.json"
    p = subprocess.Popen(
        ["bash", SCRIPT, out, *GOOD],
        cwd="/",
        env=env | {"BREAK": "hang"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 60
        while not seen.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        p.terminate()
        _, err = p.communicate(timeout=60)
    finally:
        p.kill()
    pid = int(seen.read_text())
    alive = _alive(pid)
    alive and os.kill(pid, signal.SIGKILL)
    assert p.returncode == -signal.SIGTERM, err
    assert not alive


#: How long a stand-in may take to start or leave, a bound on a hang alone.
HUNG_S = 600


@pytest.mark.parametrize(
    "sigint", [signal.default_int_handler, signal.SIG_IGN], ids=["default", "ignored"]
)
def test_sigterm_during_aiperf_stops_it_gracefully_and_exports_what_it_recorded(
    tmp_path, sigint
):
    """aiperf's SIGINT stops it sending and writes what it has, also when
    client.sh inherits SIGINT ignored, as a shell's background job does; ended
    before its export, it leaves only the raw records its record processors
    flushed, whose requests the export still names, with no traces, arguments,
    or request parameters, which aiperf's export alone states. A request whose
    raw record it still buffered, in its metrics alone, is listed unnamed."""
    out, env = _setup(tmp_path, SIM)
    seen = tmp_path / "seen.json"
    # client.sh inherits SIGINT ignored, or at its default, whatever this
    # process's own is; a handler is not inherited.
    own = signal.signal(signal.SIGINT, sigint)
    try:
        p = subprocess.Popen(
            ["bash", SCRIPT, out, *GOOD],
            cwd="/",
            env=env | {"BREAK": "ended", "WAIT_S": "120"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    finally:
        signal.signal(signal.SIGINT, own)
    try:
        # SIGTERM once aiperf runs, however long client.sh takes to start it.
        deadline = time.monotonic() + HUNG_S
        while not seen.exists() and p.poll() is None:
            assert time.monotonic() < deadline, "aiperf never started"
            time.sleep(0.1)
        assert p.poll() is None, p.communicate()
        p.terminate()
        _, err = p.communicate(timeout=HUNG_S)
    finally:
        p.kill()
    assert p.returncode == -signal.SIGTERM, err
    assert (tmp_path / "seen.json.int").exists(), err
    assert not _alive(int(seen.read_text()))
    assert json.loads((out / "artifacts" / NAME).read_text()) == AXES | {
        "requests": {"a": {"trace": "t0", "sampling": None}},
        "warmup": {},
        "unnamed": [{"x_request_id": "x1", "phase": "profiling", "trace": "t1"}],
    }


@pytest.mark.parametrize("written", [True, False])
def test_after_names_an_earlier_client_run_by_its_path_from_out_once_it_exported(
    tmp_path, written
):
    out, env = _setup(tmp_path, SIM)
    earlier = tmp_path / "railwarm"
    (earlier / "artifacts").mkdir(parents=True)
    if written:
        (earlier / "artifacts" / NAME).write_text("{}")
    done = _client(out, *GOOD, "--after", earlier, env=env)

    if not written:
        assert done.returncode == 2, done.stdout + done.stderr
        assert done.stderr.startswith("client: --after takes the OUT of an earlier")
        assert not (out / "client").exists()
        return
    assert done.returncode == 0, done.stdout + done.stderr
    export = json.loads((out / "artifacts" / NAME).read_text())
    assert export["after"] == ["../railwarm"] and set(export["requests"]) == {"a", "b"}


#: The variable an arm sets for the Dynamo session header, as ATOM's DP
#: submissions to InferenceX set it, and the header aiperf then sends.
DYNAMO, HEADER = (
    "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID",
    "X-Dynamo-Session-ID",
)


@pytest.mark.parametrize(
    "mode, value",
    [(AGENTX, v) for v in ("1", "true", "Yes", "0", "false", None)]
    + [(mode, v) for mode in (GOOD, RECIPE) for v in ("1", None)],
)
@pytest.mark.parametrize("server", [SIM, REAL], ids=["simulated", "real"])
def test_an_arm_s_dynamo_header_replaces_the_mode_s_and_the_workload_names_it(
    tmp_path, mode, value, server
):
    out, env = _setup(tmp_path, server)
    env.pop(DYNAMO, None)
    done = _client(out, *mode, env=env | ({} if value is None else {DYNAMO: value}))
    assert done.returncode == 0, done.stdout + done.stderr

    aiperf_env = json.loads((tmp_path / "seen.json").read_text())[1]
    dynamo = value in ("1", "true", "Yes")
    assert aiperf_env.get(DYNAMO) == value
    header = HEADER if dynamo else "X-Session-Affinity" if mode is AGENTX else None
    on = {
        name: aiperf_env[f"AIPERF_HTTP_X_SESSION_{name}_FROM_CORRELATION_ID"]
        for name in ("ID", "AFFINITY")
    }
    assert on == {
        "ID": "true" if header is None else "false",
        "AFFINITY": "true" if header == "X-Session-Affinity" else "false",
    }
    workload = json.loads((out / "artifacts/workload.json").read_text())
    assert workload.get("session_header") == header


def test_a_cell_whose_runs_sent_different_session_headers_names_the_field(tmp_path):
    cell, runs = tmp_path / "cell", {"real1": REAL, "step_linear": SIM}
    cell.mkdir()
    for name, server in runs.items():
        (tmp_path / name).mkdir()
        out, env = _setup(tmp_path / name, server)
        env = {k: v for k, v in env.items() if k != DYNAMO}
        done = _client(
            out, *AGENTX, env=env | ({DYNAMO: "1"} if server is REAL else {})
        )
        assert done.returncode == 0, done.stdout + done.stderr
        (cell / name).symlink_to(out)
    odd = _odd_workloads(cell, {n: {} for n in runs})
    headers = {"real1": HEADER, "step_linear": "X-Session-Affinity"}
    assert odd == {"session_header": headers}


@pytest.mark.parametrize("value", ["1", None])
def test_cctraces_sim_sends_the_arm_s_dynamo_header_as_client_sh_does(tmp_path, value):
    out, env = _setup(tmp_path, SIM)
    env = {k: v for k, v in env.items() if k != DYNAMO} | (
        {DYNAMO: value} if value else {}
    )
    done = _client(out, *GOOD, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    seen = [json.loads((tmp_path / "seen.json").read_text())[1]]
    workload = json.loads((out / "artifacts" / "workload.json").read_text())

    (tmp_path / "bin" / "python3").write_text(PYTHON3)
    (tmp_path / "bin" / "python3").chmod(0o755)
    (tmp_path / "run_file.json").write_text("{}")
    cell = {"FIRST_SESSION": "1", "SESSIONS": "2", "CONCURRENCY": "3", "WAIT_S": "5"}
    # About 9 s alone; a CPU gate beside another has taken over 120 s.
    subprocess.run(
        ["bash", TREE / "scripts/compass/cctraces_sim.sh", "run_file.json", "cell"],
        cwd=tmp_path,
        env=env | cell,
        capture_output=True,
        timeout=600,
        check=False,
    )
    seen.append(json.loads((tmp_path / "seen.json").read_text())[1])
    run = json.loads((tmp_path / "cell" / "run.json").read_text())
    assert workload == run["workload"]
    assert workload.get("session_header") == (HEADER if value else None)
    # cctraces_sim.sh adds no X-Session-ID to a single server's requests.
    session = [e.get("AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID") for e in seen]
    assert session == (["false", "false"] if value else ["true", None])
