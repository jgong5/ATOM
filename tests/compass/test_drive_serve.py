# SPDX-License-Identifier: MIT
"""The server driver's lifecycle, against a planted server command that records
its arguments, starts a child and answers ``/health``; the GPU checks run with
`test_drive_gpu.py`'s planted ``rocm-smi``, ``rocminfo`` and ``preflight.sh``,
in this process and in a driver's own. A refusal test's planted server exits
at once, so a refusal that regresses fails the test rather than hanging it.
"""

import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext, suppress
from pathlib import Path

import psutil
import pytest
from test_drive_gpu import FREE, LISTING, MI355X_HW, _kfd, _plant
from test_launcher_held_ports import HELD, _squat
from test_spec_vendor import nvidia

from compass.cost import node
from compass.cost.memory.check import recorded
from compass.cost.node import GpuRefusal
from compass.cost.records import LOG_FILE, READY_FILE, RUN_FILE, RUN_JSON, STEPS
from compass.engines.atom.drive import gpu as drive_gpu
from compass.engines.atom.drive import serve
from compass.engines.atom.run import ENV, SUMMARY_FILE
from compass.pricing.step.step_labels import CLOCK

TREE = Path(__file__).resolve().parents[2]
PLANTED = """\
import http.server, json, os, resource, subprocess, sys, time
d = os.environ["PLANTED_DIR"]
when, _, rc = os.environ.get("PLANTED_EXIT", "never:0").partition(":")
argv, keep = sys.argv[1:], ("HIP_VISIBLE_DEVICES", "PYTHONPATH", "ATOM_COMPASS_RUN")
keep += ("ATOM_COMPASS_PARITY_RECORD",)
with open(d + "/argv.json", "w") as f:
    nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    json.dump({"argv": argv, "env": {k: os.environ.get(k) for k in keep}, "nofile": nofile}, f)
if os.environ.get("PLANTED_ENGINE", "1") == "1":
    record = os.environ["ATOM_COMPASS_PARITY_RECORD"]
    os.makedirs(record)
    open(record + "/dp0.engine.json", "w").close()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
with open(d + "/child", "w") as f:
    f.write(str(child.pid))
print("planted server up", flush=True)
for used in filter(None, os.environ.get("PLANTED_CACHE", "").split(":")):
    os.makedirs(used)
    print(f"Using cache directory: {used} for vLLM's torch.compile", flush=True)
if when == "early":
    sys.exit(int(rc))
time.sleep(float(os.environ.get("PLANTED_DELAY", "0")))

class Health(http.server.BaseHTTPRequestHandler):
    answered = False

    def do_GET(self):
        open(d + "/answered", "w").close()
        self.send_response(200)
        self.end_headers()
        Health.answered = True

port = int(argv[argv.index("--server-port") + 1])
server = http.server.HTTPServer(("127.0.0.1", port), Health)
server.timeout = 60
server.handle_timeout = lambda: sys.exit("no GET in 60 s")
# Another process may connect first, and ask for nothing.
while not Health.answered:
    server.handle_request()
if when == "late":
    sys.exit(int(rc))
server.serve_forever()
"""
#: Starts `serve` on GPU 7 in a process of its own: the planted server, the
#: directory, then ATOM's arguments. The fixture's planted `preflight.sh` comes
#: in `PLANTED_PREFLIGHT`, since the real one's census reads this host's load.
DRIVE = """\
import os, sys
from compass.engines.atom.drive import gpu, serve
serve.SERVER = (sys.executable, sys.argv[1])
serve.identity = lambda *args: {"identity": "planted"}
serve.KFD = serve.Path(sys.argv[2], "kfd")
gpu.PREFLIGHT = serve.Path(os.environ["PLANTED_PREFLIGHT"])
serve.serve(sys.argv[3:], sys.argv[2], (7,))
"""
ARGS = ["--model", "m", "-tp", "2", "--kv-transfer-config", '{"kv_role": "x"}']
ARGS += ["--disagg-constrained"]


@pytest.fixture
def planted(tmp_path, monkeypatch):
    """The planted server, `rocm-smi` and `rocminfo`, and an `identity` that
    records what it is called with and whether the server's child, in its
    process group, still runs."""
    _plant(tmp_path, monkeypatch, FREE)
    monkeypatch.setenv("PLANTED_PREFLIGHT", str(drive_gpu.PREFLIGHT))
    (tmp_path / "planted.py").write_text(PLANTED)
    monkeypatch.setattr(serve, "SERVER", (sys.executable, str(tmp_path / "planted.py")))
    monkeypatch.setenv("PLANTED_DIR", str(tmp_path))
    # Not this node's KFD, which another process may join during a stop.
    monkeypatch.setattr(node, "KFD", tmp_path / "kfd")

    def identity(*args):
        child = (tmp_path / "child").read_text()
        return {"args": [str(a) for a in args], "group running": _running(child)}

    monkeypatch.setattr(serve, "identity", identity)
    return tmp_path


def _running(pid) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):  # reaped before or mid-read
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _seen(planted: Path) -> dict:
    return json.loads((planted / "argv.json").read_text())


#: How long `_ready` waits for a driver's ready file: well past the longest a
#: start has taken on a loaded host, where each process that imports torch, the
#: driver and a planted server that reads ATOM's envs among them, can wait
#: seconds on a run queue.
READY_S = 300


def _ready(out: Path, driver) -> dict:
    """The ready file, once the driver in `driver` has written it. Fail if the
    driver exits first, or after `READY_S`, once it and every process under it
    are killed."""
    deadline = time.monotonic() + READY_S
    while not (out / READY_FILE).exists():
        assert driver.poll() is None, (out / LOG_FILE).read_text()[-4000:]
        if time.monotonic() > deadline:
            top = psutil.Process(driver.pid)
            for proc in [top, *top.children(recursive=True)]:
                with suppress(psutil.NoSuchProcess):
                    proc.kill()
            driver.wait()
            pytest.fail(f"no {READY_FILE} after {READY_S} s")
        time.sleep(0.05)
    return json.loads((out / READY_FILE).read_text())


def _on_this_hosts_clocks(pair) -> bool:
    """Does `pair`, wall and monotonic nanoseconds read together, place wall
    time on the monotonic clock as this host does, to 1 ms?"""
    wall, monotonic = pair
    return abs(wall - monotonic - (time.time_ns() - time.monotonic_ns())) < 1_000_000


def test_a_server_runs_atom_arguments_verbatim_on_its_gpus_between_the_checks(
    planted, monkeypatch
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    monkeypatch.setenv(ENV, "a run file the environment names")
    out = planted / "out"
    serve.serve(ARGS, out, (6, 7))
    seen = _seen(planted)
    argv = seen["argv"]
    assert argv[: 2 + len(ARGS)] == [*serve.KEEP_ALIVE, *ARGS]
    assigned = dict(zip(argv[2 + len(ARGS) :: 2], argv[3 + len(ARGS) :: 2]))
    assert assigned.keys() == {"--host", "--server-port", "--port"}
    assert assigned["--server-port"] != assigned["--port"]
    assert seen["env"] == {
        "HIP_VISIBLE_DEVICES": "6,7",
        "PYTHONPATH": seen["env"]["PYTHONPATH"],
        "ATOM_COMPASS_RUN": None,
        "ATOM_COMPASS_PARITY_RECORD": str(out / STEPS),
    }
    assert seen["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(serve.TREE)
    assert (out / "gpu_before.txt").exists() and (out / "gpu_after.txt").exists()
    ready = json.loads((out / READY_FILE).read_text())
    assert ready.pop("pid") > 0
    assert _on_this_hosts_clocks(ready.pop(CLOCK))
    assert ready == {"url": f"http://127.0.0.1:{assigned['--server-port']}"}
    assert "planted server up" in (out / LOG_FILE).read_text()
    engine = out / STEPS / "dp0.engine.json"
    assert json.loads((out / RUN_JSON).read_text()) == {
        "args": [str(engine), "m", str(sys.argv), "(6, 7)"],
        "group running": False,
    }


def test_the_stop_removes_the_compiled_graph_cache_directory_its_ranks_used(
    planted, monkeypatch
):
    root = planted / "home/.cache/atom"
    monkeypatch.setattr(serve, "CACHE_ROOT", str(root))
    mine = root / "torch_compile_cache/0123456789"
    other = root / "torch_compile_cache/9876543210"
    other.mkdir(parents=True)
    configured = planted / "configured/rank_0/backbone"
    used = [mine / "rank_0/backbone", mine / "rank_1/backbone", configured]
    monkeypatch.setenv("PLANTED_CACHE", ":".join(map(str, used)))
    monkeypatch.setenv("PLANTED_EXIT", "late:0")

    serve.serve(ARGS, planted / "out", (7,))

    assert not mine.exists()
    assert other.exists() and configured.exists()


#: Four runners of a DP2 TP2 engine, forked once ATOM's logger is set up under
#: this process's environment, each logging through it what the readers of an
#: engine's log read: its ranks, a compiled-graph directory it used under
#: `RUNNERS_CACHE`, its warmup and its Memory budget line, at non_torch
#: 10.<dp><tp> GB. Writes the environment's ATOM_LOG_MORE to `RUNNERS_SEEN`.
RUNNERS = """\
import os
from atom.utils import logger
with open(os.environ["RUNNERS_SEEN"], "w") as f:
    f.write(os.environ.get("ATOM_LOG_MORE", "unset"))
cache = os.path.join(os.environ["RUNNERS_CACHE"], "torch_compile_cache")
for dp, tp in ((0, 0), (0, 1), (1, 0), (1, 1)):
    if os.fork() == 0:
        used = os.path.join(cache, f"dp{dp}tp{tp}", "rank_0", "backbone")
        os.makedirs(used)
        logger.info("ModelRunner rank=%d, dp_rank_local=%d, pp_rank=0", tp, dp)
        logger.info("Using cache directory: %s for vLLM's torch.compile", used)
        logger.info("Model Runner%d/2: warmup_model 2.2 seconds with 1 reqs 64 tokens", tp)
        logger.info("Memory budget: peak_torch=3.87GB, non_torch=10.%d%dGB", dp, tp)
        os._exit(0)
for _ in range(4):
    os.wait()
"""


def runners_logged(log: Path, cache: Path) -> None:
    """Assert `log` was written as `RUNNERS` writes it under ATOM_LOG_MORE:
    `memory.check` reads each DP rank's TP lines in TP order, and the stop
    removed every directory the runners used."""
    for dp in (0, 1):
        runs, _ = recorded(log, 2, tp=2, dp=dp)
        read = [r.by_name()["non_torch"].nbytes for r in runs]
        assert read == [round(float(f"10.{dp}{tp}") * (1 << 30)) for tp in (0, 1)]
    assert not any((cache / "torch_compile_cache").iterdir())


@pytest.mark.parametrize(
    "widths, seen",
    [
        (["-dp", "2", "-tp", "2"], "1"),
        (["--data_parallel_size=2", "--tensor-parallel-size", "2"], "1"),
        (["-tp", "2"], "unset"),
        (["-dp", "2"], "unset"),
        (["-dp", "2", "-tp", "2", "--enable_dp_attention"], "unset"),
    ],
)
def test_a_server_at_dp_and_tp_above_1_logs_each_line_s_process(
    planted, monkeypatch, widths, seen
):
    (planted / "planted.py").write_text(RUNNERS + PLANTED)
    monkeypatch.delenv("ATOM_LOG_MORE", raising=False)
    monkeypatch.setenv("RUNNERS_SEEN", str(planted / "seen"))
    monkeypatch.setenv("RUNNERS_CACHE", str(planted / "cache"))
    monkeypatch.setattr(serve, "CACHE_ROOT", str(planted / "cache"))
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    out = planted / "out"

    serve.serve(["--model", "m", *widths], out, (7,))

    assert (planted / "seen").read_text() == seen
    if seen == "1":
        runners_logged(out / LOG_FILE, planted / "cache")


#: The stop's cache removal in a process of its own: what it imports, then,
#: after it, the root ATOM's backends module derives its cache directories from.
DROP_ALONE = """\
import sys
from compass.engines.atom.drive import serve
loaded = set(sys.modules)
serve.drop_compiled(sys.argv[1])
assert set(sys.modules) == loaded, sorted(set(sys.modules) - loaded)
from atom.utils.backends import VLLM_CACHE_ROOT
assert serve.CACHE_ROOT == VLLM_CACHE_ROOT, (serve.CACHE_ROOT, VLLM_CACHE_ROOT)
"""


def test_the_stop_imports_no_module_and_removes_under_atom_s_cache_root(tmp_path):
    """No import, so no HIP context in the calling process, which
    `HIP_VISIBLE_DEVICES` does not narrow and the other side's GPU check sees."""
    used = tmp_path / ".cache/atom/torch_compile_cache/0123456789/rank_0/backbone"
    used.mkdir(parents=True)
    log = tmp_path / LOG_FILE
    log.write_text(f"Using cache directory: {used} for vLLM's torch.compile\n")
    env = dict(os.environ, PYTHONPATH=str(TREE), HOME=str(tmp_path))
    drop = [sys.executable, "-c", DROP_ALONE, str(log)]
    done = subprocess.run(
        drop, env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr[-4000:]
    assert not used.parents[1].exists()


def test_a_simulated_server_gets_its_run_file_and_clock_and_no_gpu_check(
    planted, monkeypatch
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    monkeypatch.setenv(ENV, "a run file the environment names")
    out = planted / "out"
    serve.serve(ARGS, out, run={"bound_s": 1.0})
    seen, run_file = _seen(planted), out / RUN_FILE
    argv = seen["argv"]
    assigned = dict(zip(argv[2 + len(ARGS) :: 2], argv[3 + len(ARGS) :: 2]))
    assert assigned.keys() == {"--host", "--server-port", "--port", "--compass-run"}
    assert assigned["--compass-run"] == str(run_file)
    run = json.loads(run_file.read_text())
    clock_port = run["clock_endpoint"].rsplit(":", 1)[1]
    assert len({assigned["--server-port"], assigned["--port"], clock_port}) == 3
    assert run == {
        "bound_s": 1.0,
        "out_dir": str(out),
        "clock_endpoint": f"tcp://127.0.0.1:{clock_port}",
    }
    assert seen["env"]["ATOM_COMPASS_RUN"] is None
    assert seen["env"]["HIP_VISIBLE_DEVICES"] == os.environ.get("HIP_VISIBLE_DEVICES")
    assert not (out / "gpu_before.txt").exists()
    ready = json.loads((out / READY_FILE).read_text())
    assert ready.pop("pid") > 0
    assert _on_this_hosts_clocks(ready.pop(CLOCK))
    assert ready == {
        "url": f"http://127.0.0.1:{assigned['--server-port']}",
        "clock_endpoint": run["clock_endpoint"],
        "run_file": str(run_file),
    }
    assert json.loads((out / RUN_JSON).read_text())["args"][3] == "()"


#: In `serve.ON_ARCH`'s place: records the arch, then runs the planted server.
ARCH_SEEN = (
    "-c",
    (
        "import os, runpy, sys; "
        "open(os.environ['PLANTED_DIR'] + '/arch', 'w').write(sys.argv[1]); "
        "sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    ),
)


@pytest.mark.parametrize(
    "machine, stated, arch",
    [
        (
            json.loads((TREE / "tests/compass/machines/mi308x-node1.json").read_text()),
            {},
            "gfx942",
        ),
        (nvidia(), {"build_arch": "gfx942"}, "gfx942"),
    ],
    ids=["amd", "h100"],
)
def test_a_simulated_server_starts_at_the_arch_atom_builds_its_model_at(
    planted, monkeypatch, machine, stated, arch
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    monkeypatch.setattr(serve, "ON_ARCH", ARCH_SEEN)
    serve.serve(
        ARGS, planted / "out", run={"bound_s": 1.0, "machine": machine} | stated
    )

    assert (planted / "arch").read_text() == arch
    assert _seen(planted)["argv"][: 2 + len(ARGS)] == [*serve.KEEP_ALIVE, *ARGS]


def test_the_server_starts_with_its_open_file_soft_limit_raised(planted, monkeypatch):
    """A simulated client run opens a second connection for each request it
    cancels while the request's own is open: at c=512, about 1,500 at the grace
    deadline, past the usual soft 1024, where the server's accept failed."""
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(1024, hard), hard))
    try:
        serve.serve(ARGS, planted / "out", run={"bound_s": 1.0})
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    raised = 65535 if hard == resource.RLIM_INFINITY else min(65535, hard)
    assert _seen(planted)["nofile"] == [raised, hard]


def test_an_op_graph_run_file_holds_atom_s_arguments(planted, monkeypatch):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    out = planted / "out"
    serve.serve(ARGS, out, run={"bound_s": 1.0, "op_graph": True})

    assert json.loads((out / RUN_FILE).read_text())["atom_args"] == ARGS


@pytest.mark.parametrize("kind", [{"gpus": (7,), "run": {}}, {}])
def test_a_server_is_real_or_simulated_exactly_one(planted, monkeypatch, kind):
    monkeypatch.setenv("PLANTED_EXIT", "early:0")
    with pytest.raises(serve.ServeError, match="exactly one"):
        serve.serve(ARGS, planted / "out", **kind)
    assert not (planted / "argv.json").exists()


def test_a_server_on_rocm_smi_gpus_0_and_1_runs_on_their_hip_devices(
    planted, monkeypatch
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    (planted / "bin" / "showhw").write_text(MI355X_HW)
    serve.serve(ARGS, planted / "out", (0, 1))
    assert _seen(planted)["env"]["HIP_VISIBLE_DEVICES"] == "1,3"


def test_a_process_on_a_named_gpu_refuses_before_the_server_starts(
    planted, monkeypatch
):
    monkeypatch.setenv("PLANTED_EXIT", "early:0")
    (planted / "bin" / "listing0").write_text(LISTING)
    with pytest.raises(GpuRefusal, match="GPU 7 has PID 4242 on it before"):
        serve.serve(ARGS, planted / "out", (7,))
    assert not (planted / "argv.json").exists()


@pytest.mark.parametrize(
    "flag",
    [
        ["--host", "0.0.0.0"],
        ["--server_port=8000"],
        ["--port", "8006"],
        ["--compass-run", "f.json"],
        ["--compass_clock_endpoint", "tcp://h:1"],
        ["--server-p", "8000"],
        ["--torch-profiler-dir", "/tmp/p"],
    ],
)
def test_a_flag_the_driver_owns_refuses_before_the_server_starts(
    planted, monkeypatch, flag
):
    monkeypatch.setenv("PLANTED_EXIT", "early:0")
    with pytest.raises(serve.ServeError, match=f"^{re.escape(flag[0])} "):
        serve.serve([*ARGS, *flag], planted / "out", (7,))
    assert not (planted / "argv.json").exists()


@pytest.mark.parametrize(
    "args, used, refusal",
    [(ARGS[2:], False, "no --model"), (ARGS, True, "earlier run's files")],
)
def test_a_server_is_refused_before_it_starts(
    planted, monkeypatch, args, used, refusal
):
    monkeypatch.setenv("PLANTED_EXIT", "early:0")
    if used:
        (planted / "out" / RUN_JSON).write_text("{}")
    with pytest.raises(serve.ServeError, match=refusal):
        serve.serve(args, planted / "out", (7,))
    assert not (planted / "argv.json").exists()


def test_a_server_that_served_no_step_writes_no_run_json(planted, monkeypatch):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    monkeypatch.setenv("PLANTED_ENGINE", "0")
    with pytest.raises(serve.ServeError, match="^the server served no step"):
        serve.serve(ARGS, planted / "out", (7,))
    assert not (planted / "out" / RUN_JSON).exists()


@pytest.mark.parametrize(
    "exit_, failure",
    [
        ("early:3", "^the server exited 3 before /health answered"),
        ("late:5", "^the server exited 5;"),
        ("late:0", None),
    ],
)
def test_a_server_that_exits_takes_its_process_group_with_it(
    planted, monkeypatch, exit_, failure
):
    monkeypatch.setenv("PLANTED_EXIT", exit_)
    with pytest.raises(serve.ServeError, match=failure) if failure else nullcontext():
        serve.serve(ARGS, planted / "out", (7,))
    assert (planted / "out" / READY_FILE).exists() == exit_.startswith("late")
    assert not _running((planted / "child").read_text())


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_the_ready_file_follows_the_first_answer_and_a_stop_leaves_nothing(
    planted, sig
):
    """The named result: a server that answers ``/health`` after 2 s."""
    out = planted / "out"
    env = dict(os.environ, PYTHONPATH=str(TREE), PLANTED_DELAY="2")
    driver = subprocess.Popen(
        [
            sys.executable,
            "-c",
            DRIVE,
            str(planted / "planted.py"),
            str(out),
            *ARGS,
        ],
        env=env,
    )
    server = _ready(out, driver)["pid"]
    assert (planted / "answered").exists()
    child = int((planted / "child").read_text())
    assert _running(server) and _running(child)
    driver.send_signal(sig)
    assert driver.wait(timeout=60) == 0
    assert not _running(server) and not _running(child)


def test_what_ignores_sigterm_is_killed_after_the_grace(monkeypatch):
    monkeypatch.setattr(node, "STOP_GRACE_S", 1)
    ignore = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    stubborn = subprocess.Popen(
        [sys.executable, "-c", ignore + "print(flush=True)\ntime.sleep(600)"],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    stubborn.stdout.readline()
    node._stop(stubborn.pid)
    assert stubborn.wait(timeout=5) == -signal.SIGKILL


#: A server that writes the file `PLANTED_SUMMARY` names 5 s after SIGTERM and
#: leaves, as a long window's co-hosted authority writes the run summary.
SUMMARY_WRITER = """\
import http.server, os, signal, sys, time
record = os.environ["ATOM_COMPASS_PARITY_RECORD"]
os.makedirs(record)
open(record + "/dp0.engine.json", "w").close()

def stop(*_):
    time.sleep(5)
    with open(os.environ["PLANTED_SUMMARY"], "w") as f:
        f.write("{}")
    os._exit(0)

signal.signal(signal.SIGTERM, stop)

class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

port = int(sys.argv[sys.argv.index("--server-port") + 1])
http.server.HTTPServer(("127.0.0.1", port), Health).serve_forever()
"""
#: `DRIVE` at a 1 s grace, with `serve`'s keyword arguments in JSON.
DRIVE_GRACE_1 = """\
import json, os, sys
from compass.cost import node
from compass.engines.atom.drive import gpu, serve
node.STOP_GRACE_S = 1
serve.SERVER = (sys.executable, sys.argv[1])
serve.identity = lambda *args: {"identity": "planted"}
gpu.PREFLIGHT = serve.Path(os.environ["PLANTED_PREFLIGHT"])
kwargs = json.loads(sys.argv[3])
kwargs["gpus"] = tuple(kwargs.get("gpus", ()))
serve.serve(sys.argv[4:], sys.argv[2], **kwargs)
"""


@pytest.mark.parametrize("kind", ["co-hosted", "joined", "real"])
def test_a_stop_keeps_the_run_summary_a_co_hosted_authority_writes_past_the_grace(
    planted, kind
):
    """The named result: the server writes ``summary.json`` 5 s after the
    command's SIGTERM, as `client.sh --stop` sends it, past a 1 s grace. Only a
    server that co-hosts its authority writes the run summary, so only its
    stop waits for it."""
    out = planted / "out"
    joined = {"out_dir": str(out), "clock_endpoint": "tcp://127.0.0.1:1"}
    kwargs = {
        "co-hosted": {"run": {}},
        "joined": {"run": joined, "joined": True},
        "real": {"gpus": [7]},
    }[kind]
    (planted / "writer.py").write_text(SUMMARY_WRITER)
    env = dict(
        os.environ, PYTHONPATH=str(TREE), PLANTED_SUMMARY=str(out / SUMMARY_FILE)
    )
    command = [sys.executable, "-c", DRIVE_GRACE_1, str(planted / "writer.py")]
    driver = subprocess.Popen([*command, str(out), json.dumps(kwargs), *ARGS], env=env)
    _ready(out, driver)
    driver.send_signal(signal.SIGTERM)
    assert driver.wait(timeout=60) == 0
    assert (out / RUN_JSON).exists()
    assert (out / SUMMARY_FILE).exists() == (kind == "co-hosted")


#: Ignores SIGTERM, prints a line once it does, and sleeps 600 s.
IGNORES_SIGTERM = """\
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(flush=True)
time.sleep(600)
"""
#: Starts `IGNORES_SIGTERM` as its child, prints the child's PID once it
#: ignores SIGTERM, and sleeps 600 s; SIGTERM ends it.
LEAVES_A_CHILD = f"""\
import subprocess, sys, time
c = subprocess.Popen([sys.executable, "-c", {IGNORES_SIGTERM!r}], stdout=subprocess.PIPE)
c.stdout.readline()
print(c.pid, flush=True)
time.sleep(600)
"""


def test_a_leader_that_never_writes_is_killed_its_grace_before_the_client_s_wait(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(node, "STOP_GRACE_S", 1)
    monkeypatch.setattr(node, "CLIENT_WAIT_S", 4)
    stubborn = subprocess.Popen(
        [sys.executable, "-c", IGNORES_SIGTERM],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    stubborn.stdout.readline()
    start = time.monotonic()
    node._stop(stubborn.pid, written=tmp_path / SUMMARY_FILE)
    assert stubborn.wait(timeout=5) == -signal.SIGKILL
    assert 3 <= time.monotonic() - start < 8


def test_the_grace_holds_where_it_outlasts_the_client_s_wait_less_it(monkeypatch):
    """A 2 s grace against a 3 s client wait: the bound on the summary wait,
    1 s, does not cut the grace."""
    monkeypatch.setattr(node, "STOP_GRACE_S", 2)
    monkeypatch.setattr(node, "CLIENT_WAIT_S", 3)
    stubborn = subprocess.Popen(
        [sys.executable, "-c", IGNORES_SIGTERM],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    stubborn.stdout.readline()
    start = time.monotonic()
    node._stop(stubborn.pid)
    assert stubborn.wait(timeout=5) == -signal.SIGKILL
    assert time.monotonic() - start >= 2


def test_a_leader_that_left_without_writing_holds_the_stop_no_longer_than_the_grace(
    tmp_path, monkeypatch
):
    """The leader writes the file, so once it has exited nothing will: the
    child it left, which ignores SIGTERM, is killed after the grace."""
    monkeypatch.setattr(node, "STOP_GRACE_S", 1)
    monkeypatch.setattr(node, "CLIENT_WAIT_S", 30)
    leader = subprocess.Popen(
        [sys.executable, "-c", LEAVES_A_CHILD],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    orphan = int(leader.stdout.readline())
    start = time.monotonic()
    node._stop(leader.pid, written=tmp_path / SUMMARY_FILE)
    assert time.monotonic() - start < 15
    assert leader.wait(timeout=5) == -signal.SIGTERM
    assert not _running(orphan)


def test_a_stop_lasts_until_kfd_has_freed_what_appeared_since_the_start(
    planted, monkeypatch
):
    """KFD frees an exited process's GPU memory after the exit, so the GPU
    check after the stop would find the server's own rank on its GPU. KFD
    names it by the kernel's PID, which a container's /proc need not show;
    what KFD listed before the start does not hold the stop."""
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    monkeypatch.setattr(node, "STOP_GRACE_S", 10)
    (planted / "bin" / "listing1").write_text(LISTING)
    _kfd(planted, monkeypatch, gpu=9, vram=2 << 20)
    rank = node.KFD / "proc/3362894"
    rank.rename(planted / "rank")
    (node.KFD / "proc/1").mkdir()

    def charge():
        """KFD lists the rank once the server's child runs, until 5 s after
        it exits."""
        child = planted / "child"
        while not (child.exists() and child.read_text()):
            time.sleep(0.05)
        (planted / "rank").rename(rank)
        while _running(child.read_text()):
            time.sleep(0.05)
        time.sleep(5)
        shutil.rmtree(rank)

    threading.Thread(target=charge, daemon=True).start()
    start = time.monotonic()
    serve.serve(ARGS, planted / "out", (9,))
    assert time.monotonic() - start < 2 * node.STOP_GRACE_S


def test_each_start_takes_a_free_dp_master_port_over_the_callers(planted, monkeypatch):
    """The port keys ATOM's compiled-graph cache, and the first start that
    loads that cache autotunes again, so no start reuses the caller's."""
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    monkeypatch.setenv("ATOM_DP_MASTER_PORT", "29500")
    popen, ports = subprocess.Popen, []

    def spy(argv, **kwargs):
        if argv[:2] == list(serve.SERVER):
            ports.append(kwargs["env"]["ATOM_DP_MASTER_PORT"])
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    for k in range(2):
        serve.serve(ARGS, planted / f"out{k}", (7,))
    assert len(ports) == 2 and "29500" not in ports and ports[0] != ports[1]
    with pytest.raises(serve.ServeError, match="^--data-parallel-master-port "):
        serve.serve(
            [*ARGS, "--data-parallel-master-port", "29500"], planted / "o", (7,)
        )


def test_each_port_a_server_is_handed_is_below_the_ephemeral_range(
    planted, monkeypatch
):
    """A rank binds port 0 while the model loads, and the kernel hands it one
    from its ephemeral range, so a port drawn there can be taken first."""
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    (planted / "range").write_text("20000\t60999\n")
    monkeypatch.setattr(serve, "PORT_RANGE", planted / "range")
    popen, env = subprocess.Popen, {}

    def spy(argv, **kwargs):
        if argv[:2] == list(serve.SERVER):
            env.update(kwargs["env"])
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    out = planted / "out"
    serve.serve(ARGS, out, run={})
    argv = _seen(planted)["argv"]
    ports = [argv[argv.index(flag) + 1] for flag in ("--server-port", "--port")]
    clock = json.loads((out / RUN_FILE).read_text())["clock_endpoint"]
    ports += [clock.rsplit(":", 1)[1], env["ATOM_DP_MASTER_PORT"]]
    assert all(10000 <= int(p) < 20000 for p in ports), ports


def test_a_range_with_no_room_below_it_refuses_before_the_server_starts(
    planted, monkeypatch
):
    monkeypatch.setenv("PLANTED_EXIT", "early:0")
    (planted / "range").write_text("10003\t60999\n")
    monkeypatch.setattr(serve, "PORT_RANGE", planted / "range")
    with pytest.raises(serve.ServeError, match="fewer than 4 free ports .* 10003 "):
        serve.serve(ARGS, planted / "out", (7,))
    assert not (planted / "argv.json").exists()


def test_no_port_a_server_draws_is_in_deploy_sh_s_range_or_mooncake_s(
    tmp_path, monkeypatch
):
    """Mooncake's transfer engine draws each rank's RPC port from 15000 to
    17000 while the model loads, before the server binds its port."""
    (tmp_path / "range").write_text("60000\t60999\n")
    monkeypatch.setattr(serve, "PORT_RANGE", tmp_path / "range")
    mooncake, deploy = range(15000, 17001), serve.below_ephemeral(serve.DEPLOY_PORTS)

    drawn = []
    for _ in range(250):
        with serve._held_ports(4) as ports:
            drawn += ports

    assert not [p for p in drawn if p in mooncake or p in deploy]


#: A planted server whose one worker, on SIGTERM, blocks `BLOCKED_S` before it
#: writes its step record and exits, as a worker in a Mooncake sync write does.
#: The server stops it as ATOM's runner manager does: it waits
#: ATOM_SHUTDOWN_TIMEOUT_S, as ATOM reads it, then kills it.
RECORDED = """\
import http.server, os, signal, subprocess, sys, time
from atom.utils import envs
d, record = os.environ["PLANTED_DIR"], os.environ["ATOM_COMPASS_PARITY_RECORD"]
os.makedirs(record)
open(record + "/dp0.engine.json", "w").close()
worker = subprocess.Popen([sys.executable, "-c", os.environ["PLANTED_WORKER"], record])
while not os.path.exists(record + "/dp0.jsonl"):
    time.sleep(0.05)
with open(d + "/child", "w") as f:
    f.write(str(worker.pid))

def stop(*_):
    try:
        worker.wait(timeout=envs.ATOM_SHUTDOWN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        worker.kill()
    os._exit(0)

signal.signal(signal.SIGTERM, stop)

class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

port = int(sys.argv[sys.argv.index("--server-port") + 1])
http.server.HTTPServer(("127.0.0.1", port), Health).serve_forever()
"""
BLOCKED_S = 7
WORKER = f"""\
import signal, sys, time
steps = sys.argv[1] + "/dp0.jsonl"

def stop(*_):
    time.sleep({BLOCKED_S})
    with open(steps, "a") as f:
        f.write('{{"step": 0}}\\n')
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
open(steps, "w").close()
time.sleep(600)
"""


def test_a_worker_blocked_past_atom_s_default_wait_at_the_stop_keeps_its_record(
    planted, monkeypatch
):
    """The named result: the worker blocks 7 s at SIGTERM, past ATOM's 5 s
    default wait, and its step record still holds its line after the stop."""
    monkeypatch.delenv("ATOM_SHUTDOWN_TIMEOUT_S", raising=False)
    (planted / "recorded.py").write_text(RECORDED)
    out = planted / "out"
    env = dict(os.environ, PYTHONPATH=str(TREE), PLANTED_WORKER=WORKER)
    driver = subprocess.Popen(
        [sys.executable, "-c", DRIVE, str(planted / "recorded.py"), str(out), *ARGS],
        env=env,
    )
    _ready(out, driver)
    driver.send_signal(signal.SIGTERM)
    assert driver.wait(timeout=node.STOP_GRACE_S) == 0
    lines = (out / STEPS / "dp0.jsonl").read_text().splitlines()
    assert lines == ['{"step": 0}']


def test_each_port_a_server_is_handed_is_held_from_another_process_first(
    planted, monkeypatch
):
    monkeypatch.setenv("PLANTED_EXIT", "late:0")
    popen, squatted = subprocess.Popen, []

    def squatting(argv, **kwargs):
        if argv[:2] == list(serve.SERVER):
            ports = [argv[argv.index(flag) + 1] for flag in ("--server-port", "--port")]
            run = json.loads(Path(argv[argv.index("--compass-run") + 1]).read_text())
            ports += [run["clock_endpoint"].rsplit(":", 1)[1]]
            squatted.extend(_squat(*ports, kwargs["env"]["ATOM_DP_MASTER_PORT"]))
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", squatting)
    serve.serve(ARGS, planted / "out", run={})
    assert squatted == [HELD] * 4
