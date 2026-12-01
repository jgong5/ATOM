# SPDX-License-Identifier: MIT
"""``scripts/compass/cctraces_sim.sh`` runs aiperf at ``--export-level raw`` and
writes the client run's export from its raw records, or exits non-zero with
its result line when the export refuses.

The script runs a ``REAL=1`` cell end to end with three stand-ins on ``PATH``:
a ``python3`` whose API server says it is ready and serves until stopped, a
harness Python whose aiperf writes an export and raw records, and a
``rocm-smi`` listing no process. Nothing needs a driver or aiperf.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_drive_gpu import SHOWHW
from test_parity_client_run import ARGUMENTS, CONFIG, PARAMETERS, raw, sse
from test_validate_cost import LAW, _record, _steps

from atom.compass.backends import step_labels
from atom.compass.backends.step_labels import ACCEPT_BUILDS_ENV, CLOCK, JIT
from atom.compass.drive.aiter_jit import BUILDS
from atom.compass.parity.client_run import NAME, RAW
from atom.compass.validate.cost import cost_accuracy

TREE = Path(__file__).resolve().parents[2]
SCRIPT = TREE / "scripts/compass/cctraces_sim.sh"
METRICS = (
    "request_count",
    "overall_usage_prompt_cache_read_pct",
    "theoretical_prefix_cache_hit",
    "time_to_first_token",
    "inter_token_latency",
    "request_throughput",
)


@pytest.fixture(autouse=True)
def _unmasked(monkeypatch):
    # The planted rocm-smi's GPUs, whatever ROCm mask the session runs under.
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)


@pytest.mark.parametrize("ids, cell_rc", [(["a", "b"], 0), (["a", "a"], 1)])
def test_a_cell_writes_its_client_run_s_export(tmp_path, ids, cell_rc):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python3").write_text(
        "#!/bin/sh\n"
        'if [ "$2" = atom.entrypoints.openai.api_server ]; then\n'
        '    echo "Uvicorn running"; exec sleep 600\n'
        "fi\n"
        f'exec {sys.executable} "$@"\n'
    )
    # The input config of the trace files the script gives aiperf.
    given = str(tmp_path / "cell" / "traces")
    dataset = {"name": "main", "type": "file", "path": given, "format": "weka_trace"}
    dataset |= {"random_seed": 20260707}
    export = tmp_path / "export.json"
    export.write_text(
        json.dumps(
            {k: {"avg": 1} for k in METRICS}
            | {"benchmark_id": "000000000000", "error_summary": []}
            | {"input_config": CONFIG | {"datasets": [dataset]}}
        )
    )
    records = tmp_path / "raw.jsonl"
    records.write_text(
        "".join(
            json.dumps(raw([sse(("data", json.dumps({"id": i})))], f"t{k}")) + "\n"
            for k, i in enumerate(ids)
        )
    )
    harness = bin_ / "harness-python"
    harness.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '*"import compass_harness"*) exec echo "${PYTHONPATH%%:*}/compass_harness/x.py" ;;\n'
        "*entry_points*) exit 0 ;;\n"
        "esac\n"
        'echo "$@" > aiperf_args.txt\n'
        f"mkdir -p artifacts && cp {export} artifacts/profile_export_aiperf.json\n"
        f"cp {records} artifacts/{RAW}\n"
    )
    (tmp_path / "showhw").write_text(SHOWHW)
    (bin_ / "rocm-smi").write_text(
        f'#!/bin/sh\ncase "$*" in *--showhw*) cat {tmp_path}/showhw;; esac\n'
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    # Sessions 1 and 2 of three.
    traces = tmp_path / "traces.jsonl"
    traces.write_text("".join(f'{{"id": "s{k}"}}\n' for k in range(3)))
    run_file = tmp_path / "run.json"
    run_file.write_text("{}")
    env = dict(
        os.environ,
        PATH=f"{bin_}:{os.environ['PATH']}",
        REAL="1",
        MODEL=str(tmp_path),
        TRACES=str(traces),
        HARNESS_PYTHON=str(harness),
        WAIT_S="30",
        FIRST_SESSION="1",
    )
    cell = tmp_path / "cell"
    done = subprocess.run(
        ["bash", str(SCRIPT), str(run_file), str(cell)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == cell_rc, done.stdout + done.stderr
    assert done.stdout.splitlines()[-1].startswith(f"cctraces_sim: rc={cell_rc} ")
    assert " --export-level raw " in (cell / "aiperf_args.txt").read_text()
    # What aiperf writes is not the workload it sends.
    workload = json.loads((cell / "run.json").read_text())["workload"]
    assert "--export-level" not in workload["aiperf_args"]
    if cell_rc:
        assert "two requests got response id a" in done.stderr
        assert not (cell / "artifacts" / NAME).exists()
    else:
        assert json.loads((cell / "artifacts" / NAME).read_text()) == {
            "requests": {
                "a": {"trace": "t0", "sampling": PARAMETERS},
                "b": {"trace": "t1", "sampling": PARAMETERS},
            },
            "warmup": {},
            "unnamed": [],
            "traces": ["s1", "s2"],
            "sessions": {"s1": 1, "s2": 2},
            "arguments": ARGUMENTS,
        }


def test_a_real_cell_names_the_aiter_module_its_server_built_while_it_served(
    tmp_path,
):
    """Not the one it built before saying it was ready: its server writes one
    module's build directory, says ``Uvicorn running``, and writes another's
    once the script has had time to see the line, before aiperf ends."""
    root = tmp_path / "aiter_root"
    site = tmp_path / "site"
    (site / "aiter").mkdir(parents=True)
    (site / "aiter" / "__init__.py").write_text("")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python3").write_text(
        "#!/bin/sh\n"
        'if [ "$2" = atom.entrypoints.openai.api_server ]; then\n'
        f"    mkdir -p {root}/build/started && : > {root}/build/started/lib.so\n"
        '    echo "Uvicorn running"; sleep 3\n'
        f"    mkdir -p {root}/build/served/blob && : > {root}/build/served/blob/k.cpp\n"
        "    exec sleep 600\n"
        "fi\n"
        # An aiter of its own, ahead of the PYTHONPATH the script sets: the
        # installed one's JIT directory is the container's.
        f'PYTHONPATH={site}:$PYTHONPATH exec {sys.executable} "$@"\n'
    )
    (bin_ / "harness-python").write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '*"import compass_harness"*) exec echo "${PYTHONPATH%%:*}/compass_harness/x.py" ;;\n'
        "*entry_points*) exit 0 ;;\n"
        "esac\n"
        # aiperf, ended once the server has written while serving
        "for _ in $(seq 300); do\n"
        f"    [ -e {root}/build/served/blob/k.cpp ] && exit 0; sleep 0.1\n"
        "done\n"
    )
    (tmp_path / "showhw").write_text(SHOWHW)
    (bin_ / "rocm-smi").write_text(
        f'#!/bin/sh\ncase "$*" in *--showhw*) cat {tmp_path}/showhw;; esac\n'
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    traces = tmp_path / "traces.jsonl"
    traces.write_text("".join(f'{{"id": "s{k}"}}\n' for k in range(2)))
    run_file = tmp_path / "run.json"
    run_file.write_text("{}")
    env = dict(
        {k: v for k, v in os.environ.items() if k != "AITER_JIT_DIR"},
        PATH=f"{bin_}:{os.environ['PATH']}",
        HOME=str(tmp_path / "home"),
        AITER_ROOT_DIR=str(root),
        # Kernel caches of its own: a compile another process writes into a
        # shared one while this cell serves is counted as built by it.
        TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "flydsl"),
        REAL="1",
        MODEL=str(tmp_path),
        TRACES=str(traces),
        HARNESS_PYTHON=str(bin_ / "harness-python"),
        WAIT_S="30",
    )
    cell = tmp_path / "cell"
    done = subprocess.run(
        ["bash", str(SCRIPT), str(run_file), str(cell)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    run = json.loads((cell / "run.json").read_text())
    assert run.get(BUILDS) == ["served"], done.stdout + done.stderr


def test_a_real_cell_s_compile_is_placed_on_its_steps_and_cuts_the_one_it_ran_in(
    tmp_path, monkeypatch
):
    """Its server, once the cell has seen it ready, compiles a Triton kernel and
    notes its own monotonic clock around the compile. A step record on that
    clock, prefill step 4 centred on the compile and running ten times its
    price, is costed with step 4 cut, by the clock pair the cell wrote. One
    step of twenty is past the bound a record of thousands takes."""
    monkeypatch.delenv(ACCEPT_BUILDS_ENV, raising=False)
    monkeypatch.setattr(step_labels, "JIT_BOUND", 0.1)
    triton, compiled = tmp_path / "triton", tmp_path / "compiled"
    site = tmp_path / "site"
    (site / "aiter").mkdir(parents=True)
    (site / "aiter" / "__init__.py").write_text("")
    compile_ = tmp_path / "compile.py"
    compile_.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "kernel = Path(sys.argv[1], 'k')\n"
        "kernel.mkdir(parents=True)\n"
        "start = time.monotonic_ns()\n"
        "(kernel / '_k.source').write_text('')\n"
        "time.sleep(0.05)\n"
        "(kernel / '_k.json').write_text('')\n"
        "Path(sys.argv[2]).write_text(f'{start} {time.monotonic_ns()}')\n"
    )
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python3").write_text(
        "#!/bin/sh\n"
        'if [ "$2" = atom.entrypoints.openai.api_server ]; then\n'
        '    echo "Uvicorn running"; sleep 3\n'
        f"    {sys.executable} {compile_} {triton} {compiled}; exec sleep 600\n"
        "fi\n"
        # An aiter of its own: the installed one's JIT directory is the container's.
        f'PYTHONPATH={site}:$PYTHONPATH exec {sys.executable} "$@"\n'
    )
    (bin_ / "harness-python").write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '*"import compass_harness"*) exec echo "${PYTHONPATH%%:*}/compass_harness/x.py" ;;\n'
        "*entry_points*) exit 0 ;;\n"
        "esac\n"
        # aiperf, ended once the server has compiled
        f"for _ in $(seq 300); do [ -e {compiled} ] && exit 0; sleep 0.1; done\n"
    )
    (tmp_path / "showhw").write_text(SHOWHW)
    (bin_ / "rocm-smi").write_text(
        f'#!/bin/sh\ncase "$*" in *--showhw*) cat {tmp_path}/showhw;; esac\n'
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    traces = tmp_path / "traces.jsonl"
    traces.write_text('{"id": "s0"}\n')
    run_file = tmp_path / "run.json"
    run_file.write_text("{}")
    env = dict(
        {k: v for k, v in os.environ.items() if k != "AITER_JIT_DIR"},
        PATH=f"{bin_}:{os.environ['PATH']}",
        HOME=str(tmp_path / "home"),
        AITER_ROOT_DIR=str(tmp_path / "aiter_root"),
        TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
        TRITON_CACHE_DIR=str(triton),
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "flydsl"),
        REAL="1",
        MODEL=str(tmp_path),
        TRACES=str(traces),
        SESSIONS="1",
        HARNESS_PYTHON=str(bin_ / "harness-python"),
        WAIT_S="30",
    )
    cell = tmp_path / "cell"
    done = subprocess.run(
        ["bash", str(SCRIPT), str(run_file), str(cell)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    run = json.loads((cell / "run.json").read_text())
    assert run.get(BUILDS) == ["_k"] and CLOCK in run, done.stdout + done.stderr
    start, end = map(int, compiled.read_text().split())
    path = _record(cell / "steps", _steps(), stretch={4: 10.0}) / "dp0.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    step = lines[4]
    shift = (start + end) // 2 - step["t_enter_ns"] - step["d_busy_ns"] // 2
    for s in lines:  # each exits when its device work ends
        s["t_enter_ns"] += shift
        s["t_exit_ns"] = s["t_enter_ns"] + s["d_busy_ns"]
        s["t_launch_ns"] = s["t_recv_ns"] = [s["t_enter_ns"]] * 2
    path.write_text("".join(json.dumps(s) + "\n" for s in lines))

    report = cost_accuracy(cell / "steps", LAW)

    assert report["cut"][JIT] == 1
    prefill = report["validated"]["prefill"]
    assert prefill["steps"] == 9
    assert prefill["on_totals"] == pytest.approx(0.0, abs=1e-9)
