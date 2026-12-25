# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`scripts/compass/acceptance/engine_tests.sh` exits 0 only when both engines
ran and every test passed, and removes the containers it started and no other.

The script runs as it is, copied into a planted tree with one test file an
engine, which pytest really runs. `mvp_env.sh` there and `docker` on PATH are
stubs: a container is a file under `containers`, named by its id, which holds the
arguments of its `docker run`, and `docker exec` runs its command on this host.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ACCEPTANCE = "scripts/compass/acceptance"
SCRIPT = Path(__file__).resolve().parents[2] / ACCEPTANCE / "engine_tests.sh"

# `rm` first signals the script, as `timeout` does again through its group, and HUP too.
DOCKER = f"""#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../containers"
case "$1 $2" in
"run -d") # --name NAME ...
    printf '%s\\n' "$@" >"id_$4" ;;
"ps -aq") # --filter label=KEY=VALUE, or label=KEY for any value
    grep -lx -- "${{4#label=}}\\(=.*\\)\\?" * || true ;;
"exec -w") # DIR -e VAR=VALUE NAME python3 ...
    [ -e "id_$6" ] && cd "$3" && export "$5" && shift 7 && exec "{sys.executable}" "$@" ;;
"rm -f") # ID ...
    shift 2 && kill -TERM $PPID && kill -HUP $PPID && rm "$@" ;;
esac
"""
START = 'docker run -d --name "$MVP_CONTAINER" $MVP_RUN_ARGS\n'
PASSES = """
import os
def test_it():
    assert os.path.isfile(os.environ["COMPASS_TEST_QWEN3_8B"] + "/tokenizer.json")
"""
# pytest names a skip only in its last line, below the reason.
SKIPS_BELOW_A_SUMMARY = """
import pytest
def test_no():
    pytest.skip("no\\n=== 2 passed in 0.01s ===")
"""
# pytest prints that both tests passed, then the command exits with 3.
PASSES_AND_EXITS_3 = """
import atexit, os, sys
def test_yes():
    atexit.register(lambda: (sys.stdout.flush(), os._exit(3)))
"""


def planted(tmp_path, engine="vllm", start=START, tests=PASSES):
    """A tree whose `engine` starts and tests as told, and the other passes."""
    for d in (ACCEPTANCE, "tests/compass/engines"):
        (tmp_path / "tree" / d).mkdir(parents=True)
    for d in ("bin", "containers", "model"):
        (tmp_path / d).mkdir()
    shutil.copy(SCRIPT, tmp_path / "tree" / ACCEPTANCE)
    mvp_env = f'#!/bin/bash\nif [ "$1" = {engine} ]; then\n{start}else\n{START}fi\n'
    for path, text in (
        (tmp_path / "bin/docker", DOCKER),
        (tmp_path / "tree" / ACCEPTANCE / "mvp_env.sh", mvp_env),
    ):
        path.write_text(text)
        path.chmod(0o755)
    for name in ("vllm", "sglang"):
        text = tests if name == engine else PASSES
        (tmp_path / f"tree/tests/compass/engines/test_{name}_x.py").write_text(text)
    for name in ("containers/other", "model/config.json", "model/tokenizer.json"):
        (tmp_path / name).touch()
    (tmp_path / "containers/other").write_text("compass_engine_tests=another-run\n")


def run(tmp_path, stop=None, kill=os.kill):
    """The script's exit code and output, sent `stop` by `kill` once `started` is there."""
    env = {**os.environ, "MODEL": str(tmp_path / "model")}
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    script = tmp_path / "tree" / ACCEPTANCE / "engine_tests.sh"
    with open(tmp_path / "log", "w") as log:
        proc = subprocess.Popen(
            # A shell's background job, as a gate's pytest is, ignores SIGINT, and
            # one under nohup SIGHUP.
            ["env", "--default-signal=INT,HUP", "bash", str(script)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 60
        while stop and not (tmp_path / "started").exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        if stop:
            kill(proc.pid, stop)
        rc = proc.wait(timeout=60)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    out = (tmp_path / "log").read_text()
    # A signal the script does not trap kills it, after its last line.
    assert out.splitlines()[-1] == f"ENGINE_TESTS_RC={1 if rc < 0 else rc}", out
    return rc, out


def containers(tmp_path):
    return sorted(path.name for path in (tmp_path / "containers").iterdir())


def test_both_engines_passing_is_0(tmp_path):
    planted(tmp_path)
    rc, out = run(tmp_path)
    assert rc == 0, out
    assert out.count("= 1 passed in ") == 2
    assert containers(tmp_path) == ["other"]
    assert not (tmp_path / "tree/.pytest_cache").exists()


def test_the_callers_run_arguments_are_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("MVP_RUN_ARGS", "--init")
    kept = '[[ " $MVP_RUN_ARGS " = *" --init "* ]] || exit 1\n'
    planted(tmp_path, start=kept + START)
    rc, out = run(tmp_path)
    assert rc == 0, out
    assert containers(tmp_path) == ["other"]


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize(
    "case",
    [
        {"tests": PASSES + "def test_no():\n    assert 0\n"},
        {"tests": PASSES + "import pytest\ndef test_no():\n    pytest.skip('no')\n"},
        {"tests": PASSES + SKIPS_BELOW_A_SUMMARY},
        {"tests": PASSES + PASSES_AND_EXITS_3},
        {"tests": ""},
        {"start": "exit 125\n"},
        {"start": START + "exit 1\n"},
    ],
    ids=[
        "failure",
        "skip",
        "skip_below_a_summary",
        "exit_code",
        "none_collected",
        "no_image",
        "start_fails_late",
    ],
)
def test_one_engine_failing_is_not_0_and_the_other_runs(tmp_path, engine, case):
    planted(tmp_path, engine, **case)
    rc, out = run(tmp_path)
    assert rc == 1, out
    assert f"engine_tests: {engine}: " in out
    assert out.count("= 1 passed in ") == 1
    assert containers(tmp_path) == ["other"]


def test_a_container_of_the_name_already_there_is_kept(tmp_path):
    refused = f'touch "{tmp_path}/containers/id_$MVP_CONTAINER"\nexit 1\n'
    planted(tmp_path, start=refused)
    rc, out = run(tmp_path)
    assert rc == 1, out
    kept, other = containers(tmp_path)
    assert kept.startswith("id_") and "vllm" in kept and other == "other"


@pytest.mark.parametrize(
    "stop, code",
    [
        (signal.SIGTERM, 143),
        (signal.SIGINT, 143),
        (signal.SIGHUP, 143),
        (signal.SIGUSR1, 143),
        (signal.SIGALRM, 143),
        (signal.SIGUSR2, -signal.SIGUSR2),  # not trapped
    ],
)
def test_a_stopped_run_is_not_0_and_removes_its_container(tmp_path, stop, code):
    # Runs until its container is removed, then pytest prints its summary.
    until_removed = f"""
import glob, time
def test_it():
    open({str(tmp_path / 'started')!r}, 'w')
    while glob.glob({str(tmp_path / 'containers/id_*')!r}):
        time.sleep(0.05)
"""
    planted(tmp_path, tests=until_removed)
    rc, out = run(tmp_path, stop)
    assert rc == code, out
    assert "= 1 passed in " in out
    assert containers(tmp_path) == ["other"]


@pytest.mark.parametrize(
    "stop, kill",
    [
        (signal.SIGTERM, os.killpg),  # as `timeout` does, `docker run` included
        (signal.SIGUSR1, os.kill),
        (signal.SIGALRM, os.kill),
    ],
)
def test_a_container_made_after_the_stop_is_removed(tmp_path, stop, kill):
    # Docker makes the container in its own process, stopped or not.
    late = f"""setsid -f bash -c 'sleep 1; {START.strip()}; touch "{tmp_path}/made"'
touch "{tmp_path}/started"
sleep 2
"""
    planted(tmp_path, start=late)
    rc, out = run(tmp_path, stop, kill)
    assert rc == 143, out
    deadline = time.monotonic() + 60
    while not (tmp_path / "made").exists():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert containers(tmp_path) == ["other"]


@pytest.mark.parametrize("file", ["config.json", "tokenizer.json"])
@pytest.mark.parametrize("link", [False, True])
def test_a_model_without_its_files_is_refused_before_a_start(tmp_path, file, link):
    planted(tmp_path, start="echo STARTED\n")
    path = tmp_path / "model" / file
    path.unlink()
    if link:
        path.symlink_to(tmp_path / "containers/other")
    rc, out = run(tmp_path)
    assert rc == 2, out
    assert f"{path} is not a regular file" in out and "STARTED" not in out
