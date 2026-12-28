# SPDX-License-Identifier: MIT
"""`gate_cpu.sh` runs atomesh's unit and Compass cargo tests offline, or refuses
when a diff touching atom/mesh would leave them skipped.

Each case runs the real script over the throwaway tree of
``test_gate_cpu_verdict_through_pipe.py`` plus an ``atom/mesh/Cargo.toml``, with
a stand-in ``cargo`` first on PATH that logs its environment and arguments and
exits as told. Nothing needs cargo or a network. The shard case's stand-in logs
when each of its runs starts and ends instead; its `cargo test`, and the overlap
case's, wait for a pytest test to run. The last case builds a small
real crate, so it needs cargo, offline, and skips without it.
"""

import ast
import shutil
from itertools import pairwise
from pathlib import Path

import pytest
from test_gate_cpu_verdict_through_pipe import BLIND, REPO, _run, _tree

CARGO = """#!/bin/sh
echo "$CARGO_NET_OFFLINE $*" >> "$0.log"
case "$1" in metadata) exit {metadata};; test) echo "stand-in output"; exit {test};; esac
"""
# Upstream's unit tests, and every Compass target by its file name alone, less
# the tests that fail on a loaded host (#515, #514).
TARGETS = (
    "--lib --test compass_a_test --test compass_b"
    " -- --exact --skip core::worker::tests::test_load_counter_performance"
    " --skip policies::tree::tests::test_tree_structure_integrity_after_stress"
)


def _gate(tmp_path, changed, metadata=0, test=0):
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / ".compass-changed").write_text(changed + "\n")
    (root / "atom" / "mesh" / "tests").mkdir(parents=True)
    (root / "atom" / "mesh" / "Cargo.toml").write_text("")
    for name in ("compass_b.rs", "compass_a_test.rs", "routing_tests.rs"):
        (root / "atom" / "mesh" / "tests" / name).write_text("")
    (tmp_path / "Cargo.lock").write_text("# image lock\n")
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text(CARGO.format(metadata=metadata, test=test))
    cargo.chmod(0o755)
    out = _run(
        root,
        f"COMPASS_CARGO_LOCK={tmp_path}/Cargo.lock PATH={cargo.parent}:$PATH {{gate}}",
    )
    log = cargo.with_suffix(".log")
    log = log.read_text().splitlines() if log.exists() else []
    return out, out.stdout.splitlines()[-1], log, root


def test_a_mesh_diff_whose_cargo_tests_would_skip_is_refused(tmp_path):
    out, verdict, log, _ = _gate(tmp_path, "atom/mesh/src/lib.rs", metadata=101)
    assert out.returncode == 96, out.stdout + out.stderr
    assert "touches atom/mesh and its cargo tests would skip" in verdict, verdict
    assert "pytest: rc=" not in out.stdout, out.stdout
    assert log == ["true metadata --format-version 1"], log


def test_an_unchanged_mesh_that_cannot_resolve_is_reported_not_refused(tmp_path):
    out, _, log, _ = _gate(tmp_path, BLIND, metadata=101)
    # 98 is the GPU-gate answer the stamped BLIND diff ends on, after pytest.
    assert out.returncode == 98, out.stdout + out.stderr
    assert "mesh:   cargo tests skipped, atom/mesh unchanged" in out.stdout
    assert "pytest: rc=0" in out.stdout, out.stdout
    assert len(log) == 1, log


def test_the_compass_cargo_tests_run_offline_under_the_image_lock(tmp_path):
    out, _, log, root = _gate(tmp_path, "atom/mesh/src/lib.rs")
    assert out.returncode == 0, out.stdout + out.stderr
    assert log == ["true metadata --format-version 1", f"true test {TARGETS}"], log
    assert (root / "atom" / "mesh" / "Cargo.lock").read_text() == "# image lock\n"


def test_a_failing_cargo_test_fails_the_gate_after_pytest(tmp_path):
    out, verdict, _, _ = _gate(tmp_path, "atom/mesh/src/lib.rs", test=101)
    assert out.returncode == 101, out.stdout + out.stderr
    assert "pytest: rc=0" in out.stdout, out.stdout
    assert "stand-in output" in out.stdout, out.stdout
    assert "cargo test failed in atom/mesh" in verdict, verdict


TIMED = """#!/bin/sh
echo "$(date +%s%N) start $$ $(pwd -P) $*" >> "$0.log"
case "$1" in
build) sleep 1;;
test) for i in $(seq 300); do [ -e asked ] && break; sleep 0.1; done; sleep 2;;
esac
echo "$(date +%s%N) end $$" >> "$0.log"
"""
BUILD = """import subprocess
def test_{name}():
    open({cwd!r} + "/asked", "w").close()
    subprocess.run(["cargo", "build", "{name}"], cwd={cwd!r}, check=True)
"""


def test_two_shards_never_run_cargo_in_atom_mesh_at_once(tmp_path):
    # test_a.py and test_b.py start in two shards at once and build in
    # atom/mesh; test_c.py, after test_a.py in the first shard, builds elsewhere.
    # The gate's `cargo test` runs on for 2 s after test_a.py or test_b.py asks for
    # cargo: a slower host can hide a run that skips the lock, never fail one that
    # takes it.
    root = _tree(tmp_path / "ATOM", stamped=True)
    mesh = root / "atom" / "mesh"
    mesh.mkdir(parents=True)
    (mesh / "Cargo.toml").write_text("")
    (root / "tests" / "compass").mkdir()
    for name, cwd in (("a", mesh), ("b", mesh), ("c", tmp_path)):
        test = BUILD.format(name=name, cwd=str(cwd))
        (root / "tests" / "compass" / f"test_{name}.py").write_text(test)
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text(TIMED)
    cargo.chmod(0o755)
    out = _run(root, f"COMPASS_GATE_SHARDS=2 PATH={cargo.parent}:$PATH {{gate}}")
    assert "pytest: rc=0" in out.stdout, out.stdout + out.stderr
    starts, ends = {}, {}
    for line in cargo.with_suffix(".log").read_text().splitlines():
        at, event, pid, *rest = line.split()
        if event == "start":
            starts[pid] = (int(at), rest[0], " ".join(rest[1:3]))
        else:
            ends[pid] = int(at)
    runs = {args: (start, ends[pid], cwd) for pid, (start, cwd, args) in starts.items()}
    builds = ["build a", "build b", "build c"]
    assert sorted(runs) == [*builds, "metadata --format-version", "test --lib"], runs
    assert runs.pop("build c")[2] == str(tmp_path), runs
    for first, second in pairwise(sorted(runs.values())):
        assert first[1] <= second[0], f"two cargo runs in atom/mesh at once: {runs}"


WAITING = """#!/bin/sh
[ "$1" = test ] || exit 0
echo start >> "$0.log"
for i in $(seq 300); do grep -q pytest "$0.log" && break; sleep 0.1; done
echo end >> "$0.log"
"""
MARK = """def test_mark():
    with open({log!r}, "a") as f:
        f.write("pytest\\n")
"""


def test_cargo_test_runs_while_a_pytest_process_does(tmp_path):
    # The stand-in `cargo test` waits up to 30 s for a test to log; run before
    # pytest, it ends before the test logs.
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "atom" / "mesh").mkdir(parents=True)
    (root / "atom" / "mesh" / "Cargo.toml").write_text("")
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text(WAITING)
    cargo.chmod(0o755)
    log = cargo.with_suffix(".log")
    (root / "tests" / "compass").mkdir()
    (root / "tests" / "compass" / "test_mark.py").write_text(MARK.format(log=str(log)))
    out = _run(root, f"PATH={cargo.parent}:$PATH {{gate}}")
    assert "pytest: rc=0" in out.stdout, out.stdout + out.stderr
    assert log.read_text().split() == ["start", "pytest", "end"], log.read_text()
    assert "== atom/mesh, cargo test: rc=0" in out.stdout, out.stdout


# A stand-in that logs its process id, a `cargo test`'s always, and, called as
# {when} once {n} are logged, signals {to}.
STOPS = """#!/bin/sh
case "$1" in {when} | test) echo $$ >> "$0.log" ;; esac
[ "$1" = {when} ] || exit 0
for i in $(seq 300); do [ $(wc -l < "$0.log") -ge {n} ] && break; sleep 0.1; done
sleep 1
kill -s TERM {to}
sleep 1
"""
GROUP = "0"
GATE = "$(ps -o sid= $$)"  # a gate that leads its session
SLOW = """import os, time
def test_slow():
    with open({log!r}, "a") as f:
        f.write(f"{{os.getpid()}}\\n")
    time.sleep({s})
"""


@pytest.mark.parametrize(
    "when, n, to, s",
    [("test", 3, GROUP, 6), ("test", 3, GATE, 0), ("metadata", 1, GATE, 0)],
    ids=["group", "gate", "gate-before-pytest"],
)
def test_a_sigterm_ends_the_gate_on_its_verdict_with_nothing_left(
    tmp_path, when, n, to, s
):
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "atom" / "mesh").mkdir(parents=True)
    (root / "atom" / "mesh" / "Cargo.toml").write_text("")
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text(STOPS.format(when=when, n=n, to=to))
    cargo.chmod(0o755)
    log = cargo.with_suffix(".log")
    # The gate runs test_ok.py in front and test_long.py, a shard, behind it.
    (root / "tests" / "compass").mkdir()
    (root / "tests" / "test_ok.py").write_text(SLOW.format(log=str(log), s=s))
    long = root / "tests" / "compass" / "test_long.py"
    long.write_text(SLOW.format(log=str(log), s=6))
    out = _run(root, f"PATH={cargo.parent}:$PATH exec {{gate}}", session=True)
    pids = log.read_text().split()
    left = [pid for pid in pids if Path("/proc", pid).exists()]
    assert out.returncode == 143, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith("GATE_CPU_RC=143 NOT PASSED -- ")
    assert out.stdout.count("GATE_CPU_RC=") == 1, out.stdout
    assert len(pids) == n and not left, (pids, left)


# Its code takes the SIGTERM the test sends its process group, and each later one.
TAKES = """import os, signal, time
from pathlib import Path

def test_takes():
    for _ in range(600):
        if Path("owned").exists():
            break
        time.sleep(0.1)
    took = []
    signal.signal(signal.SIGTERM, lambda *_: took.append(1))
    os.killpg(os.getpgrp(), signal.SIGTERM)
    assert took

def test_after():
    time.sleep(5)
    Path("after").touch()
"""
# Its teardown outlasts the gate's next SIGTERM, its thread the session.
OWNS = """import subprocess, threading, time, unittest
from pathlib import Path

def late():
    time.sleep(40)
    Path("after").touch()

class Owns(unittest.TestCase):
    def end(self):
        time.sleep(3)
        self.child.kill()
        self.child.wait()

    def test_owns(self):
        threading.Thread(target=late).start()
        self.child = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.addCleanup(self.end)
        Path("owned").write_text(str(self.child.pid))
        time.sleep(50)
"""


def stoppable(root, takes, owns):
    """Write the two files under `root`, and the suite's own SIGTERM hook."""
    source = (REPO / "tests" / "conftest.py").read_text()
    (hook,) = (
        ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if getattr(node, "name", None) == "pytest_sessionstart"
    )
    (root / "tests" / "conftest.py").write_text(f"import os, signal, sys\n\n{hook}\n")
    (root / takes).write_text(TAKES)
    (root / owns).write_text(OWNS)


def assert_stopped(root, out, name):
    """The gate `name` ended on its verdict with no test after `TAKES`'s first,
    and with `OWNS`'s process and thread ended."""
    assert out.returncode == 143, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1].startswith(f"{name}=143 NOT PASSED"), out.stdout
    assert not (root / "after").exists(), out.stdout
    assert not Path("/proc", (root / "owned").read_text()).exists(), out.stdout


def test_a_stopped_gate_ends_a_process_whose_test_took_the_sigterm(tmp_path):
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "tests" / "compass").mkdir()
    stoppable(root, "tests/compass/test_takes.py", "tests/test_ok.py")
    assert_stopped(root, _run(root, "exec {gate}", session=True), "GATE_CPU_RC")


# The gate takes the SIGTERM as it is about to run `at`.
@pytest.mark.parametrize(
    "at, ran",
    [("compass_own*.alone*", ["a"]), ("GPU_COLLECT=*", ["a", "b"])],
    ids=["alone", "gpu-collection"],
)
def test_no_file_starts_after_a_sigterm(tmp_path, at, ran):
    root = _tree(tmp_path / "ATOM", stamped=True)
    (root / "tests" / "gpu").mkdir()
    for test in ("test_a.py", "test_b.py", "gpu/test_g.py"):
        ran_file = f"open('ran.{test[-4]}', 'x')\ndef test_it(): pass\n"
        (root / "tests" / test).write_text(ran_file)
    (root / "scripts" / "compass" / "cpu_gate_alone.txt").write_text(
        "tests/test_a.py\ntests/test_b.py\n"
    )
    env = tmp_path / "env.sh"
    env.write_text(f"trap 'case $BASH_COMMAND in {at}) kill -TERM $$ ;; esac' DEBUG\n")
    out = _run(root, f"BASH_ENV={env} exec {{gate}}", session=True)
    assert out.returncode == 143, out.stdout + out.stderr
    assert sorted(p.suffix[1:] for p in root.glob("ran.*")) == ran, out.stdout


# A crate whose build script runs `cargo --version` from the crate's directory,
# as atomesh's does.
CRATE = {
    "Cargo.toml": '[package]\nname = "stand_in"\nversion = "0.1.0"\nedition = "2021"\n',
    "build.rs": (
        "fn main() {\n"
        '    let cargo = std::process::Command::new("cargo").arg("--version").status();\n'
        "    assert!(cargo.unwrap().success());\n"
        "}\n"
    ),
    "src/lib.rs": "",
}
RELEASE = """import os, signal, subprocess
def test_release():
    run = subprocess.Popen(["cargo", "build", "--release"], cwd={cwd!r}, start_new_session=True)
    try:
        assert run.wait(timeout=60) == 0
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)
"""


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
def test_a_cargo_started_inside_a_locked_one_does_not_wait_for_the_lock(tmp_path):
    # The gate's own `cargo test --lib` runs the build script beside pytest,
    # through the same wrapper; `--release` runs it again, inside a cargo the
    # wrapper has locked.
    root = _tree(tmp_path / "ATOM", stamped=True)
    mesh = root / "atom" / "mesh"
    for name, text in CRATE.items():
        (mesh / name).parent.mkdir(parents=True, exist_ok=True)
        (mesh / name).write_text(text)
    (root / "tests" / "compass").mkdir()
    test = RELEASE.format(cwd=str(mesh))
    (root / "tests" / "compass" / "test_release.py").write_text(test)
    out = _run(root, "COMPASS_CARGO_LOCK=/nonexistent {gate}")
    assert "pytest: rc=0" in out.stdout, out.stdout + out.stderr
