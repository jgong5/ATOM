# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`regen_gpu_gate_triggers.sh` reads the imports a test's string literals hold,
most of them `python -c` scripts the test runs, and skips one that names no
path in the tree, as a script a test writes into a scratch tree may (#4524):
test_calibrate_bundle.py's imports compass.tools.stub_cli, which only its
scratch tree holds. A reference code makes that names no path still refuses.
Each test runs the script on a scratch tree of two test files, one excluded."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

COMPASS = Path(__file__).resolve().parents[2] / "scripts" / "compass"
#: The excluded test: its code imports atom.real; it runs a script that imports
#: atom.other, and writes one into a scratch tree that imports atom.ghost.
GPU = '''import subprocess
import sys

import atom.real

RUN = """
import atom.other
"""
WRITTEN = """
from atom.ghost import main
"""


def test_gpu():
    subprocess.run([sys.executable, "-c", RUN], check=True)
'''
#: The CPU-gate test: it runs a script that imports atom.real.
CPU = '''import subprocess
import sys

RUN = """
import atom.real
"""


def test_cpu():
    subprocess.run([sys.executable, "-c", RUN], check=True)
'''


def _derived(tmp_path, gpu: str):
    """The script's run on a scratch tree whose excluded test is `gpu`, and
    the derived paths it wrote, None where it wrote none."""
    tree = tmp_path / "ATOM"
    scripts = tree / "scripts" / "compass"
    scripts.mkdir(parents=True)
    for name in ("regen_gpu_gate_triggers.sh", "_lib.sh"):
        shutil.copy(COMPASS / name, scripts / name)
    (scripts / "cpu_gate_exclude.txt").write_text("tests/test_gpu.py\n")
    (tree / "atom").mkdir()
    for name in ("__init__.py", "real.py", "other.py"):
        (tree / "atom" / name).write_text("")
    (tree / "tests").mkdir()
    (tree / "tests" / "test_gpu.py").write_text(gpu)
    (tree / "tests" / "test_cpu.py").write_text(CPU)
    # The script runs `python`: this one, which has pytest.
    path = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
    done = subprocess.run(
        ["bash", str(scripts / "regen_gpu_gate_triggers.sh")], cwd=tree,
        env={**os.environ, "PATH": path}, capture_output=True, text=True,
        timeout=600, check=False,
    )  # fmt: skip
    out = scripts / "gpu_gate_triggers.txt"
    if not out.exists():
        return done, None
    lines = out.read_text().splitlines()
    named = next(i for i, line in enumerate(lines) if line.startswith("# Block"))
    return done, [line for line in lines[:named] if not line.startswith("#")]


def test_a_string_only_reference_to_no_path_is_skipped_and_a_python_c_import_counts(
    tmp_path,
):
    """atom.ghost is skipped and named; atom.other, which only the excluded
    test's script imports, is a trigger; atom.real, which the CPU-gate test's
    script imports at its column 0, is covered."""
    done, derived = _derived(tmp_path, GPU)

    assert done.returncode == 0, done.stderr
    assert "skipped: 1 atom.* reference(s)" in done.stderr
    assert "sym\tatom.ghost.main" in done.stderr
    assert derived == ["atom/other.py"]


def test_a_reference_code_makes_to_no_path_still_refuses(tmp_path):
    gpu = GPU.replace("def test_gpu():\n", "def test_gpu():\n    import atom.gone\n")

    done, derived = _derived(tmp_path, gpu)

    assert done.returncode == 98, done.stderr
    assert "mod\tatom.gone" in done.stderr and derived is None
