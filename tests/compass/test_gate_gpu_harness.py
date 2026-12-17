# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`gate_gpu.sh`'s all scope imports the tree's own compass_harness, installed
as `gate_cpu.sh` installs it.

The case runs the real script over the throwaway tree of
``test_gate_gpu_verdict_through_pipe.py``, plus a stand-in ``compass_harness``
package and an aiperf stand-in. Nothing needs a driver or aiperf.
"""

import importlib.util
import os
import subprocess
import sys

import pytest
from test_gate_cpu_harness import PYPROJECT
from test_gate_gpu_verdict_through_pipe import BASH, GATE, _tree

pytestmark = pytest.mark.skipif(
    BASH is None or importlib.util.find_spec("setuptools") is None,
    reason="needs bash, and the gate builds compass_harness with --no-build-isolation",
)


def test_the_all_scope_imports_the_trees_own_compass_harness(tmp_path):
    root = _tree(tmp_path / "ATOM", "passed")
    package = root / "compass_harness" / "compass_harness"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (root / "compass_harness" / "pyproject.toml").write_text(PYPROJECT)
    (root / "aiperf.py").write_text("")
    (root / "tests" / "compass").mkdir()
    (root / "tests" / "compass" / "test_h.py").write_text(
        "import compass_harness\n\n\n"
        "def test_installed_copy():\n"
        "    assert '/site/compass_harness/' in (compass_harness.__file__ or '')\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("COMPASS_")}
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path)
    env["COMPASS_GPU_GATE_SCOPE"] = "all"
    out = subprocess.run(
        [BASH, "-c", f"{root / GATE} 2>&1"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert out.stdout.splitlines()[-1] == "GATE_GPU_RC=0 PASSED", out.stdout[-3000:]
    assert "harness: " in out.stdout, out.stdout[-3000:]
