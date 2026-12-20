# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The frontend's event loop is `compass.core.loop`, which loads no engine:
importing it brings in no `atom` module and nothing of Compass outside
`compass.core`, and `atom.utils.compass_loop` is the same module under its old
name."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

from atom.utils import compass_loop
from compass.core import loop

ROOT = Path(__file__).resolve().parents[3]


def test_the_old_name_is_the_core_loop():
    assert compass_loop is loop
    assert compass_loop.CompassEventLoop is loop.CompassEventLoop


def test_importing_the_core_loop_loads_no_atom_module():
    script = textwrap.dedent("""
        import sys

        import compass.core.loop

        print(sorted(
            name for name in sys.modules
            if name.partition(".")[0] == "atom"
            or name.startswith("compass.") and not name.startswith("compass.core")
        ))
        """)
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "[]"
