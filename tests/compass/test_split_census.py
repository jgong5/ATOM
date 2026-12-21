# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""scripts/compass/split_census.py on a toy tree: each part of a tool module."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/compass/split_census.py"

TREE = {
    "compass/__init__.py": "",
    "compass/tools/drive/__init__.py": "",
    "compass/engines/atom/__init__.py": "",
    "compass/engines/atom/drive/__init__.py": "",
    "compass/engines/atom/drive/mix.py": (
        "import atom.config\n\n\n"
        "def bound():\n    return atom.config.X\n\n\n"
        "def helper():\n    return 1\n\n\n"
        "def free():\n    return 2\n\n\n"
        "def shared():\n    return 3\n\n\n"
        'if __name__ == "__main__":\n    free()\n'
    ),
    "compass/engines/atom/drive/names.py": "STEPS = 4\n",
    # `assist` is read only by a __main__ block that reads an ATOM-bound
    # definition; `main` is read by the ATOM side and by the CLI's dispatch.
    "compass/engines/atom/drive/cmd.py": (
        "import atom.config\n\n\n"
        "def bound():\n    return atom.config.X\n\n\n"
        "def assist():\n    return 5\n\n\n"
        "def main():\n    return 6\n\n\n"
        'if __name__ == "__main__":\n    bound()\n    assist()\n'
    ),
    "compass/engines/atom/run.py": (
        "from compass.engines.atom.drive.cmd import main\n"
        "from compass.engines.atom.drive.mix import helper\n"
        "from compass.engines.atom.drive.names import STEPS\n\n\n"
        "def go():\n    return helper() + STEPS + main()\n"
    ),
    "compass/tools/cli.py": 'COMMANDS = {"cmd": ("atom.compass.drive.cmd", "doc")}\n',
    "atom/compass/moved.py": (
        'MOVED = {"atom.compass.drive.cmd": "compass.engines.atom.drive.cmd"}\n'
    ),
    "compass/cost/user.py": (
        "from compass.engines.atom.drive.mix import shared\n\n\n"
        "def use():\n    return shared()\n"
    ),
}


def test_parts(tmp_path):
    for path, text in TREE.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path), "drive"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    mix = out.index("drive/mix.py: stay 4, below 2, tools 2")
    assert out[mix + 1 : mix + 5] == [
        "  stay     2 bound compass/engines/atom/drive/mix.py",
        "  stay     2 helper compass/engines/atom/drive/mix.py",
        "  tools    2 free compass/tools/drive/mix.py",
        "  below    2 shared no home named",
    ]
    # A module keeping name assignments alone sends them below.
    assert "  below    1 STEPS no home named" in out
    # A __main__ block reading an ATOM-bound definition is an ATOM-side reader;
    # the CLI's dispatch of a `main` is a tools-side one.
    cmd = out.index("drive/cmd.py: stay 4, below 2, tools 0")
    assert out[cmd + 1 : cmd + 4] == [
        "  stay     2 bound compass/engines/atom/drive/cmd.py",
        "  stay     2 assist compass/engines/atom/drive/cmd.py",
        "  below    2 main no home named",
    ]
    assert out[-1] == "total: stay 8, below 5, tools 2"
