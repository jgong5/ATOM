# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`scripts/compass/acceptance/standalone.sh` fails on a walked module that
loads `atom`, and refuses an `OUT` holding a `src` or `venv` it did not make.

The script runs as it is, copied into a planted tree whose `compass` is a
stand-in package. Its `python3` makes a real virtualenv without pip, whose
`python` takes `pip install <dir>` as a copy of the directory into the
virtualenv's site-packages and any other `pip install` as done, so nothing
reaches an index.
"""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/compass/acceptance/standalone.sh"
)

PYTHON3 = f"""#!/usr/bin/env bash
set -e
[ "$1 $2" = "-m venv" ]
"{sys.executable}" -m venv --without-pip "$3"
# bin/python links to the interpreter, and under an interpreter named python
# bin/python3 links to bin/python: moved aside, the stub written in its place
# neither overwrites the interpreter nor execs itself.
mv "$3/bin/python" "$3/bin/python.real"
cat > "$3/bin/python" <<'EOF'
#!/usr/bin/env bash
bin=$(dirname -- "$0")
if [ "$1 $2 $3" = "-m pip install" ]; then
    src=${{@: -1}}
    [ ! -d "$src" ] || cp -r "$src" "$("$bin/python.real" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    exit 0
fi
exec "$bin/python.real" "$@"
EOF
chmod +x "$3/bin/python"
"""

LOADS_ATOM = "import sys, types\nsys.modules['atom'] = types.ModuleType('atom')\n"


def planted(tmp_path):
    root = tmp_path / "tree"
    (root / "scripts/compass/acceptance").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts/compass/acceptance")
    for package in ("", "core", "cost", "pricing"):
        (root / "compass" / package).mkdir(parents=True, exist_ok=True)
        (root / "compass" / package / "__init__.py").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").write_text(PYTHON3)
    (bin_dir / "python3").chmod(0o755)
    return root, {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}


def run(root, env, out):
    # Its own session, so a timeout kills the script's children too.
    with subprocess.Popen(
        ["bash", str(root / "scripts/compass/acceptance/standalone.sh")],
        env={**env, "OUT": str(out)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as script:
        try:
            stdout, stderr = script.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(script.pid, signal.SIGKILL)
            raise
    return subprocess.CompletedProcess(script.args, script.returncode, stdout, stderr)


def test_a_rerun_in_its_own_out_checks_the_current_tree_and_names_a_loaded_atom(
    tmp_path,
):
    root, env = planted(tmp_path)
    out = tmp_path / "out"

    clean = run(root, env, out)
    assert clean.returncode == 0, clean.stderr
    assert clean.stdout.splitlines()[-1] == "STANDALONE_RC=0"
    assert "3 modules walked, 0 failed, atom modules: []" in clean.stdout

    (root / "compass/cost/loads_atom.py").write_text(LOADS_ATOM)
    dirty = run(root, env, out)

    assert dirty.returncode == 1, dirty.stderr
    assert dirty.stdout.splitlines()[-1] == "STANDALONE_RC=1"
    assert "4 modules walked, 0 failed, atom modules: ['atom']" in dirty.stdout


def test_an_out_holding_a_src_or_venv_no_run_made_is_refused_and_kept(tmp_path):
    root, env = planted(tmp_path)
    out = tmp_path / "project"
    for d in ("src", "venv"):
        (out / d).mkdir(parents=True)
        (out / d / "mine").write_text(d)

    done = run(root, env, out)

    assert done.returncode == 2
    assert done.stdout.splitlines()[-1] == "STANDALONE_RC=2"
    assert f"standalone: {out}/src was not made by this script" in done.stderr
    assert sorted(p.name for p in out.iterdir()) == ["src", "venv"]
    assert [(out / d / "mine").read_text() for d in ("src", "venv")] == [
        "src",
        "venv",
    ]
