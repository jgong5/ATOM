# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`scripts/compass/acceptance/mvp_env.sh` copies the package files an engine's
fork changes into the container, skips its root tests and refuses any other.

The script runs as it is. `docker` on PATH is a stub, which keeps what is copied
over the package, and git reads a local repository in place of both on GitHub.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/compass/acceptance/mvp_env.sh"
DOCKER = """#!/bin/bash
[[ "$1 $2" != "cp "*/overlay/. ]] || cp -r "$2" "$(dirname "$0")/../copied"
"""


@pytest.mark.parametrize("engine, tests", [("vllm", "tests"), ("sglang", "test")])
@pytest.mark.parametrize("refused", [None, "scripts/a.py"])
def test_only_the_forks_package_files_are_copied(tmp_path, engine, tests, refused):
    release = re.search(
        rf"upstream=(\S+/{engine}) tag=(\S+) src=(\S+)", SCRIPT.read_text()
    )
    upstream, tag, src = release.groups()
    # A test directory of the package's own, as SGLang has, is part of the package.
    changed = [f"{src}{tests}/a.py", f"{tests}/unit/test_a.py", refused]
    repo, docker = tmp_path / "repo", tmp_path / "bin/docker"
    config = [("user.name", "a"), ("user.email", "a")]
    for url in (upstream, f"https://github.com/jgong5/{engine}"):
        config.append((f"url.{repo}.insteadOf", url))
    env = {**os.environ, "PATH": f"{docker.parent}:{os.environ['PATH']}"}
    env["GIT_CONFIG_COUNT"] = str(len(config))
    for i, (key, value) in enumerate(config):
        env |= {f"GIT_CONFIG_KEY_{i}": key, f"GIT_CONFIG_VALUE_{i}": value}
    docker.parent.mkdir()
    docker.write_text(DOCKER)
    docker.chmod(0o755)

    def git(*args):
        subprocess.run(["git", "-C", repo, *args], env=env, check=True)

    repo.mkdir()
    git("init", "-q", "-b", "compass")
    git("commit", "-q", "--allow-empty", "-m", "release")
    git("tag", tag)
    for path in filter(None, changed):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).touch()
    git("add", ".")
    git("commit", "-q", "-m", "fork")

    run = subprocess.run(
        ["bash", SCRIPT, engine], env=env, capture_output=True, text=True, check=False
    )
    assert run.returncode == (1 if refused else 0), run.stderr
    if refused:
        assert f"compass changes {refused} (A)" in run.stderr
    else:
        copied = tmp_path / "copied"
        files = [str(p.relative_to(copied)) for p in copied.rglob("*") if p.is_file()]
        assert files == [f"{tests}/a.py"]
