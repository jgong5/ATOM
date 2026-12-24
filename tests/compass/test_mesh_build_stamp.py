# SPDX-License-Identifier: MIT
"""atomesh's build stamp follows the git state at every incremental build.

`atom/mesh/build.rs` embeds the git commit, the status and the ids of its source in
the binary, and `compass/engines/atom/run` refuses a router whose stamp is not clean
or not the tree's. The test builds a small crate with that build script and
`src/version.rs`, which prints the stamp, at `atom/mesh` in a git
repository of its own that also holds the ATOM protos the script compiles
(upstream's protox step, at their repository paths), and reads the stamp back
after each change. Skips where cargo cannot resolve the script's build
dependencies offline.
"""

import os
import pathlib
import re
import shutil
import subprocess

import pytest

MESH = pathlib.Path(__file__).resolve().parents[2] / "atom" / "mesh"
#: The protos build.rs compiles, by their paths under the repository root.
PROTOS = (
    "atom/model_engine/zmq_protocol/engine_v1.proto",
    "atom/entrypoints/grpc/atom_grpc.proto",
)

CARGO_TOML = """\
[package]
name = "stamp"
version = "0.1.0"
edition = "2021"

[features]
ext-proc = []

[build-dependencies]
tonic-prost-build = "0.14"
protox = "0.9"
chrono = { version = "0.4", features = ["clock"] }
toml = "0.9"
"""

MAIN_RS = """\
#[allow(dead_code)]
mod version;

fn main() {
    println!("{}", version::get_verbose_version_string());
}
"""


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_an_incremental_build_restamps_after_an_edit_and_after_a_commit(tmp_path):
    if not (shutil.which("cargo") and shutil.which("git")):
        pytest.skip("no cargo or git here")
    repo, crate = tmp_path, tmp_path / "atom" / "mesh"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(CARGO_TOML)
    (crate / "src" / "main.rs").write_text(MAIN_RS)
    for name in ("build.rs", "src/version.rs"):
        shutil.copy(MESH / name, crate / name)
    for proto in PROTOS:
        (repo / proto).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(MESH.parents[1] / proto, repo / proto)
    if (MESH / "Cargo.lock").exists():
        shutil.copy(MESH / "Cargo.lock", crate / "Cargo.lock")
    (repo / ".gitignore").write_text("target/\nCargo.lock\n")
    resolved = subprocess.run(
        ["cargo", "metadata", "--offline", "--format-version", "1"],
        cwd=crate,
        capture_output=True,
        check=False,
        timeout=600,
    )
    if resolved.returncode:
        pytest.skip("cargo cannot resolve build.rs's dependencies offline here")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")

    def stamp():
        """The built binary's (commit, status), and whether build.rs ran; its
        source ids are HEAD's."""
        run = subprocess.run(
            ["cargo", "run", "--offline", "-v"],
            cwd=crate,
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
        )
        *built, source = re.findall(
            r"^\s*Git (?:Commit|Status|Source): (.*)", run.stdout, re.MULTILINE
        )
        paths = ("atom/mesh", *PROTOS)
        ids = _git(repo, "rev-parse", *(f"HEAD:{path}" for path in paths))
        assert source == ids.replace("\n", " ")
        return tuple(built), "build-script-build`" in run.stderr

    first = _git(repo, "rev-parse", "--short", "HEAD")
    assert stamp() == ((first, "clean"), True)
    assert stamp() == ((first, "clean"), False), "nothing changed, build.rs reran"

    (crate / "src" / "probe.txt").write_text("probe\n")
    assert stamp() == ((first, "dirty"), True)

    (repo / "elsewhere.txt").write_text("outside the crate\n")
    _git(repo, "add", "atom/mesh")
    _git(repo, "commit", "-q", "-m", "second")
    second = _git(repo, "rev-parse", "--short", "HEAD")
    assert second != first
    assert stamp() == ((second, "clean"), True)

    index = repo / ".git" / "index"
    written = index.stat().st_mtime_ns
    os.utime(repo / ".gitignore")
    _git(repo, "status")
    assert index.stat().st_mtime_ns != written, "git status left the index alone"
    assert stamp() == ((second, "clean"), False), "git status reran build.rs"

    with open(repo / PROTOS[1], "a") as proto:
        proto.write("// edited\n")
    assert stamp() == ((second, "dirty"), True)
