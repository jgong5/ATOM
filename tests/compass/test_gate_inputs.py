# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The scenario cases' inputs in the CPU gates.

`gate_inputs.sh build` writes each input `gate_inputs.txt` lists, every file it
lists and each shard the index names as its header alone; `check` refuses an
input that is not so; ATOM's config resolves a built input with no driver,
reading its shard headers; and both CPU gates refuse, before pytest, an input
`check` refuses and an `ATOMESH` that `router_binary` refuses.

Each case runs the real scripts in a throwaway tree whose `atom` is this tree's,
against a stand-in for the Hugging Face Hub on this host, which answers a range
request as the Hub does, and an `hf` that copies a listed file from it as `hf
download` writes it, leaving out one the revision lacks. Nothing needs a driver
or the network.
"""

import functools
import http.server
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")
GATE_INPUTS = "scripts/compass/gate_inputs.sh"
REV = "0123456789abcdef0123456789abcdef01234567"
INDEX = "model.safetensors.index.json"
#: Each shard's one tensor and the dtype it is stored in.
SHARDS = {
    "model-00001-of-00002.safetensors": (
        "model.layers.0.self_attn.o_proj.weight",
        "BF16",
    ),
    "model-00002-of-00002.safetensors": (
        "model.layers.0.self_attn.q_proj.weight",
        "F8_E4M3",
    ),
}
FILES = ["config.json", "tokenizer_config.json", INDEX]
LINE = f"ATOM_COMPASS_SLICE_MODEL org/tiny {REV} {' '.join(FILES)}"

pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


class _Hub(http.server.SimpleHTTPRequestHandler):
    """Its directory, served as the Hub serves a resolve URL: a range request
    is answered 206 with the bytes it asks for."""

    def do_GET(self):
        try:
            body = Path(self.translate_path(self.path)).read_bytes()
        except OSError:
            self.send_error(404)
            return
        if ask := self.headers.get("Range"):
            first, last = map(int, ask.removeprefix("bytes=").split("-"))
            body = body[first : last + 1]
        self.send_response(206 if ask else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _shard(name, dtype) -> bytes:
    header = {name: {"dtype": dtype, "shape": [2, 2], "data_offsets": [0, 8]}}
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + bytes(8)


@pytest.fixture
def hub(tmp_path):
    """The endpoint of a stand-in Hub holding org/tiny at REV: Qwen3-0.6B's
    config quantized to FP8, a tokenizer config, the index and its shards."""
    files = tmp_path / "hub" / "org" / "tiny" / "resolve" / REV
    files.mkdir(parents=True)
    config = json.loads((REPO / "tests/compass/qwen3_0_6b_config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    (files / "config.json").write_text(json.dumps(config))
    (files / "tokenizer_config.json").write_text("{}")
    for shard, (name, dtype) in SHARDS.items():
        (files / shard).write_bytes(_shard(name, dtype))
    weight_map = {name: shard for shard, (name, _) in SHARDS.items()}
    (files / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "hf").write_text(HF.format(sys.executable, tmp_path / "hub"))
    (tmp_path / "bin" / "hf").chmod(0o755)
    handler = functools.partial(_Hub, directory=str(tmp_path / "hub"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


#: `hf download REPO FILE... --revision REV --local-dir DEST`, from the hub.
HF = """#!{}
import shutil, sys
from pathlib import Path
_, repo, *files, _, rev, _, dest = sys.argv[1:]
for name in files:
    if (src := Path("{}", repo, "resolve", rev, name)).is_file():
        shutil.copy(src, Path(dest, name))
"""


def _tree(tmp_path, line=LINE):
    """A tree of this tree's scripts, `atom` and `compass`, its list holding
    `line`."""
    root = tmp_path / "ATOM"
    shutil.copytree(
        REPO / "scripts" / "compass",
        root / "scripts" / "compass",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (root / "atom").symlink_to(REPO / "atom")
    (root / "compass").symlink_to(REPO / "compass")
    (root / "scripts" / "compass" / "gate_inputs.txt").write_text(line + "\n")
    return root


def _run(root, *argv, **env):
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("COMPASS_", "ATOM_COMPASS_", "HF_")) and k != "ATOMESH"
    }
    bins = [str(root.parent / "bin"), os.path.dirname(sys.executable)]
    clean["PATH"] = os.pathsep.join([*bins, clean["PATH"]])
    clean["GIT_CEILING_DIRECTORIES"] = str(root.parent)
    clean["HF_HOME"] = str(root.parent / "hf")
    clean["NO_PROXY"] = clean["no_proxy"] = "127.0.0.1"
    return subprocess.run(
        [BASH, *argv],
        cwd=root,
        env={**clean, **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


def _build(root, out, endpoint):
    """`gate_inputs.sh build OUT` in the tree `root`, fetching from `endpoint`."""
    built = _run(root, GATE_INPUTS, "build", str(out), HF_ENDPOINT=endpoint)
    assert built.returncode == 0, built.stdout + built.stderr
    return built


def test_a_build_writes_each_listed_file_and_each_shard_as_its_header_alone(
    tmp_path, hub
):
    root = _tree(tmp_path)
    _build(root, tmp_path / "inputs", hub)
    model = tmp_path / "inputs" / "org" / "tiny"
    source = tmp_path / "hub" / "org" / "tiny" / "resolve" / REV
    for name in FILES:
        assert (model / name).read_bytes() == (source / name).read_bytes(), name
    for shard in SHARDS:
        whole = (source / shard).read_bytes()
        header = 8 + struct.unpack("<Q", whole[:8])[0]
        assert header < len(whole)
        assert (model / shard).read_bytes() == whole[:header], shard
    check = _run(root, GATE_INPUTS, "check", str(tmp_path / "inputs"))
    assert check.returncode == 0, check.stderr
    assert check.stdout == f"ATOM_COMPASS_SLICE_MODEL={model}\n"
    again = _build(root, tmp_path / "inputs", hub)
    assert f"kept:  {model}" in again.stdout


def test_a_build_refuses_a_listed_file_the_revision_lacks(tmp_path, hub):
    root = _tree(tmp_path, LINE + " absent.json")
    built = _run(root, GATE_INPUTS, "build", str(tmp_path / "in"), HF_ENDPOINT=hub)
    assert built.returncode == 1, built.stdout + built.stderr
    assert f"gate_inputs: org/tiny at {REV} has no absent.json" in built.stderr


SPOILED = {
    "a-listed-file": (
        lambda model, root: (model / "tokenizer_config.json").unlink(),
        "lacks tokenizer_config.json",
    ),
    "a-shard-header": (
        lambda model, root: (model / next(iter(SHARDS))).write_bytes(bytes(4)),
        f"lacks the safetensors header of 1 shard(s), first {next(iter(SHARDS))}",
    ),
    "unbuilt": (
        lambda model, root: (model / ".compass-input").unlink(),
        "is unbuilt",
    ),
    "another-line": (
        lambda model, root: (root / "scripts/compass/gate_inputs.txt").write_text(
            LINE.replace(REV, "f" * 40) + "\n"
        ),
        f"was built from another line of gate_inputs.txt: {LINE}",
    ),
}


@pytest.mark.parametrize("spoil", SPOILED)
def test_check_refuses_an_input_naming_what_is_wrong(tmp_path, hub, spoil):
    root = _tree(tmp_path)
    _build(root, tmp_path / "inputs", hub)
    model = tmp_path / "inputs" / "org" / "tiny"
    change, named = SPOILED[spoil]
    change(model, root)
    check = _run(root, GATE_INPUTS, "check", str(tmp_path / "inputs"))
    print(check.stderr)
    assert check.returncode == 1 and check.stdout == ""
    assert f"gate_inputs: ATOM_COMPASS_SLICE_MODEL: {model} {named}" in check.stderr


def test_atoms_config_resolves_a_built_input_with_no_driver_from_its_headers(
    tmp_path, hub
):
    from compass.engines.atom.drive.run import _config

    _build(_tree(tmp_path), tmp_path / "inputs", hub)
    config = _config(["--model", str(tmp_path / "inputs/org/tiny")], "gfx950")
    assert config.hf_config.model_type == "qwen3"
    quant = config.quant_config
    # o_proj is stored plain, which only its shard's header says.
    plain = quant.get_layer_quant_config("model.layers.0.self_attn.o_proj")
    fp8 = quant.get_layer_quant_config("model.layers.0.self_attn.q_proj")
    print("o_proj:", plain.quant_dtype, "q_proj:", fp8.quant_dtype)
    assert plain.quant_dtype == quant.torch_dtype != fp8.quant_dtype


def _atomesh(tmp_path, status) -> str:
    """A stand-in for atomesh that prints `--version-verbose` as atomesh does."""
    exe = tmp_path / "bin" / "atomesh"
    exe.parent.mkdir(exist_ok=True)
    exe.write_text(
        f"#!/bin/sh\nprintf 'Git Commit: 0123456\\nGit Status: {status}\\n'\n"
    )
    exe.chmod(0o755)
    return str(exe)


@pytest.mark.parametrize("gate", ["gate_cpu.sh", "gate_targeted.sh"])
def test_a_cpu_gate_refuses_a_refused_input_or_atomesh_before_pytest(
    tmp_path, hub, gate
):
    root = _tree(tmp_path)
    _build(root, tmp_path / "inputs", hub)
    env = {"COMPASS_GATE_INPUTS": str(tmp_path / "inputs")}
    env["ATOMESH"] = _atomesh(tmp_path, "dirty")
    out = _run(root, f"scripts/compass/{gate}", **env)
    verdict = out.stdout.splitlines()[-1]
    print(verdict)
    assert out.returncode == 92, out.stdout + out.stderr
    assert "input:  ATOM_COMPASS_SLICE_MODEL=" in out.stdout
    assert "-- ATOMESH, ValueError: router binary" in verdict
    assert verdict.endswith(
        "was built from an uncommitted tree; rebuild it; nothing was run"
    )
    (tmp_path / "inputs/org/tiny/config.json").unlink()
    out = _run(root, f"scripts/compass/{gate}", **env)
    verdict = out.stdout.splitlines()[-1]
    print(verdict)
    assert out.returncode == 92, out.stdout + out.stderr
    assert "is refused: ATOM_COMPASS_SLICE_MODEL: " in verdict
    assert "lacks config.json; nothing was run" in verdict


def test_the_cpu_gate_on_a_scenario_tree_refuses_without_the_inputs_naming_each(
    tmp_path,
):
    root = _tree(tmp_path)
    (root / "tests/compass").mkdir(parents=True)
    (root / "tests/compass/test_scenario.py").write_text(
        "# reads ATOM_COMPASS_SLICE_MODEL\n"
    )
    out = _run(root, "scripts/compass/gate_cpu.sh", ATOMESH=_atomesh(tmp_path, "dirty"))
    verdict = out.stdout.splitlines()[-1]
    print(verdict)
    assert out.returncode == 92, out.stdout + out.stderr
    assert "-- ATOMESH, ValueError: router binary" in verdict
    assert "rebuild it; COMPASS_GATE_INPUTS is unset;" in verdict
    assert verdict.endswith("; nothing was run")
    assert "input:" not in out.stdout and "pytest:" not in out.stdout
