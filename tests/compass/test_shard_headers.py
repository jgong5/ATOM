# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A model directory without weights takes each shard's safetensors header
from `shard_headers`, and a simulated start lacking one names it.

The checkpoint has two shards, one storing a layer's weight in BF16 and the
other a layer's as packed U8, and its index; the directory without weights
holds the index alone, as `hf download --exclude '*.safetensors'` leaves it.
"""

import http.server
import json
import os
import shutil
import struct
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_memory_readings import CONFIG_JSON
from test_run_lacking import _parsed, checked, lacked

from atom.config import QuantizationConfig
from atom.model_loader.weight_utils import unquantized_layer_keys
from compass.engines.atom.drive import runfile
from compass.engines.atom.drive.shard_headers import INDEX, TREE, main, missing

#: Each shard, the layer whose weight it stores, and its dtype.
SHARDS = {
    "model-00001-of-00002.safetensors": (
        "model.layers.0.self_attn.o_proj",
        torch.bfloat16,
    ),
    "model-00002-of-00002.safetensors": (
        "model.layers.1.self_attn.o_proj",
        torch.uint8,
    ),
}
#: The checkpoint's quantization, which the BF16 layer's header overrides.
HF = SimpleNamespace(
    torch_dtype=torch.bfloat16,
    quantization_config={
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
    },
)
REPO, REVISION, TOKEN = "org/model", "0123abcd", "hf_secret"
PROXIES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


def checkpoint(directory):
    """Write the checkpoint's shards and its index into `directory`."""
    directory.mkdir(exist_ok=True)
    weights = {}
    for shard, (layer, dtype) in SHARDS.items():
        save_file(
            {f"{layer}.weight": torch.ones(64, 64, dtype=dtype)}, directory / shard
        )
        weights[f"{layer}.weight"] = shard
    (directory / INDEX).write_text(json.dumps({"weight_map": weights}))
    return directory


def weightless(tmp_path):
    """The checkpoint in ``full`` and a directory holding its index alone."""
    full = checkpoint(tmp_path / "full")
    (tmp_path / "headers").mkdir()
    shutil.copy(full / INDEX, tmp_path / "headers")
    return full, tmp_path / "headers"


def header_end(path) -> int:
    """The byte past the safetensors header of the shard at `path`."""
    return 8 + struct.unpack("<Q", path.read_bytes()[:8])[0]


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hugging Face endpoint at ``HF_ENDPOINT`` serving the checkpoint in
    ``full`` as `REPO` at `REVISION`: each resolve redirects to its CDN, on
    another host, which answers a range with 206, or whole with the status the
    test sets; and the log of each request's host, path, range and token."""
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    for name in PROXIES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    full = tmp_path / "full"

    class Hub(http.server.BaseHTTPRequestHandler):
        log, status = [], 206

        def do_GET(self):
            seen = (self.headers["Host"], self.path, self.headers["Range"])
            Hub.log.append((*seen, self.headers["Authorization"]))
            resolve = f"/{REPO}/resolve/{REVISION}/"
            if self.path.startswith(resolve):
                cdn = f"localhost:{self.server.server_port}/cdn/"
                self.send_response(302)
                self.send_header("Location", f"http://{cdn}{self.path[len(resolve):]}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = (full / self.path.removeprefix("/cdn/")).read_bytes()
            first, last = map(int, self.headers["Range"][6:].split("-"))
            body = data[first : last + 1] if Hub.status == 206 else data
            self.send_response(Hub.status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    yield Hub
    server.shutdown()
    server.server_close()


def specs(model) -> list:
    """`QuantizationConfig(model=...)`'s spec of each layer the checkpoint stores."""
    config = QuantizationConfig(HF, model=str(model))
    return [config.get_layer_quant_config(layer) for layer, _ in SHARDS.values()]


@pytest.mark.parametrize("source", ["--from", "--repo"])
def test_the_headers_written_give_atom_the_checkpoint_s_unquantized_layers(
    tmp_path, hub, capsys, source
):
    full, headers = weightless(tmp_path)
    given = [str(full)] if source == "--from" else [REPO, "--revision", REVISION]
    assert missing(str(headers)) == sorted(SHARDS)

    main([str(headers), source, *given])

    assert unquantized_layer_keys(str(headers)) == {"layers.0.self_attn.o_proj"}
    assert unquantized_layer_keys(str(full)) == {"layers.0.self_attn.o_proj"}
    assert specs(headers) == specs(full)
    assert specs(full)[0] != specs(full)[1]
    for shard in SHARDS:
        assert (headers / shard).read_bytes() == (full / shard).read_bytes()[
            : header_end(full / shard)
        ]
    written = sum(header_end(full / shard) for shard in SHARDS)
    assert f"2 shard headers, {written} bytes" in capsys.readouterr().out
    assert missing(str(headers)) == []


def test_a_fetch_reads_no_tensor_byte_and_hands_the_cdn_no_token(tmp_path, hub):
    full, headers = weightless(tmp_path)

    main([str(headers), "--repo", REPO, "--revision", REVISION])

    endpoint = os.environ["HF_ENDPOINT"].removeprefix("http://")
    cdn = endpoint.replace("127.0.0.1", "localhost")
    resolved = [entry for entry in hub.log if "/resolve/" in entry[1]]
    served = [entry for entry in hub.log if entry[1].startswith("/cdn/")]
    assert len(resolved) == len(served) == 2 * len(SHARDS)
    assert {(host, token) for host, _, _, token in resolved} == {
        (endpoint, f"Bearer {TOKEN}")
    }
    assert {(host, token) for host, _, _, token in served} == {(cdn, None)}
    for _, path, ranged, _ in served:
        last = int(ranged.split("-")[1])
        assert last < header_end(full / path.removeprefix("/cdn/"))


def test_a_server_answering_200_refuses_and_writes_nothing(tmp_path, hub):
    _, headers = weightless(tmp_path)
    hub.status = 200

    with pytest.raises(ValueError, match="answered 200 to a range request, not 206"):
        main([str(headers), "--repo", REPO, "--revision", REVISION])

    assert sorted(p.name for p in headers.iterdir()) == [INDEX]


def test_a_simulated_start_lacking_a_header_names_it_and_the_command(tmp_path, capsys):
    shutil.copy(CONFIG_JSON, tmp_path / "config.json")
    checkpoint(tmp_path)
    absent, present = sorted(SHARDS, reverse=True)
    (tmp_path / absent).unlink()
    (tmp_path / present).write_bytes(
        (tmp_path / present).read_bytes()[: header_end(tmp_path / present)]
    )
    stub = tmp_path / "stub.json"
    stub.write_text("{}")
    refused = (
        f"--model {tmp_path}: no safetensors header of {absent}, which ATOM's "
        "quantization config reads"
    )
    made = (
        f"PYTHONPATH={TREE} python3 -m compass.engines.atom.drive.shard_headers {tmp_path} "
        "(--repo REPO [--revision REVISION] | --from CHECKPOINT)"
    )

    # ATOM's config is not patched: the check stops before it reads a header.
    assert checked(tmp_path, "--step-stub", str(stub)) == 1

    out = capsys.readouterr().out
    assert lacked(out) == ["model shard headers: missing"]
    assert f"  refused: {refused}\n  made by: {made}\n" in out
    args, atom_args = _parsed(tmp_path, "--step-stub", str(stub))
    with pytest.raises(ValueError) as built:
        runfile.build(args, atom_args)
    assert str(built.value) == f"{refused}; made by: {made}"
    with pytest.raises(ValueError) as paired:
        runfile.prefill_decode(
            args, ["--model", str(tmp_path / "none")], atom_args, "intra_node"
        )
    assert str(paired.value) == str(built.value)
    assert (TREE / "compass/engines/atom/drive/shard_headers.py").is_file()
