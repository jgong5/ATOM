# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What SGLang's operators command makes of a card's readings: it writes the median of
each row count's, every launch behind the kernel that only reads."""

import json
import sys
from collections import defaultdict
from types import SimpleNamespace as NS

import pytest
import torch

from compass.cost import node
from compass.engines.sglang import laws, operators
from compass.pricing.step import serve_record
from compass.pricing.step.step_linear import Operators

LAYERS, PRODUCT_S = 2, 1e-6
#: The key of the first operators file, as SGLang resolved its command's flags.
KEY = {
    "attention_backend": "aiter",
    "context_length": 262144,
    "decode_attention_backend": None,
    "decode_graphs": [1, 2, 4, 8, 12, 16],
    "device": "cuda",
    "disable_cuda_graph_padding": False,
    "disaggregation_mode": "null",
    "disaggregation_transfer_backend": "mooncake",
    "dtype": "auto",
    "engine": "sglang",
    "environment": {},
    "image": "sha256:a",
    "kv_cache_dtype": "auto",
    "model": "sha256:98b3",
    "page_size": 1,
    "prefill_attention_backend": None,
    "quantization": None,
    "tp_size": 1,
}
WIDTHS = {
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 12288,
}


@pytest.fixture
def command(monkeypatch, tmp_path):
    """The command on a card whose products take `PRODUCT_S` a row: what runs it, and
    what it launched, each launch's rows, its passes and the kernel ahead of it."""
    launched = []

    def timed(calls, passes, ahead=None):
        launched.extend((rows, passes, ahead()) for rows in calls)
        mid = passes // 2  # no pass takes a launch's seconds but the median one
        off = [0.01 * (i - mid) * (1 + 2 * (i > mid)) for i in range(passes)]
        return {rows: [PRODUCT_S * rows * (1 + x) for x in off] for rows in calls}

    def products(config, rows, step=None, layer=None):
        launches.config = config
        assert (layer.func, layer.keywords) == (print, {"otype": torch.bfloat16})
        return lambda n: None

    server = NS(resolve_once=lambda: None, tp_size=1)
    key, resolved = {**KEY}, NS(context_length=262144)
    for name, held_by in {
        "aiter.tuned_gemm": NS(tgemm=NS(mm=print)),
        "sglang.srt.arg_groups.overrides": NS(resolved_view=lambda args: resolved),
        "sglang.srt.environ": NS(envs=None),
        "sglang.srt.server_args": NS(prepare_server_args=lambda flags: server),
    }.items():
        monkeypatch.setitem(sys.modules, name, held_by)
    for name in "HIP_VISIBLE_DEVICES", "NCCL_CUMEM_ENABLE":
        monkeypatch.setenv(name, "")  # put back after `main` sets it
    monkeypatch.delenv("NCCL_CUMEM_ENABLE")
    monkeypatch.setattr(serve_record, "reader", lambda: "{} GB read".format)
    monkeypatch.setattr(laws, "key", lambda *_: {**key})
    monkeypatch.setattr(serve_record, "timed", timed)
    monkeypatch.setattr(serve_record, "products", products)
    monkeypatch.setattr(serve_record, "_card", lambda gpu: gpu)
    monkeypatch.setattr(node, "hip_visible", lambda gpus: "0")
    monkeypatch.setattr(node, "_device", lambda gpus: [{"bus": "80"}])
    monkeypatch.setattr("compass.cost.measure._platform", lambda gpus: defaultdict(str))
    monkeypatch.setattr("compass.cost.measure._quiet", lambda gpus, when: None)
    config = {"architectures": [operators.MODEL], "num_hidden_layers": LAYERS}
    config |= {"torch_dtype": "bfloat16"} | WIDTHS
    out = tmp_path / "operators.json"
    flags = ["--gpu", "1", "--host", "n", "--image", "sha256:a", "--rows", "3"]
    flags += ["--model", str(tmp_path), "--out", str(out)]

    def main(*more, **other):
        (tmp_path / "config.json").write_text(json.dumps(config | other))
        out.unlink(missing_ok=True)
        operators.main([*flags, *more])
        return json.loads(out.read_text())

    launches = NS(main=main, launched=launched, key=key, resolved=resolved)
    launches.server = server
    return launches


def test_the_command_writes_the_products_alone(command):
    told = command.main()
    assert {*told} == {"key", "node", "passes", "seconds", "operators"}
    assert told["passes"] == {"products": 9}
    # A decode step's products run in the step's own order, and are not timed here.
    products_s = [PRODUCT_S * n for n in (1, 2, 3)]
    assert told["operators"] == {"layers": LAYERS, "products_s": products_s}
    assert Operators(told["operators"]).seconds(3) == LAYERS * products_s[-1]
    # Each is behind the kernel that only reads.
    assert command.launched == [(n, 9, "8 GB read") for n in (1, 2, 3)]
    # They are the same on either server of a pair, so the file holds for both.
    assert {*KEY} - {*told["key"]} == {"disaggregation_mode"}


def test_a_tp_ranks_products_are_timed_at_its_width(command, monkeypatch, capsys):
    command.server.tp_size = command.key["tp_size"] = 2
    assert command.main()["key"]["tp_size"] == 2
    assert {k: command.config[k] for k in WIDTHS} == {
        k: v // 2 for k, v in WIDTHS.items()
    }
    monkeypatch.setattr(serve_record, "reader", lambda: pytest.fail("card opened"))
    with pytest.raises(SystemExit):
        command.main(num_key_value_heads=1)
    assert "does not divide num_key_value_heads, 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, value",
    [
        ("device", "cpu"),
        ("dtype", "float32"),
        ("kv_cache_dtype", "fp8_e4m3"),
        ("quantization", "fp8"),
        ("attention_backend", "triton"),
        ("prefill_attention_backend", "triton"),
        ("decode_attention_backend", "triton"),
        ("page_size", 16),
        ("dp_size", 2),
        ("disaggregation_mode", "prefill"),
        ("disaggregation_transfer_backend", "nixl"),
        ("json_model_override_args", '{"num_hidden_layers": 4}'),
        ("environment", {"SGLANG_USE_AITER": "0"}),
    ],
)
def test_a_server_of_other_kernels_than_those_timed_is_refused_by_name(
    command, monkeypatch, capsys, name, value
):
    monkeypatch.setattr(serve_record, "reader", lambda: pytest.fail("card opened"))
    command.key[name] = value
    with pytest.raises(SystemExit):
        command.main()
    assert f"not what is timed: {({name: value})}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags, config, context, told",
    [
        (["--rows", "0"], {}, 1, "one row or more"),
        (["--out", "/no/such/file"], {}, 1, "/no/such, which is no directory"),
        ([], {}, None, "--context-length"),
        ([], {"architectures": ["Other"]}, 1, "not a Qwen3ForCausalLM"),
        ([], {"dtype": "float16"}, 1, "not in plain bfloat16"),
        ([], {"quantization_config": {"bits": 8}}, 1, "not in plain bfloat16"),
    ],
)
def test_a_command_that_cannot_end_is_refused_before_the_card(
    command, monkeypatch, capsys, flags, config, context, told
):
    monkeypatch.setattr(serve_record, "reader", lambda: pytest.fail("card opened"))
    command.resolved.context_length = context
    with pytest.raises(SystemExit):
        command.main(*flags, **config)
    assert told in capsys.readouterr().err


def test_a_server_whose_flags_name_no_device_is_timed(command):
    del command.key["device"]
    assert command.main()["operators"]
