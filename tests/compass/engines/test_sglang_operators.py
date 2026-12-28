# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What SGLang's operators command makes of a card's readings: from launches that take
what stated costs give, it writes those costs, and every one is behind the kernel that
only reads."""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from compass.cost import node
from compass.engines.sglang import laws, operators
from compass.engines.sglang.operators import ENGINES, KV_HEADS, OWN, TOKENS
from compass.pricing.step import serve_record
from compass.pricing.step.attention_walk import Decode, Prompt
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
TILE = (5e-6, 2.2e-6, 0.08e-6, 9.4e-6, 1.7e-6, 0.6e-6)
SHORT = (TILE[0], 2.8e-6, 0.054e-6, 8.7e-6, 1.1e-6, TILE[5])
PROMPT = {
    "tiles": {
        str(n): dict(zip(Prompt.COSTS, c)) for n, c in ((64, SHORT), (128, TILE))
    },
    "speeds": [0.8, 0.6],
    "spread": 1e-6,
}
LOAD = np.array([1.0, 1.1, 1.2, 1.3, 1.6]) * 1e-6
DECODE = {
    "tokens": [*TOKENS],
    "load": LOAD.tolist(),
    # With three groups a unit's first token has its next load behind two others'.
    "rest": [[3e-6] * 5, [3.2e-6] * 5, [2e-6, 2.1e-6, 2.1e-6, 2.1e-6, 2.1e-6]],
    "places": {"160": 3, "248": 2, "352": 1},
    "registers": 160,
    "partitions": {"16": 4096, "128": 32768, "1024": 262144},
    "units_loading": [5, 10, 20, 40, 80],
    "factor": [1, 1.1, 1.3, 1.8, 2.9],
    "reduce": {
        str(count): {
            "partitions": [*at],
            # The first reading of each is under the other build's.
            "one_row": [0, *(1e-8 * p for p in at[1:])],
            "rows_32": [0, *(2e-8 * p for p in at[1:])],
        }
        for count, at in operators.LENGTHS.items()
    },
    "row": 5e-8,
    "returning_die": 4e-9,
    "returning_place": 8e-8,
    "launch": 5e-6,
}


def _case_s(kind, *at):
    """The seconds of a launch of `cases` by `DECODE`."""
    each = KV_HEADS / 5
    if kind == "rate":
        build, tokens, rows = at
        load, one, two = (x[TOKENS.index(tokens)] for x in (LOAD, *DECODE["rest"][:2]))
        ends = {"served": load, "248": (load + two) / 2, "352": load + one}
        return 1e-5 + rows * each * ends[build]
    if kind == "long":
        n, partitions = at
        factor = DECODE["factor"][operators.LOADING.index(n)]
        return 1e-5 + partitions * each * LOAD[-1] * factor
    if kind == "returning":
        build, count = at
        die, place = DECODE["returning_die"] / 4, DECODE["returning_place"] / 80
        return 1e-5 + count * 32 * KV_HEADS * (die if build == "served" else place)
    if kind == "alike":  # the server's build has its reduce kernel's rows in it
        build, rows = at
        return 1e-5 + rows * (DECODE["row"] if build == "brief" else 9e-8)
    if kind == "reduce":
        build, count, rows, held = at
        told = DECODE["reduce"][str(count)]
        reduce = told["one_row" if rows == 1 else "rows_32"]
        took = reduce[told["partitions"].index(held)] or -1e-7
        return 1e-5 + took * (build == "served")
    return 1e-5


def _seconds(key):
    if isinstance(key, int):
        return PRODUCT_S * key
    kind, *at = key
    if kind == "prompt":
        return Prompt(PROMPT).seconds(at[0], operators.HEADS, at[1])
    if kind == "step":
        return LAYERS * 4e-6 * at[0]
    if kind == "alone":
        contexts, count = at
        costs = DECODE | {"partitions": {str(count): max(contexts)}}
        own = Decode(costs).seconds(contexts, KV_HEADS)
        return _seconds(("step", len(contexts))) + LAYERS * own
    return _case_s(*key)


def _marks(tokens, count, rows):
    """What a recording build writes of a launch whose first engine keeps 15 groups:
    each starts as the one ahead at its place ends."""
    load, rest = (
        round(x[TOKENS.index(tokens)] * 1e8) for x in (LOAD, DECODE["rest"][2])
    )
    # Above two loads, a third group's keys would wait for the two others'.
    rest += 100 * (tokens == 1)
    marks = torch.zeros(KV_HEADS, count, rows, 4, 4, dtype=torch.int64)
    turn = torch.arange(KV_HEADS * rows // ENGINES).reshape(KV_HEADS, 1, -1, 1)
    start = 1000 + turn // 15 * (load + rest) + turn % 15
    marks[:, :, ::ENGINES, :, 0] = start
    marks[:, :, ::ENGINES, :, 3] = start + load
    marks[:, :, ::ENGINES, :, 1] = start + load + rest
    return marks


def _record(run):
    """The groups of `RECORDED` in a run's passes: 100 us alone, 1 us more or less by
    the engine, and in the last launch the older five of an engine's ten and the five
    that join them. The runs' speeds are around `PROMPT`'s."""
    out, (older, younger) = [], np.array(PROMPT["speeds"]) + (run - 1) / 20
    for requests, _ in operators.RECORDED:
        i = np.arange(operators.HEADS * len(requests))
        took = 10000 + 100 * np.where(i % ENGINES < 8, 1, -1)
        start = i // ENGINES // 5 * 10
        if (requests, 0) == OWN[1]:
            shared = took / older
            took = np.where(start == 0, shared, took + (1 - younger) * shared)
        place = i % 4, i % ENGINES // 4, i // ENGINES % 5
        launch = np.stack((start, start + took, *place), 1).round().astype(int)
        out.append(np.stack([launch] * operators.RUN_PASSES))
    return out


@pytest.fixture
def command(monkeypatch, tmp_path):
    """The command on a card whose launches take `_seconds`: what runs it, and what it
    launched, each launch's key and the kernel ahead of it."""
    launched, held = [], {"served": 160, "248": 248, "352": 352}

    def timed(calls, passes, ahead=None):
        launched.extend((key, ahead) for key in calls)
        mid = passes // 2  # no pass takes a launch's seconds but the median one
        off = [0.01 * (i - mid) * (1 + 2 * (i > mid)) for i in range(passes)]
        return {key: [_seconds(key) * (1 + x) for x in off] for key in calls}

    def products(config, rows, step=None, layer=None):
        assert (layer.func, layer.keywords) == (print, {"otype": torch.bfloat16})
        return lambda n: None

    def decodes(now):
        def launch(contexts, count, build="served", own=ENGINES):
            marks = build.endswith("m") and _marks(contexts[0], count, len(contexts))
            return lambda: None, marks

        return launch

    def run(command, env, check):
        out, n = re.search(r"record\('(.*)', (\d)\)", command[-1]).groups()
        np.savez(out, *_record(int(n)))

    backend = type("Backend", (), {})
    buckets = [(0, most, int(n)) for n, most in DECODE["partitions"].items()]
    backend._build_decode_partition_buckets = lambda self: buckets
    server = NS(resolve_once=lambda: None)
    key, resolved = {**KEY}, NS(context_length=262144)
    for name, held_by in {
        "aiter.tuned_gemm": NS(tgemm=NS(mm=print)),
        "sglang.srt.arg_groups.overrides": NS(resolved_view=lambda args: resolved),
        "sglang.srt.environ": NS(envs=None),
        "sglang.srt.layers.attention.aiter_backend": NS(AiterAttnBackend=backend),
        "sglang.srt.server_args": NS(prepare_server_args=lambda flags: server),
    }.items():
        monkeypatch.setitem(sys.modules, name, held_by)
    for name in ("HIP_VISIBLE_DEVICES", "AITER_ROOT_DIR", "AITER_JIT_DIR"):
        monkeypatch.setenv(name, "")  # put back after `main` sets it
    built = ["served"], lambda build, loops: held[build]
    monkeypatch.setattr(operators, "decoders", lambda *_: built)
    monkeypatch.setattr(operators, "decodes", decodes)
    monkeypatch.setattr(operators, "prompts", lambda: lambda *launch: (None, None))
    monkeypatch.setattr(operators, "reader", lambda times=1: f"{times} GB read")
    monkeypatch.setattr(operators, "recorder", lambda folder: {})
    monkeypatch.setattr(operators, "subprocess", NS(run=run))
    monkeypatch.setattr(laws, "key", lambda *_: key)
    monkeypatch.setattr(serve_record, "timed", timed)
    monkeypatch.setattr(serve_record, "products", products)
    monkeypatch.setattr(serve_record, "_card", lambda gpu: gpu)
    units = {"dies": 4, "engines": 4, "units": 5}
    monkeypatch.setattr(serve_record, "card_counts", lambda gpu: units)
    monkeypatch.setattr(node, "hip_visible", lambda gpus: "0")
    monkeypatch.setattr(node, "_device", lambda gpus: [{"bus": "80"}])
    monkeypatch.setattr("compass.cost.measure._platform", lambda gpus: defaultdict(str))
    monkeypatch.setattr("compass.cost.measure._quiet", lambda gpus, when: None)
    config = {"architectures": [operators.MODEL], "num_hidden_layers": LAYERS}
    config |= {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
    config |= {"torch_dtype": "bfloat16"}
    out = tmp_path / "operators.json"
    flags = ["--gpu", "1", "--host", "n", "--image", "sha256:a", "--rows", "3"]
    flags += ["--model", str(tmp_path), "--out", str(out), "--build", str(tmp_path)]

    def main(*more, **other):
        (tmp_path / "config.json").write_text(json.dumps(config | other))
        out.unlink(missing_ok=True)
        operators.main([*flags, *more])
        return json.loads(out.read_text())

    return NS(main=main, launched=launched, held=held, key=key, resolved=resolved)


def _flat(told):
    if isinstance(told, dict):
        return [x for key in sorted(told) for x in _flat(told[key])]
    return [x for one in told for x in _flat(one)] if isinstance(told, list) else [told]


def test_the_command_writes_the_costs_its_launches_take(command):
    told = command.main()["operators"]
    prompt, decode = told["attention_s"]["prompt"], told["attention_s"]["decode"]
    for name, by in (("tiles", 1e-2), ("speeds", 1e-3), ("spread", 1e-6)):
        assert _flat(prompt[name]) == pytest.approx(_flat(PROMPT[name]), rel=by)
    assert {*decode} == {*DECODE}
    for name, cost in DECODE.items():
        assert _flat(decode[name]) == pytest.approx(_flat(cost), rel=1e-2), name
    assert told["products_s"] == [PRODUCT_S * n for n in (1, 2, 3)]
    # A decode step's products run in the step's own order, and are not timed here.
    assert "step_products_s" not in told and Operators(told).layers == LAYERS


def test_kernels_are_kept_apart_by_the_image_that_built_them(command, tmp_path):
    kept = set()
    for image in ("sha256:a", "sha256:b"):
        command.main("--image", image)
        kept |= {
            Path(os.environ[x]).parent for x in ("AITER_ROOT_DIR", "AITER_JIT_DIR")
        }
    assert kept == {tmp_path / "sha256_a", tmp_path / "sha256_b"}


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
        ("tp_size", 2),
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
    monkeypatch.setattr(operators, "reader", lambda *_: pytest.fail("card opened"))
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
        ([], {"torch_dtype": "float16"}, 1, "not in plain bfloat16"),
        ([], {"quantization_config": {"bits": 8}}, 1, "not in plain bfloat16"),
    ],
)
def test_a_command_that_cannot_end_is_refused_before_the_card(
    command, monkeypatch, capsys, flags, config, context, told
):
    monkeypatch.setattr(operators, "reader", lambda *_: pytest.fail("card opened"))
    command.resolved.context_length = context
    with pytest.raises(SystemExit):
        command.main(*flags, **config)
    assert told in capsys.readouterr().err


def test_a_server_whose_flags_name_no_device_is_timed(command):
    del command.key["device"]
    assert command.main()["operators"]


def test_every_launch_is_behind_the_kernel_that_only_reads(command):
    command.main()
    ahead = defaultdict(set)
    for key, kernel in command.launched:
        ahead[key[0] if isinstance(key, tuple) else "products"].add(kernel)
    assert ahead.pop("step") == ahead.pop("alone") == {"40 GB read"}
    assert ahead.pop("products") == {"8 GB read"}
    assert {"prompt", "rate"} <= {*ahead}
    assert all(kernels == {"1 GB read"} for kernels in ahead.values())


@pytest.mark.parametrize("build, registers", [("served", 164), ("248", 252)])
def test_a_kernel_of_other_vector_registers_is_refused(command, build, registers):
    command.held[build] = registers
    with pytest.raises(ValueError, match=f"{build}.*{registers}"):
        command.main()


def test_the_vector_registers_are_the_attention_kernels():
    def kernel(name, count):
        named = b"\xd9" + bytes([len(name)]) + name
        return b"\xa5.name" + named + b"\xa7.symbol\xab.vgpr_count" + count

    reduce = kernel(b"_Z35paged_attention_ll4mi_reduce_kernelI14__hip_bfloat16", b"w")
    for count, held in (
        (b"w", 120),
        (b"\xcc\xa0", 160),
        (b"\xcc\xf5", 248),
        (b"\xcd\1Y", 352),
    ):
        attention = kernel(b"_Z39paged_attention_ll4mi_QKV_mfma16_kernelILi0E", count)
        assert operators.vector_registers(attention + reduce) == held
    with pytest.raises(ValueError, match=r"states \[\]"):
        operators.vector_registers(reduce)
