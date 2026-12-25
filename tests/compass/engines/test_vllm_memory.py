# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vLLM rank's memory readings, without vLLM: the split of vLLM's own sizing
into a member, the entry a simulated rank takes by its key, and what the
measuring worker, loaded over stand-ins for vLLM's, refuses."""

import dataclasses
import functools
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pydantic
import pytest
import torch
from test_vllm_runner import MACHINE, runner  # noqa: F401  (a fixture)
from torch import nn

from compass.cost.artifacts import ArtifactRefusal
from compass.cost.artifacts.keys import machine_platform
from compass.cost.artifacts.naming import member_name
from compass.cost.memory import graph_pool
from compass.cost.memory.readings import ModelTerms, device_readings
from compass.cost.spec.machine import MachineSpec
from compass.engines.vllm import memory

SPEC = MachineSpec.from_mapping(MACHINE)
CAPACITY = int(SPEC.value("device.memory.capacity_bytes"))
ACCEPTANCE = Path(__file__).resolve().parents[3] / "scripts/compass/acceptance"
UTIL = 0.92
GRAPHS = "FULL_AND_PIECEWISE"


class Model(nn.Linear):
    def __init__(self):
        super().__init__(4096, 4096, device="meta")
        self.register_buffer("table", torch.empty(1024, device="meta"))

    def get_attn_backend(self):
        return NS(get_name=lambda: "ROCM_ATTN")


MODEL = Model()
LOADED = 4096 * 4097 * 4 + 1024 * 4 + 2_000_000


#: The fields of `config` that vLLM fills in and a start cannot set.
FILLED = {"static_forward_context", "word_embeddings_untied_by_checkpoint"}


def settings(**values):
    """A config object of the kind vLLM's are, `values` its fields' defaults."""
    fields = [
        (
            name,
            Any,
            dataclasses.field(
                default_factory=lambda value=value: value, init=name not in FILLED
            ),
        )
        for name, value in values.items()
    ]
    return pydantic.dataclasses.dataclass(dataclasses.make_dataclass("C", fields))()


def config(
    directory,
    *,
    layers=36,
    tp=1,
    dp=1,
    dp_rank=0,
    tokens=16384,
    mode=None,
    sizes=(1, 2),
    changed=None,
):
    """The vLLM config of a dense model of `layers` layers in `directory`, with
    the settings `changed` names off their defaults; vLLM states no DP width
    there. Eager without a graph `mode`."""
    directory.mkdir(exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"num_hidden_layers": layers}))
    vllm_config = settings(
        model_config=None,
        cache_config=settings(
            block_size=16,
            cache_dtype="auto",
            enable_extensible_kv_cache=False,
            gpu_memory_utilization=UTIL,
            kv_cache_memory_bytes=None,
            resolved_gpu_memory_utilization=UTIL,
        ),
        parallel_config=settings(
            _numa_bind_auto=False,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=tp,
            data_parallel_index=dp_rank,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            world_size=tp,
        ),
        scheduler_config=settings(max_num_batched_tokens=tokens, max_num_seqs=128),
        compilation_config=settings(
            mode=NS(name="NONE" if mode is None else "VLLM_COMPILE"),
            cudagraph_mode=NS(name=mode or "NONE"),
            max_cudagraph_capture_size=max(sizes),
            max_decode_cudagraph_capture_tokens=None,
            decode_cudagraph_capture_request_sizes=list(sizes),
            prefill_cudagraph_capture_token_sizes=list(sizes),
            custom_ops=[],
            static_forward_context=None,
        ),
        kernel_config=settings(
            ir_op_priority=settings(rms_norm=["vllm_c", "native"]),
        ),
        load_config=settings(load_format="auto"),
        offload_config=settings(uva=settings(cpu_offload_gb=0)),
        lora_config=None,
    )
    vllm_config.model_config = settings(
        model=str(directory),
        dtype=torch.bfloat16,
        max_model_len=4096,
        enforce_eager=mode is None,
        seed=0,
        enable_prompt_embeds=False,
        enable_cumem_allocator=None,
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
    )
    for name, value in (changed or {}).items():
        *path, last = name.split(".")
        setattr(functools.reduce(getattr, path, vllm_config), last, value)
    return vllm_config


class Sized:
    """vLLM's GPU worker as its memory profile leaves it, by vLLM's arithmetic."""

    graphs, plan, fallback = 0, None, None

    def __init__(self, vllm_config, rank=0):
        self.vllm_config, self.rank = vllm_config, rank
        self.cache_config = vllm_config.cache_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.model_runner = NS(model_memory_usage=LOADED)
        self.init_snapshot = NS(total_memory=CAPACITY)
        self.requested_memory = math.ceil(CAPACITY * UTIL)

    def get_model(self):
        return MODEL

    def determine_available_memory(self):
        self.cache_config.kv_cache_memory_bytes = self.plan
        if self.plan:
            return self.plan
        profile = NS(non_torch_increase=900_000_000)
        sys.modules["vllm.v1.worker"].gpu_worker.maybe_rocm_profiling_fallback(profile)
        self.total_consumed = LOADED + 900_000_000 + 50_000_000
        self.cudagraph_memory_estimate = self.graphs
        self.peak_activation_memory = 1_600_000_000 + self.graphs
        self.available_kv_cache_memory_bytes = (
            self.requested_memory - self.total_consumed - self.peak_activation_memory
        )
        return self.available_kv_cache_memory_bytes


@pytest.fixture(autouse=True)
def compile_factors(monkeypatch):
    """vLLM's `compile_factors`, of one variable `memory` lists and one it does
    not; like vLLM's, it leaves out one it cannot read."""

    def factors():
        defaults = {memory.ESTIMATE: "1", "VLLM_BATCH_INVARIANT": "0"}
        read = {n: os.environ.get(n, default) for n, default in defaults.items()}
        return {n: v == "1" for n, v in read.items() if v in ("0", "1")}

    monkeypatch.setitem(sys.modules, "vllm.envs", NS(compile_factors=factors))


@pytest.fixture
def measuring(monkeypatch, tmp_path):
    """The measuring worker over `Sized`, and the directory its ranks write in."""
    engine = NS(Worker=Sized, maybe_rocm_profiling_fallback=lambda _: Sized.fallback)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", NS(gpu_worker=engine))
    spec = importlib.util.find_spec("compass.engines.vllm.measure")
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)
    out = tmp_path / "ranks"
    out.mkdir()

    def start(cards):
        told = {"out": str(out), "cards": cards, "platform": machine_platform(SPEC)}
        monkeypatch.setenv(measure.ENV, json.dumps(told))

    start(1)
    return NS(module=measure, Worker=measure.Worker, out=out, start=start)


def measured(measuring, tmp_path, **kwargs):
    """The run file's entry of a start of `config(**kwargs)`, one worker a rank."""
    tp, dp = kwargs.get("tp", 1), kwargs.get("dp", 1)
    measuring.start(tp * dp)
    for file in measuring.out.iterdir():
        file.unlink()
    for r in range(dp):
        for rank in range(tp):
            vllm_config = config(tmp_path / "model", dp_rank=r, **kwargs)
            measuring.Worker(vllm_config, rank).determine_available_memory()
    log = tmp_path / "server.log"
    log.write_text("a start's log")
    held = {f.name: json.loads(f.read_text()) for f in measuring.out.iterdir()}
    return measuring.module.entry(held, tp * dp, log)


def taken(entries, vllm_config, *, dp=1, rank=0):
    run = {"machine": MACHINE, "memory_readings": entries}
    coords = memory.rank_coords(vllm_config, dp, rank)
    return memory.readings(run, vllm_config, coords, MODEL)


@pytest.mark.parametrize("graphs", [0, 700_000_000])
def test_a_member_sums_to_what_vllm_took_off_its_request(
    measuring, monkeypatch, tmp_path, graphs
):
    monkeypatch.setattr(Sized, "graphs", graphs)
    vllm_config = config(tmp_path / "model")
    worker = measuring.Worker(vllm_config)
    available = worker.determine_available_memory()
    (file,) = measuring.out.iterdir()
    entry = measuring.module.entry({file.name: json.loads(file.read_text())}, 1, file)

    held = taken([entry], vllm_config)
    model = ModelTerms.from_tree(MODEL, activations=held.activations())
    readings = device_readings(
        SPEC,
        memory=held,
        tp_width=1,
        model=model,
        cudagraph_overhead=graph_pool.reserves(enforce_eager=True),
    )

    assert readings.peak_torch.total + readings.non_torch.total == (
        worker.requested_memory - available - graphs
    )
    assert held.values["cudagraph_pool_bytes"] == (graphs or None)
    assert held.values["capacity_bytes"] == CAPACITY


@pytest.mark.parametrize("tp, dp", [(1, 1), (2, 1), (1, 2)])
def test_a_rank_takes_its_member_of_the_entry_at_its_key(measuring, tmp_path, tp, dp):
    entry = measured(measuring, tmp_path, tp=tp, dp=dp)
    other = measured(measuring, tmp_path, tp=tp, dp=dp, tokens=8192)
    for r in range(dp):
        for rank in range(tp):
            vllm_config = config(tmp_path / "model", tp=tp, dp_rank=r)
            held = taken([other, entry], vllm_config, dp=dp, rank=rank)
            coords = memory.rank_coords(vllm_config, dp, rank)
            assert (
                held.values == entry["members"][member_name("readings", coords, "json")]
            )
            assert held.values["warmup_tokens"] == 16384


@pytest.mark.parametrize(
    "mode, start, fields",
    [
        (None, {"layers": 8}, "model"),
        (None, {"tokens": 8192}, "engine_config.max_num_batched_tokens"),
        (None, {"tp": 2}, "tp"),
        (
            None,
            {"env": {"VLLM_BATCH_INVARIANT": "1"}},
            "engine_config.VLLM_BATCH_INVARIANT",
        ),
        (
            None,
            {"env": {"VLLM_BATCH_INVARIANT": "on"}},
            "engine_config.VLLM_BATCH_INVARIANT",
        ),
        (GRAPHS, {"sizes": (1, 2, 4)}, "engine_config.cudagraph_sizes"),
        (GRAPHS, {"env": {memory.ESTIMATE: "0"}}, "engine_config.cudagraph_estimate"),
        (
            GRAPHS,
            {"changed": {"compilation_config.mode": NS(name="NONE")}},
            "engine_config.compilation_mode",
        ),
        (
            GRAPHS,
            {"changed": {"compilation_config.custom_ops": ["+rms_norm"]}},
            "engine_config.compilation_settings",
        ),
        (
            GRAPHS,
            {"changed": {"kernel_config.ir_op_priority.rms_norm": ["native"]}},
            "engine_config.compilation_settings",
        ),
    ],
)
def test_readings_of_another_start_are_refused_by_field(
    measuring, monkeypatch, tmp_path, mode, start, fields
):
    with monkeypatch.context() as env:
        for name, value in start.get("env", {}).items():
            env.setenv(name, value)
        kwargs = {k: v for k, v in start.items() if k != "env"}
        entry = measured(measuring, tmp_path, mode=mode, **kwargs)
    with pytest.raises(ArtifactRefusal, match=rf"differ in {re.escape(fields)}\b(?!,)"):
        taken([entry], config(tmp_path / "model", mode=mode))


def test_an_eager_start_states_no_graph(measuring, monkeypatch, tmp_path):
    entry = measured(measuring, tmp_path)
    engine = json.loads(entry["key"]["engine_config"])
    stated = {n: v for n, v in engine.items() if n.startswith(("comp", "cudagraph"))}
    assert stated == {"cudagraph_mode": "NONE"}
    monkeypatch.setenv(memory.ESTIMATE, "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")  # its default
    assert taken([entry], config(tmp_path / "model")).values


@pytest.mark.parametrize("mode, graphs", [(None, 0), (GRAPHS, 700_000_000)])
def test_the_simulated_worker_sizes_the_cache_vllm_sized(
    measuring, runner, monkeypatch, tmp_path, mode, graphs  # noqa: F811
):
    monkeypatch.setattr(Sized, "graphs", graphs)
    vllm_config = config(tmp_path / "model", mode=mode)
    real = measuring.Worker(vllm_config)
    available = real.determine_available_memory()
    worker = runner.Worker()
    worker.run = {
        "machine": MACHINE,
        "memory_readings": [measured(measuring, tmp_path, mode=mode)],
    }
    worker.machine, worker.model, worker.rank = SPEC, MODEL, 0
    worker.vllm_config = vllm_config
    worker.cache_config = vllm_config.cache_config
    worker.parallel_config = vllm_config.parallel_config
    assert worker.determine_available_memory() == available


def test_readings_measured_on_atom_are_refused_by_field(tmp_path):
    entry = json.loads((ACCEPTANCE / "roofline_nogpu/readings.json").read_text())
    with pytest.raises(ArtifactRefusal, match=r" model, .* engine_config\.engine,"):
        taken([entry], config(tmp_path / "model"))


@pytest.mark.parametrize(
    "extensible, plan, fallback, message",
    [
        (True, None, None, "--no-enable-extensible-kv-cache"),
        (False, 1 << 30, None, "kv_cache_memory_bytes is 1073741824"),
        (False, None, 7, "fallback of 7 bytes"),
    ],
)
def test_a_size_vllm_did_not_profile_is_refused(
    measuring, monkeypatch, tmp_path, extensible, plan, fallback, message
):
    monkeypatch.setattr(Sized, "plan", plan)
    monkeypatch.setattr(Sized, "fallback", fallback)
    vllm_config = config(tmp_path / "model")
    vllm_config.cache_config.enable_extensible_kv_cache = extensible
    with pytest.raises(ValueError, match=message):
        measuring.Worker(vllm_config).determine_available_memory()
    assert not list(measuring.out.iterdir())


@pytest.mark.parametrize(
    "name, value",
    [
        ("model_config.enable_prompt_embeds", True),
        ("model_config.quantization", "fp8"),
        ("model_config.word_embeddings_untied_by_checkpoint", True),
        ("lora_config", NS(max_loras=1)),
        ("load_config.load_format", "dummy"),
        ("offload_config.uva.cpu_offload_gb", 2),
        ("compilation_config.mode", 2),
        ("kernel_config.ir_op_priority.rms_norm", ["native"]),
    ],
)
def test_a_setting_the_key_does_not_state_is_refused_by_name(
    measuring, tmp_path, name, value
):
    vllm_config = config(tmp_path / "model", changed={name: value})
    with pytest.raises(ValueError, match=rf"^{re.escape(name)}: "):
        measuring.Worker(vllm_config).determine_available_memory()
    assert not list(measuring.out.iterdir())
    entry = measured(measuring, tmp_path)
    with pytest.raises(ValueError, match=rf"^{re.escape(name)}: "):
        taken([entry], vllm_config)


def test_a_setting_that_leaves_the_profile_alone_matches(measuring, tmp_path):
    entry = measured(measuring, tmp_path)
    changed = {
        "cache_config.gpu_memory_utilization": 0.5,
        "model_config.seed": 3,
        "model_config.enable_cumem_allocator": False,  # as vLLM resolves it
        "parallel_config._numa_bind_auto": True,
        "compilation_config.static_forward_context": {"layers.0": MODEL},
    }
    assert taken([entry], config(tmp_path / "model", changed=changed)).values


def test_a_start_with_graphs_is_measured_at_the_kernels_it_compiles(
    measuring, tmp_path
):
    changed = {"kernel_config.ir_op_priority.rms_norm": ["native"]}
    entry = measured(measuring, tmp_path, mode=GRAPHS, changed=changed)
    engine = json.loads(entry["key"]["engine_config"])
    assert engine["compilation_settings"] == changed
    changed["lora_config"] = NS(max_loras=1)
    with pytest.raises(ValueError, match="^lora_config: "):
        measured(measuring, tmp_path, mode=GRAPHS, changed=changed)


def test_the_simulated_worker_refuses_the_extensible_kv_cache(runner):  # noqa: F811
    with pytest.raises(ValueError, match="--no-enable-extensible-kv-cache"):
        runner.Worker().extensible_kv_cache_unsupported_reason()
