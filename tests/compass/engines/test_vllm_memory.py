# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vLLM rank's memory readings, without vLLM: the split of vLLM's own sizing
into a member, the entry a simulated rank takes by its key, and what the
measuring worker, loaded over stand-ins for vLLM's, refuses."""

import contextlib
import functools
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_runner import MACHINE, VLLM, runner, settings  # noqa: F401  (a fixture)
from torch import nn

from compass.cost import measure
from compass.cost.artifacts import ArtifactRefusal
from compass.cost.artifacts.keys import machine_platform
from compass.cost.artifacts.naming import member_name
from compass.cost.memory import graph_pool
from compass.cost.memory.readings import MemoryRefusal, ModelTerms, device_readings
from compass.cost.spec.machine import MachineSpec
from compass.engines.vllm import memory

SPEC = MachineSpec.from_mapping(MACHINE)
CAPACITY = int(SPEC.value("device.memory.capacity_bytes"))
ACCEPTANCE = Path(__file__).resolve().parents[3] / "scripts/compass/acceptance"
UTIL = 0.92
GRAPHS = "FULL_AND_PIECEWISE"
#: vLLM's default start: with graphs and the extensible KV cache.
DEFAULT = {
    "mode": GRAPHS,
    "changed": {"cache_config.enable_extensible_kv_cache": True},
}


class Model(nn.Linear):
    def __init__(self):
        super().__init__(4096, 4096, device="meta")
        self.register_buffer("table", torch.empty(1024, device="meta"))

    def get_attn_backend(self):
        return NS(get_name=lambda: "ROCM_ATTN")


MODEL = Model()
LOADED = 4096 * 4097 * 4 + 1024 * 4 + 2_000_000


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
            disable_custom_all_reduce=False,
            enable_expert_parallel=False,
            world_size=tp,
            world_size_across_dp=tp,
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
            enable_jit_warmup=True,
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
        max_logprobs=20,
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


def extensible_module():
    """vLLM's `extensible_kv_cache`, its cache growing a block a granule."""

    class ExtensibleKVCache:
        def __init__(self, kv_cache_config, device, layout):
            self.capacity_blocks = kv_cache_config.num_blocks
            self.buffer = module.ExtensibleTensor(device=device)

        def blocks_within(self, num_bytes):
            return min(num_bytes // self.buffer.granularity, self.capacity_blocks)

    def measure_kv_cache_bytes(
        *,
        requested_memory,
        init_free_memory,
        free_memory,
        committed_bytes,
        transient_peak_bytes,
        torch_reserve_growth_bytes,
    ):
        held = free_memory + committed_bytes
        available = min(requested_memory - (init_free_memory - held), held)
        return available - max(transient_peak_bytes, torch_reserve_growth_bytes)

    module = NS(
        ExtensibleKVCache=ExtensibleKVCache,
        ExtensibleTensor=lambda device: NS(granularity=2 << 20),
        measure_kv_cache_bytes=measure_kv_cache_bytes,
    )
    return module


class Sized:
    """vLLM's GPU worker as its memory profile and its warmup leave it, by vLLM's
    arithmetic."""

    graphs, plan, fallback = 0, None, None

    def __init__(self, vllm_config, rank=0):
        self.vllm_config, self.rank = vllm_config, rank
        self.cache_config = vllm_config.cache_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.model_runner = NS(model_memory_usage=LOADED)
        self.init_snapshot = NS(total_memory=CAPACITY)
        util = self.cache_config.resolved_gpu_memory_utilization
        self.requested_memory = math.ceil(CAPACITY * util)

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

    def compile_or_warm_up_model(self):
        if not self.cache_config.enable_extensible_kv_cache:
            return NS(num_kv_blocks=None)
        module = sys.modules["vllm.v1.worker"].extensible_kv_cache
        cache = module.ExtensibleKVCache(NS(num_blocks=1 << 20), "cuda", None)
        self.model_runner.extensible_kv_cache = cache
        measured = {
            "init_free_memory": CAPACITY - 1_500_000_000,
            "free_memory": CAPACITY - 20_000_000_000,
            "committed_bytes": 150_000_000,
            "transient_peak_bytes": 1_600_000_000,
            "torch_reserve_growth_bytes": 2_200_000_000,
        }
        available = module.measure_kv_cache_bytes(
            requested_memory=int(self.requested_memory), **measured
        )
        # What vLLM's warning of a request below the device's memory reads.
        module.measure_kv_cache_bytes(requested_memory=CAPACITY, **measured)
        return NS(num_kv_blocks=cache.blocks_within(available))


@pytest.fixture(autouse=True)
def compile_factors(monkeypatch):
    """vLLM's `compile_factors`, of one variable `memory` lists and one it does not."""

    def factors():
        defaults = {memory.ESTIMATE: "1", "VLLM_BATCH_INVARIANT": "0"}
        return {n: os.environ.get(n, v) == "1" for n, v in defaults.items()}

    monkeypatch.setitem(sys.modules, "vllm.envs", NS(compile_factors=factors))
    for name, value in memory.IMAGE_ENV.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def measuring(monkeypatch, tmp_path):
    """The measuring worker over `Sized`, and the directory its ranks write in."""
    engine = NS(Worker=Sized, maybe_rocm_profiling_fallback=lambda _: Sized.fallback)
    package = VLLM["vllm.v1.worker"]  # `runner`'s own
    monkeypatch.setattr(package, "gpu_worker", engine)
    monkeypatch.setattr(package, "extensible_kv_cache", extensible_module())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", package)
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
            worker = measuring.Worker(vllm_config, rank)
            worker.model_runner.model_memory_usage += r * tp + rank  # no two alike
            worker.determine_available_memory()
            worker.compile_or_warm_up_model()
    log = tmp_path / "server.log"
    log.write_text("a start's log")
    held = {f.name: json.loads(f.read_text()) for f in measuring.out.iterdir()}
    return measure.entry(held, tp * dp, log, measuring.module.check)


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
    held = {file.name: json.loads(file.read_text())}
    entry = measure.entry(held, 1, file, measuring.module.check)

    held, _ = taken([entry], vllm_config)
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


@pytest.mark.parametrize("start", [{}, DEFAULT], ids=["eager", "default"])
@pytest.mark.parametrize("tp, dp", [(1, 1), (2, 1), (1, 2)])
def test_a_rank_takes_its_member_of_the_entry_at_its_key(
    measuring, tmp_path, tp, dp, start
):
    entry = measured(measuring, tmp_path, tp=tp, dp=dp, **start)
    other = measured(measuring, tmp_path, tp=tp, dp=dp, tokens=8192, **start)
    for r in range(dp):
        for rank in range(tp):
            vllm_config = config(tmp_path / "model", tp=tp, dp_rank=r, **start)
            held, terms = taken([other, entry], vllm_config, dp=dp, rank=rank)
            coords = memory.rank_coords(vllm_config, dp, rank)
            member = dict(entry["members"][member_name("readings", coords, "json")])
            assert terms == member.pop("after_warmup", None)
            assert held.values == member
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
            {"env": {"HIP_LAUNCH_BLOCKING": "1"}},
            "engine_config.HIP_LAUNCH_BLOCKING",
        ),
        (
            None,
            {"env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}},
            "engine_config.PYTORCH_CUDA_ALLOC_CONF",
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


def test_readings_are_refused_once_the_topology_file_rccl_reads_is_edited(
    measuring, monkeypatch, tmp_path
):
    topology = tmp_path / "topo.xml"
    topology.write_text("<system/>")
    (tmp_path / ".rccl.conf").write_bytes(b"# \xff\nNCCL_TOPO_FILE=" + bytes(topology))
    monkeypatch.setenv("HOME", str(tmp_path))
    entry, start = measured(measuring, tmp_path, tp=2), config(tmp_path / "model", tp=2)
    assert taken([entry], start)
    topology.write_text("<graphs/>")
    with pytest.raises(ArtifactRefusal, match=r"in engine_config\.NCCL_TOPO_FILE\."):
        taken([entry], start)


def test_an_eager_start_states_no_graph(measuring, monkeypatch, tmp_path):
    entry = measured(measuring, tmp_path, tp=2)
    engine = json.loads(entry["key"]["engine_config"])
    prefixes = ("comp", "cudagraph", "VLLM_", "HIP_", "HSA_", "DEBUG_")
    stated = {n: v for n, v in engine.items() if n.startswith(prefixes)}
    assert stated == {"cudagraph_mode": "NONE"}
    monkeypatch.setenv(memory.ESTIMATE, "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")  # its default
    monkeypatch.setenv("NCCL_BUFFSIZE", "4194304")  # its default
    monkeypatch.setenv("NCCL_P2P_DISABLE", "")  # RCCL reads it as unset
    assert taken([entry], config(tmp_path / "model", tp=2))


@pytest.mark.parametrize("name", ["NCCL_P2P_DISABLE", "RCCL_CE_ALLREDUCE"])
def test_rccls_variables_refuse_readings_where_the_engine_connects_ranks(
    measuring, monkeypatch, tmp_path, name
):
    one, two = (measured(measuring, tmp_path, tp=tp) for tp in (1, 2))
    experts = {"parallel_config.world_size_across_dp": 2}  # of data-parallel ranks
    monkeypatch.setenv(name, "1")
    assert taken([one], config(tmp_path / "model"))
    named = rf"in engine_config\.{name}\."
    for entry, start in ((two, {"tp": 2}), (one, {"changed": experts})):
        with pytest.raises(ArtifactRefusal, match=named):
            taken([entry], config(tmp_path / "model", **start))
    two = measured(measuring, tmp_path, tp=2)
    assert taken([two], config(tmp_path / "model", tp=2))
    monkeypatch.delenv(name)
    with pytest.raises(ArtifactRefusal, match=named):
        taken([two], config(tmp_path / "model", tp=2))


def simulated(runner, vllm_config, entry):  # noqa: F811
    """The simulated worker under `vllm_config`, on a run that carries `entry`."""
    worker = runner.Worker()
    worker.run = {"machine": MACHINE, "memory_readings": [entry]}
    worker.machine, worker.model, worker.rank = SPEC, MODEL, 0
    worker.vllm_config = vllm_config
    worker.cache_config = vllm_config.cache_config
    worker.parallel_config = vllm_config.parallel_config
    return worker


@pytest.mark.parametrize("mode, graphs", [(None, 0), (GRAPHS, 700_000_000)])
def test_the_simulated_worker_sizes_the_cache_vllm_sized(
    measuring, runner, monkeypatch, tmp_path, mode, graphs  # noqa: F811
):
    monkeypatch.setattr(Sized, "graphs", graphs)
    vllm_config = config(tmp_path / "model", mode=mode)
    available = measuring.Worker(vllm_config).determine_available_memory()
    entry = measured(measuring, tmp_path, mode=mode)
    worker = simulated(runner, vllm_config, entry)
    assert worker.determine_available_memory() == available


@pytest.mark.parametrize("util", [1.0, 0.5])
def test_the_simulated_worker_backs_the_extensible_cache_vllm_sized(
    measuring, runner, monkeypatch, tmp_path, util  # noqa: F811
):
    monkeypatch.setattr(Sized, "graphs", 700_000_000)
    monkeypatch.setattr(runner, "CompilationTimes", lambda *_, **kw: NS(**kw))
    entry = measured(measuring, tmp_path, **DEFAULT)
    vllm_config = config(tmp_path / "model", **DEFAULT)
    vllm_config.cache_config.resolved_gpu_memory_utilization = util
    vllm_config.cache_config.get_resolved_kv_cache_layout = lambda: None
    real = measuring.Worker(vllm_config)
    capacity = real.determine_available_memory()
    blocks = real.compile_or_warm_up_model().num_kv_blocks

    worker = simulated(runner, vllm_config, entry)
    assert worker.extensible_kv_cache_unsupported_reason() is None
    assert worker.determine_available_memory() == capacity
    state = NS(ensure_kv_transfer_initialized=lambda *_: None)
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.kv_transfer", NS(kv_transfer_state=state)
    )
    worker.initialize_from_config(NS(num_blocks=1 << 20))
    assert worker.compile_or_warm_up_model().num_kv_blocks == blocks
    worker.extend_kv_cache(blocks)
    worker.initialize_from_config(NS(num_blocks=100))
    assert worker.compile_or_warm_up_model().num_kv_blocks == 100


@pytest.mark.parametrize(
    "off", [True, False], ids=["measured with it", "measured without it"]
)
def test_readings_of_the_other_kv_cache_are_refused(measuring, tmp_path, off):
    starts = [DEFAULT, {"mode": GRAPHS}]
    other, ours = starts if off else reversed(starts)
    entry = measured(measuring, tmp_path, **other)
    with pytest.raises(
        ArtifactRefusal, match=r"differ in engine_config\.extensible_kv_cache\b(?!,)"
    ):
        taken([entry], config(tmp_path / "model", **ours))


@pytest.mark.parametrize(
    "name, value",
    [("model_config.max_logprobs", 0), ("kernel_config.enable_jit_warmup", False)],
)
def test_a_setting_the_warmup_follows_moves_the_extensible_key_alone(
    measuring, tmp_path, name, value
):
    entry = measured(measuring, tmp_path, mode=GRAPHS)
    changed = {name: value}
    assert taken([entry], config(tmp_path / "model", mode=GRAPHS, changed=changed))
    entry = measured(measuring, tmp_path, **DEFAULT)
    changed |= DEFAULT["changed"]
    with pytest.raises(ArtifactRefusal, match=r"engine_config\.extensible_kv_cache"):
        taken([entry], config(tmp_path / "model", mode=GRAPHS, changed=changed))


def test_an_extensible_start_writes_no_readings_before_its_warmup(measuring, tmp_path):
    worker = measuring.Worker(config(tmp_path / "model", **DEFAULT))
    worker.determine_available_memory()
    assert not list(measuring.out.iterdir())


@pytest.mark.parametrize(
    "field, value",
    [
        ("granularity", 0),
        ("free_memory", -1),
        ("free_memory", 1.5),
        ("free_memory", None),
        pytest.param("transient_peak_bytes", 10**400, id="too large for a float"),
    ],
)
def test_a_member_without_the_terms_after_warmup_is_refused(
    measuring, tmp_path, field, value
):
    entry = measured(measuring, tmp_path, **DEFAULT)
    ((name, member),) = entry["members"].items()
    vllm_config = config(tmp_path / "model", **DEFAULT)
    terms = member["after_warmup"] | {field: value}
    less = {k: v for k, v in terms.items() if k != field}
    for held in (terms, less, None):
        entry["members"][name] = member | {"after_warmup": held}
        with pytest.raises(MemoryRefusal, match=f"{name} holds after_warmup "):
            taken([entry], vllm_config)


def test_readings_measured_on_atom_are_refused_by_field(tmp_path):
    entry = json.loads((ACCEPTANCE / "roofline_nogpu/readings.json").read_text())
    with pytest.raises(ArtifactRefusal, match=r" model, .* engine_config\.engine,"):
        taken([entry], config(tmp_path / "model"))


@pytest.mark.parametrize(
    "plan, fallback, message",
    [
        (1 << 30, None, "kv_cache_memory_bytes is 1073741824"),
        (None, 7, "fallback of 7 bytes"),
    ],
)
def test_a_size_vllm_did_not_profile_is_refused(
    measuring, monkeypatch, tmp_path, plan, fallback, message
):
    monkeypatch.setattr(Sized, "plan", plan)
    monkeypatch.setattr(Sized, "fallback", fallback)
    vllm_config = config(tmp_path / "model")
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
        "compilation_config.custom_ops": ["all"],  # as vLLM resolves it when eager
        "compilation_config.static_forward_context": {"layers.0": MODEL},
    }
    assert taken([entry], config(tmp_path / "model", changed=changed))


@pytest.mark.parametrize("has", [True, False])
def test_custom_all_reduce_off_is_refused_where_vllm_has_it(monkeypatch, tmp_path, has):
    platform = NS(use_custom_allreduce=lambda: has)
    monkeypatch.setitem(sys.modules, "vllm.platforms", NS(current_platform=platform))
    name = "parallel_config.disable_custom_all_reduce"
    start = config(tmp_path / "model", changed={name: True})
    refused = pytest.raises(ValueError, match=f"^{name}: ")
    with refused if has else contextlib.nullcontext():
        memory.settings(start)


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
