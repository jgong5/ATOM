# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The free device memory SGLang's KV pool is sized from, off a memory readings
member: after the load the device holds the load residue beside the weights and
buffers. The key of an SGLang server's readings, and the member a real start's
hook writes, over stand-ins for SGLang and its device."""

import json
import pwd
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import msgspec
import pytest
import torch
from torch import nn

from compass.cost.artifacts import Topology, machine_platform, member_name
from compass.cost.artifacts.rules import ArtifactRefusal
from compass.cost.measure import entry as entry_of
from compass.cost.memory import graph_pool
from compass.cost.memory.readings import MemoryReadings, ModelTerms, device_readings
from compass.cost.memory.terms import Reading
from compass.cost.spec.machine import MachineSpec
from compass.engines.sglang import measure, memory
from compass.engines.sglang.memory import free_bytes

ROOT = Path(__file__).resolve().parents[3]
READINGS = ROOT / "scripts/compass/acceptance/roofline_nogpu/readings.json"
MEMBER = "readings.dp0of1.pp0of1.pcp0of1.tp0of1.json"
MACHINE = ROOT / "tests/compass/machines/mi355x-node1.json"
SPEC = MachineSpec.from_mapping(json.loads(MACHINE.read_text()))
#: A directory with a config.json, for a key to digest.
MODEL = ROOT / "tests/models/deepseek_v41/fixtures"


@pytest.fixture(autouse=True)
def image(monkeypatch):
    """The variables of `SIZING` that SGLang's ROCm image and its launch set."""
    monkeypatch.setenv("NCCL_MIN_NCHANNELS", "112")
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "0")


class ServerArgs(msgspec.Struct, dict=True, kw_only=True):
    """SGLang's own, of a few of its settings, with SGLang's defaults."""

    model_path: str = msgspec.field()
    dtype: str = "auto"
    lora_target_modules: list = msgspec.field(default_factory=list)
    context_length: int | None = None
    mem_fraction_static: float | None = None
    max_running_requests: int | None = None
    reasoning_parser: str | None = None
    log_level: str = "info"
    schedule_policy: str = "fcfs"
    disable_decode_cuda_graph: bool = False
    page_size: int | None = None
    tp_size: int = 1
    dp_size: int = 1


def server_args(**given):
    """SGLang's arguments of a server started with `given`, once resolved."""
    args = ServerArgs(model_path=str(MODEL), **given)
    args._raw_input = msgspec.structs.asdict(args)
    args.dtype, args.mem_fraction_static = "bfloat16", 0.5
    return args


def entry(args, member):
    """A run file's entry that holds `member` for each rank of `args`'s server."""
    ranks = Topology(dp=args.dp_size, tp=args.tp_size).ranks()
    return {
        "key": memory.key(args, machine_platform(SPEC)).values,
        "members": {member_name("readings", r, "json"): member for r in ranks},
    }


def _readings():
    member = json.loads(READINGS.read_text())["members"][MEMBER]
    return (member, *_of(MemoryReadings.from_member(member, MEMBER)))


def _tree():
    tree = nn.Linear(4096, 4096, device="meta")
    tree.register_buffer("table", torch.empty(1024, device="meta"))
    return tree


def _of(memory):
    model = ModelTerms.from_tree(_tree(), activations=memory.activations())
    readings = device_readings(
        SPEC,
        memory=memory,
        tp_width=1,
        model=model,
        cudagraph_overhead=graph_pool.reserves(enforce_eager=True),
    )
    return model, readings


def test_the_after_load_free_memory_leaves_out_the_load_residue():
    member, model, readings = _readings()
    residue = member["allocator_retained_after_load_bytes"]
    assert residue > 0 and model.weights.nbytes > 0 and model.buffers.nbytes > 0

    before, after = free_bytes(readings)

    assert before == (
        readings.total.total - member["driver_and_collective_reserve_bytes"]
    )
    assert after == before - model.weights.nbytes - model.buffers.nbytes - residue


def test_a_peak_torch_without_a_loaded_term_leaves_out_those_it_carries():
    _, model, readings = _readings()
    kept = tuple(t for t in readings.peak_torch.terms if t.name != "load residue")
    readings = replace(readings, peak_torch=Reading("peak_torch", kept))

    before, after = free_bytes(readings)

    assert after == before - model.weights.nbytes - model.buffers.nbytes


def test_the_key_states_a_setting_off_its_default_unless_it_is_idle():
    platform = machine_platform(SPEC)
    plain = memory.key(server_args(), platform)
    idle = server_args(
        context_length=8192,
        mem_fraction_static=0.75,
        max_running_requests=4,
        reasoning_parser="qwen3",
        log_level="warning",
        schedule_policy="lpm",
        disable_decode_cuda_graph=True,
        page_size=128,
    )
    stated = memory.key(server_args(dtype="float16"), platform).values

    assert json.loads(plain.values["engine_config"]) == {"engine": "sglang"}
    assert memory.key(idle, platform) == plain
    assert json.loads(stated["engine_config"]) == {
        "engine": "sglang",
        "dtype": "float16",
    }


@pytest.mark.parametrize(
    "tp, name, value",
    [
        (1, "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        (2, "NCCL_BUFFSIZE", "8388608"),
        (2, "NCCL_P2P_DISABLE", "1"),
        (2, "NCCL_WIN_ENABLE", "0"),
        (2, "NCCL_RINGS", ""),
        (2, "RCCL_TREES", ""),
    ],
)
def test_readings_measured_with_a_sizing_variable_are_refused_by_its_name(
    monkeypatch, tp, name, value
):
    args, platform = server_args(tp_size=tp), machine_platform(SPEC)
    held = json.loads((READINGS.parents[1] / f"mvp_sglang/tp{tp}.json").read_text())
    plain = memory.key(args, platform).values["engine_config"]
    assert plain == held["key"]["engine_config"]
    with monkeypatch.context() as env:
        env.setenv(name, value)
        held["key"] = memory.key(args, platform).values
        one = memory.key(server_args(dp_size=2), platform)
    alike = one == memory.key(server_args(dp_size=2), platform)
    assert alike == (not name.startswith("PYTORCH_"))
    run = {"machine": json.loads(MACHINE.read_text()), "memory_readings": [held]}
    with pytest.raises(ArtifactRefusal, match=rf"in engine_config\.{name}\b(?!,)"):
        memory.rank_readings(run, args, dp_rank=0, tp_rank=0)


@pytest.mark.parametrize("name", ["NCCL_TOPO_FILE", "NCCL_GRAPH_FILE"])
def test_readings_are_refused_once_a_file_rccl_reads_is_edited(
    monkeypatch, tmp_path, name
):
    args, file = server_args(tp_size=2), tmp_path / "a.xml"
    file.write_text("<system/>")
    monkeypatch.setenv(name, str(file))
    run = {"machine": json.loads(MACHINE.read_text())}
    run["memory_readings"] = [entry(args, _readings()[0])]
    assert memory.rank_readings(run, args, dp_rank=0, tp_rank=0)
    file.write_text("<graphs/>")
    with pytest.raises(ArtifactRefusal, match=rf"in engine_config\.{name}\."):
        memory.rank_readings(run, args, dp_rank=0, tp_rank=0)
    file.unlink()
    with pytest.raises(ValueError, match=f"^{name}: no file at {file};"):
        memory.key(args, machine_platform(SPEC))


@pytest.mark.parametrize(
    "name, value",
    [
        ("NCCL_ENV_PLUGIN", "/its/own"),
        ("MSCCL_SCHEDULER", "/its/own"),
        ("MSCCL_ALGO_DIR", "/its/own"),
        ("NCCL_NET_DISABLE_INTRA", "0"),
        ("RCCL_P2P_NET_DISABLE", "0"),
    ],
)
def test_a_start_under_settings_no_key_states_is_refused(monkeypatch, name, value):
    monkeypatch.setenv("NCCL_CROSS_NIC", "1")
    assert memory.key(server_args(tp_size=2), machine_platform(SPEC))
    monkeypatch.setenv(name, value)
    assert memory.key(server_args(), machine_platform(SPEC))  # one rank
    with pytest.raises(ValueError, match=f"^{name}: .* a key cannot state;"):
        memory.key(server_args(tp_size=2), machine_platform(SPEC))


def test_the_key_states_what_a_configuration_file_sets_past_the_environment(
    monkeypatch, tmp_path
):
    lines = b"NCCL_SHM_DISABLE=1\nNCCL_BUFFSIZE=8388608\nNCCL_BUFFSIZE=1\nNCCL_RINGS\n"
    (tmp_path / ".rccl.conf").write_bytes(b"# \xff\n" + lines)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: NS(pw_dir=str(tmp_path)))
    monkeypatch.setenv("NCCL_SHM_DISABLE", "0")
    args = server_args(tp_size=2)
    held = memory.key(args, machine_platform(SPEC)).values["engine_config"]
    assert json.loads(held) == {"engine": "sglang", "NCCL_BUFFSIZE": "8388608"}


@pytest.mark.parametrize("tp", [1, 2])
def test_a_measured_member_gives_back_the_two_readings_it_was_taken_from(
    monkeypatch, tmp_path, tp
):
    args, group = server_args(tp_size=tp, mem_fraction_static=0.75), object()
    capacity, before = int(SPEC.value("device.memory.capacity_bytes")), 191 << 30
    model = ModelTerms.from_tree(_tree(), activations=None)
    after = before - model.weights.nbytes - model.buffers.nbytes - (3 << 20)

    def free(device, gpu_id, distributed=False, cpu_group=None):
        assert (device, gpu_id, distributed, cpu_group) == ("cuda", 0, tp > 1, group)
        return after / (1 << 30)

    parallel = NS(dp_rank=None, launch_world_size=tp, world_group=NS(cpu_group=group))
    context = NS(get_parallel=lambda: parallel)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", context)
    device = NS(get_available_gpu_memory=free)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.device", device)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda gpu: (0, capacity))
    build = NS(Runner=NS(load_model=lambda built: setattr(built, "model", _tree())))
    monkeypatch.setitem(sys.modules, "compass.engines.sglang.runner", build)
    told = {"out": str(tmp_path), "platform": machine_platform(SPEC)}
    monkeypatch.setenv(measure.MEASURE_ENV, json.dumps(told))
    runner = NS(
        device="cuda",
        gpu_id=0,
        pre_model_load_memory=before / (1 << 30),
        model=_tree(),
        server_args=args,
        model_config=None,
    )
    # As SGLang's MLA models do once loaded, which the simulated rank's build does not.
    runner.model.w_kc = runner.model.weight.detach().clone()
    del runner.model.weight
    for parallel.tp_rank in range(tp):
        assert measure.record(lambda *a, **k: (a, k), runner, 1, b=2) == (
            (runner, 1),
            {"b": 2},
        )

    ranks = {f.name: json.loads(f.read_text()) for f in tmp_path.iterdir()}
    log = tmp_path / "server.log"
    log.write_text("a start's log")
    taken = entry_of(ranks, tp, log, lambda *member: None)
    run = {"machine": json.loads(MACHINE.read_text()), "memory_readings": [taken]}
    for rank in range(tp):
        held = memory.rank_readings(run, args, dp_rank=0, tp_rank=rank)
        assert held.values["capacity_bytes"] == capacity
        assert free_bytes(_of(held)[1]) == (before, after)
