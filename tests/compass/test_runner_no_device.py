# SPDX-License-Identifier: MIT
"""The simulated runner's start sets no device and builds nothing on one.

`start_on_host` runs with aiter stood in, because importing aiter needs a
driver; what it is checked against is ATOM's own `CpuGpuBuffer` and torch's own
`torch.cuda.Stream`, the two things `ModelRunner.__init__` builds after it.
"""

import ast
import copy
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch
from test_memory_readings import CONFIG_JSON, DOCUMENT, EXPECTED, readings_at
from transformers import PretrainedConfig

from atom.config import Config
from atom.utils import CpuGpuBuffer
from atom.utils.h2d import PublicationOwner
from compass.cost.spec import MachineSpec
from compass.engines.atom import run as compass_run
from compass.engines.atom.runner.overrides import (
    HostEvent,
    HostStream,
    RunnerRefusal,
    install_device_readings,
    start_on_host,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
#: DeepSeek-V4 as ATOM reads it: `_CONFIG_REGISTRY` maps its model type onto
#: V3's schema, and its architecture tells the two apart.
V4 = SimpleNamespace(architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v3")
V41 = SimpleNamespace(
    architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41_text"
)


def _config(tp=1, dp=1, simulated_tp=None, pp=1):
    return SimpleNamespace(
        tp_world_size=tp,
        tensor_parallel_size=tp if simulated_tp is None else simulated_tp,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        pipeline_parallel_size=pp,
        master_addr="127.0.0.1",
        port=29500,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp,
            data_parallel_rank=0,
            data_parallel_master_ip="127.0.0.1",
            data_parallel_base_port=29501,
            _managed_distributed_store=False,
        ),
    )


@pytest.fixture
def started(monkeypatch):
    """Run `start_on_host`, recording the group call; undo what it replaces."""
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(
            init_distributed_environment=lambda *a, **k: calls.append((a, k)),
            initialize_model_parallel=lambda *a, **k: calls.append((a, k)),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.utils",
        SimpleNamespace(
            get_distributed_init_method=lambda ip, port: f"tcp://{ip}:{port}"
        ),
    )
    monkeypatch.setattr(torch.cuda, "Stream", torch.cuda.Stream)
    monkeypatch.setattr(torch.cuda, "Event", torch.cuda.Event)
    monkeypatch.setattr(CpuGpuBuffer, "__init__", CpuGpuBuffer.__init__)
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)

    def no_device(*a, **k):
        raise AssertionError("the start set a device")

    monkeypatch.setattr(torch.cuda, "set_device", no_device)

    def start(config):
        runner = SimpleNamespace()
        start_on_host(runner, 0, config)
        return runner, calls

    return start


def test_the_start_sets_the_host_as_the_device_and_builds_groups_on_gloo(started):
    runner, calls = started(_config())
    assert runner.device == torch.device("cpu")
    (_, world), (args, groups) = calls
    assert world["backend"] == "gloo"
    assert world["distributed_init_method"] == "tcp://127.0.0.1:29501"
    assert args == (1, 1)
    assert groups["custom_group_config"] == {}


def test_atoms_buffers_built_after_it_are_unpinned_and_on_the_host(started):
    started(_config())
    buffer = CpuGpuBuffer(8, dtype=torch.int32, device=torch.device("cpu"))
    assert not buffer.cpu.is_pinned()
    assert buffer.gpu.device == torch.device("cpu")
    assert not buffer.clone().cpu.is_pinned()


def test_a_stream_built_after_it_is_a_host_stand_in_that_cannot_queue_work(started):
    started(_config())
    stream = torch.cuda.Stream(torch.device("cpu"))
    assert isinstance(stream, HostStream)
    with pytest.raises(AttributeError):
        stream.synchronize()


def test_an_event_built_after_it_records_and_waits_on_the_host(started):
    """`ModelRunner._init_h2d_publication` records each slot's event in
    `__init__`, and ATOM's publication owner records and waits on it per step."""
    started(_config())
    event = torch.cuda.Event()
    assert isinstance(event, HostEvent)
    event.record()
    owner = PublicationOwner(torch.device("cpu"), event)
    owner.begin()
    owner.finish()
    owner.begin()
    owner._wait_sources()


@pytest.mark.parametrize(
    "width, refusal",
    [({"simulated_tp": 2}, "-tp 2 starts 1 workers")],
)
def test_a_start_the_host_groups_cannot_hold_is_refused_before_anything_is_replaced(
    started, width, refusal
):
    stream = torch.cuda.Stream
    event = torch.cuda.Event
    with pytest.raises(RunnerRefusal, match=refusal):
        started(_config(**width))
    assert torch.cuda.Stream is stream
    assert torch.cuda.Event is event


def test_atoms_init_builds_streams_and_buffers_only_after_the_replaced_setup():
    """What the start relies on, read from ATOM's `ModelRunner.__init__`."""
    tree = ast.parse((REPO / "atom/model_engine/model_runner.py").read_text())
    init = next(
        f
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "ModelRunner"
        for f in c.body
        if isinstance(f, ast.FunctionDef) and f.name == "__init__"
    )
    body = [ast.unparse(s) for s in init.body]

    def first(text):
        return next(i for i, s in enumerate(body) if text in s)

    setup = first("self._setup_device_and_distributed(")
    for later in ("tokenIDProcessor(", "torch.cuda.Stream(", "allocate_forward_vars("):
        assert setup < first(later), later


def test_asked_about_its_own_device_a_host_start_answers_from_its_readings(
    started, monkeypatch
):
    """DeepSeek-V4.1's attention builder bounds its pages by `mem_get_info` and
    `memory_allocated` of the runner's device, the host after this start: the
    two answer from the installed readings, what a real start holds once its
    target loads and before the builder allocates, and of a card as before."""

    def card(device=None):
        return "card", device

    monkeypatch.setattr(torch.cuda, "mem_get_info", card)
    monkeypatch.setattr(torch.cuda, "memory_allocated", card)
    runner, _ = started(_config())
    cpu = torch.device("cpu")
    with pytest.raises(RunnerRefusal, match="install_device_readings"):
        torch.cuda.mem_get_info(cpu)
    qwen = PretrainedConfig.from_dict(
        json.loads(CONFIG_JSON.read_text())["text_config"]
    )
    spec = MachineSpec.from_mapping(copy.deepcopy(DOCUMENT))
    install_device_readings(runner, readings_at(spec, qwen, 2))
    expected, peak = EXPECTED[2], EXPECTED[2]["peak_torch"]
    free = sum(expected["free"].values())
    assert torch.cuda.mem_get_info(cpu) == (free, expected["total"]["capacity"])
    held = peak["weights"] + peak["buffers"] + peak["load residue"]
    assert torch.cuda.memory_allocated(cpu) == held
    assert torch.cuda.mem_get_info(0) == ("card", 0)
    assert torch.cuda.memory_allocated() == ("card", None)


@pytest.mark.parametrize("index", ["fp8", "fp4"])
def test_a_host_start_refuses_what_it_holds_only_on_the_fp4_index_plane(
    started, monkeypatch, index
):
    """The fp4 plane sizes V4.1's packed score workspace by the PAGEs left
    after `memory_allocated`, which a real start reads with the drafter and
    forward buffers held too; the fp8 plane's workspace ignores the bound."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", torch.cuda.mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_allocated", torch.cuda.memory_allocated)
    config = _config()
    config.index_cache_dtype = index
    runner, _ = started(config)
    qwen = PretrainedConfig.from_dict(
        json.loads(CONFIG_JSON.read_text())["text_config"]
    )
    spec = MachineSpec.from_mapping(copy.deepcopy(DOCUMENT))
    install_device_readings(runner, readings_at(spec, qwen, 2))
    if index == "fp4":
        with pytest.raises(RunnerRefusal, match="--index-cache-dtype fp4"):
            torch.cuda.memory_allocated(runner.device)
        return
    peak = EXPECTED[2]["peak_torch"]
    held = peak["weights"] + peak["buffers"] + peak["load residue"]
    assert torch.cuda.memory_allocated(runner.device) == held


#: A machine spec of each arch, as a run file states its machine.
MACHINES = {
    "gfx942": "mi308x-hjbog18.json",
    "gfx950": "mi355x-crs005.json",
    "gfx1250": "mi455-a0.json",
}
#: What aiter's `mqa_logits_mxfp4_config` answered DeepSeek-V4's attention
#: builder on one MI355X (pit2-p03-g08, nightly_202611151511's aiter, whose
#: `_TILE` is 64), by `max_model_len` and `max_num_seqs`: its block table
#: width. gfx1250's registry, in the same aiter's source, tiles each instance
#: at 64 keys too, so it answers the same.
ON_DEVICE = {(1000, 1): 4, (2048, 512): 8, (100003, 16): 391, (1048576, 512): 4096}


def _indexed(monkeypatch, model, index, arch, backend="opus", machine=True):
    """`_config()` for `model` under `--index-cache-dtype index`, its indexer
    layout resolved as `Config` resolves it on a device of `arch`, under a run
    file whose machine is of `arch` (of `machine` when it names one, none when
    None), with aiter's MQA-logits module stood in: its config function
    answers a card, and its tile, rules and width bound are aiter's."""
    monkeypatch.setitem(
        sys.modules,
        "aiter.jit.utils.chip_info",
        SimpleNamespace(get_gfx_runtime=lambda: arch),
    )
    monkeypatch.setenv("ATOM_V4_UNIFIED_MQA", backend)
    name = MACHINES[arch if machine is True else machine] if machine else None
    machines = REPO / "tests/compass/machines"
    spec = {"machine": json.loads((machines / name).read_text())} if name else None
    monkeypatch.setattr(compass_run, "spec", lambda: spec)

    def card(device, **bounds):
        return "card", device, bounds

    rules = {"gfx950": None, "gfx1250": None}
    mqa = SimpleNamespace(
        mqa_logits_mxfp4_config=card, _TILE=64, _RULES=rules, _MAX_SEQ_LEN=1 << 29
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.opus.pa_mqa_logits_mxfp4", mqa)
    config = _config()
    config.hf_config, config.index_cache_dtype = model, index
    config.index_cache_layout = None  # no --index-cache-layout requested
    Config._resolve_index_cache_layout(config)
    return config, mqa, card


def _builders_request(max_model_len, max_num_seqs):
    """What `DeepseekV4AttentionMetadataBuilder.__init__` asks the config for."""
    return {
        "heads": 64,
        "page_size": 64,
        "max_rows": max_num_seqs,
        "max_seqs": max_num_seqs,
        "max_qlen": 1,
        "max_seq_len": max_model_len // 4,
    }


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
def test_deepseek_v4_under_the_fp4_indexer_gets_its_devices_table_width_on_the_host(
    started, monkeypatch, arch
):
    """An unset `--index-cache-dtype` resolves to fp4 for DeepSeek-V4 off
    gfx942, and there its attention builder sizes its block table from aiter's
    `mqa_logits_mxfp4_config` on the runner's device, the host after this
    start, which aiter refuses. Asked about the host, the config answers the
    width the device gives, and the arch of the run's machine; asked about a
    card, it is aiter's."""
    config, mqa, card = _indexed(monkeypatch, V4, "fp4", arch)
    runner, _ = started(config)
    assert runner.device == torch.device("cpu")
    for (length, seqs), width in ON_DEVICE.items():
        request = _builders_request(length, seqs)
        answer = mqa.mqa_logits_mxfp4_config(runner.device, **request)
        assert answer.block_table_width == width, (length, seqs)
        assert answer.arch == arch
        assert {k: getattr(answer, k) for k in request} == request
        assert answer.pages_per_block == 1
    assert mqa.mqa_logits_mxfp4_config(0, heads=64) == card(0, heads=64)


@pytest.mark.parametrize(
    "machine, asked",
    [
        ("gfx942", {}),
        ("gfx950", {"heads": 32}),
        ("gfx950", {"page_size": 8}),
        ("gfx950", {"pages_per_block": 2}),
        ("gfx950", {"max_rows": 0}),
        ("gfx950", {"max_seq_len": 1 << 29}),
    ],
    ids=["no-rule", "heads", "page", "entry", "rows", "width"],
)
def test_a_request_the_v4_builder_does_not_make_is_refused_on_the_host(
    started, monkeypatch, machine, asked
):
    """Answered on the host is the builder's request alone: 64 index heads on
    64-row pages, on an arch aiter has a rule for, bounds aiter takes. Any other
    a device's aiter would refuse or answer with another instance."""
    config, mqa, _ = _indexed(monkeypatch, V4, "fp4", "gfx950", machine=machine)
    runner, _ = started(config)
    request = _builders_request(2048, 512) | asked
    with pytest.raises(RunnerRefusal, match="DeepSeek-V4's attention builder alone"):
        mqa.mqa_logits_mxfp4_config(runner.device, **request)


@pytest.mark.parametrize(
    "model, index, arch, backend, machine",
    [
        (V4, "fp8", "gfx950", "opus", True),
        (V4, "fp4", "gfx942", "opus", True),
        (V4, "fp4", "gfx950", "flydsl", True),
        (V41, "fp4", "gfx950", "opus", True),
        (V4, "fp4", "gfx950", "opus", None),
    ],
    ids=["v4-fp8", "v4-fp4-on-gfx942", "v4-fp4-flydsl", "v41-fp4", "no-run-file"],
)
def test_a_start_whose_builder_asks_aiter_nothing_of_the_device_leaves_it_aiters(
    started, monkeypatch, model, index, arch, backend, machine
):
    """fp8, and fp4 on gfx942, where V4 falls back to the fp8 indexer, leave
    V4 no FP4 layout; the flydsl backend's preshuffled layout sizes its table
    without aiter; DeepSeek-V4.1's fp4 plane has its own layout names, and
    `_resident` answers for it. Each starts as before, aiter's config function
    as it was, as is every start without a run file, which states no device."""
    config, mqa, card = _indexed(monkeypatch, model, index, arch, backend, machine)
    runner, calls = started(config)
    assert runner.device == torch.device("cpu")
    assert [k["backend"] for _, k in calls[:1]] == ["gloo"]
    assert mqa.mqa_logits_mxfp4_config is card
