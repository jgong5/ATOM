# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded vLLM serve: the laws' keys, of vLLM's own config where vLLM is
installed; the record two stand-in processes write, on a clock and a device
stepped by hand; and the recurrence, on steps worked by hand."""

import collections
import importlib.util
import itertools
import json
import multiprocessing
import os
import re
import sys
import time
from contextlib import nullcontext
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_vllm_memory import MACHINE, MODEL, SPEC, config
from test_vllm_runner import runner  # noqa: F401
from test_vllm_walk import _new, _so

from compass.cost import measure, node
from compass.cost.artifacts import Kind
from compass.cost.artifacts.keys import differ, machine_platform
from compass.cost.shape import RequestShape
from compass.engines.vllm import laws, memory
from compass.pricing.step import serve_record
from compass.pricing.step.serve_laws import refuse_key

STEP, HOST = Kind.STEP_LINEAR_LAW, Kind.HOST_LAWS
WIDTHS = {
    "one": memory.Topology(tp=1, dp=1),
    "tp2": memory.Topology(tp=2, dp=1),
    "dp2": memory.Topology(tp=1, dp=2),
}
#: What a key also reads, which the stand-in config does not have.
READ = {
    "parallel_config._numa_bind_auto",
    "parallel_config.numa_bind",
    "parallel_config.numa_bind_cpus",
    "parallel_config.numa_bind_nodes",
    "parallel_config.distributed_executor_backend",
    "scheduler_config.async_scheduling_depth",
}
BOUND = {"parallel_config.numa_bind": True, "parallel_config.numa_bind_nodes": [0, 1]}
INSTALLED = importlib.util.find_spec("vllm") is not None
#: RCCL's variables that add or resize a buffer of an all-reduce, at their defaults.
BUFFERS = {
    "RCCL_CE_ALLREDUCE": "0",
    "NCCL_WIN_ENABLE": "1",
    "NCCL_LSA_TEAM_SIZE": "0",
    "RCCL_DDA_ENABLE": "1",
    "RCCL_DDA_THRESHOLD": "134217728",
    "RCCL_DDA_LL": "1",
    "RCCL_DDA_LL128": "0",
    "RCCL_DDA_LL128_THRESHOLD": "67108864",
    "RCCL_DDA_FABRIC_BUFFER_SIZE": "-1",
    "NCCL_MNNVL_ENABLE": "2",
}


@pytest.fixture
def start(monkeypatch, tmp_path):
    """An eager start's config, with the settings `changed` names moved: vLLM's
    own on its ROCm platform's kernels, or a stand-in without vLLM."""
    monkeypatch.setenv(laws.ASKED, '{"disable_log_stats": false, "numa_bind": null}')
    if INSTALLED:
        from vllm import config as vllm
        from vllm import platforms

        class Platform(type(platforms.current_platform)):
            device_type = "cuda"  # vLLM's own reads a device as it is imported

        monkeypatch.setattr(platforms, "_current_platform", Platform())
    else:
        switch = "VLLM_BATCH_INVARIANT"
        factors = lambda: {switch: os.environ.get(switch) == "1"}
        monkeypatch.setitem(sys.modules, "vllm.envs", NS(compile_factors=factors))
    model = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "num_hidden_layers": 2,
        "vocab_size": 512,
        "max_position_embeddings": 4096,
        "dtype": "bfloat16",
    }

    def make(**changed):
        made = config(tmp_path / "model")
        (tmp_path / "model" / "config.json").write_text(json.dumps(model))
        if INSTALLED:
            ops = {n.rpartition(".")[2]: v for n, v in memory.EAGER_OPS.items()}
            made = vllm.VllmConfig(
                model_config=vllm.ModelConfig(
                    model=str(tmp_path / "model"), enforce_eager=True
                ),
                kernel_config=vllm.KernelConfig(ir_op_priority=ops),
                device_config=vllm.DeviceConfig(device="cpu"),
            )
            # The base platform resolves this off the ROCm one's.
            made.scheduler_config.disable_hybrid_kv_cache_manager = None
        else:
            made.scheduler_config.async_scheduling = True
            made.parallel_config.data_parallel_size = 1
            changed = dict.fromkeys(laws.RECORDED | READ) | changed
        for name, value in changed.items():
            path, _, last = name.rpartition(".")
            holder = attrgetter(path)(made) if path else made
            if value is not None or not hasattr(holder, last):
                setattr(holder, last, value)
        return made

    return make


def key(kind, vllm_config, *, widths="one", image="sha256:a", ptl="disabled"):
    platform = machine_platform(SPEC) | {"ptl": ptl}
    return laws.key(kind, vllm_config, platform, WIDTHS[widths], image, MODEL)


def moved(kind, before, after):
    return sorted(differ(before[kind], after[kind]))


@pytest.mark.parametrize(
    "case, step, host",
    [
        ({}, [], []),
        ({"env": True}, ["VLLM_BATCH_INVARIANT"], ["VLLM_BATCH_INVARIANT"]),
        ({"image": "sha256:b"}, ["image"], ["image"]),
        ({"ptl": "enabled"}, ["ptl"], []),
        ({"widths": "tp2"}, ["tensor_parallel_size"], ["tensor_parallel_size"]),
        ({"widths": "dp2"}, [], ["data_parallel_size"]),
        ({"scheduler_config.async_scheduling": False}, [], ["async_scheduling"]),
        ({"cache_config.block_size": 32}, ["block_size"], ["block_size"]),
        (BOUND, [], ["numa_bind", "numa_bind_nodes"]),
        ({"parallel_config.numa_bind_cpus": ["0-3"]}, [], ["numa_bind_cpus"]),
        # As vLLM leaves a start that asked for no binding, on a host it could bind.
        (BOUND | {"parallel_config._numa_bind_auto": True}, [], ["numa_bind_auto"]),
        # Which steps are made, or a label: neither moves a step's time.
        ({"scheduler_config.max_num_seqs": 7, "instance_id": "b"}, [], []),
        (
            {"kv_transfer_config": NS(kv_connector="C", kv_role="kv_producer")},
            ["kv_connector", "kv_role"],
            ["kv_connector", "kv_role"],
        ),
    ],
)
def test_a_law_is_keyed_by_what_moves_its_time(monkeypatch, start, case, step, host):
    before = {kind: key(kind, start()) for kind in (STEP, HOST)}
    assert before[STEP]["attention_backend"] == ["ROCM_ATTN"]
    case = dict(case)
    if case.pop("env", None):
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    given = {n: case.pop(n) for n in ("image", "ptl", "widths") if n in case}
    after = {kind: key(kind, start(**case), **given) for kind in (STEP, HOST)}
    assert (moved(STEP, before, after), moved(HOST, before, after)) == (step, host)


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize(
    "name, value, readings",
    [
        ("NCCL_SHM_DISABLE", "1", ["engine_config.NCCL_SHM_DISABLE"]),
        ("NCCL_ALGO", "Tree", []),
        ("NCCL_ALGO", "", []),
        ("NCCL_PROTO", "^LL128", []),
        ("RCCL_OVERRIDE_ALGO", "Tree", []),
        ("RCCL_OVERRIDE_PROTO", "LL", []),
        ("RCCL_DIRECT_ALLGATHER_THRESHOLD", "-1", []),
        ("TORCH_NCCL_NAN_CHECK", "1", []),
        ("NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK", "1", []),
        *((name, "7", [f"engine_config.{name}"]) for name in BUFFERS),
    ],
)
def test_a_key_states_what_moves_an_all_reduce_where_a_rank_has_a_peer(
    monkeypatch, tmp_path, start, name, value, readings, from_file
):
    def keys():
        pair = config(tmp_path / "model", tp=2), machine_platform(SPEC)
        held = memory.key(*pair, WIDTHS["tp2"], MODEL).values
        return held, {
            (w, k): key(k, start(), widths=w) for w in WIDTHS for k in (STEP, HOST)
        }

    monkeypatch.setenv("HOME", str(tmp_path))
    held, before = keys()
    if from_file:
        (tmp_path / ".rccl.conf").write_text(f"{name}={value}\n")
    else:
        monkeypatch.setenv(name, value)
    now, after = keys()
    assert differ(held, now) == readings
    for (widths, kind), law in before.items():
        other = after[widths, kind]
        if widths != "tp2":
            assert other == law
            continue
        assert other[name] == value
        for theirs, ours in ((law, other), (other, law)):
            there, here = theirs.get(name), ours.get(name)
            said = f"law is another engine's: {name} {there!r}, this run's {here!r}"
            with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
                refuse_key("law", theirs, ours)


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize("name", ["NCCL_NET_DISABLE_INTRA", "RCCL_P2P_NET_DISABLE"])
def test_a_start_over_the_network_cards_is_refused_where_a_rank_has_a_peer(
    monkeypatch, tmp_path, start, name, from_file
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(name, "1")  # its default
    assert name not in key(STEP, start(), widths="tp2")
    if from_file:
        monkeypatch.delenv(name)
        (tmp_path / ".rccl.conf").write_text(f"{name}=0\n")
    else:
        monkeypatch.setenv(name, "0")
    assert name not in key(STEP, start())
    with pytest.raises(ValueError, match=f"^{name}: sends .* a key cannot state;"):
        key(STEP, start(), widths="tp2")


@pytest.mark.parametrize("empty", [False, True])
def test_no_key_states_a_buffers_variable_at_its_default(
    monkeypatch, tmp_path, start, empty
):
    def keys():
        pair = config(tmp_path / "model", tp=2), machine_platform(SPEC)
        tp2 = [key(kind, start(), widths="tp2") for kind in (STEP, HOST)]
        return memory.key(*pair, WIDTHS["tp2"], MODEL).values, *tp2

    before = keys()
    for name, default in BUFFERS.items():
        monkeypatch.setenv(name, "" if empty else default)
    assert keys() == before


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("model_config.quantization", "fp8", "model_config.quantization: "),
        ("model_config.enforce_eager", False, "vLLM's laws are an eager start's"),
    ],
)
def test_a_start_the_key_cannot_state_is_refused(start, name, value, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        key(STEP, start(**{name: value}))


class Device:
    """A clock and one device's queue, `now` and `free` its seconds: a kernel
    starts once it is launched and those before it have ended."""

    now, free, blocked = 100.0, 0.0, 0.0

    def __init__(self, evicted):
        self.evicted = evicted  # KFD's count of the ms it stopped the queue for

    def run(self, seconds, evicted_ms=0):
        self.free = max(self.now, self.free) + seconds + evicted_ms / 1e3
        was = int(self.evicted.read_text())
        self.evicted.write_text(f"{was + evicted_ms}\n")

    def event(self, enable_timing):
        event = NS(record=lambda: setattr(event, "at", max(self.now, self.free)))
        event.query = lambda: event.at <= self.now
        event.synchronize = lambda: setattr(self, "now", max(self.now, event.at))
        event.elapsed_time = lambda end: (end.at - event.at) * 1e3
        return event

    def torch(self):
        """The calls the recorder makes: a product takes 40 ms at its first
        width, where KFD stops its third run for 60 ms more."""
        stops = iter([0, 0, 60])
        return NS(
            cuda=NS(Event=self.event),
            ones=lambda n, *_, device: float(n * n),
            empty_like=lambda a: None,
            mm=lambda a, b, out: self.run(0.04 * (a / 8192) ** 3, next(stops, 0)),
        )


class GpuWorker:
    """vLLM's GPU worker, whose launch takes its step's `launch_s`, 3 ms of it
    in a blocking call, and its kernels 10 ms once they start."""

    def __init__(self, vllm_config, device):
        self.vllm_config, self.rank, self.device = vllm_config, 0, device
        self.parallel_config = vllm_config.parallel_config
        # A KV read of 50 ms, 10 of them in a blocking call.

        def load(metadata):
            device.now += 0.05
            device.blocked += 0.01

        self.connector = NS(start_load_kv=load)
        self.model_runner = NS(kv_connector=NS(kv_connector=self.connector))

    def init_device(self):
        pass

    def get_model(self):
        return MODEL

    def compile_or_warm_up_model(self):
        self.execute_model(NS(total_num_scheduled_tokens=1, launch_s=1.0))
        self.sample_tokens(None)
        return "times"

    def execute_model(self, so):
        if getattr(so, "has_sync_kv_loads", False):
            self.connector.start_load_kv(None)
        self.device.run(0.010, getattr(so, "evicted_ms", 0))
        self.device.now += so.launch_s
        self.device.blocked += 0.003

    def sample_tokens(self, grammar_output):
        self.device.free = max(self.device.free, self.device.now)
        return "output"


@pytest.fixture
def recording(monkeypatch, tmp_path):
    """The recorder over stand-ins for vLLM's modules, on `device`."""
    modules = {
        "vllm.distributed": NS(get_tp_group=None),
        "vllm.v1.worker": NS(gpu_worker=NS(Worker=GpuWorker), extensible_kv_cache=None),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    # Its own copy, over these stand-ins alone.
    spec = importlib.util.find_spec("compass.engines.vllm.record")
    record = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(record)
    evicted = tmp_path / "kfd/proc/7/stats_1/evicted_ms"
    evicted.parent.mkdir(parents=True)
    evicted.write_text("0\n")
    monkeypatch.setattr(node, "KFD", tmp_path / "kfd")
    monkeypatch.setattr(node, "kfd_pid", lambda: "7")
    device = Device(evicted)
    monkeypatch.setattr(serve_record, "torch", device.torch())
    monkeypatch.setattr(record, "time", NS(monotonic=lambda: device.now))

    def dumps(line):  # each line the recorder writes takes it 0.7 ms
        device.now += 0.0007
        return json.dumps(line)

    monkeypatch.setattr(record, "json", NS(dumps=dumps, loads=json.loads))
    tool = lambda: (int(device.blocked * 1e9), 0)
    monkeypatch.setattr(node, "loaded", lambda: tool)
    monkeypatch.setattr(measure, "INFINIBAND", tmp_path / "infiniband")
    told = {"out": str(tmp_path), "cards": 1, "image": "sha256:a"}
    told["platform"] = machine_platform(SPEC)
    monkeypatch.setenv(record.RECORD, json.dumps(told))
    return NS(module=record, device=device, out=tmp_path)


AINIC, MLX, BNXT = ("0x1dd8", "0x1002"), ("0x15b3", "0x1021"), ("0x14e4", "0x1760")


def cards(monkeypatch, at, held):
    """A node with the network cards `held`, each one's vendor and device by name."""
    monkeypatch.setattr(measure, "INFINIBAND", at)
    for name, ids in held.items():
        (device := at / name / "device").mkdir(parents=True)
        for file, text in zip(("vendor", "device"), ids):
            (device / file).write_text(f"{text}\n")


@pytest.mark.parametrize(
    "tp, counts", [(2, False), (4, False), (8, True), (12, False), (16, True)]
)
def test_a_law_on_a_multiple_of_8_ranks_is_of_one_kind_of_network_card(
    monkeypatch, tmp_path, recording, start, request, tp, counts
):
    made = start(**{"parallel_config.tensor_parallel_size": tp})
    group = NS(device_group=None)
    monkeypatch.setattr(recording.module, "get_tp_group", lambda: group)
    nodes = {"none": {}, "mlx": {"mlx5_0": MLX}, "other": {"rdma1": AINIC}}
    nodes["ainic"] = {"ionic_0": AINIC}
    widths, law, held = memory.Topology(tp=tp, dp=1), {}, {}
    for name, its in nodes.items():
        cards(monkeypatch, tmp_path / name, its)
        worker = recording.module.Worker(made, recording.device)
        worker.init_device()
        worker.compile_or_warm_up_model()
        head = (tmp_path / "worker-dp0-0.jsonl").read_text().splitlines()[0]
        law[name] = json.loads(head)["keys"]
        platform = machine_platform(SPEC) | {"network_card": name}
        pair = config(tmp_path / "readings", tp=tp), platform
        held[name] = memory.key(*pair, widths, MODEL)
    assert law["none"] == law["mlx"] and law["ainic"] == law["other"]
    for kind in (STEP.value, HOST.value):
        apart = ["network_card"] if counts else []
        assert differ(law["none"][kind], law["ainic"][kind]) == apart
    assert held["none"] == held["ainic"]

    # Only now: the fixture stands in for the modules `start` imports.
    simulated = request.getfixturevalue("runner")
    at = {"node": {"host": "n", "cards": [{"bus": "0"}]}}
    for its, fits in (("none", None), ("ainic", "ainic")):
        keys = law[its]
        run = {"vllm_image": "sha256:a", "host": at | {"key": keys[HOST.value]}}
        run["host"]["laws"] = {}
        run["step_linear"] = at | {"vllm_key": keys[STEP.value]}
        for card, here in itertools.product((None, "ainic", "mlx"), nodes):
            monkeypatch.setattr(measure, "INFINIBAND", tmp_path / here)
            interconnect = MACHINE["interconnect"]
            if card:
                interconnect = interconnect | {"network_card": card}
            run["machine"] = MACHINE | {"interconnect": interconnect}
            said = f"network_card {fits!r}, this run's {card!r}$"
            refused = counts and card != fits
            with pytest.raises(ValueError, match=said) if refused else nullcontext():
                simulated.refuse_unfitted(run, made, widths, MODEL)


@pytest.mark.parametrize(
    "held, env, ainic",
    [
        ({"a": AINIC, "b": AINIC, "c": MLX}, {}, True),
        ({"a": AINIC, "b": MLX}, {}, False),
        ({"a": AINIC, "b": BNXT}, {}, True),
        ({"a": AINIC, "b": ("0x8086", "0x1")}, {}, False),
        ({"a": AINIC, "b": ()}, {}, True),  # RCCL passes over one without the files
        ({"a": ("0x1dd8", "0x2002")}, {}, False),
        ({"a": AINIC}, {"RCCL_AINIC_ROCE": "0"}, False),
        ({"a": AINIC}, {"RCCL_AINIC_ROCE": "no"}, False),  # read as 0
        ({"a": AINIC}, {"RCCL_AINIC_ROCE": ""}, True),  # as unset
        ({"a": AINIC, "b": BNXT}, {"RCCL_AINIC_ROCE": "0x1"}, False),
        ({"a": AINIC, "b": AINIC, "c": BNXT}, {"RCCL_AINIC_ROCE": "0x1"}, True),
        ({"a": AINIC, "b": BNXT}, {"RCCL_AINIC_ROCE": "4294967297"}, True),  # not 1
        ({"a": AINIC, "bx": MLX}, {"NCCL_IB_HCA": "^c,b:1"}, True),
        ({"a": AINIC, "bx": MLX}, {"NCCL_IB_HCA": "=b"}, False),
        ({"ax": AINIC, "b": MLX}, {"NCCL_IB_HCA": "a:1"}, True),
        ({"a": AINIC}, {"NCCL_IB_HCA": "^"}, False),
        ({"a": MLX}, {"NCCL_NET": "ROCM-ib"}, True),
    ],
)
def test_the_main_card_is_the_one_rccl_takes(monkeypatch, tmp_path, held, env, ainic):
    cards(monkeypatch, tmp_path / "ib", held)
    lines = [f"{name}={value}\n" for name, value in env.items()]
    (tmp_path / ".rccl.conf").write_text("".join(lines))
    assert measure.ainic(str(tmp_path)) == ainic


def test_a_card_that_cannot_be_read_is_an_error(monkeypatch, tmp_path):
    cards(monkeypatch, tmp_path, {"a": ()})
    (file := tmp_path / "a/device/vendor").mkdir()
    with pytest.raises(OSError, match=str(file)):
        measure.ainic(None)


def recorded(recording, vllm_config, outputs, ahead=0):
    """The record of a serve of `outputs`, each step launched before the `ahead` ones
    ahead of it are handed over: a schedule takes 2 ms and a hand-over 1 ms, around which
    the loop takes the step's `take_s` and `loop_s`, 0.2 ms of that in `post_step`. For a
    None among them the loop schedules nothing, as vLLM's does once it is paused."""
    device = recording.device
    worker = recording.module.Worker(vllm_config, device)
    worker.init_device()
    assert worker.compile_or_warm_up_model() == "times"

    def tick(seconds, value=None):
        device.now += seconds
        return value

    class EngineCoreProc:
        def __init__(self):
            self.vllm_config, left = vllm_config, filter(None, outputs)
            self.scheduler = NS(
                schedule=lambda: tick(0.002, next(left)),
                update_from_output=lambda so, output: tick(0.001),
            )

        def post_step(self, model_executed):
            tick(0.0002)

        def has_work(self):
            return self.work

        def run_busy_loop(self):
            flying = collections.deque()
            for left in range(len(outputs) - 1, -1 - ahead, -1):
                so, ran = None, False
                if left >= 0 and outputs[-1 - left]:
                    so = self.scheduler.schedule()
                    worker.execute_model(so)
                    if ran := so.total_num_scheduled_tokens > 0:
                        assert worker.sample_tokens(None) == "output"
                    flying.append((so, device.free))
                if len(flying) > ahead or so is None:
                    so, end = flying.popleft()
                    device.now = max(device.now, end) + so.take_s
                    self.scheduler.update_from_output(so, "output")
                    self.work = left > 0 and not so.idle_s
                self.post_step(ran)
                tick(so.loop_s - 0.0002 + so.idle_s)

    recording.module.stamp(NS(EngineCoreProc=EngineCoreProc))
    EngineCoreProc().run_busy_loop()
    ended = {"host": "n", "cards": [{"bus": "0"}], "serve": ["m"]}
    (recording.out / "node.json").write_text(json.dumps(ended))
    return serve_record.read(recording.out)


def step(rows, launch_s=0.020, reads=False, evicted_ms=0, idle_s=0, **kwargs):
    so = _so(**kwargs, **rows)
    so.total_num_scheduled_tokens = sum(rows.values())
    so.launch_s, so.has_sync_kv_loads = launch_s, reads
    so.evicted_ms, so.idle_s = evicted_ms, idle_s
    so.take_s, so.loop_s = 0.0004, 0.0003
    return so


@pytest.fixture
def one_cpu():
    """This process on one of its CPUs, whose number it is."""
    held = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {max(held)})
    yield str(max(held))
    os.sched_setaffinity(0, held)


def test_a_serve_is_not_recorded_beside_another_process(recording, monkeypatch):
    def busy(gpus, when):
        raise ValueError(f"GPU {gpus[0]} is held {when}")

    monkeypatch.setattr(measure, "_platform", lambda gpus: machine_platform(SPEC))
    monkeypatch.setattr(measure, "_quiet", busy)
    monkeypatch.setattr(node, "_device", lambda gpus: ["0000:80:00.0"])
    monkeypatch.setattr(serve_record, "_card", lambda gpu: {"bus": gpu})
    out = recording.out / "serve"
    flags = ["--gpu", "1", "--host", "n", "--image", "sha256:a", "--out", str(out)]
    with pytest.raises(ValueError, match="held before the start"):
        recording.module.main([*flags, "--", "m"])
    assert not out.exists()


@pytest.mark.parametrize(
    "process, ended",
    [
        (None, False),
        ("engine-dp0", False),
        ("worker-dp0-0", False),
        ("worker-dp0-0", True),
    ],
)
def test_a_serve_the_host_moved_is_refused(
    recording, start, monkeypatch, tmp_path, process, ended
):
    pids, own = {"engine-dp0": os.getpid(), "worker-dp0-0": 0}, f'"pid": {os.getpid()}'
    status = "Cpus_allowed_list:\t{}\nMems_allowed_list:\t0-1\n".format
    for pid in ("self", *pids.values()):
        (tmp_path / f"proc/{pid}").mkdir(parents=True)
        (tmp_path / f"proc/{pid}/status").write_text(status("0-223"))
    monkeypatch.setattr(serve_record, "PROC", tmp_path / "proc/self")
    monkeypatch.setattr(serve_record, "watch_host", Path.touch)
    monkeypatch.setattr(measure, "_platform", lambda gpus: None)
    monkeypatch.setattr(measure, "_quiet", lambda gpus, when: None)
    monkeypatch.setattr(node, "_device", lambda gpus: [])
    monkeypatch.setattr(node, "hip_visible", lambda gpus: "0")
    whole = recorded(recording, start(), [step({"a": 4}, new=[_new("a", 4)])])
    worker = tmp_path / "worker-dp0-0.jsonl"
    worker.write_text(worker.read_text().replace(own, '"pid": 0'))
    # The server writes its files, the host moves a process or it ends, and the recording
    # is stopped. No process outlives the server.
    (tmp_path / "status").write_text(status("0-55,112-167"))
    pid = pids.get(process, "self")
    run = f"trap : TERM; cd {tmp_path}; cp *-dp*.jsonl out; "
    run += f"{'rm -r' if ended else 'cp status'} proc/{pid}; "
    run += "kill -INT $PPID; sleep 60; rm -r proc"
    args = NS(gpu=[0], out=tmp_path / "out", image="a", host="n", serve=["m"])
    told = f"{process}'s process {pid} "
    if ended:
        told += f"ended before the recording was stopped; see {args.out / 'server.log'}"
    else:
        told += "might run on CPUs 0-223 at its start and 0-55,112-167 at its end, so "
        told += "something on the host moved it"
    with pytest.raises(ValueError, match=told) if process else nullcontext():
        serve_record.serve(args, ["sh", "-c", run], "RECORD")
    assert (args.out / "node.json").exists() == (not process)
    if not process:
        assert serve_record.read(args.out)["steps"] == whole["steps"]
        assert not any("pid" in told for told in whole["node"]["processes"].values())


def test_a_recorded_serve_reads_back_step_by_step(recording, start, one_cpu):
    vllm_config = start()
    outputs = [
        step({"a": 4}, new=[_new("a", 4)]),
        step({"a": 1}, cached=[("a", 4)]),
        step({"a": 1, "b": 5}, cached=[("a", 5)], new=[_new("b", 5)]),
        step({"a": 1, "b": 1}, cached=[("a", 6), ("b", 5)]),
        step({"a": 1, "b": 1}, cached=[("a", 7), ("b", 6)], launch_s=0.060),
        step({}),  # with nothing to run, which is no step of the record
        step({"b": 1}, cached=[("b", 7)], finished=["a"]),
        step({"b": 1}, cached=[("b", 8)]),
        step({"b": 1}, cached=[("b", 9)], idle_s=0.05),  # until c arrives
        step({"c": 1}, new=[_new("c", 8, computed=7, num_logprobs=1)], reads=True),
        step({"c": 1}, cached=[("c", 8)]),
        step({"c": 1}, cached=[("c", 9)]),
        step({"c": 1}, cached=[("c", 10)]),
        # Its launch outlasts the long kernel.
        step({"c": 1}, cached=[("c", 11)], launch_s=0.150),
        step({"c": 1}, cached=[("c", 12)]),
        step({"c": 1}, cached=[("c", 13)]),
        step({"c": 1}, cached=[("c", 14)]),
        step({"c": 1}, cached=[("c", 15)], evicted_ms=40),
        step({"c": 1}, cached=[("c", 16)]),
    ]
    record = recorded(recording, vllm_config, outputs)

    steps = record["steps"]
    assert [s["step"] for s in steps] == list(range(len(outputs) - 1))
    mixed = (RequestShape(1, 6, decode=True), RequestShape(5, 5, decode=False))
    assert steps[2]["requests"] == mixed
    assert steps[8]["requests"] == (RequestShape(1, 8, decode=True),)
    # Only the held step's kernels run back to back; the others wait for the launch.
    elapsed = {s["kind"]: s["elapsed_s"] for s in steps[:4]}
    expected = {"held": 0.010, "behind": 0.020, "after": 0.020, "free": 0.020}
    assert elapsed == pytest.approx(expected)
    assert steps[8]["kind"] == "free"  # it reads KV in a held step's place
    device = {s["step"]: s["device_s"] for s in steps if "device_s" in s}
    assert device == pytest.approx({0: 0.010, 4: 0.010})
    # Steps 2, 6, 10 and 14 are launched straight from the wait for a held one.
    host = {s["step"]: (s["E"], s["W_launch"], s["W_post"]) for s in steps if "E" in s}
    assert host == {n: pytest.approx((0.002, 0.017, 0.001)) for n in (3, 7, 8, 11, 15)}
    # 0.4 ms to the take and 0.3 ms from the hand-over, neither holding the 0.7 ms of a
    # line written in it. Behind step 7 the loop waits for c.
    loop = {s["step"]: s["W_loop"] for s in steps if "W_loop" in s}
    assert loop == pytest.approx(dict.fromkeys((3, 8, 11, 15), 7e-4))
    # From c's first step on, a request asked for logprobs.
    assert [s["logprobs"] for s in steps] == [False] * 8 + [True] * 10
    assert steps[8]["read_s"] == pytest.approx(0.05)
    assert steps[16]["evicted_s"] == pytest.approx(0.04)
    assert steps[16]["elapsed_s"] == pytest.approx(0.05)
    for s in steps:
        assert s["now"] < s["launch_end"] <= s["arrived"]
    processes = record["node"].pop("processes")
    assert record["node"] == {"host": "n", "cards": [{"bus": "0"}]}
    assert set(processes) == {"engine-dp0", "worker-dp0-0"}
    for allowed in processes.values():
        assert allowed["cpus"] == one_cpu and re.match(r"\d", allowed["mems"])
    assert record["settings"]["hold_s"] == pytest.approx(0.1, rel=0.05)
    assert record["settings"]["model_config.max_model_len"] == 4096
    platform = json.loads(os.environ[recording.module.RECORD])["platform"]
    for kind in (STEP, HOST):
        ours = laws.key(kind, vllm_config, platform, WIDTHS["one"], "sha256:a", MODEL)
        assert not differ(record["keys"][kind.value], ours)

    # A record from before it stated what each process may use.
    engine = recording.out / "engine-dp0.jsonl"
    engine.write_text(engine.read_text().partition("\n")[2])
    file = recording.out / "worker-dp0-0.jsonl"
    head, *lines = map(json.loads, file.read_text().splitlines())
    del head["allowed"]
    file.write_text("".join(json.dumps(line) + "\n" for line in [head, *lines]))
    older = serve_record.read(recording.out)
    assert older["steps"] == steps
    assert older["node"]["processes"] == dict.fromkeys(processes)

    # A step scheduled while the worker still launched the one before.
    lines[2]["launch_end"] = steps[3]["now"] + 1e-4
    file.write_text("".join(json.dumps(line) + "\n" for line in [head, *lines]))
    # An older record's row, which does not say whether a request asked for logprobs.
    file = recording.out / "engine-dp0.jsonl"
    lines = list(map(json.loads, file.read_text().splitlines()))
    parts = lines[3]["W_take"], lines[4]["W_loop_before"]
    assert parts == pytest.approx((4e-4, 3e-4))
    del next(line for line in lines if line.get("logprobs"))["logprobs"]
    file.write_text("".join(json.dumps(line) + "\n" for line in lines))
    late = serve_record.read(recording.out)["steps"]
    assert "E" not in late[3] and "E" in late[7]
    assert [s["logprobs"] for s in late] == [False] * 9 + [True] * 9


def test_a_pass_that_schedules_nothing_times_no_part_of_the_loop(recording, start):
    rows = [step({"a": 4}, new=[_new("a", 4)])]
    rows += [step({"a": 1}, cached=[("a", n)]) for n in range(4, 11)]
    recorded(recording, start(), [*rows[:3], None, *rows[3:]], ahead=1)
    text = (recording.out / "engine-dp0.jsonl").read_text()
    lines = list(map(json.loads, text.splitlines()[1:]))
    take, loop = (
        {line["step"]: line[part] for line in lines if part in line}
        for part in ("W_take", "W_loop_before")
    )
    # No launch comes before the take of step 2 or of the last. The long kernel of steps
    # 0 and 4 outlasts the launch before theirs.
    assert take == pytest.approx(dict.fromkeys((1, 3, 5, 6), 4e-4))
    # The pass that takes step 2 schedules nothing, so step 2 has no schedule before its
    # take, and the time from step 1's hand-over over that pass is not step 3's.
    assert loop == pytest.approx(dict.fromkeys((1, 4, 5, 6), 3e-4))


@pytest.mark.parametrize("comm", ["VLLM::EngineCor", "sglang::schedul"])
def test_the_hosts_state_is_read_beside_the_scheduler(comm, monkeypatch, tmp_path):
    monkeypatch.setattr(serve_record, "PROC", tmp_path / "proc/self")
    monkeypatch.setattr(serve_record, "CPUS", tmp_path / "cpus")

    def write(files):
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "new").write_text(text)
            (tmp_path / "new").replace(tmp_path / name)

    def ran(*ticks):  # each CPU's busy ticks, over every field but idle and iowait
        line = "cpu{0} {1} {2} {2} {3} {3} {2} {2} {2}\n".format  # as the kernel's
        cpus = (line(c, n // 2, n // 10, 9 * n) for c, n in enumerate(ticks))
        write({"proc/stat": "cpu  9 9 9 9\n" + "".join(cpus) + "intr 7 7\n"})

    def rows(enough):
        for _ in range(200):
            time.sleep(0.05)
            told = serve_record._lines(file) if file.exists() else []
            if enough(told):
                return told
        raise AssertionError(told)

    ran(0, 0, 0)
    file, at = tmp_path / "host.jsonl", "cpus/cpu1"
    serve_record.watch_host(file)
    try:
        assert "cpu" not in rows(len)[0]  # the engine core has not started
        write({f"{at}/cpufreq/scaling_cur_freq": "2900000\n", f"{at}/node1/x": ""})
        write({f"{at}/topology/thread_siblings_list": "1-2\n"})
        write({"proc/7/stat": f"7 (a) b) S {'0 ' * 35}1 0\n"})
        write({"proc/7/comm": f"{comm}\n"})
        rows(lambda told: "cpu" in told[-1])
        ran(50, 100, 200)
        told = rows(lambda told: told[-1]["busy"] == 0 < max(r["busy"] for r in told))
    finally:
        [child.kill() for child in multiprocessing.active_children()]
    seconds = {k: sum(r.get(k, 0) * r["s"] for r in told) for k in ("busy", "sibling")}
    assert seconds == pytest.approx({"busy": 3.5, "sibling": 2.0})
    state = serve_record.host_state(told)
    assert (state["core_cpu_mhz"], state["numa_nodes"]) == (2900.0, ["node1"])
    assert 0 < state["burst_share"] < 1 and state["busy_host"]
    # A burst in one of `n` readings of a length, the first of them before the core's.
    row = {"at": 0, "s": 0.05, "busy": 0, "load": 1.0, "mhz": 1.0, "sibling": 0}
    burst = {**row, "node": "node0", "busy": 31}
    for n, busy in ((33, True), (34, False)):
        rows = [row | {"busy": 99}, burst, *[burst | {"busy": 30}] * (n - 1)]
        state = serve_record.host_state(rows)
        assert (state["burst_share"], state["busy_host"]) == (1 / n, busy)
    assert "unread" in serve_record.host_state(rows[:1])
    assert "stop" in serve_record.host_state(rows, ends=1)["unread"]


V1 = ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us", "cpu/cgroup.procs")
V2 = ("cpu.max", "cgroup.procs")


@pytest.mark.parametrize(
    "files, texts, quota",
    [
        (V1, ("800000", "100000", "1\n{pid}"), 8.0),
        (V1, ("-1", "100000", "1\n{pid}"), "none"),
        (V1, ("-1", "100000", "1\n{pid}0"), "unknown"),  # another cgroup's top
        (V2, ("150000 100000", "{pid}"), 1.5),
        (V2, ("max 100000", "{pid}"), "none"),
        (V2[1:], ("{pid}",), "unknown"),  # as at a host's root cgroup
    ],
)
def test_a_process_states_its_cpu_quota_and_memory_policy(
    recording, monkeypatch, tmp_path, files, texts, quota
):
    for root in ("PROC", "CGROUP"):
        monkeypatch.setattr(serve_record, root, tmp_path)
    status = "Cpus_allowed_list:\t0-7\nMems_allowed_list:\t0-1\n"
    (tmp_path / "status").write_text(status)
    told = {"cpus": "0-7", "mems": "0-1"}
    unread = told | {"cpu_quota": "unknown", "mem_policy": "unknown"}
    assert serve_record._allowed() == unread
    for file, text in zip(files, texts):
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).write_text(text.format(pid=os.getpid()) + "\n")
    maps = "10 prefer:1 anon=1 N1=1\n20 bind:0 stack anon=3 N0=3\n30 default\n"
    (tmp_path / "numa_maps").write_text(maps)
    assert serve_record._allowed() == told | {
        "cpu_quota": quota,
        "mem_policy": "bind:0",
    }


def test_a_record_of_more_ranks_is_read_whole_or_refused(recording, start):
    rows = [step({"a": 4}, new=[_new("a", 4)])]
    rows += [step({"a": 1}, cached=[("a", n)]) for n in (4, 5, 6, 7, 8)]
    recorded(recording, start(), rows)
    out, read = recording.out, lambda: serve_record.read(recording.out)
    text = (out / "worker-dp0-0.jsonl").read_text()
    head, *lines = map(json.loads, text.splitlines())
    width = head["keys"][HOST.value]

    def write(name, lines=lines):
        head["allowed"] = name.removesuffix(".jsonl")
        text = "".join(json.dumps(line) + "\n" for line in [head, *lines])
        (out / name).write_text(text)

    # A worker outside the engine core: a step is taken from its end on the device, or
    # from when the worker was done with its launch where that is later.
    engine = (out / "engine-dp0.jsonl").read_text()
    ran = [json.loads(line) for line in engine.splitlines()[1:]]
    assert "W_loop" in read()["steps"][3]  # by the engine core's own worker
    width["executor"] = "mp"
    (out / "engine-dp0.jsonl").write_text(engine.replace("W_take", "own"))
    for late, longer in ((2e-4, 0), (0, 3e-4)):
        told = [dict(line) for line in lines]
        told[4]["left_before"] = lines[3]["launch_end"] + late
        told[3]["elapsed_s"] += longer
        write("worker-dp0-0.jsonl", told)
        taken = ran[3]["arrived"] - lines[3]["launch_end"] - late - longer
        loop = pytest.approx(taken + ran[4]["W_loop_before"])
        assert read()["steps"][3]["W_loop"] == loop
    # The next is scheduled before the launch is over, so it waits for the worker: its
    # `E` is no schedule's, its launch takes in the worker's turn to it, and the rest
    # stands. Behind a long kernel no end is known.
    told[2]["launch_end"] = ran[3]["now"] + 1e-6
    alone = read()["steps"][3]["W_launch"]
    told[3]["left_before"] = told[3]["launched"] - 1e-4
    write("worker-dp0-0.jsonl", told)
    timed = {"E", "W_launch", "W_post", "W_loop"} & read()["steps"][3].keys()
    assert timed == {"W_launch", "W_post", "W_loop"}
    assert read()["steps"][3]["W_launch"] == pytest.approx(alone + 1e-4)
    told[0]["elapsed_s"] = 9
    write("worker-dp0-0.jsonl", told)
    assert "W_loop" not in read()["steps"][3]

    width["tensor_parallel_size"] = 2
    write("worker-dp0-0.jsonl")
    with pytest.raises(ValueError, match="holds 1 of DP rank 0's 2 TP ranks' files"):
        read()
    # The second rank's launch outlasts its long kernel, then KFD stops its queues.
    other = [dict(line) for line in lines]
    for n, name, value, held in [(4, "exposed", True, [0]), (0, "evicted_s", 0.04, [])]:
        other[n][name] = value
        write("worker-dp0-1.jsonl", other)
        assert [s["step"] for s in read()["steps"] if "device_s" in s] == held

    width["data_parallel_size"] = 2
    write("worker-dp0-0.jsonl")
    with pytest.raises(ValueError, match="holds 1 DP ranks' files"):
        read()
    engine = (out / "engine-dp0.jsonl").read_text()
    (out / "engine-dp1.jsonl").write_text(engine)
    for rank in (0, 1):
        write(f"worker-dp1-{rank}.jsonl")
    ran = [(s["dp"], s["step"]) for s in read()["steps"] if "device_s" in s]
    assert ran == [(1, 0), (1, 4)]
    allowed = read()["node"]["processes"]
    assert all(allowed[name] == name for name in ("worker-dp0-1", "worker-dp1-1"))
    width["image"] = "sha256:b"
    write("worker-dp1-0.jsonl")
    with pytest.raises(ValueError, match=r"host_laws keys differ in \['image'\]"):
        read()


def test_a_data_parallel_moe_start_is_refused(recording, start):
    # The width vLLM leaves such a rank, whose engine core runs another loop.
    vllm_config = start(**{"parallel_config.data_parallel_size": 2})
    worker = recording.module.Worker(vllm_config, recording.device)
    with pytest.raises(ValueError, match="^a data-parallel MoE start"):
        worker.init_device()


def test_a_worker_without_the_blocking_call_tool_is_refused(
    recording, monkeypatch, start
):
    monkeypatch.setattr(node, "loaded", lambda: None)
    worker = recording.module.Worker(start(), recording.device)
    with pytest.raises(ValueError, match="^the blocking-call tool is not loaded"):
        worker.init_device()


@pytest.mark.parametrize("host", [[], ["--host", ""]])
def test_a_recording_that_does_not_name_its_node_is_refused(recording, host):
    argv = ["--gpu", "0", "--out", str(recording.out / "new"), "--image", "sha256:a"]
    with pytest.raises(SystemExit):
        recording.module.main([*argv, *host, "--", "m"])
    assert not (recording.out / "new").exists()


def test_a_step_ends_by_its_device_or_by_its_launch():
    # A prefill, which the device runs past its launch.
    assert laws.launch(0, 2, 0) == 2
    assert laws.charge(2, W_launch=20, D=50, end_before=0) == (22, 52)
    # A decode scheduled as it launches: it launches next, and runs behind it.
    assert laws.launch(10, 2, 22) == 22
    assert laws.charge(22, W_launch=20, D=6, end_before=52) == (42, 58)
    # A decode on an idle device ends with its launch.
    assert laws.launch(60, 2, 42) == 62
    assert laws.charge(62, W_launch=20, D=6, end_before=58) == (82, 82)
    # One whose KV reads, started as it launches at 92, end at 122.
    assert laws.launch(90, 2, 82) == 92
    assert laws.charge(122, W_launch=20, D=30, end_before=82) == (142, 152)
