# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's plugin and simulated worker under a run, without SGLang: the hook
targets `plugin.general` registers, each with its hook type, its refusal of one
SGLang does not apply, and the exit an error in it becomes; the refusals of
`runner.Runner.initialize`; the free memory `Runner.alloc_memory_pool` sizes the
KV pool from; and the step `runner.Worker` charges on its LP's clock, under the
overlap schedule and without it.

SGLang is in no gate image, so the modules `runner` imports are stand-ins whose
every name is a class that keeps its keyword arguments, and `runner` is loaded
over them as a module no other test sees. The tests over SGLang's own code, its
`PrefillDelayer`, its arguments and its overlap loops, skip where SGLang is
absent.
"""

import contextlib
import dataclasses
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch
from test_sglang_memory import _readings, entry, server_args
from test_vllm_abort import answers
from torch import nn

from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.cost.artifacts import Kind, keyed_platform, machine_platform
from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import Module, _work
from compass.engines.sglang import measure, plugin, project
from compass.engines.sglang.clock_modules import CLOCK_MODULES
from compass.engines.sglang.memory import free_bytes

M = "sglang.srt.managers."
CONTROLLER = M + "data_parallel_controller.DataParallelController."
#: Each hook `general` registers under a run: its target and hook type.
REGISTERED = [
    (CONTROLLER + "__init__", "around"),
    (CONTROLLER + "event_loop", "replace"),
    (M + "io_struct.sock_recv", "replace"),
    ("sglang.srt.entrypoints.http_server._freeze_gc_after_server_warmup", "replace"),
    ("sglang.srt.entrypoints.http_server._setup_and_run_http_server", "around"),
    ("sglang.srt.distributed.bootstrap._bind_threads_if_cpu", "replace"),
    ("sglang.srt.utils.device.is_gfx95_supported", "replace"),
    ("sglang.srt.utils.device.is_gfx1250_supported", "replace"),
    ("sglang.srt.utils.device.get_device_capability", "replace"),
    (
        "sglang.srt.configs.model_config.ModelConfig._verify_quantization",
        "around",
    ),
    (
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors"
        + ".CompressedTensorsConfig._check_scheme_supported",
        "around",
    ),
    ("sglang.srt.layers.rotary_embedding.factory.get_rope_wrapper", "around"),
    ("sglang.srt.arg_groups.pipeline.run_resolution_pipeline", "around"),
    ("sglang.srt.runtime_context.publish", "around"),
    (M + "prefill_delayer._State.__init__", "around"),
    ("sglang.srt.beam_search.coordinator.BeamCoordinator.validate_and_init", "replace"),
    (
        "sglang.srt.entrypoints.openai.serving_base.OpenAIServingBase.handle_request",
        "around",
    ),
    (M + "tokenizer_control_mixin.TokenizerControlMixin.get_internal_state", "replace"),
    (M + "tokenizer_control_mixin.TokenizerControlMixin.start_profile", "replace"),
    (M + "tokenizer_control_mixin.TokenizerControlMixin.stop_profile", "replace"),
    (
        "sglang.srt.entrypoints.openai.serving_transcription"
        + ".OpenAIServingTranscription.create_transcription",
        "replace",
    ),
    (M + "tokenizer_manager.TokenizerManager.pause_generation", "around"),
    (M + "scheduler.Scheduler.__init__", "around"),
    (M + "scheduler.Scheduler.init_tp_model_worker", "replace"),
    (M + "scheduler.Scheduler.run_event_loop", "around"),
    (M + "scheduler.Scheduler.maybe_sleep_on_idle", "replace"),
    (M + "scheduler.Scheduler.on_idle", "around"),
    (M + "detokenizer_manager.DetokenizerManager.__init__", "around"),
    (M + "detokenizer_manager.DetokenizerManager.event_loop", "around"),
    (M + "tokenizer_manager.TokenizerManager.__init__", "around"),
]
#: The registrations whose hook is a function of the plugin's, by name.
NAMED = {
    (CONTROLLER + "event_loop", "replace"): "_controller_loop",
    (M + "io_struct.sock_recv", "replace"): "_sock_recv",
    (
        M + "scheduler.Scheduler.init_tp_model_worker",
        "replace",
    ): "_init_tp_model_worker",
    (M + "prefill_delayer._State.__init__", "around"): "_delay_start",
    ("sglang.srt.arg_groups.pipeline.run_resolution_pipeline", "around"): "_resolve",
    (
        "sglang.srt.layers.rotary_embedding.factory.get_rope_wrapper",
        "around",
    ): "_rope",
    (M + "scheduler.Scheduler.on_idle", "around"): "_on_idle",
    (
        "sglang.srt.entrypoints.http_server._setup_and_run_http_server",
        "around",
    ): "_serve",
}
#: The SGLang modules `runner` imports.
SGLANG = (
    "sglang.srt.configs.load_config",
    "sglang.srt.environ",
    "sglang.srt.layers.logits_processor",
    "sglang.srt.managers.tp_worker",
    "sglang.srt.managers.utils",
    "sglang.srt.mem_cache.kv_cache_configurator",
    "sglang.srt.mem_cache.memory_pool",
    "sglang.srt.model_executor.model_runner",
    "sglang.srt.model_executor.model_runner_components.layer_setup",
    "sglang.srt.model_executor.model_runner_components.load_model_utils",
    "sglang.srt.model_executor.runner.base_cuda_graph_runner",
    "sglang.srt.model_loader.loader",
    "sglang.srt.model_loader.utils",
    "sglang.srt.runtime_context",
)
MACHINE, MI308X = (
    json.loads((Path(__file__).parents[1] / "machines" / name).read_text())
    for name in ("mi355x-node1.json", "mi308x-node1.json")
)
#: The readings `mvp.sh sglang tp1` serves with, of a start with no other flag.
TP1 = Path(__file__).parents[3] / "scripts/compass/acceptance/mvp_sglang/tp1.json"
MACHINES = Path(__file__).parents[1] / "machines"


class Registry:
    """SGLang's `HookRegistry`, whose `apply_hooks` skips a target it cannot
    resolve."""

    def __init__(self, unresolved):
        self.registered, self.unresolved = [], set(unresolved)
        self._patched = set()
        self.health = []  # what `/health`'s generation was set to

    def register(self, target, hook, hook_type):
        self.registered.append((target, hook, hook_type))

    def apply_hooks(self):
        self._patched |= {t for t, _, _ in self.registered} - self.unresolved


def _general(monkeypatch, tmp_path, unresolved=(), **more):
    """The registry and `io_struct` after `plugin.general` under a run whose
    file has the keys `more`."""
    registry, io_struct = Registry(unresolved), NS(_USE_PICKLE_IPC=True)
    hook_registry = NS(
        HookRegistry=registry,
        HookType=NS(BEFORE="before", AROUND="around", REPLACE="replace"),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", hook_registry)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", NS(io_struct=io_struct))
    health = NS(SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=NS(set=registry.health.append))
    monkeypatch.setitem(sys.modules, "sglang.srt.environ", NS(envs=health))
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    run = {"engine": "sglang", "bound_s": 600.0} | more
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(runfile.ENV, str(tmp_path / "run.json"))
    plugin.general()
    return registry, io_struct


def test_general_registers_each_target_with_its_hook_type(monkeypatch, tmp_path):
    registry, io_struct = _general(monkeypatch, tmp_path)
    registered = registry.registered
    assert sorted((t, k) for t, _, k in registered) == sorted(REGISTERED)
    by_key = {(t, k): h for t, h, k in registered}
    assert {key: by_key[key] for key in NAMED} == {
        key: getattr(plugin, name) for key, name in NAMED.items()
    }
    assert io_struct._USE_PICKLE_IPC is False and registry.health == [False]


#: Prints the settings the key of a server started with each set of flags states, and
#: the names in `memory.IDLE` that are none of SGLang's arguments.
KEYS = """
import os
import sys
os.environ["NCCL_CUMEM_ENABLE"] = "0"  # as SGLang's launch sets it
import msgspec
from sglang.srt.plugins import load_plugins
load_plugins()
from sglang.srt.server_args import ServerArgs, prepare_server_args
from compass.core import runfile
from compass.cost.artifacts import machine_platform
from compass.cost.spec.machine import MachineSpec
from compass.engines.sglang import memory
platform = machine_platform(MachineSpec.from_mapping(runfile.spec()["machine"]))
for flags in sys.argv[2:]:
    args = prepare_server_args(["--model-path", sys.argv[1], *flags.split()])
    args.resolve_once()
    print("key", memory.key(args, platform).values["engine_config"])
fields = {field.name for field in msgspec.structs.fields(ServerArgs)}
print("unknown", *memory.IDLE - fields)
"""


#: Resolves a server's arguments, with an operator's backend and without, as
#: `launch_server.py` does.
RESOLVE = """
import sys
from sglang.srt.plugins import load_plugins
load_plugins()
from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.server_args import prepare_server_args
qwen, mla = sys.argv[1:]
for case in ([qwen], [qwen, "--attention-backend", "triton"], [mla]):
    args = prepare_server_args(["--mem-fraction-static", "0.75", "--model-path", *case])
    args.resolve_once()
    view = resolved_view(args)
    graphs = view.cuda_graph_config.decode.max_bs
    print("resolved", view.attention_backend, view.mem_fraction_static, graphs, view.device)
"""


def _run_file(tmp_path, machine: str, **stated) -> None:
    """Writes the file of a run on the committed `machine` that states `stated`."""
    run = {
        "engine": "sglang",
        "bound_s": 600.0,
        "step_roofline": True,
        "machine": json.loads((MACHINES / f"{machine}.json").read_text()),
    }
    (tmp_path / "run.json").write_text(json.dumps(run | stated))


def _under_a_run(tmp_path, script: str, *args, machine="mi355x-node1") -> list[str]:
    """The lines `script`, over SGLang's own modules, prints given Qwen3-8B's
    directory and `args`, in a process under a run on the committed `machine`."""
    pytest.importorskip("sglang")
    _run_file(tmp_path, machine)
    out = subprocess.run(
        [sys.executable, "-c", script, os.environ["COMPASS_TEST_QWEN3_8B"], *args],
        env=os.environ | {runfile.ENV: str(tmp_path / "run.json")},
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


def test_the_arguments_resolve_as_on_an_amd_gpu(tmp_path):
    # MLA over 8 KV heads: SGLang's ROCm default is aiter at 16 and 128 alone.
    mla = {"architectures": ["MiniCPM3ForCausalLM"], "model_type": "minicpm3"}
    heads = {"num_attention_heads": 40, "num_key_value_heads": 8}
    (tmp_path / "config.json").write_text(json.dumps(mla | heads))
    out = _under_a_run(tmp_path, RESOLVE, tmp_path)
    assert [x for x in out if x.startswith("resolved")] == [
        "resolved aiter 0.6375 512 cpu",
        "resolved triton 0.75 512 cpu",
        "resolved triton 0.75 512 cpu",
    ]


def test_a_start_with_flags_that_move_no_reading_takes_the_plain_entry(tmp_path):
    idle = [
        "",
        "--reasoning-parser qwen3 --tool-call-parser qwen --chat-template chatml",
        "--served-model-name qwen --log-level warning --schedule-policy lpm",
        "--disable-decode-cuda-graph --page-size 128",
        "--radix-eviction-policy lfu --base-gpu-id 1 --enable-metrics --random-seed 7",
    ]
    stated = {
        "--dtype float16": {"dtype": "float16"},
        "--load-format dummy": {"load_format": "dummy"},
        "--revision main": {"revision": "main"},
        "--attention-backend triton": {"attention_backend": "triton"},
        "--trust-remote-code": {"trust_remote_code": True},
    }
    out = _under_a_run(tmp_path, KEYS, *idle, *stated)

    plain = json.loads(TP1.read_text())["key"]["engine_config"]
    keys = [x.removeprefix("key ") for x in out if x.startswith("key ")]
    assert keys[: len(idle)] == [plain] * len(idle)
    assert [json.loads(k) for k in keys[len(idle) :]] == [
        {"engine": "sglang"} | setting for setting in stated.values()
    ]
    assert "unknown" in out  # each name `IDLE` holds is one of SGLang's


#: Prints the decode graphs the runner prices at on a server with each set of
#: flags, the arguments published as a scheduler's process publishes them.
GRAPHS = """
import sys
from types import SimpleNamespace as NS
from sglang.srt.plugins import load_plugins
load_plugins()
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import prepare_server_args
from compass.engines.sglang.runner import Runner
for flags in ("", "--cuda-graph-bs-decode 8 48", "--disable-decode-cuda-graph"):
    args = prepare_server_args(["--model-path", sys.argv[1], *flags.split()])
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    runner = Runner.__new__(Runner)
    runner.server_args, runner.req_to_token_pool = args, NS(size=100)
    runner.init_cuda_graphs()
    print("graphs", *runner.graphs)
"""


def test_the_runner_prices_at_the_decode_graphs_sglang_captures(tmp_path):
    out = _under_a_run(tmp_path, GRAPHS)
    assert [x.split()[1:] for x in out if x.startswith("graphs")] == [
        # SGLang's default sizes, up to the 100 requests the server runs.
        [str(n) for n in (1, 2, 4, 8, 12, *range(16, 97, 8), 100)],
        ["8", "48"],
        [],
    ]


#: Prints what SGLang's own app, set up by the adapter, answers a `/health` probe
#: under a root path, starting and up, without the server's API key and with it.
HEALTH = """
import asyncio
import sys
from unittest import mock
from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import prepare_server_args
args = prepare_server_args(["--model-path", sys.argv[1], "--api-key", "k"])
publish(args, role="tokenizer")
TokenizerManager.__init__ = lambda *_: None
from sglang.srt.plugins import load_plugins
load_plugins()
import compass.engines
from fastapi.testclient import TestClient
from sglang.srt.entrypoints import http_server
from compass.core import runtime
compass.engines.runtime = runtime.channel_of = mock.MagicMock()
manager = TokenizerManager.__new__(TokenizerManager)
manager.recv_from_detokenizer, manager.gracefully_exit = mock.Mock(), False
manager.is_generation, manager.generate_request = True, mock.Mock()
manager.last_receive_tstamp, manager.rid_to_state = 0, {}
manager.__init__(args, mock.Mock())
http_server.set_global_state(mock.Mock(tokenizer_manager=manager))
asyncio.set_event_loop_policy(None)  # not uvloop, whose loop needs an LP clock
client = TestClient(http_server.app, root_path="/prefix")
for manager.server_status in (ServerStatus.Starting, ServerStatus.Up):
    for key in ("", "Bearer k"):
        reply = client.get("/prefix/health", headers={"Authorization": key})
        print("health", reply.status_code, manager.generate_request.called)
"""


def test_health_answers_without_a_generation_under_a_root_path(tmp_path):
    out = _under_a_run(tmp_path, HEALTH)
    assert [x.split()[1:] for x in out if x.startswith("health")] == [
        ["401", "False"],
        ["503", "False"],
        ["401", "False"],
        ["200", "False"],
    ]


#: Resolves a server with each set of flags that only a gfx950 card serves, then
#: asks as a scheduler does, whose process imports its modules before the plugins.
GFX950 = """
import sys
from sglang.srt.managers.schedule_policy import _use_exact_chunk_fill
from sglang.srt.plugins import load_plugins
load_plugins()
from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.server_args import prepare_server_args
for flags in (
    "--enable-deterministic-inference --prefill-attention-backend aiter",
    "--enable-deterministic-inference --decode-attention-backend aiter",
    "--enable-dsa-fp4-indexer",
):
    args = prepare_server_args(["--model-path", sys.argv[1], *flags.split()])
    try:
        args.resolve_once()
    except ValueError as e:
        print("start refused:", "gfx950" in str(e))
        continue
    view = resolved_view(args)
    print("start", view.prefill_attention_backend, view.decode_attention_backend, view.page_size)
print("start fills chunks exactly:", _use_exact_chunk_fill())
"""


@pytest.mark.parametrize(
    ("machine", "starts"),
    [
        (
            "mi355x-node1",
            [
                "start aiter None 128",
                "start None aiter 1",
                "start None None 1",
                "start fills chunks exactly: True",
            ],
        ),
        (
            "mi308x-node1",
            ["start refused: True"] * 3 + ["start fills chunks exactly: False"],
        ),
    ],
)
def test_a_gfx950_machine_alone_takes_what_only_gfx950_serves(
    tmp_path, machine, starts
):
    out = _under_a_run(tmp_path, GFX950, machine=machine)
    assert [x for x in out if x.startswith("start")] == starts


#: The kernel aiter decodes a latent attention by, asked as a scheduler does.
GFX1250 = """
import torch
from sglang.srt.layers.attention import aiter_triton_mla as mla
from sglang.srt.plugins import load_plugins
load_plugins()
print("start", mla.is_gfx1250_supported(), mla.resolve_aiter_mla_decode_backend(
    "auto", use_mla=True, input_dtype=torch.bfloat16, dcp_world_size=1, qk_rope_head_dim=64
))
"""


@pytest.mark.parametrize(
    ("machine", "start"),
    [("mi455-b0", "start True triton"), ("mi355x-node1", "start False asm")],
)
def test_a_gfx1250_machine_alone_decodes_by_aiters_triton_kernel(
    tmp_path, machine, start
):
    assert start in _under_a_run(tmp_path, GFX1250, machine=machine)


#: Prints what SGLang's worker, started as a scheduler starts it, prices 32
#: decodes at 8192 tokens at, then what refuses to size its KV pool.
STEP = """
import sys
from types import SimpleNamespace as NS
from sglang.srt.plugins import load_plugins
load_plugins()
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed import bootstrap
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import prepare_server_args
from compass.core import runtime
from compass.cost.artifacts import ArtifactRefusal
from compass.cost.shape import BatchView, RequestShape
from compass.engines.sglang.runner import Runner
args = ["--model-path", sys.argv[2], "--skip-tokenizer-init", *sys.argv[3:]]
args = prepare_server_args(args)
publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
runtime.install(NS(now=0.0, read_clock=lambda: 0.0))
config = ModelConfig.from_server_args(args)
bootstrap.init_parallel_runtime(server_args=args, device="cpu", dist_port=0)
bootstrap.init_layer_runtime(model_config=config)
runner = Runner(config, 0.75, 0, nccl_port=0, server_args=args)
step = BatchView((RequestShape(1, 8192, True),) * 32)
print("step", runner.backend.price(step).seconds)
prefill = BatchView((RequestShape(512, 512, False),))
print("prefill", runner.backend.price(prefill).seconds)
try:
    runner.alloc_memory_pool()
except ArtifactRefusal as e:
    print("refused", e)
"""


@pytest.mark.parametrize("machine", ["mi455-a0", "mi455-b0"])
def test_a_server_on_mi455_prices_a_step_and_lacks_memory_readings(tmp_path, machine):
    v3 = Path(__file__).parents[1] / "deepseek_v3_config.json"
    # Its dense layers alone: the step roofline prices no MoE layer of SGLang's.
    dense = json.loads(v3.read_text()) | {"num_hidden_layers": 3}
    (tmp_path / "config.json").write_text(json.dumps(dense))
    out = _under_a_run(tmp_path, STEP, tmp_path, machine=machine)
    step, refused = (x for x in out if x.startswith(("step ", "refused ")))
    assert float(step.split()[1]) > 0
    assert "the run file carries no readings" in refused


def test_a_qwen3_under_rl_on_policy_target_prices_a_step_without_a_card(tmp_path):
    pytest.importorskip("sglang")
    qwen = Path(os.environ["COMPASS_TEST_QWEN3_8B"], "config.json").read_text()
    # A plain RoPE: a scaled one asks for no card.
    plain = json.loads(qwen) | {"rope_scaling": None}
    (tmp_path / "config.json").write_text(json.dumps(plain))
    steps = []
    for flags in [], ["--rl-on-policy-target", "fsdp"]:
        out = _under_a_run(tmp_path, STEP, tmp_path, *flags, machine="mi308x-node1")
        steps += [float(x.split()[1]) for x in out if x.startswith("step ")]
    plain, native = steps
    assert 0 < plain < native  # which runs a kernel an operator


@pytest.mark.parametrize("machine", ["mi308x-node1", "mi455-b0"])
def test_a_deepseeks_rotary_embedding_is_the_gpus_with_and_without_a_scaling(
    tmp_path, machine
):
    v3 = Path(__file__).parents[1] / "deepseek_v3_config.json"
    dense = json.loads(v3.read_text()) | {"num_hidden_layers": 3}
    plain, steps = dense | {"rope_scaling": None}, []
    for config, *flags in (dense,), (plain,), (plain, "--rl-on-policy-target", "fsdp"):
        (tmp_path / "config.json").write_text(json.dumps(config))
        out = _under_a_run(tmp_path, STEP, tmp_path, *flags, machine=machine)
        steps += [float(x.split()[1]) for x in out if x.startswith("prefill ")]
    scaled, plain, native = steps
    assert 0 < plain < native  # whose norms run a kernel an operator
    # aiter's rotates by one kernel, whatever table it reads. A gfx1250 takes SGLang's.
    assert scaled == plain if machine == "mi308x-node1" else scaled > plain


@pytest.mark.parametrize(
    "config, layer",
    [
        (
            {"index_topk": 2048, "index_n_heads": 64, "index_head_dim": 128}
            | {"architectures": ["DeepseekV32ForCausalLM"]},
            "LayerNorm at model.layers.0.self_attn.indexer.k_norm",
        ),
        (
            {"model_type": "bailing_hybrid", "layer_group_size": 3, "head_dim": 128}
            | {
                "architectures": ["BailingMoeV2_5ForCausalLM"],
                "num_key_value_heads": 4,
            },
            "BailingGroupRMSNormGate at model.layers.0.attention.g_norm",
        ),
    ],
)
def test_a_model_sglang_asks_the_card_about_is_refused_by_its_unpriced_layer(
    tmp_path, capfd, config, layer
):
    v3 = json.loads((Path(__file__).parents[1] / "deepseek_v3_config.json").read_text())
    config = v3 | {"num_hidden_layers": 3} | config
    (tmp_path / "config.json").write_text(json.dumps(config))
    # On an MI308X SGLang itself fails at this Bailing's rotary embedding.
    with pytest.raises(subprocess.CalledProcessError):
        _under_a_run(tmp_path, STEP, tmp_path, machine="mi455-b0")
    assert layer in capfd.readouterr().err


def test_a_machine_without_a_capability_prices_a_model_that_asks_for_none(tmp_path):
    pytest.importorskip("sglang")
    device = {k: v for k, v in MI308X["device"].items() if k != "capability"}
    (tmp_path / "no.json").write_text(json.dumps(MI308X | {"device": device}))
    qwen = os.environ["COMPASS_TEST_QWEN3_8B"]
    out = _under_a_run(tmp_path, STEP, qwen, machine=tmp_path / "no")
    assert any(x.startswith("step ") for x in out)


def test_the_mi455_b0_readings_are_at_that_machines_platform_alone():
    held = json.loads(TP1.with_name("tp1_mi455-b0.json").read_text())
    capacity = {}
    for path in MACHINES.glob("*.json"):
        machine = MachineSpec.from_mapping(json.loads(path.read_text()))
        platform = keyed_platform(Kind.MEMORY_READINGS, machine_platform(machine))
        if held["key"] == held["key"] | platform:
            capacity[path.stem] = machine.value("device.memory.capacity_bytes")
    (member,) = held["members"].values()
    assert capacity == {"mi455-b0": member["capacity_bytes"]}


def test_a_server_on_mi455_b0_starts_from_its_assumed_readings(tmp_path):
    pytest.importorskip("sglang")
    held = json.loads(TP1.with_name("tp1_mi455-b0.json").read_text())
    stated = {"on_refusal": "abort", "memory_readings": [held]}
    _run_file(tmp_path, "mi455-b0", **stated)
    body = {"model": os.environ["COMPASS_TEST_QWEN3_8B"], "prompt": "Hello"}
    body |= {"max_tokens": 2, "ignore_eos": True, "stream": True}
    flags = ["--attention-backend", "triton"]
    # Triton multiplies in fp32 there.
    [(reason, _)] = answers("sglang", tmp_path, [(0, "/v1/completions", body)], flags)
    assert reason == "length"
    log = (tmp_path / "log").read_text()
    assert "max_total_num_tokens=2843526," in log
    assert re.search(r"load residue +95\.3 +declared", log)
    note = r"\* load residue: [^*]*; a measuring start of this engine on this platform "
    assert re.search(note + "replaces it", " ".join(log.split()))


#: Prints what SGLang runs a linear layer by in the model each set of flags makes
#: the runner build, or why it makes none, in a process that imports its modules
#: before the plugins, as a scheduler's does.
QUANTIZATION = """
import sys
from unittest import mock
import sglang.srt.model_loader.loader
from sglang.srt.plugins import load_plugins
load_plugins()
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.server_args import prepare_server_args
from compass.engines.sglang import runner
def build(config, load, quant):
    raise ValueError(type(quant.get_quant_method(ReplicatedLinear(8, 8), "q")).__name__)
runner._initialize_model = build
for flags in sys.argv[2:]:
    args = prepare_server_args(["--model-path", sys.argv[1], *flags.split()])
    try:
        args.resolve_once()
        config = ModelConfig.from_server_args(args)
        gemm = fp8_utils.Fp8GemmRunnerBackend(args.fp8_gemm_runner_backend)
        fp8_utils.FP8_GEMM_RUNNER_BACKEND = gemm
        runner.Runner.load_model(mock.Mock(model_config=config))
    except (RuntimeError, ValueError) as e:
        print("start", e)
"""
ON_ROCM = " quantization is currently not supported in ROCm."
NO_W8A8 = "Current platform does not support w8a8"


@pytest.mark.parametrize(
    ("machine", "modelopt_fp8", "mxfp4", "quark_mxfp4", "compressed_mxfp8", "aiter"),
    [
        (
            "mi355x-node1",
            # It resolves: the loader then misses the file of a serialized checkpoint.
            "Cannot find the config file for modelopt_fp8",
            "UnquantizedLinearMethod",
            "QuarkLinearMethod",
            NO_W8A8,
            "Fp8LinearMethod",
        ),
        (
            "mi308x-node1",
            "modelopt_fp8" + ON_ROCM,
            "Unknown quantization method: mxfp4.",
            "Online MXFP4 quantization requires an AMD ROCm device with FP4 hardware",
            NO_W8A8,
            "Fp8LinearMethod",
        ),
        (
            "mi455-b0",
            "modelopt_fp8" + ON_ROCM,
            "Unknown quantization method: mxfp4.",
            "Online MXFP4 quantization requires an AMD ROCm device with FP4 hardware",
            "CompressedTensorsLinearMethod",
            "AITER backend requested via --fp8-gemm-backend=aiter, but AITER is not",
        ),
    ],
)
def test_a_quantization_starts_or_is_refused_by_name(
    tmp_path, machine, modelopt_fp8, mxfp4, quark_mxfp4, compressed_mxfp8, aiter
):
    pytest.importorskip("sglang")
    config = json.loads(
        Path(os.environ["COMPASS_TEST_QWEN3_8B"], "config.json").read_text()
    )
    quants = {
        method: {"quant_method": method, "activation_scheme": "dynamic"}
        for method in ("fp8", "mxfp8")
    }
    quants["blocks"] = quants["fp8"] | {"weight_block_size": [128, 128]}
    fp8 = {"num_bits": 8, "type": "float", "symmetric": True}
    for scheme, weights, inputs in (
        ("float", {"strategy": "tensor"}, {"strategy": "token"}),
        ("mxfp8", *({"strategy": "group", "group_size": 32},) * 2),
    ):
        group = {"targets": ["Linear"], "weights": fp8 | weights}
        group["input_activations"] = fp8 | inputs | {"dynamic": True}
        quants[f"compressed_{scheme}"] = {
            "quant_method": "compressed-tensors",
            "format": f"{scheme}-quantized",
            "config_groups": {"group_0": group},
        }
    for name, quant in quants.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(
            json.dumps(config | {"quantization_config": quant})
        )
    starts = {
        "--quantization w4afp8": "w4afp8" + ON_ROCM,
        "--quantization modelopt_fp4": "modelopt_fp4" + ON_ROCM,
        "--quantization modelopt_fp8": modelopt_fp8,
        "--quantization fp8": "--quantization fp8: SGLang converts the weights to fp8",
        "--quantization mxfp8": "--quantization mxfp8: SGLang converts the weights to fp8",
        f"--model-path {tmp_path}/fp8": "Fp8LinearMethod",
        f"--model-path {tmp_path}/mxfp8": "Fp8LinearMethod",
        f"--model-path {tmp_path}/compressed_float": "CompressedTensorsLinearMethod",
        f"--model-path {tmp_path}/compressed_mxfp8": compressed_mxfp8,
        f"--model-path {tmp_path}/blocks --fp8-gemm-backend aiter": aiter,
        "--quantization mxfp4": mxfp4,
        "--quantization quark_mxfp4": quark_mxfp4,
    }
    out = _under_a_run(tmp_path, QUANTIZATION, *starts, machine=machine)
    out = [x.removeprefix("start ") for x in out if x.startswith("start")]
    wants = list(starts.values())
    assert [x[: len(want)] for x, want in zip(out, wants, strict=True)] == wants


@pytest.fixture
def now():
    at = [42.0]
    clock.install(NS(read_clock=lambda: at[0]))
    yield at
    clock.install(None)


def _hook(monkeypatch, state):
    init = state.__init__
    monkeypatch.setattr(
        state, "__init__", lambda self, **f: plugin._delay_start(init, self, **f)
    )


def test_a_prefill_delay_starts_on_the_lp_clock_and_keeps_its_start(monkeypatch, now):
    @dataclasses.dataclass(frozen=True)
    class State:
        delayed_count: int = 0
        start_time: float = dataclasses.field(default_factory=time.perf_counter)

    _hook(monkeypatch, State)
    state = State()
    now[0] = 43.0
    assert state.start_time == 42.0
    assert dataclasses.replace(state, delayed_count=1).start_time == 42.0


def test_a_held_prefill_is_released_at_max_delay_ms_of_simulated_time(monkeypatch, now):
    delayer = pytest.importorskip(M + "prefill_delayer")
    monkeypatch.setattr(delayer, "time", time)
    hooks._rebind(delayer, CLOCK_MODULES[delayer.__name__])
    _hook(monkeypatch, delayer._State)
    schedule = NS(
        prefill_delayer_queue_min_ratio=0.5,
        prefill_delayer_max_delay_ms=62.5,
        prefill_max_requests=None,
        disable_overlap_schedule=False,
    )
    parallel = NS(
        num_dp_ranks=1,
        attn_dp_enabled=False,
        attn_cp_size=1,
        attn_tp_size=1,
        tp_group=NS(cpu_group=None),
    )
    monkeypatch.setattr(delayer, "get_schedule", lambda: schedule)
    monkeypatch.setattr(delayer, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        delayer, "all_gather_single", lambda out, info, group: out.copy_(info)
    )
    delays = delayer.PrefillDelayer(sys.maxsize, token_usage_low_watermark=None)

    def attempt():
        # One request waits where the ratio asks for 5, with slots to spare.
        out = delays._negotiate_should_allow_prefill(
            True,
            0.5,
            running_batch=10,
            max_prefill_bs=8,
            max_running_requests=100,
            waiting_queue_len=1,
        )
        return out.output_allow, out.output_reason, out.wait_seconds

    assert attempt() == (True, "no_wait", 0.0)  # SGLang never holds the first
    held = (False, "delay", 0.0)
    assert attempt() == held
    time.sleep(0.1)  # real time, longer than the delay
    assert attempt() == held
    now[0] = math.nextafter(42.0625, 0)
    assert attempt() == held
    now[0] = 42.0625
    assert attempt() == (True, "wait_success", 0.0625)


@pytest.mark.parametrize("method", ["round_robin", "total_requests", "total_tokens"])
def test_only_a_load_aware_method_moves_the_loads_onto_channels(
    monkeypatch, tmp_path, method
):
    registry, _ = _general(
        monkeypatch, tmp_path, data_parallel_size=2, load_balance_method=method
    )
    hooked = {(t, k): h for t, h, k in registry.registered}
    loads = {key: hooked[key] for key in hooked.keys() - set(REGISTERED)}
    if method == "round_robin":
        assert loads == {}
        return
    assert loads == {
        (M + "load_snapshot.ZmqLoadSnapshotWriter.__init__", "replace"): (
            plugin._load_writer
        ),
        (M + "load_snapshot.ZmqShmLoadSnapshotReader.__init__", "replace"): (
            plugin._load_reader
        ),
        (M + "load_snapshot.ZmqShmLoadSnapshotReader._poll", "replace"): (
            plugin._poll_loads
        ),
        (M + "scheduler.Scheduler.publish_load_snapshot", "around"): (
            plugin._publish_load
        ),
    }


@pytest.mark.parametrize("dropped", [REGISTERED[:1], REGISTERED[:2]])
def test_a_registered_target_sglang_does_not_apply_is_refused(
    monkeypatch, tmp_path, dropped
):
    targets = [target for target, _ in dropped]
    registry, _ = _general(monkeypatch, tmp_path, unresolved=targets)
    with pytest.raises(SystemExit) as refused:
        registry.apply_hooks()
    assert str(refused.value).endswith(" hooks to " + ", ".join(targets))
    assert registry._patched == {t for t, _ in REGISTERED} - set(targets)


def test_an_invalid_run_file_stops_the_process(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="ValueError: .*: bound_s is 'x'"):
        _general(monkeypatch, tmp_path, bound_s="x")


def test_an_error_at_the_last_registration_stops_the_process(monkeypatch, tmp_path):
    def renamed(run):
        raise ImportError("a renamed name")

    monkeypatch.setattr(plugin, "_frontend", renamed)
    with pytest.raises(SystemExit, match="ImportError: a renamed name"):
        _general(monkeypatch, tmp_path)


def test_a_target_only_another_plugin_registered_is_not_refused(monkeypatch, tmp_path):
    registry, _ = _general(monkeypatch, tmp_path, unresolved=["other.target"])
    registry.register("other.target", None, "around")
    registry.apply_hooks()
    assert registry._patched == {t for t, _ in REGISTERED}


def test_a_measuring_start_hooks_the_pool_alone_and_refuses_it_dropped(monkeypatch):
    target = "sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool"
    registry = Registry([target])
    modules = NS(HookRegistry=registry, HookType=NS(AROUND="around"))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", modules)
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    monkeypatch.delenv(runfile.ENV, raising=False)
    monkeypatch.setenv(plugin.MEASURE_ENV, "{}")
    plugin.general()
    assert registry.registered == [(target, measure.record, "around")]
    with pytest.raises(SystemExit, match="alloc_memory_pool"):
        registry.apply_hooks()


def test_without_a_run_apply_hooks_is_sglangs_own(monkeypatch):
    registry = Registry([])
    monkeypatch.setitem(
        sys.modules, "sglang.srt.plugins.hook_registry", NS(HookRegistry=registry)
    )
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    monkeypatch.delenv(runfile.ENV, raising=False)
    plugin.general()
    assert "apply_hooks" not in vars(registry)


def _stand_in(name: str) -> types.ModuleType:
    module = types.ModuleType(name)

    def attr(attr_name: str) -> type:
        if attr_name.startswith("__"):
            raise AttributeError(attr_name)
        cls = type(attr_name, (), {"__init__": lambda s, **k: s.__dict__.update(k)})
        setattr(module, attr_name, cls)
        return cls

    module.__getattr__ = attr
    return module


@pytest.fixture
def runner(monkeypatch):
    """`compass.engines.sglang.runner`, loaded over stand-ins for SGLang."""
    parents = set()
    for name in SGLANG:
        parts = name.split(".")
        for parent in (".".join(parts[:i]) for i in range(1, len(parts))):
            if parent not in parents:
                parents.add(parent)
                monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
        monkeypatch.setitem(sys.modules, name, _stand_in(name))
    schedule = NS(page_size=1)
    sys.modules["sglang.srt.runtime_context"].get_schedule = lambda: schedule
    spec = importlib.util.find_spec("compass.engines.sglang.runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Mystery = type("Mystery", (nn.Module,), {"__module__": "fixture.layers"})
#: MiniCPM3-4B's latent attention.
MLA = type(
    "RadixAttention",
    (nn.Module,),
    {
        "__module__": "sglang.srt.layers.radix_attention",
        "head_dim": 288,
        "v_head_dim": 256,
        "sliding_window_size": -1,
        "tp_q_head_num": 40,
        "tp_k_head_num": 1,
    },
)
#: DeepSeek-V3's and Sarvam's, of the rows aiter's latent kernel takes.
WIDE = type("RadixAttention", (MLA,), {"head_dim": 576, "v_head_dim": 512})


def _initialize(
    runner,
    monkeypatch,
    *,
    run=True,
    rt=True,
    tp_rank=0,
    layer=Mystery,
    mla=False,
    backends=("triton", "triton"),
    deterministic=False,
    lean=None,
    gemm="auto",
    qk=None,
    machine=MACHINE,
    side="null",
    laws=(),
):
    """`Runner.initialize` at `tp_rank`, with or without a run and a runtime,
    on a model whose one layer is a `layer`, served on the attention `backends`
    on the P/D `side` under a run file that holds `laws`."""
    flags = NS(
        deterministic=NS(enable_deterministic_inference=deterministic),
        kernel=NS(
            enable_lean_attention=lean,
            fp8_gemm_runner_backend=gemm,
            enable_fused_qk_norm_rope=qk,
        ),
        graph=NS(
            cuda_graph_config=NS(decode=NS(backend="full")),
            disable_cuda_graph_padding=False,
        ),
    )
    monkeypatch.setattr(runner, "get_exec", lambda: flags)
    monkeypatch.setattr(runner, "attention_backends", lambda: backends)
    monkeypatch.setattr(runner, "get_disagg", lambda: NS(disaggregation_mode=side))
    spec = {"step_roofline": True, "machine": machine} | dict(laws) if run else None
    monkeypatch.setattr(runfile, "spec", lambda: spec)
    monkeypatch.setattr(clock, "installed", lambda: object() if rt else None)
    monkeypatch.setattr(runner, "get_parallel", lambda: NS(tp_rank=tp_rank))
    r = runner.Runner()
    r.init_memory_saver_adapter = lambda: None
    r.load_model = lambda: setattr(r, "model", nn.Sequential(layer()))
    r.use_mla_backend = mla
    r.model_config = NS(num_hidden_layers=1, num_attention_layers=1, hidden_size=8)
    r.configure_kv_cache_dtype = lambda: setattr(r, "kv_cache_dtype", torch.bfloat16)
    r.initialize()
    return r


@pytest.mark.parametrize(
    "case, error, match",
    [
        ({"run": False}, RuntimeError, "set ATOM_COMPASS_RUN"),
        ({"rt": False}, RuntimeError, "general plugin installed"),
        ({"tp_rank": 1}, RuntimeError, "general plugin installed"),
        ({}, ValueError, "matches no layer of class Mystery at 0"),
        (
            {
                "layer": lambda: nn.Sequential(MLA(), Mystery()),
                "mla": True,
                "backends": ("aiter", "aiter"),
            },
            ValueError,
            "matches no layer of class Mystery at 0.1",
        ),
    ],
)
def test_the_runner_refuses_what_it_does_not_simulate(
    runner, monkeypatch, case, error, match
):
    with pytest.raises(error, match=match):
        _initialize(runner, monkeypatch, **case)


def test_the_runner_takes_two_attention_widths_under_sglangs_mla_backend_alone(
    runner, monkeypatch
):
    built = mock.Mock()
    monkeypatch.setattr(runner, "build_backend", built)
    _initialize(runner, monkeypatch, layer=MLA, mla=True)
    [m] = built.call_args.args[1].modules
    assert (m.kind, m.dims) == ("latent_attention", (40, 1, 256, 32))
    with pytest.raises(ValueError, match="no layer of class RadixAttention at 0"):
        _initialize(runner, monkeypatch, layer=MLA)


def test_the_runner_prices_the_attention_backends_the_server_runs(runner, monkeypatch):
    built = mock.Mock()
    monkeypatch.setattr(runner, "build_backend", built)
    for on, backends in ((False, ("triton", "triton")), (True, ("unified", "triton"))):
        _initialize(runner, monkeypatch, layer=MLA, mla=True, deterministic=on)
        assert [m.backends for m in built.call_args.args[1].modules] == [backends]


def test_the_runner_charges_the_host_law_of_its_side(runner, monkeypatch):
    monkeypatch.setattr(runner, "build_backend", mock.Mock())
    for side, mode in (("P", "prefill"), ("D", "decode")):
        monkeypatch.setattr(plugin, "_side", lambda run, side=side: side)
        keys = [{"disaggregation_mode": m} for m in ("prefill", "decode")]
        laws = {
            "step_linear": [{"sglang_key": key} for key in keys],
            "host": [{"key": k, "laws": k["disaggregation_mode"]} for k in keys],
        }
        r = _initialize(runner, monkeypatch, layer=MLA, mla=True, side=mode, laws=laws)
        assert r.host == mode


def test_the_runner_reads_enable_lean_attention(runner, monkeypatch):
    built = mock.Mock()
    monkeypatch.setattr(runner, "build_backend", built)
    for lean in (None, True, False):
        _initialize(runner, monkeypatch, layer=MLA, mla=True, lean=lean)
        assert [m.lean for m in built.call_args.args[1].modules] == [lean]


def test_the_runner_reads_the_fp8_gemm_backend_and_the_fused_norms_option(
    runner, monkeypatch
):
    walked = mock.Mock(return_value=[])
    monkeypatch.setattr(runner.walk, "walk", walked)
    monkeypatch.setattr(runner, "build_backend", mock.Mock())
    _initialize(runner, monkeypatch, gemm="triton", qk=False)
    assert walked.call_args.args[-2:] == ("triton", False)


def test_a_longrope_is_priced_at_its_compiled_kernels_in_a_decode_sglang_compiles(
    runner, monkeypatch
):
    rope = {"__module__": "sglang.srt.layers.rotary_embedding.rope_variant"}
    rope = type("Phi3LongRoPEScaledRotaryEmbedding", (nn.Module,), rope)
    rope.rotary_dim = rope.head_size = 128

    def build(run, d):
        kernels = 1 if d.fuses else d.modules[0].kernels
        return NS(price=lambda view: NS(seconds=kernels))

    monkeypatch.setattr(runner, "build_backend", build)
    sizes = [2, 3, 8], [2, 3]  # the graphs SGLang captures, and those it compiles
    monkeypatch.setattr(runner, "get_batch_sizes_to_capture", lambda r: sizes)
    r = _initialize(runner, monkeypatch, layer=rope)
    r.init_cuda_graphs()
    worker = runner.Worker(enable_overlap=False, tokenizer=None)
    worker.model_runner, priced = r, []
    for rows in (1, 3, 8, 9):
        r.rt, worker.last = NS(now=0.0, advance_to=priced.append), 0.0
        worker.forward_batch_generation(
            NS(
                forward_mode=NS(is_decode=lambda: True),
                seq_lens_cpu=[5] * rows,
                reqs=[_req()] * rows,
                return_logprob=False,
            )
        )
    assert priced == [2, 2, 10, 10]


@pytest.mark.parametrize(
    ("machine", "act"), [(MACHINE, "fp8"), (MI308X, "bf16")], ids=["gfx950", "gfx942"]
)
def test_the_runner_prices_aiters_prefill_in_fp8_on_a_gfx95_card_alone(
    runner, monkeypatch, machine, act
):
    built = mock.Mock()
    monkeypatch.setattr(runner, "build_backend", built)
    on = {"mla": True, "backends": ("aiter", "aiter"), "machine": machine}
    _initialize(runner, monkeypatch, layer=_two_attentions, **on)
    assert [m.act for m in built.call_args.args[1].modules] == [act]


@pytest.mark.parametrize(
    "backends", [("aiter", "aiter"), ("aiter", "triton"), ("triton", "aiter")]
)
def test_the_runner_refuses_aiter_for_the_latent_rows_its_kernel_refuses(
    runner, monkeypatch, backends
):
    built = mock.Mock()
    monkeypatch.setattr(runner, "build_backend", built)
    refused = "attention backend aiter: .* only 576-element rows, .* are 288"
    with pytest.raises(ValueError, match=refused):
        _initialize(runner, monkeypatch, layer=MLA, mla=True, backends=backends)
    built.assert_not_called()
    _initialize(runner, monkeypatch, layer=_two_attentions, mla=True, backends=backends)
    [m] = built.call_args.args[1].modules
    assert m.backends == backends


@pytest.mark.parametrize(
    ("heads", "asm", "tile"), [(4, 16, 16), (40, 40, 64), (128, 128, 128)]
)
def test_on_a_gfx1250_aiter_multiplies_a_tile_of_heads_and_loads_the_ranks(
    heads, asm, tile
):
    decode, extend = (BatchView((RequestShape(1, 100, d),)) for d in (True, False))
    dims, on = (heads, 1, 512, 64), ("aiter", "aiter")
    m = Module("", "latent_attention", dims, "fp8", backends=on)
    gfx1250 = dataclasses.replace(m, upcast=True)
    for module, run, read in ((m, asm, asm), (gfx1250, tile, heads)):
        work = _work(module, decode, 1, 1)
        assert work.flops_by_format == {"bf16": 217600 * run, "fp8": 0}
        # Q, the cache's entries and the output.
        assert work.bytes == 576 * (2 * read + 100) + 2 * 512 * read
    assert _work(gfx1250, extend, 1, 1) == _work(m, extend, 1, 1)


@pytest.mark.parametrize("machine", [MACHINE, MI308X], ids=["gfx950", "gfx942"])
def test_the_runner_refuses_sarvams_prefills_on_aiter(runner, monkeypatch, machine):
    built = mock.Mock()
    monkeypatch.setattr(runner, "build_backend", built)
    on = {"layer": _sarvam, "mla": True, "machine": machine}
    refused = "^Sequential: .* backend aiter .* --prefill-attention-backend triton$"
    for decode, side in (("aiter", "null"), ("triton", "null"), ("aiter", "prefill")):
        with pytest.raises(ValueError, match=refused):
            _initialize(
                runner, monkeypatch, backends=("aiter", decode), side=side, **on
            )
    built.assert_not_called()
    # A decode server prefills nothing.
    for prefill, side in (("triton", "null"), ("aiter", "decode")):
        _initialize(runner, monkeypatch, backends=(prefill, "aiter"), side=side, **on)
        [m] = built.call_args.args[1].modules
        assert m.backends == (prefill, "aiter")


def _two_attentions():
    layer = _sarvam()
    layer.dispatch_attn_forward_method = None
    return layer


def _sarvam():
    layer = nn.Module()
    layer.attn_mqa, layer.attn_mha = WIDE(), MLA()
    layer.attn_mha.head_dim, layer.attn_mha.v_head_dim = 192, 128
    return layer


def test_a_rank_past_tp_rank_0_holds_no_clock(runner, monkeypatch):
    with pytest.raises(ValueError, match="matches no layer"):
        _initialize(runner, monkeypatch, rt=False, tp_rank=1)


def test_the_meta_build_keeps_the_rotary_table_an_amd_gpu_rank_holds(
    runner, monkeypatch
):
    fp32 = [False]

    @contextlib.contextmanager
    def override(value):
        fp32.append(value)
        yield
        fp32.pop()

    def build(config, *_):
        # As SGLang's rotary embedding registers its table where it sees no GPU.
        model, table = nn.Linear(2, 2), torch.empty(8, dtype=torch.float32)
        model.register_buffer("table", table if fp32[-1] else table.to(config.dtype))
        return model

    def reserve(model, config):
        model.table = torch.cat((model.table, model.table[:2]))

    switch = NS(SGLANG_ROPE_CACHE_FP32=NS(override=override))
    monkeypatch.setattr(runner, "envs", switch)
    monkeypatch.setattr(
        runner, "set_default_torch_dtype", lambda dtype: contextlib.nullcontext()
    )
    monkeypatch.setattr(runner, "_initialize_model", build)
    monkeypatch.setattr(runner, "reserve_rope_cache_for_long_sequences", reserve)
    monkeypatch.setattr(runner, "get_model", lambda: NS(kv_cache_dtype="fp8_e4m3"))
    scales = mock.Mock()
    monkeypatch.setattr(runner, "load_kv_cache_scales", scales)
    for name in ("_get_quantization_config", "resolve_sliding_window_size"):
        monkeypatch.setattr(runner, name, lambda *_: None)
    r = runner.Runner()
    r.model_config = NS(dtype=torch.bfloat16)
    r.load_model()
    table = r.model.table
    assert (table.dtype, len(table), table.device.type) == (torch.float32, 10, "meta")
    assert fp32 == [False]
    # `--quantization-param-path`'s.
    scales.assert_called_once_with(
        model=r.model, kv_cache_dtype="fp8_e4m3", device="meta"
    )


@pytest.mark.parametrize("tp", [1, 2])
def test_the_kv_pool_is_sized_from_the_least_free_memory_after_the_load(
    runner, monkeypatch, tp
):
    member, _, readings = _readings()
    assert member["allocator_retained_after_load_bytes"] > 0
    world = NS(world_size=tp, cpu_group=object())
    parallel = NS(dp_size=1, dp_rank=None, tp_size=tp, tp_rank=0, world_group=world)
    monkeypatch.setattr(runner, "get_parallel", lambda: parallel)

    def all_reduce(free, op, group):
        assert op == torch.distributed.ReduceOp.MIN and group is world.cpu_group
        free.sub_(1 << 30)  # the other rank has 1 GiB less free

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    received = []

    def resolve(before):
        # As SGLang's `_profile_available_bytes` reads the memory free now.
        after = runner.kv_cache_configurator.get_available_gpu_memory(
            "cuda", 0, distributed=tp > 1, cpu_group=world.cpu_group
        )
        received.extend([before, after])
        return NS(max_total_num_tokens=100, max_running_requests=4)

    r = runner.Runner()
    r.server_args = server_args(tp_size=tp)
    carried = [entry(r.server_args, member)]
    r.run = {"machine": MACHINE, "memory_readings": carried}
    r.machine = runner.MachineSpec.from_mapping(MACHINE)
    # The tree `_readings` takes its weights and buffers from.
    r.model = nn.Linear(4096, 4096, device="meta")
    r.model.register_buffer("table", torch.empty(1024, device="meta"))
    r.kv_cache_dtype, r.layer_info = torch.bfloat16, NS(end_layer=1)
    r.use_mla_backend = False
    r.model_config = NS(context_len=64, head_dim=8, get_num_kv_heads=lambda tp: 1)
    r.kv_cache_configurator = mock.Mock(_resolve_memory_pool_config=resolve)
    r.init_kv_cache_configurator = r.init_ngram_embedding_manager = lambda *a: None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", mock.Mock())
    # As SGLang's paged allocator warms up the GPU on ROCm.
    build = r.kv_cache_configurator._build_token_to_kv_pool_allocator
    build.side_effect = (
        lambda **_: torch.cuda.is_available() and torch.cuda.synchronize()
    )
    r.alloc_memory_pool()
    torch.cuda.synchronize.assert_not_called()
    assert torch.cuda.is_available()
    assert build.call_args.kwargs["req_to_token_pool"] is r.req_to_token_pool
    sizes = r.kv_cache_configurator._derive_pool_sizes.return_value
    assert build.call_args.kwargs["sizes"] is sizes

    least = [free / (1 << 30) - (tp - 1) for free in free_bytes(readings)]
    # Only ranks that reduce do it in float32, off by less than 1e-7 of a value.
    assert received == pytest.approx(least, rel=0 if tp == 1 else 1e-7)


def test_a_retraction_that_copies_kv_to_the_host_is_refused(runner):
    kv = runner._NoKV(8, torch.bfloat16, layers=1, heads=1, head_dim=8)
    with pytest.raises(RuntimeError, match="retracted.*retraction-backup cpu_tensor"):
        kv.get_cpu_copy(torch.arange(4), mamba_indices=None, req_pool_index=None)


def _req(asked=False, start=-1):
    """A 3-token prompt's request, for logprobs from `start` on if `asked`."""
    return NS(
        rid="r", return_logprob=asked, logprob_start_len=start, origin_input_ids=[7] * 3
    )


@pytest.mark.parametrize("start", [0, 2])
def test_the_worker_refuses_a_request_for_prompt_logprobs(runner, start):
    worker, backend = runner.Worker(enable_overlap=False, tokenizer=None), mock.Mock()
    worker.model_runner = NS(rt=None, backend=backend, graphs=())
    batch = NS(
        forward_mode=NS(is_decode=lambda: False),
        reqs=[_req(), _req(True, start)],
        prefix_lens=[0, 0],
        extend_lens=[3, 3],
        decoding_reqs=None,
    )
    with pytest.raises(ValueError, match=f"^logprob_start_len {start}: request r asks"):
        worker.forward_batch_generation(batch)
    backend.price.assert_not_called()


def test_the_worker_refuses_a_retracted_request_that_reads_more_head_rows(runner):
    worker = runner.Worker(enable_overlap=False, tokenizer=None)
    worker.model_runner = NS(rt=None)
    batch = NS(
        forward_mode=NS(is_decode=lambda: False),
        reqs=[_req(), _req(True, 3)],
        extend_lens=[5, 5],
        extend_logprob_start_lens=[3, 3],
    )
    with pytest.raises(ValueError, match="request r was retracted, .* over 2 rows"):
        worker.forward_batch_generation(batch)
    batch.extend_logprob_start_lens = [3, 4]  # the last row, which any prefill reads
    worker.forward_batch_generation(batch)


@pytest.mark.parametrize("on_lp", [True, False])
def test_a_step_charges_its_price_on_its_lp_clock(runner, on_lp):
    advanced, viewed = [], []
    rt = NS(now=2.0, advance_to=advanced.append) if on_lp else None
    backend = NS(price=lambda view: viewed.append(view) or NS(seconds=0.25))

    def decode(ids, skip_special_tokens):
        return ["" if skip_special_tokens else "<unk>", "\n", "a"][ids[0]]

    # As SGLang's TiktokenTokenizer, it has no len().
    tokenizer, config = NS(decode=decode), NS(vocab_size=3)
    worker = runner.Worker(
        enable_overlap=False, tokenizer=tokenizer, model_config=config
    )
    model = NS(rt=rt, backend=backend, graphs=[4], compiled={}, pads=False)
    worker.model_runner = model
    # Output logprobs alone: from the prompt's end, or -1 with chosen token ids.
    batch = NS(
        forward_mode=NS(is_decode=lambda: True),
        seq_lens_cpu=[5, 9],
        reqs=[_req(True, 3), _req(True)],
        return_logprob=True,
        top_logprobs_nums=[0, 2],
    )
    out = worker.forward_batch_generation(batch)
    assert out.next_token_ids.tolist() == [2, 2]  # the first with text
    assert out.logits_output.next_token_logprobs.tolist() == [0.0, 0.0]
    # A rank with no clock is past TP rank 0: its rank 0 prices and charges.
    if on_lp:
        assert advanced == [2.25]
        assert viewed == [project.batch_view(batch, [4], False)]
        assert viewed[0].logprobs.top == 2
    else:
        assert advanced == viewed == []


def _lp(now: float):
    """An LP's runtime that grants every time it is asked for."""
    rt = NS(now=now)
    rt.advance_to = lambda t: setattr(rt, "now", t)
    return rt


def _launch(worker):
    """A step of `worker`'s, its result copied as the overlap schedule does."""
    result = worker.forward_batch_generation(
        NS(
            forward_mode=NS(is_decode=lambda: True),
            seq_lens_cpu=[5],
            reqs=[_req()],
            return_logprob=False,
        )
    )
    result.copy_done = NS(record=lambda: None, synchronize=lambda: None)
    result.copy_to_cpu(return_logprob=False)
    return result.copy_done


def test_an_overlapped_step_ends_its_price_after_its_launch_or_the_last_end(
    runner, monkeypatch
):
    def copy_to_cpu(self, return_logprob):
        self.copy_done.record()

    result = runner.GenerationBatchResult
    monkeypatch.setattr(result, "copy_to_cpu", copy_to_cpu, raising=False)
    rt, seconds = _lp(2.0), iter([0.25, 0.5, 0.0, 1.0])
    worker = runner.Worker(enable_overlap=True, tokenizer=None)
    backend = NS(price=lambda view: NS(seconds=next(seconds)))
    worker.model_runner = NS(rt=rt, backend=backend, graphs=(), compiled={}, pads=True)
    first = _launch(worker)
    assert rt.now == 2.0
    rt.now = 2.125  # host work the first step outlasts
    second = _launch(worker)
    first.synchronize()
    assert rt.now == 2.25
    second.synchronize()
    assert rt.now == 2.75
    _launch(worker).synchronize()  # a step with no price: nothing to wait for
    assert rt.now == 2.75
    rt.now = 4.0  # host work that outlasts the last step
    last = _launch(worker)
    last.synchronize()
    assert rt.now == 5.0
    rt.now = 6.0
    last.synchronize()  # a result read after its end
    assert rt.now == 6.0
    worker.model_runner.rt = None  # past TP rank 0: SGLang's own event stays
    _launch(worker).synchronize()
    assert rt.now == 6.0


#: Host seconds per step, token and row of a pass's segments, by its kind.
HOST = {
    "graph_decode": {
        "E": [0.25, 0, 0],
        "W_launch": [0.125, 0, 0],
        "W_post": [0, 0, 1 / 32],
    },
    "prefill": {
        "E": [0.125, 0, 0.0625],
        "W_launch": [0, 1 / 256, 0],
        "W_graph": [0, 1 / 512, 0],
        "W_post": [0.125, 0, 0],
    },
    "idle": {"E": [1 / 32, 0, 0]},
}


def _priced_by_laws(runner, now, overlap, *device_s):
    """A worker on an LP at `now` that prices its host's time by `HOST` and its
    device's by `device_s`, a step each."""
    worker = runner.Worker(enable_overlap=overlap, tokenizer=None)
    seconds = iter(device_s)
    told = NS(source="step_linear-extrapolated", extrapolated=True)
    terms = [NS(provenance=told)]
    backend = NS(price=lambda view: NS(seconds=next(seconds), terms=terms))
    worker.model_runner = NS(
        rt=_lp(now), backend=backend, graphs=[4], compiled={}, pads=True
    )
    worker.host = HOST
    return worker


def _decode(rows):
    batch = NS(forward_mode=NS(is_decode=lambda: True), return_logprob=False)
    batch.seq_lens_cpu, batch.reqs = [5] * rows, [_req() for _ in range(rows)]
    return batch


def _passes(worker, batches):
    """The clock after each pass of SGLang's loop on `batches`, None one that launches
    nothing: the overlap loop reads the step before once it launched, the other its
    own."""
    last, clocks = None, []
    for batch in batches:
        ran = worker.forward_batch_generation(batch) if batch else None
        if worker.enable_overlap:
            if last:
                last.end.synchronize()
            last = ran
        clocks.append(worker.model_runner.rt.now)
    return clocks


def test_the_overlap_schedule_charges_a_pass_up_to_the_read_of_the_step_before(runner):
    worker = _priced_by_laws(runner, 0.0, True, 1.0, 0.5, 0.0625, 1.0, 0.0625, 0.0625)
    decode = _decode(2)  # its W_post 0.0625
    batches = [decode, decode, None, decode, None, decode, None, decode, decode]
    assert _passes(worker, batches) == [
        0.375,  # launched at 0.25, to end at 1.25
        1.3125,  # queued behind the first, which it waits for, to end at 1.75
        1.8125,  # read at its end, past the idle pass's own time
        2.1875,  # launched at 2.0625, on an idle device, whose 0.0625 end first
        2.28125,  # so read as its launch returned, and the idle pass's time after
        2.65625,
        3.59375,
        3.96875,
        4.40625,  # that step ended: read as this launch returned, no idle pass
    ]


def test_the_normal_schedule_charges_a_pass_up_to_the_read_of_its_own_step(
    runner, caplog
):
    caplog.set_level("INFO", "compass")
    worker = _priced_by_laws(runner, 0.0, False, 1.0, 0.0625)
    # Launched at 0.25 and at 1.5625, whose 0.0625 on the device its launch outlasts.
    assert _passes(worker, [_decode(2), _decode(2)]) == [1.3125, 1.75]
    assert (
        caplog.messages == ["compass step extrapolated: step_linear-extrapolated"] * 2
    )


@pytest.mark.parametrize("overlap", [True, False])
def test_a_decode_in_a_prompts_batch_is_a_request_of_one_token(runner, overlap):
    worker = _priced_by_laws(runner, 1.0, overlap, 0.5)
    prompt, decode = _req(), _req()
    batch = NS(
        forward_mode=NS(is_decode=lambda: False),
        reqs=[prompt, decode],
        decoding_reqs=[decode],
        prefix_lens=[0, 5],
        extend_lens=[31, 1],
        extend_logprob_start_lens=[31, 1],
        return_logprob=False,
    )
    end = worker.forward_batch_generation(batch).end
    launched = 1.0 + 0.125 + 2 * 0.0625
    if overlap:
        assert worker.model_runner.rt.now == launched + 32 / 256
    end.synchronize()
    assert worker.model_runner.rt.now == launched + 32 / 512 + 0.5 + 0.125


def test_a_kind_of_step_the_host_law_leaves_out_is_refused(runner):
    worker = _priced_by_laws(runner, 0.0, True, 1.0)
    with pytest.raises(ValueError, match="host laws price no eager_decode step"):
        worker.forward_batch_generation(_decode(5))


def test_a_pass_that_holds_a_prefill_takes_an_idle_ones_time(runner, monkeypatch):
    waits = []
    monkeypatch.setattr(clock, "idle", lambda deadline: waits.append(deadline()))
    worker = _priced_by_laws(runner, 1.0, True)
    held = NS(prefill_delayer=NS(_curr_state="delaying"), tp_worker=worker)
    plugin._on_idle(lambda self: None, held)
    assert (worker.model_runner.rt.now, waits) == (1.03125, [])
    worker.host = None  # a run by the step roofline
    plugin._on_idle(lambda self: None, held)
    # And one with nothing to run waits, at no charge.
    worker.host, held.prefill_delayer = HOST, None
    plugin._on_idle(lambda self: None, held)
    assert (worker.model_runner.rt.now, waits) == (1.03125, [math.inf])


@pytest.mark.parametrize("top", [0, 5])
def test_sglang_stores_the_stand_in_logprob_of_a_request_decoding_in_a_prefill(top):
    results = pytest.importorskip(M + "scheduler_components.batch_result_processor")
    stored = pytest.importorskip(M + "scheduler_components.logprob_result_processor")
    from compass.engines.sglang import runner

    worker = runner.Worker.__new__(runner.Worker)
    worker._model_runner = NS(rt=None)
    req = mock.MagicMock(
        return_logprob=True, logprob_start_len=3, is_prefill_only=False
    )
    req.origin_input_ids = [7] * 3
    req.logprob = NS(top_logprobs_num=top, token_ids_logprob=None)
    vars(req.logprob).update(input_token_logprobs_val=[], output_token_logprobs_val=[])
    req.logprob.output_token_logprobs_idx = []
    batch = NS(
        forward_mode=NS(is_decode=lambda: False), reqs=[req], return_logprob=True
    )
    batch.extend_lens, batch.extend_logprob_start_lens = [1], [0]
    out = worker.forward_batch_generation(batch).logits_output
    cpu = results.SchedulerBatchResultProcessor.move_logprobs_to_cpu
    cpu(None, batch=batch, logits_output=out)
    processor = stored.SchedulerLogprobResultProcessor(model_config=None)
    processor.add_logprob_return_values(0, req, 0, [0], 1, out)
    assert req.logprob.output_token_logprobs_val == [0.0]
    assert req.logprob.output_token_logprobs_idx == [0]


def _scheduler(worker, batches):
    """A stand-in for SGLang's scheduler that its loops run `batches` on, then stop."""
    s, batches = mock.MagicMock(gracefully_exit=False, last_batch=None), iter(batches)
    s.pause_state.paused = False
    s.should_process_last_batch_early.return_value = False
    for polls in ("continuous_input", "transfer_wait", "hicache_wait"):
        getattr(s, f"_is_{polls}_polling_enabled").return_value = False
    s.ngram_embedding_manager.prepare_for_forward = lambda batch, chunked_req: batch

    def plan(**kwargs):
        s.gracefully_exit = (batch := next(batches, None)) is None and not s.last_batch
        return NS(running_batch=None, batch_to_run=batch)

    s.get_next_batch_to_run = s.get_next_disagg_prefill_batch_to_run = plan
    s.get_next_disagg_decode_batch_to_run = plan
    return s


@pytest.mark.parametrize(
    "loop, reads",
    [
        # The second queues behind the first and ends 0.5 after it. The third starts
        # idle and ends with its launch. Under overlap an idle pass, of 1/32, reads it.
        ("overlap", [1.3125 + 0.0625, 1.8125 + 0.0625, 2.25 + 1 / 32 + 0.0625]),
        ("normal", [1.3125 + 0.0625, 2.1875 + 0.0625, 2.625 + 0.0625]),
    ],
)
def test_sglangs_loops_start_a_step_on_an_idle_card_as_its_graph_launches(
    monkeypatch, loop, reads
):
    scheduler = pytest.importorskip(M + "scheduler").Scheduler
    from compass.engines.sglang import runner

    graph = HOST["graph_decode"] | {"W_graph": [0, 0, 1 / 32]}  # 0.0625 of two rows
    monkeypatch.setitem(HOST, "graph_decode", graph)
    base = runner.tp_worker.TpModelWorker
    monkeypatch.setattr(base, "__init__", lambda self, **told: vars(self).update(told))
    monkeypatch.setattr(runner.Worker, "model_runner", None, raising=False)
    worker = _priced_by_laws(runner, 0.0, loop == "overlap", 1.0, 0.5, 1 / 32)
    decode, log = _decode(2), []
    decode.copy = lambda: decode
    s = _scheduler(worker, [decode, decode, None, decode])
    s.run_batch = worker.forward_batch_generation

    def process_batch_result(batch, result):
        result.end.synchronize()
        log.append(worker.model_runner.rt.now)

    s.process_batch_result = process_batch_result
    getattr(scheduler, f"event_loop_{loop}")(s)
    assert log == reads


@pytest.mark.parametrize("loop", ["", "_disagg_prefill", "_disagg_decode"])
def test_sglangs_overlap_loop_reads_each_result_at_its_steps_end(loop):
    scheduler = pytest.importorskip(M + "scheduler").Scheduler
    from compass.engines.sglang import runner

    rt, host, log = _lp(0.0), iter([0.0, 0.25, 2.0]), []
    worker = runner.Worker.__new__(runner.Worker)
    worker.enable_overlap = True
    backend = NS(price=lambda view: NS(seconds=1.0))
    worker._model_runner = NS(rt=rt, backend=backend, graphs=(), compiled={}, pads=True)
    s = _scheduler(worker, [["a"], ["b"], ["c"]])

    def run_batch(batch):
        rt.now += next(host)
        log.append(("launch", *batch, rt.now))
        return _launch(worker)

    def process_batch_result(batch, copy_done):
        copy_done.synchronize()
        log.append(("read", *batch, rt.now))

    s.run_batch, s.process_batch_result = run_batch, process_batch_result
    getattr(scheduler, "event_loop_overlap" + loop)(s)
    assert log == [
        ("launch", "a", 0.0),
        ("launch", "b", 0.25),
        ("read", "a", 1.0),
        ("launch", "c", 3.0),  # host work past b's end, at 2.0
        ("read", "b", 3.0),
        ("read", "c", 4.0),
    ]


@pytest.mark.parametrize(
    "setup, graphs",
    [
        ({}, [4, 8]),
        ({"backend": "disabled"}, ()),
        ({"unpadded": True}, [4, 8]),
    ],
)
def test_the_runner_keeps_the_graphs_a_decode_pads_to(
    runner, monkeypatch, setup, graphs
):
    decode = NS(backend=setup.get("backend", "full"))
    graph = NS(
        cuda_graph_config=NS(decode=decode),
        disable_cuda_graph_padding=setup.get("unpadded", False),
    )
    monkeypatch.setattr(runner, "get_exec", lambda: NS(graph=graph))
    monkeypatch.setattr(runner, "get_batch_sizes_to_capture", lambda r: ([4, 8], []))
    r = runner.Runner()
    r.init_cuda_graphs()
    assert (r.graphs, r.pads) == (graphs, "unpadded" not in setup)
