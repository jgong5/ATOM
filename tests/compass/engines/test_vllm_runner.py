# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What vLLM's simulated worker refuses when its device starts and when its model
builds, and the TP and DP widths it takes, without vLLM: `runner` is loaded over
stand-ins for the vLLM modules it imports, as a module no other test sees."""

import dataclasses
import importlib.util
import itertools
import json
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock

import pydantic
import pytest
import torch
from test_vllm_abort import ACCEPTANCE, answers
from test_vllm_walk import MACHINE as SPEC
from test_vllm_walk import _engine, _layer, _step, _terms
from torch import nn

from compass.core import runfile
from compass.cost.artifacts import Kind, keyed_platform, machine_platform
from compass.cost.registry import build_backend
from compass.cost.shape import BatchView, Logprobs, RequestShape
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import Module
from compass.engines.vllm import project

MACHINES = Path(__file__).parents[1] / "machines"
MACHINE = json.loads((MACHINES / "mi355x-node1.json").read_text())
MI455, MI308X = (
    MachineSpec.from_mapping(json.loads((MACHINES / name).read_text()))
    for name in ("mi455-b0.json", "mi308x-node1.json")
)


def get_model_loader_cls(load_config):
    """vLLM's, over some of the formats it has a loader for."""
    known = ("auto", "dummy", "safetensors", "sharded_state")
    if (load_format := load_config.load_format) not in known:
        raise ValueError(f"Load format `{load_format}` is not supported")


#: The vLLM modules `runner` imports; a class it derives from is a plain one.
VLLM = {
    "vllm.compilation.breakable_cudagraph": MagicMock(),
    "vllm.config": MagicMock(),
    "vllm.model_executor.model_loader": NS(get_model_loader_cls=get_model_loader_cls),
    "vllm.model_executor.model_loader.utils": MagicMock(),
    "vllm.platforms.rocm": MagicMock(),
    "vllm.tokenizers": NS(cached_tokenizer_from_config=lambda config: None),
    "vllm.utils.torch_utils": MagicMock(),
    "vllm.v1.attention.backend": MagicMock(),
    "vllm.v1.outputs": NS(
        EMPTY_MODEL_RUNNER_OUTPUT=None,
        LogprobsLists=lambda *arrays: arrays,
        ModelRunnerOutput=object,
    ),
    "vllm.v1.worker": NS(extensible_kv_cache=None, gpu_worker=None),
    "vllm.v1.worker.gpu.attn_utils": MagicMock(),
    "vllm.v1.worker.gpu.cudagraph_utils": MagicMock(),
    "vllm.v1.worker.gpu_worker": MagicMock(),
    "vllm.v1.worker.worker_base": NS(CompilationTimes=None, WorkerBase=object),
}


#: Variables vLLM's `compile_factors` states, first those that switch kernels.
SWITCHES = ("VLLM_ROCM_USE_AITER", "VLLM_DISABLED_KERNELS", "VLLM_BATCH_INVARIANT")
KNOWN = (
    *SWITCHES,
    "VLLM_USE_TRITON_AWQ",
    "VLLM_PLUGINS",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
    "VLLM_LOOPBACK_IP",
)
#: A value the stand-in's readers cannot parse.
UNREADABLE = "unparsed"


def compile_factors():
    """vLLM's: it leaves out what it cannot parse, and splits a list at its commas."""
    read = {n: os.environ.get(n) for n in KNOWN}
    kernels = read["VLLM_DISABLED_KERNELS"]
    read["VLLM_DISABLED_KERNELS"] = () if kernels is None else tuple(kernels.split(","))
    return {n: v for n, v in read.items() if v != UNREADABLE}


#: The fields of a config that vLLM fills in and a start cannot set.
FILLED = {
    "resolved_gpu_memory_utilization",
    "static_forward_context",
    "word_embeddings_untied_by_checkpoint",
    "world_size_across_dp",
}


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


@pytest.fixture
def runner(monkeypatch):
    for name, module in VLLM.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.find_spec("compass.engines.vllm.runner")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


@pytest.fixture
def init_device(runner, monkeypatch):
    """`Worker.init_device` on a run it simulates, with `run`'s keys and the
    engine's settings over it; a key `run` sets to None is left out of the run
    file, and the KV cache's bytes are `stated`. Returns the backend its process
    group starts on."""
    started = []
    logger = logging.getLogger("vllm.v1.executor.multiproc_executor")
    # The worker adds a filter and sets the level; both are put back after.
    monkeypatch.setattr(logger, "filters", [])
    level = logger.level
    monkeypatch.setattr(
        runner,
        "init_worker_distributed_environment",
        lambda *args, backend: started.append(backend),
    )

    def init(
        *,
        run=(),
        no_run=False,
        tp=1,
        dp=1,
        pp=1,
        pcp=1,
        dcp=1,
        mode="NONE",
        drafter=None,
        lora=None,
        ubatch=0,
        env=(),
        stated=1 << 30,
        reasoning=None,
        load_format="auto",
        revision=None,
        overrides=None,
        quantization=None,
    ):
        base = {"on_refusal": "abort", "step_roofline": True, "machine": MACHINE}
        spec = {k: v for k, v in (base | dict(run)).items() if v is not None}
        monkeypatch.setattr(runfile, "spec", lambda: None if no_run else spec)
        envs = NS(compile_factors=compile_factors)
        monkeypatch.setitem(sys.modules, "vllm.envs", envs)
        for name, value in (runner.memory.IMAGE_ENV | dict(env)).items():
            monkeypatch.setenv(name, value)
        worker = runner.Worker()
        worker.vllm_config = config = settings(
            model_config=settings(
                enforce_eager=mode == "NONE",
                revision=None,
                hf_overrides=None,
                quantization=None,
            ),
            cache_config=settings(kv_cache_memory_bytes=None),
            load_config=settings(load_format="auto"),
            reasoning_config=None,
            parallel_config=settings(
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                pipeline_parallel_size=pp,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=dcp,
                ubatch_size=0,
            ),
            speculative_config=drafter,
            lora_config=None,
            compilation_config=settings(cudagraph_mode=NS(name=mode)),
        )
        config.cache_config.kv_cache_memory_bytes = stated
        config.parallel_config.ubatch_size = ubatch
        config.lora_config = lora
        config.reasoning_config = reasoning
        config.load_config.load_format = load_format
        config.model_config.revision = revision
        config.model_config.hf_overrides = overrides
        config.model_config.quantization = quantization
        worker.rank = worker.local_rank = 0
        worker.distributed_init_method = "tcp://127.0.0.1:0"
        worker.init_device()
        return started

    yield init
    logger.setLevel(level)


@pytest.mark.parametrize(
    "case, error, match",
    [
        ({"pp": 2}, ValueError, "PP 2, speculative False"),
        ({"pcp": 2}, ValueError, "PCP 2, DCP 1: "),
        ({"dcp": 2}, ValueError, "PCP 1, DCP 2: "),
        ({"mode": "FULL"}, ValueError, "cudagraph_mode FULL: "),
        ({"drafter": NS()}, ValueError, "speculative True"),
        ({"no_run": True}, RuntimeError, "set ATOM_COMPASS_RUN"),
        ({"run": {"on_refusal": "mark"}}, ValueError, "only with on_refusal abort"),
        ({"run": {"on_refusal": None}}, ValueError, "only with on_refusal abort"),
        (
            {"run": {"step_grid": {}}},
            ValueError,
            "from step_grid; .* roofline, or by step_linear and the host laws",
        ),
        ({"lora": NS()}, ValueError, "^lora_config: "),
        ({"ubatch": 2}, ValueError, r"^parallel_config\.ubatch_size: "),
        ({"overrides": {"a": 1}}, ValueError, r"^model_config\.hf_overrides: "),
        ({"revision": NS(initial="b")}, ValueError, r"^model_config\.revision: "),
        (  # before a variable is
            {"load_format": "gguf", "env": {"VLLM_ROCM_USE_AITER": "1"}},
            ValueError,
            "^Load format `gguf` is not supported$",
        ),
        (  # vLLM sets the variable itself for the checkpoint
            {"quantization": "awq", "env": {"VLLM_USE_TRITON_AWQ": "1"}},
            ValueError,
            r"^model_config\.quantization: ",
        ),
        (
            {"env": {"VLLM_USE_TRITON_AWQ": UNREADABLE}},
            ValueError,
            "^VLLM_USE_TRITON_AWQ: ",
        ),
    ],
)
def test_the_worker_refuses_what_it_does_not_simulate(init_device, case, error, match):
    with pytest.raises(error, match=match):
        init_device(**case)


@pytest.mark.parametrize("stated", [1 << 30, None])
@pytest.mark.parametrize("name", SWITCHES)
def test_the_worker_refuses_a_variable_that_switches_kernels(init_device, name, stated):
    with pytest.raises(ValueError, match=f"^{name}: .* vLLM with {name} unset$"):
        init_device(env={name: "1", "VLLM_PLUGINS": "compass"}, stated=stated)


#: Variables HIP and HSA read, each off the image's value, and how to start with it.
ROCM = {
    ("HIP_LAUNCH_BLOCKING", "1"): " unset",
    ("AMD_SERIALIZE_KERNEL", "3"): " unset",
    ("HSA_ENABLE_SDMA", "0"): " unset",
    ("DEBUG_CLR_DEVICE_ORDERING_EDGE", "0"): "=2",
}


@pytest.mark.parametrize("name, value", ROCM)
def test_the_worker_refuses_a_variable_off_the_image_s(init_device, name, value):
    allowed = {"HIP_PATH": "/rocm", "GPU_PINNED_MIN_XFER_SIZE": "4194304"}
    assert init_device(env=allowed) == ["gloo"]
    start = name + ROCM[name, value]
    with pytest.raises(ValueError, match=f"^{name}: not as .* vLLM with {start}$"):
        init_device(env={name: value})


@pytest.mark.parametrize("tp, dp", [(1, 1), (2, 1), (1, 2)])
def test_the_worker_starts_at_any_tp_and_dp_width(init_device, tp, dp):
    assert init_device(tp=tp, dp=dp) == ["gloo"]
    log = logging.getLogger("vllm.v1.executor.multiproc_executor")
    assert len(log.filters) == 1  # each error it logs is told to the clock


@pytest.mark.parametrize(
    "case",
    [
        {"reasoning": NS()},
        {"load_format": "dummy"},
        {"load_format": "safetensors"},
        {"load_format": "sharded_state"},
        {"revision": NS(initial=None)},  # a Hub model's, as vLLM resolves it
        {"env": {"VLLM_PLUGINS": "compass", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"}},
        {"env": {"VLLM_LOOPBACK_IP": "127.0.0.1"}},
        {"env": {"VLLM_DISABLED_KERNELS": ""}},
    ],
)
def test_the_worker_starts_with_a_setting_that_changes_no_price(init_device, case):
    assert init_device(**case) == ["gloo"]


@pytest.mark.parametrize("mode", project.MODES)
def test_the_worker_starts_under_every_graph_mode_it_prices(init_device, mode):
    assert init_device(mode=mode) == ["gloo"]


@pytest.mark.parametrize(
    "name, tokens, entry",
    [("mi455-a0", 1_800_128, "tp1_pd"), ("mi455-b0", 2_764_800, "tp1_mi455-b0")],
)
def test_a_server_on_mi455_finishes_a_request(tmp_path, name, tokens, entry):
    pytest.importorskip("vllm")
    machine = json.loads((MACHINES / f"{name}.json").read_text())
    held = json.loads((ACCEPTANCE / f"mvp_vllm/{entry}.json").read_text())
    (member,) = held["members"].values()
    capacity = machine["device"]["memory"]["capacity_bytes"]
    if entry == "tp1_pd":
        # MI308X's readings, as if taken there: none are committed for the A0.
        platform = machine_platform(MachineSpec.from_mapping(machine))
        held["key"] |= keyed_platform(Kind.MEMORY_READINGS, platform)
        member["capacity_bytes"] = capacity
    # The server sizes from the machine's, so a wrong one here would pass unseen.
    assert member["capacity_bytes"] == capacity
    run = {"engine": "vllm", "bound_s": 600.0, "step_roofline": True}
    run |= {"machine": machine, "on_refusal": "abort", "memory_readings": [held]}
    (tmp_path / "run.json").write_text(json.dumps(run))
    body = {"model": os.environ["COMPASS_TEST_QWEN3_8B"], "prompt": "Hello"}
    body |= {"max_tokens": 2, "ignore_eos": True, "stream": True}
    flags = ["--worker-cls", "compass.engines.vllm.runner.Worker"]
    flags += ["--attention-backend", "ROCM_AITER_UNIFIED_ATTN"]
    [(reason, _)] = answers("vllm", tmp_path, [(0, "/v1/completions", body)], flags)
    assert reason == "length"
    log = (tmp_path / "log").read_text()
    assert f"GPU KV cache size: {tokens:,} tokens" in log
    # vLLM's platform is the machine's card, which has no custom all-reduce.
    assert "disable_custom_all_reduce=True" in log
    method = "measured" if entry == "tp1_pd" else "declared"
    assert re.search(rf"activations +1,616\.0 +{method}", log)


@pytest.mark.parametrize(
    "backend, block, sink, refused",
    [
        ("ROCM_ATTN", None, False, True),
        ("ROCM_ATTN", 32, False, True),
        ("ROCM_ATTN", 64, False, False),  # vLLM decodes it by Triton
        ("FLASH_ATTN", None, False, True),
        ("FLASH_ATTN", None, True, False),  # and this by aiter's unified attention
        ("ROCM_AITER_UNIFIED_ATTN", None, False, False),
        ("TRITON_ATTN", None, False, False),
    ],
)
def test_the_worker_refuses_a_decode_kernel_the_card_or_the_cache_name_rules_out(
    runner, monkeypatch, backend, block, sink, refused
):
    first, layer = (_layer().self_attn.attn for _ in range(2))
    # vLLM picks a backend a layer: the second alone is refused.
    for attn, name in ((first, "TRITON_ATTN"), (layer, backend)):
        named = NS(get_name=lambda name=name: name)
        attn.__dict__.update(has_sink=sink, get_attn_backend=lambda named=named: named)
    ratio = layer.num_heads // layer.num_kv_heads
    native = [(torch.bfloat16, layer.head_size, b, ratio) for b in (16, 32)]
    custom = lambda *kernel, max_seq_len, sliding_window, **_: (
        kernel in native and max_seq_len <= 131072 and not sliding_window
    )
    rocm = NS(use_rocm_custom_paged_attention=custom)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)
    monkeypatch.setitem(sys.modules, runner.UNIFIED_ATTENTION, NS())
    model = lambda vllm_config: nn.Sequential(first, layer)
    monkeypatch.setattr(runner, "initialize_model", model)
    built = MagicMock(side_effect=InterruptedError)  # what follows the refusals
    monkeypatch.setattr(runner, "Deployment", built)
    worker = runner.Worker()
    worker.vllm_config = config = _engine("NONE")
    config.compilation_config.__dict__.update(mode=0, backend="eager")
    config.kernel_config = NS(ir_op_priority=NS())
    # vLLM's own 64 until the engine has loaded the model.
    config.cache_config = NS(
        block_size=block or 64, user_specified_block_size=block is not None
    )
    worker.model_config = config.model_config
    text = NS(hidden_size=8)
    worker.model_config.__dict__.update(dtype=torch.bfloat16, hf_text_config=text)
    modes = NS(STOCK_TORCH_COMPILE=1, VLLM_COMPILE=3)
    monkeypatch.setattr(runner, "CompilationMode", modes)
    card = f"^attention backend {backend}: .* ROCM_AITER_UNIFIED_ATTN or TRITON_ATTN$"
    name = f"^--kv-cache-dtype bfloat16: .* {backend} .* set auto, .* the same cache "
    for machine, cache in itertools.product(
        (SPEC, MI308X, MI455), ("auto", "fp8", "fp8_e4m3", "bfloat16")
    ):
        worker.machine = machine
        first.kv_cache_dtype = layer.kv_cache_dtype = cache
        # No cache name serves on a gfx1250, so the card's message comes first there.
        refusal = refused and (
            card if machine is MI455 else cache == "bfloat16" and name
        )
        error = (ValueError, refusal) if refusal else (InterruptedError, None)
        with pytest.raises(error[0], match=error[1]):
            worker.load_model()


def _params(**asked):
    fields = dict.fromkeys(("logprobs", "prompt_logprobs", "prompt_logprob_token_ids"))
    return NS(num_logprobs=asked.get("logprobs"), **fields | asked)


def _decode(ids, skip_special_tokens):
    return ["" if skip_special_tokens else "<unk>", "\n", "a"][ids[0]]


#: Two of the ops vLLM's default mode cuts a graph at.
READERS = ["vllm::unified_attention_with_output", "vllm::unified_kv_cache_update"]
NATIVE = "^ir_op_priority .*--enforce-eager$"


@pytest.mark.parametrize(
    "submodule, mode, compiler, eager, cuts, whole",
    [
        (True, 3, "inductor", False, {}, False),
        (True, 3, "inductor", False, {"splitting_ops": []}, True),
        (True, 3, "inductor", False, {"splitting_ops": ["vllm::mamba_mixer2"]}, True),
        (True, 3, "inductor", False, {"splitting_ops": READERS[:1]}, False),
        (True, 3, "inductor", False, {"splitting_ops": READERS[1:]}, False),
        (True, 3, "inductor", False, {"use_inductor_graph_partition": True}, True),
        (True, 3, "eager", True, {}, False),
        (False, 1, "inductor", False, {}, True),
        (False, 1, "eager", True, {}, False),
        (True, 2, "inductor", False, {}, True),
        (False, 0, "aot_eager", True, {}, False),
        (False, 0, "inductor", True, {}, False),
        (False, 1, "aot_eager", None, {}, None),  # refused
        (True, 2, "aot_eager", None, {}, None),
        (False, 1, "inductor", None, {"ir_enable_torch_wrap": True}, None),
        (True, 2, "inductor", None, {"ir_enable_torch_wrap": True}, None),
        (False, 1, "inductor", None, {"rotary_embedding": ["vllm_c", "native"]}, None),
        (True, 2, "inductor", None, {"rotary_embedding": ["vllm_c", "native"]}, None),
        (True, 3, "inductor", None, {"rotary_embedding": ["vllm_c", "native"]}, None),
        (True, 3, "inductor", None, {"rms_norm": ["vllm_c", "native"]}, None),
        # vLLM compiles nothing, and its default for Inductor stays.
        (False, 3, "inductor", None, {}, NATIVE),
        (False, 0, "inductor", None, {"rms_norm": ["native"]}, NATIVE),
        (True, 3, "eager", None, {"rotary_embedding": ["native"]}, NATIVE),
    ],
)
def test_the_worker_prices_a_step_at_the_graph_vllm_settles_on(
    runner, monkeypatch, caplog, submodule, mode, compiler, eager, cuts, whole
):
    # Held here, so that the worker plants no stand-in past this test.
    monkeypatch.setitem(sys.modules, runner.UNIFIED_ATTENTION, NS())
    monkeypatch.setattr(runner, "initialize_model", lambda vllm_config: nn.Module())
    monkeypatch.setattr(runner, "has_compiled_submodule", lambda model: submodule)
    modes = NS(STOCK_TORCH_COMPILE=1, VLLM_COMPILE=3)
    monkeypatch.setattr(runner, "CompilationMode", modes)
    longrope = Module("rotary_emb", "rotary", (128,), kernels=15)
    walk = MagicMock(return_value=[longrope])
    monkeypatch.setattr(runner.walk, "walk", walk)
    built, priced = [], []
    backend = NS(price=lambda view: priced.append(view) or NS(seconds=0.5, terms=()))
    monkeypatch.setattr(
        runner, "build_backend", lambda run, d: built.append(d) or backend
    )
    tokenizer = NS(decode=_decode)
    monkeypatch.setattr(runner, "cached_tokenizer_from_config", lambda _: tokenizer)
    # The stand-in of the vLLM output it derives from has no fields.
    monkeypatch.setattr(runner, "Priced", MagicMock())
    worker = runner.Worker()
    worker.run, worker.machine, worker.rank = {}, SPEC, 0
    worker.vllm_config = config = _engine("FULL_AND_PIECEWISE")
    # vLLM's own defaults in each mode.
    default = {"splitting_ops": READERS, "use_inductor_graph_partition": False}
    default |= {"ir_enable_torch_wrap": mode == 3 and compiler == "inductor"}
    given = default | cuts
    first = ["vllm_c"] * (compiler != "inductor" or mode == 0) + ["native"]
    ops = NS(**{n: given.pop(n, first) for n in ("rms_norm", "rotary_embedding")})
    ops.gelu_and_mul_sparse = ["native"]
    config.kernel_config = NS(ir_op_priority=ops)
    config.compilation_config.__dict__.update(mode=mode, backend=compiler, **given)
    worker.model_config = config.model_config
    worker.model_config.__dict__.update(
        dtype=None,
        hf_text_config=NS(hidden_size=8),
        get_vocab_size=lambda: 3,
    )

    def settle(*args, **kwargs):
        config.compilation_config.cudagraph_mode = NS(name="FULL_DECODE_ONLY")

    config.compilation_config.resolve_cudagraph_mode_and_sizes = settle
    if eager is None:
        message = "^--compilation-config backend aot_eager: .* inductor, .*, or eager$"
        if compiler == "inductor":
            message = (
                f"^compile mode {mode} with ir_enable_torch_wrap .* vLLM's default$"
            )
        with pytest.raises(ValueError, match=whole or message):
            worker.load_model()
        return
    worker.load_model()
    once = not eager and mode != 1
    walk.assert_called_once_with(worker.model, whole, once)
    caplog.set_level("INFO", "compass")
    for so, lens in (_step(5), _step(1, new=100)):
        so.total_num_scheduled_tokens, worker.lens, worker.asks = 1, lens, {}
        for new in so.scheduled_new_reqs:
            new.sampling_params = _params(logprobs=5)
        worker.execute_model(so)
        n = len(so.num_scheduled_tokens)
        [_, sampled], fields = runner.Priced.call_args
        assert sampled[0] == [2]  # the first with text
        logprobs = [a.tolist() for a in fields["logprobs"]]
        assert logprobs == [[[2]] * n, [[0.0]] * n, [1] * n]
    assert [d.fuses for d in built] == [not eager]
    view = BatchView((RequestShape(1, 512, decode=True),))
    [rotary] = _terms(build_backend({"step_roofline": True}, *built), view).values()
    floors = longrope.kernels if eager else 1
    assert rotary == pytest.approx(floors * SPEC.value("device.kernel_floor_s"))
    assert [(v.graph_rows, v.graph_tokens) for v in priced] == [(8, None), (None, None)]
    asked = Logprobs(2, project.LOGPROB_PASSES, top=5)
    assert [v.logprobs for v in priced] == [None, asked]
    # The batch line's fourth value is of the request that asks alone.
    assert caplog.messages[-1].endswith(': [["r0", 1, 512], ["p", 100, 0, 5]]')


@pytest.mark.parametrize(
    "name, value", [("prompt_logprobs", 0), ("prompt_logprob_token_ids", [7])]
)
def test_the_worker_refuses_a_request_for_prompt_logprobs(runner, name, value):
    worker = runner.Worker()
    so, worker.lens = _step(1, new=100)
    worker.asks = {}
    so.total_num_scheduled_tokens = 101
    so.scheduled_new_reqs[0].sampling_params = _params(**{name: value})
    worker.graphs, worker.backend = (), MagicMock()
    with pytest.raises(ValueError, match=f"^{name}: request p asks"):
        worker.execute_model(so)
    worker.backend.price.assert_not_called()


@pytest.mark.parametrize("asked", [0, 1, 5])
def test_vllm_reads_a_steps_stand_in_logprobs(asked):
    logprobs = pytest.importorskip("vllm.v1.engine.logprobs")
    from vllm import SamplingParams

    from compass.engines.vllm import runner

    worker = runner.Worker.__new__(runner.Worker)
    so, worker.lens = _step(3)
    worker.asks = {}
    so.total_num_scheduled_tokens = 3
    cost = NS(seconds=0.5, terms=())
    worker.graphs, worker.backend = ((), ()), NS(price=lambda view: cost)
    worker.rank, worker.vllm_config = 0, NS(parallel_config=NS(tensor_parallel_size=1))
    worker.execute_model(so)
    request = NS(sampling_params=SamplingParams(logprobs=asked))
    processor = logprobs.LogprobsProcessor.from_new_request(None, request)
    processor._update_sample_logprobs(worker.step.logprobs.slice_request(1, 1))
    [top] = processor.logprobs
    assert {t: (p.logprob, p.rank) for t, p in top.items()} == {0: (0.0, 1)}


@pytest.mark.parametrize(
    "raised, error, message",
    [
        (
            RuntimeError("No CUDA GPUs are available"),
            ValueError,
            (
                "vLLM cannot build LlamaForCausalLM on the simulated worker "
                "(No CUDA GPUs are available); the vLLM worker refuses the run"
            ),
        ),
        (TypeError("a defect"), TypeError, "a defect"),
    ],
)
def test_a_model_vllm_cannot_build_is_refused_by_name(
    runner, monkeypatch, raised, error, message
):
    # Held here, so that the worker plants no stand-in past this test.
    monkeypatch.setitem(sys.modules, runner.UNIFIED_ATTENTION, NS())
    monkeypatch.setattr(runner, "initialize_model", MagicMock(side_effect=raised))
    worker = runner.Worker()
    worker.vllm_config = NS()
    worker.model_config = NS(dtype=None, architectures=["LlamaForCausalLM"])
    with pytest.raises(error) as caught:
        worker.load_model()
    assert str(caught.value) == message
    assert raised in (caught.value, caught.value.__cause__)
