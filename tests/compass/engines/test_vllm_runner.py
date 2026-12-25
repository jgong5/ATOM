# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What vLLM's simulated worker refuses when its device starts and when its model
builds, and the TP and DP widths it takes, without vLLM: `runner` is loaded over
stand-ins for the vLLM modules it imports, as a module no other test sees."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from compass.core import runfile
from compass.engines.vllm import project

MACHINE = json.loads(
    (Path(__file__).parents[1] / "machines" / "mi355x-node1.json").read_text()
)
#: The vLLM modules `runner` imports; a class it derives from is a plain one.
VLLM = {
    "vllm.compilation.breakable_cudagraph": MagicMock(),
    "vllm.config": MagicMock(),
    "vllm.model_executor.model_loader.utils": MagicMock(),
    "vllm.utils.torch_utils": MagicMock(),
    "vllm.v1.attention.backend": MagicMock(),
    "vllm.v1.outputs": NS(EMPTY_MODEL_RUNNER_OUTPUT=None, ModelRunnerOutput=object),
    "vllm.v1.worker.gpu.attn_utils": MagicMock(),
    "vllm.v1.worker.gpu.cudagraph_utils": MagicMock(),
    "vllm.v1.worker.gpu_worker": MagicMock(),
    "vllm.v1.worker.worker_base": NS(CompilationTimes=None, WorkerBase=object),
}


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
    file. Returns the backend its process group starts on."""
    started = []
    monkeypatch.setattr(
        runner,
        "init_worker_distributed_environment",
        lambda *args, backend: started.append(backend),
    )

    def init(*, run=(), no_run=False, tp=1, dp=1, pp=1, mode="NONE", drafter=None):
        base = {"on_refusal": "abort", "step_roofline": True, "machine": MACHINE}
        spec = {k: v for k, v in (base | dict(run)).items() if v is not None}
        monkeypatch.setattr(runfile, "spec", lambda: None if no_run else spec)
        worker = runner.Worker()
        worker.vllm_config = NS(
            parallel_config=NS(
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                pipeline_parallel_size=pp,
            ),
            speculative_config=drafter,
            compilation_config=NS(cudagraph_mode=NS(name=mode)),
        )
        worker.rank = worker.local_rank = 0
        worker.distributed_init_method = "tcp://127.0.0.1:0"
        worker.init_device()
        return started

    return init


@pytest.mark.parametrize(
    "case, error, match",
    [
        ({"pp": 2}, ValueError, "PP 2, speculative False"),
        ({"mode": "FULL"}, ValueError, "cudagraph_mode FULL: "),
        ({"drafter": NS()}, ValueError, "speculative True"),
        ({"no_run": True}, RuntimeError, "set ATOM_COMPASS_RUN"),
        ({"run": {"on_refusal": "mark"}}, ValueError, "only with on_refusal abort"),
        ({"run": {"on_refusal": None}}, ValueError, "only with on_refusal abort"),
        ({"run": {"step_linear": {}}}, ValueError, "by the step roofline alone"),
    ],
)
def test_the_worker_refuses_what_it_does_not_simulate(init_device, case, error, match):
    with pytest.raises(error, match=match):
        init_device(**case)


@pytest.mark.parametrize("tp, dp", [(1, 1), (2, 1), (1, 2)])
def test_the_worker_starts_at_any_tp_and_dp_width(init_device, tp, dp):
    assert init_device(tp=tp, dp=dp) == ["gloo"]


@pytest.mark.parametrize("mode", project.MODES)
def test_the_worker_starts_under_every_graph_mode_it_prices(init_device, mode):
    assert init_device(mode=mode) == ["gloo"]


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
