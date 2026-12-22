# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's worker on a simulated run: ``--worker-cls compass.engines.vllm.runner.Worker``.

It builds the model on the meta device and reads no weight, sizes the KV cache
from the run's memory readings by vLLM's own arithmetic, and charges each step
what the run's backend prices off the scheduler output on the engine LP's
clock, which `plugin.general` installed in this process. It touches no device.

A step's tokens are all 0: the output vLLM detokenizes is not the model's,
and only its length, which the scheduler and the client set, is simulated.
Under async scheduling vLLM asks a step's output only when its batch queue is
full or the step is the last one scheduled, so a step dispatched while the one
before still runs finishes after it, as on the device.
"""

import logging
import math

import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    ModelRunnerOutput,
)
from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

import compass.pricing  # noqa: F401  (registers the backends build_backend reads)
from compass.core import runfile
from compass.core import runtime as clock
from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.deployment import Deployment
from compass.cost.memory import graph_pool
from compass.cost.memory.readings import MemoryReadings, ModelTerms, device_readings
from compass.cost.registry import build_backend, priced_key
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import UNCLASSIFIED
from compass.engines.vllm import project, walk

logger = logging.getLogger("compass")

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"
#: The one rank's member a TP1 engine reads.
MEMBER = member_name("readings", RankCoords(Topology(dp=1, pp=1, pcp=1, tp=1)), "json")


class Worker(WorkerBase):
    """One TP1 engine's worker, priced and charged on the engine LP's clock."""

    def init_device(self) -> None:
        # Widths first: a TP worker or DP engine core process gets no runtime
        # from plugin.general, so the runtime check would blame the wrong cause.
        pc, sc = self.parallel_config, self.speculative_config
        widths = (
            pc.tensor_parallel_size,
            pc.pipeline_parallel_size,
            pc.data_parallel_size,
        )
        if widths != (1, 1, 1) or sc is not None or not self.model_config.enforce_eager:
            raise ValueError(
                f"TP {widths[0]}, PP {widths[1]}, DP {widths[2]}, enforce_eager "
                f"{self.model_config.enforce_eager}, speculative "
                f"{sc is not None}: the vLLM worker simulates one eager TP1 engine "
                "with no drafter"
            )
        self.run, self.rt = runfile.spec(), clock.installed()
        if self.run is None or self.rt is None:
            raise RuntimeError(
                f"{__name__}.Worker simulates a run: set {runfile.ENV} and start "
                "the engine with compass's general plugin installed"
            )
        if self.run.get("on_refusal", "mark") != "abort":
            raise ValueError(
                "the run file marks refused steps; the vLLM worker writes no run "
                "summary to mark them in, so it runs only with on_refusal abort"
            )
        if priced_key(self.run) is not None:
            raise ValueError(
                f"the run file prices its steps from {priced_key(self.run)}; the "
                "vLLM worker prices them by the step roofline alone"
            )
        self.machine = MachineSpec.from_mapping(self.run["machine"])
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            backend="gloo",
        )
        self.lens: dict[str, int] = {}
        self.finish = -math.inf  # when the last step asked for ends on the device

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            set_current_vllm_config(self.vllm_config),
            set_default_torch_dtype(self.model_config.dtype),
            torch.device("meta"),
        ):
            self.model = initialize_model(vllm_config=self.vllm_config)
        modules = walk.walk(self.model)
        unmatched = [m.name for m in modules if m.kind == UNCLASSIFIED]
        if unmatched:
            raise ValueError(
                "the step roofline matches no layer of class "
                + ", ".join(unmatched)
                + "; the vLLM worker refuses the run"
            )
        hidden = self.model_config.hf_text_config.hidden_size
        deployment = Deployment(
            machine=self.machine,
            modules=modules,
            hidden=hidden,
            eager=True,
        )
        self.backend = build_backend(self.run, deployment)

    def get_model(self):
        return self.model

    def get_kv_cache_layer_configs(self):
        return get_kv_cache_layer_configs(self.vllm_config)

    def determine_available_memory(self) -> int:
        """`kv_cache_memory_bytes` where it is set, else vLLM's request less the
        readings' ``peak_torch`` and ``non_torch``; eager, nothing is reserved
        for graphs."""
        if self.cache_config.kv_cache_memory_bytes:
            return self.cache_config.kv_cache_memory_bytes
        entries = self.run.get(READINGS) or []
        if len(entries) != 1:
            raise ValueError(
                f"the run file carries {len(entries)} {READINGS} entries; the "
                "vLLM worker sizes its KV cache from exactly one, its TP1 readings"
            )
        source = f"{READINGS}[0] {MEMBER}"
        memory = MemoryReadings.from_member(entries[0]["members"].get(MEMBER), source)
        readings = device_readings(
            self.machine,
            memory=memory,
            tp_width=1,
            model=ModelTerms.from_tree(self.model, activations=memory.activations()),
            cudagraph_overhead=graph_pool.reserves(enforce_eager=True),
        )
        logger.info("%s", readings)
        util = self.cache_config.resolved_gpu_memory_utilization
        requested = math.ceil(readings.total.total * util)
        return requested - readings.peak_torch.total - readings.non_torch.total

    def initialize_from_config(self, kv_cache_config) -> None:
        pass  # no cache is allocated: the scheduler's block table is the KV state

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(0.0, 0.0)

    def get_supported_tasks(self):
        return ("generate",)

    def take_draft_token_ids(self):
        return None

    def execute_model(self, scheduler_output):
        """Price the step; its output is `sample_tokens`'."""
        if scheduler_output.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT
        view = project.batch_view(scheduler_output, self.lens)
        seconds = self.backend.price(view).seconds
        sampled = [
            [0] if s else [] for s in project.sampled(scheduler_output, self.lens)
        ]
        self.step = (list(scheduler_output.num_scheduled_tokens), sampled)
        self.dispatch, self.seconds = self.rt.now, seconds
        return None

    def sample_tokens(self, grammar_output) -> AsyncModelRunnerOutput:
        req_ids, sampled = self.step
        # Each step runs after the one before it on the device.
        start = max(self.dispatch, self.finish)
        self.finish = start + self.seconds
        return _Output(self, ModelRunnerOutput(req_ids, sampled), self.finish)


class _Output(AsyncModelRunnerOutput):
    """A step's output, ready when the engine LP's clock reaches its end."""

    def __init__(self, worker: Worker, output: ModelRunnerOutput, end: float) -> None:
        self.worker, self.output, self.end = worker, output, end

    def get_output(self) -> ModelRunnerOutput:
        rt = self.worker.rt
        if self.end > rt.now:
            rt.advance_to(self.end)
        return self.output

    def get_kv_connector_output(self):
        return None
