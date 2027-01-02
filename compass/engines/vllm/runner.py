# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's worker on a simulated run: ``--worker-cls compass.engines.vllm.runner.Worker``.

It builds the model on the meta device and reads no weight, sizes the KV cache
from its rank's memory readings by vLLM's own arithmetic, and prices each step
off the scheduler output. It touches no device and holds no clock: its engine
core charges the step on the engine LP's clock (`plugin._charge`), once whatever
the TP width, since only the output rank's reply, which carries the price, reaches
the engine core.

A step's tokens are all one id that has text, each of logprob 0.0 and rank 1: a
client takes a reply with no text for a failed one. The output vLLM detokenizes is
not the model's, and only its length, which the scheduler and the client set, is
simulated.
Under async scheduling vLLM asks a step's output only when its batch queue is
full or the step is the last one scheduled, so a step dispatched while the one
before still runs finishes after it, as on the device.
"""

import json
import logging
import math
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CompilationMode, set_current_vllm_config
from vllm.model_executor.model_loader import get_model_loader_cls
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, LogprobsLists, ModelRunnerOutput
from vllm.v1.worker import extensible_kv_cache
from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs
from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

import compass.pricing  # noqa: F401  (registers the backends build_backend reads)
from compass import engines
from compass.core import runfile
from compass.cost.artifacts import Kind, machine_platform
from compass.cost.deployment import Deployment
from compass.cost.memory import graph_pool
from compass.cost.memory.readings import ModelTerms, device_readings
from compass.cost.registry import build_backend
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import UNCLASSIFIED
from compass.engines.vllm import kv, laws, memory, plugin, project, walk
from compass.engines.vllm.topology import width
from compass.pricing.step import serve_laws
from compass.pricing.step.serve_laws import STEP_LAW

logger = logging.getLogger("compass")

#: The kernel module vLLM's attention backend imports where a KV connector is
#: configured. Its import reads the device.
UNIFIED_ATTENTION = "aiter.ops.triton.unified_attention"

#: The two ops that read K and V. A graph cut at either holds one reader at most.
KV_READERS = {"vllm::unified_attention_with_output", "vllm::unified_kv_cache_update"}

#: The longest context in a step that vLLM's `use_rocm_custom_paged_attention` takes.
PAGED_CONTEXT = 128 * 1024


@dataclass(slots=True)
class Priced(ModelRunnerOutput):
    """A step's output, the seconds the step runs on the device and its requests,
    which the engine core logs with the elapsed ones."""

    seconds: float = 0.0
    batch: list = field(default_factory=list)


def refuse_unsimulated(vllm_config, run) -> None:
    """Raise unless `Worker` simulates the engine `vllm_config` describes under
    the run file `run`, whether or not it reads its KV cache's size."""
    pc, sc = vllm_config.parallel_config, vllm_config.speculative_config
    pp = pc.pipeline_parallel_size
    pcp, dcp = pc.prefill_context_parallel_size, pc.decode_context_parallel_size
    if (pp, pcp, dcp) != (1, 1, 1) or sc is not None:
        raise ValueError(
            f"PP {pp}, speculative {sc is not None}, PCP {pcp}, DCP {dcp}: the "
            "vLLM worker simulates TP and DP over one pipeline stage, with no "
            "context parallelism and no drafter"
        )
    mode = vllm_config.compilation_config.cudagraph_mode.name
    if mode not in project.MODES:
        raise ValueError(
            f"cudagraph_mode {mode}: the vLLM worker prices a step at its graph's "
            f"size only under {', '.join(project.MODES)}"
        )
    if run is None:
        raise RuntimeError(f"{__name__}.Worker simulates a run: set {runfile.ENV}")
    if run.get("on_refusal", "mark") != "abort":
        raise ValueError(
            "the run file marks refused steps; the vLLM worker writes no run "
            "summary to mark them in, so it runs only with on_refusal abort"
        )
    priced = serve_laws.priced_by_laws(run, "vLLM worker", "vllm_image")
    # vLLM raises on a format it has no loader for as it loads; no weight loads here.
    get_model_loader_cls(vllm_config.load_config)
    # First: vLLM sets variables itself from a setting, as for a quantized checkpoint.
    memory.settings(vllm_config)
    # The laws' keys state these variables.
    if not priced:
        moved = dict.fromkeys(memory.environment(memory.STEP_IDLE_ENV))
        moved |= engines.environment(memory.IMAGE_ENV)
        engines.refuse_environment("vLLM", moved)


def refuse_unfitted(run, vllm_config, widths, model) -> None:
    """Raise unless the run file `run`'s two laws were fitted on the engine
    `vllm_config` describes at `widths`, with the built `model`, on one node, and
    its host laws are what `plugin._charge` reads. The host CPU and, but for a run
    that asks for none, a NUMA binding vLLM took unasked are the laws' own: they
    predict the host they timed, from any."""
    machine = MachineSpec.from_mapping(run["machine"])
    card = machine.values.get("interconnect.network_card")
    platform = machine_platform(machine) | {"network_card": card}
    step, host = run[STEP_LAW], run["host"]
    for name, kind, theirs in (
        (f"{STEP_LAW}.vllm_key", Kind.STEP_LINEAR_LAW, step.get("vllm_key") or {}),
        ("host.key", Kind.HOST_LAWS, host.get("key") or {}),
    ):
        ours = laws.key(kind, vllm_config, platform, widths, run["vllm_image"], model)
        if kind is Kind.HOST_LAWS:
            ours["host_cpu"] = theirs.get("host_cpu")
            if laws.asked()["numa_bind"] is not False:
                ours["numa_bind_auto"] = theirs.get("numa_bind_auto")
        serve_laws.refuse_key(name, theirs, ours)
    node = step.get("node") or {}
    serve_laws.refuse_unfitted(node, host, laws.KINDS, path=True)


class Worker(WorkerBase):
    """One rank's worker, eager or with CUDA graphs, at any TP and DP width."""

    token = 0  # the id of every sampled token
    paged = False  # ROCM_ATTN's native decode serves a layer, and no step warned

    def init_device(self) -> None:
        plugin.tells(self)
        self.run = runfile.spec()
        kv.pick_laws(self.run or {})
        refuse_unsimulated(self.vllm_config, self.run)
        self.machine = MachineSpec.from_mapping(self.run["machine"])
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            backend="gloo",
        )
        self.lens: dict[str, int] = {}
        self.asks: dict[str, int] = {}  # as `project.batch_view` keeps both

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        # The layers hold the kernel and no step runs one, so a name stands for it.
        kernels = ModuleType(UNIFIED_ATTENTION)
        kernels.unified_attention = None
        sys.modules.setdefault(UNIFIED_ATTENTION, kernels)
        with (
            set_current_vllm_config(self.vllm_config),
            set_default_torch_dtype(self.model_config.dtype),
            torch.device("meta"),
        ):
            try:
                self.model = initialize_model(vllm_config=self.vllm_config)
            except RuntimeError as err:
                raise ValueError(
                    "vLLM cannot build "
                    + ", ".join(self.model_config.architectures)
                    + f" on the simulated worker ({err}); the vLLM worker refuses the run"
                ) from err
        cc = self.vllm_config.compilation_config
        compiled = has_compiled_submodule(self.model)
        # In stock mode vLLM compiles the whole model, and no submodule says so.
        stock = cc.mode == CompilationMode.STOCK_TORCH_COMPILE
        # What compiles nothing runs op by op, as the graph `eager` traces does.
        compiler = cc.backend if compiled or stock else "eager"
        # Only the default mode's backend cuts the graph it hands Inductor, unless it
        # leaves the cut to Inductor, which makes it once the kernels are formed.
        whole = compiler == "inductor" and (
            cc.mode != CompilationMode.VLLM_COMPILE
            or cc.use_inductor_graph_partition
            or KV_READERS.isdisjoint(cc.splitting_ops)
        )
        once = compiler == "inductor" and not stock
        modules = walk.walk(self.model, whole, once)
        unmatched = [m.name for m in modules if m.kind == UNCLASSIFIED]
        if unmatched:
            raise ValueError(
                "the step roofline matches no layer of class "
                + ", ".join(unmatched)
                + "; the vLLM worker refuses the run"
            )
        # Its module reads the GPU's arch as it loads, which only a run stands in for.
        from vllm.platforms.rocm import use_rocm_custom_paged_attention

        gfx1250 = "gfx1250" in self.machine.value("device.arch")
        for m in (m for m in modules if m.kind == "attention"):
            # ROCM_ATTN's native decode and aiter's paged one know no cache named
            # bfloat16. On a gfx1250 the first traps and the second is not built. Other
            # kernels decode the layers that take neither. A block size nobody gave
            # becomes ROCM_ATTN's 16 after the load.
            layer = self.model.get_submodule(m.name)
            name, (heads, kv_heads, size) = layer.get_attn_backend().get_name(), m.dims
            cache = self.vllm_config.cache_config
            block = cache.block_size if cache.user_specified_block_size else 16
            kernel = (self.model_config.dtype, size, block, heads // kv_heads)
            # The walk matches no sliding window, and the length is a batch's.
            batch = {"max_seq_len": 0, "sliding_window": 0, "kv_cache_dtype": "auto"}
            native = (name == "FLASH_ATTN" and not layer.has_sink) or (
                name == "ROCM_ATTN"
                and use_rocm_custom_paged_attention(*kernel, **batch)
            )
            if native and name == "ROCM_ATTN":
                self.paged = True
            if native and gfx1250:
                raise ValueError(
                    f"attention backend {name}: its decode has no kernel on a gfx1250; "
                    "set --attention-backend ROCM_AITER_UNIFIED_ATTN or TRITON_ATTN"
                )
            if native and layer.kv_cache_dtype == "bfloat16":
                raise ValueError(
                    f"--kv-cache-dtype bfloat16: the decode of attention backend {name} "
                    "does not take that name; set auto, which gives the same cache unless "
                    "the checkpoint declares fp8"
                )
        hidden = self.model_config.hf_text_config.hidden_size
        if compiler not in ("inductor", "eager"):
            raise ValueError(
                f"--compilation-config backend {compiler}: the vLLM worker does not "
                "know the kernels it runs; give the backend inductor, vLLM's default, "
                "or eager"
            )
        ops = vars(self.vllm_config.kernel_config.ir_op_priority)
        if compiler == "inductor":
            # Inductor gets what a norm or a rope calls, by default code it fuses.
            # The default mode turns a wrapped call back into that code.
            wrap = cc.ir_enable_torch_wrap and cc.mode != CompilationMode.VLLM_COMPILE
            if wrap or any(p[0] != "native" for p in ops.values()):
                raise ValueError(
                    f"compile mode {int(cc.mode)} with ir_enable_torch_wrap "
                    f"{cc.ir_enable_torch_wrap} and ir_op_priority {ops}: the vLLM "
                    "worker prices the norms and ropes Inductor fuses there, so leave "
                    "both, and the custom_ops and pass_config that choose a rope's, at "
                    "vLLM's default"
                )
        # vLLM's default there leaves this one native.
        elif any(ops[n][0] == "native" for n in ops if n != "gelu_and_mul_sparse"):
            raise ValueError(
                f"ir_op_priority {ops}: where vLLM compiles nothing, its native norms "
                "and ropes run a kernel an operator, which the vLLM worker does not "
                "price; put vllm_c first, vLLM's default with --enforce-eager"
            )
        deployment = Deployment(
            machine=self.machine,
            modules=modules,
            hidden=hidden,
            fuses=compiler == "inductor",
        )
        self.backend = build_backend(self.run, deployment)
        # vLLM settles the mode as it builds the KV cache: a model it does not
        # compile has no piecewise graph.
        cc.resolve_cudagraph_mode_and_sizes(
            AttentionCGSupport.ALWAYS,
            None,
            piecewise_capture_available=is_breakable_cudagraph_enabled(cc) or compiled,
        )
        self.graphs = project.graph_sizes(self.vllm_config)
        # None under `skip_tokenizer_init`, where vLLM detokenizes nothing.
        tokenizer = cached_tokenizer_from_config(self.model_config)
        if tokenizer is not None:
            decode, ids = tokenizer.decode, range(self.model_config.get_vocab_size())
            self.token = next(
                i for i in ids if decode([i], skip_special_tokens=True).strip()
            )

    def get_model(self):
        return self.model

    def get_kv_cache_layer_configs(self):
        return get_kv_cache_layer_configs(self.vllm_config)

    def extensible_kv_cache_unsupported_reason(self) -> None:
        """None: a reason would have vLLM turn that cache off."""

    def determine_available_memory(self) -> int:
        """`kv_cache_memory_bytes` where it is set, else vLLM's request less the
        readings' ``peak_torch``, ``non_torch`` and graph pool, which vLLM
        measured and an eager start has none of. It is the capacity an
        extensible KV cache reserves, sized in `compile_or_warm_up_model`."""
        dp = width(self.run, kv.side(self.run))
        coords = memory.rank_coords(self.vllm_config, dp, self.rank)
        # Not in `load_model`: vLLM settles the block size, which the laws' keys
        # state, once that returns.
        if STEP_LAW in self.run:
            refuse_unfitted(self.run, self.vllm_config, coords.topology, self.model)
            if coords.dp == coords.tp == 0:
                host = self.run["host"]
                bound = {"numa_bind_auto": host["key"].get("numa_bind_auto")}
                node = json.dumps(host["node"] | bound)
                logger.info("compass laws predict node and cards: %s", node)
                if short := [k for k, v in host["laws"].items() if laws.LOOP not in v]:
                    logger.warning(
                        "host.laws states no %s for %s: charged 0 s",
                        laws.LOOP,
                        ", ".join(short),
                    )
        if self.cache_config.kv_cache_memory_bytes:
            return self.cache_config.kv_cache_memory_bytes
        held, self.after_warmup = memory.readings(
            self.run, self.vllm_config, coords, self.model
        )
        readings = device_readings(
            self.machine,
            memory=held,
            tp_width=self.parallel_config.tensor_parallel_size,
            model=ModelTerms.from_tree(self.model, activations=held.activations()),
            # ATOM's estimate, not vLLM's: the pool is taken off below.
            cudagraph_overhead=graph_pool.reserves(enforce_eager=True),
        )
        pool = graph_pool.predicts(held)
        logger.info("%s\n%s", readings, pool)
        util = self.cache_config.resolved_gpu_memory_utilization
        self.requested = requested = math.ceil(readings.total.total * util)
        taken = readings.peak_torch.total + readings.non_torch.total
        return requested - taken - (pool.total if pool else 0)

    def initialize_from_config(self, kv_cache_config) -> None:
        # No cache is allocated: the scheduler's block table is the KV state. A
        # prefill-decode run's server builds its connector's worker half here,
        # `kv.standin`, which holds nothing either; no step calls it.
        from vllm.distributed.kv_transfer import kv_transfer_state

        kv_transfer_state.ensure_kv_transfer_initialized(
            self.vllm_config, kv_cache_config
        )
        self.kv_cache_config = kv_cache_config

    def get_kv_connector_handshake_metadata(self) -> None:
        return None  # no KV moves, so a peer has nothing to connect to

    def compile_or_warm_up_model(self) -> CompilationTimes:
        """Nothing is warmed up: an extensible KV cache gets the blocks vLLM fits in
        the memory the readings hold as free after warmup."""
        if not self.cache_config.enable_extensible_kv_cache:
            return CompilationTimes(0.0, 0.0)
        terms = dict(self.after_warmup)
        # The cache's buffer is device memory, of which its sizing reads this alone.
        buffer = SimpleNamespace(granularity=terms.pop("granularity"))
        extensible_kv_cache.ExtensibleTensor = lambda *_, **__: buffer
        cache = extensible_kv_cache.ExtensibleKVCache(
            self.kv_cache_config,
            torch.device("cpu"),
            self.cache_config.get_resolved_kv_cache_layout(),
        )
        blocks = cache.blocks_within(
            extensible_kv_cache.measure_kv_cache_bytes(
                requested_memory=self.requested, **terms
            )
        )
        logger.info(
            "%d KV cache blocks fit in the memory the readings hold after warmup, %s",
            blocks,
            self.after_warmup,
        )
        return CompilationTimes(0.0, 0.0, num_kv_blocks=blocks)

    def extend_kv_cache(self, num_blocks: int) -> None:
        """No cache is allocated, so none grows."""

    def get_supported_tasks(self):
        return ("generate",)

    def take_draft_token_ids(self):
        return None

    def execute_model(self, scheduler_output):
        """Price the step; its output is `sample_tokens`'."""
        # vLLM's multiprocess executor raises a refusal once `sample_tokens` gives None.
        self.step = None
        if scheduler_output.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT
        for new in scheduler_output.scheduled_new_reqs:
            for name in ("prompt_logprobs", "prompt_logprob_token_ids"):
                if getattr(new.sampling_params, name) is not None:
                    raise ValueError(
                        f"{name}: request {new.req_id} asks for its prompt's logprobs, "
                        "and the vLLM worker prices no LM head over a prompt's rows"
                    )
        view = project.batch_view(scheduler_output, self.lens, self.asks, self.graphs)
        logs = self.rank % self.vllm_config.parallel_config.tensor_parallel_size == 0
        rows = project.scheduled(scheduler_output)
        rows = [(*r, self.asks[r[0]]) if r[0] in self.asks else r for r in rows]
        law = getattr(self.backend, "law", None)
        if law and not law.mixed and view.prefill and view.decode:
            raise ValueError(
                f"{STEP_LAW} has no prefill vector over decode rows, which a step "
                "mixing prefill and decode rows is priced by"
            )
        sampled = [
            [self.token] if s else []
            for s in project.sampled(scheduler_output, self.lens)
        ]
        n = len(sampled)
        cost = self.backend.price(view)
        beyond = {t.provenance.source for t in cost.terms if t.provenance.extrapolated}
        if logs and beyond:
            logger.info("compass step extrapolated: %s", ", ".join(sorted(beyond)))
        longest = max(row.context_tokens for row in view.requests)
        ones = any(row.query_tokens == 1 for row in view.requests)
        if self.paged and logs and law and ones and longest > PAGED_CONTEXT:
            self.paged = False
            logger.warning(
                "compass step priced far too low, at %.1f ms, as is each later one like "
                "it: its longest context is %d tokens, and past %d vLLM decodes by a "
                "slower attention kernel, which the laws do not price",
                cost.seconds * 1e3,
                longest,
                PAGED_CONTEXT,
            )
        self.step = Priced(
            list(scheduler_output.num_scheduled_tokens),
            sampled,
            # A row a request, which vLLM reads for those that ask for logprobs.
            logprobs=LogprobsLists(
                np.full((n, 1), self.token), np.zeros((n, 1)), np.ones(n, int)
            ),
            seconds=cost.seconds,
            batch=rows,
        )
        return None

    def sample_tokens(self, grammar_output) -> Priced:
        return self.step
