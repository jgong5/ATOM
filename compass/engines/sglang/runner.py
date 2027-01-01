# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's model worker on a simulated run, which `plugin.general` makes the
scheduler build in place of SGLang's own.

It builds the model on the meta device and reads no weight, sizes the KV pool
by SGLang's own arithmetic over its rank's memory readings, and charges each
step what the run's backend prices off the scheduled batch on its DP rank's LP
clock; a rank past TP rank 0 steps with its rank 0, which charges the step
once. It touches no device: the pools are CPU bookkeeping with no KV buffer,
there is no attention backend, and no graph is captured, only its size kept to
price a decode step at.

Under SGLang's overlap schedule the scheduler launches a step before it reads
the last one's result. A step runs after the one before it on the device, and
its result is ready when the clock reaches its end; until then the clock is the
scheduler's. Without that schedule the clock is at the step's end when its
launch returns.

A run that prices by a fitted step law and host law charges the scheduler's own time
too: a pass's ``E`` before its launch, the launch's ``W_launch``, and ``W_post`` once
the step's result is read. A step then starts on an idle device ``W_graph`` into its
launch, where the law states it, and ends no earlier than its launch returns. A pass
that launches nothing takes the ``E`` of an ``idle`` one, but on a server with nothing
to do, which waits on its clock.

A step's tokens are all one id that has text, each of logprob 0.0: a client takes a
reply with no text for a failed one. The output SGLang detokenizes is not the
model's, and only its length, which the scheduler and the client set, is simulated.
"""

import logging
import math
from dataclasses import dataclass
from unittest import mock

import torch
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers import tp_worker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
from sglang.srt.model_executor import model_runner
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    ModelLayerInfo,
)
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    load_kv_cache_scales,
    reserve_rope_cache_for_long_sequences,
    resolve_sliding_window_size,
)
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    get_batch_sizes_to_capture,
)
from sglang.srt.model_loader.loader import _get_quantization_config, _initialize_model
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.runtime_context import (
    attention_backends,
    get_disagg,
    get_exec,
    get_model,
    get_parallel,
    get_schedule,
)

import compass.pricing  # noqa: F401  (registers the backends build_backend reads)
from compass.core import runfile
from compass.core import runtime as clock
from compass.cost.deployment import Deployment
from compass.cost.memory import graph_pool
from compass.cost.memory.readings import ModelTerms, device_readings
from compass.cost.registry import build_backend
from compass.cost.spec.machine import MachineSpec
from compass.cost.work import UNCLASSIFIED
from compass.engines.sglang import laws, project, walk
from compass.engines.sglang.memory import free_bytes, rank_readings
from compass.engines.sglang.plugin import pick_laws
from compass.pricing.step import serve_laws

logger = logging.getLogger("compass")

GIB = 1 << 30


def _least(nbytes: int, distributed: bool, cpu_group) -> float:
    """`nbytes` free, in GiB, as SGLang's `get_available_gpu_memory` reads it:
    when `distributed`, the least over `cpu_group`, in float32."""
    if not distributed:
        return nbytes / GIB
    free = torch.tensor(nbytes, dtype=torch.float32)
    torch.distributed.all_reduce(
        free, op=torch.distributed.ReduceOp.MIN, group=cpu_group
    )
    return free.item() / GIB


@dataclass
class _End:
    """A step's end at `t` on `rt`, in place of the device event that SGLang waits
    for before it reads the step's result. The first read takes the pass's `idle`
    seconds before it, where the pass launched nothing, and its `post` after it."""

    rt: clock.LPRuntime
    t: float
    post: float = 0.0
    idle: float = 0.0

    def synchronize(self) -> None:
        end = max(self.rt.now + self.idle, self.t) + self.post
        self.post = self.idle = 0.0
        if end > self.rt.now:
            self.rt.advance_to(end)


class Priced(GenerationBatchResult):
    """A step's result, ready at its `end`: None on a rank that holds no clock."""

    end = None

    def copy_to_cpu(self, *args, **kwargs) -> None:
        """SGLang's copy, which only the overlap schedule makes, after it sets the
        event that this replaces."""
        super().copy_to_cpu(*args, **kwargs)
        if self.end is not None:
            self.copy_done = self.end


class Worker(tp_worker.TpModelWorker):
    """A scheduler's worker, priced and charged on its DP rank's LP clock."""

    host = None  # its runner's
    last = -math.inf  # the end of the last step launched
    unread = None  # its `_End`
    token = 0  # the id of every sampled token

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.tokenizer is not None:
            decode, ids = self.tokenizer.decode, range(self.model_config.vocab_size)
            self.token = next(
                i for i in ids if decode([i], skip_special_tokens=True).strip()
            )

    def _init_model_runner(self):
        with mock.patch.object(model_runner, "ModelRunner", Runner):
            super()._init_model_runner()
        self.host = self.model_runner.host

    def idle_s(self) -> float:
        """The host's seconds in a pass that launches nothing."""
        return serve_laws.seconds(self.host, "idle", 0, 0)["E"] if self.host else 0.0

    def hold(self) -> None:
        """Charge a pass that neither launches nor reads, for it holds a prefill."""
        if self.host:
            rt = self.model_runner.rt
            rt.advance_to(rt.now + self.idle_s())

    def get_pad_input_ids_func(self):
        return None  # no multimodal input is padded: the meta model has no data

    def forward_batch_generation(self, batch, *args, **kwargs) -> GenerationBatchResult:
        runner = self.model_runner
        rt = runner.rt
        for r in batch.reqs:
            # Where only output logprobs are asked, the start is the prompt's end or -1.
            if r.return_logprob and 0 <= r.logprob_start_len < len(r.origin_input_ids):
                raise ValueError(
                    f"logprob_start_len {r.logprob_start_len}: request {r.rid} asks for "
                    "its prompt's logprobs, and the SGLang runner prices no LM head "
                    "over a prompt's rows"
                )
        if not batch.forward_mode.is_decode():
            starts = batch.extend_logprob_start_lens
            for r, length, start in zip(batch.reqs, batch.extend_lens, starts):
                if r.return_logprob and length - start > 1:
                    raise ValueError(
                        f"return_logprob: request {r.rid} was retracted, and its new "
                        f"prefill reads the LM head over {length - start} rows, of which "
                        "the SGLang runner prices one"
                    )
        n = len(batch.reqs)
        result = Priced(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                next_token_logprobs=torch.zeros(n),
                # A request that decodes in an extend batch has SGLang check for this.
                input_token_logprobs=torch.zeros(0),
            ),
            next_token_ids=torch.full((n,), self.token),
            can_run_cuda_graph=False,
        )
        if rt is not None:
            view = project.batch_view(batch, runner.graphs, runner.pads)
            # A step of no compiled size is eager.
            backend = runner.compiled.get(view.graph_rows, runner.backend)
            cost = backend.price(view)
            host = dict.fromkeys(serve_laws.SEGMENTS, 0.0)
            if self.host:
                kind = laws.step_kind(view.requests, view.graph_rows)
                tokens = sum(r.query_tokens for r in view.requests)
                host = serve_laws.seconds(self.host, kind, tokens, len(view.requests))
                told = {
                    t.provenance.source for t in cost.terms if t.provenance.extrapolated
                }
                if told:
                    logger.info(
                        "compass step extrapolated: %s", ", ".join(sorted(told))
                    )
            launched = rt.now + host["E"]
            returned, self.last = serve_laws.charge(
                launched,
                host["W_launch"],
                cost.seconds,
                self.last,
                host.get(serve_laws.GRAPH, 0.0),
            )
            if returned > rt.now:
                rt.advance_to(returned)
            result.end = _End(rt, self.last, host["W_post"])
            if not self.enable_overlap:
                result.end.synchronize()
                return result
            # The pass that reads the step before launched this one.
            if self.unread:
                self.unread.idle = 0.0
            self.unread, result.end.idle = result.end, self.idle_s()
        return result


class _NoKV(KVCache):
    """The KV cache the allocator is built over: its size, and no buffer."""

    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        layers: int,
        heads: int,
        head_dim: int,
        latent: int = 0,
    ) -> None:
        # KVCache.__init__ is not called: it sets up device memory pools.
        self.size, self.page_size = size, get_schedule().page_size
        self.dtype = self.store_dtype = dtype
        self.device = "cpu"
        self.layer_num, self.start_layer, self.end_layer = layers, 0, layers
        self.head_num, self.head_dim, self.latent = heads, head_dim, latent
        self.mem_usage = 0
        self.cpu_offloading_chunk_size = 8192
        self.layer_transfer_counter = None
        self.enable_custom_mem_pool, self.custom_mem_pool = False, None

    def _none(self, *args):
        raise RuntimeError("a simulated run's KV cache holds no buffer")

    get_key_buffer = get_value_buffer = get_kv_buffer = set_kv_buffer = _none

    def get_cpu_copy(self, *args, **kwargs):
        raise RuntimeError(
            "SGLang retracted a running request, as the decode server's KV pool is "
            "full, and --disaggregation-decode-retraction-backup cpu_tensor, the "
            "default on AMD, copies its KV to the host. A simulated run has no KV to "
            "copy, so it ends here: give the decode server a larger KV pool "
            "(--max-total-tokens, --mem-fraction-static) or fewer requests at once "
            "(--max-running-requests)"
        )

    def get_kv_size_bytes(self):
        return 0, 0

    def get_contiguous_buf_infos(self):
        """SGLang's K, then V, buffer of each layer, or under MLA its one buffer of
        latent and rope, at no address: its size, and its bytes a page, which a
        prefill-decode transfer is priced on."""
        width = self.latent or self.head_num * self.head_dim
        page = self.page_size * width * self.dtype.itemsize
        pages = self.size // self.page_size + 1
        buffers = self.layer_num if self.latent else 2 * self.layer_num
        return [0] * buffers, [pages * page] * buffers, [page] * buffers


class Runner(model_runner.ModelRunner):
    """SGLang's model runner with the model on the meta device and no pool memory."""

    host = None  # the run file's host laws, where it prices by laws
    canary_manager = None
    prefill_aware_swa = False

    @property
    def preloaded_weights_bytes(self) -> int:
        return 0

    def initialize(self):
        self.run, self.rt = runfile.spec(), clock.installed()
        p = get_parallel()
        # A rank past TP rank 0 holds no clock: its rank 0 charges the step.
        if self.run is None or (self.rt is None) != bool(p.tp_rank):
            raise RuntimeError(
                f"{__name__}.Runner simulates a run: set {runfile.ENV} and start "
                "the server with compass's general plugin installed"
            )
        pick_laws(self.run)
        if serve_laws.STEP_LAW in self.run:
            self.host = self.run["host"]["laws"]
        self.machine = MachineSpec.from_mapping(self.run["machine"])
        self.init_memory_saver_adapter()
        self.sampler = None
        self.load_model()
        n = max(
            self.model_config.num_hidden_layers, self.model_config.num_attention_layers
        )
        self.layer_info = ModelLayerInfo(
            start_layer=0, end_layer=n, num_effective_layers=n
        )
        self.configure_kv_cache_dtype()
        prefill, decode = attention_backends()
        if get_exec().deterministic.enable_deterministic_inference:
            prefill = "unified"
        modules = walk.walk(
            self.model,
            self.kv_cache_dtype,
            self.use_mla_backend,
            (prefill, decode),
            *(a in self.machine.value("device.arch") for a in ("gfx95", "gfx1250")),
            get_exec().kernel.enable_lean_attention,
            get_exec().kernel.fp8_gemm_runner_backend,
            get_exec().kernel.enable_fused_qk_norm_rope,
        )
        # A P/D decode server prefills nothing.
        aiter = prefill == "aiter" and get_disagg().disaggregation_mode != "decode"
        for m in modules:
            row = sum(m.dims[2:4])
            if m.kind == "latent_attention" and "aiter" in m.backends and row != 576:
                raise ValueError(
                    "attention backend aiter: its latent attention kernel takes only "
                    f"576-element rows, and this model's are {row}"
                )
            # Sarvam's: aiter raises on its rows, or runs a kernel of other widths on them.
            if aiter and m.kind == "latent_attention" and len(m.dims) == 4:
                raise ValueError(
                    f"{type(self.model).__name__}: attention backend aiter has no "
                    "kernel for its prefills; set --prefill-attention-backend triton"
                )
        unmatched = [m.name for m in modules if m.kind == UNCLASSIFIED]
        if unmatched:
            raise ValueError(
                "the step roofline matches no layer of class "
                + ", ".join(unmatched)
                + "; the SGLang runner refuses the run"
            )
        self.modules, self.backend = modules, self._backend(modules)
        self.decode_cuda_graph_runner = None
        self.attn_backend = None

    def _backend(self, modules):
        # `fuses` stays off, compiled or not: the walk counts what a compiled step fuses.
        hidden = self.model_config.hidden_size
        d = Deployment(machine=self.machine, modules=modules, hidden=hidden)
        return build_backend(self.run, d)

    def load_model(self):
        config = self.model_config
        quant = _get_quantization_config(config, LoadConfig())
        if not getattr(quant, "is_checkpoint_fp8_serialized", True):
            raise ValueError(
                f"--quantization {config.quantization}: SGLang converts the "
                "weights to fp8 after loading them, which the SGLang runner does not price"
            )
        # On an AMD GPU SGLang keeps the rotary table FP32; with no GPU to see, this
        # switch does, so the meta build holds the buffers the rank does.
        rope = envs.SGLANG_ROPE_CACHE_FP32.override(True)
        # Under `--rl-on-policy-target` it moves the frequencies there from the CPU.
        cuda = mock.patch.object(torch.Tensor, "cuda", lambda t: t.to("meta"))
        with rope, cuda, set_default_torch_dtype(config.dtype), torch.device("meta"):
            self.model = _initialize_model(config, LoadConfig(), quant)
            # As SGLang's own load ends: the table grown past the context.
            reserve_rope_cache_for_long_sequences(self.model, config)
        # `--quantization-param-path`'s, which an fp8 KV write is priced with.
        kv = get_model().kv_cache_dtype
        load_kv_cache_scales(model=self.model, kv_cache_dtype=kv, device="meta")
        self.loader = None
        self.sliding_window_size = resolve_sliding_window_size(self.model, config)
        self.dtype = config.dtype
        self.weight_load_mem_usage = 0

    def alloc_memory_pool(self, memory_pool_config=None, *, draft_parallel_layout=None):
        """The pools' sizes by SGLang's arithmetic: the device free before the
        load is this rank's readings' total less ``non_torch``, and after it
        less the meta build's weights and buffers and the load residue too; as
        SGLang's, each is the least over the scheduler's ranks."""
        p = get_parallel()
        memory = rank_readings(
            self.run,
            self.server_args,
            dp_rank=p.dp_rank or 0,
            tp_rank=p.tp_rank,
        )
        model = ModelTerms.from_tree(self.model, activations=memory.activations())
        readings = device_readings(
            self.machine,
            memory=memory,
            tp_width=p.tp_size,
            model=model,
            cudagraph_overhead=graph_pool.reserves(enforce_eager=True),
        )
        logger.info("%s", readings)
        before, after = free_bytes(readings)
        world = p.world_group
        self.pre_model_load_memory = _least(
            before, world.world_size > 1, world.cpu_group
        )
        self.init_kv_cache_configurator(draft_parallel_layout)
        with mock.patch.object(
            kv_cache_configurator,
            "get_available_gpu_memory",
            lambda *a, distributed=False, cpu_group=None, **k: _least(
                after, distributed, cpu_group
            ),
        ):
            config = self.kv_cache_configurator._resolve_memory_pool_config(
                self.pre_model_load_memory
            )
        self.memory_pool_config = config
        self.max_total_num_tokens = config.max_total_num_tokens
        self.max_running_requests = config.max_running_requests
        self.req_to_token_pool = ReqToTokenPool(
            size=self.max_running_requests,
            max_context_len=self.model_config.context_len,
            device="cpu",
            enable_memory_saver=False,
        )
        model_config, latent = self.model_config, 0
        if self.use_mla_backend:
            latent = model_config.kv_lora_rank + model_config.qk_rope_head_dim
        self.token_to_kv_pool = _NoKV(
            self.max_total_num_tokens,
            self.kv_cache_dtype,
            self.layer_info.end_layer,
            model_config.get_num_kv_heads(p.tp_size),
            model_config.head_dim,
            latent,
        )
        pools = self.kv_cache_configurator
        # SGLang's paged allocator warms up any GPU it sees, which this run must not.
        with mock.patch.object(torch.cuda, "is_available", lambda: False):
            self.token_to_kv_pool_allocator = pools._build_token_to_kv_pool_allocator(
                sizes=pools._derive_pool_sizes(config=config),
                token_to_kv_pool=self.token_to_kv_pool,
                is_compressed_kv_model=False,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=None,
            )
        self.init_ngram_embedding_manager()

    def init_attention_backends(self):
        self.attn_backend = None

    def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True):
        self.eager_runner = self.prefill_cuda_graph_runner = None
        self.graph_memory_usage, self.graph_time_usage = {}, {}
        graph = get_exec().graph
        self.pads = not graph.disable_cuda_graph_padding
        if graph.cuda_graph_config.decode.backend == "disabled":
            self.graphs, self.compiled = (), {}
            return
        self.graphs, sizes = get_batch_sizes_to_capture(self)
        self.compiled = {
            n: self._backend(walk.compiled(self.modules, n)) for n in sizes
        }
