# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's clock modules and allow-lists, for `compass.core.hooks.install` and
`python -m compass.tools.clock_scan VLLM_TREE --adapter vllm`.

`CLOCK_MODULES` names each vLLM module whose clock reads, sockets and event
loop take a simulated run's, with the globals `install` rebinds in it; the
general plugin (`compass.engines.vllm.plugin.general`) installs it in every
process vLLM starts. Without a run it rebinds nothing. The API server's loop
is uvloop's: ``vllm serve`` runs it with ``uvloop.run``, which builds and checks
its loop through ``uvloop.Loop``, so that global is the factory rebound.

`ALLOW_FILES` and `ALLOW_SITES` are the reads the scan reports that need no
hook, each with why.
"""

#: Module -> the globals `install` rebinds in it.
CLOCK_MODULES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        (
            "vllm.compilation.backends",
            "vllm.compilation.monitor",
            "vllm.connections",
            "vllm.distributed.ec_transfer.ec_connector.cpu.data.moriio",
            "vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region",
            "vllm.distributed.ec_transfer.ec_connector.cpu.scheduler",
            "vllm.distributed.ec_transfer.ec_connector.cpu.session",
            "vllm.distributed.ec_transfer.ec_connector.mooncake.control",
            "vllm.distributed.ec_transfer.ec_connector.mooncake.reservation",
            "vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler",
            "vllm.distributed.ec_transfer.ec_connector.mooncake.worker",
            "vllm.distributed.ec_transfer.ec_connector.tiering.executor",
            "vllm.distributed.eplb.async_worker",
            "vllm.distributed.eplb.policy_process",
            "vllm.distributed.kv_events",
            "vllm.distributed.kv_transfer.kv_connector.utils",
            "vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils",
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.selective_lease",
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker",
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine",
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler",
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker",
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler",
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker",
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler",
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker",
            "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",
            "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded",
            "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone",
            "vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler",
            "vllm.distributed.utils",
            "vllm.distributed.weight_transfer.sharded_rdt_engine",
            "vllm.distributed.weight_transfer.sharded_rdt_trainer",
            "vllm.distributed.weight_transfer.sparse_disk_engine",
            "vllm.entrypoints.anthropic.protocol",
            "vllm.entrypoints.anthropic.serving",
            "vllm.entrypoints.cli.openai",
            "vllm.entrypoints.cli.preload",
            "vllm.entrypoints.cli.serve",
            "vllm.entrypoints.cohere.serving",
            "vllm.entrypoints.generate.generative_scoring.serving",
            "vllm.entrypoints.generate.structured_decisions.protocol",
            "vllm.entrypoints.launchers.dp_supervisor",
            "vllm.entrypoints.launchers.grpc_server",
            "vllm.entrypoints.openai.chat_completion.batch_serving",
            "vllm.entrypoints.openai.chat_completion.protocol",
            "vllm.entrypoints.openai.chat_completion.serving",
            "vllm.entrypoints.openai.completion.protocol",
            "vllm.entrypoints.openai.completion.serving",
            "vllm.entrypoints.openai.decisions.strategies",
            "vllm.entrypoints.openai.responses.protocol",
            "vllm.entrypoints.openai.responses.serving",
            "vllm.entrypoints.pooling.classify.protocol",
            "vllm.entrypoints.pooling.embed.protocol",
            "vllm.entrypoints.pooling.pooling.protocol",
            "vllm.entrypoints.pooling.scoring.io_processor",
            "vllm.entrypoints.pooling.scoring.protocol",
            "vllm.entrypoints.pooling.token_embed.protocol",
            "vllm.entrypoints.pooling.types",
            "vllm.entrypoints.scale_out.derender.serving",
            "vllm.entrypoints.scale_out.token_in_token_out.serving",
            "vllm.entrypoints.serve.engine.protocol",
            "vllm.entrypoints.speech_to_text.base.serving",
            "vllm.entrypoints.speech_to_text.realtime.metrics",
            "vllm.entrypoints.speech_to_text.realtime.protocol",
            "vllm.entrypoints.speech_to_text.transcription.protocol",
            "vllm.entrypoints.speech_to_text.translation.protocol",
            "vllm.forward_context",
            "vllm.logging_utils.log_time",
            "vllm.model_executor.layers.indexer_topk",
            "vllm.model_executor.model_loader.base_loader",
            "vllm.model_executor.model_loader.default_loader",
            "vllm.model_executor.model_loader.reload.inplace",
            "vllm.model_executor.model_loader.reload.plan",
            "vllm.model_executor.model_loader.sharded_state_loader",
            "vllm.model_executor.model_loader.tensorizer",
            "vllm.model_executor.model_loader.utils",
            "vllm.model_executor.model_loader.weight_cache.daemon",
            "vllm.model_executor.model_loader.weight_cache.ipc_backends.serial_utils",
            "vllm.model_executor.model_loader.weight_cache.ipc_loader",
            "vllm.model_executor.model_loader.weight_cache.transport",
            "vllm.model_executor.model_loader.weight_cache.warmup_cache.compiled",
            "vllm.model_executor.model_loader.weight_cache.weight_seed.core",
            "vllm.model_executor.model_loader.weight_utils",
            "vllm.model_executor.warmup.kernel_warmup",
            "vllm.model_executor.warmup.rocm_segmented_attn_autotune_warmup",
            "vllm.models.muse_spark.amd.muse_moe_runner",
            "vllm.models.muse_spark.amd.ulysses_sp",
            "vllm.models.muse_spark.nvidia.specialized_decode.runtime.flashinfer_ops",
            "vllm.multimodal.media.connector",
            "vllm.multimodal.processing.context",
            "vllm.platforms.rocm_device_memory",
            "vllm.renderers.base",
            "vllm.renderers.online_renderer",
            "vllm.utils.cuda_process_checkpoint",
            "vllm.utils.mem_utils",
            "vllm.utils.watch_dog",
            "vllm.v1.core.kv_cache_metrics",
            "vllm.v1.core.sched.scheduler",
            "vllm.v1.engine",
            "vllm.v1.engine.async_llm",
            "vllm.v1.engine.input_processor",
            "vllm.v1.engine.llm_engine",
            "vllm.v1.executor.abstract",
            "vllm.v1.executor.cuda_checkpoint_executor",
            "vllm.v1.executor.ray_utils",
            "vllm.v1.fault_tolerance.engine_core_sentinel",
            "vllm.v1.hisparse.runtime",
            "vllm.v1.kv_offload.cpu.gpu_worker",
            "vllm.v1.kv_offload.cpu.retention",
            "vllm.v1.kv_offload.cpu.shared_offload_region",
            "vllm.v1.kv_offload.fs.worker",
            "vllm.v1.kv_offload.tiering.backpressure",
            "vllm.v1.kv_offload.tiering.fs.thread_pool",
            "vllm.v1.kv_offload.tiering.kvcr.manager",
            "vllm.v1.kv_offload.tiering.manager",
            "vllm.v1.kv_offload.tiering.metrics",
            "vllm.v1.kv_offload.tiering.obj.manager",
            "vllm.v1.kv_offload.tiering.p2p.manager",
            "vllm.v1.kv_offload.tiering.p2p.session.client",
            "vllm.v1.kv_offload.tiering.p2p.session.server",
            "vllm.v1.kv_offload.tiering.p2p.session.session",
            "vllm.v1.metrics.loggers",
            "vllm.v1.metrics.perf",
            "vllm.v1.metrics.ray_wrappers",
            "vllm.v1.metrics.stats",
            "vllm.v1.request",
            "vllm.v1.spec_decode.metrics",
            "vllm.v1.worker.cpu.encoder_runner",
            "vllm.v1.worker.cpu.standalone_model_runner",
            "vllm.v1.worker.gpu.kv_connector",
            "vllm.v1.worker.gpu.mm.encoder_runner",
            "vllm.v1.worker.gpu.model_runner",
            "vllm.v1.worker.gpu_worker",
            "vllm.v1.worker.mm_encoder_model_runner",
        ),
        ("time",),
    ),
    "vllm.entrypoints.rl.online.metrics": ("perf_counter",),
    "vllm.entrypoints.serve.dev.sleep.metrics": ("perf_counter",),
    "vllm.v1.kv_offload.cpu.manager": ("monotonic",),
    # Records stamped with the calendar time: a snapshot manifest's `created_at`
    # and a usage report's timestamp.
    "vllm.snapshot.runtime": ("time", "datetime"),
    "vllm.usage.usage_lib": ("time", "datetime"),
    # The engine core's input and output sockets, the coordinator's, and the
    # client's; the API server's own are zmq.asyncio's.
    "vllm.v1.engine.core": ("time", "zmq"),
    "vllm.v1.engine.coordinator": ("time", "zmq"),
    "vllm.v1.engine.core_client": ("zmq",),
    "uvloop": ("Loop",),
}

_BENCH = (
    "vLLM's benchmark client, which measures a server from its own process; a "
    "simulated run's client is its traffic LP"
)
#: Files whose real-clock reads are deliberate, and why.
ALLOW_FILES: dict[str, str] = dict.fromkeys(
    (
        "vllm/benchmarks/forward/capture.py",
        "vllm/benchmarks/forward/pipeline.py",
        "vllm/benchmarks/latency.py",
        "vllm/benchmarks/lib/endpoint_request_func.py",
        "vllm/benchmarks/lib/ready_checker.py",
        "vllm/benchmarks/mm_processor.py",
        "vllm/benchmarks/serve.py",
        "vllm/benchmarks/startup.py",
        "vllm/benchmarks/sweep/serve.py",
        "vllm/benchmarks/sweep/server.py",
        "vllm/benchmarks/sweep/startup.py",
        "vllm/benchmarks/throughput.py",
    ),
    _BENCH,
)

_LOG = "times a debug log line; no simulated time reads it"
_STAMP = "a calendar stamp in a name, which a run clock would repeat across runs"
_FLYDSL = "times a FlyDSL kernel build, which a simulated run never compiles"
_SHUTDOWN = (
    "the wall-time grace a shutdown gives a child process to exit, which comes before "
    "the run starts or after its +inf grant, where the run's clock times no wait"
)
_RPC = (
    "times a wait on a TP worker in wall time: the worker holds no clock, and the engine "
    "LP's stands still while its engine core waits"
)
_TIERING = (
    "a tiered KV offload's job, which only vLLM's OffloadingConnector makes; a "
    "simulated run refuses it, from --kv-transfer-config or --kv-offloading-size "
    "(compass.engines.vllm.kv.serve_side)"
)
# fmt: off
_KEPT_REAL = (
    ("vllm/logger.py", "_trace_calls", "datetime.datetime.now",
     "a call-trace log line of an unhooked module", 1),
    ("vllm/compilation/passes/vllm_inductor_pass.py", "begin", "time.perf_counter_ns", _LOG, 1),
    ("vllm/compilation/passes/vllm_inductor_pass.py", "end_and_log", "time.perf_counter_ns",
     _LOG, 1),
    ("vllm/utils/gc_utils.py", "__init__", "time.monotonic_ns", _LOG, 1),
    ("vllm/utils/gc_utils.py", "handle", "time.monotonic_ns", _LOG, 2),
    ("vllm/config/vllm.py", "enable_trace_function_call_for_thread", "datetime.datetime.now",
     _STAMP, 1),
    ("vllm/config/vllm.py", "__post_init__", "time.time_ns", _STAMP, 1),
    ("vllm/entrypoints/openai/parser/harmony_utils.py", "get_system_message",
     "datetime.datetime.now", "the date a gpt-oss system prompt states: prompt text", 1),
    *(("vllm/distributed/device_communicators/shm_broadcast.py", scope,
       "time.monotonic", _RPC, count)
      for scope, count in (("__init__", 2), ("record_read", 1), ("wait", 1),
                           ("acquire_write", 2), ("timeout_ms", 1), ("should_warn", 1))),
    ("vllm/distributed/device_communicators/shm_broadcast.py", "spin_until_readable",
     "time.monotonic",
     "an engine core calls it for a step whose output has a `poll`; `plugin._Whole` has none", 1),
    ("vllm/v1/attention/ops/flydsl_turboquant_decode.py", "_get_kernel", "time.perf_counter",
     _FLYDSL, 2),
    ("vllm/v1/attention/ops/flydsl_ultraquant_decode.py", "_get_kernel", "time.perf_counter",
     _FLYDSL, 2),
    ("vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_common.py", "WriteTask",
     "time.perf_counter", ("a KV write of MoRI-IO's WRITE mode, which a simulated run "
     "refuses (compass.engines.vllm.kv.serve_side)"), 1),
    ("vllm/v1/kv_offload/tiering/base.py", "TransferJob", "time.monotonic", _TIERING, 1),
    ("vllm/v1/kv_offload/tiering/p2p/manager.py", "_UnboundStoreBatch", "time.monotonic",
     _TIERING, 1),
    ("vllm/v1/executor/multiproc_executor.py", "collective_rpc", "time.monotonic", _RPC, 1),
    ("vllm/v1/executor/multiproc_executor.py", "get_response", "time.monotonic", _RPC, 1),
    ("vllm/v1/executor/multiproc_executor.py", "wait_for_termination", "time.time",
     _SHUTDOWN, 2),
    ("vllm/v1/utils.py", "shutdown", "time.monotonic", _SHUTDOWN, 2),
    ("vllm/v1/utils.py", "_shutdown_subprocesses", "time.monotonic", _SHUTDOWN, 2),
)
# fmt: on
ALLOW_SITES: dict[tuple[str, str, str], tuple[str, int]] = {
    (path, scope, call): (why, count) for path, scope, call, why, count in _KEPT_REAL
}
