# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's clock modules and allow-lists, for `compass.core.hooks.install` and
`python -m compass.tools.clock_scan SGLANG_TREE --adapter sglang`.

`CLOCK_MODULES` names each SGLang module whose clock reads, sockets and event
loop take a simulated run's, with the globals `install` rebinds in it; the
general plugin (`compass.engines.sglang.plugin.general`) installs it in every
process SGLang starts. Without a run it rebinds nothing. The HTTP server's loop
is uvloop's whichever way it starts: uvicorn's ``loop="uvloop"``, ``uvloop.run``
and the ``uvloop.EventLoopPolicy`` set at import all build their loop through
``uvloop.Loop``, so that global is the factory rebound.

`ALLOW_FILES` and `ALLOW_SITES` are the reads the scan reports that need no
hook, each with why.
"""

#: Module -> the globals `install` rebinds in it.
CLOCK_MODULES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        (
            "sglang.srt.checkpoint_engine.update",
            "sglang.srt.compilation.backend",
            "sglang.srt.constrained.base_grammar_backend",
            "sglang.srt.constrained.grammar_manager",
            "sglang.srt.debug_utils.dumper",
            "sglang.srt.disaggregation.common.bootstrap",
            "sglang.srt.disaggregation.common.conn",
            "sglang.srt.disaggregation.common.staging_handler",
            "sglang.srt.disaggregation.decode",
            "sglang.srt.disaggregation.decode_kvcache_offload_manager",
            "sglang.srt.disaggregation.encoder.http_server",
            "sglang.srt.disaggregation.encoder.receiver",
            "sglang.srt.disaggregation.encoder.runtime",
            "sglang.srt.disaggregation.encoder.server",
            "sglang.srt.disaggregation.fake.conn",
            "sglang.srt.disaggregation.kv_events",
            "sglang.srt.disaggregation.mooncake.conn",
            "sglang.srt.disaggregation.mori.conn",
            "sglang.srt.disaggregation.nixl.conn",
            "sglang.srt.disaggregation.utils",
            "sglang.srt.distributed.bootstrap",
            "sglang.srt.distributed.device_communicators.gated_transfer",
            "sglang.srt.distributed.device_communicators.shm_broadcast",
            "sglang.srt.distributed.gated_launch",
            "sglang.srt.distributed.utils",
            "sglang.srt.elastic_ep.elastic_ep",
            "sglang.srt.elastic_ep.expert_backup_client",
            "sglang.srt.entrypoints.engine",
            "sglang.srt.entrypoints.http_server",
            "sglang.srt.entrypoints.http_server_engine",
            "sglang.srt.entrypoints.openai.protocol",
            "sglang.srt.entrypoints.openai.serving_chat",
            "sglang.srt.entrypoints.openai.serving_classify",
            "sglang.srt.entrypoints.openai.serving_completions",
            "sglang.srt.entrypoints.openai.serving_responses",
            "sglang.srt.entrypoints.openai.serving_transcription",
            "sglang.srt.eplb.eplb_manager",
            "sglang.srt.eplb.expert_distribution",
            "sglang.srt.hardware_backend.mlx.model_runner",
            "sglang.srt.kernel_plugins.amd.binding",
            "sglang.srt.kernel_plugins.nvidia.binding",
            "sglang.srt.layers.attention.linear.gdn_backend",
            "sglang.srt.layers.communication.kda_dwdp.store",
            "sglang.srt.layers.deep_gemm_wrapper.compile_utils",
            "sglang.srt.layers.engram",
            "sglang.srt.layers.moe.paged_experts.expert_cache",
            "sglang.srt.layers.quantization.unquant",
            "sglang.srt.lora.eviction_policy",
            "sglang.srt.lora.lora_drainer",
            "sglang.srt.managers.cache_controller",
            "sglang.srt.managers.prefill_delayer",
            "sglang.srt.managers.scheduler",
            "sglang.srt.managers.scheduler_components.dp_attn",
            "sglang.srt.managers.scheduler_components.dynamic_chunk_sizer",
            "sglang.srt.managers.scheduler_components.flush_wrapper",
            "sglang.srt.managers.scheduler_components.gc_freezer",
            "sglang.srt.managers.scheduler_components.kv_events_publisher",
            "sglang.srt.managers.scheduler_components.load_inquirer",
            "sglang.srt.managers.scheduler_components.load_publisher",
            "sglang.srt.managers.scheduler_components.metrics_reporter",
            "sglang.srt.managers.scheduler_components.output_streamer",
            "sglang.srt.managers.scheduler_components.pause_state",
            "sglang.srt.managers.scheduler_components.profiler_manager",
            "sglang.srt.managers.scheduler_components.shm_tag_exchange",
            "sglang.srt.managers.scheduler_components.weight_updater",
            "sglang.srt.managers.tokenizer_control_mixin",
            "sglang.srt.managers.tokenizer_manager",
            "sglang.srt.mem_cache.base_prefix_cache",
            "sglang.srt.mem_cache.embedding_cache_controller",
            "sglang.srt.mem_cache.hicache_storage",
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller",
            "sglang.srt.mem_cache.memory_pool",
            "sglang.srt.mem_cache.pool_host.common",
            "sglang.srt.mem_cache.radix_cache",
            "sglang.srt.mem_cache.storage.eic.eic_storage",
            "sglang.srt.mem_cache.storage.fast_file.fast_file_store",
            "sglang.srt.mem_cache.storage.fast_file.lru_file_evictor",
            "sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs",
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store",
            "sglang.srt.mem_cache.storage.nixl.hicache_nixl",
            "sglang.srt.mem_cache.storage.nixl.nixl_cleaner",
            "sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store",
            "sglang.srt.mem_cache.unified_cache.unified_cache_linker",
            "sglang.srt.mem_cache.unified_radix_cache",
            "sglang.srt.model_executor.model_runner",
            "sglang.srt.model_executor.model_runner_components.cuda_graph_setup",
            "sglang.srt.model_executor.model_runner_components.startup_weight_load",
            "sglang.srt.model_executor.runner.row_bucket_graph_runner",
            "sglang.srt.model_executor.weight_checker",
            "sglang.srt.model_loader.expert_pack.build",
            "sglang.srt.model_loader.expert_pack_loader",
            "sglang.srt.model_loader.expert_pack.validate",
            "sglang.srt.model_loader.loader",
            "sglang.srt.model_loader.remote_instance_weight_loader_utils",
            "sglang.srt.models.deepseek_v4",
            "sglang.srt.models.unlimited_ocr_v2_support.chat",
            "sglang.srt.multimodal.media_io",
            "sglang.srt.multimodal.processors.dots_note_omni",
            "sglang.srt.multimodal.processors.interns1pro",
            "sglang.srt.multimodal.processors.mimo_audio",
            "sglang.srt.multimodal.processors.qwen_vl",
            "sglang.srt.multimodal.qwen_vl_media_processing",
            "sglang.srt.multimodal.transport.receive_budget",
            "sglang.srt.observability.forward_pass_metrics",
            "sglang.srt.observability.func_timer",
            "sglang.srt.observability.metrics_collector",
            "sglang.srt.observability.mooncake_trace",
            "sglang.srt.observability.profile_utils",
            "sglang.srt.observability.ray_wrappers",
            "sglang.srt.observability.request_dump",
            "sglang.srt.observability.scheduler_stage_metrics",
            # The async trace exporter is a spawned process that loads no
            # plugin, so its own reads stay real.
            "sglang.srt.observability.trace",
            "sglang.srt.observability.trace_async",
            "sglang.srt.rocm_muse_spark.expert_placement",
            "sglang.srt.rust_server.server",
            "sglang.srt.rust_server.shutdown",
            "sglang.srt.session.session_controller",
            "sglang.srt.speculative.dspark_components.dspark_draft_sampler",
            "sglang.srt.speculative.dspark_components.dspark_observability",
            "sglang.srt.speculative.eagle_worker_v2",
            "sglang.srt.speculative.frozen_kv_mtp_worker_v2",
            "sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner",
            "sglang.srt.speculative.multi_layer_eagle_worker_v2",
            "sglang.srt.speculative.spec_utils",
            "sglang.srt.speculative.uno_worker_v2",
            "sglang.srt.utils.cudacore_pyspy_dump_utils",
            "sglang.srt.utils.cuda_vmm_utils",
            "sglang.srt.utils.gc_utils",
            "sglang.srt.utils.numa_utils",
            "sglang.srt.utils.poll_timer",
            "sglang.srt.utils.scheduler_status_logger",
            "sglang.srt.utils.watchdog",
            "sglang.srt.weight_cache.daemon",
            "sglang.srt.weight_cache.ipc_loader",
        ),
        ("time",),
    ),
    # Aliases of `time.time` and `time.perf_counter` that other modules import.
    "sglang.srt.observability.req_time_stats": ("time", "real_time", "monotonic_time"),
    "sglang.srt.entrypoints.openai.serving_base": ("monotonic_time",),
    "sglang.srt.entrypoints.anthropic.serving": ("monotonic_time",),
    "sglang.srt.mem_cache.kv.alloc.band": ("_time_mod",),
    # Request records stamped with the calendar time: an Ollama reply's
    # `created_at` and `/v1/loads`'s `timestamp`.
    "sglang.srt.entrypoints.ollama.serving": ("time", "datetime"),
    "sglang.srt.entrypoints.v1_loads": ("time", "datetime"),
    # The tokenizer's, detokenizer's, schedulers' and DP controller's sockets,
    # and the poller an idle scheduler sleeps on.
    "sglang.srt.managers.tokenizer_manager": ("time", "zmq"),
    "sglang.srt.managers.detokenizer_manager": ("zmq",),
    "sglang.srt.managers.data_parallel_controller": ("time", "zmq"),
    "sglang.srt.managers.scheduler_components.ipc_channels": ("zmq",),
    "sglang.srt.managers.scheduler_components.idle_sleeper": ("zmq", "real_time"),
    "uvloop": ("Loop",),
}

_TEST = "SGLang's tests and test kits, which a served model never imports"
_BENCH = (
    "SGLang's benchmark clients, which measure a server from their own process; "
    "a simulated run's client is its traffic LP"
)
_DIFFUSION = "the diffusion runtime, which an LLM server never starts"
_CLIENT = "a client of a running server, timing its own waits on it"
#: Files whose real-clock reads are deliberate, and why.
ALLOW_FILES: dict[str, str] = {
    **dict.fromkeys(
        (
            "sglang/multimodal_gen/test/runner/diffusion_suite_runner.py",
            "sglang/multimodal_gen/test/runner/pytest_runner.py",
            "sglang/multimodal_gen/test/server/ascend/test_glm_image_distributed.py",
            "sglang/multimodal_gen/test/server/common/slack.py",
            "sglang/multimodal_gen/test/server/realtime_consistency.py",
            "sglang/multimodal_gen/test/server/test_request_logger.py",
            "sglang/multimodal_gen/test/server/test_server_common.py",
            "sglang/multimodal_gen/test/server/test_server_kandinsky6.py",
            "sglang/multimodal_gen/test/server/test_server_kandinsky6_sr.py",
            "sglang/multimodal_gen/test/server/test_server_utils.py",
            "sglang/multimodal_gen/test/single_test_file/test_disagg_server.py",
            "sglang/multimodal_gen/test/single_test_file/test_dp_serving_2_gpu.py",
            "sglang/multimodal_gen/test/single_test_file/test_pi05_e2e.py",
            "sglang/multimodal_gen/test/test_utils.py",
            "sglang/multimodal_gen/test/unit/manual/check_minimax_h3_tp_loading.py",
            "sglang/multimodal_gen/test/unit/realtime/test_realtime_runtime.py",
            "sglang/multimodal_gen/test/unit/test_async_output_save.py",
            "sglang/multimodal_gen/test/unit/test_disagg_orchestration.py",
            "sglang/multimodal_gen/test/unit/test_performance_failure_policy.py",
            "sglang/multimodal_gen/test/unit/test_request_cancel.py",
            "sglang/multimodal_gen/test/unit/test_sensenova_u1.py",
            "sglang/multimodal_gen/test/unit/test_suite_partitioning.py",
            "sglang/test/ascend/disaggregation_utils.py",
            "sglang/test/ascend/e2e/run_npu_e2e_test.py",
            "sglang/test/ascend/e2e/test_npu_accuracy_utils.py",
            "sglang/test/ascend/e2e/test_npu_multi_node_utils.py",
            "sglang/test/ascend/e2e/test_npu_performance_utils.py",
            "sglang/test/ascend/test_ascend_utils.py",
            "sglang/test/ascend/test_npu_logging.py",
            "sglang/test/ascend/test_npu_rl_utils.py",
            "sglang/test/cache_consistency_jitter.py",
            "sglang/test/chunked_prefill_test_utils.py",
            "sglang/test/ci/ci_utils.py",
            "sglang/test/ci/fork_test_worker.py",
            "sglang/test/cuda_graph_lifetime/harness.py",
            "sglang/test/cuda_graph_lifetime/tracer.py",
            "sglang/test/few_shot_gsm8k.py",
            "sglang/test/hicache_xpu_common.py",
            "sglang/test/kits/bcg_lora_kit.py",
            "sglang/test/kits/cache_hit_kit.py",
            "sglang/test/kits/fwd_occupancy_kit.py",
            "sglang/test/kits/unified_radix_cache/storage.py",
            "sglang/test/kl_test_utils.py",
            "sglang/test/manual/disaggregation/test_chunked_prefill_abort.py",
            "sglang/test/manual/disaggregation/test_disaggregation_chunked_prefill_abort.py",
            "sglang/test/manual/disaggregation/test_disaggregation_peer_liveness_abort.py",
            "sglang/test/mooncake_utils.py",
            "sglang/test/nightly_utils.py",
            "sglang/test/precision_baseline_store.py",
            "sglang/test/run_eval.py",
            "sglang/test/scripted_runtime/http_server.py",
            "sglang/test/scripted_runtime/scheduler_hook.py",
            "sglang/test/scripted_runtime/tokenizer_recv_proxy.py",
            "sglang/test/test_utils.py",
        ),
        _TEST,
    ),
    **dict.fromkeys(
        (
            "sglang/benchmark/datasets/generated_shared_prefix.py",
            "sglang/benchmark/datasets/mooncake.py",
            "sglang/benchmark/dspark_sps_profiler.py",
            "sglang/benchmark/endpoint.py",
            "sglang/benchmark/offline_throughput.py",
            "sglang/benchmark/one_batch.py",
            "sglang/benchmark/one_batch_server.py",
            "sglang/benchmark/serving.py",
            "sglang/kernels/aot/benchmark/bench_amd_deterministic_allreduce.py",
            "sglang/kernels/aot/benchmark/bench_mrope.py",
            "sglang/kernels/jit/benchmark/marker/record.py",
            "sglang/multimodal_gen/.agents/skills/sglang-diffusion-benchmark-profile/scripts/bench_diffusion_denoise.py",
            "sglang/multimodal_gen/benchmarks/bench_flux3_action.py",
            "sglang/multimodal_gen/benchmarks/bench_offline_throughput.py",
            "sglang/multimodal_gen/benchmarks/bench_pi05_openpi.py",
            "sglang/multimodal_gen/benchmarks/bench_serving.py",
            "sglang/multimodal_gen/benchmarks/compare_perf.py",
        ),
        _BENCH,
    ),
    **dict.fromkeys(
        (
            "sglang/multimodal_gen/apps/ComfyUI_SGLDiffusion/core/server_api.py",
            "sglang/multimodal_gen/runtime/disaggregation/metrics.py",
            "sglang/multimodal_gen/runtime/disaggregation/orchestrator.py",
            "sglang/multimodal_gen/runtime/disaggregation/request_state.py",
            "sglang/multimodal_gen/runtime/disaggregation/scheduler_mixin.py",
            "sglang/multimodal_gen/runtime/distributed/utils.py",
            "sglang/multimodal_gen/runtime/entrypoints/action/protocol.py",
            "sglang/multimodal_gen/runtime/entrypoints/action/ws_utils.py",
            "sglang/multimodal_gen/runtime/entrypoints/diffusion_generator.py",
            "sglang/multimodal_gen/runtime/entrypoints/http_server.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/common_api.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/image_api.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/mesh_api.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/protocol.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/realtime/realtime_video_api.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/realtime/timer.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/utils.py",
            "sglang/multimodal_gen/runtime/entrypoints/openai/video_api.py",
            "sglang/multimodal_gen/runtime/launch_server.py",
            "sglang/multimodal_gen/runtime/layers/quantization/convrot_int8_jit.py",
            "sglang/multimodal_gen/runtime/managers/gpu_worker.py",
            "sglang/multimodal_gen/runtime/managers/memory_managers/layerwise_offload.py",
            "sglang/multimodal_gen/runtime/managers/pi05_segment_scheduler.py",
            "sglang/multimodal_gen/runtime/managers/request_gc.py",
            "sglang/multimodal_gen/runtime/managers/scheduler.py",
            "sglang/multimodal_gen/runtime/observability/metrics.py",
            "sglang/multimodal_gen/runtime/pipelines_core/executors/pipeline_executor.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/denoising_dmd.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/flux3_action.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/glm_image.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/praxis.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/sana_wm/base.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/sana_wm/streaming.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/sana_wm/streaming_refiner.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/progressive_resolution/denoising.py",
            "sglang/multimodal_gen/runtime/pipelines_core/stages/vla.py",
            "sglang/multimodal_gen/runtime/postprocess/realesrgan_upscaler.py",
            "sglang/multimodal_gen/runtime/postprocess/rife_interpolator.py",
            "sglang/multimodal_gen/runtime/realtime/video.py",
            "sglang/multimodal_gen/runtime/scheduler_client.py",
            "sglang/multimodal_gen/runtime/utils/logging_utils.py",
            "sglang/multimodal_gen/runtime/utils/perf_logger.py",
        ),
        _DIFFUSION,
    ),
    **dict.fromkeys(
        (
            "sglang/lang/backend/runtime_endpoint.py",
            "sglang/profiler.py",
            "sglang/utils.py",
        ),
        _CLIENT,
    ),
    "sglang/srt/mem_cache/storage/tensorcast_store/test_tensorcast_store.py": _TEST,
    "sglang/compile_deep_gemm.py": (
        "an offline tool that starts a server to fill DeepGEMM's kernel cache"
    ),
    "sglang/kernels/jit/cute_aot_cache.py": "the deadline of a real file-lock wait",
    "sglang/kernels/kernel_api_logging.py": "calendar stamps in kernel API logs",
    "sglang/srt/entrypoints/openai/parallel_prompt_encode.py": (
        "compares the CPU time and wall time of a real tokenizer batch to tell "
        "whether it ran in parallel"
    ),
    "sglang/srt/mem_cache/storage/simm/hicache_simm.py": (
        "measures the process's own storage I/O for a profile log line; the run "
        "does not price it"
    ),
}

_OWN_WORK = (
    "measures the process's own work (a compile pass, a file read) for a log "
    "line; the run does not model it"
)
_STAMP = "a calendar stamp in a file name, which a run clock would repeat across runs"
_OFFLINE = "an offline tool's manifest; no served process imports the module"
_IO = (
    "the deadline or duration of a real transfer the process itself makes; the "
    "run does not price it"
)
_CPU = "host CPU time, which the run does not model"
_DIFFUSION_FILE = f"names an output file of {_DIFFUSION}"
_OFFSET = (
    "the offset of the wall clock from perf_counter, which calibrate_time_diff "
    "retakes as each request's time stats are made"
)
# fmt: off
_KEPT_REAL = (
    ("sglang/srt/compilation/inductor_pass.py", "begin", "time.perf_counter_ns",
     _OWN_WORK, 1),
    ("sglang/srt/compilation/inductor_pass.py", "end_and_log", "time.perf_counter_ns",
     _OWN_WORK, 1),
    ("sglang/srt/utils/log_utils.py", "log_json", "datetime.datetime.now",
     ("a log record of an unhooked module, stamped beside the real asctime "
      "logging puts on every line"), 1),
    ("sglang/srt/utils/process.py", "_wait_for_reap_or_raise", "time.monotonic",
     ("the deadline of a real wait for killed processes to exit, which runs at "
      "shutdown, after the run's +inf grant"), 3),
    ("sglang/srt/model_loader/weight_utils.py", "_run_prefetch", "time.perf_counter",
     _OWN_WORK, 2),
    ("sglang/srt/managers/lpm_opportunity.py", "competition_opportunity", "time.perf_counter",
     ("measures the scheduler's own pass over its queue for the report it returns; "
      "no scheduling choice reads it"), 2),
    ("sglang/srt/managers/prefill_delayer.py", "_State", "time.perf_counter",
     ("a delay's start, bound before the hooks reach the module; a simulated run "
      "passes the run's clock in its place (compass.engines.sglang.plugin._delay_start)"), 1),
    ("sglang/srt/speculative/dspark_components/dspark_observability.py", "__init__",
     "time.monotonic", "stamps DSpark's opt-in info dumps; no simulated time reads them", 1),
    ("sglang/srt/utils/bench_utils.py", "bench_kineto", "time.perf_counter",
     "times real kernels for a benchmark when the profiler returns no table", 2),
    ("sglang/srt/managers/scheduler_components/metrics_reporter.py",
     "start_scheduler_time_accounting", "time.process_time_ns", _CPU, 1),
    ("sglang/srt/managers/scheduler_components/metrics_reporter.py",
     "_record_scheduler_time", "time.process_time_ns", _CPU, 2),
    ("sglang/srt/distributed/device_communicators/tent_transfer_engine.py",
     "_write_and_wait", "time.monotonic_ns", _IO, 1),
    ("sglang/srt/distributed/device_communicators/tent_transfer_engine.py", "_wait_batch",
     "time.monotonic_ns", _IO, 1),
    ("sglang/srt/layers/moe/expert_pack.py", "_read_object_range", "time.perf_counter_ns",
     _IO, 2),
    ("sglang/srt/entrypoints/harmony_utils.py", "get_system_message",
     "datetime.datetime.now", "the date a gpt-oss system prompt states: prompt text", 1),
    ("sglang/srt/managers/tokenizer_manager.py", "dump_requests", "datetime.datetime.now",
     _STAMP, 1),
    *(
        ("sglang/srt/hardware_backend/mlx/profiler.py", scope, "time.time_ns", _STAMP, 1)
        for scope in ("_new_temp_gputrace_path", "_unique_gputrace_path_for_chrome_trace")
    ),
    ("sglang/srt/model_executor/runner/flashinfer_autotune.py", "flashinfer_autotune_context",
     "datetime.datetime.now", _STAMP, 1),
    ("sglang/srt/model_loader/ci_weight_validation.py", "_write_per_run_marker",
     "datetime.datetime.now",
     ("a CI-only run marker, its datetime imported inside the def, out of the "
      "installer's reach"), 1),
    ("sglang/srt/model_loader/expert_pack/build.py", "now", "datetime.datetime.now",
     _OFFLINE, 1),
    ("sglang/srt/model_loader/expert_pack/kimi_ggml.py", "create_manifest",
     "datetime.datetime.now", _OFFLINE, 1),
    ("sglang/srt/observability/request_dump.py", "write_crash_dump", "datetime.datetime.now",
     _STAMP, 1),
    ("sglang/srt/observability/request_metrics_exporter.py", "write_record",
     "datetime.datetime.now", _STAMP, 1),
    ("sglang/multimodal_gen/apps/ComfyUI_SGLDiffusion/utils.py", "get_image_path",
     "time.strftime", _DIFFUSION_FILE, 1),
    *(
        (f"sglang/multimodal_gen/configs/sample/{name}.py", "_set_output_file_name",
         "time.strftime", _DIFFUSION_FILE, count)
        for name, count in (("kandinsky6_sr", 1), ("sampling_params", 2))
    ),
    *(
        ("sglang/srt/observability/req_time_stats.py", "<module>", call, _OFFSET, 1)
        for call in ("time.time", "time.perf_counter")
    ),
)
# fmt: on
ALLOW_SITES: dict[tuple[str, str, str], tuple[str, int]] = {
    (path, scope, call): (why, count) for path, scope, call, why, count in _KEPT_REAL
}
