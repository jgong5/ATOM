# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The memory readings' key of an SGLang server, a rank's readings off the run
file's entry at that key, and the free device memory SGLang reads before and
after its model load, off the rank's device readings, and the environment
a run stands for. It imports no SGLang module."""

import json
import os
import re

import msgspec

from compass.cost.artifacts import Key, Kind, keyed_platform, machine_platform
from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.memory.carried import match
from compass.cost.memory.readings import DeviceReadings, MemoryReadings
from compass.cost.records import _file_digest
from compass.cost.spec.machine import MachineSpec

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"
#: SGLang's arguments the key leaves out, by why another value reads the same free
#: memory. Any other argument off its default is in the key, by its name.
IDLE = frozenset(
    name
    for names in (
        # The key's other fields state them: config.json's digest and the widths.
        "model_path tp_size dp_size",
        # SGLang's arithmetic over the readings takes them.
        "mem_fraction_static max_total_tokens max_running_requests",
        # The rotary table's rows, which the model's own buffers count.
        "context_length",
        # The scheduler and its prefix cache, which start once the pool is sized.
        """chunked_prefill_size max_prefill_tokens prefill_max_requests
        max_queued_requests schedule_policy schedule_conservativeness
        shortest_prefill_aging_factor retraction_policy enable_mixed_chunk
        disable_overlap_schedule scheduler_recv_interval num_continuous_decode_steps
        prefill_decode_interval prefill_decode_interval_min_bs min_free_slots_delay
        enable_priority_scheduling disable_priority_preemption
        default_priority_value abort_on_priority_when_disabled
        schedule_low_priority_values_first priority_scheduling_preemption_threshold
        enable_prefill_delayer prefill_delayer_max_delay_passes
        prefill_delayer_token_usage_low_watermark
        prefill_delayer_forward_passes_buckets prefill_delayer_wait_seconds_buckets
        prefill_delayer_queue_min_ratio prefill_delayer_max_delay_ms
        disable_radix_cache radix_eviction_policy radix_eviction_policy_config
        _radix_eviction_policy_explicitly_set grammar_backend""",
        # The graphs, which are captured once the pool is sized.
        """disable_decode_cuda_graph disable_prefill_cuda_graph
        disable_cuda_graph_padding cuda_graph_backend_decode
        cuda_graph_backend_prefill cuda_graph_bs_decode cuda_graph_bs_prefill
        cuda_graph_max_bs_decode cuda_graph_max_bs_prefill
        cuda_graph_max_seq_len_prefill cuda_graph_prefill_max_context
        enable_profile_cuda_graph enable_cudagraph_gc""",
        # The server's text and HTTP side, which holds no device memory.
        """tokenizer_path tokenizer_mode tokenizer_backend skip_tokenizer_init
        enable_tokenizer_batch_encode disable_tokenizer_batch_decode
        enable_dynamic_batch_tokenizer dynamic_batch_tokenizer_batch_size
        dynamic_batch_tokenizer_batch_timeout chat_template hf_chat_template_name
        trust_request_chat_template default_chat_template_kwargs completion_template
        reasoning_parser strip_thinking_cache enable_strict_thinking
        tool_call_parser tool_server sampling_defaults preferred_sampling_params
        allow_auto_truncate constrained_json_whitespace_pattern
        constrained_json_disable_any_whitespace constrained_json_max_whitespace_cnt
        stream_interval batch_notify_size stream_response_default_include_usage
        incremental_streaming_output return_input_ids return_output_ids
        enable_response_store file_storage_path asr_max_buffer_seconds
        asr_max_concurrent_sessions served_model_name weight_version host port
        fastapi_root_path ssl_keyfile ssl_certfile ssl_ca_certs enable_ssl_refresh
        skip_server_warmup warmups""",
        # Secrets of that side, which an entry must not hold.
        "api_key admin_api_key ssl_keyfile_password",
        # Logs, metrics and traces.
        """log_level log_level_http log_requests log_requests_level log_requests_format
        log_requests_target log_schedule_decisions
        uvicorn_access_log_exclude_prefixes decode_log_interval
        enable_request_time_stats_logging enable_cache_report crash_dump_folder
        enable_metrics enable_mfu_metrics enable_metrics_for_all_schedulers
        extra_metric_labels tokenizer_metrics_custom_labels_header
        tokenizer_metrics_allowed_custom_labels bucket_time_to_first_token
        bucket_inter_token_latency bucket_e2e_request_latency prompt_tokens_buckets
        generation_tokens_buckets export_metrics_to_file export_metrics_to_file_dir
        enable_forward_pass_metrics forward_pass_metrics_worker_id
        forward_pass_metrics_ipc_name kv_events_config load_publish_endpoint
        load_snapshot_publish_interval enable_trace trace_modules
        otlp_traces_endpoint otlp_service_name""",
        # The host's processes and the addresses they meet at.
        """random_seed watchdog_timeout soft_watchdog_timeout sleep_on_idle numa_node
        gc_threshold gc_freeze_on_idle_secs gc_warning_threshold_secs dist_init_addr
        dist_timeout nccl_port gated_launch_port load_balance_method""",
        # Which cards of the platform's one kind the ranks take, and where the
        # weights' files are kept.
        "base_gpu_id gpu_id_step download_dir",
        # A pair's server opens its transfer engine before the first reading, and
        # that holds no device memory; the pools are registered once they are sized.
        """disaggregation_mode disaggregation_bootstrap_port num_reserved_decode_tokens
        disaggregation_decode_polling_interval""",
    )
    for name in names.split()
)
#: The variables SGLang's ROCm image sets to 1 that move a kernel or device memory.
IMAGE_ON = {
    "HIP_FORCE_DEV_KERNARG",
    "HSA_NO_SCRATCH_RECLAIM",
    "SGLANG_MOE_PADDING",
    "SGLANG_ROCM_FUSED_DECODE_MLA",
    "SGLANG_USE_AITER",
}
#: The variables SGLang and AITER read outside SGLang's registry, as a pattern, and
#: the spellings of SGLang's defaults; one not here has to be unset.
READ = "SGLANG_|ROCM_QUICK_REDUCE_|AITER_|CU_NUM$|GPU_ARCHS$"
DEFAULTS = {
    "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": ("1",),
    "ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB": ("0",),
    "ROCM_QUICK_REDUCE_QUANTIZATION": ("none",),
    "SGLANG_AITER_FP8_PREFILL_ATTN": ("1", "true"),
    "SGLANG_DISABLE_AITER_GREEDY_SAMPLE": ("0", "false"),
    "SGLANG_DISABLE_FUSED_AR_QUANT": ("0", "false"),
    "SGLANG_USE_AITER_AR": ("1", "true"),
}
#: The variables, less a leading `SGLANG_`, that move neither, each group with why.
IDLE_ENV = """
    # Settings a run simulates, or refuses by a check of their own.
    RUST_SERVER DISAGGREGATION_.* DISAGG_PREFILL_.* ENABLE_DISAGG_.* SCHEDULER_.*
    PREFILL_DELAYER_.* .*NEW_TOKEN.* RETRACT_DECODE_STEPS REQ_.*_TIMEOUT
    # Set by the adapter, or by SGLang off its arguments, which the key states.
    ENABLE_HEALTH_ENDPOINT_GENERATION LOAD_SNAPSHOT_USE_ZMQ ROPE_CACHE_FP32 RUN_ID
    ENABLE_TORCH_COMPILE ENABLE_DETERMINISTIC_INFERENCE SYMM_MEM_PREALLOC_GB_SIZE
    # The server's text and HTTP side.
    ALLOW_OVERWRITE_LONGER_CONTEXT_LEN .*_KEEP_ALIVE WARMUP_TIMEOUT UVICORN_.*
    ENABLE_REQUEST_.* .*TOKENIZER.* GRAMMAR_.* TOOL_.* .*_API_KEY MAX_THINK_TOKENS
    # Logs, traces and profiles.
    (JIT_)?LOG_.* LOGGING_.* OTLP_.* TRACE_(ASYNC.*|LEVEL) PROFILE_.* .*_DIR
    # The host's addresses, cores and packages, and how the image was built.
    (.*_)?(PORT|IP)(_BASE)? LOCAL_IP_NIC GRPC_.* ZMQ_.* .*(AFFINITY|NUMA_BIND.*)
    PLUGINS HF_HUB_.* USE_MODELSCOPE IS_IN_CI.* DISABLE_CUDNN_CHECK USE_ROCM700A
    AITER_(COMMIT.*|LOG_.*|USE_SYSTEM_TRITON)
"""


def environment(envs) -> list[str]:
    """The variables that may move a step's kernels, or the memory held before the
    pool is sized, off the image's, by name; `envs` is SGLang's registry."""
    moved = []
    for name, field in vars(type(envs)).items():
        if hasattr(field, "default"):
            at_start = name in IMAGE_ON or field._resolve_default()
            if field.get() != at_start:
                moved.append(name)
    for name in {*IMAGE_ON, *os.environ} - {*vars(type(envs))}:
        at_start = ("1",) if name in IMAGE_ON else DEFAULTS.get(name, ())
        if (name in IMAGE_ON or re.match(READ, name)) and (
            os.environ.get(name, "").lower() not in at_start
        ):
            moved.append(name)
    idle = "|".join(re.sub("#.*", "", IDLE_ENV).split())
    return sorted(n for n in moved if not re.fullmatch(f"(SGLANG_)?({idle})", n))


def key(server_args, platform: dict) -> Key:
    """The key of the memory readings of `server_args`, SGLang's resolved
    arguments, on `platform`. The settings are the operator's, off SGLang's
    defaults: what SGLang resolves follows them, the model and the platform."""
    engine = {"engine": "sglang"}
    for field in msgspec.structs.fields(type(server_args)):
        default = field.default
        if field.default_factory is not msgspec.NODEFAULT:
            default = field.default_factory()
        given = server_args._raw_input[field.name]
        if field.name not in IDLE and given != default:
            engine[field.name] = given
    return Key.of(
        Kind.MEMORY_READINGS,
        model=_file_digest(server_args.model_path, "config.json"),
        **Topology(dp=server_args.dp_size, tp=server_args.tp_size).widths,
        enable_expert_parallel=False,
        enable_dp_attention=False,
        decode_context_parallel_size=1,
        engine_config=json.dumps(engine, sort_keys=True, default=str),
        **keyed_platform(Kind.MEMORY_READINGS, platform),
    )


def member(server_args, dp_rank: int, tp_rank: int) -> str:
    """The name of that rank's member of an entry."""
    widths = Topology(dp=server_args.dp_size, tp=server_args.tp_size)
    return member_name("readings", RankCoords(widths, dp=dp_rank, tp=tp_rank), "json")


def rank_readings(
    run: dict, server_args, *, dp_rank: int, tp_rank: int
) -> MemoryReadings:
    """The rank's member of the entry of the run file `run` at `server_args`'s
    key; refused, naming the fields that differ, where no entry is."""
    entry = match(
        run.get(READINGS) or [],
        key(server_args, machine_platform(MachineSpec.from_mapping(run["machine"]))),
        "the SGLang runner sizes its KV pool from readings measured on this deployment",
        "measure them with python -m compass.engines.sglang.measure at this "
        "deployment, and carry them in the run file's memory_readings",
    )
    name = member(server_args, dp_rank, tp_rank)
    return MemoryReadings.from_member(entry["members"].get(name), f"{READINGS} {name}")


def free_bytes(readings: DeviceReadings) -> tuple[int, int]:
    """The free bytes before the load, the readings' total less ``non_torch``,
    and after it, less what the device holds once loaded too."""
    before = readings.total.total - readings.non_torch.total
    return before, before - readings.loaded
