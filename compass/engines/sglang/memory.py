# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The memory readings' key of an SGLang server, a rank's readings off the run
file's entry at that key, and the free device memory SGLang reads before and
after its model load, off the rank's device readings. It imports no SGLang
module. `environment` names the variables a run does not stand for."""

import json
import os
import pwd
import re
from collections.abc import Collection
from fnmatch import fnmatchcase

import msgspec

from compass.cost import measure
from compass.cost.artifacts import Key, Kind, keyed_platform, machine_platform
from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.memory.carried import match
from compass.cost.memory.readings import DeviceReadings, MemoryReadings
from compass.cost.records import _file_digest
from compass.cost.spec.machine import MachineSpec

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"
#: The arguments of SGLang's scheduler and its prefix cache, then of its graphs.
SCHEDULER = """
    chunked_prefill_size max_prefill_tokens prefill_max_requests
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
    _radix_eviction_policy_explicitly_set grammar_backend
"""
GRAPHS = """
    disable_decode_cuda_graph disable_prefill_cuda_graph
    disable_cuda_graph_padding cuda_graph_backend_decode
    cuda_graph_backend_prefill cuda_graph_bs_decode cuda_graph_bs_prefill
    cuda_graph_max_bs_decode cuda_graph_max_bs_prefill
    cuda_graph_max_seq_len_prefill cuda_graph_prefill_max_context
    enable_profile_cuda_graph enable_cudagraph_gc
"""
#: SGLang's arguments the key leaves out, by why another value reads the same free
#: memory. Any other argument off its default is in the key, by its name.
IDLE = frozenset(
    name
    for names in (
        # The key's other fields state them: config.json's digest and the widths.
        "model_path tp_size dp_size",
        # SGLang's arithmetic over the readings takes them.
        "mem_fraction_static max_total_tokens max_running_requests page_size",
        # The rotary table's rows, which the model's own buffers count.
        "context_length",
        # The scheduler and its prefix cache, which start once the pool is sized.
        SCHEDULER,
        # The graphs, which are captured once the pool is sized.
        GRAPHS,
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
    "HSA_ENABLE_IPC_MODE_LEGACY",
    "HSA_NO_SCRATCH_RECLAIM",
    "SGLANG_MOE_PADDING",
    "SGLANG_ROCM_FUSED_DECODE_MLA",
    "SGLANG_USE_AITER",
}
#: What starts the names of the variables SGLang, AITER, HIP and HSA read.
FAMILIES = "(SGLANG|AITER|ROCM_QUICK_REDUCE|QKV|HIP|HSA|AMD|GPU|ROC|DEBUG_(CLR|HIP))_"
#: What SGLang's own start sets of those that are not in its registry.
HELD = {"GPU_PINNED_MIN_XFER_SIZE": "4194304"}
#: The variables that move neither, by why; a `*` ends the name of a whole family.
IDLE_ENV = """
    # The image sets them: the host's cores, its build and the longer context's check.
    SGLANG_SET_CPU_AFFINITY SGLANG_DISABLE_CUDNN_CHECK SGLANG_USE_ROCM700A
    AITER_COMMIT* AITER_USE_SYSTEM_TRITON SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN
    # The chips AITER builds for, and the cards a process takes.
    GPU_ARCH* HIP_VISIBLE_DEVICES AMD_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
    # Where ROCm is installed.
    HIP_PATH
    # SGLang or AITER sets them off the arguments, which the key states, or off the card.
    SGLANG_ENABLE_TORCH_COMPILE SGLANG_ENABLE_DETERMINISTIC_INFERENCE AITER_FORCE_A8W4
    SGLANG_SYMM_MEM_PREALLOC_GB_SIZE SGLANG_MAMBA_SSM_DTYPE SGLANG_VLM_CACHE_SIZE_MB
    SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND SGLANG_RUN_ID AITER_ASM_DIR AITER_GPU_ARCHS
    # The adapter sets them, simulates them or refuses them itself.
    SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION SGLANG_TIMEOUT_KEEP_ALIVE SGLANG_PLUGINS
    SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING SGLANG_LOAD_SNAPSHOT_USE_ZMQ
    SGLANG_DISAGG_PREFILL_POLL_* SGLANG_RUST_SERVER
    SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT SGLANG_DISAGGREGATION_WAITING_TIMEOUT
    SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE
    # The settings of SGLang's scheduler, which a run runs.
    SGLANG_INIT_NEW_TOKEN_RATIO SGLANG_RETRACT_DECODE_STEPS SGLANG_REQ_RUNNING_TIMEOUT
    SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS
    SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION SGLANG_PREFILL_DELAYER_*
    # Logs, traces, profiles and the host's addresses.
    SGLANG_LOG_* SGLANG_LOGGING_CONFIG_PATH SGLANG_TRACE_LEVEL SGLANG_OTLP_* AITER_LOG_*
    SGLANG_PROFILE_* SGLANG_TORCH_PROFILER_DIR SGLANG_HOST_IP SGLANG_LOCAL_IP_NIC
    AMD_LOG_* GPU_DUMP_* GPU_PRINT_CHILD_KERNEL DEBUG_HIP_GRAPH_DOT_PRINT HSA_COREDUMP_*
    HSA_DISABLE_COREDUMP_ON_EXCEPTION HSA_ENABLE_VM_FAULT_MESSAGE HSA_IMAGE_PRINT_SRD
    HSA_ENABLE_QUEUE_FAULT_MESSAGE HSA_TOOLS_REPORT_*
"""


def environment(envs, idle: str = IDLE_ENV) -> list[str]:
    """The variables that may move a step's kernels, or the memory held before the
    pool is sized, off the image's, by name; `envs` is SGLang's registry, and `idle`
    lists those that move neither."""
    registry, moved = vars(type(envs)), []
    idle = re.sub("#.*", "", idle).split()
    for name in sorted(IMAGE_ON.union(os.environ)):
        if name in registry:
            field = registry[name]
            off = field.get() != (name in IMAGE_ON or field._resolve_default())
        elif name in IMAGE_ON:
            off = os.environ.get(name) != "1"
        else:
            off = re.match(FAMILIES, name) and os.environ[name] != HELD.get(name)
        if off and not any(fnmatchcase(name, pattern) for pattern in idle):
            moved.append(name)
    return moved


def off_default(server_args, idle: Collection[str] = IDLE) -> dict:
    """What the operator gave of `server_args` off SGLang's defaults, by name, but for
    the arguments `idle`."""
    given = {}
    for field in msgspec.structs.fields(type(server_args)):
        default = field.default
        if field.default_factory is not msgspec.NODEFAULT:
            default = field.default_factory()
        if field.name not in idle and server_args._raw_input[field.name] != default:
            given[field.name] = server_args._raw_input[field.name]
    return given


def key(server_args, platform: dict) -> Key:
    """The key of the memory readings of `server_args`, SGLang's resolved
    arguments, on `platform`. The settings are the operator's, off SGLang's
    defaults: what SGLang resolves follows them, the model and the platform. The
    environment's are those off what SGLang's ROCm image or launch sets."""
    try:
        # `userHomeDir` of RCCL 2.27's misc/param.cc, which does not read HOME.
        home = pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        home = None
    engine = {"engine": "sglang"} | measure.sizing_env(
        server_args.tp_size, home, NCCL_MIN_NCHANNELS="112", NCCL_CUMEM_ENABLE="0"
    )
    engine |= off_default(server_args)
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
