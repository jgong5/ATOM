# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vLLM rank's memory readings: the key they are matched by, the split of
vLLM's memory profile into them, and the rank's member off the run file. It
imports vLLM only in `environment` and `_moved`: each other function takes vLLM's
own objects."""

import dataclasses
import json
import os
from unittest import mock

from compass import engines
from compass.cost import measure
from compass.cost.artifacts import Key, Kind, keyed_platform, machine_platform
from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.json_file import finite
from compass.cost.memory.carried import match
from compass.cost.memory.readings import MemoryReadings, MemoryRefusal, ModelTerms
from compass.cost.records import _file_digest
from compass.cost.spec.machine import MachineSpec
from compass.engines.vllm import project

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"
#: What a member adds where vLLM sized its extensible KV cache after warmup: the
#: terms `measure_kv_cache_bytes` took, less its request, and the bytes the
#: cache grows by.
AFTER_WARMUP = "after_warmup"
AFTER_WARMUP_TERMS = (
    "init_free_memory",
    "free_memory",
    "committed_bytes",
    "transient_peak_bytes",
    "torch_reserve_growth_bytes",
    "granularity",
)
#: The key's field of a start with that cache alone.
EXTENSIBLE = "extensible_kv_cache"
#: vLLM's settings that may leave its default, or that it resolves off it: `key`
#: states them, or no memory vLLM sizes the KV cache from follows them.
READ_OR_IDLE = {
    f"{config}{name}"
    for config, names in {
        "": "device_config instance_id kv_events_config kv_transfer_config "
        "logging_config observability_config optimization_level performance_mode "
        "reasoning_config "
        "scheduler_config shutdown_timeout structured_outputs_config watchdog_config",
        "model_config.": "dtype enforce_eager generation_config hf_token "
        "max_logprobs max_model_len model override_generation_config "
        "renderer_num_workers seed served_model_name skip_tokenizer_init tokenizer "
        "tokenizer_mode tokenizer_revision trust_remote_code",
        "cache_config.": "block_size cache_dtype enable_prefix_caching "
        "gpu_memory_utilization kv_cache_memory_bytes num_gpu_blocks_override "
        "prefix_caching_hash_algo",
        "parallel_config.": "_api_process_count _api_process_rank _coord_store_port "
        # Set with `numa_bind` where vLLM binds itself; it places host memory alone.
        "_numa_bind_auto "
        "_data_parallel_master_port_list all2all_backend assigned_physical_gpu_ids "
        "data_parallel_backend data_parallel_master_ip data_parallel_master_port "
        "data_parallel_rank data_parallel_rank_local data_parallel_rpc_port "
        "data_parallel_size data_parallel_size_local dbo_schedule dcp_comm_backend "
        "dcp_q_replicate decode_context_parallel_size "
        "disable_nccl_for_dp_synchronization distributed_executor_backend "
        "distributed_timeout_seconds elastic_ep_max_dp_size enable_expert_parallel "
        "is_moe_model master_addr master_port numa_bind numa_bind_cpus numa_bind_nodes "
        "pipeline_parallel_size prefill_context_parallel_size rank "
        "tensor_parallel_size worker_cls",
        "attention_config.": "backend sparse_mla_prefill_workspace_factor",
        "kernel_config.": "enable_flashinfer_autotune enable_jit_warmup",
        "compilation_config.": "cache_dir cudagraph_capture_sizes cudagraph_mode "
        "debug_dump_path decode_cudagraph_capture_request_sizes "
        "max_cudagraph_capture_size max_decode_cudagraph_capture_requests "
        "max_decode_cudagraph_capture_tokens max_prefill_cudagraph_capture_tokens "
        "prefill_cudagraph_capture_token_sizes",
    }.items()
    for name in names.split()
}
#: The settings a compiled forward follows, which `key` states of a start that is
#: not eager.
COMPILED = ("compilation_config.", "kernel_config.ir_op_priority.")
#: Those that vLLM also resolves off their default in an eager start, which
#: compiles nothing.
EAGER_IDLE = {
    f"compilation_config.{name}"
    for name in (
        "backend",
        "compile_ranges_endpoints",
        "custom_ops",
        "inductor_compile_config",
        "pass_config",
    )
}
#: Where vLLM's ROCm image has its ROCm.
SDK = "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_"
#: The variables of HIP and HSA vLLM's ROCm image sets that move a kernel or device
#: memory, or choose the compiler of one.
IMAGE_ENV = {
    "HIP_FORCE_DEV_KERNARG": "1",
    "HSA_ENABLE_IPC_MODE_LEGACY": "1",
    "HSA_NO_SCRATCH_RECLAIM": "1",
    "DEBUG_CLR_DEVICE_ORDERING_EDGE": "2",
    "HIP_CLANG_PATH": f"{SDK}devel/lib/llvm/bin",
    "HIP_DEVICE_LIB_PATH": f"{SDK}core/lib/llvm/amdgcn/bitcode",
}
#: Whether vLLM takes the graph pool it estimates off the KV cache.
ESTIMATE = "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"
#: The variables of vLLM's `compile_factors` that leave its memory profile alone,
#: each with why.
IDLE_ENV = {
    ESTIMATE: "of graphs alone; `key` states it of a start that has them",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "lets a max_model_len pass, which `key` states",
    "VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT": "the API server's wait for a prompt",
    "VLLM_CONFIGURE_LOGGING": "whether vLLM sets its loggers up",
    "VLLM_DISABLE_LOG_LOGO": "what the API server logs as it starts",
    "VLLM_ENGINE_READY_TIMEOUT_S": "how long processes wait for each other to start",
    "VLLM_PROCESS_NAME_PREFIX": "the title of vLLM's processes",
    "VLLM_USAGE_SOURCE": "a label of the usage report",
}
#: Those that leave the time of a step alone, on the device and on the host, each
#: with why. A variable can be of one list alone: a kernel's time can change where
#: its memory does not.
STEP_IDLE_ENV = {
    **{
        f"VLLM_{label}": "a label an image is built with"
        for label in ("BUILD_COMMIT", "BUILD_PIPELINE", "BUILD_URL", "IMAGE_TAG")
    },
    ESTIMATE: "whether the KV cache's size leaves room for the graphs' pool",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "lets a max_model_len pass, itself a setting",
    "VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT": "the API server's wait for a prompt",
    "VLLM_CONFIGURE_LOGGING": "whether vLLM sets its loggers up as it starts",
    "VLLM_DISABLE_LOG_LOGO": "what the API server logs as it starts",
    "VLLM_ENGINE_READY_TIMEOUT_S": "how long processes wait for each other to start",
    "VLLM_LOOPBACK_IP": "the address an engine core's local workers meet at",
    "VLLM_PLUGINS": "which of the installed plugins load",
    "VLLM_PROCESS_NAME_PREFIX": "the title of vLLM's processes",
    "VLLM_USAGE_SOURCE": "a label of the usage report",
} | {
    f"RAY_EXPERIMENTAL_NOSET_{device}_VISIBLE_DEVICES": "keeps Ray from choosing "
    "the devices a worker sees; vLLM's Ray executor sets it"
    for device in ("CUDA", "HIP", "ROCR")
}
#: Read off the checkpoint, where vLLM fills every other field a start cannot set
#: from the settings and the model's config.
UNTIED = "model_config.word_embeddings_untied_by_checkpoint"
#: The kernels vLLM's ROCm platform runs an eager start's ops on.
EAGER_OPS = {
    f"kernel_config.ir_op_priority.{op}": ["vllm_c", "native"]
    for op in (
        "rms_norm",
        "fused_add_rms_norm",
        "rotary_embedding",
        "rotary_embedding_query_only",
    )
} | {"kernel_config.ir_op_priority.gelu_and_mul_sparse": ["native"]}


def rank_coords(vllm_config, dp: int, rank: int) -> RankCoords:
    """The position of worker `rank` of an engine core, at DP width `dp`: vLLM
    sets a dense model's DP rank a DP width of 1 and keeps its index."""
    pc = vllm_config.parallel_config
    widths = Topology(
        dp=dp,
        pp=pc.pipeline_parallel_size,
        pcp=pc.prefill_context_parallel_size,
        tp=pc.tensor_parallel_size,
    )
    return RankCoords(
        widths,
        dp=pc.data_parallel_index,
        pp=rank // (widths.pcp * widths.tp),
        pcp=rank // widths.tp % widths.pcp,
        tp=rank % widths.tp,
    )


def _moved(config, listed, path=""):
    """The settings of vLLM's config object `config` that are not at their
    default and not of `listed`, by dotted name, each with its value; None,
    zero, false and empty are one value, as vLLM resolves an unset one."""
    for field in dataclasses.fields(config):
        name, value = path + field.name, getattr(config, field.name)
        # vLLM resolves a Hub model's revision even where the start asks for none.
        value = getattr(value, "initial", value)
        if name in listed or not (field.init or name == UNTIED):
            continue
        if value and name == "parallel_config.disable_custom_all_reduce":
            from vllm.platforms import current_platform

            # vLLM sets it itself on a platform without custom all-reduce.
            value = current_platform.use_custom_allreduce()
        declared = type(config).__pydantic_fields__[field.name]
        default = declared.get_default(call_default_factory=True)
        # Every start has a model_config, though vLLM declares its default None.
        nested = name == "model_config" or dataclasses.is_dataclass(default)
        if nested and dataclasses.is_dataclass(value):
            yield from _moved(value, listed, f"{name}.")
        elif (value or None) != (EAGER_OPS.get(name, default) or None):
            yield name, value


def environment(idle) -> dict:
    """The variables of vLLM's `compile_factors` that this process's environment
    takes off the value vLLM reads without them, by name, less those of `idle`, and
    those HIP and HSA read that it has off the image's."""
    from vllm.envs import compile_factors

    with mock.patch.object(os, "environ", {}):
        default = compile_factors()
    # `compile_factors` leaves out a value its reader cannot parse, and reads an
    # empty list as one empty name.
    now = dict.fromkeys(default, "unreadable") | compile_factors()
    return {
        n: now[n]
        for n in default
        if n not in idle
        and now[n] != default[n]
        and (now[n], default[n]) != (("",), ())
    } | {n: os.environ.get(n, "unset") for n in engines.environment(IMAGE_ENV)}


def settings(vllm_config) -> tuple[bool, dict]:
    """Whether the KV cache is extensible, and the `COMPILED` settings off their
    default of a start that is not eager, by dotted name; refused, by name, where
    the start sets anything else that is not in `READ_OR_IDLE`."""
    eager = vllm_config.model_config.enforce_eager
    idle = EAGER_IDLE if eager else set()
    if vllm_config.cache_config.kv_cache_memory_bytes:
        idle = idle | {"load_config"}  # no profile is read, and no weight loaded
    moved = dict(_moved(vllm_config, READ_OR_IDLE | idle))
    extensible = moved.pop("cache_config.enable_extensible_kv_cache", False)
    compiled = {}
    if not eager:
        compiled = {n: moved.pop(n) for n in list(moved) if n.startswith(COMPILED)}
        compiled.pop("compilation_config.mode", None)  # stated by its name
    if moved:
        raise ValueError(
            f"{', '.join(moved)}: not at vLLM's default, which may change the "
            "memory vLLM profiles or a step's time, and no field of the memory "
            "readings' key states it; start vLLM without it"
        )
    return extensible, compiled


def key(vllm_config, platform: dict, widths: Topology, model) -> Key:
    """The key of the readings of `model`, built under `vllm_config`, at
    `widths` on `platform`; refused where `settings` refuses the start."""
    mc, cc = vllm_config.model_config, vllm_config.cache_config
    pc, sc = vllm_config.parallel_config, vllm_config.scheduler_config
    extensible, compiled = settings(vllm_config)
    attention = {
        m.get_attn_backend().get_name()
        for m in model.modules()
        if hasattr(m, "get_attn_backend")
    }
    engine = {
        "engine": "vllm",
        "dtype": str(mc.dtype),
        "max_model_len": mc.max_model_len,
        "max_num_batched_tokens": sc.max_num_batched_tokens,
        "max_num_seqs": sc.max_num_seqs,
        "block_size": cc.block_size,
        "kv_cache_dtype": str(cc.cache_dtype),
        "attention_backend": sorted(attention),
        "cudagraph_mode": vllm_config.compilation_config.cudagraph_mode.name,
    }
    # Across the DP ranks where vLLM connects them, a mixture of experts'.
    ranks, home = pc.world_size_across_dp, os.environ.get("HOME")
    engine |= environment(IDLE_ENV) | measure.sizing_env(ranks, home)
    if not mc.enforce_eager:
        # What a compiled forward holds, and the graph pool, move with these.
        engine["compilation_mode"] = vllm_config.compilation_config.mode.name
        engine["compilation_settings"] = compiled
        engine["cudagraph_sizes"] = project.graph_sizes(vllm_config)
        engine["cudagraph_estimate"] = bool(int(os.environ.get(ESTIMATE, "1")))
    if extensible:
        # The warmup this cache is sized after follows these, the profile neither.
        engine[EXTENSIBLE] = {
            "enable_jit_warmup": vllm_config.kernel_config.enable_jit_warmup,
            "max_logprobs": mc.max_logprobs,
        }
    return Key.of(
        Kind.MEMORY_READINGS,
        model=_file_digest(mc.model, "config.json"),
        **widths.widths,
        enable_expert_parallel=pc.enable_expert_parallel,
        enable_dp_attention=False,
        decode_context_parallel_size=pc.decode_context_parallel_size,
        engine_config=json.dumps(engine, sort_keys=True, default=str),
        **keyed_platform(Kind.MEMORY_READINGS, platform),
    )


def split(worker, profile) -> dict:
    """The member of vLLM's GPU worker `worker`, whose memory profile was
    `profile`, less its ``record``. Its terms, with the loaded model's weights
    and buffers, sum to what vLLM takes off its request before the graphs."""
    loaded = int(worker.model_runner.model_memory_usage)
    model = ModelTerms.from_tree(worker.get_model(), activations=None)
    graphs = worker.cudagraph_memory_estimate
    return {
        "capacity_bytes": worker.init_snapshot.total_memory,
        "driver_and_collective_reserve_bytes": profile.non_torch_increase,
        "allocator_retained_after_load_bytes": loaded
        - model.weights.nbytes
        - model.buffers.nbytes,
        "persistent_forward_buffer_bytes": worker.total_consumed
        - profile.non_torch_increase
        - loaded,
        "activation_bytes": worker.peak_activation_memory - graphs,
        "warmup_tokens": worker.scheduler_config.max_num_batched_tokens,
        "cudagraph_pool_bytes": graphs or None,
    }


def parts(member, source: str, extensible: bool) -> tuple[MemoryReadings, dict | None]:
    """The readings of `member` and, of a start with the `extensible` KV cache,
    its terms after warmup; refused where it does not hold just those."""
    terms = None
    if extensible and isinstance(member, dict):
        terms = member.get(AFTER_WARMUP)
        member = {k: v for k, v in member.items() if k != AFTER_WARMUP}
    held = MemoryReadings.from_member(member, source)
    if extensible and not (
        isinstance(terms, dict)
        and terms.keys() == set(AFTER_WARMUP_TERMS)
        and all(
            type(v) is int and v >= (k == "granularity") and finite(v)
            for k, v in terms.items()
        )
    ):
        raise MemoryRefusal(
            f"{source} holds {AFTER_WARMUP} {terms!r}, not the memory vLLM sized its "
            "extensible KV cache from",
            f"it states {', '.join(AFTER_WARMUP_TERMS)}, each a whole number of "
            "bytes; measure it with python -m compass.engines.vllm.measure",
        )
    return held, terms


def readings(
    run: dict, vllm_config, coords: RankCoords, model
) -> tuple[MemoryReadings, dict | None]:
    """The `parts` of the member of the rank at `coords` in the entry of the run
    file `run` whose key is this deployment's; refused, naming the fields that
    differ, where no entry's is."""
    platform = machine_platform(MachineSpec.from_mapping(run["machine"]))
    entry = match(
        run.get(READINGS) or [],
        key(vllm_config, platform, coords.topology, model),
        "the vLLM worker sizes its KV cache from readings measured on this deployment",
        "measure them with python -m compass.engines.vllm.measure at this "
        "deployment, and carry them in the run file's memory_readings",
    )
    name = member_name("readings", coords, "json")
    return parts(
        entry["members"].get(name),
        f"{READINGS} {name}",
        bool(vllm_config.cache_config.enable_extensible_kv_cache),
    )
