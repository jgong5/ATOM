# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vLLM rank's memory readings: the key they are matched by, the split of
vLLM's memory profile into them, and the rank's member off the run file. It
imports no vLLM module: each function takes vLLM's own objects."""

import dataclasses
import json

from compass.cost.artifacts import Key, Kind, keyed_platform, machine_platform
from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.memory.carried import match
from compass.cost.memory.readings import MemoryReadings, ModelTerms
from compass.cost.records import _file_digest
from compass.cost.spec.machine import MachineSpec
from compass.engines.vllm import project

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"
#: vLLM's settings that may leave its default, or that it resolves off it: `key`
#: states them, or no memory vLLM allocates up to the end of its profile follows them.
READ_OR_IDLE = {
    f"{config}{name}"
    for config, names in {
        "": "device_config instance_id kv_events_config kv_transfer_config "
        "logging_config observability_config optimization_level performance_mode "
        "scheduler_config shutdown_timeout structured_outputs_config watchdog_config",
        "model_config.": "dtype enforce_eager generation_config hf_token "
        "max_logprobs max_model_len model override_generation_config "
        "renderer_num_workers seed served_model_name skip_tokenizer_init tokenizer "
        "tokenizer_mode tokenizer_revision trust_remote_code",
        "cache_config.": "block_size cache_dtype enable_extensible_kv_cache "
        "enable_prefix_caching gpu_memory_utilization kv_cache_memory_bytes "
        "num_gpu_blocks_override prefix_caching_hash_algo",
        "parallel_config.": "_api_process_count _api_process_rank _coord_store_port "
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
        "compilation_config.": "backend compile_ranges_endpoints cudagraph_mode "
        "custom_ops inductor_compile_config pass_config",
    }.items()
    for name in names.split()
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


def _moved(config, path=""):
    """The settings of vLLM's config object `config` that are not at their
    default and not of `READ_OR_IDLE`, by dotted name; None, zero, false and
    empty are one value, as vLLM resolves an unset one."""
    for field in dataclasses.fields(config):
        name, value = path + field.name, getattr(config, field.name)
        if name in READ_OR_IDLE or not (field.init or name == UNTIED):
            continue
        declared = type(config).__pydantic_fields__[field.name]
        default = declared.get_default(call_default_factory=True)
        # Every start has a model_config, though vLLM declares its default None.
        nested = name == "model_config" or dataclasses.is_dataclass(default)
        if nested and dataclasses.is_dataclass(value):
            yield from _moved(value, f"{name}.")
        elif (value or None) != (EAGER_OPS.get(name, default) or None):
            yield name


def key(vllm_config, platform: dict, widths: Topology, model) -> Key:
    """The key of the readings of `model`, built under `vllm_config`, at
    `widths` on `platform`; refused, by name, where the start sets anything that
    may change what vLLM profiles and that the key does not state."""
    mc, cc = vllm_config.model_config, vllm_config.cache_config
    pc, sc = vllm_config.parallel_config, vllm_config.scheduler_config
    graphs = vllm_config.compilation_config.cudagraph_mode.name
    moved = list(_moved(vllm_config))
    if graphs != "NONE":  # the key's cudagraph_mode is then one no run simulates
        compiled = ("compilation_config.", "kernel_config.ir_op_priority.")
        moved = [name for name in moved if not name.startswith(compiled)]
    if moved:
        raise ValueError(
            f"{', '.join(moved)}: not at vLLM's default, which may change the "
            "memory vLLM profiles, and no field of the memory readings' key states "
            "it; start vLLM without it"
        )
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
        "cudagraph_mode": graphs,
    }
    if not mc.enforce_eager:
        # What a compiled forward holds, and the graph pool, move with these.
        engine["compilation_mode"] = vllm_config.compilation_config.mode.name
        engine["cudagraph_sizes"] = project.graph_sizes(vllm_config)
    return Key.of(
        Kind.MEMORY_READINGS,
        model=_file_digest(mc.model, "config.json"),
        **widths.widths,
        enable_expert_parallel=pc.enable_expert_parallel,
        enable_dp_attention=False,
        decode_context_parallel_size=pc.decode_context_parallel_size,
        engine_config=json.dumps(engine, sort_keys=True),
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


def readings(run: dict, vllm_config, coords: RankCoords, model) -> MemoryReadings:
    """The member of the rank at `coords` in the entry of the run file `run`
    whose key is this deployment's; refused, naming the fields that differ,
    where no entry's is."""
    platform = machine_platform(MachineSpec.from_mapping(run["machine"]))
    entry = match(
        run.get(READINGS) or [],
        key(vllm_config, platform, coords.topology, model),
        "the vLLM worker sizes its KV cache from readings measured on this deployment",
        "measure them with python -m compass.engines.vllm.measure at this "
        "deployment, and carry them in the run file's memory_readings",
    )
    name = member_name("readings", coords, "json")
    return MemoryReadings.from_member(entry["members"].get(name), f"{READINGS} {name}")
