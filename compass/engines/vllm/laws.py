# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's step law and host law: the key a recorded serve and a run that prices
by its laws are matched by, and how a step's device and host seconds add up. It
imports vLLM only through `memory.environment`."""

import json
import os
from operator import attrgetter

from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.artifacts.provenance import host_cpu
from compass.cost.records import _file_digest
from compass.engines.vllm import memory

#: The kinds of step the host law prices, each by its own coefficients.
KINDS = ("decode", "prefill")
#: A step's host time before its launch, over it and after its end (`charge`).
SEGMENTS = ("E", "W_launch", "W_post")
#: The variable that holds, as JSON, what ``vllm serve`` was asked and a worker's
#: config does not tell (`asked`); `plugin._serve` sets it.
ASKED = "COMPASS_VLLM_ASKED"


def _names(listed: dict[str, str]) -> frozenset[str]:
    return frozenset(
        f"{config}{name}" for config, names in listed.items() for name in names.split()
    )


#: The settings `key` states, in one law's key or both. `enable_extensible_kv_cache`
#: is on by default: it moves where the KV cache sits in device memory.
STATED = _names(
    {
        "model_config.": "dtype enforce_eager model",
        "cache_config.": "block_size cache_dtype enable_extensible_kv_cache",
        "parallel_config.": "data_parallel_size distributed_executor_backend "
        "_numa_bind_auto numa_bind numa_bind_cpus numa_bind_nodes "
        "tensor_parallel_size",
        "scheduler_config.": "async_scheduling async_scheduling_depth",
        "attention_config.": "backend",
    }
)
#: Which steps are made, not what a given
#: step costs, and a KV connector's own settings, addresses among them, of which
#: `key` states the connector and its side: a record states them all.
RECORDED = _names(
    {
        "": "kv_transfer_config",
        "model_config.": "max_logprobs max_model_len",
        "cache_config.": "gpu_memory_utilization kv_cache_memory_bytes "
        "num_gpu_blocks_override",
        "scheduler_config.": "encoder_cache_size long_prefill_token_threshold "
        "long_prefill_token_threshold_adaptive max_num_active_seqs "
        "max_num_batched_tokens max_num_queued_reqs max_num_queued_tokens "
        "max_num_scheduled_tokens max_num_seqs",
    }
)
#: The settings that cannot move a step's time, by why.
IDLE = {
    "a name, an address or a rank": _names(
        {
            "": "instance_id",
            "model_config.": "served_model_name",
            "parallel_config.": "_api_process_count _api_process_rank "
            "_coord_store_port _data_parallel_master_port_list "
            "assigned_physical_gpu_ids data_parallel_backend data_parallel_master_ip "
            "data_parallel_master_port data_parallel_rank data_parallel_rank_local "
            "data_parallel_rpc_port data_parallel_size_local master_addr master_port "
            "rank",
        }
    ),
    "the API server's, which is in neither law": _names(
        {"model_config.": "hf_token renderer_num_workers tokenizer"}
    ),
    "where the weights are read from": _names({"": "load_config"}),
    "which token is drawn, not what drawing it costs": _names(
        {"model_config.": "seed"}
    ),
    "what the iteration log prints, whose timer both laws' steps are cut beside": _names(
        {"observability_config.": "enable_logging_iteration_details"}
    ),
    "set by vLLM in every start, or by the command that starts it": _names(
        {
            "": "device_config",
            "parallel_config.": "all2all_backend dbo_schedule dcp_comm_backend "
            "disable_nccl_for_dp_synchronization elastic_ep_max_dp_size is_moe_model "
            "worker_cls",
            "attention_config.": "sparse_mla_prefill_workspace_factor",
            "kernel_config.": "enable_flashinfer_autotune enable_jit_warmup",
        }
    ),
    "of a compiled forward, which an eager start has none of": memory.EAGER_IDLE,
}


def settings(vllm_config) -> dict:
    """The `RECORDED` settings of `vllm_config`; refused, by name, where the start
    is not eager or sets anything else off its default that no list here holds."""
    if not vllm_config.model_config.enforce_eager:
        raise ValueError(
            "vLLM's laws are an eager start's, whose host launches each kernel; "
            "start vLLM with --enforce-eager"
        )
    listed = STATED | RECORDED | frozenset().union(*IDLE.values())
    if moved := dict(memory._moved(vllm_config, listed)):
        raise ValueError(
            f"{', '.join(moved)}: not at vLLM's default, which may change a step's "
            "time, and no field of the laws' keys states it; start vLLM without it"
        )
    read = {n: attrgetter(n)(vllm_config) for n in sorted(RECORDED)}
    return json.loads(json.dumps(read, default=str))


def asked() -> dict:
    """What ``vllm serve`` was asked: ``disable_log_stats``, which its config leaves
    out, and ``numa_bind``, which vLLM overwrites with what it did, None unasked."""
    if ASKED not in os.environ:
        raise ValueError(
            f"{ASKED} is unset: a run with laws starts by `vllm serve`, which sets it"
        )
    return json.loads(os.environ[ASKED])


def step_kind(tokens: list[int]) -> str:
    """The one of `KINDS` a step of requests of `tokens` tokens each is."""
    return "prefill" if max(tokens) > 1 else "decode"


def key(kind: Kind, vllm_config, platform: dict, widths, image: str, model) -> dict:
    """The key of the law `kind`, ``STEP_LINEAR_LAW`` or ``HOST_LAWS``, of the
    built `model` under `vllm_config`, at `widths` on `platform` in the image of
    digest `image`; refused where `settings` refuses the start."""
    settings(vllm_config)
    mc, cc = vllm_config.model_config, vllm_config.cache_config
    sc, kv = vllm_config.scheduler_config, vllm_config.kv_transfer_config
    stated = {
        "engine": "vllm",
        "image": image,
        "model": _file_digest(mc.model, "config.json"),
        "dtype": mc.dtype,
        "kv_cache_dtype": cc.cache_dtype,
        "block_size": cc.block_size,
        "enforce_eager": mc.enforce_eager,
        memory.EXTENSIBLE: bool(cc.enable_extensible_kv_cache),
        "attention_backend": sorted(
            {
                m.get_attn_backend().get_name()
                for m in model.modules()
                if hasattr(m, "get_attn_backend")
            }
        ),
        "kv_connector": kv and kv.kv_connector,
        "kv_role": kv and kv.kv_role,
        "tensor_parallel_size": widths.tp,
        **memory.environment(memory.STEP_IDLE_ENV),
        **keyed_platform(kind, platform),
    }
    if kind is Kind.HOST_LAWS:
        pc = vllm_config.parallel_config
        # Unasked, vLLM binds itself where it finds its cards' NUMA nodes: the
        # recorded host's trait, as its CPU is, for a run without cards finds none.
        auto = bool(pc._numa_bind_auto)
        stated |= {
            "host_cpu": host_cpu(),
            "numa_bind_auto": auto,
            "numa_bind": bool(pc.numa_bind) and not auto,
            "numa_bind_nodes": None if auto else pc.numa_bind_nodes,
            "numa_bind_cpus": pc.numa_bind_cpus,
            "executor": pc.distributed_executor_backend,
            "async_scheduling": sc.async_scheduling,
            "async_scheduling_depth": sc.async_scheduling_depth,
            "data_parallel_size": widths.dp,
            "disable_log_stats": asked()["disable_log_stats"],
        }
    return json.loads(json.dumps(stated, sort_keys=True, default=str))


def launch(now: float, E: float, launch_end_before: float) -> float:
    """When a step scheduled at `now` launches, which is when its KV reads start:
    the host launches one step at a time."""
    return max(now + E, launch_end_before)


def charge(
    read_end: float, W_launch: float, D: float, W_post: float, end_before: float
) -> tuple[float, float, float]:
    """A step's launch end, its end and when its output is handed over. Its KV
    reads end at `read_end`, its launch where it reads none; the device runs it
    for `D` once the step before ended, at `end_before`, and it cannot end before
    its last kernel is launched."""
    launch_end = read_end + W_launch
    end = max(max(read_end, end_before) + D, launch_end)
    return launch_end, end, end + W_post
