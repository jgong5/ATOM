# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vLLM rank's memory readings: the key they are matched by, the split of
vLLM's memory profile into them, and the rank's member off the run file. It
imports no vLLM module: each function takes vLLM's own objects."""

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


def key(vllm_config, platform: dict, widths: Topology, model) -> Key:
    """The key of the readings of `model`, built under `vllm_config`, at
    `widths` on `platform`."""
    mc, cc = vllm_config.model_config, vllm_config.cache_config
    pc, sc = vllm_config.parallel_config, vllm_config.scheduler_config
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
