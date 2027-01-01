# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's step law and host law: the keys a recorded serve, the timed operators and
a run that prices by the laws are matched by, and the kinds of step the host law prices.
It imports no SGLang: its caller hands it over."""

import json
import os

from compass.cost import measure
from compass.cost.artifacts.provenance import host_cpu
from compass.cost.records import _file_digest
from compass.engines.sglang import memory

#: The arguments the key always states, as SGLang resolves them.
STATED = """
    dtype kv_cache_dtype quantization attention_backend prefill_attention_backend
    decode_attention_backend context_length page_size tp_size
    disable_cuda_graph_padding disaggregation_mode disaggregation_transfer_backend
""".split()
#: Which steps are made, not what a given step costs: a record states them.
RECORDED = {
    *memory.SCHEDULER.split(),
    *("max_running_requests", "mem_fraction_static", "max_total_tokens"),
}
#: The arguments that cannot move a step's time. Any other off its default is in the
#: key, by its name.
IDLE = memory.IDLE - RECORDED - {*STATED, *memory.GRAPHS.split(), "dp_size"}
IDLE_ENV = f"""{memory.IDLE_ENV}
    # Where AITER keeps the kernels it built.
    AITER_ROOT_DIR AITER_JIT_DIR
"""
#: Where SGLang writes the tuned tables of its own rows, which the image states, as it
#: loads a model: it points AITER's variables there, if the user set none.
INTREE = "sglang_aiter_intree_"
#: The arguments, in the host law's key alone, that move what a pass of the scheduler's
#: loop does beside its step.
HOST = """
    schedule_policy enable_priority_scheduling disable_radix_cache grammar_backend
    scheduler_recv_interval stream_interval skip_tokenizer_init sleep_on_idle numa_node
    gc_threshold gc_freeze_on_idle_secs decode_log_interval log_schedule_decisions
    enable_metrics enable_metrics_for_all_schedulers enable_mfu_metrics enable_trace
    enable_request_time_stats_logging enable_forward_pass_metrics kv_events_config
    load_publish_endpoint load_snapshot_publish_interval
""".split()
#: The kinds of step the host law prices.
KINDS = ("graph_decode", "eager_decode", "prefill", "idle")


def step_kind(requests, graph_rows: int | None) -> str:
    """The one of `KINDS` a step of `requests` is, which replays a graph of
    `graph_rows` rows, if any. An idle pass has no request."""
    if not requests:
        return "idle"
    if graph_rows:
        return "graph_decode"
    return "eager_decode" if all(r.decode for r in requests) else "prefill"


def key(server_args, resolved, envs, image: str) -> dict:
    """The key, but for its platform, of the step law of a server started with
    `server_args` in the image of digest `image`: `resolved` is SGLang's view of them
    once resolved, and `envs` its registry of variables."""
    stated = {
        "engine": "sglang",
        "image": image,
        "model": _file_digest(server_args.model_path, "config.json"),
        **{name: getattr(resolved, name) for name in STATED},
        "decode_graphs": resolved.cuda_graph_config.decode.bs,
        **memory.sizing(server_args, measure.CHOOSING),
        **memory.off_default(server_args, IDLE | RECORDED | {*STATED}),
        "environment": {
            name: value
            for name in memory.environment(envs, IDLE_ENV)
            if INTREE not in str(value := os.environ.get(name))
        },
    }
    return json.loads(json.dumps(stated, sort_keys=True, default=str))


def host_key(server_args, resolved, envs, image: str) -> dict:
    """`key`, of the host law: how SGLang captures graphs, if it does, in place of
    their sizes, no context or page size, and what moves the scheduler's own work."""
    stated = key(server_args, resolved, envs, image)
    for name in (
        "decode_graphs",
        "context_length",
        "page_size",
        *memory.GRAPHS.split(),
    ):
        stated.pop(name, None)
    graphs, off = resolved.cuda_graph_config, memory.off_default(server_args, ())
    stated |= {
        "decode_graph_backend": graphs.decode.backend,
        "prefill_graph_backend": graphs.prefill.backend,
        "disable_overlap_schedule": resolved.disable_overlap_schedule,
        "tensor_parallel_size": stated.pop("tp_size"),
        "data_parallel_size": stated.pop("dp_size", 1),
        "host_cpu": host_cpu(),
        "cpu_affinity": os.environ.get("SGLANG_SET_CPU_AFFINITY"),
        **{name: value for name, value in off.items() if name in HOST},
    }
    return json.loads(json.dumps(stated, sort_keys=True, default=str))
