# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's LPs and the channels between them, from the run file.

`topology(run)` is what `compass.engines.topology` reads for a run file whose
``engine`` is ``vllm``. It reads the run file alone and imports no vLLM module.

The LPs are vLLM's processes: traffic, the API server (``frontend``), and an
engine core per data-parallel rank, ``engine`` at width one, else
``engine-dp<r>`` and the DP coordinator, LP ``coordinator``. Tensor-parallel
workers belong to their engine core's LP, so the table is the same at any TP
width. A dense model's DP ranks are separate engine cores that step on their
own, so each is its own LP and no LP has members.

A prefill-decode run, one whose run file states ``router_s``, holds two such
deployments, each LP's name ending in its side, ``-P`` or ``-D``. The router's
paths (`compass.core.clock.pd`) take the place of the channels between traffic
and one frontend, and each decode rank tells each prefill rank on a
``kv_read_done`` channel that it has read a request's KV.
"""

from compass.core.clock.channels import FRONTEND, TRAFFIC, ChannelTable, check_hops
from compass.core.clock.channels import hop as core_hop
from compass.core.clock.identity import LpId
from compass.core.clock.pd import DP_WIDTHS, ROUTER_REACTIONS, prefill_decode_rows
from compass.core.clock.registry import LpRegistry

#: The run-file keys of the hops: the traffic's request, a ZMQ message to an
#: engine core or the coordinator, an engine core's output, the stream back. A
#: prefill-decode run states its decode side's under ``decode_hops``.
HOPS = ("admission_s", "ipc_s", "ipc_out_s", "stream_s")
COORDINATOR = "coordinator"
#: The run-file keys of a pipeline's width, which this adapter refuses.
PIPELINES = ("pipeline_parallel_size", "prefill_pipeline_parallel_size")
ROUTER = "router"
#: The kind of a decode rank's notice to a prefill rank whose KV it has read.
KV_READ_DONE = "kv_read_done"


def hop(run: dict, name: str) -> float:
    """`core_hop`, with ``ipc_out_s`` read as ``ipc_s`` where the run file
    states none."""
    if name == "ipc_out_s" and name not in run:
        name = "ipc_s"
    return core_hop(run, name)


def width(run: dict, side: str | None) -> int:
    """The DP width of `side`, ``P`` or ``D``, or of a run without sides."""
    return run.get(DP_WIDTHS.get(side), run.get("data_parallel_size", 1))


def lp_name(name: str, side: str | None) -> str:
    """LP `name` of `side`'s deployment."""
    return f"{name}-{side}" if side else name


def engines(run: dict, side: str | None) -> list[str]:
    """The engine LPs of `side`, in DP rank order."""
    dp = width(run, side)
    names = ["engine"] if dp == 1 else [f"engine-dp{r}" for r in range(dp)]
    return [lp_name(name, side) for name in names]


def _rows(run: dict, side: str | None) -> tuple[list[str], list]:
    """The LPs of `side`'s deployment, and the channels among them."""
    hops = run.get("decode_hops", {}) if side == "D" else run
    ipc_s, out_s = hop(hops, "ipc_s"), hop(hops, "ipc_out_s")
    frontend, coordinator = lp_name(FRONTEND.name, side), lp_name(COORDINATOR, side)
    cores = engines(run, side)
    rows = []
    for r, engine in enumerate(cores):
        # The engine core's input thread reads the ROUTER; the API server's
        # loop reads the output PULL.
        rows.append((frontend, engine, f"request#dp{r}", ipc_s, "thread"))
        rows.append((engine, frontend, f"output#dp{r}", out_s, "inline"))
        if len(cores) > 1:
            rows.append((engine, coordinator, f"stats#dp{r}", ipc_s, "inline"))
    if len(cores) > 1:
        # The API server subscribes to the coordinator's request counts, which
        # pick the rank each request goes to.
        rows.append((frontend, coordinator, "subscribe", ipc_s, "inline"))
        rows.append((coordinator, frontend, "stats", ipc_s, "inline"))
        cores.append(coordinator)
    return [frontend, *cores], rows


def channel_table(run: dict) -> ChannelTable:
    """The channel table of every LP of the run `run` describes."""
    if any(run.get(key, 1) != 1 for key in PIPELINES):
        raise ValueError(
            "the run file states a pipeline; the vLLM adapter declares one stage "
            "of a deployment"
        )
    traffic, router = TRAFFIC.name, None
    if "router_s" in run:
        router = run.get("router_in_s")
        paths, kv = prefill_decode_rows(
            dual=False,
            admission_s=hop(run, "admission_s"),
            stream_s=hop(run.get("decode_hops", {}), "stream_s"),
            router_s=hop(run, "router_s"),
            router_in_s=router,
            kv_write_req_s=hop(run, "kv_write_req_s"),
            kv=[(KV_READ_DONE, engines(run, "D"), engines(run, "P"))],
        )
        sides = [_rows(run, side) for side in DP_WIDTHS]
        lps = [lp for names, _ in sides for lp in names]
        rows = paths + [row for _, own in sides for row in own] + kv
    elif stated := sorted(set(DP_WIDTHS.values()) & set(run)):
        raise ValueError(
            f"the run file states {', '.join(stated)}, and only a prefill-decode "
            "run, one with router_s, has a prefill and a decode side"
        )
    else:
        lps, rows = _rows(run, None)
        rows = [
            (traffic, FRONTEND.name, "http", hop(run, "admission_s"), "inline"),
            (FRONTEND.name, traffic, "stream", hop(run, "stream_s"), "inline"),
            *rows,
        ]
    registry = LpRegistry()
    for lp in [traffic, *lps, *([ROUTER] if router is not None else [])]:
        registry.register(LpId(lp))
    table = ChannelTable(registry)
    for src, dst, kind, lookahead_s, receive in rows:
        name = f"{src}->{dst}:{kind}"
        table.declare(name, LpId(src), LpId(dst), lookahead_s, receive)
        if kind.startswith("request#"):
            # An engine core's input thread answers a request it refuses.
            table.mark_offering(name)
    if router is not None:
        table.mark_reactions(LpId(ROUTER), ROUTER_REACTIONS)
    check_hops(table)
    return table


def topology(run: dict) -> tuple[ChannelTable, None]:
    """The channel table of the run `run` describes; no LP has members."""
    return channel_table(run), None
