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
"""

from compass.core.clock.authority import PATH_SLACK_S
from compass.core.clock.channels import FRONTEND, TRAFFIC, ChannelTable
from compass.core.clock.identity import LpId
from compass.core.clock.registry import LpRegistry

#: The run-file keys of the hops: the traffic's request, a ZMQ message to an
#: engine core or the coordinator, an engine core's output, the stream back.
HOPS = ("admission_s", "ipc_s", "ipc_out_s", "stream_s")
#: A hop's lookahead where the run file states none: not 0 s, which puts a
#: serving run on deadlock recovery.
HOP_FLOOR_S = 2.0**-14
COORDINATOR = "coordinator"


def hop(run: dict, name: str) -> float:
    """The run file's hop `name`, `HOP_FLOOR_S` where it states none;
    ``ipc_out_s`` is ``ipc_s`` where it states none."""
    if name == "ipc_out_s" and name not in run:
        name = "ipc_s"
    value = run.get(name)
    return HOP_FLOOR_S if value is None else value


def _rows(run: dict) -> tuple[list[str], list]:
    dp = run.get("data_parallel_size", 1)
    ipc_s, out_s = hop(run, "ipc_s"), hop(run, "ipc_out_s")
    frontend = FRONTEND.name
    rows = [
        (TRAFFIC.name, frontend, "http", hop(run, "admission_s"), "inline"),
        (frontend, TRAFFIC.name, "stream", hop(run, "stream_s"), "inline"),
    ]
    engines = ["engine"] if dp == 1 else [f"engine-dp{r}" for r in range(dp)]
    for r, engine in enumerate(engines):
        # The engine core's input thread reads the ROUTER; the API server's
        # loop reads the output PULL.
        rows.append((frontend, engine, f"request#dp{r}", ipc_s, "thread"))
        rows.append((engine, frontend, f"output#dp{r}", out_s, "inline"))
        if dp > 1:
            rows.append((engine, COORDINATOR, f"stats#dp{r}", ipc_s, "inline"))
    if dp > 1:
        # The API server subscribes to the coordinator's request counts, which
        # pick the rank each request goes to.
        rows.append((frontend, COORDINATOR, "subscribe", ipc_s, "inline"))
        rows.append((COORDINATOR, frontend, "stats", ipc_s, "inline"))
        engines.append(COORDINATOR)
    return [TRAFFIC.name, frontend, *engines], rows


def channel_table(run: dict) -> ChannelTable:
    """The channel table of every LP of the run `run` describes."""
    if run.get("pipeline_parallel_size", 1) != 1 or "router_s" in run:
        raise ValueError(
            "the run file states a pipeline or a prefill-decode run; the vLLM "
            "adapter declares one stage of one deployment"
        )
    lps, rows = _rows(run)
    registry = LpRegistry()
    for lp in lps:
        registry.register(LpId(lp))
    table = ChannelTable(registry)
    for src, dst, kind, lookahead_s, receive in rows:
        if lookahead_s < 2 * PATH_SLACK_S:
            raise ValueError(
                f"the lookahead of {src}->{dst}:{kind} is {lookahead_s!r} s; every "
                "LBTS term leaves off PATH_SLACK_S, and a hop takes twice that"
            )
        table.declare(
            f"{src}->{dst}:{kind}", LpId(src), LpId(dst), lookahead_s, receive
        )
    return table


def topology(run: dict) -> tuple[ChannelTable, None]:
    """The channel table of the run `run` describes; no LP has members."""
    return channel_table(run), None
