# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's LPs and the channels between them, from the run file.

`topology(run)` is what `compass.engines.topology` reads for a run file whose
``engine`` is ``sglang``. It reads the run file alone and imports no SGLang
module.

The LPs are SGLang's processes: traffic, the HTTP server with its tokenizer
manager (``frontend``), the detokenizer, and a scheduler per data-parallel
rank, ``scheduler`` at width one, else ``scheduler-dp<r>`` and the
data-parallel controller, LP ``controller``, which takes every request and
hands it to a rank. A rank's tensor-parallel schedulers step together on the
input its first rank broadcasts, so they belong to that rank's LP and the
table is the same at any TP width. A dense model's DP ranks step on their own,
so each is its own LP and no LP has members.

`check_dispatch` refuses a DP controller dispatch method whose inputs no
channel of the table carries.
"""

from compass.core.clock.authority import PATH_SLACK_S
from compass.core.clock.channels import FRONTEND, TRAFFIC, ChannelTable
from compass.core.clock.identity import LpId
from compass.core.clock.registry import LpRegistry

#: A hop's lookahead where the run file states none: not 0 s, which puts a
#: serving run on deadlock recovery.
HOP_FLOOR_S = 2.0**-14
DETOKENIZER = "detokenizer"
CONTROLLER = "controller"
#: The DP controller's ``--load-balance-method`` values a run holds. Round
#: robin reads nothing but its own counter; ``total_requests`` and
#: ``total_tokens`` pick a rank from the loads each scheduler publishes over
#: shared memory, which no channel carries.
DISPATCH_METHODS = ("round_robin",)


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
    # Every process reads its sockets on its own loop.
    rows = [
        (TRAFFIC.name, frontend, "http", hop(run, "admission_s"), "inline"),
        (frontend, TRAFFIC.name, "stream", hop(run, "stream_s"), "inline"),
        (DETOKENIZER, frontend, "output", out_s, "inline"),
    ]
    if dp == 1:
        schedulers, intake = ["scheduler"], frontend
    else:
        schedulers, intake = [f"scheduler-dp{r}" for r in range(dp)], CONTROLLER
        rows.append((frontend, CONTROLLER, "request", ipc_s, "inline"))
    for r, scheduler in enumerate(schedulers):
        rows.append((intake, scheduler, f"request#dp{r}", ipc_s, "inline"))
        rows.append((scheduler, DETOKENIZER, f"output#dp{r}", out_s, "inline"))
        # Aborts, control replies and health-check answers skip the detokenizer.
        rows.append((scheduler, frontend, f"reply#dp{r}", out_s, "inline"))
    lps = [TRAFFIC.name, frontend, DETOKENIZER, *schedulers]
    return lps + ([CONTROLLER] if dp > 1 else []), rows


def channel_table(run: dict) -> ChannelTable:
    """The channel table of every LP of the run `run` describes."""
    if run.get("pipeline_parallel_size", 1) != 1 or "router_s" in run:
        raise ValueError(
            "the run file states a pipeline or a prefill-decode run; the SGLang "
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


def check_dispatch(method: str) -> None:
    """Refuse the DP controller's dispatch method `method` unless it is one of
    `DISPATCH_METHODS`."""
    if method not in DISPATCH_METHODS:
        raise ValueError(
            f"--load-balance-method {method}: under a Compass run the DP "
            f"controller dispatches only by {', '.join(DISPATCH_METHODS)}; the "
            "load-aware methods read the loads the schedulers publish over "
            "shared memory, which no channel carries"
        )


def topology(run: dict) -> tuple[ChannelTable, None]:
    """The channel table of the run `run` describes; no LP has members."""
    return channel_table(run), None
