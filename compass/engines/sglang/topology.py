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

A run file that states ``router_s`` is a prefill-decode run: a prefill and a
decode server behind the router, LP ``router``. Each server has the LPs above,
named ``-P`` or ``-D``, at its own DP width
(`compass.core.clock.pd.DP_WIDTHS`), and each scheduler of one side has a KV
channel to each of the other. The router sends a request to both servers.

A run file's ``load_balance_method`` names the DP controller's dispatch method.
Under a load-aware one each rank's scheduler has a channel to the controller for
the loads it publishes, quiet as the controller reads them only as it
dispatches. Of a prefill-decode run, the method is the decode server's: a
prefill server's controller reads no loads. `check_dispatch` refuses a server
whose method is not its side's.
"""

from compass.core.clock.channels import FRONTEND, TRAFFIC, ChannelTable, check_hops
from compass.core.clock.channels import hop as core_hop
from compass.core.clock.identity import LpId
from compass.core.clock.pd import DP_WIDTHS, ROUTER_REACTIONS, prefill_decode_rows
from compass.core.clock.registry import LpRegistry

DETOKENIZER = "detokenizer"
CONTROLLER = "controller"
#: The DP controller's ``--load-balance-method`` values that pick a rank from
#: the loads each scheduler publishes.
LOAD_AWARE = ("total_requests", "total_tokens")
#: Every value a run file states, its default first: round robin reads nothing
#: but its own counter.
DISPATCH_METHODS = ("round_robin", *LOAD_AWARE)
#: The kind, less its rank, of the channels that carry the loads.
LOAD = "load#dp"
#: The one value a prefill server's controller takes: a request goes to rank
#: ``bootstrap_room % width``, which is where decode asks for its pages.
FOLLOW_ROOM = "follow_bootstrap_room"
ROUTER = "router"
#: The run-file key that makes a run prefill-decode.
ROUTER_S = "router_s"
#: The KV channels' kinds: decode's pages or its abort to prefill, and
#: prefill's answer, the end of the write or of the abort.
KV_REQ, KV_DONE = "kv_write_req", "kv_write_done"


def hop(run: dict, name: str) -> float:
    """`core_hop`, with ``ipc_out_s`` read as ``ipc_s`` where the run file
    states none."""
    if name == "ipc_out_s" and name not in run:
        name = "ipc_s"
    return core_hop(run, name)


def dp_width(run: dict, side: str = "") -> int:
    """The DP width of `side`'s server, ``P`` or ``D``, else the run's one."""
    width = run.get("data_parallel_size", 1)
    return run.get(DP_WIDTHS[side], width) if side else width


def lp(name: str, side: str = "") -> str:
    """The LP `name` of `side`'s server, or of the run's one server."""
    return f"{name}-{side}" if side else name


def schedulers(run: dict, side: str = "") -> list[str]:
    """`side`'s scheduler LPs, in DP rank order."""
    dp = dp_width(run, side)
    names = ["scheduler"] if dp == 1 else [f"scheduler-dp{r}" for r in range(dp)]
    return [lp(name, side) for name in names]


def load_aware(run: dict, side: str = "") -> bool:
    """Whether `side`'s DP controller dispatches by its ranks' loads, as a
    prefill server's never does."""
    return side != "P" and run.get("load_balance_method") in LOAD_AWARE


def _server(run: dict, side: str = "") -> tuple[list[str], list]:
    """The LPs of one server and the channels between them."""
    ipc_s, out_s = hop(run, "ipc_s"), hop(run, "ipc_out_s")
    frontend, detokenizer = lp(FRONTEND.name, side), lp(DETOKENIZER, side)
    ranks, lps = schedulers(run, side), [frontend, detokenizer]
    # Every process reads its sockets on its own loop.
    rows = [(detokenizer, frontend, "output", out_s, "inline")]
    intake = frontend
    if len(ranks) > 1:
        intake = lp(CONTROLLER, side)
        lps.append(intake)
        rows.append((frontend, intake, "request", ipc_s, "inline"))
    for r, scheduler in enumerate(ranks):
        rows.append((intake, scheduler, f"request#dp{r}", ipc_s, "inline"))
        rows.append((scheduler, detokenizer, f"output#dp{r}", out_s, "inline"))
        # Aborts, control replies and health-check answers skip the detokenizer.
        rows.append((scheduler, frontend, f"reply#dp{r}", out_s, "inline"))
        if load_aware(run, side):
            rows.append((scheduler, intake, f"{LOAD}{r}", ipc_s, "inline"))
    return lps + ranks, rows


def _prefill_decode(run: dict) -> tuple[list[str], list]:
    """The LPs and channels of a prefill-decode run, traffic's among them."""
    if run.get("router_in_s") is None:
        raise ValueError(
            "the run file states router_s and no router_in_s: SGLang's router "
            "sends each request to prefill and to decode and drains prefill's "
            "reply, so it runs as LP router, which router_in_s puts on the clock"
        )
    prefill, decode = schedulers(run, "P"), schedulers(run, "D")
    router, kv = prefill_decode_rows(
        dual=True,
        kv=[(KV_REQ, decode, prefill), (KV_DONE, prefill, decode)],
        **{
            name: hop(run, name)
            for name in (
                "admission_s",
                "stream_s",
                "router_s",
                "router_in_s",
                "kv_write_req_s",
            )
        },
    )
    lps, rows = [ROUTER], router + kv
    for side in DP_WIDTHS:
        names, own = _server(run, side)
        lps += names
        rows += own
    return lps, rows


def channel_table(run: dict) -> ChannelTable:
    """The channel table of every LP of the run `run` describes."""
    for key in ("pipeline_parallel_size", "prefill_pipeline_parallel_size"):
        if run.get(key, 1) != 1:
            raise ValueError(
                f"the run file's {key} is {run[key]}; the SGLang adapter declares "
                "one pipeline stage a server"
            )
    pd = ROUTER_S in run
    method = run.get("load_balance_method", DISPATCH_METHODS[0])
    if method not in DISPATCH_METHODS:
        raise ValueError(
            f"the run file's load_balance_method is {method}; the DP controller "
            f"dispatches only by {', '.join(DISPATCH_METHODS)}"
        )
    if load_aware(run) and dp_width(run, "D" if pd else "") == 1:
        raise ValueError(
            f"the run file's load_balance_method is {method}, and its "
            f"{DP_WIDTHS['D'] if pd else 'data_parallel_size'} is 1: a server of "
            "one DP rank has no DP controller to dispatch by the ranks' loads"
        )
    if not pd and (stated := [k for k in DP_WIDTHS.values() if k in run]):
        raise ValueError(
            f"the run file states {', '.join(stated)} and no router_s: only a "
            "prefill-decode run has a prefill and a decode side"
        )
    if pd:
        lps, rows = _prefill_decode(run)
    else:
        lps, rows = _server(run)
        frontend = FRONTEND.name
        rows += [
            (TRAFFIC.name, frontend, "http", hop(run, "admission_s"), "inline"),
            (frontend, TRAFFIC.name, "stream", hop(run, "stream_s"), "inline"),
        ]
    registry = LpRegistry()
    for name in (TRAFFIC.name, *lps):
        registry.register(LpId(name))
    table = ChannelTable(registry)
    for src, dst, kind, lookahead_s, receive in rows:
        name = f"{src}->{dst}:{kind}"
        table.declare(name, LpId(src), LpId(dst), lookahead_s, receive)
        if kind.startswith(LOAD):
            table.mark_quiet(name)
    if pd:
        table.mark_reactions(LpId(ROUTER), ROUTER_REACTIONS)
    check_hops(table)
    return table


def check_dispatch(run: dict, method: str, side: str = "") -> None:
    """Refuse the dispatch method `method` of `side`'s DP controller unless it
    is the run file's, or on a prefill server `FOLLOW_ROOM`."""
    stated = run.get("load_balance_method", DISPATCH_METHODS[0])
    if side == "P":
        if method != FOLLOW_ROOM:
            raise ValueError(
                f"--load-balance-method {method}: under a Compass run a prefill "
                f"server's DP controller dispatches by {FOLLOW_ROOM}, the rank "
                "decode asks for a request's pages"
            )
    elif method != stated:
        raise ValueError(
            f"--load-balance-method {method}: the run file's load_balance_method "
            f"is {stated}, and the topology is the run file's"
        )


def topology(run: dict) -> tuple[ChannelTable, None]:
    """The channel table of the run `run` describes; no LP has members."""
    return channel_table(run), None
