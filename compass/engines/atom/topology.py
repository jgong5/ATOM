# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's LPs and the channels between them, from the run file.

`topology(run)` is the channel table every LP of an ATOM run builds and the
members of its engine LPs, which `compass.engines.topology` reads for a run
file naming no other engine. It reads the run file alone and loads no
`atom` module, so the traffic LP needs no engine installed. The table
builders name ATOM's processes:
traffic, a frontend per deployment, its engine LPs, LP ``router`` between
prefill-decode deployments, LP ``lmcache`` and LP ``mooncake_store``; the
channel vocabulary they declare over is `compass.core.clock.channels`.
"""

import re

from compass.core.clock.channels import (
    ANY,
    EARLY_ANSWER,
    HOP_FLOOR_S,  # noqa: F401  # callers read it from here too
    ChannelTable,
    DecodeLead,
    check_hops,
    kind_of,
)
from compass.core.clock.channels import hop as core_hop
from compass.core.clock.identity import LpId
from compass.core.clock.pd import DP_WIDTHS, ROUTER_REACTIONS, prefill_decode_rows
from compass.core.clock.registry import LpRegistry
from compass.core.runfile import (
    LOCAL_GRANTS,
    PIPELINE_LEAD,
    RELAY_FLOOR,
    SERVE_LEAD,
    STORE_PAIRED,
    WIDE_LOCAL_GRANTS,
)

#: Run-file keys for how many deployments of each prefill-decode side run.
INSTANCES = {"P": "prefill_instances", "D": "decode_instances"}
#: The run-file key of a prefill-decode run's prefill pipeline width.
PREFILL_PP = "prefill_pipeline_parallel_size"
#: The run-file key that a prefill-decode run transfers its KV chunked
#: (Mooncake's ``enable_chunked_transfer`` on the prefill side, which
#: `deploy.sh run` sets from PREFILL_KV_EXTRA): `prefill_decode_table`'s
#: `chunked`.
KV_CHUNKED = "kv_chunked"
#: The run-file key that each stage of a pipelined prefill serves its own KV
#: writes (opt-in, `run.kv_serves`: the KV link states a stage's serving,
#: `ServeModel`; `deploy.sh run` sets it from the network file):
#: `prefill_decode_table`'s `serve`.
KV_SERVE = "kv_serve"
#: The run-file key that a prefill-decode run's prefill answers early, as ATOM
#: reads ``ATOM_PD_EARLY_HANDOFF`` on the prefill side (`deploy.sh run` sets
#: it): `prefill_decode_table`'s `early_handoff`. A run file without it runs
#: no early handoff, whatever the variable says (`run.answers_early`).
KV_EARLY_HANDOFF = "kv_early_handoff"
#: The run-file key that takes a decode stream's events but its last past LP
#: ``router``.
STREAM_BYPASS = "stream_bypass"
#: The run-file key of the decode lead's declarations and promises.
DECODE_LEAD = "decode_lead"
#: Beside a pipelined prefill (D3.9), each flat, per run and off by default
#: (`compass.core.runfile`): a serving stage's standing bound on its notices
#: (`SERVE_LEAD`), each pipeline stage's least send and the head's floor on
#: its finishes (`PIPELINE_LEAD`), and a prefill frontend's floor on its
#: relays (`RELAY_FLOOR`). Each needs `DECODE_LEAD`.
D39_KEYS = (SERVE_LEAD, PIPELINE_LEAD, RELAY_FLOOR)
#: The run-file key that says the deployment runs RapidServe.
RAPIDSERVE = "rapidserve"
#: The ``lmcache`` entry's key that ATOM's lookup driver thread runs
#: (``OFFLOAD_MP_LOOKUP_THREAD``, which `run.spec` refuses where it disagrees):
#: `add_lmcache`'s `driven`. False when absent.
LOOKUP_THREAD = "lookup_thread"
#: A ``host`` entry's ``hops``, each optional and the run-file key of its name:
#: the lookaheads of the traffic's request, an engine's ZMQ message in, its
#: output, the stream back, and a prefill-decode run's write request and router
#: forward. Such a run states its decode side's under `DECODE_HOPS`.
HOPS = ("admission_s", "ipc_s", "ipc_out_s", "stream_s", "kv_write_req_s", "router_s")
DECODE_HOPS = "decode_hops"
#: The run-file key of each backend a flag names (`compass.engines.atom.drive.runfile`).
STEP_STUB, STEP_LINEAR, STEP_GRID = "step_stub", "step_linear", "step_grid"

#: Under a decode lead: the kind of traffic's cancels, on a channel of
#: their own to LP router, and of a prefill engine's outputs that finish a
#: request, on a channel of their own to its frontend.
CANCEL, FINISH = "cancel", "finish"
#: Under a decode lead, the router's reactions: a cancel comes on ``cancel``.
LEAD_ROUTER_REACTIONS = {
    "http": ("http",),
    CANCEL: ("http", "relay"),
    "relay": ("relay",),
    "stream": ("stream",),
    "final": ("final",),
    "answer": ("answer",),
}
#: Traffic answers a stream event, a stream's last, or a refusal with a request;
#: it cancels only at a phase's grace deadline, its own timed event.
TRAFFIC_LEAD_REACTIONS = {"stream": ("http",), "final": ("http",), "answer": ("http",)}
#: A prefill frontend relays a request to decode only once its engine
#: finished it (`carriers.with_relay_stamp`, `kv.connector.request_finished`),
#: and refuses one as it comes or once its engine stepped on it.
FRONTEND_P_LEAD_REACTIONS = {
    "http": ("request", "control", "answer"),
    "output": ("request", "control", "answer"),
    FINISH: ("relay", "request", "control", "answer"),
}


def mark_decode_lead(
    table: "ChannelTable",
    lead: DecodeLead,
    pipelined: bool,
    serve_notice: float | None = None,
    stage_sends: tuple[float, ...] | None = None,
    relay_floor: bool = False,
) -> None:
    """The declarations of a decode lead on `table`, whose
    LPs ``traffic``, ``frontend-P<k>``, ``frontend-D<k>`` and ``engine-P<k>``,
    and ``router`` where it is an LP, are a prefill-decode run's. Traffic
    promises its cancels where LP router takes them; without it they go to a
    prefill frontend's own URL on ``http``, which relays none, and traffic
    promises nothing. A prefill engine promises each of its finishing outputs'
    channels, unless its side is `pipelined`, whose stages promise nothing
    and declare no step. A decode frontend takes a relayed request, a cancel
    included, its least intake before it sends its engine anything; a prefill
    engine finishes a request no sooner than its least output step after any
    message, and sends all else at once.

    Beside a pipelined prefill (D3.9): with `serve_notice`, the serving model's
    least notice (`SERVE_LEAD`), each serving stage's ``kv_write_done``
    channels stand at its promise, each ``kv_write_req`` into it opening them
    no sooner than the least notice; with `stage_sends`, each stage's least
    send (`PIPELINE_LEAD`), each stage's pipeline send comes no sooner than
    its least after any input and after the head's ``meta#pp<k>`` no sooner
    than the stages' least sends up to its own with the ``pp_data``
    lookaheads between, less the meta's lookahead; the head finishes only on
    a report, under a floor its ``tokens`` voids, and a later stage never
    (a standing ``+inf``). With `relay_floor` (`RELAY_FLOOR`), each prefill
    frontend relays only a finish, under a floor its ``finish`` voids."""
    step = 0.0 if pipelined else lead.step_s
    table.decode_lead = True
    router = LpId("router") in table.registry.ids()
    if router:
        table.mark_reactions(LpId("router"), LEAD_ROUTER_REACTIONS)
    table.mark_reactions(LpId("traffic"), TRAFFIC_LEAD_REACTIONS)
    table.mark_promising(*(c.name for c in _of(table, "traffic", CANCEL)))
    intake = lead.intake_s
    to_decode = {"request": intake, "control": intake, "stream": 0.0, "final": 0.0}
    for lp in table.registry.ids():
        if lp.name.startswith("frontend-P"):
            table.mark_reactions(lp, FRONTEND_P_LEAD_REACTIONS)
        elif lp.name.startswith("frontend-D"):
            table.mark_reactions(
                lp, {"relay": to_decode, "output": ("stream", "final")}
            )
        elif lp.name.startswith("engine-P"):
            table.mark_reactions(lp, {ANY: {ANY: 0.0, FINISH: step}})
            if not pipelined:
                table.mark_promising(*(c.name for c in _of(table, lp.name, FINISH)))
    if stage_sends is not None:
        _mark_pipeline_lead(table, stage_sends)
    if serve_notice is not None:
        _mark_serve_lead(table, serve_notice)
    # Under any of D3.9's keys every declared delay is also checked at its
    # sender, a decode frontend's least intake among them.
    table.sender_checked = (
        serve_notice is not None or stage_sends is not None or relay_floor
    )
    if relay_floor:
        for lp in table.registry.ids():
            if lp.name.startswith("frontend-P"):
                relays = [c.name for c in _of(table, lp.name, "relay")]
                finishes = [
                    c.name for c in table.channels_into(lp) if kind_of(c.name) == FINISH
                ]
                if relays and finishes:
                    table.mark_floor_group(lp, RELAY_GROUP, relays, finishes)


#: The floor groups of D3.9: a prefill frontend's relays, voided by a finish;
#: a pipeline head's finishes, voided by the last stage's report.
RELAY_GROUP, FINISH_GROUP = "relay", "finish"


def _mark_serve_lead(table: "ChannelTable", notice_s: float) -> None:
    """Each serving stage's ``kv_write_done`` channels stand at its promise,
    each ``kv_write_req`` into it opening them no sooner than `notice_s`,
    the serving model's least notice (`SERVE_LEAD`)."""
    for lp in table.registry.ids():
        done = [c.name for c in _of(table, lp.name, "kv_write_done")]
        if not done or not lp.name.startswith("engine-P"):
            continue
        reqs = [
            c.name for c in table.channels_into(lp) if kind_of(c.name) == "kv_write_req"
        ]
        table.mark_standing(*done, opened_by=reqs, least=notice_s)
        reactions = table.reactions_of(lp) or {ANY: {ANY: 0.0}}
        reactions["kv_write_req"] = {
            **reactions.get(ANY, {ANY: 0.0}),
            "kv_write_done": notice_s,
        }
        table.mark_reactions(lp, reactions)


def _mark_pipeline_lead(table: "ChannelTable", sends: tuple[float, ...]) -> None:
    """Each pipeline stage's least send past any input, `sends[k]` for stage
    ``k``, and past its ``meta#pp<k>``; the head's finish floor group and a
    later stage's finishes never (`PIPELINE_LEAD`)."""
    stages = sorted(
        (
            lp
            for lp in table.registry.ids()
            if re.fullmatch(r"engine-P\d*-pp\d+", lp.name)
        ),
        key=lambda lp: (
            lp.name.rpartition("-pp")[0],
            int(lp.name.rpartition("-pp")[2]),
        ),
    )
    by_side: dict[str, list] = {}
    for lp in stages:
        by_side.setdefault(lp.name.rpartition("-pp")[0], []).append(lp)
    for side in by_side.values():
        if len(side) != len(sends):
            raise ValueError(
                f"{len(sends)} least sends for a pipeline of {len(side)} stages "
                f"({', '.join(lp.name for lp in side)})"
            )
        head, last = side[0], side[-1]
        data = [_of(table, lp.name, "pp_data") for lp in side[:-1]]
        if not all(data):
            raise ValueError(
                f"{PIPELINE_LEAD} declares each stage's least send on its "
                "pp_data, and this pipeline has no such channels (no PP links)"
            )
        l_data = [min(c.lookahead_s for c in cs) for cs in data]
        least_sends, after = {}, {}
        for k, lp in enumerate(side):
            pipe = "tokens" if lp is last else "pp_data"
            pipe_chs = [c.name for c in _of(table, lp.name, pipe)]
            reactions = {ANY: {ANY: 0.0, FINISH: 0.0, pipe: sends[k]}}
            if "pp_data" == pipe:  # a freed slot of the ring sends at once
                reactions["pp_ack"] = {ANY: 0.0, pipe: 0.0}
            if k:
                meta = [
                    c.name for c in table.channels_into(lp) if kind_of(c.name) == "meta"
                ]
                l_meta = min(table.lookahead(m) for m in meta)
                behind = sum(sends[: k + 1]) + sum(l_data[:k]) - l_meta
                reactions["meta"] = {ANY: 0.0, FINISH: 0.0, pipe: max(behind, 0.0)}
                for ch in pipe_chs:
                    after[ch] = {m: max(behind, 0.0) for m in meta}
            table.mark_reactions(lp, reactions)
            least_sends.update(dict.fromkeys(pipe_chs, sends[k]))
            finishes = [c.name for c in _of(table, lp.name, FINISH)]
            if lp is head:
                tokens = [
                    c.name
                    for c in table.channels_into(lp)
                    if kind_of(c.name) == "tokens"
                ]
                if finishes and tokens:
                    table.mark_floor_group(lp, FINISH_GROUP, finishes, tokens)
            elif finishes:
                table.mark_standing(*finishes, at=float("inf"))
        table.mark_least_sends(least_sends, after=after)


def _of(table: "ChannelTable", lp: str, kind: str) -> list:
    """The channels of `kind` out of LP `lp`."""
    return [c for c in table.channels_from(LpId(lp)) if kind_of(c.name) == kind]


def _table(lps: tuple[str, ...], rows: list) -> ChannelTable:
    registry = LpRegistry()
    for lp in lps:
        registry.register(LpId(lp))
    table = ChannelTable(registry)
    for src, dst, kind, lookahead_s, receive in rows:
        table.declare(
            f"{src}->{dst}:{kind}", LpId(src), LpId(dst), lookahead_s, receive
        )
    return table


def _frontend_engine(
    frontend: str, engine: str, ipc_s: float, out_s: float, dp: int = 1
) -> list:
    """Request and control in at `ipc_s`, output back at `out_s`, for each of
    `dp` data-parallel ranks."""
    return [
        row
        for r in range(dp)
        for row in (
            (frontend, engine, f"request#dp{r}", ipc_s, "thread"),
            (frontend, engine, f"control#dp{r}", ipc_s, "thread"),
            (engine, frontend, f"output#dp{r}", out_s, "thread"),
        )
    ]


def _pipeline(
    pp: int,
    ipc_s: float,
    out_s: float,
    links=(),
    engine: str = "engine",
    frontend: str = "frontend",
) -> tuple[tuple[str, ...], list]:
    """The engine LPs ``<engine>-pp<k>`` of a `pp`-stage pipeline and their channels.

    Each stage is an engine of its own to `frontend`, tagged with the index
    ATOM's engine core manager gives it, ``#dp<k>``. The head sends each
    downstream stage its batch on ``meta#pp<k>``, the last stage sends the
    head its output on ``tokens``, and each downstream stage reports KV status
    to the head on ``kv_status``. These are ZMQ IPC messages, so each takes
    `ipc_s`, which must be positive: head to stage and back is a cycle. Each
    stage's output to `frontend` takes `out_s`.

    With `links`, ``(L_data, L_ack)``, each stage sends the next its forward's
    output on ``pp_data#dp0`` and the next returns a rendezvous send's
    completion on ``pp_ack#dp0``, with those lookaheads.
    """
    if not ipc_s > 0.0:
        raise ValueError(
            f"ipc_s is {ipc_s!r}; the {pp} pipeline stages send to the head and "
            "the head to them, a cycle that needs a positive lookahead"
        )
    stages = tuple(f"{engine}-pp{k}" for k in range(pp))
    head, last = stages[0], stages[-1]
    rows = [(last, head, "tokens", ipc_s, "inline")]
    for k, stage in enumerate(stages):
        rows += [
            (frontend, stage, f"request#dp{k}", ipc_s, "thread"),
            (frontend, stage, f"control#dp{k}", ipc_s, "thread"),
            (stage, frontend, f"output#dp{k}", out_s, "thread"),
        ]
        if k:
            rows += [
                (head, stage, f"meta#pp{k}", ipc_s, "inline"),
                (stage, head, "kv_status", ipc_s, "inline"),
            ]
            if links:
                rows += [
                    (stages[k - 1], stage, "pp_data#dp0", links[0], "inline"),
                    (stage, stages[k - 1], "pp_ack#dp0", links[1], "inline"),
                ]
    return stages, rows


def _rapidserve(ipc_s: float, out_s: float) -> tuple[tuple[str, ...], list]:
    """RapidServe's prefill engine LP ``engine-P`` and decode engine LP
    ``engine-D`` and their channels.

    Each is an engine of its own to the frontend, tagged with the index ATOM's
    disaggregated core manager gives it, ``#dp0`` and ``#dp1``. Decode sends
    prefill each request's blocks on ``block_assignment`` and prefill sends
    decode each prefill's end on ``prefill_done``; a thread on each side takes
    them. These are ZMQ IPC messages, so each takes `ipc_s`, which must be
    positive: the two engines send to each other, a cycle. Each engine's output
    to the frontend takes `out_s`.
    """
    if not ipc_s > 0.0:
        raise ValueError(
            f"ipc_s is {ipc_s!r}; RapidServe's two engines send to each other, "
            "a cycle that needs a positive lookahead"
        )
    engines = ("engine-P", "engine-D")
    rows = [
        ("engine-P", "engine-D", "prefill_done", ipc_s, "thread"),
        ("engine-D", "engine-P", "block_assignment", ipc_s, "thread"),
    ]
    for k, engine in enumerate(engines):
        rows += [
            ("frontend", engine, f"request#dp{k}", ipc_s, "thread"),
            ("frontend", engine, f"control#dp{k}", ipc_s, "thread"),
            (engine, "frontend", f"output#dp{k}", out_s, "thread"),
        ]
    return engines, rows


def single_engine_table(
    *,
    admission_s: float,
    ipc_s: float,
    stream_s: float,
    ipc_out_s: float | None = None,
    dp: int = 1,
    pp: int = 1,
    pp_links=(),
    rapidserve: bool = False,
) -> ChannelTable:
    """Traffic, one frontend, one engine, and the channels of each of its `dp`
    data-parallel ranks, ``#dp<rank>``; above pipeline width one, an engine
    LP per stage instead (`_pipeline`), and under `rapidserve` its prefill and
    decode engine LPs (`_rapidserve`).

    The caller declares every lookahead: `admission_s` for the traffic's HTTP
    request, `stream_s` for the stream back, `ipc_s` for each ZMQ message, but
    an engine's output to the frontend, which takes `ipc_out_s` (`ipc_s` when
    None).
    """
    out_s = ipc_s if ipc_out_s is None else ipc_out_s
    engines = ("engine",)
    rows = _frontend_engine("frontend", "engine", ipc_s, out_s, dp)
    if pp > 1:
        engines, rows = _pipeline(pp, ipc_s, out_s, pp_links)
    if rapidserve:
        engines, rows = _rapidserve(ipc_s, out_s)
    return _table(
        ("traffic", "frontend", *engines),
        [
            ("traffic", "frontend", "http", admission_s, "inline"),
            ("frontend", "traffic", "stream", stream_s, "inline"),
        ]
        + rows,
    )


def add_lmcache(
    table: ChannelTable,
    engine: str,
    lmcache_ipc_s: float,
    dp: int = 1,
    driven: bool = False,
) -> None:
    """LP ``lmcache``, the lmcache MP server, and its channels to and from `engine`.

    Per DP rank, ``lookup#dp<r>`` carries the scheduler adapter's requests and
    their replies, which lmcache's client polling thread takes, and
    ``transfer#dp<r>`` every writer rank's STORE or RETRIEVE from the step loop,
    in rank order, and its reply back to it. The server's loop takes every
    request itself. Each is one ZMQ hop of `lmcache_ipc_s`, which must be
    positive: engine to server and back is a cycle.

    `driven`, when a lookup driver runs (`LOOKUP_THREAD`): each
    rank's ``request#dp<r>`` into `engine` and its lookup replies are offering,
    as the input thread offers an arrival's lookup and a reply wakes the
    driver's next pass.
    """
    if not lmcache_ipc_s > 0.0:
        raise ValueError(
            f"lmcache_ipc_s is {lmcache_ipc_s!r}; the engine sends to the lmcache "
            "server and the server back, a cycle that needs a positive lookahead"
        )
    eng, lm = LpId(engine), table.registry.register(LpId("lmcache"))
    kinds = [(f"lookup#dp{r}", "thread") for r in range(dp)]
    kinds += [(f"transfer#dp{r}", "inline") for r in range(dp)]
    for kind, back in kinds:
        table.declare(f"{engine}->lmcache:{kind}", eng, lm, lmcache_ipc_s, "inline")
        table.declare(f"lmcache->{engine}:{kind}", lm, eng, lmcache_ipc_s, back)
    if driven:
        ends = tuple(f":{k}#dp{r}" for r in range(dp) for k in ("request", "lookup"))
        into = table.channels_into(eng)
        table.mark_offering(*(c.name for c in into if c.name.endswith(ends)))


def add_mooncake_store(
    table: ChannelTable,
    engines: list[str],
    store_rpc_s: float,
    dp: int = 1,
    paired: bool = False,
) -> None:
    """LP ``mooncake_store``, a shared Mooncake Store's master, and its channels
    to and from each engine LP of `engines`.

    Per engine and DP rank, ``lookup#dp<r>`` carries the step loop's queries
    and renewals to the master and each reply back, and ``transfer#dp<r>``
    every writer rank's put, in rank order, which gets no reply. Each end takes
    its frames inline. Each is one hop of `store_rpc_s`, which must be
    positive: a query and its reply are a cycle.

    Each rank's ``request#dp<r>`` into each engine is offering: the engine's
    input thread offers an arrival's Store lookup (`offer_lookups`, which
    ATOM's Store scheduler always defines), and the shell hands it to
    `LPRuntime.offer` (`StoreShell._send_lookup`). The marking follows from
    the run file alone, so the authority's process and each engine's agree.
    The Store's replies are taken by the step loop at its next poll, so they
    offer nothing.

    With `paired`, the master answers calls in pairs (`ChannelTable.mark_paired`):
    it answers each query or renewal on its channel's reverse at its job's end
    and sends nothing else, a put getting no reply, and a put's start and
    publication and the eviction rounds, its daemon deadlines, sending nothing
    (`MooncakeStoreLP`).
    """
    if not store_rpc_s > 0.0:
        raise ValueError(
            f"store_rpc_s is {store_rpc_s!r}; an engine queries the Mooncake Store "
            "master and the master replies, a cycle that needs a positive lookahead"
        )
    store = table.registry.register(LpId("mooncake_store"))
    for engine in engines:
        eng = LpId(engine)
        for r in range(dp):
            for src, dst, kind in (
                (eng, store, f"lookup#dp{r}"),
                (store, eng, f"lookup#dp{r}"),
                (eng, store, f"transfer#dp{r}"),
            ):
                name = f"{src.name}->{dst.name}:{kind}"
                table.declare(name, src, dst, store_rpc_s, "inline")
        ends = tuple(f":request#dp{r}" for r in range(dp))
        into = table.channels_into(eng)
        table.mark_offering(*(c.name for c in into if c.name.endswith(ends)))
    if paired:
        table.mark_paired(store)


def prefill_decode_table(
    *,
    admission_s: float,
    ipc_s: float,
    stream_s: float,
    router_s: float,
    kv_write_req_s: float,
    ipc_out_s: float | None = None,
    decode_ipc: tuple[float, float] | None = None,
    dp: int | tuple[int, int] = 1,
    router_in_s: float | None = None,
    prefill: int = 1,
    decode: int = 1,
    prefill_pp: int = 1,
    pp_links=(),
    chunked: bool = False,
    stream_bypass: bool = False,
    decode_lead: DecodeLead | None = None,
    serve: bool = False,
    early_handoff: bool = False,
    serve_notice: float | None = None,
    stage_sends: tuple[float, ...] | None = None,
    relay_floor: bool = False,
) -> ChannelTable:
    """`prefill` prefill and `decode` decode deployments behind the router,
    each with the channels of its data-parallel ranks: `dp` of them on each
    side, or ``(prefill width, decode width)``.

    Requests enter at frontend-P and the stream leaves from frontend-D. Four
    paths cross the router -- the request, the stream, the relay from
    frontend-P to frontend-D, which `chunked` has not, and frontend-P's refusal
    to traffic, ``answer`` (`carriers.answer_channel`) -- and each carries
    its per-request forward cost `router_s`. Without `router_in_s` the router
    has no choice to make, so it is not a process of its own and each path is
    one channel. With it the router
    is LP ``router``, and each path is a hop in, whose lookahead is
    `router_in_s`, and a hop out, which keeps the rest of the path's lookahead;
    both are positive, so `router_in_s` lies strictly between 0 and `router_s`.
    The router receives each hop in on a thread and handles it before the next.
    Under `stream_bypass`, which needs LP ``router``, a decode stream's events
    but its last go straight to traffic, on ``stream`` at the path's whole
    lookahead, since the router does no work on them; its last, ``[DONE]``,
    which ends the request in the router, takes the path's two hops as
    ``final``. The one sum and the two round apart by an ulp or two, so a
    ``[DONE]`` can reach traffic just before or after its stream's events. Decode posts the KV write request to prefill engine to engine,
    above width one on either side on a channel per decode and prefill rank
    pair, ``kv_write_req#dp<decode rank>.dp<prefill rank>``.

    Above one deployment of a role, deployment ``k`` of it is the LPs
    ``frontend-P<k>`` and ``engine-P<k>`` (``-D<k>`` for decode), each with its
    own hops through the router, which chooses among them and so must be an
    LP, and each decode and prefill engine pair has its own write-request
    channels.

    Under `decode_lead`, which needs LP ``router``, traffic's cancels take a
    channel of their own to it, ``cancel``, at its ``http`` hop's lookahead,
    and each prefill engine's outputs that finish a request one of their own
    to its frontend beside each ``output#dp<r>``, ``finish#dp<r>``, at its
    lookahead; and the LPs declare their reactions and promises
    (`mark_decode_lead`).

    Above `prefill_pp` one, each prefill deployment ``P`` is the pipeline
    ``engine-P-pp<k>`` (`_pipeline`, with `pp_links`), and decode writes to its
    head, ``engine-P-pp0``. A pipeline runs at DP width one.

    With `chunked`, Mooncake's chunked transfer: the router sends each request
    to prefill and to decode at once (atomesh's `dispatch_atom_chunked_internal`),
    so traffic has a request path into each frontend and prefill relays
    nothing, its reply drained by the router; and prefill tells decode its write
    is done on ``kv_write_done`` (prefill engine to decode engine, a channel per
    rank pair as ``kv_write_req``, ``#dp<prefill rank>.dp<decode rank>``, at the
    write request's lookahead), from each stage of a pipelined prefill. With
    LP ``router`` the two request paths share their hop in, and the router
    sends on both hops out in the turn that places the request; each prefill
    frontend has a hop into the router, ``relay``, on which the router takes
    its reply and drains it, sending nothing on.

    With `serve` (opt-in: the KV link states a stage's serving,
    `ServeModel`), each stage of a pipelined prefill serves its
    own layers' writes, as Mooncake's stage workers do: decode posts its write
    request to every stage, on a ``kv_write_req`` channel each, and each stage
    tells decode its writes are done on ``kv_write_done`` (stage to decode
    engine, a channel per rank pair as ``kv_write_req``,
    ``#dp<prefill rank>.dp<decode rank>``, at the write request's lookahead).

    With `early_handoff`, prefill's early answer (``ATOM_PD_EARLY_HANDOFF``):
    the paths are as without it, prefill relaying its answer once its
    scheduler first schedules the request and a second message at its
    prefill's end on the same relay. Each prefill engine's scheduler tells its
    frontend when to answer on ``early_answer#dp<r>``, at its output's
    lookahead, and prefill tells decode its write is done on ``kv_write_done``
    as under `chunked`. Not beside `chunked`, whose router never asks prefill
    to answer early, nor above one prefill stage.

    A prefill deployment's ZMQ messages each take `ipc_s`, but an engine's
    output to its frontend, which takes `ipc_out_s` (`ipc_s` when None); a
    decode deployment's take `decode_ipc`, decode's ``(ipc_s, ipc_out_s)``,
    the prefill side's when None.
    """
    out_s = ipc_s if ipc_out_s is None else ipc_out_s
    ipc = {"P": (ipc_s, out_s), "D": decode_ipc or (ipc_s, out_s)}
    dp_p, dp_d = (dp, dp) if isinstance(dp, int) else dp
    if prefill_pp > 1 and dp_p > 1:
        raise ValueError(
            f"a prefill side of {prefill_pp} pipeline stages at DP width {dp_p}: "
            "ATOM runs no pipeline beside DP"
        )
    if max(prefill, decode) > 1 and router_in_s is None:
        raise ValueError(
            f"{prefill} prefill and {decode} decode deployments put a choice in "
            "the router, which makes it an LP: set router_in_s"
        )
    if stream_bypass and router_in_s is None:
        raise ValueError(
            "a stream bypass takes a decode stream past the router LP, and with "
            "no router_in_s there is none: each path is one channel already"
        )
    if (serve_notice is not None or stage_sends or relay_floor) and decode_lead is None:
        raise ValueError(
            "a serving stage's standing bound, a pipeline's least sends and a "
            "relay floor are a decode lead's declarations, and it is off"
        )
    if serve_notice is not None and not serve:
        raise ValueError(
            "a serving stage's standing bound, and no stage serves its writes"
        )
    if serve_notice is not None and dp_p > 1:
        raise ValueError(
            f"a serving stage's standing bound on a prefill side at DP width {dp_p}: "
            "its LP has members, and the bound floors at the LP's clock, not at a "
            "member's that owes rounds"
        )
    if stage_sends is not None and prefill_pp < 2:
        raise ValueError(
            "a pipeline's least sends, and the prefill side runs one stage"
        )
    if early_handoff and chunked:
        raise ValueError(
            "an early handoff beside a chunked transfer: a prefill with "
            "enable_chunked_transfer offers the router no early handoff"
        )
    if early_handoff and prefill_pp > 1:
        raise ValueError(
            f"an early handoff from a prefill of {prefill_pp} pipeline stages is "
            "not simulated: each stage would start its reads from the head's "
            "relay of a write request that comes after its allocation. Run it "
            "with ATOM_PD_EARLY_HANDOFF=0"
        )
    ps = [f"P{k}" if prefill > 1 else "P" for k in range(prefill)]
    ds = [f"D{k}" if decode > 1 else "D" for k in range(decode)]
    # Each deployment's engine LPs and their channels to its frontend.
    engines, rows = {}, []
    for s in ps + ds:
        if s in ps and prefill_pp > 1:
            engines[s], more = _pipeline(
                prefill_pp, *ipc["P"], pp_links, f"engine-{s}", f"frontend-{s}"
            )
        else:
            width = dp_p if s in ps else dp_d
            engines[s] = (f"engine-{s}",)
            more = _frontend_engine(f"frontend-{s}", f"engine-{s}", *ipc[s[0]], width)
        if early_handoff and s in ps:
            more += [
                (
                    f"engine-{s}",
                    f"frontend-{s}",
                    f"{EARLY_ANSWER}#dp{r}",
                    out_s,
                    "thread",
                )
                for r in range(dp_p)
            ]
        if decode_lead is not None and s in ps:
            # Beside each output, its finishing outputs' channel.
            more += [
                (src, dst, FINISH + kind[len("output") :], lookahead, receive)
                for src, dst, kind, lookahead, receive in more
                if kind.startswith("output#")
            ]
        rows += more
    lps = ("traffic", *(lp for s in ps + ds for lp in (f"frontend-{s}", *engines[s])))
    kv = [
        ("kv_write_req", (f"engine-{d}",) * dp_d, (stage,) * dp_p)
        for d in ds
        for p in ps
        for stage in (engines[p] if serve else engines[p][:1])
    ]
    if chunked or serve or early_handoff:
        kv += [
            ("kv_write_done", (stage,) * dp_p, (f"engine-{d}",) * dp_d)
            for p in ps
            for stage in engines[p]
            for d in ds
        ]
    hops, writes = prefill_decode_rows(
        dual=chunked,
        admission_s=admission_s,
        stream_s=stream_s,
        router_s=router_s,
        router_in_s=router_in_s,
        kv_write_req_s=kv_write_req_s,
        kv=kv,
        prefill=ps,
        decode=ds,
    )
    if router_in_s is not None:
        lps += ("router",)
    if stream_bypass:
        # A stream's hops carry its last event alone; the rest go straight.
        streams = [row for row in hops if row[2] == "stream"]
        hops = [row for row in hops if row[2] != "stream"]
        hops += [(src, dst, "final", *rest) for src, dst, _, *rest in streams]
        total = stream_s + router_s
        hops += [(f"frontend-{d}", "traffic", "stream", total, "inline") for d in ds]
    if decode_lead is not None and router_in_s is not None:
        hops.append(("traffic", "router", CANCEL, router_in_s, "thread"))
    table = _table(lps, hops + writes + rows)
    if decode_lead is not None:
        mark_decode_lead(
            table,
            decode_lead,
            prefill_pp > 1,
            serve_notice=serve_notice,
            stage_sends=stage_sends,
            relay_floor=relay_floor,
        )
    elif "router" in lps:
        table.mark_reactions(LpId("router"), ROUTER_REACTIONS)
    return table


def _dp(run: dict, side: str | None = None) -> int:
    """The DP width of `side`'s deployments, ``P`` or ``D``, else the run's."""
    width = run.get("data_parallel_size", 1)
    return run.get(DP_WIDTHS[side], width) if side else width


def _widths(run: dict) -> int | tuple[int, int]:
    """The run's DP width, or a prefill-decode run's (prefill, decode) widths."""
    if "router_s" in run:
        return _dp(run, "P"), _dp(run, "D")
    if named := [k for k in DP_WIDTHS.values() if k in run]:
        raise ValueError(
            f"the run file names {', '.join(named)}, and only a prefill-decode "
            "run has a prefill and a decode side"
        )
    return _dp(run)


def _pp(run: dict, side: str | None = None) -> int:
    """The pipeline width of `side`'s deployments, ``P`` or ``D``, else the
    run's. A prefill-decode run states its prefill side's as `PREFILL_PP`, and
    its decode side runs one stage."""
    pd = "router_s" in run
    if (named := "pipeline_parallel_size" if pd else PREFILL_PP) in run:
        raise ValueError(
            f"the run file names {named}: a prefill-decode run states its prefill "
            f"side's pipeline width as {PREFILL_PP}, and any other run its own as "
            "pipeline_parallel_size"
        )
    if not pd:
        return run.get("pipeline_parallel_size", 1)
    return run.get(PREFILL_PP, 1) if side == "P" else 1


def channel_table(run: dict) -> ChannelTable:
    """The channel table of every LP of the run `run` describes."""
    from compass.engines.atom.kv import mooncake_store_server as store

    pd = "router_s" in run
    if "lmcache" in run and _pp(run, "P") > 1:
        raise ValueError(
            "the run file's lmcache entry and a pipeline above one stage: ATOM's "
            "lmcache_mp does not run under PP"
        )
    table = _engines_table(run)
    if "lmcache" in run:
        add_lmcache(
            table,
            _lmcache_engine(run),
            run.get("lmcache_ipc_s", hop(run, "ipc_s")),
            _dp(run, "P" if pd else None),
            lookup_thread(run),
        )
    paired = _store_paired(run)
    if store.ENTRY in run:
        # Every engine LP of the prefill side, or the run's one engine; of a
        # pipeline, its head stage, the one that schedules.
        names = [lp.name for lp in table.registry.ids()]
        engines = [n for n in names if re.fullmatch(r"engine(-P\d*)?(-pp0)?", n)]
        store.check_entry(run[store.ENTRY])
        rpc_s = store.store_rpc_s(run[store.ENTRY])
        add_mooncake_store(table, engines, rpc_s, _dp(run, "P" if pd else None), paired)
    elif paired:
        raise ValueError(
            f"the run file's {STORE_PAIRED} declares LP mooncake_store's calls, "
            "and the run file holds no mooncake_store entry"
        )
    _add_fabric(run, table)
    check_hops(table)
    return table


def _add_fabric(run: dict, table) -> None:
    """LP ``fabric`` and its channels, where the run file's ``fabric`` entry
    has a term move anything (`compass.engines.atom.kv.fabric.add_fabric`). Refused on
    a run that is not prefill-decode: both terms price bytes between
    deployments."""
    from compass.engines.atom.kv import fabric

    entry = fabric.check_entry(run)
    if entry is None:
        return
    if "router_s" not in run:
        raise fabric.FabricRefusal(
            f"the run file's {fabric.ENTRY} entry prices bytes between a prefill "
            "and a decode deployment, and this run is not prefill-decode"
        )
    fabric.add_fabric(
        table,
        entry,
        _dp(run, "P"),
        _dp(run, "D"),
        hop(run, "kv_write_req_s"),
        _pp(run, "P"),
    )


def lookup_thread(run: dict) -> bool:
    """Whether the run file's ``lmcache`` entry runs ATOM's lookup driver
    thread (`LOOKUP_THREAD`)."""
    driven = run["lmcache"].get(LOOKUP_THREAD, False)
    if not isinstance(driven, bool):
        raise TypeError(
            f"the run file's lmcache entry's {LOOKUP_THREAD} is {driven!r}; it is "
            "true or false"
        )
    return driven


def _lmcache_engine(run: dict) -> str:
    """The engine LP that LP `lmcache` serves: a prefill-decode run's prefill
    side, else the run's one engine."""
    return "engine-P" if "router_s" in run else "engine"


def _engines_table(run: dict):
    bypass = run.get(STREAM_BYPASS, False)
    if not isinstance(bypass, bool):
        raise TypeError(
            f"the run file's {STREAM_BYPASS} is {bypass!r}; it is true or false"
        )
    lead = _decode_lead(run)
    common = {k: hop(run, k) for k in HOPS[:3]}
    pp, links = _pp(run, "P"), ()
    if pp > 1:
        from compass.cost.spec import MachineSpec
        from compass.engines.atom.runner.pp_send import carrier_models, lookaheads

        # The PP carriers read no software pin, so every process reads them alike
        # from the run file's machine as it states it.
        links = lookaheads(carrier_models(MachineSpec.from_mapping(run["machine"])))
    if "router_s" in run:
        return prefill_decode_table(
            **common,
            stream_s=hop(run, f"{DECODE_HOPS}.stream_s"),
            decode_ipc=tuple(hop(run, f"{DECODE_HOPS}.{k}") for k in HOPS[1:3]),
            router_s=hop(run, "router_s"),
            kv_write_req_s=hop(run, "kv_write_req_s"),
            dp=_widths(run),
            router_in_s=run.get("router_in_s"),
            prefill=run.get(INSTANCES["P"], 1),
            decode=run.get(INSTANCES["D"], 1),
            prefill_pp=pp,
            pp_links=links,
            chunked=run.get(KV_CHUNKED, False),
            stream_bypass=bypass,
            decode_lead=lead,
            serve=run.get(KV_SERVE, False),
            early_handoff=run.get(KV_EARLY_HANDOFF, False),
            **_beside_pipeline(run, lead),
        )
    if bypass:
        raise ValueError(
            f"the run file's {STREAM_BYPASS} takes a decode stream past LP router, "
            "and a run of one deployment has none"
        )
    return single_engine_table(
        **common,
        stream_s=hop(run, "stream_s"),
        dp=_widths(run),
        pp=pp,
        pp_links=links,
        rapidserve=run.get(RAPIDSERVE, False),
    )


def _store_paired(run: dict) -> bool:
    """Whether the run file's `STORE_PAIRED` declares LP mooncake_store's
    calls answered in pairs; it needs the decode lead."""
    paired = run.get(STORE_PAIRED, False)
    if not isinstance(paired, bool):
        raise TypeError(
            f"the run file's {STORE_PAIRED} is {paired!r}; it is true or false"
        )
    if paired and _decode_lead(run) is None:
        raise ValueError(
            f"the run file's {STORE_PAIRED} rides its {DECODE_LEAD}, which is off"
        )
    return paired


def _beside_pipeline(run: dict, lead) -> dict:
    """`prefill_decode_table`'s D3.9 arguments from the run file's
    `SERVE_LEAD`, `PIPELINE_LEAD` and `RELAY_FLOOR`, each off unless true and
    each needing `DECODE_LEAD`; the least notice and least sends computed
    from the run file alone, alike in every process."""
    keys = {}
    for key in (SERVE_LEAD, PIPELINE_LEAD, RELAY_FLOOR):
        on = run.get(key, False)
        if not isinstance(on, bool):
            raise TypeError(f"the run file's {key} is {on!r}; it is true or false")
        if on and lead is None:
            raise ValueError(
                f"the run file's {key} rides its {DECODE_LEAD}, which is off"
            )
        keys[key] = on
    out = {"relay_floor": keys[RELAY_FLOOR]}
    if keys[SERVE_LEAD]:
        if not run.get(KV_SERVE, False):
            raise ValueError(
                f"the run file's {SERVE_LEAD} bounds a serving stage's notices, and {KV_SERVE} is off"
            )
        from compass.engines.atom.kv.transfer import least_notice_s

        out["serve_notice"] = least_notice_s(run)
        if out["serve_notice"] <= 0.0:
            raise ValueError(
                f"the run file's {SERVE_LEAD} declares the least notice its "
                "serving model states, 0 here: a law mode's least reads the "
                "call law, which the run file carries as kv_call_law"
            )
    if keys[PIPELINE_LEAD]:
        if _pp(run, "P") < 2:
            raise ValueError(
                f"the run file's {PIPELINE_LEAD} declares a pipeline's least sends, and its prefill runs one stage"
            )
        from compass.engines.atom.runner.host_recurrence import least_pipeline_sends

        # Only the kinds its host laws price: a refused forward's send that
        # beats the bound is refused where it is stamped (D3.9 decision 15).
        out["stage_sends"] = tuple(least_pipeline_sends(run, refused_end=True))
    return out


def _decode_lead(run: dict):
    """The decode lead the run file's `DECODE_LEAD` asks for
    (`channels.DecodeLead`), or None: it needs wide local grants. Without LP
    ``router`` traffic's cancels go to a prefill frontend's own URL, which
    relays none, and traffic promises nothing (D3.9)."""
    lead = run.get(DECODE_LEAD, False)
    if not isinstance(lead, bool):
        raise TypeError(
            f"the run file's {DECODE_LEAD} is {lead!r}; it is true or false"
        )
    if not lead:
        return None
    if "router_s" not in run:
        raise ValueError(
            f"the run file's {DECODE_LEAD} declares a prefill-decode run's LPs, "
            "and this run is of one deployment"
        )
    if not (run.get(LOCAL_GRANTS, True) and run.get(WIDE_LOCAL_GRANTS, False)):
        raise ValueError(
            f"the run file's {DECODE_LEAD} declares what LBTS and the cycle of "
            f"wide local grants follow, and {WIDE_LOCAL_GRANTS} is off"
        )
    return DecodeLead(least_output_step(run), least_intake(run))


def least_output_step(run: dict) -> float:
    """The least device seconds the run file's prefill cost backend charges a
    step that produces output (`CostBackend.least_output_step_s`), alike in
    every process: a step linear law's, the least over its laws that hold a
    prefill vector, times the prefill side's device time factor where the run
    file states one (`device_time_factor.KEY`); 0 s under ``step_roofline``,
    whose roofline only an engine's meta build can price, under any other
    backend, and on a pipelined prefill side, whose stages promise nothing."""
    from compass.cost.deployment import Deployment
    from compass.cost.device_time_factor import KEY
    from compass.pricing import build_backend

    if run.get("step_roofline") or STEP_LINEAR not in run or _pp(run, "P") > 1:
        return 0.0
    laws = (
        run[STEP_LINEAR] if isinstance(run[STEP_LINEAR], list) else [run[STEP_LINEAR]]
    )
    factor = {KEY: run[KEY]} if KEY in run else {}
    prefill = Deployment(side="P")
    return min(
        (
            build_backend({STEP_LINEAR: law, **factor}, prefill).least_output_step_s()
            for law in laws
            if law.get("prefill")
        ),
        default=0.0,
    )


def least_intake(run: dict) -> float:
    """The least seconds a decode frontend's loop charges a relayed request's
    intake (`http_intake`): the lesser of its ``fixed_s`` and ``idle_s``, the
    least over the run file's host entries whose engine config states the
    decode side's DP width, or over every entry where none or all do; 0 s
    where such an entry states no term, or one whose ``per_byte_s`` is
    negative."""
    host = run.get("host")
    entries = host if isinstance(host, list) else [host] if host else []
    width = run.get(DP_WIDTHS["D"])
    decode = [
        e
        for e in entries
        if (e.get("key", {}).get("engine") or {}).get("data_parallel_size") == width
    ]
    terms = [e.get("http_intake") for e in decode or entries]
    if not terms or any(t is None or t["per_byte_s"] < 0.0 for t in terms):
        return 0.0
    return min(min(t["fixed_s"], t.get("idle_s", t["fixed_s"])) for t in terms)


def hops(run: dict) -> dict:
    """Each hop `run`'s channel table reads, by name: a prefill-decode run's
    prefill side's, and its decode side's ``ipc_s``, ``ipc_out_s`` and
    ``stream_s`` as ``decode_hops.<name>``; the run file's value, None where it
    states none."""
    if "router_s" not in run:
        return {k: run.get(k) for k in HOPS[:4]}
    decode = run.get(DECODE_HOPS, {})
    return {k: run.get(k) for k in HOPS if k != "stream_s"} | {
        f"{DECODE_HOPS}.{k}": decode.get(k) for k in HOPS[1:4]
    }


def hop(run: dict, name: str) -> float:
    """The hop `name` of `hops`, `HOP_FLOOR_S` where the run file states none."""
    stated = hops(run)
    if name not in stated:
        raise KeyError(name)
    return core_hop(stated, name)


def _members(table, dp: int | tuple[int, int]) -> dict | None:
    """Each engine LP's members at its DP width above one: rank ``dp<r>`` owns
    the channels whose ``#`` tag names it at that LP's end, ``#dp<r>`` or, on a
    channel between two engine LPs, ``#dp<sender rank>.dp<receiver rank>``. A
    tag's parts other than ``dp<r>`` name no member.
    `dp` is every engine LP's width, or ``(prefill, decode)`` by side."""

    def rank(c, lp):
        tags = [t for t in c.name.rpartition("#")[2].split(".") if t.startswith("dp")]
        return tags[0] if c.source == lp else tags[-1]

    def width(lp):
        if isinstance(dp, int):
            return dp
        return dp[1] if lp.name.startswith("engine-D") else dp[0]

    members = {
        lp: {
            f"dp{r}": [
                c.name
                for c in table.channels_into(lp) + table.channels_from(lp)
                if rank(c, lp) == f"dp{r}"
            ]
            for r in range(width(lp))
        }
        for lp in table.registry.ids()
        if lp.name.startswith("engine") and width(lp) > 1
    }
    return members or None


def topology(run: dict) -> tuple[ChannelTable, dict | None]:
    """The channel table of every LP of the run `run` describes, and its engine
    LPs' members (`_members`)."""
    table = channel_table(run)
    return table, _members(table, _widths(run))
