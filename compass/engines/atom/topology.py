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

from compass.core.clock.authority import PATH_SLACK_S
from compass.core.clock.channels import (
    ANY,
    EARLY_ANSWER,
    ChannelTable,
    DecodeLead,
    kind_of,
)
from compass.core.clock.identity import LpId
from compass.core.clock.registry import LpRegistry
from compass.core.runfile import LOCAL_GRANTS, STORE_PAIRED, WIDE_LOCAL_GRANTS

#: Run-file keys for how many deployments of each prefill-decode side run.
INSTANCES = {"P": "prefill_instances", "D": "decode_instances"}
#: Run-file keys for each prefill-decode side's DP width.
DP_WIDTHS = {"P": "prefill_data_parallel_size", "D": "decode_data_parallel_size"}
#: The run-file key of a prefill-decode run's prefill pipeline width.
PREFILL_PP = "prefill_pipeline_parallel_size"
#: The run-file key that a prefill-decode run transfers its KV chunked
#: (Mooncake's ``enable_chunked_transfer`` on the prefill side, which
#: `deploy.sh run` sets from PREFILL_KV_EXTRA): `prefill_decode_table`'s
#: `chunked`.
KV_CHUNKED = "kv_chunked"
#: The run-file key that each stage of a pipelined prefill serves its own KV
#: writes (opt-in, `run.kv_serves`: the KV link states a stage's serving,
#: `kv.transfer.ServeModel`; `deploy.sh run` sets it from the network file):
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
#: A hop's lookahead where the run file states none: not 0 s, which puts a
#: serving run on deadlock recovery.
HOP_FLOOR_S = 2.0**-14
#: The run-file key of each backend a flag names (`atom.compass.drive.runfile`).
STEP_STUB, STEP_LINEAR, STEP_GRID = "step_stub", "step_linear", "step_grid"

#: LP ``router``'s reactions: each message it handles goes on as one of its own
#: kind, ``final`` a stream's last event under a stream bypass, ``answer`` a
#: prefill frontend's refusal, and a cancel on
#: ``http`` goes on as ``http`` or as ``relay`` (``atom/mesh/src/compass_router.rs``).
ROUTER_REACTIONS = {
    "http": ("http", "relay"),
    "relay": ("relay",),
    "stream": ("stream",),
    "final": ("final",),
    "answer": ("answer",),
}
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
#: and refuses one as it comes.
FRONTEND_P_LEAD_REACTIONS = {
    "http": ("request", "control", "answer"),
    "output": ("request", "control"),
    FINISH: ("relay", "request", "control"),
}


def mark_decode_lead(table: "ChannelTable", lead: DecodeLead, pipelined: bool) -> None:
    """The declarations of a decode lead on `table`, whose
    LPs ``traffic``, ``router``, ``frontend-P<k>``, ``frontend-D<k>`` and
    ``engine-P<k>`` are a prefill-decode run's. Traffic promises its cancels; a
    prefill engine each of its finishing outputs' channels, unless its side is
    `pipelined`, whose stages promise nothing and declare no step. A decode
    frontend takes a relayed request, a cancel included, its least intake
    before it sends its engine anything; a prefill engine finishes a request
    no sooner than its least output step after any message, and sends all
    else at once."""
    step = 0.0 if pipelined else lead.step_s
    table.decode_lead = True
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
) -> ChannelTable:
    """`prefill` prefill and `decode` decode deployments behind the router,
    each with the channels of its data-parallel ranks: `dp` of them on each
    side, or ``(prefill width, decode width)``.

    Requests enter at frontend-P and the stream leaves from frontend-D. Four
    paths cross the router -- the request, the stream, the relay from
    frontend-P to frontend-D and frontend-P's refusal to traffic, ``answer``
    (`carriers.answer_channel`), which `chunked` has not -- and each carries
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
    `kv.transfer.ServeModel`), each stage of a pipelined prefill serves its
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
    if decode_lead is not None and router_in_s is None:
        raise ValueError(
            "a decode lead takes traffic's cancels to the router LP on a channel "
            "of their own, and with no router_in_s there is none"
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
    paths = [("traffic", f"frontend-{p}", "http", admission_s + router_s) for p in ps]
    paths += [(f"frontend-{d}", "traffic", "stream", stream_s + router_s) for d in ds]
    if chunked:
        paths += [
            ("traffic", f"frontend-{d}", "http", admission_s + router_s) for d in ds
        ]
    else:
        paths += [
            (f"frontend-{p}", f"frontend-{d}", "relay", router_s)
            for p in ps
            for d in ds
        ]
        paths += [
            (f"frontend-{p}", "traffic", "answer", stream_s + router_s) for p in ps
        ]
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
    if router_in_s is None:
        hops = [(src, dst, kind, total, "inline") for src, dst, kind, total in paths]
    elif 0.0 < router_in_s < router_s:
        lps += ("router",)
        straight = [p for p in paths if stream_bypass and p[2] == "stream"]
        routed = [p for p in paths if p not in straight]
        routed += [(src, dst, "final", total) for src, dst, _, total in straight]
        # Paths sharing an end share that end's hop.
        hops = dict.fromkeys(
            hop
            for src, dst, kind, total in routed
            for hop in (
                (src, "router", kind, router_in_s, "thread"),
                ("router", dst, kind, total - router_in_s, "inline"),
            )
        )
        hops.update(dict.fromkeys((*path, "inline") for path in straight))
        if decode_lead is not None:
            hops[("traffic", "router", CANCEL, router_in_s, "thread")] = None
        if chunked:
            hops.update(
                dict.fromkeys(
                    (f"frontend-{p}", "router", "relay", router_in_s, "thread")
                    for p in ps
                )
            )
    else:
        raise ValueError(
            f"router_in_s is {router_in_s!r} and router_s {router_s!r}; each hop "
            "through the router LP needs a positive lookahead, so 0 < router_in_s "
            "< router_s"
        )
    pairs = [f"#dp{d}.dp{p}" for d in range(dp_d) for p in range(dp_p)]
    pairs = [""] if pairs == ["#dp0.dp0"] else pairs
    done = [f"#dp{p}.dp{d}" for p in range(dp_p) for d in range(dp_d)]
    done = [""] if done == ["#dp0.dp0"] else done
    table = _table(
        lps,
        [*hops]
        + [
            (
                f"engine-{d}",
                stage,
                "kv_write_req" + pair,
                kv_write_req_s,
                "inline",
            )
            for d in ds
            for p in ps
            for stage in (engines[p] if serve else engines[p][:1])
            for pair in pairs
        ]
        + [
            (stage, f"engine-{d}", "kv_write_done" + pair, kv_write_req_s, "inline")
            for p in ps
            for stage in engines[p]
            for d in ds
            for pair in (done if chunked or serve or early_handoff else ())
        ]
        + rows,
    )
    if decode_lead is not None:
        mark_decode_lead(table, decode_lead, prefill_pp > 1)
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
    for lp in table.registry.ids():
        for c in table.channels_from(lp):
            if c.lookahead_s < 2 * PATH_SLACK_S:
                raise ValueError(
                    f"the lookahead of {c.name} is {c.lookahead_s!r} s; every "
                    "LBTS term leaves off PATH_SLACK_S, and a hop takes twice that"
                )
    return table


def _add_fabric(run: dict, table) -> None:
    """LP ``fabric`` and its channels, where the run file's ``fabric`` entry
    has a term move anything (`atom.compass.kv.fabric.add_fabric`). Refused on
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


def _decode_lead(run: dict):
    """The decode lead the run file's `DECODE_LEAD` asks for
    (`channels.DecodeLead`), or None: it needs wide local grants and LP
    ``router``."""
    lead = run.get(DECODE_LEAD, False)
    if not isinstance(lead, bool):
        raise TypeError(
            f"the run file's {DECODE_LEAD} is {lead!r}; it is true or false"
        )
    if not lead:
        return None
    if "router_s" not in run or run.get("router_in_s") is None:
        raise ValueError(
            f"the run file's {DECODE_LEAD} takes traffic's cancels to LP router, "
            "and a run with no router_in_s has none"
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
    prefill vector; 0 s under ``step_roofline``, whose roofline only an
    engine's meta build can price, under any other backend, and on a
    pipelined prefill side, whose stages promise nothing."""
    from compass.cost.deployment import Deployment
    from compass.pricing import build_backend

    if run.get("step_roofline") or STEP_LINEAR not in run or _pp(run, "P") > 1:
        return 0.0
    laws = (
        run[STEP_LINEAR] if isinstance(run[STEP_LINEAR], list) else [run[STEP_LINEAR]]
    )
    return min(
        (
            build_backend({STEP_LINEAR: law}, Deployment()).least_output_step_s()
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
    value = hops(run)[name]
    return HOP_FLOOR_S if value is None else value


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
