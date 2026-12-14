# SPDX-License-Identifier: MIT
"""The channels between logical processes, and how far apart that puts them.

A channel is one real communication path from a sending endpoint to a
receiving endpoint, named ``src->dst:kind#inst``. Its lookahead is a floor on
the delay any message on it suffers before it takes effect on the receiver,
and its receive mode says who takes a message off it: ``thread`` when a
transport or handler thread receives and the clock owner releases each message
and waits for it to be handled, ``inline`` when the owner receives it itself.

Lookahead is per channel, not per pair of processes: a frontend and an engine
are joined by several channels, and two processes with no channel between them
have no lookahead at all -- declaring one would describe a path that does not
exist. What a grant needs is the distance ``D(j->i)``: the least summed
lookahead over every channel path from *j* to *i*, infinite when there is none.
Lookahead is static, so the distances are computed once, by Floyd-Warshall,
and again only if a channel is declared afterwards.

A channel into an LP may be marked *offering*: its handler, or a thread its
handler wakes, offers a send that the clock owner makes at the message's
arrival (`atom.utils.clock.LPRuntime.offer`), so the authority grants an LP
waiting in TAR such a message's arrival first (`ClockAuthority`, #3767).

A channel may instead be marked *quiet*: its messages are read at the
receiver's own next look, never acted on at their arrival, so an LP idling in
NER is not granted a quiet message's arrival: the message is released with the
grant that reaches past it (an LP with nothing else to wait for is still woken
by it). LP fabric's answers are quiet (`atom.compass.kv.fabric`): an engine
polls them where it polls the completions it would have priced itself.

An LP may declare its reactions (`ChannelTable.mark_reactions`): per kind of
channel into it, the kinds of channel out of it a message there can provoke,
each with its least delay from the message's arrival to the send; ``*``
stands for every kind not named. A kind it does not list is never provoked,
and an inbound kind it leaves out provokes every kind at 0. `reach` and
`reaction_distance` follow the declarations, `reach` adding each intermediate
receiver's delay. A channel out of an LP may be marked
*promising*: its sender may promise no send on it before a time
(`ClockAuthority`).
"""

import heapq
import math
from dataclasses import dataclass
from enum import StrEnum

from .identity import LpId
from .registry import LpRegistry


class ReceiveMode(StrEnum):
    THREAD = "thread"
    INLINE = "inline"


@dataclass(frozen=True, slots=True)
class Channel:
    """One declared channel. Frozen: the accessors hand it out."""

    name: str
    source: LpId
    target: LpId
    lookahead_s: float
    receive: ReceiveMode


class ChannelTable:
    """The channel list of a run, addressed by channel name."""

    def __init__(self, registry: LpRegistry) -> None:
        self.registry = registry
        self._channels: dict[str, Channel] = {}
        self._distances: dict[tuple[LpId, LpId], float] | None = None
        # Each LP's channels out and in, by name; a declare empties both.
        self._from: dict[LpId, tuple[Channel, ...]] = {}
        self._into: dict[LpId, tuple[Channel, ...]] = {}
        # The offering channels' names, an ordered set; the quiet ones too.
        self._offering: dict[str, None] = {}
        self._quiet: dict[str, None] = {}
        # LP -> inbound channel kind, or ANY -> outbound kind, or ANY -> the
        # least delay from a message there to a send it provokes there; an LP
        # not here reacts on every outbound channel at once.
        self._reactions: dict[LpId, dict[str, dict[str, float]]] = {}
        # target LP -> channel name -> reach(name, target)
        self._reach: dict[LpId, dict[str, float]] = {}
        # The promising channels' names, an ordered set.
        self._promising: dict[str, None] = {}
        # Whether its LPs' declarations are a decode lead's (`mark_decode_lead`),
        # whose terms follow them in every state (`ClockAuthority`).
        self.decode_lead = False
        # The LPs that answer calls in pairs (`mark_paired`), an ordered set.
        self._paired: dict[LpId, None] = {}

    def declare(
        self,
        name: str,
        source: LpId,
        target: LpId,
        lookahead_s: float,
        receive: str,
    ) -> Channel:
        """Declare one channel. A zero lookahead is accepted; it serializes the two ends."""
        self.registry.require(source)
        self.registry.require(target)
        if source == target:
            raise ValueError(
                f"{name!r} joins {source} to itself; a channel crosses two logical processes"
            )
        if name in self._channels:
            raise ValueError(f"{name!r} is already declared as {self._channels[name]}")
        lookahead = float(lookahead_s)
        if not math.isfinite(lookahead) or lookahead < 0.0:
            raise ValueError(
                f"the lookahead of {name!r} must be a finite number of seconds and "
                f"not negative, got {lookahead_s!r}"
            )
        if receive not in tuple(ReceiveMode):
            raise ValueError(
                f"the receive mode of {name!r} must be one of "
                f"{', '.join(ReceiveMode)}, got {receive!r}"
            )
        channel = Channel(name, source, target, lookahead, ReceiveMode(receive))
        self._channels[name] = channel
        self._distances = None
        self._reach.clear()
        self._from.clear()
        self._into.clear()
        return channel

    def channel(self, name: str) -> Channel:
        """The channel called `name`, or a refusal listing every declared name."""
        found = self._channels.get(name)
        if found is None:
            declared = ", ".join(sorted(self._channels)) or "<none>"
            raise KeyError(f"{name!r} is not a declared channel; declared: {declared}")
        return found

    def channels_into(self, lp: LpId) -> tuple[Channel, ...]:
        """Every channel whose receiver is `lp`, by name."""
        self.registry.require(lp)
        if lp not in self._into:
            self._into[lp] = tuple(
                c for _, c in sorted(self._channels.items()) if c.target == lp
            )
        return self._into[lp]

    def channels_from(self, lp: LpId) -> tuple[Channel, ...]:
        """Every channel whose sender is `lp`, by name."""
        self.registry.require(lp)
        if lp not in self._from:
            self._from[lp] = tuple(
                c for _, c in sorted(self._channels.items()) if c.source == lp
            )
        return self._from[lp]

    def mark_offering(self, *names: str) -> None:
        """Mark each channel named as offering: its handler may offer a send."""
        for name in names:
            self.channel(name)
        self._offering.update(dict.fromkeys(names))

    def offering(self, name: str) -> bool:
        """Whether the handler of a message on `name` may offer a send."""
        return name in self._offering

    def mark_quiet(self, *names: str) -> None:
        """Mark each channel named as quiet: its messages are read at the
        receiver's next look, so none ends an idle receiver's grant. A channel
        is offering or quiet, not both."""
        for name in names:
            self.channel(name)
            if name in self._offering:
                raise ValueError(
                    f"{name!r} is offering; a quiet channel offers nothing"
                )
        self._quiet.update(dict.fromkeys(names))

    def quiet(self, name: str) -> bool:
        """Whether a message on `name` is read at its receiver's next look."""
        return name in self._quiet

    def mark_reactions(self, lp: LpId, reactions: dict) -> None:
        """Declare, for each kind of channel into `lp`, the kinds of channel out
        of it that a message there can provoke: a sequence of kinds, each at
        delay 0, or a mapping of each kind to its least delay, in seconds,
        from the message's arrival to the send. `ANY` names every kind not
        named, inbound or outbound. An inbound kind left out can provoke a
        send on every channel out of `lp` at once."""
        self.registry.require(lp)
        declared = {}
        for into, provoked in reactions.items():
            if not isinstance(provoked, dict):
                provoked = dict.fromkeys(provoked, 0.0)
            for out, delay in provoked.items():
                if not (math.isfinite(delay) and delay >= 0.0):
                    raise ValueError(
                        f"{lp}'s delay from {into} to {out} is {delay!r}; it is "
                        "a finite number of seconds and not negative"
                    )
            declared[into] = {out: float(d) for out, d in provoked.items()}
        self._reactions[lp] = declared
        self._reach.clear()

    def declares(self, lp: LpId) -> bool:
        """Whether `lp` declared its reactions."""
        return lp in self._reactions

    def mark_paired(self, lp: LpId) -> None:
        """Declare that `lp` answers calls in pairs. A message on a channel
        ``X->lp:k`` provokes only ``lp->X:k``, its reverse, where the table
        declares it, no sooner than its arrival, and a channel in with no
        reverse provokes nothing; `lp` sends on a reverse only to answer a
        call released to it there, one reply a call; and its daemon deadline
        sends nothing. `ClockAuthority` counts each reverse's unanswered
        calls, starts a reverse with none from the next call's arrival, and
        refuses a reply with none (an orphan reply)."""
        self.registry.require(lp)
        self._paired[lp] = None
        self._reactions[lp] = {}
        self._reach.clear()

    def paired(self, lp: LpId) -> bool:
        """Whether `lp` answers calls in pairs (`mark_paired`)."""
        return lp in self._paired

    def reverse(self, name: str) -> str | None:
        """``Y->X:k`` of channel ``X->Y:k``, where the table declares it,
        else None."""
        c = self.channel(name)
        back = f"{c.target.name}->{c.source.name}:{name.rpartition(':')[2]}"
        return back if back in self._channels else None

    def reacts(self, into: str, out: str) -> bool:
        """Whether a message on `into` can provoke its receiver's send on `out`."""
        return self.reaction_delay(into, out) < math.inf

    def reaction_delay(self, into: str, out: str) -> float:
        """The least seconds from a message on `into` to the send on `out` it
        provokes at its receiver: 0 where the receiver declares none, and
        ``+inf`` where its declaration says it provokes none."""
        target = self.channel(into).target
        if target in self._paired:  # a call provokes its reverse alone
            return 0.0 if out == self.reverse(into) else math.inf
        declared = self._reactions.get(target)
        if declared is None:
            return 0.0
        k_in = kind_of(into)
        provoked = declared.get(k_in, declared.get(ANY))
        if provoked is None:
            return 0.0
        return provoked.get(kind_of(out), provoked.get(ANY, math.inf))

    def mark_promising(self, *names: str) -> None:
        """Mark each channel named as promising: its sender may promise no send
        on it before a time."""
        for name in names:
            self.channel(name)
        self._promising.update(dict.fromkeys(names))

    def promising(self, name: str) -> bool:
        """Whether the sender on `name` may promise no send on it before a time."""
        return name in self._promising

    def reach(self, name: str, target: LpId) -> float:
        """The least lookahead from a message on `name`, at its receiver, to a
        message arriving at `target`, over the sends each receiver's reactions
        allow: zero when `name` goes into `target`."""
        self.registry.require(target)
        if target not in self._reach:
            self._reach[target] = self._reach_into(target)
        return self._reach[target].get(self.channel(name).name, math.inf)

    def reaction_distance(self, source: LpId, target: LpId) -> float:
        """``D(source->target)`` over the reactions: the least lookahead of a
        channel out of `source` plus its reach; zero to itself."""
        if source == target:
            return 0.0
        return min(
            (
                c.lookahead_s + self.reach(c.name, target)
                for c in self.channels_from(source)
            ),
            default=math.inf,
        )

    def _reach_into(self, target: LpId) -> dict[str, float]:
        dist = {c.name: 0.0 for c in self._channels.values() if c.target == target}
        heap = [(0.0, name) for name in sorted(dist)]
        while heap:
            d, out = heapq.heappop(heap)
            if d > dist[out]:
                continue
            via = d + self._channels[out].lookahead_s
            for into in self.channels_into(self._channels[out].source):
                if into.target == target:
                    continue
                # The receiver of `into` sends on `out` its delay later.
                at = via + self.reaction_delay(into.name, out)
                if at < dist.get(into.name, math.inf):
                    dist[into.name] = at
                    heapq.heappush(heap, (at, into.name))
        return dist

    def lookahead(self, name: str) -> float:
        return self.channel(name).lookahead_s

    def recv_mode(self, name: str) -> ReceiveMode:
        return self.channel(name).receive

    def distance(self, source: LpId, target: LpId) -> float:
        """``D(source->target)``: zero to itself, infinite with no channel path."""
        self.registry.require(source)
        self.registry.require(target)
        if source == target:
            return 0.0
        if self._distances is None:
            self._distances = self._floyd_warshall()
        return self._distances.get((source, target), math.inf)

    def _floyd_warshall(self) -> dict[tuple[LpId, LpId], float]:
        # Absent pairs are infinite. Diagonal entries are never read.
        d: dict[tuple[LpId, LpId], float] = {}
        for c in self._channels.values():
            d[c.source, c.target] = min(
                d.get((c.source, c.target), math.inf), c.lookahead_s
            )
        ids = self.registry.ids()
        for k in ids:
            for j in ids:
                for i in ids:
                    via = d.get((j, k), math.inf) + d.get((k, i), math.inf)
                    if via < d.get((j, i), math.inf):
                        d[j, i] = via
        return d


#: In a declaration (`ChannelTable.mark_reactions`), every kind it does not name.
ANY = "*"


def kind_of(name: str) -> str:
    """A channel name's kind: ``http`` of ``traffic->router:http``, ``request``
    of ``frontend->engine:request#dp0``."""
    return name.rpartition(":")[2].partition("#")[0]


#: LP ``router``'s reactions: each message it handles goes on as one of its own
#: kind, ``final`` a stream's last event under a stream bypass, and a cancel on
#: ``http`` goes on as ``http`` or as ``relay`` (``atom/mesh/src/compass_router.rs``).
ROUTER_REACTIONS = {
    "http": ("http", "relay"),
    "relay": ("relay",),
    "stream": ("stream",),
    "final": ("final",),
}
#: Under a decode lead: the kind of traffic's cancels, on a channel of
#: their own to LP router, and of a prefill engine's outputs that finish a
#: request, on a channel of their own to its frontend.
CANCEL, FINISH = "cancel", "finish"
#: The kind of a prefill engine's channel to its frontend under early handoff:
#: when its scheduler first schedules a request, the frontend answers the router.
EARLY_ANSWER = "early_answer"
#: Under a decode lead, the router's reactions: a cancel comes on ``cancel``.
LEAD_ROUTER_REACTIONS = {
    "http": ("http",),
    CANCEL: ("http", "relay"),
    "relay": ("relay",),
    "stream": ("stream",),
    "final": ("final",),
}
#: Traffic answers a stream event, or a stream's last, with a request; it
#: cancels only at a phase's grace deadline, its own timed event.
TRAFFIC_LEAD_REACTIONS = {"stream": ("http",), "final": ("http",)}
#: A prefill frontend relays a request to decode only once its engine
#: finished it (`carriers.with_relay_stamp`, `kv.connector.request_finished`).
FRONTEND_P_LEAD_REACTIONS = {
    "http": ("request", "control"),
    "output": ("request", "control"),
    FINISH: ("relay", "request", "control"),
}


@dataclass(frozen=True, slots=True)
class DecodeLead:
    """What a decode lead's declarations come from, in seconds: the
    least device time a prefill engine's cost backend charges an output step,
    and the least intake a decode frontend charges a relayed request, the
    lesser of its ``http_intake`` term's ``fixed_s`` and ``idle_s``."""

    step_s: float
    intake_s: float

    def __post_init__(self) -> None:
        for name in ("step_s", "intake_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"a decode lead's {name} is {value!r}; it is a finite number "
                    "of seconds and not negative"
                )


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

    `driven`, when a lookup driver runs (``OFFLOAD_MP_LOOKUP_THREAD``): each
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

    Requests enter at frontend-P and the stream leaves from frontend-D. Three
    paths cross the router -- the request, the stream and the relay from
    frontend-P to frontend-D -- and each carries its per-request forward cost
    `router_s`. Without `router_in_s` the router has no choice to make, so it is
    not a process of its own and each path is one channel. With it the router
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
    as under `chunked`. Only with LP ``router``, through which alone the
    answer's two lines reach the run's clock; not beside `chunked`, whose
    router never asks prefill to answer early, nor above one prefill stage.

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
    if early_handoff and router_in_s is None:
        raise ValueError(
            "an early handoff's two answer lines reach the run's clock only "
            "through the router LP, and with no router_in_s there is none"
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
