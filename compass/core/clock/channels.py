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
arrival (`compass.core.runtime.LPRuntime.offer`), so the authority grants an LP
waiting in TAR such a message's arrival first (`ClockAuthority`, #3767).

A channel may instead be marked *quiet*: its messages are read at the
receiver's own next look, never acted on at their arrival, so an LP idling in
NER is not granted a quiet message's arrival: the message is released with the
grant that reaches past it (an LP with nothing else to wait for is still woken
by it). LP fabric's answers are quiet (`compass.engines.atom.kv.fabric`): an engine
polls them where it polls the completions it would have priced itself.

An LP may declare its reactions (`ChannelTable.mark_reactions`): per kind of
channel into it, the kinds of channel out of it a message there can provoke,
each with its least delay from the message's arrival to the send; ``*``
stands for every kind not named. A kind it does not list is never provoked,
and an inbound kind it leaves out provokes every kind at 0. `reach` and
`reaction_distance` follow the declarations, `reach` adding each intermediate
receiver's delay. A channel out of an LP may be marked
*promising*: its sender may promise no send on it before a time
(`ClockAuthority`). A promising channel may be *standing* (`mark_standing`):
its promise never falls, so no send on it precedes the promise whatever
provoked it, and `reach` takes no path out on it: its sender's term there
stands for every such send. An LP may name *floor groups* of its channels out
(`mark_floor_group`), each with its own triggers into it: with each TAR or NER
it may state a floor per group, no send on the group's channels before it
until one of the group's triggers is released to it. A pipeline channel may
carry a *least send* (`mark_least_sends`): no send on it leaves sooner than
that many seconds after the forward that makes it began, which its sender
checks.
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
        # Whether its LPs' declarations are a decode lead's (ATOM's adapter's
        # `compass.engines.atom.topology.mark_decode_lead`), whose terms follow
        # them in every state (`ClockAuthority`); and whether each of its
        # declared delays is also checked where its send is stamped (D3.9),
        # a decode frontend's least intake among them.
        self.decode_lead = False
        self.sender_checked = False
        # The LPs that answer calls in pairs (`mark_paired`), an ordered set.
        self._paired: dict[LpId, None] = {}
        # The standing channels (`mark_standing`) -> the promise each stands
        # at before its sender makes one, -inf for none.
        self._standing: dict[str, float] = {}
        # Standing channel -> (the channels into its sender whose messages
        # open sends on it, the least past their arrival) (`mark_standing`).
        self._opened: dict[str, tuple[tuple[str, ...], float]] = {}
        # LP -> floor group -> (its channels out, its triggers in); and each
        # covered channel -> its group (`mark_floor_group`).
        self._floor_groups: dict[
            LpId, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]
        ] = {}
        self._group_of: dict[str, str] = {}
        # Channel -> its least send past its forward's start (`mark_least_sends`).
        self._least_send: dict[str, float] = {}
        # Channel -> input channel -> its sends' least past that input's arrival.
        self._least_after: dict[str, dict[str, float]] = {}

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
        # `float` raises, naming nothing, on an int too far past the largest float.
        largest = math.nextafter(math.inf, 0.0)
        past = isinstance(lookahead_s, int) and abs(lookahead_s) > largest
        lookahead = math.inf if past else float(lookahead_s)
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

    def mark_standing(
        self,
        *names: str,
        at: float = -math.inf,
        opened_by=(),
        least: float = 0.0,
    ) -> None:
        """Mark each channel named, all out of one LP, as promising and
        standing: no send on it precedes the bound its sender stands at,
        whatever provoked it, and `reach` takes no path out on it. The bound
        is the sender's promise, which covers what it holds open; with
        `opened_by`, channels into the sender each message on which opens
        sends no sooner than `least` past its arrival, also the least such
        arrival not covered by a promise yet, plus `least`. A promise is
        refused below that bound, so the bound never falls. Before its sender
        promises, it stands at `at`: ``+inf`` for a channel its sender never
        sends on."""
        if math.isnan(at):
            raise ValueError(f"a standing promise of {names} at NaN")
        if not (math.isfinite(least) and least >= 0.0):
            raise ValueError(
                f"a standing channel's least {least!r} is not finite seconds >= 0"
            )
        senders = {self.channel(n).source for n in names}
        opened_by = tuple(opened_by)
        for name in opened_by:
            if self.channel(name).target not in senders or len(senders) != 1:
                raise ValueError(
                    f"{name} opens sends on {names}, and goes into none of their sender"
                )
        self.mark_promising(*names)
        self._standing.update(dict.fromkeys(names, float(at)))
        for name in names:
            self._opened[name] = (opened_by, float(least))
        self._reach.clear()

    def opened_by(self, name: str) -> tuple[tuple[str, ...], float]:
        """Standing channel `name`'s opening channels and their least: ``((), 0)``
        where none opens sends on it."""
        return self._opened.get(name, ((), 0.0))

    def standing(self, name: str) -> bool:
        """Whether `name`'s promise never falls (`mark_standing`)."""
        return name in self._standing

    def standing_at(self, name: str) -> float:
        """The promise standing channel `name` holds before its sender makes one."""
        return self._standing[name]

    def mark_floor_group(self, lp: LpId, group: str, covered, triggers) -> None:
        """Name `group` of `lp`'s channels out, `covered`, whose floor `lp` may
        state with each TAR or NER: no send on them before it until a message
        on one of `triggers`, channels into `lp`, is released to it. A channel
        is covered by one group at most."""
        self.registry.require(lp)
        covered, triggers = tuple(covered), tuple(triggers)
        for name in covered:
            if self.channel(name).source != lp:
                raise ValueError(
                    f"{lp}'s floor group {group!r} covers {name}, not out of it"
                )
            if self._group_of.get(name, group) != group:
                raise ValueError(
                    f"{name} is covered by {lp}'s floor groups "
                    f"{self._group_of[name]!r} and {group!r}"
                )
        for name in triggers:
            if self.channel(name).target != lp:
                raise ValueError(
                    f"{lp}'s floor group {group!r} is voided by {name}, not into it"
                )
        if not covered:
            raise ValueError(f"{lp}'s floor group {group!r} covers no channel")
        self._floor_groups.setdefault(lp, {})[group] = (covered, triggers)
        self._group_of.update(dict.fromkeys(covered, group))

    def floor_groups(
        self, lp: LpId
    ) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
        """`lp`'s floor groups: name -> (covered channels, triggers)."""
        return self._floor_groups.get(lp, {})

    def floor_group_of(self, name: str) -> str | None:
        """The floor group covering channel `name`, or None."""
        return self._group_of.get(name)

    def mark_least_sends(self, sends: dict, after=None) -> None:
        """Declare, per channel, the least seconds from the start of the
        forward that makes a send on it to that send; and with `after`, per
        channel, ``{input channel: least}``, the least seconds from the
        arrival of the input each send on it answers, the sends and the inputs
        taken in order. Its sender checks both (`LPRuntime.stamp_send`)."""

        def checked(name, least):
            if not (math.isfinite(least) and least >= 0.0):
                raise ValueError(
                    f"the least send on {name} is {least!r}; it is a finite number "
                    "of seconds and not negative"
                )
            return float(least)

        for name, least in sends.items():
            self.channel(name)
            self._least_send[name] = checked(name, least)
        for name, inputs in (after or {}).items():
            source = self.channel(name).source
            for into, least in inputs.items():
                if self.channel(into).target != source:
                    raise ValueError(
                        f"{name} answers {into}, which goes into another LP"
                    )
                self._least_after.setdefault(name, {})[into] = checked(name, least)

    def reactions_of(self, lp: LpId) -> dict[str, dict[str, float]]:
        """A copy of `lp`'s declared reactions, empty where it declares none."""
        return {k: dict(v) for k, v in self._reactions.get(lp, {}).items()}

    def least_after(self, name: str) -> dict[str, float]:
        """The inputs each send on `name` answers, and its least past each."""
        return self._least_after.get(name, {})

    def least_send(self, name: str) -> float:
        """The least seconds from a forward's start to its send on `name`, 0
        where none is declared."""
        return self._least_send.get(name, 0.0)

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
            if out in self._standing:
                # Its promise stands for every send on it: its sender's own
                # term covers whatever provokes one, and a chain ends there.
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


#: The kind of a prefill engine's channel to its frontend under early handoff:
#: when its scheduler first schedules a request, the frontend answers the router.
EARLY_ANSWER = "early_answer"

#: The LP of every engine's HTTP server, whose TAR to ``+inf`` is a stop, and
#: the LP of the client.
FRONTEND, TRAFFIC = LpId("frontend"), LpId("traffic")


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


#: A hop's lookahead where the run file states none: not 0 s, which puts a
#: serving run on deadlock recovery.
HOP_FLOOR_S = 2.0**-14


def hop(run: dict, name: str) -> float:
    """The run file's hop `name`, `HOP_FLOOR_S` where it states none."""
    value = run.get(name)
    return HOP_FLOOR_S if value is None else value


def check_hops(table: ChannelTable) -> None:
    """Refuse `table` if a channel's lookahead is under twice `PATH_SLACK_S`,
    which every LBTS term leaves off once."""
    from .authority import PATH_SLACK_S  # authority imports this module

    for lp in table.registry.ids():
        for c in table.channels_from(lp):
            if c.lookahead_s < 2 * PATH_SLACK_S:
                raise ValueError(
                    f"the lookahead of {c.name} is {c.lookahead_s!r} s; every "
                    "LBTS term leaves off PATH_SLACK_S, and a hop takes twice that"
                )
