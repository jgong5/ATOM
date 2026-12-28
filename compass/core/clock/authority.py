# SPDX-License-Identifier: MIT
"""The Clock Authority: which waiting process may move its clock, to when, and
with which messages.

A logical process (LP) asks for time with one of two requests:

* ``TAR`` -- advance to ``t``: its owner has priced an event, and the grant is
  exactly ``t``;
* ``NER`` -- idle until ``t``, which may be ``+inf``: the grant is ``t``, its
  daemon deadline, or the earliest message registered for it, whichever comes
  first. A daemon deadline is a housekeeping timer (a metrics push, a scrape)
  that fires as usual but does not keep the run alive.

Each request carries the requester's send log since its previous request, as
``(channel, seq, arrival)``. The log is registered before the requester's state
changes, so every message an LP produced is known before its clock moves.

``N[j]`` is the earliest time LP *j* could still produce a message: its clock
while it runs; while it waits in TAR, its target (its owner is inside this
call and sends nothing) or the earliest unreleased message on one of its
offering channels, whichever is first; and while it waits in NER, the least of
its target, its daemon deadline and its earliest unreleased message. A waiting LP *i* is granted
exactly ``N[i]``, and only when ``N[i] < min over j != i of (N[j] + D(j->i))``.
``D`` is the channel table's least summed lookahead over every channel path, so
an idle LP between two others does not hide the first from the third. Each
term here, and each term of an ``LBTS`` or of a ceiling's cycle below, leaves
off `PATH_SLACK_S` once. The comparison is strict: a
message not yet reported arrives no earlier than its sender's ``N`` plus that
distance, so a strict grant never reaches it. Waiting LPs are tried in
``(N, name)`` order and the scan restarts after every grant.

The essential horizon ``H`` is the largest TAR target, finite NER target or
registered arrival seen so far; it only grows. A waiting LP is grantable only
while ``N <= H``, so one whose ``N`` is its daemon deadline is held until some
essential time or arrival reaches that deadline. A held deadline delays no
essential grant: its ``N`` exceeds ``H``, and every essential ``N`` is at most
``H``. Because ``H`` is a function of the schedule, not of which running LP
reports first, a daemon deadline fires under every request order or none.

When every LP waits and the strict rule grants none, which only a
zero-lookahead cycle allows, the grantable LP with the least ``(N, name)`` is
granted: nothing is earlier, so nothing earlier can reach it. A message that
then lands at its receiver's current instant belongs to that instant's next
round. When every LP waits and none is grantable, nothing is undelivered and
no essential target is pending: the run is finished, every LP is granted
``+inf``, and the daemon deadlines still held never fire.

An authority built naming a client LP serves `client_runs` client runs, the
count ``+inf`` for no limit, and that test ends one; only the last one's end is
the finish. The end of an earlier one grants the client ``+inf``, which resigns
it, and every other LP its own clock with nothing released, each such reply
marked with the client run's index. The client's row then runs at the latest
clock, holding every other LP until the next client binds and asks.
`on_bind` gives a binding LP its row's clock and the next sequence number of
each channel out of it. `ended` holds every ended client run.

An LP may be declared with members: processes that each hold a runtime for it,
as the ranks of a data-parallel group do. A member names itself in each call,
and each channel into or out of the LP is owned by exactly one member, as the
caller declares; a member may log sends only on channels it owns. The members'
requests are joined into one per round: each member asks every round, all ask
one kind, every TAR asks the same target, and the joined NER's target and
daemon deadline are each the least over the members. A member's TAR may name
later rounds, ascending, which queue behind it: once a round is granted, each
member's next queued round joins the next one, so a round joins once it heads
every member's queue, and each is still its own grant. A call before the
round is complete registers its send log and nothing else: the LP stays
running, so its ``N`` stays at its clock. Every member gets the common grant,
carrying the releases on its own channels only; a member whose call named
later rounds gets one reply, at its last round's grant, with what each of its
rounds released to it.

A member may instead *park*: one call, before it dispatches a forward, that
stands in every later round as NER with no target and no daemon deadline, so
the members still running are joined without it. A TAR meeting a park is
refused as a TAR meeting an NER is. A parked member gets no reply while it is
parked; what a round releases on its channels is held for it. The call that
parks the last member is answered at once: every member leaves at the LP's
clock, the latest grant any of them was given, with the messages held for it.

A finite grant past the simulated-time bound aborts the run with the LP table.
A housekeeping timer nobody declared daemon keeps raising ``H`` and would
otherwise keep the run alive forever.

An authority built with `ceilings` gives each grant to an LP without members,
but a recovery's, a ceiling: the least of ``LBTS(i)``, the grant plus the LP's
shortest cycle ``min over j of D(i->j) + D(j->i)``, its earliest message still
unreleased, and the simulated-time bound. Nothing reaches the LP below it: a
message not yet sent arrives at or past ``LBTS(i)``, and one its own sends
provoke at or past the cycle; a time past the bound is asked for, and aborts
as above. Below it the LP's owner answers its own TARs and NERs, as this
authority would answer them, and reports each such step with its next request,
with how many of the request's logged sends it made before that step. The
authority replays each step as the grant its own request would have had:
registering the sends made before it, recording the reply with what it
releases and counting the grant, so the timeline is that of an LP that asked
every time. An NER asking for messages ahead has every message registered for
it below the ceiling sent with its grant, and the LP releases each in the step
that reaches it. A step outside the LP's clock and ceiling, or past a message
registered for it since, aborts the run.

With `ceilings`, an LP with members gets one at a grant at which some of its
members return while others still ask later rounds: the least of ``LBTS(i)``,
the grant plus the LP's shortest cycle, and the bound. Each later round below
it is granted at once, each its own grant, the members that returned standing
in it, since they owe it; what a round releases to such a member goes ahead in
that member's reply, which carries the ceiling, or the round they stop at when
an offered arrival stops them (below). The member steps its own clock
through those rounds and reports its steps with its send log: in a ``REPORT``,
which gets no reply, or in its call for the rounds left. Until it has, the LP's
``N`` is no later than that member's clock, so no LP is granted past a send it
has yet to log. A request from such a member that does not report exactly
those rounds, each with its own target, aborts the run.

With `wide_ceilings` as well, a ceiling's cycle term is the least, over each
channel ``c`` out of the LP to an LP ``j`` that runs, waits in NER or is
reached on an offering channel, of ``L(c) + D(j->i)``. An LP waiting in TAR
sends nothing before its own next grant, at or past its ``N`` unless an
arrival on an offering channel comes first. A chain of sends bringing one
starts at another LP's own event or a registered message, at or past
``LBTS(i)`` back at the LP, or at the LP's own send, at or past the grant plus
the term over that send's first hop, or ``LBTS(i)`` again where that hop waits
in TAR. So whatever a message to it provokes reaches the LP at or past the
ceiling. A grant
answering a TAR then sends every message below its ceiling ahead, as an NER
asking for them does, and any grant that sends messages ahead has its ceiling
at or below the LP's earliest unreleased arrival on an offering channel, so
that its TAR is granted that arrival first, as without a ceiling.

With `wide_ceilings`, the distances also follow the reactions the channel
table declares (`ChannelTable.mark_reactions`). ``reach(c, i)`` is the least
lookahead from a message on ``c``, at its receiver, to a message arriving at
``i``, over the sends each receiver's declaration allows; ``D(j->i)`` is the
least ``L(c) + reach(c, i)`` over ``j``'s channels out, and the cycle term's
``L(c) + D(j->i)`` is ``L(c) + reach(c, i)``. An LP that declares its
reactions has its own term in another LP's ``LBTS``: ``N[j] + D(j->i)`` while
it runs or waits in TAR, and while it waits in NER the least of its target
and daemon deadline plus ``D(j->i)`` and, per kind of its inbound channels,
the earliest unreleased arrival there plus the least ``reach`` of that kind's
channels. A message not yet registered into ``i`` ends a chain of sends,
which starts at an LP's own event or at a registered message, each later
link a send its sender's declaration allows in reaction to the one before,
so it arrives at or past that term.

Under a table's decode lead
(`compass.engines.atom.topology.mark_decode_lead`), which needs
`wide_ceilings`, a declaration states each provoked send's least delay, which
``reach`` adds at each intermediate receiver, and a sender may promise, per
channel the table marks promising, no send there before a time: the promise
rides its request (`on_request`'s `promises`, or a ``PROMISE``, which gets no
reply) and binds the sends logged after it. A send logged before its
channel's promise plus the channel's lookahead is refused. Raising a promise
is always accepted; lowering one the LP's clock has not reached is accepted
only if no other LP's clock reaches, and no ceiling passes, a term the lower
promise gives, else the run aborts. Each LP that declares or promises then
has one term in another LP's ``LBTS(i)``: the least, over its channels out
``c``, of ``max(P_c, s_c) + L(c) + reach(c, i)``, with ``P_c`` its promise on
``c`` and ``s_c`` its earliest send there. In NER (no member parked), ``s_c``
is the least of its target, its daemon deadline and, per inbound kind that
provokes ``c``, its earliest unreleased arrival plus the delay; running or in
TAR, the least of ``N`` if an own event woke it since its last NER or a kind
released to it since then provokes ``c``, else the later of ``N`` and that
NER's least deadline, a timer pending there, and the same unreleased arrivals
plus their delays, but no sooner than ``N``: running, an unreleased message
arrives at or past its clock, and in TAR its grant releases it. A ceiling's cycle starts a return on the LP's own promised
channel at the later of the grant and the promise, and counts a first hop into
such an LP waiting in TAR as the later of its static term and ``N[j]`` less the
grant plus the least return over what the hop's kind provokes at ``j``, with
no delay there; a first hop into an LP in TAR that neither declares nor
promises is dropped as above.

A channel the table marks offering carries messages whose handler may offer a
send, which the LP's owner makes at the message's arrival (#3767). An LP
waiting in TAR past such a message is granted that arrival first, releasing
what arrives up to it, and asks again; the step table records that grant as
``ARRIVAL``. In an LP with members, only the member the message is for gets
that grant and asks again, the rest staying in the round; no grant holds such
a message for its member: one whose call named later rounds gets its reply at
that grant, and a parked member leaves its park there and parks again. No round
is granted ahead past such a message: the rounds granted ahead stop at the
first one it reaches, and each returned member's held reply carries that round
as its ceiling, so the member steps on its own through the rounds granted ahead
and no further. None is sent ahead of an LP that asks for messages ahead: its
ceiling stops at the earliest.

A channel the table marks quiet carries messages its receiver reads at its
own next look: an LP waiting in NER is not granted such a message's arrival,
which counts toward its ``N`` only while nothing else does (target, daemon
deadline and every other message at ``+inf``), so an LP with nothing else to
wait for is still woken by it; the grant that reaches past it releases it.

Under `PP_QUIET` (opt-in), a pipeline stage past the head (`downstream_stage`)
may state a send floor of ``+inf`` with its NER: until a message is released to
it, it sends nothing, its idle wakes included. Every channel out of it is
covered and every channel into it is a trigger, so its term in another LP's
LBTS is the earliest message still unreleased to it plus the distance on: none
while nothing is on its way to it. A grant releasing it anything voids the
floor; a send it logs under the floor aborts the run. Its grants with a
ceiling carry the essential horizon ``H`` (`Released.horizon`), which only
grows, so the stage may answer its own NER for a daemon deadline at or below
it; and its own NER, as its TARs, may pass its ceiling up to the ceiling less
the cycle term while its sends since the grant allow (`_replay`).

An LP with members states a send floor as a whole: each member states its own
with its TAR or NER, and the LP's is in force while every member's latest one
states one, the least of them. As a quiet stage's, it covers every channel out
of the LP, every channel in is a trigger, and a send logged under it, by any
member, aborts the run. A trigger released to the LP voids its floor and every
member's statement, so none made before the release completes a later floor. A decode group states one at a step every rank of it
idles (the run file's ``decode_idle_floor``, `LPRuntime.advance_group`).

Under `NER_WIDE` (opt-in), every engine LP with no offering channel into it
(`ner_wide_lps`; engine-D of a prefill-decode run, a pipeline's later stages)
gets the same for its NERs, without a floor: its grants with a ceiling carry
the horizon, and its own NER may pass the ceiling up to the ceiling less the
cycle term while its sends since the grant allow, for a daemon deadline only
at or below the horizon. Nothing reaches it below that ceiling, so each step
is the grant its own request would have had; `_replay` checks each.

Nothing here reads a clock, opens a socket or starts a thread. The caller
carries requests in and replies out.
"""

import heapq
import math
from dataclasses import dataclass, field

from .channels import ChannelTable, kind_of
from .identity import LpId

TAR, NER, PARK, REPORT = "TAR", "NER", "PARK", "REPORT"
#: Under a decode lead, a request that only promises (`on_request`'s
#: `promises`), with the send log so far; it gets no reply.
PROMISE = "PROMISE"
#: The step-table event of a TAR's grant short of its target, at an arrival on
#: an offering channel.
ARRIVAL = "ARRIVAL"
RUNNING = "running"
_STANDING = (PARK, math.inf, math.inf)  # a parked member's place in each round
#: What every precomputed term of an LBTS, or of a ceiling's cycle, leaves
#: off its summed lookahead. A sender stamps a message's arrival on the clock
#: it holds, and an LP that sends on what it took, as the router forwards, on
#: the arrival or the clock it reached from it: a message two hops out arrives
#: at ``(t + L1) + L2``, which floats round below ``t + (L1 + L2)``, the sum a
#: term adds to a start, by up to half an ulp of the time at each addition.
#: A grant resting on the sum could pass that message: g1280_3P1D (decode
#: lead, stream bypass) ended at 1051.18 s when traffic stepped on its own to
#: a router-forwarded ``[DONE]`` one ulp below its sender's start plus its
#: straight stream hop. A ceiling adds a cycle's term to its grant, not to the
#: sender's start, so even one hop rounds: through an LP waiting in TAR it is
#: ``g + ((N[j] - g) + L)`` against the send's ``N[j] + L``. 2**-26 s, ~15 ns,
#: covers 16 such roundings at times below 2**24 s; a run file refuses a
#: ``bound_s`` above that and a lookahead under twice this, so every term
#: stays above zero.
PATH_SLACK_S = 2.0**-26
#: Set to 1 (opt-in; unset or 0, nothing changes), the authority honours a
#: downstream pipeline stage's quiet floor and hands it the horizon (the module
#: text). Read by whoever builds the authority (its ``pp_quiet``) and by each
#: stage's process alike; this package reads no environment.
PP_QUIET = "COMPASS_PP_QUIET"


def downstream_stage(name: str) -> bool:
    """An LP named as a pipelined engine's stage past the head,
    ``engine<...>-pp<k>`` with ``k >= 1``
    (`compass.engines.atom.topology._pipeline`)."""
    head, sep, k = name.rpartition("-pp")
    return bool(sep) and head.startswith("engine") and k.isdigit() and int(k) >= 1


def quiet_stages(ids, on: bool = False) -> dict:
    """The LPs among `ids` that `PP_QUIET` makes quiet, as a dict with None
    values: with the switch `on`, each downstream stage whose pipeline's head
    (``<engine>-pp0``) is among `ids` too. A run with no pipelined deployment
    has none, so there the switch is a no-op: every LP's channels, grants and
    replays are as with it off."""
    if not on:
        return {}
    names = dict.fromkeys(i.name for i in ids)
    return dict.fromkeys(
        i
        for i in ids
        if downstream_stage(i.name) and f"{i.name.rpartition('-pp')[0]}-pp0" in names
    )


#: Set to 1 (opt-in; unset or 0, nothing changes), an engine LP with no
#: offering channel into it answers its own NERs past its ceiling (the module
#: text). Read by whoever builds the authority alone (its ``ner_wide``): an LP
#: takes the wider rule only from a grant that carries the horizon.
NER_WIDE = "COMPASS_NER_WIDE"
#: Set to 1 (opt-in; unset or 0, a TAR answered past the ceiling is replayed
#: whole), the authority cuts a TAR it replays at its wide (``tar_cut``), which
#: `PP_QUIET` and `NER_WIDE` both need.
TAR_CUT = "COMPASS_CA_TAR_CUT"
#: Set to 1 (opt-in), the refined LBTS reads the router's outputs by kind
#: (`_answer_maps`'s ``router_cause``).
ROUTER_CAUSE = "COMPASS_CA_ROUTER_CAUSE"


def ner_wide_lps(channels, ids, on: bool = False) -> dict:
    """The LPs among `ids` that `NER_WIDE` lets answer their own NERs past the
    ceiling, as a dict with None values: with the switch `on`, each engine LP
    no offering channel goes into (an offering message's handler may send at
    its arrival, which an own step past it would leave behind)."""
    if not on:
        return {}
    return dict.fromkeys(
        i
        for i in ids
        if i.name.startswith("engine")
        and not any(channels.offering(c.name) for c in channels.channels_into(i))
    )


@dataclass(frozen=True, slots=True)
class LpRow:
    """One LP as the authority sees it."""

    lp: LpId
    state: str  # running, TAR or NER
    now: float
    target: float | None
    n: float  # the earliest time it could still produce a message
    undelivered: tuple[tuple[str, int, float], ...]  # (channel, seq, arrival)
    # (j, j's term in LBTS(lp)), every other LP: N[j] + D(j->lp), but for an
    # LP that declares its reactions, which comes last (`ClockAuthority`)
    row: tuple[tuple[LpId, float], ...]
    binding: LpId | None  # the first least term of `row`, None if none is finite


@dataclass(frozen=True, slots=True)
class ClientRun:
    """One ended client run: its client's clock at binding, the latest LP clock
    at its end, each LP's clock, finite grants and calls served by name at its
    end, and the stall diagnostics printed during it."""

    index: int
    start: float
    end: float
    final_clocks: tuple[tuple[LpId, float], ...]
    grants: dict = field(repr=False)
    diagnostics: int = 0
    requests_served: dict = field(default_factory=dict, repr=False)


class ClockAbort(Exception):
    """The run cannot be trusted any further. Carries every LP's row."""

    def __init__(self, reason: str, table: tuple[LpRow, ...]) -> None:
        super().__init__("\n".join([reason, *map(repr, table)]))
        self.reason = reason
        self.table = table


class BackdatedEvent(ClockAbort):
    """A request that would put a message or a clock into some LP's past."""


class Released(dict):
    """What a grant releases, ``{channel: [(seq, arrival)]}``, and as `ceiling`
    the time below which its LP may advance on its own, or None.

    Each attribute is the class's default until a grant sets it on the
    instance: one is made every grant, so it sets none (jgong5/ATOM#5151)."""

    ceiling: float | None = None
    # The ceiling without its cycle term, below which the LP answers its
    # own TARs while its sends since the grant allow (`_replay`).
    wide: float | None = None
    # Under `PP_QUIET`, a downstream stage's: the essential horizon at the
    # grant, at or below which a daemon deadline would be granted.
    horizon: float | None = None
    # A stop's ``+inf`` grant (`compass.engines.atom.run`'s authority): the run
    # ended where a stop found it, not at the finish.
    stopped: bool = False

    def __init__(self, released=(), /) -> None:
        super().__init__(released)


_INF = math.inf
#: An empty mapping to read in place of a missing entry (#5151). Every use only
#: reads it (`get`, `values`); nothing may write it.
_EMPTY: dict = {}


def _seconds(value, finite: bool, what: str, *args) -> float:
    """`value` as seconds; `what.format(*args)` names it in the refusal, and is
    only formatted for one."""
    seconds = float(value)
    # Comparisons alone, NaN failing each: called a few times a request (#5151).
    if -_INF < seconds < _INF or (seconds == _INF and not finite):
        return seconds
    kind = "a finite number" if finite else "a number"
    raise ValueError(f"{what.format(*args)} must be {kind} of seconds, got {value!r}")


def _by_arrival(ahead: dict, into: tuple) -> list:
    """The messages `ahead` holds, ``{channel: {seq: arrival}}``, as
    ``(arrival, k, n, channel, seq)``, least first: `channel` is ``into[k]``,
    and the message its ``n``-th."""
    if not ahead:  # nothing ahead, as mostly: no generator to sort (#5151)
        return []
    return sorted(
        (a, k, n, name, seq)
        for k, name in enumerate(into)
        for n, (seq, a) in enumerate(ahead.get(name, {}).items())
    )


class ClockAuthority:
    """Every LP's clock and state, and the rule that grants them time.

    `timeline`, when given, receives one ``record(lp, from, to, kind,
    recovered, released, sent)`` call per reply, in issue order: ``released``
    the ``(channel, seq, arrival)`` messages the reply released, ``sent`` those
    logged by the requests it answers, or none for a timeline whose
    ``reads_sent`` is false. `grants` counts each LP's finite grants
    by name, its replayed steps included, and `requests_served` its calls;
    `diagnostics`, the stall diagnostics its serve side printed. `final_clocks`
    is every LP's clock just before the run finished, and ``None`` until it
    has. `members` maps an LP to
    ``{member: names of the channels into or out of it that the member owns}``;
    an LP not in it is its own single caller. `bound_s` is the simulated-time
    bound, ``+inf`` for none. `client` names the LP that joins and resigns for
    each of `client_runs` client runs. `ceilings` gives grants their ceilings,
    and `wide_ceilings` widens them as the module docstring says.
    """

    def __init__(
        self,
        channels: ChannelTable,
        timeline=None,
        members=None,
        bound_s: float = math.inf,
        client: LpId | None = None,
        client_runs: float = 1,
        ceilings: bool = False,
        wide_ceilings: bool = False,
        pp_quiet: bool = False,
        ner_wide: bool = False,
        tar_cut: bool = False,
        router_cause: bool = False,
    ) -> None:
        if not client_runs >= 1 or client is None and client_runs != 1:
            raise ValueError(
                f"{client_runs} client runs over client {client}: a client LP "
                "serves one or more"
            )
        if wide_ceilings and not ceilings:
            raise ValueError(
                "wide ceilings widen the ceilings grants carry, and none do"
            )
        self._channels = channels
        self._bound = _seconds(bound_s, False, "the simulated-time bound")
        self._ids = channels.registry.ids()
        self._now = dict.fromkeys(self._ids, 0.0)
        self._state = dict.fromkeys(self._ids, RUNNING)
        self._target = dict.fromkeys(self._ids)
        self._daemon = dict.fromkeys(self._ids, math.inf)
        self._horizon = -math.inf  # H: the latest essential time seen
        self._into = {
            i: tuple(c.name for c in channels.channels_into(i)) for i in self._ids
        }
        self._offering = {
            i: tuple(name for name in self._into[i] if channels.offering(name))
            for i in self._ids
        }
        self._quiet = {
            i: dict.fromkeys(name for name in self._into[i] if channels.quiet(name))
            for i in self._ids
        }
        # Per channel, seq -> arrival of every registered message not yet
        # released, in registration order.
        self._undelivered = {
            name: {} for names in self._into.values() for name in names
        }
        self._next_seq = dict.fromkeys(self._undelivered, 0)
        # N[j] of every LP, kept current by each call that changes one of its
        # inputs, and D(j->i) of every pair: a grant scan reads both, never
        # recomputing them. Each term kept here and below for an LBTS or a
        # cycle is its summed lookahead less PATH_SLACK_S.
        self._nv = dict.fromkeys(self._ids, 0.0)
        self._lp = {i: i for i in self._ids}
        # With wide ceilings the distances follow the declared reactions, and
        # an LP that declares them takes its terms from `_from_declared`;
        # under a decode lead so does one that promises.
        lead = channels.decode_lead
        if lead and not wide_ceilings:
            raise ValueError(
                "a decode lead's terms follow its declarations under wide "
                "ceilings, and these are not wide"
            )
        self._lead = lead
        far = channels.reaction_distance if wide_ceilings else channels.distance
        declaring = dict.fromkeys(
            j
            for j in self._ids
            if wide_ceilings
            and (
                channels.declares(j)
                or lead
                and (
                    any(channels.promising(c.name) for c in channels.channels_from(j))
                    or bool(channels.floor_groups(j))
                )
            )
        )
        # Standing promises and floor groups are a decode lead's
        # (`compass.engines.atom.topology`, D3.9).
        standing = [
            c.name
            for j in self._ids
            for c in channels.channels_from(j)
            if channels.standing(c.name)
        ]
        grouped_floors = [j for j in self._ids if channels.floor_groups(j)]
        if (standing or grouped_floors) and not lead:
            raise ValueError(
                "standing promises and floor groups are a decode lead's terms, "
                "and this table declares no lead"
            )
        self._from = {
            i: tuple(
                (j, far(j, i) - PATH_SLACK_S)
                for j in self._ids
                if j != i and j not in declaring
            )
            for i in self._ids
        }
        # Each LP j that declares its reactions: its classes, a class being
        # the names of its inbound channels of one kind; each such channel's
        # (j, class); each class's earliest unreleased arrival; and, for each
        # other LP i, (j, D(j->i), the least reach(c, i) over each class).
        self._classes, self._class_of, self._cfirst = {}, {}, {}
        for j in declaring:
            kinds = {}
            for c in channels.channels_into(j):
                # Into an LP that answers calls in pairs, each channel is a
                # class of its own (`ChannelTable.mark_paired`).
                key = c.name if channels.paired(j) else kind_of(c.name)
                kinds.setdefault(key, []).append(c.name)
            self._classes[j] = tuple(tuple(names) for _, names in sorted(kinds.items()))
            for k, names in enumerate(self._classes[j]):
                self._class_of.update(dict.fromkeys(names, (j, k)))
            self._cfirst[j] = [math.inf] * len(self._classes[j])
        self._from_declared = {
            i: tuple(
                (
                    j,
                    channels.reaction_distance(j, i) - PATH_SLACK_S,
                    tuple(
                        min(channels.reach(n, i) for n in names) - PATH_SLACK_S
                        for names in kinds
                    ),
                )
                for j, kinds in self._classes.items()
                if j != i
            )
            for i in self._ids
        }
        # A send floor (`on_request`'s `floor`) covers an LP's channels into an
        # engine LP; a message on a channel into it from no engine LP voids it.
        self._covered = {
            i: dict.fromkeys(
                c.name for c in channels.channels_from(i)
                if c.target.name.startswith("engine")
            )
            for i in self._ids
        }
        self._triggers = {
            i: dict.fromkeys(
                c.name for c in channels.channels_into(i)
                if not c.source.name.startswith("engine")
            )
            for i in self._ids
        }
        # Under `PP_QUIET`: the downstream stages, whose floor (a quiet one,
        # ``+inf``) covers every channel out and is voided by any message in;
        # dicts with None values, read for membership as the ones above. None
        # on a run with no pipeline (`quiet_stages`): there the switch is a no-op.
        self._pp_quiet = quiet_stages(self._ids, pp_quiet)
        # Under `NER_WIDE`: the engine LPs answering their own NERs past the
        # ceiling (none unless set).
        self._ner_wide = ner_wide_lps(channels, self._ids, ner_wide)
        # An LP with members states its floor as a whole (`on_request`), and
        # it covers and is voided as a quiet stage's is.
        grouped = (channels.registry.require(lp) for lp in members or ())
        for i in (*self._pp_quiet, *grouped):
            self._covered[i] = dict.fromkeys(c.name for c in channels.channels_from(i))
            self._triggers[i] = dict.fromkeys(c.name for c in channels.channels_into(i))
        # Under a decode lead, each such LP's channels out in groups that share
        # a start (`_starts_of`): (the promising channel, or None, and per
        # inbound class that provokes them, (class, least delay)); for each
        # other LP i, (j, each group's least L(c) + reach(c, i)). And per LP:
        # the classes released to it since its last NER, whether an own event
        # woke it since, that NER's least deadline, and whether a member of it
        # stood parked in that NER, which is then no idle point.
        # `_starts` keeps each such LP's starts until a call changes one of
        # their inputs, which drops them (`_starts_of`).
        self._groups, self._from_lead, self._starts = {}, {}, {}
        # Per LP, the term of its LBTS that last held it at or below its N
        # (`_due`): (None, j, D(j->i)) from `_from`, (True, j, hs) from
        # `_from_lead`, or (False, j, (d, reach)) from `_from_declared`.
        self._held_by = {}
        # (LP, its LBTS) while a grant the scan found due is made (`_grant_due`).
        self._least = None
        self._live, self._woke, self._timer, self._busy = {}, {}, {}, {}
        self._promise = {}  # promising channel -> its promise
        # Under D3.9's keys a send floor in force raises a group it covers
        # under the lead too (`_starts_of`), as `_raised` raises a plain term.
        self._lead_floors = channels.sender_checked
        # The standing channels, whose promise never falls and whose group
        # starts at it (`_starts_of`); each at its table's promise until its
        # sender makes one.
        self._standing = dict.fromkeys(standing)
        for name in standing:
            if channels.standing_at(name) > -math.inf:
                self._promise[name] = channels.standing_at(name)
        # A standing channel some channels in open sends on: -> (those
        # channels, their least), and the least arrival on them released to
        # its sender since its last promise there, which that promise did
        # not cover (`_standing_start`).
        self._opened = {
            name: channels.opened_by(name)
            for name in standing
            if channels.opened_by(name)[0]
        }
        self._rsince = dict.fromkeys(self._opened, math.inf)
        self._opened_of = {}  # sender -> [(standing channel, its opening channels)]
        for name, (into, _) in self._opened.items():
            src = channels.channel(name).source
            self._opened_of.setdefault(src, []).append((name, into))
        # Floor groups (`ChannelTable.mark_floor_group`): LP -> group -> its
        # triggers; each covered channel -> (its LP, its group); and LP ->
        # group -> the floor in force, stated with its latest TAR or NER and
        # voided by a trigger released to it.
        self._gtriggers = {j: {} for j in grouped_floors}
        self._gcovered = {}
        for j in grouped_floors:
            for group, (covered, triggers) in channels.floor_groups(j).items():
                self._gtriggers[j][group] = triggers
                self._gcovered.update(dict.fromkeys(covered, (j, group)))
        self._gfloor = {}
        for j in declaring if lead else ():
            self._groups[j] = self._grouped(j)
            self._live[j], self._woke[j], self._timer[j] = {}, True, -math.inf
            self._busy[j] = False
        # Per LP that answers calls in pairs (`ChannelTable.mark_paired`), its
        # groups' channels, in `_groups` order; per channel into it with a
        # reverse, that reverse; and per channel out of it, the calls released
        # on its reverse and not yet answered.
        self._paired_groups, self._reply_of, self._unanswered = {}, {}, {}
        for j in self._ids:
            if not channels.paired(j):
                continue
            if not (lead and wide_ceilings):
                raise ValueError(
                    f"{j} answers calls in pairs, whose terms are a decode "
                    "lead's under wide ceilings, and this table declares no lead"
                )
            self._paired_groups[j] = [
                tuple(c.name for c in group)
                for group in self._grouped(j, channels=True)
            ]
            for c in channels.channels_into(j):
                if (back := channels.reverse(c.name)) is not None:
                    self._reply_of[c.name] = back
            for c in channels.channels_from(j):
                self._unanswered[c.name] = 0
        for i in self._ids if lead else ():
            self._from_lead[i] = tuple(
                (
                    j,
                    tuple(
                        min(c.lookahead_s + channels.reach(c.name, i) for c in group)
                        - PATH_SLACK_S
                        for group in self._grouped(j, channels=True)
                    ),
                )
                for j in self._groups
                if j != i
            )
        self._floor = {}  # LP -> its send floor in force
        # LP with members -> member -> the floor its latest TAR or NER stated, or None
        self._stated = {}
        # LP -> its earliest unreleased trigger (`_trigger_pending`), once read
        self._tfirst = {}
        # i -> (j, D(j->i), D over a covered first hop, D over any other)

        def first_hop(j, i, covered):
            return min(
                (
                    c.lookahead_s + (0.0 if c.target == i else channels.distance(c.target, i))
                    for c in channels.channels_from(j)
                    if (c.name in self._covered[j]) == covered
                ),
                default=math.inf,
            )

        # i -> {j: (D over j's covered first hop, D over its others)}, for each
        # j whose covered first hop is the shorter: the terms a floor can raise.
        # Each less PATH_SLACK_S, as every term of an LBTS.
        self._floored = {}
        for i in self._ids:
            pairs = ((j, first_hop(j, i, True), first_hop(j, i, False)) for j, _ in self._from[i])
            self._floored[i] = {
                j: (dc - PATH_SLACK_S, du - PATH_SLACK_S)
                for j, dc, du in pairs
                if dc < du
            }
        # The refined LBTS (`_refined_eit`): each LP's input filters (0 every
        # channel, 1 offering, 2 trigger, 3.. one per answered set), its output
        # groups ((kind, filter): kind 0 any, 1 into an engine under a floor, 2
        # answering that filter alone), and each group's channels out as
        # (target index, lookahead, mask of the target's filters), the least
        # lookahead of each.
        self._cut = tar_cut  # `TAR_CUT`, opt-in
        if (self._pp_quiet or self._ner_wide) and not self._cut:
            # Both widen a grant by its TAR wide, which only the cut states.
            raise ValueError(
                f"{PP_QUIET} / {NER_WIDE} pass a grant's ceiling up to its TAR "
                f"wide, which {TAR_CUT}=1 states: set it with them "
                "(the M3.1 kit does)"
            )
        if router_cause and not self._cut:
            # The router's outputs by kind are read by the refined LBTS alone,
            # which only the cut runs.
            raise ValueError(
                f"{ROUTER_CAUSE}=1 is refused without {TAR_CUT}=1: it reads the "
                "router's outputs by kind in the refined LBTS, which only the cut runs"
            )
        self._index = {i: k for k, i in enumerate(self._ids)}
        answers = _answer_maps(channels, self._ids, router_cause)
        self._filters, self._out_groups, group_of = [], [], {}
        for i in self._ids:
            amap = answers.get(i, {})
            # Each answered set once, in the order of its sorted names.
            sets = sorted(dict.fromkeys(amap.values()))
            self._filters.append(sets)
            self._out_groups.append([(0, 0), (1, 2), *((2, 3 + f) for f in range(len(sets)))])
            for c in channels.channels_from(i):
                if c.name in amap:
                    group_of[c.name] = 2 + sets.index(amap[c.name])
                else:
                    group_of[c.name] = 1 if c.name in self._covered[i] else 0
        self._edges = []
        for x, i in enumerate(self._ids):
            least = [{} for _ in self._out_groups[x]]
            for c in channels.channels_from(i):
                t = c.target
                y = self._index[t]
                mask = 1 | (2 if c.name in self._offering[t] else 0)
                mask |= 4 if c.name in self._triggers[t] else 0
                for f, names in enumerate(self._filters[y]):
                    mask |= (1 << (3 + f)) if c.name in names else 0
                d = least[group_of[c.name]]
                d[y, mask] = min(d.get((y, mask), math.inf), c.lookahead_s)
            self._edges.append(
                [tuple((y, la, m) for (y, m), la in sorted(d.items())) for d in least]
            )
        self._hint = None  # (LP, its refined EIT) for the grant being made
        self.timeline = timeline
        self._sent = {i: [] for i in self._ids}  # logged since its last reply
        self.grants = {i.name: 0 for i in self._ids}
        self.requests_served = {i.name: 0 for i in self._ids}  # by LP name
        self.diagnostics = 0
        self._diagnosed = 0  # `diagnostics` at the open client run's start
        self.final_clocks = None
        self._client = client and self._lp[channels.registry.require(client)]
        self._client_runs = client_runs
        self.ended: list[ClientRun] = []
        self._start = 0.0  # the open client run's start
        self._members = {}  # LP -> its member names, sorted
        self._owner = {}  # LP -> channel into or out of it -> the member owning it
        self._round = {}  # LP -> member -> (kind, t, daemon) of the round being joined
        self._parked = {}  # LP -> parked member -> {channel: releases held for it}
        self._queued = {}  # LP -> member -> later TAR rounds asked, not yet joined
        # LP -> member whose reply is held -> (the round that sends it,
        # {channel: releases held for it until then}, the grant it carries)
        self._held = {}
        # LP -> member -> [its clock, the rounds granted ahead of it that it
        # has not yet reported]
        self._owing = {}
        self._ceilings = ceilings
        self._ceiling = {}  # LP -> the ceiling of its latest grant
        self._ahead = {}  # LP -> channel -> {seq: arrival} sent ahead, not yet reached
        self._asks = {}  # LP -> whether its pending NER asked for messages ahead
        # Without wide ceilings: LP -> its shortest cycle, min over j of
        # D(i->j) + D(j->i), less PATH_SLACK_S once.
        self._cycle = {}
        self._wide = wide_ceilings
        # With them: LP -> (L(c) + reach(c, i), j, whether c is offering, c's
        # name, and the least return from j over what c provokes there with
        # no delay at j where j has a term of its own under a decode lead,
        # else None) for each channel c out of it, to LP j, least first: its
        # cycles by their first hop.
        self._returns = {}
        for i in self._ids if ceilings else ():
            if not wide_ceilings:
                back = [channels.distance(i, j) + d for j, d in self._from[i]]
                self._cycle[i] = min(back, default=math.inf)
                continue
            hops = [(c, self._lp[c.target]) for c in channels.channels_from(i)]
            self._returns[i] = sorted(
                [
                    (
                        c.lookahead_s + channels.reach(c.name, i) - PATH_SLACK_S,
                        j,
                        channels.offering(c.name),
                        c.name,
                        self._tar_hop(c, i) if j in self._groups else None,
                    )
                    for c, j in hops
                ],
                key=lambda hop: hop[0],
            )
        # LP -> its latest grant's ceiling less the cycle term, for its TARs
        self._tar_wide = {}
        # LP -> min over its sends since its latest grant of the arrival plus
        # the least distance from the receiver back to it
        self._sent_min = {}
        # LP -> channel out of it -> the least distance from its receiver back
        self._back = {
            i: {c.name: channels.distance(c.target, i) for c in channels.channels_from(i)}
            for i in self._ids
        }
        for lp, owned in (members or {}).items():
            channels.registry.require(lp)
            if not owned:
                raise ValueError(f"{lp} is declared with an empty member list")
            touching = dict.fromkeys(
                [*self._into[lp], *(c.name for c in channels.channels_from(lp))]
            )
            listed = dict.fromkeys(name for names in owned.values() for name in names)
            self._owner[lp] = {}
            for name in sorted(touching | listed):
                owners = sorted(m for m, names in owned.items() if name in names)
                if name not in touching:
                    raise ValueError(
                        f"{' and '.join(owners)} of {lp} owns {name}, which "
                        f"neither goes into nor comes out of {lp}"
                    )
                if len(owners) != 1:
                    raise ValueError(
                        f"{name} goes into or out of {lp}, and "
                        + (
                            f"its members {' and '.join(owners)} each own it"
                            if owners
                            else f"none of its members {', '.join(sorted(owned))} owns it"
                        )
                    )
                self._owner[lp][name] = owners[0]
            self._members[lp] = tuple(sorted(owned))
            self._round[lp], self._parked[lp] = {}, {}
            self._queued[lp], self._held[lp], self._owing[lp] = {}, {}, {}

    def on_request(
        self,
        lp: LpId,
        kind: str,
        t: float,
        log,
        t_daemon: float = math.inf,
        member: str | None = None,
        steps=(),
        ahead: bool = False,
        rounds=(),
        promises=(),
        floor=None,
        floors=(),
    ) -> list:
        """Register `lp`'s send log, record its request, and grant what is due.

        `t_daemon` is an NER's daemon deadline, ``+inf`` for none. `member`
        names the caller when `lp` has members, and is ``None`` otherwise.
        `steps` are the LP's own steps below its ceiling since its last grant,
        as ``(kind, t, G, n)``: asked `t`, answered `G`, after the first `n`
        entries of `log`. `ahead` asks an NER's grant to send every message
        below its ceiling. `rounds` are a member's later TAR rounds, each past
        the one before, asked in the same call. A ``REPORT`` is a member's
        `steps` through the rounds granted ahead of it, `t` the clock they
        reach, with its send log; it gets no reply. `promises` are
        ``(channel, t)``, each a promise of no send on that promising channel
        out of `lp` before `t`, binding the sends logged after this request;
        a ``PROMISE`` makes them alone, with its send log, and gets no reply.
        `floor` is a TAR's or NER's send floor: no message on a covered
        channel out of `lp` departs before it until a trigger is released to
        `lp`; ``None`` states none. A trigger sent ahead of `lp` that its
        steps have not reached is one it has not seen yet: the floor in force
        is no later than its arrival. A member states its own, and the LP's is
        in force while every member's latest TAR or NER states one.
        `floors` are a TAR's or NER's ``(group, t)``, each a floor on one of
        `lp`'s floor groups (`ChannelTable.mark_floor_group`): no message on
        its channels departs before `t` until one of its triggers is released
        to `lp`; a group it leaves out has none.
        Returns the replies made due, as ``(lp, G, released)`` in the order
        issued, where ``released`` maps each channel into that LP to its newly
        released ``(seq, arrival)`` pairs; a member's reply is addressed
        ``(lp, member)`` and carries its own channels only. The requester is
        absent when its reply is held. Once the run is finished, every LP has
        had its ``+inf`` reply, and a request changes nothing and returns none.
        """
        if self.final_clocks is not None:
            return []
        # The registered object itself: every lookup below then matches by
        # identity rather than by calling LpId.__eq__.
        lp = self._lp.get(lp) or self._channels.registry.require(lp)
        self.requests_served[lp.name] += 1
        members = self._members.get(lp, ())
        if member not in (members or (None,)):
            raise KeyError(
                f"{lp} was called by member {member!r}; its members: "
                + (", ".join(members) or "none")
            )
        if self._state[lp] != RUNNING:
            raise BackdatedEvent(
                f"{lp} sent {kind} while waiting in {self._state[lp]}; only a "
                "running LP can produce a request",
                self.lp_table(),
            )
        if kind not in (TAR, NER, PARK, REPORT, PROMISE):
            raise ValueError(
                f"{kind!r} is not one of {TAR}, {NER}, {PARK}, {REPORT}, {PROMISE}"
            )
        if kind in (PARK, REPORT) and not members:
            raise ValueError(
                f"{lp} sent {kind}; only a member of an LP with members does"
            )
        if (promises or kind == PROMISE) and not self._lead:
            raise ValueError(f"{lp} promised {list(promises)} with no decode lead")
        t = _seconds(t, kind in (TAR, REPORT), "the {} target of {}", kind, lp)
        daemon = _seconds(t_daemon, False, "the daemon deadline of {}", lp)
        if kind == TAR and daemon != math.inf:
            raise ValueError(
                f"{lp} sent TAR with daemon deadline {daemon}; only NER has one"
            )
        rounds = [_seconds(r, True, "a round {} asked", lp) for r in rounds]
        if rounds and (
            kind != TAR
            or not members
            or not all(a < b for a, b in zip([t, *rounds], rounds))
        ):
            raise ValueError(
                f"{lp} asked {kind} rounds {[t, *rounds]}; only a member's TAR "
                "asks later rounds, each past the one before"
            )
        log = self._catch_up(lp, steps, log, member)
        owing = self._owing.get(lp, _EMPTY).get(member)
        if owing is not None and owing[1]:
            raise ClockAbort(
                f"{lp}: {member} sent {kind} before reporting the rounds "
                f"{owing[1]} granted ahead of it",
                self.lp_table(),
            )
        if kind == PROMISE:  # it asks for no time
            t = self._now[lp]
        if kind == REPORT and (owing is None or t != owing[0]):
            raise ClockAbort(
                f"{lp}: {member} reported its clock at {t}, but "
                + (
                    "no round was granted ahead of it"
                    if owing is None
                    else f"its last round granted ahead is {owing[0]}"
                ),
                self.lp_table(),
            )
        now = self._now[lp]
        if t < now or daemon < now:
            asked = f"{kind}({t})" if t < now else f"daemon deadline {daemon}"
            raise BackdatedEvent(
                f"{lp} asked for {asked} behind its own clock at {now}",
                self.lp_table(),
            )
        if kind != TAR and any(self._ahead.get(lp, _EMPTY).values()):
            raise ClockAbort(
                f"{lp} asked {kind} with messages sent ahead of it unreached",
                self.lp_table(),
            )
        if members and kind not in (REPORT, PROMISE):
            self._refuse_unjoinable(lp, member, kind, t)
        for name, seq, arrival in log:
            self._register(lp, name, seq, arrival, member)
        if kind in (TAR, NER):
            if floor is not None:
                floor = _seconds(floor, False, "the send floor of {}", lp)
                # A trigger sent ahead and not yet reached: the LP has not
                # seen it, and may send from its arrival on.
                ahead = self._ahead.get(lp, {})
                for name in self._triggers[lp]:
                    floor = min([floor, *ahead.get(name, {}).values()])
            if member is not None:
                # A group's floor is in force while every member's latest TAR
                # or NER states one: the least of them.
                stated = self._stated.setdefault(lp, {})
                stated[member] = floor
                whole = len(stated) == len(members) and None not in stated.values()
                floor = min(stated.values()) if whole else None
            if floor is None:
                self._floor.pop(lp, None)
            else:
                self._floor[lp] = floor
            self._state_floors(lp, member, floors)
        elif floors:
            raise ValueError(
                f"{lp} stated floor groups with {kind}; only a TAR or NER does"
            )
        timeline = self.timeline
        if timeline is not None and getattr(timeline, "reads_sent", True):
            self._sent[lp] += map(tuple, log)
        for name, at in promises:  # binding only the sends logged after them
            self._promise_on(lp, member, name, at)
        if owing is not None:  # its sends are logged: N may rise
            del self._owing[lp][member]
            self._nv[lp] = self._n(lp)
            self._starts.pop(lp, None)
        if kind in (REPORT, PROMISE):  # no wait, no reply
            return self._address(self._grant_due())
        self._asks[lp] = ahead and kind == NER
        if members:
            joined, parked = self._round[lp], self._parked[lp]
            joined[member] = _STANDING if kind == PARK else (kind, t, daemon)
            if rounds:
                self._queued[lp][member] = rounds
                own = self._own_into(lp, member)
                self._held[lp][member] = (rounds[-1], own, rounds[-1])
            if kind == PARK:
                parked[member] = self._own_into(lp, member)
            if len(joined) < len(members):
                return [] if owing is None else self._address(self._grant_due())
            if len(parked) == len(members):
                return self._release(lp)
            kind = NER if kind == PARK else kind
            t = min(asked for _, asked, _ in joined.values())
            daemon = min(deadline for _, _, deadline in joined.values())
            joined.clear()
            joined.update(dict.fromkeys(parked, _STANDING))
        self._wait(lp, kind, t, daemon)
        return self._address(self._grant_due())

    def on_bind(self, lp: LpId) -> tuple[float, dict[str, int]]:
        """What `lp` starts from when it binds: its row's clock, and the next
        sequence number of each channel out of it."""
        out = self._channels.channels_from(lp)
        return self._now[lp], {c.name: self._next_seq[c.name] for c in out}

    def _promise_on(self, lp: LpId, member, name: str, at) -> None:
        """`lp`, through `member`, promises no send on `name` before `at`. A
        lower promise than one its clock has not reached stands only if no
        other LP's clock reaches, and no ceiling passes, a term it gives."""
        at = float(at)  # -inf withdraws it
        if math.isnan(at):
            raise ValueError(f"{lp} promised NaN on {name}")
        channel = self._channels.channel(name)
        refusal = None
        if channel.source != lp or not self._channels.promising(name):
            refusal = f"{lp} promised on {name}, which is no promising channel of its"
        elif member is not None and self._owner[lp][name] != member:
            refusal = (
                f"{lp}: {member} promised on {name}, which {self._owner[lp][name]} owns"
            )
        if refusal is not None:
            raise ClockAbort(refusal, self.lp_table())
        before = self._promise.get(name, -math.inf)
        if name in self._standing:
            least = self._opened.get(name, ((), 0.0))[1]
            bound = min(before, self._rsince.get(name, math.inf) + least)
            if at < bound:
                raise ClockAbort(
                    f"{lp} promised {at} on standing {name}, below the bound "
                    f"{bound} it stood at: a standing bound never falls",
                    self.lp_table(),
                )
            if name in self._rsince:  # what it opened since is covered now
                self._rsince[name] = math.inf
            # Every other LP's term reads its bound (`_standing_start`), not
            # the promise alone, and the check above keeps the bound from
            # falling, so no grant or ceiling resting on it is passed. A
            # promise of `+inf`, no write open, already stood at its clock
            # plus the least notice; one over a write opened since stands at
            # that write's arrival plus the least notice or later.
            self._promise[name] = at
            self._starts.pop(lp, None)
            return
        self._promise[name] = at
        self._starts.pop(lp, None)
        if at >= before or before <= self._clock_of(lp, member):
            return
        self._starts.clear()
        over = [
            (i, term)
            for i, terms in self._from_lead.items()
            for j, hs in terms
            if j is lp
            for term in (min(s + h for s, h in zip(self._starts_of(lp), hs)),)
            if self._now[i] >= term or self._ceiling.get(i, -math.inf) > term
        ]
        self._starts.clear()
        if over:
            self._promise[name] = before
            named = ", ".join(f"{i} (its term {term})" for i, term in over)
            raise ClockAbort(
                f"{lp} lowered its promise on {name} from {before} to {at}, "
                f"below a clock or ceiling already resting on it: {named}",
                self.lp_table(),
            )

    def _state_floors(self, lp: LpId, member, floors) -> None:
        """`lp`'s floor groups' floors as its TAR or NER states them, each
        no later than a trigger of its group sent ahead of `lp` and not yet
        reached; a group it leaves out has none from now on."""
        groups = self._gtriggers.get(lp)
        if not floors:
            if groups is not None and self._gfloor.pop(lp, None) is not None:
                self._starts.pop(lp, None)
            return
        if member is not None:
            raise ValueError(
                f"{lp}: member {member} stated floor groups; an LP with members "
                "states none"
            )
        if groups is None:
            raise ValueError(
                f"{lp} stated floor groups {[g for g, _ in floors]}, and declares none"
            )
        ahead, stated = self._ahead.get(lp, {}), {}
        for group, at in floors:
            if group not in groups:
                raise ValueError(
                    f"{lp} stated a floor on {group!r}, no floor group of its"
                )
            at = _seconds(at, False, "the floor of {}", lp)
            for name in groups[group]:
                at = min([at, *ahead.get(name, {}).values()])
            stated[group] = at
        self._gfloor[lp] = stated
        self._starts.pop(lp, None)

    def _wait(self, lp: LpId, kind: str, t: float, daemon: float) -> None:
        """`lp` waits in `kind`, asking `t` with daemon deadline `daemon`."""
        if t < math.inf:
            self._horizon = max(self._horizon, t)
        self._state[lp], self._target[lp], self._daemon[lp] = kind, t, daemon
        self._nv[lp] = self._n(lp)
        self._starts.pop(lp, None)
        if kind == NER and lp in self._live:
            # An idle point, unless a member stands parked in it about to
            # dispatch a forward: that member's sends answer what it took. Such
            # an NER then takes the running term with an own event woken, its
            # N on every channel out: no later than any start the idle term
            # would give, so it bounds what a member may send, and is safe.
            self._busy[lp] = bool(self._parked.get(lp))
            if self._busy[lp]:
                self._woke[lp] = True
            else:
                self._live[lp], self._woke[lp] = {}, False
                # The daemon deadline of an LP that answers calls in pairs
                # sends nothing.
                paired = lp in self._paired_groups
                self._timer[lp] = t if paired else min(t, daemon)

    def _join_queued(self, lp: LpId) -> None:
        """After a round of `lp` is granted, each member's next queued round
        joins the next one, which waits in TAR once every member has asked it."""
        joined, queued = self._round[lp], self._queued[lp]
        for member in list(queued):
            t = queued[member].pop(0)
            if not queued[member]:
                del queued[member]
            self._refuse_unjoinable(lp, member, TAR, t)
            joined[member] = (TAR, t, math.inf)
        if len(joined) == len(self._members[lp]):
            (_, t, _), *_ = joined.values()
            joined.clear()
            self._wait(lp, TAR, t, math.inf)

    def _own_into(self, lp: LpId, member: str) -> Released:
        """An empty list for each channel into `lp` that `member` owns."""
        return Released({c: [] for c in self._into[lp] if self._owner[lp][c] == member})

    def _refuse_unjoinable(self, lp: LpId, member: str, kind: str, t: float) -> None:
        joined = self._round[lp]
        reason = None
        if member in joined:
            behind = ", ".join(m for m in self._members[lp] if m not in joined)
            reason = (
                f"{lp}: {member} called again before {behind} called; every "
                "member asks each round once"
            )
        elif joined:
            other, (other_kind, other_t, _) = next(iter(joined.items()))
            if (other_kind == TAR) != (kind == TAR):  # a park joins as an NER
                reason = f"{lp}: {member} asked {kind} while {other} asked {other_kind}"
            elif kind == TAR and other_t != t:
                reason = (
                    f"{lp}: {member} asked TAR({t}) while {other} asked TAR({other_t})"
                )
        if reason is not None:
            raise ClockAbort(reason, self.lp_table())

    def _address(self, replies: list) -> list:
        """One reply per member for an LP with members, each with its own
        channels; a parked member's are held for it, unless the reply finishes
        the run or ends a client run, and so are those of a member whose call
        named later rounds, until the last one's grant, and of a member that
        returned, until the last round granted ahead of it: that reply carries
        the grant it returned at."""
        out = []
        for i, g, released, *ended in replies:
            for m in self._members.get(i, (None,)):
                if m is None:
                    out.append((i, g, released, *ended))
                    continue
                mine = {c: r for c, r in released.items() if self._owner[i][c] == m}
                # A message for its handler to offer on goes at once.
                woken, offering = False, self._offering[i]
                for c, r in mine.items():  # a loop, not a generator (#5151)
                    if r and c in offering:
                        woken = True
                        break
                held, at = self._parked[i].get(m), g
                if held is not None:
                    self._hold(held, mine)
                    if g < math.inf and not ended and not woken:
                        continue
                    del self._parked[i][m]
                    self._round[i].pop(m, None)
                    mine = held
                elif m in self._held[i]:
                    last, held, back = self._held[i][m]
                    self._hold(held, mine)
                    if g < last and not ended and not (woken and g < back):
                        continue
                    del self._held[i][m]
                    mine, at = held, back if g == last and not ended else g
                out.append(((i, m), at, mine, *ended))
        return out

    @staticmethod
    def _hold(held: dict, released: dict) -> None:
        """Keep what a grant released to a member until its reply goes."""
        for c, r in released.items():
            held[c] += r

    def _release(self, lp: LpId) -> list:
        """The last member parked: each leaves at the LP's clock with the
        messages held for it."""
        self._round[lp].clear()
        held, self._parked[lp] = self._parked[lp], {}
        g = self._now[lp]
        return [((lp, m), g, held[m]) for m in self._members[lp]] + self._address(
            self._grant_due()
        )

    def lp_table(self) -> tuple[LpRow, ...]:
        """Every LP's row, in name order."""
        self._starts.clear()
        rows = []
        for i in self._ids:
            row = self._row(i)
            least = min(row, key=lambda term: term[1], default=(None, math.inf))
            rows.append(
                LpRow(
                    i,
                    self._state[i],
                    self._now[i],
                    self._target[i],
                    self._n(i),
                    self._pending(i),
                    row,
                    least[0] if least[1] < math.inf else None,
                )
            )
        return tuple(rows)

    def _register(
        self, lp: LpId, name: str, seq: int, arrival: float, member: str | None
    ) -> None:
        channel = self._channels.channel(name)
        a = _seconds(arrival, True, "the arrival of {} seq {}", name, seq)
        expected = self._next_seq[name]
        owing = self._owing.get(lp, _EMPTY).get(member)  # `_clock_of`, inline
        clock = self._now[lp] if owing is None else owing[0]
        floor = clock + channel.lookahead_s
        if channel.source != lp:
            refusal = f"{lp} logged a send on {name}, whose sender is {channel.source}"
        elif member is not None and self._owner[lp][name] != member:
            refusal = (
                f"{lp}: {member} logged a send on {name}, which "
                f"{self._owner[lp][name]} owns"
            )
        elif seq != expected:
            refusal = (
                f"{lp} logged seq {seq} on {name}, which expects seq {expected} "
                "next; a sender numbers each channel consecutively"
            )
        elif a < self._now[channel.target]:
            refusal = (
                f"{name} seq {seq} arrives at {a}, behind {channel.target}'s "
                f"clock at {self._now[channel.target]}"
            )
        elif a < floor:
            refusal = (
                f"{name} seq {seq} arrives at {a}, before {lp}'s clock "
                f"{clock} plus the channel's lookahead {channel.lookahead_s}"
            )
        elif a < self._promise.get(name, -math.inf) + channel.lookahead_s:
            refusal = (
                f"{name} seq {seq} arrives at {a}, before {lp}'s promise "
                f"{self._promise[name]} plus the channel's lookahead "
                f"{channel.lookahead_s}: the promise was broken"
            )
        elif (
            (g := self._gcovered.get(name)) is not None
            and (h := self._gfloor.get(lp, _EMPTY).get(g[1])) is not None
            and a < h + channel.lookahead_s
        ):
            raise ClockAbort(
                f"{name} seq {seq} arrives at {a}, below {lp}'s floor {h} on "
                f"its group {g[1]!r} plus the lookahead {channel.lookahead_s}",
                self.lp_table(),
            )
        elif (
            name in self._covered[lp]
            and (h := self._floor.get(lp)) is not None
            and a < h + channel.lookahead_s
        ):
            raise ClockAbort(
                f"{name} seq {seq} arrives at {a}, below {lp}'s send floor {h} "
                f"plus the lookahead {channel.lookahead_s}",
                self.lp_table(),
            )
        elif lp in self._paired_groups and self._unanswered[name] <= 0:
            refusal = (
                f"{lp} answers calls in pairs and sent {name} seq {seq} with no "
                "call released to it on that channel's reverse unanswered: an "
                "orphan reply"
            )
        else:
            if lp in self._paired_groups:  # one call answered
                self._unanswered[name] -= 1
                self._starts.pop(lp, None)
            self._undelivered[name][seq] = a
            declared = self._class_of.get(name)
            if declared is not None:
                j, k = declared
                self._cfirst[j][k] = min(self._cfirst[j][k], a)
            self._horizon = max(self._horizon, a)
            self._next_seq[name] = seq + 1
            j = channel.target
            if j in self._tfirst and name in self._triggers[j]:
                self._tfirst[j] = min(self._tfirst[j], a)
            state = self._state[j]
            # N[j] is the least of terms this arrival joins: `_n(j)` read with
            # the arrival, as N is kept current. Into an LP with quiet channels
            # N is read afresh: a quiet arrival counts only while nothing else
            # wakes it, and any other arrival then takes its place.
            joins = state == NER or state == TAR and self._channels.offering(name)
            if joins and self._quiet[j]:
                self._nv[j] = self._n(j)
            elif joins and a < self._nv[j]:
                self._nv[j] = a
            self._starts.pop(j, None)
            return
        raise BackdatedEvent(refusal, self.lp_table())

    def _pending(self, i: LpId) -> tuple[tuple[str, int, float], ...]:
        return tuple(
            (name, seq, a)
            for name in self._into[i]
            for seq, a in self._undelivered[name].items()
        )

    def _clock_of(self, lp: LpId, member: str | None) -> float:
        """The clock `member` of `lp` sends at: its own while rounds granted
        ahead of it are unreported, else the LP's."""
        owing = self._owing.get(lp, _EMPTY).get(member)
        return self._now[lp] if owing is None else owing[0]

    def _n(self, j: LpId) -> float:
        if self._state[j] == RUNNING:  # no later than a member yet to report
            return min(
                [self._now[j], *(c for c, _ in self._owing.get(j, _EMPTY).values())]
            )
        if self._state[j] == TAR:
            return min(self._target[j], self._offered(j))
        n, quiet = min(self._target[j], self._daemon[j]), math.inf
        for name in self._into[j]:
            for a in self._undelivered[name].values():
                if name in self._quiet[j]:
                    quiet = min(quiet, a)
                else:
                    n = min(n, a)
        # A quiet arrival wakes an LP only when nothing else would.
        return n if n < math.inf else quiet

    def _offered(self, j: LpId) -> float:
        """The earliest unreleased message on an offering channel into `j`."""
        pending, least = self._undelivered, math.inf
        for n in self._offering[j]:  # loops, not a generator: a hot path (#5151)
            for a in pending[n].values():
                if a < least:  # noqa: PLR1730 - no call on a hot path
                    least = a
        return least

    def _row(self, i: LpId) -> tuple[tuple[LpId, float], ...]:
        nv = self._nv
        if self._floor and self._floored[i]:
            row = self._floored_terms(i)
        else:
            row = tuple((j, nv[j] + d) for j, d in self._from[i])
        if self._lead:
            return row + tuple(
                (j, min(s + h for s, h in zip(self._starts_of(j), hs)))
                for j, hs in self._from_lead[i]
            )
        declared = self._from_declared[i]
        if not declared:
            return row
        return row + tuple(
            (j, self._declared_term(j, d, reach)) for j, d, reach in declared
        )

    def _grouped(self, j: LpId, channels: bool = False) -> list:
        """`j`'s channels out in groups that share a start: per group, (the
        channel, if it is promising, else None, per class of `j`'s inbound
        channels that provokes it, (class, least delay), and its floor group,
        or else whether a send floor of `j`'s covers it); with `channels`,
        each group's channels instead. In channel-name order."""
        table, groups = self._channels, {}
        for c in table.channels_from(j):
            provoked = []
            for k, names in enumerate(self._classes[j]):
                delay = table.reaction_delay(names[0], c.name)
                if delay < math.inf:
                    provoked.append((k, delay))
            key = (
                c.name if table.promising(c.name) else None,
                tuple(provoked),
                table.floor_group_of(c.name)
                or self._lead_floors
                and c.name in self._covered[j],
            )
            groups.setdefault(key, []).append(c)
        return list(groups.values() if channels else groups)

    def _tar_hop(self, c, i: LpId) -> float:
        """The least return to `i` of what a message on `c` provokes at its
        receiver, with no delay there: a first hop into it in TAR."""
        table = self._channels
        return (
            min(
                (
                    out.lookahead_s + table.reach(out.name, i)
                    for out in table.channels_from(c.target)
                    if table.reacts(c.name, out.name) and not table.standing(out.name)
                ),
                default=math.inf,
            )
            - PATH_SLACK_S
        )

    def _starts_of(self, j: LpId) -> list:
        """Under a decode lead, the earliest `j` can send on each group of its
        channels out (`_grouped`): the later of the group's promise and its
        earliest send, kept in `_starts` until a call changes what they read
        of `j`: its state, target, daemon deadline, N, classes' earliest
        arrivals, wakes, timer, promises or, answering calls in pairs, its
        unanswered calls. Each such call drops them."""
        starts = self._starts.get(j)
        if starts is not None:
            return starts
        cfirst, promise, starts = self._cfirst[j], self._promise, []
        # A standing group starts at its promise, never below N (`_standing`);
        # a floor group in force no sooner than its floor lowered to its
        # earliest unreleased trigger (`_floor_start`).
        standing, floors = self._standing, self._gfloor.get(j)
        # Of an LP that answers calls in pairs, whether each group has a call
        # unanswered: its own events send on no other.
        paired = self._paired_groups.get(j)
        if paired is not None:
            out = self._unanswered
            answering = [any(out[c] > 0 for c in names) for names in paired]
        if self._state[j] == NER and not self._busy[j]:
            # Idle: its own deadlines, and each provoking class's earliest
            # unreleased arrival plus its delay.
            own = min(self._target[j], self._daemon[j])
            if paired is not None:  # its daemon deadline sends nothing
                own = self._target[j]
            for g, (name, provoked, group) in enumerate(self._groups[j]):
                if name in standing:
                    starts.append(self._standing_start(j, name))
                    continue
                s = own if paired is None or answering[g] else math.inf
                for k, delay in provoked:
                    if cfirst[k] + delay < s:  # noqa: PLR1730 - as in `_lbts`
                        s = cfirst[k] + delay
                if floors is not None and group in floors:
                    s = max(s, self._floor_start(j, group, floors[group]))
                elif group is True and (h := self._floor.get(j)) is not None:
                    # A send floor in force, as `_raised` reads it (D3.9).
                    s = max(s, min(h, self._trigger_pending(j)))
                if name is not None and promise.get(name, -math.inf) > s:
                    s = promise[name]
                starts.append(s)
        else:
            # Running or in TAR: its N where an own event or a class released
            # since its last NER provokes the group, else no sooner than the
            # timer pending at that NER; and the unreleased arrivals as above,
            # none of which it answers before N: running, each arrives at or
            # past its clock; in TAR, its grant releases it.
            n, live = self._nv[j], self._live[j]
            held = n if self._woke[j] else max(n, self._timer[j])
            for g, (name, provoked, group) in enumerate(self._groups[j]):
                if name in standing:
                    starts.append(self._standing_start(j, name))
                    continue
                s = held if paired is None or answering[g] else math.inf
                for k, delay in provoked:
                    if k in live and n < s:
                        s = n
                    if cfirst[k] + delay < s:  # noqa: PLR1730
                        s = cfirst[k] + delay
                if s < n:  # noqa: PLR1730
                    s = n
                if floors is not None and group in floors:
                    s = max(s, self._floor_start(j, group, floors[group]))
                elif group is True and (h := self._floor.get(j)) is not None:
                    # A send floor in force, as `_raised` reads it (D3.9).
                    s = max(s, min(h, self._trigger_pending(j)))
                if name is not None and promise.get(name, -math.inf) > s:
                    s = promise[name]
                starts.append(s)
        self._starts[j] = starts
        return starts

    def _standing_start(self, j: LpId, name: str) -> float:
        """The earliest `j` sends on its standing channel `name`: no sooner
        than its promise; where messages in open sends on it, the least of
        that promise, the least arrival of such a message released since it,
        and `j`'s clock (a message not yet released arrives no sooner), each
        of the two plus the least; and never below `j`'s clock. Not its N: a
        message on an offering channel can wake it before N, and a serving
        stage under `COMPASS_KV_NOTICE_AT_DONE` decides writes there."""
        now = self._now[j]
        p = self._promise.get(name, -math.inf)
        opened = self._opened.get(name)
        if opened is not None and p > -math.inf:
            p = min(p, min(self._rsince[name], now) + opened[1])
        return max(now, p)

    def _floor_start(self, j: LpId, group: str, floor: float) -> float:
        """The earliest `j` sends on its floor group `group` under `floor`:
        the floor, lowered to the earliest unreleased trigger of the group."""
        pending = self._undelivered
        least = floor
        for name in self._gtriggers[j][group]:
            for a in pending[name].values():
                if a < least:  # noqa: PLR1730
                    least = a
        return least

    def _declared_term(self, j: LpId, d: float, reach: tuple[float, ...]) -> float:
        """The term in another LP's LBTS of `j`, which declares its reactions,
        `d` being its distance to that LP and `reach` its classes' least reach
        to it: ``N[j] + d`` while `j` runs or waits in TAR; in NER, the least
        of its target and daemon deadline plus `d`, and of each class's
        earliest unreleased arrival plus that class's reach."""
        if self._state[j] != NER:
            return self._nv[j] + d
        term = min(self._target[j], self._daemon[j]) + d
        for first, back in zip(self._cfirst[j], reach):
            if first + back < term:  # noqa: PLR1730 - as in `_lbts`
                term = first + back
        return term

    def _floored_terms(self, i: LpId) -> tuple[tuple[LpId, float], ...]:
        """`_row(i)`'s terms of the LPs `i` reads directly, while a send floor
        in force may raise some of them (`_floored`)."""
        nv, refined = self._nv, self._floored[i]
        out = []
        for j, d in self._from[i]:
            n = nv[j]
            term = n + d
            if j in refined:
                term = self._raised(j, n, term, refined[j])
            out.append((j, term))
        return tuple(out)

    def _raised(self, j: LpId, n: float, term: float, hops: tuple) -> float:
        """`term`, `j`'s ``N[j] + D(j->i)`` at ``N[j]`` = `n`, raised by `j`'s
        send floor in force: `j` sends on a covered channel no earlier than
        its floor or its earliest trigger, and never below its N; the term
        stays no less than its unrefined one. `hops` are `j`'s distances to
        `i` over a covered first hop and over any other (`_floored`)."""
        h = self._floor.get(j)
        if h is None or h <= n:
            return term
        reacts = min(h, self._trigger_pending(j))
        if reacts <= n:
            return term
        dc, du = hops
        return max(term, min(reacts + dc, n + du))

    def _trigger_pending(self, j: LpId) -> float:
        """The earliest unreleased message on a channel into `j` that voids its
        floor, kept from its first reading until `j`'s next grant."""
        first = self._tfirst.get(j)
        if first is None:
            pending = self._undelivered
            first = self._tfirst[j] = min(
                (a for n in self._triggers[j] for a in pending[n].values()),
                default=math.inf,
            )
        return first

    def _lbts(self, i: LpId) -> float:
        """The least of `_row(i)`'s terms, summed in place without building
        the row; the grant scan reads the same terms through `_due`. A
        subclass that redefines `_row` gets its own rule, and so does an LP
        some of whose terms a send floor in force may raise (`_floored`)."""
        if type(self)._row is not ClockAuthority._row:
            return min((term for _, term in self._row(i)), default=math.inf)
        nv = self._nv
        least = math.inf
        if self._floor and self._floored[i]:
            for _, term in self._floored_terms(i):
                if term < least:  # noqa: PLR1730
                    least = term
        else:
            for j, d in self._from[i]:
                term = nv[j] + d
                if term < least:  # noqa: PLR1730 - a min() call per term costs more
                    least = term
        if self._lead:
            for j, hs in self._from_lead[i]:
                for s, h in zip(self._starts_of(j), hs):
                    if s + h < least:  # noqa: PLR1730
                        least = s + h
            return least
        for j, d, reach in self._from_declared[i]:
            term = self._declared_term(j, d, reach)
            if term < least:  # noqa: PLR1730
                least = term
        return least

    def _due(self, i: LpId, n: float) -> float | None:
        """`_lbts(i)` if `i`, waiting at `n`, is due (``n < _lbts(i)``), else
        None, as soon as one term is at or below `n`. The term that last
        held `i` there is tried first, as it mostly still does. Each term is
        the sum `_lbts` makes, and the least is taken in its order; a send
        floor in force raises a term as `_floored_terms` does."""
        # The terms a floor in force may raise, else None.
        raised = self._floored[i] if self._floor else None
        nv, starts, held = self._nv, self._starts, self._held_by.get(i)
        if held is not None:
            lead, j, x = held
            if lead is None:
                term = nv[j] + x
                if raised and j in raised:
                    term = self._raised(j, nv[j], term, raised[j])
                if term <= n:
                    return None
            elif lead:
                st = starts.get(j)
                for s, h in zip(self._starts_of(j) if st is None else st, x):
                    if s + h <= n:
                        return None
            elif self._declared_term(j, *x) <= n:
                return None
        least = math.inf
        for j, d in self._from[i]:
            term = nv[j] + d
            if raised and j in raised:
                term = self._raised(j, nv[j], term, raised[j])
            if term <= n:
                self._held_by[i] = (None, j, d)
                return None
            if term < least:  # noqa: PLR1730 - as in `_lbts`
                least = term
        if self._lead:
            for j, hs in self._from_lead[i]:
                st = starts.get(j)
                for s, h in zip(self._starts_of(j) if st is None else st, hs):
                    if s + h <= n:
                        self._held_by[i] = (True, j, hs)
                        return None
                    if s + h < least:  # noqa: PLR1730
                        least = s + h
            return least
        for j, d, reach in self._from_declared[i]:
            term = self._declared_term(j, d, reach)
            if term <= n:
                self._held_by[i] = (False, j, (d, reach))
                return None
            if term < least:  # noqa: PLR1730
                least = term
        return least

    def _lbts_granted(self, i: LpId) -> float:
        """LBTS(i) for the grant being made: as the scan that found it due
        summed it, or the refined one it was made on."""
        least = self._least
        lbts = least[1] if least is not None and least[0] is i else self._lbts(i)
        hint = self._hint
        return max(lbts, hint[1]) if hint is not None and hint[0] == i else lbts

    def _refined_eit(self) -> list:
        """EIT of each LP, by index: a shortest-path pass over `_edges` (Dijkstra on
        each LP's output labels). An LP's labels are its earliest outputs: its next
        event time bounded by its own EIT, its trigger floor, or, waiting on its
        target, the target, its daemon's time and the earliest unreleased message on
        a filter's channels; each edge adds its lookahead and lowers the EIT
        components of its target LP that its mask names."""
        ids, state, nv, floor = self._ids, self._state, self._nv, self._floor
        target, daemon, und = self._target, self._daemon, self._undelivered
        inf = math.inf
        k = len(ids)
        e = [[inf] * (3 + len(self._filters[x])) for x in range(k)]
        cache = {}

        def pend(x, f):
            """The earliest unreleased message on filter f's channels into x."""
            p = cache.get((x, f))
            if p is None:
                j = ids[x]
                names = self._triggers[j] if f == 2 else self._filters[x][f - 3]
                p = min((a for n in names for a in und[n].values()), default=inf)
                cache[x, f] = p
            return p

        def labels(x):
            j = ids[x]
            n, st, ex = nv[j], state[j], e[x]
            base = min(n, ex[1] if st == TAR else ex[0])
            out = []
            for kind, f in self._out_groups[x]:
                if kind == 0:
                    out.append(base)
                elif kind == 1:
                    h = floor.get(j)
                    # A trigger may land before N (an NER's N bounds no future
                    # arrival): only the floor stands under the max.
                    out.append(base if h is None else min(max(n, h), pend(x, 2), ex[2]))
                elif st != NER:  # running, its work in hand may answer any
                    out.append(base)
                else:
                    t = target[j]
                    out.append(min(inf if t is None else t, daemon[j], pend(x, f), ex[f]))
            return out

        eot, heap = [], []
        for x in range(k):
            lab = labels(x)
            eot.append(lab)
            heap += [(v, x, g) for g, v in enumerate(lab)]
        heapq.heapify(heap)
        edges = self._edges
        while heap:
            v, x, g = heapq.heappop(heap)
            if v == inf:
                break
            if v != eot[x][g]:
                continue
            for y, la, mask in edges[x][g]:
                a = v + la
                ey = e[y]
                changed, f = False, 0
                while mask:
                    if mask & 1 and a < ey[f]:
                        ey[f] = a
                        changed = True
                    mask >>= 1
                    f += 1
                if changed:
                    old = eot[y]
                    for g2, u in enumerate(labels(y)):
                        if u < old[g2]:
                            old[g2] = u
                            heapq.heappush(heap, (u, y, g2))
        return [ex[0] for ex in e]

    def _grant_due(self) -> list:
        replies = []
        state, nv = self._state, self._nv
        # `_due` reads the terms `_lbts` reads; a redefined `_lbts`, or a
        # `_row` it then reads, is asked instead.
        own = getattr(self._lbts, "__func__", None) is ClockAuthority._lbts
        lbts = self._due if own and type(self)._row is ClockAuthority._row else None
        # `state` iterates in name order and the sort is stable, so equal N
        # stay in name order without comparing two LpIds.
        waiting = sorted([i for i, s in state.items() if s != RUNNING], key=nv.get)
        while True:
            self._hint = None
            # Sorted by N, the grantable ones (N <= H) come first.
            horizon, due = self._horizon, None
            for i in waiting:
                n = nv[i]
                if n > horizon:
                    break
                least = self._lbts(i) if lbts is None else lbts(i, n)
                if least is not None and n < least:
                    due = i, n
                    break
            if due is None and self._cut and waiting and nv[waiting[0]] <= horizon:
                # None is due on its LBTS: the refined one (`_refined_eit`),
                # which its grant's ceiling then rests on (`_lbts_granted`).
                eit, index = self._refined_eit(), self._index
                for i in waiting:
                    n = nv[i]
                    if n > horizon:
                        break
                    if n < eit[index[i]]:
                        due, least = (i, n), None
                        self._hint = (i, eit[index[i]])
                        break
            if due is not None:
                short = state[due[0]] == TAR and due[1] < self._target[due[0]]
                # Its grant's ceiling reads this LBTS: nothing it rests on
                # moves before then.
                self._least = None if lbts is None or least is None else (due[0], least)
                replies.append(self._grant(*due))
                self._least = None
                replies += [] if short else self._grant_ahead(due[0])
            elif len(waiting) < len(self._ids):
                return replies
            elif not waiting or nv[waiting[0]] > horizon:  # none is grantable
                return replies + self._end_client_run()
            else:
                due = waiting[0], nv[waiting[0]]
                replies.append(self._recover(*due))
            # A grant moves its own LP's N and state alone: it runs, or one
            # with members may wait in its next round at once.
            if state[due[0]] == RUNNING:
                waiting.remove(due[0])
            else:
                waiting = sorted(
                    [i for i, s in state.items() if s != RUNNING], key=nv.get
                )

    def _grant_ahead(self, i: LpId) -> list:
        """With ceilings, after a grant at which members of `i` returned while
        others ask later rounds: each later round below that grant's ceiling is
        granted now, the members that returned standing in it, as they owe it.
        Each such member's reply is held until the last of them, to carry
        what they release to it ahead, beside the ceiling. The rounds stop at
        the first one an offered arrival reaches, and each held reply's ceiling
        is then that round."""
        joined = self._round.get(i)
        if not (self._ceilings and joined) or len(joined) == len(self._members[i]):
            return []
        ceiling, replies = self._ceiling_of(i, self._now[i]), []
        while joined and (t := next(iter(joined.values()))[1]) < ceiling:
            if self._offered(i) <= t:  # its member gets that arrival's grant
                # No member steps on its own past the rounds granted ahead:
                # a held reply's ceiling stops at this one.
                for _, held, _ in self._held[i].values():
                    if held.ceiling is not None and held.ceiling > t:
                        held.ceiling = t
                break
            for m in self._members[i]:
                if m not in joined:
                    self._owing[i].setdefault(m, [self._now[i], []])[1].append(t)
                    own = (t, self._own_into(i, m), self._now[i])
                    _, held, back = self._held[i].get(m, own)
                    held.ceiling = ceiling
                    self._held[i][m] = (t, held, back)
            joined.clear()
            self._wait(i, TAR, t, math.inf)
            replies.append(self._grant(i, t))
        self._nv[i] = self._n(i)
        self._starts.pop(i, None)
        return replies

    def _recover(self, i: LpId, g: float) -> tuple:
        # The one grant whose guarantee is weaker: a message may still land at g.
        return self._grant(i, g, recovered=True)

    def _grant(self, i: LpId, g: float, recovered: bool = False) -> tuple:
        if g > self._bound:
            raise ClockAbort(
                f"a grant to {g} for {i} passes the simulated-time bound "
                f"{self._bound}; either the bound is shorter than the workload, "
                "or something essential, such as a housekeeping timer not "
                "declared daemon, keeps the run alive",
                self.lp_table(),
            )
        released = Released()
        for name in self._into[i]:
            pending = self._undelivered[name]
            if not pending:
                released[name] = []
                continue
            released[name] = [(seq, a) for seq, a in pending.items() if a <= g]
            for seq, _ in released[name]:
                del pending[seq]
        got = [(c, seq, a) for c, r in released.items() for seq, a in r]
        if self._ahead.get(i):  # a TAR past the messages sent ahead of it
            reached = self._ahead.pop(i)
            if any(a > g for msgs in reached.values() for a in msgs.values()):
                raise ClockAbort(
                    f"{i} was granted {g}, short of messages sent ahead of it",
                    self.lp_table(),
                )
            got = [
                (c, seq, a)
                for c in self._into[i]
                for seq, a in sorted([*reached.get(c, {}).items(), *released[c]])
            ]
        self._ceiling.pop(i, None)
        self._tar_wide.pop(i, None)
        self._sent_min[i] = math.inf
        if self._ceilings and not recovered and g < math.inf and i not in self._members:
            released.ceiling = self._ceiling[i] = self._ceiling_of(i, g, released)
            if self._cut and not self._offering[i]:
                released.wide = self._tar_wide[i] = self._wide_of(i, g)
            if i in self._pp_quiet or i in self._ner_wide:
                released.horizon = self._horizon
        if i in self._cfirst:  # what the grant released or sent ahead is gone
            pending = self._undelivered
            self._cfirst[i] = [
                min((a for n in names for a in pending[n].values()), default=math.inf)
                for names in self._classes[i]
            ]
        if i in self._live:  # what it may answer from now on
            live, cls = self._live[i], self._class_of
            for name, msgs in released.items():
                if msgs:
                    live[cls[name][1]] = None
        self._tfirst.pop(i, None)
        for name, into in self._opened_of.get(i, ()):
            # What opens sends on it, released: no promise covers it yet.
            for c in into:
                for _, a in released.get(c, ()):
                    if a < self._rsince[name]:  # noqa: PLR1730
                        self._rsince[name] = a
        if (floors := self._gfloor.get(i)) is not None:
            # A trigger it is given voids its group's floor.
            triggers = self._gtriggers[i]
            for group in [
                g for g in floors if any(released.get(n) for n in triggers[g])
            ]:
                del floors[group]
        if (i in self._floor or i in self._stated) and any(
            msgs for name, msgs in released.items() if name in self._triggers[i]
        ):
            # A trigger it is given voids its floor, and each member's
            # statement of one, in force or not yet.
            self._floor.pop(i, None)
            self._stated.pop(i, None)
        if i in self._paired_groups:  # the calls it is to answer
            reply_of, out = self._reply_of, self._unanswered
            for name, msgs in released.items():
                if msgs and (back := reply_of.get(name)) is not None:
                    out[back] += len(msgs)
        target = self._target[i]
        short = self._state[i] == TAR and g < target
        if self.timeline is not None:
            kind = ARRIVAL if short else self._state[i]
            self._record(i, g, kind, recovered, tuple(got))
        self.grants[i.name] += 1
        # g is N[i], so N[i] is unchanged: a running LP's N is its clock.
        self._now[i], self._state[i], self._target[i] = g, RUNNING, None
        self._starts.pop(i, None)
        if i in self._members:
            self._wake(i, released, target if short else None)
        return (i, g, released)

    def _wake(self, i: LpId, released: dict, short: float | None) -> None:
        """After a grant of `i`, which has members: each member a message on an
        offering channel is released to asks again, its later rounds dropped;
        under a grant `short` of the round's target, the rest stay in that
        round, their replies held for its grant. Otherwise each member's next
        queued round joins the next one."""
        woken = dict.fromkeys(
            self._owner[i][c]
            for c, r in released.items()
            if r and c in self._offering[i]
        )
        for m in woken:
            self._queued[i].pop(m, None)
        if short is None:
            if self._queued[i]:
                self._join_queued(i)
            return
        for m in self._members[i]:
            if m not in woken:
                self._round[i][m] = (TAR, short, math.inf)
                own = (short, self._own_into(i, m), short)
                self._held[i].setdefault(m, own)

    def _ceiling_of(self, i: LpId, g: float, released: Released | None = None) -> float:
        """The ceiling of `i`'s grant to `g`: `released` takes every message
        below it when `i` asked for them ahead, or, with wide ceilings, when
        the grant answers a TAR. An LP with members takes none: the rounds
        granted below it release them."""
        ceiling = min(self._lbts_granted(i), g + self._cycle_of(i, g), self._bound)
        if i in self._members:
            return ceiling
        ahead = self._asks.get(i) or self._wide and self._state[i] == TAR
        # No message on an offering channel goes ahead: its handler may offer
        # a send, which the owner makes at its arrival, and the grant of a TAR
        # past it that walks it would leave that arrival behind the LP's
        # clock. Its TAR is granted the arrival first, as without a ceiling.
        ceiling = min(ceiling, self._offered(i))
        undelivered = self._undelivered
        for name in self._into[i] if ahead else ():
            pending = undelivered[name]
            if not pending:  # as mostly (#5151)
                continue
            early = [(seq, a) for seq, a in pending.items() if a < ceiling]
            for seq, _ in early:
                del pending[seq]
            if early:
                self._ahead.setdefault(i, {})[name] = dict(early)
                released[name] += early
        for n in self._into[i]:  # what stays unreleased; loops on a hot path
            for a in undelivered[n].values():
                if a < ceiling:  # noqa: PLR1730 - no call on a hot path
                    ceiling = a
        return ceiling

    def _cycle_of(self, i: LpId, g: float) -> float:
        """`i`'s shortest cycle, or with wide ceilings the least over its
        channels out whose receiver can react before its own next grant, or
        under a decode lead has a term of its own: a return on `i`'s own
        promised channel starts at the later of its grant `g` and the
        promise, and one through such an LP in TAR no sooner than its N plus
        its least return with no delay there."""
        if not self._wide:
            return self._cycle[i]
        state, promise, best = self._state, self._promise, math.inf
        for back, j, offering, name, tar_hop in self._returns[i]:
            if back >= best:  # each term below is no less than its `back`
                break
            # Through an LP in TAR that answers no sooner than LBTS(i): no term.
            # Asked first, as most returns end here (jgong5/ATOM#5151).
            through_tar = not offering and state[j] == TAR
            if through_tar and tar_hop is None:
                continue
            p = promise.get(name, -math.inf)
            term = back + (p - g if p > g else 0.0)
            if through_tar:
                term = max(term, self._nv[j] - g + tar_hop)
            if term < best:  # noqa: PLR1730
                best = term
        return best

    def _wide_of(self, i: LpId, g: float) -> float:
        """The ceiling of `i`'s grant to `g` less its cycle term: LBTS(i), the
        bound and every message still unreleased to it, those sent ahead gone."""
        rest = [a for n in self._into[i] for a in self._undelivered[n].values()]
        return max(g, min([self._lbts_granted(i), self._bound, *rest]))

    def _catch_up(self, lp: LpId, steps, log, member) -> list:
        """Register the sends `lp` logged before each of its own `steps`, and
        replay each step after them; returns the rest of `log`."""
        if not steps:
            return log
        # `_seconds`'s floats; the checks below are its refusals. A loop, not
        # a generator, on this hot path (jgong5/ATOM#5151).
        read, inf = [], math.inf
        try:
            for kind, t, g, n in steps:
                t, g = float(t), float(g)
                if not (-inf < t and -inf < g < inf):
                    read = None
                    break
                read.append((kind, t, g, n))
        except (TypeError, ValueError):
            read = None
        if read is not None:
            steps = read
        else:
            try:
                steps = [
                    (
                        kind,
                        _seconds(t, False, "a target"),
                        _seconds(g, True, "a time"),
                        n,
                    )
                    for kind, t, g, n in steps
                ]
            except (TypeError, ValueError) as malformed:
                raise ClockAbort(
                    f"{lp} reported malformed steps: {malformed}", self.lp_table()
                ) from malformed
        # Each step's log index an int, from 0 up, never down, to the log's end.
        last, counted = 0, True
        for *_, n in steps:
            if type(n) is not int or n < last:
                counted = False
                break
            last = n
        if not counted or last > len(log):
            raise ClockAbort(
                f"{lp} reported steps {steps} over a log of {len(log)}",
                self.lp_table(),
            )
        k, recording = 0, self.timeline is not None
        # A timeline that states `reads_sent` false is handed no sends, so none
        # are kept for it: a hot path keeps a tuple a send (jgong5/ATOM#5151).
        keeps_sent = recording and getattr(self.timeline, "reads_sent", True)
        if member is not None:
            for kind, t, to, n in steps:
                for name, seq, arrival in log[k:n]:
                    self._register(lp, name, seq, arrival, member)
                if keeps_sent:
                    self._sent[lp] += map(tuple, log[k:n])
                self._step_member(lp, member, kind, t, to)
                k = n
            return log[k:]
        # Each step as `_replay` replays it, with what its checks read taken
        # once: nothing reaches `lp` while it steps, as each of its sends
        # goes to another LP, so its ceiling and what is registered for it
        # stay as they are, and what was sent ahead of it loses only what a
        # step reaches: those first in arrival order, handed over in channel
        # order. A step the checks refuse is left to `_replay`, which
        # refuses it, unless it is a TAR (or a wide NER) past the ceiling
        # that its sends since the grant allow (`_replay`).
        into, ceiling = self._into[lp], self._ceiling.get(lp, -math.inf)
        pending = self._undelivered
        first = math.inf  # loops, not a generator: a hot path (#5151)
        for name in into:
            for a in pending[name].values():
                if a < first:  # noqa: PLR1730 - no call on a hot path
                    first = a
        ahead = self._ahead.get(lp, {})
        order, q = _by_arrival(ahead, into), 0
        reach = order[0][0] if order else math.inf
        now, nv, grants = self._now, self._nv, self.grants
        back, sent_min = self._back[lp], self._sent_min
        for kind, t, to, n in steps:
            if k < n:
                for name, seq, arrival in log[k:n]:
                    self._register(lp, name, seq, arrival, None)
                    # what bounds its TARs past the ceiling (`_replay`)
                    back_at = float(arrival) + back[name]
                    if back_at < sent_min.get(lp, math.inf):
                        sent_min[lp] = back_at
                if keeps_sent:
                    self._sent[lp] += map(tuple, log[k:n])
                k = n
            if t < math.inf and t > self._horizon:
                self._horizon = t
            if not (
                (kind == TAR and to == t or kind == NER)
                and now[lp] <= to < ceiling
                and to <= t
                and to <= self._horizon
                and to < first
            ):
                self._replay(lp, kind, t, to)  # which refuses it, or widens
                order, q = _by_arrival(ahead, into), 0
                reach = order[0][0] if order else math.inf
                continue
            got = ()
            if reach <= to:  # what was sent ahead and the step reaches
                end = q
                while end < len(order) and order[end][0] <= to:
                    end += 1
                reached = sorted(order[q:end], key=lambda m: m[1:3])
                for *_, name, seq in reached:
                    del ahead[name][seq]
                got = tuple((name, seq, a) for a, _, _, name, seq in reached)
                q = end
                reach = order[q][0] if q < len(order) else math.inf
            if recording:
                self._record(lp, to, kind, False, got)
            grants[lp.name] += 1
            now[lp] = nv[lp] = to
            self._starts.pop(lp, None)
        return log[k:]

    def _step_member(
        self, i: LpId, member: str, kind: str, t: float, to: float
    ) -> None:
        """`member` of `i` stepped on its own to `kind`(`t`), answered `to`:
        the next round granted ahead of it, which it now sends from."""
        owing = self._owing[i].get(member)
        if not (owing and owing[1] and kind == TAR and t == to == owing[1][0]):
            raise ClockAbort(
                f"{i}: {member} stepped on its own to {kind}({t}) answered {to}; "
                f"the rounds granted ahead of it: {owing[1] if owing else []}",
                self.lp_table(),
            )
        owing[0] = owing[1].pop(0)

    def _replay(self, i: LpId, kind: str, t: float, to: float) -> None:
        """One step `i` took on its own, asking `t` and answered `to`, as the
        grant its own request would have had. A TAR, and under `PP_QUIET` a
        downstream stage's NER or under `NER_WIDE` an engine LP's NER (with no
        offering channel into it), may pass the ceiling up to the ceiling less
        its cycle term while the sends before it allow."""
        ceiling = self._ceiling.get(i, -math.inf)
        wide_ner = kind == NER and (i in self._pp_quiet or i in self._ner_wide)
        if (kind == TAR or wide_ner) and to >= ceiling:
            ceiling = max(
                ceiling,
                min(self._tar_wide.get(i, -math.inf), self._sent_min.get(i, math.inf)),
            )
        if t < math.inf:
            self._horizon = max(self._horizon, t)
        if (
            kind not in (TAR, NER)
            or not self._now[i] <= to < ceiling
            or to > min(t, self._horizon)
            or (kind == TAR and to != t)
        ):
            raise ClockAbort(
                f"{i} stepped on its own to {kind}({t}) answered {to}, from its "
                f"clock {self._now[i]}, below its ceiling {ceiling}, by the "
                f"horizon {self._horizon}",
                self.lp_table(),
            )
        late = [
            (a, name, seq)
            for name in self._into[i]
            for seq, a in self._undelivered[name].items()
            if a <= to
        ]
        if late:
            raise BackdatedEvent(
                f"{i} stepped on its own to {to}, past {min(late)} registered for it",
                self.lp_table(),
            )
        ahead, got = self._ahead.get(i, {}), []
        for name in self._into[i]:
            reached = [(seq, a) for seq, a in ahead.get(name, {}).items() if a <= to]
            for seq, a in reached:
                del ahead[name][seq]
                got.append((name, seq, a))
        if self.timeline is not None:
            self._record(i, to, kind, False, tuple(got))
        self.grants[i.name] += 1
        self._now[i] = self._nv[i] = to
        self._starts.pop(i, None)

    def _end_client_run(self) -> list:
        """Every LP waits and none is grantable: the open client run ends, and
        unless it is the last, the client resigns and every other LP is told."""
        end, k = max(self._now.values()), len(self.ended)
        self._ceiling.clear()  # no LP runs below one now
        self._starts.clear()
        self._tar_wide.clear()
        self._floor.clear()
        self._stated.clear()
        self._gfloor.clear()
        clocks, grants = tuple(self._now.items()), dict(self.grants)
        diagnostics = self.diagnostics - self._diagnosed
        served = dict(self.requests_served)
        self.ended.append(
            ClientRun(k, self._start, end, clocks, grants, diagnostics, served)
        )
        if self._client is None or k + 1 == self._client_runs:
            return self._finish()
        self._start, self._diagnosed = end, self.diagnostics
        replies = []
        for i in self._ids:
            none = {name: [] for name in self._into[i]}
            self._state[i], self._target[i] = RUNNING, None
            if i in self._woke:  # running on, with whatever it took
                self._woke[i] = True
            if i is self._client:  # its promises resign with it
                for c in self._channels.channels_from(i):
                    self._promise.pop(c.name, None)
            if i is not self._client:
                self._nv[i] = self._now[i]
                replies.append((i, self._now[i], none, k))
                continue
            if self.timeline is not None:
                self._record(i, math.inf, NER)
            self._now[i] = self._nv[i] = end
            replies.append((i, math.inf, none))
        return replies

    def _finish(self) -> list:
        self.final_clocks = tuple(self._now.items())
        self._starts.clear()
        for i in self._ids:
            if self.timeline is not None:
                self._record(i, math.inf, self._state[i])
            self._now[i], self._state[i], self._target[i] = math.inf, RUNNING, None
            self._nv[i] = math.inf
        return [(i, math.inf, {name: [] for name in self._into[i]}) for i in self._ids]

    def _record(self, i: LpId, g: float, kind: str, recovered=False, released=()):
        """Hand the timeline `i`'s reply, with what it sent since its last one."""
        sent = ()
        if getattr(self.timeline, "reads_sent", True):
            sent, self._sent[i] = tuple(self._sent[i]), []
        self.timeline.record(i, self._now[i], g, kind, recovered, released, sent)


def _answer_maps(channels: ChannelTable, ids, router_cause: bool = False) -> dict:
    """Each LP's outputs that answer certain inputs alone, {LP: {channel out:
    the sorted names of the channels in, as a tuple}}: LP mooncake_store's reply
    on lookup#dp<r> to an engine answers that engine's calls on its lookup#dp<r>
    (its puts and eviction send nothing); with `router_cause` (`ROUTER_CAUSE`), the router's stream
    sends answer the stream in, its requests to a prefill frontend traffic's
    requests, its relays to a decode frontend the relays and traffic's
    cancels (its timers send nothing)."""
    out = {}
    for i in ids:
        into = [c.name for c in channels.channels_into(i)]
        if i.name == "mooncake_store":
            m = {}
            for c in channels.channels_from(i):
                back = f"{c.target.name}->{i.name}:{c.name.partition(':')[2]}"
                if back in into:
                    m[c.name] = (back,)
            out[i] = m
        elif i.name == "router" and router_cause:
            by = {
                kind: tuple(sorted(n for n in into if n.endswith(":" + kind)))
                for kind in ("stream", "http", "relay")
            }
            by["relay"] = tuple(sorted(by["relay"] + by["http"]))
            out[i] = {
                c.name: by[kind]
                for c in channels.channels_from(i)
                if (kind := c.name.rpartition(":")[2]) in by
            }
    return out
