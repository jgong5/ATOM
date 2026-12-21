# SPDX-License-Identifier: MIT
"""Channel reactions under wide local grants (#4144).

What each group defends:

* **The router's declaration.** On the 8P16D C1228 table, as
  `prefill_decode_table` builds it, LP router declares that each message goes
  on as one of its own kind, a stream's last event under a stream bypass
  included, and a cancel on ``http`` as ``http`` or ``relay``; the distances
  follow that, and a kind left undeclared reacts on every channel.
* **The router's term in a decode frontend's LBTS.** While the router waits
  in NER, a stream event pending there holds the frontend at the event's way
  back through traffic, about 3.06 ms, where #3968 alone holds it at the
  relay hop, 1.49 ms; a relay or a cancel pending there holds it at the relay
  hop. While the router runs or waits in TAR, and for its own events in NER,
  its term is its ``N`` plus the relay hop. A waiting frontend is granted
  only short of that term, so the grant scan reads it. Without wide ceilings
  the declaration changes nothing.
* **The cycle.** A decode frontend whose engine waits in TAR has its ceiling
  at its grant plus the stream's way back, 3.06 ms past it, not 1.5 ms.
* **A prefill frontend's answer under the decode lead.** A request it refuses
  after its engine stepped reaches traffic on ``answer`` through the router,
  whether its engine's output or its finish provoked the refusal.
* **Nothing else changes, on generated runs.** LPs whose sends follow a
  declaration get every grant, and the authority keeps the timeline, of a run
  without local grants, in fewer calls than without the declaration.
"""

import math

import pytest

from atom.compass.clock import (
    NER,
    TAR,
    ChannelTable,
    ClockAuthority,
    LpId,
    LpRegistry,
)
from atom.compass.clock.authority import PATH_SLACK_S
from atom.compass.clock.channels import kind_of
from compass.core.clock.channels import DecodeLead
from compass.engines.atom.topology import FINISH, prefill_decode_table
from tests.compass.clock import test_grant_rule as generated

INF = math.inf
FLOOR = 2**-14  # decode output and stream, and admission
ROUTER_S, ROUTER_IN, DECODE_IPC = 1.5e-3, 10.3e-6, 9.57e-6
RELAY = ROUTER_S - ROUTER_IN  # the router's relay hop out
STREAM_OUT = FLOOR + ROUTER_S - ROUTER_IN  # its stream hop out, to traffic
# A stream event on to traffic, traffic's next request, which the router
# relays to the frontend as a cancel.
STREAM_BACK = STREAM_OUT + ROUTER_IN + RELAY
FD, FD1, FP = LpId("frontend-D0"), LpId("frontend-D1"), LpId("frontend-P0")
ED, ROUTER, TRAFFIC = LpId("engine-D0"), LpId("router"), LpId("traffic")
STREAM, RELAY_IN = "frontend-D0->router:stream", "frontend-P0->router:relay"
HTTP_IN = "traffic->router:http"


def _table(reactions=None, stream_bypass=False, lead=None):
    """The 8P16D C1228 table: 4 prefill deployments at DP 2 and 4 decode ones
    at DP 4 behind LP router, with `stream_bypass` and the decode lead `lead`
    as the run file gives them. `reactions` replaces the router's declaration
    when given; ``{}`` declares that every kind reacts on every channel."""
    table = prefill_decode_table(
        admission_s=FLOOR,
        ipc_s=1e-5,
        stream_s=FLOOR,
        router_s=ROUTER_S,
        kv_write_req_s=1e-4,
        decode_ipc=(DECODE_IPC, FLOOR),
        dp=(2, 4),
        router_in_s=ROUTER_IN,
        prefill=4,
        decode=4,
        stream_bypass=stream_bypass,
        decode_lead=lead,
    )
    if reactions is not None:
        table.mark_reactions(ROUTER, reactions)
    return table


# --- the router's declaration -------------------------------------------------


def test_the_router_declares_its_own_kind_and_a_cancels_relay():
    table = _table()
    assert table.declares(ROUTER) and not table.declares(FD)
    assert table.reach(STREAM, FD) == pytest.approx(STREAM_BACK)
    assert table.reach(RELAY_IN, FD) == pytest.approx(RELAY)
    assert table.reach(HTTP_IN, FD) == pytest.approx(RELAY)
    assert table.reach("router->frontend-D0:relay", FD) == 0.0
    assert table.reaction_distance(ROUTER, FD) == pytest.approx(RELAY)
    assert table.reaction_distance(TRAFFIC, FD) == pytest.approx(ROUTER_IN + RELAY)
    # Another decode frontend's stream no longer reaches this one through the
    # router's relay hop; its engine's KV write request to a prefill engine,
    # whose output frontend-P relays, does.
    assert table.distance(FD1, FD) == pytest.approx(ROUTER_IN + RELAY)
    via_prefill = DECODE_IPC + 1e-4 + 1e-5 + ROUTER_S
    assert table.reaction_distance(FD1, FD) == pytest.approx(via_prefill)


@pytest.mark.parametrize(
    "reactions, back", [(None, STREAM_BACK), ({}, RELAY)], ids=["declared", "#3968"]
)
def test_under_a_stream_bypass_a_stream_s_last_event_goes_on_as_its_own_kind(
    reactions, back
):
    """Its other events go straight to traffic, at the router path's whole
    lookahead; its last, ``final``, still crosses the router."""
    table = _table(reactions, stream_bypass=True)
    direct = "frontend-D0->traffic:stream"
    assert table.reach("frontend-D0->router:final", FD) == pytest.approx(back)
    assert table.reach(direct, FD) == pytest.approx(ROUTER_IN + RELAY)
    assert table.lookahead(direct) == pytest.approx(FLOOR + ROUTER_S)


def test_an_undeclared_kind_counts_as_able_to_react_on_every_channel():
    table = _table({"http": ("http", "relay"), "relay": ("relay",)})
    assert table.reach(STREAM, FD) == pytest.approx(RELAY)
    assert table.reach(RELAY_IN, FD) == pytest.approx(RELAY)


def test_a_message_provokes_what_its_receiver_declares():
    table = _table()
    assert table.reacts(STREAM, "router->traffic:stream")
    assert not table.reacts(STREAM, "router->frontend-D0:relay")
    assert table.reacts("router->traffic:stream", "traffic->router:http")
    assert kind_of("engine-D0->engine-P0:kv_write_req#dp0.dp1") == "kv_write_req"


# --- the router's term in a decode frontend's LBTS ----------------------------


def _sent_by(lp, pending):
    return [p for p in pending if p[0].startswith(f"{lp.name}->")]


def _idle_but(busy, pending=(), reactions=None, wide=True):
    """An authority on `_table(reactions)`, its ceilings wide when `wide`,
    where every LP but those in `busy` idles in NER, having sent its part of
    `pending`."""
    ca = ClockAuthority(_table(reactions), ceilings=True, wide_ceilings=wide)
    for lp in ca._ids:
        if lp not in busy:
            assert ca.on_request(lp, NER, INF, _sent_by(lp, pending)) == []
    return ca


def _router_term(pending, reactions=None, wide=True):
    """The router's term in frontend-D0's LBTS, the router waiting in NER with
    `pending` registered for it, held there by traffic running at 0, and every
    other LP idle; frontend-D0 waits in TAR."""
    ca = _idle_but((TRAFFIC, FD), pending, reactions, wide)
    assert ca.on_request(FD, TAR, 0.004, _sent_by(FD, pending)) == []
    rows = {r.lp: r for r in ca.lp_table()}
    assert rows[ROUTER].state == NER and rows[TRAFFIC].state == "running"
    return dict(rows[FD].row)[ROUTER]


@pytest.mark.parametrize(
    "reactions, back",
    [(None, STREAM_BACK), ({}, RELAY)],
    ids=["declared", "#3968"],
)
def test_a_stream_event_pending_at_the_router_holds_a_frontend_at_its_way_back(
    reactions, back
):
    term = _router_term([(STREAM, 0, ROUTER_IN)], reactions)
    assert term == pytest.approx(ROUTER_IN + back - PATH_SLACK_S)


@pytest.mark.parametrize("kind", [RELAY_IN, HTTP_IN], ids=["relay", "cancel"])
def test_a_relay_or_a_cancel_pending_at_the_router_holds_a_frontend_at_the_relay_hop(
    kind,
):
    """A cancel comes from traffic, which then runs no longer: frontend-P0,
    running at 0, holds the router instead."""
    if kind == RELAY_IN:
        term = _router_term([(kind, 0, ROUTER_IN)])
        assert term == pytest.approx(ROUTER_IN + RELAY - PATH_SLACK_S)
        return
    ca = _idle_but((TRAFFIC, FD, FP))
    assert ca.on_request(FD, TAR, 0.004, []) == []
    assert ca.on_request(TRAFFIC, NER, INF, [(kind, 0, ROUTER_IN)]) == []
    rows = {r.lp: r for r in ca.lp_table()}
    assert rows[ROUTER].state == NER
    assert dict(rows[FD].row)[ROUTER] == pytest.approx(ROUTER_IN + RELAY - PATH_SLACK_S)


def test_the_earliest_of_each_kind_counts_until_it_is_released():
    """A stream event at 2 ms and a relay at 3 ms pending at the router: the
    relay's term, 3 ms plus the relay hop, is the lesser. With every other LP
    idle, the router is granted the stream event, and only the relay is left."""
    pending = [(STREAM, 0, 0.002), (RELAY_IN, 0, 0.003)]
    assert _router_term(pending) == pytest.approx(0.003 + RELAY - PATH_SLACK_S)
    ca = _idle_but((ROUTER, FD), pending)
    assert ca.on_request(FD, NER, INF, pending[:1]) == []
    [(lp, g, released)] = ca.on_request(ROUTER, NER, INF, [])
    assert (lp, g, released[STREAM]) == (ROUTER, 0.002, [(0, 0.002)])
    assert ca._cfirst[ROUTER] == [INF, INF, 0.003, INF]  # answer, http, relay, stream


@pytest.mark.parametrize(
    "pending, reactions, target, granted",
    [
        ([(RELAY_IN, 0, ROUTER_IN)], None, 0.00149, True),
        ([(RELAY_IN, 0, ROUTER_IN)], None, 0.00151, False),
        ([(STREAM, 0, ROUTER_IN)], None, 0.0016, True),
        ([(STREAM, 0, ROUTER_IN)], {}, 0.0016, False),
    ],
    ids=["relay-short", "relay-past", "stream", "stream-#3968"],
)
def test_a_waiting_frontend_is_granted_only_short_of_the_router_s_term(
    pending, reactions, target, granted
):
    """frontend-D1, running at 0, holds the router in NER with `pending`
    registered for it, and reaches frontend-D0 itself only at 1.62 ms, through
    its engine and a prefill deployment; every other LP idles. frontend-D0's
    TAR is granted while it lies short of the router's term: a relay's
    arrival plus the relay hop, 1.5 ms, or a stream event's way back, 3.06 ms,
    which #3968 alone puts at the relay hop."""
    ca = _idle_but((FD1, FD), pending, reactions)
    replies = ca.on_request(FD, TAR, target, _sent_by(FD, pending))
    assert [(lp, g) for lp, g, _ in replies] == ([(FD, target)] if granted else [])
    assert next(r for r in ca.lp_table() if r.lp == ROUTER).state == NER


@pytest.mark.parametrize("state", ["running", TAR, NER])
def test_the_router_s_own_events_hold_a_frontend_at_the_relay_hop(state):
    """Running at 0, in TAR(0.5), or in NER(0.5) with nothing pending."""
    ca = _idle_but((ROUTER, TRAFFIC, FD))
    if state != "running":
        assert ca.on_request(ROUTER, state, 0.5, []) == []
    ca.on_request(FD, TAR, 0.004, [])
    rows = {r.lp: r for r in ca.lp_table()}
    assert rows[ROUTER].state == state
    now = 0.0 if state == "running" else 0.5
    assert dict(rows[FD].row)[ROUTER] == pytest.approx(now + RELAY - PATH_SLACK_S)


def test_without_wide_ceilings_the_declaration_changes_nothing():
    term = _router_term([(STREAM, 0, ROUTER_IN)], wide=False)
    assert term == pytest.approx(ROUTER_IN + RELAY - PATH_SLACK_S)
    plain = ClockAuthority(_table({}), ceilings=True)
    declared = ClockAuthority(_table(), ceilings=True)
    assert plain._from == declared._from and plain._cycle == declared._cycle


# --- the cycle ----------------------------------------------------------------


@pytest.mark.parametrize(
    "reactions, back",
    # Each less the path slack.
    [(None, ROUTER_IN + STREAM_BACK - PATH_SLACK_S), ({}, ROUTER_S - PATH_SLACK_S)],
    ids=["declared", "#3968"],
)
def test_a_decode_frontend_s_ceiling_passes_the_router_s_relay_hop(reactions, back):
    """engine-D0 waits in TAR(1.0) and every other LP idles: frontend-D0's
    grant at 0.002 has its ceiling at its cycle through the router."""
    ca = _idle_but((ED, FD), reactions=reactions)
    assert ca.on_request(ED, TAR, 1.0, []) == []
    [(lp, g, released)] = ca.on_request(FD, TAR, 0.002, [])
    assert (lp, g) == (FD, 0.002)
    assert released.ceiling == pytest.approx(0.002 + back)


# --- a prefill frontend's answer under the decode lead ------------------------


@pytest.mark.parametrize("kind", ["output", FINISH])
def test_under_the_decode_lead_a_prefill_frontend_answers_after_its_engine_stepped(
    kind,
):
    """A prefill that fails once its engine stepped answers with a refusal on
    ``answer``: from its engine's output or finish, traffic is that path's
    lookahead away, the stream's hop plus the router's, where without the
    declaration a finish reached it only through a relay and a decode stream
    (3.06 ms), and an output through a prefill step before them (32 ms)."""
    table = _table(lead=DecodeLead(0.029, 0.0018))
    answer = table.lookahead("frontend-P0->router:answer") + table.lookahead(
        "router->traffic:answer"
    )
    assert answer == pytest.approx(FLOOR + ROUTER_S)
    assert table.reach(f"engine-P0->frontend-P0:{kind}#dp0", TRAFFIC) == (
        pytest.approx(answer)
    )


# --- nothing else changes, on generated runs ----------------------------------

DECLARING = LpId("a")
KINDS = ("m", "n")


def _generated_table(seed):
    """`seed`'s LPs, two to four of a, b, c and d, joined by channels of
    kinds m and n with positive lookaheads, and a's reactions: per inbound
    kind, the outbound kinds it provokes, a kind left out provoking every one."""
    names = generated.NAMES[: 2 + seed % 3]
    registry = LpRegistry()
    for name in names:
        registry.register(LpId(name))
    table, x = ChannelTable(registry), seed + 1
    for src in names:
        for dst in names:
            for kind in KINDS:
                x = generated._lcg(x)
                if src != dst and x % 3:
                    lookahead = (0.25, 0.5, 1.0)[(x >> 8) % 3]
                    table.declare(
                        f"{src}->{dst}:{kind}",
                        LpId(src),
                        LpId(dst),
                        lookahead,
                        "inline",
                    )
    reactions = {}
    for kind in KINDS:
        x = generated._lcg(x)
        provoked = ((), ("m",), ("n",), None)[(x >> 8) % 4]
        if provoked is not None:
            reactions[kind] = provoked
    return table, reactions


def _drive(seed, pick, ceilings, declared):
    """`generated._drive_below_ceilings` on `_generated_table(seed)`, with
    ceilings wide when `ceilings`: LP a sends, after a grant at an arrival,
    only on the kinds its reactions let the messages released there provoke.
    The table declares `declared` for it when given. Returns each LP's grants
    as it sees them, and the authority."""
    table, reactions = _generated_table(seed)
    if declared is not None:
        table.mark_reactions(DECLARING, declared)

    def provokes(lp, cause, out):
        if lp != DECLARING or cause is None:  # an own event provokes any send
            return True
        return any(
            reactions.get(kind) is None or kind_of(out) in reactions[kind]
            for kind in cause
        )

    seen, ca, _ = generated._drive_below_ceilings(
        seed, pick, ceilings, table=table, wide=ceilings, provokes=provokes
    )
    return seen, ca


def test_declared_reactions_leave_every_lps_grants_and_the_timeline_as_they_are():
    alone = declared = 0
    for seed in generated.SEEDS:
        reactions = _generated_table(seed)[1]
        for pick in generated.PICKS.values():
            off, off_ca = _drive(seed, pick, False, None)
            plain, plain_ca = _drive(seed, pick, True, {})
            on, on_ca = _drive(seed, pick, True, reactions)
            for run, ca in ((plain, plain_ca), (on, on_ca)):
                assert run == off, seed
                assert ca.grants == off_ca.grants, seed
                assert generated._by_lp(ca) == generated._by_lp(off_ca), seed
            alone += sum(plain_ca.requests_served.values())
            declared += sum(on_ca.requests_served.values())
    # The declarations widened some ceilings: the LPs answered more of their
    # own calls.
    assert declared < alone
