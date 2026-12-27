# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The decode lead: declared delays and promises (#4161).

What each group defends:

* **The table.** Under `prefill_decode_table`'s `decode_lead`, on the 8P16D
  C1228 table, traffic's cancels and each prefill engine's finishing outputs
  take channels of their own, which are promising; the LPs declare what
  the lead lists; `reach` adds each intermediate receiver's delay, and
  ``D(j->i)`` none at `j`.
* **A running LP's term.** A decode frontend that took only outputs since its
  last NER leaves its engine's LBTS at the long return through traffic and a
  prefill engine's least output step, so the engine is granted its next step
  while the frontend streams; a relay released to it, an own event that woke
  it, a timer pending at its last NER, and an unreleased relay each bound its
  request sooner.
* **Promises.** A send before its channel's promise is refused at
  registration; a promise binds only the sends logged after it; one on a
  channel that is not promising is refused; raising one is accepted, lowering
  one is refused where a clock or ceiling rests on the old one and accepted
  elsewhere; a ``PROMISE`` gets no reply and may make others due; traffic's
  promises end with its client run.
* **A member parked.** A prefill engine whose rank stands parked in a joined
  NER is no idle point: its finishes start at its N, not at a request plus
  its least output step.
* **The cycle.** A return on the LP's own promised channel starts at its
  promise; a first hop into a declaring LP in TAR counts the later of its
  static term and that LP's N plus its return, where #3968 would drop it.
* **The runtime.** A promise rides the next request, a send before a told one
  is refused where it is made, and a lowered one answers no call of its own;
  a prefill engine promises its finishing outputs at each step's clock call
  from the step's reply, and at its idle point, and puts them on
  ``finish#dpN``, which its frontend's output socket also takes.
* **The wire.** Promises, and a ``PROMISE``, frame and parse back.
"""

import math
import pickle
from types import SimpleNamespace

import pytest
import zmq

from compass.core import runtime as clock
from compass.core.clock import (
    NER,
    PARK,
    PROMISE,
    TAR,
    BackdatedEvent,
    ChannelTable,
    ClockAbort,
    ClockAuthority,
    LpId,
    LpRegistry,
    Released,
)
from compass.core.clock.authority import PATH_SLACK_S
from compass.core.clock.channels import DecodeLead, kind_of
from compass.core.clock_transport import decode, encode
from compass.core.runtime import LPRuntime, RelayQueue, WrappedSocket, socket_channels
from compass.engines.atom import topology
from compass.engines.atom.topology import prefill_decode_table
from tests.compass.clock import test_grant_rule as generated

INF = math.inf
FLOOR = 2**-14  # decode output and stream, and admission
ROUTER_S, ROUTER_IN, DECODE_IPC, IPC = 1.5e-3, 10.3e-6, 9.57e-6, 1e-5
RELAY = ROUTER_S - ROUTER_IN  # the router's relay hop out
OUT = FLOOR + ROUTER_S - ROUTER_IN  # its stream hop to traffic, and http to frontend-P
STEP, INTAKE = 0.029, 0.0018  # C1228's prefill law's least output step, decode intake
LEAD = DecodeLead(STEP, INTAKE)
# From a stream event at the router: on to traffic, traffic's next request,
# the router's http hop, a prefill engine's least output step past its
# request, the finish back, the relay through the router, the decode
# frontend's least intake and its request to its engine.
BACK = (
    OUT + ROUTER_IN + OUT + IPC + STEP + IPC + ROUTER_IN + RELAY + INTAKE + DECODE_IPC
)
LONG = ROUTER_IN + BACK  # frontend-D0's stream hop and then BACK
FD, FP = LpId("frontend-D0"), LpId("frontend-P0")
ED, EP = LpId("engine-D0"), LpId("engine-P0")
ROUTER, TRAFFIC = LpId("router"), LpId("traffic")
STREAM = "frontend-D0->router:stream"
CANCEL = "traffic->router:cancel"
FINISH, OUTPUT = (
    "engine-P0->frontend-P0:finish#dp0",
    "engine-P0->frontend-P0:output#dp0",
)
D_OUTPUT = "engine-D0->frontend-D0:output#dp0"
D_RELAY = "router->frontend-D0:relay"


def _table(lead=LEAD, stream_bypass=False):
    """The 8P16D C1228 table: 4 prefill deployments at DP 2 and 4 decode ones
    at DP 4 behind LP router, under `lead`."""
    return prefill_decode_table(
        admission_s=FLOOR,
        ipc_s=IPC,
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


def _authority(lead=LEAD):
    return ClockAuthority(_table(lead), ceilings=True, wide_ceilings=True)


def _idle(ca, *busy):
    """Every LP but `busy` waits in NER(+inf) with nothing sent."""
    for lp in ca._ids:
        if lp not in busy:
            assert ca.on_request(lp, NER, INF, []) == []


def _term(ca, of, into):
    return dict(next(r for r in ca.lp_table() if r.lp == into).row)[of]


# --- the table ----------------------------------------------------------------


def test_a_decode_lead_adds_promising_cancel_and_finish_channels():
    table, plain = _table(), _table(None)
    assert table.decode_lead and not plain.decode_lead
    assert (
        table.lookahead(CANCEL) == ROUTER_IN == table.lookahead("traffic->router:http")
    )
    assert table.lookahead(FINISH) == table.lookahead(OUTPUT) == IPC
    finishes = [c.name for c in table._channels.values() if kind_of(c.name) == "finish"]
    assert len(finishes) == 8  # 4 prefill engines at DP 2
    assert all(table.promising(n) for n in [CANCEL, *finishes])
    assert not table.promising(OUTPUT) and not table.promising("traffic->router:http")
    assert CANCEL not in plain._channels and FINISH not in plain._channels
    # Without LP router (D3.9) traffic's cancels go to frontend-P's own URL on
    # http, which relays none: no cancel channel, and traffic promises nothing.
    bare = prefill_decode_table(
        admission_s=FLOOR,
        ipc_s=IPC,
        stream_s=FLOOR,
        router_s=ROUTER_S,
        kv_write_req_s=1e-4,
        decode_lead=LEAD,
    )
    assert bare.decode_lead and LpId("router") not in bare.registry.ids()
    assert not [c for c in bare._channels if kind_of(c) == "cancel"]
    assert not any(bare.promising(c.name) for c in bare.channels_from(LpId("traffic")))


def test_the_lps_declare_the_lead_s_delays_and_promising_channels():
    table = _table()
    delay = table.reaction_delay
    # traffic: a stream event or a stream's end provokes a request, no cancel
    assert delay("router->traffic:stream", "traffic->router:http") == 0.0
    assert delay("router->traffic:stream", CANCEL) == INF
    # the router: a cancel goes on as http or relay; http only as http
    assert delay(CANCEL, D_RELAY) == delay(CANCEL, "router->frontend-P0:http") == 0.0
    assert delay("traffic->router:http", D_RELAY) == INF
    # frontend-P: only a finish provokes the relay
    assert delay(FINISH, "frontend-P0->router:relay") == 0.0
    assert delay(OUTPUT, "frontend-P0->router:relay") == INF
    assert delay(OUTPUT, "frontend-P0->engine-P0:request#dp1") == 0.0
    # frontend-D: a relay its request after the least intake; an output a stream
    assert delay(D_RELAY, "frontend-D0->engine-D0:request#dp2") == INTAKE
    assert delay(D_RELAY, "frontend-D0->engine-D0:control#dp0") == INTAKE
    assert delay(D_RELAY, STREAM) == 0.0
    assert delay(D_OUTPUT, STREAM) == 0.0
    assert delay(D_OUTPUT, "frontend-D0->engine-D0:request#dp0") == INF
    # engine-P: any message a finish after the least output step, all else at once
    for into in (
        "frontend-P0->engine-P0:request#dp0",
        "engine-D1->engine-P0:kv_write_req#dp3.dp1",
    ):
        assert delay(into, FINISH) == STEP
        assert delay(into, OUTPUT) == 0.0
    # decode engines declare nothing
    assert not table.declares(ED)


def test_reach_adds_each_receiver_s_delay_and_d_none_at_its_source():
    table = _table()
    assert table.reach(STREAM, ED) == pytest.approx(BACK)
    assert table.reaction_distance(FD, ED) == pytest.approx(DECODE_IPC)
    assert table.reaction_distance(ROUTER, ED) == pytest.approx(
        RELAY + INTAKE + DECODE_IPC
    )
    assert table.reach(CANCEL, FD) == pytest.approx(RELAY)
    assert table.reach(CANCEL, ED) == pytest.approx(RELAY + INTAKE + DECODE_IPC)
    via_prefill = OUT + IPC + STEP + IPC + ROUTER_IN + RELAY
    assert table.reach("traffic->router:http", FD) == pytest.approx(via_prefill)
    # Without the lead the router relays a request's cancel straight on.
    assert _table(None).reach("traffic->router:http", FD) == pytest.approx(RELAY)


def test_under_a_stream_bypass_a_decode_frontend_declares_its_final_too():
    table = _table(stream_bypass=True)
    final = "frontend-D0->router:final"
    assert table.reaction_delay(D_OUTPUT, final) == 0.0
    assert table.reaction_delay(D_RELAY, final) == 0.0
    straight = "frontend-D0->traffic:stream"
    assert table.reach(straight, ED) == pytest.approx(BACK - OUT)


# --- a running LP's term ------------------------------------------------------


@pytest.mark.parametrize("lead", [LEAD, None], ids=["lead", "reactions"])
def test_a_decode_frontend_woken_only_by_outputs_leaves_its_engine_at_the_long_return(
    lead,
):
    """engine-D0 sends frontend-D0 an output and waits in TAR(0.03): the
    frontend is granted the output, and while it runs, streaming, its term in
    the engine's LBTS is its clock plus the long return, so the engine is
    granted its next step; without the lead its clock plus its request hop."""
    ca = _authority(lead)
    _idle(ca, FD, ED)
    assert ca.on_request(FD, NER, INF, []) == []
    replies = ca.on_request(ED, TAR, 0.03, [(D_OUTPUT, 0, FLOOR)])
    granted = [(lp, g) for lp, g, _ in replies]
    if lead is None:
        assert granted == [(FD, FLOOR)]
        assert _term(ca, FD, ED) == pytest.approx(FLOOR + DECODE_IPC - PATH_SLACK_S)
        return
    assert granted == [(FD, FLOOR), (ED, 0.03)]
    assert _term(ca, FD, ED) == pytest.approx(FLOOR + LONG)


def test_a_relay_released_to_a_decode_frontend_holds_its_engine_at_its_request_hop():
    ca = _authority()
    _idle(ca, FD, ED, ROUTER)
    assert ca.on_request(FD, NER, INF, []) == []
    assert ca.on_request(ED, TAR, 0.03, []) == []
    replies = ca.on_request(ROUTER, NER, INF, [(D_RELAY, 0, RELAY)])
    assert [(lp, g) for lp, g, _ in replies] == [(FD, RELAY)]
    assert _term(ca, FD, ED) == pytest.approx(RELAY + DECODE_IPC - PATH_SLACK_S)


def test_an_own_event_waking_a_decode_frontend_puts_its_request_at_its_clock():
    ca = _authority()
    _idle(ca, FD, ED)
    assert ca.on_request(ED, TAR, 0.03, []) == []
    replies = ca.on_request(FD, NER, 0.001, [])
    assert [(lp, g) for lp, g, _ in replies] == [(FD, 0.001)]
    assert _term(ca, FD, ED) == pytest.approx(0.001 + DECODE_IPC - PATH_SLACK_S)


@pytest.mark.parametrize("target, granted", [(0.009, True), (0.0101, False)])
def test_a_timer_pending_at_the_last_ner_bounds_every_channel_from_its_deadline(
    target, granted
):
    """frontend-D0 idles in NER(0.01) and is woken by an output first: its
    request comes no sooner than that timer, which fires once its clock
    passes it."""
    ca = _authority()
    _idle(ca, FD, ED)
    assert ca.on_request(FD, NER, 0.01, []) == []
    replies = ca.on_request(ED, TAR, target, [(D_OUTPUT, 0, FLOOR)])
    got = [(lp, g) for lp, g, _ in replies]
    assert got == ([(FD, FLOOR), (ED, target)] if granted else [(FD, FLOOR)])
    assert _term(ca, FD, ED) == pytest.approx(0.01 + DECODE_IPC - PATH_SLACK_S)


def test_an_unreleased_relay_bounds_an_idle_frontend_s_request_by_the_intake():
    """A relay pending at frontend-D0 at 0.02, which engine-D0's TAR keeps
    from it: its request comes no sooner than its arrival plus the intake."""
    ca = _authority()
    _idle(ca, FD, ED, ROUTER)
    assert ca.on_request(FD, NER, INF, []) == []
    assert ca.on_request(ROUTER, NER, INF, [(D_RELAY, 0, 0.02)]) == []
    replies = ca.on_request(ED, TAR, 0.01, [])
    assert [(lp, g) for lp, g, _ in replies] == [(ED, 0.01)]
    assert _term(ca, FD, ED) == pytest.approx(0.02 + INTAKE + DECODE_IPC)


# --- promises -----------------------------------------------------------------


def test_a_send_before_its_promise_is_refused_where_it_is_registered():
    """engine-P0 promises no finish on dp0 before 0.5: a finish it logs in the
    same request was sent before the promise and stands; a later one at its
    clock 0 is refused, and one at 0.5 stands."""
    ca = _authority()
    assert (
        ca.on_request(EP, PROMISE, 0.0, [(FINISH, 0, IPC)], promises=[(FINISH, 0.5)])
        == []
    )
    with pytest.raises(BackdatedEvent, match="promise was broken"):
        ca.on_request(EP, PROMISE, 0.0, [(FINISH, 1, IPC)])
    ca = _authority()
    ca.on_request(EP, PROMISE, 0.0, [], promises=[(FINISH, 0.5)])
    assert ca.on_request(EP, PROMISE, 0.0, [(FINISH, 0, 0.5 + IPC)]) == []


def test_a_promise_on_a_channel_that_is_not_promising_is_refused():
    with pytest.raises(ClockAbort, match="no promising channel"):
        _authority().on_request(EP, PROMISE, 0.0, [], promises=[(OUTPUT, 1.0)])
    with pytest.raises(ValueError, match="no decode lead"):
        _authority(None).on_request(EP, PROMISE, 0.0, [])


def _cancel_rests_on(promise, target):
    """Traffic, running at 0, promises no cancel before `promise`; engine-D0,
    whose LBTS that promise sets, asks TAR(`target`); every other LP idles."""
    ca = _authority()
    _idle(ca, TRAFFIC, ED)
    assert ca.on_request(TRAFFIC, PROMISE, 0.0, [], promises=[(CANCEL, promise)]) == []
    return ca, ca.on_request(ED, TAR, target, [])


CANCEL_BACK = ROUTER_IN + RELAY + INTAKE + DECODE_IPC  # a cancel to engine-D0


def test_a_lowered_promise_is_refused_where_a_grant_rests_on_it():
    ca, replies = _cancel_rests_on(0.02, 0.022)
    assert [(lp, g) for lp, g, _ in replies] == [(ED, 0.022)]
    assert _term(ca, TRAFFIC, ED) == pytest.approx(0.02 + CANCEL_BACK)
    with pytest.raises(
        ClockAbort, match="lowered its promise on traffic->router:cancel"
    ):
        ca.on_request(TRAFFIC, PROMISE, 0.0, [], promises=[(CANCEL, 0.01)])


def test_a_promise_lowered_short_of_every_grant_or_raised_stands():
    ca, replies = _cancel_rests_on(1.0, 0.022)
    assert [(lp, g) for lp, g, _ in replies] == [(ED, 0.022)]
    assert ca.on_request(TRAFFIC, PROMISE, 0.0, [], promises=[(CANCEL, 0.5)]) == []
    assert ca._promise[CANCEL] == 0.5
    assert ca.on_request(TRAFFIC, PROMISE, 0.0, [], promises=[(CANCEL, 2.0)]) == []
    assert ca._promise[CANCEL] == 2.0


def test_a_raised_promise_gets_no_reply_and_grants_what_it_makes_due():
    ca, replies = _cancel_rests_on(0.02, 0.025)
    assert replies == []
    replies = ca.on_request(TRAFFIC, PROMISE, 0.0, [], promises=[(CANCEL, 0.03)])
    assert [(lp, g) for lp, g, _ in replies] == [(ED, 0.025)]


FINISH1 = "engine-P0->frontend-P0:finish#dp1"
# A finish relayed to engine-D0, less the path slack.
FINISH_BACK = IPC + CANCEL_BACK - PATH_SLACK_S


@pytest.mark.parametrize("granted", [True, False], ids=["granted", "not-granted"])
def test_a_refused_step_s_lower_finish_promise_is_refused_where_a_grant_rests_on_it(
    granted,
):
    """engine-P0 idles at 0, promising its finishes no sooner than its least
    output step on, and engine-D0 is granted 30 ms on that promise. Under
    ``--on-refusal mark`` a step outside its law's hull charges no device
    time, so the next step's pull, 1 ms on, lowers the promise below what
    engine-D0's grant rests on: the authority refuses it. Lowered before
    engine-D0 asked, short of every grant, it stands."""
    ca = _authority()
    _idle(ca, EP, ED)
    idle = [(FINISH, STEP), (FINISH1, STEP)]
    assert ca.on_request(EP, PROMISE, 0.0, [], promises=idle) == []
    assert _term(ca, EP, ED) == pytest.approx(STEP + FINISH_BACK)
    if granted:
        assert [(lp, g) for lp, g, _ in ca.on_request(ED, TAR, 0.03, [])] == [
            (ED, 0.03)
        ]
    pull = [(FINISH, 0.001), (FINISH1, 0.001)]
    if granted:
        with pytest.raises(ClockAbort, match="lowered its promise on engine-P0"):
            ca.on_request(EP, TAR, 0.001, [], promises=pull)
    else:
        assert ca.on_request(EP, TAR, 0.001, [], promises=pull) == []
        assert _term(ca, EP, ED) == pytest.approx(0.001 + FINISH_BACK)


def test_a_client_run_s_end_takes_traffic_s_promise_with_it():
    """Traffic promises no cancel before 5, then every LP idles: the client
    run ends and traffic resigns, its promise with it, so the next client
    starts from none."""
    ca = ClockAuthority(
        _table(), ceilings=True, wide_ceilings=True, client=TRAFFIC, client_runs=2
    )
    _idle(ca, TRAFFIC)
    assert ca.on_request(TRAFFIC, PROMISE, 0.0, [], promises=[(CANCEL, 5.0)]) == []
    replies = ca.on_request(TRAFFIC, NER, INF, [])
    assert (TRAFFIC, INF) in [(lp, g) for lp, g, *_ in replies]  # it resigned
    assert CANCEL not in ca._promise


REQUEST1 = "frontend-P0->engine-P0:request#dp1"
ED1 = LpId("engine-D1")


def test_a_member_parked_in_a_joined_ner_keeps_its_engine_s_finishes_at_n():
    """engine-P0's ranks are members: dp0 parks to dispatch a forward and dp1
    idles in NER, a request to dp1 pending at 0.01; engine-D1, running, holds
    engine-P0 from its grant. The joined NER is no idle point: dp0, released
    at its grant, can finish then. engine-P0's term in engine-D0's LBTS is
    that N plus a finish's relay, not the request plus the least output step,
    so engine-D0 is not granted TAR(0.03), which engine-D1's term allows."""
    table = _table()
    members = {EP: topology._members(table, (2, 4))[EP]}
    ca = ClockAuthority(table, members=members, ceilings=True, wide_ceilings=True)
    _idle(ca, EP, ED, FP, ED1)
    assert ca.on_request(EP, PARK, INF, [], member="dp0") == []
    assert ca.on_request(FP, NER, INF, [(REQUEST1, 0, 0.01)]) == []
    assert ca.on_request(EP, NER, INF, [], member="dp1") == []
    assert _term(ca, EP, ED) == pytest.approx(0.01 + FINISH_BACK)
    assert ca.on_request(ED, TAR, 0.03, []) == []


# --- the cycle ----------------------------------------------------------------


def _pair(declare_b=True):
    """LPs a, b and c: a sends b kinds x and z, b sends a kind y, c sends a
    kind w. b answers x with y, z with nothing; a's x is promising."""
    registry = LpRegistry()
    a, b, c = (registry.register(LpId(n)) for n in "abc")
    table = ChannelTable(registry)
    for name, src, dst, lookahead in (
        ("a->b:x", a, b, 0.25),
        ("a->b:z", a, b, 0.25),
        ("b->a:y", b, a, 0.5),
        ("c->a:w", c, a, 0.9),
    ):
        table.declare(name, src, dst, lookahead, "inline")
    table.mark_promising("a->b:x")
    if declare_b:
        table.mark_reactions(b, {"x": ("y",), "z": ()})
    table.decode_lead = True
    return table, a, b, c


def test_a_return_on_the_lp_s_own_promised_channel_starts_at_the_promise():
    table, a, b, c = _pair()
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    assert ca.on_request(c, NER, INF, []) == []
    assert ca.on_request(b, NER, INF, []) == []
    assert ca.on_request(a, PROMISE, 0.0, [], promises=[("a->b:x", 5.0)]) == []
    [(lp, g, released)] = ca.on_request(a, NER, 1.0, [])
    assert (lp, g) == (a, 1.0)
    assert released.ceiling == pytest.approx(5.0 + 0.25 + 0.5)


def test_a_first_hop_into_a_declaring_lp_in_tar_counts_its_n_and_its_return():
    """b is woken by z, which provokes nothing, past its NER(10)'s timer still
    pending, and waits in TAR(3): its term in a's LBTS is that timer plus its
    y hop, 10.5. a's x at its grant 1.0 is released to b at 3.0, which can
    answer it then: a's ceiling stops at 3.5, where #3968 would drop the hop."""
    table, a, b, c = _pair()
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    assert ca.on_request(b, NER, 10.0, []) == []
    replies = ca.on_request(a, NER, 1.0, [("a->b:z", 0, 0.25)])
    assert [(lp, g) for lp, g, _ in replies] == [(b, 0.25)]
    assert ca.on_request(b, TAR, 3.0, []) == []
    [(lp, g, released)] = ca.on_request(c, NER, INF, [])
    assert (lp, g) == (a, 1.0)
    assert _term(ca, b, a) == pytest.approx(10.5)
    assert released.ceiling == pytest.approx(3.5)


# --- the runtime --------------------------------------------------------------


class FakeConn:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return self.replies.pop(0)


def _runtime(lp, *replies, table=None):
    rt = LPRuntime(lp, table or _table(), FakeConn(*replies))
    rt.start_run()
    return rt


def test_a_promise_rides_the_next_request_and_refuses_a_send_before_it_there():
    rt = _runtime(EP)
    rt.stamp_send(FINISH)
    rt.promise(FINISH, 0.5)
    rt.stamp_send(FINISH)  # the promise is not told yet: it binds nothing
    assert rt.promise(FINISH, 0.5, at_once=True)
    kind, t, log, *_, promises = rt.conn.sent[-1]
    assert (kind, t, [s for _, s, _ in log], promises) == (
        PROMISE,
        0.0,
        [0, 1],
        [(FINISH, 0.5)],
    )
    with pytest.raises(RuntimeError, match="before its promise 0.5"):
        rt.stamp_send(FINISH)
    assert rt.refusals[-1].startswith(f"clock:stamp_send on {FINISH} at 0.0")
    rt.stamp_send(OUTPUT)  # another channel is not bound


@pytest.mark.parametrize("lowered", [True, False])
def test_a_lowered_promise_answers_no_call_of_its_own(lowered):
    rt = _runtime(TRAFFIC, (2.0, {}))
    rt.ceiling, rt.promised = 10.0, {CANCEL: 5.0}
    rt.promise(CANCEL, 1.0 if lowered else 6.0)
    assert rt.next_event(2.0) == 2.0
    assert len(rt.conn.sent) == int(lowered)
    if lowered:
        assert rt.conn.sent[0][0] == NER and rt.conn.sent[0][-1] == [(CANCEL, 1.0)]


def _engine_p():
    """engine-P0's runtime with its output relay, installed."""
    rt = _runtime(EP, (0.01, {}), (0.012, {}))
    RelayQueue(rt, WrappedSocket(rt, None, OUTPUT))
    clock.install(rt)
    return rt


@pytest.mark.parametrize("after", [STEP, 0.0, None], ids=["past", "soon", "unsaid"])
def test_a_prefill_engine_promises_its_finishes_at_each_step_from_its_reply(after):
    """A step priced 10 ms with 2 ms to its pull: its finishing outputs come no
    sooner than its pull plus how far past it the reply puts the next one, its
    backend's least output step where none can surface there; a reply that
    says nothing promises the pull."""
    rt = _engine_p()
    reply = SimpleNamespace(predicted_s=0.01, out_s=0.002)
    if after is not None:
        reply.compass_finish_after_s = after
    try:
        clock.charge(reply)
    finally:
        clock.install(None)
    assert rt.finish_ch == FINISH
    first, second = rt.conn.sent
    assert first[:2] == (TAR, 0.01) and second[:2] == (TAR, 0.012)
    assert first[-1] == [(FINISH, 0.012 + (after or 0.0))]
    assert len(second) == 4  # nothing more to promise
    assert rt.finish_after == (after or 0.0)


@pytest.mark.parametrize(
    "soon, parking", [(False, False), (True, False), (False, True)]
)
def test_a_prefill_engine_promises_from_its_idle_point_after_a_step_past_its_pull(
    soon, parking
):
    rt = _engine_p()
    after = 0.0 if soon else STEP
    reply = SimpleNamespace(predicted_s=0.01, out_s=0.002, compass_finish_after_s=after)
    try:
        clock.charge(reply)
        rt.parking = parking
        assert clock.idle(lambda: INF) is False
    finally:
        clock.install(None)
    sent = rt.conn.sent[2:]
    if soon:
        assert sent == [] and rt.promises == {}
    elif parking:  # it rides the next request instead
        assert sent == [] and rt.promises == {FINISH: 0.012 + STEP}
    else:
        assert [(m[0], m[-1]) for m in sent] == [(PROMISE, [(FINISH, 0.012 + STEP)])]
        assert rt.idle_calls == rt.calls


def test_a_refused_step_s_lower_promise_rides_a_call_below_the_ceiling():
    """Under ``--on-refusal mark`` a refused step charges no device time: its
    reply's 0 s step and 1 ms to its pull put engine-P0's finishing outputs at
    the pull, below the promise its idle point told. Below its ceiling it
    answers the step's first round on its own no more: a call carries the
    lower promise to the authority, which checks it; the next round it answers
    on its own."""
    below = Released()
    below.ceiling = 1.0  # the grant's, as the one it ran below
    rt = _runtime(EP, (0.0, below))
    RelayQueue(rt, WrappedSocket(rt, None, OUTPUT))
    rt.ceiling, rt.promised = 1.0, {FINISH: STEP}
    clock.install(rt)
    reply = SimpleNamespace(predicted_s=0.0, out_s=0.001, compass_finish_after_s=0.0)
    try:
        clock.charge(reply)
    finally:
        clock.install(None)
    [(kind, t, *_, promises)] = rt.conn.sent
    assert (kind, t, promises) == (TAR, 0.0, [(FINISH, 0.001)])
    assert rt.now == 0.001 and rt.promised[FINISH] == 0.001


class FakeRaw:
    type = zmq.PUSH

    def __init__(self):
        self.frames = []

    def send_multipart(self, frames, **kw):
        self.frames.append(frames)


def test_a_finishing_batch_goes_on_finish_and_all_else_on_output_one_socket():
    rt = _runtime(EP)
    raw = FakeRaw()
    wsock = WrappedSocket(rt, raw, OUTPUT)
    relay = RelayQueue(rt, wsock)
    done, running = SimpleNamespace(finished=True), SimpleNamespace(finished=False)
    items = [
        ("STREAM", [(1, running), (2, done)]),
        ("STREAM", [(1, running)]),
        [object()],
    ]
    for item in items:
        relay.put(item)
    for _ in items:
        relay.get()
        wsock.send_multipart([b"x"])
    headers = [pickle.loads(frames[0]) for frames in raw.frames]
    assert [(ch, seq) for ch, _, seq in headers] == [
        (FINISH, 0),
        (OUTPUT, 0),
        (OUTPUT, 1),
    ]
    assert [ch for ch, _, _ in rt.send_log] == [FINISH, OUTPUT, OUTPUT]


def test_a_prefill_frontend_s_output_socket_takes_its_engine_s_finish_too():
    rt = LPRuntime(FP, _table(), FakeConn())
    assert socket_channels(rt, "output#dp1") == (
        "engine-P0->frontend-P0:output#dp1",
        "engine-P0->frontend-P0:finish#dp1",
    )
    plain = LPRuntime(FP, _table(None), FakeConn())
    assert socket_channels(plain, "output#dp1") == (
        "engine-P0->frontend-P0:output#dp1",
    )
    engine = LPRuntime(EP, _table(), FakeConn())
    assert socket_channels(engine, "output#dp1") == (
        "engine-P0->frontend-P0:output#dp1",
    )


# --- the wire -----------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        (TAR, 1.0, [(FINISH, 0, 0.5)], INF, [], False, [], [(FINISH, 1.5)]),
        (PROMISE, 0.25, [], INF, [], False, [], [(CANCEL, INF)]),
        (TAR, 1.0, [], INF, [], False, [2.0], [(FINISH, -INF)]),
    ],
    ids=["tar", "promise", "rounds-withdrawn"],
)
def test_a_promise_frames_and_parses_back(message):
    assert decode(encode(message)) == message


# --- nothing else changes, on generated runs ----------------------------------

A, KINDS = LpId("a"), ("m", "n")


def _lead_table(seed, lead=True):
    """`seed`'s LPs, two to four of a, b, c and d, joined by channels of
    kinds m and n, and a's declaration: per inbound kind the outbound kinds it
    provokes, each at 0 or 0.5 s; a's first channel out promising. Under
    `lead`, the table declares them as a decode lead's."""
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
                    name = f"{src}->{dst}:{kind}"
                    table.declare(name, LpId(src), LpId(dst), lookahead, "inline")
    reactions = {}
    for kind in KINDS:
        x = generated._lcg(x)
        provoked = ((), ("m",), ("n",), ("m", "n"), None)[(x >> 8) % 5]
        if provoked is not None:
            delays = [(generated._lcg(x + k) >> 9) % 2 * 0.5 for k in range(2)]
            reactions[kind] = dict(zip(provoked, delays))
    promised = next((c.name for c in table.channels_from(A)), None)
    if lead:
        table.mark_reactions(A, reactions)
        if promised is not None:
            table.mark_promising(promised)
        table.decode_lead = True
    return table, reactions, promised


def _drive_lead(seed, pick, lead):
    """`test_channel_reactions._drive`'s generated LPs, below their ceilings
    under `lead`. LP a sends as its declaration and promise allow, whether or
    not the authority saw its last NER: on a channel only where a message
    released to it since its last NER provokes it, no sooner than that
    message's arrival plus its delay, and on its promised channel no sooner
    than the promise it made in an earlier request; it raises that promise at
    each request, which rides its next call to the authority. Returns each
    LP's grants as it sees them, the authority, and how many of a's sends its
    declaration or promise held back."""
    table, reactions, promised = _lead_table(seed, lead)
    ca = ClockAuthority(
        table, timeline=generated.TimelineLog(), ceilings=lead, wide_ceilings=lead
    )
    ids = table.registry.ids()
    own = {
        i: {"k": 0, "g": 0.0, "received": 0}
        | {"seq": {c.name: 0 for c in table.channels_from(i)}}
        for i in ids
    }
    lp = {
        i: {"ceiling": -INF, "ahead": [], "log": [], "steps": [], "asked": None}
        for i in ids
    }
    # a's kinds released since its last NER, by first arrival; the promise it
    # made, the one its current request makes, and the one the authority has.
    since = {"live": {}, "made": -INF, "making": -INF, "told": -INF}
    held = [0]
    seen = {i: [] for i in ids}

    def allowed(out, g):
        if out == promised and g < since["made"]:
            return False
        for kind, first in since["live"].items():
            provoked = reactions.get(kind)
            delay = 0.0 if provoked is None else provoked.get(kind_of(out))
            if delay is not None and g >= first + delay:
                return True
        return False

    def request(i):
        mine = own[i]
        if mine["k"] >= generated.STEPS:
            period = (INF, 0.75, 1.5)[(seed + ord(i.name[0])) % 3]
            return NER, INF, [], mine["g"] + period
        x = generated._lcg(
            generated._lcg(
                seed * 7919 + mine["k"] * 104729 + mine["received"] * 31 + ord(i.name)
            )
        )
        log = []
        for channel in table.channels_from(i):
            x = generated._lcg(x)
            if not x % 2:
                continue
            if i == A and not allowed(channel.name, mine["g"]):
                held[0] += 1
                continue
            seq = mine["seq"][channel.name]
            log.append((channel.name, seq, mine["g"] + channel.lookahead_s))
            mine["seq"][channel.name] += 1
        if i == A and promised is not None:
            raise_by = (0.0, 0.5, 1.0)[(x >> 6) % 3]
            since["making"] = max(since["made"], mine["g"] + raise_by)
        d = (0.0, 0.5, 1.0)[(x >> 8) % 3]
        kind, t = ((TAR, d), (NER, d), (NER, INF), (TAR, d))[(x >> 4) % 4]
        return kind, mine["g"] + t, log, INF

    def asked(i, kind):
        """`i` made a request: a's promise binds its later sends, and an NER
        is an idle point, where it has answered all it took."""
        if i == A:
            since["made"] = max(since["made"], since["making"])
            if kind == NER:
                since["live"] = {}

    def took(i, g, got):
        seen[i].append((g, sorted(got)))
        own[i].update(k=own[i]["k"] + 1, g=g, received=own[i]["received"] + len(got))
        if i == A:
            for c, _, a in got:
                since["live"].setdefault(kind_of(c), a)

    running, x = list(ids), 0
    for _ in range(100000):
        x = generated._lcg(x)
        i = pick(sorted(running), x)
        running.remove(i)
        mine = lp[i]
        while True:
            kind, t, log, t_daemon = request(i)
            asked(i, kind)
            mine["log"] += log
            first = mine["ahead"][0][0] if mine["ahead"] else INF
            to = t if kind == TAR else min(t, t_daemon, first)
            essential = kind == TAR or t < INF or mine["ahead"]
            if not (own[i]["g"] <= to < mine["ceiling"] and essential):
                break
            reached = [m for m in mine["ahead"] if m[0] <= to]
            mine["ahead"] = mine["ahead"][len(reached) :]
            mine["steps"].append((kind, t, to, len(mine["log"])))
            took(i, to, [(c, s, a) for a, c, s in reached])
        steps, log = mine["steps"], mine["log"]
        mine["steps"], mine["log"] = [], []
        mine["asked"] = (kind, t, t_daemon)
        promises = ()
        if i == A and lead and promised is not None and since["made"] > since["told"]:
            promises, since["told"] = [(promised, since["made"])], since["made"]
        ahead = lead and kind == NER
        replies = ca.on_request(
            i, kind, t, log, t_daemon, None, steps, ahead, (), promises
        )
        for j, g, released in replies:
            theirs = lp[j]
            pairs = [(c, s, a) for c, r in released.items() for s, a in r]
            reached = [(c, s, a) for a, c, s in theirs["ahead"]]
            got = [m for m in pairs if m[2] <= g] + reached
            theirs["ahead"] = sorted((a, c, s) for c, s, a in pairs if a > g)
            ceiling = getattr(released, "ceiling", None)
            theirs["ceiling"] = -INF if ceiling is None else ceiling
            if g == INF:
                seen[j].append((g, sorted(got)))
                continue
            took(j, g, got)
            running.append(j)
        if any(r and r[-1][0] == INF for r in seen.values()):
            return seen, ca, held[0]
    raise AssertionError(f"seed {seed} did not finish")


def test_a_lead_s_declarations_and_promises_leave_every_grant_as_it_is():
    """LPs whose sends follow LP a's declared delays, its promise and its
    term's rules get every grant, and the authority keeps the timeline, of a
    run with neither local grants nor the lead, in fewer calls than they make."""
    held = served = asked = 0
    for seed in generated.SEEDS:
        for pick in generated.PICKS.values():
            off, off_ca, _ = _drive_lead(seed, pick, False)
            on, on_ca, held_on = _drive_lead(seed, pick, True)
            assert on == off, seed
            assert on_ca.grants == off_ca.grants, seed
            assert generated._by_lp(on_ca) == generated._by_lp(off_ca), seed
            held += held_on
            served += sum(on_ca.requests_served.values())
            asked += sum(off_ca.requests_served.values())
    assert held  # a's declaration and promise held some of its sends back
    assert served < asked
