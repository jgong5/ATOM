# SPDX-License-Identifier: MIT
"""``COMPASS_PP_QUIET=1``: a downstream pipeline stage's empty poll is quiet.

* **The floor.** A downstream stage (`downstream_stage`) states a send floor of
  ``+inf`` with its quiet NER: every channel out of it is covered and every
  channel into it a trigger, so it leaves every other LP's LBTS until a message
  is on its way to it; a grant releasing it anything voids the floor; a send it
  logs under the floor ends the run (the send-floor check).
* **The horizon.** Its grants with a ceiling carry the essential horizon, which
  rides the wire; it answers its own NERs past the cycle term while its sends
  allow, and a daemon deadline at or below that horizon, and the authority
  replays them (`_replay`).
* **Exactness.** A pipeline whose stages poll on their own, driven under many
  request orders with the switch and without, gives every LP the same grants
  and the authority the same timeline, with fewer calls.
* **Off.** Unset, no LP is a quiet stage, no grant carries a horizon, and an
  LP's floor and own steps are as before.
"""

import math

import pytest

from atom.compass.clock import (
    NER,
    TAR,
    ChannelTable,
    ClockAbort,
    ClockAuthority,
    LpId,
    LpRegistry,
    Released,
    TimelineLog,
)
from atom.compass.clock.authority import downstream_stage, pp_quiet_on
from atom.compass.clock_transport import wire
from atom.compass.runner import pp_send

INF = math.inf
FE, P0, P1, P2 = (LpId(n) for n in ("frontend", "engine-pp0", "engine-pp1", "engine-pp2"))
REQ = "frontend->engine-pp0:req"
D01, D12 = "engine-pp0->engine-pp1:data", "engine-pp1->engine-pp2:data"
META2 = "engine-pp0->engine-pp2:meta"
A10, A21 = "engine-pp1->engine-pp0:ack", "engine-pp2->engine-pp1:ack"
TOK = "engine-pp2->engine-pp0:tok"
OUT1 = "engine-pp1->frontend:out"
LA = {REQ: 0.05, D01: 0.001, D12: 0.001, META2: 0.06, A10: 0.047, A21: 0.047, TOK: 0.06, OUT1: 0.06}


def _table():
    registry = LpRegistry()
    for lp in (FE, P0, P1, P2):
        registry.register(lp)
    table = ChannelTable(registry)
    for name, la in LA.items():
        src, _, rest = name.partition("->")
        dst = rest.partition(":")[0]
        table.declare(name, LpId(src), LpId(dst), la, "inline")
    return table


@pytest.fixture(autouse=True)
def _no_ner_wide(monkeypatch):
    """These tests are of COMPASS_PP_QUIET alone (test_ner_wide.py has the other)."""
    monkeypatch.delenv("COMPASS_NER_WIDE", raising=False)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("COMPASS_PP_QUIET", "1")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("COMPASS_PP_QUIET", raising=False)


def _lbts(ca, lp):
    (row,) = [row for row in ca.lp_table() if row.lp == lp]
    return min(term for _, term in row.row)


def test_a_downstream_stage_is_an_engine_stage_past_the_head():
    assert downstream_stage("engine-P-pp1") and downstream_stage("engine-P1-pp3")
    assert not downstream_stage("engine-P-pp0") and not downstream_stage("engine-D")
    assert not downstream_stage("frontend-P") and not downstream_stage("engine-P-ppx")


def test_the_switch_reads_its_env(monkeypatch):
    for value, want in (("1", True), ("0", False), ("", False)):
        monkeypatch.setenv("COMPASS_PP_QUIET", value)
        assert pp_quiet_on() is want
    monkeypatch.delenv("COMPASS_PP_QUIET")
    assert pp_quiet_on() is False


def _idle_stages(floor):
    """The head waits in TAR(10); stage 2, then stage 1, poll a daemon 1.0 ahead
    with `floor`; the frontend idles."""
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    assert ca.on_request(FE, NER, INF, []) == []
    assert ca.on_request(P0, TAR, 10.0, []) == []
    assert ca.on_request(P2, NER, INF, [], 1.0, floor=floor) == []
    return ca, ca.on_request(P1, NER, INF, [], 1.0, floor=floor)


def test_off_an_idle_stage_bounds_its_neighbour_by_its_daemon_wake(off):
    ca, replies = _idle_stages(None)
    (p1,) = [r for i, g, r in replies if i == P1]
    # stage 2 may send at its wake, 1.0, its ack arriving 0.047 later.
    assert p1.wide == pytest.approx(1.047) and p1.horizon is None
    assert not ca._quiet


def test_off_a_downstream_floor_is_the_frontend_rule(off):
    """Unset, a stage's floor covers its channels into engines only, as a
    frontend's: its own output to the frontend stays its clock's term."""
    ca, _ = _idle_stages(INF)
    assert OUT1 not in ca._covered[P1] and A10 in ca._covered[P1]
    assert D01 not in ca._triggers[P1]


def test_a_quiet_stage_leaves_its_neighbours_lbts(on):
    ca, replies = _idle_stages(INF)
    got = {i: (g, r) for i, g, r in replies}
    g1, p1 = got[P1]
    assert g1 == 1.0
    # Stage 2 is out: stage 1's wide ceiling is the head's TAR plus pp_data's hop.
    assert p1.wide == pytest.approx(10.001)
    assert p1.ceiling == pytest.approx(1.0 + 0.001 + 0.047)  # the cycle term stays
    assert p1.horizon == 10.0
    # Stage 1 runs at 1.0 under its floor: stage 2 is granted past it too.
    assert got[P2][0] == 1.0 and got[P2][1].wide == pytest.approx(10.002)
    # Every channel out of a stage is covered, every channel in a trigger.
    assert set(ca._covered[P1]) == {D12, A10, OUT1} and set(ca._triggers[P1]) == {D01, A21}
    assert P0 not in ca._quiet and FE not in ca._quiet


def test_a_message_on_its_way_bounds_a_quiet_stage_by_its_arrival(on):
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    ca.on_request(FE, NER, INF, [])
    ca.on_request(P2, NER, INF, [], 1.0, floor=INF)
    ca.on_request(P1, NER, INF, [], 1.0, floor=INF)
    # The head sends stage 1 a batch arriving at 5.0 and waits far ahead.
    ca.on_request(P0, TAR, 10.0, [(D01, 0, 5.0)])
    assert _lbts(ca, P2) == pytest.approx(5.0 + 0.001)  # stage 1's reaction
    assert _lbts(ca, FE) == pytest.approx(5.0 + 0.06)


def test_a_release_voids_the_floor_and_the_stage_then_sends(on):
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    ca.on_request(FE, NER, INF, [])
    ca.on_request(P2, NER, INF, [], 3.0, floor=INF)
    ca.on_request(P0, TAR, 10.0, [(D01, 0, 2.0)])
    replies = ca.on_request(P1, NER, INF, [], 3.0, floor=INF)
    (p1,) = [(g, r) for i, g, r in replies if i == P1]
    assert p1[0] == 2.0 and p1[1][D01] == [(0, 2.0)]
    assert P1 not in ca._floor
    # Its forward's send to stage 2 is no breach.
    ca.on_request(P1, TAR, 2.5, [(D12, 0, 2.0 + 0.001), (A10, 0, 2.0 + 0.047)])
    assert _lbts(ca, P2) == pytest.approx(2.5 + 0.001)


def test_a_send_under_the_quiet_floor_ends_the_run(on):
    ca, _ = _idle_stages(INF)
    with pytest.raises(ClockAbort, match="below engine-pp1's send floor inf"):
        ca.on_request(P1, NER, INF, [(D12, 0, 1.0 + 0.001)], 2.0, floor=INF)


def test_a_send_under_the_quiet_floor_in_an_own_steps_log_ends_the_run(on):
    ca, _ = _idle_stages(INF)
    steps = [(NER, INF, 1.5, 1)]  # a send made before its step to 1.5
    with pytest.raises(ClockAbort, match="send floor inf"):
        ca.on_request(P1, NER, INF, [(OUT1, 0, 1.0 + 0.06)], 2.0, steps=steps, floor=INF)


def test_own_ners_past_the_cycle_term_replay_up_to_the_wide_ceiling_and_horizon(on):
    ca, _ = _idle_stages(INF)
    served = ca.requests_served["engine-pp1"]
    granted = ca.grants["engine-pp1"]
    steps = [(NER, INF, 1.0 + k / 10, 0) for k in range(1, 10)]  # 1.1 .. 1.9
    ca.on_request(P1, NER, INF, [], 2.0, steps=steps, ahead=True, floor=INF)
    assert ca.grants["engine-pp1"] == granted + 9 + 1  # each step, then 2.0's grant
    assert ca.requests_served["engine-pp1"] == served + 1
    to = [r.time_to for r in ca.timeline.records() if r.lp == P1]
    assert to[-10:] == pytest.approx([1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0])


@pytest.mark.parametrize(
    "step, why",
    [
        ((NER, INF, 10.5, 0), "below its ceiling"),  # past the wide ceiling 10.001
        ((NER, 1.2, 1.3, 0), "by the horizon"),  # past its own target
    ],
)
def test_own_ners_past_the_wide_ceiling_or_their_target_abort(on, step, why):
    ca, _ = _idle_stages(INF)
    with pytest.raises(ClockAbort, match=why):
        ca.on_request(P1, NER, INF, [], 11.0, steps=[step], floor=INF)


def test_a_daemon_step_past_the_horizon_aborts(on):
    """The head's TAR(10) is the horizon: a daemon deadline past it is granted
    only once some essential time reaches it."""
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    ca.on_request(FE, NER, INF, [])
    ca.on_request(P0, TAR, 10.0, [])
    ca.on_request(P2, NER, INF, [], 9.9, floor=INF)
    replies = ca.on_request(P1, NER, INF, [], 9.9, floor=INF)
    (p1,) = [r for i, g, r in replies if i == P1]
    assert p1.wide == pytest.approx(10.001) and p1.horizon == 10.0
    with pytest.raises(ClockAbort, match="by the horizon 10.0"):
        ca.on_request(P1, NER, INF, [], 11.0, steps=[(NER, INF, 10.0005, 0)], floor=INF)


@pytest.mark.parametrize("quiet", [False, True])
def test_only_a_quiet_stages_own_ner_passes_the_cycle_term(monkeypatch, quiet):
    """Stage 2 waits in TAR(5): stage 1's ceiling is its cycle term, 1.048, its
    wide ceiling stage 2's ack after 5.0. An own NER to 2.0 replays only under
    the switch; the head's, a stage of no pipeline past it, never does."""
    monkeypatch.setenv("COMPASS_PP_QUIET", "1" if quiet else "0")
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    ca.on_request(FE, NER, INF, [])
    ca.on_request(P0, TAR, 10.0, [])
    ca.on_request(P2, TAR, 5.0, [])
    (p1,) = [r for i, g, r in ca.on_request(P1, NER, INF, [], 1.0) if i == P1]
    assert (p1.ceiling, p1.wide) == pytest.approx((1.048, 5.047))
    assert p1.horizon == (10.0 if quiet else None)
    steps = [(NER, INF, 2.0, 0)]
    if quiet:
        ca.on_request(P1, NER, INF, [], 3.0, steps=steps)
        assert [r.time_to for r in ca.timeline.records() if r.lp == P1][-2:] == [2.0, 3.0]
    else:
        with pytest.raises(ClockAbort, match="below its ceiling 1.04"):
            ca.on_request(P1, NER, INF, [], 3.0, steps=steps)


def test_the_horizon_rides_the_wire_and_its_absence_changes_nothing():
    plain = Released({"x": [(0, 1.0)]})
    plain.ceiling, plain.wide = 2.0, 3.0
    body = wire._grant_out(None, 1.5, plain)
    assert "horizon" not in body
    _, g, back = wire._grant_in(body)
    assert back.horizon is None and (back.ceiling, back.wide) == (2.0, 3.0)
    plain.horizon = 7.25
    _, g, back = wire._grant_in(wire._grant_out(None, 1.5, plain))
    assert back.horizon == 7.25 and back == plain
    plain.horizon = -INF
    assert wire._grant_in(wire._grant_out(None, 1.5, plain))[2].horizon == -INF


# --- the stage loop's side: when its poll states the floor ---------------------


class _Rt:
    def __init__(self, horizon=None):
        self.holds_work = lambda: self.work
        self.work = False
        self.horizon = horizon
        self.floor_fn = None
        self.quiet_ok = False
        self.calls = 0


def test_a_stage_states_the_floor_only_in_an_empty_bounded_poll_once_a_grant_carried_the_horizon():
    rt = _Rt(horizon=5.0)
    floors = []

    def recv_metadata(timeout_ms=None):
        if timeout_ms:  # WrappedSocket.poll asks holds_work, then the NER
            rt.holds_work()
        floors.append(rt.floor_fn())
        return None

    polled = pp_send._quiet_polls(rt, recv_metadata)
    assert rt.quiet_ok is True
    polled(timeout_ms=1)
    rt.work = True
    polled(timeout_ms=1)  # holding work: an essential poll, no floor
    rt.work = False
    polled(timeout_ms=0)  # a zero poll asks nothing
    polled(1)
    rt.horizon = None
    polled(timeout_ms=1)  # no horizon yet: the authority may not honour it
    assert floors == [INF, None, None, INF, None]
    assert rt.floor_fn() is None  # outside a poll, a TAR's call states none


# --- the LP's own NERs -----------------------------------------------------------


class _Conn:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return self.replies.pop(0)


def _grant(g, ceiling, wide, horizon):
    r = Released({D01: [], A21: []})
    r.ceiling, r.wide, r.horizon = ceiling, wide, horizon
    return (g, r)


def _stage(quiet, *replies):
    from atom.utils.clock import LPRuntime

    rt = LPRuntime(P1, _table(), _Conn(*replies))
    rt.start_run()
    rt.quiet_ok = quiet
    return rt


@pytest.mark.parametrize("quiet", [False, True])
def test_a_quiet_stage_answers_its_daemon_ner_below_the_wide_ceiling_and_the_horizon(quiet):
    """The wider rule is the authority's to grant: an LP takes it from a grant
    that carries the horizon, and asks as before from one that does not."""
    horizon = 10.0 if quiet else None
    rt = _stage(quiet, _grant(1.0, 1.048, 10.001, horizon), _grant(1.001, 1.049, 10.001, horizon))
    assert rt.next_event(INF, 1.0) == 1.0
    assert rt.next_event(INF, 1.001) == 1.001
    assert len(rt.conn.sent) == (1 if quiet else 2)
    if quiet:
        assert rt.steps == [(NER, INF, 1.001, 0)]
        # past the horizon: it asks
        rt.conn.replies.append(_grant(10.0005, 10.04, 10.001, 10.0))
        rt.next_event(INF, 10.0005)
        assert len(rt.conn.sent) == 2 and rt.conn.sent[-1][4] == [(NER, INF, 1.001, 0)]


def test_a_quiet_stage_asks_once_a_send_could_provoke_an_earlier_reaction():
    rt = _stage(True, _grant(1.0, 1.048, 10.001, 10.0), _grant(1.1, 1.148, 10.001, 10.0))
    rt.next_event(INF, 1.0)
    rt.stamp_send(D12)  # arrives 1.001; stage 2's ack back reaches it at 1.048
    assert rt.sent_reach == pytest.approx(1.048)
    rt.next_event(INF, 1.1)
    assert len(rt.conn.sent) == 2


def test_without_a_horizon_a_quiet_stage_asks_as_before():
    rt = _stage(True, _grant(1.0, 1.048, 10.001, None), _grant(1.001, 1.049, 10.001, None))
    rt.next_event(INF, 1.0)
    rt.next_event(INF, 1.001)
    assert len(rt.conn.sent) == 2


# --- exactness: a pipeline driven with the switch and without ------------------

SEEDS = range(40)
PICKS = {
    "name order": lambda running, x: running[0],
    "reverse": lambda running, x: running[-1],
    "shuffled": lambda running, x: running[x % len(running)],
}
REACTS = {FE: None, P0: REQ, P1: D01, P2: D12}  # the channel a step reacts to
SENDS = {FE: (REQ,), P0: (D01, META2), P1: (D12, A10, OUT1), P2: (TOK, A21)}
POLL = 0.01


def _lcg(x):
    return (x * 1103515245 + 12345) % (1 << 31)


def _drive(seed, pick, quiet):
    """The frontend sends the head a few requests; the head forwards each down
    the pipeline, each stage forwarding what it is handed, at a priced step,
    and polling every `POLL` otherwise: the head as an essential-free poll,
    each stage as a quiet one (with `quiet`, its floor and its own NERs as
    `LPRuntime` and `pp_send._quiet_polls` make them). Every LP answers its own
    requests below its ceiling as `LPRuntime` does. Returns each LP's grants as
    it sees them, its own included, and the authority."""
    table = _table()
    ca = ClockAuthority(table, timeline=TimelineLog(), ceilings=True)
    ids = table.registry.ids()
    st = {
        i: {"g": 0.0, "pending": 0, "react": False, "k": 0, "ahead": [], "asks": False}
        | {"ceiling": -INF, "wide": -INF, "horizon": None, "reach": INF, "log": [], "steps": []}
        | {"seq": {c.name: 0 for c in table.channels_from(i)}, "x": seed * 7 + len(i.name)}
        for i in ids
    }
    seen = {i: [] for i in ids}
    nreq = 2 + seed % 4

    def cost(s):
        s["x"] = _lcg(s["x"])
        return (0.005, 0.02, 0.3, 0.75)[(s["x"] >> 8) % 4]

    def took(i, g, got):
        s = st[i]
        seen[i].append((g, sorted(got)))
        s["g"] = g
        s["pending"] += sum(1 for c, _, _ in got if c == REACTS[i])

    def decide(i):
        s, g, log = st[i], st[i]["g"], []
        if s["react"]:  # the sends of the step just priced
            s["react"] = False
            for c in SENDS[i]:
                a = g + table.lookahead(c)
                log.append((c, s["seq"][c], a))
                s["seq"][c] += 1
                s["reach"] = min(s["reach"], a + table.distance(table.channel(c).target, i))
        if i == FE:
            if s["k"] < nreq:
                s["k"] += 1
                s["react"] = True
                return TAR, g + cost(s), log, INF, None
            return NER, INF, log, INF, None
        if s["pending"]:
            s["pending"] -= 1
            s["react"] = True
            return TAR, g + cost(s), log, INF, None
        floor = INF if quiet and i != P0 and s["horizon"] is not None else None
        return NER, INF, log, g + POLL, floor

    def own(i, kind, t, t_daemon):
        s = st[i]
        g, first = s["g"], (s["ahead"][0][0] if s["ahead"] else INF)
        if kind == TAR:
            ok = g <= t and (t < s["ceiling"] or (t < s["wide"] and t < s["reach"]))
            return t if ok else None
        to = min(t, t_daemon, first)
        if g <= to < s["ceiling"] and (t < INF or s["ahead"]):
            return to
        if quiet and i in (P1, P2) and s["horizon"] is not None:
            reach = max(s["ceiling"], min(s["wide"], s["reach"]))
            if g <= to < reach and (t < INF or s["ahead"] or to <= s["horizon"]):
                return to
        return None

    running, x = list(ids), seed
    for _ in range(200000):
        x = _lcg(x)
        i = pick(sorted(running), x)
        running.remove(i)
        s = st[i]
        while True:
            kind, t, log, t_daemon, floor = decide(i)
            s["log"] += log
            to = own(i, kind, t, t_daemon)
            if to is None:
                break
            reached = [m for m in s["ahead"] if m[0] <= to]
            s["ahead"] = s["ahead"][len(reached):]
            s["steps"].append((kind, t, to, len(s["log"])))
            took(i, to, [(c, q, a) for a, c, q in reached])
        steps, log = s["steps"], s["log"]
        s["steps"], s["log"], s["reach"] = [], [], INF
        ahead = s["asks"] and kind == NER
        replies = ca.on_request(i, kind, t, log, t_daemon, None, steps, ahead, (), floor)
        for j, g, released in replies:
            sj = st[j]
            pairs = [(c, q, a) for c, r in released.items() for q, a in r]
            reached = [(c, q, a) for a, c, q in sj["ahead"]]
            got = [m for m in pairs if m[2] <= g] + reached
            sj["ahead"] = sorted((a, c, q) for c, q, a in pairs if a > g)
            ceiling = getattr(released, "ceiling", None)
            sj["ceiling"] = -INF if ceiling is None else ceiling
            sj["asks"] |= ceiling is not None
            wide = getattr(released, "wide", None)
            sj["wide"] = -INF if wide is None else wide
            sj["horizon"] = getattr(released, "horizon", None)
            if g == INF:
                seen[j].append((g, sorted(got)))
                continue
            took(j, g, got)
            running.append(j)
        if any(r and r[-1][0] == INF for r in seen.values()):
            return seen, ca
    raise AssertionError(f"seed {seed} did not finish")


def _by_lp(ca):
    return sorted(ca.timeline.records(), key=lambda r: (str(r.lp), r.time_to, r.time_from))


def test_quiet_stages_leave_every_lps_grants_and_the_timeline_as_they_are(monkeypatch):
    asked = answered = 0
    for seed in SEEDS:
        for pick in PICKS.values():
            monkeypatch.delenv("COMPASS_PP_QUIET", raising=False)
            off, off_ca = _drive(seed, pick, False)
            monkeypatch.setenv("COMPASS_PP_QUIET", "1")
            on, on_ca = _drive(seed, pick, True)
            assert on == off, seed
            assert on_ca.grants == off_ca.grants, seed
            assert _by_lp(on_ca) == _by_lp(off_ca), seed
            assert on_ca.final_clocks == off_ca.final_clocks, seed
            for lp in ("engine-pp1", "engine-pp2"):
                asked += off_ca.requests_served[lp]
                answered += on_ca.requests_served[lp]
    # The stages answered most of their idle polls themselves.
    assert answered < asked / 2, (answered, asked)


# --- a long idle tail: every report fits a frame, and the grants are as without the cap ---


class _Wired:
    """An LP's connection to an in-process authority through the wire's frames:
    each request is encoded, its size kept, decoded, served, and its grant to
    this LP encoded and decoded back."""

    def __init__(self, ca, lp):
        self.ca, self.lp, self.sizes, self.steps, self.reply = ca, lp, [], [], None

    def send(self, msg):
        frame = wire.encode(msg)
        self.sizes.append(len(frame) + 4)  # the stream's length header
        kind, t, log, t_daemon, *rest = wire.decode(frame)
        self.steps.append(len(rest[0]) if rest else 0)
        for i, g, released, *_ in self.ca.on_request(self.lp, kind, t, log, t_daemon, None, *rest):
            if i == self.lp:
                _, G, back = wire.decode(wire.encode(("GRANT", g, released)))
                self.reply = (G, back)

    def recv(self):
        reply, self.reply = self.reply, None
        return reply


def _idle_tail(monkeypatch, quiet, cap, until=25.0):
    """The head and stage 2 wait in TAR(30), the frontend idles; stage 1, an
    LPRuntime on the wire, polls a daemon 1 ms ahead until `until`. Returns its
    grants, the connection and the authority."""
    from atom.utils.clock import LPRuntime

    monkeypatch.setenv("COMPASS_PP_QUIET", "1" if quiet else "0")
    monkeypatch.setattr(LPRuntime, "QUIET_STEPS", cap)
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    ca.on_request(FE, NER, INF, [])
    ca.on_request(P0, TAR, 30.0, [])
    ca.on_request(P2, TAR, 30.0, [])
    conn = _Wired(ca, P1)
    rt = LPRuntime(P1, _table(), conn)
    rt.start_run()
    rt.quiet_ok = quiet
    if quiet:
        rt.floor_fn = lambda: INF if rt.horizon is not None else None
    seen = []
    while rt.now < until:
        seen.append(rt.next_event(INF, rt.now + 0.001))
    # One call that asks, as the stage's next one past its ceiling would: it
    # reports every step taken since the last.
    rt.ask_next_event(INF, rt.now + 0.001, rt.asks_ahead)
    seen.append(rt.take_grant())
    return seen, conn, ca


def test_a_long_idle_tail_reports_in_frames_the_stream_takes_with_the_grants_of_no_cap(monkeypatch):
    from atom.compass.clock_transport.stream import LARGEST_FRAME
    from atom.utils.clock import LPRuntime

    cap = LPRuntime.QUIET_STEPS
    off, off_conn, off_ca = _idle_tail(monkeypatch, False, cap)
    on, on_conn, on_ca = _idle_tail(monkeypatch, True, cap)
    small, small_conn, small_ca = _idle_tail(monkeypatch, True, 7)
    free, free_conn, free_ca = _idle_tail(monkeypatch, True, 10**9)
    assert len(off) > 24000
    # The cap is hit, every report frame fits the stream, and each carries
    # at most the cap's steps.
    assert cap == 4096 and max(on_conn.steps) == cap and max(small_conn.steps) == 7
    assert max(on_conn.sizes) <= LARGEST_FRAME and max(small_conn.sizes) <= LARGEST_FRAME
    # Stage 1's every grant, as it and the authority see them, is as without
    # the switch and as with no cap. (Under the switch the head and stage 2,
    # no longer held by stage 1's idle wakes, are granted their TAR(30) already.)
    p1 = [str(r) for r in off_ca.timeline.records() if r.lp == P1]
    for got, ca in ((on, on_ca), (small, small_ca), (free, free_ca)):
        assert got == off
        assert ca.grants["engine-pp1"] == off_ca.grants["engine-pp1"]
        assert [str(r) for r in ca.timeline.records() if r.lp == P1] == p1
        assert [(str(r.lp), r.time_to) for r in ca.timeline.records() if r.lp != P1] in (
            [], [("engine-pp0", 30.0), ("engine-pp2", 30.0)]
        )
    assert len(on_conn.sizes) < len(off_conn.sizes) / 100
    # With no cap the tail goes in one report, a frame a step bigger each step:
    # at this rate the ~217k steps of M3.1's CAL c64 idle tail (#3720, the
    # run this cap answers) are past what the stream takes.
    per_step = (max(free_conn.sizes) - 200) / max(free_conn.steps)
    assert max(free_conn.steps) > 20000 and per_step * 217_000 > LARGEST_FRAME


# --- no pipeline, no quiet stage: the switch is a no-op ----------------------


def test_only_a_pipelines_stages_past_its_head_are_quiet(monkeypatch):
    from atom.compass.clock import prefill_decode_table, single_engine_table
    from atom.compass.clock.authority import quiet_stages

    monkeypatch.setenv("COMPASS_PP_QUIET", "1")
    assert sorted(str(i) for i in quiet_stages(_table().registry.ids())) == ["engine-pp1", "engine-pp2"]
    flat = prefill_decode_table(
        admission_s=5.4e-4, ipc_s=1e-4, stream_s=2e-3, router_s=5e-4, kv_write_req_s=3e-4
    )
    single = single_engine_table(admission_s=5.4e-4, ipc_s=1e-3, stream_s=2e-3)
    assert quiet_stages(flat.registry.ids()) == {} and quiet_stages(single.registry.ids()) == {}
    # A stage's name without its pipeline's head is no pipeline.
    orphan = (LpId("engine-pp1"), LpId("frontend"))
    assert quiet_stages(orphan) == {}
    monkeypatch.setenv("COMPASS_PP_QUIET", "0")
    assert quiet_stages(_table().registry.ids()) == {}


def test_on_a_run_with_no_pipeline_the_switch_changes_no_channel_grant_or_horizon(monkeypatch):
    from atom.compass.clock import prefill_decode_table

    def built(on):
        monkeypatch.setenv("COMPASS_PP_QUIET", "1" if on else "0")
        table = prefill_decode_table(
            admission_s=5.4e-4, ipc_s=1e-4, stream_s=2e-3, router_s=5e-4, kv_write_req_s=3e-4
        )
        ca = ClockAuthority(table, timeline=TimelineLog(), ceilings=True)
        ids = {str(i): i for i in table.registry.ids()}
        replies = ca.on_request(ids["traffic"], TAR, 1.0, [])
        for name in sorted(ids):  # every other LP idles; the engines ask a daemon
            if name != "traffic":
                daemon = 0.5 if name.startswith("engine") else INF
                floor = INF if name == "engine-P" else None
                replies += ca.on_request(ids[name], NER, INF, [], daemon, floor=floor)
        return ca, replies

    off, r_off = built(False)
    on, r_on = built(True)
    assert r_off and not on._quiet
    assert on._covered == off._covered and on._triggers == off._triggers
    assert [(str(i), g, dict(r), r.ceiling, r.wide) for i, g, r in r_on] == [
        (str(i), g, dict(r), r.ceiling, r.wide) for i, g, r in r_off
    ]
    assert all(getattr(r, "horizon", None) is None for _, _, r in r_on)


@pytest.mark.parametrize("name", ["single-deployment", "prefill-decode-1p1d"])
def test_a_synthetic_non_pipeline_deployment_runs_the_same_with_the_switch(monkeypatch, name):
    import dataclasses

    from .harness import SyntheticRun
    from .participants import DESIGN_WORKLOAD

    brief = dataclasses.replace(DESIGN_WORKLOAD, requests=8, decode_steps=3)
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("COMPASS_PP_QUIET", on)
        run = SyntheticRun(name, brief)
        report = run.run()
        assert not run.clock._quiet
        out[on] = (report, run.reply_log, dict(run.clock.grants), run.submitted)
    assert out["1"] == out["0"]


@pytest.mark.parametrize("seed", range(12))
def test_on_generated_non_pipeline_deployments_the_switch_leaves_every_grant(monkeypatch, seed):
    from .test_grant_rule import PICKS as GR_PICKS
    from .test_grant_rule import _by_lp, _drive_below_ceilings

    for pick in GR_PICKS.values():
        monkeypatch.setenv("COMPASS_PP_QUIET", "0")
        off, off_ca, off_ahead = _drive_below_ceilings(seed, pick, True)
        monkeypatch.setenv("COMPASS_PP_QUIET", "1")
        on, on_ca, on_ahead = _drive_below_ceilings(seed, pick, True)
        assert not on_ca._quiet
        assert on == off and on_ca.grants == off_ca.grants and off_ahead == on_ahead
        assert _by_lp(on_ca) == _by_lp(off_ca)
        assert on_ca.requests_served == off_ca.requests_served


@pytest.mark.parametrize("rank, size, quiet", [(0, 1, False), (0, 4, False), (1, 4, True), (3, 4, True)])
def test_a_stage_loop_is_made_quiet_only_past_a_pipelines_head(monkeypatch, rank, size, quiet):
    from types import SimpleNamespace

    from atom.utils import clock

    monkeypatch.setenv("COMPASS_PP_QUIET", "1")
    monkeypatch.setattr(pp_send, "carrier_models", lambda spec: {})
    monkeypatch.setattr(pp_send, "gloo_wake", lambda spec: (0.0, 1.0))
    rt = SimpleNamespace(
        me=LpId(f"engine-P-pp{rank}"), holds_work=None, floor_fn=None, quiet_ok=False,
        horizon=None, calls=0, in_run=False,
    )
    monkeypatch.setattr(clock, "_installed", rt)
    recv = lambda timeout_ms=None: None  # noqa: E731
    engine = SimpleNamespace(
        runner_mgr=SimpleNamespace(call_func=lambda *a, **k: None),
        pp_rank=rank, pp_size=size, pp_transport=SimpleNamespace(recv_metadata=recv),
        has_pending_kv_work=lambda: False,
    )
    pp_send.install(engine, spec=None)
    assert rt.quiet_ok is quiet and (rt.floor_fn is not None) is quiet
    assert (engine.pp_transport.recv_metadata is recv) is (rank == 0)
