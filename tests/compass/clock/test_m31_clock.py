# SPDX-License-Identifier: MIT
"""The clock authority's opt-in rules the M3.1 kit runs, each off by default.

* **Send floor** (``COMPASS_SEND_FLOOR=1`` on a frontend): its floor bounds its
  term into an engine by min(max(N, floor), its earliest unreleased trigger)
  over a covered first hop; a released trigger voids it; a covered send below
  it ends the run; it rides the wire as ``floor``.
* **TAR cut** (``COMPASS_CA_TAR_CUT=1``, the authority's ``tar_cut``): an LP
  waiting in TAR passes nothing on before its target, so the refined LBTS cuts
  the path behind it; never below the distance rules. A TAR answered past the
  cycle term replays while the LP's sends allow.
* **PP_QUIET** (``COMPASS_PP_QUIET=1``, ``pp_quiet``): a downstream pipeline
  stage's empty poll is quiet: its ``+inf`` floor takes it out of its
  neighbours' LBTS, its grants carry the horizon, it answers its own NERs up to
  the wide ceiling and the horizon; driven both ways a pipeline gets the same
  grants and timeline in fewer calls. No pipeline: a no-op.
* **NER_WIDE** (``COMPASS_NER_WIDE=1``, ``ner_wide``): an engine LP with no
  offering channel in answers its own NERs past its ceiling the same way.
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
    prefill_decode_table,
    single_engine_table,
)
from atom.compass.clock.authority import (
    PATH_SLACK_S,
    downstream_stage,
    ner_wide_lps,
    quiet_stages,
)
from atom.compass.clock_transport import wire
from atom.compass.runner import pp_send

from .test_grant_rule import AB, BA, B, _ceilinged, _first_grant

INF = math.inf


def _declared(names, channels, offering=()):
    registry = LpRegistry()
    for lp in names:
        registry.register(LpId(lp))
    table = ChannelTable(registry)
    for name, la in channels.items():
        src, _, rest = name.partition("->")
        table.declare(name, LpId(src), LpId(rest.partition(":")[0]), la, "inline")
    for name in offering:
        table.mark_offering(name)
    return table


def _lbts(ca, lp):
    (row,) = [row for row in ca.lp_table() if row.lp == lp]
    return min(term for _, term in row.row)


# --- the send floor -------------------------------------------------------------

R, F, E = LpId("router"), LpId("frontend"), LpId("engine")
TRIGGER, COVERED = "router->frontend:m", "frontend->engine:m"


def _loop_table():
    """A router whose messages trigger a frontend, which feeds its engine."""
    return _declared(
        ("engine", "frontend", "router"),
        {TRIGGER: 3.0, COVERED: 0.1, "engine->frontend:m": 0.1, "frontend->router:m": 0.01},
    )


def _started(floor, engine_at=7.0):
    ca = ClockAuthority(_loop_table())
    assert ca.on_request(R, TAR, 100.0, []) == []
    assert ca.on_request(E, TAR, engine_at, []) == []
    return ca, ca.on_request(F, TAR, 5.0, [], floor=floor)


def test_a_floor_lets_the_engine_past_its_frontends_clock_up_to_its_other_paths():
    ca, replies = _started(None)
    assert [(str(i), g) for i, g, _ in replies] == [("frontend", 5.0)]
    assert _lbts(ca, E) == pytest.approx(5.1)
    ca, replies = _started(8.0)
    assert [(str(i), g) for i, g, _ in replies] == [("frontend", 5.0), ("engine", 7.0)]
    assert _lbts(ca, E) == pytest.approx(8.1)
    # The path through the router still bounds a floored frontend.
    assert _lbts(_started(50.0)[0], E) == pytest.approx(5.0 + 0.01 + 3.0 + 0.1)


def test_a_pending_trigger_bounds_the_floor_its_release_voids_it_and_a_send_below_ends_the_run():
    ca = ClockAuthority(_loop_table())
    ca.on_request(R, TAR, 4.0, [])
    ca.on_request(E, TAR, 7.5, [])
    ca.on_request(F, TAR, 5.0, [], floor=20.0)
    ca.on_request(R, TAR, 100.0, [(TRIGGER, 0, 7.0)])
    assert _lbts(ca, E) == pytest.approx(7.0 + 0.1)
    replies = ca.on_request(F, NER, 9.0, [], floor=20.0)
    assert any(i == F and TRIGGER in released for i, _, released in replies)
    ca.on_request(F, TAR, 9.5, [(COVERED, 0, 7.0 + 0.1)])  # after the release: no breach
    ca, _ = _started(8.0, engine_at=5.05)
    with pytest.raises(ClockAbort, match="below frontend's send floor 8.0"):
        ca.on_request(F, TAR, 6.0, [(COVERED, 0, 5.5 + 0.1)])


def test_the_floor_rides_the_wire_and_its_absence_changes_nothing():
    plain = wire._request_out(TAR, 1.0, [], math.inf)
    assert "floor" not in plain
    body = wire._request_out(TAR, 1.0, [], math.inf, floor=2.5)
    assert wire._request_in(body)[-1] == 2.5
    assert wire._request_in(body)[:4] == wire._request_in(plain)[:4]


# --- the TAR cut: the refined LBTS ----------------------------------------------


@pytest.mark.parametrize(
    "middle, cut, offering, granted",
    [
        (TAR, True, False, True),  # b sends at 10 at the earliest, whatever reaches it
        (NER, True, False, False),  # b may send the instant a's message lands
        (TAR, False, False, False),  # off: the distance rule alone
        (TAR, True, True, False),  # an offering channel passes on at its arrival
    ],
)
def test_a_tar_lp_in_the_middle_cuts_the_path_behind_it(middle, cut, offering, granted):
    table = _declared("abc", {"a->b:m": 0.1, "b->c:m": 0.1}, ["a->b:m"] if offering else [])
    ca = ClockAuthority(table, tar_cut=cut)
    assert ca.on_request(LpId("c"), TAR, 5.0, []) == []
    got = [(str(i), g) for i, g, _ in ca.on_request(LpId("b"), middle, 10.0, [])]
    assert (("c", 5.0) in got) is granted


def test_the_refined_lbts_is_never_below_the_distance_rules():
    ca = ClockAuthority(_loop_table(), tar_cut=True)
    ca.on_request(R, TAR, 4.0, [])
    ca.on_request(E, TAR, 7.5, [])
    ca.on_request(F, TAR, 5.0, [], floor=20.0)
    eit = ca._refined_eit()
    for i in (R, F, E):
        assert eit[ca._index[i]] >= ca._lbts(i) - 1e-12


STORE = {
    f"{s}->{d}:{k}": 0.1
    for e in ("engine-P0", "engine-P1")
    for s, d, k in (
        (e, "mooncake_store", "lookup#dp0"),
        ("mooncake_store", e, "lookup#dp0"),
        (e, "mooncake_store", "transfer#dp0"),
    )
}


@pytest.mark.parametrize("cut", [True, False])
def test_the_store_answers_an_engine_on_its_own_calls_alone(cut):
    p0, p1, s = LpId("engine-P0"), LpId("engine-P1"), LpId("mooncake_store")
    ca = ClockAuthority(_declared(("engine-P0", "engine-P1", "mooncake_store"), STORE), tar_cut=cut)
    assert ca.on_request(s, NER, INF, []) == []
    # engine-P1 runs at 0: its call's reply comes back to it alone.
    got = [(str(i), g) for i, g, _ in ca.on_request(p0, TAR, 5.0, [])]
    assert (("engine-P0", 5.0) in got) is cut
    if cut:  # engine-P0's own call bounds it: the reply can come at 1.1
        ca = ClockAuthority(_declared(("engine-P0", "engine-P1", "mooncake_store"), STORE), tar_cut=True)
        ca.on_request(s, NER, INF, [])
        ca.on_request(p1, TAR, 9.0, [])
        ca.on_request(p0, TAR, 5.0, [("engine-P0->mooncake_store:lookup#dp0", 0, 1.0)])
        assert ca._refined_eit()[ca._index[p0]] == pytest.approx(1.1)


def test_a_tar_steps_on_its_own_past_the_cycle_while_its_sends_allow():
    """b's ceiling is its cycle, 1.25; under the cut its grant's wide is
    LBTS(b), 1.5: a TAR to 1.4 with no send since is b's own step; after a send
    whose reaction reaches b at 1.25, the bound is 1.25 again."""
    ca = _ceilinged(ceilings=True, tar_cut=True)
    ((_, _, released),) = _first_grant(ca, 1.0, [(AB, 0, 0.5)])
    assert (released.ceiling, released.wide) == (1.25 - PATH_SLACK_S, 1.5 - PATH_SLACK_S)
    ca.on_request(B, NER, INF, [], steps=[(TAR, 1.4, 1.4, 0)])
    assert ca._now[B] == 1.4 and ca.grants["b"] == 2
    for log, to, ok in (([(BA, 0, 0.75)], 1.2, True), ([(BA, 0, 0.75)], 1.3, False), ([], 1.5, False)):
        ca = _ceilinged(ceilings=True, tar_cut=True)
        _first_grant(ca, 1.0, [(AB, 0, 0.5)])
        if ok:
            ca.on_request(B, NER, INF, log, steps=[(TAR, to, to, len(log))])
            assert ca._now[B] == to
            continue
        with pytest.raises(ClockAbort, match="below its ceiling 1.25," if log else "below its ceiling 1.4999"):
            ca.on_request(B, NER, INF, log, steps=[(TAR, to, to, len(log))])


# --- PP_QUIET ---------------------------------------------------------------------

FE, P0, P1, P2 = (LpId(n) for n in ("frontend", "engine-pp0", "engine-pp1", "engine-pp2"))
REQ = "frontend->engine-pp0:req"
D01, D12 = "engine-pp0->engine-pp1:data", "engine-pp1->engine-pp2:data"
A10, A21 = "engine-pp1->engine-pp0:ack", "engine-pp2->engine-pp1:ack"
OUT1 = "engine-pp1->frontend:out"
PIPE = {REQ: 0.05, D01: 0.001, D12: 0.001, "engine-pp0->engine-pp2:meta": 0.06}
PIPE |= {A10: 0.047, A21: 0.047, "engine-pp2->engine-pp0:tok": 0.06, OUT1: 0.06}


def _pipe():
    return _declared(("frontend", "engine-pp0", "engine-pp1", "engine-pp2"), PIPE)


def _quiet(on=True):
    """The TAR cut on either way, as the M3.1 kit runs: the switch stands on its wide."""
    return ClockAuthority(_pipe(), timeline=TimelineLog(), ceilings=True, pp_quiet=on, tar_cut=True)


def _idle_stages(on):
    """The head waits in TAR(10); stage 2, then stage 1, poll a daemon 1.0
    ahead, with the quiet floor when `on`; the frontend idles."""
    ca = _quiet(on)
    assert ca.on_request(FE, NER, INF, []) == []
    assert ca.on_request(P0, TAR, 10.0, []) == []
    floor = INF if on else None
    assert ca.on_request(P2, NER, INF, [], 1.0, floor=floor) == []
    return ca, ca.on_request(P1, NER, INF, [], 1.0, floor=floor)


def test_only_a_pipelines_stages_past_its_head_are_quiet():
    assert downstream_stage("engine-P-pp1") and downstream_stage("engine-P1-pp3")
    assert not downstream_stage("engine-P-pp0") and not downstream_stage("engine-D")
    ids = _pipe().registry.ids()
    assert sorted(str(i) for i in quiet_stages(ids, True)) == ["engine-pp1", "engine-pp2"]
    assert quiet_stages(ids, False) == {} and quiet_stages((P1, FE), True) == {}
    flat = prefill_decode_table(
        admission_s=5.4e-4, ipc_s=1e-4, stream_s=2e-3, router_s=5e-4, kv_write_req_s=3e-4
    )
    single = single_engine_table(admission_s=5.4e-4, ipc_s=1e-3, stream_s=2e-3)
    assert quiet_stages(flat.registry.ids(), True) == quiet_stages(single.registry.ids(), True) == {}


def test_a_quiet_pipeline_without_the_tar_cut_is_refused():
    with pytest.raises(ValueError, match="COMPASS_CA_TAR_CUT=1"):
        ClockAuthority(_pipe(), timeline=TimelineLog(), ceilings=True, pp_quiet=True)


def test_a_quiet_stage_leaves_its_neighbours_lbts():
    ca, replies = _idle_stages(False)
    (p1,) = [r for i, g, r in replies if i == P1]
    assert p1.wide == pytest.approx(1.047) and p1.horizon is None  # stage 2's wake
    ca, replies = _idle_stages(True)
    got = {i: (g, r) for i, g, r in replies}
    g1, p1 = got[P1]
    # Stage 2 is out: stage 1's wide ceiling is the head's TAR plus the data hop.
    assert g1 == 1.0 and p1.wide == pytest.approx(10.001) and p1.horizon == 10.0
    assert p1.ceiling == pytest.approx(1.0 + 0.001 + 0.047)  # the cycle term stays
    assert got[P2][0] == 1.0 and got[P2][1].wide == pytest.approx(10.002)
    assert set(ca._covered[P1]) == {D12, A10, OUT1} and set(ca._triggers[P1]) == {D01, A21}


def test_a_send_under_the_quiet_floor_ends_the_run():
    ca, _ = _idle_stages(True)
    with pytest.raises(ClockAbort, match="below engine-pp1's send floor inf"):
        ca.on_request(P1, NER, INF, [(D12, 0, 1.0 + 0.001)], 2.0, floor=INF)


def test_own_ners_replay_up_to_the_wide_ceiling_and_the_horizon_and_no_further():
    ca, _ = _idle_stages(True)
    steps = [(NER, INF, 1.0 + k / 10, 0) for k in range(1, 10)]  # 1.1 .. 1.9
    ca.on_request(P1, NER, INF, [], 2.0, steps=steps, ahead=True, floor=INF)
    to = [r.time_to for r in ca.timeline.records() if r.lp == P1]
    assert to[-10:] == pytest.approx([1.0 + k / 10 for k in range(1, 11)])
    for step, why in (((NER, INF, 10.5, 0), "below its ceiling"), ((NER, 1.2, 1.3, 0), "by the horizon")):
        ca, _ = _idle_stages(True)
        with pytest.raises(ClockAbort, match=why):
            ca.on_request(P1, NER, INF, [], 11.0, steps=[step], floor=INF)


def test_the_horizon_rides_the_wire_and_its_absence_changes_nothing():
    plain = Released({"x": [(0, 1.0)]})
    plain.ceiling, plain.wide = 2.0, 3.0
    body = wire._grant_out(None, 1.5, plain)
    assert "horizon" not in body and wire._grant_in(body)[2].horizon is None
    plain.horizon = 7.25
    _, _, back = wire._grant_in(wire._grant_out(None, 1.5, plain))
    assert back.horizon == 7.25 and back == plain


def test_a_stop_s_mark_rides_both_frames_and_a_grant_without_it_frames_as_before():
    plain = Released({"x": [(0, 1.0)]})
    plain.ceiling = 2.0
    assert "stopped" not in wire._grant_out(None, INF, plain)
    assert wire._grant_packed(None, INF, plain) == (wire.GRANT, INF, dict(plain), 2.0)
    assert wire._grant_in(wire._grant_out(None, INF, plain))[2].stopped is False
    stop = Released({"x": [(0, 1.0)]})
    stop.stopped = True
    json_back = wire._grant_in(wire._grant_out(None, INF, stop))[2]
    binary_back = wire._unpacked(wire._grant_packed(None, INF, stop))[2]
    for back in (json_back, binary_back):
        assert back.stopped is True and back == stop
    with pytest.raises(TypeError, match="a grant is"):
        wire._unpacked((wire.GRANT, INF, {}, None, {"stopped": 1}))


def test_a_stage_states_the_floor_only_in_an_empty_bounded_poll_once_a_grant_carried_the_horizon():
    rt = type("Rt", (), {})()
    rt.work, rt.horizon, rt.floor_fn, rt.quiet_ok, rt.calls = False, 5.0, None, False, 0
    rt.holds_work = lambda: rt.work
    floors = []

    def recv_metadata(timeout_ms=None):
        if timeout_ms:  # WrappedSocket.poll asks holds_work, then the NER
            rt.holds_work()
        floors.append(rt.floor_fn())

    polled = pp_send._quiet_polls(rt, recv_metadata)
    assert rt.quiet_ok is True
    polled(timeout_ms=1)
    rt.work = True
    polled(timeout_ms=1)  # holding work: an essential poll, no floor
    rt.work = False
    polled(timeout_ms=0)  # a zero poll asks nothing
    rt.horizon = None
    polled(timeout_ms=1)  # no horizon yet: the authority may not honour it
    assert floors == [INF, None, None, None]


class _Conn:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return self.replies.pop(0)


def _grant(g, ceiling, wide, horizon, names=(D01, A21)):
    r = Released({n: [] for n in names})
    r.ceiling, r.wide, r.horizon = ceiling, wide, horizon
    return (g, r)


@pytest.mark.parametrize("quiet", [False, True])
def test_a_quiet_stage_answers_its_daemon_ner_below_the_wide_ceiling_and_the_horizon(quiet):
    from atom.utils.clock import LPRuntime

    horizon = 10.0 if quiet else None
    rt = LPRuntime(P1, _pipe(), _Conn(_grant(1.0, 1.048, 10.001, horizon), _grant(1.001, 1.049, 10.001, horizon)))
    rt.start_run()
    rt.quiet_ok = quiet
    assert rt.next_event(INF, 1.0) == 1.0
    assert rt.next_event(INF, 1.001) == 1.001
    assert len(rt.conn.sent) == (1 if quiet else 2)


SEEDS = range(12)
PICKS = (
    lambda running, x: running[0],
    lambda running, x: running[-1],
    lambda running, x: running[x % len(running)],
)
REACTS = {FE: None, P0: REQ, P1: D01, P2: D12}  # the channel a step reacts to
SENDS = {FE: (REQ,), P0: (D01, "engine-pp0->engine-pp2:meta"), P1: (D12, A10, OUT1)}
SENDS[P2] = ("engine-pp2->engine-pp0:tok", A21)


def _lcg(x):
    return (x * 1103515245 + 12345) % (1 << 31)


def _drive(seed, pick, quiet):
    """The frontend sends the head a few requests; each stage forwards what it
    is handed at a priced step and polls every 10 ms otherwise, each later
    stage as a quiet one when `quiet` (its floor and own NERs as `LPRuntime`
    and `pp_send._quiet_polls` make them). Every LP answers its own requests
    below its ceiling as `LPRuntime` does. Returns each LP's grants as it sees
    them and the authority."""
    table, ca = _pipe(), _quiet(quiet)
    ids = table.registry.ids()
    st = {
        i: {"g": 0.0, "pending": 0, "react": False, "k": 0, "ahead": [], "asks": False}
        | {"ceiling": -INF, "wide": -INF, "horizon": None, "reach": INF, "log": [], "steps": []}
        | {"seq": {c.name: 0 for c in table.channels_from(i)}, "x": seed * 7 + len(i.name)}
        for i in ids
    }
    seen = {i: [] for i in ids}

    def took(i, g, got):
        seen[i].append((g, sorted(got)))
        st[i]["g"] = g
        st[i]["pending"] += sum(1 for c, _, _ in got if c == REACTS[i])

    def decide(i):
        s, g, log = st[i], st[i]["g"], []
        if s["react"]:  # the sends of the step just priced
            s["react"] = False
            for c in SENDS[i]:
                a = g + table.lookahead(c)
                log.append((c, s["seq"][c], a))
                s["seq"][c] += 1
                s["reach"] = min(s["reach"], a + table.distance(table.channel(c).target, i))
        if (i == FE and s["k"] < 2 + seed % 4) or (i != FE and s["pending"]):
            s["k"] += i == FE
            s["pending"] -= i != FE
            s["react"], s["x"] = True, _lcg(s["x"])
            return TAR, g + (0.005, 0.02, 0.3, 0.75)[(s["x"] >> 8) % 4], log, INF, None
        if i == FE:
            return NER, INF, log, INF, None
        return NER, INF, log, g + 0.01, INF if quiet and i != P0 and s["horizon"] is not None else None

    def own(i, kind, t, t_daemon):
        s = st[i]
        g, first = s["g"], (s["ahead"][0][0] if s["ahead"] else INF)
        if kind == TAR:
            return t if g <= t and (t < s["ceiling"] or (t < s["wide"] and t < s["reach"])) else None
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
        while (to := own(i, *(d := decide(i))[:2], d[3])) is not None or d[2]:
            s["log"] += d[2]
            if to is None:
                break
            reached = [m for m in s["ahead"] if m[0] <= to]
            s["ahead"] = s["ahead"][len(reached):]
            s["steps"].append((d[0], d[1], to, len(s["log"])))
            took(i, to, [(c, q, a) for a, c, q in reached])
        kind, t, _, t_daemon, floor = d
        steps, log = s["steps"], s["log"]
        s["steps"], s["log"], s["reach"] = [], [], INF
        for j, g, released in ca.on_request(i, kind, t, log, t_daemon, None, steps, s["asks"] and kind == NER, (), floor=floor):
            sj = st[j]
            pairs = [(c, q, a) for c, r in released.items() for q, a in r]
            got = [m for m in pairs if m[2] <= g] + [(c, q, a) for a, c, q in sj["ahead"]]
            sj["ahead"] = sorted((a, c, q) for c, q, a in pairs if a > g)
            ceiling, wide = getattr(released, "ceiling", None), getattr(released, "wide", None)
            sj["ceiling"] = -INF if ceiling is None else ceiling
            sj["asks"] |= ceiling is not None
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


def test_quiet_stages_leave_every_lps_grants_and_the_timeline_as_they_are():
    asked = answered = 0
    for seed in SEEDS:
        for pick in PICKS:
            off, off_ca = _drive(seed, pick, False)
            on, on_ca = _drive(seed, pick, True)
            assert on == off, seed
            assert on_ca.grants == off_ca.grants, seed
            assert _by_lp(on_ca) == _by_lp(off_ca), seed
            assert on_ca.final_clocks == off_ca.final_clocks, seed
            for lp in ("engine-pp1", "engine-pp2"):
                asked += off_ca.requests_served[lp]
                answered += on_ca.requests_served[lp]
    assert answered < asked / 2, (answered, asked)  # most idle polls answered by the stages


def test_a_long_idle_tail_reports_in_frames_the_stream_takes():
    """Stage 1, an LPRuntime on the wire, polls a daemon 1 ms ahead for 25 s
    while the head and stage 2 wait in TAR(30): under the switch each report
    holds at most `QUIET_STEPS` steps and fits a frame, and stage 1's grants and
    timeline are as without the switch."""
    from atom.compass.clock_transport.stream import LARGEST_FRAME
    from atom.utils.clock import LPRuntime

    class Wired:
        def __init__(self, ca):
            self.ca, self.sizes, self.steps, self.reply = ca, [], [], None

        def send(self, msg):
            frame = wire.encode(msg)
            self.sizes.append(len(frame) + 4)  # the stream's length header
            kind, t, log, t_daemon, *rest = wire.decode(frame)
            self.steps.append(len(rest[0]) if rest else 0)
            for i, g, released, *_ in self.ca.on_request(P1, kind, t, log, t_daemon, None, *rest):
                if i == P1:
                    self.reply = wire.decode(wire.encode(("GRANT", g, released)))[1:]

        def recv(self):
            reply, self.reply = self.reply, None
            return reply

    def tail(quiet):
        ca = _quiet(quiet)
        ca.on_request(FE, NER, INF, [])
        ca.on_request(P0, TAR, 30.0, [])
        ca.on_request(P2, TAR, 30.0, [])
        conn = Wired(ca)
        rt = LPRuntime(P1, _pipe(), conn)
        rt.start_run()
        rt.quiet_ok = quiet
        if quiet:
            rt.floor_fn = lambda: INF if rt.horizon is not None else None
        seen = []
        while rt.now < 25.0:
            seen.append(rt.next_event(INF, rt.now + 0.001))
        rt.ask_next_event(INF, rt.now + 0.001, rt.asks_ahead)  # reports every step since
        seen.append(rt.take_grant())
        return seen, conn, [str(r) for r in ca.timeline.records() if r.lp == P1]

    off, off_conn, off_p1 = tail(False)
    on, on_conn, on_p1 = tail(True)
    assert len(off) > 24000 and on == off and on_p1 == off_p1
    assert max(on_conn.steps) == LPRuntime.QUIET_STEPS == 4096
    assert max(on_conn.sizes) <= LARGEST_FRAME
    assert len(on_conn.sizes) < len(off_conn.sizes) / 100


@pytest.mark.parametrize("rank, size, quiet", [(0, 1, False), (0, 4, False), (1, 4, True)])
def test_a_stage_loop_is_made_quiet_only_past_a_pipelines_head(monkeypatch, rank, size, quiet):
    from types import SimpleNamespace

    from atom.compass.clock.authority import PP_QUIET
    from atom.utils import clock

    monkeypatch.setenv(PP_QUIET, "1")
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


# --- NER_WIDE ---------------------------------------------------------------------

EP, ED = LpId("engine-P"), LpId("engine-D")
KV = "engine-P->engine-D:kv"
PD = {"frontend->engine-P:request#dp0": 0.05, KV: 3e-4, "engine-D->engine-P:ack": 3e-4}
PD["engine-D->frontend:out"] = 0.06


def _pd():
    return _declared(("frontend", "engine-P", "engine-D"), PD, ["frontend->engine-P:request#dp0"])


def test_only_engines_with_no_offering_channel_in_answer_their_ners_past_the_ceiling():
    table = _pd()
    assert list(ner_wide_lps(table, table.registry.ids(), True)) == [ED]
    assert ner_wide_lps(table, table.registry.ids(), False) == {}
    with pytest.raises(ValueError, match="COMPASS_CA_TAR_CUT=1"):
        ClockAuthority(table, ceilings=True, ner_wide=True)


def _decode_waits(on):
    """The prefill engine prices a step to 5.0 and the frontend's TAR reaches
    10.0; decode asks an essential NER to 1.0 and is granted it."""
    ca = ClockAuthority(_pd(), timeline=TimelineLog(), ceilings=True, ner_wide=on, tar_cut=on)
    assert ca.on_request(FE, TAR, 10.0, []) == []
    assert ca.on_request(EP, TAR, 5.0, []) == []
    (r,) = [r for i, g, r in ca.on_request(ED, NER, 1.0, []) if i == ED]
    return ca, r


@pytest.mark.parametrize("on", [False, True])
def test_a_wide_engines_own_ner_replays_past_the_ceiling_below_the_wide_ceiling(on):
    ca, r = _decode_waits(on)
    # decode's cycle is 0.6 ms; its LBTS is the prefill engine's end plus the hop
    assert r.ceiling == pytest.approx(1.0006) and r.horizon == (10.0 if on else None)
    steps = [(NER, 1.001 + k / 1000, 1.001 + k / 1000, 0) for k in range(1000)]  # to 2.0
    if on:
        assert r.wide == pytest.approx(5.0003)
        ca.on_request(ED, NER, 3.0, [], steps=steps)
        to = [x.time_to for x in ca.timeline.records() if x.lp == ED]
        assert to[1:1001] == pytest.approx([1.001 + k / 1000 for k in range(1000)])
        for step, why in (((NER, 5.5, 5.5, 0), "below its ceiling 5.000"), ((NER, INF, 10.5, 0), "by the horizon 10.0")):
            with pytest.raises(ClockAbort, match=why):
                _decode_waits(True)[0].on_request(ED, NER, 11.0, [], steps=[step])
    else:
        with pytest.raises(ClockAbort, match="below its ceiling 1.000"):
            ca.on_request(ED, NER, 3.0, [], steps=steps)


def test_the_lp_takes_the_wider_rule_only_from_a_grant_with_the_horizon():
    from atom.utils.clock import LPRuntime

    for horizon, calls in ((None, 3), (10.0, 1)):
        grants = [_grant(g, g + 6e-4, 5.0003, horizon, (KV,)) for g in (1.0, 1.001, 1.002)]
        rt = LPRuntime(ED, _pd(), _Conn(*grants))
        rt.start_run()
        for t in (1.0, 1.001, 1.002):  # essential NERs, as a decode engine's KV drain
            assert rt.next_event(t) == t
        assert len(rt.conn.sent) == calls


def test_the_router_cause_is_refused_without_the_tar_cut():
    refused = r"COMPASS_CA_ROUTER_CAUSE=1 is refused without COMPASS_CA_TAR_CUT=1"
    with pytest.raises(ValueError, match=refused):
        ClockAuthority(_loop_table(), router_cause=True)
    ClockAuthority(_loop_table(), router_cause=True, tar_cut=True)
