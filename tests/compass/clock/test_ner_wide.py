# SPDX-License-Identifier: MIT
"""``COMPASS_NER_WIDE=1``: an engine LP with no offering channel into it answers
its own NERs past its ceiling, up to the ceiling less the cycle term while its
sends allow, and a daemon deadline only at or below the horizon its grant
carried (`ner_wide_lps`, `ClockAuthority._replay`, `LPRuntime.next_event`).

* **Who.** Engine LPs with no offering channel in: a decode engine, a
  pipeline's later stages; never a frontend, never an engine an offering
  channel feeds. Unset, none.
* **Replay.** The authority accepts such an LP's own NER past the ceiling below
  the wide ceiling and the horizon, and nothing past them; unset, as before.
* **Exactness.** A prefill-decode deployment whose decode engine polls its KV at
  a 1 ms cadence, driven under many request orders with the switch and without,
  gives every LP the same grants and the authority the same timeline, in fewer
  calls.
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
from atom.compass.clock.authority import ner_wide_lps

INF = math.inf
FE, EP, ED = LpId("frontend"), LpId("engine-P"), LpId("engine-D")
REQ = "frontend->engine-P:request#dp0"  # offering, as a prefill head's
KV = "engine-P->engine-D:kv"
ACK = "engine-D->engine-P:ack"
OUT = "engine-D->frontend:out"
LA = {REQ: 0.05, KV: 3e-4, ACK: 3e-4, OUT: 0.06}


def _table():
    registry = LpRegistry()
    for lp in (FE, EP, ED):
        registry.register(lp)
    table = ChannelTable(registry)
    for name, la in LA.items():
        src, _, rest = name.partition("->")
        table.declare(name, LpId(src), LpId(rest.partition(":")[0]), la, "inline")
    table.mark_offering(REQ)
    return table


def test_only_engines_with_no_offering_channel_in_answer_their_ners_past_the_ceiling(monkeypatch):
    table = _table()
    monkeypatch.setenv("COMPASS_NER_WIDE", "1")
    assert list(ner_wide_lps(table, table.registry.ids())) == [ED]
    monkeypatch.setenv("COMPASS_NER_WIDE", "0")
    assert ner_wide_lps(table, table.registry.ids()) == {}
    monkeypatch.delenv("COMPASS_NER_WIDE")
    assert ner_wide_lps(table, table.registry.ids()) == {}


def _decode_waits(monkeypatch, on):
    """The frontend idles, the prefill engine prices a step to 5.0 and the
    clock reaches 10.0 elsewhere (the frontend's TAR); decode asks an
    essential NER to 1.0 and is granted it."""
    monkeypatch.setenv("COMPASS_NER_WIDE", "1" if on else "0")
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    assert ca.on_request(FE, TAR, 10.0, []) == []
    assert ca.on_request(EP, TAR, 5.0, []) == []
    (r,) = [r for i, g, r in ca.on_request(ED, NER, 1.0, []) if i == ED]
    return ca, r


@pytest.mark.parametrize("on", [False, True])
def test_a_wide_engines_own_ner_replays_past_the_ceiling_below_the_wide_ceiling(monkeypatch, on):
    ca, r = _decode_waits(monkeypatch, on)
    # Decode's cycle (decode -> prefill -> decode) is 0.6 ms; its LBTS is the
    # prefill engine's step end plus the hop, 5.0003.
    assert r.ceiling == pytest.approx(1.0006) and r.wide == pytest.approx(5.0003)
    assert r.horizon == (10.0 if on else None)
    steps = [(NER, 1.001 + k / 1000, 1.001 + k / 1000, 0) for k in range(1000)]  # to 2.0
    if on:
        ca.on_request(ED, NER, 3.0, [], steps=steps)
        to = [x.time_to for x in ca.timeline.records() if x.lp == ED]
        assert to[1:1001] == pytest.approx([1.001 + k / 1000 for k in range(1000)])
    else:
        with pytest.raises(ClockAbort, match="below its ceiling 1.000"):
            ca.on_request(ED, NER, 3.0, [], steps=steps)


@pytest.mark.parametrize(
    "step, why",
    [
        ((NER, 5.5, 5.5, 0), "below its ceiling 5.000"),  # past the wide ceiling
        ((NER, INF, 10.5, 0), "by the horizon 10.0"),  # a daemon past the horizon
    ],
)
def test_a_wide_engines_own_ner_past_the_wide_ceiling_or_the_horizon_aborts(monkeypatch, step, why):
    ca, _ = _decode_waits(monkeypatch, True)
    with pytest.raises(ClockAbort, match=why):
        ca.on_request(ED, NER, 11.0, [], steps=[step])


def test_an_engine_with_an_offering_channel_in_is_handed_no_horizon(monkeypatch):
    monkeypatch.setenv("COMPASS_NER_WIDE", "1")
    ca = ClockAuthority(_table(), timeline=TimelineLog(), ceilings=True)
    ca.on_request(FE, TAR, 10.0, [])
    ca.on_request(ED, TAR, 9.0, [])
    replies = ca.on_request(EP, NER, 2.0, [])
    (r,) = [r for i, g, r in replies if i == EP]
    assert r.ceiling is not None and r.horizon is None and r.wide is None


def test_the_lp_takes_the_wider_rule_only_from_a_grant_with_the_horizon():
    from atom.utils.clock import LPRuntime

    class Conn:
        def __init__(self, *replies):
            self.replies, self.sent = list(replies), []

        def send(self, msg):
            self.sent.append(msg)

        def recv(self):
            return self.replies.pop(0)

    def grant(g, horizon):
        r = Released({KV: []})
        r.ceiling, r.wide, r.horizon = g + 6e-4, 5.0003, horizon
        return (g, r)

    for horizon, calls in ((None, 3), (10.0, 1)):
        rt = LPRuntime(ED, _table(), Conn(grant(1.0, horizon), grant(1.001, horizon), grant(1.002, horizon)))
        rt.start_run()
        for t in (1.0, 1.001, 1.002):  # essential NERs, as a decode engine's KV drain
            assert rt.next_event(t) == t
        assert len(rt.conn.sent) == calls


# --- exactness: a decode engine draining its KV, with the switch and without ---

SEEDS = range(40)
PICKS = {
    "name order": lambda running, x: running[0],
    "reverse": lambda running, x: running[-1],
    "shuffled": lambda running, x: running[x % len(running)],
}
POLL, DAEMON, DRAIN = 1e-3, 0.5, 5


def _lcg(x):
    return (x * 1103515245 + 12345) % (1 << 31)


def _drive(seed, pick, cap=4096):
    """The frontend sends the prefill engine a few requests; the prefill engine
    prices each and sends decode its KV; decode drains it at a 1 ms essential
    cadence (`DRAIN` polls), prices a step, acks the prefill engine and answers
    the frontend, and otherwise idles on a daemon deadline. Every LP answers
    its own requests as `LPRuntime` does, the wider NER rule from a grant that
    carries the horizon. Returns each LP's grants as it sees them, its own
    included, and the authority."""
    table = _table()
    ca = ClockAuthority(table, timeline=TimelineLog(), ceilings=True)
    ids = table.registry.ids()
    offering_in = {i: any(table.offering(c.name) for c in table.channels_into(i)) for i in ids}
    st = {
        i: {"g": 0.0, "pending": 0, "react": False, "k": 0, "drain": 0, "ahead": [], "asks": False}
        | {"ceiling": -INF, "wide": -INF, "horizon": None, "reach": INF, "log": [], "steps": []}
        | {"seq": {c.name: 0 for c in table.channels_from(i)}, "x": seed * 13 + len(i.name)}
        for i in ids
    }
    seen = {i: [] for i in ids}
    nreq = 2 + seed % 4
    reacts = {EP: REQ, ED: KV, FE: None}
    sends = {FE: (REQ,), EP: (KV,), ED: (ACK, OUT)}

    def cost(s):
        s["x"] = _lcg(s["x"])
        return (0.002, 0.01, 0.05, 0.2)[(s["x"] >> 8) % 4]

    def took(i, g, got):
        s = st[i]
        seen[i].append((g, sorted(got)))
        s["g"] = g
        n = sum(1 for c, _, _ in got if c == reacts[i])
        s["pending"] += n
        if i == ED and n:
            s["drain"] = DRAIN

    def decide(i):
        s, g, log = st[i], st[i]["g"], []
        if s["react"]:
            s["react"] = False
            for c in sends[i]:
                a = g + table.lookahead(c)
                log.append((c, s["seq"][c], a))
                s["seq"][c] += 1
                s["reach"] = min(s["reach"], a + table.distance(table.channel(c).target, i))
        if i == FE:
            if s["k"] < nreq:
                s["k"] += 1
                s["react"] = True
                return TAR, g + cost(s), log, INF
            return NER, INF, log, INF
        if i == ED and s["drain"]:
            s["drain"] -= 1
            return NER, g + POLL, log, INF  # an essential KV-drain poll
        if s["pending"]:
            s["pending"] -= 1
            s["react"] = True
            return TAR, g + cost(s), log, INF
        return NER, INF, log, g + DAEMON

    def own(i, kind, t, t_daemon):
        s = st[i]
        g, first = s["g"], (s["ahead"][0][0] if s["ahead"] else INF)
        if kind == TAR:
            ok = g <= t and (t < s["ceiling"] or (t < s["wide"] and t < s["reach"]))
            return t if ok else None
        to = min(t, t_daemon, first)
        if g <= to < s["ceiling"] and (t < INF or s["ahead"]):
            return to
        if s["horizon"] is not None and len(s["steps"]) < cap:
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
            kind, t, log, t_daemon = decide(i)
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
        for j, g, released in ca.on_request(i, kind, t, log, t_daemon, None, steps, ahead):
            sj = st[j]
            pairs = [(c, q, a) for c, r in released.items() for q, a in r]
            reached = [(c, q, a) for a, c, q in sj["ahead"]]
            got = [m for m in pairs if m[2] <= g] + reached
            sj["ahead"] = sorted((a, c, q) for c, q, a in pairs if a > g)
            ceiling = getattr(released, "ceiling", None)
            sj["ceiling"] = -INF if ceiling is None else ceiling
            sj["asks"] |= ceiling is not None
            wide = getattr(released, "wide", None)
            sj["wide"] = -INF if wide is None or offering_in[j] else wide
            sj["horizon"] = None if offering_in[j] else getattr(released, "horizon", None)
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


def test_a_draining_decode_engine_keeps_every_grant_with_the_switch(monkeypatch):
    asked = answered = 0
    for seed in SEEDS:
        for pick in PICKS.values():
            monkeypatch.delenv("COMPASS_NER_WIDE", raising=False)
            off, off_ca = _drive(seed, pick)
            monkeypatch.setenv("COMPASS_NER_WIDE", "1")
            on, on_ca = _drive(seed, pick)
            small, small_ca = _drive(seed, pick, cap=2)
            for got, ca in ((on, on_ca), (small, small_ca)):
                assert got == off, seed
                assert ca.grants == off_ca.grants, seed
                assert _by_lp(ca) == _by_lp(off_ca), seed
                assert ca.final_clocks == off_ca.final_clocks, seed
            asked += off_ca.requests_served["engine-D"]
            answered += on_ca.requests_served["engine-D"]
    # Decode answered most of its KV-drain polls itself.
    assert answered < asked * 0.75, (answered, asked)
