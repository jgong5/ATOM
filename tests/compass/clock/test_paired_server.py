# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An LP that answers calls in pairs (`ChannelTable.mark_paired`), LP
mooncake_store under the run file's ``store_paired``.

What each group defends:

* **The table.** A call provokes only its reverse, at once, a writer's put or
  get on ``transfer#dpN`` as a lookup on ``lookup#dpN``; so a call reaches
  only its own caller.
* **The terms.** In a prefill frontend's LBTS the Store holds it only while a
  call of its own engine is on its way or unanswered: another engine's call
  and the Store's daemon deadline leave it alone, idle or running; its own
  engine's put holds it until the Store answers it.
* **The guard.** A reply with no call unanswered on its channel's reverse
  aborts (an orphan reply), a second reply to one call too.
* **Nothing else changes, on generated runs.** A paired server that answers
  each call after a delay, and wakes at daemon deadlines it sends nothing at,
  among LPs that send at random, gives every LP every grant of a run with
  neither local grants nor its declaration.
"""

import math

import pytest

from atom.compass.clock import (
    NER,
    TAR,
    BackdatedEvent,
    ChannelTable,
    ClockAuthority,
    LpId,
    LpRegistry,
)
from atom.compass.clock.authority import PATH_SLACK_S
from atom.compass.clock.channels import add_mooncake_store
from tests.compass.clock import test_decode_lead as dl
from tests.compass.clock import test_grant_rule as generated

INF = math.inf
STORE_S = 0.00018577286814713833  # 8P16D's store_rpc_s, lookup_s[0] / 2
STORE = LpId("mooncake_store")
FP, EP = dl.FP, dl.EP
EP1 = LpId("engine-P1")
CALL = "engine-P0->mooncake_store:lookup#dp0"
REPLY = "mooncake_store->engine-P0:lookup#dp0"
CALL1 = "engine-P1->mooncake_store:lookup#dp1"
PUT = "engine-P0->mooncake_store:transfer#dp0"
ANSWER = "mooncake_store->engine-P0:transfer#dp0"
OUTPUT = "engine-P0->frontend-P0:output#dp0"


def _table(paired=True, lead=dl.LEAD):
    """`test_decode_lead._table` (8P16D C1228) with its Mooncake Store,
    answering in pairs or not."""
    table = dl._table(lead)
    engines = [f"engine-P{k}" for k in range(4)]
    add_mooncake_store(table, engines, STORE_S, 2, paired=paired)
    return table


def _authority(paired=True):
    return ClockAuthority(_table(paired), ceilings=True, wide_ceilings=True)


# --- the table ----------------------------------------------------------------


def test_a_call_provokes_its_reverse_alone_a_put_among_them():
    table = _table()
    assert table.paired(STORE) and table.declares(STORE)
    assert table.reverse(CALL) == REPLY and table.reverse(PUT) == ANSWER
    assert table.reaction_delay(CALL, REPLY) == 0.0
    assert table.reaction_delay(CALL, "mooncake_store->engine-P0:lookup#dp1") == INF
    assert table.reaction_delay(PUT, ANSWER) == 0.0
    assert table.reaction_delay(PUT, REPLY) == INF
    # a call, a put among them, reaches its caller over its reply, and through
    # it its frontend
    out = table.lookahead(OUTPUT)
    for call in (CALL, PUT):
        assert table.reach(call, EP) == pytest.approx(STORE_S)
        assert table.reach(call, FP) == pytest.approx(STORE_S + out)
    plain = _table(False)
    assert not plain.paired(STORE)
    assert plain.reach(PUT, FP) == pytest.approx(STORE_S + out)


def test_each_reply_channel_is_a_group_of_its_own():
    ca = _authority()
    groups = ca._paired_groups[STORE]
    assert len(groups) == 16 and all(len(g) == 1 for g in groups)
    assert sorted(g[0] for g in groups) == sorted(
        c.name for c in ca._channels.channels_from(STORE)
    )


def test_a_paired_server_needs_the_lead_s_terms():
    with pytest.raises(ValueError, match="answers calls in pairs"):
        ClockAuthority(_table(lead=None), ceilings=True, wide_ceilings=True)


# --- the terms ----------------------------------------------------------------


def _send(ca, lp, name, at, kind=NER, t=INF, daemon=INF):
    """`lp` sends on `name` at `at` and waits."""
    return ca.on_request(
        lp, kind, t, [(name, 0, at + ca._channels.lookahead(name))], daemon
    )


def _plain_term(at):
    """The Store's term in frontend-P0's LBTS at its N `at`, not paired."""
    out = _table().lookahead(OUTPUT)
    return at + STORE_S + out - PATH_SLACK_S


@pytest.mark.parametrize("paired", [False, True], ids=["plain", "paired"])
def test_another_engine_s_call_leaves_frontend_p0_alone(paired):
    ca = _authority(paired)
    dl._idle(ca, EP1)
    _send(ca, EP1, CALL1, 0.01)
    term, arrival = dl._term(ca, STORE, FP), 0.01 + STORE_S
    if paired:  # only through engine-P1's reply and on from engine-P1
        table, reply = ca._channels, "mooncake_store->engine-P1:lookup#dp1"
        back = table.lookahead(reply) + table.reach(reply, FP) - PATH_SLACK_S
        assert term == pytest.approx(arrival + back)
        assert term > _plain_term(arrival) + 0.001
    else:
        assert term == pytest.approx(_plain_term(arrival))


@pytest.mark.parametrize("paired", [False, True], ids=["plain", "paired"])
def test_a_put_on_its_way_holds_its_own_frontend_as_a_call_does(paired):
    ca = _authority(paired)
    dl._idle(ca, EP)
    _send(ca, EP, PUT, 0.01)
    assert dl._term(ca, STORE, FP) == pytest.approx(_plain_term(0.01 + STORE_S))


def test_an_answered_put_leaves_its_frontend_alone_again():
    """The put is released to the Store, which answers it at its arrival, as
    it runs a put the shell sends to arrive at its lane's start; once the
    answer is sent, the Store holds nothing."""
    ca = _authority()
    dl._idle(ca, EP, STORE)
    arrival = 0.01 + STORE_S
    _send(ca, EP, PUT, 0.01)
    replies = ca.on_request(STORE, NER, INF, [])
    assert [(lp, g) for lp, g, _ in replies] == [(STORE, arrival)]
    assert dl._term(ca, STORE, FP) == pytest.approx(_plain_term(arrival))
    ca.on_request(STORE, NER, INF, [(ANSWER, 0, arrival + STORE_S)])
    assert ca._unanswered[ANSWER] == 0
    assert dl._term(ca, STORE, FP) == INF


@pytest.mark.parametrize("paired", [False, True], ids=["plain", "paired"])
def test_the_store_s_daemon_deadline_leaves_frontend_p0_alone(paired):
    ca = _authority(paired)
    dl._idle(ca, STORE, dl.TRAFFIC)
    ca.on_request(dl.TRAFFIC, NER, 1.0, [])  # the run goes on
    replies = ca.on_request(STORE, NER, INF, [], 0.02)
    assert [(lp, g) for lp, g, _ in replies] == [(STORE, 0.02)]
    term = dl._term(ca, STORE, FP)
    assert term == (INF if paired else pytest.approx(_plain_term(0.02)))


@pytest.mark.parametrize("paired", [False, True], ids=["plain", "paired"])
def test_its_own_engine_s_call_holds_frontend_p0_as_before(paired):
    ca = _authority(paired)
    dl._idle(ca, EP)
    _send(ca, EP, CALL, 0.01)
    assert dl._term(ca, STORE, FP) == pytest.approx(_plain_term(0.01 + STORE_S))


def test_an_unanswered_call_holds_its_reverse_at_the_job_s_end_not_a_daemon():
    """The call is released to the Store, which asks NER(job end 20 ms) with a
    daemon deadline at 12 ms; granted there, running, it still answers no
    sooner than 20 ms; once the reply is sent, the Store holds nothing."""
    ca = _authority()
    dl._idle(ca, EP, STORE)
    arrival = 0.01 + STORE_S
    _send(ca, EP, CALL, 0.01)
    replies = ca.on_request(STORE, NER, INF, [])
    assert [(lp, g) for lp, g, _ in replies] == [(STORE, arrival)]
    assert dl._term(ca, STORE, FP) == pytest.approx(_plain_term(arrival))  # live
    replies = ca.on_request(STORE, NER, 0.02, [], 0.012)
    assert dl._term(ca, STORE, FP) == pytest.approx(_plain_term(0.02))
    assert [(lp, g) for lp, g, _ in replies] == [(STORE, 0.012)]
    assert dl._term(ca, STORE, FP) == pytest.approx(_plain_term(0.02))  # running
    replies = ca.on_request(STORE, NER, 0.02, [])
    assert [(lp, g) for lp, g, _ in replies] == [(STORE, 0.02)]
    ca.on_request(STORE, NER, INF, [(REPLY, 0, 0.02 + STORE_S)])
    assert ca._unanswered[REPLY] == 0
    assert dl._term(ca, STORE, FP) == INF


# --- the guard ------------------------------------------------------------------


def test_a_reply_with_no_call_unanswered_aborts():
    ca = _authority()
    dl._idle(ca, STORE)
    with pytest.raises(BackdatedEvent, match="orphan reply"):
        ca.on_request(STORE, NER, INF, [(REPLY, 0, 0.01)])


def test_a_second_reply_to_one_call_aborts():
    ca = _authority()
    dl._idle(ca, EP, STORE)
    _send(ca, EP, CALL, 0.01)
    ca.on_request(STORE, NER, INF, [])  # granted the call's arrival
    at = 0.01 + 2 * STORE_S
    with pytest.raises(BackdatedEvent, match="orphan reply"):
        ca.on_request(STORE, NER, INF, [(REPLY, 0, at), (REPLY, 1, at)])


# --- nothing else changes, on generated runs ----------------------------------

A, KINDS = LpId("a"), ("m", "n")
DELAYS = (0.0, 0.25, 0.5)  # a call's answer, after its arrival


def _generated(seed, paired):
    """`seed`'s LPs, two to four of a, b, c and d, joined at random by
    channels of kinds m and n, but a's: from each other LP a call channel
    ``x->a:m`` and its reverse, and at random a put channel ``x->a:n``."""
    names = generated.NAMES[: 2 + seed % 3]
    registry = LpRegistry()
    for name in names:
        registry.register(LpId(name))
    table, x = ChannelTable(registry), seed + 1
    for src in names:
        for dst in names:
            for kind in KINDS:
                x = generated._lcg(x)
                if src == dst or src == "a" and kind == "n":
                    continue
                pair = kind == "m" and "a" in (src, dst)
                if pair or x % 3:
                    lookahead = (0.25, 0.5, 1.0)[(x >> 8) % 3]
                    name = f"{src}->{dst}:{kind}"
                    table.declare(name, LpId(src), LpId(dst), lookahead, "inline")
    if paired:
        table.mark_paired(A)
        table.decode_lead = True
    return table


def _drive_paired(seed, pick, lead, paired):
    """`test_decode_lead._drive_lead`'s generated LPs, but LP a: it answers
    each call released to it on the call's reverse at the call's arrival plus
    its delay, at the first grant reaching that, and nothing else; it asks
    NER of its next answer, with a daemon deadline it sends nothing at; puts
    it takes and answers nothing. Returns each LP's grants as it sees them,
    and the authority."""
    table = _generated(seed, paired)
    ca = ClockAuthority(
        table, timeline=generated.TimelineLog(), ceilings=lead, wide_ceilings=lead
    )
    ids = table.registry.ids()
    own = {
        i: {"k": 0, "g": 0.0, "received": 0}
        | {"seq": {c.name: 0 for c in table.channels_from(i)}}
        for i in ids
    }
    lp = {i: {"ceiling": -INF, "ahead": [], "log": [], "steps": []} for i in ids}
    calls = []  # a's calls to answer: (when, reply channel)
    seen = {i: [] for i in ids}

    def request(i):
        mine = own[i]
        g = mine["g"]
        if i == A:
            log, keep = [], []
            for due, back in sorted(calls):
                if due <= g:
                    seq = mine["seq"][back]
                    log.append((back, seq, g + table.lookahead(back)))
                    mine["seq"][back] += 1
                else:
                    keep.append((due, back))
            calls[:] = keep
            t = min((due for due, _ in calls), default=INF)
            x = generated._lcg(seed * 31 + mine["k"])
            return NER, t, log, g + (0.3, 0.7, INF)[x % 3]
        if mine["k"] >= generated.STEPS:
            period = (INF, 0.75, 1.5)[(seed + ord(i.name[0])) % 3]
            return NER, INF, [], g + period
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
            seq = mine["seq"][channel.name]
            log.append((channel.name, seq, g + channel.lookahead_s))
            mine["seq"][channel.name] += 1
        d = (0.0, 0.5, 1.0)[(x >> 8) % 3]
        kind, t = ((TAR, d), (NER, d), (NER, INF), (TAR, d))[(x >> 4) % 4]
        return kind, g + t, log, INF

    def took(i, g, got):
        seen[i].append((g, sorted(got)))
        own[i].update(k=own[i]["k"] + 1, g=g, received=own[i]["received"] + len(got))
        if i != A:
            return
        for c, s, a in got:
            if c.endswith(":m"):
                back = table.reverse(c)
                calls.append((a + DELAYS[(s + len(c)) % 3], back))

    running, x = list(ids), 0
    for _ in range(200000):
        x = generated._lcg(x)
        i = pick(sorted(running), x)
        running.remove(i)
        mine = lp[i]
        while True:
            kind, t, log, t_daemon = request(i)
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
        ahead = lead and kind == NER
        replies = ca.on_request(i, kind, t, log, t_daemon, None, steps, ahead, (), ())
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
            return seen, ca
    raise AssertionError(f"seed {seed} did not finish")


def test_answering_in_pairs_leaves_every_grant_as_it_is():
    """A paired server among LPs that send at random: every LP gets every
    grant, and the authority keeps the timeline, of a run with neither local
    grants nor the declaration, and of one with local grants alone; with the
    declaration, in fewer calls."""
    answered = paired_served = plain_served = 0
    for seed in generated.SEEDS:
        for pick in generated.PICKS.values():
            off, off_ca = _drive_paired(seed, pick, False, False)
            plain, plain_ca = _drive_paired(seed, pick, True, False)
            on, on_ca = _drive_paired(seed, pick, True, True)
            assert on == off == plain, seed
            assert on_ca.grants == off_ca.grants == plain_ca.grants, seed
            assert generated._by_lp(on_ca) == generated._by_lp(off_ca), seed
            answered += sum(len(c) for g, c in on[A] if g < INF)
            paired_served += sum(on_ca.requests_served.values())
            plain_served += sum(plain_ca.requests_served.values())
    assert answered  # a took calls and puts
    assert paired_served < plain_served
