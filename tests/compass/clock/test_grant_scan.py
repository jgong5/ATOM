# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The grant scan's structure, pinned to the rule it keeps.

`ClockAuthority._grant_due` asks each waiting LP whether it is due through
`_due`, which stops at the first LBTS term at or below the LP's N, trying
first the term that held it last, and hands a due LP's LBTS on to its grant's
ceiling; a decode lead's starts are kept until a call changes what they read;
a registration lowers a waiting receiver's N to the arrival; and `_catch_up`
replays an LP's own steps in one pass. `_Before` is the authority as it was
before them: every waiting LP's whole LBTS in ``(N, name)`` order, every start
summed afresh at each scan, N summed afresh at each registration, and each
step through `_replay`.

* **Generated schedules.** `test_grant_rule`'s drivers -- plain LPs, LPs
  stepping below their ceilings and taking messages ahead, and a DP group
  whose rounds go in one call and are granted ahead -- give every LP the same
  replies, the same grants, the same ceilings and the same timeline under
  both, on their own tables and under a decode lead.
* **A decode lead.** So does a prefill-decode table under a decode lead with
  wide ceilings, its LPs stepping below their ceilings, up to the same end,
  and `test_decode_lead`'s generated LPs, one of which declares its reactions
  and raises a promise at each request.
* **At every scan** (`_Checked`), `_due` answers as ``n < _lbts(i)`` does with
  every start summed afresh, every start kept equals the one summed afresh,
  and each waiting LP's N is `_n`'s.
"""

import math

import pytest

from atom.compass.clock import NER, TAR, ClockAbort, ClockAuthority, TimelineLog
from atom.compass.clock.authority import RUNNING
from atom.compass.clock.channels import ANY, DecodeLead
from compass.engines.atom.topology import prefill_decode_table
from tests.compass.clock import test_decode_lead as promising
from tests.compass.clock import test_grant_rule as generated

INF = math.inf
SEEDS = range(0, 60, 3)
LEAD_SEEDS = range(40)
LEAD_STEPS = 40  # each LP's requests before it idles, `_request`'s STEPS


class _Ceilings(ClockAuthority):
    """The authority, recording each grant's ceiling in `ceilings` as ``(LP,
    grant, ceiling)``."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.ceilings = []

    def _grant(self, i, g, recovered=False):
        reply = super()._grant(i, g, recovered)
        self.ceilings.append((i.name, g, reply[2].ceiling))
        return reply


class _Now(_Ceilings):
    """The authority as it is."""


class _Before(_Ceilings):
    """The authority before the scan's structure, as the rule reads."""

    def _grant_due(self):
        replies = []
        state, nv = self._state, self._nv
        while True:
            self._starts.clear()  # every state as it now is
            waiting = sorted(
                ((nv[i], i) for i, s in state.items() if s != RUNNING),
                key=lambda waiter: waiter[0],
            )
            grantable = [(n, i) for n, i in waiting if n <= self._horizon]
            due = next(((i, n) for n, i in grantable if n < self._lbts(i)), None)
            if due is not None:
                short = state[due[0]] == TAR and due[1] < self._target[due[0]]
                replies.append(self._grant(*due))
                replies += [] if short else self._grant_ahead(due[0])
            elif len(waiting) < len(self._ids):
                return replies
            elif not grantable:
                return replies + self._end_client_run()
            else:
                replies.append(self._recover(grantable[0][1], grantable[0][0]))

    def _register(self, lp, name, seq, arrival, member):
        super()._register(lp, name, seq, arrival, member)
        j = self._channels.channel(name).target
        state = self._state[j]
        if state == NER or state == TAR and self._channels.offering(name):
            self._nv[j] = self._n(j)

    def _catch_up(self, lp, steps, log, member):
        if not steps:
            return log
        steps = [(kind, float(t), float(g), n) for kind, t, g, n in steps]
        k = 0
        for kind, t, to, n in steps:
            for name, seq, arrival in log[k:n]:
                self._register(lp, name, seq, arrival, member)
            if self.timeline is not None:
                self._sent[lp] += map(tuple, log[k:n])
            if member is None:
                self._replay(lp, kind, t, to)
            else:
                self._step_member(lp, member, kind, t, to)
            k = n
        return log[k:]


class _Checked(_Ceilings):
    """The authority, checking at each `_due` what it rests on; `checks`
    counts them and `kept` the starts it found kept from an earlier scan."""

    checks = kept = 0

    def _grant_due(self):
        self._scanned = set()
        for j, s in self._state.items():  # N kept current for every waiter
            assert s == RUNNING or self._nv[j] == self._n(j), j
        return super()._grant_due()

    def _due(self, i, n):
        got = super()._due(i, n)
        kept = dict(self._starts)
        self._starts.clear()  # every start summed afresh
        least = self._lbts(i)
        assert (got is None) == (not n < least), (i, n, got, least)
        assert got is None or got == least, (i, got, least)
        for j, starts in kept.items():
            assert self._starts_of(j) == starts, (j, starts)
        _Checked.checks += 1
        _Checked.kept += len(kept.keys() - self._scanned)
        self._scanned |= kept.keys()
        return got


def _with(monkeypatch, cls, lead=False):
    """`test_grant_rule`'s drivers on `cls`; with `lead`, on their tables
    under a decode lead (`_leading`) and with wide ceilings."""
    monkeypatch.setattr(generated, "ClockAuthority", cls)
    if not lead:
        return
    plain, group = _PLAIN, _GROUP
    monkeypatch.setattr(
        generated,
        "ClockAuthority",
        lambda t, **kw: cls(t, **kw | {"wide_ceilings": True}),
    )
    monkeypatch.setattr(generated, "_generated_table", lambda s: _leading(plain(s)))

    def leading_group(s, far=False):
        table, owned = group(s, far)
        return _leading(table), owned

    monkeypatch.setattr(generated, "_group_table", leading_group)


_PLAIN, _GROUP = generated._generated_table, generated._group_table


def _leading(table):
    """`table` under a decode lead whose every LP declares that any message
    may provoke any send at once: every term of an LBTS is then a lead's,
    read through its starts, and the drivers' sends stay legal."""
    for lp in table.registry.ids():
        table.mark_reactions(lp, {ANY: {ANY: 0.0}})
    table.decode_lead = True
    return table


def _refused(drive, *args):
    """`drive(*args)`, or the first line of the refusal that ended it."""
    try:
        return drive(*args)
    except ClockAbort as refused:
        return refused.reason.split("\n")[0]


@pytest.mark.parametrize("cls", [_Now, _Checked], ids=["now", "checked"])
def test_generated_runs_reply_as_before(cls):
    for seed in SEEDS:
        for pick in generated.PICKS.values():
            before, _, _ = generated._drive(seed, pick, cls=_Before)
            now, _, _ = generated._drive(seed, pick, cls=cls)
            assert now == before, seed


@pytest.mark.parametrize("lead", [False, True], ids=["plain", "lead"])
@pytest.mark.parametrize("cls", [_Now, _Checked], ids=["now", "checked"])
def test_steps_below_ceilings_reply_and_record_as_before(monkeypatch, cls, lead):
    asked = granted = sent_ahead = 0
    for seed in SEEDS:
        for pick in generated.PICKS.values():
            _with(monkeypatch, _Before, lead)
            before, before_ca, ahead = generated._drive_below_ceilings(seed, pick, True)
            _with(monkeypatch, cls, lead)
            now, ca, _ = generated._drive_below_ceilings(seed, pick, True)
            assert now == before, seed
            assert ca.grants == before_ca.grants, seed
            assert ca.ceilings == before_ca.ceilings, seed
            assert generated._by_lp(ca) == generated._by_lp(before_ca), seed
            asked += sum(ca.requests_served.values())
            granted += sum(ca.grants.values())
            sent_ahead += ahead
    # The LPs stepped on their own, more grants than calls, some past
    # messages sent ahead of them.
    assert granted > asked and sent_ahead > 0


@pytest.mark.parametrize(
    ("ahead", "lead"),
    [(False, False), (True, False), (True, True)],
    ids=["one-call", "ceilings", "lead"],
)
def test_a_groups_rounds_reply_and_record_as_before(monkeypatch, ahead, lead):
    finished = 0
    for seed in SEEDS:
        for pick in generated.PICKS.values():
            runs = []
            for cls in (_Before, _Now, _Checked):
                _with(monkeypatch, cls, lead)
                runs.append(
                    _refused(generated._drive_group, seed, pick, True, 0, ahead)
                )
            before, *nows = runs
            if isinstance(before, str):  # refused, as the drivers' LPs ask
                assert nows == [before, before], (seed, before)
                continue
            finished += 1
            for now, ca in nows:
                assert now == before[0], (seed, ahead)
                assert ca.grants == before[1].grants, (seed, ahead)
                assert ca.ceilings == before[1].ceilings, (seed, ahead)
                assert generated._timeline(ca) == generated._timeline(before[1])
    assert finished > len(SEEDS)


def _lead_table(seed):
    """A prefill-decode table under a decode lead: two or three deployments a
    side behind LP router, at DP 1 or 2."""
    width = 1 + seed % 2
    return prefill_decode_table(
        admission_s=2**-14,
        ipc_s=1e-5,
        stream_s=2**-14,
        router_s=1.5e-3,
        kv_write_req_s=1e-4,
        decode_ipc=(9.57e-6, 2**-14),
        dp=(width, width),
        router_in_s=10.3e-6,
        prefill=2 + seed // 2 % 2,
        decode=2,
        stream_bypass=seed % 3 == 0,
        decode_lead=DecodeLead(0.029, 0.0018),
    )


def _drive_lead(seed, pick, cls, shuffle=0):
    """`test_grant_rule._drive_below_ceilings` on `_lead_table(seed)` under
    wide ceilings: LPs answering their own requests below their ceilings and
    asking for messages ahead. Its LPs send as `_request` does, not as the
    lead's declarations say, so a run may end in a refusal: returns each
    grant as its LP took it, in order, the authority, and the refusal or
    None."""
    table = _lead_table(seed)
    ca = cls(table, timeline=TimelineLog(), ceilings=True, wide_ceilings=True)
    ids = table.registry.ids()
    own = {
        i: {"k": 0, "g": 0.0, "received": 0}
        | {"seq": {c.name: 0 for c in table.channels_from(i)}}
        for i in ids
    }
    lp = {i: {"ceiling": -INF, "ahead": [], "log": [], "steps": []} for i in ids}
    taken = []

    def took(i, g, got):
        taken.append((i.name, g, sorted(got)))
        own[i].update(k=own[i]["k"] + 1, g=g, received=own[i]["received"] + len(got))

    running, x = list(ids), shuffle
    try:
        for _ in range(100000):
            x = generated._lcg(x)
            i = pick(sorted(running), x)
            running.remove(i)
            mine = lp[i]
            while True:
                kind, t, log, t_daemon = generated._request(table, i, own[i], seed)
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
            replies = ca.on_request(i, kind, t, log, t_daemon, None, steps, kind == NER)
            for j, g, released in replies:
                theirs = lp[j]
                pairs = [(c, s, a) for c, r in released.items() for s, a in r]
                reached = [(c, s, a) for a, c, s in theirs["ahead"]]
                got = [m for m in pairs if m[2] <= g] + reached
                theirs["ahead"] = sorted((a, c, s) for c, s, a in pairs if a > g)
                ceiling = getattr(released, "ceiling", None)
                theirs["ceiling"] = -INF if ceiling is None else ceiling
                if g == INF:
                    taken.append((j.name, g, sorted(got)))
                    continue
                took(j, g, got)
                running.append(j)
            if ca.final_clocks is not None:
                return taken, ca, None
    except ClockAbort as refused:
        return taken, ca, refused.reason.split("\n")[0]
    raise AssertionError(f"seed {seed} did not finish")


def test_a_decode_leads_runs_reply_and_record_as_before(monkeypatch):
    monkeypatch.setattr(generated, "STEPS", LEAD_STEPS)  # longer runs
    _Checked.checks = _Checked.kept = 0
    grants = finished = 0
    for seed in LEAD_SEEDS:
        for pick in generated.PICKS.values():
            before, before_ca, before_end = _drive_lead(seed, pick, _Before)
            for cls in (_Now, _Checked):
                now, ca, end = _drive_lead(seed, pick, cls)
                assert now == before, (seed, cls)
                assert end == before_end, (seed, cls)
                assert ca.grants == before_ca.grants, (seed, cls)
                assert ca.ceilings == before_ca.ceilings, (seed, cls)
                assert generated._by_lp(ca) == generated._by_lp(before_ca), seed
            grants += sum(before_ca.grants.values())
            finished += before_end is None
    # The runs granted, some to the finish, and the scans read starts kept
    # from an earlier scan.
    assert finished > 0
    assert grants > 20000
    assert _Checked.checks > 1000 and _Checked.kept > 0


def test_a_promising_leads_runs_reply_and_record_as_before(monkeypatch):
    """`test_decode_lead`'s generated LPs under its lead: LP a sends only as
    its declared reactions allow and raises its promise at each request."""
    _Checked.checks = _Checked.kept = 0
    promised = 0
    for seed in generated.SEEDS:
        for pick in generated.PICKS.values():
            monkeypatch.setattr(promising, "ClockAuthority", _Before)
            before, before_ca, held = promising._drive_lead(seed, pick, True)
            for cls in (_Now, _Checked):
                monkeypatch.setattr(promising, "ClockAuthority", cls)
                now, ca, held_now = promising._drive_lead(seed, pick, True)
                assert now == before, (seed, cls)
                assert held_now == held, (seed, cls)
                assert ca.grants == before_ca.grants, (seed, cls)
                assert ca.ceilings == before_ca.ceilings, (seed, cls)
                assert generated._by_lp(ca) == generated._by_lp(before_ca), seed
            promised += bool(before_ca._promise)
    # Some runs promised, and the scans read starts kept from an earlier scan.
    assert promised > 0
    assert _Checked.checks > 1000 and _Checked.kept > 0
