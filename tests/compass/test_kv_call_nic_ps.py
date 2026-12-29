# SPDX-License-Identifier: MIT
"""``COMPASS_KV_CALL_NIC_PS=1`` (#3720 L6 e8sfu), under ``COMPASS_KV_SERIAL_SLOTS=1`` and ``COMPASS_KV_CALL_GAP=1``: a stage's
send-worker calls share its NIC as a fair-share fluid (`transfer.NicPS`, `transfer.settle_ps`), their posts serialized on one FIFO
issue token; the gap law spaces a write's calls as before. Unset, nothing changes (test_kv_call_law.py)."""

import collections
import dataclasses
import functools
import json
import math
import pickle
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, stage_stream, transfer
from atom.compass.kv.stage_stream import StageTimeline
from atom.compass.kv.transfer import (
    CallLaw,
    DeviceQueue,
    NicPS,
    PSLaw,
    SendWorkers,
    SerialServe,
    ServeModel,
    Wire,
    first_done,
    settle_ps,
    settle_serial,
)
from atom.compass.runner import overrides

# a call moves its 4 bytes after 0.1 s; a write's first call gathers 0.5 s first
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=1)
TWO = dataclasses.replace(ONE, writes=2)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1,
               call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
# alone 4 B/s; two calls 6 / 2 = 3 B/s each; a get weighs 1.5 calls, a put 0.5
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
ENVS = (connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV,
        overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD, "COMPASS_KV_SERVE_SHARE_NIC", stage_stream.LAUNCHED_ENV,
        transfer.CALL_GAP, transfer.CALL_NIC_SHARE, transfer.CALL_LAW, transfer.CALL_NIC_PS, connector.NOTICE_AT_DONE)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def law_file(tmp_path, drop=None):
    law = {f.name: getattr(FLAT, f.name) for f in dataclasses.fields(CallLaw)}
    law.update({f.name: getattr(PS, f.name) for f in dataclasses.fields(PSLaw)})
    if drop:
        del law[drop]
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": law, "provenance": "test"}))
    return str(p)


def job(serve, a, nbytes, workers, launched=lambda e: e):
    return SerialServe(serve, a, nbytes, workers, connector.SERIAL_WORKERS, launched)


# -- the switch --------------------------------------------------------------------------------------------------------


def test_the_switch_and_its_refusals(clean, tmp_path):
    assert connector.ps_law_check(FLAT, ONE, True) is None  # unset: nothing
    clean.setenv(transfer.CALL_NIC_PS, "0")
    assert connector.ps_law_check(FLAT, ONE, True) is None
    clean.setenv(transfer.CALL_NIC_PS, "1")
    assert connector.ps_law_check(FLAT, ONE, False) is None  # decode: inert
    assert connector.ps_law_check(FLAT, None, True) is None  # no stage serving: inert
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_GAP"):
        connector.ps_law_check(None, ONE, True)  # no call law at all
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_GAP"):
        connector.ps_law_check(FLAT, ONE, True)  # a law, but the gap unset
    clean.setenv(transfer.CALL_GAP, "1")
    clean.setenv(transfer.CALL_NIC_SHARE, "1")
    with pytest.raises(ValueError, match="replaces COMPASS_KV_CALL_NIC_SHARE"):
        connector.ps_law_check(FLAT, ONE, True)
    clean.delenv(transfer.CALL_NIC_SHARE)
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path))
    with pytest.raises(ValueError, match="COMPASS_KV_NOTICE_AT_DONE"):
        connector.ps_law_check(FLAT, ONE, True)
    clean.setenv(connector.NOTICE_AT_DONE, "1")
    assert connector.ps_law_check(FLAT, ONE, True) == PS
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path, drop="call_ps_issue_hold_s"))
    with pytest.raises(ValueError, match="states no call_ps_issue_hold_s"):
        connector.ps_law_check(FLAT, ONE, True)


def test_a_law_is_sane_and_shares():
    with pytest.raises(ValueError, match="must not be negative"):
        dataclasses.replace(PS, call_ps_issue_hold_s=-1.0)
    with pytest.raises(ValueError, match="must be positive"):
        dataclasses.replace(PS, call_ps_nic_bytes_per_s=0.0)
    assert PS.rate(1) == 4.0 and PS.rate(2) == 3.0 and PS.rate(3) == 2.0  # alone R; then C / n
    assert PS.rate(1, gets=1) == pytest.approx(6.0 / 2.5) and PS.rate(1, puts=2) == pytest.approx(3.0)


# -- the fluid ---------------------------------------------------------------------------------------------------------


def settle(jobs, until=100.0, before=False, nic=None, law=FLAT, gap=False, spans=None):
    nic = nic or NicPS(PS)
    settle_ps(jobs, until, before, law, gap, nic, spans or Wire(), 16)
    return nic


def test_a_lone_call_moves_at_the_lone_rate():
    j = job(ONE, 0.0, 4, [1])
    nic = settle([j])
    assert j.advance(100.0) == pytest.approx(0.5 + 0.1 + 1.0) and j.nsum == [1] and not nic.flows


def test_two_calls_posted_together_share_and_end_together():
    a, b = job(ONE, 0.0, 4, [1]), job(ONE, 0.0, 4, [2])
    settle([a, b])
    assert a.advance(100.0) == pytest.approx(0.5 + 0.1 + 8 / 6) == b.advance(100.0)
    assert a.nsum == [1] and b.nsum == [2]


def test_a_later_call_slows_the_one_on_the_wire():
    a, b = job(ONE, 0.0, 4, [1]), job(ONE, 0.5, 4, [2])  # b posts at 1.0, a's bytes moving since 0.6
    settle([a, b])
    # a: 0.6-1.1 alone at 4 (2 bytes), then from 1.0 b counts: 0.6-1.0 moves 1.6 B; 1.0-1.1 (b in its fixed part) at 3 -> .3 B;
    # from 1.1 both drain at 3: a's 2.1 B left by 1.8, then b alone at 4
    ea = 1.1 + (4 - 1.6 - 0.3) / 3.0
    eb = ea + (4 - (ea - 1.1) * 3.0) / 4.0
    assert a.advance(100.0) == pytest.approx(ea) and b.advance(100.0) == pytest.approx(eb)


def test_a_store_window_takes_its_weight():
    j = job(ONE, 0.0, 4, [1])
    nic = NicPS(PS)
    nic.gets.add(0.0, 10.0)
    settle([j], nic=nic)
    assert j.advance(100.0) == pytest.approx(0.6 + 4 / (6.0 / 2.5))
    k = job(ONE, 0.0, 4, [1])
    nic = NicPS(PS)
    nic.gets.add(0.0, 1.0)  # the window ends mid-call: 0.6-1.0 at 2.4, then alone
    settle([k], nic=nic)
    assert k.advance(100.0) == pytest.approx(1.0 + (4 - 0.4 * 2.4) / 4.0)


def test_the_issue_token_posts_a_simultaneous_ask_after_the_hold():
    law = dataclasses.replace(PS, call_ps_issue_hold_s=0.25)
    a, b = job(ONE, 0.0, 4, [1]), job(ONE, 0.0, 4, [2])
    a.log, b.log = [], []
    nic = settle([a, b], nic=NicPS(law))
    assert a.log[0][0] == pytest.approx(0.5) and b.log[0][0] == pytest.approx(0.75)  # FIFO, held 0.25
    assert nic.token == pytest.approx(1.0)
    c = job(ONE, 5.0, 4, [3])  # asked long after: the token is free, no wait
    c.log = []
    settle([c], nic=nic)
    assert c.log[0][0] == pytest.approx(5.5)


def test_the_gap_spaces_a_write_s_calls_as_settle_serial_does():
    # with C far above R and no hold the fluid prices each call alone, so it decides as settle_serial with the lone price
    wide = dataclasses.replace(PS, call_ps_nic_bytes_per_s=1e9)
    lone = dataclasses.replace(FLAT, call_nic_bytes_per_s=1e9)
    x = [job(TWO, a, 24, [1 + i, 5 + i]) for i, a in enumerate((0.0, 0.3))]
    y = [job(TWO, a, 24, [1 + i, 5 + i]) for i, a in enumerate((0.0, 0.3))]
    for j in x + y:
        j.log = []
    settle(x, nic=NicPS(wide), gap=True)
    settle_serial(y, 100.0, False, lone, True, True, Wire(), Wire(), 16)
    for p, q in zip(x, y):
        assert p.advance(100.0) == pytest.approx(q.advance(100.0))
        assert p.gapped == pytest.approx(q.gapped) and p.wsum == q.wsum and p.calls == q.calls
        assert [x for c in sorted(p.log) for x in c] == pytest.approx([x for c in sorted(q.log) for x in c])


def test_a_call_past_until_stays_undecided_with_a_lower_bound_ask():
    j = job(TWO, 0.0, 16, [1, 2])  # two writes of 8 B: two calls each
    nic = settle([j], until=1.0)
    assert len(nic.flows) == 2 and j.calls == [1, 1] and [w[1] for w in j.writes] == [8, 8]  # bytes stay until the end
    end = 0.6 + 8 / 6  # both on the wire at 3 B/s
    assert [w[0] for w in j.writes] == [pytest.approx(end)] * 2 and j.advance(1.0) is None
    assert j.open_asks() == [pytest.approx(end)] * 2
    settle([j], until=end, nic=nic)  # the first calls end at `end`, the second ones post there, past until on the wire
    assert len(nic.flows) == 2 and [w[1] for w in j.writes] == [4, 4] and j.calls == [2, 2]
    settle([j], until=100.0, nic=nic)
    assert not nic.flows and j.advance(100.0) == pytest.approx(end + 0.1 + 8 / 6)


def test_a_call_learned_late_joins_at_the_fluid_s_time():
    a = job(ONE, 0.0, 4, [1])
    nic = settle([a], until=1.0)  # the fluid runs to a's post, 0.5, and leaves a on the wire
    nic.advance(1.0)
    b = job(ONE, 0.2, 4, [2])  # asked at 0.2 -> posts at 0.7, before the fluid's 1.0
    settle([a, b], until=100.0, nic=nic)
    assert nic.late == 1
    # b's bytes would have started at 0.8; at 1.0 two calls share 3 B/s: it joins with 4 - 0.2 x 3 = 3.4 B left
    assert b.advance(100.0) > a.advance(100.0) > 1.0


def test_first_done_projects_on_a_copy():
    law = dataclasses.replace(PS, call_ps_issue_hold_s=0.1)
    jobs = [job(ONE, 0.0, 8, [1]), job(ONE, 0.1, 4, [2])]
    nic = NicPS(law)
    settle(jobs, until=0.7, nic=nic, gap=True)
    before = (nic.tl, nic.token, nic.seq, {s: list(f[:3]) for s, f in nic.flows.items()}, [list(w) for j in jobs for w in j.writes])
    spans = Wire()
    proj = first_done(jobs, 0.7, FLAT, True, False, Wire(), spans, 16, ps=nic)
    assert (nic.tl, nic.token, nic.seq, {s: list(f[:3]) for s, f in nic.flows.items()}, [list(w) for j in jobs for w in j.writes]) == before
    settle(jobs, until=100.0, nic=nic, gap=True)
    assert proj == pytest.approx(min(j.advance(100.0) for j in jobs))


# -- a serving stage ---------------------------------------------------------------------------------------------------


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def stage(cap, law=FLAT, ps=PS):
    cls = connector.SimulatedKVConnectorScheduler
    serve = dataclasses.replace(ONE, writes=4)
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _tasks=None, _done_socks={"A": Sent()},
               _latency_s=0.01, _stage=1, _pp_size=4, _serve=serve, _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 4,
               _calls=[], _rt=SimpleNamespace(now=-1.0), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=law, _call_gap=True, _call_nic=False, _wire=Wire(),
               _wspans=Wire(), _call_said=False, _nic=NicPS(ps) if ps else None)
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._write_requests = lambda: iter(())
    return cls, st


def test_the_stage_serves_on_its_fluid(clean, monkeypatch):
    cls, st = stage(16)
    monkeypatch.setattr(connector, "settle_serial", lambda *a, **k: pytest.fail("settle_serial under CALL_NIC_PS"))
    cls._serve_take(st, "A", 1, 0.0, 16)  # four writes of 4 B, one call each, all posted at 0.5
    cls._serve_settle(st, 0.5)
    assert st._jobs and st._done_socks["A"].msgs == []  # on the wire, undecided at 0.5
    end = 0.6 + 16 / 6  # four calls at 1.5 B/s each, ending together
    cls._serve_settle(st, end)  # where COMPASS_KV_NOTICE_AT_DONE's stop lands (first_done's projection)
    done = dict(st._done_socks["A"].msgs)
    assert done[1] == pytest.approx(end + 0.01)
    assert sorted(e for e, _ in st._pool_ends) == pytest.approx([0.6 + 16 / 6] * 4) and st._call_said


def test_unset_the_stage_decides_as_before(clean, monkeypatch):
    cls, st = stage(16, ps=None)
    monkeypatch.setattr(connector, "settle_ps", lambda *a, **k: pytest.fail("settle_ps with CALL_NIC_PS unset"))
    cls._serve_take(st, "A", 1, 0.0, 16)
    cls._serve_settle(st, 0.5)  # decided at their posts: start-fixed
    assert dict(st._done_socks["A"].msgs)[1] == pytest.approx(0.5 + 0.1 + 4 / 2.0 + 0.01)  # the serve model's lone price


def test_at_a_forward_s_price_the_fluid_settles_only_to_now(clean):
    # (commit 4) run to the forward's horizon, the fluid would end the four calls at 3.27 s and a write request taken at a later stop,
    # its first call ready at 1.2 s, would join late at the fluid's 3.27 s; settled only to now it joins at its own post
    cls, st = stage(16)
    st._rt.now = 0.0
    cls._serve_take(st, "A", 1, 0.0, 16)  # four writes of 4 B, posted at 0.5 on the fluid, ending at 0.6 + 16/6
    st._rt.now = 0.6
    cls.serial_priced(st, SimpleNamespace(device_window=(0.6, 0.65, 0.6, 9.0), predicted_s=8.0, out_s=None))
    assert st._nic.tl <= 0.6 and len(st._nic.flows) == 4 and st._done_socks["A"].msgs == []  # nothing decided past now
    st._rt.now = 1.3
    cls._serve_take(st, "A", 2, 0.7, 4)  # taken at a stop at 1.3 s: three free workers' first calls ready at 1.2 s
    assert st._nic.late == 0
    cls._serve_settle(st, 30.0)
    done = dict(st._done_socks["A"].msgs)
    assert done[1] == pytest.approx(30.01)  # decided at 30 s here (no stop between); its end is the fluid's, not 30 s
    assert st._nic.late == 0


def test_a_call_posting_past_until_waits_with_its_ask_s_wait():
    # (commit 4) a serialized worker's call asked at 0 waits the queue ahead to 5 s and gathers 0.5 s: settled to 1 s it is kept, not
    # posted (the fluid does not run to 5.5 s) and not decided at the serve model's price; the pass that reaches 5.5 s posts it with
    # the wait read at its ask
    j = job(ONE, 0.0, 4, [0], launched=lambda e: max(e, 5.0))
    nic = settle([j], until=1.0)
    assert nic.pend and j.calls == [0] and nic.tl <= 1.0 and j.writes[0][0] == pytest.approx(5.5) and j.advance(1.0) is None
    settle([j], until=100.0, nic=nic)
    assert not nic.pend and j.calls == [1] and j.waited == [pytest.approx(5.0)]
    assert j.advance(100.0) == pytest.approx(5.5 + 0.1 + 1.0)


# -- commit 6: the same fluid, faster ----------------------------------------------------------------------------------


def _ref_next_end(nic):
    """`NicPS.next_end` as commit 5 wrote it (the reference: copy, `rate`, `_boundary`)."""
    if not nic.flows:
        return None
    fl = {s: [f[0], f[1]] for s, f in nic.flows.items()}
    t, n = nic.tl, len(nic.flows)
    while True:
        r = nic.rate(t, n)
        nxt = min([nic._boundary(t)] + [bs for _, bs in fl.values() if bs > t])
        best = None
        for s, (left, bs) in fl.items():
            if bs <= t:
                e = t + max(left, 0.0) / r
                if best is None or (e, s) < best:
                    best = (e, s)
        if best is not None and best[0] <= nxt:
            return best
        for f in fl.values():
            x = max(t, f[1])
            if nxt > x:
                f[0] -= r * (nxt - x)
        t = nxt


def _ref_advance(nic, t):
    """`NicPS.advance` as commit 5 wrote it."""
    if t <= nic.tl:
        return
    a = nic.tl
    while nic.flows and a < t:
        b = min(t, nic._boundary(a))
        r = nic.rate(a)
        for f in nic.flows.values():
            x = max(a, f[1])
            if b > x:
                f[0] -= r * (b - x)
        a = b
    nic.tl = t


def _ref_ends(nic):
    c = _twin(nic)
    out = {}
    while c.flows:
        t, s = _ref_next_end(c)
        _ref_advance(c, t)
        del c.flows[s]
        out[s] = t
    return out


def _twin(nic):
    c = NicPS(nic.law)
    c.tl, c.seq = nic.tl, nic.seq
    c.flows = {s: list(f) for s, f in nic.flows.items()}
    c.gets, c.puts = nic.gets.copy(), nic.puts.copy()
    return c


def test_the_fluid_is_the_same_bit_for_bit_and_its_cache_follows_every_change():
    import random

    rng = random.Random(3720)
    law = PSLaw(call_ps_c0_s=0.0002, call_ps_solo_bytes_per_s=20.3e9, call_ps_nic_bytes_per_s=30e9, call_ps_get_weight=1.5,
                call_ps_put_weight=0.5, call_ps_issue_hold_s=0.00015)
    for trial in range(300):
        nic = NicPS(law)
        nic.tl = rng.uniform(0.0, 1.0)
        for _ in range(rng.randrange(0, 12)):
            s = rng.uniform(nic.tl - 0.01, nic.tl + 0.05)
            (nic.gets if rng.random() < 0.6 else nic.puts).add(s, s + rng.uniform(0.0005, 0.03))
        for _ in range(rng.randrange(1, 14)):
            b = rng.choice([8386560.0, 4.0e6, 1.0e5])
            nic.flows[nic.seq] = [b * rng.uniform(0.0, 1.0), nic.tl + rng.uniform(-0.002, 0.003), nic.tl, None, 0, b]
            nic.seq += 1
        ref = _twin(nic)
        for step in range(8):
            assert nic.next_end() == _ref_next_end(ref)
            assert nic.next_end() == _ref_next_end(ref)  # the cached answer
            op = rng.randrange(5)
            if op == 0 and nic.flows:  # run to the next end and end it
                t, s = nic.next_end()
                nic.advance(t)
                _ref_advance(ref, t)
                del nic.flows[s], ref.flows[s]
            elif op == 1:  # a post
                t = nic.tl + rng.uniform(0.0, 0.002)
                nic.advance(t)
                _ref_advance(ref, t)
                b = rng.choice([8386560.0, 1.0e6])
                for x in (nic, ref):
                    x.flows[x.seq] = [b, t + law.call_ps_c0_s, t, None, 0, b]
                    x.seq += 1
            elif op == 2:  # a Store window learned
                s = nic.tl + rng.uniform(-0.005, 0.02)
                e = s + rng.uniform(0.0005, 0.02)
                for x in (nic, ref):
                    (x.gets if trial % 2 else x.puts).add(s, e)
            elif op == 3:  # windows forgotten
                f = nic.tl - rng.uniform(0.0, 0.01)
                for x in (nic, ref):
                    x.gets.forget_before(f)
                    x.puts.forget_before(f)
            else:  # the fluid runs on
                t = nic.tl + rng.uniform(0.0, 0.01)
                nic.advance(t)
                _ref_advance(ref, t)
            assert nic.tl == ref.tl and {s: f[:2] for s, f in nic.flows.items()} == {s: f[:2] for s, f in ref.flows.items()}
            assert nic.ends() == _ref_ends(ref)
