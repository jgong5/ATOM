# SPDX-License-Identifier: MIT
"""``COMPASS_KV_HELPER_HOST=1`` (#3720 item 82, RULE82), under ``COMPASS_KV_SERIAL_SLOTS=1``, ``COMPASS_KV_CALL_GAP=1`` and
``COMPASS_KV_CALL_NIC_PS=1``: a send worker's host time by m = the stage's writes in service less its calls on the wire -- the
first call's host head excess, the per-call gap on m (replacing the call law's gap on the writes in service), and the write's tail
(write-done at end + A, the worker free at end + A + B). Unset, nothing changes (test_kv_call_nic_ps.py and the others)."""

import collections
import dataclasses
import functools
import json
import math
import pickle
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, helper_host, stage_stream, transfer
from atom.compass.kv.helper_host import HELPER_HOST, HelperHost, size_of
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
)
from atom.compass.runner import overrides

ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=1)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1,
               call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
BASE = {"gap_k_s": 1.0, "gap_c1_s": 1.0, "gap_c2_s": 0.0}  # the gap's shape: g0 + g1 m
BINS = [[1, 2], [3, 4], [5, 6], [7, 9], [10, 13], [14, 16]]
ENVS = (connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, stage_stream.LAUNCHED_ENV, transfer.CALL_GAP,
        transfer.CALL_NIC_SHARE, transfer.CALL_LAW, transfer.CALL_NIC_PS, connector.NOTICE_AT_DONE, HELPER_HOST)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def doc(head=0.0, a=0.0, b=0.0, g0=0.1, g1=0.0, m_fixed=None, **over):
    d = {"m_bins": BINS, "head_excess_s": {s: [head] * 6 for s in ("1", "2-8", "9+")},
         "tail_a_s": {s: [a] * 6 for s in ("1", "2-8", "9+")}, "tail_b_s": {s: [b] * 6 for s in ("1", "2-8", "9+")},
         "gap_m_g0_s": g0, "gap_m_g1_s": g1, "m_fixed": m_fixed}
    d.update(over)
    return d


def hh(**kw):
    return HelperHost(doc(**kw), BASE)


def job(serve, a, nbytes, workers, law=None):
    j = SerialServe(serve, a, nbytes, workers, connector.SERIAL_WORKERS, lambda e: e)
    if law is not None:
        j.hh, j.hh_b = law, [0.0] * len(j.writes)
    return j


def settle(jobs, until=100.0, nic=None, gap=True, spans=None):
    nic = nic or NicPS(PS)
    settle_ps(jobs, until, False, FLAT, gap, nic, spans if spans is not None else Wire(), 16)
    return nic


# -- the law -----------------------------------------------------------------------------------------------------------


def test_the_law_reads_and_refuses(tmp_path):
    h = hh(head=0.3, a=0.2, b=0.05, g0=0.2, g1=0.01)
    assert h.bin(1) == 0 and h.bin(2) == 0 and h.bin(3) == 1 and h.bin(8) == 3 and h.bin(16) == 5 and h.bin(40) == 5
    assert h.bin(0) == 0 and h.bin(5.23) == 2 and h.bin(3.74) == 1
    assert size_of(1) == "1" and size_of(2) == "2-8" and size_of(8) == "2-8" and size_of(9) == "9+"
    assert h.head(1, 1) == 0.3 and h.tail(70, 15) == (0.2, 0.05) and h.gap(3) == pytest.approx(0.2 + 0.03)
    with pytest.raises(ValueError, match="tile"):
        HelperHost(doc(m_bins=[[1, 2], [4, 5]]), BASE)
    with pytest.raises(ValueError, match="must state sizes"):
        HelperHost(doc(tail_a_s={"1": [0.0] * 6}), BASE)
    with pytest.raises(ValueError, match="must not be negative"):
        HelperHost(doc(b=-0.1), BASE)
    with pytest.raises(ValueError, match="finite second"):
        HelperHost(doc(g1=float("nan")), BASE)
    with pytest.raises(ValueError, match="m_fixed"):
        HelperHost(doc(m_fixed={"head": 2.0}), BASE)
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": BASE}))
    with pytest.raises(ValueError, match="no 'helper_host' object"):
        HelperHost.load(str(p))
    p.write_text(json.dumps({"law": BASE, "helper_host": doc(g0=0.25)}))
    assert HelperHost.load(str(p)).gap(1) == 0.25


def test_the_placebo_reads_every_lookup_at_its_fixed_m():
    h = HelperHost(doc(m_fixed={"gap": 3.75, "head": 5.23, "tail": 3.74}, g0=0.1, g1=0.01,
                       head_excess_s={s: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] for s in ("1", "2-8", "9+")}), BASE)
    assert h.gap(1) == h.gap(16) == pytest.approx(0.1 + 0.0375)
    assert h.head(1, 1) == h.head(1, 16) == 0.2  # 5.23 -> bin 5-6
    assert h.tail(70, 16) == h.tail(70, 1)


def test_the_switch_and_its_refusals(clean, tmp_path):
    st = SimpleNamespace(is_producer=True, _serve=ONE, _pool_cap=16, _serial=SendWorkers(16), _call_law=FLAT, _call_gap=True,
                         _nic=NicPS(PS), _stage=2)
    assert connector.helper_host_check(st) is None  # unset: nothing
    clean.setenv(HELPER_HOST, "0")
    assert connector.helper_host_check(st) is None
    clean.setenv(HELPER_HOST, "1")
    assert connector.helper_host_check(SimpleNamespace(**(st.__dict__ | {"is_producer": False}))) is None  # decode: inert
    with pytest.raises(ValueError, match="COMPASS_KV_SERIAL_SLOTS"):
        connector.helper_host_check(SimpleNamespace(**(st.__dict__ | {"_serial": None})))
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_GAP"):
        connector.helper_host_check(SimpleNamespace(**(st.__dict__ | {"_call_gap": False})))
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_NIC_PS"):
        connector.helper_host_check(SimpleNamespace(**(st.__dict__ | {"_nic": None})))
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": BASE, "helper_host": doc(m_fixed={"gap": 3.75, "head": 5.23, "tail": 3.74})}))
    clean.setenv(transfer.CALL_LAW, str(p))
    got = connector.helper_host_check(st)
    assert isinstance(got, HelperHost) and got.m_fixed == {"gap": 3.75, "head": 5.23, "tail": 3.74}


# -- the fluid ---------------------------------------------------------------------------------------------------------


def test_a_zero_law_decides_as_the_unset_code():
    # head excess 0, no tail and the call law's own flat gap: the switch moves nothing
    def run(law):
        jobs = [job(ONE, 0.0, 8, [1], law), job(ONE, 0.1, 12, [2], law), job(ONE, 0.3, 4, [3], law)]
        settle(jobs)
        return [j.advance(100.0) for j in jobs], [list(w) for j in jobs for w in j.writes], [j.gapped for j in jobs]
    assert run(hh(g0=0.1, g1=0.0)) == run(None)


def test_the_first_call_posts_the_head_excess_later_and_the_tail_follows_the_last_call():
    j = job(ONE, 0.0, 4, [1], hh(head=0.3, a=0.2, b=0.05))
    spans = Wire()
    settle([j], spans=spans)
    end = 0.5 + 0.3 + 0.1 + 1.0  # gather 0.5 + host excess 0.3, then c0 0.1 and 4 B alone at 4 B/s
    assert j.advance(100.0) == pytest.approx(end + 0.25)  # the write ends (its worker frees) after A + B
    assert j.notice_at() == pytest.approx(end + 0.2) and j.hh_b == [0.05]  # its write-done leaves after A
    assert spans.count(end + 0.24) == 1 and spans.count(end + 0.26) == 0  # in service through its tail


def test_the_gap_reads_m_the_writes_in_service_less_the_calls_on_the_wire():
    seen = []

    class Rec(HelperHost):
        def gap(self, m):
            seen.append(m)
            return 0.1

    law = Rec(doc(), BASE)
    a, b = job(ONE, 0.0, 8, [1], law), job(ONE, 0.0, 8, [2], law)  # two 2-call writes, posted together at 0.5
    settle([a, b])
    # the two first calls end together: the first decided still sees the other on the wire (2 in service - 1) = 1, the second 2;
    # the call law's own gap would read 2 writes in service for both
    assert seen[:2] == [1, 2]


def test_the_first_call_head_reads_m_at_its_ask():
    seen = []

    class Rec(HelperHost):
        def head(self, calls, m):
            seen.append((calls, m))
            return 0.0

    law = Rec(doc(), BASE)
    a = job(ONE, 0.0, 40, [1], law)
    nic = settle([a], until=0.9)  # a's first call posted at 0.5, on the wire to 1.6
    b = job(ONE, 1.0, 4, [2], law)  # taken later (a later pass), asking at 1.0
    settle([a, b], nic=nic)
    # m is read from the fluid as the pass knows it: a alone at its ask; b: 2 in service - a's call on the wire
    assert seen == [(10, 1), (1, 1)]


def test_first_done_projects_on_copies_with_their_own_b():
    law = hh(a=0.2, b=0.05)
    jobs = [job(ONE, 0.0, 8, [1], law), job(ONE, 0.1, 4, [2], law)]
    nic = NicPS(PS)
    settle(jobs, until=0.7, nic=nic)
    before = ([list(w) for j in jobs for w in j.writes], [list(j.hh_b) for j in jobs])
    w_end = first_done(jobs, 0.7, FLAT, True, False, Wire(), Wire(), 16, writes=True, ps=nic)
    t_end = first_done(jobs, 0.7, FLAT, True, False, Wire(), Wire(), 16, ps=nic)
    assert ([list(w) for j in jobs for w in j.writes], [list(j.hh_b) for j in jobs]) == before
    settle(jobs, until=100.0, nic=nic)
    assert w_end == pytest.approx(min(j.advance(100.0) for j in jobs))  # a worker frees at its write's end
    assert t_end == pytest.approx(min(j.notice_at() for j in jobs))  # a transfer's notice: before its workers' B


# -- a serving stage ---------------------------------------------------------------------------------------------------


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def stage(cap, law=None):
    cls = connector.SimulatedKVConnectorScheduler
    serve = dataclasses.replace(ONE, writes=4)
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": Sent()},
               _latency_s=0.01, _stage=1, _pp_size=4, _serve=serve, _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * 4,
               _calls=[], _rt=SimpleNamespace(now=-1.0), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=FLAT, _call_gap=True, _call_nic=False, _wire=Wire(),
               _wspans=Wire(), _call_said=False, _nic=NicPS(PS), _hh=law)
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._write_requests = lambda: iter(())
    return cls, st


def test_the_stage_sends_the_write_done_after_a_and_frees_the_workers_after_b(clean):
    cls, st = stage(16, hh(a=0.2, b=0.05))
    cls._serve_take(st, "A", 1, 0.0, 16)  # four writes of 4 B, one call each, all posted at 0.5
    (j, *_), = st._jobs
    assert j.hh is st._hh and j.hh_b == [0.0] * 4
    end = 0.6 + 16 / 6  # four calls at 1.5 B/s each, ending together
    cls._serve_settle(st, end + 0.2)  # where COMPASS_KV_NOTICE_AT_DONE's stop lands (first_done: the notice)
    assert dict(st._done_socks["A"].msgs)[1] == pytest.approx(end + 0.2 + 0.01)  # write-done at end + A (+ the latency)
    assert sorted(e for e, _ in st._pool_ends) == pytest.approx([end + 0.25] * 4)  # workers free at end + A + B


def test_unset_the_stage_serves_as_before(clean):
    cls, st = stage(16, None)
    cls._serve_take(st, "A", 1, 0.0, 16)
    (j, *_), = st._jobs
    assert j.hh is None and not hasattr(j, "hh_b")
    end = 0.6 + 16 / 6
    cls._serve_settle(st, end)
    assert dict(st._done_socks["A"].msgs)[1] == pytest.approx(end + 0.01)
    assert sorted(e for e, _ in st._pool_ends) == pytest.approx([end] * 4)
