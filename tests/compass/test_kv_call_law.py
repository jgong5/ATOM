# SPDX-License-Identifier: MIT
"""``COMPASS_KV_CALL_GAP=1`` and ``COMPASS_KV_CALL_NIC_SHARE=1`` (#3720 COMBO2), both under ``COMPASS_KV_SERIAL_SLOTS=1``: a stage's
send-worker calls decided across its writes in the order their posts start (`settle_serial`), each non-final call's successor held
back by the per-call gap of the stage's write tasks in service, each call's bytes moved at the lower of a lone call's rate and the
NIC's capacity over the calls on it. E6's worker waits, frees and notices are unchanged; unset, nothing changes
(test_kv_serial_slots.py)."""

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
    SendWorkers,
    SerialServe,
    ServeModel,
    Wire,
    settle_serial,
)
from atom.compass.runner import overrides

# one call moves 4 bytes in 2 s plus 0.1 s; a write's first call gathers 0.5 s more
SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.2, writes=4)
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=1)
# gap = 0.1 + 0.05 w (K 1, c1 1, c2 0); a call of 4 bytes alone 0.1 + 4 / 4 = 1.1 s, beside one other 0.1 + 4 x 2 / 6, two 0.1 + 2
LAW = CallLaw(gap_g0_s=0.1, gap_g1_s=0.05, gap_k_s=1.0, gap_c1_s=1.0, gap_c2_s=0.0, call_c0_s=0.1,
              call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
FLAT = CallLaw(gap_g0_s=0.1, gap_g1_s=0.0, gap_k_s=1.0, gap_c1_s=0.0, gap_c2_s=0.0, call_c0_s=0.1,
               call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
ENVS = (connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV,
        overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD, "COMPASS_KV_SERVE_SHARE_NIC", stage_stream.LAUNCHED_ENV,
        transfer.CALL_GAP, transfer.CALL_NIC_SHARE, transfer.CALL_LAW)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def law_file(tmp_path, law=LAW, drop=None):
    doc = {"law": {f: getattr(law, f) for f in ("gap_g0_s", "gap_g1_s", "gap_k_s", "gap_c1_s", "gap_c2_s", "call_c0_s",
                                                "call_solo_bytes_per_s", "call_nic_bytes_per_s")}, "provenance": "test"}
    if drop:
        del doc["law"][drop]
    p = tmp_path / "law.json"
    p.write_text(json.dumps(doc))
    return str(p)


# -- the switches ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("env", [transfer.CALL_GAP, transfer.CALL_NIC_SHARE])
def test_the_switches_and_their_refusals(clean, tmp_path, env):
    assert connector.call_law_check(True, SERVE, True) is None  # both unset: nothing
    clean.setenv(env, "0")
    assert connector.call_law_check(True, SERVE, True) is None
    clean.setenv(env, "1")
    assert connector.call_law_check(True, SERVE, False) is None  # decode: inert
    assert connector.call_law_check(True, None, True) is None  # no stage serving: inert
    with pytest.raises(ValueError, match="COMPASS_KV_SERIAL_SLOTS"):
        connector.call_law_check(False, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_LAW"):
        connector.call_law_check(True, SERVE, True)
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path))
    assert connector.call_law_check(True, SERVE, True) == LAW
    clean.setenv(transfer.CALL_LAW, law_file(tmp_path, drop="call_nic_bytes_per_s"))
    with pytest.raises(ValueError, match="states no call_nic_bytes_per_s"):
        connector.call_law_check(True, SERVE, True)


def test_a_law_file_is_whole_and_sane(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"gap_g0_s": 1}))
    with pytest.raises(ValueError, match="no 'law' object"):
        CallLaw.load(str(p))
    with pytest.raises(ValueError, match="under one call's rate"):
        CallLaw(0.1, 0.0, 1.0, 0.0, 0.0, 0.1, 4.0, 3.0)
    with pytest.raises(ValueError, match="must not be negative"):
        CallLaw(-0.1, 0.0, 1.0, 0.0, 0.0, 0.1, 4.0, 6.0)
    with pytest.raises(ValueError, match="must be positive"):
        CallLaw(0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 4.0, 6.0)


def test_the_law(tmp_path):
    assert LAW.gap(0) == pytest.approx(0.1) and LAW.gap(3) == pytest.approx(0.25)
    hm4 = CallLaw(0.000378, 0.000273, 0.020836, 0.0009456, 0.0008898, 0.000222, 20.0e9, 26.7e9)
    assert hm4.gap(1) * 1e3 == pytest.approx(0.378 + 0.273 * (0.9456 + 0.8898) / 20.836)
    assert LAW.call(4, 1) == pytest.approx(1.1)  # alone: the lone call's rate
    assert LAW.call(4, 2) == pytest.approx(0.1 + 4 * 2 / 6)  # two: the NIC's capacity over them
    assert LAW.call(2, 3) == pytest.approx(0.1 + 1.0)


def test_the_wire_counts_spans_at_an_instant_and_forgets_exactly():
    w = Wire()
    for s, e in ((0.0, 2.0), (1.0, 3.0), (2.5, 4.0)):
        w.add(s, e)
    assert [w.count(t) for t in (0.0, 1.0, 2.0, 2.5, 3.5, 4.0)] == [1, 2, 1, 2, 1, 0]
    w.forget_before(2.2)
    assert len(w) == 2 and [w.count(t) for t in (2.5, 3.5, 4.0)] == [2, 1, 0]


# -- settle_serial -----------------------------------------------------------------------------------------------------


def job(serve, a, nbytes, workers, launched=lambda e: e):
    return SerialServe(serve, a, nbytes, workers, connector.SERIAL_WORKERS, launched)


def test_the_gap_falls_only_between_the_calls_of_one_write():
    j = job(dataclasses.replace(SERVE, writes=2), 0.0, 24, [1, 2])
    j.log = []
    settle_serial([j], 100.0, False, FLAT, True, False, Wire(), Wire(), 16)
    assert j.advance(100.0) == pytest.approx(7.0)  # 0.5 + 2.1, +0.1, 2.1, +0.1, 2.1: no gap before the first, none after the last
    assert sorted(round(x, 9) for span in j.log for x in span) == sorted([0.5, 2.6, 2.7, 4.8, 4.9, 7.0] * 2)
    assert j.gapped == [pytest.approx(0.2)] * 2 and j.calls == [3, 3]
    assert dict(j.ended()) == {0: pytest.approx(7.0), 1: pytest.approx(7.0)}


def test_the_gap_reads_the_write_tasks_in_service_at_the_call_s_end():
    a, b, c = job(ONE, 0.0, 8, [1]), job(ONE, 1.0, 12, [2]), job(ONE, 10.0, 4, [3])
    spans = Wire()
    settle_serial([a, b, c], 100.0, False, LAW, True, False, Wire(), spans, 16)
    # a: call 0.5-2.6, tasks a + b (started at 1.0) = 2 -> gap 0.2; its last 2.8-4.9
    # b: call 1.5-3.6, tasks 2 -> 0.2; 3.8-5.9, a decided and ended at 4.9, c not started -> 1 -> 0.15; 6.05-8.15
    assert a.advance(100.0) == pytest.approx(4.9) and b.advance(100.0) == pytest.approx(8.15)
    assert a.wsum == [2] and b.wsum == [3] and c.wsum == [0] and c.advance(100.0) == pytest.approx(12.6)
    assert spans.count(5.0) == 1 and spans.count(10.5) == 1  # b, then c
    capped = job(ONE, 0.0, 8, [1]), job(ONE, 1.0, 12, [2])
    settle_serial(list(capped), 100.0, False, LAW, True, False, Wire(), Wire(), 1)
    assert capped[0].wsum == [1] and capped[1].wsum == [2]  # the pool's cap


def test_calls_share_the_nic_with_the_calls_on_it_at_their_start():
    a, b, c, d = job(ONE, 0.2, 4, [2]), job(ONE, 0.0, 4, [1]), job(ONE, 0.3, 4, [3]), job(ONE, 2.0, 4, [4])
    wire = Wire()
    settle_serial([a, b, c, d], 100.0, False, LAW, False, True, wire, Wire(), 16)  # decided in post order: b, a, c, d
    assert b.advance(100.0) == pytest.approx(0.5 + 1.1)  # alone
    assert a.advance(100.0) == pytest.approx(0.7 + 0.1 + 8 / 6)  # b on the wire
    assert c.advance(100.0) == pytest.approx(0.8 + 2.1)  # b and a
    assert d.advance(100.0) == pytest.approx(2.5 + 0.1 + 8 / 6)  # c still on it at 2.5 (ends 2.9): two
    assert [j.nsum for j in (b, a, c, d)] == [[1], [2], [3], [2]] and len(wire) == 4


def test_a_serialized_worker_still_waits_the_queue_ahead():
    j = job(SERVE, 0.0, 16, [0, 1, 6, 7], lambda e: e + 0.25)
    settle_serial([j], 10.0, False, LAW, True, True, Wire(), Wire(), 16)
    # the free writes post at 0.5 (one, then two on the NIC), the serialized ones at 0.75 beside them (three, then four)
    assert j.waited == [pytest.approx(0.25), 0.0, pytest.approx(0.25), 0.0] and j.long == [0] * 4
    ends = [w[0] for w in j.writes]
    assert ends == [pytest.approx(0.75 + 2.1), pytest.approx(1.6), pytest.approx(0.75 + 0.1 + 16 / 6),
                    pytest.approx(0.5 + 0.1 + 8 / 6)]
    assert j.nsum == [3, 1, 4, 2]
    assert j.advance(10.0) == pytest.approx(max(ends)) and sorted(dict(j.ended())) == [0, 1, 2, 3]


def test_a_zero_law_decides_as_e6_does():
    tl = StageTimeline()
    tl.add(0.0, 1.0, 0.0, 2.0)
    tl.add(1.0, 2.0, 2.0, 6.0)
    zero = CallLaw(0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 2.0, 2.0)
    base = [job(SERVE, a, 40, [0, 1, 6, 7], tl.launched) for a in (0.0, 0.3)]
    for j in base:
        j.advance(100.0)
    new = [job(SERVE, a, 40, [0, 1, 6, 7], tl.launched) for a in (0.0, 0.3)]
    settle_serial(new, 100.0, False, zero, True, False, Wire(), Wire(), 16)
    for x, y in zip(base, new):
        assert y.advance(100.0) == x.done and y.writes == x.writes and y.waited == x.waited and y.long == x.long


def test_only_the_calls_asked_by_until_are_decided():
    j = job(ONE, 0.0, 8, [1])
    settle_serial([j], 2.6, True, FLAT, True, False, Wire(), Wire(), 16)  # before the horizon 2.6: the first call only
    assert j.calls == [1] and j.open_asks() == [pytest.approx(2.7)] and j.advance(2.6, before=True) is None
    settle_serial([j], 2.7, False, FLAT, True, False, Wire(), Wire(), 16)
    assert j.calls == [2] and j.advance(2.7) == pytest.approx(4.8)


# -- a serving stage ---------------------------------------------------------------------------------------------------


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


class Stage(SimpleNamespace):
    """weak-referenceable and hashable by identity, for `connector._SERVING`."""

    __hash__ = object.__hash__


def stage(cap, stage_no=1, pp=4, now=-1.0, serve=SERVE, law=FLAT, gap=True, nic=False):
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": Sent(), "B": Sent()},
               _latency_s=0.01, _stage=stage_no, _pp_size=pp, _serve=serve,
               _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * pp,
               _calls=[], _rt=SimpleNamespace(now=now), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=law, _call_gap=gap, _call_nic=nic, _wire=Wire(),
               _wspans=Wire(), _call_said=False)
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._write_requests = lambda: iter(())
    return cls, st


@pytest.mark.parametrize("stage_no,pp", [(0, 1), (0, 2), (1, 2), (0, 4), (3, 4)])
def test_every_stage_gaps_its_calls_the_last_included(clean, stage_no, pp):
    cls, st = stage(16, stage_no, pp)
    cls.served_forward(st, (-1.0, -0.99, -1.0, 10.0))  # worker 0's slots wait the 10 s queued ahead
    cls._serve_take(st, "A", 1, 0.0, 32)  # 8 bytes a write: two calls each
    cls._serve_settle(st, 12.7)  # every call asked by then
    done = dict(st._done_socks["A"].msgs)
    # worker 0: 10.5-12.6, +0.1, 12.7-14.8; the others 0.5-2.6, +0.1, 2.7-4.8
    assert done[1] == pytest.approx(14.8 + 0.01) and st._jobs == []
    assert sorted(e for e, _ in st._pool_ends) == [pytest.approx(4.8)] * 3 + [pytest.approx(14.8)]
    assert st._call_said and len(st._wire) == 2 and len(st._wspans) == 1  # those ended before 12.7 - 5 s forgotten


def test_the_stage_shares_its_nic_across_transfers(clean):
    cls, st = stage(16, law=LAW, gap=False, nic=True)
    cls._serve_take(st, "A", 1, 0.0, 16)  # four writes, one call each, all posted at 0.5
    cls._serve_settle(st, 0.5)
    done = dict(st._done_socks["A"].msgs)
    # posted together: 1, 2, 3, 4 on the NIC -> 1.1, 0.1 + 8/6, 0.1 + 12/6, 0.1 + 16/6
    assert done[1] == pytest.approx(0.5 + 0.1 + 16 / 6 + 0.01)
    assert sorted(e for e, _ in st._pool_ends) == pytest.approx([1.6, 0.6 + 8 / 6, 2.6, 0.6 + 16 / 6])


def test_unset_the_stage_serves_as_e6_did(clean, monkeypatch):
    cls, st = stage(8, law=None)
    monkeypatch.setattr(connector, "settle_serial", lambda *a, **k: pytest.fail("settle_serial under unset switches"))
    st._serial_tl.add(-1.0, -0.99, -1.0, 10.0)
    for i in range(3):
        cls._serve_take(st, "A", i, 0.0, 16)
    cls._serve_settle(st, 0.5)
    (job3, *_), = [j for j in st._jobs if j[2] == 2]
    assert job3.a == pytest.approx(2.6) and job3.workers == [1, 2, 3, 4]  # E6's numbers (test_kv_serial_slots)
