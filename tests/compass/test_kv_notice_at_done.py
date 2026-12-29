# SPDX-License-Identifier: MIT
"""``COMPASS_KV_NOTICE_AT_DONE=1`` (#3720 L5), under ``COMPASS_KV_SERIAL_SLOTS=1`` and the call law: a serving stage's LP clock
stops at its next transfer's end were nothing new to come (`transfer.first_done`, `LPRuntime.stop_fn` / `on_stop`) and inside a
TAR at most every serve_gather_s + call_c0_s (`stop_every`), where it takes its write requests and decides, so each write-done
notice leaves at its transfer's end; the calls are decided as COMBO2 decides them. Unset, nothing changes."""

import collections
import functools
import math
import pickle
import queue
import threading
from types import SimpleNamespace

import pytest

from atom.compass.clock import LpId, single_engine_table
from atom.compass.kv import connector, stage_stream, transfer
from atom.compass.kv.stage_stream import StageTimeline
from atom.compass.kv.transfer import CallLaw, DeviceQueue, SendWorkers, SerialServe, ServeModel, Wire, first_done, settle_serial
from atom.compass.runner import overrides
from atom.utils.clock import LPRuntime

SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.2, writes=4)
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=1)
LAW = CallLaw(gap_g0_s=0.1, gap_g1_s=0.05, gap_k_s=1.0, gap_c1_s=1.0, gap_c2_s=0.0, call_c0_s=0.1,
              call_solo_bytes_per_s=4.0, call_nic_bytes_per_s=6.0)
ENVS = (connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV,
        overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD, "COMPASS_KV_SERVE_SHARE_NIC", stage_stream.LAUNCHED_ENV,
        transfer.CALL_GAP, transfer.CALL_NIC_SHARE, transfer.CALL_LAW, connector.NOTICE_AT_DONE)
INF = math.inf


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


# -- the switch --------------------------------------------------------------------------------------------------------


def test_the_switch_and_its_refusals(clean):
    check = connector.notice_at_done_check
    assert check(True, LAW, SERVE, True) is False  # unset: nothing
    clean.setenv(connector.NOTICE_AT_DONE, "0")
    assert check(True, LAW, SERVE, True) is False
    clean.setenv(connector.NOTICE_AT_DONE, "1")
    assert check(True, LAW, SERVE, False) is False  # decode: inert
    assert check(True, LAW, None, True) is False  # no stage serving: inert
    with pytest.raises(ValueError, match="COMPASS_KV_SERIAL_SLOTS"):
        check(False, LAW, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_GAP"):
        check(True, None, SERVE, True)
    assert check(True, LAW, SERVE, True) is True


def test_no_write_ends_before_the_take_interval_after_its_request():
    every = connector.notice_take_every(SERVE, LAW)
    assert every == pytest.approx(0.5 + 0.1)  # gather + the call's fixed part
    for nbytes in (1, 4, 16, 64):
        j = job(SERVE, 0.0, nbytes, [1, 2, 3, 4])
        settle_serial([j], 100.0, False, LAW, True, True, Wire(), Wire(), 16)
        assert min(w[0] for w in j.writes) > every


# -- the LP's stop hook ------------------------------------------------------------------------------------------------

ENGINE = LpId("engine")
REQ = "frontend->engine:request#dp0"


class FakeConn:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return self.replies.pop(0)


def _runtime(*replies, offering=False):
    table = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)
    if offering:
        table.mark_offering(REQ)
    jobs = queue.Queue()

    def loop():
        while True:
            fn, box = jobs.get()
            try:
                box.put((True, fn()))
            except Exception as e:  # noqa: BLE001
                box.put((False, e))

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()

    def call(fn, *args):
        box = queue.Queue()
        jobs.put((lambda: fn(*args), box))
        ok, value = box.get(timeout=10)
        if not ok:
            raise value
        return value

    return LPRuntime(ENGINE, table, FakeConn(*replies), owner=thread), call


def _asks(rt):
    return [(m[0], m[1]) for m in rt.conn.sent]


def test_unset_a_tar_is_one_round_and_nothing_is_called():
    rt, call = _runtime((10.2, {}))
    call(rt.advance_to, 10.2)
    assert _asks(rt) == [("TAR", 10.2)] and rt.now == 10.2 and rt.stop_every == INF


def test_a_tar_stops_at_most_every_stop_every_to_take():
    a = 10.0 + 0.1
    b = a + 0.1
    rt, call = _runtime((a, {}), (b, {}), (10.25, {}))  # a TAR is granted exactly what it asked
    seen = []
    rt.stop_fn = lambda: INF
    rt.on_stop = seen.append
    rt.stop_every = 0.1
    rt.now = 10.0
    call(rt.advance_to, 10.25)
    asks = _asks(rt)
    assert [k for k, _ in asks] == ["TAR"] * 3 and [t for _, t in asks] == pytest.approx([10.1, 10.2, 10.25])
    assert seen == [a, b] and rt.now == 10.25


def test_a_tar_past_the_next_stop_is_asked_to_the_stop_first_and_decides_there():
    rt, call = _runtime((10.1, {}), (10.2, {}))
    stops, seen = [10.1], []
    rt.stop_fn = lambda: stops[0] if stops else INF
    rt.on_stop = lambda now: (seen.append(now), stops.clear())
    call(rt.advance_to, 10.2)
    assert _asks(rt) == [("TAR", 10.1), ("TAR", 10.2)] and seen == [10.1] and rt.now == 10.2


def test_a_tar_granted_short_at_an_offering_arrival_decides_there_and_asks_again():
    rt, call = _runtime((10.05, {REQ: [(0, 10.05)]}), (10.2, {}), offering=True)
    rt.check_arrival(REQ, 10.05, 0)
    seen = []
    rt.stop_fn = lambda: INF
    rt.on_stop = seen.append
    handler = threading.Thread(target=lambda: _take(rt, REQ), daemon=True)
    handler.start()
    call(rt.advance_to, 10.2)
    assert _asks(rt) == [("TAR", 10.2), ("TAR", 10.2)] and seen == [10.05] and rt.now == 10.2


def _take(rt, ch):
    wake = rt.my_wakeup()
    rt.back_at_wait_point()
    while True:
        wake.clear()
        with rt.lock:
            pending = rt.released[ch] - rt.handled[ch]
        if pending:
            break
        wake.wait()
    rt.handed_over(ch, min(pending))
    rt.back_at_wait_point()


def test_a_ner_stops_at_each_stop_and_returns_only_as_the_call_it_stands_for():
    rt, call = _runtime((10.1, {}), (10.3, {}), (11.0, {}))
    stops, seen = [10.1, 10.3], []
    rt.stop_fn = lambda: stops[0] if stops else INF
    rt.on_stop = lambda now: (seen.append(now), stops.pop(0))
    assert call(rt.next_event, 11.0) == 11.0
    assert _asks(rt) == [("NER", 10.1), ("NER", 10.3), ("NER", 11.0)] and seen == [10.1, 10.3]


def test_a_ner_returns_at_a_release_before_the_stop():
    rt, call = _runtime((10.05, {REQ: [(0, 10.05)]}))
    rt.check_arrival(REQ, 10.05, 0)
    seen = []
    rt.stop_fn = lambda: 10.1
    rt.on_stop = seen.append
    handler = threading.Thread(target=lambda: _take(rt, REQ), daemon=True)
    handler.start()
    assert call(rt.next_event, INF) == 10.05
    assert _asks(rt) == [("NER", 10.1)] and seen == [10.05]


# -- the projection ----------------------------------------------------------------------------------------------------


def job(serve, a, nbytes, workers, launched=lambda e: e):
    return SerialServe(serve, a, nbytes, workers, connector.SERIAL_WORKERS, launched)


def test_first_done_is_the_end_settle_serial_decides_and_changes_nothing():
    a, b = job(ONE, 0.0, 8, [1]), job(ONE, 1.0, 12, [2])
    wire, spans = Wire(), Wire()
    settle_serial([a, b], 1.0, False, LAW, True, True, wire, spans, 16)  # a's first call decided
    before = ([list(w) for w in a.writes], [list(w) for w in b.writes], a.calls[:], len(wire), len(spans))
    got = first_done([a, b], 1.0, LAW, True, True, wire, spans, 16)
    after = ([list(w) for w in a.writes], [list(w) for w in b.writes], a.calls[:], len(wire), len(spans))
    assert after == before
    settle_serial([a, b], 100.0, False, LAW, True, True, wire, spans, 16)
    assert got == pytest.approx(min(a.advance(100.0), b.advance(100.0)))
    assert first_done([a, b], 1.0, LAW, True, True, Wire(), Wire(), 16) == INF  # nothing left to decide


def test_first_done_with_writes_is_the_earliest_write_end_and_after_bounds_it():
    j = job(SERVE, 0.0, 32, [1, 2, 3, 4])
    k = job(SERVE, 0.0, 32, [1, 2, 3, 4])
    settle_serial([k], 100.0, False, LAW, True, True, Wire(), Wire(), 16)
    ends = sorted(w[0] for w in k.writes)
    assert first_done([j], 0.0, LAW, True, True, Wire(), Wire(), 16, writes=True) == pytest.approx(ends[0])
    assert first_done([j], 0.0, LAW, True, True, Wire(), Wire(), 16) == pytest.approx(ends[-1])
    assert first_done([j], ends[-1], LAW, True, True, Wire(), Wire(), 16) == INF


# -- a serving stage ---------------------------------------------------------------------------------------------------


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


class Stage(SimpleNamespace):
    __hash__ = object.__hash__


def stage(cap=16, stage_no=1, pp=4, now=0.0, serve=SERVE, law=LAW):
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _tasks=None, _done_socks={"A": Sent()},
               _latency_s=0.01, _stage=stage_no, _pp_size=pp, _serve=serve, _dp_rank=0, _aborted=set(),
               _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * pp,
               _calls=[], _rt=SimpleNamespace(now=now), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0, _call_law=law, _call_gap=True, _call_nic=True, _wire=Wire(),
               _wspans=Wire(), _call_said=False, _notice=True, _stop_at=None, _stop_of=None, _stops=[0, 0], _pending=[])
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll", "_serve_take", "_next_stop",
                 "_at_stop"):
        setattr(st, name, functools.partial(getattr(cls, name), st))

    def requests():
        while st._pending:
            yield "A", st._pending.pop(0)

    st._write_requests = requests
    return cls, st


def _oracle(takes):
    """The notices' ends (transfer -> end) were every request in `takes`, ``(t, request)``, taken at `t` and the
    stage then let decide everything at once."""
    cls, st = stage()
    got = {}
    for t, r in takes:
        st._rt.now = t
        st._pending.append(r)
        st._at_stop(t)
        got.update((tid, job) for job, _, tid, _ in st._jobs)
        got.update((k, at - 0.01) for k, at in st._done_socks["A"].msgs)  # decided at the take: sent at its end
    st._rt.now = 100.0
    cls._serve_settle(st, 100.0)
    return {k: v.done if isinstance(v, SerialServe) else v for k, v in got.items()}


def test_a_request_taken_at_its_arrival_leaves_its_notice_at_its_end():
    req = (7, 32, 0.3, 0)  # transfer 7, 32 bytes: four writes of two calls each, arrived at 0.3
    end = _oracle([(0.3, req)])[7]
    cls, st = stage()
    st._rt.now = 0.3
    st._pending.append(req)
    st._at_stop(0.3)  # the arrival's grant: taken there; its first calls, asked at 0.3, decided
    (job, *_), = st._jobs
    assert st._done_socks["A"].msgs == [] and job.calls == [1, 1, 1, 1]
    stop = st._next_stop()
    assert stop == pytest.approx(end) and 0.3 < stop < INF  # projected = what deciding everything gives
    st._rt.now = stop
    st._at_stop(stop)
    assert job.done == pytest.approx(stop) and st._done_socks["A"].msgs == [(7, pytest.approx(stop + 0.01))]
    assert st._jobs == [] and st._stops[0] == 2 and st._next_stop() == INF


def test_the_stop_is_projected_again_once_the_stage_s_state_changes():
    first, second = (1, 32, 0.0, 0), (2, 16, 0.2, 0)
    alone = _oracle([(0.0, first)])
    both = _oracle([(0.0, first), (0.2, second)])
    cls, st = stage()
    st._pending.append(first)
    st._at_stop(0.0)
    assert st._next_stop() == pytest.approx(alone[1])
    st._rt.now = 0.2
    st._pending.append(second)
    st._at_stop(0.2)  # its calls now share the NIC: the next stop is projected again
    while (stop := st._next_stop()) < INF:
        st._rt.now = stop
        n = len(st._done_socks["A"].msgs)
        st._at_stop(stop)
        assert all(at >= stop + 0.01 - 1e-12 for _, at in st._done_socks["A"].msgs[n:])  # none sent into the past
    sent = {k: at - 0.01 for k, at in st._done_socks["A"].msgs}
    # every notice leaves at its transfer's end, as deciding everything at once gives it
    assert sent.keys() == {1, 2} and all(sent[k] == pytest.approx(both[k]) for k in (1, 2))
    assert both[1] != pytest.approx(alone[1])  # the second transfer moved the first's end
