# SPDX-License-Identifier: MIT
"""``COMPASS_KV_SERIAL_SLOTS=1`` (#3720 E6): the send pool's threads as CPython 3.12 runs a ThreadPoolExecutor (created on demand,
idle ones FIFO with the drain's tail rotation), the staging slots of workers {0, 6, 10, 14} waiting the complete-view queue ahead,
the others none, each write until its own end in the pool and in `pd_tasks`, and the write-done notice at the transfer's end,
decided at each forward's price. Unset, nothing changes (test_kv_send_pool.py)."""

import collections
import functools
import math
import pickle
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, stage_stream
from atom.compass.kv.stage_stream import StageTimeline
from atom.compass.kv.transfer import (
    DeviceQueue,
    SendWorkers,
    SerialServe,
    ServeModel,
    StageServe,
    pool_starts,
)
from atom.compass.runner import overrides

# one call a write of <= 4 bytes; a call moves its bytes in 2 s; a write's first call gathers 0.5 s more
SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.2, writes=4)
ENVS = (connector.SEND_POOL, connector.SERIAL_SLOTS, overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV,
        overrides.LAUNCH_PD_ENV, connector.DEVICE_CONTEND_PD, "COMPASS_KV_SERVE_SHARE_NIC", stage_stream.LAUNCHED_ENV)


@pytest.fixture
def clean(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def on(monkeypatch):
    monkeypatch.setenv(connector.SEND_POOL, "1")
    monkeypatch.setenv(connector.SERIAL_SLOTS, "1")
    monkeypatch.setenv(stage_stream.LAUNCHED_ENV, "1")


# -- the switch -------------------------------------------------------------------------------------------------------


def test_the_switch_and_its_refusals(clean):
    assert not connector.serial_slots_on()
    assert connector.serial_slots_check(16, SERVE, True) is False  # unset: nothing
    clean.setenv(connector.SERIAL_SLOTS, "0")
    assert not connector.serial_slots_on()
    clean.setenv(connector.SERIAL_SLOTS, "1")
    assert connector.serial_slots_on()
    assert connector.serial_slots_check(16, SERVE, False) is False  # decode: inert
    assert connector.serial_slots_check(16, None, True) is False  # no stage serving: inert
    with pytest.raises(ValueError, match="COMPASS_KV_SEND_POOL"):
        connector.serial_slots_check(None, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_STORE_LAUNCHED_QUEUE"):
        connector.serial_slots_check(16, SERVE, True)
    clean.setenv(stage_stream.LAUNCHED_ENV, "1")
    assert connector.serial_slots_check(16, SERVE, True) is True
    for env in ("COMPASS_KV_SERVE_SHARE_NIC", connector.HOST_LAUNCH_PD, connector.HOST_LAUNCH_PA, connector.DEVICE_CONTEND_PD):
        clean.setenv(env, "1")
        with pytest.raises(ValueError, match="refused beside"):
            connector.serial_slots_check(16, SERVE, True)
        clean.delenv(env)


def test_the_frozen_worker_set():
    assert connector.SERIAL_WORKERS == frozenset({0, 6, 10, 14})


# -- worker selection (CPython 3.12 ThreadPoolExecutor + _queue.SimpleQueue) -------------------------------------------


def test_threads_are_created_only_when_no_idle_one_is_left():
    p = SendWorkers(16)
    got, created = p.take(0.0, 4)
    assert got == [0, 1, 2, 3] and created == [0, 1, 2, 3]  # a fresh pool: one thread per task
    for i, end in zip(got, (1.0, 1.1, 1.2, 1.3)):
        p.free(i, end)
    got, created = p.take(2.0, 4)
    assert sorted(got) == [0, 1, 2, 3] and created == []  # four idle: none created
    got, created = p.take(2.5, 4)
    assert got == [4, 5, 6, 7] and created == [4, 5, 6, 7]  # all four busy: four more, named in creation order
    p.free(4, 3.0)
    got, created = p.take(3.5, 2)
    assert got == [4, 8] and created == [8]  # one idle, one created


def test_idle_workers_take_tasks_in_wait_order_and_the_next_waits_again_at_the_tail():
    p = SendWorkers(16)
    p.take(0.0, 6)
    for i, end in {2: 1.0, 0: 1.1, 5: 1.2, 1: 1.3, 4: 1.4, 3: 1.5}.items():
        p.free(i, end)
    got, _ = p.take(2.0, 4)
    assert got == [2, 0, 5, 1]  # the four longest waiting, in order
    got, _ = p.take(2.1, 1)
    assert got == [3]  # worker 4 was woken by the drain's last release and waits again behind 3 (45/45 on the image)
    got, _ = p.take(2.2, 1)
    assert got == [4]


def test_a_worker_whose_task_has_not_ended_is_not_idle():
    p = SendWorkers(4)
    p.take(0.0, 2)
    p.free(0, 5.0)  # decided, ends at 5 s
    got, created = p.take(1.0, 2)  # worker 1 undecided, worker 0 busy until 5 s
    assert got == [2, 3] and created == [2, 3]
    with pytest.raises(ValueError, match="no room"):
        p.take(1.5, 1)


# -- the serialized slots ----------------------------------------------------------------------------------------------


def test_only_a_serialized_worker_s_slots_wait_the_queue_ahead():
    job = SerialServe(SERVE, 0.0, 16, [0, 1, 6, 7], connector.SERIAL_WORKERS, lambda e: e + 0.25)
    assert job.serial == [True, False, True, False]
    assert job.advance(10.0) == pytest.approx(2.85)  # 0.25 + 0.5 + 0.1 + 2 on the serialized writes
    ends = dict(job.ended())
    assert ends == {0: pytest.approx(2.85), 1: pytest.approx(2.6), 2: pytest.approx(2.85), 3: pytest.approx(2.6)}
    assert job.waited == [pytest.approx(0.25), 0.0, pytest.approx(0.25), 0.0] and job.ended() == []


def test_a_serialized_slot_waits_the_complete_view_and_counts_long_gaps():
    tl = StageTimeline()
    tl.add(0.0, 1.0, 0.0, 2.0)  # a forward launched over [0, 1] s, its device run [0, 2] s
    tl.add(1.0, 2.0, 2.0, 6.0)
    serve = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=4.0, call_s=0.0, gather_s=0.0, gather_one_s=0.0,
                       stagger_s=0.0, device_wait=0.2, writes=1)
    job = SerialServe(serve, 0.5, 8, [0], connector.SERIAL_WORKERS, tl.launched)  # two calls of 4 bytes, 1 s each
    assert job.advance(100.0) == pytest.approx(7.0)
    # call 1 asked at 0.5: half the first forward queued, device at 1.0 -> waits 0.5, ends 2.0;
    # call 2 asked at 2.0: both launched, device ends 6.0 -> waits 4.0 (a long gap), ends 7.0
    assert job.waited[0] == pytest.approx(4.5) and job.long[0] == 1 and job.calls[0] == 2
    free = SerialServe(serve, 0.5, 8, [1], connector.SERIAL_WORKERS, tl.launched)
    assert free.advance(100.0) == pytest.approx(2.5) and free.long == [0]  # not on the queue: no wait


def test_strict_starts_never_pass_an_undecided_write():
    # room for the request at its arrival, but an undecided write could end before it: not started yet
    got, floor = pool_starts([(2.0, "a")], 16, 4, 4, 1.5, [], -math.inf, strict=True)
    assert got == [] and floor == -math.inf
    got, _ = pool_starts([(2.0, "a")], 16, 4, 4, 1.5, [], -math.inf)  # E5's rule starts it
    assert got == [("a", 2.0, 8)]
    got, _ = pool_starts([(1.0, "a")], 16, 4, 4, 1.5, [], -math.inf, strict=True)
    assert got == [("a", 1.0, 8)]


# -- a serving stage ---------------------------------------------------------------------------------------------------


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


class Stage(SimpleNamespace):
    """weak-referenceable and hashable by identity, for `connector._SERVING`."""

    __hash__ = object.__hash__


def stage(cap, stage_no=1, pp=4, now=-1.0, serve=SERVE):
    cls = connector.SimulatedKVConnectorScheduler
    st = Stage(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": Sent(), "B": Sent()},
               _latency_s=0.01, _stage=stage_no, _pp_size=pp, _serve=serve,
               _transfer=[SimpleNamespace(bytes_moved=lambda b: b)] * pp,
               _calls=[], _rt=SimpleNamespace(now=now), _pool_waiting=collections.deque(), _pool_ends=[],
               _pool_floor=-math.inf, _pool_cap=cap, _serial=SendWorkers(cap), _serial_tl=StageTimeline(),
               _serial_l0=-math.inf, _serial_late=0)
    for name in ("_serve_settle", "_serial_add", "_take_write_requests", "_serve_poll"):
        setattr(st, name, functools.partial(getattr(cls, name), st))
    st._write_requests = lambda: iter(())
    return cls, st


def test_the_pool_counts_each_write_until_its_own_end(clean):
    cls, st = stage(8)
    st._serial_tl.add(-1.0, -0.99, -1.0, 10.0)  # 10 s of queued work at 0: worker 0's and 6's slots wait for it
    cls._serve_take(st, "A", 1, 0.0, 16)
    cls._serve_take(st, "A", 2, 0.0, 16)
    cls._serve_take(st, "B", 3, 0.0, 16)
    assert [job.workers for job, *_ in st._jobs] == [[0, 1, 2, 3], [4, 5, 6, 7]] and len(st._pool_waiting) == 1
    cls._serve_settle(st, 0.5)
    # the free writes end at 2.6 s; the third transfer starts then on four of the six freed (E5 per transfer: 12.6 s)
    (job3, *_), = [j for j in st._jobs if j[2] == 3]
    assert job3.a == pytest.approx(2.6) and job3.workers == [1, 2, 3, 4]
    assert all(st._serial.ends[i] == math.inf for i in (1, 2, 3, 4))


def test_pd_tasks_count_each_write_until_its_own_end(clean):
    clean.setenv(overrides.LAUNCH_POOL_ENV, "1")
    cls, st = stage(8)
    st._serial_tl.add(-1.0, -0.99, -1.0, 10.0)
    cls._serve_take(st, "A", 1, 0.0, 16)
    assert cls.pd_tasks(st, 0.0) == [(0.0, math.inf, 1)] * 4  # undecided: each write a task
    cls._serve_settle(st, 0.5)
    assert sorted(t[1] for t in st._tasks_ended) == [pytest.approx(2.6)] * 3 + [pytest.approx(12.6)]
    assert cls.pd_tasks(st, 3.0) == [(0.0, pytest.approx(12.6), 1)]  # the free writes ended at 2.6 s; worker 0's at 12.6


@pytest.mark.parametrize("stage_no,pp", [(0, 1), (0, 2), (1, 2), (0, 4), (3, 4)])
def test_every_stage_waits_on_its_own_timeline_the_last_included(clean, stage_no, pp):
    cls, st = stage(16, stage_no, pp)
    cls.served_forward(st, (-1.0, -0.99, -1.0, 10.0))  # not seen at its price: joins at its return, counted
    assert st._serial_late == 1 and st._serial_tl.launched(0.5) == pytest.approx(10.0)
    cls._serve_take(st, "A", 1, 0.0, 16)
    cls._serve_settle(st, 0.5)
    done = dict(st._done_socks["A"].msgs)
    assert done[1] == pytest.approx(10.0 + 0.6 + 2.0 + 0.01)  # worker 0's slot waited the queue ahead


def test_the_notice_leaves_at_the_transfer_s_end_decided_at_the_forward_s_price(clean):
    cls, st = stage(16, now=0.0)
    cls._serve_take(st, "A", 1, 0.0, 32)  # two calls a write: the first decided now, ends 2.6 s; the second asked then
    assert st._done_socks["A"].msgs == []
    st._rt.now = 1.0
    reply = SimpleNamespace(device_window=(1.0, 1.05, 1.0, 1.5), predicted_s=3.8, out_s=0.2)
    cls.serial_priced(st, reply)  # the forward's price at 1 s; it returns at 5 s, its device is done by 1.5 s
    assert st._done_socks["A"].msgs == [(1, pytest.approx(4.71))]  # at the end (4.7 s) + latency, not the return's 5.01
    assert st._serial_l0 == 1.0
    cls.served_forward(st, reply.device_window)  # its return: already in, not added twice
    assert st._serial_late == 0 and len(st._done_socks["A"].msgs) == 1


def test_at_its_price_a_stage_decides_only_the_calls_asked_before_the_return(clean):
    cls, st = stage(16, now=0.0)
    cls._serve_take(st, "A", 1, 0.0, 32)
    st._rt.now = 0.1
    cls.serial_priced(st, SimpleNamespace(device_window=(0.1, 0.2, 0.1, 0.3), predicted_s=0.1, out_s=None))
    assert st._done_socks["A"].msgs == [] and st._jobs[0][0].done is None  # the second calls are asked at 2.6 s, past 0.2
    assert st._jobs[0][0].open_asks() == [pytest.approx(2.6)] * 4


def test_the_price_hook_reaches_the_serving_stages_before_the_clock_moves(clean):
    from atom.utils import clock

    seen = []
    clean.setattr(clock, "charge", lambda reply: seen.append(("charge", reply)) or reply)
    clean.setattr(connector, "_PRICE_HOOKED", [])
    st = Stage(_serial=object(), serial_priced=lambda reply: seen.append(("priced", reply)))
    connector._SERVING.add(st)
    try:
        connector._hook_price()
        connector._hook_price()  # once a process
        reply = SimpleNamespace(device_window=(0.0, 1.0, 0.0, 1.0), predicted_s=1.0)
        clock.charge(reply)
        clock.charge(SimpleNamespace(predicted_s=1.0))  # no window: not a forward of the stage
    finally:
        connector._SERVING.discard(st)
    assert [k for k, _ in seen] == ["priced", "charge", "charge"]


def test_unset_the_stage_serves_as_e5_did(clean):
    clean.setenv(connector.SEND_POOL, "1")
    cls, st = stage(8)
    st._serial = None
    for i in range(3):
        cls._serve_take(st, "A", i, 0.0, 16)
    assert all(type(job) is StageServe for job, *_ in st._jobs) and len(st._pool_waiting) == 1
