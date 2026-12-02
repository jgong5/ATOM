# SPDX-License-Identifier: MIT
"""``COMPASS_KV_TAKE_ARRIVAL=1`` (#3720 COMBO3): ATOM's producer receives every consumer's write requests on one ROUTER socket and
submits each to its send pool as it arrives, so the pool's FIFO runs in arrival order across decode instances; a stage here reads
them pair by pair. Under the switch a stage takes them merged across pairs by arrival (`connector.arrival_merge`); with one pair,
nothing changes. Unset, nothing changes."""

import collections
import functools
import math
import pickle
import random
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue, ServeModel

SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=4)


def said(tid, a):
    return (tid, 16, a, 0)


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(connector.TAKE_ARRIVAL, raising=False)
    assert not connector.take_arrival_on()
    monkeypatch.setenv(connector.TAKE_ARRIVAL, "0")
    assert not connector.take_arrival_on()
    monkeypatch.setenv(connector.TAKE_ARRIVAL, "1")
    assert connector.take_arrival_on()


def test_it_is_refused_without_the_send_pool_and_only_a_serving_producer_takes_it(monkeypatch):
    monkeypatch.setenv(connector.TAKE_ARRIVAL, "1")
    assert connector.take_arrival_check(16, SERVE, True)
    with pytest.raises(ValueError, match="COMPASS_KV_SEND_POOL"):
        connector.take_arrival_check(None, SERVE, True)
    assert not connector.take_arrival_check(None, SERVE, False)  # decode
    assert not connector.take_arrival_check(None, None, True)  # no stage serving
    monkeypatch.delenv(connector.TAKE_ARRIVAL)
    assert not connector.take_arrival_check(None, SERVE, True)  # unset: nothing asked, nothing refused


def test_two_pairs_merge_by_arrival_each_pair_s_order_kept():
    msgs = [("D0", said(1, 1.0)), ("D0", said(3, 3.0)), ("D1", said(2, 2.0)), ("D1", said(4, 0.5))]
    got = connector.arrival_merge(iter(msgs))
    # D1's 0.5 after its 2.0 (its own order kept); across pairs by the next message's arrival
    assert [m[1][0] for m in got] == [1, 2, 4, 3]


def test_ties_go_to_the_earlier_pair():
    msgs = [("D0", said(1, 1.0)), ("D1", said(2, 1.0)), ("D1", said(3, 1.0))]
    assert [m[1][0] for m in connector.arrival_merge(msgs)] == [1, 2, 3]
    msgs = [("D1", said(2, 1.0)), ("D0", said(1, 1.0))]  # the pair met first is the earlier one
    assert [m[1][0] for m in connector.arrival_merge(msgs)] == [2, 1]


@pytest.mark.parametrize("seed", range(20))
def test_one_pair_is_unchanged_even_out_of_arrival_order(seed):
    rng = random.Random(seed)
    msgs = [("D0", said(i, rng.uniform(0, 10))) for i in range(30)]
    assert connector.arrival_merge(msgs) == msgs


@pytest.mark.parametrize("seed", range(20))
def test_any_pair_order_gives_one_merge_for_sorted_pairs(seed):
    rng = random.Random(seed)
    pairs = {p: sorted(rng.uniform(0, 10) for _ in range(rng.randint(0, 8))) for p in ("D0", "D1", "D2")}
    order = list(pairs)
    rng.shuffle(order)
    msgs = [(p, said(f"{p}{i}", a)) for p in order for i, a in enumerate(pairs[p])]
    got = connector.arrival_merge(msgs)
    assert [m[1][2] for m in got] == sorted(m[1][2] for m in msgs)  # distinct arrivals: one order whatever the pair order


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


def stage(cap, msgs, take_arrival):
    cls = connector.SimulatedKVConnectorScheduler
    st = SimpleNamespace(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"D0": Sent(), "D1": Sent()},
                         _latency_s=0.0, _stage=1, _serve=SERVE, _transfer=[None, SimpleNamespace(bytes_moved=lambda b: b)],
                         _calls=[], _rt=SimpleNamespace(now=0.0), _pool_waiting=collections.deque(), _pool_ends=[],
                         _pool_floor=-math.inf, _pool_cap=cap, _dp_rank=0, _take_arrival=take_arrival,
                         _write_requests=lambda: iter(msgs))
    st._serve_settle = functools.partial(cls._serve_settle, st)
    st._serve_take = functools.partial(cls._serve_take, st)
    return cls, st


def starts(st):
    return [(job.a, tid) for job, _, tid, _ in st._jobs]


def test_a_stage_s_pool_runs_in_arrival_order_across_decode_instances(monkeypatch):
    for env in ("COMPASS_HOST_LAUNCH_POOL", "COMPASS_HOST_LAUNCH_PA", "COMPASS_HOST_LAUNCH_PD", connector.DEVICE_CONTEND_PD,
                "COMPASS_KV_SERVE_SHARE_NIC", "COMPASS_KV_SERIAL_SLOTS"):
        monkeypatch.delenv(env, raising=False)
    msgs = [("D0", said(1, 2.0)), ("D0", said(3, 2.2)), ("D1", said(2, 1.0))]  # D1's arrived first
    cls, off = stage(16, msgs, False)
    cls._take_write_requests(off)
    cls, on = stage(16, msgs, True)
    cls._take_write_requests(on)
    # unset: the FIFO holds D0's two first, so D1's 1.0 s request starts at the floor 2.2 s; on: each at its arrival
    assert starts(off) == [(2.0, 1), (2.2, 3), (2.2, 2)]
    assert starts(on) == [(1.0, 2), (2.0, 1), (2.2, 3)]


def test_one_decode_instance_takes_the_same_whether_set_or_not(monkeypatch):
    for env in ("COMPASS_HOST_LAUNCH_POOL", "COMPASS_KV_SERIAL_SLOTS", "COMPASS_KV_SERVE_SHARE_NIC"):
        monkeypatch.delenv(env, raising=False)
    msgs = [("D0", said(i, a)) for i, a in enumerate((1.0, 1.5, 1.2, 3.0))]
    cls, off = stage(8, msgs, False)
    cls._take_write_requests(off)
    cls, on = stage(8, msgs, True)
    cls._take_write_requests(on)
    assert starts(on) == starts(off) and list(on._pool_waiting) == list(off._pool_waiting)
