# SPDX-License-Identifier: MIT
"""``COMPASS_KV_SEND_POOL=1`` (#3720 E5): ATOM's producer serves its P->D write requests on a pool of ``send_workers`` threads
(mooncake_connector ThreadPoolExecutor(max_workers=send_worker_count)); a serving stage holds its write requests in one FIFO and starts
a transfer once its writes fit beside the started transfers' tasks (`transfer.pool_starts`). Unset, every transfer starts on arrival."""

import collections
import functools
import math
import pickle
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector
from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe, pool_starts
from atom.compass.runner import overrides

SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=4)
ENVS = (connector.SEND_POOL, overrides.LAUNCH_POOL_ENV, overrides.LAUNCH_PA_ENV, overrides.LAUNCH_PD_ENV,
        connector.DEVICE_CONTEND_PD, "COMPASS_KV_SERVE_SHARE_NIC")


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(connector.SEND_POOL, raising=False)
    assert not connector.send_pool_on()
    assert connector.send_pool_cap({}, SERVE, True) is None
    monkeypatch.setenv(connector.SEND_POOL, "0")
    assert not connector.send_pool_on()
    monkeypatch.setenv(connector.SEND_POOL, "1")
    assert connector.send_pool_on()


def test_the_pool_is_the_deployment_s_and_only_a_serving_producer_s(monkeypatch):
    monkeypatch.setenv(connector.SEND_POOL, "1")
    assert connector.send_pool_cap({}, SERVE, True) == 16  # ATOM's default
    assert connector.send_pool_cap({"kv_role": "kv_producer", "num_worker_threads": 8}, SERVE, True) == 8
    multi = {"connectors": [{"kv_role": "kv_consumer", "num_worker_threads": 2},
                            {"kv_role": "kv_producer", "num_worker_threads": 12}]}
    assert connector.send_pool_cap(multi, SERVE, True) == 12
    assert connector.send_pool_cap({}, SERVE, False) is None  # decode
    assert connector.send_pool_cap({}, None, True) is None  # no stage serving
    with pytest.raises(ValueError, match="never fit"):
        connector.send_pool_cap({"kv_role": "kv_producer", "num_worker_threads": 3}, SERVE, True)


def test_under_the_pool_a_request_starts_at_its_arrival():
    got, floor = pool_starts([(1.0, "a"), (2.0, "b")], 16, 4, 0, math.inf, [], -math.inf)
    assert got == [("a", 1.0, 4), ("b", 2.0, 8)] and floor == 2.0  # room: no undecided end can matter


def test_a_full_pool_starts_a_request_at_the_end_that_frees_its_tasks():
    ends = [(5.0, 4), (3.0, 4), (9.0, 4)]  # decided transfers, 12 tasks until 3 s
    got, _ = pool_starts([(1.0, "a"), (1.5, "b")], 16, 4, 4, math.inf, ends, -math.inf)
    # 4 held + 12 decided = 16 at 1.0: 'a' waits for the 3 s end; then 'b' needs another: the 5 s end
    assert got == [("a", 3.0, 16)]  # 'b' would start past the new undecided one's start: next settle
    got, _ = pool_starts([(1.0, "a")], 16, 4, 0, math.inf, ends + [(4.0, 4)], -math.inf)
    assert got == [("a", 3.0, 16)]


def test_the_pool_is_one_fifo():
    got, floor = pool_starts([(0.5, "a"), (0.2, "b")], 8, 4, 0, math.inf, [(2.0, 4), (2.0, 4)], -math.inf)
    assert got[0] == ("a", 2.0, 4)  # waits for both ends ... and 'b' never before 'a'
    assert all(t >= 2.0 for _, t, _ in got) and floor >= 2.0


def test_an_undecided_transfer_that_could_still_free_the_pool_holds_the_start():
    # 12 tasks of undecided transfers (in service throughout) + a decided one ending at 4 s: a start at 4 s
    # is past the earliest an undecided one could end (3 s), so nothing starts until they are decided
    got, floor = pool_starts([(1.0, "a")], 16, 4, 12, 3.0, [(4.0, 4)], -math.inf)
    assert got == [] and floor == -math.inf
    got, _ = pool_starts([(1.0, "a")], 16, 4, 16, math.inf, [], -math.inf)
    assert got == []


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body)[0], at))


def stage(cap, now=-1.0):
    cls = connector.SimulatedKVConnectorScheduler
    st = SimpleNamespace(_jobs=[], _queue=DeviceQueue(), _ended=[], _tasks_ended=[], _done_socks={"A": Sent(), "B": Sent()},
                         _latency_s=0.0, _stage=1, _serve=SERVE, _transfer=[None, SimpleNamespace(bytes_moved=lambda b: b)],
                         _calls=[], _rt=SimpleNamespace(now=now), _pool_waiting=collections.deque(), _pool_ends=[],
                         _pool_floor=-math.inf, _pool_cap=cap)
    st._serve_settle = functools.partial(cls._serve_settle, st)
    return cls, st


def test_a_stage_starts_what_fits_and_the_rest_once_the_pool_frees(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    cls, st = stage(8)
    for i, pair in enumerate("AAB"):
        cls._serve_take(st, pair, 10 + i, 0.0, 16)  # each 16 bytes: one call a write, done at a + 2.6 s
    assert len(st._jobs) == 2 and len(st._pool_waiting) == 1  # 8 tasks: two transfers, the third waits
    assert connector.SimulatedKVConnectorScheduler.pd_tasks(st, 0.0) == [
        (0.0, math.inf, 4), (0.0, math.inf, 4)]  # the waiting one is no task
    cls._serve_settle(st, 0.5)  # the two started are decided (ends 2.6 s); the third starts at 2.6 s, asks after 0.5
    assert len(st._jobs) == 1 and not st._pool_waiting and st._jobs[0][0].a == pytest.approx(2.6)
    cls._serve_settle(st, 3.0)  # its calls asked by 3 s: decided, done at 5.2 s
    done = sorted(st._done_socks["A"].msgs + st._done_socks["B"].msgs)
    assert done == [(10, pytest.approx(2.6)), (11, pytest.approx(2.6)), (12, pytest.approx(5.2))]
    assert not st._pool_waiting and not st._jobs


def test_two_stages_keep_their_own_pools(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    cls, s1 = stage(4)
    _, s2 = stage(4)
    cls._serve_take(s1, "A", 1, 0.0, 16)
    cls._serve_take(s2, "A", 1, 0.0, 16)
    assert len(s1._jobs) == 1 and len(s2._jobs) == 1 and not s1._pool_waiting and not s2._pool_waiting


def test_unset_a_transfer_starts_on_arrival_as_before(monkeypatch):
    for env in ENVS:
        monkeypatch.delenv(env, raising=False)
    cls, st = stage(None)
    st._serve_settle = functools.partial(cls._serve_settle, st)
    for i in range(6):
        cls._serve_take(st, "A", i, 0.0, 16)
    assert len(st._jobs) == 6 and not st._pool_waiting  # no pool: all six at once
    cls._serve_settle(st, 0.5)
    assert sorted(st._done_socks["A"].msgs) == [(i, pytest.approx(2.6)) for i in range(6)]
