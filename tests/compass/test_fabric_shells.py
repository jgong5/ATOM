# SPDX-License-Identifier: MIT
"""The engine-side ends of the fabric terms (#752): the Store shell's
deferred load lanes and the KV connector's fabric modes, each driven on
doubles of the clock, so each test reads one rule."""

import math
from types import SimpleNamespace

import pytest
from atom.compass.kv import fabric
from atom.compass.kv.connector import SimulatedKVConnectorScheduler
from atom.compass.kv.mooncake_store import DeferredLanes
from atom.compass.kv.transfer import TransferModel
from test_fabric import CAL, LATENCY, LINK, PARAMS, top

TERMS = {"load_s": [0.003, 0.00035], "store_s": [0.0276, 0.0011]}


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def read_clock(self):
        return self.now


def lanes(workers=2, now=0.0):
    rt = Clock(now)
    ranks = [SimpleNamespace(load_workers=workers, save_workers=1)]
    return rt, DeferredLanes(rt, ranks, TERMS, "mooncake_store")


def req(i):
    return SimpleNamespace(req_id=f"r{i}")


# -- deferred load lanes ----------------------------------------------------


def test_a_load_starts_as_lanes_starts_it_and_ends_with_its_answer():
    rt, ln = lanes()
    [(job, start, keys, _)] = ln.queue_load(0, req(0), 10, {}, ["k"])
    assert start == 0.0 and keys == ["k"]
    assert not list(ln.due()) and ln  # pending: priced end unknown till answered
    priced = 0.003 + 0.00035 * 10
    assert ln.resolve(job, 0.0007) == []
    rt.now = priced + 0.0007
    [(k, kind, r, _)] = list(ln.due())
    assert (k, kind, r.req_id) == (0, "load", "r0") and not ln
    assert ln.copies()["load"]["seconds"] == pytest.approx(priced + 0.0007)


def test_a_zero_extra_answer_is_todays_priced_end_exactly():
    """The identity a load keeps when its window moved nothing: Lanes' own end."""
    _, ln = lanes()
    [(job, _, _, _)] = ln.queue_load(0, req(0), 7, {}, ["k"])
    ln.resolve(job, 0.0)
    end = ln._base._due[0][0]
    assert end == 0.0 + (0.003 + 0.00035 * 7)


def test_a_negative_extra_never_ends_a_load_before_its_start():
    _, ln = lanes()
    [(job, _, _, _)] = ln.queue_load(0, req(0), 1, {}, ["k"])
    ln.resolve(job, -1.0)
    assert ln._base._due[0][0] == 0.0


def test_a_load_waits_while_the_lane_that_frees_first_is_unanswered():
    _, ln = lanes(workers=1)
    [(j0, _, _, _)] = ln.queue_load(0, req(0), 10, {}, ["a"])
    assert ln.queue_load(0, req(1), 4, {}, ["b"]) == []  # its lane is unanswered
    [(j1, start, keys, _)] = ln.resolve(j0, 0.002)
    assert keys == ["b"] and start == pytest.approx(0.003 + 0.0035 + 0.002)
    assert j1 is not None


def test_an_answered_lane_that_frees_first_takes_the_next_load_at_once():
    _, ln = lanes(workers=2)
    ln.queue_load(0, req(0), 10, {}, ["a"])
    [(j1, s1, _, _)] = ln.queue_load(0, req(1), 1, {}, ["b"])
    assert s1 == 0.0  # the second lane was free
    ln.resolve(j1, 0.0)
    [(_, s2, _, _)] = ln.queue_load(0, req(2), 1, {}, ["c"])
    assert s2 == pytest.approx(0.003 + 0.00035)  # lane 1 frees first and is answered


def test_a_rank_s_loads_start_in_queue_order():
    _, ln = lanes(workers=1)
    [(j0, _, _, _)] = ln.queue_load(0, req(0), 1, {}, ["a"])
    assert ln.queue_load(0, req(1), 1, {}, ["b"]) == []
    assert ln.queue_load(0, req(2), 0, {}, []) == []  # even one of no chunk
    started = ln.resolve(j0, 0.0)
    assert [s[2] for s in started] == [["b"]]


def test_a_save_stays_on_lanes_own_save_lanes():
    _, ln = lanes()
    start, end = ln.queue(0, "save", req(0), 3)
    assert (start, end) == (0.0, pytest.approx(0.0276 + 0.0011 * 3))
    with pytest.raises(ValueError, match="queue_load"):
        ln.queue(0, "load", req(1), 3)


# -- the KV connector's fabric modes ------------------------------------------


class FakeClient:
    def __init__(self):
        self.sent, self.answers = [], []

    def send(self, payload, at=None):
        self.sent.append((at, payload))

    def take(self):
        out, self.answers = self.answers, []
        return out


def connector(producer, mode):
    c = SimulatedKVConnectorScheduler.__new__(SimulatedKVConnectorScheduler)
    c.is_producer = producer
    c._rt = SimpleNamespace(
        me=SimpleNamespace(name="engine-P" if producer else "engine-D"), now=0.0
    )
    c._dp_rank = 1 if producer else 2
    c._transfer = (TransferModel(LATENCY, LINK, 214_000),)
    c._latency_s = 0.000106
    c._fabric_mode = mode
    c._due, c._extra, c._snapshot, c._queued = {}, {}, [], []
    import itertools

    c._seq = itertools.count()
    if mode == "post":
        c._fabric, c._awaiting = FakeClient(), {}
    else:
        c._own = fabric.Fabric(fabric.Model(top(CAL), PARAMS, LINK), answer_writes=True)
        c._keyreq = {}
    return c


def test_decode_posts_each_write_at_its_arrival_and_is_ready_at_the_answer():
    c = connector(False, "post")
    c._write(("engine-P", 0), "req", 0.5, 100, c._latency_s)
    [(at, (kind, [post]))] = c._fabric.sent
    assert kind == "writes"
    key, p_lp, p_rank, d_lp, d_rank, stages, tail, setup = post
    assert at == 0.5 and (p_lp, p_rank, d_lp, d_rank) == ("engine-P", 0, "engine-D", 2)
    assert stages == [(None, 100 * 214_000)] and tail == LATENCY and setup == 0.0
    assert c.has_pending_work()  # pending until answered
    c._fabric.answers = [(0.6, (key, 0.6 - c._latency_s))]
    c._fabric_settle(0.7)
    assert c._due == {"req": 0.6} and not c._awaiting
    assert c.has_pending_work()  # due, until reported


def test_prefill_moves_its_own_writes_and_frees_at_their_write_done():
    c = connector(True, "local")
    c._write(("engine-D", 3), "req", 1.0, 100, 0.0)
    c._fabric_settle(1.0)
    assert c._due == {}
    c._fabric_settle(10.0)
    assert c._due["req"] == pytest.approx(
        1.0 + 100 * 214_000 / LINK + LATENCY, rel=1e-12
    )
    assert not c._extra and not c._keyreq


def test_prefill_s_own_engine_never_frees_after_lp_fabric_answers_decode():
    """Prefill sees its own writes only; LP fabric sees every write, and more
    writes only slow one, so prefill's write-done is never later."""
    model = fabric.Model(top(CAL), PARAMS, LINK)
    lp = fabric.Fabric(model, answer_writes=True)
    mine = fabric.Fabric(model, answer_writes=True)
    for k, (a, pr, dr) in enumerate(
        [(0.0, 1, 0), (0.001, 0, 0), (0.002, 1, 0), (0.002, 0, 1)]
    ):
        post = ((k,), "engine-P", pr, "engine-D", dr, [(None, 50e6)], LATENCY, 0.0)
        lp.post_write("ch", a, post)
        if pr == 1:
            mine.post_write(None, a, post)
    seen = {key: done for _, (key, done), _ in lp.advance(math.inf)}
    own = {key: done for _, (key, done), _ in mine.advance(math.inf)}
    assert all(own[k] <= seen[k] for k in own) and own[(0,)] < seen[(0,)]


def test_the_store_model_alone_keeps_decode_s_links_and_posts_their_bytes():
    c = connector(False, "egress")
    import collections

    from atom.compass.kv.transfer import Link

    c._links = collections.defaultdict(lambda: [Link(m) for m in c._transfer])
    c._fabric = FakeClient()
    c._write(("engine-P", 0), "req", 0.5, 100, c._latency_s)
    moved = 100 * 214_000
    assert c._due["req"] == pytest.approx(0.5 + LATENCY + moved / LINK + c._latency_s)
    [(at, (kind, [post]))] = c._fabric.sent
    assert kind == "egress"
    *_, start, end, nbytes = post
    assert at == 0.5 and nbytes == moved
    assert end - start == pytest.approx(moved / LINK) and start == pytest.approx(0.5)


def test_off_the_connector_has_no_fabric_mode():
    assert SimulatedKVConnectorScheduler._fabric_mode is None
