# SPDX-License-Identifier: MIT
"""The engine-side ends of the fabric terms (wuhuikx/LLM-Booster#752): the Store shell's
deferred load lanes and the KV connector's fabric modes, each driven on
doubles of the clock, so each test reads one rule."""

import itertools
import math
from types import SimpleNamespace

import pytest
from test_fabric import CAL, LATENCY, LINK, PARAMS, top

from atom.compass.kv import fabric
from atom.compass.kv.connector import SimulatedKVConnectorScheduler
from atom.compass.kv.mooncake_store import DeferredLanes
from atom.compass.kv.transfer import TransferModel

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
    priced = 0.003 + 0.00035 * 10
    rt.now = 1.0
    assert not list(ln.due()) and ln  # past its priced end, unanswered: held
    assert ln.resolve(job, 0.0007) == []
    [(k, kind, r, _)] = list(ln.due())
    assert (k, kind, r.req_id) == (0, "load", "r0") and not ln
    assert ln.copies()["load"]["seconds"] == pytest.approx(priced + 0.0007)


def test_the_next_load_end_is_its_priced_end_until_its_answer_moves_it():
    """What a held step waits for (`StoreShell.next_load_end`): an
    unanswered load counts at its priced end, a lower bound the clock may pass
    while the answer is due; the answer moves it by its extra; a handed-back
    load counts no more. A save's end is `Lanes`' own."""
    from atom.compass.kv.mooncake_store import StoreShell

    rt, ln = lanes(workers=1)
    assert ln.next_end("load") == math.inf
    [(job, start, _, _)] = ln.queue_load(0, req(0), 10, {}, ["k"])
    priced = start + 0.003 + 0.00035 * 10
    assert ln.next_end("load") == pytest.approx(priced)
    rt.now = priced + 0.002  # past it, the answer still due
    assert ln.next_end("load") == pytest.approx(priced)
    assert ln.next_end("load") < rt.now
    ln.resolve(job, 0.004)
    assert ln.next_end("load") == pytest.approx(priced + 0.004)
    rt.now = priced + 0.004
    assert [r.req_id for _, _, r, _ in ln.due()] == ["r0"]
    assert ln.next_end("load") == math.inf
    ln.queue(0, "save", req(1), 4)
    assert ln.next_end("save") == pytest.approx(rt.now + 0.0276 + 0.0011 * 4)
    assert ln.next_end("load") == math.inf
    # The Store shell asks its lanes, deferred or not.
    shell = StoreShell.__new__(StoreShell)
    shell._lanes, shell._waiting = ln, []
    ln.queue_load(0, req(2), 3, {}, ["k"])
    assert shell.next_load_end() == pytest.approx(rt.now + 0.003 + 0.00035 * 3)


def test_with_every_extra_zero_the_loads_are_lanes_own():
    """The CAL-anchor identity of the lanes: starts, ends and hand-back order
    of a random stream of loads match `Lanes` exactly, however late each
    answer is taken."""
    import random

    from atom.compass.kv.lmcache_offload import Lanes

    rng = random.Random(11)
    rt, ln = lanes(workers=4)
    base = Lanes(rt, [SimpleNamespace(load_workers=4, save_workers=1)], TERMS, "x")
    got, want, jobs = [], [], []
    for i in range(300):
        rt.now += rng.choice([0.0, 0.0, rng.uniform(0, 0.02)])
        chunks = rng.choice([0, 1, 2, 18, 60, 300])
        [(job, start, _, _)] = ln.queue_load(0, req(i), chunks, {}, ["k"] * chunks)
        bstart, _ = base.queue(0, "load", req(i), chunks)
        assert start == bstart
        if job is not None:
            jobs.append(job)
        while jobs and rng.random() < 0.6:  # answers taken at some later poll
            ln.resolve(jobs.pop(0), 0.0)
        got += [r.req_id for _, _, r, _ in ln.due()]
        want += [r.req_id for _, _, r, _ in base.due()]
    for job in jobs:
        ln.resolve(job, 0.0)
    rt.now = math.inf
    got += [r.req_id for _, _, r, _ in ln.due()]
    want += [r.req_id for _, _, r, _ in base.due()]
    assert sorted(got) == sorted(want) and len(got) == 300
    assert ln.copies() == base.copies()


def test_a_negative_extra_never_ends_a_load_before_its_start():
    _, ln = lanes()
    [(job, _, _, _)] = ln.queue_load(0, req(0), 1, {}, ["k"])
    ln.resolve(job, -1.0)
    assert ln._base._due[0][0] == 0.0


def test_an_answered_lane_frees_at_its_answered_end_for_later_loads():
    _, ln = lanes(workers=1)
    [(j0, _, _, _)] = ln.queue_load(0, req(0), 10, {}, ["a"])
    priced = 0.003 + 0.0035
    # queued before the answer: it takes the priced end
    [(_, s1, _, _)] = ln.queue_load(0, req(1), 1, {}, ["b"])
    assert s1 == pytest.approx(priced)
    ln.resolve(j0, 0.002)  # the lane has a later load: its free time stays
    [(_, s2, _, _)] = ln.queue_load(0, req(2), 1, {}, ["c"])
    assert s2 == pytest.approx(priced + 0.003 + 0.00035)


def test_an_answer_taken_before_the_next_load_moves_the_lane():
    _, ln = lanes(workers=1)
    [(j0, _, _, _)] = ln.queue_load(0, req(0), 10, {}, ["a"])
    ln.resolve(j0, 0.002)
    [(_, s1, _, _)] = ln.queue_load(0, req(1), 1, {}, ["b"])
    assert s1 == pytest.approx(0.003 + 0.0035 + 0.002)


def test_a_load_of_no_chunk_posts_nothing_and_is_handed_back_at_its_start():
    _, ln = lanes()
    [(job, start, keys, _)] = ln.queue_load(0, req(0), 0, {}, [])
    assert job is None and start == 0.0 and keys == []
    assert [r.req_id for _, _, r, _ in ln.due()] == ["r0"]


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
    # The chunked transfer's state, as `__init__` sets it with nothing in flight.
    c._sends, c._notices, c._listening, c._released, c._reads = {}, [], {}, {}, {}
    c._failed, c._failed_snapshot, c._stage = {}, [], 0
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


# -- F2' copy contention under the Store owner model ---------------------------


def _store_shell(monkeypatch, board):
    import threading

    from atom.compass.kv.mooncake_store import StoreShell
    from atom.kv_transfer.offload.mooncake_store import keys as store_keys

    monkeypatch.setattr(
        store_keys,
        "chunk_keys",
        lambda ns, k, w, h, a, b: [f"c{i}" for i in range(a, b)],
    )
    rt = Clock()
    rt.owner = threading.current_thread()
    sh = StoreShell.__new__(StoreShell)
    sh._rt, sh._me, sh._dp, sh._owners, sh._get_s = rt, "engine-P", 0, 1, 1e-4
    sh._namespace, sh._world, sh._leases, sh._copying = "ns", 1, {}, {}
    sh._ranks = [SimpleNamespace(_chunk_bytes=1000, load_workers=2, save_workers=1)]
    sh._lanes = DeferredLanes(rt, sh._ranks, TERMS, "mooncake_store")
    sh._getfab, sh._board = FakeClient(), board
    sh._chunks = lambda kind, req: (0, req.n)
    # Each load's get to the master (`StoreShell._ask`), arriving `at`.
    sh._jobs, sh._hop, sh._xfer = itertools.count(), 1e-4, "xfer"
    sh._send = lambda ch, payload, at: at
    return rt, sh


def test_f2p_sees_each_load_at_its_lanes_interval_then_its_answered_end(monkeypatch):
    """F2' (COMPASS_COPY_CONTENTION=load) under COMPASS_STORE_OWNER_MODEL: the
    load joins the Board as it is queued, over Lanes' start and priced end, so
    the forward its own step dispatches pays for it; its answer stretches it
    to the answered end, and an extra of 0 leaves the Board as Lanes left it."""
    from atom.compass.backends.copy_contention import Board

    board = Board(("load",))
    _, sh = _store_shell(monkeypatch, board)
    sh._queue(0, "load", SimpleNamespace(req_id="a", n=10, chunk_hashes=b""))
    sh._queue(0, "load", SimpleNamespace(req_id="b", n=4, chunk_hashes=b""))
    priced_a, priced_b = 0.003 + 0.0035, 0.003 + 0.0014
    assert board.snapshot(0.0) == (
        ("load", 0, 0.0, priced_a, 10_000.0),
        ("load", 0, 0.0, priced_b, 4_000.0),
    )
    (_, (_, (ja, *_))), (_, (_, (jb, *_))) = sh._getfab.sent
    sh._getfab.answers = [(1e-3, (ja, 0.0025, 0.0005)), (1e-3, (jb, 0.0, 0.0))]
    sh._take_fabric()
    assert board.snapshot(0.0) == (
        ("load", 0, 0.0, priced_a + 0.002, 10_000.0),
        ("load", 0, 0.0, priced_b, 4_000.0),
    )


def test_a_load_the_board_dropped_as_ended_comes_back_for_its_extra():
    from atom.compass.backends.copy_contention import Board

    board = Board(("load",))
    board.add("load", 0.0, 1.0, 100.0, rank=0)
    assert board.snapshot(1.5) == ()
    board.stretch("load", 0.0, 1.0, 100.0, 0, 2.0)
    assert board.snapshot(1.5) == (("load", 0, 0.0, 2.0, 100.0),)
    board.stretch("load", 0.0, 2.0, 100.0, 0, 1.2)  # a shorter end moves it back
    assert board.snapshot(1.5) == ()
    board.stretch("write", 0.0, 1.0, 100.0, None, 3.0)  # an untracked kind: nothing
    assert board.snapshot(0.0) == ()
