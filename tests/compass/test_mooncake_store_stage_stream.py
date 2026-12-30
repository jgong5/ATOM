# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_STAGE_STREAM=1`` (#3720): each Store copy priced on its own
stage's forward stream (`atom.compass.kv.stage_stream`): its windows' floors,
each kernel after the forwards its stage's host queued ahead of the running
one, a save's first pack after its producer, every kernel after the copies
queued before it; a later stage's timeline and hand-offs from its notes on
``kv_status``. Unset, nothing changes."""

import functools
import logging
import pickle
import re
from types import SimpleNamespace

import pytest
from test_mooncake_store_lp import _entry

from atom.compass.kv import stage_stream
from atom.compass.kv.mooncake_store import StoreShell
from atom.compass.kv.mooncake_store_server import check_entry
from atom.compass.kv.stage_stream import (
    Copy,
    StageNote,
    StageTimeline,
    StreamCopies,
    load_steps,
    save_steps,
)


def _terms(world=1, share_save=0.25):
    return {
        "load": [[0.002, 0.0002, 0.001]] * world,
        "save": [[0.0001, 0.0001, 0.0003, 0.00015]] * world,
        "load_window": [4] * world,
        "save_window": [2] * world,
        "share": {"load": 0.0, "save": share_save},
    }


# --- the timeline -----------------------------------------------------------------


def test_a_stage_s_timeline_tells_the_queue_ahead_and_the_running_forward():
    tl = StageTimeline()
    tl.add(0.0, 0.1, 0.1, 1.0)  # runs [0.1, 1.0]
    tl.add(0.2, 0.3, 1.0, 1.5)  # queued behind it: [1.0, 1.5]
    assert tl.terms(-1.0) == (-1.0, 0.0)  # nothing launched
    end, run = tl.terms(0.5)
    assert end == pytest.approx(1.5) and run == pytest.approx(0.5)
    end, run = tl.terms(0.15)  # only the first launched yet
    assert end == pytest.approx(1.0) and run == pytest.approx(0.85)
    assert tl.terms(2.0) == (2.0, 0.0)  # the device caught up
    with pytest.raises(ValueError, match="launches its forwards in order"):
        tl.add(0.1, 0.2, 2.0, 3.0)
    tl.forget_before(10.0, keep=1)
    assert tl.terms(0.15) == (0.15, 0.0)  # the first forward forgotten
    assert tl.terms(0.5)[0] == pytest.approx(1.5)  # the last one launched kept


# --- the copies on the stream -------------------------------------------------------


def _copies(timeline, share_save=0.25, load=2, save=1):
    return StreamCopies(
        [{"load": load, "save": save}], [timeline], {"load": 0.0, "save": share_save}
    )


def test_a_load_kernel_waits_the_queue_ahead_not_the_running_forward():
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)  # running [0, 1]
    tl.add(0.1, 0.1, 1.0, 1.4)  # queued ahead: 0.4 s
    sc = _copies(tl)
    c = Copy(0, "load", "r", 0.2, [(0.1, 0.01, 0.0)], 4)
    sc.queue(c)
    sc.advance(10.0)
    # Enqueued at 0.3: the forward queued ahead (0.4 s), not the running one's 0.7.
    assert c.waited == pytest.approx(0.4)
    assert c.end == pytest.approx(0.3 + 0.4 + 0.01)
    assert sc.done() == [c] and not sc


def test_a_save_waits_its_share_of_the_running_forward_and_its_producer():
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)
    sc = _copies(tl, share_save=0.25)
    # Handed over at 0.5, while the producer runs to 1.0: its first pack waits for it.
    first = Copy(0, "save", "a", 0.5, [(0.0, 0.01, 0.0), (0.0, 0.01, 0.0)], 4, producer=True)
    sc.queue(first)
    sc.advance(10.0)
    assert first.waited == pytest.approx(0.5)  # the producer: to 1.0, then nothing
    tl2 = StageTimeline()
    tl2.add(0.0, 0.0, 0.0, 1.0)
    sc2 = _copies(tl2, share_save=0.25)
    late = Copy(0, "save", "b", -1.0, [(0.0, 0.01, 0.0)], 2)  # no producer
    late.handoff = 0.6
    sc2.queue(late)
    sc2.advance(10.0)
    assert late.waited == pytest.approx(0.25 * 0.4)  # a quarter of the running forward


def test_a_kernel_waits_every_copy_kernel_queued_before_it_on_the_stream():
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)
    sc = _copies(tl)
    save = Copy(0, "save", "s", 0.2, [(0.0, 0.05, 0.0)], 2, producer=True)
    load = Copy(0, "load", "l", 0.3, [(0.0, 0.01, 0.0)], 4)
    sc.queue(save)
    sc.queue(load)
    sc.advance(10.0)
    # The save's pack waits its producer (to 1.0) and runs to 1.05; the load's
    # unpack, queued at 0.3 behind it on the one stream, runs after it.
    assert save.end == pytest.approx(1.05)
    assert load.waited == pytest.approx(1.05 - 0.3)
    assert [c.req for c in sc.done()] == ["s", "l"]


def test_a_rank_s_workers_take_its_copies_first_come_first_served():
    tl = StageTimeline()
    sc = _copies(tl, load=1)
    a = Copy(0, "load", "a", 0.0, [(1.0, None, 0.0)], 4)
    b = Copy(0, "load", "b", 0.1, [(1.0, None, 0.0)], 4)
    sc.queue(a)
    sc.queue(b)
    assert sc
    sc.advance(0.5)
    assert a.end is None  # not decided before its kernel's enqueue (1.0)
    sc.advance(5.0)
    assert (a.start, a.end, b.start, b.end) == (0.0, 1.0, 1.0, 2.0)
    empty = Copy(0, "load", "c", 3.0, [], 0)  # nothing to copy: ends where it starts
    sc.queue(empty)
    assert empty.end == 3.0


def test_a_load_fails_at_the_window_its_reply_did_not_find():
    law = [0.002, 0.001, 0.01]
    assert load_steps(law, 4, 10, None) == [
        (0.004, 0.01, 0.0),
        (0.004, 0.01, 0.0),
        (0.002, 0.01, 0.002),
    ]
    assert load_steps(law, 4, 10, 1) == [(0.004, 0.01, 0.0), (0.004, None, 0.002)]
    assert load_steps(law, 4, 10, 0) == [(0.004, None, 0.002)]


def test_a_save_looks_up_each_window_and_packs_only_those_with_missing_chunks():
    law = [0.001, 0.0001, 0.0003, 0.0002]
    assert save_steps(law, [2, 0, 1]) == [
        (0.0001, 0.0003, 0.0004),
        (0.0001, None, 0.0),
        (0.0001, 0.0003, 0.0002 + 0.001),
    ]


# --- the entry ----------------------------------------------------------------------


def test_the_entry_may_state_its_stage_stream_field_and_the_switch_reads_it():
    e = _entry(world=1, stage_stream=_terms())
    check_entry(e)  # an optional field the check knows
    assert stage_stream.check_terms(e)["share"] == {"load": 0.0, "save": 0.25}
    with pytest.raises(ValueError, match="states no stage_stream"):
        stage_stream.check_terms(_entry(world=1))


@pytest.mark.parametrize(
    "changed, match",
    [
        ({"load": [[0.0, 0.0]]}, "stage_stream.load"),
        ({"save": [[0.0, -1.0, 0.0, 0.0]]}, "stage_stream.save"),
        ({"load_window": [0]}, "load_window"),
        ({"share": {"load": 0.0, "save": 1.5}}, "share"),
    ],
)
def test_a_stage_stream_field_s_laws_windows_and_shares_are_checked(changed, match):
    with pytest.raises(ValueError, match=match):
        stage_stream.check_terms(_entry(world=1, stage_stream=_terms() | changed))


# --- the notes between stages -------------------------------------------------------


class _Socket:
    def __init__(self):
        self.sent = []

    def send(self, data, copy=True):
        self.sent.append(pickle.loads(data))


def test_a_later_stage_notes_its_forwards_and_its_store_hand_offs(monkeypatch):
    from atom.utils import clock

    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setattr(clock, "installed", lambda: SimpleNamespace(read_clock=lambda: 7.0))
    calls = []
    mgr = SimpleNamespace(
        call_func=lambda name, *a, **k: calls.append(name)
        or SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0))
    )
    sock = _Socket()
    engine = SimpleNamespace(
        pp_rank=2, runner_mgr=mgr, pp_transport=SimpleNamespace(_kv_status_send=sock)
    )
    stage_stream.install(engine)
    store_meta = SimpleNamespace(compass_stage_seq=5, requests=[])
    multi = SimpleNamespace(metas=[SimpleNamespace(), store_meta])
    engine.runner_mgr.call_func("process_kvconnector_output", multi)
    engine.runner_mgr.call_func("process_kvconnector_output", SimpleNamespace(metas=[]))
    engine.runner_mgr.call_func("forward", "batch")
    assert calls == ["process_kvconnector_output"] * 2 + ["forward"]
    assert sock.sent == [
        (2, StageNote(2, 7.0, seq=5)),
        (2, StageNote(2, 7.0, window=(7.0, 7.1, 7.2, 8.0))),
    ]


def test_the_head_takes_the_notes_and_leaves_atom_its_own_kv_status(monkeypatch):
    monkeypatch.setenv(stage_stream.ENV, "1")
    queue = [[(1, StageNote(1, 1.0, seq=0)), (1, "atom-output")], [(2, StageNote(2, 2.0, window=(1, 2, 3, 4)))]]
    transport = SimpleNamespace(recv_kv_status=lambda timeout_ms=0: queue.pop(0) if queue else [])
    monkeypatch.setattr(stage_stream, "_READ", None)
    stage_stream._NOTES.clear()
    stage_stream._HELD.clear()
    stage_stream.install(SimpleNamespace(pp_rank=0, pp_transport=transport))
    assert stage_stream.drain() == [StageNote(1, 1.0, seq=0)]
    assert transport.recv_kv_status() == [(1, "atom-output")]  # held for ATOM's read
    assert transport.recv_kv_status() == []  # a note ATOM's read finds goes to the head
    assert stage_stream.drain() == [StageNote(2, 2.0, window=(1, 2, 3, 4))]
    monkeypatch.setattr(stage_stream, "_READ", None)


def test_unset_nothing_is_installed(monkeypatch):
    monkeypatch.delenv(stage_stream.ENV, raising=False)
    engine = SimpleNamespace(pp_rank=1, runner_mgr=SimpleNamespace(call_func=print), pp_transport=object())
    stage_stream.install(engine)
    assert engine.runner_mgr.call_func is print


# --- the shell ------------------------------------------------------------------------


def _shell(world=2, present=None, deadline=99.0):
    from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES

    done, sent, refused = [], [], []
    clock = SimpleNamespace(t=0.0)
    rank = lambda k: SimpleNamespace(
        load_workers=2,
        save_workers=1,
        _do_load=True,
        _do_save=True,
        _guard=lambda kind, fn, req: done.append((k, kind, req.req_id, clock.t)),
        _do_load_req=None,
        _do_save_req=None,
    )
    fake = SimpleNamespace(
        _ranks=[rank(k) for k in range(world)],
        _leases={"r": (deadline, present or {})},
        _namespace="ns",
        _world=world,
        _me="engine-P-pp0",
        chunk=256,
        counts={"saves": 0, "loads": 0, "foreign_loads": 0},
        _client=SimpleNamespace(answer={}),
        _rt=SimpleNamespace(read_clock=lambda: clock.t),
        _xfer="xfer",
        _send=lambda ch, payload: sent.append(payload),
        _past_lease=lambda req, k, start, dl: refused.append((k, start, dl)),
        _stage_terms=_terms(world),
        _per_stage=1,
        _timelines=[StageTimeline() for _ in range(world)],
        _stage_seq=iter(range(100)),
        _stage_pending={},
    )
    fake._stage = StreamCopies(
        [{"load": 2, "save": 1}] * world, fake._timelines, {"load": 0.0, "save": 0.25}
    )
    for name in ("_chunks", "_stage_meta", "_stage_queue", "_stage_run_due", "_stage_finish"):
        setattr(fake, name, functools.partial(getattr(StoreShell, name), fake))
    req = SimpleNamespace(
        req_id="r",
        chunk_hashes=b"".join(bytes([i]) * DIGEST_BYTES for i in range(1, 9)),
        save_spec=SimpleNamespace(skip_leading_tokens=0),
        load_spec=None,
    )
    return fake, req, clock, done, sent, refused


def test_the_head_queues_its_ranks_now_and_a_later_stage_s_at_its_hand_off(monkeypatch):
    fake, req, clock, done, sent, refused = _shell()
    notes = []
    monkeypatch.setattr(stage_stream, "drain", lambda: [notes.pop(0)] if notes else [])
    meta = SimpleNamespace(requests=[req])
    fake._stage_meta(meta)
    assert meta.compass_stage_seq == 0
    assert list(fake._stage_pending) == [0]  # rank 1's save waits for stage 1
    clock.t = 1.0
    fake._stage_run_due()
    assert [d[:3] for d in done] == [(0, "save", "r")]
    # A save of 8 chunks in windows of 2, none held: four lookups, packs and puts.
    put = sent[0]
    assert put[0] == "put" and put[3] == 0.0 and put[4] == pytest.approx(
        4 * (0.0001 + 0.0003 + 2 * 0.00015) + 0.0001
    )
    notes.append(StageNote(1, 2.0, window=(1.9, 1.9, 1.9, 2.5)))
    notes.append(StageNote(1, 2.0, seq=0))
    clock.t = 2.1
    fake._stage_run_due()  # the forward joins stage 1's timeline
    fake._stage_run_due()  # the hand-off queues rank 1's save at 2.0
    assert not fake._stage_pending
    clock.t = 5.0
    fake._stage_run_due()
    k, kind, _, at = done[-1]
    assert (k, kind) == (1, "save")
    start, end = sent[-1][3], sent[-1][4]
    # Its producer, the forward launched by the hand-off, runs to 2.5.
    assert start == 2.0 and end == pytest.approx(2.5 + 0.0003 + 2 * 0.00015 + 3 * (0.0001 + 0.0003 + 2 * 0.00015) + 0.0001)
    assert not refused


def test_a_load_past_its_lease_is_refused_by_name_and_fails_at_its_missing_window():
    from atom.kv_transfer.offload.mooncake_store.keys import chunk_keys

    fake, req, clock, done, sent, refused = _shell(world=1, deadline=-1.0)
    keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 8)
    fake._leases = {"r": (-1.0, {key: "engine-P-pp0" for key in keys[:4]})}
    req.save_spec = None
    req.load_spec = SimpleNamespace(hbm_cached_tokens=0, lmcache_cached_tokens=2048, transfer_end_tokens=None)
    fake._stage_queue(0, "load", req, 0.0)
    clock.t = 1.0
    fake._stage_run_due = functools.partial(StoreShell._stage_run_due, fake)
    import atom.compass.kv.stage_stream as ss

    real = ss.drain
    ss.drain = lambda: []
    try:
        fake._stage_run_due()
    finally:
        ss.drain = real
    # Windows of 4: the first found, the second not: its get, no unpack, the fixed term.
    assert done == [(0, "load", "r", 1.0)]
    assert refused == [(0, 0.0, -1.0)]
    assert fake.counts["loads"] == 1


def test_rank_0_s_copy_logs_at_info_and_every_other_rank_s_at_debug(monkeypatch, caplog):
    """A finished copy's line, word for word: rank 0's at INFO, as `Lanes`
    logs its copies, the other ranks' at DEBUG only."""
    fake, req, clock, done, sent, refused = _shell(world=2)
    monkeypatch.setattr(stage_stream, "drain", lambda: [])
    for k in (0, 1):
        fake._stage_queue(k, "save", req, 0.0)
    clock.t = 5.0
    caplog.set_level(logging.DEBUG, logger="atom.compass.kv.mooncake_store")
    fake._stage_run_due()
    assert sorted(d[:2] for d in done) == [(0, "save"), (1, "save")]
    lines = {
        r.getMessage(): r.levelno
        for r in caplog.records
        if r.getMessage().startswith("compass: mooncake_store save of r,")
    }
    pattern = (
        r"compass: mooncake_store save of r, \d+ chunks: queued at 0\.0, from (\S+) "
        r"to (\S+), (\S+) s on the stream, rank (\d)"
    )
    by_rank = {int(re.fullmatch(pattern, m).group(4)): (m, lv) for m, lv in lines.items()}
    assert {k: lv for k, (_, lv) in by_rank.items()} == {0: logging.INFO, 1: logging.DEBUG}
    puts = {(put[3], put[4]) for put in sent}
    for k, (m, _) in by_rank.items():
        start, end = re.fullmatch(pattern, m).group(1, 2)
        assert (float(start), float(end)) in puts
    caplog.clear()
    caplog.set_level(logging.INFO, logger="atom.compass.kv.mooncake_store")
    for k in (0, 1):
        fake._stage_queue(k, "save", req, 5.0)
    clock.t = 10.0
    fake._stage_run_due()
    assert [
        r.getMessage()[-6:] for r in caplog.records if r.getMessage().startswith("compass: mooncake_store save of r,")
    ] == ["rank 0"]
