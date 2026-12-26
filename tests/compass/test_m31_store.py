# SPDX-License-Identifier: MIT
"""The Mooncake Store's opt-in pricing the M3.1 kit runs (#3720), each off by
default:

* **STORE_STAGE_STREAM**: each Store copy priced on its own stage's forward
  stream (`compass.engines.atom.kv.stage_stream`); a later stage's timeline and
  hand-offs reach the head as notes on ``kv_status``.
* **STORE_NOTE_AT_PRICE / STORE_LAUNCHED_QUEUE**: a forward joins its stage's
  timeline at its price, and a copy waits exactly the device work queued at its
  enqueue (`StageTimeline.launched`).
* **STORE_SAVE_PRESENCE / STORE_SAVE_PERKERNEL**: a save window decided at its
  start from the shell's shadow of the master; held runs skipped; the
  per-kernel law.
* **STORE_PP_REPORT / STORE_PP_REPORT_PIPE**: a later stage's finished load
  reaches the head as ATOM's downstream loop reports it, one poll deeper with
  the pipe (`ReportPath`).
* **STORE_PAST_LEASE_GET**: a load past its lease asks the master for its keys
  as Mooncake's ``batch_get_into`` does, in place of the refusal.
* **STORE_DRAFT_KEYS**: refused by name, as this ATOM keeps no draft window in
  the Store.
"""

import array
import functools
import json
import pickle
from types import SimpleNamespace

import pytest
from test_mooncake_store_lp import HOP as LP_HOP
from test_mooncake_store_lp import LOOK, XFER, _entry, _keys, _loop, _publish, _serve
from test_mooncake_store_lp import PER_KEY as LP_PER_KEY
from test_mooncake_store_lp import TTL as LP_TTL
from test_mooncake_store_shell import (  # noqa: F401  (factory is a fixture)
    CHUNK,
    CHUNK_BYTES,
    CHUNKS,
    MASTER,
    PER_KEY,
    TOKENS,
    Engine,
    _answered,
    _save,
    _seq,
    factory,
)
from test_mooncake_store_shell import _entry as _shell_entry

from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_ids, chunk_keys
from compass.core.clock import LpId
from compass.core.runfile import ENV
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import connector, stage_stream
from compass.engines.atom.kv import mooncake_store as ms
from compass.engines.atom.kv import mooncake_store_server as store
from compass.engines.atom.kv.lmcache_server import reply_channel
from compass.engines.atom.kv.mooncake_store import PAST_LEASE_GETS, StoreShell, _Shadow
from compass.engines.atom.kv.mooncake_store_server import (
    MooncakeStoreRefusal,
    check_entry,
)
from compass.engines.atom.kv.stage_stream import (
    Copy,
    StageNote,
    StageTimeline,
    StreamCopies,
    load_steps,
    save_steps,
)
from compass.engines.atom.topology import add_mooncake_store, single_engine_table

SAVE_LAW = [0.0001, 0.0001, 0.0003, 0.00015]  # fixed, a window's lookup, a pack kernel, a chunk's put


def _terms(world=1, share_save=0.25):
    return {"load": [[0.002, 0.0002, 0.001]] * world, "save": [SAVE_LAW] * world, "load_window": [4] * world,
            "save_window": [2] * world, "share": {"load": 0.0, "save": share_save}}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(stage_stream, "_PRICED", [])
    monkeypatch.setattr(stage_stream, "PRICE_HOOKS", [], raising=False)
    monkeypatch.setattr(stage_stream, "_READ", None)
    for env in (stage_stream.ENV, stage_stream.NOTE_ENV, stage_stream.LAUNCHED_ENV, stage_stream.REPORT_ENV,
                stage_stream.PIPE_ENV, ms.SAVE_PRESENCE, ms.SAVE_PERKERNEL, store.PAST_LEASE_GET):
        monkeypatch.delenv(env, raising=False)


class _Obj(SimpleNamespace):
    """A stand-in `connector.DEVICE_WATCHERS` can hold (a weak set)."""

    __hash__ = object.__hash__


# --- STORE_STAGE_STREAM: the timeline and the copies on the stream --------------------------------------------------


def test_a_stage_s_timeline_tells_the_queue_ahead_and_the_running_forward():
    tl = StageTimeline()
    tl.add(0.0, 0.1, 0.1, 1.0)  # runs [0.1, 1.0]
    tl.add(0.2, 0.3, 1.0, 1.5)  # queued behind it: [1.0, 1.5]
    assert tl.terms(-1.0) == (-1.0, 0.0)  # nothing launched
    assert tl.terms(0.5) == (pytest.approx(1.5), pytest.approx(0.5))
    assert tl.terms(0.15) == (pytest.approx(1.0), pytest.approx(0.85))  # only the first launched yet
    assert tl.terms(2.0) == (2.0, 0.0)  # the device caught up
    with pytest.raises(ValueError, match="launches its forwards in order"):
        tl.add(0.1, 0.2, 2.0, 3.0)
    tl.forget_before(10.0, keep=1)
    assert tl.terms(0.15) == (0.15, 0.0) and tl.terms(0.5)[0] == pytest.approx(1.5)  # the last one launched kept


def _copies(tl, share_save=0.25, launched=False, load=2):
    return StreamCopies([{"load": load, "save": 1}], [tl], {"load": 0.0, "save": share_save}, launched=launched)


def test_a_load_waits_the_queue_ahead_and_a_save_its_share_of_the_running_forward_and_its_producer():
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)  # running [0, 1]
    tl.add(0.1, 0.1, 1.0, 1.4)  # queued ahead: 0.4 s
    sc = _copies(tl)
    c = Copy(0, "load", "r", 0.2, [(0.1, 0.01, 0.0)], 4)
    sc.queue(c)
    sc.advance(10.0)
    # Enqueued at 0.3: the forward queued ahead (0.4 s), not the running one's 0.7.
    assert c.waited == pytest.approx(0.4) and c.end == pytest.approx(0.3 + 0.4 + 0.01) and sc.done() == [c]
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)
    sc = _copies(tl)
    first = Copy(0, "save", "a", 0.5, [(0.0, 0.01, 0.0), (0.0, 0.01, 0.0)], 4, producer=True)
    sc.queue(first)
    sc.advance(10.0)
    assert first.waited == pytest.approx(0.5)  # its producer runs to 1.0
    late = Copy(0, "save", "b", -1.0, [(0.0, 0.01, 0.0)], 2)  # no producer
    late.handoff = 0.6
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)
    sc = _copies(tl)
    sc.queue(late)
    sc.advance(10.0)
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
    # The save's pack waits its producer (to 1.0) and runs to 1.05; the load's unpack runs after it.
    assert save.end == pytest.approx(1.05) and load.waited == pytest.approx(1.05 - 0.3)
    assert [c.req for c in sc.done()] == ["s", "l"]


def test_a_load_fails_at_the_window_its_reply_did_not_find_and_a_save_packs_only_missing_windows():
    law = [0.002, 0.001, 0.01]
    assert load_steps(law, 4, 10, None) == [(0.004, 0.01, 0.0), (0.004, 0.01, 0.0), (0.002, 0.01, 0.002)]
    assert load_steps(law, 4, 10, 1) == [(0.004, 0.01, 0.0), (0.004, None, 0.002)]
    assert save_steps([0.001, 0.0001, 0.0003, 0.0002], [2, 0, 1]) == [
        (0.0001, 0.0003, 0.0004), (0.0001, None, 0.0), (0.0001, 0.0003, 0.0002 + 0.001)
    ]


def test_the_entry_s_stage_stream_field_is_checked():
    e = _entry(world=1, stage_stream=_terms())
    check_entry(e)  # an optional field the check knows
    assert stage_stream.check_terms(e)["share"] == {"load": 0.0, "save": 0.25}
    with pytest.raises(ValueError, match="states no stage_stream"):
        stage_stream.check_terms(_entry(world=1))
    for changed, match in (({"load": [[0.0, 0.0]]}, "stage_stream.load"), ({"load_window": [0]}, "load_window"),
                           ({"save_window": [10**400]}, "save_window"),
                           ({"save": [[0.0, -1.0, 0.0, 0.0]]}, "stage_stream.save"),
                           ({"load": [[0.0, 10**400, 0.0]]}, "stage_stream.load"),
                           ({"share": {"load": 0.0, "save": 1.5}}, "share")):
        with pytest.raises(ValueError, match=match):
            stage_stream.check_terms(_entry(world=1, stage_stream=_terms() | changed))


# --- STORE_STAGE_STREAM / STORE_NOTE_AT_PRICE: the notes between stages ---------------------------------------------


class _Socket:
    def __init__(self):
        self.sent = []

    def send(self, data, copy=True):
        self.sent.append(pickle.loads(data))


def _stage_engine(monkeypatch, reply, rank=2):
    """A later stage whose engine prices each forward's reply as `call_func` does:
    the reply's hooks, then the clock moved by its predicted_s."""
    from compass.core import runtime as clock

    t = SimpleNamespace(now=7.0)
    monkeypatch.setattr(clock, "installed", lambda: SimpleNamespace(read_clock=lambda: t.now))

    def call_func(name, *a, **k):
        if name != "forward":
            return SimpleNamespace()
        stage_stream.on_reply(reply)
        t.now += reply.predicted_s
        return reply

    sock = _Socket()
    engine = SimpleNamespace(pp_rank=rank, runner_mgr=SimpleNamespace(call_func=call_func),
                             pp_transport=SimpleNamespace(_kv_status_send=sock))
    return engine, sock, t


def test_a_later_stage_notes_its_forwards_and_its_store_hand_offs(monkeypatch):
    from compass.core import runtime as clock

    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setattr(clock, "installed", lambda: SimpleNamespace(read_clock=lambda: 7.0))
    window = (7.0, 7.1, 7.2, 8.0)
    calls = []
    mgr = SimpleNamespace(call_func=lambda name, *a, **k: calls.append(name) or SimpleNamespace(device_window=window))
    sock = _Socket()
    engine = SimpleNamespace(pp_rank=2, runner_mgr=mgr, pp_transport=SimpleNamespace(_kv_status_send=sock))
    stage_stream.install(engine)
    multi = SimpleNamespace(metas=[SimpleNamespace(), SimpleNamespace(compass_stage_seq=5, requests=[])])
    engine.runner_mgr.call_func("process_kvconnector_output", multi)
    engine.runner_mgr.call_func("process_kvconnector_output", SimpleNamespace(metas=[]))
    engine.runner_mgr.call_func("forward", "batch")
    assert calls == ["process_kvconnector_output"] * 2 + ["forward"]
    assert sock.sent == [(2, StageNote(2, 7.0, seq=5)), (2, StageNote(2, 7.0, window=window))]
    unset = SimpleNamespace(pp_rank=1, runner_mgr=SimpleNamespace(call_func=print), pp_transport=object())
    monkeypatch.delenv(stage_stream.ENV)
    stage_stream.install(unset)
    assert unset.runner_mgr.call_func is print  # unset: nothing installed


def test_the_head_takes_the_notes_and_leaves_atom_its_own_kv_status(monkeypatch):
    monkeypatch.setenv(stage_stream.ENV, "1")
    q = [[(1, StageNote(1, 1.0, seq=0)), (1, "atom-output")], [(2, StageNote(2, 2.0, window=(1, 2, 3, 4)))]]
    transport = SimpleNamespace(recv_kv_status=lambda timeout_ms=0: q.pop(0) if q else [])
    stage_stream._NOTES.clear()
    stage_stream._HELD.clear()
    stage_stream.install(SimpleNamespace(pp_rank=0, pp_transport=transport))
    assert stage_stream.drain() == [StageNote(1, 1.0, seq=0)]
    assert transport.recv_kv_status() == [(1, "atom-output")]  # held for ATOM's read
    assert transport.recv_kv_status() == []  # a note ATOM's read finds goes to the head
    assert stage_stream.drain() == [StageNote(2, 2.0, window=(1, 2, 3, 4))]


@pytest.mark.parametrize("note, launched", [(False, False), (True, False), (True, True)])
def test_a_later_stage_notes_each_forward_at_its_price_once(monkeypatch, note, launched):
    monkeypatch.setenv(stage_stream.ENV, "1")
    if note:
        monkeypatch.setenv(stage_stream.NOTE_ENV, "1")
    if launched:
        monkeypatch.setenv(stage_stream.LAUNCHED_ENV, "1")
    target = {"device_target": 7.9} if launched else {}
    reply = SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0), predicted_s=0.5, **target)
    engine, sock, t = _stage_engine(monkeypatch, reply)
    stage_stream.install(engine)
    assert stage_stream.priced_here() is note
    engine.runner_mgr.call_func("forward", "batch")
    assert t.now == pytest.approx(7.5)
    # At its price (7.0), not again at its return; unset, at the return (7.5). The target's end rides the launched queue.
    window = (7.0, 7.1, 7.2, 8.0, 7.9) if launched else (7.0, 7.1, 7.2, 8.0)
    assert sock.sent == [(2, StageNote(2, 7.0 if note else 7.5, window=window))]


def test_the_head_adds_its_own_forward_at_its_price_and_not_again_at_its_return(monkeypatch):
    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setenv(stage_stream.NOTE_ENV, "1")
    head = _Obj(_stage=object(), _timelines=[StageTimeline()], counts={"late_notes": 0}, _decided=7.05)
    head.priced_forward = functools.partial(StoreShell.priced_forward, head)
    head._note_late = functools.partial(StoreShell._note_late, head)
    w = _Obj(device_forward=[].append)
    connector.DEVICE_WATCHERS.add(head)
    try:
        stage_stream.install(SimpleNamespace(pp_rank=0, pp_transport=SimpleNamespace(recv_kv_status=lambda timeout_ms=0: [])))
        stage_stream.on_reply(SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0), predicted_s=0.5))
        assert head._timelines[0].launched(7.05) == pytest.approx(7.2 + 0.5 * 0.8)
        assert head.counts["late_notes"] == 1  # launched at 7.0, a step past 7.05 already decided
        StoreShell.device_forward(head, (7.0, 7.1, 7.2, 8.0))  # its return: already in
        assert len(head._timelines[0]._l0) == 1
        connector.DEVICE_WATCHERS.discard(head)
        got = []
        w = _Obj(device_forward=got.append)
        connector.DEVICE_WATCHERS.add(w)
        connector.forward_returned(SimpleNamespace(device_window=(1, 2, 3, 4)))
        connector.forward_returned(SimpleNamespace(device_window=(1, 2, 3, 4), device_target=3.5))
        assert got == [(1, 2, 3, 4), (1, 2, 3, 4, 3.5)]  # the target's end only where the runner states it
    finally:
        connector.DEVICE_WATCHERS.discard(head)
        connector.DEVICE_WATCHERS.discard(w)


# --- STORE_LAUNCHED_QUEUE ---------------------------------------------------------------------------------------------


def test_the_launched_queue_counts_ended_launches_whole_and_the_launch_in_progress_by_its_share():
    tl = StageTimeline()
    tl.add(0.0, 0.1, 0.1, 1.0)  # launched over [0, 0.1], runs [0.1, 1.0]
    tl.add(0.2, 0.6, 1.0, 1.8, target=1.6)  # its target runs [1.0, 1.6], a drafter's passes to 1.8
    assert tl.launched(-1.0) == -1.0  # nothing launched
    assert tl.launched(0.05) == pytest.approx(0.1 + 0.5 * 0.9)  # half of the first launch
    assert tl.launched(0.15) == pytest.approx(1.0)
    assert tl.launched(0.4) == pytest.approx(1.0 + 0.5 * 0.6)  # half of the second: its target's half
    assert tl.launched(0.7) == pytest.approx(1.8) and tl.launched(2.0) == 2.0
    tl.forget_before(10.0, keep=1)
    assert tl.launched(0.4) == pytest.approx(1.0 + 0.5 * 0.6) and tl.launched(0.05) == 0.05
    clamped = StageTimeline()
    clamped.add(0.0, 1.0, 1.0, 2.0, target=5.0)  # a target outside its run is clamped into it
    assert clamped.launched(0.5) == pytest.approx(1.5)


def test_a_copy_waits_the_work_queued_at_its_enqueue_and_no_share_of_the_running_forward():
    for kind, share in (("load", 0.25), ("save", 1.0)):  # the share is not read
        tl = StageTimeline()
        tl.add(0.0, 0.0, 0.0, 1.0)  # running [0, 1]
        tl.add(0.1, 0.5, 1.0, 1.4)  # in launch at 0.3: half queued
        sc = _copies(tl, share_save=share, launched=True)
        c = Copy(0, kind, kind, 0.2 if kind == "load" else 0.3, [(0.1 if kind == "load" else 0.0, 0.01, 0.0)], 4,
                 producer=kind == "save")
        sc.queue(c)
        sc.advance(10.0)
        assert c.waited == pytest.approx(1.2 - 0.3)  # the running forward and half of the next one's 0.4 s


def _init(monkeypatch, pp, note):
    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setenv(stage_stream.LAUNCHED_ENV, "1")
    if note:
        monkeypatch.setenv(stage_stream.NOTE_ENV, "1")
    else:
        monkeypatch.delenv(stage_stream.NOTE_ENV, raising=False)
    fake = _Obj(_world=4, _ranks=[SimpleNamespace(load_workers=2, save_workers=1)] * 4)
    try:
        StoreShell._init_stage_stream(fake, SimpleNamespace(pipeline_parallel_size=pp), {"world": 4, "stage_stream": _terms(4)})
    finally:
        connector.DEVICE_WATCHERS.discard(fake)
    return fake


def test_on_a_pipeline_the_launched_queue_needs_the_notes_at_their_price(monkeypatch):
    with pytest.raises(ValueError, match=stage_stream.NOTE_ENV):
        _init(monkeypatch, 4, note=False)
    fake = _init(monkeypatch, 4, note=True)
    assert fake._stage._launched and len(fake._timelines) == 4
    fake = _init(monkeypatch, 1, note=False)  # the head returns from its forward before it decides a step
    assert fake._stage._launched and len(fake._timelines) == 1


# --- the shell on the stream ------------------------------------------------------------------------------------------


def _shell(world=2, present=None, deadline=99.0):
    from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES

    done, sent, refused = [], [], []
    clock = SimpleNamespace(t=0.0)

    def rank(k):
        return SimpleNamespace(load_workers=2, save_workers=1, _do_load=True, _do_save=True, _do_load_req=None,
                               _do_save_req=None, _guard=lambda kind, fn, req: done.append((k, kind, req.req_id, clock.t)))

    fake = SimpleNamespace(
        _ranks=[rank(k) for k in range(world)], _leases={"r": (deadline, present or {})}, _namespace="ns", _world=world,
        _me="engine-P-pp0", chunk=256, counts={"saves": 0, "loads": 0, "foreign_loads": 0},
        _client=SimpleNamespace(answer={}), _rt=SimpleNamespace(read_clock=lambda: clock.t), _xfer="xfer",
        _send=lambda ch, payload: sent.append(payload), _past_lease=lambda req, k, start, dl: refused.append((k, start, dl)),
        _stage_terms=_terms(world), _per_stage=1, _timelines=[StageTimeline() for _ in range(world)],
        _stage_seq=iter(range(100)), _stage_pending={},
    )
    fake._stage = StreamCopies([{"load": 2, "save": 1}] * world, fake._timelines, {"load": 0.0, "save": 0.25})
    for name in ("_chunks", "_stage_meta", "_stage_queue", "_stage_run_due", "_stage_finish"):
        setattr(fake, name, functools.partial(getattr(StoreShell, name), fake))
    req = SimpleNamespace(req_id="r", chunk_hashes=b"".join(bytes([i]) * DIGEST_BYTES for i in range(1, 9)),
                          save_spec=SimpleNamespace(skip_leading_tokens=0), load_spec=None)
    return fake, req, clock, done, sent, refused


@pytest.mark.parametrize("launched", [False, True])
def test_the_head_queues_its_ranks_now_and_a_later_stage_s_at_its_hand_off(monkeypatch, launched):
    fake, req, clock, done, sent, refused = _shell()
    if launched:
        fake._stage = StreamCopies([{"load": 2, "save": 1}] * 2, fake._timelines, {"load": 0.0, "save": 0.25},
                                   launched=True)
    notes = []
    monkeypatch.setattr(stage_stream, "drain", lambda: [notes.pop(0)] if notes else [])
    meta = SimpleNamespace(requests=[req])
    fake._stage_meta(meta)
    assert meta.compass_stage_seq == 0 and list(fake._stage_pending) == [0]  # rank 1's save waits for stage 1
    clock.t = 1.0
    fake._stage_run_due()
    assert [d[:3] for d in done] == [(0, "save", "r")]
    lookup, kernel, put = SAVE_LAW[1], SAVE_LAW[2], 2 * SAVE_LAW[3]
    # A save of 8 chunks in windows of 2, none held: four lookups, packs and puts.
    assert (sent[0][0], sent[0][3]) == ("put", 0.0) and sent[0][4] == pytest.approx(4 * (lookup + kernel + put) + 0.0001)
    # Stage 1 priced a forward launched over [1.8, 2.2], its target running [2.0, 2.4] (to 2.5 with a draft).
    notes += [StageNote(1, 1.8, window=(1.8, 2.2, 2.0, 2.5, 2.4)), StageNote(1, 2.0, seq=0)]
    clock.t = 2.1
    fake._stage_run_due()  # the forward joins stage 1's timeline
    fake._stage_run_due()  # the hand-off queues rank 1's save at 2.0
    assert not fake._stage_pending
    clock.t = 5.0
    fake._stage_run_due()
    assert done[-1][:2] == (1, "save") and sent[-1][3] == 2.0 and not refused
    if not launched:  # its producer, the forward launched by the hand-off, runs to 2.5
        assert sent[-1][4] == pytest.approx(2.5 + kernel + put + 3 * (lookup + kernel + put) + 0.0001)
        return
    # The launched queue: the first pack meets the launched share of the target's run; the later ones, enqueued after
    # the launch ended, the whole forward to its drafter's end (2.5).
    tl, t = StageTimeline(), 2.0
    tl.add(1.8, 2.2, 2.0, 2.5, 2.4)
    for w in range(4):
        t = max(tl.launched(t + lookup), tl.launched(2.0) if w == 0 else -1.0, t + lookup) + kernel + put
    assert sent[-1][4] == pytest.approx(t + 0.0001) and tl.launched(2.0001) < 2.5


def test_a_load_past_its_lease_is_refused_by_name_and_fails_at_its_missing_window(monkeypatch):
    fake, req, clock, done, sent, refused = _shell(world=1, deadline=-1.0)
    keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 8)
    fake._leases = {"r": (-1.0, {key: "engine-P-pp0" for key in keys[:4]})}
    req.save_spec = None
    req.load_spec = SimpleNamespace(hbm_cached_tokens=0, lmcache_cached_tokens=2048, transfer_end_tokens=None)
    fake._stage_queue(0, "load", req, 0.0)
    monkeypatch.setattr(stage_stream, "drain", lambda: [])
    clock.t = 1.0
    fake._stage_run_due()
    # Windows of 4: the first found, the second not: its get, no unpack, the fixed term.
    assert done == [(0, "load", "r", 1.0)] and refused == [(0, 0.0, -1.0)] and fake.counts["loads"] == 1


# --- STORE_SAVE_PRESENCE / STORE_SAVE_PERKERNEL -----------------------------------------------------------------------


def test_the_presence_switches(monkeypatch, tmp_path):
    assert not ms.save_presence_on() and ms.save_perkernel_law(2) is None
    monkeypatch.setenv(ms.SAVE_PRESENCE, "yes")
    with pytest.raises(ValueError, match="refused"):
        ms.save_presence_on()
    law = tmp_path / "pk.json"
    law.write_text(json.dumps({f: [0.001, 0.002] for f in ms.PERKERNEL_FIELDS}))
    monkeypatch.setenv(ms.SAVE_PRESENCE, "0")
    monkeypatch.setenv(ms.SAVE_PERKERNEL, str(law))
    with pytest.raises(ValueError, match="without"):
        ms.save_perkernel_law(2)
    monkeypatch.setenv(ms.SAVE_PRESENCE, "1")
    assert ms.save_perkernel_law(2) == {f: [0.001, 0.002] for f in ms.PERKERNEL_FIELDS}
    with pytest.raises(ValueError, match="non-negative"):
        ms.save_perkernel_law(3)
    field = ms.PERKERNEL_FIELDS[0]
    law.write_text(json.dumps({f: [0.001, 10**400] for f in ms.PERKERNEL_FIELDS}))
    with pytest.raises(ValueError, match=f"{field} is .* not 2 non-negative seconds"):
        ms.save_perkernel_law(2)


@pytest.mark.parametrize("dp", [1, 2])
def test_the_shadow_is_refused_beside_another_dp_rank_of_its_own_engine(monkeypatch, dp):
    """Each DP rank's shell calls the Store on its own channels and shadows only
    its own calls, so a DP2 prefill's other rank is another client, as another
    engine is."""
    monkeypatch.setenv(stage_stream.LAUNCHED_ENV, "1")
    table = single_engine_table(admission_s=1e-3, ipc_s=1e-3, stream_s=1e-3, dp=dp)
    add_mooncake_store(table, ["engine"], LP_HOP, dp)
    shell = StoreShell.__new__(StoreShell)
    shell.__dict__.update(_stage=SimpleNamespace(), _look=f"engine->{ms.ENTRY}:lookup#dp0",
                          _xfer=f"engine->{ms.ENTRY}:transfer#dp0", _hop=LP_HOP, _ttl=LP_TTL, _me="engine", _world=1)
    rt = SimpleNamespace(table=table, me=LpId("engine"))
    if dp == 1:  # the Store's one client
        shell._init_save_presence(_entry(), rt)
        assert shell._stage.save_step == shell._save_step
        return
    with pytest.raises(ValueError, match=r"other clients call it: engine->mooncake_store:lookup#dp1, "
                                         r"engine->mooncake_store:transfer#dp1$"):
        shell._init_save_presence(_entry(), rt)


def test_an_undecided_window_is_decided_at_its_start_and_a_fence_s_seconds_are_added_unheld_only():
    sc = StreamCopies([{"save": 1, "load": 1}], [StageTimeline()], {"save": 0.0, "load": 0.0}, launched=True)
    seen = []

    def decide(copy, i, t):  # window 0: two runs (two kernels); window 1: held whole (its lookup only)
        seen.append((i, t))
        copy.steps[i : i + 1] = [(0.1, 0.01, 0.2), (0.0, 0.01, 0.3)] if len(seen) == 1 else [(0.1, None, 0.0)]

    sc.save_step = decide
    copy = Copy(0, "save", "r", 1.0, [None, None], 4, producer=True)
    sc.queue(copy)
    sc.advance(0.5)
    assert seen == [] and copy.end is None  # nothing decided before its start
    sc.advance(10.0)
    t3 = 1.0 + 0.1 + 0.01 + 0.2 + 0.0 + 0.01 + 0.3  # window 1's start
    assert seen == [(0, 1.0), (2, pytest.approx(t3))] and copy.end == pytest.approx(t3 + 0.1)
    ends = {}
    for name, fence, holds in (("a", 0.0, False), ("b", 0.005, False), ("held", 0.005, True)):
        tl = StageTimeline()
        sc = StreamCopies([{"save": 1, "load": 1}], [tl], {"save": 0.0, "load": 0.0}, launched=True, holds=holds)
        if holds:  # under PP_IPC_HOLD a fence held by a hold returns at its end, nothing added
            sc.counts = {"hold_waits": 0, "hold_wait_s": 0.0}
            tl.add(0.0, 0.0, 0.0, 0.0, holds=[(0.0, 0.5)])
        c = Copy(0, "save", name, 0.0, [(0.0, 0.01, 0.1)], 1, fence_rd=fence)
        sc.queue(c)
        sc.advance(10.0)
        ends[name] = c.end
    assert ends["b"] == pytest.approx(ends["a"] + 0.005) and ends["held"] == pytest.approx(0.5 + 0.1)


def test_the_shadow_holds_the_master_s_objects_through_puts_saves_leases_and_rounds():
    """LP mooncake_store and a shadow fed the same messages hold the same objects at every time, rounds included."""
    entry = _entry(capacity_bytes=6)
    lp, rt = _loop(entry)
    sh = _Shadow(entry, 10.0, "engine-P1")
    (k0, g0), (k1, g1), (k2, g2), (k3, g3) = (_keys(c) for c in range(4))
    frames = [(1.0, XFER, ("put", k0, g0, 1.0, 1.003)), (1.0, XFER, ("put", k1, g1, 1.0, 1.004)),
              (2.5, XFER, ("save", k2, g2, 2.0, 2.01, [(2.0, k0)])),  # found chunk 0 at 2.0 (leased), puts chunk 2
              (3.0, LOOK, ("query", "q", k1 + k2)), (12.6, XFER, ("put", k3, g3, 12.6, 12.61))]  # rounds evict
    sh.saved(k0, g0, 1.0, 1.003, [], 1.0, kind="put")
    sh.saved(k1, g1, 1.0, 1.004, [], 1.0, kind="put")
    sh.saved(k2, g2, 2.0, 2.01, [(2.0, k0)], 2.5)
    sh.saved(k3, g3, 12.6, 12.61, [], 12.6, kind="put")
    for _, _, (_, _, deadline, present) in _serve(lp, rt, frames, until=30.0):
        got = sh.replied(k1 + k2, deadline)
        sh.advance(deadline - 10.0)
        assert got == present
    sh.advance(30.0)
    view = lambda m: sorted((k, o.published) for k, o in m.objects.items())  # noqa: E731
    assert view(sh.master) == view(lp.master)
    assert lp.counts["evicted"] > 0 and lp.counts["save_presence_calls"] == 1 and sh.late == sh.refused == 0
    lp, rt = _loop()
    _serve(lp, rt, [(1.0, XFER, ("put", k0, g0, 1.0, 2.0)), (5.0, XFER, ("save", k1, g1, 3.0, 4.0, [(3.0, k0)]))], until=6.0)
    assert lp.master.groups[g0[0]].deadline == pytest.approx(5.0 + 10.0)  # leased at max(window, arrival) + TTL
    assert all(lp.master.objects[k].published for k in k1)  # put, published at max(end, arrival)


def _presence_shell(monkeypatch, pk=None):
    monkeypatch.setattr(stage_stream, "drain", lambda: [])
    fake, req, clock, done, sent, refused = _shell(world=1)
    fake._send = lambda ch, payload: (sent.append(payload), clock.t + 0.0005)[1]
    fake._take, fake._shadow_checks, fake._pk = (lambda: None), [], pk
    fake._shadow = _Shadow(_entry(), 10.0, "engine-P-pp0")
    fake.counts |= dict.fromkeys(("presence_windows", "presence_found", "presence_runs", "presence_mismatch_keys",
                                  "presence_late_events", "presence_refused"), 0)
    for name in ("_presence_of", "_save_step", "_shadow_check"):
        setattr(fake, name, functools.partial(getattr(StoreShell, name), fake))
    fake._stage = StreamCopies([{"load": 2, "save": 1}], fake._timelines, {"load": 0.0, "save": 0.0}, launched=True)
    fake._stage.save_step = fake._save_step
    fake._leases = {"r": (99.0, {})}
    return fake, req, clock, sent


def test_the_shell_skips_what_the_store_holds_at_each_window_and_prices_on_the_per_kernel_law(monkeypatch):
    fake, req, clock, sent = _presence_shell(monkeypatch)
    keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 8)
    # the Store holds chunks 4-7 (the top two windows of 2) published at 0.5; the lease saw none
    fake._shadow.saved(keys[4:], chunk_group_ids("ns", req.chunk_hashes, 0, 8)[4:], 0.4, 0.5, [], 0.4, kind="put")
    fake._stage_queue(0, "save", req, 1.0)
    clock.t = 5.0
    fake._stage_run_due()
    (payload,) = sent
    assert payload[0] == "save" and payload[1] == keys[2:4] + keys[0:2]  # only the windows it does not hold, highest first
    assert [t for t, _ in payload[5]] == [1.0, pytest.approx(1.0001)] and payload[5][0][1] == keys[6:8]
    fixed, per_window, per_segment, per_chunk = fake._stage_terms["save"][0]
    assert payload[4] == pytest.approx(1.0 + 4 * per_window + 2 * (per_segment + 2 * per_chunk) + fixed)
    assert (fake.counts["presence_windows"], fake.counts["presence_found"], fake.counts["presence_runs"]) == (4, 4, 2)
    pk = {"lookup_win": [0.001], "enq_seg": [0.002], "put_chunk": [0.003], "fence_rd": [0.004]}
    fake, req, clock, sent = _presence_shell(monkeypatch, pk=pk)
    fake._stage_queue(0, "save", req, 1.0)
    clock.t = 5.0
    fake._stage_run_due()
    (payload,) = sent
    # four windows of 2 chunks, none held: each its lookup, enqueue, kernel, fence and put
    assert payload[4] == pytest.approx(1.0 + 4 * (0.001 + 0.002 + per_segment + 0.004 + 2 * 0.003) + fixed)
    assert payload[5] == []


# --- STORE_PP_REPORT / STORE_PP_REPORT_PIPE ---------------------------------------------------------------------------


def test_the_report_switches_and_the_idle_wait(monkeypatch):
    assert not stage_stream.report_enabled() and not stage_stream.pipe_enabled() and stage_stream.check_pipe() is False
    monkeypatch.setenv(stage_stream.PIPE_ENV, "1")
    monkeypatch.setenv(stage_stream.ENV, "1")
    with pytest.raises(ValueError, match="pipelines the report"):
        stage_stream.check_pipe()
    monkeypatch.setenv(stage_stream.REPORT_ENV, "1")
    assert stage_stream.report_enabled() and stage_stream.check_pipe() is True
    plain = {"kv_connector": "multi", "connectors": [{"kv_role": "kv_producer", "kv_connector": "mooncake"}]}
    chunked = {"kv_connector": "mooncake", "kv_role": "kv_producer", "enable_chunked_transfer": True}
    assert stage_stream.idle_poll_s(plain) == stage_stream.idle_poll_s(json.dumps(plain)) == 0.1
    assert stage_stream.idle_poll_s(chunked) == 0.001 and stage_stream.idle_poll_s(chunked | {"kv_role": "kv_consumer"}) == 0.1


def test_the_report_is_refused_without_the_stage_stream(monkeypatch):
    assert stage_stream.check_report() is False
    monkeypatch.setenv(stage_stream.REPORT_ENV, "1")
    with pytest.raises(ValueError, match=f"{stage_stream.REPORT_ENV}=1 is refused without {stage_stream.ENV}=1"):
        stage_stream.check_report()  # a later stage's loads as no stage stream prices them: no effect
    monkeypatch.setenv(stage_stream.ENV, "1")
    assert stage_stream.check_report() is True


STORE_SWITCHES = [(stage_stream.enabled, stage_stream.ENV), (stage_stream.report_enabled, stage_stream.REPORT_ENV),
                  (stage_stream.pipe_enabled, stage_stream.PIPE_ENV), (stage_stream.note_at_price, stage_stream.NOTE_ENV),
                  (stage_stream.launched_queue, stage_stream.LAUNCHED_ENV), (ms.save_presence_on, ms.SAVE_PRESENCE),
                  (store.past_lease_get, store.PAST_LEASE_GET)]


@pytest.mark.parametrize("read, name", STORE_SWITCHES, ids=[name for _, name in STORE_SWITCHES])
def test_a_store_switch_is_on_at_1_off_unset_or_0_and_refused_otherwise(monkeypatch, read, name):
    assert read() is False
    for value, on in (("0", False), ("", False), ("1", True)):
        monkeypatch.setenv(name, value)
        assert read() is on
    for value in ("true", "2", "off"):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=f"{name}='{value}' is refused"):
            read()


def test_the_head_s_shell_takes_the_stage_stream_s_switches_and_field_together(monkeypatch):
    entry = {"world": 1, stage_stream.FIELD: _terms()}
    assert ms.stage_stream_on({"world": 1}) is False  # neither: the lanes, as before
    # The field only the stage stream reads, with its switch off: refused, not ignored.
    with pytest.raises(ValueError, match=f"states {stage_stream.FIELD}, which only {stage_stream.ENV}=1 reads"):
        ms.stage_stream_on(entry)
    monkeypatch.setenv(stage_stream.ENV, "1")
    assert ms.stage_stream_on(entry) is True
    monkeypatch.delenv(stage_stream.ENV)
    for name in (stage_stream.NOTE_ENV, stage_stream.LAUNCHED_ENV, stage_stream.REPORT_ENV):
        monkeypatch.setenv(name, "1")
        with pytest.raises(ValueError, match=stage_stream.ENV):
            ms.stage_stream_on({"world": 1})
        monkeypatch.delenv(name)
    # Every process of the run checks the entry; the switch is the prefill engine's alone.
    check_entry(_entry(**{stage_stream.FIELD: _terms()}))


def _path():
    p = stage_stream.ReportPath(2, 0.1)
    p.sent(0.9, True, None)
    p.forward(1, 0.95, 1.0)  # stage 1 polls at 1.0
    return p


def test_a_load_reports_at_its_forward_s_return_else_at_the_next_idle_pass_or_take():
    p = _path()
    assert p.report_at(1, 1.25, 1.3005) is None  # the pass's word is not in yet
    assert p.report_at(1, 1.25, 1.302) == pytest.approx(1.3) and p.report_at(1, 1.0, 1.5) == 1.0
    assert p.report_at(1, 1.05, 1.202, polls=2) == pytest.approx(1.2)  # the pipe: its second idle pass
    with pytest.raises(ValueError, match="at a poll"):
        p.report_at(1, 1.25, 2.0, polls=0)
    p.sent(1.26, True, None)
    assert p.report_at(1, 1.25, 1.5) is None  # a batch sent before the pass, unheard
    p.forward(1, 1.27, 1.6)
    assert p.report_at(1, 1.25, 1.7) == 1.6  # its forward's return
    p = _path()
    p.sent(1.26, False, 7)
    assert p.report_at(1, 1.25, 1.5) is None  # a metadata with no request, untaken
    p.take(1, 1.27, 7)
    assert p.report_at(1, 1.25, 1.5) == pytest.approx(1.27)


def _report_shell(path, per_stage=1, pipe=False):
    now = {"t": 0.0}
    sh = SimpleNamespace(_rt=SimpleNamespace(read_clock=lambda: now["t"]), _per_stage=per_stage, _pp_path=path,
                         _pp_end={}, _pp_hold=[], _pp_polls=2 if pipe else 1, _pp_lag0={},
                         counts={"pp_report_held": 0, "pp_report_forced": 0, "pp_pipe_head_lagged": 0})
    sh._pp_report = lambda outs: StoreShell._pp_report(sh, outs)
    sh._pp_head_lag = lambda outs: StoreShell._pp_head_lag(sh, outs)
    return sh, now


def _outs(*loaded):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    return [KVConnectorOutput(finished_loading=set(x)) for x in loaded]


@pytest.mark.parametrize("pipe", [False, True])
def test_the_shell_holds_a_later_stage_s_load_until_its_report(pipe):
    sh, now = _report_shell(_path(), pipe=pipe)
    sh._pp_end[("r1", 1)] = 1.05
    now["t"] = 1.11
    held = sh._pp_report(_outs({"r1"}, {"r1"}))
    assert held[0].finished_loading == {"r1"} and held[1].finished_loading == (set() if pipe else {"r1"})
    now["t"] = 1.202
    assert sh._pp_report(_outs(set(), set()))[1].finished_loading == ({"r1"} if pipe else set())
    now["t"] = 5.0
    assert sh._pp_report(_outs(set(), {"r2"}))[1].finished_loading == {"r2"}  # a load it did not price passes
    p = _path()
    p.sent(1.26, True, None)  # never heard of: released after the give-up, counted
    sh, now = _report_shell(p, pipe=pipe)
    sh._pp_end[("r3", 1)] = 1.25
    now["t"] = 2.0
    assert sh._pp_report(_outs(set(), {"r3"}))[1].finished_loading == set()
    now["t"] = 1.25 + stage_stream.REPORT_GIVEUP_S + 1
    assert sh._pp_report(_outs(set(), set()))[1].finished_loading == {"r3"} and sh.counts["pp_report_forced"] == 1


def test_under_the_pipe_the_head_stage_s_loads_come_one_call_late():
    sh, now = _report_shell(_path(), per_stage=2, pipe=True)
    outs = sh._pp_head_lag(_outs({"a"}, {"b"}, {"c"}))  # ranks 0, 1 = stage 0; rank 2 = stage 1
    assert [o.finished_loading for o in outs] == [set(), set(), {"c"}]
    outs = sh._pp_head_lag(_outs(set(), set(), set()))
    assert [o.finished_loading for o in outs] == [{"a"}, {"b"}, set()]
    assert sh.counts["pp_pipe_head_lagged"] == 2 and sh._pp_lag0 == {}


# --- STORE_PAST_LEASE_GET ---------------------------------------------------------------------------------------------


def test_the_lp_serves_a_get_as_a_renewal_and_leases_what_it_holds_again(monkeypatch):
    for value, on in (("", False), ("0", False), ("1", True)):
        monkeypatch.setenv(store.PAST_LEASE_GET, value)
        assert store.past_lease_get() is on
    assert ms.PAST_LEASE_GETS == compass_run.PAST_LEASE_GETS
    lp, rt = _loop()
    _publish(lp.master, 0, 1.0)
    _publish(lp.master, 1, 1.0)
    gone = "ns/w0of2/" + "f" * 32
    got = _serve(lp, rt, [(2.0, LOOK, ("query", "q1", _keys(0)[0] + _keys(1)[0])), (2.0, LOOK, ("query", "q2", _keys(1)[0])),
                          (2.0 + LP_HOP / 2, LOOK, ("get", "g1", [*_keys(0)[0], gone]))])
    # behind the renewals and gets ahead, before the queued queries
    assert [(ch, p[0]) for ch, _, p in got] == [(reply_channel(LOOK), q) for q in ("q1", "g1", "q2")]
    g_start = 2.0 + 4 * LP_PER_KEY + 2 * LP_HOP
    e_g = g_start + 3 * LP_PER_KEY
    _, arrival, (_, start, deadline, present) = got[1]
    assert (arrival, start, deadline) == pytest.approx((e_g + LP_HOP, g_start, e_g + LP_TTL))
    assert present == dict.fromkeys(_keys(0)[0], "engine-P0")  # a key it does not hold left out
    assert lp.master.groups[_keys(0)[1][0]].deadline == pytest.approx(e_g + LP_TTL)
    assert (lp.counts["gets"], lp.counts["get_missing_keys"]) == (1, 1)


def test_a_get_past_the_lease_finds_what_eviction_left_and_misses_what_it_took():
    """Chunk 0, leased by a lookup at 2.5 s to 12.5 s, is moved past by the round at 13 s, which takes chunk 1. A get
    at 14 s finds chunk 0, serves it and leases it again; it misses chunk 1."""
    lp, rt = _loop(_entry(capacity_bytes=6))
    m = lp.master
    _publish(m, 0, 1.0)
    _publish(m, 1, 2.0)
    assert sorted(m.exists(_keys(0)[0], 2.5)) == _keys(0)[0]
    _publish(m, 2, 13.0)
    r = m.evict(m.next_tick(13.0))
    assert r.evicted == [_keys(1)[1][0]] and (_keys(0)[1][0], "moved") in r.skipped
    [(_, _, (_, _, deadline, present))] = _serve(lp, rt, [(14.0, LOOK, ("get", "g", _keys(0)[0] + _keys(1)[0]))])
    assert sorted(present) == _keys(0)[0] and m.groups[_keys(0)[1][0]].deadline == pytest.approx(deadline)
    assert lp.counts["gets"] == 1 and lp.counts["get_missing_keys"] == 2


def _prompt(req_id: int, base: int):
    seq = _seq(req_id)
    seq.token_ids = array.array("i", range(base, base + TOKENS))
    return seq


def _past_lease_load(tmp_path, monkeypatch, evict: bool):
    """On the stage stream, a Store of 12.5 chunks and a 1 ms lease: prompt 1 is saved; request 2 looks it up at
    about 0.1 s (its reply's lease runs out at once); prompt 3 is saved after 0.25 s and, with `evict`, prompt 4 after
    0.35 s, whose bytes take the Store over its mark. Request 2's load then starts past its lease."""
    monkeypatch.setenv(stage_stream.ENV, "1")
    stage = {"load": [[0.002, 0.0002, 0.001]], "save": [SAVE_LAW], "load_window": [4], "save_window": [2],
             "share": {"load": 0.0, "save": 0.25}}
    entry = _shell_entry(lookup_s=[2 * 2.0**-9, PER_KEY], master=[*MASTER, "--default_kv_lease_ttl=1"],
                         capacity_bytes=CHUNK_BYTES * 25 // 2, stage_stream=stage)
    engine = Engine(tmp_path, monkeypatch, **{store.ENTRY: entry})
    shell, rt = engine.shell, engine.rt
    client = shell._inner._lookup_client
    _save(shell, _prompt(1, 0))
    while rt.now < 0.1:
        engine.step()
    b = _prompt(2, 0)
    assert client.submit(b, "2")
    _answered(engine, client, "2")
    assert shell.get_num_new_matched_tokens(b) == (CHUNKS * CHUNK, True)
    while rt.now < 0.25:
        engine.step()
    _save(shell, _prompt(3, 10_000))
    while rt.now < 0.35:
        engine.step()
    if evict:
        _save(shell, _prompt(4, 20_000))
        for _ in range(5):
            engine.step()
    shell.update_state_after_alloc(b)
    [load] = shell.build_connector_meta().requests
    while not any(str(load.req_id) in done for _, done in engine.reported):
        engine.step()
    engine.step()
    return engine, shell, rt


@pytest.mark.parametrize("evict", [False, True])
def test_a_load_past_its_lease_is_served_from_what_the_master_holds(tmp_path, monkeypatch, factory, evict):  # noqa: F811
    monkeypatch.setenv(store.PAST_LEASE_GET, "1")
    engine, shell, rt = _past_lease_load(tmp_path, monkeypatch, evict)
    stats = shell._inner.get_statistics()
    assert rt.refusals == [] and shell.counts["past_lease_gets"] == 1
    [note] = getattr(rt, PAST_LEASE_GETS)
    gets = [p for _, ch, p in engine.sent if ch.endswith(":lookup#dp0") and p[0] == "get"]
    assert len(gets) == 1 and len(gets[0][2]) == CHUNKS
    if not evict:  # served and leased again, asked as its worker took it
        assert (stats["load_failures"], stats["load_requests"]) == (0, 1) and note["served"]
        assert (note["keys"], note["missing"]) == (CHUNKS, 0) and note["start"] >= note["deadline"]
        assert note["asked_at"] == pytest.approx(note["start"], abs=0.011)
    else:  # the all-or-nothing get fails on the evicted chunks: ATOM prefills from its HBM hit
        assert (stats["load_failures"], stats["load_requests"]) == (1, 0) and not note["served"]
        assert (note["keys"], note["missing"]) == (CHUNKS, 2) and shell.counts["past_lease_gets_failed"] == 1
    handed = engine.finish()
    assert handed["refusals"] == [] and handed["store"]["get_missing_keys"] == (2 if evict else 0)


def test_the_engine_hands_in_its_past_lease_gets_only_when_it_has_any(tmp_path, monkeypatch):
    from compass.core import runtime as clock

    rt = SimpleNamespace(notify=lambda event: None)
    monkeypatch.setattr(clock, "_installed", rt)
    run = {"out_dir": str(tmp_path)}
    compass_run._hand_in(run, "engine-P-pp0", ["x"], priced={})
    assert json.loads((tmp_path / "lp-engine-P-pp0.json").read_text()) == {"refusals": ["x"], "priced": {}}
    setattr(rt, PAST_LEASE_GETS, [{"req": "2", "served": True}])
    compass_run._hand_in(run, "engine-P-pp0", ["x"], priced={})
    assert json.loads((tmp_path / "lp-engine-P-pp0.json").read_text())[PAST_LEASE_GETS] == [{"req": "2", "served": True}]


# --- STORE_DRAFT_KEYS -------------------------------------------------------------------------------------------------


def test_the_draft_keys_switch_is_refused_by_name(monkeypatch):
    """This ATOM keeps no draft window in the Store, so a shell asked to key its
    objects refuses before it builds anything; off, it goes on to its build."""
    name = "COMPASS_STORE_DRAFT_KEYS"
    monkeypatch.setattr("compass.core.runtime._installed", None)
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=f"{name}=1 is refused: .*draft_chunk_keys"):
        StoreShell(None)
    monkeypatch.setenv(name, "true")
    with pytest.raises(ValueError, match=f"{name}='true' is refused"):
        StoreShell(None)
    monkeypatch.setenv(name, "0")
    with pytest.raises(RuntimeError, match="no LP runtime"):
        StoreShell(None)
    assert ms.DRAFT_KEYS == name


def test_an_entry_stating_draft_chunk_bytes_is_refused_as_unknown():
    with pytest.raises(MooncakeStoreRefusal, match="unknown draft_chunk_bytes"):
        check_entry(_entry(draft_chunk_bytes=2))


@pytest.mark.parametrize("switch", ["1", "0", None])
def test_the_kv_store_scheduler_reads_the_lp_clock_only_under_its_switch(
    monkeypatch, factory, switch
):
    """``COMPASS_STORE_LP_CLOCK=1``: the Store's substitute has ATOM's kv_store
    scheduler read the LP clock; unset or 0 it leaves the scheduler's clock alone."""
    import time

    import compass.core.time_shim as shim
    from atom.kv_transfer.offload.kv_store import scheduler

    monkeypatch.setattr(scheduler, "time", time)
    monkeypatch.setenv(ENV, "run.json")
    if switch is None:
        monkeypatch.delenv(ms.LP_CLOCK, raising=False)
    else:
        monkeypatch.setenv(ms.LP_CLOCK, switch)
    ms.substitute()
    assert scheduler.time is (shim if switch == "1" else time)
