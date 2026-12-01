# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_NOTE_AT_PRICE=1`` and ``COMPASS_STORE_LAUNCHED_QUEUE=1`` (#3720 item 58), with
``COMPASS_STORE_STAGE_STREAM=1``: a stage's forward joins its timeline at its price, and a Store copy's
kernel waits for exactly the device work queued on its stage's stream at its enqueue -- every forward
whose launch ended, and the launched share of the forward in launch's target run. Unset, nothing changes."""

import functools
from types import SimpleNamespace

import pytest
from test_mooncake_store_stage_stream import _Socket, _shell, _terms

from atom.compass.kv import connector, stage_stream
from atom.compass.kv.mooncake_store import StoreShell
from atom.compass.kv.stage_stream import Copy, StageNote, StageTimeline, StreamCopies


class _Obj(SimpleNamespace):
    """A stand-in `connector.DEVICE_WATCHERS` can hold (a weak set)."""

    __hash__ = object.__hash__


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(stage_stream, "_PRICED", [])
    for env in (stage_stream.ENV, stage_stream.NOTE_ENV, stage_stream.LAUNCHED_ENV):
        monkeypatch.delenv(env, raising=False)


# --- the launched queue ------------------------------------------------------------


def test_the_launched_queue_counts_ended_launches_whole_and_the_launch_in_progress_by_its_share():
    tl = StageTimeline()
    tl.add(0.0, 0.1, 0.1, 1.0)  # launched over [0, 0.1], runs [0.1, 1.0]
    tl.add(0.2, 0.6, 1.0, 1.8, target=1.6)  # its target runs [1.0, 1.6], a drafter's passes to 1.8
    assert tl.launched(-1.0) == -1.0  # nothing launched
    # Half of the first launch: half of its device run is queued.
    assert tl.launched(0.05) == pytest.approx(0.1 + 0.5 * 0.9)
    assert tl.launched(0.15) == pytest.approx(1.0)  # the first launched, the second not begun
    # Half of the second launch: its target's half, after the first forward.
    assert tl.launched(0.4) == pytest.approx(1.0 + 0.5 * 0.6)
    assert tl.launched(0.7) == pytest.approx(1.8)  # both launched: to the drafter's end
    assert tl.launched(2.0) == 2.0  # the device caught up
    tl.forget_before(10.0, keep=1)
    assert tl.launched(0.4) == pytest.approx(1.0 + 0.5 * 0.6)  # the last one kept, its fields aligned
    assert tl.launched(0.05) == 0.05  # the first forgotten
    # A target outside its run is clamped into [d0, d1].
    tl2 = StageTimeline()
    tl2.add(0.0, 1.0, 1.0, 2.0, target=5.0)
    assert tl2.launched(0.5) == pytest.approx(1.5)


def _copies(tl, launched=True, share_save=0.25):
    return StreamCopies([{"load": 2, "save": 1}], [tl], {"load": 0.0, "save": share_save}, launched=launched)


def test_a_copy_waits_the_work_queued_at_its_enqueue_and_no_share_of_the_running_forward():
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)  # running [0, 1]
    tl.add(0.1, 0.5, 1.0, 1.4)  # in launch at 0.3: half queued
    sc = _copies(tl)
    load = Copy(0, "load", "l", 0.2, [(0.1, 0.01, 0.0)], 4)
    sc.queue(load)
    sc.advance(10.0)
    # Enqueued at 0.3: the running forward (to 1.0) and half of the next one's 0.4 s.
    assert load.waited == pytest.approx(1.2 - 0.3)
    assert load.end == pytest.approx(1.2 + 0.01)
    tl2 = StageTimeline()
    tl2.add(0.0, 0.0, 0.0, 1.0)
    tl2.add(0.1, 0.5, 1.0, 1.4)
    sc2 = _copies(tl2, share_save=1.0)  # the share is not read
    save = Copy(0, "save", "s", 0.3, [(0.0, 0.01, 0.0)], 2, producer=True)
    sc2.queue(save)
    sc2.advance(10.0)
    assert save.waited == pytest.approx(1.2 - 0.3)


def test_a_save_s_first_pack_also_waits_the_work_queued_by_its_hand_off():
    tl = StageTimeline()
    tl.add(0.0, 0.4, 0.0, 1.0)
    sc = _copies(tl)
    # Handed over at 0.4 (the producer fully launched), its lookup takes 0.0 s.
    first = Copy(0, "save", "a", 0.4, [(0.0, 0.01, 0.0)], 2, producer=True)
    sc.queue(first)
    sc.advance(10.0)
    assert first.waited == pytest.approx(1.0 - 0.4)


def test_off_a_copy_is_priced_as_before():
    tl = StageTimeline()
    tl.add(0.0, 0.0, 0.0, 1.0)
    tl.add(0.1, 0.1, 1.0, 1.4)
    sc = _copies(tl, launched=False)
    c = Copy(0, "load", "r", 0.2, [(0.1, 0.01, 0.0)], 4)
    sc.queue(c)
    sc.advance(10.0)
    assert c.waited == pytest.approx(0.4)  # the forward queued ahead, not the running one


# --- the notes at their price --------------------------------------------------------


def _priced_clock(monkeypatch):
    """A clock whose `charge` advances it by a reply's predicted_s, as the engine's call_func does."""
    from atom.utils import clock

    t = SimpleNamespace(now=7.0)
    monkeypatch.setattr(clock, "installed", lambda: SimpleNamespace(read_clock=lambda: t.now))

    def charge(reply):
        t.now += getattr(reply, "predicted_s", 0.0) or 0.0
        return reply

    monkeypatch.setattr(clock, "charge", charge)
    return clock, t


def _stage_engine(clock, reply, rank=2):
    calls = []

    def call_func(name, *a, **k):
        calls.append(name)
        return clock.charge(reply) if name == "forward" else SimpleNamespace()

    sock = _Socket()
    engine = SimpleNamespace(pp_rank=rank, runner_mgr=SimpleNamespace(call_func=call_func),
                             pp_transport=SimpleNamespace(_kv_status_send=sock))
    return engine, sock, calls


def test_a_later_stage_notes_each_forward_at_its_price_once(monkeypatch):
    clock, t = _priced_clock(monkeypatch)
    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setenv(stage_stream.NOTE_ENV, "1")
    reply = SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0), predicted_s=0.5)
    engine, sock, calls = _stage_engine(clock, reply)
    stage_stream.install(engine)
    engine.runner_mgr.call_func("forward", "batch")
    assert t.now == pytest.approx(7.5)  # charged
    # Sent at 7.0, as the engine took the reply and before the charge; not again at the return.
    assert sock.sent == [(2, StageNote(2, 7.0, window=(7.0, 7.1, 7.2, 8.0)))]
    assert stage_stream.priced_here()


def test_with_the_launched_queue_the_note_carries_the_target_s_end(monkeypatch):
    clock, t = _priced_clock(monkeypatch)
    for env in (stage_stream.ENV, stage_stream.NOTE_ENV, stage_stream.LAUNCHED_ENV):
        monkeypatch.setenv(env, "1")
    reply = SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0), device_target=7.9, predicted_s=0.5)
    engine, sock, _ = _stage_engine(clock, reply, rank=1)
    stage_stream.install(engine)
    engine.runner_mgr.call_func("forward", "batch")
    assert sock.sent == [(1, StageNote(1, 7.0, window=(7.0, 7.1, 7.2, 8.0, 7.9)))]


def test_unset_the_note_waits_for_the_return_as_before(monkeypatch):
    clock, t = _priced_clock(monkeypatch)
    monkeypatch.setenv(stage_stream.ENV, "1")
    reply = SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0), predicted_s=0.5)
    engine, sock, _ = _stage_engine(clock, reply)
    charge = clock.charge
    stage_stream.install(engine)
    assert clock.charge is charge and not stage_stream.priced_here()
    engine.runner_mgr.call_func("forward", "batch")
    assert sock.sent == [(2, StageNote(2, 7.5, window=(7.0, 7.1, 7.2, 8.0)))]


def test_the_head_adds_its_own_forward_at_its_price_and_not_again_at_its_return(monkeypatch):
    clock, t = _priced_clock(monkeypatch)
    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setenv(stage_stream.NOTE_ENV, "1")
    monkeypatch.setattr(stage_stream, "_READ", None)
    transport = SimpleNamespace(recv_kv_status=lambda timeout_ms=0: [])
    head = _Obj(_stage=object(), _timelines=[StageTimeline()], counts={"late_notes": 0}, _decided=7.05)
    head.priced_forward = functools.partial(StoreShell.priced_forward, head)
    head._note_late = functools.partial(StoreShell._note_late, head)
    watchers = connector.DEVICE_WATCHERS
    watchers.add(head)
    try:
        stage_stream.install(SimpleNamespace(pp_rank=0, pp_transport=transport))
        reply = SimpleNamespace(device_window=(7.0, 7.1, 7.2, 8.0), predicted_s=0.5)
        clock.charge(reply)
        assert head._timelines[0].launched(7.05) == pytest.approx(7.2 + 0.5 * 0.8)
        assert head.counts["late_notes"] == 1  # launched at 7.0, a step past 7.05 already decided
        StoreShell.device_forward(head, (7.0, 7.1, 7.2, 8.0))  # its return: already in
        assert len(head._timelines[0]._l0) == 1
    finally:
        watchers.discard(head)
        monkeypatch.setattr(stage_stream, "_READ", None)


def test_a_forward_s_return_hands_the_target_s_end_only_where_the_runner_states_it(monkeypatch):
    got = []
    w = _Obj(device_forward=got.append)
    connector.DEVICE_WATCHERS.add(w)
    try:
        connector.forward_returned(SimpleNamespace(device_window=(1, 2, 3, 4)))
        connector.forward_returned(SimpleNamespace(device_window=(1, 2, 3, 4), device_target=3.5))
    finally:
        connector.DEVICE_WATCHERS.discard(w)
    assert got == [(1, 2, 3, 4), (1, 2, 3, 4, 3.5)]


# --- the shell: refusals by topology, and a later stage's copy on the launched queue -----


def _init(monkeypatch, pp, note):
    monkeypatch.setenv(stage_stream.ENV, "1")
    monkeypatch.setenv(stage_stream.LAUNCHED_ENV, "1")
    if note:
        monkeypatch.setenv(stage_stream.NOTE_ENV, "1")
    world = 4
    fake = _Obj(_world=world, _ranks=[SimpleNamespace(load_workers=2, save_workers=1)] * world)
    entry = {"world": world, "stage_stream": _terms(world)}
    try:
        StoreShell._init_stage_stream(fake, SimpleNamespace(pipeline_parallel_size=pp), entry, False)
    finally:
        connector.DEVICE_WATCHERS.discard(fake)
    return fake


@pytest.mark.parametrize("pp", [2, 4])
def test_on_a_pipeline_the_launched_queue_needs_the_notes_at_their_price(monkeypatch, pp):
    with pytest.raises(ValueError, match=stage_stream.NOTE_ENV):
        _init(monkeypatch, pp, note=False)
    fake = _init(monkeypatch, pp, note=True)
    assert fake._stage._launched and len(fake._timelines) == pp


def test_without_a_pipeline_the_launched_queue_stands_alone(monkeypatch):
    fake = _init(monkeypatch, 1, note=False)  # the head returns from its forward before it decides a step
    assert fake._stage._launched and len(fake._timelines) == 1


def test_a_later_stage_s_save_waits_the_launched_share_of_its_forward_in_launch(monkeypatch):
    fake, req, clock, done, sent, refused = _shell()
    fake._stage = StreamCopies([{"load": 2, "save": 1}] * 2, fake._timelines, {"load": 0.0, "save": 0.25}, launched=True)
    notes = []
    monkeypatch.setattr(stage_stream, "drain", lambda: [notes.pop(0)] if notes else [])
    meta = SimpleNamespace(requests=[req])
    fake._stage_meta(meta)
    # Stage 1 priced a forward launched over [1.8, 2.2], its target running [2.0, 2.4] (to 2.5 with a draft).
    notes.append(StageNote(1, 1.8, window=(1.8, 2.2, 2.0, 2.5, 2.4)))
    notes.append(StageNote(1, 2.0, seq=0))
    clock.t = 2.0
    fake._stage_run_due()
    fake._stage_run_due()
    clock.t = 5.0
    fake._stage_run_due()
    k, kind, _, at = done[-1]
    assert (k, kind) == (1, "save")
    # Four windows of 2, none held: each a lookup (0.1 ms), then its pack kernel once the work queued
    # at its enqueue has run, then its put; the first meets half of the launch in progress, the later
    # ones, enqueued after the launch ended, the whole forward to its drafter's end (2.5).
    t, kernel, put = 2.0, 0.0003, 2 * 0.00015
    tl = StageTimeline()
    tl.add(1.8, 2.2, 2.0, 2.5, 2.4)
    for w in range(4):
        t1 = t + 0.0001
        ready = max(tl.launched(t1), tl.launched(2.0) if w == 0 else -1.0, t1)
        t = ready + kernel + put
    assert sent[-1][3] == 2.0
    assert sent[-1][4] == pytest.approx(t + 0.0001)
    first = 2.0 + (2.0001 - 1.8) / 0.4 * 0.4  # the launched share of [2.0, 2.4]
    assert first == pytest.approx(tl.launched(2.0001)) and first < 2.5
