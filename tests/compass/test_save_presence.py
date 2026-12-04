# SPDX-License-Identifier: MIT
"""COMPASS_STORE_SAVE_PRESENCE=1 + COMPASS_STORE_SAVE_PERKERNEL (S88 L7, SAVEPX): each save window decided at its start
from the Store's objects then (the shell's shadow of LP mooncake_store's master), held runs skipped, the rest packed and
put; the LP's 'save' message; the per-kernel law. Unset: nothing changes (the stage-stream suites stand)."""
import functools
import json
import math
from types import SimpleNamespace

import pytest

from atom.compass.kv import mooncake_store as ms
from atom.compass.kv import mooncake_store_server as store
from atom.compass.kv import stage_stream
from atom.compass.kv.mooncake_store import StoreShell, _Shadow
from atom.compass.kv.stage_stream import Copy, StageTimeline, StreamCopies

# --- switches ---------------------------------------------------------------------------------------------------


def test_switches(monkeypatch, tmp_path):
    monkeypatch.delenv(ms.SAVE_PRESENCE, raising=False)
    monkeypatch.delenv(ms.SAVE_PERKERNEL, raising=False)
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


# --- the stream: undecided windows, the fence's own seconds -------------------------------------------------------


def _copies(holds=False):
    tl = StageTimeline()
    sc = StreamCopies([{"save": 1, "load": 1}], [tl], {"save": 0.0, "load": 0.0}, launched=True, holds=holds)
    return sc, tl


def test_an_undecided_window_is_decided_at_its_start_and_runs_its_steps():
    sc, _ = _copies()
    seen = []

    def decide(copy, i, t):
        seen.append((i, t))
        # window 0: two runs (two kernels); window 1: held whole (its lookup only)
        copy.steps[i : i + 1] = [(0.1, 0.01, 0.2), (0.0, 0.01, 0.3)] if len(seen) == 1 else [(0.1, None, 0.0)]

    sc.save_step = decide
    copy = Copy(0, "save", "r", 1.0, [None, None], 4, producer=True)
    sc.queue(copy)
    sc.advance(0.5)
    assert seen == [] and copy.end is None  # nothing decided before its start
    sc.advance(10.0)
    t2 = 1.0 + 0.1 + 0.01 + 0.2  # run 1 ends
    t3 = t2 + 0.0 + 0.01 + 0.3  # run 2 ends = window 1's start
    assert seen == [(0, 1.0), (2, pytest.approx(t3))]
    assert copy.end == pytest.approx(t3 + 0.1)


def test_a_fence_s_own_seconds_are_added_unheld_only():
    sc, _ = _copies()
    a = Copy(0, "save", "a", 0.0, [(0.0, 0.01, 0.1)], 1)
    sc.queue(a)
    sc.advance(10.0)
    b_sc, _ = _copies()
    b = Copy(0, "save", "b", 0.0, [(0.0, 0.01, 0.1)], 1, fence_rd=0.005)
    b_sc.queue(b)
    b_sc.advance(10.0)
    assert b.end == pytest.approx(a.end + 0.005)
    # under PP IPC holds: a fence held by a hold returns at its end, nothing added; an unheld one gets its seconds
    sc, tl = _copies(holds=True)
    sc.counts = {"hold_waits": 0, "hold_wait_s": 0.0}
    tl.add(0.0, 0.0, 0.0, 0.0, holds=[(0.0, 0.5)])
    held = Copy(0, "save", "h", 0.0, [(0.0, 0.01, 0.1)], 1, fence_rd=0.005)
    sc.queue(held)
    sc.advance(10.0)
    assert held.end == pytest.approx(0.5 + 0.1)
    sc, tl = _copies(holds=True)
    sc.counts = {"hold_waits": 0, "hold_wait_s": 0.0}
    free = Copy(0, "save", "f", 0.0, [(0.0, 0.01, 0.1)], 1, fence_rd=0.005)
    sc.queue(free)
    sc.advance(10.0)
    assert free.end == pytest.approx(0.01 + 0.005 + 0.1)


# --- the shadow is the master ------------------------------------------------------------------------------------


def _lp_entry(**changed):
    from test_mooncake_store_lp import _entry

    return _entry(**changed)


def test_the_shadow_holds_the_master_s_objects_through_puts_saves_leases_and_rounds():
    """LP mooncake_store and a shadow fed the same engine's messages (puts, a save with window leases, lookups' leases
    off their replies) hold the same objects at every time, eviction rounds included."""
    from test_mooncake_store_lp import XFER, LOOK, _keys, _loop, _serve

    entry = _lp_entry(capacity_bytes=6)
    lp, rt = _loop(entry)
    sh = _Shadow(entry, 10.0, "engine-P1")
    frames = []
    (k0, g0), (k1, g1), (k2, g2), (k3, g3) = (_keys(c) for c in range(4))
    frames.append((1.0, XFER, ("put", k0, g0, 1.0, 1.003)))
    sh.saved(k0, g0, 1.0, 1.003, [], 1.0, kind="put")
    frames.append((1.0, XFER, ("put", k1, g1, 1.0, 1.004)))
    sh.saved(k1, g1, 1.0, 1.004, [], 1.0, kind="put")
    # a save that found chunk 0 at 2.0 (leased) and puts chunk 2, arriving at 2.5
    frames.append((2.5, XFER, ("save", k2, g2, 2.0, 2.01, [(2.0, k0)])))
    sh.saved(k2, g2, 2.0, 2.01, [(2.0, k0)], 2.5)
    frames.append((3.0, LOOK, ("query", "q", k1 + k2)))
    frames.append((12.6, XFER, ("put", k3, g3, 12.6, 12.61)))  # over the capacity mark: rounds evict
    sh.saved(k3, g3, 12.6, 12.61, [], 12.6, kind="put")
    replies = _serve(lp, rt, frames, until=30.0)
    for _, _, (rid, start, deadline, present) in replies:
        got = sh.replied(k1 + k2, deadline)
        sh.advance(deadline - 10.0)
        assert got == present
    sh.advance(30.0)
    view = lambda m: sorted((k, o.published) for k, o in m.objects.items())  # noqa: E731
    assert view(sh.master) == view(lp.master)
    assert lp.counts["evicted"] > 0 and lp.counts["save_presence_calls"] == 1
    assert sh.late == 0 and sh.refused == 0


def test_a_save_leases_its_found_keys_no_earlier_than_its_arrival_and_puts_only_the_rest():
    from test_mooncake_store_lp import XFER, _keys, _loop, _serve

    lp, rt = _loop()
    (k0, g0), (k1, g1) = _keys(0), _keys(1)
    _serve(lp, rt, [(1.0, XFER, ("put", k0, g0, 1.0, 2.0)), (5.0, XFER, ("save", k1, g1, 3.0, 4.0, [(3.0, k0)]))], until=6.0)
    m = lp.master
    assert m.groups[g0[0]].deadline == pytest.approx(5.0 + 10.0)  # leased at max(window, arrival) + TTL
    assert all(m.objects[k].published for k in k1)  # put, published at max(end, arrival)


# --- the shell: windows decided from the shadow -----------------------------------------------------------------


def _presence_shell(monkeypatch, pk=None):
    from test_mooncake_store_stage_stream import _shell

    monkeypatch.setattr(stage_stream, "drain", lambda: [])
    fake, req, clock, done, sent, refused = _shell(world=1)
    fake._send = lambda ch, payload: (sent.append(payload), clock.t + 0.0005)[1]
    fake._take = lambda: None
    fake._shadow = _Shadow(_lp_entry(), 10.0, "engine-P-pp0")
    fake._shadow_checks = []
    fake._pk = pk
    fake._draft_keyed = None
    fake.counts |= {"presence_windows": 0, "presence_found": 0, "presence_runs": 0, "presence_mismatch_keys": 0,
                    "presence_late_events": 0, "presence_refused": 0}
    for name in ("_presence_of", "_save_step", "_shadow_check", "_draft_save_keys"):
        setattr(fake, name, functools.partial(getattr(StoreShell, name), fake))
    fake._stage = StreamCopies([{"load": 2, "save": 1}], fake._timelines, {"load": 0.0, "save": 0.0}, launched=True)
    fake._stage.save_step = fake._save_step
    return fake, req, clock, sent


def test_the_shell_skips_what_the_store_holds_at_each_window_and_puts_the_rest(monkeypatch):
    from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_ids, chunk_keys

    fake, req, clock, sent = _presence_shell(monkeypatch)
    keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 8)
    groups = chunk_group_ids("ns", req.chunk_hashes, 0, 8)
    # the Store holds chunks 4-7 (the top two windows of 2) published at 0.5; the lease saw none
    fake._shadow.saved(keys[4:], groups[4:], 0.4, 0.5, [], 0.4, kind="put")
    fake._leases = {"r": (99.0, {})}
    fake._stage_queue(0, "save", req, 1.0)
    clock.t = 5.0
    fake._stage_run_due()
    (payload,) = sent
    assert payload[0] == "save" and payload[1] == keys[2:4] + keys[0:2]  # only the windows it does not hold, highest first
    assert [t for t, _ in payload[5]] == [1.0, pytest.approx(1.0001)] and payload[5][0][1] == keys[6:8]
    fixed, per_window, per_segment, per_chunk = fake._stage_terms["save"][0]
    # two held windows (their lookups), two packed windows of 2 chunks, the fixed term
    assert payload[4] == pytest.approx(1.0 + 4 * per_window + 2 * (per_segment + 2 * per_chunk) + fixed)
    assert fake.counts["presence_windows"] == 4 and fake.counts["presence_found"] == 4
    assert fake.counts["presence_runs"] == 2


def test_the_per_kernel_law_prices_the_lookup_the_enqueue_the_put_and_the_fence(monkeypatch):
    pk = {"lookup_win": [0.001], "enq_seg": [0.002], "put_chunk": [0.003], "fence_rd": [0.004]}
    fake, req, clock, sent = _presence_shell(monkeypatch, pk=pk)
    fake._leases = {"r": (99.0, {})}
    fake._stage_queue(0, "save", req, 1.0)
    clock.t = 5.0
    fake._stage_run_due()
    (payload,) = sent
    fixed, per_window, per_segment, per_chunk = fake._stage_terms["save"][0]
    # four windows of 2 chunks, none held: each its lookup, enqueue, kernel, fence and put
    assert payload[4] == pytest.approx(1.0 + 4 * (0.001 + 0.002 + per_segment + 0.004 + 2 * 0.003) + fixed)
    assert payload[5] == []


def test_a_run_inside_a_window_is_its_own_kernel(monkeypatch):
    from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_ids, chunk_keys

    fake, req, clock, sent = _presence_shell(monkeypatch)
    fake._stage_terms = dict(fake._stage_terms, save_window=[4])
    keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 8)
    groups = chunk_group_ids("ns", req.chunk_hashes, 0, 8)
    fake._shadow.saved([keys[5]], [groups[5]], 0.4, 0.5, [], 0.4, kind="put")  # window [4, 8) holds chunk 5 only
    fake._leases = {"r": (99.0, {})}
    fake._stage_queue(0, "save", req, 1.0)
    clock.t = 5.0
    fake._stage_run_due()
    (payload,) = sent
    assert payload[1] == keys[6:8] + keys[4:5] + keys[0:4]  # runs highest first: [6, 8), [4, 5), then window [0, 4)
    assert fake.counts["presence_runs"] == 3


def test_a_reply_checks_the_shadow(monkeypatch):
    fake, req, clock, sent = _presence_shell(monkeypatch)
    from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_ids, chunk_keys

    keys = chunk_keys("ns", 0, 1, req.chunk_hashes, 0, 2)
    groups = chunk_group_ids("ns", req.chunk_hashes, 0, 2)
    fake._shadow.saved(keys, groups, 0.0, 0.1, [], 0.0, kind="put")
    got = fake._shadow.replied(keys, 1.0 + 10.0)
    fake._shadow_checks.append((1.0, got, {keys[0]: "engine-P-pp0"}))  # the master found one: a mismatch of one key
    fake._shadow.advance(2.0)
    fake._shadow_check()
    assert fake.counts["presence_mismatch_keys"] == 1 and math.isclose(fake._shadow.master.groups[groups[0]].deadline, 11.0)
