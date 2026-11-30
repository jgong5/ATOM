# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_WINDOW_PUTS=1`` (#3720): a save's objects reach the Store as
ATOM's serial save path puts them (``kv_store/worker.py`` ``_do_save_req`` with
``ATOM_STORE_SAVE_BATCH_CHUNKS`` unset): a draft rank's draft objects first
(``_save_draft_chunks``), then the chunks in windows of ``save_window``
(``pool.window("save", save_workers)``), the highest window first
(``_tail_first_windows``), each its own put, published at its stage-stream
step's end; and the master walks a bucket's ungrouped keys ahead of its groups,
as Mooncake's ``LeaseEvictionIndex::Buckets::Read`` does. So a round that stops
inside a save takes its tail, and the prompt's head, which a hit needs, stays.
Unset, nothing changes."""

import math
from types import SimpleNamespace

import pytest
from test_mooncake_store_draft_keys import (
    CHUNK,
    DRAFT_RANK,
    WORLD,
    _seq,
    _shell,
)
from test_mooncake_store_lp import XFER, _entry, _loop, _serve

from atom.compass.kv import mooncake_store as shell_mod
from atom.compass.kv.mooncake_store import WINDOW_PUTS, StoreShell, window_puts
from atom.compass.kv.mooncake_store_server import Master, Pools
from atom.compass.kv.stage_stream import Copy, StageTimeline, StreamCopies
from atom.kv_transfer.offload.kv_store.keys import (
    chunk_keys,
    draft_chunk_keys,
)
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_ids

FLAGS = ["--eviction_high_watermark_ratio=0.5", "--eviction_ratio=0.05"]


# --- the switch -------------------------------------------------------------------


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("0", False), ("1", True)])
def test_the_switch_reads_its_environment(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv(WINDOW_PUTS, raising=False)
    else:
        monkeypatch.setenv(WINDOW_PUTS, value)
    assert window_puts() is on


def test_the_switch_needs_the_stage_stream_and_hooks_its_steps():
    shell = object.__new__(StoreShell)
    shell._stage = None
    with pytest.raises(ValueError, match="COMPASS_STORE_STAGE_STREAM=1"):
        shell._init_window_puts()
    assert StoreShell._window_puts is False  # unset: the class default
    shell._stage = StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0, "save": 0})
    assert shell._stage.on_step is None  # unset: no step is reported
    shell._init_window_puts()
    assert shell._window_puts and shell._stage.on_step == shell._stage_step


# --- the stream reports each step -------------------------------------------------


def test_each_decided_step_is_reported_from_its_put_or_lookup_to_its_end():
    tl = StageTimeline()
    sc = StreamCopies([{"load": 1, "save": 1}], [tl], {"load": 0.0, "save": 0.0})
    got = []
    sc.on_step = lambda copy, i, start, end: got.append((copy.req, i, start, end))
    # A held window (lookup only), then one packed (0.02 s) and put (0.03 s).
    save = Copy(0, "save", "s", 1.0, [(0.01, None, 0.0), (0.01, 0.02, 0.03)], 4)
    sc.queue(save)
    sc.advance(10.0)
    assert got == [
        ("s", 0, pytest.approx(1.01), pytest.approx(1.01)),
        ("s", 1, pytest.approx(1.04), pytest.approx(1.07)),
    ]
    assert save.end == pytest.approx(1.07)


# --- the shell's puts -------------------------------------------------------------


def _window_shell(draft=True, size=5):
    shell = _shell(on=draft)
    shell._window_puts = True
    shell._stage_terms = {
        "save": [[0.0, 0.0, 0.0, 0.0]] * WORLD,
        "save_window": [size] * WORLD,
    }
    shell._leases = {}
    queued, sent = [], []
    shell._stage = SimpleNamespace(queue=queued.append)
    shell._send, shell._xfer = (lambda ch, payload: sent.append(payload)), "x"
    return shell, queued, sent


def _req(skip=0):
    hashes = prompt_chunk_hashes(_seq(), CHUNK)  # 12 chunks
    return SimpleNamespace(
        req_id=1,
        chunk_hashes=hashes,
        draft_chunks=(9, 12),
        save_spec=SimpleNamespace(skip_leading_tokens=skip),
    )


@pytest.mark.parametrize("draft", [True, False])
@pytest.mark.parametrize("skip, windows", [(0, [(7, 12), (2, 7), (0, 2)]), (24, [(7, 12), (3, 7)])])
def test_a_save_s_puts_go_a_window_at_a_time_highest_first_draft_objects_ahead(
    draft, skip, windows
):
    shell, queued, sent = _window_shell(draft=draft)
    req = _req(skip)
    hashes = req.chunk_hashes
    shell._stage_queue(DRAFT_RANK, "save", req, 1.0)
    [copy] = queued
    assert copy.extra["windows"] == [range(a, b) for a, b in windows]
    assert len(copy.steps) == len(windows)
    copy.start = 1.0
    for i in range(len(windows)):
        shell._stage_step(copy, i, 2.0 + i, 2.5 + i)
    want = []
    if draft:
        objs = draft_chunk_keys("ns", DRAFT_RANK, WORLD, hashes, 9, 12)
        want.append(("wput", objs, objs, 1.0, 1.0))
    for i, (a, b) in enumerate(windows):
        keys = chunk_keys("ns", DRAFT_RANK, WORLD, hashes, a, b)
        want.append(("wput", keys, chunk_group_ids("ns", hashes, a, b), 2.0 + i, 2.5 + i))
    assert sent == want
    # Every chunk of the save once, the head's window last.
    put = [k for p in sent for k in p[1] if "/draft/" not in k]
    assert sorted(put) == sorted(chunk_keys("ns", DRAFT_RANK, WORLD, hashes, skip // CHUNK, 12))


def test_draft_objects_go_in_atom_s_windows_highest_first():
    shell, queued, sent = _window_shell(draft=True, size=2)
    req = _req()
    shell._stage_queue(DRAFT_RANK, "save", req, 1.0)
    [copy] = queued
    copy.start = 1.0
    shell._stage_step(copy, 0, 2.0, 2.5)
    objs = draft_chunk_keys("ns", DRAFT_RANK, WORLD, req.chunk_hashes, 9, 12)
    assert sent[0][1] == objs[1:] + objs[:1]  # chunks 10-11, then 9


def test_a_rank_without_draft_objects_puts_its_windows_only():
    shell, queued, sent = _window_shell(draft=True)
    shell._stage_queue(0, "save", _req(), 1.0)
    [copy] = queued
    copy.start = 1.0
    shell._stage_step(copy, 0, 2.0, 2.5)
    [(kind, keys, _, _, _)] = sent
    assert kind == "wput" and not any("/draft/" in k for k in keys)


def test_a_load_s_steps_put_nothing_and_a_finished_save_sends_no_put_of_its_own():
    shell, queued, sent = _window_shell()
    shell._stage_step(SimpleNamespace(kind="load"), 0, 1.0, 2.0)
    assert sent == []
    shell._ranks = [SimpleNamespace(_guard=lambda *a: None, _do_save_req=None)] * WORLD
    copy = SimpleNamespace(
        rank=0, req=_req(), kind="save", chunks=12, handoff=0.0, start=1.0, end=2.0, waited=0.0
    )
    shell._stage_finish(copy)
    assert sent == [] and shell.counts["saves"] == 1
    shell._window_puts = False  # unset: the copy's one put at its end
    shell._stage_finish(copy)
    [(kind, keys, _, start, end)] = sent
    assert (kind, len(keys), start, end) == ("put", 12, 1.0, 2.0)


# --- the master -------------------------------------------------------------------


def _draft_key(c):
    return f"ns/draft/w0of1/{c:032x}"


def _chunk_key(c):
    return f"ns/w0of1/{c:032x}"


@pytest.mark.parametrize("keys_first, first_out", [(False, "group"), (True, "draft")])
def test_a_bucket_s_ungrouped_keys_go_ahead_of_its_groups_under_the_switch(keys_first, first_out):
    m = Master(_entry(capacity_bytes=4, chunk_bytes=1, draft_chunk_bytes=1, master=_entry()["master"] + FLAGS))
    if keys_first:
        m.set_keys_first()
    g, d = _chunk_key(1), _draft_key(1)
    m.publish(m.put([g], ["ns/group/1"], "e", 1.0), 1.0)  # the group filed first
    m.publish(m.put([d], [d], "e", 1.02), 1.02)  # the draft object, same bucket
    m.publish(m.put([_chunk_key(2)], ["ns/group/2"], "e", 1.5), 1.5)
    r = m.evict(2.0)  # 3 of 4 over the 0.5 mark: goal ceil(3 x 0.3) = 1
    assert r.goal == 1 and r.objects == 1
    assert r.evicted == (["ns/group/1"] if first_out == "group" else [d])


@pytest.mark.parametrize("keys_first", [False, True])
def test_an_ungrouped_key_moved_by_a_lease_files_ahead_of_the_groups_under_the_switch(keys_first):
    m = Master(_entry(capacity_bytes=3, chunk_bytes=1, draft_chunk_bytes=1, master=_entry()["master"] + FLAGS))
    if keys_first:
        m.set_keys_first()
    d = _draft_key(1)
    m.publish(m.put([d], [d], "e", 0.0), 0.0)
    m.exists([d], 0.5)  # leased to 10.5, still filed in the bucket of 0.0
    m.publish(m.put([_chunk_key(1)], ["ns/group/1"], "e", 10.5), 10.5)  # bucket 105
    r = m.evict(1.0)  # meets the draft object first: moved to bucket 105, behind the group
    assert r.objects == 0 and r.skipped == [(d, "moved")]
    assert (m.groups[d].order < 0) is keys_first
    r = m.evict(11.0)  # 2 of 3 over the 0.5 mark: goal 1, in bucket 105
    assert r.goal == 1
    assert r.evicted == ([d] if keys_first else ["ns/group/1"])


# --- the mechanism: a round that stops inside one save ----------------------------


def _save_master(world_puts):
    """One 40-chunk save in one bucket on a 50-object Store, a 0.5 mark: a round
    evicts ceil(40 x 0.35) = 14 of its objects."""
    m = Master(_entry(capacity_bytes=50, chunk_bytes=1, master=_entry()["master"] + FLAGS))
    keys = [_chunk_key(c) for c in range(40)]
    groups = [f"ns/group/{c}" for c in range(40)]
    if world_puts:
        m.set_keys_first()
        for hi in range(40, 0, -25):  # ATOM's windows of 25, the highest first
            lo = max(0, hi - 25)
            m.publish(m.put(keys[lo:hi], groups[lo:hi], "e", 1.0), 1.0)
    else:
        m.publish(m.put(keys, groups, "e", 1.0), 1.0)
    return m, keys


@pytest.mark.parametrize("world_puts", [False, True])
def test_a_partial_round_takes_the_save_s_head_unset_and_its_tail_under_the_switch(world_puts):
    m, keys = _save_master(world_puts)
    r = m.evict(2.0)
    g = r.objects
    assert g == r.goal == math.ceil(40 * r.target) and 10 < g < 25
    held = [k in m.objects for k in keys]
    prefix = next((i for i, h in enumerate(held) if not h), len(held))
    if world_puts:
        # The tail window's first g go (from chunk 15); chunks 0-14 stay a whole prefix.
        assert prefix == 15 and all(held[15 + g :])
    else:
        assert prefix == 0  # chunk 0 gone: a lookup's hit is 0 with 40 - g chunks held
    assert sum(held) == 40 - g


def test_per_nic_pools_take_the_switch_on_every_pool():
    pools = Pools(_entry(world=2, chunk_bytes=[1, 1], capacity_bytes=[10, 10]))
    pools.set_keys_first()
    assert all(m.keys_first for m in pools.masters)


# --- the loop ---------------------------------------------------------------------


def test_a_wput_is_a_put_and_turns_the_master_s_keys_first_on():
    for kind, on in (("put", False), ("wput", True)):
        lp, rt = _loop()
        keys = [_chunk_key(0)]
        _serve(lp, rt, [(1.0, XFER, (kind, keys, ["g0"], 1.0, 1.5))], until=2.0)
        assert lp.master.keys_first is on and lp.master.objects[keys[0]].published
    assert shell_mod.WINDOW_PUTS == "COMPASS_STORE_WINDOW_PUTS"
