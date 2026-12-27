# SPDX-License-Identifier: MIT
"""LP `mooncake_store`'s master does no work a lease, a round or a pool
lookup does not need: a renewal pushes no deadline entry, a round frees a
group's bytes without sizing its keys again and leaves a group under lease in
its place, a pool reads the rank of each key directory once. Its rounds, ticks, lookups and puts stay those of a walk over
the groups in filing order, checked step by step on random traffic."""

import functools
import math
import random
from collections import Counter
from types import SimpleNamespace

import pytest
from test_mooncake_store_lp import MASTER, _entry, _group, _keys, _publish

from compass.engines.atom.kv import mooncake_store_server as store
from compass.engines.atom.kv.mooncake_store_server import (
    Master,
    MooncakeStoreRefusal,
    Round,
    _bucket,
    _wake,
)


def test_a_renewal_pushes_no_deadline_entry_and_the_tick_reads_the_lease():
    m = Master(_entry(capacity_bytes=4))  # 4 of 4 B: above the mark
    _publish(m, 0, 1.0)
    _publish(m, 1, 2.0)
    entries = len(m._deadlines)
    for k in range(100):
        m.exists(_keys(0)[0], 3.0 + k / 100)  # group 0 to 13.99 s
    assert len(m._deadlines) == entries
    assert m.next_tick(1.5) == 2.0  # group 1's lease
    m.exists(_keys(1)[0], 2.5)  # group 1 to 12.5 s
    assert m.next_tick(2.6) == 12.5 and len(m._deadlines) == entries


def test_a_round_frees_a_group_s_bytes_without_sizing_its_keys_again(monkeypatch):
    m = Master(_entry(world=2, chunk_bytes=[3, 5], capacity_bytes=16))
    _publish(m, 0, 1.0)
    _publish(m, 1, 2.0)
    monkeypatch.setattr(m, "size", lambda key: pytest.fail(f"sized {key} again"))
    r = m.evict(m.next_tick(3.0))
    assert (r.evicted, r.objects, m.used) == ([_group(0)], 2, 8)


def test_a_group_a_round_passes_under_lease_keeps_its_place_in_its_bucket():
    """Groups 0, 1 and 2 filed in one bucket, 0 leased past the first round:
    that round passes 0 and takes 1, its goal; the next takes 0 before 2."""
    flags = ["--default_kv_lease_ttl=50", "--eviction_high_watermark_ratio=0.4"]
    m = Master(_entry(capacity_bytes=6, master=MASTER + flags))
    for chunk in range(3):
        _publish(m, chunk, 1.0 + chunk / 100, world=1)
    m.exists(_keys(0, 1)[0], 1.03)  # group 0 to 1.08 s, in the same bucket
    r = m.evict(1.05)
    assert (r.evicted, r.skipped) == ([_group(1, 1)], [(_group(0, 1), "lease")])
    assert m.evict(1.09).evicted == [_group(0, 1)]


def test_a_pool_reads_the_rank_of_each_key_directory_once(monkeypatch):
    pools = store.master_of(_entry(world=2, capacity_bytes=[100, 100]))
    calls, rank = [], store.KEY_RANK
    monkeypatch.setattr(
        store,
        "KEY_RANK",
        SimpleNamespace(search=lambda s: calls.append(s) or rank.search(s)),
    )
    for chunk in range(20):
        _publish(pools, chunk, 1.0)
    assert [m.used for m in pools.masters] == [20, 20] and len(calls) == 2
    with pytest.raises(MooncakeStoreRefusal, match="names no rank"):
        pools.exists(["ns/chunk"], 1.0)


def _walk_tick(m, now):
    """`Master.next_tick` over every filed group's deadline."""
    if not m.used / m.capacity > m.mark:
        return math.inf
    due = [g.deadline for g in m.groups.values() if g.rank is not None]
    if not due:
        return math.inf
    return max(_wake(max(now, min(due))), m._last_wake + 1) / store.TICKS_PER_S


def _walk_round(m, now):
    """`Master.evict` as a walk over the filed groups in (bucket, order), each
    group under lease passed once, its keys sized as they leave."""
    target = max(m.ratio, m.used / m.capacity - m.mark + m.ratio)
    goal = math.ceil(m.filed * min(target, 1.0))
    m._last_wake = _wake(now)
    evicted, gone, skipped, passed = 0, [], [], set()
    while evicted < goal:
        due = [
            (g.rank, g.order, gid)
            for gid, g in m.groups.items()
            if g.rank is not None and g.rank <= _bucket(now) and gid not in passed
        ]
        if not due:
            break
        rank, _, gid = min(due)
        g = m.groups[gid]
        if _bucket(g.deadline) > rank:
            m._file(gid, _bucket(g.deadline))
            skipped.append((gid, "moved"))
        elif now < g.deadline:
            passed.add(gid)
            skipped.append((gid, "lease"))
        else:
            for key in g.published:
                del m.objects[key]
            evicted += len(g.published)
            m.used -= sum(m.size(key) for key in g.published)
            m.filed -= len(g.published)
            g.published, g.rank = [], None
            if not g.pending:
                del m.groups[gid]
            gone.append(gid)
    return Round(target, goal, evicted, gone, skipped)


def _held(store_):
    return [
        (w.used, w.filed, set(w.objects)) for w in getattr(store_, "masters", [store_])
    ]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("capacity", [80, [40, 40]], ids=["one", "pools"])
def test_every_round_tick_lookup_and_put_is_a_walk_s_over_the_filing_order(
    seed, capacity
):
    """Forty chunks of two 1 B keys, the Store holding them all: puts, their
    publications and lookups every 1 to 120 ms, and between them each round
    at its tick, as the LP runs them; leases of 1 s, rounds above half full
    that take half the objects, so a round walks to the bucket of now."""
    flags = [
        "--default_kv_lease_ttl=1000",
        "--eviction_high_watermark_ratio=0.5",
        "--eviction_ratio=0.5",
    ]
    entry = _entry(world=2, capacity_bytes=capacity, master=MASTER + flags)
    m, ref = store.master_of(entry), store.master_of(entry)
    for w in getattr(ref, "masters", [ref]):
        w.next_tick = functools.partial(_walk_tick, w)
        w.evict = functools.partial(_walk_round, w)
    rng, t, pending, rounds = random.Random(seed), 0.0, [], Counter()
    for _ in range(600):
        call = t + rng.choice([0.001, 0.004, 0.03, 0.12])
        while (tick := m.next_tick(t)) <= call:
            assert tick == ref.next_tick(t)
            t = tick
            r = m.evict(t)
            assert r == ref.evict(t)
            rounds.update(why for _, why in r.skipped)
            rounds["evicted"] += r.objects
        assert tick == ref.next_tick(t)
        t = call
        chunks = rng.sample(range(40), 3)
        keys = [k for c in chunks for k in _keys(c)[0]]
        if (op := rng.random()) < 0.4 and len(pending) < 4:
            groups = [g for c in chunks for g in _keys(c)[1]]
            pending.append(m.put(keys, groups, "engine-P0", t))
            assert pending[-1] == ref.put(keys, groups, "engine-P0", t)
        elif op < 0.6 and pending:
            new = pending.pop(rng.randrange(len(pending)))
            m.publish(new, t)
            ref.publish(new, t)
        else:
            assert m.exists(keys, t) == ref.exists(keys, t)
        assert _held(m) == _held(ref)
    assert min(rounds[why] for why in ("evicted", "moved", "lease")) > 0, rounds
