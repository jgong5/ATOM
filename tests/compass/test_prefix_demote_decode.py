# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""`ATOM_P1_PREFIX_DEMOTE_DECODE`: a finished request's KV blocks are freed
tail first, and those holding a token it generated go to the prefix cache's
evict-first end, which `next_reusable_release` reports as `_take_free` spends
it. MiniMax-M3.1's real runs keep it on, so its simulated runs must too: a
conversation's next turn hits the prompt blocks it keeps, not the output."""

import array
import itertools

import pytest
from conftest import MockConfig

from atom.model_engine import block_pool
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.sequence import SequenceStatus


def held(pool, n: int, first_hash: int) -> list[int]:
    """`n` blocks one request holds, each published under its own hash."""
    table = []
    for i in range(n):
        block_id = pool.pop()
        pool.allocate(block_id)
        h = first_hash + i
        pool.publish(block_id, h, array.array("i", [h]))
        table.append(block_id)
    return table


def finish_two(pool):
    """Request B (blocks 0, 1, prompt only) finishes, then request A (blocks
    2 to 5, its output from block 4 on)."""
    b = held(pool, 2, first_hash=100)
    a = held(pool, 4, first_hash=200)
    pool.free_finished(b, first_generated=2)
    pool.free_finished(a, first_generated=2)


@pytest.mark.parametrize(
    ("demote", "order"),
    [
        # Tail first, least recently freed first: B's prompt goes before A's.
        (False, [1, 0, 5, 4, 3, 2]),
        # A's output goes first, then the prompt blocks in the same order.
        (True, [5, 4, 1, 0, 3, 2]),
    ],
)
def test_a_finished_requests_output_is_evicted_first(demote, order):
    pool = BlockPool(num_blocks=6, demote_generated=demote)
    finish_two(pool)
    assert pool.num_reusable_free == 6
    assert [pool.pop() for _ in range(6)] == order


def test_a_hit_takes_a_demoted_block_off_the_evict_first_end():
    pool = BlockPool(num_blocks=6, demote_generated=True)
    finish_two(pool)
    pool.claim(pool.lookup(203))  # block 5, A's last output block
    pool.free(5)  # an unfinished release files it with the cached blocks
    assert [pool.pop() for _ in range(5)] == [4, 1, 0, 3, 2]


@pytest.mark.parametrize("demote", [False, True])
def test_next_reusable_release_is_the_block_a_take_spends(monkeypatch, demote):
    clock = itertools.count(1)
    monkeypatch.setattr(block_pool, "monotonic", lambda: float(next(clock)))
    pool = BlockPool(num_blocks=6, demote_generated=demote)
    pool.stamp_release = True
    finish_two(pool)
    # Each block's release time is the clock's tick at its release, tail
    # first: B's 1, 0 at 1 and 2, then A's 5, 4, 3, 2 at 3, 4, 5, 6.
    times = {1: 1.0, 0: 2.0, 5: 3.0, 4: 4.0, 3: 5.0, 2: 6.0}
    for _ in range(6):
        nxt = pool.next_reusable_release()
        assert nxt == times[pool.pop()]
    assert pool.next_reusable_release() is None


def test_a_pool_without_demotion_keeps_one_order_for_every_release():
    pool = BlockPool(num_blocks=6)
    table = held(pool, 6, first_hash=300)
    pool.free_finished(table, first_generated=2)
    assert [pool.pop() for _ in range(6)] == [5, 4, 3, 2, 1, 0]


def test_the_flag_reaches_the_managers_pool(monkeypatch):
    monkeypatch.setenv("ATOM_P1_PREFIX_DEMOTE_DECODE", "1")
    bm = BlockManager(MockConfig(enable_prefix_caching=True, num_kvcache_blocks=6))
    finish_two(bm.kv)
    assert [bm.kv.pop() for _ in range(6)] == [5, 4, 1, 0, 3, 2]


@pytest.mark.parametrize("finished", [False, True])
def test_deallocate_names_a_finished_requests_first_output_block(
    monkeypatch, seq_factory, finished
):
    bm = BlockManager(MockConfig(num_kvcache_blocks=10, kv_cache_block_size=4))
    calls = []
    monkeypatch.setattr(
        bm.kv,
        "free_finished",
        lambda ids, first: calls.append(("finished", list(ids), first)),
    )
    monkeypatch.setattr(
        bm.kv, "free_many", lambda ids: calls.append(("many", list(ids)))
    )
    seq = seq_factory([1, 2, 3, 4, 5, 6])  # 6 prompt tokens: block 1 holds the 7th
    bm.allocate(seq)
    for token in (7, 8, 9):
        seq.append_token(token)
        bm.may_append(seq)
    table = list(seq.block_table)
    assert len(table) == 3
    if finished:
        seq.status = SequenceStatus.FINISHED
    bm.deallocate(seq)
    expected = ("finished", table, 1) if finished else ("many", table[::-1])
    assert calls == [expected]
