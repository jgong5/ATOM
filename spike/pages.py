# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6148: how far a prompt's KV cache pages are out of order, read with no card from
SGLang's own allocator and radix cache as they serve cc-traces sessions.

pages.py TRACES POOL STREAMS REQUESTS: STREAMS sessions at once, each one's
requests back to back, prompts before decodes as SGLang schedules them.
"""

import json
import sys
from array import array

import torch
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

SPACE = 1 << 40  # keeps one session's token ids, and each output, from another's


def requests(line, session):
    out = []
    for r in json.loads(line)["requests"]:
        out += r.get("requests", [r])
    for r in sorted(out, key=lambda r: r["t"]):
        ids = torch.tensor(r["hash_ids"])[:, None] * 64 + torch.arange(64)
        yield (ids.flatten() + session * SPACE).tolist(), r["out"]


class Serve:
    def __init__(self, pool):
        self.pool = TokenToKVPoolAllocator(pool, torch.float16, "cpu", None, need_sort=False)
        self.tree = RadixCache.create_simulated(mock_allocator=self.pool)
        self.taken = self.outputs = 0

    def alloc(self, n):
        short = n - self.pool.available_size()
        if short > 0:
            self.tree.evict(EvictParams(num_tokens=n))
        self.taken += n
        got = self.pool.alloc(n)
        assert got is not None, "the running requests hold the pool"
        return got

    def insert(self, tokens, pages, held):
        """Give the tree a request's pages; free those it already had."""
        key = RadixKey(array("q", tokens))
        had = self.tree.insert(InsertParams(key=key, value=pages.clone())).prefix_len
        self.pool.free_segment(pages[held:had], start_pos=held)
        return self.tree.match_prefix(MatchPrefixParams(key=key)).last_device_node

    def prompt(self, tokens, out, running):
        """Start a request: (its state, its pages in the prompt's order), or None with no room."""
        key = RadixKey(array("q", tokens[:-1]))
        node = self.tree.match_prefix(MatchPrefixParams(key=key)).last_device_node
        self.tree.inc_lock_ref(node)
        cached = self.tree.path_device_indices(node)
        room = self.pool.available_size() + self.tree.evictable_size() - sum(r[3] - len(r[2]) for r in running)
        if len(tokens) - len(cached) + out > room:
            return self.tree.dec_lock_ref(node) and None
        pages = torch.cat((cached, self.alloc(len(tokens) - len(cached))))
        locked = self.insert(tokens, pages, len(cached))
        self.tree.inc_lock_ref(locked)
        self.tree.dec_lock_ref(node)
        return [tokens, self.tree.path_device_indices(locked), [], out, locked], pages

    def decode(self, running):
        for r, page in zip(running, self.alloc(len(running))):
            r[2].append(page)
        for tokens, pages, new, out, node in [r for r in running if len(r[2]) >= r[3]]:
            self.outputs += 1
            made = [-self.outputs * SPACE + i for i in range(len(new))]
            self.insert(tokens + made, torch.cat((pages, torch.stack(new))), len(tokens))
            self.tree.dec_lock_ref(node)
        running[:] = [r for r in running if len(r[2]) < r[3]]


def main(traces, pool, streams, count):
    serve, running, sessions = Serve(pool), [], enumerate(open(traces))
    lanes, rows = [iter(()) for _ in range(streams)], []
    busy, waiting = {}, {}
    while len(rows) < count:
        for lane in range(streams):
            if any(busy.get(lane) is r for r in running):
                continue
            while waiting.get(lane) is None:
                if (new := next(lanes[lane], None)) is None:
                    lanes[lane] = requests(next(sessions)[1], len(rows) + 1)
                waiting[lane] = new
            if (got := serve.prompt(*waiting[lane], running)) is None:
                continue
            waiting[lane], (state, pages) = None, got
            running.append(state)
            busy[lane] = state
            breaks = (pages.diff() != 1).nonzero().flatten() + 1
            tiles = -(-len(pages) // 128)
            rows.append((serve.taken / pool, len(pages), len(breaks), len((breaks // 128).unique()) / tiles))
        serve.decode(running)
    print(f"pool {pool}, {streams} streams, {count} prompts")
    print("slots taken / pool | prompts | pages | breaks median, p90, most | pages a run, all | tiles with a break %")
    edges = [0, 1, 2, 4, 8, 1e9]
    for low, high in zip(edges, edges[1:]):
        if part := [r for r in rows if low <= r[0] < high]:
            b = sorted(r[2] for r in part)
            pages = sum(r[1] for r in part)
            print(f"{low}-{high:g} | {len(part)} | {pages} | {b[len(b) // 2]}, {b[int(0.9 * (len(b) - 1))]}, {b[-1]} |"
                  f" {pages / (sum(b) + len(part)):.0f} | {100 * sum(r[3] * r[1] for r in part) / pages:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
