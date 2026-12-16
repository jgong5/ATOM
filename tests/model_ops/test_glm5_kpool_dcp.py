# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3's pooled index cache over a DCP group, on the CPU.

The pools are sharded a pool per rank in turn (`glm5_next.dcp`): each pool is
written by one rank, into the rows its blocks already have; a prefill's
gather puts every rank's shard back in pool order; a decode's exchange of
local top-k candidates selects exactly the global top k; and the op's decode
glue hands the kernels each rank's own pools. The production functions that
sit in GPU-importing modules (`kpool.pool_slot_mapping`,
`indexer._dcp_decode_pools`) are executed from their source, as
`test_dcp_candidate_gather` does, their kernels stood in by torch; the GPU
run checks the kernels.
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.glm5_next import dcp

WORLDS = (2, 4, 8)
POOL, BLOCK = 4, 64
ROWS = BLOCK // POOL  # index rows a block holds, a rank's pools a block
GLM5_OPS = Path(__file__).parents[2] / "atom/model_ops/glm5_next"


def _production(module: str, name: str, namespace: dict):
    """Function `name` of `atom/model_ops/glm5_next/<module>.py`, executed from
    its source in `namespace`, without importing the module's GPU stack."""
    path = GLM5_OPS / f"{module}.py"
    (node,) = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    code = compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
    exec(code, namespace)  # noqa: S102 -- production host code, no GPU imports
    return namespace[name]


@pytest.mark.parametrize("world", WORLDS)
def test_every_pool_has_one_owner_and_a_local_row_in_turn(world):
    pools = torch.arange(-1, 300)
    owners = [dcp.owned_local_pools(pools, rank, world) for rank in range(world)]
    held = torch.stack([local >= 0 for local in owners])

    assert held[:, 0].sum() == 0  # no pool, -1 in: no owner
    assert held[:, 1:].sum(dim=0).tolist() == [1] * 300
    for rank, local in enumerate(owners):
        mine = pools[local >= 0]
        assert (mine % world == rank).all()
        # A rank's pools are its local rows 0, 1, 2, ... in order.
        assert local[local >= 0].tolist() == list(range(len(mine)))


@pytest.mark.parametrize("world", WORLDS)
def test_a_rank_counts_the_closed_pools_it_holds(world):
    closed = torch.arange(0, 70)
    for rank in range(world):
        counts = dcp.local_pool_counts(closed, rank, world)
        expect = [sum(1 for g in range(n) if g % world == rank) for n in range(70)]
        assert counts.tolist() == expect
    assert dcp.local_pool_plane_width(1025, world) == -(-1025 // world)


@pytest.mark.parametrize("world", WORLDS)
def test_a_rank_writes_its_pools_into_the_rows_its_blocks_have(world):
    """The pools of one request of 3 blocks: each written once, by its owner,
    at a slot of the owner's blocks of that request, two pools never at one
    slot; the slot a local pool is read back from (the prefill gather's
    `block_tables[j // ROWS] * ROWS + j % ROWS`) is where it was written."""
    pool_slot_mapping = _production("kpool", "pool_slot_mapping", {"torch": torch})
    blocks = 3
    table = torch.tensor([[7, 2, 9]], dtype=torch.int32)
    pools = torch.arange(blocks * BLOCK * world // POOL)
    request = torch.zeros_like(pools)
    written = {}
    for rank in range(world):
        local = dcp.owned_local_pools(pools, rank, world)
        slots = pool_slot_mapping(table, local, request, ROWS)
        for pool, slot, j in zip(pools.tolist(), slots.tolist(), local.tolist()):
            if slot < 0:
                continue
            assert slot // ROWS in table[0].tolist()
            assert (rank, slot) not in written
            written[(rank, slot)] = pool
            read = int(table[0, j // ROWS]) * ROWS + j % ROWS
            assert read == slot
    assert sorted(written.values()) == pools.tolist()


@pytest.mark.parametrize("world", WORLDS)
def test_a_prefill_gathers_every_rank_s_pools_back_in_pool_order(world):
    """Three requests of 0, 5 and 13 closed pools and one padding row: each
    rank gathers its shard of each request, padded to the most a rank holds;
    the all-gather, rank-major, indexed by the gather index, is every
    request's pools 0, 1, ... in turn -- the order a step without DCP
    gathers -- and a padding row's span is empty."""
    pools = [0, 5, 13]
    pool_cu = np.concatenate([[0], np.cumsum(pools)])
    gather = dcp.pool_shard_gather(pool_cu, len(pools), len(pools) + 1, world)
    local_cu = np.asarray(gather.local_cu)

    assert len(local_cu) == len(pools) + 2
    assert local_cu[-1] == local_cu[-2] == gather.local_total
    shards = []
    for rank in range(world):
        shard = np.full(gather.local_total, -7)
        for request, count in enumerate(pools):
            lo, hi = local_cu[request], local_cu[request + 1]
            held = [g for g in range(count) if g % world == rank]
            assert len(held) <= hi - lo == -(-count // world)
            shard[lo : lo + len(held)] = [1000 * request + g for g in held]
        shards.append(shard)
    gathered = np.concatenate(shards)[np.asarray(gather.gather_index)]
    expect = [1000 * request + g for request, n in enumerate(pools) for g in range(n)]
    assert gathered.tolist() == expect


def _candidates(scores, rank, world, k):
    """A rank's local top k of `scores` [rows, pools] over the pools it holds,
    -inf and -1 past them, packed as the exchange sends them."""
    rows, pools = scores.shape
    held = torch.arange(pools)[torch.arange(pools) % world == rank]
    local = scores[:, held]
    count = min(k, local.shape[1])
    values = torch.full((rows, k), float("-inf"))
    ids = torch.full((rows, k), -1, dtype=torch.int32)
    if count:
        top = torch.topk(local, count, dim=-1)
        values[:, :count] = top.values
        ids[:, :count] = top.indices.to(torch.int32)  # local pool = column
    return dcp.pack_pool_candidates(values, ids, rank, world)


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("pools", [3, 40, 700])
def test_merging_the_ranks_local_top_k_selects_the_global_top_k(world, pools):
    torch.manual_seed(pools + world)
    k = 64
    scores = torch.randn(5, pools)
    gathered = torch.cat(
        [_candidates(scores, rank, world, k) for rank in range(world)], dim=-1
    )

    merged = dcp.merge_pool_candidates(gathered, world, k)

    count = min(k, pools)
    expect = torch.topk(scores, count, dim=-1).indices
    assert merged.dtype == torch.int32
    assert (merged[:, count:] == -1).all()
    for row in range(scores.shape[0]):
        assert set(merged[row, :count].tolist()) == set(expect[row].tolist())
        # Best first, as the expansion reads the valid pools from the front.
        picked = scores[row, merged[row, :count].long()]
        assert (picked[:-1] >= picked[1:]).all()


def test_a_padding_candidate_never_displaces_a_pool():
    """A local top-k slot past a rank's pools may carry any score: packing
    sends it at -inf, so it cannot outrank a real pool in the merge."""
    values = torch.tensor([[5.0, 9e9]])
    ids = torch.tensor([[0, -1]], dtype=torch.int32)
    packed = dcp.pack_pool_candidates(values, ids, 1, 2)
    other = dcp.pack_pool_candidates(
        torch.tensor([[1.0, 0.5]]), torch.tensor([[0, 1]], dtype=torch.int32), 0, 2
    )

    merged = dcp.merge_pool_candidates(torch.cat([other, packed], dim=-1), 2, 2)

    assert merged.tolist() == [[1, 0]]  # pools 1 (5.0) and 0 (1.0)


@pytest.mark.parametrize("world", (2, 4))
def test_the_decode_glue_scores_each_rank_s_own_pools_and_merges_alike(
    monkeypatch, world
):
    """`_dcp_decode_pools` on every rank of a group, its kernels stood in by
    torch: a rank's logits are the global scores of the pools it holds, its
    local ends its share of each row's closed pools; the exchange is the
    rank-major concatenation of what every rank sends. Every rank returns the
    global top k of each row's closed pools, a padding row (context 0) none."""
    torch.manual_seed(world)
    k, max_model_len = 8, 256
    context = torch.tensor([3, 37, 150, 0], dtype=torch.int32)
    rows = context.shape[0]
    total = max_model_len // POOL
    scores = torch.randn(rows, total)
    rank_of = {"rank": 0}

    def logits_kernel(q, cache, weights, out, ends, tables, width, **kwargs):
        rank = rank_of["rank"]
        assert out.shape == (rows, width) == (rows, -(-total // world))
        assert q.shape[:2] == (rows, 1) and tables.shape[0] == rows
        assert kwargs == {"KVBlockSize": ROWS, "Preshuffle": True}
        out.fill_(float("-inf"))
        for row in range(rows):
            held = scores[row, rank::world][: int(ends[row])]
            out[row, : held.shape[0]] = held

    def top_k(logits, next_n, ends, out, n, s0, s1, kk, stable, values):
        assert (next_n, n, kk, stable) == (1, rows, k, True)
        out.fill_(-1)
        values.fill_(7.0)  # a padding slot's score is not the kernel's to fix
        for row in range(n):
            count = min(kk, int(ends[row]))
            if count:
                top = torch.topk(logits[row, : int(ends[row])], count)
                out[row, :count], values[row, :count] = top.indices, top.values

    sent = {}

    def first_pass(_group, x, dim):
        assert dim == -1
        sent[rank_of["rank"]] = x
        return x.repeat(1, world)

    monkeypatch.setitem(
        sys.modules, "aiter.ops.topk", SimpleNamespace(top_k_per_row_decode=top_k)
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.indexer.score",
        SimpleNamespace(_fp8_paged_mqa_logits=logits_kernel),
    )
    from atom.model_ops.glm5_next.geometry import pool_plane_width

    namespace = {
        "torch": torch,
        "dcp": dcp,
        "pool_plane_width": pool_plane_width,
        "dcp_all_gather": first_pass,
        "get_dcp_group": lambda: None,
        "get_dcp_world_size": lambda: world,
        "get_current_atom_config": lambda: SimpleNamespace(max_model_len=max_model_len),
    }
    decode_pools = _production("indexer", "_dcp_decode_pools", namespace)
    meta = SimpleNamespace(
        context_lens=context, block_tables=torch.zeros(rows, 4, dtype=torch.int32)
    )

    def run(rank):
        rank_of["rank"] = rank
        namespace["get_dcp_rank"] = lambda: rank
        q, weights = torch.zeros(rows, 2, 128), torch.ones(rows, 2)
        return decode_pools(
            meta, rows, q, weights, torch.empty(1, ROWS, 132), ROWS, k, POOL, True
        )

    for rank in range(world):
        run(rank)
    gathered = torch.cat([sent[rank] for rank in range(world)], dim=-1)
    namespace["dcp_all_gather"] = lambda _group, _x, _dim: gathered
    picked = [run(rank) for rank in range(world)]

    for rank in range(1, world):
        assert torch.equal(picked[rank], picked[0])
    for row in range(rows):
        closed = int(context[row]) // POOL
        count = min(k, closed)
        expect = torch.topk(scores[row, :closed], count).indices.tolist()
        assert set(picked[0][row, :count].tolist()) == set(expect)
        assert (picked[0][row, count:] == -1).all()
