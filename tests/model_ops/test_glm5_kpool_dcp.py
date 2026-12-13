# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3's pooled index cache over a DCP group, on the CPU.

The pools are sharded a pool per rank in turn (`glm5_next.dcp`): each pool is
written by one rank, into the rows its blocks already have; a prefill's
gather puts every rank's shard back in pool order; a decode's exchange of
local top-k candidates selects exactly the global top k; and the op's decode
glue hands the kernels each rank's own pools, a plain decode's request, a
speculative verify's query token and an MTP layer's row alike. A speculative
step (a verify, an MTP draft step) writes each pool it closes on its owner
alone, and the ranks' owned positions are together the single-rank verify's
selection. A P/D decode under DCP receives from a prefill without DCP its
tokens, its pools at the slots it reads them from, and the KDA state and the
kpool tail whole (Mooncake's two-phase write, the index pages staged on the
plan over a page's pool rows). The production functions that sit in GPU-importing modules
(`kpool.pool_slot_mapping`, `indexer._dcp_decode_pools`,
`indexer._dcp_speculative_kpool_indexer`,
`speculative.write_speculative_pools`, the builder's decode-row decisions)
are executed from their source, as `test_dcp_candidate_gather` does, their
kernels stood in by torch; the GPU run checks the kernels.
"""

import ast
import sys
from contextlib import nullcontext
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


class _Group:
    """A DCP group of `world` ranks run one after another on the CPU, the
    production glue's kernels stood in by torch: rank r's logits are the
    global scores `scores` of the pools it holds, its local ends its share of
    each row's bound, its top k torch's. The exchange runs twice: the first
    pass records what each rank sends, the second hands every rank the
    rank-major concatenation (`dcp_all_gather`)."""

    def __init__(self, monkeypatch, world, scores, k, tables):
        self.world, self.scores, self.k, self.tables = world, scores, k, tables
        self.rank, self.sent, self.gathered = 0, {}, None
        monkeypatch.setitem(
            sys.modules,
            "aiter.ops.topk",
            SimpleNamespace(top_k_per_row_decode=self._top_k),
        )
        monkeypatch.setitem(
            sys.modules,
            "atom.model_ops.indexer.score",
            SimpleNamespace(_fp8_paged_mqa_logits=self._logits),
        )

    def _logits(self, q, cache, weights, out, ends, tables, width, **kwargs):
        rows, total = q.shape[0], self.scores.shape[1]
        assert out.shape == (rows, width) == (rows, -(-total // self.world))
        assert q.shape[1] == 1 and tables.shape[0] == rows
        assert torch.equal(tables, self.tables[:rows])  # each row's own table row
        assert kwargs == {"KVBlockSize": ROWS, "Preshuffle": True}
        out.fill_(float("-inf"))
        for row in range(rows):
            held = self.scores[row, self.rank :: self.world][: int(ends[row])]
            out[row, : held.shape[0]] = held

    def _top_k(self, logits, next_n, ends, out, n, s0, s1, kk, stable, values):
        assert (next_n, n, kk, stable) == (1, logits.shape[0], self.k, True)
        out.fill_(-1)
        values.fill_(7.0)  # a padding slot's score is not the kernel's to fix
        for row in range(n):
            count = min(kk, int(ends[row]))
            if count:
                top = torch.topk(logits[row, : int(ends[row])], count)
                out[row, :count], values[row, :count] = top.indices, top.values

    def all_gather(self, _group, x, dim):
        assert dim == -1
        if self.gathered is None:
            self.sent[self.rank] = x
            return x.repeat(1, self.world)
        return self.gathered

    def namespace(self, max_model_len):
        from atom.model_ops.glm5_next.geometry import pool_plane_width

        return {
            "torch": torch,
            "dcp": dcp,
            "pool_plane_width": pool_plane_width,
            "dcp_all_gather": self.all_gather,
            "get_dcp_group": lambda: None,
            "get_dcp_rank": lambda: self.rank,
            "get_dcp_world_size": lambda: self.world,
            "get_current_atom_config": lambda: SimpleNamespace(
                max_model_len=max_model_len,
                kv_cache_block_size=BLOCK,
                dcp_config=SimpleNamespace(interleave_size=1),
            ),
        }

    def run(self, step):
        """`step(rank)` on every rank of the group, twice (the exchange
        above); each rank's second result."""
        self.gathered = None
        for rank in range(self.world):
            self.rank = rank
            step(rank)
        self.gathered = torch.cat(
            [self.sent[rank] for rank in range(self.world)], dim=-1
        )
        out = []
        for rank in range(self.world):
            self.rank = rank
            out.append(step(rank))
        return out


def _bounds(context, positions, mtp):
    """Rows' bounds as the builder publishes them: a plain decode's request
    to its context's closed pools; a verify's query token to the pools its
    position closes, an MTP layer's a token behind."""
    if positions is None:
        return context // POOL
    return (positions + 1 - int(mtp)).clamp_min(0) // POOL


#: Decode rows the glue sees: a plain decode's requests at contexts 3, 37, 150
#: and a padding row (context 0); a verify of 3 drafts of requests at 21 and
#: 151, then two padding rows (position 0), as the target and as its MTP layer
#: read them, the MTP layer's bounds a token behind.
VERIFY = torch.tensor([17, 18, 19, 20, 147, 148, 149, 150, 0, 0])
ROW_KINDS = {
    "decode": (torch.tensor([3, 37, 150, 0]), None, False),
    "verify": (None, VERIFY, False),
    "mtp verify": (None, VERIFY, True),
}


def _tables(rows):
    return torch.arange(rows * 4, dtype=torch.int32).view(rows, 4)


@pytest.mark.parametrize("world", (2, 4))
@pytest.mark.parametrize("kind", ROW_KINDS)
def test_the_decode_glue_scores_each_rank_s_own_pools_and_merges_alike(
    monkeypatch, world, kind
):
    """`_dcp_decode_pools` on every rank of a group over the rows the builder
    publishes (`row_ends`, `row_tables`): a rank scores the pools it holds of
    each row's bound off the row's own table row, and every rank returns the
    global top k of each row's closed pools, a padding row none."""
    torch.manual_seed(world)
    k, max_model_len = 8, 256
    context, positions, mtp = ROW_KINDS[kind]
    closed = _bounds(context, positions, mtp)
    rows = closed.shape[0]
    scores = torch.randn(rows, max_model_len // POOL)
    group = _Group(monkeypatch, world, scores, k, _tables(rows))
    index_rows = SimpleNamespace(
        row_ends=closed.to(torch.int32), row_tables=group.tables
    )
    decode_pools = _production(
        "indexer", "_dcp_decode_pools", group.namespace(max_model_len)
    )

    def step(rank):
        q, weights = torch.zeros(rows, 2, 128), torch.ones(rows, 2)
        cache = torch.empty(1, ROWS, 132)
        return decode_pools(index_rows, q, weights, cache, ROWS, k, POOL, True)

    picked = group.run(step)

    for rank in range(1, world):
        assert torch.equal(picked[rank], picked[0])
    for row in range(rows):
        count = min(k, int(closed[row]))
        expect = torch.topk(scores[row, : int(closed[row])], count).indices.tolist()
        assert set(picked[0][row, :count].tolist()) == set(expect)
        assert (picked[0][row, count:] == -1).all()


def test_a_bound_below_zero_holds_no_pool_on_any_rank():
    """An MTP layer's row a token behind a context of 0 publishes a bound of
    -1 (`_closed_pools`): no rank counts a pool for it."""
    for world in WORLDS:
        for rank in range(world):
            assert dcp.local_pool_counts(torch.tensor([-1]), rank, world) == 0


def _speculative_writes(world, rank, positions, cu, destination, table):
    """`write_speculative_pools` on rank `rank` of a group of `world`, its
    kernels stood in: each query row's pooled key is its own position, and
    the cache write records the slot each lands at. Returns those (slot,
    position) pairs and the history update's arguments."""
    written, ring = [], []

    def candidates(history, keys, gates, pos, cu_q, source, bias, pool):
        requests = torch.bucketize(
            torch.arange(pos.shape[0]), cu_q[1:], right=True
        ).clamp_max(cu_q.numel() - 2)
        return pos.float()[:, None], requests

    def cache_write(pooled, cache, slots, head_dim, fmt, preshuffle):
        assert (head_dim, fmt, preshuffle) == (128, "ue8m0", True)
        assert cache.shape[1] == ROWS  # paged at a block's pool rows
        for value, slot in zip(pooled[:, 0].tolist(), slots.tolist()):
            if slot >= 0:
                written.append((slot, int(value)))

    pool_slot_mapping = _production("kpool", "pool_slot_mapping", {"torch": torch})
    namespace = {
        "torch": torch,
        "dcp": dcp,
        "kpool": SimpleNamespace(pool_slot_mapping=pool_slot_mapping),
        "build_speculative_pool_candidates": candidates,
        "indexer_k_quant_and_cache": cache_write,
        "update_speculative_kpool_history": lambda *args: ring.append(args),
    }
    write = _production("speculative", "write_speculative_pools", namespace)
    rows = positions.shape[0]
    cache, _ = write(
        SimpleNamespace(cu_seqlens_q=cu, block_tables=table),
        torch.empty(table.numel() * ROWS, 132),
        torch.zeros(rows, 128),
        torch.zeros(rows, 128),
        torch.zeros(POOL, 128),
        torch.empty(4, 2, 16, 128),
        destination,
        destination,
        positions,
        POOL,
        BLOCK,
        "ue8m0",
        rank,
        world,
    )
    assert cache.shape[1:] == (ROWS, 132)
    return written, ring


@pytest.mark.parametrize("world", WORLDS)
def test_a_speculative_step_writes_each_pool_it_closes_on_its_owner_alone(world):
    """A verify of 3 drafts of three requests (the third with no state slot,
    as a request whose state the step does not keep) and a padding row:
    across the group each pool a kept request's row closes is written once,
    by its owner, at the slot of its local pool in that request's blocks, and
    no other row writes; every rank updates the history ring alike."""
    positions = torch.tensor([60, 61, 62, 63, 129, 130, 131, 132, 7, 8, 9, 10, 0])
    cu = torch.tensor([0, 4, 8, 12], dtype=torch.int32)
    destination = torch.tensor([0, 1, -1], dtype=torch.int32)
    table = torch.tensor([[7, 2, 9], [4, 11, 6], [1, 3, 5]], dtype=torch.int32)

    writes, rings = {}, []
    for rank in range(world):
        written, ring = _speculative_writes(
            world, rank, positions, cu, destination, table
        )
        writes[rank] = written
        rings.append(ring)

    expect = {}
    for request, position in ((0, 63), (1, 131)):
        pool = position // POOL
        owner, local = pool % world, pool // world
        slot = int(table[request, local // ROWS]) * ROWS + local % ROWS
        expect[owner] = expect.get(owner, []) + [(slot, position)]
    assert {rank: w for rank, w in writes.items() if w} == expect
    for ring in rings:
        assert len(ring) == 1 and torch.equal(ring[0][3], positions)


def _expand_ref():
    """`kpool.expand_pools_and_append_tail`, its torch oracle executed from
    source, writing into the caller's `out` as the kernel does."""
    ref = _production("kpool", "expand_and_append_tail_ref", {"torch": torch})

    def expand(pool_ids, seq_lens, pool_size, out):
        got = ref(pool_ids, seq_lens, pool_size)
        out[:, : got.shape[1]] = got
        return out

    return expand


@pytest.mark.parametrize("world", (2, 4))
@pytest.mark.parametrize("mtp", (False, True))
def test_a_dcp_verify_keeps_on_each_rank_the_single_rank_selection_it_holds(
    monkeypatch, world, mtp
):
    """`_dcp_speculative_kpool_indexer` on every rank, a verify of 3 drafts of
    two requests and two padding rows, as the target and as its MTP layer
    runs it (bounds the builder's, the MTP layer's a token behind): it writes
    through `write_speculative_pools` with the rank and the group, and the
    positions the ranks hand sparse MLA are, over the group, exactly the
    single-rank verify's -- each row's top k of the pools its bound closes,
    expanded, then its tail to its own position -- each on the one rank that
    holds its KV, a row read off its own table row."""
    torch.manual_seed(world + 10 * mtp)
    k, max_model_len, width = 8, 256, 128
    positions = VERIFY
    closed = _bounds(None, VERIFY, mtp)
    rows = closed.shape[0]
    scores = torch.randn(rows, max_model_len // POOL)
    group = _Group(monkeypatch, world, scores, k, _tables(rows))
    index_rows = SimpleNamespace(
        row_ends=closed.to(torch.int32), row_tables=group.tables
    )
    pooled_cache = torch.empty(2, ROWS, 132)
    calls, handed = [], {}

    def write(*args):
        calls.append(args)
        return pooled_cache, None

    def owned_selection(meta, selected, batch_ids, tables, block, out_width):
        assert (block, out_width) == (BLOCK, width)
        assert selected.shape == (rows, width)
        assert torch.equal(batch_ids, torch.arange(rows, dtype=torch.int32))
        assert tables is group.tables
        handed[group.rank] = [
            {p for p in selected[r].tolist() if p >= 0 and p % world == group.rank}
            for r in range(rows)
        ]

    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.glm5_next.speculative",
        SimpleNamespace(write_speculative_pools=write),
    )
    namespace = group.namespace(max_model_len)
    namespace.update(
        __package__="atom.model_ops.glm5_next",
        __name__="atom.model_ops.glm5_next.indexer",
        kpool=SimpleNamespace(expand_pools_and_append_tail=_expand_ref()),
        _dcp_owned_selection=owned_selection,
    )
    _production("indexer", "_dcp_decode_pools", namespace)
    speculative = _production("indexer", "_dcp_speculative_kpool_indexer", namespace)
    kv_cache = torch.empty(2 * BLOCK, 132)

    def step(rank):
        speculative(
            SimpleNamespace(),
            index_rows,
            kv_cache,
            torch.zeros(rows, 2, 128),
            torch.zeros(rows, 128),
            torch.zeros(rows, 128),
            torch.ones(rows, 2),
            torch.zeros(POOL, 128),
            torch.empty(2, 2, 16, 128),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            positions,
            POOL,
            k * POOL,
            width,
            "ue8m0",
            True,
        )

    group.run(step)

    assert len(calls) == 2 * world
    for rank, args in enumerate(calls[world:]):
        assert args[1] is kv_cache and torch.equal(args[8], positions)
        assert args[9:] == (POOL, BLOCK, "ue8m0", rank, world)
    for row in range(rows):
        bound, seq = int(closed[row]), int(positions[row]) + 1
        top = torch.topk(scores[row, :bound], min(k, bound)).indices.tolist()
        expect = {POOL * g + o for g in top for o in range(POOL)}
        expect |= set(range(max(seq, 0) // POOL * POOL, max(seq, 0)))
        got = [handed[rank][row] for rank in range(world)]
        assert set().union(*got) == expect
        assert sum(len(g) for g in got) == len(expect)


def test_a_pooled_indexer_publishes_its_dcp_decode_rows_at_the_running_width():
    """The builder's decisions (`AiterMLAMetadataBuilder`, from source): a
    pooled indexer publishes its decode rows under DCP too -- every running
    row, which its exchange reads -- but scores none into the shared logits
    plane; DSA's DCP decode publishes none, its fused exchange reading the
    context; without DCP every sparse indexer publishes its scheduled rows."""
    path = Path(__file__).parents[2] / "atom/model_ops/attentions/aiter_mla.py"
    (cls,) = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "AiterMLAMetadataBuilder"
    ]
    names = (
        "_publishes_decode_index_rows",
        "_scores_decode_on_plane",
        "_decode_index_row_count",
    )
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(body) == len(names)
    namespace = {}
    code = compile(ast.Module(body=body, type_ignores=[]), str(path), "exec")
    exec(code, namespace)  # noqa: S102 -- production host code, no GPU imports
    builder = type("Builder", (), {name: namespace[name] for name in names})

    def decide(dcp_world, kpool, sparse=True):
        b = builder()
        b.is_sparse, b.dcp_world_size, b.index_kpool = sparse, dcp_world, kpool
        return (
            b._publishes_decode_index_rows(),
            b._scores_decode_on_plane(),
            b._decode_index_row_count(5, 8),
        )

    assert decide(4, 4) == (True, False, 8)  # GLM-5.3-Flash under DCP
    assert decide(4, 1) == (False, False, 8)  # DSA's fused exchange
    assert decide(1, 4) == (True, True, 5)
    assert decide(1, 1) == (True, True, 5)
    assert decide(1, 1, sparse=False)[:2] == (False, False)


# ---------------------------------------------------------------------------
# P/D: a prefill without DCP pushes a request into a DCP decode (Mooncake's
# `_execute_block_slot_transfer`, the hybrid's two-phase write). The stub NIC
# copies bytes within one address space and the index staging gather runs on
# the CPU, so each case checks what lands where the decode reads it.
# ---------------------------------------------------------------------------

TOKEN_BYTES = 8  # one MLA row here; GLM-5.3's is 576
HEAD, ALIGNED = 32, 48  # an index key's dims, and its row with the fp32 scale
PAGE = ROWS * ALIGNED  # a block's index page: ROWS pools
MLA_BPB = BLOCK * TOKEN_BYTES
STATE_BPS, TAIL_BPS = 16, 32  # a KDA state unit and a kpool tail unit
SRC_SLOT, DST_SLOT, SLOTS = 5, 3, 8
NB_SRC, NB_DST, CHUNK = 24, 6, 256
SRC_MLA = 0
SRC_INDEX = SRC_MLA + NB_SRC * MLA_BPB
SRC_STATE = SRC_INDEX + NB_SRC * PAGE
SRC_TAIL = SRC_STATE + SLOTS * STATE_BPS
STAGING = SRC_TAIL + SLOTS * TAIL_BPS
DST_MLA = STAGING + CHUNK * PAGE
DST_INDEX = DST_MLA + NB_DST * MLA_BPB
DST_STATE = DST_INDEX + NB_DST * PAGE
DST_TAIL = DST_STATE + SLOTS * STATE_BPS
MEM = DST_TAIL + SLOTS * TAIL_BPS


def _key(block, row, col):
    """Byte `col` of the pooled key in row `row` of producer block `block`."""
    return (block * 37 + row * 11 + col) % 251


def _key_offset(row, col):
    """Where a page keeps a key byte: MFMA preshuffled 16 x 16 tiles."""
    return (col // 16) * 256 + row * 16 + col % 16


class _ByteNic:
    def __init__(self):
        self.mem = np.zeros(MEM, dtype=np.uint8)

    def write(self, _target, src, dst, sizes, *_args, **_kwargs):
        for s, d, n in zip(src, dst, sizes):
            self.mem[d : d + n] = self.mem[s : s + n].copy()
        return True


def _fill_producer(mem):
    """Every MLA token row, index key, scale and state byte distinct."""
    for block in range(NB_SRC):
        for token in range(BLOCK):
            at = SRC_MLA + block * MLA_BPB + token * TOKEN_BYTES
            mem[at : at + TOKEN_BYTES] = (block * BLOCK + token) % 251 + 1
        page = mem[SRC_INDEX + block * PAGE : SRC_INDEX + (block + 1) * PAGE]
        for row in range(ROWS):
            for col in range(HEAD):
                page[_key_offset(row, col)] = _key(block, row, col)
        scales = page[ROWS * HEAD : ROWS * (HEAD + 4)].view(np.float32)
        scales[:] = block * 1000 + np.arange(ROWS)
    mem[SRC_STATE:STAGING] = np.arange(STAGING - SRC_STATE) % 249 + 3


def _producer(world, rank, nic):
    """Producer TP rank `rank` of `world` without DCP: an MLA layer, its
    index layer, a KDA state region and the kpool tail, replicated."""
    from atom.kv_transfer.disaggregation.index_staging import (
        gather_dcp_preshuffled_index_pages,
        prepare_dcp_index_gather_indices,
    )
    from atom.kv_transfer.disaggregation.types import INDEX_CACHE_ROLE, MLA_KV_ROLE

    mc = pytest.importorskip(
        "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"
    )
    index = nic.mem[SRC_INDEX:SRC_STATE]
    source = torch.from_numpy(index).view(NB_SRC, ROWS, ALIGNED)
    staging = torch.from_numpy(nic.mem[STAGING:DST_MLA]).view(1, CHUNK, PAGE)

    def gather(region_idx, indices, pool_idx):
        assert region_idx == 1
        pages = gather_dcp_preshuffled_index_pages(
            source, staging[pool_idx], indices, HEAD, ROWS, 1
        )
        return STAGING + pool_idx * CHUNK * PAGE, pages

    c = object.__new__(mc.MooncakeConnector)
    c.dcp_size, c.block_size, c.pp_size = 1, BLOCK, 1
    c.tp_size, c.tp_rank = world, rank
    c._num_local_layers, c._start_layer = 1, 0
    c._fp4_index_layout, c._block_unit_specs = False, None
    c._block_regions = [(SRC_MLA, MLA_BPB), (SRC_INDEX, PAGE)]
    c._per_block_bytes_list = [MLA_BPB, PAGE]
    c._block_region_roles = [MLA_KV_ROLE, INDEX_CACHE_ROLE]
    c._block_head_major_runs = [None, None]
    c._block_region_consumer_indices = None
    c._swa_block_regions = []
    c._slot_regions = [(SRC_STATE, STATE_BPS), (SRC_TAIL, TAIL_BPS)]
    c._slot_region_consumer_indices = None
    c._slot_region_tp_segments = [(STATE_BPS,), None]
    c._slot_region_tp_replicated = [False, True]
    c._gather_slot = None
    c._rdma_write = nic.write
    c._index_staging_page_rows = ROWS
    c._index_staging_chunk_pages = CHUNK
    c._index_staging_slots = mc.SlotPool(1)
    c._prepare_sharded_index = lambda plan: prepare_dcp_index_gather_indices(
        plan, torch.device("cpu")
    )
    c._gather_sharded_index = gather
    stream = SimpleNamespace(wait_event=lambda _event: None, synchronize=lambda: None)
    c._send_worker_stream = lambda: stream
    return mc, c


def _dcp_decode_request(world, rank):
    from atom.kv_transfer.disaggregation.types import INDEX_CACHE_ROLE, MLA_KV_ROLE

    return {
        "consumer_block_base_addrs": [DST_MLA, DST_INDEX],
        "consumer_block_bpb": [MLA_BPB, PAGE],
        "consumer_region_roles": [MLA_KV_ROLE, INDEX_CACHE_ROLE],
        "consumer_slot_base_addrs": [DST_STATE, DST_TAIL],
        "consumer_slot_bps": [STATE_BPS, TAIL_BPS],
        "dst_slot_index": DST_SLOT,
        "consumer_dcp_size": world,
        "consumer_dcp_rank": rank,
        "consumer_dcp_interleave": 1,
        "consumer_tp_size": world,
        "consumer_tp_rank": rank,
    }


def _pd_transfer(world, rank, length, monkeypatch):
    """Move a `length`-token prompt to DCP rank `rank` of `world`: the NIC's
    memory before and after, and the producer's and decode's block tables."""
    nic = _ByteNic()
    _fill_producer(nic.mem)
    mc, producer = _producer(world, rank, nic)
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _stream: nullcontext())
    blocks = -(-length // BLOCK)
    rng = np.random.default_rng(100 * world + rank)
    src = [int(b) for b in rng.permutation(NB_SRC)[:blocks]]
    dst = [int(b) for b in rng.permutation(NB_DST)[: -(-blocks // world)]]
    before = nic.mem.copy()
    assert mc.MooncakeConnector._execute_block_slot_transfer(
        producer,
        _dcp_decode_request(world, rank),
        "consumer:1234",
        src,
        dst,
        {"slot_index": SRC_SLOT},
        "req-1",
        kv_cache_ready_event=object(),
    )
    return before, nic.mem, src, dst


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("last_rank", [False, True])
def test_a_dcp_decode_receives_its_tokens_its_pools_and_the_whole_state(
    world, last_rank, monkeypatch
):
    """A prompt of 2W blocks and 38 tokens, its last pool open: DCP rank r
    holds token t where t % W == r, at its local position t // W; pool g where
    g % W == r, at the slot its decode reads local pool g // W from
    (`owned_local_pools`, `kpool.pool_slot_mapping`), keys and scale as the
    producer pooled them; the KDA state and the kpool tail whole. Nothing
    else of the decode's memory is written."""
    pool_slot_mapping = _production("kpool", "pool_slot_mapping", {"torch": torch})
    rank = world - 1 if last_rank else 0
    length = 2 * world * BLOCK + 38
    before, after, src, dst = _pd_transfer(world, rank, length, monkeypatch)

    written = np.zeros(MEM, dtype=bool)
    written[STAGING:DST_MLA] = True  # the producer's scratch
    for t in range(rank, length, world):
        local = t // world
        at = DST_MLA + dst[local // BLOCK] * MLA_BPB + local % BLOCK * TOKEN_BYTES
        was = SRC_MLA + src[t // BLOCK] * MLA_BPB + t % BLOCK * TOKEN_BYTES
        assert (after[at : at + TOKEN_BYTES] == before[was : was + TOKEN_BYTES]).all()
    for page in dst:  # every token row of a destination page, past the prompt too
        written[DST_MLA + page * MLA_BPB : DST_MLA + (page + 1) * MLA_BPB] = True

    closed = torch.arange(length // POOL)
    local = dcp.owned_local_pools(closed, rank, world)
    table = torch.tensor([dst], dtype=torch.int32)
    slots = pool_slot_mapping(table, local, torch.zeros_like(closed), ROWS)
    held = dcp.local_pool_counts(torch.tensor([len(closed)]), rank, world)
    assert int((slots >= 0).sum()) == int(held)
    for pool, slot in zip(closed.tolist(), slots.tolist()):
        if slot < 0:
            continue
        at = DST_INDEX + slot // ROWS * PAGE
        page, row, block = after[at : at + PAGE], slot % ROWS, src[pool // ROWS]
        keys = [int(page[_key_offset(row, col)]) for col in range(HEAD)]
        assert keys == [_key(block, pool % ROWS, col) for col in range(HEAD)]
        scale = page[ROWS * HEAD : ROWS * (HEAD + 4)].view(np.float32)[row]
        assert scale == block * 1000 + pool % ROWS
    for page in dst:
        written[DST_INDEX + page * PAGE : DST_INDEX + (page + 1) * PAGE] = True

    for src_at, dst_at, unit in (
        (SRC_STATE, DST_STATE, STATE_BPS),
        (SRC_TAIL, DST_TAIL, TAIL_BPS),
    ):
        landed = slice(dst_at + DST_SLOT * unit, dst_at + (DST_SLOT + 1) * unit)
        sent = slice(src_at + SRC_SLOT * unit, src_at + (SRC_SLOT + 1) * unit)
        assert (after[landed] == before[sent]).all()
        written[landed] = True
    assert (after[~written] == before[~written]).all()


def test_the_index_plan_counts_in_the_rows_of_a_page():
    """A page of a row a pool is staged on the plan over its rows, pool g on
    rank g % W; a page of a row a token (DSA, GLM-5.3 unpooled) on the token
    plan; a page that is not of whole 16-row tiles is refused."""
    from atom.kv_transfer.disaggregation.sharded_transfer import build_dcp_shard_plan

    _, producer = _producer(4, 1, _ByteNic())
    request = _dcp_decode_request(4, 1)
    src, dst = [3, 0, 7, 5, 2], [4, 1]

    pools = producer._consumer_dcp_index_plan(request, src, dst)
    assert pools.block_size == ROWS
    global_pool = np.arange(2 * ROWS) * 4 + 1
    valid = global_pool // ROWS < len(src)
    assert (pools.valid == valid).all()
    from_block = np.take(src, global_pool[valid] // ROWS)
    assert (pools.src_block_id_per_run[valid] == from_block).all()
    assert (pools.src_token[valid] == global_pool[valid] % ROWS).all()

    producer._index_staging_page_rows = 0  # a row a token
    tokens = producer._consumer_dcp_index_plan(request, src, dst)
    expect = build_dcp_shard_plan(
        src, block_size=BLOCK, dcp_size=4, dcp_rank=1, dst_pages=2
    )
    assert (tokens.src_token == expect.src_token).all()
    assert (tokens.valid == expect.valid).all()

    assert producer._stages_sharded_index(1)
    producer._index_staging_page_rows = 8
    with pytest.raises(RuntimeError, match="16-row tiles"):
        producer._stages_sharded_index(1)
