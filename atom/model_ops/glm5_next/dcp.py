# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3's pooled index cache over a decode context-parallel (DCP) group.

DCP shards the MLA KV a token at a time (`atom.distributed.dcp_layout`: global
position ``p`` on rank ``p % W``), so the ``index_kpool`` tokens of one pool
lie on several ranks and no rank could own a pool by its tokens. The pooled
index keys are sharded a POOL at a time instead: pool ``g`` lives on rank
``g % W`` at local pool ``g // W`` -- the same round-robin, one level up. A
scheduler block holds ``block_size`` of a rank's tokens, a virtual page of
``block_size * W`` positions, so ``block_size * W / kpool`` pools, of which a
rank owns ``block_size / kpool``: the index rows a block already has. The
cache's layout, sizing and allocation do not change, and a local pool's slot
is the one `kpool.pool_slot_mapping` gives its local index.

Every rank computes every token's key and gate (the indexer is replicated over
the TP group), keeps the tail of the pool in progress per request alike, and
writes a closed pool's key only where it owns the pool
(`owned_local_pools`). A decode row then scores its rank's own pools, keeps
their top k with their scores (`pack_pool_candidates`), and the group
all-gathers them; every rank merges the same global top k
(`merge_pool_candidates`), expands it to token positions and keeps those whose
KV it holds. A prefill gathers every rank's shard of its requests' pools back
into global order (`pool_shard_gather`) and scores its share of the rows
against all of them.

Torch and numpy only: the CPU tests reach every rule here.
"""

import numpy as np
import torch

from atom.distributed.dcp_layout import dcp_global_pos, dcp_local_index, dcp_owner_rank
from atom.model_ops.indexer.workspace import dcp_gather_index


def owned_local_pools(pool_ids: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """Each global pool id as this rank's local pool index, ``-1`` where
    another rank holds the pool (or where there is no pool, ``-1`` in)."""
    owned = (pool_ids >= 0) & (dcp_owner_rank(pool_ids, world) == rank)
    return torch.where(owned, dcp_local_index(pool_ids, world), -1)


def local_pool_counts(pools: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """Of a row's closed pools ``[0, pools)``, how many this rank holds; none
    for a bound below 0 (an MTP layer's row a token behind a context of 0)."""
    return (pools.clamp_min(0) + (world - 1 - rank)).div(world, rounding_mode="floor")


def local_pool_plane_width(pool_plane_width: int, world: int) -> int:
    """Columns of one rank's decode logits plane: its share of every pool a
    request of the model length closes, rank 0's, the largest."""
    return -(-pool_plane_width // world)


def pack_pool_candidates(
    scores: torch.Tensor, local_ids: torch.Tensor, rank: int, world: int
) -> torch.Tensor:
    """A rank's ``[rows, k]`` local top-k (fp32 scores, int32 local pool ids,
    ``-1`` past a row's pools) as the ``[rows, 2k]`` fp32 the group
    all-gathers: the scores, ``-inf`` where there is no candidate, then the
    global pool ids' bits. One collective moves both."""
    ids = torch.where(local_ids >= 0, dcp_global_pos(local_ids, rank, world), -1)
    ids = ids.to(torch.int32)
    scores = torch.where(ids >= 0, scores.float(), float("-inf"))
    return torch.cat((scores, ids.view(torch.float32)), dim=-1)


def merge_pool_candidates(gathered: torch.Tensor, world: int, k: int) -> torch.Tensor:
    """The group's ``[rows, world * 2k]`` packed candidates (rank-major, each
    rank's `pack_pool_candidates`) -> ``[rows, k]`` int32 global pool ids, the
    best first, ``-1`` where fewer than ``k`` pools exist.

    A pool in the global top k is in its own rank's local top k -- fewer pools
    outrank it there -- so the union holds every winner. Every rank merges the
    same bytes with the same kernel, so all of them expand the same selection.
    """
    rows = gathered.shape[0]
    packed = gathered.view(rows, world, 2, k)
    scores = packed[:, :, 0].reshape(rows, world * k)
    ids = packed[:, :, 1].reshape(rows, world * k).view(torch.int32)
    best = torch.topk(scores, k, dim=-1)
    picked = ids.gather(1, best.indices)
    return torch.where(torch.isfinite(best.values), picked, -1)


def pool_shard_gather(pool_cu: np.ndarray, bs: int, running_bs: int, world: int):
    """A prefill's pooled-key gather under DCP, on the host: `DcpGather` over
    the step's `bs` requests' pool prefix `pool_cu` (`[bs + 1]`), as
    `dcp_gather_index` gives a token-level one. Every rank gathers each
    request's shard padded to the most a rank holds, ``ceil(pools / W)`` --
    inside the request's blocks, which hold ``block_size / kpool`` of a rank's
    pools each -- at offsets `local_cu` (``[running_bs + 1]``, a padding row's
    span empty); `gather_index` is each pool's place in the shards'
    all-gather."""
    pool_cu = np.asarray(pool_cu, dtype=np.int64)
    cu_pad = np.zeros(running_bs + 1, dtype=np.int64)
    np.cumsum(-(-np.diff(pool_cu[: bs + 1]) // world), out=cu_pad[1 : bs + 1])
    cu_pad[bs + 1 :] = cu_pad[bs]
    (gather,) = dcp_gather_index([(0, bs)], pool_cu, cu_pad, world, 1)
    return gather._replace(local_cu=cu_pad)
