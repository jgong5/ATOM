# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where a serial draft step writes its token's KV under decode context
parallelism (DCP): the rank that owns the token's position, at that
position's slot in the sequence's local blocks. Torch only, so the CPU
tests reach it."""

import torch

from atom.distributed.dcp_layout import dcp_local_index, dcp_owner_rank


def dcp_draft_slots(
    positions: torch.Tensor,
    block_tables: torch.Tensor,
    block_size: int,
    dcp_rank: int,
    dcp_world: int,
    interleave: int = 1,
) -> torch.Tensor:
    """The KV slot a draft step writes each sequence's token to on rank
    `dcp_rank` of a DCP group: global position `positions[i]` held at its
    local index (`dcp_local_index`) in sequence i's local blocks (row i of
    `block_tables`, `block_size` tokens a block), or -1 where another rank
    owns it or there is no token (a negative position, a padding row)."""
    pos = positions.to(torch.int64)
    at = pos.clamp_min(0)
    local = dcp_local_index(at, dcp_world, interleave)
    column = (local // block_size).clamp_max(block_tables.shape[1] - 1)
    block = block_tables.gather(1, column[:, None].to(torch.int64))[:, 0]
    slot = block.to(torch.int64) * block_size + local % block_size
    owned = (pos >= 0) & (dcp_owner_rank(at, dcp_world, interleave) == dcp_rank)
    return torch.where(owned, slot, torch.full_like(slot, -1))
