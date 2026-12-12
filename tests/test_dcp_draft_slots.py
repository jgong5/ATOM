# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`dcp_draft_slots`: where a serial draft step writes its token's KV under
DCP. Each position is written once over the group, by its owner, at the slot
a decode's DCP selection reads it from (`dcp_ops._owned_dcp_slots`, the
virtual page of `block_size * W` positions) and a verify writes it at
(`AiterMLAMetadataBuilder._dcp_round_robin_slot`). A draft step after a verify
that rejected `r` drafts writes at the last accepted token plus the step, not
at the verify window's end."""

import pytest
import torch

from atom.spec_decode.dcp_draft_slots import dcp_draft_slots

BLOCK = 64


def _read_slot(table, pos, world):
    """The slot the DCP selection filter maps `pos` to on its owner, at
    token-level interleave: the table row's page of `BLOCK * world` positions,
    then the position's place among its owner's tokens there."""
    page = BLOCK * world
    return int(table[pos // page]) * BLOCK + (pos % page) // world


@pytest.mark.parametrize("world", (2, 4, 8))
def test_each_position_is_written_once_by_its_owner_where_it_is_read(world):
    tables = torch.tensor([[7, 2, 9, 4], [5, 1, 8, 3]], dtype=torch.int32)
    span = 3 * BLOCK * world
    for pos in range(span):
        positions = torch.tensor([pos, pos])
        written = [
            dcp_draft_slots(positions, tables, BLOCK, rank, world)
            for rank in range(world)
        ]
        owners = [rank for rank in range(world) if written[rank][0] >= 0]
        assert owners == [pos % world]
        for row in range(2):
            got = int(written[pos % world][row])
            assert got == _read_slot(tables[row], pos, world)


def test_a_padding_row_or_a_negative_position_writes_nowhere():
    tables = torch.tensor([[3, 1]], dtype=torch.int32).repeat(3, 1)
    positions = torch.tensor([-1, 0, 5])
    for rank in range(4):
        slots = dcp_draft_slots(positions, tables, BLOCK, rank, 4)
        assert slots[0] == -1
    assert dcp_draft_slots(positions, tables, BLOCK, 0, 4).tolist() == [-1, 192, -1]
    assert dcp_draft_slots(positions, tables, BLOCK, 1, 4).tolist() == [-1, -1, 193]


@pytest.mark.parametrize("rejected", (0, 1, 2, 3))
def test_a_draft_step_after_a_rejection_writes_after_the_last_accepted_token(
    rejected,
):
    """A verify of 3 drafts whose window ends at context 1001 (positions 997
    to 1000) and rejected `rejected` of them: draft step i writes the token at
    1000 - rejected + i, its context backed up by the rejects
    (`EagleProposer._enter_decode_metadata`) -- on that position's owner, at
    its slot -- not at the window's end."""
    world, context = 4, 1001
    table = torch.arange(40, dtype=torch.int32)[None]
    for step in (1, 2):
        backed_up = context - rejected + step
        pos = backed_up - 1
        written = [
            int(dcp_draft_slots(torch.tensor([pos]), table, BLOCK, rank, world)[0])
            for rank in range(world)
        ]
        assert [rank for rank in range(world) if written[rank] >= 0] == [pos % world]
        assert written[pos % world] == _read_slot(table[0], pos, world)
