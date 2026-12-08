# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A link's last write's moving interval (`Link.moving`, which
``COMPASS_COPY_CONTENTION`` reads) ends where the link's bytes have moved,
the state slot at its own rate (``slot_bandwidth_bytes_per_s``) included.
No device."""

import pytest

from atom.compass.kv.transfer import Link, TransferModel

BLOCK, SLOT = 470016, 47071236


@pytest.mark.parametrize("slot_rate", [0.0, 19e9], ids=["one rate", "slot rate"])
def test_a_write_s_bytes_move_until_the_link_is_free(slot_rate):
    m = TransferModel(
        0.0007,
        7e9,
        BLOCK,
        slot_bytes=SLOT,
        slot_after_blocks=True,
        slot_bandwidth_bytes_per_s=slot_rate,
    )
    link = Link(m)
    link.start(1.0, 1024)
    gap = (m.writes(1024) - 1) * 0.0007
    moved = 1024 * BLOCK + SLOT
    assert link.moving == pytest.approx((1.0, 1.0 + gap + m.move_s(1024), moved))
    if slot_rate:
        assert m.move_s(1024) == pytest.approx(1024 * BLOCK / 7e9 + SLOT / slot_rate)
