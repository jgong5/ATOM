# SPDX-License-Identifier: MIT
"""`slot_bandwidth_bytes_per_s`: the state slot's write on its own rate (opt-in; absent = today)."""

import math

import pytest

from compass.cost.kv_transfer import Link, TransferModel
from compass.engines.atom.kv.transfer import SharedNic

BLOCK, SLOT = 470016, 47071236


def model(**kw):
    return TransferModel(
        0.0007, 7e9, BLOCK, slot_bytes=SLOT, slot_after_blocks=True, **kw
    )


def test_absent_is_today():
    m0 = TransferModel(0.0013, 8.2e9, BLOCK, slot_bytes=SLOT, slot_after_blocks=True)
    for b in (0, 1, 16, 1024, 2048):
        want = m0.writes(b) * 0.0013 + (b * BLOCK + SLOT) / 8.2e9
        assert math.isclose(m0.duration_s(b), want, rel_tol=1e-12)
        assert math.isclose(m0.move_s(b), (b * BLOCK + SLOT) / 8.2e9, rel_tol=1e-12)


def test_slot_at_its_own_rate():
    m = model(slot_bandwidth_bytes_per_s=19e9)
    for b in (0, 8, 1024):
        want = m.writes(b) * 0.0007 + b * BLOCK / 7e9 + SLOT / 19e9
        assert math.isclose(m.duration_s(b), want, rel_tol=1e-12)


def test_link_holds_the_slot_at_its_rate():
    m = model(slot_bandwidth_bytes_per_s=19e9)
    link = Link(m)
    d1 = link.start(0.0, 1024)
    assert math.isclose(d1, m.duration_s(1024), rel_tol=1e-12)
    # a second write arriving at once waits for the first's bytes and its first write's latency
    d2 = link.start(0.0, 8)
    free = 0.0007 + m.move_s(1024)
    assert math.isclose(d2, free + m.duration_s(8), rel_tol=1e-12)


def test_no_slot_bytes_ignores_the_rate():
    m = TransferModel(0.001, 7e9, BLOCK, slot_bandwidth_bytes_per_s=19e9)
    assert math.isclose(m.duration_s(10), 0.001 + 10 * BLOCK / 7e9, rel_tol=1e-12)


def test_refusals():
    with pytest.raises(ValueError):
        model(slot_bandwidth_bytes_per_s=-1.0)
    with pytest.raises(ValueError):
        SharedNic(
            model(slot_bandwidth_bytes_per_s=19e9, nic_bandwidth_bytes_per_s=12e9)
        )


def test_schema_takes_the_field():
    from compass.cost.spec.fields import BY_PATH
    from compass.cost.spec.layers import NETWORK

    assert "interconnect.inter_node.slot_bandwidth_bytes_per_s" in BY_PATH
    assert "interconnect.intra_node.slot_bandwidth_bytes_per_s" in BY_PATH
    assert "interconnect.inter_node.slot_bandwidth_bytes_per_s" in NETWORK
