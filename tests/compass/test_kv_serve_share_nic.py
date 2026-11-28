# SPDX-License-Identifier: MIT
"""``COMPASS_KV_SERVE_SHARE_NIC=1`` (item 36, #3720; `transfer.settle_shared`):
a stage's concurrent transfers share its NIC, each call's bytes at the call rate
over the transfers in flight at its ask; a transfer alone is priced as before.
Unset, nothing changes.
"""

import pytest

from atom.compass.kv import transfer
from atom.compass.kv.transfer import DeviceQueue, ServeModel, StageServe, settle_shared

#: Calls of 4 bytes at 2 bytes a second, 0.1 s a call, no gather, two writes.
SERVE = ServeModel(
    chunk_bytes=4,
    call_bandwidth_bytes_per_s=2.0,
    call_s=0.1,
    gather_s=0.0,
    gather_one_s=0.0,
    stagger_s=0.0,
    device_wait=0.0,
    writes=2,
)


def _alone(a: float, nbytes: int) -> float:
    job = StageServe(SERVE, a, nbytes)
    while job.advance(1e9, DeviceQueue()) is None:
        pass
    return job.done


# -- COMPASS_KV_SERVE_SHARE_NIC ---------------------------------------------------


def test_share_nic_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(transfer.SHARE_NIC, raising=False)
    assert not transfer.share_nic()
    monkeypatch.setenv(transfer.SHARE_NIC, "1")
    assert transfer.share_nic()
    monkeypatch.setenv(transfer.SHARE_NIC, "0")
    assert not transfer.share_nic()


def test_a_transfer_alone_is_priced_as_advance_prices_it():
    job = StageServe(SERVE, 1.0, 40)
    settle_shared([job], 1e9, DeviceQueue())
    assert job.done == _alone(1.0, 40)  # bit for bit: share 1


def test_two_transfers_at_once_move_at_half_the_rate():
    alone = _alone(0.0, 40) - 0.0
    a, b = StageServe(SERVE, 0.0, 40), StageServe(SERVE, 0.0, 40)
    settle_shared([a, b], 1e9, DeviceQueue())
    # 5 calls a write of 2 s of bytes + 0.1 s each: alone 10.5 s; shared 20.5 s.
    assert alone == pytest.approx(10.5)
    assert a.done == pytest.approx(20.5) and b.done == pytest.approx(20.5)


def test_a_transfer_after_another_ended_is_priced_alone():
    a, b = StageServe(SERVE, 0.0, 40), StageServe(SERVE, 11.0, 40)
    settle_shared([a, b], 1e9, DeviceQueue())
    assert a.done == pytest.approx(_alone(0.0, 40))
    assert b.done == pytest.approx(_alone(11.0, 40))


def test_settle_decides_only_calls_asked_by_now_and_resumes():
    a, b = StageServe(SERVE, 0.0, 40), StageServe(SERVE, 0.0, 40)
    settle_shared([a, b], 5.0, DeviceQueue())
    assert a.done is None and b.done is None
    assert min(a.next_ask(), b.next_ask()) > 5.0
    settle_shared([a, b], 1e9, DeviceQueue())
    assert a.done == pytest.approx(20.5) and b.done == pytest.approx(20.5)


def test_advance_after_settle_changes_nothing():
    a, b = StageServe(SERVE, 0.0, 40), StageServe(SERVE, 3.0, 8)
    settle_shared([a, b], 1e9, DeviceQueue())
    done = (a.done, b.done)
    assert (a.advance(1e9, DeviceQueue()), b.advance(1e9, DeviceQueue())) == done
    # b's two calls overlap a: each moves at half the rate.
    assert b.done == pytest.approx(3.0 + 0.1 + 4 / 1.0)


def test_a_transfer_let_go_counts_until_it_ends():
    a = StageServe(SERVE, 0.0, 40)
    settle_shared([a], 1e9, DeviceQueue())  # decided: ends at 10.5
    b = StageServe(SERVE, 1.0, 8)
    settle_shared([b], 1e9, DeviceQueue(), ended=[a.done])
    assert b.done == pytest.approx(1.0 + 0.1 + 4 / 1.0)  # moved at half the rate beside a
    c = StageServe(SERVE, 11.0, 8)
    settle_shared([c], 1e9, DeviceQueue(), ended=[a.done])
    assert c.done == pytest.approx(_alone(11.0, 8))  # a had ended
