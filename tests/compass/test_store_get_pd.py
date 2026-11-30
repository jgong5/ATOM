# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_GET_PD=1`` (#3720, item 50): a Store load's get priced under
the P->D transfers on its stage's NIC and the rank's other load worker
(`atom.compass.kv.stage_stream.get_multiplier`), the NIC's transfers kept by
the serving stage (`atom.compass.kv.transfer.NicTransfers`) and a later
stage's reaching the head on its notes. Unset, nothing changes."""

import functools
import pickle
from types import SimpleNamespace

import pytest
from test_mooncake_store_lp import _entry
from test_mooncake_store_stage_stream import _shell, _terms

from atom.compass.kv import connector, stage_stream
from atom.compass.kv.mooncake_store import StoreShell
from atom.compass.kv.stage_stream import Copy, StageNote, StageTimeline, StreamCopies
from atom.compass.kv.transfer import NicTransfers

PD = {"ov": 0.35, "n": 0.15, "cap": 4, "norm": [1.25]}


def test_a_nic_counts_its_transfers_in_service_from_arrival_to_end():
    nic = NicTransfers()
    nic.taken(1, 1.0, 8e9)
    nic.taken(2, 1.5, 4e9)
    assert nic.in_service(0.9) == 0
    assert nic.in_service(1.6) == 2  # undecided ones are in service from arrival
    nic.ended(1, 3.0)
    assert nic.in_service(2.9) == 2 and nic.in_service(3.0) == 1
    assert nic.in_service(2.0, cap=1) == 1
    assert nic.rate(2.0) == pytest.approx(8e9 / 2.0)  # the decided one at its mean rate
    nic.forget_before(3.5)
    assert nic.in_service(2.0) == 1  # transfer 1 forgotten, 2 still undecided


def test_a_later_stage_s_changes_apply_at_the_head():
    nic = NicTransfers()
    nic.apply([(7, 2.0, None, 1e9), (8, 2.5, None, 1e9), (7, 2.0, 4.0, 0.0)])
    assert nic.in_service(3.0) == 2 and nic.in_service(4.5) == 1
    note = StageNote(1, 3.0, window=(1, 2, 3, 4), pd=((9, 1.0, None, 5.0),))
    assert pickle.loads(pickle.dumps(note)) == note
    assert StageNote(1, 3.0).pd is None  # unset, a note carries none


def test_the_get_factor_reads_the_other_worker_and_the_transfers_capped():
    assert stage_stream.get_multiplier(PD, 0, False, 0) == pytest.approx(1 / 1.25)
    assert stage_stream.get_multiplier(PD, 0, True, 2) == pytest.approx((1 + 0.35 + 0.3) / 1.25)
    assert stage_stream.get_multiplier(PD, 0, True, 9) == pytest.approx((1 + 0.35 + 0.6) / 1.25)


def test_the_switch_needs_the_entry_s_load_pd(monkeypatch):
    e = _entry(world=1, stage_stream=_terms())
    stage_stream.check_terms(e)  # unset: not read
    monkeypatch.setenv(stage_stream.GET_PD_ENV, "1")
    with pytest.raises(ValueError, match="load_pd"):
        stage_stream.check_terms(e)
    with pytest.raises(ValueError, match="load_pd"):
        stage_stream.check_terms(_entry(world=1, stage_stream=_terms() | {"load_pd": PD | {"norm": [1.0, 1.0]}}))
    ok = stage_stream.check_terms(_entry(world=1, stage_stream=_terms() | {"load_pd": PD}))
    assert ok["load_pd"] == PD


def test_a_load_window_s_get_is_scaled_where_it_starts_and_its_kernel_is_not():
    def run(scale):
        sc = StreamCopies([{"load": 2, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.25})
        sc.get_scale = scale
        c = Copy(0, "load", "r", 0.0, [(0.1, 0.01, 0.0), (0.05, 0.01, 0.002)], 6)
        sc.queue(c)
        sc.advance(10.0)
        return c

    flat = run(None)
    assert flat.end == pytest.approx(0.1 + 0.01 + 0.05 + 0.01 + 0.002) and flat.gets is None
    seen = []
    scaled = run(lambda k, t, ov: seen.append((k, round(t, 6), ov)) or 2.0)
    assert scaled.end == pytest.approx(0.2 + 0.01 + 0.1 + 0.01 + 0.002)
    assert scaled.gets == [2.0, 2.0]
    assert seen == [(0, 0.0, False), (0, 0.21, False)]  # each window's get start, alone


def test_another_load_in_service_on_the_rank_is_the_other_worker():
    sc = StreamCopies([{"load": 2, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.25})
    seen = []
    sc.get_scale = lambda k, t, ov: seen.append(ov) or 1.0
    sc.queue(Copy(0, "load", "a", 0.0, [(1.0, None, 0.0)], 4))
    sc.queue(Copy(0, "load", "b", 0.5, [(1.0, None, 0.0)], 4))
    sc.queue(Copy(0, "save", "s", 0.5, [(0.0, 0.01, 0.0)], 2))  # a save is not scaled
    sc.advance(10.0)
    assert seen == [False, True]


def test_the_head_prices_a_rank_s_get_on_its_stage_s_transfers(monkeypatch):
    fake, req, clock, done, sent, refused = _shell(world=2)
    fake._get_pd = {"ov": 0.0, "n": 0.5, "cap": 4, "norm": [1.0, 1.0]}
    own = NicTransfers()
    own.taken(1, 0.0)
    monkeypatch.setattr(connector, "nic_transfers", lambda: own)
    fake._stage_nics = [None, NicTransfers()]
    fake._get_scale = functools.partial(StoreShell._get_scale, fake)
    assert fake._get_scale(0, 0.5, False) == pytest.approx(1.5)  # the head's own NIC: 1 transfer
    assert fake._get_scale(1, 0.5, False) == pytest.approx(1.0)  # stage 1 told of none yet
    monkeypatch.setattr(
        stage_stream, "drain", lambda: [StageNote(1, 0.4, pd=((5, 0.1, None, 1e9), (6, 0.2, None, 1e9)))]
    )
    clock.t = 0.5
    fake._stage_run_due()
    assert fake._get_scale(1, 0.5, False) == pytest.approx(2.0)


def test_a_serving_stage_hands_its_transfer_changes_once(monkeypatch):
    stage = SimpleNamespace(_nic=NicTransfers(), _pd_delta=[(1, 0.0, None, 8.0), (1, 0.0, 2.0, 0.0)])
    monkeypatch.setattr(connector, "_SERVING", [stage])
    assert connector.nic_transfers() is stage._nic
    assert connector.drain_pd_delta() == [(1, 0.0, None, 8.0), (1, 0.0, 2.0, 0.0)]
    assert connector.drain_pd_delta() == []


def test_unset_a_serving_stage_keeps_no_nic(monkeypatch):
    monkeypatch.delenv("COMPASS_STORE_GET_PD", raising=False)
    assert not connector.get_pd_on()
    monkeypatch.setattr(connector, "_SERVING", [SimpleNamespace(_nic=None, _pd_delta=[])])
    assert connector.nic_transfers() is None and connector.drain_pd_delta() == []
