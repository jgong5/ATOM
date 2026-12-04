# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_GET_NIC=1`` (#3720 L6 e8sfu), under ``COMPASS_KV_CALL_NIC_PS=1`` and ``COMPASS_KV_CALL_NIC_STORE=1``: the Store's
head prices each load window's get on the fluid of the stage NIC it shares with the stage's P->D calls. Unset, the entry's get."""

import dataclasses
import json
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, mooncake_store, stage_stream, transfer
from atom.compass.kv.stage_stream import Copy, StageNote, StageTimeline, StreamCopies
from atom.compass.kv.transfer import GetNicLaw, NicPS, PSLaw, Wire, spans_average

PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
LAW = GetNicLaw(store_get_solo_bytes_per_s=(5.0, 4.0), store_get_chunk_bytes=(2.0, 1.0))


@pytest.fixture
def clean(monkeypatch):
    for env in (transfer.GET_NIC, transfer.CALL_NIC_PS, connector.CALL_NIC_STORE):
        monkeypatch.delenv(env, raising=False)
    return monkeypatch


def test_the_law_file(tmp_path):
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": {"store_get_solo_bytes_per_s": [5, 4], "store_get_chunk_bytes": [2, 1]}}))
    with pytest.raises(ValueError, match="states no store_get_floor_s_per_chunk"):  # commit 7: the layout floor is required
        GetNicLaw.load(str(p))
    p.write_text(json.dumps({"law": {"store_get_solo_bytes_per_s": [5, 4], "store_get_chunk_bytes": [2, 1],
                                     "store_get_floor_s_per_chunk": [0.5, 0.5]}}))
    assert GetNicLaw.load(str(p)) == GetNicLaw(LAW.store_get_solo_bytes_per_s, LAW.store_get_chunk_bytes, (0.5, 0.5))
    p.write_text(json.dumps({"law": {"store_get_solo_bytes_per_s": [5, 4]}}))
    with pytest.raises(ValueError, match="states no store_get_chunk_bytes"):
        GetNicLaw.load(str(p))
    with pytest.raises(ValueError, match="same stages"):
        GetNicLaw((5.0,), (2.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        GetNicLaw((5.0, 0.0), (2.0, 1.0))


def test_the_time_averaged_calls_on_the_wire():
    done = Wire()
    for s, e in ((0.0, 1.0), (0.5, 2.5), (3.0, 4.0)):
        done.add(s, e)
    assert spans_average(done, (), 1.0, 3.0) == pytest.approx(1.5 / 2.0)  # (0.5,2.5) covers 1.5 of [1, 3]
    assert spans_average(done, [(2.0, 9.0)], 1.0, 3.0) == pytest.approx((1.5 + 1.0) / 2.0)  # a live call cut at 3
    assert spans_average(done, (), 0.0, 4.0) == pytest.approx(4.0 / 4.0)
    assert spans_average(done, (), 2.0, 2.0) == 0.0


def shell(per_stage=1, world=2):
    return SimpleNamespace(_get_nic=(LAW, PS), _per_stage=per_stage, _stage_terms={"load": [(0.0, 0.5, 0.0)] * world},
                           _pd_done=[Wire() for _ in range(2)], _pd_live=[(), ()],
                           _win=[(Wire(), Wire()) for _ in range(world)])


def test_a_get_priced_on_its_stage_s_nic(clean):
    sh = shell()
    price = mooncake_store.StoreShell._get_price
    clean.setattr(connector, "pd_state", lambda: None)
    # rank 0, stage 0: 4 chunks (2.0 s at the entry's 0.5 s a chunk) x 2 B = 8 B; alone at min(5, 1.5 x 6 / 1.5) = 5 B/s
    assert price(sh, 0, 10.0, 2.0) == pytest.approx(8 / 5.0)
    # rank 1, stage 1: 4 B; its note says one call on the wire throughout -> min(4, 9 / (1 + 1.5)) = 3.6 B/s
    sh._pd_live[1] = ((0.0, 99.0),)
    assert price(sh, 1, 10.0, 2.0) == pytest.approx(4 / 3.6)
    # another get of rank 1 in flight and a put: 9 / (1 + 3 + 0.5)
    sh._win[1][0].add(9.0, 11.0)
    sh._win[1][1].add(9.5, 10.5)
    assert price(sh, 1, 10.0, 2.0) == pytest.approx(4 / (9.0 / 4.5))
    # the head's own stage reads its fluid's calls: half the lone 1.6 s before t covered by one call
    own = Wire()
    own.add(10.0 - 0.8, 10.0)
    clean.setattr(connector, "pd_state", lambda: (own, ()))
    assert price(sh, 0, 10.0, 2.0) == pytest.approx(8 / min(5.0, 9.0 / (0.5 + 1.5)))


def test_the_head_takes_a_later_stage_s_calls_off_its_note():
    sh = shell()
    take = mooncake_store.StoreShell._take_pd
    take(sh, StageNote(1, 5.0, pd=(((1.0, 2.0), (2.0, 3.0)), ((4.0, 6.0),))))
    take(sh, StageNote(1, 6.0))  # a note without calls changes nothing
    assert len(sh._pd_done[1]) == 2 and sh._pd_live[1] == ((4.0, 6.0),)


def test_the_stream_takes_the_price_and_reports_it():
    seen = []
    sc = StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0})
    sc.get_price = lambda k, t, pre: pre * 2
    sc.on_window = lambda k, kind, s, e: seen.append((kind, round(s, 9), round(e, 9)))
    c = Copy(0, "load", "l", 1.0, [(0.2, 0.01, 0.0)], 8)
    sc.queue(c)
    sc.advance(100.0)
    assert seen == [("get", 1.0, 1.4)] and c.end == pytest.approx(1.41)


def test_the_fluid_keeps_its_ended_calls_for_the_head(clean):
    ps = dataclasses.replace(PS, call_ps_nic_bytes_per_s=1e9)
    nic = NicPS(ps)
    nic.done, nic.done_new = Wire(), []
    serve = transfer.ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                                stagger_s=0.0, device_wait=0.2, writes=1)
    j = transfer.SerialServe(serve, 0.0, 8, [1], connector.SERIAL_WORKERS, lambda e: e)
    flat = transfer.CallLaw(0.1, 0.0, 1.0, 0.0, 0.0, 0.1, 4.0, 6.0)
    transfer.settle_ps([j], 100.0, False, flat, True, nic, Wire(), 16)
    assert len(nic.done) == 2 and nic.done_new == [(0.5, pytest.approx(1.6)), (pytest.approx(1.7), pytest.approx(2.8))]
    clean.setattr(connector, "_SERVING", [SimpleNamespace(_nic=nic, _jobs=[(j, "A", 1, 2)], _call_law=flat, _call_gap=True,
                                                         _wspans=Wire(), _pool_cap=16)])  # both calls ended: none ahead
    new, live = connector.pd_note(100.0)
    assert len(new) == 2 and live == () and nic.done_new == [] and connector.pd_state()[0] is nic.done


def test_between_notes_the_head_sees_the_stage_s_own_calls(clean):
    # (commit 5) one write of 16 B, four calls of 4 B, each 0.1 + 4 / 4 s alone, 0.1 s apart: 0.5-1.6, 1.7-2.8, 2.9-4.0, 4.1-5.2
    nic = NicPS(PS)
    nic.done, nic.done_new = Wire(), []
    serve = transfer.ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                                stagger_s=0.0, device_wait=0.2, writes=1)
    j = transfer.SerialServe(serve, 0.0, 16, [1], connector.SERIAL_WORKERS, lambda e: e)
    flat = transfer.CallLaw(0.1, 0.0, 1.0, 0.0, 0.0, 0.1, 4.0, 6.0)
    spans = Wire()
    transfer.settle_ps([j], 1.0, False, flat, True, nic, spans, 16)  # the stage at its note at 1.0: the first call on the wire
    before = (nic.tl, [list(w) for w in j.writes], {s: list(f) for s, f in nic.flows.items()}, len(spans))
    clean.setattr(connector, "_SERVING", [SimpleNamespace(_nic=nic, _jobs=[(j, "A", 1, 4)], _call_law=flat, _call_gap=True,
                                                         _wspans=spans, _pool_cap=16)])
    new, ahead = connector.pd_note(1.0)
    assert new == () and [(round(s, 9), round(e, 9)) for s, e in ahead] == [(0.5, 1.6), (1.7, 2.8), (2.9, 4.0)]  # to 1.0 + 2.0
    assert (nic.tl, [list(w) for w in j.writes], {s: list(f) for s, f in nic.flows.items()}, len(spans)) == before and nic.done_new == []  # left as it was
    sh = shell()
    mooncake_store.StoreShell._take_pd(sh, StageNote(1, 1.0, pd=(new, ahead)))
    transfer.settle_ps([j], 9.0, False, flat, True, nic, spans, 16)  # the stage's own fluid, nothing new come
    for a, b in ((1.0, 1.5), (1.9, 2.4), (2.75, 2.95), (1.2, 3.0)):
        assert spans_average(sh._pd_done[1], sh._pd_live[1], a, b) == pytest.approx(spans_average(nic.done, (), a, b))
    assert spans_average(Wire(), [(0.5, 1.6)], 1.9, 2.4) == 0.0  # what the note's on-wire call alone told the head


# commit 7 (GET_LAYOUT): stage_stream.load[k][1] of the entries, exact reprs (p2_c64unc/fits/)
CAL_GET = (0.00018763334418942163, 0.0002068154761904762, 0.00020050189393939393, 0.00015044878981731847)  # _cal_sim_ss_dk b6366038
CAL400_GET = (0.00018763334418942163, 0.0002068154761904762, 0.00020050189393939393, 0.00015044878981731847)  # _cal400_ d622f7ea
G35_GET = (9.978269411631975e-05, 0.00010265476705243272, 0.00010614962447493754, 7.974603794325698e-05)  # _tgt_sim_ss_g35_dk b22683ae


def test_the_store_layout_is_one_on_the_fitted_entry_and_scales_the_get_elsewhere(clean):
    law = GetNicLaw((20.255e9, 19.744e9, 19.933e9, 21.174e9), (2654208.0, 2654208.0, 2654208.0, 1990656.0), CAL_GET)
    for k in range(4):
        assert law.layout(k, CAL_GET[k]) == 1.0 and law.layout(k, CAL400_GET[k]) == 1.0  # exactly
    assert [round(law.layout(k, G35_GET[k]), 3) for k in range(4)] == [0.532, 0.496, 0.529, 0.530]
    ps = dataclasses.replace(PS, call_ps_nic_bytes_per_s=30e9)
    clean.setattr(connector, "pd_state", lambda: None)
    price = mooncake_store.StoreShell._get_price

    def shell_on(entry, floor):
        return SimpleNamespace(_get_nic=(GetNicLaw(law.store_get_solo_bytes_per_s, law.store_get_chunk_bytes, floor), ps),
                               _per_stage=1, _stage_terms={"load": [(0.0, g, 0.0) for g in entry]},
                               _pd_done=[Wire() for _ in range(4)], _pd_live=[()] * 4, _win=[(Wire(), Wire()) for _ in range(4)])

    for k in range(4):
        # 100 chunks on the fitted entry: priced exactly as without the layout (commit 6's arithmetic)
        assert price(shell_on(CAL_GET, CAL_GET), k, 10.0, 100 * CAL_GET[k]) == price(shell_on(CAL_GET, None), k, 10.0, 100 * CAL_GET[k])
        # the g35 entry: the same 100 chunks (its own per-chunk price counts them), the get scaled by its layout
        own = price(shell_on(G35_GET, CAL_GET), k, 10.0, 100 * G35_GET[k])
        flat = price(shell_on(G35_GET, None), k, 10.0, 100 * G35_GET[k])
        assert own == pytest.approx(flat * law.layout(k, G35_GET[k]), rel=1e-12)
    # with P->D calls on the wire the capacity term scales the same (min(Rg, pg C / W) / f)
    sh, sf = shell_on(G35_GET, CAL_GET), shell_on(G35_GET, None)
    for s in (sh, sf):
        s._pd_live[1] = ((0.0, 99.0), (0.0, 99.0), (0.0, 99.0))
    assert price(sh, 1, 10.0, 100 * G35_GET[1]) == pytest.approx(price(sf, 1, 10.0, 100 * G35_GET[1]) * law.layout(1, G35_GET[1]), rel=1e-12)


def test_the_refusal(clean):
    clean.setenv(transfer.GET_NIC, "1")
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_NIC_PS"):
        connector.ps_law_check(None, object(), True)
