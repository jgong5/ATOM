# SPDX-License-Identifier: MIT
"""The Store's calls priced on the stage NIC it shares with the stage's P->D
calls (#3720), under ``COMPASS_KV_CALL_NIC_PS=1`` and
``COMPASS_KV_CALL_NIC_STORE=1``, each off by default:

* **STORE_GET_NIC**: the head prices each load window's get on that NIC's
  fluid (`GetNicLaw`), a later stage's calls taken off its notes.
* **STORE_PUT_NIC**: each save step's put on it too, a lone put at the run's
  own per-chunk put exactly.
* **STORE_PUT_OWNER** (with PUT_NIC): the put priced from the CAL record's put
  stamps -- the floor plus its bytes times a_R R + a_S S + a_O O + a_N N --
  in place of the fluid.
"""

import dataclasses
import json
import math
import random
from types import SimpleNamespace

import pytest

from compass.cost.kv_transfer import ServeModel
from compass.engines.atom.kv import connector, mooncake_store, transfer
from compass.engines.atom.kv.stage_stream import (
    Copy,
    StageNote,
    StageTimeline,
    StreamCopies,
)
from compass.engines.atom.kv.transfer import (
    GetNicLaw,
    NicPS,
    PSLaw,
    Wire,
    spans_average,
    spans_average_local,
)

# C 6 B/s, pg 1.5, pp 0.5; chunks of 2 B (stage 0) / 1 B (stage 1)
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
LAW = GetNicLaw(store_get_solo_bytes_per_s=(5.0, 4.0), store_get_chunk_bytes=(2.0, 1.0))
FLAT = transfer.CallLaw(0.1, 0.0, 1.0, 0.0, 0.0, 0.1)
ONE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                 stagger_s=0.0, device_wait=0.2, writes=1)
PUT = mooncake_store.StoreShell._put_price
GET = mooncake_store.StoreShell._get_price


@pytest.fixture
def clean(monkeypatch):
    for env in (transfer.PUT_NIC, transfer.GET_NIC, transfer.CALL_NIC_PS, connector.CALL_NIC_STORE,
                mooncake_store.PUT_OWNER):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(connector, "pd_state", lambda: None)
    return monkeypatch


def shell(world=2, law=LAW, ps=PS, pk=None, po=None, fixed=0.25, per_chunk=0.5):
    counts = {"put_nic_puts": 0, "put_nic_slowed": 0, "put_nic_extra_s": 0.0}
    if po is not None:
        counts |= {"put_owner_puts": 0, "put_owner_slowed": 0, "put_owner_extra_s": 0.0}
    return SimpleNamespace(_get_nic=(law, ps), _per_stage=1, _pk=pk, _stage=object(), _put_owner=po,
                           _stage_terms={"load": [(0.0, 0.5, 0.0)] * world, "save": [(fixed, 0.1, 0.01, per_chunk)] * world},
                           _pd_done=[Wire() for _ in range(world)], _pd_live=[() for _ in range(world)],
                           _win=[(Wire(), Wire()) for _ in range(world)], counts=counts)


def save(rank, post, last=False):
    """A save copy priced at its step 0 (with `last`, the copy's last step: its post carries the fixed term)."""
    return SimpleNamespace(rank=rank, steps=[(0.1, 0.01, post)] + ([] if last else [(0.1, None, 0.0)]))


# --- STORE_GET_NIC ----------------------------------------------------------------------------------------------------


def test_the_get_law_file_and_the_refusal(clean, tmp_path):
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"law": {"store_get_solo_bytes_per_s": [5, 4], "store_get_chunk_bytes": [2, 1]}}))
    with pytest.raises(ValueError, match="states no store_get_floor_s_per_chunk"):  # the layout floor is required
        GetNicLaw.load(str(p))
    p.write_text(json.dumps({"law": {"store_get_solo_bytes_per_s": [5, 4], "store_get_chunk_bytes": [2, 1],
                                     "store_get_floor_s_per_chunk": [0.5, 0.5]}}))
    assert GetNicLaw.load(str(p)) == GetNicLaw(LAW.store_get_solo_bytes_per_s, LAW.store_get_chunk_bytes, (0.5, 0.5))
    held = json.loads(p.read_text())["law"]
    for name, row in held.items():
        p.write_text(json.dumps({"law": held | {name: [row[0], 10**400]}}))
        with pytest.raises(ValueError, match=f"{name} is an integer too large"):
            GetNicLaw.load(str(p))
        p.write_text(json.dumps({"law": held | {name: [row[0], math.inf]}}))
        assert getattr(GetNicLaw.load(str(p)), name)[1] == math.inf  # as stated
    with pytest.raises(ValueError, match="same stages"):
        GetNicLaw((5.0,), (2.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        GetNicLaw((5.0, 0.0), (2.0, 1.0))
    clean.setenv(transfer.GET_NIC, "1")
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_NIC_PS"):
        connector.ps_law_check(None, object(), True)


def test_the_time_averaged_calls_on_the_wire():
    done = Wire()
    for s, e in ((0.0, 1.0), (0.5, 2.5), (3.0, 4.0)):
        done.add(s, e)
    assert spans_average(done, (), 1.0, 3.0) == pytest.approx(1.5 / 2.0)  # (0.5, 2.5) covers 1.5 of [1, 3]
    assert spans_average(done, [(2.0, 9.0)], 1.0, 3.0) == pytest.approx((1.5 + 1.0) / 2.0)  # a live call cut at 3
    assert spans_average(done, (), 0.0, 4.0) == pytest.approx(1.0) and spans_average(done, (), 2.0, 2.0) == 0.0
    rng = random.Random(3720)
    done = Wire()
    for _ in range(400):
        s = rng.uniform(0.0, 100.0)
        done.add(s, s + rng.expovariate(2.0))
    live = [(rng.uniform(90.0, 100.0), rng.uniform(100.0, 110.0)) for _ in range(3)]
    for _ in range(300):  # PUT_NIC's local form is the same average
        a = rng.uniform(-5.0, 110.0)
        b = a + rng.choice([0.0, 1e-4, 0.01, 0.5, 7.0])
        for lv in ((), live):
            assert spans_average_local(done, lv, a, b) == pytest.approx(spans_average(done, lv, a, b), rel=1e-12, abs=1e-12)


def test_a_get_priced_on_its_stage_s_nic(clean):
    sh = shell()
    # rank 0, stage 0: 4 chunks (2.0 s at the entry's 0.5 s a chunk) x 2 B = 8 B; alone at min(5, 1.5 x 6 / 1.5) = 5 B/s
    assert GET(sh, 0, 10.0, 2.0) == pytest.approx(8 / 5.0)
    # rank 1, stage 1: 4 B; its note says one call on the wire throughout -> min(4, 9 / (1 + 1.5)) = 3.6 B/s
    sh._pd_live[1] = ((0.0, 99.0),)
    assert GET(sh, 1, 10.0, 2.0) == pytest.approx(4 / 3.6)
    # another get of rank 1 in flight and a put: 9 / (1 + 3 + 0.5)
    sh._win[1][0].add(9.0, 11.0)
    sh._win[1][1].add(9.5, 10.5)
    assert GET(sh, 1, 10.0, 2.0) == pytest.approx(4 / (9.0 / 4.5))
    # the head's own stage reads its fluid's calls: half the lone 1.6 s before t covered by one call
    own = Wire()
    own.add(10.0 - 0.8, 10.0)
    clean.setattr(connector, "pd_state", lambda: (own, ()))
    assert GET(sh, 0, 10.0, 2.0) == pytest.approx(8 / min(5.0, 9.0 / (0.5 + 1.5)))


class _Reads(list):
    """A span list that keeps the length of the longest slice read from it."""

    def __init__(self, items):
        super().__init__(items)
        self.most = 0

    def __getitem__(self, i):
        out = super().__getitem__(i)
        if isinstance(i, slice):
            self.most = max(self.most, len(out))
        return out


def test_a_get_reads_only_the_calls_in_its_lone_window_and_prices_as_the_whole_history_does(clean):
    # each stage: 1,000 calls ended before the get's lone window, three in it; stage 1 also one live call
    sh, own = shell(), Wire()
    for w in (sh._pd_done[1], own):
        for i in range(1000):
            w.add(i * 1e-3, i * 1e-3 + 5e-4)
        for s, e in ((8.5, 9.6), (9.2, 12.0), (9.9, 9.95)):
            w.add(s, e)
    sh._pd_live[1] = ((9.5, 11.0),)
    clean.setattr(connector, "pd_state", lambda: (own, ()))
    # rank 1: 4 B alone at 4 B/s, [9, 10]: 0.6 + 0.8 + 0.05 + 0.5 live; rank 0: 8 B at 5 B/s, [8.4, 10]: 1.1 + 0.8 + 0.05
    for k, done, live, nbytes, lone in ((1, sh._pd_done[1], sh._pd_live[1], 4, 1.0), (0, own, (), 8, 1.6)):
        whole = spans_average(done, live, 10.0 - lone, 10.0)  # every call back to the first
        assert whole == pytest.approx(1.95 / lone)
        done._s, done._e = _Reads(done._s), _Reads(done._e)
        assert GET(sh, k, 10.0, 2.0) == pytest.approx(nbytes / (9.0 / (whole + 1.5)), rel=1e-9)
        assert done._s.most <= 3 and done._e.most <= 3  # the calls starting or ending in the window, not the 1,000 before


def test_the_store_layout_is_one_on_the_fitted_entry_and_scales_the_get_elsewhere(clean):
    cal = (0.00018763334418942163, 0.0002068154761904762, 0.00020050189393939393, 0.00015044878981731847)
    target = (9.978269411631975e-05, 0.00010265476705243272, 0.00010614962447493754, 7.974603794325698e-05)
    law = GetNicLaw((20.255e9, 19.744e9, 19.933e9, 21.174e9), (2654208.0, 2654208.0, 2654208.0, 1990656.0), cal)
    assert [law.layout(k, cal[k]) for k in range(4)] == [1.0] * 4  # exactly
    assert [round(law.layout(k, target[k]), 3) for k in range(4)] == [0.532, 0.496, 0.529, 0.530]
    ps = dataclasses.replace(PS, call_ps_nic_bytes_per_s=30e9)

    def on(entry, floor):
        sh = shell(4, GetNicLaw(law.store_get_solo_bytes_per_s, law.store_get_chunk_bytes, floor), ps)
        sh._stage_terms = {"load": [(0.0, g, 0.0) for g in entry]}
        return sh

    for k in range(4):
        assert GET(on(cal, cal), k, 10.0, 100 * cal[k]) == GET(on(cal, None), k, 10.0, 100 * cal[k])
        scaled = GET(on(target, None), k, 10.0, 100 * target[k]) * law.layout(k, target[k])
        assert GET(on(target, cal), k, 10.0, 100 * target[k]) == pytest.approx(scaled, rel=1e-12)


def test_the_head_takes_a_later_stage_s_calls_off_its_note_and_the_stream_takes_the_price():
    sh = shell()
    take = mooncake_store.StoreShell._take_pd
    take(sh, StageNote(1, 5.0, pd=(((1.0, 2.0), (2.0, 3.0)), ((4.0, 6.0),))))
    take(sh, StageNote(1, 6.0))  # a note without calls changes nothing
    assert len(sh._pd_done[1]) == 2 and sh._pd_live[1] == ((4.0, 6.0),)
    seen = []
    sc = StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0})
    sc.get_price = lambda k, t, pre: pre * 2
    sc.on_window = lambda k, kind, s, e: seen.append((kind, round(s, 9), round(e, 9)))
    c = Copy(0, "load", "l", 1.0, [(0.2, 0.01, 0.0)], 8)
    sc.queue(c)
    sc.advance(100.0)
    assert seen == [("get", 1.0, 1.4)] and c.end == pytest.approx(1.41)


def test_between_notes_the_head_sees_the_stage_s_own_calls(clean):
    # one write of 16 B, four calls of 4 B, each 0.1 + 4 / 4 s alone, 0.1 s apart: 0.5-1.6, 1.7-2.8, 2.9-4.0, 4.1-5.2
    nic = NicPS(PS)
    nic.done, nic.done_new = Wire(), []
    j = transfer.SerialServe(ONE, 0.0, 16, [1], connector.SERIAL_WORKERS, lambda e: e)
    spans = Wire()
    transfer.settle_ps([j], 1.0, False, FLAT, True, nic, spans, 16)  # the stage at its note at 1.0: the first call on the wire
    before = (nic.tl, [list(w) for w in j.writes], {s: list(f) for s, f in nic.flows.items()}, len(spans))
    clean.setattr(connector, "_SERVING", [SimpleNamespace(_nic=nic, _jobs=[(j, "A", 1, 4)], _call_law=FLAT,
                                                         _call_gap=True, _wspans=spans, _pool_cap=16)])
    new, ahead = connector.pd_note(1.0)
    assert new == () and [(round(s, 9), round(e, 9)) for s, e in ahead] == [(0.5, 1.6), (1.7, 2.8), (2.9, 4.0)]
    assert (nic.tl, [list(w) for w in j.writes], {s: list(f) for s, f in nic.flows.items()}, len(spans)) == before
    sh = shell()
    mooncake_store.StoreShell._take_pd(sh, StageNote(1, 1.0, pd=(new, ahead)))
    transfer.settle_ps([j], 9.0, False, FLAT, True, nic, spans, 16)  # the stage's own fluid, nothing new come
    for a, b in ((1.0, 1.5), (1.9, 2.4), (2.75, 2.95), (1.2, 3.0)):
        assert spans_average(sh._pd_done[1], sh._pd_live[1], a, b) == pytest.approx(spans_average(nic.done, (), a, b))
    new, live = connector.pd_note(100.0)
    assert len(new) == 4 and not live and nic.done_new == [] and len(nic.done) == 4


# --- STORE_PUT_NIC ----------------------------------------------------------------------------------------------------


def test_a_lone_put_is_its_floor_exactly(clean):
    sh = shell()  # stage 0: Rf = 2 B / 0.5 s = 4 B/s; alone pp C / pp = 6 >= 4
    assert PUT(sh, save(0, 0.5 * 3), 0, 10.0, 0.5 * 3) == 0.5 * 3
    assert PUT(sh, save(0, 0.5 * 2 + 0.25, last=True), 0, 10.0, 0.5 * 2 + 0.25) == 0.5 * 2 + 0.25  # + the fixed term
    # the run's numbers: rank 0's per-kernel put floor, its chunk of 2654208 B, C 30 GB/s, pg 1.5, pp 0.5
    real = PSLaw(call_ps_c0_s=2.037e-4, call_ps_solo_bytes_per_s=20.349e9, call_ps_nic_bytes_per_s=30e9,
                 call_ps_get_weight=1.5, call_ps_put_weight=0.5, call_ps_issue_hold_s=1.5e-4)
    floor = 0.00015570000000000002
    big = GetNicLaw(store_get_solo_bytes_per_s=(20.255e9,), store_get_chunk_bytes=(2654208.0,))
    sh = shell(1, big, real, pk={"put_chunk": [floor]})  # SAVE_PERKERNEL's per-chunk put is the floor
    for n in (1, 3, 25, 101):
        assert PUT(sh, save(0, floor * n), 0, 50.0, floor * n) == floor * n
    assert sh.counts == {"put_nic_puts": 4, "put_nic_slowed": 0, "put_nic_extra_s": 0.0}


def test_the_put_priced_on_its_stage_s_nic(clean):
    sh = shell()
    # rank 0, 3 chunks (1.5 s at its floor: [8.5, 10]); one call on the wire throughout: W = 1 + pp -> 2 B/s < Rf 4
    clean.setattr(connector, "pd_state", lambda: (Wire(), [(0.0, 99.0)]))
    assert PUT(sh, save(0, 1.5), 0, 10.0, 1.5) == pytest.approx(3.0)
    assert PUT(sh, save(0, 1.5 + 0.25, last=True), 0, 10.0, 1.5 + 0.25) == pytest.approx(3.0 + 0.25)
    # a get of the rank over all of it, another put over half of it: W = 1 + 1.5 + 0.5 (0.5 + 1) = 3.25
    sh._win[0][0].add(5.0, 20.0)
    sh._win[0][1].add(9.25, 30.0)
    assert PUT(sh, save(0, 1.5), 0, 10.0, 1.5) == pytest.approx(6.0 / (3.0 / 3.25))
    assert sh.counts["put_nic_slowed"] == 3


def test_the_put_refusals_and_the_stream_takes_the_put_price(clean):
    assert mooncake_store.put_nic_check(SimpleNamespace()) is False  # unset: nothing read
    clean.setenv(transfer.PUT_NIC, "1")
    for sh in (SimpleNamespace(), SimpleNamespace(_get_nic=None, _stage=object()),
               SimpleNamespace(_get_nic=(LAW, PS), _stage=None)):
        with pytest.raises(ValueError, match="COMPASS_STORE_PUT_NIC=1 prices the puts as COMPASS_STORE_GET_NIC=1"):
            mooncake_store.put_nic_check(sh)
    assert mooncake_store.put_nic_check(shell()) is True
    for holds in (False, True):
        seen, asked = [], []
        sc = StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0}, holds=holds)
        sc.put_price = lambda c, i, t, post: asked.append((i, round(t, 9), post)) or post * 2
        sc.on_window = lambda k, kind, s, e: seen.append((kind, round(s, 9), round(e, 9)))
        c = Copy(0, "save", "s", 1.0, [(0.2, 0.01, 0.3), (0.0, None, 0.05)], 8)
        sc.queue(c)
        sc.advance(100.0)
        assert asked == [(0, 1.21, 0.3)] and seen == [("put", 1.21, 1.81)] and c.end == pytest.approx(1.86)


# --- STORE_PUT_OWNER --------------------------------------------------------------------------------------------------

COEF = {"R": 0.5, "S": 0.25, "O": 0.125, "N": 0.0625}  # s per byte per op in flight
LAW4 = GetNicLaw(store_get_solo_bytes_per_s=(5.0, 4.0, 5.0, 5.0), store_get_chunk_bytes=(2.0, 1.0, 2.0, 2.0))


def owner(coef=COEF, numa=(0, 0, 1, 1)):
    w = len(numa)
    return {"coef": dict(coef), "numa": list(numa), "path": "<test>",
            "sib": [[j for j in range(w) if j != k and numa[j] == numa[k]] for k in range(w)],
            "oth": [[j for j in range(w) if numa[j] != numa[k]] for k in range(w)]}


def test_a_lone_owner_put_is_its_floor_and_others_traffic_prices_it_on_the_record_law(clean):
    sh = shell(4, LAW4, po=owner())
    for n in (1, 3, 25):
        assert PUT(sh, save(0, 0.5 * n), 0, 10.0, 0.5 * n) == 0.5 * n
    sh._win[0][0].add(1.0, 2.0)  # traffic ended before the lone duration, or starting after the put, does not count
    sh._win[1][0].add(10.5, 20.0)
    assert PUT(sh, save(0, 1.5), 0, 10.0, 1.5) == 1.5
    assert sh.counts["put_owner_slowed"] == 0 and sh.counts["put_nic_puts"] == 0  # PUT_NIC's fluid never ran
    # rank 1 (1 B chunks), 3 chunks: lone [8.5, 10]. R: its own get (1); S: rank 0, two gets, one over half (1.5);
    # O: rank 2 one get (1); N: one P->D call of stage 1 (1)
    for k, s in ((1, 0.0), (0, 0.0), (0, 9.25), (2, 0.0)):
        sh._win[k][0].add(s, 99.0)
    sh._win[1][1].add(0.0, 99.0)  # another put of the rank: no term
    sh._pd_live[1] = ((0.0, 99.0),)
    per_byte = 0.5 * 1 + 0.25 * 1.5 + 0.125 * 1 + 0.0625 * 1
    assert PUT(sh, save(1, 1.5), 0, 10.0, 1.5) == pytest.approx(1.5 + 3 * per_byte)
    assert PUT(sh, save(1, 1.75, last=True), 0, 10.0, 1.75) == pytest.approx(1.75 + 3 * per_byte)
    assert sh.counts["put_owner_extra_s"] == pytest.approx(2 * 3 * per_byte) and sh.counts["put_nic_puts"] == 0
    off = shell(4, LAW4)  # off: PUT_NIC's fluid, its counters moving
    off._win, off._pd_live = sh._win, sh._pd_live
    assert PUT(off, save(1, 1.5), 0, 10.0, 1.5) != pytest.approx(1.5 + 3 * per_byte) and off.counts["put_nic_puts"] == 1
    sib = shell(4, LAW4, po=owner(coef={"R": 0.0, "S": 1.0, "O": 0.0, "N": 0.0}))
    sib._win[3][0].add(0.0, 99.0)  # rank 3 is rank 2's sibling, rank 0's other
    assert PUT(sib, save(2, 1.0), 0, 10.0, 1.0) == pytest.approx(1.0 + 2 * 2.0) and PUT(sib, save(0, 1.0), 0, 10.0, 1.0) == 1.0


def test_the_owner_law_and_its_refusals(clean, tmp_path):
    def law_file(d, **over):
        law = {"a_s_per_byte": {"R": 2.3e-10, "S": 3e-12, "O": 4.6e-12, "N": 2.2e-11}, "numa_of_rank": [0, 0, 1, 1]} | over
        p = d / "law.json"
        p.write_text(json.dumps(law))
        return str(p)

    assert mooncake_store.put_owner_law(4) is None  # unset: nothing read
    clean.setenv(mooncake_store.PUT_OWNER, law_file(tmp_path))
    with pytest.raises(ValueError, match="refused without COMPASS_STORE_PUT_NIC=1"):
        mooncake_store.put_owner_law(4)
    clean.setenv(transfer.PUT_NIC, "1")
    po = mooncake_store.put_owner_law(4)
    assert po["coef"] == {"R": 2.3e-10, "S": 3e-12, "O": 4.6e-12, "N": 2.2e-11}
    assert po["sib"] == [[1], [0], [3], [2]] and po["oth"] == [[2, 3], [2, 3], [0, 1], [0, 1]]
    with pytest.raises(ValueError, match="numa_of_rank must list 2"):
        mooncake_store.put_owner_law(2)
    for i, bad in enumerate([{"a_s_per_byte": {"R": 1e-10, "S": 0, "O": 0}},
                             {"a_s_per_byte": {"R": math.nan, "S": 0, "O": 0, "N": 0}},
                             {"a_s_per_byte": {"R": 10**400, "S": 0, "O": 0, "N": 0}},
                             {"a_s_per_byte": {"R": True, "S": 0, "O": 0, "N": 0}}, {"numa_of_rank": [0, 0, 1, -1]}]):
        d = tmp_path / f"b{i}"
        d.mkdir()
        clean.setenv(mooncake_store.PUT_OWNER, law_file(d, **bad))
        with pytest.raises(ValueError, match="COMPASS_STORE_PUT_OWNER law"):
            mooncake_store.put_owner_law(4)
