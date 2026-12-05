# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_PUT_OWNER=<law>`` (#3720, F160): with ``COMPASS_STORE_PUT_NIC=1`` on, each save step's put is priced
from the CAL record's own put stamps -- the floor plus the put's bytes times a_R R + a_S S + a_O O + a_N N (its rank's
gets, the same-NUMA owners' ranks' gets, the other ranks' gets, its stage's P->D calls in flight) -- REPLACING
PUT_NIC's NIC fluid: no residual fluid term, put_nic_* counters untouched. A lone put is its floor exactly."""

import json
import math
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, mooncake_store, transfer
from atom.compass.kv.transfer import GetNicLaw, PSLaw, Wire

PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
LAW = GetNicLaw(store_get_solo_bytes_per_s=(5.0, 4.0, 5.0, 5.0), store_get_chunk_bytes=(2.0, 1.0, 2.0, 2.0))
PRICE = mooncake_store.StoreShell._put_price
COEF = {"R": 0.5, "S": 0.25, "O": 0.125, "N": 0.0625}  # s per byte per op in flight
NUMA = [0, 0, 1, 1]


@pytest.fixture
def clean(monkeypatch):
    for env in (transfer.PUT_NIC, transfer.GET_NIC, transfer.CALL_NIC_PS, connector.CALL_NIC_STORE, mooncake_store.PUT_OWNER):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(connector, "pd_state", lambda: None)
    return monkeypatch


def owner(coef=COEF, numa=NUMA):
    w = len(numa)
    return {"coef": dict(coef), "numa": list(numa), "path": "<test>",
            "sib": [[j for j in range(w) if j != k and numa[j] == numa[k]] for k in range(w)],
            "oth": [[j for j in range(w) if numa[j] != numa[k]] for k in range(w)]}


def shell(po=None, fixed=0.25, per_chunk=0.5, world=4):
    counts = {"put_nic_puts": 0, "put_nic_slowed": 0, "put_nic_extra_s": 0.0}
    if po is not None:
        counts |= {"put_owner_puts": 0, "put_owner_slowed": 0, "put_owner_extra_s": 0.0}
    return SimpleNamespace(_get_nic=(LAW, PS), _per_stage=1, _pk=None, _stage=object(), _put_owner=po,
                           _stage_terms={"save": [(fixed, 0.1, 0.01, per_chunk)] * world},
                           _pd_done=[Wire() for _ in range(world)], _pd_live=[() for _ in range(world)],
                           _win=[(Wire(), Wire()) for _ in range(world)], counts=counts)


def save(rank, post, last=False):
    return SimpleNamespace(rank=rank, steps=[(0.1, 0.01, post)] + ([] if last else [(0.1, None, 0.0)]))


def test_a_lone_put_is_its_floor_exactly(clean):
    sh = shell(owner())
    for n in (1, 3, 25):
        assert PRICE(sh, save(0, 0.5 * n), 0, 10.0, 0.5 * n) == 0.5 * n
    assert PRICE(sh, save(0, 0.5 * 2 + 0.25, last=True), 0, 10.0, 0.5 * 2 + 0.25) == 0.5 * 2 + 0.25
    # traffic that ended before the lone duration, or starts after the put, does not count
    sh._win[0][0].add(1.0, 2.0)
    sh._win[1][0].add(10.5, 20.0)
    sh._pd_done[0].add(3.0, 4.0)
    assert PRICE(sh, save(0, 1.5), 0, 10.0, 1.5) == 1.5
    assert sh.counts["put_owner_puts"] == 5 and sh.counts["put_owner_slowed"] == 0 and sh.counts["put_owner_extra_s"] == 0.0
    assert sh.counts["put_nic_puts"] == 0  # PUT_NIC's fluid never ran


def test_the_put_priced_on_the_record_law_not_the_fluid(clean):
    sh = shell(owner())
    # rank 1 (stage 1, 1 B chunks), 3 chunks: lone [8.5, 10]. R: its own get over all of it (1); S: rank 0 (same NUMA)
    # two gets, one over half (1.5); O: rank 2 one get over all (1); N: one P->D call of stage 1 over all (1)
    sh._win[1][0].add(0.0, 99.0)
    sh._win[0][0].add(0.0, 99.0)
    sh._win[0][0].add(9.25, 99.0)
    sh._win[2][0].add(0.0, 99.0)
    sh._win[1][1].add(0.0, 99.0)  # another put of the rank: no term in PUT_OWNER
    sh._pd_live[1] = ((0.0, 99.0),)
    per_byte = 0.5 * 1 + 0.25 * 1.5 + 0.125 * 1 + 0.0625 * 1
    assert PRICE(sh, save(1, 1.5), 0, 10.0, 1.5) == pytest.approx(1.5 + 3 * 1.0 * per_byte)
    # the last step keeps its fixed term inside the post, as PUT_NIC's caller hands it
    assert PRICE(sh, save(1, 1.5 + 0.25, last=True), 0, 10.0, 1.5 + 0.25) == pytest.approx(1.75 + 3 * per_byte)
    assert sh.counts["put_owner_slowed"] == 2 and sh.counts["put_owner_extra_s"] == pytest.approx(2 * 3 * per_byte)
    assert sh.counts["put_nic_puts"] == 0 and sh.counts["put_nic_slowed"] == 0 and sh.counts["put_nic_extra_s"] == 0.0
    # the same shell with PUT_OWNER off prices on PUT_NIC's fluid: a different number, and its counters move
    off = shell(None)
    off._win, off._pd_live = sh._win, sh._pd_live
    fluid = PRICE(off, save(1, 1.5), 0, 10.0, 1.5)
    assert fluid != pytest.approx(1.5 + 3 * per_byte) and off.counts["put_nic_puts"] == 1


def test_the_numa_groups(clean):
    sh = shell(owner(coef={"R": 0.0, "S": 1.0, "O": 0.0, "N": 0.0}))
    sh._win[3][0].add(0.0, 99.0)  # rank 3 is rank 2's sibling, rank 0's other
    assert PRICE(sh, save(2, 1.0), 0, 10.0, 1.0) == pytest.approx(1.0 + 2 * 2.0 * 1.0)  # rank 2: 2 chunks of 2 B
    assert PRICE(sh, save(0, 1.0), 0, 10.0, 1.0) == 1.0
    sh = shell(owner(coef={"R": 0.0, "S": 0.0, "O": 1.0, "N": 0.0}))
    sh._win[3][0].add(0.0, 99.0)
    assert PRICE(sh, save(0, 1.0), 0, 10.0, 1.0) == pytest.approx(1.0 + 2 * 2.0)
    assert PRICE(sh, save(2, 1.0), 0, 10.0, 1.0) == 1.0


def law_file(tmp_path, **over):
    law = {"a_s_per_byte": {"R": 2.3e-10, "S": 3e-12, "O": 4.6e-12, "N": 2.2e-11}, "numa_of_rank": [0, 0, 1, 1]}
    law.update(over)
    p = tmp_path / "law.json"
    p.write_text(json.dumps(law))
    return str(p)


def test_the_law_and_refusals(clean, tmp_path):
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
    bad = [{"a_s_per_byte": {"R": 1e-10, "S": 0, "O": 0}},
           {"a_s_per_byte": {"R": -1e-10, "S": 0, "O": 0, "N": 0}},
           {"a_s_per_byte": {"R": math.nan, "S": 0, "O": 0, "N": 0}},
           {"a_s_per_byte": {"R": True, "S": 0, "O": 0, "N": 0}},
           {"numa_of_rank": [0, 0, 1]},
           {"numa_of_rank": [0, 0, 1, -1]}]
    for i, b in enumerate(bad):
        d = tmp_path / f"b{i}"
        d.mkdir()
        clean.setenv(mooncake_store.PUT_OWNER, law_file(d, **b))
        with pytest.raises(ValueError, match="COMPASS_STORE_PUT_OWNER law"):
            mooncake_store.put_owner_law(4)


def test_off_is_put_nic_unchanged(clean):
    a, b = shell(None), shell(None)
    del b._put_owner  # a shell built before this switch existed: no attribute at all
    for sh in (a, b):
        sh._pd_live[0] = ((0.0, 99.0),)
        sh._win[0][0].add(5.0, 20.0)
    assert PRICE(a, save(0, 1.5), 0, 10.0, 1.5) == PRICE(b, save(0, 1.5), 0, 10.0, 1.5)
    assert a.counts == b.counts and a.counts["put_nic_puts"] == 1
