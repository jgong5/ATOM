# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_PUT_NIC=1`` (#3720 L6, PUTNIC_SEL_RULE.2 arm B), under ``COMPASS_STORE_GET_NIC=1`` (and so
``COMPASS_KV_CALL_NIC_PS=1`` + ``COMPASS_KV_CALL_NIC_STORE=1``): the Store's head prices each save step's put on the
fluid of its stage NIC, a put alone at the run's own per-chunk put exactly. Unset, the step's own put."""

import random
from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, mooncake_store, transfer
from atom.compass.kv.stage_stream import Copy, StageTimeline, StreamCopies
from atom.compass.kv.transfer import GetNicLaw, PSLaw, Wire, spans_average, spans_average_local

# C 6 B/s, pg 1.5, pp 0.5 (pp C = 3 B/s); chunks of 2 B (stage 0) / 1 B (stage 1)
PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)
LAW = GetNicLaw(store_get_solo_bytes_per_s=(5.0, 4.0), store_get_chunk_bytes=(2.0, 1.0))
PRICE = mooncake_store.StoreShell._put_price


@pytest.fixture
def clean(monkeypatch):
    for env in (transfer.PUT_NIC, transfer.GET_NIC, transfer.CALL_NIC_PS, connector.CALL_NIC_STORE):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(connector, "pd_state", lambda: None)
    return monkeypatch


def shell(pk=None, fixed=0.25, per_chunk=0.5, law=LAW, ps=PS, world=2):
    return SimpleNamespace(_get_nic=(law, ps), _per_stage=1, _pk=pk, _stage=object(),
                           _stage_terms={"save": [(fixed, 0.1, 0.01, per_chunk)] * world},
                           _pd_done=[Wire() for _ in range(2)], _pd_live=[(), ()],
                           _win=[(Wire(), Wire()) for _ in range(world)],
                           counts={"put_nic_puts": 0, "put_nic_slowed": 0, "put_nic_extra_s": 0.0})


def save(rank, post, last=False):
    """a save copy priced at its step 0 (with `last`, the copy's last step: its post carries the fixed term)"""
    return SimpleNamespace(rank=rank, steps=[(0.1, 0.01, post)] + ([] if last else [(0.1, None, 0.0)]))


def test_a_lone_put_is_its_floor_exactly(clean):
    sh = shell()  # stage 0: Rf = 2 B / 0.5 s = 4 B/s; alone pp C / pp = 6 >= 4
    assert PRICE(sh, save(0, 0.5 * 3), 0, 10.0, 0.5 * 3) == 0.5 * 3
    assert PRICE(sh, save(0, 0.5 * 2 + 0.25, last=True), 0, 10.0, 0.5 * 2 + 0.25) == 0.5 * 2 + 0.25  # + the fixed term, as it was
    sh = shell(pk={"put_chunk": [0.4, 0.4]})  # SAVE_PERKERNEL's per-chunk put is the floor
    assert PRICE(sh, save(0, 1.2), 0, 10.0, 1.2) == 1.2
    # the run's numbers: rank 0's SAVEPX floor, its chunk of 2654208 B, C 30 GB/s, pg 1.5, pp 0.5
    real = PSLaw(call_ps_c0_s=2.037e-4, call_ps_solo_bytes_per_s=20.349e9, call_ps_nic_bytes_per_s=30e9, call_ps_get_weight=1.5,
                 call_ps_put_weight=0.5, call_ps_issue_hold_s=1.5e-4)
    floor = 0.00015570000000000002
    big = GetNicLaw(store_get_solo_bytes_per_s=(20.255e9,), store_get_chunk_bytes=(2654208.0,))
    sh = shell(pk={"put_chunk": [floor]}, law=big, ps=real, world=1)
    for n in (1, 3, 25, 101):
        assert PRICE(sh, save(0, floor * n), 0, 50.0, floor * n) == floor * n
    assert sh.counts == {"put_nic_puts": 4, "put_nic_slowed": 0, "put_nic_extra_s": 0.0}


def test_the_put_priced_on_its_stage_s_nic(clean):
    sh = shell()
    # rank 0, stage 0, 3 chunks (1.5 s at its floor, before t = 10: [8.5, 10]); one call on the wire throughout:
    # W = 1 + pp = 1.5 -> 3 / 1.5 = 2 B/s < Rf 4: 6 B in 3 s
    clean.setattr(connector, "pd_state", lambda: (Wire(), [(0.0, 99.0)]))
    assert PRICE(sh, save(0, 1.5), 0, 10.0, 1.5) == pytest.approx(3.0)
    assert PRICE(sh, save(0, 1.5 + 0.25, last=True), 0, 10.0, 1.5 + 0.25) == pytest.approx(3.0 + 0.25)  # last step: + fixed
    # a get of the rank over all of it, another put over half of it: W = 1 + 1.5 + 0.5 (0.5 + 1) = 3.25
    sh._win[0][0].add(5.0, 20.0)
    sh._win[0][1].add(9.25, 30.0)
    assert PRICE(sh, save(0, 1.5), 0, 10.0, 1.5) == pytest.approx(6.0 / (3.0 / 3.25))
    # rank 1, stage 1 (1 B chunks, SAVE_PERKERNEL floor 0.25: Rf 4 B/s), its note's call on the wire: 2 B/s
    sh = shell(pk={"put_chunk": [0.5, 0.25]})
    sh._pd_live[1] = ((0.0, 99.0),)
    assert PRICE(sh, save(1, 0.5), 0, 10.0, 0.5) == pytest.approx(1.0)
    # ended calls count over the lone duration only: one over half of [9.5, 10] -> W = 0.5 + 0.5 -> 3 B/s
    sh._pd_live[1] = ()
    sh._pd_done[1].add(9.75, 10.5)
    sh._pd_done[1].add(1.0, 2.0)
    assert PRICE(sh, save(1, 0.5), 0, 10.0, 0.5) == pytest.approx(2.0 / 3.0)
    assert sh.counts["put_nic_slowed"] == 2 and sh.counts["put_nic_extra_s"] == pytest.approx(0.5 + 2.0 / 3.0 - 0.5)


def test_spans_average_local_is_spans_average():
    rng = random.Random(3720)
    done = Wire()
    for _ in range(400):
        s = rng.uniform(0.0, 100.0)
        done.add(s, s + rng.expovariate(2.0))
    live = [(rng.uniform(90.0, 100.0), rng.uniform(100.0, 110.0)) for _ in range(3)]
    for _ in range(500):
        a = rng.uniform(-5.0, 110.0)
        b = a + rng.choice([0.0, 1e-4, 0.01, 0.5, 7.0])
        for lv in ((), live):
            assert spans_average_local(done, lv, a, b) == pytest.approx(spans_average(done, lv, a, b), rel=1e-12, abs=1e-12)


def test_the_refusals(clean):
    assert mooncake_store.put_nic_check(SimpleNamespace()) is False  # unset: nothing read
    clean.setenv(transfer.PUT_NIC, "1")
    for sh in (SimpleNamespace(), SimpleNamespace(_get_nic=None, _stage=object()), SimpleNamespace(_get_nic=(LAW, PS), _stage=None)):
        with pytest.raises(ValueError, match="COMPASS_STORE_PUT_NIC=1 prices the puts as COMPASS_STORE_GET_NIC=1"):
            mooncake_store.put_nic_check(sh)
    assert mooncake_store.put_nic_check(shell()) is True
    clean.setenv(transfer.PUT_NIC, "0")
    assert mooncake_store.put_nic_check(SimpleNamespace()) is False


@pytest.mark.parametrize("holds", [False, True])
def test_the_stream_takes_the_put_price(holds):
    def run(price):
        seen = []
        sc = StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0}, holds=holds)
        sc.put_price = price
        sc.on_window = lambda k, kind, s, e: seen.append((kind, round(s, 9), round(e, 9)))
        c = Copy(0, "save", "s", 1.0, [(0.2, 0.01, 0.3), (0.0, None, 0.05)], 8)
        sc.queue(c)
        sc.advance(100.0)
        return seen, round(c.end, 9), c.steps

    asked = []
    seen, end, steps = run(lambda c, i, t, post: asked.append((i, round(t, 9), post)) or post * 2)
    assert asked == [(0, 1.21, 0.3)] and seen == [("put", 1.21, 1.81)] and end == 1.86 and steps[0] == (0.2, 0.01, 0.6)
    assert run(None) == ([("put", 1.21, 1.51)], 1.56, [(0.2, 0.01, 0.3), (0.0, None, 0.05)])  # unset: the step's own
