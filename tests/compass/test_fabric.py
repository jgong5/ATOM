# SPDX-License-Identifier: MIT
"""The fabric terms (`atom.compass.kv.fabric`): the NIC model's processor
sharing, the Store owner model's windows, the CAL-anchor identities and the
refusals of a run with no topology (#752).

Every number below is either the bench's (the parameter file in the tree) or
arithmetic on it, so a test that fails names a law that moved."""

import copy
import json
import math
import random

import pytest

from atom.compass.clock import LpId, prefill_decode_table
from atom.compass.kv import fabric
from atom.compass.kv.fabric import (
    Fabric,
    FabricRefusal,
    Fluid,
    Model,
    Params,
    Topology,
    owner_of,
)

PARAMS_DOC = json.loads(fabric.PARAMS_FILE.read_text())
PARAMS = Params.from_mapping(PARAMS_DOC)
LINK = 50e9 * 0.164  # g08-gpuwrite-w1: 1.3 ms + B / 8.2 GB/s
LATENCY = 0.0013
STORE = {"chunk_bytes": 422400, "lookup_s": [0.00037, 2.2e-06]}

CAL = {
    "nodes": {"A": {"kind": "pit2-mi355x"}},
    "instances": {
        "P": {"node": "A", "gpus": [4, 5]},
        "D": {"node": "A", "gpus": [0, 1, 2, 3]},
    },
    "write_nic": "matched_rail",
    "store": {
        "model": "dsv41",
        "pools": [{"owners": [{"node": "A", "nic": "rdma6"}], "requesters": ["P"]}],
    },
}
C2R2 = {
    "nodes": {"A": {"kind": "pit2-mi355x"}, "B": {"kind": "pit2-mi355x"}},
    "instances": {
        "P0": {"node": "A", "gpus": [4, 5]},
        "P1": {"node": "B", "gpus": [4, 5]},
        "D0": {"node": "A", "gpus": [0, 1, 2, 3]},
        "D1": {"node": "B", "gpus": [0, 1, 2, 3]},
    },
    "write_nic": "matched_rail",
    "store": {
        "model": "dsv41",
        "pools": [
            {
                "owners": [
                    {"node": "A", "nic": "rdma6"},
                    {"node": "B", "nic": "rdma6"},
                ],
                "requesters": ["P0", "P1"],
            }
        ],
    },
}
TWO_P_ONE_NODE = {
    "nodes": {"A": {"kind": "pit2-mi355x"}},
    "instances": {
        "P0": {"node": "A", "gpus": [0, 1]},
        "P1": {"node": "A", "gpus": [2, 3]},
        "D": {"node": "A", "gpus": [4, 5, 6, 7]},
    },
    "write_nic": "matched_rail",
    "store": {
        "model": "dsv41",
        "pools": [
            {"owners": [{"node": "A", "nic": "rdma6"}], "requesters": ["P0", "P1"]}
        ],
    },
}


def top(doc):
    return Topology.from_mapping(copy.deepcopy(doc))


def params(**store_model):
    doc = copy.deepcopy(PARAMS_DOC)
    doc["store"]["models"]["dsv41"].update(store_model)
    return Params.from_mapping(doc)


def run_writes(model, writes):
    """Each `(arrival, p_lp, p_rank, d_lp, d_rank, bytes)`'s last byte."""
    eng = Fluid(model.rates)
    for k, (a, p, pr, d, dr, b) in enumerate(writes):
        res, solo, tx = model.write_resources(p, pr, d, dr)
        eng.add(k, a, b, res, solo, "w", tx)
    return dict(eng.advance(math.inf))


# -- the link ---------------------------------------------------------------


def test_a_lone_write_on_the_cal_path_is_the_cal_link():
    """The CAL's class keeps the run's link rate: w1's 8.2 GB/s, and with the
    tail its 1.3 ms, whatever else the parameters say."""
    model = Model(top(CAL), PARAMS, LINK)
    res, solo, tx = model.write_resources("engine-P", 0, "engine-D", 2)
    assert solo == LINK
    assert tx == ("A", "rdma2")  # matched rail: the destination's
    assert ("xnuma", "A", "rdma2") in res and ("loop", "A", "rdma2") in res
    done = run_writes(model, [(1.0, "engine-P", 0, "engine-D", 2, 100e6)])
    assert done[0] == pytest.approx(1.0 + 100e6 / LINK, rel=1e-15)
    fab = Fabric(model, answer_writes=True)
    fab.post_write(
        "ch", 1.0, ("k", "engine-P", 0, "engine-D", 2, [(None, 100e6)], LATENCY, 0.0)
    )
    [(ch, (key, at), _)] = fab.advance(math.inf)
    assert (ch, key) == ("ch", "k")
    assert at == pytest.approx(1.0 + LATENCY + 100e6 / LINK, rel=1e-15)


def test_writes_into_one_cal_nic_share_its_cross_numa_cap():
    """Both P ranks writing into D rank 0 meet rdma0's cross-NUMA cap, 12.2
    GB/s, so each moves 6.1 GB/s while both do; the CAL record's m-curve."""
    model = Model(top(CAL), PARAMS, LINK)
    cap = PARAMS.link_caps["cross_numa_nic"]
    b = 61e6
    done = run_writes(
        model,
        [
            (0.0, "engine-P", 0, "engine-D", 0, b),
            (0.0, "engine-P", 1, "engine-D", 0, b),
        ],
    )
    assert done[0] == done[1] == pytest.approx(b / (cap / 2), rel=1e-12)


def test_a_later_write_slows_an_earlier_one_from_its_arrival():
    model = Model(top(CAL), PARAMS, LINK)
    cap = PARAMS.link_caps["cross_numa_nic"]
    b, t1 = 82e6, 0.005
    done = run_writes(
        model,
        [(0.0, "engine-P", 0, "engine-D", 0, b), (t1, "engine-P", 1, "engine-D", 0, b)],
    )
    left = b - LINK * t1
    first = t1 + left / (cap / 2)
    assert done[0] == pytest.approx(first, rel=1e-12)
    # the second moved at cap/2 until the first left, then alone at the link
    moved = (cap / 2) * (first - t1)
    assert done[1] == pytest.approx(first + (b - moved) / LINK, rel=1e-12)


def test_writes_into_different_cal_rails_do_not_contend():
    model = Model(top(CAL), PARAMS, LINK)
    done = run_writes(
        model, [(0.0, "engine-P", 0, "engine-D", r, 82e6) for r in range(4)]
    )
    assert all(done[r] == pytest.approx(82e6 / LINK, rel=1e-15) for r in range(4))


def test_the_tightest_share_wins_qp_pair_engine_and_gpu():
    """Own-NIC writes (M3.1's rule): one prefill GPU's four writes to one D rank
    meet its queue pair (16.7/4), tighter than its NIC's TX (34.2/4)."""
    own = copy.deepcopy(C2R2)
    own["write_nic"] = "own_nic"
    model = Model(top(own), PARAMS, LINK)
    res, solo, tx = model.write_resources("engine-P0", 0, "engine-D1", 0)
    assert solo == pytest.approx(LINK * PARAMS.solo_ratio["own_nic"])
    assert tx == ("A", "rdma4") and ("loop", "A", "rdma4") not in res
    assert not any(r[0] == "xnuma" for r in res)
    eng = Fluid(model.rates)
    for k in range(4):
        eng.add(k, 0.0, 1e9, res, solo, "w", tx)
    eng.advance(0.0)
    assert len(eng.active) == 4
    assert all(
        f.rate == pytest.approx(PARAMS.link_caps["qp_pair"] / 4)
        for f in eng.active.values()
    )


def test_the_path_classes_follow_the_numa_map():
    t = top(TWO_P_ONE_NODE)
    # P0 rank 0 on GPU 0 (NUMA 0) into D rank 0 on GPU 4: rail rdma4, NUMA 1
    assert t.write_path("P0", 0, "D", 0)[3] == "cross_numa"
    # P0 rank 1 on GPU 1 into D rank 1 on GPU 5: rail rdma5, NUMA 1
    assert t.write_path("P0", 1, "D", 1)[3] == "cross_numa"
    same = copy.deepcopy(TWO_P_ONE_NODE)
    same["instances"]["D"]["gpus"] = [0, 1, 2, 3]
    same["instances"]["P0"]["gpus"] = [4, 5]
    same["instances"]["P1"]["gpus"] = [6, 7]
    assert top(same).write_path("P0", 0, "D", 1)[3] == "cross_numa"
    assert top(same).write_path("P1", 0, "D", 0)[3] == "cross_numa"
    own = copy.deepcopy(C2R2)
    own["write_nic"] = "own_nic"
    assert top(own).write_path("P0", 0, "D1", 3)[3] == "own_nic"


def test_two_engines_fed_alike_agree_bit_for_bit_however_advanced():
    """The replica rule: state moves only at arrivals and last bytes, so
    prefill's engine and LP fabric agree exactly on a write both move."""
    model = Model(top(C2R2), PARAMS, LINK)
    rng = random.Random(7)
    writes = []
    for k in range(200):
        p, d = rng.choice(["engine-P0", "engine-P1"]), rng.choice(
            ["engine-D0", "engine-D1"]
        )
        writes.append(
            (
                rng.uniform(0, 1),
                p,
                rng.randrange(2),
                d,
                rng.randrange(4),
                rng.uniform(1e6, 2e8),
            )
        )
    one = Fluid(model.rates)
    two = Fluid(model.rates)
    for k, w in enumerate(writes):
        res, solo, tx = model.write_resources(*w[1:5])
        one.add(k, w[0], w[5], res, solo, "w", tx)
    out_one = dict(one.advance(math.inf))
    order = sorted(range(len(writes)), key=lambda k: writes[k][0])
    out_two = {}
    for k in order:  # added as each arrives, advanced to each arrival
        w = writes[k]
        out_two.update(two.advance(w[0]))
        res, solo, tx = model.write_resources(*w[1:5])
        two.add(k, w[0], w[5], res, solo, "w", tx)
    out_two.update(two.advance(math.inf))
    assert out_one == out_two


def test_a_flow_added_behind_the_engine_is_refused():
    """Behind its last event a flow could have slowed one already returned;
    between events nothing has moved, so it may still be added there."""
    eng = Fluid(Model(top(CAL), PARAMS, LINK).rates)
    eng.add(0, 1.0, 0.4, (), 1.0)  # its last byte at 1.4
    assert eng.advance(1.5) == [(0, 1.4)]
    with pytest.raises(ValueError, match="before the engine"):
        eng.add(1, 1.2, 1.0, (), 1.0)
    eng.add(2, 1.45, 1.0, (), 1.0)


def test_a_write_of_no_bytes_is_done_at_its_arrival_plus_its_tail():
    fab = Fabric(Model(top(CAL), PARAMS, LINK), answer_writes=True)
    fab.post_write(
        "ch", 2.0, ("k", "engine-P", 0, "engine-D", 0, [(None, 0)], LATENCY, 0.5)
    )
    [(_, (_, at), _)] = fab.advance(math.inf)
    assert at == 2.0 + LATENCY  # the setup waits for the first write that moves bytes


def test_a_pipelined_write_is_done_with_its_slowest_stage():
    own = copy.deepcopy(C2R2)
    own["write_nic"] = "own_nic"
    own["instances"]["P0"]["gpus"] = [4, 5, 6, 7]
    fab = Fabric(Model(top(own), PARAMS, LINK), answer_writes=True)
    stages = [(0, 10e6), (1, 20e6), (2, 30e6), (3, 40e6)]
    fab.post_write(
        "ch", 0.0, ("k", "engine-P0-pp0", 0, "engine-D0", 1, stages, LATENCY, 0.0)
    )
    [(_, (_, at), _)] = fab.advance(math.inf)
    solo = LINK * PARAMS.solo_ratio["own_nic"]
    # four stages land on D rank 1's NIC: its RX share (44.6 / 4) holds them
    # until the first leaves, then each moves alone at its own NIC's rate
    first = 10e6 / (PARAMS.link_caps["nic_rx"] / 4)
    assert at == pytest.approx(first + 30e6 / solo + LATENCY, rel=1e-12)


# -- the Store ---------------------------------------------------------------


def store_model(doc, k=None):
    p = PARAMS if k is None else params(cal_scale=k)
    return Model(top(doc), p, LINK, STORE, "dsv41")


def test_the_bench_closed_loop_reproduces_at_scale_one():
    """chunk time = S cb / min(sum owners, sum pairs), the bench's check: 8
    requesters x 4 loaders on one owner (c_o1r_n8 0.317 ms) and 12 x 4 on
    four (c_o4_n12 0.120 ms), the windows' transfer part at cal_scale 1."""
    for doc_owners, n_req, measured in ((1, 8, 0.317e-3), (4, 12, 0.120e-3)):
        doc = {
            "nodes": {f"N{i}": {"kind": "pit2-mi355x"} for i in range(n_req)},
            "instances": {
                f"P{i}": {"node": f"N{i}", "gpus": [4]} for i in range(n_req)
            },
            "write_nic": "matched_rail",
            "store": {
                "model": "dsv41",
                "pools": [
                    {
                        "owners": [
                            {"node": "N0", "nic": f"rdma{6 if o < 1 else o}"}
                            for o in range(doc_owners)
                        ],
                        "requesters": [f"P{i}" for i in range(n_req)],
                    }
                ],
            },
        }
        model = store_model(doc, k=1.0)
        fab = Fabric(model, answer_writes=False)
        m = 400
        for i in range(n_req):
            for lane in range(4):
                fab.post_get(
                    "ch",
                    0.0,
                    ((i, lane), f"engine-P{i}", 0, [m // doc_owners] * doc_owners),
                )
        out = fab.advance(math.inf)
        transfer = [w - model.window["fixed"] for _, (_, w, _), _ in out]
        per_chunk = max(transfer) / m
        assert per_chunk == pytest.approx(measured, rel=0.03)


def test_one_p_on_one_owner_moves_nothing_cal_anchor_identity():
    """The CAL: one P instance, one owner off the P->D NICs. Every window's
    W equals its W_cf bit for bit, so no load moves, under any overlap."""
    t = top(CAL)
    assert t.store_engaged() == (
        False,
        "every pool is one owner serving one P instance off the P->D NICs",
    )
    fab = Fabric(store_model(CAL), answer_writes=False)
    rng = random.Random(3)
    for k in range(300):
        fab.post_get(
            "ch",
            0.0 + k * 1e-4 * rng.random(),
            (k, "engine-P", rng.randrange(2), [rng.randrange(1, 60)]),
        )
    out = fab.advance(math.inf)
    assert len(out) == 300 and all(w == w_cf for _, (_, w, w_cf), _ in out)


def test_another_instance_on_the_owner_slows_a_window():
    """2P1D on one node: P1's windows on the one owner slow P0's; W - W_cf > 0."""
    fab = Fabric(store_model(TWO_P_ONE_NODE), answer_writes=False)
    for lane in range(4):
        for r in range(2):
            fab.post_get("ch", 0.0, (("a", lane, r), "engine-P0", r, [60]))
            fab.post_get("ch", 0.0, (("b", lane, r), "engine-P1", r, [60]))
    out = {key: (w, w_cf) for _, (key, w, w_cf), _ in fab.advance(math.inf)}
    w, w_cf = out[("a", 0, 0)]
    assert w > w_cf * 1.5


def test_two_owners_for_one_p_can_speed_it_up():
    one_p = copy.deepcopy(C2R2)
    one_p["store"]["pools"][0]["requesters"] = ["P0", "P1"]
    fab = Fabric(store_model(one_p), answer_writes=False)
    for lane in range(4):
        for r in range(2):
            fab.post_get("ch", 0.0, ((lane, r), "engine-P0", r, [30, 30]))
    out = [(w, w_cf) for _, (_, w, w_cf), _ in fab.advance(math.inf)]
    assert all(w < w_cf for w, w_cf in out)  # P1 idle: two owners, half the load each


def test_egress_on_the_owner_nic_leaves_mixed_tx_less_the_egress():
    """2P1D: writes into D's GPU 6 leave by rdma6, the owner's NIC. The
    owner's get capacity is mixed_tx - egress (bench j_comb / j_ovl)."""
    model = store_model(TWO_P_ONE_NODE)
    k, nic = model.window["k"], ("A", "rdma6")
    assert model._owner_cap(nic, {}) == pytest.approx(PARAMS.owner_tx / k)
    assert model._owner_cap(nic, {nic: 10e9}) == pytest.approx(
        (PARAMS.mixed_tx - 10e9) / k
    )
    assert model._owner_cap(nic, {nic: 1e12}) == pytest.approx(
        fabric.OWNER_FLOOR * PARAMS.owner_tx / k
    )
    assert model._owner_cap(("cf",), {nic: 10e9}) == pytest.approx(PARAMS.owner_tx / k)
    assert top(TWO_P_ONE_NODE).store_engaged()[0]


def test_a_write_out_of_the_owner_nic_slows_a_saturated_window():
    model = store_model(TWO_P_ONE_NODE)
    alone = Fabric(model, answer_writes=False)
    mixed = Fabric(model, answer_writes=True)
    for fab in (alone, mixed):
        for i in range(16):
            fab.post_get("ch", 0.0, (i, f"engine-P{i % 2}", i // 8 % 2, [100]))
    for r in range(2):  # P0 into D rank 2 (GPU 6): out of A rdma6
        mixed.post_write(
            "kv",
            0.0,
            (("w", r), "engine-P0", r, "engine-D", 2, [(None, 500e6)], LATENCY, 0.0),
        )
    w_alone = max(w for _, (_, w, _), _ in alone.advance(math.inf))
    w_mixed = max(p[1] for _, p, _ in mixed.advance(math.inf) if len(p) == 3)
    assert w_mixed > w_alone * 1.1


def test_fixed_egress_counts_as_its_own_rate():
    """With the NIC model off decode posts its links' byte intervals, which
    move at their own rate and count against the owner."""
    model = store_model(TWO_P_ONE_NODE)
    fab = Fabric(model, answer_writes=False)
    fab.post_egress(0.0, ("e", "engine-P0", 0, "engine-D", 2, 0.0, 0.1, 1e9))
    fab.engine.advance(0.05)
    [flow] = fab.engine.active.values()
    assert flow.rate == pytest.approx(1e10) and flow.tx == ("A", "rdma6")


def m31_window(egress, requesters):
    """The bench's M3.1 rec4x pool (M4_0, pools_m31.json): four owners, two on
    each node's stage-0 NIC, `requesters` stage-0 requesters (one a node), two
    loaders each, 101-chunk windows of 2654208 B; `egress` GB/s of P->D writes
    leaving by each stage NIC. The windows' longest time."""
    doc = {
        "nodes": {"A": {"kind": "pit2-mi355x"}, "B": {"kind": "pit2-mi355x"}},
        "instances": {
            "P0": {"node": "A", "gpus": [1]},
            "P1": {"node": "B", "gpus": [1]},
            "D0": {"node": "A", "gpus": [4]},
            "D1": {"node": "B", "gpus": [4]},
        },
        "write_nic": "own_nic",
        "store": {
            "model": "m31",
            "pools": [
                {
                    "owners": [
                        {"node": n, "nic": "rdma1"} for n in ("A", "A", "B", "B")
                    ],
                    "requesters": ["P0", "P1"],
                }
            ],
        },
    }
    model = Model(top(doc), PARAMS, LINK, {"chunk_bytes": 2654208}, "m31")
    fab = Fabric(model, answer_writes=False)
    for node, inst in (("A", "P0"), ("B", "P1"))[: max(requesters, 1)]:
        if egress:
            post = (
                ("e", node),
                f"engine-{inst}",
                0,
                f"engine-D{inst[1]}",
                0,
                0.0,
                10.0,
                egress * 1e9 * 10.0,
            )
            fab.post_egress(0.0, post)
    for lane in range(2):
        for i in range(requesters):
            fab.post_get("ch", 0.0, ((lane, i), f"engine-P{i}", 0, [25, 25, 26, 25]))
    return max(w for _, (_, w, _), _ in fab.advance(math.inf))


def test_m31_item_50_slope_comes_out_of_the_owner_share():
    """M3.1's STORE_GET_PD: the bench's x2 (2 requesters a pool) shows +6.6
    %/GB/s of stage-NIC egress (item 50 on CAL lb +7.3 %/GB/s), x1 +1.6. The
    owner share alone gives most of it: egress takes mixed_tx's TX from the
    owners on the stage NIC. Compared on the windows' transfer (the bench's
    loaders overlap one's fixed part with the other's bytes; these start
    together): x2 0/5/10/14 GB/s bench ratios 1/1.22/1.55/1.93, here
    1/1.29/1.52/1.78; x1 is held by the requester's RX share, so egress
    barely moves it (bench +1.6 %/GB/s, here 0)."""
    fixed = 3.09e-3
    base = m31_window(0, 2) - fixed
    ratios = [(m31_window(e, 2) - fixed) / base for e in (5, 10, 14)]
    assert ratios == pytest.approx([1.29, 1.52, 1.78], abs=0.02)
    slope = (ratios[-1] - 1) / 14
    assert 0.05 < slope < 0.07, (ratios, slope)
    one = m31_window(0, 1) - fixed
    assert (m31_window(10, 1) - fixed) / one < 1.02
    # the bench's own no-egress chunk time: 0.1209 ms a chunk, 101 chunks
    assert base / 101 == pytest.approx(0.1209e-3, rel=0.08)


def test_owner_choice_is_uniform_and_fixed_by_the_key():
    keys = [f"ns/0/1/{i:064x}" for i in range(20000)]
    counts = [0, 0, 0]
    for k in keys:
        counts[owner_of(k, 3)] += 1
    assert all(abs(c - 20000 / 3) < 400 for c in counts)
    assert [owner_of(k, 3) for k in keys[:50]] == [owner_of(k, 3) for k in keys[:50]]
    assert owner_of("x", 1) == 0


# -- topology, entry, refusals ------------------------------------------------


def test_switch_on_with_no_topology_is_refused():
    with pytest.raises(FabricRefusal, match="COMPASS_TOPOLOGY"):
        fabric.build_entry({"COMPASS_NIC_MODEL": "1"})
    with pytest.raises(FabricRefusal, match="COMPASS_TOPOLOGY"):
        fabric.build_entry({"COMPASS_STORE_OWNER_MODEL": "1"})
    assert fabric.build_entry({}) is None
    assert fabric.build_entry({"COMPASS_NIC_MODEL": "0"}) is None
    with pytest.raises(FabricRefusal, match="set it to 1"):
        fabric.build_entry({"COMPASS_NIC_MODEL": "yes"})


def test_build_entry_freezes_the_switches_topology_and_params(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(CAL))
    entry = fabric.build_entry(
        {"COMPASS_NIC_MODEL": "1", "COMPASS_TOPOLOGY": str(path)}
    )
    assert entry["nic_model"] and not entry["store_owner_model"]
    assert (
        entry["topology"] == CAL and entry["params"]["name"] == "pit2-mi355x-fabric-b12"
    )


@pytest.mark.parametrize(
    "edit, why",
    [
        (lambda d: d.pop("nodes"), "states no nodes"),
        (lambda d: d.update(write_nic="any"), "write_nic"),
        (lambda d: d["instances"]["P"].update(gpus=[4, 9]), "no GPU"),
        (lambda d: d["instances"]["P"].update(node="Z"), "unknown node"),
        (lambda d: d["store"]["pools"][0]["owners"][0].update(nic="rdma9"), "no NIC"),
        (
            lambda d: d["store"]["pools"][0].update(requesters=["Q"]),
            "unknown requester",
        ),
        (lambda d: d["nodes"]["A"].update(kind="mi999"), "unknown kind"),
    ],
)
def test_a_malformed_topology_is_refused_by_name(edit, why):
    doc = copy.deepcopy(CAL)
    edit(doc)
    with pytest.raises(FabricRefusal, match=why):
        Topology.from_mapping(doc)


def test_a_topology_that_misses_an_engine_of_the_run_is_refused():
    t = top(CAL)
    with pytest.raises(FabricRefusal, match="places no instance P1"):
        t.check_run(["P", "P1"], ["D"], {"P": 2, "P1": 2, "D": 4})
    with pytest.raises(FabricRefusal, match="runs 4 ranks"):
        t.check_run(["P"], ["D"], {"P": 4, "D": 4})


def test_the_store_switch_engages_off_the_cal_layout_only():
    assert not top(CAL).store_engaged()[0]
    assert top(C2R2).store_engaged() == (True, "pool 0 has 2 owners")
    assert top(TWO_P_ONE_NODE).store_engaged()[0]


def run_file(doc, nic, store, instances=(1, 1)):
    run = {
        "router_s": 0.0015,
        "router_in_s": 9e-6,
        "kv_write_req_s": 0.000106,
        "mooncake_store": STORE,
        "fabric": {
            "nic_model": nic,
            "store_owner_model": store,
            "topology": doc,
            "params": PARAMS_DOC,
        },
    }
    return run


def table_for(prefill=1, decode=1):
    return prefill_decode_table(
        admission_s=0.0005,
        ipc_s=1e-5,
        stream_s=1e-5,
        router_s=0.0015,
        kv_write_req_s=0.000106,
        dp=(2, 4),
        router_in_s=9e-6 if max(prefill, decode) > 1 else None,
        prefill=prefill,
        decode=decode,
    )


def test_the_store_switch_alone_on_the_cal_adds_no_lp():
    """The CAL-anchor identity of the run itself: no LP, no channel, so the
    run's table and every step stay as they were."""
    entry = fabric.check_entry(run_file(CAL, False, True))
    assert not entry.lp
    table = table_for()
    before = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    fabric.add_fabric(table, entry, 2, 4, 0.000106)
    after = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    assert before == after and LpId("fabric") not in set(table.registry.ids())


def test_the_nic_model_adds_each_decode_ranks_post_and_answer():
    entry = fabric.check_entry(run_file(CAL, True, False))
    table = table_for()
    fabric.add_fabric(table, entry, 2, 4, 0.000106)
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    for r in range(4):
        assert (
            f"engine-D->fabric:kv#dp{r}" in names
            and f"fabric->engine-D:kv#dp{r}" in names
        )
        assert table.lookahead(f"fabric->engine-D:kv#dp{r}") == 0.000106
        assert table.quiet(f"fabric->engine-D:kv#dp{r}")
        assert not table.quiet(f"engine-D->fabric:kv#dp{r}")
    assert not any(":get#" in n for n in names)


def test_the_store_model_on_2p2d_adds_gets_and_decode_egress():
    entry = fabric.check_entry(run_file(C2R2, False, True))
    assert entry.lp and entry.posts_egress and entry.gets
    table = table_for(2, 2)
    fabric.add_fabric(table, entry, 2, 4, 0.000106)
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    for p in ("P0", "P1"):
        for r in range(2):
            assert (
                f"engine-{p}->fabric:get#dp{r}" in names
                and f"fabric->engine-{p}:get#dp{r}" in names
            )
    assert (
        "engine-D1->fabric:kv#dp3" in names and "fabric->engine-D1:kv#dp3" not in names
    )
    assert table.lookahead("engine-P0->fabric:get#dp0") == pytest.approx(0.00037 / 2)
    assert table.quiet("fabric->engine-P1:get#dp1")


def test_a_run_whose_engines_the_topology_misses_is_refused():
    entry = fabric.check_entry(run_file(CAL, True, False))
    with pytest.raises(FabricRefusal, match="places no instance P0"):
        fabric.add_fabric(table_for(2, 2), entry, 2, 4, 0.000106)


def test_an_entry_with_no_topology_or_no_store_is_refused():
    run = run_file(CAL, True, False)
    del run["fabric"]["topology"]
    with pytest.raises(FabricRefusal, match="no topology"):
        fabric.check_entry(run)
    run = run_file(CAL, False, True)
    del run["mooncake_store"]
    with pytest.raises(FabricRefusal, match="no Mooncake Store"):
        fabric.check_entry(run)
    run = run_file({k: v for k, v in CAL.items() if k != "store"}, False, True)
    with pytest.raises(FabricRefusal, match="no Store owners"):
        fabric.check_entry(run)


def test_a_store_model_benched_at_another_chunk_is_refused():
    with pytest.raises(FabricRefusal, match="422400 B chunks"):
        Model(top(CAL), PARAMS, LINK, {"chunk_bytes": 1000}, "dsv41")
    with pytest.raises(FabricRefusal, match="no Store model"):
        Model(top(CAL), PARAMS, LINK, STORE, "kimi")


def test_the_pair_cap_follows_the_bench_points():
    assert PARAMS.pair_cap(1) == 21.3e9 and PARAMS.pair_cap(4) == 30.6e9
    assert PARAMS.pair_cap(3) == pytest.approx((28.0e9 + 30.6e9) / 2)
    assert PARAMS.pair_cap(20) == 30.7e9


def test_the_parameter_file_states_a_source_for_each_value():
    link = PARAMS_DOC["link"]
    for k in [*link["solo_ratio"], *link["caps_bytes_per_s"]]:
        assert any(k in s for s in link["sources"]), k
    assert PARAMS.link_caps["cross_numa_nic"] == 12.2e9


def test_the_store_force_flag_runs_the_lp_path_on_the_cal_for_an_identity_check(
    tmp_path,
):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(CAL))
    env = {"COMPASS_STORE_OWNER_MODEL": "1", "COMPASS_TOPOLOGY": str(path)}
    assert "store_force" not in fabric.build_entry(env)
    forced = fabric.build_entry({**env, "COMPASS_STORE_OWNER_MODEL_FORCE": "1"})
    assert forced["store_force"] is True
    run = run_file(CAL, False, True)
    run["fabric"]["store_force"] = True
    entry = fabric.check_entry(run)
    assert entry.lp and entry.gets and entry.store_why.startswith("forced")
    table = table_for()
    fabric.add_fabric(table, entry, 2, 4, 0.000106)
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    assert "engine-P->fabric:get#dp1" in names and "engine-D->fabric:kv#dp0" in names


def test_two_ranks_windows_numbered_alike_stay_apart():
    """Each P rank numbers its own windows; LP fabric keys them by requester
    (the c64 forced-Store run's first failure), and refuses a true duplicate."""
    fab = Fabric(store_model(TWO_P_ONE_NODE), answer_writes=False)
    for p, r in (("engine-P0", 0), ("engine-P0", 1), ("engine-P1", 0)):
        fab.post_get("ch", 0.0, (0, p, r, [10]))
    assert sorted(key for _, (key, _, _), _ in fab.advance(math.inf)) == [0, 0, 0]
    fab.post_get("ch", 1.0, (5, "engine-P0", 0, [10]))
    with pytest.raises(FabricRefusal, match="twice"):
        fab.post_get("ch", 1.0, (5, "engine-P0", 0, [10]))
    eng = Fluid(Model(top(CAL), PARAMS, LINK).rates)
    eng.add("k", 0.0, 1.0, (), 1.0)
    with pytest.raises(ValueError, match="already in the engine"):
        eng.add("k", 0.0, 1.0, (), 1.0)


# -- the c512 recipe layout (two nodes, matched rails, owner on rail 7) -------

#: ROCm/ATOM recipes/DeepSeek-V4.1-Flash-PD.md, c512: P DEP4 on GPUs 0-3 of
#: one node with the Store owner on its NIC rdma7, D DEP8 on GPUs 0-7 of
#: another, ATOM_MOONCAKE_MATCHED_RAILS=auto; each P rank's Store client on its
#: GPU's own NIC (`requester_rdma_device`).
C512 = {
    "nodes": {"P": {"kind": "pit2-mi355x"}, "D": {"kind": "pit2-mi355x"}},
    "instances": {
        "P": {"node": "P", "gpus": [0, 1, 2, 3]},
        "D": {"node": "D", "gpus": [0, 1, 2, 3, 4, 5, 6, 7]},
    },
    "write_nic": "matched_rail",
    "store": {
        "model": "dsv41",
        "pools": [{"owners": [{"node": "P", "nic": "rdma7"}], "requesters": ["P"]}],
    },
}


def test_c512_a_write_into_d_rank_j_takes_rail_j_on_both_nodes():
    """Matched rails: P rank i writes into D rank j out of the P node's rdma<j>
    into the D node's rdma<j>; P's GPUs 0-3 sit on NUMA 0, so rails 0-3 are its
    own or a same-NUMA NIC and rails 4-7 are reached across NUMA."""
    t = top(C512)
    for i in range(4):
        for j in range(8):
            src, tx, rx, cls = t.write_path("P", i, "D", j)
            assert (src, tx, rx) == (
                ("P", str(i)),
                ("P", f"rdma{j}"),
                ("D", f"rdma{j}"),
            )
            want = "own_nic" if i == j else "same_numa" if j < 4 else "cross_numa"
            assert cls == want, (i, j)
    assert [t.requester("P", r) for r in range(4)] == [
        ("P", f"rdma{r}") for r in range(4)
    ]


@pytest.mark.parametrize("rail", range(8))
def test_c512_rails_0_3_carry_nic_tx_and_rails_4_7_their_cross_numa_cap(rail):
    """Every P rank writing into one D rank at once: rail 0-3 moves the bench's
    NIC TX cap (fi_xm_8 34.2 GB/s), rail 4-7 its cross-NUMA cap (calrep_s4 12.2
    GB/s); alone, each write moves at its path class's solo rate."""
    model = Model(top(C512), PARAMS, LINK)
    done = run_writes(
        model, [(0.0, "engine-P", i, "engine-D", rail, 1e9) for i in range(4)]
    )
    agg = 4e9 / max(done.values())
    cap = PARAMS.link_caps["nic_tx" if rail < 4 else "cross_numa_nic"]
    assert agg == pytest.approx(cap)
    [solo] = run_writes(model, [(0.0, "engine-P", 0, "engine-D", rail, 1e9)]).values()
    cls = "own_nic" if rail == 0 else "same_numa" if rail < 4 else "cross_numa"
    assert 1e9 / solo == pytest.approx(LINK * PARAMS.solo_ratio[cls])


def test_c512_the_owner_on_rail_7_shares_it_with_the_writes_into_d_rank_7():
    """The owner's NIC rdma7 is also rail 7, so the Store model engages; writes
    into D rank 7 leave its gets mixed_tx less their egress, writes into D rank
    6 (rail 6) leave them alone. One P instance: W_cf is the windows alone."""
    assert top(C512).store_engaged() == (
        True,
        "pool 0's owner NIC ('P', 'rdma7') carries P->D egress",
    )
    model = store_model(C512)

    def windows(d_rank):
        fab = Fabric(model, answer_writes=True)
        for r in range(4):  # one load worker a rank (OFFLOAD_LOAD_WORKERS=1)
            fab.post_get("ch", 0.0, (("g", r), "engine-P", r, [600]))
        if d_rank is not None:
            for r in range(4):
                w = (
                    ("w", r),
                    "engine-P",
                    r,
                    "engine-D",
                    d_rank,
                    [(None, 4e9)],
                    LATENCY,
                    0.0,
                )
                fab.post_write("kv", 0.0, w)
        out = {}
        for _, payload, _ in fab.advance(math.inf):
            if len(payload) == 3:  # a window's (key, W, W_cf); a write's is (key, done)
                key, w, w_cf = payload
                out[key] = (w, w_cf)
        return out

    alone, rail6, rail7 = windows(None), windows(6), windows(7)
    for r in range(4):
        w, w_cf = alone[("g", r)]
        assert w == pytest.approx(w_cf)
        assert rail6[("g", r)] == pytest.approx(alone[("g", r)])
        assert rail7[("g", r)][0] > 1.5 * w
        assert rail7[("g", r)][1] == pytest.approx(w_cf)
