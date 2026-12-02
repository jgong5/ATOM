# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's P/D early handoff (#3773 + #3976) through LP fabric's NIC model, on
the DeepSeek-V4.1-Flash P/D recipe's c512 layout: P DEP4 on GPUs 0-3 of one
node with the Store owner on its rdma7, D DEP8 on another, matched rails.

Prefill's NIC writes each chunk once decode's write request has reached
prefill and the forward that computed it has returned, so LP fabric starts
each chunk's flow at the later of decode's write request and prefill's
publication, the message it is taking, on the rail its decode rank names.
"""

import itertools
import math

import pytest
from test_fabric import (
    C2R2,
    C512,
    LATENCY,
    LINK,
    PARAMS,
    run_file,
    store_model,
    table_for,
    top,
)
from test_kv_early_handoff import (
    FIRST_TOKEN_ID,
    L,
    d_admit,
    d_step,
    early_request,
    geometry,  # noqa: F401  (the module fixture)
    make_pd,
    p_step,
)

from atom.compass import run as compass_run
from atom.compass.clock import prefill_decode_table
from atom.compass.kv import fabric
from atom.compass.kv.fabric import Fabric, FabricRefusal, Model, early_write
from atom.model_engine.sequence import SequenceStatus

#: A page's bytes, and decode's write model: no state slot.
BPB = 1_000_000
MODEL = (BPB, 0, 0, False, LATENCY, 0.0)
HANDOFF = {"first_token_id": 7, "draft_token_ids": [], "prefix_cache_hit_tokens": 0}


def post(tid, p_rank, d_rank, blocks, model=MODEL, key=None):
    return (
        key or ("d", tid),
        tid,
        "engine-P",
        p_rank,
        "engine-D",
        d_rank,
        blocks,
        model,
    )


def at(fab, t, *posts):
    """LP fabric at `t`: take `posts` (each a callable), then advance."""
    for make in posts:
        make()
    return fab.advance(t)


def solo(p_rank, d_rank):
    cls = "own_nic" if p_rank == d_rank else "same_numa" if d_rank < 4 else "cross_numa"
    return LINK * PARAMS.solo_ratio[cls]


def test_each_chunk_moves_on_rail_j_from_its_publication_after_the_write_request():
    """Decode's write request at 0.5, the forwards' publications at 1 and 2
    and the end at 3: three flows from 1, 2 and 3 on rail 6 (P rank 1 into D
    rank 6, cross-NUMA), the last paying the write tail; decode is answered
    with the handoff, prefill with the same done."""
    model = Model(top(C512), PARAMS, LINK)
    assert model.write_resources("engine-P", 1, "engine-D", 6)[2] == ("P", "rdma6")
    fab = Fabric(model, answer_writes=True)
    out = at(fab, 0.5, lambda: fab.post_early("kv", 0.5, post("t", 1, 6, 10)))
    out += at(fab, 1.0, lambda: fab.post_published("pub", 1.0, "pub", [("t", 4, 10)]))
    out += at(fab, 2.0, lambda: fab.post_published("pub", 2.0, "pub", [("t", 8, 10)]))
    out += at(fab, 3.0, lambda: fab.post_published("pub", 3.0, "end", [("t", HANDOFF)]))
    out += fab.advance(math.inf)
    done = 3.0 + 2 * BPB / solo(1, 6) + LATENCY
    assert out == [
        ("kv", (("d", "t"), pytest.approx(done), HANDOFF, "t"), pytest.approx(done)),
        ("pub", ("t", pytest.approx(done)), pytest.approx(done)),
    ]
    assert fab.counts["writes"] == 1 and fab.counts["write_flows"] == 3
    assert fab.early == {}


def test_pages_published_before_the_write_request_move_in_one_flow_from_it():
    """Two forwards' pages published at 1 and 2, decode's write request at
    2.5: one flow of their 8 pages from 2.5, then the last 2 from the end."""
    model = Model(top(C512), PARAMS, LINK)
    fab = Fabric(model, answer_writes=True)
    at(fab, 1.0, lambda: fab.post_published("pub", 1.0, "pub", [("t", 4, 10)]))
    at(fab, 2.0, lambda: fab.post_published("pub", 2.0, "pub", [("t", 8, 10)]))
    at(fab, 2.5, lambda: fab.post_early("kv", 2.5, post("t", 0, 0, 10)))
    assert fab.counts["write_flows"] == 1
    out = at(fab, 3.0, lambda: fab.post_published("pub", 3.0, "end", [("t", HANDOFF)]))
    out += fab.advance(math.inf)
    assert fab.counts["write_flows"] == 2
    assert out[0][2] == pytest.approx(3.0 + 2 * BPB / solo(0, 0) + LATENCY)


def test_decode_holding_the_prompt_s_prefix_takes_only_its_tail_and_the_slot_last():
    """Decode needs the prompt's last 6 of 10 pages, and a slot rides the last
    write: the first forward's 4 pages hold none of them, the second's 4 hold
    4, the end moves 2 and the slot, as two writes' latency."""
    model = Model(top(C512), PARAMS, LINK)
    fab = Fabric(model, answer_writes=True)
    slotted = (BPB, 300_000, 0, True, LATENCY, 0.0)
    at(fab, 0.5, lambda: fab.post_early("kv", 0.5, post("t", 2, 2, 6, slotted)))
    at(fab, 1.0, lambda: fab.post_published("pub", 1.0, "pub", [("t", 4, 10)]))
    assert fab.counts["write_flows"] == 0
    at(fab, 2.0, lambda: fab.post_published("pub", 2.0, "pub", [("t", 8, 10)]))
    out = at(fab, 3.0, lambda: fab.post_published("pub", 3.0, "end", [("t", HANDOFF)]))
    out += fab.advance(math.inf)
    nbytes, tail = early_write(slotted, 2, True)
    assert (nbytes, tail) == (2 * BPB + 300_000, 2 * LATENCY)
    assert out[0][2] == pytest.approx(3.0 + nbytes / solo(2, 2) + tail)


@pytest.mark.parametrize("d_rank", [6, 7])
def test_early_writes_into_d_rank_7_share_the_owner_s_rail_with_the_store_s_gets(
    d_rank,
):
    """The owner sits on rdma7, rail 7: every P rank's early transfer into D
    rank 7 is egress on it and slows the windows the owner serves, as a whole
    write does; into D rank 6 it leaves them alone."""

    def windows(d):
        fab = Fabric(store_model(C512), answer_writes=True)
        for r in range(4):
            fab.post_get("get", 0.0, (("g", r), "engine-P", r, [600]))
        if d is not None:
            for r in range(4):
                tid = ("t", r)
                fab.post_published("pub", 0.0, "pub", [(tid, 4000, 4000)])
                fab.post_early("kv", 0.0, post(tid, r, d, 4000))
        out = {}
        for _, payload, _ in fab.advance(math.inf):
            if len(payload) == 3:  # a window's (key, W, W_cf)
                out[payload[0]] = payload[1]
        return out

    alone, beside = windows(None), windows(d_rank)
    for r in range(4):
        if d_rank == 7:
            assert beside[("g", r)] > alone[("g", r)] * 1.01
        else:
            assert beside[("g", r)] == pytest.approx(alone[("g", r)])


def test_an_aborted_prefill_fails_decode_at_its_end_and_answers_prefill_nothing():
    fab = Fabric(Model(top(C512), PARAMS, LINK), answer_writes=True)
    at(fab, 0.5, lambda: fab.post_early("kv", 0.5, post("t", 0, 5, 10)))
    at(fab, 1.0, lambda: fab.post_published("pub", 1.0, "pub", [("t", 4, 10)]))
    out = at(fab, 1.5, lambda: fab.post_published("pub", 1.5, "end", [("t", None)]))
    assert out == [("kv", (("d", "t"), None, None, "t"), 1.5)]
    assert fab.early == {}
    assert [o for o in fab.advance(math.inf) if o[0] == "pub"] == []


def test_a_transfer_decode_forgets_is_dropped_and_its_later_publications_ignored():
    fab = Fabric(Model(top(C512), PARAMS, LINK), answer_writes=True)
    at(fab, 1.0, lambda: fab.post_published("pub", 1.0, "pub", [("t", 4, 10)]))
    fab.forget_early("t")
    at(fab, 2.0, lambda: fab.post_published("pub", 2.0, "end", [("t", HANDOFF)]))
    assert fab.early == {} and fab.advance(math.inf) == []


def c512_table():
    return prefill_decode_table(
        admission_s=0.0005,
        ipc_s=1e-5,
        stream_s=1e-5,
        router_s=0.0015,
        kv_write_req_s=0.000106,
        dp=(4, 8),
    )


def test_the_nic_model_under_early_handoff_adds_each_prefill_rank_s_publications():
    """Each P rank posts its publications on ``pub#dp<r>`` and is answered on
    a quiet channel back, at the write request's lookahead; the Store model
    alone, whose decode prices its own links, is refused with early handoff;
    the decode ranks get no ``kv_ready`` from prefill under the NIC model."""
    entry = fabric.check_entry(run_file(C512, True, True))
    table = c512_table()
    fabric.add_fabric(table, entry, 4, 8, 0.000106, early=True)
    names = {c.name for lp in table.registry.ids() for c in table.channels_from(lp)}
    for r in range(4):
        assert f"engine-P->fabric:pub#dp{r}" in names
        assert table.quiet(f"fabric->engine-P:pub#dp{r}")
        assert table.lookahead(f"engine-P->fabric:pub#dp{r}") == 0.000106
    plain = c512_table()
    fabric.add_fabric(plain, entry, 4, 8, 0.000106)
    assert not any(
        ":pub#" in c.name
        for lp in plain.registry.ids()
        for c in plain.channels_from(lp)
    )
    egress = fabric.check_entry(run_file(C2R2, False, True))
    with pytest.raises(FabricRefusal, match="early handoff"):
        fabric.add_fabric(table_for(2, 2), egress, 2, 4, 0.000106, early=True)
    assert compass_run._fabric_writes(run_file(C512, True, True)) is True
    assert compass_run._fabric_writes(run_file(C2R2, False, True)) is False
    assert compass_run._fabric_writes({}) is False


class FakeFabric:
    """An engine's `FabricClient`: what it sent, and answers to hand back."""

    def __init__(self, rt):
        self.rt, self.sent, self.answers = rt, [], []

    def send(self, payload, at=None):
        self.sent.append((at, payload))

    def take(self):
        out = [a for a in self.answers if a[0] <= self.rt.now]
        self.answers = [a for a in self.answers if a[0] > self.rt.now]
        return out


def test_both_ends_hand_an_early_transfer_to_lp_fabric_and_take_its_answers(
    geometry, monkeypatch, seq_factory  # noqa: F811
):
    """Under the NIC model prefill sends LP fabric each forward's publication
    and the end at their time plus the lookahead, decode its write request at
    its arrival; neither prices the transfer: decode is ready at the answer
    with the handoff it carries, prefill frees its source at its own."""
    pd = make_pd(geometry, monkeypatch)
    p, d = pd.p.kv_connector, pd.d.kv_connector
    d._fabric_mode, d._fab_early, d._awaiting = "post", True, {}
    d._fabric, d._seq = FakeFabric(pd.rt_d), itertools.count()
    p._fabric_mode, p._fab_early, p._pub_s = "local", True, L
    p._pubfab = FakeFabric(pd.rt_p)
    p._own, p._keyreq = Fabric(Model(top(C512), PARAMS, LINK), True), {}
    x = early_request("early-x")
    pd.p.add(x)
    assert p_step(pd, 1.0) == []  # nothing on kv_ready
    y, a = d_admit(pd, seq_factory, "early-x", 0.5)
    ((when, (kind, [w])),) = d._fabric.sent
    assert (when, kind) == (a, "early")
    key, tid, p_lp, p_rank, d_lp, d_rank, blocks, _ = w
    assert (tid, p_lp, p_rank, d_lp, d_rank, blocks) == (
        "early-x",
        "engine-P",
        0,
        "engine-D",
        0,
        len(y.block_table),
    )
    p_step(pd, 2.0, writes=[a])
    p_step(pd, 3.0)
    sent = [(t, k, items[0][1]) for t, (k, items) in p._pubfab.sent]
    assert sent == [
        (1.0 + L, "pub", 4),
        (2.0 + L, "pub", 8),
        (3.0 + L, "pub", 10),
        (3.0 + L, "end", sent[-1][2]),
    ]
    assert sent[-1][2]["first_token_id"] == FIRST_TOKEN_ID
    done = 3.01
    d._fabric.answers.append((done + L, (key, done, sent[-1][2], "early-x")))
    p._pubfab.answers.append((done + L, ("early-x", done)))
    for t in (done + L, done + 2 * L):
        d_step(pd, t)
        pd.d.schedule()
        p_step(pd, t)
    assert y.status is SequenceStatus.RUNNING
    assert y.kv_transfer_params["first_token_id"] == FIRST_TOKEN_ID
    assert pd.p.deferred_free_blocks == {}
