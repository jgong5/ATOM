# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The decode side beside a pipelined prefill (D3.9, #6216): the prototype's
clock pieces, on a K2P-shaped table (1P1D, no LP router, a four-stage prefill
whose stages serve their own writes).

What each group defends:

* **The table.** `serve_lead` makes each serving stage's ``kv_write_done``
  standing, opened by its ``kv_write_req`` at the least notice; a standing
  channel ends every chain through it. `pipeline_lead` declares each stage's
  least send, its least past its ``meta#pp<k>``, the head's finish floor group
  and a later stage's finishes never. `relay_floor` gives frontend-P a floor
  group on its relays, voided by a finish.
* **The authority.** A standing group starts at its bound, which a promise
  may not lower and an opening request released since may; a floor group in
  force raises its start until a trigger is pending, a trigger released voids
  it, and a send under it is refused at registration.
* **The runtime.** Every bound is refused where its send is stamped, read at
  the departure: a standing bound, a group floor in force, a least send past
  its forward and past the input it answers; a floor group's floor rides each
  TAR and NER.
* **The wire.** Floor groups frame and parse back.
"""

import math

import pytest

from compass.core.clock import NER, TAR, ClockAbort, ClockAuthority, LpId
from compass.core.clock.channels import DecodeLead, kind_of
from compass.core.clock_transport import decode, encode
from compass.core.runtime import LPRuntime
from compass.engines.atom.topology import (
    FINISH_GROUP,
    RELAY_GROUP,
    prefill_decode_table,
)

INF = math.inf
FLOOR = 2**-14
IPC, DECODE_IPC, ROUTER_S, KV_REQ = 5.68e-5, 5.68e-5, 1.5e-3, 1.06e-4
L_DATA, L_ACK = 2e-5, 1e-5
NOTICE = 0.0118  # the serving model's least notice
SENDS = (0.0208, 0.0208, 0.0208, 0.0208)  # each stage's least send
INTAKE = 0.00143
HEAD, P1, LAST = (LpId(f"engine-P-pp{k}") for k in (0, 1, 3))
FP, FD, ED = LpId("frontend-P"), LpId("frontend-D"), LpId("engine-D")


def _k2p(**keys):
    return prefill_decode_table(
        admission_s=FLOOR,
        ipc_s=IPC,
        stream_s=FLOOR,
        router_s=ROUTER_S,
        kv_write_req_s=KV_REQ,
        decode_ipc=(DECODE_IPC, FLOOR),
        prefill_pp=4,
        pp_links=(L_DATA, L_ACK),
        serve=True,
        decode_lead=DecodeLead(0.0, INTAKE),
        **keys,
    )


ALL = {"serve_notice": NOTICE, "stage_sends": SENDS, "relay_floor": True}


def _of(table, lp, kind, into=False):
    chans = table.channels_into(lp) if into else table.channels_from(lp)
    return [c.name for c in chans if kind_of(c.name) == kind]


# --- the table ----------------------------------------------------------------


def test_the_keys_declare_standing_notices_least_sends_and_floor_groups():
    table = _k2p(**ALL)
    for k in range(4):
        stage = LpId(f"engine-P-pp{k}")
        (done,) = _of(table, stage, "kv_write_done")
        assert table.standing(done) and table.standing_at(done) == -INF
        assert table.opened_by(done) == (
            tuple(_of(table, stage, "kv_write_req", True)),
            NOTICE,
        )
        (finish,) = _of(table, stage, "finish")
        assert table.standing(finish) == (k > 0)  # a later stage never finishes
        if k:
            assert table.standing_at(finish) == INF
    (pipe,) = _of(table, P1, "pp_data")
    (meta,) = _of(table, P1, "meta", True)
    assert table.least_send(pipe) == SENDS[1]
    behind = SENDS[0] + SENDS[1] + L_DATA - IPC  # the head's send, the link, stage 1's
    assert table.least_after(pipe) == {meta: pytest.approx(behind)}
    (tokens,) = _of(table, LAST, "tokens")
    assert table.least_send(tokens) == SENDS[3]
    assert table.floor_groups(HEAD) == {
        FINISH_GROUP: (tuple(_of(table, HEAD, "finish")), (tokens,))
    }
    relay, triggers = table.floor_groups(FP)[RELAY_GROUP]
    assert relay == tuple(_of(table, FP, "relay"))
    assert sorted(triggers) == sorted(c for c in _of(table, FP, "finish", True))
    assert table.sender_checked and not _k2p().sender_checked


def test_a_standing_channel_ends_every_chain_through_it():
    """Without `serve_lead` a stage's inbound meta reaches decode through its
    notice at that channel's lookahead; with it, only by the long way round."""
    plain, served = _k2p(), _k2p(serve_notice=NOTICE)
    (meta,) = _of(plain, P1, "meta", True)
    (done,) = _of(plain, P1, "kv_write_done")
    assert plain.reach(meta, ED) == pytest.approx(plain.lookahead(done))
    assert served.reach(meta, ED) > plain.lookahead(done) + 1e-3


@pytest.mark.parametrize(
    "keys, named",
    [
        ({"serve_notice": NOTICE, "decode_lead": None}, "decode lead"),
        ({"stage_sends": (0.0,) * 3}, "3 least sends"),
    ],
    ids=["no-lead", "stages"],
)
def test_the_keys_refuse_what_they_cannot_declare(keys, named):
    lead = keys.pop("decode_lead", DecodeLead(0.0, INTAKE))
    with pytest.raises(ValueError, match=named):
        prefill_decode_table(
            admission_s=FLOOR,
            ipc_s=IPC,
            stream_s=FLOOR,
            router_s=ROUTER_S,
            kv_write_req_s=KV_REQ,
            prefill_pp=4,
            pp_links=(L_DATA, L_ACK),
            serve=True,
            decode_lead=lead,
            **keys,
        )


# --- the authority ------------------------------------------------------------


def _authority(**keys):
    return ClockAuthority(_k2p(**keys), ceilings=True, wide_ceilings=True)


def _idle(ca, *busy):
    for lp in ca._ids:
        if lp not in busy:
            assert ca.on_request(lp, NER, INF, []) == []


def test_a_standing_bound_never_falls_but_for_a_request_opened_since():
    ca = _authority(serve_notice=NOTICE)
    (done,) = _of(ca._channels, P1, "kv_write_done")
    (req,) = _of(ca._channels, P1, "kv_write_req", True)
    _idle(ca, P1, ED)
    # No promise yet: it says nothing of what it holds open, so its N.
    assert ca._standing_start(P1, done) == 0.0
    ca.on_request(P1, "PROMISE", 0.0, [], promises=[(done, 1.0)])
    # Its clock 0: a request not yet released arrives no sooner, plus the notice.
    assert ca._standing_start(P1, done) == pytest.approx(NOTICE)
    with pytest.raises(ClockAbort, match="never falls"):
        ca.on_request(P1, "PROMISE", 0.0, [], promises=[(done, 0.5)])
    # Decode sends a write request arriving at 0.2: it bounds the start, and
    # once released, a promise down to its arrival plus the notice stands.
    ca.on_request(ED, NER, INF, [(req, 0, 0.2)])
    assert ca._standing_start(P1, done) == pytest.approx(NOTICE)
    ca.on_request(P1, TAR, 0.3, [])
    assert ca._rsince[done] == pytest.approx(0.2)
    ca.on_request(P1, "PROMISE", 0.3, [], promises=[(done, 0.2 + NOTICE)])
    assert ca._rsince[done] == INF


def test_a_floor_group_holds_until_its_trigger_and_refuses_a_send_under_it():
    ca = _authority(relay_floor=True)
    (relay,) = _of(ca._channels, FP, "relay")
    finish = _of(ca._channels, FP, "finish", True)[0]
    _idle(ca, FP, HEAD)
    ca.on_request(FP, NER, INF, [], floors=[(RELAY_GROUP, INF)])
    groups = ca._groups[FP]
    g = next(k for k, (_, _, group) in enumerate(groups) if group == RELAY_GROUP)
    assert ca._starts_of(FP)[g] == INF
    # A finish on its way lowers the floor to its arrival ...
    ca.on_request(HEAD, NER, INF, [(finish, 0, 0.5)])
    assert ca._starts_of(FP)[g] == pytest.approx(0.5)
    # ... and a relay sent under the floor is refused where it is registered.
    ca2 = _authority(relay_floor=True)
    _idle(ca2, FP)
    granted = ca2.on_request(FP, TAR, 0.1, [], floors=[(RELAY_GROUP, 1.0)])
    assert [(lp, g) for lp, g, _ in granted] == [(FP, 0.1)]
    with pytest.raises(ClockAbort, match="floor"):
        ca2.on_request(FP, NER, INF, [(relay, 0, 0.5)])


def test_a_released_trigger_voids_its_group_s_floor():
    ca = _authority(relay_floor=True)
    finish = _of(ca._channels, FP, "finish", True)[0]
    _idle(ca, FP, HEAD)
    ca.on_request(HEAD, NER, INF, [(finish, 0, 0.5)])
    ca.on_request(FP, TAR, 1.0, [], floors=[(RELAY_GROUP, INF)])
    assert RELAY_GROUP not in ca._gfloor.get(FP, {})


# --- the runtime --------------------------------------------------------------


class FakeConn:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return self.replies.pop(0)


def _runtime(lp, table):
    rt = LPRuntime(lp, table, FakeConn())
    rt.start_run()
    return rt


def _release(rt, ch, seq, a):
    """Release message `seq` on `ch`, arriving at `a`, as handled already: a
    thread channel's release waits for its handler, which no test runs."""
    rt.handled[ch].add(seq)
    rt._step_through(max(rt.now, a), {ch: [(seq, a)]})


def test_a_later_stage_s_finish_is_refused_where_it_is_stamped():
    table = _k2p(**ALL)
    rt = _runtime(P1, table)
    (finish,) = _of(table, P1, "finish")
    with pytest.raises(RuntimeError, match="before its promise inf"):
        rt.stamp_send(finish)


def test_a_standing_promise_below_its_bound_is_refused_and_one_opened_since_stands():
    table = _k2p(**ALL)
    rt = _runtime(P1, table)
    (done,) = _of(table, P1, "kv_write_done")
    (req,) = _of(table, P1, "kv_write_req", True)
    rt.promised[done] = 1.0
    with pytest.raises(RuntimeError, match="never falls"):
        rt.promise(done, 0.5)
    _release(rt, req, 0, 0.2)
    rt.promise(done, 0.2 + NOTICE)
    # A notice stamped early leaves at its arrival less the lookahead.
    lookahead = table.lookahead(done)
    rt.stamp_send(done, at=0.2 + NOTICE + lookahead)
    with pytest.raises(RuntimeError, match="before its promise"):
        rt.stamp_send(done, at=0.2 + NOTICE / 2 + lookahead)


def test_a_group_floor_rides_each_tar_and_is_voided_by_its_trigger():
    table = _k2p(**ALL)
    rt = _runtime(FP, table)
    (relay,) = _of(table, FP, "relay")
    finish = _of(table, FP, "finish", True)[0]
    rt.group_floor_fns[RELAY_GROUP] = lambda: INF
    rt._ca_send(TAR, 1.0, INF)
    *_, floor, floors = rt.conn.sent[-1]
    assert (floor, floors) == (None, [(RELAY_GROUP, INF)])
    with pytest.raises(RuntimeError, match="floor group"):
        rt.stamp_send(relay)
    _release(rt, finish, 0, 0.0)
    rt.stamp_send(relay)


def test_a_pipeline_send_under_its_least_past_its_forward_or_its_meta_is_refused():
    table = _k2p(**ALL)
    rt = _runtime(P1, table)
    (pipe,) = _of(table, P1, "pp_data")
    (meta,) = _of(table, P1, "meta", True)
    rt.forward_began()
    with pytest.raises(RuntimeError, match="after its forward began"):
        rt.stamp_send(pipe)
    behind = table.least_after(pipe)[meta]
    _release(rt, meta, 0, 0.0)
    rt.now = 0.01
    rt.forward_began()
    rt.now = 0.01 + SENDS[1]  # past its forward's least, short of its meta's
    with pytest.raises(RuntimeError, match=f"under its least {behind}"):
        rt.stamp_send(pipe)
    _release(rt, meta, 1, 0.0)
    rt.now = behind
    rt.forward_began()
    rt.now = behind + SENDS[1]
    rt.stamp_send(pipe)


# --- the wire -----------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        (TAR, 1.0, [], INF, [], False, [], [], None, [(RELAY_GROUP, INF)]),
        (NER, 1.0, [], 2.0, [], False, [], [], 0.5, [(FINISH_GROUP, 1.5)]),
    ],
    ids=["tar", "ner-with-floor"],
)
def test_floor_groups_frame_and_parse_back(message):
    assert decode(encode(message)) == message


def test_a_standing_promise_leaves_the_tar_target_it_rides_as_asked():
    """A serving stage's standing function, `+inf` with no write open, is
    promised with each clock call; the TAR it rides keeps its own target
    (#6216's S+PD gate: the head's forward charge asked TAR(inf))."""
    table = _k2p(**ALL)
    rt = _runtime(HEAD, table)
    (done,) = _of(table, HEAD, "kv_write_done")
    rt.standing_fns[done] = lambda: INF
    rt._ca_send(TAR, 0.25, INF)
    kind, t, _, daemon, *extra = rt.conn.sent[-1]
    assert (kind, t, daemon) == (TAR, 0.25, INF)
    assert (done, INF) in extra[3]  # the promise rides it


def test_a_standing_promise_falling_within_its_bound_stands_where_terms_rest_on_the_stage():
    """A serving stage with no write open promises `+inf`; its bound is then its
    clock plus the least notice. A write request is released to it, and another
    LP's clock already rests on the stage's terms. The promise over that write,
    its arrival plus the least notice, lies below `+inf` but not below the
    bound, which never falls: it stands (#6216's S+PD gate, engine-P-pp3)."""
    ca = _authority(serve_notice=NOTICE)
    (done,) = _of(ca._channels, P1, "kv_write_done")
    (req,) = _of(ca._channels, P1, "kv_write_req", True)
    _idle(ca, P1, ED)
    ca.on_request(P1, "PROMISE", 0.0, [], promises=[(done, INF)])  # nothing open
    ca.on_request(ED, NER, INF, [(req, 0, 0.2)])
    ca.on_request(P1, TAR, 0.3, [])  # the request is released: open from here
    assert ca._now[P1] == 0.3 and ca._rsince[done] == pytest.approx(0.2)
    ca._now[FD] = 1.0  # an LP whose clock passed every term of P1's
    before = ca._standing_start(P1, done)
    ca.on_request(P1, "PROMISE", 0.3, [], promises=[(done, 0.2 + NOTICE)])
    assert ca._promise[done] == pytest.approx(0.2 + NOTICE)
    assert ca._standing_start(P1, done) >= before  # the bound never falls


def test_a_write_request_sent_ahead_and_not_yet_walked_is_open_in_the_promise():
    """A grant sends a write request ahead of the stage, which the authority
    counts as opened at that grant and stops counting at the stage's next
    promise; the stage has not walked it yet, so that promise covers it at its
    arrival plus the least notice, and the next one may come down to it."""
    table = _k2p(**ALL)
    rt = _runtime(P1, table)
    (done,) = _of(table, P1, "kv_write_done")
    (req,) = _of(table, P1, "kv_write_req", True)
    rt.standing_fns[done] = lambda: INF  # nothing it has taken is open
    rt.ahead = [(0.2, req, 0)]
    rt._ca_send(TAR, 0.25, INF)
    *_, promises = rt.conn.sent[-1][:8]
    assert promises == [(done, pytest.approx(0.2 + NOTICE))]
