# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Channel sockets several LPs share (`compass.core.runtime.WrappedSocket`): a
ROUTER, a PULL and an XPUB, each shared by two peers, keep every message on
its sender's channel. Each socket is made and named through
`compass.core.zmq_shim`, as an adapter's are, its address recorded with each
kind it carries."""

import math
import threading

import pytest
import zmq

from compass.core import runtime, zmq_shim
from compass.core.clock.channels import ChannelTable
from compass.core.clock.identity import LpId
from compass.core.clock.registry import LpRegistry
from tests.compass.clock.test_lp_runtime import FakeConn, _owner

HUB = LpId("hub")
PEERS = LpId("peer0"), LpId("peer1")
L = 0.001  # every channel's lookahead
DOWN = "hub->peer0:down#dp0", "hub->peer1:down#dp1"
UP = "peer0->hub:up#dp0", "peer1->hub:up#dp1"


@pytest.fixture
def ctx():
    ctx = zmq_shim._Context()
    yield ctx
    ctx.destroy(linger=0)


def _table(down0="inline"):
    """Every channel inline, but `down0`'s receive mode for DOWN[0]."""
    registry = LpRegistry()
    for lp in (HUB, *PEERS):
        registry.register(lp)
    table = ChannelTable(registry)
    for r, peer in enumerate(PEERS):
        table.declare(DOWN[r], HUB, peer, L, down0 if r == 0 else "inline")
        table.declare(UP[r], peer, HUB, L, "inline")
    return table


@pytest.fixture
def table():
    return _table()


def _lp(table, lp, *grants):
    thread, call = _owner()
    return runtime.LPRuntime(lp, table, FakeConn(*grants), owner=thread), call


def _socket(ctx, rt, kind, sock_type, bind, **opts):
    """A socket of `rt`'s LP on the address carrying `kind`, a tuple where shared."""
    rt.endpoints["inproc://shared"] = kind
    runtime.install(rt)
    try:
        sock = ctx.socket(sock_type)
        for opt, value in opts.items():
            sock.setsockopt(getattr(zmq, opt), value)
        (sock.bind if bind else sock.connect)("inproc://shared")
    finally:
        runtime.install(None)
    return sock


def _read(sock, n):
    while len(sock.buf) < n:
        assert sock.raw.poll(5000)
        sock.pull()
    return sorted((ch, seq, bytes(payload)) for ch, _, seq, (payload,) in sock.buf)


def test_a_router_sends_on_the_channel_its_peer_named(ctx, table):
    hub, call = _lp(table, HUB)
    peers = [_lp(table, p, (L, {DOWN[r]: [(0, L)]})) for r, p in enumerate(PEERS)]
    router = _socket(ctx, hub, ("down#dp0", "down#dp1"), zmq.ROUTER, True)
    dealers = [
        _socket(ctx, rt, f"down#dp{r}", zmq.DEALER, False, IDENTITY=bytes([r, 0]))
        for r, (rt, _) in enumerate(peers)
    ]
    for dealer in dealers:  # the handshake, outside the run
        dealer.send(b"ready")
    shadow = zmq_shim._Socket.shadow(router)  # read as vLLM's asyncio ROUTER is
    got = sorted(shadow.recv_multipart() for _ in dealers)
    assert got == [[b"\x00\x00", b"ready"], [b"\x01\x00", b"ready"]]

    for rt in (hub, *(rt for rt, _ in peers)):
        rt.start_run()
    call(router.send_multipart, [b"\x01\x00", b"to1"])
    call(router.send_multipart, [b"\x00\x00", b"to0"])
    assert hub.send_log == [(DOWN[1], 0, L), (DOWN[0], 0, L)]
    for r, (_, peer_call) in enumerate(peers):
        assert peer_call(dealers[r].recv) == b"to%d" % r
    with pytest.raises(RuntimeError, match="identity of a peer it has read"):
        call(router.send_multipart, [b"\x02\x00", b"to2"])
    assert len(hub.send_log) == 2


def test_a_pull_keeps_each_frame_on_its_senders_channel(ctx, table):
    hub, call = _lp(table, HUB, (L, {UP[0]: [(0, L)], UP[1]: [(0, L)]}))
    pull = _socket(ctx, hub, ("up#dp0", "up#dp1"), zmq.PULL, True)
    peers = [_lp(table, p) for p in PEERS]
    for r, (rt, peer_call) in enumerate(peers):
        rt.start_run()
        push = _socket(ctx, rt, f"up#dp{r}", zmq.PUSH, False)
        peer_call(push.send, b"from%d" % r)
    hub.start_run()

    assert _read(pull, 2) == [(UP[0], 0, b"from0"), (UP[1], 0, b"from1")]
    assert sorted(call(pull.recv) for _ in PEERS) == [b"from0", b"from1"]
    assert hub.handled == {UP[0]: {0}, UP[1]: {0}}


def test_an_xpub_keeps_each_subscribers_frames_on_its_channel(ctx, table):
    hub, _ = _lp(table, HUB)
    xpub = _socket(ctx, hub, ("up#dp0", "up#dp1"), zmq.XPUB, True, XPUB_VERBOSE=1)
    hub.start_run()
    for r, peer in enumerate(PEERS):
        rt, peer_call = _lp(table, peer)
        rt.start_run()
        xsub = _socket(ctx, rt, f"up#dp{r}", zmq.XSUB, False)
        peer_call(xsub.send, b"\x01")  # its subscription
        peer_call(xsub.send, b"up%d" % r)
    with pytest.raises(ValueError, match="topic"):
        xsub.send(b"\x01topic")
    with pytest.raises(ValueError, match="unsubscription"):  # zmq drops it, not last
        peer_call(xsub.send, b"\x00")

    assert _read(xpub, 4) == [
        (UP[0], 0, b"\x01"),
        (UP[0], 1, b"up0"),
        (UP[1], 0, b"\x01"),
        (UP[1], 1, b"up1"),
    ]


def test_a_subscriber_reads_what_the_xpub_publishes_after_its_subscription(ctx, table):
    hub, call = _lp(table, HUB, (L, {UP[0]: [(0, L)]}))
    peer, peer_call = _lp(table, PEERS[0], (2 * L, {DOWN[0]: [(0, 2 * L)]}))
    xpub = _socket(ctx, hub, ("up#dp0", "down#dp0"), zmq.XPUB, True, XPUB_VERBOSE=1)
    xsub = _socket(ctx, peer, ("up#dp0", "down#dp0"), zmq.XSUB, False)
    hub.start_run()
    peer.start_run()

    peer_call(xsub.send, b"\x01")
    assert call(xpub.recv) == b"\x01"
    call(xpub.send, b"stats")
    assert peer_call(xsub.recv) == b"stats"
    assert hub.send_log == [(DOWN[0], 0, 2 * L)]
    assert peer.handled[DOWN[0]] == {0}


def test_an_xpub_passes_its_own_unsubscription_unstamped(ctx, table):
    """As its last subscriber leaves, the XPUB makes one with no header."""
    hub, call = _lp(table, HUB)
    xpub = _socket(ctx, hub, ("up#dp0", "up#dp1"), zmq.XPUB, True, XPUB_VERBOSE=1)
    xsubs = []
    for r, peer in enumerate(PEERS):
        xsubs.append(_socket(ctx, _lp(table, peer)[0], f"up#dp{r}", zmq.XSUB, False))
        xsubs[-1].send(b"\x01")
    assert [xpub.recv_multipart() for _ in PEERS] == [[b"\x01"]] * 2
    hub.start_run()
    for xsub in xsubs:
        xsub.close(linger=0)

    assert _read(xpub, 1) == [(UP[0], None, b"\x00")]
    assert call(xpub.recv) == b"\x00"


def test_one_publish_reaches_every_subscriber_each_on_its_channel(ctx, table):
    hub, call = _lp(table, HUB)
    peers = [_lp(table, p, (L, {DOWN[r]: [(0, L)]})) for r, p in enumerate(PEERS)]
    kinds = ("up#dp0", "up#dp1", "down#dp0", "down#dp1")
    xpub = _socket(ctx, hub, kinds, zmq.XPUB, True, XPUB_VERBOSE=1)
    xsubs = [
        _socket(ctx, rt, (f"up#dp{r}", f"down#dp{r}"), zmq.XSUB, False)
        for r, (rt, _) in enumerate(peers)
    ]
    for xsub in xsubs:  # subscribed and published to outside the run
        xsub.send(b"\x01")
    assert [xpub.recv_multipart() for _ in xsubs] == [[b"\x01"]] * 2
    xpub.send(b"READY")
    assert [xsub.recv_multipart() for xsub in xsubs] == [[b"READY"]] * 2

    for rt in (hub, *(rt for rt, _ in peers)):
        rt.start_run()
    call(xpub.send, b"START_DP_WAVE")
    assert hub.send_log == [(DOWN[0], 0, L), (DOWN[1], 0, L)]
    for r, (rt, peer_call) in enumerate(peers):
        assert peer_call(xsubs[r].recv) == b"START_DP_WAVE"
        assert rt.handled[DOWN[r]] == {0}


def test_an_xpub_refuses_a_publish_in_the_run_before_each_lp_subscribed(ctx, table):
    hub, call = _lp(table, HUB, (L, {UP[1]: [(0, L)]}))
    peers = [
        _lp(table, p, (2 * L, {DOWN[r]: [(0, 2 * L)]})) for r, p in enumerate(PEERS)
    ]
    kinds = ("up#dp0", "up#dp1", "down#dp0", "down#dp1")
    xpub = _socket(ctx, hub, kinds, zmq.XPUB, True, XPUB_VERBOSE=1)
    xsubs = [
        _socket(ctx, rt, (f"up#dp{r}", f"down#dp{r}"), zmq.XSUB, False)
        for r, (rt, _) in enumerate(peers)
    ]
    xsubs[0].send(b"\x01")  # only peer0 subscribes before the run
    assert xpub.recv_multipart() == [b"\x01"]
    for rt in (hub, *(rt for rt, _ in peers)):
        rt.start_run()
    with pytest.raises(RuntimeError, match=f"^{DOWN[1]}: a publish in the run"):
        call(xpub.send, b"START_DP_WAVE")
    assert hub.send_log == []

    peers[1][1](xsubs[1].send, b"\x01")
    assert call(xpub.recv) == b"\x01"
    call(xpub.send, b"START_DP_WAVE")
    assert hub.send_log == [(DOWN[0], 0, 2 * L), (DOWN[1], 0, 2 * L)]
    for r, (_, peer_call) in enumerate(peers):
        assert peer_call(xsubs[r].recv) == b"START_DP_WAVE"


def test_an_xpub_stops_publishing_to_an_lp_whose_xsub_closed_in_the_run(ctx, table):
    hub, call = _lp(table, HUB)
    peers = [_lp(table, p, (L, {DOWN[r]: [(0, L)]})) for r, p in enumerate(PEERS)]
    kinds = ("up#dp0", "up#dp1", "down#dp0", "down#dp1")
    xpub = _socket(ctx, hub, kinds, zmq.XPUB, True, XPUB_VERBOSE=1)
    xsubs = [
        _socket(ctx, rt, (f"up#dp{r}", f"down#dp{r}"), zmq.XSUB, False)
        for r, (rt, _) in enumerate(peers)
    ]
    for xsub in xsubs:
        xsub.send(b"\x01")
    assert [xpub.recv_multipart() for _ in xsubs] == [[b"\x01"]] * 2
    for rt in (hub, *(rt for rt, _ in peers)):
        rt.start_run()

    peers[0][1](xsubs[0].close, 0)
    peers[0][1](xsubs[0].close, 0)  # pyzmq's close may be called again
    assert xpub.raw.poll(5000)
    xpub.pull()
    assert xpub.buf == []  # its leave is handed nothing up
    call(xpub.send, b"START_DP_WAVE")
    assert hub.send_log == [(DOWN[1], 0, L)]
    assert peers[1][1](xsubs[1].recv) == b"START_DP_WAVE"

    peers[1][1](xsubs[1].close, 0)
    assert xpub.raw.poll(5000)
    assert xpub._read_message() is None  # its leave, before the XPUB's own b"\x00"
    with pytest.raises(RuntimeError, match=f"^{DOWN[0]}, {DOWN[1]}: a publish in"):
        call(xpub.send, b"START_DP_WAVE")
    assert len(hub.send_log) == 1


def _subscribed_in_run(ctx, table):
    """Both peers' XSUBs subscribed to the hub's XPUB, then the run started;
    each peer is granted to 2L, its DOWN channel's seq 0 at L."""
    hub, call = _lp(table, HUB)
    peers = [_lp(table, p, (2 * L, {DOWN[r]: [(0, L)]})) for r, p in enumerate(PEERS)]
    kinds = ("up#dp0", "up#dp1", "down#dp0", "down#dp1")
    xpub = _socket(ctx, hub, kinds, zmq.XPUB, True, XPUB_VERBOSE=1)
    xsubs = [
        _socket(ctx, rt, (f"up#dp{r}", f"down#dp{r}"), zmq.XSUB, False)
        for r, (rt, _) in enumerate(peers)
    ]
    for xsub in xsubs:
        xsub.send(b"\x01")
    assert [xpub.recv_multipart() for _ in xsubs] == [[b"\x01"]] * 2
    for rt in (hub, *(rt for rt, _ in peers)):
        rt.start_run()
    return hub, call, peers, xpub, xsubs


def test_a_publish_before_the_xpub_reads_a_leave_holds_no_closed_lp(ctx):
    """The XPUB stamps a publish on the channel of an LP whose leave it has not
    read; that LP's release of it, which zmq dropped, counts as handled."""
    table = _table(down0="thread")  # a release there waits until it is handled
    hub, call, peers, xpub, xsubs = _subscribed_in_run(ctx, table)

    (peer0, peer0_call), (peer1, peer1_call) = peers
    peer0_call(xsubs[0].close, 0)
    assert xpub.raw.poll(5000)  # its leave is there, unread
    call(xpub.send, b"START_DP_WAVE")
    assert hub.send_log == [(DOWN[0], 0, L), (DOWN[1], 0, L)]
    assert peer0_call(peer0.next_event, math.inf) == 2 * L
    assert peer0.now == 2 * L and peer0.handled[DOWN[0]] == {0}
    assert peer0.unhandled[DOWN[0]] == 0 and not peer0.unread[DOWN[0]]
    assert peer1_call(xsubs[1].recv) == b"START_DP_WAVE"
    assert peer1.handled[DOWN[1]] == {0}


def test_a_message_released_and_unread_when_its_xsub_closes_holds_no_lp(ctx, table):
    """zmq drops it with the socket: the close counts it handled."""
    _, call, ((peer0, peer0_call), _), xpub, xsubs = _subscribed_in_run(ctx, table)
    call(xpub.send, b"START_DP_WAVE")
    peer0_call(peer0.next_event, math.inf)
    assert peer0.inline_pending()

    peer0_call(xsubs[0].close, 0)
    assert not peer0.inline_pending()
    assert peer0.handled[DOWN[0]] == {0} and not peer0.unread[DOWN[0]]


def test_a_close_leaves_a_message_its_thread_took_to_that_thread(ctx):
    """A message taken is handled at its thread's next wait point, close or not."""
    table = _table(down0="thread")
    _, call, ((peer0, peer0_call), _), xpub, xsubs = _subscribed_in_run(ctx, table)
    call(xpub.send, b"START_DP_WAVE")
    owner = threading.Thread(target=peer0_call, args=(peer0.next_event, math.inf))
    owner.start()  # its release waits until the message is handled
    assert xsubs[0].recv() == b"START_DP_WAVE"  # this thread takes it

    xsubs[0].close(0)
    owner.join(0.5)
    assert owner.is_alive() and peer0.handled[DOWN[0]] == set()
    peer0.back_at_wait_point()
    owner.join(5)
    assert not owner.is_alive() and peer0.handled[DOWN[0]] == {0}


@pytest.mark.parametrize("released", (True, False))
def test_a_closed_xsub_hands_out_no_message_it_had_read(ctx, released):
    """Read into the socket before its close, released by then or not: zmq hands
    out nothing from a closed socket, and the message counts as handled."""
    table = _table(down0="thread")  # a release there waits until it is handled
    _, call, ((peer0, peer0_call), _), xpub, xsubs = _subscribed_in_run(ctx, table)
    view = zmq_shim._Socket.shadow(xsubs[0])  # holds the same messages read
    call(xpub.send, b"START_DP_WAVE")
    assert _read(xsubs[0], 1) == [(DOWN[0], 0, b"START_DP_WAVE")]
    owner = threading.Thread(target=peer0_call, args=(peer0.next_event, math.inf))
    if released:
        owner.start()
        assert runtime.WrappedPoller(peer0, [xsubs[0]]).poll()  # until it is released

    xsubs[0].close(0)
    assert xsubs[0].buf == view.buf == []
    if not released:
        owner.start()
    owner.join(5)
    assert not owner.is_alive() and peer0.handled[DOWN[0]] == {0}
    with pytest.raises(zmq.ZMQError, match="non-socket"):
        xsubs[0].recv()


def test_an_lp_whose_xsub_closed_in_the_run_cannot_subscribe_again(ctx, table):
    """Its channel stays closed: a message there would count handled unread."""
    _, _, ((peer0, peer0_call), _), _, xsubs = _subscribed_in_run(ctx, table)
    peer0_call(xsubs[0].close, 0)

    again = _socket(ctx, peer0, ("up#dp0", "down#dp0"), zmq.XSUB, False)
    with pytest.raises(RuntimeError, match=f"^{DOWN[0]}: a subscription in the run"):
        peer0_call(again.send, b"\x01")
