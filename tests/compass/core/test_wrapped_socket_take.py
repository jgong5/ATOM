# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A read loop's use of a channel socket (`compass.core.runtime.WrappedSocket`):
the clock owner takes every released message at once with its channel and
arrival, a receiving thread hands each over, and a send names its channel."""

import threading

import pytest
import zmq

from tests.compass.core.test_shared_sockets import (
    DOWN,
    HUB,
    PEERS,
    UP,
    L,
    _lp,
    _socket,
    _table,
    ctx,  # noqa: F401  (a fixture)
)


def _router(ctx, table, *grants):  # noqa: F811
    """The hub's runtime, its owner's `call`, its ROUTER on both peers' `up`
    channels, and each peer's runtime, `call` and DEALER; none in the run."""
    hub, call = _lp(table, HUB, *grants)
    router = _socket(ctx, hub, ("up#dp0", "up#dp1"), zmq.ROUTER, True)
    peers = []
    for r, peer in enumerate(PEERS):
        rt, peer_call = _lp(table, peer)
        dealer = _socket(ctx, rt, f"up#dp{r}", zmq.DEALER, False, IDENTITY=b"p%d" % r)
        peers.append((rt, peer_call, dealer))
    return hub, call, router, peers


def test_the_owner_takes_what_is_released_in_channel_order_the_unstamped_first(
    ctx,  # noqa: F811
):
    """Both peers' requests arrive at `L`, peer 1's sent first; peer 0 sends one
    before its run and one that no grant releases."""
    grant = (L, {UP[1]: [(0, L)], UP[0]: [(0, L)]})
    hub, call, router, peers = _router(ctx, _table(), grant)
    peers[0][2].send(b"hello")
    for r in (1, 0):
        rt, peer_call, dealer = peers[r]
        rt.start_run()
        stamp = peer_call(dealer.send_on, UP[r], [b"ask%d" % r, b"body"])
        assert stamp == (L, 0) and rt.send_log == [(UP[r], 0, L)]
    peers[0][1](peers[0][2].send_on, UP[0], [b"later"], 3 * L)
    hub.start_run()
    call(hub.advance_to, L)

    assert call(router.take_released) == [
        (UP[0], None, [b"p0", b"hello"]),
        (UP[0], L, [b"p0", b"ask0", b"body"]),
        (UP[1], L, [b"p1", b"ask1", b"body"]),
    ]
    assert hub.handled == {UP[0]: {0}, UP[1]: {0}}
    assert call(router.take_released) == []


def test_a_reply_goes_on_the_channel_it_names_stamped_or_not(ctx):  # noqa: F811
    hub, call, router, peers = _router(ctx, _table())
    dealer = peers[0][2]
    dealer.send(b"hello")  # sent outside the run, and answered unstamped in it
    hub.start_run()
    assert router.raw.poll(5000)
    [(ch, arrival, [identity, _])] = call(router.take_released)
    assert (ch, arrival) == (UP[0], None)
    reply = [identity, b"welcome"]
    assert call(lambda: router.send_on(DOWN[0], reply, stamped=False)) == (None, None)
    assert hub.send_log == []
    assert call(router.send_on, DOWN[0], [identity, b"done"], 5 * L) == (5 * L, 0)
    assert hub.send_log == [(DOWN[0], 0, 5 * L)]

    while len(dealer.buf) < 2:
        assert dealer.raw.poll(5000)
        dealer.pull()
    got = [(ch, a, seq, frame.bytes) for ch, a, seq, [frame] in dealer.buf]
    assert got == [(DOWN[0], None, None, b"welcome"), (DOWN[0], 5 * L, 0, b"done")]


@pytest.mark.parametrize("fails", [False, True])
def test_the_owner_s_grant_waits_until_a_handed_over_message_is_handled(
    ctx, fails  # noqa: F811
):
    """Peer 0's thread hands over a reply; its owner's advance past it returns
    only once the callable has, whether it returns or raises."""
    table = _table("thread")
    rt, call = _lp(table, PEERS[0], (3 * L, {DOWN[0]: [(0, L)]}))
    hub, hub_call = _lp(table, HUB)
    pull = _socket(ctx, rt, "down#dp0", zmq.PULL, True)
    push = _socket(ctx, hub, "down#dp0", zmq.PUSH, False)
    for side in (hub, rt):
        side.start_run()
    hub_call(push.send, b"reply")
    entered, release, taken, advanced = (threading.Event() for _ in range(4))
    seen = []

    def handle(ch, arrival, frames):
        seen.append((ch, arrival, frames, rt.read_clock()))
        entered.set()
        assert release.wait(10)
        if fails:
            raise ValueError("handler")

    def receive():
        wake = rt.my_wakeup([DOWN[0]])
        assert pull.raw.poll(5000)
        while not seen:
            wake.wait(0.01)
            try:
                pull.hand_over(handle)
            except ValueError:
                assert fails
        taken.set()

    def advance():
        call(rt.advance_to, 3 * L)
        advanced.set()

    threads = [threading.Thread(target=f, daemon=True) for f in (receive, advance)]
    for t in threads:
        t.start()
    assert entered.wait(10)
    assert not advanced.wait(0.2)
    release.set()
    assert taken.wait(10) and advanced.wait(10)
    assert seen == [(DOWN[0], L, [b"reply"], L)] and rt.handled[DOWN[0]] == {0}
