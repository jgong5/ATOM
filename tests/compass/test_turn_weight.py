# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_HTTP_TURN_SIZE_WEIGHT`` weighs a body's bytes in the order a
frontend takes requests in, and never in what it charges them. The requests go
through `HttpChannel` on the event loop, as `test_compass_event_loop` sends
them, under an intake of 2 ms + 1 us a byte; no device."""

import asyncio
import queue

import pytest
import test_compass_event_loop as event_loop

from compass.core.loop import CompassEventLoop, HttpChannel
from compass.engines.atom.drive import bundle

run = event_loop.run  # the fixture
WEIGHT = "COMPASS_HTTP_TURN_SIZE_WEIGHT"
FIXED, PER_BYTE = 2e-3, 1e-6


def _weigh(monkeypatch, weight) -> None:
    monkeypatch.delenv(WEIGHT, raising=False)
    if weight is not None:
        monkeypatch.setenv(WEIGHT, weight)


def _charged(arrival, sizes, order) -> list:
    """Each request's (seq, LP time) as it enters the app, in `order`, each one
    charged its own body's intake after the one before it."""
    entries, t = [], arrival
    for seq in order:
        t += FIXED + PER_BYTE * sizes[seq]
        entries.append((seq, pytest.approx(t)))
    return entries


@pytest.mark.parametrize(
    "weight, order",
    [*((w, [1, 3, 0, 2]) for w in (None, "", "1", "2")), ("0", [0, 1, 2, 3])],
)
def test_a_jitter_weighs_with_its_body_and_the_weight_charges_nothing(
    run, monkeypatch, tmp_path, weight, order
):
    # One instant's bodies, 3010, 1000, 3800 and 1500 bytes with the seed's
    # jitters: one order at any weight above 0, and the order sent at 0.
    _weigh(monkeypatch, weight)
    sizes = [3000, 1000, 2000, 1500]
    entered, arrival = event_loop._entered_in_turns(
        run, monkeypatch, tmp_path, sizes, event_loop.JITTERS["seed b"]
    )
    assert entered == _charged(arrival, sizes, order)


@pytest.mark.parametrize("weight, order", [(None, [1, 3, 0, 2]), ("2", [1, 3, 2, 0])])
def test_a_body_on_a_new_connection_weighs_as_much(
    run, monkeypatch, tmp_path, weight, order
):
    # 1 and 2 come on new connections, taken in one after the other: in at 2.5
    # and 5 ms, or 3 and 6 ms at a weight of 2. 0 and 3, kept alive, are in at
    # 4.5 and 3.75 ms, or 7 and 5.5 ms.
    _weigh(monkeypatch, weight)
    sizes = [2500, 500, 500, 1750]
    entered, arrival = event_loop._entered_in_turns(
        run, monkeypatch, tmp_path, sizes, news={1, 2}
    )
    assert entered == _charged(arrival, sizes, order)


@pytest.mark.parametrize(
    "weight, by, order",
    [
        (None, "body", [0, 1, 2]),
        ("1", "body", [0, 1, 2]),
        ("2", "body", [0, 2, 1]),
        ("2", "lock", [0, 2, 1]),
    ],
)
def test_a_heavier_body_falls_behind_a_smaller_one_sent_later(
    run, monkeypatch, tmp_path, weight, by, order
):
    # Sent 1 ms apart. 1 and 2 arrive inside 0's intake of 3 ms and wait for
    # their turns together: in 4.8 and 5 ms after 0's arrival, or 6.6 and 6 ms
    # at a weight of 2.
    _weigh(monkeypatch, weight)
    monkeypatch.setenv("COMPASS_HTTP_INTAKE_ORDER", by)
    event_loop._intake_run_file(monkeypatch, tmp_path, (FIXED, PER_BYTE))
    sizes, entered = [1000, 1800, 1000], []
    traffic = event_loop._traffic(run, queue.Queue(), lambda: None, n=3, gap=1e-3)
    first = event_loop.TABLE.lookahead(event_loop.HTTP)

    async def app(scope, receive, send):
        seq = event_loop._stamp(scope)[1]
        entered.append((seq, asyncio.get_running_loop().time()))

    def request(channel, seq):
        async def receive():
            return {"type": "http.request", "body": b"x" * sizes[seq]}

        stamp = b"%r %d" % (first + seq * 1e-3, seq)
        scope = {"type": "http", "headers": [(b"x-test-stamp", stamp)]}
        return channel(scope, receive, None)

    async def go():
        channel = HttpChannel(app, event_loop._stamp)
        await asyncio.gather(*(request(channel, seq) for seq in range(3)))

    loop = CompassEventLoop()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        traffic.join(10)
    loop.close()
    assert entered == _charged(first, sizes, order)


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "two"])
def test_a_weight_that_is_no_finite_number_of_at_least_0_is_refused(
    monkeypatch, tmp_path, value
):
    event_loop._intake_run_file(monkeypatch, tmp_path, (FIXED, PER_BYTE))
    monkeypatch.setenv(WEIGHT, value)
    with pytest.raises(ValueError, match=f"{WEIGHT}='{value}'; it takes"):
        HttpChannel(None, None)


@pytest.mark.parametrize(
    "why",
    [
        "COMPASS_HTTP_INTAKE_ORDER=send",
        "COMPASS_HTTP_INTAKE_READ=ps",
        "COMPASS_HTTP_INTAKE_UVLOOP=1",
        "no http_intake term",
    ],
)
def test_a_weight_that_would_order_no_turn_is_refused(monkeypatch, tmp_path, why):
    switch, _, value = why.partition("=")
    if value:
        monkeypatch.setenv(switch, value)
    intake = (FIXED, PER_BYTE) if value else None
    event_loop._intake_run_file(monkeypatch, tmp_path, intake)
    HttpChannel(None, None)  # taken without a weight
    monkeypatch.setenv(WEIGHT, "2")
    with pytest.raises(ValueError, match=f"{WEIGHT}='2' orders no turn: .*{why}"):
        HttpChannel(None, None)


def test_a_bundle_refuses_the_weight_it_would_not_carry(monkeypatch):
    monkeypatch.setenv(WEIGHT, "2")
    with pytest.raises(ValueError, match=f"refuses the run switch {WEIGHT} set"):
        bundle._refuse_switches("export")
