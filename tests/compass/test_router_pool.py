"""COMPASS_ROUTER_POOL=1 (#3720 item 52): atomesh's router -> instance connection pool on the LP clock
(`compass.core.loop.RouterPool`, `HttpChannel`), new vs established connections, and the order a burst over either is
taken in.
"""

import json
import sys

import pytest
from test_compass_event_loop import _intake_run_file, _relayed_to_decode

from compass.core.clock.channels import ChannelTable
from compass.core.clock.identity import LpId
from compass.core.clock.pd import prefill_decode_rows
from compass.core.clock.registry import LpRegistry
from compass.core.loop import (
    INTAKE_UVLOOP_ENV,
    ROUTER_POOL_ENV,
    ROUTER_POOL_IDLE_S,
    ROUTER_POOL_MAX_IDLE,
    HttpChannel,
    RouterPool,
    router_pool,
)
from compass.engines.atom.loop import server_keep_alive


def test_the_parameters_are_atomeshs():
    # atom/mesh/src/app_context.rs with_client: pool_idle_timeout 50 s, pool_max_idle_per_host 500
    assert (ROUTER_POOL_IDLE_S, ROUTER_POOL_MAX_IDLE) == (50.0, 500)


def test_a_burst_after_an_idle_pool_opens_one_connection_each_in_send_order():
    pool = RouterPool()
    assert [pool.take(10.0) for _ in range(4)] == [
        (True, 0),
        (True, 1),
        (True, 2),
        (True, 3),
    ]


def test_a_request_takes_the_connection_idled_most_recently():
    pool = RouterPool()
    for t in (0.0, 0.0, 0.0):
        pool.take(t)
    pool.give(0, 1.0)
    pool.give(2, 2.0)
    pool.give(1, 3.0)
    assert pool.take(4.0) == (
        False,
        1,
    )  # LIFO: hyper-util pool.rs IdlePopper::pop is Vec::pop
    assert pool.take(4.0) == (False, 2)
    assert pool.take(4.0) == (False, 0)
    assert pool.take(4.0) == (True, 3)


def test_idle_exactly_the_timeout_is_reused_and_longer_is_dropped():
    pool = RouterPool()
    pool.take(0.0)
    pool.give(0, 1.0)
    assert pool.take(51.0) == (
        False,
        0,
    )  # Expiration::expires: idle strictly longer than the timeout
    pool.give(0, 52.0)
    assert pool.take(102.0 + 1e-6) == (True, 1)
    assert pool.idle == []  # the expired one was dropped on the way


def test_expired_connections_are_dropped_until_a_live_one_or_none():
    pool = RouterPool(idle_s=10.0)
    for _ in range(3):
        pool.take(0.0)
    pool.give(0, 1.0)
    pool.give(1, 2.0)
    pool.give(2, 30.0)
    assert pool.take(35.0) == (False, 2)
    assert pool.take(35.0) == (True, 3)  # 0 and 1 idle past 10 s: dropped
    assert pool.idle == []


def test_at_most_max_idle_connections_stay_idle():
    pool = RouterPool(max_idle=2)
    for _ in range(3):
        pool.take(0.0)
    for c in range(3):
        pool.give(c, 1.0)
    assert [c for _, c in pool.idle] == [
        0,
        1,
    ]  # the third is closed (pool.rs PoolInner::put)


def test_apply_takes_releases_before_requests_at_one_instant_and_seq_at_a_tie():
    pool = RouterPool()
    marks = pool.apply([], [(0.0, 2, "b"), (0.0, 1, "a")])
    assert marks == {"a": (True, 0), "b": (True, 1)}
    # a's connection is read back at 5.0, a request at 5.0 takes it; one at 4.0 could not
    marks = pool.apply([(5.0, 1, 0)], [(5.0, 7, "c"), (4.0, 9, "d")])
    assert marks == {"d": (True, 2), "c": (False, 0)}


def test_server_keep_alive_is_the_last_flag_or_atoms_default():
    assert server_keep_alive(["x"]) == 5.0
    assert (
        server_keep_alive(
            ["x", "--timeout-keep-alive", "1000000", "--timeout-keep-alive", "900"]
        )
        == 900.0
    )
    assert server_keep_alive(["x", "--timeout-keep-alive=30"]) == 30.0


def test_under_uvloop_the_pool_is_off_unless_set(monkeypatch):
    monkeypatch.setenv(INTAKE_UVLOOP_ENV, "1")
    monkeypatch.delenv(ROUTER_POOL_ENV, raising=False)
    assert not router_pool()
    assert HttpChannel(lambda *a: None, lambda scope: None).pool is None
    monkeypatch.setenv(ROUTER_POOL_ENV, "0")
    assert not router_pool()


def test_a_channel_keeps_the_pool_with_the_smaller_of_the_idle_drop_and_keep_alive(
    monkeypatch,
):
    monkeypatch.setenv(ROUTER_POOL_ENV, "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "api_server",
            "--timeout-keep-alive",
            "1000000",
            "--timeout-keep-alive",
            "900",
        ],
    )
    ch = HttpChannel(lambda *a: None, lambda scope: None)
    assert isinstance(ch.pool, RouterPool) and ch.pool.idle_s == 50.0
    monkeypatch.setattr(sys, "argv", ["api_server", "--timeout-keep-alive", "20"])
    assert HttpChannel(lambda *a: None, lambda scope: None).pool.idle_s == 20.0


def test_stamping_a_mark_without_sim_stamps_writes_nothing():
    from compass.engines.atom import run

    assert run._sim_intake is None
    run.stamp_router_conn(1.5, True, 3)  # no file: nothing happens


def test_a_stamped_mark_is_one_conn_line(tmp_path, monkeypatch):
    from compass.engines.atom import run

    lines = []

    class Out:
        def write(self, line):
            lines.append(line)

    monkeypatch.setattr(run, "_sim_intake", (Out(), lambda: 2_000_000_000))
    run.stamp_router_conn(1.5, True, 3)
    run.stamp_router_conn(1.75, False, 0)
    w = [l.split() for l in lines]
    assert [x[2:] for x in w] == [
        ["conn", "1500000000", "1", "0", "3"],
        ["conn", "1750000000", "0", "0", "0"],
    ]
    assert all(x[0] == "2000000000" for x in w)


def _channel_with(pool, takes, gives=()):
    """An `HttpChannel` holding only the pool state, `takes` = [(seq, arrival, body bytes)] released and read."""
    import asyncio
    import contextlib
    from types import SimpleNamespace

    ch = HttpChannel.__new__(HttpChannel)
    ch.pool, ch.pool_gives, ch.pool_marks, ch.pool_takes = pool, list(gives), {}, {}
    loop = asyncio.new_event_loop()
    for seq, arrival, body in takes:
        fut = loop.create_future()
        fut.set_result([{"type": "http.request", "body": body, "more_body": False}])
        ch.pool_takes["c:http", seq] = (arrival, fut)
    rt = SimpleNamespace(lock=contextlib.nullcontext(), is_released=lambda c, s: True)
    return ch, SimpleNamespace(rt=rt), loop


def test_the_channel_marks_released_requests_in_arrival_order_and_skips_cancels():
    from compass.core import carriers

    pool = RouterPool()
    ch, fake, loop = _channel_with(
        pool, [(5, 1.0, b"{}"), (3, 1.0, b"{}"), (4, 0.5, carriers.cancel_body(3))]
    )
    ch._take_pool(fake)
    loop.close()
    # (arrival, seq): seq 3 then 5, both new; the cancel takes no connection
    assert ch.pool_marks == {("c:http", 3): (True, 0), ("c:http", 5): (True, 1)}
    assert ch.pool_takes == {}


def test_the_channel_applies_releases_up_to_each_arrival_first():
    pool = RouterPool()
    pool.take(0.0)  # connection 0, read back at 2.0 (a release the channel holds)
    ch, fake, loop = _channel_with(
        pool, [(8, 2.0, b"{}"), (9, 2.0, b"{}")], gives=[(2.0, 1, 0)]
    )
    ch._take_pool(fake)
    loop.close()
    assert ch.pool_marks == {("c:http", 8): (False, 0), ("c:http", 9): (True, 1)}
    assert ch.pool_gives == []


def test_the_channel_marks_none_until_every_released_request_is_read():
    # Requests 1 and 2 arrive at 1.0; 2's body is still coming on the wall when
    # the loop first looks, and connection 1 is read back at 1.2 meanwhile.
    # Neither is marked until both are read, so 2 never takes connection 1,
    # which went idle after its arrival: one batch, in LP order, as if 2's body
    # had come at once.
    pool = RouterPool()
    pool.take(0.0), pool.take(0.0)  # connections 0 and 1
    pool.give(0, 0.5)  # 0 idle since 0.5; 1 busy until 1.2
    ch, fake, loop = _channel_with(pool, [(1, 1.0, b"{}")], gives=[(1.2, 0, 1)])
    late = loop.create_future()
    ch.pool_takes["c:http", 2] = (1.0, late)
    ch._take_pool(fake)
    assert ch.pool_marks == {} and len(ch.pool_takes) == 2
    late.set_result([{"type": "http.request", "body": b"{}", "more_body": False}])
    ch._take_pool(fake)
    loop.close()
    assert ch.pool_marks == {("c:http", 1): (False, 0), ("c:http", 2): (True, 2)}
    assert ch.pool_takes == {} and ch.pool_gives == []


#: The body of each of sixteen streams, in bytes: stream 0 is sent 10 ms before
#: the rest, over the one connection an earlier request left idle.
STREAMS = [4656, 154864, 2167, 11802, 2132, 6914, 331846, 2978]
STREAMS += [10971, 14347, 3186, 2003, 4254, 3451, 3397, 18713]


def _dual_table():
    """The router's paths with a request sent to both servers at once."""
    hops = {"admission_s": 0.25, "stream_s": 0.5, "router_s": 2.0, "router_in_s": 0.5}
    rows, _ = prefill_decode_rows(dual=True, kv=[], kv_write_req_s=0.125, **hops)
    registry = LpRegistry()
    for lp in ("traffic", "frontend-P", "frontend-D", "router"):
        registry.register(LpId(lp))
    table = ChannelTable(registry)
    for src, dst, kind, lookahead_s, receive in rows:
        ends = LpId(src), LpId(dst)
        table.declare(f"{src}->{dst}:{kind}", *ends, lookahead_s, receive)
    return table


def _taken_in(channel, table=None):
    """The ``(stream, seconds after its burst's first arrival)`` each stream's
    body is taken in at, of two bursts of `STREAMS` on `channel`, 4 s apart,
    each request answered 1 s on, with a background task of 4 s after it. A last
    request leaves the second burst's connections idle, which no other server's
    requests may take."""
    sends = [0.0, 2.0] + [2.01] * 15 + [6.0] * 16 + [9.0]

    def bodies(k, arrival):
        body = {"kv_transfer_params": {"compass": f"a:{arrival!r};s:{k}"}, "pad": ""}
        short = ([99] + STREAMS * 2 + [99])[k] - len(json.dumps(body))
        return json.dumps(body | {"pad": "x" * max(short, 0)}).encode()

    entered, lookahead = _relayed_to_decode(sends, bodies, None, channel, table, 1.0)
    got = [(k - 1, t - lookahead) for k, t in entered[1:-1]]
    return [(k, t - 2.0) for k, t in got[:16]], [(k - 16, t - 6.0) for k, t in got[16:]]


@pytest.fixture
def intake(monkeypatch, tmp_path):
    _intake_run_file(monkeypatch, tmp_path, (2e-3, 1e-6))


def test_each_server_takes_a_burst_in_as_its_router_s_connections_come(intake):
    # Stream 1 finds the loop idle and is read to its end; 6, three reads, is in
    # behind 7. Four seconds on, every stream's connection to either server is
    # idle again: the bodies are read at once, and the smallest is in first.
    first = [0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15]
    smallest = sorted(range(16), key=STREAMS.__getitem__)
    for channel, table in (
        ("router->frontend-P:http", None),
        ("router->frontend-D:relay", None),
        ("router->frontend-P:http", _dual_table()),
        ("router->frontend-D:http", _dual_table()),
    ):
        new, again = _taken_in(channel, table)
        at, t = [], 0.01
        for k in first[1:]:
            t += 2e-3 + 1e-6 * STREAMS[k]
            at.append(t)
        assert [k for k, _ in new] == first, channel
        assert [t for _, t in new[1:]] == pytest.approx(at, abs=1e-9), channel
        assert [k for k, _ in again] == smallest, channel


def test_a_request_the_pool_serves_is_taken_in_as_on_a_kept_alive_connection(
    intake, monkeypatch
):
    _, again = _taken_in("router->frontend-P:http")
    monkeypatch.setattr(RouterPool, "take", lambda self, t: (False, 0))
    _, kept = _taken_in("router->frontend-P:http")
    assert again == kept
