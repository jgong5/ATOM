"""COMPASS_ROUTER_POOL=1 (#3720 item 52): atomesh's router -> instance connection pool on the LP clock
(`atom.utils.compass_loop.RouterPool`, `HttpChannel`), new vs established connections; a diagnostic that charges nothing."""

import sys

import pytest

from atom.utils import compass_loop
from atom.utils.compass_loop import (
    ROUTER_POOL_ENV,
    ROUTER_POOL_IDLE_S,
    ROUTER_POOL_MAX_IDLE,
    HttpChannel,
    RouterPool,
    router_pool,
    server_keep_alive,
)


def test_the_parameters_are_atomeshs():
    # atom/mesh/src/app_context.rs with_client: pool_idle_timeout 50 s, pool_max_idle_per_host 500
    assert (ROUTER_POOL_IDLE_S, ROUTER_POOL_MAX_IDLE) == (50.0, 500)


def test_a_burst_after_an_idle_pool_opens_one_connection_each_in_send_order():
    pool = RouterPool()
    assert [pool.take(10.0) for _ in range(4)] == [(True, 0), (True, 1), (True, 2), (True, 3)]


def test_a_request_takes_the_connection_idled_most_recently():
    pool = RouterPool()
    for t in (0.0, 0.0, 0.0):
        pool.take(t)
    pool.give(0, 1.0)
    pool.give(2, 2.0)
    pool.give(1, 3.0)
    assert pool.take(4.0) == (False, 1)  # LIFO: hyper-util pool.rs IdlePopper::pop is Vec::pop
    assert pool.take(4.0) == (False, 2)
    assert pool.take(4.0) == (False, 0)
    assert pool.take(4.0) == (True, 3)


def test_idle_exactly_the_timeout_is_reused_and_longer_is_dropped():
    pool = RouterPool()
    pool.take(0.0)
    pool.give(0, 1.0)
    assert pool.take(51.0) == (False, 0)  # Expiration::expires: idle strictly longer than the timeout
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
    assert [c for _, c in pool.idle] == [0, 1]  # the third is closed (pool.rs PoolInner::put)


def test_apply_takes_releases_before_requests_at_one_instant_and_seq_at_a_tie():
    pool = RouterPool()
    marks = pool.apply([], [(0.0, 2, "b"), (0.0, 1, "a")])
    assert marks == {"a": (True, 0), "b": (True, 1)}
    # a's connection is read back at 5.0, a request at 5.0 takes it; one at 4.0 could not
    marks = pool.apply([(5.0, 1, 0)], [(5.0, 7, "c"), (4.0, 9, "d")])
    assert marks == {"d": (True, 2), "c": (False, 0)}


def test_server_keep_alive_is_the_last_flag_or_atoms_default():
    assert server_keep_alive(["x"]) == 5.0
    assert server_keep_alive(["x", "--timeout-keep-alive", "1000000", "--timeout-keep-alive", "900"]) == 900.0
    assert server_keep_alive(["x", "--timeout-keep-alive=30"]) == 30.0


def test_the_pool_is_off_unless_set(monkeypatch):
    monkeypatch.delenv(ROUTER_POOL_ENV, raising=False)
    assert not router_pool()
    assert HttpChannel(lambda *a: None, lambda scope: None).pool is None
    monkeypatch.setenv(ROUTER_POOL_ENV, "0")
    assert not router_pool()


def test_a_channel_keeps_the_pool_with_the_smaller_of_the_idle_drop_and_keep_alive(monkeypatch):
    monkeypatch.setenv(ROUTER_POOL_ENV, "1")
    monkeypatch.setattr(sys, "argv", ["api_server", "--timeout-keep-alive", "1000000", "--timeout-keep-alive", "900"])
    ch = HttpChannel(lambda *a: None, lambda scope: None)
    assert isinstance(ch.pool, RouterPool) and ch.pool.idle_s == 50.0
    monkeypatch.setattr(sys, "argv", ["api_server", "--timeout-keep-alive", "20"])
    assert HttpChannel(lambda *a: None, lambda scope: None).pool.idle_s == 20.0


def test_stamping_a_mark_without_sim_stamps_writes_nothing():
    from atom.compass import run

    assert run._sim_intake is None
    run.stamp_router_conn(1.5, True, 3)  # no file: nothing happens


def test_a_stamped_mark_is_one_conn_line(tmp_path, monkeypatch):
    from atom.compass import run

    lines = []

    class Out:
        def write(self, line):
            lines.append(line)

    monkeypatch.setattr(run, "_sim_intake", (Out(), lambda: 2_000_000_000))
    run.stamp_router_conn(1.5, True, 3)
    run.stamp_router_conn(1.75, False, 0)
    w = [l.split() for l in lines]
    assert [x[2:] for x in w] == [["conn", "1500000000", "1", "0", "3"], ["conn", "1750000000", "0", "0", "0"]]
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
    from atom.compass import carriers

    pool = RouterPool()
    ch, fake, loop = _channel_with(pool, [(5, 1.0, b"{}"), (3, 1.0, b"{}"), (4, 0.5, carriers.cancel_body(3))])
    ch._take_pool(fake)
    loop.close()
    # (arrival, seq): seq 3 then 5, both new; the cancel takes no connection
    assert ch.pool_marks == {("c:http", 3): (True, 0), ("c:http", 5): (True, 1)}
    assert ch.pool_takes == {}


def test_the_channel_applies_releases_up_to_each_arrival_first():
    pool = RouterPool()
    pool.take(0.0)  # connection 0, read back at 2.0 (a release the channel holds)
    ch, fake, loop = _channel_with(pool, [(8, 2.0, b"{}"), (9, 2.0, b"{}")], gives=[(2.0, 1, 0)])
    ch._take_pool(fake)
    loop.close()
    assert ch.pool_marks == {("c:http", 8): (False, 0), ("c:http", 9): (True, 1)}
    assert ch.pool_gives == []


def test_under_the_pool_f10s_connection_flag_is_the_pools_mark(monkeypatch):
    from atom.utils.compass_loop import INTAKE_UVLOOP_CONN_ENV

    monkeypatch.delenv(INTAKE_UVLOOP_CONN_ENV, raising=False)
    ch = HttpChannel.__new__(HttpChannel)
    ch.pool, ch.pool_marks, ch.uv_conn = RouterPool(), {("c:http", 4): (False, 2), ("c:http", 5): (True, 7)}, "router"
    ch.uv_pool, ch.uv_conns = RouterPool(), {}
    ch.uv_pool.give(ch.uv_pool.take(0.0)[1], 9.0)  # the intake's own pool would reuse this one: the pool's mark wins
    assert ch._connection(10.0, ("c:http", 4)) is False
    assert ch._connection(10.0, ("c:http", 5)) is True
    assert ch._connection(10.0, ("c:http", 6)) is True  # no mark: a new connection (c6's 071cd42998)
    assert ch.uv_conns == {}


def test_without_the_pool_f10_keeps_a_router_pool_of_its_own():
    ch = HttpChannel.__new__(HttpChannel)
    ch.pool, ch.pool_marks, ch.uv_conn = None, {}, "router"
    ch.uv_pool, ch.uv_conns = RouterPool(), {}
    assert ch._connection(10.0, ("c:http", 1)) is True  # nothing idle: new
    ch.uv_pool.give(ch.uv_conns.pop(("c:http", 1)), 11.0)
    assert ch._connection(61.0, ("c:http", 2)) is False  # idle 50 s, not longer: reused
    ch.uv_pool.give(ch.uv_conns.pop(("c:http", 2)), 62.0)
    assert ch._connection(112.5, ("c:http", 3)) is True  # idle past the router's 50 s: dropped, new
    ch.uv_conn = "pooled"
    assert ch._connection(113.0, ("c:http", 4)) is False
    ch.uv_conn = "new"
    assert ch._connection(113.0, ("c:http", 5)) is True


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


def test_stamping_an_admission_without_sim_stamps_writes_nothing():
    from atom.compass import run

    assert run._sim_intake is None
    run.stamp_router_adm(2.0, 1.5, 1000, True)  # no file: nothing happens


def test_a_stamped_admission_is_one_adm_line_at_its_read(monkeypatch):
    from atom.compass import run

    lines = []

    class Out:
        def write(self, line):
            lines.append(line)

    monkeypatch.setattr(run, "_sim_intake", (Out(), lambda: 9_000_000_000))
    run.stamp_router_adm(2.25, 1.5, 760000, True)
    run.stamp_router_adm(3.0, 2.75, 1024, False)
    w = [l.split() for l in lines]
    assert [x[2:] for x in w] == [["adm", "1500000000", "760000", "0", "1"], ["adm", "2750000000", "1024", "0", "0"]]
    assert [x[0] for x in w] == ["2250000000", "3000000000"]  # the read's LP time, not the clock at the write


def test_under_uvloop_a_first_read_is_stamped_once_and_charges_as_before(monkeypatch):
    from types import SimpleNamespace

    from atom.compass import run
    from atom.utils import compass_loop
    from atom.utils.compass_loop import UvRead

    lines, costs, clock = [], [], [4.0]

    class Out:
        def write(self, line):
            lines.append(line)

    def charge(d, gil=False):
        costs.append(d)
        clock[0] += d

    monkeypatch.setattr(compass_loop, "charge", charge)
    loop = SimpleNamespace(rt=SimpleNamespace(me=SimpleNamespace(name="frontend-P"), refusals=[]), time=lambda: clock[0])
    ch = HttpChannel.__new__(HttpChannel)
    ch.intake, ch.intake_end, ch.uv_steps, ch.hull, ch.extrap = (0.001, 1e-9, 0.002), 0.0, None, None, None
    read = UvRead((1, 3.5, 7, "c:http"), 3000, None, None, new=True)

    def two_reads():
        ch.intake_end, read.first = 0.0, True
        ch._uv_charge(loop, 3.5, 3000, read, 2000)
        read.first = False
        ch._uv_charge(loop, 3.5, 3000, read, 1000)

    two_reads()
    off_costs = list(costs)
    assert lines == []  # stamps off: nothing written, same charges below
    costs.clear()
    clock[0] = 4.0
    monkeypatch.setattr(run, "_sim_intake", (Out(), lambda: 0))
    two_reads()
    assert costs == off_costs and len(lines) == 1
    assert lines[0].split()[0] == "4000000000" and lines[0].split()[2:] == ["adm", "3500000000", "3000", "0", "1"]
