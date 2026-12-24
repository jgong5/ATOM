# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The harness's aiperf start model (``COMPASS_HARNESS_AIPERF_START``) and
credit issue (``COMPASS_CLIENT_CREDIT_S``) beside the tip's aiperf send order
(``COMPASS_HARNESS_SEND_ORDER=aiperf``) and connection pool
(``COMPASS_HARNESS_CONN_POOL``).

- Each fired timer's task reads its scheduler fire order, and under the start
  model its order in aiperf's issue too.
- The start model takes the aiperf send order for one timer's or one trigger's
  own sends (``test_harness_aiperf_start.py``); both come from their variables.
  The router refuses the connection pool beside it, whose new-connection marks
  it does not stamp.
- Under a credit time a request takes its pooled connection at its issue,
  not at the instant aiperf sent it.

No device; the start model's tests' clock and parameters."""

import asyncio
import json
import math
import uuid
from types import SimpleNamespace

import pytest
from aiperf.common.enums import CreditPhase
from compass_harness.aiperf_start import ENV, ORIGIN, Sent, StartModel
from compass_harness.scheduler import FIRE_ORDER, ClockPacedLoopScheduler
from compass_harness.traffic_lp import (
    CONN_POOL_ENV,
    SEND_ORDER_ENV,
    ConnPool,
    TrafficLP,
)
from compass_harness.transport import credit_key
from test_harness_aiperf_start import GrantingClock

from compass.core import clock_transport
from compass.core.clock import ClockAuthority
from compass.engines.atom.run import ENV as RUN_ENV
from compass.engines.atom.topology import single_engine_table
from compass_harness import ADDRESS_ENV, router


def _fired(monkeypatch, on: bool) -> list:
    """Timers t0, t1, t2 armed at 1000 s, due 1, 3 and 2 s later; each fired
    task's (name, fire order, origin in aiperf's issue)."""
    if on:
        monkeypatch.setenv(ENV, "x.json")
    else:
        monkeypatch.delenv(ENV, raising=False)

    async def main():
        clock = GrantingClock()
        monkeypatch.setattr(ClockPacedLoopScheduler, "clock", clock)
        s = ClockPacedLoopScheduler()
        fired = []

        async def turn(name):
            fired.append((name, FIRE_ORDER.get(), ORIGIN.get()))

        for name, later in (("t0", 1.0), ("t1", 3.0), ("t2", 2.0)):
            s.schedule_later(later, turn(name), group_id=name)
        for _ in range(10_000):
            if len(fired) == 3:
                break
            await asyncio.sleep(0)
            if clock.waits:
                clock.grant()
        return fired

    return asyncio.run(main())


@pytest.mark.parametrize("on", [True, False], ids=["start model", "off"])
def test_a_fired_task_reads_its_fire_order_and_under_the_model_its_issue(
    monkeypatch, on
):
    fired = _fired(monkeypatch, on)
    assert [name for name, *_ in fired] == ["t0", "t2", "t1"]
    orders = [order for _, order, _ in fired]
    assert None not in orders and orders == sorted(orders)
    origins = [origin for *_, origin in fired]
    if on:
        assert [o[:2] for o in origins] == [(1, 1001.0), (1, 1002.0), (1, 1003.0)]
    else:
        assert origins == [None, None, None]


@pytest.mark.parametrize("order", ["", "aiperf"])
def test_the_start_model_and_the_aiperf_send_order_come_from_their_variables(
    tmp_path, monkeypatch, order
):
    run = {"admission_s": 0.54e-3, "ipc_s": 2.0**-10, "stream_s": 2.0**-9}
    endpoint = f"inproc:test-start-model-{uuid.uuid4().hex}"
    authority = ClockAuthority(single_engine_table(**run))
    server = clock_transport.serve(authority, endpoint)
    run_file = tmp_path / "run.json"
    run_file.write_text(json.dumps({"clock_endpoint": endpoint, "bound_s": 1e6, **run}))
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))
    monkeypatch.setenv(ENV, "dsv41_cal1")
    monkeypatch.setenv(SEND_ORDER_ENV, order)

    async def main():
        traffic = TrafficLP.from_env()
        for task in (*traffic._tasks, traffic.done):
            task.cancel()
        traffic._pub.close(linger=0)
        traffic._pull.close(linger=0)
        return traffic.aiperf_order, type(traffic.start_model)

    try:
        assert asyncio.run(main()) == (order == "aiperf", StartModel)
    finally:
        server.close()


def test_the_router_refuses_the_connection_pool_beside_the_start_model(monkeypatch):
    monkeypatch.setattr(
        router.StickyCreditRouter, "__init__", lambda self, *a, **k: None
    )
    comms = SimpleNamespace(create_pub_client=lambda address: None)
    monkeypatch.setattr(router.CompassCreditRouter, "comms", comms, raising=False)
    traffic = SimpleNamespace(start_model=object())
    monkeypatch.setattr(router.TrafficLP, "from_env", lambda: traffic)
    monkeypatch.setenv(CONN_POOL_ENV, "1")
    with pytest.raises(ValueError, match=CONN_POOL_ENV):
        router.CompassCreditRouter(service_id="router")


class _StampRuntime:
    def __init__(self, now):
        self.now = now
        self.table = SimpleNamespace(lookahead=lambda ch: 0.0005)

    def stamp_send(self, ch, at=None):
        return (self.now + 0.0005 if at is None else at), 0


def _pooled(credit_s: float) -> list:
    """Requests 0 and 1 sent at 1.0 s, sessions of one turn each, routed to
    workers 0 and 1; worker 1's one idle connection went idle at 0.9915 s
    under a 10 ms keepalive: each one's stamp's extra words."""
    t = TrafficLP.__new__(TrafficLP)
    t.rt, t.http, t.ingress, t.seed = _StampRuntime(1.0), "http", None, None
    t.jitter_median, t.open, t._unstamped = 0.0, {}, []
    t.aiperf_order, t._workers = False, {}
    t.credit_s, t._issue_free = credit_s, -math.inf
    t.conn_pool = ConnPool(0.01)
    t.conn_pool.release(1, 0.9915)
    stamps = []
    t._pub = SimpleNamespace(send_pyobj=stamps.append)
    keys = [credit_key(CreditPhase.PROFILING, 0, n) for n in (0, 1)]
    t._sent = {
        k: Sent(f"s{n}", None, f"s{n}", 0, True, False, 2) for n, k in enumerate(keys)
    }
    t._unstamped = [((0,), keys[0]), ((1,), keys[1])]
    t._stamp_sends()
    return [tuple(s[3:]) for s in stamps]


def test_under_a_credit_time_a_request_takes_its_connection_at_its_issue():
    # Sent together, request 1 takes worker 1's connection 8.5 ms idle and keeps it;
    # issued 2 ms after request 0 it finds it 10.5 ms idle, past the keepalive.
    assert _pooled(0.0) == [("new", True), ()]
    assert _pooled(0.002) == [("new", True), ("new", True)]
