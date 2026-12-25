# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The traffic LP under a decode lead: its cancels and its promise.

What each group defends:

* **The promise.** Traffic promises no cancel before the earliest grace
  deadline of the phases running, a little short of it; a phase's earliest
  deadline stands, one told later included; a phase that ends raises it to
  the others' or, with none running, keeps it. Without a cancel channel it
  promises nothing.
* **The phase runner.** A wait toward a deadline tells the traffic LP its
  phase's grace deadline, the lifecycle's end with its grace; the phase's end
  withdraws it.
* **The cancel.** It goes on the cancel channel, and its published stamp names
  that channel, which the worker writes into the cancel's own stamp; a lead's
  run file gives the traffic LP the channel. Skips by name as
  ``test_harness_traffic_lp.py`` does.
"""

import asyncio
import json
import uuid
from types import SimpleNamespace

import pytest
from test_harness_traffic_lp import (
    ADMIT,
    RUN,
    ScriptedRuntime,
    _credit,
    _key,
    _missing,
    _run,
)
from test_harness_transport import SENDS, TOKENS, CancelHarness

if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 7e1332c4 and compass-harness: {_why}",
        allow_module_level=True,
    )

# isort: split
import zmq
import zmq.asyncio
from aiperf.timing.phase.runner import PhaseRunner
from compass_harness.scheduler import ClockPacedLoopScheduler
from compass_harness.strategy import ClockPhaseRunner
from compass_harness.traffic_lp import PROMISE_MARGIN_S, TrafficLP
from compass_harness.transport import addresses

from compass.core import clock_transport
from compass.core.carriers import cancel_body
from compass.core.clock import ClockAuthority
from compass.core.runfile import WIDE_LOCAL_GRANTS
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.run import ENV as RUN_ENV
from compass_harness import ADDRESS_ENV, traffic_lp

CANCEL = "traffic->router:cancel"
PD = {"router_s": 2.0**-12, "kv_write_req_s": 2.0**-10, "router_in_s": 2.0**-14}


class PromisingRuntime(ScriptedRuntime):
    """`ScriptedRuntime`, recording each promise and each channel it stamps."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self.promised, self.sent = [], []

    def promise(self, ch, t, at_once=False) -> bool:
        self.promised.append((ch, t))
        return False

    def stamp_send(self, ch, at=None):
        self.sent.append(ch)
        return super().stamp_send(ch, at)


@pytest.mark.parametrize("cancel", [CANCEL, None], ids=["lead", "no-lead"])
def test_traffic_promises_no_cancel_before_its_running_phases_earliest_deadline(
    cancel, tmp_path
):
    async def main():
        rt = PromisingRuntime([])
        traffic = TrafficLP(rt, str(tmp_path / "lp"), cancel=cancel)
        warmup, profiling = object(), object()
        steps = [
            (warmup, 10.0),
            (warmup, 10.5),  # a later one lowers nothing
            (warmup, 9.5),  # told later, earlier: an accelerated handoff's
            (profiling, 8.0),
            (profiling, None),  # back to warmup's
            (warmup, None),  # none runs: kept
        ]
        seen = []
        for phase, t in steps:
            traffic.phase_deadline(phase, t)
            seen.append(rt.promised[-1] if rt.promised else None)
        traffic.finish()
        await asyncio.wait_for(traffic.done, 5)
        return seen

    seen = _run(main())
    if cancel is None:
        assert seen == [None] * 6
        return
    short = PROMISE_MARGIN_S
    assert seen == [
        (CANCEL, 10.0 - short),
        (CANCEL, 10.0 - short),
        (CANCEL, 9.5 - short),
        (CANCEL, 8.0 - short),
        (CANCEL, 9.5 - short),
        (CANCEL, 9.5 - short),
    ]


class _Clock:
    """The traffic LP as a deadline wait reads it: its time, a clock wait,
    and the deadlines it is told."""

    def __init__(self, now) -> None:
        self.t, self.told = now, []

    def now(self):
        return self.t

    def wait(self, t, phase_deadline=False):
        return asyncio.get_running_loop().create_future()

    def withdraw(self, fut):
        if not fut.done():
            fut.set_result(None)

    def phase_deadline(self, phase, t):
        self.told.append((phase, t))


def test_a_deadline_wait_tells_the_traffic_lp_its_phase_s_grace_deadline(monkeypatch):
    clock = _Clock(3.0)
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", clock)
    lifecycle = SimpleNamespace(
        time_left_in_seconds=lambda include_grace_period=False: (
            7.0 if include_grace_period else 4.0
        )
    )
    runner = SimpleNamespace(info=lambda message: None, _lifecycle=lifecycle)

    async def main():
        event = asyncio.Event()
        asyncio.get_running_loop().call_soon(event.set)
        return await ClockPhaseRunner._wait_for_event_with_timeout(
            runner,
            name="profiling phase sending",
            event=event,
            timeout=4.0,
            task_to_cancel=None,
        )

    assert asyncio.run(main()) is False
    assert clock.told == [(runner, 10.0)]


def test_a_phase_s_end_withdraws_its_grace_deadline(monkeypatch):
    clock = _Clock(3.0)
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", clock)

    async def ran(self, *args, **kwargs):
        return "ran"

    monkeypatch.setattr(PhaseRunner, "run", ran)
    runner = object.__new__(ClockPhaseRunner)
    assert asyncio.run(runner.run()) == "ran"
    assert clock.told == [(runner, None)]


def test_under_a_decode_lead_a_cancel_takes_its_channel_and_names_it(tmp_path):
    async def main():
        rt = PromisingRuntime([(2.0, set())])
        traffic = TrafficLP(rt, str(tmp_path / "lp"), cancel=CANCEL)
        stamps, reports = addresses(str(tmp_path / "lp"))
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.connect(stamps)
        sub.subscribe(b"")
        await traffic.subscribed(1)
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.connect(reports)

        async def on_return(worker_id, ret):
            pass

        held = traffic.hold(on_return)

        async def worker():
            published = [await sub.recv_pyobj() for _ in range(2)]
            push.send_pyobj((_key(0),))
            await held("w", SimpleNamespace(credit=_credit(0), error=None))
            return published

        worker = asyncio.ensure_future(worker())
        traffic.send(_key(0))
        while traffic.now() < 2.0:
            await traffic.wait(2.0)
        await traffic.cancel()
        traffic.finish()
        try:
            await asyncio.wait_for(traffic.done, 5)
        finally:
            push.close(linger=0)
            sub.close(linger=0)
        return rt.sent, await worker

    sent, published = _run(main())
    assert sent == [traffic_lp.HTTP, CANCEL]
    assert published[1] == (_key(0), 2.0 + ADMIT, 1, "cancel", None, CANCEL)


def test_a_lead_s_run_file_gives_the_traffic_lp_its_cancel_channel(
    tmp_path, monkeypatch
):
    run = {"bound_s": 1e6, **RUN, **PD}
    run |= {WIDE_LOCAL_GRANTS: True, topology.DECODE_LEAD: True}
    table = compass_run.channel_table(run)
    endpoint = f"inproc:test-traffic-lp-{uuid.uuid4().hex}"
    server = clock_transport.serve(
        ClockAuthority(table, ceilings=True, wide_ceilings=True), endpoint
    )
    run_file = tmp_path / "run.json"
    run_file.write_text(json.dumps({"clock_endpoint": endpoint, **run}))
    monkeypatch.setenv(RUN_ENV, str(run_file))
    monkeypatch.setenv(ADDRESS_ENV, str(tmp_path / "lp"))
    monkeypatch.setattr(
        traffic_lp,
        "LPRuntime",
        lambda *_: PromisingRuntime([], "router->traffic:stream"),
    )

    async def main():
        traffic = TrafficLP.from_env()
        traffic.finish()
        await asyncio.wait_for(traffic.done, 5)
        return traffic.http, traffic.cancel_ch, traffic.stream

    try:
        got = _run(main())
    finally:
        server.close()
    assert got == ("traffic->router:http", CANCEL, "router->traffic:stream")


def test_a_worker_writes_a_lead_s_cancel_with_its_channel_in_its_stamp(
    tmp_path, monkeypatch
):
    """Under a decode lead the traffic LP publishes credit 0's cancel naming
    its channel: the worker's stamp carries it after the seq, so the router LP
    holds the cancel on that channel."""

    async def run():
        async with CancelHarness(tmp_path, monkeypatch) as h:
            await h.stamp(0)
            await h.send(0)
            for _ in range(len(TOKENS[0]) + 1):
                await h.pull.recv_pyobj()
            await h.pub.send_pyobj((_key(0), 11.0, 3, "cancel", None, CANCEL))
            written = await h.pull.recv_pyobj()
        return written, h.cancels

    written, cancels = _run(run())
    assert written == (_key(0),)
    assert cancels == [(f"compass=a:11.0;s:3;c:{CANCEL}", cancel_body(SENDS[0][1]))]
