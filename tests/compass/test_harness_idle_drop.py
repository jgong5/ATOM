# SPDX-License-Identifier: MIT
"""COMPASS_HARNESS_DROP_IDLE_TIMERS=1: aiperf's idle-cap timers go once the client run's credits are complete.

aiperf's per-trace idle-gap watchdog (``--trace-idle-gap-cap-seconds``) is armed
on the Compass clock each time a trace goes idle; one armed at the last
response holds the run until it fires, though the phase is over and it shifts
nothing. With the switch on, the credit router cuts every idle-cap timer off a
hold after the credits complete: the run ends once every LP is idle or at the
cutoff, never later than with the switch off. A
real ``TrafficLP`` whose runtime grants each clock call its target at once,
as ``test_harness_timesource.py``; skips by name as it does.
"""

import asyncio
import math
from importlib import metadata

import pytest


def _missing() -> str | None:
    try:
        metadata.version("compass-harness")
        import compass_harness  # noqa: F401  checks aiperf against its pinned source
    except metadata.PackageNotFoundError as e:
        return f"{e.name} is not installed"
    except RuntimeError as e:
        return str(e)
    return None


if _why := _missing():
    pytest.skip(
        f"needs agentx-harness 56a0cf70 and compass-harness: {_why}",
        allow_module_level=True,
    )

from aiperf.plugin import plugins  # noqa: F401  plugin discovery, as in aiperf

# isort: split
from aiperf.credit.sticky_router import StickyCreditRouter
from compass_harness import timesource
from compass_harness.router import CompassCreditRouter
from compass_harness.scheduler import ClockPacedLoopScheduler
from compass_harness.timesource import ClockTimer
from compass_harness.traffic_lp import TrafficLP

#: agentx's per-trace idle cap, armed at the last response.
CAP = 300.0
HOLD = 120.0


class GrantAtOnce:
    """The traffic LP's runtime: each clock call is granted its target or its
    daemon deadline, whichever comes first."""

    def __init__(self) -> None:
        self.now = 0.0
        self.released = {"frontend->traffic:stream": set()}
        self.calls = []

    def next_event(self, t, t_daemon=math.inf):
        t = min(t, t_daemon)
        self.calls.append(t)
        self.now = t
        return t

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def fresh_client_run(monkeypatch):
    """Each test is one client run: no credit complete, nothing dropped."""
    monkeypatch.setattr(timesource, "_IDLE_CAP", {})
    monkeypatch.setattr(timesource, "_IDLE_STATE", {"credits_complete": False, "cutoff": None})
    monkeypatch.delenv(timesource.DROP_IDLE_ENV, raising=False)
    monkeypatch.delenv(timesource.IDLE_DROP_HOLD_ENV, raising=False)


def _traffic(tmp_path, monkeypatch) -> TrafficLP:
    traffic = TrafficLP(GrantAtOnce(), str(tmp_path / "lp"))
    monkeypatch.setattr(ClockPacedLoopScheduler, "clock", traffic)
    return traffic


def test_unset_an_armed_idle_cap_timer_holds_the_run_until_it_fires(tmp_path, monkeypatch):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        ClockTimer(CAP, lambda: fired.append(traffic.now()), idle_cap=True)
        timesource.credits_completed()
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, fired

    assert asyncio.run(main()) == ([CAP, math.inf], [CAP])


def test_a_run_with_an_armed_idle_cap_timer_ends_a_hold_after_its_credits_complete(
    tmp_path, monkeypatch
):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        idle = ClockTimer(CAP, lambda: fired.append(traffic.now()), idle_cap=True)
        timesource.credits_completed()
        assert timesource.drop_idle_cap_timers(HOLD) == 1
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, fired, idle._cut, dict(timesource._IDLE_CAP)

    assert asyncio.run(main()) == ([HOLD, math.inf], [], True, {})


def test_with_no_hold_the_run_ends_at_its_last_activity(tmp_path, monkeypatch):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        ClockTimer(CAP, lambda: fired.append(traffic.now()), idle_cap=True)
        timesource.credits_completed()
        assert timesource.drop_idle_cap_timers(0.0) == 1
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, fired

    assert asyncio.run(main()) == ([math.inf], [])


def test_the_hold_adds_no_time_to_a_run_no_idle_cap_timer_holds(tmp_path, monkeypatch):
    """The 9d5175969 defect: a hold that was a clock wait of its own kept a run
    that ends at its credits complete going for the hold (c8 off-identity sim:
    172.86 -> 292.86 simulated seconds)."""

    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        timesource.credits_completed()
        assert timesource.drop_idle_cap_timers(HOLD) == 0
        traffic.finish()
        await traffic.done
        return traffic.rt.calls

    assert asyncio.run(main()) == [math.inf]


def test_an_idle_cap_timer_due_within_the_hold_fires_as_before(tmp_path, monkeypatch):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        ClockTimer(50.0, lambda: fired.append(traffic.now()), idle_cap=True)
        timesource.credits_completed()
        assert timesource.drop_idle_cap_timers(HOLD) == 0
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, fired

    assert asyncio.run(main()) == ([50.0, math.inf], [50.0])


@pytest.mark.parametrize(
    ("plain", "idle"),
    [((30.0,), ()), ((30.0,), (60.0,)), ((), (90.0,)), ((10.0, 110.0), (60.0,))],
)
def test_a_run_that_ends_before_its_cutoff_ends_at_the_same_second_switched_on(
    tmp_path, monkeypatch, plain, idle
):
    """Main's case: the off run ends on its own before credits complete + hold;
    the on run ends at the same simulated second, with the same clock calls."""

    async def run(on):
        timesource._IDLE_CAP.clear()
        timesource._IDLE_STATE.update(credits_complete=False, cutoff=None)
        traffic = TrafficLP(GrantAtOnce(), str(tmp_path / f"lp{int(on)}"))
        monkeypatch.setattr(ClockPacedLoopScheduler, "clock", traffic)
        fired = []
        for t in plain:
            ClockTimer(t, lambda t=t: fired.append(("plain", t, traffic.now())))
        for t in idle:
            ClockTimer(t, lambda t=t: fired.append(("idle", t, traffic.now())), idle_cap=True)
        timesource.credits_completed()
        if on:
            timesource.drop_idle_cap_timers(HOLD)
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, traffic.rt.now, sorted(fired)

    off = asyncio.run(run(False))
    on = asyncio.run(run(True))
    assert on == off
    assert off[0][-1] == math.inf


def test_a_timer_that_is_no_idle_cap_still_fires_past_the_cutoff(
    tmp_path, monkeypatch
):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        ClockTimer(500.0, lambda: fired.append(("plain", traffic.now())))
        ClockTimer(CAP, lambda: fired.append(("idle", traffic.now())), idle_cap=True)
        timesource.credits_completed()
        timesource.drop_idle_cap_timers(0.0)
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, fired

    assert asyncio.run(main()) == ([500.0, math.inf], [("plain", 500.0)])


def test_a_drop_before_the_credits_complete_is_refused_and_drops_nothing(
    tmp_path, monkeypatch
):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        ClockTimer(CAP, lambda: fired.append(traffic.now()), idle_cap=True)
        with pytest.raises(RuntimeError, match="only once every credit"):
            timesource.drop_idle_cap_timers(HOLD)
        assert timesource._IDLE_STATE["cutoff"] is None
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, fired

    assert asyncio.run(main()) == ([CAP, math.inf], [CAP])


@pytest.mark.parametrize(
    ("hold", "due", "calls", "fires"),
    [
        (0.0, 50.0, [math.inf], False),  # cut at once: asks the clock for nothing
        (HOLD, 50.0, [50.0, math.inf], True),  # within the hold: fires
        (HOLD, CAP, [HOLD, math.inf], False),  # past it: cut at the cutoff
    ],
)
def test_an_idle_cap_timer_armed_after_the_drop_takes_the_same_cutoff(
    tmp_path, monkeypatch, hold, due, calls, fires
):
    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        fired = []
        timesource.credits_completed()
        timesource.drop_idle_cap_timers(hold)
        ClockTimer(due, lambda: fired.append(traffic.now()), idle_cap=True)
        traffic.finish()
        await traffic.done
        return traffic.rt.calls, bool(fired)

    assert asyncio.run(main()) == (calls, fires)


def _router(traffic, monkeypatch, seen):
    monkeypatch.setattr(StickyCreditRouter, "mark_credits_complete", lambda self: seen.append("upstream"))
    router = object.__new__(CompassCreditRouter)
    router.traffic = traffic
    return router


@pytest.mark.parametrize(
    ("env", "hold", "due", "calls"),
    [
        (None, None, CAP, [CAP, math.inf]),  # unset: as before
        ("0", None, CAP, [CAP, math.inf]),  # only "1" turns it on
        ("1", None, CAP, [timesource.IDLE_DROP_HOLD_S, math.inf]),  # the default hold
        ("1", "45", CAP, [45.0, math.inf]),
        ("1", "0", CAP, [math.inf]),
        ("1", None, 50.0, [50.0, math.inf]),  # due within the hold: fires
        ("1", None, None, [math.inf]),  # no idle-cap timer: no time added
    ],
)
def test_the_router_drops_idle_cap_timers_at_its_credits_complete_only_when_asked(
    tmp_path, monkeypatch, env, hold, due, calls
):
    if env is not None:
        monkeypatch.setenv(timesource.DROP_IDLE_ENV, env)
    if hold is not None:
        monkeypatch.setenv(timesource.IDLE_DROP_HOLD_ENV, hold)

    async def main():
        traffic = _traffic(tmp_path, monkeypatch)
        seen = []
        router = _router(traffic, monkeypatch, seen)
        if due is not None:
            ClockTimer(due, lambda: seen.append("idle fired"), idle_cap=True)
        router.mark_credits_complete()
        await traffic.done
        return traffic.rt.calls, seen

    got_calls, seen = asyncio.run(main())
    assert got_calls == calls
    assert seen[0] == "upstream"
    assert ("idle fired" in seen) == (due is not None and calls[0] == due)


@pytest.mark.parametrize("hold", ["-1", "inf", "nan", "x"])
def test_a_hold_that_is_no_finite_count_of_seconds_is_refused(monkeypatch, hold):
    monkeypatch.setenv(timesource.IDLE_DROP_HOLD_ENV, hold)
    with pytest.raises(ValueError):
        timesource.idle_drop_hold_s()
