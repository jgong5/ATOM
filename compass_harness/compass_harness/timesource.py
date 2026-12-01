# SPDX-License-Identifier: MIT
"""Simulated stand-ins for the wall-clock reads aiperf's results depend on.

The package's import hook rebinds ``time`` in the phase lifecycle, the credit
issuer and the agentic replay strategy to ``SimTime``, and ``uuid4`` in the CLI
runner to ``fixed_uuid4``. Nothing here imports aiperf: the hook loads this
module while ``aiperf.timing.phase.runner`` is still importing.
"""

import asyncio
import math
import os
import uuid

from atom.compass.carriers import EPOCH_NS


def clock():
    from compass_harness.scheduler import ClockPacedLoopScheduler

    if ClockPacedLoopScheduler.clock is None:
        raise RuntimeError(
            "Compass clock not bound: aiperf read the time before the timing "
            "manager built its router."
        )
    return ClockPacedLoopScheduler.clock


def sim_ns(seconds: float) -> int:
    """Simulated seconds as aiperf's ns stamps: the transport's record axis."""
    return round(seconds * 1e9) + EPOCH_NS


class SimTime:
    """``time`` for the modules the hook rebinds: only the calls they make."""

    @staticmethod
    def time_ns() -> int:
        return sim_ns(clock().now())

    perf_counter_ns = time_ns

    @staticmethod
    def monotonic() -> float:
        return clock().now()


#: Opt-in: ``1`` drops aiperf's idle-cap timers once every credit of the client
#: run is complete (`drop_idle_cap_timers`), after `IDLE_DROP_HOLD_ENV`
#: simulated seconds; unset, every timer runs as before.
DROP_IDLE_ENV = "COMPASS_HARNESS_DROP_IDLE_TIMERS"
#: The simulated seconds past the credits complete an idle-cap timer may still
#: fire in; default `IDLE_DROP_HOLD_S`. 0 drops them at once.
IDLE_DROP_HOLD_ENV = "COMPASS_HARNESS_IDLE_DROP_HOLD_S"
#: The default hold: a run an idle-cap timer holds keeps its simulated series
#: that long past its credits complete, so each minute of a real run's
#: Prometheus collection past its own credits complete has the simulated run's
#: series beside it (the M3.1 reals' longest, TGT3's, needs 95 s). The hold is
#: no clock wait of its own: a run no idle-cap timer holds ends as before.
IDLE_DROP_HOLD_S = 120.0
#: The live idle-cap timers (`ClockTimer(idle_cap=True)`: aiperf's per-trace
#: and global idle-gap watchdogs), an ordered set.
_IDLE_CAP: dict = {}
#: Whether this client run's credits are all complete (`credits_completed`),
#: and the clock time past which no idle-cap timer fires once they are
#: dropped (`drop_idle_cap_timers`), None before.
_IDLE_STATE = {"credits_complete": False, "cutoff": None}


class ClockTimer:
    """A one-shot ``callback`` at clock time now + ``delay``, like ``loop.call_later``.

    Its clock wait is withdrawn on ``cancel``, so a dropped timer never asks
    the clock for time. The task waiting is never cancelled. A
    ``phase_deadline`` asks for its time as one (`TrafficLP.wait`). An
    ``idle_cap`` timer is one of aiperf's idle-gap watchdogs, which
    `drop_idle_cap_timers` cuts off: one due past the cutoff asks the clock
    for the cutoff at most and is dropped there without firing, whenever it
    was armed.
    """

    def __init__(
        self, delay: float, callback, phase_deadline: bool = False, idle_cap: bool = False
    ) -> None:
        self._clock = clock()
        self._at = self._clock.now() + max(0.0, delay)
        self._phase_deadline = phase_deadline
        self._wait = None
        self.cancelled = False
        self._cut = False  # past an idle-cap cutoff: dropped at its `_at`, not fired
        if idle_cap:
            if (cutoff := _IDLE_STATE["cutoff"]) is not None and self._at > cutoff:
                self._at, self._cut = cutoff, True
            _IDLE_CAP[self] = None
        asyncio.ensure_future(self._run(callback))

    async def _run(self, callback) -> None:
        try:
            while not self.cancelled and self._clock.now() < self._at:
                self._wait = self._clock.wait(self._at, self._phase_deadline)
                await self._wait
        finally:
            _IDLE_CAP.pop(self, None)
        if not (self.cancelled or self._cut):
            callback()

    def cut_off(self, cutoff: float) -> None:
        """Never fire past `cutoff`: one due later asks the clock for `cutoff` at
        most and is dropped there."""
        if self.cancelled or self._at <= cutoff:
            return
        self._at, self._cut = cutoff, True
        if self._wait is not None:  # resolved at once; `_run` asks again for `_at`
            self._clock.withdraw(self._wait)

    def cancel(self) -> None:
        self.cancelled = True
        _IDLE_CAP.pop(self, None)
        if self._wait is not None:
            self._clock.withdraw(self._wait)


def idle_drop_hold_s() -> float:
    """`IDLE_DROP_HOLD_ENV`'s simulated seconds, `IDLE_DROP_HOLD_S` when unset."""
    raw = os.environ.get(IDLE_DROP_HOLD_ENV, "")
    hold = IDLE_DROP_HOLD_S if raw == "" else float(raw)
    if not (math.isfinite(hold) and hold >= 0.0):
        raise ValueError(f"{IDLE_DROP_HOLD_ENV} is {raw!r}: a hold is finite and >= 0")
    return hold


def credits_completed() -> None:
    """Every credit of this client run is complete: its idle-cap timers may go."""
    _IDLE_STATE["credits_complete"] = True


def drop_idle_cap_timers(hold: float = 0.0) -> int:
    """Cut off every idle-cap timer, live or armed later, at the clock's now +
    `hold`: one due later asks the clock for that at most and is dropped there,
    one due earlier fires as before; how many live ones it cut. Only once the
    credits are complete (`credits_completed`): an idle-gap watchdog then shifts
    timers of a phase that is over, so it moves no request, and cutting it off
    lets the run end once every LP is idle, or at the cutoff, instead of at its
    last watchdog (300 s after the last response at agentx's
    ``--trace-idle-gap-cap-seconds``); never later than without the cut."""
    if not _IDLE_STATE["credits_complete"]:
        raise RuntimeError(
            "idle-cap timers are dropped only once every credit of the client run "
            "is complete"
        )
    cutoff = clock().now() + hold
    _IDLE_STATE["cutoff"] = cutoff
    timers = [t for t in _IDLE_CAP if t._at > cutoff and not t.cancelled]
    for timer in timers:
        timer.cut_off(cutoff)
    return len(timers)


class _FallsThroughToAsyncio(type):
    """A name ``ClockAsyncio`` does not override resolves to the real ``asyncio``."""

    def __getattr__(cls, name):
        return getattr(asyncio, name)


class ClockAsyncio(metaclass=_FallsThroughToAsyncio):
    """``asyncio`` for the phase runner: ``wait_for`` times out on the clock, and
    every other name passes through to the real ``asyncio``. Callers that reach
    it beyond the cancel drain include the accelerated-warmup methods' own
    ``wait_for`` calls."""

    @staticmethod
    async def wait_for(aw, timeout: float):
        task = asyncio.ensure_future(aw)
        expired = []
        deadline = ClockTimer(timeout, lambda: expired.append(task.cancel()))
        try:
            return await task
        except asyncio.CancelledError:
            if expired:
                raise TimeoutError from None
            raise
        finally:
            deadline.cancel()


def fixed_uuid4() -> uuid.UUID:
    """``uuid4`` for ``aiperf.cli_runner``: a fixed benchmark id, so the cache-bust
    marker, and with it every prompt's token count, repeats from run to run."""
    return uuid.UUID(int=0)
