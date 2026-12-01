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
#: The simulated seconds the drop waits after the credits complete; default
#: `IDLE_DROP_HOLD_S`. 0 drops them at once.
IDLE_DROP_HOLD_ENV = "COMPASS_HARNESS_IDLE_DROP_HOLD_S"
#: The default hold: the run keeps its simulated series that long past its
#: credits complete, so each minute of a real run's Prometheus collection past
#: its own credits complete has the simulated run's series beside it (the M3.1
#: reals' longest, TGT3's, needs 95 s).
IDLE_DROP_HOLD_S = 120.0
#: The live idle-cap timers (`ClockTimer(idle_cap=True)`: aiperf's per-trace
#: and global idle-gap watchdogs), an ordered set.
_IDLE_CAP: dict = {}
#: Whether this client run's credits are all complete (`credits_completed`),
#: and whether its idle-cap timers are dropped (`drop_idle_cap_timers`).
_IDLE_STATE = {"credits_complete": False, "dropped": False}


class ClockTimer:
    """A one-shot ``callback`` at clock time now + ``delay``, like ``loop.call_later``.

    Its clock wait is withdrawn on ``cancel``, so a dropped timer never asks
    the clock for time. The task waiting is never cancelled. A
    ``phase_deadline`` asks for its time as one (`TrafficLP.wait`). An
    ``idle_cap`` timer is one of aiperf's idle-gap watchdogs, which
    `drop_idle_cap_timers` cancels; one armed after that drop asks the clock
    for nothing and never fires.
    """

    def __init__(
        self, delay: float, callback, phase_deadline: bool = False, idle_cap: bool = False
    ) -> None:
        self._clock = clock()
        self._at = self._clock.now() + max(0.0, delay)
        self._phase_deadline = phase_deadline
        self._wait = None
        self.cancelled = False
        if idle_cap and _IDLE_STATE["dropped"]:
            self.cancelled = True
            return
        if idle_cap:
            _IDLE_CAP[self] = None
        asyncio.ensure_future(self._run(callback))

    async def _run(self, callback) -> None:
        try:
            while not self.cancelled and self._clock.now() < self._at:
                self._wait = self._clock.wait(self._at, self._phase_deadline)
                await self._wait
        finally:
            _IDLE_CAP.pop(self, None)
        if not self.cancelled:
            callback()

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


def drop_idle_cap_timers() -> int:
    """Cancel every live idle-cap timer and refuse later ones; how many it
    cancelled. Only once the credits are complete (`credits_completed`): an
    idle-gap watchdog then shifts timers of a phase that is over, so it moves
    no request, and dropping it lets the run end once every LP is idle instead
    of at its last watchdog (300 s after the last response at agentx's
    ``--trace-idle-gap-cap-seconds``)."""
    if not _IDLE_STATE["credits_complete"]:
        raise RuntimeError(
            "idle-cap timers are dropped only once every credit of the client run "
            "is complete"
        )
    _IDLE_STATE["dropped"] = True
    timers = list(_IDLE_CAP)
    for timer in timers:
        timer.cancel()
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
