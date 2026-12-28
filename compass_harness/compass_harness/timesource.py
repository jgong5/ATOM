# SPDX-License-Identifier: MIT
"""Simulated stand-ins for the wall-clock reads aiperf's results depend on.

The package's import hook rebinds ``time`` in the phase lifecycle and the
agentic replay strategy to ``SimTime``, and ``uuid4`` in the CLI runner to
``fixed_uuid4``. ``SimTime`` is also the ``MonotonicClock`` of the router and
of the worker's content stamps. Nothing here imports aiperf: the hook loads
this module while ``aiperf.timing.phase.runner`` is still importing.
"""

import asyncio
import uuid

from compass.core.carriers import EPOCH_NS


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
    """``time`` for the modules the hook rebinds, and the clock the credit router
    hands each phase's lifecycle and issuer: only the calls they make."""

    @staticmethod
    def time_ns() -> int:
        return sim_ns(clock().now())

    perf_counter_ns = now_ns = time_ns

    @staticmethod
    def wall_ns_at(perf_ns: int) -> int:
        return perf_ns  # `perf_counter_ns` is on the wall axis already

    @staticmethod
    def monotonic() -> float:
        return clock().now()


class ClockTimer:
    """A one-shot ``callback`` at clock time now + ``delay``, like ``loop.call_later``.

    Its clock wait is withdrawn on ``cancel``, so a dropped timer never asks
    the clock for time; ``cancel`` leaves the task waiting to end itself. One
    still pending when aiperf finishes ends cancelled at the ``+inf`` grant,
    its callback never run (`TrafficLP.finish`). A ``phase_deadline`` asks for
    its time as one (`TrafficLP.wait`).
    """

    def __init__(self, delay: float, callback, phase_deadline: bool = False) -> None:
        self._clock = clock()
        self._at = self._clock.now() + max(0.0, delay)
        self._phase_deadline = phase_deadline
        self._wait = None
        self.cancelled = False
        asyncio.ensure_future(self._run(callback))

    async def _run(self, callback) -> None:
        while not self.cancelled and self._clock.now() < self._at:
            self._wait = self._clock.wait(self._at, self._phase_deadline)
            await self._wait
        if not self.cancelled:
            callback()

    def cancel(self) -> None:
        self.cancelled = True
        if self._wait is not None:
            self._clock.withdraw(self._wait)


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
