# SPDX-License-Identifier: MIT
"""A ``LoopScheduler`` whose delayed work fires on the Compass clock, and a
replay barrier whose per-trace idle cap times out on it.

Imported only after ``aiperf.timing.phase.runner`` has executed (by the
package's import hook, or by the strategy plugin aiperf loads lazily), never
from the package ``__init__``.

Under ``COMPASS_HARNESS_AIPERF_START`` (`compass_harness.aiperf_start`) each
fired timer's task carries its order in aiperf's issue (`aiperf_start.ORIGIN`):
a timer a cap released to now, ``(0, n)`` by the order the caps released them,
as aiperf's ``call_soon`` runs them; one due at its own time ``(1, at, armed)``.
Unset, no task carries one.
"""

import asyncio
import contextvars
import heapq
import itertools
import math

from aiperf.common.loop_scheduler import LoopScheduler
from aiperf.timing.replay_dependencies import ReplayBarrierCoordinator

from compass_harness import aiperf_start
from compass_harness.timesource import ClockTimer

#: The order the scheduler fired the timer whose task is running, across every
#: scheduler: a fired timer's task, and the tasks it starts, read it. The
#: traffic LP under ``COMPASS_HARNESS_SEND_ORDER=aiperf`` stamps one instant's
#: sends in it (`compass_harness.traffic_lp.TrafficLP.send`); under the start
#: model it reads `aiperf_start.ORIGIN` instead.
FIRE_ORDER: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "compass_fire_order", default=None
)
_FIRED = itertools.count()


class _Timer:
    """A pending entry in ``LoopScheduler._handles`` that fires at clock time ``at``.

    ``LoopScheduler`` calls ``cancel`` as it drops the timer. ``armed`` is its
    arming order; ``release`` the order a cap released it to now in, or None.
    """

    __slots__ = ("armed", "at", "cancel", "release")

    def __init__(self, at: float, cancel) -> None:
        self.at, self.cancel = at, cancel
        self.armed = self.release = None

    def when(self) -> float:
        return self.at


class ClockPacedLoopScheduler(LoopScheduler):
    """``LoopScheduler`` whose pacing calls wait on ``clock``, never on the event loop's timers.

    ``clock`` is bound before the first phase runner is built. It has
    ``now()``, the current time in seconds, ``wait(t)``, a future resolved once
    the clock reaches ``t``, and ``withdraw(fut)``, which drops a wait, so it
    asks the clock for nothing, and resolves it now. The driver waits for the
    earliest pending timer; a timer armed or capped earlier than that wait, or
    any timer's cancel, withdraws it, and the driver reads its timers again.

    The driver takes the earliest pending timer, the first armed among equals,
    from a heap of the timers armed, so a wake does not read every pending
    timer; a timer that fired or was cancelled keeps its entry until it reaches
    the top, and the heap empties once no timer is pending.
    """

    clock = None

    def __init__(self, *args, **kwargs) -> None:
        if self.clock is None:
            raise RuntimeError(
                "Compass clock not bound: set ClockPacedLoopScheduler.clock "
                "before aiperf builds a phase runner."
            )
        super().__init__(*args, **kwargs)
        self._clock = self.clock
        self._driver: asyncio.Task | None = None
        # While the driver waits on the clock: the time it waits for, and the wait.
        self._wait: tuple[float, asyncio.Future] | None = None
        # (at, arming order, timer) of every timer armed, a heap.
        self._queue: list[tuple[float, int, _Timer]] = []
        self._armed = itertools.count()
        # Under COMPASS_HARNESS_AIPERF_START: the caps' release order, else None.
        self._released = itertools.count() if aiperf_start.enabled() else None

    def schedule_later(self, delay_sec, coro, *, group_id=None):
        if delay_sec <= 0:
            return self.execute_async(coro, group_id=group_id)
        timer = _Timer(self._clock.now() + delay_sec, self._wake)
        handle_id = self._track_handle_and_return_id(timer, coro, group_id=group_id)
        timer.armed = next(self._armed)
        heapq.heappush(self._queue, (timer.at, timer.armed, timer))
        if self._driver is None or self._driver.done():
            self._driver = self._loop.create_task(self._drive())
        self._wake(timer.at)
        return handle_id

    def _wake(self, before: float = -math.inf) -> None:
        """Withdraw the driver's clock wait if it waits for a time past ``before``
        (any wait, by default), so the driver reads its timers again."""
        if self._wait is not None and self._wait[0] > before:
            self._clock.withdraw(self._wait[1])
            self._wait = None

    def _wall_clock(self, *args, **kwargs):
        raise NotImplementedError(
            "ClockPacedLoopScheduler refuses absolute-time scheduling: "
            "schedule_at and schedule_at_perf_* read the wall clock."
        )

    schedule_at = schedule_at_perf_sec = schedule_at_perf_ns = _wall_clock

    def cap_pending_delay(self, max_delay_sec):
        return self._advance(max_delay_sec, lambda handle_id: True)

    def cap_pending_delay_for_group(self, group_id, max_delay_sec):
        return self._advance(
            max_delay_sec,
            lambda handle_id: self._handle_groups.get(handle_id) == group_id,
        )

    def _advance(self, max_delay_sec, selected) -> float:
        """Move the selected timers earlier together, so the first is due ``max_delay_sec`` from now."""
        if max_delay_sec < 0:
            raise ValueError("max_delay_sec must be non-negative")
        timers = [
            t for handle_id, (t, _) in self._handles.items() if selected(handle_id)
        ]
        if not timers:
            return 0.0
        shift = min(t.at for t in timers) - self._clock.now() - max_delay_sec
        if shift <= 0:
            return 0.0
        now = self._clock.now()
        for t in timers:
            t.at -= shift
            # Under COMPASS_HARNESS_AIPERF_START, a timer advanced to now (to a
            # rounding of it) is due now, as aiperf's call_soon has it, in the
            # order the caps release them.
            if self._released is not None and max_delay_sec == 0 and t.at <= now + 1e-9:
                t.at = now
                if t.release is None:
                    t.release = next(self._released)
        self._queue = [(t.at, armed, t) for _, armed, t in self._queue]
        heapq.heapify(self._queue)
        self._wake(self._clock.now() + max_delay_sec)
        return shift

    def _earliest(self) -> tuple:
        """The pending ``(timer, coro)`` due first, and among equals the first armed."""
        while True:
            _, _, timer = self._queue[0]
            # The heap keeps `timer` alive, so no other object holds its id.
            entry = self._handles.get(id(timer))
            if entry is not None:
                return entry
            heapq.heappop(self._queue)

    async def _drive(self) -> None:
        # Its clock wait is withdrawn, never cancelled: the clock holds that wait.
        while self._handles:
            timer, coro = self._earliest()
            if timer.at > self._clock.now():
                self._wait = (timer.at, self._clock.wait(timer.at))
                await self._wait[1]
                self._wait = None
            else:
                # Its task copies the context here, so it reads its fire order,
                # and under the start model its order in aiperf's issue.
                token = FIRE_ORDER.set(next(_FIRED))
                origin = None
                if self._released is not None:
                    origin = aiperf_start.ORIGIN.set(
                        (0, timer.release)
                        if timer.release is not None
                        else (1, timer.at, timer.armed)
                    )
                try:
                    self._safe_callback([timer], coro)
                finally:
                    if origin is not None:
                        aiperf_start.ORIGIN.reset(origin)
                    FIRE_ORDER.reset(token)
            await asyncio.sleep(0)
        self._queue.clear()


class ClockReplayBarrierCoordinator(ReplayBarrierCoordinator):
    """``ReplayBarrierCoordinator`` whose per-trace idle cap times out on the Compass clock."""

    def _arm_root_idle_watchdog(self, root_id, state) -> None:
        """Upstream's idle recheck of one trace's tree, on the Compass clock
        instead of ``loop.call_later``."""
        cap = self._root_idle_gap_cap_seconds
        if (
            cap is None
            or cap < 0
            or self._scheduler is None
            or state.idle_watchdog is not None
        ):
            return
        state.idle_watchdog = ClockTimer(
            0.0 if state.idle_cap_expired else cap,
            lambda: self._enforce_root_idle_cap(root_id),
        )
