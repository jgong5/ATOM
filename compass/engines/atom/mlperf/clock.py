# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""asyncio on the traffic LP's clock: the event loop the client's session runs on.

`ClockLoop` is an asyncio event loop whose ``time()`` is the clock, so the
agentic strategy's ``loop.call_later`` delays and timeouts fall at simulated
times. Its idle point is the clock call: where asyncio would block in its
selector until its next timer, with nothing ready, the loop asks its
`transport` for the clock's next event instead (`transport.idle`), no later
than its earliest essential timer, with its earliest bound as a daemon
deadline, and the transport hands the released stream events to the session
before the timers due at that time run. A wait on the real clock never
happens: the selector is polled, never waited on.

Every timer is one the plugin knows (`TIMERS`): a tool delay is essential,
it sends a turn; a turn timeout, the session's idle guard and an
``asyncio.wait_for`` bound are daemon deadlines, which fire only once
essential work reaches them and keep no LP running past the run's end. Any
other timer is refused, so a new one at a bumped pin is classified, not
guessed. Timers due at one time run in the order they were set, as a
simulated clock gives many of them one time where the real one gives none.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import selectors

ESSENTIAL = "essential"
DAEMON = "daemon"
#: Each timer the client sets, by its callback's module and qualified name.
TIMERS = {
    "inference_endpoint.load_generator.agentic_inference_strategy:"
    "AgenticInferenceStrategy._issue_turn_now_safely": ESSENTIAL,
    "inference_endpoint.load_generator.agentic_inference_strategy:"
    "AgenticInferenceStrategy._handle_timeout": DAEMON,
    "inference_endpoint.load_generator.session:"
    "BenchmarkSession._fire_endpoint_response_idle_timeout": DAEMON,
    "asyncio.timeouts:Timeout._on_timeout": DAEMON,
}


def timer_kind(callback) -> str:
    fn = getattr(callback, "__func__", callback)
    name = f"{getattr(fn, '__module__', '?')}:{getattr(fn, '__qualname__', repr(fn))}"
    try:
        return TIMERS[name]
    except KeyError:
        raise RuntimeError(
            f"the MLPerf client set a timer the plugin does not know: {name}; "
            "classify it in compass/engines/atom/mlperf/clock.py TIMERS"
        ) from None


class _Timer(asyncio.TimerHandle):
    """A timer ordered by its time, then by when it was set."""

    __slots__ = ("kind", "order")

    def __init__(self, when, order, kind, callback, args, loop, context) -> None:
        super().__init__(when, callback, args, loop, context)
        self.order, self.kind = order, kind

    def __lt__(self, other) -> bool:
        return (self._when, self.order) < (other._when, other.order)

    def live(self) -> bool:
        return self._scheduled and not self._cancelled


class _PolledSelector(selectors.DefaultSelector):
    """The loop's selector, never waited on: a select that would block is the
    loop's idle point, the clock call."""

    def __init__(self) -> None:
        super().__init__()
        self.loop: ClockLoop | None = None

    def select(self, timeout=None):
        if timeout is None or timeout > 0:
            self.loop._idle()
        return super().select(0)


class ClockLoop(asyncio.SelectorEventLoop):
    """An event loop on `transport`'s clock: ``transport.now`` its time and
    ``transport.idle(t, t_daemon)`` its idle point, which returns once the
    clock has moved to an event, to `t`, or to `t_daemon`."""

    def __init__(self, transport) -> None:
        selector = _PolledSelector()
        super().__init__(selector)
        selector.loop = self
        self.transport = transport
        #: While the session takes a stream event: that event's arrival.
        self.arrival: float | None = None
        self._order = itertools.count()
        self._heaps = {ESSENTIAL: [], DAEMON: []}

    def time(self) -> float:
        return self.transport.now

    def reading(self) -> float:
        """The time the client reads: the clock, or a taken event's arrival."""
        return self.transport.now if self.arrival is None else self.arrival

    def call_at(self, when, callback, *args, context=None):
        self._check_closed()
        kind = timer_kind(callback)
        timer = _Timer(when, next(self._order), kind, callback, args, self, context)
        heapq.heappush(self._scheduled, timer)
        timer._scheduled = True
        heapq.heappush(self._heaps[kind], timer)
        return timer

    def _earliest(self, kind: str) -> float:
        heap = self._heaps[kind]
        while heap and not heap[0].live():
            heapq.heappop(heap)
        return heap[0].when() if heap else math.inf

    def _idle(self) -> None:
        self.arrival = None
        self.transport.idle(self._earliest(ESSENTIAL), self._earliest(DAEMON))
