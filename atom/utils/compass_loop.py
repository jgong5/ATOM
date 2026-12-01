# SPDX-License-Identifier: MIT
"""The frontend LP's tokenizer station: thread-pool jobs on the simulated clock.

Tokenization runs for real, for its result, and is charged a modelled duration
for its time. A `Station` is a multi-server FIFO over that charged time: job k,
submitted at ``t_k``, starts at ``s_k = max(t_k, earliest free server)`` and
completes at ``c_k = s_k + its charged service``. Jobs are placed in submission
order, whatever order their real threads finish in. `SimExecutor` also runs its
service jobs for real one at a time, in submission order, so a side effect two
jobs at one instant share, such as the request id each `Sequence` draws, follows
the station's order and not the threads'.

`SimExecutor` is the event loop's default executor. From `SimExecutor.start_run`
on, `classify` sorts every job by name: `SERVICE_JOBS` are service jobs on
the station; ``Queue.get`` is a wait job passed straight through, since a
channel event completes it and zero simulated time is right; anything else is
refused, so a job ATOM later adds to the pool is reported, not timed as free.
A service job's result reaches its coroutine at ``c_k``, through ``call_at``.

A thread serving a station job reads the clock as the job's start plus the
service charged so far (`atom.utils.clock.current_job_time`).

A frontend output thread has a width-1 detokenization station of its own:
handling one released frame is one job, from `LPRuntime.handed_over` to its
next `LPRuntime.back_at_wait_point`, charged by the `wrap_decode` calls it
makes. Callbacks it posts with ``call_soon_threadsafe`` run at its completion.
A `wrap_encode` or `wrap_decode` call on the event loop thread, such as the
final decode of a non-streaming completion, advances the LP clock instead, once
every open service job is placed: a job's result due inside the call runs when
it ends, whatever wall time the job's thread takes.

With ``COMPASS_TOKENIZER_GIL=1`` (`GIL_ENV`) the station also keeps one
interpreter lock. The work a job is charged as holding it (`charge` with
``gil``: the segment tokenizer's own work, `wrap_segment`, and its
stored-prefix search) follows the job's other work, and the event loop's own
charges hold it from the loop's clock; each such section takes the first gap
in the lock that holds it. The law's encode terms stay parallel: the fast
tokenizer's ``encode_batch``, which ``encode`` calls too, releases the lock.
#752 DeepSeek-V4.1 Cell A v2: replaying the records' client against ATOM's API
server with a fake engine, on CPU, takes a 485-request burst at 26-35 requests
a second as the records do, mostly in the segment tokenizer's Python work
(35 a second with it off); on the records' bursts, priced by the host law,
this lock gives on average within -12..+9% of their ms a request where a
prompt's history is not yet stored, against -60..-70% without it.

`CompassEventLoop` is the frontend's event loop in a simulated run: its
``time()`` is the installed `LPRuntime`'s clock, so every timer is on LP time,
timers due at one instant fire in the order they were set, and its selector is
the frontend's idle point. Idle with nothing to read, it
asks for time with `next_event`: its earliest essential timer as ``t``, its
earliest daemon timer (`DAEMON_TIMERS`) as ``t_daemon``. While a released
request is unread or a station job is open it only waits on its sockets, and
warns once, naming what it waits for, if no socket event ends that wait within
``diag_s`` wall seconds. Its select returns nothing only once ``time()`` has
reached the caller's timeout, or once it ends `SimExecutor.placed`'s wait. The
``+inf`` grant ends the run: from then on ``time()`` runs on from the run's last
LP time at wall rate. A uvicorn server on the loop is asked to exit, as a signal
would ask it, and shuts down with nothing pending; with none, the loop cancels
its timers and stops. Over a clock connection with a socket, it waits for the
grant and its own sockets at once, so HTTP that reaches a frontend already in its run without a stamp, such
as atomesh's worker registration at startup, is served while the grant is out.
A timer such a request sets earlier than the time asked for fires at the grant;
a daemon one, such as uvicorn's keep-alive timeout, keeps the run alive no more
than any other daemon timer. A cross-LP send such a handler makes is refused
(`LPRuntime.stamp_send`).
asyncio's retry of a listening socket whose accept ran out of file
descriptors waits on the wall, not on the LP clock (`CompassEventLoop._serve_again_on_wall`).
A SIGINT or SIGTERM ends the run as the ``+inf`` grant does, at the LP clock,
and `CompassEventLoop.stopped` names it; uvicorn then cancels the requests still
open rather than wait for them, since only a grant would finish them. A loop
built in the main thread takes both with ``add_signal_handler``, so one wakes it
from a wait for the grant over a socket; uvicorn, which catches them while it
serves and raises a caught one again once it has shut down, raises it into that
handler, so ``uvicorn.run`` returns. Closing the loop puts back the handlers it
found.
`HttpChannel` is the inline receive of HTTP requests.
"""

import asyncio
import bisect
import collections
import contextlib
import contextvars
import heapq
import itertools
import json
import logging
import math
import os
import queue
import select
import selectors
import signal
import sys
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial

from atom.compass.carriers import (
    cancel_seq,
    relay_service,
    relay_stamp,
    stamp_events,
    tracestate_jitter,
    with_relay_stamp,
)
from atom.utils import clock
from atom.utils.clock import DIAG_S, job

logger = logging.getLogger("atom")


#: ``1``: a station keeps one interpreter lock (`Station`'s ``gil``); unset,
#: empty or ``0``: none.
GIL_ENV = "COMPASS_TOKENIZER_GIL"
#: How long a station's lock remembers its sections behind the latest one taken,
#: and how often (in sections taken) it forgets the older ones.
GIL_KEEP_S = 60.0
GIL_PRUNE_EVERY = 4096
#: ``1`` (with `GIL_ENV`): the forced switch (`Station.hold`); unset, empty or
#: ``0``: a loop section waits for a gap that holds it, as before.
GIL_SWITCH_ENV = "COMPASS_TOKENIZER_GIL_SWITCH"


class Refused(Exception):
    """An operation the simulation declines; ``args[0]`` is ``(source, name)``."""


class Station:
    """A FIFO with `width` servers, over the service time its jobs are charged."""

    def __init__(
        self, width: int, diag_s: float = DIAG_S, gil: bool = False, switch: bool = False
    ) -> None:
        if width < 1:
            raise ValueError(f"a station needs at least one server, got {width}")
        self.diag_s = diag_s
        self.cv = threading.Condition()
        # One row per job: [submitted, charged, done, start, completion, of
        # the charged the part that holds the interpreter lock, of that the
        # part a forced switch cannot preempt].
        self.jobs: list[list] = []
        self.free = [float("-inf")] * width  # min-heap of server free times
        self.final = 0  # jobs[:final] are placed
        # With `gil`: the one interpreter lock, as its busy intervals in time
        # order; each locked section takes the first gap that fits it.
        self.gil = gil
        self.gil_busy: list[tuple[float, float]] = []
        self.gil_sections = 0
        # With `switch` (COMPASS_TOKENIZER_GIL_SWITCH=1, `hold`): the lock's
        # sections, [start, end, job (-1 the loop), preemptible], in time order;
        # `moved` hears of a placed job whose completion a forced switch moved;
        # `forced` says whether the last `hold` forced one.
        self.switch = gil and switch
        self.sections: list[list] = []
        self.moved = None
        self.forced = False

    def enqueue(self, t: float) -> int:
        with self.cv:
            self.jobs.append([t, 0.0, False, None, None, 0.0, 0.0])
            return len(self.jobs) - 1

    def charge(self, k: int, d: float, gil: bool = False, preempt: bool = True) -> None:
        """Charge job k `d` seconds; with `gil` under the interpreter lock,
        which a forced switch may preempt unless `preempt` is False (a C call
        that keeps the lock). Every locked charge made now is Python bytecode
        whose lock-keeping C calls take ~1 ms at most: the segment tokenizer's
        own work (`wrap_segment`) and its stored-prefix search (#3720 item 49)."""
        with self.cv:
            self.jobs[k][1] += d
            if gil:
                self.jobs[k][5] += d
                if not preempt:
                    self.jobs[k][6] += d

    def hold(self, t: float, d: float) -> float:
        """The event loop's own `d` seconds from `t` under the interpreter
        lock; returns their end. With `switch`, CPython's forced switch: a loop
        that finds no gap holding them within ``sys.getswitchinterval()`` of
        `t` takes the lock then (a waiter sets the drop request after one
        interval and the holder drops it at its next bytecode boundary), or at
        the end of a holder that cannot be preempted (a C call that keeps the
        lock, or another loop section), splitting the preemptible job section
        it lands in; the job sections after it move back as the one lock
        needs, and each job whose last section moved completes that much later
        (`moved`)."""
        with self.cv:
            if self.switch:
                return self._hold_switch(t, d)
            return self._locked(t, d)

    def held_at(self, t: float) -> bool:
        """Whether a locked section covers `t`."""
        with self.cv:
            if self.switch:
                return any(a <= t < b for a, b, *_ in self.sections)
            i = bisect.bisect_right(self.gil_busy, (t, math.inf))
            return i > 0 and self.gil_busy[i - 1][1] > t

    def _first_fit(self, t: float, d: float) -> tuple[float, int]:
        """`switch`: the first start from `t` where `d` seconds fit between the
        lock's sections, and the index a section starting there goes in."""
        secs, start, i = self.sections, t, 0
        while i < len(secs) and secs[i][1] <= start:
            i += 1
        while i < len(secs) and secs[i][0] < start + d:
            start = max(start, secs[i][1])
            i += 1
        return start, i

    def _section(self, t: float, d: float, owner: int, preempt: bool) -> float:
        """`switch`: a section of `d` seconds from `t` in the lock's first gap
        that holds it; returns its end. Sections that ended `GIL_KEEP_S` before
        `t` are dropped every `GIL_PRUNE_EVERY`."""
        self.gil_sections += 1
        if self.gil_sections % GIL_PRUNE_EVERY == 0:
            self.sections = [x for x in self.sections if x[1] > t - GIL_KEEP_S]
        start, i = self._first_fit(t, d)
        self.sections.insert(i, [start, start + d, owner, preempt])
        return start + d

    def _hold_switch(self, t: float, d: float) -> float:
        si = sys.getswitchinterval()
        self.forced = False
        start, _ = self._first_fit(t, d)
        if start - t <= si:
            return self._section(t, d, -1, False)
        at = t + si
        moved = True
        while moved:  # past every holder that cannot be preempted at `at`
            moved = False
            for a, b, owner, preempt in self.sections:
                if a <= at < b and (owner < 0 or not preempt):
                    at, moved = b, True
        if start <= at:  # a gap came first
            return self._section(t, d, -1, False)
        self.forced = True
        kept, later = [], []
        for x in self.sections:
            if x[1] <= at:
                kept.append(x)
            elif x[0] < at:  # the preemptible section it lands in: split
                kept.append([x[0], at, x[2], x[3]])
                later.append([at, x[1], x[2], x[3]])
            else:
                later.append(x)
        kept.append([at, at + d, -1, False])
        cursor, ends = at + d, {}
        for x in later:
            a = max(x[0], cursor)
            x[1], x[0] = a + (x[1] - x[0]), a
            cursor = x[1]
            ends[x[2]] = max(ends.get(x[2], -math.inf), x[1])
        self.sections = kept + later
        for k, end in ends.items():
            row = self.jobs[k] if k >= 0 else None
            if row is not None and row[4] is not None and end > row[4]:
                try:  # its server is free that much later too
                    self.free[self.free.index(row[4])] = end
                    heapq.heapify(self.free)
                except ValueError:
                    pass
                row[4] = end
                if self.moved is not None:
                    self.moved(k, end)
        return at + d

    def _locked(self, t: float, d: float) -> float:
        """Take the lock for `d` seconds in its first gap from `t` that holds
        them; returns their end. Touching sections merge. Every
        `GIL_PRUNE_EVERY` sections, those that ended `GIL_KEEP_S` before `t`
        are dropped: no section starts that long before the loop's clock."""
        busy = self.gil_busy
        self.gil_sections += 1
        if self.gil_sections % GIL_PRUNE_EVERY == 0:
            j = bisect.bisect_left(busy, (t - GIL_KEEP_S, -math.inf))
            del busy[: max(j - 1, 0)]
        i = bisect.bisect_left(busy, (t, -math.inf))
        start = t
        if i > 0 and busy[i - 1][1] > start:
            start = busy[i - 1][1]
        while i < len(busy) and busy[i][0] < start + d:
            start = max(start, busy[i][1])
            i += 1
        lo, hi, end = i, i, start + d
        section = (start, end)
        if i > 0 and busy[i - 1][1] == start:
            lo, section = i - 1, (busy[i - 1][0], end)
        if i < len(busy) and busy[i][0] == end:
            hi, section = i + 1, (section[0], busy[i][1])
        busy[lo:hi] = [section]
        return end

    def finish(self, k: int) -> range:
        """Job k is done; returns the jobs this placed, in submission order."""
        with self.cv:
            self.jobs[k][2] = True
            first = self.final
            while self.final < len(self.jobs) and self.jobs[self.final][2]:
                row = self.jobs[self.final]
                row[3] = max(row[0], heapq.heappop(self.free))
                row[4] = row[3] + row[1]
                if self.gil and row[5] > 0:
                    # Its own work first, then its locked share where it fits.
                    if self.switch:
                        row[4] = self._section(
                            row[4] - row[5], row[5], self.final, row[6] <= 0
                        )
                    else:
                        row[4] = self._locked(row[4] - row[5], row[5])
                heapq.heappush(self.free, row[4])
                self.final += 1
            self.cv.notify_all()
            return range(first, self.final)

    def start_of(self, k: int) -> float:
        """Job k's start; blocks until every earlier job is placed."""
        with self.cv:
            if not self.cv.wait_for(lambda: self.final >= k, self.diag_s):
                logger.warning(
                    "station job %d waits for job %d, which is not placed yet after "
                    "%s wall seconds; still waiting",
                    k,
                    self.final,
                    self.diag_s,
                )
                if (rt := clock.installed()) is not None:
                    rt.diagnostics += 1
                self.cv.wait_for(lambda: self.final >= k)
            s = self.jobs[k][3]
            return max(self.jobs[k][0], self.free[0]) if s is None else s

    def time_in_job(self, k: int) -> float:
        with self.cv:
            return self.start_of(k) + self.jobs[k][1]

    def completion(self, k: int) -> float | None:
        """Job k's completion, or ``None`` until it is placed."""
        with self.cv:
            return self.jobs[k][4]

    def unresolved(self) -> bool:
        with self.cv:
            return self.final < len(self.jobs)


#: Service jobs by function name: a request's tokenization, a chat request's
#: media preparation (`atom.compass.run` prices its images), a `/metrics`
#: scrape's render, which charges nothing, and a chat request's template render
#: (``apply_chat_template``, or ``_prepare_prompt``'s render and tokenize for
#: ``/v1/messages`` and ``/v1/responses``), which the API server hands to a
#: thread and which charges what its encode calls charge.
SERVICE_JOBS = frozenset(
    {
        "do_preprocess",
        "_prepare_multimodal_inputs",
        "AtomMetricsExporter.render",
        "apply_chat_template",
        "_prepare_prompt",
    }
)
#: Service jobs by module and qualified name, for names too common to match
#: bare: OpenTelemetry's tracer setup and flush, which the API server's lifespan
#: hands to a thread as it starts and as it leaves, and which charge nothing.
#: The frontend's run begins at its loop's first select, before the lifespan.
MODULE_SERVICE_JOBS = frozenset(
    {"atom.observability.tracing.initialize", "atom.observability.tracing.shutdown"}
)


def _job(fn):
    """`fn`, or the function `asyncio.to_thread` runs when `fn` is its
    ``partial(Context.run, func, ...)``."""
    if (
        isinstance(fn, partial)
        and getattr(fn.func, "__qualname__", "") == "Context.run"
    ):
        fn = fn.args[0]
    return fn


def job_name(fn) -> str:
    """`fn`'s qualified name, or that of the function `asyncio.to_thread` runs
    when `fn` is its ``partial(Context.run, func, ...)``."""
    fn = _job(fn)
    return getattr(fn, "__qualname__", repr(fn))


def classify(fn) -> str:
    """``service``, ``wait`` or ``refuse``: the job registry, by qualified name."""
    name = job_name(fn)
    if name in SERVICE_JOBS or name.rpartition(".")[2] in SERVICE_JOBS:
        return "service"
    if f"{getattr(_job(fn), '__module__', None)}.{name}" in MODULE_SERVICE_JOBS:
        return "service"
    if name == "Queue.get":
        return "wait"
    return "refuse"


class SimExecutor(ThreadPoolExecutor):
    """The loop's default executor; its jobs run in simulated time from `start_run`."""

    def __init__(self, loop, max_workers: int | None = None):
        super().__init__(max_workers)
        self.loop = loop
        self.station: Station | None = None
        self.passthrough = 0  # wait jobs in flight
        self.refusals: list[str] = []  # run-summary reasons, ``executor:<name>``
        self.settle: dict[int, partial | None] = {}  # finished, not yet placed
        self.done = queue.SimpleQueue()  # (k, settle) from the serving thread
        self.serial = ThreadPoolExecutor(1)  # service jobs, in submission order
        self.placing: asyncio.Future | None = None  # `placed`'s wait
        # COMPASS_HTTP_INTAKE_UVLOOP_STEPS: job -> its bare name, kept only once
        # the loop charges the steps those jobs' results resume (`uv_step_s`).
        self.kinds: dict[int, str] = {}
        # COMPASS_HTTP_INTAKE_UVLOOP_BYTES: job -> its request's body bytes.
        self.body_bytes: dict[int, int] = {}
        # COMPASS_TOKENIZER_GIL_SWITCH=1: each placed job's completion timer and
        # callback, so a forced switch can move it (`_moved`).
        self.timers: dict[int, tuple] = {}

    async def placed(self) -> None:
        """On the loop: until the loop is idle at the LP clock now, every service
        job submitted by then placed and nothing else due by now left to run, so
        whatever else runs at this instant has run, however its awaits fell
        against the wall (`CompassSelector.select` ends the wait). Two waits
        open at once (turns and uvloop polls on one loop) share one."""
        if self.placing is None or self.placing.done():
            self.placing = self.loop.create_future()
        await self.placing

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.serial.shutdown(wait, cancel_futures=cancel_futures)
        super().shutdown(wait, cancel_futures=cancel_futures)

    def start_run(self) -> None:
        """Freeze the width: the pool's, less the wait jobs resident now."""
        self.station = Station(
            self._max_workers - self.passthrough,
            gil=(os.environ.get(GIL_ENV) or "0") == "1",
            switch=(os.environ.get(GIL_SWITCH_ENV) or "0") == "1",
        )
        if self.station.switch:
            self.station.moved = self._moved

    def _moved(self, k: int, end: float) -> None:
        """A forced switch moved placed job k's completion to `end`."""
        got = self.timers.get(k)
        if got is None:
            return
        handle, done = got
        if not handle.cancelled():
            handle.cancel()
            self.timers[k] = (self.loop.call_at(end, done), done)

    def submit(self, fn, /, *args, **kwargs) -> Future:
        kind = "wait" if self.station is None else classify(fn)
        if kind == "refuse":
            name = job_name(fn)
            self.refusals.append(f"executor:{name}")
            raise Refused(("executor", name))
        if kind == "wait":
            self.passthrough += 1
            cf = super().submit(fn, *args, **kwargs)
            cf.add_done_callback(lambda _: self.loop.call_soon_threadsafe(self._waited))
            return cf
        k = self.station.enqueue(self.loop.time())
        per = getattr(self.loop, "uv_bytes_d", None)
        if getattr(self.loop, "uv_step_s", None) is not None or per is not None:
            self.kinds[k] = job_name(fn).rpartition(".")[2]
        if per is not None:
            held = _UV_BODY_BYTES.get()
            self.body_bytes[k] = held[0] if held else 0
        out = Future()
        self.serial.submit(self._serve, k, partial(fn, *args, **kwargs), out)
        return out

    def _waited(self) -> None:
        self.passthrough -= 1

    def _serve(self, k: int, fn, out: Future) -> None:
        settle = None  # a job cancelled before it started is skipped, as the pool does
        if out.set_running_or_notify_cancel():
            job.cur = (self.station, k)
            try:
                settle = partial(out.set_result, fn())
            except BaseException as e:  # noqa: BLE001 - the coroutine gets it
                settle = partial(out.set_exception, e)
            finally:
                job.cur = None
        self.done.put((k, settle))
        self.loop.call_soon_threadsafe(self.place)

    def place(self, wait: bool = False) -> None:
        """On the loop thread: place the jobs whose threads are done, so a placed
        job's timer is set before the clock moves; with `wait`, until none is
        open, warning for a job whose thread takes ``diag_s`` wall seconds."""
        while (wait and self.station.unresolved()) or not self.done.empty():
            try:
                k, settle = self.done.get(timeout=self.station.diag_s if wait else None)
            except queue.Empty:
                logger.warning(
                    "an event-loop charge waits for station job %d, open after "
                    "%s wall seconds; still waiting",
                    self.station.final,
                    self.station.diag_s,
                )
                clock.installed().diagnostics += 1
                k, settle = self.done.get()
            self.settle[k] = settle
            for j in self.station.finish(k):
                done = self.settle.pop(j)
                step = self._uv_step(j)
                if done is not None and step:
                    handle = self.loop.call_at(self.station.completion(j), self._step_then, j, step, done)
                    if self.station.switch:  # COMPASS_TOKENIZER_GIL_SWITCH: `_moved` can move it
                        self.timers[j] = (handle, partial(self._step_then, j, step, done))
                elif done is not None:
                    handle = self.loop.call_at(self.station.completion(j), done)
                    if self.station.switch:
                        self.timers[j] = (handle, done)

    def _uv_step(self, j: int) -> float:
        """The loop's charge for the step job `j`'s result resumes, under
        ``COMPASS_HTTP_INTAKE_UVLOOP_STEPS`` (`CompassEventLoop.uv_step_s`), and
        at the tokenizer-result step under ``COMPASS_HTTP_INTAKE_UVLOOP_BYTES``
        d x per_byte_s x its request's body bytes; 0.0 for any other job or
        with both unset."""
        name, share = self.kinds.pop(j, None), getattr(self.loop, "uv_step_s", None)
        per, nbytes = getattr(self.loop, "uv_bytes_d", None), self.body_bytes.pop(j, 0)
        if (share is None and per is None) or name not in UV_STEP_JOBS:
            return 0.0
        step = UV_STEP_JOBS[name]
        out = share[step] if share is not None else 0.0
        if per is not None and step == 1:  # COMPASS_HTTP_INTAKE_UVLOOP_BYTES' d
            out += per * nbytes
        return out

    def _step_then(self, j: int, d: float, done) -> None:
        """At step job `j`'s completion: the step it resumes takes a turn on
        the loop (`CompassEventLoop.turn`), ordered by when its job completed,
        in which its own `d` seconds are charged and its result resumes it, so
        the resumed coroutine runs up to its next await before the next step's
        charge starts, as one ready callback runs before the next."""

        async def step():
            async with self.loop.turn((self.loop.time(), j)):
                charge(d)
                done()

        self.loop.create_task(step())

    def idle(self) -> bool:
        """The loop is idle at the LP clock now: end `placed`'s wait, if there
        is one and every service job is placed; returns whether it ended one."""
        if self.placing is None or self.station.unresolved():
            return False
        placing, self.placing = self.placing, None
        if not placing.done():
            placing.set_result(None)
        return True


def charge(d: float, gil: bool = False, preempt: bool = True) -> None:
    """Charge `d` to this thread's station job; with none open, in the run, the
    caller is the clock owner and advances the LP clock by `d`, on an event
    loop only once every open service job is placed, so one that completes
    inside the charge is not late. `advance_to` refuses any other thread before
    it places anything, so the loop's jobs are placed only on its own thread."""
    cur = getattr(job, "cur", None)
    if cur is not None:
        if preempt:
            cur[0].charge(cur[1], d, gil)
        else:
            cur[0].charge(cur[1], d, gil, preempt)
        return
    rt = clock.installed()
    if rt is not None and rt.in_run:
        loop = rt.loop if threading.current_thread() is rt.owner else None
        station = loop.executor.station if loop is not None else None
        if station is not None:
            loop.executor.place(wait=True)
            if station.gil:  # the loop's work holds the interpreter lock
                rt.advance_to(station.hold(rt.now, d))
                return
        rt.advance_to(rt.now + d)


#: Whether this thread is inside a `wrap_encode` call, which charges the backend
#: calls its ``encode`` makes.
_in_encode = threading.local()
#: The ids the ``encode_batch`` calls this thread charged returned, over which a
#: segment tokenizer call's own work is charged.
_encoded = threading.local()


def _price(rate, tokens: int) -> float:
    """Seconds `rate`, a kind of call's term in a ``host`` entry's
    ``tokenizer``, charges a call of `tokens` tokens: ``fixed_s + tokens /
    tokens_per_s``, ``fixed_s`` alone with no ``tokens_per_s``; 0 with no
    `rate`."""
    if rate is None:
        return 0.0
    return rate["fixed_s"] + tokens / rate.get("tokens_per_s", math.inf)


def wrap_encode(encode, rate):
    """`encode`, charging the current job `_price` of `rate`, a ``host`` entry's
    ``tokenizer.encode``."""

    def charged(*args, **kwargs):
        _in_encode.on = True
        try:
            ids = encode(*args, **kwargs)
        finally:
            _in_encode.on = False
        charge(_price(rate, len(ids)))
        return ids

    return charged


def wrap_encode_batch(encode_batch, one, several):
    """A fast tokenizer backend's ``encode_batch``, charging the current job
    `_price` over the ids of all the encodings it returns, of `one`, the
    ``tokenizer.encode`` term, for one encoding, and of `several`, the
    ``tokenizer.encode_batch`` term, for more; a call made inside a
    `wrap_encode` call is that call's to charge."""

    def charged(*args, **kwargs):
        encodings = encode_batch(*args, **kwargs)
        if not getattr(_in_encode, "on", False):
            tokens = sum(len(e.ids) for e in encodings)
            _encoded.ids = getattr(_encoded, "ids", 0) + tokens
            charge(_price(one if len(encodings) == 1 else several, tokens))
        return encodings

    return charged


def wrap_segment(encode_cached, rate):
    """The segment tokenizer call, charging its own work: `_price` of `rate`, a
    ``tokenizer.segment``, over the ids its ``encode_batch`` calls returned."""

    def charged(*args, **kwargs):
        _encoded.ids = 0
        got = encode_cached(*args, **kwargs)
        charge(_price(rate, _encoded.ids), gil=True)
        return got

    return charged


def wrap_decode(decode, rate):
    """`decode`, charging the current job `_price` of `rate`, a ``host`` entry's
    ``tokenizer.decode``. A decode of a token count outside the term's
    ``tokens`` is charged nothing and is a run-summary reason
    ``tokenizer:decode ...`` naming them."""
    lo, hi = (rate or {}).get("tokens", (0, math.inf))

    def charged(ids, *args, **kwargs):
        if lo <= len(ids) <= hi:
            charge(_price(rate, len(ids)))
        elif (rt := clock.installed()) is not None:
            rt.refusals.append(
                f"tokenizer:decode of {len(ids)} tokens, outside the {lo} to "
                f"{hi} tokens its decode was fitted on"
            )
        return decode(ids, *args, **kwargs)

    return charged


#: Timers that do not keep the run alive, by the qualified name of their
#: callback or of a coroutine on the stack that scheduled them: the API
#: server's periodic jobs (metrics refresh, collector watch), uvicorn's server
#: tick and its keep-alive timeout.
DAEMON_TIMERS = frozenset(
    {
        "_periodic",
        "Server.main_loop",
        "H11Protocol.timeout_keep_alive_handler",
        "HttpToolsProtocol.timeout_keep_alive_handler",
    }
)


def _is_daemon(callback) -> bool:
    if getattr(callback, "__qualname__", None) in DAEMON_TIMERS:
        return True
    f = sys._getframe(2)  # the caller of `call_at`
    while f is not None and f.f_code.co_qualname not in DAEMON_TIMERS:
        f = f.f_back
    return f is not None


class _Timer(asyncio.TimerHandle):
    """A timer that fires after every timer set before it for the same instant.

    asyncio's heap orders timers by deadline alone, so on a clock where many
    share one, two would fire in whatever order the rest of the heap left them,
    a cancelled timer it still holds included.
    """

    __slots__ = ("order",)
    _orders = itertools.count()

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.order = next(_Timer._orders)

    def __lt__(self, other) -> bool:
        return (self._when, self.order) < (other._when, other.order)


#: The signals that stop a simulated server, as they stop a real one.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
#: What asyncio calls to serve a listening socket again once an accept that ran
#: out of file descriptors took it off the loop (`CompassEventLoop._serve_again_on_wall`).
_START_SERVING = asyncio.selector_events.BaseSelectorEventLoop._start_serving


class CompassEventLoop(asyncio.SelectorEventLoop):
    """The frontend's event loop on its LP clock; uvicorn's ``loop`` in a simulated run."""

    def __init__(self) -> None:
        self.rt = clock.installed()
        if self.rt is None:
            raise RuntimeError(
                "CompassEventLoop runs on an LP clock; install the frontend's "
                "LPRuntime with atom.utils.clock.install first"
            )
        self.daemon = weakref.WeakSet()  # the daemon timers scheduled
        # listening socket -> its pending wall-clock `_start_serving` retry
        self.serving_again: dict = {}
        # Requests read, not handed over: (channel, seq) -> (arrival, wake-up,
        # when its body is in, once it is read).
        self.held: dict[
            tuple[str, int], tuple[float, asyncio.Future, asyncio.Future]
        ] = {}
        # Requests woken and waiting for their turn, a heap of (order, turn);
        # `_give_turns` gives one turn at a time, and the request holds it
        # until it is counted handled, so the app gets them in that order.
        self.turns: list[tuple[tuple, asyncio.Future]] = []
        # Whether the interpreter lock held back the last intake charged on
        # this loop (`HttpChannel`, under COMPASS_HTTP_INTAKE_ORDER=lock), and
        # by how long (``lock_readdone`` reads it).
        self.starved = False
        self.starved_s = 0.0
        # Hooks that say when released requests' bodies are in (`hand_over`).
        self.accepts: list = []
        self.giving: asyncio.Task | None = None
        self.turn_over: asyncio.Future | None = None
        # COMPASS_HTTP_INTAKE_UVLOOP: the requests with reads still to make
        # (`UvRead`), and the task that runs the poll phases (`_polls`).
        self.reads: list = []
        self.polling: asyncio.Task | None = None
        # COMPASS_HTTP_INTAKE_UVLOOP_STEPS: the two later steps' loop seconds
        # (`SimExecutor._uv_step`), set by the first HTTP request's channel.
        self.uv_step_s: tuple[float, float] | None = None
        # COMPASS_HTTP_INTAKE_UVLOOP_BYTES: d x per_byte_s, the seconds a body
        # byte costs at the tokenizer-result step, set alike.
        self.uv_bytes_d: float | None = None
        # Under it, a released request not yet read holds the loop's idle
        # point (`unread_holds`).
        self.uv_unread = intake_uvloop()
        # Per output thread: its width-1 station, its open job, and the callbacks
        # that job posted.
        self.detok = threading.local()
        self.ended = None  # at the +inf grant: (last LP time, wall time() then)
        super().__init__(CompassSelector(self))
        self.executor = SimExecutor(self)
        self.set_default_executor(self.executor)
        self.rt.loop = self
        self.stopped = None  # the signal that stopped the run, by name
        # After the run's end: uvicorn's server it asked to exit, and what a
        # stop signal then did, ``{"signal", "cancelled"}`` (`stop_run`).
        self.server = None
        self.after_end = None
        self.handlers_before = {}  # each stop signal's handler before this loop's
        if threading.current_thread() is threading.main_thread():
            for sig in STOP_SIGNALS:
                self.handlers_before[sig] = signal.getsignal(sig)
                self.add_signal_handler(sig, self.stop_run, sig)

    def time(self) -> float:
        if self.ended is None:
            return self.rt.read_clock()
        return self.ended[0] + super().time() - self.ended[1]

    def finish(self, end: float) -> None:
        """The run ended at LP time `end`: at the ``+inf`` grant, or at a stop."""
        self.ended = (end, super().time())
        self._write_to_self()  # so the select that got the grant reports an fd
        for task in asyncio.all_tasks(self):
            coro = task.get_coro()
            if getattr(coro, "__qualname__", None) == "Server.serve":  # uvicorn's
                server = self.server = coro.cr_frame.f_locals["self"]
                server.should_exit = True
                if self.stopped is not None:  # what is open, only a grant finishes
                    server.config.timeout_graceful_shutdown = 0
                return
        for h in self._scheduled:
            h.cancel()
        self.stop()

    def stop_run(self, sig: int) -> None:
        """Signal `sig` ends the run at the LP clock. After the run's end, with
        uvicorn shutting down, it cancels the requests uvicorn still serves, as
        uvicorn's own graceful timeout would: the ``+inf`` grant, a stop's
        elsewhere, left them open, and no grant can finish them now, so uvicorn
        would wait on them for ever and the frontend never hand in
        (`after_end` names the signal and how many it cancelled). Before the
        run, nothing."""
        if self.rt.in_run:
            self.stopped = signal.Signals(sig).name
            self.rt.end_run()
            self.finish(self.rt.now)
        elif self.ended is not None and self.server is not None:
            open_ = [t for t in self.server.server_state.tasks if not t.done()]
            if open_:  # uvicorn raises a caught signal again once it has left
                name = signal.Signals(sig).name
                self.after_end = {"signal": name, "cancelled": len(open_)}
            for task in open_:
                task.cancel(msg="the run ended at the +inf grant; a stop signal came")

    def job_begin(self, arrival: float) -> None:
        """A thread took a released frame: handling it is one job on its station."""
        d = self.detok
        if not hasattr(d, "station"):
            d.station, d.due = Station(1), collections.deque()
        d.k, d.posted = d.station.enqueue(arrival), []
        job.cur = (d.station, d.k)

    def job_end(self) -> None:
        """The thread is back at its wait point: its job's callbacks run at completion."""
        d = self.detok
        posted = getattr(d, "posted", None)
        if posted is None:
            return
        job.cur = d.posted = None
        d.station.finish(d.k)
        d.due.append(posted)
        c = d.station.completion(d.k)
        super().call_soon_threadsafe(self.call_at, c, self._post, d.due)

    def _post(self, due) -> None:
        # Each timer takes the oldest job's callbacks, so a thread's jobs post
        # theirs in completion order.
        for callback, args in due.popleft():
            self.call_soon(callback, *args)

    def call_soon_threadsafe(self, callback, *args, context=None):
        posted = getattr(self.detok, "posted", None)
        if posted is None:
            return super().call_soon_threadsafe(callback, *args, context=context)
        posted.append((callback, args))

    def call_at(self, when, callback, *args, context=None):
        # asyncio's own, with a `_Timer`: `call_later` and `asyncio.sleep` come here.
        if when is None:
            raise TypeError("when cannot be None")
        self._check_closed()
        if getattr(callback, "__func__", None) is _START_SERVING:
            return self._serve_again_on_wall(
                when - self.time(), callback, args, context
            )
        handle = _Timer(when, callback, args, self, context)
        heapq.heappush(self._scheduled, handle)
        handle._scheduled = True
        if _is_daemon(callback):
            self.daemon.add(handle)
        return handle

    def _serve_again_on_wall(self, delay, callback, args, context) -> asyncio.Handle:
        """asyncio's `_start_serving` after `delay` wall seconds, not on the LP clock.

        asyncio takes a listening socket whose accept ran out of file
        descriptors off the loop and serves it again a second later, once for
        each accept that failed (a whole backlog, 2048 under uvicorn). That
        pause is the host's, not the run's: on the LP clock it would wait for
        time the loop does not ask for while the request the accept is to take
        in is released and unread, and the listener would never come back.
        One retry per socket stands for them all.
        """
        sock = args[1]
        if (pending := self.serving_again.get(sock)) is not None:
            return pending
        handle = self.serving_again[sock] = asyncio.Handle(
            callback, args, self, context
        )

        def serve() -> None:
            self.serving_again.pop(sock, None)
            if not handle.cancelled():
                handle._run()

        def due() -> None:
            with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
                self.call_soon_threadsafe(serve)

        timer = threading.Timer(max(delay, 0.0), due)
        timer.daemon = True
        timer.start()
        return handle

    def close(self) -> None:
        super().close()  # gives each stop signal its default handler
        for sig, handler in self.handlers_before.items():
            if handler is not None:  # None: not installed from Python
                signal.signal(sig, handler)
        if self.stopped is None:
            self.rt.close()

    def hand_over(self) -> bool:
        """Once every released request has been read, each one's body to its
        end, wake the released ones in the order they are ready
        (`HttpChannel`), then ``(arrival, seq)``; returns whether any was woken."""
        rt = self.rt
        with rt.lock:
            if any(rt.unread[ch] for ch, _ in self.held):
                return False
            out = [
                (ready, a, seq, ch)
                for (ch, seq), (a, _, ready) in self.held.items()
                if rt.is_released(ch, seq)
            ]
        for accept in self.accepts:  # COMPASS_HTTP_INTAKE_READ=ps (`HttpChannel._accept_ps`)
            accept(self)
        if not all(ready.done() for ready, *_ in out):
            return False
        for *_, seq, ch in sorted((r.result(), a, s, c) for r, a, s, c in out):
            self.held.pop((ch, seq))[1].set_result(None)
        if out:
            self._write_to_self()  # so the select that woke them reports an fd
        return bool(out)

    @contextlib.asynccontextmanager
    async def turn(self, order: tuple):
        """Hold a woken request's turn: wait until `_give_turns` gives it, and
        end it on leaving. `order` places it among the requests waiting."""
        mine = self.create_future()
        heapq.heappush(self.turns, (order, mine))
        if self.giving is None:
            self.giving = self.create_task(self._give_turns())
        try:
            await mine
            yield
        finally:
            if mine.done() and not mine.cancelled() and not self.turn_over.done():
                self.turn_over.set_result(None)

    async def _give_turns(self) -> None:
        """Give the waiting requests their turns one at a time, each to the
        first in order once the loop is idle at its instant (`SimExecutor.placed`):
        every request released by then woken and waiting, so one released
        while others wait takes its place among them; every station job
        placed, since the clock may not pass a job's completion before it is;
        and the request before it gone as far as it can at this instant, or
        their tokenizer jobs reach the station in the wall order their awaits
        fall in."""
        try:
            while self.turns:
                await self.executor.placed()
                _, turn = self.next_turn()
                if turn.done():  # its request was cancelled waiting
                    continue
                self.turn_over = self.create_future()
                turn.set_result(None)
                await self.turn_over
        finally:
            self.giving = None

    async def uv_read(self, read: "UvRead") -> None:
        """Under ``COMPASS_HTTP_INTAKE_UVLOOP=1``: wait until the poll phases
        (`_polls`) have made `read`'s reads, its last one included."""
        self.reads.append(read)
        if self.polling is None:
            self.polling = self.create_task(self._polls())
        await read.done

    async def _polls(self) -> None:
        """The poll phases of a uvloop loop's iterations: each once the loop is
        idle at its instant (`SimExecutor.placed`), so every request released
        by then is waiting and every coroutine step due by then has run (the
        ready phase before it). One phase makes each waiting request's reads
        (`uv_reads`: one of at most `UV_READ_BYTES` while its body is larger
        than the h11 mark, its app taking each in the ready phase between), in
        turn order (`UvRead.key`), each charged as it is made: the phase is the
        loop's, nothing else runs inside it. The requests it read to their end
        go on together once it has ended, in that order; a station job that
        completes inside it resumes its request after it, as a real loop runs
        the callbacks that came during a poll phase in the ready phase that
        follows it. A request released inside a phase is read in the next.

        A request on a new connection is read only once a poll phase has
        accepted it, one connection a phase, the first waiting in turn order
        (router-connect order), and a later phase reads it: libuv's server
        stream takes one ``uv__accept`` a poll event (libuv 1.52 stream.c
        :507-532), and uvloop runs ``connection_made``, which starts reading,
        from the ready queue (handles/basetransport.pyx:24-28, :153). An accept
        is charged nothing: the iterations it waits for are the loop's other
        work. A request on an established connection is read in the next phase.
        A phase waits for the step turns open or due (`SimExecutor._step_then`)
        to end, as a real loop runs its whole ready phase between polls."""
        try:
            phase = 0
            while self.reads:
                await self.executor.placed()
                # The ready phase runs to its end first: every step turn
                # (COMPASS_HTTP_INTAKE_UVLOOP_STEPS) due by now, one at a time.
                while self.giving is not None:
                    await self.executor.placed()
                # a request cancelled while it waited makes no more reads
                self.reads = [r for r in self.reads if not r.done.cancelled()]
                phase += 1
                waiting = sorted(self.reads, key=lambda r: r.key)
                pending = [r for r in waiting if r.new and r.accepted is None]
                if pending:
                    pending[0].accepted = phase
                ended = []
                for read in waiting:
                    if read.new and (read.accepted is None or read.accepted >= phase):
                        continue
                    for n in uv_reads(read.left) or [0]:
                        read.charge(read, n)
                        read.first = False
                        read.left -= n
                    if read.left <= 0:
                        ended.append(read)
                for read in ended:
                    self.reads.remove(read)
                    if not read.done.done():
                        read.done.set_result(None)
        finally:
            self.polling = None

    def next_turn(self) -> tuple:
        """Take the next waiting turn off `turns`: the first in order, or under
        ``COMPASS_HTTP_INTAKE_ORDER=lock`` (`INTAKE_ORDER_ENV`), while the
        station's interpreter lock is held at this instant
        (`Station.held_at`), the first as sent, by ``(arrival, seq)``, of those
        not ordered after every other (a cancel's). Under ``lock_readdone``, the
        first as sent only while the loop is starved: the lock held its last
        intake charge back by more than the interpreter's switch interval
        (`starved_s` against ``sys.getswitchinterval()``, CPython's 5 ms by
        default: a thread that wants the lock gets it within one interval of
        one holder, so a longer wait means a queue of holders ahead of it);
        the first in order otherwise, a lock a tokenizer section holds at this
        instant included."""
        station = self.executor.station
        order = intake_order()
        if order == "lock_readdone":
            as_sent = (
                station is not None
                and station.gil
                and (
                    getattr(self, "starved_s", 0.0) > sys.getswitchinterval()
                    or getattr(self, "forced", False)
                )
            )
        else:
            as_sent = (
                order == "lock"
                and station is not None
                and station.gil
                and (station.held_at(self.time()) or (getattr(self, "starved", False) and intake_read() in ("ps", "ps_heads")))
            )
        if as_sent:
            sent = [i for i, (order, _) in enumerate(self.turns) if order[0] < math.inf]
            if sent:
                i = min(sent, key=lambda j: self.turns[j][0][1:3])
                got, self.turns[i] = self.turns[i], self.turns[-1]
                self.turns.pop()
                heapq.heapify(self.turns)
                return got
        return heapq.heappop(self.turns)

    def handing_over(self) -> bool:
        """Whether a released request waits to be woken: the loop is not idle
        at this instant until `hand_over` has woken every one, so the set it
        orders is all that is released when the clock moves on."""
        rt = self.rt
        with rt.lock:
            return any(rt.is_released(ch, seq) for ch, seq in self.held)

    def unread(self) -> tuple[int, str] | None:
        """The released request with the lowest seq not yet read, as
        ``(seq, channel)``, or ``None``."""
        rt = self.rt
        with rt.lock:
            return min(
                ((seq, ch) for ch, got in rt.unread.items() for seq in got),
                default=None,
            )

    def unread_holds(self) -> bool:
        """Under ``COMPASS_HTTP_INTAKE_UVLOOP=1``, whether a released request
        is not yet read, so the loop is not idle at this instant: a poll
        phase or a turn that `SimExecutor.placed` lets go on finds every
        request released by then waiting, as `_polls` and `_give_turns` state,
        however late on the wall the sender's socket brought its bytes (the
        router stamps a request as it places it and writes it afterwards, so
        the clock can release it first). Without it (the turn path) it holds
        nothing, as before."""
        return self.uv_unread and self.unread() is not None


class CompassSelector(selectors.DefaultSelector):
    """The loop's one blocking point: a socket wait, or a next-event request."""

    def __init__(self, loop: CompassEventLoop) -> None:
        super().__init__()
        self.loop = loop
        # The wait the loop cannot ask time through: (what, wall time to warn
        # at, or None once warned). It outlives the selects an fd event ends.
        self.stall = None
        self.end = 0.0  # the LP clock when the request out was sent

    def select(self, timeout=None):
        loop, rt = self.loop, self.loop.rt
        if not rt.in_run:  # before the run, or after the +inf grant
            ran = loop.executor.station is not None
            if rt.now == math.inf and loop.ended is None and ran:
                # A stop's +inf grant answered a TAR the loop's own charge
                # asked in its run, not a select's request: it ends the run as
                # that grant would.
                loop.finish(rt.before_inf if rt.before_inf is not None else rt.now)
            return super().select(timeout)
        if loop.executor.station is None:
            loop.executor.start_run()
        station = loop.executor.station
        # `timeout` is in time() units: it expires on the LP clock.
        deadline = math.inf if timeout is None else loop.time() + max(timeout, 0)
        while True:
            loop.hand_over()
            ready = super().select(0)
            if ready or loop.time() >= deadline:
                return ready
            # A positive timeout: nothing is ready or due, the loop is idle now.
            if (
                not loop.handing_over()
                and not loop.unread_holds()
                and loop.executor.idle()
            ):
                return ready
            if rt.inline_pending() or station.unresolved():
                # The LP clock stands still here: only an fd event ends the wait.
                unread = loop.unread()
                what = (
                    f"released {unread[1]} seq {unread[0]} is unread"
                    if unread
                    else (
                        f"station job {station.final} is open"
                        if station.unresolved()
                        else "a released request is read and not handled"
                    )
                )
                wall = time.monotonic()
                if self.stall is None or self.stall[0] != what:
                    self.stall = (what, wall + rt.diag_s)
                warn_at = self.stall[1]
                ready = super().select(None if warn_at is None else warn_at - wall)
                if ready:
                    return ready
                if warn_at is not None:
                    logger.warning(
                        "%s: event loop has had no fd event for %s wall seconds "
                        "while %s; still waiting",
                        rt.me,
                        rt.diag_s,
                        what,
                    )
                    rt.diagnostics += 1
                    self.stall = (what, None)
                continue
            self.stall = None
            if not rt.asked:
                t = t_daemon = math.inf
                for h in loop._scheduled:
                    if h.cancelled():
                        continue
                    if h in loop.daemon:
                        t_daemon = min(t_daemon, h.when())
                    else:
                        t = min(t, h.when())
                if not hasattr(rt.conn, "fileno"):
                    end = rt.now
                    if self._granted(end, rt.next_event(t, t_daemon)):
                        return super().select(0)
                    continue
                self.end = rt.now
                rt.ask_next_event(t, t_daemon)
            waiting = select.poll()
            for fd in (self, rt.conn):
                waiting.register(fd, select.POLLIN)
            polled = {fd for fd, _ in waiting.poll()}
            if rt.conn.fileno() in polled and self._granted(self.end, rt.take_grant()):
                return super().select(0)

    def _granted(self, end: float, g: float) -> bool:
        """Whether grant `g` is ``+inf``, which ends the run at LP time `end`."""
        if g != math.inf:
            return False
        self.loop.finish(end)
        return True


#: The API server's endpoints that hand a request to the engine.
GENERATION_PATHS = frozenset(
    ("/v1/completions", "/v1/chat/completions", "/v1/messages", "/v1/responses")
)
#: The order released requests take their turns in (`HttpChannel`): ``body``,
#: the default, smallest body (plus intake jitter) first; ``send``, as sent;
#: ``lock``, ``body``'s while the interpreter lock is free at a turn and as sent
#: while it is held (`CompassEventLoop.next_turn`); ``lock_readdone``, ``body``'s
#: (under ``COMPASS_HTTP_INTAKE_READ=ps``, read completion) unless the lock held
#: the loop's last intake charge back by more than the interpreter's switch
#: interval, and as sent while it does.
INTAKE_ORDER_ENV = "COMPASS_HTTP_INTAKE_ORDER"
INTAKE_ORDERS = ("body", "send", "lock", "lock_readdone")
#: ``ps``: a released request's body is in (the time its turn is ordered by,
#: `HttpChannel._accept_ps`) as the frontend reads a burst: it takes the
#: requests' heads in one at a time, as sent, ``fixed_s`` each, and reads the
#: bodies it has taken in together, sharing one loop's ``1 / per_byte_s`` bytes
#: a second; unset or empty, each body is in at its own ``fixed_s + bytes x
#: per_byte_s`` from its arrival, as before. ``ps_heads``: as ``ps``, but a
#: request's head is read with the bodies, not before them: each request's own
#: ``fixed_s + bytes x per_byte_s`` shares the loop from its arrival
#: (`HttpChannel._accept_ps`).
INTAKE_READ_ENV = "COMPASS_HTTP_INTAKE_READ"
INTAKE_READS = ("own", "ps", "ps_heads")


def intake_read() -> str:
    """`INTAKE_READ_ENV`'s model, ``own`` when unset or empty; ``ps`` and
    ``ps_heads`` are the others; any other value is refused."""
    read = os.environ.get(INTAKE_READ_ENV) or "own"
    if read not in INTAKE_READS:
        raise ValueError(
            f"{INTAKE_READ_ENV}={read!r}; it takes one of {', '.join(INTAKE_READS)}"
        )
    return read


#: ``1``: each HTTP channel a router feeds keeps that router's connection pool
#: to this instance (`RouterPool`) on the LP clock and marks each stamped
#: request as sent on a new or an established connection (`HttpChannel`), in
#: the simulated intake stamps as ``conn`` (`atom.compass.run.stamp_router_conn`).
#: A diagnostic until the frontend loop's accept model reads the marks: it
#: charges nothing, and unset nothing changes.
ROUTER_POOL_ENV = "COMPASS_ROUTER_POOL"
#: atomesh's client to its workers (atom/mesh/src/app_context.rs `with_client`,
#: :356-357): an idle connection is dropped after 50 s (`pool_idle_timeout`),
#: and at most 500 are kept idle a host (`pool_max_idle_per_host`).
ROUTER_POOL_IDLE_S, ROUTER_POOL_MAX_IDLE = 50.0, 500
#: ATOM's API server closes a keep-alive connection idle this long, its
#: ``--timeout-keep-alive`` default (api_server.py ``main``), when not given.
SERVER_KEEP_ALIVE_DEFAULT_S = 5.0


def router_pool() -> bool:
    """Whether `ROUTER_POOL_ENV` is ``1``."""
    return (os.environ.get(ROUTER_POOL_ENV) or "0") == "1"


def server_keep_alive(argv=None) -> float:
    """The seconds this API server keeps an idle connection open: its last
    ``--timeout-keep-alive`` (``serve`` puts its own first and ATOM's arguments
    after it, so the last one is the one argparse keeps), else ATOM's default."""
    argv = sys.argv if argv is None else argv
    out = SERVER_KEEP_ALIVE_DEFAULT_S
    for i, a in enumerate(argv):
        if a == "--timeout-keep-alive" and i + 1 < len(argv):
            out = float(argv[i + 1])
        elif a.startswith("--timeout-keep-alive="):
            out = float(a.split("=", 1)[1])
    return out


#: ``auto``: a point simulated on its own starts with the router pool to its
#: prefill instance in the state its record's earlier traffic left it
#: (`router_pool_seed`: every client request of the record's segments sent
#: before the point's first send, replayed through `RouterPool`'s rule), the
#: record and point named by `ROUTER_POOL_SEED_RECORD_ENV` and
#: `ROUTER_POOL_SEED_POINT_ENV`; workload history from the record itself, as a
#: warm cache would be. It seeds the HTTP channel's pool (``COMPASS_ROUTER_POOL=1``'s,
#: else the uvloop intake's own) at its first request; a relayed channel's pool
#: is not seeded. Unset, empty or ``0``: an empty pool, as before. For a 1P
#: record's points that do not simulate the traffic before them themselves.
ROUTER_POOL_SEED_ENV = "COMPASS_ROUTER_POOL_SEED"
ROUTER_POOL_SEED_RECORD_ENV = "COMPASS_ROUTER_POOL_SEED_RECORD"
ROUTER_POOL_SEED_POINT_ENV = "COMPASS_ROUTER_POOL_SEED_POINT"


def router_pool_seed_spec() -> tuple[str, str] | None:
    """``(record dir, point)`` under ``COMPASS_ROUTER_POOL_SEED=auto``, None when
    it is unset, empty or ``0``; refused for another value or without both."""
    value = os.environ.get(ROUTER_POOL_SEED_ENV) or "0"
    if value == "0":
        return None
    if value != "auto":
        raise ValueError(f"{ROUTER_POOL_SEED_ENV}={value!r}; it takes 0 or auto")
    record = os.environ.get(ROUTER_POOL_SEED_RECORD_ENV) or ""
    point = os.environ.get(ROUTER_POOL_SEED_POINT_ENV) or ""
    if not record or not point:
        raise ValueError(
            f"{ROUTER_POOL_SEED_ENV}=auto needs {ROUTER_POOL_SEED_RECORD_ENV} and {ROUTER_POOL_SEED_POINT_ENV}"
        )
    return record, point


def _record_requests(art) -> list[tuple[int, int]]:
    """``(send ns, first token ns)`` of every request in one segment's client
    export `art` (``profile_export_raw.jsonl[.gz]`` for the send on the client's
    monotonic clock, ``profile_export.jsonl`` for the time to first token; a
    request with none is busy to its end)."""
    import gzip
    from pathlib import Path

    art = Path(art)
    ttft = {}
    for line in open(art / "profile_export.jsonl"):
        x = json.loads(line)
        m = x["metadata"]
        ttft[m["conversation_id"], m["turn_index"], m.get("benchmark_phase")] = (
            x.get("metrics", {}).get("time_to_first_token") or {}
        ).get("value")
    raw = art / "profile_export_raw.jsonl.gz"
    opener = (lambda: gzip.open(raw, "rt")) if raw.exists() else (lambda: open(art / "profile_export_raw.jsonl"))
    out = []
    with opener() as f:
        for line in f:
            x = json.loads(line)
            m = x["metadata"]
            t = ttft.get((m["conversation_id"], m["turn_index"], m.get("benchmark_phase")))
            dur = t * 1e6 if t else (m["request_end_ns"] - m["request_start_ns"])
            out.append((x["start_perf_ns"], x["start_perf_ns"] + int(dur)))
    return out


def router_pool_seed(
    record, point: str, idle_s: float = 50.0, max_idle: int = 500
) -> list[tuple[float, int]]:
    """The idle connections the router's pool to a 1P record's prefill instance
    held at segment `point`'s first send, replaying every client request of the
    record's segments (each a directory with ``artifacts/profile_export_raw.
    jsonl[.gz]``) sent before it, in send order, by `RouterPool`'s rule: a
    request takes the connection idled most recently that has been idle no
    longer than `idle_s` (atomesh's 50 s; the served server never closes one),
    else a new one; a connection is busy from the request's send to its first
    token (an upper bound of prefill's answer, M3.1 item 52's replay) and goes
    back idle then unless `max_idle` are idle. Returns ``(idle since, relative
    to that first send, s, <= 0; connection)``, most recent last, connections
    numbered -1, -2, ... in connect order."""
    from pathlib import Path

    reqs, first = [], None
    for art in sorted(Path(record).glob("*/artifacts")):
        if not any((art / n).exists() for n in ("profile_export_raw.jsonl.gz", "profile_export_raw.jsonl")):
            continue
        got = _record_requests(art)
        if art.parent.name == point and got:
            first = min(s for s, _ in got)
        reqs += got
    if first is None:
        raise ValueError(f"router pool seed: no segment {point!r} with client exports under {record}")
    reqs.sort()
    idle: list[tuple[float, int]] = []
    busy: list[tuple[float, int]] = []
    opened = 0

    def release(upto: float) -> None:
        while busy and busy[0][0] <= upto:
            end, conn = heapq.heappop(busy)
            if len(idle) < max_idle:
                bisect.insort(idle, (end, conn))

    for start, end in reqs:
        if start >= first:
            break
        t = start / 1e9
        release(t)
        conn = None
        while idle:
            since, c = idle.pop()
            if t - since <= idle_s:
                conn = c
                break
        if conn is None:
            opened += 1
            conn = -opened
        heapq.heappush(busy, (end / 1e9, conn))
    t0 = first / 1e9
    release(t0)
    return [(since - t0, conn) for since, conn in idle if t0 - since <= idle_s]


class RouterPool:
    """The connection pool atomesh's HTTP client keeps to one worker (reqwest
    0.12 over hyper-util 0.1.21's legacy client), on the LP clock.

    A request the router sends at `t` takes the connection idled most recently
    that is still open and idle no longer than `idle_s` (pool.rs
    ``IdlePopper::pop``: ``Vec::pop`` from the idle list, dropping closed
    entries and ones past the timeout, ``Expiration::expires`` = idle strictly
    longer than it). With none, the client connects (client.rs
    ``one_connection_for``: the checkout races a connect, and a local or rack
    connect completes in the kernel before any later release), and the request
    is on a new connection, its id its connect order. A connection goes back
    idle once its response is read (pool.rs ``PoolInner::put``) unless
    `max_idle` are idle already, when it is closed. The server end closes one
    idle past its keep-alive, so `idle_s` is the smaller of the two."""

    def __init__(self, idle_s: float = ROUTER_POOL_IDLE_S, max_idle: int = ROUTER_POOL_MAX_IDLE):
        self.idle_s, self.max_idle = idle_s, max_idle
        self.idle: list[tuple[float, int]] = []  # (idle since, connection), most recent last
        self.opened = 0  # connections made so far

    def take(self, t: float) -> tuple[bool, int]:
        """``(new, connection)`` for a request sent at `t`."""
        while self.idle:
            since, conn = self.idle.pop()
            if t - since <= self.idle_s:
                return False, conn
        self.opened += 1
        return True, self.opened - 1

    def give(self, conn: int, t: float) -> None:
        """Connection `conn`'s response was read at `t`."""
        if len(self.idle) < self.max_idle:
            self.idle.append((t, conn))

    def seed(self, entries, t0: float) -> None:
        """Add the idle connections `entries`, ``(idle since relative to t0,
        connection)`` (`router_pool_seed`), as idle at LP time `t0` + each."""
        self.idle = sorted([(t0 + rel, conn) for rel, conn in entries] + self.idle)

    def apply(self, gives, takes) -> dict:
        """Apply releases `gives`, ``(t, seq, conn)``, and requests `takes`,
        ``(t, seq, key)``, in LP order, a release before a request at one
        instant and each by seq at a tie; returns ``key -> (new, conn)``."""
        out = {}
        events = sorted([(t, 0, seq, c) for t, seq, c in gives] + [(t, 1, seq, k) for t, seq, k in takes],
                        key=lambda e: e[:3])
        for t, kind, _, x in events:
            if kind == 0:
                self.give(x, t)
            else:
                out[x] = self.take(t)
        return out


def _shared_reads(starts, works) -> list:
    """Processor sharing: job k starts at ``starts[k]`` with ``works[k]``
    seconds of reading, all jobs in progress sharing one reader equally;
    returns each job's end. Jobs in `starts` order."""
    n = len(starts)
    left = list(works)
    end = [None] * n
    active: list = []
    t, i = (starts[0] if n else 0.0), 0
    while i < n or active:
        while i < n and starts[i] <= t:
            active.append(i)
            i += 1
        if not active:
            t = starts[i]
            continue
        k = len(active)
        nxt = starts[i] if i < n else math.inf
        least = min(left[j] for j in active)
        if t + least * k <= nxt:
            t += least * k
            for j in active:
                left[j] -= least
            done = [j for j in active if left[j] <= 1e-15]
            for j in done:
                end[j] = t
            active = [j for j in active if left[j] > 1e-15]
        else:
            share = (nxt - t) / k
            for j in active:
                left[j] -= share
            t = nxt
    return end



#: ``1``: a frontend's HTTP intake follows a uvloop event loop's iterations
#: (`HttpChannel`, `CompassEventLoop._polls`) in place of one turn a request:
#: each iteration's poll phase reads every released request with bytes left
#: once, at most `UV_READ_BYTES` of them, in turn order, charging the
#: ``http_intake`` term as it reads (``fixed_s``, or ``idle_s``, with a
#: request's first read, ``per_byte_s`` on each read's bytes); the requests it
#: read to their end then go on in the ready phase together, in that order, and
#: their later steps (template, tokenizer submit, engine send) run as their
#: station jobs complete, behind what is due before them. Only requests that
#: come on an HTTP channel (prefill's API server); a relayed one keeps its turn.
#: Unset, empty or ``0``: one turn a request, as before. It supersedes
#: ``COMPASS_HTTP_INTAKE_READ=ps``, whose shared read it replaces.
INTAKE_UVLOOP_ENV = "COMPASS_HTTP_INTAKE_UVLOOP"
#: What one read of a uvloop stream takes at most: the loop's one receive
#: buffer (uvloop 0.23 includes/consts.pxi:2 ``UV_STREAM_RECV_BUF_SIZE``,
#: handed to every read by loop.pyx:3291-3303's allocator).
UV_READ_BYTES = 256000
#: uvicorn's h11 protocol pauses a connection's reading once its unconsumed
#: body passes this (uvicorn 0.54 protocols/http/flow_control.py:7, paused at
#: h11_impl.py:266-267, resumed by the app's ``receive``, h11_impl.py:531), so
#: a read past it is the connection's last in its poll phase: libuv's up to 32
#: reads a readable stream gets per poll stop at the pause.
H11_HIGH_WATER = 65536


def intake_uvloop() -> bool:
    """`INTAKE_UVLOOP_ENV`: False when unset, empty or ``0``, True for ``1``;
    any other value refused."""
    value = os.environ.get(INTAKE_UVLOOP_ENV) or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{INTAKE_UVLOOP_ENV}={value!r}; it takes 0 or 1")
    return value == "1"


def uv_reads(left: int, unconsumed: int = 0) -> list[int]:
    """The reads one poll phase makes of a connection with `left` body bytes
    still on its socket (its head counted in) and `unconsumed` read but not
    yet taken by its app: up to 32 reads of at most `UV_READ_BYTES`, stopping
    once the unconsumed bytes pass `H11_HIGH_WATER` (uvicorn pauses reading)
    or nothing is left. A connection whose app took nothing since its last
    read past the mark is paused: no read."""
    if unconsumed > H11_HIGH_WATER:
        return []
    out = []
    while left > 0 and len(out) < 32:
        n = min(left, UV_READ_BYTES)
        out.append(n)
        left -= n
        unconsumed += n
        if unconsumed > H11_HIGH_WATER:
            break
    return out


#: Under `INTAKE_UVLOOP_ENV`, ``c,d``: what of a request's ``fixed_s`` (or
#: ``idle_s``) its two later loop steps take, the template result's resume
#: (that submits its tokenizer job) and the tokenizer result's resume (that
#: hands it to the engine), each charged on the loop as that step runs, the
#: rest with its first read; unset or empty, all of it with its first read.
INTAKE_UVLOOP_STEPS_ENV = "COMPASS_HTTP_INTAKE_UVLOOP_STEPS"
#: Under `INTAKE_UVLOOP_ENV`, which connection an HTTP request comes on
#: (`HttpChannel._connection`): ``router`` (unset or empty) as the router's
#: pool gives it, under ``COMPASS_ROUTER_POOL=1`` that pool's mark
#: (`RouterPool`), else a pool of the uvloop intake's own with the router's
#: 50 s idle drop and no server-side close; ``pooled`` (always an established
#: one) or ``new`` (always a new one) state it for every request.
INTAKE_UVLOOP_CONN_ENV = "COMPASS_HTTP_INTAKE_UVLOOP_CONN"
#: The station jobs whose results resume those two steps, by bare name.
UV_STEP_JOBS = {"apply_chat_template": 0, "_prepare_prompt": 0, "do_preprocess": 1}
#: Under `INTAKE_UVLOOP_ENV`, ``r,b,d`` (non-negative, summing to 1): where a
#: request's ``per_byte_s`` x its body bytes is charged on the loop: ``r`` of
#: it on its reads (each read's bytes, as when unset), ``b`` at its ready step
#: (its last read made, its app goes on: the body's parse), ``d`` at the step
#: its tokenizer result resumes (`UV_STEP_JOBS` step 1). A recorded API
#: server's loop spends most of its per-byte CPU after the body is in (#3720
#: item 56: the P loop thread's CPU between a record's intake pass marks,
#: CAL); unset or empty, all of it on the reads.
INTAKE_UVLOOP_BYTES_ENV = "COMPASS_HTTP_INTAKE_UVLOOP_BYTES"
#: Under `INTAKE_UVLOOP_ENV`, ``b,c,d``: `INTAKE_UVLOOP_STEPS_ENV` with a slot
#: for the ready step: a request's first read takes ``1 - b - c - d`` of its
#: ``fixed_s`` (``idle_s``), its ready step (its last read made, its app going
#: on: the body's parse) ``b``, the template result's resume ``c`` and the
#: tokenizer result's resume ``d`` of ``fixed_s``, each charged on the loop as
#: that step runs. A recorded API server's head pass is only part of its fixed
#: loop CPU a request (#3720 item 56: the P loop thread's CPU between a
#: record's intake pass marks, CAL). Not beside `INTAKE_UVLOOP_STEPS_ENV`.
INTAKE_UVLOOP_STEPS3_ENV = "COMPASS_HTTP_INTAKE_UVLOOP_STEPS3"
#: Under `INTAKE_UVLOOP_BYTES_ENV`: the HTTP request's body bytes, set in its
#: task's context as its reads are made, read when its tokenizer job is
#: submitted (`SimExecutor.submit`), a list so the app's own tasks share it.
_UV_BODY_BYTES: contextvars.ContextVar = contextvars.ContextVar("compass_uv_body_bytes", default=None)


def intake_uvloop_conn() -> str:
    """`INTAKE_UVLOOP_CONN_ENV`'s rule, ``router`` when unset or empty;
    ``pooled`` and ``new`` are the others; any other value refused."""
    value = os.environ.get(INTAKE_UVLOOP_CONN_ENV) or "router"
    if value not in ("router", "pooled", "new"):
        raise ValueError(f"{INTAKE_UVLOOP_CONN_ENV}={value!r}; it takes router, pooled or new")
    return value


def intake_uvloop_bytes() -> tuple[float, float, float] | None:
    """`INTAKE_UVLOOP_BYTES_ENV`'s three shares, None when unset or empty;
    refused unless each is a finite number >= 0 and they sum to 1."""
    value = os.environ.get(INTAKE_UVLOOP_BYTES_ENV) or ""
    if not value:
        return None
    try:
        r, b, d = (float(x) for x in value.split(","))
    except ValueError:
        raise ValueError(f"{INTAKE_UVLOOP_BYTES_ENV}={value!r}; it takes three shares, r,b,d") from None
    if not (all(math.isfinite(x) and x >= 0 for x in (r, b, d)) and abs(r + b + d - 1.0) <= 1e-6):
        raise ValueError(f"{INTAKE_UVLOOP_BYTES_ENV}={value!r}; shares >= 0 summing to 1")
    return r, b, d


def intake_uvloop_steps3() -> tuple[float, float, float] | None:
    """`INTAKE_UVLOOP_STEPS3_ENV`'s three shares, None when unset or empty;
    refused unless each is in [0, 1] and they sum to at most 1, and beside
    `INTAKE_UVLOOP_STEPS_ENV`."""
    value = os.environ.get(INTAKE_UVLOOP_STEPS3_ENV) or ""
    if not value:
        return None
    if os.environ.get(INTAKE_UVLOOP_STEPS_ENV):
        raise ValueError(f"{INTAKE_UVLOOP_STEPS3_ENV} and {INTAKE_UVLOOP_STEPS_ENV} both set; one of them")
    try:
        b, c, d = (float(x) for x in value.split(","))
    except ValueError:
        raise ValueError(f"{INTAKE_UVLOOP_STEPS3_ENV}={value!r}; it takes three shares, b,c,d") from None
    if not (all(math.isfinite(x) and 0 <= x <= 1 for x in (b, c, d)) and b + c + d <= 1 + 1e-12):
        raise ValueError(f"{INTAKE_UVLOOP_STEPS3_ENV}={value!r}; shares in [0, 1] summing to at most 1")
    return b, c, d


def intake_uvloop_steps() -> tuple[float, float] | None:
    """`INTAKE_UVLOOP_STEPS_ENV`'s two shares, None when unset or empty;
    refused unless both are in [0, 1] and sum to at most 1."""
    value = os.environ.get(INTAKE_UVLOOP_STEPS_ENV) or ""
    if not value:
        return None
    try:
        c, d = (float(x) for x in value.split(","))
    except ValueError:
        raise ValueError(f"{INTAKE_UVLOOP_STEPS_ENV}={value!r}; it takes two shares, c,d") from None
    if not (0 <= c <= 1 and 0 <= d <= 1 and c + d <= 1):
        raise ValueError(f"{INTAKE_UVLOOP_STEPS_ENV}={value!r}; shares in [0, 1] summing to at most 1")
    return c, d


class UvRead:
    """One request's reads under `INTAKE_UVLOOP_ENV`: its turn order `key`,
    the bytes `left` on its socket, whether its first read is still to come,
    `charge(read, bytes)` (its intake for one read), `done`, set once its last
    read is made, and whether it came on a `new` connection, which a poll
    phase must accept (`accepted`, that phase's number) before the next reads
    it."""

    __slots__ = ("key", "left", "first", "charge", "done", "new", "accepted")

    def __init__(self, key, left: int, charge, done, new: bool = False) -> None:
        self.key, self.left, self.first = key, left, True
        self.charge, self.done = charge, done
        self.new, self.accepted = new, None


def intake_order() -> str:
    """`INTAKE_ORDER_ENV`'s order, ``body`` when unset or empty; any other
    value than `INTAKE_ORDERS` is refused."""
    order = os.environ.get(INTAKE_ORDER_ENV) or "body"
    if order not in INTAKE_ORDERS:
        raise ValueError(
            f"{INTAKE_ORDER_ENV}={order!r}; it takes one of {', '.join(INTAKE_ORDERS)}"
        )
    return order


class HttpChannel:
    """ASGI middleware: the frontend's inline receive of HTTP requests.

    `stamp(scope)` is a request's ``(arrival, seq)`` read from its carrier, or
    ``None`` for one sent outside the run, which passes straight through, except
    to a `GENERATION_PATHS` endpoint during the run: that one is answered 400,
    naming it, and is a run-summary reason ``http:unstamped <method> <path>``. A
    stamped request waits until it is released and every released request has
    been read, its body to the end, and counts as handled once its turn has
    come. The body is read off the socket as it comes, while the request waits
    its turn: the turns of a burst pass on the wall one tokenizer job at a
    time, and a client whose send stalls on an unread socket past its
    ``TCP_USER_TIMEOUT`` (aiperf's default is 30 s) drops the connection. The
    app gets the received body messages again from its ``receive``.

    Released requests take their turns in the order their bodies are in, the
    real frontend reading every socket at once: each one's arrival plus its own
    intake, ``fixed_s + body bytes x per_byte_s`` (none with no
    ``http_intake``), then ``(arrival, seq)``, the order the traffic LP makes
    the same in every run (`compass_harness.traffic_lp`). Each turn goes to the
    first of those waiting once the loop is idle at its instant
    (`CompassEventLoop.turn`), and the loop is not idle until every request
    released by then is waiting (`CompassEventLoop.handing_over`): a request
    released while others wait, such as a burst's part the traffic LP sends
    after a grant at the same instant, takes its place among them, and which
    requests are ordered together never depends on the wall. So a burst sent
    at one instant reaches the app smallest body first, as a real rank admits
    it. A cancel takes its turn after every request waiting with it, among
    them any it names.

    A request whose ``tracestate`` entry names an intake jitter, ``j:<bytes>``
    (`atom.compass.carriers`), is ordered as if its body were that many bytes
    longer: ``fixed_s + (body bytes + jitter) x per_byte_s``. The traffic LP
    draws one per conversation and turn from its send-order seed
    (`compass_harness.traffic_lp`), so a seed samples the order a real burst's
    wall spread of sends gives, and the same seed gives the same order. The
    jitter orders requests only: their intake charge is their own bodies'.
    With none, as with no seed, they take the exact intake order.

    With ``COMPASS_HTTP_INTAKE_ORDER=send`` (`INTAKE_ORDER_ENV`; unset or
    ``body``, the default, as above) released requests take their turns by
    ``(arrival, seq)`` alone, their bodies and jitters ordering nothing: a
    burst sent at one instant reaches the app in the order the traffic LP
    sent it, a seeded run's being its seed's draw. That is the order of a
    real frontend whose loop takes a burst in as its heads reach it: in the
    DeepSeek-V4.1 Cell A v2 records (#752) every burst's bodies finish their
    reads in the order their heads reached the app (Spearman +1.00, in the
    calibration records' 64- and 128-request bursts as in the targets' 300 s
    ones), and the engines receive a burst in an order whose Spearman against
    input size is +0.07 to +0.69 in those calibration bursts, -0.16 to +0.30
    in the targets', with the tokenizer pool's own reordering, where
    smallest-first gives about +0.94. Each request is still charged its own
    body's intake, at its turn.

    With ``COMPASS_HTTP_INTAKE_ORDER=lock`` and the station's interpreter lock
    (``COMPASS_TOKENIZER_GIL=1``), each turn goes in ``body``'s order while
    the lock is free at its instant and as sent, by ``(arrival, seq)``, while
    a locked section holds it (`CompassEventLoop.next_turn`): a frontend whose
    loop keeps up reads a burst's bodies at once and takes the smallest first,
    one starved of the lock by the segment tokenizer takes requests in as
    their heads reached it. In the #752 Cell A v2 records a tight burst at
    c64-c256 reaches the engine smallest first (Spearman against size +0.58 to
    +0.70) and the c512 300 s burst, over 13 s in head order, does not (-0.06);
    ``send`` everywhere costs c128's TPOT P90 5 points. With no lock it is
    ``body``. No term of its own: when the lock is held is the station's.

    With ``COMPASS_HTTP_INTAKE_ORDER=lock_readdone`` (and the lock) a turn goes
    as sent only while the loop is starved, its last intake charge held back
    by the lock (a cold burst's segment tokenizer work) by more than the
    interpreter's switch interval (``sys.getswitchinterval()``, 5 ms unless
    the process sets it: within one interval a thread that wants the lock
    takes it from one holder), and in ``body``'s order otherwise, under ``COMPASS_HTTP_INTAKE_READ=ps`` the order the
    bodies' shared reads complete in, even while a tokenizer section holds
    the lock at the turn's instant. In MiniMax-M3.1's cal2 (#3720 item 49) a
    warm or part-warm burst (stored prompts found, prep p50 5-12 ms, the loop
    busy a third to a half of it) reaches the engine about smallest first: its
    body reads end in an order whose Spearman against size is +0.55 to +0.98,
    its requests are handed on at +0.54 to +0.96; under ``lock`` the sims hand
    them on at -0.09 to +0.34, a tokenizer section holding the lock at most
    turns' instants. A cold burst (prep p50 170-310 ms, the loop 8-14% busy)
    starves the loop, as under ``lock``. No term of its own: starved is the
    station's lock against the http_intake term's charge.

    A stamped request whose body is a cancel
    (`atom.compass.carriers.cancel_seq`) goes to no app: it is answered 204,
    and the request it names, if the app is still serving it, reads
    ``http.disconnect`` from its ``receive`` then. That is the only hang-up a
    stamped request reads; its socket closing is never handed on.

    An LP whose requests come in on a ``relay`` channel reads each one's stamp,
    a cancel's too, from its body's ``kv_transfer_params`` instead. An LP that
    sends on one stamps a send on it for each JSON response whose
    ``kv_transfer_params`` is an object, and writes the stamp there; with a
    ``relay`` term in its host entry (`atom.compass.run.relay`), it also writes
    there the relay's service time (`carriers.RELAY_SERVICE`): that term's
    time, less ``router_s``, where that is positive, for the bytes of
    decode's request, which the router builds from the client's request and
    the prompt's token ids on the response: the two bodies' bytes. The send
    arrives at the channel's lookahead, and the receiving LP charges the
    service on its loop at the request's turn, before its intake: the relays
    and intakes of requests in flight together take the loop one at a time,
    so a relay waits behind those ahead of it as on r256 (#3720), where
    prefill's response to decode's app call took p50 12 ms alone and 100 ms
    with 8 others in flight, while a lone one takes the term's time as
    before. A relayed request without the field is charged no relay.

    During the run, each event of a ``text/event-stream`` response body leaves
    with a comment line carrying its stamp on the LP's stream channel
    (`atom.compass.carriers.stamp_events`). Each body message is one frame the
    app's stream yielded, so it must end in a blank line. With an
    ``http_stream`` term in its host entry (`atom.compass.run.http_stream`),
    the loop is charged ``per_event_s`` for each event but a ``[DONE]`` before
    it stamps them: a real decode server's loop spends ~50 us of CPU an
    event, a fifth of its wall time at c=256 (r256, #3720), and the relays
    and intakes it takes in wait behind that work.

    Taking in a stamped request other than a cancel costs the event loop its
    relay's service time, if it came on a relay that states one, then
    ``fixed_s + body bytes x per_byte_s`` (`atom.compass.run.http_intake`),
    charged on the loop at its turn, once the loop is idle at that instant,
    every tokenizer station job placed and all else due by then run
    (`SimExecutor.placed`), so a burst reaches the app one request at a time:
    the term is the gap between the starts of a real burst's requests, which
    its loop takes in one at a time.
    A request waits for that idle loop with no intake charged too: its body no
    longer paces the turns, and without the wait the burst's tokenizer jobs
    would reach the station in the wall order their awaits fall in.
    A request that arrives once the last intake has ended is charged ``idle_s``
    in place of ``fixed_s``. A ``host`` entry with no ``http_intake`` charges nothing.
    A body outside the bytes the term was fitted over
    (`atom.compass.run.http_intake_hull`) is charged nothing and is a run-summary
    reason ``http:intake ...`` naming that hull. Under
    ``COMPASS_INTAKE_HULL_EXTRAP=<factor>`` (`atom.compass.run.http_intake_extrap`)
    a body above the hull's top and at most the factor times it is charged the
    term, as one inside, and handed in as extrapolated
    (`atom.compass.run.intake_extrapolated`), not refused.

    With ``COMPASS_HTTP_INTAKE_UVLOOP=1`` (`INTAKE_UVLOOP_ENV`) a request that
    comes on an HTTP channel takes no turn: the loop's intake follows a uvloop
    loop's iterations (`CompassEventLoop._polls`), as prefill's real API server
    (uvicorn 0.54, uvloop, h11) runs it. An iteration's poll phase reads every
    readable connection, at most `UV_READ_BYTES` a read, each read handing h11
    the bytes that make its events; the ready phase that follows runs every
    coroutine step those events and the callbacks that came meanwhile made
    ready, in order. So a burst of small bodies is read in one poll phase and
    its requests reach the app together at its end, their template, tokenizer
    submit and engine send steps following as their station jobs complete,
    each behind what came before it; a body past the h11 mark takes one read
    an iteration, its app taking it between (`uv_reads`). The poll phase reads
    in turn order (``COMPASS_HTTP_INTAKE_ORDER``: ``send``, as sent), and each
    read is charged on the loop as it is made: ``fixed_s`` (``idle_s`` for a
    request that finds no intake under way) with a request's first read and
    ``per_byte_s`` on every read's bytes, the ``http_intake`` term's own, its
    hull as above; none with no term. #752 cal b48 (96 bodies of ~1.5 kB at
    once): the real loop takes every head in 3-16 ms after the burst, every
    body 16-33 ms, every tokenizer submit from 33 ms and hands the first
    request to the engine at 51.7 ms, where one turn a request handed it on at
    4.8 ms and the rest 0.74 ms apart, so prefill's first forward closed its
    next batch on 58 requests where the real one took 95. A relayed request
    (decode's) keeps its turn. The requests that go on together take their
    bodies as one message each (`_one_message`), so they reach their template
    jobs in turn order, never in the order the harness's own socket split
    their bodies on the wall.

    A request comes on a new connection unless the router's pool to this
    server holds one idle no longer than its 50 s (`_connection`: the
    ``COMPASS_ROUTER_POOL=1`` mark, else a pool of its own), and a poll phase
    accepts one new connection, the next one a later phase reads
    (`CompassEventLoop._polls`): after an idle gap past the router's drop a
    burst's heads come one an iteration, each iteration as long as the loop's
    other work in it, while one on connections the last traffic left pooled
    is read in one phase (#752 cal: b48 49.8 s after b40 reuses b40's 80 and
    opens 16; b40 50.1 s after sp, and pb64 397 s after ldl2, open all).
    With ``COMPASS_HTTP_INTAKE_UVLOOP_STEPS=c,d`` a request's first read takes
    ``1 - c - d`` of its ``fixed_s`` (``idle_s``), and the steps its template
    and tokenizer results resume take ``c`` and ``d`` of ``fixed_s`` on the
    loop as they run (`SimExecutor._uv_step`); unset, all of it is the first
    read's.
    """

    def __init__(self, app, stamp) -> None:
        from atom.compass.run import (
            http_intake,
            http_intake_extrap,
            http_intake_hull,
            http_stream,
            intake_extrapolated,
            relay,
        )

        self.app, self.stamp = app, stamp
        self.intake, self.hull = http_intake(), http_intake_hull()
        self.extrap, self.extrapolated = http_intake_extrap(), intake_extrapolated
        # Whether bodies (and jitters) order the turns (`INTAKE_ORDER_ENV`).
        self.by_body = intake_order() in ("body", "lock", "lock_readdone")
        self.relay, self.per_event = relay(), http_stream()
        self.intake_end = -math.inf  # the LP time the last intake ended
        # COMPASS_HTTP_INTAKE_READ=ps (`_accept_ps`): the released requests not
        # yet in, (channel, seq) -> [arrival, relay service, when its body is
        # in, its bytes plus jitter once read]; when the last head was taken in.
        # COMPASS_HTTP_INTAKE_UVLOOP (`UvRead`, `_uv_charge`): an HTTP request's
        # reads follow the loop's poll phases; it supersedes the ps read.
        self.uvloop = intake_uvloop()
        self.shared = intake_read() in ("ps", "ps_heads") and not self.uvloop
        self.heads_shared = intake_read() == "ps_heads"
        # Under it: the loop-step shares of fixed_s (INTAKE_UVLOOP_STEPS_ENV),
        # and the LP times this server's idle keep-alive connections went idle,
        # the last last (`_connection`).
        self.uv_steps = intake_uvloop_steps() if self.uvloop else None
        self.uv_bytes = intake_uvloop_bytes() if self.uvloop else None
        self.uv_steps3 = intake_uvloop_steps3() if self.uvloop else None
        self.uv_conn = intake_uvloop_conn() if self.uvloop else "router"
        # With COMPASS_ROUTER_POOL unset: the router's pool to this server as
        # the uvloop intake keeps it (atomesh's 50 s idle drop; the served
        # server never closes an idle connection, compass serve.py's
        # --timeout-keep-alive 1000000), and each request's connection in it.
        self.uv_pool = RouterPool(ROUTER_POOL_IDLE_S, ROUTER_POOL_MAX_IDLE)
        self.uv_conns: dict[tuple[str, int], int] = {}
        self.reading_ps: dict[tuple[str, int], list] = {}
        self.head_end = -math.inf
        # http seq -> its hang-up, for each stamped request the app is serving
        self.hangups: dict[int, asyncio.Event] = {}
        # COMPASS_ROUTER_POOL=1: the router's pool to this instance, the requests
        # not yet given a connection ((channel, seq) -> (arrival, body read)),
        # the releases not yet applied ((t, seq, conn)) and each one's mark.
        self.pool = RouterPool(min(ROUTER_POOL_IDLE_S, server_keep_alive())) if router_pool() else None
        # COMPASS_ROUTER_POOL_SEED=auto: the record's pool state at this point's
        # first send, applied to this channel's pool at its first HTTP request.
        self.seed_spec, self.seed_done = router_pool_seed_spec(), False
        self.pool_takes: dict[tuple[str, int], tuple] = {}
        self.pool_gives: list[tuple[float, int, int]] = []
        self.pool_marks: dict[tuple[str, int], tuple[bool, int]] = {}

    async def __call__(self, scope, receive, send):
        rt = clock.installed()
        relay_in = relay_out = hangup = None
        uv = False  # COMPASS_HTTP_INTAKE_UVLOOP: an HTTP request's reads, not a turn
        taken = [0]  # the request's body bytes, once taken in
        if rt is not None and scope["type"] == "http":
            relay_in = _relay(rt.table.channels_into(rt.me))
            relay_out = _relay(rt.table.channels_from(rt.me))
            send = _stamping_events(send, rt, self.per_event)
        if relay_out is not None:
            send = _stamping(send, rt, relay_out, self.relay, taken)
        if relay_in is not None:
            body, receive = await _read_body(receive)
            got = relay_stamp(body)
        else:
            got = self.stamp(scope) if scope["type"] == "http" else None
        if (
            got is None
            and rt is not None
            and rt.in_run
            and scope["type"] == "http"
            and scope["path"] in GENERATION_PATHS
        ):
            return await _refuse_unstamped(rt, scope["method"], scope["path"], send)
        if got is not None:
            loop = asyncio.get_running_loop()
            if not isinstance(loop, CompassEventLoop):
                raise TypeError(
                    f"a stamped request is received on a CompassEventLoop, not on "
                    f"{type(loop).__qualname__}"
                )
            rt = loop.rt
            ch = relay_in or next(
                c.name
                for c in rt.table.channels_into(rt.me)
                if c.name.endswith(":http")
            )
            arrival, seq = got
            rt.check_arrival(ch, arrival, seq)
            jitter = 0.0 if relay_in is not None else _intake_jitter(scope)
            service = relay_service(body) if relay_in is not None else 0.0
            wake, ready = loop.create_future(), loop.create_future()
            # Its body leaves the socket as it comes, not at its turn.
            reading = asyncio.ensure_future(_body_messages(receive))
            if self.shared and self.by_body and relay_in is None:
                if self._accept_ps not in loop.accepts:
                    loop.accepts.append(self._accept_ps)
                self.reading_ps[ch, seq] = [arrival, service, ready, None, jitter]
                reading.add_done_callback(partial(self._read_ps, (ch, seq)))
            else:
                reading.add_done_callback(
                    partial(self._ready, ready, arrival, jitter, service)
                )
            loop.held[ch, seq] = (arrival, wake, ready)
            if self.pool is not None:
                if self._take_pool not in loop.accepts:
                    loop.accepts.append(self._take_pool)
                self.pool_takes[ch, seq] = (arrival, reading)
                if relay_in is not None:
                    self.seed_done = True  # a relayed channel's pool is not seeded
            uv = self.uvloop and relay_in is None
            try:
                await wake
                order = (ready.result(), arrival, seq, ch)
                async with (contextlib.nullcontext() if uv else loop.turn(order)):
                    # A request counts as handled only once nothing about it
                    # still waits on the socket.
                    body = await reading
                    cancelled = cancel_seq(body[0].get("body", b""))
                    nbytes = taken[0] = sum(len(m.get("body", b"")) for m in body)
                    if uv:
                        # read in the poll phases, charged read by read
                        charged = cancelled is None and self.intake is not None
                        if charged and self.uv_steps is not None:
                            loop.uv_step_s = tuple(x * self.intake[0] for x in self.uv_steps)
                        if charged and self.uv_steps3 is not None:  # c, d of fixed_s at the two later steps
                            loop.uv_step_s = tuple(x * self.intake[0] for x in self.uv_steps3[1:])
                        if charged and self.uv_bytes is not None:
                            loop.uv_bytes_d = self.uv_bytes[2] * self.intake[1]
                            _UV_BODY_BYTES.set([nbytes])
                        await loop.uv_read(
                            UvRead(
                                order,
                                nbytes if cancelled is None else 0,
                                partial(self._uv_charge, loop, arrival, nbytes)
                                if charged
                                else _no_read_charge,
                                loop.create_future(),
                                new=self._connection(arrival, (ch, seq)),
                            )
                        )
                        # its app takes the body read as one message (`_one_message`)
                        body = _one_message(body)
                        if charged and (self.uv_bytes is not None or self.uv_steps3 is not None):
                            self._uv_ready(nbytes)
                    if service and cancelled is None and not uv:
                        # The relay serves it on this loop, behind those ahead.
                        charge(service)
                    if self.intake is not None and cancelled is None and not uv:
                        fixed, per_byte, idle = self.intake
                        if arrival >= self.intake_end:
                            fixed = idle
                        lo, hi = self.hull or (0, math.inf)
                        before = loop.time()
                        if lo <= nbytes <= hi:
                            charge(fixed + per_byte * nbytes)
                        elif self.extrap is not None and hi < nbytes <= hi * self.extrap:
                            at, cost = loop.time(), fixed + per_byte * nbytes
                            charge(cost)
                            self.extrapolated(
                                rt.me.name, nbytes, (lo, hi), self.extrap, at, cost
                            )
                        else:
                            rt.refusals.append(
                                f"http:intake of a {nbytes}-byte body, outside the "
                                f"{lo:.0f} to {hi:.0f} bytes its http_intake was "
                                "fitted on"
                            )
                        # Held back by the interpreter lock: the loop is
                        # starved, and takes the next heads in as sent (``lock``
                        # under ps, and ``lock_readdone``).
                        loop.starved = (
                            loop.time() - before > (fixed + per_byte * nbytes) * (1 + 1e-9) + 1e-12
                        )
                        loop.starved_s = loop.time() - before - (fixed + per_byte * nbytes)
                        station = loop.executor.station
                        loop.forced = bool(station is not None and station.switch and station.forced)
                        self.intake_end = loop.time()
                    with rt.lock:
                        rt.count_done_locked(ch, seq)
            finally:
                reading.cancel()  # a request cancelled before its body was read
            if cancelled is not None:
                if (hangup := self.hangups.get(cancelled)) is not None:
                    hangup.set()
                await send({"type": "http.response.start", "status": 204})
                await send({"type": "http.response.body", "body": b""})
                return
            hangup = self.hangups[seq] = asyncio.Event()
            inner = receive

            async def receive():
                if body:
                    return body.pop(0)
                if hangup is None:
                    return await inner()
                await hangup.wait()
                return {"type": "http.disconnect"}

        try:
            await self.app(scope, receive, send)
        finally:
            if hangup is not None:
                del self.hangups[seq]
            if uv and (ch, seq) in self.uv_conns:  # the router read its response
                self.uv_pool.give(self.uv_conns.pop((ch, seq)), loop.time())
            if self.pool is not None and got is not None and (ch, seq) in self.pool_marks:
                # The router reads the response's end, and the connection is idle.
                self.pool_gives.append((loop.time(), seq, self.pool_marks.pop((ch, seq))[1]))

    def _take_pool(self, loop: "CompassEventLoop") -> None:
        """``COMPASS_ROUTER_POOL=1``: as the loop hands requests over, once
        every released request's body is read, give each (a cancel, which the
        traffic LP posts to this instance directly, takes none) its connection
        from the router's pool, after every release up to its arrival, in LP
        order (`RouterPool.apply`); stamp each mark. Charges nothing. One
        released request still being read holds the others back, as
        `CompassEventLoop.hand_over` wakes them together: the releases applied
        before each request are then those up to its arrival, never one that
        came later and went first because its body came late on the wall."""
        from atom.compass.run import stamp_router_conn

        rt = loop.rt
        with rt.lock:
            ready = [
                (key, arrival, reading)
                for key, (arrival, reading) in self.pool_takes.items()
                if rt.is_released(*key)
            ]
        if any(not reading.done() for _, _, reading in ready):
            return
        takes = []
        for key, arrival, reading in ready:
            del self.pool_takes[key]
            if reading.cancelled() or reading.exception() is not None:
                continue
            body = reading.result()
            if body and cancel_seq(body[0].get("body", b"")) is not None:
                continue
            takes.append((arrival, key[1], key))
        if not takes:
            return
        self._seed(self.pool, min(t for t, _, _ in takes))
        marks = self.pool.apply(self.pool_gives, takes)
        self.pool_gives = []
        for arrival, seq, key in sorted(takes, key=lambda x: x[:2]):
            new, conn = self.pool_marks[key] = marks[key]
            stamp_router_conn(arrival, new, conn)

    def _connection(self, arrival: float, key: tuple[str, int]) -> bool:
        """Under ``COMPASS_HTTP_INTAKE_UVLOOP=1``: whether request `key`,
        arriving at `arrival`, comes on a new connection. Under
        ``COMPASS_ROUTER_POOL=1`` the router pool's mark (`_take_pool`, made as
        the loop handed it over; a request with none is on a new one); else it
        takes the connection idled last that has been idle no longer than the
        router's 50 s (`RouterPool` of its own: the served server never closes
        an idle connection, compass serve.py:104 ``--timeout-keep-alive
        1000000`` ahead of ATOM's arguments), and with none the router connects
        anew; the connection goes back idle when the app has answered.
        ``COMPASS_HTTP_INTAKE_UVLOOP_CONN=pooled`` / ``new`` states every
        request's connection established / new instead."""
        if self.uv_conn != "router":
            return self.uv_conn == "new"
        if self.pool is not None:
            mark = self.pool_marks.get(key)
            return True if mark is None else mark[0]
        self._seed(self.uv_pool, arrival)
        new, self.uv_conns[key] = self.uv_pool.take(arrival)
        return new

    def _seed(self, pool: RouterPool, t0: float) -> None:
        """``COMPASS_ROUTER_POOL_SEED=auto``: once, at this HTTP channel's first
        request (LP time `t0`), give `pool` the idle connections its record's
        traffic before the point left (`router_pool_seed`), and log them."""
        if getattr(self, "seed_spec", None) is None or self.seed_done:
            return  # (a channel built without __init__, as a test's, has none)
        self.seed_done = True
        record, point = self.seed_spec
        entries = router_pool_seed(record, point, pool.idle_s, pool.max_idle)
        pool.seed(entries, t0)
        ages = sorted(-rel for rel, _ in entries)
        logger.info(
            "router pool seed %s of %s: %d idle connections%s",
            point,
            record,
            len(entries),
            f", idle {ages[0]:.1f}-{ages[-1]:.1f} s" if ages else "",
        )

    def _uv_ready(self, nbytes: int) -> None:
        """Under ``COMPASS_HTTP_INTAKE_UVLOOP_BYTES`` and / or ``..._STEPS3``: the
        ready step of a request whose last read is made, its app going on (the
        body's parse): BYTES' ``b`` x ``per_byte_s`` x its `nbytes` plus
        STEPS3's ``b`` x ``fixed_s``, charged on the loop as the step runs; a
        body its reads charged nothing for (outside the term's hull) nothing."""
        lo, hi = self.hull or (0, math.inf)
        inside = lo <= nbytes <= hi or (self.extrap is not None and hi < nbytes <= hi * self.extrap)
        d = 0.0
        if self.uv_bytes is not None:
            d += self.uv_bytes[1] * self.intake[1] * nbytes
        if getattr(self, "uv_steps3", None) is not None:
            d += self.uv_steps3[0] * self.intake[0]
        if inside and d > 0:
            charge(d)
            self.intake_end = asyncio.get_running_loop().time()

    def _uv_charge(self, loop, arrival: float, nbytes: int, read: UvRead, n: int) -> None:
        """`UvRead.charge` under ``COMPASS_HTTP_INTAKE_UVLOOP=1``: one read of
        `n` bytes of a request of `nbytes` body bytes that arrived at `arrival`,
        charged on the loop as a turn's intake is: ``per_byte_s`` x `n`, and
        with its first read ``fixed_s``, or ``idle_s`` where it finds no intake
        under way; a body outside the term's hull charged nothing and named
        once, one the hull extrapolation takes charged and named once. Its
        first read is stamped ``adm`` under ``COMPASS_SIM_INTAKE_STAMPS=1``
        (`atom.compass.run.stamp_router_adm`), charging nothing."""
        rt = loop.rt
        fixed, per_byte, idle = self.intake
        base = (idle if arrival >= self.intake_end else fixed) if read.first else 0.0
        if self.uv_steps is not None:  # the rest is charged at its later steps
            base *= 1.0 - sum(self.uv_steps)
        elif getattr(self, "uv_steps3", None) is not None:  # and its ready step
            base *= 1.0 - sum(self.uv_steps3)
        if getattr(self, "uv_bytes", None) is not None:  # r on the reads, the rest later
            per_byte *= self.uv_bytes[0]
        cost = base + per_byte * n
        lo, hi = self.hull or (0, math.inf)
        before = loop.time()
        if read.first:  # its head read: the admission stamp (writes a line only)
            from atom.compass.run import stamp_router_adm

            stamp_router_adm(before, arrival, nbytes, read.new)
        if lo <= nbytes <= hi:
            charge(cost)
        elif self.extrap is not None and hi < nbytes <= hi * self.extrap:
            if read.first:
                self.extrapolated(
                    rt.me.name, nbytes, (lo, hi), self.extrap, before, base + per_byte * nbytes
                )
            charge(cost)
        else:
            cost = 0.0
            if read.first:
                rt.refusals.append(
                    f"http:intake of a {nbytes}-byte body, outside the "
                    f"{lo:.0f} to {hi:.0f} bytes its http_intake was fitted on"
                )
        # Held back by the interpreter lock: the loop is starved.
        loop.starved = loop.time() - before > cost * (1 + 1e-9) + 1e-12
        self.intake_end = loop.time()

    def _ready(
        self,
        ready: asyncio.Future,
        arrival: float,
        jitter: float,
        service: float,
        reading,
    ) -> None:
        """Resolve `ready` with when the request's body, read at once with the
        others', is in: its arrival plus its relay's `service` and its own
        intake, ``fixed_s + (body bytes + jitter) x per_byte_s``, which depends
        on nothing the wall decides, or under ``COMPASS_HTTP_INTAKE_ORDER=send``
        its arrival plus `service` alone; a cancel's after every request it can
        name. A body never read is in at once."""
        if ready.done():
            return
        if reading.cancelled() or reading.exception() is not None:
            ready.set_result(arrival)
        elif cancel_seq(reading.result()[0].get("body", b"")) is not None:
            ready.set_result(math.inf)
        else:
            fixed, per_byte, _ = self.intake or (0.0, 0.0, 0.0)
            if not self.by_body:  # COMPASS_HTTP_INTAKE_ORDER=send: as sent
                fixed = per_byte = 0.0
            nbytes = sum(len(m.get("body", b"")) for m in reading.result())
            ready.set_result(arrival + service + fixed + per_byte * (nbytes + jitter))


    def _read_ps(self, key: tuple[str, int], reading) -> None:
        """Under ``COMPASS_HTTP_INTAKE_READ=ps`` a request has its body read off
        the socket: note its bytes (plus its jitter) for `_accept_ps`; one never
        read is in at its arrival, a cancel after every request, as `_ready`."""
        entry = self.reading_ps.get(key)
        if entry is None:
            return
        if reading.cancelled() or reading.exception() is not None:
            del self.reading_ps[key]
            if not entry[2].done():
                entry[2].set_result(entry[0])
            return
        body = reading.result()
        if cancel_seq(body[0].get("body", b"")) is not None:
            del self.reading_ps[key]
            if not entry[2].done():
                entry[2].set_result(math.inf)
            return
        entry[3] = sum(len(m.get("body", b"")) for m in body) + entry[4]

    def _accept_ps(self, loop: "CompassEventLoop") -> None:
        """``COMPASS_HTTP_INTAKE_READ=ps``: once every released request not yet
        in has its body off the socket, say when each is in. Heads are taken in
        one at a time, by ``(arrival, seq)``, each ``fixed_s`` after
        ``max(its arrival plus its relay's service, the previous head)``; from
        its head on, a body is read together with every other body being read,
        the loop's ``1 / per_byte_s`` bytes a second shared equally
        (`_shared_reads`). Under ``ps_heads`` no head goes first: each request's
        ``fixed_s + bytes x per_byte_s`` is read together with the others' from
        its arrival plus its relay's service, as uvicorn's h11 protocol starts
        a request's app at its head and drains every body 64 KiB at a time as
        its app takes it (h11_impl, flow_control.HIGH_WATER_LIMIT), behind a
        store-and-forward router (atomesh ingress `read_body`). Depends on
        nothing the wall decides."""
        rt = loop.rt
        with rt.lock:
            released = sorted(
                (entry[0], seq, ch)
                for (ch, seq), entry in self.reading_ps.items()
                if rt.is_released(ch, seq)
            )
        if not released or any(self.reading_ps[ch, seq][3] is None for _, seq, ch in released):
            return
        fixed, per_byte, _ = self.intake or (0.0, 0.0, 0.0)
        starts, works, readies = [], [], []
        for _, seq, ch in released:
            arrival, service, ready, nbytes, _ = self.reading_ps.pop((ch, seq))
            if self.heads_shared:
                # ps_heads: its head and body share the loop from its arrival.
                starts.append(arrival + service)
                works.append(fixed + per_byte * nbytes)
            else:
                self.head_end = max(arrival + service, self.head_end) + fixed
                starts.append(self.head_end)
                works.append(per_byte * nbytes)
            readies.append(ready)
        for ready, end in zip(readies, _shared_reads(starts, works)):
            if not ready.done():
                ready.set_result(end)


def _no_read_charge(read: UvRead, n: int) -> None:
    """`UvRead.charge` of a request whose reads cost nothing: a cancel, or
    any request with no ``http_intake`` term."""


def _one_message(body: list[dict]) -> list[dict]:
    """Under ``COMPASS_HTTP_INTAKE_UVLOOP=1``, the body messages `body` of a
    request the poll phases have read to its end, as its app takes them: one
    ``http.request`` with every byte and no more to come. uvicorn's receive
    hands its app every body byte buffered since the app's last receive in one
    message (uvicorn 0.54 protocols/http/h11_impl.py:538-540), and the model's
    reads (`uv_reads`) are all made before the app goes on. The messages
    `_body_messages` took off the harness's socket split the body as that
    socket happened to deliver it on the wall; replayed one by one, the
    requests a poll phase lets go on together would interleave through their
    app's await on each receive (Starlette's BaseHTTPMiddleware,
    middleware/base.py:113-130) by that split, and reach the station, their
    template and tokenizer jobs, in its order rather than in turn order. A body
    that ends otherwise (a disconnect) is kept as read."""
    if len(body) < 2 or any(m.get("type") != "http.request" for m in body):
        return body
    whole = b"".join(m.get("body", b"") for m in body)
    return [{"type": "http.request", "body": whole, "more_body": False}]


def _intake_jitter(scope) -> float:
    """The intake jitter, in bytes, a request's ``tracestate`` header lines
    carry (`atom.compass.carriers.tracestate_jitter`); 0.0 with none."""
    return tracestate_jitter(
        ",".join(
            v.decode("latin-1")
            for k, v in scope.get("headers", ())
            if k.lower() == b"tracestate"
        )
    )


async def _refuse_unstamped(rt, method: str, path: str, send) -> None:
    """Answer an unstamped generation request 400 and record why for the run summary."""
    why = f"unstamped {method} {path}"
    rt.refusals.append(f"http:{why}")
    message = (
        f"{rt.me}: {method} {path} carries no Compass stamp during a simulated "
        "run, so no time can be given to it; send it through the run's traffic "
        "LP (aiperf with compass_harness), which stamps every request"
    )
    body = json.dumps({"error": {"type": "invalid_request_error", "message": message}})
    await send(
        {
            "type": "http.response.start",
            "status": 400,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body.encode()})


def _relay(channels) -> str | None:
    return next((c.name for c in channels if c.name.endswith(":relay")), None)


async def _body_messages(receive) -> list[dict]:
    """The request's body messages, read to the last."""
    body = [await receive()]
    while body[-1].get("more_body"):
        body.append(await receive())
    return body


async def _read_body(receive):
    """The request's whole body, and a `receive` that hands it on again."""
    chunks, more = [], True
    while more:
        message = await receive()
        chunks.append(message.get("body", b""))
        more = message.get("more_body", False)
    body, replayed = b"".join(chunks), False

    async def replay():
        nonlocal replayed
        if replayed:
            return await receive()
        replayed = True
        return {"type": "http.request", "body": body, "more_body": False}

    return body, replay


def _stamping_events(send, rt, per_event=None):
    """`send`, stamping each event of an SSE response body sent during the run,
    with `per_event`, `atom.compass.run.http_stream`'s seconds, first charged
    on the loop for each event of the frame but a ``[DONE]``.

    The body message that ends in the ``[DONE]`` event ends the response too,
    and what the app sends after it is dropped. The traffic LP holds its clock
    until the client has the return of a request whose ``[DONE]`` it was
    released, and the client returns at the body's end. Left to the app, that
    end comes loop turns after ``[DONE]`` (Starlette hands each body message
    between tasks), and in those turns the loop's on-loop decodes advance the
    LP clock; one that reaches past the traffic LP's horizon waits for a grant
    the traffic LP only asks for once the return is in, and the run hangs.
    """
    events = ended = False

    async def stamping(message):
        nonlocal events, ended
        if ended:
            return
        if message["type"] == "http.response.start":
            content_type = dict(message.get("headers", [])).get(b"content-type", b"")
            events = content_type.startswith(b"text/event-stream")
        elif events and rt.in_run:
            text = message.get("body", b"").decode()
            if per_event:
                sent = text.split("\n\n")[:-1]
                n = sum(1 for e in sent if not e.endswith("data: [DONE]"))
                if n:
                    charge(per_event * n)
            text = stamp_events(text, rt)
            message = {**message, "body": text.encode()}
            if text.endswith("\ndata: [DONE]\n\n"):
                ended, message["more_body"] = True, False
        await send(message)

    return stamping


def _stamping(send, rt, ch: str, relay=None, taken=(0,)):
    """`send`, holding a JSON response back until its body is whole, to stamp it
    for `ch`, arriving at the channel's lookahead; with `relay`,
    `atom.compass.run.relay`'s ``(fixed_s, per_byte_s, router_s)``, carrying
    ``fixed_s + bytes x per_byte_s - router_s`` where that is positive as the
    relay's service time (`carriers.RELAY_SERVICE`), which the receiving
    `HttpChannel` charges on its loop. ``bytes`` are those of the request the
    router builds for decode from the client's request, whose body's bytes
    `taken` holds, and this response's prompt token ids: the two bodies'
    bytes."""
    start, chunks = None, []

    async def stamping(message):
        nonlocal start
        if message["type"] == "http.response.start" and (
            b"content-type",
            b"application/json",
        ) in message.get("headers", []):
            start = message
            return
        if start is None:
            return await send(message)
        chunks.append(message.get("body", b""))
        if message.get("more_body", False):
            return
        raw, service = b"".join(chunks), None
        if relay is not None:
            fixed_s, per_byte_s, router_s = relay
            extra = fixed_s + (taken[0] + len(raw)) * per_byte_s - router_s
            service = extra if extra > 0 else None
        body = with_relay_stamp(raw, lambda: rt.stamp_send(ch), service)
        headers = [(k, v) for k, v in start["headers"] if k != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    return stamping
