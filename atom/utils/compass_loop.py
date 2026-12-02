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

With ``COMPASS_TOKENIZER_BATCH_LONGEST=1`` (`BATCH_LONGEST_ENV`) a
several-item ``encode_batch`` is charged its term over its longest encoding's
ids instead of all of them: the fast tokenizer encodes a batch's items in
parallel (``tokenizers``' rayon pool), so its wall time follows its longest
item. The term (fixed_s, tokens_per_s) is the host law's, unchanged: it is
fitted on calibration calls that are mostly 2-item, the new turn one item
that dominates the call. #752 DeepSeek-V4.1 Cell A DEPA2, its two calibration
records' 1199 encode_batch calls, each call's items from a CPU replay of the
records' client against ATOM's API server: the law's price / wall - 1 has a
mean absolute value of 33.4% in the old form and 30.4% in this one (2 items
36.2 -> 34.8%, 3-9 items 163 -> 25%, 10+ items 232 -> 12%, one item the same),
and refitting the term over the longest items moves fixed_s by 4% and
tokens_per_s by 1.3%. A server under ``TOKENIZERS_PARALLELISM=false`` encodes
a batch serially (Cell B's prefill records: 3+-item calls at 0.97-1.11 of the
price over all ids), and the old form is the one that fits it.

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
a daemon one keeps the run alive no more than any other daemon timer. A
cross-LP send such a handler makes is refused (`LPRuntime.stamp_send`).
uvicorn's keep-alive timeout (``--timeout-keep-alive``) runs on the wall clock,
not the LP clock (`CompassEventLoop._keep_alive_on_wall`): the clients that
pool connections to a simulated server, atomesh (its reqwest pool's 50 s idle)
and aiperf, keep their pools on the wall clock, and a server's keep-alive is
set above a client's pool idle so that the client always drops an idle
connection first (the DeepSeek-V4.1-Flash P/D recipe: 75 s over atomesh's
50 s). On one clock that order holds as it does in a real deployment at any
speed the simulation runs; on the LP clock a run faster than 75/50 of real
time would close connections atomesh still reuses, and with the router's
retries off a request sent on one fails. Which connection a request takes,
where it decides anything simulated (`Lanes`, ``--api-server-count``), is
modelled on the LP clock apart, with the router's pool idle
(`POOL_IDLE_ENV`).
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
Building the loop installs `atom.compass.run.fe_fastpaths`: anyio's memory
streams and uvicorn's h11 body send with the same awaits and bytes, at less
CPU per streamed message.

A server started with ``--api-server-count N`` above one runs N front-end
worker processes on the public port and a hub that owns the engine
(``frontend_workers.py``); a simulated one serves the port from its one
process, and its loop prices each worker's loop as a lane of its own
(`Lanes`, `set_api_servers`): a request is taken in, tokenized, detokenized
and streamed on the worker its connection reached, whose loop is busy for
what that work is charged, while the other workers' loops run on. With N
of one there is no lane and nothing here changes.
"""

import array
import asyncio
import bisect
import collections
import contextlib
import contextvars
import hashlib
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
    RELAYED_JSON,
    cancel_seq,
    decode_relayed,
    stamp_split_events,
    stream_channels,
    tracestate_jitter,
    tracestate_new_conn,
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


class Refused(Exception):
    """An operation the simulation declines; ``args[0]`` is ``(source, name)``."""


#: The front-end worker whose loop the running code is on, in a frontend that
#: prices ``--api-server-count N`` above one (`Lanes`); None for the hub's own
#: work, and always in a frontend of one worker. A request's task sets it once
#: its worker has taken it in (`HttpChannel`), and every task and callback it
#: makes inherits it.
LANE: contextvars.ContextVar = contextvars.ContextVar("compass_lane", default=None)
#: How a request finds its worker (`Lanes.assign`): ``conn``, the default, as
#: the kernel spreads connections over the workers' ``SO_REUSEPORT`` sockets,
#: each new connection hashed to one and a request reusing the client's most
#: recently idled connection (`POOL_IDLE_ENV`), as hyper's pool does, or
#: ``request``, each request hashed to one as if on a connection of its own.
ASSIGN_ENV = "COMPASS_API_SERVER_ASSIGN"
ASSIGNS = ("conn", "request")
#: Seconds a client's idle connection stays in its pool (the router's
#: reqwest client, ``pool_idle_timeout``, `atom/mesh/src/app_context.rs`);
#: a request finding none younger opens a new one.
POOL_IDLE_ENV = "COMPASS_API_SERVER_POOL_IDLE_S"
POOL_IDLE_S = 50.0
#: Salts the hash that puts a new connection on a worker, which a real
#: kernel draws from its ephemeral port: one seed, one spread.
SEED_ENV = "COMPASS_API_SERVER_SEED"
#: ``--api-server-count`` of the server this process serves (`set_api_servers`).
_api_servers = 1


def set_api_servers(n: int) -> None:
    """Price `n` front-end workers' loops in the next `CompassEventLoop`
    built here: lanes above one, none at one."""
    global _api_servers
    if not (isinstance(n, int) and n >= 1):
        raise ValueError(f"--api-server-count is {n!r}; it is a whole number from 1")
    _api_servers = n


def api_servers() -> int:
    """The workers `set_api_servers` named, 1 by default."""
    return _api_servers


def _assign_mode() -> str:
    mode = os.environ.get(ASSIGN_ENV) or "conn"
    if mode not in ASSIGNS:
        raise ValueError(f"{ASSIGN_ENV}={mode!r}; it takes one of {', '.join(ASSIGNS)}")
    return mode


def _pool_idle_s() -> float:
    value = os.environ.get(POOL_IDLE_ENV) or str(POOL_IDLE_S)
    try:
        idle = float(value)
    except ValueError:
        idle = math.nan
    if not (idle >= 0.0 and idle < math.inf):
        raise ValueError(
            f"{POOL_IDLE_ENV}={value!r}; it takes the seconds a pooled "
            "connection stays idle, a finite number from 0"
        )
    return idle


class Lanes:
    """The `n` front-end workers of a server at ``--api-server-count n``, each
    one event loop, priced inside the one frontend LP.

    A real worker is a process of its own with its own loop, interpreter lock
    and tokenizer pool; a simulated run serves every request from the hub's
    process, so each worker's loop here is a lane: the LP time it is busy to,
    ``free[k]``, which every charge made for a request it serves reserves
    after (`reserve`), its own last intake end for ``idle_s``, its own new
    connections' accept chain, and its own tokenizer station, as wide as the
    one loop's pool, with its own lock under ``COMPASS_TOKENIZER_GIL``. A
    callback of a request's task due while its worker is busy runs once the
    worker is free (`CompassEventLoop.call_soon`), so a request's steps queue
    behind the work its worker took in before them, and the workers run side
    by side. The hub's own work, outside any request, is the LP's as before.

    A request finds its worker as the kernel's ``SO_REUSEPORT`` group spreads
    connections: a new connection goes to the worker a hash of the LP's name,
    the seed (`SEED_ENV`) and its index picks, and a request on a kept-alive
    connection to that connection's. Under ``conn`` (`ASSIGN_ENV`) the client
    pools its connections as hyper does: a request takes the most recently
    idled connection, one idle at most `POOL_IDLE_ENV`'s seconds, else opens
    one, and a response's end idles its connection; a request the traffic LP
    marks as sent on a new connection (``;n:1``) opens one. Under ``request``
    each request is hashed alone.
    """

    def __init__(self, n: int, name: str) -> None:
        if n < 2:
            raise ValueError(f"lanes price workers above one, got {n}")
        self.n, self.name = n, name
        self.mode, self.idle_s = _assign_mode(), _pool_idle_s()
        self.seed = os.environ.get(SEED_ENV) or "0"
        self.free = [-math.inf] * n  # LP time each worker's loop is busy to
        self.intake_end = [-math.inf] * n  # each one's last intake end
        self.accept_end = [-math.inf] * n  # each one's last new connection in
        self.stations: list[Station] = []  # each one's pool, from `start`
        self.of: dict[int, int] = {}  # request seq -> its worker, while served
        self.conn_of: dict[int, int] = {}  # request seq -> its connection
        self.idle: list[tuple[int, float]] = []  # (connection, idle since)
        self.worker_of_conn: list[int] = []  # connection -> its worker
        self.requests = [0] * n  # requests each one took in
        self.busy_s = [0.0] * n  # seconds charged on each one's loop

    def start(self, width: int, gil: bool) -> None:
        """Each worker's tokenizer station: `width` servers, as the one loop's."""
        self.stations = [Station(width, gil=gil) for _ in range(self.n)]

    def _hashed(self, *key) -> int:
        text = ":".join(map(str, (self.seed, self.name, *key))).encode()
        digest = hashlib.blake2b(text, digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.n

    def _open(self) -> int:
        conn = len(self.worker_of_conn)
        self.worker_of_conn.append(self._hashed("conn", conn))
        return conn

    def assign(self, seq: int, now: float, new: bool = False) -> int:
        """The worker request `seq`, taken in at LP time `now`, is served on:
        see the class; `new` marks it sent on a new connection."""
        k = self.of.get(seq)
        if k is not None:  # its new connection was accepted already
            return k
        if self.mode == "request":
            k = self._hashed("request", seq)
        else:
            conn = None
            while not new and self.idle:
                c, since = self.idle.pop()
                if now - since <= self.idle_s:
                    conn = c
                    break
                self.idle.clear()  # the rest idled earlier still
            if conn is None:
                conn = self._open()
            self.conn_of[seq] = conn
            k = self.worker_of_conn[conn]
        self.of[seq] = k
        self.requests[k] += 1
        return k

    def release(self, seq: int, now: float) -> None:
        """Request `seq`'s response ended at LP time `now`: its connection idles."""
        self.of.pop(seq, None)
        conn = self.conn_of.pop(seq, None)
        if conn is not None:
            self.idle.append((conn, now))

    def reserve(self, k: int, now: float, d: float) -> float:
        """Worker `k`'s loop is busy for `d` seconds from LP time `now` or from
        when it is next free, whichever is later; under its station's lock,
        in the lock's first gap there. Returns when it is done."""
        start = max(now, self.free[k])
        station = self.stations[k] if self.stations else None
        end = (
            station.hold(start, d) if station is not None and station.gil else start + d
        )
        self.free[k] = end
        self.busy_s[k] += d
        return end

    async def until(self, loop, k: int, end: float) -> None:
        """Wait on `loop` until LP time `end`, which worker `k`'s reservation
        made for this task reaches: the task resumes there, ahead of anything
        queued on the worker behind its work."""
        if end <= loop.time():
            return
        LANE.set(None)
        try:
            done = loop.create_future()
            loop.call_at(end, _resolve, done)
            await done
        finally:
            LANE.set(k)

    def summary(self) -> dict:
        """What the run summary states of the workers: their count, the
        requests each took in, the seconds charged on each one's loop and,
        under ``conn``, the connections the clients opened."""
        out = {
            "count": self.n,
            "assign": self.mode,
            "requests": list(self.requests),
            "busy_s": list(self.busy_s),
        }
        if self.mode == "conn":
            out["connections"] = len(self.worker_of_conn)
        return out


def _resolve(future) -> None:
    if not future.done():
        future.set_result(None)


#: The coroutine uvicorn runs a request in, one task a request
#: (``RequestResponseCycle.run_asgi``, h11 and httptools alike).
NEW_REQUEST = "RequestResponseCycle.run_asgi"


def _without_lane() -> contextvars.Context:
    """A copy of the current context naming no worker (`LANE`)."""
    ctx = contextvars.copy_context()
    ctx.run(LANE.set, None)
    return ctx


class Station:
    """A FIFO with `width` servers, over the service time its jobs are charged."""

    def __init__(self, width: int, diag_s: float = DIAG_S, gil: bool = False) -> None:
        if width < 1:
            raise ValueError(f"a station needs at least one server, got {width}")
        self.diag_s = diag_s
        self.cv = threading.Condition()
        # One row per job: [submitted, charged, done, start, completion, of
        # the charged the part that holds the interpreter lock].
        self.jobs: list[list] = []
        self.free = [float("-inf")] * width  # min-heap of server free times
        self.final = 0  # jobs[:final] are placed
        # With `gil`: the one interpreter lock, as its busy intervals in time
        # order; each locked section takes the first gap that fits it.
        self.gil = gil
        self.gil_busy: list[tuple[float, float]] = []
        self.gil_sections = 0

    def enqueue(self, t: float) -> int:
        with self.cv:
            self.jobs.append([t, 0.0, False, None, None, 0.0])
            return len(self.jobs) - 1

    def charge(self, k: int, d: float, gil: bool = False) -> None:
        with self.cv:
            self.jobs[k][1] += d
            if gil:
                self.jobs[k][5] += d

    def hold(self, t: float, d: float) -> float:
        """The event loop's own `d` seconds from `t` under the interpreter
        lock; returns their end."""
        with self.cv:
            return self._locked(t, d)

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
        # finished, not yet placed: (station index, job) -> its settle
        self.settle: dict[tuple[int, int], partial | None] = {}
        self.done = (
            queue.SimpleQueue()
        )  # (station index, k, settle) from the serving thread
        self.serial = ThreadPoolExecutor(1)  # service jobs, in submission order
        self.placing: asyncio.Future | None = None  # `placed`'s wait

    async def placed(self) -> None:
        """On the loop: until the loop is idle at the LP clock now, every service
        job submitted by then placed and nothing else due by now left to run, so
        whatever else runs at this instant has run, however its awaits fell
        against the wall (`CompassSelector.select` ends the wait)."""
        self.placing = self.loop.create_future()
        await self.placing

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.serial.shutdown(wait, cancel_futures=cancel_futures)
        super().shutdown(wait, cancel_futures=cancel_futures)

    def start_run(self) -> None:
        """Freeze the width: the pool's, less the wait jobs resident now; under
        lanes each worker's pool is as wide, with a lock of its own."""
        width = self._max_workers - self.passthrough
        gil = (os.environ.get(GIL_ENV) or "0") == "1"
        self.station = Station(width, gil=gil)
        if (lanes := getattr(self.loop, "lanes", None)) is not None:
            lanes.start(width, gil)

    @property
    def stations(self) -> list[Station]:
        """Each station its jobs go on: the loop's, then under lanes each
        worker's (`Lanes`); none before `start_run`."""
        if self.station is None:
            return []
        lanes = getattr(self.loop, "lanes", None)
        return [self.station, *(lanes.stations if lanes is not None else ())]

    def _station_index(self) -> int:
        """The station a job submitted now goes on: the running request's
        worker's under lanes, else the loop's."""
        k = LANE.get()
        return 0 if k is None or len(self.stations) == 1 else k + 1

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
        i = self._station_index()
        k = self.stations[i].enqueue(self.loop.time())
        out = Future()
        self.serial.submit(self._serve, i, k, partial(fn, *args, **kwargs), out)
        return out

    def _waited(self) -> None:
        self.passthrough -= 1

    def _serve(self, i: int, k: int, fn, out: Future) -> None:
        settle = None  # a job cancelled before it started is skipped, as the pool does
        if out.set_running_or_notify_cancel():
            job.cur = (self.stations[i], k)
            try:
                settle = partial(out.set_result, fn())
            except BaseException as e:  # noqa: BLE001 - the coroutine gets it
                settle = partial(out.set_exception, e)
            finally:
                job.cur = None
        self.done.put((i, k, settle))
        self.loop.call_soon_threadsafe(self.place)

    def place(self, wait: bool = False) -> None:
        """On the loop thread: place the jobs whose threads are done, so a placed
        job's timer is set before the clock moves; with `wait`, until none is
        open, warning for a job whose thread takes ``diag_s`` wall seconds."""
        while (wait and self.unresolved()) or not self.done.empty():
            try:
                i, k, settle = self.done.get(
                    timeout=self.station.diag_s if wait else None
                )
            except queue.Empty:
                logger.warning(
                    "an event-loop charge waits for station job %s, open after "
                    "%s wall seconds; still waiting",
                    self.open_job(),
                    self.station.diag_s,
                )
                clock.installed().diagnostics += 1
                i, k, settle = self.done.get()
            station = self.stations[i]
            self.settle[i, k] = settle
            for j in station.finish(k):
                done = self.settle.pop((i, j))
                if done is not None:
                    self.loop.call_at(station.completion(j), done)

    def unresolved(self) -> bool:
        """Whether a station holds a job not yet placed."""
        return any(station.unresolved() for station in self.stations)

    def open_job(self) -> str:
        """The first job not yet placed, by its station's index: ``<k>`` on
        the loop's station, ``<k> of worker <w>`` on a worker's."""
        for i, station in enumerate(self.stations):
            if station.unresolved():
                return f"{station.final}" + (f" of worker {i - 1}" if i else "")
        return "none"

    def unplaced(self) -> bool:
        """On the loop thread: whether a service job is submitted and not yet
        placed. It reads the station without its lock, since only the loop
        thread enqueues and places. A job counts until `place` takes it, its
        thread done or not."""
        return any(station.final < len(station.jobs) for station in self.stations)

    def idle(self) -> bool:
        """The loop is idle at the LP clock now: end `placed`'s wait, if there
        is one and every service job is placed; returns whether it ended one."""
        if self.placing is None or self.unresolved():
            return False
        placing, self.placing = self.placing, None
        if not placing.done():
            placing.set_result(None)
        return True


def charge(d: float, gil: bool = False) -> None:
    """Charge `d` to this thread's station job; with none open, in the run, the
    caller is the clock owner and advances the LP clock by `d`, on an event
    loop only once every open service job is placed, so one that completes
    inside the charge is not late. `advance_to` refuses any other thread before
    it places anything, so the loop's jobs are placed only on its own thread.
    On a loop that prices front-end workers (`Lanes`), a charge made for a
    request, `LANE` set, reserves its worker's loop instead, and the clock
    stays: the task's next step waits for the worker (`CompassEventLoop.call_soon`)."""
    cur = getattr(job, "cur", None)
    if cur is not None:
        cur[0].charge(cur[1], d, gil)
        return
    rt = clock.installed()
    if rt is not None and rt.in_run:
        loop = rt.loop if threading.current_thread() is rt.owner else None
        lanes = getattr(loop, "lanes", None)
        if lanes is not None and (k := LANE.get()) is not None:
            lanes.reserve(k, rt.now, d)
            return
        station = loop.executor.station if loop is not None else None
        if station is not None:
            if loop.executor.unplaced():
                loop.executor.place(wait=True)
            if station.gil:  # the loop's work holds the interpreter lock
                rt.advance_to(station.hold(rt.now, d))
                return
        rt.advance_to(rt.now + d)


#: ``1``: a several-item ``encode_batch`` is charged over its longest
#: encoding's ids (`wrap_encode_batch`); unset, empty or ``0``: over all of them.
BATCH_LONGEST_ENV = "COMPASS_TOKENIZER_BATCH_LONGEST"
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
    ``tokenizer.encode_batch`` term, for more; with `BATCH_LONGEST_ENV` set,
    `several` over the ids of the longest encoding alone, the batch's items
    being encoded in parallel. A call made inside a `wrap_encode` call is that
    call's to charge. The segment tokenizer's own work is charged over all the
    ids either way (`wrap_segment`)."""
    longest = (os.environ.get(BATCH_LONGEST_ENV) or "0") == "1"

    def charged(*args, **kwargs):
        encodings = encode_batch(*args, **kwargs)
        if not getattr(_in_encode, "on", False):
            tokens = sum(len(e.ids) for e in encodings)
            _encoded.ids = getattr(_encoded, "ids", 0) + tokens
            if len(encodings) == 1:
                charge(_price(one, tokens))
            elif longest:
                charge(_price(several, max((len(e.ids) for e in encodings), default=0)))
            else:
                charge(_price(several, tokens))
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


#: The most ids a decode `wrap_decode` remembers holds: a streaming frontend
#: decodes each stream's last few ids, and a simulated stream repeats one
#: filler id, so the same short spans come back.
MEMO_IDS = 64
#: How many decodes one `wrap_decode` remembers before it forgets them all.
MEMO_DECODES = 1 << 14


def wrap_decode(decode, rate):
    """`decode`, charging the current job `_price` of `rate`, a ``host`` entry's
    ``tokenizer.decode``. A decode of a token count outside the term's
    ``tokens`` is charged nothing and is a run-summary reason
    ``tokenizer:decode ...`` naming them.

    A decode is a pure function of its ids and arguments, so a call with at
    most `MEMO_IDS` ids, in a list or an int array, takes the text an equal
    call to this wrapper decoded before, if it is among the last
    `MEMO_DECODES` it remembers; it is charged as any call is."""
    lo, hi = (rate or {}).get("tokens", (0, math.inf))
    memo = {}

    def charged(ids, *args, **kwargs):
        if lo <= len(ids) <= hi:
            charge(_price(rate, len(ids)))
        elif (rt := clock.installed()) is not None:
            rt.refusals.append(
                f"tokenizer:decode of {len(ids)} tokens, outside the {lo} to "
                f"{hi} tokens its decode was fitted on"
            )
        key = _decode_key(ids, args, kwargs)
        if key is None:
            return decode(ids, *args, **kwargs)
        try:
            text = memo.get(key)
        except TypeError:  # an argument with no hash
            return decode(ids, *args, **kwargs)
        if text is None:
            text = decode(ids, *args, **kwargs)
            if len(memo) >= MEMO_DECODES:
                memo.clear()
            memo[key] = text
        return text

    return charged


def _decode_key(ids, args, kwargs) -> tuple | None:
    """The key `wrap_decode` remembers a decode of `ids` with `args` and
    `kwargs` by; None for ids it does not remember: more than `MEMO_IDS` of
    them, or in anything but a list or an array."""
    if len(ids) > MEMO_IDS:
        return None
    kind = type(ids)
    if kind is array.array:
        held = (ids.typecode, ids.tobytes())
    elif kind is list:
        held = tuple(ids)
    else:
        return None
    return kind, held, args, tuple(kwargs.items())


#: Timers that do not keep the run alive, by the qualified name of their
#: callback or of a coroutine on the stack that scheduled them: the API
#: server's periodic jobs (metrics refresh, collector watch) and uvicorn's
#: server tick.
DAEMON_TIMERS = frozenset({"_periodic", "Server.main_loop"})
#: uvicorn's keep-alive timeouts, by their callback's qualified name, which
#: run on the wall clock (`CompassEventLoop._keep_alive_on_wall`).
KEEP_ALIVE_TIMERS = frozenset(
    {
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
        # uvicorn's keep-alive timeouts on the wall clock: a heap of
        # (time.monotonic() deadline, order, handle) (`_keep_alive_on_wall`).
        self.wall_timers: list = []
        self._wall_order = itertools.count()
        # Requests read, not handed over: (channel, seq) -> (arrival, wake-up,
        # when its body is in, once it is read).
        self.held: dict[
            tuple[str, int], tuple[float, asyncio.Future, asyncio.Future]
        ] = {}
        # Called by `hand_over` before it orders the released requests: an
        # `HttpChannel` whose requests come on new connections resolves when
        # their bodies are in there, in their seqs' order (`HttpChannel._accept`).
        self.accepts: list = []
        # Requests woken and waiting for their turn, a heap of (order, turn);
        # `_give_turns` gives one turn at a time, and the request holds it
        # until it is counted handled, so the app gets them in that order.
        self.turns: list[tuple[tuple, asyncio.Future]] = []
        self.giving: asyncio.Task | None = None
        self.turn_over: asyncio.Future | None = None
        # Per output thread: its width-1 station, its open job, and the callbacks
        # that job posted.
        self.detok = threading.local()
        self.ended = None  # at the +inf grant: (last LP time, wall time() then)
        # Each front-end worker's loop under ``--api-server-count`` above one
        # (`set_api_servers`), else None.
        n = api_servers()
        self.lanes = Lanes(n, self.rt.me.name) if n > 1 else None
        super().__init__(CompassSelector(self))
        self.executor = SimExecutor(self)
        self.set_default_executor(self.executor)
        from atom.compass.run import fe_fastpaths

        fe_fastpaths.install()
        self.rt.loop = self
        self.stopped = None  # the signal that stopped the run, by name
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
                server = coro.cr_frame.f_locals["self"]
                server.should_exit = True
                if self.stopped is not None:  # what is open, only a grant finishes
                    server.config.timeout_graceful_shutdown = 0
                return
        for h in self._scheduled:
            h.cancel()
        self.stop()

    def stop_run(self, sig: int) -> None:
        """Signal `sig` ends the run at the LP clock; outside it, nothing."""
        if self.rt.in_run:
            self.stopped = signal.Signals(sig).name
            self.rt.end_run()
            self.finish(self.rt.now)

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

    def create_task(self, coro, *, name=None, context=None):
        # A server's task for a new request on a connection starts with no
        # worker, whatever context the request before it left the transport in.
        if (
            self.lanes is not None
            and context is None
            and LANE.get() is not None
            and getattr(coro, "__qualname__", "").endswith(NEW_REQUEST)
        ):
            context = _without_lane()
        return super().create_task(coro, name=name, context=context)

    def _add_reader(self, fd, callback, *args):
        # A transport's reads run with no worker, even when the request it
        # served last resumed them.
        if self.lanes is None or LANE.get() is None:
            return super()._add_reader(fd, callback, *args)
        return _without_lane().run(super()._add_reader, fd, callback, *args)

    def _add_writer(self, fd, callback, *args):
        if self.lanes is None or LANE.get() is None:
            return super()._add_writer(fd, callback, *args)
        return _without_lane().run(super()._add_writer, fd, callback, *args)

    def call_soon(self, callback, *args, context=None):
        # A request's step waits for its worker's loop (`Lanes`): a callback
        # whose context names a worker busy past now runs once it is free.
        lanes = self.lanes
        if lanes is not None:
            k = LANE.get() if context is None else context.get(LANE)
            if k is not None and lanes.free[k] > self.time():
                return self.call_at(lanes.free[k], callback, *args, context=context)
        return super().call_soon(callback, *args, context=context)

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
        if getattr(callback, "__qualname__", None) in KEEP_ALIVE_TIMERS:
            return self._keep_alive_on_wall(when - self.time(), callback, args, context)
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

    def _keep_alive_on_wall(self, delay, callback, args, context) -> asyncio.Handle:
        """uvicorn's keep-alive timeout after `delay` wall seconds, not on the
        LP clock (module docstring): the client's pool idle, on the wall clock,
        then always ends an idle connection first, as in a real deployment.
        It runs at the selector's first look at or after its deadline
        (`fire_wall_timers`); a late close is a close the client made first.
        Closing an idle connection decides nothing simulated, so it is off the
        LP clock altogether: no timer of the run's, no daemon deadline."""
        handle = asyncio.Handle(callback, args, self, context)
        deadline = time.monotonic() + max(delay, 0.0)
        heapq.heappush(self.wall_timers, (deadline, next(self._wall_order), handle))
        return handle

    def fire_wall_timers(self) -> bool:
        """Queue each keep-alive timeout whose wall deadline has passed and
        was not cancelled to run now; returns whether one was."""
        timers, fired = self.wall_timers, False
        if timers:
            wall = time.monotonic()
            while timers and timers[0][0] <= wall:
                _, _, handle = heapq.heappop(timers)
                if not handle.cancelled():
                    self._ready.append(handle)
                    fired = True
        return fired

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
        for accept in self.accepts:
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
                _, turn = heapq.heappop(self.turns)
                if turn.done():  # its request was cancelled waiting
                    continue
                self.turn_over = self.create_future()
                turn.set_result(None)
                await self.turn_over
        finally:
            self.giving = None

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
        if loop.fire_wall_timers():  # a keep-alive timeout is due: run it now
            return super().select(0)
        if not rt.in_run:  # before the run, or after the +inf grant
            return super().select(timeout)
        if loop.executor.station is None:
            loop.executor.start_run()
        # `timeout` is in time() units: it expires on the LP clock.
        deadline = math.inf if timeout is None else loop.time() + max(timeout, 0)
        while True:
            loop.hand_over()
            ready = super().select(0)
            if ready or loop.time() >= deadline:
                return ready
            # A positive timeout: nothing is ready or due, the loop is idle now.
            if not loop.handing_over() and loop.executor.idle():
                return ready
            if rt.inline_pending() or loop.executor.unresolved():
                # The LP clock stands still here: only an fd event ends the wait.
                unread = loop.unread()
                what = (
                    f"released {unread[1]} seq {unread[0]} is unread"
                    if unread
                    else (
                        f"station job {loop.executor.open_job()} is open"
                        if loop.executor.unresolved()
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
                # With messages sent ahead, the next event is the LP's own
                # step below its ceiling, which waits on nothing.
                if not hasattr(rt.conn, "fileno") or rt.ahead:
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
#: the default, smallest body (plus intake jitter) first; ``send``, as sent.
INTAKE_ORDER_ENV = "COMPASS_HTTP_INTAKE_ORDER"
INTAKE_ORDERS = ("body", "send")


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

    A request whose ``tracestate`` entry ends ``;n:1`` came on a new connection
    (the traffic LP's ``COMPASS_HARNESS_CONN_POOL``, which keeps aiperf's
    pooled connections on the clock): the frontend takes new connections in
    one at a time, in ``(arrival, seq)`` order, each one's body to its end
    before the next, so such a request's body is in at ``max(its arrival plus
    its relay's service, the previous new connection's) + fixed_s + body bytes
    x per_byte_s``, whatever its jitter; a request on a kept-alive connection
    is read at once with the others, as above. #752 DeepSeek-V4.1 Cell A v2: on
    a kept-alive connection the real frontend starts reading a 300 s burst's
    body 0.01-0.14 s (p50) after its send, all of them together, and they end
    in about their sizes' order; on a new one 5.2-5.5 s after, the heads
    reaching the app 20-30 a second, each body ending in the order its read
    began (Spearman +0.99). DEPA2 c512's burst comes 91-93% on new
    connections, so it is taken in about as sent; DPA4 c512's 87-93% on
    kept-alive ones, so smallest body first.

    A stamped request whose body is a cancel
    (`atom.compass.carriers.cancel_seq`) goes to no app: it is answered 204,
    and the request it names, if the app is still serving it, reads
    ``http.disconnect`` from its ``receive`` then. That is the only hang-up a
    stamped request reads; its socket closing is never handed on. Under a
    decode lead a relayed cancel, which its turn takes only after the request
    it names, first charges the loop the least intake the LP declares from
    its ``relay`` to the ``control`` it then sends its engine
    (`atom.compass.clock.channels.mark_decode_lead`), every cancel there
    being one traffic promised: a stated departure from ATOM's decode
    frontend, which aborts at once.

    An LP whose requests come in on a ``relay`` channel reads each one's stamp,
    a cancel's too, from its body's ``kv_transfer_params`` instead, decoding
    the body once (`atom.compass.carriers.decode_relayed`): the app's
    ``Request.json`` takes that decoding of the same bytes
    (`atom.compass.run.handoff`), handed on in the scope. An LP that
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

    Each count of a body's bytes, for its relay's service, its intake and its
    place in the order, includes the prompt token ids a hand-off reference in
    it stands for, as if they were inline
    (`atom.compass.run.handoff.inline_extra`).

    During the run, each event of a ``text/event-stream`` response body leaves
    with a comment line carrying its stamp on the LP's stream channel, looked
    up once a response (`atom.compass.carriers.stamp_split_events`); under a
    stream bypass, a ``[DONE]`` on the channel through the router
    (`atom.compass.carriers.stream_channels`). Each body
    message is one frame the app's stream yielded, so it must end in a blank
    line. With an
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
        self.by_body = intake_order() == "body"
        self.relay, self.per_event = relay(), http_stream()
        self.intake_end = -math.inf  # the LP time the last intake ended
        # New connections (`_accept`): when the last one taken in had its body
        # in, and each one read or reading, (channel, seq) -> [arrival, relay
        # service, when its body is in, its bytes once read].
        self.accept_end = -math.inf
        self.accepting: dict[tuple[str, int], list] = {}
        # http seq -> its hang-up, for each stamped request the app is serving
        self.hangups: dict[int, asyncio.Event] = {}
        self.cancel_s: float | None = None  # a relayed cancel's (`_cancel_s`)

    async def __call__(self, scope, receive, send):
        if LANE.get() is not None:
            # A request is no worker's until one takes it in, below.
            LANE.set(None)
        rt = clock.installed()
        relay_in = relay_out = hangup = None
        taken = [0]  # the request's body bytes, once taken in
        if rt is not None and scope["type"] == "http":
            relay_in = _relay(rt.table.channels_into(rt.me))
            relay_out = _relay(rt.table.channels_from(rt.me))
            send = _stamping_events(send, rt, self.per_event)
        if relay_out is not None:
            send = _stamping(send, rt, relay_out, self.relay, taken)
        service = 0.0  # the seconds its relay serves it for, where stated
        extra = 0  # the bytes its ids would add inline, less their reference's
        if relay_in is not None:
            body, receive = await _read_body(receive)
            decoded, got, service = decode_relayed(body)
            if decoded is not None:
                scope[RELAYED_JSON] = (body, decoded)
            extra = _inline_extra(body)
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
            wake, ready = loop.create_future(), loop.create_future()
            # Its body leaves the socket as it comes, not at its turn.
            reading = asyncio.ensure_future(_body_messages(receive))
            if relay_in is None and _new_conn(scope):
                if self._accept not in loop.accepts:
                    loop.accepts.append(self._accept)
                self.accepting[ch, seq] = [arrival, service, ready, None]
                reading.add_done_callback(partial(self._read_new, (ch, seq)))
            else:
                reading.add_done_callback(
                    partial(self._ready, ready, arrival, jitter, service, extra)
                )
            loop.held[ch, seq] = (arrival, wake, ready)
            lanes, lane = loop.lanes, None
            try:
                await wake
                async with loop.turn((ready.result(), arrival, seq, ch)):
                    # A request counts as handled only once nothing about it
                    # still waits on the socket.
                    body = await reading
                    cancelled = cancel_seq(body[0].get("body", b""))
                    nbytes = sum(len(m.get("body", b"")) for m in body) + extra
                    taken[0] = nbytes
                    if lanes is not None:
                        # Its worker takes it in: a cancel, the one serving
                        # the request it names, as the hang-up reaches it.
                        lane = (
                            lanes.assign(
                                seq, loop.time(), relay_in is None and _new_conn(scope)
                            )
                            if cancelled is None
                            else lanes.of.get(cancelled, cancelled % lanes.n)
                        )

                    def spend(d: float) -> None:
                        # On the loop, or on its worker's, behind what it took in.
                        if lane is None:
                            charge(d)
                        else:
                            lanes.reserve(lane, loop.time(), d)

                    if service and cancelled is None:
                        # The relay serves it on this loop, behind those ahead.
                        spend(service)
                    # A relayed cancel's hang-up, and the abort it sends, no
                    # sooner than the least intake declared.
                    relayed = cancelled is not None and relay_in is not None
                    if relayed and (least := self._cancel_s(rt, relay_in)):
                        spend(least)
                    if self.intake is not None and cancelled is None:
                        fixed, per_byte, idle = self.intake
                        last = (
                            self.intake_end if lane is None else lanes.intake_end[lane]
                        )
                        if arrival >= last:
                            fixed = idle
                        lo, hi = self.hull or (0, math.inf)
                        if lo <= nbytes <= hi:
                            spend(fixed + per_byte * nbytes)
                        elif (
                            self.extrap is not None and hi < nbytes <= hi * self.extrap
                        ):
                            at, cost = loop.time(), fixed + per_byte * nbytes
                            if lane is not None:
                                at = max(at, lanes.free[lane])
                            spend(cost)
                            self.extrapolated(
                                rt.me.name, nbytes, (lo, hi), self.extrap, at, cost
                            )
                        else:
                            rt.refusals.append(
                                f"http:intake of a {nbytes}-byte body, outside the "
                                f"{lo:.0f} to {hi:.0f} bytes its http_intake was "
                                "fitted on"
                            )
                        if lane is None:
                            self.intake_end = loop.time()
                        else:
                            lanes.intake_end[lane] = max(loop.time(), lanes.free[lane])
                    with rt.lock:
                        rt.count_done_locked(ch, seq)
            finally:
                reading.cancel()  # a request cancelled before its body was read
            if lane is not None:
                # The rest of it runs on its worker, once its intake there ends.
                LANE.set(lane)
                await lanes.until(loop, lane, lanes.free[lane])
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
                if lane is not None:  # its connection idles in the client's pool
                    lanes.release(seq, loop.time())

    def _cancel_s(self, rt, relay_in: str) -> float:
        """The seconds a cancel relayed on `relay_in` charges the loop before
        its hang-up: the least delay `rt`'s LP declares from it to a send on
        its ``control`` channels, 0 s where it declares none."""
        if self.cancel_s is None:
            delays = [
                rt.table.reaction_delay(relay_in, c.name)
                for c in rt.table.channels_from(rt.me)
                if ":control#" in c.name
            ]
            self.cancel_s = min((d for d in delays if d < math.inf), default=0.0)
        return self.cancel_s

    def _ready(
        self,
        ready: asyncio.Future,
        arrival: float,
        jitter: float,
        service: float,
        extra: int,
        reading,
    ) -> None:
        """Resolve `ready` with when the request's body, read at once with the
        others', is in: its arrival plus its relay's `service` and its own
        intake, ``fixed_s + (body bytes + extra + jitter) x per_byte_s``, with
        `extra` the bytes its ids would add inline, which depends on nothing
        the wall decides, or under ``COMPASS_HTTP_INTAKE_ORDER=send`` its
        arrival plus `service` alone; a cancel's after every request it can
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
            nbytes = sum(len(m.get("body", b"")) for m in reading.result()) + extra
            ready.set_result(arrival + service + fixed + per_byte * (nbytes + jitter))

    def _read_new(self, key: tuple[str, int], reading) -> None:
        """A request on a new connection has its body read: note its bytes for
        `_accept`; one never read, or a cancel, is in at its arrival, as
        `_ready` has it."""
        entry = self.accepting.get(key)
        if entry is None:
            return
        if reading.cancelled() or reading.exception() is not None:
            del self.accepting[key]
            if not entry[2].done():
                entry[2].set_result(entry[0])
            return
        body = reading.result()
        if cancel_seq(body[0].get("body", b"")) is not None:
            del self.accepting[key]
            if not entry[2].done():
                entry[2].set_result(math.inf)
            return
        entry[3] = sum(len(m.get("body", b"")) for m in body)

    def _accept(self, loop: "CompassEventLoop") -> None:
        """Take in the released requests on new connections one at a time, in
        ``(arrival, seq)`` order, up to the first whose body is not read yet:
        each one's body is in at ``max(arrival + service, the previous one's) +
        fixed_s + body bytes x per_byte_s``, which depends on nothing the wall
        decides."""
        rt = loop.rt
        with rt.lock:
            released = sorted(
                (entry[0], seq, ch)
                for (ch, seq), entry in self.accepting.items()
                if rt.is_released(ch, seq)
            )
        fixed, per_byte, _ = self.intake or (0.0, 0.0, 0.0)
        lanes = loop.lanes
        for _, seq, ch in released:
            arrival, service, ready, nbytes = self.accepting[ch, seq]
            if nbytes is None:
                return
            del self.accepting[ch, seq]
            if lanes is not None:
                # Each worker accepts on its own socket, one at a time.
                k = lanes.assign(seq, loop.time(), new=True)
                end = max(arrival + service, lanes.accept_end[k])
                lanes.accept_end[k] = end + fixed + per_byte * nbytes
                if not ready.done():
                    ready.set_result(lanes.accept_end[k])
                continue
            self.accept_end = (
                max(arrival + service, self.accept_end) + fixed + per_byte * nbytes
            )
            if not ready.done():
                ready.set_result(self.accept_end)


def _new_conn(scope) -> bool:
    """Whether a request's ``tracestate`` header lines say it came on a new
    connection (`atom.compass.carriers.tracestate_new_conn`)."""
    return tracestate_new_conn(
        ",".join(
            v.decode("latin-1")
            for k, v in scope.get("headers", ())
            if k.lower() == b"tracestate"
        )
    )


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
    stream = final = None  # the LP's stream channels, looked up at the first event

    async def stamping(message):
        nonlocal events, ended, stream, final
        if ended:
            return
        if message["type"] == "http.response.start":
            content_type = dict(message.get("headers", [])).get(b"content-type", b"")
            events = content_type.startswith(b"text/event-stream")
        elif events and rt.in_run:
            *sent, tail = message.get("body", b"").decode().split("\n\n")
            lanes, k = getattr(getattr(rt, "loop", None), "lanes", None), LANE.get()
            if lanes is not None and k is not None:
                # Its worker writes the events once free, then stamps them.
                n = sum(1 for e in sent if not e.endswith("data: [DONE]"))
                d = per_event * n if per_event else 0.0
                await lanes.until(rt.loop, k, lanes.reserve(k, rt.loop.time(), d))
            elif per_event:
                n = sum(1 for e in sent if not e.endswith("data: [DONE]"))
                if n:
                    charge(per_event * n)
            if stream is None:
                stream, final = stream_channels(rt)
            text = stamp_split_events(sent, tail, rt, stream, final)
            message = {**message, "body": text.encode()}
            if text.endswith("\ndata: [DONE]\n\n"):
                ended, message["more_body"] = True, False
        await send(message)

    return stamping


def _inline_extra(body: bytes) -> int:
    """`atom.compass.run.handoff.inline_extra`: the bytes the ids `body`'s
    hand-off reference stands for would add to it inline, less its own."""
    from atom.compass.run.handoff import inline_extra

    return inline_extra(body)


def _stamping(send, rt, ch: str, relay=None, taken=(0,)):
    """`send`, holding a JSON response back until its body is whole, to stamp it
    for `ch`, arriving at the channel's lookahead; with `relay`,
    `atom.compass.run.relay`'s ``(fixed_s, per_byte_s, router_s)``, carrying
    ``fixed_s + bytes x per_byte_s - router_s`` where that is positive as the
    relay's service time (`carriers.RELAY_SERVICE`), which the receiving
    `HttpChannel` charges on its loop. ``bytes`` are those of the request the
    router builds for decode from the client's request, whose body's bytes
    `taken` holds, and this response's prompt token ids: the two bodies'
    bytes, the ids counted as if inline where a reference stands for them.

    An early-handoff prefill's NDJSON answer (ATOM #3773 + #3976,
    ``x-atom-pd-early-handoff: 1``) goes out as it comes, line by line: its line
    1, the handoff, is stamped for `ch` as a JSON response is, and its line 2,
    ``atom_pd_prefill_done``, where the LP sends on a ``done`` channel (LP
    router's, `atom.compass.clock.channels.DONE`), for that channel, under its
    own ``compass`` key; any other line, or line 2 with no such channel, as is.
    """
    start, chunks = None, []
    lines: list | None = None  # an NDJSON answer's: [lines sent, bytes held]

    async def stamping(message):
        nonlocal start, lines
        if message["type"] == "http.response.start":
            headers = message.get("headers", [])
            if (b"x-atom-pd-early-handoff", b"1") in headers:
                lines = [0, b""]
                return await send(message)
        if lines is not None and message["type"] == "http.response.body":
            return await _early_lines(send, rt, ch, relay, taken, lines, message)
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
        lanes, k = getattr(getattr(rt, "loop", None), "lanes", None), LANE.get()
        if lanes is not None and k is not None:
            # Its worker sends it once free.
            await lanes.until(rt.loop, k, lanes.reserve(k, rt.loop.time(), 0.0))
        if relay is not None:
            fixed_s, per_byte_s, router_s = relay
            size = taken[0] + len(raw) + _inline_extra(raw)
            extra = fixed_s + size * per_byte_s - router_s
            service = extra if extra > 0 else None
        body = with_relay_stamp(raw, lambda: rt.stamp_send(ch), service)
        headers = [(k, v) for k, v in start["headers"] if k != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    return stamping


async def _early_lines(send, rt, ch: str, relay, taken, lines: list, message) -> None:
    """`_stamping` of one body message of an early-handoff NDJSON answer:
    each whole line it completes goes out stamped as its place says, a tail
    held for the next message; the last message sends what is held as is.
    On a front-end worker's lane each line waits for its worker, as a JSON
    relay does."""
    held = lines[1] + message.get("body", b"")
    lanes, k = getattr(getattr(rt, "loop", None), "lanes", None), LANE.get()
    if lanes is not None and k is not None and b"\n" in held:
        await lanes.until(rt.loop, k, lanes.reserve(k, rt.loop.time(), 0.0))
    more = message.get("more_body", False)
    out = []
    while (cut := held.find(b"\n")) >= 0:
        line, held = held[: cut + 1], held[cut + 1 :]
        if lines[0] == 0:
            raw, service = line[:-1], None
            if relay is not None:
                fixed_s, per_byte_s, router_s = relay
                size = taken[0] + len(raw) + _inline_extra(raw)
                extra = fixed_s + size * per_byte_s - router_s
                service = extra if extra > 0 else None
            line = with_relay_stamp(raw, lambda: rt.stamp_send(ch), service) + b"\n"
        elif lines[0] == 1 and rt.in_run:
            done = next(
                (
                    c.name
                    for c in rt.table.channels_from(rt.me)
                    if c.name.endswith(":done")
                ),
                None,
            )
            if done is not None:
                doc = json.loads(line)
                arrival, seq = rt.stamp_send(done)
                doc["compass"] = f"a:{arrival!r};s:{seq}"
                line = json.dumps(doc, separators=(",", ":")).encode() + b"\n"
        lines[0] += 1
        out.append(line)
    if not more:
        out.append(held)
        held = b""
    lines[1] = held
    await send({**message, "body": b"".join(out), "more_body": more})
