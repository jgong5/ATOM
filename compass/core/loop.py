# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The frontend LP's tokenizer station: thread-pool jobs on the simulated clock.

Tokenization runs for real, for its result, and is charged a modelled duration
for its time. A `Station` is a multi-server FIFO over that charged time: job k,
submitted at ``t_k``, starts at ``s_k = max(t_k, earliest free server)`` and
completes at ``c_k = s_k + its charged service``. Jobs are placed in submission
order, whatever order their real threads finish in. `SimExecutor` also runs its
service jobs for real one at a time, in submission order, so a side effect two
jobs at one instant share, such as an id each job draws from one counter, follows
the station's order and not the threads'.

`SimExecutor` is the event loop's default executor. From `SimExecutor.start_run`
on, `classify` sorts every job by name: the engine's (its ``service_jobs`` and
``module_service_jobs`` parts) are service jobs on the station; ``Queue.get``
is a wait job passed straight through, since a channel event completes it and
zero simulated time is right; anything else is refused, so a job the engine
later adds to the pool is reported, not timed as free.
A service job's result reaches its coroutine at ``c_k``, through ``call_at``,
set when the job is placed: by default only at the loop's deterministic points
(`LP_PLACE_ENV`, below). Under ``COMPASS_LP_PLACE=0`` its job's thread posts
the placement that sets that timer; a result due once placed fires the loop
turn after the one the post lands in, which follows the wall. Under
``COMPASS_LOOP_PLACE_ON_LOOP=1`` (`PLACE_ON_LOOP_ENV`, which takes
``COMPASS_LP_PLACE=0``) the thread only wakes the loop, and a job is placed on
the loop's own turns: by a charge on the loop thread, which waits for every
open job, or once the loop is idle at its instant, so the turn a result fires
in follows the LP clock alone.

A thread serving a station job reads the clock as the job's start plus the
service charged so far (`compass.core.runtime.current_job_time`).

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

With ``COMPASS_TOKENIZER_GIL_TOKEN_S=<seconds>`` (`GIL_TOKEN_ENV`) as well, a
station job's encode charges (`wrap_encode`, `wrap_encode_batch`) hold the lock
for that many seconds per token they encode, at most the charge itself: the
Python side of a fast-tokenizer call, the ids handed back to the interpreter one
object a token, runs under it while the backend's own encode releases it. A lone
job's time is unchanged; only jobs and loop work that contend for the lock wait.
Unset, empty or ``0``, encode charges hold no lock, as before; it acts only
under ``COMPASS_TOKENIZER_GIL=1``. With ``COMPASS_TOKENIZER_GIL_SPREAD=<n>``
(`GIL_SPREAD_ENV`) a job's locked share is cut into n equal pieces, each after
an equal slice of its own work, as the segment tokenizer interleaves its Python
work with each backend call; unset or ``1`` all of it follows the job's own
work, as before. Cell B DeepSeek-V4.1 1P1D (P at DP2):
in the hi record's c307 burst the API loop takes ~40 requests a second for 5 s
(heads 84 in the first second, then 37-48 a second), each request's body read
stretching from 0.3 ms alone to 456 ms on average, while ~8 cores of tokenizer
threads run its tokenizer jobs (196 ms CPU each): the loop starves for the lock.

With ``COMPASS_HTTP_ADMIT=<params.json | shipped name>`` (`ADMIT_ENV`)
the lock is shared, not taken whole (`SharedLock`): CPython hands the GIL
round-robin among the threads that want it every switch interval
(``sys.getswitchinterval()``, 5 ms, short against the sections here), so each
of n open sections, a job's locked share after its own work and each event-loop
charge, runs at 1/n of its rate; it is work-conserving, a lone section's time
is unchanged, and an open job's completion moves (its timer with it) whenever
a section joins. No term of its own: the locked and free parts are the law's,
as above. The hi c307 (1P1D) 300 s burst, CAL real record: the API loop's CPU
share over a receive's wait is 0.54 / 0.38 / 0.26 / 0.21 / 0.13 with 1 / 2 /
2.5 / 3.5 / 4+ tokenizer threads in their Python part, about ``1 / (1 + k)``,
where the first-gap lock runs the loop at its whole rate in any gap. Its
HTTP-side part is `HttpChannel`'s head lag; a params set with ``loop`` terms
also charges prefill's loop for the JSON response it relays (`_stamping`),
once that response has left the transport (`_flush_writes`). It needs ``COMPASS_TOKENIZER_GIL=1``
and ``COMPASS_HTTP_INTAKE_UVLOOP=1`` and refuses ``COMPASS_TOKENIZER_GIL_SPREAD``
above 1; unset, empty or ``0``, nothing changes.

With ``COMPASS_LP_PLACE=1`` (`LP_PLACE_ENV`) what other threads hand the loop
takes effect only at deterministic points of it. The station's serial thread
and the output threads post only a wake-up as they finish; a station job is
placed (its server, completion and result timer, the completions it moves) by
a loop charge, which places every job submitted so far before it holds the
lock (`charge`), or at the loop's idle point at its LP instant
(`CompassSelector.select`: no callback ready), which places them too, then
inserts the timers of the frames the output threads ended, in (completion,
channel, seq) order, once no frame is with an output thread. Under ``0`` a
job is placed, and a frame's timer set, in whichever loop iteration first
handles its thread's post, among that instant's other work, so the order of
results due at one instant follows the wall (IRS hi c307 runs on two
hosts, or on one at two loads, part at a station server-free time). With
``COMPASS_STATION_TRACE=1`` (`STATION_TRACE_ENV`) the station's submits,
placements, loop holds, moved completions and frame timers are written, on the
LP clock, to ``station.trace`` in the frontend's step record.

``COMPASS_LP_PLACE=2``, the default (unset or empty), places station jobs as
``1`` does and inserts the ended frames' timers at EVERY iteration of the loop
(`CompassSelector.select`, with a callback ready or not), not only at its idle
point: a thread's post runs in the loop's next iteration, after the callback
that was running, as asyncio and uvloop run a ``call_soon_threadsafe``
callback, not once the loop next has
nothing ready (IRSW3 w1c16: under ``1`` a D frontend's frames waited out
a chain of body-parse callbacks, >1 ms past the next iteration for 0.86% of
them, at most 254 ms). The frames there are exactly those handled by then:
the loop thread makes every release, and one on a thread channel returns only
once its thread is back at its wait point (`LPRuntime._step_through`), its
frame recorded (`job_end`), so no frame is with an output thread at a select;
it is checked (`frames_settled`).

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
earliest daemon timer (`_is_daemon`) as ``t_daemon``. While a released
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
Building the loop installs the engine's front-end fast paths (`PARTS`), such
as anyio's memory streams and uvicorn's h11 body send with the same awaits and
bytes, at less CPU per streamed message.
The loop calls the engine under simulation only through the parts its adapter
registers (`register`).
"""

import array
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
import warnings
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

from compass.core import runtime as clock
from compass.core.carriers import (
    RELAYED_JSON,
    answer_channel,
    answer_header,
    cancel_seq,
    decode_relayed,
    stamp_split_events,
    stream_channels,
    tracestate_jitter,
    tracestate_new_conn,
    with_relay_stamp,
)
from compass.core.runtime import DIAG_S, job
from compass.core.switches import switch_on

logger = logging.getLogger("compass")

#: The parts of the engine under simulation the loop calls or reads, by name,
#: which the engine's adapter registers, all of them, before a loop is made
#: (`register`):
#: ``fast_paths()`` installs the front end's fast paths, once a process;
#: ``record_dir()`` is the directory a recording run writes to, or None;
#: ``intake_terms()`` is the `IntakeTerms` an `HttpChannel` charges;
#: ``stamp_router_conn(arrival, new, conn)`` stamps a request's router connection;
#: ``inline_extra(body)`` is the bytes the ids a body's hand-off reference
#: stands for would add to it inline, less its own;
#: ``id_count(ids)`` is the ids a ``prompt_token_ids`` list holds, those a
#: hand-off reference stands for counted;
#: ``settle_at_send()`` has the engine's request sends settle their triggers
#: (`settle_trigger`), once a process;
#: ``service_jobs`` is the bare or qualified function names of the jobs the
#: API server hands its executor that are service jobs (`classify`), and
#: ``module_service_jobs`` those matched by module and qualified name;
#: ``uv_step_jobs`` maps the service jobs whose results resume a request's two
#: later loop steps to that step, 0 or 1 (`INTAKE_UVLOOP_STEPS_ENV`);
#: ``daemon_timers`` is the qualified names of the engine's timers that do
#: not keep the run alive (`_is_daemon`);
#: ``admit_params_dir`` is the directory of the shipped `ADMIT_ENV` parameters;
#: ``server_keep_alive()`` is the seconds the API server keeps an idle
#: connection open;
#: ``early_handoff_header`` is the header an early handoff's answer carries
#: (`_stamping`), or None for an engine with none.
PARTS = (
    "fast_paths",
    "record_dir",
    "intake_terms",
    "stamp_router_conn",
    "inline_extra",
    "id_count",
    "settle_at_send",
    "service_jobs",
    "module_service_jobs",
    "uv_step_jobs",
    "daemon_timers",
    "admit_params_dir",
    "server_keep_alive",
    "early_handoff_header",
)
_parts: dict[str, object] = {}


class IntakeTerms(NamedTuple):
    """The terms an `HttpChannel` charges, each None where the run states none."""

    #: ``(fixed_s, per_byte_s, idle_s)``: taking in one HTTP request.
    intake: tuple[float, float, float] | None
    #: The body bytes ``(lo, hi)`` the intake term was fitted over.
    hull: tuple[float, float] | None
    #: Hands in an intake charged outside the hull.
    extrapolated: Callable
    #: The intake term's bytes part, a function of n bytes.
    intake_bytes: Callable | None
    #: ``(fixed_s, per_byte_s, router_s)``: relaying one response to decode.
    relay: tuple[float, float, float] | None
    #: The relay term's bytes part, a function of n bytes.
    relay_bytes: Callable | None
    #: ``per_event_s``: sending one SSE event of a streamed response.
    stream: float | None
    #: Whether the intake term states a knot in its bytes part.
    knot: bool


def register(**parts) -> None:
    """Register the engine's `PARTS` with the loop, all of them at once."""
    if parts.keys() != set(PARTS):
        raise ValueError(
            f"the event loop calls the parts {', '.join(PARTS)}; "
            f"registered {', '.join(sorted(parts)) or 'none'}"
        )
    _parts.update(parts)


def part(name: str):
    """The engine's part `name` (`PARTS`), registered with `register`."""
    try:
        return _parts[name]
    except KeyError:
        raise LookupError(
            f"the event loop's part {name!r} is not registered: the engine's "
            "adapter registers its parts (register) before a loop is made"
        ) from None


#: ``1``: a station keeps one interpreter lock (`Station`'s ``gil``); unset,
#: empty or ``0``: none.
GIL_ENV = "COMPASS_TOKENIZER_GIL"
#: Seconds per encoded token a station job's encode charges hold that lock
#: (module docstring); unset, empty or ``0``: none.
GIL_TOKEN_ENV = "COMPASS_TOKENIZER_GIL_TOKEN_S"


def gil_token_s() -> float:
    """`GIL_TOKEN_ENV`'s seconds a token, 0 when unset or empty; a value that
    is not a finite non-negative number is refused."""
    raw = os.environ.get(GIL_TOKEN_ENV) or "0"
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{GIL_TOKEN_ENV}={raw!r} is not a non-negative number of seconds"
        )
    return value


#: The slices a station job's locked share is cut into, each after an equal
#: slice of the job's own work (module docstring); unset, empty or ``1``: one,
#: all of it after the job's own work.
GIL_SPREAD_ENV = "COMPASS_TOKENIZER_GIL_SPREAD"


def gil_spread() -> int:
    """`GIL_SPREAD_ENV`'s slices, 1 when unset or empty; a value that is not
    a positive integer is refused."""
    raw = os.environ.get(GIL_SPREAD_ENV) or "1"
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{GIL_SPREAD_ENV}={raw!r} is not a positive integer")
    return int(raw)


#: How long a station's lock remembers its sections behind the latest one taken,
#: and how often (in sections taken) it forgets the older ones.
GIL_KEEP_S = 60.0
GIL_PRUNE_EVERY = 4096

#: ``<params.json | shipped name>``: the prefill frontend's admit order:
#: the station's lock shared (`SharedLock`) and an HTTP request's head lag
#: (`HttpChannel`); unset, empty or ``0``: neither, as before.
ADMIT_ENV = "COMPASS_HTTP_ADMIT"

#: ``2`` (unset or empty) or ``1``: the tokenizer station's placements and the
#: output threads' frame posts take effect only at deterministic points of the
#: loop (module docstring); ``0``: in whichever loop iteration takes the post.
LP_PLACE_ENV = "COMPASS_LP_PLACE"
#: ``1``: a frontend recording its steps writes the station's events, on the
#: LP clock, to ``station.trace`` beside them (a diagnostic; it charges nothing).
STATION_TRACE_ENV = "COMPASS_STATION_TRACE"


def lp_place() -> int:
    """`LP_PLACE_ENV`: ``2`` (frames timed at every loop iteration; unset or
    empty) or ``1`` (at the idle point) on, ``0`` off; anything else is refused."""
    raw = os.environ.get(LP_PLACE_ENV) or "2"
    if raw not in ("0", "1", "2"):
        raise ValueError(f"{LP_PLACE_ENV}={raw!r}; it takes 0, 1 or 2")
    return int(raw)


def _wake() -> None:
    """A thread's post that only wakes the loop (`LP_PLACE_ENV`): what the post
    stands for takes effect at the loop's next deterministic point."""


def http_admit() -> dict | None:
    """`ADMIT_ENV`'s parameters, None when unset, empty or ``0``: the JSON at
    that path, or the shipped one of that name (``admit_params_dir``). Refused
    without a finite non-negative ``head_s_per_byte``, without
    ``COMPASS_TOKENIZER_GIL=1`` or ``COMPASS_HTTP_INTAKE_UVLOOP=1`` (the lock it
    shares and the poll phases its head lag feeds), or with
    ``COMPASS_TOKENIZER_GIL_SPREAD`` above 1."""
    raw = os.environ.get(ADMIT_ENV) or "0"
    if raw == "0":
        return None
    path = (
        Path(raw)
        if raw.endswith(".json") or os.sep in raw
        else part("admit_params_dir") / f"{raw}.json"
    )
    if not path.is_file():
        raise ValueError(f"{ADMIT_ENV}={raw!r}: no parameters at {path}")
    params = json.loads(path.read_text())
    head = params.get("head_s_per_byte")
    if not isinstance(head, (int, float)) or not 0 <= head <= sys.float_info.max:
        raise ValueError(
            f"{ADMIT_ENV}={raw!r}: head_s_per_byte {head!r} is not a non-negative number"
        )
    loop = params.get("loop")
    if loop is not None:
        for k in ("response_s", "response_token_s"):
            v = loop.get(k) if isinstance(loop, dict) else None
            if not isinstance(v, (int, float)) or not 0 <= v <= sys.float_info.max:
                raise ValueError(
                    f"{ADMIT_ENV}={raw!r}: loop {k} {v!r} is not a non-negative number"
                )
    if (os.environ.get(GIL_ENV) or "0") != "1":
        raise ValueError(
            f"{ADMIT_ENV} shares the station's interpreter lock: it needs {GIL_ENV}=1"
        )
    if not intake_uvloop():
        raise ValueError(
            f"{ADMIT_ENV}'s head lag feeds the uvloop intake: it needs {INTAKE_UVLOOP_ENV}=1"
        )
    if gil_spread() != 1:
        raise ValueError(
            f"{ADMIT_ENV} takes a job's locked share whole: {GIL_SPREAD_ENV} must be 1"
        )
    return params


class SharedLock:
    """Under `ADMIT_ENV`, a station's interpreter lock as a work-conserving
    fluid processor-sharing server (module docstring): each section, ``key ->``
    its locked seconds, joins at its time, and while n are open each runs at
    1/n of its rate. The state stands at `t`; sections that join later (a job's
    locked share, after its own work) wait in `joins`; `done` holds each
    section's completion once past, `fresh` the keys done since `take_fresh`."""

    #: Locked seconds below which a section has ended (float residue).
    EPS = 1e-12

    def __init__(self) -> None:
        self.t = -math.inf
        self.open: dict = {}
        self.joins: list = []  # heap of (time, order, key, seconds)
        self.order = itertools.count()
        self.done: dict = {}
        self.fresh: list = []

    def join(self, t: float, key, seconds: float) -> None:
        """Section `key` of `seconds` opens at `t` (not before `self.t`)."""
        heapq.heappush(self.joins, (max(t, self.t), next(self.order), key, seconds))

    @staticmethod
    def _run(t, open_, joins, until=math.inf, stop=None):
        """Serve `open_` (mutated) from `t`, letting `joins` (a heap, mutated)
        in at their times, up to `until` or until section `stop` has ended;
        returns ``(the time reached, {key: completion} of those that ended)``."""
        done = {}
        while True:
            while joins and joins[0][0] <= t:
                _, _, k, w = heapq.heappop(joins)
                open_[k] = open_.get(k, 0.0) + w
            for k in [k for k, w in open_.items() if w <= SharedLock.EPS]:
                del open_[k]
                done[k] = t
            if (stop is not None and stop in done) or t >= until:
                return t, done
            nxt = joins[0][0] if joins else math.inf
            if not open_:
                if min(nxt, until) == math.inf:
                    return t, done
                t = min(nxt, until)
                continue
            n, least = len(open_), min(open_.values())
            end = t + least * n
            if end <= min(nxt, until):
                for k, w in open_.items():
                    open_[k] = 0.0 if w - least <= SharedLock.EPS else w - least
                t = end
            else:
                to = min(nxt, until)
                share = (to - t) / n
                for k in open_:
                    open_[k] -= share
                t = to

    def _note(self, got: dict) -> None:
        self.done.update(got)
        self.fresh.extend(got)

    def advance(self, t1: float) -> None:
        """Serve the open sections up to `t1`."""
        if t1 > self.t:
            self.t, got = self._run(self.t, self.open, self.joins, until=t1)
            self._note(got)

    def hold(self, t: float, d: float) -> float:
        """The event loop's own `d` seconds from `t` as one section; serves
        every section to its end and returns that end."""
        self.advance(t)
        t = max(t, self.t)
        if d <= 0:
            return t
        if not self.open and not (self.joins and self.joins[0][0] < t + d):
            self.t = t + d  # alone in the lock throughout
            return self.t
        key = ("loop", next(self.order))
        self.open[key] = d
        self.t, got = self._run(t, self.open, self.joins, stop=key)
        got.pop(key)
        self._note(got)
        return self.t

    def project(self) -> dict:
        """Each open or joining section's completion with no section added."""
        return self._run(self.t, dict(self.open), list(self.joins))[1]

    def take_fresh(self) -> list:
        fresh, self.fresh = self.fresh, []
        return fresh

    def busy_at(self, t: float) -> bool:
        """Whether a job's section is open at `t` (at or after `self.t`)."""
        self.advance(t)
        return any(k[0] == "job" for k in self.open)


class Refused(Exception):
    """An operation the simulation declines; ``args[0]`` is ``(source, name)``."""


class Station:
    """A FIFO with `width` servers, over the service time its jobs are charged."""

    def __init__(
        self,
        width: int,
        diag_s: float = DIAG_S,
        gil: bool = False,
        spread: int = 1,
        shared: bool = False,
    ) -> None:
        if width < 1:
            raise ValueError(f"a station needs at least one server, got {width}")
        if spread < 1:
            raise ValueError(
                f"a job's locked share is spread over at least one slice, got {spread}"
            )
        if shared and (not gil or spread != 1):
            raise ValueError(
                "a shared lock is the station's one lock (gil) with each job's share whole (spread 1)"
            )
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
        # The slices a job's locked share is cut into, between equal slices of
        # its own work (`GIL_SPREAD_ENV`); 1: all of it after its own work.
        self.spread = spread
        # Under ADMIT_ENV: the lock shared (`SharedLock`) in place of the
        # first-gap busy intervals, and the hook told each placed job whose
        # completion moved (`SimExecutor._moved`), as {job: completion}.
        self.shared = SharedLock() if shared else None
        self.moved = None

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
        lock; returns their end. Under the shared lock, the open jobs'
        completions it moves are handed to `moved`."""
        if self.shared is None:
            with self.cv:
                return self._locked(t, d)
        with self.cv:
            end = self.shared.hold(t, d)
            moved = self._reproject()
        if moved and self.moved is not None:
            self.moved(moved)
        return end

    def held_at(self, t: float) -> bool:
        """Whether a locked section covers `t` (under the shared lock: a job's
        section is open at `t`, the loop's clock)."""
        with self.cv:
            if self.shared is not None:
                return self.shared.busy_at(t)
            return self.free_at(t) > t

    def free_at(self, t: float) -> float:
        """The first instant from `t` that no locked section covers: `t`
        itself under the shared lock, where work of no length waits for none."""
        with self.cv:
            i = bisect.bisect_right(self.gil_busy, (t, math.inf))
            return max(t, self.gil_busy[i - 1][1]) if i else t

    def _reproject(self) -> dict:
        """Under the shared lock: set each placed job's completion to the one
        the lock now gives it (projected for an open one, its own once past);
        returns ``{job: completion}`` of those that moved."""
        shared, moved = self.shared, {}
        if not shared.open and not shared.joins and not shared.fresh:
            return moved
        got = shared.project()
        for key in shared.take_fresh():
            got.setdefault(key, shared.done[key])
        for key, c in got.items():
            if key[0] == "job" and self.jobs[key[1]][4] != c:
                self.jobs[key[1]][4] = c
                moved[key[1]] = c
        return moved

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
                if self.gil and row[5] > 0 and self.spread > 1:
                    # Its own work in `spread` slices, each followed by an
                    # equal piece of its locked share where that fits.
                    own, piece, t = row[1] - row[5], row[5] / self.spread, row[3]
                    for _ in range(self.spread):
                        t = self._locked(t + own / self.spread, piece)
                    row[4] = t
                elif self.shared is not None and row[5] > 0:
                    # Its own work first, then its locked share in the shared
                    # lock: its completion as projected now; later sections
                    # move it (`_reproject`).
                    key = ("job", self.final)
                    self.shared.join(row[4] - row[5], key, row[5])
                    row[4] = self.shared.project()[key]
                elif self.gil and row[5] > 0:
                    # Its own work first, then its locked share where it fits.
                    row[4] = self._locked(row[4] - row[5], row[5])
                heapq.heappush(self.free, row[4])
                self.final += 1
            moved = self._reproject() if self.shared is not None else None
            self.cv.notify_all()
        if moved and self.moved is not None:
            self.moved(moved)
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
    """``service``, ``wait`` or ``refuse``: the job registry, by qualified name
    (the ``service_jobs`` and ``module_service_jobs`` parts)."""
    name = job_name(fn)
    service = part("service_jobs")
    if name in service or name.rpartition(".")[2] in service:
        return "service"
    module = f"{getattr(_job(fn), '__module__', None)}.{name}"
    if module in part("module_service_jobs"):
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
        self._width: int | None = None
        self.refusals: list[str] = []  # run-summary reasons, ``executor:<name>``
        self.settle: dict[int, partial | None] = {}  # finished, not yet placed
        self.done = queue.SimpleQueue()  # (k, settle) from the serving thread
        self.serial = ThreadPoolExecutor(1)  # service jobs, in submission order
        self.placing: asyncio.Future | None = None  # `placed`'s wait
        # COMPASS_HTTP_INTAKE_UVLOOP_STEPS: job -> its bare name, kept only once
        # the loop charges the steps those jobs' results resume (`uv_step_s`).
        self.kinds: dict[int, str] = {}
        # COMPASS_LP_PLACE: jobs are placed only at the loop's deterministic
        # points (`place_at_idle`, `charge`); COMPASS_STATION_TRACE: the events.
        self.lp = False
        self.trace = None
        # `PLACE_ON_LOOP_ENV`: on a `CompassEventLoop`, whose select places
        self.on_loop = isinstance(loop, CompassEventLoop) and places_on_loop()

    async def placed(self) -> None:
        """On the loop: until the loop is idle at the LP clock now, every service
        job submitted by then placed and nothing else due by now left to run, so
        whatever else runs at this instant has run, however its awaits fell
        against the wall (`CompassSelector.select` ends the wait). Two waits
        open at once (turns and uvloop polls on one loop) share one."""
        if self.placing is None or self.placing.done():
            self.placing = self.loop.create_future()
        await self.placing

    @property
    def width(self) -> int | None:
        """The station's width `start_run` freezes, when set; None for the
        pool's less the wait jobs resident then."""
        return self._width

    @width.setter
    def width(self, n: int) -> None:
        if self.station is not None:
            raise RuntimeError("the station's width froze as the run started")
        self._width = n

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.serial.shutdown(wait, cancel_futures=cancel_futures)
        super().shutdown(wait, cancel_futures=cancel_futures)

    def start_run(self) -> None:
        """Freeze the width: `width` when set, else the pool's less the wait
        jobs resident now. Under `ADMIT_ENV` the station's lock is shared and
        the timers of its jobs' results follow their completions as they move
        (`_moved`)."""
        shared = http_admit() is not None
        self.station = Station(
            (
                self._max_workers - self.passthrough
                if self._width is None
                else self._width
            ),
            gil=(os.environ.get(GIL_ENV) or "0") == "1",
            spread=gil_spread(),
            shared=shared,
        )
        if shared:
            self.timers: dict[int, list] = {}  # job -> [timer, callback, args]
            self.station.moved = self._moved
        self.lp = lp_place()
        if self.lp and self.on_loop:
            raise ValueError(
                f"{LP_PLACE_ENV} and {PLACE_ON_LOOP_ENV} each place a station job "
                f"at a loop point of their own; {LP_PLACE_ENV} is {self.lp} "
                f"(2 when unset): set {LP_PLACE_ENV}=0 to use {PLACE_ON_LOOP_ENV}"
            )
        on = (os.environ.get(STATION_TRACE_ENV) or "0") == "1"
        if on and (record := part("record_dir")()):
            Path(record).mkdir(parents=True, exist_ok=True)
            trace = Path(record) / "station.trace"
            self.trace = open(  # noqa: SIM115 - open for the loop's life
                trace, "a", buffering=1
            )

    def note(self, kind: str, *fields) -> None:
        """One `STATION_TRACE_ENV` line: LP ns, kind, fields; nothing when off. Past the run's +inf grant (teardown) the LP time
        is not finite: written as "inf"."""
        if self.trace is not None:
            rt = clock.installed()
            now = rt.now if rt is not None else 0.0
            t = round(now * 1e9) if math.isfinite(now) else "inf"
            self.trace.write(
                " ".join([str(t), kind] + [repr(f) for f in fields]) + "\n"
            )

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
        self.note("submit", k, job_name(fn))
        if getattr(self.loop, "uv_step_s", None) is not None:
            self.kinds[k] = job_name(fn).rpartition(".")[2]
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
        # COMPASS_LP_PLACE: a wake-up only; the job is placed at the loop's next
        # deterministic point, never at whichever iteration takes this post.
        if self.lp:
            self.loop.call_soon_threadsafe(_wake)
        elif self.on_loop:  # a wake only: the loop places it on a turn of its own
            self.loop._write_to_self()
        else:
            self.loop.call_soon_threadsafe(self.place)

    def place_at_idle(self) -> bool:
        """COMPASS_LP_PLACE, at the loop's idle point at its LP instant: place
        every job submitted so far, in submission order (waiting for their
        threads, which never wait on the loop); whether any was placed."""
        if not self.lp or self.station is None:
            return False
        if not self.station.unresolved() and self.done.empty():
            return False
        self.note("idle")
        self.place(wait=True)
        return True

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
                self.note("place", j, self.station.jobs[j][3], self.station.jobs[j][4])
                done = self.settle.pop(j)
                step = self._uv_step(j)
                if done is not None and step:
                    self._at(j, self._step_then, j, step, done)
                elif done is not None:
                    self._at(j, done)

    def _at(self, j: int, callback, *args) -> None:
        """Station job `j`'s result: `callback` at its completion; under the
        shared lock through a timer `_moved` can move."""
        when = self.station.completion(j)
        if self.station.shared is None:
            self.loop.call_at(when, callback, *args)
            return
        self.timers[j] = [
            self.loop.call_at(when, self._fire, j, callback, args),
            callback,
            args,
        ]

    def _fire(self, j: int, callback, args) -> None:
        self.timers.pop(j, None)
        callback(*args)

    def _moved(self, moved: dict) -> None:
        """Under the shared lock: set again, at its new completion, the timer of
        each job whose result is still to come (in job order)."""
        for j in sorted(moved):
            self.note("move", j, moved[j])
            entry = self.timers.get(j)
            if entry is None:
                continue
            entry[0].cancel()
            entry[0] = self.loop.call_at(moved[j], self._fire, j, entry[1], entry[2])

    def _uv_step(self, j: int) -> float:
        """The loop's charge for the step job `j`'s result resumes, under
        ``COMPASS_HTTP_INTAKE_UVLOOP_STEPS`` (`CompassEventLoop.uv_step_s`); 0.0
        for any other job or with it unset."""
        name, share = self.kinds.pop(j, None), getattr(self.loop, "uv_step_s", None)
        steps = part("uv_step_jobs")
        if share is None or name not in steps:
            return 0.0
        return share[steps[name]]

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

    def unplaced(self) -> bool:
        """On the loop thread: whether a service job is submitted and not yet
        placed. It reads the station without its lock, since only the loop
        thread enqueues and places. A job counts until `place` takes it, its
        thread done or not."""
        station = self.station
        return station is not None and station.final < len(station.jobs)

    def idle(self) -> bool:
        """The loop is idle at the LP clock now: end `placed`'s wait, if there
        is one and every service job is placed; returns whether it ended one."""
        if self.placing is None or self.station.unresolved():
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
    it places anything, so the loop's jobs are placed only on its own thread."""
    cur = getattr(job, "cur", None)
    if cur is not None:
        cur[0].charge(cur[1], d, gil)
        return
    rt = clock.installed()
    if rt is not None and rt.in_run:
        loop = rt.loop if threading.current_thread() is rt.owner else None
        station = loop.executor.station if loop is not None else None
        if station is not None:
            if loop.executor.unplaced():
                loop.executor.place(wait=True)
            if station.gil:  # the loop's work holds the interpreter lock
                end = station.hold(rt.now, d)
                loop.executor.note("hold", d, end)
                rt.advance_to(end)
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


def _charge_encode(d: float, tokens: int) -> None:
    """Charge an encode call's `d` seconds over `tokens` tokens: inside a
    station job, under `GIL_TOKEN_ENV`, ``min(d, tokens x its seconds)`` of it
    as holding the interpreter lock, the rest not; otherwise all of it as
    `charge` does."""
    per = gil_token_s()
    held = (
        min(d, tokens * per) if per and getattr(job, "cur", None) is not None else 0.0
    )
    if held > 0:
        if d > held:
            charge(d - held)
        charge(held, gil=True)
    else:
        charge(d)


def wrap_encode(encode, rate):
    """`encode`, charging the current job `_price` of `rate`, a ``host`` entry's
    ``tokenizer.encode``."""

    def charged(*args, **kwargs):
        _in_encode.on = True
        try:
            ids = encode(*args, **kwargs)
        finally:
            _in_encode.on = False
        _charge_encode(_price(rate, len(ids)), len(ids))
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
                d = _price(one, tokens)
            elif longest:
                d = _price(several, max((len(e.ids) for e in encodings), default=0))
            else:
                d = _price(several, tokens)
            _charge_encode(d, tokens)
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


def _decode_charge(rate):
    """What charges the current job a decode of one row, given its token count:
    `_price` of `rate`, a ``host`` entry's ``tokenizer.decode``. A count outside
    the term's ``tokens`` is charged nothing and is a run-summary reason
    ``tokenizer:decode ...`` naming them; the first one also warns."""
    lo, hi = (rate or {}).get("tokens", (0, math.inf))
    warned = False

    def one_row(tokens: int) -> None:
        nonlocal warned
        if lo <= tokens <= hi:
            charge(_price(rate, tokens))
        elif (rt := clock.installed()) is not None:
            reason = (
                f"tokenizer:decode of {tokens} tokens, outside the {lo} to "
                f"{hi} tokens its decode was fitted on"
            )
            rt.refusals.append(reason)
            if not warned:
                warned = True
                warnings.warn(
                    f"{reason}: charged 0 s, as every later one is", stacklevel=3
                )

    return one_row


def wrap_batch_decode(decode, one, several):
    """A transformers tokenizer's ``decode``, which its ``batch_decode`` calls
    once with all its rows, charging the current job: for several rows
    ``fixed_s + rows x row_s + ids / tokens_per_s`` of `several`, a ``host``
    entry's ``tokenizer.decode_batch``, 0 with none; for one row, bare or in a
    list, what `wrap_decode` charges it of `one`, the ``tokenizer.decode``."""
    one_row = _decode_charge(one)

    def charged(token_ids, *args, **kwargs):
        if isinstance(token_ids, int):
            rows = [1]
        elif isinstance(token_ids, (list, tuple)) and isinstance(
            next(iter(token_ids), None), (list, tuple)
        ):
            rows = [len(row) for row in token_ids]
        else:
            rows = [len(token_ids)]
        if len(rows) == 1:
            one_row(rows[0])
        elif several is not None:
            charge(_price(several, sum(rows)) + len(rows) * several["row_s"])
        return decode(token_ids, *args, **kwargs)

    return charged


def wrap_decode(decode, rate):
    """`decode`, charging the current job as `_decode_charge` of `rate`, a
    ``host`` entry's ``tokenizer.decode``, does.

    A decode is a pure function of its ids and arguments, so a call with at
    most `MEMO_IDS` ids, in a list or an int array, takes the text an equal
    call to this wrapper decoded before, if it is among the last
    `MEMO_DECODES` it remembers; it is charged as any call is."""
    one_row = _decode_charge(rate)
    memo = {}

    def charged(ids, *args, **kwargs):
        one_row(len(ids))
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
#: callback or of a coroutine on the stack that scheduled them: uvicorn's
#: server tick and its keep-alive timeout, and the engine's own (the
#: ``daemon_timers`` part).
DAEMON_TIMERS = frozenset(
    {
        "Server.main_loop",
        "H11Protocol.timeout_keep_alive_handler",
        "HttpToolsProtocol.timeout_keep_alive_handler",
    }
)


def _is_daemon(callback) -> bool:
    daemon = DAEMON_TIMERS | part("daemon_timers")
    if getattr(callback, "__qualname__", None) in daemon:
        return True
    f = sys._getframe(2)  # the caller of `call_at`
    while f is not None and f.f_code.co_qualname not in daemon:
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
                "LPRuntime with compass.core.runtime.install first"
            )
        # The daemon timers scheduled, by `id`: timers of one time share one hash.
        self.daemon = weakref.WeakValueDictionary()
        # listening socket -> its pending wall-clock `_start_serving` retry
        self.serving_again: dict = {}
        # Requests read, not handed over: (channel, seq) -> (arrival, wake-up,
        # when its body is in, once it is read).
        self.held: dict[
            tuple[str, int], tuple[float, asyncio.Future, asyncio.Future]
        ] = {}
        # Called by `hand_over` before it orders the released requests, each
        # an `HttpChannel` hook that resolves when its requests' bodies are in:
        # new connections in their seqs' order (`HttpChannel._accept`), and
        # under COMPASS_HTTP_INTAKE_READ=ps the bodies read together
        # (`_accept_ps`); a router pool's takes (`_take_pool`) and, by its
        # marks, their requests (`_settle_marked`).
        self.accepts: list = []
        # Requests woken and waiting for their turn, a heap of (order, turn);
        # `_give_turns` gives one turn at a time, and the request holds it
        # until it is counted handled, so the app gets them in that order.
        self.turns: list[tuple[tuple, asyncio.Future]] = []
        # Whether the interpreter lock held back the last intake charged on
        # this loop (`HttpChannel`, under COMPASS_HTTP_INTAKE_ORDER=lock).
        self.starved = False
        self.giving: asyncio.Task | None = None
        self.turn_over: asyncio.Future | None = None
        # New connections not taken in yet (`HttpChannel._accept`): (seq,
        # channel) -> [reads its body takes, the pass that accepted it or None];
        # and the last pass that accepted or read one to its end.
        self.conns: dict[tuple[int, str], list] = {}
        self.passes = 0
        # COMPASS_HTTP_INTAKE_UVLOOP: the requests with reads still to make
        # (`UvRead`), and the task that runs the poll phases (`_polls`).
        self.reads: list = []
        self.polling: asyncio.Task | None = None
        # COMPASS_HTTP_INTAKE_UVLOOP_STEPS: the two later steps' loop seconds
        # (`SimExecutor._uv_step`), set by the first HTTP request's channel.
        self.uv_step_s: tuple[float, float] | None = None
        # Per output thread: its width-1 station, its open job, and the callbacks
        # that job posted.
        self.detok = threading.local()
        # COMPASS_LP_PLACE: frames the output threads ended, (completion,
        # (channel, seq), their callbacks' deque), for the idle point (1) or
        # each loop iteration (2) to time.
        self.lp = lp_place()
        self.frames: list = []
        self.frames_lock = threading.Lock()
        self.ended = None  # at the +inf grant: (last LP time, wall time() then)
        super().__init__(CompassSelector(self))
        self.executor = SimExecutor(self)
        self.set_default_executor(self.executor)
        part("fast_paths")()
        self.rt.loop = self
        # Trigger messages released whose sends to the engine may still come:
        # a request's, until it reaches the engine or its handler ends; a
        # cancel's, until its request's handler ends (`send_floor`).
        self.unsettled: set = set()
        self.cancel_waits: dict = {}
        if send_floor_on():
            self.rt.on_trigger = lambda ch, seq: self.unsettled.add((ch, seq))
            self.rt.floor_fn = self.send_floor
            part("settle_at_send")()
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

    def send_floor(self) -> float:
        """The earliest LP time this frontend may send to its engine without a
        trigger message released to it first: its clock while a trigger is
        unsettled or a station job unplaced, else its earliest timer, the
        output posts aside (handling an engine's output sends it nothing)."""
        now = self.rt.now
        station = self.executor.station
        if self.unsettled or (station is not None and station.unresolved()):
            return now
        post = CompassEventLoop._post
        t = math.inf
        for h in self._scheduled:
            if not h._cancelled and getattr(h._callback, "__func__", None) is not post:
                t = min(t, h._when)
        return max(now, t)

    def take_lock(self, *_read) -> None:
        """What a cancel takes of this loop: no time of its own, but the
        interpreter lock, which it waits for as a request's intake does."""
        station, now = self.executor.station, self.rt.now
        if self.rt.in_run and station is not None and station.free_at(now) > now:
            self.rt.advance_to(station.free_at(now))

    def settle(self, key) -> None:
        self.unsettled.discard(key)

    def time(self) -> float:
        if self.ended is None:
            return self.rt.read_clock()
        return self.ended[0] + super().time() - self.ended[1]

    def run_forever(self) -> None:
        try:
            super().run_forever()
        except Exception:
            if self.ended is None and not self.rt.in_run:
                # A refusal ended the run: what it tears down runs on wall time.
                self.ended = (self.rt.now, super().time())
            raise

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
        if self.lp:
            # COMPASS_LP_PLACE: the frame's timer is set at the loop's idle
            # point (`drain_frames`), not in whichever iteration takes a post.
            with self.rt.lock:
                taken = self.rt.taken_by.get(threading.current_thread())
            with self.frames_lock:
                self.frames.append(
                    (c, taken if taken is not None else ("", d.k), d.due)
                )
            self._wake_loop()
            return
        super().call_soon_threadsafe(self.call_at, c, self._post, d.due)

    def _wake_loop(self) -> None:
        super().call_soon_threadsafe(_wake)

    def frames_settled(self) -> None:
        """COMPASS_LP_PLACE=2, before a drain: until no thread is inside a frame
        and no frame released on a thread channel is unread. The loop thread
        makes every release and a thread-channel one returns once its thread is
        back at its wait point, so this holds at once; an output thread never
        waits on the loop (its frame is charged to its own width-1 station), so
        the wait ends. Inline channels, read by the loop itself, are not waited
        for. Warns once after ``diag_s`` wall seconds."""
        rt = self.rt
        thread_ch = [ch for ch in rt.unread if ch not in rt.inline]
        busy = lambda: rt.taken_by or any(rt.unread[ch] for ch in thread_ch)
        with rt.lock:
            if busy() and not rt.cv.wait_for(lambda: not busy(), rt.diag_s):
                logger.warning(
                    "%s: a loop iteration waits for an output thread's frame "
                    "after %s wall seconds; still waiting",
                    rt.me,
                    rt.diag_s,
                )
                rt.diagnostics += 1
                rt.cv.wait_for(lambda: not busy())

    def drain_frames(self, now: float | None = None) -> bool:
        """COMPASS_LP_PLACE, at the idle point with no frame at an output
        thread (1), or at each loop iteration once `frames_settled` (2): hand
        the loop the frames ended since, in (completion, channel, seq) order,
        each through a timer at its completion; with `now` (2), one already
        due posts its callbacks at once, so they run in this iteration after
        the callbacks already ready, as a thread's ``call_soon_threadsafe``
        callback does. Whether there were any."""
        with self.frames_lock:
            frames, self.frames = self.frames, []
        for c, taken, due in sorted(frames, key=lambda f: (f[0], f[1])):
            self.executor.note("frame", c, taken)
            if now is not None and c <= now:
                self._post(due)
            else:
                self.call_at(c, self._post, due)
        return bool(frames)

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
            self.daemon[id(handle)] = handle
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
        # An error already on its way out says why the run ended.
        if self.stopped is None and not isinstance(sys.exc_info()[1], Exception):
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
        stream takes one ``uv__accept`` a poll event (libuv 1.52
        src/unix/stream.c ``uv__server_io``), and uvloop runs
        ``connection_made``, which starts reading, from the ready queue
        (handles/basetransport.pyx ``_schedule_call_connection_made``,
        ``_call_connection_made``). An accept is charged nothing: the
        iterations it waits for are the loop's other work. A request on an
        established connection is read in the next phase.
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
        """Take the next waiting turn off `turns`: the first in order, or the
        new connection that is in before it (`_read_first`), or under
        ``COMPASS_HTTP_INTAKE_ORDER=lock`` (`INTAKE_ORDER_ENV`), while the
        station's interpreter lock is held at this instant
        (`Station.held_at`), the first as sent, by ``(arrival, seq)``. A
        cancel's goes before every other."""
        station = self.executor.station
        if (
            intake_order() == "lock"
            and station is not None
            and station.gil
            and (
                station.held_at(self.time())
                or (getattr(self, "starved", False) and intake_read() == "ps")
            )
        ):
            i = min(range(len(self.turns)), key=lambda j: self.turns[j][0][1:3])
        else:
            i = self._read_first() if self.conns else None
        if i is None:
            got = heapq.heappop(self.turns)
        else:
            got, self.turns[i] = self.turns[i], self.turns[-1]
            self.turns.pop()
            heapq.heapify(self.turns)
        self.conns.pop(got[0][2:], None)
        return got

    def _read_first(self) -> int | None:
        """Where in `turns` the new connection is whose body is in first, when
        the first turn is a new connection's that has waited; None otherwise.

        Each pass of the loop accepts one waiting connection, by ``(arrival,
        seq)``, and makes one read of each accepted before, so a body of `n`
        reads (`conn_reads`) is in `n` passes after its accept, behind those
        sent later that need fewer. One that finds the loop idle, its turn
        given at its arrival, is read to its end before the next comes."""
        order, _ = self.turns[0]
        if order[1] >= self.time() or order[2:] not in self.conns:
            return None
        at = {order[2:]: i for i, (order, _) in enumerate(self.turns)}
        ends = []
        for key, conn in self.conns.items():  # by (arrival, seq): `_accept`
            if key in at:
                if conn[1] is None:
                    self.passes += 1
                    conn[1] = self.passes
                ends.append((sum(conn), conn[1], at[key]))
        end, _, i = min(ends)
        self.passes = max(self.passes, end)
        return i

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
        if not rt.in_run:  # before the run, or after the +inf grant
            if rt._lost is not None and loop.ended is None:
                # The error that ended the run at a charge a callback made:
                # asyncio reported it and went on, with no grant left to end on.
                raise rt._lost
            ran = loop.executor.station is not None
            if rt.now == math.inf and loop.ended is None and ran:
                # A stop's +inf grant answered a TAR the loop's own charge
                # asked in its run, not a select's request: it ends the run as
                # that grant would.
                loop.finish(rt.before_inf if rt.before_inf is not None else rt.now)
            if loop.executor.on_loop and not loop.executor.done.empty():
                return self._place_next_turn()  # a job the run's end left open
            if loop.lp and loop.executor.station is not None:
                # COMPASS_LP_PLACE past the run's end (wall time): what the
                # threads ended still takes effect, as their posts did before.
                placed = loop.executor.place_at_idle()
                if loop.drain_frames() or placed:
                    return []
            return super().select(timeout)
        if loop.executor.station is None:
            loop.executor.start_run()
        station = loop.executor.station
        # `timeout` is in time() units: it expires on the LP clock.
        deadline = math.inf if timeout is None else loop.time() + max(timeout, 0)
        if loop._scheduled:
            # That sum can round above the earliest timer's own instant, past
            # which the clock is not asked to go.
            deadline = min(deadline, loop._scheduled[0].when())
        if loop.lp == 2 and timeout == 0:
            # COMPASS_LP_PLACE=2: a callback is ready; the frames ended since
            # the last iteration are handed over now: a due one's callbacks run
            # in this iteration, after the callbacks already ready.
            loop.frames_settled()
            loop.drain_frames(loop.time())
        if loop.lp and timeout != 0:
            # COMPASS_LP_PLACE: no callback is ready, so the loop is idle at its
            # LP instant: the station's jobs submitted so far are placed, then
            # the ended frames' timers set (once no frame is with an output
            # thread), before hand-over, turns or a time request; the loop then
            # runs what that made due.
            placed = loop.executor.place_at_idle()
            if loop.lp == 2:
                loop.frames_settled()
                placed = loop.drain_frames(loop.time()) or placed
            elif not rt.inline_pending():
                placed = loop.drain_frames() or placed
            if placed:
                # The timers it set are not in this select's timeout: asyncio
                # takes them into its next one.
                return []
        while True:
            loop.hand_over()
            ready = super().select(0)
            if ready or loop.time() >= deadline:
                return ready
            # A positive timeout: nothing is ready or due, the loop is idle now,
            # unless a released request is not yet read, so that a poll phase or
            # a turn that `SimExecutor.placed` lets go on finds every request
            # released by then waiting, as `_polls` and `_give_turns` state,
            # however late on the wall the sender's socket brought its bytes
            # (the router stamps a request as it places it and writes it
            # afterwards, so the clock can release it first).
            if (
                not loop.handing_over()
                and loop.unread() is None
                and loop.executor.idle()
            ):
                return ready
            if loop.executor.on_loop and not loop.executor.done.empty():
                # Idle with a station job's thread done: placed on the next
                # turn, as its post would be once the loop waits for it.
                return self._place_next_turn()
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
                    if id(h) in loop.daemon:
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

    def _place_next_turn(self) -> list:
        """Under `PLACE_ON_LOOP_ENV`: the done station jobs are placed on the
        next turn, first, then the wake read, as the thread's own post would
        run (`SimExecutor._serve`); the wake is the fd event this select reports."""
        self.loop.call_soon(self.loop.executor.place)
        self.loop._write_to_self()
        return super().select(0)

    def _granted(self, end: float, g: float) -> bool:
        """Whether grant `g` is ``+inf``, which ends the run at LP time `end`."""
        if g != math.inf:
            return False
        self.loop.finish(end)
        return True


#: The API server's endpoints that hand a request to the engine.
GENERATION_PATHS = frozenset(
    (
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/chat/completions/batch",
        "/v1/messages",
        "/v1/responses",
        "/v1/classify",
        "/v1/decisions",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/score",
        "/v1/systemone",
        "/cohere/v2/chat",
        "/generate",
        "/generative_scoring",
        "/health_generate",
        "/invocations",
        "/api/chat",
        "/api/generate",
        "/inference/v1/generate",
        "/inference/v1/abort_requests",
        "/abort_requests",
        "/v1/audio/transcriptions",
        # SGLang's control routes, whose schedulers answer them.
        "/abort_request",
        "/flush_cache",
        "/freeze_gc",
        "/open_session",
        "/close_session",
        "/set_internal_state",
        "/slow_down",
        "/pause_generation",
        "/continue_generation",
        "/start_profile",
        "/stop_profile",
        "/start_expert_distribution_record",
        "/stop_expert_distribution_record",
        "/dump_expert_distribution_record",
        "/get_hicache_l3_cache_layout",
        "/hicache/storage-backend/clear",
        # A route whose other methods ask no scheduler is named with each that does.
        "PUT /hicache/storage-backend",
        "DELETE /hicache/storage-backend",
        "/release_memory_occupation",
        "/resume_memory_occupation",
        "/get_weights_by_name",
        "/weights_checker",
        "/begin_weight_update",
        "/end_weight_update",
        "/plugin_weight_update",
        "/init_weights_update_group",
        "/destroy_weights_update_group",
        "/init_weights_send_group_for_remote_instance",
        "/send_weights_to_remote_instance",
        "/update_weight_version",
        "/update_weights_from_disk",
        "/update_weights_from_distributed",
        "/update_weights_from_ipc",
        "/update_weights_from_tensor",
        # SGLang reads its Vertex AI route from the same variable.
        os.environ.get("AIP_PREDICT_ROUTE", "/vertex_generate"),
    )
)
#: The order released requests take their turns in (`HttpChannel`): ``body``,
#: the default, smallest body (plus intake jitter) first; ``send``, as sent;
#: ``lock``, ``body``'s while the interpreter lock is free at a turn and as sent
#: while it is held (`CompassEventLoop.next_turn`).
INTAKE_ORDER_ENV = "COMPASS_HTTP_INTAKE_ORDER"
INTAKE_ORDERS = ("body", "send", "lock")
#: ``ps``: a released request's body is in (the time its turn is ordered by,
#: `HttpChannel._accept_ps`) as the frontend reads a burst: it takes the
#: requests' heads in one at a time, as sent, ``fixed_s`` each, and reads the
#: bodies it has taken in together, sharing one loop's time, each body's read
#: the term's bytes part over it (``bytes x per_byte_s`` but at a knot); unset
#: or empty, each body is in at its own ``fixed_s`` plus that bytes part from
#: its arrival, as before.
INTAKE_READ_ENV = "COMPASS_HTTP_INTAKE_READ"


def intake_read() -> str:
    """`INTAKE_READ_ENV`'s model, ``own`` when unset or empty; ``ps`` is the
    other; any other value is refused."""
    read = os.environ.get(INTAKE_READ_ENV) or "own"
    if read not in ("own", "ps"):
        raise ValueError(f"{INTAKE_READ_ENV}={read!r}; it takes own or ps")
    return read


#: A channel a router feeds keeps that router's connection pool to this
#: instance (`RouterPool`) on the LP clock and marks each stamped request as
#: sent on a new or an established connection (`HttpChannel`), in the simulated
#: intake stamps as ``conn`` (the ``stamp_router_conn`` part). ``1`` does so
#: under ``COMPASS_HTTP_INTAKE_UVLOOP=1`` and ``COMPASS_HTTP_INTAKE_READ=ps``
#: too, and for a channel no router feeds, where the mark is a stamp alone.
#: Unset, empty or ``0`` turns the pool off in those cases only: without either
#: intake, a channel a router feeds keeps it whatever this says.
ROUTER_POOL_ENV = "COMPASS_ROUTER_POOL"
#: atomesh's client to its workers (atom/mesh/src/app_context.rs
#: `with_client`): an idle connection is dropped after 50 s (`pool_idle_timeout`),
#: and at most 500 are kept idle a host (`pool_max_idle_per_host`).
ROUTER_POOL_IDLE_S, ROUTER_POOL_MAX_IDLE = 50.0, 500


def router_pool() -> bool:
    """Whether `ROUTER_POOL_ENV` is ``1``."""
    return (os.environ.get(ROUTER_POOL_ENV) or "0") == "1"


#: ``auto``: a point simulated on its own starts with the router pool to its
#: prefill instance in the state its record's earlier traffic left it
#: (`router_pool_seed`: every client request of the record's segments sent
#: before the point's first send, replayed through `RouterPool`'s rule), the
#: record and point named by `ROUTER_POOL_SEED_RECORD_ENV` and
#: `ROUTER_POOL_SEED_POINT_ENV`; workload history from the record itself, as a
#: warm cache would be. It seeds the HTTP channel's pool at its first request:
#: the one `ROUTER_POOL_ENV` describes, kept under ``COMPASS_ROUTER_POOL=1`` and,
#: whatever that says, for a channel a router feeds without the uvloop or ``ps``
#: intake; else the uvloop intake's own. A relayed channel's pool is not seeded.
#: Unset, empty or ``0``: an empty pool, as before. For a 1P record's points that
#: do not simulate the traffic before them themselves.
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
    with open(art / "profile_export.jsonl") as f:
        for line in f:
            x = json.loads(line)
            m = x["metadata"]
            key = m["conversation_id"], m["turn_index"], m.get("benchmark_phase")
            ttft[key] = (x.get("metrics", {}).get("time_to_first_token") or {}).get(
                "value"
            )
    raw = art / "profile_export_raw.jsonl.gz"
    if not raw.exists():
        raw = art / "profile_export_raw.jsonl"
    out = []
    with gzip.open(raw, "rt") if raw.suffix == ".gz" else open(raw) as f:
        for line in f:
            x = json.loads(line)
            m = x["metadata"]
            t = ttft.get(
                (m["conversation_id"], m["turn_index"], m.get("benchmark_phase"))
            )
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
        if not any(
            (art / n).exists()
            for n in ("profile_export_raw.jsonl.gz", "profile_export_raw.jsonl")
        ):
            continue
        got = _record_requests(art)
        if art.parent.name == point and got:
            first = min(s for s, _ in got)
        reqs += got
    if first is None:
        raise ValueError(
            f"router pool seed: no segment {point!r} with client exports under {record}"
        )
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

    def __init__(
        self, idle_s: float = ROUTER_POOL_IDLE_S, max_idle: int = ROUTER_POOL_MAX_IDLE
    ):
        self.idle_s, self.max_idle = idle_s, max_idle
        self.idle: list[tuple[float, int]] = (
            []
        )  # (idle since, connection), most recent last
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

    def drop(self, conn: int) -> None:
        """The server closed connection `conn`."""
        self.idle = [entry for entry in self.idle if entry[1] != conn]

    def seed(self, entries, t0: float) -> None:
        """Add the idle connections `entries`, ``(idle since relative to t0,
        connection)`` (`router_pool_seed`), as idle at LP time `t0` + each."""
        self.idle = sorted([(t0 + rel, conn) for rel, conn in entries] + self.idle)

    def apply(self, gives, takes) -> dict:
        """Apply releases `gives`, ``(t, seq, conn)``, and requests `takes`,
        ``(t, seq, key)``, in LP order, a release before a request at one
        instant and each by seq at a tie; returns ``key -> (new, conn)``."""
        out = {}
        events = sorted(
            [(t, 0, seq, c) for t, seq, c in gives]
            + [(t, 1, seq, k) for t, seq, k in takes],
            key=lambda e: e[:3],
        )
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


#: ``1``: a prefill-decode relay's time past ``router_s`` (`IntakeTerms.relay`)
#: is its latency (``fixed``: its fixed part only, its per-byte part staying
#: decode's loop's service), by which its send arrives after the channel's lookahead,
#: and not service decode's API loop serves it with before its intake
#: (`_stamping`). A real decode loop takes a burst of relayed requests in at its
#: ``http_intake`` gap alone (CAL pb64: app calls ~0.9 ms apart, as that term's
#: 0.89 ms ``fixed_s``), the relay's time overlapping between them on the
#: prefill server, the router and the wire; unset, empty or 0, decode's loop
#: serves each relay's time, then its intake, one request at a time, as before.
RELAY_LATENCY_ENV = "COMPASS_RELAY_LATENCY"


def relay_latency():
    """`RELAY_LATENCY_ENV`: False when unset, empty or ``0``; True for ``1``;
    ``"fixed"`` for ``fixed`` (the fixed part past ``router_s`` latency, the
    per-byte part decode's loop's service); any other value refused."""
    value = os.environ.get(RELAY_LATENCY_ENV) or "0"
    if value not in ("0", "1", "fixed"):
        raise ValueError(f"{RELAY_LATENCY_ENV}={value!r}; it takes 0, 1 or fixed")
    return {"0": False, "1": True, "fixed": "fixed"}[value]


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
#: buffer (uvloop 0.23 includes/consts.pxi ``UV_STREAM_RECV_BUF_SIZE``,
#: handed to every read by loop.pyx's allocator ``__loop_alloc_buffer``).
UV_READ_BYTES = 256000
#: uvicorn's h11 protocol pauses a connection's reading once its unconsumed
#: body passes this (uvicorn 0.54 protocols/http/flow_control.py
#: ``HIGH_WATER_LIMIT``, paused in h11_impl.py's ``H11Protocol.handle_events``,
#: resumed by the app's ``receive``, ``RequestResponseCycle.receive``), so
#: a read past it is the connection's last in its poll phase: libuv's up to 32
#: reads a readable stream gets per poll stop at the pause.
H11_HIGH_WATER = 65536
#: What a new connection holds before its server first reads it: half of the
#: default of Linux's ``tcp_rmem``, 131,072 bytes as read on the node that
#: served the real runs; no server here sets its own. The kernel grows it once
#: two windows have been read.
CONN_WINDOW_BYTES = 65536


def conn_reads(nbytes: int) -> int:
    """The reads a body of `nbytes` takes on a new connection, one a pass of
    the loop: two of a window (`CONN_WINDOW_BYTES`), then `UV_READ_BYTES`."""
    rest = nbytes - 2 * CONN_WINDOW_BYTES
    if rest > 0:
        return 2 + math.ceil(rest / UV_READ_BYTES)
    return 1 + (nbytes > CONN_WINDOW_BYTES)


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


def intake_uvloop_conn() -> str:
    """`INTAKE_UVLOOP_CONN_ENV`'s rule, ``router`` when unset or empty;
    ``pooled`` and ``new`` are the others; any other value refused."""
    value = os.environ.get(INTAKE_UVLOOP_CONN_ENV) or "router"
    if value not in ("router", "pooled", "new"):
        raise ValueError(
            f"{INTAKE_UVLOOP_CONN_ENV}={value!r}; it takes router, pooled or new"
        )
    return value


def intake_uvloop_steps() -> tuple[float, float] | None:
    """`INTAKE_UVLOOP_STEPS_ENV`'s two shares, None when unset or empty;
    refused unless both are in [0, 1] and sum to at most 1."""
    value = os.environ.get(INTAKE_UVLOOP_STEPS_ENV) or ""
    if not value:
        return None
    try:
        c, d = (float(x) for x in value.split(","))
    except ValueError:
        raise ValueError(
            f"{INTAKE_UVLOOP_STEPS_ENV}={value!r}; it takes two shares, c,d"
        ) from None
    if not (0 <= c <= 1 and 0 <= d <= 1 and c + d <= 1):
        raise ValueError(
            f"{INTAKE_UVLOOP_STEPS_ENV}={value!r}; shares in [0, 1] summing to at most 1"
        )
    return c, d


class UvRead:
    """One request's reads under `INTAKE_UVLOOP_ENV`: its turn order `key`,
    the bytes `left` on its socket, whether its first read is still to come,
    `charge(read, bytes)` (its intake for one read), `done`, set once its last
    read is made, and whether it came on a `new` connection, which a poll
    phase must accept (`accepted`, that phase's number) before the next reads
    it."""

    __slots__ = ("accepted", "charge", "done", "first", "key", "left", "new")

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


#: A factor on the ``http_intake`` term's bytes part, a body's and its jitter's,
#: where it orders the turns; 1 when unset or empty. The term is the loop's CPU
#: time, and a real loop shares its interpreter with the tokenizer's threads: on
#: the wall a body is in later than its CPU time says, a larger one by more. It
#: charges nothing: a turn costs its own body's intake whatever the weight.
TURN_WEIGHT_ENV = "COMPASS_HTTP_TURN_SIZE_WEIGHT"


def turn_size_weight(intake) -> float:
    """`TURN_WEIGHT_ENV`'s factor, 1.0 when unset or empty. A value that is no
    finite number of at least 0 is refused, and so is any value where no body
    orders a turn: `intake`, the ``http_intake`` term, is None, or requests are
    taken in as sent or by an intake with an order of its own."""
    value = os.environ.get(TURN_WEIGHT_ENV)
    if not value:
        return 1.0
    try:
        weight = float(value)
    except ValueError:
        weight = math.nan
    if not 0 <= weight < math.inf:
        raise ValueError(
            f"{TURN_WEIGHT_ENV}={value!r}; it takes a finite number of at least 0"
        )
    for unread, why in (
        (intake is None, "this server has no http_intake term"),
        (intake_order() == "send", f"{INTAKE_ORDER_ENV}=send takes requests as sent"),
        (intake_read() == "ps", f"{INTAKE_READ_ENV}=ps has an order of its own"),
        (intake_uvloop(), f"{INTAKE_UVLOOP_ENV}=1 gives an HTTP request no turn"),
    ):
        if unread:
            raise ValueError(f"{TURN_WEIGHT_ENV}={value!r} orders no turn: {why}")
    return weight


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
    app gets the received body again from its ``receive``, as one message
    (`_one_message`). A stamped WebSocket is rejected at its turn and named in the log:
    its messages carry no stamp.

    Released requests take their turns in the order their bodies are in, the
    real frontend reading every socket at once: each one's arrival plus its own
    intake, ``fixed_s + body bytes x per_byte_s`` (none with no
    ``http_intake``), then ``(arrival, seq)``, the order the traffic LP makes
    the same in every run (`compass_harness.traffic_lp`). Each turn goes to the
    first of those waiting once the loop is idle at its instant
    (`CompassEventLoop.turn`), and the loop is not idle until every request
    released by then is waiting (`CompassEventLoop.handing_over`), its bytes
    read however late on the wall the router writes them
    (`CompassSelector.select`): a request
    released while others wait, such as a burst's part the traffic LP sends
    after a grant at the same instant, takes its place among them, and which
    requests are ordered together never depends on the wall. So a burst sent
    at one instant reaches the app smallest body first, as a real rank admits
    it. A cancel takes the next turn, or the one after its own request's while
    that one waits for its turn.

    A request whose ``tracestate`` entry names an intake jitter, ``j:<bytes>``
    (`compass.core.carriers`), is ordered as if its body were that many bytes
    longer: ``fixed_s + (body bytes + jitter) x per_byte_s``. The traffic LP
    draws one per conversation and turn from its send-order seed
    (`compass_harness.traffic_lp`), so a seed samples the order a real burst's
    wall spread of sends gives, and the same seed gives the same order. The
    jitter orders requests only: their intake charge is their own bodies'.
    With none, as with no seed, they take the exact intake order.

    With ``COMPASS_HTTP_TURN_SIZE_WEIGHT=<w>`` (`TURN_WEIGHT_ENV`; 1 when unset)
    the bytes part counts `w` times in that order, ``fixed_s + w x (body bytes +
    jitter) x per_byte_s``, on a new connection (below) too: above 1, a larger
    body falls further behind the smaller ones sent after it. It orders requests
    only, as a jitter does.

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
    their heads reached it. In the Cell A v2 records a tight burst at
    c64-c256 reaches the engine smallest first (Spearman against size +0.58 to
    +0.70) and the c512 300 s burst, over 13 s in head order, does not (-0.06);
    ``send`` everywhere costs c128's TPOT P90 5 points. With no lock it is
    ``body``. No term of its own: when the lock is held is the station's.

    A request whose ``tracestate`` entry ends ``;n:1`` came on a new connection
    (the traffic LP's ``COMPASS_HARNESS_CONN_POOL``, which keeps aiperf's
    pooled connections on the clock): the frontend takes new connections in
    one at a time, in ``(arrival, seq)`` order, each one's body to its end
    before the next, so such a request's body is in at ``max(its arrival plus
    its relay's service, the previous new connection's) + fixed_s + body bytes
    x per_byte_s``, whatever its jitter; a request on a kept-alive connection
    is read at once with the others, as above. A router states no such entry
    to its servers: a request it sends is on a new connection where its pool
    to this one holds none idle (`RouterPool`). One that had to wait and whose
    body is longer than two receive windows is passed by those sent later that
    take fewer reads (`CompassEventLoop._read_first`), each still charged its
    own intake once, at its turn. The pool connects requests as the router
    sends them, and leaves out the router's threads that first read a large body
    whole and parse it: a real router connects such a request later, so the real
    servers of a prefill-decode pair took the two largest bodies of a burst in
    behind more of the others than here. #752 DeepSeek-V4.1 Cell A v2: on
    a kept-alive connection the real frontend starts reading a 300 s burst's
    body 0.01-0.14 s (p50) after its send, all of them together, and they end
    in about their sizes' order; on a new one 5.2-5.5 s after, the heads
    reaching the app 20-30 a second, each body ending in the order its read
    began (Spearman +0.99). DEPA2 c512's burst comes 91-93% on new
    connections, so it is taken in about as sent; DPA4 c512's 87-93% on
    kept-alive ones, so smallest body first. Under ``COMPASS_HTTP_INTAKE_READ=ps``
    and ``COMPASS_HTTP_INTAKE_UVLOOP=1``, whose intakes take every request in
    by their own rules (`INTAKE_READ_ENV`, `INTAKE_UVLOOP_ENV`), the entry
    orders nothing.

    A stamped request whose body is a cancel
    (`compass.core.carriers.cancel_seq`) goes to no app: it is answered 204,
    and the request it names, if the app is still serving it, reads
    ``http.disconnect`` from its ``receive`` then. That is the only hang-up a
    stamped request reads; its socket closing is never handed on. Under a
    decode lead a relayed cancel, which its turn takes only after the request
    it names, first charges the loop the least intake the LP declares from
    its ``relay`` to the ``control`` it then sends its engine (its channel
    table's reaction delays), every cancel there being one traffic promised:
    a stated departure from the engine's decode frontend, which aborts at once.

    An LP whose requests come in on a ``relay`` channel reads each one's stamp,
    a cancel's too, from its body's ``kv_transfer_params`` instead, decoding
    the body once (`compass.core.carriers.decode_relayed`): the app's
    ``Request.json`` takes that decoding of the same bytes
    (`compass.core.carriers.RELAYED_JSON`), handed on in the scope. An LP that
    sends on one stamps a send on it for each JSON response whose
    ``kv_transfer_params`` is an object, and writes the stamp there; with a
    ``relay`` term in its host entry (`IntakeTerms.relay`), it also writes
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
    (the ``inline_extra`` part).

    During the run, each event of a ``text/event-stream`` response body leaves
    with a comment line carrying its stamp on the LP's stream channel, looked
    up once a response (`compass.core.carriers.stamp_split_events`); under a
    stream bypass, a ``[DONE]`` on the channel through the router
    (`compass.core.carriers.stream_channels`). Each body
    message is one frame the app's stream yielded, so it must end in a blank
    line. With an
    ``http_stream`` term in its host entry (`IntakeTerms.stream`),
    the loop is charged ``per_event_s`` for each event but a ``[DONE]`` before
    it stamps them: a real decode server's loop spends ~50 us of CPU an
    event, a fifth of its wall time at c=256 (r256, #3720), and the relays
    and intakes it takes in wait behind that work.

    Taking in a stamped request other than a cancel costs the event loop its
    relay's service time, if it came on a relay that states one, then
    ``fixed_s + body bytes x per_byte_s`` (`IntakeTerms.intake`),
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
    (`IntakeTerms.hull`), above or below, is charged the term as one inside
    is, and handed in as extrapolated (`IntakeTerms.extrapolated`), not
    refused.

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
    hull as above; none with no term. The cal b48 (96 bodies of ~1.5 kB at
    once): the real loop takes every head in 3-16 ms after the burst, every
    body 16-33 ms, every tokenizer submit from 33 ms and hands the first
    request to the engine at 51.7 ms, where one turn a request handed it on at
    4.8 ms and the rest 0.74 ms apart, so prefill's first forward closed its
    next batch on 58 requests where the real one took 95. A relayed request
    (decode's) keeps its turn. The requests that go on together take their
    bodies as one message each (`_one_message`, on every intake path), so
    they reach their template jobs in turn order, never in the order the
    harness's own socket split their bodies on the wall.

    A request comes on a new connection unless the router's pool to this
    server holds one idle no longer than its 50 s (`_connection`: the
    ``COMPASS_ROUTER_POOL=1`` mark, else a pool of its own), and a poll phase
    accepts one new connection, the next one a later phase reads
    (`CompassEventLoop._polls`): after an idle gap past the router's drop a
    burst's heads come one an iteration, each iteration as long as the loop's
    other work in it, while one on connections the last traffic left pooled
    is read in one phase (cal: b48 49.8 s after b40 reuses b40's 80 and
    opens 16; b40 50.1 s after sp, and pb64 397 s after ldl2, open all).
    With ``COMPASS_HTTP_INTAKE_UVLOOP_STEPS=c,d`` a request's first read takes
    ``1 - c - d`` of its ``fixed_s`` (``idle_s``), and the steps its template
    and tokenizer results resume take ``c`` and ``d`` of ``fixed_s`` on the
    loop as they run (`SimExecutor._uv_step`); unset, all of it is the first
    read's.

    With ``COMPASS_HTTP_ADMIT=<params.json | shipped name>`` (`ADMIT_ENV`)
    a request that comes on the HTTP channel reaches this server's poll
    phases, its place in the accept queue and its read order its head lag
    after its arrival, ``head_s_per_byte`` x its body bytes: the router hands
    a request on only once it has read the whole client body and parsed it
    (atomesh ``routers/ingress.rs`` ``read_body``, ``axum::body::to_bytes``,
    then ``parse_for_routing``'s typed parse and PD ``serde_json::from_slice``
    in its prepare pool), which the router's LP runs untimed at its fixed
    lookahead. Its connection is checked out of the router's pool
    (``COMPASS_ROUTER_POOL=1``) at that time too, against the releases known as
    it is handed over. The request counts handled before that wait (its body is
    off the socket), so the clock moves on to it. Relayed requests, and cancels
    (no lag), are unchanged. The station's lock is shared under it as well
    (`SharedLock`). CAL real records (hi c307, c256, caladdps c307, cal
    c64 and c32 T0+300 s bursts): ordering client sends by ``send + a x bytes``
    gives the P head order best at a = 6.0 ns/B (mean Spearman 0.951 against
    0.881 at 0; leave-one-out 4.0-6.25 ns/B).
    """

    def __init__(self, app, stamp) -> None:
        terms = part("intake_terms")()
        self.app, self.stamp = app, stamp
        self.intake, self.hull = terms.intake, terms.hull
        self.extrapolated = terms.extrapolated
        # The terms' bytes parts.
        self.intake_b, self.relay_b = terms.intake_bytes, terms.relay_bytes
        # Whether bodies (and jitters) order the turns (`INTAKE_ORDER_ENV`).
        self.by_body = intake_order() in ("body", "lock")
        # What their bytes weigh in that order (`TURN_WEIGHT_ENV`).
        self.size_weight = turn_size_weight(self.intake)
        self.relay, self.per_event = terms.relay, terms.stream
        self.intake_end = -math.inf  # the LP time the last intake ended
        # New connections (`_accept`): when the last one taken in had its body
        # in, and each one read or reading, (channel, seq) -> [arrival, relay
        # service, when its body is in, its bytes once read].
        self.accept_end = -math.inf
        self.accepting: dict[tuple[str, int], list] = {}
        # COMPASS_HTTP_INTAKE_READ=ps (`_accept_ps`): the released requests not
        # yet in, (channel, seq) -> [arrival, relay service, when its body is
        # in, its bytes plus jitter once read]; when the last head was taken in.
        # COMPASS_HTTP_INTAKE_UVLOOP (`UvRead`, `_uv_charge`): an HTTP request's
        # reads follow the loop's poll phases; it supersedes the ps read.
        self.uvloop = intake_uvloop()
        if self.uvloop and terms.knot:
            raise ValueError(
                f"{INTAKE_UVLOOP_ENV}=1 charges each read per_byte_s a byte, and the "
                "http_intake term states a knot (knot_bytes, per_byte_hi_s)"
            )
        self.shared = intake_read() == "ps" and not self.uvloop
        # Under it: the loop-step shares of fixed_s (INTAKE_UVLOOP_STEPS_ENV),
        # and the LP times this server's idle keep-alive connections went idle,
        # the last last (`_connection`).
        self.uv_steps = intake_uvloop_steps() if self.uvloop else None
        self.uv_conn = intake_uvloop_conn() if self.uvloop else "router"
        # COMPASS_HTTP_ADMIT (`http_admit`): an HTTP request's head lag, in
        # seconds a body byte; None with it unset.
        admit = http_admit()
        self.head_s = admit["head_s_per_byte"] if admit is not None else None
        # Its loop work at a relayed JSON response (`_stamping`): (seconds a
        # response, seconds a prompt token id it carries), or None.
        loop_terms = (admit or {}).get("loop")
        self.response_loop = (
            (loop_terms["response_s"], loop_terms["response_token_s"])
            if loop_terms
            else None
        )
        # With COMPASS_ROUTER_POOL unset: the router's pool to this server as
        # the uvloop intake keeps it (atomesh's 50 s idle drop; the served
        # server never closes an idle connection), and each request's
        # connection in it.
        self.uv_pool = RouterPool(ROUTER_POOL_IDLE_S, ROUTER_POOL_MAX_IDLE)
        self.uv_conns: dict[tuple[str, int], int] = {}
        self.reading_ps: dict[tuple[str, int], list] = {}
        self.head_end = -math.inf
        # http seq -> its hang-up, for each stamped request the app is serving
        self.hangups: dict[int, asyncio.Event] = {}
        # http seq -> done once taken in, for each request not yet
        self.untaken: dict[int, asyncio.Future] = {}
        self.cancel_s: float | None = None  # a relayed cancel's (`_cancel_s`)
        # The router's pool to this instance (`ROUTER_POOL_ENV`), the requests
        # not yet given a connection ((channel, seq) -> (arrival, body read)),
        # the releases not yet applied ((t, seq, conn)) and each one's mark.
        self.pool = (
            RouterPool(min(ROUTER_POOL_IDLE_S, part("server_keep_alive")()))
            if router_pool() or not (self.uvloop or self.shared)
            else None
        )
        # COMPASS_ROUTER_POOL_SEED=auto: the record's pool state at this point's
        # first send, applied to this channel's pool at its first HTTP request.
        self.seed_spec, self.seed_done = router_pool_seed_spec(), False
        self.pool_takes: dict[tuple[str, int], tuple] = {}
        self.pool_gives: list[tuple[float, int, int]] = []
        self.pool_marks: dict[tuple[str, int], tuple[bool, int]] = {}
        # Each request whose mark says how it is taken in (`_settle_marked`).
        self.unmarked: dict[tuple[str, int], tuple] = {}

    async def __call__(self, scope, receive, send):
        rt = clock.installed()
        relay_in = relay_out = hangup = route = None
        uv = False  # COMPASS_HTTP_INTAKE_UVLOOP: an HTTP request's reads, not a turn
        taken = [0]  # the request's body bytes, once taken in
        request, sent = None, send  # its channel and seq, once stamped

        async def send(message):
            await sent(message)
            last = message["type"] == "http.response.body"
            last = last and not message.get("more_body")
            if last and not (hangup is not None and hangup.is_set()):
                self._idle(request)

        if rt is not None and scope["type"] == "http":
            relay_in = _relay(rt.table.channels_into(rt.me))
            relay_out = _relay(rt.table.channels_from(rt.me))
            route = _route_path(scope)
            send = _stamping_events(send, rt, self.per_event, route in GENERATION_PATHS)
        if relay_out is not None:
            send = _stamping(
                send,
                rt,
                relay_out,
                self.relay,
                taken,
                self.relay_b,
                getattr(self, "response_loop", None),
            )
        service = 0.0  # the seconds its relay serves it for, where stated
        extra = 0  # the bytes its ids would add inline, less their reference's
        if relay_in is not None:
            body, receive = await _read_body(receive)
            decoded, got, service = decode_relayed(body)
            if decoded is not None:
                scope[RELAYED_JSON] = (body, decoded)
            extra = part("inline_extra")(body)
        else:
            got = self.stamp(scope) if scope["type"] != "lifespan" else None
        if (
            got is None
            and rt is not None
            and rt.in_run
            and scope["type"] == "http"
            and not GENERATION_PATHS.isdisjoint((route, f"{scope['method']} {route}"))
        ):
            return await _refuse_unstamped(rt, scope["method"], route, send)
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
            request = ch, seq
            rt.check_arrival(ch, arrival, seq)
            trigger = _TRIGGER.set((ch, seq))
            jitter = 0.0 if relay_in is not None else _intake_jitter(scope)
            wake, ready = loop.create_future(), loop.create_future()
            read_in = loop.create_future()
            # Its body leaves the socket as it comes, not at its turn.
            reading = asyncio.ensure_future(_body_messages(receive))
            routed = self.pool is not None and ch.startswith("router->")
            if self.shared and self.by_body and relay_in is None:
                if self._accept_ps not in loop.accepts:
                    loop.accepts.append(self._accept_ps)
                self.reading_ps[ch, seq] = [arrival, service, ready, None, jitter]
                reading.add_done_callback(partial(self._read_ps, (ch, seq)))
            elif (
                relay_in is None
                and not (self.shared or self.uvloop)
                and _new_conn(scope)
            ):
                if self._accept not in loop.accepts:
                    loop.accepts.append(self._accept)
                self.accepting[ch, seq] = [arrival, service, ready, None]
                reading.add_done_callback(partial(self._read_new, (ch, seq)))
            else:
                settle = partial(self._ready, ready, arrival, jitter, service, extra)
                if not routed or self.shared or self.uvloop:
                    reading.add_done_callback(settle)
                else:
                    new = [arrival, service, ready, None]
                    self.unmarked[ch, seq] = reading, settle, new, extra
            loop.held[ch, seq] = (arrival, wake, ready)
            uv = self.uvloop and relay_in is None
            if routed or (self.pool is not None and router_pool()):
                if self._take_pool not in loop.accepts:
                    loop.accepts += self._take_pool, self._settle_marked
                self.pool_takes[ch, seq] = (arrival, reading)
                if relay_in is not None:
                    self.seed_done = True  # a relayed channel's pool is not seeded
            try:
                await wake
                # A request counts as handled only once nothing about it still
                # waits on the socket. Its app takes the body read as one
                # message (`_one_message`).
                body = _one_message(await reading)
                cancelled = cancel_seq(body[0].get("body", b""))
                order = (ready.result(), arrival, seq, ch)
                if cancelled is None:
                    self.untaken[seq] = read_in
                else:
                    if not uv:
                        order = (-math.inf, -math.inf, seq, ch)
                    if (its := self.untaken.get(cancelled)) is not None:
                        # A hang-up ends its request's stream: it is read after
                        # the body's last read. The clock may move meanwhile:
                        # that body may be still to come.
                        with rt.lock:
                            rt.count_done_locked(ch, seq)
                        await asyncio.wait([its])
                async with contextlib.nullcontext() if uv else loop.turn(order):
                    nbytes = sum(len(m.get("body", b"")) for m in body) + extra
                    taken[0] = nbytes
                    if uv:
                        # read in the poll phases, charged read by read
                        charged = cancelled is None and self.intake is not None
                        if charged and self.uv_steps is not None:
                            loop.uv_step_s = tuple(
                                x * self.intake[0] for x in self.uv_steps
                            )
                        at, key = arrival, order
                        if getattr(self, "head_s", None) is not None:
                            # COMPASS_HTTP_ADMIT: its head reaches this server
                            # its head lag after its arrival, the router
                            # handing it on once it has the whole body; the
                            # accept queue and the reads take it from then.
                            at = arrival + (
                                self.head_s * nbytes if cancelled is None else 0.0
                            )
                            key = (at, *order[1:])
                            if at > loop.time():
                                # nothing about it waits on the socket now: the
                                # clock may move to its head
                                with rt.lock:
                                    rt.count_done_locked(ch, seq)
                                await asyncio.sleep(at - loop.time())
                        await loop.uv_read(
                            UvRead(
                                key,
                                nbytes if cancelled is None else 0,
                                (
                                    partial(self._uv_charge, loop, at, nbytes)
                                    if charged
                                    else _no_read_charge
                                    if cancelled is None
                                    else loop.take_lock
                                ),
                                read_in,
                                # a hang-up takes none: it closes its request's own
                                new=cancelled is None
                                and self._connection(at, (ch, seq)),
                            )
                        )
                    if service and cancelled is None and not uv:
                        # The relay serves it on this loop, behind those ahead.
                        charge(service)
                    # A relayed cancel's hang-up, and the abort it sends, no
                    # sooner than the least intake declared.
                    relayed = cancelled is not None and relay_in is not None
                    if relayed and (least := self._cancel_s(rt, relay_in)):
                        charge(least)
                    elif cancelled is not None and not uv:
                        loop.take_lock()
                    if self.intake is not None and cancelled is None and not uv:
                        fixed, _, idle = self.intake
                        if arrival >= self.intake_end:
                            fixed = idle
                        lo, hi = self.hull or (0, math.inf)
                        before, cost = loop.time(), fixed + self.intake_b(nbytes)
                        if not lo <= nbytes <= hi:
                            self.extrapolated(
                                rt.me.name, nbytes, (lo, hi), before, cost
                            )
                        charge(cost)
                        # Held back by the interpreter lock: the loop is
                        # starved, and takes the next heads in as sent.
                        loop.starved = loop.time() - before > cost * (1 + 1e-9) + 1e-12
                        self.intake_end = loop.time()
                    with rt.lock:
                        rt.count_done_locked(ch, seq)
            finally:
                reading.cancel()  # a request cancelled before its body was read
                read_in.cancel()  # its turn over, or cancelled before it
                self.untaken.pop(seq, None)
            if cancelled is not None:
                if (hangup := self.hangups.get(cancelled)) is not None:
                    hangup.set()
                    # Settled once the cancelled request's handler has ended.
                    loop.cancel_waits.setdefault(cancelled, []).append((ch, seq))
                else:
                    if cancelled not in rt.handled[ch]:
                        # still to come: its app finds it hung up
                        self.hangups[cancelled] = asyncio.Event()
                        self.hangups[cancelled].set()
                    loop.settle((ch, seq))
                _TRIGGER.reset(trigger)
                await send({"type": "http.response.start", "status": 204})
                await send({"type": "http.response.body", "body": b""})
                return
            if scope["type"] == "websocket":
                loop.settle((ch, seq))
                _TRIGGER.reset(trigger)
                why = f"stamped WebSocket {scope['path']!r}"
                rt.refusals.append(f"http:{why}")
                logger.error("%s: %s rejected: its messages have no stamp", rt.me, why)
                return await send({"type": "websocket.close"})
            hangup = self.hangups.setdefault(seq, asyncio.Event())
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
        except BaseException:
            self._closed(request)
            raise
        finally:
            if hangup is not None:
                del self.hangups[seq]
            # Failed or hung up before its response's end: that closes its
            # connection, so the router never has it idle.
            self.uv_conns.pop(request, None)
            self.pool_marks.pop(request, None)
            if got is not None and rt is not None and rt.loop is not None:
                rt.loop.settle((ch, seq))
                for key in rt.loop.cancel_waits.pop(seq, ()):
                    rt.loop.settle(key)

    def _idle(self, key: tuple[str, int] | None) -> None:
        """The router has read the end of request `key`'s response, and its
        connection is idle, whatever background task the app still runs."""
        if key in self.uv_conns:
            self.uv_pool.give(self.uv_conns[key], asyncio.get_running_loop().time())
        if key in self.pool_marks:
            conn = self.pool_marks[key][1]
            now = asyncio.get_running_loop().time()
            self.pool_gives.append((now, key[1], conn))

    def _closed(self, key: tuple[str, int] | None) -> None:
        """Request `key`'s app raised: uvicorn closes its connection, idle since
        its response's end or not."""
        if key in self.uv_conns:
            self.uv_pool.drop(self.uv_conns[key])
        if key in self.pool_marks:
            conn = self.pool_marks[key][1]
            self.pool.drop(conn)
            self.pool_gives = [give for give in self.pool_gives if give[2] != conn]

    def _connection(self, arrival: float, key: tuple[str, int]) -> bool:
        """Under ``COMPASS_HTTP_INTAKE_UVLOOP=1``: whether request `key`,
        arriving at `arrival`, comes on a new connection. Under
        ``COMPASS_ROUTER_POOL=1`` the router pool's mark (`_take_pool`, made as
        the loop handed it over; a request with none is on a new one); else it
        takes the connection idled last that has been idle no longer than the
        router's 50 s (`RouterPool` of its own: the served server never closes
        an idle connection), and with none the router connects anew; the
        connection goes back idle when the app has answered.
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

    def _uv_charge(
        self, loop, arrival: float, nbytes: int, read: UvRead, n: int
    ) -> None:
        """`UvRead.charge` under ``COMPASS_HTTP_INTAKE_UVLOOP=1``: one read of
        `n` bytes of a request of `nbytes` body bytes that arrived at `arrival`,
        charged on the loop as a turn's intake is: ``per_byte_s`` x `n`, and
        with its first read ``fixed_s``, or ``idle_s`` where it finds no intake
        under way; a body outside the term's hull charged so too, and handed
        in as extrapolated once."""
        rt = loop.rt
        fixed, per_byte, idle = self.intake
        base = (idle if arrival >= self.intake_end else fixed) if read.first else 0.0
        if self.uv_steps is not None:  # the rest is charged at its later steps
            base *= 1.0 - sum(self.uv_steps)
        cost = base + per_byte * n
        lo, hi = self.hull or (0, math.inf)
        before = loop.time()
        if read.first and not lo <= nbytes <= hi:
            whole = base + per_byte * nbytes
            self.extrapolated(rt.me.name, nbytes, (lo, hi), before, whole)
        charge(cost)
        # Held back by the interpreter lock: the loop is starved.
        loop.starved = loop.time() - before > cost * (1 + 1e-9) + 1e-12
        self.intake_end = loop.time()

    def _take_pool(self, loop: "CompassEventLoop") -> None:
        """A router's pool (`ROUTER_POOL_ENV`): as the loop hands requests over, once
        every released request's body is read, give each (a cancel, which the
        traffic LP posts to this instance directly, takes none) its connection
        from the router's pool, after every release up to its arrival, in LP
        order (`RouterPool.apply`); stamp each mark. Charges nothing. One
        released request still being read holds the others back, as
        `CompassEventLoop.hand_over` wakes them together: the releases applied
        before each request are then those up to its arrival, never one that
        came later and went first because its body came late on the wall."""
        stamp_router_conn = part("stamp_router_conn")
        rt = loop.rt
        with rt.lock:
            ready = [
                (key, arrival, reading)
                for key, (arrival, reading) in self.pool_takes.items()
                if rt.is_released(*key)
            ]
        if any(not reading.done() for _, _, reading in ready):
            return
        takes, stamped = (
            [],
            {},
        )  # stamped: COMPASS_HTTP_ADMIT, each request's own arrival
        # (a channel built without __init__, as a test's, has no head lag)
        head_s = getattr(self, "head_s", None)
        for key, arrival, reading in ready:
            del self.pool_takes[key]
            if reading.cancelled() or reading.exception() is not None:
                continue
            body = reading.result()
            if body and cancel_seq(body[0].get("body", b"")) is not None:
                continue
            if head_s is not None:  # COMPASS_HTTP_ADMIT: the router checks
                # a connection out as it hands the request on, its head lag on
                stamped[key] = arrival
                arrival += head_s * sum(len(m.get("body", b"")) for m in body)
            takes.append((arrival, key[1], key))
        if not takes:
            return
        self._seed(self.pool, min(t for t, _, _ in takes))
        marks = self.pool.apply(self.pool_gives, takes)
        self.pool_gives = []
        for arrival, seq, key in sorted(takes, key=lambda x: x[:2]):
            new, conn = self.pool_marks[key] = marks[key]
            stamp_router_conn(stamped.get(key, arrival), new, conn)

    def _settle_marked(self, loop: "CompassEventLoop") -> None:
        """Take in each request `_take_pool` has been through: one it marked as on
        a new connection as `_accept` does, any other as `_ready` does."""
        for key in [k for k in self.unmarked if k not in self.pool_takes]:
            reading, settle, new, extra = self.unmarked.pop(key)
            if key in self.pool_marks and self.pool_marks[key][0]:
                self.accepting[key] = new
                self._read_new(key, reading, extra)
            else:
                settle(reading)
        self._accept(loop)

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
        intake, ``fixed_s + w x (body bytes + extra + jitter) x per_byte_s``,
        with `w` the weight (`TURN_WEIGHT_ENV`) and `extra` the bytes its ids
        would add inline, which depends on nothing the wall decides, or under
        ``COMPASS_HTTP_INTAKE_ORDER=send`` its arrival plus `service` alone; a
        cancel's after every request it can name. A body never read is in at
        once."""
        if ready.done():
            return
        if reading.cancelled() or reading.exception() is not None:
            ready.set_result(arrival)
        elif cancel_seq(reading.result()[0].get("body", b"")) is not None:
            ready.set_result(math.inf)
        else:
            fixed, _, _ = self.intake or (0.0, 0.0, 0.0)
            bytes_s = self.intake_b or _no_bytes
            if not self.by_body:  # COMPASS_HTTP_INTAKE_ORDER=send: as sent
                fixed, bytes_s = 0.0, _no_bytes
            nbytes = sum(len(m.get("body", b"")) for m in reading.result()) + extra
            weighed = self.size_weight * bytes_s(nbytes + jitter)
            ready.set_result(arrival + service + fixed + weighed)

    def _read_new(self, key: tuple[str, int], reading, extra: int = 0) -> None:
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
        entry[3] = sum(len(m.get("body", b"")) for m in body) + extra

    def _accept(self, loop: "CompassEventLoop") -> None:
        """Take in the released requests on new connections one at a time, in
        ``(arrival, seq)`` order, up to the first whose body is not read yet:
        each one's body is in at ``max(arrival + service, the previous one's) +
        fixed_s`` plus the term's bytes part over its body
        (`IntakeTerms.intake_bytes`) times `TURN_WEIGHT_ENV`'s weight, which
        depends on nothing the wall decides."""
        rt = loop.rt
        with rt.lock:
            released = sorted(
                (entry[0], seq, ch)
                for (ch, seq), entry in self.accepting.items()
                if rt.is_released(ch, seq)
            )
        fixed, _, _ = self.intake or (0.0, 0.0, 0.0)
        bytes_s = self.intake_b or _no_bytes
        for _, seq, ch in released:
            arrival, service, ready, nbytes = self.accepting[ch, seq]
            if nbytes is None:
                return
            del self.accepting[ch, seq]
            weighed = self.size_weight * bytes_s(nbytes)
            self.accept_end = max(arrival + service, self.accept_end) + fixed + weighed
            if self.by_body:
                loop.conns[seq, ch] = [conn_reads(nbytes), None]
            if not ready.done():
                ready.set_result(self.accept_end)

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
        the loop's time shared equally (`_shared_reads`), each body's read the
        term's bytes part over it (`IntakeTerms.intake_bytes`). Depends on
        nothing the wall decides."""
        rt = loop.rt
        with rt.lock:
            released = sorted(
                (entry[0], seq, ch)
                for (ch, seq), entry in self.reading_ps.items()
                if rt.is_released(ch, seq)
            )
        if not released or any(
            self.reading_ps[ch, seq][3] is None for _, seq, ch in released
        ):
            return
        fixed, _, _ = self.intake or (0.0, 0.0, 0.0)
        bytes_s = self.intake_b or _no_bytes
        starts, works, readies = [], [], []
        for _, seq, ch in released:
            arrival, service, ready, nbytes, _ = self.reading_ps.pop((ch, seq))
            self.head_end = max(arrival + service, self.head_end) + fixed
            starts.append(self.head_end)
            works.append(bytes_s(nbytes))
            readies.append(ready)
        for ready, end in zip(readies, _shared_reads(starts, works)):
            if not ready.done():
                ready.set_result(end)


def _no_bytes(n) -> float:
    """The bytes part of no intake term: 0.0 s."""
    return 0.0


def _new_conn(scope) -> bool:
    """Whether a request's ``tracestate`` header lines say it came on a new
    connection (`compass.core.carriers.tracestate_new_conn`)."""
    return tracestate_new_conn(
        ",".join(
            v.decode("latin-1")
            for k, v in scope.get("headers", ())
            if k.lower() == b"tracestate"
        )
    )


def _no_read_charge(read: UvRead, n: int) -> None:
    """`UvRead.charge` of a request with no ``http_intake`` term."""


def _one_message(body: list[dict]) -> list[dict]:
    """The body messages `body` of a request read to its end, as its app
    takes them: one ``http.request`` with every byte and no more to come.
    uvicorn's receive hands its app every body byte buffered since the app's
    last receive in one message (uvicorn 0.54 protocols/http/h11_impl.py
    ``RequestResponseCycle.receive``), and the model reads a body whole (under
    ``COMPASS_HTTP_INTAKE_UVLOOP=1`` its reads, `uv_reads`, are all made)
    before the app goes on. The messages `_body_messages` took off the
    harness's socket split the body as that socket happened to deliver it on
    the wall, and the app awaits once more on each receive (Starlette's
    ``BaseHTTPMiddleware.__call__``, its ``call_next``'s
    ``receive_or_disconnect``). Replayed one by one, they would set by that
    split where the app's template job reaches the station among the loop's
    other work at its instant: among the requests a poll phase lets go on
    together, or, on the turn path, among the stream events of the frames
    drained as its turn ends, each charged on the loop. A body that ends
    otherwise (a disconnect) is kept as read."""
    if len(body) < 2 or any(m.get("type") != "http.request" for m in body):
        return body
    whole = b"".join(m.get("body", b"") for m in body)
    return [{"type": "http.request", "body": whole, "more_body": False}]


#: ``1`` states a send floor (`CompassEventLoop.send_floor`), a request's
#: trigger settled once the request reaches its engine (the ``settle_at_send`` part);
#: unset or ``0``, none (opt-in, M3.1 kit word).
SEND_FLOOR_ENV = "COMPASS_SEND_FLOOR"
#: ``1``: a station job is placed on the loop's own turns only, by a charge or
#: once the loop is idle at its instant, never by its thread's post: the loop
#: turn a post lands in follows the wall, and the timer of a result due once
#: placed fires the turn after the one that sets it (`SimExecutor._serve`).
#: It takes ``COMPASS_LP_PLACE=0`` (`LP_PLACE_ENV`), which places jobs too.
PLACE_ON_LOOP_ENV = "COMPASS_LOOP_PLACE_ON_LOOP"


def send_floor_on() -> bool:
    """`SEND_FLOOR_ENV` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(SEND_FLOOR_ENV)


def places_on_loop() -> bool:
    """`PLACE_ON_LOOP_ENV` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(PLACE_ON_LOOP_ENV)


#: The trigger message of the request this task serves, ``(channel, seq)``.
_TRIGGER = contextvars.ContextVar("compass_trigger", default=None)


def settle_trigger() -> None:
    """The request this task serves has reached its engine: its trigger is settled."""
    rt = clock.installed()
    key = _TRIGGER.get()
    if key is not None and rt is not None and rt.loop is not None:
        if threading.current_thread() is rt.owner:
            rt.loop.settle(key)


def _intake_jitter(scope) -> float:
    """The intake jitter, in bytes, a request's ``tracestate`` header lines
    carry (`compass.core.carriers.tracestate_jitter`); 0.0 with none."""
    return tracestate_jitter(
        ",".join(
            v.decode("latin-1")
            for k, v in scope.get("headers", ())
            if k.lower() == b"tracestate"
        )
    )


def _route_path(scope) -> str:
    """The path the app's router matches: the scope's, less the server's root path."""
    path = scope.get("path", "")
    route = path.removeprefix(scope.get("root_path", ""))
    return route if route[:1] in ("", "/") else path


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


def _stamping_events(send, rt, per_event=None, generation=False):
    """`send`, stamping each event of an SSE response body sent during the run,
    with `per_event`, `IntakeTerms.stream`'s seconds, first charged
    on the loop for each event of the frame but a ``[DONE]``. A refusal (status
    400 or above) of a stamped `generation` request that is not streamed is
    held to its last body message and sent stamped in its header
    (`answer_header`) on the channel `answer_channel` names, with none sent as
    it comes.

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
    held, answer = [], None  # a response that is not streamed, and its channel

    async def stamping(message):
        nonlocal events, ended, stream, final, answer
        if ended:
            return
        if message["type"] == "http.response.start":
            content_type = dict(message.get("headers", [])).get(b"content-type", b"")
            events = content_type.startswith(b"text/event-stream")
            # a cancel's own answer has its trigger reset
            stamped = rt.in_run and _TRIGGER.get() is not None
            refused = message.get("status", 200) >= 400
            if generation and not events and stamped and refused:
                answer = answer_channel(rt)
        elif events and rt.in_run:
            *sent, tail = message.get("body", b"").decode().split("\n\n")
            if per_event:
                n = sum(1 for e in sent if not e.endswith("data: [DONE]"))
                if n:
                    charge(per_event * n)
            if stream is None:
                stream, final = stream_channels(rt)
            text = stamp_split_events(sent, tail, rt, stream, final)
            message = {**message, "body": text.encode()}
            if text.endswith("\ndata: [DONE]\n\n"):
                ended, message["more_body"] = True, False
        if answer is None:
            return await send(message)
        held.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body"):
            start, *body = held
            line = answer_header(*rt.stamp_send(answer), answer)
            await send({**start, "headers": [*start.get("headers", ()), line]})
            for message in body:  # back to back, as a [DONE] ends its response
                await send(message)

    return stamping


def _prompt_token_count(raw: bytes) -> int:
    """The number of prompt token ids a JSON response `raw` carries (prefill's
    response to the router: ``prompt_token_ids`` at its top level or in the
    first item of one of its lists), those a hand-off reference stands for
    (the ``id_count`` part) counted as inline; 0 for none or a body that
    is not JSON."""
    try:
        doc = json.loads(raw)
    except ValueError:
        return 0
    if not isinstance(doc, dict):
        return 0
    ids = doc.get("prompt_token_ids")
    if isinstance(ids, list):
        return part("id_count")(ids)
    for v in doc.values():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            ids = v[0].get("prompt_token_ids")
            if isinstance(ids, list):
                return part("id_count")(ids)
    return 0


def _stamping(
    send, rt, ch: str, relay=None, taken=(0,), relay_b=None, response_loop=None
):
    """`send`, holding a JSON response back until its body is whole, to stamp it
    for `ch`, arriving at the channel's lookahead; with `relay`,
    `IntakeTerms.relay`'s ``(fixed_s, per_byte_s, router_s)``, carrying
    ``fixed_s + bytes x per_byte_s - router_s`` where that is positive as the
    relay's service time (`carriers.RELAY_SERVICE`), which the receiving
    `HttpChannel` charges on its loop. ``bytes`` are those of the request the
    router builds for decode from the client's request, whose body's bytes
    `taken` holds, and this response's prompt token ids: the two bodies'
    bytes, the ids counted as if inline where a reference stands for them.
    Under ``COMPASS_RELAY_LATENCY=1`` (`RELAY_LATENCY_ENV`) that time is the
    relay's latency instead: the send arrives that much after the channel's
    lookahead and carries no service time, so decode's loop takes it in at its
    own ``http_intake`` cost alone, at its turn.

    With `response_loop`, ``(response_s, response_token_s)`` (``COMPASS_HTTP_ADMIT``'s
    ``loop`` terms, `http_admit`), a response it stamps (one with a
    ``kv_transfer_params`` object; no other is charged) takes ``response_s +
    response_token_s x`` the prompt token ids it carries (`_prompt_token_count`,
    those a hand-off reference stands for too):
    prefill's API server builds that JSON, its ``prompt_token_ids`` list
    included, on its loop. The
    response is stamped that much later (arriving that much after the channel's
    lookahead) and the loop is charged that time once it is sent, and sent
    whole (`_flush_writes`): advancing the clock before the router LP has it
    would wait for a grant the router LP, running and reading this response,
    never gives. CAL real records (cal, hi,
    caladdps, addp): the loop thread's CPU past F10's intake price is
    0.56 ms a response + 66 ns a prompt token (tools fit_loop.py, 2 s windows).

    An early handoff's answer (the ``early_handoff_header`` part), two NDJSON
    lines, is stamped a line at a time as each leaves: its first, prefill's answer, as a
    JSON response is, its relay terms and loop charge alike; its second,
    prefill's end, with a stamp of its own on `ch` (in an empty
    ``kv_transfer_params``) where `ch` reaches LP router, which holds it and
    releases prefill's load in that turn. Where no router LP is, nothing on the
    clock reads it, and it leaves unstamped."""
    start, chunks = None, []
    lines = None  # an early handoff's lines sent so far
    early = part("early_handoff_header")
    latency = relay_latency()
    fixed_only = latency == "fixed"

    def stamped(raw: bytes) -> tuple[bytes, float]:
        """`raw`, a relayed JSON response, stamped for `ch`; and the loop's
        time to build it, charged once it is sent (`charged`)."""
        service, late = None, None
        if relay is not None:
            fixed_s, per_byte_s, router_s = relay
            n = taken[0] + len(raw) + part("inline_extra")(raw)
            # The term's bytes part (`relay_b`, `IntakeTerms.relay_bytes`).
            extra = fixed_s + (relay_b(n) if relay_b else n * per_byte_s) - router_s
            if fixed_only:
                # The fixed part past router_s is the relay's latency; its
                # per-byte part stays decode's loop's service, which receives
                # and parses the relayed body as it arrives.
                late = max(fixed_s - router_s, 0.0) or None
                rest = extra - (late or 0.0)
                service = rest if rest > 0 else None
            elif extra > 0:
                late, service = (extra, None) if latency else (None, extra)

        built = [0.0]  # COMPASS_HTTP_ADMIT: the loop's build of a relayed response

        def stamp():
            # COMPASS_HTTP_ADMIT loop terms: a relayed response (one that
            # carries kv_transfer_params, which alone is stamped) leaves its
            # build time on the loop later; any other is charged nothing. The
            # clock is not advanced before the send: the router LP is running,
            # reading this response, and grants no time until it has it.
            if response_loop is not None:
                built[0] = response_loop[0] + response_loop[1] * _prompt_token_count(
                    raw
                )
            delay = (late or 0.0) + built[0]
            if not delay:
                return rt.stamp_send(ch)
            return rt.stamp_send(ch, rt.now + rt.table.lookahead(ch) + delay)

        return with_relay_stamp(raw, stamp, service), built[0]

    def charged(built: float) -> None:
        if built:
            # The loop's own time for that build, once the response has left
            # the transport's buffer (`_flush_writes`): the charge may wait
            # for a grant the router LP gives only once it has this response.
            _flush_writes(asyncio.get_running_loop())
            charge(built)

    async def early_line(message):
        """One line of an early handoff's answer, as it leaves."""
        nonlocal lines
        raw, built = message.get("body", b""), 0.0
        if not raw:
            return await send(message)
        if lines == 0:
            line, built = stamped(raw.rstrip(b"\n"))
            raw = line + b"\n"
        elif lines == 1 and rt.table.channel(ch).target.name == "router":
            ended = {**json.loads(raw), "kv_transfer_params": {}}
            line = with_relay_stamp(
                json.dumps(ended).encode(), lambda: rt.stamp_send(ch)
            )
            raw = line + b"\n"
        lines += 1
        await send({**message, "body": raw})
        charged(built)

    async def stamping(message):
        nonlocal start, lines
        if message["type"] == "http.response.start":
            headers = message.get("headers", [])
            if early is not None and (early, b"1") in headers:
                lines = 0
                return await send(message)
            if (b"content-type", b"application/json") in headers:
                start = message
                return
        if lines is not None:
            return await early_line(message)
        if start is None:
            return await send(message)
        chunks.append(message.get("body", b""))
        if message.get("more_body", False):
            return
        body, built = stamped(b"".join(chunks))
        headers = [(k, v) for k, v in start["headers"] if k != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body})
        charged(built)

    return stamping


def _flush_writes(loop, diag_s: float = DIAG_S) -> None:
    """Send what `loop`'s transports hold unsent, on this thread and in wall
    time only, until none holds any: each socket a transport waits to write is
    polled and, once writable, written by that transport's own writer
    callback, as the loop's next poll phase would write it. No LP time passes
    and no other callback runs, so the run's virtual time is the one it has
    when a write goes out whole at once.

    `_stamping` calls it before it charges the loop for a relayed response's
    build (``COMPASS_HTTP_ADMIT``'s ``loop`` terms). A charge on the loop that
    needs a grant blocks this thread, and the router LP gives that grant only
    once it has read this response: a large one (its ``prompt_token_ids``)
    that the socket did not take whole stays in the transport's buffer, which
    only this thread's next poll phase would send. IRS3 on loaded hosts:
    "released frontend-P->router:relay seq N has not reached the router",
    for good, at a seq that depended on the wall."""
    sel = getattr(loop, "_selector", None)
    if sel is None:
        return
    warn_at = time.monotonic() + diag_s
    while True:
        writers = {}
        for key in list(sel.get_map().values()):
            handle = (
                key.data[1]
                if isinstance(key.data, tuple) and len(key.data) == 2
                else None
            )
            if (
                key.events & selectors.EVENT_WRITE
                and handle is not None
                and not handle.cancelled()
            ):
                writers[key.fd] = handle
        if not writers:
            return
        poll = select.poll()
        for fd in writers:
            poll.register(fd, select.POLLOUT)
        for fd, _ in poll.poll(50):
            if fd in writers:
                writers[fd]._run()
        if warn_at is not None and time.monotonic() > warn_at:
            logger.warning(
                "%d socket(s) still hold unsent response bytes after %s wall "
                "seconds; still sending them before the loop's charge",
                len(writers),
                diag_s,
            )
            if (rt := clock.installed()) is not None:
                rt.diagnostics += 1
            warn_at = None
