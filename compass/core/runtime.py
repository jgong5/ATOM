# SPDX-License-Identifier: MIT
"""The logical-process side of the simulated clock: time requests, sends and release.

One `LPRuntime` per logical process (LP), in the process of its clock owner: the
engine step loop or the frontend event loop. The owner is the only thread that
moves the LP clock and the only one that produces a cross-LP message. It asks the
clock authority for time over an injected connection, ``conn.send((kind, t,
log, t_daemon))`` then ``conn.recv() -> (G, released)``, and every request
carries the sends registered since the previous one, so the authority knows each
message an LP produced before it moves that LP's clock.

An LP starts from the clock and next sequence numbers its connection's bind
was answered with (``conn.joined``), 0 for each without one. A grant marked as
the end of client run ``k`` moves nothing and calls `client_run_ended(k)`,
where the LP hands in its part of that client run's summary.

A grant to ``+inf`` closes the simulation window (`end_run`) before the process
begins to shut down: the run is finished, and the owner's loop must exit rather
than run its timers at ``+inf``. A clock call after it raises; the wrappers send
shutdown frames unstamped (arrival ``None``), so only a direct `stamp_send` call
returns a ``+inf`` arrival; and `close` raises if the owner leaves before it.

A grant with a ceiling (`compass.core.clock.Released`) lets the owner answer
its own `advance_to` and `next_event` below it, as the authority would have
answered them, without a call. Each such step goes with the next call, with
how many of the call's logged sends were made before it. Once a grant has
carried one, `next_event` asks the authority for every message below the next
ceiling ahead of time; the owner releases each in the step that reaches it.
`ask_next_event`, whose caller waits on the connection, always asks.

An owner whose grants carry the authority's essential horizon
(`compass.core.clock.Released.horizon`, handed to a downstream pipeline stage
under ``COMPASS_PP_QUIET`` and to an engine LP with no offering channel into it
under ``COMPASS_NER_WIDE``) also answers its own `next_event` up to its ceiling
less the cycle term while its sends since the call allow, as its `advance_to`,
and for a daemon deadline at or below that horizon: the authority grants a
daemon deadline once some essential time reaches it, and its horizon only grows.

A member of a DP group, its connection bound as one (``conn.member``), asks
its group step's rounds up to its own return in one call, and the rounds it
owes in one more (`advance_group`, `settle`); the call's one grant releases
what each of its rounds released to it. When the grant it returns at carries
a ceiling, the authority granted its owed rounds below it ahead and sent what
they release with that grant: `settle` steps through them, releasing each
message in the step that reaches it, and reports the steps with the call for
the rounds left or, with none left, in a ``REPORT`` that waits for no reply.

A grant names the messages it releases as ``{channel: [(seq, arrival)]}``.
`_step_through` releases them one at a time in ``(arrival, channel, seq)``
order, setting the LP clock to each arrival. On a ``thread`` channel it then
waits until the receiving thread is back at its wait point, so a handler runs
with the clock at its message's arrival and nothing else in the LP moving. An
``inline`` channel is read by the owner itself at its own receive point, so
there is nothing to wait for. Messages are counted by ``(channel, seq)``, so a
channel need not be FIFO. The ``(channel, seq)`` sets here are only ever tested
for membership, never iterated.

The receive side (`WrappedSocket`, `WrappedPoller`) calls `check_arrival` for
every stamped frame it reads, holds a frame back until `is_released`, and
brackets handing one to ATOM with `handed_over` and `back_at_wait_point`. The
send side stamps each frame with `stamp_send`, directly or through the
`RelayQueue` that stands in for the engine's output queue.

A handler, or a thread a handler wakes, that would send instead `offer`s the
send: the owner makes it once the handler is back at its wait point, stamped at
the arrival of the message the handler was given, before it releases the next.
A grant releasing a message on a channel the table marks offering may fall
short of the TAR rounds asked, at that message's arrival: the owner then asks
the rounds left again, and a parked member parks again. An own step counts the
sends offered while it walks as made before it (#3767).
"""

import contextlib
import json
import logging
import math
import os
import pickle
import queue
import threading
import time

import zmq

from compass.core.clock import ChannelTable, LpId
from compass.core.clock.channels import ReceiveMode

logger = logging.getLogger("compass")

#: Wall seconds a released message may stay unhandled before one diagnostic is
#: printed. The wait itself goes on: it costs no simulated time.
DIAG_S = 30.0

#: The lifecycle events an LP's observers watch (`LPRuntime.observe`): the LP
#: entering its run, its step loop's idle point before each step it takes,
#: and its last hand-in.
START = "start"
STEP = "step"
HAND_IN = "hand_in"

#: The runtime of the LP this process belongs to, or None on a real run.
_installed: "LPRuntime | None" = None


def install(runtime: "LPRuntime | None") -> None:
    """Make every `now` in this process read `runtime`; None restores the real clock."""
    global _installed
    _installed = runtime
    if runtime is not None:
        # Measurement only, never landed: counters beside the run, off unless
        # COMPASS_MEAS_DIR is set (`compass.core.meas`). `install` is
        # `COMPASS_ONLY`, so `atom_digest` does not read this.
        from compass.core import meas

        meas.attach_runtime(runtime)


def installed() -> "LPRuntime | None":
    """The runtime installed in this process, or None on a real run."""
    return _installed


def served_clock(rt) -> float:
    """What a hooked clock read takes: the LP clock of `rt`, and once the `+inf`
    grant ended its run, its last finite clock plus the wall seconds since. A
    background thread still reads its clock then, such as a trace exporter's."""
    t = rt.read_clock()
    return t if t < math.inf else rt.before_inf + (time.monotonic() - rt.inf_wall)


def now(real) -> float:
    """The LP clock (`served_clock`) while a runtime is installed; otherwise `real()`.

    A serving-path read passes the machine clock it read before, so a real run
    reads exactly what it did, and a simulated one never calls it.
    """
    runtime = _installed
    return real() if runtime is None else served_clock(runtime)


def sleep(seconds: float, real) -> None:
    """In a run, the clock owner's idle point until `seconds` from now or its
    next arrival, whichever is first; otherwise `real(seconds)`."""
    runtime = _installed
    if runtime is None or not runtime.in_run:
        real(seconds)
    else:
        runtime.next_event(runtime.now + seconds)


#: The station job this thread is serving, as ``job.cur = (station, k)``; the
#: executor running the job sets it and clears it.
job = threading.local()


def current_job_time() -> float | None:
    """The clock inside this thread's station job, or ``None`` outside one."""
    cur = getattr(job, "cur", None)
    return None if cur is None else cur[0].time_in_job(cur[1])


class Straggler(Exception):
    """An unreleased message whose arrival this LP has already released past."""


class _Wakeup(threading.Event):
    """An event `zmq.zmq_poll` can also wait on, through `fd`, beside the sockets.

    A release sets it when its channel is in `channels`, the ones its thread's
    poller waits on, and every release sets it while `channels` is None."""

    def __init__(self) -> None:
        super().__init__()
        # ponytail: a receiving thread's eventfd is never closed; threads are few
        self.fd = os.eventfd(0, os.EFD_NONBLOCK)
        self.channels: frozenset[str] | None = None

    def set(self) -> None:
        super().set()
        os.eventfd_write(self.fd, 1)

    def clear(self) -> None:
        super().clear()
        with contextlib.suppress(BlockingIOError):
            os.eventfd_read(self.fd)


class LPRuntime:
    # Here, not at the top: an import there would move `atom_digest`.
    from heapq import heappop as _heappop
    from heapq import heappush as _heappush

    #: An owner's own NER steps past its ceiling between two calls,
    #: at most: the call that reports them is one frame, which the clock's
    #: stream takes up to `compass.core.clock_transport.stream.LARGEST_FRAME`
    #: (about 50 bytes a step); past them it asks, as the authority's own
    #: grant is the step's.
    QUIET_STEPS = 4096

    class RunEnded(RuntimeError):
        """After a stop's ``+inf`` grant (`stop_ended`), a clock call, or, on
        an owner that `unwinds`, the TAR that grant answered: the run is over,
        so no time can be given to what asked."""

    def __init__(
        self,
        me: LpId,
        table: ChannelTable,
        conn,
        *,
        owner: threading.Thread | None = None,
        diag_s: float = DIAG_S,
    ) -> None:
        self.me, self.table, self.conn, self.diag_s = me, table, conn, diag_s
        self.member = getattr(conn, "member", None)  # of a DP group's LP, or None
        self.owner = owner or threading.current_thread()
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.in_run = False
        self.started = False  # whether `start_run` was ever called
        self.now, seqs = getattr(conn, "joined", None) or (0.0, {})
        self.send_log: list[tuple[str, int, float]] = []
        self.next_seq = {c.name: seqs.get(c.name, 0) for c in table.channels_from(me)}
        self.client_run_ended = None  # called with k at the end of client run k
        into = [c.name for c in table.channels_into(me)]
        self.arrived: dict[str, set[int]] = {ch: set() for ch in into}
        self.released: dict[str, set[int]] = {ch: set() for ch in into}
        self.handled: dict[str, set[int]] = {ch: set() for ch in into}
        # Released and not yet read, per channel, and how many released are not
        # yet handled: kept as messages come and go, so a check reads them
        # without walking every message the run has brought.
        self.unread: dict[str, set[int]] = {ch: set() for ch in into}
        self.unhandled: dict[str, int] = dict.fromkeys(into, 0)
        # Channels into it whose XSUB closed in the run (`WrappedSocket.close`).
        self.closed: set[str] = set()
        self.inline = tuple(c for c in into if table.recv_mode(c) is ReceiveMode.INLINE)
        self.threaded = tuple(
            c for c in into if table.recv_mode(c) is ReceiveMode.THREAD
        )
        # Frames read but not released, (channel, seq) -> arrival: checked at each drain.
        self.unreleased: dict[tuple[str, int], float] = {}
        # The same as (arrival, channel, seq), least first; an entry released
        # since is dropped once it is least.
        self.unreleased_order: list[tuple[float, str, int]] = []
        self.taken_by: dict[threading.Thread, tuple[str, int]] = {}
        # A receiving thread's wakeup, or an asyncio channel socket's (`AsyncWrappedSocket`).
        self.wakes: dict[object, _Wakeup] = {}
        # address -> the channel kind it carries, or each kind of a shared socket
        self.endpoints: dict[str, str | tuple[str, ...]] = {}
        self.relays: dict[str, RelayQueue] = {}  # channel -> the engine's output relay
        self.calls = 0  # clock calls made, TAR and NER, its own steps included
        self.ceiling = -math.inf  # the latest grant's, below which it answers itself
        # The latest grant's ceiling less its cycle term, below which it answers
        # its own TARs while `sent_reach` allows; only with no offering channel
        # into it, whose messages a TAR must stop at.
        self.wide = -math.inf
        self.may_widen = not any(table.offering(c) for c in into)
        # The essential horizon its latest grant carried (a downstream pipeline
        # stage under COMPASS_PP_QUIET, whose stage loop's install states its
        # floor): with one, `next_event` answers more of its own NERs.
        self.horizon: float | None = None
        # Min over its sends since its last call of the arrival plus the least
        # distance from the receiver back to it: a reaction reaches it no earlier.
        self.sent_reach = math.inf
        self._back = {
            c.name: table.distance(c.target, me) for c in table.channels_from(me)
        }
        self.asks_ahead = False  # a grant has carried a ceiling
        self.ahead: list[tuple[float, str, int]] = []  # sent ahead, by arrival
        self.steps: list[tuple] = []  # (kind, t, G, n) taken since its last call
        self.asked = False  # a next-event request is out, its grant not taken
        self._idle_calls = 0  # `calls` when the step loop last passed its idle point
        # The owner took a released inline message since its loop's idle point.
        self.took_inline = False
        # Its last `settle` since that idle point released a message (`_next_event`).
        self.settled_input = False
        # Under a decode lead: each promise told the authority, channel ->
        # no send there before it, and those made since, which ride the next
        # request; a prefill engine's channel for its finishing outputs, where
        # it promises them; and how far past its pull its last step's reply
        # put the next finishing output, 0 where one may surface there.
        self.promised: dict[str, float] = {}
        self.promises: dict[str, float] = {}
        self.finish_ch: str | None = None
        self.finish_after = 0.0
        self.owed: list[float] = []  # DP group rounds left before (`advance_group`)
        # A member's: its owed rounds below this were granted ahead of it.
        self.owed_ceiling = -math.inf
        # A member's owed rounds paid, those it stepped through on its own, and
        # the reports that paid them all.
        self.paid = {"rounds": 0, "ahead": 0, "reports": 0}
        self.parking = False  # a DP member between its state sync and its park
        self.woken = False  # the last grant released a message on an offering channel
        # The frontend's event loop, once built: a frame a thread takes is a job on it.
        self.loop = None
        # Clock calls refused, as run-summary reasons ``clock:<call> ...``: a
        # caller such as an output thread or an HTTP handler may log and drop
        # the exception.
        self.refusals: list[str] = []
        # One-shot stall diagnostics printed in this process, for the run summary.
        self.diagnostics = 0
        # Whether the owner holds work a bounded poll must not idle past: then
        # the poll's bound is an essential deadline, else a daemon one.
        self.holds_work = lambda: False
        # The clock it held before the ``+inf`` grant that ended its run, once
        # that grant came: its last finite clock.
        self.before_inf: float | None = None
        self.inf_wall: float | None = None  # `time.monotonic()` at that grant
        # Sends offered off the owner (`offer`), in order, not yet made.
        self.offers: list = []
        # Whether a TAR a stop's ``+inf`` grant answers raises `RunEnded`, so
        # the owner leaves the step it was pricing at the run's end rather
        # than finish it past that end: an engine's (`compass.engines.atom.run.engine_loop`).
        self.unwinds = False
        # Whether the ``+inf`` grant was a stop's (`Released.stopped`): the run
        # ended where a signal found it, not at the finish, where every LP waits.
        self.stop_ended = False
        # The error that ended the run, raised again at each later clock call.
        self._lost: Exception | None = None
        # Stamped frames a stop's ``+inf`` grant left unreleased, read before
        # or after it, as ``(channel, seq, arrival)``: each sender logged its
        # send with a request that reached the authority after the stop had
        # finished the run, so no grant releases it (`check_arrival`). At the
        # finish such a frame is a straggler, as before it.
        self.cut_off: list[tuple[str, int, float]] = []
        # The send floor stated with each TAR and NER (`floor_fn`, None for
        # none), and the trigger messages it is told of as they are released:
        # those on a channel from no engine LP (`on_trigger`).
        self.floor_fn = None
        self.on_trigger = None
        # A decode DP member under the run file's ``decode_idle_floor``: what
        # says it owes a send its own clock settles, which bars its floor
        # (`advance_group`); None for an LP that states no idle floor. The
        # daemon deadline its step loop's idle point last stated, its next
        # metrics push, and the floor the step's first TAR states, once.
        self.idle_floor_owed = None
        self.daemon_at = math.inf
        self.step_floor = None
        # A serving prefill stage under COMPASS_KV_NOTICE_AT_DONE=1
        # (`compass.engines.atom.kv.connector.NOTICE_AT_DONE`): `stop_fn()`, the next
        # time at which it decides its KV writes (``inf`` for none), where the
        # owner stops in any TAR or NER and calls `on_stop(now)`, as it does at
        # a grant that released a message on an offering channel to it, and
        # `stop_every`, the longest a TAR round runs without such a stop. None
        # and ``inf`` otherwise, and nothing changes.
        self.stop_fn = None
        self.on_stop = None
        self.stop_every = math.inf
        self.n_released = 0  # messages released so far (`next_event` under `stop_fn`)
        # A KV-polling engine's loop and KV models (`run.skip_dry_polls`), each
        # ``(until, skipped)``: the earliest instant a poll may find anything to
        # do, were no message to come, and what the last poll passed would keep.
        self.quiet: list = []
        self.poll_s = math.inf  # the loop's KV poll interval
        # `calls` after a KV poll whose wait ended at its own poll, nothing
        # released: a pass from it that makes no clock call left no work.
        self.dry_from = None
        self.trigger_chs = frozenset(
            c.name for c in table.channels_into(me)
            if not c.source.name.startswith("engine")
        )
        # Each event's observers, in registration order (`observe`).
        self.observers: dict[str, list] = {e: [] for e in (START, STEP, HAND_IN)}
        # D3.9 (`compass.engines.atom.topology`'s `serve_lead`, `pipeline_lead`
        # and `relay_floor`), each checked here, where a send is stamped:
        # - per standing channel out (`ChannelTable.mark_standing`), the
        #   function whose value it promises with each clock call
        #   (`standing_fns`), and the least arrival of a message opening sends
        #   on it released since its last promise was told (`opened_since`);
        # - per floor group (`ChannelTable.mark_floor_group`), the function
        #   whose value, a time or None for none, it states with each TAR and
        #   NER (`group_floor_fns`), and the floors in force (`group_floors`),
        #   each voided by a trigger of its group released to it;
        # - per pipeline channel with a least send (`ChannelTable.mark_least_sends`),
        #   the starts of the forwards whose send on it is still to come
        #   (`forward_starts`, `forward_began`) and, per input channel with a
        #   least past it, the arrivals released and not yet answered;
        # - `answer_floor(ch)`, set by an LP whose sends on `ch` answer a
        #   released message no sooner than a declared least: the earliest
        #   departure it allows now, or None.
        self.standing_fns: dict = {}
        # Per channel in, a function called with each message on it as it is
        # released, `(channel, seq)`.
        self.release_hooks: dict = {}
        self.opened_since: dict[str, float] = {}
        self.group_floor_fns: dict = {}
        self.group_floors: dict[str, float] = {}
        self.forward_starts: list[float] = []
        self.answer_floor = None
        self._opening: dict[str, list[str]] = {}
        self._group_triggers: dict[str, list[str]] = {}
        self._covered_group: dict[str, str] = {}
        self._inputs: dict[str, list[tuple[str, float]]] = {}
        self._input_arrivals: dict[str, list[float]] = {}
        for c in table.channels_from(me):
            if getattr(table, "standing", lambda _: False)(c.name):
                self.promised[c.name] = table.standing_at(c.name)
                into, _ = table.opened_by(c.name)
                if into:
                    self.opened_since[c.name] = math.inf
                for name in into:
                    self._opening.setdefault(name, []).append(c.name)
            for name, least in getattr(table, "least_after", lambda _: {})(
                c.name
            ).items():
                self._inputs.setdefault(c.name, []).append((name, least))
                self._input_arrivals.setdefault(name, [])
        self._counts_forwards = any(
            getattr(table, "least_send", lambda _: 0.0)(c.name) > 0.0
            for c in table.channels_from(me)
        )
        for group, (covered, triggers) in getattr(table, "floor_groups", lambda _: {})(
            me
        ).items():
            for name in covered:
                self._covered_group[name] = group
            for name in triggers:
                self._group_triggers.setdefault(name, []).append(group)

    @property
    def idle_calls(self) -> int | None:
        """`calls` when the step loop last passed its idle point
        (`compass.core.runtime.idle`), or None while the pass since took a released
        inline message and another still waits untaken. `idle` reads a pass
        that made no clock call as one that ran nothing, and waits for the
        LP's next event; a pass that took a message ran it, and the loop takes
        the next one at once, so the LP is not idle (#4631). Here, not in
        `idle`, which is in `atom_digest`."""
        if self.took_inline and self.inline_pending():
            return None
        return self._idle_calls

    @idle_calls.setter
    def idle_calls(self, value: int) -> None:
        if self._lost is not None:  # `idle` asks nothing once the run ended
            raise self._lost
        # A prefill engine's idle point after a pass that made clock calls, its
        # last step promising past its pull: the next finishing output comes
        # from a step scheduled from here on, charged at least the least
        # output step that step's reply stated. Promised here, not in `idle`:
        # `idle` is in `atom_digest`, so editing it strands every fitted law
        # (#4339 moves its simulated branch into this class).
        if self.idle_floor_owed is not None:
            # `idle`'s daemon deadline, read from its frame for the same reason.
            import sys

            caller = sys._getframe(1)
            mine = caller.f_globals.get("__name__") == __name__
            if mine and caller.f_code.co_name == "idle":
                self.daemon_at = caller.f_locals.get("t_daemon", math.inf)
        if (
            self.finish_ch is not None
            and self.in_run
            and value == self.calls != self._idle_calls
            and self.finish_after > 0.0
            and self.now < math.inf
            and self.promise(self.finish_ch, self.now + self.finish_after, True)
        ):
            value = self.calls
        self._idle_calls = value
        self.took_inline = self.settled_input = False

    def promise(self, ch: str, t: float, at_once: bool = False) -> bool:
        """Promise no send on `ch` before `t`. It rides the next request and
        binds the sends logged after it; with `at_once`, a ``PROMISE`` that
        waits for no reply carries it now, but not while a next-event request
        is out, a park is due, messages sent ahead are unreached or a round
        granted ahead is unreported. Returns whether it went now."""
        if ch in self.opened_since or self.table.standing(ch):
            bound = self._standing_bound(ch)
            if t < bound:
                self._refuse(
                    f"promise on standing {ch} at {t}, below the bound {bound} "
                    "it stands at: a standing bound never falls"
                )
        self.promises[ch] = t
        if not at_once or (
            self.asked
            or self.parking
            or self.ahead
            or any(r < self.owed_ceiling for r in self.owed)
        ):
            return False
        self._ca_send("PROMISE", self.now, math.inf)
        return True

    def _standing_bound(self, ch: str) -> float:
        """The bound standing channel `ch` stands at: its promise told, and
        the least arrival opening sends on it released since, plus their least."""
        bound = self.promised.get(ch, -math.inf)
        since = self.opened_since.get(ch, math.inf)
        if since < math.inf:
            bound = min(bound, since + self.table.opened_by(ch)[1])
        return bound

    def forward_began(self) -> None:
        """The clock owner begins a forward whose pipeline send is still to
        come (`ChannelTable.mark_least_sends`)."""
        if self._counts_forwards:
            self.forward_starts.append(self.now)

    def _check_send(self, ch: str, departure: float) -> None:
        """Refuse, by name and before anything is sent, a send on `ch`
        leaving at `departure` that breaks a bound this LP declared: its
        promise, a standing bound, a floor group's floor in force, its least
        past the forward that makes it or the input it answers, or
        `answer_floor`'s."""
        # The promise told, as `ClockAuthority._register` reads it: a standing
        # channel's notices all lie at or past it (`_ca_send`).
        bound = self.promised.get(ch, -math.inf)
        if departure < bound:
            self._refuse(
                f"stamp_send on {ch} at {departure}, before its promise {bound}, "
                "on which other LPs may stand"
            )
        group = self._covered_group.get(ch)
        if group is not None and departure < self.group_floors.get(group, -math.inf):
            self._refuse(
                f"stamp_send on {ch} leaving at {departure}, below its floor "
                f"group {group!r}'s floor {self.group_floors[group]} with no "
                "trigger released"
            )
        least = self.table.least_send(ch) if hasattr(self.table, "least_send") else 0.0
        if least > 0.0 and self.forward_starts:
            began = self.forward_starts.pop(0)
            if departure < began + least * (1 - 1e-9) - 1e-12:
                self._refuse(
                    f"stamp_send on {ch} leaving at {departure}, {departure - began} s "
                    f"after its forward began at {began}, under the least send {least}"
                )
        for name, after in self._inputs.get(ch, ()):
            arrivals = self._input_arrivals[name]
            if arrivals:
                a = arrivals.pop(0)
                if departure < a + after * (1 - 1e-9) - 1e-12:
                    self._refuse(
                        f"stamp_send on {ch} leaving at {departure}, {departure - a} s "
                        f"after the {name} it answers arrived at {a}, under its least {after}"
                    )
        if self.answer_floor is not None:
            floor = self.answer_floor(ch)
            if floor is not None and departure < floor * (1 - 1e-12) - 1e-12:
                self._refuse(
                    f"stamp_send on {ch} leaving at {departure}, before {floor}, the "
                    "least its input allows"
                )

    def _lowering(self) -> bool:
        """A promise made since the last request lies below the one told: the
        LP answers no call of its own until a request carries it."""
        if not self.promises:
            return False
        told = self.promised
        return any(t < told.get(ch, -math.inf) for ch, t in self.promises.items())

    def observe(self, event: str, fn) -> None:
        """Call `fn(self)` at each `event`: `START` as the LP enters its run,
        `STEP` at its step loop's idle point (`idle`) before each step it
        takes, `HAND_IN` before its last hand-in, which its owner announces
        (`notify`). Observers run in registration order; one that raises
        raises to the code that reached the event, failing the run."""
        if event not in self.observers:
            raise ValueError(
                f"{self.me}: no lifecycle event {event!r}; there are "
                f"{', '.join(self.observers)}"
            )
        self.observers[event].append(fn)

    def notify(self, event: str) -> None:
        """Run `event`'s observers."""
        for fn in self.observers[event]:
            fn(self)

    def start_run(self) -> None:
        self.in_run = self.started = True
        self.notify(START)

    def end_run(self) -> None:
        self.in_run = False
        with self.lock:  # a frame held for the run's end is ready now
            for w in self.wakes.values():
                w.set()

    # ---- clock owner ----

    def read_clock(self) -> float:
        """The LP clock, or on a thread serving a station job, the time in that job."""
        t = current_job_time()
        return self.now if t is None else t

    def stamp_send(self, ch: str, at: float | None = None) -> tuple[float, int]:
        """Register one message on `ch` as produced now, arriving `at` or, by
        default, after the channel's lookahead; returns its ``(arrival, seq)``.

        Refused while a next-event request is out, as a run-summary reason
        ``clock:stamp_send on <channel> while a next-event request is out``: the
        authority may already have granted other LPs past this LP's clock, so
        the send could only be backdated, or stamped at whichever grant is out
        when, in wall time, the handler that sends runs. Refused too before
        the channel's promise told the authority (`promise`), which other LPs
        may have been granted past: nothing is sent.
        """
        self._require_owner("stamp_send")
        if self.asked:
            why = f"stamp_send on {ch} while a next-event request is out"
            self.refusals.append(f"clock:{why}")
            raise RuntimeError(f"{self.me}: {why}, so no time can be given to it")
        # Each bound reads the departure, the arrival less the lookahead, as
        # `ClockAuthority._register` does: a send may be stamped before it leaves.
        lookahead = self.table.lookahead(ch)
        self._check_send(ch, self.now if at is None else at - lookahead)
        with self.lock:
            seq = self.next_seq[ch]
            self.next_seq[ch] = seq + 1
            arrival = self.now + self.table.lookahead(ch) if at is None else at
            # A float: a numpy one would reach the authority's frame as bytes.
            self.send_log.append((ch, seq, float(arrival)))
            reach = arrival + self._back[ch]
            if reach < self.sent_reach:
                self.sent_reach = reach
        return arrival, seq

    def stamp_unsent(self, ch: str) -> float:
        """The arrival `stamp_send` would give a message on `ch` now, for one
        that carries its stamp and is no clock message: it takes no seq and is
        logged nowhere, so no LP is held for it. Refused where `stamp_send` is."""
        self._require_owner("stamp_unsent")
        if self.asked:
            why = f"stamp_unsent on {ch} while a next-event request is out"
            self.refusals.append(f"clock:{why}")
            raise RuntimeError(f"{self.me}: {why}, so no time can be given to it")
        with self.lock:
            return self.now + self.table.lookahead(ch)

    def offer(self, send) -> None:
        """Queue `send`, a call that sends on this LP's channels, for the clock
        owner, which alone stamps a send: a handler's offer runs once the handler
        is back at its wait point, the clock still at the arrival of the message
        it was given, before the next one is released; any other offer, the
        owner's own included, runs at the owner's next clock call. Outside the
        run nothing is stamped, and `send` runs now, on the caller."""
        if not self.in_run:
            send()
            return
        with self.lock:
            self.offers.append(send)

    def _make_offers(self) -> None:
        """The owner makes every offered send, in order; the caller holds
        `lock`, which each send takes itself."""
        while self.offers:
            send = self.offers.pop(0)
            self.lock.release()
            try:
                send()
            finally:
                self.lock.acquire()

    def advance_to(self, T: float, *later: float) -> None:
        """Price an event: block until granted `T`, releasing what arrives up
        to it. A DP member asks the `later` rounds of its group step, each past
        the one before, in the same call, and returns at the last one."""
        self._require_open("advance_to")
        if self.owed and T < self.owed[-1]:
            self._refuse(f"advance_to({T}) before the owed group round {self.owed[-1]}")
        self.settle()
        if T < self.now:
            raise ValueError(f"{self.me} cannot advance to {T}, it is at {self.now}")
        self._rounds([T, *later])

    def _rounds(self, rounds: list) -> None:
        """TAR through `rounds`, answering one below the ceiling itself. A grant
        short of the last released a message on an offering channel at its
        arrival: the rounds left are asked again. A grant to ``+inf`` asks none
        of the rounds left, which would fall past the run's end; a stop's ends
        the run here as `take_grant`'s does, and an owner that `unwinds` leaves
        with `RunEnded`. Under `stop_fn` a round past the next stop, or more
        than `stop_every` past the clock, is asked to there first, and
        `on_stop` called there, as at a grant that released a message on an
        offering channel."""
        while rounds:
            stop = self._next_stop()
            if self.stop_fn is not None:
                stop = min(stop, self.now + self.stop_every)
            cut = stop < rounds[0]
            t, later = (stop, ()) if cut else (rounds[0], rounds[1:])
            # A member's ceiling stays -inf; a lowered promise goes first.
            granted = self._lowering() or not (
                t < self.ceiling or (t < self.wide and t < self.sent_reach)
            )
            if granted:
                self._grant(*self._ca_call("TAR", t, rounds=later))
            else:
                self._own_step("TAR", t, t)
            if self.now == math.inf:
                if self.stop_ended:
                    self.end_run()
                    if self.unwinds:
                        raise self.RunEnded(
                            f"{self.me}: the +inf grant ended the run at its TAR "
                            f"to {rounds[0]}, from {self.before_inf}"
                        )
                return
            if self.on_stop is not None and ((granted and self.woken) or (cut and self.now >= stop)):
                self.on_stop(self.now)
            rounds = [t for t in rounds if t > self.now]

    def _next_stop(self) -> float:
        """`stop_fn`'s next stop past the clock, ``inf`` without one."""
        if self.stop_fn is None:
            return math.inf
        s = self.stop_fn()
        return s if s > self.now else math.inf

    def advance_group(self, targets, mine: float) -> None:
        """A DP group step: each distinct target is a round every member asks,
        ascending; this one returns at `mine` and owes the later rounds. A
        member asks its rounds up to `mine` in one call. Once a round's grant
        is a stop's ``+inf``, the run's end, it asks and owes none of the rest.

        A prefill engine that promises its finishing outputs (`finish_ch`)
        promises, at this call, none before `mine`, its pull, plus how far
        past it the step's reply, the one `charge` priced it from, puts the
        next one (``compass_finish_after_s``: 0 where one may surface there,
        else its cost backend's least output step); a reply that says
        nothing puts it at the pull.

        A decode member that states idle floors (`idle_floor_owed`) states,
        with its first TAR of a step whose reply says every rank of its
        group idles (``compass_all_idle``) while it owes no send of its own,
        a send floor at its next metrics push (`daemon_at`): no send before
        it unless a message is released to the group."""
        reply = None
        reads = self.finish_ch is not None or self.idle_floor_owed is not None
        if reads and self.in_run:
            import sys

            # `charge`'s own frame holds the reply, which it passes no further:
            # `charge` is in `atom_digest`, so editing it strands every fitted
            # law (#4339 moves its simulated branch into this class).
            caller = sys._getframe(1)
            mine_too = caller.f_globals.get("__name__") == __name__
            charged = mine_too and caller.f_code.co_name == "charge"
            reply = caller.f_locals.get("reply") if charged else None
        if self.finish_ch is not None and self.in_run:
            self.finish_after = getattr(reply, "compass_finish_after_s", 0.0)
            self.promise(self.finish_ch, mine + self.finish_after)
        owed = self.idle_floor_owed
        idle = owed is not None and getattr(reply, "compass_all_idle", False)
        # Its next TAR in this call states it, binding the sends logged after.
        self.step_floor = self.daemon_at if idle and not owed() else None
        rounds = sorted(set(targets))
        asked = [t for t in rounds if t <= mine]
        if self.member is not None and asked:
            self.advance_to(*asked)
        else:
            for t in asked:
                if self.now == math.inf and self.stop_ended:
                    break
                self.advance_to(t)
        self.step_floor = None  # never a later step's
        ended = self.now == math.inf and self.stop_ended
        self.owed = [] if ended else [t for t in rounds if t > mine]

    def settle(self) -> None:
        """Pay the owed rounds: step through those granted ahead, below the
        owed ceiling, and join the rest in one call that reports the steps, or
        with none left report them without waiting. They end the owing step,
        so `idle` counts none. Rounds that released a message, after the
        loop's input pull, set `settled_input`. After a stop's ``+inf`` grant
        none is owed: each would fall past the run's end."""
        if self.now == math.inf and self.stop_ended:
            self.owed = []
        if not self.owed:
            return
        owed, self.owed, calls = self.owed, [], self.calls
        released = self.n_released
        ahead = [t for t in owed if t < self.owed_ceiling]
        self.owed_ceiling = -math.inf
        for t in ahead:
            self._own_step("TAR", t, t)
        rest = owed[len(ahead) :]
        if rest:
            self._rounds(rest)
        else:
            self._ca_send("REPORT", self.now, math.inf)
        self.calls = calls
        self.settled_input = self.n_released != released
        self.paid["rounds"] += len(owed)
        self.paid["ahead"] += len(ahead)
        self.paid["reports"] += not rest

    def next_event(self, t: float, t_daemon: float = float("inf")) -> float:
        """Idle until `t`, the daemon deadline `t_daemon` or the earliest arrival,
        whichever the grant is; returns it.

        A daemon deadline is a housekeeping timer that does not keep the run
        alive: it fires only once essential work reaches it.

        Under `stop_fn` it also stops at each stop before `t`, an essential
        time, and calls `on_stop` there, and after a grant that released a
        message; it returns only where the call it stands for would: at `t`,
        the daemon deadline or a release.

        A KV poll, at `idle` or a socket poll, one `poll_s` on, waits for the
        first poll past every `quiet` instant (`_past_dry_polls`); the caller
        is read from its frame, as `idle` is in `atom_digest`.
        """
        poll = self.now + self.poll_s
        if self.quiet and (t == poll or (t == math.inf and t_daemon == poll)):
            import sys

            polls = idle.__code__, WrappedSocket.poll.__code__, owner_poll.__code__
            if sys._getframe(1).f_code in polls:
                return self._past_dry_polls(t, t_daemon, poll)
        return self._next_stops(t, t_daemon)

    def _past_dry_polls(self, t: float, t_daemon: float, poll: float) -> float:
        """Wait from the KV poll at `poll` to the first poll past every `until`,
        stepped as the loop steps them, each the last plus `poll_s`; then tell
        each `skipped` the last poll the wait passed. Only from a pass that
        followed a quiet poll (`dry_from`): one that took a message may leave
        its idle drain work, which the next poll dispatches."""
        step, tick, n = self.poll_s, poll, self.n_released
        if self.dry_from == self.calls:
            until = min(u(self.now) for u, _ in self.quiet)
            while tick < until:
                tick += step
        G = self._next_stops(
            tick if t == poll else t, tick if t_daemon == poll else t_daemon
        )
        self.dry_from = self.calls if G == tick and n == self.n_released else None
        last, p = None, poll
        while p < tick and p < G < math.inf:
            last, p = p, p + step
        if last is not None:
            for _, skipped in self.quiet:
                skipped(last)
        return G

    def _next_stops(self, t: float, t_daemon: float) -> float:
        """`next_event` with no poll passed."""
        if self.stop_fn is None:
            return self._next_event(t, t_daemon)
        while True:
            stop = self._next_stop()
            n = self.n_released
            G = self._next_event(min(t, stop), t_daemon)
            if G == math.inf:
                return G
            released = self.n_released != n
            if self.on_stop is not None and (released or G >= stop) and self.now < math.inf:
                self.on_stop(self.now)
            if released or G < stop or stop >= t:
                return G

    def _next_event(self, t: float, t_daemon: float) -> float:
        """`next_event` with no stop."""
        self._require_open("next_event")
        if self.settled_input and self.calls == self._idle_calls:
            # The loop's idle point after a settle took in a message its pull
            # missed: its group's round at its clock, which every member then
            # passes and it pulls the message. At no target its peers' idle
            # rounds, the message released, would find the run finished.
            t = min(t, self.now)
        # A message on a quiet channel is read at the next look, not at its
        # arrival, unless nothing else would wake the LP (the authority's rule).
        quiet = getattr(self.table, "quiet", lambda ch: False)
        first = min((a for a, ch, _ in self.ahead if not quiet(ch)), default=math.inf)
        if first == math.inf and min(t, t_daemon) == math.inf and self.ahead:
            first = self.ahead[0][0]
        own = min(t, t_daemon, first)
        # A daemon deadline is granted only at or below some essential time;
        # a lowered promise goes first.
        if (
            self.now <= own < self.ceiling
            and (t < math.inf or self.ahead)
            and not self._lowering()
        ):
            self._own_step("NER", t, own)
            return own
        if (
            self.horizon is not None
            and self.member is None
            and len(self.steps) < self.QUIET_STEPS
        ):
            # Only from a grant that carried the horizon: the authority hands
            # it to an LP whose NER it replays past the ceiling (a quiet stage
            # under COMPASS_PP_QUIET, an engine LP under COMPASS_NER_WIDE).
            # Past the cycle term only while no send since the call can
            # provoke an earlier reaction; a daemon deadline at or below the
            # horizon the grant carried; at most `QUIET_STEPS` steps a call.
            reach = max(self.ceiling, min(self.wide, self.sent_reach))
            if self.now <= own < reach and (
                t < math.inf or self.ahead or own <= self.horizon
            ):
                self._own_step("NER", t, own)
                return own
        self.ask_next_event(t, t_daemon, self.asks_ahead)
        return self.take_grant()

    def ask_next_event(
        self, t: float, t_daemon: float = float("inf"), ahead: bool = False
    ) -> None:
        """Send `next_event`'s request; `take_grant` waits for its grant. The LP
        clock stands still between the two. `ahead` asks for every message
        below the grant's ceiling with it."""
        self._require_open("next_event")
        if self.owed:
            self._refuse(f"next_event while owing group rounds {self.owed}")
        if self.ahead:
            self._refuse(f"next_event with messages sent ahead unreached: {self.ahead}")
        self._ca_send("NER", t, t_daemon, ahead)
        self.asked = True

    def park(self) -> None:
        """A DP member's last clock call before it dispatches a forward: wait,
        standing in its peers' rounds with no target, until every member has
        parked; then walk the messages released to it meanwhile, each at its
        arrival, and leave at the group's clock, the latest member's. A message
        on an offering channel is walked at its grant, and the member parks
        again."""
        self._require_open("park")
        if self.owed:
            self._refuse(f"park while owing group rounds {self.owed}")
        self.woken = True
        while self.woken and self.now < math.inf:
            self.parking = False
            self._ca_send("PARK", math.inf, math.inf)
            self.asked = True
            self.take_grant()

    def take_grant(self) -> float:
        """Wait for the grant of the request `ask_next_event` sent; returns it.
        A refusal answers that request too, and ends the run here: an owner that
        took it as still out would wait for ever."""
        try:
            G, released, *ended = self.conn.recv()
        except Exception as e:
            self.end_run()
            self._lost = e
            raise
        finally:
            self.asked = False
        self._grant(G, released)
        if ended and self.client_run_ended is not None:
            self.client_run_ended(*ended)
        if G == float("inf"):
            self.end_run()
        return G

    def close(self) -> None:
        """The owner leaves its loop; refused before the ``+inf`` grant."""
        if self.now != float("inf"):
            raise RuntimeError(
                f"{self.me} left its loop at {self.now}, before the +inf grant "
                "finished the run"
            )

    def fail(self, error: BaseException) -> None:
        """Tell the clock the error this process is about to end on, which every
        other LP's `ClockAbort` then carries. It takes no reply, so it may follow
        a request still out; the first end of a run stands. The text is cut well
        inside a frame, and a lone surrogate escaped, which not every peer reads."""
        import traceback  # here, not at the top: it would move `atom_digest`

        text = "".join(traceback.format_exception_only(error)).strip()[:20_000]
        with contextlib.suppress(OSError):  # the clock may be gone already
            self.conn.send(
                ("FAILED", text.encode("utf-8", "backslashreplace").decode())
            )

    def _require_owner(self, what: str) -> None:
        me = threading.current_thread()
        if me is not self.owner:
            self.refusals.append(f"clock:{what} from {me.name}")
            raise RuntimeError(
                f"{what} from thread {me.name!r}: only the clock "
                f"owner {self.owner.name!r} of {self.me} moves its clock or sends"
            )

    def _refuse(self, why: str) -> None:
        self.refusals.append(f"clock:{why}")
        raise RuntimeError(f"{self.me}: {why}")

    def _require_open(self, what: str) -> None:
        self._require_owner(what)
        if self._lost is not None:  # a caller may have swallowed it
            raise self._lost
        if self.now == float("inf"):
            ended = self.RunEnded if self.stop_ended else RuntimeError
            raise ended(f"{what} from {self.me} after the +inf grant")

    def _ca_call(self, kind: str, t: float, t_daemon: float = float("inf"), rounds=()):
        if self.parking:
            self._refuse(
                f"{kind}({t}) between the DP state sync and the forward dispatch; "
                "a member's park is its last clock call there"
            )
        try:
            self._ca_send(kind, t, t_daemon, rounds=rounds)
            return self.conn.recv()
        except Exception as e:  # ends the run, as in `take_grant`
            self.end_run()
            self._lost = e
            raise

    def _ca_send(
        self, kind: str, t: float, t_daemon: float, ahead: bool = False, rounds=()
    ) -> None:
        with self.lock:
            self._make_offers()
            log, self.send_log = self.send_log, []
            self.sent_reach = math.inf
        steps, self.steps = self.steps, []
        self.calls += 1
        # Each standing channel's bound, with every clock call (D3.9).
        # Its own name: `t` is the target this request asks. The promise is
        # the least of its open writes' least ends and its clock plus the
        # least notice, never below its clock (D3.8 decision 2): a write not
        # open yet arrives at or past the clock, so the promise never falls.
        for ch, fn in self.standing_fns.items():
            least, lookahead = self.table.opened_by(ch)[1], self.table.lookahead(ch)
            # Its clock as a send's departure reads it back (`stamp_send`).
            clock = (self.now + lookahead) - lookahead
            bound = max(clock, min(fn(), self.now + least))
            if bound != self.promises.get(ch, self.promised.get(ch)):
                self.promise(ch, bound)
        # The promises made since bind the sends logged after this request.
        promises, self.promises = self.promises, {}
        self.promised.update(promises)
        for ch in promises:  # what it opened before is covered now
            if ch in self.opened_since:
                self.opened_since[ch] = math.inf
        # The send floor stated with a TAR or NER (`floor_fn`), past promises.
        floor = None
        if self.floor_fn is not None and kind in ("TAR", "NER"):
            floor = self.floor_fn()
        elif kind == "TAR":  # a decode member's idle floor rides one TAR
            floor, self.step_floor = self.step_floor, None
        floored = floor is not None
        # Each floor group's floor, with a TAR or NER (D3.9).
        floors = []
        if kind in ("TAR", "NER") and self.group_floor_fns:
            for group, fn in self.group_floor_fns.items():
                value = fn()
                if value is not None:
                    floors.append((group, float(value)))
            self.group_floors = dict(floors)
        # Every time a float, as `stamp_send` logs them.
        more = rounds or promises or floored or floors
        extra = (steps, bool(ahead)) if steps or ahead or more else ()
        if more:
            extra += ([float(r) for r in rounds],)
        if promises or floored or floors:
            extra += ([(ch, float(p)) for ch, p in promises.items()],)
        if floored or floors:
            extra += (float(floor) if floored else None,)
        if floors:
            extra += (floors,)
        self.conn.send((kind, float(t), log, float(t_daemon), *extra))

    def _own_step(self, kind: str, t: float, G: float) -> None:
        """Answer a call below the ceiling, as the authority would: walk the
        messages sent ahead up to `G`, and keep the step for the next call. A
        send offered in the walk, at an arrival up to `G`, counts before it."""
        with self.lock:
            self._make_offers()
        self.calls += 1
        walk = {}
        ahead = self.ahead
        if ahead and ahead[0][0] <= G:  # else the step reaches none of them
            cut = next((k for k, m in enumerate(ahead) if m[0] > G), len(ahead))
            for a, ch, seq in ahead[:cut]:
                walk.setdefault(ch, []).append((seq, a))
            del ahead[:cut]
        self._step_through(G, walk)
        with self.lock:
            sent = len(self.send_log)
        self.steps.append((kind, float(t), float(G), sent))

    def _grant(self, G: float, released: dict) -> None:
        """Take a grant: walk what it releases up to `G` and every message sent
        ahead before it, and keep its ceiling and the messages it sends ahead."""
        ceiling = getattr(released, "ceiling", None)
        below = -math.inf if ceiling is None else ceiling
        if G == math.inf:
            self.stop_ended = bool(getattr(released, "stopped", False))
        offering = self.table.offering
        self.woken = any(msgs and offering(ch) for ch, msgs in released.items())
        if self.member is None:
            self.ceiling = below
            wide = getattr(released, "wide", None)
            self.wide = -math.inf if wide is None or not self.may_widen else wide
            # Carried only to an LP whose NER the authority replays past the
            # ceiling; never taken with an offering channel in.
            horizon = getattr(released, "horizon", None)
            self.horizon = horizon if self.may_widen else None
        else:  # a member answers none of its own calls, only its owed rounds
            self.owed_ceiling = below
        if ceiling is None and not self.ahead:
            self._step_through(G, released)
            return
        if any(a > G for a, _, _ in self.ahead):
            self._refuse(f"a grant to {G} short of messages sent ahead: {self.ahead}")
        walk = {
            ch: [(s, a) for s, a in msgs if a <= G] for ch, msgs in released.items()
        }
        for a, ch, seq in self.ahead:
            walk.setdefault(ch, []).append((seq, a))
        self.ahead = sorted(
            (a, ch, s) for ch, msgs in released.items() for s, a in msgs if a > G
        )
        self.asks_ahead |= ceiling is not None and self.member is None
        self._step_through(G, walk)

    def _step_through(self, G: float, released: dict) -> None:
        order = sorted((a, ch, seq) for ch, msgs in released.items() for seq, a in msgs)
        with self.lock:
            for a, ch, seq in order:
                self.now = max(self.now, a)
                if seq not in self.released[ch]:
                    self.released[ch].add(seq)
                    self.n_released += 1
                    if self.on_trigger is not None and ch in self.trigger_chs:
                        self.on_trigger(ch, seq)
                    for standing in self._opening.get(ch, ()):
                        since = self.opened_since[standing]
                        self.opened_since[standing] = min(since, a)
                    for group in self._group_triggers.get(ch, ()):
                        self.group_floors.pop(group, None)
                    if ch in self._input_arrivals:
                        self._input_arrivals[ch].append(a)
                    if ch in self.release_hooks:
                        self.release_hooks[ch](ch, seq)
                    if seq not in self.arrived[ch]:
                        self.unread[ch].add(seq)
                    if seq not in self.handled[ch]:
                        self.unhandled[ch] += 1
                    if ch in self.closed:  # zmq drops a message to a closed socket
                        self.unread[ch].discard(seq)
                        self.count_done_locked(ch, seq)
                self.unreleased.pop((ch, seq), None)
                for w in self.wakes.values():
                    if w.channels is None or ch in w.channels:
                        w.set()
                if self.table.recv_mode(ch) is ReceiveMode.INLINE:
                    continue
                reported = False
                while seq not in self.handled[ch]:
                    if not self.cv.wait(self.diag_s) and not reported:
                        logger.warning(
                            "%s: released %s seq %d (arrival %s) is not handled after "
                            "%s wall seconds; still waiting",
                            self.me,
                            ch,
                            seq,
                            a,
                            self.diag_s,
                        )
                        reported = True
                        self.diagnostics += 1
                self._make_offers()  # stamped at `a`, before the next release
            if G == math.inf:
                # Before `now`: another thread reads both once it sees +inf.
                self.before_inf, self.inf_wall = self.now, time.monotonic()
            self.now = G
            order, unreleased = self.unreleased_order, self.unreleased
            while order and order[0][1:] not in unreleased:
                self._heappop(order)
            if order and order[0][0] < G and G == math.inf and self.stop_ended:
                # cut off by a stop, not late (`cut_off`)
                late = sorted((a, ch, s) for (ch, s), a in unreleased.items() if a < G)
                self.cut_off += [(ch, s, a) for a, ch, s in late]
                for _, ch, s in late:
                    del unreleased[ch, s]
            elif order and order[0][0] < G:
                self._straggler(*order[0])

    def _straggler(self, arrival: float, ch: str, seq: int) -> None:
        raise Straggler(
            f"{ch} seq {seq} arrives at {arrival} but {self.me} has released up to "
            f"{self.now} without it (lookahead {self.table.lookahead(ch)})"
        )

    def receive(self, ch: str, seq: int) -> None:
        """The owner's inline receive of a message no socket carries: idle
        until (`ch`, `seq`) is released, then count it taken."""
        while seq not in self.released[ch]:
            self.next_event(math.inf)
        with self.lock:
            self.arrived[ch].add(seq)
            self.unread[ch].discard(seq)
            self.count_done_locked(ch, seq)
            self.took_inline = True

    def inline_pending(self) -> bool:
        """Is there a released inline message not yet taken?"""
        with self.lock:
            return any(self.unhandled[ch] for ch in self.inline)

    # ---- receive side ----

    def check_arrival(self, ch: str, arrival: float, seq: int) -> None:
        """Called once per stamped frame read; frames may arrive in any order.
        One read unreleased after a stop's ``+inf`` grant is a send the stop cut
        off (`cut_off`), never handed over; else, past the clock, a straggler."""
        with self.lock:
            if seq in self.arrived[ch]:
                raise RuntimeError(f"{ch} seq {seq} arrived twice")
            self.arrived[ch].add(seq)
            self.unread[ch].discard(seq)
            if seq not in self.released[ch]:
                if self.now == math.inf and self.stop_ended:
                    self.cut_off.append((ch, seq, arrival))
                    return
                self.unreleased[ch, seq] = arrival
                self._heappush(self.unreleased_order, (arrival, ch, seq))
                if arrival < self.now:
                    self._straggler(arrival, ch, seq)

    def my_wakeup(self, channels=None) -> _Wakeup:
        """This thread's event, set whenever a message on one of `channels` is
        released, or any message while `channels` is None. No release sets the
        clock owner's: the owner makes every release itself, so none comes while
        it waits, as it waits before the run for the engines' first frames."""
        with self.lock:
            me = threading.current_thread()
            if me not in self.wakes:
                self.wakes[me] = _Wakeup()
            if me is self.owner:
                channels = ()
            self.wakes[me].channels = None if channels is None else frozenset(channels)
            return self.wakes[me]

    def is_released(self, ch: str, seq: int) -> bool:
        """Caller holds `lock`."""
        return seq in self.released[ch]

    def holds_unstamped(self) -> bool:
        """Caller holds `lock`. In the run, a frame sent outside it, a sender's
        shutdown, waits until no frame a thread channel brought is unhandled:
        the grant that ends the run releases any still held back. A frame is
        handled only once read and released, so such a frame is read ahead of
        its release (`unreleased`), or one of its channel's `unhandled` that is
        not `unread`."""
        return self.in_run and (
            any(self.unhandled[ch] > len(self.unread[ch]) for ch in self.threaded)
            or any(ch in self.threaded for ch, _ in self.unreleased)
        )

    def handed_over(self, ch: str, seq: int) -> None:
        with self.lock:
            self.taken_by[threading.current_thread()] = (ch, seq)
            # The owner waits at this frame's arrival until it is handled.
            arrival = self.now
        if self.loop is not None:
            self.loop.job_begin(arrival)

    def back_at_wait_point(self) -> None:
        if self.loop is not None:
            self.loop.job_end()
        with self.lock:
            taken = self.taken_by.pop(threading.current_thread(), None)
            if taken is not None:
                self.count_done_locked(*taken)

    def count_done_locked(self, ch: str, seq: int) -> None:
        """Caller holds `lock`."""
        if seq in self.released[ch] and seq not in self.handled[ch]:
            self.unhandled[ch] -= 1
        self.handled[ch].add(seq)
        self.cv.notify_all()


class UnsentRelayItem(Exception):
    """The output thread took a stamped item off a `RelayQueue` and never sent it."""


def _subscription(frame) -> bool:
    """Whether `frame` is a zmq (un)subscription."""
    return bytes(memoryview(frame)[:1]) in (b"\x00", b"\x01")


class WrappedSocket:
    """One end of a channel's zmq socket, with the ``(channel, arrival, seq)`` header.

    The header is its own frame: first, or after the identity frame on a ROUTER.
    An XSUB's subscription frame follows it, as zmq reads one in any frame;
    the one an XPUB makes itself, as its last subscriber leaves, has none.
    A message read, every frame but the header, is held back until the runtime
    releases it, then handed over in ``(arrival, seq)`` order; one sent outside
    the run passes straight through, in the run only once
    `LPRuntime.holds_unstamped` lets it.
    A socket several LPs share carries each of `more`'s channels too: each message
    read stays on its sender's channel, and a ROUTER sends on the channel its
    peer's identity named in a message it read. An XPUB several LPs subscribe to
    needs ``XPUB_VERBOSE``, which hands up each subscription with its header.
    """

    def __init__(self, rt: LPRuntime, raw: zmq.Socket, ch: str, *more: str) -> None:
        self.rt, self.raw, self.ch, self.into = rt, raw, ch, (ch, *more)
        self.outs = tuple(c for c in self.into if rt.table.channel(c).source == rt.me)
        self.routes: dict[bytes, str] = {}  # a ROUTER's peer identity -> its channel
        # An XPUB's LPs: True once their subscription is read, False once they left.
        self.subs: dict = {}
        self.relay: RelayQueue | None = None
        self.buf: list[tuple] = []  # (ch, arrival, seq, frames) read, not taken
        self.sndmore: list[bytes] = []  # a message's frames before its last send

    def _header_at(self) -> int:
        return 1 if self.raw.type == zmq.ROUTER else 0

    def send(self, data, flags: int = 0, *, at: float | None = None, **kw):
        """pyzmq's `send`. A frame sent with `SNDMORE` is copied and held until
        the send that ends its message, so the message goes out with one
        header; the caller may reuse its buffer at once, and its tracker, under
        `track=True`, is done."""
        if flags & zmq.SNDMORE:
            self.sndmore.append(bytes(data))
            return zmq.MessageTracker() if kw.get("track") else None
        if flags:  # a send without flags reaches the raw socket as it always did
            kw["flags"] = flags
        return self.send_multipart([data], at=at, **kw)

    def send_multipart(self, frames: list, *, at: float | None = None, **kw):
        """Send the frames held by `send` and `frames` as one message, stamped
        as arriving at `at`, by default after the channel's lookahead
        (`LPRuntime.stamp_send`); a relay's stamp is the one its queue took.
        Returns pyzmq's tracker or None. An XPUB several LPs subscribe to stamps
        a send once per channel out, and each subscriber reads its own channel's
        stamp. It sends to no LP whose XSUB closed while another stays. In the
        run an XPUB refuses a publish until every LP it sends to has subscribed:
        zmq would drop the message to one not subscribed, which then waits on
        its stamp forever."""
        frames = [*self.sndmore, *frames]
        self.sndmore.clear()  # in place: a shadow holds the same list
        chs = self._out(frames)
        if (
            self.raw.type == zmq.XSUB
            and _subscription(frames[0])
            and bytes(frames[0]) != b"\x01"
        ):
            raise ValueError(
                f"{chs[0]}: an unsubscription or a subscription with a topic; a "
                "message here starts with its header, which only the empty topic "
                "matches, and an XPUB with other subscribers never reads an "
                "unsubscription whole"
            )
        if not self.rt.in_run:  # arrival None
            stamps = [(c, None, None) for c in chs]
        elif (
            self.raw.type == zmq.XSUB
            and _subscription(frames[0])
            and (gone := [c for c in self.into if c in self.rt.closed])
        ):
            raise RuntimeError(
                f"{', '.join(gone)}: a subscription in the run after its XSUB "
                "closed; every message released there counts as handled unread"
            )
        elif self.raw.type == zmq.XPUB and (
            unsub := [
                c for c in chs if not self.subs.get(self.rt.table.channel(c).target)
            ]
        ):
            raise RuntimeError(
                f"{', '.join(unsub)}: a publish in the run, not subscribed"
            )
        elif self.relay is not None:  # and the channel it stamped the item on
            stamp = self.relay.take_stamp()
            stamps = [(getattr(self.relay, "taken_ch", self.ch), *stamp)]
        else:
            stamps = [(c, *self.rt.stamp_send(c, at)) for c in chs]
        return self._put(stamps[0] if len(stamps) == 1 else tuple(stamps), frames, **kw)

    def _put(self, hdr: tuple, frames: list, **kw):
        k = self._header_at()
        return self.raw.send_multipart(
            [*frames[:k], pickle.dumps(hdr), *frames[k:]], **kw
        )

    def send_on(
        self, ch: str, frames: list, at: float | None = None, *, stamped: bool = True
    ) -> tuple:
        """Send `frames` as one message on channel `ch`, arriving at `at`, by
        default after the channel's lookahead, or unstamped; returns its
        ``(arrival, seq)``."""
        stamp = self.rt.stamp_send(ch, at) if stamped else (None, None)
        self._put((ch, *stamp), frames)
        return stamp

    def close(self, linger: int | None = None) -> None:
        """pyzmq's `close`. An XSUB in the run first sends its header alone: zmq
        tells an XPUB nothing while another LP stays subscribed, and the XPUB
        hands nothing up. Unstamped, since the XPUB never releases it: a stamped
        one would stay unhandled on the XPUB's clock. Its channels into its LP
        close with it, as zmq drops what they bring: a message released there
        and not taken counts as handled now, and one the XPUB stamped there
        before it read the leave once released; one already read here leaves
        `buf`. Closing again does nothing."""
        if self.raw.type == zmq.XSUB and self.rt.in_run and not self.raw.closed:
            self.raw.send(pickle.dumps((*self._out([]), None, None)))
            rt = self.rt
            with rt.lock:
                taken = set(rt.taken_by.values())  # counted at its thread's wait point
                for c in (c for c in self.into if c in rt.released):
                    rt.closed.add(c)
                    for seq in rt.released[c] - rt.handled[c]:
                        if (c, seq) not in taken:
                            rt.unread[c].discard(seq)
                            rt.count_done_locked(c, seq)
                # In place: a shadow holds the same list.
                self.buf[:] = [f for f in self.buf if f[0] not in rt.closed]
        getattr(self, "aio", self.raw).close(linger)  # asyncio's, not its shadow

    def _out(self, frames: list) -> tuple[str, ...]:
        if len(self.outs) <= 1:
            return self.outs or (self.ch,)
        if self.raw.type == zmq.XPUB:  # not to an LP that left, unless all did: refused
            channel = self.rt.table.channel
            stay = [
                c for c in self.outs if self.subs.get(channel(c).target) is not False
            ]
            return tuple(stay) or self.outs
        if self.raw.type == zmq.ROUTER and bytes(frames[0]) in self.routes:
            return (self.routes[bytes(frames[0])],)
        raise RuntimeError(
            f"{self.rt.me}: no one channel of {', '.join(self.outs)} for this send; "
            "only a ROUTER picks one, by the identity of a peer it has read"
        )

    def _read_message(self) -> tuple | None:
        """The next message here: its header's stamp and its other frames; None
        for an XSUB's header alone, sent as it closes."""
        frames = self.raw.recv_multipart(zmq.NOBLOCK, copy=False)
        if self.raw.type == zmq.XPUB and _subscription(frames[0]):
            if memoryview(frames[0])[:1] == b"\x00":  # its last subscriber left
                self.subs.clear()
            return self.ch, None, None, frames  # the XPUB's own
        hdr = pickle.loads(frames.pop(self._header_at()).bytes)
        if isinstance(hdr[0], tuple):  # an XPUB's, one stamp per subscriber
            mine = [h for h in hdr if h[0] in self.into]
            if not mine:
                chs = ", ".join(h[0] for h in hdr)
                raise RuntimeError(f"{self.rt.me}: a publish on {chs}, none into it")
            hdr = mine[0]
        ch, arrival, seq = hdr
        if self.raw.type == zmq.XPUB and not frames:  # its LP left
            self.subs[self.rt.table.channel(ch).source] = False
            return None
        if self.raw.type == zmq.XPUB and _subscription(frames[0]):  # an XSUB's
            self.subs[self.rt.table.channel(ch).source] = True
        if self.raw.type == zmq.ROUTER and ch in self.outs:
            self.routes[bytes(frames[0])] = ch
        return ch, arrival, seq, frames

    def pull(self) -> None:
        """Read every message already here, without blocking; check and buffer
        each. The socket's events say when it is empty, so no read fails with
        `zmq.Again`."""
        while self.raw.get(zmq.EVENTS) & zmq.POLLIN:
            if (message := self._read_message()) is None:
                continue
            ch, arrival, seq, frames = message
            if arrival is not None:
                self.rt.check_arrival(ch, arrival, seq)
            self.buf.append((ch, arrival, seq, frames))
            self.buf.sort(key=lambda f: (-math.inf, 0) if f[1] is None else f[1:3])

    def _first_ready(self) -> int | None:
        with self.rt.lock:
            held = any(f[1] is None for f in self.buf) and self.rt.holds_unstamped()
            for k, (ch, arrival, seq, _) in enumerate(self.buf):
                if (arrival is None and not held) or (
                    arrival is not None and self.rt.is_released(ch, seq)
                ):
                    return k
        return None

    def ready(self) -> bool:
        return self._first_ready() is not None

    def _take(self, copy: bool):
        ch, arrival, seq, frames = self.buf.pop(self._first_ready())
        return ch, arrival, seq, [f.bytes for f in frames] if copy else frames

    @staticmethod
    def _single(frames: list):
        if len(frames) != 1:
            raise RuntimeError(
                f"recv of a {len(frames)}-frame message; read it with recv_multipart"
            )
        return frames[0]

    def recv(self, copy: bool = True):
        """`recv_multipart` of a one-frame message: that frame."""
        return self._single(self.recv_multipart(copy=copy))

    def recv_multipart(self, *, copy: bool = True) -> list:
        """A receiving thread's wait point, or the clock owner's on an inline
        channel: the next message's frames, header removed. A connect
        handshake's, sent outside the run, is read the same way."""
        if self.rt.table.recv_mode(self.ch) is ReceiveMode.INLINE:
            return self._recv_inline(copy)
        if not self.ready():  # nothing to take: the poller is the wait point
            WrappedPoller(self.rt, [self]).poll()
        ch, arrival, seq, frames = self._take(copy)
        if arrival is not None:
            self.rt.handed_over(ch, seq)
        return frames

    # ---- inline receive: the clock owner takes released frames itself ----

    def settle(self) -> None:
        """Block until every frame released on this channel has physically arrived."""
        while True:
            self.pull()
            with self.rt.lock:
                # A channel this LP sends on brings it only a handshake, never released.
                if not any(self.rt.unread.get(c) for c in self.into):
                    return
            self.raw.poll()

    def _pop_released(self) -> list[tuple]:
        """The messages of `buf` released, and each sent outside the run, taken
        off it. Caller holds `rt.lock`."""
        out, kept = [], []
        for f in self.buf:
            free = f[1] is None or self.rt.is_released(f[0], f[2])
            (out if free else kept).append(f)
        self.buf[:] = kept
        return out

    def take_released(self) -> list[tuple]:
        """The clock owner's take on inline channels: every message released so
        far, first waiting for any still on the wire, each as ``(channel,
        arrival, frames)``. One sent outside the run comes first, its arrival
        None; the others in ``(arrival, channel, seq)`` order, handled now."""
        self.settle()
        with self.rt.lock:
            due = self._pop_released()
            for ch, arrival, seq, _ in due:
                if arrival is not None:
                    self.rt.count_done_locked(ch, seq)
        due.sort(key=lambda f: () if f[1] is None else (f[1], f[0], f[2]))
        return [(ch, a, [f.bytes for f in frames]) for ch, a, _, frames in due]

    def hand_over(self, fn) -> None:
        """A receiving thread's take, for a poll loop that is not
        `WrappedPoller`: ``fn(channel, arrival, frames)`` for each message here
        and released, in ``(arrival, seq)`` order. The owner waits at the
        arrival until `fn` returns. One sent outside the run goes straight
        through, its arrival None."""
        self.pull()
        with self.rt.lock:
            due = self._pop_released()
        for ch, arrival, seq, frames in due:
            if arrival is not None:
                self.rt.handed_over(ch, seq)
            try:
                fn(ch, arrival, [f.bytes for f in frames])
            finally:
                if arrival is not None:
                    self.rt.back_at_wait_point()

    def _recv_inline(self, copy: bool):
        while not self.poll():
            pass
        return self._take_inline(copy)

    def _take_inline(self, copy: bool):
        ch, arrival, seq, frames = self._take(copy)
        if arrival is not None:
            with self.rt.lock:
                self.rt.count_done_locked(ch, seq)
                self.rt.took_inline = True
        return frames

    def poll(self, timeout: int | None = None) -> bool:
        """A poll is an idle point until an arrival or its bound, as
        `_poll_deadlines` sets it. Zero never idles.

        Outside the run there is no clock to ask: it waits on the socket itself.
        """
        self.settle()
        if not self.ready() and timeout != 0:
            if not self.rt.in_run:
                self.raw.poll(timeout)
            else:
                self.rt.next_event(
                    *_poll_deadlines(self.rt, _poll_bound(self.rt, timeout))
                )
            self.settle()
        return self.ready()


class WrappedPoller:
    """`zmq.Poller` for a receiving thread: the wait point where a frame counts as done.

    Channel sockets count as readable only with a released frame; any other socket
    registered (a shutdown signal) counts once `zmq_poll` has reported it.
    """

    def __init__(self, rt: LPRuntime, socks=()) -> None:
        self.rt, self.socks = rt, list(socks)

    def register(self, sock, flags: int = zmq.POLLIN) -> None:
        self.socks.append(sock)

    def poll(self) -> list[tuple]:
        wrapped = [s for s in self.socks if isinstance(s, WrappedSocket)]
        wake = self.rt.my_wakeup([ch for s in wrapped for ch in s.into])
        waits = [(getattr(s, "raw", s), zmq.POLLIN) for s in self.socks]
        polled, back = [], True
        while True:
            wake.clear()
            try:
                for s in wrapped:
                    s.pull()
            finally:
                if back:
                    # The frame taken before counts as handled only now, with
                    # the wakeup cleared and the sockets read, so the owner it
                    # lets go finds this thread about to block rather than
                    # holding the GIL; and also when a read raises, as a
                    # straggler's does, so the owner's drain fails the run.
                    self.rt.back_at_wait_point()
                    back = False
            ready = [
                s
                for s in self.socks
                if (
                    s.ready()
                    if isinstance(s, WrappedSocket)
                    else getattr(s, "raw", s) in polled
                )
            ]
            if ready:
                return [(s, zmq.POLLIN) for s in ready]
            polled = [p for p, _ in zmq.zmq_poll([*waits, (wake.fd, zmq.POLLIN)])]


def _poll_bound(rt: LPRuntime, timeout: int | None) -> float:
    """The LP clock time a poll of `timeout` milliseconds ends at; +inf for none."""
    return math.inf if timeout is None else rt.now + timeout / 1000.0


def _poll_deadlines(rt: LPRuntime, bound: float) -> tuple[float, float]:
    """`next_event`'s deadlines for a poll until `bound`: an essential one while
    the owner holds work, else a daemon one, which paces the loop without
    keeping the run alive."""
    if bound == math.inf:
        return math.inf, math.inf
    return (bound if rt.holds_work() else math.inf), bound


def owner_poll(rt: LPRuntime, socks, timeout: int | None) -> list:
    """The clock owner's poll over channel sockets: idle points until one has a
    released frame or `timeout` milliseconds pass on the LP clock; the sockets
    ready then, or none once the run is over, when no socket is read."""
    bound = _poll_bound(rt, timeout)
    while True:
        for s in socks:
            s.settle()
        ready = [s for s in socks if s.ready()]
        if ready or rt.now >= bound:
            return ready
        rt.next_event(*_poll_deadlines(rt, bound))
        if rt.now == math.inf:
            return []


class AsyncWrappedSocket(WrappedSocket):
    """A `WrappedSocket` over a `zmq.asyncio` socket, read on the clock owner's
    event loop: an inline channel, whose released frames the owner takes itself.

    Frames go through pyzmq's sync shadow of the socket. A send is made at once
    and returns a done future; a read returns a future of the next released
    frame, the loop idling on the LP clock until then. A blocking read while
    another is pending, one cancelled but not yet ended included, is refused;
    pyzmq would queue it. A send before the run waits for a peer to connect; from
    the run's start on, after its end too, one with no peer raises `zmq.Again`.
    """

    def __init__(self, rt: LPRuntime, aio, ch: str, *more: str) -> None:
        super().__init__(rt, zmq.Socket.shadow(aio), ch, *more)
        self.aio, self.wake = aio, _Wakeup()
        self.reading = None  # the last blocking read's future
        self.wake.channels = frozenset(self.into)
        with rt.lock:
            rt.wakes[self] = self.wake

    def close(self, linger: int | None = None) -> None:
        """`WrappedSocket.close`, and its wakeup's eventfd closed: taken out of
        `rt.wakes` first, under the lock a release sets them under, so no
        release writes to a closed fd. In a running loop the eventfd closes in
        the next iteration, after pyzmq has unwatched its number for a pending
        read: closed sooner, a new descriptor could take the number and lose
        its own watch. Closing again does nothing."""
        import asyncio  # here, not at the top: an import there would move `atom_digest`

        with self.rt.lock:
            mine = self.rt.wakes.pop(self, None) is not None
        super().close(linger)
        if mine:
            try:
                asyncio.get_running_loop().call_soon(os.close, self.wake.fd)
            except RuntimeError:  # no running loop
                os.close(self.wake.fd)

    def send(self, data, flags: int = 0, *, at: float | None = None, **kw):
        sent = WrappedSocket.send(self, data, flags, at=at, **kw)
        return self._done(sent) if flags & zmq.SNDMORE else sent

    def send_multipart(self, frames: list, *, at: float | None = None, **kw):
        if self.rt.started:  # the peer died: waiting would block the event loop
            kw["flags"] = kw.get("flags", 0) | zmq.NOBLOCK
        return self._done(WrappedSocket.send_multipart(self, frames, at=at, **kw))

    @staticmethod
    def _done(result):
        import asyncio  # here, not at the top: an import there would move `atom_digest`

        done = asyncio.get_running_loop().create_future()
        done.set_result(result)
        return done

    def recv(self, flags: int = 0, copy: bool = True, track: bool = False):
        return self._read(flags, copy, self._single)

    def recv_multipart(self, flags: int = 0, copy: bool = True, track: bool = False):
        return self._read(flags, copy, list)

    def _read(self, flags: int, copy: bool, shape):
        import asyncio

        if self.rt.table.recv_mode(self.ch) is not ReceiveMode.INLINE:
            # The owner would wait in its release for a read only it can make.
            raise RuntimeError(
                f"{self.ch} is read on a thread; the owner's event loop reads "
                "only inline channels"
            )
        if not flags & zmq.NOBLOCK:
            if self.reading is not None and not self.reading.done():
                raise RuntimeError(f"{self.ch}: a read while another is pending")
            self.reading = asyncio.ensure_future(self._next(copy, shape))
            return self.reading
        got = asyncio.get_running_loop().create_future()
        self.settle()
        if self.ready():
            got.set_result(shape(self._take_inline(copy)))
        else:
            got.set_exception(zmq.Again())
        return got

    async def _next(self, copy: bool, shape):
        await AsyncWrappedPoller(self.rt, [self]).poll()
        return shape(self._take_inline(copy))


class AsyncWrappedPoller(WrappedPoller):
    """`zmq.asyncio.Poller` for the clock owner's event loop: a channel socket is
    readable only with a released frame, any other socket once pyzmq's poller
    has reported it. The loop idles on the LP clock meanwhile, so a timeout
    runs out in LP time."""

    async def poll(self, timeout: int | None = None) -> list[tuple]:
        import asyncio

        import zmq.asyncio

        loop = asyncio.get_running_loop()
        end = None if timeout is None or timeout < 0 else loop.time() + timeout / 1e3
        wrapped = [s for s in self.socks if isinstance(s, AsyncWrappedSocket)]
        waits = [getattr(s, "aio", s) for s in self.socks]
        polled = []
        while True:
            for s in wrapped:
                s.wake.clear()
                s.settle()  # an earlier frame still in flight is handed over first
            ready = [
                s
                for s, w in zip(self.socks, waits)
                if (s.ready() if s in wrapped else w in polled)
            ]
            if ready or (end is not None and loop.time() >= end):
                return [(s, zmq.POLLIN) for s in ready]
            poller = zmq.asyncio.Poller()
            for w in waits:
                poller.register(w, zmq.POLLIN)
            for s in wrapped:  # a release of one of its channels
                poller.register(s.wake.fd, zmq.POLLIN)
            left = None if end is None else (end - loop.time()) * 1e3
            polled = [w for w, _ in await poller.poll(left)]


class RelayQueue:
    """The engine's output queue: `put` stamps the send, and the send carries the stamp.

    Only the clock owner puts in the run, and one consumer thread gets. The
    stamp travels with its item, FIFO, so the header is the step's time, not the
    moment the output thread woke. Every item taken in the run must be sent.

    Where the LP has a ``finish#dp<r>`` channel beside its output (a decode
    lead's), a ``("STREAM", outputs)`` batch holding an output whose
    ``finished`` is set goes on it, through the same socket, and all else on
    the output channel. Where that channel is promising, the runtime promises
    it at each step and idle point (`LPRuntime.advance_group`, `idle_calls`).
    """

    def __init__(self, rt: LPRuntime, wsock: WrappedSocket) -> None:
        self.rt, self.wsock, self.q = rt, wsock, queue.Queue()
        self.pending: tuple | None = None  # stamp of the item taken, not yet sent
        self.taken_ch = wsock.ch  # the channel the item taken was stamped on
        self.consumer: threading.Thread | None = None
        wsock.relay = self
        table, finish = rt.table, wsock.ch.replace(":output#", ":finish#")
        outs = [c.name for c in table.channels_from(rt.me)]
        self.finish_ch = finish if finish != wsock.ch and finish in outs else None
        if (
            self.finish_ch is not None
            and table.promising(self.finish_ch)
            and not table.standing(self.finish_ch)  # a later stage's, never sent
        ):
            rt.finish_ch = self.finish_ch

    @staticmethod
    def finishes(item) -> bool:
        """Whether `item` is a ``("STREAM", outputs)`` batch with a finished output."""
        return (
            isinstance(item, tuple)
            and len(item) == 2
            and item[0] == "STREAM"
            and any(getattr(out, "finished", False) for _, out in item[1])
        )

    def put(self, item) -> None:
        ch = self.wsock.ch
        if self.finish_ch is not None and self.finishes(item):
            ch = self.finish_ch
        stamp = self.rt.stamp_send(ch) if self.rt.in_run else (None, None)
        self.q.put((ch, stamp, item))

    put_nowait = put

    def get(self, block: bool = True):
        me = threading.current_thread()
        if self.consumer not in (None, me):
            raise RuntimeError(
                f"{self.wsock.ch}: get from thread {me.name!r}; the relay's one "
                f"consumer is {self.consumer.name!r}"
            )
        self.consumer = me
        if self.pending is not None and self.pending[0] is not None:
            raise UnsentRelayItem(
                f"{self.taken_ch}: the item stamped (arrival {self.pending[0]}, seq "
                f"{self.pending[1]}) was taken and never sent"
            )
        self.taken_ch, self.pending, item = self.q.get(block)
        return item

    def get_nowait(self):
        return self.get(False)

    def take_stamp(self) -> tuple:
        if self.pending is None:
            raise RuntimeError(f"{self.wsock.ch}: one relay item sent twice")
        stamp, self.pending = self.pending, None
        return stamp


# ---- channel endpoints: named by ATOM's wiring, read by `compass.core.zmq_shim` ----


def _of_kind(rt: LPRuntime, kind: str) -> list[str]:
    return [
        c.name
        for c in rt.table.channels_from(rt.me) + rt.table.channels_into(rt.me)
        if c.name.endswith(":" + kind)
    ]


def socket_channels(rt: LPRuntime, kind: str | tuple[str, ...]) -> tuple[str, ...]:
    """The channels one socket of `rt`'s LP carries for `kind`: its one channel,
    or every one of that kind into the LP, when several LPs send to one socket
    it binds, as each downstream pipeline stage sends the head its KV status.
    A frontend's output socket also takes its engine's ``finish#dp<r>``, a
    decode lead's (`RelayQueue`), and its early-answer socket every DP rank's
    ``early_answer#dp<r>``, one socket ATOM's API server binds for them all.
    A tuple of kinds is a socket several LPs share, carrying each kind's
    channels, those into the LP first."""
    if isinstance(kind, tuple):
        names = [n for k in kind for n in socket_channels(rt, k)]
        return tuple(sorted(names, key=lambda n: rt.table.channel(n).source == rt.me))
    from compass.core.clock.channels import EARLY_ANSWER

    names = _of_kind(rt, kind)
    into = [c.name for c in rt.table.channels_into(rt.me)]
    if kind == EARLY_ANSWER:
        ranks = tuple(n for n in into if n.rpartition(":")[2].startswith(kind + "#"))
        if not ranks:
            raise KeyError(f"{rt.me} has no {kind} channel into it")
        return ranks
    if kind.startswith("output#") and len(names) == 1 and names[0] in into:
        finish = names[0].replace(":output#", ":finish#")
        names += [finish] if finish in into else []
    if len(names) > 1 and all(rt.table.channel(n).target == rt.me for n in names):
        return tuple(names)
    return (channel_of(rt, kind),)


def channel_of(rt: LPRuntime, kind: str) -> str:
    """The one channel of `rt`'s LP whose name ends ``:kind``."""
    names = _of_kind(rt, kind)
    if len(names) != 1:
        raise KeyError(
            f"{rt.me} has {len(names)} channels of kind {kind!r} ({names}); a "
            "channel socket names exactly one"
        )
    return names[0]


def name_endpoints(
    dp: int | None,
    input_address: str,
    control_address: str,
    output_address: str,
    config=None,
) -> None:
    """Record the channel kind each address carries; a real run records nothing.

    `dp` None is `config`'s data-parallel rank, read only on a simulated run.

    A socket this LP binds or connects to a recorded address becomes that
    channel's `WrappedSocket`; the channel is looked up then, so an address no
    socket of this LP opens is never resolved. An engine passes its `config`,
    which holds its pipeline-stage and prefill/decode addresses; a pipeline
    stage's own channels carry the index ATOM's engine core manager gives it,
    its stage, as the frontend names them (ATOM runs no pipeline beside DP),
    and the head's batch to
    stage ``k`` goes on ``meta#pp<k>``. A RapidServe decode engine's channels carry
    index 1, its place after the prefill engine in ATOM's disaggregated core
    manager.
    """
    rt = _installed
    if rt is None:
        return
    kinds = {}
    if config is not None:
        pc = config.parallel_config
        dp = pc.data_parallel_rank if dp is None else dp
        dp += getattr(pc, "pipeline_parallel_rank", 0)
        dp += getattr(config, "disagg_is_decode", False)
        kinds |= {a: f"meta#pp{k}" for k, a in enumerate(pc.pp_meta_addrs)}
        kinds |= {
            pc.pp_token_addr: "tokens",
            pc.pp_kv_status_addr: "kv_status",
            config.disagg_p2d_addr: "prefill_done",
            config.disagg_d2p_addr: "block_assignment",
        }
    tag = f"#dp{dp}"
    kinds |= {
        input_address: "request" + tag,
        control_address: "control" + tag,
        output_address: "output" + tag,
    }
    kinds.pop("", None)  # an address the deployment does not use
    rt.endpoints |= kinds


def relay_queue(parallel):
    """The engine's output queue: a `RelayQueue` on its output channel, else a `queue.Queue`.

    The channel is the data-parallel rank's that `parallel`, the engine's
    parallel config, names, or the LP's only one: a pipeline stage is an LP of
    its own. Its socket is opened later, on the output thread, and takes the
    relay's placeholder when it connects to the output address. The rank is
    read only on a simulated run.
    """
    rt = _installed
    if rt is None:
        return queue.Queue() if _stamps is None else _StampedQueue()
    outs = [c.name for c in rt.table.channels_from(rt.me) if ":output#" in c.name]
    dp = parallel.data_parallel_rank
    ch = outs[0] if len(outs) == 1 else channel_of(rt, f"output#dp{dp}")
    rt.relays[ch] = RelayQueue(rt, WrappedSocket(rt, None, ch))
    return rt.relays[ch]


#: Wall seconds a simulated run waits for one worker's KV aggregation reply.
REPLY_WAIT_S = 10.0


class _WaitingReplyQueue(queue.Queue):
    """A worker's KV aggregation replies on a simulated run: `get_nowait` waits.

    The aggregation drains each worker's reply without waiting and returns None
    while one is missing, and the scheduler then skips that poll's
    `process_completions`. Whether a transfer is reported at this step or a
    later one would turn on how fast a worker process answered in wall time. A
    simulated worker answers in wall milliseconds and costs no simulated time,
    so the poll waits for it, up to `REPLY_WAIT_S`.
    """

    def get_nowait(self):
        return self.get(timeout=REPLY_WAIT_S)


def reply_queue() -> queue.Queue:
    """A worker's KV aggregation reply queue, which waits on a simulated run."""
    return queue.Queue() if _installed is None else _WaitingReplyQueue()


class PullStamps:
    """A real recording's engine loop: the first input pull and the first
    output put after each worker reply, one ``{"t_pull_ns" | "t_put_ns": ns}``
    line each in `path`, read off `now`, the machine clock its caller hands in.

    In `handoff`, one line per item through the engine's IO-thread queues: an
    input frame's ``t_recv_ns`` (the input thread's receipt, on the same
    clock), ``t_in_put_ns``, ``t_in_get_ns``, ``t_pull_ns`` (the busy loop's
    idle point in the pass that got it) and ``prompt_tokens``; an
    output's ``t_out_put_ns``, ``t_out_sent_ns`` (the output thread's next
    get, so its send returned) and ``rows``.

    Both files get their lines when the engine leaves its loop (`write_held`);
    after that, each line as it comes. A write on the loop is time the loop
    spends: on a record kept on NFS, a pull stamp written tens of
    microseconds after the put stamp blocked for about 1 ms in most forwards,
    inside the `E` it opens."""

    def __init__(self, path, handoff, now) -> None:
        self.file, self.now = open(path, "w"), now  # noqa: SIM115
        self.handoff = open(handoff, "w")  # noqa: SIM115
        # Reentrant: the stop handler writes the held lines on the loop's own
        # thread, which a signal may have caught inside `stamp`.
        self.lock = threading.RLock()
        self.armed: set[str] = set()
        self.inputs: dict[int, int] = {}  # id of an input item -> its put
        self.pull = 0  # the busy loop's last idle point
        self.held: dict | None = {self.file: [], self.handoff: []}

    def arm(self) -> None:
        with self.lock:
            self.armed = {"t_pull_ns", "t_put_ns"}

    def stamp(self, key: str) -> None:
        with self.lock:
            if key in self.armed:
                self.armed.discard(key)
                self._put(self.file, f'{{"{key}": {self.now()}}}\n')

    def write(self, line: dict) -> None:
        with self.lock:
            self._put(self.handoff, json.dumps(line) + "\n")

    def _put(self, file, line: str) -> None:
        if self.held is None:
            file.write(line)
            file.flush()
        else:
            self.held[file].append(line)

    def write_held(self) -> None:
        """Write the lines held so far; later ones are written as they come.
        The lines are taken first, so a stop handler that runs inside this
        write finds none left to write again."""
        with self.lock:
            held, self.held = self.held, None
            for file, lines in (held or {}).items():
                file.write("".join(lines))
                file.flush()


#: The engine's `PullStamps` on a real recording, else None.
_stamps: PullStamps | None = None


def stamp_pulls(path, handoff, now) -> None:
    """Stamp this engine's pulls and puts into `path`, and its IO-thread
    queue handoffs into `handoff`, off the clock `now`; a real recording's only."""
    global _stamps
    _stamps = PullStamps(path, handoff, now)


def write_stamps() -> None:
    """A real recording's engine leaves its loop: write the stamps it holds."""
    if _stamps is not None:
        _stamps.write_held()


class _StampedQueue(queue.Queue):
    """A real recording's output queue: each put is offered as a ``t_put_ns``
    stamp, and the output thread's next get writes the item before it with its
    batch's row count, its send returned."""

    taken = None  # (put, item) the output thread took last

    def put(self, item, block: bool = True, timeout=None) -> None:
        _stamps.stamp("t_put_ns")
        super().put((_stamps.now(), item), block, timeout)

    def get(self, block: bool = True, timeout=None):
        if self.taken is not None:
            (put, item), self.taken = self.taken, None
            rows = item[1] if isinstance(item, tuple) and item[0] == "STREAM" else item
            if isinstance(rows, list):
                sent = _stamps.now()
                _stamps.write(
                    {"t_out_put_ns": put, "t_out_sent_ns": sent, "rows": len(rows)}
                )
        self.taken = super().get(block, timeout)
        return self.taken[1]


class _StampedInputQueue(queue.Queue):
    """A real recording's input queue: the busy loop's get of each request
    frame writes the frame's receipt, put and get, and its prompt tokens."""

    def put(self, item, block: bool = True, timeout=None) -> None:
        _stamps.inputs[id(item)] = _stamps.now()
        super().put(item, block, timeout)

    def get(self, block: bool = True, timeout=None):
        item = super().get(block, timeout)
        got, put = _stamps.now(), _stamps.inputs.pop(id(item), None)
        timing = getattr(item[0], "queue_timing", None) if item else None
        if put is not None and timing is not None:
            prompt = sum(s.num_prompt_tokens for s in item)
            recv = int(timing.received_at * 1e9)  # perf_counter: CLOCK_MONOTONIC
            _stamps.write(
                {
                    "t_recv_ns": recv,
                    "t_in_put_ns": put,
                    "t_in_get_ns": got,
                    "t_pull_ns": _stamps.pull,
                    "prompt_tokens": prompt,
                }
            )
        return item


def stamp_input(engine) -> None:
    """On a real recording, make `engine`'s input queue write each request
    frame's handoff (`_StampedInputQueue`); the queue keeps what it holds."""
    if _stamps is not None:
        engine.input_queue.__class__ = _StampedInputQueue


# ---- the engine step loop: hooks ATOM calls, each a no-op on a real run ----


def charge(reply):
    """A reply whose ``ScheduledBatchOutput.predicted_s`` is set advances the clock by it,
    then by its ``out_s``, the engine loop's seconds from the forward's return to its
    next input pull, where the reply has one.

    The reply is what says the call cost time, not the call's name. A real
    forward leaves the field None, and no other reply has it. Under DP, the
    reply's `group_targets` are every member's return and its `group_out` every
    member's pull that has an ``out_s``; this member asks each as a group round
    and returns at its own pull. On a real recording every reply arms the next
    pull and put stamp.
    """
    rt = _installed
    if rt is None:
        if _stamps is not None:
            _stamps.arm()
    elif getattr(reply, "predicted_s", None) is not None:
        targets = getattr(reply, "group_targets", None) or (reply.predicted_s,)
        mine = reply.predicted_s + (getattr(reply, "out_s", None) or 0.0)
        pulls = getattr(reply, "group_out", None) or (mine,)
        rt.advance_group([rt.now + t for t in (*targets, *pulls)], rt.now + mine)
    return reply


#: The `torch.distributed` collectives `settle_before_collectives` wraps.
COLLECTIVES = (  # noqa: SIM905
    "all_gather all_gather_into_tensor all_gather_object all_reduce all_to_all "
    "all_to_all_single barrier broadcast broadcast_object_list gather reduce "
    "reduce_scatter reduce_scatter_tensor scatter"
).split()


def _on_host(args, kwargs) -> bool:
    """No tensor among a call's arguments, or in a list of them, is off the CPU."""
    import torch

    for a in (*args, *kwargs.values()):
        for x in a if isinstance(a, (list, tuple)) else (a,):
            if isinstance(x, torch.Tensor) and x.device.type != "cpu":
                return False
    return True


def settle_before_collectives() -> None:
    """The clock owner pays its owed group rounds before a host collective, a
    `torch.distributed` collective whose tensors are all on the CPU, or that
    has none: it returns at the latest arrival. A device collective returns
    once enqueued, so it settles nothing."""
    import torch.distributed as dist

    def settled(fn):
        def call(*args, **kwargs):
            rt = _installed
            if (
                rt is not None
                and threading.current_thread() is rt.owner
                and _on_host(args, kwargs)
            ):
                rt.settle()
            return fn(*args, **kwargs)

        return call

    for name in COLLECTIVES:
        setattr(dist, name, settled(getattr(dist, name)))


def idle(deadline, t_daemon: float = math.inf) -> bool:
    """An idle point of a loop that never blocks; True once the run is finished.

    A pass through the loop that made no clock call ran nothing, so this one
    first waits for the LP's next event: an arrival, or ``deadline()``, the time
    the loop next acts on its own. `t_daemon` is a deadline that does not keep
    the run alive. The loop takes True as its shutdown. It runs just before
    the loop's input pull, so on a real recording it offers a ``t_pull_ns`` stamp.
    """
    rt = _installed
    if rt is None:
        if _stamps is not None:
            _stamps.stamp("t_pull_ns")
            _stamps.pull = _stamps.now()
        return False
    if rt.in_run and rt.calls == rt.idle_calls:
        rt.next_event(deadline(), t_daemon)
    rt.idle_calls = rt.calls
    if rt.in_run:
        rt.notify(STEP)
    return rt.now == math.inf


def finish() -> None:
    """Offline teardown: wait for the run to finish before the engines are stopped.

    An engine leaves its loop on the ``+inf`` grant, so a shutdown sent at a
    finite time would take it out before the finish. Outside a run, or once it
    has finished, this asks nothing.
    """
    rt = _installed
    while rt is not None and rt.in_run:
        rt.next_event(math.inf)


def wait_output(q: queue.Queue) -> None:
    """The offline driver's idle point: ask for time until `q` holds an output."""
    rt = _installed
    if rt is None:
        return
    while rt.in_run and q.empty():
        rt.next_event(math.inf)
    if rt.now == math.inf and q.empty():
        raise RuntimeError(f"{rt.me}: the run finished with no output left to get")


def close() -> None:
    """The step loop's process leaves; refused before the ``+inf`` grant."""
    if _installed is not None:
        _installed.close()
