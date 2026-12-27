# SPDX-License-Identifier: MIT
"""``COMPASS_STORE_STAGE_STREAM=1``: each Mooncake Store copy priced on its own
pipeline stage's forward stream, as ATOM's worker runs it there.

ATOM's Store worker stages a copy's every window on its stage's forward stream
(`STAGES_ON_FORWARD_STREAM`) and waits for it (`fence_submitted_work`): a load
gets a window's chunks, then unpacks them; a save looks a window up, packs the
chunks the Store does not hold, then puts them. On the CAL (MiniMax-M3.1 cal2,
c64 and c120) a window's kernel runs once the forwards its stage's host had
queued ahead of the running one have run (a copy does not wait for the forward
the device is running when it is queued: 0 of its remaining time on a load,
across both points), a save's first pack once its producer has, every forward
launched by the save's hand-off, and once every copy kernel queued before it on
the stream has (one stream, in order). A save meets ``share["save"]`` of the
running forward's remaining time besides (0.25 on the CAL: c120's saves wait
longer than the queue ahead and the producer account for).

A copy's seconds are its floors, ``stage_stream`` of the run file's
``mooncake_store`` entry (`check_terms`), each a rank: a load's ``[fixed, per
chunk, per window]``, its get per chunk before each window's unpack kernel,
that kernel's per window; a save's ``[fixed, per window, per segment, per
chunk]``, its lookup per window, its pack kernel per segment, its put per
chunk after it; plus the waits above. Windows hold ``load_window`` or
``save_window`` chunks, the record's worker's (`pool.window`). A load whose
reply did not find a window's chunks fails at that window's get, as ATOM's
does; a save's window the reply found held is looked up and skipped.

Under a pipelined prefill the head stage's shell keeps every rank
(`mooncake_store.StoreShell`), and a later stage runs its copies on its own
stream, which lives in its own process. Each later stage tells the head, on
its ``kv_status`` channel (ATOM's own report of its KV work), each forward's
launch and device run and each Store metadata it hands its worker, with the
hand-off's time (`StageNote`, `install`): the head prices rank `k`'s copies on
stage `k`'s forwards (`StageTimeline`) from that stage's hand-off, as ATOM's
worker there takes them. The head takes the notes from ATOM's reads of that
channel and from its own (`drain`); ATOM reads the rest as it did.

``COMPASS_STORE_PP_REPORT=1`` (opt-in, `REPORT_ENV`, with this switch;
unset, nothing changes): a later stage's rank's finished Store load reaches the
head's scheduler as ATOM reports it (`ReportPath`), not at the copy's end. A
later stage polls its workers' KV status (`_poll_and_send_kv_status`) after
each forward returns, after a metadata with no request and on each idle pass
of `PPEngineCoreProc._downstream_busy_loop`, whose ``recv_metadata`` waits 100
ms (`_PP_IDLE_POLL_MS`, 1 ms, under a producer's chunked transfer), and sends
it on ``kv_status``; the head ingests it at its next ``_poll_kv_transfer_
progress`` (`PPKVAggregator`), and a load is done once every stage has. The
head also notes each metadata it sends (`_install_head`), so it knows when a
later stage cannot have woken.

``COMPASS_STORE_PP_REPORT_PIPE=1`` (opt-in, `PIPE_ENV`, with `REPORT_ENV`;
refused without it; unset, nothing changes): a stage's KV-status poll is
pipelined one deep, as ATOM's ``AsyncIOProcManager.call_func_with_aggregation``
(async_proc.py) keeps it: "once a batch is complete, the next batch is started
before returning the completed result", so a poll returns the snapshot its
workers took at the stage's previous poll. A later stage's finished load
therefore reaches the head at the stage's SECOND poll after the copy's end
(`ReportPath.report_at` with ``polls=2``; the first starts the snapshot that
holds it), and the head ingests it at its next poll as it comes in on
``kv_status``. The head's own stage, polled the same way, reports one head poll
late (`mooncake_store.StoreShell`). No parameter: the polls are the stage's own
forwards and ATOM's 100-ms idle wait.

``COMPASS_STORE_NOTE_AT_PRICE=1`` (opt-in, `NOTE_ENV`, with this switch; unset,
nothing changes): a stage's forward joins its timeline when the stage PRICES
it, not when its forward call returns (`price_hook`): a later stage sends its
`StageNote` as its engine takes the forward's reply, before the clock is
charged for it, and the head adds its own forward then. A forward is priced
at its call, no later than its launch start (a later stage's launch starts
once the input's metadata is in, `pp_send`), so at a step decided
`NOTE_MARGIN_S` after its time the head has heard of every forward launched
by then; a note that comes later anyway is counted (``late_notes``).

``COMPASS_STORE_LAUNCHED_QUEUE=1`` (opt-in, `LAUNCHED_ENV`, with this switch;
refused on a pipeline without `NOTE_ENV`, whose head would not yet know a
later stage's forward in launch): a copy's kernel waits for exactly the device
work queued ahead of it on its stage's one stream when it is enqueued
(`StageTimeline.launched`), as ATOM's worker fences it there
(`atom_lmcache_staging.fence_submitted_work`: an event recorded on the
stream, then a host synchronize): every forward whose launch ended by then,
to its device end, and of the forward in launch the share its host has
launched, ``(t - l0) / (l1 - l0)`` of its target's device run (a later
stage's launch is counted from its input's receive: ATOM's ``recv`` blocks
before the forward queues any kernel; a drafter's passes are queued after the
launch). No share of a running forward and no fitted coefficient: on the CAL
record calseg1 (#3720 item 58) each copy's queue ahead, timed by its own
device events, is this queue with slope 0.98-1.03 on every rank, saves and
loads alike.

``COMPASS_PP_IPC_HOLD=1`` (`atom.compass.runner.pp_send.HOLD`, opt-in, with
`LAUNCHED_ENV`; unset, nothing changes): each stage's PP IPC event-destroy
holds, as its runner priced them (the forward reply's ``device_holds``, the
sixth field of `window_of`), hold its copies' fences: ROCm clr's
``hipEventDestroy`` holds the process's ``eventSetLock`` while it waits for
the device's streams, and the worker's fence
(`atom_lmcache_staging.fence_submitted_work`) creates a HIP event (at its
record) and destroys it (once synchronized), each under that lock. A copy's
fence returns no earlier than the end of a hold of its stage holding its
enqueue, nor than that of one holding its device end, and on while that end
falls in another (`StreamCopies`; decided once the head has heard of every
forward priced by then). On #3720's CAL calseg3 (stamped destroys): 95 % of
the fences created in a hold and 97 % of those synchronized in one returned
at its end (placebo 1 %).

Importing this module loads no third-party package.
"""

from __future__ import annotations

import bisect
import collections
import dataclasses
import heapq
import itertools
import math
import os
import pickle

#: The switch, read in every process of a run (`enabled`).
ENV = "COMPASS_STORE_STAGE_STREAM"
#: The run file's ``mooncake_store`` field this reads (`check_terms`).
FIELD = "stage_stream"
#: The field's per-rank laws and their lengths.
LAWS = {"load": 3, "save": 4}
#: The seconds a step is decided after its time, so every stage's note of a
#: forward launched by then has arrived (the channel's lookahead is 57 us on
#: the line's runs).
NOTE_MARGIN_S = 1e-3


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


#: Opt-in, with `ENV` (`ReportPath`): a later stage's finished load reaches the
#: head as ATOM reports it.
REPORT_ENV = "COMPASS_STORE_PP_REPORT"
#: ATOM's idle waits of a later stage's ``recv_metadata``
#: (`PPEngineCoreProc._downstream_busy_loop`): ``_PP_IDLE_POLL_MS`` under a
#: producer's chunked transfer, else 100 ms.
IDLE_POLL_S, IDLE_POLL_CHUNKED_S = 0.1, 0.001
#: A held report whose stage gives no word for this long is released (counted):
#: a guard against a forward that sent no note, never reached on the line's runs.
REPORT_GIVEUP_S = 30.0


def report_enabled() -> bool:
    return os.environ.get(REPORT_ENV, "0") == "1"


#: Opt-in, with `REPORT_ENV`: a stage's KV-status poll returns the snapshot of
#: its previous poll (ATOM's pipelined ``call_func_with_aggregation``).
PIPE_ENV = "COMPASS_STORE_PP_REPORT_PIPE"


def pipe_enabled() -> bool:
    return os.environ.get(PIPE_ENV, "0") == "1"


def check_pipe() -> bool:
    """`PIPE_ENV`, refused without `ENV` and `REPORT_ENV` (it pipelines their
    report); returns whether it is set."""
    if pipe_enabled() and not (enabled() and report_enabled()):
        raise ValueError(
            f"{PIPE_ENV}=1 pipelines the report of {REPORT_ENV}=1: set {ENV}=1 and "
            f"{REPORT_ENV}=1 with it"
        )
    return pipe_enabled()


#: Opt-in, with `ENV`: a forward joins its stage's timeline at its price
#: (`price_hook`), not at its call's return.
NOTE_ENV = "COMPASS_STORE_NOTE_AT_PRICE"
#: Opt-in, with `ENV`: a copy waits for the device work queued on its stage's
#: stream when it is enqueued (`StageTimeline.launched`).
LAUNCHED_ENV = "COMPASS_STORE_LAUNCHED_QUEUE"


def note_at_price() -> bool:
    return os.environ.get(NOTE_ENV, "0") == "1"


def launched_queue() -> bool:
    return os.environ.get(LAUNCHED_ENV, "0") == "1"


def window_of(reply):
    """A forward reply's ``device_window``, with its target's device end as a
    fifth field where the reply has one (`LAUNCHED_ENV`'s runner sets
    ``device_target``); None without a window."""
    window = getattr(reply, "device_window", None)
    if window is None:
        return None
    target = getattr(reply, "device_target", None)
    holds = getattr(reply, "device_holds", None)
    if holds is not None:  # COMPASS_PP_IPC_HOLD=1: the forward's holds, a sixth field
        kend = getattr(reply, "device_kend", None)
        held = tuple((h[0], h[1]) for h in holds)
        if kend is not None:  # COMPASS_PP_IPC_HOLD_KEND=1: its kernel-launch end, a seventh
            return (*tuple(window)[:4], target, held, kend)
        return (*tuple(window)[:4], target, held)
    return tuple(window) if target is None else (*tuple(window)[:4], target)


#: Set once this process takes its forwards at their price (`price_hook`).
_PRICED: list = []


def priced_here() -> bool:
    return bool(_PRICED)


def price_hook(on_priced) -> None:
    """`NOTE_ENV`: call `on_priced(reply)` for each forward reply this process's
    engine takes, before ``clock.charge`` advances the clock for it (the engine's
    ``call_func`` charges every reply it waits for), so at the forward's call."""
    from atom.utils import clock

    inner = clock.charge

    def charge(reply):
        if getattr(reply, "device_window", None) is not None:
            on_priced(reply)
        return inner(reply)

    clock.charge = charge
    _PRICED.append(on_priced)


def idle_poll_s(kv_config) -> float:
    """A later stage's idle wait, as ATOM's ``metadata_poll_ms`` picks it: 1 ms
    where a producer connector runs Mooncake's chunked transfer (a composite's
    ``enable_chunked_transfer``), else 100 ms. `kv_config` is the engine's
    ``kv_transfer_config`` (a dict or its JSON)."""
    import json

    if isinstance(kv_config, str):
        kv_config = json.loads(kv_config) if kv_config else {}
    kv_config = kv_config or {}
    parts = kv_config.get("connectors") or [kv_config]
    chunked = any(
        bool(c.get("enable_chunked_transfer", False))
        and c.get("kv_role", "kv_producer") == "kv_producer"
        for c in parts
    )
    return IDLE_POLL_CHUNKED_S if chunked else IDLE_POLL_S


class ReportPath:
    """When the head learns that a later stage's rank finished a Store load
    (`report_at`), from that stage's forwards (their notes' launch ``[l0,
    l1]``: its host returns from a forward at ``l1`` and polls), its takes of
    metadata with no request (their notes) and the metadata the head sent
    (`sent`). A load that ends during a forward is reported at its return; one
    that ends while the stage idles, at the next idle pass, ``idle_s`` after
    the stage's last poll and every ``idle_s`` on, unless a metadata wakes it
    first, which then reports at its forward's return or at its take. Decided
    only once the head has heard of every batch it sent by then."""

    def __init__(self, stages: int, idle_s: float) -> None:
        self.idle_s = idle_s
        self._l0 = [[] for _ in range(stages)]
        self._l1 = [[] for _ in range(stages)]
        self._takes = [[] for _ in range(stages)]  # metadata with no request
        self._fwd_sent: list[float] = []  # head send times of batches with requests
        self._empty_sent: dict = {}  # seq -> head send time, metadata with no request
        self._open = [dict() for _ in range(stages)]  # seq -> send time, untaken

    def sent(self, t: float, requests: bool, seq) -> None:
        if requests:
            self._fwd_sent.append(t)
        elif seq is not None:
            self._empty_sent[seq] = t
            for o in self._open:
                o[seq] = t

    def forward(self, s: int, l0: float, l1: float) -> None:
        self._l0[s].append(l0)
        self._l1[s].append(l1)

    def take(self, s: int, t: float, seq) -> None:
        if seq in self._empty_sent:
            bisect.insort(self._takes[s], t)
            self._open[s].pop(seq, None)

    def report_at(self, s: int, t_end: float, now: float, polls: int = 1) -> float | None:
        """When stage `s`'s report of a load that ended at `t_end` reached the
        head, decided at `now`; None while the head cannot yet know. `polls`
        (`PIPE_ENV`: 2) is the stage's poll after the copy's end that carries
        it: the first, then each next one (`_poll_after`)."""
        if polls < 1:
            raise ValueError(f"a report comes at a poll: polls {polls}")
        at = self._first_poll(s, t_end, now)
        for _ in range(polls - 1):
            if at is None:
                return None
            at = self._poll_after(s, at, now)
        return at

    def _poll_after(self, s: int, p: float, now: float) -> float | None:
        """Stage `s`'s first poll strictly after its poll at `p`, by
        `_first_poll`'s rules: a forward launched by `p` and not yet returned
        polls at its return; idle, the stage's ``recv_metadata`` times out
        ``idle_s`` after `p`, unless a metadata wakes it first (a forward's,
        which then polls at its return, or one with no request, at its take).
        None while the head cannot yet know."""
        l0, l1, tk = self._l0[s], self._l1[s], self._takes[s]
        i = bisect.bisect_right(l0, p) - 1
        if i >= 0 and l1[i] > p:
            return l1[i]
        tick = p + self.idle_s
        wakes = []
        if i + 1 < len(l0):
            wakes.append((l0[i + 1], l1[i + 1]))
        j = bisect.bisect_right(tk, p)
        if j < len(tk):
            wakes.append((tk[j], tk[j]))
        if wakes:
            woke, polled = min(wakes)
            return tick if tick < woke else polled
        if bisect.bisect_right(self._fwd_sent, tick) > len(l0):
            return None
        if any(t <= tick for t in self._open[s].values()):
            return None
        return tick if now - NOTE_MARGIN_S >= tick else None

    def _first_poll(self, s: int, t_end: float, now: float) -> float | None:
        """Stage `s`'s first poll at or after `t_end` (`report_at`)."""
        l0, l1, tk = self._l0[s], self._l1[s], self._takes[s]
        i = bisect.bisect_right(l0, t_end) - 1
        if i >= 0 and l1[i] > t_end:
            return l1[i]  # it ran a forward then: its return polls
        j = bisect.bisect_right(tk, t_end) - 1
        p = max(l1[i] if i >= 0 else -math.inf, tk[j] if j >= 0 else -math.inf)
        if p == -math.inf:
            p = t_end
        if t_end <= p:
            tick = p
        else:
            tick = p + self.idle_s * math.ceil((t_end - p) / self.idle_s - 1e-9)
        wakes = []
        if i + 1 < len(l0):
            wakes.append((l0[i + 1], l1[i + 1]))
        if j + 1 < len(tk):
            wakes.append((tk[j + 1], tk[j + 1]))
        if wakes:
            woke, polled = min(wakes)
            return tick if tick < woke else polled
        # Nothing heard after it: every batch sent by the idle pass must have been.
        if bisect.bisect_right(self._fwd_sent, tick) > len(l0):
            return None
        if any(t <= tick for t in self._open[s].values()):
            return None
        return tick if now - NOTE_MARGIN_S >= tick else None


@dataclasses.dataclass(frozen=True)
class StageNote:
    """A later stage's word to the head: at `t`, it handed its worker the
    Store metadata the head numbered `seq`, or launched a forward whose launch
    and device run are `window`, ``(l0, l1, d0, d1)``."""

    pp_rank: int
    t: float
    seq: int | None = None
    window: tuple | None = None
    # COMPASS_STORE_GET_NIC=1: the stage's P->D calls ended since its last note, and
    # those on the wire and to come were nothing new to come (`connector.pd_note`);
    # None unset.
    pd: tuple | None = None


class StageTimeline:
    """One stage's forwards, as its host launched them and its device ran
    them, in launch order: each one's launch start and its device run
    ``[d0, d1]``, the device's waits for the stage before's tensors in it."""

    def __init__(self) -> None:
        self._l0: list[float] = []
        self._l1: list[float] = []
        self._d0: list[float] = []
        self._d1: list[float] = []
        self._target: list[float] = []  # the target's device end (d1 without one)
        self._end: list[float] = []  # the latest device end so far
        # COMPASS_PP_IPC_HOLD=1: the stage's holds, merged, in start order.
        self._hold_s: list[float] = []
        # COMPASS_PP_IPC_HOLD_KEND=1: each forward's kernel-launch end (its l1
        # without one), over which `launched` spreads its queued work.
        self._lk: list[float] = []
        self._hold_e: list[float] = []

    def add(
        self,
        l0: float,
        l1: float,
        d0: float,
        d1: float,
        target: float | None = None,
        holds=None,
        kend=None,
    ) -> None:
        if self._l0 and l0 < self._l0[-1]:
            raise ValueError(
                f"a forward launched at {l0}, before one launched at {self._l0[-1]}: "
                "a stage launches its forwards in order"
            )
        self._l0.append(l0)
        self._l1.append(l1)
        self._d0.append(d0)
        self._d1.append(d1)
        self._target.append(d1 if target is None else min(max(target, d0), d1))
        self._end.append(max(d1, self._end[-1]) if self._end else d1)
        self._lk.append(l1 if kend is None else min(max(kend, l0), l1))
        for s, e in holds or ():
            self._hold(s, e)

    def launching(self, kend: float) -> None:
        """`launch_run.LAUNCH_RUN`: the last forward, in launch, will have launched its kernels by `kend`, as far as known."""
        self._lk[-1] = kend

    def amend(self, l0, l1, d0, d1, target=None, holds=None, kend=None) -> None:
        """`launch_run.LAUNCH_RUN`: the last forward's launch has ended: its window as it ran replaces the one it joined
        with. Its holds stay as they joined: `launched` reads none."""
        if not self._l0 or self._l0[-1] != l0:
            raise ValueError(f"the forward launched at {l0} is not the last one of the timeline")
        for v in (self._l0, self._l1, self._d0, self._d1, self._target, self._end, self._lk):
            v.pop()
        self.add(l0, l1, d0, d1, target, None, kend)

    def _hold(self, s: float, e: float) -> None:
        """Join hold ``[s, e)`` to the merged holds."""
        if not e > s:
            return
        i = bisect.bisect_left(self._hold_s, s)
        if i > 0 and self._hold_e[i - 1] >= s:  # overlaps the one before
            i -= 1
            s = self._hold_s[i]
            e = max(e, self._hold_e[i])
            del self._hold_s[i], self._hold_e[i]
        while i < len(self._hold_s) and self._hold_s[i] <= e:  # and the ones after
            e = max(e, self._hold_e[i])
            del self._hold_s[i], self._hold_e[i]
        self._hold_s.insert(i, s)
        self._hold_e.insert(i, e)

    def hold_end(self, t: float) -> float | None:
        """COMPASS_PP_IPC_HOLD=1: the end of the stage's hold holding `t`
        (``start <= t < end``); None outside every one."""
        i = bisect.bisect_right(self._hold_s, t) - 1
        if i >= 0 and t < self._hold_e[i]:
            return self._hold_e[i]
        return None

    def launched(self, t: float) -> float:
        """`LAUNCHED_ENV`: when the device has run all the work queued on the
        stream by `t` (`t` at the least): every forward whose launch ended by
        `t` to its device end, and of a forward in launch at `t` the share
        ``(t - l0) / (l1 - l0)`` of its target's device run ``[d0, target]``,
        its host queueing its kernels evenly over its launch."""
        i = bisect.bisect_right(self._l0, t) - 1
        part = -math.inf
        j = i
        # COMPASS_PP_IPC_HOLD_KEND=1: over its kernel-launch end (`_lk`; l1 without one).
        while j >= 0 and self._lk[j] > t:  # in launch at t (one, as a stage launches in turn)
            l0, d0 = self._l0[j], self._d0[j]
            part = max(part, d0 + (t - l0) / (self._lk[j] - l0) * (self._target[j] - d0))
            j -= 1
        full = self._end[j] if j >= 0 else -math.inf
        return max(t, full, part)

    def terms(self, t: float) -> tuple[float, float]:
        """When the device has run every forward launched by `t` (`t` at the
        least), and the seconds the forward it runs at `t` has left (0 when
        it idles), no more than the former's."""
        i = bisect.bisect_right(self._l0, t) - 1
        if i < 0:
            return t, 0.0
        end = max(t, self._end[i])
        j = i
        while j > 0 and self._d0[j] > t:
            j -= 1
        run = max(0.0, self._d1[j] - t) if self._d0[j] <= t else 0.0
        return end, min(run, end - t)

    def forget_before(self, t: float, keep: int = 64) -> None:
        """Drop all but the last `keep` forwards launched by `t`: no step at
        `t` or later reads further back than the forwards its host had
        queued ahead of the running one."""
        i = bisect.bisect_right(self._l0, t) - keep
        if i > 0:
            del self._l0[:i], self._d0[:i], self._d1[:i], self._end[:i]
            del self._l1[:i], self._target[:i], self._lk[:i]
            if self._hold_e:  # holds ended before the first forward kept
                j = bisect.bisect_right(self._hold_e, self._l0[0])
                del self._hold_s[:j], self._hold_e[:j]


def check_terms(entry: dict) -> dict:
    """The entry's `FIELD`, checked: ``load`` and ``save`` laws a rank of
    `LAWS`'s lengths, non-negative seconds; ``load_window`` and
    ``save_window`` positive chunk counts a rank; ``share``, the running
    forward's share each kind waits, in ``[0, 1]``. Raises ValueError."""
    world = entry["world"]
    terms = entry.get(FIELD)
    if not isinstance(terms, dict):
        raise ValueError(
            f"{ENV}=1 prices each copy on its stage's stream, and the run file's "
            f"mooncake_store entry states no {FIELD}"
        )
    for kind, n in LAWS.items():
        laws = terms.get(kind)
        if not (
            isinstance(laws, list)
            and len(laws) == world
            and all(
                isinstance(law, list)
                and len(law) == n
                and all(isinstance(v, (int, float)) and 0.0 <= v < math.inf for v in law)
                for law in laws
            )
        ):
            raise ValueError(
                f"{FIELD}.{kind} is {laws!r}, not {world} laws of {n} non-negative seconds"
            )
        windows = terms.get(f"{kind}_window")
        if not (
            isinstance(windows, list)
            and len(windows) == world
            and all(isinstance(w, int) and w > 0 for w in windows)
        ):
            raise ValueError(
                f"{FIELD}.{kind}_window is {windows!r}, not {world} positive chunk counts"
            )
    share = terms.get("share")
    if not (
        isinstance(share, dict)
        and set(share) == set(LAWS)
        and all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in share.values())
    ):
        raise ValueError(f"{FIELD}.share is {share!r}, not a load and a save share in [0, 1]")
    return terms


@dataclasses.dataclass
class Copy:
    """One rank's copy: its steps, each ``(pre, kernel, post)`` seconds, a
    kernel of None queueing nothing on the stream; `producer`, whether its
    first kernel waits for its producer (a save's first pack)."""

    rank: int
    kind: str
    req: object
    handoff: float
    steps: list
    chunks: int
    producer: bool = False
    extra: object = None
    start: float | None = None
    end: float | None = None
    waited: float = 0.0  # on the stream
    slot: int = 0
    # COMPASS_STORE_SAVE_PERKERNEL: a fence's own record + destroy seconds,
    # added after its kernel's device end when no PP IPC hold decides its
    # return (a held fence is the hold's); 0: nothing added.
    fence_rd: float = 0.0
    told: float | None = None  # `send_card.SEND_CARD`: told to the stage's card up to here


class StreamCopies:
    """Every rank's copies on its workers and its stage's stream.

    A copy queued on a rank waits for one of its kind's workers (``workers[k]
    [kind]``), first come first served, from its hand-off. Its steps then run
    in order: ``pre`` seconds, then its kernel joins the stream once the
    stream is ready for it (the forwards queued ahead of the running one, its
    kind's share of the running one, a save's producer, and every copy kernel
    queued before it on the rank's stream) and runs ``kernel`` seconds, then
    ``post``. `advance(t)` decides every step whose kernel joins the stream
    by `t` (its start plus ``pre``), on the timelines `timelines[k]` as they
    stand; `done` hands back the copies it ended, in end order. With
    `launched` (`LAUNCHED_ENV`) a kernel is ready once the work queued on the
    stream at its enqueue has run (`StageTimeline.launched`), a save's first
    pack also once the work queued by its hand-off has, the shares unread.
    With `holds` (``COMPASS_PP_IPC_HOLD=1``) a kernel's fence returns no
    earlier than the end of its stage's hold holding its enqueue, nor than
    that of one holding its device end, chained (`StageTimeline.hold_end`),
    decided once the head has heard of every forward priced by then; the
    stream's tail stays the device end. `counts`, set by its owner, gets
    ``hold_waits`` and ``hold_wait_s``."""

    def __init__(
        self, workers, timelines, share: dict, launched: bool = False, holds: bool = False
    ) -> None:
        self._timelines, self._share = timelines, share
        self._launched = launched
        self._holds = holds
        self.counts = None
        self._queues = {
            (k, kind): collections.deque() for k, w in enumerate(workers) for kind in w
        }
        self._free = {
            (k, kind): [0.0] * n for k, w in enumerate(workers) for kind, n in w.items()
        }
        self._busy = {key: [False] * len(v) for key, v in self._free.items()}
        self._events: list = []  # (kernel's enqueue, order, copy, step)
        self._order = itertools.count()
        self._tail = [-math.inf] * len(workers)
        self._done: list = []
        # Called with each copy as a worker takes it, its `start` set
        # (`StoreShell._stage_started`, COMPASS_STORE_PAST_LEASE_GET=1); None:
        # nothing is called.
        self.on_start = None
        # COMPASS_KV_CALL_NIC_STORE=1: called with each Store window on a rank's NIC
        # as it is decided -- a load step's get (its ``pre``), a save step's put (its
        # ``post`` after its kernel) -- with the rank, ``'get'`` / ``'put'``, start
        # and end (`StoreShell._record_window`); None: nothing is called.
        self.on_window = None
        # `send_card.SEND_CARD`: called with each piece of a copy's time in service as it is decided -- the rank, ``'load'`` /
        # ``'save'``, start and end (`StoreShell._record_copy`); None: nothing is called.
        self.on_copy = None
        # COMPASS_STORE_GET_NIC=1: called with a load step's rank, start and get
        # seconds as it starts, returns the get's seconds (`StoreShell._get_price`);
        # None: the step's own.
        self.get_price = None
        # COMPASS_STORE_NIC_QUEUE: called with a load step's rank, start and get seconds (the step's own) once `advance` reaches
        # that start, every request that starts before it priced; returns the get's seconds, `get_price`'s having been what was
        # known when the step before it was decided (`StoreShell._queue_get_start`). None: `get_price`'s stand.
        self.start_price = None
        # COMPASS_STORE_PUT_NIC=1: called with a save copy, a step index, the step's
        # put start and its post (the put, plus the fixed term on the copy's last step)
        # as the put starts, returns the post (`StoreShell._put_price`); None: the
        # step's own.
        self.put_price = None
        # COMPASS_STORE_SAVE_PRESENCE=1: called with a copy, a step index whose step
        # is None (an undecided save window) and the window's start, once `advance`
        # reaches that start; it replaces the step with the window's steps
        # (`StoreShell._save_step`). None: every step is decided at queue time.
        self.save_step = None

    def __bool__(self) -> bool:
        return bool(self._events) or any(self._queues.values())

    def queue(self, copy: Copy) -> None:
        self._queues[(copy.rank, copy.kind)].append(copy)
        self._start(copy.rank, copy.kind)

    def in_service(self, k: int, kind: str, t: float) -> int:
        """Rank `k`'s copies of `kind` a worker had taken by `t` and that had not ended at `t`, as decided so far
        (``COMPASS_HOST_LAUNCH_HEADS_POP``: a launch's own rank's Store loads in service). Reads only."""
        seen = set()
        for event in self._events:  # (t, order, copy, step) or, a held fence's return, (t, order, copy, step, (t1, done, post))
            copy = event[2]
            if copy.rank == k and copy.kind == kind and copy.start is not None and copy.start <= t:
                if copy.end is None or copy.end > t:
                    seen.add(id(copy))
        for copy in self._done:
            if copy.rank == k and copy.kind == kind and copy.start is not None and copy.start <= t < copy.end:
                seen.add(id(copy))
        return len(seen)

    def _start(self, k: int, kind: str) -> None:
        key = (k, kind)
        queue, free, busy = self._queues[key], self._free[key], self._busy[key]
        while queue and not all(busy):
            slot = min((i for i, b in enumerate(busy) if not b), key=lambda i: free[i])
            copy = queue.popleft()
            copy.slot, copy.start = slot, max(copy.handoff, free[slot])
            busy[slot] = True
            if self.on_start is not None:
                self.on_start(copy)
            if not copy.steps:  # nothing to copy: ends where it starts
                self._end(copy, copy.start)
                continue
            self._push(copy, 0, copy.start)

    def _tell(self, copy: Copy, upto: float) -> None:
        """`send_card.SEND_CARD`: `copy` is in service up to `upto`."""
        a = copy.start if copy.told is None else copy.told
        if self.on_copy is not None and upto > a:
            self.on_copy(copy.rank, copy.kind, a, upto)
            copy.told = upto

    def _push(self, copy: Copy, i: int, t: float) -> None:
        """Step `i` of `copy`, starting at `t`: decided at its kernel's
        enqueue, ``pre`` later; an undecided save window (None) at its start."""
        self._tell(copy, t)
        if copy.steps[i] is None:  # COMPASS_STORE_SAVE_PRESENCE=1: `advance` decides it at t
            heapq.heappush(self._events, (t, next(self._order), copy, i))
            return
        own = copy.steps[i][0]
        if self.get_price is not None and copy.kind == "load" and copy.steps[i][0] > 0:
            pre, kernel, post = copy.steps[i]
            copy.steps[i] = (self.get_price(copy.rank, t, pre), kernel, post)
        if self.on_window is not None and copy.kind == "load" and copy.steps[i][0] > 0:
            self.on_window(copy.rank, "get", t, t + copy.steps[i][0])
        self._tell(copy, t + copy.steps[i][0])
        if self.start_price is not None and copy.kind == "load" and own > 0:  # COMPASS_STORE_NIC_QUEUE: priced at its start
            heapq.heappush(self._events, (t, next(self._order), copy, i, own, "get"))
            return
        heapq.heappush(self._events, (t + copy.steps[i][0], next(self._order), copy, i))

    def _end(self, copy: Copy, t: float) -> None:
        self._tell(copy, t)
        copy.end = t
        key = (copy.rank, copy.kind)
        self._free[key][copy.slot], self._busy[key][copy.slot] = t, False
        self._done.append(copy)
        self._start(*key)

    def _hold_return(self, k: int, t1: float, done: float) -> float:
        """COMPASS_PP_IPC_HOLD=1: when a fence enqueued at `t1` whose kernel
        ends at `done` returns: created in a hold, at its end at the earliest;
        destroyed (at its return) in one, at that one's end; and on."""
        timeline = self._timelines[k]
        ret = done
        held = timeline.hold_end(t1)
        if held is not None:
            ret = max(ret, held)
        for _ in range(256):
            held = timeline.hold_end(ret)
            if held is None or not held > ret:
                break
            ret = held
        return ret

    def advance(self, upto: float) -> None:
        while self._events and self._events[0][0] <= upto:
            event = heapq.heappop(self._events)
            if len(event) == 6:  # COMPASS_STORE_NIC_QUEUE: a get's start
                at, _, copy, i, own, _ = event
                copy.steps[i] = (self.start_price(copy.rank, at, own),) + copy.steps[i][1:]
                heapq.heappush(self._events, (at + copy.steps[i][0], next(self._order), copy, i))
                continue
            if len(event) == 5:  # COMPASS_PP_IPC_HOLD=1: a fence's return, decided
                at, _, copy, i, (t1, done, post) = event
                ret = self._hold_return(copy.rank, t1, done)
                if ret > at:  # held: decide again once every forward priced by then is in
                    heapq.heappush(self._events, (ret, next(self._order), copy, i, (t1, done, post)))
                    continue
                copy.waited += ret - done
                if self.counts is not None and ret > done:
                    self.counts["hold_waits"] += 1
                    self.counts["hold_wait_s"] += ret - done
                if copy.fence_rd and not ret > done:  # SAVE_PERKERNEL: an unheld fence's own cost
                    ret += copy.fence_rd
                if self.put_price is not None and copy.kind == "save" and post > 0:  # PUT_NIC
                    post = self.put_price(copy, i, ret, post)
                    copy.steps[i] = copy.steps[i][:2] + (post,)
                if self.on_window is not None and copy.kind == "save" and post > 0:
                    self.on_window(copy.rank, "put", ret, ret + post)
                if i + 1 < len(copy.steps):
                    self._push(copy, i + 1, ret + post)
                else:
                    self._end(copy, ret + post)
                continue
            t1, _, copy, i = event
            if copy.steps[i] is None:  # COMPASS_STORE_SAVE_PRESENCE=1: the window, decided at its start
                self.save_step(copy, i, t1)
                self._push(copy, i, t1)
                continue
            _, kernel, post = copy.steps[i]
            if kernel is None:
                end = t1 + post
            else:
                k = copy.rank
                first = copy.producer and i == next(
                    j for j, s in enumerate(copy.steps) if s[1] is not None
                )
                if self._launched:
                    ready = self._timelines[k].launched(t1)
                    if first:
                        ready = max(ready, self._timelines[k].launched(copy.handoff))
                else:
                    queued, run = self._timelines[k].terms(t1)
                    ready = queued - run + self._share[copy.kind] * run
                    if first:
                        ready = max(ready, self._timelines[k].terms(copy.handoff)[0])
                ready = max(ready, self._tail[k], t1)
                done = ready + kernel
                self._tail[k] = max(self._tail[k], done)
                copy.waited += ready - t1
                if self._holds:  # its fence's return, decided at its device end
                    heapq.heappush(self._events, (done, next(self._order), copy, i, (t1, done, post)))
                    continue
                if copy.fence_rd:  # SAVE_PERKERNEL: the fence's own record + destroy
                    done += copy.fence_rd
                if self.put_price is not None and copy.kind == "save" and post > 0:  # PUT_NIC
                    post = self.put_price(copy, i, done, post)
                    copy.steps[i] = copy.steps[i][:2] + (post,)
                end = done + post
                if self.on_window is not None and copy.kind == "save" and post > 0:
                    self.on_window(copy.rank, "put", done, end)
            if i + 1 < len(copy.steps):
                self._push(copy, i + 1, end)
            else:
                self._end(copy, end)

    def done(self) -> list:
        out, self._done = sorted(self._done, key=lambda c: c.end), []
        return out


def load_steps(law, window: int, chunks: int, fails_at: int | None) -> list:
    """A load's steps over `chunks` in windows of `window`: each window's get
    (per chunk), then its unpack kernel (per window); one failing at window
    `fails_at` stops after that window's get. The fixed term ends it."""
    fixed, per_chunk, per_window = law
    steps = []
    for w, first in enumerate(range(0, chunks, window)):
        n = min(window, chunks - first)
        if fails_at is not None and w == fails_at:
            steps.append((per_chunk * n, None, 0.0))
            break
        steps.append((per_chunk * n, per_window, 0.0))
    if steps:
        pre, kernel, post = steps[-1]
        steps[-1] = (pre, kernel, post + fixed)
    return steps


def save_steps(law, missing: list[int]) -> list:
    """A save's steps, a window each, `missing[w]` the chunks of window `w`
    the Store does not hold: its lookup (per window), then for a window with
    any, its pack kernel (per segment) and their put (per chunk). The fixed
    term ends it."""
    fixed, per_window, per_segment, per_chunk = law
    steps = [
        (per_window, per_segment, per_chunk * n) if n else (per_window, None, 0.0)
        for n in missing
    ]
    if steps:
        pre, kernel, post = steps[-1]
        steps[-1] = (pre, kernel, post + fixed)
    return steps


# -- the notes between stages ---------------------------------------------------

_NOTES: collections.deque = collections.deque()
_HELD: list = []  # ATOM's own kv_status messages a `drain` read first
_READ = None  # the head transport's own recv_kv_status
_SENT: list = []  # COMPASS_STORE_PP_REPORT=1: the head's sends, (t, requests, seq)
#: COMPASS_KV_CALL_NIC_STORE=1: the later stages' rank Store windows the head
#: decided and has not yet sent, by stage (`windows_out`, `_install_head`).
_WINDOWS_OUT: dict = {}


def windows_out(stage: int, kind: str, start: float, end: float) -> None:
    """``COMPASS_KV_CALL_NIC_STORE=1``: a Store window (``'get'`` / ``'put'``) of
    the rank on later stage `stage`'s NIC, to ride the next Store metadata the
    head sends."""
    _WINDOWS_OUT.setdefault(stage, []).append((kind, start, end))


def _windows_of(meta) -> dict | None:
    """The Store windows the head attached to `meta` (``compass_nic_windows``),
    which may hold them among a composite's (``metas``)."""
    w = getattr(meta, "compass_nic_windows", None)
    if w is not None:
        return w
    for sub in getattr(meta, "metas", None) or ():
        if (w := _windows_of(sub)) is not None:
            return w
    return None


def _loads_of(meta):
    """``COMPASS_HOST_LAUNCH_HEADS_POP``: the head's per-stage Store loads in service on the metadata `meta`, which may hold
    them among a composite's (``metas``); None without."""
    w = getattr(meta, "compass_store_loads", None)
    if w is not None:
        return w
    for sub in getattr(meta, "metas", None) or ():
        if (w := _loads_of(sub)) is not None:
            return w
    return None


def _seq_of(meta) -> int | None:
    """The head's number on the Store metadata in `meta`, which may hold it
    among a composite's (``metas``)."""
    seq = getattr(meta, "compass_stage_seq", None)
    if seq is not None:
        return seq
    for sub in getattr(meta, "metas", None) or ():
        if (seq := _seq_of(sub)) is not None:
            return seq
    return None


def install(engine) -> None:
    """Under the switch, on a pipelined prefill: the head reads the later
    stages' `StageNote` off its ``kv_status`` channel (`drain`), and a later
    stage sends one for each forward and each Store metadata it hands its
    worker. Nothing otherwise."""
    if not enabled():
        return
    transport = getattr(engine, "pp_transport", None)
    if transport is None:
        return
    if engine.pp_rank == 0:
        _install_head(transport)
    else:
        _install_stage(engine, transport)


def _install_head(transport) -> None:
    global _READ
    read = transport.recv_kv_status
    _READ = read
    if report_enabled():
        from atom.utils import clock

        rt, send = clock.installed(), transport.send_metadata

        def send_metadata(batch):
            meta = getattr(batch, "connector_meta_output", None)
            seq = _seq_of(meta) if meta is not None else None
            _SENT.append((rt.read_clock(), bool(getattr(batch, "req_ids", None)), seq))
            return send(batch)

        transport.send_metadata = send_metadata

    if note_at_price():
        # The head's own forwards join its stage's timeline at their price.
        from atom.compass.kv import connector

        def priced(reply) -> None:
            for watcher in list(connector.DEVICE_WATCHERS):
                take = getattr(watcher, "priced_forward", None)
                if take is not None:
                    take(window_of(reply))

        price_hook(priced)

    from atom.compass.kv import connector as kv_connector
    from atom.compass.kv.launch_heads import pop_on

    if pop_on():
        from atom.compass.kv import mooncake_store
        from atom.utils import clock as pop_clock

        pop_rt, pop_send = pop_clock.installed(), transport.send_metadata

        def send_metadata_loads(batch):
            # COMPASS_HOST_LAUNCH_HEADS_POP=1: every stage's rank Store loads in service now ride the metadata (as
            # compass_nic_windows do); a later stage's launch prices its own (`launch_heads.pop_price`).
            meta = getattr(batch, "connector_meta_output", None)
            if meta is not None:
                counts = mooncake_store.loads_by_stage(pop_rt.read_clock())
                if counts is not None:
                    meta.compass_store_loads = counts
            return pop_send(batch)

        transport.send_metadata = send_metadata_loads

    if kv_connector.call_nic_store_on():
        inner_send = transport.send_metadata

        def send_metadata_windows(batch):
            # COMPASS_KV_CALL_NIC_STORE=1: the later stages' rank Store windows decided
            # since the last send ride this metadata (as compass_stage_seq does); with
            # no metadata object they wait for the next send.
            meta = getattr(batch, "connector_meta_output", None)
            if meta is not None and _WINDOWS_OUT:
                meta.compass_nic_windows = {k: list(v) for k, v in _WINDOWS_OUT.items()}
                _WINDOWS_OUT.clear()
            return inner_send(batch)

        transport.send_metadata = send_metadata_windows

    def recv_kv_status(timeout_ms: int = 0):
        got, _HELD[:] = list(_HELD), []
        for pp_rank, output in read(timeout_ms=0 if got else timeout_ms):
            if isinstance(output, StageNote):
                _NOTES.append(output)
            else:
                got.append((pp_rank, output))
        return got

    transport.recv_kv_status = recv_kv_status


def drain() -> list:
    """The later stages' notes arrived so far, in arrival order; ATOM's own
    messages read with them wait for its next read."""
    if _READ is not None:
        for pp_rank, output in _READ(timeout_ms=0):
            if isinstance(output, StageNote):
                _NOTES.append(output)
            else:
                _HELD.append((pp_rank, output))
    notes = list(_NOTES)
    _NOTES.clear()
    return notes


def drain_sent() -> list:
    """``COMPASS_STORE_PP_REPORT=1``: the head's metadata sends since the last
    call, ``(t, requests, seq)``."""
    sent = list(_SENT)
    _SENT.clear()
    return sent


def _install_stage(engine, transport) -> None:
    from atom.utils import clock

    rt, rank, mgr = clock.installed(), engine.pp_rank, engine.runner_mgr
    if getattr(transport, "_kv_status_send", None) is None:
        raise ValueError(
            f"{ENV}=1: pipeline stage {rank} has no kv_status channel to the head, "
            "which then could not price its rank's copies"
        )
    inner = mgr.call_func

    def send(note: StageNote) -> None:
        if get_on:  # COMPASS_STORE_GET_NIC=1: the stage's P->D calls ride every note
            note = dataclasses.replace(note, pd=kv_connector.pd_note(note.t))
        transport._kv_status_send.send(pickle.dumps((rank, note)), copy=False)

    from atom.compass.kv import connector as kv_connector
    from atom.compass.kv.transfer import get_nic_on

    get_on = get_nic_on()

    at_price = note_at_price()
    if at_price:  # each forward's note at its price, not its return
        price_hook(lambda reply: send(StageNote(rank, rt.read_clock(), window=window_of(reply))))

    windows_on = kv_connector.call_nic_store_on()
    from atom.compass.kv.launch_heads import pop_on

    loads_on = pop_on()

    def call_func(func_name, *args, **kwargs):
        if loads_on and func_name == "process_kvconnector_output" and args:
            # COMPASS_HOST_LAUNCH_HEADS_POP=1: this stage's rank's Store loads in service, from the metadata the head sent.
            counts = _loads_of(args[0])
            if counts is not None and rank in counts:
                kv_connector.set_store_loads(counts[rank])
        if windows_on and func_name == "process_kvconnector_output" and args:
            # COMPASS_KV_CALL_NIC_STORE=1: this stage's rank's Store windows, known from
            # the metadata the head sent with them.
            w = _windows_of(args[0])
            if w and w.get(rank):
                kv_connector.add_store_windows(w[rank])
        if func_name == "process_kvconnector_output" and args:
            seq, t = _seq_of(args[0]), rt.read_clock()
            out = inner(func_name, *args, **kwargs)
            if seq is not None:
                send(StageNote(rank, t, seq=seq))
            return out
        out = inner(func_name, *args, **kwargs)
        if func_name == "forward" and not at_price:
            window = getattr(out, "device_window", None)
            if window is not None:
                send(StageNote(rank, rt.read_clock(), window=tuple(window)))
        return out

    mgr.call_func = call_func
