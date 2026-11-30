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

``COMPASS_STORE_GET_PD=1`` (opt-in, `GET_PD_ENV`, with this switch; unset,
nothing changes): a load's get of each window is priced at its floor times
``(1 + ov x OV + n x min(N, cap)) / norm[k]``, read where the window's get
starts: ``OV`` 1 when another load of the rank is in service, ``N`` the P->D
transfers in service on the NIC its stage shares with the rank
(`transfer.NicTransfers`: the head's own stage from its connector, a later
stage's from its notes, `StageNote.pd`). The entry states the coefficients
(``load_pd``: ``ov``, ``n``, ``cap``, ``norm``), fitted on the CAL alone: on
MiniMax-M3.1's cal2 c64/c120 (item 22's load replay), caladd1 xf and caladd3 lb
(#3720, item 50) a real get's time per chunk grows with the P->D transfers in
flight on its stage's NIC and with the rank's other load worker (LOSO held-out
MAE 46 vs 64 ms a load, better on all four segments); ``norm[k]`` is the rank's
mean multiplier over those CAL loads, so ``load[k]``'s per-chunk floor keeps its
CAL mean.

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
#: ``COMPASS_STORE_GET_PD=1`` (opt-in, with `ENV`): a load's get priced under
#: the P->D transfers on its stage's NIC (`get_multiplier`); the entry states
#: ``load_pd``.
GET_PD_ENV = "COMPASS_STORE_GET_PD"


def get_pd_enabled() -> bool:
    """Whether ``COMPASS_STORE_GET_PD=1`` is set in this process."""
    return os.environ.get(GET_PD_ENV, "0") == "1"


def get_multiplier(load_pd: dict, k: int, ov: int, n: int) -> float:
    """``(1 + ov x OV + n x min(N, cap)) / norm[k]``: rank `k`'s get floor's
    factor with another load of the rank in service (`ov` 1) and `n` P->D
    transfers in service on its stage's NIC."""
    return (1.0 + load_pd["ov"] * (1 if ov else 0) + load_pd["n"] * min(n, load_pd["cap"])) / load_pd["norm"][k]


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

    def report_at(self, s: int, t_end: float, now: float) -> float | None:
        """When stage `s`'s report of a load that ended at `t_end` reached the
        head, decided at `now`; None while the head cannot yet know."""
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
    #: ``COMPASS_STORE_GET_PD=1``: the stage's P->D transfer changes since its
    #: last note (`connector.drain_pd_delta`); None otherwise.
    pd: tuple | None = None


class StageTimeline:
    """One stage's forwards, as its host launched them and its device ran
    them, in launch order: each one's launch start and its device run
    ``[d0, d1]``, the device's waits for the stage before's tensors in it."""

    def __init__(self) -> None:
        self._l0: list[float] = []
        self._d0: list[float] = []
        self._d1: list[float] = []
        self._end: list[float] = []  # the latest device end so far

    def add(self, l0: float, l1: float, d0: float, d1: float) -> None:
        if self._l0 and l0 < self._l0[-1]:
            raise ValueError(
                f"a forward launched at {l0}, before one launched at {self._l0[-1]}: "
                "a stage launches its forwards in order"
            )
        self._l0.append(l0)
        self._d0.append(d0)
        self._d1.append(d1)
        self._end.append(max(d1, self._end[-1]) if self._end else d1)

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
    if get_pd_enabled():
        pd = terms.get("load_pd")
        if not (
            isinstance(pd, dict)
            and all(isinstance(pd.get(c), (int, float)) and 0.0 <= pd[c] < math.inf for c in ("ov", "n"))
            and isinstance(pd.get("cap"), int)
            and pd["cap"] > 0
            and isinstance(pd.get("norm"), list)
            and len(pd["norm"]) == world
            and all(isinstance(v, (int, float)) and v > 0 for v in pd["norm"])
        ):
            raise ValueError(
                f"{GET_PD_ENV}=1 prices a load's get under the P->D transfers on its "
                f"stage's NIC, and {FIELD}.load_pd is {pd!r}, not ov and n >= 0, a "
                f"positive cap and {world} positive norms"
            )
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
    #: ``COMPASS_STORE_GET_PD=1``: each window's get factor (`get_multiplier`).
    gets: list | None = None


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
    stand; `done` hands back the copies it ended, in end order."""

    def __init__(self, workers, timelines, share: dict) -> None:
        self._timelines, self._share = timelines, share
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
        # COMPASS_STORE_GET_PD=1: a load window's get factor, called as its
        # get starts with the rank, the time and whether another load of the
        # rank is in service (`StoreShell._get_scale`); None: the floor alone.
        self.get_scale = None
        # COMPASS_KV_SERVE_STORE_GETS=1: called with each load window's get as
        # it is decided, its rank, start and end (`StoreShell._record_get`);
        # None: nothing is called.
        self.on_get = None

    def __bool__(self) -> bool:
        return bool(self._events) or any(self._queues.values())

    def queue(self, copy: Copy) -> None:
        self._queues[(copy.rank, copy.kind)].append(copy)
        self._start(copy.rank, copy.kind)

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

    def _push(self, copy: Copy, i: int, t: float) -> None:
        """Step `i` of `copy`, starting at `t`: decided at its kernel's
        enqueue, ``pre`` later (a load's ``pre``, its window's get, times
        `get_scale` under ``COMPASS_STORE_GET_PD=1``)."""
        if self.get_scale is not None and copy.kind == "load":
            pre, kernel, post = copy.steps[i]
            ov = sum(self._busy[(copy.rank, "load")]) > 1
            m = self.get_scale(copy.rank, t, ov)
            copy.steps[i] = (pre * m, kernel, post)
            if copy.gets is None:
                copy.gets = []
            copy.gets.append(m)
        if self.on_get is not None and copy.kind == "load":
            self.on_get(copy.rank, t, t + copy.steps[i][0])
        heapq.heappush(self._events, (t + copy.steps[i][0], next(self._order), copy, i))

    def _end(self, copy: Copy, t: float) -> None:
        copy.end = t
        key = (copy.rank, copy.kind)
        self._free[key][copy.slot], self._busy[key][copy.slot] = t, False
        self._done.append(copy)
        self._start(*key)

    def advance(self, upto: float) -> None:
        while self._events and self._events[0][0] <= upto:
            t1, _, copy, i = heapq.heappop(self._events)
            _, kernel, post = copy.steps[i]
            if kernel is None:
                end = t1 + post
            else:
                k = copy.rank
                queued, run = self._timelines[k].terms(t1)
                ready = queued - run + self._share[copy.kind] * run
                if copy.producer and i == next(
                    j for j, s in enumerate(copy.steps) if s[1] is not None
                ):
                    ready = max(ready, self._timelines[k].terms(copy.handoff)[0])
                ready = max(ready, self._tail[k], t1)
                done = ready + kernel
                self._tail[k] = max(self._tail[k], done)
                copy.waited += ready - t1
                end = done + post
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
#: COMPASS_KV_SERVE_STORE_GETS=1: the later stages' rank gets the head decided
#: and has not yet sent, by stage (`gets_out`, `_install_head`).
_GETS_OUT: dict = {}


def gets_out(stage: int, start: float, end: float) -> None:
    """``COMPASS_KV_SERVE_STORE_GETS=1``: a get of the rank on later stage
    `stage`'s NIC, to ride the next Store metadata the head sends."""
    _GETS_OUT.setdefault(stage, []).append((start, end))


def _gets_of(meta) -> dict | None:
    """The gets the head attached to `meta` (``compass_gets``), which may hold
    them among a composite's (``metas``)."""
    gets = getattr(meta, "compass_gets", None)
    if gets is not None:
        return gets
    for sub in getattr(meta, "metas", None) or ():
        if (gets := _gets_of(sub)) is not None:
            return gets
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
    from atom.compass.kv import connector

    if connector.serve_store_gets():
        inner_send = transport.send_metadata

        def send_metadata_gets(batch):
            # COMPASS_KV_SERVE_STORE_GETS=1: the later stages' rank gets decided
            # since the last send ride this metadata (as compass_stage_seq does);
            # with no metadata object they wait for the next send.
            meta = getattr(batch, "connector_meta_output", None)
            if meta is not None and _GETS_OUT:
                meta.compass_gets = {k: list(v) for k, v in _GETS_OUT.items()}
                _GETS_OUT.clear()
            return inner_send(batch)

        transport.send_metadata = send_metadata_gets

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
        transport._kv_status_send.send(pickle.dumps((rank, note)), copy=False)

    from atom.compass.kv import connector as kv_connector

    gets_on = kv_connector.serve_store_gets()

    def call_func(func_name, *args, **kwargs):
        if gets_on and func_name == "process_kvconnector_output" and args:
            # COMPASS_KV_SERVE_STORE_GETS=1: this stage's rank's gets, known
            # from the metadata the head sent with them. (`kv_connector`: the
            # name `connector` is local to this function below.)
            gets = _gets_of(args[0])
            if gets and gets.get(rank):
                kv_connector.add_gets(gets[rank])
        if func_name == "process_kvconnector_output" and args:
            seq, t = _seq_of(args[0]), rt.read_clock()
            out = inner(func_name, *args, **kwargs)
            if seq is not None:
                send(StageNote(rank, t, seq=seq))
            return out
        out = inner(func_name, *args, **kwargs)
        if func_name == "forward":
            window = getattr(out, "device_window", None)
            if window is not None:
                pd = None
                if get_pd_enabled():
                    from atom.compass.kv import connector

                    pd = tuple(connector.drain_pd_delta()) or None
                send(StageNote(rank, rt.read_clock(), window=tuple(window), pd=pd))
        return out

    mgr.call_func = call_func
