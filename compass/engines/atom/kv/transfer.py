# SPDX-License-Identifier: MIT
"""How ATOM's KV writes share a NIC and are served, on the link model of
`compass.cost.kv_transfer`.

Writes on different links do not contend, unless the link states a NIC's
bandwidth (`nic_bandwidth_bytes_per_s`, opt-in): then the writes into one NIC
share it (`SharedNic`), each rank pair's first write still paying the setup. On
a recorded 1P1D run at c=256 (#3720), a write alone on its D rank's NIC moved
7.9 GB/s and two to five at once 5.7 to 3.1 GB/s each, whatever the prefill
rank's other writes or forwards did: one write is held to the link's rate,
several share a NIC's ~12 GB/s.

A link that states the ``serve_*`` fields (opt-in, `ServeModel`) prices a
pipelined prefill's writes where they are served: each stage times its own
layers' writes on its own device's queue (`StageServe`, `DeviceQueue`), each
write's calls gathered behind the forwards its host had enqueued, and tells
decode when they are done; nothing then rides a `Link`.

Under ``COMPASS_KV_SERIAL_SLOTS=1`` one more opt-in switch prices a send
worker's calls one by one (`settle_serial`; unset, nothing changes):
``COMPASS_KV_CALL_GAP=1`` holds each non-final call's successor back by the
worker's per-call Python gap, which grows with the stage's write tasks in
service (`CallLaw.gap`). Its numbers are read from the file
``COMPASS_KV_CALL_LAW`` names (#3720).

Under the run-file key ``serve_lead`` (D3.9) a serving stage promises decode
no write-done before its open transfers' least ends (`StageServe.least_end`,
`SerialServe.least_end`), each at least its write request's arrival plus the
serving model's least notice (`serve_least_notice_s`; the least over every mode
from the run file alone, `least_notice_s`, is what the topology declares).

Nothing in this module imports the engine or a tensor library. Reaching it
through the package around it is not the same import: `compass.engines.atom.kv` loads
the connector beside it, and that brings the engine's connector interface, its
factory, and whatever those pull in.
None of it is a tensor library and none of it is a device runtime, so the
arithmetic still runs where no driver does -- which is the property worth
having, and it is not a bare import of this file.
"""

from __future__ import annotations

import bisect
import copy
import dataclasses
import heapq
import itertools
import math
import os
from dataclasses import dataclass

from compass.core.switches import switch_on
from compass.cost.json_file import finite
from compass.cost.kv_transfer import Link, ServeModel, TransferModel


def _number(path: str, name: str, v) -> float:
    """`v`, the law file's `name`, as a float; infinity and nan pass."""
    if isinstance(v, int) and not finite(v):
        raise ValueError(f"{path}: the law's {name} is an integer too large for a float")
    return float(v)


class DeviceQueue:
    """One prefill stage's forwards, as its host enqueued them and its device
    ran them: each forward's launch ``[l0, l1]``, over which its host enqueues
    its work, and its device's ``[d0, d1]``, added in launch order.

    The queue holds the device's work, not its waits: a forward runs its
    ``d1 - d0`` from the later of its launch's start and the previous
    forward's end in the queue, as a record's chained device runs do (a
    forward's launch event, then its busy time). A simulated window's device
    start also waits for the stage before's tensors (`pp_send`'s release),
    while the device runs nothing a gather would queue behind: counted, it
    reads as a backlog of the pipeline's lag, which on MiniMax-M3.1's CAL
    c120 sim made the transfers over 2 GB take 1.9 s at p50 for the
    record's 0.97 (#3720).

    `reached(e)` is when the device has run the work the host had enqueued by
    `e`: the last forward launched by then, all of it once its launch has
    ended, inside its launch the share enqueued so far; `e` itself where the
    device has caught up, or before any forward."""

    def __init__(self) -> None:
        self._starts: list[float] = []
        self._windows: list[tuple[float, float, float, float]] = []

    def add(self, l0: float, l1: float, d0: float, d1: float) -> None:
        if self._starts and l0 < self._starts[-1]:
            raise ValueError(
                f"a forward launched at {l0}, before one launched at "
                f"{self._starts[-1]}: a stage launches its forwards in order"
            )
        start = max(l0, self._windows[-1][3]) if self._windows else l0
        self._starts.append(l0)
        self._windows.append((l0, l1, start, start + max(0.0, d1 - d0)))

    def reached(self, e: float) -> float:
        i = bisect.bisect_right(self._starts, e) - 1
        if i < 0:
            return e
        l0, l1, d0, d1 = self._windows[i]
        at = d1 if e >= l1 or l1 <= l0 else d0 + (e - l0) / (l1 - l0) * (d1 - d0)
        return max(at, e)

    def forget_before(self, e: float) -> None:
        """Drop the forwards no ask at `e` or later reads: all but the last
        launched by `e`."""
        i = bisect.bisect_right(self._starts, e) - 1
        if i > 0:
            del self._starts[:i], self._windows[:i]


class StageServe:
    """One prefill stage's writes of one transfer of `nbytes`, arriving at
    `a`, served by `ServeModel` on the stage's `DeviceQueue`.

    `advance(now, queue)` decides every call asked by `now`, whose gather
    depends only on the forwards launched by then, and returns the transfer's
    end on this stage once its last call is decided: its time is then fixed,
    though it may lie past `now`."""

    def __init__(self, serve: ServeModel, a: float, nbytes: int) -> None:
        self.serve, self.a = serve, a
        per = nbytes / serve.writes
        self.n = serve.calls(per)
        # Each write's [next ask, bytes left, first call yet to go].
        self.writes = [
            [a + j * serve.stagger_s / self.n, float(per), True]
            for j in range(serve.writes)
        ]
        self.done: float | None = a if nbytes <= 0 else None
        # The write request's arrival: `a`, or before it where the send pool
        # started the transfer later (the connector's ``_pool_start`` sets it).
        self.arrival = a

    def next_ask(self) -> float:
        """The earliest call not yet decided."""
        return min(w[0] for w in self.writes if w[1] > 0)

    def _least_calls(self, start: float, left: float, call: float, rate: float, gap: float) -> float:
        """The least end of a write's remaining calls from `start`, its next
        call's earliest start, `left` bytes to move: each call `call` and its
        bytes at `rate`, `gap` between two. `ServeModel.calls` counts no more
        calls than chunks of `left` take: a quotient of a whole number of
        chunks rounds to it, never past."""
        k = self.serve.calls(left)
        return start + k * call + left / rate + (k - 1) * gap

    def least_end(self, law: CallLaw | None = None) -> float:
        """``serve_lead`` (D3.9 decision 2): the least time this transfer's
        write-done can be due, `advance`'s end, the latest write's. A write
        decided counts at its end; one not, at its next undecided call's ask
        plus the least its remaining calls take: every wait 0 (the device's
        share of its backlog, a worker's queue ahead), a first call's gather
        (``gather_s + gather_one_s / calls``), each call ``call_s`` and its
        bytes at ``call_bandwidth_bytes_per_s``, and with `law`
        (`SerialServe.decide` under `CALL_GAP`) the law's gap at one task
        between two, the write itself in service at each. The transfer's
        end once decided.

        No decision lowers it, in exact arithmetic: a call is decided at its
        ask (or, at a forward's price, before it), its wait at least 0, its
        gather and price as above, and the next ask follows its end by at
        least the least gap, the bytes left down by its own. Its float sums
        may round it an ulp either way, which its user's
        `NOTICE_SLACK_S` covers."""
        if self.done is not None:
            return self.done
        s = self.serve
        gap = law.gap(1) if law is not None else 0.0
        head = s.gather_s + s.gather_one_s / self.n
        call, rate = s.call_s, s.call_bandwidth_bytes_per_s
        return max(
            self._least_calls(w[0] + (head if w[2] else 0.0), w[1], call, rate, gap) if w[1] > 0 else w[0]
            for w in self.writes
        )

    def advance(self, now: float, queue: DeviceQueue) -> float | None:
        s = self.serve
        if self.done is not None:
            return self.done
        for w in self.writes:
            while w[1] > 0 and w[0] <= now:
                e = w[0]
                wait = s.device_wait * (queue.reached(e) - e)
                first = s.gather_s + s.gather_one_s / self.n if w[2] else 0.0
                moved = min(float(s.chunk_bytes), w[1])
                w[0] = e + wait + first + s.call_s + moved / s.call_bandwidth_bytes_per_s
                w[1] -= moved
                w[2] = False
        if any(w[1] > 0 for w in self.writes):
            return None
        self.done = max(w[0] for w in self.writes)
        return self.done

def pool_starts(waiting, cap: int, writes: int, held: int, bound: float, ends, floor: float, strict: bool = False):
    """``COMPASS_KV_SEND_POOL=1`` (`connector.SEND_POOL`): which of the write
    requests `waiting` (``(arrival, item)``, in arrival order) start on a send
    pool of `cap` tasks, and when. Each takes `writes` tasks and starts at the
    earliest time from its arrival and the previous start (`floor`; the pool
    is one FIFO) at which they fit beside the tasks of the transfers started
    before it: `held` of undecided ones, in service throughout, and each
    decided one's ``(end, tasks)`` of `ends` until its end. One that must wait
    for decided ends starts no later than `bound`, the earliest an undecided
    transfer could end, so that end cannot move it; the first that cannot start
    stops the rest. With `strict` (``COMPASS_KV_SERIAL_SLOTS=1``, which hands
    each write to a worker by the idle order at its start) no request starts
    past `bound` at all, as an undecided write ending before it would change
    that order. Returns
    ``([(item, start, tasks in service)], floor)``."""
    out = []
    for a, item in waiting:
        t = max(a, floor)
        live = sorted(e for e in ends if e[0] > t)
        busy = held + sum(w for _, w in live)
        i = 0
        while busy + writes > cap and i < len(live):
            t, busy, i = max(t, live[i][0]), busy - live[i][1], i + 1
        if busy + writes > cap or (t > bound if strict else (t > max(a, floor) and t > bound)):
            break  # full until an undecided transfer ends, or it might end before t
        busy = held + sum(w for e, w in live if e > t)
        out.append((item, t, busy + writes))
        floor, held, bound = t, held + writes, min(bound, t)  # the new one is undecided from its start
    return out, floor


#: ``COMPASS_KV_SERIAL_SLOTS=1``: a staging slot's wait above which the gap
#: before its RDMA call counts as long, in ms (the record's analysis bar, #3720).
LONG_GAP_MS = 20


class SendWorkers:
    """``COMPASS_KV_SERIAL_SLOTS=1`` (`connector.SERIAL_SLOTS`): one serving
    stage's send executor, its threads as CPython 3.12 runs a
    ``ThreadPoolExecutor`` of `cap` workers (ATOM's ``mooncake-send-worker``).

    A thread is created only when a task is submitted and no idle one is left
    (``_adjust_thread_count``: ``_idle_semaphore.acquire(timeout=0)``, then
    ``prefix_<n>``, `n` the threads so far), so worker `n` is the `n`-th
    created. An idle worker waits in ``_queue.SimpleQueue.get`` on the queue's
    one lock, a POSIX semaphore: the waiters wake one at a time in the order
    they began to wait, and after the last task of a drain the taker's release
    wakes the next waiter once, which finds the queue empty and waits again
    at the tail (``_queuemodule.c`` put / get; on the image's CPython 3.12.3 a
    burst of `k` tasks went to the `k` longest-waiting workers and the next
    task to the one after the next, 45 trials of 45). A worker that ends its
    task waits from its end. Tasks submitted together form one drain. The
    wake latency is taken as nil, so no ending worker steals a task (the
    record's GIL makes that happen; not modelled)."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.ends: list[float] = []  # each thread's current task's end, inf while undecided
        self.keys: list[tuple] = []  # when (and in what order) it began to wait
        self._seq = itertools.count()

    def take(self, t: float, k: int) -> tuple[list[int], list[int]]:
        """`k` tasks submitted together at `t`: the workers that run them, in
        submission order, and those created for them. Every worker whose task
        ends by `t` must be decided (`free`)."""
        idle = sorted((self.keys[i], i) for i, e in enumerate(self.ends) if e <= t)
        got = [i for _, i in idle[:k]]
        created = []
        while len(got) < k:
            if len(self.ends) >= self.cap:
                raise ValueError(
                    f"{k} send tasks at {t} on a pool of {self.cap} threads with "
                    f"{len(idle)} idle: the pool's start counted no room"
                )
            created.append(len(self.ends))
            got.append(len(self.ends))
            self.ends.append(math.inf)
            self.keys.append((t, next(self._seq)))
        for i in got:
            self.ends[i] = math.inf
        if len(idle) > k:  # woken once by the last taker's release: waits again at the tail
            self.keys[idle[k][1]] = (t, next(self._seq))
        return got, created

    def free(self, i: int, end: float) -> None:
        """Worker `i`'s task, decided, ends at `end`; it waits from then."""
        self.ends[i] = end
        self.keys[i] = (end, next(self._seq))


class SerialServe(StageServe):
    """``COMPASS_KV_SERIAL_SLOTS=1``: a `StageServe` whose write ``j`` runs on
    send worker ``workers[j]``. Each of its calls is one staging slot, gathered
    on the worker's stream and synchronized before its RDMA call
    (``_write_staging_slot``); on a worker of `serial`, whose stream shares the
    compute stream's hardware queue, the gather runs once the device has run
    all the work its host had queued by the call's ask, ``launched(e) - e``
    (`stage_stream.StageTimeline.launched`, the complete view), and on any
    other worker at once. `ServeModel.device_wait` is not read."""

    #: ``COMPASS_KV_HELPER_HOST=1`` (`helper_host.HelperHost`): the stage's helper-host law, set by the connector with
    #: ``hh_b`` (each write's B, the worker's time past its write-done); None: unset, nothing is read.
    hh = None

    def __init__(self, serve: ServeModel, a: float, nbytes: int, workers, serial, launched) -> None:
        super().__init__(serve, a, nbytes)
        self.workers = list(workers)
        self.serial = [w in serial for w in self.workers]
        self.launched = launched
        n = len(self.writes)
        self.waited = [0.0] * n  # each write's seconds waiting on the queue ahead
        self.long = [0] * n  # its calls after the first whose wait is over LONG_GAP_MS
        self.calls = [0] * n
        self.freed = [False] * n
        # `settle_serial` / `settle_ps` (COMPASS_KV_CALL_GAP / COMPASS_KV_CALL_NIC_PS): each write's seconds of
        # per-call gaps, the sum of the tasks in service read at its gaps, and of the calls on the NIC counted at
        # its calls' posts (`settle_ps`).
        self.gapped = [0.0] * n
        self.wsum = [0] * n
        self.nsum = [0] * n

    def notice_at(self) -> float:
        """``COMPASS_KV_HELPER_HOST=1``: when the transfer's write-done leaves -- each write's end less its B (the worker
        frees B after its write-done), the latest of them; the transfer's end (`done`) is the latest worker free."""
        return max(w[0] - b for w, b in zip(self.writes, self.hh_b))

    def least_end(self, law: CallLaw | None = None, nic: NicPS | None = None) -> float:
        """``serve_lead`` (D3.9 decision 2): the least time this transfer's write-done can be due. Without `nic`,
        `StageServe.least_end`: `advance` and `settle_serial` (`decide`, with the call law's gap: `law`) price the
        calls alike. With `nic` (`CALL_NIC_PS`), as `settle_ps` prices them: each write not decided from the earliest
        post its next call can have -- on the wire, its post; asked and not yet posted (``nic.pend``), its ready time
        or post; else its ask plus, on its first call, the gather and the helper host's least head
        (`helper_host.HelperHost.least`, which may be negative) -- each remaining call ending no sooner than
        ``call_ps_c0_s`` and its bytes at the solo rate past its post (a fair share is no faster, and a call learned
        late joins the fluid with no more moved than that rate gives), the next asked the least gap after (`law`'s at
        one task, the helper host's at m 1: `settle_ps` reads m at least 1), the write-done the helper host's least A
        (``tail_a_s``) past the last. A write decided counts at its write-done, its end less its B (`notice_at`).

        No decision lowers it, in exact arithmetic: a ready time is its ask plus a wait of at least 0, the gather and
        a head of at least the least; a post is no sooner than its ready time; an end no sooner than its post plus
        the above; a write-done no sooner than its last end plus the least A. The fluid's float sums round an end by
        far less than its user's `NOTICE_SLACK_S`."""
        hh = self.hh
        if nic is None:
            return super().least_end(law)
        if self.done is not None:
            return self.done if hh is None else self.notice_at()
        s, ps = self.serve, nic.law
        gap = 0.0 if law is None else (law.gap(1) if hh is None else hh.gap(1))
        head = s.gather_s + s.gather_one_s / self.n + (0.0 if hh is None else hh.least("head_excess_s", self.n))
        tail = 0.0 if hh is None else hh.least("tail_a_s", self.n)
        out = -math.inf
        for j, w in enumerate(self.writes):
            if w[1] <= 0:
                out = max(out, w[0] if hh is None else w[0] - self.hh_b[j])
                continue
            seq, pend = nic.where.get((id(self), j)), nic.pend.get((id(self), j))
            if seq is not None:
                start = nic.flows[seq][2]
            elif pend is not None:
                start = pend[1]
            else:
                start = w[0] + (head if w[2] else 0.0)
            out = max(out, self._least_calls(start, w[1], ps.call_ps_c0_s, ps.call_ps_solo_bytes_per_s, gap) + tail)
        return out

    def advance(self, now: float, queue=None, before: bool = False) -> float | None:
        """Decide every call asked by `now` (before it, with `before`)."""
        s = self.serve
        if self.done is not None:
            return self.done
        for j, w in enumerate(self.writes):
            while w[1] > 0 and (w[0] < now if before else w[0] <= now):
                e = w[0]
                wait = max(0.0, self.launched(e) - e) if self.serial[j] else 0.0
                first = s.gather_s + s.gather_one_s / self.n if w[2] else 0.0
                moved = min(float(s.chunk_bytes), w[1])
                w[0] = e + wait + first + s.call_s + moved / s.call_bandwidth_bytes_per_s
                w[1] -= moved
                if not w[2] and wait * 1e3 > LONG_GAP_MS:
                    self.long[j] += 1
                w[2] = False
                self.waited[j] += wait
                self.calls[j] += 1
        if any(w[1] > 0 for w in self.writes):
            return None
        self.done = max(w[0] for w in self.writes)
        return self.done

    def ended(self) -> list:
        """The writes decided since the last call, each ``(j, end)``."""
        out = []
        for j, w in enumerate(self.writes):
            if w[1] <= 0 and not self.freed[j]:
                self.freed[j] = True
                out.append((j, w[0]))
        return out

    def open_asks(self) -> list:
        """The next ask of each write not yet decided."""
        return [w[0] for w in self.writes if w[1] > 0]

    def call_start(self, j: int) -> float:
        """When write `j`'s next call (asked at its next ask) starts its RDMA
        post: after its worker's wait and, on the write's first call, the
        gather -- known at the ask, as `advance` prices it."""
        s, w = self.serve, self.writes[j]
        e = w[0]
        wait = max(0.0, self.launched(e) - e) if self.serial[j] else 0.0
        return e + wait + (s.gather_s + s.gather_one_s / self.n if w[2] else 0.0)

    def decide(self, j: int, law, tasks_at) -> tuple:
        """`settle_serial`: decide write `j`'s next call as `advance` does, its
        wait, gather and the serve model's call price unchanged; with
        `tasks_at` (call gap) a call that leaves bytes asks the next
        ``law.gap(tasks_at(end))`` after its end, `tasks_at` the stage's write
        tasks in service then. Returns the call's RDMA span ``(start, end)``."""
        s, w = self.serve, self.writes[j]
        e = w[0]
        wait = max(0.0, self.launched(e) - e) if self.serial[j] else 0.0
        first = s.gather_s + s.gather_one_s / self.n if w[2] else 0.0
        moved = min(float(s.chunk_bytes), w[1])
        start = e + wait + first
        end = start + s.call_s + moved / s.call_bandwidth_bytes_per_s
        w[1] -= moved
        w[0] = end
        if tasks_at is not None and w[1] > 0:
            tasks = tasks_at(end)
            g = law.gap(tasks)
            w[0] = end + g
            self.gapped[j] += g
            self.wsum[j] += tasks
        if not w[2] and wait * 1e3 > LONG_GAP_MS:
            self.long[j] += 1
        w[2] = False
        self.waited[j] += wait
        self.calls[j] += 1
        return start, end


#: ``COMPASS_KV_CALL_GAP=1`` (opt-in, under ``COMPASS_KV_SERIAL_SLOTS=1``; unset
#: or 0, nothing changes; #3720): between two RDMA calls of one write
#: ATOM's send worker runs Python under its process's GIL -- the next staging
#: slot, ``gather_units``' launches, the descriptors, the pybind list
#: conversion into ``batch_transfer_sync_write`` and the READY notice
#: (mooncake_connector ``_execute_staged_transfer`` / ``_write_staging_slot``
#: / ``_rdma_write``), shared with the stage's other send workers. Each call
#: that leaves bytes asks the next `CallLaw.gap` of the stage's write tasks in
#: service at its end after it ends (g0 + g1 x S(w), S the host launch-pool
#: law's shape at its own fitted K / c1 / c2, `fit.launch_pool`).
CALL_GAP = "COMPASS_KV_CALL_GAP"
#: The JSON file the call switches read their law from (`CallLaw.load`).
CALL_LAW = "COMPASS_KV_CALL_LAW"
#: ``serve_lead`` (D3.9): the run-file key holding the content of the law file `CALL_LAW` names in the prefill
#: instances' variables, as the run is built (`compass.engines.atom.drive.runfile.call_law`), from which the
#: declared least notice reads the law modes' terms (`least_notice_s`); a serving stage reading another refuses
#: (the connector's ``_standing_setup``).
CALL_LAW_KEY = "kv_call_law"


def call_gap_on() -> bool:
    """`CALL_GAP` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(CALL_GAP)


@dataclass(frozen=True, slots=True)
class CallLaw:
    """`CALL_GAP`: a send worker's per-call law, every field in seconds, read
    from the ``law`` object of the file `CALL_LAW` names (`load`; all fields
    stated or refused; other fields of the object are not read).

    ``gap(w) = gap_g0_s + gap_g1_s x (gap_c1_s w + gap_c2_s w^2) / gap_k_s``;
    ``call_c0_s`` is a call's fixed part (`connector.notice_take_every`). On
    MiniMax-M3.1's CAL records (#3720; 10 folds) the gap
    was 0.38 + 0.27 x S(w) ms and a lone 8 MiB call's fixed part 0.222 ms."""

    gap_g0_s: float
    gap_g1_s: float
    gap_k_s: float
    gap_c1_s: float
    gap_c2_s: float
    call_c0_s: float

    def __post_init__(self) -> None:
        if min(self.gap_g0_s, self.gap_g1_s, self.gap_c1_s, self.gap_c2_s, self.call_c0_s) < 0:
            raise ValueError("a call law's seconds must not be negative")
        if self.gap_k_s <= 0:
            raise ValueError("a call law's gap_k_s must be positive")

    @classmethod
    def load(cls, path: str) -> CallLaw:
        """The law in the JSON file at `path` (its ``law`` object)."""
        import json

        with open(path) as f:
            return cls.from_doc(json.load(f), path)

    @classmethod
    def from_doc(cls, doc, where: str) -> CallLaw:
        """The law in `doc`, a law file's content (its ``law`` object), as `load` reads it; `where` names it in a
        refusal (the file, or the run file's `CALL_LAW_KEY`)."""
        law = doc.get("law") if isinstance(doc, dict) else None
        if not isinstance(law, dict):
            raise ValueError(f"{where} holds no 'law' object")  # noqa: TRY004 - a refusal of a law
        names = [f.name for f in dataclasses.fields(cls)]
        if missing := [n for n in names if not isinstance(law.get(n), (int, float))]:
            raise ValueError(f"{where}: the call law states no {', '.join(missing)}")
        return cls(**{n: _number(where, n, law[n]) for n in names})

    def gap(self, w: int) -> float:
        """The per-call gap with `w` write tasks in service."""
        return self.gap_g0_s + self.gap_g1_s * (self.gap_c1_s * w + self.gap_c2_s * w * w) / self.gap_k_s


class Wire:
    """Spans ``(start, end)`` counted at an instant: those with ``start <= t <
    end``, from two sorted lists. `forget_before(floor)` drops the spans ended
    before `floor`, exact for any later count."""

    def __init__(self) -> None:
        self._s: list[float] = []
        self._e: list[float] = []
        self.ver = 0  # changes counted (`add`, `forget_before`): `NicPS.next_end`'s cache reads it

    def add(self, start: float, end: float) -> None:
        bisect.insort(self._s, start)
        bisect.insort(self._e, end)
        self.ver += 1

    def count(self, t: float) -> int:
        return bisect.bisect_right(self._s, t) - bisect.bisect_right(self._e, t)

    def copy(self) -> Wire:
        """A copy, counting as this one does until either changes."""
        w = Wire()
        w._s, w._e = list(self._s), list(self._e)
        return w

    def forget_before(self, floor: float) -> None:
        # The m spans ended before floor started before it too, so the m
        # earliest starts are all before it: dropping both leaves every count
        # at floor or later as it was.
        m = bisect.bisect_left(self._e, floor)
        del self._e[:m], self._s[:m]
        self.ver += 1

    def __len__(self) -> int:
        return len(self._e)


def settle_serial(jobs, until: float, before: bool, law: CallLaw, gap: bool, spans: Wire, cap: int,
                  first: tuple | None = None) -> float | None:
    """`CALL_GAP`: decide every call asked by `until` (before it, with
    `before`) of one stage's `SerialServe` jobs, across them in the order
    their RDMA posts start (`SerialServe.call_start`; ties by job, then
    write), each by `SerialServe.decide`: its worker's wait and its bytes as
    `SerialServe.advance` prices them, the next call's gap from the stage's
    write tasks in service at its end, capped at the pool's `cap`: the writes
    started and not decided, and the decided ones until their ends (`spans`).
    A call is decided once, when asked: one asked later is not counted.

    With `first`, ``(after, writes)`` (`first_done`), it stops once no call
    left can end before the earliest transfer end past `after` it has decided
    -- with `writes`, the earliest write end -- and returns it (``inf`` for
    none); None otherwise."""

    def tasks(t: float) -> int:
        live = sum(1 for job in jobs if job.a <= t for w in job.writes if w[1] > 0)
        return min(cap, live + spans.count(t))

    heap: list = []

    def push(i: int, j: int) -> None:
        job = jobs[i]
        w = job.writes[j]
        if w[1] > 0 and (w[0] < until if before else w[0] <= until):
            heapq.heappush(heap, (job.call_start(j), i, j))

    for i, job in enumerate(jobs):
        if job.done is None:
            for j in range(len(job.writes)):
                push(i, j)
    best = math.inf
    while heap:
        key, i, j = heapq.heappop(heap)
        if first is not None and key >= best:
            break  # it and every call after it start, so end, at or past `best`
        job = jobs[i]
        start, end = job.decide(j, law, tasks if gap else None)
        if job.writes[j][1] <= 0:
            spans.add(job.a, end)
            if first is not None:
                after, writes = first
                if writes:
                    done = end
                elif all(w[1] <= 0 for w in job.writes):
                    done = max(w[0] for w in job.writes)
                else:
                    done = math.inf
                if after < done < best:
                    best = done
        else:
            push(i, j)
    return best if first is not None else None


#: ``COMPASS_KV_CALL_NIC_PS=1`` (opt-in, under ``COMPASS_KV_SERIAL_SLOTS=1`` and
#: ``COMPASS_KV_CALL_GAP=1``; unset or 0, nothing changes; #3720): a
#: serving stage's NIC (stage k's P->D writes go out on rdma<k> only) is shared as a
#: fair-share fluid by the calls on it. After `PSLaw.call_ps_c0_s` a call moves its
#: bytes at ``min(R, C / (n_pd + pg n_get + pp n_put))``, ``n_pd`` the stage's calls
#: on the wire, itself included, ``n_get`` / ``n_put`` its rank's Store get / put
#: windows in flight (`NicPS.gets` / `NicPS.puts`, empty unless the Store reports
#: them); the rate is re-read whenever that set changes, so a call that starts
#: later slows the ones already on the wire. The stage's call issues pass one FIFO
#: token held `PSLaw.call_ps_issue_hold_s` each (the send workers' per-call
#: GIL-held Python): a call asked at the same time as another's issue posts after
#: it. On MiniMax-M3.1's CAL records (#3720) two
#: equal calls posted within 20 us moved together to c0 + 2b / ~26 GB/s and ended
#: together (fair share, not FIFO), and a completion beside another raised the
#: next post by ~0.15 ms (p50); with the gap law kept, the fluid at C 30 GB/s, a
#: get weighing 1.5 calls and a put 0.5, and the token at 0.15 ms reproduced the
#: records' calls, writes in service, spans and calls on the wire where a
#: start-fixed share under-priced the calls at c160 and an unserialized
#: fluid moved the calls in lock-step (twice the real calls on the wire).
CALL_NIC_PS = "COMPASS_KV_CALL_NIC_PS"


def call_nic_ps_on() -> bool:
    """`CALL_NIC_PS` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(CALL_NIC_PS)


@dataclass(frozen=True, slots=True)
class PSLaw:
    """`CALL_NIC_PS`: the stage NIC's fair-share law, read from the ``law`` object of
    the file `CALL_LAW` names (`load`; every field stated or refused): a call's
    fixed part ``call_ps_c0_s``, a lone call's rate ``call_ps_solo_bytes_per_s``
    (R), the NIC's capacity ``call_ps_nic_bytes_per_s`` (C), the weight of one of
    the rank's Store get / put windows in the share (``call_ps_get_weight`` /
    ``call_ps_put_weight``) and the issue token's hold ``call_ps_issue_hold_s``."""

    call_ps_c0_s: float
    call_ps_solo_bytes_per_s: float
    call_ps_nic_bytes_per_s: float
    call_ps_get_weight: float
    call_ps_put_weight: float
    call_ps_issue_hold_s: float

    def __post_init__(self) -> None:
        if min(self.call_ps_c0_s, self.call_ps_get_weight, self.call_ps_put_weight, self.call_ps_issue_hold_s) < 0:
            raise ValueError("a fair-share law's seconds and weights must not be negative")
        if self.call_ps_solo_bytes_per_s <= 0 or self.call_ps_nic_bytes_per_s <= 0:
            raise ValueError("a fair-share law's rates must be positive")

    @classmethod
    def load(cls, path: str) -> PSLaw:
        """The law in the JSON file at `path` (its ``law`` object)."""
        import json

        with open(path) as f:
            return cls.from_doc(json.load(f), path)

    @classmethod
    def from_doc(cls, doc, where: str) -> PSLaw:
        """The law in `doc`, a law file's content (its ``law`` object), as `load` reads it; `where` names it in a
        refusal (the file, or the run file's `CALL_LAW_KEY`)."""
        law = doc.get("law") if isinstance(doc, dict) else None
        if not isinstance(law, dict):
            raise ValueError(f"{where} holds no 'law' object")  # noqa: TRY004 - a refusal of a law
        names = [f.name for f in dataclasses.fields(cls)]
        if missing := [n for n in names if not isinstance(law.get(n), (int, float))]:
            raise ValueError(f"{where}: the fair-share law states no {', '.join(missing)}")
        return cls(**{n: _number(where, n, law[n]) for n in names})

    def rate(self, calls: int, gets: int = 0, puts: int = 0) -> float:
        """Each call's bytes per second with `calls` calls (itself included) and
        `gets` / `puts` Store windows on the NIC."""
        w = calls + self.call_ps_get_weight * gets + self.call_ps_put_weight * puts
        if w <= 0:
            return self.call_ps_solo_bytes_per_s
        return min(self.call_ps_solo_bytes_per_s, self.call_ps_nic_bytes_per_s / w)


class NicPS:
    """`CALL_NIC_PS`: one serving stage's NIC as a fluid. `flows`: the calls on the
    wire, by post order, each ``[bytes left, bytes start, start, job, write,
    bytes]`` (its bytes start moving after the law's fixed part); `tl`: the time
    the fluid has run to; `token`: when the issue token is next free; `gets` /
    `puts`: the rank's Store windows. A call is on the wire from its start to its
    end and counts in the share all along; its bytes move between. A call posted
    before `tl` (learned late: a write request taken after the fluid ran past its
    post) joins at `tl` with what it would have moved since its bytes started at
    the rate there taken off; the calls ended before are not re-priced --
    `settle_serial`'s 'decided once' carried to the fluid."""

    def __init__(self, law: PSLaw) -> None:
        self.law = law
        self.flows: dict = {}
        self.where: dict = {}
        self.seq = 0
        self.tl = -math.inf
        self.token = -math.inf
        self.gets, self.puts = Wire(), Wire()
        # the calls asked but not yet posted when a pass stopped: (id(job), write) -> [kind ('ready' / 'post'), time, worker wait, job,
        # write]; posted by the pass that reaches their time
        self.pend: dict = {}
        # COMPASS_STORE_GET_NIC=1: the calls ended on the wire (a Wire) and those not yet
        # told to the head (`connector.pd_note`); None: not kept.
        self.done = None
        self.done_new = None
        # `next_end`'s last answer and what it read (the same answer, computed once)
        self._ne_key = None
        self._ne_val = None

    def clone(self, remap: dict) -> NicPS:
        """A copy whose calls belong to the jobs ``remap[id(job)]`` (`first_done`'s
        clones); the windows are copied, the original left as it was."""
        c = NicPS(self.law)
        c.seq, c.tl, c.token = self.seq, self.tl, self.token
        c.gets, c.puts = self.gets.copy(), self.puts.copy()
        for s, f in self.flows.items():
            job = remap[id(f[3])]
            c.flows[s] = [f[0], f[1], f[2], job, f[4], f[5]]
            c.where[(id(job), f[4])] = s
        for (_, j), p in self.pend.items():
            job = remap.get(id(p[3]))
            if job is not None:
                c.pend[(id(job), j)] = [p[0], p[1], p[2], job, j]
        return c

    def busy(self, job, j: int) -> bool:
        """Whether write `j` of `job` has a call on the wire."""
        return (id(job), j) in self.where

    def rate(self, t: float, calls: int | None = None) -> float:
        """A call's rate at `t` with `calls` on the wire (default: those on it now)."""
        n = len(self.flows) if calls is None else calls
        return self.law.rate(n, self.gets.count(t), self.puts.count(t))

    def _wstate(self, t: float) -> tuple:
        """At `t`: the get and put windows in flight (`Wire.count`) and the next window
        start or end after `t` (`_boundary`), from one bisect of each list."""
        nb = math.inf
        g, p = self.gets, self.puts
        gs, ge = bisect.bisect_right(g._s, t), bisect.bisect_right(g._e, t)
        ps, pe = bisect.bisect_right(p._s, t), bisect.bisect_right(p._e, t)
        if gs < len(g._s):
            nb = min(nb, g._s[gs])
        if ge < len(g._e):
            nb = min(nb, g._e[ge])
        if ps < len(p._s):
            nb = min(nb, p._s[ps])
        if pe < len(p._e):
            nb = min(nb, p._e[pe])
        return gs - ge, ps - pe, nb

    def _boundary(self, t: float) -> float:
        """The next Store window start or end after `t`."""
        nb = math.inf
        for w in (self.gets, self.puts):
            for xs in (w._s, w._e):
                i = bisect.bisect_right(xs, t)
                if i < len(xs):
                    nb = min(nb, xs[i])
        return nb

    def advance(self, t: float) -> None:
        """Run the fluid to `t` (no call starts or ends before it)."""
        if t <= self.tl:
            return
        a = self.tl
        while self.flows and a < t:
            gets, puts, nb = self._wstate(a)
            b = min(t, nb)
            r = self.law.rate(len(self.flows), gets, puts)
            for f in self.flows.values():
                x = max(a, f[1])
                if b > x:
                    f[0] -= r * (b - x)
            a = b
        self.tl = t

    def next_end(self):
        """``(time, seq)`` of the earliest end of a call on the wire were no call to
        start (None with none)."""
        if not self.flows:
            return None
        # what the answer reads: the flows change only with tl (`advance`), seq (a post) or their count (an end)
        key = (self.tl, self.seq, len(self.flows), self.gets, self.gets.ver, self.puts, self.puts.ver)
        if key == self._ne_key:
            return self._ne_val
        fl, copied = self.flows, False  # read in place; copied (bytes left, bytes start) once a window passes a boundary
        t, n = self.tl, len(self.flows)
        while True:
            gets, puts, nb = self._wstate(t)
            r = self.law.rate(n, gets, puts)
            nxt = min([nb] + [f[1] for f in fl.values() if f[1] > t])
            best = None
            for s, f in fl.items():
                if f[1] <= t:
                    e = t + max(f[0], 0.0) / r
                    if best is None or (e, s) < best:
                        best = (e, s)
            if best is not None and best[0] <= nxt:
                break
            if not copied:
                fl, copied = {s: [f[0], f[1]] for s, f in fl.items()}, True
            for f in fl.values():
                x = max(t, f[1])
                if nxt > x:
                    f[0] -= r * (nxt - x)
            t = nxt
        self._ne_key, self._ne_val = key, best
        return best

    def ends(self) -> dict:
        """Each call's end on the wire were no call to start, by seq."""
        c = NicPS(self.law)
        c.tl, c.gets, c.puts = self.tl, self.gets, self.puts
        c.flows = {s: [f[0], f[1], f[2], None, f[4], f[5]] for s, f in self.flows.items()}
        out = {}
        while c.flows:
            t, s = c.next_end()
            c.advance(t)
            del c.flows[s]
            out[s] = t
        return out

    def forget_before(self, floor: float) -> None:
        """Drop the Store windows ended before `floor` (`Wire.forget_before`)."""
        self.gets.forget_before(floor)
        self.puts.forget_before(floor)
        if self.done is not None:
            self.done.forget_before(floor)
            self.done_new[:] = [c for c in self.done_new if c[1] >= floor]

    def live(self) -> list:
        """The calls on the wire, ``(post, end were nothing new to come)``."""
        ends = self.ends()
        return [(self.flows[s][2], e) for s, e in sorted(ends.items())]


def spans_average(done: Wire, live, a: float, b: float) -> float:
    """The time-averaged count over ``[a, b]`` of the spans in `done` and of the
    ``(start, end)`` in `live` (each cut at `b`)."""
    if b <= a:
        return 0.0
    area = 0.0
    for s in done._s[: bisect.bisect_left(done._s, b)]:
        area += b - max(s, a)
    for e in done._e[: bisect.bisect_left(done._e, b)]:
        area -= b - max(e, a)
    for s, e in live:
        area += max(0.0, min(e, b) - max(s, a))
    return area / (b - a)


def spans_average_local(done: Wire, live, a: float, b: float) -> float:
    """`spans_average`'s sum read from the spans of `done` that start or end inside ``[a, b)`` (`GET_NIC`'s
    gets, `PUT_NIC`'s puts): those open at `a` cover all of it, each starting inside covers ``b - start``,
    each ending inside gives back ``b - end``; no pass over the spans before `a`."""
    if b <= a:
        return 0.0
    s0, s1 = bisect.bisect_left(done._s, a), bisect.bisect_left(done._s, b)
    e0, e1 = bisect.bisect_left(done._e, a), bisect.bisect_left(done._e, b)
    area = (s0 - e0) * (b - a)
    for s in done._s[s0:s1]:
        area += b - s
    for e in done._e[e0:e1]:
        area -= b - e
    for s, e in live:
        area += max(0.0, min(e, b) - max(s, a))
    return area / (b - a)


#: ``COMPASS_STORE_GET_NIC=1`` (opt-in, under `CALL_NIC_PS`, ``COMPASS_KV_CALL_NIC_STORE=1``
#: and ``COMPASS_STORE_STAGE_STREAM=1``; unset or 0, nothing changes; #3720): the
#: Store's head prices each load window's get on the stage NIC it shares with the
#: stage's P->D calls (the reverse of `CALL_NIC_PS`'s windows): its bytes, the
#: window's chunks times the stage's chunk bytes, move at ``min(Rg, pg C / (n_pd + pg
#: (n_get + 1) + pp n_put))``, `CALL_NIC_PS`'s C / pg / pp, ``n_pd`` the stage's
#: calls on the wire averaged over the get's lone duration before its start, ``n_get``
#: / ``n_put`` the rank's other windows in flight then. On MiniMax-M3.1's CAL records a
#: lone get moved ~20 GB/s and 2.5-3x slower with 5+ calls on the wire; the Store
#: entry's flat per-chunk get price could not follow it (a 1P2D record showed the same
#: rise, 0.077 -> 0.14-0.18 ms per chunk, under the P->D surge).
#:
#: `GET_LAYOUT` (part of `GET_NIC`, no switch of its own; #3720): Rg and
#: C were fitted with the CAL entry (one owner a pool, one node); a run entry whose per-chunk
#: get differs carries the Store layout (a target run's entry's per-chunk get is .53 of the CAL entry's),
#: so the get's Rg and its capacity term are divided by the run entry's per-chunk get over the
#: law's (``store_get_floor_s_per_chunk``, `GetNicLaw.layout`): 1.0 exactly on the CAL entry
#: (and on any entry whose per-chunk gets are the same), where nothing changes.
GET_LAYOUT = "store_get_floor_s_per_chunk"
GET_NIC = "COMPASS_STORE_GET_NIC"


def get_nic_on() -> bool:
    """`GET_NIC` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(GET_NIC)


#: ``COMPASS_STORE_PUT_NIC=1`` (opt-in, refused without `GET_NIC` -- and so `CALL_NIC_PS` and
#: ``COMPASS_KV_CALL_NIC_STORE=1``; unset or 0, nothing changes; #3720): the
#: Store's head prices each save step's put on the fluid of the stage NIC as `GET_NIC` prices a get: its
#: bytes, the put's chunks times the stage's chunk bytes, move at ``min(Rf, pp C / (n_pd + pg n_get + pp
#: (n_put + 1)))``, Rf the run's own per-chunk put over a chunk's bytes (a put alone is priced as before,
#: exactly), ``n_pd`` the stage's calls on the wire (as `GET_NIC` reads them) and ``n_get`` / ``n_put`` the
#: rank's other get / put windows, each averaged over the put's lone duration before its start. On
#: MiniMax-M3.1's CAL records a lone put moved at the floor and 2.5-9x slower with GETs and P->D calls on its
#: NIC; the flat per-chunk put could not follow it (the c160 save backlog fell short of real).
PUT_NIC = "COMPASS_STORE_PUT_NIC"


def put_nic_on() -> bool:
    """`PUT_NIC` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(PUT_NIC)


@dataclass(frozen=True)
class GetNicLaw:
    """`GET_NIC`: per pipeline stage, a lone get's rate
    (``store_get_solo_bytes_per_s``) and a chunk's bytes (``store_get_chunk_bytes``),
    and per rank the per-chunk get of the Store entry the law was fitted with
    (``store_get_floor_s_per_chunk``: ``stage_stream.load[k][1]`` of the CAL entry;
    a run entry's own over it is its Store layout, which scales the get: `GET_LAYOUT`),
    read from the ``law`` object of the file `CALL_LAW` names (`load`, which requires
    each; None here only where a test builds one)."""

    store_get_solo_bytes_per_s: tuple
    store_get_chunk_bytes: tuple
    store_get_floor_s_per_chunk: tuple | None = None

    def __post_init__(self) -> None:
        if len(self.store_get_solo_bytes_per_s) != len(self.store_get_chunk_bytes):
            raise ValueError("a get law states its rates and chunk bytes for the same stages")
        if min(self.store_get_solo_bytes_per_s + self.store_get_chunk_bytes, default=0) <= 0:
            raise ValueError("a get law's rates and chunk bytes must be positive")
        if self.store_get_floor_s_per_chunk is not None and min(self.store_get_floor_s_per_chunk, default=0) <= 0:
            raise ValueError("a get law's per-chunk get floor must be positive")

    def layout(self, k: int, per_chunk: float) -> float:
        """`GET_LAYOUT`: rank `k`'s run entry per-chunk get `per_chunk` over the law's
        (1.0 exactly where they are equal, as on the entry the law was fitted with)."""
        floor = self.store_get_floor_s_per_chunk
        return 1.0 if floor is None else per_chunk / floor[k]

    @classmethod
    def load(cls, path: str) -> GetNicLaw:
        import json

        with open(path) as f:
            doc = json.load(f)
        law = doc.get("law") if isinstance(doc, dict) else None
        if not isinstance(law, dict):
            raise ValueError(f"{path} holds no 'law' object")
        out = {}
        for n in ("store_get_solo_bytes_per_s", "store_get_chunk_bytes", "store_get_floor_s_per_chunk"):
            v = law.get(n)
            if not (isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)):
                raise ValueError(f"{path}: the get law states no {n} (a number per stage / rank)")
            out[n] = tuple(_number(path, n, x) for x in v)
        return cls(**out)


@dataclass(frozen=True, slots=True)
class Projection:
    """`first_done` on a stage's `CALL_NIC_PS` fluid: its answer `at` (``inf`` for
    a note's projection, `project_ps`), and how long the stage may keep it. The
    stage's own passes since (`settle_ps` to its
    clock) decide the calls the projection decided, in its order, so a
    projection after them gives `at` again (`holds`) while nothing it read
    reads otherwise: no write request started, no Store window joined and
    nothing its fluid still reads forgotten, no forward launched by `read`, the
    latest ask whose serial wait it read, the send pool's waiting as it was
    (`writes`), and the clock before `until`. That is the end that set `at` (once decided, a later projection
    does not see it) and the earliest push of a call it popped after a tied
    one of a later write, as a pass pushes the calls waiting at its start in
    job and write order and the projection in time order; ``-inf`` where it
    priced a first slot's helper-host head, which reads the fluid as it stands
    when the slot is asked."""

    at: float
    until: float
    read: float
    writes: bool

    def holds(self, now: float, new: float, writes: bool) -> bool:
        """Whether a projection at `now` gives `at` again: `new` the earliest
        launch of a forward the stage took since (``inf`` for none, ``-inf`` once
        a write request started, a Store window joined or the stage forgot what
        its fluid still reads), `writes` whether write requests wait for the send
        pool now. A write request that ended needs nothing: its end either set
        `at`, and the clock is past `until`, or lies past `at`, and nothing reads
        an ended write."""
        return now < min(self.at, self.until) and self.read < new and writes == self.writes


def settle_ps(jobs, until: float, before: bool, law: CallLaw, gap: bool, nic: NicPS, spans: Wire, cap: int,
              first: tuple | None = None) -> Projection:
    """`CALL_NIC_PS`: decide every call asked by `until` (before it, with
    `before`) of one stage's `SerialServe` jobs on the stage's fluid `nic`, in
    time order: a call asked is ready at its post (`SerialServe.call_start`: its
    worker's wait and, on a write's first call, the gather), takes the issue
    token (FIFO) and posts at ``max(ready, token free)``, the token then held
    ``call_ps_issue_hold_s``; it joins the fluid there and ends when its bytes are
    moved (`NicPS`). The fluid runs only up to `until` (before it, with `before`):
    a call asked by then whose ready time or post lies past it is kept, with its
    worker's wait read at its ask, in ``nic.pend`` and posted by the pass that
    reaches it, its write's next ask reading that time meanwhile. An end is
    decided once the fluid reaches it, at or before `until`, and then, as
    `settle_serial` does, a call that leaves bytes asks the next after
    ``law.gap`` of the stage's write tasks in service at its end; a write whose
    last call ended counts in `spans` until its end. A call still on the wire
    past that stays undecided: its write's next ask reads the end it would have
    were nothing new to come (a lower bound, as later posts only slow it) and
    its bytes stay with the write. The worker's wait, the long-gap count and the
    calls on the NIC at the post (``nsum``) are kept as `decide` keeps them. With `first` (`first_done`, ``until`` inf) it stops once nothing left
    can end before the earliest transfer (with `writes`, write) end past `after`
    it has decided, and returns it (``inf`` for none) as a `Projection`, with what
    deciding it read that the stage's later passes could read otherwise; without,
    the pass's own `Projection`, its `at` ``inf`` (a note's, `project_ps`)."""
    ps = nic.law
    hold = ps.call_ps_issue_hold_s
    # For a `Projection`: the latest ask whose serial wait was read, whether a first slot's helper-host head was
    # priced, the earliest push of a call popped after a tied one of a later write, and the end that set `best`.
    # Each heap entry carries the time of the event that pushed it (`at`; the first loop's, -inf).
    read, heads, crossed, found, at, last, prev = -math.inf, False, math.inf, math.inf, -math.inf, None, None

    def tasks(t: float) -> int:
        live = sum(1 for job in jobs if job.a <= t for w in job.writes if w[1] > 0)
        return min(cap, live + spans.count(t))

    def asked(w) -> bool:
        return w[1] > 0 and (w[0] < until if before else w[0] <= until)

    index = {id(job): i for i, job in enumerate(jobs)}
    heap: list = []
    order = itertools.count()

    def due(t: float) -> bool:
        return t < until if before else t <= until

    def ready(i: int, j: int) -> None:
        nonlocal read, heads
        job = jobs[i]
        e = job.writes[j][0]
        wait = max(0.0, job.launched(e) - e) if job.serial[j] else 0.0
        t = job.call_start(j)
        if job.hh is not None and job.writes[j][2]:  # COMPASS_KV_HELPER_HOST: the first slot's host head at m(ask)
            t += job.hh.head(job.n, max(1, tasks(e) - sum(1 for f in nic.flows.values() if f[2] <= e)))
            heads = True
        if job.serial[j]:
            read = max(read, e)
        nic.pend[(id(job), j)] = ["ready", t, wait, job, j]
        heapq.heappush(heap, (t, 0, next(order), i, j, at))

    for i, job in enumerate(jobs):
        if job.done is None:
            for j, w in enumerate(job.writes):
                p = nic.pend.get((id(job), j))
                if p is not None:  # asked in an earlier pass, its post not reached then
                    heapq.heappush(heap, (p[1], 0 if p[0] == "ready" else 1, next(order), i, j, at))
                elif asked(w) and not nic.busy(job, j):
                    ready(i, j)
    best = math.inf

    def end_call(seq: int, t: float) -> None:
        nonlocal best, found
        f = nic.flows.pop(seq)
        job, j = f[3], f[4]
        del nic.where[(id(job), j)]
        w = job.writes[j]
        w[1] -= f[5]
        w[0] = t
        if nic.done is not None:  # COMPASS_STORE_GET_NIC: the head prices its gets on these
            nic.done.add(f[2], t)
            nic.done_new.append((f[2], t))
        if gap and w[1] > 0:
            k = tasks(t)
            # COMPASS_KV_HELPER_HOST: the gap at m = the writes in service less the calls on the wire (fluid at t)
            g = law.gap(k) if job.hh is None else job.hh.gap(max(1, k - len(nic.flows)))
            w[0] = t + g
            job.gapped[j] += g
            job.wsum[j] += k
        if w[1] <= 0:
            if job.hh is not None:  # COMPASS_KV_HELPER_HOST: write-done at t + A, the worker free (the write's end) at + B
                a_, b_ = job.hh.tail(job.n, max(1, min(cap, tasks(t) + 1) - len(nic.flows)))
                w[0] = t + a_ + b_
                job.hh_b[j] = b_
            spans.add(job.a, w[0])
            if first is not None:
                after, writes = first
                if writes:
                    done = w[0]
                elif all(x[1] <= 0 for x in job.writes):
                    done = max(x[0] for x in job.writes) if job.hh is None else job.notice_at()
                else:
                    done = math.inf
                if after < done < best:
                    best, found = done, t
        elif asked(w):
            ready(index[id(job)], j)

    while True:
        tq = heap[0][0] if heap else math.inf
        ne = nic.next_end()
        te = ne[0] if ne is not None else math.inf
        if first is not None and min(tq, te) >= best:
            break
        if te <= tq:  # an end first, at equal times too: it frees its share
            if te == math.inf or (first is None and not due(te)):
                break  # the rest past until: undecided
            nic.advance(te)
            at = te
            end_call(ne[1], te)
            # calls that end with it but for rounding (equal shares from equal starts) end there too
            for s in [s for s, f in nic.flows.items() if f[1] <= te and f[0] <= 1e-9 * f[5]]:
                end_call(s, te)
            continue
        if first is None and not due(tq):
            break  # its ready time or post lies past until: posted by a later pass
        t, kind, _, i, j, pushed = heapq.heappop(heap)
        # A later pass pushes the calls it finds waiting in (job, write) order, then the ones it readies in time
        # order: a tied call popped after one of a later write orders otherwise once both wait at a pass's start.
        if last == (t, kind) and (i, j) < prev:
            crossed = min(crossed, pushed)
        last, prev, at = (t, kind), (i, j), t
        job = jobs[i]
        w = job.writes[j]
        p = nic.pend[(id(job), j)]
        if kind == 0:  # ready: the issue token, FIFO in ready time
            s = max(t, nic.token) if hold > 0 else t
            if hold > 0:
                nic.token = s + hold
            p[0], p[1] = "post", s
            heapq.heappush(heap, (s, 1, next(order), i, j, at))
            continue
        # the post at t, as SerialServe.decide keeps its books (the worker's wait as read at the ask)
        del nic.pend[(id(job), j)]
        wait = p[2]
        moved = min(float(job.serve.chunk_bytes), w[1])
        n = 1 + len(nic.flows)
        if t >= nic.tl:
            nic.advance(t)
            flow = [moved, t + ps.call_ps_c0_s, t, job, j, moved]
        else:  # learned late: joins at tl
            b0 = t + ps.call_ps_c0_s
            if b0 >= nic.tl:
                flow = [moved, b0, t, job, j, moved]
            else:
                flow = [max(0.0, moved - (nic.tl - b0) * nic.rate(nic.tl, n)), nic.tl, t, job, j, moved]
        nic.flows[nic.seq] = flow
        nic.where[(id(job), j)] = nic.seq
        nic.seq += 1
        job.nsum[j] += n
        if not w[2] and wait * 1e3 > LONG_GAP_MS:
            job.long[j] += 1
        w[2] = False
        job.waited[j] += wait
        job.calls[j] += 1
        w[0] = t
    if first is None:
        for s, end in nic.ends().items():
            f = nic.flows[s]
            f[3].writes[f[4]][0] = end
        for (_, j), p in nic.pend.items():  # asked, not yet posted: the next ask is its ready time / post
            p[3].writes[j][0] = p[1]
    return Projection(best, -math.inf if heads else min(found, crossed), read, first is not None and first[1])


def first_done(jobs, after: float, law: CallLaw, gap: bool, spans: Wire, cap: int,
               writes: bool = False, ps: NicPS | None = None, seen: list | None = None) -> float:
    """``COMPASS_KV_NOTICE_AT_DONE=1`` (`connector.NOTICE_AT_DONE`): the earliest
    end past `after` of one of the `SerialServe` `jobs`' transfers -- with
    `writes`, of one of their writes -- were nothing new to come: their calls
    not yet decided decided as `settle_serial` decides them, on copies of the
    jobs and `spans`, which are left as they were. ``inf`` for none.
    With `ps` (`CALL_NIC_PS`) on a copy of the stage's fluid, by `settle_ps`,
    its `Projection` appended to `seen` where given."""
    clones = []
    for job in jobs:
        c = copy.copy(job)
        c.writes = [list(w) for w in job.writes]
        for name in ("waited", "long", "calls", "freed", "gapped", "wsum", "nsum"):
            setattr(c, name, list(getattr(job, name)))
        if getattr(job, "hh", None) is not None:  # COMPASS_KV_HELPER_HOST: each write's B, the copy's own
            c.hh_b = list(job.hh_b)
        clones.append(c)
    if ps is not None:
        remap = {id(job): c for job, c in zip(jobs, clones)}
        proj = settle_ps(clones, math.inf, False, law, gap, ps.clone(remap), spans.copy(), cap, first=(after, writes))
        if seen is not None:
            seen.append(proj)
        return proj.at
    return settle_serial(clones, math.inf, False, law, gap, spans.copy(), cap, first=(after, writes))


#: ``serve_lead`` (D3.9): how far below its exact value each least of the serving model is stated where a bound is
#: compared with the time the pricing computes (`least_notice_s`; `least_end` read by the connector's standing
#: promise). The two sum the same terms in other orders, and the fluid (`NicPS`) rounds bytes and ends on its own; a
#: microsecond is some 270 ulps of a simulated time at ``bound_s``'s ceiling (2**24 s, `runfile.spec`) and three
#: orders below the least notice on any fitted link.
NOTICE_SLACK_S = 1e-6


#: `serve_least_notice_s`: the writes of up to this many calls each searched for the least; any longer one is bounded
#: below by the least the search reached past them.
CALLS_SEARCHED = 4096


def serve_least_notice_s(
    serve: ServeModel, ps: PSLaw | None = None, hh=None, law: CallLaw | None = None
) -> float:
    """``serve_lead`` (D3.9 decision 3): the least seconds from a write request's arrival to its transfer's write-done
    on a serving stage, from the serving model's own terms. A transfer starts at its arrival or later (the send
    pool's start), its first write asked then (``serve_stagger_s`` puts the others later), every write of it in the
    same `n` calls (``ceil(bytes / serve_chunk_bytes)``), and its write-done follows its writes' last end; so the least
    is write 0's alone, each wait 0 (the device's backlog, a worker's queue, the issue token), at the `n` that gives
    the least of:

    - the first call's gather, ``serve_gather_s + serve_gather_one_s / n``, and with `hh`
      (``COMPASS_KV_HELPER_HOST``) the least head excess its table states at `n`'s size (which may be negative);
    - each of the `n` calls: ``serve_call_s`` and its bytes at ``serve_call_bandwidth_bytes_per_s``
      (`StageServe.advance`, `SerialServe.decide`), or with `ps` (`CALL_NIC_PS`) ``call_ps_c0_s`` and its bytes at
      ``call_ps_solo_bytes_per_s`` past its post, no fair share being faster (`settle_ps`, which reads no
      ``serve_call_s``); the `n - 1` calls before the last move a whole chunk each, the last at least nothing;
    - with `law` (`CALL_GAP`, under which `ps` and `hh` run), the `n - 1` gaps, each at least the law's at one task
      (the helper host's at m 1 with `hh`), the write itself in service at each;
    - with `hh`, its least A at `n`'s size, the write-done's tail past the last call's end.

    `NOTICE_SLACK_S` below it, and 0 where that is below 0: the notice leaves no sooner than the clock that decides it
    (`connector`'s ``_serve_decide``), which has taken its request, so is past its arrival. A transfer that moves no
    byte is done at its start; decode never asks for one (the connector's ``_receive_offset`` keeps fewer cached
    blocks than the receive's, and a block is at least a byte). ``COMPASS_KV_NOTICE_AT_DONE`` and
    ``COMPASS_KV_TAKE_ARRIVAL`` move only the moments calls are decided and the order writes start, which lowers
    none of it. The `n` past which every term but the gather's grows beyond the least found ends the search (at
    `CALLS_SEARCHED`, the bound past it)."""
    if ps is None:
        call, rate = serve.call_s, serve.call_bandwidth_bytes_per_s
    else:
        call, rate = ps.call_ps_c0_s, ps.call_ps_solo_bytes_per_s
    gap = 0.0 if law is None else (law.gap(1) if hh is None else hh.gap(1))
    more = call + serve.chunk_bytes / rate + gap  # each call past the first: its own, a whole chunk, a gap before it

    def ends(n: int) -> float:  # the gather and the write-done's tail, at n calls
        if hh is None:
            return serve.gather_s + serve.gather_one_s / n
        return serve.gather_s + serve.gather_one_s / n + hh.least("head_excess_s", n) + hh.least("tail_a_s", n)

    floor = serve.gather_s + (0.0 if hh is None else hh.least("head_excess_s") + hh.least("tail_a_s"))  # any n
    best = math.inf
    for n in range(1, CALLS_SEARCHED + 1):
        if floor + call + (n - 1) * more >= best:
            break  # this n and every longer write take at least that
        best = min(best, ends(n) + call + (n - 1) * more)
    else:
        best = min(best, floor + call + CALLS_SEARCHED * more)  # every write of more calls
    return max(0.0, best - NOTICE_SLACK_S)


def carried_call_law(instances=None) -> dict | None:
    """`CALL_LAW_KEY`: the content of the law file `CALL_LAW` names in the variables each of the prefill `instances`
    starts in, each a ``(name, env)``, `env()` giving its variables (`compass.engines.atom.drive.runfile._picked`),
    by default one in this process's environment; None where none names one. Read as the stages read it (`CallLaw.load`)
    when the run file is built (`compass.engines.atom.drive.runfile.prefill_decode`). Prefill instances naming laws of
    different content refuse by name: the run file carries one."""
    import json

    laws: dict = {}  # each content: (the law, who names it)
    for name, env in instances or [(None, None)]:
        if path := (env() if env else os.environ).get(CALL_LAW, ""):
            with open(path) as f:
                doc = json.load(f)
            laws.setdefault(json.dumps(doc, sort_keys=True), (doc, []))[1].append(name or path)
    if len(laws) > 1:
        named = "; ".join(", ".join(map(str, who)) for _, who in laws.values())
        raise ValueError(f"the prefill instances name {CALL_LAW} files of different content ({named}): the run file "
                         "carries one law")
    return next(iter(laws.values()))[0] if laws else None


def least_notice_s(run: dict) -> float:
    """``serve_lead`` (D3.9 decision 3): the least seconds from a write request's arrival to its write-done on a
    serving stage of the run file `run`, what the topology declares ``kv_write_req`` opening ``kv_write_done`` at.
    A declaration is computed alike in every process from the run file alone, never from the environment, so it
    holds whichever serving switches are set: the least over every mode the code can run, each mode's least
    (`serve_least_notice_s`) from the terms the run file states -- its KV link's serving (`ServeModel.from_spec` on
    its ``machine`` and ``kv_link``, every stage's) and, where it carries one, the call law (`CALL_LAW_KEY`, the
    content of the file `CALL_LAW` names, which every stage under a law mode reads alike or refuses):

    - the link's own pricing, ``COMPASS_KV_SEND_POOL`` and ``COMPASS_KV_SERIAL_SLOTS``: its gather and calls;
    - `CALL_GAP`: those and the law's least gap between calls;
    - `CALL_NIC_PS`: its gather, the law's ``call_ps_c0_s`` and solo rate for each call (`PSLaw`), and the gaps;
    - ``COMPASS_KV_HELPER_HOST`` (with `CALL_NIC_PS`): that and the helper host's least ``head_excess_s`` (which may
      be negative), ``tail_a_s`` and gap (`helper_host.HelperHost`).

    A law mode whose law the run file's law cannot build (no fair-share or helper-host terms) cannot run beside it
    and counts not. Without the key no law mode runs beside ``serve_lead``: a serving stage under one refuses by
    name (`connector`'s ``_check_call_law``), so only the link's own modes count. Refused where the run states no
    KV link or its link no serving."""
    from compass.cost.kv_transfer import Scope
    from compass.cost.spec import MachineSpec
    from compass.engines.atom.kv.helper_host import HelperHost

    if "kv_link" not in run or "machine" not in run:
        raise ValueError("serve_lead reads a stage's serving from the run file's machine and kv_link: it states none")
    serve = ServeModel.from_spec(MachineSpec.from_mapping(run["machine"]), Scope(run["kv_link"]))
    if serve is None:
        raise ValueError("serve_lead bounds a serving stage's notices: the run's KV link states no serve_* field")
    modes = [serve_least_notice_s(serve)]  # the link's pricing, the send pool, the serial slots
    doc = run.get(CALL_LAW_KEY)
    if doc is None:  # no law mode runs: a stage under one refuses without the key (`_check_call_law`)
        return min(modes)
    where = f"the run file's {CALL_LAW_KEY}"
    try:  # every law mode reads the call gap's law first (`connector.call_law_check`)
        law = CallLaw.from_doc(doc, where)
    except (ValueError, KeyError):
        return min(modes)
    modes.append(serve_least_notice_s(serve, law=law))
    try:
        ps = PSLaw.from_doc(doc, where)
    except (ValueError, KeyError):
        return min(modes)
    modes.append(serve_least_notice_s(serve, ps, law=law))
    try:
        hh = HelperHost.from_doc(doc, where)
    except (ValueError, KeyError):
        return min(modes)
    modes.append(serve_least_notice_s(serve, ps, hh, law))
    return min(modes)


def project_ps(jobs, until: float, law: CallLaw, gap: bool, spans: Wire, cap: int, ps: NicPS,
               seen: list | None = None) -> list:
    """`GET_NIC` (`connector.pd_note`): the calls of one stage's `SerialServe`
    `jobs` on its fluid `ps`, were nothing new to come, each ``(post, end)``: those
    on the wire now and those their writes go on to post by `until`, ended as
    `settle_ps` ends them, then those still on the wire at `until`, with their ends
    were nothing new to come -- on copies of the jobs (as `first_done` makes them),
    `ps` and `spans`, which are left as they were; its `Projection` appended to
    `seen` where given. (A note that told only the calls on the wire, a write's one
    call in flight, left the head's view of the stage at none one call after it;
    #3720.)"""
    clones = []
    for job in jobs:
        c = copy.copy(job)
        c.writes = [list(w) for w in job.writes]
        for name in ("waited", "long", "calls", "freed", "gapped", "wsum", "nsum"):
            setattr(c, name, list(getattr(job, name)))
        if getattr(job, "hh", None) is not None:  # COMPASS_KV_HELPER_HOST: each write's B, the copy's own
            c.hh_b = list(job.hh_b)
        clones.append(c)
    nic = ps.clone({id(job): c for job, c in zip(jobs, clones)})
    nic.done, nic.done_new = Wire(), []
    proj = settle_ps(clones, until, False, law, gap, nic, spans.copy(), cap)
    if seen is not None:
        seen.append(proj)
    return list(nic.done_new) + nic.live()


class SharedNic:
    """The writes into one NIC, which share it (`nic_bandwidth_bytes_per_s`).

    A write arriving at `a` moves its bytes from `a` on, each write moving
    bytes at `min(bandwidth, nic / n)` while `n` are: alone it reaches the
    link's rate, beside others they split the NIC's. It completes the latency
    after its last byte, once per write it takes (`TransferModel.writes`), as
    on a `Link`, and each rank pair's first write that moves bytes pays
    `setup_s` on top, as on the pair's `Link`. A write with no bytes completes
    at its arrival plus the latency.

    Unlike a `Link`'s, a write's completion depends on the writes that arrive
    after it, so it is known once the NIC has been advanced past it:
    `advance(t)` returns each write whose last byte moved by `t`, once, with
    its completion, and is exact so long as every write arriving before `t`
    was added first. Writes are added in arrival order.
    """

    def __init__(self, model: TransferModel) -> None:
        if model.nic_bandwidth_bytes_per_s <= 0:
            raise ValueError("a shared NIC needs nic_bandwidth_bytes_per_s above 0")
        if model.slot_bandwidth_bytes_per_s:
            raise ValueError(
                "a shared NIC moves every byte at its shared rate; a link stating "
                "slot_bandwidth_bytes_per_s prices its writes on a pair Link"
            )
        self._model = model
        self._t = -math.inf  # how far the bytes have been moved
        self._last = -math.inf  # the latest arrival
        self._left: dict = {}  # key -> bytes still to move, of the writes moving
        self._tail: dict = {}  # key -> what it pays after its last byte
        self._found: list = []  # (key, completion) not yet taken
        self._set_up: set = set()  # the rank pairs whose write paid setup_s

    def add(self, key, a: float, blocks: int, pair) -> None:
        """A write of `blocks`, named `key`, arrives at `a` on rank pair
        `pair`."""
        if a < self._last:
            raise ValueError(
                f"a write arrives at {a}, before one that arrived at "
                f"{self._last}; a NIC takes its writes in time order"
            )
        self._last = a
        self._move(a)
        m = self._model
        moved = m.bytes_moved(blocks)
        tail = m.writes(blocks) * m.latency_s
        if moved <= 0:
            self._found.append((key, a + tail))
            return
        if pair not in self._set_up:
            self._set_up.add(pair)
            tail += m.setup_s
        self._left[key] = float(moved)
        self._tail[key] = tail

    def _move(self, t: float) -> None:
        """Move every write's bytes up to `t`, finding each that completes."""
        m = self._model
        while self._left:
            rate = min(
                m.bandwidth_bytes_per_s, m.nic_bandwidth_bytes_per_s / len(self._left)
            )
            key = min(self._left, key=self._left.get)
            finish = self._t + max(self._left[key], 0.0) / rate
            if finish > t:
                if t > self._t:
                    for k in self._left:
                        self._left[k] -= rate * (t - self._t)
                break
            done = self._left.pop(key)
            for k in self._left:
                self._left[k] -= done
            self._t = finish
            self._found.append((key, finish + self._tail.pop(key)))
        self._t = max(self._t, t)

    def advance(self, t: float) -> list:
        """`(key, completion)` of each write whose last byte moved by `t`,
        each once."""
        self._move(t)
        found, self._found = self._found, []
        return found

    def busy(self) -> bool:
        """Whether a write added is still to be returned by `advance`."""
        return bool(self._left or self._found)


def shared_completions(model: TransferModel, writes) -> list:
    """The completion of each `(arrival, blocks)` of `writes`, in arrival
    order, all into one `SharedNic` of `model` as one rank pair's: what a
    record's writes on one NIC replay to, and what the run prices them at."""
    nic = SharedNic(model)
    for i, (a, blocks) in enumerate(writes):
        nic.add(i, a, blocks, None)
    done = dict(nic.advance(math.inf))
    return [done[i] for i in range(len(writes))]


class ChunkedSend:
    """One consumer's reads of one chunked prefill on one prefill rank:
    Mooncake's send task under ``enable_chunked_transfer``
    (`ChunkedPrefill.wait_chunk`'s loop, `_dispatch_ready_chunked_requests`).

    The write request arrives at `start`, before the prefill has run: the task
    waits from then. At each decision it takes every block the prefill has
    published by then past its cursor and writes them, one write on its
    `Link`, and decides again when that write completes; with none new, it
    waits for the next publication. A publication is a forward's end on the
    device: the prompt's whole blocks computed by then, every block once the
    prompt is (`publish`, `ChunkedPrefill.publish`'s rule). The last write
    carries the transfer's slot and staging row; the middle ones move blocks
    alone. Once the prompt's last block is written and the prefill has handed
    off (`finish`, its sampled token), the send is `done`, the later of the
    two: what the producer's write-done notice says.

    `cursor` is the first block it writes, past the consumer's cached prefix,
    and `total` the prompt's blocks. Decisions need every publication up to
    their time, so the caller publishes forwards as they end and asks
    `chunk_writes` to decide only up to a time it has seen.

    Under early handoff the prefill may allocate before the write request is
    in (`early`): it publishes from its first forward, and the reads start
    once the write request names their link, arrival and cursor (`read`);
    the first write then takes every block published by its arrival.
    """

    def __init__(
        self, link: Link | None, start: float, cursor: int, total: int
    ) -> None:
        if not 0 <= cursor <= total:
            raise ValueError(f"cursor {cursor} outside a prompt of {total} blocks")
        self.link, self.at, self.cursor, self.total = link, start, cursor, total
        self.pubs: list = []  # (time, blocks ready), both rising
        self.handoff: float | None = None
        self.writes: list = []  # (start, end, blocks)
        self.done: float | None = None
        self.clamped = 0.0  # seconds its writes queued behind ones decided earlier

    @classmethod
    def early(cls, total: int) -> ChunkedSend:
        """A send of a prompt of `total` blocks that no write request has
        reached yet: it takes publications and its handoff, and decides
        nothing until `read`."""
        return cls(None, math.inf, 0, total)

    def read(self, link: Link, start: float, cursor: int) -> None:
        """The write request of an `early` send arrived at `start`, its reads
        on `link` past the consumer's `cursor`."""
        if self.link is not None:
            raise ValueError("a chunked send read twice: one write request a send")
        if not 0 <= cursor <= self.total:
            raise ValueError(f"cursor {cursor} outside a prompt of {self.total} blocks")
        self.link, self.at, self.cursor = link, start, cursor

    def publish(self, t: float, tokens: int, prompt_tokens: int, block_size: int):
        """A forward ending at `t` computed the prompt through `tokens`: its
        whole blocks, or every block once the prompt is done."""
        tokens = min(tokens, prompt_tokens)
        blocks = (
            -(-tokens // block_size)
            if tokens == prompt_tokens
            else tokens // block_size
        )
        blocks = min(blocks, self.total)
        if self.pubs and (t < self.pubs[-1][0] or blocks < self.pubs[-1][1]):
            raise ValueError(
                f"a publication of {blocks} blocks at {t} after one of "
                f"{self.pubs[-1][1]} at {self.pubs[-1][0]}: a prefill publishes "
                "forward in time and in blocks"
            )
        self.pubs.append((t, blocks))

    def finish(self, t: float) -> None:
        """The prefill handed off at `t`: it sampled the first token."""
        self.handoff = t

    def _ready(self, t: float) -> int:
        """The blocks published by `t`."""
        ready = 0
        for when, blocks in self.pubs:
            if when > t:
                break
            ready = blocks
        return ready

    def next_at(self) -> float | None:
        """When its next decision is, or None while it waits for what it has
        not been told: its write request, a later publication, or the
        handoff."""
        if self.done is not None or self.link is None:
            return None
        if self._ready(self.at) > self.cursor:
            return self.at
        if self.cursor >= self.total:
            return None if self.handoff is None else self.at
        later = [t for t, blocks in self.pubs if t > self.at and blocks > self.cursor]
        return later[0] if later else None

    def step(self) -> None:
        """Make its next decision: write what is ready, or finish."""
        t = self.next_at()
        if t is None:
            raise ValueError("a chunked send stepped with nothing to decide")
        self.at = t
        ready = self._ready(t)
        if ready > self.cursor:
            # A later PP stage decides a send that handed off to its end at
            # once (it takes no poll, `CompassKVConnector.prefill_done`): a
            # write it decides afterwards from an earlier publication queues
            # behind those, arriving with the link's latest. Where every
            # publication is known first -- the head stage, a replay -- the
            # sends are decided in time order and this changes nothing.
            if t < self.link.last:
                self.clamped += self.link.last - t
                t = self.at = self.link.last
                ready = self._ready(t)
            n, last = ready - self.cursor, ready >= self.total
            end = self.link.start(t, n, bare=not last)
            self.writes.append((t, end, n))
            self.cursor, self.at = ready, end
            return
        self.done = max(t, self.handoff)


def chunk_writes(sends, until: float) -> list:
    """Decide every chunked send of `sends` up to `until`, in time order
    across them, as their links take writes in arrival order: each that is
    done by then, once, in the order it finished. One function for the
    simulated run, which calls it at each poll with the time it has seen, and
    for a record's replay, which calls it once with ``inf``."""
    done = []
    while True:
        due = [(t, i) for i, s in enumerate(sends) if (t := s.next_at()) is not None]
        due = [d for d in due if d[0] <= until]
        if not due:
            return done
        _, i = min(due)
        sends[i].step()
        if sends[i].done is not None:
            done.append(sends[i])
