# SPDX-License-Identifier: MIT
"""What a KV transfer costs, and when it is therefore released.

One transfer is priced as `latency + bytes / bandwidth`, and the three terms
come from three different places on purpose.

**The bytes are exact.** A transfer moves a whole number of paged blocks, and
what one block costs is the entry of the paged class the engine's runner
planned its pool with, not a measurement -- so the byte count carries no error
at all and nothing here re-derives a KV layout. A model whose transfer also
carries the request's state slot moves one planned slot beside its blocks, and
one that stages its compressor state for prefill-decode moves that staging row
in a second write, which pays the latency again.

**The bandwidth is a spec peak, and it is spent at the derate the spec
declares.** A datasheet number spent as an achievable one would make every
transfer faster than any wire has ever been. The schema obliges a derate
wherever a peak appears and refuses a document that omits one, so this module
reads both and multiplies; it re-checks nothing.

**The latency and the bandwidth are named per side of the node boundary**, and
the caller says which side it is on. There is no default and no fall back to
the other side: a transfer between two nodes priced on the intra-node link is
wrong by roughly an order of magnitude and would look entirely plausible.

The numbers are as good as the document they came from. A spec's provenance
says per value whether it came from a datasheet, was assumed or was probed. A
probed RDMA link is
`atom/compass/networks/crs005-013-ionic.json`, measured on the rails between
two MI355X nodes; its provenance names the bench and the run.

It charges the same duration to both ends of the same wire. A push and a pull
of the same blocks cost the same here, which is a claim about the fabric being
symmetric that this model cannot check.

Writes on one `Link` move one at a time, in arrival order. A link's first
write that moves bytes also pays the link's one-off setup, when the spec
declares one; a write that moves no block and no slot makes no transfer call
and pays none. Writes on different links do not contend, even where real ones
share a rail or a NIC, so writes that fan in on one are each priced at a lone
writer's rate -- unless the link states a NIC's bandwidth
(`nic_bandwidth_bytes_per_s`, opt-in): then the writes into one NIC share it
(`SharedNic`). On a recorded 1P1D run at c=256 (#3720), a write alone on its
D rank's NIC moved 7.9 GB/s and two to five at once 5.7 to 3.1 GB/s each,
whatever the prefill rank's other writes or forwards did: one write is held
to the link's rate, several share a NIC's ~12 GB/s.

A link that states the ``serve_*`` fields (opt-in, `ServeModel`) prices a
pipelined prefill's writes where they are served: each stage times its own
layers' writes on its own device's queue (`StageServe`, `DeviceQueue`), each
write's calls gathered behind the forwards its host had enqueued, and tells
decode when they are done; nothing then rides a `Link`.

``COMPASS_KV_SERVE_SHARE_NIC=1`` (opt-in, `SHARE_NIC`; unset, nothing
changes) makes a stage's concurrent transfers share its NIC
(`settle_shared`): each call is decided in ask order across the stage's
transfers and moves its bytes at the call rate times ``1 / n``, ``n`` the
transfers in flight on the stage at its ask (arrived, last call not yet
ended). The NIC's capacity is stated, not fitted: what one transfer's writes
move at the call rate (``writes x serve_call_bandwidth_bytes_per_s``), so a
transfer alone is priced as before. On MiniMax-M3.1's CAL addendum caladd1
(#3720, item 36) a stage's transfers of 2 GB or more moved 22-25 GB/s alone,
14-15 GB/s each beside one other, 9 beside two and 6 beside four or more,
where the unshared serve model priced 19.7-21 GB/s at every overlap.

Under ``COMPASS_KV_SERIAL_SLOTS=1`` two more opt-in switches price a send
worker's calls one by one (`settle_serial`; unset, nothing changes):
``COMPASS_KV_CALL_GAP=1`` holds each non-final call's successor back by the
worker's per-call Python gap, which grows with the stage's write tasks in
service (`CallLaw.gap`), and ``COMPASS_KV_CALL_NIC_SHARE=1`` moves each
call's bytes at the lower of a lone call's rate and the stage NIC's
capacity over the calls on it (`CallLaw.call`). Their numbers are read from
the file ``COMPASS_KV_CALL_LAW`` names (#3720 COMBO2).

Nothing in this module imports the engine or a tensor library. Reaching it
through the package around it is not the same import: `atom.compass.kv` loads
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
import enum
import heapq
import itertools
import math
import os
from dataclasses import dataclass

#: Opt-in (`settle_shared`): a stage's concurrent transfers share its NIC.
SHARE_NIC = "COMPASS_KV_SERVE_SHARE_NIC"

#: Set to anything but 0 (opt-in, untimed: the repeat runs): each shortcut `settle_ps` and `NicPS` take in place of a
#: recount (jgong5/ATOM#6597 batch 5) is computed the long way too and must equal it, or the run raises
#: "COMPASS_KV_PROJ_CHECK: ..."; the counts are logged ("compass: KV projection check, ...") at 1, 10, 100, every
#: 100000 and at exit. Read once, at import.
PROJ_CHECK = "COMPASS_KV_PROJ_CHECK"
_PROJ_CHECK = os.environ.get(PROJ_CHECK, "0") not in ("", "0")
#: `PROJ_CHECK`'s counts: the shortcuts checked equal, by name.
_PROJ_COUNTS: dict = {}


def _proj_checked(name: str) -> None:
    """`PROJ_CHECK`: one shortcut of `name` checked equal; told at 1, 10, 100 and every 100000 of a name."""
    n = _PROJ_COUNTS[name] = _PROJ_COUNTS.get(name, 0) + 1
    if n in (1, 10, 100) or n % 100000 == 0:
        _proj_told(f"{name} at {n}")


def _proj_told(when: str = "at exit") -> None:
    import logging

    logging.getLogger(__name__).info("compass: KV projection check, pid %d, %s: %s checked equal", os.getpid(), when,
                                     ", ".join(f"{k} {v}" for k, v in sorted(_PROJ_COUNTS.items())) or "none")


if _PROJ_CHECK:
    import atexit

    atexit.register(_proj_told)


def share_nic() -> bool:
    """Whether ``COMPASS_KV_SERVE_SHARE_NIC=1`` is set in this process."""
    return os.environ.get(SHARE_NIC, "0") == "1"


class Scope(enum.Enum):
    """Which side of the node boundary a transfer crosses.

    The spec carries a latency and a bandwidth for each, and they differ by
    enough that picking the wrong one is not a small error.
    """

    INTRA_NODE = "intra_node"
    INTER_NODE = "inter_node"


#: The link fields of `ServeModel`, every one stated or none (opt-in).
SERVE_FIELDS = (
    "serve_chunk_bytes",
    "serve_call_bandwidth_bytes_per_s",
    "serve_call_s",
    "serve_gather_s",
    "serve_gather_one_s",
    "serve_stagger_s",
    "serve_device_wait",
)


@dataclass(frozen=True, slots=True)
class ServeModel:
    """How a prefill stage serves its share of one transfer under load: the
    link's ``serve_*`` fields (opt-in), fitted on a recorded run's KV writes.

    Each pipeline stage writes its own layers' KV, one write a decode rank
    (`writes`, decode's TP: TP1 prefill landing on TP4 decode), as Mooncake's
    stage workers do. A write moves its bytes in calls of `chunk_bytes`, each
    gathered on the stage's device before its RDMA call. A call asked at `e`
    is gathered once the stage's device has run `device_wait` of the work its
    host had enqueued by then (`DeviceQueue.reached`), then moves its bytes at
    `call_bandwidth_bytes_per_s`, `call_s` after; the next is asked as it
    ends. A write's first call waits `gather_s + gather_one_s / calls` more,
    and write ``j`` of a transfer is asked ``j x stagger_s / calls`` after the
    first. On MiniMax-M3.1's CAL record (#3720) a write of one call waited
    ~11 ms before its first RDMA post and one of 25 or more ~2.5 ms, a
    stage's single-call writes started ~1.4 ms apart, the calls moved 8 MiB
    each at ~8-11 GB/s, and under load a write's calls came in bursts at its
    stage's forwards' device ends: at c120, transfers over 2 GB took 1.05 s at
    p50 where a lone write's rate prices ~0.15 s.
    """

    chunk_bytes: int
    call_bandwidth_bytes_per_s: float
    call_s: float
    gather_s: float
    gather_one_s: float
    stagger_s: float
    device_wait: float
    writes: int = 1

    def __post_init__(self) -> None:
        if self.chunk_bytes < 1 or self.writes < 1:
            raise ValueError(
                f"a serve model moves calls of {self.chunk_bytes} bytes over "
                f"{self.writes} writes; both must be at least 1"
            )
        if self.call_bandwidth_bytes_per_s <= 0:
            raise ValueError("serve_call_bandwidth_bytes_per_s must be positive")
        if min(self.call_s, self.gather_s, self.gather_one_s, self.stagger_s) < 0:
            raise ValueError("a serve model's seconds must not be negative")
        if not 0.0 <= self.device_wait <= 1.0:
            raise ValueError(
                f"serve_device_wait is a fraction of the device's backlog, got "
                f"{self.device_wait}"
            )

    @classmethod
    def from_spec(cls, spec, scope: Scope) -> ServeModel | None:
        """The *scope* link's serve model, None where it states no
        ``serve_*`` field; refused where it states some and not all."""
        link = f"interconnect.{scope.value}"
        got = {f: spec.values.get(f"{link}.{f}") for f in SERVE_FIELDS}
        if all(v is None for v in got.values()):
            return None
        if missing := [f for f, v in got.items() if v is None]:
            raise ValueError(
                f"the {scope.value} link states some serve fields and not "
                f"{', '.join(missing)}: a stage's serving is priced from all of them"
            )
        return cls(
            chunk_bytes=int(got["serve_chunk_bytes"]),
            call_bandwidth_bytes_per_s=float(got["serve_call_bandwidth_bytes_per_s"]),
            call_s=float(got["serve_call_s"]),
            gather_s=float(got["serve_gather_s"]),
            gather_one_s=float(got["serve_gather_one_s"]),
            stagger_s=float(got["serve_stagger_s"]),
            device_wait=float(got["serve_device_wait"]),
        )

    def calls(self, nbytes: float) -> int:
        """The calls one write of *nbytes* takes, at least one."""
        return max(1, math.ceil(nbytes / self.chunk_bytes))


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
        #: ``COMPASS_HOST_LAUNCH_PD=1`` (`connector.HOST_LAUNCH_PD`): a list the
        #: serving stage keeps, to which each decided call appends its RDMA
        #: span ``(start, end)``, from its gather's end to its bytes' (the
        #: record's ``rdma`` call); None, nothing is logged.
        self.log: list | None = None
        #: ``COMPASS_HOST_GIL_TOKEN=1`` (`gil_token.GIL_TOKEN`): the serving stage's busy segments
        #: (`gil_token.Segments`), told of each call's end as `settle_ps` decides it; None, nothing is told.
        self.gil = None

    def spans_ahead(self, until: float, queue: DeviceQueue) -> list:
        """``COMPASS_HOST_LAUNCH_PD=1``: the RDMA spans ``(start, end)`` of the
        calls asked by `until` that are not decided yet, as `advance` will
        decide them on `queue`, deciding nothing. A call's gather reads only
        the forwards launched by its ask, which a stage's forwards returned so
        far hold for any ask before its next launch, so the spans are the ones
        `advance` logs later; under `settle_shared` a call's share is not
        known before it is decided, and its span is taken alone."""
        s = self.serve
        out = []
        if self.done is not None:
            return out
        for ask, left, first in self.writes:
            while left > 0 and ask <= until:
                e = ask
                wait = s.device_wait * (queue.reached(e) - e)
                f = s.gather_s + s.gather_one_s / self.n if first else 0.0
                moved = min(float(s.chunk_bytes), left)
                ask = e + wait + f + s.call_s + moved / s.call_bandwidth_bytes_per_s
                out.append((e + wait + f, ask))
                left -= moved
                first = False
        return out

    def next_ask(self) -> float:
        """The earliest call not yet decided."""
        return min(w[0] for w in self.writes if w[1] > 0)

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
                if self.log is not None:
                    self.log.append((e + wait + first, w[0]))
        if any(w[1] > 0 for w in self.writes):
            return None
        self.done = max(w[0] for w in self.writes)
        return self.done

    def step(self, queue: DeviceQueue, share: float) -> None:
        """Decide the earliest undecided call alone, its bytes moving at
        `share` of the call rate (`settle_shared`); the transfer is done once
        no write has bytes left."""
        s = self.serve
        w = min((w for w in self.writes if w[1] > 0), key=lambda w: w[0])
        e = w[0]
        wait = s.device_wait * (queue.reached(e) - e)
        first = s.gather_s + s.gather_one_s / self.n if w[2] else 0.0
        moved = min(float(s.chunk_bytes), w[1])
        w[0] = e + wait + first + s.call_s + moved / (s.call_bandwidth_bytes_per_s * share)
        w[1] -= moved
        w[2] = False
        if self.log is not None:
            self.log.append((e + wait + first, w[0]))
        if not any(w[1] > 0 for w in self.writes):
            self.done = max(w[0] for w in self.writes)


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
#: before its RDMA call counts as long, in ms (the record's analysis bar, #3720 E6).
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
        # `settle_serial` (COMPASS_KV_CALL_GAP / COMPASS_KV_CALL_NIC_SHARE): each write's seconds of per-call gaps, the
        # sum of the tasks in service read at its gaps, and of the calls on the NIC counted at its calls' starts.
        self.gapped = [0.0] * n
        self.wsum = [0] * n
        self.nsum = [0] * n

    def notice_at(self) -> float:
        """``COMPASS_KV_HELPER_HOST=1``: when the transfer's write-done leaves -- each write's end less its B (the worker
        frees B after its write-done), the latest of them; the transfer's end (`done`) is the latest worker free."""
        return max(w[0] - b for w, b in zip(self.writes, self.hh_b))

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
                if self.log is not None:
                    self.log.append((e + wait + first, w[0]))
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

    def decide(self, j: int, law, nic: bool, tasks_at, on_wire) -> tuple:
        """`settle_serial`: decide write `j`'s next call as `advance` does, its
        wait and gather unchanged; with `nic` its bytes move at `law`'s
        `CallLaw.call` with ``1 + on_wire(start)`` calls on the NIC, else at
        the serve model's call price; with `tasks_at` (call gap) a call that
        leaves bytes asks the next ``law.gap(tasks_at(end))`` after its end,
        `tasks_at` the stage's write tasks in service then. Returns the call's
        RDMA span ``(start, end)``."""
        s, w = self.serve, self.writes[j]
        e = w[0]
        wait = max(0.0, self.launched(e) - e) if self.serial[j] else 0.0
        first = s.gather_s + s.gather_one_s / self.n if w[2] else 0.0
        moved = min(float(s.chunk_bytes), w[1])
        start = e + wait + first
        if not nic:
            end = start + s.call_s + moved / s.call_bandwidth_bytes_per_s
        else:
            n = 1 + on_wire(start)
            end = start + law.call(moved, n)
            self.nsum[j] += n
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
        if self.log is not None:
            self.log.append((start, end))
        return start, end


#: ``COMPASS_KV_CALL_GAP=1`` (opt-in, under ``COMPASS_KV_SERIAL_SLOTS=1``; unset
#: or 0, nothing changes; #3720 COMBO2): between two RDMA calls of one write
#: ATOM's send worker runs Python under its process's GIL -- the next staging
#: slot, ``gather_units``' launches, the descriptors, the pybind list
#: conversion into ``batch_transfer_sync_write`` and the READY notice
#: (mooncake_connector ``_execute_staged_transfer`` / ``_write_staging_slot``
#: / ``_rdma_write``), shared with the stage's other send workers. Each call
#: that leaves bytes asks the next `CallLaw.gap` of the stage's write tasks in
#: service at its end after it ends (item 66: g0 + g1 x S(w), S the launch-pool
#: law's shape on lpoolhm4's K / c1 / c2).
CALL_GAP = "COMPASS_KV_CALL_GAP"
#: ``COMPASS_KV_CALL_NIC_SHARE=1`` (opt-in, under ``COMPASS_KV_SERIAL_SLOTS=1``;
#: unset or 0, nothing changes; #3720 COMBO2): each RDMA call costs `CallLaw.call`:
#: a fixed part, then its bytes at the lower of a lone call's rate and the
#: stage NIC's capacity over the calls on it at its start, itself included.
#: Replaces the serve model's ``serve_call_s + bytes / serve_call_bandwidth``.
CALL_NIC_SHARE = "COMPASS_KV_CALL_NIC_SHARE"
#: The JSON file both switches read their law from (`CallLaw.load`).
CALL_LAW = "COMPASS_KV_CALL_LAW"


def call_gap_on() -> bool:
    """`CALL_GAP` set to anything but 0."""
    return os.environ.get(CALL_GAP, "0") not in ("", "0")


def call_nic_share_on() -> bool:
    """`CALL_NIC_SHARE` set to anything but 0."""
    return os.environ.get(CALL_NIC_SHARE, "0") not in ("", "0")


@dataclass(frozen=True, slots=True)
class CallLaw:
    """`CALL_GAP` / `CALL_NIC_SHARE`: a send worker's per-call law, every field
    in seconds or bytes per second, read from the ``law`` object of the file
    `CALL_LAW` names (`load`; all fields stated or refused).

    ``gap(w) = gap_g0_s + gap_g1_s x (gap_c1_s w + gap_c2_s w^2) / gap_k_s``;
    ``call(b, n) = call_c0_s + b x max(1 / call_solo_bytes_per_s, n /
    call_nic_bytes_per_s)``. On MiniMax-M3.1's CAL records (#3720, items 66 and
    COMBO2; 10 folds) the gap was 0.38 + 0.27 x S(w) ms, a lone 8 MiB call took
    0.64 ms (0.222 ms + 20.0 GB/s) and the calls sharing a stage's NIC moved
    26.7 GB/s together."""

    gap_g0_s: float
    gap_g1_s: float
    gap_k_s: float
    gap_c1_s: float
    gap_c2_s: float
    call_c0_s: float
    call_solo_bytes_per_s: float
    call_nic_bytes_per_s: float

    def __post_init__(self) -> None:
        if min(self.gap_g0_s, self.gap_g1_s, self.gap_c1_s, self.gap_c2_s, self.call_c0_s) < 0:
            raise ValueError("a call law's seconds must not be negative")
        if self.gap_k_s <= 0 or self.call_solo_bytes_per_s <= 0:
            raise ValueError("a call law's gap_k_s and call_solo_bytes_per_s must be positive")
        if self.call_nic_bytes_per_s < self.call_solo_bytes_per_s:
            raise ValueError(
                f"a NIC of {self.call_nic_bytes_per_s} B/s under one call's rate "
                f"{self.call_solo_bytes_per_s} B/s: a lone call could not reach its own"
            )

    @classmethod
    def load(cls, path: str) -> CallLaw:
        """The law in the JSON file at `path` (its ``law`` object)."""
        import json

        with open(path) as f:
            doc = json.load(f)
        law = doc.get("law") if isinstance(doc, dict) else None
        if not isinstance(law, dict):
            raise ValueError(f"{path} holds no 'law' object")
        names = [f.name for f in dataclasses.fields(cls)]
        if missing := [n for n in names if not isinstance(law.get(n), (int, float))]:
            raise ValueError(f"{path}: the call law states no {', '.join(missing)}")
        return cls(**{n: float(law[n]) for n in names})

    def gap(self, w: int) -> float:
        """The per-call gap with `w` write tasks in service."""
        return self.gap_g0_s + self.gap_g1_s * (self.gap_c1_s * w + self.gap_c2_s * w * w) / self.gap_k_s

    def call(self, nbytes: float, n: int) -> float:
        """One call of `nbytes` with `n` calls on the stage's NIC, itself included."""
        return self.call_c0_s + nbytes * max(1.0 / self.call_solo_bytes_per_s, n / self.call_nic_bytes_per_s)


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

    def after(self, t: float) -> list:
        """The starts and ends past `t`."""
        return self._s[bisect.bisect_right(self._s, t):] + self._e[bisect.bisect_right(self._e, t):]


def settle_serial(jobs, until: float, before: bool, law: CallLaw, gap: bool, nic: bool, wire: Wire, spans: Wire, cap: int,
                  first: tuple | None = None) -> float | None:
    """`CALL_GAP` / `CALL_NIC_SHARE`: decide every call asked by `until`
    (before it, with `before`) of one stage's `SerialServe` jobs, across them
    in the order their RDMA posts start (`SerialServe.call_start`; ties by
    job, then write), each by `SerialServe.decide`: its worker's wait as
    `SerialServe.advance` prices it, its bytes over the NIC with the calls
    decided on it at its start (`wire`), the next call's gap from the stage's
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
        start, end = job.decide(j, law, nic, tasks if gap else None, wire.count)
        wire.add(start, end)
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
#: ``COMPASS_KV_CALL_GAP=1``; refused beside ``COMPASS_KV_CALL_NIC_SHARE``, whose
#: start-fixed price it replaces; unset or 0, nothing changes; #3720 L6 e8sfu): a
#: serving stage's NIC (stage k's P->D writes go out on rdma<k> only) is shared as a
#: fair-share fluid by the calls on it. After `PSLaw.call_ps_c0_s` a call moves its
#: bytes at ``min(R, C / (n_pd + pg n_get + pp n_put))``, ``n_pd`` the stage's calls
#: on the wire, itself included, ``n_get`` / ``n_put`` its rank's Store get / put
#: windows in flight (`NicPS.gets` / `NicPS.puts`, empty unless the Store reports
#: them); the rate is re-read whenever that set changes, so a call that starts
#: later slows the ones already on the wire. The stage's call issues pass one FIFO
#: token held `PSLaw.call_ps_issue_hold_s` each (the send workers' per-call
#: GIL-held Python): a call asked at the same time as another's issue posts after
#: it. On MiniMax-M3.1's CAL records (#3720 L6, rules/E8FU_SEL_RULE eb3ceaf5) two
#: equal calls posted within 20 us moved together to c0 + 2b / ~26 GB/s and ended
#: together (fair share, not FIFO), and a completion beside another raised the
#: next post by ~0.15 ms (p50); with the gap law kept, the fluid at C 30 GB/s, a
#: get weighing 1.5 calls and a put 0.5, and the token at 0.15 ms reproduced the
#: records' calls, writes in service, spans and calls on the wire where a
#: start-fixed share (COMBO2) under-priced the calls at c160 and an unserialized
#: fluid moved the calls in lock-step (twice the real calls on the wire).
CALL_NIC_PS = "COMPASS_KV_CALL_NIC_PS"


def call_nic_ps_on() -> bool:
    """`CALL_NIC_PS` set to anything but 0."""
    return os.environ.get(CALL_NIC_PS, "0") not in ("", "0")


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
            doc = json.load(f)
        law = doc.get("law") if isinstance(doc, dict) else None
        if not isinstance(law, dict):
            raise ValueError(f"{path} holds no 'law' object")
        names = [f.name for f in dataclasses.fields(cls)]
        if missing := [n for n in names if not isinstance(law.get(n), (int, float))]:
            raise ValueError(f"{path}: the fair-share law states no {', '.join(missing)}")
        return cls(**{n: float(law[n]) for n in names})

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
    the rate there taken off (`late` counts them); the calls ended before are not
    re-priced -- `settle_serial`'s 'decided once' carried to the fluid."""

    def __init__(self, law: PSLaw) -> None:
        self.law = law
        self.flows: dict = {}
        self.where: dict = {}
        self.seq = 0
        self.tl = -math.inf
        self.token = -math.inf
        self.gets, self.puts = Wire(), Wire()
        self.late = 0
        # the calls asked but not yet posted when a pass stopped: (id(job), write) -> [kind ('ready' / 'post'), time, worker wait, job,
        # write]; posted by the pass that reaches their time
        self.pend: dict = {}
        # COMPASS_STORE_GET_NIC=1: the calls ended on the wire (a Wire) and those not yet
        # told to the head (`connector.pd_note`); None: not kept.
        self.done = None
        self.done_new = None
        # `next_end`'s last answer and what it read (#3720 L6 commit 6: the same answer, computed once)
        self._ne_key = None
        self._ne_val = None
        # `PROJ_CHECK`: an answer a clone took from its original (`clone`), computed again once and compared; and the
        # versions of the Store windows a clone shares with its original, which no pass of the clone may change
        self._ne_check = False
        self._shared_ver = None
        # `next_end`'s walk cut at a horizon (#6597 batch 7): (key, t, flows as walked) to go on from, for this fluid
        self._ne_walk = None
        # `contention.Contention` (COMPASS_HOST_LAUNCH_RUN's law; None: unset): the stage's law, its writes' waits for the
        # device and its calls ended on the wire (each a Wire), and its latest launches, each [start, end as far as known].
        self.hc = self.idle = self.ended = self.launches = None
        # `send_card.SEND_CARD` (None and empty: unset): the rank's Store copies as the fluid takes them (`send_card.Played`), and
        # when the calls whose bytes are through are back, by seq (`turns` counts them: `next_end`'s cache reads it).
        self.played = None
        self.back: dict = {}
        self.turns = 0

    def contend(self, law) -> None:
        """`contention`: price the stage's send workers by `law`."""
        self.hc, self.idle, self.ended, self.launches = law, Wire(), Wire(), []

    def launching(self, t: float) -> bool:
        """`contention`: whether the stage's main thread launches a forward at `t`."""
        return any(s <= t < e for s, e in self.launches)

    def on_wire(self, t: float) -> int:
        """`contention`: the calls on the wire at `t`, a time the fluid has reached or, for the calls on it now, a later one."""
        return self.ended.count(t) + sum(1 for f in self.flows.values() if f[2] <= t)

    def clone(self, remap: dict) -> NicPS:
        """A copy whose calls belong to the jobs ``remap[id(job)]`` (`first_done`'s
        clones); the windows are copied, the original left as it was."""
        c = NicPS(self.law)
        c.seq, c.tl, c.token, c.late = self.seq, self.tl, self.token, self.late
        c.back = dict(self.back)
        # The Store windows are shared, not copied: a pass (`settle_ps`, `next_end`, `advance`) reads them and never
        # adds or forgets one (#6597 batch 5); `PROJ_CHECK` checks their versions after the clone's pass (`unshared`).
        c.gets, c.puts, c.turns = self.gets, self.puts, self.turns
        if _PROJ_CHECK:
            c._shared_ver = (self.gets.ver, self.puts.ver)
        if self.hc is not None:
            c.hc, c.idle, c.launches = self.hc, self.idle.copy(), self.launches
        for s, f in self.flows.items():
            job = remap[id(f[3])]
            c.flows[s] = [f[0], f[1], f[2], job, f[4], f[5]]
            c.where[(id(job), f[4])] = s
        for (_, j), p in self.pend.items():
            job = remap.get(id(p[3]))
            if job is not None:
                c.pend[(id(job), j)] = [p[0], p[1], p[2], job, j]
        # `next_end`'s answer, where the original's is its current one: the clone's flows, windows, tl, seq and back
        # are the original's, so its key is the same tuple and the answer the one it would compute (#6597 batch 5)
        if self._ne_key is not None and self._ne_key == self._ne_now():
            c._ne_key, c._ne_val, c._ne_check = self._ne_key, self._ne_val, _PROJ_CHECK
        return c

    def _ne_now(self) -> tuple:
        """`next_end`'s cache key for the fluid as it is now."""
        return (self.tl, self.seq, len(self.flows), self.gets, self.gets.ver, self.puts, self.puts.ver, self.turns)

    def unshared(self) -> None:
        """`PROJ_CHECK`: the Store windows this clone shares with its original are as they were at the clone."""
        if self._shared_ver is not None and self._shared_ver != (self.gets.ver, self.puts.ver):
            raise RuntimeError(f"{PROJ_CHECK}: a clone's pass changed the Store windows it shares: {self._shared_ver} -> "
                               f"{(self.gets.ver, self.puts.ver)}")
        if self._shared_ver is not None:
            _proj_checked("NicPS.clone.windows")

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

    def next_end(self, horizon: float = math.inf):
        """``(time, seq)`` of the earliest end of a call on the wire were no call to
        start (None with none). With a `horizon`, None too once the walk has passed it
        (strictly) with no end: every end then lies past `horizon` (`settle_ps` reads
        an end only to compare it with its next event there). The walk is kept, and a
        later call on the same fluid goes on from it: the same steps, so the same answer."""
        if not self.flows:
            return None
        # what the answer reads: the flows change only with tl (`advance`), seq (a post) or their count (an end)
        key = (self.tl, self.seq, len(self.flows), self.gets, self.gets.ver, self.puts, self.puts.ver, self.turns)
        inherited = None
        if key == self._ne_key:
            if not self._ne_check:
                return self._ne_val
            inherited, self._ne_check = self._ne_val, False  # `PROJ_CHECK`: the clone's taken answer, computed again
        n, back = len(self.flows), self.back
        w = self._ne_walk
        if w is not None and w[0] == key and inherited is None:  # a walk cut short on this fluid: on from where it stopped
            if w[1] > horizon:  # past it, not at it: an end can still lie at exactly the walk's time (bytes rounding to 0)
                if _PROJ_CHECK:
                    self._ne_horizon_check(horizon, None)
                return None
            t, fl, copied = w[1], w[2], True
            if _PROJ_CHECK:
                _proj_checked("NicPS.next_end.resumed")
        else:
            fl, copied = self.flows, False  # read in place; copied (bytes left, bytes start) once a window passes a boundary
            t = self.tl
        while True:
            gets, puts, nb = self._wstate(t)
            r = self.law.rate(n, gets, puts)
            nxt = min([nb] + [f[1] for f in fl.values() if f[1] > t])
            best = None
            for s, f in fl.items():
                if f[1] <= t:
                    e = t + max(f[0], 0.0) / r if s not in back else back[s]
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
            # no end by `horizon`: every end lies past it. Strictly past: at t == horizon a flow whose bytes rounded to
            # 0 or below at this boundary ends at exactly t, which settle_ps takes before an event at `horizon` (te <= tq)
            # (not where a clone's taken answer is being checked, `PROJ_CHECK`: that walk runs whole and is compared below;
            # a run without the check returns the taken answer at the key's first test and never walks here)
            if t > horizon and inherited is None:  # the walk kept to go on from
                self._ne_walk = (key, t, fl)
                if _PROJ_CHECK:
                    self._ne_horizon_check(horizon, None)
                return None
        if _PROJ_CHECK and (self._ne_walk is not None and self._ne_walk[0] == key):
            self._ne_horizon_check(horizon, best)
        self._ne_walk = None
        if inherited is not None:
            if inherited != best:
                raise RuntimeError(f"{PROJ_CHECK}: a clone took next_end {inherited!r} from its original, computed {best!r}")
            _proj_checked("NicPS.next_end.inherited")
        self._ne_key, self._ne_val = key, best
        return best

    def _ne_horizon_check(self, horizon: float, got) -> None:
        """`PROJ_CHECK`: `next_end`'s answer at `horizon` (`got`: None for "past the horizon", or a resumed walk's end)
        against a whole walk from tl on a fresh copy of the flows."""
        fl, t, n, back = {s: [f[0], f[1]] for s, f in self.flows.items()}, self.tl, len(self.flows), self.back
        while True:
            gets, puts, nb = self._wstate(t)
            r = self.law.rate(n, gets, puts)
            nxt = min([nb] + [f[1] for f in fl.values() if f[1] > t])
            best = None
            for s, f in fl.items():
                if f[1] <= t:
                    e = t + max(f[0], 0.0) / r if s not in back else back[s]
                    if best is None or (e, s) < best:
                        best = (e, s)
            if best is not None and best[0] <= nxt:
                break
            for f in fl.values():
                x = max(t, f[1])
                if nxt > x:
                    f[0] -= r * (nxt - x)
            t = nxt
        if got is None and not best[0] > horizon:
            raise RuntimeError(f"{PROJ_CHECK}: next_end said no end by {horizon!r}, the whole walk ends {best!r}")
        if got is not None and got != best:
            raise RuntimeError(f"{PROJ_CHECK}: next_end's resumed walk gave {got!r}, the whole walk {best!r}")
        _proj_checked("NicPS.next_end.horizon" if got is None else "NicPS.next_end.resumed_end")

    def ends(self) -> dict:
        """Each call's end on the wire were no call to start, by seq."""
        c = NicPS(self.law)
        c.tl, c.gets, c.puts = self.tl, self.gets, self.puts
        c.flows = {s: [f[0], f[1], f[2], None, f[4], f[5]] for s, f in self.flows.items()}
        c.back = dict(self.back)
        out = {}
        while c.flows:
            t, s = c.next_end()
            c.advance(t)
            del c.flows[s]
            c.back.pop(s, None)
            out[s] = t
        return out

    def forget_before(self, floor: float) -> None:
        """Drop the Store windows ended before `floor` (`Wire.forget_before`)."""
        self.gets.forget_before(floor)
        self.puts.forget_before(floor)
        if self.hc is not None:
            self.idle.forget_before(floor)
            self.ended.forget_before(floor)
        if self.done is not None:
            self.done.forget_before(floor)
            self.done_new[:] = [c for c in self.done_new if c[1] >= floor]

    def live(self) -> list:
        """The calls on the wire, ``(post, end were nothing new to come)``."""
        ends = self.ends()
        return [(self.flows[s][2], e) for s, e in sorted(ends.items())]


#: Set to anything but 0 (opt-in, untimed: the repeat runs): each `spans_average` is also computed by the walk it
#: replaces (`_spans_average_walk`) and must have the same bits, or the run raises "COMPASS_SPANS_CHECK: ..."; the
#: count is logged ("compass: spans check, ...") at 1, 10, 100, every 100000 and at exit. Read once, at import.
SPANS_CHECK = "COMPASS_SPANS_CHECK"
_SPANS_CHECK = os.environ.get(SPANS_CHECK, "0") not in ("", "0")
#: `SPANS_CHECK`'s count: the calls checked equal.
_SPANS_COUNT = [0]


def _spans_told(when: str = "at exit") -> None:
    import logging

    logging.getLogger(__name__).info("compass: spans check, pid %d, %s: %d calls checked equal", os.getpid(), when,
                                     _SPANS_COUNT[0])


if _SPANS_CHECK:
    import atexit

    atexit.register(_spans_told)


def spans_average(done: Wire, live, a: float, b: float) -> float:
    """The time-averaged count over ``[a, b]`` of the spans in `done` and of the
    ``(start, end)`` in `live` (each cut at `b`).

    The sum is `_spans_average_walk`'s, term by term in its order: a span of
    `done` that starts (ends) before `a` adds (gives back) ``b - max(s, a)``,
    which is ``b - a`` for each, so that one float is added (given back) as
    many times; one starting (ending) in ``[a, b)`` adds (gives back) ``b - s``
    as before. No slice of the spans before `a` and no ``max`` for them."""
    if b <= a:
        return 0.0
    starts, ends = done._s, done._e
    v = b - a
    area = 0.0
    hi = bisect.bisect_left(starts, b)
    lo = bisect.bisect_left(starts, a, 0, hi)
    for _ in itertools.repeat(None, lo):
        area += v
    for s in starts[lo:hi]:
        area += b - s
    hi = bisect.bisect_left(ends, b)
    lo = bisect.bisect_left(ends, a, 0, hi)
    for _ in itertools.repeat(None, lo):
        area -= v
    for e in ends[lo:hi]:
        area -= b - e
    for s, e in live:
        area += max(0.0, min(e, b) - max(s, a))
    out = area / (b - a)
    if _SPANS_CHECK:
        import struct

        walked = _spans_average_walk(done, live, a, b)
        if struct.pack("<d", walked) != struct.pack("<d", out):
            raise RuntimeError(
                f"{SPANS_CHECK}: spans_average over [{a!r}, {b!r}], {len(starts)} spans and {len(live)} live, gave "
                f"{out.hex()}, the walk {walked.hex()}"
            )
        _SPANS_COUNT[0] += 1
        n = _SPANS_COUNT[0]
        if n in (1, 10, 100) or n % 100000 == 0:
            _spans_told(f"at {n}")
    return out


def _spans_average_walk(done: Wire, live, a: float, b: float) -> float:
    """`spans_average` as it was, walking every span of `done` before `b`
    (`SPANS_CHECK`)."""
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
    """`spans_average`'s sum read from the spans of `done` that start or end inside ``[a, b)`` (`PUT_NIC`, a
    put a save step): those open at `a` cover all of it, each starting inside covers ``b - start``, each
    ending inside gives back ``b - end``; no pass over the spans before `a`."""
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
#: and ``COMPASS_STORE_STAGE_STREAM=1``; unset or 0, nothing changes; #3720 L6): the
#: Store's head prices each load window's get on the stage NIC it shares with the
#: stage's P->D calls (the reverse of `CALL_NIC_PS`'s windows): its bytes, the
#: window's chunks times the stage's chunk bytes, move at ``min(Rg, pg C / (n_pd + pg
#: (n_get + 1) + pp n_put))``, `CALL_NIC_PS`'s C / pg / pp, ``n_pd`` the stage's
#: calls on the wire averaged over the get's lone duration before its start, ``n_get``
#: / ``n_put`` the rank's other windows in flight then. On MiniMax-M3.1's CAL records a
#: lone get moved ~20 GB/s and 2.5-3x slower with 5+ calls on the wire; the Store
#: entry's flat per-chunk get price could not follow it (Cell C located the same
#: rise, 0.077 -> 0.14-0.18 ms per chunk, under the P->D surge).
#:
#: `GET_LAYOUT` (part of `GET_NIC`, no switch of its own; #3720 L6 commit 7, L12's locate): Rg and
#: C were fitted with the CAL entry (one owner a pool, one node); a run entry whose per-chunk
#: get differs carries the Store layout (item 35's factor: the TGT g35 entry's is .53 of CAL's),
#: so the get's Rg and its capacity term are divided by the run entry's per-chunk get over the
#: law's (``store_get_floor_s_per_chunk``, `GetNicLaw.layout`): 1.0 exactly on the CAL entry
#: (and the cal400 entry, whose per-chunk gets are the same), where nothing changes.
GET_LAYOUT = "store_get_floor_s_per_chunk"
GET_NIC = "COMPASS_STORE_GET_NIC"


def get_nic_on() -> bool:
    """`GET_NIC` set to anything but 0."""
    return os.environ.get(GET_NIC, "0") not in ("", "0")


#: ``COMPASS_STORE_PUT_NIC=1`` (opt-in, refused without `GET_NIC` -- and so `CALL_NIC_PS` and
#: ``COMPASS_KV_CALL_NIC_STORE=1``; unset or 0, nothing changes; #3720 L6, PUTNIC_SEL_RULE.2 arm B): the
#: Store's head prices each save step's put on the fluid of the stage NIC as `GET_NIC` prices a get: its
#: bytes, the put's chunks times the stage's chunk bytes, move at ``min(Rf, pp C / (n_pd + pg n_get + pp
#: (n_put + 1)))``, Rf the run's own per-chunk put over a chunk's bytes (a put alone is priced as before,
#: exactly), ``n_pd`` the stage's calls on the wire (as `GET_NIC` reads them) and ``n_get`` / ``n_put`` the
#: rank's other get / put windows, each averaged over the put's lone duration before its start. On
#: MiniMax-M3.1's CAL records a lone put moved at the floor and 2.5-9x slower with GETs and P->D calls on its
#: NIC (item 80); the flat per-chunk put could not follow it (the c160 save backlog fell short of real).
PUT_NIC = "COMPASS_STORE_PUT_NIC"


def put_nic_on() -> bool:
    """`PUT_NIC` set to anything but 0."""
    return os.environ.get(PUT_NIC, "0") not in ("", "0")


@dataclass(frozen=True)
class GetNicLaw:
    """`GET_NIC`: per pipeline stage, a lone get's rate
    (``store_get_solo_bytes_per_s``) and a chunk's bytes (``store_get_chunk_bytes``),
    and per rank the per-chunk get of the Store entry the law was fitted with
    (``store_get_floor_s_per_chunk``: ``stage_stream.load[k][1]`` of the CAL entry;
    a run entry's own over it is its Store layout, which scales the get: `GET_LAYOUT`),
    read from the ``law`` object of the file `CALL_LAW` names (`load`, which requires
    all three; None here only where a test builds one)."""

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
            out[n] = tuple(float(x) for x in v)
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
    when the slot is asked. (Ported from #5841 onto the second landing: what the
    second landing's fluid reads besides -- `contention`'s launches, a launch run's
    kernel-launch end and amended window, `send_card`'s played Store copies -- has
    the connector project again at its next change of state, as before.)"""

    at: float
    until: float
    read: float
    writes: bool

    def holds(self, now: float, new: float, writes: bool) -> bool:
        """Whether a projection at `now` gives `at` again: `new` the earliest
        launch of a forward the stage took since (``inf`` for none, ``-inf`` once
        a write request started, a Store window joined, the stage forgot what
        its fluid still reads, or anything else it read changed), `writes` whether
        write requests wait for the send pool now. A write request that ended
        needs nothing: its end either set `at`, and the clock is past `until`, or
        lies past `at`, and nothing reads an ended write."""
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
    its bytes stay with the write. The worker's wait, the long-gap count, the
    calls on the NIC at the post (``nsum``) and the log are kept as `decide` keeps
    them. With `first` (`first_done`, ``until`` inf) it stops once nothing left
    can end before the earliest transfer (with `writes`, write) end past `after`
    it has decided, and returns it (``inf`` for none) as a `Projection`, with what
    deciding it read that the stage's later passes could read otherwise; without,
    the pass's own `Projection`, its `at` ``inf`` (a note's, `project_ps`)."""
    ps = nic.law
    hold = ps.call_ps_issue_hold_s
    back_s = getattr(ps, "back_s", None)  # `send_card.CardLaw`: a call is back once its worker has the lock
    # For a `Projection`: the latest ask whose serial wait was read, whether a first slot's helper-host head was
    # priced, the earliest push of a call popped after a tied one of a later write, and the end that set `best`.
    # Each heap entry carries the time of the event that pushed it (`at`; the first loop's, -inf).
    read, heads, crossed, found, at, last, prev = -math.inf, False, math.inf, math.inf, -math.inf, None, None

    # The writes with bytes left, counted once and kept as the pass ends them (`end_call`, the only place a write's
    # bytes change here): at a `t` no job arrived after, every job counts, and the count is the recount's
    # (jgong5/ATOM#6597 batch 5: the recount over every write at each end was a seventh of a P stage's work).
    live_n = sum(1 for job in jobs for w in job.writes if w[1] > 0)
    a_last = max((job.a for job in jobs), default=-math.inf)

    def tasks(t: float) -> int:
        if t >= a_last:
            live = live_n
            if _PROJ_CHECK:
                again = sum(1 for job in jobs if job.a <= t for w in job.writes if w[1] > 0)
                if again != live:
                    raise RuntimeError(f"{PROJ_CHECK}: settle_ps' writes with bytes left at {t!r}: kept {live}, recounted {again}")
                _proj_checked("settle_ps.tasks")
        else:
            live = sum(1 for job in jobs if job.a <= t for w in job.writes if w[1] > 0)
        return min(cap, live + spans.count(t))

    def asked(w) -> bool:
        return w[1] > 0 and (w[0] < until if before else w[0] <= until)

    hc = nic.hc

    def contenders(t: float, own: int = 0) -> int:
        """`contention`: what a send worker meets at `t`, a call's end just taken off the wire: the write tasks in service (and
        `own`, a write that has just moved its last byte) less those on the wire or waiting for the device, and the launch."""
        return max(1, min(cap, tasks(t) + own) - len(nic.flows) - nic.idle.count(t)) + nic.launching(t)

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
        if hc is not None:  # `contention`: the head lies before a write's first ask (`connector._pool_start`)
            t = e + wait
            if wait >= hc.idle_s:
                nic.idle.add(e, t)
        elif job.hh is not None and job.writes[j][2]:  # COMPASS_KV_HELPER_HOST: the first slot's host head at m(ask)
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
        nonlocal best, found, live_n
        f = nic.flows.pop(seq)
        nic.back.pop(seq, None)
        job, j = f[3], f[4]
        del nic.where[(id(job), j)]
        w = job.writes[j]
        had = w[1] > 0
        w[1] -= f[5]
        if had and not w[1] > 0:  # its last bytes: one write with bytes left fewer (`tasks`)
            live_n -= 1
        w[0] = t
        if job.log is not None:
            job.log.append((f[2], t))
        if job.gil is not None:  # COMPASS_HOST_GIL_TOKEN: the call's end on the stage's busy segments
            job.gil.call_end(t, job, j, job.calls[j] == 1, w[1] > 0, f[2])
        if nic.ended is not None:  # `contention`: the launch beside it reads the calls on the wire
            nic.ended.add(f[2], t)
        if nic.done is not None:  # COMPASS_STORE_GET_NIC: the head prices its gets on these
            nic.done.add(f[2], t)
            nic.done_new.append((f[2], t))
        if gap and w[1] > 0:
            k = tasks(t)
            # COMPASS_KV_HELPER_HOST: the gap at m = the writes in service less the calls on the wire (fluid at t)
            if hc is not None:
                k = contenders(t)
                g = hc.gap(k)
            else:
                g = law.gap(k) if job.hh is None else job.hh.gap(max(1, k - len(nic.flows)))
            w[0] = t + g
            job.gapped[j] += g
            job.wsum[j] += k
        if w[1] <= 0:
            if job.hh is not None:  # COMPASS_KV_HELPER_HOST: write-done at t + A, the worker free (the write's end) at + B
                if hc is not None:
                    a_, b_ = hc.tail(job.n, contenders(t, 1))
                else:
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
        # an end past the next event is not read here (`te <= tq` is false, and min(tq, te) is tq): the walk stops there
        ne = nic.next_end(tq)
        te = ne[0] if ne is not None else math.inf
        if first is not None and min(tq, te) >= best:
            break
        if te <= tq:  # an end first, at equal times too: it frees its share
            if te == math.inf or (first is None and not due(te)):
                break  # the rest past until: undecided
            nic.advance(te)
            at = te
            if back_s is not None:  # `send_card`: its bytes are through at te, counted on the wire until it is back
                if ne[1] in nic.back:
                    end_call(ne[1], te)
                else:
                    k = max(0, tasks(te) - len(nic.flows) - nic.idle.count(te)) + nic.launching(te)
                    nic.back[ne[1]] = te + back_s(k)
                    nic.turns += 1
                continue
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
            nic.late += 1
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


def first_done(jobs, after: float, law: CallLaw, gap: bool, nic: bool, wire: Wire, spans: Wire, cap: int,
               writes: bool = False, ps: NicPS | None = None, seen: list | None = None) -> float:
    """``COMPASS_KV_NOTICE_AT_DONE=1`` (`connector.NOTICE_AT_DONE`): the earliest
    end past `after` of one of the `SerialServe` `jobs`' transfers -- with
    `writes`, of one of their writes -- were nothing new to come: their calls
    not yet decided decided as `settle_serial` decides them, on copies of the
    jobs, `wire` and `spans`, which are left as they were. ``inf`` for none.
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
        c.log = None
        c.gil = None
        clones.append(c)
    if ps is not None:
        remap = {id(job): c for job, c in zip(jobs, clones)}
        nic = ps.clone(remap)
        proj = settle_ps(clones, math.inf, False, law, gap, nic, spans.copy(), cap, first=(after, writes))
        if _PROJ_CHECK:
            nic.unshared()
        if seen is not None:
            seen.append(proj)
        return proj.at
    return settle_serial(clones, math.inf, False, law, gap, nic, wire.copy(), spans.copy(), cap, first=(after, writes))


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
    #3720 L6.)"""
    clones = []
    for job in jobs:
        c = copy.copy(job)
        c.writes = [list(w) for w in job.writes]
        for name in ("waited", "long", "calls", "freed", "gapped", "wsum", "nsum"):
            setattr(c, name, list(getattr(job, name)))
        if getattr(job, "hh", None) is not None:  # COMPASS_KV_HELPER_HOST: each write's B, the copy's own
            c.hh_b = list(job.hh_b)
        c.log = None
        c.gil = None
        clones.append(c)
    nic = ps.clone({id(job): c for job, c in zip(jobs, clones)})
    nic.done, nic.done_new = Wire(), []
    proj = settle_ps(clones, until, False, law, gap, nic, spans.copy(), cap)
    if _PROJ_CHECK:
        nic.unshared()
    if seen is not None:
        seen.append(proj)
    return list(nic.done_new) + nic.live()


def project_gil(jobs, until: float, law: CallLaw, gap: bool, spans: Wire, cap: int, ps: NicPS, sink) -> None:
    """``COMPASS_HOST_GIL_TOKEN=1`` (`connector.gil_busy`): the calls of one stage's `SerialServe` `jobs` on its fluid
    `ps`, were nothing new to come, decided up to `until` on copies (as `project_ps` makes them), each call's end told
    to `sink` (`gil_token.Segments.call_end`); the jobs, `ps` and `spans` are left as they were."""
    clones = []
    for job in jobs:
        c = copy.copy(job)
        c.writes = [list(w) for w in job.writes]
        for name in ("waited", "long", "calls", "freed", "gapped", "wsum", "nsum"):
            setattr(c, name, list(getattr(job, name)))
        if getattr(job, "hh", None) is not None:  # COMPASS_KV_HELPER_HOST: each write's B, the copy's own
            c.hh_b = list(job.hh_b)
        c.log, c.gil = None, sink
        if getattr(sink, "alias", None) is not None:  # each copy's write keys its job's (`gil_token.Segments.last`)
            sink.alias[id(c)] = id(job)
        clones.append(c)
    nic = ps.clone({id(job): c for job, c in zip(jobs, clones)})
    settle_ps(clones, until, False, law, gap, nic, spans.copy(), cap)
    if _PROJ_CHECK:
        nic.unshared()


def settle_shared(jobs, now: float, queue: DeviceQueue, ended=()) -> None:
    """``COMPASS_KV_SERVE_SHARE_NIC=1``: decide every call asked by `now` of
    one stage's transfers `jobs` (`StageServe`), in ask order across them, each
    moving its bytes at the call rate over ``n``, the transfers in flight on the
    stage at its ask: arrived by then and not done, or done later, with those
    already decided and let go whose ends are `ended`. A NIC moves what one
    transfer's writes do at the call rate, split evenly among the transfers on
    it; a transfer alone moves as `StageServe.advance` prices it. The calls
    decided before are not revisited, as a call's time is fixed once asked."""
    heap = [(job.next_ask(), i) for i, job in enumerate(jobs) if job.done is None]
    heapq.heapify(heap)
    while heap and heap[0][0] <= now:
        e, i = heapq.heappop(heap)
        n = sum(1 for j in jobs if j.a <= e and (j.done is None or j.done > e))
        n += sum(1 for c in ended if c > e)
        jobs[i].step(queue, 1.0 / max(1, n))
        if jobs[i].done is None:
            heapq.heappush(heap, (jobs[i].next_ask(), i))


@dataclass(frozen=True, slots=True)
class TransferModel:
    """The price of one transfer: a fixed cost, a rate, and a block size.

    `bandwidth_bytes_per_s` is what a transfer actually reaches, not what the
    link is rated at -- `from_spec` applies the derate before it gets here, so
    a model built by hand in a test states an achievable number too.
    `slot_bytes` is the request's state slot, which every transfer moves beside
    its blocks, or after them when `slot_after_blocks`; 0 for a model whose
    transfer carries none. `staging_bytes` is the staging row a second write
    moves once the first completes; 0 for a model that stages nothing.
    """

    latency_s: float
    bandwidth_bytes_per_s: float
    bytes_per_block: int
    setup_s: float = 0.0
    slot_bytes: int = 0
    staging_bytes: int = 0
    slot_after_blocks: bool = False
    #: What the writes into one NIC reach together, 0 when the link states no
    #: NIC: each write is then priced alone on its rank pair's `Link`.
    nic_bandwidth_bytes_per_s: float = 0.0
    #: How a prefill stage serves its writes under load (`ServeModel`), None
    #: when the link states no ``serve_*`` field: each write is then priced on
    #: its rank pair's `Link`, or a shared NIC.
    serve: ServeModel | None = None

    def __post_init__(self) -> None:
        if self.latency_s < 0:
            raise ValueError(f"latency_s must not be negative, got {self.latency_s}")
        if self.setup_s < 0:
            raise ValueError(f"setup_s must not be negative, got {self.setup_s}")
        if self.bandwidth_bytes_per_s <= 0:
            raise ValueError(
                "bandwidth_bytes_per_s must be positive, got "
                f"{self.bandwidth_bytes_per_s}"
            )
        if self.bytes_per_block < 1:
            raise ValueError(
                f"bytes_per_block must be at least 1, got {self.bytes_per_block}"
            )
        if self.slot_bytes < 0:
            raise ValueError(f"slot_bytes must not be negative, got {self.slot_bytes}")
        if self.staging_bytes < 0:
            raise ValueError(
                f"staging_bytes must not be negative, got {self.staging_bytes}"
            )
        if self.nic_bandwidth_bytes_per_s < 0:
            raise ValueError(
                "nic_bandwidth_bytes_per_s must not be negative, got "
                f"{self.nic_bandwidth_bytes_per_s}"
            )

    @classmethod
    def from_spec(
        cls,
        spec,
        bytes_per_block: int,
        scope: Scope,
        slot_bytes: int = 0,
        staging_bytes: int = 0,
        slot_after_blocks: bool = False,
    ) -> TransferModel:
        """Price a block of *bytes_per_block*, and a state slot of
        *slot_bytes* and a staging row of *staging_bytes* per transfer, on the
        *scope* link of *spec*.

        The spec refuses a link it does not carry, and refuses a peak
        bandwidth whose derate is missing; both refusals travel out of here
        unchanged, naming the field and the rule that declined it. A link
        that states `nic_bandwidth_bytes_per_s` (an attained rate, not a peak)
        has its writes into one NIC share it; one that does not prices each
        write alone on its pair's link.
        """
        link = f"interconnect.{scope.value}"
        peak = spec.value(f"{link}.link_bandwidth_bytes_per_s")
        derate = spec.value(f"{link}.derate")
        model = cls(
            latency_s=spec.value(f"{link}.link_latency_s"),
            bandwidth_bytes_per_s=peak * derate,
            bytes_per_block=bytes_per_block,
            setup_s=spec.values.get(f"{link}.link_setup_s", 0.0),
            slot_bytes=slot_bytes,
            staging_bytes=staging_bytes,
            slot_after_blocks=slot_after_blocks,
            nic_bandwidth_bytes_per_s=spec.values.get(
                f"{link}.nic_bandwidth_bytes_per_s", 0.0
            ),
        )
        serve = ServeModel.from_spec(spec, scope)
        return model if serve is None else dataclasses.replace(model, serve=serve)

    def bytes_moved(self, blocks: int) -> int:
        """The bytes a transfer of *blocks* moves: its blocks, the state slot
        and the staging row."""
        return blocks * self.bytes_per_block + self.slot_bytes + self.staging_bytes

    def writes(self, blocks: int) -> int:
        """The writes a transfer of *blocks* takes, each paying the latency:
        the blocks, with the slot unless it follows them, then the staging row
        and a slot that follows the blocks. A write with no bytes is not
        posted, and a transfer that moves no byte still takes one."""
        after = self.staging_bytes + (self.slot_bytes if self.slot_after_blocks else 0)
        return max(1, (self.bytes_moved(blocks) > after) + (after > 0))

    def duration_s(self, blocks: int) -> float:
        """How long *blocks* take on this link.

        Zero blocks is a real case -- a consumer whose prefix cache already
        holds the whole prompt still has a transfer to complete -- and it
        costs the latency, because the two ends still have to say so, and
        the state slot, which no prefix cache holds.
        """
        if blocks < 0:
            raise ValueError(
                f"a transfer of {blocks} blocks is not a transfer; a block "
                "count below zero means the computed-block count exceeded the "
                "allocation, which would price a transfer that finishes "
                "before it starts"
            )
        return (
            self.writes(blocks) * self.latency_s
            + self.bytes_moved(blocks) / self.bandwidth_bytes_per_s
        )

    def release_at(self, issue_time_s: float, blocks: int) -> float:
        """The time this transfer may be reported finished, and not before."""
        return issue_time_s + self.duration_s(blocks)


class Link:
    """The writes on one link, moved one at a time in arrival order.

    A write arriving at `a` starts once the writes before it have moved their
    bytes, holds the link for `bytes / bandwidth`, and completes the latency
    after its last byte. Its completion is fixed when it arrives, so two
    holders fed the same arrivals in the same order compute the same times. A
    write alone on the link completes at `a + duration_s(blocks)`, and the
    link's first write that moves bytes starts `setup_s` after it would
    otherwise. A transfer whose staging row or slot follows in a second write
    holds the link until it has moved, the first write's latency included.
    """

    def __init__(self, model: TransferModel) -> None:
        self._model = model
        # A chunked prefill's middle reads move its blocks alone: the slot and
        # the staging row go with its last (`ChunkedSend`).
        self._bare = dataclasses.replace(model, slot_bytes=0, staging_bytes=0)
        self._last = -math.inf  # the latest arrival
        self._free = -math.inf  # when the link has moved every byte so far
        self._set_up = False  # whether a write that moves bytes has paid setup_s

    @property
    def last(self) -> float:
        """The latest arrival so far: a write may not arrive before it."""
        return self._last

    def start(self, a: float, blocks: int, *, bare: bool = False) -> float:
        """A write of `blocks` arrives at `a`; when it completes. With `bare`,
        it moves the blocks alone, no slot or staging row."""
        if a < self._last:
            raise ValueError(
                f"a write arrives at {a}, before one that arrived at "
                f"{self._last}; a link takes its writes in time order"
            )
        self._last = a
        model = self._bare if bare else self._model
        start = max(a, self._free)
        moved = model.bytes_moved(blocks)
        if moved > 0 and not self._set_up:
            self._set_up = True
            start += model.setup_s
        done = start + model.duration_s(blocks)
        # A second write leaves when the first write completes.
        gap = (model.writes(blocks) - 1) * model.latency_s
        self._free = start + gap + moved / model.bandwidth_bytes_per_s
        return done


class SharedNic:
    """The writes into one NIC, which share it (`nic_bandwidth_bytes_per_s`).

    A write arriving at `a` moves its bytes from `a` on, each write moving
    bytes at `min(bandwidth, nic / n)` while `n` are: alone it reaches the
    link's rate, beside others they split the NIC's. It completes the latency
    after its last byte, once per write it takes (`TransferModel.writes`), as
    on a `Link`, and the NIC's first write that moves bytes pays `setup_s` on
    top. A write with no bytes completes at its arrival plus the latency.

    Unlike a `Link`'s, a write's completion depends on the writes that arrive
    after it, so it is known once the NIC has been advanced past it:
    `advance(t)` returns each write whose last byte moved by `t`, once, with
    its completion, and is exact so long as every write arriving before `t`
    was added first. Writes are added in arrival order.
    """

    def __init__(self, model: TransferModel) -> None:
        if model.nic_bandwidth_bytes_per_s <= 0:
            raise ValueError("a shared NIC needs nic_bandwidth_bytes_per_s above 0")
        self._model = model
        self._t = -math.inf  # how far the bytes have been moved
        self._last = -math.inf  # the latest arrival
        self._left: dict = {}  # key -> bytes still to move, of the writes moving
        self._tail: dict = {}  # key -> what it pays after its last byte
        self._found: list = []  # (key, completion) not yet taken
        self._set_up = False

    def add(self, key, a: float, blocks: int) -> None:
        """A write of `blocks`, named `key`, arrives at `a`."""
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
        if not self._set_up:
            self._set_up = True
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
    order, all into one `SharedNic` of `model`: what a record's writes on one
    NIC replay to, and what the run prices them at."""
    nic = SharedNic(model)
    for i, (a, blocks) in enumerate(writes):
        nic.add(i, a, blocks)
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
    """

    def __init__(self, link: Link, start: float, cursor: int, total: int) -> None:
        if not 0 <= cursor <= total:
            raise ValueError(f"cursor {cursor} outside a prompt of {total} blocks")
        self.link, self.at, self.cursor, self.total = link, start, cursor, total
        self.pubs: list = []  # (time, blocks ready), both rising
        self.handoff: float | None = None
        self.writes: list = []  # (start, end, blocks)
        self.done: float | None = None
        self.clamped = 0.0  # seconds its writes queued behind ones decided earlier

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
        not been told: a later publication, or the handoff."""
        if self.done is not None:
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
