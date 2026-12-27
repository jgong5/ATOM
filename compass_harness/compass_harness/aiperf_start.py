# SPDX-License-Identifier: MIT
"""aiperf's start order: when each request one instant's credits stand for leaves its worker.

Opt-in by ``ENV`` (``COMPASS_HARNESS_AIPERF_START=<params.json>``); unset, nothing here runs.

aiperf issues one instant's credits serially from its timing manager, in
the order its timers fire: a per-trace idle cap's watchdogs fire in the order
they were armed, each releasing its trace's pending timers in their order
(``ReplayBarrierCoordinator._enforce_root_idle_cap``,
``LoopScheduler.cap_pending_delay_for_group``), so a capped burst leaves in one
fixed order, the same in every run of the same inputs. Its sticky router hands
each credit to a worker: a session's own (or its parent's, for a forked child
and for a spawned one's first turn) while that entry lives, else the least
loaded by credits in flight, then sessions, credits sent and last send
(``StickyCreditRouter.send_credit``). Each worker runs one event loop and
serves its credits one after the other before their HTTP sends start: a session
lookup, and on a miss the retrieval of the whole conversation from the
dataset's memory map and the session it builds, then the payload and its JSON
(``Worker._process_credit_with_session``,
``InferenceClient._send_request_to_transport``). ``request_start_ns``, where
TTFT starts, is stamped just before the send (``AioHttpClient._request``),
and the body's write keeps the loop busy a while after it.

`StartModel` prices that: the credits of an instant leave ``gap_s`` apart in
aiperf's order (`ORIGIN`), those a cap released ``release_gap_s`` apart (real
aiperf armed their watchdogs one lane's setup apart), each goes to the worker a deterministic copy of the
sticky router names (`StickyMirror`, run on the traffic LP's own view of the
credits in flight, so the wall-clock order in which returns reach aiperf's
router moves nothing), and each worker serves its credits in order:

    begin = max(issue, worker free);  start = begin + cost;  worker free = start + post_s_per_mb * body MB
    cost  = a + b * body MB  (+ c * conversation MB on a session miss), never below 0

With ``miss_yield`` in the parameters (default off), a session miss splits as
aiperf runs it: the worker's session lookup finds none
(``Worker._process_credit_with_session``) and awaits the conversation from the
memory-map client, which decodes it in the loop's default executor
(``MemoryMapClientStore.get_conversation``: ``run_in_executor`` of
``MemoryMapDatasetClient.get_conversation``, ``Conversation.model_validate_json``).
That decode, ``c * conversation MB``, holds the interpreter lock, so the loop
serves nothing meanwhile; the credits that reached the worker meanwhile are
ready before the miss's own continuation, which the executor's completion
queues behind them; they run (each to its start, a hit's path awaiting nothing
that suspends before ``request_start_ns``), then the miss's rest, ``a + b *
body MB`` (the session it builds, the payload and its JSON), and its start.
A miss whose decode ends after this instant waits for the clock (`due`): a
credit of a later instant that reaches its worker before that end runs before
it too, one that comes after does not.

With ``connect_waits`` in the parameters (default off), a request that opens a
connection leaves when its worker's run of credits ends. A worker sends on one
aiohttp pool (``create_tcp_connector``), which hands out an open idle connection
without suspending, so the request's body leaves right after its
``request_start_ns``. (From Python 3.12 on, where aiohttp writes a body at once;
before, it leaves after the other starts of its pass of the loop, which this
does not model.) With none idle the connect suspends: the loop first takes every
credit already waiting, each to its own start, and only then do the connects
complete and those bodies leave, at the last start of the run. (The loop takes
ten credits a pass and a connect takes five passes, so in a run of more than
fifty the first of those bodies leave before its end, which this does not
model.)

A worker's connections are counted: as many as it ever had requests in flight at
once, none ever closed. So the rule moves the first burst, where every request
opens one, and later only a worker's requests beyond its earlier peak. The count
names the wrong requests in two cases. aiperf closes a connection that was idle
for 300 s: in the burst a 300 s idle cap releases, 155 of 918 requests opened
one and the count names 15, so 50 of 28,542 measured requests leave up to 5 ms
early. And aiperf gives an idle connection to the request that starts first, the
count to the one issued first: a hit behind a miss that still decodes takes it
in aiperf and waits for that miss here, up to 3.3 ms and only in the warm-up.
(Both sizes from 11 calibration records of MiniMax-M3.1 at 64 to 160 sessions.)

The harness records a request that waited from its departure on, real aiperf
from its own start. On 11 calibration records of MiniMax-M3.1 the order in which
a first instant's requests reach the prefill server follows the real start
stamps to a rank correlation of 0.80 without the rule and 0.94 with it; two
records of one client seed agree to 0.97.

per kind (``root``: agent depth 0; ``fa``: a flat agent chain, ``<trace>::fa:NNN``;
``other``: any other child) and hit or miss. MB = 1e6 bytes: the body its worker
reports, the conversation's serialized size in aiperf's memory-map index. The
parameters come from a JSON fitted on CAL records' aiperf exports (credit
issue, request start, worker, bytes sent) only.

What real aiperf leaves to the wall clock stays to the seed, what it does not
is deterministic. The sends no timer fired carry their trigger (`triggered`): a
phase start's dispatch (`phase_start`), or the return whose callback fanned them
out (its credit's rank). Real aiperf issues one trigger's sends in its own code
order, while independent triggers landing on one instant meet in the order the
wall clock gives. So one instant's sends leave: those timers fired, in their
order; then trigger by trigger in the traffic LP's seeded order of the triggers,
each trigger's in rank order; a send with no trigger is a trigger of its own, as
before.

The rank order, by conversation, is that code order while each lane replays a
conversation of its own and one trigger's sends in a lane are of one kind (CAL
b48 / pb64 / b40 at t = 0: the conversation order; pbadd: every root /
``::sa:agent_NNN`` cluster). aiperf walks its lanes (``AgenticReplayStrategy.
_execute_warmup``, ``_start_accelerated_warmup``): with more lanes than the
dataset has conversations, 393 in the recipes' cc-traces, the conversations
start over, and lane 393's sends leave after lane 392's, not beside lane 0's.
Within a lane it takes the root, then the subagents (``::sa:``), then the flat
chains (``::fa:``) (``TrajectorySource._snapshot_for``), which ranks sort the
other way round. The children a send starts as it is issued
(``BranchOrchestrator.on_credit_issued``), then the rest of its lane, leave after
the last lane's, not beside it. With ``COMPASS_HARNESS_SEND_ORDER=aiperf`` the
sends of one timer or one trigger leave by their credits' numbers instead
(`TrafficLP._issue_order`). aiperf numbers a credit as it issues it, so within
one trigger the numbers are its code order; between two triggers they are the
wall clock's, so they never order triggers.
"""

import contextlib
import contextvars
import heapq
import itertools
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

#: The variable naming the parameters: a JSON's path, or the name of one shipped
#: here (`PARAMS_DIR`, ``<name>.json``); unset or empty, the model is off.
ENV = "COMPASS_HARNESS_AIPERF_START"
PARAMS_DIR = Path(__file__).parent / "aiperf_start_params"
KINDS = ("root", "fa", "other")

#: The order key of the timer whose fired task is running, set by
#: `ClockPacedLoopScheduler` around each fire under ``ENV``: ``(0, n)`` for the
#: n-th timer a cap released to now, ``(1, at, armed)`` for one due at its own
#: time; None outside a timer-fired task.
ORIGIN: contextvars.ContextVar = contextvars.ContextVar(
    "compass_aiperf_origin", default=None
)


def enabled() -> bool:
    return bool(os.environ.get(ENV))


#: The tag `triggered` puts on ORIGIN: ``(TRIGGER, the trigger's rank)``, then
#: the trigger's number where the sends go by number (`TrafficLP.hold`).
TRIGGER = "T"


@contextlib.contextmanager
def triggered(rank: tuple, *number):
    """While inside, the sends this task makes, and the tasks it makes, carry
    the trigger whose rank (shaped as `router.send_rank`'s) is `rank`, and whose
    `number`, if given, tells it from another of that rank."""
    token = ORIGIN.set((TRIGGER, rank, *number))
    try:
        yield
    finally:
        ORIGIN.reset(token)


def phase_start(phase) -> tuple:
    """A phase start's trigger rank, shaped as a send's rank."""
    return (-2, str(phase), "", -1, "")


def params_path(value: str) -> Path:
    """`ENV`'s value as a path: a bare name (no ``/``, no ``.json``) is a
    parameter set shipped in `PARAMS_DIR`."""
    if "/" not in value and not value.endswith(".json"):
        return PARAMS_DIR / f"{value}.json"
    return Path(value)


def kind_of(conversation_id: str, depth) -> str:
    """A credit's kind: ``root`` at agent depth 0, ``fa`` for a top-level flat
    agent chain (aiperf's weka loader names it ``<trace>::fa:NNN``), else ``other``."""
    if not depth:
        return "root"
    suffix = conversation_id.split("::", 1)[1] if "::" in conversation_id else ""
    return "fa" if suffix.startswith("fa:") else "other"


@dataclass(frozen=True)
class Params:
    gap_s: float
    post_s_per_mb: float
    #: (kind, miss) -> (a_s, b_s_per_mb, c_s_per_conversation_mb)
    cost: dict
    #: between two credits a cap released; `gap_s` when the JSON names none
    release_gap_s: float = 0.0
    #: a session miss's decode holds the loop and its rest yields (module docstring)
    miss_yield: bool = False
    #: a request that opens a connection waits for its worker's run to end (docstring)
    connect_waits: bool = False

    @classmethod
    def load(cls, path) -> "Params":
        d = json.loads(Path(path).read_text())
        cost = {}
        for kind in KINDS:
            for miss in (False, True):
                name = f"{kind}/{'miss' if miss else 'hit'}"
                c = d["cost"].get(name)
                if c is None:
                    raise ValueError(f"{path}: no cost for {name}")
                a, b = float(c["a_s"]), float(c["b_s_per_mb"])
                conv = float(c.get("convmb_s", 0.0)) if miss else 0.0
                if not miss and "convmb_s" in c:
                    raise ValueError(f"{path}: {name} prices a conversation it has")
                cost[kind, miss] = (a, b, conv)
        gap = float(d["gap_s"])
        release = d.get("release_gap_s")
        switches = {k: d.get(k, False) for k in ("miss_yield", "connect_waits")}
        for name, on in switches.items():
            if not isinstance(on, bool):
                raise ValueError(  # noqa: TRY004 - a refusal, as its other fields'
                    f"{path}: {name} {on!r} is no bool"
                )
        p = cls(
            gap,
            float(d["post_s_per_mb"]),
            cost,
            gap if release is None else float(release),
            **switches,
        )
        for v in (
            p.gap_s,
            p.post_s_per_mb,
            p.release_gap_s,
            *(x for c in cost.values() for x in c),
        ):
            if not math.isfinite(v):
                raise ValueError(f"{path}: {v!r} is no finite number")
        if p.gap_s < 0 or p.post_s_per_mb < 0 or p.release_gap_s < 0:
            raise ValueError(
                f"{path}: gap_s, release_gap_s and post_s_per_mb are times >= 0"
            )
        return p

    def service(self, kind: str, miss: bool, body_mb: float, conv_mb: float) -> float:
        a, b, c = self.cost[kind, miss]
        return max(0.0, a + b * body_mb + (c * conv_mb if miss else 0.0))

    def decode(self, kind: str, conv_mb: float) -> float:
        """A miss's conversation decode (`miss_yield`)."""
        return max(0.0, self.cost[kind, True][2] * conv_mb)

    def rest(self, kind: str, body_mb: float) -> float:
        """A miss's work after its decode (`miss_yield`)."""
        a, b, _ = self.cost[kind, True]
        return max(0.0, a + b * body_mb)


@dataclass(frozen=True)
class Sent:
    """What the model reads of a credit as aiperf sends it."""

    correlation: str
    parent: str | None
    conversation: str
    depth: int
    final: bool
    forks: bool
    #: workers registered in aiperf's router at the send
    workers: int
    #: a child whose context starts fresh: the router pins it under its own id
    spawn: bool = False


def sent_of(credit, workers: int) -> Sent:
    return Sent(
        credit.x_correlation_id,
        credit.parent_correlation_id,
        credit.conversation_id,
        credit.agent_depth,
        bool(credit.is_final_turn),
        bool(credit.has_forks),
        workers,
        credit.parent_correlation_id is not None and credit.branch_mode == "spawn",
    )


class StickyMirror:
    """``StickyCreditRouter``'s choice of worker, on the traffic LP's view.

    Workers are numbered as they join, the first ones in the order they
    registered, which aiperf's ``last_sent_at_ns`` of registration tells
    apart; a later one starts at the average credits sent and the latest send,
    as aiperf's ``_register_worker`` has it.
    """

    def __init__(self) -> None:
        self.in_flight: list[int] = []
        self.sessions: list[int] = []
        self.sent: list[int] = []
        self.last: list[int] = []
        self._tick = 0
        #: routing key -> [worker, refcount, parent final seen], one list for a
        #: session and each forked child registered on it
        self.sticky: dict[str, list] = {}

    def _grow(self, workers: int) -> None:
        while len(self.in_flight) < workers:
            avg = sum(self.sent) // len(self.sent) if self.sent else 0
            self.in_flight.append(0)
            self.sessions.append(0)
            self.sent.append(avg)
            self.last.append(self._next())

    def _next(self) -> int:
        self._tick += 1
        return self._tick

    def route(self, s: Sent) -> int:
        self._grow(max(1, s.workers))
        own = self.sticky.get(s.correlation) if s.spawn else None
        entry = own or self.sticky.get(s.parent or s.correlation)
        if entry is not None:
            w = entry[0]
        else:
            w = min(
                range(len(self.in_flight)),
                key=lambda i: (
                    self.in_flight[i],
                    self.sessions[i],
                    self.sent[i],
                    self.last[i],
                ),
            )
            if (not s.final or s.forks) and s.parent is None:
                entry = self._pin(s, w)
        if s.spawn and own is None and (not s.final or s.forks):
            own = self._pin(s, w)
        if s.final and (s.parent is None or s.spawn):
            entry = own if s.spawn else entry
            if entry is not None:
                entry[2] = True
                entry[1] -= 1
                if entry[1] <= 0 and not s.forks:
                    self._drop(entry)
        self.in_flight[w] += 1
        self.sent[w] += 1
        self.last[w] = self._next()
        return w

    def _pin(self, s: Sent, w: int) -> list:
        entry = self.sticky[s.correlation] = [w, 1, False]
        self.sessions[w] += 1
        return entry

    def _drop(self, entry: list) -> None:
        """Forget `entry` under every key it has."""
        for key in [k for k, e in self.sticky.items() if e is entry]:
            del self.sticky[key]
        self.sessions[entry[0]] -= 1

    def returned(self, w: int) -> None:
        if self.in_flight[w] > 0:
            self.in_flight[w] -= 1

    def register_child(self, parent: str, child: str | None = None) -> None:
        if (entry := self.sticky.get(parent)) is not None:
            entry[1] += 1
            if child:  # so that its own children find the entry
                self.sticky.setdefault(child, entry)

    def release_child(self, parent: str) -> None:
        entry = self.sticky.get(parent)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0 and entry[2]:
            self._drop(entry)

    def evict_unclaimed(self, parent: str) -> None:
        entry = self.sticky.get(parent)
        if entry is None or not entry[2] or entry[1] > 0:
            return
        self._drop(entry)


class ConversationSizes:
    """Each conversation's serialized bytes, from aiperf's memory-map index,
    read once, when first asked: the dataset is configured before any credit."""

    def __init__(self, index_path) -> None:
        self.path = Path(index_path)
        self._sizes: dict[str, int] | None = None

    @classmethod
    def for_benchmark(cls, benchmark_id) -> "ConversationSizes":
        """The index aiperf's dataset manager writes (``DatasetManager``: its
        ``MMAP_BASE_PATH``, or the temp dir, then ``aiperf_mmap_<benchmark id>``)."""
        from aiperf.common.environment import Environment

        base = Environment.DATASET.MMAP_BASE_PATH or Path(tempfile.gettempdir())
        return cls(Path(base) / f"aiperf_mmap_{benchmark_id}" / "index.dat")

    def _load(self) -> dict:
        if not self.path.exists():
            raise RuntimeError(
                f"{ENV}: no aiperf memory-map index at {self.path} (a compressed "
                "index, or a dataset not on the memory map, is not priced)"
            )
        index = json.loads(self.path.read_text())
        if index.get("format") != "conversation":
            raise RuntimeError(
                f"{ENV}: {self.path} is a {index.get('format')!r} index; the model "
                "prices the conversation format's session retrieval"
            )
        return {cid: o["size"] for cid, o in index["offsets"].items()}

    def size(self, conversation_id: str) -> int:
        if self._sizes is None:
            self._sizes = self._load()
        return self._sizes.get(conversation_id, 0)


class StartModel:
    """Per instant: each credit's start, from its issue, worker and cost."""

    def __init__(self, params: Params, sizes=None) -> None:
        self.params, self.sizes = params, sizes
        self.router = StickyMirror()
        self.free: dict[int, float] = {}  # worker -> when its loop comes free
        self.sessions: dict[int, set] = {}  # worker -> the correlation ids it holds
        self.worker_of: dict[tuple, int] = {}  # key -> worker, until returned
        self.issue_free = -math.inf  # when the next credit can leave
        # miss_yield: worker -> heap of (decode end, n, key, rest, body MB, opens a
        # connection) of the misses decoded but not started; the last `place`'s
        # new ones, (key, end)
        self.owners: dict[int, list] = {}
        self._n = itertools.count()
        self.last_deferred: list[tuple] = []
        # connect_waits: worker -> the connections it has opened; its last start;
        # the requests started there that wait for one until its run ends
        self.opened: dict[int, int] = {}
        self.last_start: dict[int, float] = {}
        self.connecting: dict[int, list] = {}

    @classmethod
    def from_env(cls) -> "StartModel | None":
        value = os.environ.get(ENV)
        return cls(Params.load(params_path(value))) if value else None

    def place(self, now: float, sends) -> list[tuple]:
        """`sends`: one instant's ``(key, Sent, body bytes or None, released)``,
        in aiperf's issue order, `released` for a credit a cap released. Returns
        each ``(key, start)`` it settles, in that order: the instant's sends and
        any earlier miss whose decode ended before a later credit reached its
        worker. Under `miss_yield` a miss whose decode outlasts the instant is
        not among them; ``last_deferred`` lists those, ``(key, decode end)``,
        for `due`. Under `connect_waits` a request that opens a connection is
        given its worker's last start instead of its own, and while its worker
        still decodes a miss it waits for that `due` too."""
        p, out = self.params, []
        self.last_deferred = []
        issue = max(now, self.issue_free)
        for key, s, body, released in sends:
            w = self.router.route(s)
            if self.owners.get(w):
                out += self._finish(w, issue)
            self.worker_of[key] = w
            in_use = self.router.in_flight[w]  # this request's included
            opens = p.connect_waits and in_use > self.opened.get(w, 0)  # none idle
            if opens:
                self.opened[w] = in_use
            held = self.sessions.setdefault(w, set())
            miss = s.correlation not in held
            held.add(s.correlation)
            if s.final:  # the worker evicts it once the final turn ends
                held.discard(s.correlation)
            body_mb = (body or 0) / 1e6
            conv_mb = self.sizes.size(s.conversation) / 1e6 if miss else 0.0
            kind = kind_of(s.conversation, s.depth)
            begin = max(issue, self.free.get(w, -math.inf))
            if miss and p.miss_yield and (decode := p.decode(kind, conv_mb)) > 0:
                self.free[w] = end = begin + decode  # the decode holds the loop
                heapq.heappush(
                    self.owners.setdefault(w, []),
                    (end, next(self._n), key, p.rest(kind, body_mb), body_mb, opens),
                )
                self.last_deferred.append((key, end))
            else:
                start = begin + p.service(kind, miss, body_mb, conv_mb)
                self.free[w] = start + p.post_s_per_mb * body_mb
                self._started(w, key, start, opens, out)
            issue += p.release_gap_s if released else p.gap_s
        self.issue_free = issue
        return out + self._connected()

    def _started(self, w: int, key, start: float, opens: bool, out: list) -> None:
        """`key` starts on worker `w` at `start`, and leaves then unless it
        `opens` a connection (`_connected`)."""
        self.last_start[w] = start
        if opens:
            self.connecting.setdefault(w, []).append(key)
        else:
            out.append((key, start))

    def _connected(self) -> list[tuple]:
        """The started requests that open a connection, on each worker with no
        miss left to decode: its run is over, and they leave at its last start."""
        over = [w for w in self.connecting if not self.owners.get(w)]
        return [(k, self.last_start[w]) for w in over for k in self.connecting.pop(w)]

    def _finish(self, w: int, t: float) -> list[tuple]:
        """The misses on worker `w` whose decode ended by `t`: each starts after
        what the worker took meanwhile, plus its rest."""
        out, heap = [], self.owners[w]
        while heap and heap[0][0] <= t:
            end, _, key, rest, body_mb, opens = heapq.heappop(heap)
            start = max(end, self.free.get(w, -math.inf)) + rest
            self.free[w] = start + self.params.post_s_per_mb * body_mb
            self._started(w, key, start, opens, out)
        return out

    def due(self, now: float) -> list[tuple]:
        """Every miss whose decode ended by `now` (all, with ``math.inf``), as
        ``(key, start)``, worker by worker in decode-end order, then what waited
        for a connection behind them (`_connected`)."""
        out = []
        for w in list(self.owners):
            if self.owners[w]:
                out += self._finish(w, now)
        return out + self._connected()

    def returned(self, key) -> None:
        """`key`'s credit is back with aiperf (its final event, error or cancel)."""
        w = self.worker_of.pop(key, None)
        if w is not None:
            self.router.returned(w)
