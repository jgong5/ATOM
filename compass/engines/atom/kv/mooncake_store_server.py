# SPDX-License-Identifier: MIT
"""LP ``mooncake_store``: the master of a Mooncake Store that prefill engines
share, as Mooncake's master answers them at commit 206d634.

`Master` holds the index: objects keyed as ATOM keys them, each in its chunk's
group, the bytes they take against the owners' mounted capacity, and the leases
and eviction that decide what later lookups find. Every object takes the
entry's ``chunk_bytes``, or under a pipelined prefill its rank's (`PER_RANK`).

- A group's members share one lease, a deadline that only grows. A query or
  renewal leases each present key's group to its end plus
  ``--default_kv_lease_ttl``, and a put of a key the Store has published leases
  it the same way; a published object's lease reaches at least its
  publication.
- A put takes its new objects' bytes at its start and publishes them at its
  end. A put of a key an earlier put holds in flight takes no bytes and grants
  no lease, and the object stays the earlier put's. A put the capacity left
  cannot hold is refused.
- Eviction runs while used bytes over capacity exceed
  ``--eviction_high_watermark_ratio``: a round evicts ``ceil(filed x
  max(eviction_ratio, used_ratio - mark + eviction_ratio))`` objects, `filed`
  the published objects when it starts. It walks the groups by the deadline
  each was filed at when a member was last published, in 100 ms buckets and in
  filing order within one, up to the bucket holding now. A group a lookup
  extended since is filed again at its deadline when the walk reaches it, one
  whose lease has not run out is skipped, and the rest leave whole.
- The eviction thread wakes every 10 ms; a round runs at the first such
  boundary at or after the earliest lease deadline among filed groups, and none
  runs that would evict nothing.

`MooncakeStoreLP` is the LP's loop (`StationLP`). It takes Compass's frames,
since ATOM reaches the master over Mooncake's C++ client, which no wrapped
socket carries; each payload is pickled:

- on ``lookup#dp<r>``: ``(kind, request id, keys)``, `kind` ``query`` or
  ``renew``. One station `--rpc_thread_num` wide, the master's handler
  threads, serves each for ``lookup_s[1]`` seconds a key. A channel's calls
  run one at a time, as ATOM's scheduler makes them: one reaches the master
  no earlier than its arrival and twice the hop after the previous one's
  end, the hop half of ``lookup_s[0]``, and a renewal goes ahead of the
  channel's queued queries. Its reply, ``(request id, start, lease deadline,
  {present key: publishing engine LP})``, leaves at its job's end, its start
  when it reached the master;
- with ``COMPASS_STORE_PAST_LEASE_GET=1`` (`PAST_LEASE_GET`, opt-in) also on
  ``lookup#dp<r>``: ``("get", request id, keys)``, the master call a load's
  get makes (``batch_get_into``'s ``BatchQuery``) when its copy starts past
  the lease of the reply it was armed on. It is served as a renewal is, ahead
  of the queued queries; its reply, of the same form, holds the keys the
  master holds at its job's end, each one's group leased again to that end
  plus the TTL (``ReadReplicaList`` grants a fresh read lease): a key evicted
  since is absent, and the load's all-or-nothing get fails on it
  (OBJECT_NOT_FOUND);
- on ``transfer#dp<r>``: ``("put", keys, groups, start, end)``, a save's keys,
  each one's group and the save lane's start and end. Its bytes are taken at
  the start and its objects published at the end, neither before its
  arrival; it gets no reply.

The LP hands in its lookups, the keys they found present, those another
engine LP published, its renewals and the objects it evicted (`COUNTS`), and,
only once it has served one, its gets (``gets``) and the keys they missed
(``get_missing_keys``).

With ``clear_between_client_runs`` the Store is emptied at the end of each
client run, and mounted again at ``capacity_by_client_run``'s next size
(`MooncakeStoreLP.clear`), as a record's launcher empties it between segments.

What it does not model: contention at the owners, a get's own master call
(unless ``COMPASS_STORE_PAST_LEASE_GET=1``, for a load past its lease),
failures, soft pins, tenants, the owners' allocator and its fragmentation, and
the eviction thread's phase. The master flags it reads are
``--default_kv_lease_ttl``, ``--eviction_high_watermark_ratio``,
``--eviction_ratio`` and ``--rpc_thread_num``. It accepts `ACCEPTED`: the
endpoint and client-death flags, which change nothing a requester is told, and
``--allocation_strategy`` and ``--memory_allocator``, which it does not model
(`ACCEPTED` says what they change). It refuses any other flag, and flags that
set no positive ``--rpc_thread_num``, since the master then runs as many
handler threads as its host has cores, up to 16.

Importing this module loads lmcache's server module, which imports only the
standard library.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import math
import pickle
import re
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

from compass.core.switches import switch_on
from compass.cost.json_file import finite
from compass.engines.atom.kv.lmcache_server import StationLP

#: The run-file key of the entry.
ENTRY = "mooncake_store"
#: The entry's laws, each ``[fixed, per key]`` (lookup) or ``[fixed, per chunk]``
#: seconds; the fixed lookup term is both hops.
TERMS = ("lookup_s", "store_s", "load_s")
#: Optional fields: the Store a run with several client runs starts each one
#: with, as a record's launcher empties it (``store_check --clear``) and
#: mounts it again at each segment's size. ``clear_between_client_runs``: the
#: Store is emptied at the end of each client run (`MooncakeStoreLP.clear`);
#: ``capacity_by_client_run``: the owners' bytes for client run ``k``, the
#: last repeating, its first ``capacity_bytes``'s.
CLIENT_RUN_FIELDS = ("clear_between_client_runs", "capacity_by_client_run")
#: An optional field only a run under ``COMPASS_STORE_STAGE_STREAM=1`` reads
#: (`compass.engines.atom.kv.stage_stream.check_terms`): each rank's copy floors, its
#: windows' chunks and the share of the running forward each kind waits. The
#: prefill head's shell refuses it with the switch off
#: (`compass.engines.atom.kv.mooncake_store.stage_stream_on`): every process of the run
#: checks the entry here, and the switch is the prefill engine's alone.
STAGE_FIELD = "stage_stream"
#: The entry's fields a pipelined prefill's writer ranks may each state apart:
#: a list of one value per rank, ``world`` of them in ATOM's rank order
#: (``pp_rank x tp + tp_rank``, `pp_aware_rank_and_world`). Its stages hold
#: different layers, so each stage's chunk takes other bytes, its pools other
#: slots and its copies other seconds. An entry fitted on one stage's ranks
#: states each as one value, which every rank takes.
PER_RANK = (
    "chunk_bytes",
    "save_slots",
    "load_slots",
    "store_s",
    "load_s",
    # Per-NIC pools (`mooncake_store.pools`): a master a pool, the writer
    # rank on the pool's NIC putting there (`Pools`).
    "capacity_bytes",
)
#: A chunk key's rank and world (`kv_store.keys.rank_key_prefix`).
KEY_RANK = re.compile(r"/w(\d+)of(\d+)/")
#: The entry's fields the deployment must match.
MATCHED = (
    "protocol",
    "chunk_tokens",
    "chunk_bytes",
    "world",
    "save_slots",
    "load_slots",
    "save_workers",
    "load_workers",
)
#: Master flags accepted. Endpoints and a client's death, which no simulated
#: client dies of, change nothing a requester is told. The allocator's strategy
#: and kind are not modelled: the Store is one pool of the owners' summed bytes
#: here, where the master places each object on one owner's segment, so a put
#: can fail below the summed capacity and start an eviction round below the
#: mark.
ACCEPTED = (
    "--rpc_address",
    "--rpc_port",
    "--enable_http_metadata_server",
    "--http_metadata_server_host",
    "--http_metadata_server_port",
    "--metrics_port",
    "--client_ttl",
    "--allocation_strategy",
    "--memory_allocator",
)
#: What the LP hands in, each counted from its start.
COUNTS = ("lookups", "hit_keys", "foreign_hit_keys", "renewals", "evicted")
#: The file in the run's out_dir that names the endpoint the LP serves at.
ENDPOINT_FILE = "mooncake_store_endpoint.txt"
#: The eviction thread's wakes and the eviction index's buckets, a second.
TICKS_PER_S, BUCKETS_PER_S = 100, 10
#: Set to 1 (opt-in; unset or 0: off), a load whose copy starts past the lease
#: of the reply it was armed on asks the master for its keys then, as Mooncake's
#: ``batch_get_into`` does (its own ``BatchQuery``; the read path checks no lease,
#: master_service.cpp ReadReplicaList, v0.3.14 206d6340), in place of the
#: shell's refusal (`mooncake_store.PAST_LEASE`): the keys the master still
#: holds are served and leased again, those it evicted fail the load's get
#: (OBJECT_NOT_FOUND) and ATOM prefills the request from its HBM hit. Read by
#: the prefill engine's shell (SIM_P_ENV); this LP serves a ``get`` whatever
#: its own environment says, and none is sent with the switch off.
PAST_LEASE_GET = "COMPASS_STORE_PAST_LEASE_GET"


def past_lease_get() -> bool:
    """`PAST_LEASE_GET` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(PAST_LEASE_GET)


class MooncakeStoreRefusal(ValueError):
    """A master flag, an entry or a put LP mooncake_store does not model."""


class _Flags(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise MooncakeStoreRefusal(f"mooncake_master flags: {message}")


def _duration_s(text: str) -> float:
    """A duration flag as Mooncake reads one: whole milliseconds, or a whole
    number with an ``ms``, ``s``, ``m`` or ``h`` suffix."""
    found = re.fullmatch(r"\s*(\d+)\s*(ms|s|m|h)?\s*", text, re.IGNORECASE)
    if found is None or not finite(int(found[1])):
        raise ValueError(text)
    unit = (found[2] or "ms").lower()
    return int(found[1]) * {"ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]


def _ratio(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise ValueError(text)
    return value


def parse_master_flags(argv: list[str]) -> argparse.Namespace:
    """The ``mooncake_master`` flags `argv`, refusing one this LP neither
    models nor accepts, and a missing or non-positive ``--rpc_thread_num``."""
    p = _Flags(prog="mooncake_master", add_help=False, allow_abbrev=False)
    p.add_argument("--default_kv_lease_ttl", type=_duration_s, default=10.0)
    p.add_argument("--eviction_high_watermark_ratio", type=_ratio, default=0.9)
    p.add_argument("--eviction_ratio", type=_ratio, default=0.05)
    p.add_argument("--rpc_thread_num", type=int, default=0)
    for flag in ACCEPTED:
        p.add_argument(flag, nargs="?")
    args, unknown = p.parse_known_args(argv)
    if unknown:
        raise MooncakeStoreRefusal(
            f"LP mooncake_store does not model master flag(s) {unknown}"
        )
    if args.rpc_thread_num <= 0:
        raise MooncakeStoreRefusal(
            "the master flags set no positive --rpc_thread_num, so the master "
            "would run as many handler threads as its host has cores, up to 16"
        )
    return args


def check_entry(entry) -> argparse.Namespace:
    """Refuse an `ENTRY` that is not the laws, matched fields, master flags and
    capacity this LP and the engines read; return its master flags."""
    if not isinstance(entry, dict):
        raise MooncakeStoreRefusal(f"the run file's {ENTRY} entry is {entry!r}")
    need = {*TERMS, *MATCHED, "master", "capacity_bytes"}
    if missing := sorted(need - entry.keys()):
        raise MooncakeStoreRefusal(
            f"the run file's {ENTRY} entry lacks {', '.join(missing)}"
        )
    if extra := sorted(
        entry.keys()
        - need
        - {"fit", *CLIENT_RUN_FIELDS, STAGE_FIELD}
    ):
        raise MooncakeStoreRefusal(
            f"the run file's {ENTRY} entry has unknown {', '.join(extra)}"
        )

    def law(term) -> bool:
        return (
            isinstance(term, list)
            and len(term) == 2
            and all(isinstance(v, (int, float)) and finite(v) and v >= 0 for v in term)
        )

    def positive(value) -> bool:
        return type(value) is int and value > 0 and finite(value)

    world = entry["world"]
    for name in TERMS:
        term = entry[name]
        if not (law(term) or _ranked(entry, name, law)):
            raise MooncakeStoreRefusal(
                f"{ENTRY}.{name} is {term!r}, not [fixed, per item] seconds, or "
                f"one such a rank of world {world!r} (a pipelined prefill's)"
            )
    if not entry["lookup_s"][0] > 0:
        raise MooncakeStoreRefusal(
            f"{ENTRY}.lookup_s's fixed term is {entry['lookup_s'][0]!r}: each hop "
            "to and from the master is half of it, and a query and its reply are "
            "a cycle that needs a positive lookahead"
        )
    if entry["protocol"] not in ("rdma", "tcp"):
        raise MooncakeStoreRefusal(f"{ENTRY}.protocol is {entry['protocol']!r}")
    for name in (*MATCHED[1:], "capacity_bytes"):
        if not (positive(entry[name]) or _ranked(entry, name, positive)):
            raise MooncakeStoreRefusal(
                f"{ENTRY}.{name} is {entry[name]!r}, not a positive int"
                + (" or one a rank" if name in PER_RANK else "")
            )
    clear = entry.get("clear_between_client_runs", False)
    if type(clear) is not bool:
        raise MooncakeStoreRefusal(
            f"{ENTRY}.clear_between_client_runs is {clear!r}, not a bool"
        )
    sizes = entry.get("capacity_by_client_run")
    if sizes is not None:
        if not (isinstance(sizes, list) and sizes and all(map(positive, sizes))):
            raise MooncakeStoreRefusal(
                f"{ENTRY}.capacity_by_client_run is {sizes!r}, not a list of "
                "positive ints"
            )
        if sizes[0] != entry["capacity_bytes"]:
            raise MooncakeStoreRefusal(
                f"{ENTRY}.capacity_by_client_run starts at {sizes[0]}, and "
                f"capacity_bytes, client run 0's, is {entry['capacity_bytes']}"
            )
        if not clear:
            raise MooncakeStoreRefusal(
                f"{ENTRY}.capacity_by_client_run sizes a Store that is never "
                "emptied: a mounted Store changes size only when it is mounted "
                "again, so it needs clear_between_client_runs"
            )
    argv = entry["master"]
    if not (isinstance(argv, list) and all(isinstance(a, str) for a in argv)):
        raise MooncakeStoreRefusal(f"{ENTRY}.master is {argv!r}, not argv")
    return parse_master_flags(argv)


def _ranked(entry: dict, name: str, each) -> bool:
    """Whether `entry`'s `name` is one value a rank, each of which `each`
    accepts: a list of ``world`` values, for a field `PER_RANK` names."""
    value, world = entry[name], entry.get("world")
    return (
        name in PER_RANK
        and type(world) is int
        and isinstance(value, list)
        and len(value) == world
        and all(each(v) for v in value)
    )


def of_rank(entry: dict, name: str, rank: int):
    """Writer rank `rank`'s `name` in `entry`: the entry's one value, or the
    rank's own where it states one a rank (`PER_RANK`)."""
    value = entry[name]
    ranked = isinstance(value, list) and (
        name not in TERMS or isinstance(value[0], list)
    )
    return value[rank] if ranked else value


def client_run_capacity(entry: dict, k: int) -> int:
    """The owners' bytes client run `k` starts with: ``capacity_by_client_run``'s
    ``k``-th, its last past its end, else ``capacity_bytes``."""
    sizes = entry.get("capacity_by_client_run") or [entry["capacity_bytes"]]
    return sizes[min(k, len(sizes) - 1)]


def check_plans(entry: dict, plans: dict, block_tokens: int) -> None:
    """Refuse a member of the engines LP mooncake_store serves whose published
    plan (`compass.engines.atom.run.publish_transfer`) gives a chunk, its KV block's
    bytes over the entry's ``chunk_tokens`` of `block_tokens`, or a TP world
    other than the entry's, at which its laws were fitted. Under a pipelined
    prefill each stage's members (``-pp<k>``) plan their own layers' chunk,
    which the entry states at the stage's ranks, and the world is the stages'
    TP worlds together."""
    blocks = entry["chunk_tokens"] // block_tokens
    stages = len({_stage(name) for name in plans}) or 1
    for name, plan in plans.items():
        chunk, tp = plan["block_bytes"] * blocks, plan["tp"]
        want = of_rank(entry, "chunk_bytes", _stage(name) * tp)
        if (chunk, tp * stages) != (want, entry["world"]):
            raise MooncakeStoreRefusal(
                f"{name} plans a {chunk} B chunk at TP {tp} of {stages} stage(s), "
                f"and the {ENTRY} entry states {want} B at world {entry['world']}"
            )


def _stage(name: str) -> int:
    """The pipeline stage of an engine LP's member `name` (``engine-P-pp2.dp0``
    is stage 2), 0 outside a pipeline."""
    m = re.search(r"-pp(\d+)$", name.partition(".")[0])
    return int(m[1]) if m else 0


def store_rpc_s(entry: dict) -> float:
    """One hop between an engine and the master: half of ``lookup_s``'s fixed
    term."""
    return entry["lookup_s"][0] / 2


def _bucket(t: float) -> int:
    return math.floor(t * BUCKETS_PER_S)


def _wake(t: float) -> int:
    """The eviction thread's first wake at or after `t`, by its index: the
    least `k` with ``k / TICKS_PER_S >= t`` as floats compare."""
    k = math.ceil(t * TICKS_PER_S)
    if (k - 1) / TICKS_PER_S >= t:
        return k - 1
    return k + 1 if k / TICKS_PER_S < t else k


@dataclass
class _Object:
    group: str
    publisher: str
    size: int  # its bytes (`Master.size`)
    published: bool = False


@dataclass
class _Group:
    deadline: float = -math.inf  # the lease its members share
    published: list = field(default_factory=list)  # filed members, by key
    published_bytes: int = 0  # their bytes
    pending: int = 0  # members put and not yet published
    rank: int | None = None  # the bucket it is filed in, None while unfiled
    order: int = 0  # its place among its bucket's groups


class Round(NamedTuple):
    """One eviction round: its target ratio and object count, the objects and
    groups it evicted, and the groups it skipped, each with why: ``lease``
    while its lease runs, ``moved`` when it was filed again at the deadline a
    lookup gave it."""

    target: float
    goal: int
    objects: int
    evicted: list
    skipped: list


class Master:
    """A Mooncake Store master's objects, groups, leases and eviction, holding
    no bytes; every call passes the LP clock in."""

    def __init__(self, entry: dict) -> None:
        flags = check_entry(entry)
        self.ttl = flags.default_kv_lease_ttl
        self.mark, self.ratio = (
            flags.eviction_high_watermark_ratio,
            flags.eviction_ratio,
        )
        self.threads = flags.rpc_thread_num
        self.chunk_bytes = entry["chunk_bytes"]
        self._entry = entry
        self.reset(entry["capacity_bytes"])

    def size(self, key: str) -> int:
        """The bytes object `key` takes: the entry's ``chunk_bytes``, or the
        one of the rank its key names where it states one a rank."""
        if not isinstance(self.chunk_bytes, list):
            return self.chunk_bytes
        m = KEY_RANK.search(key)
        if m is None:
            raise MooncakeStoreRefusal(
                f"key {key!r} names no rank, and the {ENTRY} entry states its "
                "chunk bytes a rank"
            )
        return of_rank(self._entry, "chunk_bytes", int(m[1]))

    def reset(self, capacity: int) -> None:
        """An empty Store of `capacity` bytes: every object, group, lease and
        eviction deadline gone, as a cleared and remounted Store has none."""
        self.capacity = capacity
        self.objects: dict[str, _Object] = {}
        self.groups: dict[str, _Group] = {}
        self.used = 0
        self.filed = 0  # published objects
        # The filing index: each bucket's (order, group id) in filing order, and
        # the buckets that hold any, a heap; an entry is stale once its group's
        # (rank, order) is no longer its own.
        self._buckets: dict[int, deque] = {}
        self._ranks: list = []
        # A heap of (deadline, group id) holding an entry no later than each
        # filed group's deadline: a lease that extends a deadline leaves its
        # entry behind, and `next_tick` moves an entry up when it reads it.
        self._deadlines: list = []
        self._order = itertools.count()
        self._last_wake = -math.inf  # the wake of the latest round

    def put(self, keys: list[str], groups: list[str], publisher: str, now: float):
        """A put's start at `now`: take the bytes of the keys the Store does not
        hold, a read of those it has published; return the keys it took."""
        new = []
        for key, gid in zip(keys, groups, strict=True):
            if (obj := self.objects.get(key)) is None:
                new.append((key, gid))
            elif obj.published:
                self._lease(obj.group, now + self.ttl)
        sizes = [self.size(key) for key, _ in new]
        need = sum(sizes)
        if self.used + need > self.capacity:
            raise MooncakeStoreRefusal(
                f"a put of {len(new)} objects ({need} B) at {now:.6f} s, with "
                f"{self.used} of the Store's {self.capacity} B in use: Mooncake "
                "fails it at once, which ATOM answers with its failed-save path"
            )
        for (key, gid), size in zip(new, sizes):
            self.objects[key] = _Object(gid, publisher, size)
            self.groups.setdefault(gid, _Group()).pending += 1
        self.used += need
        return [key for key, _ in new]

    def publish(self, keys: list[str], now: float) -> None:
        """A put's end at `now`: its objects become visible, and each group is
        filed at its lease deadline, which reaches at least `now`."""
        for key in keys:
            obj = self.objects[key]
            obj.published = True
            g = self.groups[obj.group]
            g.pending -= 1
            g.published.append(key)
            g.published_bytes += obj.size
            self.filed += 1
            self._lease(obj.group, now)
            self._file(obj.group, _bucket(g.deadline))

    def exists(self, keys: list[str], now: float) -> dict[str, str]:
        """Each of `keys` the Store has published, with the engine LP that put
        it; each one's group leased until `now` plus the lease TTL."""
        present = {}
        for key in keys:
            obj = self.objects.get(key)
            if obj is not None and obj.published:
                present[key] = obj.publisher
                self._lease(obj.group, now + self.ttl)
        return present

    def next_tick(self, now: float) -> float:
        """When the eviction thread next runs a round: the first 10 ms boundary
        at or after both `now` and the earliest lease deadline among filed
        groups, while used bytes are above the mark; else never."""
        if not self.used / self.capacity > self.mark:
            return math.inf
        heap, groups = self._deadlines, self.groups
        while heap:
            deadline, gid = heap[0]
            g = groups.get(gid)
            if g is None or g.rank is None or deadline > g.deadline:
                heapq.heappop(heap)  # gone, unfiled, or an evicted namesake's
            elif deadline < g.deadline:
                heapq.heapreplace(heap, (g.deadline, gid))  # leased since
            else:
                return max(_wake(max(now, deadline)), self._last_wake + 1) / TICKS_PER_S
        return math.inf

    def evict(self, now: float) -> Round:
        """One eviction round at `now`. A group under lease stays where it is
        filed: the round passes it and puts it back in its place."""
        target = max(self.ratio, self.used / self.capacity - self.mark + self.ratio)
        goal = math.ceil(self.filed * min(target, 1.0))
        self._last_wake = _wake(now)
        last, evicted, gone, skipped, left = _bucket(now), 0, [], [], []
        while evicted < goal and self._ranks and self._ranks[0] <= last:
            rank = heapq.heappop(self._ranks)
            filed, kept = self._buckets[rank], []
            while evicted < goal and filed:
                order, gid = filed.popleft()
                g = self.groups.get(gid)
                if g is None or (g.rank, g.order) != (rank, order):
                    continue
                if (real := _bucket(g.deadline)) > rank:
                    self._file(gid, real)
                    skipped.append((gid, "moved"))
                elif now < g.deadline:
                    kept.append((order, gid))
                    skipped.append((gid, "lease"))
                else:
                    for key in g.published:
                        del self.objects[key]
                    evicted += len(g.published)
                    self.used -= g.published_bytes
                    self.filed -= len(g.published)
                    g.published, g.published_bytes, g.rank = [], 0, None
                    if not g.pending:
                        del self.groups[gid]
                    gone.append(gid)
            filed.extendleft(reversed(kept))
            if filed:
                left.append(rank)
            else:
                del self._buckets[rank]
        for rank in left:
            heapq.heappush(self._ranks, rank)
        return Round(target, goal, evicted, gone, skipped)

    def _lease(self, gid: str, deadline: float) -> None:
        """Extend group `gid`'s lease to `deadline`; it never shortens."""
        g = self.groups[gid]
        g.deadline = max(g.deadline, deadline)

    def _file(self, gid: str, rank: int) -> None:
        """File group `gid` last in bucket `rank`, unless it is filed there."""
        g = self.groups[gid]
        if g.rank != rank:
            unfiled = g.rank is None
            g.rank, g.order = rank, next(self._order)
            if (filed := self._buckets.get(rank)) is None:
                filed = self._buckets[rank] = deque()
                heapq.heappush(self._ranks, rank)
            filed.append((g.order, gid))
            if unfiled:
                self._push_deadline(gid, g)

    def _push_deadline(self, gid: str, g: _Group) -> None:
        heapq.heappush(self._deadlines, (g.deadline, gid))
        if len(self._deadlines) > 4 * len(self.groups) + 64:  # one a filed group
            self._deadlines = [
                (h.deadline, i) for i, h in self.groups.items() if h.rank is not None
            ]
            heapq.heapify(self._deadlines)


def master_of(entry: dict):
    """The Store this LP plays for `entry`: one `Master`, or, with
    ``capacity_bytes`` a list of one size a writer rank, a pool a rank
    (`Pools`)."""
    return Pools(entry) if isinstance(entry["capacity_bytes"], list) else Master(entry)


class Pools:
    """Mooncake's per-NIC pools (``mooncake_store.pools``, the 1P2D recipe's
    ``per_nic``): a master a pool, each with its own owners and capacity, a
    worker saving to the pool of the NIC its Store client uses. A pipelined
    prefill puts each stage's rank on its own NIC, so the pool of a chunk is
    its key's rank (`KEY_RANK`), each pool a `Master` of
    ``capacity_bytes[rank]``, filling and evicting by itself. A lookup asks
    every pool for every key and a key is held where its rank's pool holds it,
    so one call on the LP stands for the concurrent calls Mooncake makes, one
    a master, at the same keys."""

    def __init__(self, entry: dict) -> None:
        self.sizes = list(entry["capacity_bytes"])
        self.masters = [Master({**entry, "capacity_bytes": b}) for b in self.sizes]
        first = self.masters[0]
        self.ttl, self.threads, self.chunk_bytes = (
            first.ttl,
            first.threads,
            first.chunk_bytes,
        )
        self._by_dir: dict[str, Master] = {}  # key directory -> its pool (`_pool`)

    def _pool(self, key: str) -> Master:
        """The pool of the rank `key` names (`KEY_RANK`), read once for each key
        directory, the key up to its last "/": a match ends at a "/", so the
        directory holds it."""
        head = key[: key.rfind("/") + 1]
        if (pool := self._by_dir.get(head)) is not None:
            return pool
        m = KEY_RANK.search(head)
        if m is None:
            raise MooncakeStoreRefusal(
                f"key {key!r} names no rank, and the {ENTRY} entry states a pool a "
                "rank"
            )
        pool = self._by_dir[head] = self.masters[int(m[1])]
        return pool

    def _split(self, keys, groups=None):
        """`keys` (and their `groups`) by pool, in one pass: (pool, (keys,
        groups)) pairs, each pool first where its first key is."""
        by: dict = {}
        for i, key in enumerate(keys):
            if (held := by.get(pool := self._pool(key))) is None:
                held = by[pool] = ([], [])
            held[0].append(key)
            held[1].append(None if groups is None else groups[i])
        return by.items()

    def size(self, key: str) -> int:
        return self._pool(key).size(key)

    def reset(self, capacity) -> None:
        """Every pool empty, at ``capacity`` a pool (a list), or the entry's
        sizes scaled to ``capacity`` in all."""
        if isinstance(capacity, list):
            sizes = capacity
        else:
            sizes = [b * capacity // sum(self.sizes) for b in self.sizes]
        for master, size in zip(self.masters, sizes, strict=True):
            master.reset(size)

    def put(self, keys, groups, publisher: str, now: float) -> list:
        new = []
        for master, (ks, gs) in self._split(keys, groups):
            new += master.put(ks, gs, publisher, now)
        return new

    def publish(self, keys, now: float) -> None:
        for master, (ks, _) in self._split(keys):
            master.publish(ks, now)

    def exists(self, keys, now: float) -> dict:
        present = {}
        for master, (ks, _) in self._split(keys):
            present |= master.exists(ks, now)
        return present

    def next_tick(self, now: float) -> float:
        return min(master.next_tick(now) for master in self.masters)

    def evict(self, now: float) -> Round:
        """A round on each pool whose eviction thread runs at `now`."""
        rounds = [m.evict(now) for m in self.masters if m.next_tick(now) <= now]
        return Round(
            max((r.target for r in rounds), default=0.0),
            sum(r.goal for r in rounds),
            sum(r.objects for r in rounds),
            [g for r in rounds for g in r.evicted],
            [g for r in rounds for g in r.skipped],
        )


class MooncakeStoreLP(StationLP):
    """LP ``mooncake_store``'s loop over `master`: its lookups and renewals on
    the master's handler threads, its puts' starts and ends and the eviction
    thread's rounds as daemon deadlines. `check_plans()` runs at the first
    stamped request, when every engine it serves has planned its pool."""

    def __init__(self, rt, sock, master, *, lookup_s, check_plans):
        super().__init__(rt, sock, {"master": master.threads})
        self.master, self.per_key, self.hop = master, lookup_s[1], lookup_s[0] / 2
        self._check_plans = check_plans
        self.calls: dict[str, deque] = {}  # channel -> calls waiting, in turn
        self.free_at: dict[str, float] = {}  # channel -> when its next call can arrive
        self.calling: set[str] = set()  # channels with a call on the station
        self.events: list = []  # heap of (time, order, callable): puts' starts and ends
        self._order = itertools.count()
        self.counts = dict.fromkeys(COUNTS, 0)

    def _take(self, ch: str, arrival: float, frames: list[bytes]) -> None:
        if self._check_plans is not None:
            self._check_plans()
            self._check_plans = None
        identity, payload = frames
        kind, *body = pickle.loads(payload)
        if kind == "put":
            keys, groups, start, end = body
            engine = ch.partition("->")[0]

            def take(now: float) -> None:
                new = self.master.put(keys, groups, engine, now)
                self._at_time(max(end, arrival), lambda t: self.master.publish(new, t))

            self._at_time(max(start, arrival), take)
        elif kind == "save":
            # COMPASS_STORE_SAVE_PRESENCE=1 (sent only under it): a save whose
            # windows each asked the master which of their keys it holds, as
            # ATOM's worker does (BatchExistKey, a read lease on each key found,
            # master_service.cpp ReadExistence at 206d634), and puts
            # only the rest: each window's found keys leased at its time, no
            # earlier than the message's arrival, then the put as a "put".
            keys, groups, start, end, leases = body
            engine = ch.partition("->")[0]
            self.counts["save_presence_calls"] = self.counts.get("save_presence_calls", 0) + len(leases)
            for t_window, found in leases:
                self._at_time(max(t_window, arrival), lambda t, f=found: self.master.exists(f, t))

            def take_save(now: float) -> None:
                new = self.master.put(keys, groups, engine, now)
                self._at_time(max(end, arrival), lambda t: self.master.publish(new, t))

            self._at_time(max(start, arrival), take_save)
        elif kind in ("query", "renew", "get"):
            calls = self.calls.setdefault(ch, deque())
            call = (kind, identity, *body, arrival)
            # A renewal, or a load's get (`PAST_LEASE_GET`), goes behind the
            # renewals and gets ahead, before the queries.
            if kind in ("renew", "get"):
                ahead = sum(1 for c in calls if c[0] in ("renew", "get"))
                calls.insert(ahead, call)
            else:
                calls.append(call)
        else:
            raise MooncakeStoreRefusal(f"LP mooncake_store takes no {kind!r} on {ch}")

    def clear(self, capacity: int) -> None:
        """Empty the Store and mount it again at `capacity` bytes, at the end
        of a client run (``clear_between_client_runs``), as a record's
        launcher runs ``store_check --clear`` between segments: every object
        and the put starts and publications still pending go. The calls
        queued on the master stay, answered from the empty Store."""
        self.events = []
        self.master.reset(capacity)

    def _at_time(self, t: float, action) -> None:
        heapq.heappush(self.events, (t, next(self._order), action))

    def _ready(self, ch: str) -> float:
        """When the call at the head of `ch`'s queue reaches the master."""
        return max(self.calls[ch][0][-1], self.free_at.get(ch, -math.inf))

    def _waiting(self) -> list[str]:
        return [c for c, q in self.calls.items() if q and c not in self.calling]

    def _next_job(self, station: str, now: float):
        ready = [(self._ready(c), c) for c in self._waiting()]
        ready = [r for r in ready if r[0] <= now]
        if not ready:
            return None
        start, ch = min(ready)
        return ch, start, self.calls[ch].popleft()

    def _start(self, station: str, job, now: float) -> tuple:
        ch, start, (kind, identity, rid, keys, _) = job
        self.calling.add(ch)
        engine = ch.partition("->")[0]

        def finish(end: float) -> list[bytes]:
            self.calling.discard(ch)
            self.free_at[ch] = end + 2 * self.hop
            present = self.master.exists(keys, end)
            if kind == "renew":
                self.counts["renewals"] += 1
            elif kind == "get":
                # Counted only once one is served: a run without leaves the
                # hand-in as it was.
                missing = len(keys) - len(present)
                self.counts["gets"] = self.counts.get("gets", 0) + 1
                self.counts["get_missing_keys"] = (
                    self.counts.get("get_missing_keys", 0) + missing
                )
            else:
                self.counts["lookups"] += 1
                self.counts["hit_keys"] += len(present)
                self.counts["foreign_hit_keys"] += sum(
                    p != engine for p in present.values()
                )
            reply = (rid, start, end + self.master.ttl, present)
            return [identity, pickle.dumps(reply)]

        return ch, now + self.per_key * len(keys), finish

    def _tick(self, now: float) -> None:
        while self.events and self.events[0][0] <= now:
            at, _, action = heapq.heappop(self.events)
            action(at)
        if self.master.next_tick(now) <= now:
            self.counts["evicted"] += self.master.evict(now).objects

    def _deadlines(self) -> tuple[float, float]:
        t, now = super()._deadlines()[0], self.rt.now
        later = [r for c in self._waiting() if (r := self._ready(c)) > now]
        put = self.events[0][0] if self.events else math.inf
        return min([t, *later]), min(put, self.master.next_tick(now))

    def _answer(self, identity: bytes, ch: str, frames: list[bytes]) -> None:
        raise MooncakeStoreRefusal(
            f"a frame on {ch} sent outside the run: ATOM's Store calls are in it"
        )


# --- jgong5/ATOM#5814 check: measurement only, never to land -------------------------
# The base's Master (319aa23842) runs beside every Master on every call, fed the same
# calls; every answer, and the used bytes, filed objects, objects and groups after each
# call, are compared. Pools' key-to-pool lookups are compared with the per-key regex.
import atexit as _atexit  # noqa: E402
import logging as _logging  # noqa: E402
import os as _os  # noqa: E402
from collections import Counter as _Counter  # noqa: E402

_check_log = _logging.getLogger("compass.check5814")
CHECK5814 = _Counter()


def _check_report(tag="at"):
    _check_log.warning("compass check5814: %s pid %d %s", tag, _os.getpid(), dict(CHECK5814))


_atexit.register(_check_report, "exit")


def _check_miss(what, *detail):
    CHECK5814["mismatch"] += 1
    CHECK5814["mismatch_" + what] += 1
    if CHECK5814["mismatch"] <= 20:
        _check_log.warning("compass check5814: MISMATCH pid %d %s %r", _os.getpid(), what, detail)
@dataclass
class _BaseObject:
    group: str
    publisher: str
    published: bool = False


@dataclass
class _BaseGroup:
    deadline: float = -math.inf  # the lease its members share
    published: list = field(default_factory=list)  # filed members, by key
    pending: int = 0  # members put and not yet published
    rank: int | None = None  # the bucket it is filed in, None while unfiled
    order: int = 0  # its place among its bucket's groups


class _BaseMaster:
    """A Mooncake Store master's objects, groups, leases and eviction, holding
    no bytes; every call passes the LP clock in."""

    def __init__(self, entry: dict) -> None:
        flags = check_entry(entry)
        self.ttl = flags.default_kv_lease_ttl
        self.mark, self.ratio = (
            flags.eviction_high_watermark_ratio,
            flags.eviction_ratio,
        )
        self.threads = flags.rpc_thread_num
        self.chunk_bytes = entry["chunk_bytes"]
        self._entry = entry
        self.reset(entry["capacity_bytes"])

    def size(self, key: str) -> int:
        """The bytes object `key` takes: the entry's ``chunk_bytes``, or the
        one of the rank its key names where it states one a rank."""
        if not isinstance(self.chunk_bytes, list):
            return self.chunk_bytes
        m = KEY_RANK.search(key)
        if m is None:
            raise MooncakeStoreRefusal(
                f"key {key!r} names no rank, and the {ENTRY} entry states its "
                "chunk bytes a rank"
            )
        return of_rank(self._entry, "chunk_bytes", int(m[1]))

    def reset(self, capacity: int) -> None:
        """An empty Store of `capacity` bytes: every object, group, lease and
        eviction deadline gone, as a cleared and remounted Store has none."""
        self.capacity = capacity
        self.objects: dict[str, _BaseObject] = {}
        self.groups: dict[str, _BaseGroup] = {}
        self.used = 0
        self.filed = 0  # published objects
        self._filing: list = []  # heap of (bucket, order, group id), lazily stale
        self._deadlines: list = []  # heap of (deadline, group id), lazily stale
        self._order = itertools.count()
        self._last_wake = -math.inf  # the wake of the latest round

    def put(self, keys: list[str], groups: list[str], publisher: str, now: float):
        """A put's start at `now`: take the bytes of the keys the Store does not
        hold, a read of those it has published; return the keys it took."""
        new = []
        for key, gid in zip(keys, groups, strict=True):
            if (obj := self.objects.get(key)) is None:
                new.append((key, gid))
            elif obj.published:
                self._lease(obj.group, now + self.ttl)
        need = sum(self.size(key) for key, _ in new)
        if self.used + need > self.capacity:
            raise MooncakeStoreRefusal(
                f"a put of {len(new)} objects ({need} B) at {now:.6f} s, with "
                f"{self.used} of the Store's {self.capacity} B in use: Mooncake "
                "fails it at once, which ATOM answers with its failed-save path"
            )
        for key, gid in new:
            self.objects[key] = _BaseObject(gid, publisher)
            self.groups.setdefault(gid, _BaseGroup()).pending += 1
        self.used += need
        return [key for key, _ in new]

    def publish(self, keys: list[str], now: float) -> None:
        """A put's end at `now`: its objects become visible, and each group is
        filed at its lease deadline, which reaches at least `now`."""
        for key in keys:
            obj = self.objects[key]
            obj.published = True
            g = self.groups[obj.group]
            g.pending -= 1
            g.published.append(key)
            self.filed += 1
            self._lease(obj.group, now)
            self._file(obj.group, _bucket(g.deadline))

    def exists(self, keys: list[str], now: float) -> dict[str, str]:
        """Each of `keys` the Store has published, with the engine LP that put
        it; each one's group leased until `now` plus the lease TTL."""
        present = {}
        for key in keys:
            obj = self.objects.get(key)
            if obj is not None and obj.published:
                present[key] = obj.publisher
                self._lease(obj.group, now + self.ttl)
        return present

    def next_tick(self, now: float) -> float:
        """When the eviction thread next runs a round: the first 10 ms boundary
        at or after both `now` and the earliest lease deadline among filed
        groups, while used bytes are above the mark; else never."""
        if not self.used / self.capacity > self.mark:
            return math.inf
        heap = self._deadlines
        while heap and not self._live(*heap[0]):
            heapq.heappop(heap)
        if not heap:
            return math.inf
        return max(_wake(max(now, heap[0][0])), self._last_wake + 1) / TICKS_PER_S

    def evict(self, now: float) -> Round:
        """One eviction round at `now`."""
        target = max(self.ratio, self.used / self.capacity - self.mark + self.ratio)
        goal = math.ceil(self.filed * min(target, 1.0))
        self._last_wake = _wake(now)
        last, evicted, gone, skipped, kept = _bucket(now), 0, [], [], []
        while evicted < goal and self._filing and self._filing[0][0] <= last:
            rank, order, gid = heapq.heappop(self._filing)
            g = self.groups.get(gid)
            if g is None or (g.rank, g.order) != (rank, order):
                continue
            if (real := _bucket(g.deadline)) > rank:
                self._file(gid, real)
                skipped.append((gid, "moved"))
            elif now < g.deadline:
                kept.append((rank, order, gid))
                skipped.append((gid, "lease"))
            else:
                for key in g.published:
                    del self.objects[key]
                evicted += len(g.published)
                self.used -= sum(self.size(key) for key in g.published)
                self.filed -= len(g.published)
                g.published, g.rank = [], None
                if not g.pending:
                    del self.groups[gid]
                gone.append(gid)
        for entry in kept:
            heapq.heappush(self._filing, entry)
        return Round(target, goal, evicted, gone, skipped)

    def _lease(self, gid: str, deadline: float) -> None:
        """Extend group `gid`'s lease to `deadline`; it never shortens."""
        g = self.groups[gid]
        if deadline > g.deadline:
            g.deadline = deadline
            if g.rank is not None:
                self._push_deadline(gid, g)

    def _file(self, gid: str, rank: int) -> None:
        """File group `gid` last in bucket `rank`, unless it is filed there."""
        g = self.groups[gid]
        if g.rank != rank:
            g.rank, g.order = rank, next(self._order)
            heapq.heappush(self._filing, (rank, g.order, gid))
            self._push_deadline(gid, g)

    def _push_deadline(self, gid: str, g: _BaseGroup) -> None:
        heapq.heappush(self._deadlines, (g.deadline, gid))
        if len(self._deadlines) > 4 * len(self.groups) + 64:  # drop the stale
            self._deadlines = [e for e in self._deadlines if self._live(*e)]
            heapq.heapify(self._deadlines)

    def _live(self, deadline: float, gid: str) -> bool:
        g = self.groups.get(gid)
        return g is not None and g.rank is not None and g.deadline == deadline


class _CheckedMaster(Master):
    def __init__(self, entry: dict) -> None:
        self._twin = _BaseMaster(entry)
        super().__init__(entry)

    def reset(self, capacity: int) -> None:
        super().reset(capacity)
        self._twin.reset(capacity)

    def _same(self, what, a, b) -> None:
        CHECK5814["calls"] += 1
        CHECK5814["calls_" + what] += 1
        t = self._twin
        mine = (self.used, self.filed, len(self.objects), len(self.groups))
        base = (t.used, t.filed, len(t.objects), len(t.groups))
        if a != b or mine != base:
            _check_miss(what, a, b, mine, base)
        if CHECK5814["calls"] % 2_000_000 == 0:
            _check_report()

    def put(self, keys, groups, publisher, now):
        try:
            a = super().put(keys, groups, publisher, now)
        except MooncakeStoreRefusal as e:
            a = e
        try:
            b = self._twin.put(keys, groups, publisher, now)
        except MooncakeStoreRefusal as e:
            b = e
        self._same("put", a if isinstance(a, list) else "refused", b if isinstance(b, list) else "refused")
        if not isinstance(a, list):
            raise a
        return a

    def publish(self, keys, now):
        super().publish(keys, now)
        self._twin.publish(keys, now)
        self._same("publish", None, None)

    def exists(self, keys, now):
        a, b = super().exists(keys, now), self._twin.exists(keys, now)
        self._same("exists", a, b)
        return a

    def next_tick(self, now):
        a, b = super().next_tick(now), self._twin.next_tick(now)
        self._same("next_tick", a, b)
        return a

    def evict(self, now):
        a, b = super().evict(now), self._twin.evict(now)
        CHECK5814["rounds"] += 1
        CHECK5814["evicted_objects"] += a.objects
        for _, why in a.skipped:
            CHECK5814["skipped_" + why] += 1
        self._same("evict", tuple(a), tuple(b))
        if CHECK5814["rounds"] % 2000 == 0:
            _check_report()
        return a

    def _lease(self, gid, deadline):
        # A lease a caller makes directly (the shell's shadow, off a reply) reaches the
        # base's Master too; one this Master's own calls make reaches it again from the
        # base's own call, at the same deadline, where it changes nothing.
        super()._lease(gid, deadline)
        if gid in self._twin.groups:
            self._twin._lease(gid, deadline)
        else:
            _check_miss("lease_group", gid)


class _CheckedPools(Pools):
    def _pool(self, key):
        a = super()._pool(key)
        m = KEY_RANK.search(key)
        CHECK5814["pool_lookups"] += 1
        if m is None or self.masters[int(m[1])] is not a:
            _check_miss("pool", key)
        return a

    def _split(self, keys, groups=None):
        a = super()._split(keys, groups)
        by = {}
        for i, key in enumerate(keys):
            held = by.setdefault(id(self.masters[int(KEY_RANK.search(key)[1])]), ([], []))
            held[0].append(key)
            held[1].append(None if groups is None else groups[i])
        if [(id(p), v) for p, v in a] != list(by.items()):
            _check_miss("split", len(keys))
        CHECK5814["splits"] += 1
        return a


Master, Pools = _CheckedMaster, _CheckedPools  # noqa: F811
