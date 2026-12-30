# SPDX-License-Identifier: MIT
"""ATOM's `mooncake_store` offload on a simulated run: its scheduler half as
ATOM runs it, its Store calls sent to LP ``mooncake_store`` and its copies
priced on each writer rank's lanes.

`substitute` makes the connector factory build, for `mooncake_store`, the
scheduler half `StoreShell` and a worker half that moves nothing,
`SimulatedStoreWorker`, whose HBM reserve is the real worker's
(`MooncakeStoreOffloadConnector.kv_budget_reserve_bytes`), so a runner sizes
its KV pool as a real one does whenever it substitutes. A `multi` that lists
it builds `MultiShell` (`atom.compass.kv.lmcache_mp`) as its scheduler half.

`StoreShell` wraps ATOM's `MooncakeStoreOffloadScheduler`, built under
`runner.overrides.simulated_arch`, so the Store's namespace names the run's
device. Its lookup client is ATOM's `AsyncStoreLookup` as `ClockedLookup`:
its query and renewal workers are replaced, and its pool's Store client is a
stand-in, `StandInClient`, whose ``exists`` answers as the master's reply did.

- A query is sent on ``<engine>->mooncake_store:lookup#dp<N>`` when
  ``submit`` is called, carrying every rank's keys of the prompt's chunks, as
  `_StoreLookup.lookup` asks them. Its reply is taken at the step loop's next
  poll of the lookup client (``pump``, ``is_pending``, ``poll``, ``answered``,
  ``lookup``): `_StoreLookup.lookup` runs there over the reply, and the
  query's ``asked_at`` is the reply's start at the master less one hop.
- A renewal (``renew``) is a request and reply on the same channel. Its wait,
  ``future.result(timeout=RENEW_TIMEOUT_S)``, is an idle point of the step
  loop whose bound is a daemon deadline; ATOM's ``_renew`` runs over the reply.
  In a DP group the members park before their forwards (`run.engine`).
- An offer from the engine's input thread (`offer_lookups`) cannot send: only
  the clock owner stamps a send in a run. It is handed to the owner, through
  #3767's `LPRuntime.offer` where the runtime has it, and made there
  (`StoreShell._send_lookup`). The engine's request channels are offering
  (`add_mooncake_store`), so under #3767 (b) an arrival inside a forward is
  granted first and its lookup stamped at that arrival.

Each writer rank (``world`` of them, ATOM's replica world) keeps an ATOM
`MooncakeStoreOffloadConnector` with no device: a stand-in slot pool
(`StandInPool`), GPU copy (`StandInCopies`) and the shared client. A save or
load that `build_connector_meta` hands a rank waits on that rank's save or
load lanes (`lmcache_offload.Lanes`), priced ``store_s`` or ``load_s`` over
its chunks, and ATOM's ``_do_save_req`` or ``_do_load_req`` runs at its priced
end. As a save is queued its put goes to LP ``mooncake_store`` on
``transfer#dp<N>`` with the rank's keys, each chunk's group and the lane's
start and end, and gets no reply. A load reads what the request's last lookup
or renewal reply found, all or nothing; one whose lane starts past that
reply's lease is refused by name (`PAST_LEASE`) and counted, and stops only a
run whose ``on_refusal`` is ``abort``.

``COMPASS_STORE_PAST_LEASE_GET=1`` (`mooncake_store_server.PAST_LEASE_GET`,
opt-in) asks the master instead, as Mooncake's ``batch_get_into`` does with its
own ``BatchQuery`` (the master's read path checks no lease; only eviction
removes an object, and never one whose lease runs): a load whose copy starts
past its reply's lease sends a ``get`` of its rank's keys on the lookup channel
as its worker takes it (`StreamCopies.on_start`, under
``COMPASS_STORE_STAGE_STREAM=1``; at its priced end on the lanes), waits for the
reply at its end if it has not come, and runs ATOM's ``_do_load_req`` over that
reply: what the master still holds is served, a key it evicted fails the
all-or-nothing get (OBJECT_NOT_FOUND) and ATOM prefills the request from its HBM
hit. No refusal: each such load is counted (``past_lease_loads``,
``past_lease_gets``, ``past_lease_gets_failed``, the last two only once one is
asked) and noted on the runtime (`PAST_LEASE_GETS`), which every hand-in of the
engine carries. A load inside its lease reads its reply as before: an object
leased cannot be evicted, so the reply is what its get would find.

`process_completions` reports what the ranks' `get_finished`, aggregated over
the TP group, gave at the previous call, as the engine's aggregation answers
one poll behind.

``COMPASS_STORE_ON_STREAM=1`` prices each copy as ATOM's worker runs it on its
stage's forward stream (`STAGES_ON_FORWARD_STREAM`): it packs or unpacks a
window there and waits for it (`fence_submitted_work`), so each window waits
for the device work its stage's host had enqueued, then copies and puts or
gets. A copy then takes the entry's floor, ``store_floor_s`` or
``load_floor_s`` over its chunks, in place of ``store_s`` or ``load_s``, whose
fits hold the record's mean wait, plus the rank's ``stream_wait`` x the backlog
(`DeviceQueue.reached`) once a window, over the windows ATOM cuts
(`pool.window`): a load's every window, a save's those holding a chunk its
request's last reply did not find. The backlog is the head stage's queue, its
forwards' launches and device runs (`connector.DEVICE_WATCHERS`): the shell
keeps every stage's ranks, and a later stage's queue lives in its own
process. Without the three fields the run is refused
(`mooncake_store_server.stream_terms`); unset, nothing changes.

``COMPASS_STORE_STAGE_STREAM=1`` prices each copy on its own stage's forward
stream instead (`atom.compass.kv.stage_stream`): a copy's windows on the
entry's ``stage_stream`` floors, each kernel after the forwards its stage's
host queued ahead of the running one, a save's first pack after its producer,
every kernel after the copies queued before it on the rank's stream; a load
fails at the window its reply did not find. Rank `k` of a later stage takes
its copies at that stage's hand-off of the metadata, on that stage's forwards,
as the stage reports both on its ``kv_status`` channel; a save's put is sent
at its end. The two stream switches refuse each other.

``COMPASS_STORE_DRAFT_KEYS=1`` keeps the draft objects of
``ATOM_MOONCAKE_STORE_DRAFT_WINDOW`` in the Store as ATOM's worker does
(`kv_store.worker._save_draft_chunks`): a query and a renewal also ask the
draft keys `_StoreLookup.lookup` and ``renew`` ask (the draft ranks' keys of
the prompt's read window, `_draft_range`), so the master's reply answers them
and `_gate_draft_rows` cuts a hit only where a draft object is missing; a
draft rank's save also puts the draft objects of its request's
``draft_chunks`` inside its chunks, each in a group of its own at the entry's
``draft_chunk_bytes`` (`mooncake_store_server.DRAFT_FIELD`). Unset, the shell
asks and puts the target ranks' keys only, so every hit reaching the read
window is cut back to its first chunk, d0. Refused without a draft window or
without the entry's field.

``COMPASS_STORE_PP_REPORT=1`` (opt-in, with ``COMPASS_STORE_STAGE_STREAM=1``
on a pipelined prefill; `stage_stream.ReportPath`): a later stage's rank's
finished load (or failed one) is held from the ranks' report until that stage
has polled after the copy's end, as ATOM's `_downstream_busy_loop` polls (at a
forward's return, a metadata with no request, an idle pass) and its head
ingests (`PPKVAggregator`): the request is schedulable once every stage has.
Counted as ``pp_report_held`` (and ``pp_report_forced``, released by
`stage_stream.REPORT_GIVEUP_S`), added then. Unset, a load is reported at the
head's poll after its last rank's end.

``COMPASS_STORE_PP_REPORT_PIPE=1`` (opt-in, with ``COMPASS_STORE_PP_REPORT=1``;
refused without it; `stage_stream.PIPE_ENV`): ATOM's KV-status poll is
pipelined one deep (``call_func_with_aggregation``), so a later stage's rank's
load is held until that stage's SECOND poll after its end, then joins the
head's report at once (the head ingests a later stage's ``kv_status`` at its
next poll); the head stage's own ranks' loads come one call late, rank by
rank (`_pp_head_lag`), and the loads a call completes are reported in it, not
one call later with the rest of the ranks' report. Counted as
``pp_pipe_head_lagged``. Unset, nothing changes.

Under a pipelined prefill the writer ranks are every stage's (``world`` =
stages x TP, ATOM's `pp_aware_rank_and_world`), all kept by the head stage's
shell, the one that schedules: a request's lookup asks every rank's keys, a
load is all or nothing over them, and each rank's copies run on its own lanes
at its own chunk bytes, slots and laws where the entry states them a rank
(`mooncake_store_server.PER_RANK`). A later stage's shell is inert: its
scheduler never runs, as ATOM's does not. Importing this module loads no third-party package; using it
loads zmq and torch, and ATOM's Store modules.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import heapq
import itertools
import logging
import math
import os
import pickle
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from types import SimpleNamespace

from atom.compass.kv import stage_stream
from atom.compass.kv.connector import SimulatedKVConnector

logger = logging.getLogger(__name__)

#: ``COMPASS_LOOKUP_STAMPS=1`` (opt-in, INFO; S88 L7 c3loc): per-lookup and early-load timeline lines, ``compass: c3stamp {json}``, on
#: the Store shell's engine, each at the step loop's clock (`LPRuntime.now`, read only): ``send`` (a query or renewal sent: rid, sid,
#: kind), ``reply`` (its reply taken: rid, sid, kind, ``asked`` = the reply's start at the master less a hop, ``start``, ``released`` =
#: the reply's arrival on this engine, keys, present), ``pass`` / ``clear`` (an admission pass that `lookup_pending` defers on the
#: request's in-flight lookup, and the first pass after deferrals that does not), ``seen`` (the first ``poll`` / ``answered`` that finds
#: the answer), ``early`` (an early-load candidate's gate outcome when it changes: a skip reason, its submission, each with the KV gate's inputs used / total /
#: need / held as ATOM's gate reads them; its prefill), ``savepx`` (a save copy's priced missing chunks a window, highest first,
#: from the request's last lookup reply, as `_stage_queue` prices them; the Store LP logs each put's presence at its take, 'storeput'), ``kvsplit`` (at most once a second: P's KV pool by holder -- used / total,
#: early entries + held, running, waiting and the blocks they hold, remote-KV parks, sends awaiting D's release + their blocks). Loads' lanes are already logged
#: ('... of ..., N chunks: queued at A, from B to C', `lmcache_offload.Lanes`); hand-off steps and first forwards are in the step
#: tables. Logging only: no clock call, no state the run reads; unset, nothing is installed.
LOOKUP_STAMPS = "COMPASS_LOOKUP_STAMPS"
#: ``COMPASS_STORE_SAVE_PRESENCE=1`` (opt-in; unset or 0, nothing changes; any other value refused; with
#: ``COMPASS_STORE_STAGE_STREAM=1`` and ``COMPASS_STORE_LAUNCHED_QUEUE=1``): each save window is decided at its own start
#: from what the Store holds then, as ATOM's worker asks the master once a window when its save reaches it
#: (kv_store/worker.py ``_save_segments`` l.718-764, BatchExistKey, a read lease on each key found): its held runs
#: are skipped, each run it does not hold is one pack kernel and its put (``_held_runs`` l.170), and the save puts
#: only those keys. The head's shell keeps a SHADOW of LP mooncake_store's master (`_Shadow`): fed every event the
#: master has from this engine -- its puts, its windows' leases, its lookups' leases off their replies -- at the
#: master's own times, and evicting as the master does, it holds exactly the master's objects while this engine
#: is the Store's only client (refused otherwise). Every lookup reply checks it (``presence_mismatch_keys``).
SAVE_PRESENCE = "COMPASS_STORE_SAVE_PRESENCE"
#: ``COMPASS_STORE_SAVE_PERKERNEL=<law json>`` (opt-in, refused without `SAVE_PRESENCE`): a save step's Store-scope
#: terms a rank, CAL means (s88c3loc/rules/SAVEPX_RULE): ``lookup_win`` (a window's exists call, in place of the
#: entry's per-window floor), ``enq_seg`` (a pack's host enqueue, before its kernel joins the stream), ``put_chunk``
#: (in place of the per-chunk floor) and ``fence_rd`` (a fence's own record + destroy outside PP IPC holds).
SAVE_PERKERNEL = "COMPASS_STORE_SAVE_PERKERNEL"
#: `SAVE_PERKERNEL`'s law fields, one value a writer rank each.
PERKERNEL_FIELDS = ("lookup_win", "enq_seg", "put_chunk", "fence_rd")
#: ``COMPASS_STORE_PUT_OWNER=<law json>`` (opt-in; refused without ``COMPASS_STORE_PUT_NIC=1``, whose hook, stage-NIC
#: view and Store windows it prices on; unset, nothing changes): each save step's put priced as the record's puts run,
#: REPLACING `PUT_NIC`'s NIC fluid (no residual fluid term): the floor (the step's own put, SAVEPX's ``put_chunk``) plus
#: the put's bytes times ``a_R R + a_S S + a_O O + a_N N`` -- R the put's own rank's Store gets in flight (one NIC per
#: worker, the stage GPU's own; per-NIC pools: that rank's pool and owner, mooncake_store/nic.py l.6-16, config.py
#: pool_of l.74), S / O the gets of the other ranks whose owners share / do not share its owner's NUMA node
#: (``numa_of_rank``, the record's owners ``numa:GiB:rdma`` string, kit/store/store.sh l.7 / l.104), N the P->D RDMA
#: calls of its stage (the P/D connector registers on the same NIC, nic.py l.10-11) -- each time-averaged over the
#: put's lone duration before its start, as `PUT_NIC` reads its counts. The coefficients come from the CAL record's
#: own put stamps (SAVE_SEGS, fit160.py). A put with none of these in flight prices at its floor exactly.
PUT_OWNER = "COMPASS_STORE_PUT_OWNER"
#: `PUT_OWNER`'s law fields: R / S / O / N, seconds per byte per operation in flight.
PUT_OWNER_FIELDS = ("R", "S", "O", "N")
_STAMP_SHELL = None  # the shell that stamps (one Store scheduler half a process), None unset
# ``COMPASS_HOST_LAUNCH_HEADS_POP``: the head's shell whose stage stream holds every rank's copies, None elsewhere / before it.
_STAGE_SHELL = None


def loads_by_stage(t: float) -> dict | None:
    """``COMPASS_HOST_LAUNCH_HEADS_POP``: each pipeline stage's first rank's Store loads in service at `t`
    (`stage_stream.StreamCopies.in_service`), from the head's shell; None in a process without it (a later stage)."""
    shell = _STAGE_SHELL
    stage = None if shell is None else shell.__dict__.get("_stage")
    if stage is None:
        return None
    per, pp = shell.__dict__["_per_stage"], len(shell.__dict__["_timelines"])
    return {s: stage.in_service(s * per, "load", t) for s in range(pp)}
_STAMP_SCHED = None  # the ATOM scheduler inside its `_early_load_tier_prefixes` call, None outside (LOOKUP_STAMPS)
_KVSPLIT_EVERY_S = 1.0  # `LOOKUP_STAMPS`: the holder split at most this often (the step loop's clock)


def _kvsplit(sched) -> None:
    """`LOOKUP_STAMPS`: one ``kvsplit`` line at most every `_KVSPLIT_EVERY_S` of the clock: P's KV pool by holder (reads only)."""
    shell = _STAMP_SHELL
    rt = getattr(shell, "_rt", None)
    if rt is None or not getattr(rt, "in_run", False) or threading.current_thread() is not getattr(rt, "owner", None):
        return
    now = rt.now
    if now < getattr(shell, "_kvsplit_next", 0.0):
        return
    shell._kvsplit_next = now + _KVSPLIT_EVERY_S
    bm = getattr(sched, "block_manager", None)
    state = getattr(sched, "_early_load", None)
    if bm is None or state is None:
        return
    blk = lambda seqs: sum(len(getattr(q, "block_table", None) or ()) for q in seqs)  # noqa: E731
    waiting = list(sched.waiting)
    deferred = list(getattr(sched, "deferred_free_blocks", {}).values())
    _stamp(
        "kvsplit",
        used=int(bm.kv.num_used), total=int(bm.kv.num_usable_blocks), held=int(state.held_blocks()), entries=len(state.entries),
        running=len(sched.running), running_blk=blk(sched.running), waiting=len(waiting),
        waiting_holding=sum(1 for q in waiting if getattr(q, "block_table", None)), waiting_blk=blk(waiting),
        parked=int(getattr(sched, "_num_parked_remote_kv", 0)), deferred=len(deferred), deferred_blk=blk(deferred),
    )


def _gate_inputs(state, seq=None, seq_id=None) -> dict:
    """`LOOKUP_STAMPS`: the early-load KV gate's inputs as ATOM reads them (`_early_load_tier_prefixes`): used / total pool blocks, the
    request's need, early-held blocks. Reads only; {} outside the gate's call."""
    sched = _STAMP_SCHED
    bm = getattr(sched, "block_manager", None)
    if bm is None:
        return {}
    if seq is None and seq_id is not None:
        seq = next((w for w in sched.waiting if w.id == seq_id), None)
    return {
        "used": int(bm.kv.num_used),
        "total": int(bm.kv.num_usable_blocks),
        "need": int(bm.num_pool_blocks(len(seq))) if seq is not None else None,
        "held": int(state.held_blocks()),
    }


def put_nic_check(shell) -> bool:
    """``COMPASS_STORE_PUT_NIC`` (`transfer.PUT_NIC`): on (True) only with `transfer.GET_NIC`'s view of the
    stage NIC built on `shell` (its ``_get_nic``: `GET_NIC`, `CALL_NIC_PS` and ``COMPASS_KV_CALL_NIC_STORE=1``,
    on the stage streams); refused without it. Unset: False, nothing read."""
    from atom.compass.kv import transfer as kv_transfer

    if not kv_transfer.put_nic_on():
        return False
    if getattr(shell, "_get_nic", None) is None or getattr(shell, "_stage", None) is None:
        raise ValueError(
            f"{kv_transfer.PUT_NIC}=1 prices the puts as {kv_transfer.GET_NIC}=1 prices the gets, on "
            f"{kv_transfer.CALL_NIC_PS}'s fluid with COMPASS_KV_CALL_NIC_STORE's windows: set all three"
        )
    return True


def put_owner_law(world: int):
    """`PUT_OWNER`'s law, checked: ``a_s_per_byte`` {R, S, O, N} finite non-negative seconds per byte, ``numa_of_rank`` one
    non-negative integer a rank of `world`; None unset. Refused (ValueError) when malformed or without `PUT_NIC`."""
    import json

    from atom.compass.kv import transfer as kv_transfer

    path = os.environ.get(PUT_OWNER, "")
    if not path:
        return None
    if not kv_transfer.put_nic_on():
        raise ValueError(f"{PUT_OWNER} is refused without {kv_transfer.PUT_NIC}=1: it replaces that switch's put price")
    with open(path) as f:
        law = json.load(f)
    a = law.get("a_s_per_byte")
    if not isinstance(a, dict) or set(a) != set(PUT_OWNER_FIELDS):
        raise ValueError(f"{PUT_OWNER} law {path}: a_s_per_byte must hold exactly {PUT_OWNER_FIELDS}")
    coef = {}
    for name in PUT_OWNER_FIELDS:
        value = a[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{PUT_OWNER} law {path}: {name} is {value!r}, not finite non-negative seconds per byte")
        coef[name] = float(value)
    numa = law.get("numa_of_rank")
    if (not isinstance(numa, list) or len(numa) != world
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in numa)):
        raise ValueError(f"{PUT_OWNER} law {path}: numa_of_rank must list {world} non-negative integers, one a rank")
    sib = [[j for j in range(world) if j != k and numa[j] == numa[k]] for k in range(world)]
    oth = [[j for j in range(world) if numa[j] != numa[k]] for k in range(world)]
    return {"coef": coef, "sib": sib, "oth": oth, "path": path, "numa": list(numa)}


def save_presence_on() -> bool:
    """`SAVE_PRESENCE` set to 1; unset or 0 false; any other value refused."""
    value = os.environ.get(SAVE_PRESENCE, "0")
    if value not in ("", "0", "1"):
        raise ValueError(f"{SAVE_PRESENCE}={value!r} is refused: 1 (on), or unset / 0 (off)")
    return value == "1"


def save_perkernel_law(world: int) -> dict | None:
    """`SAVE_PERKERNEL`'s law, checked (`PERKERNEL_FIELDS`, `world` non-negative seconds each); None unset."""
    import json

    path = os.environ.get(SAVE_PERKERNEL, "")
    if path in ("", "0"):
        return None
    if not save_presence_on():
        raise ValueError(f"{SAVE_PERKERNEL} is refused without {SAVE_PRESENCE}=1: the two price a save together")
    law = json.loads(Path(path).read_text())
    for name in PERKERNEL_FIELDS:
        value = law.get(name)
        if not (
            isinstance(value, list)
            and len(value) == world
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in value)
        ):
            raise ValueError(f"{SAVE_PERKERNEL} law {path}: {name} is {value!r}, not {world} non-negative seconds")
    return {name: [float(v) for v in law[name]] for name in PERKERNEL_FIELDS}


class _Shadow:
    """`SAVE_PRESENCE`: LP mooncake_store's master as this engine's own events make it, at the master's times.

    The master (`mooncake_store_server.MooncakeStoreLP`) at each of its times: finishes the calls ending then (a
    lookup's exists, leasing each key found to the reply's deadline), then runs its events in order (puts' starts
    and ends, a save's window leases), then an eviction round if one is due. The shadow is fed the same: a reply's
    lease at the call's end (``deadline - TTL``; first at equal times), a sent put or save at its arrival as the
    master takes it; `advance` runs them and the rounds up to a time, in the master's order, on the master's own
    code (`mooncake_store_server.master_of`)."""

    def __init__(self, entry: dict, ttl: float, publisher: str) -> None:
        from atom.compass.kv import mooncake_store_server as store

        self.master, self.ttl, self.publisher = store.master_of(entry), ttl, publisher
        self.refusal = store.MooncakeStoreRefusal
        self.events: list = []  # (time, 0 a finish | 1 an event, order, action)
        self._order = itertools.count()
        self.now = -math.inf
        self.late = 0  # events fed for a time already run past
        self.refused = 0  # puts the master refuses (it refuses the run)

    def _at(self, t: float, prio: int, action) -> None:
        if t < self.now:
            self.late += 1
        heapq.heappush(self.events, (t, prio, next(self._order), action))

    def advance(self, t: float) -> None:
        """Run every event and eviction round up to `t`, in the master's order."""
        master = self.master
        while True:
            ne = self.events[0][0] if self.events else math.inf
            nt = master.next_tick(self.now)
            at = min(ne, nt)
            if at > t:
                break
            self.now = max(self.now, at)
            while self.events and self.events[0][0] <= at:
                _, _, _, action = heapq.heappop(self.events)
                action(at)
            if master.next_tick(at) <= at:
                master.evict(at)

    def held(self, keys: list[str], t: float) -> list[bool]:
        """Whether the master holds each of `keys` published at `t` (`ReadExistence`)."""
        self.advance(t)
        pool = getattr(self.master, "_pool", None)
        out = []
        for key in keys:
            obj = (pool(key) if pool is not None else self.master).objects.get(key)
            out.append(obj is not None and obj.published)
        return out

    def replied(self, keys: list[str], deadline: float) -> dict:
        """A lookup's reply (its keys asked, its lease `deadline`): its exists at the call's end, first at that
        time; returns a dict the reply's present keys are checked against once it has run."""
        out: dict = {}

        def finish(now: float) -> None:
            split = getattr(self.master, "_split", None)
            parts = split(keys) if split is not None else [(self.master, (keys, None))]
            for master, (ks, _) in parts:
                for key in ks:
                    obj = master.objects.get(key)
                    if obj is not None and obj.published:
                        out[key] = obj.publisher
                        master._lease(obj.group, deadline)

        self._at(deadline - self.ttl, 0, finish)
        return out

    def saved(self, keys, groups, start: float, end: float, leases, arrival: float, kind: str = "save") -> None:
        """A put (``"put"``) or a save (``"save"``: its windows' leases first) sent to arrive at `arrival`."""
        master = self.master
        if kind == "save":
            for t_window, found in leases:
                self._at(max(t_window, arrival), 1, lambda t, f=found: master.exists(f, t))

        def take(now: float) -> None:
            try:
                new = master.put(keys, groups, self.publisher, now)
            except self.refusal:
                self.refused += 1
                return
            self._at(max(end, arrival), 1, lambda t: master.publish(new, t))

        self._at(max(start, arrival), 1, take)


def lookup_stamps_on() -> bool:
    """`LOOKUP_STAMPS` set to anything but 0."""
    return os.environ.get(LOOKUP_STAMPS, "0") not in ("", "0")


def _stamp(event: str, **fields) -> None:
    """One ``compass: c3stamp`` line at the stamping shell's clock (nothing outside a run)."""
    shell = _STAMP_SHELL
    if shell is None:
        return
    rt = shell._rt
    if not getattr(rt, "in_run", False):
        return
    import json

    owner = threading.current_thread() is getattr(rt, "owner", None)
    fields = {"ev": event, "t": rt.now if owner else None, **fields}
    logger.info("compass: c3stamp %s", json.dumps(fields, default=str))


def _install_stamps(shell) -> None:
    """`LOOKUP_STAMPS`: stamp on `shell`, wrapping ATOM's admission deferral and early-load bookkeeping once (class level; the
    wrappers call the originals unchanged and only log)."""
    global _STAMP_SHELL
    _STAMP_SHELL = shell
    shell._stamp_deferred = set()
    shell._stamp_seen = collections.OrderedDict()
    shell._stamp_gate = collections.OrderedDict()  # sid -> its last logged early-load gate outcome
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
    from atom.model_engine.early_load import EarlyLoadState

    if getattr(ChunkedOffloadSchedulerBase.lookup_pending, "_c3stamp", False):
        return
    pending = ChunkedOffloadSchedulerBase.lookup_pending

    def lookup_pending(self, seq):
        out = pending(self, seq)
        sh = _STAMP_SHELL
        if sh is not None:
            sid = str(seq.id)
            if out:
                sh._stamp_deferred.add(sid)
                _stamp("pass", sid=sid)
            elif sid in sh._stamp_deferred:
                sh._stamp_deferred.discard(sid)
                _stamp("clear", sid=sid)
        return out

    lookup_pending._c3stamp = True
    ChunkedOffloadSchedulerBase.lookup_pending = lookup_pending
    skip, submitted, prefill = EarlyLoadState.skip, EarlyLoadState.note_submitted, EarlyLoadState.note_prefill

    def gate(sid, what):
        """Log a candidate's gate outcome when it changes (the tick each gate opens), bounded memory."""
        sh = _STAMP_SHELL
        if sh is None:
            return False
        last = sh._stamp_gate
        if last.get(sid) == what:
            return False
        last[sid] = what
        last.move_to_end(sid)
        while len(last) > 8192:
            last.popitem(last=False)
        return True

    def early_skip(self, seq_id, reason):
        if gate(str(seq_id), reason):
            _stamp("early", sid=str(seq_id), what="skip", reason=reason, tick=self.tick, **_gate_inputs(self, seq_id=seq_id))
        return skip(self, seq_id, reason)

    def early_submitted(self, seq):
        gate(str(seq.id), "submitted")
        _stamp("early", sid=str(seq.id), what="submitted", tick=self.tick, **_gate_inputs(self, seq=seq))
        return submitted(self, seq)

    def early_prefill(self, seq_id):
        if seq_id in self.entries:
            _stamp("early", sid=str(seq_id), what="prefill", tick=self.tick)
        return prefill(self, seq_id)

    EarlyLoadState.skip, EarlyLoadState.note_submitted, EarlyLoadState.note_prefill = early_skip, early_submitted, early_prefill
    from atom.model_engine.scheduler import Scheduler

    sweep = Scheduler._early_load_tier_prefixes

    def early_load_tier_prefixes(self):
        global _STAMP_SCHED
        _STAMP_SCHED = self
        try:
            return sweep(self)
        finally:
            _STAMP_SCHED = None
            _kvsplit(self)

    Scheduler._early_load_tier_prefixes = early_load_tier_prefixes

#: The run-file key of the entry (`mooncake_store_server.ENTRY`).
ENTRY = "mooncake_store"
#: What the shell counts: queries and renewals sent, rank 0's loads, those that
#: read another instance's saves, its saves of one chunk or more, loads (of any
#: rank) whose lane starts past their lease, and arrival-time offers, with the
#: offers the owner stamped later than their message's arrival. Under
#: COMPASS_STORE_PAST_LEASE_GET=1, once a load past its lease has asked the
#: master, also ``past_lease_gets`` and ``past_lease_gets_failed`` (those whose
#: answer missed a key), added then, so a run without them counts as before.
COUNTS = (
    "lookups",
    "renewals",
    "loads",
    "foreign_loads",
    "saves",
    "past_lease_loads",
    "offers",
    "offers_late",
)
#: The refusal a load whose lane starts past its lease hands in.
PAST_LEASE = "mooncake_store:a load starts past its lease"
#: Under COMPASS_STORE_PAST_LEASE_GET=1, the runtime attribute and hand-in
#: section (`atom.compass.run.PAST_LEASE_GETS`) that note each load whose copy
#: started past its lease and asked the master: its request, rank, start, lease
#: deadline, lateness, when it asked, the keys it asked and missed, and whether
#: it was served.
PAST_LEASE_GETS = "past_lease_gets"
#: Wall seconds a shell waits for LP mooncake_store to name its endpoint, and
#: how often it looks.
ENDPOINT_WAIT_S, ENDPOINT_LOOK_S = 300.0, 0.05


class _ClockedTime:
    """`time` as a module reads it, its `monotonic` the LP clock's
    (`clock.now`): the 1P2D repro's kv_store scheduler, the Store's common
    scheduler, reads `time.monotonic()` for its lookup pins, its save backoff
    and its loads' dispatch stamps, where mooncake_store's own sites read
    `clock.now`. Everything else is `time`'s."""

    def __getattr__(self, name):
        import time

        return getattr(time, name)

    @staticmethod
    def monotonic() -> float:
        import time

        from atom.utils import clock

        return clock.now(time.monotonic)


def _clock_kv_store_scheduler() -> None:
    """Have the kv_store scheduler's `time.monotonic()` read the LP clock in a
    simulated process, where the tree's core reads the wall clock there."""
    try:
        from atom.kv_transfer.offload.kv_store import scheduler
    except ImportError:  # a tree with no kv_store split
        return
    if not isinstance(scheduler.time, _ClockedTime):
        scheduler.time = _ClockedTime()


def substitute() -> None:
    """Build this module's halves for every `mooncake_store` connector from now
    on, and `MultiShell` for a `multi`."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    _clock_kv_store_scheduler()

    registry = KVConnectorFactory._registry
    registry["mooncake_store"] = registry["mooncake_store"] | {
        "worker_module": __name__,
        "worker_class": SimulatedStoreWorker.__name__,
        "scheduler_module": __name__,
        "scheduler_class": StoreShell.__name__,
    }
    registry["multi"] = registry["multi"] | {
        "scheduler_module": "atom.compass.kv.lmcache_mp",
        "scheduler_class": "MultiShell",
    }


class SimulatedStoreWorker(SimulatedKVConnector):
    """`compass`'s worker half, which moves nothing, holding back the HBM the
    real Store worker allocates once the KV cache is sized."""

    @classmethod
    def kv_budget_reserve_bytes(cls, config) -> int:
        from atom.kv_transfer.offload.mooncake_store.worker import (
            MooncakeStoreOffloadConnector,
        )

        return MooncakeStoreOffloadConnector.kv_budget_reserve_bytes(config)


class StandInClient:
    """Each pool's Store client, the lookups' and every rank's: it answers as
    the master's reply the shell is taking said (`answer`, key -> the engine
    LP that published it). A put stores, a get reads all of what the answer
    holds, and the taint key is never present."""

    def __init__(self, master: str, chunk_bytes: int, size=None) -> None:
        from atom.kv_transfer.offload.mooncake_store import client

        self.master_server_addr, self.chunk_bytes = master, chunk_bytes
        # A key's bytes, where they differ by rank (`Master.size`).
        self.size = size or (lambda key: chunk_bytes)
        self.missing = client.OBJECT_NOT_FOUND
        self.answer: dict[str, str] = {}

    def exists(self, keys):
        return [int(k in self.answer) for k in keys]

    def put(self, keys, ptrs, sizes, group_ids=None, *, tally=""):
        # `tally` names the op a real client counts the call under (the 1P2D
        # repro's draft window puts its draft chunks under "draft_").
        return [0] * len(keys)

    def get(self, keys, ptrs, sizes, *, tally=""):
        return [self.size(k) if k in self.answer else self.missing for k in keys]

    def stats(self) -> dict:
        return {"counts": {}, "failures": {}}

    def register(self, ptr, nbytes) -> None:
        """Nothing to register: no pool memory exists."""

    def close(self) -> None:
        """Nothing to close."""


class StandInPool:
    """A worker's transfer slot pool, its regions `save_slots` and `load_slots`
    as the entry states them: windows as ATOM cuts them, slots that hold no
    bytes, none ever busy or quarantined."""

    device = "cpu"

    def __init__(self, entry: dict, rank: int = 0) -> None:
        from atom.compass.kv.mooncake_store_server import of_rank

        self._capacity = {
            "save": of_rank(entry, "save_slots", rank),
            "load": of_rank(entry, "load_slots", rank),
        }
        self.chunk_bytes = of_rank(entry, "chunk_bytes", rank)
        self.slot_stride = self.chunk_bytes

    def capacity(self, region: str) -> int:
        return self._capacity[region]

    def usable(self, region: str) -> int:
        return self._capacity[region]

    def quarantined(self, region: str) -> int:
        return 0

    def window(self, region: str, n_threads: int) -> int:
        from atom.kv_transfer.offload.kv_store.pool import _MIN_WINDOWS_PER_REGION

        return max(1, self.usable(region) // max(_MIN_WINDOWS_PER_REGION, n_threads))

    def acquire(self, region: str, n: int) -> list:
        return [SimpleNamespace(ptr=0, region=region) for _ in range(n)]

    def release(self, slots) -> None:
        pass

    def quarantine(self, slots, *, reason: str = "") -> None:
        pass

    def contiguous_view(self, slots):
        return None

    def strided_view(self, slots):
        return None

    def close(self) -> None:
        pass


class StandInCopies:
    """A worker's block GPU connector, which copies nothing: a save's pack
    reports each chunk of its window source-safe, highest first, as the real
    one does once its copy is done."""

    def __init__(self, source_safe) -> None:
        self.source_safe, self.operation = source_safe, None

    @contextlib.contextmanager
    def track_save_source(self, operation):
        self.operation, previous = operation, self.operation
        try:
            yield
        finally:
            self.operation = previous

    def batched_from_gpu(self, slots, starts, ends, **kwargs) -> None:
        from atom.kv_transfer.disaggregation.types import (
            SaveOperationId,
            SaveSourceGroupId,
        )

        if self.source_safe and isinstance(self.operation, SaveOperationId):
            for s, e in sorted(zip(starts, ends), reverse=True):
                self.source_safe(SaveSourceGroupId(self.operation, ((s, e),)))

    def batched_to_gpu(self, *args, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


class _Executor:
    """`AsyncStoreLookup`'s query or renewal worker: a submitted call is sent
    to LP mooncake_store, and its future set when the step loop takes the
    reply."""

    def __init__(self, shell: StoreShell, kind: str) -> None:
        self.shell, self.kind = shell, kind

    def submit(self, fn, *args):
        return self.shell._call(self.kind, fn, args)

    def shutdown(self) -> None:
        """No thread to stop."""


class _Reply(Future):
    """A Store call's future. On the step loop in a run a wait on it is an
    idle point until its reply is taken or the wait's bound, a daemon
    deadline that keeps no run alive."""

    def __init__(self, shell: StoreShell) -> None:
        super().__init__()
        self.shell = shell

    def result(self, timeout=None):
        rt = self.shell._rt
        if not self.done() and rt.in_run and threading.current_thread() is rt.owner:
            end = rt.now + (math.inf if timeout is None else timeout)
            while True:
                self.shell._take()
                if self.done() or rt.now >= end:
                    break
                rt.next_event(math.inf, end)
            if not self.done():
                raise FutureTimeout
        return super().result(timeout)


def _clocked_lookup():
    """`ClockedLookup`, defined once ATOM's `AsyncStoreLookup` may be imported."""
    from atom.kv_transfer.offload.mooncake_store import async_lookup

    class ClockedLookup(async_lookup.AsyncStoreLookup):
        """ATOM's `AsyncStoreLookup`, its workers the shell's sends, each poll
        taking the replies released so far first."""

        def __init__(self, shell: StoreShell, backend, capacity=4096):
            made = async_lookup.DaemonExecutor
            kinds = iter(("query", "renew"))
            async_lookup.DaemonExecutor = lambda *a, **k: _Executor(shell, next(kinds))
            try:
                super().__init__(backend, capacity)
            finally:
                async_lookup.DaemonExecutor = made
            self.shell = shell

        def pump(self):
            self.shell._take()
            return super().pump()

        def is_pending(self, sid):
            self.shell._take()
            return super().is_pending(sid)

        def answered(self, sid):
            self.shell._take()
            out = super().answered(sid)
            if out and _STAMP_SHELL is self.shell:
                self.shell._stamp_first_seen(sid, "answered")
            return out

        def poll(self, sid):
            self.shell._take()
            out = super().poll(sid)
            if out and _STAMP_SHELL is self.shell:
                self.shell._stamp_first_seen(sid, "poll")
            return out

        def lookup(self, seq, lookup_id=None):
            self.shell._take()
            return super().lookup(seq, lookup_id)

    return ClockedLookup


class StoreShell:
    """ATOM's `mooncake_store` scheduler half, its Store calls on LP
    ``mooncake_store`` and its ranks' copies on the step loop."""

    #: The draft ranks whose draft objects the shell asks and puts under
    #: ``COMPASS_STORE_DRAFT_KEYS=1``; None unset.
    _draft_keyed: frozenset | None = None

    def __init__(self, config) -> None:
        from atom.compass import run as compass_run
        from atom.compass.kv import mooncake_store_server as store
        from atom.compass.kv.lmcache_offload import Lanes
        from atom.compass.kv.lmcache_server import reply_channel
        from atom.compass.runner.overrides import simulated_arch
        from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
        from atom.kv_transfer.offload.mooncake_store import scheduler
        from atom.kv_transfer.offload.mooncake_store.worker import (
            MooncakeStoreOffloadConnector,
        )
        from atom.utils import clock

        self._rt = rt = clock.installed()
        if rt is None:
            raise RuntimeError("no LP runtime is installed to run the Store's calls on")
        if getattr(config.parallel_config, "pipeline_parallel_rank", 0):
            # A later pipeline stage: the head's shell keeps its ranks. ATOM's
            # half is built, for what a composite asks of it (`is_offload`,
            # ...), and never asked to schedule or look up, as ATOM's is not.
            self._inert = True
            with simulated_arch():
                self._inner = scheduler.MooncakeStoreOffloadScheduler(config)
            return
        run = compass_run.spec()
        entry = run[ENTRY]
        flags = store.check_entry(entry)
        self._ttl, self._hop = flags.default_kv_lease_ttl, store.store_rpc_s(entry)
        self._abort = run.get("on_refusal", "mark") == "abort"
        self._endpoint = Path(run["out_dir"]) / store.ENDPOINT_FILE
        me, dp = rt.me.name, config.parallel_config.data_parallel_rank
        self._me = me
        self._look = f"{me}->{ENTRY}:lookup#dp{dp}"
        self._xfer = f"{me}->{ENTRY}:transfer#dp{dp}"
        self._back = reply_channel(self._look)
        sent = {c.name for c in rt.table.channels_from(rt.me)}
        if missing := sorted({self._look, self._xfer} - sent):
            raise ValueError(
                f"{me} offloads KV to a Mooncake Store and the run's channel table "
                f"has no {', '.join(missing)}: LP mooncake_store serves the "
                "prefill side's engines, or the run's one engine"
            )
        made, lookups = scheduler.AsyncStoreLookup, _clocked_lookup()
        scheduler.AsyncStoreLookup = lambda backend, capacity=4096: lookups(
            self, backend, capacity
        )
        try:
            with contextlib.suppress(ImportError):
                # Loaded before the swap, so the namespace reads the run's arch.
                import aiter.jit.utils.chip_info  # noqa: F401
            with simulated_arch():
                self._inner = scheduler.MooncakeStoreOffloadScheduler(config)
        finally:
            scheduler.AsyncStoreLookup = made
        self._lookup = self._inner._lookup_client
        backend = self._lookup.backend
        # One master, or per-NIC pools LP mooncake_store plays as one Store a
        # rank a pool (`Pools`): a lookup asks it once for the keys each pool
        # would be asked, at once, for.
        pool = backend._pools[0]
        backend._pools = [pool]
        pool.executor = None
        self._client = StandInClient(
            pool.pool.master, entry["chunk_bytes"], store.master_of(entry).size
        )
        pool.client = self._client
        self.chunk, self._world = self._inner.chunk_size, backend._world
        self._namespace = self._inner._namespace
        if os.environ.get("COMPASS_STORE_DRAFT_KEYS", "0") == "1":
            self._draft_keyed = self._init_draft_keys(entry, backend)
        self._ranks = []
        for k in range(self._world):
            rank = MooncakeStoreOffloadConnector(config)
            rank._rank, rank._world, rank._namespace = k, self._world, self._namespace
            rank._chunk_bytes = store.of_rank(entry, "chunk_bytes", k)
            rank._in_place = False
            rank._client, rank._pool = self._client, StandInPool(entry, k)
            safe = rank._source_group_safe if rank._early_release else None
            rank._gpu_connector = StandInCopies(safe)
            self._ranks.append(rank)
        terms = {name: entry[name] for name in store.TERMS}
        stream = None
        if os.environ.get("COMPASS_STORE_ON_STREAM", "0") == "1":
            from atom.compass.kv import connector
            from atom.compass.kv.transfer import DeviceQueue

            stated = store.stream_terms(entry)
            terms |= {"store_s": stated["store_s"], "load_s": stated["load_s"]}
            self._stream_wait = stated["stream_wait"]
            self._device = DeviceQueue()
            connector.DEVICE_WATCHERS.add(self)
            stream = (self._stream_windows, self._stream_backlog)
        self._lanes = Lanes(rt, self._ranks, terms, ENTRY, stream)
        self._stage = None
        stage_stream.check_pipe()  # COMPASS_STORE_PP_REPORT_PIPE=1: refused without its report
        if stage_stream.enabled():
            self._init_stage_stream(config, entry, stream is not None)
        elif stage_stream.note_at_price() or stage_stream.launched_queue():
            raise ValueError(
                f"{stage_stream.NOTE_ENV}=1 and {stage_stream.LAUNCHED_ENV}=1 price the "
                f"copies on their stage's stream: set {stage_stream.ENV}=1 with them"
            )
        # COMPASS_KV_CALL_NIC_STORE=1: the Store's windows come off its stage streams.
        from atom.compass.kv import connector as kv_connector

        if kv_connector.call_nic_store_on() and self._stage is None:
            raise ValueError(
                f"{kv_connector.CALL_NIC_STORE}=1 reads the Store's windows off its stage "
                f"streams: set {stage_stream.ENV}=1"
            )
        # COMPASS_STORE_PUT_NIC=1: each save step's put on the head's view of its stage NIC (`_put_price`).
        if put_nic_check(self):
            self._stage.put_price = self._put_price
        # COMPASS_STORE_PUT_OWNER=<law>: that put priced from the record's own put stamps instead (`_put_price`).
        self._put_owner = put_owner_law(self._world)
        if self._put_owner is not None:
            logger.info(
                "compass: %s PUT_OWNER on: law %s, a_s_per_byte %s, numa_of_rank %s (replaces PUT_NIC's put fluid)",
                ENTRY,
                self._put_owner["path"],
                self._put_owner["coef"],
                self._put_owner["numa"],
            )
        # COMPASS_STORE_PAST_LEASE_GET=1: a load past its lease asks the master.
        self._past_get = store.past_lease_get()
        if self._past_get and self._stage is not None:
            self._stage.on_start = self._stage_started
        # COMPASS_STORE_SAVE_PRESENCE=1 (+ COMPASS_STORE_SAVE_PERKERNEL): each save window decided at its start.
        self._shadow = self._pk = None
        if save_presence_on():
            self._init_save_presence(entry, rt)
        self._tp = KVOutputAggregator(world_size=self._world)
        self._held = None  # what the ranks reported at the previous call
        self._socks: dict = {}  # channel -> its DEALER
        self._read: dict = {}  # reply seq -> (arrival, payload), untaken
        self._calls: dict = {}  # call id -> (kind, fn, args, future, keys)
        self._ids = itertools.count()
        # Per lookup id, its last reply's lease deadline and present keys.
        self._leases: collections.OrderedDict = collections.OrderedDict()
        # #3767's owner-stamped send, when the runtime has it; else the
        # offers the shell queues itself for the owner's next clock call.
        self._offer = getattr(rt, "offer", None)
        self._offered: list = []
        self._lock = threading.Lock()
        self.counts = dict.fromkeys(COUNTS, 0)
        if getattr(self, "_pp_path", None) is not None:
            self.counts |= {"pp_report_held": 0, "pp_report_forced": 0}
            if getattr(self, "_pp_polls", 1) > 1:  # COMPASS_STORE_PP_REPORT_PIPE=1
                self.counts |= {"pp_pipe_head_lagged": 0}
        if self._stage is not None and stage_stream.note_at_price():
            self.counts |= {"late_notes": 0}  # forwards heard of after a step past their launch start
        if self._stage is not None and getattr(self._stage, "_holds", False):
            # COMPASS_PP_IPC_HOLD=1: fences held by a PP IPC hold, and their seconds.
            self.counts |= {"hold_waits": 0, "hold_wait_s": 0.0}
            self._stage.counts = self.counts
        if self._shadow is not None:
            self.counts |= {"presence_windows": 0, "presence_found": 0, "presence_runs": 0,
                            "presence_mismatch_keys": 0, "presence_late_events": 0, "presence_refused": 0}
        if getattr(self._stage, "put_price", None) is not None:  # COMPASS_STORE_PUT_NIC=1
            self.counts |= {"put_nic_puts": 0, "put_nic_slowed": 0, "put_nic_extra_s": 0.0}
        if getattr(self, "_put_owner", None) is not None:  # COMPASS_STORE_PUT_OWNER: put_nic_* stay 0 (replaced)
            self.counts |= {"put_owner_puts": 0, "put_owner_slowed": 0, "put_owner_extra_s": 0.0}
        if getattr(self, "_nic_queue", None) is not None:  # COMPASS_STORE_NIC_QUEUE: put_nic_* stay 0 (replaced)
            self.counts |= {"nic_queue_gets": 0, "nic_queue_get_wait_s": 0.0, "nic_queue_get_s": 0.0, "nic_queue_puts": 0, "nic_queue_put_wait_s": 0.0, "nic_queue_put_s": 0.0}
        self.offered_late_s = 0.0  # the latest offer's lateness, at most
        if self._offer is None:
            self._install_flush()
        if lookup_stamps_on():
            _install_stamps(self)

    def _stamp_first_seen(self, sid, how: str) -> None:
        """`LOOKUP_STAMPS`: the first time a poll finds `sid`'s answer (bounded memory, as the client's)."""
        seen = self._stamp_seen
        if sid in seen:
            return
        seen[sid] = True
        while len(seen) > 4 * self._lookup.capacity:
            seen.popitem(last=False)
        _stamp("seen", sid=sid, how=how)

    def _init_save_presence(self, entry: dict, rt) -> None:
        """`SAVE_PRESENCE`: refused off the stage stream's launched queue, with a Store emptied between client runs
        or with another engine on the Store (the shadow sees this engine's events only), or with a hop no shorter
        than the steps' margin (a reply must be in before a window it may change is decided)."""
        from atom.compass.kv import mooncake_store_server as store

        if self._stage is None or not stage_stream.launched_queue():
            raise ValueError(
                f"{SAVE_PRESENCE}=1 decides each save window on its stage's stream: set "
                f"{stage_stream.ENV}=1 and {stage_stream.LAUNCHED_ENV}=1"
            )
        if any(field in entry for field in store.CLIENT_RUN_FIELDS):
            raise ValueError(f"{SAVE_PRESENCE}=1 shadows a Store never emptied: the entry states {store.CLIENT_RUN_FIELDS}")
        target = rt.table.channel(self._xfer).target
        others = sorted(c.name for c in rt.table.channels_into(target) if c.source != rt.me)
        if others:
            raise ValueError(
                f"{SAVE_PRESENCE}=1 shadows the Store from this engine's own calls, and other engines call it: "
                f"{', '.join(others)}"
            )
        if not self._hop < stage_stream.NOTE_MARGIN_S:
            raise ValueError(
                f"{SAVE_PRESENCE}=1: the Store hop {self._hop} s is not shorter than the steps' margin "
                f"{stage_stream.NOTE_MARGIN_S} s"
            )
        self._shadow = _Shadow(entry, self._ttl, self._me)
        self._shadow_checks: list = []  # (call end, shadow's present, reply's present)
        self._pk = save_perkernel_law(self._world)
        self._stage.save_step = self._save_step

    def __getattr__(self, name: str):
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    # -- the Store's calls ---------------------------------------------------

    def _keys(self, seq, first: int, last: int | None) -> list[str]:
        """Every rank's keys of `seq`'s prompt chunks ``[first, last)``, as
        `_StoreLookup` asks them; to the last whole chunk with `last` None."""
        from atom.kv_transfer.offload.mooncake_store.keys import (
            DIGEST_BYTES,
            chunk_keys,
        )
        from atom.kv_transfer.offload.mooncake_store.scheduler import (
            prompt_chunk_hashes,
        )

        hashes = prompt_chunk_hashes(seq, self.chunk)
        chunks = len(hashes) // DIGEST_BYTES
        last = chunks if last is None else min(last, chunks)
        keys = []
        for rank in range(self._world):
            keys += chunk_keys(self._namespace, rank, self._world, hashes, first, last)
        return keys

    # -- COMPASS_STORE_DRAFT_KEYS=1 -------------------------------------------

    @staticmethod
    def _init_draft_keys(entry: dict, backend) -> frozenset:
        """The draft ranks ATOM's lookup asks draft objects of; refused without
        a draft window (``ATOM_MOONCAKE_STORE_DRAFT_WINDOW``) or without the
        entry's ``draft_chunk_bytes``."""
        from atom.compass.kv.mooncake_store_server import DRAFT_FIELD

        if getattr(backend, "draft_window", None) is None:
            raise ValueError(
                "COMPASS_STORE_DRAFT_KEYS=1 keys the draft objects of a draft "
                "window, and this engine runs none (ATOM_MOONCAKE_STORE_DRAFT_WINDOW "
                "unset, or no DSpark draft reading a sliding window)"
            )
        if DRAFT_FIELD not in entry:
            raise ValueError(
                f"COMPASS_STORE_DRAFT_KEYS=1 puts draft objects, and the run file's "
                f"{ENTRY} entry states no {DRAFT_FIELD} for their bytes"
            )
        return frozenset(backend.draft_ranks)

    def _draft_lookup_keys(self, seq, first: int, last: int | None) -> list[str]:
        """The draft keys ATOM's Store lookup asks with `seq`'s rank keys of
        chunks ``[first, last)``: a query's (`last` None), the prompt's read
        window ``_draft_range``; a renewal's, the window's chunks from
        ``max(first, d0)`` to `last` (`_StoreLookup.renew`)."""
        from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES
        from atom.kv_transfer.offload.mooncake_store.scheduler import (
            prompt_chunk_hashes,
        )

        backend = self._lookup.backend
        hashes = prompt_chunk_hashes(seq, self.chunk)
        chunks = len(hashes) // DIGEST_BYTES
        if last is None:
            return backend._draft_keys(hashes, backend._draft_range(seq, chunks))
        last = min(last, chunks)
        d0 = backend._draft_range(seq, last).start
        return backend._draft_keys(hashes, range(max(first, d0), last))

    def _draft_save_keys(self, k: int, req, first: int, end: int) -> list[str]:
        """Rank `k`'s draft objects a save of chunks ``[first, end)`` of `req`
        puts, as ATOM's worker does (`_draft_chunks_of`): its ``draft_chunks``
        inside them, a draft rank's only; none unset."""
        from atom.kv_transfer.offload.mooncake_store.keys import draft_chunk_keys

        span = getattr(req, "draft_chunks", None)
        if self._draft_keyed is None or k not in self._draft_keyed or span is None:
            return []
        lo, hi = max(int(span[0]), first), min(int(span[1]), end)
        if lo >= hi:
            return []
        return draft_chunk_keys(self._namespace, k, self._world, req.chunk_hashes, lo, hi)

    def _call(self, kind: str, fn, args) -> Future:
        """A query (`fn` ``_query``, `args` the sequence and its lookup id) or a
        renewal (``_renew``, the sequence and its tokens' range) the lookup
        client submits: sent, its future set when the reply is taken."""
        future, rt, seq = _Reply(self), self._rt, args[0]
        if kind == "query":
            keys = self._keys(seq, 0, None)
            if getattr(self, "_draft_keyed", None) is not None:
                keys += self._draft_lookup_keys(seq, 0, None)
        else:
            first, last = args[1] // self.chunk, args[2] // self.chunk
            keys = self._keys(seq, first, last)
            if getattr(self, "_draft_keyed", None) is not None:
                keys += self._draft_lookup_keys(seq, first, last)
        if not keys or not rt.in_run:
            # Nothing a master would be asked, which ATOM answers itself (0),
            # or no clock to ask it on, outside the run: no answer, and a
            # renewal that renews nothing.
            future.set_result(0 if not keys or kind == "renew" else None)
            return future
        with self._lock:
            rid = next(self._ids)
            self._calls[rid] = (kind, fn, args, future, keys)
            self.counts["lookups" if kind == "query" else "renewals"] += 1
        if _STAMP_SHELL is self:
            _stamp("send", rid=rid, sid=args[1] if kind == "query" else str(seq.id), kind=kind, keys=len(keys))
        self._send_lookup((kind, rid, keys))
        return future

    def _send_lookup(self, payload) -> None:
        """Send a query or renewal on this engine's lookup channel.

        The #3767 seam, the one place a Store call is sent off the step loop.
        The step loop, the clock owner, sends at once. An offer from the
        engine's input thread (`EngineCore._offer_tier_lookups`) may not stamp
        a send in a run, so it is handed to the clock owner as a callable
        (`_offered_send`), with the arrival of the message the handler was
        given, the owner's clock while it waits for the handler:

        - with #3767's `LPRuntime.offer`, the owner makes it once the handler
          is back at its wait point, stamped at that arrival, before it
          releases the next message; as the engine's request channels are
          offering (`add_mooncake_store`), (b) grants an arrival inside a
          forward's TAR first, so it is stamped there too;
        - on a runtime without it (a tree before #3767's base), the shell
          queues it and the owner makes it at its next clock
          call (`_install_flush`), at the clock the releasing grant left it: the
          arrival when the engine was idle, the forward's end inside one,
          counted in ``offers_late``.
        """
        rt = self._rt
        if threading.current_thread() is rt.owner:
            self._send(self._look, payload)
            return
        send = functools.partial(self._offered_send, rt.now, payload)
        with self._lock:
            self.counts["offers"] += 1
            if self._offer is None:
                self._offered.append(send)
                return
        self._offer(send)

    def _offered_send(self, arrival: float, payload) -> None:
        """Make an offered send on the owner, at its clock now; count it late
        when that is past the arrival of the message that offered it."""
        late = self._rt.now - arrival
        if late > 0:
            self.counts["offers_late"] += 1
            self.offered_late_s = max(self.offered_late_s, late)
        self._send(self._look, payload)

    def _flush(self) -> None:
        """On the owner, make the offers the shell queued itself."""
        if not self._offered or threading.current_thread() is not self._rt.owner:
            return
        with self._lock:
            offered, self._offered = self._offered, []
        for send in offered:
            send()

    def _install_flush(self) -> None:
        """On a runtime with no `offer`, have the owner make the queued offers
        before each clock call it makes or answers itself, as `offer` makes
        those of a thread no release handed a message."""
        rt = self._rt
        for name in ("_ca_send", "_own_step"):
            call = getattr(rt, name)

            def flushing(*args, _call=call, **kwargs):
                self._flush()
                return _call(*args, **kwargs)

            setattr(rt, name, flushing)

    def _socket(self, ch: str):
        """`ch`'s DEALER to LP mooncake_store, opened at its first send once
        the LP names its endpoint."""
        import zmq

        if ch not in self._socks:
            # Named before the LP's first clock call, so before any grant lets
            # a request reach this engine: the wait reads no clock, and its
            # bound only turns a missing LP into an error naming the file.
            looks = int(ENDPOINT_WAIT_S / ENDPOINT_LOOK_S)
            while not self._endpoint.exists():
                if not looks:
                    raise RuntimeError(
                        f"LP mooncake_store named no endpoint in {self._endpoint} "
                        f"within {ENDPOINT_WAIT_S:.0f} s"
                    )
                looks -= 1
                threading.Event().wait(ENDPOINT_LOOK_S)
            sock = zmq.Context.instance().socket(zmq.DEALER)
            sock.connect(self._endpoint.read_text().strip())
            self._socks[ch] = sock
        return self._socks[ch]

    def _send(self, ch: str, payload) -> float:
        """Send `payload` on `ch` now; return its arrival."""
        rt = self._rt
        stamp = rt.stamp_send(ch)
        header = pickle.dumps((ch, *stamp))
        self._socket(ch).send_multipart([header, pickle.dumps(payload)])
        return stamp[0]

    def _take(self) -> None:
        """On the step loop in a run: flush the queued offers, then take every
        lookup reply released so far, in arrival order, first waiting for any
        released one still on the wire."""
        import zmq

        rt = self._rt
        if not rt.in_run or threading.current_thread() is not rt.owner:
            return
        self._flush()
        sock, back = self._socks.get(self._look), self._back
        if sock is None:
            return
        while True:
            while True:
                try:
                    header, payload = sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                ch, arrival, seq = pickle.loads(header)
                rt.check_arrival(ch, arrival, seq)
                self._read[seq] = (arrival, payload)
            with rt.lock:
                if rt.released[back] <= rt.arrived[back]:
                    break
            sock.poll()
        with rt.lock:
            due = sorted(
                (a, s) for s, (a, _) in self._read.items() if s in rt.released[back]
            )
            for _, seq in due:
                rt.count_done_locked(back, seq)
        for a, seq in due:
            if _STAMP_SHELL is self:
                self._stamp_released = a
            self._answer(pickle.loads(self._read.pop(seq)[1]))

    def _answer(self, reply) -> None:
        """Run the call a reply answers over it: `_StoreLookup.lookup`, its
        ``asked_at`` the reply's start less a hop, or ATOM's ``_renew``; keep
        the reply's lease for the request's load."""
        rid, start, deadline, present = reply
        with self._lock:
            kind, fn, args, future, keys = self._calls.pop(rid)
        shadow = self.__dict__.get("_shadow")
        if shadow is not None:  # SAVE_PRESENCE: the master's exists at the call's end, checked once it has run
            self._shadow_checks.append((deadline - self._ttl, shadow.replied(keys, deadline), present))
        if kind == "get":  # COMPASS_STORE_PAST_LEASE_GET=1: a load's get
            req, k = args
            logger.info(
                "compass: mooncake_store get of %s for rank %d at %r: %d of %d "
                "keys present",
                req.req_id,
                k,
                self._rt.now,
                len(present),
                len(keys),
            )
            future.set_result(present)
            return
        seq = args[0]
        sid = args[1] if kind == "query" else str(seq.id)
        if _STAMP_SHELL is self:
            _stamp("reply", rid=rid, sid=sid, kind=kind, asked=start - self._hop, start=start,
                   released=getattr(self, "_stamp_released", None), keys=len(keys), present=len(present))
        logger.info(
            "compass: mooncake_store %s of %s at %r: chunk 0 %s, %d of %d keys "
            "present, %d another instance's",
            kind,
            sid,
            self._rt.now,
            keys[0].rpartition("/")[2][:12],
            len(present),
            len(keys),
            sum(p != self._me for p in present.values()),
        )
        self._leases[sid] = (deadline, present)
        self._leases.move_to_end(sid)
        lookup = self._lookup
        while len(self._leases) > 2 * lookup.capacity:
            self._leases.popitem(last=False)
        if future.cancelled():
            return
        self._client.answer = present
        try:
            if kind == "query":
                with lookup.lock:
                    lookup.asked_at[sid] = start - self._hop
                    lookup.asked_at.move_to_end(sid)
                    while len(lookup.asked_at) > 2 * lookup.capacity:
                        lookup.asked_at.popitem(last=False)
                value = lookup.backend.lookup(seq, lookup_id=sid)
            else:
                value = fn(*args)
        except Exception as exc:  # noqa: BLE001  # handed to the waiter
            future.set_exception(exc)
        else:
            future.set_result(value)
        finally:
            self._client.answer = {}

    # -- the ranks' copies ---------------------------------------------------

    # -- COMPASS_STORE_ON_STREAM=1 -------------------------------------------

    def device_forward(self, window) -> None:
        """The head stage's forward returned: its launch and device run,
        `window` (`HostDeviceRecurrence.window`), join its queue. No copy
        starts before now, so the forwards launched before this one's start
        are dropped. Under ``COMPASS_STORE_STAGE_STREAM=1`` it joins the head
        stage's timeline (`stage_stream.StageTimeline`)."""
        if window is not None and getattr(self, "_stage", None) is not None:
            if not stage_stream.priced_here():  # else added at its price
                self._timelines[0].add(*window)
            return
        if window is not None:
            self._device.add(*window)
            self._device.forget_before(window[0])

    def priced_forward(self, window) -> None:
        """``COMPASS_STORE_NOTE_AT_PRICE=1``: the head stage's forward, priced:
        its launch and device run join its stage's timeline now
        (`stage_stream.price_hook`)."""
        if window is not None and getattr(self, "_stage", None) is not None:
            self._note_late(window)
            self._timelines[0].add(*window)

    def _note_late(self, window) -> None:
        """Count a forward heard of after a step past its launch start was decided."""
        decided = self.__dict__.get("_decided")
        if decided is not None and window[0] < decided:
            self.counts["late_notes"] += 1

    def _stream_backlog(self, k: int, t: float) -> float:
        """The seconds rank `k`'s window enqueued at `t` waits on its stage's
        stream: its ``stream_wait`` x the head stage's backlog."""
        return self._stream_wait[k] * (self._device.reached(t) - t)

    def _stream_windows(self, k: int, kind: str, req, chunks: int) -> int:
        """The windows of rank `k`'s copy of `req` that enqueue a copy on its
        stage's stream: a load's every window, as ATOM's worker cuts them
        (`pool.window`), a save's those holding a chunk its request's last
        lookup or renewal reply did not find, whose windows it packs."""
        from atom.kv_transfer.offload.mooncake_store.keys import chunk_keys

        rank = self._ranks[k]
        workers = rank.load_workers if kind == "load" else rank.save_workers
        size = rank._pool.window(kind, workers)
        if kind == "load":
            return -(-chunks // size)
        first, end = self._chunks(kind, req)
        _, present = self._leases.get(str(req.req_id), (-math.inf, {}))
        if not present:
            return -(-chunks // size)
        keys = chunk_keys(self._namespace, k, self._world, req.chunk_hashes, first, end)
        return sum(
            any(key not in present for key in keys[i : i + size])
            for i in range(0, len(keys), size)
        )

    # -- COMPASS_STORE_STAGE_STREAM=1 -----------------------------------------

    def _init_stage_stream(self, config, entry: dict, on_stream: bool) -> None:
        """Each rank's copies on its stage's stream (`stage_stream`): the
        entry's ``stage_stream`` floors, a timeline a stage (the head's from
        its own forwards, a later stage's from its notes), the ranks'
        workers."""
        from atom.compass.kv import connector

        if on_stream:
            raise ValueError(
                "COMPASS_STORE_ON_STREAM=1 and COMPASS_STORE_STAGE_STREAM=1 each "
                "price the copies on the stream; set one"
            )
        self._stage_terms = stage_stream.check_terms(entry)
        # ATOM keeps the stage count on the config itself ().
        pp = int(getattr(config, "pipeline_parallel_size", 1) or 1)
        if self._world % pp:
            raise ValueError(f"world {self._world} is no multiple of {pp} stages")
        self._per_stage = self._world // pp
        self._timelines = [stage_stream.StageTimeline() for _ in range(pp)]
        workers = [{"load": r.load_workers, "save": r.save_workers} for r in self._ranks]
        # COMPASS_STORE_LAUNCHED_QUEUE=1: a copy waits for the work queued on its
        # stream at its enqueue; on a pipeline the head must know a later stage's
        # forward from its price (COMPASS_STORE_NOTE_AT_PRICE=1) for that.
        launched = stage_stream.launched_queue()
        if launched and pp > 1 and not stage_stream.note_at_price():
            raise ValueError(
                f"{stage_stream.LAUNCHED_ENV}=1 on {pp} pipeline stages needs "
                f"{stage_stream.NOTE_ENV}=1: a later stage's forward in launch reaches "
                "the head only when its call returns otherwise"
            )
        # COMPASS_PP_IPC_HOLD=1: the stages' PP IPC holds hold the copies'
        # fences (refused without COMPASS_STORE_LAUNCHED_QUEUE=1; inert
        # without a pipeline priced under PP_IPC and EVENT_SYNC).
        from atom.compass.runner.pp_send import hold_active

        holds = hold_active() and pp > 1
        self._stage = stage_stream.StreamCopies(
            workers,
            [self._timelines[k // self._per_stage] for k in range(self._world)],
            self._stage_terms["share"],
            launched=launched,
            **({"holds": True} if holds else {}),
        )
        self._stage_seq = itertools.count()
        self._stage_pending: dict = {}  # seq -> {stage: [(rank, kind, req)]}
        from atom.compass.kv.launch_heads import pop_on

        if pop_on():  # COMPASS_HOST_LAUNCH_HEADS_POP: the launches read their ranks' loads in service off this stream
            global _STAGE_SHELL
            _STAGE_SHELL = self
        if connector.call_nic_store_on():
            # COMPASS_KV_CALL_NIC_STORE=1: each rank's get / put windows reach the
            # serving stage on its NIC (`_record_window`).
            self._stage.on_window = self._record_window
        from atom.compass.kv import send_card

        if send_card.send_card_on():  # COMPASS_KV_SEND_CARD: the copies themselves, in the windows' place, reach the send card
            self._stage.on_copy = self._record_copy
        from atom.compass.kv import transfer as kv_transfer

        self._get_nic = None
        if kv_transfer.get_nic_on():
            # COMPASS_STORE_GET_NIC=1: each load window's get priced on its stage NIC's
            # fluid (`_get_price`), from the stages' P->D calls (the head's own, the later
            # stages' notes) and the ranks' windows as the head decides them.
            if not (connector.call_nic_store_on() and kv_transfer.call_nic_ps_on()):
                raise ValueError(
                    f"{kv_transfer.GET_NIC}=1 prices the gets on {kv_transfer.CALL_NIC_PS}'s fluid with "
                    f"{connector.CALL_NIC_STORE}'s windows: set both"
                )
            path = os.environ.get(kv_transfer.CALL_LAW, "")
            self._get_nic = (kv_transfer.GetNicLaw.load(path), kv_transfer.PSLaw.load(path))
            if len(self._get_nic[0].store_get_chunk_bytes) != pp:
                raise ValueError(f"the get law states {len(self._get_nic[0].store_get_chunk_bytes)} stages, the run {pp}")
            if len(self._get_nic[0].store_get_floor_s_per_chunk) != self._world:
                raise ValueError(
                    f"the get law states a per-chunk get floor for {len(self._get_nic[0].store_get_floor_s_per_chunk)} "
                    f"ranks, the run {self._world}"
                )
            self._pd_done = [kv_transfer.Wire() for _ in range(pp)]
            self._pd_live: list = [() for _ in range(pp)]
            self._win = [(kv_transfer.Wire(), kv_transfer.Wire()) for _ in range(self._world)]
            self._stage.get_price = self._get_price
        # COMPASS_STORE_NIC_QUEUE: a rank's gets and puts wait for the ones it posted before them (`nic_queue`),
        # in place of `_get_price`'s and `_put_price`'s shares of the card.
        from atom.compass.kv.nic_queue import NIC_QUEUE, Line, nic_queue_law

        self._nic_queue = nic_queue_law(self._world)
        if self._nic_queue is not None:
            if self._get_nic is None or not kv_transfer.put_nic_on():
                raise ValueError(f"{NIC_QUEUE} prices at {kv_transfer.GET_NIC}=1's and {kv_transfer.PUT_NIC}=1's hooks: set both")
            if os.environ.get(PUT_OWNER, ""):
                raise ValueError(f"{NIC_QUEUE} and {PUT_OWNER} both price the puts: set one")
            self._line = [(Line(), Line()) for _ in range(self._world)]  # a rank's gets and puts, as priced
            self._stage.start_price = self._queue_get_start
            logger.info("compass: Store reads and writes queue on a rank's card: on, %r", self._nic_queue)
        connector.DEVICE_WATCHERS.add(self)
        # COMPASS_STORE_PP_REPORT=1: a later stage's finished loads reach the
        # scheduler as its polls report them (`stage_stream.ReportPath`).
        self._pp_path = None
        if stage_stream.report_enabled() and pp > 1:
            kv = getattr(config, "kv_transfer_config", None)
            self._pp_path = stage_stream.ReportPath(pp, stage_stream.idle_poll_s(kv))
            self._pp_end: dict = {}  # (request, rank) -> its load's end
            self._pp_hold: list = []  # (rank, stage, field, completion, end)
            # COMPASS_STORE_PP_REPORT_PIPE=1: the poll that carries a later stage's
            # report, and the head stage's ranks' loads of the previous call.
            self._pp_polls = 1
            if stage_stream.pipe_enabled():
                self._pp_polls = 2
                self._pp_lag0: dict = {}  # head-stage rank -> (finished, failed) loads
                logger.info(
                    "compass: Store PP report pipelined: on, a later stage's load at its poll %d "
                    "after the copy's end, idle poll %s s",
                    self._pp_polls,
                    self._pp_path.idle_s,
                )

    def _record_window(self, k: int, kind: str, start: float, end: float) -> None:
        """``COMPASS_KV_CALL_NIC_STORE=1``: rank `k`'s Store window ``[start, end]``
        (``'get'`` / ``'put'``) to the fluid of the serving stage on its NIC: the
        head's own at once, a later stage's with the next Store metadata the head
        sends it (`stage_stream.windows_out`). A stage serves its first rank's
        writes (``tp0``), so only that rank's windows share them."""
        from atom.compass.kv import connector

        if getattr(self, "_get_nic", None) is not None:  # COMPASS_STORE_GET_NIC: the head's own view
            gets, puts = self._win[k]
            (gets if kind == "get" else puts).add(start, end)
        if k % self._per_stage or self._stage.on_copy is not None:
            return
        stage = k // self._per_stage
        if stage == 0:
            connector.add_store_windows([(kind, start, end)])
        else:
            stage_stream.windows_out(stage, kind, start, end)

    def _record_copy(self, k: int, kind: str, start: float, end: float) -> None:
        """`send_card.SEND_CARD`: rank `k`'s copy (``'load'`` / ``'save'``) is in service over ``[start, end]``: told to the
        serving stage on its card as `_record_window` tells a window."""
        from atom.compass.kv import connector

        if k % self._per_stage:
            return
        stage, kind = k // self._per_stage, "get" if kind == "load" else "put"
        if stage == 0:
            connector.add_store_windows([(kind, start, end)])
        else:
            stage_stream.windows_out(stage, kind, start, end)

    def _get_price(self, k: int, t: float, pre: float) -> float:
        """``COMPASS_STORE_GET_NIC=1``: the seconds of rank `k`'s load-window get
        starting at `t` that the entry prices `pre`: its chunks (``pre`` over the entry's
        per-chunk get) times the stage's chunk bytes, at ``min(Rg, pg C / (n_pd + pg
        (n_get + 1) + pp n_put))`` (`transfer.GET_NIC`), Rg and C each over the entry's
        Store layout (`transfer.GET_LAYOUT`: 1.0 on the entry the law was fitted with)."""
        from atom.compass.kv import connector
        from atom.compass.kv.transfer import spans_average

        if getattr(self, "_nic_queue", None) is not None:  # as known now; `_queue_get_start` prices it
            return self._queue_get(k, t, pre)[0]
        law, ps = self._get_nic
        stage = k // self._per_stage
        per_chunk = self._stage_terms["load"][k][1]
        chunks = round(pre / per_chunk)
        nbytes = chunks * law.store_get_chunk_bytes[stage]
        f = law.layout(k, per_chunk)  # the entry's Store layout over the law's (GET_LAYOUT)
        rg = law.store_get_solo_bytes_per_s[stage] / f
        lone = nbytes / rg
        if stage == 0:
            own = connector.pd_state()
            done, live = own if own is not None else (self._pd_done[0], ())
        else:
            done, live = self._pd_done[stage], self._pd_live[stage]
        n_pd = spans_average(done, live, t - lone, t)
        gets, puts = self._win[k]
        w = n_pd + ps.call_ps_get_weight * (gets.count(t) + 1) + ps.call_ps_put_weight * puts.count(t)
        rate = min(rg, ps.call_ps_get_weight * (ps.call_ps_nic_bytes_per_s / f) / w)
        return nbytes / rate if nbytes else pre

    def _card_calls(self, stage: int, a: float, t: float) -> float:
        """The KV calls to decode in flight on `stage`'s card, averaged over ``[a, t]``."""
        from atom.compass.kv import connector
        from atom.compass.kv.transfer import spans_average_local

        own = connector.pd_state() if stage == 0 else None
        done, live = own if own is not None else (self._pd_done[stage], self._pd_live[stage] if stage else ())
        return spans_average_local(done, live, a, t)

    def _queue_get(self, k: int, t: float, pre: float) -> tuple:
        """`nic_queue.NIC_QUEUE`: rank `k`'s load-window get starting at `t` that the entry prices `pre`, on the requests priced so
        far: ``(seconds, chunks, layout, the card's free time, KV calls)``."""
        per_chunk = self._stage_terms["load"][k][1]
        chunks = round(pre / per_chunk)
        if chunks <= 0:
            return pre, 0, 1.0, -math.inf, 0.0
        q, layout = self._nic_queue, self._get_nic[0].layout(k, per_chunk)
        ahead = max(line.last_end(t) for line in self._line[k])
        calls = self._card_calls(k // self._per_stage, t - q.get_lone(k, chunks, layout), t)
        return q.get(k, chunks, layout, t, ahead, calls), chunks, layout, ahead, calls

    def _queue_get_start(self, k: int, t: float, pre: float) -> float:
        """`_queue_get` at the get's start `t`: the price it runs with; the get joins the rank's line."""
        out, chunks, layout, ahead, calls = self._queue_get(k, t, pre)
        if chunks <= 0:
            return out
        self._line[k][0].add(t, t + out)
        self.counts["nic_queue_gets"] += 1
        self.counts["nic_queue_get_wait_s"] += max(0.0, ahead - t)
        self.counts["nic_queue_get_s"] += out
        if _STAMP_SHELL is not None:  # LOOKUP_STAMPS: reads only
            _stamp("nicq", op="get", k=k, t=t, n=chunks, layout=layout, ahead=ahead, calls=calls, s=out)
        return out

    def _queue_put(self, copy, i: int, t: float, post: float) -> float:
        """`nic_queue.NIC_QUEUE`: the post of save step `i` of `copy`: its put, starting at `t`, plus the entry's fixed term on
        the copy's last step, which follows the put and holds no card."""
        k = copy.rank
        fixed, _, _, per_chunk = self._stage_terms["save"][k]
        floor = self._pk["put_chunk"][k] if self._pk is not None else per_chunk
        tail = fixed if i == len(copy.steps) - 1 else 0.0
        chunks = round((post - tail) / floor) if floor > 0 else 0
        if chunks <= 0:
            return post
        q = self._nic_queue
        ahead = self._line[k][0].last_end(t)
        calls = self._card_calls(k // self._per_stage, t - q.put_lone(k, chunks), t)
        out = q.put(k, chunks, t, ahead, calls)
        self._line[k][1].add(t, t + out)
        self.counts["nic_queue_puts"] += 1
        self.counts["nic_queue_put_wait_s"] += max(0.0, ahead - t)
        self.counts["nic_queue_put_s"] += out
        if _STAMP_SHELL is not None:  # LOOKUP_STAMPS: reads only
            _stamp("nicq", op="put", k=k, t=t, n=chunks, layout=1.0, ahead=ahead, calls=calls, s=out)
        return tail + out

    def _put_price(self, copy, i: int, t: float, post: float) -> float:
        """``COMPASS_STORE_PUT_NIC=1``: the post of save step `i` of `copy` (its put, plus the entry's fixed
        term on the copy's last step), the put starting at `t`: its chunks (the put over the rank's per-chunk
        put -- `SAVE_PERKERNEL`'s ``put_chunk``, else the entry's) times the stage's chunk bytes, at ``min(Rf,
        pp C / (n_pd + pg n_get + pp (n_put + 1)))`` (`transfer.PUT_NIC`), Rf a chunk's bytes over that
        per-chunk put, the counts averaged over the put's lone duration before `t`: the stage's calls as
        `_get_price` reads them, the rank's other get / put windows. Where the fluid leaves the put its
        floor's rate, the post comes back as it was."""
        from atom.compass.kv import connector
        from atom.compass.kv.transfer import spans_average_local

        if getattr(self, "_nic_queue", None) is not None:
            return self._queue_put(copy, i, t, post)
        law, ps = self._get_nic
        k = copy.rank
        stage = k // self._per_stage
        fixed, _, _, per_chunk = self._stage_terms["save"][k]
        floor = self._pk["put_chunk"][k] if self._pk is not None else per_chunk
        tail = fixed if i == len(copy.steps) - 1 else 0.0  # the fixed term ends the save's last step
        put = post - tail
        chunks = round(put / floor) if floor > 0 else 0
        if chunks <= 0:
            return post
        cb = law.store_get_chunk_bytes[stage]
        a = t - chunks * floor  # the put alone, at its floor
        if stage == 0:
            own = connector.pd_state()
            done, live = own if own is not None else (self._pd_done[0], ())
        else:
            done, live = self._pd_done[stage], self._pd_live[stage]
        gets, puts = self._win[k]
        po = getattr(self, "_put_owner", None)
        if po is not None:  # COMPASS_STORE_PUT_OWNER: the record's put law, in place of the fluid below
            c = po["coef"]
            per_byte = (
                c["R"] * spans_average_local(gets, (), a, t)
                + c["S"] * sum(spans_average_local(self._win[j][0], (), a, t) for j in po["sib"][k])
                + c["O"] * sum(spans_average_local(self._win[j][0], (), a, t) for j in po["oth"][k])
                + c["N"] * spans_average_local(done, live, a, t)
            )
            extra = chunks * cb * per_byte
            if not math.isfinite(extra) or extra < 0:
                raise ValueError(f"{PUT_OWNER}: a put's extra came out {extra!r}")
            self.counts["put_owner_puts"] += 1
            if extra > 0:
                self.counts["put_owner_slowed"] += 1
                self.counts["put_owner_extra_s"] += extra
            return post + extra
        w = (spans_average_local(done, live, a, t) + ps.call_ps_get_weight * spans_average_local(gets, (), a, t)
             + ps.call_ps_put_weight * (spans_average_local(puts, (), a, t) + 1.0))
        cap = ps.call_ps_put_weight * ps.call_ps_nic_bytes_per_s / w
        self.counts["put_nic_puts"] += 1
        if cap * floor >= cb:  # the floor's rate or more: the put as it was
            return post
        extra = chunks * cb / cap - put
        self.counts["put_nic_slowed"] += 1
        self.counts["put_nic_extra_s"] += extra
        return post + extra

    def _take_pd(self, note) -> None:
        """``COMPASS_STORE_GET_NIC=1``: a later stage's P->D calls off its note."""
        pd = getattr(note, "pd", None)
        if pd is None or getattr(self, "_get_nic", None) is None:
            return
        done, live = pd
        for s, e in done:
            self._pd_done[note.pp_rank].add(s, e)
        self._pd_live[note.pp_rank] = tuple(live)

    def _stage_meta(self, meta) -> None:
        """Number `meta` when it holds Store work; queue the head stage's
        ranks' copies now, and hold a later stage's for its hand-off."""
        work = [
            (kind, req)
            for req in meta.requests
            for kind, spec in (("load", req.load_spec), ("save", req.save_spec))
            if spec is not None
        ]
        if not work:
            return
        seq = next(self._stage_seq)
        meta.compass_stage_seq = seq
        now = self._rt.read_clock()
        for k, rank in enumerate(self._ranks):
            stage = k // self._per_stage
            for kind, req in work:
                if not (rank._do_load if kind == "load" else rank._do_save):
                    continue
                if stage == 0:
                    self._stage_queue(k, kind, req, now)
                else:
                    held = self._stage_pending.setdefault(seq, {})
                    held.setdefault(stage, []).append((k, kind, req))

    def _stage_queue(self, k: int, kind: str, req, t: float) -> None:
        """Queue rank `k`'s copy of `req`, handed over at `t`, its steps from
        the request's last reply (`stage_stream.load_steps`, `save_steps`)."""
        from atom.kv_transfer.offload.mooncake_store.keys import chunk_keys

        first, end = self._chunks(kind, req)
        n = end - first
        deadline, present = self._leases.get(str(req.req_id), (-math.inf, {}))
        keys = (
            chunk_keys(self._namespace, k, self._world, req.chunk_hashes, first, end)
            if n
            else []
        )
        terms = self._stage_terms
        if kind == "load":
            size = terms["load_window"][k]
            fails = next(
                (
                    w
                    for w, i in enumerate(range(0, n, size))
                    if any(key not in present for key in keys[i : i + size])
                ),
                None,
            )
            steps = stage_stream.load_steps(terms["load"][k], size, n, fails) if n else []
        elif self.__dict__.get("_shadow") is not None:  # SAVE_PRESENCE: each window decided at its start
            size = terms["save_window"][k]
            steps = [None] * len(range(n, 0, -size)) if n else []
            if _STAMP_SHELL is not None:
                missing = [sum(key not in present for key in keys[max(0, i - size) : i]) for i in range(n, 0, -size)]
                _stamp(
                    "savepx", rid=str(req.req_id), k=k, handoff=t, first=first, n=n, win=size, miss=missing,
                    leased=str(req.req_id) in self._leases, dl=deadline,
                )
            lease = {"deadline": deadline, "present": present, "pres": self._presence_of(k, req, first, end, keys, size)}
            copy = stage_stream.Copy(k, kind, req, t, steps, n, producer=True, extra=lease)
            if self._pk is not None:
                copy.fence_rd = self._pk["fence_rd"][k]
            self._stage.queue(copy)
            return
        else:
            size = terms["save_window"][k]
            # ATOM's worker takes a save's windows highest first.
            missing = [
                sum(key not in present for key in keys[max(0, i - size) : i])
                for i in range(n, 0, -size)
            ]
            steps = stage_stream.save_steps(terms["save"][k], missing) if n else []
            if _STAMP_SHELL is not None:  # LOOKUP_STAMPS: what this save's windows are priced at (reads only)
                _stamp(
                    "savepx", rid=str(req.req_id), k=k, handoff=t, first=first, n=n, win=size, miss=missing,
                    leased=str(req.req_id) in self._leases, dl=deadline,
                )
        lease = {"deadline": deadline, "present": present}
        self._stage.queue(
            stage_stream.Copy(
                k, kind, req, t, steps, n, producer=kind == "save", extra=lease
            )
        )

    def _presence_of(self, k: int, req, first: int, end: int, keys: list[str], size: int) -> dict:
        """`SAVE_PRESENCE`: what a save's windows are decided over (`_save_step`)."""
        from atom.kv_transfer.offload.mooncake_store.keys import chunk_group_ids

        groups = chunk_group_ids(self._namespace, req.chunk_hashes, first, end) if end > first else []
        draft = self._draft_save_keys(k, req, first, end) if self._draft_keyed is not None else []
        return {"keys": keys, "groups": groups, "win": size, "w": 0, "draft": draft,
                "put": [], "pgroups": [], "leases": [], "kern": 0, "found": 0}

    def _save_step(self, copy, i: int, t: float) -> None:
        """`SAVE_PRESENCE`: save window ``w`` of `copy` (step `i`), decided at its start `t` as ATOM's worker runs it
        (`_save_segments`, `_held_runs`): its exists (the entry's per-window floor, or `SAVE_PERKERNEL`'s
        ``lookup_win``), then for each run the Store does not hold, highest first, a pack kernel (its host enqueue
        ``enq_seg`` first) and the run's put; a window held whole is its exists only. The keys found are leased at
        `t` (sent with the put), the rest put. The draft objects are asked with the first window (ATOM saves them
        first) and their seconds stay the entry's fixed term."""
        px = copy.extra["pres"]
        k, w = copy.rank, px["w"]
        px["w"] = w + 1
        size, n = px["win"], copy.chunks
        hi = n - w * size
        lo = max(0, hi - size)
        keys, groups = px["keys"][lo:hi], px["groups"][lo:hi]
        held = self._shadow.held(keys, t)
        found = [key for key, h in zip(keys, held) if h]
        if w == 0 and px["draft"]:
            dheld = self._shadow.held(px["draft"], t)
            found += [key for key, h in zip(px["draft"], dheld) if h]
            for key, h in zip(px["draft"], dheld):
                if not h:
                    px["put"].append(key)
                    px["pgroups"].append(key)  # a draft object is its own group
        if found:
            px["leases"].append((t, found))
        runs, top = [], len(keys)
        while top > 0:  # maximal runs alike, the highest first
            state, low = held[top - 1], top - 1
            while low > 0 and held[low - 1] == state:
                low -= 1
            if not state:
                runs.append((low, top))
            top = low
        for low, top in runs:
            px["put"] += keys[low:top]
            px["pgroups"] += groups[low:top]
        fixed, per_window, per_segment, per_chunk = self._stage_terms["save"][k]
        pk = self._pk
        look = pk["lookup_win"][k] if pk is not None else per_window
        enq = pk["enq_seg"][k] if pk is not None else 0.0
        put = pk["put_chunk"][k] if pk is not None else per_chunk
        if runs:
            steps = [((look if j == 0 else 0.0) + enq, per_segment, put * (top - low)) for j, (low, top) in enumerate(runs)]
        else:
            steps = [(look, None, 0.0)]
        if hi - size <= 0:  # the last window: the fixed term ends the save
            pre, kernel, post = steps[-1]
            steps[-1] = (pre, kernel, post + fixed)
        copy.steps[i : i + 1] = steps
        px["kern"] += len(runs)
        px["found"] += sum(held)
        self.counts["presence_windows"] += 1
        self.counts["presence_found"] += sum(held)
        self.counts["presence_runs"] += len(runs)

    def _shadow_check(self) -> None:
        """`SAVE_PRESENCE`: each lookup reply's present keys against the shadow's exists at its end, once run."""
        checks, keep = self._shadow_checks, []
        for end, got, present in checks:
            if end <= self._shadow.now:
                self.counts["presence_mismatch_keys"] += len(set(got) ^ set(present))
            else:
                keep.append((end, got, present))
        self._shadow_checks = keep

    def _stage_run_due(self) -> None:
        """Take the later stages' notes: their forwards join their timelines,
        their hand-offs queue their ranks' copies; decide every step due a
        note's margin ago; finish each copy ended, in end order."""
        if self.__dict__.get("_shadow") is not None:
            # SAVE_PRESENCE: every reply in before any window it may change is decided.
            self._take()
        now = self._rt.read_clock()
        path = getattr(self, "_pp_path", None)  # COMPASS_STORE_PP_REPORT=1
        if path is not None:
            for t, requests, seq in stage_stream.drain_sent():
                path.sent(t, requests, seq)
        for note in stage_stream.drain():
            if not 0 < note.pp_rank < len(self._timelines):
                raise ValueError(
                    f"a note from pipeline stage {note.pp_rank}, of {len(self._timelines)}"
                )
            timeline = self._timelines[note.pp_rank]
            if getattr(self, "_get_nic", None) is not None:  # COMPASS_STORE_GET_NIC
                StoreShell._take_pd(self, note)
            if note.window is not None:
                if "late_notes" in self.counts:
                    self._note_late(note.window)
                timeline.add(*note.window)
                if path is not None:
                    path.forward(note.pp_rank, note.window[0], note.window[1])
            if note.seq is not None and path is not None:
                path.take(note.pp_rank, note.t, note.seq)
            if note.seq is not None:
                held = self._stage_pending.get(note.seq, {})
                for k, kind, req in held.pop(note.pp_rank, ()):
                    self._stage_queue(k, kind, req, note.t)
                if not held:
                    self._stage_pending.pop(note.seq, None)
        self._stage.advance(now - stage_stream.NOTE_MARGIN_S)
        StoreShell._decide_and_forget(self, now)
        for copy in self._stage.done():
            self._stage_finish(copy)

    def _decide_and_forget(self, now: float) -> None:
        """What a look at `now` keeps of the stage stream past its copies: where
        it decided steps up to, for a late note's count, and the histories no
        later step reads."""
        if "late_notes" in self.counts:
            self._decided = now - stage_stream.NOTE_MARGIN_S
        for timeline in self.__dict__.get("_timelines", ()):
            timeline.forget_before(now - 600.0)
        if getattr(self, "_get_nic", None) is not None:  # COMPASS_STORE_GET_NIC: a minute back is plenty
            for w in self._pd_done:
                w.forget_before(now - 60.0)
            for gets, puts in self._win:
                gets.forget_before(now - 60.0)
                puts.forget_before(now - 60.0)
            if getattr(self, "_nic_queue", None) is not None:
                for pair in self._line:
                    for line in pair:
                        line.forget_before(now - 60.0)

    def _stage_finish(self, copy) -> None:
        """Run `copy` as its rank's worker runs it at its end: a save's put
        goes to LP mooncake_store now, with its start and end; a load reads
        its reply's answer, refused by name when it started past its lease."""
        from atom.kv_transfer.offload.mooncake_store.keys import (
            chunk_group_ids,
            chunk_keys,
        )

        k, req, rank = copy.rank, copy.req, self._ranks[copy.rank]
        # Rank 0's copy at INFO, as `Lanes` logs its copies; every other rank's
        # at DEBUG, formatted and written only when DEBUG is on.
        logger.log(
            logging.INFO if k == 0 else logging.DEBUG,
            "compass: %s %s of %s, %d chunks: queued at %r, from %r to %r, %r s "
            "on the stream, rank %d",
            ENTRY,
            copy.kind,
            req.req_id,
            copy.chunks,
            copy.handoff,
            copy.start,
            copy.end,
            copy.waited,
            k,
        )
        first, end = self._chunks(copy.kind, req)
        extra = getattr(copy, "extra", None)
        px = extra.get("pres") if copy.kind == "save" and isinstance(extra, dict) else None
        if px is not None:  # SAVE_PRESENCE
            if end > first:
                payload = ("save", px["put"], px["pgroups"], copy.start, copy.end, px["leases"])
                arrival = self._send(self._xfer, payload)
                shadow = self._shadow
                shadow.saved(px["put"], px["pgroups"], copy.start, copy.end, px["leases"], arrival)
                self.counts["saves"] += k == 0
                self.counts["presence_late_events"] = shadow.late
                self.counts["presence_refused"] = shadow.refused
                self._shadow_check()
                if _STAMP_SHELL is not None:
                    _stamp("savepres", rid=str(req.req_id), k=k, start=copy.start, end=copy.end, n=copy.chunks,
                           put=len(px["put"]), found=px["found"], kern=px["kern"], leases=len(px["leases"]))
            rank._guard("save", rank._do_save_req, req)
            return
        if copy.kind == "save":
            if end > first:
                hashes = req.chunk_hashes
                keys = chunk_keys(self._namespace, k, self._world, hashes, first, end)
                groups = chunk_group_ids(self._namespace, hashes, first, end)
                if getattr(self, "_draft_keyed", None) is not None:
                    # A draft object is in no group: its own key is its group.
                    draft = self._draft_save_keys(k, req, first, end)
                    keys, groups = keys + draft, groups + draft
                self._send(self._xfer, ("put", keys, groups, copy.start, copy.end))
                self.counts["saves"] += k == 0
            rank._guard("save", rank._do_save_req, req)
            return
        lease = copy.extra
        present = lease["present"]
        if copy.start > lease["deadline"]:
            if self.__dict__.get("_past_get"):
                present = self._past_lease_get(req, k, copy.start, lease)
            else:
                self._past_lease(req, k, copy.start, lease["deadline"])
        if k == 0 and end > first:
            keys = chunk_keys(self._namespace, k, self._world, req.chunk_hashes, first, end)
            self.counts["loads"] += 1
            self.counts["foreign_loads"] += any(
                lease["present"].get(key, self._me) != self._me for key in keys
            )
        if getattr(self, "_pp_path", None) is not None and k // self._per_stage:
            self._pp_end[(str(req.req_id), k)] = copy.end
        self._client.answer = present
        try:
            rank._guard("load", rank._do_load_req, req)
        finally:
            self._client.answer = {}

    def _pp_report(self, outs: list) -> list:
        """``COMPASS_STORE_PP_REPORT=1``: hold each later stage's rank's
        finished or failed load from `outs` (the ranks' reports) until its
        stage's poll has reported it (`stage_stream.ReportPath.report_at`)."""
        from atom.kv_transfer.disaggregation.types import req_id_of

        now = self._rt.read_clock()
        for k, out in enumerate(outs):
            if not k // self._per_stage:
                continue
            for name in ("finished_loading", "failed_loading"):
                got = getattr(out, name)
                for done in list(got):
                    end = self._pp_end.pop((req_id_of(done), k), None)
                    if end is None:
                        continue
                    got.discard(done)
                    self._pp_hold.append((k, k // self._per_stage, name, done, end))
                    self.counts["pp_report_held"] += 1
        keep = []
        for item in self._pp_hold:
            k, stage, name, done, end = item
            polls = getattr(self, "_pp_polls", 1)
            if polls == 1:
                at = self._pp_path.report_at(stage, end, now)
            else:  # COMPASS_STORE_PP_REPORT_PIPE=1
                at = self._pp_path.report_at(stage, end, now, polls=polls)
            if at is None and now - end > stage_stream.REPORT_GIVEUP_S:
                at = now
                self.counts["pp_report_forced"] += 1
            if at is not None and at <= now:
                getattr(outs[k], name).add(done)
            else:
                keep.append(item)
        self._pp_hold = keep
        return outs

    def _pp_head_lag(self, outs: list) -> list:
        """``COMPASS_STORE_PP_REPORT_PIPE=1``: the head stage's ranks' finished
        and failed loads reach the report one call after their ranks gave them
        (ATOM's pipelined ``call_func_with_aggregation`` on the head's own
        workers); their loads of the previous call join this one."""
        for k, out in enumerate(outs):
            if k // self._per_stage:
                continue
            prev = self._pp_lag0.pop(k, (set(), set()))
            got = (set(out.finished_loading), set(out.failed_loading))
            if got[0] or got[1]:
                self._pp_lag0[k] = got
                self.counts["pp_pipe_head_lagged"] += len(got[0]) + len(got[1])
            out.finished_loading, out.failed_loading = prev
        return outs

    def _chunks(self, kind: str, req) -> tuple[int, int]:
        """The chunks ``[first, end)`` ATOM's worker copies for `req`."""
        from atom.kv_transfer.offload.mooncake_store.keys import DIGEST_BYTES

        if kind == "save":
            end = len(req.chunk_hashes or b"") // DIGEST_BYTES
            return min(req.save_spec.skip_leading_tokens // self.chunk, end), end
        spec = req.load_spec
        hbm, lmc = spec.hbm_cached_tokens, spec.lmcache_cached_tokens
        if lmc <= hbm or hbm % self.chunk:
            return 0, 0
        end = lmc if spec.transfer_end_tokens is None else spec.transfer_end_tokens
        return hbm // self.chunk, end // self.chunk

    def _queue(self, k: int, kind: str, req) -> None:
        """Queue rank `k`'s copy of `req` on its lanes; send a save's put."""
        from atom.kv_transfer.offload.mooncake_store.keys import (
            chunk_group_ids,
            chunk_keys,
        )

        first, end = self._chunks(kind, req)
        lease = None
        if kind == "load":
            # The request's last reply, as the load's get reads it.
            deadline, present = self._leases.get(str(req.req_id), (-math.inf, {}))
            lease = {"deadline": deadline, "present": present}
        start, stop = self._lanes.queue(k, kind, req, end - first, lease)
        if lease is not None:
            lease["start"] = start
        if kind == "save" and end > first:
            hashes = req.chunk_hashes
            keys = chunk_keys(self._namespace, k, self._world, hashes, first, end)
            groups = chunk_group_ids(self._namespace, hashes, first, end)
            if getattr(self, "_draft_keyed", None) is not None:
                draft = self._draft_save_keys(k, req, first, end)
                keys, groups = keys + draft, groups + draft
            self._send(self._xfer, ("put", keys, groups, start, stop))
            self.counts["saves"] += k == 0

    def _run_due(self) -> None:
        """Run each copy whose priced end the clock has reached, as its rank's
        worker runs it, in end order: a load over its last reply's answer."""
        from atom.kv_transfer.offload.mooncake_store.keys import chunk_keys

        if self._stage is not None:
            self._stage_run_due()
            return
        for k, kind, req, lease in self._lanes.due():
            rank = self._ranks[k]
            if kind == "save":
                rank._guard(kind, rank._do_save_req, req)
                continue
            present = answer = lease["present"]
            first, end = self._chunks(kind, req)
            if lease["start"] > lease["deadline"]:
                if self.__dict__.get("_past_get"):
                    answer = self._past_lease_get(req, k, lease["start"], lease)
                else:
                    self._past_lease(req, k, lease["start"], lease["deadline"])
            if k == 0 and end > first:
                keys = chunk_keys(
                    self._namespace, k, self._world, req.chunk_hashes, first, end
                )
                self.counts["loads"] += 1
                self.counts["foreign_loads"] += any(
                    present.get(key, self._me) != self._me for key in keys
                )
            self._client.answer = answer
            try:
                rank._guard(kind, rank._do_load_req, req)
            finally:
                self._client.answer = {}

    # -- COMPASS_STORE_PAST_LEASE_GET=1 ---------------------------------------

    def _load_keys(self, k: int, req) -> list[str]:
        """Every key rank `k`'s load of `req` may get: its chunks' and its draft
        objects', as ATOM's ``_do_load_req`` asks them window by window."""
        rank = self._ranks[k]
        first, end = self._chunks("load", req)
        if end <= first:
            return []
        keys = rank._window_keys(req, range(first, end))
        drafts = rank._draft_chunks_of(req, first, end)
        return keys + (rank._draft_keys(req, drafts) if len(drafts) else [])

    def _ask_get(self, k: int, req, lease: dict) -> None:
        """Send rank `k`'s get of `req` to the master now (the shell's clock),
        its future and keys kept on the copy's `lease`."""
        keys = self._load_keys(k, req)
        future, rt = _Reply(self), self._rt
        lease["get"], lease["get_keys"], lease["asked_at"] = future, keys, rt.read_clock()
        if not keys or not rt.in_run:
            # Nothing to get (ATOM's load returns before any get) or no clock
            # to ask on: an empty answer.
            future.set_result({})
            return
        with self._lock:
            rid = next(self._ids)
            self._calls[rid] = ("get", None, (req, k), future, keys)
        self._send_lookup(("get", rid, keys))

    def _stage_started(self, copy) -> None:
        """`StreamCopies.on_start`: a load a worker takes past its reply's
        lease asks the master for its keys now, as its first window's get
        would at this start (a poll after it, at most)."""
        lease = copy.extra
        if copy.kind == "load" and lease is not None and copy.start > lease["deadline"]:
            self._ask_get(copy.rank, copy.req, lease)

    def _past_lease_get(self, req, k: int, start: float, lease: dict) -> dict:
        """The master's answer to rank `k`'s get of `req`, its copy started at
        `start` past its reply's lease: asked now if its start did not ask it,
        waited for if it has not come (an idle point, as a renewal's). Counted
        and noted on the runtime (`PAST_LEASE_GETS`), not refused."""
        if "get" not in lease:
            self._ask_get(k, req, lease)
        present = lease["get"].result()
        keys = lease["get_keys"]
        missing = sum(1 for key in keys if key not in present)
        self.counts["past_lease_loads"] += 1
        self.counts["past_lease_gets"] = self.counts.get("past_lease_gets", 0) + 1
        self.counts["past_lease_gets_failed"] = self.counts.get(
            "past_lease_gets_failed", 0
        ) + bool(missing)
        deadline = lease["deadline"]
        note = {
            "req": str(req.req_id),
            "rank": k,
            "start": start,
            "deadline": deadline,
            "late_s": start - deadline,
            "asked_at": lease["asked_at"],
            "keys": len(keys),
            "missing": missing,
            "served": not missing,
        }
        rt = self._rt
        notes = getattr(rt, PAST_LEASE_GETS, None)
        if notes is None:
            notes = []
            setattr(rt, PAST_LEASE_GETS, notes)
        notes.append(note)
        logger.info(
            "compass: mooncake_store past-lease get: %s: rank %d's load of %s starts "
            "at %r, %.6f s past its lease to %r; asked the master at %r: %d of %d "
            "keys missing, %s",
            self._me,
            k,
            req.req_id,
            start,
            start - deadline,
            deadline,
            lease["asked_at"],
            missing,
            len(keys),
            "served" if not missing else "its get fails (OBJECT_NOT_FOUND)",
        )
        return present

    def _past_lease(self, req, k: int, start: float, deadline: float) -> None:
        """Refuse, by name, a load whose lane starts after its lease ran out:
        whether the master still held the objects is what its get would ask."""
        from atom.compass.kv.mooncake_store_server import MooncakeStoreRefusal

        self.counts["past_lease_loads"] += 1
        why = (
            f"{self._me}: rank {k}'s load of {req.req_id} starts at {start!r}, "
            f"past its lease to {deadline!r}"
        )
        logger.warning("compass: %s: %s", PAST_LEASE, why)
        self._rt.refusals.append(PAST_LEASE)
        if self._abort:
            raise MooncakeStoreRefusal(f"{PAST_LEASE}: {why}")

    # -- the connector contract ----------------------------------------------

    def build_connector_meta(self):
        """ATOM's metadata, each rank's share of it queued as its worker takes
        it, each load and save on its lanes."""
        if self.__dict__.get("_inert"):
            from atom.kv_transfer.disaggregation.types import ConnectorMetadata

            return ConnectorMetadata()
        meta = self._inner.build_connector_meta()
        self._run_due()
        if self._stage is not None:
            self._stage_meta(meta)
            return meta
        for k, rank in enumerate(self._ranks):
            for req in meta.requests:
                if req.load_spec is not None and rank._do_load:
                    self._queue(k, "load", req)
                if req.save_spec is not None and rank._do_save:
                    self._queue(k, "save", req)
        return meta

    def process_completions(self, output):
        """Run the copies due; report what the ranks gave at the previous
        call, then let ATOM's scheduler half read it."""
        if self.__dict__.get("_inert"):
            return output
        self._flush()
        self._run_due()
        outs = [rank.get_finished() for rank in self._ranks]
        if getattr(self, "_pp_path", None) is not None:
            outs = self._pp_report(outs)
        pipe = getattr(self, "_pp_polls", 1) > 1  # COMPASS_STORE_PP_REPORT_PIPE=1
        if pipe:
            outs = self._pp_head_lag(outs)
        # With no rank reporting, no pending key reaches every rank: aggregating
        # would rescan them all for nothing.
        held = self._tp.aggregate(outs) if any(not o.is_empty() for o in outs) else None
        loads = None
        if pipe and held is not None:
            # every rank's lag is already in: the loads this call completes go now
            loads = (set(held.finished_loading), set(held.failed_loading))
            held.finished_loading, held.failed_loading = set(), set()
        held, self._held = self._held, held
        for field in dataclasses.fields(held) if held is not None else ():
            value = getattr(held, field.name)
            if isinstance(value, set):
                getattr(output, field.name).update(value)
        if loads is not None:
            output.finished_loading.update(loads[0])
            output.failed_loading.update(loads[1])
        return self._inner.process_completions(output)

    def has_pending_work(self) -> bool:
        if self.__dict__.get("_inert"):
            return False
        self._flush()
        held = self._held is not None and not self._held.is_empty()
        pending = bool(self._lanes) or held or bool(self._offered)
        if self._stage is not None:
            pending = pending or bool(self._stage) or bool(self._stage_pending)
        if getattr(self, "_pp_path", None) is not None:
            pending = pending or bool(self._pp_hold)
            if getattr(self, "_pp_polls", 1) > 1:  # COMPASS_STORE_PP_REPORT_PIPE=1
                pending = pending or any(a or b for a, b in self._pp_lag0.values())
        return pending or self._inner.has_pending_work()

    def quiet_until(self, now: float) -> float:
        """When a KV poll may first find anything to do here, were no message to
        come (`LPRuntime.quiet`): a copy's next step on the stage stream, which a
        poll decides a note's margin later, so a poll early at most. ``now``
        while an offer, a report held, lagging or unreplied, or an ended copy
        waits, and with the stage stream off. It calls nothing of ATOM's."""
        if self.__dict__.get("_inert"):
            return math.inf
        stage, held = self._stage, self._held
        if (
            self._offered
            or (held is not None and not held.is_empty())
            or self.__dict__.get("_unreplied")
            or self.__dict__.get("_pp_hold")
            or any(a or b for a, b in self.__dict__.get("_pp_lag0", {}).values())
            or stage is None
            or stage._done
        ):
            return now
        return stage._events[0][0] if stage._events else math.inf

    def dry_sig(self) -> tuple:
        """`COMPASS_DRY_POLL_CHECK` (`run.skip_dry_polls`): what an idle KV poll
        would change here were it to find work: its offers, reports held and
        stage-stream events and ended copies (not `_decided`, which a passed
        poll keeps by `skipped`)."""
        stage, held = self.__dict__.get("_stage"), self.__dict__.get("_held")
        return (
            len(self.__dict__.get("_offered") or ()),
            # a report held, as every reader of `_held` takes it: an empty one is no report (`process_completions`
            # merges only its sets, all empty; `has_pending_work` and `quiet_until` read `not is_empty()`), and
            # a passed pass leaves None for it (`replay`)
            held is not None and not held.is_empty(),
            None if stage is None else (len(stage._events), len(stage._done)),
            bool(self.__dict__.get("_pp_hold")),
        )

    def skipped(self, t: float) -> None:
        """A KV poll passed at `t`: where it would have decided steps up to,
        for a late note's count; it decided none."""
        if "late_notes" in self.__dict__.get("counts", ()):  # an inert shell has none
            self._decided = t - stage_stream.NOTE_MARGIN_S

    def replay(self, t: float) -> None:
        """A pipeline head's pass at `t` passed under `skip_head_polls`: what
        its KV poll's look at the stage stream would have written
        (`_decide_and_forget`), with no copy run and no rank reporting, so
        nothing held back."""
        if self.__dict__.get("_inert") or self.__dict__.get("_stage") is None:
            return  # a later stage's, or no stage stream: no poll is passed
        StoreShell._decide_and_forget(self, t)
        self._held = None

    def replay_meta(self, t: float) -> None:
        """Such a pass's metadata build (`build_connector_meta`), its Store work
        none: ATOM's Store half counts the build, and the shell looks again. The
        build's wall-clock time and log pacing are no simulation state."""
        if self.__dict__.get("_inert") or self.__dict__.get("_stage") is None:
            return
        self._inner._perf_bump("build_meta_n")
        StoreShell._decide_and_forget(self, t)

    def offload_statistics(self) -> dict:
        """ATOM's counters, rank 0's priced copies, and the shell's counts."""
        if self.__dict__.get("_inert"):
            return {}
        return {
            "connector": self._inner.get_statistics(),
            "copies": self._lanes.copies(),
            "store": dict(self.counts) | {"offers_late_max_s": self.offered_late_s},
        }

    def close(self) -> None:
        if self.__dict__.get("_inert"):
            return
        self._inner.close()
        for rank in self._ranks:
            rank.close()
        for sock in self._socks.values():
            sock.close(linger=0)
