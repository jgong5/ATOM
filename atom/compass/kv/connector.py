# SPDX-License-Identifier: MIT
"""A KV connector that moves no bytes and charges for the ones it would have.

Registered in the engine's connector factory under the name `compass`. It
stands in for Mooncake, the push backend: decode asks prefill to write a
prompt's KV into decode's blocks, and both learn when the write is done. Only
the scheduler half takes part, on the engine's step loop and the LP clock of
the `LPRuntime` installed in the engine's process:

- Decode, in `update_state_after_alloc`, queues the write request, and
  sends it on the ``kv_write_req`` channel (arrival ``a``) once the device
  has run the forward its engine dispatches next, the admission step's or,
  above DP width one, the group's dummy that follows an admission step with
  nothing to run (`device_done`); with no forward to follow, at its KV
  poll, once the last forward's device work is done. Mooncake's
  write-request thread synchronizes the device before it posts what was
  queued (`_post_queued_write_requests`), and the engine has launched the
  admission step's forward by then, so under deferred output the request
  leaves as the step after the admission step returns. Decode is ready at
  ``c + notify``, where the notify latency is that channel's lookahead.
- Prefill records a finished request's data-ready time ``r`` in
  `request_finished`, takes the write requests inline in `process_completions`
  and is done at ``c``. A write request for a request that has not
  finished (``r > a``) is refused: the router forwards to decode only after
  prefill has returned. A claimed request aborted before its write request
  is done at the abort.
- A decode request that finishes before its write request, aborted while it
  waited, sends prefill a notice on the same channel instead, as Mooncake's
  consumer does, and prefill's send is done at the notice's arrival.

Both report from `process_completions`, which the engine calls at every step
and every idle drain tick, one call after the first whose clock reached their
time: the engine's KV aggregation keeps one poll in flight, so a real poll
returns what the workers had seen at the previous one. ``c`` is when the
write completes on its rank pair's `Link`, which moves the pair's writes one
at a time, each its blocks and, as Mooncake moves a DeepSeek-V4 request's, its
state slot and then its staging row, priced by the `TransferModel` bound at
``kv_transfer_config[TRANSFER_KEY]``, or returned, as the connector is built, by
a callable bound there. Both ends feed it the same writes in the
same order, so write-done is not a message: both already know its time. The write
request travels over the zmq address at ``kv_transfer_config[WRITE_REQ_KEY]``,
which prefill binds and decode connects to.

Above DP width one, or above one deployment of a side, each decode and
prefill rank pair has its own channel and address, the configured port plus
the pair's index among the run's write-request channels. Decode sends to the
prefill deployment the relayed ``remote_engine_id`` names (`engine_id`), at
the rank its ``dp_rank`` names, and a prefill rank refuses a write request
for another rank.

Above prefill pipeline width one, the transfer model bound is a tuple, one
per prefill stage, each pricing that stage's layers on a `Link` of its own
per rank pair, and ``c`` is the latest stage's write-done. The write request
reaches the head stage only, which reports at ``c + 2 x notify``: decode is
ready at ``c + notify`` and sends Mooncake's release, which both ends time
as they time write-done. Stages above the head build an inert connector.

Under a link that states a NIC's bandwidth (`nic_bandwidth_bytes_per_s`,
opt-in; `SharedNic`), the writes into one decode rank share its NIC rather
than queue on their rank pair's `Link`: decode, which posts every write into
it, both P ranks' alike, times them on one `SharedNic` and learns a write's
write-done once it has advanced that NIC past it; prefill times its own writes
into that rank on one of its own, so it frees its blocks no later than decode
learns of the write, and earlier by what another prefill rank's writes into
the same NIC cost. One prefill stage only.

Under ``enable_chunked_transfer`` on the producer, a request the router sent
both sides at once (``chunked_transfer``, the transfer id shared) transfers as
Mooncake's chunked path does: decode admits it and sends its write request
(the 5-tuple's last field marks it chunked); prefill's `admission_ready`
holds the request until that write request is in, past
``chunked_admission_timeout_s`` aborting it; once allocated, its prefill
publishes the prompt's blocks at each forward's device end
(`forward_returned`, the scheduled batch's ``context_lens``), and a
`ChunkedSend` reads them onto the pair's link as they come
(`transfer.chunk_writes`). At the handoff, prefill's send is done at the last
write and the handoff, ``c``, and it sends decode a write-done notice on
``kv_write_done`` (prefill to decode, the address at
``kv_transfer_config[WRITE_DONE_KEY]``), arriving at ``c + notify``, when
decode is ready. Decode takes the handoff's first token as the prompt's last.

Above one prefill stage each stage writes its own layers, as each of
Mooncake's stage workers serves its own reads: the head relays each admitted
chunked request (its transfer id, the write request's arrival and the blocks
to write) in its connector metadata, which the scheduled batch carries to every
stage (`relayed`); a stage's `ChunkedSend` reads its forwards' publications onto
its own stage link and sends its own notice on its ``kv_write_done``. Decode is
ready once every stage's notice is in, and tells the head (a release on the
write-request channel), whose blocks are freed then, as Mooncake's head frees
the shared page table on the consumer's release. On a `Link`; a shared NIC is
refused.

Under a link that states a stage's serving (opt-in, `transfer.ServeModel`,
the run file's ``kv_serve``), a pipelined prefill's writes are timed where
they are served, as Mooncake's stage workers serve theirs: decode posts its
write request to every stage, each stage times its own layers' writes on its
own device's queue (`StageServe` on `DeviceQueue`, the windows its forwards
return, `served_forward`) and sends decode a write-done notice on
``kv_write_done`` once its last call is decided, and decode is ready once
every stage's is in, then releases the head's blocks as under a chunked
transfer. A later stage, which runs no step loop's poll, takes its write
requests and decides its writes at its forwards and at each pass of its idle
loop (`has_pending_work`), polling at the head's idle cadence.

Under ``COMPASS_KV_NOTICE_AT_DONE=1`` (opt-in, `NOTICE_AT_DONE`), a serving
stage takes its write requests and decides its writes' calls wherever its
clock owner waits -- in a forward's charge, in its PP receive, idle -- so
each write-done notice leaves at its transfer's end, as Mooncake's write
listener thread and send workers, which run through the stage's own loop,
take a request as it comes and notify as the last RDMA call ends: the
stage's LP clock stops at its next transfer's end were nothing new to come
(`transfer.first_done`, `LPRuntime.stop_fn`), and a TAR of it at most every
``serve_gather_s + call_c0_s``, less than any write takes, so a write
request that arrived inside a forward is taken before any of its writes can
end (an NER already returns at each release). Its calls are still decided
once, when asked, by what the stage knows then (`transfer.settle_serial`).

The worker half reports nothing. The engine still builds and polls it.
"""

from __future__ import annotations

import atexit
import collections
import dataclasses
import logging
import math
import os
import pickle
import weakref
from typing import ClassVar

from atom.compass.kv.handoff import SIMULATED_ENGINE_ID, transfer_params, whole_number
from atom.compass.kv.transfer import (
    ChunkedSend,
    DeviceQueue,
    Link,
    SharedNic,
    StageServe,
    TransferModel,
    chunk_writes,
    settle_shared,
    share_nic,
    pool_starts,
    SendWorkers,
    SerialServe,
    CALL_GAP,
    CALL_LAW,
    CALL_NIC_SHARE,
    CallLaw,
    Wire,
    call_gap_on,
    call_nic_share_on,
    settle_serial,
    first_done,
    CALL_NIC_PS,
    NicPS,
    PSLaw,
    call_nic_ps_on,
    settle_ps,
    GET_NIC,
    get_nic_on,
    project_ps,
    project_gil,
)
from atom.compass.kv.gil_token import (
    BY_TASKS,
    GIL_TOKEN,
    GilTokenLaw,
    GilTrace,
    Segments,
    by_tasks_on,
    gil_token_on,
    project_starts,
)
from atom.compass.kv.launch_heads import HEADS, LAW, HeadTrace, heads_on, load_term, rate_window, shift_s
from atom.compass.kv.write_tasks import WRITE_TASKS, Group, WriteTasks, write_tasks_on
from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.types import ConnectorMetadata

logger = logging.getLogger(__name__)

#: Where the harness binds the priced transfer model, or a callable that
#: returns it once the engine's runner has planned its pool.
TRANSFER_KEY = "compass_transfer"

#: The zmq address the write requests travel over.
WRITE_REQ_KEY = "compass_kv_write_req"

#: The zmq address a chunked transfer's write-done notices travel over, from
#: prefill to decode, which binds it.
WRITE_DONE_KEY = "compass_kv_write_done"

#: Mooncake's default for ``chunked_admission_timeout_s``.
CHUNKED_ADMISSION_TIMEOUT_S = 300.0

#: How far back a serving stage keeps its forwards before its earliest
#: undecided call: a write request is taken well within it of its arrival.
SERVE_HORIZON_S = 5.0


def engine_id(lp: str) -> str:
    """The engine id a producer that is engine LP `lp` gives: one label, with
    the deployment's index when it is one of several (``engine-P1``), on any
    of its pipeline stages (``engine-P1-pp0``)."""
    lp = lp.partition("-pp")[0]
    index = lp.removeprefix("engine-P") if lp.startswith("engine-P") else ""
    return f"{SIMULATED_ENGINE_ID}-p{index}" if index else SIMULATED_ENGINE_ID


def _later_stage(lp: str) -> bool:
    """Whether engine LP `lp` is a pipeline stage after the head."""
    stage = lp.partition("-pp")[2]
    return bool(stage) and stage != "0"


#: The consumers built in this process, each told of every forward its
#: engine's workers return (`forward_returned`).
_CONSUMERS: weakref.WeakSet[SimulatedKVConnectorScheduler] = weakref.WeakSet()
#: The chunked producers built in this process, each told of every forward and
#: the batch it ran.
_CHUNKED: weakref.WeakSet[SimulatedKVConnectorScheduler] = weakref.WeakSet()
#: The producer stages built in this process that serve their own writes (the
#: link's `ServeModel`), each told of every forward's launch and device run.
_SERVING: weakref.WeakSet[SimulatedKVConnectorScheduler] = weakref.WeakSet()
#: ``COMPASS_HOST_LAUNCH_PD=1`` (opt-in; the run switch of
#: `atom.compass.runner.overrides.LAUNCH_PD_ENV`, the same name, which this
#: module does not import): a serving stage logs each decided call's RDMA span
#: (`StageServe.log`), and the engine hands the spans in flight at a forward's
#: call to its runner (`pd_calls`), whose launch the host entry's
#: ``launch_pd`` prices.
HOST_LAUNCH_PD = "COMPASS_HOST_LAUNCH_PD"


def launch_pd_on() -> bool:
    """`HOST_LAUNCH_PD` set to anything but 0."""
    return os.environ.get(HOST_LAUNCH_PD, "0") not in ("", "0")


#: ``COMPASS_DEVICE_CONTEND_PD=1`` (opt-in; the run switch of
#: `atom.compass.runner.overrides.DEVICE_CONTEND_ENV`, the same name): the
#: serving stages log their calls and the engine hands the calls in flight to
#: each forward (`pd_calls`) as under `HOST_LAUNCH_PD`, and the step law's
#: ``contend_pd`` prices those in flight at its device start.
DEVICE_CONTEND_PD = "COMPASS_DEVICE_CONTEND_PD"


#: ``COMPASS_HOST_LAUNCH_PA=1`` (opt-in; the run switch of
#: `atom.compass.runner.overrides.LAUNCH_PA_ENV`, the same name): the serving
#: stages log their calls, and the engine hands each forward, besides
#: `pd_calls`, the calls of the write requests released to a stage and not yet
#: taken (`pd_calls_peek`), whose launch the host entry's ``launch_pa`` prices.
HOST_LAUNCH_PA = "COMPASS_HOST_LAUNCH_PA"


def launch_pa_on() -> bool:
    """`HOST_LAUNCH_PA` set to anything but 0."""
    return os.environ.get(HOST_LAUNCH_PA, "0") not in ("", "0")


#: ``COMPASS_HOST_LAUNCH_POOL=1`` (opt-in; the run switch of
#: `atom.compass.runner.overrides.LAUNCH_POOL_ENV`, the same name): the serving
#: stages keep the spans of their transfers decided and not yet ended, and the
#: engine hands each forward the P->D write tasks in service (`pd_tasks`), whose
#: launch the host entry's ``launch_pool`` prices up to the send pool
#: (`send_workers`).
HOST_LAUNCH_POOL = "COMPASS_HOST_LAUNCH_POOL"


def launch_pool_on() -> bool:
    """`HOST_LAUNCH_POOL` set to anything but 0."""
    return os.environ.get(HOST_LAUNCH_POOL, "0") not in ("", "0")


#: ``COMPASS_KV_SEND_POOL=1`` (opt-in; unset or 0, nothing changes; #3720
#: E5): ATOM's P/D producer serves its write requests on a pool of
#: `send_workers` threads (mooncake_connector: ThreadPoolExecutor(max_workers=
#: send_worker_count), each decode peer's write request one task), so a request
#: arriving at a full pool waits for a worker. Under the switch a serving stage
#: holds its write requests in one FIFO, every pair's, and starts a transfer
#: (`StageServe`) once its writes, one task a decode rank, fit under the pool
#: beside the tasks of the transfers started before it and not yet ended
#: (`transfer.pool_starts`); `pd_tasks` and a shared NIC count started ones
#: only. The pool is the deployment's own (`send_pool_cap`); nothing is fitted.
SEND_POOL = "COMPASS_KV_SEND_POOL"


def send_pool_on() -> bool:
    """`SEND_POOL` set to anything but 0."""
    return os.environ.get(SEND_POOL, "0") not in ("", "0")


#: ``COMPASS_KV_TAKE_ARRIVAL=1`` (opt-in, with `SEND_POOL`; unset or 0, nothing
#: changes; #3720 COMBO3): ATOM's producer receives every consumer's write
#: requests on one zmq ROUTER socket and submits each to its send pool as it
#: receives it (mooncake_connector ``_write_listener``), so the pool's FIFO
#: runs in arrival order across decode instances. A stage here reads the write
#: requests released so far pair by pair (`_write_requests`: one decode
#: instance's, then the next's), which with two decode instances puts the
#: first instance's ahead of the other's in the FIFO however they arrived.
#: Under the switch a stage takes them merged across pairs by arrival
#: (`arrival_merge`): each pair's order kept, ties to the earlier pair. With
#: one pair (one decode instance) nothing changes. Nothing is fitted.
TAKE_ARRIVAL = "COMPASS_KV_TAKE_ARRIVAL"


def take_arrival_on() -> bool:
    """`TAKE_ARRIVAL` set to anything but 0."""
    return os.environ.get(TAKE_ARRIVAL, "0") not in ("", "0")


def take_arrival_check(pool_cap, serve, producer: bool) -> bool:
    """`TAKE_ARRIVAL`: whether a stage takes its write requests in arrival
    order -- a serving producer stage under the switch; refused there without
    `SEND_POOL`, whose FIFO the order is for."""
    if not (take_arrival_on() and producer and serve is not None):
        return False
    if pool_cap is None:
        raise ValueError(f"{TAKE_ARRIVAL}=1 orders the send pool's FIFO: set {SEND_POOL}=1")
    return True


def arrival_merge(messages) -> list:
    """`TAKE_ARRIVAL`: the write-request messages `messages` (``(pair,
    said)``, pair by pair, each pair's in the order it sent them; ``said[2]``
    the arrival) merged across pairs by arrival: each pair's order kept, the
    pairs interleaved by their next message's arrival, ties to the earlier
    pair. With one pair, `messages` as they are."""
    import heapq

    groups: dict = {}
    for m in messages:
        groups.setdefault(m[0], []).append(m)
    return list(heapq.merge(*groups.values(), key=lambda m: m[1][2]))


def send_pool_cap(kv_config: dict, serve, producer: bool) -> int | None:
    """`SEND_POOL`: a serving producer stage's send pool (`send_workers`), None
    with the switch unset, on decode, or without a stage's serving; refused
    when one transfer's writes could never fit in it."""
    if not (send_pool_on() and producer and serve is not None):
        return None
    cap = send_workers(kv_config)
    if serve.writes > cap:
        raise ValueError(
            f"{SEND_POOL}=1: a transfer's {serve.writes} writes never fit a send "
            f"pool of {cap} workers"
        )
    return cap


#: ``COMPASS_KV_SERIAL_SLOTS=1`` (opt-in, with `SEND_POOL` and the Store's
#: complete view ``COMPASS_STORE_LAUNCHED_QUEUE=1``; unset or 0, nothing
#: changes; #3720 E6): ATOM's send worker gathers each staging slot on its own
#: stream and synchronizes it (mooncake_connector ``_write_staging_slot``:
#: ``gather_units`` under ``torch.cuda.stream(stream)``, ``stream.synchronize()``).
#: ROCm clr maps streams of one priority onto 4 hardware queues
#: (GPU_MAX_HW_QUEUES), the least-referenced in allocation order once 4 exist,
#: and PyTorch hands out its 32-stream pool round robin, each worker taking one
#: at its first transfer: the workers whose stream lands on the compute
#: stream's queue gather behind every kernel queued there. On #3720's CAL
#: calseg5 stage 3 those were workers {0, 6, 10, 14} (`SERIAL_WORKERS`: mean
#: slot sync 529-637 ms a write vs 5-9 ms on the other twelve; E6W_TEST,
#: permutation p < 1e-4). Under the switch a serving stage runs its send pool's
#: threads as CPython does (`transfer.SendWorkers`: created on demand, idle
#: ones FIFO with the drain's tail rotation), E5's FIFO hands each write of a
#: starting transfer to one, a staging slot of a worker in `SERIAL_WORKERS`
#: waits the device work queued ahead of its ask on the stage's complete-view
#: timeline (`stage_stream.StageTimeline.launched`, every stage, the last
#: included) and any other's none (`transfer.SerialServe`, in place of the
#: link's ``serve_device_wait`` share on `DeviceQueue`), the pool and
#: `pd_tasks` count each write until its own end, and a stage decides its
#: writes also at each forward's price, up to the forward's return (no forward
#: of the stage launches before it), so a write-done notice leaves at its
#: transfer's end, as ATOM's worker sends it (``_notify_transfer_result``)
#: right after the last RDMA call. Nothing is fitted.
SERIAL_SLOTS = "COMPASS_KV_SERIAL_SLOTS"
#: `SERIAL_SLOTS`: the send workers (creation order) whose staging stream
#: shares the compute stream's hardware queue (#3720 E6, frozen on calseg5).
SERIAL_WORKERS = frozenset({0, 6, 10, 14})


def serial_slots_on() -> bool:
    """`SERIAL_SLOTS` set to anything but 0."""
    return os.environ.get(SERIAL_SLOTS, "0") not in ("", "0")


def serial_slots_check(pool_cap, serve, producer: bool) -> bool:
    """`SERIAL_SLOTS`: whether a stage runs it -- a serving producer stage under
    the switch; refused there without `SEND_POOL` or the Store's complete view
    (``COMPASS_STORE_LAUNCHED_QUEUE=1``), and beside a shared NIC or the
    switches that read undecided calls (`pd_calls_on`), which cannot see a
    write's worker."""
    if not (serial_slots_on() and producer and serve is not None):
        return False
    from atom.compass.kv import stage_stream

    if pool_cap is None:
        raise ValueError(f"{SERIAL_SLOTS}=1 hands writes to the send pool's workers: set {SEND_POOL}=1")
    if not stage_stream.launched_queue():
        raise ValueError(
            f"{SERIAL_SLOTS}=1 waits the complete view of a stage's queue: set "
            f"{stage_stream.LAUNCHED_ENV}=1"
        )
    if share_nic() or pd_calls_on():
        raise ValueError(
            f"{SERIAL_SLOTS}=1 is refused beside COMPASS_KV_SERVE_SHARE_NIC, "
            f"{HOST_LAUNCH_PD}, {HOST_LAUNCH_PA} and {DEVICE_CONTEND_PD}"
        )
    return True


def call_law_check(serial: bool, serve, producer: bool):
    """`transfer.CALL_GAP` / `transfer.CALL_NIC_SHARE` (#3720 COMBO2): a serving
    producer stage's call law (`transfer.CallLaw`, from the file
    `transfer.CALL_LAW` names), None with both unset, on decode or without a
    stage's serving; refused without `SERIAL_SLOTS` running on the stage (its
    send workers' writes are what they price) or without the law file."""
    if not (call_gap_on() or call_nic_share_on()):
        return None
    if not (producer and serve is not None):
        return None
    if not serial:
        raise ValueError(f"{CALL_GAP} / {CALL_NIC_SHARE} price the calls of the send workers of {SERIAL_SLOTS}=1: set it")
    path = os.environ.get(CALL_LAW, "")
    if not path:
        raise ValueError(f"{CALL_GAP} / {CALL_NIC_SHARE} read their law from a file: set {CALL_LAW}")
    return CallLaw.load(path)


#: ``COMPASS_KV_CALL_NIC_STORE=1`` (opt-in, under `transfer.CALL_NIC_PS` and
#: ``COMPASS_STORE_STAGE_STREAM=1``; unset or 0, nothing changes; #3720 L6): each
#: rank's Store get / put windows, as the Store's head decides them on its stage
#: streams, join the fair-share fluid of the serving stage on the rank's NIC
#: (`transfer.NicPS.gets` / ``puts``, weighed by the law's ``call_ps_get_weight`` /
#: ``call_ps_put_weight``): the head's own stage at once, a later stage's with the
#: next Store metadata (`stage_stream.windows_out`), at most a head step late, as
#: the real stage worker learns at the hand-off. A window learned after the fluid
#: ran past its start counts from then on.
CALL_NIC_STORE = "COMPASS_KV_CALL_NIC_STORE"


def call_nic_store_on() -> bool:
    """`CALL_NIC_STORE` set to anything but 0."""
    return os.environ.get(CALL_NIC_STORE, "0") not in ("", "0")


def add_store_windows(items) -> None:
    """`CALL_NIC_STORE`: Store windows ``(kind, start, end)`` of the rank on this
    process's serving stages' NIC, onto their fluids."""
    for stage in list(_SERVING):
        nic = getattr(stage, "_nic", None)
        if nic is not None:
            for kind, start, end in items:
                if getattr(stage, "_notice", False):  # NOTICE_AT_DONE: the projections read the fluid
                    _input_seen(stage, -math.inf)
                if nic.played is not None:  # `send_card`: a piece of a copy, played back in full
                    span = nic.played.place(kind, start, end, nic.tl)
                    if span is not None:
                        (nic.gets if kind == "get" else nic.puts).add(*span)
                        if os.environ.get("COMPASS_NIC_WINDOW_LOG", "0") not in ("", "0"):
                            logger.info("compass: card copy, stage %d: %s %r to %r, learned at %r, played from %r to %r",
                                        stage._stage, kind, start, end, stage._rt.read_clock(), *span)
                    continue
                (nic.gets if kind == "get" else nic.puts).add(start, end)


def pd_state():
    """`transfer.GET_NIC`: this process's serving stage's calls ended on the wire
    (a `transfer.Wire`) and on it now, ``(post, end were nothing new to come)``;
    None without one."""
    for stage in list(_SERVING):
        nic = getattr(stage, "_nic", None)
        if nic is not None and nic.done is not None:
            return nic.done, nic.live()
    return None


def _input_seen(stage, at: float) -> None:
    """`NOTICE_AT_DONE`: an input of `stage`'s projections changed at `at` -- the
    launch of a forward it priced, or ``-inf``: a write request started, a Store
    window joined, or the stage forgot what its fluid still reads. Its projected
    stop and its kept note (`KeptNote`) hold only while every ask whose wait they
    read precedes it (`transfer.Projection.holds`)."""
    stage._stop_new = min(stage._stop_new, at)
    kept = getattr(stage, "_note", None)
    if kept is not None:
        kept.new = min(kept.new, at)


class KeptNote:
    """`pd_note` under `NOTICE_AT_DONE`: a later stage's last projected note -- its
    time `t`, the `transfer.Projection` that gave it, the calls it told ahead less
    those the stage ended since (`ahead`), and the earliest input since that its
    projection read (`new`, `_input_seen`)."""

    __slots__ = ("ahead", "new", "proj", "t")

    def __init__(self, t: float, proj, ahead: tuple) -> None:
        self.t, self.proj, self.ahead, self.new = t, proj, ahead, math.inf


def pd_note(t: float):
    """`transfer.GET_NIC`: what a later stage tells the head with each note at `t`
    -- its calls ended since the last note, and those on the wire and those its
    writes in service go on to post by ``t + PD_CALLS_AHEAD_S``, were nothing new to
    come (`transfer.project_ps`; the head replaces them at the next note) -- or None.
    Under `NOTICE_AT_DONE`, a note at the last projected one's time while what that
    read holds (`transfer.Projection.holds`) tells its calls less those the stage
    ended since: its own passes since decided them as the projection did."""
    for stage in list(_SERVING):
        nic = getattr(stage, "_nic", None)
        if nic is not None and nic.done is not None:
            new, nic.done_new[:] = tuple(nic.done_new), []
            jobs = [job for job, *_ in stage._jobs if job.done is None]
            kept = getattr(stage, "_note", None)
            if not jobs:
                ahead = tuple(nic.live())
            elif kept is not None and kept.t == t and kept.proj.holds(t, kept.new, False):
                ahead = kept.ahead = kept.ahead[len(new):]
                if getattr(stage, "_stop_check", False):  # STOP_CHECK: the kept note projected again all the same
                    _note_check(stage, t, jobs, nic, kept, ahead)
            else:
                seen: list = []
                ahead = tuple(project_ps(jobs, t + PD_CALLS_AHEAD_S, stage._call_law, stage._call_gap, stage._wspans,
                                         stage._pool_cap, nic, seen=seen))
                if getattr(stage, "_notice", False):
                    stage._note = KeptNote(t, seen[0], ahead)
                    if getattr(stage, "_stop_check", False):
                        stage._note_counts[1] += 1
            return new, ahead
    return None


def _note_check(stage, t: float, jobs, nic, kept, ahead: tuple) -> None:
    """`STOP_CHECK`: a note `pd_note` told from its `KeptNote` must be the one a projection now gives (`transfer.
    project_ps` on copies, which leaves the stage as it was); counted, and told as the kept stops are."""
    again = tuple(project_ps(jobs, t + PD_CALLS_AHEAD_S, stage._call_law, stage._call_gap, stage._wspans,
                             stage._pool_cap, nic))
    if again != ahead:
        raise RuntimeError(
            f"{STOP_CHECK}: stage {stage._stage} kept the note {ahead!r} at {t!r}, projected again {again!r} "
            f"({kept.proj!r}, earliest new input {kept.new!r})"
        )
    stage._note_counts[0] += 1
    n = stage._note_counts[0]
    if n in (1, 10, 100) or n % 1000 == 0:
        stage._stop_check_told(f"at {t!r} simulated s")


def ps_law_check(law, serve, producer: bool):
    """`transfer.CALL_NIC_PS` (#3720 L6): a serving producer stage's fair-share NIC
    law (`transfer.PSLaw`, from the file `transfer.CALL_LAW` names), None unset, on
    decode or without a stage's serving; refused without the call gap
    (`transfer.CALL_GAP`, under `SERIAL_SLOTS`: the law prices its send workers'
    calls, the gap spaces them) or beside `transfer.CALL_NIC_SHARE`, the
    start-fixed price it replaces, and without `NOTICE_AT_DONE`, whose stops at a
    transfer's end decide the ends the fluid leaves undecided past a forward."""
    if not call_nic_ps_on():
        if get_nic_on() and producer and serve is not None:
            raise ValueError(f"{GET_NIC}=1 prices the gets on {CALL_NIC_PS}'s fluid: set it")
        if call_nic_store_on() and producer and serve is not None:
            raise ValueError(f"{CALL_NIC_STORE}=1 puts the Store's windows on {CALL_NIC_PS}'s fluid: set it")
        return None
    if not (producer and serve is not None):
        return None
    if law is None or not call_gap_on():
        raise ValueError(f"{CALL_NIC_PS} prices the calls {CALL_GAP}=1 gaps: set it (with {SERIAL_SLOTS}=1)")
    if call_nic_share_on():
        raise ValueError(f"{CALL_NIC_PS} replaces {CALL_NIC_SHARE}'s start-fixed price: unset it")
    if not notice_at_done_on():
        raise ValueError(
            f"{CALL_NIC_PS} decides a call's end once its fluid reaches it: set {NOTICE_AT_DONE}=1, so the stage "
            "stops there and the write-done leaves on time"
        )
    from atom.compass.kv import send_card

    if send_card.send_card_on():  # in the send card's place only: the Store's prices keep the law above
        return send_card.CardLaw.load(os.environ[send_card.SEND_CARD])
    return PSLaw.load(os.environ.get(CALL_LAW, ""))


#: ``COMPASS_KV_NOTICE_AT_DONE=1`` (opt-in, under `SERIAL_SLOTS` and the call
#: law; unset or 0, nothing changes; #3720 L5): a serving stage takes each
#: write request at its arrival and decides its calls wherever its clock owner
#: waits, so each write-done notice leaves at its transfer's end (the module's
#: docstring). On MiniMax-M3.1's CAL c120 (cal2, calseg3, calseg4) decode had
#: the last write-done 0.3 ms (p50; p90 0.9) after the last RDMA call, where
#: COMBO2's stages, taking and deciding only where their own loop stops, sent
#: it 51 ms late at p90.
NOTICE_AT_DONE = "COMPASS_KV_NOTICE_AT_DONE"

#: ``COMPASS_KV_STOP_CHECK=1`` (a check, off by default; under `NOTICE_AT_DONE` on the `CALL_NIC_PS` fluid): a stop the
#: stage keeps across a change of its state (`transfer.Projection.holds`) is projected again all the same, as every change
#: of state was before #5841, and must be the one kept; the run stops with an error where it is not.
STOP_CHECK = "COMPASS_KV_STOP_CHECK"


def notice_at_done_on() -> bool:
    """`NOTICE_AT_DONE` set to anything but 0."""
    return os.environ.get(NOTICE_AT_DONE, "0") not in ("", "0")


def notice_at_done_check(serial: bool, law, serve, producer: bool) -> bool:
    """`NOTICE_AT_DONE` on a serving producer stage; False unset, on decode or
    with no stage serving. Refused without `SERIAL_SLOTS` and the call law
    (`CALL_GAP` / `CALL_NIC_SHARE`), whose calls it decides."""
    if not notice_at_done_on() or not (producer and serve is not None):
        return False
    if not serial:
        raise ValueError(f"{NOTICE_AT_DONE}=1 decides the calls of {SERIAL_SLOTS}=1's send workers: set it")
    if law is None:
        raise ValueError(f"{NOTICE_AT_DONE}=1 decides the calls of the call law: set {CALL_GAP} or {CALL_NIC_SHARE}")
    return True


def notice_take_every(serve, law) -> float:
    """`NOTICE_AT_DONE`: how often at most a serving stage's TAR stops to
    take its write requests, ``serve_gather_s + call_c0_s``: a write's first
    call waits the gather (and its share of ``serve_gather_one_s``) and its
    bytes move after the call's fixed part, so no write ends that soon after
    its request arrived, and one taken by then is decided before its end."""
    return serve.gather_s + law.call_c0_s


def _hook_stops(stage) -> None:
    """`NOTICE_AT_DONE`: `stage`'s LP clock stops at its next transfer's end
    and inside a TAR at most every `notice_take_every`, where it takes and
    decides (`LPRuntime.stop_fn` / `on_stop` / `stop_every`); one serving
    stage a process."""
    rt = stage._rt
    if rt.stop_fn is not None:
        raise ValueError(f"{NOTICE_AT_DONE}=1: a second serving stage in one process")
    rt.stop_fn, rt.on_stop = stage._next_stop, stage._at_stop
    rt.stop_every = notice_take_every(stage._serve, stage._call_law)


#: `SERIAL_SLOTS`: set once this process's forwards reach its serving stages
#: at their price (`_hook_price`).
_PRICE_HOOKED: list = []


def _hook_price() -> None:
    """`SERIAL_SLOTS`: tell each serving stage of this process of every forward
    reply its engine charges, before the clock advances for it."""
    if _PRICE_HOOKED:
        return
    from atom.utils import clock

    inner = clock.charge

    def charge(reply):
        if getattr(reply, "device_window", None) is not None and getattr(reply, "predicted_s", None) is not None:
            for stage in list(_SERVING):
                if getattr(stage, "_serial", None) is not None:
                    stage.serial_priced(reply)
        return inner(reply)

    clock.charge = charge
    _PRICE_HOOKED.append(charge)


#: `launch_run.LAUNCH_RUN`: how this process's engine asks its worker to price its last forward again (`run._watch_forwards`).
RELAUNCH: list = [None]


def launch_run_check(stage):
    """`launch_run.LAUNCH_RUN`: a serving producer stage's law, None unset, on decode or without a stage's serving; refused
    without `HOST_LAUNCH_POOL`, whose launch it prices, and `NOTICE_AT_DONE`, whose stops take and decide the writes while
    the clock runs, and beside `launch_heads.HEADS` or `gil_token.GIL_TOKEN`, which price the helpers at the call."""
    from atom.compass.kv.launch_run import LAUNCH_RUN, LaunchRunLaw, launch_run_on

    if not (launch_run_on() and stage.is_producer and stage._serve is not None):
        return None
    if not launch_pool_on() or not notice_at_done_on():
        raise ValueError(f"{LAUNCH_RUN} prices {HOST_LAUNCH_POOL}=1's launch at {NOTICE_AT_DONE}=1's stops: set both")
    if heads_on() or gil_token_on():
        raise ValueError(f"{LAUNCH_RUN} and {HEADS}=1 or {GIL_TOKEN}=1 both price the helpers in the launch: set one")
    law = LaunchRunLaw.load(os.environ[LAUNCH_RUN], stage._stage, stage._pp_size)
    if law.hc is not None:  # `contention`: the send workers' own times too, in place of the helper-host tables
        if stage._hh is None:
            raise ValueError(f"{LAUNCH_RUN}'s contention law takes the place of COMPASS_KV_HELPER_HOST=1's tables: set it")
        stage._nic.contend(law.hc)
    _hook_launch()
    logger.info("compass: launch priced while it runs, stage %d: on, %r", stage._stage, law)
    return law


def write_tasks_check(stage):
    """`write_tasks.WRITE_TASKS`: the law of one write task a decode rank on a side of a P/D run whose prefill stages serve their
    own writes, None unset; a producer is refused without `contention`'s law, whose hand-overs of the lock it prices."""
    if not write_tasks_on() or stage._serve is None:
        return None
    if stage.is_producer and (stage._lr is None or stage._lr.hc is None or stage._nic is None):
        raise ValueError(f"{WRITE_TASKS} needs COMPASS_HOST_LAUNCH_RUN's contention law on a serving stage: set it")
    if pd_calls_on() or launch_pd_peek_on():
        raise ValueError(f"{WRITE_TASKS} and {HOST_LAUNCH_PD}=1, {DEVICE_CONTEND_PD}=1 or {LAUNCH_PD_PEEK}=1, which read a transfer's writes as one: set one")
    law = WriteTasks.load(os.environ[WRITE_TASKS], stage._serve.writes, stage._rt.me.name)
    logger.info("compass: one write task a decode rank, %s stage %d: on, %r", "prefill" if stage.is_producer else "decode,", stage._stage, law)
    return law


def _hook_launch() -> None:
    """`launch_run.LAUNCH_RUN`: run the clock through the launch of every forward reply that states one, right before
    ``clock.charge`` advances the clock for it: inside the hooks that read the reply at its price, so installed first."""
    from atom.compass.kv.stage_stream import priced_here
    from atom.utils import clock

    if _PRICE_HOOKED or priced_here():
        raise ValueError("COMPASS_HOST_LAUNCH_RUN: another hook on clock.charge is installed before this one")
    inner = clock.charge

    def charge(reply):
        rt = clock.installed()
        if rt is not None and getattr(reply, "launch_run", None) is not None and getattr(reply, "predicted_s", None) is not None:
            run_launch(rt, reply)
        return inner(reply)

    clock.charge = charge


def launch_starts(now: float):
    """`launch_run.LAUNCH_RUN`: this process's serving stage's write starts that still stop a launch at `now`; None without one."""
    for stage in list(_SERVING):
        if getattr(stage, "_lr", None) is not None:
            return tuple(s for s in stage._lr_starts if s > now - stage._lr.tau_s)
    return None


def launch_state(now: float):
    """`contention`: this process's serving stage's contending writes and calls on the wire at `now`; None without the law."""
    for stage in list(_SERVING):
        if getattr(stage, "_lr", None) is not None and stage._lr.hc is not None:
            return stage.contention_at(now)
    return None


def run_launch(rt, reply) -> None:
    """`launch_run.LAUNCH_RUN` (`_hook_launch`): run the clock through the launch of the forward `reply`
    prices, taking and deciding the stage's writes as it goes, then have the worker price the forward again with the launch
    as it ran; the reply is then that one's, its ``predicted_s`` what is left of it from here."""
    stage = next((s for s in list(_SERVING) if getattr(s, "_lr", None) is not None), None)
    if stage is None or RELAUNCH[0] is None:
        return
    from atom.compass.kv.launch_run import DONE_S
    from atom.compass.kv.stage_stream import window_of

    t0, (start, left) = rt.now, reply.launch_run[:2]
    law, t, steps, launches, seen = stage._lr, start, 0, None, set()
    z = reply.launch_run[4] if len(reply.launch_run) > 4 else 1.0  # `contention`'s ``scatter``: this launch's own factor
    if law.hc is not None:  # `contention`: the stage's send workers meet the launch from here on
        launches = stage._nic.launches
        launches.append([start, math.inf])
        del launches[:-8]
        _stop_reread(stage)
    if rt.now < start:
        rt.advance_to(start)
    while rt.now < math.inf:
        spans, starts = stage.pd_tasks(t), stage.launch_starts_since(t)
        if launches is None:
            t, left = law.run(t, left, spans, starts, stage._pool_cap, until=max(rt.now, start))
        else:
            cuts = stage.contention_cuts(t)
            seen.update(starts)
            t, left = law.hc.run(t, left, stage.contention_at, cuts, starts, law.tau_s, max(rt.now, start), z)
        if left <= DONE_S:
            break
        if launches is None:
            end, _ = law.run(t, left, spans, starts, stage._pool_cap)
        else:
            end, _ = law.hc.run(t, left, stage.contention_at, cuts, starts, law.tau_s, z=z)
            launches[-1][1] = end
        stage._serial_tl.launching(end)
        _stop_reread(stage)
        to = end if stage._rest is None else _no_later(t, left, end)
        rt.advance_to(min(to, rt._next_stop(), rt.now + rt.stop_every))
        if rt.now < math.inf:
            stage._at_stop(rt.now)
        steps += 1
    if rt.now == math.inf:
        return  # the run ended in it
    if launches is not None:
        launches[-1][1] = t
        _stop_reread(stage)
        # The log's check: the launch once more from its start, on the writes as they are decided now.
        again = law.hc.run(start, reply.launch_run[1], stage.contention_at, stage.contention_cuts(start), seen, law.tau_s, z=z)[0]
        cuts, m, r = sorted({start, t, *(x for x in stage.contention_cuts(start) if start < x < t)}), 0.0, 0.0
        for a, b in zip(cuts, cuts[1:]):
            x = stage.contention_at(a)
            m, r = m + x[0] * (b - a), r + x[1] * (b - a)
        logger.info(
            "compass: launch run, stage %d: from %r, %r s of work took %r s (%r s on the writes as decided), %d steps, "
            "%.3f writes contending, %.3f calls on the wire",
            stage._stage, start, reply.launch_run[1], t - start, again - start, steps, m / max(t - start, 1e-12), r / max(t - start, 1e-12),
        )
    post = () if stage._rest is None else (_rest_run(rt, stage, reply, t),)  # `host_rest`: the work after the launch
    fix = RELAUNCH[0](t - start, steps, *post)
    for k, v in fix.items():
        setattr(reply, k, v)
    if post and rt.now > t0 + fix["predicted_s"] + REST_STEP_S + 1e-6:
        raise RuntimeError(f"COMPASS_HOST_REST: the clock ran {rt.now - t0 - fix['predicted_s']} s past the frame's exit")
    reply.predicted_s = max(0.0, t0 + fix["predicted_s"] - rt.now)
    stage._serial_tl.amend(*window_of(reply))
    _stop_reread(stage)


def _stop_reread(stage) -> None:
    """`NOTICE_AT_DONE`: something the stage's projections read changed that `transfer.Projection.holds` does not
    follow (`contention`'s launches, the stage timeline's kernel-launch end or amended window): its next change of state
    projects its stop again, as every change of state did before #5841, and its next note projects again (`KeptNote`)."""
    if getattr(stage, "_notice", False):
        _input_seen(stage, -math.inf)


#: `host_rest`: the shortest step the clock takes while the main thread works, and so the latest a forward leaves past its price.
REST_STEP_S = 5e-5


def _no_later(t: float, left: float, end: float) -> float:
    """`host_rest`: how far the clock may go while the main thread has `left` seconds of lone work from `t`, which the writes known now
    have end at `end`: one that leaves the lock sooner than known ends it sooner, but no sooner than at full speed."""
    return min(end, t + max(left, REST_STEP_S))


def _rest_run(rt, stage, reply, t: float) -> tuple:
    """`host_rest.HOST_REST`: the seconds of the main thread's work after the launch that ended at `t`, and, on an output frame of the
    last stage, after its wait for the device. The last stage's clock runs through them, taking and deciding the stage's
    writes; a stage that sends on works beside its send, which leaves at `t`: its time is the one the writes known there make."""
    from atom.compass.kv.launch_run import DONE_S

    rest, law, kind, draft = stage._rest, stage._lr.hc, "output" if reply.launch_run[2] == "prefill" else "middle", reply.launch_run[3]

    def work(t: float, left: float) -> float:
        while rt.now < math.inf:
            cuts = stage.contention_cuts(t)
            t, left = law.run(t, left, stage.contention_at, cuts, (), 0.0, max(rt.now, t))
            if left <= DONE_S:
                break
            end = law.run(t, left, stage.contention_at, cuts, (), 0.0)[0]
            rt.advance_to(min(_no_later(t, left, end), rt._next_stop(), rt.now + rt.stop_every))
            if rt.now < math.inf:
                stage._at_stop(rt.now)
        return t

    if not rest.last:
        return law.run(t, rest.post[kind], stage.contention_at, stage.contention_cuts(t), (), 0.0)[0] - t, 0.0
    end = work(t, rest.post[kind])
    if kind == "middle" or rt.now == math.inf:
        return end - t, 0.0
    window, target = reply.device_window, reply.device_target
    ready = max(target, t) + (max(0.0, window[3] - max(target, window[1])) if draft else 0.0)  # its own output's, and its draft's
    at = max(end, ready)
    if at > rt.now:
        rt.advance_to(at)
    return end - t, (work(at, rest.after_wait) - at if rt.now < math.inf else 0.0)


def pd_tasks(now: float) -> tuple:
    """The P->D write tasks of this process's serving stages in service at
    `now` or later, each ``(start, end, tasks)``: a transfer from its write
    request's arrival to its last call's end (``inf`` while not decided), one
    task a decode rank it writes (the serve model's ``writes``, decode's TP:
    one write request a consumer worker, each one task of ATOM's send pool)
    (`HOST_LAUNCH_POOL`)."""
    return tuple(t for stage in list(_SERVING) for t in stage.pd_tasks(now))


def pd_heads(now: float) -> tuple:
    """`launch_heads.HEADS`: the transfer heads this process's serving stage hands a forward called at `now`
    (`launch_heads.HeadTrace.hand`), sorted; empty without one."""
    for stage in list(_SERVING):
        if getattr(stage, "_heads", None) is not None:
            return stage.pd_heads(now)
    return ()


#: ``COMPASS_HOST_LAUNCH_HEADS_POP``: a later stage's rank's Store loads in service, as the head last sent them.
_STORE_LOADS = [0]


def set_store_loads(n: int) -> None:
    """``COMPASS_HOST_LAUNCH_HEADS_POP``: a later stage hears its rank's loads in service from the head's metadata."""
    _STORE_LOADS[0] = int(n)


def store_loads(now: float) -> int:
    """``COMPASS_HOST_LAUNCH_HEADS_POP``: this process's stage's rank's Store loads in service for a forward called at `now`: the
    head reads its shell's stream (`mooncake_store.loads_by_stage`), a later stage what the head last sent (0 before)."""
    from atom.compass.kv import mooncake_store

    by = mooncake_store.loads_by_stage(now)
    return int(by.get(0, 0)) if by is not None else _STORE_LOADS[0]


def pd_head_rate(now: float):
    """`launch_heads.RATE_FIELD`: ``(call, lam)`` of the last hand of this process's serving stage (its own transfer starts
    per second over the window before the call), None without one or without the field."""
    for stage in list(_SERVING):
        if getattr(stage, "_heads", None) is not None:
            r = stage._heads.rate
            return r if r is not None and r[0] == now else None
    return None


def send_workers(kv_config: dict) -> int:
    """The P/D producer's send pool as ATOM sizes it: its connector entry's
    ``num_worker_threads`` (`atom.kv_transfer.disaggregation.pd_producer.
    send_worker_count`, default ``DEFAULT_SHARDED_STAGING_WORKERS``); under a
    multi connector, its producer entry's."""
    from atom.kv_transfer.disaggregation.pd_producer import send_worker_count

    entry = kv_config or {}
    for c in entry.get("connectors") or ():
        if isinstance(c, dict) and c.get("kv_role") == "kv_producer":
            entry = c
            break
    return send_worker_count(entry)


def gil_token_check(stage):
    """`gil_token.GIL_TOKEN`: a serving producer stage's busy-segment trace (`gil_token.GilTrace`, its law the
    ``gil_token`` field of the call law's file), None unset, on decode or without a stage's serving; refused without
    the send pool's workers (`SERIAL_SLOTS`, `SEND_POOL`), the NIC's fluid (`transfer.CALL_NIC_PS`), whose calls it
    projects, and `HOST_LAUNCH_POOL`, whose launch term it prices on."""
    if by_tasks_on() and not gil_token_on():
        raise ValueError(f"{BY_TASKS}=1 sizes the GIL token's segments: set {GIL_TOKEN}=1 with it")
    if heads_on() and gil_token_on():
        raise ValueError(f"{HEADS}=1 and {GIL_TOKEN}=1 both price the helpers in the launch: set one")
    if not (gil_token_on() and stage.is_producer and stage._serve is not None):
        return None
    if stage._pool_cap is None or stage._serial is None:
        raise ValueError(f"{GIL_TOKEN}=1 keeps the send workers' busy segments: set {SEND_POOL}=1 and {SERIAL_SLOTS}=1")
    if stage._nic is None:
        raise ValueError(f"{GIL_TOKEN}=1 projects the calls on the NIC's fluid: set {CALL_NIC_PS}=1")
    if not launch_pool_on():
        raise ValueError(f"{GIL_TOKEN}=1 prices the launch on {HOST_LAUNCH_POOL}=1's term: set it")
    law = GilTokenLaw.load(os.environ.get(CALL_LAW, ""))
    logger.info("compass: GIL token, stage %d: on, %r", stage._stage, law)
    if law.by_tasks is not None:  # COMPASS_HOST_GIL_BY_TASKS: the stage's writes in service size the segments
        stage._v4, stage._v4_of = [], {}
        return GilTrace(law, stage._stage, logger.info, inservice=stage._writes_in_service)
    return GilTrace(law, stage._stage, logger.info)


def helper_host_check(stage):
    """`helper_host.HELPER_HOST`: a serving producer stage's helper-host law (`helper_host.HelperHost`, the ``helper_host``
    object of the call law's file), None unset, on decode or without a stage's serving; refused without the send pool's
    workers (`SEND_POOL`, `SERIAL_SLOTS`), the call gap (`transfer.CALL_GAP`, which it replaces) and the NIC's fluid
    (`transfer.CALL_NIC_PS`, whose calls on the wire it reads)."""
    from atom.compass.kv.helper_host import HELPER_HOST, HelperHost, helper_host_on

    if not (helper_host_on() and stage.is_producer and stage._serve is not None):
        return None
    if stage._pool_cap is None or stage._serial is None:
        raise ValueError(f"{HELPER_HOST}=1 prices the send workers' writes: set {SEND_POOL}=1 and {SERIAL_SLOTS}=1")
    if stage._call_law is None or not stage._call_gap:
        raise ValueError(f"{HELPER_HOST}=1 replaces the call law's per-call gap: set {CALL_GAP}=1")
    if stage._nic is None:
        raise ValueError(f"{HELPER_HOST}=1 reads the calls on the NIC's fluid: set {CALL_NIC_PS}=1")
    hh = HelperHost.load(os.environ.get(CALL_LAW, ""))
    logger.info("compass: KV helper host, stage %d: on, m_fixed %r", stage._stage, hh.m_fixed)
    return hh


def heads_check(stage):
    """`launch_heads.HEADS`: a serving producer stage's heads (`launch_heads.HeadTrace`), None unset, on decode or
    without a stage's serving; refused beside `gil_token.GIL_TOKEN` (one prices the helpers in the launch) and
    without the send pool's workers (`SEND_POOL`, `SERIAL_SLOTS`, whose starts are the heads) or
    `HOST_LAUNCH_POOL`, whose term it adds to."""
    if not (heads_on() and stage.is_producer and stage._serve is not None):
        return None
    if gil_token_on():
        raise ValueError(f"{HEADS}=1 and {GIL_TOKEN}=1 both price the helpers in the launch: set one")
    if stage._pool_cap is None or stage._serial is None:
        raise ValueError(f"{HEADS}=1 counts the transfers' starts on the send pool: set {SEND_POOL}=1 and {SERIAL_SLOTS}=1")
    if not launch_pool_on():
        raise ValueError(f"{HEADS}=1 adds to {HOST_LAUNCH_POOL}=1's term: set it")
    shift = shift_s()
    path = os.environ.get(LAW, "")
    rw = rate_window(load_term(path), path) if path else None  # the run side refuses a missing file
    logger.info("compass: launch heads, stage %d: on, shift %r s", stage._stage, shift)
    if rw is not None:  # commit 3: the expected unseen heads' rate window (logged apart: the 'on' line is commit 2's)
        logger.info("compass: launch heads, stage %d: expected unseen heads at the stage's own rate over %r s", stage._stage, rw)
    from atom.compass.kv.launch_heads import POP, POP_AFTER_S, POP_BEFORE_S, pop_on, pop_term

    if pop_on():  # S88 FHI: the heads' population price (checked here too: the run side refuses a missing file)
        from atom.compass.kv import stage_stream

        if not stage_stream.enabled():
            raise ValueError(f"{POP}=1 reads each rank's Store loads off {stage_stream.ENV}=1's stream: set it")
        p = pop_term(load_term(path), path) if path else None
        if p is not None:
            logger.info(
                "compass: launch heads pop, stage %d: on, a %r b %r c %r s, loads cap %d, window -%r / +%r s",
                stage._stage, p["a_s"], p["b_s"], p["c_s"], p["l_cap"], POP_BEFORE_S, POP_AFTER_S,
            )
    return HeadTrace(stage._stage, logger.info, shift, rw)


def gil_busy(now: float):
    """`gil_token.GIL_TOKEN`: ``(horizon, busy segments)`` of this process's serving stage for a forward called at
    `now` (`SimulatedKVConnectorScheduler.gil_busy`); None without one."""
    for stage in list(_SERVING):
        if getattr(stage, "_gil", None) is not None:
            return stage.gil_busy(now)
    return None


def pd_calls_on() -> bool:
    """`HOST_LAUNCH_PD`, `HOST_LAUNCH_PA` or `DEVICE_CONTEND_PD` set to anything
    but 0: the calls are logged and handed to each forward."""
    return (
        launch_pd_on()
        or launch_pa_on()
        or os.environ.get(DEVICE_CONTEND_PD, "0") not in ("", "0")
    )


#: ``COMPASS_LAUNCH_PD_PEEK=1`` (opt-in, beside `HOST_LAUNCH_PD`; unset, nothing
#: changes): the launch term counts, besides `pd_calls`, the calls of the write
#: requests released to a serving stage and not yet taken (`pd_calls_peek`). A
#: later stage takes its write requests only at its forwards' returns and its
#: idle polls, where ATOM's producer serves one on arrival: Mooncake's
#: ``mooncake-write-listener`` thread hands each write request to the send
#: executor as it comes (`MooncakeConnectorWorker._write_listener`), so the
#: record's calls in flight at a launch start include those. The device term's
#: list (`pd_calls`) is not changed.
LAUNCH_PD_PEEK = "COMPASS_LAUNCH_PD_PEEK"


def launch_pd_peek_on() -> bool:
    """`LAUNCH_PD_PEEK` set to anything but 0."""
    return os.environ.get(LAUNCH_PD_PEEK, "0") not in ("", "0")


#: How far past a forward's call `pd_calls` takes the calls asked and not yet
#: decided: past any launch start the forward's prepare can reach (its
#: staging gate waits for the device work `pp` forwards back).
PD_CALLS_AHEAD_S = 2.0


def pd_calls(now: float) -> tuple:
    """The P->D RDMA calls in flight on this process's serving stages' NICs at
    `now` or later, each ``(start, end)`` with ``end > now``: the logged ones,
    and those asked by ``now + PD_CALLS_AHEAD_S`` that are not decided yet
    (`StageServe.spans_ahead`), which a stage decides only at its forwards'
    returns and its polls (`HOST_LAUNCH_PD`)."""
    return tuple(c for stage in list(_SERVING) for c in stage.pd_calls(now))


def pd_calls_peek(now: float) -> tuple:
    """`pd_calls` and, besides, the calls of the write requests released to
    this process's serving stages by `now` and not yet taken (a later stage
    takes its write requests only at its forwards' returns and its idle polls,
    where Mooncake's listener serves one on arrival), as they would be decided
    alone; nothing is taken or decided by reading them (`LAUNCH_PD_PEEK`,
    `HOST_LAUNCH_PA`)."""
    return tuple(c for stage in list(_SERVING) for c in stage.pd_calls_peek(now))


#: Anything else built in this process told of every forward's launch and
#: device run (``device_forward(window)``): the Mooncake Store's shell under
#: ``COMPASS_STORE_ON_STREAM=1`` (`atom.compass.kv.mooncake_store`).
DEVICE_WATCHERS: weakref.WeakSet = weakref.WeakSet()


def forward_returned(reply, batch=None) -> None:
    """Tell each consumer built in this process that its engine's workers
    returned the forward, or the DP group's dummy, whose reply is `reply`: its
    device work ends at the reply's ``device_end``, the runner's
    `HostDeviceRecurrence` end, or with none at its return; each chunked
    producer which prompts the forward's `batch` computed, by then; and each
    serving stage the forward's launch and device run, the reply's
    ``device_window``.
    `atom.compass.run.engine` has the engine's `call_func` call this."""
    end = getattr(reply, "device_end", None)
    for consumer in list(_CONSUMERS):
        consumer.device_done(end)
    if batch is not None:
        for producer in list(_CHUNKED):
            producer.prefill_done(end, batch)
    for stage in list(_SERVING):
        stage.served_forward(getattr(reply, "device_window", None))
    # COMPASS_STORE_LAUNCHED_QUEUE=1: with its target's device end, where the
    # runner states one (`stage_stream.window_of`); else the window as it is.
    window = getattr(reply, "device_window", None)
    target = getattr(reply, "device_target", None)
    if window is not None and target is not None:
        window = (*tuple(window)[:4], target)
    for watcher in list(DEVICE_WATCHERS):
        watcher.device_forward(window)


class UnboundSeam(RuntimeError):
    """The harness did not bind something the connector cannot invent."""


def _kv_config(config) -> dict:
    return getattr(config, "kv_transfer_config", {}) or {}


def _is_producer(kv_config: dict) -> bool:
    return kv_config.get("kv_role", "kv_producer") == "kv_producer"


def _bound_transfer(kv_config: dict) -> tuple[TransferModel, ...]:
    """The bound transfer model of each prefill stage, from a callable bound
    in its place called now."""
    model = kv_config.get(TRANSFER_KEY)
    if callable(model):
        model = model()
    models = (model,) if isinstance(model, TransferModel) else model
    if not (
        isinstance(models, tuple)
        and models
        and all(isinstance(m, TransferModel) for m in models)
    ):
        raise UnboundSeam(
            f"kv_transfer_config[{TRANSFER_KEY!r}] holds {model!r}, where this "
            "connector needs a TransferModel, or one per prefill stage, priced "
            "from the machine spec's interconnect and the paged KV block the "
            "engine's runner planned"
        )
    return models


class SimulatedKVConnector(KVConnectorBase):
    """Worker side: no device bytes, nothing to start, nothing to report."""

    def __init__(self, config) -> None:
        pass

    def register_kv_caches(
        self, kv_caches, transfer_tensors=None, num_blocks=None
    ) -> None:
        """Nothing to register: no KV tensor exists to expose to a remote."""

    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        pass

    def get_finished(self) -> tuple[set, set]:
        return set(), set()


#: What a connector's KV poll settles on the clock alone (`quiet_until`): a
#: report held back, a write request queued, a write served or waiting for the
#: send pool, a chunked send, admission or allocation; and this tree's own
#: (#6223's port): `COMPASS_KV_WRITE_TASKS`' requests of ranks a step late
#: (`_behind`, asked at the second poll without a forward) and its groups of
#: writes still to end (`_groups`), and the messages read off the stage sockets
#: ahead of their take (`_peeked`). Read with a default: a connector built
#: without `__init__`, or without the switch, has none of them.
CLOCK_WORK = ("_snapshot", "_queued", "_jobs", "_pool_waiting", "_sends", "_notices", "_reads", "_relay", "_waiting",
              "_behind", "_groups", "_peeked")


#: Set to N (opt-in; unset or 1: one poll behind), a decode connector reports a
#: finished receive N polls after the first whose clock reached it
#: (`SimulatedKVConnectorScheduler.process_completions`): MiniMax-M3.1's D ran a
#: request about two of its steps after its KV arrived on CAL c24, the sim one
#: (#3720).
RECV_POLLS = "COMPASS_KV_RECV_POLLS"


class SimulatedKVConnectorScheduler(KVConnectorSchedulerBase):
    """Scheduler side: Mooncake's write request, and both ends' completion times."""

    # The opt-in switches' state, off: what `__init__` replaces when one is on,
    # and what a connector built without it reads (no shared NIC, nothing in
    # flight on a NIC).
    _shared = False
    _nics: ClassVar[dict] = {}
    _extra: ClassVar[dict] = {}
    _serve = None  # no stage serves its own writes
    _jobs: ClassVar[tuple] = ()
    _ended: ClassVar[tuple] = ()  # COMPASS_KV_SERVE_SHARE_NIC: decided, still moving
    _pool_waiting: ClassVar[tuple] = ()  # COMPASS_KV_SEND_POOL: write requests not started
    _pool_cap = None  # COMPASS_KV_SEND_POOL unset: every transfer starts on arrival
    _take_arrival = False  # COMPASS_KV_TAKE_ARRIVAL unset: write requests taken pair by pair
    _serial = None  # COMPASS_KV_SERIAL_SLOTS unset: no worker, the link's device-wait share
    _call_law = None  # COMPASS_KV_CALL_GAP / COMPASS_KV_CALL_NIC_SHARE unset: E6's calls, write by write
    _notice = False  # COMPASS_KV_NOTICE_AT_DONE unset: takes and decisions where the stage's loop stops
    _nic = None  # COMPASS_KV_CALL_NIC_PS unset: no fair-share fluid, the call law's own price
    _gil = None  # COMPASS_HOST_GIL_TOKEN unset: no busy segments kept
    _v4 = None  # COMPASS_HOST_GIL_BY_TASKS unset: no writes in service kept for the segments
    _heads = None  # COMPASS_HOST_LAUNCH_HEADS unset: no heads kept
    _note = None  # COMPASS_STORE_GET_NIC's last projected note (`KeptNote`), kept under NOTICE_AT_DONE
    _hh = None  # COMPASS_KV_HELPER_HOST unset: the call law's gap, the serve model's head, no tail
    _tasks = None  # COMPASS_KV_WRITE_TASKS unset: one request a transfer, its writes started together
    _behind: ClassVar[tuple] = ()  # COMPASS_KV_WRITE_TASKS: decode's requests of ranks that wait for its next forward

    def __init__(self, config) -> None:
        import zmq

        from atom.utils import clock

        kv_config = _kv_config(config)
        self.is_producer = _is_producer(kv_config)
        self._recv_polls = whole_number(RECV_POLLS, int(os.environ.get(RECV_POLLS, "1") or 1))
        self._held: list = []
        # Checked here so a malformed width refuses the connector before any
        # request is served, not at the first request_finished.
        parallel = config.parallel_config
        self._tp_size = whole_number("tp_size", config.tensor_parallel_size)
        self._dp_rank = whole_number("dp_rank", parallel.data_parallel_rank)
        self._pp_size = whole_number("pp_size", config.pipeline_parallel_size)
        self._block_size = config.kv_cache_block_size
        self._dcp_size = config.decode_context_parallel_size
        self._hash_block_size = self._block_size * self._dcp_size
        self._transfer = _bound_transfer(kv_config)
        if self.is_producer and len(self._transfer) != self._pp_size:
            raise ValueError(
                f"the bound transfer models price {len(self._transfer)} prefill "
                f"stages, and this deployment runs {self._pp_size}"
            )
        self._rt = clock.installed()
        if self._rt is None:
            raise UnboundSeam("no LP runtime is installed to time transfers on")
        self._ready: dict = {}  # prefill: request -> r
        self._due: dict = {}  # request -> when its transfer is done
        # Each pair's links, one per prefill stage, by the rank at the other end.
        self._links = collections.defaultdict(lambda: [Link(m) for m in self._transfer])
        # Opt-in: the writes into one decode rank's NIC share it (`SharedNic`).
        # Decode times every write into its rank on one NIC, prefill its own
        # writes into each decode rank on one NIC per pair.
        self._shared = self._transfer[0].nic_bandwidth_bytes_per_s > 0
        if self._shared and len(self._transfer) > 1:
            raise ValueError(
                "a shared NIC prices one prefill stage's writes; this deployment "
                f"prices {len(self._transfer)}"
            )
        self._nics = collections.defaultdict(lambda: SharedNic(self._transfer[0]))
        self._extra: dict = {}  # request -> what its due adds to its write-done
        self._snapshot: list = []  # done at the last poll, reported at the next
        # Mooncake's send claim: a producer keeps a request's blocks from the
        # pool from `request_finished` until its write is reported done.
        self._awaiting_send: set[str] = set()
        # Requests aborted while claimed and before any write request.
        self._aborted: set = set()
        # Decode: (request, blob, blocks) of each write request queued for
        # the device, and when the last forward's device work ends.
        self._queued: list = []
        self._device_end = -math.inf
        # Whether the last KV poll found write requests queued with no forward
        # since: above DP width one the group's dummy normally follows it.
        self._polled_queued = False
        # Above DP width one an admission step with nothing to run is followed
        # by the group's dummy forward.
        self._dummies = getattr(parallel, "data_parallel_size", 1) > 1
        self._socks: dict[tuple[str, int], clock.WrappedSocket] = {}
        # Mooncake's chunked transfer, on the producer's switch.
        self._chunked = bool(kv_config.get("enable_chunked_transfer", False))
        self._admission_timeout_s = float(
            kv_config.get("chunked_admission_timeout_s", CHUNKED_ADMISSION_TIMEOUT_S)
        )
        self._reads: dict = {}  # prefill: transfer id -> (pair, blocks, a)
        self._waiting: dict = {}  # prefill: request -> its admission deadline
        # prefill: request -> (ChunkedSend, pair, transfer id, prompt tokens)
        self._sends: dict = {}
        self._notices: list = []  # prefill: (c, pair, transfer id) to send
        self._done_socks: dict = {}  # each pair's write-done notice socket
        self._listening: dict = (
            {}
        )  # decode: transfer id -> [request, notices due, latest]
        self._stage = int(getattr(parallel, "pipeline_parallel_rank", 0) or 0)
        self._relay: dict = {}  # prefill head: what the stages are told of new sends
        self._released: dict = (
            {}
        )  # prefill head: request -> its send, done, awaiting release
        # Opt-in (the link's `ServeModel`): each prefill stage serves its own
        # layers' writes on its device's queue and tells decode when they are
        # done, as a chunked transfer's stages do; decode posts its write
        # request to every stage and waits for each one's notice.
        self._serve = self._transfer[self._stage if self.is_producer else 0].serve
        self._queue = DeviceQueue()  # a serving stage's forwards
        self._jobs: list = []  # a serving stage's (StageServe, pair, transfer id)
        self._ended: list = []  # COMPASS_KV_SERVE_SHARE_NIC: the ends of jobs let go
        self._calls: list = []  # COMPASS_HOST_LAUNCH_PD: the decided calls' RDMA spans
        self._tasks_ended: list = []  # COMPASS_HOST_LAUNCH_POOL: decided, not yet ended
        # COMPASS_KV_SEND_POOL: the write requests waiting for the send pool,
        # (pair, transfer id, arrival, blocks) in arrival order; the (end,
        # tasks) of the started transfers decided and not yet ended; the last
        # start; the pool (None: unset).
        self._pool_waiting = collections.deque()
        self._pool_ends: list = []
        self._pool_floor = -math.inf
        self._pool_cap = send_pool_cap(kv_config, self._serve, self.is_producer)
        # COMPASS_KV_TAKE_ARRIVAL: the write requests taken across pairs in arrival order (False: unset).
        self._take_arrival = take_arrival_check(self._pool_cap, self._serve, self.is_producer)
        # COMPASS_KV_SERIAL_SLOTS: the send pool's threads and the stage's
        # complete-view timeline, its forwards at their price (None: unset).
        if serial_slots_check(self._pool_cap, self._serve, self.is_producer):
            from atom.compass.kv.stage_stream import StageTimeline

            self._serial = SendWorkers(self._pool_cap)
            self._serial_tl = StageTimeline()
            self._serial_l0 = -math.inf
            self._serial_late = 0
        # COMPASS_KV_CALL_GAP / COMPASS_KV_CALL_NIC_SHARE: the call law, the stage's calls on its NIC and its decided
        # writes' spans (None: both unset).
        self._call_law = call_law_check(self._serial is not None, self._serve, self.is_producer)
        if self._call_law is not None:
            self._call_gap, self._call_nic = call_gap_on(), call_nic_share_on()
            self._wire, self._wspans = Wire(), Wire()
            self._call_said = False
        # COMPASS_KV_CALL_NIC_PS: the stage NIC's fair-share fluid and issue token (None: unset).
        ps = ps_law_check(self._call_law, self._serve, self.is_producer)
        if ps is not None:
            self._nic = NicPS(ps)
            if get_nic_on():  # COMPASS_STORE_GET_NIC: the ended calls, for the head's gets
                self._nic.done, self._nic.done_new = Wire(), []
        # COMPASS_LAUNCH_PD_PEEK / COMPASS_HOST_LAUNCH_PA: per decode pair, the write requests a peek read
        # off its socket (`pd_calls_peek`) and not yet taken, taken first.
        self._peeked: dict = {}
        # COMPASS_HOST_GIL_TOKEN: the stage's helper busy segments, handed to each forward's launch (None: unset).
        self._gil = gil_token_check(self)
        # COMPASS_HOST_LAUNCH_HEADS: the stage's transfer heads, handed to each forward's launch (None: unset).
        self._heads = heads_check(self)
        # COMPASS_KV_HELPER_HOST: the send workers' host time under contention (None: unset).
        self._hh = helper_host_check(self)
        # COMPASS_HOST_LAUNCH_RUN: the law a launch is priced by while it runs (None: unset), and the stage's latest write
        # starts, some of them still to come.
        self._lr, self._lr_starts = launch_run_check(self), []
        from atom.compass.kv import host_rest, send_card

        # COMPASS_HOST_REST: the host's work outside the launch (None: unset).
        self._rest = None
        if host_rest.host_rest_on() and self.is_producer and self._serve is not None:
            if self._lr is None or self._lr.hc is None:
                raise ValueError(f"{host_rest.HOST_REST} needs COMPASS_HOST_LAUNCH_RUN's contention law: set both")
            self._rest = host_rest.load(self._stage, self._pp_size)
            logger.info("compass: host work outside the launch, stage %d: on, %r", self._stage, self._rest)

        if send_card.send_card_on() and self.is_producer and self._serve is not None:
            # COMPASS_KV_SEND_CARD: the stage's card by its own law, the rank's Store copies played back on it.
            if self._lr is None or self._lr.hc is None or not call_nic_store_on():
                raise ValueError(f"{send_card.SEND_CARD} needs COMPASS_HOST_LAUNCH_RUN's contention law and {CALL_NIC_STORE}=1: set both")
            self._nic.played = send_card.Played()
            logger.info("compass: KV send card, stage %d: on, %r", self._stage, self._nic.law)
        # COMPASS_KV_WRITE_TASKS: one request and one write task a decode rank (None: unset).
        self._tasks = write_tasks_check(self)
        if self._tasks is not None:
            self._behind, self._behind_polled, self._asked = [], False, 0  # decode: the ranks a step late; requests asked for
            self._groups: dict = {}  # a serving stage: (pair, transfer id) -> its writes still to end (`write_tasks.Group`)
            self._taken = -math.inf  # a serving stage: when its listener took its last request
            self._one = dataclasses.replace(self._serve, writes=1)
        if self._serve is not None and self._chunked:
            raise ValueError(
                "the link states a stage's serving and this producer runs a "
                "chunked transfer, whose reads run beside its prefill"
            )
        if self._serve is not None and self.is_producer:
            # A later stage then polls at the head's idle cadence, as a chunked
            # producer's does (`PPEngineCoreProc._downstream_busy_loop`), so its
            # writes' notices leave on time.
            self.enable_chunked_transfer = True
        if self._stage and not (self.is_producer and self._serve is not None):
            # Mooncake reports a send on the head stage only; under a chunked
            # transfer a later stage writes its own layers (`relayed`).
            if self.is_producer and self._chunked:
                table = self._rt.table
                pairs = [
                    c.name
                    for c in table.channels_from(self._rt.me)
                    if ":kv_write_done" in c.name
                ]
                if pairs:
                    self._latency_s = table.lookahead(pairs[0])
                self._bind_write_done(kv_config, table, self._rt.me)
                _CHUNKED.add(self)
            return
        address = kv_config.get(WRITE_REQ_KEY)
        if not isinstance(address, str):
            raise UnboundSeam(
                f"kv_transfer_config[{WRITE_REQ_KEY!r}] holds {address!r}, where "
                "this connector needs the zmq address of its write requests"
            )
        table, me = self._rt.table, self._rt.me
        pairs = sorted(
            c.name
            for lp in table.registry.ids()
            for c in table.channels_from(lp)
            if c.name.partition(":")[2].startswith("kv_write_req")
        )
        # This rank's end of each pair, by the engine LP and the rank at the
        # other end; the k-th pair's address is the configured one's port plus k.
        for k, channel in enumerate(pairs):
            ends = table.channel(channel).source, table.channel(channel).target
            if me not in ends:
                continue
            d, _, p = channel.partition("#")[2].replace("dp", "").partition(".")
            mine, other = (p, d) if self.is_producer else (d, p)
            if mine and int(mine) != self._dp_rank:
                continue
            head, _, port = address.rpartition(":")
            raw = zmq.Context.instance().socket(
                zmq.PULL if self.is_producer else zmq.PUSH
            )
            (raw.bind if self.is_producer else raw.connect)(
                f"{head}:{int(port) + k}" if k else address
            )
            peer = ends[ends[0] == me].name
            self._socks[peer, int(other or 0)] = clock.WrappedSocket(
                self._rt, raw, channel
            )
        if not self._socks:
            raise UnboundSeam(
                f"{me} at DP rank {self._dp_rank} is no end of a kv_write_req "
                f"channel; its table declares {pairs}"
            )
        self._wide = "#" in pairs[0]
        # Each producer deployment's head: a write request served by every
        # stage (`_serve`) goes to each, a notice of none or a release to it.
        self._peers = {
            engine_id(peer): peer for peer, _ in self._socks if not _later_stage(peer)
        }
        # The write request's latency, and the write-done notice's.
        self._latency_s = table.lookahead(pairs[0])
        if not self.is_producer:
            _CONSUMERS.add(self)
        self._bind_write_done(kv_config, table, me)
        if self.is_producer and self._chunked:
            if self._shared:
                raise ValueError(
                    "a chunked transfer is priced on its rank pair's link; this "
                    "deployment's link states a shared NIC"
                )
            _CHUNKED.add(self)
        if self._serve is not None:
            if self._shared:
                raise ValueError(
                    "the link states a stage's serving and a shared NIC; a "
                    "serving stage times its writes on its device's queue"
                )
            if not self._done_socks:
                raise UnboundSeam(
                    f"the link states a stage's serving and {me} has no "
                    "kv_write_done channel: the run file's kv_serve is unset"
                )
            if self.is_producer:
                _SERVING.add(self)
                if self._serial is not None:
                    _hook_price()
                if notice_at_done_check(self._serial is not None, self._call_law, self._serve, True):
                    # COMPASS_KV_NOTICE_AT_DONE: the cached next stop, the state it was projected from, what the
                    # projection read and the earliest input since that could change it; stops and arrivals handled.
                    self._notice, self._stop_at, self._stop_of, self._stops = True, None, None, [0, 0]
                    self._stop_proj, self._stop_new = None, math.inf
                    self._stop_check = os.environ.get(STOP_CHECK, "0") not in ("", "0")
                    _hook_stops(self)
                    logger.info("compass: KV notice at done, stage %d: on", self._stage)
                    if self._stop_check:  # STOP_CHECK: the kept stops checked and the projections made, told as they go
                        self._stop_counts, self._note_counts = [0, 0], [0, 0]
                        atexit.register(self._stop_check_told, "at exit")
                        logger.info("compass: KV stop check, stage %d: on", self._stage)

    def _bind_write_done(self, kv_config: dict, table, me) -> None:
        """Each rank pair's write-done notice socket, where the run declares
        ``kv_write_done`` channels: prefill sends, decode receives."""
        import zmq

        from atom.utils import clock

        pairs = sorted(
            c.name
            for lp in table.registry.ids()
            for c in table.channels_from(lp)
            if c.name.partition(":")[2].startswith("kv_write_done")
        )
        if not pairs:
            return
        address = kv_config.get(WRITE_DONE_KEY)
        if not isinstance(address, str):
            raise UnboundSeam(
                f"kv_transfer_config[{WRITE_DONE_KEY!r}] holds {address!r}, where "
                "a chunked transfer's connector needs the zmq address of its "
                "write-done notices"
            )
        for k, channel in enumerate(pairs):
            ends = table.channel(channel).source, table.channel(channel).target
            if me not in ends:
                continue
            p, _, d = channel.partition("#")[2].replace("dp", "").partition(".")
            mine, other = (p, d) if self.is_producer else (d, p)
            if mine and int(mine) != self._dp_rank:
                continue
            head, _, port = address.rpartition(":")
            raw = zmq.Context.instance().socket(
                zmq.PUSH if self.is_producer else zmq.PULL
            )
            (raw.connect if self.is_producer else raw.bind)(
                f"{head}:{int(port) + k}" if k else address
            )
            peer = ends[ends[0] == me].name
            self._done_socks[peer, int(other or 0)] = clock.WrappedSocket(
                self._rt, raw, channel
            )

    def _written(self, pair, a: float, blocks: int) -> float:
        """When the last prefill stage's write of `blocks`, arriving at `a` on
        rank pair `pair`, is done."""
        return max(link.start(a, blocks) for link in self._links[pair])

    def _write(self, pair, req_id, a: float, blocks: int, extra: float) -> None:
        """Time `req_id`'s write of `blocks`, arriving at `a` on rank pair
        `pair`: due `extra` after its write-done, at once on the pair's link,
        or under a shared NIC once `_settle` has advanced the NIC past it. A
        `req_id` of None is timed and reported to no one."""
        if not self._shared:
            done = self._written(pair, a, blocks)
            if req_id is not None:
                self._due[req_id] = done + extra
            return
        # Decode's writes all share its own NIC; prefill's, its pair's.
        self._nics[None if not self.is_producer else pair].add(req_id, a, blocks)
        if req_id is not None:
            self._extra[req_id] = extra

    def _settle(self, now: float) -> None:
        """Under a shared NIC: each write whose bytes have moved by `now`
        is due at its write-done."""
        for nic in self._nics.values():
            for req_id, done in nic.advance(now):
                if req_id is not None:
                    self._due[req_id] = done + self._extra.pop(req_id)

    def get_num_new_matched_tokens(self, seq) -> tuple[int, bool]:
        """Claim a remote-filled prompt whole, so the engine parks it."""
        params = seq.kv_transfer_params or {}
        if params.get("do_remote_prefill") and not getattr(
            seq, "kv_async_tagged", False
        ):
            return len(seq.prompt_token_ids), True
        return 0, False

    def build_connector_meta(self) -> ConnectorMetadata:
        meta = ConnectorMetadata()
        if self._relay:
            # The stages' share of each chunked send admitted since (`relayed`).
            meta.compass_chunked, self._relay = self._relay, {}
        return meta

    def _pages_line_up(self, params) -> bool:
        """Mooncake's rule for skipping decode's cached prefix: the producer
        has this side's block size and runs DCP 1 or this side's DCP. A blob
        without both fields lines up when its ``hash_block_size`` is this
        side's block size or its hash block size."""
        block_size, dcp_size = params.get("block_size"), params.get("dcp_size")
        if block_size is not None and dcp_size is not None:
            return int(block_size) == self._block_size and int(dcp_size) in (
                1,
                self._dcp_size,
            )
        return params.get("hash_block_size") in (
            self._block_size,
            self._hash_block_size,
        )

    def update_state_after_alloc(self, seq) -> None:
        """Decode: queue the write request for the device and clear the flag,
        as Mooncake does; it leaves at `device_done` or at the KV poll.

        The engine parks the request right after this call, so every write
        request has a parked request waiting for it.
        """
        params = seq.kv_transfer_params or {}
        if (
            self.is_producer
            and params.get("chunked_transfer")
            and params.get("do_remote_decode")
            and seq.id not in self._sends
        ):
            self._chunked_alloc(seq, params)
            return
        if not params.get("do_remote_prefill"):
            return
        if self.is_producer:
            raise ValueError(
                f"request {seq.id!r} asks to be filled from another deployment "
                "while this connector was built as the producer side. Only the "
                "decoding side takes a remote fill on; a producer queueing one "
                "would wait for a transfer it is itself supposed to serve"
            )
        params["do_remote_prefill"] = False
        stages = params.get("remote_pp_size", 1)
        if stages != len(self._transfer):
            raise ValueError(
                f"request {seq.id!r} was prefilled over {stages} pipeline stages, "
                f"and this connector prices {len(self._transfer)}"
            )
        computed = 0
        if (
            self._pages_line_up(params)
            and self._hash_block_size > 0
            and not seq.has_per_req_cache
        ):
            computed = seq.num_cached_tokens // self._hash_block_size
        blocks = len(seq.block_table) - computed
        if params.get("chunked_transfer"):
            # Its prompt pages, not the lookahead past them (`_prompt_block_ids`).
            page = self._block_size * self._dcp_size
            blocks = max(0, -(-seq.num_prompt_tokens // page) - computed)
            self._listening[params["transfer_id"]] = [
                seq,
                params.get("remote_pp_size", 1),
                -math.inf,
            ]
        elif self._serve is not None:
            # Each stage serves its own writes and tells decode (`_heard`).
            self._listening[params["transfer_id"]] = [seq, stages, -math.inf]
        self._queued.append((seq.id, params, blocks))

    def device_done(self, end: float | None) -> None:
        """Decode: the forward the engine dispatched last returned, its device
        work ending at `end`, or with None at its return: every write request
        queued before it leaves then, no earlier than now. Mooncake's
        write-request thread synchronizes the device, and with it this
        forward, which the engine launched first, before it posts them."""
        now = self._rt.now
        self._device_end = max(self._device_end, now if end is None else end)
        if self._behind:
            self._ask_behind(self._device_end)
        self._post(self._device_end)
        self._polled_queued = False

    def _post(self, t: float) -> None:
        """Decode: send every queued write request, leaving at `t`, no earlier
        than now, and time its write from its arrival."""
        a = max(t, self._rt.now) + self._latency_s
        for req_id, params, blocks in self._queued:
            if self._tasks is not None and not params.get("chunked_transfer"):
                ranks, behind = self._tasks.part(self._asked)
                self._asked += 1
                if ranks:
                    self._ask(params, blocks, a, ranks)
                if behind:
                    self._behind.append((params, blocks, behind))
                    self._behind_polled = False
                continue
            key, _ = self._send(params, blocks, a)
            if self._serve is not None and not params.get("chunked_transfer"):
                # Every later stage serves its own layers' writes too, on the
                # same request (Mooncake's consumer posts it to each stage).
                for peer, rank in self._socks:
                    if rank == key[1] and _later_stage(peer) and (
                        engine_id(peer) == engine_id(key[0])
                    ):
                        said = (params["transfer_id"], blocks, a, key[1])
                        self._socks[peer, rank].send(pickle.dumps(said), at=a)
            elif not params.get("chunked_transfer"):
                self._write(key, req_id, a, blocks, self._latency_s)
            # A chunked or served transfer's write-done comes from prefill
            # (`_heard`).
        self._queued.clear()

    def _ask(self, params, blocks, a, ranks) -> None:
        """`write_tasks.WRITE_TASKS`: decode's `ranks` ask every stage for their writes, on one message a stage."""
        key, _ = self._send(params, blocks, a, ranks)
        for peer, rank in self._socks:
            if rank == key[1] and _later_stage(peer) and engine_id(peer) == engine_id(key[0]):
                self._socks[peer, rank].send(pickle.dumps((params["transfer_id"], blocks, a, key[1], ranks)), at=a)

    def _ask_behind(self, t: float, forward: bool = True) -> None:
        """`write_tasks.WRITE_TASKS`: the ranks that found their next forward launched ask now that it has ended, at `t`, or
        without a `forward`, now that none has followed."""
        a = max(t, self._rt.now) + self._latency_s
        for params, blocks, ranks in self._behind:
            self._ask(params, blocks, a, ranks)
            logger.info("compass: KV write request of ranks %s for transfer %s a step late, at %r simulated s%s",
                        ",".join(map(str, ranks)), params["transfer_id"], a, "" if forward else ", no forward followed")
        self._behind.clear()

    def _send(self, params, blocks, a=None, ranks=None) -> tuple[tuple[str, int], float]:
        """Decode: send the request's write request, or with `blocks` None its
        notice that none will come, to the prefill deployment and rank that
        served it, arriving at `a`, by default after the channel's latency;
        its rank pair and its arrival there. With `ranks` (`write_tasks`) those
        decode ranks' own."""
        peers = self._peers
        peer = (
            peers[params["remote_engine_id"]]
            if len(peers) > 1
            else next(iter(peers.values()))
        )
        chunked = bool(params.get("chunked_transfer"))
        # A chunked request was sent here by the router, which names prefill's
        # DP rank as remote_dp_rank, never prefill's own dp_rank.
        rank = params.get("remote_dp_rank", 0) if chunked else params.get("dp_rank")
        key = peer, rank if self._wide else 0
        a = self._rt.now + self._latency_s if a is None else a
        said = (params["transfer_id"], blocks, a, key[1])
        message = pickle.dumps(said + (True,) if chunked else said if ranks is None else said + (ranks,))
        self._socks[key].send(message, at=a)
        return key, a

    def request_finished(self, seq) -> None:
        """Record prefill's data-ready time, once, and attach the relayed blob.

        A producer claims the blocks of a request it will send, on Mooncake's
        condition: not aborted, and `do_remote_decode` set. A consumer request
        that finishes with `do_remote_prefill` still set never sent its write
        request, so decode tells prefill that none will come, once.
        """
        params = getattr(seq, "kv_transfer_params", None) or {}
        if self.is_producer and params.get("chunked_transfer"):
            self._handoff(seq)
            return
        if self.is_producer:
            self._ready.setdefault(seq.id, self._rt.read_clock())
            if getattr(seq, "leave_reason", None) != "aborted" and params.get(
                "do_remote_decode"
            ):
                self._awaiting_send.add(str(seq.id))
        elif params.get("do_remote_prefill"):
            params["do_remote_prefill"] = False
            self._send(params, None)
        seq.kv_transfer_params_output = transfer_params(
            seq,
            tp_size=self._tp_size,
            dp_rank=self._dp_rank,
            pp_size=self._pp_size,
            block_size=self._block_size,
            dcp_size=self._dcp_size,
            engine_id=engine_id(self._rt.me.name),
        )
        # Under ATOM_MOONCAKE_STORE_DRAFT_WINDOW a Store load leaves blocks with
        # no draft rows; Mooncake's producer tells the decode up to where
        # (``draft_rows_from``), and the decode marks its received blocks below
        # it (`BlockManager.register_received_prefix`), which cuts its later
        # prefix hits in a draft read window: as here. Unset with no marks.
        manager = self.__dict__.get("_block_manager")
        if (
            self.is_producer
            and manager is not None
            and (draft_rows_from := manager.draft_rows_from(seq))
        ):
            seq.kv_transfer_params_output["draft_rows_from"] = draft_rows_from

    def bind_block_manager(self, block_manager) -> None:
        """The scheduler's block manager, which a producer reads a request's
        draft-row marks off (Mooncake's connector takes it alike)."""
        self._block_manager = block_manager

    # -- Mooncake's chunked transfer ------------------------------------------

    def admission_ready(self, seq) -> bool:
        """Prefill: whether a chunked request may allocate, which it may once
        its consumer's write request is in (Mooncake's ``pd_admission_ready``);
        past ``chunked_admission_timeout_s`` waiting it is aborted, as
        Mooncake's scheduler aborts it. Any other request may at once."""
        from atom.model_engine.sequence import SequenceStatus

        params = seq.kv_transfer_params or {}
        if not (self.is_producer and params.get("chunked_transfer")):
            return True
        if not self._chunked or not params.get("transfer_id"):
            raise ValueError(
                "chunked admission requires enable_chunked_transfer and transfer_id"
            )
        if str(seq.id) in self._awaiting_send:
            return True
        if seq.status == SequenceStatus.ABORTED:
            return False
        self._take_write_requests()
        if params["transfer_id"] in self._reads:
            self._waiting.pop(seq.id, None)
            return True
        now = self._rt.now
        deadline = self._waiting.setdefault(seq.id, now + self._admission_timeout_s)
        if now < deadline:
            return False
        logger.warning(
            "compass: chunked P/D admission timed out for request %s", seq.id
        )
        self._waiting.pop(seq.id, None)
        seq.status = SequenceStatus.ABORTED
        seq.leave_reason = "aborted"
        self.request_finished(seq)
        return False

    def _chunked_alloc(self, seq, params) -> None:
        """Prefill: a chunked request allocated its prompt; its consumer's
        reads start from the write request's arrival, its blocks pinned."""
        pair, blocks, a = self._reads.pop(params["transfer_id"])
        total = -(-seq.num_prompt_tokens // (self._block_size * self._dcp_size))
        send = ChunkedSend(self._links[pair][0], a, max(0, total - blocks), total)
        self._sends[seq.id] = (send, pair, params["transfer_id"], seq.num_prompt_tokens)
        self._awaiting_send.add(str(seq.id))
        if self._pp_size > 1:
            self._relay[seq.id] = (
                params["transfer_id"],
                pair,
                a,
                blocks,
                seq.num_prompt_tokens,
            )

    def relayed(self, batch) -> None:
        """A later stage: start a send for each chunked request the head
        admitted, its metadata riding the batch (`build_connector_meta`)."""
        meta = getattr(batch, "connector_meta_output", None)
        metas = getattr(meta, "metas", None) or ([meta] if meta is not None else [])
        page = self._block_size * self._dcp_size
        for m in metas:
            for req_id, (tid, pair, a, blocks, prompt) in (
                getattr(m, "compass_chunked", None) or {}
            ).items():
                total = -(-prompt // page)
                link = self._links[pair][self._stage]
                send = ChunkedSend(link, a, max(0, total - blocks), total)
                self._sends[req_id] = (send, pair, tid, prompt)

    def prefill_done(self, end, batch) -> None:
        """Prefill: the forward that ran `batch` returned, its device work
        ending at `end` (None: now): each chunked request's prompt computed
        through its ``context_lens`` is published then."""
        if self._stage:
            self.relayed(batch)
        if not self._sends:
            return
        t = self._rt.now if end is None else end
        prefills = getattr(batch, "total_seqs_num_prefill", len(batch.req_ids))
        for req_id, tokens in zip(
            batch.req_ids[:prefills], list(batch.context_lens)[:prefills]
        ):
            if (held := self._sends.get(req_id)) is not None:
                page = self._block_size * self._dcp_size
                held[0].publish(t, int(tokens), held[3], page)
                if self._stage and int(tokens) >= held[3]:
                    # A later stage hands off with its last forward: the head
                    # samples once the last stage's has run.
                    held[0].finish(t)
        if self._stage:
            # A later stage takes no step loop's poll: it settles at its
            # forwards, deciding every send to its end as far as what is
            # published allows -- one whose prompt is all published to its
            # end, its notice stamped to arrive then -- in time order across
            # them (`ChunkedSend.step`: a later publication's write queues
            # behind what is decided).
            chunk_writes([v[0] for v in self._sends.values()], math.inf)
            self._settle_chunked(self._rt.now)

    def _handoff(self, seq) -> None:
        """Prefill: a chunked request finished its prefill, or was aborted;
        its handoff time, with nothing relayed (the router drains the reply)."""
        held = self._sends.get(seq.id)
        aborted = getattr(seq, "leave_reason", None) == "aborted"
        if held is not None and not aborted:
            held[0].finish(self._rt.read_clock())
        elif held is not None:
            # Its reads stop at once; what is written stays written.
            del self._sends[seq.id]
            self._due[seq.id] = self._rt.read_clock()
        self._waiting.pop(seq.id, None)
        seq.kv_transfer_params_output = None

    def _settle_chunked(self, now: float) -> None:
        """Prefill: decide the chunked sends up to `now`; each one done is
        due at its write-done, and its notice leaves for decode."""
        if not self._sends:
            return
        sends = {id(v[0]): (req_id, v) for req_id, v in self._sends.items()}
        chunk_writes([v[0] for v in self._sends.values()], now)
        # Each send done, now or decided to its end at its last forward.
        finished = sorted(
            (v[0] for v in self._sends.values() if v[0].done is not None),
            key=lambda send: send.done,
        )
        for send in finished:
            req_id, (_, pair, transfer_id, _) = sends[id(send)]
            del self._sends[req_id]
            if self._stage:
                pass  # the head's scheduler holds the blocks; it frees them
            elif self._pp_size > 1:
                # Freed on decode's release, once every stage's write is done.
                self._released[transfer_id] = req_id
            else:
                self._due[req_id] = send.done
            self._notices.append((send.done, pair, transfer_id))
            logger.info(
                "compass: chunked KV transfer %s, %d writes, %d blocks, from %r "
                "to %r simulated s%s",
                req_id,
                len(send.writes),
                sum(w[2] for w in send.writes),
                send.writes[0][0] if send.writes else send.done,
                send.done,
                (
                    f", queued {send.clamped:.6f} s behind writes decided before"
                    if send.clamped
                    else ""
                ),
            )
        for c, pair, transfer_id in self._notices:
            sock = self._done_socks.get(pair)
            if sock is None:
                raise UnboundSeam(
                    f"no kv_write_done channel to {pair}: the run declares none, "
                    "so a chunked transfer cannot tell decode its write is done"
                )
            at = max(c, self._rt.now) + self._latency_s
            sock.send(pickle.dumps((transfer_id, at)), at=at)
        self._notices.clear()

    def _heard(self) -> None:
        """Decode: each write-done notice released so far: its request is
        ready once every stage's is in, at the latest's arrival; a chunked
        one's first token is the prompt's last."""
        for sock in self._done_socks.values() if not self.is_producer else ():
            while sock.poll(0):
                transfer_id, at = pickle.loads(sock.recv())
                held = self._listening.get(transfer_id)
                if held is None:
                    continue
                seq, left, latest = held
                latest = max(latest, at)
                if left > 1:
                    self._listening[transfer_id] = [seq, left - 1, latest]
                    continue
                del self._listening[transfer_id]
                params = seq.kv_transfer_params
                if params.get("chunked_transfer") or self._serve is None:
                    params.setdefault("first_token_id", int(seq.prompt_token_ids[-1]))
                    params.setdefault("draft_token_ids", [])
                self._due[seq.id] = latest
                if params.get("remote_pp_size", 1) > 1:
                    # Mooncake's release: the head may reuse its page table.
                    self._send(
                        params, "release", max(latest, self._rt.now) + self._latency_s
                    )

    @property
    def supports_pd_admission(self) -> bool:
        """Decode admits a receive under ``pd_admission`` as Mooncake's
        consumer does (`PdAdmissionController`): this connector's decode side
        receives the range `pd_receive_block_offset` names."""
        return not self.is_producer

    def pd_receive_block_offset(self, seq, num_blocks, num_cached_blocks):
        """The first block of `seq`'s receive, which `pd_admission` charges up
        to `num_blocks`, or None where it receives nothing: Mooncake's rule
        (`_receive_block_offset`). A local prefix of `num_cached_blocks` is
        skipped where the producer's pages line up with this side's
        (`_pages_line_up`, as `update_state_after_alloc` skips it) and a
        legacy transfer's source holds more blocks than the prefix; a prefix
        that is the whole prompt is received whole."""
        params = seq.kv_transfer_params or {}
        if self.is_producer or not params.get("do_remote_prefill"):
            return None
        if seq.has_per_req_cache:
            raise ValueError("PD admission supports paged KV receives only")
        cached = num_cached_blocks if self._pages_line_up(params) else 0
        sources = len(params.get("remote_block_ids") or [])
        if (
            cached < 0
            or cached >= num_blocks
            or (not params.get("chunked_transfer") and cached >= sources)
        ):
            return 0
        return cached

    def should_defer_free(self, seq) -> bool:
        return str(seq.id) in self._awaiting_send

    def send_finished(self, req_id) -> None:
        self._awaiting_send.discard(str(req_id))

    def abort_parked_send(self, req_id) -> None:
        """Mooncake's abort of a claimed request: a write request taken by now,
        as Mooncake's listener takes one on arrival, reports when it would
        have; with none, the send is done now."""
        self._take_write_requests()
        self._drop_claim(req_id, self._rt.read_clock())

    def _drop_claim(self, req_id, t: float) -> None:
        """A claimed request no write request is taken for is done at `t`, and
        a later write request for it is refused."""
        pending = (
            req_id in self._due or req_id in self._snapshot or req_id in self._extra
        )
        if str(req_id) not in self._awaiting_send or pending:
            return
        self._ready.pop(req_id, None)
        self._aborted.add(req_id)
        self._due[req_id] = t

    def source_blocks_released(self, seq) -> None:
        """No block-lifetime state remains after the send claim is retired."""

    def _write_requests(self):
        """Prefill: each write request released so far, pair by pair; of a
        pair, those a peek read off its socket first (`pd_calls_peek`), so each
        pair's come in the order they were sent."""
        for other, sock in self._socks.items() if self.is_producer else ():
            held = self._peeked.pop(other, None)
            while held:
                yield other, held.pop(0)
            while sock.poll(0):
                yield other, pickle.loads(sock.recv())

    def _take_write_requests(self) -> None:
        """Prefill: time each write request released so far on its link; a
        chunked one opens its request's admission (`admission_ready`).
        `TAKE_ARRIVAL`: across pairs in arrival order (`arrival_merge`)."""
        taken = self._write_requests()
        if getattr(self, "_take_arrival", False):
            taken = arrival_merge(taken)
        for other, (req_id, blocks, a, rank, *chunked) in taken:
            ranks = None
            if chunked and isinstance(chunked[0], tuple):  # COMPASS_KV_WRITE_TASKS: the decode ranks that ask here
                ranks, chunked = chunked[0], []
                if self._tasks is None:
                    raise ValueError(f"decode asks for {req_id!r} rank by rank: set COMPASS_KV_WRITE_TASKS on prefill too")
            if blocks == "release":
                # Decode received every stage's chunked write.
                if (done := self._released.pop(req_id, None)) is not None:
                    self._due[done] = a
                continue
            if chunked and blocks is not None:
                if not self._chunked:
                    raise ValueError(
                        f"a chunked write request for {req_id!r} reached a "
                        "producer without enable_chunked_transfer"
                    )
                self._reads[req_id] = (other, blocks, a)
                continue
            if rank != self._dp_rank:
                raise ValueError(
                    f"the write request for {req_id!r} is for prefill DP rank "
                    f"{rank} and reached rank {self._dp_rank}"
                )
            if blocks is None:
                # Decode finished the request before asking for its write.
                self._drop_claim(req_id, a)
                continue
            if self._serve is not None and (self._stage or (ranks is not None and (other, req_id) in self._groups)):
                # A later stage serves its own layers' writes; the head holds
                # the request's blocks. (On the head too: the request's later ranks, its first ones taken already.)
                self._serve_take(other, req_id, a, blocks, ranks)
                continue
            if req_id in self._aborted:
                # Mooncake refuses it. Decode, which cannot learn that, timed
                # the write on its end of the link, and this end keeps in step;
                # under a stage's serving it waits for this stage's notice.
                if self._serve is not None:
                    self._serve_take(other, req_id, a, blocks, ranks)
                else:
                    self._write(other, None, a, blocks, 0.0)
                logger.info("compass: a write request for aborted %s", req_id)
                continue
            r = self._ready.pop(req_id, None)
            if r is None or r > a:
                raise ValueError(
                    f"the write request for {req_id!r} arrived at {a}, before "
                    f"its prefill finished (at {r}); the router sends a request "
                    "to decode only after prefill has returned"
                )
            if self._serve is not None:
                # Its blocks go back on decode's release, once every stage's
                # notice is in (`_heard`).
                self._released[req_id] = req_id
                self._serve_take(other, req_id, a, blocks, ranks)
                continue
            # Above one stage, decode's write-done notice and its release back.
            release = 2 * self._latency_s if len(self._transfer) > 1 else 0.0
            self._write(other, req_id, a, blocks, release)
            logger.info(
                "compass: KV transfer %s, %d blocks, from %r to %r simulated s",
                req_id,
                blocks,
                a,
                self._due.get(req_id, "a shared NIC's write-done"),
            )

    def process_completions(self, output):
        """Take the write requests released so far; post the ones queued with
        no forward to follow, at width one; report what the clock had reached
        at the previous call.

        Write requests still queued here were queued by a step that
        dispatched no forward: at DP width one none follows, and the device
        has only the last forward's work to finish."""
        self._take_write_requests()
        if self._jobs or getattr(self, "_pool_waiting", ()):
            self._serve_settle(self._rt.now)
        if self._queued and not self._dummies:
            self._post(self._device_end)
        elif self._queued and self._polled_queued:
            # A second poll and still no dummy: no rank of the group had a
            # forward to run, so none follows, and the device is idle now.
            self._post(self._device_end)
        self._polled_queued = bool(self._queued)
        if self._behind:  # COMPASS_KV_WRITE_TASKS: a step went by without a forward, so there is none to wait for
            if self._behind_polled:
                self._ask_behind(self._device_end, False)
            self._behind_polled = bool(self._behind)
        # The engine's aggregation keeps one poll in flight, so a poll returns
        # the snapshot the workers took at the previous poll: report that one.
        now = self._rt.read_clock()
        if self._sends or self._notices:
            self._settle_chunked(now)
        if self._done_socks and not self.is_producer:
            self._heard()
        if self._shared:
            self._settle(now)
        reached = [req_id for req_id, t in self._due.items() if t <= now]
        for req_id in reached:
            del self._due[req_id]
        if self.is_producer or self._recv_polls <= 1:
            done, self._snapshot = self._snapshot, reached
        else:
            # `RECV_POLLS`: a receive reported that many polls after the first
            # that reached it, the older snapshots held in `_held`.
            done = self._snapshot
            self._held.append(reached)
            self._snapshot = self._held.pop(0) if len(self._held) > self._recv_polls - 1 else []
        if self.is_producer:
            output.finished_sending.update(done)
        else:
            output.finished_recving.update(done)
        return output

    def has_pending_work(self) -> bool:
        """Keeps an idle decode engine polling until its parked requests are ready.

        A later stage that serves its writes runs no step loop's poll: its
        idle loop asks this at each pass, so it takes its write requests and
        decides its writes here too (`_serve_poll`)."""
        if self._serve is not None and self._stage and self.is_producer:
            self._serve_poll()
        return bool(
            self._due
            or self._snapshot
            or any(self._held)
            or self._queued
            or self._sends
            or self._notices
            or self._listening
            or self._released
            # A chunked request's write request is in: its admission is due.
            or bool(self._reads)
            or any(nic.busy() for nic in self._nics.values())
            or self._jobs
            or bool(getattr(self, "_pool_waiting", ()))
        )

    def quiet_until(self, now: float) -> float:
        """When a KV poll may first find anything to do here, were no message to
        come (`LPRuntime.quiet`): a transfer's report due; ``now`` while
        anything else waits on the clock (`CLOCK_WORK`), a NIC's writes, or a
        serving stage's fluid holds a call (`CALL_NIC_PS`: on the wire, asked
        and not yet posted, or through and not yet back, `send_card`). It reads
        no socket: a message released ends the wait, and the poll after it runs
        (`LPRuntime.dry_from`). (#6223's port: this tree has no failed receive
        reports and no LP fabric; `contention`'s launches, the GIL token's
        segments, the launch heads and `host_rest` are priced at a forward,
        which no idle poll runs, and a serving stage's transfers in service
        keep it at ``now`` through `_jobs`.)"""
        nic = getattr(self, "_nic", None)
        if (
            any(getattr(self, name, None) for name in CLOCK_WORK)
            or any(getattr(self, "_held", ()))
            or any(nic.busy() for nic in getattr(self, "_nics", {}).values())
            or (nic is not None and (nic.flows or nic.pend or getattr(nic, "back", None)))
        ):
            return now
        return min(getattr(self, "_due", {}).values(), default=math.inf)

    def dry_sig(self) -> tuple:
        """`COMPASS_DRY_POLL_CHECK` (`run.skip_dry_polls`): what an idle KV poll
        would change here were it to find work: the sizes of the clock work and
        of the reports due."""
        nic = getattr(self, "_nic", None)
        return (
            *(len(getattr(self, name, None) or ()) for name in CLOCK_WORK),
            len(getattr(self, "_held", ()) or ()),
            len(getattr(self, "_due", {})),
            None if nic is None else (len(nic.flows), len(nic.pend), len(getattr(nic, "back", None) or ())),
        )

    def skipped(self, t: float) -> None:
        """A KV poll passed at `t` would have kept nothing here."""

    # -- a stage's serving of its own writes (the link's `ServeModel`) --------

    def served_forward(self, window) -> None:
        """A serving stage's forward returned: its launch and device run,
        `window` (`HostDeviceRecurrence.window`), join the stage's queue, and
        its writes are decided up to now. The last stage keeps no queue: on
        MiniMax-M3.1's CAL record (#3720) its writes moved at the link's pace
        however far its host had run ahead (49 GB in 0.67 s at c120, where
        the middle stages' took 9.3 s), so its calls wait for no forward."""
        if window is not None and self._stage < self._pp_size - 1:
            self._queue.add(*window)
        if getattr(self, "_serial", None) is not None and window is not None and window[0] > self._serial_l0:
            # COMPASS_KV_SERIAL_SLOTS: a forward not seen at its price joins now (counted, logged).
            self._serial_late += 1
            logger.warning("compass: KV serial slots, stage %d: a forward at %r not seen at its price", self._stage, window[0])
            self._serial_add(tuple(window)[:4])
        if self._stage:
            self._serve_poll()
        elif self._jobs or getattr(self, "_pool_waiting", ()):
            self._serve_settle(self._rt.now)

    def _serial_add(self, window) -> None:
        """`SERIAL_SLOTS`: a forward joins the stage's complete-view timeline."""
        self._serial_tl.add(*window)
        self._serial_l0 = window[0]
        if getattr(self, "_notice", False):  # the earliest launch since the stop was projected (`Projection.holds`)
            _input_seen(self, window[0])

    def serial_priced(self, reply) -> None:
        """`SERIAL_SLOTS`: this stage's forward is priced: it joins the stage's
        timeline, and the stage takes its write requests (a later stage) and
        decides its writes up to the forward's return, where no forward of the
        stage launches before it, each notice leaving no earlier than now."""
        from atom.compass.kv.stage_stream import window_of

        window = window_of(reply)
        if window is None or window[0] <= self._serial_l0:
            return
        self._serial_add(window)
        now = self._rt.now
        if getattr(self, "_gil", None) is not None:  # COMPASS_HOST_GIL_TOKEN: the launch, checked once realized
            self._gil.priced(window, now)
        if getattr(self, "_heads", None) is not None:  # COMPASS_HOST_LAUNCH_HEADS: the launch, checked once settled
            self._heads.priced(window, now)
        horizon = now + reply.predicted_s + (getattr(reply, "out_s", None) or 0.0)
        if self._stage:
            self._take_write_requests()
        if getattr(self, "_nic", None) is not None:
            # COMPASS_KV_CALL_NIC_PS: the fluid decides nothing ahead of what the stage knows -- run to the
            # forward's horizon, a write request taken at a later stop would join it late; NOTICE_AT_DONE's
            # stops (every serve_gather + c0 inside a TAR, and at the projected ends) decide the rest on time.
            horizon = None
        if self._jobs or self._pool_waiting:
            SimulatedKVConnectorScheduler._serve_settle(self, now, horizon)

    def _state(self) -> tuple:
        """`NOTICE_AT_DONE`: what a projection depends on that a decision, a
        take or a forward's price changes."""
        state = (
            len(self._jobs),
            len(self._pool_waiting),
            sum(c for job, *_ in self._jobs for c in job.calls),
            self._serial_l0,
        )
        nic = getattr(self, "_nic", None)  # COMPASS_KV_CALL_NIC_PS: the fluid's run and posts too
        if nic is not None and nic.launches:  # `contention`: the launch its projected gaps meet
            state += (nic.launches[-1][1],)
        return state if nic is None else state + (nic.tl, nic.seq, len(nic.gets), len(nic.puts), len(nic.pend))

    def _next_stop(self) -> float:
        """`NOTICE_AT_DONE` (`LPRuntime.stop_fn`): the earliest end past now of
        a transfer this stage has started, were nothing new to come, or with
        write requests waiting for the send pool, of a write (`transfer.
        first_done`); ``inf`` with none. Projected again only once the clock
        passed it, or a decision, a take or a price changed the stage's state
        and a projection could then give another (`transfer.Projection.holds`:
        on the fluid, the stage's own decisions since leave it as it was).
        With `STOP_CHECK`, a kept stop is projected again all the same and
        must be the one kept."""
        now, state = self._rt.now, SimulatedKVConnectorScheduler._state(self)
        proj = getattr(self, "_stop_proj", None)
        changed = state != self._stop_of
        if (
            self._stop_at is None
            or self._stop_at <= now
            or changed
            and not (proj is not None and proj.holds(now, self._stop_new, bool(self._pool_waiting)))
        ):
            jobs = [job for job, *_ in self._jobs if job.done is None]
            seen: list = []
            self._stop_at = (
                first_done(jobs, now, self._call_law, self._call_gap, self._call_nic, self._wire, self._wspans,
                           self._pool_cap, writes=bool(self._pool_waiting), ps=getattr(self, "_nic", None), seen=seen)
                if jobs
                else math.inf
            )
            self._stop_proj, self._stop_new = (seen[0] if seen else None), math.inf
            if getattr(self, "_stop_check", False):
                self._stop_counts[1] += 1
        elif changed and getattr(self, "_stop_check", False):
            jobs = [job for job, *_ in self._jobs if job.done is None]
            again = (
                first_done(jobs, now, self._call_law, self._call_gap, self._call_nic, self._wire, self._wspans,
                           self._pool_cap, writes=bool(self._pool_waiting), ps=getattr(self, "_nic", None))
                if jobs
                else math.inf
            )
            if again != self._stop_at:
                raise RuntimeError(
                    f"{STOP_CHECK}: stage {self._stage} kept the stop {self._stop_at!r} at {now!r}, projected again "
                    f"{again!r} ({proj!r}, earliest new input {self._stop_new!r})"
                )
            self._stop_counts[0] += 1
            n = self._stop_counts[0]
            if n in (1, 10, 100) or n % 1000 == 0:
                self._stop_check_told(f"at {now!r} simulated s")
        self._stop_of = state
        if self._tasks is not None:  # COMPASS_KV_WRITE_TASKS: and the next request its listener takes
            return min(self._stop_at, next((w[2] for w in self._pool_waiting if w[2] > now), math.inf))
        return self._stop_at

    def _stop_check_told(self, when: str) -> None:
        """`STOP_CHECK`: log the kept stops and notes (`KeptNote`) checked equal and the projections made so far."""
        kept, made = self._stop_counts
        logger.info("compass: KV stop check, stage %d, %s: %d kept stops checked equal, %d projections made", self._stage,
                    when, kept, made)
        kept, made = self._note_counts
        logger.info("compass: KV note check, stage %d, %s: %d kept notes checked equal, %d projections made", self._stage,
                    when, kept, made)

    def _at_stop(self, now: float) -> None:
        """`NOTICE_AT_DONE` (`LPRuntime.on_stop`): take the write requests
        released so far, as Mooncake's listener thread does on each, and decide
        the stage's writes up to `now`, each notice leaving no earlier."""
        self._stops[0] += 1
        self._take_write_requests()
        if self._jobs or self._pool_waiting:
            SimulatedKVConnectorScheduler._serve_settle(self, now)

    def _serve_poll(self) -> None:
        """A later stage: take its write requests, then decide its writes."""
        self._take_write_requests()
        if self._jobs or getattr(self, "_pool_waiting", ()):
            self._serve_settle(self._rt.now)

    def _tasks_take(self, pair, transfer_id, a: float, blocks: int, ranks) -> None:
        """`write_tasks.WRITE_TASKS`: the requests of decode's `ranks` for one transfer arrived at `a`: the listener takes them
        one by one (`WriteTasks.receipts`), and each waits for a thread of its own from then on."""
        cls, now = SimulatedKVConnectorScheduler, self._rt.now
        if (pair, transfer_id) not in self._groups:
            self._groups[pair, transfer_id] = Group(self._serve.writes)
        first = max(a, self._taken + self._tasks.receipt_s)
        if first < now:
            cls._serve_settle(self, now, first)
        m, _ = self.contention_at(first)
        k = max(1, m) + self._nic.launching(first)
        for rank, t in zip(ranks, self._tasks.receipts(a, self._taken, len(ranks), self._nic.hc, k)):
            self._pool_waiting.append((pair, transfer_id, t, blocks, rank))
            self._taken = t
            if t < now:  # started before anything past it is decided, as the writes beside it meet it from then on
                cls._serve_settle(self, now, t)
        cls._serve_settle(self, now)

    def _serve_take(self, pair, transfer_id, a: float, blocks: int, ranks=None) -> None:
        """This stage serves its layers' share of a write of `blocks` that
        arrived at `a` from decode rank pair `pair`; with `ranks`, those decode
        ranks' writes of it (`_tasks_take`)."""
        if self._tasks is not None:
            if ranks is None:
                raise ValueError(f"decode asks for {transfer_id!r} on one request: set COMPASS_KV_WRITE_TASKS on decode too")
            self._tasks_take(pair, transfer_id, a, blocks, ranks)
            return
        gil = getattr(self, "_gil", None)
        if gil is not None:  # COMPASS_HOST_GIL_TOKEN: the listener takes its write requests, one a write
            per = self._transfer[self._stage].bytes_moved(blocks) / self._serve.writes
            gil.arrival(a, self._serve.calls(per), self._serve.writes)
        if getattr(self, "_pool_cap", None) is not None:  # COMPASS_KV_SEND_POOL
            self._pool_waiting.append((pair, transfer_id, a, blocks))
            if getattr(self, "_nic", None) is not None and self._nic.hc is not None and a < self._rt.now:
                # `contention`: started before anything past its arrival is decided, as the writes beside it meet it from then on.
                SimulatedKVConnectorScheduler._serve_settle(self, self._rt.now, a)
            SimulatedKVConnectorScheduler._serve_settle(self, self._rt.now)
            return
        nbytes = self._transfer[self._stage].bytes_moved(blocks)
        job = StageServe(self._serve, a, nbytes)
        if pd_calls_on():
            job.log = self._calls
        self._jobs.append((job, pair, transfer_id, blocks))
        self._serve_settle(self._rt.now)

    def pd_calls(self, now: float) -> list:
        """This serving stage's calls in flight at `now` or later, each
        ``(start, end)``: the logged ones, the ended ones forgotten, then the
        ones its writes have asked by ``now + PD_CALLS_AHEAD_S`` and it has not
        decided (`HOST_LAUNCH_PD`), nothing decided by reading them."""
        self._calls[:] = [c for c in self._calls if c[1] > now]
        ahead = [
            c
            for job, *_ in self._jobs
            for c in job.spans_ahead(now + PD_CALLS_AHEAD_S, self._queue)
            if c[1] > now
        ]
        return list(self._calls) + ahead

    def pd_tasks(self, now: float) -> list:
        """This serving stage's write tasks in service at `now` or later, each
        ``(start, end, tasks)``: the transfers decided and not yet ended, the
        ended ones forgotten, then the ones not yet decided, to ``inf``
        (`HOST_LAUNCH_POOL`); nothing is decided by reading them."""
        self._tasks_ended[:] = [t for t in self._tasks_ended if t[1] > now]
        if getattr(self, "_serial", None) is not None:  # COMPASS_KV_SERIAL_SLOTS: each write until its own end
            return list(self._tasks_ended) + [(job.a, math.inf, 1) for job, *_ in self._jobs for _ in job.open_asks()]
        return list(self._tasks_ended) + [(job.a, math.inf, job.serve.writes) for job, *_ in self._jobs]

    def launch_starts_since(self, t: float) -> list:
        """`launch_run.LAUNCH_RUN`: this stage's write starts that stop a launch at `t` or later; the earlier ones are forgotten."""
        self._lr_starts[:] = [s for s in self._lr_starts if s > t - self._lr.tau_s]
        return list(self._lr_starts)

    def _in_service(self, t: float) -> tuple:
        """`contention`: at `t`, this stage's write tasks in service, its calls on the wire, its writes waiting for the device."""
        live = sum(1 for job, *_ in self._jobs if job.a <= t for w in job.writes if w[1] > 0)
        return min(self._pool_cap, live + self._wspans.count(t)), self._nic.on_wire(t), self._nic.idle.count(t)

    def contention_at(self, t: float) -> tuple:
        """`contention`: the writes that take the main thread's time at `t`, and the calls on the wire."""
        w, r, idle = self._in_service(t)
        r = min(r, w)
        return max(0, w - r - idle), r

    def contention_cuts(self, t: float) -> list:
        """`contention`: the instants past `t` at which `contention_at` changes, as far as decided."""
        nic = self._nic
        return [x for wire in (self._wspans, nic.ended, nic.idle) for x in wire.after(t)] + [
            x for x in [f[2] for f in nic.flows.values()] + [job.a for job, *_ in self._jobs] if x > t
        ]

    def _contention_heads(self, job, t: float) -> None:
        """`contention`: a transfer starts its writes at `t`, one after the other: each one's first ask lies its head after."""
        (w, r, idle), hc, launching = self._in_service(t), self._nic.hc, self._nic.launching(t)
        for j, x in enumerate(job.writes):
            x[0] += hc.head(job.n, max(1, min(self._pool_cap, w + j + 1) - r - idle) + launching)

    def _writes_in_service(self, t: float) -> int:
        """`gil_token.BY_TASKS`: this serving stage's write tasks in service at `t`: started at or before it and not
        ended by it (a write not yet decided is open)."""
        return sum(1 for s, e in self._v4 if s <= t < e)

    def pd_heads(self, now: float) -> tuple:
        """`launch_heads.HEADS`: the heads a forward called at `now` is handed (`launch_heads.HeadTrace.hand`): the
        transfers started, the waiting write requests' FIFO starts on the send workers free at `now` (a busy
        worker's end is not projected), and the write requests released to this stage and not yet taken, each
        transfer once at its arrival (read off their sockets into `_peeked` as `pd_calls_peek` does: the next take
        reads them first, in each pair's order); nothing is taken or decided by reading them."""
        projected = []
        if self._heads.shift == 0.0 and getattr(self, "is_producer", False):
            for other, sock in getattr(self, "_socks", {}).items():
                while sock.poll(0):
                    self._peeked.setdefault(other, []).append(pickle.loads(sock.recv()))
            seen = set()
            for held in getattr(self, "_peeked", {}).values():
                for req_id, blocks, a, rank, *chunked in held:
                    if blocks is None or blocks == "release" or chunked or rank != self._dp_rank or req_id in seen:
                        continue
                    seen.add(req_id)
                    projected.append(max(float(a), now))
        if self._pool_waiting and self._heads.shift == 0.0:

            class _Starts:
                def start(self, t, calls, writes):
                    projected.append(t)

            ends = self._serial.ends
            free = list(ends) + [-math.inf] * (self._pool_cap - len(ends))
            project_starts(_Starts(), list(self._pool_waiting), free, self._pool_floor, now, now + 2.0,
                           lambda blocks: 1, self._serve.writes)
        return self._heads.hand(now, projected)

    def pd_calls_peek(self, now: float) -> list:
        """`pd_calls`, and the calls of the write requests released to this
        serving stage by `now` and not yet taken, each as a lone `StageServe`
        of its arrival would decide them by ``now + PD_CALLS_AHEAD_S`` on the
        stage's queue (`LAUNCH_PD_PEEK`, `HOST_LAUNCH_PA`). The requests are read off their
        sockets into `_peeked`, which the next take reads first, in each pair's
        order; nothing is taken or decided, so the serving is as before."""
        out = self.pd_calls(now)
        if self._serve is None or not self.is_producer:
            return out
        for other, sock in self._socks.items():
            while sock.poll(0):
                self._peeked.setdefault(other, []).append(pickle.loads(sock.recv()))
        for held in self._peeked.values():
            for req_id, blocks, a, rank, *chunked in held:
                if blocks is None or blocks == "release" or chunked or rank != self._dp_rank:
                    continue  # no serving: a drop, a release, a chunked read, or refused at the take
                job = StageServe(self._serve, a, self._transfer[self._stage].bytes_moved(blocks))
                out += [c for c in job.spans_ahead(now + PD_CALLS_AHEAD_S, self._queue) if c[1] > now]
        return out

    def gil_busy(self, now: float) -> tuple:
        """`gil_token.GIL_TOKEN`: ``(horizon, segments)`` for a forward called at `now`, each ``(start, end)``: the
        realized busy segments a launch from now on can meet and, on copies, those of the stage's undecided calls
        (`transfer.project_gil`) and of its waiting write requests' starts on the workers those calls free
        (`gil_token.project_starts`), up to ``horizon = now + ahead_s``; nothing is decided by reading them."""
        gil = self._gil
        gil.tick(now)
        horizon = now + gil.law.ahead_s
        proj = Segments(gil.law, gil.listener, gil.last, inservice=gil.inservice)
        jobs = [job for job, *_ in self._jobs if job.done is None]
        if jobs:
            project_gil(jobs, horizon, self._call_law, self._call_gap, self._wspans, self._pool_cap, self._nic, proj)
        if self._pool_waiting:
            ends = self._serial.ends
            free = [e if e != math.inf else proj.ends.get(i, math.inf) for i, e in enumerate(ends)]
            free += [-math.inf] * (self._pool_cap - len(ends))
            moved, writes = self._transfer[self._stage].bytes_moved, self._serve.writes
            project_starts(proj, list(self._pool_waiting), free, self._pool_floor, now, horizon,
                           lambda blocks: self._serve.calls(moved(blocks) / writes), writes)
        segs = tuple(sorted(gil.realized(now) + [(s, e) for s, e, _ in proj.segs]))
        gil.handed_to(now, horizon, segs)
        if gil.law.h_per_wall > 0:  # h(k): and the helpers' walls, realized and projected
            return horizon, segs, tuple(sorted(gil.realized_walls(now) + [(s, e) for s, e, _ in proj.walls]))
        return horizon, segs

    def _serve_settle(self, now: float, horizon: float | None = None) -> None:
        """Decide this stage's writes up to `now` (`_serve_decide`); under
        `SEND_POOL`, start the waiting write requests the pool now admits
        (`_pool_start`) and decide those too, until none starts. `SERIAL_SLOTS`
        at a forward's price: the calls asked before `horizon`."""
        cls = SimulatedKVConnectorScheduler
        cls._serve_decide(self, now, horizon)
        while getattr(self, "_pool_cap", None) is not None and cls._pool_start(self, now):
            cls._serve_decide(self, now, horizon)

    def _pool_start(self, now: float) -> bool:
        """`SEND_POOL`: start the waiting write requests in arrival order as
        `transfer.pool_starts` admits them, each a `StageServe` from its start;
        True if any started."""
        serial = getattr(self, "_serial", None)
        if serial is not None:  # COMPASS_KV_SERIAL_SLOTS: each write until its own end
            asks = [e for job, *_ in self._jobs for e in job.open_asks()]
            held, bound = len(asks), min(asks, default=math.inf)
        else:
            undecided = [job for job, *_ in self._jobs if job.done is None]
            held = sum(job.serve.writes for job in undecided)
            bound = min((job.next_ask() for job in undecided), default=math.inf)
        serve = self._serve if self._tasks is None else self._one  # COMPASS_KV_WRITE_TASKS: a rank's write, one task
        starts, self._pool_floor = pool_starts(
            [(w[2], w) for w in self._pool_waiting],
            self._pool_cap,
            serve.writes,
            held,
            bound,
            self._pool_ends,
            self._pool_floor,
            strict=serial is not None,
        )
        for (pair, transfer_id, a, blocks, *rank), t, busy in starts:
            self._pool_waiting.popleft()
            nbytes = self._transfer[self._stage].bytes_moved(blocks)
            if serial is not None:
                workers, created = serial.take(t, serve.writes)
                for i in created:
                    logger.info("compass: KV send worker %d created, stage %d, at %r simulated s", i, self._stage, t)
                job = SerialServe(
                    serve,
                    t,
                    nbytes if not rank else nbytes / self._serve.writes,
                    workers,
                    SERIAL_WORKERS,
                    self._serial_tl.launched,
                )
                job.first = rank[0] if rank else 0
            else:
                job = StageServe(self._serve, t, nbytes)
            if pd_calls_on():
                job.log = self._calls
            if getattr(self, "_lr", None) is not None:  # COMPASS_HOST_LAUNCH_RUN: a write start stops the launch
                self._lr_starts += self._lr.starts(t, serve.writes)
            if serial is not None and getattr(self, "_hh", None) is not None:  # COMPASS_KV_HELPER_HOST: the law, B per write
                job.hh, job.hh_b = self._hh, [0.0] * len(job.writes)
                if self._nic is not None and self._nic.hc is not None:
                    self._contention_heads(job, t)
            if getattr(self, "_gil", None) is not None:  # COMPASS_HOST_GIL_TOKEN: its writes' heads from its start
                job.gil = self._gil
                self._gil.start(t, job.n, len(job.writes))
            if getattr(self, "_v4", None) is not None:  # COMPASS_HOST_GIL_BY_TASKS: its writes in service from t
                self._v4[:] = [e for e in self._v4 if e[1] > now - 2.0]
                for j in range(len(job.writes)):
                    e = [t, math.inf]
                    self._v4.append(e)
                    self._v4_of[(id(job), j)] = e
            if getattr(self, "_heads", None) is not None:  # COMPASS_HOST_LAUNCH_HEADS: a transfer's head
                self._heads.start(t)
            self._jobs.append((job, pair, transfer_id, blocks))
            if getattr(self, "_notice", False):  # a projected stop never saw it
                _input_seen(self, -math.inf)
            logger.info(
                "compass: KV send pool, stage %d: transfer %s arrived at %r, "
                "started at %r simulated s, %d of %d tasks",
                self._stage,
                transfer_id,
                a,
                t,
                busy,
                self._pool_cap,
            )
        self._pool_ends = [e for e in self._pool_ends if e[0] > self._pool_floor]
        return bool(starts)

    def _serve_decide(self, now: float, horizon: float | None = None) -> None:
        """Decide this stage's writes up to `now`; each whose last call is
        decided is done then, and its notice leaves for decode, to arrive
        the write-done latency after, no earlier than that after now.
        `SERIAL_SLOTS`: each write's worker waits from the write's own end; at
        a forward's price, the calls asked before `horizon`."""
        left = []
        shared = share_nic()
        serial = getattr(self, "_serial", None)
        if shared:
            # Opt-in: the stage's transfers share its NIC (`settle_shared`); a
            # transfer let go once its last call was decided counts until it ends.
            settle_shared([job for job, *_ in self._jobs], now, self._queue, self._ended)
        calls = getattr(self, "_call_law", None) if serial is not None else None
        if calls is not None:
            # COMPASS_KV_CALL_GAP / COMPASS_KV_CALL_NIC_SHARE: the stage's calls across its writes, in post order
            # (`settle_serial`); each job's `advance` below then finds them decided.
            nic = getattr(self, "_nic", None)
            if not self._call_said:
                self._call_said = True
                logger.info(
                    "compass: KV call law, stage %d: gap %s, NIC share %s, %r",
                    self._stage,
                    self._call_gap,
                    self._call_nic,
                    calls,
                )
                if nic is not None:
                    logger.info("compass: KV call NIC fair share, stage %d: %r", self._stage, nic.law)
            if nic is not None:  # COMPASS_KV_CALL_NIC_PS: the fluid decides, in time order
                settle_ps(
                    [job for job, *_ in self._jobs],
                    now if horizon is None else horizon,
                    horizon is not None,
                    calls,
                    self._call_gap,
                    nic,
                    self._wspans,
                    self._pool_cap,
                )
            else:
                settle_serial(
                    [job for job, *_ in self._jobs],
                    now if horizon is None else horizon,
                    horizon is not None,
                    calls,
                    self._call_gap,
                    self._call_nic,
                    self._wire,
                    self._wspans,
                    self._pool_cap,
                )
        for job, pair, transfer_id, blocks in self._jobs:
            if serial is not None:  # COMPASS_KV_SERIAL_SLOTS
                c = job.advance(now if horizon is None else horizon, None, before=horizon is not None)
                for j, end in job.ended():
                    serial.free(job.workers[j], end)
                    if getattr(self, "_v4", None) is not None:  # COMPASS_HOST_GIL_BY_TASKS: the write's end
                        e = self._v4_of.pop((id(job), j), None)
                        if e is not None:
                            e[1] = end
                    self._pool_ends.append((end, 1))
                    if launch_pool_on():
                        self._tasks_ended.append((job.a, end, 1))
                    logger.info(
                        "compass: KV serial slot, stage %d: transfer %s write %d on worker %d%s, from %r to %r "
                        "simulated s, %d calls, %d long gaps, waited %r s",
                        self._stage,
                        transfer_id,
                        job.first + j,
                        job.workers[j],
                        " (serialized)" if job.serial[j] else "",
                        job.a,
                        end,
                        job.calls[j],
                        job.long[j],
                        job.waited[j],
                    )
                    if calls is not None:
                        logger.info(
                            "compass: KV call law, stage %d: transfer %s write %d, %d calls, gaps %r s, "
                            "tasks at gaps %d, calls on the NIC %d",
                            self._stage,
                            transfer_id,
                            job.first + j,
                            job.calls[j],
                            job.gapped[j],
                            job.wsum[j],
                            job.nsum[j],
                        )
            else:
                c = job.advance(now, self._queue)
            if c is None:
                left.append((job, pair, transfer_id, blocks))
                continue
            if shared:
                self._ended.append(c)
            if launch_pool_on() and serial is None:
                self._tasks_ended.append((job.a, c, job.serve.writes))
            if getattr(self, "_pool_cap", None) is not None and serial is None:  # COMPASS_KV_SEND_POOL
                self._pool_ends.append((c, job.serve.writes))
            sock = self._done_socks.get(pair)
            if sock is None:
                raise UnboundSeam(
                    f"no kv_write_done channel to {pair}: a serving stage cannot "
                    "tell decode its write is done"
                )
            if getattr(job, "hh", None) is not None:  # COMPASS_KV_HELPER_HOST: the write-done leaves before the tail's B
                c_n = job.notice_at()
            else:
                c_n = c
            started = job.a
            if self._tasks is not None:  # COMPASS_KV_WRITE_TASKS: the stage's notice leaves with its last write
                group = self._groups[pair, transfer_id]
                if not group.ended(job.a, c, c_n):
                    continue
                del self._groups[pair, transfer_id]
                started, c, c_n = group.start, group.end, group.notice
            at = max(c_n, now) + self._latency_s
            sock.send(pickle.dumps((transfer_id, at)), at=at)
            if serial is not None:
                logger.info(
                    "compass: KV write-done, stage %d: transfer %s done at %r, sent at %r, decided at %r simulated s",
                    self._stage,
                    transfer_id,
                    c_n,
                    max(c_n, now),
                    now,
                )
            logger.info(
                "compass: KV transfer %s served on stage %d, %d blocks, from %r "
                "to %r simulated s",
                transfer_id,
                self._stage,
                blocks,
                started,
                c,
            )
        self._jobs = left
        if shared:
            # A later ask comes no earlier than the earliest undecided call, or a
            # write request's arrival, taken within `SERVE_HORIZON_S` of now.
            floor = min((job.next_ask() for job, *_ in left), default=now)
            self._ended = [c for c in self._ended if c > min(floor, now) - SERVE_HORIZON_S]
        # A write request is taken at a poll after its arrival, well within
        # `SERVE_HORIZON_S`: its asks read no forward launched before that.
        self._queue.forget_before(
            min((job.next_ask() for job, *_ in left), default=now) - SERVE_HORIZON_S
        )
        if serial is not None:
            self._serial_tl.forget_before(
                min((job.next_ask() for job, *_ in left), default=now) - SERVE_HORIZON_S
            )
        if calls is not None:
            floor = min(min((job.next_ask() for job, *_ in left), default=now), now) - SERVE_HORIZON_S
            self._wire.forget_before(floor)
            self._wspans.forget_before(floor)
            if getattr(self, "_nic", None) is not None:
                if floor > self._nic.tl and getattr(self, "_notice", False):  # the fluid runs on from tl, through this
                    _input_seen(self, -math.inf)
                self._nic.forget_before(floor)
