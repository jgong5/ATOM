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
a callable bound there. A block is one entry of decode's block table,
``block_size x dcp`` tokens under DCP. A TP1 producer's is priced at what it
sends for it to every decode rank (`compass.engines.atom.run._planned_transfer`): to a
TP4 DCP4 decode four of its pages, one a rank, and to a TP4 MLA decode without
DCP four copies of one. A producer above TP1 writes only a decode at its own
TP, one decode rank's block a rank.
Both ends feed the model the same writes in the
same order, so write-done is not a message: both already know its time. The write
request travels over the zmq address at ``kv_transfer_config[WRITE_REQ_KEY]``,
which prefill binds and decode connects to.

Above DP width one, or above one deployment of a side, each decode and
prefill rank pair has its own channel and address, the configured port plus
the pair's index among the run's write-request channels. Decode sends to the
prefill deployment the relayed ``remote_engine_id`` names (`engine_id`), at
the rank its ``dp_rank`` names, and a prefill rank refuses a write request
for another rank. A chunked request the router sends both sides at once reaches decode
before prefill has named itself, so it carries no ``remote_engine_id``: above
one prefill deployment, decode writes to the engine of the prefill frontend
the router LP names, ``compass_prefill``. An early handoff's is relayed from
prefill's answer, which names it.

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
the same NIC cost. Both ends pay the link's setup on a rank pair's first
write, as on its `Link`. One prefill stage only.

Under a run file whose ``fabric`` entry turns the NIC model on
(`compass.engines.atom.kv.fabric`, ``COMPASS_NIC_MODEL=1``), decode posts each write
to LP ``fabric`` as it sends the write request, at the same arrival, and is
ready when LP fabric's answer arrives: the write's last byte, moved among
every write of the run on the NICs, engines and queue pairs it shares, plus
its tail and the notify. Prefill moves its own writes by the same rule in an
engine of its own, so it frees its blocks no later than decode learns of
them. Where only the Store owner model runs, decode keeps its links and posts
each write's bytes on them to LP fabric, for the owners' egress.

Under `copy_contention.RUN_ENV` naming ``write``, a producer adds each write
it times on a rank pair's link, but one for an aborted request, to its
engine's `copy_contention.Board`: the write's bytes over the link from its
start to its last byte, which its forwards then pay for; a shared NIC or
several prefill stages refuse.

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
A request prefill drops before allocating, at its admission timeout or
aborted, retires its transfer: decode's write request for it, in or still to
come, fails, prefill sending a failure notice in place of the write-done, as it
does for a send aborted midway. Decode reports the failed receive
``ATOM_PD_FAILED_WRITE_HOLD_S`` after the notice, and the scheduler aborts it.

In a run whose prefill answers early (``ATOM_PD_EARLY_HANDOFF``, the run
file's ``kv_early_handoff``, which declares each prefill rank's
``early_answer`` channel to its frontend) the same chunked transfer runs from
prefill's own early answer, as on Mooncake's producer. A request the router
asked to answer early (``pd_early_handoff``) allocates once Mooncake's rule
leaves room (`_may_allocate_before_d`), with no admission clock: decode knows
nothing of it yet. Its send (`ChunkedSend.early`) takes the prefill's
publications from its first forward, its pages pinned. When the scheduler
first commits prefill work to it (`note_scheduled_tokens`) its frontend is
told to answer, on that channel; the router relays the answer to decode, and
the reads start once decode's write request is in, the first write taking
every block published by its arrival. A source that leaves before that write
request fails it. One prefill stage only.

Above one prefill stage each stage writes its own layers, as each of
Mooncake's stage workers serves its own reads: the head relays each admitted
chunked request (its transfer id, the write request's arrival and the blocks
to write) in every connector metadata it builds until its own send is done,
which the scheduled batches carry to every stage (`relayed`), a stage opening
each once: a connector-only batch, which runs no forward there, carries none; a stage's `ChunkedSend` reads its forwards' publications onto
its own stage link and sends its own notice on its ``kv_write_done``. Decode is
ready once every stage's notice is in, and tells the head (a release on the
write-request channel), whose blocks are freed then, as Mooncake's head frees
the shared page table on the consumer's release. On a `Link`; a shared NIC is
refused.

Under a link that states a stage's serving (opt-in, `kv_transfer.ServeModel`,
the run file's ``kv_serve``), a pipelined prefill's writes are timed where
they are served, as Mooncake's stage workers serve theirs: decode posts its
write request to every stage, each stage times its own layers' writes on its
own device's queue (`StageServe` on `DeviceQueue`, the windows its forwards
return, `served_forward`) and sends decode a write-done notice on
``kv_write_done`` (prefill to decode, the address at
``kv_transfer_config[WRITE_DONE_KEY]``) once its last call is decided, and
decode is ready once every stage's is in, then tells the head (a release on
the write-request channel), whose blocks are freed then, as Mooncake's head
frees the shared page table on the consumer's release. A later stage, which runs no step loop's poll, takes its write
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

Under ``COMPASS_HOST_LAUNCH_RUN=<law file>`` (opt-in, `contention`, with that
one) such a stage's launches and its send threads are priced on the
interpreter lock they share: the stage's clock runs through each launch, its
writes taken and decided at the same stops, then the worker prices the
forward again with the launch as it ran (`run_launch`).

Under ``COMPASS_KV_SEND_CARD=<law file>`` (opt-in, `send_card`, with that one
and ``COMPASS_KV_CALL_NIC_STORE=1``) such a stage's calls are priced on its card
by what else is on it: the other calls, the rank's Store copies, which
`add_store_windows` plays back beside them, and the threads a call waits
behind to be back.

Under ``COMPASS_HOST_REST=<law file>`` (opt-in, `host_rest`, with
``COMPASS_HOST_LAUNCH_RUN``'s, ``COMPASS_PP_IPC=1`` and ``COMPASS_HOST_QUEUE=1``)
such a stage's host work outside its launches is priced by what its engine did for
the frame, on the lock its launches are priced on, and the clock of the last stage
runs through what it does after a launch.

Under ``COMPASS_KV_WRITE_TASKS=<law file>`` (opt-in, `write_tasks`, on both sides, on
prefill with ``COMPASS_HOST_LAUNCH_RUN``'s) each decode rank asks for its own write of a
transfer, some of them a step late, and such a stage takes the requests one by one, each
write a task of its own; its notice leaves with the last.

The worker half reports nothing. The engine still builds and polls it.
"""

from __future__ import annotations

import collections
import dataclasses
import itertools
import logging
import math
import os
import pickle
import weakref
from typing import ClassVar

from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from compass.core.switches import switch_on
from compass.cost.json_file import finite
from compass.cost.kv_transfer import Link, TransferModel
from compass.cost.records import engine_id
from compass.engines.atom.kv.contention import LAUNCH_RUN, Contention, launch_run_on
from compass.engines.atom.kv.handoff import transfer_params, whole_number
from compass.engines.atom.kv.host_rest import HOST_REST, HostRest, host_rest_on
from compass.engines.atom.kv.send_card import SEND_CARD, CardLaw, send_card_on
from compass.engines.atom.kv.transfer import (
    CALL_GAP,
    CALL_LAW,
    CALL_NIC_PS,
    GET_NIC,
    CallLaw,
    ChunkedSend,
    DeviceQueue,
    NicPS,
    PSLaw,
    SendWorkers,
    SerialServe,
    SharedNic,
    StageServe,
    Wire,
    call_gap_on,
    call_nic_ps_on,
    chunk_writes,
    first_done,
    get_nic_on,
    pool_starts,
    project_ps,
    settle_ps,
    settle_serial,
)
from compass.engines.atom.kv.write_tasks import (
    RANK_SEED,
    WRITE_TASKS,
    LateRanks,
    RankWrites,
    WriteTasks,
    write_tasks_on,
)

logger = logging.getLogger(__name__)

#: Where the harness binds the priced transfer model, or a callable that
#: returns it once the engine's runner has planned its pool.
TRANSFER_KEY = "compass_transfer"

#: The zmq address the write requests travel over.
WRITE_REQ_KEY = "compass_kv_write_req"

#: The zmq address the write-done notices travel over, from prefill to decode,
#: which binds it: a chunked transfer's, or a serving stage's.
WRITE_DONE_KEY = "compass_kv_write_done"

#: Mooncake's default for ``chunked_admission_timeout_s``.
CHUNKED_ADMISSION_TIMEOUT_S = 300.0

#: How many retired chunked transfer ids a producer remembers, as Mooncake's
#: ``CHUNKED_RETIRED_TRANSFER_LIMIT`` bounds its own.
RETIRED_LIMIT = 1 << 16

#: How far back a serving stage keeps its forwards before its earliest
#: undecided call: a write request is taken well within it of its arrival.
SERVE_HORIZON_S = 5.0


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


#: ``COMPASS_HOST_LAUNCH_POOL=1`` (opt-in; the one switch of the host entry's
#: `compass.engines.atom.runner.overrides.LAUNCH_POOL` term too): the serving
#: stages keep the spans of their transfers decided and not yet ended, and the
#: engine hands each forward the P->D write tasks in service (`pd_tasks`), whose
#: launch the host entry's ``launch_pool`` prices up to the send pool
#: (`send_workers`).
HOST_LAUNCH_POOL = "COMPASS_HOST_LAUNCH_POOL"


def launch_pool_on() -> bool:
    """`HOST_LAUNCH_POOL` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(HOST_LAUNCH_POOL)


#: ``COMPASS_KV_SEND_POOL=1`` (opt-in; unset or 0, nothing changes; #3720):
#: ATOM's P/D producer serves its write requests on a pool of
#: `send_workers` threads (mooncake_connector: ThreadPoolExecutor(max_workers=
#: send_worker_count), each decode peer's write request one task), so a request
#: arriving at a full pool waits for a worker. Under the switch a serving stage
#: holds its write requests in one FIFO, every pair's, and starts a transfer
#: (`StageServe`) once its writes, one task a decode rank, fit under the pool
#: beside the tasks of the transfers started before it and not yet ended
#: (`transfer.pool_starts`); `pd_tasks` counts started ones only. The pool is the deployment's own (`send_pool_cap`); nothing is fitted.
SEND_POOL = "COMPASS_KV_SEND_POOL"


def send_pool_on() -> bool:
    """`SEND_POOL` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(SEND_POOL)


#: ``COMPASS_KV_TAKE_ARRIVAL=1`` (opt-in, with `SEND_POOL`; unset or 0, nothing
#: changes; #3720): ATOM's producer receives every consumer's write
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
    """`TAKE_ARRIVAL` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(TAKE_ARRIVAL)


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
#: changes; #3720): ATOM's send worker gathers each staging slot on its own
#: stream and synchronizes it (mooncake_connector ``_write_staging_slot``:
#: ``gather_units`` under ``torch.cuda.stream(stream)``, ``stream.synchronize()``).
#: ROCm clr maps streams of one priority onto 4 hardware queues
#: (GPU_MAX_HW_QUEUES), the least-referenced in allocation order once 4 exist,
#: and PyTorch hands out its 32-stream pool round robin, each worker taking one
#: at its first transfer: the workers whose stream lands on the compute
#: stream's queue gather behind every kernel queued there. On #3720's CAL
#: (a segment's stage 3) those were workers {0, 6, 10, 14} (`SERIAL_WORKERS`:
#: mean slot sync 529-637 ms a write vs 5-9 ms on the other workers; a
#: permutation test's p < 1e-4). Under the switch a serving stage runs its send pool's
#: threads as CPython does (`transfer.SendWorkers`: created on demand, idle
#: ones FIFO with the drain's tail rotation), `SEND_POOL`'s FIFO hands each write of a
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
#: shares the compute stream's hardware queue (#3720, as that CAL segment measured them).
SERIAL_WORKERS = frozenset({0, 6, 10, 14})


def serial_slots_on() -> bool:
    """`SERIAL_SLOTS` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(SERIAL_SLOTS)


def serial_slots_check(pool_cap, serve, producer: bool) -> bool:
    """`SERIAL_SLOTS`: whether a stage runs it -- a serving producer stage under
    the switch; refused there without `SEND_POOL` or the Store's complete view
    (``COMPASS_STORE_LAUNCHED_QUEUE=1``)."""
    if not (serial_slots_on() and producer and serve is not None):
        return False
    from compass.engines.atom.kv import stage_stream

    if pool_cap is None:
        raise ValueError(f"{SERIAL_SLOTS}=1 hands writes to the send pool's workers: set {SEND_POOL}=1")
    if not stage_stream.launched_queue():
        raise ValueError(
            f"{SERIAL_SLOTS}=1 waits the complete view of a stage's queue: set "
            f"{stage_stream.LAUNCHED_ENV}=1"
        )
    return True


def call_law_check(serial: bool, serve, producer: bool):
    """`transfer.CALL_GAP` (#3720): a serving producer stage's call law
    (`transfer.CallLaw`, from the file `transfer.CALL_LAW` names), None unset,
    on decode or without a stage's serving; refused without `SERIAL_SLOTS`
    running on the stage (its send workers' writes are what it prices) or
    without the law file."""
    if not call_gap_on():
        return None
    if not (producer and serve is not None):
        return None
    if not serial:
        raise ValueError(f"{CALL_GAP} prices the calls of the send workers of {SERIAL_SLOTS}=1: set it")
    path = os.environ.get(CALL_LAW, "")
    if not path:
        raise ValueError(f"{CALL_GAP} reads its law from a file: set {CALL_LAW}")
    return CallLaw.load(path)


#: ``COMPASS_KV_CALL_NIC_STORE=1`` (opt-in, under `transfer.CALL_NIC_PS` and
#: ``COMPASS_STORE_STAGE_STREAM=1``; unset or 0, nothing changes; #3720): each
#: rank's Store get / put windows, as the Store's head decides them on its stage
#: streams, join the fair-share fluid of the serving stage on the rank's NIC
#: (`transfer.NicPS.gets` / ``puts``, weighed by the law's ``call_ps_get_weight`` /
#: ``call_ps_put_weight``): the head's own stage at once, a later stage's with the
#: next Store metadata (`stage_stream.windows_out`), at most a head step late, as
#: the real stage worker learns at the hand-off. A window learned after the fluid
#: ran past its start counts from then on.
CALL_NIC_STORE = "COMPASS_KV_CALL_NIC_STORE"


def call_nic_store_on() -> bool:
    """`CALL_NIC_STORE` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(CALL_NIC_STORE)


def add_store_windows(items) -> None:
    """`CALL_NIC_STORE`: Store windows ``(kind, start, end)`` of the rank on this
    process's serving stages' NIC, onto their fluids; under `send_card.SEND_CARD`
    pieces of its copies, each where the card plays it (`send_card.Played`)."""
    for stage in list(_SERVING):
        nic = getattr(stage, "_nic", None)
        if nic is not None:
            for kind, *span in items:
                if nic.played is not None:
                    span = nic.played.place(kind, *span, nic.tl)
                    if span is None:
                        continue
                    # It may speed the calls up, and `_state` can read as before it.
                    stage._stop_at = None
                (nic.gets if kind == "get" else nic.puts).add(*span)
                if getattr(stage, "_notice", False):  # NOTICE_AT_DONE: the projections read the fluid
                    _input_seen(stage, -math.inf)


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


def _launch_seen(stage) -> None:
    """`contention.LAUNCH_RUN`: a launch that `stage`'s projections read began,
    moved or ended: its projected stop and its kept note (`KeptNote`) go,
    whatever the stage's state and the asks whose wait they read say."""
    stage._stop_at = stage._note = None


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
            else:
                seen: list = []
                ahead = tuple(project_ps(jobs, t + PD_CALLS_AHEAD_S, stage._call_law, stage._call_gap, stage._wspans,
                                         stage._pool_cap, nic, seen=seen))
                if getattr(stage, "_notice", False):
                    stage._note = KeptNote(t, seen[0], ahead)
            return new, ahead
    return None


def ps_law_check(law, serve, producer: bool):
    """`transfer.CALL_NIC_PS` (#3720): a serving producer stage's fair-share NIC
    law (`transfer.PSLaw`, from the file `transfer.CALL_LAW` names), None unset, on
    decode or without a stage's serving; refused without the call gap
    (`transfer.CALL_GAP`, under `SERIAL_SLOTS`: the law prices its send workers'
    calls, the gap spaces them) and without `NOTICE_AT_DONE`, whose stops at a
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
    if not notice_at_done_on():
        raise ValueError(
            f"{CALL_NIC_PS} decides a call's end once its fluid reaches it: set {NOTICE_AT_DONE}=1, so the stage "
            "stops there and the write-done leaves on time"
        )
    return PSLaw.load(os.environ.get(CALL_LAW, ""))


#: ``COMPASS_KV_NOTICE_AT_DONE=1`` (opt-in, under `SERIAL_SLOTS` and the call
#: law; unset or 0, nothing changes; #3720): a serving stage takes each
#: write request at its arrival and decides its calls wherever its clock owner
#: waits, so each write-done notice leaves at its transfer's end (the module's
#: docstring). On MiniMax-M3.1's CAL c120 segments decode had
#: the last write-done 0.3 ms (p50; p90 0.9) after the last RDMA call, where
#: stages under the call law alone, taking and deciding only where their own
#: loop stops, sent it 51 ms late at p90.
NOTICE_AT_DONE = "COMPASS_KV_NOTICE_AT_DONE"


def notice_at_done_on() -> bool:
    """`NOTICE_AT_DONE` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(NOTICE_AT_DONE)


def notice_at_done_check(serial: bool, law, serve, producer: bool) -> bool:
    """`NOTICE_AT_DONE` on a serving producer stage; False unset, on decode or
    with no stage serving. Refused without `SERIAL_SLOTS` and the call law
    (`CALL_GAP`), whose calls it decides."""
    if not notice_at_done_on() or not (producer and serve is not None):
        return False
    if not serial:
        raise ValueError(f"{NOTICE_AT_DONE}=1 decides the calls of {SERIAL_SLOTS}=1's send workers: set it")
    if law is None:
        raise ValueError(f"{NOTICE_AT_DONE}=1 decides the calls of the call law: set {CALL_GAP}")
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
    stage a process, on an LP of its own: a DP group's member asks its group
    step's rounds in one call, which a stop would split. Refused where
    `notice_take_every` is not positive: each TAR round would stop where the
    clock stands."""
    rt = stage._rt
    if rt.stop_fn is not None:
        raise ValueError(f"{NOTICE_AT_DONE}=1: a second serving stage in one process")
    if rt.member is not None:
        raise ValueError(
            f"{NOTICE_AT_DONE}=1 is refused on a DP group's member LP ({rt.me}): it "
            "asks its group step's rounds in one call, and the stops at a "
            "transfer's end would split them"
        )
    every = notice_take_every(stage._serve, stage._call_law)
    if not every > 0:
        raise ValueError(
            f"{NOTICE_AT_DONE}=1 stops a TAR round every serve_gather_s plus the "
            f"call law's call_c0_s, here {every!r} s: each round would stop where "
            "the clock stands; state them positive"
        )
    rt.stop_fn, rt.on_stop = stage._next_stop, stage._at_stop
    rt.stop_every = every


#: `SERIAL_SLOTS`: set once this process's forwards reach its serving stages
#: at their price (`_hook_price`).
_PRICE_HOOKED: list = []


def _hook_price() -> None:
    """`SERIAL_SLOTS`: tell each serving stage of this process of every forward
    reply its engine charges, before the clock advances for it."""
    if _PRICE_HOOKED:
        return
    from compass.engines.atom.kv import stage_stream

    def priced(reply) -> None:
        if getattr(reply, "device_window", None) is not None and getattr(reply, "predicted_s", None) is not None:
            for stage in list(_SERVING):
                if getattr(stage, "_serial", None) is not None:
                    stage.serial_priced(reply)

    stage_stream.PRICE_HOOKS.insert(0, priced)  # `stage_stream.on_reply` runs it
    _PRICE_HOOKED.append(priced)


def pd_tasks(now: float) -> tuple:
    """The P->D write tasks of this process's serving stages in service at
    `now` or later, each ``(start, end, tasks)``: a transfer from its write
    request's arrival to its last call's end (``inf`` while not decided), one
    task a decode rank it writes (the serve model's ``writes``, decode's TP:
    one write request a consumer worker, each one task of ATOM's send pool)
    (`HOST_LAUNCH_POOL`)."""
    return tuple(t for stage in list(_SERVING) for t in stage.pd_tasks(now))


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


def refuse_unserved_switches() -> None:
    """Refuse, on a producer whose link states no serving (no ``serve_*`` field,
    `kv_transfer.ServeModel.from_spec`), every switch that prices a serving
    stage's writes, which takes no effect there: the send pool (`SEND_POOL`),
    its arrival order (`TAKE_ARRIVAL`), its workers (`SERIAL_SLOTS`), the call
    law (`transfer.CALL_GAP`), the NIC's fluid (`transfer.CALL_NIC_PS`) and
    what joins it (`CALL_NIC_STORE`, `transfer.GET_NIC`), the stops at a
    transfer's end (`NOTICE_AT_DONE`), the helper host
    (`helper_host.HELPER_HOST`), the contention law (`contention.LAUNCH_RUN`),
    the card's (`send_card.SEND_CARD`), the host's (`host_rest.HOST_REST`) and
    that of a write a decode rank (`write_tasks.WRITE_TASKS`), which each name a
    file."""
    from compass.engines.atom.kv.helper_host import HELPER_HOST

    names = (SEND_POOL, TAKE_ARRIVAL, SERIAL_SLOTS, CALL_GAP, CALL_NIC_PS)
    names += (CALL_NIC_STORE, GET_NIC, NOTICE_AT_DONE, HELPER_HOST)
    on = [f"{name}=1" for name in names if switch_on(name)]
    files = (LAUNCH_RUN, SEND_CARD, HOST_REST, WRITE_TASKS)
    if on := on + [name for name in files if os.environ.get(name)]:
        raise ValueError(
            f"{', '.join(on)} is refused: it prices a "
            "serving stage's writes, and this producer's link states no serving "
            "(no serve_* field); state the link's serve_* fields or unset it"
        )


def helper_host_check(stage):
    """`helper_host.HELPER_HOST`: a serving producer stage's helper-host law (`helper_host.HelperHost`, the ``helper_host``
    object of the call law's file), None unset, on decode or without a stage's serving; refused without the send pool's
    workers (`SEND_POOL`, `SERIAL_SLOTS`), the call gap (`transfer.CALL_GAP`, which it replaces) and the NIC's fluid
    (`transfer.CALL_NIC_PS`, whose calls on the wire it reads)."""
    from compass.engines.atom.kv.helper_host import (
        HELPER_HOST,
        HelperHost,
        helper_host_on,
    )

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


def launch_run_check(stage) -> None:
    """`contention.LAUNCH_RUN`: hand a serving producer stage's fluid the law its
    launches and its send threads are priced by (`NicPS.contend`), and run each
    of its forwards' launches on its clock (`run_launch`); nothing unset, on
    decode or without a stage's serving. Refused without `HOST_LAUNCH_POOL`,
    whose launch it prices, `NOTICE_AT_DONE`, at whose stops the writes beside a
    launch are decided while it runs, and `helper_host.HELPER_HOST`, whose tables
    it takes the place of; and in a data-parallel group, whose members' forwards
    leave as one step."""
    from compass.engines.atom.kv import stage_stream
    from compass.engines.atom.kv.helper_host import HELPER_HOST

    if not (launch_run_on() and stage.is_producer and stage._serve is not None):
        return
    needs = {
        HOST_LAUNCH_POOL: launch_pool_on(),
        NOTICE_AT_DONE: notice_at_done_on(),
        HELPER_HOST: stage._hh is not None,
    }
    if off := [f"{name}=1" for name, on in needs.items() if not on]:
        raise ValueError(
            f"{LAUNCH_RUN} prices {HOST_LAUNCH_POOL}=1's launch and "
            f"{HELPER_HOST}=1's send threads at {NOTICE_AT_DONE}=1's stops: set "
            f"{' and '.join(off)}"
        )
    if stage._rt.member is not None:
        raise ValueError(
            f"{LAUNCH_RUN} is refused on a DP group's member LP ({stage._rt.me}): a "
            "stage's clock runs through its own launch, and the group's members "
            "leave a step as one"
        )
    law = Contention.load(os.environ[LAUNCH_RUN], stage._stage, stage._pp_size)
    stage._nic.contend(law)
    # The last hook: the others have read the forward at its price by then.
    if _launch_priced not in stage_stream.PRICE_HOOKS:
        stage_stream.PRICE_HOOKS.append(_launch_priced)
    logger.info(
        "compass: launch priced while it runs, stage %d: on, %r", stage._stage, law
    )


def send_card_check(stage) -> None:
    """`send_card.SEND_CARD`: price a serving producer stage's calls by that law
    (`NicPS.set_card`); nothing unset, on decode or without a stage's serving.
    Refused without `contention.LAUNCH_RUN`'s law, which counts the threads a call
    waits behind to be back, and `CALL_NIC_STORE`, under which the Store's head
    tells the stage what its rank copies."""
    if not (send_card_on() and stage.is_producer and stage._serve is not None):
        return
    needs = {
        f"{LAUNCH_RUN}=<law file>": _contention(stage) is not None,
        f"{CALL_NIC_STORE}=1": call_nic_store_on(),
    }
    if off := [name for name, on in needs.items() if not on]:
        raise ValueError(
            f"{SEND_CARD} prices a stage's calls beside its rank's Store copies "
            f"and the threads that want the lock: set {' and '.join(off)}"
        )
    stage._nic.set_card(CardLaw.load(os.environ[SEND_CARD]))
    logger.info("compass: KV send card, stage %d: on, %r", stage._stage, stage._nic.law)


def host_rest_check(stage) -> None:
    """`host_rest.HOST_REST`: hand a serving producer stage the law of its host's
    work outside its launches, by which `run_launch` and its stage loop
    (`pp_send.StageSends`) run what its runner prices; nothing unset, on decode or
    without a stage's serving. Refused without `contention.LAUNCH_RUN`'s law, on
    whose lock that work runs, `pp_send.PP_IPC`, the boundary whose stage loop it
    is, and the run's `QUEUE_ENV`, which counts the queue that the head's enter is
    priced by."""
    from compass.engines.atom.run import QUEUE_ENV
    from compass.engines.atom.runner.pp_send import PP_IPC, ipc_on

    if not (host_rest_on() and stage.is_producer and stage._serve is not None):
        return
    needs = {
        f"{LAUNCH_RUN}=<law file>": _contention(stage) is not None,
        f"{PP_IPC}=1": ipc_on(),
        f"{QUEUE_ENV}=1": os.environ.get(QUEUE_ENV) == "1",
    }
    if off := [name for name, on in needs.items() if not on]:
        raise ValueError(
            f"{HOST_REST} prices what a stage's host does beside its launches, its "
            f"sends and the engine's queue: set {' and '.join(off)}"
        )
    path = os.environ[HOST_REST]
    stage._rest = HostRest.load(path, stage._stage, stage._pp_size)
    logger.info(
        "compass: host outside a launch, stage %d: on, %r", stage._stage, stage._rest
    )


def write_tasks_check(stage) -> None:
    """`write_tasks.WRITE_TASKS`: hand decode and each serving producer stage the law
    by which decode's ranks ask for their writes and a stage takes what they ask;
    nothing unset. Refused where the link states no serving, whose writes it prices,
    with a chunked transfer, whose reads are one request's, and on a producer without
    `contention.LAUNCH_RUN`'s law, on whose lock a stage's listener takes a request;
    and `write_tasks.RANK_SEED` alone, with no draw to start."""
    if not write_tasks_on():
        if os.environ.get(RANK_SEED):
            raise ValueError(
                f"{RANK_SEED} is refused: it starts the draws of {WRITE_TASKS}, "
                "which is unset; set that one too or unset it"
            )
        return
    if stage._serve is None:
        raise ValueError(
            f"{WRITE_TASKS} is refused: it prices a serving stage's writes, and this "
            "decode's link states no serving (no serve_* field); state the link's "
            "serve_* fields or unset it"
        )
    if stage._chunked:
        raise ValueError(
            f"{WRITE_TASKS} is refused with enable_chunked_transfer: a chunked "
            "transfer's reads are one write request's, not one a decode rank"
        )
    if stage.is_producer and _contention(stage) is None:
        raise ValueError(
            f"{WRITE_TASKS} prices a stage's listener on the lock its launches are "
            f"priced on: set {LAUNCH_RUN}=<law file>"
        )
    stage._write_tasks = law = WriteTasks.load(
        os.environ[WRITE_TASKS], stage._serve.writes
    )
    if stage.is_producer:
        # By (pair, transfer id), each transfer's writes; the messages the stage's
        # listener has not come to, (pair, transfer id, arrival, blocks, ranks) each,
        # and when it took its last request; the serve model of one write.
        stage._rank_writes = {}
        stage._untaken, stage._taken = collections.deque(), -math.inf
        stage._one_write = dataclasses.replace(stage._serve, writes=1)
        side = f"stage {stage._stage}"
    else:
        # Which ranks ask late; what those that wait for the next forward will ask,
        # (params, blocks, ranks) each; whether a poll found them waiting.
        who, rank = stage._rt.me.name, stage._dp_rank
        stage._late_ranks = LateRanks(law, f"{who}#dp{rank}" if rank else who)
        stage._late_asks, stage._late_polled = [], False
        side = f"decode, slow ranks {stage._late_ranks.slow}"
    logger.info("compass: one KV write task a decode rank, %s: on, %r", side, law)


def host_rest_law() -> HostRest | None:
    """The law of `host_rest.HOST_REST` that prices this process's serving stage,
    None without one."""
    return next((s._rest for s in list(_SERVING) if s._rest is not None), None)


def _contention(stage) -> Contention | None:
    """The law of `contention.LAUNCH_RUN` that prices `stage`, None without one."""
    return getattr(getattr(stage, "_nic", None), "contention", None)


def _contending():
    """This process's serving stage that `contention.LAUNCH_RUN` prices, None
    without one."""
    priced = (stage for stage in list(_SERVING) if _contention(stage) is not None)
    return next(priced, None)


def launch_called(now: float, workers):
    """`contention.LAUNCH_RUN`: what a forward called at `now` knows of its launch,
    the write starts that may still pause it and `contention_at`'s counts; None
    where no stage of this process states the law. `workers`, the engine's worker
    manager, will price that forward again once its launch has run
    (`run_launch`)."""
    stage = _contending()
    if stage is None:
        return None
    stage._workers = workers
    return tuple(stage.launch_pauses(now)), stage.contention_at(now)


def _launch_priced(reply) -> None:
    """`contention.LAUNCH_RUN`: a forward reply that states a launch, at its price
    (`stage_stream.PRICE_HOOKS`): run it."""
    from compass.core import runtime as clock

    if getattr(reply, "launch_run", None) is not None:
        run_launch(clock.installed(), _contending(), reply)


def run_launch(rt, stage, reply) -> None:
    """`contention.LAUNCH_RUN`: run the clock through the launch of the forward
    `reply` prices, ``launch_run`` its start, lone work and factor. At each stop
    `stage` takes and decides its writes, which then meet the launch as far as
    known; the launch goes on at the speed the writes as decided leave it. The
    worker then prices the forward again with the launch as it ran: the reply
    takes that price, its ``predicted_s`` what is left from here, and the stage's
    timeline that window. Whenever the launch begins, moves or ends the stage
    drops what it projected with the launch as it was (`_launch_seen`). Under
    `host_rest.HOST_REST` the work that follows the launch is run too
    (`_rest_run`)."""
    from compass.engines.atom.kv.stage_stream import window_of

    law, called, (start, work, z) = _contention(stage), rt.now, reply.launch_run
    t, left, steps, launch = start, work, 0, [start, math.inf]
    stage._nic.launches.append(launch)
    del stage._nic.launches[:-8]
    _launch_seen(stage)
    if rt.now < start:
        rt.advance_to(start)
    while rt.now < math.inf:
        starts, cuts = stage.launch_pauses(t), stage.contention_cuts(t)
        t, left = law.run(t, left, stage.contention_at, cuts, starts, rt.now, z)
        if not left:
            break
        launch[1], _ = law.run(t, left, stage.contention_at, cuts, starts, z=z)
        _launch_seen(stage)
        stage._serial_tl.launching(launch[1])
        _run_to(rt, stage, t, left, launch[1])
        steps += 1
    if rt.now == math.inf:
        return  # the run ended in it
    # Again whole, on the writes as decided by now and not as its stops read them.
    ran, cuts = t - start, stage.contention_cuts(start)
    starts = stage.launch_pauses(start)
    again, _ = law.run(start, work, stage.contention_at, cuts, starts, z=z)
    m, r = stage.contention_mean(start, t)
    logger.info(
        "compass: launch run, stage %d: from %r, %r s of work took %r s (%r s on the "
        "writes as decided), %d steps, %.3f writes contending, %.3f calls on the "
        "wire, factor %r",
        stage._stage,
        start,
        work,
        ran,
        again - start,
        steps,
        m,
        r,
        z,
    )
    launch[1] = t
    _launch_seen(stage)
    rest = () if stage._rest is None else _rest_run(rt, stage, reply, t)
    if rt.now == math.inf:
        return  # or in the work after it
    priced = stage._workers.call_func(
        "compass_relaunch", ran, steps, *rest, wait_out=True
    )
    for name, value in priced.items():
        setattr(reply, name, value)
    # Without `host_rest.HOST_REST` the clock can be past its exit: a call decided
    # since the last stop may end the launch sooner than that stop projected.
    reply.predicted_s = max(0.0, called + reply.predicted_s - rt.now)
    stage._serial_tl.amend(*window_of(reply))
    _launch_seen(stage)


def _run_to(rt, stage, t: float, left: float, end: float) -> None:
    """Run the clock towards `end`, where the main thread's work at hand, `left`
    seconds of it alone from `t`, ends on `stage`'s writes as decided, no further
    than the stage's next stop, and have it take and decide its writes there. Under
    `host_rest.HOST_REST` no frame leaves late for it: the clock goes no further
    than `left` at full speed, or than the next time a write not yet decided can
    leave the lock, whichever is later, and so past no end of the work that they
    bring forward."""
    if stage._rest is not None:
        end = min(end, max(t + left, stage.next_ask()))
    rt.advance_to(min(end, stage._next_stop(), rt.now + rt.stop_every))
    if rt.now < math.inf:
        stage._at_stop(rt.now)


def _rest_run(rt, stage, reply, t: float) -> tuple[float, float]:
    """`host_rest.HOST_REST`: the seconds the main thread works after the launch that
    ended at `t`, and, on an output frame of the last stage, after the wait for
    its device that follows. On the last stage the clock runs through both, the
    stage's timeline holding the forward's device run as the launch left it. A
    stage that sends on works beside its send, which leaves at `t`: the clock stays
    there, and the writes as decided by then slow the work down."""
    rest, (output, target_end, draft_s, own_draft) = stage._rest, reply.launch_rest
    law, state = _contention(stage), stage.contention_at

    def worked(t: float, left: float) -> float:
        while rt.now < math.inf:
            cuts = stage.contention_cuts(t)
            t, left = law.run(t, left, state, cuts, (), rt.now)
            if not left:
                break
            _run_to(rt, stage, t, left, law.run(t, left, state, cuts, ())[0])
        return t

    if not rest.last:
        end, _ = law.run(t, rest.post[output], state, stage.contention_cuts(t), ())
        return end - t, 0.0
    (start, _, ran_from, _), done = reply.device_window, max(target_end, t)
    stage._serial_tl.amend(start, t, ran_from, done + draft_s)
    end = worked(t, rest.post[output])
    if not output:
        return end - t, 0.0
    read = max(end, done + draft_s * own_draft)
    if rt.now < read:
        rt.advance_to(read)
    return end - t, worked(read, rest.after_wait) - read


#: How far past a note's time `pd_note` projects the calls on the wire and
#: those its writes in service go on to post, were nothing new to come: past
#: any launch start the forward's prepare can reach (its staging gate waits for
#: the device work `pp` forwards back).
PD_CALLS_AHEAD_S = 2.0


#: Anything else built in this process told of every forward's launch and
#: device run (``device_forward(window)``): the Mooncake Store's stage streams
#: under ``COMPASS_STORE_STAGE_STREAM=1`` (`compass.engines.atom.kv.stage_stream`).
DEVICE_WATCHERS: weakref.WeakSet = weakref.WeakSet()


def forward_returned(reply, batch=None) -> None:
    """Tell each consumer built in this process that its engine's workers
    returned the forward, or the DP group's dummy, whose reply is `reply`: its
    device work ends at the reply's ``device_end``, the runner's
    `HostDeviceRecurrence` end, or with none at its return; each chunked
    producer which prompts the forward's `batch` computed, by then; and each
    serving stage the forward's launch and device run, the reply's
    ``device_window``.
    `compass.engines.atom.run.engine` has the engine's `call_func` call this."""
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
#: report held back, a write request queued, left to ranks that ask late or not
#: yet taken, a write served or waiting for the send pool, a chunked send,
#: admission or allocation.
CLOCK_WORK = (
    "_snapshot _failed_snapshot _queued _late_asks _untaken _jobs _pool_waiting "
    "_sends _notices _reads _relay _undo _waiting _pins _early"
).split()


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
    _fabric_mode = None
    _awaiting: ClassVar[dict] = {}
    _board = None
    _serve = None  # no stage serves its own writes
    _jobs: ClassVar[tuple] = ()
    _pool_waiting: ClassVar[tuple] = ()  # COMPASS_KV_SEND_POOL: write requests not started
    _pool_cap = None  # COMPASS_KV_SEND_POOL unset: every transfer starts on arrival
    _take_arrival = False  # COMPASS_KV_TAKE_ARRIVAL unset: write requests taken pair by pair
    _serial = None  # COMPASS_KV_SERIAL_SLOTS unset: no worker, the link's device-wait share
    _call_law = None  # COMPASS_KV_CALL_GAP unset: the serial slots' calls, write by write
    _notice = False  # COMPASS_KV_NOTICE_AT_DONE unset: takes and decisions where the stage's loop stops
    _rest = None  # COMPASS_HOST_REST unset: no law of the host's work outside a launch
    # COMPASS_KV_WRITE_TASKS unset: a transfer is one write request, no rank's is late
    # and a stage starts its writes together.
    _write_tasks = None
    _late_asks: ClassVar[tuple] = ()
    _rank_writes: ClassVar[dict] = {}
    _untaken: ClassVar[tuple] = ()
    _nic = None  # COMPASS_KV_CALL_NIC_PS unset: no fair-share fluid, the call law's own price
    _note = None  # COMPASS_STORE_GET_NIC's last projected note (`KeptNote`), kept under NOTICE_AT_DONE
    _hh = None  # COMPASS_KV_HELPER_HOST unset: the call law's gap, the serve model's head, no tail
    # What `has_pending_work` reads of the serving queues and the write-request
    # sockets, empty on a connector built without `__init__` (main's fabric
    # tests build one so); `__init__` makes each.
    _held = _listening = _released = ()
    _socks: ClassVar[dict] = {}

    def __init__(self, config) -> None:
        import zmq

        from compass.core import runtime as clock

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
        # `copy_contention.RUN_ENV` tracking writes: a producer hands its
        # forwards the bytes its rank pairs' links move (`_write`).
        if self.is_producer:
            from compass.pricing.step import copy_contention

            self._board = copy_contention.board("write")
        if self._board is not None and (self._shared or len(self._transfer) > 1):
            raise ValueError(
                "COMPASS_COPY_CONTENTION tracks writes on a rank pair's link, "
                "each write's interval fixed as it arrives; this deployment prices "
                + ("a shared NIC" if self._shared else "several prefill stages")
            )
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
        # Prefill, in a run whose prefill answers early: what tells its
        # frontend to answer (`note_scheduled_tokens`); None in any other.
        self._answers = self._early_sender() if self.is_producer else None
        # Mooncake's chunked transfer, on the producer's switch or under early
        # handoff, which drives it from prefill's own early answer.
        self._chunked = bool(kv_config.get("enable_chunked_transfer", False)) or (
            self._answers is not None
        )
        timeout = kv_config.get(
            "chunked_admission_timeout_s", CHUNKED_ADMISSION_TIMEOUT_S
        )
        if isinstance(timeout, int) and not finite(timeout):
            raise ValueError(
                f"chunked_admission_timeout_s is {timeout}, not a number a float can hold"
            )
        self._admission_timeout_s = float(timeout)
        self._reads: dict = {}  # prefill: transfer id -> (pair, blocks, a)
        self._waiting: dict = {}  # prefill: request -> its admission deadline
        # Prefill under early handoff: an early request allocates before
        # decode's write request where Mooncake's rule leaves room
        # (`_may_allocate_before_d`), its pages, and its state slot, pinned
        # until that write request is in. The pool and the slots are the
        # allocator's (`bind_block_manager`), the pool sized at first as the
        # engine sized it.
        self._pool_pages = 0
        if self._answers is not None:
            self._pool_pages = int(config.num_kvcache_blocks)
            if self._pool_pages <= 0:
                raise ValueError(
                    "ATOM_PD_EARLY_HANDOFF needs a sized KV pool "
                    f"(num_kvcache_blocks={self._pool_pages})"
                )
        self._state_slots, self._state_slots_per_req = 0, 1
        self._pins: dict = {}  # prefill: request -> pages allocated before D's
        self._pinned = 0
        self._state_pins: set = set()  # those of them holding a state slot
        # Prefill: transfer id -> request, of an early send no write request
        # has reached yet (`ChunkedSend.early`).
        self._early: dict = {}
        # Prefill: request -> its early source, allocated and not yet answered.
        self._unanswered: dict = {}
        # Prefill: request -> the consumer's read its chunked allocation took,
        # None for an early one, until the allocation is dispatched
        # (`cancel_preadmission`).
        self._undo: dict = {}
        # prefill: request -> (ChunkedSend, pair, transfer id, prompt tokens)
        self._sends: dict = {}
        self._notices: list = []  # prefill: (c, pair, transfer id) to send
        self._done_socks: dict = {}  # each pair's write-done notice socket
        self._listening: dict = (
            {}
        )  # decode: `_listens` -> [request, notices due, latest]
        self._stage = int(getattr(parallel, "pipeline_parallel_rank", 0) or 0)
        # Prefill head: each chunked send it admitted, told to the stages in
        # every connector metadata until its own send is done or aborted.
        self._relay: dict = {}
        # A later stage: the chunked sends it opened from a relay, so a
        # relay repeated in a later metadata opens none again.
        self._relayed: collections.OrderedDict = collections.OrderedDict()
        self._released: dict = (
            {}
        )  # prefill head: request -> its send, done, awaiting release
        # Prefill head: the transfer ids of chunked requests that left before
        # allocating (`_retire`); a write request for one fails at once.
        self._retired: collections.OrderedDict = collections.OrderedDict()
        # Decode: request -> when its failed receive is reported (`_heard`),
        # and the ones reported at the next poll.
        self._failed: dict = {}
        self._failed_snapshot: list = []
        # Opt-in (the link's `ServeModel`): each prefill stage serves its own
        # layers' writes on its device's queue and tells decode when they are
        # done; decode posts its write request to every stage and waits for
        # each one's notice.
        self._serve = self._transfer[self._stage if self.is_producer else 0].serve
        if self.is_producer and self._serve is None:
            refuse_unserved_switches()
        self._queue = DeviceQueue()  # a serving stage's forwards
        self._jobs: list = []  # a serving stage's (StageServe, pair, transfer id)
        self._tasks_ended: list = []  # COMPASS_HOST_LAUNCH_POOL: decided, not yet ended
        # COMPASS_KV_SEND_POOL: the write requests waiting for the send pool,
        # (pair, transfer id, arrival, blocks) in arrival order; the (end,
        # tasks) of the started transfers decided and not yet ended; the last
        # start; the pool (None: unset). COMPASS_KV_WRITE_TASKS: a request a
        # decode rank's write, (pair, transfer id, receipt, blocks, rank), taken
        # by the stage's listener at its receipt, which can lie ahead.
        self._pool_waiting = collections.deque()
        self._pool_ends: list = []
        self._pool_floor = -math.inf
        self._pool_cap = send_pool_cap(kv_config, self._serve, self.is_producer)
        # COMPASS_KV_TAKE_ARRIVAL: the write requests taken across pairs in arrival order (False: unset).
        self._take_arrival = take_arrival_check(self._pool_cap, self._serve, self.is_producer)
        # COMPASS_KV_SERIAL_SLOTS: the send pool's threads and the stage's
        # complete-view timeline, its forwards at their price (None: unset).
        if serial_slots_check(self._pool_cap, self._serve, self.is_producer):
            from compass.engines.atom.kv.stage_stream import StageTimeline

            self._serial = SendWorkers(self._pool_cap)
            self._serial_tl = StageTimeline()
            self._serial_l0 = -math.inf
        # COMPASS_KV_CALL_GAP: the call law and the stage's decided writes' spans (None: unset).
        self._call_law = call_law_check(self._serial is not None, self._serve, self.is_producer)
        if self._call_law is not None:
            self._call_gap = call_gap_on()
            self._wspans = Wire()
            self._call_said = False
        # COMPASS_KV_CALL_NIC_PS: the stage NIC's fair-share fluid and issue token (None: unset).
        ps = ps_law_check(self._call_law, self._serve, self.is_producer)
        if ps is not None:
            self._nic = NicPS(ps)
            if get_nic_on():  # COMPASS_STORE_GET_NIC: the ended calls, for the head's gets
                self._nic.done, self._nic.done_new = Wire(), []
        # COMPASS_KV_HELPER_HOST: the send workers' host time under contention (None: unset).
        self._hh = helper_host_check(self)
        # COMPASS_HOST_LAUNCH_RUN: the fluid holds the law (None: unset).
        launch_run_check(self)
        # COMPASS_KV_SEND_CARD: the fluid's law is the card's, the Store's copies on it.
        send_card_check(self)
        # COMPASS_HOST_REST: the law of the host's work outside its launches.
        host_rest_check(self)
        # COMPASS_KV_WRITE_TASKS: the law of one write task a decode rank.
        write_tasks_check(self)
        if self._serve is not None and self.is_producer:
            # A later stage then polls at the head's idle cadence, as a chunked
            # producer's does (`PPEngineCoreProc._downstream_busy_loop`), so its
            # writes' notices leave on time.
            self.enable_chunked_transfer = True
        if self._chunked and self._serve is not None and self.is_producer:
            raise ValueError(
                "the link states a stage's serving and the producer sets "
                "enable_chunked_transfer: a stage's writes are timed one way"
            )
        if self._stage and not (self.is_producer and self._serve is not None):
            # Mooncake reports a send on the head stage only; under a chunked
            # transfer a later stage writes its own layers (`relayed`), and a
            # serving stage (`_serve`) its own writes, below.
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
                    _hook_stops(self)
                    logger.info("compass: KV notice at done, stage %d: on", self._stage)
        self._fabric_setup()

    def _early_sender(self):
        """Prefill, in a run whose prefill answers early (its table declares
        this rank's ``early_answer`` channel to its frontend): the socket on
        which it tells its frontend to answer, as Mooncake's producer does over
        `early_answer.EarlyAnswerSender`'s; else None."""
        import zmq

        from compass.core import runtime as clock
        from compass.core.clock.channels import EARLY_ANSWER
        from compass.engines.atom import run as compass_run

        rt, kind = self._rt, f"{EARLY_ANSWER}#dp{self._dp_rank}"
        ours = [c for c in rt.table.channels_from(rt.me) if c.name.endswith(":" + kind)]
        if not ours:
            return None
        raw = zmq.Context.instance().socket(zmq.PUSH)
        raw.setsockopt(zmq.SNDHWM, 0)  # never drop or block an answer
        raw.setsockopt(zmq.LINGER, 0)
        raw.connect(compass_run.early_answer_address(ours[0].target.name))
        return clock.WrappedSocket(rt, raw, ours[0].name)

    def bind_block_manager(self, block_manager) -> None:
        """This engine's prompt ceiling written for sizing
        (`overrides.write_ceiling`). Prefill under early handoff: Mooncake's
        rule is bounded by what the allocator can hand out, its usable pages
        and its live state slots, as Mooncake's producer bounds it
        (`bind_block_manager`)."""
        from compass.engines.atom.runner.overrides import write_ceiling

        write_ceiling(block_manager, "P" if self.is_producer else "D")
        if self._answers is None:
            return
        self._pool_pages = int(block_manager.kv.num_usable_blocks)
        self._state_slots = int(block_manager.num_state_slots)
        self._state_slots_per_req = int(block_manager.state_slots_per_req)

    def _bind_write_done(self, kv_config: dict, table, me) -> None:
        """Each rank pair's write-done notice socket, where the run declares
        ``kv_write_done`` channels: prefill sends, decode receives."""
        import zmq

        from compass.core import runtime as clock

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
                "a chunked transfer's or a serving stage's connector needs the "
                "zmq address of its "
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

    def _fabric_setup(self) -> None:
        """Under the run file's ``fabric`` entry: decode posts to LP fabric
        (``post`` under the NIC model, ``egress`` under the Store model alone),
        prefill moves its own writes in an engine of its own (``local``)."""
        from compass.engines.atom import run as compass_run
        from compass.engines.atom.kv import fabric

        run = compass_run.spec() or {}
        entry = fabric.check_entry(run)
        if entry is None or not (entry.nic_model or entry.posts_egress):
            return
        if self._shared:
            raise fabric.FabricRefusal(
                "the link states nic_bandwidth_bytes_per_s and the fabric entry is on: "
                "the NIC model prices every NIC a write meets, so take the "
                "link's NIC bandwidth out"
            )
        if self._serve is not None:
            # #3720's stage serving (the link's serve_* fields, `ServeModel`, and
            # the KV_SEND_POOL / SERIAL_SLOTS / CALL_* / NIC_PS terms on it)
            # prices the same writes on the wire.
            raise fabric.FabricRefusal(
                "the fabric entry is on and the link states a stage's serving "
                "(serve_*): each prices the writes on the wire, so take one"
            )
        me = self._rt.me.name
        self._seq = itertools.count()
        if not self.is_producer:
            self._fabric_mode = "post" if entry.nic_model else "egress"
            self._fabric = fabric.FabricClient(
                self._rt, run["out_dir"], f"{me}->{fabric.LP_NAME}:kv#dp{self._dp_rank}"
            )
            self._awaiting = {}  # post key -> (request, what its due adds)
        elif entry.nic_model:
            if self._board is not None:
                raise fabric.FabricRefusal(
                    "COMPASS_COPY_CONTENTION tracks writes on a rank pair's link, "
                    "each write's interval fixed as it arrives; under the NIC model "
                    "a write's last byte moves with every write it shares a NIC, "
                    "engine or GPU with, known only once LP fabric has moved them"
                )
            self._fabric_mode = "local"
            model = fabric.Model(
                entry.topology, entry.params, self._transfer[0].bandwidth_bytes_per_s
            )
            self._own = fabric.Fabric(model, answer_writes=True)
            self._keyreq: dict = {}  # own post key -> request

    def _written(self, pair, a: float, blocks: int) -> float:
        """When the last prefill stage's write of `blocks`, arriving at `a` on
        rank pair `pair`, is done."""
        return max(link.start(a, blocks) for link in self._links[pair])

    def _write(self, pair, req_id, a: float, blocks: int, extra: float) -> None:
        """Time `req_id`'s write of `blocks`, arriving at `a` on rank pair
        `pair`: due `extra` after its write-done, at once on the pair's link,
        or under a shared NIC once `_settle` has advanced the NIC past it, or
        under the fabric entry once LP fabric (decode) or the own engine
        (prefill) has moved it. A `req_id` of None is timed and reported to no
        one."""
        if self._fabric_mode in ("post", "local"):
            self._fabric_write(pair, req_id, a, blocks, extra)
            return
        if self._fabric_mode == "egress":
            self._egress_write(pair, req_id, a, blocks, extra)
            return
        if not self._shared:
            done = self._written(pair, a, blocks)
            if req_id is not None:
                self._due[req_id] = done + extra
                if self._board is not None:
                    # Shared by the producer rank's TP group (`copy_contention`).
                    for link in self._links[pair]:
                        self._board.add("write", *link.moving, rank=None)
            return
        # Decode's writes all share its own NIC, each pair paying the setup on
        # its first; prefill's, its pair's.
        nic = self._nics[pair if self.is_producer else None]
        nic.add(req_id, a, blocks, pair)
        if req_id is not None:
            self._extra[req_id] = extra

    def _ends(self, pair, req_id) -> tuple:
        """``(prefill LP, prefill rank, decode LP, decode rank)`` of a write
        on rank pair `pair`, which is ``(prefill LP, prefill rank)`` on decode
        and ``(decode LP, decode rank)`` on prefill."""
        me, other = self._rt.me.name, pair[0]
        if self.is_producer:
            return me, self._dp_rank, other, pair[1]
        return other, pair[1], me, self._dp_rank

    def _post_of(self, key, pair, blocks) -> tuple:
        """LP fabric's post of a write of `blocks` on `pair`: its key, ends,
        each stage's bytes, its tail and the link's setup."""
        p_lp, p_rank, d_lp, d_rank = self._ends(pair, None)
        staged = len(self._transfer) > 1
        stages = [
            (k if staged else None, m.bytes_moved(blocks))
            for k, m in enumerate(self._transfer)
        ]
        tail = max(m.writes(blocks) * m.latency_s for m in self._transfer)
        return (
            key,
            p_lp,
            p_rank,
            d_lp,
            d_rank,
            stages,
            tail,
            self._transfer[0].setup_s,
        )

    def _fabric_write(self, pair, req_id, a: float, blocks: int, extra: float) -> None:
        """Decode: post the write to LP fabric, its due the answer's arrival
        plus what `extra` adds past the notify; prefill: move it in its own
        engine, due `extra` after its write-done."""
        key = (self._rt.me.name, self._dp_rank, next(self._seq))
        post = self._post_of(key, pair, blocks)
        if self._fabric_mode == "post":
            self._fabric.send(("writes", [post]), at=a)
            self._awaiting[key] = (req_id, extra - self._latency_s)
            return
        self._own.post_write(None, a, post)
        self._keyreq[key] = req_id
        if req_id is not None:
            self._extra[req_id] = extra

    def _egress_write(self, pair, req_id, a: float, blocks: int, extra: float) -> None:
        """The Store model alone: time the write on the pair's links as
        ever, and post each stage's bytes on its link to LP fabric."""
        dones = [link.start(a, blocks) for link in self._links[pair]]
        if req_id is not None:
            self._due[req_id] = max(dones) + extra
        p_lp, p_rank, d_lp, d_rank = self._ends(pair, req_id)
        staged = len(self._transfer) > 1
        posts = []
        for k, (m, done) in enumerate(zip(self._transfer, dones)):
            moved = m.bytes_moved(blocks)
            end = done - m.writes(blocks) * m.latency_s
            lp = f"{p_lp.partition('-pp')[0]}-pp{k}" if staged else p_lp
            key = (self._rt.me.name, self._dp_rank, next(self._seq))
            posts.append(
                (
                    key,
                    lp,
                    p_rank,
                    d_lp,
                    d_rank,
                    end - moved / m.bandwidth_bytes_per_s,
                    end,
                    moved,
                )
            )
        self._fabric.send(("egress", posts), at=a)

    def _fabric_settle(self, now: float) -> None:
        """Each write LP fabric answered by `now` (decode), or the own
        engine moved by `now` (prefill), is due."""
        if self._fabric_mode == "post":
            for arrival, (key, _) in self._fabric.take():
                req_id, extra = self._awaiting.pop(key)
                if req_id is not None:
                    self._due[req_id] = arrival + extra
        elif self._fabric_mode == "local":
            for _, (key, _), done in self._own.advance(now):
                req_id = self._keyreq.pop(key)
                if req_id is not None:
                    self._due[req_id] = done + self._extra.pop(req_id)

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
            # Each chunked send the stages write their share of (`relayed`),
            # in every metadata until the head's own is done: a connector-only
            # batch, which runs no forward on the stages, does not carry it to
            # their `relayed`, and the batch of the request's first forward
            # does.
            meta.compass_chunked = dict(self._relay)
        # Those allocations are dispatched now: none is taken back after.
        self._undo.clear()
        return meta

    def _pages_line_up(self, params) -> bool:
        """Mooncake's rule for skipping decode's cached prefix: the producer
        has this side's block size and runs DCP 1 or this side's DCP. A blob
        without both fields lines up when its ``hash_block_size`` is this
        side's block size or its hash block size."""
        return self._remote_dcp(params) is not None

    def _remote_dcp(self, params) -> int | None:
        """The producer's DCP where its pages line up (`_pages_line_up`), as
        Mooncake's `_remote_page_geometry` reads it; None where they do not."""
        block_size, dcp_size = params.get("block_size"), params.get("dcp_size")
        if block_size is not None and dcp_size is not None:
            lines_up = int(block_size) == self._block_size and int(dcp_size) in (
                1,
                self._dcp_size,
            )
            return int(dcp_size) if lines_up else None
        hashed = params.get("hash_block_size")
        if hashed == self._block_size:
            return 1
        return self._dcp_size if hashed == self._hash_block_size else None

    def _receive_offset(self, params, num_blocks: int, num_cached: int) -> int:
        """The decode blocks a receive keeps of the `num_cached` its prefix
        cache holds, as Mooncake's worker slices them and its admission
        charges them (`_receive_block_offset`, #4114): none where the pages do
        not line up, where that prefix covers every one of the `num_blocks`
        destination blocks, or, unchunked, the source blocks it skips (this
        side's DCP over the producer's a block) cover every one P holds. A
        per-request state moves whole as a slot (`supplies_state`, #3901), so
        it forces no full transfer."""
        remote = self._remote_dcp(params)
        if remote is None or self._hash_block_size <= 0:
            return 0
        sources = len(params.get("remote_block_ids") or [])
        if (
            num_cached < 0
            or num_cached >= num_blocks
            or (
                not params.get("chunked_transfer")
                and num_cached * (self._dcp_size // remote) >= sources
            )
        ):
            return 0
        return num_cached

    def pd_receive_block_offset(self, seq, num_blocks, num_cached_blocks):
        """The first destination block a decode's receive takes, as Mooncake's
        consumer answers its admission (`_receive_offset`); None for any other
        load."""
        params = seq.kv_transfer_params or {}
        if self.is_producer or not params.get("do_remote_prefill"):
            return None
        return self._receive_offset(params, num_blocks, num_cached_blocks)

    def supplies_state(self, seq) -> bool:
        """A decode's receive of a per-request state model: its producer
        writes the state whole into the slot, as Mooncake's does (#3901), so
        admission resumes none of this node's own."""
        params = seq.kv_transfer_params or {}
        return (
            not self.is_producer
            and seq.has_per_req_cache
            and bool(params.get("do_remote_prefill"))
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
        cached = (
            seq.num_cached_tokens // self._hash_block_size
            if self._hash_block_size > 0
            else 0
        )
        offset = self._receive_offset(params, len(seq.block_table), cached)
        blocks = len(seq.block_table) - offset
        if params.get("chunked_transfer"):
            # Its prompt pages, not the lookahead past them (`_prompt_block_ids`).
            page = self._block_size * self._dcp_size
            blocks = max(0, -(-seq.num_prompt_tokens // page) - offset)
            self._listening[self._listens(params)] = [
                seq,
                params.get("remote_pp_size", 1),
                -math.inf,
            ]
        elif self._serve is not None:
            # Each stage serves its own writes and tells decode (`_heard`).
            self._listening[self._listens(params)] = [seq, stages, -math.inf]
        self._queued.append((seq.id, params, blocks))

    def device_done(self, end: float | None) -> None:
        """Decode: the forward the engine dispatched last returned, its device
        work ending at `end`, or with None at its return: every write request
        queued before it leaves then, no earlier than now. Mooncake's
        write-request thread synchronizes the device, and with it this
        forward, which the engine launched first, before it posts them. So does
        what earlier ones left to ranks that ask late (`_ask_late`)."""
        now = self._rt.now
        self._device_end = max(self._device_end, now if end is None else end)
        if self._late_asks:
            self._ask_late(followed=True)
        self._post(self._device_end)
        self._polled_queued = self._late_polled = False

    def _post(self, t: float) -> None:
        """Decode: send every queued write request, leaving at `t`, no earlier
        than now, and time its write from its arrival. Under
        `write_tasks.WRITE_TASKS` it is that of the ranks in time, and what the
        others will ask waits for the next forward's end (`_ask_late`)."""
        a = max(t, self._rt.now) + self._latency_s
        for req_id, params, blocks in self._queued:
            if self._write_tasks is not None:
                ranks, late = self._late_ranks.draw()
                if ranks:
                    self._ask(params, blocks, a, ranks)
                if late:
                    self._late_asks.append((params, blocks, late))
                continue
            key = self._ask(params, blocks, a)
            # A served transfer's write-done comes from prefill (`_heard`), and a
            # chunked one's.
            if self._serve is None and not params.get("chunked_transfer"):
                self._write(key, req_id, a, blocks, self._latency_s)
        self._queued.clear()

    def _ask(self, params, blocks, a, ranks=None) -> tuple[str, int]:
        """Decode: send a request's write request, arriving at `a`, to the prefill
        rank that served it, and where each stage serves its own layers' writes to
        every later stage too, as Mooncake's consumer posts it; its rank pair. With
        `ranks`, one message tells those decode ranks' requests."""
        key, _ = self._send(params, blocks, a, ranks)
        if self._serve is not None:
            said = (params["transfer_id"], blocks, a, key[1])
            if ranks is not None:
                said += (ranks,)
            for peer, rank in self._socks:
                if (
                    rank == key[1]
                    and _later_stage(peer)
                    and engine_id(peer) == engine_id(key[0])
                ):
                    self._socks[peer, rank].send(pickle.dumps(said), at=a)
        return key

    def _ask_late(self, followed: bool) -> None:
        """`write_tasks.WRITE_TASKS`, decode: the ranks that found the next forward
        launched ask, now that it has ended or, where none `followed`, now that a
        second poll has found them waiting."""
        a = max(self._device_end, self._rt.now) + self._latency_s
        for params, blocks, ranks in self._late_asks:
            self._ask(params, blocks, a, ranks)
            logger.debug(  # a line a transfer, as `_pool_start`'s
                "compass: KV write request of decode ranks %s for transfer %s %s, "
                "to arrive at %r simulated s",
                ranks,
                params["transfer_id"],
                "a step late" if followed else "late, no forward followed",
                a,
            )
        self._late_asks.clear()

    def _send(
        self, params, blocks, a=None, ranks=None
    ) -> tuple[tuple[str, int], float]:
        """Decode: send the request's write request, or with `blocks` None its
        notice that none will come, to the prefill deployment and rank that
        served it, arriving at `a`, by default after the channel's latency;
        its rank pair and its arrival there. With `ranks`, that of those decode
        ranks (`_ask`)."""
        key = self._source(params)
        a = self._rt.now + self._latency_s if a is None else a
        said = (params["transfer_id"], blocks, a, key[1])
        if params.get("chunked_transfer"):
            said += (True,)
        elif ranks is not None:
            said += (ranks,)
        message = pickle.dumps(said)
        self._socks[key].send(message, at=a)
        return key, a

    def _source(self, params) -> tuple[str, int]:
        """Decode: the prefill engine LP and its DP rank that send the request
        of `params`, as `_socks` keys them."""
        peers = self._peers
        chunked = bool(params.get("chunked_transfer"))
        if len(peers) == 1:
            peer = next(iter(peers.values()))
        elif "remote_engine_id" in params:
            # Relayed from prefill's answer, an early handoff's too.
            peer = peers[params["remote_engine_id"]]
        else:
            front = params["compass_prefill"].removeprefix("frontend-")
            peer = peers[engine_id(f"engine-{front}")]
        # A chunked request was sent here by the router, which names prefill's
        # DP rank as remote_dp_rank, never prefill's own dp_rank.
        rank = params.get("remote_dp_rank", 0) if chunked else params.get("dp_rank")
        return peer, rank if self._wide else 0

    def _listens(self, params) -> tuple[str, int, object]:
        """Decode: the `_listening` key of the request of `params`. Unless the
        transfer is chunked, its id is the request's number on the prefill rank
        that ran it, which each rank counts from 0, so ranks repeat each
        other's ids."""
        peer, rank = self._source(params)
        return engine_id(peer), rank, params["transfer_id"]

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

    # -- Mooncake's chunked transfer ------------------------------------------

    def admission_ready(self, seq) -> bool:
        """Prefill: whether a chunked request may allocate, which it may once
        its consumer's write request is in (Mooncake's ``pd_admission_ready``);
        past ``chunked_admission_timeout_s`` waiting it is aborted, as
        Mooncake's scheduler aborts it. An early handoff's may once Mooncake's
        rule leaves room (`_may_allocate_before_d`), with no deadline: it is
        not answered yet, so decode knows nothing of it. Any other request may
        at once."""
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
        if params.get("pd_early_handoff"):
            return self._may_allocate_before_d(seq)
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

    def _pages(self, seq) -> int:
        return -(-seq.num_prompt_tokens // (self._block_size * self._dcp_size))

    def _may_allocate_before_d(self, seq) -> bool:
        """Mooncake's rule (`MooncakeConnectorScheduler._may_allocate_before_d`):
        the pages pinned before decode's write requests and this request's fit
        the pool, and a request with per-request state finds a state slot. It
        also keeps room for the largest router-chunked request waiting to
        allocate; a simulated producer that answers early serves none
        (`topology.prefill_decode_table` refuses both), so that room is nothing here."""
        if seq.has_per_req_cache and (
            (len(self._state_pins) + 1) * self._state_slots_per_req > self._state_slots
        ):
            return False
        return self._pinned + self._pages(seq) <= self._pool_pages

    def _unpin(self, req_id) -> None:
        self._pinned -= self._pins.pop(req_id, 0)
        self._state_pins.discard(req_id)

    def note_scheduled_tokens(self, scheduled_seqs, num_scheduled_tokens) -> None:
        """Prefill under early handoff: tell the frontend to answer for each
        early source this batch commits prefill work to, as Mooncake's
        producer does (`MooncakeConnectorScheduler.note_scheduled_tokens`). A
        source allocated on a tick that schedules none of its prompt waits."""
        from atom.model_engine.sequence import SequenceStatus

        if not self._unanswered:
            return
        for seq, count in zip(scheduled_seqs.values(), num_scheduled_tokens):
            if (
                self._unanswered.get(seq.id) is seq
                and count > 0
                and seq.status != SequenceStatus.ABORTED
            ):
                del self._unanswered[seq.id]
                self._answers.send(seq.kv_transfer_params["transfer_id"].encode())

    def _chunked_alloc(self, seq, params) -> None:
        """Prefill: a chunked request allocated its prompt; its consumer's
        reads start from the write request's arrival, its blocks pinned. An
        early handoff's, allocated before decode's write request, publishes
        into a send no one reads yet, its pages pinned until that write
        request is in (`_take_write_requests`), which follows its answer."""
        tid = params["transfer_id"]
        read = self._reads.pop(tid, None)
        if params.get("pd_early_handoff"):
            send, pair = ChunkedSend.early(self._pages(seq)), None
            self._early[tid] = seq.id
            self._pins[seq.id] = len(seq.block_table)
            self._pinned += self._pins[seq.id]
            if seq.has_per_req_cache:
                self._state_pins.add(seq.id)
            self._unanswered[seq.id] = seq
        else:
            pair, blocks, a = read
            total = self._pages(seq)
            send = ChunkedSend(self._links[pair][0], a, max(0, total - blocks), total)
        self._sends[seq.id] = (send, pair, tid, seq.num_prompt_tokens)
        self._undo[seq.id] = read
        self._awaiting_send.add(str(seq.id))
        if self._pp_size > 1:
            pair, blocks, a = read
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
                if req_id in self._relayed:
                    continue  # repeated in a later metadata
                self._relayed[req_id] = None
                if len(self._relayed) > RETIRED_LIMIT:
                    self._relayed.popitem(last=False)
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
            # An early send's pages stay pinned until its write request is in.
            held[0].finish(self._rt.read_clock())
        elif held is not None and held[1] is None:
            # An early send no write request reached: its source goes, and
            # decode's write request, when it comes, fails.
            del self._sends[seq.id]
            del self._early[held[2]]
            self._unpin(seq.id)
            self._unanswered.pop(seq.id, None)
            self._due[seq.id] = self._rt.read_clock()
            self._retire(held[2])
        elif held is not None:
            # Its reads stop at once; what is written stays written, and
            # decode hears that its writer failed.
            del self._sends[seq.id]
            self._relay.pop(seq.id, None)
            self._due[seq.id] = self._rt.read_clock()
            self._fail(held[1], held[2], self._rt.read_clock())
        elif aborted and not self._stage:
            # It left before allocating, at its admission timeout or aborted.
            self._retire((seq.kv_transfer_params or {}).get("transfer_id"))
        self._waiting.pop(seq.id, None)
        seq.kv_transfer_params_output = None

    def _retire(self, transfer_id) -> None:
        """Prefill head: a chunked request left before allocating, so no
        source will serve its transfer: decode's write request for it, in now
        or still to come, fails, as Mooncake's dispatcher fails a retired
        transfer's reader (`_dispatch_ready_chunked_requests`). Without the
        failure decode keeps the request parked, its reservation charged to
        ``pd_admission``, for good."""
        if transfer_id is None:
            return
        self._retired[transfer_id] = None
        if len(self._retired) > RETIRED_LIMIT:
            self._retired.popitem(last=False)
        if (read := self._reads.pop(transfer_id, None)) is not None:
            pair, _, a = read
            self._fail(pair, transfer_id, a)

    def _fail(self, pair, transfer_id, c: float) -> None:
        """Prefill: tell decode that its chunked receive of `transfer_id`
        failed, the notice leaving at `c`, no earlier than now
        (`_notify_transfer_result` with ``success=False``)."""
        sock = self._done_socks.get(pair)
        if sock is None:
            raise UnboundSeam(
                f"no kv_write_done channel to {pair}: the run declares none, "
                "so a chunked transfer cannot tell decode its write failed"
            )
        at = max(c, self._rt.now) + self._latency_s
        sock.send(pickle.dumps((transfer_id, at, False)), at=at)
        logger.info(
            "compass: chunked KV transfer %s failed, told at %r", transfer_id, at
        )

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
                self._relay.pop(req_id, None)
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
        ready at the notice's arrival, its first token the prompt's last."""
        for (peer, rank), sock in (
            self._done_socks.items() if not self.is_producer else ()
        ):
            while sock.poll(0):
                transfer_id, at, *ok = pickle.loads(sock.recv())
                key = engine_id(peer), rank, transfer_id
                held = self._listening.get(key)
                if held is None:
                    continue
                seq, left, latest = held
                if ok and not ok[0]:
                    # Not at the top: `atom.utils` loads torch, and importing
                    # this package loads no device runtime.
                    from atom.utils import envs

                    # Its writer failed: no stage writes it any more. Mooncake's
                    # consumer reports the failure once a write that may still
                    # land cannot (``ATOM_PD_FAILED_WRITE_HOLD_S``), and the
                    # scheduler aborts the request (`_abort_failed_remote_receive`).
                    del self._listening[key]
                    self._failed[seq.id] = at + envs.ATOM_PD_FAILED_WRITE_HOLD_S
                    continue
                latest = max(latest, at)
                if left > 1:
                    self._listening[key] = [seq, left - 1, latest]
                    continue
                del self._listening[key]
                params = seq.kv_transfer_params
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

    def should_defer_free(self, seq) -> bool:
        return str(seq.id) in self._awaiting_send

    def send_finished(self, req_id) -> None:
        self._awaiting_send.discard(str(req_id))

    def cancel_preadmission(self, seq) -> None:
        """The scheduler took back an allocation it never dispatched: a chunked
        source it armed is undone, its consumer's read back among the reads,
        or, an early one's, never answered, its pins dropped, as Mooncake's
        producer undoes its own (`cancel_preadmission`); it waits to allocate
        again."""
        if seq.id in self._undo:
            read = self._undo.pop(seq.id)
            _, _, tid, _ = self._sends.pop(seq.id)
            self._awaiting_send.discard(str(seq.id))
            self._relay.pop(seq.id, None)
            if read is None:
                del self._early[tid]
                self._unpin(seq.id)
                self._unanswered.pop(seq.id, None)
            else:
                self._reads[tid] = read
        super().cancel_preadmission(seq)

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
        """Prefill: each write request released so far, pair by pair."""
        for other, sock in self._socks.items() if self.is_producer else ():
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
            if chunked and isinstance(chunked[0], tuple):
                # `write_tasks.WRITE_TASKS`: the decode ranks that ask.
                ranks, chunked = chunked[0], ()
            if blocks == "release":
                # Decode received every stage's chunked or served write.
                if (done := self._released.pop(req_id, None)) is not None:
                    self._due[done] = a
                continue
            if chunked and (blocks is not None or req_id in self._early):
                if not self._chunked:
                    raise ValueError(
                        f"a chunked write request for {req_id!r} reached a "
                        "producer without enable_chunked_transfer"
                    )
                if req_id in self._retired:
                    # Its request left before allocating (`_retire`).
                    self._fail(other, req_id, a)
                    continue
                if (source := self._early.pop(req_id, None)) is not None:
                    # An early send's reads start now; with no blocks decode
                    # finished the request first, and none are read.
                    send, _, tid, prompt = self._sends[source]
                    cursor = send.total if blocks is None else send.total - blocks
                    send.read(self._links[other][0], a, max(0, cursor))
                    self._sends[source] = (send, other, tid, prompt)
                    self._unpin(source)
                    continue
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
            if self._serve is not None and (
                self._stage or (other, req_id) in getattr(self, "_rank_writes", ())
            ):
                # A later stage serves its own layers' writes; the head holds
                # the request's blocks. On the head it is a request of ranks that
                # ask late, another's taken before it.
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
        if getattr(self, "_untaken", ()):
            self._listen()

    def process_completions(self, output):
        """Take the write requests released so far; post the ones queued with
        no forward to follow, at width one; report what the clock had reached
        at the previous call.

        Write requests still queued here were queued by a step that
        dispatched no forward: at DP width one none follows, and the device
        has only the last forward's work to finish. What waits for ranks that ask
        late leaves at the second such poll."""
        self._take_write_requests()
        if self._jobs or getattr(self, "_pool_waiting", ()):
            self._serve_settle(self._rt.now)
        if getattr(self, "_late_asks", ()) and self._late_polled:
            self._ask_late(followed=False)
        if self._queued and not self._dummies:
            self._post(self._device_end)
        elif self._queued and self._polled_queued:
            # A second poll and still no dummy: no rank of the group had a
            # forward to run, so none follows, and the device is idle now.
            self._post(self._device_end)
        self._polled_queued = bool(self._queued)
        self._late_polled = bool(getattr(self, "_late_asks", ()))
        # The engine's aggregation keeps one poll in flight, so a poll returns
        # the snapshot the workers took at the previous poll: report that one.
        now = self._rt.read_clock()
        if self._sends or self._notices:
            self._settle_chunked(now)
        if self._done_socks and not self.is_producer:
            self._heard()
        if self._shared:
            self._settle(now)
        if self._fabric_mode in ("post", "local"):
            self._fabric_settle(now)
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
            failed, self._failed_snapshot = self._failed_snapshot, [
                req_id for req_id, t in self._failed.items() if t <= now
            ]
            for req_id in self._failed_snapshot:
                del self._failed[req_id]
            output.failed_recving.update(failed)
        return output

    def has_pending_work(self) -> bool:
        """Keeps an idle decode engine polling until its parked requests are
        ready. A later prefill stage's sends keep none: each moves only at the
        stage's forwards, which wake it, and is settled to its end at its last
        one (`prefill_done`); a send whose request the head aborted midway gets
        no forward again, and polling for it kept the stage, and the run, from
        ever going idle.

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
            or (self._sends and not self._stage)
            or self._notices
            or self._listening
            or self._failed
            or self._failed_snapshot
            or self._released
            # A chunked request's write request is in: its admission is due.
            or bool(self._reads)
            or any(nic.busy() for nic in self._nics.values())
            or bool(self._awaiting)
            or (self._fabric_mode == "local" and self._own.busy())
            or self._jobs
            or bool(getattr(self, "_pool_waiting", ()))
            # A write request in and not yet taken: an idle prefill takes it
            # at the KV poll this asks for, and one for a retired chunked
            # transfer fails decode's receive on its arrival (`_retire`).
            or bool(self._untaken)
            or (self.is_producer and any(s.poll(0) for s in self._socks.values()))
        )

    def owes_own_event(self) -> bool:
        """Decode: whether it holds work its own clock settles, with no message
        to wait for first: a write request queued or left to ranks that ask
        late, a receive due, done or failed and not yet reported, a write it
        times on a NIC or awaits from LP fabric, or a write-done notice
        released and not yet read. A receive still listening for its notice
        (`_listening`) waits on a message and owes none; its notice's release
        voids a floor."""
        return bool(
            self._queued
            or self._late_asks
            or self._due
            or self._snapshot
            or any(self._held)
            or self._failed
            or self._failed_snapshot
            or self._awaiting
            or any(nic.busy() for nic in self._nics.values())
            or any(s.poll(0) for s in self._done_socks.values())
        )

    def quiet_until(self, now: float) -> float:
        """When a KV poll may first find anything to do here, were no message to
        come (`LPRuntime.quiet`): a transfer or a failed receive's report due;
        ``now`` while anything else waits on the clock (`CLOCK_WORK`), or a
        NIC's or LP fabric's writes. It reads no socket: a message released
        ends the wait, and the poll after it runs (`LPRuntime.dry_from`)."""
        if (
            any(getattr(self, name) for name in CLOCK_WORK)
            or any(self._held)
            or self._fabric_mode is not None
            or any(nic.busy() for nic in self._nics.values())
        ):
            return now
        return min((*self._due.values(), *self._failed.values()), default=math.inf)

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
            # COMPASS_KV_SERIAL_SLOTS: a forward not seen at its price joins now (logged).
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
        from compass.engines.atom.kv.stage_stream import window_of

        window = window_of(reply)
        if window is None or window[0] <= self._serial_l0:
            return
        self._serial_add(window)
        now = self._rt.now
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
        return state if nic is None else state + (nic.tl, nic.seq, len(nic.gets), len(nic.puts), len(nic.pend))

    def _next_stop(self) -> float:
        """`NOTICE_AT_DONE` (`LPRuntime.stop_fn`): the earliest end past now of
        a transfer this stage has started, were nothing new to come, or with
        write requests waiting for the send pool, of a write (`transfer.
        first_done`); ``inf`` with none. Projected again only once the clock
        passed it, or a decision, a take or a price changed the stage's state
        and a projection could then give another (`transfer.Projection.holds`:
        on the fluid, the stage's own decisions since leave it as it was). Under
        `write_tasks.WRITE_TASKS` no later than the next write request its
        listener takes, nor, with one waiting for a thread, than the next decided
        end of a write, which frees one after the write's notice has left."""
        now, state = self._rt.now, SimulatedKVConnectorScheduler._state(self)
        proj = getattr(self, "_stop_proj", None)
        unset = getattr(self, "_write_tasks", None) is None
        writes = unset and bool(self._pool_waiting)
        if (
            self._stop_at is None
            or self._stop_at <= now
            or state != self._stop_of
            and not (proj is not None and proj.holds(now, self._stop_new, writes))
        ):
            jobs = [job for job, *_ in self._jobs if job.done is None]
            seen: list = []
            self._stop_at = (
                first_done(
                    jobs,
                    now,
                    self._call_law,
                    self._call_gap,
                    self._wspans,
                    self._pool_cap,
                    writes=writes,
                    ps=getattr(self, "_nic", None),
                    seen=seen,
                )
                if jobs
                else math.inf
            )
            self._stop_proj, self._stop_new = (seen[0] if seen else None), math.inf
        self._stop_of = state
        if unset:
            return self._stop_at
        ahead = [w[2] for w in self._pool_waiting]
        if ahead:
            ahead += [end for end, _ in self._pool_ends]
        if self._untaken:
            ahead.append(self._next_receipt())
        return min([self._stop_at, *(t for t in ahead if t > now)])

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

    def _next_receipt(self) -> float:
        """`write_tasks.WRITE_TASKS`: when this stage's listener comes to the next
        message of requests."""
        return max(self._untaken[0][2], self._taken + self._write_tasks.receipt_s)

    def _listen(self) -> None:
        """`write_tasks.WRITE_TASKS`: this stage's listener takes the requests of each
        message it has come to by now one by one (`WriteTasks.receipts`), at the lock
        as it is then, and each write starts from there once a thread is free. Its
        caller settles the stage to now."""
        cls, now = SimulatedKVConnectorScheduler, self._rt.now
        law, lock = self._write_tasks, _contention(self)
        while self._untaken and (first := self._next_receipt()) <= now:
            pair, transfer_id, a, blocks, ranks = self._untaken.popleft()
            cls._serve_settle(self, now, first if first < now else None)
            k = max(1, self.contention_at(first)[0]) + self._nic.launching(first)
            receipts = law.receipts(a, self._taken, len(ranks), lock, k)
            for rank, t in zip(ranks, receipts):
                self._pool_waiting.append((pair, transfer_id, t, blocks, rank))
                self._taken = t
                if t < now:
                    # It starts before any call past its receipt is decided, which
                    # then meets its write.
                    cls._serve_settle(self, now, t)

    def _serve_take(self, pair, transfer_id, a: float, blocks: int, ranks=None) -> None:
        """This stage serves its layers' share of a write of `blocks` that
        arrived at `a` from decode rank pair `pair`; under
        `write_tasks.WRITE_TASKS`, the writes of decode's `ranks` of it, once its
        listener comes to their requests (`_listen`)."""
        unset = getattr(self, "_write_tasks", None) is None
        if unset != (ranks is None):
            on, off = ("decode", "prefill") if unset else ("prefill", "decode")
            raise ValueError(
                f"{WRITE_TASKS} is set on {on} and unset on {off}, as the write "
                f"request for {transfer_id!r} shows: set it on both sides"
            )
        if not unset:
            writes = RankWrites(self._serve.writes)
            self._rank_writes.setdefault((pair, transfer_id), writes)
            self._untaken.append((pair, transfer_id, a, blocks, ranks))
            return
        if getattr(self, "_pool_cap", None) is not None:  # COMPASS_KV_SEND_POOL
            self._pool_waiting.append((pair, transfer_id, a, blocks))
            if _contention(self) is not None and a < self._rt.now:
                # COMPASS_HOST_LAUNCH_RUN: it starts before any call past its arrival
                # is decided, which then meets its writes.
                SimulatedKVConnectorScheduler._serve_settle(self, self._rt.now, a)
            SimulatedKVConnectorScheduler._serve_settle(self, self._rt.now)
            return
        nbytes = self._transfer[self._stage].bytes_moved(blocks)
        job = StageServe(self._serve, a, nbytes)
        self._jobs.append((job, pair, transfer_id, blocks))
        self._serve_settle(self._rt.now)

    def pd_tasks(self, now: float) -> list:
        """This serving stage's write tasks in service at `now` or later, each
        ``(start, end, tasks)``: the transfers decided and not yet ended, the
        ended ones forgotten, then the ones not yet decided, to ``inf``
        (`HOST_LAUNCH_POOL`); nothing is decided by reading them."""
        self._tasks_ended[:] = [t for t in self._tasks_ended if t[1] > now]
        if getattr(self, "_serial", None) is not None:  # COMPASS_KV_SERIAL_SLOTS: each write until its own end
            return list(self._tasks_ended) + [(job.a, math.inf, 1) for job, *_ in self._jobs for _ in job.open_asks()]
        return list(self._tasks_ended) + [(job.a, math.inf, job.serve.writes) for job, *_ in self._jobs]

    def launch_pauses(self, t: float) -> list[float]:
        """`contention.LAUNCH_RUN`: the starts of this stage's writes, as far as
        decided, whose pause of a launch is not over at `t`. They are read off the
        writes, and none is forgotten by it: a later stage's launch can begin before
        its forward's call."""
        law, writes = _contention(self), self._serve.writes
        if self._write_tasks is not None:  # a task of its own, at its own start
            writes = 1
        begun = {job.a for job, *_ in self._jobs}
        begun.update(self._wspans.started(t - law.tau_s - writes * law.spread_s))
        starts = (s for a in sorted(begun) for s in law.write_starts(a, writes))
        return [s for s in starts if s > t - law.tau_s]

    def _in_service(self, t: float) -> tuple[int, int, int]:
        """`contention.LAUNCH_RUN`: at `t`, this stage's write tasks in
        service, its calls on the wire and its writes waiting for the device."""
        jobs = [job for job, *_ in self._jobs if job.a <= t]
        live = sum(1 for job in jobs for w in job.writes if w[1] > 0)
        tasks = min(self._pool_cap, live + self._wspans.count(t))
        return tasks, self._nic.on_wire(t), self._nic.idle.count(t)

    def contention_at(self, t: float) -> tuple[int, int]:
        """`contention.LAUNCH_RUN`: the writes that contend with a launch at
        `t` and the calls on the wire, as far as decided."""
        tasks, wire, idle = self._in_service(t)
        wire = min(wire, tasks)
        return max(0, tasks - wire - idle), wire

    def contention_cuts(self, t: float) -> list[float]:
        """`contention.LAUNCH_RUN`: the times past `t` at which
        `contention_at` changes, as far as decided."""
        nic = self._nic
        cuts = [f[2] for f in nic.flows.values()] + [job.a for job, *_ in self._jobs]
        for wire in (self._wspans, nic.ended, nic.idle):
            cuts += wire.after(t)
        return [x for x in cuts if x > t]

    def next_ask(self) -> float:
        """`host_rest.HOST_REST`: the earliest time at which a call of this stage that
        is not decided yet is asked, posted or ends, as far as known, so before
        which no write leaves the lock but as decided; ``inf`` for none."""
        asks = (e for job, *_ in self._jobs for e in job.open_asks())
        return min(asks, default=math.inf)

    def contention_mean(self, start: float, end: float) -> tuple[float, float]:
        """`contention.LAUNCH_RUN`: `contention_at` over a launch from `start`
        to `end`, by time."""
        cuts = [x for x in self.contention_cuts(start) if x < end]
        cuts = sorted({start, end, *cuts})
        spans = [(b - a, self.contention_at(a)) for a, b in itertools.pairwise(cuts)]
        whole = max(end - start, 1e-12)
        return tuple(sum(s * x[i] for s, x in spans) / whole for i in (0, 1))

    def _contention_heads(self, job, t: float) -> None:
        """`contention.LAUNCH_RUN`: `job`, a transfer that starts its writes
        at `t` one after the other: each one's first ask lies its head after."""
        tasks, wire, idle = self._in_service(t)
        law, launching = _contention(self), self._nic.launching(t)
        for j, w in enumerate(job.writes):
            m = min(self._pool_cap, tasks + j + 1) - wire - idle
            w[0] += law.head(job.n, max(1, m) + launching)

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
        True if any started. Under `write_tasks.WRITE_TASKS` each is one write."""
        serial = getattr(self, "_serial", None)
        serve = (
            self._serve
            if getattr(self, "_write_tasks", None) is None
            else self._one_write
        )
        if serial is not None:  # COMPASS_KV_SERIAL_SLOTS: each write until its own end
            asks = [e for job, *_ in self._jobs for e in job.open_asks()]
            held, bound = len(asks), min(asks, default=math.inf)
            if getattr(self, "_write_tasks", None) is not None:
                # None ahead of the clock, where a launch it would meet can still begin.
                bound = min(bound, now)
        else:
            undecided = [job for job, *_ in self._jobs if job.done is None]
            held = sum(job.serve.writes for job in undecided)
            bound = min((job.next_ask() for job in undecided), default=math.inf)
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
            if rank:
                nbytes /= self._serve.writes
            if serial is not None:
                workers, created = serial.take(t, serve.writes)
                for i in created:
                    logger.info("compass: KV send worker %d created, stage %d, at %r simulated s", i, self._stage, t)
                job = SerialServe(
                    serve,
                    t,
                    nbytes,
                    workers,
                    SERIAL_WORKERS,
                    self._serial_tl.launched,
                )
                job.first = rank[0] if rank else 0
            else:
                job = StageServe(serve, t, nbytes)
            if serial is not None and getattr(self, "_hh", None) is not None:  # COMPASS_KV_HELPER_HOST: the law, B per write
                job.hh, job.hh_b = self._hh, [0.0] * len(job.writes)
            if _contention(self) is not None:  # COMPASS_HOST_LAUNCH_RUN: its heads
                SimulatedKVConnectorScheduler._contention_heads(self, job, t)
            self._jobs.append((job, pair, transfer_id, blocks))
            if getattr(self, "_notice", False):  # a projected stop never saw it
                _input_seen(self, -math.inf)
            # A line a transfer's start: DEBUG, formatted and written only when DEBUG is on.
            logger.debug(
                "compass: KV send pool, stage %d: transfer %s %s at %r, "
                "started at %r simulated s, %d of %d tasks",
                self._stage,
                transfer_id,
                f"write {rank[0]} taken" if rank else "arrived",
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
        serial = getattr(self, "_serial", None)
        calls = getattr(self, "_call_law", None) if serial is not None else None
        if calls is not None:
            # COMPASS_KV_CALL_GAP: the stage's calls across its writes, in post order
            # (`settle_serial`); each job's `advance` below then finds them decided.
            nic = getattr(self, "_nic", None)
            if not self._call_said:
                self._call_said = True
                logger.info(
                    "compass: KV call law, stage %d: gap %s, %r",
                    self._stage,
                    self._call_gap,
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
                    self._wspans,
                    self._pool_cap,
                )
        for job, pair, transfer_id, blocks in self._jobs:
            if serial is not None:  # COMPASS_KV_SERIAL_SLOTS
                c = job.advance(now if horizon is None else horizon, None, before=horizon is not None)
                for j, end in job.ended():
                    serial.free(job.workers[j], end)
                    self._pool_ends.append((end, 1))
                    if launch_pool_on():
                        self._tasks_ended.append((job.a, end, 1))
                    # Lines a write: DEBUG, formatted and written only when DEBUG is on.
                    logger.debug(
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
                        logger.debug(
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
            if getattr(self, "_write_tasks", None) is not None:
                # `write_tasks.WRITE_TASKS`: done with the last of its ranks' writes.
                writes = self._rank_writes[pair, transfer_id]
                if not writes.ended(job.a, c, c_n):
                    continue
                del self._rank_writes[pair, transfer_id]
                started, c, c_n = writes.start, writes.end, writes.notice
            at = max(c_n, now) + self._latency_s
            sock.send(pickle.dumps((transfer_id, at)), at=at)
            if serial is not None:
                logger.debug(
                    "compass: KV write-done, stage %d: transfer %s done at %r, sent at %r, decided at %r simulated s",
                    self._stage,
                    transfer_id,
                    c_n,
                    max(c_n, now),
                    now,
                )
            # INFO: scripts/compass/serve_fit.py and cctraces_sim.sh read this line.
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
            self._wspans.forget_before(floor)
            if getattr(self, "_nic", None) is not None:
                if floor > self._nic.tl and getattr(self, "_notice", False):  # the fluid runs on from tl, through this
                    _input_seen(self, -math.inf)
                self._nic.forget_before(floor)
