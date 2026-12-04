# SPDX-License-Identifier: MIT
"""Each Mooncake KV write of a recorded P/D run, stamped on the calls that serve it.

Once the recording runner's `allocate_kv_cache` has built a Mooncake connector,
`install` wraps the connector's methods on the instance, or those of the one a
multi connector holds (`kv_connector: multi`, as a prefill instance with an
offload tier runs): ATOM's code is unchanged, and a run that does not record
wraps nothing. Every worker, each TP rank included, records its own writes in
``dp<rank>.tp<rank>.writes.jsonl`` of the record directory (pipeline stage `k`
above 0: ``pp<k>.dp<rank>.tp<rank>.writes.jsonl``), named by its connector's
ranks and replaced at install. Its lines are kept in memory and written at the runner's
`exit`, so no file call or JSON encoding runs on the transfer path. Times are
the runner's step clock, the worker's monotonic clock.

A producer rank writes a line per write request a send worker serves
(`_serve_write`): the request's ``request_id`` (decode's), ``transfer_id``
(prefill's) and ``write_nonce``; ``t_receipt_ns``, when the rank's listener
took the request in; ``t_serve_ns``, the send worker's ``[start, end]``;
``rdma``, ``[start, end, bytes]`` per `_rdma_write` call, the bytes it was
handed; ``hca``, the HCA of the engine those calls wrote through, the rail
`RailEnginePool` started it for or else the rank's own, absent where no call
ran; and ``t_notify_ns``, ``[enter, exit]``, and ``success`` of its first
write-done (`_notify_transfer_result`).

A consumer rank writes a line per write-done it receives
(`_record_write_done`), the first of each producer's repeats: ``request_id``,
the producer's ``pp_rank`` and ``tp_rank``, ``write_nonce``, ``success`` and
``t_write_done_ns``, when it arrived. A write's line joins its write-done's on
``request_id``, ``write_nonce`` and the producer's ranks.

The write-done's line also says when its write request left: ``t_load_ns``,
when `start_load_kv` took the step's metadata that asked for it, the engine
having admitted the request; ``t_post_ns``, when it was queued for the
write-request thread (`_enqueue_write_requests`); ``t_sync_ns``, when that
thread took it off the queue, with the requests queued beside it, and began
the wait it posts them after (`_post_queued_write_requests`: the return of its
wait on the queue's condition, the one wait that condition serves); and
``t_send_ns``, ``[enter, exit]`` of each `_send_on_socket` call that sent it,
one per producer stage, after that wait. The wait is on each request's write
fence, the stream event `start_load_kv` recorded once its memory was assigned
(`_record_write_fence`, ROCm/ATOM #4064), or with
``ATOM_PD_WRITE_EVENT_FENCE=0``, or a request without one, a device
synchronize. Between ``t_sync_ns`` and the first send's enter the device ran
the forwards launched before the fence (before the synchronize, every forward
already launched), so which forwards a write request waited for is read off
these stamps and the step record (#3720: on r256 a request's send came a
forward later than on r128b). A write request that no write-done answered by the
record's end has a line of its own with those stamps, ``request_id`` and
``write_nonce``; ``t_sync_ns`` is None on one the thread never took. Where the
thread polled the requests' fences (`_wait_write_fences`, #4064's
``WRITE_FENCE_POLL_S`` sleeps between ``query`` calls), the line also says
``t_fence_ns``, ``[enter, exit]`` of that wait, ``fence_polls``, the queries
it made, and ``t_fence_busy_ns``, when the last query that found a fence still
running returned (None where the first found them done), so the event's end
lies between it and the next query; all three None after a device synchronize.

A chunked transfer (ROCm/ATOM #3773 + #3976: early handoff, or the router's
chunked dispatch) never reaches `_serve_write`: its write request waits on the
producer until the prefill it reads has published blocks, and a send worker
then runs `_execute_chunked_transfer`, a chunk per publication it finds. A
producer rank writes ``dp<rank>.tp<rank>.chunks.jsonl`` beside its writes,
whole at `exit`, two kinds of line (``kind``):

- ``source``, per prefill that published chunks on this rank: its
  ``transfer_id``, prefill's ``request_id``, its ``blocks`` and ``tokens``, and
  ``published``, ``[t, ready blocks]`` per forward that published it
  (`publish_prefill_chunks`, entered as the forward returns to the host and
  records the GPU event its chunks wait on), in order.
- ``write``, per write request a send worker served chunked: decode's
  ``request_id``, ``transfer_id``, ``write_nonce`` and ``consumer_tp_rank``;
  ``t_receipt_ns``, when the listener queued it (absent where the dispatch
  never saw it queued); ``t_serve_ns``, the send worker's ``[start, end]``;
  ``chunks``, per chunk ``blocks``, ``[offset, end)`` of prefill's block
  table, ``t_wait_ns``, ``[enter, exit]`` of `ChunkedPrefill.wait_chunk`,
  ``t_exec_ns``, ``[enter, exit]`` of the block write that sent it, and
  ``rdma``, ``[start, end, bytes, label]`` per `_rdma_write` call; the time
  from ``t_wait_ns``'s exit to ``t_exec_ns``'s enter is the send thread's
  synchronize on the chunk's GPU event; ``t_handoff_ns``, ``[enter, exit]``
  of `wait_handoff`, and ``t_finish_ns``, when prefill's last forward handed
  over its first token (`ChunkedPrefill.finish`, its ``updated``); ``final``,
  the state write after it (its slot regions and the staging row of a model
  with per-request state), ``t_exec_ns`` and ``rdma`` as a chunk's, None where
  the model has none; ``hca``, ``t_notify_ns`` and ``success`` of its
  write-done, which carries the handoff, as a write's line has them.

A consumer rank writes ``dp<rank>.tp<rank>.recvs.jsonl``, whole at `exit`, a
line per receive it completed (`_complete_recv`, on the listener thread that
took the last producer rank's write-done, or through its landing receiver,
which is handed the stamped method): ``request_id``, ``failed``,
``t_complete_ns``, ``[enter, exit]`` (the state slot's scatter and the block
fence included), ``t_finished_ns``, the return of the `get_finished` that
handed it to the runner, done or failed (None where none did), and
``handoff``, whether a chunked transfer's handoff came with it
(``received_handoffs``).
"""

import functools
import json
import os
import threading

#: A consumer's stamps of its write-request thread's wait on the write fences.
FENCE_STAMPS = ("t_fence_ns", "fence_polls", "t_fence_busy_ns")
#: A consumer's stamps of a write request, on its write-done's line.
REQUEST_STAMPS = ("t_load_ns", "t_post_ns", "t_sync_ns", "t_send_ns", *FENCE_STAMPS)
#: The files beside a worker's writes: a producer's chunked transfers, a
#: consumer's completed receives.
CHUNKS, RECVS = ".chunks.jsonl", ".recvs.jsonl"


class _TakeStamped:
    """A consumer's write-request condition, `cv`, stamping on `record` when
    each `wait_for` returns on the thread that called it: the write-request
    thread taking the queue, right before its wait on the write fences. Everything
    else is the condition's own."""

    def __init__(self, cv, record) -> None:
        self._cv, self._record = cv, record

    def __enter__(self):
        return self._cv.__enter__()

    def __exit__(self, *exc):
        return self._cv.__exit__(*exc)

    def wait_for(self, predicate, timeout=None):
        got = self._cv.wait_for(predicate, timeout)
        self._record.taken.t = self._record.clock()
        self._record.taken.fence = None
        return got

    def __getattr__(self, name):
        return getattr(self._cv, name)


class _Polled:
    """A write fence, `event`, counting each `query` the write-request thread
    makes into `polls`, ``[queries, when the last that found it busy returned]``."""

    def __init__(self, event, polls, clock) -> None:
        self._event, self._polls, self._clock = event, polls, clock

    def query(self):
        done = self._event.query()
        self._polls[0] += 1
        if not done:
            self._polls[1] = self._clock()
        return done


class _Source:
    """A chunked reader's `ChunkedPrefill`, `state`, whose waits stamp the
    reader line `record` holds for this thread; anything else is the state's
    own."""

    def __init__(self, state, record) -> None:
        self._state, self._record = state, record

    def __getattr__(self, name):
        return getattr(self._state, name)

    def wait_chunk(self, src_block_offset, src_blocks_per_dst_block=1):
        r = self._record
        enter = r.clock()
        got = self._state.wait_chunk(
            src_block_offset=src_block_offset,
            src_blocks_per_dst_block=src_blocks_per_dst_block,
        )
        part = {
            "blocks": [src_block_offset, got[2]],
            "t_wait_ns": [enter, r.clock()],
            "rdma": [],
        }
        r.chunking.line["chunks"].append(part)
        r.chunking.pending = part
        return got

    def wait_handoff(self):
        r = self._record
        enter = r.clock()
        got = self._state.wait_handoff()
        line = r.chunking.line
        line["t_handoff_ns"] = [enter, r.clock()]
        # `finish` set it as it handed the handoff over: no publication follows.
        line["t_finish_ns"] = round(self._state.updated * 1e9)
        r.chunking.pending = {"final": True, "rdma": []}
        return got


class WriteRecord:
    """One worker's write lines, stamped by its connector's wrapped methods."""

    def __init__(self, connector, path, clock) -> None:
        from atom.kv_transfer.disaggregation.mooncake.mooncake_connector import (
            PD_TRANSFER_DEADLINE_S,
        )

        self.connector, self.clock = connector, clock
        self.deadline_s = PD_TRANSFER_DEADLINE_S
        self.file = path.open("w")
        self.lines: list[dict] = []
        self.serving = threading.local()  # the line of the write a send worker serves
        self.heard: set[tuple] = set()  # the write-dones already stamped
        # When this thread last took the write-request queue (`_TakeStamped`).
        self.taken = threading.local()
        # A producer's chunked transfers: each prefill's publications by
        # transfer id, each write request the listener queued by its id (the
        # request kept, so the id is not reused), the reader lines served, and
        # the reader a send worker runs (`_Source`). A consumer's receives.
        self.sources: dict = {}
        self.received: dict = {}
        self.readers: list[dict] = []
        self.chunking = threading.local()
        self.recvs: dict = {}
        stem = path.name[: -len(".writes.jsonl")]
        self.extra = path.with_name(stem + (CHUNKS if connector.is_producer else RECVS))
        c = connector
        if c.is_producer:
            c._serve_write = functools.partial(self.serve_write, c._serve_write)
            c._rdma_write = functools.partial(self.rdma_write, c._rdma_write)
            c._notify_transfer_result = functools.partial(
                self.notify_transfer_result, c._notify_transfer_result
            )
            c.publish_prefill_chunks = functools.partial(
                self.publish_prefill_chunks, c.publish_prefill_chunks
            )
            c._dispatch_ready_chunked_requests = functools.partial(
                self.dispatch_ready_chunked_requests,
                c._dispatch_ready_chunked_requests,
            )
            c._execute_chunked_transfer = functools.partial(
                self.execute_chunked_transfer, c._execute_chunked_transfer
            )
            for name in ("_execute_block_transfer", "_execute_block_slot_transfer"):
                setattr(c, name, functools.partial(self.execute_part, getattr(c, name)))
        else:
            c._record_write_done = functools.partial(
                self.record_write_done, c._record_write_done
            )
            c.start_load_kv = functools.partial(self.start_load_kv, c.start_load_kv)
            c._enqueue_write_requests = functools.partial(
                self.enqueue_write_requests, c._enqueue_write_requests
            )
            c._send_on_socket = functools.partial(
                self.send_on_socket, c._send_on_socket
            )
            # Built in the connector's constructor, before any write request
            # starts the thread that waits on it.
            if getattr(c, "_write_cv", None) is not None:
                c._write_cv = _TakeStamped(c._write_cv, self)
            c._wait_write_fences = functools.partial(
                self.wait_write_fences, c._wait_write_fences
            )
            c._complete_recv = functools.partial(self.complete_recv, c._complete_recv)
            # A landing receiver (MLA or PAGE landing) completes its requests
            # through the method it was handed as the connector registered
            # its caches, before this: hand it the stamped one.
            landing = getattr(c, "_landing", None)
            if getattr(landing, "_finish", None) is not None:
                landing._finish = c._complete_recv
            c.get_finished = functools.partial(self.get_finished, c.get_finished)
        # The worker's `start_load_kv` in progress: its receives, in the order
        # it walks them, how many it has queued, and its entry.
        self.loading = threading.local()
        self.posted: dict = {}  # id(parts) -> (parts, request stamps), until sent
        self.requested: dict = {}  # request id -> its write request's stamps

    def serve_write(self, call, request_data):
        keys = ("request_id", "transfer_id", "write_nonce")
        line = {k: request_data.get(k) for k in keys}
        # The listener stamps the transfer deadline as it takes the request in.
        deadline = request_data.get("_deadline")
        if deadline is not None:
            line["t_receipt_ns"] = round((deadline - self.deadline_s) * 1e9)
        line["rdma"] = []
        self.serving.line = line
        start = self.clock()
        try:
            return call(request_data)
        finally:
            line["t_serve_ns"] = [start, self.clock()]
            self.serving.line = None
            self.lines.append(line)

    def rdma_write(self, call, target, src_addrs, dst_addrs, sizes, *args, **kwargs):
        line = getattr(self.serving, "line", None)
        part = getattr(self.chunking, "part", None)
        start = self.clock()
        reply = call(target, src_addrs, dst_addrs, sizes, *args, **kwargs)
        if line is not None:
            line["rdma"].append([start, self.clock(), int(sum(sizes))])
            line.setdefault("hca", self.hca(kwargs.get("engine")))
        if part is not None:
            # `_rdma_write(target, srcs, dsts, sizes, req_id, label, ...)`.
            label = args[1] if len(args) > 1 else kwargs.get("label")
            part["rdma"].append([start, self.clock(), int(sum(sizes)), label])
            self.chunking.line.setdefault("hca", self.hca(kwargs.get("engine")))
        return reply

    def hca(self, engine):
        """The HCA `engine` writes through: the rail the pool started it for,
        else the rank's own (None over TCP)."""
        # Copied: another send worker may start a rail meanwhile.
        rails = dict(getattr(self.connector._rail_pool, "_engines", {}))
        own = ",".join(self.connector.ib_devices) or None
        return next((d for d, e in rails.items() if e is engine), own)

    def notify_transfer_result(self, call, request_data, *, success, **kwargs):
        line = getattr(self.serving, "line", None)
        if line is None:
            line = getattr(self.chunking, "line", None)
        enter = self.clock()
        # `kwargs`: ATOM #3907's `started_writes`, passed on
        reply = call(request_data, success=success, **kwargs)
        if line is not None and "t_notify_ns" not in line:
            line["t_notify_ns"] = [enter, self.clock()]
            line["success"] = success
        return reply

    def record_write_done(
        self, call, req_id, pp_rank, tp_rank=0, write_nonce=0, **kwargs
    ):
        received = self.clock()
        key = (req_id, pp_rank, tp_rank, write_nonce)
        if key not in self.heard:  # the producer resends each write-done
            self.heard.add(key)
            line = {
                "request_id": req_id,
                "pp_rank": pp_rank,
                "tp_rank": tp_rank,
                "write_nonce": write_nonce,
                "success": kwargs.get("success", True),
                "t_write_done_ns": received,
            }
            asked = self.requested.get(req_id)
            # None: a landing request, whose nonce the receiver keeps.
            if asked is not None and asked["write_nonce"] in (None, write_nonce):
                asked["answered"] = True
                line.update((k, asked[k]) for k in REQUEST_STAMPS)
            self.lines.append(line)
        return call(req_id, pp_rank, tp_rank, write_nonce, **kwargs)

    def start_load_kv(self, call, metadata):
        receives = getattr(metadata, "reqs_to_recv", None)
        if not receives:
            return call(metadata)
        loading = self.loading
        loading.ids, loading.next, loading.t = list(receives), 0, self.clock()
        try:
            return call(metadata)
        finally:
            loading.ids = None

    def enqueue_write_requests(self, call, write_requests, *args, **kwargs):
        loading = self.loading
        ids = getattr(loading, "ids", None)
        if ids is not None:
            # `start_load_kv` queues each receive it takes, in its order, once
            # it is pending; one it refuses is never pending.
            pending = self.connector._pending_recv
            while loading.next < len(ids) and ids[loading.next] not in pending:
                loading.next += 1
            if loading.next < len(ids):
                req_id = ids[loading.next]
                loading.next += 1
                stamps = {
                    "request_id": req_id,
                    "write_nonce": self.connector._pending_recv_nonce.get(req_id),
                    "t_load_ns": loading.t,
                    "t_post_ns": self.clock(),
                    "t_sync_ns": None,
                    "t_send_ns": [],
                    **dict.fromkeys(FENCE_STAMPS),
                    "answered": False,
                }
                self.requested[req_id] = stamps
                for _, parts in write_requests:
                    self.posted[id(parts)] = (parts, stamps)
        # The rest, as ATOM passes them: the requests' write fence (#4064).
        return call(write_requests, *args, **kwargs)

    def send_on_socket(self, call, addr, parts, *args, **kwargs):
        posted = self.posted.pop(id(parts), None)
        enter = self.clock()
        reply = call(addr, parts, *args, **kwargs)
        if posted is not None:
            stamps = posted[1]
            stamps["t_send_ns"].append([enter, self.clock()])
            if stamps["t_sync_ns"] is None:
                stamps["t_sync_ns"] = getattr(self.taken, "t", None)
                fence = getattr(self.taken, "fence", None)
                if fence is not None:
                    stamps.update(zip(FENCE_STAMPS, fence))
        return reply

    def wait_write_fences(self, call, events):
        """The write-request thread's poll of `events`, the fences of the
        requests it took (#4064), stamped for those requests' first sends."""
        polls = [0, None]
        enter = self.clock()
        done = call([_Polled(e, polls, self.clock) for e in events])
        self.taken.fence = ([enter, self.clock()], polls[0], polls[1])
        return done

    def complete_recv(self, call, req_id, failed, *args, **kwargs):
        """`_complete_recv`'s stamps around ATOM's own call, which passes on
        whatever else it takes (ATOM #3907's `started_writes`)."""
        line = {
            "request_id": req_id,
            "failed": bool(failed),
            "t_complete_ns": [self.clock(), None],
            "t_finished_ns": None,
            "handoff": False,
        }
        # Kept before the call: `get_finished` may hand it over before it returns.
        self.recvs[req_id] = line
        try:
            return call(req_id, failed, *args, **kwargs)
        finally:
            line["t_complete_ns"][1] = self.clock()

    def get_finished(self, call):
        out = call()
        done, failed = out.finished_recving, out.failed_recving
        if done or failed:
            now, handoffs = self.clock(), out.received_handoffs
            for req_id in (*done, *failed):
                line = self.recvs.get(req_id)
                if line is not None and line["t_finished_ns"] is None:
                    line["t_finished_ns"] = now
                    line["handoff"] = req_id in handoffs
        return out

    def publish_prefill_chunks(self, call, batch):
        """The forward's publication of its prefills' chunks, stamped per
        chunked prefill it advanced, at its entry, where ATOM records the
        GPU event its chunks wait on."""
        c = self.connector
        if not c._chunked_local_ids:
            return call(batch)
        now = self.clock()
        reply = call(batch)
        for req_id in batch.req_ids[: batch.total_seqs_num_prefill]:
            transfer_id = c._chunked_local_ids.get(req_id)
            state = c._chunked_prefills.get(transfer_id)
            if state is None:
                continue
            source = self.sources.get(transfer_id)
            if source is None:
                source = self.sources[transfer_id] = {
                    "kind": "source",
                    "transfer_id": transfer_id,
                    "request_id": state.req_id,
                    "blocks": len(state.block_ids),
                    "tokens": state.num_tokens,
                    "published": [],
                }
            source["published"].append([now, state.num_ready_blocks])
        return reply

    def dispatch_ready_chunked_requests(self, call):
        """ATOM's dispatch of the chunked write requests queued, each first
        noted with when the listener queued it, before it can be handed to a
        send worker."""
        pending = self.connector._pending_chunked_requests
        if pending:
            for data, queued_at in list(pending):
                if id(data) not in self.received:
                    self.received[id(data)] = (data, queued_at)
        return call()

    def execute_chunked_transfer(self, call, request_data, state):
        keys = ("request_id", "transfer_id", "write_nonce")
        line = {"kind": "write", **{k: request_data.get(k) for k in keys}}
        line["consumer_tp_rank"] = request_data.get("consumer_tp_rank", 0)
        queued = self.received.pop(id(request_data), None)
        if queued is not None and queued[0] is request_data:
            line["t_receipt_ns"] = round(queued[1] * 1e9)
        line.update(chunks=[], t_handoff_ns=None, t_finish_ns=None, final=None)
        chunking = self.chunking
        chunking.line, chunking.pending, chunking.part = line, None, None
        start = self.clock()
        try:
            return call(request_data, _Source(state, self))
        finally:
            line["t_serve_ns"] = [start, self.clock()]
            chunking.line = chunking.pending = chunking.part = None
            self.readers.append(line)

    def execute_part(self, call, *args, **kwargs):
        """A block write of a chunked reader: the chunk its last wait found,
        or after its handoff the final state write; any other is ATOM's."""
        chunking = self.chunking
        part = getattr(chunking, "pending", None)
        if part is None:
            return call(*args, **kwargs)
        chunking.pending, chunking.part = None, part
        if part.pop("final", False):
            chunking.line["final"] = part
        enter = self.clock()
        try:
            return call(*args, **kwargs)
        finally:
            part["t_exec_ns"] = [enter, self.clock()]
            chunking.part = None

    def write(self) -> None:
        """Append the lines kept so far to the file, flushed, and a line for
        each write request no write-done has answered; and write the chunked
        transfers (a producer's) or the receives (a consumer's) whole."""
        for req_id, asked in list(self.requested.items()):
            if not asked["answered"]:
                self.lines.append(
                    {"request_id": req_id, "write_nonce": asked["write_nonce"]}
                    | {k: asked[k] for k in REQUEST_STAMPS}
                )
            del self.requested[req_id]
        lines, self.lines = self.lines, []
        self.file.write("".join(json.dumps(line) + "\n" for line in lines))
        self.file.flush()
        # Whole, every line so far: the chunked transfers or the receives.
        if self.connector.is_producer:
            extra = [*self.sources.values(), *self.readers]
        else:
            extra = list(self.recvs.values())
        part = self.extra.with_name(self.extra.name + ".part")
        part.write_text("".join(json.dumps(line) + "\n" for line in extra))
        part.replace(self.extra)


def mooncake(connector):
    """`connector` if it is Mooncake's P/D connector, else the one a multi
    connector holds among its subs (a prefill instance writing KV to decode
    beside an offload tier, the Mooncake Store's), else None."""
    subs = getattr(connector, "_connectors", None) or [connector]
    return next((c for c in subs if hasattr(c, "_serve_write")), None)


def install(runner):
    """The `WriteRecord` of `runner`'s Mooncake connector, its own or a multi
    connector's, if the run records its steps (`ENV`); else None, and nothing
    is wrapped."""
    from atom.compass.parity import ENV, record_dir
    from atom.utils.forward_context import get_kvconnector

    directory = os.environ.get(ENV)
    c = mooncake(get_kvconnector()) if directory else None
    if c is None:
        return None
    name = (f"pp{c.pp_rank}." if c.pp_rank else "") + f"dp{c.dp_rank}.tp{c.tp_rank}"
    path = record_dir(directory, runner.config) / f"{name}.writes.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return WriteRecord(c, path, runner.step_clock_ns)
