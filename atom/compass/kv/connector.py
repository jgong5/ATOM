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
sends for it to every decode rank (`atom.compass.run._planned_transfer`): to a
TP4 DCP4 decode four of its pages, one a rank, and to a TP4 MLA decode without
DCP four copies of one. A producer rank above TP1 keeps one decode rank's
block, though it may serve several (#4639).
Both ends feed the model the same writes in the
same order, so write-done is not a message: both already know its time. The write
request travels over the zmq address at ``kv_transfer_config[WRITE_REQ_KEY]``,
which prefill binds and decode connects to.

Above DP width one, or above one deployment of a side, each decode and
prefill rank pair has its own channel and address, the configured port plus
the pair's index among the run's write-request channels. Decode sends to the
prefill deployment the relayed ``remote_engine_id`` names (`engine_id`), at
the rank its ``dp_rank`` names, and a prefill rank refuses a write request
for another rank. A chunked request reaches decode before prefill has named
itself, so it carries no ``remote_engine_id``: above one prefill deployment,
decode writes to the engine of the prefill frontend the router LP names,
``compass_prefill``.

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
(`atom.compass.kv.fabric`, ``COMPASS_NIC_MODEL=1``), decode posts each write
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

The worker half reports nothing. The engine still builds and polls it.
"""

from __future__ import annotations

import collections
import itertools
import logging
import math
import pickle
import weakref
from typing import ClassVar

from atom.compass.kv.handoff import SIMULATED_ENGINE_ID, transfer_params, whole_number
from atom.compass.kv.transfer import (
    ChunkedSend,
    Link,
    SharedNic,
    TransferModel,
    chunk_writes,
)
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

#: How many retired chunked transfer ids a producer remembers, as Mooncake's
#: ``CHUNKED_RETIRED_TRANSFER_LIMIT`` bounds its own.
RETIRED_LIMIT = 1 << 16


def engine_id(lp: str) -> str:
    """The engine id a producer that is engine LP `lp` gives: one label, with
    the deployment's index when it is one of several (``engine-P1``), on any
    of its pipeline stages (``engine-P1-pp0``)."""
    lp = lp.partition("-pp")[0]
    index = lp.removeprefix("engine-P") if lp.startswith("engine-P") else ""
    return f"{SIMULATED_ENGINE_ID}-p{index}" if index else SIMULATED_ENGINE_ID


#: The consumers built in this process, each told of every forward its
#: engine's workers return (`forward_returned`).
_CONSUMERS: weakref.WeakSet[SimulatedKVConnectorScheduler] = weakref.WeakSet()
#: The chunked producers built in this process, each told of every forward and
#: the batch it ran.
_CHUNKED: weakref.WeakSet[SimulatedKVConnectorScheduler] = weakref.WeakSet()


def forward_returned(reply, batch=None) -> None:
    """Tell each consumer built in this process that its engine's workers
    returned the forward, or the DP group's dummy, whose reply is `reply`: its
    device work ends at the reply's ``device_end``, the runner's
    `HostDeviceRecurrence` end, or with none at its return; and each chunked
    producer which prompts the forward's `batch` computed, by then.
    `atom.compass.run.engine` has the engine's `call_func` call this."""
    end = getattr(reply, "device_end", None)
    for consumer in list(_CONSUMERS):
        consumer.device_done(end)
    if batch is not None:
        for producer in list(_CHUNKED):
            producer.prefill_done(end, batch)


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

    def __init__(self, config) -> None:
        import zmq

        from atom.utils import clock

        kv_config = _kv_config(config)
        self.is_producer = _is_producer(kv_config)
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
            from atom.compass.backends import copy_contention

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
        if self._stage:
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
        self._peers = {engine_id(peer): peer for peer, _ in self._socks}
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
        self._fabric_setup()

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

    def _fabric_setup(self) -> None:
        """Under the run file's ``fabric`` entry: decode posts to LP fabric
        (``post`` under the NIC model, ``egress`` under the Store model alone),
        prefill moves its own writes in an engine of its own (``local``)."""
        from atom.compass import run as compass_run
        from atom.compass.kv import fabric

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
            self._listening[params["transfer_id"]] = [
                seq,
                params.get("remote_pp_size", 1),
                -math.inf,
            ]
        self._queued.append((seq.id, params, blocks))

    def device_done(self, end: float | None) -> None:
        """Decode: the forward the engine dispatched last returned, its device
        work ending at `end`, or with None at its return: every write request
        queued before it leaves then, no earlier than now. Mooncake's
        write-request thread synchronizes the device, and with it this
        forward, which the engine launched first, before it posts them."""
        now = self._rt.now
        self._device_end = max(self._device_end, now if end is None else end)
        self._post(self._device_end)
        self._polled_queued = False

    def _post(self, t: float) -> None:
        """Decode: send every queued write request, leaving at `t`, no earlier
        than now, and time its write from its arrival."""
        a = max(t, self._rt.now) + self._latency_s
        for req_id, params, blocks in self._queued:
            key, _ = self._send(params, blocks, a)
            if not params.get("chunked_transfer"):
                self._write(key, req_id, a, blocks, self._latency_s)
            # A chunked transfer's write-done comes from prefill (`_heard`).
        self._queued.clear()

    def _send(self, params, blocks, a=None) -> tuple[tuple[str, int], float]:
        """Decode: send the request's write request, or with `blocks` None its
        notice that none will come, to the prefill deployment and rank that
        served it, arriving at `a`, by default after the channel's latency;
        its rank pair and its arrival there."""
        peers = self._peers
        chunked = bool(params.get("chunked_transfer"))
        if len(peers) == 1:
            peer = next(iter(peers.values()))
        elif chunked:
            front = params["compass_prefill"].removeprefix("frontend-")
            peer = peers[engine_id(f"engine-{front}")]
        else:
            peer = peers[params["remote_engine_id"]]
        # A chunked request was sent here by the router, which names prefill's
        # DP rank as remote_dp_rank, never prefill's own dp_rank.
        rank = params.get("remote_dp_rank", 0) if chunked else params.get("dp_rank")
        key = peer, rank if self._wide else 0
        a = self._rt.now + self._latency_s if a is None else a
        said = (params["transfer_id"], blocks, a, key[1])
        message = pickle.dumps(said + (True,) if chunked else said)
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
            held[0].finish(self._rt.read_clock())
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
        for sock in self._done_socks.values() if not self.is_producer else ():
            while sock.poll(0):
                transfer_id, at, *ok = pickle.loads(sock.recv())
                held = self._listening.get(transfer_id)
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
                    del self._listening[transfer_id]
                    self._failed[seq.id] = at + envs.ATOM_PD_FAILED_WRITE_HOLD_S
                    continue
                latest = max(latest, at)
                if left > 1:
                    self._listening[transfer_id] = [seq, left - 1, latest]
                    continue
                del self._listening[transfer_id]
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
        chunked one opens its request's admission (`admission_ready`)."""
        for other, (req_id, blocks, a, rank, *chunked) in self._write_requests():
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
                if req_id in self._retired:
                    # Its request left before allocating (`_retire`).
                    self._fail(other, req_id, a)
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
            if req_id in self._aborted:
                # Mooncake refuses it. Decode, which cannot learn that, timed
                # the write on its end of the link, and this end keeps in step.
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
        if self._queued and not self._dummies:
            self._post(self._device_end)
        elif self._queued and self._polled_queued:
            # A second poll and still no dummy: no rank of the group had a
            # forward to run, so none follows, and the device is idle now.
            self._post(self._device_end)
        self._polled_queued = bool(self._queued)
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
        done, self._snapshot = self._snapshot, [
            req_id for req_id, t in self._due.items() if t <= now
        ]
        for req_id in self._snapshot:
            del self._due[req_id]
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
        ever going idle."""
        return bool(
            self._due
            or self._snapshot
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
        )
