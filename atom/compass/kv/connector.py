# SPDX-License-Identifier: MIT
"""A KV connector that moves no bytes and charges for the ones it would have.

Registered in the engine's connector factory under the name `compass`. It
stands in for Mooncake, the push backend: decode asks prefill to write a
prompt's KV into decode's blocks, and both learn when the write is done. Only
the scheduler half takes part, on the engine's step loop and the LP clock of
the `LPRuntime` installed in the engine's process:

- Decode, in `update_state_after_alloc`, sends the write request on the
  ``kv_write_req`` channel (arrival ``a``) behind its fence, ATOM #4064's
  stream event (``ATOM_PD_WRITE_EVENT_FENCE``, on by default): Mooncake's
  `start_load_kv` records it before the admission step's forward is
  launched, so it completes with the forwards already launched, whose device
  work ends at the last returned forward's ``device_end``, and the
  write-request thread posts once a poll every ``WRITE_FENCE_POLL_S`` finds
  it complete: at once when the device is done, else at the first poll from
  the call on past that end (`_fence`). With the fence off, the old
  synchronize: the request is queued and sent once the device has run the
  forward its engine dispatches next, the admission step's or, above DP
  width one, the group's dummy that follows an admission step with nothing
  to run (`device_done`); with no forward to follow, at its KV poll, once
  the last forward's device work is done. Decode is ready at ``c +
  notify``, where the notify latency is that channel's lookahead.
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

Under a run file whose ``fabric`` entry turns the NIC model on
(`atom.compass.kv.fabric`, ``COMPASS_NIC_MODEL=1``), decode posts each write
to LP ``fabric`` as it sends the write request, at the same arrival, and is
ready when LP fabric's answer arrives: the write's last byte, moved among
every write of the run on the NICs, engines and queue pairs it shares, plus
its tail and the notify. Prefill moves its own writes by the same rule in an
engine of its own, so it frees its blocks no later than decode learns of
them. Where only the Store owner model runs, decode keeps its links and posts
each write's bytes on them to LP fabric, for the owners' egress.

**Early handoff** (ATOM #3773 + #3976), where the run file declares it
(`atom.compass.run.PD_EARLY_HANDOFF`, which also declares the ``kv_ready``
channels prefill uses below). Prefill keeps Mooncake's scheduler state for a
request the router asked to hand off early (``pd_early_handoff``):

- It allocates such a source before decode reserved anything only under
  Mooncake's page rule (`admission_ready`, `_may_allocate_before_d`); a
  refused or queued one is not answered, so decode reserves nothing for it
  and no deadline starts. Allocation pins its pages and claims its send;
  `cancel_preadmission` undoes both for an allocation the step takes back.
- At the first step that commits positive prefill work for it
  (`note_scheduled_tokens`) its front end is told to answer the router,
  on the engine's output channel, stamped then (`_answer`): the frontend's
  `atom.compass.run.early_handoff` stands in for ATOM's raw-IPC
  `EarlyAnswerListener`.
- Each forward that computed some of its prompt publishes the pages it
  completed at the forward's end, and its end publishes its handoff at ``r``:
  to every decode rank, on ``kv_ready`` (prefill learns the decode rank only
  from the write request).

Decode's write request names the early ``transfer_id``. Each end then prices
the transfer per chunk on its usual link or NIC: one write at ``max(a, t)``
for the pages each publication at ``t`` added (the pages published before
``a`` in one write at ``a``), and a last write at ``max(a, r)`` with the
rest and the state slot and staging row. Decode learns a publication a
``kv_ready`` lookahead after it was made, so it takes a write onto its link or
NIC only once its clock is that far past the write's start (`_commit`), and
prices every write, a whole transfer's too, that way in such a run; prefill
takes each once its clock reaches it. Decode is ready the notify latency after
the last write completes, with the handoff's first token and drafts. Under LP
fabric's NIC model neither end prices it: decode posts its write request and
prefill its publications and end to LP fabric (no ``kv_ready``), which moves
each chunk from the later of the two (`atom.compass.kv.fabric.Fabric.post_early`).

The worker half reports nothing. The engine still builds and polls it.
"""

from __future__ import annotations

import collections
import heapq
import itertools
import logging
import math
import pickle
import weakref
from dataclasses import dataclass
from typing import ClassVar

from atom.compass.kv.handoff import SIMULATED_ENGINE_ID, transfer_params, whole_number
from atom.compass.kv.transfer import Link, SharedNic, TransferModel
from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    produced_no_handoff,
)

logger = logging.getLogger(__name__)

#: Where the harness binds the priced transfer model, or a callable that
#: returns it once the engine's runner has planned its pool.
TRANSFER_KEY = "compass_transfer"

#: The zmq address the write requests travel over.
WRITE_REQ_KEY = "compass_kv_write_req"

#: Mooncake's write-request thread's fence poll (ATOM #4064,
#: ``mooncake_connector.WRITE_FENCE_POLL_S``), restated: this package imports
#: no device runtime, which that module does.
WRITE_FENCE_POLL_S = 0.0002

#: What the engine's output channel carries to tell the frontend to answer an
#: early-handoff request: a utility reply no caller waits on, which ATOM's
#: output thread hands `CoreManager._route_utility_response`, under this key
#: (`atom.compass.run.early_handoff`).
EARLY_ANSWER = "compass_early_answer"

#: Virtual seconds a decode rank keeps the publications of a transfer it never
#: asked for, after its last: every decode rank hears every prefill rank's.
NOTES_KEPT_S = 600.0


def engine_id(lp: str) -> str:
    """The engine id a producer that is engine LP `lp` gives: one label, with
    the deployment's index when it is one of several (``engine-P1``), on any
    of its pipeline stages (``engine-P1-pp0``)."""
    lp = lp.partition("-pp")[0]
    index = lp.removeprefix("engine-P") if lp.startswith("engine-P") else ""
    return f"{SIMULATED_ENGINE_ID}-p{index}" if index else SIMULATED_ENGINE_ID


#: The consumers built in this process, and the producers that hand off early,
#: each told of every forward its engine's workers return (`forward_returned`).
_CONSUMERS: weakref.WeakSet[SimulatedKVConnectorScheduler] = weakref.WeakSet()


def forward_returned(reply) -> None:
    """Tell each consumer built in this process, and each early-handoff
    producer, that its engine's workers returned the forward, or the DP
    group's dummy, whose reply is `reply`: its device work ends at the
    reply's ``device_end``, the runner's `HostDeviceRecurrence` end, or with
    none at its return. `atom.compass.run.engine` has the engine's
    `call_func` call this."""
    end = getattr(reply, "device_end", None)
    for consumer in list(_CONSUMERS):
        consumer.device_done(end)


def _nth(address: str, k: int) -> str:
    """The k-th address from `address`: its port plus k over TCP, else (an
    in-process or IPC endpoint) its name with ``-k``."""
    if address.startswith("tcp://"):
        head, _, port = address.rpartition(":")
        return f"{head}:{int(port) + k}"
    return f"{address}-{k}"


def early_declared() -> bool:
    """Whether this process's run file declares P/D early handoff
    (`atom.compass.run.PD_EARLY_HANDOFF`)."""
    from atom.compass import run as compass_run

    return bool((compass_run.spec() or {}).get(compass_run.PD_EARLY_HANDOFF, False))


def _fence_on() -> bool:
    """ATOM #4064's write-request fence (``ATOM_PD_WRITE_EVENT_FENCE``)."""
    from atom.utils import envs

    return bool(envs.ATOM_PD_WRITE_EVENT_FENCE)


@dataclass(eq=False)
class _Transfer:
    """One transfer as an end prices it: the request it reports, its rank
    pair, the write request's arrival ``a``, the destination pages, the
    prompt pages prefill publishes them out of (``total``, None for a whole
    transfer), what its due adds past its last write's completion, and its
    writes so far."""

    req_id: object
    pair: tuple
    a: float
    blocks: int
    total: int | None
    extra: float
    written: int = 0  # destination pages a write has been queued for
    fed: int = 0  # publications taken
    queued: int = 0  # writes queued, not yet taken onto the link or NIC
    last_queued: bool = False
    closed: bool = False  # every write taken
    outstanding: int = 0  # writes taken onto the link or NIC, not complete
    latest: float = -math.inf
    report: bool = True  # whether its due is reported (False: timed only)
    writes: int = 0  # writes taken onto the link or NIC
    first: float = math.inf  # the first one's start
    chunked: int = 0  # pages in the writes before the last

    def pages_ready(self, avail: int) -> int:
        """The destination pages among the first `avail` prompt pages: decode
        holds the prompt's last `blocks` pages, its cached prefix the rest."""
        if self.total is None:
            return self.blocks
        offset = max(0, self.total - self.blocks)
        return max(0, min(avail, self.total) - offset)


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
    # ATOM #4064's fence (`_fence`), and early handoff (`_early_setup`), off.
    _fenced = False
    _early = False
    _speculative = False
    _pending: ClassVar[list] = []
    _sending: ClassVar[dict] = {}
    _failed: ClassVar[dict] = {}
    _fab_early = False
    _ready_socks: ClassVar[dict] = {}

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
        # Above DP width one an admission step with nothing to run is followed
        # by the group's dummy forward.
        self._dummies = getattr(parallel, "data_parallel_size", 1) > 1
        self._socks: dict[tuple[str, int], clock.WrappedSocket] = {}
        if getattr(parallel, "pipeline_parallel_rank", 0):
            return  # Mooncake reports a send on the head stage only.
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
            self._fenced = _fence_on()
            _CONSUMERS.add(self)
        self._fabric_setup()
        if early_declared():
            self._early_setup(config, address, len(pairs))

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
            self._fabric_mode = "local"
            model = fabric.Model(
                entry.topology, entry.params, self._transfer[0].bandwidth_bytes_per_s
            )
            self._own = fabric.Fabric(model, answer_writes=True)
            self._keyreq: dict = {}  # own post key -> request

    # -- early handoff: setup ---------------------------------------------

    def _early_setup(self, config, address: str, writes: int) -> None:
        """Under a run file that declares early handoff: every write goes
        through `_commit`, this rank's ``kv_ready`` sockets (the k-th at the
        configured port plus `writes` plus k; decode binds, prefill connects),
        and on prefill Mooncake's early state, when ``ATOM_PD_EARLY_HANDOFF``
        is on (`_speculative`)."""
        import zmq

        from atom.utils import clock, envs

        if self._pp_size > 1 or len(self._transfer) > 1:
            raise ValueError(
                "the run file declares P/D early handoff, and this deployment "
                f"runs {max(self._pp_size, len(self._transfer))} prefill "
                "pipeline stages: a chunked transfer is simulated from one stage"
            )
        self._early = True
        # Under the NIC model LP fabric moves an early transfer from both
        # ends' messages (`fabric.Fabric.post_early`): prefill publishes to it,
        # not to the decode ranks, and neither end prices it.
        self._fab_early = self._fabric_mode in ("post", "local")
        self._order = itertools.count()
        self._pending = []  # (start, order, transfer key, pages, last) not yet taken
        self._sending = {}  # transfer key -> _Transfer, its writes priced here
        self._wkeys: dict = {}  # a NIC write's key -> its transfer's key
        self._failed: dict = {}  # request -> when decode learned it will not come
        table, me = self._rt.table, self._rt.me
        ready = sorted(
            c.name
            for lp in table.registry.ids()
            for c in table.channels_from(lp)
            if c.name.partition(":")[2].startswith("kv_ready")
        )
        self._ready_socks: dict[tuple[str, int], clock.WrappedSocket] = {}
        if self._fab_early:
            ready = []
        for k, channel in enumerate(ready):
            ends = table.channel(channel).source, table.channel(channel).target
            if me not in ends:
                continue
            # The sender's rank first: prefill's, then decode's.
            p, _, d = channel.partition("#")[2].replace("dp", "").partition(".")
            mine, other = (p, d) if self.is_producer else (d, p)
            if mine and int(mine) != self._dp_rank:
                continue
            raw = zmq.Context.instance().socket(
                zmq.PUSH if self.is_producer else zmq.PULL
            )
            raw.setsockopt(zmq.LINGER, 0)
            (raw.connect if self.is_producer else raw.bind)(_nth(address, writes + k))
            peer = ends[ends[0] == me].name
            self._ready_socks[peer, int(other or 0)] = clock.WrappedSocket(
                self._rt, raw, channel
            )
        if not self._ready_socks and not self._fab_early:
            raise UnboundSeam(
                f"the run file declares P/D early handoff, and {me} at DP rank "
                f"{self._dp_rank} is no end of a kv_ready channel; its table "
                f"declares {ready}"
            )
        self._ready_s = table.lookahead(ready[0]) if ready else 0.0
        self._bare = self._transfer[0].pages_only()
        if not self.is_producer:
            # Each transfer's publications as they arrive: transfer id ->
            # [[(t, published pages, prompt pages)], (r, handoff) or None].
            self._notes: dict = {}
            self._noted = collections.deque()  # (last note's t, transfer id)
            self._receiving: dict = {}  # transfer id -> (request, its blob, seq)
            return
        self._speculative = bool(envs.ATOM_PD_EARLY_HANDOFF)
        if not self._speculative:
            return
        _CONSUMERS.add(self)  # told of each forward, to publish its pages
        if self._fab_early:
            from atom.compass import run as compass_run
            from atom.compass.kv import fabric

            ch = f"{me.name}->{fabric.LP_NAME}:pub#dp{self._dp_rank}"
            self._pubfab = fabric.FabricClient(
                self._rt, (compass_run.spec() or {})["out_dir"], ch
            )
            self._pub_s = table.lookahead(ch)
        self._tid_seq: dict = {}  # early transfer id -> request, until its answer
        self._fab_taken: set = set()  # requests whose write request LP fabric moves
        self._pool_pages = int(getattr(config, "num_kvcache_blocks", 0) or 0)
        self._state_slots, self._state_slots_per_req = 0, 1
        # Mooncake's scheduler state (`MooncakeConnectorScheduler`): pages
        # allocated before decode reached prefill, by request; those holding a
        # state slot; early sources by request; answers pending and given;
        # each allocation's undo, until dispatched.
        self._spec_pins: dict[str, int] = {}
        self._pinned_pages = 0
        self._spec_state_pins: set[str] = set()
        self._early_sources: dict = {}
        self._pending_early_answers: dict = {}
        self._answered: set = set()
        self._admission_undo: dict = {}
        self._by_transfer: dict = {}  # early transfer id -> request
        # Per early source: its publications [(t, pages, prompt pages)], its
        # end (r, handoff or None), and this step's forward rows.
        self._pubs: dict = {}
        self._ended: dict = {}
        self._forward: list = []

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
        one. Under early handoff, off the fabric, it is one transfer's last
        write, taken in its turn (`_commit`)."""
        if self._fabric_mode in ("post", "local"):
            self._fabric_write(pair, req_id, a, blocks, extra)
            return
        if self._fabric_mode == "egress":
            self._egress_write(pair, req_id, a, blocks, extra)
            return
        if self._early:
            key = ("whole", next(self._order))
            tx = self._open(key, req_id, pair, a, blocks, extra)
            tx.report = req_id is not None
            self._queue(key, a, blocks, True)
            tx.written, tx.last_queued = blocks, True
            return
        if not self._shared:
            done = self._written(pair, a, blocks)
            if req_id is not None:
                self._due[req_id] = done + extra
            return
        # Decode's writes all share its own NIC; prefill's, its pair's.
        self._nics[None if not self.is_producer else pair].add(req_id, a, blocks)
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
            for arrival, (key, done, *early) in self._fabric.take():
                req_id, extra = self._awaiting.pop(key)
                if early:  # an early transfer's (handoff, transfer id)
                    handoff, tid = early
                    if done is None:
                        self._receiving.pop(tid, None)
                        self._failed[req_id] = arrival
                        continue
                    self._handoff(tid, handoff)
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

    # -- early handoff: per-chunk pricing ----------------------------------

    def _open(self, key, req_id, pair, a: float, blocks: int, extra: float):
        """A transfer of `blocks` destination pages on rank pair `pair`, whose
        write request arrived at `a`, reported as `req_id` `extra` after its
        last write completes."""
        tx = self._sending[key] = _Transfer(req_id, pair, a, blocks, None, extra)
        return tx

    def _queue(self, key, start: float, pages: int, last: bool) -> None:
        """One write of `key`'s, starting at `start`, to be taken in its turn."""
        self._sending[key].queued += 1
        heapq.heappush(self._pending, (start, next(self._order), key, pages, last))

    def _feed(self, key, pubs, end) -> None:
        """Queue `key`'s writes for the publications `pubs` it has not had, at
        ``max(a, t)`` each, and with `end`, ``(r, handoff)``, its last at
        ``max(a, r)``: the rest of its pages with the state slot and staging
        row. A transfer whose end is no handoff (prefill aborted) queues none."""
        tx = self._sending.get(key)
        if tx is None or tx.last_queued:
            return
        while tx.fed < len(pubs):
            t, avail, total = pubs[tx.fed]
            tx.fed += 1
            tx.total = total
            ready = tx.pages_ready(avail)
            # Publications that start together (those before ``a``) go in one.
            while tx.fed < len(pubs) and max(tx.a, pubs[tx.fed][0]) == max(tx.a, t):
                ready = max(ready, tx.pages_ready(pubs[tx.fed][1]))
                tx.fed += 1
            if ready > tx.written:
                self._queue(key, max(tx.a, t), ready - tx.written, False)
                tx.written = ready
        if end is None or end[1] is None:
            return
        rest = tx.blocks - tx.written
        m = self._transfer[0]
        if rest > 0 or m.slot_bytes or m.staging_bytes or not tx.fed:
            self._queue(key, max(tx.a, end[0]), max(rest, 0), True)
        tx.written, tx.last_queued = tx.blocks, True
        self._closing(key)

    def _closing(self, key) -> None:
        """`key`'s last write is queued: with none left to take, it is due."""
        tx = self._sending[key]
        if not tx.queued:
            tx.closed = True
            self._maybe_due(key)

    def _commit(self, horizon: float) -> None:
        """Take each queued write that starts by `horizon` onto its link or
        NIC, in start order: by then every write that starts earlier is known."""
        while self._pending and self._pending[0][0] <= horizon:
            start, _, key, pages, last = heapq.heappop(self._pending)
            tx = self._sending.get(key)
            if tx is None:
                continue
            tx.queued -= 1
            model = None if last else self._bare
            tx.outstanding += 1
            tx.writes += 1
            tx.first = min(tx.first, start)
            if not last:
                tx.chunked += pages
            if self._shared:
                wkey = next(self._order)
                self._wkeys[wkey] = key
                nic = None if not self.is_producer else tx.pair
                self._nics[nic].add(wkey, start, pages, model)
            else:
                done = max(
                    link.start(start, pages, model) for link in self._links[tx.pair]
                )
                self._complete(key, done)
            if tx.last_queued and not tx.queued and key in self._sending:
                tx.closed = True
                self._maybe_due(key)

    def _complete(self, key, done: float) -> None:
        tx = self._sending.get(key)
        if tx is None:
            return
        tx.outstanding -= 1
        tx.latest = max(tx.latest, done)
        self._maybe_due(key)

    def _maybe_due(self, key) -> None:
        """A transfer whose writes are all taken and complete is due its
        `extra` after the last."""
        tx = self._sending[key]
        if not tx.closed or tx.outstanding:
            return
        del self._sending[key]
        if tx.report:
            self._due[tx.req_id] = max(tx.latest, tx.a) + tx.extra
            self._landed(key)
            if self.is_producer and key[0] == "early":
                end = self._ended.get(tx.req_id)
                logger.info(
                    "compass: early KV transfer %s, %d blocks in %d writes, %d "
                    "before the last; write request at %r, first write from %r, "
                    "prefill end at %r, done at %r simulated s",
                    tx.req_id,
                    tx.blocks,
                    tx.writes,
                    tx.chunked,
                    tx.a,
                    tx.first,
                    None if end is None else end[0],
                    tx.latest,
                )

    def _settle_early(self, horizon: float) -> None:
        """Under a shared NIC: each write whose bytes have moved by `horizon`
        completes."""
        for nic in self._nics.values():
            for wkey, done in nic.advance(horizon):
                key = self._wkeys.pop(wkey, None)
                if key is not None:
                    self._complete(key, done)

    def _landed(self, key) -> None:
        """Decode: early transfer `key` is due; the handoff its end carried is
        its request's, as Mooncake's final handoff is (`process_pd_completions`)."""
        if self.is_producer or key[0] != "early":
            return
        note = self._notes.get(key[1])
        self._handoff(key[1], note[1][1] if note and note[1] else None)

    def _handoff(self, tid, handoff) -> None:
        """Decode: early transfer `tid`'s handoff is its request's."""
        got = self._receiving.pop(tid, None)
        if got is not None and handoff is not None:
            _, params, seq = got
            params.update(handoff)
            seq.prefix_cache_hit_tokens = handoff["prefix_cache_hit_tokens"]

    def get_num_new_matched_tokens(self, seq) -> tuple[int, bool]:
        """Claim a remote-filled prompt whole, so the engine parks it."""
        params = seq.kv_transfer_params or {}
        if params.get("do_remote_prefill") and not getattr(
            seq, "kv_async_tagged", False
        ):
            return len(seq.prompt_token_ids), True
        return 0, False

    def build_connector_meta(self) -> ConnectorMetadata:
        if self._speculative:
            # Those allocations are now dispatched: no undo reaches them.
            self._admission_undo.clear()
        return ConnectorMetadata()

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

    def supplies_state(self, seq) -> bool:
        """Mooncake's (ATOM #3901): a decode's receive of a per-request state
        model's request (V4.1's SWA ring and compressor rows among them) has
        its state written whole into its slot by the producer, so its
        BlockManager takes a KV-only hit: no state gate, no restore of this
        node's own images. The slot's bytes are priced with the transfer
        (`TransferModel.slot_bytes`)."""
        params = seq.kv_transfer_params or {}
        return (
            not self.is_producer
            and seq.has_per_req_cache
            and bool(params.get("do_remote_prefill"))
        )

    # -- early handoff: prefill's admission (Mooncake's scheduler state) ----

    def admission_ready(self, seq) -> bool:
        """Prefill: Mooncake's admission of an early-handoff source, which may
        allocate before decode reserved anything only under the page rule
        (`_may_allocate_before_d`); refused, it stays waiting, unanswered.
        Decode: notes an early transfer it will receive, so the publications
        prefill sends every decode rank are kept for it."""
        params = seq.kv_transfer_params or {}
        if not params.get("chunked_transfer"):
            return True
        if not self.is_producer:
            if self._early and params.get("do_remote_prefill"):
                self._receiving.setdefault(params["transfer_id"], (seq.id, params, seq))
            return True
        if not (self._speculative and params.get("pd_early_handoff")):
            raise ValueError(
                f"request {seq.id!r} asks for a chunked transfer the router "
                "dispatches to decode first (enable_chunked_transfer); a "
                "simulated prefill hands off chunked only early, on "
                "ATOM_PD_EARLY_HANDOFF, under a run file that declares it"
            )
        if str(seq.id) in self._awaiting_send:
            return True  # already admitted
        if getattr(seq.status, "name", None) == "ABORTED":
            return False
        assert seq.id not in self._answered, "an answered request keeps its claim"
        return self._may_allocate_before_d(seq)

    def bind_block_manager(self, block_manager) -> None:
        """The page rule's bound: what the allocator can hand out."""
        if not self._speculative:
            return
        self._pool_pages = int(block_manager.kv.num_usable_blocks)
        self._state_slots = int(block_manager.num_state_slots)
        self._state_slots_per_req = int(block_manager.state_slots_per_req)

    def _prompt_pages(self, seq) -> int:
        return -(-seq.num_prompt_tokens // (self._block_size * self._dcp_size))

    def _may_allocate_before_d(self, seq) -> bool:
        """Mooncake's rule: the pages pinned before decode reached prefill,
        plus `seq`'s, fit the pool (no source registered without allocation
        waits beside them here: the router-chunked protocol is not
        simulated); and for a request with a state slot, the slots."""
        if seq.has_per_req_cache:
            held = len(self._spec_state_pins) + 1
            if held * self._state_slots_per_req > self._state_slots:
                return False
        return self._prompt_pages(seq) <= self._pool_pages - self._pinned_pages

    def _early_alloc(self, seq, params) -> None:
        """Prefill: an early source allocated before decode's write request
        pins its pages, claims its send and waits to be answered."""
        self._admission_undo.setdefault(
            seq.id, (seq, str(seq.id) in self._awaiting_send)
        )
        if str(seq.id) in self._awaiting_send:
            return  # a source allocated again keeps its first claim
        transfer_id = params.get("transfer_id")
        if not transfer_id:
            raise ValueError("an early handoff needs its transfer_id")
        pages = len(seq.block_table)
        self._spec_pins[str(seq.id)] = pages
        self._pinned_pages += pages
        if seq.has_per_req_cache:
            self._spec_state_pins.add(str(seq.id))
        self._early_sources[str(seq.id)] = seq
        self._pending_early_answers[seq.id] = seq
        self._awaiting_send.add(str(seq.id))
        self._by_transfer[transfer_id] = seq.id
        self._tid_seq[transfer_id] = seq.id
        params["num_prompt_tokens"] = seq.num_prompt_tokens

    def cancel_preadmission(self, seq) -> None:
        """Undo what an allocation the step takes back installed."""
        if not self._speculative:
            return
        undo = self._admission_undo.pop(seq.id, None)
        if undo is None or undo[0] is not seq:
            return
        assert seq.id not in self._answered, "an answered source is dispatched"
        if not undo[1]:
            self._awaiting_send.discard(str(seq.id))
            self._unpin(seq.id)
            self._forget_early_source(seq.id)
            tid = (seq.kv_transfer_params or {}).get("transfer_id")
            self._by_transfer.pop(tid, None)
            self._tid_seq.pop(tid, None)

    def _unpin(self, req_id) -> None:
        if self._speculative:
            pages = self._spec_pins.pop(str(req_id), None)
            if pages is not None:
                self._pinned_pages -= pages
            self._spec_state_pins.discard(str(req_id))

    def _forget_early_source(self, req_id) -> None:
        if self._speculative:
            source = self._early_sources.pop(str(req_id), None)
            if source is not None:
                self._pending_early_answers.pop(source.id, None)

    def note_scheduled_tokens(self, scheduled_seqs, num_scheduled_tokens) -> None:
        """Prefill: answer each early source whose prefill this step commits
        positive work for, at the step's schedule; and note the prompt each
        answered one will have computed when the forward returns."""
        if not self._speculative:
            return
        rows = []
        for seq, count in zip(scheduled_seqs.values(), num_scheduled_tokens):
            if int(count) <= 0 or getattr(seq.status, "name", None) == "ABORTED":
                continue
            if self._pending_early_answers.get(seq.id) is seq:
                self._answer(seq)
            if seq.id in self._answered:
                rows.append((seq, seq.num_cached_tokens + int(count)))
        self._forward = rows

    def _answer(self, seq) -> None:
        """Tell `seq`'s frontend to answer the router now, on this rank's
        output channel, stamped now, as the engine's outputs are."""
        transfer_id = seq.kv_transfer_params["transfer_id"]
        self._answered.add(seq.id)
        self._pending_early_answers.pop(seq.id, None)
        relays = self._rt.relays
        ch = next((c for c in relays if c.endswith(f":output#dp{self._dp_rank}")), None)
        if ch is None and len(relays) == 1:
            ch = next(iter(relays))
        if ch is None:
            raise UnboundSeam(
                f"{self._rt.me} at DP rank {self._dp_rank} has no output relay to "
                f"answer early-handoff transfer {transfer_id} on; it has {list(relays)}"
            )
        relays[ch].put(("UTILITY_RESPONSE", {EARLY_ANSWER: transfer_id}))

    def _publish(self, end: float | None) -> None:
        """Prefill: the forward the step dispatched returned, its device work
        ending at `end`: each answered source it computed publishes the pages
        it completed, then, to every decode rank."""
        rows, self._forward = self._forward, []
        now = self._rt.now
        t = now if end is None else max(now, end)
        notes = []
        page = self._block_size * self._dcp_size
        for seq, upto in rows:
            total = self._prompt_pages(seq)
            avail = total if upto >= seq.num_prompt_tokens else upto // page
            pubs = self._pubs.setdefault(seq.id, [])
            if pubs and avail <= pubs[-1][1]:
                continue
            pubs.append((t, avail, total))
            transfer_id = seq.kv_transfer_params["transfer_id"]
            notes.append((transfer_id, avail, total))
            self._feed(("early", transfer_id), pubs, self._ended.get(seq.id))
        if notes:
            self._tell(("pub", t, notes), t)

    def _tell(self, message, t: float) -> None:
        """Prefill: send every decode rank `message`, made at `t`; under the
        NIC model, LP fabric, which moves the transfer (``pub`` / ``end``)."""
        if self._fab_early:
            kind, _, items = message
            at = max(t, self._rt.now) + self._pub_s
            self._pubfab.send((kind, items), at=at)
            return
        data = pickle.dumps(message)
        at = max(t, self._rt.now) + self._ready_s
        for sock in self._ready_socks.values():
            sock.send(data, at=at)

    def _early_finished(self, seq, params) -> None:
        """Prefill: an early source ended at ``r``. Answered, decode hears its
        handoff (none when aborted) and the claim waits for decode's write
        request or its notice that none will come; unanswered, decode knows
        nothing of it and the claim is dropped now."""
        r = self._rt.read_clock()
        aborted = produced_no_handoff(seq)
        answered = seq.id in self._answered
        self._answered.discard(seq.id)
        self._pending_early_answers.pop(seq.id, None)
        self._admission_undo.pop(seq.id, None)
        params["prefill_aborted"] = aborted
        seq.kv_transfer_params_output = None
        if str(seq.id) not in self._awaiting_send:
            return  # never allocated
        if not answered:
            self._unpin(seq.id)
            self._forget_early_source(seq.id)
            self._drop_claim(seq.id, r)
            return
        handoff = None
        if not aborted:
            drafts = getattr(seq, "spec_token_ids", None)
            handoff = {
                "first_token_id": int(seq.output_tokens[0]),
                "draft_token_ids": (
                    [int(x) for x in drafts] if drafts is not None else []
                ),
                "prefix_cache_hit_tokens": getattr(seq, "prefix_cache_hit_tokens", 0),
            }
        else:
            self._unpin(seq.id)
        self._ended[seq.id] = (r, handoff)
        transfer_id = params["transfer_id"]
        self._tell(("end", r, [(transfer_id, handoff)]), r)
        if aborted:
            # Nothing moves: the claim goes now, and decode's write request,
            # if it comes, is refused.
            self._sending.pop(("early", transfer_id), None)
            if self._fab_early:
                self._fab_taken.discard(seq.id)
                self._tid_seq.pop(transfer_id, None)
            self._drop_claim(seq.id, r)
            return
        self._feed(("early", transfer_id), self._pubs.get(seq.id, ()), (r, handoff))

    def update_state_after_alloc(self, seq) -> None:
        """Decode: send the write request behind its fence (`_fence`), or with
        the fence off queue it for the device, and clear the flag, as Mooncake
        does; prefill: an early source's allocation (`_early_alloc`).

        The engine parks the request right after this call, so every write
        request has a parked request waiting for it.
        """
        params = seq.kv_transfer_params or {}
        if self.is_producer and self._speculative and params.get("pd_early_handoff"):
            self._early_alloc(seq, params)
        if not params.get("do_remote_prefill"):
            return
        if self.is_producer:
            raise ValueError(
                f"request {seq.id!r} asks to be filled from another deployment "
                "while this connector was built as the producer side. Only the "
                "decoding side takes a remote fill on; a producer queueing one "
                "would wait for a transfer it is itself supposed to serve"
            )
        if params.get("chunked_transfer") and not self._early:
            raise ValueError(
                f"request {seq.id!r} is a chunked transfer, and this run file "
                "declares no P/D early handoff: a simulated decode receives "
                "chunked only under one that does"
            )
        params["do_remote_prefill"] = False
        stages = params.get("remote_pp_size", 1)
        if stages != len(self._transfer):
            raise ValueError(
                f"request {seq.id!r} was prefilled over {stages} pipeline stages, "
                f"and this connector prices {len(self._transfer)}"
            )
        # A per-request state model's receive skips its cached prefix too: its
        # state moves whole as a slot (ATOM #3901, Mooncake's `_receive_prefix`).
        computed = 0
        if self._pages_line_up(params) and self._hash_block_size > 0:
            computed = seq.num_cached_tokens // self._hash_block_size
        blocks = len(seq.block_table) - computed
        if self._early and params.get("chunked_transfer"):
            self._receiving[params["transfer_id"]] = (seq.id, params, seq)
        self._queued.append((seq.id, params, blocks))
        if self._fenced:
            self._post(self._fence())

    def _fence(self) -> float:
        """When Mooncake's write-request thread posts a request queued now
        behind ATOM #4064's fence: now if the forwards launched so far are
        done on the device, else at the first poll past their end, polling
        every ``WRITE_FENCE_POLL_S`` from now."""
        now, end = self._rt.now, self._device_end
        if end <= now:
            return now
        return now + math.ceil((end - now) / WRITE_FENCE_POLL_S) * WRITE_FENCE_POLL_S

    def device_done(self, end: float | None) -> None:
        """Decode: the forward the engine dispatched last returned, its device
        work ending at `end`, or with None at its return. Without the fence,
        every write request queued before it leaves then, no earlier than now:
        the old synchronize waits for the device, and with it this forward,
        which the engine launched first, before it posts them. Prefill
        (early handoff): the forward publishes its pages (`_publish`)."""
        if self.is_producer:
            if self._speculative:
                self._publish(end)
            return
        now = self._rt.now
        self._device_end = max(self._device_end, now if end is None else end)
        self._post(self._device_end)

    def _post(self, t: float) -> None:
        """Decode: send every queued write request, leaving at `t`, no earlier
        than now, and time its write from its arrival: an early transfer's
        from the publications prefill makes (`_feed`)."""
        a = max(t, self._rt.now) + self._latency_s
        for req_id, params, blocks in self._queued:
            key, _ = self._send(params, blocks, a)
            if self._fab_early and params.get("chunked_transfer"):
                self._post_early(key, req_id, params["transfer_id"], a, blocks)
            elif self._early and params.get("chunked_transfer"):
                tid = params["transfer_id"]
                self._open(("early", tid), req_id, key, a, blocks, self._latency_s)
                self._fed(tid)
            else:
                self._write(key, req_id, a, blocks, self._latency_s)
        self._queued.clear()

    def _post_early(self, pair, req_id, tid, a: float, blocks: int) -> None:
        """Decode, under the NIC model: post the early transfer's write
        request to LP fabric at its arrival `a`, with the price of its pages
        and last write; due at the answer, with the handoff it carries."""
        m = self._transfer[0]
        key = (self._rt.me.name, self._dp_rank, next(self._seq))
        p_lp, p_rank, d_lp, d_rank = self._ends(pair, None)
        model = (
            m.bytes_per_block,
            m.slot_bytes,
            m.staging_bytes,
            m.slot_after_blocks,
            m.latency_s,
            m.setup_s,
        )
        post = (key, tid, p_lp, p_rank, d_lp, d_rank, blocks, model)
        self._fabric.send(("early", [post]), at=a)
        self._awaiting[key] = (req_id, 0.0)

    def _send(self, params, blocks, a=None) -> tuple[tuple[str, int], float]:
        """Decode: send the request's write request, or with `blocks` None its
        notice that none will come, to the prefill deployment and rank that
        served it, arriving at `a`, by default after the channel's latency;
        its rank pair and its arrival there."""
        peers = self._peers
        peer = (
            peers[params["remote_engine_id"]]
            if len(peers) > 1
            else next(iter(peers.values()))
        )
        key = peer, params["dp_rank"] if self._wide else 0
        a = self._rt.now + self._latency_s if a is None else a
        message = pickle.dumps((params["transfer_id"], blocks, a, key[1]))
        self._socks[key].send(message, at=a)
        return key, a

    def _take_notices(self) -> None:
        """Decode: each publication released so far, kept by transfer; each of
        this rank's transfers queues the writes it adds; one whose prefill
        aborted fails at the notice's arrival. Notes of a transfer this rank
        never asked for go `NOTES_KEPT_S` after its last."""
        for sock in self._ready_socks.values():
            while sock.poll(0):
                kind, t, items = pickle.loads(sock.recv())
                for item in items:
                    tid = item[0]
                    note = self._notes.setdefault(tid, [[], None])
                    if kind == "pub":
                        note[0].append((t, item[1], item[2]))
                    else:
                        note[1] = (t, item[1])
                    self._noted.append((t, tid))
                    self._fed(tid)
        horizon = self._rt.now - NOTES_KEPT_S
        while self._noted and self._noted[0][0] < horizon:
            _, tid = self._noted.popleft()
            note = self._notes.get(tid)
            if (
                note is not None
                and tid not in self._receiving
                and note[1] is not None
                and note[1][0] < horizon
            ):
                del self._notes[tid]

    def _fed(self, tid) -> None:
        """Decode: queue the writes transfer `tid`'s notes add, once its write
        request is out; one whose prefill aborted fails."""
        note = self._notes.get(tid)
        key = ("early", tid)
        tx = self._sending.get(key)
        if note is None or tx is None:
            return
        if note[1] is not None and note[1][1] is None:
            del self._sending[key]
            self._receiving.pop(tid, None)
            self._failed[tx.req_id] = max(note[1][0] + self._ready_s, tx.a)
            return
        self._feed(key, note[0], note[1])

    def request_finished(self, seq) -> None:
        """Record prefill's data-ready time, once, and attach the relayed blob.

        A producer claims the blocks of a request it will send, on Mooncake's
        condition: not aborted, and `do_remote_decode` set. A consumer request
        that finishes with `do_remote_prefill` still set never sent its write
        request, so decode tells prefill that none will come, once. An early
        source ends as `_early_finished` has it.
        """
        params = getattr(seq, "kv_transfer_params", None) or {}
        if self.is_producer and self._speculative and params.get("pd_early_handoff"):
            self._early_finished(seq, params)
            return
        if self.is_producer:
            self._ready.setdefault(seq.id, self._rt.read_clock())
            if getattr(seq, "leave_reason", None) != "aborted" and params.get(
                "do_remote_decode"
            ):
                self._awaiting_send.add(str(seq.id))
        elif params.get("do_remote_prefill"):
            params["do_remote_prefill"] = False
            if self._early:
                self._receiving.pop(params.get("transfer_id"), None)
            if self._fab_early and params.get("chunked_transfer"):
                self._fabric.send(("forget", params["transfer_id"]))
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

    def should_defer_free(self, seq) -> bool:
        return str(seq.id) in self._awaiting_send

    def send_finished(self, req_id) -> None:
        self._awaiting_send.discard(str(req_id))
        if self._speculative:
            self._unpin(req_id)
            self._forget_early_source(req_id)
            self._pubs.pop(req_id, None)
            self._ended.pop(req_id, None)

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
        if self._early:
            pending = pending or any(
                tx.req_id == req_id for tx in self._sending.values()
            )
        if self._fab_early and self._speculative:
            pending = pending or req_id in self._fab_taken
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
        """Prefill: time each write request released so far on its link. One
        for an early source reaches its publications (`_feed`): decode has
        reached prefill, so the source no longer holds its pin."""
        for other, (req_id, blocks, a, rank) in self._write_requests():
            if rank != self._dp_rank:
                raise ValueError(
                    f"the write request for {req_id!r} is for prefill DP rank "
                    f"{rank} and reached rank {self._dp_rank}"
                )
            early = self._by_transfer.pop(req_id, None) if self._speculative else None
            if blocks is None:
                # Decode finished the request before asking for its write.
                if early is not None:
                    self._unpin(early)
                    self._forget_early_source(early)
                self._drop_claim(req_id if early is None else early, a)
                continue
            if early is not None:
                self._unpin(early)
                self._forget_early_source(early)
                if early in self._aborted:
                    logger.info("compass: a write request for aborted %s", early)
                    continue
                if self._fab_early:
                    self._fab_taken.add(early)
                    continue
                key = ("early", req_id)
                self._open(key, early, other, a, blocks, 0.0)
                self._feed(key, self._pubs.get(early, ()), self._ended.get(early))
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
        has only the last forward's work to finish.

        Under early handoff decode first takes the publications released so
        far, and each end takes the writes whose turn has come (`_commit`):
        prefill those that start by now, decode those that start a
        ``kv_ready`` lookahead before now."""
        self._take_write_requests()
        if self._early and not self.is_producer:
            self._take_notices()
        if self._fab_early and self._speculative:
            self._take_fabric_answers()
        if self._queued and not self._dummies:
            self._post(self._device_end)
        # The engine's aggregation keeps one poll in flight, so a poll returns
        # the snapshot the workers took at the previous poll: report that one.
        now = self._rt.read_clock()
        if self._early:
            horizon = now if self.is_producer else now - self._ready_s
            self._commit(horizon)
            if self._shared:
                self._settle_early(horizon)
        elif self._shared:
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
            if self._failed:
                failed = [r for r, t in self._failed.items() if t <= now]
                for req_id in failed:
                    del self._failed[req_id]
                output.failed_recving.update(failed)
        return output

    def _take_fabric_answers(self) -> None:
        """Prefill, under the NIC model: each early transfer LP fabric
        answered is done at the answer's arrival, which frees its source."""
        for arrival, (tid, done) in self._pubfab.take():
            seq_id = self._tid_seq.pop(tid, None)
            if seq_id is None:
                continue
            self._fab_taken.discard(seq_id)
            if str(seq_id) in self._awaiting_send:
                self._due[seq_id] = arrival
            end = self._ended.get(seq_id)
            logger.info(
                "compass: early KV transfer %s through LP fabric, prefill end at "
                "%r, done at %r, answered at %r simulated s",
                seq_id,
                None if end is None else end[0],
                done,
                arrival,
            )

    def has_pending_work(self) -> bool:
        """Keeps an idle decode engine polling until its parked requests are ready."""
        return bool(
            self._due
            or self._snapshot
            or self._queued
            or any(nic.busy() for nic in self._nics.values())
            or bool(self._awaiting)
            or (self._fabric_mode == "local" and self._own.busy())
            or self._pending
            or self._sending
            or (self._early and not self.is_producer and self._failed)
        )
