# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's prefill-decode KV transfer on a simulated run, which
`plugin.general` makes `get_kv_class` answer with in place of a transfer
backend's classes.

No byte of KV moves. Decode's `Receiver` sends the pages it wants filled to
prefill on ``kv_write_req``. The last `Sender.send` of a request starts its
write, priced over the run's ``kv_link`` (`compass.cost.kv_transfer`), one
`Link` for each pair of tensor-parallel ranks of a prefill and a decode DP
rank; a write ends when its last rank's does. ``kv_write_done`` reaches decode
at that end with prefill's metadata row, which decode writes at the request's
``aux_index`` before it polls ``Success``. An aborted receive sends prefill an
abort on ``kv_write_req``, and prefill acknowledges it once no write of the
request is in flight, so decode holds the pages until then, as with Mooncake.
A request whose other side does not come in time fails, after
``SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`` on prefill and
``SGLANG_DISAGGREGATION_WAITING_TIMEOUT`` on decode, which then aborts it.

TP rank 0 of each scheduler holds the channels. SGLang takes the least of the
ranks' polls, and each rank reads its own metadata buffers and counts its own
acknowledgements, so after each intake `Manager.settle` broadcasts what rank 0
took, and the requests its clock times out, and every rank applies it. A write's
end is on rank 0's clock alone: its sender answers ``Success`` from then on, and
the others' as soon as they have sent.
"""

import ctypes
import hashlib
import math
import os
import pickle

import zmq
from sglang.srt.disaggregation.base.conn import (
    BaseKVBootstrapServer,
    BaseKVManager,
    BaseKVReceiver,
    BaseKVSender,
    KVPoll,
    KVTransferDestination,
    KVTransferMetric,
)
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    KVTransferError,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import KVClassType
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils import broadcast_pyobj

from compass.core import runfile
from compass.core import runtime as clock
from compass.cost.kv_transfer import Link, Scope, TransferModel
from compass.cost.spec.machine import MachineSpec
from compass.engines.sglang import topology

#: ATOM's per-call KV law, which this adapter does not price.
CALL_LAW = "COMPASS_KV_CALL_LAW"
#: The transfer backend whose messages and aborts the stand-ins keep.
BACKEND = "mooncake"
#: The settings under which a prefill server polls while a step runs.
RESULT_POLLS = (
    "SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING",
    "SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING",
    "SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING",
)
#: The run-file key of the address each side's first DP rank binds for the other
#: side's KV messages; each further rank takes the next port.
ADDRESSES = {"P": "prefill_kv_address", "D": "decode_kv_address"}

#: This process's manager: a scheduler has one.
manager = None


def kv_class(orig, transfer_backend, class_type):
    """`get_kv_class` under a run: the stand-ins for the transfer backend's
    classes, and SGLang's own argument container, which every backend shares."""
    if class_type == KVClassType.KVARGS:
        return orig(transfer_backend, class_type)
    return {
        KVClassType.MANAGER: Manager,
        KVClassType.SENDER: Sender,
        KVClassType.RECEIVER: Receiver,
        KVClassType.BOOTSTRAP_SERVER: BootstrapServer,
    }[class_type]


def _address(run: dict, lp: str) -> str:
    """The KV socket LP `lp` binds, which its peers derive too: its side's address
    in the run file, else an abstract Unix socket of one network namespace."""
    side = lp[-1]
    if ADDRESSES[side] in run:
        rank = topology.schedulers(run, side).index(lp)
        return runfile.address(run, ADDRESSES[side], rank)
    key = f"{run['clock_endpoint']} {lp}"
    return f"ipc://@compass-{hashlib.sha256(key.encode()).hexdigest()[:32]}"


def check(run: dict) -> None:
    """Refuse, by its name, a transfer setting this module does not simulate."""
    disagg = get_disagg()
    if disagg.disaggregation_transfer_backend != BACKEND:
        raise ValueError(
            "--disaggregation-transfer-backend "
            f"{disagg.disaggregation_transfer_backend}: the SGLang adapter "
            f"simulates {BACKEND}'s transfer alone"
        )
    if disagg.disaggregation_enable_kv_checksum:
        raise ValueError(
            "--disaggregation-enable-kv-checksum digests the KV pages, and a "
            "simulated run holds none"
        )
    policy = disagg.disaggregation_decode_allocation_policy
    if policy != "early":
        raise ValueError(
            f"--disaggregation-decode-allocation-policy {policy}: the SGLang "
            "adapter times a transfer whose decode pages are allocated early"
        )
    for name in RESULT_POLLS if disagg.disaggregation_mode == "prefill" else ():
        if getattr(envs, name).get():
            raise ValueError(
                f"{name} is on: a prefill server then polls for a step's result "
                "while the step runs, and no poll moves the simulated clock"
            )
    if os.environ.get(CALL_LAW):
        raise ValueError(
            f"{CALL_LAW} is set: the SGLang adapter prices a KV write whole, not "
            "call by call"
        )
    stated = [key for key in ADDRESSES.values() if key in run]
    if len(stated) == 1:
        raise ValueError(
            f"the run file states {stated[0]} alone: state both of "
            f"{' and '.join(ADDRESSES.values())}, or neither"
        )
    for key in stated:
        runfile.address(run, key)
    _model(run, 1)  # refuses the link, whatever a page holds


def _model(run: dict, bytes_per_page: int) -> TransferModel:
    """What a write of pages of `bytes_per_page` costs over the run's link."""
    if "kv_link" not in run:
        raise ValueError(
            "the run file states no kv_link: a KV write is priced on the machine "
            f"spec's link of that name, {' or '.join(s.value for s in Scope)}"
        )
    scope = Scope(run["kv_link"])
    model = TransferModel.from_spec(
        MachineSpec.from_mapping(run["machine"]), bytes_per_page, scope
    )
    for stated, what in (
        (model.serve, "serve_* fields"),
        (model.nic_bandwidth_bytes_per_s, "nic_bandwidth_bytes_per_s"),
    ):
        if stated:
            raise ValueError(
                f"the machine spec's {scope.value} link states {what}, which the "
                "SGLang adapter does not price: it prices each write alone on its "
                "rank pair's link"
            )
    return model


class Manager(BaseKVManager):
    """A scheduler's side of the KV transfers: its channels, the status of each
    request by its bootstrap room, and prefill's links and writes."""

    supports_deferred_decode_kv_release = True

    register_deferred_abort_room = CommonKVManager.register_deferred_abort_room
    note_abort_ack = CommonKVManager.note_abort_ack
    is_abort_release_safe = CommonKVManager.is_abort_release_safe
    clear_deferred_abort_state = CommonKVManager.clear_deferred_abort_state

    def __init__(
        self, args, disaggregation_mode, server_args, is_mla_backend=False
    ) -> None:
        global manager
        self.run, self.rt, self.kv_args = runfile.spec(), clock.installed(), args
        self.model = _model(self.run, sum(args.kv_item_lens))
        self.tp = get_parallel().attn_tp_group
        self.enable_deferred_decode_kv_release = (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.get()
        )
        self._deferred_abort_ack_tracker, self._deferred_abort_generation = {}, 0
        self.prefill_info_table = {}
        prefill = disaggregation_mode == DisaggregationMode.PREFILL
        # How long a request may wait for the other side, and in which status.
        self.timeout_s, self.waits_in = (
            (envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get(), "Bootstrapping")
            if prefill
            else (envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get(), "WaitingForInput")
        )
        self.waits: dict[int, tuple[_Leg, float]] = {}  # each room's, and its start
        self.status: dict[int, int] = {}
        self.failures: dict[int, str] = {}
        # Prefill's: where each room's pages wait, (decode rank, aux_index,
        # prefix length), when each room's write ends, and each decode rank's links.
        self.asked: dict[int, tuple[int, int, int]] = {}
        self.ends: dict[int, float] = {}
        self.links: dict[int, list[Link]] = {}
        self.rank, self.peers = 0, {}  # this DP rank, and the socket to each peer
        if self.rt is not None:
            here, there = ("P", "D") if prefill else ("D", "P")
            self._open(topology.schedulers(self.run, here), there)
        manager = self

    def _open(self, own: list[str], there: str) -> None:
        rt, me = self.rt, self.rt.me.name
        self.rank, peers = own.index(me), topology.schedulers(self.run, there)
        into = [c.name for c in rt.table.channels_into(rt.me) if c.source.name in peers]
        inbox = self._socket(zmq.PULL)
        inbox.bind(_address(self.run, me))
        self.inbox = clock.WrappedSocket(rt, inbox, *into)
        for c in rt.table.channels_from(rt.me):
            if c.target.name in peers:
                out = self._socket(zmq.PUSH)
                out.connect(_address(self.run, c.target.name))
                self.peers[peers.index(c.target.name)] = clock.WrappedSocket(
                    rt, out, c.name
                )

    @staticmethod
    def _socket(kind: int) -> zmq.Socket:
        socket = zmq.Context.instance().socket(kind)
        socket.set_hwm(0)
        socket.linger = 0
        return socket

    # SGLang's side of a real backend's memory registration: there is no memory.
    def register_to_bootstrap(self) -> None: ...
    def register_buffer_to_engine(self) -> None: ...
    def deregister_buffer_to_engine(self) -> None: ...
    def set_kv_buffer_tensors(self, *args, **kwargs) -> None: ...

    def try_ensure_parallel_info(self, bootstrap_addr: str) -> bool:
        """Prefill's shape, from the run file: decode asks no server for it."""
        self.prefill_info_table[bootstrap_addr] = PrefillServerInfo(
            attn_tp_size=self.tp.world_size,
            attn_cp_size=1,
            dp_size=topology.dp_width(self.run, "P"),
            pp_size=1,
            page_size=self.kv_args.page_size,
            kv_cache_dtype=self.kv_args.kv_cache_dtype_str,
            follow_bootstrap_room=True,
        )
        return True

    def submit_prefill_recompute(self, *args, **kwargs) -> None:
        raise ValueError(
            "decode retracted a request and asks prefill to compute it again over "
            "HTTP, a request the run's channels do not carry"
        )

    _ensure_prefill_recompute_executor = submit_prefill_recompute

    def update(self, room: int, status: int) -> None:
        """Advance `room`: a failed room stays failed, and no room goes back."""
        now = self.status.get(room)
        if now != KVPoll.Failed:
            failed = status == KVPoll.Failed or now is None
            self.status[room] = status if failed else max(now, status)

    def fail(self, room: int, reason: str | None = None) -> None:
        if reason is not None:
            self.failures.setdefault(room, reason)
        self.update(room, KVPoll.Failed)

    def forget(self, room: int) -> None:
        self.status.pop(room, None)
        self.asked.pop(room, None)
        self.waits.pop(room, None)

    def tell(self, peer: int, *message, at: float = -math.inf) -> None:
        """Send DP rank `peer` of the other side `message`, to arrive at `at`,
        or after the channel's lookahead where that is later."""
        if self.rt is not None:
            out = self.peers[peer]
            soonest = self.rt.now + self.rt.table.lookahead(out.ch)
            out.send(pickle.dumps(message), at=max(at, soonest))

    def write(self, room: int, aux_index: int, pages: int) -> tuple[float, float]:
        """Start the write of `room`'s `pages`, whose metadata row is
        `aux_index`; when it starts and ends. Past TP rank 0 it only counts as
        sent."""
        if self.rt is None:
            return -math.inf, -math.inf
        peer, their_aux, _ = self.asked[room]
        links = self.links.setdefault(
            peer, [Link(self.model) for _ in range(self.tp.world_size)]
        )
        start = self.rt.now
        end = max([link.start(start, pages) for link in links])
        self.ends = {r: e for r, e in self.ends.items() if e > start} | {room: end}
        row = [
            ctypes.string_at(ptr + aux_index * n, n)
            for ptr, n in zip(self.kv_args.aux_data_ptrs, self.kv_args.aux_item_lens)
        ]
        self.tell(peer, "done", room, their_aux, row, at=end)
        return start, end

    def timeouts(self) -> dict[int, float]:
        """When each room still waiting for the other side times out."""
        status = getattr(KVPoll, self.waits_in)
        return {
            room: start + self.timeout_s
            for room, (_, start) in self.waits.items()
            if self.status.get(room) == status
        }

    def next_end(self) -> float:
        """When the next write ends or the next request times out, `math.inf`
        with neither."""
        if self.rt is None:
            return math.inf
        ends = [e for e in self.ends.values() if e > self.rt.now]
        # A timeout below 0 has passed as its wait starts: it is taken now.
        first = min([*ends, *self.timeouts().values()], default=math.inf)
        return max(self.rt.now, first)

    def settle(self) -> None:
        """Take the KV messages rank 0's clock has released, then the timeouts it
        has reached, on every rank."""
        messages = []
        if self.rt is not None:
            while self.inbox.poll(0):
                messages.append(pickle.loads(self.inbox.recv()))
            now = self.rt.now
            messages += [
                ("timeout", room, now - self.waits[room][1])
                for room, at in self.timeouts().items()
                if at <= now
            ]
        if self.tp.world_size > 1:
            messages = broadcast_pyobj(
                messages, self.tp.rank, self.tp.cpu_group, src=self.tp.ranks[0]
            )
        for kind, *message in messages:
            getattr(self, f"_on_{kind}")(*message)

    def _on_timeout(self, room: int, waited: float) -> None:
        if room in self.timeouts():  # the other side did not come in this pass
            self.waits[room][0].time_out(waited)

    def _on_pages(self, room: int, peer: int, aux_index: int, prefix: int) -> None:
        self.asked[room] = peer, aux_index, prefix
        self.update(room, KVPoll.WaitingForInput)

    def _on_abort(self, room: int, peer: int, generation: int | None) -> None:
        # A room that is unknown or done is left alone, as in SGLang: a request
        # that comes after its abort fails at its bootstrap timeout.
        if self.status.get(room) not in (None, KVPoll.Success):
            self.fail(room)
        self.tell(
            peer, "abort_ack", room, generation, at=self.ends.get(room, -math.inf)
        )

    def _on_done(self, room: int, aux_index: int, row: list[bytes]) -> None:
        # An aborted room's row is another request's once its hold ends.
        if self.status.get(room) == KVPoll.WaitingForInput:
            for ptr, data in zip(self.kv_args.aux_data_ptrs, row):
                ctypes.memmove(ptr + aux_index * len(data), data, len(data))
            self.update(room, KVPoll.Success)

    def _on_abort_ack(self, room: int, generation: int | None) -> None:
        for rank in range(self.tp.world_size):
            self.note_abort_ack(room, rank, generation)


class _Leg:
    """What a request's sender and receiver share: its status, and its end."""

    def __init__(self, mgr: Manager, bootstrap_room: int) -> None:
        self.kv_mgr, self.bootstrap_room = mgr, bootstrap_room
        self.conclude_state: int | None = None
        mgr.update(bootstrap_room, KVPoll.Bootstrapping)

    def start_wait(self) -> None:
        """Count the request's timeout from now, on rank 0's clock."""
        rt = self.kv_mgr.rt
        start = math.nan if rt is None else rt.now
        self.kv_mgr.waits[self.bootstrap_room] = self, start

    def time_out(self, waited: float) -> None:
        self.kv_mgr.fail(
            self.bootstrap_room,
            f"Request {self.bootstrap_room} timed out after {waited:.1f}s in "
            f"KVPoll.{self.kv_mgr.waits_in}",
        )

    def poll(self) -> int:
        if self.conclude_state is None:
            # SGLang's first poll of a waiting request already finds it late.
            if self.kv_mgr.timeout_s <= 0:
                self.kv_mgr._on_timeout(self.bootstrap_room, 0.0)
            status = self.kv_mgr.status[self.bootstrap_room]
            if status not in (KVPoll.Success, KVPoll.Failed):
                return status
            self.conclude_state = status
        return self.conclude_state

    def clear(self) -> None:
        self.kv_mgr.forget(self.bootstrap_room)
        if self.conclude_state is None:
            self.conclude_state = KVPoll.Failed

    def abort(self) -> None:
        if self.conclude_state != KVPoll.Failed:
            self.kv_mgr.fail(self.bootstrap_room, "Aborted by AbortReq.")
            self.conclude_state = KVPoll.Failed

    def failure_exception(self):
        self.conclude_state = KVPoll.Failed
        self.clear()
        reason = self.kv_mgr.failures.pop(self.bootstrap_room, None)
        raise KVTransferError(
            self.bootstrap_room,
            reason or "Failed by the other side's abort",
            is_from_another_rank=reason is None,
        )


class Sender(_Leg, BaseKVSender):
    """A prefill request's side of its transfer."""

    def __init__(
        self,
        mgr,
        bootstrap_addr,
        bootstrap_room,
        req_has_disagg_prefill_dp_rank=False,
    ) -> None:
        super().__init__(mgr, bootstrap_room)
        self.sent = 0
        self.start = self.end = math.inf
        self.start_wait()

    def init(self, num_kv_indices: int, aux_index: int | None = None) -> None:
        self.pages, self.aux_index = num_kv_indices, aux_index

    def pop_decode_prefix_len(self) -> int:
        return self.kv_mgr.asked[self.bootstrap_room][2]

    def should_send_kv_chunk(self, num_pages: int, last_chunk: bool) -> bool:
        return num_pages > 0 or last_chunk

    def send(self, kv_indices, state_indices=None, num_kv_tokens=None) -> None:
        if self.kv_mgr.status.get(self.bootstrap_room) != KVPoll.WaitingForInput:
            return  # aborted: its write never starts
        self.sent += len(kv_indices)
        if self.sent == self.pages:
            self.start, self.end = self.kv_mgr.write(
                self.bootstrap_room, self.aux_index, self.sent
            )
            self.kv_mgr.update(self.bootstrap_room, KVPoll.Transferring)

    def poll(self) -> int:
        rt = self.kv_mgr.rt
        ended = self.end < math.inf and (rt is None or rt.now >= self.end)
        if self.conclude_state is None and ended:
            self.kv_mgr.update(self.bootstrap_room, KVPoll.Success)
        return super().poll()

    poll_pp_consensus = poll

    def mark_prefill_complete(self) -> None:
        """Nothing is retained: the last `send` starts the whole write."""

    def get_transfer_metric(self) -> KVTransferMetric:
        if not math.isfinite(self.end):
            return KVTransferMetric()
        return KVTransferMetric(
            transfer_latency_s=self.end - self.start,
            transfer_total_bytes=self.kv_mgr.model.bytes_moved(self.sent),
        )


class Receiver(_Leg, BaseKVReceiver):
    """A decode request's side of its transfer."""

    require_staging = False

    def __init__(self, mgr, bootstrap_addr, bootstrap_room=None) -> None:
        super().__init__(mgr, bootstrap_room)
        self.bootstrap_infos: list[int] | None = None
        self.published = self.abort_notified = False

    def init(self, prefill_dp_rank: int) -> None:
        self.peer = prefill_dp_rank
        # One entry a prefill rank, each of which acknowledges an abort.
        self.bootstrap_infos = list(range(self.kv_mgr.tp.world_size))
        self.kv_mgr.update(self.bootstrap_room, KVPoll.WaitingForInput)

    def send_metadata(
        self,
        kv_indices,
        aux_index=None,
        state_indices=None,
        decode_prefix_len=None,
        destination=KVTransferDestination.DEVICE,
    ) -> None:
        self.published = True
        self.kv_mgr.tell(
            self.peer,
            "pages",
            self.bootstrap_room,
            self.kv_mgr.rank,
            aux_index,
            decode_prefix_len or 0,
        )
        self.start_wait()

    def time_out(self, waited: float) -> None:
        super().time_out(waited)
        self.ensure_abort_notified()

    def abort(self) -> None:
        super().abort()
        self.ensure_abort_notified()

    def ensure_abort_notified(self, *, force_arm: bool = False) -> None:
        """Tell prefill once that the request is aborted. Its acknowledgement
        is awaited where prefill may be writing: once the pages went out."""
        if self.abort_notified or self.bootstrap_infos is None:
            return
        generation = None
        if self.kv_mgr.enable_deferred_decode_kv_release and (
            force_arm or self.published
        ):
            generation = self.kv_mgr.register_deferred_abort_room(self.bootstrap_room)
        self.kv_mgr.tell(
            self.peer,
            "abort",
            self.bootstrap_room,
            self.kv_mgr.rank,
            generation,
        )
        self.abort_notified = True


class BootstrapServer(BaseKVBootstrapServer):
    """No server: decode reads prefill's shape in the run file."""

    def __init__(self, host: str, port: int) -> None: ...
