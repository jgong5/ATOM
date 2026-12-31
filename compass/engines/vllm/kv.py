# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's KV transfer on a simulated prefill-decode run: MoRI-IO's READ mode.

Each server keeps vLLM's own `MoRIIOConnectorScheduler`; `standin` replaces
the connector's worker half, which would move the KV, with nothing. The decode
engine core prices the reads instead (`Transfers.read`): a step's reads start
together, the step starts once the last has ended, and each request's
``kv_read_done`` notice leaves for its prefill rank then. The prefill engine
core reports the notices that have arrived as its worker would (`Transfers.sent`),
and vLLM's scheduler frees the blocks.

A read's prefill rank is the one its ``kv_transfer_params`` name under
`PRODUCER`, which this connector adds as the prefill request finishes: vLLM
starts each DP rank of a dense model as rank 0 of 1, so the ``remote_dp_rank``
it states there is 0 at every rank.
"""

import copy
import functools
import itertools
import math
import os

import zmq

from compass.core import runfile
from compass.core import runtime as clock
from compass.cost.kv_transfer import Link, Scope, TransferModel
from compass.cost.spec.machine import MachineSpec
from compass.engines.vllm.topology import KV_READ_DONE, engines, width

CONNECTOR = "MoRIIOConnector"
#: The environment variable that names this server's side, ``P`` or ``D``, to
#: every process it starts.
SIDE = "COMPASS_VLLM_PD_SIDE"
ROLES = {"kv_producer": "P", "kv_consumer": "D"}
#: The run-file key of the address the first prefill rank binds for the first
#: decode rank's notices; each further pair's port is the next one.
ADDRESS = "kv_read_done_address"
#: The ``kv_transfer_params`` key of the prefill DP rank that holds the KV.
PRODUCER = "compass_producer_dp_rank"
#: ATOM's switch for its law of a KV transfer's calls.
CALL_LAW = "COMPASS_KV_CALL_LAW"


def side(run: dict) -> str | None:
    """This process's side of the run `run`, None for a run without sides."""
    return os.environ[SIDE] if "router_s" in run else None


def serve_side(run: dict, args) -> None:
    """Set `SIDE` for the server that ``vllm serve`` starts from `args`, refused
    where they do not serve a side of the run `run`, or its link is not priced:
    here a refusal ends the server before it loads the model."""
    from vllm.envs import VLLM_SERVER_DEV_MODE, VLLM_USE_RUST_FRONTEND

    if getattr(args, "grpc", False):
        raise ValueError(
            "--grpc: the vLLM adapter hooks vLLM's HTTP API server, which this "
            "replaces, so serve without it"
        )
    if VLLM_USE_RUST_FRONTEND:
        raise ValueError(
            "VLLM_USE_RUST_FRONTEND is on: the vLLM adapter hooks vLLM's Python API "
            "server, which this replaces, so serve with it unset or 0"
        )
    if VLLM_SERVER_DEV_MODE:
        raise ValueError(
            "VLLM_SERVER_DEV_MODE is on: the vLLM adapter simulates none of the "
            "development routes this adds to vLLM's API server, so serve with it "
            "unset or 0"
        )
    one = (
        "the vLLM adapter's topology declares one API server that holds every "
        "engine core"
    )
    for name in ("headless", "data_parallel_multi_port_external_lb"):
        if getattr(args, name, False):
            raise ValueError(f"--{name.replace('_', '-')}: {one}, so serve without it")
    # vLLM takes an unset API server count from a DP size, and waits for the engine
    # cores its local size leaves to other nodes.
    dp = getattr(args, "data_parallel_size", 1)
    for name, n in (("api_server_count", 1), ("data_parallel_size_local", dp)):
        count = getattr(args, name, None)
        if count is not None and count < n:
            raise ValueError(f"--{name.replace('_', '-')} {count} is below {n}: {one}")
    config = args.kv_transfer_config
    # vLLM turns it into the KV connector after this check, whatever `config` names.
    if args.kv_offloading_size is not None:
        raise ValueError(
            f"--kv-offloading-size {args.kv_offloading_size}: the vLLM adapter "
            "prices no KV offload, so serve without it"
        )
    if "router_s" not in run:
        if config is not None:
            raise ValueError(
                "--kv-transfer-config under a run file with no router_s: only a "
                "prefill-decode run transfers KV"
            )
        return
    own = ROLES.get(getattr(config, "kv_role", None))
    if (
        own is None
        or config.kv_connector != CONNECTOR
        or config.kv_connector_module_path is not None
    ):
        raise ValueError(
            "a prefill-decode run serves each side with --kv-transfer-config of "
            f"kv_connector {CONNECTOR}, no kv_connector_module_path and kv_role "
            f"{' or '.join(ROLES)}, got {config}"
        )
    if args.data_parallel_size != width(run, own):
        raise ValueError(
            f"side {own} serves at --data-parallel-size {args.data_parallel_size} "
            f"and the run file states {width(run, own)}: serve at its DP width"
        )
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_common

    mode = moriio_common.get_moriio_mode(config)
    if mode != moriio_common.MoRIIOMode.READ:
        raise ValueError(
            f"MoRI-IO's {mode.name} mode: the vLLM adapter simulates its "
            'READ mode, kv_connector_extra_config {"read_mode": true}'
        )
    link_model(run)
    runfile.address(run, ADDRESS)
    os.environ[SIDE] = own


def pick_laws(run: dict) -> None:
    """Replace each law `run` lists an entry a side of by the one fitted under this
    process's side, as ATOM picks a stage's; refused where not exactly one was."""
    for law, key in (("step_linear", "vllm_key"), ("host", "key")):
        listed = run.get(law)
        if not isinstance(listed, list):
            continue
        roles = [(entry.get(key) or {}).get("kv_role") for entry in listed]
        own = [e for e, role in zip(listed, roles) if ROLES.get(role, "") == side(run)]
        if len(own) != 1:
            raise ValueError(
                f"{law}: side {side(run)} takes the one entry fitted under its own "
                f"kv_role, and the run file's were fitted under {roles}"
            )
        run[law] = own[0]


def install() -> None:
    """Give vLLM `standin` where it asks its registry for `CONNECTOR`."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    KVConnectorFactory._registry[CONNECTOR] = standin


@functools.cache
def standin() -> type:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorRole,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_connector

    base = moriio_connector.MoRIIOConnector

    class StandIn(base):
        """MoRI-IO's connector with no worker half."""

        def __init__(self, vllm_config, role, kv_cache_config) -> None:
            if role == KVConnectorRole.SCHEDULER:
                super().__init__(vllm_config, role, kv_cache_config)
            else:
                KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
                self.mode = moriio_connector.MoRIIOMode.READ
                self.connector_scheduler = self.connector_worker = None
            self.dp_rank = vllm_config.parallel_config.data_parallel_index

        def request_finished(self, request, block_ids):
            return self._named(*super().request_finished(request, block_ids))

        def request_finished_all_groups(self, request, block_ids):
            return self._named(*super().request_finished_all_groups(request, block_ids))

        def _named(self, delay_free, params):
            return delay_free, params and params | {PRODUCER: self.dp_rank}

        def build_connector_meta(self, scheduler_output):
            own = self.connector_scheduler
            # vLLM's metadata keeps only the parameters it knows, and building
            # it empties the reads.
            producers = {
                name: own._req_kv_params.get(name, request.kv_transfer_params)[PRODUCER]
                for name, (request, _) in own._reqs_need_recv.items()
            }
            metadata = super().build_connector_meta(scheduler_output)
            metadata.producers = producers
            return metadata

        def update_connector_output(self, connector_output) -> None:
            held = list(self.connector_scheduler._deferred_send_deadlines)
            super().update_connector_output(connector_output)
            # vLLM frees the blocks in this set's order, which is the ids' hash.
            if sent := connector_output.finished_sending:
                connector_output.finished_sending = [r for r in held if r in sent]

    return StandIn


def link_model(run: dict) -> TransferModel:
    """The price of the run's KV link, by the byte."""
    if os.environ.get(CALL_LAW):
        raise ValueError(f"{CALL_LAW} names a law of ATOM's transfer calls: unset it")
    machine = MachineSpec.from_mapping(run["machine"])
    model = TransferModel.from_spec(machine, 1, Scope(run["kv_link"]))
    if model.serve is not None or model.nic_bandwidth_bytes_per_s:
        raise ValueError(
            f"the {run['kv_link']} link states serve_* fields or a "
            "nic_bandwidth_bytes_per_s, fitted to ATOM's transfers; the vLLM "
            "adapter prices a read by the link's latency and bandwidth"
        )
    return model


class Transfers:
    """An engine core's end of its side's ``kv_read_done`` channels, and on the
    decode side the links its reads move on: one per prefill rank, which stands
    for the link of each TP rank pair, since every TP rank reads its shard of
    the same blocks at the same time."""

    def __init__(self, rt: clock.LPRuntime, run: dict, connector, config) -> None:
        self.rt, self.scheduler = rt, connector.connector_scheduler
        self.tp = config.parallel_config.tensor_parallel_size
        self.block_bytes = [
            group.page_size_bytes
            for group in connector._kv_cache_config.transfer_groups
        ]
        self.end = -math.inf  # the last read's end
        self.unmapped: list[str] = []  # notices whose request vLLM does not name yet
        self.links: dict[int, Link] = {}
        self.pushes: dict[int, clock.WrappedSocket] = {}
        self.pulls: list[clock.WrappedSocket] = []
        model = link_model(run)
        decode, prefill = engines(run, "D"), engines(run, "P")
        pairs = itertools.product(range(len(decode)), range(len(prefill)))
        for k, (d, p) in enumerate(pairs):
            if rt.me.name not in (decode[d], prefill[p]):
                continue
            tag = "" if len(decode) == len(prefill) == 1 else f"#dp{d}.dp{p}"
            pull = rt.me.name == prefill[p]
            raw = zmq.Context.instance().socket(zmq.PULL if pull else zmq.PUSH)
            (raw.bind if pull else raw.connect)(runfile.address(run, ADDRESS, k))
            sock = clock.WrappedSocket(
                rt, raw, clock.channel_of(rt, f"{KV_READ_DONE}{tag}")
            )
            if pull:
                self.pulls.append(sock)
            else:
                self.pushes[p], self.links[p] = sock, Link(model)

    def read(self, metadata, at: float) -> float:
        """Run the reads of a step, `metadata` its connector metadata, from `at`
        or the last read's end, the later; when the last of them ends. A
        request's notice leaves then, one that reads no block's as they start."""
        start = end = max(at, self.end)
        moved = {}
        for name, read in metadata.reqs_to_recv.items():
            if read.tp_size != self.tp:
                raise ValueError(
                    f"a prefill at TP {read.tp_size} and a decode at TP {self.tp}: "
                    "the vLLM adapter prices reads between equal TP widths"
                )
            rank = metadata.producers[name]
            size = sum(
                len(ids) * each
                for ids, each in zip(read.local_block_ids, self.block_bytes)
            )
            if size:
                moved[read.transfer_id] = rank
                end = max(end, self.links[rank].start(start, size))
            else:
                self._notify(rank, read.transfer_id, start)
        for transfer, rank in moved.items():
            self._notify(rank, transfer, end)
        if moved:
            self.end = end
        return end

    def _notify(self, rank: int, transfer: str, at: float) -> None:
        sock = self.pushes[rank]
        lookahead_s = self.rt.table.lookahead(sock.ch)
        sock.send(transfer.encode(), at=at + lookahead_s)

    def sent(self) -> list[str]:
        """The requests whose KV was read, by the notices arrived by now."""
        for sock in self.pulls:
            while sock.poll(0):
                self.unmapped.append(sock.recv().decode())
        names = self.scheduler.transfer_id_to_request_id
        sent = [names[t] for t in self.unmapped if t in names]
        self.unmapped = [t for t in self.unmapped if t not in names]
        return sent


def reported(output, sent: list[str]):
    """`output`, or a copy where vLLM shares it, with the requests of `sent` as
    those whose KV was read."""
    from vllm.v1.outputs import KVConnectorOutput

    output = copy.copy(output)
    output.kv_connector_output = KVConnectorOutput(finished_sending=set(sent) or None)
    return output
