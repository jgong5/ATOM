# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A Mooncake engine asked for RDMA that opened no HCA refuses to start (#4778).

Mooncake's ``initialize`` returns 0 with no HCA, and its intra-node HIP
transport then serves the transfers: on one MI355X node its copies into the
decode GPU landed only once the decode went idle, so a GLM-5.3-Flash 1P1D
decode ran one request at a time. The topologies are the ones Mooncake
reported on that node (mi355-gpu-44), the provider of the container's image
and then the host's.

The scheduler half pins that a P/D consumer admits every receive that landed
in one tick, beside the request it runs: the decode's admission was not what
serialized it.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.ec_transfer import mooncake as ec
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.mooncake.rail_engine_pool import RailEnginePool
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.utils import mooncake_hca

# `get_local_topology()` under the image's ionic provider: libibverbs opens none.
NO_HCA = '{"cpu:0": [[], []], "cpu:1": [[], []]}'
# ... and under the host's, cut to two locations.
HCAS = (
    '{"cpu:0": [["ionic_0", "ionic_1"], ["ionic_4", "ionic_5"]], '
    '"hip:4": [["ionic_4"], ["ionic_0", "ionic_1", "ionic_5"]]}'
)


def test_the_hcas_are_every_one_a_location_lists():
    assert mooncake_hca.topology_hcas(NO_HCA) == set()
    assert mooncake_hca.topology_hcas("") == set()
    assert mooncake_hca.topology_hcas(HCAS) == {
        "ionic_0",
        "ionic_1",
        "ionic_4",
        "ionic_5",
    }


@pytest.fixture(scope="module")
def mc():
    """The connector module, under the AITER stand-ins (a CPU job without AITER;
    skipped where AITER is installed but has no GPU to probe)."""
    with atom_without_aiter() as load:
        return load("atom.kv_transfer.disaggregation.mooncake.mooncake_connector")


def connector(mc, monkeypatch, role, protocol, topology):
    """A connector on ``ionic_4`` whose engine reports ``topology``."""
    monkeypatch.setattr(mc.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("ATOM_HOST_IP", "10.2.228.22")
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    monkeypatch.delenv("ATOM_MOONCAKE_MATCHED_RAILS", raising=False)
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(mc, "get_tp_group", lambda: group)
    monkeypatch.setattr(mc, "get_dp_group", lambda: group)
    engine = MagicMock()
    engine.initialize.return_value = 0
    engine.get_rpc_port.return_value = 16130
    engine.get_local_topology.return_value = topology
    monkeypatch.setattr(mc, "_MOONCAKE_AVAILABLE", True)
    monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
    monkeypatch.setattr(mc, "get_open_port", lambda: 41000)
    monkeypatch.setattr(mc.zmq, "Context", MagicMock())
    monkeypatch.setattr(mc, "ThreadPoolExecutor", MagicMock())
    return mc.MooncakeConnector(
        SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_rank=0),
            pipeline_parallel_size=1,
            hf_config=SimpleNamespace(num_hidden_layers=2),
            kv_cache_block_size=16,
            decode_context_parallel_size=1,
            dcp_config=SimpleNamespace(interleave_size=1),
            kv_transfer_config={
                "kv_role": role,
                "protocol": protocol,
                "ib_device": "ionic_4",
            },
        )
    )


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_an_rdma_connector_whose_engine_opened_no_hca_refuses(mc, monkeypatch, role):
    with pytest.raises(RuntimeError) as refused:
        connector(mc, monkeypatch, role, "rdma", NO_HCA)
    message = str(refused.value)
    assert "opened no RDMA device for protocol=rdma (ib_device='ionic_4')" in message
    assert "`ibv_devices` lists none" in message


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_an_rdma_connector_on_an_opened_hca_starts(mc, monkeypatch, role):
    assert (
        connector(mc, monkeypatch, role, "rdma", HCAS).engine_id == "10.2.228.22:16130"
    )


@pytest.mark.parametrize(
    "protocol, topology",
    [
        ("tcp", NO_HCA),
        # An older Mooncake, or a double, says nothing it can be judged by.
        ("rdma", MagicMock()),
        ("rdma", None),
    ],
)
def test_no_refusal_without_rdma_or_a_topology(mc, monkeypatch, protocol, topology):
    connector(mc, monkeypatch, "kv_consumer", protocol, topology)


class TopologyEngine:
    def __init__(self, topology):
        self.topology = topology
        self.registered = []

    def initialize(self, ip, metadata, protocol, device):
        return 0

    def get_local_topology(self):
        return self.topology

    def register_memory(self, ptr, size):
        self.registered.append(ptr)
        return 0

    def get_rpc_port(self):
        return 17000


def test_a_matched_rail_that_opened_no_hca_is_refused_before_registering():
    rail = TopologyEngine(NO_HCA)
    pool = RailEnginePool(
        lambda: rail,
        TopologyEngine(HCAS),
        "ionic_0",
        ["ionic_0", "ionic_4"],
        lambda device: "127.0.0.1",
    )
    pool.set_regions([1024], [64])
    with pytest.raises(RuntimeError, match="ib_device='ionic_4'"):
        pool.get("ionic_4")
    assert rail.registered == []
    with pytest.raises(RuntimeError, match="previously failed"):
        pool.get("ionic_4")


@pytest.mark.parametrize("topology, refused", [(NO_HCA, True), (HCAS, False)])
def test_the_image_embedding_engine_refuses_rdma_without_an_hca(
    monkeypatch, topology, refused
):
    monkeypatch.setattr(ec, "MOONCAKE_AVAILABLE", True)
    monkeypatch.setattr(
        ec, "TransferEngine", lambda: TopologyEngine(topology), raising=False
    )
    monkeypatch.setattr(ec, "get_ip", lambda: "192.0.2.7")
    monkeypatch.delenv("ATOM_MOONCAKE_MATCHED_RAILS", raising=False)
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    if refused:
        with pytest.raises(RuntimeError, match="opened no RDMA device"):
            ec._open_engine(torch.device("cpu"), "rdma", "ionic_4")
    else:
        _, session = ec._open_engine(torch.device("cpu"), "rdma", "ionic_4")
        assert session == "192.0.2.7:17000"


class Consumer(KVConnectorSchedulerBase):
    """A P/D consumer's scheduler side: receives land when the test says."""

    is_producer = False
    is_offload = False

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def update_state_after_alloc(self, seq): ...
    def build_connector_meta(self):
        return None

    def request_finished(self, seq): ...
    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...
    def should_defer_free(self, seq):
        return False


def test_a_consumer_admits_every_landed_receive_beside_the_one_it_runs(
    mock_config, seq_factory
):
    """Three received requests land while one decodes: the next step decodes
    all four."""
    mock_config.num_kvcache_blocks = 64
    mock_config.max_num_seqs = 8
    scheduler = Scheduler(mock_config)
    scheduler.kv_connector = Consumer()
    bm = scheduler.block_manager
    seqs = []
    for i in range(4):
        seq = seq_factory([10 + i] * 8, kv_transfer_params={"do_remote_prefill": True})
        scheduler.add(seq)
        assert bm.allocate(seq, bm.can_allocate(seq))
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        scheduler._count_inflight_load(seq)
        seqs.append(seq)
    assert list(scheduler.waiting) == seqs

    scheduler.finished_recving_kv_req_ids.append(seqs[0].id)
    _, first = scheduler.schedule()
    assert list(first) == [seqs[0].id]

    scheduler.finished_recving_kv_req_ids.extend(seq.id for seq in seqs[1:])
    batch, scheduled = scheduler.schedule()
    assert sorted(scheduled) == sorted(seq.id for seq in seqs)
    assert batch.total_seqs_num_decode == 4
    assert not scheduler.waiting
