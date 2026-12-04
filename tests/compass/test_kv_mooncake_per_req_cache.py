# SPDX-License-Identifier: MIT
"""Mooncake's consumer skips the blocks its prefix cache holds when the
producer's `hash_block_size` matches its own, a request with per-request cache
state too: since ATOM #3901 that state moves whole as a slot, and its decode
takes a KV-only hit (`supplies_state`). Before it, `has_per_req_cache` alone
turned the incremental offset off. Compass's simulated decode side must find
the same remote page geometry, skip the same blocks, say the same of the
state, and price the blocks Mooncake's worker slices.
"""

from __future__ import annotations

import importlib
import itertools
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from atom.compass.kv.connector import SimulatedKVConnectorScheduler


CONNECTOR = "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"


def _connector_module(monkeypatch):
    """ATOM's Mooncake connector module, imported with aiter's parallel state a
    stand-in where no test imported it before. One imported here leaves with
    the stand-in, so no later file finds it bound to one (the conftest's
    `kernel_stand_ins_stay_in_their_module`)."""
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", MagicMock())
    if CONNECTOR not in sys.modules:
        monkeypatch.setitem(sys.modules, CONNECTOR, None)  # undone: deleted
        del sys.modules[CONNECTOR]
    return importlib.import_module(CONNECTOR)


@pytest.mark.parametrize("has_per_req_cache, expected", [(False, 4), (True, 4)])
def test_a_cached_prefix_is_skipped_with_or_without_per_request_state(
    has_per_req_cache, expected, monkeypatch
):
    mc = _connector_module(monkeypatch)
    own = 16
    scheduler = object.__new__(mc.MooncakeConnectorScheduler)
    scheduler.is_producer = False
    scheduler._speculative = False  # ATOM #3773's early handoff, off
    scheduler.block_size, scheduler.dcp_size, scheduler.hash_block_size = own, 1, own
    scheduler._reqs_need_recv = {}
    scheduler._chunked_waiting, scheduler._chunked_ready = {}, set()
    scheduler.transfer_id_to_request_id = {}
    scheduler.request_id_to_transfer_id = {}
    seq = SimpleNamespace(
        id=0,
        kv_transfer_params={"do_remote_prefill": True, "hash_block_size": own},
        block_table=list(range(8)),
        state_slot=-1,
        has_per_req_cache=has_per_req_cache,
        num_cached_tokens=4 * own,
    )
    scheduler.update_state_after_alloc(seq)
    assert seq.kv_transfer_params["num_computed_blocks"] == expected


@pytest.mark.parametrize("consumer_dcp", [1, 2])
def test_simulated_pages_line_up_matches_mooncake(consumer_dcp, monkeypatch):
    """The simulated decode side skips its cached prefix exactly when
    Mooncake's consumer finds a remote page geometry; both then apply the same
    per-request-cache and hash-block-size guards."""
    mc = _connector_module(monkeypatch)
    own = 16
    ref = object.__new__(mc.MooncakeConnectorScheduler)
    ref._speculative = False  # ATOM #3773's early handoff, off
    ref.block_size, ref.dcp_size = own, consumer_dcp
    ref.hash_block_size = own * consumer_dcp
    sim = object.__new__(SimulatedKVConnectorScheduler)
    sim._block_size, sim._dcp_size = own, consumer_dcp
    sim._hash_block_size = own * consumer_dcp
    sizes = [None, own // 2, own, 2 * own, 4 * own]
    for block_size, dcp_size, hash_block_size in itertools.product(
        sizes, [None, 1, 2, 4], sizes
    ):
        blob = {
            k: v
            for k, v in (
                ("block_size", block_size),
                ("dcp_size", dcp_size),
                ("hash_block_size", hash_block_size),
            )
            if v is not None
        }
        assert sim._pages_line_up(blob) == (
            ref._remote_page_geometry(blob) is not None
        ), blob


@pytest.mark.parametrize("has_per_req_cache", [False, True])
def test_an_unsharded_producer_into_dcp2_is_priced_on_mooncakes_slices(
    has_per_req_cache, monkeypatch
):
    """With a cached prefix, a DCP-1 producer feeding a DCP-2 consumer skips
    `src_block_skip_factor` source blocks per cached consumer block. The
    simulated decode side prices as many consumer blocks as Mooncake's worker
    slices, and those carry the tokens of the source blocks it slices."""
    mc = _connector_module(monkeypatch)
    own, dcp, cached = 16, 2, 5
    blob = {
        "do_remote_prefill": True,
        "block_size": own,
        "dcp_size": 1,
        "hash_block_size": own,
        "transfer_id": 0,
        "remote_block_ids": list(range(100, 116)),
        "remote_host": "producer",
        "remote_handshake_port": 1,
    }

    def seq():
        return SimpleNamespace(
            id=0,
            kv_transfer_params=dict(blob),
            block_table=list(range(8)),
            state_slot=-1,
            has_per_req_cache=has_per_req_cache,
            num_cached_tokens=cached * own * dcp,
        )

    ref = object.__new__(mc.MooncakeConnectorScheduler)
    ref.is_producer = False
    ref._speculative = False  # ATOM #3773's early handoff, off
    ref.block_size, ref.dcp_size, ref.hash_block_size = own, dcp, own * dcp
    ref._reqs_need_recv, ref._reqs_need_save = {}, {}
    ref._chunked_waiting, ref._chunked_ready = {}, set()
    ref._pending_chunked_admissions, ref._producer_admission_undo = {}, {}
    ref.transfer_id_to_request_id, ref.request_id_to_transfer_id = {}, {}
    ref.update_state_after_alloc(seq())
    sent = []
    worker = MagicMock(is_producer=False, tp_size=1, tp_rank=0, _mla_landing=None)
    worker._has_slot_regions = False
    # ATOM #4064 queues the requests with their write fence (a MagicMock here).
    worker._enqueue_write_requests = lambda requests, fence=None: sent.extend(
        frames[1] for _, frames in requests
    )
    monkeypatch.setattr(mc, "msgpack", SimpleNamespace(dumps=lambda body: body))
    mc.MooncakeConnector.start_load_kv(worker, ref.build_connector_meta())
    (body,) = sent

    sim = object.__new__(SimulatedKVConnectorScheduler)
    sim.is_producer, sim._transfer = False, (None,)
    sim._block_size, sim._dcp_size, sim._hash_block_size = own, dcp, own * dcp
    sim._rt, sim._latency_s, sim._wide = SimpleNamespace(now=0.0), 0.0, False
    sim._peers, sim._due = {"P": "engine-P"}, {}
    sim._queued, sim._device_end = [], 0.0
    writes = []
    send = lambda message, at=None: writes.append(message)
    sim._socks = {("engine-P", 0): SimpleNamespace(send=send)}
    sim._written = lambda pair, a, blocks: 0.0
    sim.update_state_after_alloc(seq())
    sim.device_done(None)  # the queued write request leaves once the device ran
    (write,) = writes
    _, priced, _, _ = pickle.loads(write)

    assert body["num_computed_blocks"] == cached
    assert priced == len(body["dst_block_ids"]) == 3
    assert len(body["src_block_ids"]) * blob["block_size"] == priced * own * dcp


@pytest.mark.parametrize("has_per_req_cache", [False, True])
@pytest.mark.parametrize("is_producer", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_the_simulated_side_says_what_mooncake_says_of_a_receive_s_state(
    has_per_req_cache, is_producer, remote, monkeypatch
):
    """ATOM #3901: a decode receiving a per-request state model's request takes
    its state whole from the producer (`supplies_state`), so its BlockManager
    takes a KV-only hit; the simulated decode side says the same."""
    mc = _connector_module(monkeypatch)
    seq = SimpleNamespace(
        has_per_req_cache=has_per_req_cache,
        kv_transfer_params={"do_remote_prefill": remote},
    )
    ref = object.__new__(mc.MooncakeConnectorScheduler)
    sim = object.__new__(SimulatedKVConnectorScheduler)
    ref.is_producer = sim.is_producer = is_producer

    said = ref.supplies_state(seq)
    assert sim.supplies_state(seq) == said
    assert said == (has_per_req_cache and remote and not is_producer)
