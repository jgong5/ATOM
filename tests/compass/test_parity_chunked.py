# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded P/D run stamps each chunked KV transfer (ROCm/ATOM #3773 +
#3976) on the calls ATOM makes to serve it, and decode's write-request
fence (#4064) and receives, written at the runner's exit.

`test_parity_writes`' connector doubles, a real `MooncakeConnector` holding
only the state its paths read, run one early-handoff transfer end to end
without a GPU: decode's `start_load_kv` builds a chunked write request, its
write-request thread (driven by hand) polls fences that are busy twice before
sending it; prefill's listener queues it until prefill's forward publishes
two of its four blocks, a send worker writes those, waits for the forward that
publishes the rest, writes them, waits for the handoff, writes the state (in
the slot variant, a model with per-request state), and sends the write-done,
which decode's listener completes and `get_finished` hands to the runner.
Torch's CUDA event is a double whose synchronize takes 2 ms. Then `compass fit
handoff` reads the record the two runners wrote.
"""

import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest
from aiter_stub import atom_under_stubs
from test_parity_writes import _listen, _producer, _receiving, _runner

from atom.compass.fit.handoff import fit_handoff
from atom.compass.parity import ENV
from atom.compass.parity.writes import FENCE_STAMPS

#: Prefill's four source blocks, and decode's.
SOURCE, DEST = [1, 2, 3, 4], [5, 6, 7, 8]
BLOCK = 16
GPU_EVENT_S = 2e-3


@pytest.fixture
def mc(monkeypatch):
    """ATOM's Mooncake connector module, its process groups stubbed (on a CPU
    runner the real ones probe a GPU arch on import), dropped again after the
    test with every ATOM module first imported for it."""
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", MagicMock())
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    with atom_under_stubs() as load:
        yield load("atom.kv_transfer.disaggregation.mooncake.mooncake_connector")


class _Event:
    """Torch's CUDA event: recorded at once, its synchronize `GPU_EVENT_S`."""

    def record(self, stream=None):
        pass

    def synchronize(self):
        time.sleep(GPU_EVENT_S)

    def query(self):
        return True


class _BusyFence:
    """A write fence whose GPU work ends at its third query."""

    def __init__(self):
        self.asked = 0

    def query(self):
        self.asked += 1
        return self.asked > 2


def _prefill_state(mc, digest):
    class Prefill(mc.ChunkedPrefill):
        """ATOM's chunked prefill, saying when its reader enters each wait."""

        entered: dict

        def wait_chunk(self, src_block_offset, src_blocks_per_dst_block=1):
            self.entered.setdefault(src_block_offset, threading.Event()).set()
            return super().wait_chunk(src_block_offset, src_blocks_per_dst_block)

    state = Prefill("p-a", SOURCE, len(SOURCE) * BLOCK, BLOCK, prompt_digest=digest)
    state.entered = {}
    return state


def _slot_transfer(
    self,
    request_data,
    target,
    src_block_ids,
    dst_block_ids,
    prefill_data,
    req_id,
    *,
    kv_cache_ready_event=None,
    engine=None,
    blocks_only=False,
):
    """A per-request-state model's block and slot write, as ATOM's makes its
    calls: the blocks, labelled ``block``, then unless `blocks_only` the state
    slot and staging row, ``slot``."""
    if src_block_ids:
        n = len(src_block_ids)
        self._rdma_write(
            target, [0] * n, [0] * n, [64] * n, req_id, "block", engine=engine
        )
    if not blocks_only:
        self._rdma_write(target, [0], [0], [4096], req_id, "slot", engine=engine)
    return True


def _receiver(mc):
    """`test_parity_writes`' consumer, with the state its `get_finished`
    reads and its sweeps that read more stubbed."""
    sent = []
    c = _receiving(mc, sent)
    lock = threading.Lock()
    c.__dict__.update(
        _write_request_error=None,
        _completed_prefills_lock=lock,
        _admission_results=set(),
        _chunked_prefills={},
        done_sending=set(),
        _expire_pending_recvs=lambda: None,
        _report_held_failures=lambda: None,
        _dispatch_ready_chunked_requests=lambda: None,
    )
    return c, sent


def _transfer(mc, tmp_path, monkeypatch, slot):
    """One early-handoff transfer, recorded on both sides under
    `tmp_path`'s prefill/ and decode/; prefill's state and engine log."""
    monkeypatch.setattr(mc.torch.cuda, "Event", _Event)
    monkeypatch.setattr(mc.torch.cuda, "current_stream", lambda *a, **k: None)
    if slot:
        monkeypatch.setattr(
            mc.MooncakeConnector, "_execute_block_slot_transfer", _slot_transfer
        )

    consumer, sent = _receiver(mc)
    monkeypatch.setenv(ENV, str(tmp_path / "decode" / "steps"))
    decode = _runner(consumer, monkeypatch)
    monkeypatch.setattr(consumer, "_record_write_fence", _BusyFence)
    from atom.kv_transfer.disaggregation.types import ConnectorMetadata

    receive = ConnectorMetadata._build_req_meta(
        req_id="d-a",
        local_block_ids=DEST,
        kv_transfer_params={
            "remote_block_ids": SOURCE,
            "remote_host": "10.0.0.1",
            "remote_handshake_port": 6301,
            "tp_size": 1,
            "transfer_id": "early-a",
            "chunked_transfer": True,
        },
    )
    consumer.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv={"d-a": receive})
    )
    assert consumer._post_queued_write_requests()
    ((_, (kind, payload)),) = sent
    assert kind == mc.MSG_WRITE_REQUEST
    request = msgpack.loads(payload)
    assert request["chunked_transfer"] and request["transfer_id"] == "early-a"
    if slot:  # what a decode with per-request state asks for
        request["has_slot_regions"] = True
        payload = msgpack.dumps(request)

    log = []
    producer = _producer(mc, log, threading.Barrier(1), matched=False)
    producer.__dict__.update(_cuda_device=0)
    monkeypatch.setenv(ENV, str(tmp_path / "prefill" / "steps"))
    prefill = _runner(producer, monkeypatch)
    state = _prefill_state(mc, request.get("prompt_digest"))
    producer._chunked_prefills["early-a"] = state
    producer._chunked_local_ids["p-a"] = "early-a"
    _listen(mc, monkeypatch, producer._write_listener, [[b"d", kind, payload]])
    assert len(producer._pending_chunked_requests) == 1, "queued until published"

    def forward(tokens):
        batch = SimpleNamespace(
            req_ids=["p-a"], total_seqs_num_prefill=1, context_lens=[tokens]
        )
        producer.publish_prefill_chunks(batch)

    forward(2 * BLOCK)
    # The reader writes the two blocks, then waits for the next publication.
    assert state.entered.setdefault(2, threading.Event()).wait(10)
    time.sleep(0.01)
    forward(4 * BLOCK)
    time.sleep(0.01)
    state.finish({"first_token_id": 9, "draft_token_ids": [3]})
    producer._send_executor.shutdown(wait=True)
    prefill.exit()

    dones = [p for p in producer.sent if p[0] == mc.MSG_WRITE_DONE]
    assert dones, producer.sent
    _listen(
        mc, monkeypatch, consumer._notification_listener, [[b"p", *p] for p in dones]
    )
    finished = consumer.get_finished()
    assert finished.finished_recving == {"d-a"}
    assert finished.received_handoffs["d-a"].first_token_id == 9
    decode.exit()
    return request, log


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("slot", [False, True], ids=["blocks", "state-slot"])
def test_a_chunked_transfer_is_stamped_from_its_publications_to_its_write_done(
    mc, tmp_path, monkeypatch, slot
):
    request, log = _transfer(mc, tmp_path, monkeypatch, slot)
    steps = tmp_path / "prefill" / "steps"
    source, reader = _lines(steps / "dp2.tp0.chunks.jsonl")
    # The legacy writes file holds no chunked write.
    assert (steps / "dp2.tp0.writes.jsonl").read_text() == ""

    assert source["kind"] == "source"
    assert (source["transfer_id"], source["request_id"]) == ("early-a", "p-a")
    assert (source["blocks"], source["tokens"]) == (4, 4 * BLOCK)
    (t1, n1), (t2, n2) = source["published"]
    assert (n1, n2) == (2, 4) and t1 < t2

    assert reader["kind"] == "write"
    assert reader["request_id"] == "d-a" and reader["transfer_id"] == "early-a"
    assert reader["write_nonce"] == request["write_nonce"]
    assert reader["consumer_tp_rank"] == 0
    assert reader["success"] is True and reader["hca"] == "ionic_2"
    one, two = reader["chunks"]
    assert (one["blocks"], two["blocks"]) == ([0, 2], [2, 4])
    # The first chunk's reader started after the publication; the second
    # waited for it.
    assert t1 <= one["t_wait_ns"][0]
    assert two["t_wait_ns"][0] < t2 <= two["t_wait_ns"][1]
    for chunk in (one, two):
        wait, execute = chunk["t_wait_ns"], chunk["t_exec_ns"]
        # The GPU event's synchronize lies between the wait and the write.
        assert execute[0] - wait[1] >= GPU_EVENT_S * 1e9
        calls = [t for c in chunk["rdma"] for t in c[:2]]
        assert [*wait, execute[0], *calls, execute[1]] == sorted(
            [*wait, execute[0], *calls, execute[1]]
        )
        assert {c[3] for c in chunk["rdma"]} == {"block"}
    assert reader["t_receipt_ns"] <= reader["t_serve_ns"][0] <= one["t_wait_ns"][0]
    handoff, notify = reader["t_handoff_ns"], reader["t_notify_ns"]
    assert two["t_exec_ns"][1] <= handoff[0] <= reader["t_finish_ns"] <= handoff[1]
    final = reader["final"]
    if slot:
        assert [c[2:] for c in final["rdma"]] == [[4096, "slot"]]
        assert handoff[1] <= final["t_exec_ns"][0] <= final["t_exec_ns"][1] <= notify[0]
        # Each block went once: 2 + 2 calls of 64 bytes a block, then the slot.
        assert sorted(entry[2] for entry in log) == [128, 128, 4096]
    else:
        assert final is None
        assert handoff[1] <= notify[0]
    assert notify[1] <= reader["t_serve_ns"][1]

    decode = tmp_path / "decode" / "steps"
    (written,) = _lines(decode / "dp6.tp0.writes.jsonl")
    assert written["request_id"] == "d-a" and written["success"] is True
    # The thread took the queue, polled the fence three times (busy twice,
    # WRITE_FENCE_POLL_S apart), then sent.
    fence, polls, busy = (written[k] for k in FENCE_STAMPS)
    assert polls == 3
    (send,) = written["t_send_ns"]
    assert written["t_sync_ns"] <= fence[0] < busy < fence[1] <= send[0]
    assert fence[1] - busy >= mc.WRITE_FENCE_POLL_S * 1e9
    assert reader["t_receipt_ns"] >= send[1]
    (received,) = _lines(decode / "dp6.tp0.recvs.jsonl")
    assert received["request_id"] == "d-a" and received["failed"] is False
    assert received["handoff"] is True
    complete = received["t_complete_ns"]
    assert written["t_write_done_ns"] <= complete[0] <= complete[1]
    assert complete[1] <= received["t_finished_ns"]


def test_the_fit_reads_what_the_wrappers_wrote(mc, tmp_path, monkeypatch):
    """`compass fit handoff` over the record above: one deployment on one
    node, the transfer's quantities read off the files the runners wrote."""
    _transfer(mc, tmp_path, monkeypatch, slot=True)
    doc = fit_handoff([tmp_path])
    steps = tmp_path / "prefill" / "steps"
    _, reader = _lines(steps / "dp2.tp0.chunks.jsonl")
    two = reader["chunks"][1]
    published = _lines(steps / "dp2.tp0.chunks.jsonl")[0]["published"][1][0]
    waited = doc["publication_to_write_s"]
    assert waited["n"] == 1
    assert waited["p50"] == pytest.approx((two["rdma"][0][0] - published) * 1e-9)
    assert waited["parts"]["gpu_event"]["p50"] >= GPU_EVENT_S
    assert doc["kv_write_req_s"]["n"] == 1 and doc["kv_write_req_s"]["p50"] >= 0
    assert doc["fence"]["polls"]["p50"] == 3
    assert doc["final_write"]["bytes_by_label"]["slot"]["p50"] == 4096
    assert doc["decode_receive"]["complete_s"]["n"] == 1
    # Two chunks, too few alone on their HCA for a link fit; their rates stand.
    assert doc["chunk_link"]["chunks"] == 2 and "unfitted" in doc["chunk_link"]
    assert set(doc["unfitted"]) == {"early_answer_s", "router"}
    assert doc["kv_write_req_s"]["source"]["files"] == [
        f"{tmp_path.name}/decode/steps/dp6.tp0.writes.jsonl",
        f"{tmp_path.name}/prefill/steps/dp2.tp0.chunks.jsonl",
        f"{tmp_path.name}/prefill/steps/dp2.tp0.writes.jsonl",
    ]


def test_a_landing_receiver_completes_through_the_stamped_method(
    mc, tmp_path, monkeypatch
):
    """A decode whose receives land (ATOM_PD_MLA_LANDING, on by default) has
    its `LandingReceiver` complete them through the method it was handed as
    the connector registered its caches, before the recording wrapped it:
    the receiver is handed the stamped one."""
    consumer, _ = _receiver(mc)
    handed = []
    consumer._landing = SimpleNamespace(
        _finish=lambda req_id, failed: handed.append((req_id, failed))
    )
    consumer._complete_recv = lambda req_id, failed: handed.append((req_id, failed))
    monkeypatch.setenv(ENV, str(tmp_path / "decode" / "steps"))
    decode = _runner(consumer, monkeypatch)
    consumer._landing._finish("d-l", False)
    decode.exit()
    assert handed == [("d-l", False)]
    (line,) = _lines(tmp_path / "decode" / "steps" / "dp6.tp0.recvs.jsonl")
    assert (line["request_id"], line["failed"]) == ("d-l", False)
    assert line["t_complete_ns"][0] <= line["t_complete_ns"][1]
