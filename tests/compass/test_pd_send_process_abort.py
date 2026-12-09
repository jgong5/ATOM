# SPDX-License-Identifier: MIT
"""An aborted request's send, reported from a send process (`ATOM_PD_SEND_PROCESS`).

A Mooncake producer stage that sends from a send process keeps no saved prefill
of its own: it hands each to the child (`cache_saved_prefills`). An abort, the
scheduler's or a decode's `MSG_ABORT` on the child's listener, has to reach
that saved prefill and report the send through the hooks a finished send takes,
which the child answers by telling its stage; otherwise the stage never frees
the aborted request's blocks.

On `test_pd_send_process.py`'s harness: no device, no NIC.
"""

import multiprocessing
import queue
from unittest.mock import MagicMock, call

import test_pd_chunked_transfer as protocol
from test_pd_send_process import (  # noqa: F401 - autouse fixtures
    SINGLE,
    SRC,
    Harness,
    as_child,
    harness_connector_module,
    host_gather,
    host_streams,
    send_stage,
)

from atom.kv_transfer.disaggregation.mooncake import send_process as sp

ENTRY = {"block_ids": SRC, "swa_block_ids": [], "slot_index": -1}


def test_an_abort_in_the_send_process_reports_the_send_to_its_stage(monkeypatch):
    c = as_child(Harness(SINGLE, 0), monkeypatch)
    c.cache_saved_prefills({"xfer-a": ENTRY})

    c._abort_transfers(["xfer-a"])  # as its listener takes a decode's MSG_ABORT

    assert c._done_ids == ["xfer-a"] and not c.done_sending
    assert "xfer-a" not in c._completed_prefills
    assert not c._ready.wait("xfer-a", 0)
    c._abort_transfers(["xfer-a"])
    assert c._done_ids == ["xfer-a"]  # reported once


def test_the_stage_hands_a_scheduler_abort_to_its_send_process_behind_the_save():
    stage = send_stage()
    stage._completed_prefills = {}
    link = stage._send_process = MagicMock()
    meta = protocol.ConnectorMetadata()
    meta.add_new_req_to_save(9, [4, 5], {"transfer_id": "xfer-b"})
    meta.reqs_not_processed = {9}

    stage.start_load_kv(meta)

    assert link.method_calls == [
        call.saved({9: {"block_ids": [4, 5], "swa_block_ids": [], "slot_index": -1}}),
        call.aborted([9]),
    ]
    assert not stage.done_sending


def test_the_link_relays_an_abort_and_the_send_process_applies_it(monkeypatch):
    link = object.__new__(sp.StageLink)
    link._queue = queue.SimpleQueue()
    link.saved({"r": ENTRY})
    link.aborted(["r"])
    relayed = [link._queue.get_nowait(), link._queue.get_nowait()]
    assert relayed == [(sp.SAVED, {"r": ENTRY}), (sp.ABORT, ["r"])]

    c = as_child(Harness(SINGLE, 0), monkeypatch, ready=())
    reader, writer = multiprocessing.Pipe(duplex=False)
    for message in (*relayed, (sp.STOP, None)):
        writer.send(message)
    sp._follow_stage(c, reader)

    assert c._done_ids == ["r"] and "r" not in c._completed_prefills
