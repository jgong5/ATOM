# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decode keeps the receives of prefills that repeat each other's transfer ids apart."""

import pickle
from types import SimpleNamespace

import pytest

from compass.cost.records import engine_id
from compass.engines.atom.kv.connector import SimulatedKVConnectorScheduler

HEADS = ("engine-P0-pp0", "engine-P1-pp0")


class Notices:
    """A write-done channel's end on decode, holding the notices put in it."""

    def __init__(self):
        self.held = []

    def poll(self, _):
        return bool(self.held)

    def recv(self):
        return self.held.pop(0)


@pytest.fixture
def decode():
    d = object.__new__(SimulatedKVConnectorScheduler)
    d.is_producer, d._wide, d._latency_s = False, False, 0.0
    d._rt = SimpleNamespace(now=0.0)
    d._transfer, d._serve = (None, None), object()
    d._hash_block_size = 0
    d._receive_offset = lambda *_: 0
    d._peers = {engine_id(h): h for h in HEADS}
    stages = [h.replace("-pp0", f"-pp{k}") for h in HEADS for k in range(2)]
    d._done_socks = {(lp, 0): Notices() for lp in stages}
    d._listening, d._queued, d._due, d._failed = {}, [], {}, {}
    d.released = []
    d._send = lambda params, *_: d.released.append(params["remote_engine_id"])
    return d


def _take(d, name, head, tid):
    seq = SimpleNamespace(id=name, prompt_token_ids=[1, 2, 3], block_table=[0])
    seq.num_cached_tokens = 0
    seq.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": engine_id(head),
        "remote_pp_size": 2,
        "transfer_id": tid,
        "dp_rank": 0,
    }
    d.update_state_after_alloc(seq)


def test_two_prefills_same_transfer_id_ends_each_on_its_own_notices(decode):
    _take(decode, "a", HEADS[0], 5)
    _take(decode, "b", HEADS[1], 5)
    assert len(decode._listening) == 2, "the later one took the earlier one's place"

    def tell(head, stage, at):
        sock = decode._done_socks[head.replace("-pp0", f"-pp{stage}"), 0]
        sock.held.append(pickle.dumps((5, at)))

    # A stage of each prefill is done: neither request has both of its own.
    tell(HEADS[0], 0, 1.0)
    tell(HEADS[1], 0, 2.0)
    decode._heard()
    assert not decode._due
    tell(HEADS[1], 1, 3.0)
    decode._heard()
    assert decode._due == {"b": 3.0} and decode.released == [engine_id(HEADS[1])]
    tell(HEADS[0], 1, 4.0)
    decode._heard()
    assert decode._due == {"b": 3.0, "a": 4.0} and not decode._listening
