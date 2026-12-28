# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decode keeps apart the receives of senders that repeat each other's transfer ids."""

import pickle
from types import SimpleNamespace

import pytest

from compass.cost.records import engine_id
from compass.engines.atom.kv.connector import SimulatedKVConnectorScheduler

HEADS = ("engine-P0-pp0", "engine-P1-pp0")
#: Two senders that count their ids alike, by (head, DP rank): two prefills, and
#: two ranks of one.
SENDERS = {
    "two prefills": [(HEADS[0], 0), (HEADS[1], 0)],
    "two ranks": [(HEADS[0], 0), (HEADS[0], 1)],
}


class Notices:
    """A write-done channel's end on decode, holding the notices put in it."""

    def __init__(self):
        self.held = []

    def poll(self, _):
        return bool(self.held)

    def recv(self):
        return self.held.pop(0)


@pytest.fixture(params=SENDERS.values(), ids=SENDERS)
def decode(request):
    d = object.__new__(SimulatedKVConnectorScheduler)
    d.senders = request.param
    d.is_producer, d._latency_s = False, 0.0
    d._wide = any(rank for _, rank in d.senders)
    d._rt = SimpleNamespace(now=0.0)
    d._transfer, d._serve = (None, None), object()
    d._hash_block_size = 0
    d._receive_offset = lambda *_: 0
    d._peers = {engine_id(h): h for h in HEADS}
    d._done_socks = {
        (h.replace("-pp0", f"-pp{k}"), rank): Notices()
        for h, rank in d.senders
        for k in range(2)
    }
    d._listening, d._queued, d._due, d._failed = {}, [], {}, {}
    d.released = []
    d._send = lambda params, *_: d.released.append(
        (params["remote_engine_id"], params["dp_rank"])
    )
    return d


def _take(d, name, sender, tid):
    head, rank = sender
    seq = SimpleNamespace(id=name, prompt_token_ids=[1, 2, 3], block_table=[0])
    seq.num_cached_tokens = 0
    seq.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": engine_id(head),
        "remote_pp_size": 2,
        "transfer_id": tid,
        "dp_rank": rank,
    }
    d.update_state_after_alloc(seq)


def test_one_transfer_id_of_two_senders_ends_each_on_its_own_notices(decode):
    first, second = decode.senders
    _take(decode, "a", first, 5)
    _take(decode, "b", second, 5)
    assert len(decode._listening) == 2, "the later one took the earlier one's place"

    def tell(sender, stage, at):
        head, rank = sender
        sock = decode._done_socks[head.replace("-pp0", f"-pp{stage}"), rank]
        sock.held.append(pickle.dumps((5, at)))

    # A stage of each sender is done: neither request has both of its own.
    tell(first, 0, 1.0)
    tell(second, 0, 2.0)
    decode._heard()
    assert not decode._due
    tell(second, 1, 3.0)
    decode._heard()
    assert decode._due == {"b": 3.0}
    assert decode.released == [(engine_id(second[0]), second[1])]
    tell(first, 1, 4.0)
    decode._heard()
    assert decode._due == {"b": 3.0, "a": 4.0} and not decode._listening
