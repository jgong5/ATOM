# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""LP ``fabric`` and an engine rank's `FabricClient` over a real ROUTER and
DEALER, the test standing for the clock authority of both."""

import contextlib
import math
import multiprocessing
import threading

import pytest
import zmq

from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.engines.atom.kv import fabric
from tests.compass.test_fabric import (
    C2R2,
    CAL,
    LATENCY,
    LINK,
    PARAMS,
    run_file,
    store_model,
    table_for,
    top,
)

HOP = 0.000106  # `table_for`'s kv_write_req_s, each way
BYTES = 100e6


@contextlib.contextmanager
def _run(tmp_path, table, state, engine):
    """LP ``fabric`` serving `state` and `engine`'s client, both in the run: the
    authority's end of each one's connection, the engine's runtime, the client."""
    ctx = zmq.Context.instance()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    (tmp_path / fabric.ENDPOINT_FILE).write_text(f"tcp://127.0.0.1:{port}")
    fabric_ca, fabric_conn = multiprocessing.Pipe()
    engine_ca, engine_conn = multiprocessing.Pipe()

    def serve():
        rt = LPRuntime(LpId("fabric"), table, fabric_conn)
        rt.start_run()
        fabric.FabricLP.make(rt, router, state).serve()

    lp = threading.Thread(target=serve, daemon=True)
    lp.start()
    rt = LPRuntime(LpId(engine), table, engine_conn)
    rt.start_run()
    client = fabric.FabricClient(rt, tmp_path, f"{engine}->fabric:kv#dp0")
    try:
        yield fabric_ca, engine_ca, rt, client
        fabric_ca.send((math.inf, {}))
        lp.join(30)
        assert not lp.is_alive()
    finally:
        client.close()
        router.close(linger=0)


def _next(conn):
    """The time and the send log of an LP's next next-event request."""
    assert conn.poll(30), "the LP asked nothing"
    kind, t, log, *_ = conn.recv()
    assert kind == "NER"
    return t, log


def test_a_posted_write_is_answered_at_its_stamped_arrival(tmp_path):
    post, back = "engine-D->fabric:kv#dp0", "fabric->engine-D:kv#dp0"
    table = table_for()
    fabric.add_fabric(table, fabric.check_entry(run_file(CAL, True, False)), 2, 4, HOP)
    state = fabric.Fabric(fabric.Model(top(CAL), PARAMS, LINK), answer_writes=True)
    write = ("k", "engine-P", 0, "engine-D", 2, [(None, BYTES)], LATENCY, 0.0)
    with _run(tmp_path, table, state, "engine-D") as (fabric_ca, engine_ca, rt, client):
        client.send(("writes", [write]))
        assert client.take() == []

        rt.ask_next_event(math.inf)
        assert _next(engine_ca) == (math.inf, [(post, 0, HOP)])
        assert _next(fabric_ca) == (math.inf, [])
        fabric_ca.send((HOP, {post: [(0, HOP)]}))
        now, (t, log) = HOP, _next(fabric_ca)
        while not log:  # the fluid model's own events
            assert t < math.inf, "the LP never answered"
            now = t
            fabric_ca.send((now, {}))
            t, log = _next(fabric_ca)
        [(ch, seq, arrival)] = log
        assert (ch, seq) == (back, 0)

        engine_ca.send((arrival, {back: [(seq, arrival)]}))
        assert rt.take_grant() == arrival
        [(at, (key, done))] = client.take()
        assert (at, key) == (arrival, "k")
        assert done == pytest.approx(HOP + LATENCY + BYTES / LINK, rel=1e-12)
        # The notify leaves at the write's end, or at the grant that found it ended.
        assert at == max(done + HOP, now + HOP)
        assert client.take() == []


def test_an_egress_post_is_taken_on_a_channel_with_no_answer(tmp_path):
    """The Store owner model on and the NIC model off: decode posts its own
    writes' bytes, and the table declares nothing back."""
    post = "engine-D0->fabric:kv#dp0"
    table = table_for(2, 2)
    fabric.add_fabric(table, fabric.check_entry(run_file(C2R2, False, True)), 2, 4, HOP)
    state = fabric.Fabric(store_model(C2R2), answer_writes=False)
    egress = ("e", "engine-P0", 0, "engine-D0", 2, 0.0, 0.1, BYTES)
    with _run(tmp_path, table, state, "engine-D0") as (fabric_ca, _, _, client):
        client.send(("egress", [egress]))
        _next(fabric_ca)
        fabric_ca.send((HOP, {post: [(0, HOP)]}))
        _next(fabric_ca)
        assert state.counts["egress_posts"] == 1
