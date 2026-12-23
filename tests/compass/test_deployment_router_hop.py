# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The hop into LP ``router`` that `runfile.deployment` writes. With no host
laws, as a run priced by the step roofline alone has, ``router_s`` is the floor
and ``router_in_s`` half of it, each path through the router keeping the whole
lookahead it has when the router is no LP; a run file stating ``router_s``
keeps ``router_in_s`` at the ``ipc_s`` hop.

Each run file is read back through `topology.channel_table`, as the traffic LP
reads it.
"""

import argparse
import json

import platforms
import pytest
from test_memory_readings import DOCUMENT
from test_run_hops import model

from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.drive import runfile

FLOOR = topology.HOP_FLOOR_S
#: Deployments whose router runs as LP ``router``: their prefill and decode
#: instance counts and the router's arguments.
SHAPES = {
    "2P1D": (2, 1, []),
    "1P2D": (1, 2, []),
    "1P1D-dp-aware": (1, 1, ["--dp-aware"]),
}
#: Each path's whole lookahead through the router with every hop the floor:
#: the request's admission and the stream each plus the router's forward, the
#: relay the forward alone.
PATHS = {"http": 2 * FLOOR, "stream": 2 * FLOOR, "answer": 2 * FLOOR, "relay": FLOOR}


def deployed(tmp_path, prefill, decode, router, *flags):
    """`runfile.deployment`'s run file of `prefill` and `decode` instances on
    one node behind a router started with `router`, priced by the step
    roofline alone, with `flags`."""
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    store = tmp_path / "store"
    common = [*platforms.flags(store, DOCUMENT, tmp_path), "--store", str(store)]
    args = parser.parse_args([*common, "--step-roofline", *flags])
    instances = {
        side: [(f"{side}{k}", None) for k in range(count)]
        for side, count in (("prefill", prefill), ("decode", decode))
    }
    sides = model(tmp_path), model(tmp_path)
    return runfile.deployment(args, *sides, "intra_node", instances, router)


@pytest.mark.parametrize("shape", SHAPES)
def test_with_no_host_laws_the_router_lp_takes_half_the_floor_in(tmp_path, shape):
    run = deployed(tmp_path, *SHAPES[shape])

    assert run["router_s"] is None
    assert run["router_in_s"] == FLOOR / 2
    table = compass_run.channel_table(run)
    assert compass_run.ROUTER in table.registry.ids()
    into = table.channels_into(compass_run.ROUTER)
    assert {c.lookahead_s for c in into} == {FLOOR / 2}
    for c in table.channels_from(compass_run.ROUTER):
        assert FLOOR / 2 + c.lookahead_s == PATHS[c.name.rsplit(":", 1)[1]]


@pytest.mark.parametrize(
    "hops",
    [{"router_s": 1.5e-3}, {"router_s": 1.5e-3, "ipc_s": 1e-4}],
    ids=["router-alone", "router-and-ipc"],
)
def test_a_stated_router_hop_keeps_router_in_s_at_the_ipc_hop(tmp_path, hops):
    law = tmp_path / "law.json"
    law.write_text(json.dumps({"host": {"key": {}, "laws": {}, "hops": hops}}))

    run = deployed(tmp_path, *SHAPES["2P1D"], "--host-laws", str(law))

    assert run["router_s"] == hops["router_s"]
    assert run["router_in_s"] == hops.get("ipc_s", FLOOR)
    assert run["router_in_s"] == compass_run.hop(run, "ipc_s")
    assert compass_run.ROUTER in compass_run.channel_table(run).registry.ids()
