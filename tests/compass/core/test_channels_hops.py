# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A hop's floor and the refusal of a hop under twice the path slack have one
home, the core's channels module, which every adapter's topology and the
router queue read."""

import pytest

from compass.core.clock import LpId, channels
from compass.core.clock.authority import PATH_SLACK_S
from compass.core.clock.registry import LpRegistry
from compass.engines.atom import topology as atom_topology
from compass.engines.sglang import topology as sglang_topology
from compass.engines.vllm import topology as vllm_topology
from compass.tools.drive import router_queue

HTTP = "traffic->frontend:http"


def test_a_hop_is_the_run_files_value_or_the_floor():
    run = {"ipc_s": 0.5, "stream_s": None}
    assert channels.hop(run, "ipc_s") == 0.5
    assert channels.hop(run, "stream_s") == channels.HOP_FLOOR_S
    assert channels.hop(run, "admission_s") == channels.HOP_FLOOR_S


@pytest.mark.parametrize(
    "lookahead_s, refused", [(2 * PATH_SLACK_S, False), (1.5 * PATH_SLACK_S, True)]
)
def test_a_table_refuses_a_hop_under_twice_the_path_slack(lookahead_s, refused):
    registry = LpRegistry()
    for lp in ("traffic", "frontend"):
        registry.register(LpId(lp))
    table = channels.ChannelTable(registry)
    table.declare(HTTP, LpId("traffic"), LpId("frontend"), lookahead_s, "inline")
    if refused:
        with pytest.raises(ValueError, match="PATH_SLACK_S"):
            channels.check_hops(table)
    else:
        channels.check_hops(table)


@pytest.mark.parametrize("adapter", [atom_topology, sglang_topology, vllm_topology])
def test_every_adapter_reads_the_cores_floor(adapter, monkeypatch):
    monkeypatch.setattr(channels, "HOP_FLOOR_S", 0.25)
    assert adapter.channel_table({}).lookahead(HTTP) == 0.25


def test_the_router_queue_floors_router_s_at_the_cores_floor(monkeypatch):
    monkeypatch.setattr(channels, "HOP_FLOOR_S", 0.25)
    run = {"router_s": None, "router_in_s": 9e-6}
    entry = router_queue.build_entry(run, {"COMPASS_ROUTER_QUEUE": "1"})
    assert entry["router_s"] == 0.25
