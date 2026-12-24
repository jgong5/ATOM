# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file `drive.runfile` builds for operator graphs, with the price list
its run's key names or without one, installed as `test_drive_runfile_measured`
installs a law.
"""

import hashlib
import json

import pytest
from test_drive_runfile import build, install
from test_drive_runfile_measured import (  # noqa: F401  the hub fixture
    HUB_ID,
    REPORT,
    hub,
    published,
)
from test_op_graph import FLAT
from test_run_step_grid import (
    PLATFORM,
    deployment,
)

from compass.cost.artifacts import (
    Kind,
    keyed_platform,
)
from compass.cost.records import source_root
from compass.engines.atom import run as compass_run
from compass.pricing.op.op_graph import OpGraphBackend


def price_list_key(tmp_path, **layout):
    """The `price_list` key fields of the suite's model, on its machine, from
    this ATOM source, at the deployment's layout less `layout`."""
    config = (tmp_path / "config.json").read_bytes()
    return {
        "model": "sha256:" + hashlib.sha256(config).hexdigest(),
        "dp": 1,
        "pp": 1,
        "pcp": 1,
        "tp": 1,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        **keyed_platform(Kind.PRICE_LIST, PLATFORM),
        "source_root": source_root(compass_run.atom_digest()),
        **layout,
    }


def test_op_graph_names_the_price_list_at_its_run_s_key_and_installs_it(
    monkeypatch, tmp_path
):
    r = deployment(tmp_path)
    key = price_list_key(tmp_path)
    entry = published(tmp_path, r, Kind.PRICE_LIST, key, FLAT.params)

    run = build(tmp_path, "--op-graph")
    install(tmp_path, monkeypatch, run, r)

    assert isinstance(r.compass_backend, OpGraphBackend)
    assert r.compass_backend.resolver.sources[0].params == FLAT.params
    assert run["op_graph"] is True and run["price_list"] == key
    assert run["backend"]["digest"] == entry.digest
    assert run["backend"]["provenance"]["inputs"] == REPORT["provenance"]


def test_op_graph_with_no_price_list_at_its_key_installs_analytically(
    monkeypatch, tmp_path
):
    r = deployment(tmp_path)
    other = price_list_key(tmp_path, source_root="tree-" + "b" * 40)
    published(tmp_path, r, Kind.PRICE_LIST, other, {})

    run = build(tmp_path, "--op-graph")
    install(tmp_path, monkeypatch, run, r)

    assert isinstance(r.compass_backend, OpGraphBackend)
    assert not r.compass_backend.resolver and "price_list" not in run
    stated = json.dumps({"op_graph": True}).encode()
    digest = "sha256:" + hashlib.sha256(stated).hexdigest()
    assert run["backend"] == {"digest": digest, "provenance": None}


@pytest.mark.parametrize("layout", [["-tp", "8"], ["-tp", "4", "-dp", "2"]])
def test_a_dp_attention_op_graph_names_the_price_list_at_the_layout_its_ranks_run(
    tmp_path, layout
):
    # `fit ops` publishes at the layout `CoreManager` runs, each TP rank a DP
    # rank of TP 1: eight DP ranks of TP 1 for either layout.
    r = deployment(tmp_path)
    key = price_list_key(tmp_path, dp=8, enable_dp_attention=True)
    entry = published(tmp_path, r, Kind.PRICE_LIST, key, FLAT.params)

    run = build(tmp_path, "--op-graph", atom=[*layout, "--enable-dp-attention"])

    assert run["price_list"] == key
    assert run["backend"]["digest"] == entry.digest


def test_op_graph_names_the_price_list_at_a_hub_model_s_fetched_config_json(
    hub, tmp_path  # noqa: F811
):
    r = deployment(tmp_path)
    key = price_list_key(tmp_path)
    published(tmp_path, r, Kind.PRICE_LIST, key, FLAT.params)

    run = build(tmp_path, "--op-graph", atom=["--model", HUB_ID])

    assert run["price_list"] == key
