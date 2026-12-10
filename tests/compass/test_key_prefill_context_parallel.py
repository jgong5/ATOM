# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Above one prefill context-parallel rank a MoE holds its experts split over
the PCP group too, whole with ``ATOM_PCP_MOE_MERGE`` off, so `structure`
states the PCP width and the switch where off: a lookup misses a graph traced
at another of either and finds one traced at its own; at PCP 1 the switch keys
nothing.

No device: aiter's arch probe answers a declared arch.
"""

import pathlib

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_key_index_cache_dtype import served

from atom.compass import capture
from atom.compass import run as compass_run
from atom.compass.artifacts import ArtifactStore
from atom.compass.capture.forward import MERGE, structure
from atom.compass.capture.graph import Traced
from atom.compass.ir import Graph, Op

V3 = pathlib.Path(__file__).with_name("deepseek_v3_config.json")
ARCH = "gfx950"
SHAPE = "decode B=4"


@pytest.fixture(autouse=True)
def merged(monkeypatch):
    """ATOM's default: a MoE splits its experts over the PCP group too."""
    monkeypatch.delenv(MERGE, raising=False)


def decode(tmp_path, monkeypatch, *args):
    """A V3 ``-tp 1`` server's decode structure, under ATOM's arguments `args`."""
    config = served(tmp_path, monkeypatch, ARCH, V3, "-tp", "1", *args)
    return structure(config, "decode", True, ARCH)


def published(tmp_path, at):
    """A store holding one fused-MoE decode B=4 graph at structure `at`."""
    store = ArtifactStore(tmp_path / "store")
    graph = Graph(Traced(at, SHAPE), Op("aiter.fused_moe", "opaque_leaf", (), ()))
    model = compass_run._file_digest(str(tmp_path / V3.stem), "config.json")
    capture.publish(store, graph, model, {"arch": ARCH}, 1, [], "trace ops")
    return store


def test_a_tp_1_lookup_misses_a_graph_traced_at_pcp_2_and_a_pcp_2_one_finds_it(
    tmp_path, monkeypatch
):
    traced = decode(tmp_path, monkeypatch, "-pcp", "2")
    store = published(tmp_path, traced)
    read = decode(tmp_path, monkeypatch)

    assert capture.lookup(store, read, SHAPE) is None
    assert capture.lookup(store, traced, SHAPE) is not None
    assert traced.replace(" pcp=2", "") == read


def test_a_default_pcp_2_lookup_misses_a_graph_traced_with_the_merge_off(
    tmp_path, monkeypatch
):
    plain = decode(tmp_path, monkeypatch)
    monkeypatch.setenv(MERGE, "0")
    traced = decode(tmp_path, monkeypatch, "-pcp", "2")
    plain_off = decode(tmp_path, monkeypatch)
    store = published(tmp_path, traced)
    monkeypatch.delenv(MERGE)
    read = decode(tmp_path, monkeypatch, "-pcp", "2")

    assert capture.lookup(store, read, SHAPE) is None
    assert capture.lookup(store, traced, SHAPE) is not None
    assert traced.replace(f" {MERGE}=0", "") == read
    assert plain_off == plain
