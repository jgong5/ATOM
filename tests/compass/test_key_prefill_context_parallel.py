# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Above one prefill context-parallel rank a MoE holds its experts split over
the PCP group too, so `structure` states the PCP width: a ``-tp 1`` run's
lookup misses a graph traced at ``-pcp 2``, which a ``-pcp 2`` run finds.

No device: aiter's arch probe answers a declared arch.
"""

import pathlib

from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_key_index_cache_dtype import served

from atom.compass import capture
from atom.compass import run as compass_run
from atom.compass.artifacts import ArtifactStore
from atom.compass.capture.forward import structure
from atom.compass.capture.graph import Traced
from atom.compass.ir import Graph, Op

V3 = pathlib.Path(__file__).with_name("deepseek_v3_config.json")
ARCH = "gfx950"
SHAPE = "decode B=4"


def test_a_tp_1_lookup_misses_a_graph_traced_at_pcp_2_and_a_pcp_2_one_finds_it(
    tmp_path, monkeypatch
):
    plain, split = (
        served(tmp_path, monkeypatch, ARCH, V3, "-tp", "1", *pcp)
        for pcp in ((), ("-pcp", "2"))
    )
    traced = structure(split, "decode", True, ARCH)
    store = ArtifactStore(tmp_path / "store")
    graph = Graph(Traced(traced, SHAPE), Op("aiter.fused_moe", "opaque_leaf", (), ()))
    model = compass_run._file_digest(split.model, "config.json")
    capture.publish(store, graph, model, {"arch": ARCH}, 1, [], "trace ops")
    read = structure(plain, "decode", True, ARCH)

    assert capture.lookup(store, read, SHAPE) is None
    assert capture.lookup(store, traced, SHAPE) is not None
    assert traced.replace(" pcp=2", "") == read
