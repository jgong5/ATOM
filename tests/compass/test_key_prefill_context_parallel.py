# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Above one prefill context-parallel rank a MoE holds its experts split over
the PCP group too, whole with ``ATOM_PCP_MOE_MERGE`` off, so `structure`
states the PCP width, and its engine config the width and the switch where
off, the switch in its environment: a lookup misses a graph traced at another
of either, naming the switch, and finds one traced at its own, under an engine
file's environment as under this process's.

No device: aiter's arch probe answers a declared arch.
"""

import pathlib

import pytest
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_key_index_cache_dtype import served

from compass.cost.artifacts import ArtifactStore
from compass.engines.atom import run as compass_run
from compass.engines.atom.capture.forward import _engine, missed, structure
from compass.engines.atom.run import traced_source
from compass.engines.atom.run.step_grid import differ, keyed
from compass.pricing.op import capture
from compass.pricing.op.capture.graph import Traced
from compass.pricing.op.ir import Graph, Op

V3 = pathlib.Path(__file__).with_name("deepseek_v3_config.json")
ARCH = "gfx950"
SHAPE = "decode B=4"
#: ATOM's switch that splits a MoE's experts over the PCP group too.
MERGE = "ATOM_PCP_MOE_MERGE"


@pytest.fixture(autouse=True)
def merged(monkeypatch):
    """ATOM's default: a MoE splits its experts over the PCP group too."""
    monkeypatch.delenv(MERGE, raising=False)


def decode(tmp_path, monkeypatch, *args, env=None):
    """A V3 ``-tp 1`` server's decode structure, under ATOM's arguments `args`,
    its environment `env` where given, as an engine file states one."""
    config = served(tmp_path, monkeypatch, ARCH, V3, "-tp", "1", *args)
    return structure(config, "decode", True, ARCH, env=env)


def engines(*structures) -> list[str]:
    """Each field in which the engine configs of two `structures` differ."""
    there, here = (_engine(at)[1] for at in structures)
    return differ(there, here, "the graph")


def published(tmp_path, at):
    """A store holding one fused-MoE decode B=4 graph at structure `at`."""
    store = ArtifactStore(tmp_path / "store")
    graph = Graph(Traced(at, SHAPE), Op("aiter.fused_moe", "opaque_leaf", (), ()))
    model = compass_run._file_digest(str(tmp_path / V3.stem), "config.json")
    capture.publish(
        store, graph, model, {"arch": ARCH}, 1, [], "trace ops", traced_source()
    )
    return store


def test_a_tp_1_lookup_misses_a_graph_traced_at_pcp_2_and_a_pcp_2_one_finds_it(
    tmp_path, monkeypatch
):
    traced = decode(tmp_path, monkeypatch, "-pcp", "2")
    store = published(tmp_path, traced)
    read = decode(tmp_path, monkeypatch)

    assert capture.lookup(store, read, SHAPE, traced_source()) is None
    assert capture.lookup(store, traced, SHAPE, traced_source()) is not None
    assert engines(traced, read) == [
        "prefill_context_parallel_size 2 in the graph and None here"
    ]
    assert _engine(traced)[2].replace(" pcp=2", "") == _engine(read)[2]


def test_a_default_pcp_2_lookup_misses_a_graph_traced_with_the_merge_off(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(MERGE, "0")
    traced = decode(tmp_path, monkeypatch, "-pcp", "2")
    store = published(tmp_path, traced)
    monkeypatch.delenv(MERGE)
    read = decode(tmp_path, monkeypatch, "-pcp", "2")

    assert capture.lookup(store, read, SHAPE, traced_source()) is None
    assert capture.lookup(store, traced, SHAPE, traced_source()) is not None
    named = "env ATOM_PCP_MOE_MERGE '0' in the graph and None here"
    assert engines(traced, read) == [named]
    assert named in missed(store, capture.graph_key(read, SHAPE, traced_source()))


def test_a_lookup_under_a_merge_off_engine_file_finds_its_graph_from_any_process(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(MERGE, "0")
    traced = decode(tmp_path, monkeypatch, "-pcp", "2")
    server = served(tmp_path, monkeypatch, ARCH, V3, "-tp", "1", "-pcp", "2")
    stated = keyed(server)["env"]
    store = published(tmp_path, traced)
    monkeypatch.delenv(MERGE)

    read = decode(tmp_path, monkeypatch, "-pcp", "2", env=stated)

    assert stated[MERGE] == "0"
    assert read == traced
    assert capture.lookup(store, read, SHAPE, traced_source()) is not None
