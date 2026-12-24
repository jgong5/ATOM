# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The runner builds a run file's op graphs into the backend their own
constructor gives."""

from test_backend_step_linear import view
from test_op_graph import BENT, g
from test_registry import same
from test_run_step_grid import deployment
from test_work import SPEC

from compass.engines.atom import run as compass_run
from compass.pricing.op.op_graph import OpGraphBackend


def test_the_runner_s_op_graph(monkeypatch, tmp_path):
    def graphs(phase, *shape):
        return {"seq": [g(2, 64, 64)]} if phase == "decode" else None

    r = deployment(tmp_path)
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *a, **k: graphs)
    monkeypatch.setattr(compass_run, "_price_list", lambda *a: BENT)
    run = {"store": str(tmp_path / "store"), "price_list": "bent"}

    built = compass_run.op_graph(run, r.config, SPEC)

    base = OpGraphBackend(SPEC, graphs, kv="bf16", price_list=BENT)
    same(built, base, [view((1, 2000, True), (1, 2000, True), rung=2)])
