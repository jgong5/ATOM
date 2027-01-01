# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
from types import SimpleNamespace

import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    ModelRunner = load("atom.model_engine.model_runner").ModelRunner


def test_weight_sums_name_the_changed_weight():
    good = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.BatchNorm1d(64))
    bad = copy.deepcopy(good)
    with torch.no_grad():
        bad[0].weight[3, 5:7] = float("nan")
    draft = SimpleNamespace(model=torch.nn.Linear(4, 4))
    a, b = (
        ModelRunner.weight_sums(SimpleNamespace(model=m, drafter=draft))
        for m in (good, bad)
    )
    assert "draft.weight" in a and "model.1.running_mean" in a
    assert [k for k in a if a[k] != b[k]] == ["model.0.weight"]
    assert (a["model.0.weight"][1], b["model.0.weight"][1]) == (0, 2)
