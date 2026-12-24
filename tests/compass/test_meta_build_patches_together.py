# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One simulated model build installs every model family's build patch.

`NonAllocatingRunner._build_and_load_model` makes Qwen3.8-Flash-Next's
stacked-expert loaders install nothing on a meta expert map, places its PLE
n-gram table as a start on the simulated device does for the build alone, and
leaves a DCP sparse MLA builder its runner builds next unwarmed, as GLM-5.3's
decode needs. Each family's own test calls its patch directly; this one builds
through the runner, so a build that drops any of them fails here. The modules
are stand-ins: the installer refuses a meta map as `torch.nonzero` does, and
the placement check reads `torch` as ATOM's does.
"""

import sys
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest
import torch
from test_runner_non_allocating import Runner

from compass.engines.atom.runner.overrides import PLE

QWEN = "atom.models.qwen4_exp"
MLA = "atom.model_ops.attentions.aiter_mla"


def _install_stacked_expert_loaders(experts):
    if experts.expert_map.is_meta:
        raise NotImplementedError("nonzero reads a meta expert map")
    return "installed"


def _host_table_available():
    return torch.empty(0).device.type == "cuda"


class Builder:
    def __init__(self, model_runner=None):
        if model_runner is not None:
            self.model_runner = model_runner

    def _warm_dcp_sparse_prefill_kv(self):
        raise RuntimeError("a device-free capture has no Triton driver")


class QwenOnMeta:
    """Builds as Qwen3.8's model does: its sparse MoE installs the stacked
    loaders on its expert map, and its PLE layer asks where the table goes."""

    seen: ClassVar[dict] = {}

    def __init__(self, config):
        qwen, ple = sys.modules[QWEN], sys.modules[PLE]
        experts = SimpleNamespace(expert_map=torch.empty(4, dtype=torch.int32))
        QwenOnMeta.seen = {
            "meta map": experts.expert_map.is_meta,
            "installed": qwen.install_stacked_expert_loaders(experts),
            "table on device": ple._host_table_available(),
        }


def test_one_build_installs_the_qwen_and_glm_patches_beside_each_other(
    monkeypatch,
):
    stand_ins = {
        QWEN: {"install_stacked_expert_loaders": _install_stacked_expert_loaders},
        PLE: {"_host_table_available": _host_table_available},
        MLA: {"AiterMLAMetadataBuilder": Builder},
    }
    for name, attrs in stand_ins.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    runner = Runner()

    runner._build_and_load_model(runner.config, QwenOnMeta, None)

    assert QwenOnMeta.seen == {
        "meta map": True,
        "installed": None,
        "table on device": True,
    }
    assert sys.modules[PLE]._host_table_available() is False
    host = SimpleNamespace(expert_map=torch.zeros(4, dtype=torch.int32))
    assert sys.modules[QWEN].install_stacked_expert_loaders(host) == "installed"
    assert Builder(runner)._warm_dcp_sparse_prefill_kv() is None
    with pytest.raises(RuntimeError, match="no Triton driver"):
        Builder()._warm_dcp_sparse_prefill_kv()
