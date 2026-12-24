# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Triton's AMD driver reads as active under a run by the time vLLM's ROCm
platform is imported, with Triton's own backends and a stub of vLLM."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from triton.backends import backends

from compass.core import runfile
from compass.engines.vllm import plugin

MACHINE = Path(__file__).parents[1] / "machines" / "mi355x-node1.json"


def test_tritons_amd_driver_is_active_as_vllm_imports_its_platform(
    tmp_path, monkeypatch
):
    machine = json.loads(MACHINE.read_text())
    (tmp_path / "run.json").write_text(json.dumps({"bound_s": 1.0, "machine": machine}))
    monkeypatch.setenv(runfile.ENV, str(tmp_path / "run.json"))
    amd, nvidia = (backends[name].driver for name in ("amd", "nvidia"))
    # As with no device, on any host; the undo restores the driver's own.
    monkeypatch.setattr(amd, "is_active", staticmethod(lambda: False))
    nvidia_is_active = nvidia.is_active

    rocm = ModuleType("vllm.platforms.rocm")
    rocm._GCN_ARCH, rocm.RocmPlatform = "gfx950", type("RocmPlatform", (), {})
    active_at_import = []

    def import_submodule(name):
        if name != "rocm":
            raise AttributeError(name)
        active_at_import.append(amd.is_active())
        return rocm

    platforms = ModuleType("vllm.platforms")
    platforms.interface = SimpleNamespace()
    platforms.__getattr__ = import_submodule
    for module in (ModuleType("vllm"), platforms, rocm):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    # Past the cache, which would keep the stub's platform.
    platform = plugin._platform.__wrapped__()

    assert issubclass(platform, rocm.RocmPlatform)
    assert active_at_import == [True]
    assert nvidia.is_active is nvidia_is_active
