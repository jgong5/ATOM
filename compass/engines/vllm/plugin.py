# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's entry points into Compass, named in ``compass/pyproject.toml``.

`general`, a ``vllm.general_plugins`` entry, installs the clock hooks; vLLM
calls it in every process it starts. `platform`, a ``vllm.platform_plugins``
entry, names `Platform`, vLLM's ROCm platform answering the run's device from
its machine spec, so a simulated run needs no driver. Without a run file
(`compass.core.runfile.ENV`) both return at once and vLLM runs as it would.
"""

import functools
from unittest import mock

from compass.core import hooks, runfile
from compass.engines.vllm.clock_modules import CLOCK_MODULES


def general() -> None:
    hooks.install(CLOCK_MODULES)


def platform() -> str | None:
    return f"{__name__}.Platform" if runfile.spec() is not None else None


@functools.cache
def _platform() -> type:
    import torch

    from compass.cost.spec.machine import MachineSpec

    machine = MachineSpec.from_mapping(runfile.spec()["machine"])
    vendor, arch = machine.value("device.vendor"), machine.value("device.arch")
    if vendor != "amd":
        raise ValueError(
            f"the run's device is {vendor}'s; the vLLM adapter simulates vLLM's "
            "ROCm platform, an amd device"
        )
    # vLLM reads the arch once, as it imports its ROCm platform: from amdsmi,
    # else from torch, which takes a driver.
    props = mock.Mock(gcnArchName=arch)
    with mock.patch.object(torch.cuda, "get_device_properties", return_value=props):
        from vllm.platforms import rocm
    if rocm._GCN_ARCH != arch:
        raise ValueError(
            f"vLLM's ROCm platform read arch {rocm._GCN_ARCH} from this host, and "
            f"the run's device is {arch}; simulate where no driver answers"
        )
    # vLLM names a device as its own table does: "AMD_Instinct_MI308X".
    name = machine.value("device.product_name").replace(" ", "_")
    memory = int(machine.value("device.memory.capacity_bytes"))
    count = machine.value("device.count_per_node")

    class Platform(rocm.RocmPlatform):
        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return name

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return memory

        @classmethod
        def device_count(cls) -> int:
            return count

    return Platform


def __getattr__(name: str):
    # vLLM resolves `Platform` by name; it imports vLLM, so it is built on
    # first read, not at entry-point load.
    if name != "Platform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _platform()
