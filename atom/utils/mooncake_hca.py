# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which HCAs a Mooncake TransferEngine registers on, and its transport.

Shared by every Mooncake user in ATOM: the KV connector
(``kv_transfer/disaggregation/mooncake``) and the image embedding transfer
(``atom/ec_transfer/mooncake.py``).
"""

from __future__ import annotations

import json
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from atom.process_env import scoped_env
from atom.utils.pci_topology import rail_rdma_device

IB_SYSFS_ROOT = Path("/sys/class/infiniband")


def ib_device_exists(device_name: str) -> bool:
    return (IB_SYSFS_ROOT / device_name).exists()


def auto_select_ib_device(gpu_bdf: str) -> str:
    """The ACTIVE HCA behind the GPU's PCIe switch (HIP's order is not PCI order)."""
    try:
        return rail_rdma_device(gpu_bdf)
    except ValueError as exc:
        raise ValueError(f"{exc}; set ib_device or ATOM_MOONCAKE_IB_DEVICE") from None


def numbered_ib_device(index: int) -> str:
    # Older environments expose HCAs as rdmaN. Spur MI350 fabric exposes them
    # as ionic_N, so try ionic_N only when rdmaN is not present.
    rdma_device = f"rdma{index}"
    if ib_device_exists(rdma_device):
        return rdma_device
    ionic_device = f"ionic_{index}"
    if ib_device_exists(ionic_device):
        return ionic_device
    return rdma_device


def parse_ib_devices(configured_devices: str) -> list[str]:
    """Normalize a comma-separated Mooncake RDMA device filter."""
    return list(
        dict.fromkeys(
            device.strip() for device in configured_devices.split(",") if device.strip()
        )
    )


def select_ib_devices(
    protocol: str,
    configured_devices: str,
    gpu_bdf: str | None,
    *,
    enable_alternate_hca: bool = False,
    hca_count: int = 8,
) -> list[str]:
    """Resolve the HCAs on which Mooncake registers this rank's GPU memory."""
    if protocol.strip().lower() == "tcp":
        return []
    if configured_devices:
        return parse_ib_devices(configured_devices)
    if gpu_bdf is None:
        raise ValueError("the GPU's PCI address is required for RDMA device selection")

    primary = auto_select_ib_device(gpu_bdf)
    devices = [primary]
    if enable_alternate_hca:
        if hca_count <= 0:
            raise ValueError("ib_hca_count must be a positive integer")
        for idx in range(hca_count):
            device = numbered_ib_device(idx)
            if device not in devices and ib_device_exists(device):
                devices.append(device)
    return devices


def ib_device_filter(
    protocol: str,
    configured_devices: str,
    gpu_bdf: str | None,
    *,
    enable_alternate_hca: bool = False,
    hca_count: int = 8,
) -> str:
    """``select_ib_devices`` as the comma-separated filter
    ``TransferEngine.initialize`` takes.

    Mooncake's TCP transport requires an empty device list. Passing a usable
    HCA alongside ``protocol=tcp`` allows the transfer engine to activate RDMA
    as an alternate path, which violates the caller's explicit transport
    choice. RDMA-family transports retain the existing configured/automatic
    device selection.
    """
    return ",".join(
        select_ib_devices(
            protocol,
            configured_devices,
            gpu_bdf,
            enable_alternate_hca=enable_alternate_hca,
            hca_count=hca_count,
        )
    )


def transfer_engine_env(protocol: str) -> AbstractContextManager:
    """Around the construction and ``initialize`` of one TransferEngine: make
    it honor ATOM's explicit transport selection.

    Legacy TransferEngine builds auto-discover installed HCAs independently
    of the device filter. ``MC_FORCE_TCP`` is Mooncake's supported override
    for preventing that implicit RDMA transport from being installed; Mooncake
    reads it while the engine initializes (``TransferEngineImpl::init``, and
    the TENT config it builds there). Scoped to the engine configured for
    TCP, so every engine follows its own configured transport: a Mooncake
    store or rail engine the same process initializes later is not forced to
    TCP by an earlier TCP engine (it was while this variable stayed set).
    """
    if protocol.strip().lower() == "tcp":
        return scoped_env(MC_FORCE_TCP="true")
    return nullcontext()


def topology_hcas(topology: str | dict) -> set[str]:
    """Every HCA in a Mooncake engine's local topology
    (``TransferEngine.get_local_topology``: JSON mapping each CPU or GPU
    location to its preferred and its other HCAs)."""
    if isinstance(topology, str):
        topology = json.loads(topology) if topology.strip() else {}
    return {hca for lists in topology.values() for hcas in lists for hca in hcas}


def refuse_rdma_without_hcas(engine: Any, protocol: str, ib_device: str) -> None:
    """Refuse an engine initialized for RDMA that opened no HCA.

    Mooncake's ``initialize`` still returns 0 then, and its intra-node HIP
    transport serves the transfers: its copies into a GPU wait until that GPU
    idles, so a P/D decode received one request only once the request it ran
    had finished (#4778). It is what a container whose libibverbs provider
    cannot open the host's HCAs gets (``ibv_devices`` lists none). An engine
    whose topology is not Mooncake's JSON (an older build, a test double) is
    let through.
    """
    if protocol.strip().lower() != "rdma":
        return
    get_topology = getattr(engine, "get_local_topology", None)
    topology = get_topology() if callable(get_topology) else None
    if not isinstance(topology, (str, dict)) or topology_hcas(topology):
        return
    raise RuntimeError(
        f"Mooncake opened no RDMA device for protocol=rdma (ib_device="
        f"{ib_device!r}), so it would move the data over its intra-node HIP "
        "copies, which wait until the destination GPU idles. libibverbs here "
        "opens no HCA (`ibv_devices` lists none): use a verbs provider that "
        "matches the host's driver (mount the host's), or set protocol tcp."
    )
