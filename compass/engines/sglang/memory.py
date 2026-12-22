# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The free device memory SGLang reads before and after its model load, off a
rank's device readings. It imports no SGLang module."""

from compass.cost.memory.readings import DeviceReadings

#: The ``peak_torch`` terms a device holds once the model has loaded: the
#: weights and buffers, and the residue the allocator retains from the load.
LOADED = ("weights", "buffers", "load residue")


def free_bytes(readings: DeviceReadings) -> tuple[int, int]:
    """The free bytes before the load, the readings' total less ``non_torch``,
    and after it, less the ``LOADED`` terms too."""
    before = readings.total.total - readings.non_torch.total
    held = {t.name: t.nbytes for t in readings.peak_torch.terms}
    return before, before - sum(held[name] for name in LOADED)
