# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The free device memory SGLang reads before and after its model load, off a
rank's device readings. It imports no SGLang module."""

from compass.cost.memory.readings import DeviceReadings


def free_bytes(readings: DeviceReadings) -> tuple[int, int]:
    """The free bytes before the load, the readings' total less ``non_torch``,
    and after it, less what the device holds once loaded too."""
    before = readings.total.total - readings.non_torch.total
    return before, before - readings.loaded
