# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A rank's memory readings off the run file, and the free device memory SGLang
reads before and after its model load, off the rank's device readings. It imports
no SGLang module."""

from compass.cost.artifacts.naming import RankCoords, Topology, member_name
from compass.cost.memory.readings import DeviceReadings, MemoryReadings

#: The run file's carried memory readings, as ATOM's run reads them.
READINGS = "memory_readings"


def rank_readings(
    run: dict, *, dp: int, tp: int, dp_rank: int, tp_rank: int
) -> MemoryReadings:
    """The rank's member of the run file's one entry, at DP `dp` and TP `tp`."""
    entries = run.get(READINGS) or []
    if len(entries) != 1:
        raise ValueError(
            f"the run file carries {len(entries)} {READINGS} entries; the "
            "SGLang runner sizes its KV pool from exactly one"
        )
    rank = RankCoords(Topology(dp=dp, pp=1, pcp=1, tp=tp), dp=dp_rank, tp=tp_rank)
    name = member_name("readings", rank, "json")
    return MemoryReadings.from_member(
        entries[0]["members"].get(name), f"{READINGS}[0] {name}"
    )


def free_bytes(readings: DeviceReadings) -> tuple[int, int]:
    """The free bytes before the load, the readings' total less ``non_torch``,
    and after it, less what the device holds once loaded too."""
    before = readings.total.total - readings.non_torch.total
    return before, before - readings.loaded
