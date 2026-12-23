# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A recorded real run's offload load-wait holds (ROCm/ATOM #3772), stamped.

ATOM's offload load wait (`atom.kv_transfer.offload.load_wait`, on by default
with a Mooncake Store tier, ``ATOM_OFFLOAD_LOAD_WAIT_HOLD``) holds a step ahead
of `schedule()` for the tier loads it started. The hold runs inside the next
forward's `E` (from the input pull to the forward's entry,
`compass.pricing.step.step_labels`), and a simulated run prices it on its own
clock (`compass.engines.atom.kv.load_wait.ClockedLoadWait`): an `E` host law fitted
with it inside would price it twice. So a recorded engine stamps each hold
and the labels take it out of `E`.

On a real recording outside a pipeline (`compass.engines.atom.run.engine`), `install`
wraps `OffloadLoadWait._wait_for_loads`: each hold is a line

    {"t_hold_ns": [start, end], "loads": n, "pending": m}

on the engine process's monotonic clock, the step record's, `n` the loads it
held for and `m` those still in flight at its end. The lines are kept in
memory and written to ``dp<rank>.holds.jsonl`` beside the record when the
engine leaves its loop (`write`, beside `clock.write_stamps`), so no file call
runs on the step loop; an engine that never installed ATOM's load wait writes
none. A step's holds are the lines between the line before's exit and its own
entry (`step_labels._read`, ``hold_ns``).
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path

#: The record's file beside ``dp<rank>.jsonl``.
SUFFIX = ".holds.jsonl"
#: Where this process writes its holds and the lines held so far; None while
#: not recording.
_held: tuple[Path, list] | None = None


def install(path) -> None:
    """Stamp this process's load-wait holds into `path` from now on."""
    from atom.kv_transfer.offload import load_wait

    global _held
    _held = (Path(path), [])
    wait = load_wait.OffloadLoadWait._wait_for_loads
    if getattr(wait, "compass_stamped", False):
        return

    @functools.wraps(wait)
    def stamped(self, loading, deadline):
        start = time.monotonic_ns()
        pending = wait(self, loading, deadline)
        if _held is not None:
            _held[1].append(
                {
                    "t_hold_ns": [start, time.monotonic_ns()],
                    "loads": len(loading),
                    "pending": pending,
                }
            )
        return pending

    stamped.compass_stamped = True
    load_wait.OffloadLoadWait._wait_for_loads = stamped


def write() -> None:
    """Write the holds so far, whole, where `install` named; nothing where it
    was not called, or where this process's engine never installed ATOM's
    load wait (no KV progress doorbell) and held nothing."""
    from atom.kv_transfer import progress_doorbell

    if _held is None:
        return
    path, lines = _held
    if not lines and not progress_doorbell.installed():
        return
    part = path.with_name(path.name + ".part")
    part.write_text("".join(json.dumps(line) + "\n" for line in lines))
    part.replace(path)
