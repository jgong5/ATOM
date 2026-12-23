# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The aiter JIT modules a real server built, or began to, while it served,
which run.json names as ``aiter_jit_builds`` and times as ``jit_compiles``, one
entry per compile with its artifact and its first and last file's mtime. The
fits and `validate.cost` cut the steps that overlap one, or refuse the record
(`step_labels.cut_refusal`); grading refuses a run that names one
(`step_labels.refusal`). What counts as a build is
`compass.pricing.step.step_labels.builds_since`'s, under the cache roots
`compass.cost.node._roots` finds.

    python -m compass.tools.drive.aiter_jit RUN_JSON WALL_NS MONOTONIC_NS

adds the entries to RUN_JSON for the paths written at or after WALL_NS, and with
them ``clock_ns``, the pair: WALL_NS and MONOTONIC_NS are the host's wall clock
and monotonic nanoseconds read together when the server first answered, as
`cctraces_sim.sh` reads them for a real cell.
"""

import json
import sys
from pathlib import Path

from compass.core.recording import write_whole
from compass.pricing.step.step_labels import (  # noqa: F401
    BUILDS,
    CLOCK,
    COMPILES,
    builds_since,
    cut_refusal,
    refusal,
)


def main(argv=None) -> None:
    run_json, *clock = sys.argv[1:] if argv is None else argv
    wall, monotonic = map(int, clock)
    builds = builds_since(wall)
    if builds:  # the clocks that place its compiles among its steps
        builds[CLOCK] = [wall, monotonic]
    run = json.loads(Path(run_json).read_text()) | builds
    write_whole(Path(run_json), json.dumps(run))


if __name__ == "__main__":
    main()
