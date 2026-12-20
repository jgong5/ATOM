# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The aiter JIT modules a real server built, or began to, while it served,
which run.json names as ``aiter_jit_builds`` and times as ``jit_compiles``, one
entry per compile with its artifact and its first and last file's mtime. The
fits and `validate.cost` cut the steps that overlap one, or refuse the record
(`step_labels.cut_refusal`); grading refuses a run that names one
(`step_labels.refusal`).

aiter builds a module the first time a process meets a kernel variant its
image did not prebuild, and keeps it for every later process of that aiter
tree; the step that meets it waits on the build, about a minute for
`mha_varlen_fwd`'s. Each module builds in its own directory under a
``build`` directory of a JIT root: its package's ``jit`` or ``AITER_JIT_DIR``,
``~/.aiter``, which holds ``jit`` when the package's is read-only, and
``AITER_ROOT_DIR``, ``~/.aiter`` unless set, where its templated modules
build. The roots are found from the installed aiter, which is not imported. A
module counts, named by its directory, when a path inside that directory was
written at or after serving began, so a build the server's stop cut short
counts too, and the modules a start builds, before ``/health`` answers, do
not. A module another server of the same aiter tree built meanwhile counts as
well, since this server may have waited on it.

So does each kernel compiled the same way: `compile_hsaco`'s, in
``build/<gfx arch>``, FlyDSL's, in its own directory under
``FLYDSL_RUNTIME_CACHE_DIR``, the package's ``jit/flydsl_cache`` unless set,
and Triton's and Inductor's, in their cache directories; each named by its
file, FlyDSL's by its directory. ATOM's compile cache, ``~/.cache/atom``, is
left out: each start derives a directory of its own there, points Triton and
Inductor into it, and the stop removes it, so every process pays its compiles.
Under ``COMPASS_KEEP_COMPILED=1`` a start reuses a kept directory there
(`compass.run.kept_cache_dir`), still left out: what it holds is what every
process paid before; a record's listing of compile-cache writes (the kit's)
places a new write in its windows for the stall gate.

    python -m atom.compass.drive.aiter_jit RUN_JSON WALL_NS MONOTONIC_NS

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
