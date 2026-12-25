# SPDX-License-Identifier: MIT
"""The clock scan (`compass.tools.clock_scan`) with ATOM's lists
(`compass.engines.atom.clock_modules`), and the roots of ATOM's core it scans.
"""

import os

from compass.engines.atom.clock_modules import (  # noqa: F401  (re-exported for the set-iteration pass)
    _REPLACED_RUNNER,
    _REPLACED_TRANSFER,
    ALLOW_FILES,
    ALLOW_SITES,
    CLOCK_MODULES,
)
from compass.tools.clock_scan import (  # noqa: F401  (re-exported for the set-iteration pass)
    ClockScan,
    _names,
    scope_at,
    scopes,
    unkept,
)

#: Packages under `atom/` a simulated run never executes, or that keep their
#: own gate: `compass` its own, `mesh` is Rust, `benchmarks` and `examples` are
#: scripts, and `diffusion` and `plugin` are never run by a simulation.
NOT_CORE = ("compass", "mesh", "benchmarks", "examples", "diffusion", "plugin")

_ATOM = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "atom"
)

#: ATOM's core: every module and package under `atom/` outside `NOT_CORE`, read
#: off the tree so a new package is gated the day it lands, and the event loop
#: ATOM's frontend runs on in a simulated run, the authority that records the
#: run, the LP runtime, and the shims the clock hooks bind. Paths are relative to
#: the repository root; the clock-source and set-iteration gates both scan these.
CORE_ROOTS = (
    *(
        f"atom/{name}"
        for name in sorted(os.listdir(_ATOM))
        if name not in NOT_CORE + ("__pycache__",)
        and (name.endswith(".py") or os.path.isdir(os.path.join(_ATOM, name)))
    ),
    "compass/core/datetime_shim.py",
    "compass/core/loop.py",
    "compass/core/recording.py",
    "compass/core/runtime.py",
    "compass/core/time_shim.py",
)


class ClockSourceLint(ClockScan):
    """The clock scan over ATOM, with ATOM's clock modules and allow-lists."""

    def __init__(self, allow_list=ALLOW_FILES, sites=ALLOW_SITES) -> None:
        super().__init__(CLOCK_MODULES, allow_list=allow_list, sites=sites)
