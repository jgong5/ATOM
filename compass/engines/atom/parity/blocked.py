# SPDX-License-Identifier: MIT
"""The launch thread's wall time inside HIP's blocking calls, from `blocked.cpp`.

    python -m compass.tools.parity.blocked DIR

builds the tool, a rocprofiler-sdk tool library, into DIR and prints its path.
A server started with ``ROCP_TOOL_LIBRARIES`` naming it loads it into each
process that initializes HIP, and the tool sums, per thread and per call, the
wall time inside stream, event and device synchronizes, synchronous copies and
frees. A recording real runner reads its own thread's sums (`loaded`) at its
launch's and token copy wait's stamps, so a step's line states what the launch
spent blocked (`parity.StepRecording`).
"""

from compass.cost.node import Blocked, loaded  # noqa: F401  (read from here)
