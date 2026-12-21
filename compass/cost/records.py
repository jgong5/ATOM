# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Rules over a recorded run's HTTP intake stamps that the host fits and the
replay share."""

import bisect
from collections.abc import Sequence


def app_call(apps: Sequence[int], read_ns: int) -> int | None:
    """The app call of the request whose body's first read starts at
    `read_ns`, among the sorted app-call starts `apps` of an `INTAKE_RECORD`,
    in ns: the last at or before it, since a simulated frontend's LP clock,
    charged nothing between them, stamps both at one instant; None where none
    is. Any other app call, such as a health probe's, reads no body."""
    k = bisect.bisect_right(apps, read_ns)
    return int(apps[k - 1]) if k else None
