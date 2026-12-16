# SPDX-License-Identifier: MIT
"""ROCm/ATOM#4375's cap on torch's caching allocator (its
`atom/utils/torch_reserved_cap.py`, formula and fallback), which Compass's
recording runners set once their graphs are captured (`parity.runner`): a long
record's cache otherwise grows to the device's end, where RCCL and ROCr scratch
find nothing left (jgong5/ATOM#3589). Drop it, and the runners' calls, once
#4375 reaches this branch."""

import logging
import os

logger = logging.getLogger("atom")

#: GiB the device keeps free beside the memory outside torch; unset or 0, no
#: cap. `compass record` states it in run.json's ``env``; no key takes it.
ENV = "COMPASS_RECORD_TORCH_CAP_HEADROOM_GIB"
GIB = 1 << 30


def headroom_gib() -> float:
    return float(os.environ.get(ENV, "0"))


def cap_fraction(
    total: int, free: int, reserved: int, headroom: int, room: int = 0
) -> float | None:
    """The allocator fraction that leaves `headroom` bytes free beside the memory
    outside torch now (``total - free - reserved``), or None when the cap would
    not leave torch `room` bytes (the profiled activation peak) above what it has
    reserved already, or when no peak was profiled (`room` 0)."""
    outside = max(total - free - reserved, 0)
    cap = total - outside - headroom
    if room <= 0 or cap < reserved + room:
        return None
    return cap / total


def apply(room: int) -> float | None:
    """Cap the current device for `ENV`'s headroom, leaving torch `room` bytes
    to grow by, and return the fraction; where no cap fits, None, with fraction
    1.0 (a capture run again keeps no earlier cap) and a warning. No headroom
    sets nothing."""
    if (headroom := headroom_gib()) <= 0:
        return None
    import torch

    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    fraction = cap_fraction(total, free, reserved, int(headroom * GIB), room)
    torch.cuda.set_per_process_memory_fraction(fraction or 1.0)
    if fraction is None:
        logger.warning(
            f"{ENV}={headroom:g}: no cap (torch reserved {reserved / GIB:.2f} GiB, "
            f"free {free / GIB:.2f} GiB; profiled activation peak "
            f"{room / GIB:.2f} GiB, 0 = none profiled)"
        )
    else:
        logger.info(
            f"Torch allocator capped at {fraction * total / GIB:.2f} GiB "
            f"({fraction:.4f} of {total / GIB:.2f} GiB): {headroom:g} GiB stays free "
            f"beside the {(total - free - reserved) / GIB:.2f} GiB outside torch ({ENV})"
        )
    return fraction
