# SPDX-License-Identifier: MIT
"""A recording runner's cap on torch's caching allocator, set once its graphs
are captured (`ENV`, `parity.runner`): ROCm/ATOM#4375's
`atom/utils/torch_reserved_cap.py`, its formula and its fallback, for Compass's
recording alone. Drop this module and the runners' calls once #4375 reaches
this branch, where `ATOM_TORCH_CAP_HEADROOM_GIB` sets the same cap in
`ModelRunner`.

A long record grows the cache past the memory plan, with prefill temporaries
the warmup never ran, up to the device's end, where RCCL and ROCr scratch find
nothing left (jgong5/ATOM#3589). Capped, the allocator frees its unused blocks
and retries past the cap; live tensors past it raise an out-of-memory error.
"""

import logging
import os

logger = logging.getLogger("atom")

#: GiB the device keeps free beside the memory outside torch; unset or 0, no
#: cap. `compass record` states it in run.json's ``env``; no key takes it.
ENV = "COMPASS_RECORD_TORCH_CAP_HEADROOM_GIB"
GIB = 1 << 30


def headroom_gib() -> float:
    """`ENV`'s headroom, 0 where unset."""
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
    """Set the current device's fraction for `ENV`'s headroom, leaving torch
    `room` bytes to grow by, and return it; None, setting nothing, under no
    headroom, and None with fraction 1.0 and a warning where no cap fits."""
    headroom = headroom_gib()
    if headroom <= 0:
        return None
    import torch

    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    fraction = cap_fraction(total, free, reserved, int(headroom * GIB), room)
    if fraction is None:
        # A capture run again must not keep an earlier cap.
        torch.cuda.set_per_process_memory_fraction(1.0)
        logger.warning(
            "%s=%g: no cap (torch reserved %.2f GiB, free %.2f GiB; profiled "
            "activation peak %.2f GiB, 0 = none profiled)",
            ENV,
            headroom,
            reserved / GIB,
            free / GIB,
            room / GIB,
        )
        return None
    torch.cuda.set_per_process_memory_fraction(fraction)
    logger.info(
        "Torch allocator capped at %.2f GiB (%.4f of %.2f GiB): %.2f GiB stays "
        "free beside the %.2f GiB outside torch (%s)",
        fraction * total / GIB,
        fraction,
        total / GIB,
        headroom,
        (total - free - reserved) / GIB,
        ENV,
    )
    return fraction
