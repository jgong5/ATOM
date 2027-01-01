# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compare every host-to-device copy of a load with its source."""

import logging

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from atom.model_loader.weight_cache.values import _checksum

logger = logging.getLogger("atom")

_COPIES = (torch.ops.aten.copy_.default, torch.ops.aten._to_copy.default)
_RETRIES = 2


class CheckedCopies(TorchDispatchMode):
    """In this thread, copy again what arrived on the device with wrong bytes.

    A copy from pageable memory can deliver a stale page without an error,
    when the kernel moves the pages meanwhile."""

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True  # entered by several threads at once, see _CopyCounter

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func not in _COPIES:
            return out
        src = args[1] if func is _COPIES[0] else args[0]
        if src.device.type != "cpu" or out.device.type != "cuda":
            return out
        want = _checksum(src.to(out.dtype).expand_as(out))
        for left in range(_RETRIES, -1, -1):
            if _checksum(out) == want:
                return out
            logger.warning(
                "A copy of %s %s to %s has wrong bytes; %d more tries",
                tuple(out.shape),
                out.dtype,
                out.device,
                left,
            )
            if left:
                out = func(*args, **(kwargs or {}))
        raise RuntimeError(
            f"A weight of shape {tuple(out.shape)} still differs from its source "
            f"after {_RETRIES} more copies to {out.device}"
        )
