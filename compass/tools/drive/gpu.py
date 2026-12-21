# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`--gpu` back from HIP's ordinals, the reverse of
`compass.cost.node.hip_visible`.
"""

from compass.cost.node import GpuRefusal, _nodes, _seen


def smi_gpus(ordinals: tuple[int, ...]) -> str:
    """`--gpu` for the HIP ordinals `ordinals`, the reverse of `hip_visible`:
    the GPU at each one's place among the GPUs HIP numbers (`_seen`); an
    ordinal past them refuses."""
    seen = _seen(_nodes(()))
    if past := [k for k in ordinals if k >= len(seen)]:
        raise GpuRefusal(
            f"HIP numbers rocm-smi GPUs {seen} alone, and the run names HIP "
            f"device {past}"
        )
    return ",".join(str(seen[k]) for k in ordinals)
