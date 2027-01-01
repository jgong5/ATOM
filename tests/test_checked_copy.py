# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A load's copies to the device are compared with their source."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from atom.model_loader.checked_copy import CheckedCopies

# CI has no GPU and skips this file: run it on a GPU host after a change.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _Spoil(TorchDispatchMode):
    """Damages one element of the first `bad` copies."""

    def __init__(self, bad):
        super().__init__()
        self.bad, self.copies = bad, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.copy_.default, torch.ops.aten._to_copy.default):
            self.copies += 1
            if self.copies <= self.bad:
                out.view(-1)[5] += 1
        return out


@pytest.mark.parametrize("by_to", [False, True])
@pytest.mark.parametrize("bad", [0, 2])
def test_wrong_copy_is_made_again(bad, by_to):
    src = torch.randn(64, 32, dtype=torch.bfloat16)
    with _Spoil(bad) as spoil, CheckedCopies():
        got = src.to("cuda") if by_to else torch.zeros(64, 32, device="cuda").copy_(src)
    assert spoil.copies == bad + 1
    assert torch.equal(got.cpu(), src.to(got.dtype))


def test_never_right_fails():
    with _Spoil(9), CheckedCopies(), pytest.raises(RuntimeError, match="still differs"):
        torch.randn(64, 32).to("cuda")
