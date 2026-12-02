# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A device-free capture states ATOM #3939's row pad for the DP-vocab-sharded
draft head (`dp_vocab_shard_pad.shard_gemm_pad`) instead of measuring it.

On a card the pad is measured: each candidate pad's GEMM on random rows from
a device generator, compared bit for bit with the replicated head's, then
agreed over the DP group. A capture has neither the device nor the group, so
every DP DSpark draft capture stopped there ("HIP error: no ROCm-capable
device is detected", `test_op_graph_drafter_dspark.py`'s DP cases on
c512/base). Under the capture's patches the measurement answers
`forward.SHARD_PAD`, the unpadded sharded GEMM, with no device work and no
collective, and the step is traced on the sharded head, as a real run on
MI355X takes it for most draft shapes.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from atom.compass.capture import forward
from atom.model_ops import dp_vocab_shard_pad as pad


def test_a_capture_states_the_sharded_draft_head_s_pad_with_no_device(monkeypatch):
    monkeypatch.setattr(pad, "_PADS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # V4.1-Flash's draft head, on no device.
    head = SimpleNamespace(
        weight=torch.empty(129280, 4096, dtype=torch.bfloat16, device="meta")
    )
    with pytest.raises(RuntimeError):  # the measurement wants a device
        pad.shard_gemm_pad(head, 25, 0, 8, None)

    with contextlib.ExitStack() as stack:
        for owner, name, value in forward._declared_shard_pad(pad):
            stack.enter_context(patch.object(owner, name, value))
        assert pad.shard_gemm_pad(head, 25, 0, 8, None) == forward.SHARD_PAD == 0
        assert pad.shard_gemm_pad(head, 25, 3, 8, None) == 0
    assert forward.SHARD_PAD in pad.PAD_CANDIDATES
