# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DeepSeek-V4.1 P/D producer's record, as the c32 CAL P DEP4 records hold it.

A group that runs a step eagerly (`group_needs_eager`) runs its body eagerly
on every rank, whatever its tokens: `DeepseekV41.predict` says so, as A34's P
step 7804 (one rank's 2523 tokens under the 3072 bucket, three DP dummies) ran
it.
"""

from atom.compass.backends.launch_features import DeepseekV41
from atom.compass.backends.shape import BatchView, RequestShape
from atom.compass.backends.step_linear import dummy_view

GRAPHS = {"token": {"prefill": [256, 512, 1024, 2048, 3072]}, "decoder": [[1, True]]}


def test_v41_runs_the_body_eagerly_where_its_group_runs_eagerly():
    v41 = DeepseekV41()
    own = BatchView(
        (RequestShape(2523, 2523, False),),
        produces_output=True,
        dp_rank=0,
        group_max_tokens=2523,
        group_tail=True,
    )
    assert v41.predict(own, GRAPHS)["eager_body"] == 0.0  # a bucket holds it
    eager = BatchView(
        own.requests,
        produces_output=True,
        dp_rank=0,
        group_max_tokens=2523,
        group_tail=True,
        group_needs_eager=True,
    )
    assert v41.predict(eager, GRAPHS) == {"eager_body": 1.0, "eager_tail": 1.0}
    # Its peers' DP dummies beside it, alike.
    peer = BatchView(
        (RequestShape(1, 1, False),),
        dp_rank=1,
        group_max_tokens=2523,
        group_tail=True,
        group_needs_eager=True,
    )
    assert v41.predict(dummy_view(peer), GRAPHS)["eager_body"] == 1.0
    # A decode is neither, eager or not.
    decode = BatchView((RequestShape(6, 1000, True),), group_needs_eager=True)
    assert v41.predict(decode, GRAPHS) == {"eager_body": 0.0, "eager_tail": 0.0}
