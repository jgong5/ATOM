# SPDX-License-Identifier: MIT
"""An op-level P/D producer's idle DP group's dummy carries `IDLE_DP_GROUP`.

Built with `idle_group`, the producer's data-parallel width, the op-graph
backend marks a decode dummy every rank of its group runs, so the host laws'
idle-group period prices the step, as the step roofline's does (#5384: the
DEPA2 P's eager dummy, 50.6 ms on its calibration records, its graph 2.2 ms).
"""

import pytest
from test_op_graph import g
from test_work import SPEC

from atom.compass.backends import BatchView, RequestShape
from atom.compass.backends.cost import IDLE_DP_GROUP
from atom.compass.backends.op_graph import OpGraphBackend


def backend(idle_group):
    return OpGraphBackend(
        SPEC,
        lambda *at, **_: g(1, 64, 64),
        kv="bf16",
        dp=2,
        ep=2,
        idle_group=idle_group,
    )


@pytest.mark.parametrize(
    "idle_group,dummies,marks",
    [(2, 2, True), (2, 1, False), (None, 2, False), (1, 2, False)],
    ids=["producer", "beside-a-peer", "no-producer", "dp1"],
)
def test_a_producer_s_whole_group_dummy_carries_the_idle_group_treatment(
    idle_group, dummies, marks
):
    view = BatchView(
        (RequestShape(1, 1, True),), dp_dummy=True, group_dummies=dummies, dp_rank=0
    )

    cost = backend(idle_group).price(view)

    assert (IDLE_DP_GROUP in cost.treatments) is marks
    assert cost.target_seconds == backend(None).price(view).target_seconds


def test_a_producer_s_own_decode_is_not_marked():
    view = BatchView((RequestShape(1, 1, True),), group_dummies=1, dp_rank=0)

    assert IDLE_DP_GROUP not in backend(2).price(view).treatments
