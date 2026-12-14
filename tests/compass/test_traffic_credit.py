# SPDX-License-Identifier: MIT
"""The traffic LP's serial credit issue (``COMPASS_CLIENT_CREDIT_S``, bench 3
E5, wuhuikx/LLM-Booster#752): one instant's sends leave a credit apart in seq order and a later
instant's queue behind them; unset, every send leaves at its instant."""

import math
from types import SimpleNamespace

import pytest
from compass_harness.traffic_lp import TrafficLP

from compass_harness import traffic_lp


class StampRuntime:
    def __init__(self, now):
        self.now, self.sent = now, []
        self.table = SimpleNamespace(lookahead=lambda ch: 0.0005)

    def stamp_send(self, ch, at=None):
        arrival = self.now + 0.0005 if at is None else at
        self.sent.append(arrival)
        return arrival, len(self.sent) - 1


def traffic(credit):
    t = TrafficLP.__new__(TrafficLP)
    t.rt, t.http, t.ingress, t.seed = (
        StampRuntime(1.0),
        "traffic->frontend-P:http",
        None,
        None,
    )
    t.jitter_median, t.open, t._unstamped = 0.0, {}, []
    t._pub = SimpleNamespace(send_pyobj=lambda obj: None)
    t.credit_s, t._issue_free = credit, -math.inf
    t.aiperf_order, t.conn_pool = False, None  # the send order and pool, off
    return t


def test_one_instant_s_sends_leave_a_credit_apart_in_seq_order():
    t = traffic(0.00046)
    t._unstamped = [((k,), (k,)) for k in (2, 0, 1)]
    t._stamp_sends()
    assert t.rt.sent == pytest.approx([1.0005, 1.0005 + 0.00046, 1.0005 + 0.00092])
    t._unstamped = [((3,), (3,))]
    t.rt.now = 1.0004  # the next instant queues behind the credits still out
    t._stamp_sends()
    assert t.rt.sent[-1] == pytest.approx(1.0 + 3 * 0.00046 + 0.0005)


def test_no_credit_time_stamps_every_send_at_its_instant():
    t = traffic(0.0)
    t._unstamped = [((k,), (k,)) for k in range(3)]
    t._stamp_sends()
    assert t.rt.sent == [1.0005] * 3


def test_the_credit_time_comes_from_its_variable():
    assert traffic_lp.CLIENT_CREDIT_ENV == "COMPASS_CLIENT_CREDIT_S"
    with pytest.raises(ValueError, match="client credit"):
        TrafficLP.__init__(TrafficLP.__new__(TrafficLP), None, "x", credit_s=-1.0)
