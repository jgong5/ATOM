# SPDX-License-Identifier: MIT
"""An op-level DP group's prefill step waits for its slowest rank at each of
its exchanges (the lockstep Ruling on #5075, #5879): the run and
`run_accuracy` both charge the sum, over the step's segments cut at the DP
group's exchanges, of the largest rank's seconds."""

import pytest
from test_dp_step_max import dp_group, prefill, runner
from test_op_graph import GATHER, SCATTER, SECOND, backend, g, leaf, t
from test_step_linear_eager_vector import DP, _records, _steps

from compass.cost.base import Granularity
from compass.cost.cost import (
    SEGMENTS,
    CostTerm,
    GroupRefused,
    StepCost,
    exchange_waits,
)
from compass.cost.provenance import Method, Provenance
from compass.cost.shape import BatchView, RequestShape
from compass.engines.atom.runner import shm_collectives
from compass.pricing.op import op_graph
from compass.pricing.step.accuracy import run_accuracy
from compass.pricing.step.step_linear_fit import _runs, label_records
from compass.pricing.step.step_stub import StepStubBackend

#: One exchange's own price.
EX = 0.003
SAID = Provenance(Method.MEASURED, "planted segments", "test")


class Segmented(StepStubBackend):
    """An op-level backend: a prefill at `segments`, or at what `of` gives
    its view, stated where its DP group prefills."""

    def __init__(self, segments=None, of=None, granularity=Granularity.OP):
        super().__init__()
        self.of, self.unit = of or (lambda view: segments), granularity

    @property
    def granularity(self):
        return self.unit

    def price(self, batch_view):
        if not (batch_view.prefill or batch_view.dp_dummy):
            return super().price(batch_view)
        s = self.of(batch_view)
        stated = s if batch_view.group_prefills else ()
        return StepCost([CostTerm("op.planted", sum(s), SAID)], segments=stated)


@pytest.fixture
def dp2(monkeypatch):
    with dp_group(monkeypatch, 2) as run:
        yield run


def test_two_ranks_meet_at_each_exchange():
    waits = exchange_waits({0: (0.100, EX, 0.200), 1: (0.040, EX, 0.260)})
    assert [0.300 + EX + waits[r] for r in (0, 1)] == pytest.approx([0.360 + EX] * 2)


def test_a_rank_skipping_the_finishing_layers_joins_their_exchanges_alone():
    finishing, middle = (0.1, EX, 0.2, EX, 0.05), (0.3, EX, 0.1)
    waits = exchange_waits({0: finishing, 1: middle}, tail=True)
    assert sum(middle) + waits[1] == pytest.approx(0.3 + EX + 0.2 + EX + 0.05)
    # No rank finishes: a dummy, whose graph holds the finishing layers, runs none.
    waits = exchange_waits({0: middle, 1: finishing}, idle={1})
    assert sum(middle) + waits[0] == pytest.approx(0.3 + EX + 0.2)


def test_any_other_mismatch_and_a_rank_stating_no_segments_refuse():
    with pytest.raises(GroupRefused, match=r"meet \[0, 1, 2\]"):
        exchange_waits({0: (1.0,), 1: (1.0, EX, 1.0), 2: (1.0, EX, 1.0, EX, 1.0)})
    with pytest.raises(GroupRefused, match="no segments"):
        exchange_waits({0: (0.1, EX, 0.2), 1: ()})
    # Two numbers of exchanges with no rank finishing a prompt do not meet.
    with pytest.raises(GroupRefused, match=r"meet \[0, 1\]"):
        exchange_waits({0: (0.1, EX, 0.2), 1: (0.3,)})


@pytest.mark.parametrize("join", ["max", "resource_bound"])
def test_a_middle_rank_and_one_whose_exchanges_sit_in_regions_meet_alike(join):
    """A middle layer's exchanges at top level beside a decode layer's inside
    a two-stream region, priced by its longer branch (three GEMMs) or as one
    block: both cut twice, the region's price before its exchanges, and the
    group charges the largest of each segment."""
    gather = leaf(GATHER, [[2, 8]], x=t([1, 8]))
    scatter = leaf(SCATTER, [[1, 8]], x=t([2, 8]))
    top = {"seq": [g(1, 8, 8), gather, g(1, 8, 8), scatter, g(1, 8, 8)]}
    region = {"par": [{"seq": [gather, scatter]}, {"seq": [g(1, 8, 8)] * 3}]}
    hidden = {"seq": [g(1, 8, 8), region | {"join": join}, g(1, 8, 8)]}
    rows = (RequestShape(4, 4, False),)
    view = BatchView(
        rows, moe_routed_rows=8, group_prefills=True, produces_output=False
    )
    middle = backend(top, machine=SECOND).price(view)
    decode = backend(hidden, machine=SECOND).price(view)

    assert middle.segments == (1, 1, 1, 1, 1)
    assert decode.segments[1:] == (0, 0, 0, 1)
    assert sum(decode.segments) == pytest.approx(decode.target_seconds)
    waits = exchange_waits({0: middle.segments, 1: decode.segments})
    top_s = max(1, decode.segments[0]) + 1 + 1 + 1 + 1
    assert decode.target_seconds + waits[1] == pytest.approx(top_s)


def test_a_rank_s_segments_fit_one_shared_memory_row():
    # its count, its flags and SEGMENTS segments, float64 (`exchange_wait`)
    assert (SEGMENTS + 2) * 8 <= shm_collectives.ROW


def test_a_step_s_segments_cut_at_the_dp_group_s_exchanges_alone():
    run = [
        ("op.aiter.rmsnorm2d_fwd_.default.price_list", 0.1),
        ("op.atom.model_ops.moe:all_gatherv.price_list", EX),
        ("op.aiter.fused_moe_.default.price_list", 0.2),
        ("op.atom.model_ops.moe:reduce_scatterv", EX),
        ("op.atom.model_ops.moe:all_gather_with_padding", 0.01),
        ("draft op.aiter.fused_moe_.default", 9.0),
        ("draft_kv op.aiter.gemm_a16w16.default", 0.05),
    ]
    assert op_graph._segments(run) == pytest.approx((0.1, EX, 0.2, EX, 0.06))


def test_the_run_charges_each_rank_the_group_s_largest_segments(dp2):
    split = [(0.100, EX, 0.200), (0.040, EX, 0.260)]
    ranks = [runner(Segmented(s), dp_size=2, dp_rank=r) for r, s in enumerate(split)]
    got = dp2(
        lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8))
    )
    assert [r.predicted_s for r in got] == pytest.approx([0.360 + EX] * 2)
    assert [r.refused_commands() for r in ranks] == [(), ()]


def test_a_group_whose_rank_states_no_segments_refuses_on_every_rank(dp2):
    ranks = [
        runner(Segmented((0.1, EX, 0.2)), dp_size=2, dp_rank=0),
        runner(Segmented(()), dp_size=2, dp_rank=1),
    ]
    dp2(lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8)))
    said = "cost:exchange waits: a rank of the DP group states no segments"
    assert [r.refused_commands() for r in ranks] == [(said,), (said,)]


def test_one_rank_and_a_step_level_group_price_as_before(dp2):
    alone = runner(Segmented((0.1, EX, 0.2)))
    assert alone.forward(prefill(40)).predicted_s == pytest.approx(0.3 + EX)
    split = [(0.100, EX, 0.200), (0.040, EX, 0.260)]
    ranks = [
        runner(Segmented(s, granularity=Granularity.STEP), dp_size=2, dp_rank=r)
        for r, s in enumerate(split)
    ]
    got = dp2(
        lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8))
    )
    assert [r.predicted_s for r in got] == pytest.approx([0.300 + EX] * 2)


def _planted(view):
    """A rank's segments: its tokens before the exchange, its attention over
    cached history after it."""
    tokens = sum(r.query_tokens for r in view.requests)
    history = sum(r.query_tokens * r.context_tokens for r in view.requests)
    return (2e-5 * tokens, EX, 4e-10 * history + 1e-3)


def test_run_accuracy_charges_a_group_as_the_run_does(tmp_path):
    """Records labelled with the group's largest segments grade at 0 under the
    op-level rule, and off it under the largest rank's own sum."""
    steps = []
    for views, _ in _steps(seed=3, n=80):
        segments = {r: _planted(v) for r, v in enumerate(views)}
        idle = {r for r, v in enumerate(views) if v.dp_dummy}
        waits = exchange_waits(segments, idle)
        steps.append((views, sum(segments[0]) + waits[0]))
    [run] = _runs(label_records(_records(tmp_path, steps), DP)[0], DP).values()

    def graded(granularity):
        backend = Segmented(of=_planted, granularity=granularity)
        report = run_accuracy(run, backend)["graded"]["prefill"]
        return max(abs(b[p]) for b in report["bands"].values() for p in ("p10", "p90"))

    assert graded(Granularity.OP) < 1e-6
    assert graded(Granularity.STEP) > 0.01
