# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The least output step a cost backend states, which a decode lead holds a
prefill engine's finishing outputs past its pull by.

What each group defends:

* **The interface.** A backend states 0 s unless it states more.
* **The step linear law.** Its prefill vector's ``step``, ``seqs`` and ``out``
  at one sequence, which no output step undercuts: every other feature is at
  least 0 and every coefficient non-negative; the lesser of its two prefill
  vectors' where the steps run eagerly have their own. No prefill vector, 0 s.
* **The step roofline.** Its smallest output batch's price, one prefill row of
  one token, which no output batch undercuts, on several module sets and
  machines. Without a replayed tail its price also never falls as the batch
  grows; where a layer replays its decoder on each finishing row's last rows,
  the roofline counts the least finishing row's, so a short row added shrinks
  that tail, though never below the one-token batch.
* **The fallback.** The lesser of its two.
* **The device time factor.** Its inner backend's times the least factor it
  applies, 1 for a kind not named: its side's alone, or with no side either
  kind's; so no output step it prices undercuts it.
* **The reply.** A predicted step whose rank reports rows puts the next
  finishing output at its pull; a DP dummy, which reports none and holds none
  back, puts it its backend's least output step past the pull.
"""

import copy
import itertools
import random

import pytest
from test_backend_step_linear import PREFILL_HULL, backend, law
from test_backend_step_roofline import LAYER, MACHINE, STACK
from test_backend_step_roofline_v4 import EP_OFF, machine
from test_backend_step_roofline_v41 import REPLAYED
from test_dp_step_max import dp2, prefill, runner  # noqa: F401

from atom.compass.backends import (
    BatchView,
    Coefficients,
    CostBackend,
    RequestShape,
    StepLinearBackend,
    StepLinearLaw,
)
from atom.compass.backends.step_roofline import (
    Module,
    StepFallbackBackend,
    StepRooflineBackend,
)
from atom.compass.backends.step_stub import StepStubBackend
from compass.cost.device_time_factor import DeviceTimeFactorBackend

C = Coefficients(prefill_step=0.023, prefill_token=1e-5, decode_request=0.0)
SEQS, OUT = 0.0022, 0.0036
MOE = [Module("experts", "moe", EP_OFF, "fp4", ranks=2)]


def _output_law(**extra):
    """`law`'s with ``seqs`` and ``out`` on its prefill vector, constant over
    its hull, and any of `extra`'s keys."""
    stated = copy.deepcopy(law(C))
    stated["prefill"]["coefficients"] |= {"seqs": SEQS, "out": OUT}
    hull = copy.deepcopy(PREFILL_HULL)
    hull["equal"] |= {"seqs": 1, "out": 1}
    stated["prefill"]["hull"] = hull
    return stated | extra


def test_a_backend_states_no_least_output_step_unless_it_states_one():
    class Bare(CostBackend):
        granularity = None

        def price(self, batch_view):
            raise NotImplementedError

        def describe(self):
            return "bare"

    assert Bare().least_output_step_s() == 0.0


def test_a_step_linear_law_states_its_step_seqs_and_out_at_one_sequence():
    linear = StepLinearBackend(StepLinearLaw(_output_law()))
    assert linear.least_output_step_s() == pytest.approx(0.023 + SEQS + OUT)
    one = BatchView((RequestShape(1, 1, False),), produces_output=True)
    assert linear.price(one).seconds >= linear.least_output_step_s()
    # Without seqs and out, its step alone; without a prefill vector, none.
    assert backend(coefficients=C).least_output_step_s() == pytest.approx(0.023)
    no_prefill = {k: v for k, v in law(C).items() if k != "prefill"}
    assert StepLinearBackend(StepLinearLaw(no_prefill)).least_output_step_s() == 0.0


@pytest.mark.parametrize("step, least", [(0.011, 0.011 + 0.003), (0.05, None)])
def test_a_law_with_an_eager_vector_states_the_lesser_of_its_two(step, least):
    stated = _output_law()
    prefill = stated["prefill"]
    prefill["coefficients"]["padding"], prefill["buckets"] = 1e-6, [64]
    prefill["hull"]["equal"]["padding"] = 0
    eager = {k: v for k, v in prefill["coefficients"].items() if k != "padding"}
    equal = dict.fromkeys(list(eager)[1:], 0)
    prefill["eager"] = {
        "coefficients": eager | {"step": step, "seqs": 0.001, "out": 0.002},
        "hull": {"equal": equal, "facets": []},
    }
    linear = StepLinearBackend(StepLinearLaw(stated))
    graph = 0.023 + SEQS + OUT
    assert linear.least_output_step_s() == pytest.approx(least or graph)
    # An output step of one token: in a token graph, and run eagerly.
    for eagerly in (False, True):
        one = BatchView(
            (RequestShape(1, 1, False),),
            produces_output=True,
            group_needs_eager=eagerly,
        )
        assert linear.price(one).seconds >= linear.least_output_step_s()


def _batch(rows, moe):
    tokens = sum(q for q, _ in rows)
    return BatchView(
        tuple(RequestShape(q, c, False) for q, c in rows),
        produces_output=True,
        moe_routed_rows=tokens if moe else None,
        moe_tokens=tokens if moe else None,
    )


def _chains(seed, n=12, steps=12):
    """`n` chains of prefill batches, each growing from one row of one token:
    a step adds a row or grows one's chunk or its cached context."""
    rng = random.Random(seed)
    for _ in range(n):
        rows, chain = [(1, 1)], [[(1, 1)]]
        for _ in range(steps):
            how = rng.randrange(3)
            if how == 0 or not rows:
                q = rng.choice((1, 3, 64, 700))
                rows.append((q, q + rng.choice((0, 50, 2000))))
            else:
                k = rng.randrange(len(rows))
                q, c = rows[k]
                grow = rng.choice((1, 17, 300, 2048))
                rows[k] = (q + grow, c + grow) if how == 1 else (q, c + grow)
            chain.append(list(rows))
        yield chain


MODULE_SETS = {
    "stack": (STACK, False),
    "tp2-layer": (LAYER, False),
    "replayed": (REPLAYED, False),
    "dp-moe": (MOE, True),
}
MACHINES = {
    "bandwidth-curve": MACHINE,
    "memory-bound": machine(1e18),
    "compute-bound": machine(1e6),
}


@pytest.mark.parametrize("spec", MACHINES.values(), ids=MACHINES)
@pytest.mark.parametrize("modules, moe", MODULE_SETS.values(), ids=MODULE_SETS)
def test_no_output_batch_prices_below_the_roofline_s_one_token_batch(
    spec, modules, moe
):
    roofline = StepRooflineBackend(spec, modules)
    least = roofline.least_output_step_s()
    assert least == roofline.price(_batch([(1, 1)], moe)).seconds > 0.0
    replays = any(m.replay for m in modules)
    for chain in _chains(len(modules)):
        prices = [roofline.price(_batch(rows, moe)).seconds for rows in chain]
        assert replays or all(a <= b for a, b in itertools.pairwise(prices)), chain
        assert min(prices) >= least, chain


def test_a_short_finishing_row_added_shrinks_a_replayed_tail_but_not_below_the_least():
    roofline = StepRooflineBackend(machine(1e18), REPLAYED)
    alone, beside = _batch([(700, 750)], False), _batch([(700, 750), (1, 1)], False)
    assert roofline.price(beside).seconds < roofline.price(alone).seconds
    assert roofline.price(beside).seconds >= roofline.least_output_step_s()


def test_a_fallback_states_the_lesser_of_its_two():
    linear = StepLinearBackend(StepLinearLaw(_output_law()))
    for roofline in (
        StepRooflineBackend(MACHINE, STACK),
        StepRooflineBackend(machine(1e6), STACK),
    ):
        fallback = StepFallbackBackend(linear, roofline)
        assert fallback.least_output_step_s() == min(
            linear.least_output_step_s(), roofline.least_output_step_s()
        )


@pytest.mark.parametrize(
    "factors, side, least",
    [
        ({"prefill": 0.5}, None, 0.5),
        ({"decode": 0.8}, None, 0.8),
        ({"prefill": 2.0, "decode": 0.8}, None, 0.8),
        ({"decode": 0.8}, "P", 1.0),
        ({"prefill": 0.5, "decode": 2.0}, "P", 0.5),
        ({"prefill": 0.5}, "D", 1.0),
    ],
)
def test_a_device_time_factor_states_its_inner_s_times_the_least_factor_it_applies(
    factors, side, least
):
    linear = StepLinearBackend(StepLinearLaw(_output_law()))
    scaled = DeviceTimeFactorBackend(linear, factors, side)
    assert scaled.least_output_step_s() == pytest.approx(
        least * linear.least_output_step_s()
    )
    one = BatchView((RequestShape(1, 1, False),), produces_output=True)
    assert scaled.price(one).seconds >= scaled.least_output_step_s()


class _Stated(StepStubBackend):
    """The stub, stating a least output step."""

    def least_output_step_s(self):
        return 0.029


def test_a_step_s_reply_puts_its_next_finishing_output_past_its_pull(dp2):  # noqa: F811
    ranks = [runner(_Stated(), dp_size=2, dp_rank=r) for r in (0, 1)]
    busy, idle = dp2(lambda: ranks[0].forward(prefill(40)), ranks[1].dummy_execution)
    assert (busy.compass_finish_after_s, idle.compass_finish_after_s) == (0.0, 0.029)
