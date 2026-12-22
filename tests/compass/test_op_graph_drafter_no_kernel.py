# SPDX-License-Identifier: MIT
"""A step whose drafter's graph launches no kernel, priced as a draft of 0 s.

ATOM's DSpark drafter on a P/D producer writes its context KV and proposes
nothing (`Drafter.context_kv_only`), and a middle chunk's draft-KV pass writes
no draft context: the chunk's drafter graph, cut where that pass starts, holds
only the slices of the target's taps. DeepSeek-V4.1-Flash's DEPA2 producer at
T=32768 traces six `aten.slice.Tensor` there. The op-level backend prices that
drafter as one draft term of 0 s, so the runner charges the chunk instead of
refusing it as a step that prices no draft (#5412: 24 of P's 27 steps in a PD
smoke).
"""

from types import SimpleNamespace

import pytest
from test_op_graph import GEMM, g
from test_op_work import leaf, t
from test_work import SPEC

from atom.compass.backends import BatchView, CostRefused, RequestShape
from atom.compass.backends.op_graph import DRAFT, NO_KERNEL, OpGraphBackend
from atom.compass.backends.provenance import Method
from atom.compass.backends.work import gemm, price
from atom.compass.runner.overrides import _step_cost

#: Rank 0's slices of the target's three taps, twice, as the producer's
#: middle chunk of 512 tokens traces its drafter.
TAPS = {
    "seq": [
        leaf(
            "aten.slice.Tensor",
            [[512, 64]],
            self=t([512, 64], role="metadata"),
            dim=0,
            start=0,
            end=512,
        )
        for _ in range(6)
    ]
}
#: A speculative runner on one pipeline stage, as `_step_cost` reads it.
RUNNER = SimpleNamespace(
    config=SimpleNamespace(
        pipeline_parallel_size=1,
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
)


def chunk(context):
    """Rank 0's middle chunk of 512 tokens at `context`, its DP2 peer's alike."""
    return BatchView(
        (RequestShape(512, context, False),),
        produces_output=False,
        moe_routed_rows=1024,
        moe_tokens=1024,
        dp_rank=0,
        group_max_tokens=512,
    )


def dspark(drafted, asked=None, drafts=5):
    """The DP2 producer's backend under a DSpark drafter of `drafts`, its
    drafter's graph `drafted` and its target's one GEMM; each lookup's shape
    and part go to `asked`."""

    def graph(*at, draft=False, **_):
        if asked is not None:
            asked.append((*at, draft))
        return drafted if draft is True else g(512, 64, 64)

    return OpGraphBackend(SPEC, graph, kv="bf16", dp=2, ep=2, drafts=drafts, block=True)


def test_a_middle_chunk_whose_drafter_launches_no_kernel_prices_its_draft_at_0_s():
    asked = []
    backend = dspark(TAPS, asked)

    # The second chunk prices from the graphs' plan, the first whole.
    for context in (512, 1024):
        view = chunk(context)
        cost = _step_cost(RUNNER, backend, None, view)

        [none] = cost.draft_terms
        assert (none.name, none.seconds) == (NO_KERNEL, 0.0)
        assert none.provenance.method is Method.ANALYTICAL
        assert none.provenance.detail == (
            "the drafter's graph at prefill T=512 B=1 G=1024 that produces no "
            "output launches no kernel"
        )
        assert cost.draft_seconds == 0.0
        assert cost.target_seconds == price(gemm(512, 64, 64), SPEC)
    # Each chunk read its target's graph and its drafter's, no draft-KV pass's.
    shape = ("prefill", 512, 1, False, 1024)
    assert asked == [(*shape, False), (*shape, True)] * 2


def test_a_drafter_that_launches_a_kernel_keeps_its_own_terms():
    launched = {"seq": [*TAPS["seq"], g(5, 64, 64)]}
    cost = _step_cost(RUNNER, dspark(launched), None, chunk(512))

    assert [term.name for term in cost.draft_terms] == [f"{DRAFT}op.{GEMM}"]
    assert cost.draft_seconds == price(gemm(5, 64, 64), SPEC)


def test_a_run_with_no_drafter_states_no_draft():
    cost = dspark(TAPS, drafts=0).price(chunk(512))

    assert cost.draft_terms == ()


def test_a_middle_chunk_with_no_drafter_graph_is_refused_by_name():
    named = (
        "over 1 sequences gathering 1024 rows that produces no output for its drafter"
    )
    with pytest.raises(CostRefused, match=named):
        dspark(None).price(chunk(512))
