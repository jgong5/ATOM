# SPDX-License-Identifier: MIT
"""``COMPASS_PREFILL_PHASE_MAX``: a DP group's prefill step priced as its longest
attention over cached history plus its largest rest (`history_phase_wait`),
not as its slowest rank's own sum. Two ranks run as two threads on a gloo
group (`test_dp_step_max`'s `dp2`). No device.
"""

from types import SimpleNamespace

import pytest
import torch
from test_dp_step_max import dp2, prefill, runner  # noqa: F401  the dp2 fixture

from atom.compass.backends.cost import StepCost
from atom.compass.backends.step_stub import StepStubBackend
from atom.compass.runner import overrides


class Split(StepStubBackend):
    """Prices every step as `history` seconds of history attention and `rest`."""

    def __init__(self, history, rest):
        super().__init__()
        self.history, self.rest = history, rest

    def price(self, batch_view):
        return StepCost(
            [
                self._term("prefill.query_cached", 1, self.history),
                self._term("prefill.tokens", 1, self.rest),
            ]
        )


def _terms(history, rest):
    return [
        SimpleNamespace(name="prefill.query_cached", seconds=history * 0.75),
        SimpleNamespace(name="prefill.history", seconds=history * 0.25),
        SimpleNamespace(name="prefill.tokens", seconds=rest),
        SimpleNamespace(name="draft.prefill.history", seconds=1.0),
    ]


def test_off_unset_or_without_a_group(monkeypatch):
    monkeypatch.delenv("COMPASS_PREFILL_PHASE_MAX", raising=False)
    monkeypatch.setattr(torch.distributed, "all_reduce", None)
    assert overrides.history_phase_wait(_terms(0.1, 0.2), object()) == 0.0
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "1")
    assert overrides.history_phase_wait(_terms(0.1, 0.2), None) == 0.0


def test_each_rank_waits_for_the_group_s_longest_history(monkeypatch):
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "1")
    ranks = [(0.30, 0.10), (0.05, 0.40), (0.0, 0.20)]  # (history, rest) s
    top = max(h for h, _ in ranks)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, op=None, group=None: t.fill_(top)
    )
    priced = [
        h + r + overrides.history_phase_wait(_terms(h, r), object()) for h, r in ranks
    ]
    assert max(priced) == pytest.approx(top + max(r for _, r in ranks))
    # a refused or dummy rank, no history of its own, waits the whole top; draft terms are not history
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "0.5")
    assert overrides.history_phase_wait((), object()) == pytest.approx(0.15)


def test_a_dp_group_prices_longest_history_plus_largest_rest(
    dp2, monkeypatch  # noqa: F811
):
    ranks = [
        runner(Split(0.30, 0.10), dp_size=2, dp_rank=0),
        runner(Split(0.05, 0.40), dp_size=2, dp_rank=1),
    ]
    off = dp2(
        lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8))
    )
    assert [r.predicted_s for r in off] == pytest.approx([0.45, 0.45])
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "1")
    on = dp2(
        lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8))
    )
    assert [r.predicted_s for r in on] == pytest.approx([0.70, 0.70])


def _named(seconds):
    return [SimpleNamespace(name=n, seconds=s) for n, s in seconds.items()]


#: An op-level step's target terms: its history kind priced partly by the list,
#: partly by the roofline; a block drafter's draft-KV pass of that kind; the rest.
OP_TERMS = {
    "op.k.attn.price_list": 0.20,
    "op.k.attn": 0.05,
    "draft_kv op.k.attn.price_list": 1.0,
    "op.k.gemm.price_list": 0.30,
}


def test_an_op_graph_s_history_is_v41_s_attention_scorer_and_top_k():
    from atom.compass.backends.op_graph import OpGraphBackend

    names = OpGraphBackend.history_terms
    for kind in (
        "aiter._fused_norm_rope_attn_rope_cast_fwd.default",
        "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits",
        "aiter_routed.top_k_per_row_decode.default",
    ):
        assert {f"op.{kind}", f"op.{kind}.price_list"} <= names
    # a kind the list keys by context but that is no attention over history
    assert "op.aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave:_launch.price_list" not in names
    assert not any(n.startswith("draft") for n in names)


def test_an_op_graph_rank_waits_on_its_history_kinds_alone(monkeypatch):
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "1")
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t, op=None, group=None: t.fill_(0.4)
    )
    names = {"op.k.attn", "op.k.attn.price_list"}
    wait = overrides.history_phase_wait(_named(OP_TERMS), object(), names)
    assert wait == pytest.approx(0.4 - 0.25)
    # under the step-linear names no op-level term is history: the whole top
    assert overrides.history_phase_wait(_named(OP_TERMS), object()) == pytest.approx(
        0.4
    )


def test_a_re_priced_dp_prefill_charges_each_rank_the_group_rule(monkeypatch):
    from atom.compass.backends.accuracy import group_seconds

    backend = SimpleNamespace(history_terms={"op.k.attn", "op.k.attn.price_list"})
    from atom.compass.backends.cost import CostTerm
    from atom.compass.backends.provenance import Method, Provenance

    def cost(attn, gemm):
        at = Provenance(Method.MEASURED)
        return StepCost(
            [
                CostTerm("op.k.attn.price_list", attn, at),
                CostTerm("op.k.gemm", gemm, at),
            ]
        )

    costs = {0: cost(0.30, 0.10), 1: cost(0.05, 0.40)}
    monkeypatch.delenv("COMPASS_PREFILL_PHASE_MAX", raising=False)
    assert group_seconds(costs, backend, True) == pytest.approx({0: 0.40, 1: 0.45})
    monkeypatch.setenv("COMPASS_PREFILL_PHASE_MAX", "1")
    on = group_seconds(costs, backend, True)
    assert on == pytest.approx({0: 0.40, 1: 0.70})
    assert max(on.values()) == pytest.approx(
        0.30 + 0.40
    )  # longest history + largest rest
    assert group_seconds(costs, backend, False) == pytest.approx({0: 0.40, 1: 0.45})
