# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``COMPASS_RANK_SLOWDOWN``: a file of per-DP-rank factors on the device
seconds the spec prices, each with its source, absent by default
(`rank_speed`). A rank prices its own batch at its factor, under the
treatment that names it, and the group's `all_reduce(MAX)` then takes the
slowest: a slow rank sets a balanced group's step, and nothing beside a
heavier peer. A file that states another number of ranks, a factor with no
source or not above 0, and a pipeline stage are refused by name. Two ranks
run as two threads on a gloo group (`test_dp_step_max`'s `dp2`). No device.
"""

import json

import pytest
from test_dp_step_max import decode, dp2, prefill, priced, runner  # noqa: F401

from atom.compass.backends.cost import CostTerm, StepCost
from atom.compass.backends.provenance import Method, Provenance
from atom.compass.backends.shape import RequestShape
from atom.compass.backends.step_stub import StepStubBackend
from atom.compass.runner.overrides import RunnerRefusal
from compass.cost import rank_speed

SOURCE = "578#issuecomment-7455086322: card 05:2 sustains 109 of 118-125 TFLOP/s"


@pytest.fixture
def stated(monkeypatch, tmp_path):
    """Point the switch at a file of `factors`, one a rank, each sourced."""

    def write(*factors, **entry):
        ranks = [{"factor": f, "source": SOURCE, **entry} for f in factors]
        path = tmp_path / "ranks.json"
        path.write_text(json.dumps({"schema_version": 1, "ranks": ranks}))
        monkeypatch.setenv(rank_speed.SLOWDOWN_ENV, str(path))
        return path

    monkeypatch.delenv(rank_speed.SLOWDOWN_ENV, raising=False)
    return write


def test_unset_a_rank_prices_as_before(stated):
    reply = runner(StepStubBackend()).forward(prefill(40))
    assert reply.predicted_s == priced(RequestShape(40, 40, False))


def test_one_rank_s_step_is_its_price_at_its_factor(stated):
    stated(1.25)
    reply = runner(StepStubBackend()).forward(prefill(40))
    assert reply.predicted_s == pytest.approx(
        1.25 * priced(RequestShape(40, 40, False))
    )


def test_a_slow_rank_sets_a_balanced_group_s_step(stated, dp2):  # noqa: F811
    stated(1.0, 1.1)
    ranks = [runner(StepStubBackend(), dp_size=2, dp_rank=r) for r in (0, 1)]
    replies = dp2(
        lambda: ranks[0].forward(decode(64)), lambda: ranks[1].forward(decode(64))
    )
    own = priced(RequestShape(1, 64, True))
    assert [r.predicted_s for r in replies] == pytest.approx([1.1 * own] * 2)


@pytest.mark.parametrize(("slow", "sets"), [(1.1, "big"), (8.0, "slow")])
def test_beside_a_heavier_peer_a_slow_rank_sets_the_step_only_past_it(
    stated, dp2, slow, sets  # noqa: F811
):
    stated(1.0, slow)
    ranks = [runner(StepStubBackend(), dp_size=2, dp_rank=r) for r in (0, 1)]
    replies = dp2(
        lambda: ranks[0].forward(prefill(40)), lambda: ranks[1].forward(prefill(8))
    )
    big, small = priced(RequestShape(40, 40, False)), priced(RequestShape(8, 8, False))
    assert 1.1 * small < big < 8.0 * small
    want = big if sets == "big" else slow * small
    assert [r.predicted_s for r in replies] == pytest.approx([want] * 2)


def test_slowed_scales_every_term_and_its_parts_and_names_the_treatment():
    said = Provenance(Method.ANALYTICAL, "roofline", "test")
    cost = StepCost(
        [CostTerm("gemm", 3e-3, said, {"memory": 1e-3, "comm.latency": 2e-3})],
        ("uniform routing",),
        [CostTerm("draft", 1e-3, said)],
    )
    got = rank_speed.slowed(cost, 1.5)
    assert got.target_seconds == pytest.approx(4.5e-3)
    assert got.draft_seconds == pytest.approx(1.5e-3)
    assert got.terms[0].by_bound == pytest.approx(
        {"memory": 1.5e-3, "comm.latency": 3e-3}
    )
    assert [t.provenance for t in got.terms] == [said]
    assert got.treatments == ("uniform routing", rank_speed.RANK_SLOWDOWN)


@pytest.mark.parametrize(
    ("document", "said"),
    [
        ({"ranks": []}, "states no DP rank's factor"),
        ({"ranks": [{"source": SOURCE}]}, "rank 0 states no `factor`"),
        (
            {"ranks": [{"factor": 0, "source": SOURCE}]},
            "factor 0 is not a number above 0",
        ),
        (
            {"ranks": [{"factor": True, "source": SOURCE}]},
            "factor True is not a number above 0",
        ),
        ({"ranks": [{"factor": 1.1, "source": " "}]}, "rank 0 states no `source`"),
    ],
    ids=["no-rank", "no-factor", "zero", "bool", "no-source"],
)
def test_a_file_the_run_cannot_read_is_refused_naming_it(tmp_path, document, said):
    path = tmp_path / "ranks.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=said):
        rank_speed.load(path)


def test_a_file_of_another_width_or_a_pipeline_stage_is_refused(stated):
    stated(1.0, 1.1, 1.2)
    with pytest.raises(RunnerRefusal, match="states 3 ranks and the instance runs 2"):
        rank_speed_of(runner(StepStubBackend(), dp_size=2, dp_rank=0))
    stage = runner(StepStubBackend())
    stage.config.pipeline_parallel_size = 2
    with pytest.raises(RunnerRefusal, match="a pipeline's stages share one"):
        rank_speed_of(stage)


def rank_speed_of(r):
    from atom.compass.runner.overrides import rank_slowdown

    return rank_slowdown(r)
