# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Published step curves over the step roofline, a prototype for
wuhuikx/LLM-Booster#953 item 2 (`compass.pricing.step.external_curve`,
`compass.engines.atom.run.external_curves`).

A curve answers a step of its kind inside its hull, declared, its note naming
the source and the successor; a step outside the hull, of another kind or of
mixed phases is declined and the roofline below prices it, the decline named.
Under a drafter the roofline's own target and draft split divides the answer.
A document that does not read refuses before a server starts. Without the run
file's key, `run.runner` installs exactly what it did: the roofline, alone.
"""

import copy
import json
import re

import pytest
from test_backend_step_roofline import MACHINE, roofline
from test_drive_runfile import build, install
from test_memory_readings import DOCUMENT
from test_run_step_grid import deployment

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import CostTerm, StepCost
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec import MachineSpec
from compass.engines.atom.run import external_curves
from compass.engines.atom.run.external_curves import CurveFallback
from compass.pricing.roofline.step_roofline import (
    Module,
    StepFallbackBackend,
    StepRooflineBackend,
)
from compass.pricing.step.external_curve import (
    KEY,
    NAME,
    SPLIT,
    CurveRefusal,
    ExternalCurveBackend,
    kind_of,
    read,
)

SOURCE = {
    "url": "https://github.com/wuhuikx/LLM-Booster/issues/838#issuecomment-7439246306",
    "by": "a 455 lane",
    "posted": "2026-12-05",
    "stack": "image gfx1250-minimax-m3-20261203",
    "machine": "MI455X e15-06",
    "deployment": "D DEP4, DSpark k=7, AL forced 4.04",
    "how": "decode step period over 662 steady seconds, busiest rank",
}
APPLIES = {"pd_side": None, "tensor_parallel_size": 1}


def curve(name="d", kind="decode", form=None, hull=None, value="period", **over):
    """One curve, decode by default: 8.36 ms + 0.281 ms a request, 4 to 14."""
    hull = hull or {"requests": [4, 14]}
    raw = {
        "name": name,
        "kind": kind,
        "applies_to": dict(APPLIES),
        "value": value,
        "form": form or {"linear": {"intercept_s": 8.36e-3, "requests": 0.281e-3}},
        "hull": hull,
        "hull_origin": {k: "measured" for k in hull},
        "source": dict(SOURCE),
        "assumed": "no MI455X step grid exists; the lane's own fit stands in",
        "successor": "a step grid measured on MI455X B0 (jgong5/ATOM#2153)",
    }
    raw.update(over)
    return raw


def document(*curves):
    return {"external_step_curves": 1, "curves": list(curves) or [curve()]}


def decode(n, context=32_000, width=8):
    return BatchView(tuple(RequestShape(width, context, True) for _ in range(n)))


class Split(CostBackend):
    """A roofline stand-in: 1 ms of target and 0.25 ms of draft a step."""

    granularity = Granularity.STEP

    def price(self, batch_view):
        p = Provenance(Method.ANALYTICAL, "stand-in")
        return StepCost(
            (CostTerm("roofline.t", 1e-3, p),),
            draft_terms=(CostTerm("roofline.d", 0.25e-3, p),),
        )

    def describe(self):
        return "stand-in"

    def least_output_step_s(self):
        return 0.0


def test_a_curve_answers_inside_its_hull_declared_naming_source_and_successor():
    cost = ExternalCurveBackend(read(document()), roofline()).price(decode(10))

    assert cost.seconds == pytest.approx(8.36e-3 + 10 * 0.281e-3, rel=1e-12)
    (term,) = cost.terms
    assert term.provenance.method is Method.DECLARED
    assert term.provenance.source == f"{NAME}:d"
    assert SOURCE["url"] in term.provenance.note
    assert "successor: a step grid measured on MI455X B0" in term.provenance.note
    assert cost.treatments == ("external curve d",)


def test_under_a_drafter_the_roofline_s_split_divides_the_answer():
    cost = ExternalCurveBackend(read(document()), Split()).price(decode(4))

    total = 8.36e-3 + 4 * 0.281e-3
    assert cost.target_seconds == pytest.approx(total * 0.8, rel=1e-12)
    assert cost.draft_seconds == pytest.approx(total * 0.2, rel=1e-12)
    assert SPLIT in cost.treatments


@pytest.mark.parametrize(
    "view,why",
    [
        (decode(3), "decode: requests below the curve's hull [4, 14]"),
        (decode(15), "decode: requests above the curve's hull [4, 14]"),
        (BatchView((RequestShape(512, 600, False),), produces_output=True), "no curve"),
    ],
)
def test_a_step_outside_the_hull_or_of_another_kind_falls_to_the_roofline_named(
    view, why
):
    first = ExternalCurveBackend(read(document()), roofline())
    with pytest.raises(CostRefused) as refused:
        first.price(view)
    assert why in str(refused.value)

    cost = StepFallbackBackend(first, roofline()).price(view)

    assert cost.seconds == roofline().price(view).seconds
    assert cost.fell_back and cost.refusals[0].source == NAME


class Declines(Split):
    """A first backend that declines every step."""

    def price(self, batch_view):
        raise CostRefused(batch_view, (Refusal("first", "declines every step"),))


def test_f1_step_fallback_raises_where_the_step_roofline_prices_a_drafter_part_at_0_s():
    """F1, a repro for ruling R12 (`StepFallbackBackend` is unchanged here):
    the step roofline prices a drafter's kind at 0 s on a step it runs
    nothing on, a middle prefill chunk, which samples nothing; a declined step
    there makes `StepFallbackBackend` state the decline on that 0-second term,
    and `CostTerm` raises, which ends a run's engine (a DSpark M3.1 run on
    MI455X B0 met it). `CurveFallback` prices the same step."""
    drafted = [
        Module("layers.0.proj", "gemm", (4096, 4096)),
        Module("draft.markov", "markov", (1024, 64, 8), draft=8),
    ]
    floor = StepRooflineBackend(MACHINE, drafted)
    middle = BatchView((RequestShape(512, 512, False),), produces_output=False)
    cost = floor.price(middle)
    assert [t.seconds for t in cost.draft_terms] == [0.0]

    with pytest.raises(ValueError, match="a refusal was priced at 0.0 s"):
        StepFallbackBackend(Declines(), floor).price(middle)

    priced = CurveFallback(Declines(), floor).price(middle)
    assert priced.seconds == cost.seconds and priced.fell_back


class ZeroDraftPart(Split):
    """A roofline stand-in pricing one of its draft parts at 0 s, as the
    roofline prices MiniMax-M3.1's DSpark markov head on gfx1250."""

    def price(self, batch_view):
        p = Provenance(Method.ANALYTICAL, "stand-in")
        return StepCost(
            (CostTerm("roofline.t", 1e-3, p),),
            treatments=("uniform routing",),
            draft_terms=(
                CostTerm("roofline.d", 0.25e-3, p),
                CostTerm("roofline.markov", 0.0, p),
            ),
        )


def test_a_declined_step_keeps_a_zero_second_roofline_part_and_its_treatments():
    floor = ZeroDraftPart()
    with pytest.raises(ValueError, match="a refusal was priced at 0.0 s"):
        StepFallbackBackend(ExternalCurveBackend(read(document()), floor), floor).price(
            decode(2)
        )

    cost = CurveFallback(ExternalCurveBackend(read(document()), floor), floor).price(
        decode(2)
    )

    assert cost.seconds == floor.price(decode(2)).seconds and cost.fell_back
    markov = cost.draft_terms[1]
    assert markov.seconds == 0.0 and not markov.provenance.refusals
    assert cost.terms[0].refusals[0].source == NAME
    assert cost.treatments == ("uniform routing",)


def test_a_points_form_interpolates_between_its_points_and_two_hulls_split_a_kind():
    low = curve(
        "low",
        form={"points": {"axis": "requests", "at": [[1, 7.7e-3], [3, 8.8e-3]]}},
        hull={"requests": [1, 3]},
    )
    backend = ExternalCurveBackend(read(document(low, curve())), roofline())

    assert backend.price(decode(1)).seconds == pytest.approx(7.7e-3, rel=1e-12)
    assert backend.price(decode(2)).seconds == pytest.approx(8.25e-3, rel=1e-12)
    assert backend.price(decode(4)).terms[0].name == "external.d"


def test_the_coordinates_read_a_rank_s_rows_and_context():
    linear = {
        "linear": {
            "intercept_s": 7.77e-3,
            "requests": 0.289e-3,
            "context_mtokens": 0.30e-3,
        }
    }
    hull = {"requests": [4, 32], "context_mtokens": [0, 2]}
    backend = ExternalCurveBackend(
        read(document(curve(form=linear, hull=hull))), roofline()
    )

    seconds = backend.price(decode(16, context=32_000)).seconds

    assert seconds == pytest.approx(
        7.77e-3 + 16 * 0.289e-3 + 0.512 * 0.30e-3, rel=1e-12
    )


def test_kinds():
    assert kind_of(decode(2)) == "decode"
    assert kind_of(decode(2, width=1)) == "decode"
    mixed_width = BatchView((RequestShape(8, 900, True), RequestShape(1, 900, True)))
    assert kind_of(mixed_width) is None
    one = (RequestShape(64, 64, False),)
    assert kind_of(BatchView(one, produces_output=True)) == "prefill_output"
    assert kind_of(BatchView(one, produces_output=False)) == "prefill_no_output"
    assert kind_of(BatchView(one)) is None
    assert kind_of(BatchView(one, produces_output=True, dp_dummy=True)) is None
    mixed = BatchView((RequestShape(8, 600, True), RequestShape(64, 64, False)))
    assert kind_of(mixed) is None
    with pytest.raises(CostRefused, match="a step of no curve kind"):
        ExternalCurveBackend(read(document()), roofline()).price(mixed)


@pytest.mark.parametrize(
    "broken,named",
    [
        ({"external_step_curves": 2, "curves": [curve()]}, "this reads 1"),
        (document(curve(source={**SOURCE, "url": ""})), "source states url"),
        (document(curve(successor=" ")), "successor is empty"),
        (document(curve(kind="mixed")), "kind 'mixed'"),
        (document(curve(value="mean")), "value 'mean'"),
        (document(curve(hull={"tokens": [1, 2]})), "the hull does not bound"),
        (document(curve(hull_origin={"requests": "guessed"})), "measured or 'assumed"),
        (
            document(
                curve(
                    form={"points": {"axis": "requests", "at": [[4, 1e-3], [8, 2e-3]]}},
                    hull={"requests": [4, 14]},
                )
            ),
            "interpolates only",
        ),
        (document(curve(), curve("e", hull={"requests": [14, 20]})), "hulls meet"),
        (document(curve(), curve("d")), "names a curve twice"),
        (
            document(curve(form={"linear": {"intercept_s": 1e-3, "rows": 1e-4}})),
            "'rows'",
        ),
    ],
)
def test_a_document_that_does_not_read_refuses_naming_the_field(broken, named):
    with pytest.raises(CurveRefusal, match=re.escape(named)):
        read(broken)


class Machine:
    def value(self, field):
        return {"device.arch": "gfx1250"}[field]


HELD = {
    "pd_side": None,
    "architecture": "X",
    "arch": "gfx1250",
    "tensor_parallel_size": 1,
    "data_parallel_size": 1,
    "pipeline_parallel_size": 1,
    "enable_dp_attention": False,
    "enable_expert_parallel": False,
    "moe_backend": None,
    "kv_cache_dtype": "fp8",
    "kv_cache_block_size": 16,
    "speculative": ["dspark", 7],
}


@pytest.fixture
def held(monkeypatch):
    facts = dict(HELD)
    monkeypatch.setattr(external_curves, "facts", lambda config, machine: facts)
    return facts


class Config:
    pipeline_parallel_size = 1


def test_without_the_key_or_a_curve_of_its_side_a_run_keeps_its_roofline(held):
    floor = roofline()
    assert external_curves.install({}, Config(), Machine(), floor, True) is floor

    other = curve(applies_to={**APPLIES, "pd_side": "D"})
    run = {KEY: document(other)}
    assert external_curves.install(run, Config(), Machine(), floor, True) is floor


def test_a_curve_of_this_side_installs_over_the_roofline(held):
    floor = roofline()
    run = {KEY: document(curve(applies_to={**APPLIES, "speculative": ["dspark", 7]}))}

    installed = external_curves.install(run, Config(), Machine(), floor, True)

    assert isinstance(installed, CurveFallback)
    assert isinstance(installed.first, ExternalCurveBackend)
    assert installed.roofline is floor and installed.first.roofline is floor


@pytest.mark.parametrize(
    "applies,run,alone,named",
    [
        (
            {"tensor_parallel_size": 4},
            {},
            True,
            "tensor_parallel_size 4 (this process: 1)",
        ),
        ({"speculative": ["dspark", 5]}, {}, True, "speculative ['dspark', 5]"),
        ({"gpus": 4}, {}, True, "states gpus"),
        ({}, {}, False, "names another backend"),
        ({}, {"host": {}}, True, "host laws charge host time"),
    ],
)
def test_a_curve_of_this_side_that_does_not_fit_the_process_refuses(
    held, applies, run, alone, named
):
    run = {**run, KEY: document(curve(applies_to={**APPLIES, **applies}))}
    with pytest.raises(ValueError, match=re.escape(named)):
        external_curves.install(run, Config(), Machine(), roofline(), alone)


def test_a_pipeline_stage_refuses_a_curve_of_its_side(held):
    stage = Config()
    stage.pipeline_parallel_size = 4
    run = {KEY: document()}
    with pytest.raises(ValueError, match="one pipeline stage"):
        external_curves.install(run, stage, Machine(), roofline(), True)


def test_run_runner_installs_the_roofline_alone_without_the_flag(monkeypatch, tmp_path):
    r = deployment(tmp_path)

    run = build(tmp_path, "--step-roofline")
    install(tmp_path, monkeypatch, run, r)

    assert KEY not in run
    assert type(r.compass_backend) is StepRooflineBackend


def test_run_runner_installs_this_process_s_curves_from_the_flag(monkeypatch, tmp_path):
    r = deployment(tmp_path)
    held = external_curves.facts(r.config, MachineSpec.from_mapping(DOCUMENT))
    mine = curve(applies_to={k: held[k] for k in ("pd_side", "arch", "speculative")})
    other = curve("p", applies_to={**APPLIES, "pd_side": "P"})
    path = tmp_path / "curves.json"
    path.write_text(json.dumps(document(mine, other)))

    run = build(tmp_path, "--step-roofline", "--external-curves", str(path))
    install(tmp_path, monkeypatch, run, r)

    assert run[KEY] == document(mine, other)
    assert isinstance(r.compass_backend, CurveFallback)
    assert isinstance(r.compass_backend.first, ExternalCurveBackend)
    assert [c.name for c in r.compass_backend.first.curves] == ["d"]


def test_the_flag_refuses_beside_another_backend_and_a_document_that_does_not_read(
    tmp_path,
):
    deployment(tmp_path)
    path = tmp_path / "curves.json"
    path.write_text(json.dumps(document()))
    with pytest.raises(ValueError, match="--step-roofline alone"):
        build(tmp_path, "--step-stub", str(path), "--external-curves", str(path))

    broken = copy.deepcopy(document())
    broken["curves"][0]["hull"] = {}
    path.write_text(json.dumps(broken))
    with pytest.raises(CurveRefusal, match="does not bound"):
        build(tmp_path, "--step-roofline", "--external-curves", str(path))
