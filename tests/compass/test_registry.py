# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`build_backend` reads a run file by today's rules and builds, at each site
that builds a backend, the backend type and step cost the site's own
constructor gave for the same fixture; a run file's device time factor wraps
whatever the rules build; a run file carrying memory readings needs no store.
"""

import dataclasses
import json
from types import SimpleNamespace

import pytest
from test_backend_step_grid import B37, decode
from test_backend_step_linear import IN_HULL, STAGE1, _installed, law, view
from test_backend_step_roofline import LAYER, MACHINE, STACK
from test_law_file_readings import carried
from test_memory_readings import META_8B, READINGS
from test_op_graph import BENT, g
from test_run_step_grid import KEY, deployment, publish, run_file
from test_vertical_slice import _run_file
from test_work import SPEC

from compass.cost.deployment import Deployment
from compass.cost.device_time_factor import KEY as DEVICE_TIME_FACTOR
from compass.cost.device_time_factor import DeviceTimeFactorBackend
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.run import memory
from compass.pricing import (
    Parallelism,
    StepGridBackend,
    StepLinearBackend,
    StepLinearLaw,
    StepStubBackend,
    build_backend,
)
from compass.pricing.op.op_graph import OpGraphBackend
from compass.pricing.roofline.step_roofline import (
    DeferredStepRoofline,
    StepFallbackBackend,
    StepRooflineBackend,
)
from compass.pricing.step.calib import columns
from compass.pricing.step.calib.engine import Law

ROOFED = Deployment(machine=MACHINE, modules=STACK)


def same(built, base, views=IN_HULL):
    """`built` is `base`'s type and prices every one of `views` alike."""
    assert type(built) is type(base)
    for v in views:
        assert built.price(v).seconds == base.price(v).seconds


# --- the rules -------------------------------------------------------------


def test_one_key_builds_its_backend_alone():
    same(
        build_backend({"step_linear": law()}, ROOFED),
        StepLinearBackend(StepLinearLaw(law())),
    )


def test_step_roofline_alone_builds_the_roofline():
    same(
        build_backend({"step_roofline": True}, ROOFED),
        StepRooflineBackend(MACHINE, STACK),
        [view((1, 900, True))],
    )


def test_step_roofline_beside_a_key_falls_back_to_it():
    built = build_backend({"step_linear": law(), "step_roofline": True}, ROOFED)

    base = StepFallbackBackend(
        StepLinearBackend(StepLinearLaw(law())), StepRooflineBackend(MACHINE, STACK)
    )
    same(built, base)
    assert type(built.first) is StepLinearBackend
    assert type(built.roofline) is StepRooflineBackend


def test_only_a_roofline_alone_prices_a_producer_s_idle_group():
    producer = dataclasses.replace(ROOFED, side="P", dp=4, dp_attention=True)

    assert build_backend({"step_roofline": True}, producer).idle_group == 4
    beside = build_backend({"step_linear": law(), "step_roofline": True}, producer)
    assert beside.roofline.idle_group is None


@pytest.mark.parametrize(
    "run,named",
    [
        (
            {"step_linear": law(), "step_stub": dataclasses.asdict(STAGE1)},
            "step_stub and step_linear",
        ),
        ({}, "none"),
        ({"step_roofline": False}, "none"),
    ],
)
def test_two_keys_or_none_refuse_naming_them(run, named):
    with pytest.raises(ValueError, match=f"this one has {named}$"):
        build_backend(run, ROOFED)


def test_a_device_time_factor_wraps_whatever_the_rules_build():
    """On the decode side every step takes the decode factor; what callers read
    of the backend beside its price is the fallback's."""
    decoding = dataclasses.replace(ROOFED, side="D")
    base = {"step_linear": law(), "step_roofline": True}

    built = build_backend(base | {DEVICE_TIME_FACTOR: {"decode": 0.8}}, decoding)

    assert type(built) is DeviceTimeFactorBackend
    assert type(built.inner) is StepFallbackBackend
    assert type(built.first) is StepLinearBackend and built.roofline.idle_group is None
    unscaled = build_backend(base, decoding)
    for v in IN_HULL:
        assert built.price(v).seconds == pytest.approx(0.8 * unscaled.price(v).seconds)


def test_a_step_roofline_that_is_not_a_bool_refuses():
    with pytest.raises(TypeError, match="step_roofline is 'yes'; it is true"):
        build_backend({"step_roofline": "yes"}, ROOFED)


def test_the_runner_checks_the_rules_before_it_reads_its_engine(monkeypatch, tmp_path):
    """Two keys refuse as such, not as the missing store one of them reads."""
    r = deployment(tmp_path)
    run = json.loads(_run_file(tmp_path, op_graph=True).read_text())
    del run["store"]
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))

    with pytest.raises(ValueError, match="this one has step_stub and op_graph$"):
        compass_run.runner(r, META_8B)


# --- each site: the type and step cost its own constructor gave -------------


def test_the_runner_s_step_linear(monkeypatch, tmp_path):
    installed = _installed(monkeypatch, tmp_path, step_linear=law())

    same(installed, StepLinearBackend(StepLinearLaw(law())))


def test_the_runner_s_step_linear_under_a_device_time_factor(monkeypatch, tmp_path):
    """One server: a step with a prefill row takes the prefill factor."""
    factor = {DEVICE_TIME_FACTOR: {"prefill": 0.5}}
    installed = _installed(monkeypatch, tmp_path, step_linear=law(), **factor)

    assert type(installed) is DeviceTimeFactorBackend and installed.side is None
    base = StepLinearBackend(StepLinearLaw(law()))
    for v in IN_HULL:
        f = 0.5 if v.prefill else 1.0
        assert installed.price(v).seconds == pytest.approx(f * base.price(v).seconds)


def test_the_runner_s_step_stub(monkeypatch, tmp_path):
    spans = []
    span = compass_run._stage_span
    monkeypatch.setattr(
        compass_run, "_stage_span", lambda c: spans.append(span(c)) or spans[-1]
    )
    installed = _installed(monkeypatch, tmp_path, step_stub=dataclasses.asdict(STAGE1))

    start, end, share = spans[0]
    base = StepStubBackend(
        STAGE1,
        Parallelism(tp_size=1, pp_size=1),
        stack_layers=end - start,
        stage_share=share,
    )
    same(installed, base)


def test_the_runner_s_step_grid_with_the_roofline_below(monkeypatch, tmp_path):
    r = deployment(tmp_path)
    publish(tmp_path, r)
    run_file(tmp_path, monkeypatch)

    compass_run.runner(r, META_8B)

    assert type(r.compass_backend) is StepFallbackBackend
    assert type(r.compass_backend.first) is StepGridBackend
    assert type(r.compass_backend.roofline) is StepRooflineBackend
    # Rung 48's cell, as the base priced it.
    assert r.forward(decode(B37)).predicted_s == 8897.5e-6


def test_the_runner_s_op_graph(monkeypatch, tmp_path):
    def graphs(phase, *shape):
        return {"seq": [g(2, 64, 64)]} if phase == "decode" else None

    r = deployment(tmp_path)
    monkeypatch.setattr(compass_run, "_op_graphs", lambda *a, **k: graphs)
    monkeypatch.setattr(compass_run, "_price_list", lambda *a: BENT)
    run = {"store": str(tmp_path / "store"), "price_list": "bent"}

    built = compass_run.op_graph(run, r.config, SPEC)

    base = OpGraphBackend(SPEC, graphs, kv="bf16", price_list=BENT)
    same(built, base, [view((1, 2000, True), (1, 2000, True), rung=2)])


def test_the_least_output_step_of_a_law():
    least = StepLinearBackend(StepLinearLaw(law())).least_output_step_s()

    assert topology.least_output_step({"step_linear": law()}) == least


def test_the_bare_law_that_parity_and_accuracy_price_by():
    """`parity.recurrence` and `step.accuracy` build a law at `Deployment()`."""
    same(
        build_backend({"step_linear": law()}, Deployment()),
        StepLinearBackend(StepLinearLaw(law())),
    )


def test_calib_s_ones_at_a_dp_group():
    built = columns._ones("decode", tuple(columns.DECODE), None, (), None, dp=2)

    same(built, StepLinearBackend(built.law, dp=2), [view((1, 900, True))])


def test_calib_s_law_at_a_dp_group():
    step = Law(law(), None, dp=2)

    same(step.backend, StepLinearBackend(StepLinearLaw(step.params), dp=2))


def test_validate_bound_s_roofline():
    built = build_backend(
        {"step_roofline": True}, Deployment(machine=MACHINE, modules=LAYER)
    )

    same(
        built,
        StepRooflineBackend(MACHINE, LAYER),
        [view((1, 900, True), (1, 300, True))],
    )


def test_a_roofline_over_walked_modules_is_built_on_its_first_step():
    """validate's `_grid`: the walk is a costly meta build, taken only when the
    roofline prices a step or a stage's all-gather."""
    walks = []

    def walk():
        walks.append(1)
        return LAYER

    roofed = Deployment(machine=MACHINE, modules=walk, padded=False, tp=2, hidden=4096)
    built = build_backend({"step_linear": law(), "step_roofline": True}, roofed)

    assert type(built.roofline) is DeferredStepRoofline
    assert walks == []
    base = StepRooflineBackend(MACHINE, LAYER, padded=False, tp=2, hidden=4096)
    assert built.all_gather_s(8) == base.all_gather_s(8)
    v = view((1, 900, True), (1, 300, True))
    assert built.roofline.price(v).seconds == base.price(v).seconds
    assert walks == [1]


def test_a_run_file_s_step_grid_entry_naming_a_digest_is_checked(monkeypatch, tmp_path):
    """Only grading reads a bundle back unchecked, at `Deployment.grid_digest`."""
    entry = publish(tmp_path, deployment(tmp_path))
    grid = {"store": str(tmp_path / "store"), **KEY, "digest": entry.digest}
    run_file(tmp_path, monkeypatch, step_grid=grid)
    dp2 = SimpleNamespace(
        data_parallel_size=2, data_parallel_rank=0, pipeline_parallel_rank=0
    )

    with pytest.raises(ValueError, match="this run has data_parallel_size 2"):
        compass_run.runner(deployment(tmp_path, parallel_config=dp2), META_8B)


# --- a run file's memory readings need no store ------------------------------


def test_a_run_file_carrying_readings_needs_no_store(monkeypatch, tmp_path):
    r = deployment(tmp_path)
    run = json.loads(_run_file(tmp_path).read_text())
    del run["store"]
    run[memory.CARRIED] = carried(r)
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))

    compass_run.runner(r, META_8B)

    peak = {t.name: t for t in r.compass_readings.peak_torch.terms}
    assert peak["activations"].nbytes == READINGS[1]["activation_bytes"]
    assert peak["activations"].source.startswith("law.json's memory_readings")
