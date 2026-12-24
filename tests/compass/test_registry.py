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

import installed_run
import pytest
from installed_run import _installed, _run_file
from test_backend_step_stub import decode, prefill
from test_memory_readings import META_8B, READINGS, with_readings
from test_work import SPEC as MACHINE

from compass.cost.artifacts import member_name
from compass.cost.deployment import Deployment
from compass.cost.device_time_factor import KEY as DEVICE_TIME_FACTOR
from compass.cost.device_time_factor import DeviceTimeFactorBackend
from compass.cost.spec import MachineSpec
from compass.engines.atom import run as compass_run
from compass.engines.atom.run import memory
from compass.pricing import (
    BUILDERS,
    BatchView,
    Coefficients,
    Parallelism,
    StepStubBackend,
    build_backend,
)
from compass.pricing.roofline.step_roofline import (
    DeferredStepRoofline,
    Module,
    StepFallbackBackend,
    StepRooflineBackend,
)

STACK = [Module("proj", "gemm", (4096, 4096))]
#: One TP2 dense layer.
LAYER = [
    Module("o_proj", "gemm", (4096, 2048), ranks=2),
    Module("norm", "norm", (4096,), ranks=2, fused=True),
    Module("attn", "attention", (16, 4, 128)),
]
ROOFED = Deployment(machine=MACHINE, modules=STACK, stack_layers=1)
#: Other than the defaults, so a price shows they were read.
STUB = Coefficients(prefill_step=3e-3, decode_step=5e-3)
STUBBED = {"step_stub": dataclasses.asdict(STUB)}
DECODE = BatchView((decode(900), decode(300)))
VIEWS = [BatchView((prefill(40),)), BatchView((prefill(7), prefill(300))), DECODE]


def same(built, base, views=VIEWS):
    """`built` is `base`'s type and prices every one of `views` alike."""
    assert type(built) is type(base)
    for v in views:
        assert built.price(v).seconds == base.price(v).seconds


# --- the rules -------------------------------------------------------------


def test_one_key_builds_its_backend_alone():
    same(
        build_backend(STUBBED, ROOFED),
        StepStubBackend(STUB),
    )


def test_step_roofline_alone_builds_the_roofline():
    same(
        build_backend({"step_roofline": True}, ROOFED),
        StepRooflineBackend(MACHINE, STACK),
    )


def test_step_roofline_beside_a_key_falls_back_to_it():
    built = build_backend(STUBBED | {"step_roofline": True}, ROOFED)

    base = StepFallbackBackend(
        StepStubBackend(STUB), StepRooflineBackend(MACHINE, STACK)
    )
    same(built, base)
    assert type(built.first) is StepStubBackend
    assert type(built.roofline) is StepRooflineBackend


def test_only_a_roofline_alone_prices_a_producer_s_idle_group():
    producer = dataclasses.replace(ROOFED, side="P", dp=4, dp_attention=True)

    assert build_backend({"step_roofline": True}, producer).idle_group == 4
    beside = build_backend(STUBBED | {"step_roofline": True}, producer)
    assert beside.roofline.idle_group is None


@pytest.mark.parametrize(
    "run,named",
    [
        (STUBBED | {"another": {}}, "step_stub and another"),
        ({}, "none"),
        ({"step_roofline": False}, "none"),
    ],
)
def test_two_keys_or_none_refuse_naming_them(monkeypatch, run, named):
    monkeypatch.setitem(BUILDERS, "another", None)
    with pytest.raises(ValueError, match=f"this one has {named}$"):
        build_backend(run, ROOFED)


def test_a_device_time_factor_wraps_whatever_the_rules_build():
    """On the decode side every step takes the decode factor; what callers read
    of the backend beside its price is the fallback's."""
    decoding = dataclasses.replace(ROOFED, side="D")
    base = STUBBED | {"step_roofline": True}

    built = build_backend(base | {DEVICE_TIME_FACTOR: {"decode": 0.8}}, decoding)

    assert type(built) is DeviceTimeFactorBackend
    assert type(built.inner) is StepFallbackBackend
    assert type(built.first) is StepStubBackend and built.roofline.idle_group is None
    unscaled = build_backend(base, decoding)
    for v in VIEWS:
        assert built.price(v).seconds == pytest.approx(0.8 * unscaled.price(v).seconds)


def test_a_step_roofline_that_is_not_a_bool_refuses():
    with pytest.raises(TypeError, match="step_roofline is 'yes'; it is true"):
        build_backend({"step_roofline": "yes"}, ROOFED)


def test_the_runner_checks_the_rules_before_it_reads_its_engine(monkeypatch, tmp_path):
    """Two keys refuse as such, not as the missing store a run reads, before
    the runner reads what this engine does not state."""
    monkeypatch.setitem(BUILDERS, "another", None)
    config = SimpleNamespace(tensor_parallel_size=1)
    run = json.loads(_run_file(tmp_path, another={}).read_text())
    del run["store"]
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))

    with pytest.raises(ValueError, match="this one has step_stub and another$"):
        compass_run.runner(SimpleNamespace(config=config), META_8B)


# --- each site: the type and step cost its own constructor gave -------------


def test_the_runner_s_step_stub_under_a_device_time_factor(monkeypatch, tmp_path):
    """One server: a step with a prefill row takes the prefill factor."""
    factor = {DEVICE_TIME_FACTOR: {"prefill": 0.5}}
    run = {"eager": True, **STUBBED}
    installed = _installed(monkeypatch, tmp_path, **run, **factor).compass_backend

    assert type(installed) is DeviceTimeFactorBackend and installed.side is None
    base = installed.inner
    for v in VIEWS:
        f = 0.5 if v.prefill else 1.0
        assert installed.price(v).seconds == pytest.approx(f * base.price(v).seconds)


def test_the_runner_s_step_stub(monkeypatch, tmp_path):
    spans = []
    span = compass_run._stage_span
    monkeypatch.setattr(
        compass_run, "_stage_span", lambda c: spans.append(span(c)) or spans[-1]
    )
    installed = _installed(monkeypatch, tmp_path, eager=True, **STUBBED).compass_backend

    start, end, share = spans[0]
    base = StepStubBackend(
        STUB,
        Parallelism(tp_size=1, pp_size=1),
        stack_layers=end - start,
        stage_share=share,
    )
    same(installed, base)
    assert installed.stack_layers == base.stack_layers


def test_validate_bound_s_roofline():
    built = build_backend(
        {"step_roofline": True}, Deployment(machine=MACHINE, modules=LAYER)
    )

    same(
        built,
        StepRooflineBackend(MACHINE, LAYER),
    )


def test_a_roofline_over_walked_modules_is_built_on_its_first_step():
    """validate's `_grid`: the walk is a costly meta build, taken only when the
    roofline prices a step or a stage's all-gather."""
    walks = []

    def walk():
        walks.append(1)
        return LAYER

    roofed = Deployment(
        machine=MACHINE, modules=walk, stack_layers=1, padded=False, tp=2, hidden=4096
    )
    built = build_backend(STUBBED | {"step_roofline": True}, roofed)

    assert type(built.roofline) is DeferredStepRoofline
    assert walks == []
    base = StepRooflineBackend(MACHINE, LAYER, padded=False, tp=2, hidden=4096)
    assert built.roofline.all_gather_s(8) == base.all_gather_s(8)
    assert built.roofline.price(DECODE).seconds == base.price(DECODE).seconds
    assert walks == [1]


# --- a run file's memory readings need no store ------------------------------


def test_a_run_file_carrying_readings_needs_no_store(monkeypatch, tmp_path):
    def carry(runner, store, values, document):
        """The entry's readings in the run file, as a law file carries them."""
        with_readings(runner, store, None, document)
        config, path = runner.config, tmp_path / "run.json"
        key = memory.key_of(config, MachineSpec.from_mapping(document)).values
        name = member_name(memory.STEM, memory.coords(config, 0), memory.EXTENSION)
        law = {
            memory.LAW_MEMBER: {
                "key": key,
                "members": {name: values | {"assumed": "taken elsewhere"}},
            },
            "host": {"key": {"atom": compass_run.atom_digest()}},
        }
        run = json.loads(path.read_text())
        del run["store"]
        run[memory.CARRIED] = [memory.carried_by(law, "law.json")]
        path.write_text(json.dumps(run))

    monkeypatch.setattr(installed_run, "with_readings", carry)
    r = _installed(monkeypatch, tmp_path, eager=True)

    peak = {t.name: t for t in r.compass_readings.peak_torch.terms}
    assert peak["activations"].nbytes == READINGS[1]["activation_bytes"]
    assert peak["activations"].source.startswith("law.json's memory_readings")
