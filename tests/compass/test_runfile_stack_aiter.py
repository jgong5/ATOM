# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A prefill-decode run whose sides ran two aiter builds, as DeepSeek-V4.1-Flash's
c512 PD recipe mounts one aiter overlay on each. With `--stack` named and the
entries apart by aiter alone, the run reads the platform at `--stack`, and each
side's check and engine read its step linear law, host laws and memory readings
at the aiter its own step linear law states. Without `--stack`, with the
entries apart in more than aiter, in a run priced by no step linear law, whose
engines have no side's aiter to read at, or with the step roofline, which reads
the card's compute rates, the run refuses as before.

That holds only while a step linear engine reads none of the readings an
entry sets on the card, only its memory capacity, which the datasheet states,
and its links: a readings entry's FP4 GEMM rate can be aiter's.

The pair is `test_run_check_side`'s crs005 DPA8 pair less the readings it
carries, its decode side re-keyed to another aiter build. The store holds the
platform readings at the prefill side's stack, and each side's memory readings
at its own alone. A second pair, `test_drive_runfile_measured`'s, publishes each side's
laws as store entries at its own aiter build, which the run names by token.
"""

import argparse
import copy
import json
from unittest import mock

import pytest
from test_backend_step_linear import _installed, law, view
from test_drive_run import stub
from test_drive_runfile import build, install
from test_drive_runfile_measured import LAWS, PD_BOUNDS, as_side, published
from test_drive_runfile_measured import SIDES as ENGINES
from test_memory_readings import DOCUMENT, publish_readings
from test_run_check_side import (  # noqa: F401  the environment fixture
    COVERED,
    MACHINE,
    PAIR,
    SIDES,
    checked,
    environment,
    platform,
    side_args,
)
from test_run_lacking import lacked
from test_run_step_grid import NEW_KINDS, PLATFORM, deployment, host_laws_key

from compass.cost.artifacts import Kind, keyed_platform, machine_platform
from compass.cost.json_file import read_json
from compass.cost.spec import MachineSpec
from compass.cost.spec.fields import BY_PATH
from compass.cost.spec.layers import DATASHEET, stack_of
from compass.engines.atom import run as compass_run
from compass.engines.atom.drive import run as drive_run
from compass.engines.atom.drive import runfile
from compass.engines.atom.run import memory, step_grid
from compass.engines.atom.run.step_grid import keyed

#: Each side's aiter build: the prefill side's the pair's own.
AITERS = {"prefill": MACHINE["device"]["software_pinned_to"]["aiter"]}
AITERS["decode"] = "977531f13"
#: The stack the run reads the platform at, the prefill side's.
STACK = stack_of(read_json(PAIR["prefill"])["platform"])


def at_aiter(document: dict, aiter: str) -> dict:
    """The machine `document` at aiter build `aiter`."""
    document = copy.deepcopy(document)
    document["device"]["software_pinned_to"]["aiter"] = aiter
    return document


def machine(side: str) -> dict:
    """The pair's machine at `side`'s aiter build."""
    return at_aiter(MACHINE, AITERS[side])


def laws(tmp_path, rccl=None, flags=("--step-linear", "--host-laws")) -> list:
    """`deploy.sh run`'s law `flags` for the pair less its readings, each
    side's laws at its own aiter build, and with `rccl` the decode side's at
    that RCCL version too."""
    files = {}
    for side, path in PAIR.items():
        held = {k: v for k, v in read_json(path).items() if k != memory.LAW_MEMBER}
        text = json.dumps(held).replace(
            f"aiter {AITERS['prefill']}", f"aiter {AITERS[side]}"
        )
        if rccl and side == "decode":
            text = text.replace("rccl 2.27.7", f"rccl {rccl}")
        files[side] = tmp_path / f"{side}.json"
        files[side].write_text(text)
    return [w for f in flags for s in PAIR for w in (f, str(files[s]))]


def resolved(side: str, atom_args, monkeypatch):
    """`side`'s config as its engine resolves it, in the environment
    deploy.sh starts it in."""
    monkeypatch.setenv("AITER_LOG_LEVEL", "WARNING")
    simulated = drive_run.side_args(side, atom_args, drive_run.SIMULATED)
    return drive_run._config(simulated, "gfx950")


def built(tmp_path, side: str, atom_args, *flags) -> dict:
    """The pair's run file from `flags`, `atom_args` being `side`'s ATOM
    arguments, each side's as the pair's records ran."""
    parser = argparse.ArgumentParser()
    runfile.add_arguments(parser)
    args = parser.parse_args([*flags, *platform(tmp_path)])
    common = atom_args[: len(atom_args) - len(SIDES[side][0])]
    sides = [[*common, *SIDES[s][0]] for s in PAIR]
    return runfile.prefill_decode(args, *sides, "intra_node")


@pytest.mark.parametrize("side", list(PAIR))
def test_each_side_checks_its_laws_and_readings_at_its_own_aiter(
    tmp_path, monkeypatch, capsys, side
):
    atom_args = side_args(tmp_path, monkeypatch, side)
    flags = [*laws(tmp_path), *platform(tmp_path), "--stack", STACK]

    assert checked(flags, side, atom_args) == 1
    missing = "memory readings: missing"
    assert lacked(capsys.readouterr().out) == [*COVERED[side], missing]

    config = resolved(side, atom_args, monkeypatch)
    publish_readings(tmp_path / "store", config, machine(side))
    assert checked(flags, side, atom_args) == (1 if COVERED[side] else 0)
    assert lacked(capsys.readouterr().out) == COVERED[side]


@pytest.mark.parametrize("side", list(PAIR))
def test_the_pair_builds_and_each_engine_reads_its_own_side_s_laws(
    tmp_path, monkeypatch, side
):
    atom_args = side_args(tmp_path, monkeypatch, side)
    config = resolved(side, atom_args, monkeypatch)
    publish_readings(tmp_path / "store", config, machine(side))

    run = built(tmp_path, side, atom_args, *laws(tmp_path), "--stack", STACK)

    assert run[compass_run.AITER_BY_SIDE] is True
    pinned = run["machine"]["device"]["software_pinned_to"]
    assert pinned["aiter"] == AITERS["prefill"]
    # As the side's engine reads the run file (`run.runner`).
    for name in (compass_run.STEP_LINEAR, "host"):
        compass_run.pick_fitted(run, name, config)
    compass_run.refuse_unfitted_law(run, config)
    own = compass_run._machine(run)
    stack = machine_platform(own)["software_stack"]
    assert stack == run[compass_run.STEP_LINEAR]["platform"]["software_stack"]
    assert compass_run.aiter_of(stack) == AITERS[side]
    compass_run.refuse_unfitted_host(run["host"], config, machine_platform(own))
    memory.load(run["store"], config, own, 0)


@pytest.mark.parametrize("case", ["no-stack", "rccl", "stub", "roofline"])
def test_without_stack_apart_beyond_aiter_or_unpriced_by_a_step_law_it_refuses(
    tmp_path, monkeypatch, case
):
    atom_args = side_args(tmp_path, monkeypatch, "prefill")
    if case == "stub":
        flags = [*laws(tmp_path, flags=["--host-laws"]), "--step-stub", stub(tmp_path)]
    else:
        flags = laws(tmp_path, "2.28.0" if case == "rccl" else None)
    if case == "roofline":
        flags.append("--step-roofline")
    stack = [] if case == "no-stack" else ["--stack", STACK]

    with pytest.raises(ValueError, match="one run reads one platform"):
        built(tmp_path, "prefill", atom_args, *flags, *stack)


#: `test_drive_runfile_measured`'s pair's aiter builds: the prefill side's the suite
#: machine's.
ENTRY_AITERS = {"P": DOCUMENT["device"]["software_pinned_to"]["aiter"]}
ENTRY_AITERS["D"] = AITERS["decode"]


def store_pair(tmp_path, monkeypatch) -> dict:
    """`test_drive_runfile_measured.planted_pair` with each side's step linear law, host
    laws and memory readings published at its own aiter build: per side, its
    runner and its law's and host laws' tokens."""
    pair = {}
    for i, (name, side) in enumerate(ENGINES.items()):
        as_side(monkeypatch, side["env"])
        config = {k: v for k, v in side.items() if k != "env"}
        r = deployment(tmp_path, **PD_BOUNDS, **config)
        document = at_aiter(DOCUMENT, ENTRY_AITERS[name])
        spec = MachineSpec.from_mapping(document)
        publish_readings(tmp_path / "store", r.config, document)
        conditions = step_grid.conditions(r.config, spec)
        stated = keyed_platform(Kind.STEP_LINEAR_LAW, machine_platform(spec))
        engine = json.dumps(keyed(r.config), sort_keys=True)
        key = {**NEW_KINDS[Kind.STEP_LINEAR_LAW], **stated, "engine_config": engine}
        params = {**law(), "provenance": name, "platform": stated}
        fitted = published(
            tmp_path, r, Kind.STEP_LINEAR_LAW, key, params, conditions=conditions
        )
        hosted = keyed_platform(Kind.HOST_LAWS, machine_platform(spec))
        host = {**compass_run.host_key(r.config), **hosted}
        params = {"key": host, "laws": {**LAWS, "prefill": {"E": [i, 0, 0]}}}
        key = {**host_laws_key(r), **hosted}
        hosts = published(
            tmp_path, r, Kind.HOST_LAWS, key, params, conditions=conditions
        )
        pair[name] = (r, fitted.key.token(), hosts.key.token())
    return pair


def test_a_pair_of_store_entries_named_by_token_installs_each_side_s_own(
    tmp_path, monkeypatch
):
    pair = store_pair(tmp_path, monkeypatch)
    flags = [
        *("--step-linear", pair["P"][1], "--step-linear", pair["D"][1]),
        *("--host-laws", pair["P"][2], "--host-laws", pair["D"][2]),
    ]

    run = build(tmp_path, *flags, "--stack", stack_of(PLATFORM))

    assert run[compass_run.AITER_BY_SIDE] is True
    for i, (name, (r, _, _)) in enumerate(pair.items()):
        as_side(monkeypatch, ENGINES[name]["env"])
        install(tmp_path, monkeypatch, run, r)
        assert r.compass_backend.law.fitted_on == name
        assert r.compass_host.laws["prefill"] == {"E": [i, 0, 0]}


#: The pair's machine, a spec as a run file holds it.
SPEC = MachineSpec.from_mapping(MACHINE)


def _stack(spec) -> str:
    return machine_platform(spec)["software_stack"]


def test_with_aiter_pins_aiter_alone():
    pinned = compass_run.with_aiter(SPEC, AITERS["decode"])

    assert compass_run.aiter_of(_stack(pinned)) == AITERS["decode"]
    assert runfile.apart_by_aiter_alone({_stack(pinned), _stack(SPEC)})
    assert pinned.value("device.name") == SPEC.value("device.name")
    assert compass_run.aiter_of("rocm 7.2.4 / rccl 2.27.7") is None


def test_without_the_flag_or_a_picked_law_the_machine_is_the_runs():
    stack = _stack(compass_run.with_aiter(SPEC, AITERS["decode"]))
    law = {"platform": {"software_stack": stack}}
    run = {"machine": SPEC.echo(), compass_run.STEP_LINEAR: law}

    assert _stack(compass_run._machine(run)) == _stack(SPEC)
    run[compass_run.AITER_BY_SIDE] = True
    assert _stack(compass_run._machine(run)) == stack
    run[compass_run.STEP_LINEAR] = [law, law]
    assert _stack(compass_run._machine(run)) == _stack(SPEC)


def test_a_store_entry_apart_by_aiter_is_read_at_its_own_and_any_other_at_the_runs():
    own = _stack(compass_run.with_aiter(SPEC, AITERS["decode"]))

    assert _stack(runfile.at_own_aiter(SPEC, {"software_stack": own})) == own
    other = own.replace("rccl 2.27.7", "rccl 2.28.0")
    assert runfile.at_own_aiter(SPEC, {"software_stack": other}) is SPEC
    assert runfile.at_own_aiter(SPEC, {}) is SPEC


#: The readings an entry sets on the card, which `--stack` selects: every
#: device field but the datasheet's and the entry's key.
CARD_READINGS = {
    path
    for path in BY_PATH
    if path.startswith("device.")
    and path not in DATASHEET
    and path != "device.software_pinned_to"
    and path != "device.ptl"
}


class Recorded(dict):
    """A spec's values, recording into `read` each field a reader looks up."""

    def __init__(self, values, read: set):
        super().__init__(values)
        self.read = read

    def __getitem__(self, path):
        self.read.add(path)
        return super().__getitem__(path)

    def get(self, path, default=None):
        self.read.add(path)
        return super().get(path, default)

    def __contains__(self, path):
        self.read.add(path)
        return super().__contains__(path)


def test_a_step_linear_engine_reads_none_of_the_card_s_readings(monkeypatch, tmp_path):
    read = set()
    made, echo, install = MachineSpec.from_mapping, MachineSpec.echo, compass_run.runner

    def recorded(cls, document):
        return cls(Recorded(made(document).values, read))

    def runner(model_runner, tree):
        """`run.runner`, each spec it reads recording its reads, an echo none."""
        with (
            mock.patch.object(MachineSpec, "from_mapping", classmethod(recorded)),
            mock.patch.object(
                MachineSpec, "echo", lambda s: echo(MachineSpec(dict(s.values)))
            ),
        ):
            install(model_runner, tree)

    monkeypatch.setattr(compass_run, "runner", runner)
    backend = _installed(monkeypatch, tmp_path, step_linear=law())
    backend.price(view((40, 40, False)))

    assert "device.memory.capacity_bytes" in read
    assert read & CARD_READINGS == set()
