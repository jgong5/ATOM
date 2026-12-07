# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run whose entries state stacks that differ in their aiter build alone
reads the platform at the `--stack` it names; any other difference refuses."""

from types import SimpleNamespace

import pytest

from atom.compass.drive import runfile

P = "rocm 7.2.4 / aiter 00b279ca3 / rccl 2.27.7 / torch 2.10.0"
D = "rocm 7.2.4 / aiter 977531f13 / rccl 2.27.7 / torch 2.10.0"
RCCL = "rocm 7.2.4 / aiter 977531f13 / rccl 2.28.0 / torch 2.10.0"


def _spec(monkeypatch, stated, stack):
    monkeypatch.setattr(runfile, "_stacks", lambda args, store: stated)
    monkeypatch.setattr(runfile, "compose", lambda dev, store, ptl, st, net: st)
    args = SimpleNamespace(network=None, stack=stack, device="mi355x", ptl="disabled")
    return runfile.spec(args, store=None)


def test_a_prefill_and_decode_on_two_aiter_builds_read_the_named_stack(monkeypatch):
    assert _spec(monkeypatch, {"p": P, "d": D}, D) == D


def test_two_aiter_builds_without_a_named_stack_refuse(monkeypatch):
    with pytest.raises(ValueError, match="one run reads one platform"):
        _spec(monkeypatch, {"p": P, "d": D}, None)


def test_stacks_that_differ_beyond_aiter_refuse(monkeypatch):
    with pytest.raises(ValueError, match="one run reads one platform"):
        _spec(monkeypatch, {"p": P, "d": RCCL}, D)


def test_one_stack_reads_it(monkeypatch):
    assert _spec(monkeypatch, {"p": D, "d": D}, None) == D


# An engine of such a run reads its laws and memory readings at its own aiter.
import json  # noqa: E402
import pathlib  # noqa: E402

from atom.compass import run as compass_run  # noqa: E402
from atom.compass.artifacts import machine_platform  # noqa: E402
from atom.compass.spec import MachineSpec  # noqa: E402

TREE = pathlib.Path(__file__).resolve().parents[2]
MACHINE = MachineSpec.from_mapping(
    json.loads((TREE / "tests/compass/machines/mi308x-hjbog39.json").read_text())
)


def _stack(machine):
    return machine_platform(machine)["software_stack"]


def test_aiter_of_reads_the_aiter_part():
    assert compass_run.aiter_of(P) == "00b279ca3"
    assert compass_run.aiter_of("rocm 7.2.4 / rccl 2.27.7") is None


def test_with_aiter_pins_aiter_alone():
    pinned = compass_run.with_aiter(MACHINE, "00b279ca3")
    assert compass_run.aiter_of(_stack(pinned)) == "00b279ca3"
    assert runfile.apart_by_aiter_alone({_stack(pinned), _stack(MACHINE)})
    assert pinned.value("device.name") == MACHINE.value("device.name")


def _run(law, flag=True):
    run = {"machine": MACHINE.echo(), compass_run.STEP_LINEAR: law}
    if flag:
        run[compass_run.AITER_BY_SIDE] = True
    return run


def test_an_engine_reads_its_machine_at_its_laws_aiter():
    stack = compass_run.with_aiter(MACHINE, "00b279ca3")
    law = {"platform": {"software_stack": _stack(stack)}}
    assert compass_run.aiter_of(_stack(compass_run._machine(_run(law)))) == "00b279ca3"


def test_without_the_flag_or_a_picked_law_the_machine_is_the_runs():
    law = {"platform": {"software_stack": _stack(compass_run.with_aiter(MACHINE, "x"))}}
    assert _stack(compass_run._machine(_run(law, flag=False))) == _stack(MACHINE)
    assert _stack(compass_run._machine(_run([law, law]))) == _stack(MACHINE)


def test_an_entry_apart_by_aiter_is_read_at_its_own_and_any_other_at_the_runs():
    own = _stack(compass_run.with_aiter(MACHINE, "00b279ca3"))
    read = runfile.at_own_aiter(MACHINE, {"software_stack": own})
    assert _stack(read) == own
    other = own.replace("rocm ", "rocm 0")
    assert runfile.at_own_aiter(MACHINE, {"software_stack": other}) is MACHINE
    assert runfile.at_own_aiter(MACHINE, {}) is MACHINE
