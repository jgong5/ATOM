# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What Compass reads of an engine is its adapter, `compass.engines.adapter`.

ATOM's states every part, and its topology is the one `compass.engines.topology`
gives each recorded run file; reading only the topology builds no adapter and
loads no `atom` module. On a device of a vendor ATOM does not build for, the
run file states the arch ATOM builds at, `build_arch`, which aiter's probes
answer while the model builds and the run's summary reports.
"""

import dataclasses
import importlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
from test_memory_readings import DOCUMENT
from test_weights_meta_build import CHIP_INFO, _probe

import compass.engines
from compass.core import clock_transport
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.core.runfile import ENV
from compass.engines import EngineAdapter, adapter
from compass.engines.atom import features, run, topology
from compass.engines.atom.clock_modules import CLOCK_MODULES
from compass.engines.atom.runner.overrides import RunnerRefusal, simulated_arch
from tests.compass.core.test_topology import CASES, state

HERE = Path(__file__).resolve().parent
NVIDIA = DOCUMENT | {"device": DOCUMENT["device"] | {"vendor": "nvidia"}}


def test_atom_s_adapter_states_every_part_and_the_topology_each_run_file_gets(
    monkeypatch,
):
    atom = adapter("atom")
    assert isinstance(atom, EngineAdapter) and atom.name == "atom"
    assert all(getattr(atom, f.name) is not None for f in dataclasses.fields(atom))
    assert atom.clock_modules is CLOCK_MODULES
    assert atom.features is features.REGISTRY
    assert atom.topology is topology.topology
    for case in CASES:
        with monkeypatch.context() as m:
            for name, value in case["env"].items():
                m.setenv(name, value)
            got = _outcome(atom.topology, case["run"])
            assert got == _outcome(compass.engines.topology, case["run"])


def _outcome(read, run: dict):
    """The state of the table `read` gives `run`, or the error it raises."""
    try:
        return state(*read(run))
    except Exception as e:  # noqa: BLE001 - recorded refusals are of any type
        return [type(e).__name__, str(e)]


def test_an_adapter_missing_a_part_refuses_to_construct():
    atom = adapter("atom")
    parts = {
        f.name: getattr(atom, f.name)
        for f in dataclasses.fields(atom)
        if f.default is dataclasses.MISSING
    }
    for name in parts:
        with pytest.raises(TypeError, match=name):
            EngineAdapter(**{k: v for k, v in parts.items() if k != name})


#: Reads the topology of the run file in argv[1] in a fresh interpreter, and
#: prints every ``atom`` module then loaded, and whether ATOM's adapter is built and
#: an LP's runtime is loaded.
READS = """
import json, sys
import compass.engines
compass.engines.topology(json.loads(sys.argv[1]))
print(json.dumps([
    sorted(m for m in sys.modules if m.partition(".")[0] == "atom"),
    "ADAPTER" in vars(sys.modules["compass.engines.atom"]),
    "compass.core.runtime" in sys.modules,
]))
"""


def test_reading_the_topology_builds_no_adapter_and_loads_no_atom_module():
    out = subprocess.run(
        [sys.executable, "-c", READS, json.dumps(CASES[0]["run"])],
        cwd=HERE.parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout) == [[], False, False]


@pytest.mark.parametrize(
    "engine, lp", [("atom", "engine"), ("vllm", "engine"), ("sglang", "scheduler")]
)
def test_an_lps_runtime_is_connected_and_installed_with_its_engines_channels(
    engine, lp, monkeypatch
):
    class Own(clock.LPRuntime):
        pass

    lp, endpoint, reached = LpId(lp), "tcp://127.0.0.1:1", []
    run_file = CASES[0]["run"] | {"engine": engine, "clock_endpoint": endpoint}
    module = importlib.import_module(f"compass.engines.{engine}.topology")
    for name in ("connect", "connect_here"):
        reach = lambda *args, name=name: reached.append((name, *args))
        monkeypatch.setattr(clock_transport, name, reach)
    monkeypatch.setattr(clock, "_installed", None)

    for cls, given in [
        (clock.LPRuntime, {}),
        (Own, {"member": "dp1", "cls": Own, "here": True}),
    ]:
        rt = compass.engines.runtime(lp, run_file, **given)
        assert clock.installed() is rt and type(rt) is cls and rt.me == lp
        assert state(rt.table, None) == state(module.topology(run_file)[0], None)
    assert reached == [
        ("connect", lp, endpoint, None),
        ("connect_here", lp, endpoint, "dp1"),
    ]


def _run_file(monkeypatch, tmp_path, machine, **stated) -> dict:
    """A run file on `machine` with `stated`, named in the environment, and
    an aiter whose probe answers the host's gfx950 loaded."""
    run_file = {"bound_s": 10.0, "machine": machine} | stated
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run_file))
    monkeypatch.setenv(ENV, str(path))
    chip = types.ModuleType(CHIP_INFO)
    chip.get_gfx = _probe("get_gfx", "gfx950")
    monkeypatch.setitem(sys.modules, CHIP_INFO, chip)
    return run_file


def test_on_a_device_atom_does_not_build_for_it_builds_at_the_stated_arch(
    monkeypatch, tmp_path
):
    run_file = _run_file(monkeypatch, tmp_path, NVIDIA, build_arch="gfx942")
    with simulated_arch():
        assert sys.modules[CHIP_INFO].get_gfx() == "gfx942"
    assert sys.modules[CHIP_INFO].get_gfx() == "gfx950"
    assert run.configuration(run_file)["build_arch"] == "gfx942"


@pytest.mark.parametrize(
    "machine, stated",
    [(NVIDIA, {}), (NVIDIA, {"build_arch": ""}), (DOCUMENT, {"build_arch": "gfx942"})],
    ids=["unstated", "empty", "on_amd"],
)
def test_a_build_arch_missing_or_moot_refuses_the_run_by_name(
    machine, stated, monkeypatch, tmp_path
):
    _run_file(monkeypatch, tmp_path, machine, **stated)
    with pytest.raises(RunnerRefusal, match="build_arch"), simulated_arch():
        pass
