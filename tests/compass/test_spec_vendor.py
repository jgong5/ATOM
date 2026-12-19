# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The device schema names its vendor, pins software as one `{name: version}`
map and takes a pipeline stage's send terms under any carrier's name: every
device file validates with its vendor and composes with the committed readings
into a spec pinning the readings' stack as a map, keyed as before; a device of
another vendor, with no ROCm, aiter or RCCL field, validates; and a reader of a
pin or a carrier the device does not state refuses it by name."""

import pytest

from compass.cost.artifacts import ArtifactStore
from compass.cost.artifacts.keys import machine_platform
from compass.cost.spec import MachineSpec, SpecRefusal
from compass.cost.spec.fit_device import _copies, assumed_entry
from compass.cost.spec.layers import ROOT, composed, datasheet
from compass.engines.atom.run import with_aiter
from compass.engines.atom.runner import pp_send

DEVICES = sorted(p.stem for p in (ROOT / "devices").glob("*.json"))
#: The one committed readings entry, MI355X's at ROCm 7.2.4.
KEY, READINGS = next(iter(_copies().items()))
PP = "interconnect.intra_node.pp"


def spec(name: str, readings: dict = READINGS) -> MachineSpec:
    return composed(datasheet(name), KEY, readings)


def nvidia() -> dict:
    """MI355X's composed spec as an H100's: its vendor, name, arch, capability
    and stack, and the rccl carrier's terms as NCCL's."""
    document = spec("mi355x").echo()
    document["device"] |= {
        "vendor": "nvidia",
        "name": "H100",
        "arch": "sm_90",
        "product_name": "NVIDIA H100 80GB HBM3",
        "capability": [9, 0],
        "software_pinned_to": {"cuda": "12.8", "torch": "2.10.0"},
    }
    del document["device"]["properties"]
    intra = document["interconnect"]["intra_node"]
    intra["pp"] = {"nccl": intra["pp"]["rccl"]}
    return document


@pytest.mark.parametrize("name", DEVICES)
def test_each_device_file_validates_with_its_vendor_and_pins_its_stack_as_a_map(
    name, tmp_path
):
    assert datasheet(name).values["device.vendor"] == "amd"
    # Another device takes MI355X's measured rates as its datasheet divides them.
    assumed = assumed_entry(ArtifactStore(tmp_path), "MI355X", "disabled")[1]
    machine = spec(name, READINGS if name == "mi355x" else assumed)

    assert machine.value("device.vendor") == "amd"
    assert machine.value("device.software_pinned_to") == {
        "rocm": "7.2.4",
        "aiter": "41d4d8d7e",
        "rccl": "2.27.7",
        "torch": KEY.values["torch"],
    }
    # Keyed as every artifact at this stack was before the map.
    platform = machine_platform(machine)
    assert platform["software_stack"] == KEY.values["software_stack"]
    assert platform["torch"] == KEY.values["torch"]
    assert MachineSpec.from_mapping(machine.echo()) == machine


def test_a_device_with_no_rocm_aiter_or_rccl_field_validates_and_keys_its_own_stack():
    machine = MachineSpec.from_mapping(nvidia())

    assert machine.value("device.vendor") == "nvidia"
    assert machine.value("device.capability") == (9, 0)
    stated = spec("mi355x").value(f"{PP}.rccl.latency_s")
    assert machine.value(f"{PP}.nccl.latency_s") == stated
    assert machine_platform(machine)["software_stack"] == "cuda 12.8"
    assert MachineSpec.from_mapping(machine.echo()) == machine


@pytest.mark.parametrize(
    "path, value",
    [
        (("device", "vendor"), "intel"),
        (("device", "software_pinned_to"), {}),
        (("device", "software_pinned_to"), {"cuda": ""}),
        (("device", "capability"), [9]),
        (("interconnect", "intra_node", "pp", "nccl", "wake"), 1.0),
    ],
)
def test_a_vendor_an_empty_stack_a_capability_or_a_carrier_term_off_the_schema_refuses(
    path, value
):
    document = nvidia()
    node = document
    for block in path[:-1]:
        node = node[block]
    node[path[-1]] = value

    with pytest.raises(SpecRefusal, match=".".join(path)):
        MachineSpec.from_mapping(document)


def test_with_aiter_refuses_a_device_whose_stack_pins_no_aiter_by_name():
    with pytest.raises(SpecRefusal, match="no `aiter`"):
        with_aiter(MachineSpec.from_mapping(nvidia()), "9205e1059")

    pinned = with_aiter(spec("mi355x"), "9205e1059").value("device.software_pinned_to")
    assert pinned["aiter"] == "9205e1059" and pinned["rocm"] == "7.2.4"


def test_a_pp_run_refuses_a_device_without_its_carrier_by_name():
    with pytest.raises(SpecRefusal, match=rf"`{PP}\.rccl\.eager_threshold_bytes`"):
        pp_send.carrier_models(MachineSpec.from_mapping(nvidia()))

    assert set(pp_send.carrier_models(spec("mi355x"))) == {"rccl", "gloo"}
