# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The device schema names its vendor, pins software as one `{name: version}`
map and takes a pipeline stage's send terms under any carrier's name: every
device file validates with its vendor and composes with the committed readings
into a spec pinning the readings' stack as a map, keyed as before; each device
file's key, its stack in the file's own order, is pinned; a device of another
vendor, with no ROCm, aiter or RCCL field, validates, H100's datasheet among
them; an fp32 router gate is priced on each device file at its fp32 rate; and a
reader of a pin or a carrier the device does not state refuses it by name."""

import json
from pathlib import Path

import pytest

from compass.cost.artifacts import ArtifactStore, Key, Kind
from compass.cost.artifacts.keys import machine_platform, platform_of
from compass.cost.spec import MachineSpec, SpecRefusal
from compass.cost.spec.fit_device import _copies, assumed_entry
from compass.cost.spec.layers import ROOT, composed, datasheet
from compass.engines.atom.run import with_aiter
from compass.engines.atom.runner import pp_send
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import Module, StepRooflineBackend

DEVICES = sorted(p.stem for p in (ROOT / "devices").glob("*.json"))
MACHINES = Path(__file__).resolve().parent / "machines"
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
    vendor = "nvidia" if name == "h100" else "amd"
    assert datasheet(name).values["device.vendor"] == vendor
    # Another device takes MI355X's measured rates as its datasheet divides them.
    assumed = assumed_entry(ArtifactStore(tmp_path), "MI355X", "disabled")[1]
    machine = spec(name, READINGS if name == "mi355x" else assumed)

    assert machine.value("device.vendor") == vendor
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


#: Each device file's dense fp32 peak.
FP32 = {
    "h100": 6.7e13,
    "mi308x": 4.3e13,
    "mi355x": 1.573e14,
    "mi455x-a0": 3.15e14,
    "mi455x-b0": 3.15e14,
}


@pytest.mark.parametrize("name", DEVICES)
def test_an_fp32_router_gate_is_priced_at_each_device_files_fp32_rate(name, tmp_path):
    assumed = assumed_entry(ArtifactStore(tmp_path), "MI355X", "disabled")[1]
    machine = spec(name, assumed)
    # MiMo-V2.5-Pro's, 384 experts over a width of 6144: compute binds a prefill's.
    gate = Module("gate", "gemm", (384, 6144), "fp32", act="fp32")
    prefill = BatchView((RequestShape(8192, 8192, False),))

    seconds = StepRooflineBackend(machine, [gate]).price(prefill).seconds

    rate = FP32[name] * machine.value("device.compute.derate.fp32")
    assert seconds == pytest.approx(2 * 8192 * 384 * 6144 / rate)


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


ROCM = "rocm 7.2.4 / aiter {} / rccl 2.27.7"
#: Each device file's platform key, as its stack and the key's token: a
#: `compass/cost/devices` file composed with the committed readings (`spec`),
#: a `tests/compass/machines` spec as it stands.
KEYS = {
    "h100": (ROCM.format("41d4d8d7e"), "4f7762aaa7ba"),
    "mi308x": (ROCM.format("41d4d8d7e"), "5056acb57d9e"),
    "mi355x": (ROCM.format("41d4d8d7e"), "8f44fdb6fc43"),
    "mi455x-a0": (ROCM.format("41d4d8d7e"), "e900863e4239"),
    "mi455x-b0": (ROCM.format("41d4d8d7e"), "7632e8982e4a"),
    "machines/mi308x-node1": (ROCM.format("9205e1059"), "047f02b8ba44"),
    "machines/mi308x-node2": (ROCM.format("9205e1059"), "730528db7110"),
    "machines/mi355x-node3": (ROCM.format("41d4d8d7e"), "8f44fdb6fc43"),
    "machines/mi355x-node1": (ROCM.format("09d256420"), "a66c40f60ac4"),
    "machines/mi355x-node2": (ROCM.format("9205e1059"), "451ec25ae4b6"),
    "machines/mi455-a0": (
        "rocm 10.0.0 / aiter b6a9d0aeb / rccl 2.30.4",
        "c8dd2a9b9086",
    ),
    "machines/mi455-b0": (ROCM.format("9205e1059"), "d8abe604cca2"),
}


def test_every_device_file_has_its_key_pinned():
    machines = sorted(f"machines/{p.stem}" for p in MACHINES.glob("*.json"))
    assert sorted(KEYS) == sorted(DEVICES + machines)


@pytest.mark.parametrize("name", sorted(KEYS))
def test_each_device_file_keys_its_stack_in_the_files_order_as_before(name, tmp_path):
    if name.startswith("machines/"):
        document = json.loads((MACHINES.parent / f"{name}.json").read_text())
        machine = MachineSpec.from_mapping(document)
    else:
        assumed = assumed_entry(ArtifactStore(tmp_path), "MI355X", "disabled")[1]
        machine = spec(name, READINGS if name == "mi355x" else assumed)

    platform = machine_platform(machine)
    assert platform["software_stack"] == KEYS[name][0]
    assert Key.of(Kind.PLATFORM_READINGS, **platform).token() == KEYS[name][1]


def test_a_stack_keys_its_components_in_the_order_it_lists_them():
    stack = {"nccl": "2.21.5", "cuda": "12.8", "torch": "2.10.0"}
    platform = platform_of("H100 sm_90", stack, "disabled")
    assert platform["software_stack"] == "nccl 2.21.5 / cuda 12.8"
    assert platform["torch"] == "2.10.0"


def test_a_spec_whose_stack_pins_no_torch_refuses_its_platform_by_name():
    document = nvidia()
    del document["device"]["software_pinned_to"]["torch"]
    machine = MachineSpec.from_mapping(document)

    with pytest.raises(SpecRefusal, match="pins cuda and no `torch`"):
        machine_platform(machine)
