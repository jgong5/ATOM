# SPDX-License-Identifier: MIT
"""The fields the attainable-peak roofline reads: the bandwidth curve, the
kernel floor and one compute derate per format.

A curve that is not monotone in bytes, a single compute derate and an FP32 or
FP4 derate without its rate (or the reverse) are refused by name; the shipped
machine files read with every new field and its origin.
"""

import json
import pathlib

import pytest
from test_spec_schema import document, refusal_from

from compass.cost.spec import MachineSpec
from compass.cost.spec.layers import datasheet
from compass.cost.spec.rules import Rule

MACHINES = pathlib.Path(__file__).resolve().parents[2] / "tests/compass/machines"
CURVE = [[4096, 1.1e11], [1048576, 3.0e12], [4294967296, 6.4e12]]


def roofline_document():
    """The reference spec with every new field, FP32 and FP4 included."""
    written = document()
    written["device"]["memory"]["bandwidth_curve"] = CURVE
    written["device"]["kernel_floor_s"] = 2.0e-6
    written["device"]["compute"].update(fp32_flops=1.5e14, fp4_flops=1.0e16)
    written["device"]["compute"]["derate"].update(fp32=0.80, fp4=0.60)
    return written


def test_a_spec_with_the_new_fields_validates_and_echoes_them():
    written = roofline_document()
    spec = MachineSpec.from_mapping(written)
    assert spec.value("device.memory.bandwidth_curve") == tuple(CURVE)
    assert spec.value("device.kernel_floor_s") == 2.0e-6
    for fmt, derate in {"fp32": 0.80, "bf16": 0.70, "fp8": 0.70, "fp4": 0.60}.items():
        assert spec.value(f"device.compute.derate.{fmt}") == derate
    assert spec.echo() == written


@pytest.mark.parametrize(
    "curve",
    [
        [[4096, 2.0e11], [8192, 1.0e11]],
        [[8192, 1.0e11], [4096, 2.0e11]],
        [[4096, 1.0e11], [4096, 2.0e11]],
    ],
    ids=["falling-rate", "falling-bytes", "repeated-bytes"],
)
def test_a_curve_not_monotone_in_bytes_is_refused_by_name(curve):
    written = document()
    written["device"]["memory"]["bandwidth_curve"] = curve
    refusal = refusal_from(written)
    assert refusal.rule is Rule.SHAPE
    assert "`device.memory.bandwidth_curve` goes from" in refusal.what
    (size, rate), (more, then) = curve
    assert f"from {rate!r} B/s at {size} B to {then!r} B/s at {more} B" in refusal.what
    assert "not monotone in bytes" in refusal.what


@pytest.mark.parametrize(
    "curve", [[], [[4096]], [[4096, 0]], [[0, 1.0e11]], "4096:1e11"]
)
def test_a_curve_that_is_not_points_is_refused(curve):
    written = document()
    written["device"]["memory"]["bandwidth_curve"] = curve
    refusal = refusal_from(written)
    assert refusal.rule is Rule.SHAPE
    assert "`device.memory.bandwidth_curve" in refusal.what


def test_a_single_compute_derate_is_refused_by_name():
    written = document()
    written["device"]["compute"]["derate"] = 0.70
    refusal = refusal_from(written)
    assert refusal.rule is Rule.SHAPE
    assert "`device.compute.derate` holds 0.7" in refusal.what


@pytest.mark.parametrize("fmt", ["fp32", "fp4"])
def test_a_compute_rate_without_its_formats_derate_is_refused(fmt):
    written = roofline_document()
    del written["device"]["compute"]["derate"][fmt]
    refusal = refusal_from(written)
    assert refusal.rule is Rule.DERATE
    assert refusal.what.startswith(f"`device.compute.derate.{fmt}` is missing")


@pytest.mark.parametrize("fmt", ["fp32", "fp4"])
def test_a_derate_without_its_formats_rate_is_refused(fmt):
    written = document()
    written["device"]["compute"]["derate"][fmt] = 0.60
    refusal = refusal_from(written)
    assert refusal.rule is Rule.DERATE
    assert f"`device.compute.{fmt}_flops`, the peak it derates, is not" in refusal.what


@pytest.mark.parametrize("machine", sorted(p.stem for p in MACHINES.glob("*.json")))
def test_each_machine_file_reads_the_new_fields_with_their_origins(machine):
    spec = MachineSpec.from_mapping(
        json.loads((MACHINES / f"{machine}.json").read_text())
    )
    sheet = datasheet(machine.split("-node")[0].replace("mi455", "mi455x")).values
    if peak := spec.values.get("device.compute.fp32_flops"):
        assert peak == sheet["device.compute.fp32_flops"]
    formats = ["bf16", "fp8"]
    for fmt in "fp32", "fp4":
        if f"device.compute.{fmt}_flops" in spec.values:
            formats.append(fmt)
    paths = [f"device.compute.derate.{fmt}" for fmt in formats] + [
        "device.memory.bandwidth_curve",
        "device.kernel_floor_s",
    ]
    # The first MI308X's, the MI355X nodes' and MI455 A0's are probed
    # readings but for fp32, which none has probed; the others are still assumed.
    probed = (
        "mi308x-node1",
        "mi355x-node2",
        "mi355x-node3",
        "mi355x-node1",
        "mi455-a0",
    )
    for path in paths:
        read = machine in probed and not path.endswith("fp32")
        origin = "probed" if read else "assumed"
        assert spec.value(path)
        assert spec.origin(path)["origin"] == origin
