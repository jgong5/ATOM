# SPDX-License-Identifier: MIT
"""The hop between two nodes of a scale-up domain, `interconnect.intra_domain`:
MI455X's UALoE fabric joins 72 GPUs across trays of 4, and the 455 line
measured 2.0 us one way inside a tray and 6.2 to 7.9 us across trays.

A collective whose group spans nodes rides it: a TP8 group over two trays pays
its latency and sends its bytes at its rate, a TP4 group inside one tray the
node's own; a spec that does not state it prices every collective as it did,
float for float, and reads no field it did not. The block is stated whole on
a domain wider than its node, or refused naming the field it lacks, as is a
price that reads a field the spec does not state; a step term names the
assumed hop its collective rode.
"""

import copy
import json
from pathlib import Path

import pytest

from atom.compass.backends import BatchView, CostRefused, RequestShape
from atom.compass.backends.step_roofline import Module, StepRooflineBackend, _reads
from atom.compass.backends.work import (
    Collective,
    Work,
    all_to_all,
    allgather,
    allreduce,
    gemm,
    parts,
    price,
)
from atom.compass.spec import MachineSpec, SpecRefusal
from atom.compass.spec.rules import Rule

MACHINES = Path(__file__).resolve().parent / "machines"
B0 = json.loads((MACHINES / "mi455-b0.json").read_text())
DOMAIN = "interconnect.intra_domain"
NODE = "interconnect.intra_node"
#: The 455 line's cross-tray latency and pair rate over the datasheet's.
LATENCY, DERATE, PEAK = 7.05e-6, 0.58833, 1.8e12
#: One K3.1 decode all-reduce: 64 rows of a 7168-wide bf16 hidden state.
NBYTES = 64 * 7168 * 2
#: Its 64 rows decoding, each over 4096 tokens.
DECODE = BatchView((RequestShape(1, 4096, True),) * 64, produces_output=True)


def with_hop(document=B0, **leaves):
    """`document` stating the hop between its domain's nodes: `leaves` of
    the latency, the peak and the derate, by default all three, the peak a
    datasheet's and the others assumed."""
    leaves = leaves or {
        "link_latency_s": LATENCY,
        "link_bandwidth_bytes_per_s": PEAK,
        "derate": DERATE,
    }
    written = copy.deepcopy(document)
    written["interconnect"]["intra_domain"] = dict(leaves)
    origins = written["provenance"].get("origins")
    if origins is not None:
        for leaf in leaves:
            peak = leaf == "link_bandwidth_bytes_per_s"
            origins[f"{DOMAIN}.{leaf}"] = {"origin": "datasheet" if peak else "assumed"}
    return written


def spec_with_hop(**leaves) -> MachineSpec:
    return MachineSpec.from_mapping(with_hop(**leaves))


def legacy(c: Collective, machine) -> tuple[float, float]:
    """`_comm_seconds` as it stood before the hop between nodes, verbatim."""
    link = "interconnect.intra_node"
    lanes = 1
    if machine.value(f"{link}.topology") == "fully_connected":
        lanes = c.ranks - 1
    rate = machine.value(f"{link}.link_bandwidth_bytes_per_s")
    rate *= machine.value(f"{link}.derate") * lanes
    return machine.value(f"{link}.link_latency_s"), c.bytes / rate


#: `step_roofline._reads`' collective fields as they stood.
LEGACY_READS = [
    f"{NODE}.{f}"
    for f in (
        "domain_devices",
        "topology",
        "link_bandwidth_bytes_per_s",
        "derate",
        "link_latency_s",
    )
]


class Reads:
    """A spec that records each path a price reads by `value`."""

    def __init__(self, spec):
        self.spec, self.read = spec, set()

    def value(self, path):
        self.read.add(path)
        return self.spec.value(path)

    def __getattr__(self, name):
        return getattr(self.spec, name)


def collectives(domain: int) -> list[Work]:
    """Each collective kind at every group width up to `domain`, 32 at most."""
    return [
        kind(ranks, NBYTES)
        for ranks in range(2, min(domain, 32) + 1)
        for kind in (allreduce, allgather, all_to_all)
    ]


def test_a_tp8_group_over_two_trays_rides_the_domain_hop():
    spec = spec_with_hop()
    got = parts(allreduce(8, NBYTES), spec)
    assert got["comm.latency"] == LATENCY
    assert got["comm.transfer"] == pytest.approx(2 * 7 / 8 * NBYTES / (PEAK * DERATE))
    # So do EP16 over four trays, and a width that splits a tray.
    for work, ranks in ((all_to_all(16, NBYTES), 16), (allgather(3, NBYTES), 3)):
        sent = (ranks - 1) / ranks * NBYTES
        assert parts(work, spec)["comm.transfer"] == pytest.approx(
            sent / (PEAK * DERATE)
        )
        assert parts(work, spec)["comm.latency"] == LATENCY


@pytest.mark.parametrize("ranks", [2, 4])
def test_a_group_inside_one_tray_rides_the_node_hop(ranks):
    spec = spec_with_hop()
    work = allreduce(ranks, NBYTES)
    hop = B0["interconnect"]["intra_node"]
    got = parts(work, spec)
    assert got["comm.latency"] == hop["link_latency_s"]
    rate = hop["link_bandwidth_bytes_per_s"] * hop["derate"]  # switched: one port
    assert got["comm.transfer"] == pytest.approx(
        2 * (ranks - 1) / ranks * NBYTES / rate
    )
    assert (got["comm.latency"], got["comm.transfer"]) == legacy(work.comm[0], spec)
    assert _reads(work, spec)["comm"] == LEGACY_READS


@pytest.mark.parametrize("stem", sorted(p.stem for p in MACHINES.glob("*.json")))
def test_a_spec_without_the_hop_prices_every_collective_as_before(stem):
    spec = MachineSpec.from_mapping(json.loads((MACHINES / f"{stem}.json").read_text()))
    assert not [p for p in spec.values if p.startswith(DOMAIN)]
    domain = spec.value(f"{NODE}.domain_devices")
    for work in collectives(domain):
        read = Reads(spec)
        got = parts(work, read)
        # Float for float, and no field read that was not read before.
        assert (got["comm.latency"], got["comm.transfer"]) == legacy(work.comm[0], spec)
        assert read.read == {*LEGACY_READS, "device.kernel_floor_s"} | {
            "device.memory.bandwidth_curve"
        }
        assert _reads(work, spec)["comm"] == LEGACY_READS
    assert _reads(gemm(8, 8, 8), spec)["comm"] == []


def test_the_hop_stated_in_part_is_refused_naming_what_it_lacks():
    with pytest.raises(SpecRefusal) as refused:
        spec_with_hop(link_latency_s=LATENCY)
    assert refused.value.rule is Rule.SHAPE
    assert f"`{DOMAIN}.link_bandwidth_bytes_per_s` is missing" in refused.value.what
    with pytest.raises(SpecRefusal) as refused:
        spec_with_hop(link_bandwidth_bytes_per_s=PEAK, derate=DERATE)
    assert f"`{DOMAIN}.link_latency_s` is missing" in refused.value.what
    with pytest.raises(SpecRefusal) as refused:
        spec_with_hop(link_latency_s=LATENCY, link_bandwidth_bytes_per_s=PEAK)
    assert refused.value.rule is Rule.DERATE
    assert f"`{DOMAIN}.derate` is missing" in refused.value.what


def test_the_hop_on_a_domain_of_one_node_is_refused_naming_it():
    mi355x = json.loads((MACHINES / "mi355x-gpu45.json").read_text())
    with pytest.raises(SpecRefusal) as refused:
        MachineSpec.from_mapping(with_hop(mi355x))
    assert refused.value.rule is Rule.SHAPE
    what = refused.value.what
    assert f"`{DOMAIN}.link_latency_s` is stated" in what
    assert "`interconnect.intra_node.domain_devices` 8" in what


def test_a_price_reading_a_field_the_spec_lacks_is_refused_naming_it():
    values = dict(spec_with_hop().values)
    del values[f"{DOMAIN}.derate"]
    partial = MachineSpec(values)  # a spec no reader checked
    with pytest.raises(SpecRefusal, match=f"`{DOMAIN}.derate`"):
        price(allreduce(8, NBYTES), partial)
    o_proj = Module("o_proj", "gemm", (7168, 896), ranks=8, layer=0)
    with pytest.raises(CostRefused, match=f"gemm reads {DOMAIN}.derate, which"):
        StepRooflineBackend(partial, [o_proj]).price(DECODE)
    # A TP4 group reads no field of the hop, and is priced.
    tp4 = Module("o_proj", "gemm", (7168, 1792), ranks=4, layer=0)
    assert StepRooflineBackend(partial, [tp4]).price(DECODE).terms


@pytest.mark.parametrize(
    ("ranks", "named", "unnamed"),
    [
        (8, f"{DOMAIN}.link_latency_s", f"{NODE}.link_latency_s"),
        (4, f"{NODE}.", DOMAIN),
    ],
)
def test_a_step_term_names_the_assumed_hop_its_collective_rode(ranks, named, unnamed):
    o_proj = Module("o_proj", "gemm", (7168, 7168 // ranks), ranks=ranks, layer=0)
    cost = StepRooflineBackend(spec_with_hop(), [o_proj]).price(DECODE)
    (term,) = [t for t in cost.terms if t.name == "roofline.gemm"]
    assert named in term.provenance.note
    assert unnamed not in term.provenance.note
