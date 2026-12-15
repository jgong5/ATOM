# SPDX-License-Identifier: MIT
"""A pipeline boundary between two nodes of a scale-up domain sends on the
domain hop's carrier (`interconnect.intra_domain.pp.rccl`): MI455X's Kimi-K3
prefill, PP8 x TP1 on two 4-GPU trays, moves the hop between stages 3 and 4
over the UALoE fabric (ROCm/ATOM#3948's mailbox, pulled by the receiver) and
every other hop inside a tray.

Where the spec states the carrier, the boundary that joins two nodes prices
its ``rccl`` parts on it, both ends alike, and the rest on the node's; its
``gloo`` parts stay on the node's. A spec that states none prices every
boundary as before and reads no field it did not; one that states it in part
is refused naming the missing term. MI455X B0's assumed values compose into
its spec from `compass/cost/assumed/mi455x-b0.json`.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_artifact_invalidation import STANZA
from test_spec_domain_hop import with_hop

from atom.compass import cli
from atom.compass.artifacts import ArtifactStore
from atom.compass.clock import LpId
from atom.compass.fit import device
from atom.compass.fit.device import compose
from atom.compass.runner import pp_send
from atom.compass.runner.pp_send import (
    CarrierModel,
    boundary_models,
    carrier_models,
    crosses,
    domain_carrier,
    lookaheads,
    pipeline_models,
)
from atom.compass.spec import MachineSpec
from atom.utils import clock

HJBOG39 = json.loads(
    (Path(__file__).resolve().parent / "machines/mi308x-hjbog39.json").read_text()
)
#: The 455 line's fabric hop as a pulled carrier: no eager bytes, the
#: cross-tray latency, a segment's cost, the raw write's slope and fixed part.
DOMAIN = CarrierModel(0, 7.05e-6, 5.1e-6, 9.0044e-13, 1.174e-5)


def spec(carrier: CarrierModel | None = DOMAIN, drop: str = "") -> MachineSpec:
    """MI455X B0's fixture with the hop between trays, MI308X's measured node
    carriers, and the domain hop's carrier `carrier` less its term `drop`."""
    doc = with_hop()
    doc["interconnect"]["intra_node"]["pp"] = copy.deepcopy(
        HJBOG39["interconnect"]["intra_node"]["pp"]
    )
    origins = doc["provenance"]["origins"]
    terms = {}
    if carrier is not None:
        terms = {f: getattr(carrier, f) for f in CarrierModel.__dataclass_fields__}
        terms.pop(drop, None)
        doc["interconnect"]["intra_domain"]["pp"] = {"rccl": terms}
    for path in (
        *(f"interconnect.intra_node.pp.{c}.{f}" for c in ("rccl", "gloo")
          for f in CarrierModel.__dataclass_fields__),
        "interconnect.intra_node.pp.gloo.wake_s",
        "interconnect.intra_node.pp.gloo.wake_rise_s",
        *(f"interconnect.intra_domain.pp.rccl.{f}" for f in terms),
    ):  # fmt: skip
        origins[path] = {"origin": "assumed"}
    return MachineSpec.from_mapping(doc)


@pytest.mark.parametrize(
    "stages, ranks, per_node, crossing",
    [
        (8, 1, 4, {3}),  # Kimi-K3's prefill on two trays
        (4, 1, 4, set()),  # MiniMax-M3.1's on one
        (4, 2, 4, {1}),
        (2, 4, 4, {0}),
        (2, 8, 4, {0}),  # a TP8 stage spans both: its boundary still crosses
        (8, 1, 8, set()),
    ],
)
def test_a_boundary_crosses_where_its_two_stages_sit_on_two_nodes(
    stages, ranks, per_node, crossing
):
    assert {k for k in range(stages - 1) if crosses(k, ranks, per_node)} == crossing


def test_the_boundary_between_trays_sends_its_tensors_on_the_fabric():
    machine = spec()
    node = carrier_models(machine)
    for k in range(7):
        models = boundary_models(machine, k, 1)
        assert models["gloo"] == node["gloo"]
        assert models["rccl"] == (DOMAIN if k == 3 else node["rccl"])
    # A 58.7 MB hidden state, both ends ready at 0: pulled across in
    # 11.74 us + its bytes at the fabric's slope, where the node's RCCL takes
    # its rendezvous at its own.
    tensors, nbytes = [("rccl", 4096 * 7168 * 2)], 4096 * 7168 * 2
    across = pp_send.recv_done(boundary_models(machine, 3, 1), 0.0, 0.0, tensors)
    assert across[1] == pytest.approx(1.174e-5 + nbytes * 9.0044e-13)
    inside = pp_send.recv_done(boundary_models(machine, 2, 1), 0.0, 0.0, tensors)
    assert inside[1] > 10 * across[1]


class Recording:
    """A spec whose `value` calls are listed, as `compass project` records
    the fields a price reads."""

    def __init__(self, machine: MachineSpec) -> None:
        self.machine, self.read = machine, []

    @property
    def values(self):
        return self.machine.values

    def value(self, path: str):
        self.read.append(path)
        return self.machine.value(path)


def test_a_spec_without_the_domain_carrier_prices_every_boundary_as_before():
    machine = MachineSpec.from_mapping(HJBOG39)
    assert domain_carrier(machine) is None
    for k in range(7):
        assert boundary_models(machine, k, 1) == carrier_models(machine)
    assert pipeline_models(machine) == carrier_models(machine)
    assert lookaheads(pipeline_models(machine)) == lookaheads(carrier_models(machine))
    # It reads the fields it read before, and no other.
    before, after = Recording(machine), Recording(machine)
    carrier_models(before)
    boundary_models(after, 3, 1)
    assert after.read == before.read


def test_the_domain_carrier_stated_in_part_is_refused_naming_the_term():
    missing = r"not `interconnect\.intra_domain\.pp\.rccl\.per_byte_s`"
    with pytest.raises(ValueError, match=missing):
        domain_carrier(spec(drop="per_byte_s"))


def test_a_pipelines_lookaheads_are_the_least_over_every_carrier():
    machine = spec()
    models = pipeline_models(machine)
    assert models["rccl@domain"] == DOMAIN
    l_data, l_ack = lookaheads(models)
    node = lookaheads(carrier_models(machine))
    assert l_data == node[0]  # the node's RCCL is the quicker to land
    assert l_ack == DOMAIN.rendezvous_fixed_s - l_data < node[1]


def test_each_stage_prices_its_boundary_in_and_its_boundary_out(monkeypatch):
    """`install` hands stage 3 the node's carriers for the boundary from 2 and
    the fabric's for the boundary to 4; stage 4 the fabric's in."""
    machine = spec()

    def installed():
        return SimpleNamespace(me=LpId(f"engine-P-pp{rank}"))

    monkeypatch.setattr(clock, "installed", installed)
    got = {}
    for rank in (3, 4):
        engine = SimpleNamespace(
            runner_mgr=SimpleNamespace(call_func=None),
            pp_rank=rank,
            pp_size=8,
            has_pending_kv_work=lambda: False,
            pp_transport=None,
        )
        pp_send.install(engine, machine, 1)
        got[rank] = engine.runner_mgr.call_func
    node = carrier_models(machine)["rccl"]
    assert (got[3].models["rccl"], got[3].out_models["rccl"]) == (node, DOMAIN)
    assert got[4].models["rccl"] == DOMAIN and got[4].out_models["rccl"] == node


@pytest.fixture
def b0(monkeypatch, tmp_path):
    """MI455X B0's spec composed from MI355X's committed readings and the
    455 line's assumed values."""
    monkeypatch.setattr(device, "roots_for", lambda m: STANZA.source_roots)
    argv = ["--device", "mi455x-b0", "--assume-from", "MI355X", "--ptl", "disabled"]
    out = ["--store", str(tmp_path / "store"), "--out", str(tmp_path / "out")]
    cli.main(["fit", "device", *argv, "--assume-values", "mi455x-b0", *out])
    return compose("mi455x-b0", ArtifactStore(tmp_path / "store"), "disabled")


def test_b0s_assumed_values_price_kimi_k3s_prefill_hop_between_trays_on_the_fabric(b0):
    assert domain_carrier(b0) == DOMAIN
    origin = b0.origin("interconnect.intra_domain.pp.rccl.per_byte_s")
    assert origin == {"origin": "assumed"}
    rccl = carrier_models(b0)["rccl"]  # MI355X's carried, inside a tray
    hops = [boundary_models(b0, k, 1)["rccl"] for k in range(7)]
    assert hops == [rccl, rccl, rccl, DOMAIN, rccl, rccl, rccl]
    # MiniMax-M3.1's PP4 prefill sits in one tray: none of its boundaries cross.
    assert not any(crosses(k, 1, b0.value("device.count_per_node")) for k in range(3))
    lookaheads(pipeline_models(b0))
