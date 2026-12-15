# SPDX-License-Identifier: MIT
"""A prefill-decode run's KV over a scale-up domain's fabric (`kv_link`
``intra_domain``, `deploy.sh run --kv-over-fabric`): MI455X's 455 deployments
put P and D on different trays of one UALoE domain, and MoRIIO's ``fabric``
write mode moves the KV across the fabric's hop between them, never a NIC.

A transfer on it pays the hop's latency and moves its bytes at its peak times
its derate (`interconnect.intra_domain`), with no setup, no shared NIC and the
state slot at the link's rate, as the block states none of them; a spec
without the hop refuses, naming the field. `deploy.sh` writes the link into
the run file and run.json, reads no network, and refuses the flag beside
``--kv-over-network``, ``--on`` and ``record``, and beside what only
Mooncake's producer offers: a chunked transfer and a prefill's early answer.
Under it the NIC model and the Store model's egress, which put the P->D
writes on NICs, are refused too. The authority and instances are
`test_deploy_sh`'s planted ones.
"""

import copy
import json
import signal
import subprocess

import platforms
import pytest
from test_deploy_sh import _until, argv, planted  # noqa: F401  a fixture
from test_fabric import C2R2, CAL, run_file
from test_memory_readings import DOCUMENT

from atom.compass.drive import bundle, runfile
from atom.compass.kv import fabric
from atom.compass.kv.fabric import FabricRefusal
from atom.compass.kv.transfer import Scope, TransferModel
from atom.compass.spec import MachineSpec, SpecRefusal

#: `DOCUMENT` on trays of four in a domain of eight, stating the hop between
#: them: 7 us one way, a 1 TB/s port at 0.6 of it.
LATENCY, PEAK, DERATE = 7.0e-6, 1.0e12, 0.6
FABRIC = copy.deepcopy(DOCUMENT)
FABRIC["name"] = "mi355x-fabric-trays"
FABRIC["device"]["count_per_node"] = 4
FABRIC["interconnect"]["intra_domain"] = {
    "link_bandwidth_bytes_per_s": PEAK,
    "link_latency_s": LATENCY,
    "derate": DERATE,
}
#: The flag, and every prefill answering late, as MoRIIO's does.
OVER = ["--kv-over-fabric"]
LATE = {"ATOM_PD_EARLY_HANDOFF": "0"}


def test_a_transfer_over_the_fabric_rides_the_hop_between_nodes():
    spec = MachineSpec.from_mapping(FABRIC)
    model = TransferModel.from_spec(spec, 4096, Scope.INTRA_DOMAIN, slot_bytes=1 << 20)
    assert model.latency_s == LATENCY
    assert model.bandwidth_bytes_per_s == PEAK * DERATE
    assert (model.setup_s, model.nic_bandwidth_bytes_per_s) == (0.0, 0.0)
    assert model.slot_bandwidth_bytes_per_s == 0.0 and model.serve is None
    assert model.duration_s(10) == LATENCY + (10 * 4096 + (1 << 20)) / (PEAK * DERATE)
    # The node's own link prices the same transfer apart.
    node = TransferModel.from_spec(spec, 4096, Scope.INTRA_NODE, slot_bytes=1 << 20)
    assert node.latency_s != model.latency_s
    assert Scope("intra_domain") is Scope.INTRA_DOMAIN


def test_a_spec_without_the_hop_refuses_a_transfer_over_the_fabric():
    with pytest.raises(SpecRefusal, match=r"interconnect\.intra_domain\."):
        TransferModel.from_spec(
            MachineSpec.from_mapping(DOCUMENT), 4096, Scope.INTRA_DOMAIN
        )


def test_the_kv_link_a_deployment_names_is_one_link():
    assert runfile.kv_link(False, False) == "intra_node"
    assert runfile.kv_link(True, False) == "inter_node"
    assert runfile.kv_link(False, True) == "intra_domain"
    with pytest.raises(ValueError, match="name one"):
        runfile.kv_link(True, True)


def test_a_bundle_carries_the_fabric_flag_as_a_run_flag():
    """`deploy.sh export` hands `bundle.deploy` its KV word, which the bundle
    writes back as the run flag its manifest replays."""
    assert bundle.KV_OVER == {
        "0": [],
        "1": ["--kv-over-network"],
        "fabric": ["--kv-over-fabric"],
    }
    flags = {a.dest for a in bundle._deploy_parser()._actions}
    assert {"kv_over_network", "kv_over_fabric"} <= flags


def test_the_fabric_refuses_what_mooncakes_producer_alone_offers():
    runfile.refuse_beside_fabric("intra_domain", chunked=False, early=False)
    for link in ("intra_node", "inter_node"):
        runfile.refuse_beside_fabric(link, chunked=True, early=True)
    with pytest.raises(ValueError, match="enable_chunked_transfer"):
        runfile.refuse_beside_fabric("intra_domain", chunked=True, early=False)
    with pytest.raises(ValueError, match="ATOM_PD_EARLY_HANDOFF=0"):
        runfile.refuse_beside_fabric("intra_domain", chunked=False, early=True)


def test_a_fabric_run_takes_no_term_that_puts_its_writes_on_nics():
    for doc, nic, store in ((CAL, True, False), (C2R2, False, True)):
        run = run_file(doc, nic, store)
        assert fabric.check_entry(run).lp
        with pytest.raises(FabricRefusal, match="crosses none"):
            fabric.check_entry({**run, "kv_link": "intra_domain"})
    # The Store model on the CAL moves nothing over a NIC: it stays the identity.
    cal = {**run_file(CAL, False, True), "kv_link": "intra_domain"}
    assert not fabric.check_entry(cal).lp


def _fabric_flags(tmp_path, planted_flags, document=FABRIC):
    """`planted`'s step stub on `document`'s platform, in a store of its own."""
    store = tmp_path / "fabric_store"
    return [
        *planted_flags[:2],
        *platforms.flags(store, document, tmp_path),
        "--store",
        str(store),
    ]


def test_a_deployment_whose_kv_crosses_the_fabric_prices_it_on_the_domain_hop(
    tmp_path, planted  # noqa: F811
):
    env, flags = planted
    env |= LATE
    d = tmp_path / "d"
    words = argv(tmp_path, [*OVER, *_fabric_flags(tmp_path, flags)])
    script = subprocess.Popen(
        words, env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    try:
        _until(d / "server.json", script)
        run = json.loads((d / "run_file.json").read_text())
        assert run["kv_link"] == "intra_domain"
        links = run["machine"]["interconnect"]
        assert links["intra_domain"]["link_latency_s"] == LATENCY
        assert "inter_node" not in links
        assert not run.get("kv_early_handoff", False)
    finally:
        script.send_signal(signal.SIGTERM)
        _, err = script.communicate(timeout=60)
    assert script.returncode == 0, err
    written = json.loads((d / "run.json").read_text())
    assert written["kv_link"] == "intra_domain" and written["across_nodes"] is False


@pytest.mark.parametrize(
    "case, refusal",
    [
        ("network", "--kv-over-network prices the KV on the NICs"),
        ("record", "record starts each instance on Mooncake"),
        ("on", "--on starts one on another"),
    ],
)
def test_the_fabric_beside_another_link_or_a_real_start_exits_2(
    tmp_path, planted, case, refusal  # noqa: F811
):
    env, flags = planted
    env |= LATE
    flags = [*OVER, *_fabric_flags(tmp_path, flags)]
    if case == "network":
        flags = ["--kv-over-network", *flags]
    words = argv(tmp_path, flags)
    if case == "record":
        words[3] = "record"
    if case == "on":
        at = words.index("--decode") + 1
        words[at:at] = ["--on", "true node-b"]
    done = subprocess.run(
        words, env=env, cwd=tmp_path, capture_output=True, text=True, check=False,
        timeout=120,
    )  # fmt: skip
    assert done.returncode == 2, done.stderr
    assert refusal in done.stderr
    assert not (tmp_path / "d" / "run_file.json").exists()


@pytest.mark.parametrize(
    "given, document, refusal",
    [
        ({}, FABRIC, "Run it with ATOM_PD_EARLY_HANDOFF=0"),
        (
            {**LATE, "PREFILL_KV_EXTRA": json.dumps({"enable_chunked_transfer": True})},
            FABRIC,
            "Mooncake's chunked transfer",
        ),
        (LATE, DOCUMENT, "interconnect.intra_domain."),
    ],
)
def test_the_fabric_with_mooncakes_handoffs_or_no_hop_is_refused_before_a_start(
    tmp_path, planted, given, document, refusal  # noqa: F811
):
    env, flags = planted
    env.pop("ATOM_PD_EARLY_HANDOFF", None)
    env |= given
    words = argv(tmp_path, [*OVER, *_fabric_flags(tmp_path, flags, document)])
    done = subprocess.run(
        words, env=env, cwd=tmp_path, capture_output=True, text=True, check=False,
        timeout=300,
    )  # fmt: skip
    assert done.returncode != 0, done.stderr
    assert refusal in done.stderr
    assert not (tmp_path / "d" / "server.json").exists()
