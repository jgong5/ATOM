# SPDX-License-Identifier: MIT
"""`compass.pricing.step.fit.grpc_host` on a synthetic gRPC deployment record
(`grpc_synth`) whose two nodes' clocks differ by an offset and a drift: each
planted term and hop is recovered, and a record lacking what the fit reads is
refused by name."""

import json
import shutil

import pytest
from grpc_synth import D_NODE, P_NODE, planted, write

from compass.pricing.step.fit import grpc_host

EXPORT = "artifacts/client_run.json"


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    out = tmp_path_factory.mktemp("grpc") / "rec"
    return out, write(out, 600)


@pytest.fixture
def copy(record, tmp_path):
    out = tmp_path / "rec"
    shutil.copytree(record[0], out)
    return out


@pytest.mark.parametrize(
    "router_ses,decode_node", [(0, D_NODE), (2, D_NODE), (0, "127.0.0.1")]
)
def test_each_planted_term_and_hop_is_recovered_on_the_deploy_node_s_clock(
    tmp_path, router_ses, decode_node
):
    """`router_ses` 2: the router's first two attempts to open each Session
    failed before the frontend took a call, so the two count Sessions apart.
    The deploy node is the decode's unpaired address, or its loopback one."""
    made = write(tmp_path, 4000, router_ses=router_ses, decode_node=decode_node)
    entries, report = grpc_host.fit(tmp_path, tmp_path / EXPORT)
    want = planted(made["tokens"])
    off = {
        f"{side}.{term}.{k}": entries[side][term][k] / v - 1
        for side, terms in want.items()
        for term, held in terms.items()
        for k, v in held.items()
    }
    assert {k: e for k, e in off.items() if abs(e) > 0.02} == {}
    assert set(entries) == set(want)
    assert {s: set(entries[s]) for s in entries} == {s: set(want[s]) for s in want}
    assert report["hops"]["clocks"] == {
        "prefill0": P_NODE,
        "prefill1": P_NODE,
        "decode": "deploy node",
    }
    for side in want:
        windows = report[side]["windows"]
        assert windows["loaded_windows"] >= grpc_host.MIN_WINDOWS
        low, _, high = windows["priced_over_real"]
        assert 0.9 <= low and high <= 1.1


@pytest.mark.parametrize(
    "where,kind",
    [
        ("router.stamps", "rd"),
        ("router.stamps", "ent"),
        ("decode/steps/grpc.stamps", "flush"),
        ("prefill1/steps/grpc.stamps", "prep"),
    ],
)
def test_a_record_lacking_a_stamp_kind_is_refused_by_it(copy, where, kind):
    path = copy / where
    kept = [w for w in path.read_text().splitlines(True) if w.split()[2] != kind]
    path.write_text("".join(kept))
    with pytest.raises(ValueError, match=rf"{path}: no {kind} stamp"):
        grpc_host.fit(copy, copy / EXPORT)


@pytest.mark.parametrize(
    "decode_node,unpaired",
    [(D_NODE, f"{P_NODE}, {D_NODE}"), ("127.0.0.1", P_NODE)],
)
def test_a_node_with_no_clock_pairs_is_refused_by_name(tmp_path, decode_node, unpaired):
    """With the decode on a loopback address, that is the deploy node, so the
    P node alone lacks its pairs."""
    write(tmp_path, 600, decode_node=decode_node)
    (tmp_path / "clock_pairs.jsonl").unlink()
    with pytest.raises(ValueError, match=f"no clock pairs of nodes {unpaired};"):
        grpc_host.fit(tmp_path, tmp_path / EXPORT)


def test_a_hop_a_clock_pair_s_error_puts_at_or_below_zero_is_refused(copy):
    """The P node's pairs 1 ms off: a submit reaches prefill before the router
    wrote it."""
    path = copy / "clock_pairs.jsonl"
    rows = [json.loads(w) for w in path.read_text().splitlines()]
    path.write_text(
        "".join(
            json.dumps(r | {"offset_ns": r["offset_ns"] + 10**6}) + "\n" for r in rows
        )
    )
    with pytest.raises(ValueError, match="admission_s at or below 0 s"):
        grpc_host.fit(copy, copy / EXPORT)


def test_a_record_with_no_client_export_or_raw_records_is_refused(copy):
    with pytest.raises(ValueError, match="no client export"):
        grpc_host.fit(copy, copy / "artifacts/none.json")
    (copy / "artifacts/profile_export_raw.jsonl").unlink()
    with pytest.raises(ValueError, match="no profile_export_raw.jsonl beside it"):
        grpc_host.fit(copy, copy / EXPORT)


def test_a_frontend_whose_server_did_not_exit_or_left_no_stamps_is_refused(copy):
    stamps = copy / "decode/steps/grpc.stamps"
    shutil.copy(stamps, stamps.with_name("grpc.stamps.local"))
    with pytest.raises(ValueError, match="its server did not exit"):
        grpc_host.fit(copy, copy / EXPORT)
    stamps.with_name("grpc.stamps.local").unlink()
    stamps.unlink()
    with pytest.raises(ValueError, match="decode: no steps/grpc.stamps"):
        grpc_host.fit(copy, copy / EXPORT)
