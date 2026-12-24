# SPDX-License-Identifier: MIT
"""The RDMA link probe: its writes are cut as the Mooncake connector cuts
them, its link fit recovers a line, and its replay of a recorded P/D run's
`_rdma_write` calls tells a FIFO rail from a shared one and from per-pair or
per-prefill-rank queues."""

import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

from atom.kv_transfer.disaggregation.mooncake.mooncake_connector import (
    MooncakeConnector,
)

TREE = Path(__file__).resolve().parents[2]
_script = importlib.util.spec_from_file_location(
    "rdma_link", TREE / "scripts/compass/rdma_link.py"
)
rdma = importlib.util.module_from_spec(_script)
_script.loader.exec_module(rdma)


class Engine:
    """A Mooncake engine that logs each batch it is handed."""

    def __init__(self):
        self.calls = []

    def batch_transfer_sync_write(self, target, src, dst, sizes):
        self.calls.append((target, src, dst, sizes))
        return 0


def test_a_write_posts_the_connectors_batches_of_entries():
    per_batch = MooncakeConnector._MAX_RDMA_ENTRIES_PER_BATCH
    n = (2 * per_batch + 3) * rdma.ENTRY - 5
    e = Engine()
    start, end, ok = rdma.write(e, "t:1", rdma.batches(1 << 20, 1 << 40, n, per_batch))
    assert ok and start <= end
    assert [len(c[3]) for c in e.calls] == [per_batch, per_batch, 3]
    assert sum(sum(c[3]) for c in e.calls) == n
    src = [a for c in e.calls for a in c[1]]
    dst = [a for c in e.calls for a in c[2]]
    assert src == [(1 << 20) + i * rdma.ENTRY for i in range(len(src))]
    assert [d - s for s, d in zip(src, dst)] == [(1 << 40) - (1 << 20)] * len(src)


def test_an_engine_registers_its_buffer_as_the_connector_would(monkeypatch):
    registered = []

    class TransferEngine:
        def initialize(self, *args):
            return 0

        def register_memory(self, addr, size):
            registered.append((addr, size))
            return 0

    engine = types.SimpleNamespace(TransferEngine=TransferEngine)
    monkeypatch.setitem(sys.modules, "mooncake.engine", engine)
    monkeypatch.setattr(rdma, "hca", lambda gpu: f"ionic_{gpu}")
    buf = types.SimpleNamespace(numel=lambda: rdma.BUFFER, data_ptr=lambda: 1 << 40)
    rdma.engine("ip", 0, buf)
    sizes = object.__new__(MooncakeConnector)._rdma_chunk_sizes(rdma.BUFFER, rdma.ENTRY)
    assert [s for _, s in registered] == sizes
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    assert [a - (1 << 40) for a, _ in registered] == offsets


def test_the_link_fit_recovers_latency_and_bandwidth():
    rows = [(n, 7e-6 + n / 9e9) for n in rdma.SIZES]
    latency, bandwidth = rdma.link(rows)
    assert latency == pytest.approx(7e-6) and bandwidth == pytest.approx(9e9)


def test_shared_bandwidth_splits_between_writes_in_flight():
    # 1 GB at 10 GB/s: alone 0.1 s; the second arrives with half the first left.
    jobs = [(0.0, 1e9), (0.05, 1e9)]
    assert rdma.shared(jobs, 0.0, 1e10) == pytest.approx([0.15, 0.2])
    assert rdma.fifo(jobs, 0.0, 1e10) == pytest.approx([0.1, 0.2])
    assert rdma.shared([(0.0, 0), (0.0, 1e9)], 1e-3, 1e10) == pytest.approx(
        [1e-3, 0.101]
    )


def record(tmp_path, calls):
    """A record directory holding the producer lines of `calls`: (worker, hca,
    start s, end s, bytes), one write each."""
    for i, (worker, hca, s, e, n) in enumerate(calls):
        line = {"request_id": f"r{i}", "write_nonce": 0, "hca": hca}
        line["rdma"] = [[round(s * 1e9), round(e * 1e9), n]]
        path = tmp_path / "prefill" / f"{worker}.writes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(line) + "\n")
    (tmp_path / "decode").mkdir()
    (tmp_path / "decode" / "dp0.tp0.writes.jsonl").write_text(
        json.dumps({"request_id": "r0", "t_write_done_ns": 1}) + "\n"
    )
    return tmp_path


#: Two prefill ranks write 1 GB each into rail ionic_1, one after the other at
#: 10 GB/s, then one more write each on rails of their own.
RECORD = [
    ("dp0.tp0", "ionic_1", 0.0, 0.1, 10**9),
    ("dp1.tp0", "ionic_1", 0.05, 0.2, 10**9),
    ("dp1.tp0", "ionic_2", 0.3, 0.35, 10**9),
    ("dp0.tp0", "ionic_3", 0.5, 0.6, 10**9),
]


def test_a_record_served_fifo_per_rail_is_fitted_by_the_rail_fifo_alone(tmp_path):
    found, _ = rdma.calls(record(tmp_path, RECORD[:3]))
    assert [c[2] for c in found] == [0.0, 0.05, 0.3]
    assert rdma.contended(found) == set(found[:2])
    errors = {
        (unit, d.__name__): list(rdma.replay(found, unit, d, 0.0, 1e10).values())
        for unit in rdma.UNITS
        for d in (rdma.fifo, rdma.shared)
    }
    assert errors["rail", "fifo"] == pytest.approx([0, 0, 1], abs=1e-9)
    assert errors["rail", "shared"] == pytest.approx([0.5, 0, 1], abs=1e-9)
    for unit in ("pair", "prefill rank"):
        assert sorted(errors[unit, "fifo"]) == pytest.approx([-1 / 3, 0, 1])


def test_fit_publishes_the_bench_latency_and_the_rate_writes_attained(tmp_path, capsys):
    rates = {r: 5e10 for r in range(rdma.GPUS)}
    targets = {r: {"target": f"d:{r}", "addr": 0, "rate": 5e10} for r in rates}
    lines = [{"env": {}, "rates": rates, "targets": targets}]
    for i in range(rdma.REPS):
        for g, r, n in ((g, r, n) for g in (0, 1) for r in (0, 1) for n in rdma.SIZES):
            t = (6e-6 if i % 2 else 4e-6) + n / (1e10 if g == r else 8e9)
            lines.append({"exp": "sweep", "gpu": g, "rail": r, "round": i,
                          "bytes": n, "t": [0, round(t * 1e9), True]})  # fmt: skip
    bench = tmp_path / "bench.jsonl"
    bench.write_text("".join(json.dumps(x) + "\n" for x in lines))
    run = record(tmp_path / "run", RECORD)
    rdma.main(["fit", str(bench), str(run)])
    out = capsys.readouterr().out
    files = sorted(run.rglob("*.writes.jsonl"))
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    want = f"record: 4 writes, 4 calls, 2 contended, writes files sha256:{digest}"
    assert want in out.splitlines()
    found = json.loads(out.split("uncontended writes: ")[1].splitlines()[0])
    assert found["link_bandwidth_bytes_per_s"] == [5e10, 5e10, 5e10]
    # Latency 4 or 6 us by round; the uncontended writes moved 20 and 10 GB/s.
    assert found["link_latency_s"] == pytest.approx([5e-6, 4e-6, 6e-6], rel=0.05)
    assert found["derate"][0] == pytest.approx(1.5e10 / 5e10, rel=1e-3)


def append(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(line) + "\n")


def nic_record(tmp_path, writes):
    """A record directory of producer write lines (worker, hca, decode rank,
    receipt s, write-done s, bytes), each one RDMA call from its receipt to its
    done, and the decode rank's write-done line of each, none for a decode rank
    of None."""
    for i, (worker, hca, decode, a, done, n) in enumerate(writes):
        line = {
            "request_id": f"r{i}",
            "write_nonce": i,
            "hca": hca,
            "t_receipt_ns": round(a * 1e9),
            "rdma": [[round(a * 1e9), round(done * 1e9), n]],
            "t_notify_ns": [round(done * 1e9), round(done * 1e9)],
            "success": True,
        }
        append(tmp_path / "prefill" / f"{worker}.writes.jsonl", line)
        if decode is not None:
            done_line = {"request_id": f"r{i}", "pp_rank": 0, "tp_rank": 0}
            done_line |= {"write_nonce": i, "success": True, "t_write_done_ns": 1}
            append(tmp_path / f"{decode}.writes.jsonl", done_line)
    return tmp_path


def test_the_nic_fit_recovers_the_rate_writes_into_one_nic_shared(tmp_path):
    """Writes of two prefill ranks into one NIC, timed by a `SharedNic` of 1.5
    links' worth: the fit finds that rate, and its replay matches them where
    the pair links, which never see the other rank's writes, run fast."""
    from compass.cost.kv_transfer import TransferModel
    from compass.engines.atom.kv.transfer import shared_completions

    lat, bw = 1e-3, 8e9
    jobs = [(i * 0.004, (40 + 37 * (i % 7)) * 10**6) for i in range(60)]
    model = TransferModel(lat, bw, 1, nic_bandwidth_bytes_per_s=1.5 * bw)
    done = shared_completions(model, jobs)
    writes = [
        (f"dp{i % 2}.tp0", "rdma0", "decode/dp0.tp0", a, d, n)
        for i, ((a, n), d) in enumerate(zip(jobs, done))
    ]
    found, digest = rdma.nic_writes(nic_record(tmp_path, writes))
    assert len(found) == 60 and digest.startswith("sha256:")
    assert rdma.nic_fit_rate(found, lat, bw) == pytest.approx(1.5 * bw)
    shared = rdma.nic_replay(found, lat, bw, 1.5 * bw)
    assert shared == pytest.approx([w[4] for w in found], rel=1e-6)
    pairs = rdma.nic_replay(found, lat, bw, 0)
    assert sum(pairs) < sum(shared)


#: Two decode ranks, one on each of two decode nodes, on one rail index: the
#: prefill node's HCA rdma0 carries the writes into both.
DECODES = ("decode0/dp0.tp0", "decode1/dp0.tp0")


def fan_in(nic, lat=1e-3, bw=8e9):
    """Two prefill ranks' writes through HCA rdma0 into each of `DECODES`, each
    decode rank's timed by a `SharedNic` of its own at `nic`."""
    from compass.cost.kv_transfer import TransferModel
    from compass.engines.atom.kv.transfer import shared_completions

    model = TransferModel(lat, bw, 1, nic_bandwidth_bytes_per_s=nic)
    writes = []
    for k, decode in enumerate(DECODES):
        jobs = [(k * 0.002 + i * 0.004, (40 + 37 * (i % 7)) * 10**6) for i in range(60)]
        done = shared_completions(model, jobs)
        writes += [
            (f"dp{i % 2}.tp0", "rdma0", decode, a, d, n)
            for i, ((a, n), d) in enumerate(zip(jobs, done))
        ]
    return writes


def test_two_decode_ranks_behind_one_hca_are_fitted_apart(tmp_path):
    """Keyed by HCA, the two decode ranks' writes would share one NIC, which
    needs about twice the rate each decode rank's NIC moves."""
    lat, bw = 1e-3, 8e9
    found, _ = rdma.nic_writes(nic_record(tmp_path, fan_in(1.5 * bw)))
    assert rdma.nic_fit_rate(found, lat, bw) == pytest.approx(1.5 * bw)
    assert len(found) == 120 and {w[1] for w in found} == set(DECODES)
    shared = rdma.nic_replay(found, lat, bw, 1.5 * bw)
    assert shared == pytest.approx([w[4] for w in found], rel=1e-6)


@pytest.mark.parametrize("decodes", [(), DECODES])
def test_a_write_not_joined_to_one_decode_ranks_write_done_is_refused(
    tmp_path, decodes
):
    """A write no write-done line answers, or one answered in two decode
    ranks' files, has no decode rank to key it by: refused by name."""
    writes = [("dp0.tp0", "rdma0", DECODES[0], 0.0, 0.01, 10**6)]
    run = nic_record(tmp_path, writes + [("dp1.tp0", "rdma0", None, 0.02, 0.03, 10**6)])
    for decode in decodes:
        line = {"request_id": "r1", "write_nonce": 1, "t_write_done_ns": 1}
        append(run / f"{decode}.writes.jsonl", line)
    want = "prefill/dp1.tp0's write of request_id r1, write_nonce 1 joins the "
    want += f"write-done lines of {len(decodes)} decode ranks"
    with pytest.raises(SystemExit, match=re.escape(want)):
        rdma.nic_writes(run)


def network_file(tmp_path, nic):
    """A network file of a 1 ms + bytes / 8 GB/s inter-node link, stating the
    NIC rate `nic` unless it is None."""
    link = {"link_bandwidth_bytes_per_s": 1e10, "link_latency_s": 1e-3}
    link["derate"] = 0.8
    if nic is not None:
        link["nic_bandwidth_bytes_per_s"] = nic
    prov = {"authored_by": "a test", "date": "2026-12-03", "origin": "assumed"}
    prov["notes"] = "a test's link"
    doc = {"schema_version": 1, "name": "test", "provenance": prov}
    path = tmp_path / "net.json"
    path.write_text(json.dumps(doc | {"interconnect": {"inter_node": link}}))
    return path


def test_nic_check_replays_at_the_networks_nic_rate_by_decode_rank(tmp_path, capsys):
    """At the rate the writes were timed at, each decode rank's shared NIC
    replays them exactly and its pair links fast; at twice it, fast too: the
    check reads the network file's rate, it fits none."""
    run = nic_record(tmp_path / "run", fan_in(1.2e10))
    for nic in (1.2e10, 2.4e10):
        rdma.main(
            ["nic", str(run), "--network", str(network_file(tmp_path, nic)), "--check"]
        )
        out = capsys.readouterr().out
        rows = {x.split(",")[0]: x for x in out.splitlines() if " writes: " in x}
        assert set(rows) == {"overall", *DECODES}
        for who, row in rows.items():
            real, shared, pairs = row.split(": ", 1)[1].split("; ")
            shared, med, mae = shared.removeprefix("shared NIC ").split(", ")
            if nic == 1.2e10:
                assert shared == real.removeprefix("real ") and float(mae) < 1e-3, who
            else:
                assert float(med) < 0, who
            assert float(pairs.split(", ")[1]) < 0, who


def test_nic_check_refuses_a_network_file_that_states_no_nic_rate(tmp_path):
    run = nic_record(tmp_path / "run", fan_in(1.2e10))
    net = network_file(tmp_path, None)
    with pytest.raises(
        SystemExit, match="states no interconnect.inter_node.nic_bandwidth"
    ):
        rdma.main(["nic", str(run), "--network", str(net), "--check"])
