# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass fit handoff` on a planted two-node record: each quantity it
states comes back as planted, each from the files it names.

Prefill's node is the deployment's; decode's clock runs `AHEAD_NS` ahead of
it, as the record's clock pairs say. Prefill writes `N` chunked transfers,
each of two chunks on one of two HCAs (their writes apart, so each is solo),
a chunk of `n` bytes taking `LATENCY + n / BANDWIDTH`; the second chunk's
reader waits for its publication and starts its first RDMA call `PUB_S`
later; its final state write follows its handoff. Its engine core answers
each early `ANSWER_S` before its API server's listener receives it; decode's
write request reaches prefill `WRITE_REQ_S` after decode's send returns.
"""

import hashlib
import json

import pytest

from atom.compass import cli
from atom.compass.drive import clock_pair
from atom.compass.fit.handoff import fit_handoff, link
from atom.compass.parity import early

N = 8
LATENCY, BANDWIDTH = 25e-6, 20e9
PUB_S, ANSWER_S, WRITE_REQ_S = 300e-6, 120e-6, 110e-6
AHEAD_NS = 3 * 10**9
HCAS = ("rdma0", "rdma1")


def ns(s: float) -> int:
    return round(s * 1e9)


def _jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def planted(root):
    """The record described above, under `root`; each chunk's bytes."""
    sources, readers, senders, answers, d_writes, recvs, router = ([] for _ in range(7))
    sizes = []
    for k in range(N):
        t = 10**12 + k * 10**9  # prefill's clock: the deployment's
        tid, rid = f"early-{k}", f"d-{k}"
        senders.append({"transfer_id": tid, "t_send_ns": [t, t + 5_000]})
        answers.append(
            {
                "transfer_id": tid,
                "t_expect_ns": t - 10**6,
                "t_answer_ns": t + ns(ANSWER_S),
                "dp_rank": 0,
                "t_line1_ns": [t + 200_000, t + 210_000],
                "t_line2_ns": [t + 9 * 10**7, t + 9 * 10**7 + 9_000],
            }
        )
        router += [(t + 260_000, "l1", tid), (t + 300_000, "d", tid)]
        router += [
            (t + 9 * 10**7 + 30_000, "l2", tid),
            (t + 9 * 10**7 + 31_000, "drop", tid),
        ]
        send = t + 2 * 10**6  # decode's send's return, on prefill's clock
        receipt = send + ns(WRITE_REQ_S)
        pub1, pub2 = t + 3 * 10**6, t + 3 * 10**7
        sources.append(
            {
                "kind": "source",
                "transfer_id": tid,
                "request_id": f"p-{k}",
                "blocks": 8,
                "tokens": 128,
                "published": [[pub1, 4], [pub2, 8]],
            }
        )
        chunks, start = [], receipt + 10**6
        for c, (blocks, wait) in enumerate((([0, 4], start), ([4, 8], start + 10**7))):
            n = (1 + k) * (2 + c) * 2**20
            sizes.append(n)
            first = (pub2 + ns(PUB_S)) if c else start + 300_000
            took = ns(LATENCY + n / BANDWIDTH)
            chunks.append(
                {
                    "blocks": blocks,
                    "t_wait_ns": [wait, (pub2 + 10_000) if c else wait + 1_000],
                    "t_exec_ns": [first - 50_000, first + took + 1_000],
                    "rdma": [
                        [first, first + took // 2, n // 2, "block"],
                        [first + took // 2, first + took, n - n // 2, "block"],
                    ],
                }
            )
        handed = pub2 + 10**7
        final = {
            "t_exec_ns": [handed + 40_000, handed + 140_000],
            "rdma": [[handed + 100_000, handed + 130_000, 4096, "slot"]],
        }
        readers.append(
            {
                "kind": "write",
                "request_id": rid,
                "transfer_id": tid,
                "write_nonce": 100 + k,
                "consumer_tp_rank": 0,
                "t_receipt_ns": receipt,
                "chunks": chunks,
                "t_handoff_ns": [pub2 + 2 * 10**6, handed],
                "t_finish_ns": handed - 5_000,
                "final": final,
                "hca": HCAS[k % 2],
                "t_notify_ns": [handed + 150_000, handed + 170_000],
                "success": True,
                "t_serve_ns": [start - 1_000, handed + 180_000],
            }
        )
        # Decode's clock is AHEAD_NS ahead.
        d = AHEAD_NS
        sync = send - 400_000 + d
        d_writes.append(
            {
                "request_id": rid,
                "pp_rank": 0,
                "tp_rank": 0,
                "write_nonce": 100 + k,
                "success": True,
                "t_write_done_ns": handed + 300_000 + d,
                "t_load_ns": sync - 50_000,
                "t_post_ns": sync - 40_000,
                "t_sync_ns": sync,
                "t_send_ns": [[send - 10_000 + d, send + d]],
                "t_fence_ns": [sync + 1_000, sync + 301_000],
                "fence_polls": 2,
                "t_fence_busy_ns": sync + 51_000,
            }
        )
        recvs.append(
            {
                "request_id": rid,
                "failed": False,
                "t_complete_ns": [handed + 310_000 + d, handed + 330_000 + d],
                "t_finished_ns": handed + 1_330_000 + d,
                "handoff": True,
            }
        )
    p, dd = root / "prefill" / "steps", root / "decode" / "steps"
    _jsonl(p / "dp0.tp0.chunks.jsonl", sources + readers)
    _jsonl(p / "dp0.tp0.writes.jsonl", [])
    _jsonl(p / f"dp0{early.SENDER_SUFFIX}", senders)
    _jsonl(p / early.FRONTEND, answers)
    _jsonl(dd / "dp0.tp0.writes.jsonl", d_writes)
    _jsonl(dd / "dp0.tp0.recvs.jsonl", recvs)
    (root / early.ROUTER_STAMPS).write_text(
        "".join(f"{a} {b} {c}\n" for a, b, c in router)
    )
    for side, host in (("prefill", "127.0.0.1"), ("decode", "10.0.0.2")):
        ready = {"url": f"http://{host}:8000", "pid": 1}
        (root / side / "server.json").write_text(json.dumps(ready))
    pair = {
        "node": "10.0.0.2",
        "mono_ns": 10**12,
        "offset_ns": AHEAD_NS,
        "error_ns": 2000,
    }
    (root / clock_pair.FILE).write_text(json.dumps(pair) + "\n")
    return sizes


def test_each_quantity_comes_back_as_planted_on_the_deployment_s_clock(tmp_path):
    root = tmp_path / "cal1"
    sizes = planted(root)
    out = tmp_path / "handoff.json"
    cli.main(["fit", "handoff", str(root), "--out", str(out)])
    doc = json.loads(out.read_text())

    assert doc["records"] == [str(root.resolve())] and doc["unfitted"] == {}
    assert doc["clock_error_s"] == pytest.approx(2e-6)
    links = doc["chunk_link"]
    assert (links["chunks"], links["solo"]) == (2 * N, 2 * N)
    assert links["latency_s"] == pytest.approx(LATENCY, rel=1e-3)
    assert links["bandwidth_bytes_per_s"] == pytest.approx(BANDWIDTH, rel=1e-3)
    assert set(links["per_hca"]) == set(HCAS)
    assert links["bytes"]["n"] == len(sizes)

    waited = doc["publication_to_write_s"]
    # Only each second chunk's reader waited for its publication.
    assert waited["n"] == N and waited["p50"] == pytest.approx(PUB_S)
    assert waited["parts"]["wake"]["p50"] == pytest.approx(10e-6)
    assert waited["parts"]["gpu_event"]["p50"] == pytest.approx(240e-6)
    assert waited["parts"]["prepare"]["p50"] == pytest.approx(50e-6)

    assert doc["early_answer_s"]["n"] == N
    assert doc["early_answer_s"]["p50"] == pytest.approx(ANSWER_S)
    final = doc["final_write"]
    assert final["tail_s"]["p50"] == pytest.approx(170e-6)
    assert final["parts"]["to_write"]["p50"] == pytest.approx(40e-6)
    assert final["bytes_by_label"] == {
        "slot": {"n": N, "p10": 4096.0, "p50": 4096.0, "p90": 4096.0, "mean": 4096.0}
    }
    # Decode's stamps, 3 s ahead, put back on prefill's clock.
    hop = doc["kv_write_req_s"]
    assert hop["n"] == N and hop["p50"] == pytest.approx(WRITE_REQ_S)
    assert hop["clock_error_s"] == pytest.approx(2e-6)
    assert doc["fence"]["after_busy_s"]["p50"] == pytest.approx(250e-6)
    assert doc["fence"]["polls"]["p50"] == 2
    received = doc["decode_receive"]
    assert received["complete_s"]["p50"] == pytest.approx(30e-6)
    assert received["hand_in_s"]["p50"] == pytest.approx(1e-3)
    assert doc["router"]["line1_to_send_s"]["p50"] == pytest.approx(40e-6)
    assert doc["router"]["line2_to_drop_s"]["p50"] == pytest.approx(1e-6)

    # Each names the files it read, and their digest over their bytes in order.
    named = doc["early_answer_s"]["source"]
    files = [
        root / "prefill" / "steps" / n for n in ("dp0.early.jsonl", early.FRONTEND)
    ]
    assert named["files"] == [f"cal1/prefill/steps/{f.name}" for f in files]
    digests = "".join(hashlib.sha256(f.read_bytes()).hexdigest() for f in files)
    assert named["sha256"] == hashlib.sha256(digests.encode()).hexdigest()
    assert doc["router"]["source"]["files"] == ["cal1/router.stamps"]


def test_a_record_without_the_new_stamps_names_what_it_lacks(tmp_path):
    """A record from before the stamps (its sides' steps, no chunk, early or
    router file) fits nothing and says why for each."""
    for side in ("prefill", "decode"):
        (tmp_path / side / "steps").mkdir(parents=True)
    doc = fit_handoff([tmp_path])
    assert set(doc["unfitted"]) == {
        "chunk_link",
        "publication_to_write_s",
        "early_answer_s",
        "final_write",
        "kv_write_req_s",
        "fence",
        "decode_receive",
        "router",
    }
    assert "ATOM_COMPASS_ROUTER_STAMPS" in doc["unfitted"]["router"]


def test_a_directory_with_no_deployment_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no prefill and decode instance"):
        cli.main(["fit", "handoff", str(tmp_path), "--out", str(tmp_path / "x")])


def test_the_link_fit_recovers_latency_and_bandwidth():
    rows = [(n, LATENCY + n / BANDWIDTH) for n in (2**16, 2**20, 2**24, 2**27)]
    assert link(rows) == pytest.approx((LATENCY, BANDWIDTH), rel=1e-9)
