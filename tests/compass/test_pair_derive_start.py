# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`scripts/compass/pair/derive_start.py`: a side pair's start inputs from synthetic records, read by the fit that
consumes them. CPU only, stdlib fixtures."""

import gzip
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from atom.model_engine.dynamic_chunking import chunk_alignment

TOOLS = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "pair"
MS = 10**6
# an aps row's keys beside the aiperf export fields they come from: metadata, then metrics
ROW = ("ph", "conv", "turn", "c", "s", "w", "canc", "depth", "corr")
ROW += ("kb", "isl", "snd", "con", "reuse", "ttft")
MD = (
    "benchmark_phase",
    "conversation_id",
    "turn_index",
    "credit_issued_ns",
    "request_start_ns",
    "worker_id",
)
MD += ("was_cancelled", "agent_depth", "x_correlation_id")
MX = (
    "http_req_data_sent",
    "input_sequence_length",
    "http_req_sending",
    "http_req_connecting",
)
MX += ("http_req_connection_reused", "time_to_first_token")


def run(tool, *args):
    cmd = [sys.executable, TOOLS / tool, *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def derive(*args):
    p = run("derive_start.py", *args)
    assert p.returncode == 0, p.stderr


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_aps_and_conv_rows_feed_aps_fit(tmp_path):
    rnd = random.Random(7)
    convs = {c: rnd.randrange(2, 30) for c in ("t0", "t1", "t0::fa:000", "t1::side")}
    free, values = [0] * 3, []
    for k in range(60):
        w, c = k % 3, rnd.choice(list(convs))
        credit = k * 300_000 + (0 if k < 10 else 10**9)
        start = max(credit, free[w]) + rnd.randrange(100_000, 900_000)
        free[w] = start + 200_000
        phase = "warmup" if k < 10 else "profiling"
        meta = (phase, c, k % 4, credit, start, f"w{w}", False, int("::" in c), c)
        values.append(meta + (rnd.randrange(20, 900), 100 + k, 0.1, 0.0, 1, 50.0 + k))
    export = tmp_path / "pt/artifacts/profile_export.jsonl"
    jsonl(
        export,
        [
            {
                "metadata": dict(zip(MD, v[:9])),
                "metrics": {m: {"value": x} for m, x in zip(MX, v[9:])},
            }
            for v in values
        ],
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    meta = {
        "conversations": [
            {"conversation_id": c, "turns": [{}] * n} for c, n in convs.items()
        ]
    }
    (cache / "manifest.json").write_text(
        json.dumps({"dataset_metadata_json": json.dumps(meta)})
    )
    offsets = {c: {"size": 1000 * n} for c, n in convs.items()}
    (cache / "index.dat").write_text(json.dumps({"offsets": offsets}))

    derive("aps", tmp_path / "pt", tmp_path / "aps.json.gz")
    derive("conv", cache, tmp_path / "conv.json.gz")
    aps = read_gz(tmp_path / "aps.json.gz")
    order = ROW[:6] + ROW[9:] + ROW[6:9]  # the export's row key order
    assert aps["point"] == str(tmp_path / "pt") and aps["n"] == 60
    assert [list(r) for r in aps["rows"]] == [list(order)] * 60
    assert aps["rows"] == [dict(zip(ROW, v)) for v in values]
    assert read_gz(tmp_path / "conv.json.gz")["conv"] == {
        c: [n, 1000 * n] for c, n in convs.items()
    }
    with gzip.open(f"{export}.gz", "wt") as f:  # a gzipped export reads the same
        f.write(export.read_text())
    export.unlink()
    derive("aps", tmp_path / "pt", tmp_path / "gz.json.gz")
    assert read_gz(tmp_path / "gz.json.gz") == aps

    out = (
        tmp_path / "cal"
    )  # a calibration, its point r/pt derived where the fit reads it
    (out / "derived/r/pt").mkdir(parents=True)
    for name in ("aps", "conv"):
        shutil.copy(tmp_path / f"{name}.json.gz", out / f"derived/r/pt/{name}.json.gz")
    start = {"runs": {"r": ["pt"]}, "flags": ["--miss-feats", "mb,convmb"]}
    (tmp_path / "pair.json").write_text(json.dumps({"params": {"aiperf_start": start}}))
    p = run("aps_fit.py", out, tmp_path / "pair.json")
    assert p.returncode == 0, p.stderr
    fit = out / "params/aps_fit.json"
    assert sum(json.loads(fit.read_text())["n_by_class"].values()) == 60


def recv(ms):
    return {
        "t_recv_ns": ms * MS,
        "t_in_put_ns": ms * MS + 1,
        "t_pull_ns": ms * MS + 3,
        "prompt_tokens": 1000,
    }


def step(n, enter_ms, exit_ms, batch=(), dummy=False):
    return {
        "step": n,
        "t_enter_ns": enter_ms * MS,
        "t_exit_ns": exit_ms * MS,
        "is_dummy_run": dummy,
        "batch": batch,
    }


@pytest.mark.parametrize("block", [16, 256])
def test_wakes_over_three_ranks_on_the_records_chunk_grid(tmp_path, block):
    """Three DP ranks: a cut chunk lands on ATOM's chunk grid for the record's KV block, one below the grid's floor
    and one above it, and a dummy beside one peer's rows is not the group's."""
    # 1000 prompt tokens cut at the last grid line below them
    cut = 999 // chunk_alignment(block) * chunk_alignment(block)
    st = tmp_path / "rec/real/prefill/steps"
    jsonl(
        st / "routes.jsonl",
        [{"rank": 0}, {"rank": 1}, {"rank": [2]}, {"rank": 0}, {"rank": 1}],
    )
    jsonl(st / "dp0.handoff.jsonl", [{"t_out_put_ns": 1}, recv(100), recv(40_000)])
    jsonl(st / "dp1.handoff.jsonl", [recv(200)])
    jsonl(st / "dp2.handoff.jsonl", [recv(300)])
    d = {"dummy": True}
    dp0 = [
        step(1, 101, 110, [[0, 1000, 1000]]),
        step(2, 201, 205, **d),
        step(3, 299, 310, [[0, 1, 1001]]),
    ]
    # step 9's line holds no stamps: no step
    jsonl(st / "dp0.jsonl", [*dp0, {"step": 9}, step(4, 40_001, 40_005, [[0, 1, 2]])])
    jsonl(
        st / "dp1.jsonl",
        [
            step(1, 101, 110, **d),
            step(2, 201, 205, **d),
            step(3, 299, 310, [[1, cut, cut]]),
        ],
    )
    dp2 = [step(1, 101, 110, **d), step(2, 201, 205, **d), step(3, 301, 310, **d)]
    jsonl(st / "dp2.jsonl", [*dp2, step(4, 311, 320, [[2, 500, 500]])])
    (st.parent / "run.json").write_text(
        json.dumps({"engine": {"kv_cache_block_size": block}})
    )
    # one profiled request sent at 50 ms: p1's receipts end 30 s after it
    art = tmp_path / "rec/p1/artifacts"
    metrics = {"time_to_first_token": {"value": 1}, "request_latency": {"value": 2}}
    profiled = {"benchmark_phase": "profiling", "x_request_id": "x"}
    jsonl(art / "profile_export.jsonl", [{"metadata": profiled, "metrics": metrics}])
    response = [{"text": json.dumps({"id": "r"})}]
    raw = {
        "metadata": {"x_request_id": "x"},
        "start_perf_ns": 50 * MS,
        "responses": response,
    }
    jsonl(art / "profile_export_raw.jsonl", [raw])

    derive("wakes", tmp_path / "rec", "--out", tmp_path / "w.json.gz")
    rows = read_gz(tmp_path / "w.json.gz")
    keys = ("seq", "rank", "point", "sleeping", "running", "first_kind", "cls")
    assert [tuple(r.get(k) for k in keys) for r in rows] == [
        (0, 0, "p1", True, False, "admit", "whole"),
        (1, 1, "p1", True, False, "gdummy", "trunc"),
        (2, 2, "p1", False, True, "pdummy", "chunk"),
        (3, 0, None, True, False, "busy", None),
    ]
    assert [r["idle_ms"] for r in rows] == [None, 90.0, 95.0, 39_680.0]
    assert rows[1]["q"] == cut and rows[1]["remaining"] == 1000


def test_wakes_refuses_a_record_without_a_prefill_side(tmp_path):
    (tmp_path / "rec/real/prefill0/steps").mkdir(parents=True)
    p = run(
        "derive_start.py", "wakes", tmp_path / "rec", "--out", tmp_path / "w.json.gz"
    )
    assert (
        p.returncode != 0 and "refused" in p.stderr and "real/prefill/steps" in p.stderr
    )
