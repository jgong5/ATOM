# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`scripts/compass/pair/derive_admit.py`: a side pair's admit inputs from a synthetic 1P1D record, read by the fit
that consumes them. CPU only, stdlib fixtures."""

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "scripts" / "compass" / "pair"
US = 1000
# per arrival: client send (us), body bytes, template and prep (us). Arrival 1's template ends after arrival 2's,
# and its long prep hands it to the engine last
ARRIVALS = [
    (100, 10_000, 200, 200),
    (1100, 20_000, 1500, 3000),
    (2100, 30_000, 200, 200),
    (3100, 40_000, 200, 200),
]
LINE = [0, 2, 3, 1]  # the arrival on each routes line, in hand-off order
# per routes line: the rank it names, the rank that ran it, its prompt tokens
RANKS = [(0, 0, 1000), (1, 1, 3000), ([0], 0, 4000), (1, 0, 2000)]


def run(tool, *args):
    cmd = [sys.executable, TOOLS / tool, *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def step(n, enter_us, exit_us, batch=(), named=(), **kv):
    return {
        "step": n,
        "batch": batch,
        "named": named,
        "t_enter_ns": enter_us * US,
        "t_exit_ns": exit_us * US,
        **kv,
    }


def record(tmp_path):
    """The prefill side's intake stamps, steps and hand-offs, the decode side's transfers and the client's export."""
    st = tmp_path / "dep/prefill/steps"
    st.mkdir(parents=True)
    stamps, tok, sends = [], [], {}
    for a, (cs, size, tmpl, prep) in enumerate(ARRIVALS):
        app = cs + 50 + size // 1000  # the head lag: 1 ns a body byte
        b0, th = app + 5, 32 if prep > 1000 else 31
        t0 = b0 + 110
        w0 = t0 + tmpl + 10
        w1 = w0 + 5 + prep + 5
        sends[a] = w1 + 10
        for kind, s, e, t, n in [
            ("app", app, app, 11, 0),
            ("body", b0, b0 + 100, 11, size),
            ("tmpl", t0, t0 + tmpl, 22 if tmpl > 1000 else 21, size // 4),
            ("wait", w0, w1, 11, 0),
            ("prep", w0 + 5, w0 + 5 + prep, th, 0),
            ("send", w1 + 5, w1 + 10, 11, 0),
        ]:
            stamps.append((e, f"{e * US} {t} {kind} {s * US} {n} {e - s} 0"))
        tok.append(
            {
                "call": "segment",
                "thread": th,
                "t_start_ns": (w0 + 6) * US,
                "t_end_ns": (w0 + 4 + prep) * US,
                "tokens": a,
                "compared_chars": 7,
            }
        )
    (st / "intake.stamps").write_text("".join(s + "\n" for _, s in sorted(stamps)))
    jsonl(st / "tokenizer.jsonl", tok)
    jsonl(st / "routes.jsonl", [{"key": "k", "rank": r} for r, _, _ in RANKS])
    hand = {0: [{"t_out_put_ns": 1}], 1: []}  # a line without t_recv_ns is skipped
    for i, (_, ran, prompt) in enumerate(RANKS):
        hand[ran].append(
            {"t_recv_ns": sends[LINE[i]] * US + 1, "prompt_tokens": prompt}
        )
    for r, rows in hand.items():
        jsonl(st / f"dp{r}.handoff.jsonl", rows)
    jsonl(
        st / "dp0.jsonl",
        [
            step(0, 800, 900, [[0, 512, 512]], kv=[[0, "load", 0, 256]]),
            step(1, 950, 1000, [[0, 488, 1000]], [[0, "k", "x"]]),
            step(2, 1001, 1002),  # no rows: adds nothing
            step(
                3,
                3800,
                3900,
                [[2, 4000, 4000]],
                [[2, "k", "x"]],
                kv=[[2, "save", 0, 0]],
            ),
            step(4, 5900, 6000, [[3, 2000, 2000]], [[3, "k", "x"]]),
        ],
    )
    jsonl(st / "dp1.jsonl", [step(0, 2800, 2900, [[1, 3000, 3000]], [[1, "k", "x"]])])
    xfers = [
        {"remote_dp_rank": ran, "transfer_id": i, "response_id": f"r{LINE[i]}"}
        for i, (_, ran, _) in enumerate(RANKS)
    ]
    jsonl(tmp_path / "dep/decode/steps/transfers.jsonl", xfers)
    art = tmp_path / "pt/artifacts"
    art.mkdir(parents=True)
    metrics = {k: {"value": 5} for k in ("time_to_first_token", "request_latency")}
    md = [{"benchmark_phase": "profiling", "x_request_id": a} for a in range(3)]
    md += [{"benchmark_phase": "warmup", "x_request_id": 3}]
    # a gzipped export reads as the plain one
    with gzip.open(art / "profile_export.jsonl.gz", "wt") as f:
        f.writelines(json.dumps({"metadata": m, "metrics": metrics}) + "\n" for m in md)
    raw = [{"metadata": m, "start_perf_ns": c * US} for m, (c, *_) in zip(md, ARRIVALS)]
    for a, r in enumerate(raw):
        r["responses"] = [{"text": json.dumps({"id": f"r{a}"})}]
    jsonl(art / "profile_export_raw.jsonl", raw)
    return st


def derive(*args):
    p = run("derive_admit.py", *args)
    assert p.returncode == 0, p.stderr


def test_cohort_and_segments_feed_fit_admit(tmp_path):
    st, coh, seg = record(tmp_path), tmp_path / "coh.json.gz", tmp_path / "seg.json.gz"
    derive("cohort", "c", tmp_path / "dep", tmp_path / "pt", "--out", coh)
    got = read_gz(coh)
    stats = got["stats"]["prefill"]
    assert got["T0"] == 100 * US and (stats["matched"], stats["bad_rank"]) == (4, 1)
    keys = ("seq", "rank", "route_i", "rid", "prof", "prompt", "loaded", "done", "D")
    assert [tuple(r[k] for k in keys) for r in got["rows"]] == [
        (0, 0, 0, "r0", 1, 1000, 256, 1000 * US, 0),
        (2, 0, 2, "r3", 0, 4000, 0, 3900 * US, 0),
        (3, 0, 3, "r1", 1, 2000, 0, 6000 * US, 0),  # its line names rank 1
        (1, 1, 1, "r2", 1, 3000, 0, 2900 * US, 0),
    ]
    first = got["rows"][0]
    assert first["chunks"] == [[800 * US, 900 * US, 512], [950 * US, 1000 * US, 488]]
    assert (first["load_t"], first["fe_send"], first["recv"]) == (
        800 * US,
        705 * US,
        705 * US + 1,
    )

    derive("seg", "s", st, coh, 0, "--out", seg)
    # each profiled request's own stamps: its head lag of 1 ns a byte, its bytes, its tokenizer call
    assert [
        (r["k"], r["app"] - r["cs"], r["bytes"], r["segtok"])
        for r in read_gz(seg)["rows"]
    ] == [(0, 60 * US, 10_000, 0), (3, 70 * US, 20_000, 1), (1, 80 * US, 30_000, 2)]
    # sent 0.5 ms to 1.5 ms after the first: arrival 1 alone
    derive("seg", "s", st, coh, 0.0005, "--win", 0.001, "--out", tmp_path / "w.json.gz")
    assert [r["k"] for r in read_gz(tmp_path / "w.json.gz")["rows"]] == [3]
    out = (
        tmp_path / "cal"
    )  # a calibration, its points r/a and r/b derived where the fit reads them
    for point in ("a", "b"):
        (out / "derived/r" / point).mkdir(parents=True)
        shutil.copy(seg, out / "derived/r" / point / "seg.json.gz")
    admit = {"runs": {"r": ["a", "b"]}}
    (tmp_path / "pair.json").write_text(json.dumps({"params": {"admit": admit}}))
    p = run("fit_admit.py", out, tmp_path / "pair.json")
    assert p.returncode == 0, p.stderr
    head = json.loads((out / "params/head.json").read_text())
    assert head["fit"]["n"] == {"r_a": 3, "r_b": 3}


def test_refusals(tmp_path):
    st, dep, out = record(tmp_path), tmp_path / "dep", tmp_path / "o.json.gz"
    (dep / "run_file.json").write_text("{}")  # a simulated run
    p = run("derive_admit.py", "cohort", "c", dep, tmp_path / "pt", "--out", out)
    assert p.returncode != 0 and "not a real 1P1D deployment" in p.stderr
    lines = (st / "intake.stamps").read_text().splitlines(True)
    lines.remove(next(line for line in lines if " wait " in line))
    (st / "intake.stamps").write_text("".join(lines))
    p = run("derive_admit.py", "seg", "s", st, "-", 0, "--out", out)
    assert p.returncode != 0 and "4 send, 3 wait" in p.stderr


def test_a_record_without_wait_stamps_joins_each_request_by_its_pool_job(tmp_path):
    # A frontend whose recording hook stamped no wait: each pool job's prep, inside its wait, stands in for it
    st, coh = record(tmp_path), tmp_path / "coh.json.gz"
    derive("cohort", "c", tmp_path / "dep", tmp_path / "pt", "--out", coh)
    derive("seg", "s", st, coh, 0, "--out", tmp_path / "waited.json.gz")
    lines = (st / "intake.stamps").read_text().splitlines(True)
    (st / "intake.stamps").write_text("".join(x for x in lines if " wait " not in x))
    derive("seg", "s", st, coh, 0, "--out", tmp_path / "prep.json.gz")
    waited = read_gz(tmp_path / "waited.json.gz")["rows"]
    unwaited = [{k: v for k, v in r.items() if k not in ("w0", "w1")} for r in waited]
    assert read_gz(tmp_path / "prep.json.gz")["rows"] == unwaited
    # still one pool job a request
    lines = (st / "intake.stamps").read_text().splitlines(True)
    lines.remove(next(line for line in lines if " prep " in line))
    (st / "intake.stamps").write_text("".join(lines))
    p = run("derive_admit.py", "seg", "s", st, coh, 0, "--out", tmp_path / "o.json.gz")
    assert p.returncode != 0 and "4 send, 3 prep" in p.stderr


def test_an_early_handoff_record_joins_decode_by_the_prefill_transfer_ids(tmp_path):
    # Under early handoff the prefill server names each transfer `early-<uuid>`: its own transfers map the response id
    # a step names a request by to it, and the decode side's transfers name it in place of the prefill request id
    st, coh = record(tmp_path), tmp_path / "coh.json.gz"
    derive("cohort", "c", tmp_path / "dep", tmp_path / "pt", "--out", coh)
    plain = read_gz(coh)["rows"]
    for f in ("dp0.jsonl", "dp1.jsonl"):
        steps = [json.loads(x) for x in (st / f).read_text().splitlines()]
        for s in steps:
            s["named"] = [[q, k, f"p{q}"] for q, k, *_ in s["named"]]
        jsonl(st / f, steps)
    dec = tmp_path / "dep/decode/steps/transfers.jsonl"
    xfers = [json.loads(x) for x in dec.read_text().splitlines()]
    early = [t | {"transfer_id": f"early-{t['transfer_id']}"} for t in xfers]
    own = [
        {
            "response_id": f"p{t['transfer_id']}",
            "remote_dp_rank": 0,
            "transfer_id": e["transfer_id"],
        }
        for t, e in zip(xfers, early)
    ]
    jsonl(st / "transfers.jsonl", own)
    jsonl(dec, early)
    derive("cohort", "c", tmp_path / "dep", tmp_path / "pt", "--out", coh)
    assert read_gz(coh)["rows"] == plain and sum(r["prof"] for r in plain) == 3
