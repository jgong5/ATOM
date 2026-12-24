# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Split DP2's TTFT over TP2's by request, from ttft_split.sh's three serves.

Reads a tar of ``<serve>/run<n>/`` with ``run.json``, ``server.log`` and
``artifacts/profile_export.jsonl`` on stdin.
"""

import json
import math
import re
import sys
import tarfile

from compass.engines import topology

SERVES = ("tp2", "tp1", "dp2")
BATCH = re.compile(
    r"^\[\S+ \S+ (?:DP(\d+) )?.*\] Prefill batch, #new-seq: (\d+), "
    r"#new-token: (\d+), #cached-token: (\d+), .*#pending-token: (\d+),"
)


def prefills(log):
    """(rank, new tokens, cached tokens, chunks) of each request of a log.

    One request is in the server at a time, so its chunks are the lines up to
    the one that leaves no prompt token pending."""
    requests, chunks = [], []
    for line in log.splitlines():
        if "Prefill batch" not in line:
            continue
        rank, seqs, new, cached, pending = map(int, BATCH.match(line).groups("0"))
        assert seqs == 1, line
        chunks.append((rank, new, cached))
        if not pending:
            assert len({c[0] for c in chunks}) == 1, chunks
            requests.append(
                (rank, sum(c[1] for c in chunks), chunks[0][2], len(chunks))
            )
            chunks = []
    return requests


def serve(files, name):
    """{(conversation, turn): (rank, new, cached, chunks, TTFT ns)} of one run."""
    records = [
        json.loads(line)
        for line in files[f"{name}/artifacts/profile_export.jsonl"].splitlines()
    ]
    records.sort(key=lambda r: r["metadata"]["request_start_ns"])
    out, end = {}, 0
    # Requests are sent in turn, so the log's order is theirs; a request the
    # run's end cut off is in the log alone, and last.
    log = prefills(files[f"{name}/server.log"])
    assert len(records) <= len(log), (name, len(records), len(log))
    for r, (rank, new, cached, chunks) in zip(records, log):
        meta, metrics = r["metadata"], r["metrics"]
        assert not r.get("error") and not meta["was_cancelled"], r
        assert meta["request_start_ns"] >= end, f"{name}: two requests overlap"
        end = meta["request_end_ns"]
        prompt = metrics["usage_prompt_tokens"]["value"]
        assert new + cached == prompt, (name, meta["turn_index"], new, cached, prompt)
        ttft = round(metrics["time_to_first_token"]["value"] * 1e6)
        key = (meta["conversation_id"], meta["agent_depth"], meta["turn_index"])
        assert key not in out, key
        out[key] = (rank, new, cached, chunks, ttft)
    mean = sum(r[4] for r in out.values()) / len(out) / 1e6
    cut = len(log) - len(out)
    print(f"{name}: {len(out)} finished, mean TTFT {mean:.2f} ms, {cut} cut off")
    return out


def main():
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        files = {m.name: tar.extractfile(m).read().decode() for m in tar if m.isfile()}
    runs = {s: [serve(files, f"{s}/run{n}") for n in (1, 2)] for s in SERVES}
    for s, (one, two) in runs.items():
        spread = max((abs(one[k][4] - two[k][4]) for k in one.keys() & two), default=0)
        print(f"{s}: runs equal: {one == two}, largest TTFT difference {spread} ns")
    tp2, tp1, dp2 = (runs[s][0] for s in SERVES)

    table = {s: topology(json.loads(files[f"{s}/run1/run.json"]))[0] for s in SERVES}
    hop_ns = 1e9 * (
        table["dp2"].lookahead("frontend->controller:request")
        + table["dp2"].lookahead("controller->scheduler-dp0:request#dp0")
        - table["tp1"].lookahead("frontend->scheduler:request#dp0")
    )
    print(f"the controller hop's lookahead: {hop_ns / 1e3:.3f} us\n")

    print("each serve: new tokens, cached tokens, chunks, TTFT ms")
    print("turn rank |" + "|".join(f"{s:^32}" for s in SERVES) + "| DP2-TP1 us")
    matched = []
    every = tp2 | tp1 | dp2
    for key in sorted(every, key=lambda k: (k[0], k[2], k[1])):
        turn = f"{key[2]:4}" + (f" depth {key[1]}" if key[1] else "")
        if absent := [s for s in SERVES if key not in runs[s][0]]:
            print(f"{turn} not matched: not finished under {', '.join(absent)}")
            continue
        a, b, c = tp2[key], tp1[key], dp2[key]
        cells = "|".join(
            f"{r[1]:7}{r[2]:7}{r[3]:3}{r[4] / 1e6:14.6f} " for r in (a, b, c)
        )
        note = ""
        if b[1:4] == c[1:4]:
            over = abs(c[4] - b[4]) > hop_ns + 2  # each TTFT is rounded to 1 ns
            note = " equal tokens" + (", OVER THE HOP" if over else "")
        if a[1:4] == b[1:4]:
            matched.append((a[4], b[4], c[4]))
        else:
            note += " not matched: TP1 and TP2 tokens or chunks differ"
        print(f"{turn} {c[0]:4} |{cells}| {(c[4] - b[4]) / 1e3:11.3f}{note}")
    if not matched:
        sys.exit("no request matched: no shares")

    a, b, c = map(sum, zip(*matched))
    whole = math.log(c / a)
    print(f"\n{len(matched)} matched requests, summed TTFT ms: ", end="")
    print(f"TP2 {a / 1e6:.3f}, TP1 {b / 1e6:.3f}, DP2 {c / 1e6:.3f}")
    print(f"R = DP2/TP2 = {c / a:.4f}")
    for name, ratio in (
        ("DP2/TP1 (routing + hop)", c / b),
        ("TP1/TP2 (one device)", b / a),
    ):
        print(f"{name} = {ratio:.4f}, {100 * math.log(ratio) / whole:.1f}% of ln R")


main()
