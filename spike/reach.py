# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""#4346's reading: how many of a rank's local experts EP decode rows reach,
live against uniform routing of the same rows, by the step's group rows.

    python3 spike/reach.py STEPS[:A-B] [STEPS[:A-B] ...]

Each STEPS is a cell's step record directory with reach_probe.py's dumps
(dp<r>.jsonl, dp<r>.ids.jsonl, dp<r>.ids for every DP rank); with :A-B, its
steps A to B - 1 alone (`reach_cell.sh` logs each client run's). A group decode
step is one every rank recorded where each rank is decode (every row decode)
or a dummy, and one at least decodes; each recording's first step holds graph
capture, so it is dropped. Its group rows are its decode ranks' real rows. Per
layer and rank r of the step, from every decode rank's rows' expert ids, rank
r's own experts (a block of E = experts / ranks, as with EPLB off): rows
received (rows with one there), experts reached and the busiest one's tokens.
Uniform draws each step's rows' top-k ids again, distinct, from every expert,
once per layer, seeded. Bins by group rows; per bin p50 and p90 of each,
uniform's mean reach E(1 - (1 - 1/E)^d), d = rows * k / ranks, the mean reach
of each, and live over uniform reach at p50 and at the mean, which a one-expert
step of a p50 moves less. At one row the mean is k / ranks whatever the routing:
a row's k distinct experts sum to k over the ranks.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXPERTS, RANKS, K, HASH = 384, 8, 6, 3
E = EXPERTS // RANKS
BINS = {1: (1, 1), 2: (2, 2), 4: (3, 5), 8: (6, 11), 16: (12, 22), 32: (23, 45), 64: (46, 90),
        128: (91, 180), 256: (181, 360)}


def ranks(d):
    """Per rank: step -> (kind, decode rows, ids [layers, rows, k])."""
    out = []
    for r in range(RANKS):
        kind = {}
        for line in map(json.loads, open(d / f"dp{r}.jsonl")):
            rows = line["rows"]
            k = "dummy" if line["is_dummy_run"] else "decode" if all(x[2] for x in rows) else "other"
            kind[line["step"]] = (k, sum(x[0] for x in rows))
        data = np.fromfile(d / f"dp{r}.ids", dtype=np.int16)
        steps = {}
        for p in map(json.loads, list(open(d / f"dp{r}.ids.jsonl"))[1:]):
            if p["step"] not in kind:  # a line the record had not written
                continue
            n = p["layers"] * p["real"] * K
            ids = data[p["off"] // 2 : p["off"] // 2 + n].reshape(p["layers"], p["real"], K)
            steps[p["step"]] = (*kind[p["step"]], ids)
        out.append(steps)
    return out


def stats(ids):
    """[draws, layers?, rows, k] ids -> received, reached, busiest, each [..., RANKS]."""
    assert ids.min() >= 0, "a decode row routed to no expert"
    lead = ids.shape[:-2]
    flat = ids.reshape(-1, ids.shape[-2] * K)
    flat = flat + EXPERTS * np.arange(len(flat))[:, None]
    counts = np.bincount(flat.ravel(), minlength=len(flat) * EXPERTS)
    counts = counts.reshape(*lead, RANKS, E)
    hit = np.zeros((*ids.shape[:-1], RANKS), bool)
    np.put_along_axis(hit, ids // E, True, axis=-1)
    return hit.sum(-2), (counts > 0).sum(-1), counts.max(-1)


def uniform(rows, draws, rng, chunk=4096):
    """`draws` group steps of `rows` rows, each row's k ids distinct."""
    out = []
    for n in [chunk] * (draws // chunk) + [draws % chunk] * (draws % chunk > 0):
        ids = rng.integers(0, EXPERTS, (n, rows, K))
        while (dup := (np.diff(np.sort(ids, -1), axis=-1) == 0).any(-1)).any():
            ids[dup] = rng.integers(0, EXPERTS, (int(dup.sum()), K))
        out.append(stats(ids))
    return [np.concatenate(x) for x in zip(*out)]


def main(dirs):
    live = defaultdict(lambda: [[] for _ in range(4)])  # rows -> received, reached, busiest, hash
    kinds = defaultdict(int)
    for arg in dirs:
        d, _, window = arg.partition(":")
        lo, hi = map(int, window.split("-")) if window else (0, 1 << 62)
        per = ranks(Path(d))
        for s in sorted(set.intersection(*(set(p) for p in per))):
            if not lo <= s < hi:
                continue
            got = [p[s] for p in per]
            kinds[tuple(sorted({g[0] for g in got}))] += 1
            if any(g[0] == "other" for g in got) or all(g[0] == "dummy" for g in got):
                continue
            dec = [g[2] for g in got if g[0] == "decode"]
            assert all(g[2].shape[1] == g[1] for g in got if g[0] == "decode"), f"{d} step {s}"
            ids = np.concatenate(dec, axis=1).astype(np.int64)  # [layers, rows, k]
            for i, v in enumerate(stats(ids)):
                live[ids.shape[1]][i].append(v)
            live[ids.shape[1]][3].append(np.arange(len(ids)) < HASH)
    print("steps by rank kinds:", dict(kinds))
    rng = np.random.default_rng(4346)
    q = lambda a: tuple(np.percentile(a, (50, 90)))
    print("bin  rows   steps | reached p50 p90 mean | uniform p50 p90 mean | E(1-(1-1/E)^d) | live/uniform p50"
          " mean | busiest p50 p90 | uniform p50 p90 | received p50 | uniform p50")
    for b, (lo, hi) in BINS.items():
        sel = [n for n in live if lo <= n <= hi]
        if not sel:
            print(f"{b:>3}  {lo}-{hi}  0")
            continue
        L, U, mean = [[] for _ in range(3)], [[] for _ in range(3)], []
        for n in sel:
            for i in range(3):
                L[i].append(np.stack(live[n][i]).ravel())
            draws = sum(v.shape[0] for v in live[n][1])
            for i, v in enumerate(uniform(n, draws, rng)):
                U[i].append(v.ravel())
            mean += [E * (1 - (1 - 1 / E) ** (n * K / RANKS))] * len(live[n][1])
        L, U = [np.concatenate(x) for x in L], [np.concatenate(x) for x in U]
        steps = sum(len(live[n][1]) for n in sel)
        (lr50, lr90), (ur50, ur90) = q(L[1]), q(U[1])
        print(f"{b:>3}  {lo}-{hi}  {steps:>6} | {lr50:5.1f} {lr90:5.1f} {L[1].mean():6.2f} |"
              f" {ur50:5.1f} {ur90:5.1f} {U[1].mean():6.2f} | {np.mean(mean):5.1f} |"
              f" {lr50 / ur50 if ur50 else np.nan:5.2f} {L[1].mean() / U[1].mean():5.2f} |"
              f" {q(L[2])[0]:4.0f} {q(L[2])[1]:4.0f} |"
              f" {q(U[2])[0]:4.0f} {q(U[2])[1]:4.0f} | {q(L[0])[0]:5.1f} | {q(U[0])[0]:5.1f}")
        h = np.concatenate([np.broadcast_to(m[:, None], r.shape).ravel()
                            for n in sel for m, r in zip(live[n][3], live[n][1])])
        print(f"     reached p50, hash layers {np.median(L[1][h]):.1f}, gated {np.median(L[1][~h]):.1f}")
    for n in (16, 64):
        if n in live:
            r = np.stack(live[n][1]).ravel()
            u = uniform(n, len(r) // RANKS, rng)[1].ravel()
            print(f"exactly {n} rows: {len(live[n][1])} steps, reached p50 {np.median(r):.1f}"
                  f" against uniform {np.median(u):.1f}: {np.median(r) / np.median(u):.2f},"
                  f" mean {r.mean() / u.mean():.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
