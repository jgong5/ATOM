# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6148: what a wrong unit does and does not follow from, read from the records alone, on a CPU.
`units.py short random.npz`: groups' own times beside their price. `units.py own random.npz`: the price with groups given their own times. `units.py unit rec.npz random.npz alone.jsonl`: the unit each group took, the last file being #6162's decode kernel. `units.py swap attention.jsonl`: the speeds of one-token groups."""
import collections, json, multiprocessing, sys

import numpy as np
import place

COST = {128: np.array([2.177, 0.077, 9.43, 1.68, 0.596]), 64: np.array([2.765, 0.054, 8.743, 1.062, 0.596])}  # as `place.py show` prints them, by age
SPEED = 0.799, 0.591
ROWS = "nothing", "groups under 50 us in the first 5 us, 5.7 us more", "groups under 50 us and returning ones, each at its recorded time", "the same, at the median of its recorded times over engines and passes"
CASES = [[(1, 6022), (809, 0), (1, 2402)], [(703, 0), (1, 10661)]]


def launches(path):
    """(requests, groups' work, us each is priced alone, records (passes, groups, engines, 5)) of each launch."""
    z = np.load(path)
    for i, r in enumerate(json.loads(str(z["reqs"]))):
        r = [tuple(x) for x in r]
        w, m = place.work(r)
        yield r, w, w @ COST[m], np.stack([z[f"{i}_{p}"].reshape(len(w), 16, 5) for p in range(sum(k.startswith(f"{i}_") for k in z.files))]).astype(float)


def short(path):
    off = collections.defaultdict(list)
    for _, w, us, records in launches(path):
        for e in np.moveaxis(records, 2, 1).reshape(-1, len(w), 5):
            on = ((e[:, None, 4] == e[:, 4]) & (e[:, None, 0] < e[:, 1]) & (e[:, None, 1] > e[:, 0])).sum(1)  # groups on its unit while it lasts, itself one
            for n in range(len(w)):
                start = "first 5 us" if e[n, 0] < 500 else "later"
                if w[n, 4]: off["returns", "beside another" if on[n] > 1 else "alone", start].append((e[n, 1] - e[n, 0]) / 100)
                elif on[n] == 1 and us[n] < 50: off["works under 50 us, over its price", "part-filled tile" if w[n, 2] == w[n, 3] else "full tile", start].append((e[n, 1] - e[n, 0]) / 100 - us[n])
    for k, v in sorted(off.items()): print(*k, f"| {len(v)} groups | us, p50 and p90:", *np.percentile(v, [50, 90]).round(2))


def spans(launch):
    """us from the first start to the last end: recorded, then priced with units in turn and no spread between engines, with each of ROWS changed; the mean of the passes."""
    _, w, us, records = launch
    took, plain = (records[..., 1] - records[..., 0]) / 100, np.repeat(us[:, None], 16, 1)
    small, returns = (w[:, :1] > 0) & (plain < 50), w[:, 4:] > 0
    out = []
    for g, t in zip(records, took):
        rows = [plain, plain + 5.7 * (small & (g[:, :, 0] < 500)), np.where(small | returns, t, plain), np.where(small | returns, np.median(took, (0, 2))[:, None], plain)]
        out.append([g[:, :, 1].max() / 100, *(max(place.walk(x[:, k::4], SPEED) for k in range(4)) for x in rows)])
    return np.mean(out, 0)


def own(path):
    every = list(launches(path))
    got = np.array(multiprocessing.Pool(8).map(spans, every, 4))
    for j, name in enumerate(ROWS, 1):
        print(name, end=" ")
        for seed, half in ((6142, got[:120]), (61420, got[120:])):
            x = half[half[:, 0] >= 100]
            e = abs(x[:, j] / x[:, 0] - 1) * 100
            print(f"| {seed}: largest {e.max():.1f}%, {(e > 10).sum()} of {len(e)} over 10%", end=" ")
        print()
    for (r, _, us, records), x in zip(every, got):
        if r in CASES:
            a, b = np.argsort(-us, kind="stable")[:2]  # the longest request has two groups on each engine
            print(r, "| us read, then priced as in the rows above:", *x.round().astype(int), "| engines of 16 with both long groups on one unit, each pass:", *(records[:, a, :, 4] == records[:, b, :, 4]).sum(1))


def turns(g, places, back):
    """Which unit each group of one engine took, g: its (start, end, unit) in launch order. A choice is read where no group ended in the last `back` or ends in the next 30, in 10 ns, so that the room is known."""
    count, live, last, names = collections.Counter(), [], None, sorted({u for *_, u in g})
    for start, end, u in g if len(names) == 5 else ():
        live = [x for x in live if x[0] > start - back]
        busy = [sum(v == x for _, v in live) for x in names]
        if live and min(live)[0] > start + 30:
            turn = next((x for d in range(1, 6) if busy[x := (names.index(last) + d) % 5] < places), None)
            if turn is not None: count["the same" if busy.index(min(busy)) == turn else "another, as full" if busy[turn] == min(busy) else "another, emptier", "in turn" if names[turn] == u else "not in turn"] += 1
        live.append((end, u))
        last = u
    return count


def _engines(launch):
    return sum((turns(e[:, [0, 1, 4]].tolist(), 2, 1000) for g in launch[3] for e in np.moveaxis(g, 1, 0)), collections.Counter())


def unit(*paths):
    for path in paths:
        if path.endswith("npz"): count = sum(multiprocessing.Pool(8).imap_unordered(_engines, launches(path)), collections.Counter())
        else:  # with under 16 partitions some decode groups return, and those are not recorded
            count = sum((turns(r[2], {"160": 3, "248": 2, "352": 1}[r[0][1]], 300) for r in map(json.loads, open(path)) if len(r) == 3 and r[0][2] >= 16), collections.Counter())
        print(path, "| the emptiest unit, lowest-numbered, is the turn's or another, and what the group took:", dict(count))


def swap(path):
    """The two speeds of one-token groups: the longer lasts T + t (1 - older) / younger with it first and T + t (1 - younger) / older with it second, T and t each group alone."""
    rows = {tuple(map(tuple, r)): 1e3 * np.median(ms) for kind, r, _, ms in map(json.loads, open(path)) if kind == "swap"}
    for c in (4000, 8000, 12000):
        x, y = (1, 16000), (1, c)
        first, second, T = rows[x, (2, 0), y], rows[y, (2, 0), x], (rows[(x, *[(2, 0)] * 3, y)] + rows[(y, *[(2, 0)] * 3, x)]) / 2
        a, b = (first - T) / (t := (place.work([y])[0] @ COST[128])[0]), (second - T) / t
        print(f"(1, 16000) beside (1, {c}): the older's speed {(1 - a) / (1 - a * b):.3f}, the younger's {(1 - b) / (1 - a * b):.3f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
