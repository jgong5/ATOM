# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6284: the price with what beside.py's controls read and nothing fitted to a launch: `phases.py DIR ROOT`, DIR with sets.npz, ROOT with the records of #6148 and #6229.
A working group is its start and first key tile (phase 0), the other key tiles (1), then its rows' end (2); a returning one is phase 3; phase 4 is a group at its recorded time."""
import heapq, json, multiprocessing, sys

import numpy as np

import place
from units import COST, SPEED

NINE = [(61420, 6), (61420, 80), (61420, 90), (61420, 109), (6229, 68), (622900, 15), (622900, 76), (61420, 31), (622900, 86)]
SETS = [(s, i) for s in (6142, 61420, 6229, 622900) for i in range(120)]
GAP, LAUNCH, SPREAD = 0.36, 2.7, 0.75                            # us from an end to the next start on that place, of a launch past its groups, sd between equal groups
RETURN, BESIDE, SLOWED = 0.48, (1.54, 1.19), (0.983, 0.955)      # a returning group alone, beside a working one whose key tiles are the diagonal's or all by pixel, and that one's speed
KEYS = {(0, 0): (0.81, 0.60), (0, 1): (0.85, 0.60), (1, 0): (0.79, 0.66), (1, 1): (0.845, 0.65)}  # speeds of the older and the younger in their key tiles, 1: all by pixel
MIXED = {(0, 0): (0.95, 0.95), (0, 1): (0.55, 0.97), (0, 2): (1, 1), (1, 0): (0.97, 0.55), (1, 2): (0.3, 1), (2, 0): (1, 0.95), (2, 1): (1, 0.3), (2, 2): (0.65, 0.5)}  # by phase: (1, 0) is read, the others are set between the pairs and not each controlled
PARTS = "none", "returning", "pairs", "own times", "launch", "spread"


def phases(w, m, old=False):
    """us alone of each group's phases, us more for a launch's first groups, and whether all its key tiles are by pixel"""
    works, rows, n, pixel = w[:, 0], w[:, 1], w[:, 2], w[:, 3]
    part = pixel == n
    if old:
        us, first = w @ COST[m] * works, (COST[m][0] + COST[m][2]) * works
        return np.stack((first, us - first, 0 * us), 1), 0 * us, part
    more = np.where(part, n - 1, pixel - 1)
    if m == 64: return np.stack((19.3 + 0.017 * rows, 9.0 * (n - 1) + 1.35 * more, 0 * rows), 1).clip(0) * works[:, None], 0 * rows, part
    return np.stack((16.5 + 0 * rows, 9.57 * (n - 1) + 1.8 * more, np.interp(rows, [1, 64, 128], [0, 3.5, 9])), 1).clip(0) * works[:, None], 7 - 0.012 * rows, part


def speeds(a, b, pa, pb, put):
    """of the older, in phase a, and of the younger"""
    if a == 4: return 1, 1 if b in (3, 4) else speeds(1, b, pa, pb, put)[1]
    if b == 4: return 1 if a == 3 else speeds(a, 1, pa, pb, put)[0], 1
    if a == 3 and b == 3: return 1, 1
    if 3 in (a, b):
        if put == "returning": return SPEED
        x, p = (a, pa) if b == 3 else (b, pb)
        two = (SLOWED[p], RETURN / BESIDE[p]) if x < 2 else (1, 1)
        return two if b == 3 else two[::-1]
    return SPEED if put == "pairs" else KEYS[pa, pb] if a == b == 1 else MIXED[a, b]


def walk(us, cold, part, returns, noise, put="", own=None):
    """us at which a die ends its groups, launched in order, each on its engine's next unit in turn with a place free. noise: (groups, engines) us; own: recorded us, 0 for none"""
    count, engines = noise.shape
    on, room, at, plan, last = [[] for _ in range(5 * engines)], [[0.0, 0.0] for _ in range(5 * engines)], [0.0] * 5 * engines, [0] * 5 * engines, [4] * engines
    ends, t, n, done = [], 0.0, 0, 0.0
    us, cold, part, returns, noise = us.tolist(), cold.tolist(), [int(x) for x in part], returns.tolist(), noise.tolist()
    def rates(l): return (1,) if len(l) < 2 else speeds(l[0][1], l[1][1], l[0][2], l[1][2], put)
    def settle(u):
        nonlocal done
        left = []
        for x, v in zip(on[u], rates(on[u])):
            x[0] -= (t - at[u]) * v
            while x[0] <= 1e-6 and x[1] < 2: x[1] += 1; x[0] += us[x[3]][x[1]]
            if x[0] > 1e-6: left.append(x); continue
            room[u].append(t + GAP)
            heapq.heappush(ends, (t + GAP, -1, 0))
            done = t
        on[u], at[u] = left, t
    def push(u):
        plan[u] += 1
        if on[u]: heapq.heappush(ends, (t + min(max(x[0], 0) / v for x, v in zip(on[u], rates(on[u]))), u, plan[u]))
    while True:
        while n < count * engines:
            g, e = divmod(n, engines)
            u = next((x for d in range(1, 6) if min(room[x := 5 * e + (last[e] + d) % 5], default=1e99) <= t + 1e-9), None)
            if u is None: break
            room[u].remove(min(room[u]))
            settle(u)
            if returns[g]: x = [(COST[128][4] - GAP if put == "returning" else RETURN) + 1.4 * (t < 1), 3, 0, g]
            elif own is not None and own[g][e] > 0: x = [own[g][e], 4, part[g], g]
            else: x = [us[g][0] + max(noise[g][e], -5) + cold[g] * (t < 5), 0, part[g], g]
            on[u].append(x)
            push(u)
            last[e], n = u % 5, n + 1
        if not ends: return done
        end, u, p = heapq.heappop(ends)
        t = max(t, end)
        if u >= 0 and p == plan[u]: settle(u); push(u)


def price(req, put="", own=None, draws=15):
    w, m = place.work(req)
    r, x = np.random.default_rng(0), phases(w, m, put == "own times")
    sd, launch = 1.17 if put == "spread" else SPREAD, 7.75 if put == "launch" else LAUNCH
    if own is None: own = [None] * draws
    return np.mean([launch + max(walk(*x, w[:, 4] > 0, y, put, None if o is None else o[:, die::4].tolist()) for die, y in enumerate(sd * r.normal(size=(4, len(w), 4)))) for o in own])


def of(d, s, i, put):
    req = [tuple(x) for x in place.drawn(seed=s)[i]]
    if put == "today": return np.mean(place.price(req, {m: np.r_[7.75, c] for m, c in COST.items()}, SPEED, 1.17))
    if put != "recorded": return price(req, put)
    from beside import groups
    (w, m), g = place.work(req), groups(np.load(f"{d}/sets.npz"), f"set {s} {i}")
    us = phases(w, m)[0].sum(1)
    short = (us > 0) & (us < 0.4 * us.max())
    return price(req, own=[*np.where(short[:, None] & (g[..., 0] >= 0), g[..., 1] - g[..., 0], 0)] * 3)


def mean90(root):
    """us of each random launch, the mean of #6229's 90 passes in 6 processes"""
    us = []
    for d in ("rec1", "rec"):
        a, *more = (json.load(open(f"{root}/d6229/{d}/{f}.json")) for f in ("shift", "again1", "again2"))
        us += [[a[f"plain {i}"] for i in range(240)] + json.loads(str(np.load(f"{root}/d6229/{d}/new.npz")["ms"])), *([t[f"{s} {i}"] for s, i in SETS] for t in more)]
    return 1e3 * np.mean(us, (0, 2))


def main(d, root):
    read, ms, z = mean90(root), json.loads(str(np.load(f"{d}/sets.npz")["ms"])), np.load(f"{d}/sets.npz")
    nine, today = [SETS.index(x) for x in NINE], None
    def line(name, us):
        e = 100 * (us / read - 1)
        print(f"{name}: over 10%: {(abs(e[nine]) > 10).sum()} of the nine, {(abs(e) > 10).sum()} of 480 | off by p50, p90 {np.percentile(abs(e), 50):.1f}, {np.percentile(abs(e), 90):.1f} | the nine", *e[nine].round(1))
        return e
    print("against the mean of 90 passes, the nine:", *NINE)
    line("read here, plain", 1e3 * np.array([np.mean(ms[f"plain {s} {i}"]) for s, i in SETS]))
    from beside import groups
    line(f"read here, the recorded groups' span and {LAUNCH} us", LAUNCH + np.array([groups(z, f"set {s} {i}")[..., 1].max((1, 2)).mean() for s, i in SETS]))
    with multiprocessing.Pool(48) as pool:
        for put in ("today", *PARTS, "recorded"):
            name = {"today": "today's price", "none": "the price from the controls", "recorded": "the same, its groups under 0.4 of the longest at their recorded times"}.get(put, f"the same, but {put} as today")
            e = line(name, np.array(pool.starmap(of, [(d, s, i, put) for s, i in SETS], 4)))
            if put == "today": today = e
            if put == "none": print("  over 10%, and not today:", *(f"{s}/{i} {x:+.1f}" for (s, i), x, y in zip(SETS, e, today) if abs(x) > 10 >= abs(y)))


if __name__ == "__main__":
    main(*sys.argv[1:])
