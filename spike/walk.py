# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6229: place.py's walk with each group's start, end and unit kept, groups whose recorded time is taken as it is, and a place that comes back `late` us after its group ends, or up to `tie` later at random."""
import heapq

import numpy as np


def walk(us, speed, late=0.0, hold=None, tie=0.0):
    """(groups, engines, 3) of one die: start, end, unit. `hold`: the groups whose time is not slowed again by a group beside them."""
    count, engines = us.shape
    more = tie * np.random.default_rng(0).random(us.size)
    todo, held = us.ravel().tolist(), np.zeros(us.size, bool) if hold is None else hold.ravel()
    on, at, plan, last = [[] for _ in range(5 * engines)], [0.0] * 5 * engines, [0] * 5 * engines, [4] * engines
    room, out, ends, t, n = [[0.0, 0.0] for _ in on], np.zeros((us.size, 3)), [], 0.0, 0
    def rates(l): return [1.0 if len(l) < 2 or held[g] else speed[i] for i, (_, g) in enumerate(l)]
    def change(u, add=()):
        left = []
        for (x, g), v in zip(on[u], rates(on[u])):
            x -= (t - at[u]) * v
            if x > 1e-6: left.append((x, g)); continue
            out[g, 1] = t
            room[u].append(t + late + more[g])
            heapq.heappush(ends, (room[u][-1], -1, 0))
        on[u], at[u], plan[u] = left + [*add], t, plan[u] + 1
        if on[u]: heapq.heappush(ends, (t + min(x / v for (x, _), v in zip(on[u], rates(on[u]))), u, plan[u]))
    while True:
        while n < len(todo):
            e = n % engines
            u = next((x for d in range(1, 6) if min(room[x := 5 * e + (last[e] + d) % 5], default=1e99) <= t + 1e-9), None)
            if u is None: break
            room[u].remove(min(room[u]))
            out[n], last[e] = (t, 0, u % 5), u % 5
            change(u, [(todo[n], n)])
            n += 1
        if not ends: return out.reshape(count, engines, 3)
        end, u, p = heapq.heappop(ends)
        t = max(t, end)
        if u >= 0 and p == plan[u]: change(u)
