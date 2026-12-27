# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6148: which compute unit runs each group of SGLang's prompt attention, how two groups share one, and the price that follows, on one MI308X.
place.py patch CK, then build, make the kernel that records its groups; record rec.npz, record random.npz 5 random and attention attention.jsonl measure; `show DIR` prints the tables from those three in DIR, on a CPU. KFD_GPU is the card's KFD id."""
import collections, glob, heapq, json, multiprocessing, os, random, statistics, sys

import numpy as np

HEADER = "include/ck_tile/ops/fmha/kernel/fmha_batch_prefill_kernel.hpp"
RECORD = """    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        const auto clock = [] {
            uint64_t t;
            asm volatile("s_memrealtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(t));
            return t;
        };
        const uint64_t start = clock();
        run_group(kargs);
        // records: after the page lengths of the launch, 4 numbers a wave
        const int32_t* lens = nullptr;
        if constexpr(kKVLookupTable == BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D)
            lens = kargs.page_table.kv_last_page_lens;
        if(lens == nullptr || threadIdx.x % 64 != 0)
            return;
        uint32_t hw, xcc;
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
        const uint64_t group = blockIdx.x + gridDim.x * (blockIdx.y + static_cast<uint64_t>(gridDim.y) * blockIdx.z);
        auto* at = reinterpret_cast<uint64_t*>(const_cast<int32_t*>(lens + (gridDim.y + 1) / 2 * 2)) + 4 * (4 * group + threadIdx.x / 64);
        at[0] = start;
        at[1] = clock();
        at[2] = hw;
        at[3] = xcc;
    }

    CK_TILE_DEVICE void run_group(Kargs kargs) const
"""


def patch(ck):
    """A copy of Composable Kernel whose prompt attention stores each group's start, end and unit where a launch passes room for it."""
    path, entry = f"{ck}/{HEADER}", "    CK_TILE_DEVICE void operator()(Kargs kargs) const\n"
    text = open(path).read()
    assert text.count(entry) == 1
    open(path, "w").write(text.replace(entry, RECORD))


def build():
    import torch
    from aiter import mha_batch_prefill_func
    x, i = torch.zeros(8, 32, 128, dtype=torch.bfloat16), torch.tensor([0, 8], dtype=torch.int32)
    mha_batch_prefill_func(x, x[:, :8], x[:, :8], i, i, torch.arange(8, dtype=torch.int32), 8, 8, softmax_scale=128 ** -0.5, causal=True)


def evicted():
    files = glob.glob(f"/sys/class/kfd/kfd/proc/*/stats_{os.environ['KFD_GPU']}/evicted_ms")
    assert files, "no evicted_ms to read"
    return sum(int(open(f).read()) for f in files)


def drawn(count=120, seed=6142):
    """#6142's random launches, each a list of requests as (new tokens, cached)."""
    r, out = random.Random(seed), []
    while len(out) < count:
        one = [r.random() < 1 / 3 for _ in range(r.randint(1, 17))]
        l = [(1, r.randint(1, 16000)) if o else (int(2 ** r.uniform(1, 14)), r.choice((0, r.randint(1, 16000)))) for o in one]
        if not all(one) and sum(q for q, _ in l) <= 16384: out.append(l)
    return out


MISSED = [[(1, 527), (67, 0), (7, 0), (632, 0), (73, 0), (463, 0), (183, 18), (10, 0), (113, 0), (1, 11108), (118, 1717), (705, 13047), (1, 1593)],
          [(487, 359), (1, 3072), (64, 3255), (124, 10004), (1, 7437), (1, 5899)], [(1227, 7146), (1, 14304), (1, 9609)], [(175, 0)]]


# launches that change one thing each, as #6142 fitted its price on: {kind: [(requests, longest prompt if not their own)]}
KNOWN = {"cached": [([(128, c)] * 2, 0) for c in (0, 500, 1000, 2000, 4000, 8000, 16000)], "part tile": [([(q, 16000)] * 2, 0) for q in (2, 64, 127, 128)],
         "requests": [([(128, 8000)] * n, 0) for n in (2, 3, 4, 5, 6, 8, 10, 12, 15, 17, 20)], "one-token": [([(1, 0)] * n, 2) for n in (2, 4, 8, 16, 32, 64, 128)],
         "one prompt": [([(q, 0)], 0) for q in (256, 512, 1000, 2000, 4000, 8000, 16000)], "longest": [([(1000, 0)] * 7, m) for m in (1000, 2000, 4000, 8000, 16000)],
         "rows": [([(q, 0)] * 20, 0) for q in (2, 32, 64, 96, 128)], "64 tile": [([(q, c)], 0) for q in (2, 32, 64, 100, 128) for c in (0, 2000, 8000, 16000, 32000)]}
RACE = [[(q, 0), (1, 16000)] for q in range(130, 2700, 256)]
# a long group and a shorter one on one unit, either of them the first there; then the same groups on units of their own
SWAP = [[x, *[(2, 0)] * n, y] for c in (4000, 8000, 12000) for n in (1, 3) for x, y in (((1, 16000), (1, c)), ((1, c), (1, 16000)))]


def tile(req, maxq=0): return 64 if len(req) == 1 and (maxq or req[0][0]) <= 128 else 128


def grid(req): return 32, len(req), -(-max(q for q, _ in req) // tile(req))


def caller(pool=300000):
    import torch
    from aiter import mha_batch_prefill_func
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    q, k, v = torch.randn(16384, 32, 128, **bf), torch.randn(pool, 8, 128, **bf), torch.randn(pool, 8, 128, **bf)
    def call(req, maxq=0, record=False):
        """(a launch, its records: start, end, HW_ID and XCC_ID of each wave)"""
        new, seq = [a for a, _ in req], [a + c for a, c in req]
        qo, ko = torch.tensor([0, *new], **i32).cumsum(0).int(), torch.tensor([0, *seq], **i32).cumsum(0).int()
        pages, x, more, waves = torch.arange(sum(seq) + 256, **i32), q[:sum(new)].contiguous(), {}, None
        if record:
            skip = (len(req) + 1) // 2 * 2
            room = torch.ones(skip + 32 * int(np.prod(grid(req))), **i32)
            more["kv_last_page_lens"], waves = room[:len(req)], room[skip:]
        return (lambda: mha_batch_prefill_func(x, k, v, qo, ko, pages, maxq or max(new), max(seq), softmax_scale=128 ** -0.5, causal=True, window_size=(-1, -1), **more)), waves
    return call


def timed(calls, passes, read=lambda key: None, batch=40):
    """{key: [(ms, read(key)) of each pass]}. A pass takes every launch once, in its own order, queued behind a long kernel as in a step; a batch with a KFD stop, or whose long kernel ended early, is taken again."""
    import torch
    def event(): e = torch.cuda.Event(enable_timing=True); e.record(); return e
    x, out, keys = torch.ones(8192, 8192, device="cuda", dtype=torch.bfloat16), {k: [] for k in calls}, list(calls)
    y = torch.empty_like(x)
    for k in keys: calls[k]()
    while len(out[keys[0]]) < passes:
        random.Random(len(out[keys[0]])).shuffle(keys)
        took, todo = {}, [keys[i:i + batch] for i in range(0, len(keys), batch)]
        while todo:
            torch.cuda.synchronize()
            before = evicted()
            for _ in range(8): torch.mm(x, x, out=y)
            held, ev = event(), []
            for k in todo[-1]: a = event(); calls[k](); ev.append((k, a, event()))
            early = held.query()
            ev[-1][2].synchronize()
            if early or evicted() != before: print("batch dropped, KFD stop:", evicted() != before, flush=True); continue
            took.update({k: a.elapsed_time(b) for k, a, b in ev})
            todo.pop()
        for k, t in took.items(): out[k].append((t, read(k)))
    return out


def groups(waves):
    """(groups, 5) in launch order: start and end in 10 ns, die, engine, unit."""
    w = waves.cpu().numpy().view(np.int64).reshape(-1, 4, 4)
    assert (w[:, :, 2] >> 8 & 0xff == w[:, :1, 2] >> 8 & 0xff).all() and (w[:, :, 3] == w[:, :1, 3]).all(), "a group's waves on two units"
    start, end, hw = w[:, :, 0].min(1), w[:, :, 1].max(1), w[:, 0, 2]
    return np.stack((start - start.min(), end - start.min(), w[:, 0, 3] & 15, hw >> 12 & 15, hw >> 8 & 15), 1).astype(np.int32)


def record(out, passes=6, which="own"):
    """The groups of #6148's own launches, or of the exit's random ones, and each launch's time with and without the record. The price was stated and read before the random ones were recorded."""
    call = caller()
    reqs = drawn() + drawn(seed=61420) if which == "random" else [r for r, _ in KNOWN["requests"]] + RACE + SWAP + MISSED + drawn(40, 6148)
    made = {(i, r): call(q, 0, r) for i, q in enumerate(reqs) for r in (False, True)}
    t = timed({k: c for k, (c, _) in made.items()}, int(passes), lambda k: groups(made[k][1]) if k[1] else None)
    np.savez_compressed(out, reqs=json.dumps(reqs), **{f"{i}_{n}": g for (i, r), l in t.items() for n, (_, g) in enumerate(l) if r},
                        ms=json.dumps({f"{i}_{int(r)}": [ms for ms, _ in l] for (i, r), l in t.items()}))


def attention(out, passes=15):
    """The time of the launches the price is fitted on, of the controls, and of #6142's two random sets."""
    call = caller()
    rows = [(k, r, m) for k, l in KNOWN.items() for r, m in l] + [("race", r, 0) for r in RACE] + [("swap", r, 0) for r in SWAP] + [(f"random {s}", r, 0) for s in (6142, 61420) for r in drawn(seed=s)]
    t = timed({i: call(r, m)[0] for i, (_, r, m) in enumerate(rows)}, int(passes))
    with open(out, "w") as f:
        for i, l in t.items(): f.write(json.dumps([*rows[i], [ms for ms, _ in l]]) + "\n")


def work(req, maxq=0):
    """(groups, 5) of one shader engine in launch order: does it work, its query rows, key tiles, those of them checked pixel by pixel (all for a part-filled query tile, else the diagonal), does it return at once."""
    m, w = tile(req, maxq), []
    for i in reversed(range(-(-(maxq or max(q for q, _ in req)) // m))):
        for q, c in req:
            n = -(-(c + min(q, (i + 1) * m)) // 128)
            w += [(1, min(m, q - i * m), n, n if q < (i + 1) * m else n - (c + i * m + 1) // 128, 0) if i * m < q else (0, 0, 0, 0, 1)] * 2  # 32 heads over 4 dies of 4 engines
    return np.array(w, float), m


def walk(us, speed, where=None):
    """us at which a die ends its groups, us (groups, engines) each alone. They start in launch order, each on the next unit of its engine, in turn, with one of its 2 places free, or on the one `where` says; speed: of the older and the younger of two groups on a unit."""
    engines, todo = us.shape[1], us.ravel().tolist()
    units, at, plan, last, ends, t, n = [[] for _ in range(5 * engines)], [0.0] * 5 * engines, [0] * 5 * engines, [4] * engines, [], 0.0, 0
    def change(u, add=()):
        s = speed if len(units[u]) > 1 else (1,)
        units[u] = [x for g, v in zip(units[u], s) if (x := g - (t - at[u]) * v) > 1e-6] + [*add]
        at[u], plan[u] = t, plan[u] + 1
        if units[u]: heapq.heappush(ends, (t + min(g / v for g, v in zip(units[u], speed if len(units[u]) > 1 else (1,))), u, plan[u]))
    while True:
        while n < len(todo):
            e = n % engines
            turn = [(last[e] + d) % 5 for d in range(1, 6)] if where is None else [where[n]]
            free = next((p for p in turn if len(units[5 * e + p]) < 2), None)
            if free is None: break
            change(5 * e + free, todo[n:n + 1])
            last[e], n = free, n + 1
        if not ends: return t
        end, u, p = heapq.heappop(ends)
        if p == plan[u]: t = end; change(u)


def price(req, cost, speed, spread, maxq=0, draws=15):
    """us of a launch, `draws` times: it ends with the last of its 16 engines, whose groups differ by `spread`."""
    w, m = work(req, maxq)
    us, random_ = (w @ cost[m][1:])[:, None, None], np.random.default_rng(0)
    return [cost[m][0] + max(walk(x, speed) for x in np.maximum(us + spread * w[:, :1, None] * random_.normal(size=(len(w), 4, 4)), 0.1).transpose(1, 0, 2)) for _ in range(draws)]


def costs(pool, rows, speed, spread):
    """{query tile: us of (launch, group, query row, key tile, more if checked by pixel, returning group)}, least squares of the relative error on the KNOWN launches."""
    out, step = {}, np.array([0.5, 0.1, 0.004, 0.1, 0.1, 0.05])
    for m in (128, 64):
        l, n = [(r, q, us) for r, q, us in rows if tile(r, q) == m], slice(0, 6) if m == 128 else slice(1, 5)
        c = np.array([5, 2.5, 0.08, 9.6, 1.6, 0.5]) if m == 128 else out[128].copy()  # never two groups a unit: its launch cannot be told from its group, and is the other's
        for _ in range(4):
            tries = [c + d for d in np.vstack((np.zeros(6), np.diag(step)[n]))]
            f = np.mean(pool.starmap(price, [(r, {m: x}, speed, spread, q, 5) for x in tries for r, q, _ in l]), 1).reshape(len(tries), -1) / [us for *_, us in l]
            c[n] += step[n] * np.linalg.lstsq(np.stack([x - f[0] for x in f[1:]], 1), 1 - f[0], rcond=None)[0]
            c = np.maximum(c, 0.002)
        out[m] = c
    return out


def span(req, g, cost, speed, spread):
    """us from a launch's first start to its last end: recorded, priced, and priced on the units the record gives."""
    w, m = work(req)
    us = (w @ cost[m][1:])[:, None] + spread * w[:, :1] * np.random.default_rng(0).normal(size=(len(w), 16))
    unit = np.stack([np.unique(x, return_inverse=True)[1] for x in g[:, 4].reshape(-1, 16).T], 1)
    return [g[:, 1].max() / 100, *(max(walk(np.maximum(us[:, k::4], 0.1), speed, u and unit[:, k::4].ravel().tolist()) for k in range(4)) for u in (None, True))]


def show(d):
    med, z = statistics.median, np.load(f"{d}/rec.npz")
    reqs, ms = [[tuple(x) for x in r] for r in json.loads(str(z["reqs"]))], json.loads(str(z["ms"]))
    count, engines, late, alone, pair, races = collections.Counter(), 0, 0, [], collections.defaultdict(list), collections.defaultdict(list)
    for i, r in enumerate(reqs):
        w = work(r)[0]
        for p in range(len(ms[f"{i}_0"])):
            g = z[f"{i}_{p}"].astype(float)
            engines = max(engines, *(len(np.unique(g[k::16, 2:4], axis=0)) for k in range(16)))
            late = max(late, *(np.max(np.maximum.accumulate(g[k::4, 0]) - g[k::4, 0]) / 100 for k in range(4)))
            solo = np.zeros((len(w), 16), bool)
            for k in range(16):
                e, prev = g[k::16], None
                names = sorted({*e[:, 4]})
                for n, (s, t, _, _, u) in enumerate(e):
                    on = (e[:, 4] == u) & (e[:, 0] < t) & (e[:, 1] > s) & (w[:, 0] > 0)
                    solo[n, k] = w[n, 0] and on.sum() == 1
                    before = e[:n][(e[:n, 1] > s - 1000)]  # a choice is read where the engine's last end lies 10 us back, so that its room is known
                    if len(names) == 5 and n and (before[:, 1] > s + 30).all():
                        busy = [int((before[:, 4] == x).sum()) for x in names]
                        turn = next((x for a in range(1, 6) if busy[x := (names.index(prev) + a) % 5] < 2), None)
                        if turn is not None and max(busy): count["the same" if busy[turn] == min(busy) else "two answers", "in turn" if names[turn] == u else "not in turn"] += 1
                    prev = u
                if r in ([(128, 8000)] * 2, [(128, 8000)] * 5): pair[len(r)].append((e[:, 1] - e[:, 0]) / 100)  # launch order: 5 groups, then the 5 that join them
                if r in RACE: races[r[0][0], e[-1, 4] == e[-2, 4]].append(e[:, 1].max() / 100)
            alone += [np.std(g.reshape(-1, 16, 5)[n, :, 1] - g.reshape(-1, 16, 5)[n, :, 0]) / 100 for n in np.flatnonzero(solo.all(1))]
    print(f"every 16th group of a launch ran on {engines} engine | a group started before an earlier one of its die by at most {late:.2f} us")
    print("the unit a group took, where taking them in turn and taking the emptiest give:", dict(count))
    one, two = np.median(pair[2]), np.stack(pair[5])
    old, young = np.median(two[:, :5]), np.median(two[:, 5:])
    speed, spread = (one / old, 1 - (young - one) / old), med(alone)
    print(f"a group of 128 tokens behind 8,000, us: alone {one:.1f}, the older of two {old:.1f}, the younger {young:.1f} | speeds {speed[0]:.3f}, {speed[1]:.3f} | spread between engines {spread:.2f} us, of {len(alone)} groups alone")
    print("one prompt beside (1, 16000), us an engine takes, and how many did: its two long groups on two units | on one")
    for (q, _), _ in RACE: print(q, *("| " + (f"{np.median(x):.0f} ({min(x):.0f} to {max(x):.0f}), {len(x)}" if (x := races[q, one_unit]) else "none") for one_unit in (False, True)))
    rows = [(k, [tuple(x) for x in r], q, 1e3 * np.array(t)) for k, r, q, t in map(json.loads, open(f"{d}/attention.jsonl"))]
    fitted = [(r, q, med(t)) for k, r, q, t in rows if k in KNOWN]
    even = (one / young,) * 2  # what the same pair takes, shared evenly
    price_of, pool = {}, multiprocessing.Pool(8)
    for name, s in (("equal", even), ("by age", speed)):
        c = costs(pool, fitted, s, spread)
        print(f"\n{name}: us of launch, group, query row, key tile, more if checked by pixel, returning group:", {m: x.round(3).tolist() for m, x in c.items()})
        got = price_of[name] = pool.starmap(price, [(r, c, s, spread, q) for _, r, q, _ in rows])
        for kind in dict.fromkeys(k for k, *_ in rows):
            e = [[abs(f(p) / f(t) - 1) * 100 for (k, _, _, t), p in zip(rows, got) if k == kind] for f in (np.mean, np.median)]
            print(f"{kind}: {len(e[0])} launches, off by p50, p90, largest, %: means", *np.percentile(e[0], [50, 90, 100]).round(1), "| medians", *np.percentile(e[1], [50, 90, 100]).round(1), "| all together %+.1f" % (100 * (np.mean([np.mean(p) for (k, *_), p in zip(rows, got) if k == kind]) / np.mean([np.mean(t) for k, _, _, t in rows if k == kind]) - 1)))
    print("\nswap, us: read | priced equal | priced by age")
    for (k, r, _, t), a, b in zip(rows, *price_of.values()):
        if k == "swap": print(r, f"| {med(t):.0f} ({min(t):.0f} to {max(t):.0f}) | {med(a):.0f} | {med(b):.0f}")
    print("\nthe four launches, and all random ones more than 10% off by means: read | priced by age, median (range)")
    for (k, r, _, t), b in zip(rows, price_of["by age"]):
        if "random" in k and (r in MISSED or abs(np.mean(b) / np.mean(t) - 1) > 0.1): print(k, r, f"| {med(t):.0f} ({min(t):.0f} to {max(t):.0f}) | {med(b):.0f} ({min(b):.0f} to {max(b):.0f}) | {100 * (np.mean(b) / np.mean(t) - 1):+.1f}% by means")
    z = np.load(f"{d}/random.npz")
    reqs = [[tuple(x) for x in r] for r in json.loads(str(z["reqs"]))]
    got = np.mean([pool.starmap(span, [(r, z[f"{i}_{p}"], c, speed, spread) for i, r in enumerate(reqs)]) for p in range(5)], 0)
    print("\nspan of the recorded random launches of 100 us and more, by age, off by p50, p90, largest, %: units in turn | the units recorded")
    for s, l in ((6142, slice(0, 120)), (61420, slice(120, 240))):
        x = got[l][got[l, 0] >= 100]
        print(f"random {s}: {len(x)} launches", *("| " + " ".join(map(str, np.percentile(abs(x[:, j] / x[:, 0] - 1) * 100, [50, 90, 100]).round(1))) for j in (1, 2)))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
