# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6284: what a prompt-attention group that returns at once costs beside a working one, and how two working groups slow each other, on one MI308X. `patch CK` makes the kernel that records; `controls OUT` and `sets OUT` measure, on one card; `show DIR` prints the controls, and phases.py the price that follows, on a CPU."""
import json, sys

import numpy as np

import place
from units import COST

SCALAR, HOLD, QUIET = 2, 4, 8  # how a launch records: by scalar stores, else vector ones; HOLD: its groups may be held, too; QUIET: a group that ends within 3 us stores nothing, or the record itself moves the launch
KERNEL = """    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        const auto clock = [] {
            uint64_t t;
            asm volatile("s_memrealtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(t));
            return t;
        };
        const uint64_t start = clock();
        const int32_t* lens = nullptr;
        if constexpr(kKVLookupTable == BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D)
            lens = kargs.page_table.kv_last_page_lens;
        // the way to record is where the page lengths start, 4 bytes a step, so that no group loads it
        const int mode       = (reinterpret_cast<uintptr_t>(lens) >> 2) & 15;
        const uint64_t group = blockIdx.x + gridDim.x * (blockIdx.y + static_cast<uint64_t>(gridDim.y) * blockIdx.z);
        const int32_t* room  = lens - mode + 16 + (gridDim.y + 7) / 8 * 8;
        int32_t hold         = 0;
        if(mode & 4)
            hold = room[32 * static_cast<uint64_t>(gridDim.x) * gridDim.y * gridDim.z + group];
        if(hold > 0)
        {
            while(clock() - start < static_cast<uint64_t>(hold)) {}
        }
        else
            run_group(kargs);
        if(lens == nullptr)
            return;
        if((mode & 8) && clock() - start < 300)
            return;
        // records: 4 numbers a wave
        uint32_t hw, xcc;
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
        auto* waves = reinterpret_cast<uint64_t*>(const_cast<int32_t*>(room)) + 16 * group;
        if(mode & 2)
        {
            const uint64_t end = clock();
            uint64_t* at       = waves + 4 * __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
            asm volatile("s_store_dwordx2 %0, %4, 0\\n s_store_dwordx2 %1, %4, 8\\n s_store_dword %2, %4, 16\\n s_store_dword %3, %4, 24\\n s_dcache_wb"
                         : : "s"(start), "s"(end), "s"(hw), "s"(xcc), "s"(at) : "memory");
            return;
        }
        if(threadIdx.x % 64 != 0)
            return;
        auto* at     = waves + 4 * (threadIdx.x / 64);
        uint64_t end = 0;
        if(mode & 1)
            end = clock();
        at[0] = start;
        asm volatile("" : : : "memory");
        if(!(mode & 1))
            end = clock();
        at[1] = end;
        at[2] = hw;
        at[3] = xcc;
    }

    CK_TILE_DEVICE void run_group(Kargs kargs) const
"""


def patch(ck):
    place.RECORD = KERNEL
    place.patch(ck)


def caller():
    """place.caller's launch: plain, or recorded in a mode, with us per (group of an engine, engine) that a group is held for in place of its work, 0 for none."""
    import torch
    from aiter import mha_batch_prefill_func
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    q, k, v = torch.randn(16384, 32, 128, **bf), torch.randn(300000, 8, 128, **bf), torch.randn(300000, 8, 128, **bf)
    def call(req, mode=None, maxq=0, hold=None):
        new, seq, n = [a for a, _ in req], [a + c for a, c in req], 32 * len(req) * -(-(maxq or max(q for q, _ in req)) // place.tile(req, maxq))
        qo, ko = torch.tensor([0, *new], **i32).cumsum(0).int(), torch.tensor([0, *seq], **i32).cumsum(0).int()
        pages, x, more, waves = torch.arange(sum(seq) + 256, **i32), q[:sum(new)].contiguous(), {}, None
        if mode is not None:
            skip, mode = 16 + (len(req) + 7) // 8 * 8, mode | HOLD * (hold is not None)
            room = torch.ones(skip + 33 * n, **i32)
            room[skip:] = 0
            if hold is not None: room[skip + 32 * n:] = torch.tensor(np.round(hold * 100).astype(np.int32).ravel(), **i32)
            more["kv_last_page_lens"], waves = room[mode:mode + len(req)], room[skip:skip + 32 * n]
        return (lambda: mha_batch_prefill_func(x, k, v, qo, ko, pages, maxq or max(new), max(seq), softmax_scale=128 ** -0.5, causal=True, window_size=(-1, -1), **more)), waves
    return call


SEEDS, WAY = (6142, 61420, 6229, 622900), SCALAR | QUIET
LONG, FEW = [(128, 8000), (1, 8000), (64, 8000)], [(1, 0), (64, 0), (128, 0), (1, 500), (128, 500)]
SAME = [([(128, 8000)] * 2, 0), ([(128, 8000)] * 5, 0), ([(128, 0)] * 2, 0), ([(1, 8000)] * 2, 0)]


def read(waves):
    import torch
    def of(w):
        x = w.view(-1, 4, 8)
        unit = torch.stack((x[:, :, 4] >> 8 & 0xff, x[:, :, 6]), 2)
        kept = (x[:, :, 2] != 0).all(1) & (unit == unit[:, :1]).flatten(1).all(1)  # two units: a wave or two of a group that returned slowly, over the warm-up's
        g = np.full((len(kept), 5), -1, np.int32)  # -1: a group that stored nothing
        g[kept.cpu().numpy()] = place.groups(w.view(-1, 32)[kept].contiguous())
        w.zero_()
        return g
    return lambda k: None if waves[k] is None else of(waves[k])


def save(out, made, passes):
    t = place.timed({k: c for k, (c, _) in made.items()}, int(passes), read({k: w for k, (_, w) in made.items()}))
    np.savez_compressed(out, ms=json.dumps({k: [ms for ms, _ in l] for k, l in t.items()}), **{f"{k}|{p}": g for k, l in t.items() for p, (_, g) in enumerate(l) if g is not None})


def controls(out, passes=15):
    """Control 1: `n` requests of two query tiles, then 60 of one token: on every engine 2 n groups that work, 120 that return, then the rest. The first 2 n work, or are held as long.
    Control 2: the same groups on every engine. Pairs: two groups on each of four units of every engine, the older and the younger of every length."""
    call, made = caller(), {}
    for n in (3, 4):
        for q in (256, 129):                     # the groups beside: a full query tile, one row
            req = [(q, 2000)] * n + [(1, 0)] * 60
            us = place.work(req)[0] @ COST[128]
            made[f"stream {n} {q} working"] = call(req, WAY)
            for mate, long in (("light", us[0]), ("heavy", 0)):  # held: all their waves read the clock, and the heavy ones work beside the same load of the hold
                hold = np.zeros((len(us), 16))
                hold[:2 * n] = long
                made[f"stream {n} {q} {mate}"] = call(req, WAY, 0, hold)
    for i, (r, _) in enumerate(SAME): made[f"same {i}"] = call(r, WAY)
    for a in FEW + LONG:
        for b in FEW + LONG:
            if a[0] > 1 or b[0] > 1: made[f"pair {a} {b}"] = call([a] * 3 + [b] * 2, WAY)  # all of one token: another kernel
    save(out, made, passes)


def sets(out, passes=5):
    """All 480 random launches, recorded and plain, and the launches the price is fitted on."""
    call, plain, made = caller(), place.caller(), {}
    for s in SEEDS:
        for i, r in enumerate(place.drawn(seed=s)): made[f"set {s} {i}"], made[f"plain {s} {i}"] = call(r, WAY), plain(r)
    for kind, l in place.KNOWN.items():
        for i, (r, m) in enumerate(l): made[f"known {kind} {i}"], made[f"known {kind} {i} plain"] = call(r, WAY, m), plain(r, m)
    save(out, made, passes)


def groups(z, key):
    """(passes, groups of an engine, engines, 5): us of start and end, die, engine, unit. The first pass may hold what the warm-up stored."""
    g = np.stack([z[k] for p in range(1, 99) if (k := f"{key}|{p}") in z.files]).astype(float)
    g[..., :2] /= 100
    return g.reshape(len(g), -1, 16, 5)


def show(d):
    z = np.load(f"{d}/controls.npz")
    ms = json.loads(str(z["ms"]))
    known = json.loads(str(np.load(f"{d}/sets.npz")["ms"]))
    a, b = (1e3 * np.mean(known[f"known longest {i} plain"]) for i in (3, 4))  # 7 prompts of 1,000 tokens, the longest stated 8,000 and 16,000: 62 more tiles of groups that return
    print(f"control 1: us a place takes for a group that returns, beside nothing: {(b - a) * 10 / 14 / (16000 // 128 - -(-8000 // 128)):.2f}, and beside", *("light", "heavy", "working"), sep=" | ")
    for n in (3, 4):
        for q in (256, 129):
            out = []
            for mate in ("light", "heavy", "working"):
                g = groups(z, f"stream {n} {q} {mate}")
                top, low = g[:, :2 * n], g[:, 2 * (n + 60):]
                out.append((low[:, 0, :, 0] - top[..., 0].max(1)).mean() * (10 - 2 * n) / 120)  # from the last start of the first groups to the first past the stream
            print(f"{2 * n} groups of {q - 128} rows an engine", *(f"{x:.2f}" for x in out), sep=" | ")
    print("control 2: the same groups on every engine, sd in us of their time: in all | an engine's own over all passes | a group's from pass to pass | each die's own, us, and the share of the engines' own variance the dies hold")
    for i, (r, _) in enumerate(SAME):
        g = groups(z, f"same {i}")[:, :5]
        t = g[..., 1] - g[..., 0]
        off = t - t.mean(2, keepdims=True)
        own = off.mean((0, 1))
        die = own.reshape(4, 4).mean(0)  # engines go round the four dies
        print(f"{len(r)} x {r[0]}, {t.mean():.1f} us | {off.std():.2f} | {own.std():.2f} | {(off - off.mean(0)).std():.2f} |", *die.round(2), f"| {die.var() / own.var():.0%}")
    print("pairs on one unit, us of the older and the younger (rows: the older)", *FEW + LONG, sep=" | ")
    for a in FEW + LONG:
        row = []
        for b in FEW + LONG:
            if f"pair {a} {b}" not in ms: row.append("-"); continue
            g = groups(z, f"pair {a} {b}")
            t = g[..., 1] - g[..., 0]
            on = g[:, 1:5, :, 4] == g[:, 6:10, :, 4]
            row.append(f"{t[:, 1:5][on].mean():.0f} {t[:, 6:10][on].mean():.0f}")
        print(a, *row, sep=" | ")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
