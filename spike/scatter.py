# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6228: what scattered cache pages cost SGLang's prompt and decode attention, each launch behind a read that empties the card's caches.
scatter.py serve TRACES OUT.npz picks the exit's prompts from pages.py's serves, on a CPU; time PROMPTS.npz OUT.jsonl measures, KFD_GPU being the card's KFD id; show OUT.jsonl PROMPTS.npz prints the tables."""
import json, statistics, sys

import numpy as np

import place

POOL, WIDE, STREAMS = 914493, 300000, {2: 500, 4: 700, 8: 700}  # pages of the serve Compass compares; pages #6142 drew from; prompts served, by streams
PROMPTS = {"1,000 behind 16,000": [(1000, 16000)], "1 behind 16,000": [(1, 16000)], "10,137": [(10137, 0)]}
DECODES = {"16 x 1,000": [1000] * 16, "8 x 30,000": [30000] * 8, "30,000 and 15 x 1": [30000] + [1] * 15}
COST = {128: [8.037, 2.233, 0.07904, 9.42, 1.697, 0.572], 64: [8.037, 1.983, 0.06326, 8.74, 1.069, 0.572]}  # #6200's price: us of launch, group, query row, key tile, more by pixel, returning group
SPEED, SPREAD = (0.799, 0.591), 1.17


def order(total, run=1, win=1, seed=0, stride=0):
    """Page of each token: runs of `run` pages shuffled inside each window of `win` pages; or every `stride`-th page, then the ones after them. Up to `total` pages a window, it is the same pages in another order."""
    i, r = np.arange(max(total, win)), np.random.default_rng(seed)
    if stride: return i[np.lexsort((i, i % stride))]
    return i[np.lexsort((i, r.random(len(i) // run + 1)[i // run], i // win))][:total]


def split(total, same, run, seed, block):
    """Each token's page address in two parts, drawn from WIDE pages: every `same` tokens draw one block of `block` pages, every `run` tokens draw one run of `run` places inside theirs."""
    i, r = np.arange(total), np.random.default_rng(seed)
    where, at = r.integers(WIDE // block, size=total)[i // same], r.integers(block // run, size=total)[i // run]
    return where * block + at * run + i % run


def cases(total):
    """{(what changes, how, seed): pages}"""
    out, whole = {("in order", "first pages", 0): order(total), ("in order", "last pages", 0): order(total) + POOL - total}, -(-total // 1024) * 1024
    wide = max(WIDE, whole)
    for s in range(3):
        out |= {("runs, 300,000 pages", r, s): order(total, r, wide // r * r, s) for r in (1, 2, 4, 8, 16, 64, 256)}
        out |= {("same pages, singles shuffled within", w, s): order(total, 1, w, s) for w in (128, 1024, 4096, total)}
        out |= {(f"runs of {r}, drawn from", w, s): order(total, r, w // r * r, s) for r in (1, 4, 16, 128) for w in (whole, 75000, WIDE, POOL) if w >= total}
        kept, one = order(total + 64, 128, wide // 128 * 128, s), order(total, 1, wide, s + 10)
        tile = np.arange(total) // 128
        out |= {("breaks and tiles", "runs of 128 on the tiles", s): kept[:total], ("breaks and tiles", "runs of 128 half a tile off", s): kept[64:],
                ("breaks and tiles", "singles in every 8th tile, others whole", s): np.where(tile % 8, kept[:total], one),
                ("breaks and tiles", "runs of 128, each shuffled inside its tile", s): kept[:total][order(total, 1, 128, s)]}
        # chosen after the first readings: runs of 4 cost the most
        out |= {("runs, 300,000 pages", r, s): order(total, r, wide // r * r, s) for r in (3, 5, 6, 12)}
        out |= {("same pages, runs of 4 shuffled within", w, s): order(total, 4, w, s) for w in (128, 1024, 4096)}
        out |= {("runs of 4, tokens they start off a multiple of 4", n, s): order(total + n, 4, wide, s)[n:] for n in (1, 2)}
        out |= {(f"blocks of {b} pages, places in runs of {r}", f"one block for {a}", s): split(total, a, r, s, b) for b in (32, 1024) for r in (1, 4) for a in (1, 4)}
    return out | {("same pages, every n-th", n, 0): order(total, stride=n) for n in (2, 3, 4, 8, 16, 17, 32, 64, 65)}


def serve(traces, out):
    """After two fillings, of the prompts the price was read for (1,000 to 16,384 new tokens, at most 32,000 in all): the one with the median breaks a page, and the most scattered one. For a decode, each serve's last prompts of at most 32,000, one a stream."""
    import pages
    kept, prompt = [], pages.Serve.prompt
    def keep(self, *a):
        before, got = self.taken, prompt(self, *a)
        if got: kept.append((self.taken, self.taken - before, got[1].numpy()))
        return got
    pages.Serve.prompt, picked = keep, {}
    for s, count in STREAMS.items():
        kept.clear()
        pages.main(traces, POOL, s, count)
        l = sorted((np.mean(np.diff(p) != 1), i, new, p) for i, (taken, new, p) in enumerate(kept) if taken >= 2 * POOL and 1000 <= new <= 16384 and len(p) <= 32000)
        for name, (share, i, new, p) in (("median", l[len(l) // 2]), ("most", l[-1])):
            steps, n = np.unique(np.diff(p), return_counts=True)
            print(f"exit: {s} streams, {name} of {len(l)}: prompt {i}, {new} new of {len(p)}, a break after {share:.3f} of its pages, most common steps {steps[np.argsort(-n)[:5]].tolist()}")
            picked[f"{s} streams, {name}|{new}"] = p.astype(np.int32)
        last = [p for taken, _, p in kept if taken >= 2 * POOL and len(p) <= 32000][-s:]
        picked[f"{s} streams, last {s} together|{','.join(str(len(p)) for p in last)}"] = np.concatenate(last).astype(np.int32)
    np.savez_compressed(out, **picked)


def time(prompts, out, passes=15):
    import torch
    from aiter import mha_batch_prefill_func, paged_attention_ragged
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    q, k, v, o = torch.randn(16384, 32, 128, **bf), torch.randn(POOL + 1, 8, 128, **bf), torch.randn(POOL + 1, 8, 128, **bf), torch.empty(16, 32, 128, **bf)
    room, last, one, big = torch.empty(16 * 32 * 128 * 264, device="cuda", dtype=torch.uint8), torch.ones(16, **i32), torch.ones(1, device="cuda"), torch.ones(1 << 28, **i32)
    def ends(l): return torch.tensor([0, *l], **i32).cumsum(0).int()
    def prompt(req, p):
        new, seq = [a for a, _ in req], [a + c for a, c in req]
        x, qo, ko, p = q[:sum(new)], ends(new), ends(seq), torch.tensor(p, **i32)
        return lambda: mha_batch_prefill_func(x, k, v, qo, ko, p, max(new), max(seq), softmax_scale=128 ** -0.5, causal=True, window_size=(-1, -1))
    def decode(ctx, p):
        n, ptr, p, parts = len(ctx), ends(ctx), torch.tensor(p, **i32), 16 if max(ctx) <= 4096 else 128
        return lambda: paged_attention_ragged(o[:n], room, q[:n], k[:, None], v[:, None], 128 ** -0.5, ptr, p, last, 1, parts, None, "auto", "NHD", 0.0, one, one, None, 256)
    z, exits, rows = np.load(prompts), {}, {}
    for name in z.files:
        l, p = [int(n) for n in name.split("|")[1].split(",")], z[name]
        if "last" not in name: exits |= {(name, how, "", 0): prompt([(l[0], len(p) - l[0])], x) for how, x in (("the serve's order", p), ("in order", order(len(p))))}
        _, at, of = np.unique(p, return_index=True, return_inverse=True)
        kept = np.argsort(np.argsort(at))[of] + 1  # in order, a page two rows share still shared
        rows |= {(name, how, "", 0): decode(l if "last" in name else [len(p)], x) for how, x in (("the serve's order", p), ("in order", kept), ("in order, no page shared", order(len(p))))}
    with open(out, "w") as f:
        for part, make, loads in (("prompt", prompt, PROMPTS), ("decode", decode, DECODES), ("exit", exits, None), ("exit decode", rows, None)):
            for name, load in (loads or {"": None}).items():
                calls = {(name, *key): make(load, p) for key, p in cases(sum(sum(r) if make is prompt else r for r in load)).items()} if load else make
                for state, first in (("emptied", big.sum), ("as left", lambda: None)):
                    if state == "as left": calls = {key: c for key, c in calls.items() if not load or key[1] == "in order" or key[1].startswith("runs, ")}
                    for key, l in place.timed(calls, passes, first=first).items(): f.write(json.dumps([part, state, *key, [1e3 * ms for ms, _ in l]]) + "\n")


def show(out, prompts):
    rows, prompts, med = [json.loads(l) for l in open(out)], np.load(prompts), statistics.median
    base = {(p, s, n): med(us) for p, s, n, what, how, _, us in rows if (what, how) == ("in order", "first pages")}
    read = {(s, n, what): us for p, s, n, what, *_, us in rows if p == "exit"}
    print("exit, caches | prompt | us read: median (range) | in order | order costs | price in order | price off the serve's order | off in order")
    for (s, n, what), us in read.items():
        if what == "in order": continue
        new, a, b = int(n.split("|")[1]), med(us), med(read[s, n, "in order"])
        us_ = np.mean(place.price([(new, len(prompts[n]) - new)], {m: np.array(c) for m, c in COST.items()}, SPEED, SPREAD))
        print(f"{s} | {n} of {len(prompts[n])} | {a:.0f} ({min(us):.0f} to {max(us):.0f}) | {b:.0f} | {100 * (a / b - 1):+.1f}% | {us_:.0f} | {100 * (us_ / a - 1):+.1f}% | {100 * (us_ / b - 1):+.1f}%")
    print("\ndecode, one row of each prompt or each serve's last prompts together, caches | contexts | pages | us read | in order | order costs")
    row = {(s, n, what): us for p, s, n, what, *_, us in rows if p == "exit decode"}
    for (s, n, what), us in row.items():
        if what != "in order": print(f"{s} | {n} of {len(prompts[n])} | {what} | {med(us):.0f} ({min(us):.0f} to {max(us):.0f}) | {med(row[s, n, 'in order']):.0f} | {100 * (med(us) / med(row[s, n, 'in order']) - 1):+.1f}%")
    seen, spread = {}, []
    for p, s, n, what, how, seed, us in rows:
        if "exit" not in p: seen.setdefault((p, n, s), {}).setdefault((what, how), []).append(med(us)); spread.append((np.percentile(us, 90) - np.percentile(us, 10)) / med(us))
    for key, l in seen.items():
        print(f"\n{key[0]}, {key[1]}, caches {key[2]}; in order {base[key[0], key[2], key[1]]:.0f} us | median of each seed, us | their mean over in order")
        for (what, how), us in l.items(): print(f"{what} {how} | {', '.join(f'{x:.0f}' for x in us)} | {100 * (np.mean(us) / base[key[0], key[2], key[1]] - 1):+.1f}%")
    print(f"\np10 to p90 of a case's passes over its median: median case {100 * med(spread):.1f}%, largest {100 * max(spread):.1f}%")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
