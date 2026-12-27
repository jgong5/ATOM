# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6229: what decides the unit of a long prompt-attention group. `patch CK` makes place.py's recording kernel obey a time per group; `controls OUT` and `random OUT` measure, on one card. `show`, `means`, `passed` and `units` read the records, on a CPU."""
import json, multiprocessing, sys

import numpy as np

import place
from units import COST, SPEED
from walk import walk

SEEDS = 6229, 622900
CASES = [(6142, 37), (6142, 90), (6142, 109), (61420, 6), (61420, 31), (61420, 57), (61420, 73), (61420, 80), (61420, 103)]  # launches that miss or flip in #6148's record


def patch(ck):
    """Each group reads its time after the records, in 10 ns: 0, as it comes; negative, the group does no work and ends that long after its start; positive, it works, then waits that long, and its launch records nothing (bit 30 is always set then)."""
    old = "        run_group(kargs);\n        // records: after the page lengths of the launch, 4 numbers a wave\n"
    lens, group = [next(l for l in place.RECORD.splitlines(True) if k in l) for k in ("lens = kargs", "group = blockIdx")]
    new = f"""        int32_t hold = 0;
        const uint64_t many = static_cast<uint64_t>(gridDim.x) * gridDim.y * gridDim.z;
{group}        if constexpr(kKVLookupTable == BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D)
            if(kargs.page_table.kv_last_page_lens != nullptr)
                hold = kargs.page_table.kv_last_page_lens[(gridDim.y + 1) / 2 * 2 + 32 * many + group];
        if(hold < 0)
            while(clock() - start < static_cast<uint64_t>(-hold)) {{}}
        else
            run_group(kargs);
        if(hold > 0)
        {{
            const uint64_t done = clock();
            while(clock() - done < static_cast<uint64_t>(hold & 0xffffff)) {{}}
            return;
        }}
"""
    assert place.RECORD.count(old) == 1 and lens
    place.RECORD = place.RECORD.replace(group, "").replace(old, new)
    place.patch(ck)


def caller():
    """place.caller's launch, recorded, with us per (group of an engine, engine) that each group is held for, or not recorded, with us each waits after its work."""
    import torch
    from aiter import mha_batch_prefill_func
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    q, k, v = torch.randn(16384, 32, 128, **bf), torch.randn(300000, 8, 128, **bf), torch.randn(300000, 8, 128, **bf)
    def call(req, hold=None, more=None):
        new, seq = [a for a, _ in req], [a + c for a, c in req]
        qo, ko = torch.tensor([0, *new], **i32).cumsum(0).int(), torch.tensor([0, *seq], **i32).cumsum(0).int()
        pages, x, n, skip = torch.arange(sum(seq) + 256, **i32), q[:sum(new)].contiguous(), int(np.prod(place.grid(req))), (len(req) + 1) // 2 * 2
        room = torch.cat((torch.ones(skip + 32 * n, **i32), torch.zeros(n, **i32) if hold is None and more is None else torch.tensor((1 << 30) + np.round(more * 100).astype(np.int32).ravel(), **i32) if hold is None else -torch.tensor(np.round(hold * 100).astype(np.int32).ravel(), **i32)))
        return (lambda: mha_batch_prefill_func(x, k, v, qo, ko, pages, max(new), max(seq), softmax_scale=128 ** -0.5, causal=True, window_size=(-1, -1), kv_last_page_lens=room[:len(req)])), room[skip:skip + 32 * n]
    return call


def alone(req):
    w, m = place.work(req)
    return w @ np.array(COST[m])


def late():
    """{(us the held groups last, does the freed unit keep a group, us since its place came free): held times}. The first 4 of 16 engines are full until T, so in launch order the others wait too: when they go on, their next unit in turn has had a place for that long, the one after it for all but 2 us of T."""
    out = {}
    for T in (3.5, 20.0):
        for mate in (0, 1):
            for since in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 1.75, 2):
                us = np.full((12, 16), T + 30.0)
                us[4, :4] = T                    # the engines in front wait for this one
                us[0, 4:] = T - since            # unit 0, next in turn
                if not mate: us[5, 4:] = T - since
                us[1, 4:] = 1.0                  # unit 1, free for long
                us[10:] = 5.0
                out[f"{T} {mate} {since}"] = us
    return out


def controls(out, passes=15):
    call, z, made = caller(), np.load("random.npz"), {}
    draw = {s: place.drawn(seed=s) for s in (6142, 61420)}
    for s, i in CASES:
        req, own = draw[s][i], alone(draw[s][i])
        n = i + 120 * (s == 61420)
        made[f"real {s} {i}"] = call(req)
        for p in range(3):                       # the times of three recorded passes, group by group and engine by engine
            g = z[f"{n}_{p}"].astype(float)
            made[f"recorded {s} {i} {p}"] = call(req, ((g[:, 1] - g[:, 0]) / 100).reshape(-1, 16))
        # the times of the price, slowed on the units it gives
        f = walk(np.repeat(own[:, None], 4, 1), SPEED)
        made[f"priced {s} {i}"] = call(req, np.repeat(f[..., 1] - f[..., 0], 4, 1))
    for k, us in late().items(): made[f"late {k}"] = call([(128, 0)] * 6, us)
    t = place.timed({k: c for k, (c, _) in made.items()}, int(passes), lambda k: place.groups(made[k][1]))
    np.savez_compressed(out, **{f"{k}|{p}": g for k, l in t.items() for p, (_, g) in enumerate(l)})


def shifts(out, passes=15):
    """#6148's two random sets with a little more time: the same for each returning group (`one`), or 10 draws up to 0.2 us for every group (`draw`)."""
    call, plain, r, made = caller(), place.caller(), np.random.default_rng(0), {}
    reqs = [q for s in (6142, 61420) for q in place.drawn(seed=s)]
    for i, q in enumerate(reqs):
        w = place.work(q)[0]
        made[f"plain {i}"] = plain(q)[0]
        for d in (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5) if w[:, 4].any() else (): made[f"one {i} {d}"] = call(q, more=np.repeat(d * w[:, 4:], 16, 1))[0]
    t = place.timed(made, int(passes))
    made = {f"draw {i} {n}": call(q, more=r.uniform(0, 0.2, (len(place.work(q)[0]), 16)))[0] for i, q in enumerate(reqs) for n in range(10)}
    t.update(place.timed(made, 3))
    json.dump({k: [ms for ms, _ in l] for k, l in t.items()}, open(out, "w"))


def random(out, passes=15):
    """Both new sets: plain; with 10 draws of up to 0.2 us more for every group, 3 passes each; and 5 passes recorded."""
    call, plain = caller(), place.caller()
    reqs = [r for s in SEEDS for r in place.drawn(seed=s)]
    t = place.timed({i: plain(r)[0] for i, r in enumerate(reqs)}, int(passes))
    rng = np.random.default_rng(0)
    d = place.timed({(i, n): call(r, more=rng.uniform(0, 0.2, (len(place.work(r)[0]), 16)))[0] for i, r in enumerate(reqs) for n in range(10)}, 3)
    made = {i: call(r) for i, r in enumerate(reqs)}
    u = place.timed({i: c for i, (c, _) in made.items()}, 5, lambda i: place.groups(made[i][1]))
    np.savez_compressed(out, reqs=json.dumps(reqs), ms=json.dumps([[ms for ms, _ in t[i]] for i in range(len(reqs))]), drawn=json.dumps([[[ms for ms, _ in d[i, n]] for n in range(10)] for i in range(len(reqs))]), **{f"{i}_{p}": g for i, l in u.items() for p, (_, g) in enumerate(l)})


def again(out, passes=15):
    """All four sets once more, plain, in a process of its own: does a mean over 15 passes repeat?"""
    plain = place.caller()
    t = place.timed({f"{s} {i}": plain(q)[0] for s in (6142, 61420, *SEEDS) for i, q in enumerate(place.drawn(seed=s))}, int(passes))
    json.dump({k: [ms for ms, _ in l] for k, l in t.items()}, open(out, "w"))


def _price(req, spread=1.17):
    return np.mean(place.price([tuple(x) for x in req], {m: np.r_[7.75, c] for m, c in COST.items()}, SPEED, spread))


def _shared(job):
    """A held launch: of its 16 engines and later passes, how many give every group the unit the first pass did; and how many have the two longest groups on one unit, read, then by the turn rule on the times read, places coming back 0.4 us after an end or up to `tie` later."""
    key, passes, ties = job
    _, seed, i, *_ = key.split()
    a, b = np.argsort(-alone(place.drawn(seed=int(seed))[int(i)]), kind="stable")[:2]
    unit = np.stack([g[..., 4] for g in passes])
    order = (unit[:, :, None] == unit[:, None, :5]).argmax(2)  # units named by the first 5 groups
    us = np.median([(g[..., 1] - g[..., 0]) / 100 for g in passes], 0)
    ruled = [np.mean([(w := walk(np.roll(us[:, d::4], r, 1), SPEED, 0.4, np.ones((len(us), 4), bool), tie))[a, :, 2] == w[b, :, 2] for d in range(4) for r in range(4)]) for tie in ties]
    return key, (order[1:] == order[0]).all(1).mean(), (unit[:, a] == unit[:, b]).mean(), *ruled


def show(ctl, shift, new, *more):
    pool, z = multiprocessing.Pool(), np.load(ctl)
    held = {}
    for k in z.files: held.setdefault(k.split("|")[0], []).append(z[k].astype(float).reshape(-1, 16, 5))
    print("(b) unit 0 is next in turn and got a place back this long ago, us: share of engines whose next group took it")
    for T in (3.5, 20.0):
        for mate in (0, 1):
            got = {k.split()[3]: np.mean([(g[10, 4:, 4] == g[0, 4:, 4]).mean() for g in l]) for k, l in held.items() if k.startswith(f"late {T} {mate} ")}
            print(f"  others end at {T} us, {'with' if mate else 'without'} a group left on it:", *(f"{s} {x:.2f}" for s, x in got.items()))
    print("(c) held to one set of times: engines that repeat the first pass group for group | engines with both long groups on one unit, read | by the turn rule, places level within 0, 0.1 us")
    same = pool.map(_shared, [(k, l, (0, 0.1)) for k, l in held.items() if k[:4] in ("reco", "pric")])
    for key, *x in same: print(f"  {key}: {x[0]:.2f} | {x[1]:.2f} |", *(f"{y:.2f}" for y in x[2:]))
    print("  within 0.15 of the share read:", *(sum(abs(x[2] - x[j]) < 0.15 for x in same) for j in (3, 4)), "of", len(same))
    t, n = {k: 1e3 * np.array(l) for k, l in json.load(open(shift)).items()}, np.load(new)
    olds = [q for s in (6142, 61420) for q in place.drawn(seed=s)]
    one = {i: [t[f"one {i} {d}"].mean() for d in (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)] for i in range(240) if f"one {i} 0" in t}
    far = {i: x for i, x in one.items() if t[f"plain {i}"].mean() > 100 and max(abs(y / x[0] - 1) for y in x) > 0.08}
    print(f"(a) only the returning groups 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5 us longer: {len(far)} of {len(one)} launches move over 8% by means, us:")
    for i, x in far.items(): print(f"  {(6142, 61420)[i // 120]} {i % 120}:", *np.round(x).astype(int))
    print("the price as it is, against plain launches by means; each over 10% off with its passes, then those with up to 0.2 us more a group, us")
    sets = [(olds, [t[f"plain {i}"] for i in range(240)], [np.ravel([t[f"draw {i} {k}"] for k in range(10)]) for i in range(240)], (6142, 61420)), (json.loads(str(n["reqs"])), *(1e3 * np.array(json.loads(str(n[k]))) for k in ("ms", "drawn")), SEEDS)]
    for reqs, plain, drawn, seeds in sets:
        priced = np.array(pool.map(_price, reqs, 1))
        for s, h in zip(seeds, (range(120), range(120, 240))):
            runs = [plain, *({i: 1e3 * np.array(json.load(open(f))[f"{s} {i % 120}"]) for i in h} for f in more)]
            m = np.array([[x[i].mean() for i in h] for x in runs])
            wide = (m.max(0) / m.min(0) - 1) * 100 * (m[0] > 100)
            print(f"{s}: means of 15 passes in {len(m)} processes differ by up to {wide.max():.1f}%, over 5%:", {int(i): m[:, i].round().astype(int).tolist() for i in np.flatnonzero(wide > 5)})
            e = {i: (priced[i] / plain[i].mean() - 1) * 100 for i in h}
            print(f"{s}: p50 {np.median(np.abs([*e.values()])):.1f}%, p90 {np.percentile(np.abs([*e.values()]), 90):.1f}%, largest {max(map(abs, e.values())):.1f}%, {sum(abs(x) > 10 for x in e.values())} over 10%, the set's sum {100 * (sum(priced[i] for i in h) / sum(plain[i].mean() for i in h) - 1):+.2f}%; {sum(plain[i].max() > 1.08 * plain[i].min() and plain[i].mean() > 100 for i in h)} launches move over 8% between passes")
            for i, x in e.items():
                if abs(x) > 10: print(f"  {i % 120}: {x:+.1f}%, priced {priced[i]:.0f} | plain {plain[i].mean():.0f}:", *np.sort(plain[i]).round().astype(int), "| the other runs", *(f"{x[i].min():.0f} to {x[i].max():.0f}" for x in runs[1:]), f"| {drawn[i].min():.0f} to {drawn[i].max():.0f}")


def means(*runs):
    """The price against every pass of whole runs, each a directory with shift.json, new.npz, again1.json and again2.json, with the 1.17 us spread between engines and with none."""
    keys, us = [(s, i) for s in (6142, 61420, *SEEDS) for i in range(120)], []
    for d in runs:
        first, *more = (json.load(open(f"{d}/{f}.json")) for f in ("shift", "again1", "again2"))
        us.append([first[f"plain {i}"] for i in range(240)] + json.loads(str(np.load(f"{d}/new.npz")["ms"])))
        us += [[t[f"{s} {i}"] for s, i in keys] for t in more]
    us = 1e3 * np.array(us)                      # processes, launches, passes
    mean, each = us.mean((0, 2)), us.mean(2)
    reqs = [q for s in (6142, 61420, *SEEDS) for q in place.drawn(seed=s)]
    priced, flat = np.array(multiprocessing.Pool().starmap(_price, [(q, x) for x in (1.17, 0) for q in reqs], 4)).reshape(2, -1)
    off, bare, wide = 100 * (priced / mean - 1), 100 * (flat / mean - 1), 100 * abs(priced / each - 1) > 10
    print(f"over 10% off the mean of one process or more, us: mean of all passes | passes at the low and the high time | priced, off | processes of {len(us)} over 10% | off with no spread between engines")
    for n in np.flatnonzero(wide.any(0)):
        x = np.sort(us[:, n].ravel())
        cut = np.argmax(np.diff(x)) + 1
        two = f"{cut} at {np.median(x[:cut]):.0f}, {len(x) - cut} at {np.median(x[cut:]):.0f}" if mean[n] > 100 and x[-1] > 1.08 * x[0] else f"one, {x[0]:.0f} to {x[-1]:.0f}"
        print(*keys[n], f"| {mean[n]:.0f} | {two} | {priced[n]:.0f}, {off[n]:+.1f}% | {wide[:, n].sum()} | {bare[n]:+.1f}%")
    apart = 100 * abs(mean / each - 1).max(0) * (mean > 100)
    print("the mean of all passes is off the mean of a process by at most:", *(f"{keys[n]} {apart[n]:.1f}%" for n in np.argsort(-apart)[:3]))
    for name, e in (("with the spread", off), ("with none", bare)):
        print(name, *(f"| {keys[h][0]}: p90 {np.percentile(abs(e[h:h + 120]), 90):.1f}%, {(abs(e[h:h + 120]) > 10).sum()} over 10%" for h in range(0, 480, 120)))
    print("over 10% with none and not with the spread:", ((abs(bare) > 10) & (abs(off) <= 10)).sum())


def passed(ctl):
    """How often a group passes over the first unit in turn with a place free, by how long it has had one, from the ends recorded, and by what the group that left the place did. The first 10 groups of an engine are left out."""
    z, since, count = np.load(ctl), (0, 0.5, 1, 2), {}
    draw = {s: place.drawn(seed=s) for s in (6142, 61420)}
    for key in z.files:
        kind, s, i, *_ = key.split("|")[0].split()
        if kind == "late": continue
        g, works = z[key].reshape(-1, 16, 5), place.work(draw[int(s)][int(i)])[0][:, 0] > 0
        for e in np.moveaxis(g, 1, 0):
            names = sorted({*e[:, 4]})
            for n in range(10, len(e)):
                for d in range(1, 6):
                    unit = names[(names.index(e[n - 1, 4]) + d) % 5]
                    on = np.flatnonzero(e[:n, 4] == unit)
                    left = on[np.argsort(e[on, 1])[-2]]  # when the last but one ended, a place came free
                    if e[left, 1] <= e[n, 0]: break
                else: continue
                who = "no group works" if kind != "real" else "left by a working group" if works[left] else "left by a returning group"
                at = count.setdefault((kind, who, "first 5 us" if e[n, 0] < 500 else "later"), np.zeros((4, 2), int))
                at[np.searchsorted(since, (e[n, 0] - e[left, 1]) / 100, "right") - 1] += unit != e[n, 4], 1
    print("the next unit in turn, passed over, of all, where it has had a place for 0 to 0.5 us | 0.5 to 1 | 1 to 2 | 2 or more")
    for k, c in sorted(count.items()): print(*k, *(f"| {a} of {b}" for a, b in c))


def units(path, *launches):
    """Recorded launches, by their place in the file: us read, priced with units in turn, and priced on the units each pass took; and the share of engines with both long groups on one unit."""
    z = np.load(path)
    for i in launches:
        req = json.loads(str(z["reqs"]))[int(i)]
        a, b = np.argsort(-alone(req), kind="stable")[:2]
        for p in range(5):
            g = z[f"{i}_{p}"].astype(float)
            unit = g[:, 4].reshape(-1, 16)
            print(i, p, "| read %.0f | in turn %.0f | on its units %.0f" % tuple(place.span(req, g, {m: np.r_[7.75, c] for m, c in COST.items()}, SPEED, 1.17)), f"| {(unit[a] == unit[b]).mean():.2f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
