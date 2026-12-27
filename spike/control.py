# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6229: what decides the unit of a long prompt-attention group. `patch CK` makes place.py's recording kernel obey a time per group; `controls OUT` and `random OUT` measure, on one card."""
import json, sys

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


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
