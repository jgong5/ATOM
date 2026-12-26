# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6048: when and where vLLM's prompt attention runs each workgroup, on one MI308X.
dispatch.py turns|order|table|spread OUT.jsonl measures; `show DIR` prints the tables, on a CPU. KFD_GPU is the card's KFD id."""
import collections, glob, heapq, importlib.util, json, math, multiprocessing, os, random, statistics, sys, time

import numpy as np

HEADS, BLOCK, DIES, ENGINES, UNITS = 32, 128, 4, 4, 5
LONG = 0.3e6 / 36  # us of a launch in a step of 0.3 s
COUNTS = (*range(1, 17), 24, 32, 40, 47)
TIME = '''tl.inline_asm_elementwise("s_memrealtime $0\\n\\ts_waitcnt lgkmcnt(0)", "=s", [], tl.int64, is_pure=False, pack=1)'''
REG = '''tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg({})", "=s", [], tl.int32, is_pure=False, pack=1).to(tl.int64)'''


def copy(name, ordered):
    """vLLM's prefix_prefill with each group's start, end, HW_ID and XCC_ID stored in REC; ordered: its place in the grid read from ORDER."""
    from vllm.v1.attention.ops import prefix_prefill
    s, slot = open(prefix_prefill.__file__).read(), "(tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2)))"
    end, body = f"t1 = {TIME}\n{{0}}tl.store(REC + 4 * {slot} + 1, t1)\n{{0}}return", "    cur_batch = tl.program_id(0)\n    cur_head = tl.program_id(1)\n    start_m = tl.program_id(2)\n"
    start = f"    t0 = {TIME}\n    at = REC + 4 * {slot}\n    tl.store(at, t0)\n    tl.store(at + 2, {REG.format('HW_REG_HW_ID')})\n    tl.store(at + 3, {REG.format('HW_REG_XCC_ID')})\n"
    place = f"    place = tl.load(ORDER + {slot})\n    cur_batch = place % tl.num_programs(0)\n    cur_head = place // tl.num_programs(0) % tl.num_programs(1)\n    start_m = place // (tl.num_programs(0) * tl.num_programs(1))\n"
    skip, last = "    if SKIP_DECODE and cur_batch_query_len == 1:\n        return", "mask=dim_mask[None, :] & (offs_m[:, None] < cur_batch_query_len)\n    )\n    return"
    for a, b in (("    sink_ptr,\n", "    sink_ptr,\n    REC,\n    ORDER,\n"), ("        sinks,\n        processed_b_loc,", "        sinks,\n        REC,\n        ORDER,\n        processed_b_loc,"),
                 (body, start + (place if ordered else body)), (skip, skip.replace("return", end.format(" " * 8))), (last, last.replace("return", end.format(" " * 4)))):
        assert a in s, a
        s = s.replace(a, b, 1)
    open(f"{name}.py", "w").write(s)
    spec = importlib.util.spec_from_file_location(name, f"{name}.py")
    sys.modules[name] = m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup():
    """call(fwd, [(query, context)]) -> a launch; the output it writes."""
    import torch
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    torch.manual_seed(0)
    qkv, o, one = torch.randn(16400, 6144, **bf), torch.zeros(16400, HEADS, BLOCK, **bf), torch.ones(1, device="cuda")
    kc, vc = torch.randn(9000, 8, 16, 16, 8, **bf), torch.randn(9000, 8, 128, 16, **bf)
    def call(fwd, requests):
        lens, n = [q for q, _ in requests], sum(q for q, _ in requests)
        start, seq = torch.tensor([0, *lens], **i32).cumsum(0).int(), torch.tensor([sum(r) for r in requests], **i32)
        table = (torch.arange(563, **i32)[None] + 563 * (torch.arange(len(lens), **i32)[:, None] % 15)).contiguous()
        q, k, v = qkv[:n].split([4096, 1024, 1024], dim=1)
        return lambda: fwd(q.view(n, 32, 128), k.view(n, 8, 128), v.view(n, 8, 128), o[:n], "auto", kc, vc, table, start, seq, 9000, max(lens), one, one, skip_decode=True)
    return call, o


def evicted():
    files = glob.glob(f"/sys/class/kfd/kfd/proc/*/stats_{os.environ['KFD_GPU']}/evicted_ms")
    assert files, "no evicted_ms to read"
    return sum(int(open(f).read()) for f in files)


def ms(call):
    """The launch's ms; a launch in which KFD's evicted_ms grew is taken again."""
    import torch
    while True:
        (a, b), before = (torch.cuda.Event(enable_timing=True) for _ in range(2)), evicted()
        a.record(); call(); b.record(); b.synchronize()
        if evicted() == before: return a.elapsed_time(b)
        print("a KFD stop: launch dropped", flush=True)


def timed(calls, passes=15):
    """{key: [ms of each pass]}: each pass takes the launches in its own order, after an untimed one of each kind."""
    out, keys = collections.defaultdict(list), list(calls)
    for k in keys[:3]: ms(calls[k])
    for p in range(passes):
        random.Random(p).shuffle(keys)
        for k in keys: out[k].append(ms(calls[k]))
    return out


def shape(requests): return max(-(-q // BLOCK) for q, _ in requests), HEADS, len(requests)


def record(m, call, requests, order=None):
    """(tiles, heads, requests, 4) by launch index: start and end in 10 ns ticks, HW_ID, XCC_ID; and the launch's ms."""
    import torch
    n = int(np.prod(shape(requests)))
    m.REC, m.ORDER = torch.zeros(4 * n, device="cuda", dtype=torch.int64), torch.as_tensor(np.arange(n) if order is None else order, device="cuda", dtype=torch.int32)
    t = ms(call(m.context_attention_fwd, requests))
    return t, m.REC.view(*shape(requests), 4).cpu().numpy()


def work(requests):
    """(groups, 3): each group's (1 if it does not return at once, own key tiles, cached key tiles: the context loop reads 32 tokens a turn), in launch order."""
    w = np.zeros((*shape(requests), 3))
    for i, (q, c) in enumerate(requests):
        if q > 1:
            m = np.arange(w.shape[0])
            w[:, :, i] = np.stack([m * 0 + 1, np.where(m * BLOCK < q, m + 1, 0), m * 0 + -(-c // 32) / 4], 1)[:, None]
    return w.reshape(-1, 3)


def queue(hold, inorder=True):
    """us a launch lasts if group i goes to die i % 4 and, there, to engine (i // 4) % 4, and holds one of its 5 units for hold[i].
    inorder: a die starts its groups in index order, so one that waits for a unit keeps the later ones waiting; else the engines are free of each other."""
    end = 0
    for d in range(DIES):
        free, t = [[0.0] * UNITS for _ in range(ENGINES)], 0.0
        for j, h in enumerate(hold[d::DIES]):
            f = free[j % ENGINES]
            a = t = max(t, f[0]) if inorder else f[0]
            heapq.heapreplace(f, a + h)
            end = max(end, a + h)
    return end


def busiest(g):
    """From a record: the busiest unit's summed group time over the mean of all 80, and the mean unit's busy share of the launch."""
    g, busy = g.reshape(-1, 4), collections.Counter()
    for s, e, hw, xcc in g.tolist(): busy[xcc & 15, hw >> 12 & 15, hw >> 8 & 15] += e - s
    return max(busy.values()) / 100, sum(busy.values()) / 80 / (g[:, 1].max() - g[:, 0].min())


PROMPTS = (9000, 0), (3000, 0), (1000, 0), (4096, 4900), (2000, 7000), (1000, 8000)
ALONE = [(BLOCK * q, BLOCK * c) for q in (1, 2, 4, 8, 16, 28, 40, 55, 70) for c in (0, 8, 16, 28, 40, 55, 69) if q + c <= 70]


def ones(n, *prompts): return [(1, 0)] * (n - len(prompts)) + list(prompts)


FITTING = [[p] for p in ALONE] + [[(1, 0)] * n for n in (1, 64, 256, 1024, 2048, 4096)]
def UNSEEN(): return launches(6016, 80) + launches(6048, 160)


def turns(emit):
    """One prompt after n - 1 one-token rows: vLLM's kernel and the copy, and what the copy's groups did."""
    from vllm.v1.attention.ops import prefix_prefill
    import torch
    (call, o), m = setup(), copy("rec", False)
    o.zero_(); call(prefix_prefill.context_attention_fwd, ones(5, PROMPTS[3]))(); kept = o.clone()
    o.zero_(); record(m, call, ones(5, PROMPTS[3]))
    emit("same output", bool(torch.equal(o, kept)))
    fwds = {"vllm": prefix_prefill.context_attention_fwd, "copy": m.context_attention_fwd}
    m.REC = torch.zeros(4 * int(np.prod(shape(ones(max(COUNTS), PROMPTS[0])))), device="cuda", dtype=torch.int64)
    for (k, p, n), t in timed({(k, p, n): call(f, ones(n, p)) for k, f in fwds.items() for p in PROMPTS for n in COUNTS}).items(): emit(k, p, n, *t)
    for _ in range(3):
        for p, n in ((p, n) for p in PROMPTS for n in COUNTS):
            _, g = record(m, call, ones(n, p))
            emit("units", p, n, *busiest(g))
            if n in (1, 2, 5, 16): emit("groups", p, n, np.median((g[..., -1, 1] - g[..., -1, 0]) / 100, 1).tolist(), gap(g), places(g))


def spread(emit, passes=151):
    """vLLM's own kernel in enough passes to see how far a few of them can be off: the 9000-token prompt;
    then three rounds of the launches that give the queue its costs, alone as a calibration takes them, and the random ones."""
    from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd as fwd
    call, _ = setup()
    for n, t in timed({n: call(fwd, ones(n, PROMPTS[0])) for n in COUNTS}, passes).items(): emit("slowdown", n, *t)
    for _ in range(3):
        for kind, part, passes in (("fitting", FITTING, 150), ("random", UNSEEN(), 15)):
            start = time.monotonic()
            t = timed({i: call(fwd, r) for i, r in enumerate(part)}, passes)
            for i, r in enumerate(part): emit(kind, r, *t[i])
            emit("seconds", kind, passes, time.monotonic() - start)


def gap(g):
    """Median us from the end of a group with work to the next start on its compute unit."""
    units, out = collections.defaultdict(list), []
    for i, (s, e, hw, xcc) in enumerate(g.reshape(-1, 4).tolist()): units[xcc & 15, hw >> 12 & 15, hw >> 8 & 15].append((s, e, i % g.shape[2] == g.shape[2] - 1))
    for u in units.values(): out += [(after - e) / 100 for (_, e, works), (after, *_) in zip(sorted(u), sorted(u)[1:]) if works]
    return statistics.median(out)


def places(g):
    """The most engines any launch index modulo 16 ran on (1 = the index fixes the engine), the most groups at once on a compute unit,
    and the most us by which a group started before one of a lower index on its die."""
    g, engines, units = g.reshape(-1, 4), collections.defaultdict(set), collections.defaultdict(list)
    for i, (s, e, hw, xcc) in enumerate(g.tolist()):
        engines[i % (DIES * ENGINES)].add((xcc & 15, hw >> 12 & 15)); units[xcc & 15, hw >> 12 & 15, hw >> 8 & 15].append((s, e))
    return max(map(len, engines.values())), 1 + max(int(b[0] < a[1]) for u in units.values() for a, b in zip(sorted(u), sorted(u)[1:])), max(int((np.maximum.accumulate(g[d::DIES, 0]) - g[d::DIES, 0]).max()) for d in range(DIES)) / 100


def orders():
    """{name: (requests, the group each launch index runs)}: vLLM's order; the returning groups last; and one prompt's groups, none returning, with long and short ones bunched by engine."""
    out = {}
    for n in (1, 3, 5, 12):
        r = ones(n, PROMPTS[0]); own = np.arange(len(work(r)))
        out[f"{n}, vLLM's order"] = r, own
        if n > 1: out[f"{n}, returning groups last"] = r, np.concatenate((own[work(r)[:, 0] == 1], own[work(r)[:, 0] == 0]))
    r = ones(1, PROMPTS[0]); own = np.arange(len(work(r)))
    for bunch in (1, 5, 10, 20):
        long, short, order = list(own[-(len(own) // 4):]), list(own[:-(len(own) // 4)]), []
        for i in own:
            mine, other = (long, short) if (i // DIES) % ENGINES == i // (DIES * ENGINES * bunch) % ENGINES else (short, long)
            order.append((mine or other).pop(0))
        out[f"1, long groups in bunches of {bunch}"] = r, np.array(order)
    return out


def order(emit, passes=3):
    (call, _), m, cases = setup(), copy("ordered", True), orders()
    for r, x in cases.values(): record(m, call, r, x)
    for i in range(passes):
        names = list(cases); random.Random(i).shuffle(names)
        for k in names:
            r, x = cases[k]
            t, g = record(m, call, r, x)
            emit("order", k, t, (g[..., 1].max() - g[..., 0].min()) / 1e5, *busiest(g))
            if k == "1, vLLM's order": emit("order groups", np.median((g[..., -1, 1] - g[..., -1, 0]) / 100, 1).tolist())


def launches(seed, count):
    """#6016's random launches: 1 to 5 prompts of 130 to 8999 tokens after 0 to 40 one-token rows."""
    r, out = random.Random(seed), []
    for _ in range(count):
        p = [(q, r.choice((0, 0, 700, 2000, 5000, 9000 - q))) for q in (r.randint(130, 8999) for _ in range(r.randint(1, 5)))]
        while sum(q for q, _ in p) > 16000: p.pop()
        out.append([(1, 0)] * r.randint(0, 40) + sorted((q, min(c, 9000 - q)) for q, c in p))
    return out


def table(emit):
    """vLLM's own kernel: one prompt at every request count to 45 over a grid of query and cached tiles, and random launches."""
    from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd as fwd
    call, _ = setup()
    known = [("table", ones(n, p)) for n in range(1, 46) for p in ALONE] + [("returning", [(1, 0)] * n) for n in (1, 64, 256, 1024, 2048, 4096)]
    unseen = [(f"random {s}", r) for s in (6016, 6048) for r in launches(s, 80 if s == 6016 else 160)]
    for part in (known, unseen):
        start = time.monotonic()
        t = timed({i: call(fwd, r) for i, (_, r) in enumerate(part)})
        emit("seconds", part[0][0], len(part), time.monotonic() - start)
        for i, x in t.items(): emit(part[i][0], part[i][1], *x)


def costs(known):
    """c from [(requests, us)] of the FITTING launches."""
    return fitted([(work(r), t) for r, t in known if r[-1][0] > 1], {len(r): t for r, t in known if r[-1][0] == 1})


def prices(known):
    c = costs(known)
    return [predicted(work(r), c) for r in UNSEEN()]


def predicted(w, c, inorder=True, order=slice(None)):
    """us of a launch of these groups by c = (launch, group, own key tile, cached key tile, returning group)."""
    return c[0] + queue(np.where(w[:, 0] == 1, w @ c[1:4], c[4])[order], inorder)


def fitted(launches, returning):
    """c by least squares of the relative error, on launches [(work, us)] of one request."""
    y, c = np.array([t for _, t in launches]), np.array([returning[1], 10, 10, 10, (returning[4096] - returning[1]) / 4096 / HEADS * DIES * ENGINES * UNITS])
    for _ in range(6):
        f = [np.array([predicted(w, c + d) for w, _ in launches]) for d in np.vstack((np.zeros(5), 0.01 * np.eye(4, 5)))]
        c[:4] += np.linalg.lstsq(np.stack([(x - f[0]) / 0.01 / y for x in f[1:]], 1), (y - f[0]) / y, rcond=None)[0]
    return c


def show(d):
    rows = {k: [json.loads(l) for l in open(f"{d}/{k}.jsonl")] for k in ("turns", "order", "table")}
    def three(e): return "{:.1f}, {:.1f}, {:.1f}%".format(*np.percentile(100 * np.abs(e), (50, 90, 100)))
    timed = collections.defaultdict(list)
    for kind, r, *t in rows["table"]:
        if kind == "seconds": print(f"{r}, and the kinds measured with it: {t[0]} launches, 15 passes in {t[1]:.0f} s")
        else: timed[kind].append(([tuple(p) for p in r], 1e3 * statistics.median(t)))
    c = costs([x for x in timed["table"] if len(x[0]) == 1] + timed["returning"])
    print("us from the original's launches of one request: launch {:.0f}, group {:.1f}, own key tile {:.2f}, cached key tile {:.2f}; returning group {:.2f}".format(*c))
    groups = [(1, m + 1, -(-r[1][1] // 32) / 4, us + r[4]) for r in rows["turns"] if r[0] == "groups" for m, us in enumerate(r[3])]
    A = np.array(groups); k = np.linalg.lstsq(A[:, :3], A[:, 3], rcond=None)[0]
    print("us read in the copy's groups, the unit's idle gap in: group {:.1f}, own key tile {:.2f}, cached key tile {:.2f}".format(*k), "| most off a group:", f"{np.abs(A[:, :3] @ k - A[:, 3]).max():.0f} us, {np.abs(A[:, :3] @ k / A[:, 3] - 1).max():.1%}")
    print("the copy writes what vLLM's kernel writes:", rows["turns"][0][1], "| most engines for a launch index modulo 16, groups at once on a unit, us a group started before a lower index on its die:", [max(x) for x in zip(*(r[5] for r in rows["turns"] if r[0] == "groups"))])

    seen, units = {(r[0], tuple(r[1]), r[2]): 1e3 * statistics.median(r[3:]) for r in rows["turns"] if r[0] in ("vllm", "copy")}, collections.defaultdict(list)
    for r in rows["turns"]:
        if r[0] == "units": units[tuple(r[1]), r[2]].append(r[3:])
    x = {(p, n): [seen["vllm", p, n], seen["copy", p, n], *np.median(units[p, n], 0), *(predicted(work(ones(n, p)), c, i) for i in (True, False))] for p in PROMPTS for n in COUNTS}
    print("\nslowdown over the largest power of two that divides the requests: vLLM's kernel | the copy's busiest unit, its groups summed | engines free of each other | dies in index order || share of the launch the units work\nprompt, cached:", *PROMPTS)
    for n in COUNTS:
        def over(p, i): return x[p, n][i] / x[p, int(np.gcd(n, 16))][i]
        print(f"{n:3}", *(f"| {over(p, 0):.2f} {over(p, 2):.2f} {over(p, 5):.2f} {over(p, 4):.2f}" for p in PROMPTS), f"|| {x[PROMPTS[0], n][3]:.2f}")
    for p in PROMPTS: print(f"{p!s:13} 1 request {x[p, 1][0] / 1e3:.2f} ms | dies in index order over vLLM's kernel: {three([x[p, n][4] / x[p, n][0] - 1 for n in COUNTS])} | the copy over it:", *(f"{x[p, n][1] / x[p, n][0] - 1:+.1%}" for n in COUNTS))
    print("\nthe copy with its groups in another order, one 9000-token prompt: ms from first start to last end, three passes | in index order, engines free | busiest engine's work over the mean")
    held, cases = np.array([0, *k, 0.84]), orders()  # 0.84: us the copy's returning group holds its unit
    for name, (r, o) in cases.items():
        w = work(r); h = np.where(w[:, 0] == 1, w @ held[1:4], 0)[o]
        print(f"{name:36}", *(f"{q[3]:.2f}" for q in rows["order"] if q[1] == name), "|", *(f"{predicted(w, held, i, o) / 1e3:.2f}" for i in (True, False)), f"| {max(h[e::16].sum() for e in range(16)) / h.sum() * 16:.2f}")

    def tiles(q, ctx): q = -(-q // BLOCK); return np.array([q, q * q, q * ctx / BLOCK, ctx / BLOCK, 1])
    at = {n: [(tiles(*r[-1]), t) for r, t in timed["table"] if len(r) == n] for n in range(1, 46)}
    fits = {n: np.linalg.lstsq(*map(np.array, zip(*g)), rcond=None)[0] for n, g in at.items()}
    def together(r, alone):
        """us of prompts from each alone: summed where they run on the same engines, then the longest sum; a context by the longest query, whose tiles all read it."""
        sums, n, long = collections.Counter(), len(r), max(q for q, _ in r)
        for i, (q, ctx) in enumerate(r):
            if q > 1: sums[i % math.gcd(n, DIES * ENGINES)] += alone(n, q, 0) + (alone(n, long, ctx) - alone(n, long, 0) if ctx else 0)
        return max(sums.values())
    def table(r): return fits[len(r)][4] + together(r, lambda n, q, ctx: fits[n][:4] @ tiles(q, ctx)[:4])
    print("\nerror on random launches: p50, p90, most; long: the most of those over 0.3 s in 36 layers")
    unseen = timed["random 6016"] + timed["random 6048"]
    copied = np.array([c[0], *k, c[4]])
    for label, price in (("in index order, costs from launches of one request", lambda r: predicted(work(r), c)), ("in index order, costs read in the copy's groups", lambda r: predicted(work(r), copied)),
                         ("engines free of each other", lambda r: predicted(work(r), c, False)), ("the table", table)):
        e = np.array([price(r) / t - 1 for r, t in unseen]); one = np.array([sum(q > 1 for q, _ in r) == 1 for r, _ in unseen]); long = np.array([t > LONG for _, t in unseen])
        print(f"{label:52} all {len(e)}: {three(e)} | long, {long.sum()}: {np.abs(e[long]).max():.1%} | one prompt, {one.sum()}: {three(e[one])} | more: {three(e[~one])} | mean {e.mean():+.1%}")
    e = np.array([(table(r) / t - 1, (c[0] + together(r, lambda n, q, ctx: predicted(work(ones(n, (q, ctx))), c) - c[0])) / predicted(work(r), c) - 1) for r, t in unseen])
    kinds = np.array([sum(q > 1 for q, _ in r) > 1 and 1 + len(r) % 2 for r, _ in unseen])
    print("\nwhat the table misses because prompts hold each other back: the table | its way to add prompts, on the queue's prices of each alone, over the queue's price of all | the first less the second")
    for i, label in enumerate(("one prompt", "more, even requests", "more, odd requests")): print(f"{label:20} {(kinds == i).sum():3}", *(f"| {three(x[kinds == i])}, mean {x[kinds == i].mean():+.1%}" for x in (e[:, 0], e[:, 1], e[:, 0] - e[:, 1])))
    print("\nrandom launches at 16 requests and above it where #6037 missed: requests, prompts, ms | error | in index order over engines free")
    for r, t in sorted(unseen, key=lambda u: len(u[0])):
        if len(r) in (16, 31, 32, 40): w = work(r); f = predicted(w, c); print(f"{len(r)} {[p for p in r if p[0] > 1]!s:90} {t / 1e3:6.1f} | {f / t - 1:+.1%} | {f / predicted(w, c, False):.2f}")

    if not os.path.exists(f"{d}/spread.jsonl"): return
    series = [json.loads(l) for l in open(f"{d}/spread.jsonl")]
    t = {n: np.array(x) for kind, n, *x in series if kind == "slowdown"}
    print(f"\nthe kernel's slowdowns of a 9000-token prompt from a few passes in a row, against all {len(t[1])}: the most any count is off | runs of passes with a count off by over 0.02")
    print("launches over 2% slower than their median:", {n: int((x > 1.02 * np.median(x)).sum()) for n, x in t.items()})
    for k in (3, 5, 7, 9, 15, 21):
        def off(f): return np.max([np.abs([f(x[i:i + k]) / f(t[math.gcd(n, 16)][i:i + k]) - f(x) / f(t[math.gcd(n, 16)]) for i in range(len(x) - k + 1)]) for n, x in t.items()], 0)
        print(f"{k:3} passes", *(f"| {name} {off(f).max():.3f}, {(off(f) > 0.02).sum()} of {len(off(f))}" for name, f in (("median", np.median), ("fastest", np.min))))
    print("\nthe queue's error on the random launches from a few passes in a row: p90; most of the long launches; how many runs of passes put a long launch over 10%")
    for _, kind, passes, sec in (r for r in series if r[0] == "seconds"): print(f"{kind}: {passes} passes in {sec:.0f} s", end="; ")
    print()
    rounds = {kind: np.array([t for k, _, *t in series if k == kind]).reshape(3, size, -1) * 1e3 for kind, size in (("fitting", len(FITTING)), ("random", len(UNSEEN())))}
    def runs(kind, k): return [np.median(x[:, i:i + k], 1) for x in rounds[kind] for i in range(0, x.shape[1] - k + 1, k)]
    whole = {kind: np.median(np.concatenate(list(x), 1), 1) for kind, x in rounds.items()}
    with multiprocessing.get_context("fork").Pool(32) as pool:
        def by(kinds): return np.array(pool.map(prices, [list(zip(FITTING, map(float, x))) for x in kinds], 1))
        sure = by([whole["fitting"]])
        for k in (3, 5, 9, 15):
            few, seen = by(runs("fitting", k)), runs("random", k)
            for label, ps, ts in (("costs", few, [whole["random"]]), ("launches", sure, seen), ("both", few, seen)):
                e = np.array([np.abs(p / t - 1) for p in ps for t in ts]); p90, most = np.percentile(e, 90, axis=1), e[:, whole["random"] > LONG].max(1)
                print(f"{k:3} passes, {label:8} | {p90.min():.1%} to {p90.max():.1%} | {most.min():.1%} to {most.max():.1%} | {(most > 0.1).sum()} of {len(most)}")


if __name__ == "__main__":
    if sys.argv[1] == "show": show(sys.argv[2])
    else:
        out = open(sys.argv[2], "w", buffering=1)
        {"turns": turns, "order": order, "table": table, "spread": spread}[sys.argv[1]](lambda *row: out.write(json.dumps(row) + "\n"))
