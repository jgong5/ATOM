# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6162: how many groups of SGLang's decode attention an engine of an MI308X holds before its die waits, and what a started one takes.
Needs `spike/decode.py` of branch task-6143 beside it. `alone OUT.jsonl` times the controls; `serve OUT.jsonl MODEL` sends a new check load to the server; `show DIR6143 DIR` prices hold.c's form on every record, on a CPU."""
import collections, ctypes, json, os, random, statistics, subprocess, sys
import decode as d

d.LOADS["third"] = 61434, [*range(1, 17), *range(31, 35)]  # seed, row counts; posted on #6162 before the run
PLACES, KNOTS, ALL = {"160": 3, "248": 2, "352": 1}, (1, 65, 129, 193, 256), (16, 32, 48, 64, 128, 256, 512, 1024)  # a unit's places by a wave's vector registers, 512 a SIMD; tokens
turn = lambda k, at=(): [2 * k * 256] + [k * 256 if i in at else 1 for i in range(1, 32)]  # one row of 2k partitions, two of k: on engine 4 of its die, or on engine 1 of the next
few = lambda k, rows: [k if i % 16 == 0 and i < 16 * rows else 0 for i in range(512)]  # `rows` rows of k tokens, all on engine 0; every other group returns
CASES = {("registers", at, regs): (turn(8, at), 16, regs) for at in ((), (1, 17), (4, 20)) for regs in PLACES}
CASES |= {("returning", k, at, p): (turn(k, at) if k else [1] * 32, p, "160") for k, at in ((0, ()), (16, ()), (16, (1, 17)), (16, (4, 20)), (32, (4, 20))) for p in ALL if p >= 2 * k}
CASES |= {("held", p): ([1] * 32, p, "352") for p in (512, 1024)}
CASES |= {("rate", k, regs, rows): (few(k, rows), 1, regs) for k in KNOTS for regs in PLACES for rows in (16, 32)}
CASES |= {("start", l): ([dict(zip((e, e + 16, e + 32, e + 48), l)).get(i, 1) for i in range(64)], 16, "160") for e, l in ((0, (512,) * 4), (1, (257, 257, 513, 513)))}
SEEN = {(regs, p): ([256 * p] + [1] * 15, max(16, p), regs) for regs in PLACES for p in (2, 4, 8, 16, 32)}  # one long row, on engine 0; each group's own times read
READ = '''#define TICK(t) asm volatile("s_waitcnt vmcnt(0)\\n s_memrealtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(t))
    unsigned long long t0, t1; unsigned hw, xcc; TICK(t0);
'''
DONE = '''TICK(t1); asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)\\n s_getreg_b32 %1, hwreg(HW_REG_XCC_ID)" : "=s"(hw), "=s"(xcc));
    if(threadIdx.x % 64 == 0) { long long* o = (long long*)q_scale_ptr + 4 * (threadIdx.x / 64 + 4 * (blockIdx.x + (long long)gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))); o[0] = t0; o[1] = t1; o[2] = hw; o[3] = xcc; }
'''


def alone(out, passes=9):
    import torch
    from csrc.cpp_itfs import utils
    from csrc.cpp_itfs.pa import pa_ragged
    source, real, now = open(f"{utils.AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa_ragged.cuh").read(), pa_ragged.compile_template_op, [None]
    for regs in PLACES:
        for read in (0, 1):  # the kernel as it is but for the registers it asks for, by naming one it does not use, and for its groups' times
            head, body = source.split("    const int seq_idx       = blockIdx.x;\n", 1)
            end = body.rindex("}", 0, body.index("// Grid: (num_heads"))
            claim = {"160": "", "248": 'asm volatile("" ::: "a100");\n', "352": 'asm volatile("" ::: "a200");\n'}[regs]
            os.makedirs(f"/tmp/w/{regs}_{read}", exist_ok=True)
            with open(f"/tmp/w/{regs}_{read}/pa_ragged.cuh", "w") as f: f.write(head + claim + READ * read + "    const int seq_idx       = blockIdx.x;\n" + body[:end] + DONE * read + body[end:])
    def compiled(template, md, includes, **k):
        return real(template, md, [f"/tmp/w/{now[0]}/pa_ragged.cuh" if i.endswith("pa_ragged.cuh") else i for i in includes], **(k | dict(func_name=f"hold_{now[0]}_{k['npar_loops']}")))
    pa_ragged.compile_template_op = compiled
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    keys, values, q, o = torch.randn(200000, 1, 8, 128, **bf), torch.randn(200000, 1, 8, 128, **bf), torch.randn(512, 32, 128, **bf), torch.empty(512, 32, 128, **bf)
    work, last, one, trash = torch.empty(512 * 32 * 128 * 264, device="cuda", dtype=torch.uint8), torch.ones(512, **i32), torch.ones(1, device="cuda"), torch.empty(1 << 30, device="cuda", dtype=torch.uint8)
    def launch(ctx, parts, regs, times=None):
        n, ptr, pages = len(ctx), torch.tensor([0, *ctx], **i32).cumsum(0).int(), torch.arange(sum(ctx), **i32)
        def go():
            now[0] = f"{regs}_{int(times is not None)}"
            trash.zero_()  # the keys leave the card's cache
            a = d.event()
            pa_ragged.paged_attention_ragged(o[:n], work, q[:n], keys, values, 128 ** -0.5, ptr, pages, last, 1, parts, None, "auto", "NHD", 0.0, one, one, None, 256, 1, times)
            b = d.event(); b.synchronize()
            return a.elapsed_time(b) * 1e3
        go()
        return go
    calls, us, stopped = {key: launch(*case) for key, case in CASES.items()}, collections.defaultdict(list), 0
    while len(us) < len(calls) or len(us[next(iter(calls))]) < passes:
        order, before = random.Random(len(us["order"])).sample(list(calls), len(calls)), d.evicted()
        took = {key: calls[key]() for key in order}
        us["order"].append(0)
        if d.evicted() != before: stopped += 1; continue
        for key, t in took.items(): us[key].append(t)
    print("passes taken again for a stop:", stopped)
    with open(out, "w") as f:
        for key in calls: f.write(json.dumps([key, us[key]]) + "\n")
        for (regs, p), (ctx, parts, _) in SEEN.items():
            times = torch.zeros(8, parts, 16, 4, 4, device="cuda", dtype=torch.int64)
            go, before = launch(ctx, parts, regs, times), d.evicted()
            span, r = go(), times.cpu()
            assert d.evicted() == before, "stopped while its groups' times were read"
            groups = [(int(r[h, i, 0, :, 0].min()), int(r[h, i, 0, :, 1].max()), int(r[h, i, 0, 0, 2]) >> 8 & 255) for h in range(8) for i in range(p)]  # start, end in 10 ns; unit
            f.write(json.dumps([["seen", regs, p], span, groups]) + "\n")


def serve(out, model): d.serve(out, model, "third")


def ages(groups, n):
    """The share of a unit's work its oldest group gets, and each younger one, with n on it: over each group's life the shares times the unit's rate add up to the group."""
    import numpy as np
    units, X = collections.defaultdict(list), []
    for g in sorted(groups): units[g[2]].append(g[:2])
    for l in units.values():
        x, ts = np.zeros((len(l), 9)), sorted({t for g in l for t in g})
        for a, b in zip(ts, ts[1:]):
            on = [i for i, g in enumerate(l) if g[0] <= a and g[1] >= b][:3]
            for age, i in enumerate(on): x[i, 3 * len(on) - 3 + age] += b - a
        X.append(x)
    X = np.concatenate(X)
    rate = np.linalg.lstsq(X, np.ones(len(X)), rcond=None)[0][3 * n - 3:3 * n]
    return rate / rate.sum()


def show(old, new):
    import numpy as np
    here, mid = os.path.dirname(os.path.abspath(__file__)), statistics.median
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", "/tmp/hold.so", here + "/hold.c", "-lm"])
    lib = ctypes.CDLL("/tmp/hold.so"); lib.launch.restype = ctypes.c_double
    records = [json.loads(l) for l in open(os.path.join(new, "alone.jsonl"))]
    tup = lambda x: tuple(map(tup, x)) if isinstance(x, list) else x
    us, seen = {tup(r[0]): mid(r[1]) for r in records if len(r) == 2}, {tup(r[0])[1:]: r[1:] for r in records if len(r) == 3}
    print("## Groups of the long row its engine starts before its first one ends, by a wave's vector registers and the row's partitions")
    for regs in PLACES: print(f"  {regs} registers, {PLACES[regs]} a unit:", *(f"{p}: {sum(g[0] < min(e[1] for e in seen[regs, p][1]) for g in seen[regs, p][1])}" for p in (2, 4, 8, 16, 32)))
    every = np.array([[(us["rate", k, regs, 32] - us["rate", k, regs, 16]) / 25.6 for k in KNOTS] for regs in ("352", "248", "160")])  # 128 groups more on 5 units
    share = np.array([ages(seen[regs, 32][1], n) for n, regs in enumerate(("352", "248", "160"), 1)])
    pace, held = (us["returning", 0, (), 1024] - us["returning", 0, (), 512]) / 2 ** 17 * 4, (us["held", 1024] - us["held", 512]) / 2 ** 17 * 80
    print("## Read from the controls\n  us between a unit's ends, by groups on it, at", KNOTS, "tokens:", every.round(2).tolist(), "\n  share by age:", share.round(3).tolist(), f"\n  a returning group: {pace * 1e3:.2f} ns of its die, a place for {held * 1e3:.0f} ns")
    def chain(ctx, size, parts=None, places=3, pace=pace, held=held):
        c = np.array(ctx + [1] * (size - len(ctx)), np.int32)
        return lib.launch(c.ctypes.data_as(ctypes.c_void_p), size, parts or d.buckets(max(ctx)), places, ctypes.c_double(pace), ctypes.c_double(held), every.ctypes.data_as(ctypes.c_void_p), share.ctypes.data_as(ctypes.c_void_p))
    rest = lambda ctx, size: (1, size, sum(ctx) + size - len(ctx))
    read = lambda where, name: [json.loads(l) for l in open(os.path.join(where, name + ".jsonl"))]
    alone = read(old, "alone")
    products = {r[0][1]: mid(r[1]) for r in alone if r[0][0] == "products"}
    cases = [r for r in alone if len(r) == 4 and r[0] not in ("page order", "eager")]
    y = np.array([(mid(r[3]) - products[len(r[1])]) / d.LAYERS * 1e3 for r in cases])
    X, s = np.array([rest(r[1], len(r[1])) for r in cases], float), np.array([chain(r[1], len(r[1]), r[2].get("parts")) for r in cases])
    b = np.linalg.lstsq(X / y[:, None], (y - s) / y, rcond=None)[0]
    print("  fitted on #6143's lone launches: us a launch, a row, a token of any row:", b.round(5).tolist())
    print("## #6143's lone launches:", d.off((s + X @ b) / y - 1), "\n  its turns on a die, read/priced us:", *(f"{u:.0f}/{v:.0f}" for r, u, v in zip(cases, y, s + X @ b) if r[0] == "turn on a die"))
    was = np.array([11.29, .01181, 4.160, .00819, .00031])  # the costs on #6130, its last chain picked with a start as 508 tokens
    before = lambda ctx, size, parts=None: d.columns(ctx, size, parts, start=508) @ was
    print("## The controls, us read / priced here / priced by #6143's costs")
    for key, (ctx, parts, regs) in CASES.items():
        if key[0] != "rate": print(" ", *key, f": {us[key]:.1f} / {chain(ctx, len(ctx), parts, PLACES[regs]) + np.dot(rest(ctx, len(ctx)), b):.1f} / {before(ctx, len(ctx), parts):.1f}")
    took = collections.defaultdict(list)
    for r in read(old, "controls"):
        if not r["stopped"] and max(r["contexts"]) <= 4096 and (r["how"], r["hold"], r["without"]) == ("eager", 1, "attention"): took[len(r["contexts"])].append(r["ms"]["run-end"] + r["ms"].get("end-done", 0))
    for where, load in ((old, "check"), (old, "second"), (new, "third")):
        if not os.path.exists(os.path.join(where, load + ".jsonl")): continue
        rows = [r for r in read(where, load) if len(r["contexts"]) in d.LOADS[load][1] and r["how"] == "graph"]
        used = [r for r in rows if not r["stopped"]]
        size, ms = [min(s for s in d.SIZES if s >= len(r["contexts"])) for r in used], np.array([r["ms"]["run-end"] + r["ms"]["end-done"] for r in used])
        given, prompt = np.array([mid(took[s]) for s in size]), np.array([r["launch_ms"] < 2 for r in used])
        print(f"## {load} serve: {len(used)} steps, {len(rows) - len(used)} left out for a stop, {sum(prompt)} launched within 2 ms, contexts to {max(max(r['contexts']) for r in used)}")
        price = {"here": [chain(r["contexts"], s) + np.dot(rest(r["contexts"], s), b) for r, s in zip(used, size)], "#6143's costs": [before(r["contexts"], s) for r, s in zip(used, size)]}
        errors = {name: (given + np.array(p) * d.LAYERS / 1e3) / ms - 1 for name, p in price.items()}
        for name, e in errors.items():
            print(f"  {name}, all:", d.off(e), "| launched within 2 ms:", d.off(e[prompt]))
            for i in sorted(np.flatnonzero(prompt), key=lambda i: -abs(e[i]))[:3]: print(f"    {len(used[i]['contexts'])} rows, longest {max(used[i]['contexts'])}: read {ms[i]:.2f} ms,", *(f"{k} {v[i] * 100:+.1f}%" for k, v in errors.items()))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
