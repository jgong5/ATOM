# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spikes #6162 and #6218: how many groups of SGLang's decode attention an engine of an MI308X holds before its die waits, and what groups that start together take.
Needs `spike/decode.py` of branch task-6143 beside it. `alone OUT.jsonl` times the controls; `serve OUT.jsonl MODEL` sends a new check load to the server; `show DIR6143 DIR6162 DIR` prices hold.c's form on every record, on a CPU."""
import collections, ctypes, json, os, random, statistics, subprocess, sys
import decode as d

d.LOADS["third"] = 61434, [*range(1, 17), *range(31, 35)]  # seed, row counts; posted on #6162 before the run
d.LOADS["fourth"] = 62184, [*range(1, 17), *range(31, 35)]  # posted on #6218 before the run
PLACES, KNOTS, ALL = {"160": 3, "248": 2, "352": 1}, (1, 65, 129, 193, 256), (16, 32, 48, 64, 128, 256, 512, 1024)  # a unit's places by a wave's vector registers, 512 a SIMD; tokens
turn = lambda k, at=(): [2 * k * 256] + [k * 256 if i in at else 1 for i in range(1, 32)]  # one row of 2k partitions, two of k: on engine 4 of its die, or on engine 1 of the next
few = lambda k, rows, engines=1: [k if i % 16 < engines and i < 16 * rows else 0 for i in range(512)]  # `rows` rows of k tokens on each of the first engines; every other group returns
CASES = {("registers", at, regs): (turn(8, at), 16, regs) for at in ((), (1, 17), (4, 20)) for regs in PLACES}
CASES |= {("returning", k, at, p): (turn(k, at) if k else [1] * 32, p, "160") for k, at in ((0, ()), (16, ()), (16, (1, 17)), (16, (4, 20)), (32, (4, 20))) for p in ALL if p >= 2 * k}
CASES |= {("held", p): ([1] * 32, p, "352") for p in (512, 1024)}
CASES |= {("rate", k, regs, rows): (few(k, rows), 1, regs) for k in KNOTS for regs in PLACES for rows in (16, 32)}
CASES |= {("start", l): ([dict(zip((e, e + 16, e + 32, e + 48), l)).get(i, 1) for i in range(64)], 16, "160") for e, l in ((0, (512,) * 4), (1, (257, 257, 513, 513)))}
CASES |= {("order", at, how): (turn(16, at), 1024, how) for at in ((), (4, 20)) for how in ("first32", "first1024", "gap32")}  # one launch, its groups in another order
CASES |= {("engines", n, rows, wrap): (few(256, rows, n), 1, "160", wrap) for n in (1, 16) for rows in (16, 32) for wrap in (None, 256)}  # each row's own keys, or all the same 256, in the cache
ORDER = {"first32": (32, 1), "first1024": (1024, 1), "gap32": (32, 32)}  # hold.c's first and gap
SEEN = {(regs, p): ([256 * p] + [1] * 15, max(16, p), regs) for regs in PLACES for p in (2, 4, 8, 16, 32)}  # one long row, on engine 0; each group's own times read
SEEN |= {("loads", regs, k): (few(k, 32), 1, regs) for regs in PLACES for k in KNOTS}
SEEN |= {("apart", us): (turn(16), 1024, f"apart{us}") for us in (0, 2, 4, 6)}  # a unit's second and third group of each head held back by `us` and twice that
READ = '''#define TICK(t) asm volatile("s_waitcnt vmcnt(0)\\n s_memrealtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(t))
    unsigned long long t0, t1; unsigned hw; TICK(t0);
'''
WAIT = "    if(blockIdx.x == 0 && blockIdx.y < 15) do { asm volatile(\"s_sleep 1\"); TICK(t1); } while(t1 - t0 < blockIdx.y / 5 * %dull);\n    TICK(t0);\n"
OUT = "((long long*)q_scale_ptr + 4 * (threadIdx.x / 64 + 4 * (blockIdx.x + (long long)gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))))"
LOADED = '    { unsigned long long t; asm volatile("s_memrealtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(t)); if(threadIdx.x % 64 == 0) ' + OUT + "[3] = t; }\n"  # a wave's first keys are in
DONE = 'TICK(t1); asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw)); if(threadIdx.x % 64 == 0) { long long* o = ' + OUT + "; o[0] = t0; o[1] = t1; o[2] = hw; }\n"
PLACE = '''#include <hip/hip_runtime.h>
struct Place { unsigned x, y, z; };
__device__ __forceinline__ Place place() { unsigned l = blockIdx.y + 1024 * blockIdx.z; l = l %% %d ? 1024 * 8 : l / %d; return {blockIdx.x, l < 8 * %d ? l %% %d : 1023, l < 8 * %d ? l / %d : 7}; }
#define blockIdx place()
'''


def alone(out, passes=9):
    import torch
    from csrc.cpp_itfs import utils
    from csrc.cpp_itfs.pa import pa_ragged
    source, real, now = open(f"{utils.AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa_ragged.cuh").read(), pa_ragged.compile_template_op, [None]
    inner = open(f"{utils.AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa_kernels.cuh").read()
    def ordered(text, place, reduce):  # up to the reduce kernel, which keeps its order
        at = text.rindex("template <", 0, text.index(reduce))
        return place + text[:at] + "#undef blockIdx\n" + text[at:]
    for name in {case[2] for case in [*CASES.values(), *SEEN.values()]}:
        for read in (0, 1):  # the kernel as it is but for the registers it asks for, by naming one it does not use, for its groups' order, and for their times
            head, body = source.split("    const int seq_idx       = blockIdx.x;\n", 1)
            end, folder = body.rindex("}", 0, body.index("// Grid: (num_heads")), f"/tmp/w/{name}_{read}"
            claim = {"248": 'asm volatile("" ::: "a100");\n', "352": 'asm volatile("" ::: "a200");\n'}.get(name, "")
            first, gap = ORDER.get(name, (0, 0))
            wait = WAIT % (100 * int(name[5:])) if name[:5] == "apart" else ""
            mark = "    __syncthreads(); // sync before writing to shared mem\n"
            assert mark in inner and '#include "pa_kernels.cuh"' in head
            os.makedirs(folder, exist_ok=True)
            with open(folder + "/kernels.cuh", "w") as f: f.write(ordered(inner.replace(mark, mark + LOADED * read, 1), PLACE % (gap, gap, *[first] * 4) if first else "", "_paged_attention_ll4mi_reduce_kernel"))
            text = head.replace('#include "pa_kernels.cuh"', f'#include "{folder}/kernels.cuh"\n' + "#define blockIdx place()\n" * bool(first)) + claim + (READ + wait) * read + "    const int seq_idx       = blockIdx.x;\n" + body[:end] + DONE * read + body[end:]
            with open(folder + "/pa_ragged.cuh", "w") as f: f.write(ordered(text, "", "paged_attention_ll4mi_reduce_kernel("))
    def compiled(template, md, includes, **k):
        return real(template, md, [f"/tmp/w/{now[0]}/pa_ragged.cuh" if i.endswith("pa_ragged.cuh") else i for i in includes], **(k | dict(func_name=f"hold_{now[0]}_{k['npar_loops']}")))
    pa_ragged.compile_template_op = compiled
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    keys, values, q, o = torch.randn(200000, 1, 8, 128, **bf), torch.randn(200000, 1, 8, 128, **bf), torch.randn(512, 32, 128, **bf), torch.empty(512, 32, 128, **bf)
    work, last, one, trash = torch.empty(512 * 32 * 128 * 264, device="cuda", dtype=torch.uint8), torch.ones(512, **i32), torch.ones(1, device="cuda"), torch.empty(1 << 30, device="cuda", dtype=torch.uint8)
    def launch(ctx, parts, name, wrap=None, times=None):
        n, ptr, pages = len(ctx), torch.tensor([0, *ctx], **i32).cumsum(0).int(), torch.arange(sum(ctx), **i32) % (wrap or sum(ctx) + 1)
        def go():
            now[0] = f"{name}_{int(times is not None)}"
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
        for key, (ctx, parts, name) in SEEN.items():
            times, record = torch.zeros(8, parts, len(ctx), 4, 4, device="cuda", dtype=torch.int64), []
            go = launch(ctx, parts, name, times=times)
            while len(record) < 3:
                before, span, t = d.evicted(), go(), times.cpu()
                if d.evicted() != before: print("a run of", key, "taken again for a stop"); continue
                groups = [t[h, p, i] for h in range(8) for p in range(-(-ctx[0] // 256)) for i in range(0, len(ctx), 16) if ctx[i] == ctx[0]]
                record.append((span, [(int(g[:, 0].min()), int(g[:, 3].max()), int(g[:, 1].max()), int(g[0, 2]) >> 8 & 255) for g in groups]))  # start, first keys in, end in 10 ns; unit
            f.write(json.dumps([["seen", *key], *zip(*record)]) + "\n")


def serve(out, model): d.serve(out, model, "fourth")


def after(groups, n):
    """us from a group's first keys in to the end of a group on its unit, and on to the start of the next, with n on each of the 5 units all along."""
    import numpy as np
    start, loaded, end, _ = np.array(sorted(map(tuple, groups))).T
    return (np.median((end - loaded)[10 * n:-5 * n]) + np.median(start[10 * n:] - np.sort(end)[5 * n:-5 * n])) / 100


def show(old, last, new):
    import numpy as np
    here, mid = os.path.dirname(os.path.abspath(__file__)), statistics.median
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", "/tmp/hold.so", here + "/hold.c", "-lm"])
    lib = ctypes.CDLL("/tmp/hold.so"); lib.launch.restype = ctypes.c_double
    records = [json.loads(l) for l in open(os.path.join(new, "alone.jsonl"))]
    tup = lambda x: tuple(map(tup, x)) if isinstance(x, list) else x
    us, seen = {tup(r[0]): mid(r[1]) for r in records if len(r) == 2}, {tup(r[0])[1:]: r[2] for r in records if len(r) == 3}
    print("## Groups of the long row its engine starts before its first one ends, by a wave's vector registers and the row's partitions")
    for regs in PLACES: print(f"  {regs} registers, {PLACES[regs]} a unit:", *(f"{p}: {sum(g[0] < min(e[2] for e in seen[regs, p][0]) for g in seen[regs, p][0])}" for p in (2, 4, 8, 16, 32)))
    every = np.array([[(us["rate", k, regs, 32] - us["rate", k, regs, 16]) / 25.6 for k in KNOTS] for regs in ("352", "248", "160")])  # 128 groups more on 5 units
    print("## us from a group's start to its first keys in, and to its end, by its place on its unit")
    for n, regs in enumerate(("352", "248", "160"), 1):
        t = np.median([(g := np.array(sorted(map(tuple, groups))))[:, 1:3] - g[:, :1] for groups in seen[regs, 32]], 0) / 100
        print(f"  one long row, {n} a unit, those that start together:", *(np.median(t[5 * k:5 * k + 5], 0).round(1).tolist() for k in range(n)), "later:", np.median(t[5 * n:], 0).round(1).tolist())
    for hold in (0, 2, 4, 6):
        g = np.array(seen["apart", hold])[..., :3].reshape(3, 8, 32, 3) / 100
        print(f"  1,024 partitions, second and third held back {hold} and {2 * hold} us:", *(np.median((g[..., 1:] - g[..., :1])[:, :, 5 * k:5 * k + 5], (0, 1, 2)).round(1).tolist() for k in range(3)), "| a head from its first start to its last end, by run:", np.median(g[..., 2].max(2) - g[..., 0].min(2), 1).round(1).tolist())
    keys = every[2].copy()  # with three on a unit the next group's keys always wait: its groups end a load apart
    tail = np.array([every[0] - keys, 2 * every[1] - keys, np.minimum([mid(after(groups, 3) for groups in seen["loads", "160", k]) for k in KNOTS], 2 * keys)])
    for n, regs in enumerate(("352", "248"), 1): print(f"  us between a unit's ends with {n} on it, at", KNOTS, "tokens, from one load at a time and the times above, nothing fitted:", [round(float(keys[j] + mid(after(groups, n) for groups in seen["loads", regs, k])) / n, 2) for j, k in enumerate(KNOTS)], "read:", every[n - 1].round(2).tolist())
    pace, held = (us["returning", 0, (), 1024] - us["returning", 0, (), 512]) / 2 ** 17 * 4, (us["held", 1024] - us["held", 512]) / 2 ** 17 * 80
    print("## Read from the controls\n  us between a unit's ends, by groups on it, at", KNOTS, "tokens:", every.round(2).tolist(), "\n  a load:", keys.round(2).tolist(), "\n  from it to the group's end, by groups on the unit:", tail.round(2).tolist(), f"\n  a returning group: {pace * 1e3:.2f} ns of its die, a place for {held * 1e3:.0f} ns")
    def chain(ctx, size, parts=None, places=3, first=None, gap=1):
        c = np.array(ctx + [1] * (size - len(ctx)), np.int32)
        parts = parts or d.buckets(max(ctx))
        return lib.launch(c.ctypes.data_as(ctypes.c_void_p), size, parts, places, ctypes.c_double(pace), ctypes.c_double(held), keys.ctypes.data_as(ctypes.c_void_p), tail.ctypes.data_as(ctypes.c_void_p), first or parts, gap)
    rest = lambda ctx, size: (1, sum(ctx) + size - len(ctx))
    read = lambda where, name: [json.loads(l) for l in open(os.path.join(where, name + ".jsonl"))]
    alone = read(old, "alone")
    products = {r[0][1]: mid(r[1]) for r in alone if r[0][0] == "products"}
    cases = [r for r in alone if len(r) == 4 and r[0] not in ("page order", "eager")]
    y = np.array([(mid(r[3]) - products[len(r[1])]) / d.LAYERS * 1e3 for r in cases])
    X, s = np.array([rest(r[1], len(r[1])) for r in cases], float), np.array([chain(r[1], len(r[1]), r[2].get("parts")) for r in cases])
    b = np.linalg.lstsq(X / y[:, None], (y - s) / y, rcond=None)[0]
    print("  fitted on #6143's lone launches: us a launch, a token of any row:", b.round(5).tolist())
    print("## #6143's lone launches:", d.off((s + X @ b) / y - 1), "\n  its turns on a die, read/priced us:", *(f"{u:.0f}/{v:.0f}" for r, u, v in zip(cases, y, s + X @ b) if r[0] == "turn on a die"))
    was = np.array([11.29, .01181, 4.160, .00819, .00031])  # the costs on #6130, its last chain picked with a start as 508 tokens
    before = lambda ctx, size, parts=None: d.columns(ctx, size, parts, start=508) @ was
    print("## The controls, us read / priced here / priced by #6143's costs")
    for key, (ctx, parts, name, *_) in CASES.items():
        if key[0] != "rate": print(" ", *key, f": {us[key]:.1f} / {chain(ctx, len(ctx), parts, PLACES.get(name, 3), *ORDER.get(name, ())) + np.dot(rest(ctx, len(ctx)), b):.1f} / {before(ctx, len(ctx), parts):.1f}")
    took = collections.defaultdict(list)
    for r in read(old, "controls"):
        if not r["stopped"] and max(r["contexts"]) <= 4096 and (r["how"], r["hold"], r["without"]) == ("eager", 1, "attention"): took[len(r["contexts"])].append(r["ms"]["run-end"] + r["ms"].get("end-done", 0))
    for where, load in ((old, "check"), (old, "second"), (last, "third"), (new, "fourth")):
        if not os.path.exists(os.path.join(where, load + ".jsonl")): continue
        rows = [r for r in read(where, load) if len(r["contexts"]) in d.LOADS[load][1] and r["how"] == "graph"]
        used = [r for r in rows if not r["stopped"]]
        size, ms = [min(s for s in d.SIZES if s >= len(r["contexts"])) for r in used], np.array([r["ms"]["run-end"] + r["ms"]["end-done"] for r in used])
        given, prompt = np.array([mid(took[s]) for s in size]), np.array([r["launch_ms"] < 2 for r in used])
        print(f"## {load} serve: {len(used)} steps, {len(rows) - len(used)} left out for a stop, {sum(prompt)} launched within 2 ms, contexts to {max(max(r['contexts']) for r in used)}")
        price = {"here": [chain(r["contexts"], s) + np.dot(rest(r["contexts"], s), b) for r, s in zip(used, size)], "#6143's costs": [before(r["contexts"], s) for r, s in zip(used, size)]}
        errors = {name: (given + np.array(p) * d.LAYERS / 1e3) / ms - 1 for name, p in price.items()}
        for z in d.SIZES:
            at = [i for i, r in enumerate(used) if prompt[i] and size[i] == z and d.buckets(max(r["contexts"])) == 1024]
            if at: print(f"  1,024 partitions, graph size {z}, {len(at)} steps, priced less read, us a launch, mean and largest:", *(f"{k} {o.mean():+.1f} {max(o, key=abs):+.1f}" for k, e in errors.items() for o in [(e * ms)[at] / d.LAYERS * 1e3]))
        for name, e in errors.items():
            print(f"  {name}, all:", d.off(e), "| launched within 2 ms:", d.off(e[prompt]))
            for i in sorted(np.flatnonzero(prompt), key=lambda i: -abs(e[i]))[:3]: print(f"    {len(used[i]['contexts'])} rows, longest {max(used[i]['contexts'])}: read {ms[i]:.2f} ms,", *(f"{k} {v[i] * 100:+.1f}%" for k, v in errors.items()))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
