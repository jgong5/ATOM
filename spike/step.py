# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6016: step.py {map|alone|mix|grid|step} OUT [MODEL], in the vLLM v0.35.0 ROCm image, one card.

map: the shader engines and compute units that run one request's groups in a (requests, heads, tiles) launch.
alone: vLLM's prompt attention kernel, and the model's matrix products, each timed alone.
mix: the steps #5984 recorded as the sum of their operators timed alone.
grid: the attention kernel alone over prompt lengths, cached lengths and requests in the launch, then over random launches.
step: one in-process engine's steps by kernel. "swapped" is vLLM's kernel with its launch axes reversed.
"""
import collections, ctypes, importlib.util, json, os, random, statistics, sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

MODE, OUT = sys.argv[1:3]
HEADS, BLOCK, LAYERS = 32, 128, 36
WHERE = r"""
extern "C" __global__ void where(unsigned* out, unsigned busy, long ticks) {
  unsigned xcc, id;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(id));
  if (blockIdx.x != busy) return;
  if (threadIdx.x == 0) out[blockIdx.y + gridDim.y * blockIdx.z] = 1 << 16 | (xcc & 15) << 12 | (id >> 8 & 255);  // SE_ID, SH_ID, CU_ID
  long t = clock(); while (clock() - t < ticks * (blockIdx.z + 1)) {}  // tile m reads m + 1 key tiles
}"""


def engines():
    """{requests: the (die, shader engine, compute unit) of each group of the last request, by tile then head} of a launch shaped like vLLM's."""
    rtc, hip = ctypes.CDLL("libhiprtc.so.7"), ctypes.CDLL("libamdhip64.so.7")
    def ok(rc): assert rc == 0, rc
    torch.zeros(1, device="cuda")
    prog, size, mod, fn = (ctypes.c_void_p() for _ in range(4))
    ok(rtc.hiprtcCreateProgram(ctypes.byref(prog), WHERE.encode(), b"w", 0, None, None))
    arch = b"--offload-arch=" + torch.cuda.get_device_properties(0).gcnArchName.split(":")[0].encode()
    ok(rtc.hiprtcCompileProgram(prog, 1, (ctypes.c_char_p * 1)(arch)))
    ok(rtc.hiprtcGetCodeSize(prog, ctypes.byref(size)))
    code = ctypes.create_string_buffer(size.value)
    ok(rtc.hiprtcGetCode(prog, code))
    ok(hip.hipModuleLoadData(ctypes.byref(mod), code))
    ok(hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"where"))
    found, tiles = {}, -(-9000 // BLOCK)
    for n in range(1, 17):
        out = torch.zeros(tiles * HEADS, device="cuda", dtype=torch.int32)
        args = [ctypes.c_void_p(out.data_ptr()), ctypes.c_uint(n - 1), ctypes.c_long(300)]
        ptrs = (ctypes.c_void_p * 3)(*(ctypes.addressof(a) for a in args))
        ok(hip.hipModuleLaunchKernel(fn, n, HEADS, tiles, BLOCK, 1, 1, 0, None, ptrs, None))
        ok(hip.hipDeviceSynchronize())
        found[n] = out.tolist()
    return found


def load():
    """[requests, engines that run one request's groups, the most key tiles a compute unit gets over its engine's mean]."""
    rows = []
    for n, at in engines().items():
        assert all(at), "a group did not run"
        work = collections.defaultdict(collections.Counter)
        for i, e in enumerate(at): work[e >> 5 & 0x7FF][e & 31] += i // HEADS + 1
        assert all(len(w) == 5 for w in work.values()), "not five compute units an engine"
        rows.append([n, len(work), max(5 * max(w.values()) / sum(w.values()) for w in work.values())])
    return rows


def swapped():
    """vLLM's prefix_prefill with program ids 0 and 2, and the grid, exchanged; nothing else."""
    from vllm.v1.attention.ops import prefix_prefill as p
    s = open(p.__file__).read()
    for a, b in (("cur_batch = tl.program_id(0)", "cur_batch = tl.program_id(2)"),
                 ("start_m = tl.program_id(2)", "start_m = tl.program_id(0)"),
                 ('(batch, head, triton.cdiv(max_input_len, META["BLOCK_M"]))', '(triton.cdiv(max_input_len, META["BLOCK_M"]), head, batch)')):
        assert a in s, a
        s = s.replace(a, b)
    path = OUT + ".swapped.py"
    open(path, "w").write(s)
    spec = importlib.util.spec_from_file_location("swapped", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return p.context_attention_fwd, m.context_attention_fwd


def timed(calls, rounds=3):
    """{key: median ms} of each call alone, in random orders after one untimed pass."""
    ms, keys = collections.defaultdict(list), list(calls)
    for r in range(rounds + 1):
        random.Random(r).shuffle(keys)
        for k in keys:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record(); calls[k](); b.record(); b.synchronize()
            if r: ms[k].append(a.elapsed_time(b))
    return {k: statistics.median(v) for k, v in ms.items()}


def kernels(p):
    """The profile's kernels in launch order."""
    p.export_chrome_trace(OUT + ".trace")
    return sorted((k for k in json.load(open(OUT + ".trace"))["traceEvents"] if k.get("cat") == "kernel"), key=lambda k: k["ts"])


def operators(rows=16400):
    """att(fwd, requests): one launch over requests, a query length each or (query, context); and the four products' calls by row count."""
    bf, i32 = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32)
    qkv, o, one = torch.randn(rows, 6144, **bf), torch.empty(rows, HEADS, BLOCK, **bf), torch.ones(1, device="cuda")
    kc, vc = torch.zeros(9000, 8, 16, 16, 8, **bf), torch.zeros(9000, 8, 128, 16, **bf)
    def att(fwd, requests):
        both = [r if isinstance(r, tuple) else (r, 0) for r in requests]
        lens, n = [q for q, _ in both], sum(q for q, _ in both)
        start, seq = torch.tensor([0, *lens], **i32).cumsum(0).int(), torch.tensor([sum(r) for r in both], **i32)
        table = (torch.arange(563, **i32)[None] + 563 * (torch.arange(len(lens), **i32)[:, None] % 15)).contiguous()
        q, k, v = qkv[:n].split([4096, 1024, 1024], dim=1)
        return lambda: fwd(q.view(n, 32, 128), k.view(n, 8, 128), v.view(n, 8, 128), o[:n], "auto", kc, vc, table, start, seq, 9000, max(lens), one, one, skip_decode=True)
    x = {4096: torch.randn(rows, 4096, **bf), 12288: torch.randn(rows, 12288, **bf)}
    w = {"qkv": torch.randn(6144, 4096, **bf), "o": torch.randn(4096, 4096, **bf), "gate_up": torch.randn(24576, 4096, **bf), "down": torch.randn(4096, 12288, **bf)}
    return att, {name: lambda n, m=m: F.linear(x[m.shape[1]][:n], m) for name, m in w.items()}, one


# TP1 steps of #5984's records as (median ms, requests, prompts in the scheduler's order after the decode rows, each a length or (query, context)).
# Two are left out: KFD stopped the queues for 1806 of 4524 ms (30 requests) and 1584 of 3636 ms (34 requests).
RECORDED = [(233, 1, [2000]), (1604, 1, [(7000, 2000)]), (317, 3, [700, 2000]), (2730, 4, [9000]), (1330, 5, [9000]), (1330, 7, [9000]), (265, 7, [2000, 130]), (4689, 8, [9000]),
            (2279, 13, [9000, 5000, 2000, 130]), (1360, 17, [5000, 2000, 17]), (1696, 21, [700, 130, 130, 9000]), (2495, 25, [130, 9000, 17, 7216]), (2307, 26, [(1784, 7216), 5000]),
            (1306, 28, [17, 5000]), (2509, 30, [9000, 2000]), (936, 30, [5000, 700]), (1833, 34, [700, 5000, 2000, 5000]), (711, 34, [(2044, 2956), 17]), (87, 37, [700]),
            (2493, 37, [9000, 7349]), (2702, 39, [(1651, 7349), 17, 9000]), (129, 40, [700]), (87, 41, [700]), (466, 42, [2000, 2000]), (3407, 42, [(1651, 7349), 17, 9000, 2000, 2000]), (108, 44, [17, 700]), (171, 47, [700, 700, 130])]


def mix():
    """["steps", recorded ms, requests, prompts, attention ms, products ms], both 36 layers.
    vLLM's runner sorts a batch, one-token rows first, then by query length (`sort_batch_req_ids`): "steps" are in that order."""
    (att, product, _), (ours, _), cases = operators(), swapped(), {}
    for ms, n, p in RECORDED:
        cases["scheduler order", ms, n, str(p)] = [1] * (n - len(p)) + p
        cases["steps", ms, n, str(p)] = [1] * (n - len(p)) + sorted(p, key=lambda q: q[0] if isinstance(q, tuple) else q)
    rows = {k: sum(q[0] if isinstance(q, tuple) else q for q in c) for k, c in cases.items()}
    ms = timed({k: att(ours, c) for k, c in cases.items()} | {(n, w): lambda f=f, n=n: f(n) for n in {*rows.values()} for w, f in product.items()})
    return [[*k, LAYERS * ms[k], LAYERS * sum(ms[rows[k], w] for w in product)] for k in cases]


def grid():
    """["grid" or "random", launch as [(query, context)] with one-token rows first, ms]."""
    (att, _, _), (ours, _), r, cases = operators(), swapped(), random.Random(6016), []
    for ones in (0, 1, 3, 7, 15, 2, 4, 5, 10):  # request counts that divide 16, then others
        for q in (1, 2, 4, 8, 16, 28, 40, 55, 70):
            for c in (0, 4, 8, 16, 28, 40, 55, 69):
                if q + c <= 70: cases.append(("grid", [(1, 0)] * ones + [(BLOCK * q, BLOCK * c)]))
        for other in (16, 40, 70):  # a cached prompt beside a longer one
            for c in (0, 16, 28, 54): cases.append(("grid", [(1, 0)] * ones + [(BLOCK * 13, BLOCK * c), (BLOCK * other, 0)]))
    for _ in range(80):
        p = [(q, r.choice((0, 0, 700, 2000, 5000, 9000 - q))) for q in (r.randint(130, 8999) for _ in range(r.randint(1, 5)))]
        while sum(q for q, _ in p) > 16000: p.pop()
        cases.append(("random", [(1, 0)] * r.randint(0, 40) + sorted((q, min(c, 9000 - q)) for q, c in p)))
    return [[*cases[i], ms] for i, ms in timed({i: att(ours, c) for i, (_, c) in enumerate(cases)}).items()]


def alone():
    (att, product, one), (ours, turned) = operators(), swapped()
    calls = {}
    for name, f in (("vllm", ours), ("swapped", turned)):
        for d in range(16): calls[name, "decode rows", d] = att(f, [1] * d + [9000])
        for d in range(16): calls[name, "9007 rows", d] = att(f, [1] * d + [9007 - d])
        for n in range(8937, 9001): calls[name, "query rows, 8 requests", n] = att(f, [1] * 7 + [n])
        for n in range(640, 704): calls[name, "query rows, 8 requests", n] = att(f, [1] * 7 + [n])
    for name, f in product.items():
        for n in (*range(8976, 9040), *range(672, 736)): calls["product", name, n] = lambda f=f, n=n: f(n)
        for n in range(128, 16385, 128): calls["product sweep", name, n] = lambda f=f, n=n: f(n)
    rows = [[*k, v] for k, v in timed(calls).items()]
    for name in product:
        sweep, names = [k for k in calls if k[:2] == ("product sweep", name)], []
        while len(names) != len(sweep) or not all(names):  # the profiler drops a record now and then
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for k in sweep: calls[k](); one.add_(0)  # one or two kernels a product, then a marker
                torch.cuda.synchronize()
            names = [n.split() for n in " ".join(e["name"] if e["name"].startswith("Cijk") else "|" for e in kernels(p)).split("|")[:-1]]
        rows += [["kernels of", *k, n] for k, n in zip(sweep, names)]
    return rows


def step():
    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.v1.attention.ops import chunked_prefill_paged_decode as paged
    e = LLMEngine.from_engine_args(EngineArgs(model=sys.argv[3], enforce_eager=True, async_scheduling=False, max_num_batched_tokens=16384))
    fwds, ids, found = dict(zip(("vllm", "swapped"), swapped())), iter(range(10**6)), []
    def add(length):
        i = next(ids)
        e.add_request(str(i), {"prompt_token_ids": [1000 + 37 * i + j % 5000 for j in range(length)]}, SamplingParams(max_tokens=400, ignore_eos=True, temperature=0))
        return str(i)
    cases = [(f, p, d) for f in fwds for p, ds in (([9000], range(3, 9)), ([9001], [6]), ([8999], [7]), ([700], (36, 39)), ([2000, 7000], (5, 6, 7)), ([5000, 9000, 2000], [27]),
                                                    ([700, 5000, 2000, 5000], [30]), ([5000, 700, 700, 5000, 2000, 2956], [28])) for d in ds]
    for r in range(3):
        random.Random(r).shuffle(cases)
        for f, prompts, decodes in cases:
            paged.context_attention_fwd = fwds[f]
            live = [add(17) for _ in range(decodes)]
            for _ in range(3): e.step()
            live += [add(p) for p in prompts]
            both = []
            for _ in ("the prompt's step", "the next, decode only"):
                with profile(activities=[ProfilerActivity.CUDA]) as p:
                    e.step(); torch.cuda.synchronize()
                ms = collections.Counter()
                for k in kernels(p): ms["products" if k["name"].startswith("Cijk") else k["name"].split(".")[0][:60]] += k["dur"] / 1e3
                both.append(dict(ms))
            e.abort_request(live)
            for _ in range(3): e.step()
            if r: found.append([f, prompts, decodes, *both])  # round 0 compiles and loads
    return found


got = {"map": load, "alone": alone, "mix": mix, "grid": grid, "step": step}[MODE]()
with open(OUT, "w") as f:
    for row in got: f.write(json.dumps(row) + "\n")
