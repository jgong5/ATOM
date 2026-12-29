"""Device time of vLLM's KV cache write and of its controls: bench.py KERNELS.so OUT.json [--count | --units]"""
import ctypes, json, os, random, statistics, sys, tempfile, time
from collections import Counter

import torch
import vllm._custom_ops as ops
from torch.profiler import ProfilerActivity, profile

COPY, K_ONLY, V_VECTOR, SPLIT, EMPTY, SLED, V_WORD, WHERE, SOURCE, KNOWN = range(10)
WIDTHS = {"Qwen3-8B": (8, 128), "MiniCPM3-4B": (40, 96)}
BLOCK, BLOCKS, REPS = 16, 32768, 12
D = dict(device="cuda")
lib = ctypes.CDLL(sys.argv[1])
sweep = torch.zeros(1 << 28, **D)
clock = torch.zeros(8192, dtype=torch.int64, **D)
one = torch.ones(1, **D)
sled = lambda loops=1: lib.launch(SLED, ctypes.c_void_p(clock.data_ptr()), None, None, None, None, None, loops, 8, 128, 16, 0, 0, 0)


def traced(plan):
    """Runs (label, launch) pairs, each one kernel, under the profiler the serve uses; device us by label."""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _, launch in plan:
            launch()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        p.export_chrome_trace(f.name)
        kern = sorted((e["ts"], e["dur"]) for e in json.load(open(f.name))["traceEvents"] if e.get("cat") == "kernel")
    if len(kern) != len(plan):  # the profiler loses a record now and then: that reading is void, take another
        print(f"RETRY {len(kern)} records of {len(plan)} launches", flush=True)
        return traced(plan)
    out = {}
    for (label, _), (_, dur) in zip(plan, kern):
        if label:
            out.setdefault(label, []).append(dur)
    return out


def untraced(launch, n=1000):
    """Microseconds a launch, of n queued behind a long kernel, with no profiler."""
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    sled(600)
    a.record()
    for _ in range(n):
        launch()
    b.record()
    waited = not a.query()  # the whole queue was filled before the first launch started
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / n, waited


class Width:
    def __init__(self, heads, head):
        self.heads, self.head = heads, head
        src = lambda: torch.ones(65536, heads, head, dtype=torch.bfloat16, **D)
        self.k, self.v = src(), src()
        self.kc = torch.zeros(BLOCKS, heads, head // 8, BLOCK, 8, dtype=torch.bfloat16, **D)
        self.vc = torch.zeros(BLOCKS, heads, head, BLOCK, dtype=torch.bfloat16, **D)

    def write(self, slots, row=0):
        n = len(slots)
        k, v = self.k[row : row + n], self.v[row : row + n]
        return lambda: ops.reshape_and_cache(k, v, self.kc, self.vc, slots, "auto", one, one, False)

    def own(self, kind, slots, row=0, flat=False):
        """The copy; `flat` stores a token's V in consecutive places, by the same code."""
        strides = (8, 1, self.head) if flat else (8 * BLOCK, BLOCK, 1)
        p = [ctypes.c_void_p(t.data_ptr()) for t in (self.k[row:], self.v[row:], self.kc, self.vc, slots)]
        return lambda: lib.launch(kind, ctypes.c_void_p(clock.data_ptr()), *p, len(slots), self.heads, self.head, BLOCK, *strides)


def seq(n, block=1000):
    return torch.arange(block * BLOCK + 5 * (n == 1), block * BLOCK + 5 * (n == 1) + n, **D)


def patterns(n):
    """Slots of n tokens: in order, in order within blocks taken at random, and three finer scatters."""
    rng, at = random.Random(0), 1000 * BLOCK
    of = lambda s: torch.tensor(s, **D)
    blocks = rng.sample(range(BLOCKS), n // BLOCK)
    return {"in order": seq(n), "blocks at random": of([b * BLOCK + i for b in blocks for i in range(BLOCK)]),
            "same slots, shuffled": of(rng.sample(range(at, at + n), n)),
            "a block each, in order": of([(1000 + i) * BLOCK for i in range(n)]),
            "slots at random": of(rng.sample(range(BLOCKS * BLOCK), n))}


def report(out, key, times):
    for label, t in times.items():
        out[f"{key} | {label}"] = t
        print(f"{key:24s} {label:44s} median {statistics.median(t):9.3f}  min {min(t):9.3f}  max {max(t):9.3f}  n {len(t)}", flush=True)


def main():
    out = {}
    for name, shape in WIDTHS.items():
        w = Width(*shape)
        for n in (1, 32, 512, 8192):
            key, s = f"{name} {n}", seq(n)
            off, near, far = torch.full_like(s, -1), seq(n, 1000 + n // BLOCK + 1), seq(n, 20000)
            W, T, evict = w.write(s), w.own(COPY, s), [(None, lambda: sweep.fill_(1)), (None, sled)]
            hot = {"write": W, "write, every slot -1": w.write(off),
                   "source, compiled here": w.own(SOURCE, s), "source, x known": w.own(KNOWN, s),
                   "empty kernel": w.own(EMPTY, s), "copy": T, "copy, V contiguous": w.own(COPY, s, flat=True),
                   "copy, K only": w.own(K_ONLY, s), "copy, V one vector": w.own(V_VECTOR, s),
                   "copy, 64 items a group": w.own(SPLIT, s),
                   "copy, V as 4 B stores": w.own(V_WORD, s)}
            for label, f in hot.items():
                report(out, key, traced([(None, f)] * 3 + [(label, f)] * REPS))
            report(out, key, traced([(None, lambda: sled(600))] + [(None, W)] * 3 + [("write, queued", W)] * REPS))
            cold = {"all cold": [], "code hot, data cold": [w.write(far, 40000)],
                    "code hot, data cold, pages hot": [w.write(near, n)],
                    "code hot, source hot, cache cold": [w.write(far, 0)], "code cold, data hot": [T, sled],
                    "code hot, data hot": [T, W], "code out of the I-cache only": [T, W, sled]}
            for label, before in cold.items():
                report(out, key, traced((evict + [(None, f) for f in before] + [(label, W)]) * REPS))
            idle = lambda: (torch.cuda.synchronize(), time.sleep(0.01), W())
            report(out, key, traced([(None, W)] * 3 + [("hot, after 10 ms idle", idle)] * REPS))
            for label, f in hot.items():
                us = [untraced(f, 1000 if n <= 32 else 40) for _ in range(5)]
                report(out, key, {f"untraced, {label}{'' if all(q for _, q in us) else ' (NOT QUEUED)'}": [t for t, _ in us]})
            if n >= 512:
                for label, slots in patterns(n).items():
                    report(out, key, traced([(None, w.write(slots))] * 3 + [("slots " + label, w.write(slots))] * REPS))
        del w, W, T, hot, cold, f
        torch.cuda.empty_cache()
    sled()
    torch.cuda.synchronize()
    c, r = clock[:2].tolist()
    print(f"core clock {100 * c / r:.0f} MHz")
    json.dump(out, open(sys.argv[2], "w"))


def count():
    """One launch each, for rocprofv3's counters: an order the reader of the counters knows."""
    for name, shape in WIDTHS.items():
        w = Width(*shape)
        for n in (1, 512, 8192):
            s = seq(n)
            for f in (w.write(s), w.own(COPY, s), w.own(COPY, s, flat=True), w.own(K_ONLY, s), w.own(V_VECTOR, s), w.own(V_WORD, s)):
                f()
                torch.cuda.synchronize()


def units():
    """Periods with no profiler in a process whose compute units the environment limits, and where the tokens ran."""
    for name, shape in WIDTHS.items():
        w = Width(*shape)
        for n in (1, 4, 20, 80, 8192):
            s, key = seq(n), f"units {os.environ.get('HSA_CU_MASK')} {name} {n}"
            w.own(WHERE, s)()
            on = Counter(clock[:n].tolist())
            engines = Counter((u // 256, u // 32 % 8) for u in on)
            print(f"{key} ran on {len(on)} units of {len({u // 256 for u in on})} dies, {len(engines)} shader engines of up to "
                  f"{max(engines.values())} units, at most {max(on.values())} tokens a unit")
            for label, f in {"write": w.write(s), "write, every slot -1": w.write(torch.full_like(s, -1)), "copy": w.own(COPY, s),
                             "copy, V contiguous": w.own(COPY, s, flat=True), "copy, K only": w.own(K_ONLY, s)}.items():
                report({}, key, {label: [untraced(f, 1000 if n < 100 else 20)[0] for _ in range(3)]})


units() if "--units" in sys.argv else count() if "--count" in sys.argv else main()
