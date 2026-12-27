# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6143: what an SGLang decode step takes on one MI308X: its products, its attention kernel, and the terms that state it.
decode.py alone OUT.jsonl times both kernels in 36 layers with no server; serve OUT.jsonl MODEL LOAD starts the server with this file as its plugin and sends a load; `show DIR` prints the tables, on a CPU. KFD_GPU is the card's KFD id."""
import glob, heapq, itertools, json, os, random, signal, statistics, subprocess, sys, time, urllib.request

SHAPES = dict(qkv_proj=(6144, 4096), o_proj=(4096, 4096), gate_up_proj=(24576, 4096), down_proj=(4096, 12288))  # Qwen3-8B's (out, in), beside its 151936-token head
LAYERS, ENGINES, UNITS, DIES, KV_HEADS, PARTITION = 36, 16, 5, 4, 8, 256  # the card's 16 shader engines hold 5 compute units each, on 4 dies
SIZES = [1, 2, 4, *range(8, 17, 4), *range(24, 257, 8), *range(272, 513, 16)]  # the graphs the serve captured


def evicted():
    files = glob.glob(f"/sys/class/kfd/kfd/proc/*/stats_{os.environ['KFD_GPU']}/evicted_ms")
    assert files, "no evicted_ms to read"
    return sum(int(open(f).read()) for f in files)


def event():
    import torch
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def long_kernel(ms, state={}):
    """Queue products that keep the card busy for at least `ms`, so that what follows is launched before it runs."""
    import torch
    if not state:
        x = torch.ones(8192, 8192, device="cuda", dtype=torch.bfloat16)
        state["x"], state["y"] = x, torch.empty_like(x)
        for _ in range(4): a = event(); torch.mm(x, x, out=state["y"]); b = event()
        b.synchronize()
        state["ms"] = a.elapsed_time(b)
    for _ in range(int(ms / state["ms"]) + 1): torch.mm(state["x"], state["x"], out=state["y"])


# --- the kernels with no server

def buckets(longest): return 16 if longest <= 4096 else 128 if longest <= 32768 else 1024  # partitions launched: _build_decode_partition_buckets at 262144 tokens


def long_at(places, rows, longest=30000, rest=1000): return [longest if i in places else rest for i in range(rows)]


# {what alone changes: [(contexts in batch order, changes)]}; partitions follow the longest context unless given, and pages lie in order unless in shuffled runs of `run`
CASES = {"rows": [([1000] * n, {}) for n in (1, 2, 4, 8, 12, 16, 24, 32, 40, 64)],
         "padding rows": [([1000] * n + [1] * (16 - n), {}) for n in (1, 4, 8, 12, 13)] + [([1000] * 8 + [1] * (n - 8), {}) for n in (8, 12, 16, 24, 32, 40)],
         "context": [([c] * n, {}) for n in (1, 8, 32) for c in (1, 256, 257, 1000, 2000, 4096, 8000, 16000, 32768, 50000, 75000)],
         "part-filled partition": [([c] * n, {}) for n in (1, 8, 16, 32) for c in (768, 769, 832, 896, 1024, 1025, 1280)],
         "partitions": [([c] * n, dict(parts=p)) for n in (1, 8, 16, 32) for c, ps in ((1000, (16, 128, 1024)), (4096, (16, 128)), (32768, (128, 1024))) for p in ps],
         "one long row": [(long_at([0], n, rest=1), {}) for n in (1, 2, 4, 8, 12, 16, 24, 32, 40)],
         "place of the second": [(long_at([0, k], n), {}) for n, ks in ((8, (1, 2, 4)), (16, (1, 4, 8)), (24, (1, 4, 8, 16)), (32, (1, 4, 8, 15, 16, 17, 24))) for k in ks],
         "turn on a die": [([2 * k * PARTITION] + [k * PARTITION if i in at else 1 for i in range(1, 32)], {}) for k in (8, 16, 32, 64, 117) for at in ((), (1, 17), (4, 20))]
                          + [([128 * PARTITION] + [64 * PARTITION if i in (j, j + 16) else 1 for i in range(1, 32)], {}) for j in (2, 3, 5, 8, 12)],
         "sum": [([30000] + [c] * 7 + [1] * 8, {}) for c in (1, 1000, 4000, 8000, 16000, 30000)] + [([30000] + [c] * 23, {}) for c in (1, 4000, 16000)],
         "page order": [(c, dict(run=r)) for c in ([1000] * 16, [30000] * 8, long_at([0], 16, rest=1)) for r in (0, 256, 16, 1)],
         "eager": [([c] * n, {}) for n, c in ((512, 200), (520, 200), (520, 1000))]}


def alone(out, passes=9):
    """Each case is a step's 36 layers of products with the attention kernel in each, queued behind a long kernel, launched eagerly or replayed as a graph. The layers' weights
    are their own, so the keys a launch reads are no longer in the card's cache, as in a step. A pass takes every case once in its own order; one with a KFD stop is taken again."""
    import torch
    from aiter import paged_attention_ragged
    from aiter.tuned_gemm import tgemm
    bf, i32, pool, most = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32), 2500000, 520
    weights, head = [{k: torch.randn(s, **bf) for k, s in SHAPES.items()} for _ in range(LAYERS)], torch.randn(151936, 4096, **bf)
    k, v, q, o = torch.randn(pool, 1, 8, 128, **bf), torch.randn(pool, 1, 8, 128, **bf), torch.randn(most, 32, 128, **bf), torch.empty(most, 32, 128, **bf)
    work, last, one = torch.empty(most * 32 * 128 * 264, device="cuda", dtype=torch.uint8), torch.ones(most, **i32), torch.ones(1, device="cuda")
    x, wide = torch.randn(most, 4096, **bf), torch.randn(most, 12288, **bf)
    def layers(n, attention=lambda: None):
        def go():
            for w in weights:
                tgemm.mm(x[:n], w["qkv_proj"], None, otype=x.dtype); attention()
                for name, a in (("o_proj", x), ("gate_up_proj", x), ("down_proj", wide)): tgemm.mm(a[:n], w[name], None, otype=x.dtype)
            torch.matmul(x[:n], head.T)
        return go
    def attention(ctx, parts=None, run=0):
        n, total = len(ctx), sum(ctx)
        pages = (torch.randperm(pool // run, **i32)[:, None] * run + torch.arange(run, **i32)).view(-1)[:total].int().clone() if run else torch.arange(total, **i32)
        ptr = torch.tensor([0, *ctx], **i32).cumsum(0).int()
        return lambda: paged_attention_ragged(o[:n], work, q[:n], k, v, 128 ** -0.5, ptr, pages, last, 1, parts or buckets(max(ctx)), None, "auto", "NHD", 0.0, one, one, None, PARTITION)
    def replayed(go):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): go()
        return lambda go=go: g.replay()  # holds `go`, whose page tables the graph reads
    def timed(calls, hold=80):
        ms, keys, dropped = {key: [] for key in calls}, list(calls), 0
        for key in keys: calls[key]()
        while len(ms[keys[0]]) < passes:
            random.Random(len(ms[keys[0]])).shuffle(keys)
            torch.cuda.synchronize()
            before, took, early = evicted(), {}, False
            for i in range(0, len(keys), 4):
                long_kernel(hold)
                held, ev = event(), []
                for key in keys[i:i + 4]: a = event(); calls[key](); ev.append((key, a, event()))
                early |= held.query()
                ev[-1][2].synchronize()
                took.update({key: a.elapsed_time(b) for key, a, b in ev})
            if early or evicted() != before: dropped += 1; hold *= 1 + early; continue
            for key, t in took.items(): ms[key].append(t)
        print("passes taken again:", dropped)
        return ms
    cases = [(kind, c, change) for kind, l in CASES.items() for c, change in l]
    calls = {("products", n): layers(n) for n in SIZES[:20] + [496, 512, 520]} | {i: layers(len(c), attention(c, **change)) for i, (_, c, change) in enumerate(cases)}
    for n in (1, 16, 32, 40):
        for c in (None, [1000] * n, long_at([0], n, rest=1)): go = layers(n, attention(c) if c else lambda: None); go(); calls["graph", n, c and max(c)] = replayed(go)
    with open(out, "w") as f:
        for key, ms in timed(calls).items(): f.write(json.dumps([*cases[key], ms] if isinstance(key, int) else [key, ms]) + "\n")


# --- inside the server

TREATMENTS = [("graph", 0, ""), ("graph", 1, ""), ("eager", 0, ""), ("eager", 1, ""), ("eager", 1, "attention"), ("eager", 1, "attention and products")]  # how it runs, behind a long kernel or not, what is left out


class Step: row, seen, blank = None, {}, {}


def write():
    row, Step.row = Step.row, None
    if row is None: return
    ev = row.pop("ev")
    ev["done"].synchronize()
    row["ms"] = {f"{a}-{b}": ev[a].elapsed_time(ev[b]) for a, b in itertools.pairwise(k for k in ("start", "ready", "run", "end", "done") if k in ev)}
    row["stopped"] = evicted() - row.pop("evicted")
    with open(os.environ["SPIKE_OUT"], "a") as f: f.write(json.dumps(row) + "\n")


def forward(fn, self, batch, *args, **kwargs):
    write()
    if not batch.forward_mode.is_decode(): return fn(self, batch, *args, **kwargs)
    import torch
    from sglang.srt.layers.attention import aiter_backend
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    ctx = batch.seq_lens_cpu.tolist()
    n = Step.seen[len(ctx), max(ctx) > 4096] = Step.seen.get((len(ctx), max(ctx) > 4096), -1) + 1
    how, hold, without = TREATMENTS[n % len(TREATMENTS)] if os.environ["SPIKE_LOAD"] == "controls" else TREATMENTS[0]
    if hold: long_kernel(1)
    Step.row = row = dict(contexts=ctx, how=how, hold=hold, without=without, turn=n // len(TREATMENTS), evicted=evicted(), ev={})
    keep = aiter_backend.paged_attention_ragged, UnquantizedLinearMethod.apply, torch.matmul
    def blank(rows, wide):
        if (rows, wide) not in Step.blank: Step.blank[rows, wide] = torch.zeros(rows, wide, device="cuda", dtype=torch.bfloat16)
        return Step.blank[rows, wide]
    if without: aiter_backend.paged_attention_ragged = lambda *a, **k: None
    if "products" in without:
        UnquantizedLinearMethod.apply = lambda self, layer, x, bias=None: blank(x.shape[0], layer.weight.shape[0])
        torch.matmul = lambda a, b, **k: blank(a.shape[0], b.shape[1]) if b.shape[-1] == 151936 else keep[2](a, b, **k)
    row["ev"]["start"], t = event(), time.perf_counter()
    try: out = fn(self, batch, *args, **kwargs)
    finally: aiter_backend.paged_attention_ragged, UnquantizedLinearMethod.apply, torch.matmul = keep
    row["launch_ms"], row["trailed"] = (time.perf_counter() - t) * 1e3, row["ev"]["run" if hold else "start"].query()  # had it begun before its launch ended
    row["ev"]["end"] = event()
    return out


def prepared(fn, self, batch, *args, **kwargs):
    """After the attention's metadata: the replay's load_batch, or an eager step's init_forward_metadata."""
    out = fn(self, batch, *args, **kwargs)
    if Step.row and "ready" not in Step.row["ev"] and batch.forward_mode.is_decode():
        Step.row["ev"]["ready"] = event()
        if Step.row["hold"]: long_kernel(120)
        Step.row["ev"]["run"] = event()
    return out


def can_run_graph(fn, self, batch): return (Step.row is None or Step.row["how"] == "graph") and fn(self, batch)


def run_batch(fn, self, batch, *args, **kwargs):
    import torch
    out = fn(self, batch, *args, **kwargs)
    if Step.row and batch.forward_mode.is_decode():
        with torch.cuda.stream(self.forward_stream): Step.row["ev"]["done"] = event()
    return out


def plugin():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    graph = "model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner."
    for name, hook in {"managers.scheduler.Scheduler.run_batch": run_batch, "model_executor.model_runner.ModelRunner.forward": forward, graph + "load_batch": prepared,
                       graph + "can_run_graph": can_run_graph, "layers.attention.aiter_backend.AiterAttnBackend.init_forward_metadata": prepared}.items():
        HookRegistry.register("sglang.srt." + name, hook, hook_type=HookType.AROUND)


CAPS = [74900] * 5 + [40000] * 6 + [10000] * 23  # the cached prompts whose prefixes a call reads; the pool holds 914,493 tokens
LOADS = dict(fit=(61431, [*range(1, 17), 20, 24, 28, *range(31, 35)]), check=(61432, [*range(1, 17), *range(31, 35)]), second=(61433, [*range(1, 17), *range(31, 35)]))  # seed, row counts; posted on #6143 before a fit


def drawn(load):
    """The calls of a load, each a list of (cached prompt, context): 9 a row count, the prompts drawn at random and so the place of the long ones; the lengths, by turns, uniform, log-uniform, or all at most 2,000 tokens."""
    if load == "controls": return [[(i % len(CAPS), c) for i, c in enumerate(l)] for l in [[1000] * n for n in (1, 2, 4, 8, 12, 16, 24, 32, 40)] + [[30000] + [1000] * 15] + [[200] * n for n in (512, 520)]]
    seed, rows = LOADS[load]
    r, calls = random.Random(seed), []
    for i, n in itertools.product(range(9), rows):
        slots = r.sample(range(len(CAPS)), n)
        calls.append([(s, int(50 * (CAPS[s] / 50) ** r.random()) if i % 3 == 1 else r.randint(50, 2000 if i % 3 else CAPS[s])) for s in slots])
    r.shuffle(calls)
    return calls


def serve(out, model, load):
    here, meta = os.path.dirname(os.path.abspath(__file__)), out + ".meta"
    os.makedirs(f"{meta}/spike_decode-0.dist-info", exist_ok=True)
    for name, text in (("METADATA", "Metadata-Version: 2.1\nName: spike-decode\nVersion: 0\n"), ("entry_points.txt", "[sglang.srt.plugins]\nspike_decode = decode:plugin\n")):
        with open(f"{meta}/spike_decode-0.dist-info/{name}", "w") as f: f.write(text)
    env = dict(os.environ, PYTHONPATH=f"{meta}:{here}", SPIKE_OUT=out, SPIKE_LOAD=load, SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1")
    url, r = "http://127.0.0.1:30243", random.Random(6143)
    def post(ids, tokens):
        body = dict(input_ids=ids, sampling_params=dict(max_new_tokens=tokens, temperature=0, ignore_eos=True))
        with urllib.request.urlopen(urllib.request.Request(url + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as f: f.read()
    with open(out + ".server.log", "w") as log:
        p = subprocess.Popen([sys.executable, "-m", "sglang.launch_server", "--model-path", model, "--host", "127.0.0.1", "--port", "30243", "--skip-server-warmup", "--context-length", "262144"], env=env, stdout=log, stderr=log, start_new_session=True)
    try:
        while True:
            assert p.poll() is None, "the server ended"
            try: urllib.request.urlopen(url + "/v1/models", timeout=5).close(); break
            except OSError: time.sleep(2)
        prompts = [[r.randrange(1000, 100000) for _ in range(n)] for n in CAPS]
        for ids in prompts: post([ids], 1)
        for call in drawn(load): post([prompts[s][:n] for s, n in call], 61 if load == "controls" else 17)
        post([[5, 6]], 3)
    finally:
        os.killpg(p.pid, signal.SIGTERM); p.wait(60)


# --- the tables, on a CPU

TERMS = ["launch", "launched group, an engine", "started partition, last chain", "token, last chain", "token, any"]


def columns(ctx, size, parts=None, dies=DIES, units=UNITS, start=PARTITION):
    """The five terms of one launch. The grid is (rows, partitions, 8 heads), rows fastest, and its groups go to the 16 shader engines in turn, so row r's partition p of head h
    is on engine e = (r + size * p + size * partitions * h) mod 16, on die e mod 4. A die starts its groups in that order, one a compute unit: a group whose engine is full holds
    back every later one of its die. A chain is groups each of which starts when the one before it ends; the last chain is the one that ends last when a group lasts `start` tokens
    more than it reads, an assumed number that only picks the chain. Each group and token along it counts once. dies=16, units=1 leaves the engines apart: the busiest one's totals, a group there costing a fifth of a unit's."""
    parts, last, end = parts or buckets(max(ctx)), [(0, 0, 0)] * dies, (0, 0, 0)
    work = sorted((p, r, min(PARTITION, c - PARTITION * p)) for r, c in enumerate(ctx + [1] * (size - len(ctx))) for p in range(-(-c // PARTITION)))
    free = [[(0, 0, 0)] * units for _ in range(ENGINES)]
    for h in range(KV_HEADS):
        for p, r, tokens in work:
            e = (r + size * p + size * parts * h) % ENGINES
            at = last[e % dies] = max(last[e % dies], free[e][0])
            done = at[0] + start + tokens, at[1] + 1, at[2] + tokens
            heapq.heapreplace(free[e], done)
            end = max(end, done)
    return [1, size * parts * KV_HEADS / ENGINES, *end[1:], sum(ctx) + size - len(ctx)]


def fitted(X, us, whole):
    """Least squares on the error as a share of `whole`, and each column's variance inflation factor, 1/(1-R2) of it on the others, as given and as weighted."""
    import numpy as np
    def vif(A, i):
        others = np.column_stack([np.ones(len(A)), np.delete(A, i, 1)])
        rest = A[:, i] - others @ np.linalg.lstsq(others, A[:, i], rcond=None)[0]
        return ((A[:, i] - A[:, i].mean()) ** 2).sum() / (rest ** 2).sum()
    W = X / whole[:, None]
    return np.linalg.lstsq(W, us / whole, rcond=None)[0], [vif(X[:, 1:], i - 1) if i else 0 for i in range(len(TERMS))], [vif(W, i) for i in range(len(TERMS))]


def off(e):
    import numpy as np
    e = np.asarray(e) * 100
    return f"mean {e.mean():+5.1f}%, p50 {np.percentile(abs(e), 50):4.1f}, p90 {np.percentile(abs(e), 90):4.1f}, largest {e[abs(e).argmax()]:+5.1f}"


def show(where):
    import numpy as np
    read = lambda name: [json.loads(l) for l in open(os.path.join(where, name + ".jsonl"))]
    mid, records = statistics.median, read("alone")
    products = {r[0][1]: mid(r[1]) for r in records if r[0][0] == "products"}
    print("## The 36 layers' products and the head, ms by rows:", *(f"{n}: {v:.2f}" for n, v in products.items()))
    print("## As a graph, ms by (rows, longest):", *(f"{r[0][1:]}: {mid(r[1]):.2f}" for r in records if r[0][0] == "graph"))
    print("## One attention launch among those layers\n| changed | rows | contexts, first to last | | us |\n|---|---|---|---|---|")
    cases, us, vector = [r for r in records if len(r) == 4], [], {}
    for kind, c, change, ms in cases:
        us.append((mid(ms) - products[len(c)]) / LAYERS * 1e3)
        print(f"| {kind} | {len(c)} | {', '.join(f'{len(list(g))} x {v}' for v, g in itertools.groupby(c))} | {change or ''} | {us[-1]:.1f} |")
    forms, tried = {"engines apart": dict(dies=ENGINES, units=1), "in order on a die": {}}, {f"in order, a start picked as {s} tokens": dict(start=s) for s in (0, 128, 512, 1024)}
    keep = [i for i, r in enumerate(cases) if r[0] not in ("page order", "eager")]
    eager, us = [(r, u) for r, u in zip(cases, us) if r[0] == "eager"], np.array(us)[keep]
    for form, k in (forms | tried).items():
        X = np.array([columns(cases[i][1], len(cases[i][1]), cases[i][2].get("parts"), **k) for i in keep], float)
        vector[form, "alone"] = fitted(X, us, us)
        e = X @ vector[form, "alone"][0] / us - 1
        print(f"## The kernel alone, of a launch, {form}:", off(e), "| at 100 us or more:", off(e[us >= 100]))
        if form in tried: continue
        print("   the turn-on-a-die cases, read and priced us:", *(f"{u:.0f}/{v:.0f}" for i, u, v in zip(keep, us, X @ vector[form, "alone"][0]) if cases[i][0] == "turn on a die"))
        print("   the eager cases, read and priced us:", *(f"{len(r[1])} x {r[1][0]}: {u:.0f}/{columns(r[1], len(r[1]), **k) @ vector[form, 'alone'][0]:.0f}" for r, u in eager))
    part = {(len(cases[i][1]), cases[i][1][0]): u for i, u in zip(keep, us) if cases[i][0] == "part-filled partition"}
    print("## A start in tokens, from one token more and then 255 more:", *(f"{n} rows at {c}: {(part[n, c + 1] - part[n, c]) / (part[n, d] - part[n, c + 1]) * (d - c - 1) - 1:.0f}" for n in (16, 32) for c, d in ((768, 1024), (1024, 1280))))
    print("## Controls: device ms from the replay or the eager body to the sampled token\n| rows, longest |", " | ".join(f"{h}{', held' * d}{w and ', no ' + w}" for h, d, w in TREATMENTS), "|\n" + "|---" * 7 + "|")
    took, given, stopped = {}, {}, 0
    for r in read("controls"):
        if r["stopped"]: stopped += 1; continue
        took.setdefault((len(r["contexts"]), max(r["contexts"]) > 4096), {}).setdefault((r["how"], r["hold"], r["without"]), []).append(r["ms"]["run-end"] + r["ms"].get("end-done", 0))
    for (n, long), t in took.items():
        if (len(t)) == len(TREATMENTS):
            print(f"| {n}, {'30,000' if long else 'short'} |", " | ".join(f"{mid(t[k]):.2f}" for k in TREATMENTS), "|")
            if not long: given[n] = mid(t[TREATMENTS[4]])
    print("steps left out for a stop:", stopped)
    data, prompt = {}, {}  # prompt: the launch took under 2 ms
    for load in ("fit", "check", "second"):
        rows = [r for r in read(load) if len(r["contexts"]) in LOADS[load][1] and r["how"] == "graph"]
        used = [r for r in rows if not r["stopped"]]
        size = np.array([min(s for s in SIZES if s >= len(r["contexts"])) for r in used])
        ms = np.array([r["ms"]["run-end"] + r["ms"]["end-done"] for r in used])
        data[load] = size, ms, {form: np.array([columns(r["contexts"], int(s), **k) for r, s in zip(used, size)], float) for form, k in (forms | tried).items()}, np.array([given[s] for s in size])
        print(f"## {load} serve: {len(used)} steps, {len(rows) - len(used)} left out for a stop, contexts {min(min(r['contexts']) for r in used)} to {max(max(r['contexts']) for r in used)}, launch p50 {mid(r['launch_ms'] for r in used):.2f} ms")
        prompt[load] = np.array([r["launch_ms"] < 2 for r in used])
    size, ms, X, base = data["fit"]
    for form in forms | tried: vector[form, "fit serve"] = fitted(X[form], (ms - base) / LAYERS * 1e3, ms / LAYERS * 1e3)
    print("## The terms, us a launch; a group and a token along the chain, not a fifth of one\n| term |", " | ".join(f"{', '.join(k)} | VIF | VIF, weighted" for k in vector if k[0] in forms), "|\n" + "|---" * 13 + "|")
    for i, term in enumerate(TERMS): print(f"| {term} |", " | ".join(f"{b[i]:.5f} | {v[i]:.1f} | {w[i]:.1f}" for k, (b, v, w) in vector.items() if k[0] in forms), "|")
    pick = "in order on a die"
    X = np.array([columns(cases[i][1], len(cases[i][1]), cases[i][2].get("parts")) for i in keep], float)
    e = X @ vector[pick, "fit serve"][0] / us - 1
    print("## The kernel alone, of a launch, by the fit serve vector:", off(e), "| at 100 us or more:", off(e[us >= 100]))
    print("   the eager cases, read and priced us:", *(f"{len(r[1])} x {r[1][0]}: {u:.0f}/{columns(r[1], len(r[1])) @ vector[pick, 'fit serve'][0]:.0f}" for r, u in eager))
    for load in data:
        size, ms, X, base = data[load]
        for (form, name), (b, _, _) in vector.items():
            if form in tried and load != "second": continue
            e = (base + X[form] @ b * LAYERS / 1e3) / ms - 1
            print(f"## {load} serve, {form}, {name} vector, whole steps: all {len(e)}:", off(e))
            if form in tried:
                print("  its start and token:", *(f"{x:.5f}" for x in b[2:4]))
                continue
            print(f"  the {sum(prompt[load])} launched within 2 ms:", off(e[prompt[load]]))
            if form == pick:
                for s in sorted(set(size)): print(f"  graph of {s:2d}, {sum(size == s):4d} steps, {ms[size == s].min():5.1f} to {ms[size == s].max():5.1f} ms:", off(e[size == s]))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
