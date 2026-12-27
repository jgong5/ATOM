# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6142: what an SGLang prompt step takes, operator by operator, and what its attention kernel depends on, on one MI308X.
prompt.py serve OUT.jsonl MODEL starts the server with this file as its plugin and sends the prompt steps; products, attention OUT.jsonl time them alone; `show DIR` prints the tables, on a CPU. KFD_GPU is the card's KFD id."""
import contextlib, glob, itertools, json, os, random, re, signal, statistics, subprocess, sys, time, urllib.request

import numpy as np

HOLD_MS = 250  # longer than the launch of a step, its marks included
# (hold: a long kernel queued before the forward, or right after its attention metadata; fill: whose padding fill; marks: an event each side of every module)
TREATMENTS = [("none", "own", 0), ("none", "device", 0), ("before", "own", 0), ("before", "device", 0), ("inside", "own", 0), ("inside", "own", 1)]
STEPS = [[1], [1000], [1000] * 2, [1000] * 3, [1000] * 7, [1000] * 13 + [616], [1000] * 14, [1000] * 14 + [616], [1000] * 16 + [384], [10137]]


def evicted():
    files = glob.glob(f"/sys/class/kfd/kfd/proc/*/stats_{os.environ['KFD_GPU']}/evicted_ms")
    assert files, "no evicted_ms to read"
    return sum(int(open(f).read()) for f in files)


class Step:
    """One prompt step at a time inside the server: its treatment, its events, and its row written when the next one comes."""
    def __init__(self): self.row, self.seen, self.hold = None, {}, None

    def event(self):
        import torch
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def queue_hold(self):
        import torch
        if self.hold is None:
            def mm(n):
                x = torch.ones(n, n, device="cuda", dtype=torch.bfloat16); return x, torch.empty_like(x)
            x, y = mm(8192)
            for _ in range(3): a = self.event(); torch.mm(x, x, out=y); b = self.event()
            b.synchronize()
            self.hold = mm(int(8192 * (HOLD_MS / a.elapsed_time(b)) ** (1 / 3)) // 64 * 64)
        torch.mm(self.hold[0], self.hold[0], out=self.hold[1])

    def write(self):
        row, self.row = self.row, None
        if row is None: return
        ev, marks = row.pop("ev"), row.pop("marks")
        ev["done"].synchronize()
        order = [k for k in ("start", "held", "planned", "free", "end", "done") if k in ev]
        row["ms"] = {f"{a}-{b}": ev[a].elapsed_time(ev[b]) for a, b in zip(order, order[1:])}
        row["stopped"] = evicted() - row.pop("evicted")
        if marks:  # the innermost open module owns the time to the next mark
            own, open_, last = {}, ["between"], ev["free"]
            for name, enter, e in marks + [("", 0, ev["end"])]:
                own[open_[-1]] = own.get(open_[-1], 0) + last.elapsed_time(e)
                last = e
                if enter: open_.append(name)
                elif name: assert open_.pop() == name
            row["own"] = own
        with open(os.environ["SPIKE_OUT"], "a") as f: f.write(json.dumps(row) + "\n")


step = Step()


def mark(name, enter): step.row["marks"].append((name, enter, step.event()))


@contextlib.contextmanager
def marked(model):
    from sglang.srt.layers.attention import aiter_backend
    kernel, hooks = aiter_backend.mha_batch_prefill_func, []
    def attention(*a, **k):
        mark("attention kernel", 1); o = kernel(*a, **k); mark("attention kernel", 0)
        return o
    for name, m in model.named_modules():
        name = ".".join(p for p in name.split(".") if not p.isdigit()) or "model"
        hooks += [m.register_forward_pre_hook(lambda *_, n=name: mark(n, 1)), m.register_forward_hook(lambda *_, n=name: mark(n, 0))]
    aiter_backend.mha_batch_prefill_func = attention
    try: yield
    finally:
        aiter_backend.mha_batch_prefill_func = kernel
        for h in hooks: h.remove()


def forward(fn, self, batch, *args, **kwargs):
    if not batch.forward_mode.is_extend(): return fn(self, batch, *args, **kwargs)
    step.write()
    key = batch.batch_size, len(batch.input_ids)
    n = step.seen[key] = step.seen.get(key, -1) + 1
    hold, fill, marks = random.Random(n // len(TREATMENTS)).sample(TREATMENTS, len(TREATMENTS))[n % len(TREATMENTS)]
    if step.hold is None: step.queue_hold()
    ev = {}
    step.row = row = dict(requests=key[0], tokens=key[1], turn=n // len(TREATMENTS), hold=hold, fill=fill, marked=marks, evicted=evicted(), ev=ev, marks=[])
    ev["start"], t0 = step.event(), time.perf_counter()
    if hold == "before": step.queue_hold(); ev["held"] = step.event()
    row["_plan"] = lambda: (time.perf_counter() - t0) * 1e3
    with marked(self.model) if marks else contextlib.nullcontext(): out = fn(self, batch, *args, **kwargs)
    row.pop("_plan")
    row["launch_ms"], row["still_held"] = (time.perf_counter() - t0) * 1e3, not ev.get("free" if hold == "inside" else "held", ev["start"]).query()
    ev["end"] = step.event()
    return out


def plan(fn, self, batch, *args, **kwargs):
    """The attention's metadata: the fill in it is SGLang's own, or one that writes the same values and reads nothing on the host."""
    import torch
    row, own = step.row, torch.Tensor.masked_fill_
    if row is None or "_plan" not in row: return fn(self, batch, *args, **kwargs)
    row["fills"], row["plan_start"] = 0, row["_plan"]()
    def fill(x, mask, value):
        t = time.perf_counter()
        row["fills"] += 1
        out = x.copy_(torch.where(mask, value, x)) if row["fill"] == "device" else own(x, mask, value)
        row["fill_ms"] = (time.perf_counter() - t) * 1e3
        return out
    torch.Tensor.masked_fill_ = fill
    try: out = fn(self, batch, *args, **kwargs)
    finally: torch.Tensor.masked_fill_ = own
    row["plan_end"], row["ev"]["planned"] = row["_plan"](), step.event()
    if row["hold"] == "inside": step.queue_hold()
    row["ev"]["free"] = step.event()
    return out


def run_batch(fn, self, batch, *args, **kwargs):
    import torch
    out = fn(self, batch, *args, **kwargs)
    if batch.forward_mode.is_extend():
        with torch.cuda.stream(self.forward_stream): step.row["ev"]["done"] = step.event()
    return out


def plugin():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    for name, hook in {"managers.scheduler.Scheduler.run_batch": run_batch, "model_executor.model_runner.ModelRunner.forward": forward,
                       "layers.attention.aiter_backend.AiterAttnBackend.init_forward_metadata": plan}.items():
        HookRegistry.register("sglang.srt." + name, hook, hook_type=HookType.AROUND)


def serve(out, model, turns=6):
    """Each turn sends every step once a treatment, its prompts of random tokens, the cache flushed before it; turn 0 warms the kernels."""
    here, meta = os.path.dirname(os.path.abspath(__file__)), out + ".meta"
    os.makedirs(f"{meta}/spike_prompt-0.dist-info", exist_ok=True)
    for name, text in (("METADATA", "Metadata-Version: 2.1\nName: spike-prompt\nVersion: 0\n"), ("entry_points.txt", "[sglang.srt.plugins]\nspike_prompt = prompt:plugin\n")):
        with open(f"{meta}/spike_prompt-0.dist-info/{name}", "w") as f: f.write(text)
    env = dict(os.environ, PYTHONPATH=f"{meta}:{here}", SPIKE_OUT=out, SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1")
    url, r = "http://127.0.0.1:30242", random.Random(6142)
    def post(path, **body):
        with urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as f: return f.read()
    with open(out + ".server.log", "w") as log:
        p = subprocess.Popen([sys.executable, "-m", "sglang.launch_server", "--model-path", model, "--host", "127.0.0.1", "--port", "30242", "--skip-server-warmup", "--context-length", "262144"], env=env, stdout=log, stderr=log, start_new_session=True)
    try:
        while True:
            assert p.poll() is None, "the server ended"
            try: urllib.request.urlopen(url + "/v1/models", timeout=5).close(); break
            except OSError: time.sleep(2)
        steps = [s for turn in range(turns) for s in random.Random(turn).sample(STEPS * len(TREATMENTS), len(STEPS) * len(TREATMENTS))]
        for lens in steps + [[2]]:
            post("/flush_cache")
            post("/generate", input_ids=[[r.randrange(1000, 100000) for _ in range(n)] for n in lens], sampling_params=dict(max_new_tokens=1, temperature=0))
    finally:
        os.killpg(p.pid, signal.SIGTERM); p.wait(60)

def timed(calls, passes, batch=40):
    """{key: ms of each pass}. A pass takes every launch once, in its own order, queued behind a long kernel as in a step; one with a KFD stop, or whose long kernel ended early, is taken again."""
    import torch
    def event(): e = torch.cuda.Event(enable_timing=True); e.record(); return e
    x, out, keys = torch.ones(8192, 8192, device="cuda", dtype=torch.bfloat16), {k: [] for k in calls}, list(calls)
    y = torch.empty_like(x)
    for k in keys: calls[k]()
    while len(out[keys[0]]) < passes:
        random.Random(len(out[keys[0]])).shuffle(keys)
        torch.cuda.synchronize()
        before, took, early = evicted(), {}, False
        for i in range(0, len(keys), batch):
            for _ in range(4): torch.mm(x, x, out=y)
            held, ev = event(), []
            for k in keys[i:i + batch]: a = event(); calls[k](); ev.append((k, a, event()))
            early |= held.query()
            ev[-1][2].synchronize()
            took.update({k: a.elapsed_time(b) for k, a, b in ev})
        if early or evicted() != before: print("pass dropped, KFD stop:", evicted() != before, flush=True); continue
        for k, t in took.items(): out[k].append(t)
    return out


PRODUCTS = dict(gate_up_proj=(24576, 4096), down_proj=(4096, 12288), qkv_proj=(6144, 4096), o_proj=(4096, 4096))  # Qwen3-8B's (out, in)


def products(out):
    """The matrix products alone, 9 passes, and the kernel hipBLASLt picks for each; TENSILE_METRIC changes the pick and nothing else."""
    os.environ["TENSILE_DB"] = "0x8000"  # hipBLASLt prints each kernel it runs
    import torch
    bf = dict(device="cuda", dtype=torch.bfloat16)
    x, w, calls, picks = torch.randn(16384, 12288, **bf), {k: torch.randn(s, **bf) for k, s in PRODUCTS.items()}, {}, {}
    said, stdout = open(out + ".kernels", "w+"), os.dup(1)
    os.dup2(said.fileno(), 1)
    for k, (_, n) in PRODUCTS.items():
        for rows in sorted({sum(s) for s in STEPS} | {8000}):
            a = x[:rows, :n].contiguous()
            calls[k, rows] = lambda a=a, k=k: torch.nn.functional.linear(a, w[k])
            at = os.path.getsize(said.name); calls[k, rows]()
            picks[k, rows] = re.search(r"_(MT\w+?_MI\w+?)_", open(said.name).read()[at:])[1]
    t = timed(calls, 9)
    os.dup2(stdout, 1)
    with open(out, "w") as f:
        for (k, rows), ms in t.items(): f.write(json.dumps([os.environ.get("TENSILE_METRIC", "default"), k, rows, picks[k, rows], ms]) + "\n")


def drawn(count=120, seed=6142):
    """Random launches: seed 6142 was fixed on #6142 before the first fit, seed 61420 before the cost of a query row joined the price."""
    r, out = random.Random(seed), []
    while len(out) < count:
        one = [r.random() < 1 / 3 for _ in range(r.randint(1, 17))]
        l = [(1, r.randint(1, 16000)) if o else (int(2 ** r.uniform(1, 14)), r.choice((0, r.randint(1, 16000)))) for o in one]
        if not all(one) and sum(q for q, _ in l) <= 16384: out.append(l)
    return out


# {kind: [(requests as (new tokens, cached), changes)]}. One request of at most 128 tokens runs a kernel of 64-token tiles unless maxq says more; maxq 1 would run the maskless kernel of a decode.
KNOWN = {"cached": [([(128, c)] * 2, {}) for c in (0, 500, 1000, 2000, 4000, 8000, 16000)], "part tile": [([(q, 16000)] * 2, {}) for q in (2, 64, 127, 128)],
         "requests": [([(128, 8000)] * n, {}) for n in (2, 3, 4, 5, 6, 8, 10, 12, 15, 17, 20)], "one-token": [([(1, 0)] * n, dict(maxq=2)) for n in (2, 4, 8, 16, 32, 64, 128)],
         "one prompt": [([(q, 0)], {}) for q in (256, 512, 1000, 2000, 4000, 8000, 16000)], "longest": [([(1000, 0)] * 7, dict(maxq=m)) for m in (1000, 2000, 4000, 8000, 16000)],
         "rows": [([(q, 0)] * 20, {}) for q in (2, 32, 64, 96, 128)],
         "64 tile": [([(q, c)], {}) for q in (2, 32, 64, 100, 128) for c in (0, 2000, 8000, 16000, 32000)]}
CHECKS = {"64 tile off": [([(q, 16000)], dict(maxq=256)) for q in (1, 128)], "prompts": [([(1000, 0)] * n, {}) for n in range(1, 17)],
          "order": [([(1000, 0)] * i + [(10000, 0)] + [(1000, 0)] * (6 - i), {}) for i in (0, 3, 6)], "step": [([(q, 0) for q in s], {}) for s in STEPS],
          "race": [([(q, 0), (1, 16000)], {}) for q in range(130, 2700, 256)],
          "pages": [([(1000, 16000)], dict(run=n)) for n in (0, 1, 2, 4, 8, 16, 64, 256)],
          "heads": [(r, dict(heads=h)) for h in (24, 32) for r in ([(1024, 8000), (1, 0)] * 2, [(1024, 8000)] * 2 + [(1, 0)] * 2)]}


def attention(out):
    """The attention kernel alone, 15 passes: launches that change one thing each, then the random ones."""
    import torch
    from aiter import mha_batch_prefill_func
    bf, i32, pool = dict(device="cuda", dtype=torch.bfloat16), dict(device="cuda", dtype=torch.int32), 300000
    q, k, v = torch.randn(16384, 32, 128, **bf), torch.randn(pool, 8, 128, **bf), torch.randn(pool, 8, 128, **bf)
    def call(req, maxq=None, run=0, heads=32):  # run: the pages lie in shuffled runs of this many; 0: in order, as after a flush
        new, seq = [a for a, _ in req], [a + c for a, c in req]
        pages = torch.randperm(pool // run, **i32)[:, None] * run + torch.arange(run, **i32) if run else torch.arange(pool, **i32)
        qo, ko, pages, x = torch.tensor([0, *new], **i32).cumsum(0).int(), torch.tensor([0, *seq], **i32).cumsum(0).int(), pages.view(-1)[:sum(seq) + 256].int().clone(), q[:sum(new), :heads].contiguous()
        return lambda: mha_batch_prefill_func(x, k, v, qo, ko, pages, maxq or max(new), max(seq), softmax_scale=128 ** -0.5, causal=True, window_size=(-1, -1))
    rows = [(kind, r, change) for kind, l in (KNOWN | CHECKS | {f"random {s}": [(r, {}) for r in drawn(seed=s)] for s in (6142, 61420)}).items() for r, change in l]
    t = timed({i: call(r, **change) for i, (_, r, change) in enumerate(rows)}, 15)
    with open(out, "w") as f:
        for i, ms in t.items(): f.write(json.dumps([*rows[i], ms]) + "\n")


def work(req, maxq=None):
    """(groups, 5) of one shader engine in launch order: does it work, its query rows, key tiles, those of them checked pixel by pixel (all for a part-filled query tile, else the diagonal), does it return at once."""
    m = 64 if len(req) == 1 and (maxq or req[0][0]) <= 128 else 128
    w = []
    for i in reversed(range(-(-(maxq or max(q for q, _ in req)) // m))):
        for q, c in req:
            n = -(-(c + min(q, (i + 1) * m)) // 128)
            w += [(1, min(m, q - i * m), n, n if q < (i + 1) * m else n - (c + i * m + 1) // 128, 0) if i * m < q else (0, 0, 0, 0, 1)] * 2  # 32 heads over 4 dies of 4 engines
    return np.array(w, float), m


def price(req, cost, share, maxq=None):
    """us: an engine starts its groups in order on 5 units of 2 places, and a group beside another runs at `share` of its speed."""
    w, m = work(req, maxq)
    c = cost[m]
    todo, units, t = list((w @ c[1:])[::-1]), [[] for _ in range(5)], c[0]
    while todo or any(units):
        while todo and len(u := min(units, key=len)) < 2: u.append(todo.pop())
        d = min(min(u) / (1, share)[len(u) - 1] for u in units if u)
        units, t = [[g for x in u if (g := x - d * (1, share)[len(u) - 1]) > 1e-6] for u in units], t + d
    return t


def costs(rows, share):
    """{query tile: us of (launch, group, query row, key tile, more if checked by pixel, returning group)}, least squares of the relative error on the KNOWN launches."""
    out = {}
    for m in (128, 64):
        l, n = [(r, change.get("maxq"), us) for kind, r, change, us in rows if (kind == "64 tile") == (m == 64)], slice(0, 6) if m == 128 else slice(1, 5)
        c = np.array([5.0, 2, 0.06, 7, 1, 0.2]) if m == 128 else out[128].copy()  # never two groups a unit: its launch cannot be told from its group, and is the other's
        for _ in range(12):
            f = [np.array([price(r, {m: c + d}, share, q) / us for r, q, us in l]) for d in np.vstack((np.zeros(6), 0.001 * np.eye(6)[n]))]
            c[n] += np.linalg.lstsq(np.stack([(x - f[0]) / 0.001 for x in f[1:]], 1), 1 - f[0], rcond=None)[0]
            c = np.maximum(c, 0.002)
        out[m] = c
    return out


def show(d):
    med = statistics.median
    att = [(k, [tuple(x) for x in r], ch, 1e3 * med(ms)) for k, r, ch, ms in map(json.loads, open(f"{d}/attention.jsonl"))]
    range_ = [(1e3 * min(ms), 1e3 * max(ms)) for *_, ms in map(json.loads, open(f"{d}/attention.jsonl"))]
    serve, prod = [json.loads(l) for l in open(f"{d}/serve.jsonl")], [json.loads(l) for f in ("products", "products_jsd") for l in open(f"{d}/{f}.jsonl")]
    print("steps with a KFD stop, dropped:", sum(r["stopped"] > 0 for r in serve))
    serve = [r for r in serve if r["turn"] and not r["stopped"] and r["tokens"] != 2]
    def of(tokens, **want): return [r for r in serve if r["tokens"] == tokens and all(r[k] == v for k, v in want.items())]
    print("\nthe padding fill, on a step of 1000 tokens: long kernel, fill | ms in the fill, ms the launch of the step lasts, long kernel still running then")
    for h, f, m in TREATMENTS[:5]: x = of(1000, hold=h, fill=f, marked=m); print(f"{h:7}{f:7}| {med(r['fill_ms'] for r in x):.2f} {med(r['launch_ms'] for r in x):.1f}", f"{sum(r['still_held'] for r in x)} of {len(x)}")
    a = {len(r): us for k, r, _, us in att if k == "requests"}
    share = a[2] / a[5]  # 64 groups on 80 units, and 160
    cost = costs([x for x in att if x[0] in KNOWN], share)
    print(f"\nshare of its speed a group keeps beside another: {share:.3f} | us of launch, group, query row, key tile, more if checked by pixel, returning group:", {m: c.round(3).tolist() for m, c in cost.items()})
    alone = {tuple(r): us for k, r, _, us in att if k == "step"}
    P = {(m, k, n): (36 * med(ms), kernel) for m, k, n, kernel, ms in prod}
    print("\nms of 36 layers: step (long kernel inside, no marks) | attention in the step, alone, priced | products in the step, alone | step less both alone")
    for s in STEPS:
        n = sum(s); x, y = of(n, hold="inside", marked=0), of(n, hold="inside", marked=1)
        whole, inside = med(r["ms"]["free-end"] for r in x), med(r["own"]["attention kernel"] for r in y)
        sums = sum(med(next(v for q, v in r["own"].items() if q.endswith(k)) for r in y) for k in PRODUCTS), sum(P["default", k, n][0] for k in PRODUCTS)
        z = 0.036 * alone[tuple((q, 0) for q in s)]
        print(f"{len(s):2} requests {n:5} tokens {whole:7.1f} | {inside:6.1f} {z:6.1f} {0.036 * price([(q, 0) for q in s], cost, share):6.1f} | {sums[0]:6.1f} {sums[1]:6.1f} | {whole - z - sums[1]:5.1f}")
    x = of(1000, hold="inside", marked=1)
    print("\nthe step of 1000 tokens by operator, ms:", ", ".join(f"{k} {v:.2f}" for k, v in sorted(((k, med(r["own"][k] for r in x)) for k in x[0]["own"]), key=lambda i: -i[1])))
    print("\nproducts alone, ms of 36 layers: rows | hipBLASLt's own pick | TENSILE_METRIC=JSD's")
    for k, n in sorted({(k, n) for _, k, n in P}): print(f"{k:13}{n:6}", *(f"| {P[m, k, n][0]:6.1f} {P[m, k, n][1]:28}" for m in ("default", "JSD")))
    print("the same tile sizes in both picks:", ", ".join(f"{k} {n}" for m, k, n in P if m == "JSD" and P[m, k, n][1] == P["default", k, n][1]), "| full kernel names in both:", len(set.intersection(*(set(open(f"{d}/{f}.jsonl.kernels")) for f in ("products", "products_jsd")))))
    print("\nattention alone, us: median (least to most of 15 passes), priced")
    for (kind, r, ch, us), (low, high) in zip(att, range_):
        if "random" not in kind: print(f"{kind:12}", *(f"{len(list(g))} x {q}" for q, g in itertools.groupby(r)), ch or "", f"| {us:.1f} ({low:.0f} to {high:.0f})", "" if "heads" in ch else f"{price(r, cost, share, ch.get('maxq')):.1f}")
    for kind in (*KNOWN, "prompts", "order", "random 6142", "random 61420"):
        e = [100 * abs(price(r, cost, share, ch.get("maxq")) / us - 1) for k, r, ch, us in att if k == kind]
        print(f"{kind}: {len(e)} launches, off by p50, p90, largest: {np.percentile(e, 50):.1f}, {np.percentile(e, 90):.1f}, {max(e):.1f}%")
    off = [(low * 0.95 <= p <= high * 1.05, high > 1.1 * low) for (k, r, _, us), (low, high) in zip(att, range_) if "random" in k and abs((p := price(r, cost, share)) / us - 1) > 0.1]
    print(f"random launches more than 10% off: {len(off)}; of these, price within 5% of the range of the passes {sum(a for a, _ in off)}, passes more than 10% apart {sum(b for _, b in off)}")
    worst = sorted((100 * (price(r, cost, share) / us - 1), us, r) for k, r, _, us in att if k == "random 61420")
    print("largest errors, %:", *(f"\n{e:+.1f} of {us:.0f} us {r}" for e, us, r in worst[:3] + worst[-3:]))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
