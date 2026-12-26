"""unit_clock.py: does the core clock or the memory path slow a prefill's kernels behind an exchange's wait (#5983)? E16's pass and arms, with a mark before and after every wait and after every leaf over
`E17_BIG` us. The cycle counter turned out to be a compute unit's own (an earlier version held an engine's units together and read up to 6 GHz), so a mark is 2048 one-thread groups, each writing its unit's cycle
counter, the constant 100 MHz clock and its place (XCD, engine, array, unit); an interval's core clock is the median over the units of that unit's cycles over its time. Not a test and never landed."""
import ctypes, json, os, re, statistics, subprocess, time
from pathlib import Path

from leaf import FRONTS, SRC
from fronts import _calibrate, _runner

ROUNDS = int(os.environ.get("SPIKE_ROUNDS", "3"))
WAITS = [float(x) for x in os.environ.get("E17_WAITS", "2500,5200").split(",")]
ARMS = os.environ.get("E17_ARMS", "idle,cores,l2,hbm").split(",")
BIG = float(os.environ.get("E17_BIG", "150"))
G = 2048  # groups a mark
MARK = r"""
__global__ void w_bump(int* rep) { if (!threadIdx.x) *rep = *rep + 1; }
__global__ void w_mark(long long* log, const int* rep, int reps, int n, int j) {
  long long c = (long long)clock(), w = (long long)wall_clock64(); unsigned x, h;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(x));
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(h));
  int r = *rep; if (r < 0 || r >= reps) return;
  long long* p = log + (((long long)r * n + j) * gridDim.x + blockIdx.x) * 3;
  p[0] = c; p[1] = w; p[2] = ((long long)(x & 7) << 8) | ((h >> 8) & 255);
}
extern "C" int bump(void* rep, void* stream) { w_bump<<<1, 1, 0, (hipStream_t)stream>>>((int*)rep); return (int)hipGetLastError(); }
extern "C" int mark(void* log, void* rep, int reps, int n, int j, int groups, void* stream) {
  w_mark<<<groups, 1, 0, (hipStream_t)stream>>>((long long*)log, (const int*)rep, reps, n, j); return (int)hipGetLastError();
}
"""


def _lib():
    import torch

    d = os.environ["SPIKE_OUT"] + ".front"
    os.makedirs(d, exist_ok=True)
    Path(f"{d}/front.hip.cpp").write_text(SRC + MARK)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    subprocess.run(["/opt/rocm/bin/hipcc", "-O2", "-fPIC", "-shared", f"--offload-arch={arch}", "-x", "hip", f"{d}/front.hip.cpp", "-o", f"{d}/front.so"], check=True)
    lib = ctypes.CDLL(f"{d}/front.so")
    lib.front.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.bump.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mark.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


def e17(graph, timed, alone, head):
    import torch

    out, ops, t00, med = os.environ["SPIKE_OUT"], graph.ops, time.time(), statistics.median
    bufs, _, _ = _calibrate(graph)
    base, lib = _runner(graph, bufs), _lib()
    big, small, sink = torch.zeros(1 << 28, dtype=torch.float32, device="cuda"), torch.zeros(1 << 19, dtype=torch.float32, device="cuda"), torch.zeros(1, device="cuda")
    blocks = torch.cuda.get_device_properties(0).multi_processor_count * 4
    WARM, REPS = 1, 5
    rep = torch.zeros(1, dtype=torch.int32, device="cuda")
    held_log = {}

    def run(unit=None):
        q = torch.cuda.current_stream().cuda_stream
        if isinstance(unit, dict) and "front" in unit:
            k, us = unit["front"]
            b = small if k == "l2" else big
            err = lib.front(FRONTS[k], int(us * 100), b.data_ptr(), b.numel() * 4, sink.data_ptr(), blocks, q)
        elif isinstance(unit, dict) and "bump" in unit: err = lib.bump(rep.data_ptr(), q)
        elif isinstance(unit, dict) and "mark" in unit: err = lib.mark(held_log["log"].data_ptr(), rep.data_ptr(), WARM + REPS, held_log["n"], unit["mark"], G, q)
        else: return base(unit)
        if err: raise RuntimeError(f"hip error {err}")

    def say(*a): print(f"E17d +{time.time() - t00:4.0f}s", *a, flush=True)

    def save(r):
        with open(out, "a") as f: f.write(json.dumps(head | {"experiment": "E17d", "at": time.time()} | r) + "\n")

    at = {i for i, u in enumerate(timed) if isinstance(u, tuple) and re.search("fused_moe_", alone[u[0]][0]) and alone[u[0]][1] > 20_000}
    large = {i for i, u in enumerate(timed) if isinstance(u, tuple) and alone[u[0]][1] > BIG * 1e3 and i not in at}

    def sequence(wait):  # the pass's units with the marks, and what ends at each mark: (leaf's op, or "wait")
        s, ends = [{"bump": 1}, {"mark": 0}], ["start"]
        def m(what): s.append({"mark": len(ends)}); ends.append(what)
        for i, u in enumerate(timed):
            s.append(u)
            if i in at:
                m(alone[u[0]][0])
                if wait: s.append(wait)
                m("wait")
            elif i in large: m(alone[u[0]][0])
        m("end")
        return s, ends

    def T(units, n):  # per interval: the medians over the replays of its us and of its core MHz (the engines' mean); the engines seen; the XCDs' own MHz over the kernels
        held_log.update(log=torch.zeros((WARM + REPS) * n * G * 3, dtype=torch.int64, device="cuda"), n=n)
        rep.fill_(-1)
        ops._replay(run, [({"unit": u}, graph.snap) for u in [None, *units]], graph.flush, graph.capture, WARM, REPS)
        torch.cuda.synchronize()
        if int(rep.item()) != WARM + REPS - 1: raise RuntimeError(f"{int(rep.item()) + 1} replays marked, {WARM + REPS} run")
        x = held_log["log"].cpu().view(WARM + REPS, n, G, 3)[WARM:]
        w = x[..., 1].double().median(2).values
        dt = (w[:, 1:] - w[:, :-1]) / 100
        k = x[..., 2]
        g = torch.full((REPS, n, 2048), -1, dtype=torch.int64).scatter_reduce_(2, k, torch.arange(G).expand(REPS, n, G), "amax")  # the last group each unit ran at each mark
        c, t = (torch.where(g >= 0, x[..., i].double().gather(2, g.clamp(min=0)), float("nan")) for i in (0, 1))
        f = (c[:, 1:] - c[:, :-1]) / (t[:, 1:] - t[:, :-1]) * 100
        keys = sorted(set(k.flatten().tolist())); both = (~f.isnan()).sum(2).double().median().item()
        by_xcd = f.view(REPS, n - 1, 8, 256).nanmedian(3).values.nanmedian(0).values
        return dt.median(0).values.tolist(), f.nanmedian(2).values.median(0).values.tolist(), [*keys, -int(both)], by_xcd.tolist()

    _, ends = sequence(None)
    say(head["shape"], "units", len(timed), "layers with a wait", len(at), "marks a pass", len(ends), "leaves over", BIG, "us:", len(large))
    rows, arms, engines = {}, [None] + [(k, us) for us in WAITS for k in ARMS], {}
    for r in range(ROUNDS):
        for a in arms if r % 2 == 0 else reversed(arms):
            tag = "none" if a is None else f"{a[0]}/{a[1]:.0f}"
            s, e = sequence(a and {"front": a})
            dt, mhz, keys, per = T(s, len(e))
            rows.setdefault(tag, []).append((dt, mhz)); engines[tag] = (keys, per)
            if r == 0: say(f"{tag:12s} kernels {sum(d for d, x in zip(dt, e[1:]) if x != 'wait') / 1e3:8.2f} ms; {len(keys) - 1} units on {len({k >> 8 for k in keys[:-1]})} XCDs, {-keys[-1]} at both ends of an interval")
    held = {t: ([med(x[0][j] for x in v) for j in range(len(ends) - 1)], [med(x[1][j] for x in v) for j in range(len(ends) - 1)]) for t, v in rows.items()}
    save({"part": "marks", "ends": ends[1:], "rows": held, "each": {t: v for t, v in rows.items()}, "engines": {t: v[0] for t, v in engines.items()}})
    kernels = [j for j, x in enumerate(ends[1:]) if x != "wait"]
    first, since = {}, None  # an interval's start past the last wait's end, in the pass without waits, us
    for j, x in enumerate(ends[1:]):
        if x == "wait": since = 0.0; continue
        if since is not None: first[j] = since; since += held["none"][0][j]
    d0, f0 = held["none"]
    mean = lambda d, f, js: sum(d[j] * f[j] for j in js) / sum(d[j] for j in js)
    say("no wait: %.2f ms of kernels at %.0f MHz" % (sum(d0[j] for j in kernels) / 1e3, mean(d0, f0, kernels)))
    for t, (d, f) in held.items():
        if t == "none": continue
        add = sum(d[j] - d0[j] for j in kernels); clock = sum(d0[j] * f0[j] / f[j] - d0[j] for j in kernels)  # the same cycles at this arm's MHz
        wj = [j for j, x in enumerate(ends[1:]) if x == "wait"]
        say(f"{t:12s} kernels {add / 1e3:+6.2f} ms a pass ({add / sum(d0[j] for j in kernels):+.1%}): {clock / 1e3:+6.2f} from the core clock, {(add - clock) / 1e3:+6.2f} from the cycles; {mean(d, f, kernels):6.0f} MHz in kernels, {med(f[j] for j in wj):6.0f} in waits")
        edges, parts = [0, 500, 1000, 2000, 4000, 8000, 16000, 1e9], []
        for a, b in zip(edges, edges[1:]):
            js = [j for j in first if a <= first[j] < b]
            if js: parts.append(f"<{b / 1e3:g}ms {sum(d[j] - d0[j] for j in js) / 1e3:+.2f} ({sum(d[j] for j in js) / sum(d0[j] for j in js) - 1:+.1%}, {mean(d0, f0, js):.0f}{mean(d, f, js) - mean(d0, f0, js):+.0f} MHz)")
        say("             since the wait:", "  ".join(parts))
    by = {}
    for j in first: by.setdefault(ends[1:][j], []).append(j)
    for op, js in sorted(by.items(), key=lambda x: -sum(d0[j] for j in x[1]))[:9]:
        say(f"ends at {op[-44:]:44s} x{len(js):3d} {sum(d0[j] for j in js) / 1e3:7.1f} ms at {mean(d0, f0, js):.0f};", "  ".join(f"{t} {sum(held[t][0][j] for j in js) / sum(d0[j] for j in js) - 1:+.1%} {mean(held[t][0], held[t][1], js) - mean(d0, f0, js):+.0f}" for t in held if t.endswith("/2500")))
