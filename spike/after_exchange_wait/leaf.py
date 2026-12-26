"""leaf.py: which state of the card during a wait slows the prefill kernels that come after it (#5983)? E9 found them slower behind an idle wait; here the same leaves run behind waits of one
length that differ only in what the card does until the wall clock runs out:
  idle   one wave spins on the constant 100 MHz clock (E9's wait: every other compute unit idles)
  cores  every compute unit runs float arithmetic in its registers (no memory traffic)
  l2     every compute unit reads a buffer that fits L2
  hbm    every compute unit reads 8 GiB, past L2 and the LLC
A  by kind of leaf: `N` copies each behind such a wait, less the waits alone, against the copies back to back.
B  how long it lasts: a wait, then four copies of the attention leaf in a row; the k-th copy's time from the graphs of k and k - 1 copies.
C  how the size goes with the wait's length, idle only.
The card's core, memory and fabric clocks and its power every 1 ms (probes.py clocks), averaged over each measurement. Not a test and never landed."""
import ctypes, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

from fronts import _calibrate, _runner

HERE = Path(__file__).resolve().parent
ROUNDS = int(os.environ.get("SPIKE_ROUNDS", "3"))
W = float(os.environ.get("E15_WAIT_US", "1000"))
KINDS = os.environ.get("E15_KINDS", "norm_rope_attn,pa_mqa_logits,top_k_per_row,gemm_a8w8_blockscale,fused_moe_,batched_gemm_a8w8,mhc_pre").split(",")
SRC = r"""
#include <hip/hip_runtime.h>
__global__ void w_idle(long long ticks) { long long t0 = wall_clock64(); while (wall_clock64() - t0 < ticks) {} }
__global__ void w_cores(long long ticks, float* sink) {
  long long t0 = wall_clock64(); float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 1e-4f, d = a + 1.f, e = a + 2.f, f = a + 3.f;
  while (wall_clock64() - t0 < ticks) for (int k = 0; k < 64; ++k) { a = a * b + c; d = d * b + c; e = e * b + c; f = f * b + c; }
  if (a + d + e + f == 12345.f) *sink = a;
}
__global__ void w_read(long long ticks, const float* p, long long lines, float* sink) {
  long long t0 = wall_clock64(); float s = 0.f; long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x / 32) % lines;
  while (wall_clock64() - t0 < ticks) for (int k = 0; k < 16; ++k) { s += p[i * 32 + threadIdx.x % 32]; i += 1031; if (i >= lines) i %= lines; }
  if (s == 12345.f) *sink = s;
}
extern "C" int front(int what, long long ticks, void* buf, long long bytes, void* sink, int blocks, void* stream) {
  hipStream_t q = (hipStream_t)stream;
  if (what == 0) w_idle<<<1, 1, 0, q>>>(ticks);
  else if (what == 1) w_cores<<<blocks, 256, 0, q>>>(ticks, (float*)sink);
  else w_read<<<blocks, 256, 0, q>>>(ticks, (const float*)buf, bytes / 128, (float*)sink);
  return (int)hipGetLastError();
}
"""
FRONTS = {"idle": 0, "cores": 1, "l2": 2, "hbm": 3}


def _lib():
    import torch

    d = os.environ["SPIKE_OUT"] + ".front"
    os.makedirs(d, exist_ok=True)
    Path(f"{d}/front.hip.cpp").write_text(SRC)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    subprocess.run(["/opt/rocm/bin/hipcc", "-O2", "-fPIC", "-shared", f"--offload-arch={arch}", "-x", "hip", f"{d}/front.hip.cpp", "-o", f"{d}/front.so"], check=True)
    lib = ctypes.CDLL(f"{d}/front.so")
    lib.front.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    return lib


def e15(graph, timed, alone, head):
    import torch

    out, ops, t00, med = os.environ["SPIKE_OUT"], graph.ops, time.time(), statistics.median
    bufs, _, _ = _calibrate(graph)
    base, lib = _runner(graph, bufs), _lib()
    big, small, sink = torch.zeros(int(float(os.environ.get("E15_BIG_GB", "1")) * (1 << 28)), dtype=torch.float32, device="cuda"), torch.zeros(1 << 19, dtype=torch.float32, device="cuda"), torch.zeros(1, device="cuda")
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    blocks = cus * 4

    def run(unit=None):
        if isinstance(unit, dict) and "front" in unit:
            k, us = unit["front"]
            b = small if k == "l2" else big
            if err := lib.front(FRONTS[k], int(us * 100), b.data_ptr(), b.numel() * 4, sink.data_ptr(), blocks, torch.cuda.current_stream().cuda_stream):
                raise RuntimeError(f"hip error {err}")
        else:
            base(unit)

    bdf = "{:04x}:{:02x}:{:02x}.0".format(*(getattr(torch.cuda.get_device_properties(0), k) for k in ("pci_domain_id", "pci_bus_id", "pci_device_id")))
    clk = out + ".clk"
    probe = subprocess.Popen([sys.executable, "-P", str(HERE / "probes.py"), "clocks", bdf, clk])
    marks = []

    def T(units, warm=2, reps=9, tag=None):
        calls = [({"unit": u}, graph.snap) for u in [None, *units]]
        a = time.monotonic()
        ns = med(ops._replay(run, calls, graph.flush, graph.capture, warm, reps)) * len(calls)
        if tag: marks.append((tag, a, time.monotonic()))
        return ns

    def save(r):
        with open(out, "a") as f: f.write(json.dumps(head | {"experiment": "E15", "at": time.time()} | r) + "\n")

    def say(*a): print(f"E15 +{time.time() - t00:4.0f}s", *a, flush=True)

    try:
        t0 = T([])
        length = {k: (T([{"front": (k, W)}]) - t0) / 1e3 for k in FRONTS}
        say(head["shape"], "compute units", cus, "a wait of", W, "us alone:", {k: round(v, 1) for k, v in length.items()})
        by = {}
        for u in timed:
            if isinstance(u, tuple): by.setdefault(u[0], []).append(u)
        for kind in KINDS:
            held = sorted((s for s in by if re.search(kind, alone[s][0]) and alone[s][1] > 20_000), key=lambda s: -len(by[s]) * alone[s][1])[:3]
            for s in held:
                n = min(max(2, round(6e6 / alone[s][1])), 8, len(by[s])); x = by[s][:n]; rows = {}
                for _ in range(ROUNDS):
                    rows.setdefault("again", []).append((T(x, tag=f"{kind}|again") - T([])) / n)
                    for k in FRONTS:
                        w = {"front": (k, W)}
                        rows.setdefault(k, []).append((T([v for y in x for v in (w, y)], tag=f"{kind}|{k}") - T([w] * n)) / n)
                save({"part": "A", "leaf": s, "op": alone[s][0], "n": n, "launches": len(by[s]), "alone_ns": alone[s][1], "wait_us": W, "rows": rows})
                b = med(rows["again"])
                say(f"A: {alone[s][0][-40:]:40s} x{len(by[s]):3d} {b / 1e3:8.1f} us;", "  ".join(f"{k} {med(rows[k]) / b - 1:+.1%}" for k in FRONTS))
        s = max((s for s in by if "norm_rope_attn" in alone[s][0] or "norm_rope" in alone[s][0]), key=lambda s: len(by[s]) * alone[s][1])
        x = by[s][:8]
        rows = {k: [] for k in ("none", *FRONTS)}
        for _ in range(ROUNDS):
            for k in rows:
                w = [] if k == "none" else [{"front": (k, W)}]
                g = [T(w + x[:j]) for j in range(len(x) + 1)]
                rows[k].append([b - a for a, b in zip(g, g[1:])])
        save({"part": "B", "leaf": s, "op": alone[s][0], "wait_us": W, "rows": rows})
        for k, v in rows.items(): say(f"B: {k:6s} the k-th copy, us:", [round(med(r[j] for r in v) / 1e3, 1) for j in range(len(x))])
        rows = {}
        for _ in range(ROUNDS):
            for us in (100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2500, 5000):
                w = {"front": ("idle", us)}
                rows.setdefault(us, []).append((T([v for y in x for v in (w, y)]) - T([w] * len(x))) / len(x))
        again = (T(x) - T([])) / len(x)
        save({"part": "C", "leaf": s, "op": alone[s][0], "again": again, "rows": rows})
        say("C: idle wait of us:", {us: f"{med(v) / again - 1:+.1%}" for us, v in rows.items()})
    finally:
        probe.kill()
        samples = [l.split() for l in open(clk) if not l.startswith("#")]
        acc = {}
        for tag, a, b in marks:
            for r in samples:
                if len(r) > 6 and a <= float(r[0]) <= b: acc.setdefault(tag, []).append([float(v) for v in r[1:6]])
        clocks = {tag: [round(sum(c) / len(c), 1) for c in zip(*v)] for tag, v in acc.items()}
        save({"part": "clocks", "of": ["sclk_mhz", "watts", "mclk_mhz", "fclk_mhz", "socclk_mhz"], "rows": clocks})
        for tag, v in clocks.items(): say(f"clocks {tag:40s} sclk {v[0]:7.1f} MHz, {v[1]:6.1f} W, mclk {v[2]:6.1f}, fclk {v[3]:6.1f}, socclk {v[4]:6.1f}")
