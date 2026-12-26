"""power.py: the card's own core-clock and power sensor, read every 0.5 ms and placed on the GPU's timeline, by time since the exchange's wait ended (#5983). E16's pass and arms; marks only around the waits,
one wave each, writing the constant 100 MHz clock; the host's clock tied to it before and after every arm. e17.py's cycle counters proved unusable over short stretches: engines' counters stand apart.
Not a test and never landed."""
import bisect, ctypes, glob, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

from leaf import FRONTS, SRC
from fronts import _calibrate, _runner

ROUNDS = int(os.environ.get("SPIKE_ROUNDS", "4"))
WAITS = [float(x) for x in os.environ.get("E17_WAITS", "2500,5200").split(",")]
ARMS = os.environ.get("E17_ARMS", "idle,cores,l2,hbm").split(",")
MARK = r"""
__global__ void w_mark(long long* log, unsigned* n, unsigned cap) {
  if (threadIdx.x) return;
  long long w = (long long)wall_clock64(); unsigned i = atomicAdd(n, 1u); if (i < cap) log[i] = w;
}
extern "C" int mark(void* log, void* n, unsigned cap, void* stream) { w_mark<<<1, 1, 0, (hipStream_t)stream>>>((long long*)log, (unsigned*)n, cap); return (int)hipGetLastError(); }
"""
SENSOR = """
import glob, sys, time
h = glob.glob(f"/sys/bus/pci/devices/{sys.argv[1]}/hwmon/hwmon*")[0]
f, p = open(h + "/freq1_input"), open(h + "/power1_input")
with open(sys.argv[2], "w", buffering=1 << 16) as out:
    nxt = time.monotonic()
    while True:
        a = time.monotonic(); f.seek(0); v = f.read(); b = time.monotonic(); p.seek(0); w = p.read()
        out.write(f"{(a + b) / 2:.6f} {int(v) / 1e6:.0f} {int(w) / 1e6:.0f}\\n"); nxt += 0.0005
        if nxt > b: time.sleep(max(0.0, nxt - time.monotonic()))
        else: nxt = time.monotonic()
        out.flush()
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
    lib.mark.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
    return lib


def e17(graph, timed, alone, head):
    import torch

    out, ops, t00, med = os.environ["SPIKE_OUT"], graph.ops, time.time(), statistics.median
    bufs, _, _ = _calibrate(graph)
    base, lib = _runner(graph, bufs), _lib()
    big, small, sink = torch.zeros(1 << 28, dtype=torch.float32, device="cuda"), torch.zeros(1 << 19, dtype=torch.float32, device="cuda"), torch.zeros(1, device="cuda")
    blocks, cap = torch.cuda.get_device_properties(0).multi_processor_count * 4, 100_000
    log, count = torch.zeros(cap, dtype=torch.int64, device="cuda"), torch.zeros(1, dtype=torch.int32, device="cuda")

    def mark():
        if err := lib.mark(log.data_ptr(), count.data_ptr(), cap, torch.cuda.current_stream().cuda_stream): raise RuntimeError(f"hip error {err}")

    def run(unit=None):
        if isinstance(unit, dict) and "front" in unit:
            k, us = unit["front"]; b = small if k == "l2" else big
            if err := lib.front(FRONTS[k], int(us * 100), b.data_ptr(), b.numel() * 4, sink.data_ptr(), blocks, torch.cuda.current_stream().cuda_stream): raise RuntimeError(f"hip error {err}")
        elif isinstance(unit, dict) and "mark" in unit: mark()
        else: base(unit)

    def tie():  # seconds of the host's monotonic clock less the GPU's 100 MHz clock, from the tightest of 30 round trips
        best = (1e9, 0)
        for _ in range(30):
            count.zero_(); torch.cuda.synchronize(); a = time.monotonic(); mark(); torch.cuda.synchronize(); b = time.monotonic()
            best = min(best, (b - a, (a + b) / 2 - int(log[0].item()) / 1e8))
        return best

    def say(*a): print(f"E17c +{time.time() - t00:4.0f}s", *a, flush=True)

    bdf = "{:04x}:{:02x}:{:02x}.0".format(*(getattr(torch.cuda.get_device_properties(0), k) for k in ("pci_domain_id", "pci_bus_id", "pci_device_id")))
    clk = out + ".sensor"; probe = subprocess.Popen([sys.executable, "-c", SENSOR, bdf, clk])
    at = {i for i, u in enumerate(timed) if isinstance(u, tuple) and re.search("fused_moe_", alone[u[0]][0]) and alone[u[0]][1] > 20_000}
    m, WARM, REPS, runs, n = {"mark": 1}, 1, 5, [], 2 * len(at) + 2

    def T(tag, wait):
        s = [m]
        for i, u in enumerate(timed): s += [u, m, *([wait] if wait else []), m] if i in at else [u]
        s.append(m)
        o0 = tie(); count.zero_()
        ops._replay(run, [({"unit": u}, graph.snap) for u in [None, *s]], graph.flush, graph.capture, WARM, REPS)
        torch.cuda.synchronize(); got = int(count.item())
        if got != n * (WARM + REPS): raise RuntimeError(f"{got} marks, {n} a pass over {WARM + REPS} replays expected")
        x = (log[:got].cpu().view(WARM + REPS, n)[WARM:].double() / 1e8).tolist(); o1 = tie()
        runs.append((tag, (o0[1] + o1[1]) / 2, x, o0[0], o1[1] - o0[1]))
        return [sum(r[k + 1] - r[k] for k in range(0, n - 1, 2)) * 1e3 for r in x]  # ms of kernels a replay

    try:
        arms, ms = [None] + [(k, us) for us in WAITS for k in ARMS], {}
        say(head["shape"], "units", len(timed), "layers with a wait", len(at))
        for r in range(ROUNDS):
            for a in arms if r % 2 == 0 else reversed(arms):
                tag = "none" if a is None else f"{a[0]}/{a[1]:.0f}"
                ms.setdefault(tag, []).append(med(T(tag, a and {"front": a})))
        time.sleep(0.2)
    finally: probe.kill()
    S = [tuple(map(float, l.split())) for l in open(clk) if len(l.split()) == 3]; ts = [s[0] for s in S]
    EDGE = [0, 1, 2, 3, 4, 6, 8, 11, 16]
    acc = {}
    for tag, off, x, *_ in runs:
        for r in x:
            for k in range(1, n - 1, 2):  # the wait between marks k and k + 1, then kernels until k + 2
                a, b, c = (r[j] + off for j in (k, k + 1, min(k + 2, n - 1)))
                for s in S[bisect.bisect_left(ts, a):bisect.bisect_left(ts, b)]: acc.setdefault((tag, -1), []).append(s[1:])
                for s in S[bisect.bisect_left(ts, b):bisect.bisect_left(ts, c)]: acc.setdefault((tag, bisect.bisect_right(EDGE, (s[0] - b) * 1e3) - 1), []).append(s[1:])
    mean = lambda v, i: sum(x[i] for x in v) / len(v)
    with open(out, "a") as f: f.write(json.dumps(head | {"experiment": "E17c", "at": time.time(), "ms": ms, "ties": [(t, a, b) for t, _, _, a, b in runs], "bins_ms": EDGE, "mhz_watts_n": {f"{t}|{b}": [mean(v, 0), mean(v, 1), len(v)] for (t, b), v in acc.items()}}) + "\n")
    say(f"{len(S)} sensor readings, one each {(ts[-1] - ts[0]) / len(ts) * 1e3:.2f} ms; clocks tied within {max(r[3] for r in runs) * 1e6:.0f} us, drift {max(abs(r[4]) for r in runs) * 1e6:.0f} us")
    p = med(ms["none"])
    for tag in ms:
        ker = [s for (t, b), v in acc.items() if t == tag and b >= 0 for s in v]
        say(f"{tag:11s} kernels {med(ms[tag]) - p:+6.2f} ms ({med(ms[tag]) / p - 1:+.1%}) {[round(v - p, 2) for v in ms[tag]]}; core {mean(ker, 0):6.0f} MHz, {mean(ker, 1):5.0f} W; in the wait", *(f"{mean(v, 0):.0f} MHz {mean(v, 1):.0f} W" for v in [acc.get((tag, -1), [])] if v), "| by ms since it:",
            "  ".join(f"<{e} {mean(acc[tag, i], 0):.0f}/{mean(acc[tag, i], 1):.0f}W n{len(acc[tag, i])}" for i, e in enumerate(EDGE[1:] + [99]) if (tag, i) in acc))
