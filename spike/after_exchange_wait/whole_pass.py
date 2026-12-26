"""whole_pass.py: #5983's named result, the cause of E9 present and removed in the whole pass. A prefill pass in graph order with a wait of `us` after the experts (`fused_moe_`) of every layer that carries the
prompt's rows, less the same waits alone in one graph, against the pass with none (E9's part A). The waits are of one length and differ only in what the card does until the constant 100 MHz clock runs out:
  idle   one wave spins on the clock, every other compute unit idles (E9's wait, a rank waiting at the exchange)
  l2     every compute unit reads a buffer that fits L2: the memory path stays awake (the cause removed)
  cores  every compute unit runs float arithmetic in its registers, no memory traffic
  hbm    every compute unit reads past L2 and the LLC
The card's core, memory and SOC clocks and its power every 1 ms, averaged over each arm. Not a test and never landed."""
import json, os, re, statistics, subprocess, sys, time

from leaf import FRONTS, HERE, _lib
from fronts import _calibrate, _runner

ROUNDS = int(os.environ.get("SPIKE_ROUNDS", "3"))
WAITS = [float(x) for x in os.environ.get("E16_WAITS", "2500,700,5200").split(",")]


def e16(graph, timed, alone, head):
    import torch

    out, ops, t00, med = os.environ["SPIKE_OUT"], graph.ops, time.time(), statistics.median
    bufs, _, _ = _calibrate(graph)
    base, lib = _runner(graph, bufs), _lib()
    big, small, sink = torch.zeros(int(float(os.environ.get("E15_BIG_GB", "1")) * (1 << 28)), dtype=torch.float32, device="cuda"), torch.zeros(1 << 19, dtype=torch.float32, device="cuda"), torch.zeros(1, device="cuda")
    blocks = torch.cuda.get_device_properties(0).multi_processor_count * 4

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

    def T(units, warm=1, reps=5, tag=None):
        calls = [({"unit": u}, graph.snap) for u in [None, *units]]
        a = time.monotonic()
        ns = med(ops._replay(run, calls, graph.flush, graph.capture, warm, reps)) * len(calls)
        if tag: marks.append((tag, a, time.monotonic()))
        return ns

    def save(r):
        with open(out, "a") as f: f.write(json.dumps(head | {"experiment": "E16", "at": time.time()} | r) + "\n")

    def say(*a): print(f"E16 +{time.time() - t00:4.0f}s", *a, flush=True)

    try:
        at = {i for i, u in enumerate(timed) if isinstance(u, tuple) and re.search("fused_moe_", alone[u[0]][0]) and alone[u[0]][1] > 20_000}
        say(head["shape"], "units", len(timed), "layers with a wait", len(at))
        rows = {}
        for r in range(ROUNDS):
            rows.setdefault("none", []).append(T(timed, tag="none") - T([]))
            for us in WAITS:
                for k in (FRONTS if r % 2 == 0 else reversed(FRONTS)):  # the arms' order turned every round
                    w = {"front": (k, us)}
                    a = [x for i, u in enumerate(timed) for x in ((u, w) if i in at else (u,))]
                    rows.setdefault(f"{k}/{us:.0f}", []).append(T(a, tag=f"{k}/{us:.0f}") - T([w] * len(at)))
        rows["none"].append(T(timed, tag="none") - T([]))
        save({"part": "pass", "layers": len(at), "rows": rows})
        p = med(rows["none"])
        say(f"the pass {p / 1e6:.2f} ms", [round(x / 1e6, 2) for x in rows["none"]])
        for k, v in rows.items():
            if k != "none": say(f"wait {k:12s} {(med(v) - p) / 1e6:+6.2f} ms a pass, {med(v) / p - 1:+.1%}", [round((x - p) / 1e6, 2) for x in v])
    finally:
        probe.kill()
        samples = [l.split() for l in open(clk) if not l.startswith("#")]
        acc = {}
        for tag, a, b in marks:
            for r in samples:
                if len(r) > 6 and a <= float(r[0]) <= b: acc.setdefault(tag, []).append([float(v) for v in r[1:6]])
        clocks = {tag: [round(sum(c) / len(c), 1) for c in zip(*v)] for tag, v in acc.items()}
        save({"part": "clocks", "of": ["sclk_mhz", "watts", "mclk_mhz", "fclk_mhz", "socclk_mhz"], "rows": clocks})
        for tag, v in clocks.items(): say(f"clocks {tag:14s} sclk {v[0]:7.1f} MHz, {v[1]:6.1f} W, mclk {v[2]:6.1f}, socclk {v[4]:6.1f}")
