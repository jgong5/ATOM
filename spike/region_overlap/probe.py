"""probe.py: #6614, never landed. #5587's region_bench.py (its t_add graph:
40 regions, each 14 adds of 8 MiB, a fork, 8 adds on the launch stream beside
4 sleeps of 3 us on a side stream, a join; replayed on the null stream after a
20 ms sleep), and the same with each way DeepSeek-V4.1's pass in `measure ops
--fork-join` differs changed alone, then all four:

  main     the main branch 8 adds as long in all as rung 1's main branch
           alone in the bench (--main-us), not 8 of 8 MiB
  side     one sleep as long as the four, as the bench's slept branch is
  between  --between adds between a join and the next fork, not 14: the
           kernels a region of the bench's one-stream twin holds, less the 8
  replay   replayed as the bench replays a pass: after a read of 512 MiB (its
           flush, 2 x the 256 MiB last-level cache), the host then idle 0.1 x
           the replay, not after a 20 ms sleep

Each forked graph is built --builds times and every graph kept alive, so each
build's side stream takes the next hardware queue (HIP gives each graph's
parallel stream the least-used one); --log replays each graph twice, in build
order, for HIP's log, and times nothing. Per region: (forked - twin) / 40,
the twin the same variant's graph with no fork, medians over --repeats
replays, the graphs interleaved ten replays at a time.

    python3 probe.py --out F.json [--builds 4] [--repeats 100]
    python3 probe.py --log
"""

import argparse
import json
import statistics
import sys
import time

import torch

VARIANTS = ("base", "main", "side", "between", "replay", "all")
ADD_MIB, MAIN_ADDS, BETWEEN, SIDE_US, SIDE_SLEEPS = 8, 8, 14, 3.0, 4
FLUSH_MIB, REST = 512, 0.1
KEPT = []  # calibration graphs


def shape(variant, between):
    """(between adds, main-branch add MiB, side sleeps, replay) of `variant`."""
    every = variant == "all"
    return (
        between if every or variant == "between" else BETWEEN,
        "main" if every or variant == "main" else ADD_MIB,
        1 if every or variant == "side" else SIDE_SLEEPS,
        "flush" if every or variant == "replay" else "sleep",
    )


def times(graph, n, how, sleep, flush):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    out = []
    for _ in range(n):
        if how == "sleep":
            torch.cuda._sleep(sleep)
        else:
            flush.max()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)
        out.append(ms * 1000.0)
        if how == "flush":
            time.sleep(ms * REST / 1e3)
    return out


def build(alt, bufs, regions, cfg, forked, cpu):
    n_between, main_mib, n_side, _ = cfg
    small, main = bufs[ADD_MIB], bufs[main_mib]
    side_cycles = int(SIDE_US * SIDE_SLEEPS / n_side * cpu)

    def between():
        for _ in range(n_between):
            small.add_(1.0)

    def branch():
        for _ in range(MAIN_ADDS):
            main.add_(1.0)

    def sides():
        for _ in range(n_side):
            torch.cuda._sleep(side_cycles)

    # warm each kernel on each stream it is captured on
    between()
    branch()
    with torch.cuda.stream(alt):
        sides()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch = torch.cuda.current_stream()
        for _ in range(regions):
            between()
            if forked:
                alt.wait_stream(launch)
            branch()
            if forked:
                with torch.cuda.stream(alt):
                    sides()
                launch.wait_stream(alt)
        torch.cuda._sleep(int(5.0 * cpu))
    return g


def add_us(mib, cpu):
    """One add's us over `mib` MiB of bf16, in a graph of 8, after a 20 ms sleep."""
    buf = torch.zeros(mib << 19, device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    buf.add_(1.0)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(MAIN_ADDS):
            buf.add_(1.0)
    us = (
        statistics.median(times(g, 30, "sleep", int(20000 * cpu), None)[5:]) / MAIN_ADDS
    )
    KEPT.append((g, buf))  # alive, so no later graph reuses its handle in HIP's log
    return us


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--builds", type=int, default=4)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--regions", type=int, default=40)
    p.add_argument("--main-us", type=float, default=130.6)
    p.add_argument("--between", type=int, default=8)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--log", action="store_true")
    a = p.parse_args()
    torch.cuda.init()
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(50):
            torch.cuda._sleep(100_000)
    cpu = 100_000 * 50 / statistics.median(times(g, 30, "sleep", 0, None)[5:])
    KEPT.append(g)
    sleep = int(20000 * cpu)
    # the main variant's add size: the MiB whose 8 adds are --main-us in all
    ladder = [(mib, add_us(mib, cpu)) for mib in (8, 16, 32, 48, 64, 96, 128)]
    want = a.main_us / MAIN_ADDS
    main_mib = min(ladder, key=lambda r: abs(r[1] - want))[0]
    print(
        f"spin {cpu:.1f} cycles/us torch {torch.__version__} hip {torch.version.hip}"
        f" add us by MiB {ladder} main {main_mib} MiB",
        flush=True,
    )
    alt = torch.cuda.Stream()
    bufs = {
        ADD_MIB: torch.zeros(ADD_MIB << 19, device="cuda", dtype=torch.bfloat16),
        "main": torch.zeros(main_mib << 19, device="cuda", dtype=torch.bfloat16),
    }
    flush = torch.empty(FLUSH_MIB << 20, device="cuda", dtype=torch.uint8)
    graphs = []  # (variant, build or "twin", graph), every one kept alive
    for v in a.variants.split(","):
        cfg = shape(v, a.between)
        for b in range(a.builds):
            graphs.append((v, b, build(alt, bufs, a.regions, cfg, True, cpu)))
        graphs.append((v, "twin", build(alt, bufs, a.regions, cfg, False, cpu)))
    print("order:", [(v, b) for v, b, _ in graphs], flush=True)
    if a.log:
        for v, b, gr in graphs:
            times(gr, 2, shape(v, a.between)[3], sleep, flush)
            print("logged", v, b, flush=True)
        return 0
    samples = {(v, b): [] for v, b, _ in graphs}
    for _ in range(a.repeats // 10):  # interleaved, so drift hits each graph alike
        for v, b, gr in graphs:
            samples[(v, b)] += times(gr, 10, shape(v, a.between)[3], sleep, flush)
    rows = []
    for v, b, _ in graphs:
        if b == "twin":
            continue
        f, t = statistics.median(samples[(v, b)]), statistics.median(
            samples[(v, "twin")]
        )
        tf = sorted(samples[(v, b)])
        row = {
            "variant": v,
            "build": b,
            "shape": shape(v, a.between),
            "forked_us": f,
            "twin_us": t,
            "per_region_us": (f - t) / a.regions,
            "p10_p90_per_region_us": [
                (tf[len(tf) // 10] - t) / a.regions,
                (tf[9 * len(tf) // 10] - t) / a.regions,
            ],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(
                {
                    "cycles_per_us": cpu,
                    "regions": a.regions,
                    "main_mib": main_mib,
                    "add_us_by_mib": ladder,
                    "rows": rows,
                },
                fh,
                indent=1,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
