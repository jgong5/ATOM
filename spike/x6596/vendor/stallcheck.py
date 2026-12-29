# SPDX-License-Identifier: MIT
"""A host's all-core stall check before a real (owner, 2026-12-25): node 43 stopped every CPU at
once on a fixed period (13 to 19 ms every 0.98 s, 117 to 138 ms every 4.99 s), and every real
recorded there carries it. The owner's jit.py, with an exit status: one process per CPU spins on
the monotonic clock for SECONDS and keeps each gap over 4 ms; a gap every CPU sees within 20 ms of
the others is a whole-host stall.

    python3 stallcheck.py SECONDS [CPU...]

CPUs default to up to eight of this process's allowed CPUs, spread over its set. Exit 0 when no
stall hits every CPU, 4 when one does, 2 on bad arguments. Stdlib only.
"""

import multiprocessing as mp
import os
import sys
import time

GAP_NS = 4_000_000
TOGETHER_S = 0.02


def spin(cpu: int, sec: float, out) -> None:
    os.sched_setaffinity(0, {cpu})
    t = time.monotonic_ns()
    end = t + int(sec * 1e9)
    gaps = []
    while t < end:
        n = time.monotonic_ns()
        if n - t > GAP_NS:
            gaps.append((t / 1e9, (n - t) / 1e6))
        t = n
    out.put((cpu, gaps))


def every_cpu(gaps: dict) -> list:
    """The gaps (start s, length ms) of the CPU with fewest that every CPU also saw."""
    fewest = min(gaps.values(), key=len)
    return [
        (t, d)
        for t, d in fewest
        if all(any(abs(t - t2) < TOGETHER_S for t2, _ in g) for g in gaps.values())
    ]


def default_cpus(n: int = 8) -> list:
    allowed = sorted(os.sched_getaffinity(0))
    step = max(1, len(allowed) // n)
    return allowed[::step][:n]


def main(argv: list) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    sec = float(argv[0])
    cpus = [int(c) for c in argv[1:]] or default_cpus()
    q = mp.Queue()
    procs = [mp.Process(target=spin, args=(c, sec, q)) for c in cpus]
    for p in procs:
        p.start()
    gaps = dict(q.get() for _ in procs)
    for p in procs:
        p.join()
    for c, g in sorted(gaps.items()):
        print(
            f"cpu {c}: {len(g)} gaps over 4 ms: "
            + " ".join(f"{t % 1000:.2f}s+{d:.0f}" for t, d in g[:24])
        )
    stalls = every_cpu(gaps)
    print(
        f"stall check {sec:.0f} s on cpus {cpus}: seen on every CPU:",
        [f"{t % 1000:.2f}s+{d:.0f}ms" for t, d in stalls],
    )
    return 4 if stalls else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
