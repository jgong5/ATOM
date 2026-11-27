#!/usr/bin/env python3
"""store_compact.py: the Store plan's compaction pass (agx_run.sh, AGX_STORE_COMPACT=1), host python3 only, no root.

  store_compact.py drive --probe HOST=probe.json ... --pool-gib G --pools N [--reserve-gib R] [--margin-gib M]
                         [--cap-s S] [--harness H]
On node A after the node probes (each taken after its own-file page-cache drop): the plan needs N x G GiB of free
2 MiB blocks over the nodes' NUMA nodes (store_plan.py sizes the per_nic pools from them). When the probes' big blocks
already hold N x G + M, nothing runs. When their free memory less the reserve R a NUMA node cannot hold it even
compacted, it refuses at once (exit 4). Otherwise every NUMA node of every host is compacted at once, each for its
share of the need (its free less R, in proportion, plus M over the nodes): `remote` over ssh, which faults that much
as transparent huge pages bound to the node and frees it, so the kernel builds the 2 MiB blocks the owners pin next
(compact_huge_pages.py's mechanism, store.sh's pass). Each reports its huge GiB every 5 s; once the sum of each node's
huge GiB plus its rate to the cap S (default 420) can no longer reach the need, all stop and it refuses (exit 4); all
stop at S. Exit 0 otherwise: agx_run.sh then probes again (no drop) and plans from those. --dry: the decision and
the targets only.

  store_compact.py remote NODE GIB [CAP_S]
On a host: bind to NUMA node NODE (CPUs and MPOL_BIND), fault GIB GiB under MADV_HUGEPAGE in 1 GiB steps, printing
{"node", "faulted_gib", "huge_gib", "s"} lines every 5 s and at the end, then free it. It stops at the next step on
SIGTERM, when its stdin closes (the driver's ssh went: nothing is left holding memory), or past CAP_S + 30 s.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time

GIB = 1 << 30
HUGE_PAGE = 2 << 20
PROT_READ_WRITE = 0x1 | 0x2
MAP_PRIVATE_ANONYMOUS = 0x02 | 0x20
MADV_HUGEPAGE = 14
MPOL_BIND = 2
SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}
ULONG_BITS = ctypes.sizeof(ctypes.c_ulong) * 8
SMAPS_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) ")


def parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def bind(node: int) -> None:
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        cpus = parse_cpulist(f.read()) & os.sched_getaffinity(0)
    if cpus:
        os.sched_setaffinity(0, cpus)
    words = node // ULONG_BITS + 1
    mask = (ctypes.c_ulong * words)()
    mask[node // ULONG_BITS] = 1 << (node % ULONG_BITS)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(SET_MEMPOLICY[platform.machine()], MPOL_BIND, mask, ctypes.c_ulong(words * ULONG_BITS + 1)) != 0:
        raise SystemExit(f"store_compact: set_mempolicy(node {node}) failed: {os.strerror(ctypes.get_errno())}")


def huge_bytes(start: int, end: int) -> int:
    total, inside = 0, False
    with open("/proc/self/smaps", "rb") as f:
        for raw in f:
            line = raw.decode("ascii", "replace")
            h = SMAPS_HEADER.match(line)
            if h:
                inside = int(h.group(1), 16) < end and int(h.group(2), 16) > start
            elif inside and line.startswith("AnonHugePages:"):
                total += int(line.split()[1]) * 1024
    return total


def remote(node: int, gib: float, cap_s: float) -> int:
    bind(node)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    def watch_stdin() -> None:
        try:
            while sys.stdin.read(1):
                pass
        except Exception:  # noqa: BLE001
            pass
        stop.append(1)

    threading.Thread(target=watch_stdin, daemon=True).start()
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    size = int(gib * GIB) // HUGE_PAGE * HUGE_PAGE
    base = libc.mmap(None, size + HUGE_PAGE, PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS, -1, 0)
    if base in (None, ctypes.c_void_p(-1).value):
        raise SystemExit(f"store_compact: mmap of {gib:g} GiB failed")
    began = last = time.monotonic()
    done = 0
    try:
        start = (base + HUGE_PAGE - 1) & ~(HUGE_PAGE - 1)
        if libc.madvise(start, size, MADV_HUGEPAGE) != 0:
            raise SystemExit("store_compact: madvise(MADV_HUGEPAGE) failed")
        pages = (ctypes.c_char * size).from_address(start)

        def report() -> None:
            print(json.dumps({"node": node, "faulted_gib": round(done / GIB, 1),
                              "huge_gib": round(huge_bytes(start, start + done) / GIB, 1),
                              "s": round(time.monotonic() - began, 1)}), flush=True)

        step = GIB // HUGE_PAGE * HUGE_PAGE
        while done < size and not stop and time.monotonic() - began < cap_s + 30:
            end = min(size, done + step)
            for off in range(done, end, HUGE_PAGE):
                pages[off] = b"\1"
            done = end
            if time.monotonic() - last >= 5:
                report(); last = time.monotonic()
        report()
    finally:
        libc.munmap(base, size + HUGE_PAGE)
    return 0


def drive(a) -> int:
    probes = {}
    for w in a.probe:
        host, _, path = w.partition("=")
        with open(path) as f:
            probes[host] = json.load(f)["numa"]
    need = a.pool_gib * a.pools
    room = {(h, int(n)): max(0.0, m["free_gib"] - a.reserve_gib) for h, numa in probes.items() for n, m in numa.items()}
    big = {(h, int(n)): m["big_free_gib"] for h, numa in probes.items() for n, m in numa.items()}
    say = lambda s: print(f"[store-compact] {s}", flush=True)  # noqa: E731
    say(f"need {need:.0f} GiB of 2 MiB blocks (+{a.margin_gib:.0f}); big now {sum(big.values()):.0f}; "
        f"free less {a.reserve_gib:.0f} reserve a NUMA node: " + ", ".join(f"{h}/{n} {v:.0f}" for (h, n), v in sorted(room.items())))
    if sum(big.values()) >= need + a.margin_gib:
        say("the big blocks already hold the plan: no compaction"); return 0
    if sum(room.values()) < need + a.margin_gib:
        say(f"REFUSE: free less the reserve, {sum(room.values()):.0f} GiB, cannot hold {need + a.margin_gib:.0f} even compacted"); return 4
    total = sum(room.values())
    target = {k: min(v, v / total * (need + a.margin_gib) + a.margin_gib / len(room)) for k, v in room.items()}
    if a.dry:
        say("dry run: would compact " + ", ".join(f"{h}/{n} {g:.0f} GiB" for (h, n), g in sorted(target.items())) + f", all at once, cap {a.cap_s:.0f} s")
        return 0
    procs, got, rate = {}, {k: 0.0 for k in target}, {k: 0.0 for k in target}
    lock = threading.Lock()
    began = time.monotonic()

    def read(k, p):
        for line in p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            with lock:
                got[k] = d["huge_gib"]
                rate[k] = d["huge_gib"] / max(d["s"], 1e-3)
    for (h, n), gib in target.items():
        cmd = ["ssh", "-o", "BatchMode=yes", h, f"exec python3 {a.harness}/bin/store_compact.py remote {n} {gib:.1f} {a.cap_s:.0f}"]
        procs[(h, n)] = p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        threading.Thread(target=read, args=((h, n), p), daemon=True).start()
    say("compacting " + ", ".join(f"{h}/{n} {g:.0f} GiB" for (h, n), g in sorted(target.items())) + f", all at once, cap {a.cap_s:.0f} s")
    rc = 0
    while True:
        time.sleep(5)
        el = time.monotonic() - began
        with lock:
            reach = sum(min(target[k], got[k] + rate[k] * max(0.0, a.cap_s - el)) for k in target)
            have = sum(got.values())
        if all(p.poll() is not None for p in procs.values()):
            say(f"all done in {el:.0f} s: {have:.0f} GiB came as huge pages"); break
        if el >= 30 and reach < need:
            say(f"REFUSE at {el:.0f} s: {have:.0f} GiB huge so far, at most {reach:.0f} by the cap, under {need:.0f}"); rc = 4; break
        if el >= a.cap_s:
            say(f"cap {a.cap_s:.0f} s reached: {have:.0f} GiB huge"); break
    for (h, n), p in procs.items():
        if p.poll() is None:
            # Closing its stdin stops the remote at its next 1 GiB step; it frees what it faulted and exits.
            try:
                p.stdin.close()
            except OSError:
                pass
    for p in procs.values():
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    say("per node: " + ", ".join(f"{h}/{n} {got[(h, n)]:.0f}/{target[(h, n)]:.0f} GiB" for (h, n) in sorted(target)))
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("remote"); r.add_argument("node", type=int); r.add_argument("gib", type=float)
    r.add_argument("cap_s", type=float, nargs="?", default=420)
    d = sub.add_parser("drive")
    d.add_argument("--probe", action="append", required=True)
    d.add_argument("--pool-gib", type=float, required=True); d.add_argument("--pools", type=int, default=4)
    d.add_argument("--reserve-gib", type=float, default=128); d.add_argument("--margin-gib", type=float, default=64)
    d.add_argument("--cap-s", type=float, default=420)
    d.add_argument("--dry", action="store_true", help="the decision and the targets only; nothing is compacted")
    d.add_argument("--harness", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()
    return remote(a.node, a.gib, a.cap_s) if a.mode == "remote" else drive(a)


if __name__ == "__main__":
    sys.exit(main())
