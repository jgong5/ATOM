#!/usr/bin/env python3
"""store_compact.py: the Store plan's compaction pass (agx_run.sh, AGX_STORE_COMPACT=1), host python3 only, no root.

  store_compact.py drive --probe HOST=probe.json ... --plan "<store_plan.py args but the probes>" --pool-gib G --pools N
                         [--reserve-gib R] [--cap-s S] [--harness H] [--dry]
On node A after the node probes (each taken after its own-file page-cache drop). Every decision is store_plan.py's own
arithmetic (the harness's, beside this file: role caps, reserves, file share, thp share, 64 GiB units), run on the
probes with each NUMA node's free 2 MiB blocks set to a candidate. When it places the plan now, nothing runs. When it
refuses even with every NUMA node compacted to its free memory less the reserve R (never past it: what lies beyond is
other users' page cache), it refuses at once (exit 4). Otherwise the targets are the fewest GiB the planner still
accepts (lowered from those ceilings in 64 GiB units, the largest compaction first, then one unit back as a margin);
every NUMA node with a target over its blocks is compacted at once (`remote` over ssh: fault and free under
MADV_HUGEPAGE bound to the node, kit store.sh's pass, no root). Every 15 s from 30 s on, the planner on the blocks
each node will reach by the cap S (default 420) at its rate: a refusal stops them all (exit 4); at the end, the planner
on what came. Exit 0: agx_run.sh then probes again (no drop) and plans from those. --dry: the decision and the targets.

  store_compact.py remote NODE GIB [CAP_S]
On a host: bind to NUMA node NODE (CPUs and MPOL_BIND), fault GIB GiB under MADV_HUGEPAGE in 1 GiB steps, printing
{"node", "faulted_gib", "huge_gib", "s"} lines every 5 s and at the end, then free it. It stops at the next step on
SIGTERM, when its stdin closes (the driver's ssh went: nothing is left holding memory), or past CAP_S + 30 s.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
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


def planner(a, probes_raw: dict, big: dict) -> tuple[bool, str]:
    """store_plan.py itself (the harness's, beside this file) on the probes with each NUMA node's big_free_gib set to
    `big`: (it places the plan, its message). The planner's own arithmetic: caps by role, reserves, file share, thp
    share, 64 GiB units."""
    import tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        args = []
        for i, (host, probe) in enumerate(probes_raw.items()):
            q = json.loads(json.dumps(probe))
            for n, m in q["numa"].items():
                m["big_free_gib"] = round(big[(host, int(n))], 1)
            path = os.path.join(tmp, f"probe{i}.json")
            with open(path, "w") as f:
                json.dump(q, f)
            args += ["--probe", f"{host}={path}"]
        r = subprocess.run([sys.executable, os.path.join(here, "store_plan.py"), *a.plan.split(), *args],
                           capture_output=True, text=True)
    if r.returncode == 0:
        return True, f"placed: {json.loads(r.stdout)['total_gib']} GiB"
    return False, (r.stderr.strip().splitlines() or ["refused"])[-1]


def capacity(a, probes_raw: dict, big: dict) -> str:
    """The planner's most GiB a pool on `big` (its refusal of a pool too large to place names it)."""
    import types
    b = types.SimpleNamespace(plan=re.sub(r"--pool-gib\s+\S+", "--pool-gib 99999", a.plan))
    ok, msg = planner(b, probes_raw, big)
    m = re.search(r"at most (\d+) GiB a pool", msg)
    return m.group(1) if m else msg


def drive(a) -> int:
    probes_raw = {}
    for w in a.probe:
        host, _, path = w.partition("=")
        with open(path) as f:
            probes_raw[host] = json.load(f)
    probes = {h: p["numa"] for h, p in probes_raw.items()}
    need = a.pool_gib * a.pools
    say = lambda s: print(f"[store-compact] {s}", flush=True)  # noqa: E731
    big = {(h, int(n)): m["big_free_gib"] for h, numa in probes.items() for n, m in numa.items()}
    # Never past free less the reserve: what is beyond is other users' page cache (not ours to evict).
    ceil = {(h, int(n)): max(m["big_free_gib"], m["free_gib"] - a.reserve_gib) for h, numa in probes.items() for n, m in numa.items()}
    fmt = lambda g: ", ".join(f"{h.split('-')[-1]}/{n} {v:.0f}" for (h, n), v in sorted(g.items()))  # noqa: E731
    say(f"need {a.pools} x {a.pool_gib:.0f} GiB; big now {fmt(big)}; free less {a.reserve_gib:.0f} {fmt(ceil)}")
    ok, msg = planner(a, probes_raw, big)
    if ok:
        say(f"the plan holds now ({msg}): no compaction"); return 0
    say(f"the plan now: {msg}")
    ok, msg = planner(a, probes_raw, ceil)
    if not ok:
        say(f"REFUSE: even compacted to free less the reserve the plan refuses: {msg}"); return 4
    # The fewest GiB to compact: from the full ceilings, lower each NUMA node in 64 GiB units (the largest compaction
    # first) while the planner still places the plan, then one unit back where there is room (a margin).
    say(f"capacity at full compaction: {capacity(a, probes_raw, ceil)} GiB a pool")
    target = dict(ceil)
    unit = 64.0
    changed = True
    while changed:
        changed = False
        for k in sorted(target, key=lambda k: big[k] - target[k]):
            if target[k] <= big[k]:
                continue
            trial = dict(target); trial[k] = max(big[k], target[k] - unit)
            if planner(a, probes_raw, trial)[0]:
                target, changed = trial, True
    # One unit of margin on each NUMA node the plan binds on (lowering it a unit would refuse), where there is room.
    for k in list(target):
        if target[k] > big[k]:
            trial = dict(target); trial[k] = max(big[k], target[k] - unit)
            if not planner(a, probes_raw, trial)[0]:
                target[k] = min(ceil[k], target[k] + unit)
    say(f"targets (planner-checked, a {unit:.0f} GiB unit of margin where it binds): {fmt(target)}; {planner(a, probes_raw, target)[1]}")
    if a.dry:
        say(f"dry run: would compact {fmt({k: v for k, v in target.items() if v > big[k]})}, all at once, cap {a.cap_s:.0f} s")
        return 0
    target = {k: v for k, v in target.items() if v > big[k]}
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
            proj = dict(big)
            for k in target:
                proj[k] = max(big[k], min(target[k], got[k] + rate[k] * max(0.0, a.cap_s - el)))
            have = sum(got.values())
        reach_ok = planner(a, probes_raw, proj)[0] if el >= 30 and int(el) % 15 < 5 else True
        if all(p.poll() is not None for p in procs.values()):
            say(f"all done in {el:.0f} s: {have:.0f} GiB came as huge pages"); break
        if not reach_ok:
            say(f"REFUSE at {el:.0f} s: at these rates the plan would still refuse by the cap: {planner(a, probes_raw, proj)[1]}"); rc = 4; break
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
    if rc == 0:
        final = {k: max(big[k], got.get(k, 0.0)) for k in big}
        ok, msg = planner(a, probes_raw, final)
        say(f"the plan on what came: {msg}")
        if not ok:
            say("REFUSE: compaction did not bring the plan in by the cap"); rc = 4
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
    d.add_argument("--plan", required=True, help="store_plan.py's arguments but the probes (--topo --pools --cap-* --pool-gib)")
    d.add_argument("--harness", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()
    return remote(a.node, a.gib, a.cap_s) if a.mode == "remote" else drive(a)


if __name__ == "__main__":
    sys.exit(main())
