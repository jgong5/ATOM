#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the cell B Mooncake Store from host memory (no GPU), as a prefill worker's Store client uses it.

    store_check.py [--empty-only] [--want-bytes N] [--requesters rdma4,rdma0,rdma5] [--objects 64] [--mib 3]

Reads the master's metrics (STORE_* from store.conf, passed in the environment):
  capacity  master_total_capacity_bytes >= --want-gib (the owners' mounted capacity);
  empty     master_key_count == 0 and no segment allocated, and the taint marker (atomkv/store-tainted) absent.
Then, unless --empty-only: one client per requester NIC, set up as ATOM's MooncakeStoreClient (global segment 0,
local buffer 0, rdma, one NIC), each registers a host buffer (memory registration); the first puts --objects
objects of --mib MiB (batch_put_from, one group, as a chunk's ranks are grouped), every client gets them back
(batch_get_into: a cross-NIC get from each other NIC) and compares the bytes; then the objects are removed and the
Store is empty again. Exit 0 only when every check holds. Run in the Store container (store_check.sh).
"""

import argparse
import ctypes
import mmap
import os
import secrets
import sys
import time
import urllib.request
from pathlib import Path

from mooncake.store import MooncakeDistributedStore, ReplicateConfig

E = os.environ
TAINT = "atomkv/store-tainted"


def metrics() -> dict:
    url = f"http://{E['STORE_IP']}:{E['STORE_METRICS_PORT']}/metrics"
    out = {}
    for line in urllib.request.urlopen(url, timeout=5).read().decode().splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            try:
                out[name] = float(value)
            except ValueError:
                pass
    return out


def client(nic: str) -> MooncakeDistributedStore:
    s = MooncakeDistributedStore()
    rc = s.setup(E["STORE_IP"], E["STORE_METADATA"], 0, 0, "rdma", nic, E["STORE_MASTER"])
    if rc != 0:
        raise SystemExit(f"FAIL setup on {nic}: rc {rc}")
    return s


def buffer(nbytes: int):
    m = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE)
    return m, ctypes.addressof(ctypes.c_char.from_buffer(m))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--empty-only", action="store_true")
    p.add_argument("--retained", action="store_true", help="a retained Store: its objects are reported, not refused")
    # x8p16d: cap_mounted beside this script holds the capacity actually mounted when host memory could not take
    # the recipe's (an operator's statement, reported below), and lowers the wanted capacity to it.
    _mounted = Path(__file__).with_name("cap_mounted")
    _want = int(E.get("STORE_CAP_BYTES", 0))
    if _mounted.exists():
        _want = min(_want, int(_mounted.read_text().split()[0]))
        print(f"want lowered to the mounted capacity {_want} B ({_mounted}; recipe {E.get('STORE_CAP_BYTES')} B)")
    p.add_argument("--want-bytes", type=int, default=_want)
    p.add_argument("--requesters", default="rdma4,rdma0,rdma5")
    p.add_argument("--objects", type=int, default=64)
    p.add_argument("--mib", type=float, default=3.0)
    p.add_argument("--reps", type=int, default=3, help="timed repeats after an untimed first transfer")
    p.add_argument("--clear", action="store_true", help="remove every object (force) and exit: test cleanup only")
    a = p.parse_args()
    if a.clear:
        c = client(a.requesters.split(",")[0])
        rc = c.remove_all(True)
        time.sleep(1)
        print(f"remove_all: {rc}; master_key_count {metrics().get('master_key_count', -1):.0f}")
        c.close()
        return 0
    ok = True
    m = metrics()
    cap = m.get("master_total_capacity_bytes", 0)
    allocated = sum(v for k, v in m.items() if k.startswith("segment_allocated_bytes"))
    print(f"capacity: {cap:.0f} B ({cap / 2**30:.2f} GiB) mounted, want {a.want_bytes} B: {'ok' if cap >= a.want_bytes else 'FAIL'}")
    ok &= cap >= a.want_bytes
    keys0 = m.get("master_key_count", -1)
    if a.retained:
        print(f"retained: master_key_count {keys0:.0f}, allocated {allocated:.0f} bytes (compatibility vouched for by the operator)")
    else:
        print(f"empty: master_key_count {keys0:.0f}, allocated {allocated:.0f} bytes: {'ok' if keys0 == 0 and allocated == 0 else 'FAIL'}")
        ok &= keys0 == 0 and allocated == 0
    nics = [n for n in a.requesters.split(",") if n]
    first = client(nics[0])
    tainted = first.is_exist(TAINT)
    print(f"taint marker {TAINT}: {'absent, ok' if tainted == 0 else f'FAIL ({tainted})'}")
    ok &= tainted == 0
    if a.empty_only or not ok:
        print("RESULT " + ("ok" if ok else "FAIL"))
        return 0 if ok else 1
    size = int(a.mib * 2**20) // 4096 * 4096
    n = a.objects
    clients = [first] + [client(x) for x in nics[1:]]
    bufs = []
    for nic, c in zip(nics, clients):
        mem, ptr = buffer(2 * n * size)
        rc = c.register_buffer(ptr, 2 * n * size)
        print(f"register {2 * n * size / 2**20:.0f} MiB of host memory on {nic}: {'ok' if rc == 0 else f'FAIL rc {rc}'}")
        ok &= rc == 0
        bufs.append((mem, ptr))
    data = secrets.token_bytes(n * size)
    bufs[0][0][: n * size] = data
    keys = [f"cellb-check/{os.getpid()}/{i}" for i in range(n)]
    cfg = ReplicateConfig()
    cfg.group_ids = [f"cellb-check/{os.getpid()}/group"] * n
    rates = []
    for r in range(1 + a.reps):  # the first put opens the connections; a key that exists is put again at once
        ks = [f"{k}/r{r}" for k in keys]
        t = time.monotonic()
        codes = first.batch_put_from(ks, [bufs[0][1] + i * size for i in range(n)], [size] * n, cfg)
        dt = time.monotonic() - t
        good = all(int(x) == 0 for x in codes)
        ok &= good
        if r:
            rates.append(n * size / dt / 1e9)
    print(f"put {n} x {size / 2**20:.1f} MiB from {nics[0]}, {1 + a.reps} rounds: {'ok' if good else f'FAIL {sorted(set(map(int, codes)))}'}, GB/s {', '.join(f'{x:.1f}' for x in rates)}")
    ks = [f"{k}/r{a.reps}" for k in keys]
    for nic, c, (mem, ptr) in zip(nics, clients, bufs):
        base, rates, same = n * size, [], True
        for r in range(1 + a.reps):
            mem[base : base + n * size] = bytes(n * size) if r == a.reps else mem[base : base + n * size]
            t = time.monotonic()
            got = c.batch_get_into(ks, [ptr + base + i * size for i in range(n)], [size] * n)
            dt = time.monotonic() - t
            same &= all(int(x) == size for x in got)
            if r:
                rates.append(n * size / dt / 1e9)
        same &= mem[base : base + n * size] == data
        print(f"get {n} objects into {nic}{' (cross-NIC)' if nic != nics[0] else ''}, {1 + a.reps} rounds: {'ok' if same else 'FAIL'}, GB/s {', '.join(f'{x:.1f}' for x in rates)}")
        ok &= same
    time.sleep(11)  # a get leases its keys for 10 s (the master's default_kv_lease_ttl)
    allk = [f"{k}/r{r}" for r in range(1 + a.reps) for k in keys]
    removed = first.batch_remove(allk)
    if not all(int(x) == 0 for x in removed):
        print(f"remove: {sorted(set(map(int, removed)))}, again with force")
        removed = first.batch_remove(allk, True)
    print(f"remove: {'ok' if all(int(x) == 0 for x in removed) else f'FAIL {sorted(set(map(int, removed)))}'}")
    time.sleep(1)
    m = metrics()
    left = m.get("master_key_count", -1)
    print(f"empty again: master_key_count {left:.0f}: {'ok' if left == 0 else 'FAIL'}")
    ok &= left == 0
    for c, (mem, ptr) in zip(clients, bufs):
        c.unregister_buffer(ptr)
        c.close()
    print("RESULT " + ("ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
