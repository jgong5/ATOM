# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""mon5855.py OUT LANES [PERIOD_S]: every PERIOD_S (default 5) seconds one JSON line to OUT: the busy cores on each
socket of a 2 x 64-core node (socket 0: CPUs 0-63 and 128-191, socket 1: 64-127 and 192-255), those outside LANES
(a CPU list, the traced lanes' CPUs and siblings) on the lanes' socket, and the node's NVMe read and write MB/s
(/proc/diskstats). jgong5/ATOM#5855: a neighbour's load beside the traces, stdlib only.
"""

import json
import sys
import time


def cpus(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def stat():
    d = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if line.startswith("cpu") and line[3].isdigit():
                p = line.split()
                d[int(p[0][3:])] = (sum(map(int, p[1:])), int(p[4]) + int(p[5]))
    return d


def disk():
    r = w = 0
    with open("/proc/diskstats") as fh:
        for line in fh:
            p = line.split()
            if (
                p[2].startswith("nvme") and "p" not in p[2][4:]
            ):  # whole devices, not partitions
                r, w = r + int(p[5]), w + int(p[9])
    return r * 512, w * 512


def busy(a, b, cs):
    """Busy cores among `cs` between /proc/stat snapshots `a` and `b`."""
    return sum(
        1 - (b[c][1] - a[c][1]) / max(b[c][0] - a[c][0], 1)
        for c in cs
        if c in a and c in b
    )


def main(argv):
    out, lanes = argv[1], cpus(argv[2])
    period = float(argv[3]) if len(argv) > 3 else 5.0
    s0 = cpus("0-63,128-191")
    s1 = cpus("64-127,192-255")
    own = s0 if len(lanes & s0) >= len(lanes & s1) else s1  # the lanes' socket
    a, da, ta = stat(), disk(), time.time()
    with open(out, "a", buffering=1) as fh:
        while True:
            time.sleep(period)
            b, db, tb = stat(), disk(), time.time()

            dt = tb - ta
            fh.write(
                json.dumps(
                    {
                        "t": round(tb, 1),
                        "socket0": round(busy(a, b, s0), 2),
                        "socket1": round(busy(a, b, s1), 2),
                        "outside_lanes": round(busy(a, b, own - lanes), 2),
                        "read_MBps": round((db[0] - da[0]) / dt / 1e6, 1),
                        "write_MBps": round((db[1] - da[1]) / dt / 1e6, 1),
                    }
                )
                + "\n"
            )
            a, da, ta = b, db, tb


if __name__ == "__main__":
    main(sys.argv)
