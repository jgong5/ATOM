# SPDX-License-Identifier: MIT
"""quiet.py SOCKET_CPUS MINE [SECONDS]: busy cores on SOCKET_CPUS outside MINE (our lanes, their siblings and our
housekeeping CPUs) over SECONDS (default 30), from /proc/stat: #5824's chain_lane.sh look, which held each timed run
until the socket outside its lane showed at most 0.5 busy cores. Prints the figure (stdlib only).
"""

import sys
import time


def cpus(spec):
    out = set()
    for part in filter(None, spec.split(",")):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def snap():
    d = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                p = line.split()
                v = list(map(int, p[1:9]))
                d[int(p[0][3:])] = (sum(v), v[3] + v[4])
    return d


sock, mine = cpus(sys.argv[1]), cpus(sys.argv[2])
a = snap()
time.sleep(float(sys.argv[3]) if len(sys.argv) > 3 else 30)
b = snap()
print(
    f"{sum(1 - (b[c][1] - a[c][1]) / max(b[c][0] - a[c][0], 1) for c in sock - mine if c in a and c in b):.2f}"
)
