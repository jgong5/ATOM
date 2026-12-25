# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""beside.py MON.jsonl CRIT.json...: what ran beside each traced run (jgong5/ATOM#5855, stdlib only). Over each run's
aiperf window, by phase, from mon5855.py's rows: the busy cores on the lanes' socket outside the lanes, and on each
socket (mean and max), the NVMe's read MB/s (mean and max), and the seconds of the phase with reads above READ_MBPS
(default 200), a neighbour loading weights."""

import json
import sys

READ_MBPS = 200.0


def mean(rows, key):
    return sum(x[key] for x in rows) / len(rows)


def main(argv):
    with open(argv[1]) as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    for path in argv[2:]:
        with open(path) as fh:
            W = json.load(fh)["window"]
        spans = (
            ("warmup", W["warmup"], W["profiling"]),
            ("profiling", W["profiling"], W["end"]),
        )
        for ph, a, b in spans:
            r = [x for x in rows if a <= x["t"] <= b]
            if not r:
                print(f"{path} {ph}: no monitor rows")
                continue
            heavy = sum(5.0 for x in r if x["read_MBps"] > READ_MBPS)
            print(
                f"{path} {ph} ({b - a:.0f} s): beside the lanes on their socket {mean(r, 'outside_lanes'):.2f} mean / "
                f"{max(x['outside_lanes'] for x in r):.2f} max busy cores; socket 0 {mean(r, 'socket0'):.2f} / "
                f"{max(x['socket0'] for x in r):.2f}; socket 1 {mean(r, 'socket1'):.2f} / "
                f"{max(x['socket1'] for x in r):.2f}; NVMe read {mean(r, 'read_MBps'):.0f} / "
                f"{max(x['read_MBps'] for x in r):.0f} MB/s, above {READ_MBPS:.0f} MB/s for {heavy:.0f} s"
            )


if __name__ == "__main__":
    main(sys.argv)
