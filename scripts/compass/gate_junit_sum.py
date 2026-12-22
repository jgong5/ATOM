# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sum the per-process --junitxml files of one gate_cpu.sh run.

gate_cpu.sh writes a caller's --junitxml=<path> for its first rest process
and <path>.shard<k>, <path>.rest<k>, <path>.alone<k> and <path>.compile for
the others. Run the gate with `--junitxml=<path> -o junit_family=xunit1`, so
each test case names its file, then:

    python3 scripts/compass/gate_junit_sum.py <path> [--table T] [--top N] [--all]

It prints, per process, the tests and files it ran, its session wall (the
junit suite time, which starts before collection), the seconds inside its
test cases (setup, call and teardown), the difference (collection and
session overhead) and the seconds the durations table T priced its files
at; then the compass shards' and rest processes' spread, the N slowest
files with their process, and the files T does not list.
"""

import argparse
import glob
import os
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


def label(base, path):
    suffix = path[len(base) :]
    return suffix.lstrip(".") or "rest1"


def read_table(path):
    table = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and not parts[0].startswith("#"):
                table[parts[1]] = float(parts[0])
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("junit", help="the --junitxml path given to gate_cpu.sh")
    ap.add_argument("--table", default="scripts/compass/cpu_gate_durations.txt")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--all", action="store_true", help="print every file")
    a = ap.parse_args()
    table = read_table(a.table)
    paths = sorted(p for p in glob.glob(glob.escape(a.junit) + "*") if p != a.junit)
    paths = ([a.junit] if os.path.exists(a.junit) else []) + paths
    if not paths:
        sys.exit(f"no junit file at {a.junit}*")
    file_s = defaultdict(float)
    file_proc = {}
    procs = []
    for path in paths:
        name = label(a.junit, path)
        suite = ET.parse(path).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        tests_s, files = 0.0, set()
        n = 0
        for c in suite.iter("testcase"):
            f = c.get("file")
            if f is None:
                sys.exit(
                    f"{path}: a testcase has no file; run with -o junit_family=xunit1"
                )
            t = float(c.get("time", 0))
            n += 1
            tests_s += t
            file_s[f] += t
            files.add(f)
            file_proc.setdefault(f, name)
        wall = float(suite.get("time"))
        priced = sum(table.get(f, 0.0) for f in files)
        procs.append(
            (name, n, len(files), wall, tests_s, priced, suite.get("timestamp"))
        )

    print(
        f"{'process':<9} {'tests':>6} {'files':>5} {'wall_s':>8} {'tests_s':>8} {'outside_s':>9} {'table_s':>8}  start"
    )
    for name, n, nf, wall, tests_s, priced, ts in procs:
        print(
            f"{name:<9} {n:>6} {nf:>5} {wall:>8.1f} {tests_s:>8.1f} {wall - tests_s:>9.1f} {priced:>8.1f}  {ts}"
        )
    for kind in ("shard", "rest"):
        walls = [(p[3], p[0]) for p in procs if p[0].startswith(kind)]
        if walls:
            mean = statistics.mean(w for w, _ in walls)
            hi, lo = max(walls), min(walls)
            print(
                f"{kind}: n={len(walls)} mean={mean:.1f} max={hi[0]:.1f} ({hi[1]}) "
                f"min={lo[0]:.1f} ({lo[1]}) max/mean={hi[0] / mean:.2f}"
            )

    ranked = sorted(file_s.items(), key=lambda kv: -kv[1])
    print(
        f"\n{'all' if a.all else f'{a.top} slowest'} files: seconds, table seconds, process, file"
    )
    for f, s in ranked if a.all else ranked[: a.top]:
        priced = f"{table[f]:.1f}" if f in table else "-"
        print(f"{s:>8.1f} {priced:>8} {file_proc[f]:<9} {f}")
    missing = [(f, s) for f, s in ranked if f not in table]
    print(
        f"\nnot in {a.table}: {len(missing)} files, {sum(s for _, s in missing):.1f} s"
    )
    for f, s in missing:
        print(f"{s:>8.1f} {file_proc[f]:<9} {f}")


if __name__ == "__main__":
    main()
