# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Spike #6039: table.py DIR prints prefill.py's alone.jsonl, and its step*.jsonl where there are any."""
import collections, glob, heapq, json, statistics, sys

DIR, TILE = sys.argv[1], 512


def finish(heads, lens, empty):
    """When the last workgroup of a (heads, requests, tiles) launch ends, one workgroup to a compute unit, each unit of shader engine
    i % 16 taking its engine's next. A workgroup takes one early and one late tile, so a request's groups weigh alike: its row count."""
    free, rows = [[0] * 5 for _ in range(16)], [*lens] + [0] * empty
    for i in range(heads * len(rows) * -(-max(rows) // TILE)):
        r, t = i // heads % len(rows), i // heads // len(rows)
        if t < -(-rows[r] // TILE): heapq.heapreplace(free[i % 16], free[i % 16][0] + rows[r])
    return max(map(max, free))


def read(pattern):
    """{key: times} of the launches with no queue stop, and how many had one."""
    kept, stops = collections.defaultdict(list), 0
    for f in sorted(glob.glob(f"{DIR}/{pattern}")):
        for *key, ms, stop in map(json.loads, open(f)):
            if stop: stops += 1
            else: kept[json.dumps(key)].append(ms)
    return {tuple(tuple(x) if isinstance(x, list) else x for x in json.loads(k)): v for k, v in kept.items()}, stops


def spread(v):
    q = statistics.quantiles(v, n=4)
    return f"{statistics.median(v):7.2f} ({q[0]:.2f}-{q[2]:.2f})"


alone, stops = read("alone.jsonl")
print(f"attention alone, ms, median (quartiles); {stops} launches dropped for a queue stop\nheads x dim, prompts | as ATOM calls it | with an empty request | ratio | ratio by engine and compute unit")
for heads, dim, mix, empty in sorted(alone, key=lambda k: (k[1], k[0], len(k[2]), k[2])):
    if not empty:
        a, b = alone[heads, dim, mix, 0], alone[heads, dim, mix, 1]
        guess = f"{finish(heads, mix, 0) / finish(heads, mix, 1):.3f}" if dim == 128 else ""
        print(f"{heads:2} x {dim} {str(list(mix)):50} | {spread(a)} | {spread(b)} | {statistics.median(a) / statistics.median(b):.3f} | {guess}")

steps, stops = read("step*.jsonl")
if steps:
    every, odd = sorted({k[0] for k in steps}, key=len, reverse=True)
    print(f"\nwhole prefill step, ms; {stops} dropped\nprompts | capture sizes {every} | {odd} | difference, share of the step | 36 x attention alone")
    for mix in sorted({k[1] for k in steps}, key=lambda m: (len(m), m)):
        a, b = steps[every, mix], steps[odd, mix]
        x, y = statistics.median(a), statistics.median(b)
        lost = 36 * (statistics.median(alone[8, 128, mix, 0]) - statistics.median(alone[8, 128, mix, 1]))
        print(f"{str(list(mix)):50} | {spread(a)} | {spread(b)} | {x - y:6.2f} {(x - y) / y:+.1%} | {lost if len(mix) % 2 == 0 else 0:6.2f}")
