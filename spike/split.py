# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""split.py OUT [turns]: vllm_tp1_split.sh's table from the records in OUT.

`turns` prints instead how many turns the first real serve had finished at the last
one the simulated run finished too.

A step is keyed by the tokens computed before it and its tokens. At concurrency 1 it
runs one request, and no two steps of a request share a key.
"""

import ast
import bisect
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
SIM, FIRST, SECOND = out / "first/sim/run1", out / "first/real", out / "second/real"
ROWS = [
    "1 step price",
    "2 host inside a step",
    "3 different batches",
    "4 host between steps",
    "5 frontend and transfer",
    "last: a missing record",
]


def turns(run):
    """Each finished turn in the order sent: its key, TTFT and decode seconds."""
    lines = (run / "artifacts/profile_export.jsonl").read_text().splitlines()
    records = sorted(
        map(json.loads, lines), key=lambda r: r["metadata"]["request_start_ns"]
    )
    found = {}
    for r in records:
        meta, value = r["metadata"], {k: m["value"] for k, m in r["metrics"].items()}
        key = (meta["conversation_id"], meta["turn_index"])
        lengths = (value["input_sequence_length"], value["output_sequence_length"])
        ttft = value["time_to_first_token"] / 1e3
        found[key + lengths] = (ttft, value["request_latency"] / 1e3 - ttft)
    return found


def requests(steps):
    """Splits (context tokens, generation tokens, record) steps where a prompt starts."""
    found, generating = [], True
    for context, generation, record in steps:
        assert bool(context) != bool(generation), "a step runs two requests"
        if context and generating:
            found.append([])
        generating = not context
        found[-1].append((context, generation, record))
    return found


def keyed(key, steps):
    """The steps of a turn by (tokens before, tokens), those of its prompt first."""
    _, _, inputs, outputs = key
    prompt = [s for s in steps if s[0]]
    assert len(steps) - len(prompt) == outputs - 1, f"turn {key}: {len(steps)} steps"
    before, found = inputs - sum(s[0] for s in prompt), {}
    for context, generation, record in steps:
        found[before, context + generation] = record
        before += context + generation
    return found


def simulated():
    """Each request's steps, (start, end) by key."""
    logged = re.findall(r"compass step (\[.*\])", (SIM / "server.log").read_text())
    rows = [line.split() for line in (SIM / "step_table.txt").open()]
    spans = [
        (float(r[1]), float(r[2])) for r in rows if r[0] == "engine" and r[3] == "TAR"
    ]
    assert len(logged) == len(
        spans
    ), f"{len(logged)} logged steps, {len(spans)} in the table"
    found = defaultdict(dict)
    for line, span in zip(logged, spans):
        ((request, tokens, before),) = ast.literal_eval(line)
        found[request][before, tokens] = span
    return list(found.values())


def first():
    """The first serve's requests after its warm-up: elapsed seconds, and each turn's
    (scheduled to first token, first to last)."""
    pattern = (
        r"Iteration\((\d+)\): \d+ context requests, (\d+) context tokens, "
        r"\d+ generation requests, (\d+) generation tokens(?:, iteration elapsed time: ([\d.]+) ms)?"
    )
    logged = {
        int(i): rest
        for i, *rest in re.findall(pattern, (FIRST / "server.log").read_text())
    }
    # An iteration with no line is taken as a decode step; `keyed` stops on any other.
    steps = [logged.get(i, (0, 1, "")) for i in range(max(logged) + 1)]
    steps = [(int(c), int(g), float(ms) / 1e3 if ms else None) for c, g, ms in steps]
    times = [[float(x) for x in line.split()] for line in (FIRST / "times.txt").open()]
    assert all(
        b[0] == a[0] + 1 for a, b in zip(times, times[1:])
    ), "a poll missed a turn"
    spans = [(b[1] - a[1], b[2] - a[2]) for a, b in zip(times, times[1:])]
    return requests(s for s in steps if s[0] or s[1])[int(times[0][0]) :], spans


def second():
    """The second serve's requests: the union of the kernels launched from a step's
    start to the next one's, None where there is none."""
    steps, launched, kernels = [], {}, []
    with gzip.open(out / "trace.json.gz", "rt") as f:
        for e in json.load(f)["traceEvents"]:
            kind = e.get("cat")
            if kind == "user_annotation" and e["name"].startswith("execute_context_"):
                steps.append((e["ts"], *map(int, re.findall(r"\((\d+)\)", e["name"]))))
            elif kind == "cuda_runtime":
                launched[e["args"].get("correlation")] = e["ts"]
            elif kind == "kernel":
                kernels.append((e["ts"], e["dur"], e["args"]["correlation"]))
    steps.sort()
    starts, ends, busy = [s[0] for s in steps], defaultdict(float), {}
    lost = sum(c not in launched for _, _, c in kernels)
    print(f"trace: {len(kernels)} kernels, {lost} with no launch, {len(steps)} steps")
    for start, seconds, correlation in sorted(kernels):
        if correlation in launched:
            i = bisect.bisect_right(starts, launched[correlation]) - 1
            end = start + seconds
            busy[i] = busy.get(i, 0) + max(0, end - max(start, ends[i])) / 1e6
            ends[i] = max(ends[i], end)
    return requests((c, g, busy.get(i)) for i, (_, c, g) in enumerate(steps) if c or g)


sim, real = turns(SIM), turns(FIRST)
if sys.argv[2:] == ["turns"]:
    print(max(i for i, key in enumerate(real, 1) if key in sim))
    sys.exit()
again = turns(SECOND)
matched = [key for key in real if key in sim and key in again]
sim_steps, (first_steps, spans), second_steps = simulated(), first(), second()
elapsed = {k: keyed(k, first_steps[list(real).index(k)]) for k in matched}
known = defaultdict(list)
for key in matched:
    for (before, _), seconds in elapsed[key].items():
        if seconds is not None:
            known[before < key[2]].append(seconds)

table, gap = defaultdict(float), [0.0, 0.0]
missing, count, unmatched = 0.0, defaultdict(int), []
print(f"\n{'turn':>4} {'input':>6} {'output':>6}  simulated TTFT / decode, real, s")
for key in matched:
    inputs = key[2]
    print(
        f"{key[1]:>4} {inputs:>6} {key[3]:>6}  "
        + "   ".join(f"{t:.3f} / {d:.3f}" for t, d in (sim[key], real[key]))
    )
    simulated_step = sim_steps[list(sim).index(key)]
    kernels = keyed(key, second_steps[list(again).index(key)])
    for phase, prefill in enumerate((True, False)):
        ours = {k: s for k, s in simulated_step.items() if (k[0] < inputs) == prefill}
        theirs = {k: s for k, s in elapsed[key].items() if (k[0] < inputs) == prefill}
        ends = [s[1] for s in ours.values()]
        begin = min(s[0] for s in ours.values()) if prefill else first_token
        if prefill:
            first_token = max(ends)
        span, sim_span = spans[list(real).index(key)][phase], max(ends) - begin
        assert (
            0 <= span <= real[key][phase]
        ), f"turn {key}: {span} s scheduled, client {real[key][phase]}"
        gap[phase] += real[key][phase] - sim[key][phase]
        table[5, phase] += real[key][phase] - span - (sim[key][phase] - sim_span)
        table[4, phase] += span + sum(e - b for b, e in ours.values()) - sim_span
        for step, seconds in theirs.items():
            mean = sum(known[prefill]) / len(known[prefill])
            took = mean if seconds is None else seconds
            table[4, phase] -= took
            if step not in ours or step not in kernels:
                where = [
                    n
                    for n, side in (("simulated", ours), ("second serve", kernels))
                    if step not in side
                ]
                unmatched.append(
                    f"turn {key[1]}: {step[1]} tokens after {step[0]}, {took:.4f} s, not in {', '.join(where)}"
                )
                table[3, phase] += took - (
                    ours[step][1] - ours[step][0] if step in ours else 0
                )
                continue
            price = ours[step][1] - ours[step][0]
            count[phase] += 1
            if seconds is None or kernels[step] is None:
                table[6, phase] += took - price
                missing += abs(took - price)
                count["missing"] += 1
            else:
                table[1, phase] += kernels[step] - price
                table[2, phase] += took - kernels[step]
                count["price", phase] += price
                count["busy", phase] += kernels[step]
        for step, (begins, finishes) in ours.items():
            if step not in theirs:
                table[3, phase] -= finishes - begins

total = sum(gap)
print(f"\nmatched turns {len(matched)}, gap {total:.3f} s\n")
print(
    f"{'real minus simulated, s':<26} {'TTFT':>8} {'decode':>8} {'both':>8} {'share':>7}"
)
for i, name in enumerate([*ROWS, "gap"], 1):
    a, b = gap if name == "gap" else (table[i, 0], table[i, 1])
    print(f"{name:<26} {a:>8.3f} {b:>8.3f} {a + b:>8.3f} {(a + b) / total:>7.1%}")
print(
    f"\nmatched steps {count[0]} prefill, {count[1]} decode; with a missing record {count['missing']}"
)
for phase, name in enumerate(("prefill", "decode")):
    print(
        f"{name}: kernels {count['busy', phase]:.3f} s, price {count['price', phase]:.3f} s"
    )
print(f"last row, absolute: {missing:.3f} s, {missing / total:.2%} of the gap (bar 1%)")
print(f"unmatched real steps {len(unmatched)}", *unmatched, sep="\n  ")

begin, end = (int((FIRST / name).read_text()) for name in ("serve_start", "serve_end"))
load = [
    float(x)
    for t, x in map(str.split, (out / "load.txt").open())
    if begin <= int(t) <= end
]
print(
    f"1-minute load in the first serve: {min(load)} to {max(load)}, {len(load)} samples (bar 112)"
)
price, hidden = table[1, 0] + table[1, 1], abs(table[3, 0] + table[3, 1])
share = price / total
if (price - hidden > total / 2) != (price + hidden > total / 2):
    verdict = "row 3 can move the share across half: ask for a Ruling"
elif share > 0.5:
    verdict = "#5465 leaves the backlog"
else:
    verdict = "#5465 closes" if max(load) < 112 else "void: the node was not quiet"
print(f"Result: step prices hold {share:.1%} of the {total:.1f} s gap; {verdict}")
