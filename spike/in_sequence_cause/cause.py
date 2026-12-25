"""cause.py EXPERIMENTS OUT -- MEASURE_OPS_ARGS...: why DeepSeek-V4.1-Flash's leaves run longer in graph order
than timed alone (#5880). Runs `compass measure ops --in-sequence MEASURE_OPS_ARGS` with its graph-order step
(`ops._passed`) replaced: after each width's leaves are timed alone, on the copies they were timed on, it runs
EXPERIMENTS (comma-separated) and appends one JSON line a record to OUT. Every figure is `ops._replay`'s, the
harness `Stub.in_sequence` times a pass with: a graph behind one kernel holding its start, replayed after one
read of the LLC flush, its median ns a replay; T(units) is that graph's time less the graph of the start
kernel alone.

E1  each two-stream region with the units up to the first kernel after its join (the add), outside the pass:
    T(region + add) as one unit; T(region); T(add); each branch alone on one stream; and the same region in the
    pass, after the 64 units before it (the chunk `in_sequence` times it after), as the pass reads it.
E2  the region's two branches one after the other on one stream, with and without the add (with E1).
E3  the cost of switching kernels, by kind: for each kind of kernel outside the regions and the kernels after their
    joins, its most launched leaf's first N launches A_j and the kernel B_j right before each in the pass:
    T(A_0..A_N-1), T(B_0..B_N-1) and T(B_0 A_0 B_1 A_1 ...), each A_j and B_j on its own copy as the pass runs
    it; (T(BA) - T(A) - T(B)) / 2N is the time a kernel adds when the one before it is another.

Not a test and never landed: the spike's script, run inside the bench's container with PYTHONPATH at the tree.
"""

import json
import os
import statistics
import sys
import time
from collections import Counter

SPIKE = "spike.in_sequence_cause"
BEFORE = 64  # the units a region is timed after in the pass: `SEQUENCED`'s decode chunk
ROUNDS = int(os.environ.get("SPIKE_ROUNDS", "3"))
ADD_NS = 300  # a unit timed alone under this is a view or a no-op, not the kernel after a join


def main(argv):
    """Patch the measuring child's graph-order step, then run measure ops."""
    from compass.engines.atom.bench import ops

    experiments, out = argv[0].split(","), argv[1]
    os.environ["SPIKE_EXPERIMENTS"], os.environ["SPIKE_OUT"] = (
        ",".join(experiments),
        out,
    )
    ops._spike_measure = ops.measure
    ops.measure = measured  # `ranks.measure` hands it to the spawned child by name
    if queues := os.environ.get("SPIKE_HW_QUEUES"):
        timed = ops._measured

        def spawned(*args, **kwargs):
            # past the graph lookup, which keys the environment, and before the child
            # that times starts HIP: a child that sets it itself is too late
            os.environ["GPU_MAX_HW_QUEUES"] = queues
            return timed(*args, **kwargs)

        ops._measured = spawned
    ops.main(["--in-sequence", *argv[2:]])


def measured(*args, **kwargs):
    """`ops.measure` in the child, its graph-order step replaced (`passed`); the spike's records left out of
    what it publishes."""
    from compass.engines.atom.bench import ops

    original = getattr(ops, "_spike_measure", ops.measure)
    ops._passed = passed
    return [r for r in original(*args, **kwargs) if r.get("op") != SPIKE]


def passed(stub, shape, context, units, points, part) -> dict:
    """In place of `ops._passed`: the pass's units as it would time them, then each experiment."""
    from atom.utils import forward_context

    alone = {
        r["leaf"]: (r["op"], r["cold_ns"])
        for r in points
        if "cold_ns" in r and r["leaf"] in stub.kept
    }
    timed = []
    # as `ops._passed` keeps them: a launch of a leaf that refused left out
    for unit in units:
        if isinstance(unit, tuple):
            timed += [unit] if unit[0] in alone else []
        elif branches := [
            b for b in ([x for x in b if x[0] in alone] for b in unit) if b
        ]:
            timed.append(branches)
    head = {
        "op": SPIKE,
        "shape": str(shape),
        "context": context,
        "leaf": SPIKE,
        "part": part,
    }
    try:
        graph = _timer(stub, timed)
        for name in os.environ["SPIKE_EXPERIMENTS"].split(","):
            if name in ("E1", "E2", "E12"):
                regions(graph, timed, alone, head)
            if name == "E3":
                switches(graph, timed, alone, head)
    finally:
        forward_context._forward_context = forward_context.ForwardContext()
        stub.sequenced, stub.kept = Counter(), {}
    return head | {"refused": "the spike's record, not a point"}


def _timer(stub, timed):
    """graph(units): the ns of the graph of the start kernel and `units`, `Stub.in_sequence`'s `total`, over the
    same run of a unit, plus a `{"serial": branches}` unit, a Par's branches one after the other on one stream.
    """
    import torch

    from atom.utils import forward_context
    from compass.engines.atom.bench import ops

    if stub.streams is None:
        stub.streams = torch.cuda.Stream(), torch.cuda.Stream()
    capture, side = stub.streams
    anchor = torch.zeros(1, device=stub.runner.device)

    def run(unit=None):
        if unit is None:
            anchor.zero_()
        elif isinstance(unit, dict):
            for branch in unit["serial"]:
                for launch in branch:
                    run(launch)
        elif isinstance(unit, tuple):
            fn, calls = stub.kept[unit[0]]
            kwargs, forward_context._forward_context = calls[unit[1] % len(calls)]
            fn(**kwargs)
        else:
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            for i, branch in enumerate(unit):
                with torch.cuda.stream(side if i else main):
                    for launch in branch:
                        run(launch)
            main.wait_stream(side)

    snap = next(iter(stub.kept.values()))[1][0][1]

    def graph(prefix) -> float:
        calls = [({"unit": u}, snap) for u in [None, *prefix]]
        times = ops._replay(run, calls, stub.flush, capture, ops.WARMUPS, ops.REPEATS)
        return statistics.median(times) * len(calls)

    # once eager on the capture stream, as `in_sequence` warms the pass: each stream's scratch grown outside a capture
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        for unit in timed:
            run(unit)
    torch.cuda.synchronize()
    return graph


def regions(graph, timed, alone, head):
    """E1 and E2 at each two-stream region of `timed`, `ROUNDS` rounds, one record a region."""
    at = [i for i, u in enumerate(timed) if isinstance(u, list)]
    out = os.environ["SPIKE_OUT"]
    print(f"{head['shape']}: E1/E2 over {len(at)} regions, {ROUNDS} rounds", flush=True)
    for n, i in enumerate(at):
        region = timed[i]
        a = next(
            (
                k
                for k in range(i + 1, len(timed))
                if isinstance(timed[k], tuple) and alone[timed[k][0]][1] > ADD_NS
            ),
            None,
        )
        tail = timed[i + 1 : a + 1] if a is not None else []
        sums = [sum(alone[s][1] for s, _ in b) for b in region]
        long = max(range(len(region)), key=lambda b: sums[b])
        before = timed[max(0, i - BEFORE) : i]
        graphs = {
            "region_add": [region, *tail],
            "region": [region],
            "add": tail,
            **{f"branch{b}": list(branch) for b, branch in enumerate(region)},
            "serial": [{"serial": region}],
            "serial_add": [{"serial": region}, *tail],
        }
        rounds = {k: [] for k in [*graphs, "pass_region", "pass_region_add"]}
        for _ in range(ROUNDS):
            start = graph(
                []
            )  # T(units): the graph of the start kernel and them, less this
            for k, units in graphs.items():
                rounds[k].append(graph(units) - start)
            p0 = graph(before)
            rounds["pass_region"].append(graph([*before, region]) - p0)
            rounds["pass_region_add"].append(graph([*before, region, *tail]) - p0)
        record = head | {
            "experiment": "E1",
            "region": n,
            "unit": i,
            "branches": [[[alone[s][0], alone[s][1]] for s, _ in b] for b in region],
            "longest": long,
            "alone_longest_ns": sums[long],
            "tail": [[alone[s][0], alone[s][1]] for s, _ in tail],
            "alone_tail_ns": sum(alone[s][1] for s, _ in tail),
            "ns": rounds,
            "at": time.time(),
        }
        with open(out, "a") as f:
            f.write(json.dumps(record) + "\n")
        med = {k: statistics.median(v) / 1e3 for k, v in rounds.items()}
        print(
            f"{head['shape']} region {n}: region+add {med['region_add']:.1f} us alone, in the pass "
            f"{med['pass_region_add']:.1f}; serial+add {med['serial_add']:.1f}",
            flush=True,
        )


def switches(graph, timed, alone, head, most=16):
    """E3 at each kind of kernel outside the regions and the kernels after their joins, `ROUNDS` rounds, one
    record a kind."""
    out = os.environ["SPIKE_OUT"]
    kernel = [
        i
        for i, u in enumerate(timed)
        if isinstance(u, tuple) and alone[u[0]][1] > ADD_NS
    ]
    joined = {
        next((k for k in kernel if k > i), None)
        for i, u in enumerate(timed)
        if isinstance(u, list)
    }
    at = {
        i: k for k, i in zip([None, *kernel], kernel)
    }  # each kernel's kernel before it, a region between none
    sites = {}
    for i in kernel:
        before = at[i]
        if (
            i in joined
            or before is None
            or any(isinstance(u, list) for u in timed[before + 1 : i])
        ):
            continue
        sites.setdefault(alone[timed[i][0]][0], {}).setdefault(timed[i][0], []).append(
            (timed[before], timed[i])
        )
    print(f"{head['shape']}: E3 over {len(sites)} kinds, {ROUNDS} rounds", flush=True)
    for kind, by_leaf in sorted(sites.items()):
        leaf, pairs = max(by_leaf.items(), key=lambda kv: len(kv[1]))
        pairs = pairs[:most]
        a, b = [p[1] for p in pairs], [p[0] for p in pairs]
        rounds = {"a": [], "b": [], "ba": []}
        for _ in range(ROUNDS):
            start = graph([])
            rounds["a"].append(graph(a) - start)
            rounds["b"].append(graph(b) - start)
            rounds["ba"].append(graph([u for p in pairs for u in p]) - start)
        med = {k: statistics.median(v) for k, v in rounds.items()}
        n = len(pairs)
        record = head | {
            "experiment": "E3",
            "kind": kind,
            "leaf": leaf,
            "n": n,
            "launches": sum(len(v) for v in by_leaf.values()),
            "alone_ns": alone[leaf][1],
            "before": sorted({alone[u[0]][0] for u in b}),
            "alone_before_ns": statistics.fmean(alone[u[0]][1] for u in b),
            "ns": rounds,
            "switch_ns": (med["ba"] - med["a"] - med["b"]) / (2 * n),
            "at": time.time(),
        }
        with open(out, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"{head['shape']} {kind[-50:]}: {n} pairs, A alone {med['a'] / n / 1e3:.2f} us, after B "
            f"{(med['ba'] - med['b']) / n / 1e3:.2f}; a switch {record['switch_ns'] / 1e3:+.2f} us",
            flush=True,
        )


if __name__ == "__main__":
    cut = sys.argv.index("--")
    main([*sys.argv[1:cut], *sys.argv[cut + 1 :]])
