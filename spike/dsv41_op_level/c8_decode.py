# SPDX-License-Identifier: MIT
"""#5571: which op kinds price DeepSeek-V4.1's c8 decode target under its
reals at rungs 1 and 2, from #5075's traced c8 window.

    PYTHONPATH=<tree> python3 -P c8_decode.py price --record REC --kernels MAP \
        --out FILE.jsonl RUN_FLAGS... -- ATOM_ARGS...
    python3 c8_decode.py table NAME=FILE.jsonl [NAME=FILE.jsonl ...] [--record REC]
    PYTHONPATH=<tree> python3 -P c8_decode.py reprice [--scale KIND=FACTOR[@ROWS]] \
        [--add NAME=SECONDS] REPRICE_ARGS...

``price`` (in the tree's container, with a store): each rank's forwards in
REC's kineto traces (REC/trace, or --traces) are aligned to its record lines
as #5075's `trace_attr.py` aligns them: the first step where every rank's
token run matches, the best forward-to-forward interval fit among those. Each
decode step at rung 1 or 2 is kept at its gated rank, the running rank whose
price is largest: its target kernels' device seconds by op kind (MAP,
`kernel_map.py`: kernel name to the op kind whose points launch it most),
each collective's wait for the last rank to reach it apart, and of those the
seconds no other of its kernels ran; and its price by op kind, from the
backend `run.op_graph` builds from RUN_FLAGS (`--reach` for Ruling (a)). A
`Par` region's price keeps its longest branch's kinds, so a kind that ran
beside another can read under its price. A step where a rank's traced forward
ran other tokens than its line (a replay beside the decode) is left out. One
JSON line per step.

``table`` (stdlib): per rung, the gaps between kernels, where they sit and
what of the forward's other parts runs in them; each NAME's miss in seconds
that sum to it (the time no kernel ran, and per kind its shared-out seconds
less its price); per op kind, in situ seconds, alone, shared out, their
share of the real, and each NAME's priced seconds and in situ over priced,
the collective kinds as one row, and the time no kernel ran (the real less
the busy time); with REC, per rung and ranks
running, the window's d_target p50 over the same record's outside it (the
profiler's cost); fused_moe_'s in situ and priced time a step by the step's
real routed rows. ``reprice``: `reprice.py` with, at decode rungs 1 and 2,
named op kinds' prices scaled and named terms added: the causes the window
names, corrected.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

WAIT = "(collective wait for the peers)"
RUNGS = (1, 2)
#: A stretch with no target kernel running longer than this, us, is a gap:
#: back-to-back kernels leave about 1 us a step between them in all.
GAP_US = 3
#: Collective kinds share their kernels, so the kernel map cannot tell them
#: apart: ``table`` sums them as one.
COLLECTIVES = re.compile(
    r"all_?gather|reduce_scatter|all_?reduce|all_to_all|nccl|cross_device"
)


def row_of(kind: str) -> str:
    return "collectives" if COLLECTIVES.search(kind.lower()) and kind != WAIT else kind


def kind_of(term: str) -> str:
    return term.removeprefix("op.").removesuffix(".price_list")


def decoding(line: dict) -> bool:
    return (
        not line["is_dummy_run"]
        and bool(line.get("rows"))
        and all(r[2] for r in line["rows"])
    )


def tokens(line: dict) -> int:
    return 0 if line["is_dummy_run"] else sum(w[0] for w in line.get("rows") or [])


def aligned(traces: Path, lines: list[list[dict]]) -> dict:
    """{step: {rank: (forward, line)}} over the window `traces` hold."""
    from compass.engines.atom.parity import busy

    traces = sorted(traces.rglob("*.pt.trace.json.gz"))
    fs = {
        int(re.search(r"dp(\d+)_tp", str(t)).group(1)): busy.forwards(t) for t in traces
    }
    n = min(len(f) for f in fs.values())
    probe = min(60, n)
    starts = None
    for r, f in fs.items():
        toks = [tokens(x) for x in lines[r]]
        want = [x["tokens"] for x in f[:probe]]
        here = {k for k in range(len(toks) - probe + 1) if toks[k : k + probe] == want}
        starts = here if starts is None else starts & here

    def misfit(k):
        f, ls = fs[min(fs)], lines[min(fs)]
        m = min(200, n - 1, len(ls) - k - 1)
        dt = [
            abs(
                (f[i + 1]["run"] - f[i]["run"]) * 1e3
                - (ls[k + i + 1]["t_enter_ns"] - ls[k + i]["t_enter_ns"])
            )
            for i in range(m)
        ]
        return sum(dt) / max(m, 1)

    k = min(starts, key=misfit)
    print(
        f"window: {n} forwards a rank from line {k}, {len(starts)} token matches",
        flush=True,
    )
    out = defaultdict(dict)
    for r, f in fs.items():
        for fwd, line in zip(f[:n], lines[r][k:]):
            out[line["step"]][r] = (fwd, line)
    return out


def in_situ(group: dict, rank: int, kmap: dict) -> tuple[dict, float, list]:
    """`rank`'s target kernels by op kind, each collective's wait for the last
    rank to reach it apart: [kernel seconds, seconds no other kernel ran,
    seconds shared out (each stretch split evenly among the kernels running,
    so they sum to the busy time)]; the union of their spans, seconds; and
    each stretch over `GAP_US` between them where none ran: [seconds, the
    kind that ended it began after, the kind that ended it, seconds a row of
    the forward's other parts (draft, hand-off, copies) ran in it]."""
    from compass.engines.atom.parity import busy

    forward = group[rank][0]["kernels"]
    kernels = {
        r: [k for k in f["kernels"] if k[3] == "target" and k[4] != "d_draft_kv_ns"]
        for r, (f, _) in group.items()
    }
    calls = {
        r: [k for k in ks if busy.COLLECTIVE.search(k[5])] for r, ks in kernels.items()
    }
    # a rank's n-th collective starts in effect when the last rank reaches it
    starts = {}
    if len({len(c) for c in calls.values()}) == 1:
        for i, k in enumerate(calls[rank]):
            starts[id(k)] = min(max(k[0], max(c[i][0] for c in calls.values())), k[1])
    pieces = []
    for k in kernels[rank]:
        start = starts.get(id(k), k[0])
        pieces += [
            (k[0], start, WAIT),
            (start, k[1], kmap.get(k[5], "unmapped: " + k[5][:60])),
        ]
    kinds = defaultdict(lambda: [0.0, 0.0, 0.0])
    edges = sorted({t for a, b, _ in pieces for t in (a, b)})
    on, ends, busy_us = defaultdict(list), defaultdict(list), 0.0
    for i, (a, b, kind) in enumerate(pieces):
        kinds[kind][0] += (b - a) / 1e6
        if b > a:
            on[a].append(i)
            ends[b].append(i)
    others = [k for k in forward if k not in kernels[rank]]
    running, gaps = set(), []
    for t0, t1 in itertools.pairwise(edges):
        running = {i for i in running if pieces[i][1] > t0} | set(on[t0])
        busy_us += (t1 - t0) * bool(running)
        for i in running:
            kinds[pieces[i][2]][2] += (t1 - t0) / len(running) / 1e6
        if len(running) == 1:
            kinds[pieces[next(iter(running))][2]][1] += (t1 - t0) / 1e6
        elif not running and t1 - t0 > GAP_US:
            covered = sum(max(0.0, min(k[1], t1) - max(k[0], t0)) for k in others)
            gaps.append(
                [
                    (t1 - t0) / 1e6,
                    pieces[ends[t0][0]][2] if ends[t0] else "-",
                    pieces[on[t1][0]][2] if on[t1] else "-",
                    covered / 1e6,
                ]
            )
    return {k: v for k, v in kinds.items() if v[0] > 0}, busy_us / 1e6, gaps


def price(argv: list[str]) -> None:
    split = argv.index("--")
    p = argparse.ArgumentParser(prog="c8_decode.py price")
    p.add_argument("--record", required=True)
    p.add_argument("--traces", help="the kineto traces' directory, default REC/trace")
    p.add_argument("--kernels", required=True)
    p.add_argument("--out", required=True)
    from compass.engines.atom.drive import runfile

    runfile.add_arguments(p)
    args, atom_args = p.parse_args(argv[:split]), argv[split + 1 :]
    from compass.cost.json_file import read_json, read_jsonl
    from compass.cost.resolver import CostRefused
    from compass.engines.atom import run as compass_run
    from compass.engines.atom.drive import run as drive_run
    from compass.pricing.step import step_labels

    kmap = {
        k: max(v, key=v.get)
        for k, v in json.loads(Path(args.kernels).read_text()).items()
    }
    record = Path(args.record)
    run = runfile.build(args, atom_args)
    machine = compass_run._machine(run)
    config = drive_run._config(atom_args, machine.value("device.arch"))
    env = read_json(record / "steps" / "dp0.engine.json")["env"]
    backend = compass_run.op_graph(
        {**run, compass_run.ATOM_ARGS: list(atom_args)},
        config,
        machine,
        1,
        lazy={},
        env=env,
    )
    ranks = sorted((record / "steps").glob("dp[0-9].jsonl"))
    lines = [read_jsonl(r) for r in ranks]
    views = [
        {s.step: s.view for s in samples}
        for samples, _ in step_labels.label_run(ranks, spans=[])
    ]
    with open(args.out, "w") as out:
        for step, group in sorted(
            aligned(Path(args.traces or record / "trace"), lines).items()
        ):
            running = {r: line for r, (_, line) in group.items() if decoding(line)}
            if (
                len(group) < len(lines)
                or not running
                or any(
                    not decoding(x) and not x["is_dummy_run"] for _, x in group.values()
                )
            ):
                continue
            rung = max(x.get("rung") or 0 for x in running.values())
            if rung not in RUNGS:
                continue
            # a traced forward that ran more tokens than its line (a replay
            # beside the decode) is not that line's step alone
            if any(f["tokens"] != tokens(x) for f, x in group.values()):
                print(f"step {step}: a forward's tokens are not its line's", flush=True)
                continue
            try:
                costs = {r: backend.price(views[r][step]) for r in running}
            except (CostRefused, KeyError) as refused:
                print(f"step {step} not priced: {refused}"[:300], flush=True)
                continue
            top = max(costs, key=lambda r: costs[r].target_seconds)
            priced = defaultdict(float)
            for t in costs[top].terms:
                if not t.name.startswith("draft_kv "):
                    priced[kind_of(t.name)] += t.seconds
            kinds, busy_s, gaps = in_situ(group, top, kmap)
            line = running[top]
            out.write(
                json.dumps(
                    {
                        "step": step,
                        "rung": rung,
                        "ran": len(running),
                        "rank": top,
                        "ctx": max(w[1] for w in line["rows"]),
                        "moe_tokens": line.get("moe_tokens"),
                        "real_s": min(x["d_target_ns"] for x in running.values()) / 1e9,
                        "d_target_s": line["d_target_ns"] / 1e9,
                        "busy_s": busy_s,
                        "gaps_s": gaps,
                        "lost": group[top][0]["lost"],
                        "priced_s": costs[top].target_seconds,
                        "in_situ": kinds,
                        "priced": dict(priced),
                    }
                )
                + "\n"
            )


def table(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="c8_decode.py table")
    p.add_argument("priced", nargs="+", metavar="NAME=FILE")
    p.add_argument("--record")
    args = p.parse_args(argv)
    runs = {
        n: [json.loads(t) for t in Path(f).read_text().splitlines()]
        for n, f in (a.split("=", 1) for a in args.priced)
    }
    first = next(iter(runs.values()))
    for rung in RUNGS:
        rows = [x for x in first if x["rung"] == rung]
        if not rows:
            continue
        situ = defaultdict(lambda: [0.0, 0.0, 0.0])
        for x in rows:
            for k, v in x["in_situ"].items():
                for i in range(3):
                    situ[row_of(k)][i] += v[i]
        priced = {n: defaultdict(float) for n in runs}
        for n, xs in runs.items():
            for x in (x for x in xs if x["rung"] == rung):
                for k, v in x["priced"].items():
                    priced[n][row_of(k)] += v
        real, busy_s = sum(x["real_s"] for x in rows), sum(x["busy_s"] for x in rows)
        overlap = busy_s - sum(v[1] for v in situ.values())
        situ["(two or more kernels at once)"] = [overlap, overlap, 0.0]
        situ["(no kernel running: real less busy)"] = [real - busy_s] * 3
        gaps = [[g[0] for g in x["gaps_s"]] for x in rows]
        each = [g for x in gaps for g in x]
        print(
            f"\nrung {rung}: {len(rows)} steps; real {real:.3f} s; gated rank busy {busy_s:.3f} s; "
            f"gaps over {GAP_US} us a step p50 {statistics.median(map(len, gaps))}, each p50 "
            f"{statistics.median(each) * 1e6:.2f} us, a step p50 {statistics.median(map(sum, gaps)) * 1e6:.0f} us; "
            f"other parts' rows in them {sum(g[3] for x in rows for g in x['gaps_s']) * 1e6:.1f} us in all; "
            f"device rows lost {sum(x['lost'] for x in rows)}"
        )
        # where the gaps sit: the kinds either side, us a step
        at = defaultdict(float)
        for x in rows:
            for g in x["gaps_s"]:
                at[g[1], g[2]] += g[0] / len(rows) * 1e6
        print("  gaps by the kinds either side, us a step:")
        for (a, b), us in sorted(at.items(), key=lambda kv: -kv[1])[:6]:
            print(f"    {us:7.1f}  {a[:50]} -> {b[:50]}")
        print(
            f"    {sum(sorted(at.values())[:-6]):7.1f}  the rest ({max(0, len(at) - 6)} pairs)"
        )
        for n, xs in runs.items():
            got = [x for x in xs if x["rung"] == rung]
            err = [x["priced_s"] / x["real_s"] - 1 for x in got]
            total = sum(x["priced_s"] for x in got)
            print(
                f"  {n}: priced {total:.3f} s, total {total / real - 1:+.1%}, p50 {statistics.median(err):+.1%}"
            )
        # the miss in seconds that sum to it: the time no kernel ran, and
        # per kind its shared-out seconds less its price
        for n, xs in runs.items():
            total = sum(x["priced_s"] for x in xs if x["rung"] == rung)
            part = {
                k: situ[k][2] - priced[n].get(k, 0.0)
                for k in set(situ) | set(priced[n])
                if k != "(two or more kernels at once)"
            }
            big = sorted(part, key=lambda k: -abs(part[k]))[:8]
            rest = sum(v for k, v in part.items() if k not in big)
            print(
                f"  {n} miss {real - total:.4f} s = "
                + " + ".join(f"{k[:40]} {part[k]:.4f}" for k in big)
                + f" + {len(part) - len(big)} other kinds {rest:.4f} (sum {sum(part.values()):.4f})"
            )
        print(
            "  kind | in situ s | alone s | shared s | share of real | "
            + " | ".join(f"{n} priced s | over {n}" for n in runs)
        )
        for k in sorted(
            set(situ) | {k for d in priced.values() for k in d},
            key=lambda k: -situ[k][0],
        ):
            if (
                max([situ[k][0]] + [d.get(k, 0) for d in priced.values()])
                < 0.002 * real
            ):
                continue
            cells = [
                f"{priced[n].get(k, 0):.4f} | "
                + (f"{situ[k][0] / priced[n][k]:.2f}" if priced[n].get(k) else "-")
                for n in runs
            ]
            print(
                f"  {k[:70]} | {situ[k][0]:.4f} | {situ[k][1]:.4f} | {situ[k][2]:.4f} | "
                f"{situ[k][0] / real:.1%} | " + " | ".join(cells)
            )
    # fused_moe_ by the step's real routed rows: its in-situ time against each
    # run's price (the live reach's points against uniform's)
    moe = "aiter.fused_moe_.default"
    print(
        "\nrung, ranks running, real MoE rows | steps | fused_moe_ in situ us a step | "
        + " | ".join(f"{n} us | over {n}" for n in runs)
    )
    keys = sorted({(x["rung"], x["ran"], x["moe_tokens"]) for x in first})
    for key in keys:
        at = {
            n: [x for x in xs if (x["rung"], x["ran"], x["moe_tokens"]) == key]
            for n, xs in runs.items()
        }
        got = at[next(iter(runs))]
        situ_us = sum(x["in_situ"].get(moe, [0])[0] for x in got) / len(got) * 1e6
        cells = []
        for n in runs:
            p_us = sum(x["priced"].get(moe, 0) for x in at[n]) / len(at[n]) * 1e6
            cells.append(f"{p_us:.0f} | {situ_us / p_us:.2f}")
        print(
            f"{key[0]}, {key[1]}, {key[2]} | {len(got)} | {situ_us:.0f} | "
            + " | ".join(cells)
        )
    if args.record:
        lo, hi = min(x["step"] for x in first), max(x["step"] for x in first)
        steps = defaultdict(list)
        for path in sorted(Path(args.record, "steps").glob("dp[0-9].jsonl")):
            for t in path.read_text().splitlines():
                x = json.loads(t)
                steps[x["step"]].append(x)
        held = defaultdict(lambda: ([], []))
        for step, lines in steps.items():
            live = [x for x in lines if decoding(x)]
            for x in live:
                if x.get("rung") in RUNGS:
                    held[x["rung"], len(live)][not lo <= step <= hi].append(
                        x["d_target_ns"] / 1e6
                    )
        print(
            "\nrung, ranks running | window d_target p50 ms (lines) | outside p50 ms (lines) | window over outside"
        )
        for (rung, ran), (a, b) in sorted(held.items()):
            if len(a) >= 20 and len(b) >= 20:
                print(
                    f"{rung}, {ran} | {statistics.median(a):.3f} ({len(a)}) | {statistics.median(b):.3f} ({len(b)}) | "
                    f"{statistics.median(a) / statistics.median(b):.3f}"
                )


def reprice(argv: list[str]) -> None:
    """`reprice.py` (beside this script) with each decode step at rung 1 or 2
    priced with ``--scale KIND=FACTOR[@ROWS]``'s op kinds scaled (at ROWS,
    only where the step's group routes that many real rows) and
    ``--add NAME=SECONDS`` added as a term: the causes the window names,
    corrected; an experiment, never a gate."""
    import dataclasses

    from compass.cost.cost import StepCost
    from compass.engines.atom import run as compass_run

    sys.path.insert(0, str(Path(__file__).parent))
    import reprice as R

    scale, add, rest, i = [], {}, [], 0
    while i < len(argv):
        if argv[i] in ("--scale", "--add") and "--" not in argv[:i]:
            name, value = argv[i + 1].rsplit("=", 1)
            if argv[i] == "--add":
                add[name] = float(value)
            else:
                factor, _, rows = value.partition("@")
                scale.append((name, float(factor), int(rows) if rows else None))
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    built = compass_run.op_graph

    def op_graph(*a, **k):
        backend = built(*a, **k)
        price = backend.price

        def corrected(view):
            cost = price(view)
            rung = view.graph_rows or len(view.requests)
            if rung not in RUNGS or not all(r.decode for r in view.requests):
                return cost
            terms = []
            for t in cost.terms:
                f = 1.0
                for kind, factor, rows in scale:
                    if kind == kind_of(t.name) and rows in (None, view.moe_tokens):
                        f *= factor
                bound = {b: v * f for b, v in t.by_bound.items()}
                terms.append(
                    dataclasses.replace(t, seconds=t.seconds * f, by_bound=bound)
                )
            terms += [
                dataclasses.replace(terms[0], name=n, seconds=v, by_bound={})
                for n, v in add.items()
            ]
            return StepCost(terms, cost.treatments, cost.draft_terms)

        backend.price = corrected
        return backend

    compass_run.op_graph = op_graph
    print(f"at decode rungs {RUNGS}: scaled {scale}, added {add}", flush=True)
    R.main(rest)


if __name__ == "__main__":
    {"price": price, "table": table, "reprice": reprice}[sys.argv[1]](sys.argv[2:])
