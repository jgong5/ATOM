# SPDX-License-Identifier: MIT
"""#5570: DeepSeek-V4.1-Flash's DSpark drafter decode leaves timed alone and in sequence.

    PYTHONPATH=<tree> python3 -P draft_seq.py --width W [--width ...] --context C --llc-mib M
        --gpu G --store S --out DIR [--rounds N] [--verify W=MS ...] -- ATOM_ARGS
    python3 draft_seq.py --report DIR [PRICED_BY_W]
    PYTHONPATH=<tree> python3 -P draft_seq.py --reprice DIR REPRICE_ARGS... -- ATOM_ARGS

On one GPU, at each decode width W (a drafter's graph width, its step's rung),
the leaves of the drafter's decode pass (`ops.graph(..., draft=True)` at
`decode(W)`, as `measure ops --drafter --width W` reads them) are timed alone,
as `measure ops` times each (`Stub.point`, cold), and in sequence: the copies
`Stub` built for the pass's occurrences of each leaf, in graph order, a
`Par`'s branches on two streams as ATOM's dual-stream MoE runs them, captured
in one graph. A unit of the pass is a leaf's launch outside a `Par`, or a
`Par` whole. Its time in sequence is the graph of the units up to it less the
graph of those before it, each timed as `measure ops` times a point
(`ops._replay`: after a read of twice the cache, median of its repeats),
both behind one tiny kernel that holds the replay's own start; no profiler.
`--verify W=MS` also times the whole pass after a stand-in for the target's
verify: reads of that cache flush filling MS ms, run just before it. A leaf
that refuses alone (a collective, on one rank) is left out of the sequence.
Each W's record goes to DIR/W<W>.json.

`--report` prints, per W, each op kind's time a pass alone and in sequence
(median and range over the rounds), and given `--reprice`'s
`priced_by_w.json` its store's price a pass, a kind holding 5% of the pass alone
starred: a `Par` counts as its longest branch alone, its time in sequence
split over that branch's kinds pro rata to their times alone.

`--reprice` runs `reprice.py` (beside this file) with each decode step's
drafter terms scaled, kind by kind at the step's rung, by in sequence over
alone (`par.resource_bound` by the `Par`s'), at a rung DIR measured, and
writes `priced_by_w.json` (each rung's priced seconds a pass by kind, before
the scaling, and the factors) beside reprice's outputs.
"""

import json
import statistics
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

STAR = 0.05  # a kind starred at this share of the pass alone


def walk(region, seen, flat=False) -> list:
    """`region`'s units in run order: a leaf's launch `(sig, j)`, its `j`-th
    in the pass, or a `Par` as its branches' launches (`flat`: in turn)."""
    from compass.engines.atom.bench import ops

    if "op" in region:
        sig = ops.signature(region)
        seen[sig] += 1
        return [(sig, seen[sig] - 1)]
    if "repeat" in region:
        body = region["repeat"]
        return [u for _ in range(region["count"]) for u in walk(body, seen, flat)]
    if "seq" in region:
        return [u for item in region["seq"] for u in walk(item, seen, flat)]
    branches = [walk(b, seen, True) for b in region["par"]]
    return [u for b in branches for u in b] if flat else [branches]


def kept(unit, timed):
    """`unit` less the launches of leaves not in `timed`; None when none is left."""
    if isinstance(unit, tuple):
        return unit if unit[0] in timed else None
    branches = [[x for x in b if x[0] in timed] for b in unit]
    return [b for b in branches if b] or None


def measure(argv: list[str]) -> None:
    import argparse
    import os
    from unittest.mock import patch

    import torch

    from compass.engines.atom.bench import ops
    from compass.engines.atom.drive.gpu import hip_visible, kfd_pid, quiet

    cut = argv.index("--")
    p = argparse.ArgumentParser(prog="draft_seq.py")
    p.add_argument("--width", type=int, action="append", required=True)
    for flag in ("--context", "--llc-mib", "--gpu"):
        p.add_argument(flag, type=int, required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--verify", action="append", default=[], metavar="W=MS")
    args = p.parse_args(argv[:cut])
    verify = {int(w): float(ms) for w, ms in (v.split("=") for v in args.verify)}
    os.environ["HIP_VISIBLE_DEVICES"] = hip_visible((args.gpu,))
    kfd_pid()  # before an import opens KFD, so quiet leaves this process out

    from atom.utils import forward_context as fc
    from compass.engines.atom.bench import ranks
    from compass.engines.atom.bench.measure import atom_config
    from compass.engines.atom.bench.replay import ReplayRule
    from compass.engines.atom.capture.forward import decode

    config = atom_config(argv[cut + 1 :])
    ranks.layout(config)
    ops._eager(config)
    store, out = ops.ArtifactStore(args.store), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    need, stash, now = {}, {}, {}
    time, timed = ops.Stub._time, ops._timed

    def _time(self, op, sig, instances, n):  # which leaf `_timed` times
        now["sig"] = sig
        return time(self, op, sig, instances, n)

    def _timed(fn, calls, flush=None):  # its cold copies, one an occurrence
        if flush is not None and now["sig"] in need:
            stash.setdefault(now["sig"], (fn, calls[: need[now["sig"]]]))
        return timed(fn, calls, flush)

    side = torch.cuda.Stream()

    def run(u):
        if u is None:  # the anchor
            return anchor.zero_()
        if isinstance(u, tuple):
            fn, calls = stash[u[0]]
            kwargs, fc._forward_context = calls[u[1] % len(calls)]
            return fn(**kwargs)
        cur = torch.cuda.current_stream()
        side.wait_stream(cur)
        for i, branch in enumerate(u):
            with torch.cuda.stream(side if i else cur):
                for x in branch:
                    run(x)
        cur.wait_stream(side)

    def total(units, flush) -> float:  # ns, the anchor's included
        snap = next(iter(stash.values()))[1][0][1]
        calls = [({"u": u}, snap) for u in [None, *units]]
        return statistics.median(ops._replay(run, calls, flush)) * len(calls)

    class StandIn:  # `n` reads of the flush before the timed replay
        def __init__(self, flush, n):
            self.flush, self.n = flush, n

        def max(self):
            for _ in range(self.n):
                self.flush.max()

    def width(stub, rule, w) -> dict:
        shape, seen = decode(w), defaultdict(int)
        units = walk(ops.graph(store, config, shape, None, True, True)["region"], seen)
        found = ops.leaves_at(store, config, shape, drafter=True)
        need.clear()
        need.update(seen)
        stash.clear()
        points = stub.point(rule, shape, args.context, {s: found[s] for s in seen})
        alone = {r["leaf"]: r for r in points}
        timed = {s for s, r in alone.items() if "cold_ns" in r and s in stash}
        units = [u for u in (kept(u, timed) for u in units) if u]
        for u in units:  # eager once: the side stream's scratch, outside a capture
            run(u)
        torch.cuda.synchronize()
        stand = None
        if w in verify:  # reads of the flush, timed, to fill the verify's ms
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(10):
                stub.flush.max()
            end.record()
            end.synchronize()
            stand = StandIn(
                stub.flush, max(1, round(10 * verify[w] / start.elapsed_time(end)))
            )
        rounds = []
        for _ in range(args.rounds):
            prefix = [total(units[:i], stub.flush) for i in range(len(units) + 1)]
            rounds.append({"per_unit_ns": [b - a for a, b in pairwise(prefix)]})
            if stand:
                rounds[-1]["standin_pass_ns"] = total(units, stand) - total([], stand)
            print(f"W={w}: pass {prefix[-1] - prefix[0]:.0f} ns", flush=True)
        keep = ("op", "cold_ns", "warm_ns", "kernels", "refused")
        return {
            "shape": str(shape),
            "context": args.context,
            "standin": stand and {"ms": verify[w], "reads": stand.n},
            "units": [
                (
                    {"sig": u[0]}
                    if isinstance(u, tuple)
                    else {"par": [[x[0] for x in b] for b in u]}
                )
                for u in units
            ],
            "alone": {s: {k: r[k] for k in keep if k in r} for s, r in alone.items()},
            "rounds": rounds,
        }

    with quiet((args.gpu,), out):
        runner = ops._runner(config, 0)
        anchor = torch.zeros(1, device=runner.device)
        try:
            stub, rule = ops.Stub(runner, args.llc_mib << 20), ReplayRule(runner.config)
            with (
                torch.inference_mode(),
                patch.object(ops.Stub, "_time", _time),
                patch.object(ops, "_timed", _timed),
            ):
                for w in args.width:
                    record = width(stub, rule, w)
                    stash.clear()
                    (out / f"W{w}.json").write_text(json.dumps(record, indent=1))
                    print(report(record), flush=True)
        finally:
            runner.exit()


def kinds(rec) -> tuple[dict, dict]:
    """By op kind, its ns a pass alone and in sequence (a list, one a round);
    ``par`` the `Par` units' own, each also split over its longest branch."""
    alone, n = rec["alone"], len(rec["rounds"])
    a, s = defaultdict(float), defaultdict(lambda: [0.0] * n)
    for i, u in enumerate(rec["units"]):
        seq = [r["per_unit_ns"][i] for r in rec["rounds"]]
        if "sig" in u:
            parts, k = [(alone[u["sig"]]["op"], alone[u["sig"]]["cold_ns"])], None
        else:
            branches = [
                [(alone[x]["op"], alone[x]["cold_ns"]) for x in b] for b in u["par"]
            ]
            parts, k = max(branches, key=lambda b: sum(t for _, t in b)), "par"
        whole = sum(t for _, t in parts)
        for kind, t in parts + ([(k, whole)] if k else []):
            a[kind] += t
            for r in range(n):
                s[kind][r] += seq[r] * t / whole if whole else 0.0
    return a, s


def report(rec, stored=None) -> str:
    """`--report`'s lines for one W's record; `stored`, a store's priced
    seconds a pass by kind at W (`priced_by_w.json`'s), adds that column."""
    a, s = kinds(rec)
    stored = {k: x * 1e9 for k, x in (stored or {}).items()}
    pass_a = sum(t for k, t in a.items() if k != "par")
    pass_s = [
        sum(v[r] for k, v in s.items() if k != "par") for r in range(len(rec["rounds"]))
    ]
    refused = sorted({r["op"] for r in rec["alone"].values() if "refused" in r})
    pars = sum("par" in u for u in rec["units"])
    lines = [
        (
            f"\n== {rec['shape']} context {rec['context']}: {len(rec['units'])} units,"
            f" {pars} of them Par; refused alone: {refused}"
        ),
        (
            f"   pass (us): alone {pass_a / 1e3:.1f}, in sequence"
            f" {statistics.median(pass_s) / 1e3:.1f}"
            f" [{min(pass_s) / 1e3:.1f}-{max(pass_s) / 1e3:.1f}]"
        ),
    ]
    if rec.get("standin"):
        t = [r["standin_pass_ns"] / 1e3 for r in rec["rounds"]]
        lines.append(
            f"   in sequence after a {rec['standin']['ms']} ms verify stand-in:"
            f" {statistics.median(t):.1f} [{min(t):.1f}-{max(t):.1f}]"
        )
    lines.append(
        f"   {'kind (us a pass)':<66}{'alone':>8}{'in seq':>8}  {'range':<13}seq/alone"
        + f"{'stored':>8}" * bool(stored)
    )
    for k in sorted(a, key=lambda k: -a[k]):
        v, star = s[k], "*" if k != "par" and a[k] >= STAR * pass_a else " "
        ratio = statistics.median(v) / a[k] if a[k] else float("nan")
        lines.append(
            f"  {star}{k[:65]:<66}{a[k] / 1e3:8.1f}{statistics.median(v) / 1e3:8.1f}"
            f"  {min(v) / 1e3:5.1f}-{max(v) / 1e3:<6.1f}{ratio:9.2f}"
            + f"{stored.get(k, 0.0) / 1e3:8.1f}" * bool(stored)
        )
    return "\n".join(lines)


def reprice(argv: list[str]) -> None:
    import dataclasses
    from unittest.mock import patch

    from compass.cost.cost import StepCost
    from compass.pricing.op import op_graph

    sys.path.insert(0, str(Path(__file__).parent))
    import reprice as R

    factors = {}  # W -> kind -> in sequence over alone
    for path in Path(argv[0]).glob("W*.json"):
        a, s = kinds(json.loads(path.read_text()))
        factors[int(path.stem[1:])] = {
            k: statistics.median(s[k]) / a[k] for k in a if a[k]
        }
    priced = defaultdict(lambda: defaultdict(float))  # W -> kind -> s; "views": passes
    price = op_graph.OpGraphBackend.price

    def scaled(self, view):
        cost, w = price(self, view), view.graph_rows
        if not cost.draft_terms or view.prefill or w not in factors:
            return cost
        priced[w]["views"] += 1
        terms = []
        for t in cost.draft_terms:
            kind = t.name.removeprefix("draft ").removeprefix("op.")
            kind = kind.removesuffix(".price_list")
            kind = "par" if kind == "par.resource_bound" else kind  # the floor
            priced[w][kind] += t.seconds
            f = factors[w].get(kind, 1.0)
            by = {b: x * f for b, x in t.by_bound.items()}
            terms.append(dataclasses.replace(t, seconds=t.seconds * f, by_bound=by))
        return StepCost(cost.terms, cost.treatments, terms)

    with patch.object(op_graph.OpGraphBackend, "price", scaled):
        R.main(argv[1:])
    by = {
        w: {
            "views": d["views"],
            "factors": factors[w],
            "priced_s": {k: x / d["views"] for k, x in d.items() if k != "views"},
        }
        for w, d in sorted(priced.items())
    }
    out = Path(argv[argv.index("--out") + 1])
    (out / "priced_by_w.json").write_text(json.dumps(by, indent=1))
    for w, d in by.items():
        moved = sum(
            x * (d["factors"].get(k, 1.0) - 1) for k, x in d["priced_s"].items()
        )
        print(
            f"W={w}: priced {sum(d['priced_s'].values()) * 1e6:.1f} us a pass, {moved * 1e6:+.1f} in sequence"
        )


if __name__ == "__main__":
    if sys.argv[1] == "--report":  # --report DIR [PRICED_BY_W]
        by = json.loads(Path(sys.argv[3]).read_text()) if sys.argv[3:] else {}
        for f in sorted(
            Path(sys.argv[2]).glob("W*.json"), key=lambda f: int(f.stem[1:])
        ):
            at = by.get(f.stem[1:], {}).get("priced_s")
            print(report(json.loads(f.read_text()), at))
    elif sys.argv[1] == "--reprice":
        reprice(sys.argv[2:])
    else:
        measure(sys.argv[1:])
