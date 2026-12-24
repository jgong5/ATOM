# SPDX-License-Identifier: MIT
"""#5657: which kernel kinds price DeepSeek-V4.1's c128 decode target under its
reals, from #5075's traced c128 window at its decode rungs 8, 16 and 32, and
how many points each kind's correction closes on the graded reals.

    PYTHONPATH=<tree> python3 -P c128_decode.py price --record REC --kernels MAP \
        --out FILE.jsonl RUN_FLAGS... -- ATOM_ARGS...
    python3 c128_decode.py table NAME=FILE.jsonl [NAME=FILE.jsonl ...] --record REC [--out FIX.json]
    PYTHONPATH=<tree> python3 -P c128_decode.py reprice [--fix FIX.json --kinds KIND,... [--gaps SECONDS]] \
        REPRICE_ARGS...
    python3 c128_decode.py summary NAME=DIR [NAME=DIR ...]
    python3 c128_decode.py c8table NAME=FILE.jsonl [NAME=FILE.jsonl ...] [--record REC]

``price`` is `c8_decode.py`'s at `RUNGS`. ``table`` (stdlib): per rung, the
window's steps every NAME priced, by kind (`KINDS`; collectives with their
waits for the peers, which are also stated apart; other, every remaining op
kind, unmapped kernels included but those `UNMAPPED` names, its largest listed): in-situ seconds shared
out (each stretch split evenly among the kernels running, so they sum to the
busy time), each NAME's priced seconds and in situ over priced; with the gaps
(the real less the gated rank's busy time) and the target's draft-KV terms
(`priced_s` less the kinds' prices) as rows, they sum to the miss. Then the
window's error per rung, and the profiler factor per rung: the window's
d_target p50 over the same record's outside it, every rank running. With
--out, the first NAME's corrections: a kind's in-situ seconds over the factor,
as a scale of its price, or, for a kind priced 0 and for the gaps, as seconds
added a step.

``reprice`` is `reprice.py` with each decode step at a traced rung priced with
FIX's corrections for KINDS (``all``: every kind and the gaps), and each decode
rung's per-step errors kept in ``dp_ranks_by_rung``; untraced rungs keep their
price. Without --fix it is `reprice.py`'s re-pricing, uncorrected. --gaps
puts the gaps' term at SECONDS a step at every traced rung in place of FIX's
(#5587's profiler-free sizes). ``summary`` (stdlib): per real, each
re-pricing's decode target total and p50, what it closes against the first
NAME, and p10, p50 and p90 at each traced rung. ``c8table`` is
`c8_decode.py`'s ``table`` at `RUNGS`: the gaps by the op kinds either side,
and each op kind's seconds alone and beside another kernel.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import c8_decode as C8

RUNGS = (8, 16, 32)
C8.RUNGS = RUNGS
#: The kinds a miss is split into, by op kind; collectives and other below.
KINDS = {
    "fused_moe_": ("aiter.fused_moe_.default",),
    "attention": ("aiter._fused_norm_rope_attn_rope_cast_fwd.default",),
    "blockscale": ("aiter_routed.gemm_a8w8_blockscale.default",),
    "bgemm": ("aiter.ops.flydsl.batched_gemm_a8w8_gfx950:_launch",),
    "indexer": (
        "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits",
        "aiter_routed.top_k_per_row_decode.default",
    ),
}
ORDER = (*KINDS, "collectives", "other")
GAPS = "gaps"
DRAFT_KV = "draft-KV terms"
#: Kernels MAP does not hold, by a name every one of a kind's kernels carries:
#: c128's rungs 16 and 32 run a `fused_norm_rope_attn_rope_cast_fwd_kernel`
#: template no trace MAP was built from ran.
UNMAPPED = {"fused_norm_rope_attn_rope_cast": "attention"}


def kind_group(op_kind: str) -> str:
    for name, kinds in KINDS.items():
        if op_kind in kinds:
            return name
    if op_kind.startswith("unmapped: "):
        for part, name in UNMAPPED.items():
            if part in op_kind:
                return name
    if op_kind == C8.WAIT or C8.row_of(op_kind) == "collectives":
        return "collectives"
    return "other"


def profiler(record: str, lo: int, hi: int) -> dict:
    """{rung: (window p50 ms, lines, outside p50 ms, lines)} of the record's
    decode d_target, every rank running, inside steps lo..hi and outside."""
    steps = defaultdict(list)
    paths = sorted(Path(record, "steps").glob("dp[0-9].jsonl"))
    for path in paths:
        for text in path.read_text().splitlines():
            x = json.loads(text)
            steps[x["step"]].append(x)
    held = defaultdict(lambda: ([], []))
    for step, lines in steps.items():
        live = [x for x in lines if C8.decoding(x)]
        if len(live) == len(paths):
            for x in live:
                if x.get("rung") in RUNGS:
                    held[x["rung"]][not lo <= step <= hi].append(x["d_target_ns"] / 1e6)
    return {
        r: (statistics.median(a), len(a), statistics.median(b), len(b))
        for r, (a, b) in held.items()
        if a and b
    }


def table(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="c128_decode.py table")
    p.add_argument("priced", nargs="+", metavar="NAME=FILE")
    p.add_argument("--record", required=True)
    p.add_argument("--out", help="the first NAME's corrections, JSON")
    args = p.parse_args(argv)
    runs = {
        n: {x["step"]: x for x in map(json.loads, Path(f).read_text().splitlines())}
        for n, f in (a.split("=", 1) for a in args.priced)
    }
    names = list(runs)
    common = set.intersection(*(set(r) for r in runs.values()))
    first = [runs[names[0]][s] for s in sorted(common)]
    print(
        f"window: {len(first)} decode steps every store priced at rungs {RUNGS} ("
        + ", ".join(f"{n} {len(r)}" for n, r in runs.items())
        + "): "
        + ", ".join(f"rung {r} {sum(x['rung'] == r for x in first)}" for r in RUNGS)
    )
    held = profiler(args.record, min(common), max(common))
    fix = {"store": names[0], "factor": {}, "kinds": defaultdict(dict), "gaps": {}}
    rows_of = (*ORDER, GAPS, DRAFT_KV)
    for rung in RUNGS:
        rows = [x for x in first if x["rung"] == rung]
        if not rows:
            continue
        n = len(rows)
        situ, ops, wait = defaultdict(float), defaultdict(float), 0.0
        for x in rows:
            for k, v in x["in_situ"].items():
                situ[kind_group(k)] += v[2]
                ops[k] += v[2]
                wait += v[2] * (k == C8.WAIT)
        real = sum(x["real_s"] for x in rows)
        situ[GAPS] = real - sum(x["busy_s"] for x in rows)
        priced, ops_priced, total = {}, {}, {}
        for name, r in runs.items():
            got = [r[x["step"]] for x in rows]
            priced[name] = defaultdict(float)
            ops_priced[name] = defaultdict(float)
            for x in got:
                for k, v in x["priced"].items():
                    priced[name][kind_group(k)] += v
                    ops_priced[name][k] += v
            total[name] = [x["priced_s"] for x in got]
            priced[name][DRAFT_KV] = sum(total[name]) - sum(priced[name].values())
        w, w_n, o, o_n = held[rung]
        factor = w / o
        fix["factor"][rung] = factor
        print(
            f"\nrung {rung}: {n} steps; real {real:.4f} s ({real / n * 1e3:.3f} ms a step); "
            f"waits for the peers {wait:.4f} s (in collectives); profiler factor {factor:.4f} "
            f"(window d_target p50 {w:.3f} ms, {w_n} lines; outside {o:.3f} ms, {o_n} lines)"
        )
        for name in names:
            err = [t / x["real_s"] - 1 for t, x in zip(total[name], rows)]
            print(
                f"  {name}: priced {sum(total[name]):.4f} s, miss {real - sum(total[name]):+.4f} s, "
                f"total {sum(total[name]) / real - 1:+.2%}, p50 {statistics.median(err):+.2%}"
            )
        print(
            "  kind | in situ s | ms a step | "
            + " | ".join(f"{m} priced s | in situ over {m} | {m} miss s" for m in names)
        )
        for k in rows_of:
            cells = []
            for m in names:
                pr = priced[m].get(k, 0.0)
                ratio = f"{situ[k] / pr:.3f}" if pr else "-"
                cells.append(f"{pr:.4f} | {ratio} | {situ[k] - pr:+.4f}")
            print(
                f"  {k} | {situ[k]:.4f} | {situ[k] / n * 1e3:.3f} | "
                + " | ".join(cells)
            )
        print(
            "  the rows sum to the miss: "
            + "; ".join(
                f"{m} {sum(situ[k] - priced[m].get(k, 0.0) for k in rows_of):+.4f}"
                f" = {real - sum(total[m]):+.4f}"
                for m in names
            )
        )
        big = sorted(
            (
                k
                for k in set(ops) | set(ops_priced[names[0]])
                if kind_group(k) == "other"
            ),
            key=lambda k: -max(ops[k], ops_priced[names[0]].get(k, 0.0)),
        )[:6]
        print(
            f"  other's largest, in situ / {names[0]} priced s: "
            + "; ".join(
                f"{k[:60]} {ops[k]:.4f} / {ops_priced[names[0]].get(k, 0.0):.4f}"
                for k in big
            )
        )
        # the first store's corrections: in situ over the profiler factor
        for k in ORDER:
            pr = priced[names[0]].get(k, 0.0)
            fix["kinds"][k][rung] = (
                {"scale": situ[k] / factor / pr}
                if pr
                else {"add": situ[k] / factor / n}
            )
        fix["gaps"][rung] = situ[GAPS] / factor / n
        print(
            f"  {names[0]} corrections (in situ over {factor:.4f}): "
            + "; ".join(
                f"{k} "
                + ", ".join(f"{a} {v:.4f}" for a, v in fix["kinds"][k][rung].items())
                for k in ORDER
            )
            + f"; gaps add {fix['gaps'][rung] * 1e3:.4f} ms a step"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(fix, indent=1))


def reprice(argv: list[str]) -> None:
    import numpy as np
    import reprice as R

    from compass.cost.cost import StepCost
    from compass.engines.atom import run as compass_run

    fix, kinds, gaps, rest, i = None, set(), None, [], 0
    while i < len(argv):
        if argv[i] in ("--fix", "--kinds", "--gaps") and "--" not in argv[:i]:
            if argv[i] == "--fix":
                fix = json.loads(Path(argv[i + 1]).read_text())
            elif argv[i] == "--gaps":
                gaps = float(argv[i + 1])
            else:
                kinds = set(argv[i + 1].split(","))
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    if "all" in kinds:
        kinds = {*ORDER, GAPS}
    if kinds - {*ORDER, GAPS} or bool(kinds) != bool(fix):
        raise SystemExit(f"--kinds takes some of {ORDER + (GAPS, 'all')}, with --fix")
    if gaps is not None:
        if GAPS not in kinds:
            raise SystemExit("--gaps takes --kinds with gaps or all")
        fix["gaps"] = {rung: gaps for rung in fix["gaps"]}
    built = compass_run.op_graph

    def op_graph(*a, **k):
        backend = built(*a, **k)
        price = backend.price

        def corrected(view):
            cost = price(view)
            rung = str(view.graph_rows or len(view.requests))
            if rung not in fix["gaps"] or not all(r.decode for r in view.requests):
                return cost
            terms = []
            for t in cost.terms:
                group = (
                    None
                    if t.name.startswith("draft_kv ")
                    else kind_group(C8.kind_of(t.name))
                )
                f = (
                    fix["kinds"][group][rung].get("scale", 1.0)
                    if group in kinds
                    else 1.0
                )
                bound = {b: v * f for b, v in t.by_bound.items()}
                terms.append(
                    dataclasses.replace(t, seconds=t.seconds * f, by_bound=bound)
                )
            added = {
                f"{g}.in_situ": fix["kinds"][g][rung]["add"]
                for g in sorted(kinds & set(ORDER))
                if "add" in fix["kinds"][g][rung]
            }
            if GAPS in kinds:
                added["gaps.in_situ"] = fix["gaps"][rung]
            terms += [
                dataclasses.replace(terms[0], name=n, seconds=v, by_bound={})
                for n, v in added.items()
            ]
            return StepCost(terms, cost.treatments, cost.draft_terms)

        backend.price = corrected
        return backend

    if fix:
        compass_run.op_graph = op_graph
    pct = R.pct

    def with_errors(errors) -> dict:
        return {**pct(errors), "errors": np.asarray(errors, dtype=float).tolist()}

    R.pct = with_errors
    print(
        f"at decode rungs {RUNGS}: corrected {sorted(kinds) or 'none'}"
        + ("" if gaps is None else f", the gaps at {gaps} s a step"),
        flush=True,
    )
    R.main(rest)


def deciles(e: list[float]) -> str:
    q = statistics.quantiles(e, n=10, method="inclusive")
    return f"{q[0]:+.2%} / {statistics.median(e):+.2%} / {q[-1]:+.2%}"


def summary(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="c128_decode.py summary")
    p.add_argument("runs", nargs="+", metavar="NAME=DIR", help="the first uncorrected")
    args = p.parse_args(argv)
    runs = dict(a.split("=", 1) for a in args.runs)
    base = next(iter(runs.values()))
    for real in sorted(f.stem for f in Path(base).glob("*.json") if "." not in f.stem):
        print(
            f"\n{real}: re-pricing | decode target steps | total | p50 | closes total, points | "
            "closes p50, points | floor share | "
            + " | ".join(f"rung {r} p10 / p50 / p90" for r in RUNGS)
        )
        b = None
        for name, d in runs.items():
            got = json.loads(Path(d, f"{real}.json").read_text())
            g = got["gates"]["decode target"]
            b = b or g
            by_rung = defaultdict(list)
            for band, by in got["dp_ranks_by_rung"].items():
                for x in by.values():
                    by_rung[int(band.split()[-1])] += x["errors"]
            floor = g["methods"].get("floor_share")
            print(
                f"{name} | {g['steps']} | {g['total_error']:+.2%} | {g['step_p50']:+.2%} | "
                f"{(abs(b['total_error']) - abs(g['total_error'])) * 100:+.2f} | "
                f"{(abs(b['step_p50']) - abs(g['step_p50'])) * 100:+.2f} | "
                f"{floor or 0:.2%} | "
                + " | ".join(deciles(by_rung[r]) if by_rung[r] else "-" for r in RUNGS)
            )


if __name__ == "__main__":
    {
        "price": C8.price,
        "table": table,
        "reprice": reprice,
        "summary": summary,
        "c8table": C8.table,
    }[sys.argv[1]](sys.argv[2:])
