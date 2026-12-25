# SPDX-License-Identifier: MIT
"""#5075 attribution: each op kind's in-situ device seconds against its fit-C price, per step.

    PYTHONPATH=<tree> python3 -P trace_attr.py --spike <tree>/spike/dsv41_op_level \
        --record OUT --kernels kernel_map.json --out FILE.json RUN_FLAGS... -- ATOM_ARGS...

OUT is traced_real.sh's ungraded record: its step lines and, under OUT/trace, one kineto trace
per DP rank over the profiled window. Per rank, `parity.busy.forwards` reads the trace's
forwards (each its tokens and its kernels: device start and end, the pass it belongs to); the
window's n-th forward is aligned to the record's line whose token counts match the run of
forwards from there. Each kernel's device seconds go to the op kind whose measure-ops points
launched it (`kernel_map.py`'s map, its most frequent op; `unmapped` otherwise), under its part
(target, or the drafter's pass). Each aligned step is priced on that rank's view by the backend
`reprice.py` builds (fit C's store and price list), and its terms are kept by op kind.

Writes, per stage (prefill, decode) and part, per op kind: in-situ seconds, priced seconds, and
the forward's span not covered by any kernel (`idle`). #5384 (e): each prefill rank-step's kinds are
[in situ, priced, priced by roofline], and `out` whether the step produces output (a finishing prefill,
whose decoder layers run on its last window's rows).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def kind_of(name: str) -> str:
    return (
        name.removeprefix("draft_kv ")
        .removeprefix("draft ")
        .removeprefix("op.")
        .removesuffix(".price_list")
    )


def union(spans):
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def main(argv):
    split = argv.index("--")
    p = argparse.ArgumentParser(prog="trace_attr.py")
    p.add_argument("--spike", required=True)
    p.add_argument("--record", required=True)
    p.add_argument("--kernels", required=True)
    p.add_argument("--traces", help="the kineto traces' directory, default RECORD/trace")
    p.add_argument("--steps", help="comma-separated steps: those alone")
    p.add_argument("--out", required=True)
    from compass.engines.atom.drive import runfile

    runfile.add_arguments(p)
    args, atom_args = p.parse_args(argv[:split]), argv[split + 1 :]
    sys.path.insert(0, args.spike)
    from compass.cost.json_file import read_json, read_jsonl
    from compass.engines.atom import run as compass_run
    from compass.engines.atom.drive import run as drive_run
    from compass.engines.atom.parity import busy
    from compass.pricing.step import step_labels
    from compass.cost.resolver import CostRefused
    from compass.pricing.step.step_linear import dummy_view

    kmap = {
        k: max(v, key=v.get)
        for k, v in json.loads(Path(args.kernels).read_text()).items()
    }
    record = Path(args.record)
    run = runfile.build(args, atom_args)
    machine = compass_run._machine(run)
    config = drive_run._config(atom_args, machine.value("device.arch"))
    env = read_json(record / "steps" / "dp0.engine.json")["env"]
    # a shape no graph in the store holds is traced lazily from ATOM's arguments
    # into the store (a scratch copy: SCattr), as a simulated run traces one
    run = {**run, compass_run.ATOM_ARGS: list(atom_args)}
    lazy = {"lazy_traces": 0, "lazy_trace_wall_seconds": 0}
    backend = compass_run.op_graph(run, config, machine, 1, lazy=lazy, env=env)
    ranks = sorted((record / "steps").glob("dp[0-9].jsonl"))
    lines = [read_jsonl(r) for r in ranks]
    got = step_labels.label_run(ranks, spans=[])
    views = [{s.step: s.view for s in samples} for samples, _ in got]
    traces = sorted(Path(args.traces or record / step_labels.TRACE).rglob("*.pt.trace.json.gz"))
    print("traces:", [str(t) for t in traces], flush=True)

    agg = defaultdict(
        lambda: defaultdict(lambda: [0.0, 0.0])
    )  # (stage, part) -> kind -> [real, priced]
    idle = defaultdict(float)
    span = defaultdict(float)
    steps_seen = defaultdict(int)
    steps_refused = defaultdict(int)
    per_step = defaultdict(dict)  # step -> rank -> forward
    prefill_steps = []
    # A trace's n-th forward is the record's line of its rank at the window's
    # first step plus n: the ranks step in lockstep, and the profiler starts on
    # every rank at once. The first step is where every rank's token sequence
    # (a dummy forward's tokens are 0) matches its record's lines at once.
    import re as _re

    got_fs = {}
    for trace in traces:
        r = int(_re.search(r"dp(\d+)_tp", str(trace)).group(1))
        got_fs[r] = busy.forwards(trace)
    tok_lines = {
        r: [0 if x["is_dummy_run"] else sum(row[0] for row in (x.get("rows") or [])) for x in lines[r]]
        for r in got_fs
    }
    n = min(len(fs) for fs in got_fs.values())
    want = {r: [f["tokens"] for f in fs[:n]] for r, fs in got_fs.items()}
    starts = None
    probe = min(60, n)
    for r, lt in tok_lines.items():
        here = {k for k in range(len(lt) - probe + 1) if lt[k : k + probe] == want[r][:probe]}
        starts = here if starts is None else starts & here
    if not starts:
        print("no common first step for the ranks' traces; token runs disagree", flush=True)
        for r in got_fs:
            print(r, want[r][:12], flush=True)
    # among the token matches, the start whose forward-to-forward intervals
    # match the record's (t_enter_ns) best over the window's first forwards
    def misfit(k):
        r0 = min(got_fs)
        fs, ls = got_fs[r0], lines[r0]
        m = min(200, n - 1, len(ls) - k - 1)
        err = 0.0
        for i in range(m):
            dt_trace = (fs[i + 1]["run"] - fs[i]["run"]) * 1e3
            dt_rec = ls[k + i + 1]["t_enter_ns"] - ls[k + i]["t_enter_ns"]
            err += abs(dt_trace - dt_rec)
        return err / max(m, 1) / 1e6

    k = min(starts, key=misfit) if starts else None
    if k is not None:
        print(f"{len(starts)} token-matching starts; chosen line {k}, mean interval misfit {misfit(k):.3f} ms"
              f" (the next best {sorted(misfit(x) for x in starts)[1] if len(starts) > 1 else float('nan'):.3f} ms)", flush=True)
    if k is not None:
        print(f"window: {n} forwards a rank from line {k} (step {lines[0][k]['step']})", flush=True)
        for r, fs in got_fs.items():
            for f, line in zip(fs[:n], lines[r][k:]):
                per_step[line["step"]][r] = (f, line)
    whole = sorted(st for st, d in per_step.items() if len(d) == len(lines))
    if args.steps:
        keep = {int(x) for x in args.steps.split(",")}
        whole = [st for st in whole if st in keep]
    print(f"steps traced on every rank: {len(whole)} of {len(per_step)}", flush=True)
    for step in whole:
        group = per_step[step]
        # each part's n-th collective kernel starts on every rank no earlier
        # than on its latest rank: the rest of it is the wait for the peers
        waits = defaultdict(float)
        kernels = {r: list(f["kernels"]) for r, (f, _) in group.items()}
        calls = {r: [j for j, kk in enumerate(ks) if busy.COLLECTIVE.search(kk[5])]
                 for r, ks in kernels.items()}
        if len({len(c) for c in calls.values()}) == 1:
            for i in range(len(next(iter(calls.values())))):
                last = max(kernels[r][calls[r][i]][0] for r in kernels)
                for r in kernels:
                    kk = kernels[r][calls[r][i]]
                    start = min(max(kk[0], last), kk[1])
                    waits[r, kk[3], kk[4]] += (start - kk[0]) / 1e6
                    kernels[r][calls[r][i]] = (start, *kk[1:])
        stages = set()
        for r, (f, line) in group.items():
            rows = line.get("rows") or []
            if not line["is_dummy_run"] and rows:
                stages.add("decode" if all(x[2] for x in rows) else "prefill")
        stage = "prefill" if "prefill" in stages else "decode" if stages else "dummy"
        step_rows = []
        for r, (f, line) in group.items():
            view = views[r].get(step)
            if view is None:
                peer = next((v[step] for v in views if step in v), None)
                view = dummy_view(peer) if peer is not None else None
            if view is None:
                continue
            busy_r = union([(k0, k1) for k0, k1, *_ in kernels[r]]) / 1e6
            kinds_r = defaultdict(lambda: [0.0, 0.0])
            roof_r = defaultdict(float)
            for k0, k1, _q, part, key, name, _g in kernels[r]:
                if part == "target" and key != "d_draft_kv_ns":
                    kinds_r[kmap.get(name, "unmapped: " + name[:80])][0] += (k1 - k0) / 1e6
            ctx = max((x[1] for x in (line.get("rows") or [])), default=0)
            for (rr, part, key), w in waits.items():
                if rr == r and part == "target" and key != "d_draft_kv_ns":
                    kinds_r["(collective wait for the peers)"][0] += w
            q = sum(x[0] for x in (line.get("rows") or [])) if not line["is_dummy_run"] else 0
            try:
                cost = backend.price(view)
            except CostRefused as refused:
                step_rows.append({"rank": r, "q": q, "busy": busy_r, "d_target": line.get("d_target_ns", 0) / 1e9, "priced": None})
                steps_refused[stage] += 1
                if steps_refused[stage] <= 3:
                    print(f"refused step {step} rank {r} ({stage}): {refused}", flush=True)
                continue
            steps_seen[stage] += 1
            for t in cost.terms:
                if not t.name.startswith("draft_kv "):
                    kinds_r[kind_of(t.name)][1] += t.seconds
                    # #5384 (e): a price list's term ends in `.price_list`; any other is its roofline
                    if not t.name.endswith(".price_list"):
                        roof_r[kind_of(t.name)] += t.seconds
            step_rows.append({"rank": r, "q": q, "ctx": ctx, "moe": line.get("moe_rows"), "busy": busy_r,
                              "d_target": line.get("d_target_ns", 0) / 1e9, "priced": cost.target_seconds,
                              "out": bool(getattr(view, "produces_output", False)),
                              "kinds": {k: v + [roof_r.get(k, 0.0)] for k, v in kinds_r.items() if max(v) > 1e-4}})
            for part, terms in (("target", cost.terms), ("draft", cost.draft_terms)):
                for t in terms:
                    nm = t.name
                    pp = "draft_kv" if nm.startswith("draft_kv ") else part
                    agg[stage, pp][kind_of(nm)][1] += t.seconds
            by_part = defaultdict(list)
            for start, stop, queued, part, key, name, grid in kernels[r]:
                pp = "draft_kv" if key == "d_draft_kv_ns" else (part or "handoff")
                agg[stage, pp][kmap.get(name, "unmapped: " + name[:60])][0] += (stop - start) / 1e6
                by_part[pp].append((start, stop))
            for (rr, part, key), w in waits.items():
                if rr == r:
                    pp = "draft_kv" if key == "d_draft_kv_ns" else (part or "handoff")
                    agg[stage, pp]["(collective wait for the peers)"][0] += w
            for pp, sp in by_part.items():
                lo, hi = min(a for a, _ in sp), max(b for _, b in sp)
                span[stage, pp] += (hi - lo) / 1e6
                idle[stage, pp] += (hi - lo - union(sp)) / 1e6
        if stage == "prefill":
            prefill_steps.append({"step": step, "ranks": step_rows})
    import re as _re2

    def group_of(kind):
        k = kind.lower()
        if kind == "(collective wait for the peers)" or busy.COLLECTIVE.search(kind) or _re2.search(
            r"nccl|rccl|moe:all_gatherv|moe:reduce_scatter|_c10d_functional|all_gather|reduce_scatter|all_to_all", k):
            return "collectives (with their waits)"
        if "fused_moe" in k or "moe_sorting" in k or "moe1_" in k or "gemm2_a4w4" in k or "moe_sort" in k:
            return "fused_moe_"
        if "fused_norm_rope_attn" in k:
            return "_fused_norm_rope_attn_rope_cast_fwd"
        if "sparse_attn" in k:
            return "sparse attention (drafter)"
        if "mqa_logits" in k or "top_k_per_row" in k or "indexer" in k or "block_maxima" in k:
            return "indexer"
        if "gemm_a8w8_blockscale" in k:
            return "gemm_a8w8_blockscale"
        if "gemm" in k or "mxpsh" in k or "flydsl" in k:
            return "other GEMMs"
        return "other"

    groups = {}
    for (stg, pp), d in agg.items():
        g = defaultdict(lambda: [0.0, 0.0])
        for kind, (rl, pr) in d.items():
            x = g[group_of(kind.removeprefix("unmapped: "))]
            x[0] += rl
            x[1] += pr
        groups[f"{stg} {pp}"] = {k: {"real_s": v[0], "priced_s": v[1]} for k, v in sorted(g.items(), key=lambda kv: -kv[1][0])}
    out = {
        f"{s} {pp}": {
            "steps": steps_seen[s],
            "refused": steps_refused[s],
            "span_s": span[s, pp],
            "idle_s": idle[s, pp],
            "kinds": {
                k: {"real_s": v[0], "priced_s": v[1]}
                for k, v in sorted(d.items(), key=lambda kv: -kv[1][0])
            },
        }
        for (s, pp), d in agg.items()
    }
    Path(args.out).write_text(json.dumps({"by_kind": out, "by_group": groups, "prefill_steps": prefill_steps,
                                          "lazy": {k: v for k, v in lazy.items() if not isinstance(v, dict)}}, indent=1))
    for key, g in groups.items():
        print(f"GROUPS {key}: " + "; ".join(f"{k} {v['real_s']:.3f}/{v['priced_s']:.3f}" for k, v in g.items()))
    print("lazy:", {k: v for k, v in lazy.items() if not isinstance(v, (list, dict))})
    for key, v in out.items():
        real = sum(x["real_s"] for x in v["kinds"].values())
        priced = sum(x["priced_s"] for x in v["kinds"].values())
        print(
            f"{key}: kernels {real:.3f} s, priced {priced:.3f} s, span {v['span_s']:.3f} s, idle {v['idle_s']:.3f} s"
        )
        for kind, x in list(v["kinds"].items())[:8]:
            print(f"   {kind}: real {x['real_s']:.4f} priced {x['priced_s']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
