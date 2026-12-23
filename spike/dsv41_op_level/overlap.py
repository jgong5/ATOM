# SPDX-License-Identifier: MIT
"""#5567: the two-stream overlap of #5075's traced c128 prefill window, split
into what a `Par` join's price already credits and what no price models.

    PYTHONPATH=<tree> python3 -P overlap.py --record REC --traces DIR \
        --kernels MAP.json --sd5 SD5.json --out OUT.json RUN_FLAGS... -- ATOM_ARGS...

REC, DIR and MAP are #5075's traced real, its kineto traces and its kernel map,
and RUN_FLAGS and ATOM_ARGS build the backend, all as #5075's `trace_attr.py`
takes them; SD5.json is that script's output on SD5. Over each prefill step of
the traced window, per rank holding tokens:

- in situ: the target pass's kernels as `parity.busy.forwards` reads them, by
  op kind (the kernel map's, ``unmapped`` for a kernel it does not map, which
  no price covers) and kind group (`trace_attr.py`'s), a collective's wait for
  its peers inside its kernel: their seconds, the union of their spans, and
  each instant two of them run at once by their pair of kinds (three or more
  apart);
- priced: the step's target re-priced, each graph priced whole, with what each
  `Par` join credits: its branches' prices less the prices it returns, by the
  kind group of each price (a `max` join drops its shorter branches; a
  `resource_bound` join its shorter branches, or all of them for its roofline
  where that binds), times the repeats around it.

Prints the window's table, in points of the rank-steps' d_target, beside SD5's
(`winsplit.py`'s rows of SD5.json): each group's after-join gap, as SD5's, but
without the seconds its unmapped kernels run beside another kernel, which get
their own row; the join credit inside it, and its own price miss (gap plus
credit). The in situ overlap splits into those unmapped kernels' seconds, the
joins' credit and what none models; the gaps, the overlap, outside kernels and
the rank-against-kind residual sum to the rank-step error. Then the overlap by
pair of kinds, and SD5's gate error, a group step's at its costliest rank.
"""

import argparse
import json
import multiprocessing
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

FLOOR = "par.resource_bound"
WAIT = "(collective wait for the peers)"


def group_of(kind: str) -> str:
    """`trace_attr.py`'s kind groups, as it writes them."""
    from compass.engines.atom.parity.busy import COLLECTIVE

    k = kind.lower()
    if (
        kind == WAIT
        or COLLECTIVE.search(kind)
        or re.search(
            r"nccl|rccl|moe:all_gatherv|moe:reduce_scatter|_c10d_functional"
            r"|all_gather|reduce_scatter|all_to_all",
            k,
        )
    ):
        return "collectives (with their waits)"
    if any(s in k for s in ("fused_moe", "moe_sort", "moe1_", "gemm2_a4w4")):
        return "fused_moe_"
    if "fused_norm_rope_attn" in k:
        return "_fused_norm_rope_attn_rope_cast_fwd"
    if "sparse_attn" in k:
        return "sparse attention (drafter)"
    if any(s in k for s in ("mqa_logits", "top_k_per_row", "indexer", "block_maxima")):
        return "indexer"
    if "gemm_a8w8_blockscale" in k:
        return "gemm_a8w8_blockscale"
    if "gemm" in k or "mxpsh" in k or "flydsl" in k:
        return "other GEMMs"
    return "other"


def kind_of(term: str) -> str:
    return term.removeprefix("op.").removesuffix(".price_list")


def instrument(op_graph) -> dict:
    """Patch `OpGraphBackend` so that a step's target `Par` joins add their
    credit by kind group to the returned dict's ``credit``, their count by
    policy to ``joins`` and the roofline's binds to ``floors``. Every step's
    graphs are priced whole (`_whole`), so no join hides in a plan's kept
    prices."""
    B, S = op_graph.OpGraphBackend, {
        "depth": 0,
        "mult": [1],
        "frames": [],
        "target": None,
    }
    price, graphs, priced = B.price, B._graphs, B._priced

    def _price(self, view):
        self._plans.clear()
        self._viewed.clear()
        S.update(credit=Counter(), joins=Counter(), floors=0)
        return price(self, view)

    def _graphs(self, view, at, region):
        S["target"] = id(region)
        return graphs(self, view, at, region)

    def _priced(self, region, view, refused, bound, pooled=False):
        if not S["depth"]:
            S["on"] = id(region) == S["target"]
        S["depth"] += 1
        if "repeat" in region:
            S["mult"].append(S["mult"][-1] * region["count"])
        if "par" in region:
            S["frames"].append({id(b): [] for b in region["par"]})
        try:
            got = priced(self, region, view, refused, bound, pooled)
        finally:
            S["depth"] -= 1
            if "repeat" in region:
                S["mult"].pop()
            frame = S["frames"].pop() if "par" in region else None
        if frame is not None and S["on"]:
            m = S["mult"][-1]
            S["joins"][region["join"]] += m
            for p in (p for b in frame.values() for p in b):
                S["credit"][group_of(kind_of(p[0]))] += m * p[1]
            for p in got:
                S["credit"][group_of(kind_of(p[0]))] -= m * p[1]
                S["floors"] += m * (p[0] == FLOOR)
        if S["frames"] and id(region) in S["frames"][-1]:
            S["frames"][-1][id(region)] = got
        return got

    B.price, B._graphs, B._priced = _price, _graphs, _priced
    return S


def sweep(spans) -> tuple:
    """The union of `spans` (start us, end us, kind) in seconds, and the
    seconds two of them run at once by their pair of kinds."""
    ev = sorted([(a, 1, g) for a, _, g in spans] + [(b, -1, g) for _, b, g in spans])
    on, last, union, pairs = Counter(), None, 0.0, Counter()
    for t, d, g in ev:
        if n := sum(on.values()):
            union += (t - last) / 1e6
            if n > 1:
                key = " / ".join(sorted(on.elements())) if n == 2 else "three or more"
                pairs[key] += (n - 1) * (t - last) / 1e6
        on[g] += d
        on += Counter()
        last = t
    return union, pairs


def main(argv):
    cut = argv.index("--")
    p = argparse.ArgumentParser(prog="overlap.py")
    for a in ("--record", "--traces", "--kernels", "--sd5", "--out"):
        p.add_argument(a, required=True)
    from compass.engines.atom.drive import runfile

    runfile.add_arguments(p)
    args, atom_args = p.parse_args(argv[:cut]), argv[cut + 1 :]
    from compass.cost.json_file import read_json, read_jsonl
    from compass.engines.atom import run as compass_run
    from compass.engines.atom.drive import run as drive_run
    from compass.engines.atom.parity import busy
    from compass.pricing.op import op_graph
    from compass.pricing.step import step_labels

    kmap = json.loads(Path(args.kernels).read_text())
    kmap = {k: max(v, key=v.get) for k, v in kmap.items()}
    traces = sorted(Path(args.traces).rglob("*.pt.trace.json.gz"))
    dps = [int(re.search(r"dp(\d+)_tp", str(t)).group(1)) for t in traces]
    with multiprocessing.get_context("spawn").Pool(len(traces)) as pool:
        fs = dict(zip(dps, pool.map(busy.forwards, traces)))
    record = Path(args.record)
    ranks = sorted((record / "steps").glob("dp[0-9].jsonl"))
    lines = [read_jsonl(r) for r in ranks]
    # The window's first forward is the line from which every rank's token
    # counts (a dummy's 0) match its forwards', as `trace_attr.py` aligns it.
    toks = [
        [0 if x["is_dummy_run"] else sum(w[0] for w in x.get("rows") or []) for x in ls]
        for ls in lines
    ]
    starts = set.intersection(
        *(
            {i for i in range(len(toks[r]) - 59) if toks[r][i : i + 60] == want}
            for r, want in ((r, [f["tokens"] for f in fs[r][:60]]) for r in fs)
        )
    )
    if len(starts) != 1:
        raise SystemExit(f"the traces' first forwards match {len(starts)} lines")
    k = starts.pop()

    S = instrument(op_graph)
    run = runfile.build(args, atom_args)
    machine = compass_run._machine(run)
    config = drive_run._config(atom_args, machine.value("device.arch"))
    env = read_json(record / "steps" / "dp0.engine.json")["env"]
    run = {**run, compass_run.ATOM_ARGS: list(atom_args)}
    backend = compass_run.op_graph(run, config, machine, 1, lazy={}, env=env)
    labelled = step_labels.label_run(ranks, spans=[])
    views = [{s.step: s.view for s in samples} for samples, _ in labelled]
    prefills = lambda x: x.get("rows") and not all(w[2] for w in x["rows"])
    rows = []
    for n in range(min(map(len, fs.values()))):
        group = {r: (fs[r][n], lines[r][k + n]) for r in sorted(fs)}
        if not any(prefills(x) for _, x in group.values() if not x["is_dummy_run"]):
            continue
        for r, (f, x) in group.items():
            if x["is_dummy_run"] or not x.get("rows"):
                continue
            spans = [
                (a, b, kmap.get(nm, "unmapped: " + nm[:60]))
                for a, b, _, part, _, nm, _ in f["kernels"]
                if part == "target"
            ]
            union, pairs = sweep(spans)
            real = Counter()
            for a, b, kind in spans:
                real[group_of(kind.removeprefix("unmapped: "))] += (b - a) / 1e6
            cost = backend.price(views[r][x["step"]])
            post = Counter()
            for t in cost.terms:
                if not t.name.startswith("draft_kv "):
                    post[group_of(kind_of(t.name))] += t.seconds
            rows.append(
                {"step": x["step"], "rank": r, "q": sum(w[0] for w in x["rows"]),
                 "d_target": x["d_target_ns"] / 1e9, "priced": cost.target_seconds,
                 "union": union, "real": real, "post": post, "pairs": pairs,
                 "credit": S["credit"], "joins": S["joins"], "floors": S["floors"]}
            )  # fmt: skip
    Path(args.out).write_text(json.dumps(rows, indent=0))
    table(rows, json.loads(Path(args.sd5).read_text()))


def table(rows, sd5):
    tot = defaultdict(Counter)
    for x in rows:
        for f in ("real", "post", "credit", "pairs", "joins"):
            tot[f].update(x[f])
    D, P, U = (sum(x[f] for x in rows) for f in ("d_target", "priced", "union"))
    K, C = sum(tot["real"].values()), sum(tot["credit"].values())
    # The seconds an unmapped kernel, which no price covers, runs beside
    # another kernel: in its group's in situ seconds and in the overlap alike.
    hid = Counter()
    for key, s in tot["pairs"].items():
        if un := [k for k in key.split(" / ") if k.startswith("unmapped: ")]:
            hid[group_of(un[0].removeprefix("unmapped: "))] += s
    H = sum(hid.values())
    steps = sd5["prefill_steps"]
    sd = {(s["step"], x["rank"]): x for s in steps for x in s["ranks"] if x["q"]}
    dt, busy = (sum(x[f] for x in sd.values()) for f in ("d_target", "busy"))
    p5 = sum(x["priced"] for x in sd.values())
    g5 = sd5["by_group"]["prefill target"]
    k5, q5 = (sum(v[f] for v in g5.values()) for f in ("real_s", "priced_s"))
    gate = sum(max(x["priced"] for x in s["ranks"]) for s in steps) / sum(
        min(x["d_target"] for x in s["ranks"] if x["q"]) for s in steps
    )
    pt, p5t = (lambda s: f"{100 * s / D:+.2f}"), (lambda s: f"{100 * s / dt:+.2f}")
    print(
        f"rank-steps {len(rows)} (SD5's {len(sd)}) of {len({x['step'] for x in rows})} steps: "
        f"d_target {D:.2f} s, priced {P:.2f} s, error {100 * (P / D - 1):+.1f}% (SD5's gate "
        f"error, a step's costliest rank, {100 * (gate - 1):+.1f}%); target kernels "
        f"{K:.2f} s, their union {U:.2f} s (SD5's busy {busy:.2f} s)\n"
        f"joins {dict(tot['joins'])}, the roofline binding at "
        f"{sum(x['floors'] for x in rows)}; largest |priced - SD5's| of a rank-step "
        f"{max(abs(x['priced'] - sd[x['step'], x['rank']]['priced']) for x in rows):.1e} s"
    )
    print("| row | SD5 | restated | join credit inside | own price miss |")
    print("|---|---|---|---|---|")
    gaps = {
        g: tot["post"][g] - tot["real"][g] + hid[g] for g in set(g5) | set(tot["real"])
    }
    for g in sorted(gaps, key=gaps.get):
        s5 = p5t(g5[g]["priced_s"] - g5[g]["real_s"]) if g in g5 else ""
        c = tot["credit"][g]
        print(f"| {g} | {s5} | {pt(gaps[g])} | {pt(c)} | {pt(gaps[g] + c)} |")
    print(f"| unmapped kernels beside another (priced 0) | | {pt(-H)} | | |")
    print(f"| two-stream overlap | {p5t(k5 - busy)} | {pt(K - U)} | | |")
    print(f"| of it, unmapped kernels beside another | | {pt(H)} | | |")
    print(f"| of it, credited by a join | | {pt(C)} | | |")
    print(f"| of it, modeled by none | | {pt(K - U - H - C)} | | |")
    print(f"| outside kernels | {p5t(busy - dt)} | {pt(U - D)} | | |")
    res = P - sum(tot["post"].values())
    print(f"| rank against kind residual | {p5t(p5 - q5)} | {pt(res)} | | |")
    print(f"| sum | {p5t(p5 - dt)} | {pt(P - D)} | | |")
    print(
        "| in situ overlap, by pair of kinds, over 1 ms | s | points |\n|---|---|---|"
    )
    for key, s in tot["pairs"].most_common():
        if s >= 1e-3:
            print(f"| {key} | {s:.4f} | {pt(s)} |")
    rest = sum(s for s in tot["pairs"].values() if s < 1e-3)
    print(f"| the rest | {rest:.4f} | {pt(rest)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
