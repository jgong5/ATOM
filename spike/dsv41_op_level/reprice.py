# SPDX-License-Identifier: MIT
"""The op-level spike's re-pricing (steps 0.4 and 0.5): fresh reals' own steps
priced by the empirical op-level backend at the pin, and their host labels by
the re-keyed host laws.

    PYTHONPATH=<tree> python3 reprice.py --out DIR --real NAME=RECORD [--real ...]
        [--host] [--price-points PLAN_JSONL ...] RUN_FLAGS... -- ATOM_ARGS...

RUN_FLAGS are `compass run`'s run-file flags (`runfile.add_arguments`:
``--op-graph --store S --device mi355x --ptl disabled --host-laws TOKEN``...),
built into the run file a `compass run --op-graph` server would read
(`runfile.build`). Each RECORD is a `compass record` directory. Per real:

- ``cost``: `validate.cost.cost_accuracy`'s report, as it prints it, of the
  backend `run.op_graph` builds from that run file, under the performance
  environment the real's engine file states, the way `validate` builds it
  for a simulated side (`validate.__main__._op_graph`).
- ``gates``: per stage and label, the priced steps' total error and per-step
  p10, p50, p90 error: `cost_accuracy`'s ``priced`` group, graded and
  declared steps together, as a run charges them (a roofline answer is
  declared, so with no price list the graded group is empty). A step's stage is its ranks' lines': mixed when a
  rank's batch holds prefill and decode rows, else prefill when one holds
  prefill rows, else decode. Labels: target (`cost_accuracy`'s prefill and
  decode kinds) and draft.
- ``coverage``: refused steps with their reasons; priced seconds by method
  and the roofline share (analytical over all priced seconds) per kind,
  and per stage and by the gathered-rows bin of each step (G at its
  default; at a G the measured points (`--price-points`, `measure ops`'
  plan.jsonl) hold at that step's T; at another).
- ``dp``: per decode rung, the per-step p50 by how many ranks ran a forward;
  prefill per-step p50 by the DP group's phase premium bin, from each rank's
  priced target terms: A its attention over cached history (`HISTORY`), R
  the rest; premium = (max A + max R) / max(A + R) - 1.
- ``host`` (with ``--host``): per host segment of the run file's host laws,
  the median of priced over real of each fresh real's host labels
  (`step_linear_fit._host_price` over `_host_rows`, as `host_held_out`
  does with the re-keyed entry in place of a refit), with p10 and p90.

Writes DIR/<NAME>.json and DIR/<NAME>.cost.txt; prints the gates table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

#: The op kinds of a DP prefill's attention over cached history, at the pin:
#: V4.1's fused sparse attention and its indexer's scores and top-k.
HISTORY = (
    "aiter._fused_norm_rope_attn_rope_cast_fwd.default",
    "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits",
    "aiter_routed.top_k_per_row_decode.default",
)
PREMIUM_BINS = (0.005, 0.02, 0.05, 0.10)
SEGMENTS = ("W_pre", "W_launch", "E_out", "W_inputs")


def stage_of(lines: list[dict]) -> str:
    """A step's stage, from its ranks' lines that ran a forward."""
    kinds = set()
    for line in lines:
        if line["is_dummy_run"] or "rows" not in line:
            continue
        decode = {bool(r[2]) for r in line["rows"]}
        kinds.add(
            "mixed" if len(decode) == 2 else "decode" if decode == {True} else "prefill"
        )
    return (
        "mixed" if "mixed" in kinds else "prefill" if "prefill" in kinds else "decode"
    )


def pct(errors) -> dict:
    e = np.asarray(errors, dtype=float)
    if not len(e):
        return {"steps": 0}
    p10, p50, p90 = np.percentile(e, (10, 50, 90))
    return {"steps": len(e), "p10": float(p10), "p50": float(p50), "p90": float(p90)}


def kind_of(term: str) -> str:
    return term.removeprefix("op.").removesuffix(".price_list")


def premium_bin(p: float) -> str:
    edges = ("<0.5%", "0.5-2%", "2-5%", "5-10%")
    for edge, name in zip(PREMIUM_BINS, edges):
        if p < edge:
            return name
    return ">10%"


def measured_g(paths) -> dict:
    """{T: {G}} of every prefill point the plans measured."""
    held = defaultdict(set)
    for path in paths:
        for text in Path(path).read_text().splitlines():
            shape = json.loads(text).get("shape", "")
            if shape.startswith("prefill"):
                fields = dict(p.split("=") for p in shape.split()[1:] if "=" in p)
                if "T" in fields:
                    held[int(fields["T"])].add(
                        int(fields["G"]) if "G" in fields else None
                    )
    return held


def reprice(name, record: Path, run, config, machine, points, host: bool) -> dict:
    from compass.cost.json_file import read_json, read_jsonl
    from compass.engines.atom import run as compass_run
    from compass.engines.atom.features import tbo_split
    from compass.pricing.op.op_graph import gathered_off_default
    from compass.pricing.step import accuracy, step_labels
    from compass.pricing.step.step_linear import dummy_view
    from compass.tools.validate import cost as validate_cost

    steps_dir = record / "steps"
    env = read_json(steps_dir / "dp0.engine.json")["env"]
    backend = compass_run.op_graph(run, config, machine, 1, env=env)
    identity = read_json(record / "run.json")
    ranks = sorted(steps_dir.glob("dp*[0-9].jsonl"))
    records = [read_jsonl(r) for r in ranks]
    spans = step_labels.cut_spans(identity)
    labelled = step_labels.label_run(ranks, split_rule=tbo_split, spans=spans)
    samples = [got for got, _ in labelled]
    dummies = [frozenset(s["step"] for s in x if s["is_dummy_run"]) for x in records]
    number = [int(r.name[2:-6]) for r in ranks]
    cards = validate_cost._cards(identity, number)

    memo, price = {}, backend.price

    def priced(view):
        key = id(view)
        if key not in memo:
            memo[key] = (view, price(view))
        return memo[key][1]

    backend.price = priced
    captured = []

    def summary(rows, aside=0, _real=accuracy._summary):
        captured.append(list(rows))
        return _real(rows, aside)

    with patch.object(accuracy, "_summary", summary):
        report = accuracy.run_accuracy(samples, backend, None, dummies, cards, None)
    rows = {}
    at = iter(captured)
    for group in ("graded", accuracy.PRICED, "validated", "unvalidated", "declared"):
        for kind in report[group]:
            rows[group, kind] = next(at)
    text = validate_cost._text({"record": str(steps_dir), **report})

    lines = defaultdict(dict)  # step -> rank -> line
    for i, held in enumerate(records):
        for line in held:
            lines[line["step"]][i] = line
    views = [{s.step: s.view for s in rank} for rank in samples]

    def costs_at(step, kind):
        """Each rank's cost at `step`; a rank that ran a prefill step as a
        dummy forward at its dummy view, as a run prices it (a decode's: 0 s)."""
        held = {i: v[step] for i, v in enumerate(views) if step in v}
        peer = next(iter(held.values()))
        out = {}
        for i in lines[step]:
            if i in held:
                out[i] = priced(held[i])
            elif kind == "prefill":
                out[i] = backend.price(dummy_view(peer))
        return out

    gates = defaultdict(lambda: {"real": [], "price": []})
    by_g = defaultdict(lambda: defaultdict(float))
    by_stage_method = defaultdict(lambda: defaultdict(float))
    by_ranks = defaultdict(lambda: defaultdict(list))
    by_premium = defaultdict(list)
    dp = len(records)
    for kind in ("prefill", "decode", "draft"):
        for band, step, real, price_s in rows.get((accuracy.PRICED, kind), ()):
            stage = stage_of(list(lines[step].values()))
            label = "draft" if kind == "draft" else "target"
            gates[stage, label]["real"].append(real)
            gates[stage, label]["price"].append(price_s)
            if kind == "draft":
                continue
            error = price_s / real - 1.0
            costs = costs_at(step, kind)
            top = max(costs, key=lambda i: costs[i].target_seconds)
            line = lines[step][top]
            tokens = sum(r[0] for r in line.get("rows", ()))
            phase = "decode" if kind == "decode" else "prefill"
            drafts = 0
            if phase == "decode":
                drafts = min(r[0] for r in line["rows"]) - 1
                tokens = line.get("rung") or len(line["rows"])
            off = gathered_off_default(phase, tokens, line.get("moe_rows"), dp, drafts)
            if off is None:
                gbin = "default G"
            elif off in points.get(tokens, ()):
                gbin = "measured G at T"
            else:
                gbin = "other G"
            for t in costs[top].terms:
                group = accuracy.method_group(
                    t.provenance.method, t.provenance.validated
                )
                by_g[gbin][group] += t.seconds
                by_stage_method[stage][group] += t.seconds
            if kind == "decode":
                ran = sum(1 for x in lines[step].values() if not x["is_dummy_run"])
                by_ranks[band][ran].append(error)
            else:
                a = {
                    i: sum(t.seconds for t in c.terms if kind_of(t.name) in HISTORY)
                    for i, c in costs.items()
                }
                r = {i: c.target_seconds - a[i] for i, c in costs.items()}
                whole = max(a[i] + r[i] for i in costs)
                premium = (
                    (max(a.values()) + max(r.values())) / whole - 1.0 if whole else 0.0
                )
                by_premium[premium_bin(premium)].append(error)

    def share(methods):
        total = sum(methods.values())
        return {
            **{k: float(v) for k, v in methods.items()},
            "roofline_share": (
                float(methods.get("analytical", 0.0) / total) if total else None
            ),
        }

    result = {
        "record": str(record),
        "backend": report["backend"],
        "gates": {
            f"{stage} {label}": {
                "steps": len(g["real"]),
                "real_s": float(sum(g["real"])),
                "priced_s": float(sum(g["price"])),
                "total_error": float(sum(g["price"]) / sum(g["real"]) - 1.0),
                **{
                    f"step_{k}": v
                    for k, v in pct(
                        np.array(g["price"]) / np.array(g["real"]) - 1.0
                    ).items()
                    if k != "steps"
                },
            }
            for (stage, label), g in sorted(gates.items())
        },
        "refused": {
            band: {
                "steps": r["steps"],
                "real_s": r["real_s"],
                "reasons": dict(r["reasons"].most_common(5)),
            }
            for band, r in report["refused"].items()
        },
        "methods": {kind: share(m) for kind, m in report["methods"].items()},
        "methods_by_stage": {s: share(m) for s, m in by_stage_method.items()},
        "methods_by_g": {g: share(m) for g, m in by_g.items()},
        "terms": report["terms"],
        "warm": len(report["warm"]),
        "set_aside": report["set_aside"],
        "cut": report["cut"],
        "dp_ranks_by_rung": {
            band: {n: pct(e) for n, e in sorted(by.items())}
            for band, by in by_ranks.items()
        },
        "dp_premium": {b: pct(e) for b, e in by_premium.items()},
    }
    if host:
        result["host"] = host_check(samples, run)
    return result, text


def host_check(samples, run) -> dict:
    from compass.pricing.step import step_labels
    from compass.pricing.step import step_linear_fit as f

    host = run["host"]
    host = host[0] if isinstance(host, list) else host
    flat = [s for rank in samples for s in rank]
    of = f._with_save_poll() if step_labels.save_poll_on() else None
    ratios = defaultdict(list)
    for kind, segment, x, seconds, _, launch in f._host_rows(flat, launch_of=of):
        p = f._host_price(host, kind, segment, x, launch)
        if p is not None and seconds > 0:
            ratios[f"{kind} {segment}"].append(p / seconds)
    out = {}
    for name, r in sorted(ratios.items()):
        q = np.percentile(r, (10, 50, 90))
        out[name] = {
            "rows": len(r),
            "p10": float(q[0]),
            "median": float(q[1]),
            "p90": float(q[2]),
            "checked": name.split()[-1] in SEGMENTS,
            "within": bool(0.95 <= q[1] <= 1.05),
        }
    return out


def table(name: str, result: dict) -> str:
    out = [
        f"== {name}: {result['record']}",
        "stage label | steps | total | p10 | p50 | p90",
    ]
    for key, g in result["gates"].items():
        out.append(
            f"{key} | {g['steps']} | {g['total_error']:+.2%} | {g.get('step_p10', float('nan')):+.2%}"
            f" | {g.get('step_p50', float('nan')):+.2%} | {g.get('step_p90', float('nan')):+.2%}"
        )
    refused = sum(r["steps"] for r in result["refused"].values())
    out.append(f"refused steps: {refused}")
    for kind, m in result["methods"].items():
        out.append(f"methods {kind}: roofline share {m['roofline_share']:.2%}")
    for name_, h in result.get("host", {}).items():
        if h["checked"]:
            out.append(
                f"host {name_}: median {h['median']:.3f} (p10 {h['p10']:.3f}, p90 {h['p90']:.3f}, {h['rows']} rows)"
            )
    return "\n".join(out)


def main(argv: list[str]) -> None:
    from compass.engines.atom import run as compass_run
    from compass.engines.atom.drive import run as drive_run
    from compass.engines.atom.drive import runfile

    split = argv.index("--")
    p = argparse.ArgumentParser(prog="reprice.py")
    p.add_argument("--out", required=True)
    p.add_argument("--real", action="append", required=True, metavar="NAME=RECORD")
    p.add_argument("--host", action="store_true")
    p.add_argument("--price-points", action="append", default=[])
    runfile.add_arguments(p)
    args, atom_args = p.parse_args(argv[:split]), argv[split + 1 :]
    run = runfile.build(args, atom_args)
    machine = compass_run._machine(run)
    config = drive_run._config(atom_args, machine.value("device.arch"))
    points = measured_g(args.price_points)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for named in args.real:
        name, record = named.split("=", 1)
        result, text = reprice(
            name, Path(record), run, config, machine, points, args.host
        )
        (out / f"{name}.json").write_text(json.dumps(result, indent=1, default=str))
        (out / f"{name}.cost.txt").write_text(text)
        print(table(name, result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
