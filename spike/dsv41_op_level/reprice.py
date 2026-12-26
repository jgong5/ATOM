# SPDX-License-Identifier: MIT
"""The op-level spike's re-pricing (steps 0.4 and 0.5): fresh reals' own steps
priced by the empirical op-level backend at the pin, and their host labels by
the re-keyed host laws.

    PYTHONPATH=<tree> python3 reprice.py --out DIR --real NAME=RECORD [--real ...]
        [--host] [--price-points PLAN_JSONL ...] [--lockstep] RUN_FLAGS... -- ATOM_ARGS...

RUN_FLAGS are `compass run`'s run-file flags (`runfile.add_arguments`:
``--op-graph --store S --device mi355x --ptl disabled --host-laws TOKEN``...),
built into the run file a `compass run --op-graph` server would read
(`runfile.build`). Each RECORD is a `compass record` directory. Per real:

- ``cost``: `validate.cost.cost_accuracy`'s report, as it prints it, of the
  backend `run.op_graph` builds from that run file, under the performance
  environment the real's engine file states, the way `validate` builds it
  for a simulated side (`validate.__main__._op_graph`). A record
  `cost_accuracy` refuses (`aiter_jit.cut_refusal`, rank records of unequal
  length) is refused here too.
- ``gates``: per stage and label, the priced steps' total error, per-step
  p10, p50, p90 error and each step's error (``errors``, for a cell's
  pooled percentiles): `cost_accuracy`'s ``priced`` group, graded and
  declared steps together, as a run charges them (a roofline answer is
  declared, so with no price list the graded group is empty). A step's stage is its ranks' lines': mixed when a
  rank's batch holds prefill and decode rows, else prefill when one holds
  prefill rows, else decode. Labels: target (`cost_accuracy`'s prefill and
  decode kinds) and draft. Each gate's ``methods``: the seconds of the terms
  `cost_accuracy` prices its steps by (a target's at the rank it prices the
  step as, a draft's at the rank it prices the draft at), by method and by
  source: the price list's, or the roofline's (any other source, analytical
  or declared, since a roofline leaf with a stated input is declared,
  `op_graph._term`), with the roofline share of their sum; the platform
  constant's (#5980's ``par.fork_join``, the spec's ``device.fork_join_s``,
  the drafter's too) apart from both and from its method's, as ``fork_join``
  (`validate accuracy`'s methods column) with its share, ``fork_join_share``;
  and the fork/join floor's (``par.resource_bound`` terms, the drafter's too)
  as ``floor_s`` with its share of that sum, ``floor_share``; ``mismatched``
  counts the steps whose rank chosen here costs other than `cost_accuracy`'s
  price, which a faithful choice leaves at 0.
- ``coverage``: refused steps with their reasons; priced seconds by method
  per kind (`cost_accuracy`'s, target terms alone) and, as the gates'
  ``methods``, by the gathered-rows bin of each step (G at its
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
- ``lockstep`` (with ``--lockstep``, an experiment, never a gate): each stage
  and label priced as if the DP group waited at every op kind, a step's
  price the sum over kinds of the largest rank's seconds of that kind, beside
  the group max `cost_accuracy` charges; its total error and per-step errors.

Writes DIR/<NAME>.json and DIR/<NAME>.cost.txt; prints the gates table.
With ``--host-only``, only ``host``, into DIR/<NAME>.host.json, for host laws
refitted after the device re-pricing.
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
#: The term a `resource_bound` `Par`'s roofline prices as, a drafter's
#: prefixed: the fork/join floor.
FLOOR = "par.resource_bound"
#: The term a replayed two-stream region's fork and join prices as, the spec's
#: ``device.fork_join_s`` (#5980, `op_graph.JOINED`), a drafter's prefixed, and
#: the ``methods`` column it is tallied in, `validate accuracy`'s name for it: a
#: platform constant, neither the price list's nor the roofline's.
JOINED, FORK_JOIN = "par.fork_join", "fork_join"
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


def tally(terms, into: dict) -> None:
    """Add each of `terms`' seconds to `into` under its method group and its
    source: ``price list`` for the price list's, else ``roofline``; a
    fork/join floor's (`FLOOR`) under ``floor`` too; the platform constant's
    (`JOINED`) under `FORK_JOIN` alone."""
    from compass.pricing.op.op_graph import LISTED
    from compass.pricing.step import accuracy

    for t in terms:
        p = t.provenance
        if t.name.endswith(JOINED):  # the platform's, apart from the roofline's
            into[FORK_JOIN] += t.seconds
            continue
        into[accuracy.method_group(p.method, p.validated)] += t.seconds
        into["price list" if p.source == LISTED else "roofline"] += t.seconds
        if t.name.endswith(FLOOR):
            into["floor"] += t.seconds


def share(seconds: dict) -> dict:
    """Seconds by method group and the platform constant's (`FORK_JOIN`),
    with the analytical share, and for `tally`'s seconds by source the
    roofline's and the price list's, with the roofline share and the
    platform constant's apart (``fork_join_share``); a share is None when
    nothing was priced or its seconds are not counted (`cost_accuracy`'s
    methods count no source); with `tally`'s ``floor``, its seconds and
    share."""
    from compass.cost.cost import GROUPS

    methods = {g: float(seconds[g]) for g in (*GROUPS, FORK_JOIN) if g in seconds}
    total = sum(methods.values())
    out = {
        **methods,
        "analytical_share": methods.get("analytical", 0.0) / total if total else None,
    }
    joined = methods.get(FORK_JOIN)
    if "roofline" in seconds or "price list" in seconds:
        roofline = float(seconds.get("roofline", 0.0))
        out |= {
            "price_list_s": float(seconds.get("price list", 0.0)),
            "roofline_s": roofline,
            "roofline_share": roofline / total if total else None,
        }
        joined = joined or 0.0
    if joined is not None:
        out["fork_join_share"] = joined / total if total else None
    if "floor" in seconds:
        floor = float(seconds["floor"])
        out |= {"floor_s": floor, "floor_share": floor / total if total else None}
    return out


def labelled(record: Path):
    """A record's run.json, rank files, their lines and `label_run`'s samples,
    refused where `cost_accuracy` refuses it (`aiter_jit.cut_refusal`, rank
    records of unequal length)."""
    from compass.cost.json_file import read_json, read_jsonl
    from compass.engines.atom.drive import aiter_jit
    from compass.engines.atom.features import tbo_split
    from compass.pricing.step import step_labels

    steps_dir = record / "steps"
    identity = read_json(record / "run.json")
    ranks = sorted(steps_dir.glob("dp*[0-9].jsonl"))
    records = [read_jsonl(r) for r in ranks]
    if built := aiter_jit.cut_refusal(identity, records):
        raise ValueError(f"{steps_dir} is not costed: {built}")
    held = {r.name: len(x) for r, x in zip(ranks, records)}
    if not ranks or max(held.values()) - min(held.values()) > 1:
        raise ValueError(f"{steps_dir} holds rank records of {held} lines")
    spans = step_labels.cut_spans(identity)
    got = step_labels.label_run(ranks, split_rule=tbo_split, spans=spans)
    return identity, ranks, records, [samples for samples, _ in got]


def reprice(name, record: Path, run, config, machine, points, host: bool, lockstep=False) -> dict:
    from compass.cost.json_file import read_json
    from compass.engines.atom import run as compass_run
    from compass.pricing.op.op_graph import gathered_off_default
    from compass.pricing.step import accuracy, step_linear_fit
    from compass.pricing.step.step_linear import dummy_view
    from compass.tools.validate import cost as validate_cost

    steps_dir = record / "steps"
    env = read_json(steps_dir / "dp0.engine.json")["env"]
    backend = compass_run.op_graph(run, config, machine, 1, env=env)
    identity, ranks, records, samples = labelled(record)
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
    for i, rank in enumerate(records):
        for line in rank:
            lines[line["step"]][i] = line
    views = [{s.step: s.view for s in rank} for rank in samples]
    # each step's ranks' feature rows, as `run_accuracy` joins them
    joined = step_linear_fit._groups(samples, "base", dummies=dummies)[0]
    groups = {next(iter(g.values()))[3]: g for g in joined}

    def costs_at(step):
        """Each rank's cost at `step`, as `run_accuracy` prices it: a rank
        that ran the step as a dummy forward at its dummy's view."""
        group = groups[step]
        peer = next(views[i][step] for i in group if step in views[i])
        return {i: priced(views[i].get(step) or dummy_view(peer)) for i in group}

    gates = defaultdict(
        lambda: {"real": [], "price": [], "step": [], "methods": defaultdict(float), "off": 0}
    )
    by_g = defaultdict(lambda: defaultdict(float))
    locked = defaultdict(lambda: {"real": [], "price": []})
    by_ranks = defaultdict(lambda: defaultdict(list))
    by_premium = defaultdict(list)
    dp = len(records)
    for kind in ("prefill", "decode", "draft"):
        for band, step, real, price_s in rows.get((accuracy.PRICED, kind), ()):
            stage = stage_of(list(lines[step].values()))
            label = "draft" if kind == "draft" else "target"
            gate = gates[stage, label]
            gate["real"].append(real)
            gate["price"].append(price_s)
            gate["step"].append(step)
            group, costs = groups[step], costs_at(step)
            if lockstep:  # experiment: every op kind a sync point of the DP group
                most = defaultdict(float)
                for c in costs.values():
                    held = defaultdict(float)
                    for t in c.draft_terms if kind == "draft" else c.terms:
                        held[kind_of(t.name)] += t.seconds
                    for k, v in held.items():
                        most[k] = max(most[k], v)
                locked[stage, label]["real"].append(real)
                locked[stage, label]["price"].append(sum(most.values()))
            # the rank `run_accuracy` prices the step as, and its draft at
            top = step_linear_fit.priced_rank(
                {i: (c.target_seconds, group[i][1]) for i, c in costs.items()}
            )
            if kind == "draft":
                busiest = max(
                    (i for i in group if step in views[i]), key=lambda i: group[i][1]
                )
                at_rank = costs[top if step in views[top] else busiest]
                tally(at_rank.draft_terms, gate["methods"])
                gate["off"] += at_rank.draft_seconds != price_s
                continue
            tally(costs[top].terms, gate["methods"])
            gate["off"] += costs[top].target_seconds != price_s
            error = price_s / real - 1.0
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
            tally(costs[top].terms, by_g[gbin])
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

    def gate_of(g) -> dict:
        errors = np.array(g["price"]) / np.array(g["real"]) - 1.0
        return {
            "steps": len(errors),
            "real_s": float(sum(g["real"])),
            "priced_s": float(sum(g["price"])),
            "total_error": float(sum(g["price"]) / sum(g["real"]) - 1.0),
            **{f"step_{k}": v for k, v in pct(errors).items() if k != "steps"},
            "methods": share(g["methods"]),
            "mismatched": g["off"],
            "errors": errors.tolist(),
        }

    result = {
        "record": str(record),
        "backend": report["backend"],
        "gates": {
            f"{stage} {label}": gate_of(g)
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
    if lockstep:
        result["lockstep"] = {
            f"{stage} {label}": {
                "steps": len(g["real"]),
                "real_s": float(sum(g["real"])),
                "priced_s": float(sum(g["price"])),
                "total_error": float(sum(g["price"]) / sum(g["real"]) - 1.0),
                "errors": (np.array(g["price"]) / np.array(g["real"]) - 1.0).tolist(),
            }
            for (stage, label), g in sorted(locked.items())
        }
    if host:
        result["host"] = host_check(samples, run)
        try:  # A3 never holds A1 and A2 back
            result["a3"] = a3_terms(record, gates, samples, run)
        except Exception as exc:  # noqa: BLE001
            result["a3_not_graded"] = f"{type(exc).__name__}: {exc}"
    return result, text


#: Each A3 metric's steps by stage: TTFT p90 the prefill and mixed steps, TPOT
#: p90 the decode steps, both throughputs every step.
A3_STAGES = {
    "ttft p90": ("prefill", "mixed"),
    "tpot p90": ("decode",),
    "throughput": ("prefill", "mixed", "decode"),
}
#: The host segments A3's h prices.
A3_SEGMENTS = ("W_pre", "W_launch", "E_out", "W_inputs")


def a3_terms(record, gates, samples, run) -> dict:
    """A3's device and host terms of one real on the steps of the client run
    `validate` grades (`validate.runs.graded`, its warmup left out): per
    metric, the priced and real seconds of the device (target and draft, the
    priced group as `cost_accuracy` charges a DP group's step once) and of the
    host's `A3_SEGMENTS` (`_host_price` over `_host_rows`, each segment the
    mean over the step's ranks that ran a forward), with e and h over
    B = device + host real seconds. The frontend's f is not computed here."""
    from compass.pricing.step import step_linear_fit as f
    from compass.tools.validate import runs

    graded = {line["step"] for line in runs.graded(record)[0]}
    device = defaultdict(lambda: [0.0, 0.0])  # step -> [priced, real]
    stage_of = {}
    for (stage, _), g in gates.items():
        for step, price, real in zip(g["step"], g["price"], g["real"]):
            device[step][0] += price
            device[step][1] += real
            stage_of[step] = stage
    host = run["host"]
    host = host[0] if isinstance(host, list) else host
    hosted = defaultdict(lambda: defaultdict(list))  # step -> segment -> [(p, r)]
    for rank in samples:
        for sample in rank:
            if getattr(sample.view, "dp_dummy", False):
                continue
            for kind, seg, x, seconds, _, launch in f._host_rows([sample]):
                if seg in A3_SEGMENTS and seconds > 0:
                    p = f._host_price(host, kind, seg, x, launch)
                    if p is not None:
                        hosted[sample.step][seg].append((p, seconds))
    out = {}
    for metric, stages in A3_STAGES.items():
        steps = [s for s in device if s in graded and stage_of[s] in stages]
        dp = sum(device[s][0] for s in steps)
        dr = sum(device[s][1] for s in steps)
        hp = hr = 0.0
        for s in steps:
            for pairs in hosted.get(s, {}).values():
                hp += sum(p for p, _ in pairs) / len(pairs)
                hr += sum(r for _, r in pairs) / len(pairs)
        base = dr + hr
        out[metric] = {
            "steps": len(steps),
            "device_priced_s": dp,
            "device_real_s": dr,
            "host_priced_s": hp,
            "host_real_s": hr,
            "e": (dp - dr) / base if base else None,
            "h": (hp - hr) / base if base else None,
        }
    return out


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
        (
            "stage label | steps | total | p10 | p50 | p90 | roofline share"
            " | platform constant | mismatched"
        ),
    ]
    for key, g in result["gates"].items():
        share_ = g["methods"]["roofline_share"]
        joined = g["methods"].get("fork_join_share")
        out.append(
            f"{key} | {g['steps']} | {g['total_error']:+.2%} | {g.get('step_p10', float('nan')):+.2%}"
            f" | {g.get('step_p50', float('nan')):+.2%} | {g.get('step_p90', float('nan')):+.2%}"
            f" | {'-' if share_ is None else f'{share_:.2%}'}"
            f" | {'-' if joined is None else f'{joined:.2%}'} | {g['mismatched']}"
        )
    refused = sum(r["steps"] for r in result["refused"].values())
    out.append(f"refused steps: {refused}")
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
    p.add_argument("--host-only", action="store_true")
    p.add_argument("--price-points", action="append", default=[])
    p.add_argument("--lockstep", action="store_true")
    runfile.add_arguments(p)
    args, atom_args = p.parse_args(argv[:split]), argv[split + 1 :]
    run = runfile.build(args, atom_args)
    if args.host_only:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for named in args.real:
            name, record = named.split("=", 1)
            checked = {"record": record, "host": host_check(labelled(Path(record))[3], run)}
            (out / f"{name}.host.json").write_text(json.dumps(checked, indent=1))
            print(f"== {name}: {record}")
            for seg, h in checked["host"].items():
                if h["checked"]:
                    print(f"host {seg}: median {h['median']:.3f} (p10 {h['p10']:.3f}, p90 {h['p90']:.3f}, {h['rows']} rows)")
        return
    machine = compass_run._machine(run)
    config = drive_run._config(atom_args, machine.value("device.arch"))
    points = measured_g(args.price_points)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for named in args.real:
        name, record = named.split("=", 1)
        result, text = reprice(
            name, Path(record), run, config, machine, points, args.host, args.lockstep
        )
        (out / f"{name}.json").write_text(json.dumps(result, indent=1, default=str))
        (out / f"{name}.cost.txt").write_text(text)
        print(table(name, result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
