# SPDX-License-Identifier: MIT
"""`python -m atom.compass.validate.bound`: the analytical price, at most the
measured device time on every measured step, at step and at op level.

    python -m atom.compass.validate.bound --model M [--tp N] --device DEV
        --ptl PTL [--stack STACK] [--ratios-from DEVICE] --store S [--ops DIR]
        [--law] RECORD... [-- ATOM args]

The spec is DEV's datasheet with the readings S holds for it at PTL
(`fit.device.compose`). A RECORD is a real run's directory, its step record in
`steps/`. Each forward
there that is not a DP dummy run is priced at step level by the step roofline,
over the modules `run.modules.walk` reads off the meta build ATOM's arguments
configure and its block drafter's (`run.modules.drafter`), as a simulated run
walks them, and at op level by `OpGraphBackend`, over the `op_graph`s `compass
trace ops` published in S for the spec's arch; both price the rows a replayed
graph pads to, and the op level a target and drafter at the widths and rows a
line states they ran at (`target_bs`, `draft_bs`, `draft_moe_rows`,
`draft_rows`).
Each price is compared with the step's device busy time,
`d_busy_ns`, or on an MTP record the target's, `d_target_ns`, plus on a step
that samples a block drafter's draft-KV pass, `d_draft_kv_ns`, which runs
before `forward_done_event`. On an MTP record only the target's price is
compared, that pass's included; the drafter's is reported apart.
With `--ratios-from`, the prices are DEV's datasheet peaks at the ratios of
the readings S holds for DEVICE, a device name a datasheet states, else its
committed copy, as `compass fit device --assume-from` takes them
(`fit.device.assumed_entry`): run on a device's own records, the report is
the error of projecting it from the other.

A data-parallel step (one with `moe_rows`) is read off every rank's line at
that step: its `moe_tokens` is the group's scheduled tokens, a dummy rank's
one, and its `group_prefills` says some rank's line there, not a dummy run,
holds a prefill row (`step_labels.group_prefills`). Under `--enable-tbo` a
step's two-batch-overlap split, one rank's included, is the one ATOM's
prefill rule agrees over its ranks' lines (`features.tbo_split`).

Gate: a step priced above its measured time is a violation, named by its
costliest term, an op kind (`op.<kind>`) or a module kind (`roofline.<kind>`).
Any violation fails the gate and exits with status 1. With none, any refusal
makes the result a coverage report, its reasons counted by step.

Reported, not gated: per granularity and phase (decode, prefill, mixed), the
distribution of measured over analytical; the analytical seconds by the
roofline part that set them (`CostTerm.by_bound`), and those of a term no part
set, an overlapped step's, `unattributed`; and the records ranked by tokens a
second over the steps priced at that granularity, analytical against
measured: whether measured's fastest is analytical's fastest (top-1), or
among its first three (top-3); and per phase the drafter's analytical seconds.

Per op kind (`--ops`, a `measure ops --plan` run's `--out`): each point its
plan.jsonl holds measured, its cold time over the analytical price of the same
leaf at the point's shape and rows (`op_work.work`, `work.price`), as a
distribution per op kind and phase, with the points priced above their
measured time counted. Not gated: the bound holds per step, not per leaf. A
point whose leaf the analytical price refuses is counted by its reason; one
the plan refused to measure is counted apart.

Per step, the step linear law over the step roofline (`--law`): each step the
gate prices at step level is priced too by the step linear law S holds at
its record's key (`dp0.key.json`: its model, its engine config less its
graph sets and its ATOM source, on the spec's platform; the newest fit
there), built as a simulated run builds that backend. Reported per phase,
with the lowest ratio, its step, and the roofline's margin, 1 less the lowest
ratio, 0 where no step is below. A step either backend refuses is counted by
its reason. Not gated: a law below the roofline is no violation.

Refused: a record whose engine block (`dp<r>.engine.json`, else the `engine`
of `dp<r>.key.json`) states another TP width, KV cache format or
context-parallel width, 1 where it states none, than ATOM's arguments
resolve; two-batch overlap of decode steps, whose split no step line states;
a data-parallel step some rank's record lacks; a
step of an MTP record without `d_target_ns`, whose `d_busy_ns` holds the
draft, which the gate does not compare. Refused too: a record, or an `--ops`
run, whose engine block states another performance environment (`env`) than
this process's, each variable named: this process builds the model and keys
the op graphs under its own.
"""

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from compass.cost.cost import fold_parts
from compass.cost.provenance import Refusal
from compass.cost.shape import sum_tokens
from compass.cost.work import COMM, KERNEL
from compass.engines.atom.features import tbo_split
from compass.pricing import BatchView, CostRefused, RequestShape
from compass.pricing.step.step_labels import group_prefills, group_tokens

PROG = "python -m atom.compass.validate.bound"
SOURCE = "validate-bound"
PHASES = ("decode", "prefill", "mixed")
#: Priced seconds by the roofline part that set them, and those no part set.
UNATTRIBUTED = "unattributed"
BY_BOUND = (*KERNEL, *COMM, UNATTRIBUTED)
#: The engine fields a record must state as ATOM's arguments resolve them.
PRICED = ("tensor_parallel_size", "kv_cache_dtype")
PARTIAL = (
    "a data-parallel step some rank's record lacks: the group's token count "
    "and two-batch-overlap split, which its price reads, are unknown"
)
UNSPLIT = (
    "a step of an MTP record without `d_target_ns`: its `d_busy_ns` holds the "
    "draft, which the gate does not compare"
)


def steps(record, tbo=False, mtp=False):
    """Each forward of `record`'s ranks but DP dummy runs, as its name, its
    batch view or the `Refusal` it is counted by, and its measured device
    seconds. `tbo` is ATOM's `enable_tbo`; `mtp` says the run drafts, which
    any line with `d_target_ns` also says."""
    paths = sorted(Path(record, "steps").glob("dp*[0-9].jsonl"))
    ranks = [
        {s["step"]: s for s in map(json.loads, p.read_text().splitlines())}
        for p in paths
    ]
    mtp = mtp or any("d_target_ns" in s for r in ranks for s in r.values())
    prefills = group_prefills(r.values() for r in ranks)
    for step in sorted(set().union(*ranks)):
        lines = [r.get(step) for r in ranks]
        whole = None not in lines
        # num_tokens_across_dp: every rank's scheduled tokens, a dummy's one.
        group = group_tokens(lines)
        split = tbo_split(lines) if tbo and whole else None
        for path, s in zip(paths, lines):
            if s is None or s["is_dummy_run"]:
                continue
            if "d_busy_ns" not in s:
                raise ValueError(f"{path} has no device windows (`d_busy_ns`)")
            name = f"{record} {path.stem} step {step}"
            dp = s.get("moe_rows") is not None
            if dp and not whole:
                yield name, Refusal(SOURCE, PARTIAL), None
                continue
            if mtp and "d_target_ns" not in s:
                yield name, Refusal(SOURCE, UNSPLIT), None
                continue
            view = BatchView(
                tuple(RequestShape(q, c, bool(d)) for q, c, d in s["rows"]),
                graph_rows=s["rung"],
                moe_routed_rows=s.get("moe_rows"),
                draft_moe_routed_rows=s.get("draft_moe_rows"),
                draft_bs=s.get("draft_bs"),
                draft_rows=s.get("draft_rows"),
                target_bs=s.get("target_bs"),
                produces_output=s["produces_output"],
                micro_batch_tokens=split,
                moe_tokens=group if dp else None,
                group_prefills=dp and step in prefills,
            )
            measured = s.get("d_target_ns", s["d_busy_ns"])
            if "d_target_ns" in s and s["produces_output"]:
                # A block drafter's draft-KV pass precedes forward_done_event.
                measured += s.get("d_draft_kv_ns", 0)
            yield name, view, measured * 1e-9


def _phase(view: BatchView) -> str:
    if view.prefill and view.decode:
        return "mixed"
    return "prefill" if view.prefill else "decode"


def gate(records, backends: dict, tbo=False, mtp=False) -> dict:
    """The gate and its reports for `records`, every step priced by each of
    `backends`, a granularity's name to its `CostBackend`; `tbo` and `mtp` as
    `steps` reads them."""
    report = {}
    for level, backend in backends.items():
        violations, refused, rates, unpriced = [], Counter(), {}, 0
        seconds = {p: [] for p in PHASES}  # (measured, priced) per step
        parts = {p: [] for p in PHASES}  # each term's seconds by bound
        drafts = Counter()  # the drafter's seconds by phase
        for record in records:
            tokens = measured_s = priced_s = 0.0
            for name, view, measured in steps(record, tbo, mtp):
                cost = _priced(backend, view)
                if isinstance(cost, tuple):
                    refused.update(str(r) for r in dict.fromkeys(cost))
                    unpriced += 1
                    continue
                priced = cost.target_seconds
                seconds[_phase(view)].append((measured, priced))
                if cost.draft_terms:
                    drafts[_phase(view)] += cost.draft_seconds
                parts[_phase(view)] += [
                    t.by_bound or {UNATTRIBUTED: t.seconds} for t in cost.terms
                ]
                tokens += sum_tokens(view.requests)
                measured_s, priced_s = measured_s + measured, priced_s + priced
                if priced > measured:
                    top = max(cost.terms, key=lambda t: t.seconds)
                    violations.append(
                        {
                            "step": name,
                            "phase": _phase(view),
                            "measured_s": measured,
                            "priced_s": priced,
                            "named": top.name,
                            "named_s": top.seconds,
                        }
                    )
            if priced_s:
                rates[str(record)] = (tokens / measured_s, tokens / priced_s)
        steps_priced = sum(map(len, seconds.values()))
        verdict = "fail" if violations else "coverage report" if refused else "pass"
        report[level] = {
            "verdict": verdict,
            "steps": steps_priced,
            "steps_refused": unpriced,
            "violations": violations,
            "refused": dict(refused.most_common()),
            "measured_over_analytical": {
                p: _spread([m / a for m, a in s]) for p, s in seconds.items() if s
            },
            "analytical_s": {
                p: {"total": sum(a for _, a in s), **_spread([a for _, a in s])}
                for p, s in seconds.items()
                if s
            },
            "by_bound": {
                p: dict.fromkeys(BY_BOUND, 0.0) | fold_parts(s)
                for p, s in parts.items()
                if s
            },
            "ranking": _ranking(rates),
            "draft_s": dict(drafts),
        }
    return report


def _priced(backend, view):
    """`backend`'s cost of `view`, a step's view or the `Refusal` it is
    counted by, or the refusals declining it."""
    if isinstance(view, Refusal):
        return (view,)
    try:
        return backend.price(view)
    except CostRefused as e:
        return e.declined


def law(records, roofline, laws: dict, tbo=False, mtp=False) -> dict:
    """Each step of `records` that `steps` yields, `tbo` and `mtp` as it reads
    them, priced by the step roofline `roofline` and by its record's step
    linear law, `laws`' backend for that record: per phase the law's price
    over the roofline's; the lowest ratio, with its step; and the margin, 1
    less the lowest ratio, 0 where no step is below. A step either refuses is
    counted by each reason."""
    ratios, refused, unpriced, lowest = {p: [] for p in PHASES}, Counter(), 0, None
    for record in records:
        for name, view, _ in steps(record, tbo, mtp):
            roof, by_law = (_priced(b, view) for b in (roofline, laws[record]))
            declined = [c for c in (roof, by_law) if isinstance(c, tuple)]
            if declined:
                either = dict.fromkeys(r for c in declined for r in c)
                refused.update(str(r) for r in either)
                unpriced += 1
                continue
            ratio = by_law.target_seconds / roof.target_seconds
            ratios[_phase(view)].append(ratio)
            if lowest is None or ratio < lowest["ratio"]:
                lowest = {
                    "step": name,
                    "phase": _phase(view),
                    "ratio": ratio,
                    "law_s": by_law.target_seconds,
                    "roofline_s": roof.target_seconds,
                }
    return {
        "steps": sum(map(len, ratios.values())),
        "steps_refused": unpriced,
        "refused": dict(refused.most_common()),
        "law_over_roofline": {
            p: {"steps": len(r), "below": sum(x < 1 for x in r), **_spread(r)}
            for p, r in ratios.items()
            if r
        },
        "lowest": lowest,
        "margin": None if lowest is None else max(0.0, 1.0 - lowest["ratio"]),
    }


def _spread(values) -> dict:
    """The min, p10, median, p90 and max of `values`."""
    points = np.percentile(values, (0, 10, 50, 90, 100))
    return dict(zip(("min", "p10", "median", "p90", "max"), points))


def _ranking(rates: dict) -> dict | None:
    """Records by analytical tokens a second, and where measured's fastest sits."""
    if not rates:
        return None
    order = sorted(rates, key=lambda r: -rates[r][1])
    fastest = max(rates, key=lambda r: rates[r][0])
    rank = order.index(fastest) + 1
    return {
        "analytical_order": order,
        "measured_fastest": fastest,
        "top_1": rank == 1,
        "top_3": rank <= 3,
        "tokens_per_s": {
            r: {"measured": m, "analytical": a} for r, (m, a) in rates.items()
        },
    }


def ops(out, machine, tp: int, kv: str, ep: int = 1) -> dict:
    """The points a `measure ops --plan` run at `out` measured, each its cold
    time over the analytical price of its leaf at its shape and rows on
    `machine`, in a TP group of `tp` and an EP group of `ep` with a `kv` KV cache,
    by op kind and phase.
    A leaf the analytical price says launches no kernel is counted apart, by
    whether its point timed any kernel."""
    from compass.cost.spec.rules import SpecRefusal
    from compass.cost.work import price
    from compass.pricing.op.op_work import work

    lines = Path(out, "plan.jsonl").read_text().splitlines()
    ratios, refused, count = defaultdict(list), Counter(), Counter()
    for p in map(json.loads, lines):
        if "refused" in p:
            count["unmeasured"] += 1
            continue
        rows = tuple(RequestShape(q, c, bool(d)) for q, c, d in p["rows"])
        view = BatchView(rows, produces_output=True)
        try:
            w = work(json.loads(p["leaf"]), view, tp, kv, ep)
            priced = None if w is None else price(w, machine)
        except CostRefused as e:
            refused.update(str(r) for r in e.declined)
            continue
        except (SpecRefusal, ValueError) as e:
            refused[f"{p['op']}: {e}"] += 1
            continue
        if priced is None:
            count["no kernel, timed" if p["cold_ns"] else "no kernel"] += 1
            continue
        ratios[p["op"], p["shape"].split()[0]].append(p["cold_ns"] * 1e-9 / priced)
    return {
        "points": len(lines),
        "counts": dict(count),
        "refused": dict(refused.most_common()),
        "measured_over_analytical": {
            f"{kind} {phase}": {
                "points": len(r),
                "above": sum(x < 1 for x in r),
                **_spread(r),
            }
            for (kind, phase), r in sorted(ratios.items())
        },
    }


def ops_text(r: dict) -> str:
    rows, n = r["measured_over_analytical"], Counter(r["counts"])
    priced = sum(q["points"] for q in rows.values())
    above = sum(q["above"] for q in rows.values())
    out = [
        (
            f"op points: {r['points']} planned, {n['unmeasured']} unmeasured, "
            f"{n['no kernel'] + n['no kernel, timed']} of a leaf priced as launching "
            f"no kernel ({n['no kernel, timed']} of them timed a kernel), {priced} "
            f"priced, {sum(r['refused'].values())} refused; {above} priced above "
            "their measured time, reported, not gated: the bound holds per step"
        )
    ]
    out += [f"  refused {k} points: {reason}" for reason, k in r["refused"].items()]
    out.append(
        "  measured over analytical: kind phase | points | above | min | p10 | median | p90 | max"
    )
    for name, q in rows.items():
        out.append(
            f"  {name} | {q['points']} | {q['above']} | "
            + " | ".join(f"{q[k]:.3f}" for k in ("min", "p10", "median", "p90", "max"))
        )
    return "\n".join(out)


def text(report: dict) -> str:
    out = []
    for level, r in report.items():
        out.append(
            f"{level} level: {r['verdict']}, {r['steps']} steps priced, {r['steps_refused']} refused, {len(r['violations'])} above measured"
        )
        if r["violations"]:
            named = Counter(v["named"] for v in r["violations"])
            out.append(
                f"  above measured, by costliest term: {json.dumps(dict(named.most_common()))}"
            )
        for v in r["violations"]:
            out.append(
                f"  above: {v['step']} ({v['phase']}) measured {v['measured_s'] * 1e3:.3f} ms,"
                f" priced {v['priced_s'] * 1e3:.3f} ms; costliest {v['named']} {v['named_s'] * 1e3:.3f} ms"
            )
        out += _census(r["refused"])
        out.append("  measured over analytical: phase | min | p10 | median | p90 | max")
        for phase, q in r["measured_over_analytical"].items():
            out.append(f"  {phase} | " + " | ".join(f"{x:.3f}" for x in q.values()))
        for phase, s in r["draft_s"].items():
            out.append(f"  drafter, not compared: {phase} {s * 1e3:.3f} ms analytical")
        if (k := r["ranking"]) is not None:
            out.append(
                f"  ranking: top-1 {k['top_1']}, top-3 {k['top_3']}; measured fastest {k['measured_fastest']}"
            )
            for record in k["analytical_order"]:
                t = k["tokens_per_s"][record]
                out.append(
                    f"  {record}: analytical {t['analytical']:.0f}, measured {t['measured']:.0f} tokens/s"
                )
    return "\n".join(out)


def _census(refused: dict) -> list[str]:
    """A line per refusal reason of `refused`, reason to steps, those that
    differ only in their numbers, a shape or a row count, on one line."""
    census, values = Counter(), Counter()
    for reason, n in refused.items():
        census[key := re.sub(r"\b\d+\b", "N", reason)] += n
        values[key] += 1
    out = []
    for reason, n in census.most_common():
        many = f" ({values[reason]} values of N)" if values[reason] > 1 else ""
        out.append(f"  refused {n} steps: {reason}{many}")
    return out


def law_text(r: dict) -> str:
    out = [
        (
            f"step linear law over step roofline: {r['steps']} steps priced by "
            f"both, {r['steps_refused']} refused; reported, not gated"
        )
    ]
    if (low := r["lowest"]) is not None:
        out.append(
            f"  margin {r['margin']:.3f}; lowest {low['ratio']:.3f}: {low['step']} "
            f"({low['phase']}) law {low['law_s'] * 1e3:.3f} ms, roofline "
            f"{low['roofline_s'] * 1e3:.3f} ms"
        )
    out += _census(r["refused"])
    out.append(
        "  law over roofline: phase | steps | below | min | p10 | median | p90 | max"
    )
    for phase, q in r["law_over_roofline"].items():
        spread = " | ".join(
            f"{q[k]:.3f}" for k in ("min", "p10", "median", "p90", "max")
        )
        out.append(f"  {phase} | {q['steps']} | {q['below']} | {spread}")
    return "\n".join(out)


def _build(model: str, tp: int, atom_args, arch: str, tmpdir: str, stage: int = 0):
    """ATOM's config for its arguments, and the model it builds on the meta
    device with no driver, `arch` declared (aiter's MLA planner's arch probe
    too, which an MLA layer asks as it builds under decode context
    parallelism or at few query heads), its quantization config's layer
    names remapped to the model's modules first, as `model_setup.get_model`
    remaps them (GLM-5.3-Flash's KDA in-projection fusion reads them), its
    post-load hooks run as a simulated run's are, under its prefill
    context-parallel group, its key's quantization pinned as a simulated
    runner pins it (`pin_quantization`). Above one pipeline stage, stage
    `stage`'s config and model, built as that stage's ranks build it."""
    import torch

    from atom.config import set_current_atom_config
    from atom.utils import resolve_obj_by_qualname
    from compass.engines.atom.capture import driverless
    from compass.engines.atom.capture.forward import _config
    from compass.engines.atom.run.step_grid import pin_quantization
    from compass.engines.atom.runner.overrides import (
        FactoriesOnMeta,
        process_weights_after_loading,
    )

    driverless.install(tmpdir, arch)
    driverless._mla_arch_as(arch)
    driverless._prebuilt_kept(arch)
    config = _config(model, tp, atom_args)
    config.parallel_config.pipeline_parallel_rank = stage
    driverless.group(
        config.tensor_parallel_size,
        config.parallel_config.data_parallel_size,
        config.pipeline_parallel_size,
        stage,
        config.prefill_context_parallel_size,
    )
    set_current_atom_config(config)
    from atom.models.registry import support_model_arch_dict

    model_class = resolve_obj_by_qualname(
        support_model_arch_dict[config.hf_config.architectures[0]]
    )
    config.quant_config.remap_layer_name(
        config.hf_config,
        packed_modules_mapping=getattr(model_class, "packed_modules_mapping", {}),
        quant_exclude_name_mapping=getattr(
            model_class, "quant_exclude_name_mapping", {}
        ),
    )
    torch.set_default_dtype(config.torch_dtype)
    with FactoriesOnMeta():
        tree = model_class(config)
        process_weights_after_loading(tree)
    pin_quantization(config)
    return config, tree


def walked(atom_args, arch: str, stage: int = 0) -> list:
    """The modules `run.modules.walk` reads off the model a server's ATOM
    arguments `atom_args` build, `arch` declared, and off its block drafter
    (`run.modules.drafter`), as a simulated run walks them; above one pipeline
    stage, stage `stage`'s, built at its own stage rank (`_build`). It declares
    a device process-wide, so it runs in a process of its own."""
    from compass.engines.atom.drive import runfile
    from compass.engines.atom.run.modules import drafter, walk

    engine, kept = runfile._engine_args(atom_args), runfile.engine_only(atom_args)
    with tempfile.TemporaryDirectory(prefix="compass-walk-") as tmpdir:
        config, tree = _build(
            engine.model, engine.tensor_parallel_size, kept, arch, tmpdir, stage
        )
        drafted = drafter(config)
    return walk(tree, drafted)


def backends(model: str, tp: int, atom_args, machine, store: str, records, ops=None):
    """ATOM's config for its arguments, the EP width its MoE resolves and the
    step- and op-level backends pricing `records` on `machine`, the op level
    as a simulated run's (`run.op_graph`) over the op_graphs `store` holds for
    its arch. Refused: a record, or the `measure ops` run
    `ops`, that ran under another engine or other performance variables than
    this process's; two-batch overlap of decode steps."""
    from compass.cost.deployment import Deployment
    from compass.engines.atom.run import CONTEXT_PARALLEL, ep_width, op_graph, step_grid
    from compass.engines.atom.run.modules import drafter, walk
    from compass.pricing import build_backend

    arch = machine.value("device.arch")
    with tempfile.TemporaryDirectory(prefix="compass-bound-") as tmpdir:
        config, tree = _build(model, tp, atom_args, arch, tmpdir)
        drafted = drafter(config)
    if config.enable_tbo_decode:
        raise ValueError(
            "two-batch overlap of decode steps: no step line states its split, "
            "and only a prefill split is rebuilt from the step's lines"
        )
    engines = []
    for record in records:
        for path in sorted(Path(record, "steps").glob("dp*[0-9].jsonl")):
            engine = path.with_suffix(".engine.json")
            if engine.exists():
                ran = json.loads(engine.read_text())
            else:
                ran = json.loads(path.with_suffix(".key.json").read_text())["engine"]
            engines.append((path.parent, ran))
    if ops:
        engines.append((ops, json.loads(Path(ops, "engine.json").read_text())))
    here = {"env": step_grid.keyed_env()}
    for where, ran in engines:
        # A context-parallel width is stated only above one.
        held = {k: (ran.get(k), getattr(config, k)) for k in PRICED}
        held |= {k: (ran.get(k, 1), getattr(config, k, 1)) for k in CONTEXT_PARALLEL}
        if differ := [k for k, (a, b) in held.items() if a != b]:
            raise ValueError(
                f"{where} ran under another engine than ATOM's arguments resolve: "
                + "; ".join(
                    "{} {!r} there, {!r} here".format(k, *held[k]) for k in differ
                )
            )
        stated = {"env": ran.get("env", here["env"])}
        if named := step_grid.differ(stated, here, "its engine file"):
            raise ValueError(
                f"{where} ran under other performance variables than this "
                "process's, which builds the model and keys the op graphs under "
                "its own: " + "; ".join(named)
            )
    ep = ep_width(tree)
    return (
        config,
        ep,
        {
            "step": build_backend(
                {"step_roofline": True},
                Deployment(machine=machine, modules=walk(tree, drafted)),
            ),
            "op": op_graph({"store": store}, config, machine, ep),
        },
    )


def law_at(store, record, config, machine):
    """The step linear law the `ArtifactStore` `store` holds at `record`'s
    key, its `dp0.key.json`: its model, its engine config less its graph sets
    and its ATOM source, on `machine`'s platform, the newest fit there (as
    `drive.reuse` finds one); built as a simulated run of `config` on
    `machine` builds that backend, routed by the mono plan, if any, with the
    widths the record's runners refused. None there, or several, refuse."""
    from compass.cost.artifacts import Kind, keyed_platform, machine_platform
    from compass.cost.features import GRAPHS
    from compass.cost.records import source_root
    from compass.engines.atom.drive import reuse, runfile
    from compass.engines.atom.features import (
        KEY,
        architecture,
        provider,
        with_recorded,
    )
    from compass.engines.atom.run import STEP_LINEAR, deployment
    from compass.engines.atom.run.mono_plan import plan_of
    from compass.pricing import build_backend

    path = Path(record, "steps", "dp0.key.json")
    if not path.is_file():
        raise ValueError(
            f"{path} is missing: --law prices each step by the step linear law "
            "at its record's key, which a recording runner writes there"
        )
    key = json.loads(path.read_text())
    engine = {k: v for k, v in key["engine"].items() if k != GRAPHS}
    platform = keyed_platform(Kind.STEP_LINEAR_LAW, machine_platform(machine))
    at = {"model": key["model"], "source_root": source_root(key["atom"]), **platform}
    found = reuse._newest(
        store, reuse._keyed(store, Kind.STEP_LINEAR_LAW, engine, **at)
    )
    if len(found) != 1:
        held = "; ".join(f"form {k.values['form']} as {k.token()}" for k in found)
        raise ValueError(
            f"{path}: the store at {store.root} holds {len(found)} step linear "
            f"laws at its key, {json.dumps(at)} and its engine config, the "
            f"newest fit of each form counted{': ' + held if held else ''}"
        )
    fitted = runfile._member(store.read(found[0]), "params")
    fitted["engine_config"] = json.loads(found[0].values["engine_config"])
    run = {STEP_LINEAR: fitted}
    recorded = (key["engine"].get(GRAPHS) or {}).get(KEY)
    arch = machine.value("device.arch")
    plan = with_recorded(plan_of(config, arch), recorded, str(path))
    features = provider(architecture(config)).routed(plan)
    return build_backend(run, deployment(run, config, machine, features=features))


def main(argv: list[str]) -> None:
    cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser(prog=PROG, description=__doc__)
    p.add_argument(
        "records", nargs="+", metavar="RECORD", help="a real run's directory"
    )
    p.add_argument("--model", required=True, help="a model name or directory")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel width")
    p.add_argument("--device", required=True, help="the datasheet, SKU or path")
    p.add_argument("--ptl", required=True, choices=("enabled", "disabled"))
    p.add_argument("--stack", help="the readings' stack and torch, of several")
    p.add_argument(
        "--ratios-from",
        metavar="DEVICE",
        help="price on --device's datasheet peaks at this device's probed ratios",
    )
    p.add_argument(
        "--store",
        required=True,
        help="the artifact store holding the op_graphs and the readings",
    )
    p.add_argument(
        "--ops",
        metavar="DIR",
        help="a `measure ops --plan` run's --out, whose points are each priced "
        "at their leaf, shape and rows",
    )
    p.add_argument(
        "--law",
        action="store_true",
        help="also price each step by the step linear law the store holds at "
        "its record's key, and report the law over the step roofline",
    )
    args = p.parse_args(argv[:cut])

    from compass.cost.artifacts import ArtifactStore
    from compass.cost.spec.fit_device import assumed_entry, compose
    from compass.cost.spec.layers import composed, datasheet

    store = ArtifactStore(args.store)
    if args.ratios_from:
        key, entry, _, where = assumed_entry(
            store, args.ratios_from, args.ptl, args.stack
        )
        machine = composed(datasheet(args.device), key, entry, source=where)
    else:
        machine = compose(args.device, store, args.ptl, args.stack)
    config, ep, priced = backends(
        args.model,
        args.tp,
        argv[cut + 1 :],
        machine,
        args.store,
        args.records,
        args.ops,
    )
    mtp = config.speculative_config is not None
    if args.law:
        laws = {r: law_at(store, r, config, machine) for r in args.records}
    report = gate(args.records, priced, config.enable_tbo, mtp)
    print(text(report))
    if args.law:
        held = law(args.records, priced["step"], laws, config.enable_tbo, mtp)
        print(law_text(held))
    if args.ops:
        print(
            ops_text(
                ops(
                    args.ops,
                    machine,
                    config.tensor_parallel_size,
                    config.kv_cache_dtype,
                    ep,
                )
            )
        )
    if any(r["violations"] for r in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    import sys

    from compass.cost.refusal import refusing

    refusing(PROG, main, sys.argv[1:])
