#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A design's run plan, segments chained by events, and its CPU rehearsal on a law.

    PYTHONPATH=$T python3 scripts/compass/plan_v1.py DESIGN [--law LAW --host HOST [--target RECORD]...]

DESIGN is `gen_v1.py`'s OUT. Writes DESIGN/plan.json, which `cal_v1.sh` runs:
the segments in config order, each started by an event, never by a predicted
time: the server's start for the first; for each later one, every lane of
the one before has exited and the server holds no request
(`atom:requests_running` plus `atom:requests_waiting` at 0). A segment's lanes
start together, each a client run of its own: its trace file, concurrency,
aiperf seed and, for a pinned lane, `--extra-inputs data_parallel_rank:R`.
The server runs under `ATOM_DP_SESSION_AFFINITY=1` and
`ATOM_DP_LB_REQ_EQUIV=1000000000` (`server_env`), the routing the design
places unpinned sessions by.

With LAW (a step linear law: `step_linear_law.json` or its `params` as
law.json) and HOST (`host_laws.json`), the design is rehearsed on them
(`compass.pricing.step.calib.engine`): per segment its rehearsed span, steps and
GPU-bound steps and its combinations (`report.combos`, what `check_v1.py`
compares a record against); the predicted GPU minutes, the server's start
and every segment's overhead included; and each vector's identifiability over
the GPU-bound steps (`compass.pricing.step.calib.ident`: rank, VIF, G, levels) against
the config's acceptance criteria. With TARGET (repeatable), a target
workload's record, real or simulated (`compass run` writes the same step
lines), each vector's error is also reported at that record's GPU-bound
steps: its mean, the target-weighted I criterion, its 95th percentile and its
worst, beside the verdict, not gating it. DESIGN/plan.md holds the same as
tables.

A pipeline's law (its params' ``stages``, a part a stage, as `compass fit
steps` fits a pipelined record) and its host laws are rehearsed a stage at a
time, each stage on its own part (`engine.Law`'s ``stage``), and the rehearsal
lists each stage's under ``stages``: the GPU minutes, segments and
combinations at its top are the slowest stage's (``slowest``), which paces
the pipeline, and it passes when every stage does. A stage is judged on its
prefill vector alone: its fit cuts its decode steps whole and holds no decode
vector.
"""

import argparse
import json
import time
from pathlib import Path

from compass.pricing.step.calib import check, deploy, design, engine, ident, report

SERVER_ENV = {"ATOM_DP_SESSION_AFFINITY": "1", "ATOM_DP_LB_REQ_EQUIV": "1000000000"}
EVENT = "every lane of the segment before has exited and the server holds no request"


def sequence(doc: dict) -> list[dict]:
    out = []
    for k, seg in enumerate(doc["segments"]):
        out.append(
            {
                "segment": seg["name"],
                "after": (
                    "server start"
                    if not k
                    else f"{doc['segments'][k - 1]['name']}: {EVENT}"
                ),
                "lanes": [
                    {
                        **{
                            x: lane[x]
                            for x in (
                                "name",
                                "file",
                                "pin",
                                "concurrency",
                                "traces",
                                "requests",
                            )
                        },
                        "seed": 200 + 10 * k + j,
                    }
                    for j, lane in enumerate(seg["lanes"])
                ],
            }
        )
    return out


def read_law(path: Path) -> dict:
    doc = json.loads(Path(path).read_text())
    return doc.get("params", doc)


def _stage(cfg, segments, law_doc, host_doc, targets, stage) -> dict:
    """The rehearsal on the law's part at pipeline stage `stage` (None: a law
    off a pipeline)."""
    law = engine.Law(
        law_doc, host_doc, cfg.deployment.dp, cfg.deployment.rungs, stage=stage
    )
    got = engine.rehearse(cfg, segments, law)
    aimed = []
    for path in targets:
        aimed += check.record_steps(
            path, None, cfg, law, segment=f"target {path}", stage=stage
        )[0]
    vectors = ident.vectors(cfg, got.steps, law, aimed)
    return {
        "gpu_minutes": round(got.gpu_minutes, 2),
        "wall_s": round(got.wall_s, 1),
        "refused": got.refused,
        "proxy": {str(k): v for k, v in law.proxy.items()},
        "segments": report.segment_rows(got.steps, got.runs),
        "combos": report.combos(got.steps, cfg.deployment),
        "vectors": vectors,
        "pass": all(v["pass"] for v in vectors),
    }


def rehearse(cfg, segments, law_path: Path, host_path: Path | None, targets=()) -> dict:
    """The rehearsal of `segments` on the law at `law_path` and the host law at
    `host_path`. A pipeline's law (`stages`, a part a stage, as `compass fit
    steps` fits a pipelined record) is rehearsed on each stage's part, each
    stage judged on its own steps' prefill vector (``stages``): the design passes
    when every stage does, and its GPU minutes, segments and combinations are
    the slowest stage's (``slowest``), which paces a saturated pipeline."""
    law_doc = read_law(law_path)
    host_doc = json.loads(Path(host_path).read_text()) if host_path else None
    t0 = time.time()
    n = engine.stages(law_doc)
    if n is None:
        out = _stage(cfg, segments, law_doc, host_doc, targets, None)
    else:
        parts = [
            {"stage": k} | _stage(cfg, segments, law_doc, host_doc, targets, k)
            for k in range(n)
        ]
        slow = max(range(n), key=lambda k: (parts[k]["wall_s"], -k))
        out = {k: v for k, v in parts[slow].items() if k != "stage"}
        out |= {
            "refused": sum(p["refused"] for p in parts),
            "pass": all(p["pass"] for p in parts),
            "slowest": slow,
            "stages": parts,
        }
    return {
        "law": str(law_path),
        "host": str(host_path) if host_path else None,
        "cpu_seconds": round(time.time() - t0, 1),
        **out,
        "targets": [str(t) for t in targets],
    }


def _pin(pin) -> str:
    return "router" if pin is None else f"rank {pin}"


def markdown(cfg, plan: dict) -> str:
    lines = [
        f"# {cfg.name}: calibration plan",
        "",
        cfg.about,
        "",
        "## Sequence (chained by events)",
        "",
    ]
    if plan.get("skipped"):
        lines += [
            "Skipped, the deployment has too few DP ranks (`min_dp`): "
            + ", ".join(f"{k} (needs {v})" for k, v in plan["skipped"].items()),
            "",
        ]
    lines += [
        "| # | segment | starts after | lanes (pin, concurrency, traces) |",
        "|--:|---|---|---|",
    ]
    for k, s in enumerate(plan["sequence"]):
        lanes = "; ".join(
            f"{x['name']} ({_pin(x['pin'])}, c={x['concurrency']}, {x['traces']})"
            for x in s["lanes"]
        )
        lines.append(f"| {k} | {s['segment']} | {s['after'].split(':')[0]} | {lanes} |")
    r = plan.get("rehearsal")
    if not r:
        return "\n".join(lines) + "\n"
    acc = cfg.acceptance
    lines += [
        "",
        f"## Rehearsal on {r['law']}",
        "",
        (
            f"Predicted GPU time: **{r['gpu_minutes']:.1f} min** (server start "
            f"{cfg.timing['server_start_s']:.0f} s, {cfg.timing['segment_overhead_s']:.0f} s a "
            f"segment for its client's start and the drain); {r['refused']} views the law "
            f"refused; rehearsed in {r['cpu_seconds']} CPU s."
        ),
        "",
    ]
    if r.get("stages"):
        lines += [
            (
                f"A pipeline's law: each of its {len(r['stages'])} stages rehearsed on "
                f"its own part; the GPU time and the tables below are stage "
                f"{r['slowest']}'s, the slowest, and the verdict every stage's. A "
                "stage's decode steps are none GPU-bound (a fit cuts them whole), so "
                "a stage is judged on its prefill vector alone."
            ),
            "",
            "| stage | GPU min | refused | GPU-bound prefill steps | verdict |",
            "|--:|--:|--:|--:|---|",
        ]
        for p in r["stages"]:
            # no decode step is GPU-bound on a stage
            bound = sum(
                s["prefill"] + s["decode"] - s["not_gpu_bound"] for s in p["segments"]
            )
            lines.append(
                f"| {p['stage']} | {p['gpu_minutes']:.1f} | {p['refused']} | {bound} | "
                f"{'pass' if p['pass'] else 'fail'} |"
            )
        lines.append("")
    if r.get("proxy"):
        near = ", ".join(f"{k} by {v}" for k, v in r["proxy"].items())
        lines += [
            (
                f"Rungs the law holds no vector for, priced by its nearest rung's "
                f"(`engine.proxied`): {near}. Their counts, and so rank, VIF and "
                "levels, are their own; their prices, GPU minutes and GPU-bound cut "
                "are the neighbour's."
            ),
            "",
        ]
    lines += [
        "| segment | starts at s | lasts s | requests | decode steps | prefill steps | not GPU-bound |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for s in r["segments"]:
        lines.append(
            f"| {s['segment']} | {s['start_s']} | {s['seconds']} | {s['requests']} | {s['decode']} | "
            f"{s['prefill']} | {s['not_gpu_bound']} |"
        )
    rungs = [str(x) for x in cfg.deployment.rungs]
    lines += [
        "",
        (
            "GPU-bound decode steps per rung and segment (each drain needs "
            f"{acc['rung_steps']} a rung it passes):"
        ),
        "",
    ]
    lines += ["| segment | " + " | ".join(rungs) + " |", "|---|" + "--:|" * len(rungs)]
    for s in r["segments"]:
        if s["decode"]:
            lines.append(
                f"| {s['segment']} | "
                + " | ".join(str(s["decode_rungs"].get(x, "")) for x in rungs)
                + " |"
            )
    lines += [
        "",
        (
            f"## Identifiability (GPU-bound steps; VIF <= {acc['vif']:g}, G <= "
            f"{acc['g']['decode']:.0%} decode / {acc['g']['prefill']:.0%} prefill at "
            f"{acc['g_z']:g} sigma, noise {cfg.noise['decode']:.2%} / "
            f"{cfg.noise['prefill']:.2%} a step, levels >= {acc['levels']})"
        ),
        "",
    ]
    for p in r.get("stages") or [None]:
        if p is not None:
            lines += [f"### Stage {p['stage']}", ""]
        lines += report.render_vectors((p or r)["vectors"]) + [""]
    lines += [
        "VIF per column (the first passing variant; `w`: weighted as the fit weighs steps):",
        "",
    ]
    for p in r.get("stages") or [None]:
        if p is not None:
            lines += [f"### Stage {p['stage']}", ""]
        lines += report.render_vif((p or r)["vectors"]) + [""]
    lines.pop()
    if r.get("targets"):
        lines += [
            "",
            (
                f"Error at the target workload's GPU-bound steps ({', '.join(r['targets'])}; "
                "the target-weighted I criterion is the mean; not gated):"
            ),
            "",
        ]
        lines += report.render_target(r["vectors"])
    lines += [
        "",
        f"Verdict: **{'pass' if r['pass'] else 'fail'}** (a vector passes when one of its variants does).",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("design", type=Path)
    p.add_argument(
        "--law", type=Path, help="step linear law (step_linear_law.json or law.json)"
    )
    p.add_argument("--host", type=Path, help="host_laws.json")
    p.add_argument(
        "--target",
        type=Path,
        action="append",
        default=[],
        help="a target workload's record (real or simulated): report the error there",
    )
    a = p.parse_args(argv)
    doc = json.loads((a.design / "design.json").read_text())
    cfg = deploy.parse(doc["config"])
    plan = {
        "config": cfg.name,
        "server_env": SERVER_ENV,
        "event": EVENT,
        "sequence": sequence(doc),
        "skipped": doc.get("skipped", {}),
    }
    if a.law:
        segments = design.read(a.design)
        plan["rehearsal"] = rehearse(cfg, segments, a.law, a.host, a.target)
    (a.design / "plan.json").write_text(json.dumps(plan, indent=1))
    text = markdown(cfg, plan)
    (a.design / "plan.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
