#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A calibration record against its plan: per segment the combinations it
produced against the planned ones, and its identifiability.

    PYTHONPATH=$T python3 scripts/compass/check_v1.py DESIGN RECORD --law LAW [--host HOST]

DESIGN is the `gen_v1.py` OUT whose plan.json (`plan_v1.py --law`) holds the
rehearsed combinations; RECORD the directory `cal_v1.sh` wrote: the server's
record (`steps/`) and per segment and lane a client run's export
(`<segment>/<lane>/artifacts/client_run.json`). LAW prices each rank's view,
which names the rank a step is priced at; HOST judges a record without device
windows (a simulated run) as the rehearsal does.

Prints, and writes RECORD/check.json and RECORD/check.md: each segment's
combinations with `floor` or more planned or actual GPU-bound steps, planned
and actual, those under half the plan (`short`) and those not planned
(`unplanned`); each vector's identifiability on the record's own GPU-bound
steps (`compass.pricing.step.calib.ident`); and per vector the relative residuals of
its base form fitted on the record, overall and per segment (I5). Exits 1
when a vector fails or a planned combination falls short.

The record's steps are labelled as its fit labels them: an untraced prefill
step from its own device window, `COMPASS_PREFILL_LABEL=record`
(`step_labels.PREFILL_LABEL_ENV`), which it sets where unset; under the
default ``trace`` labelling a calibration record, taken with no prefill trace,
would hold no GPU-bound prefill step. check.json states the labelling under
``prefill_label``.

A pipeline's law (its params' ``stages``, a part a stage) checks a pipeline's
record a stage at a time: each stage's step lines (stage 0's ``dp<r>.jsonl``,
stage k's ``pp<k>.dp<r>.jsonl``), labelled at that stage as its fit labels
them (no decode step is GPU-bound there, so its prefill vector alone is
judged), priced by the stage's part and compared with the stage's planned
combinations (`plan_v1.py`'s ``stages``).
check.json then lists each stage's check under ``stages``; the record passes
when every stage does.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from compass.pricing.step.calib import check, deploy, engine, ident, report
from compass.pricing.step.step_labels import PREFILL_LABEL_ENV


def _render(part: dict) -> list[str]:
    """The markdown of one record's check, or one pipeline stage's."""
    lines = [f"{part['steps']} steps.", ""]
    lines += [
        "| segment | combination | planned | actual | ratio |",
        "|---|---|--:|--:|--:|",
    ]
    for r in part["combos"]:
        flag = " (short)" if r["short"] else " (unplanned)" if r["unplanned"] else ""
        lines.append(
            f"| {r['segment']} | {r['combo']} | {r['planned']} | {r['actual']} | {r['ratio']}{flag} |"
        )
    lines += ["", "## Identifiability on the record", ""] + report.render_vectors(
        part["vectors"]
    )
    lines += ["", "## Residuals of each base form fitted on the record (relative)", ""]
    for f in part["residuals"]:
        segs = ", ".join(
            f"{k} {v['median']:+.2%} ({v['steps']})" for k, v in f["segments"].items()
        )
        lines.append(
            f"- {f['vector']}: {f['steps']} steps, MAD {f['mad']:.2%}; per segment median: {segs}"
        )
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("design", type=Path)
    p.add_argument("record", type=Path)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--host", type=Path)
    p.add_argument("--floor", type=int, default=20)
    a = p.parse_args(argv)
    os.environ.setdefault(PREFILL_LABEL_ENV, "record")
    doc = check.load_design(a.design)
    cfg = deploy.parse(doc["config"])
    plan = json.loads((a.design / "plan.json").read_text())
    law_doc = json.loads(a.law.read_text())
    host_doc = json.loads(a.host.read_text()) if a.host else None
    rehearsal = plan.get("rehearsal", {})
    n = engine.stages(law_doc)
    parts = []
    for stage in [None] if n is None else range(n):
        law = engine.Law(
            law_doc, host_doc, cfg.deployment.dp, cfg.deployment.rungs, stage=stage
        )
        steps, measured = check.record_steps(a.record, doc, cfg, law, stage=stage)
        actual = report.combos(steps, cfg.deployment)
        # the plan's combinations at this stage: a plan rehearsed per stage
        # holds each stage's (`plan_v1.rehearse`)
        planned = (
            rehearsal["stages"][stage]
            if stage is not None and rehearsal.get("stages")
            else rehearsal
        ).get("combos", {})
        rows = check.compare(planned, actual, a.floor)
        vectors = ident.vectors(cfg, steps, law)
        part = {
            "steps": len(steps),
            "combos": rows,
            "vectors": vectors,
            "residuals": check.residuals(cfg, steps, measured),
        }
        part["pass"] = all(v["pass"] for v in vectors) and not any(
            r["short"] for r in rows
        )
        parts.append(part if stage is None else {"stage": stage} | part)
    out = {"record": str(a.record), "prefill_label": os.environ[PREFILL_LABEL_ENV]}
    if n is None:
        out |= parts[0]
    else:
        out |= {"stages": parts, "pass": all(p["pass"] for p in parts)}
    lines = [f"# {cfg.name}: record {a.record} against its plan", ""]
    if n is not None:
        lines += [
            (
                f"A pipeline's record, each of its {n} stages read from its own step "
                "lines (`pp<k>.dp<r>.jsonl`; stage 0's `dp<r>.jsonl`), labelled at "
                "its stage and priced by its part of the law; the verdict is every "
                "stage's."
            ),
            "",
        ]
    for i, p in enumerate(parts):
        if n is not None:
            lines += [""] * bool(i) + [f"## Stage {p['stage']}", ""]
        lines += _render(p)
    lines += ["", f"Verdict: **{'pass' if out['pass'] else 'fail'}**"]
    text = "\n".join(lines) + "\n"
    (a.record / "check.json").write_text(json.dumps(out, indent=1))
    (a.record / "check.md").write_text(text)
    print(text)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
