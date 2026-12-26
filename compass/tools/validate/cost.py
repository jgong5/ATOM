# SPDX-License-Identifier: MIT
"""Cost accuracy: a law, a step grid or an op graph, priced on a real run's own step sequence.

    python -m compass.tools.validate.cost RECORD LAW

RECORD is a real run's step record directory (`ATOM_COMPASS_PARITY_RECORD`,
`OUT_DIR/steps` of a `REAL=1 cctraces_sim.sh` cell); LAW is a law file as
`step_linear_fit` writes it. Pricing the real run's own steps separates cost error
from schedule error: both sides run the same batches. The command prices every
step with a law; `python -m compass.tools.validate` prices only those of the client
run it grades, its warmup left out, with the backend the simulated run priced with.

Each step is labelled as the fit labels it, by its device time
(`step_labels.label_run` under ATOM's split rule, `features.tbo_split`, which also says
which steps carry no label and refuses a record without device windows), and priced by `StepLinearBackend`, `StepGridBackend` or `OpGraphBackend`. The
error of a step is `priced / real - 1`, its target price over its target label on
an MTP record. A step that also carries a draft label is graded again under kind
`draft`, its draft price over that label, validated only if it has draft terms and
each is. Per kind the report gives the error
on totals, on totals holding out the step that contributes most to their error,
and the median per step; per decode rung or prefill token band, the p10, p50
and p90 of the per-step error and the fraction of steps within 10%.

The graded figures hold every step whose priced rank has no declared target
term, at every backend. The same figures are given beside them over its
validated steps and over its unvalidated ones: those whose terms are not all
validated (outside the hull of the law's held-out steps, every step of a law
that records none; for the grid, outside its residual's held-out hull). A step
with a declared term is reported apart, in no graded figure; a draft is
grouped by its draft terms alike. Every priced step, graded and declared
together, is graded again as "priced, all" (#3796), as a simulated run charges
them: its on-totals error prints on the line after each kind's graded one, and
the graded header names the kind's steps a law priced at a decode rung its fit
filled (`step_linear_fit.fill_rungs`), with their real seconds, their share of
the kind's and the rungs. A step that ran more
than `step_linear_fit.WARM_FACTOR` times its price is warm, a one-off first touch the
law does not model, and so is one more than `step_linear_fit.PAUSE_S` past it, a
whole-group pause (`validate.stalls`): it is named with its seconds and enters no figure. So are,
under a law or an op graph, the steps that lead a vector's priced steps, each
slower than its price by more than `step_linear_fit.MAD_K` scaled MADs of the
errors the law's vector was fitted on, as the fit names them; of that vector's
errors here if the law records no `fit.mad` or the backend is an op graph. Slower
about the fit's centre; on a record the law was not fitted on, about the median
of that vector's errors here where that median is itself that far from it: a
record the law prices off throughout would lead slow throughout, which is no
warm-up. A caller grading steps held out of a law fitted on others of the same
record, whose ``runs`` names the record, says so (`cost_accuracy`'s `fitted`).
Each graded kind prints how many of its steps were graded of how many, the
rest set aside as warm (``set_aside``). A step
grid, bare or below a fallback, has no such rule: its bundle's points are measured
after the bench warm-up and its fit names no warm step, so only a step above that
factor is warm. A step the backend declines is counted
under `refused` with its real seconds and its reasons, the most frequent named.
A step whose priced rank a fallback answered after a source declined it
(`StepCost.refusals`), as the step roofline below a step grid answers, is
graded by its terms and also counted under `fallback`, with what declined it.
A step whose priced rank the backend extrapolated, past its support domain, is
counted under `extrapolated`. An answer of any
method but an estimated one outside its hull is validated, as the run summary
groups seconds: an op graph's analytical and measured leaves are, its
interpolated ones only inside a held-out bracket on each line they interpolate
along, and are unvalidated otherwise.

Per kind the report also gives the priced seconds of those steps by method
(`backends.cost.GROUPS`), the fork and join a replayed two-stream region adds,
a platform constant, in a column of its own (`accuracy.FORK_JOIN`), and per
cost term, an op graph's op kind its
``op.<kind>`` and ``op.<kind>.price_list`` terms together, the term's seconds
over the measured ones: on totals, and the p10, p50 and p90 per step. Summed
over the terms, they are the composed step over the measured one.

On a record of several DP ranks it gives, per kind and per rank, the graded
steps that rank was priced as, their error on totals and the median per step,
with the PCI buses of the rank's cards that the run.json beside the record
names (`identity._device`): a law prices the card mix of its records, and this
split states what a rank's card leaves. ATOM runs DP rank r on the r-th equal slice of the GPUs its server
saw; a run.json that names no bus, as one written before it named any, leaves
each rank's cards unnamed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compass.cost.json_file import read_json, read_jsonl
from compass.engines.atom.features import tbo_split
from compass.pricing.step import step_labels
from compass.pricing.step.accuracy import PRICED, run_accuracy
from compass.tools.drive import aiter_jit

REASONS = 3  # a declined band names this many of its most frequent reasons


def _cards(run: dict | None, ranks: list[int]) -> dict:
    """The PCI buses of each DP rank's cards in `ranks`, rank r the r-th of
    as many equal slices of the GPUs `run`, the record's run.json, names; None
    for each when it names no bus or its GPUs do not split so."""
    gpus = (run or {}).get("device", [])
    span, rest = divmod(len(gpus), len(ranks))
    if not span or rest or any("bus" not in g for g in gpus):
        return dict.fromkeys(ranks)
    return {
        r: [g["bus"] for g in gpus[r * span : (r + 1) * span]] or None for r in ranks
    }


def cost_accuracy(record, backend, steps=None, fitted=None) -> dict:
    """The report for `backend`, a `CostBackend` or a law mapping
    `StepLinearLaw` reads, on the record directory `record`: on its steps whose
    numbers are in `steps`, every step when None. Its ``backend`` names the
    law's provenance, or the backend's `describe()` line. `fitted` False says
    those steps are held out of the law's fit though its ``runs`` names the
    record (`accuracy.run_accuracy`).

    The ranks' records (`dp0.jsonl` up) are joined as `step_linear_fit` joins
    them: a step is its ranks' lines of one step index, measured as the
    smallest rank label and priced, banded and validated as the rank
    `step_linear_fit.priced_rank` picks; a step the law refuses is banded as
    its rank of most tokens. Its draft is measured and priced the same way. A
    rank that ran a decode step as a dummy forward is priced 0 s, and one that
    ran a prefill step so is priced at its dummy's view
    (`step_linear.dummy_view`), as a run prices it: the step is measured by the
    ranks that ran a forward and banded by its priced rank, the busiest of
    them where that is a dummy, and a rank that ran only dummy forwards adds
    no step. A step some
    rank lacks otherwise or cut, or whose
    ranks fall to different vectors, is counted under `cut.ranks`. Ranks whose
    records differ in length by more than the one step a stopped run leaves on
    some ranks only are refused, and so is a record whose every rank ran only
    dummy forwards.
    So is a record whose run.json, beside `record`, names `aiter_jit_builds`
    that `step_labels.cut_refusal` refuses; a step overlapping a compile that
    run.json times is cut.
    On several ranks, the report's ``ranks`` holds per kind and rank number
    the graded steps that rank was priced as (`accuracy._rank`), with its cards' buses.
    """
    run = Path(record).resolve().parent / "run.json"
    identity = read_json(run) if run.is_file() else None
    ranks = sorted(Path(record).glob("dp*[0-9].jsonl"))
    records = [read_jsonl(r) for r in ranks]
    if identity is not None and (built := aiter_jit.cut_refusal(identity, records)):
        raise ValueError(f"{record} is not costed: {built}")
    lines = {r.name: len(x) for r, x in zip(ranks, records)}
    if not ranks or max(lines.values()) - min(lines.values()) > 1:
        raise ValueError(
            f"{record} holds rank records of {lines} lines; one run's ranks "
            "differ by at most the step a stopped run leaves on some"
        )
    spans = step_labels.cut_spans(identity)
    labelled = step_labels.label_run(ranks, split_rule=tbo_split, spans=spans)
    run = [got for got, _ in labelled]
    if not any(run):
        raise ValueError(
            f"{record}'s ranks ran only DP's dummy forwards: no step to price"
        )
    dummies = [frozenset(s["step"] for s in x if s["is_dummy_run"]) for x in records]
    number = [int(r.name[2:-6]) for r in ranks]
    cards = _cards(identity, number)
    report = run_accuracy(run, backend, steps, dummies, cards, fitted)
    return {"record": str(record), **report}


def declined_text(r: dict) -> str:
    """A declined band's steps, real seconds and most frequent reasons."""
    reasons = r["reasons"].most_common()
    named = json.dumps(dict(reasons[:REASONS]))
    more = f" and {len(reasons) - REASONS} more" if len(reasons) > REASONS else ""
    return f"{r['steps']} steps, real {r['real_s']:.2f} s; reasons {named}{more}"


def _header(kind: str, s: dict) -> str:
    """A group's first line for `kind`, its figures `s`."""
    return (
        f"{kind}  {s['steps']} steps  real {s['real_s']:.2f} s"
        f"  priced {s['priced_s']:.2f} s"
    )


def _figures(s: dict) -> list[str]:
    """A group's lines for one kind below its header, its figures `s`."""
    held = "-" if s["held_out"] is None else f"{s['held_out']:+.2%}"
    out = [
        f"  holding out step {s['held_out_step']:<6}{held}",
        f"  median per step        {s['median']:+.2%}",
        "  band | steps | p10 | p50 | p90 | within 10%",
    ]
    for band, b in s["bands"].items():
        out.append(
            f"  {band} | {b['steps']} | {b['p10']:+.1%} | {b['p50']:+.1%}"
            f" | {b['p90']:+.1%} | {b['within_10pct']:.1%}"
        )
    return out


def _apart(report: dict, kind: str) -> str:
    """What the graded header of `kind` adds: its steps priced at filled rungs,
    or else declared, with their real seconds and share of the kind's."""
    every = report.get(PRICED, {}).get(kind)
    filled = report.get("filled", {}).get(kind)
    if filled:
        rungs = ", ".join(map(str, filled["rungs"]))
        return (
            f"; {filled['steps']} steps / {filled['real_s']:.2f} s"
            f" ({filled['share']:.0%}) on filled rungs {rungs}"
        )
    declared = report["declared"].get(kind)
    if declared and every:
        share = declared["real_s"] / every["real_s"]
        return (
            f"; {declared['steps']} steps / {declared['real_s']:.2f} s"
            f" ({share:.0%}) declared"
        )
    return ""


def _text(report: dict) -> str:
    out = [f"record {report['record']}", f"law {report['backend']}"]
    out.append(f"not labelled: {json.dumps(report['cut'])}")
    # Each kind's graded total, and on the line after it every priced step's,
    # declared ones too (#3796), so the first `on totals` lines carry both.
    out.append("\ngraded: every step with no declared term")
    every = report.get(PRICED, {})
    aside = report.get("set_aside", {}).get("graded", {})
    for kind in dict.fromkeys([*(every or report["graded"]), *aside]):
        s = report["graded"].get(kind)
        if s is None:
            out += [
                f"{kind}  0 steps  real 0.00 s  priced 0.00 s{_apart(report, kind)}",
                "  on totals              -",
            ]
        else:
            out += [
                _header(kind, s) + _apart(report, kind),
                f"  on totals              {s['on_totals']:+.2%}",
            ]
        if (a := every.get(kind)) is not None:
            out.append(
                f"  priced, all on totals  {a['on_totals']:+.2%}  ({a['steps']} steps,"
                f" real {a['real_s']:.2f} s, priced {a['priced_s']:.2f} s)"
            )
        # The steps set aside as warm, so a grade on few of them shows.
        n, left = (0 if s is None else s["steps"]), aside.get(kind, 0)
        out.append(f"  graded {n} of {n + left} steps, {left} set aside as warm")
        if s is not None:
            out += _figures(s)
    for group, title in (
        ("validated", "of which validated: inside the held-out hull"),
        ("unvalidated", "of which unvalidated"),
        ("declared", "declared, apart"),
        (PRICED, "priced, all: graded and declared together"),
    ):
        out.append(f"\n{title}")
        for kind, s in report.get(group, {}).items():
            out += [
                _header(kind, s),
                f"  on totals              {s['on_totals']:+.2%}",
                *_figures(s),
            ]
    for kind, ranks in report["ranks"].items():
        out.append(f"\n{kind} by priced rank")
        out.append("  rank | cards | steps | on totals | median")
        for rank, r in ranks.items():
            cards = ", ".join(r["buses"]) if r["buses"] else "unrecorded"
            out.append(
                f"  dp{rank} | {cards} | {r['steps']} | {r['on_totals']:+.2%}"
                f" | {r['median']:+.2%}"
            )
    for w in report["warm"]:
        out.append(
            f"\nwarm step {w['step']} ({w['band']}): real {w['real_s']:.2f} s,"
            f" priced {w['priced_s']:.2f} s"
        )
    for kind in ("fallback", "refused"):
        for band, r in report[kind].items():
            out.append(f"\n{kind} {band}: {declined_text(r)}")
    out.append(f"\nextrapolated: {report['extrapolated']} steps")
    return "\n".join(out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m compass.tools.validate.cost",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("record", help="a real run's step record directory")
    parser.add_argument("law", help="a law file, as step_linear_fit writes it")
    args = parser.parse_args(argv)
    print(_text(cost_accuracy(args.record, read_json(args.law))))


if __name__ == "__main__":
    main()
