# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fit an engine's step law and host law from recorded serves: `main` is the command
of the engine's own `fit` module, which describes it and gives the law's form, the
name of its key's field, its kinds of step and how it charges one."""

import argparse
import dataclasses
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from compass.cost import json_file
from compass.cost.artifacts import Kind
from compass.cost.artifacts.keys import differ
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView
from compass.pricing.step import step_linear_fit as fitting
from compass.pricing.step.serve_laws import LOOP, SEGMENTS, launch
from compass.pricing.step.serve_record import read
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    LONG_CONTEXT,
    StepLinearBackend,
    StepLinearLaw,
    long_context,
)

#: What every record holds, by its first DP rank.
FILES = ("node.json", "engine-dp0.jsonl", "worker-dp0-0.jsonl")
#: Why a free step that met a burst is in no host law.
MET = "met a burst of the host's CPUs"
HELD_OUT = (
    f"each of {fitting.RUN_BLOCKS} contiguous spans of a serve's steps is priced by "
    "the laws fitted on the rest; a recording serve steps through its concurrencies "
    "in order, so a span lies near one of them and its error is partly extrapolation"
)


def _fixed(node: dict) -> dict:
    """`node` but for its cards' clocks."""
    cards = [{k: v for k, v in c.items() if k != "core_mhz"} for c in node["cards"]]
    return {**node, "cards": cards}


def _form(path: Path, records: Mapping[str, dict], form: dict) -> tuple[dict, dict]:
    """The options `fitting.fit` takes, `form` with the operators in the file `path`,
    and what else that file states; refused where they were timed at another start than
    the first of `records`, or on another node or card."""
    told = json_file.read_json(path)
    form = form | {"operators": told.pop("operators")}
    name, record = next(iter(records.items()))
    key = record["keys"][Kind.STEP_LINEAR_LAW.value]
    moved = differ({k: key.get(k) for k in told["key"]}, told["key"])
    node = {k: record["node"].get(k) for k in told["node"]}
    if moved := moved + differ(_fixed(node), _fixed(told["node"])):
        raise ValueError(
            f"the operators of {path} and the steps of {name} differ in "
            f"{', '.join(moved)}, so no one law holds for both"
        )
    return form, told


def _one_node(records: Mapping[str, dict]) -> dict:
    """The node of `records`, refused where a law's key, the host, a card but for
    its clock, or what a process may use differs between two. Of several serves, a
    card's `core_mhz` lists each one's."""
    (name, first), *others = records.items()
    for other, record in others:
        told = {
            f"{law} keys": (first["keys"][law], k) for law, k in record["keys"].items()
        }
        told["nodes"] = (_fixed(first["node"]), _fixed(record["node"]))
        for what, (ours, theirs) in told.items():
            if moved := differ(ours, theirs):
                raise ValueError(
                    f"{name} and {other}: their {what} differ in {', '.join(moved)}, "
                    "so no one law holds for both"
                )
    if not others:
        return first["node"]
    clocks = zip(
        *([c.get("core_mhz") for c in r["node"]["cards"]] for r in records.values())
    )
    cards = [c | {"core_mhz": list(m)} for c, m in zip(first["node"]["cards"], clocks)]
    return {**first["node"], "cards": cards}


def _ranks(name: str, record: dict) -> Iterator[list[tuple[dict, Sample]]]:
    """Each DP rank's steps with their samples, `device_s` None off a held step
    and `host` empty off a free one. A sample's run is its span of the rank's
    steps, which the held-out errors hold out whole."""
    for dp in sorted({s["dp"] for s in record["steps"]}):
        steps, rank = [s for s in record["steps"] if s["dp"] == dp], []
        for i, step in enumerate(steps):
            span = i * fitting.RUN_BLOCKS // len(steps) + 1
            run = f"{name} DP rank {dp} span {span} of {fitting.RUN_BLOCKS}"
            host = {k: step[k] for k in (*SEGMENTS, LOOP) if k in step}
            if bad := [k for k, v in host.items() if v <= 0]:
                raise ValueError(
                    f"{name} DP rank {dp} step {step['step']}: its {', '.join(bad)} is "
                    "not above 0 s, so the record's clocks do not add up"
                )
            if step["logprobs"]:
                raise ValueError(
                    f"{name} DP rank {dp} step {step['step']}: a request asked for "
                    "output logprobs, whose work the step law has no term for; record "
                    "without them"
                )
            view = None  # of a pass that launched nothing
            if step["requests"]:
                view = BatchView(step["requests"], graph_rows=step.get("graph_rows"))
            told = {"source": name, "run": run, "requests": []}
            device = step.get("device_s")
            ms = 1e3 * step["evicted_s"] if "W_launch" in host else 0
            cut = MET if host and step.get("burst") else None
            cut = f"host W_launch, queues stopped {ms:.0f} ms" if ms else cut
            sample = Sample(step["step"], 0, view, device, cut, host, False, told)
            rank.append((step, sample))
        yield rank


def _one_side(
    samples: list[Sample], form: dict
) -> tuple[list[Sample], dict[str, bool]]:
    """`samples` with those of each vector's smaller side of `LONG_CONTEXT` cut,
    as they ran another attention kernel, and whether the side kept is past it."""
    past: dict[str, list[bool]] = {}
    kernels = fitting._kernels(form)
    for s in samples:
        past.setdefault(fitting._vector_of(s, form), []).append(
            long_context(s.view, kernels)
        )
    sides, out = {v: sum(p) > len(p) / 2 for v, p in past.items()}, []
    for s in samples:
        name = fitting._vector_of(s, form)
        if long_context(s.view, kernels) != sides[name]:
            where = "up to" if sides[name] else "past"
            cut = f"{name}, {where} {LONG_CONTEXT} tokens of context"
            s = dataclasses.replace(s, cut=cut)
        out.append(s)
    return out, sides


def _priced(law: dict, sample: Sample) -> float:
    """The seconds `law` gives the step, on either side of `LONG_CONTEXT`, or nan."""
    try:
        return StepLinearBackend(StepLinearLaw(law)).price(sample.view).seconds
    except CostRefused:
        return np.nan


def _vector(sample: Sample, form: dict) -> str:
    return fitting._vector_of(sample, form).removeprefix("decode ")


def _told(sample: Sample, seconds: float, price: float) -> str:
    tokens = sum(r.query_tokens for r in sample.view.requests)
    ms = f"{1e3 * seconds:.2f} | {1e3 * price:.2f}"
    return f"{sample.provenance['run']}, step {sample.step} | {tokens} | {ms}"


def furthest(held: list[Sample], law: dict, name: str, form: dict) -> str:
    """The step the vector `name` is fitted on whose price misses it by most."""
    fitted = [s for s in held if s.cut is None and _vector(s, form) == name]
    step = max(fitted, key=lambda s: abs(_priced(law, s) / s.device_s - 1))
    told = _told(step, step.device_s, _priced(law, step))
    return f"furthest step, its tokens, recorded and priced ms | {told}"


def left_out(held: list[Sample], law: dict, form: dict) -> tuple[list[str], dict]:
    """A table of the steps of `held` that `law` is not fitted on, and the cut ones'
    relative errors under the law of the other spans (`fitting.held_out` has the
    rest), by why they were cut."""
    folds = {run: fold for run, _, fold in fitting._fold_laws(held, form, 0)}
    lines, errors = ["left out | step | tokens | recorded | priced, ms"], {}
    for s in held:
        name = _vector(s, form)
        if s.cut is None and name not in law["unfitted"]:
            continue
        why = s.cut or f"{name}, {law['unfitted'][name]}"
        lines.append(f"{why} | {_told(s, s.device_s, _priced(law, s))}")
        if s.cut:
            error = _priced(folds[s.provenance["run"]], s) / s.device_s - 1
            errors.setdefault(why, []).append(error)
    return lines, errors


def _solved(rows: list[tuple]) -> tuple[list | None, dict]:
    """The host law on `rows` of (run, features, seconds) and its report, or None
    and why there is none."""
    from scipy.spatial import QhullError

    try:
        x, y = [r[1] for r in rows], [r[2] for r in rows]
        return fitting._host_law(x, y, fitting.HOST_FEATURES)
    except (ValueError, QhullError) as e:
        return None, {"unfitted": str(e).splitlines()[0]}


def _x(sample: Sample) -> tuple[int, int, int]:
    return fitting._host_x(sample) if sample.view else (1, 0, 0)


def fit_host(
    samples: list[Sample], kinds: Sequence[str], kind_of: Callable
) -> tuple[dict, dict, dict]:
    """The host laws of the free steps `samples`, by kind, `kind_of` of a step's
    view, and segment, each one's report, and its relative errors on each span under
    the law of the others. A pass that launched nothing has no view, and `E` alone."""
    fitted, report, errors = {k: {} for k in kinds}, {k: {} for k in kinds}, {}
    timed = [LOOP] if any(LOOP in s.host for s in samples) else []
    for kind in kinds:
        mine = [s for s in samples if kind_of(s.view) == kind]
        launched = not mine or mine[0].view
        for segment in (*SEGMENTS, *timed) if launched else ("E",):
            rows = [
                (s.provenance["run"], _x(s), s.host[segment])
                for s in mine
                if segment in s.host
            ]
            coef, report[kind][segment] = _solved(rows)
            if coef is None:
                continue
            fitted[kind][segment] = coef
            missed = errors[f"host {kind} {segment}"] = []
            for run in dict.fromkeys(r[0] for r in rows):
                coef = _solved([r for r in rows if r[0] != run])[0]
                for _, x, seconds in (r for r in rows if r[0] == run):
                    price = np.nan if coef is None else np.dot(coef, x)
                    missed.append(float(price / seconds - 1))
    return fitted, report, errors


def elapsed(
    ranks,
    law: dict,
    host: dict,
    sides: dict[str, bool],
    form: dict,
    kind_of: Callable,
    charge: Callable,
) -> dict:
    """Per kind, the (recorded, recurrence's) elapsed seconds of the first free step two
    or three behind each held one, whose recorded launch end and arrival the recurrence
    starts from; None for one it cannot price: no law for it or a step between, or a
    queue KFD stopped."""
    backend, out = StepLinearBackend(StepLinearLaw(law)), {k: [] for k in host}

    def seconds(s):
        fitted, side = host[kind_of(s.view)], sides.get(fitting._vector_of(s, form))
        past = long_context(s.view, fitting._kernels(form))
        if not fitted.keys() >= set(SEGMENTS) or side != past:
            return None
        try:
            device = backend.price(s.view).seconds
        except CostRefused:
            return None
        x = fitting._host_x(s)
        return {k: float(np.dot(c, x)) for k, c in fitted.items()} | {"D": device}

    for passes in ranks:
        rank = [(step, s) for step, s in passes if s.view]
        for at, (held, _) in enumerate(rank):
            # Two behind in a record from before the recorder's "after" steps.
            ahead = enumerate(rank[at + 2 : at + 4], at + 3)
            stop = next((n for n, (s, _) in ahead if s["kind"] == "free"), None)
            if "device_s" not in held or stop is None:
                continue
            behind = rank[at + 1 : stop]
            free, sample = behind[-1]
            launch_end, end = held["launch_end"], held["arrived"]
            priced = [seconds(s) for _, s in behind]
            if None in priced or any(s["evicted_s"] for s, _ in behind):
                out[kind_of(sample.view)].append(None)
                continue
            for (step, _), p in zip(behind, priced):
                launched = launch(step["now"], p["E"], launch_end)
                start, read_end = max(launched, end), launched + step["read_s"]
                launch_end, end = charge(read_end, p["W_launch"], p["D"], end)
            out[kind_of(sample.view)].append((free["elapsed_s"], end - start))
    return out


def _elapsed_table(checked: dict) -> str:
    lines = ["kind | steps | not priced | recorded p50 | less p10 | p50 | p90, ms"]
    for kind, steps in checked.items():
        got = 1e3 * np.array([s for s in steps if s]).reshape(-1, 2)
        ms = ["-"] * 4
        if len(got):
            less = np.percentile(got[:, 0] - got[:, 1], (10, 50, 90))
            ms = [f"{np.median(got[:, 0]):.2f}", *(f"{v:+.2f}" for v in less)]
        lines.append(" | ".join([kind, str(len(got)), str(len(steps) - len(got)), *ms]))
    return "\n".join(lines)


def main(
    argv,
    doc: str,
    form: dict,
    key: str,
    kinds: Sequence[str],
    kind_of: Callable,
    charge: Callable,
) -> None:
    """The command `doc` describes, on `argv`: fit laws of the form `form`, the step
    law's key in its field `key`, host laws of `kinds`, each view's `kind_of`, and check
    both by `charge`."""
    p = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("records", nargs="+", type=Path, metavar="RECORD")
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument("--operators", required=True, type=Path, help="the operators' file")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"--out {args.out} exists; name a new directory")
    if len({r.resolve() for r in args.records}) < len(args.records):
        p.error("a RECORD is named twice")
    for record in args.records:
        if missing := [f for f in FILES if not (record / f).is_file()]:
            p.error(f"{record} holds no {', '.join(missing)}: no whole recorded serve")

    records = {str(r): read(r) for r in args.records}
    node = _one_node(records)
    form, timed = _form(args.operators, records, form)
    ranks = [rank for name, r in records.items() for rank in _ranks(name, r)]
    samples = [s for rank in ranks for _, s in rank]
    held = [s for s in samples if s.device_s is not None]
    free = [s for s in samples if s.host and s.cut is None]
    for steps, what in ((held, "held step's device_s"), (free, "free step's E")):
        if not steps:
            p.error(f"{', '.join(records)}: no {what}, so there is no law to fit")
    held, sides = _one_side(held, form)
    law, report = fitting.fit(held, form)
    if not (law.get("prefill") or law["decode"]):
        p.error(f"no vector of the step law is fitted: {json.dumps(law['unfitted'])}")
    # Its figures would set a span's first slow steps aside as warm.
    fitting.mark_held_out(law, report, held, form, figures=False)
    left, cut = left_out(held, law, form)
    law["provenance"] = f"the held steps of {', '.join(records)}; held out: {HELD_OUT}"
    host, law["host_fit"], errors = fit_host(free, kinds, kind_of)
    for s in (s for s in samples if s.host and s.cut not in (None, MET)):
        coef = host[kind_of(s.view)].get("W_launch", [np.nan] * 3)
        price = np.dot(coef, fitting._host_x(s))
        left.append(f"{s.cut} | {_told(s, s.host['W_launch'], price)}")
    for step, s in (r for rank in ranks for r in rank):
        if step["evicted_s"] and s.view and not s.cut:
            why = f"queues stopped {1e3 * step['evicted_s']:.0f} ms"
            left.append(f"{why} | {_told(s, step['elapsed_s'], _priced(law, s))}")
    keys = next(iter(records.values()))["keys"]
    law |= {key: keys[Kind.STEP_LINEAR_LAW.value], "node": node}
    law["operators_run"] = timed
    for told in ("settings", "host_state"):
        law[told] = {name: r[told] for name, r in records.items()}
    tried = {k: told.keys() - {LOOP} for k, told in law["host_fit"].items()}
    whole = {k: c for k, c in host.items() if c.keys() >= tried[k]}
    entry = {"key": keys[Kind.HOST_LAWS.value], "node": node, "laws": whole}
    checked = elapsed(ranks, law, host, sides, form, kind_of, charge)
    args.out.mkdir(parents=True)
    json_file.write_json(law, args.out / "step_linear.json")
    json_file.write_json(entry, args.out / "host.json")

    print(f"node: {json.dumps(node)}")
    print(f"steps: {len(samples)}, {len(held)} held and {len(free)} free with labels")
    print(f"host state: {json.dumps(law['host_state'])}")
    print(f"free steps left out: {sum(s.cut == MET for s in samples)} {MET}")
    for name, r in records.items():
        if any(s["burst"] is None for s in r["steps"]):
            print(f"{name} states no host state: none of its steps is left out")
            print("  for a burst, and which of them met one is unknown")
    print(f"unfitted: {json.dumps(law['unfitted'])}")
    print("\n".join(left) if left[1:] else "left out: none")
    for name, vector in fitting._vectors(law):
        fitted, told = vector["coefficients"], vector["fit"]
        print(f"{name}, {told['samples']} steps for {len(fitted)} coefficients:")
        print(f"  {json.dumps(fitted)} {json.dumps(told)}")
        print(f"  {furthest(held, law, name, form)}")
    for kind in kinds:
        for segment, told in law["host_fit"][kind].items():
            fitted = dict(zip(fitting.HOST_FEATURES, host[kind].get(segment, ())))
            told = {k: v for k, v in told.items() if k != "hull"}  # `host_fit` has it
            print(f"host {kind} {segment}: {json.dumps(fitted)} {json.dumps(told)}")
    print(f"\nheld out: {HELD_OUT}")
    print(fitting._table(fitting.held_out(held, form) | cut | errors))
    print("\nfree steps' elapsed time less the recurrence's")
    print(_elapsed_table(checked))
