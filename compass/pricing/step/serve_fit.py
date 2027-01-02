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
from itertools import chain
from pathlib import Path

import numpy as np

from compass.cost import json_file
from compass.cost.artifacts import Kind
from compass.cost.artifacts.keys import differ
from compass.cost.records import INTAKE_RECORD
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView
from compass.pricing.step import step_linear_fit as fitting
from compass.pricing.step.serve_laws import (
    GRAPH,
    LOOP,
    PATHED,
    SEGMENTS,
    launch,
    seconds,
)
from compass.pricing.step.serve_record import read
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    StepLinearBackend,
    StepLinearLaw,
    engine_key,
)

#: What every record holds, by its first DP rank.
FILES = ("node.json", "engine-dp0.jsonl", "worker-dp0-0.jsonl")
#: Why a free step that met a burst is in no host law.
MET = "met a burst of the host's CPUs"
COLD = "host W_launch, a kernel's first use"
#: What a host law's coefficients are on; the last, of a law by the launch's path alone.
FEATURES = (*fitting.HOST_FEATURES, "path")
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
    timed = _fixed(told["node"])
    ours = _fixed({k: record["node"].get(k) for k in timed})
    # One of a serve's cards times the products each of its ranks launches.
    ours["cards"] = [card for card in ours["cards"] if card in timed["cards"]]
    if moved := moved + differ(ours, timed):
        raise ValueError(
            f"the operators of {path} and the steps of {name} differ in "
            f"{', '.join(moved)}, so no one law holds for both"
        )
    return form, told


def _one_node(records: Mapping[str, dict], apart: str = "") -> dict:
    """The node of `records`, refused where a law's key but for `apart`, the host, a
    card but for its clock, or what a process may use differs between two. Of several
    serves, a card's `core_mhz` lists each one's."""
    (name, first), *others = records.items()
    for other, record in others:
        told = {
            f"{law} keys": (first["keys"][law], k) for law, k in record["keys"].items()
        }
        told["nodes"] = (_fixed(first["node"]), _fixed(record["node"]))
        for what, (ours, theirs) in told.items():
            if moved := [f for f in differ(ours, theirs) if f != apart]:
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
            host = {k: step[k] for k in (*SEGMENTS, LOOP, GRAPH) if k in step}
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
            # A DP rank serves a load of its own, which `pick_slots` holds out as one.
            load = f"{name} DP rank {dp}" if dp else name
            told = {"source": load, "run": run, "requests": []}
            device = step.get("device_s")
            ms = 1e3 * step["evicted_s"] if "W_launch" in host else 0
            cut = MET if host and step.get("burst") else None
            cut = f"host W_launch, queues stopped {ms:.0f} ms" if ms else cut
            sample = Sample(step["step"], 0, view, device, cut, host, False, told)
            rank.append((step, sample))
        yield rank


def _priced(law: dict, sample: Sample) -> float:
    """The seconds `law` gives the step, or nan."""
    try:
        return StepLinearBackend(StepLinearLaw(law)).price(sample.view).seconds
    except CostRefused:
        return np.nan


def _vector(sample: Sample, form: dict) -> str:
    return engine_key(sample.view, form["order"])


def _told(sample: Sample, seconds: float, price: float) -> str:
    tokens = sum(r.query_tokens for r in sample.view.requests)
    ms = f"{1e3 * seconds:.2f} | {1e3 * price:.2f}"
    return f"{sample.provenance['run']}, step {sample.step} | {tokens} | {ms}"


def furthest(held: list[Sample], law: dict, name: str, form: dict) -> str:
    """The step the vector `name` is fitted on whose price misses it by most."""
    fitted = [
        s
        for s in held
        if s.cut is None
        and name
        in (_vector(s, form), engine_key(s.view, form["order"], law["decode"]))
    ]
    step = max(fitted, key=lambda s: abs(_priced(law, s) / s.device_s - 1))
    told = _told(step, step.device_s, _priced(law, step))
    return f"furthest step, its tokens, recorded and priced ms | {told}"


def left_out(held: list[Sample], law: dict, form: dict) -> list[str]:
    """A table of the steps of `held` whose vector `law` could not fit."""
    lines = ["left out | step | tokens | recorded | priced, ms"]
    for s in held:
        name = _vector(s, form)
        if name in law["unfitted"]:
            told = _told(s, s.device_s, _priced(law, s))
            lines.append(f"{name}, {law['unfitted'][name]} | {told}")
    return lines


def _solved(rows: list[tuple]) -> tuple[list | None, dict]:
    """The host law on `rows` of (run, features, seconds) and its report, or None
    and why there is none."""
    from scipy.spatial import QhullError

    try:
        x, y = [r[1][:3] for r in rows], [r[2] for r in rows]
        by = [("path", [r[1][3] for r in rows])] if rows and rows[0][1][3:] else ()
        return fitting._host_law(x, y, fitting.HOST_FEATURES, columns=by)
    except (ValueError, QhullError) as e:
        return None, {"unfitted": str(e).splitlines()[0]}


def _x(sample: Sample) -> tuple[int, int, int]:
    return fitting._host_x(sample) if sample.view else (1, 0, 0)


def _host_s(host: dict, sample: Sample, kind_of: Callable, path) -> dict[str, float]:
    """The seconds the host laws `host` give the step, by segment."""
    _, tokens, rows = _x(sample)
    taken = path(tokens) if path else 0
    return seconds(host, kind_of(sample.view), tokens, rows, taken)


def _cold(samples: list[Sample], kind_of: Callable) -> list[Sample]:
    """The free steps `samples`, an eager one `cut` whose launch took over `WARM_FACTOR`
    times its kind's median: it compiled or loaded a kernel for its first use."""
    eager = [s for s in samples if s.cut is None and s.view and not s.view.graph_rows]
    launches = {}
    for s in eager:
        launches.setdefault(kind_of(s.view), []).append(s.host["W_launch"])
    most = {k: fitting.WARM_FACTOR * np.median(v) for k, v in launches.items()}
    cold = {id(s) for s in eager if s.host["W_launch"] > most[kind_of(s.view)]}
    return [dataclasses.replace(s, cut=COLD) if id(s) in cold else s for s in samples]


def fit_host(
    samples: list[Sample],
    kinds: Sequence[str],
    kind_of: Callable,
    path: Callable | None = None,
) -> tuple[dict, dict, dict]:
    """The host laws of the free steps `samples`, by kind, `kind_of` of a step's
    view, and segment, each one's report, and its relative errors on each span under
    the law of the others. A pass that launched nothing has no view, and `E` alone. An
    engine's `path` of a step's tokens takes their and the rows' place in `PATHED`."""
    fitted, report, errors = {k: {} for k in kinds}, {k: {} for k in kinds}, {}
    timed = [k for k in (LOOP, GRAPH) if any(k in s.host for s in samples)]
    for kind in kinds:
        mine = [s for s in samples if kind_of(s.view) == kind]
        launched = not mine or mine[0].view
        for segment in (*SEGMENTS, *timed) if launched else ("E",):
            rows = [
                (s.provenance["run"], _x(s), s.host[segment])
                for s in mine
                if segment in s.host
            ]
            if path and (kind, segment) == PATHED:
                rows = [(run, (1, 0, 0, path(x[1])), y) for run, x, y in rows]
            coef, report[kind][segment] = _solved(rows)
            if coef is None:
                continue
            fitted[kind][segment] = coef
            missed = errors[f"host {kind} {segment}"] = []
            for run in dict.fromkeys(r[0] for r in rows):
                coef = _solved([r for r in rows if r[0] != run])[0]
                for _, x, took in (r for r in rows if r[0] == run):
                    price = np.nan if coef is None else np.dot(coef, x)
                    missed.append(float(price / took - 1))
    return fitted, report, errors


def elapsed(
    ranks,
    law: dict,
    host: dict,
    kind_of: Callable,
    charge: Callable,
    alone=False,
    path: Callable | None = None,
) -> dict:
    """Per kind, the (recorded, recurrence's) elapsed seconds of the first free step two
    or three behind each held one, whose recorded launch end and arrival the recurrence
    starts from; None for one it cannot price: no law for it or a step between, or a
    queue KFD stopped. Where each step runs `alone`, the next one behind any step."""
    backend, out = StepLinearBackend(StepLinearLaw(law)), {k: [] for k in host}

    def price(s):
        if not host[kind_of(s.view)].keys() >= set(SEGMENTS):
            return None
        try:
            device = backend.price(s.view).seconds
        except CostRefused:
            return None
        return _host_s(host, s, kind_of, path) | {"D": device}

    for passes in ranks:
        rank = [(step, s) for step, s in passes if s.view]
        for at, (held, _) in enumerate(rank):
            # Two behind in a record from before the recorder's "after" steps.
            first, last = (1, 2) if alone else (2, 4)
            ahead = enumerate(rank[at + first : at + last], at + first + 1)
            stop = next((n for n, (s, _) in ahead if s["kind"] == "free"), None)
            if stop is None or not (alone or "device_s" in held):
                continue
            behind = rank[at + 1 : stop]
            free, sample = behind[-1]
            launch_end, end = held["launch_end"], held["arrived"]
            priced = [price(s) for _, s in behind]
            if None in priced or any(s["evicted_s"] for s, _ in behind):
                out[kind_of(sample.view)].append(None)
                continue
            for (step, _), p in zip(behind, priced):
                launched = launch(step["now"], p["E"], launch_end)
                # `elapsed_s` starts at an eager step's first kernel, before a graph's.
                late = 0.0 if step.get("graph_rows") else p.get(GRAPH, 0.0)
                start, read_end = max(launched + late, end), launched + step["read_s"]
                launch_end, end = charge(
                    read_end, p["W_launch"], p["D"], end, p.get(GRAPH, 0.0)
                )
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


def fit_intake(records: Sequence[Path]) -> tuple[dict | None, str]:
    """The ``http_intake`` term of the API server's stamps in those of `records` that
    hold any, its ``fixed_s`` fitted on the loop's busy periods, or None, and what to
    print of it."""
    paths = [path for r in records if (path := r / INTAKE_RECORD).is_file()]
    if not paths:
        return None, "no record holds the API server's stamps"
    try:
        term, report = fitting.fit_intake(paths, busy=[None] * len(paths))
    except ValueError as e:
        return None, str(e)
    if why := report.get("fixed_s_is_idle_s"):
        return None, why
    return term, f"{json.dumps(term)} {json.dumps(report)}"


def main(
    argv,
    doc: str,
    form: dict,
    key: str,
    kinds: Sequence[str],
    kind_of: Callable,
    charge: Callable,
    apart: str = "",
    path: Callable | None = None,
) -> None:
    """The command `doc` describes, on `argv`: fit laws of the form `form`, the step
    law's key in its field `key`, host laws of `kinds`, each view's `kind_of`, and check
    both by `charge`. Records may differ in `apart`, the host law key's field that says
    each step runs alone; the host law is then of those that agree with the first. `path`
    is of the engine whose launch of a decode goes by its tokens (`fit_host`)."""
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
    node = _one_node(records, apart)
    form, timed = _form(args.operators, records, form)
    of = {name: list(_ranks(name, r)) for name, r in records.items()}
    ranks = list(chain(*of.values()))
    samples = [s for rank in ranks for _, s in rank]
    held = [s for s in samples if s.device_s is not None]
    modes = {n: r["keys"][Kind.HOST_LAWS.value].get(apart) for n, r in records.items()}
    alone = modes[str(args.records[0])]
    own = [name for name, mode in modes.items() if mode == alone]
    timing = list(chain(*map(of.get, own)))
    hosted = _cold([s for rank in timing for _, s in rank if s.host], kind_of)
    free = [s for s in hosted if s.cut is None]
    graphs = [s for s in samples if s.view and s.view.graph_rows]
    if alone and graphs and not any(s.device_s for s in graphs):
        p.error(
            f"{', '.join(records)}: no graph's step gives its device_s, and under {apart} "
            "none can, as each starts on an idle card; add an overlap record where one "
            "starts behind a running step: the same server's without it, named after these"
        )
    for steps, what in ((held, "held step's device_s"), (free, "free step's E")):
        if not steps:
            p.error(f"{', '.join(records)}: no {what}, so there is no law to fit")
    law, report = fitting.fit(held, form)
    form |= {"slots": law["slots"]}  # a fold's too: a span alone would pick another
    if not fitting._vectors(law):
        p.error(f"no vector of the step law is fitted: {json.dumps(law['unfitted'])}")
    # Its figures would set a span's first slow steps aside as warm.
    fitting.mark_held_out(law, report, held, form, figures=False)
    left = left_out(held, law, form)
    law["provenance"] = f"the held steps of {', '.join(records)}; held out: {HELD_OUT}"
    host, law["host_fit"], errors = fit_host(free, kinds, kind_of, path)
    for s in (s for s in hosted if s.cut not in (None, MET)):
        price = _host_s(host, s, kind_of, path).get("W_launch", np.nan)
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
    tried = {k: told.keys() - {LOOP, GRAPH} for k, told in law["host_fit"].items()}
    whole = {k: c for k, c in host.items() if c.keys() >= tried[k]}
    entry = {"key": keys[Kind.HOST_LAWS.value], "node": node, "laws": whole}
    intake, told_intake = fit_intake([Path(name) for name in own])
    if intake:
        entry["http_intake"] = intake
    checked = elapsed(timing, law, host, kind_of, charge, alone, path)
    args.out.mkdir(parents=True)
    json_file.write_json(law, args.out / "step_linear.json")
    json_file.write_json(entry, args.out / "host.json")

    print(f"node: {json.dumps(node)}")
    print(f"steps: {len(samples)}, {len(held)} held and {len(free)} free with labels")
    print(f"host state: {json.dumps(law['host_state'])}")
    print(f"free steps left out: {sum(s.cut == MET for s in hosted)} {MET}")
    for name, r in records.items():
        if any(s["burst"] is None for s in r["steps"]):
            print(f"{name} states no host state: none of its steps is left out")
            print("  for a burst, and which of them met one is unknown")
    print(f"unfitted: {json.dumps(law['unfitted'])}")
    print("\n".join(left) if left[1:] else "left out: none")
    for kind, told in law["slots"].items():
        print(f"slot's k, {kind} vectors: {json.dumps(told)}")
    for name, vector in fitting._vectors(law):
        fitted, told = vector["coefficients"], vector["fit"]
        print(f"{name}, {told['samples']} steps for {len(fitted)} coefficients:")
        print(f"  {json.dumps(fitted)} {json.dumps(told)}")
        print(f"  {vector['hull']['kind']} hull, k={vector['slot']}")
        print(f"  {furthest(held, law, name, form)}")
    for kind in kinds:
        for segment, told in law["host_fit"][kind].items():
            fitted = dict(zip(FEATURES, host[kind].get(segment, ())))
            told = {k: v for k, v in told.items() if k != "hull"}  # `host_fit` has it
            print(f"host {kind} {segment}: {json.dumps(fitted)} {json.dumps(told)}")
    print(f"http_intake{'' if intake else ' not stated'}: {told_intake}")
    print(f"\nheld out: {HELD_OUT}")
    print(fitting._table(fitting.held_out(held, form) | errors))
    print("\nfree steps' elapsed time less the recurrence's")
    print(_elapsed_table(checked))
