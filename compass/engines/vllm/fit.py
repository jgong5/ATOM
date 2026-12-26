# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fit vLLM's step law and host law from recorded serves.

    python -m compass.engines.vllm.fit RECORD [RECORD ...] --out LAWS \\
        [--operators FILE]

RECORD is a directory `compass.engines.vllm.record` wrote. FILE is what
`compass.engines.vllm.operators` wrote on the same card and start: the seconds of
attention and of the matrix products, which a record of a step with a prompt needs.
LAWS is a new directory, given two files, each the run file's entry of its name:

  step_linear.json   the law `StepLinearLaw` loads, of the mixed form, fitted on
                     the held steps' device seconds less the operators', with its
                     `vllm_key`, its `node`, the records' `settings`, `host_fit`,
                     the host law's own report, and `operators_run`, the rest of FILE
  host.json          `key`, `node` and `laws[kind][segment]`, the coefficients
                     over `HOST_FEATURES` of `E`, `W_launch` and `W_post`, fitted
                     on the free steps; a step with a prefill row is `prefill`,
                     and a kind lacking a segment is left out

Records under two keys, or of two nodes or cards, are refused. A kind or segment
with too few steps is named under `unfitted` and gets no price. No step is dropped
for its time. One the step law leaves out is printed with its tokens, seconds and
price: of a vector with too few steps, or on the smaller side of `LONG_CONTEXT`.
So is a step near a stop of the queues, which neither law is fitted on, a free one by
its `W_launch` and any other by its elapsed time, and each fitted vector's step
furthest from the law, where a bad reading shows.

It prints both laws, their held-out errors, the step law's by the step's requests
too, and the free steps' elapsed time less
what the recurrence of `laws.launch` and `laws.charge` gives for them. That check
starts at a held step, whose kernels run a little longer than a free step's; no
law corrects it, so the difference holds it.
"""

import argparse
import dataclasses
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from compass.cost import json_file
from compass.cost.artifacts import Kind
from compass.cost.artifacts.keys import differ
from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView
from compass.engines.vllm import laws
from compass.pricing.step import step_linear_fit as fitting
from compass.pricing.step.step_labels import Sample
from compass.pricing.step.step_linear import (
    LONG_CONTEXT,
    StepLinearBackend,
    StepLinearLaw,
    long_context,
)

FORM = {"form": fitting.MIXED_FORM}
KINDS = ("decode", "prefill")
SEGMENTS = ("E", "W_launch", "W_post")
#: The errors of the steps with a prompt of so many seconds or less are told apart.
SHORT_S = 0.3
#: What every record holds, by its first DP rank.
FILES = ("node.json", "engine-dp0.jsonl", "worker-dp0-0.jsonl")
HELD_OUT = (
    f"each of {fitting.RUN_BLOCKS} contiguous spans of a serve's steps is priced by "
    "the laws fitted on the rest; a recording serve steps through its concurrencies "
    "in order, so a span lies near one of them and its error is partly extrapolation"
)


def _kind(view: BatchView) -> str:
    return "prefill" if view.prefill else "decode"


def _fixed(node: dict) -> dict:
    """`node` but for its cards' clocks."""
    cards = [{k: v for k, v in c.items() if k != "core_mhz"} for c in node["cards"]]
    return {**node, "cards": cards}


def _form(path: Path | None, records: Mapping[str, dict]) -> tuple[dict, dict]:
    """The options `fitting.fit` takes, with the operators in the file `path` if one
    is named, and what else that file states; refused where they were timed at another
    start than the first of `records`, or on another node or card."""
    if path is None:
        return FORM, {}
    told = json_file.read_json(path)
    form = FORM | {"operators": told.pop("operators")}
    name, record = next(iter(records.items()))
    key = record["keys"][Kind.STEP_LINEAR_LAW.value]
    moved = differ({k: key.get(k) for k in told["key"]}, told["key"])
    if moved := moved + differ(_fixed(record["node"]), _fixed(told["node"])):
        raise ValueError(
            f"the operators of {path} and the steps of {name} differ in "
            f"{', '.join(moved)}, so no one law holds for both"
        )
    return form, told


def _one_node(records: Mapping[str, dict]) -> dict:
    """The node of `records`, refused where a law's key, the host or a card but
    for its clock differs between two. Of several serves, a card's `core_mhz`
    lists each one's."""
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
            host = {k: step[k] for k in SEGMENTS if k in step}
            if bad := [k for k, v in host.items() if v <= 0]:
                raise ValueError(
                    f"{name} DP rank {dp} step {step['step']}: its {', '.join(bad)} is "
                    "not above 0 s, so the record's clocks do not add up"
                )
            view = BatchView(step["requests"])
            told = {"source": name, "run": run, "requests": []}
            device = step.get("device_s")
            ms = 1e3 * step["evicted_s"] if host else 0
            cut = f"host W_launch, queues stopped {ms:.0f} ms" if ms else None
            sample = Sample(step["step"], 0, view, device, cut, host, False, told)
            rank.append((step, sample))
        yield rank


def _one_side(samples: list[Sample]) -> tuple[list[Sample], dict[str, bool]]:
    """`samples` with those of each vector's smaller side of `LONG_CONTEXT` cut,
    as they ran another attention kernel, and whether the side kept is past it."""
    past: dict[str, list[bool]] = {}
    for s in samples:
        past.setdefault(fitting._vector_of(s, FORM), []).append(long_context(s.view))
    sides, out = {v: sum(p) > len(p) / 2 for v, p in past.items()}, []
    for s in samples:
        name = fitting._vector_of(s, FORM)
        if long_context(s.view) != sides[name]:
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


def _vector(sample: Sample) -> str:
    return fitting._vector_of(sample, FORM).removeprefix("decode ")


def _told(sample: Sample, seconds: float, price: float) -> str:
    tokens = sum(r.query_tokens for r in sample.view.requests)
    ms = f"{1e3 * seconds:.2f} | {1e3 * price:.2f}"
    return f"{sample.provenance['run']}, step {sample.step} | {tokens} | {ms}"


def furthest(held: list[Sample], law: dict, name: str) -> str:
    """The step the vector `name` is fitted on whose price misses it by most."""
    fitted = [s for s in held if s.cut is None and _vector(s) == name]
    step = max(fitted, key=lambda s: abs(_priced(law, s) / s.device_s - 1))
    told = _told(step, step.device_s, _priced(law, step))
    return f"furthest step, its tokens, recorded and priced ms | {told}"


def by_requests(held: list[Sample], folds: Mapping[str, dict]) -> str:
    """A table of the relative errors, whatever their sign, of the steps of `held`
    under the law of the other spans, by vector and the step's requests, those with a
    prompt apart by whether they took over `SHORT_S`."""
    errors: dict[str, dict] = {}
    for s in (s for s in held if s.cut is None):
        name, n = _vector(s), len(s.view.requests)
        if name == "prefill":
            name += f" {'over' if s.device_s > SHORT_S else 'to'} {SHORT_S} s"
        error = abs(_priced(folds[s.provenance["run"]], s) / s.device_s - 1)
        for count in (0, n):  # 0 is every count together
            errors.setdefault(name, {}).setdefault(count, []).append(error)
    lines = ["vector | requests | steps | p50 | p90 | largest"]
    for name in sorted(errors):
        for n, missed in sorted(errors[name].items()):
            told = " | ".join(f"{v:.1%}" for v in np.percentile(missed, (50, 90, 100)))
            lines.append(f"{name} | {n or 'all'} | {len(missed)} | {told}")
    return "\n".join(lines)


def left_out(
    held: list[Sample], law: dict, folds: Mapping[str, dict]
) -> tuple[list[str], dict]:
    """A table of the steps of `held` that `law` is not fitted on, and the cut ones'
    relative errors under the law of the other spans, `folds` (`fitting.held_out` has
    the rest), by why they were cut."""
    lines, errors = ["left out | step | tokens | recorded | priced, ms"], {}
    for s in held:
        name = _vector(s)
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


def fit_host(samples: list[Sample]) -> tuple[dict, dict, dict]:
    """The host laws of the free steps `samples`, by kind and segment, each one's
    report, and its relative errors on each span under the law of the others."""
    fitted, report, errors = {k: {} for k in KINDS}, {k: {} for k in KINDS}, {}
    for kind in KINDS:
        mine = [s for s in samples if _kind(s.view) == kind]
        for segment in SEGMENTS:
            rows = [
                (s.provenance["run"], fitting._host_x(s), s.host[segment]) for s in mine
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


def elapsed(ranks, law: dict, host: dict, sides: dict[str, bool]) -> dict:
    """Per kind, the (recorded, recurrence's) elapsed seconds of each free step two
    behind a held one, whose recorded launch end and arrival the recurrence starts
    from; None for one it cannot price: no law for it or the step before, or a
    queue KFD stopped."""
    backend, out = StepLinearBackend(StepLinearLaw(law)), {k: [] for k in KINDS}

    def seconds(s):
        fitted, side = host[_kind(s.view)], sides.get(fitting._vector_of(s, FORM))
        if len(fitted) < len(SEGMENTS) or side != long_context(s.view):
            return None
        try:
            device = backend.price(s.view).seconds
        except CostRefused:
            return None
        x = fitting._host_x(s)
        return {k: float(np.dot(c, x)) for k, c in fitted.items()} | {"D": device}

    for rank in ranks:
        for (held, _), *behind in zip(rank, rank[1:], rank[2:]):
            if "device_s" not in held:
                continue
            free, sample = behind[1]
            launch_end, end = held["launch_end"], held["arrived"]
            priced = [seconds(s) for _, s in behind]
            if None in priced or any(s["evicted_s"] for s, _ in behind):
                out[_kind(sample.view)].append(None)
                continue
            for (step, _), p in zip(behind, priced):
                launched = laws.launch(step["now"], p["E"], launch_end)
                start, read_end = max(launched, end), launched + step["read_s"]
                launch_end, end, _ = laws.charge(
                    read_end, p["W_launch"], p["D"], p["W_post"], end
                )
            out[_kind(sample.view)].append((free["elapsed_s"], end - start))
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("records", nargs="+", type=Path, metavar="RECORD")
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument(
        "--operators", type=Path, metavar="FILE", help="the operators' seconds"
    )
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"--out {args.out} exists; name a new directory")
    if len({r.resolve() for r in args.records}) < len(args.records):
        p.error("a RECORD is named twice")
    for record in args.records:
        if missing := [f for f in FILES if not (record / f).is_file()]:
            p.error(f"{record} holds no {', '.join(missing)}: no whole recorded serve")

    from compass.engines.vllm import record  # which imports vLLM

    records = {str(r): record.read(r) for r in args.records}
    node = _one_node(records)
    form, timed = _form(args.operators, records)
    ranks = [rank for name, r in records.items() for rank in _ranks(name, r)]
    samples = [s for rank in ranks for _, s in rank]
    held = [s for s in samples if s.device_s is not None]
    free = [s for s in samples if s.host and s.cut is None]
    for steps, what in ((held, "held step's device_s"), (free, "free step's E")):
        if not steps:
            p.error(f"{', '.join(records)}: no {what}, so there is no law to fit")
    held, sides = _one_side(held)
    law, report = fitting.fit(held, form)
    if not (law.get("prefill") or law["decode"]):
        p.error(f"no vector of the step law is fitted: {json.dumps(law['unfitted'])}")
    fitting.mark_held_out(law, report, held, form)
    del law["figures"]  # they set a span's first slow steps aside as warm
    folds = {run: fold for run, _, fold in fitting._fold_laws(held, form, 0)}
    left, cut = left_out(held, law, folds)
    law["provenance"] = f"the held steps of {', '.join(records)}; held out: {HELD_OUT}"
    host, law["host_fit"], errors = fit_host(free)
    for s in (s for s in samples if s.host and s.cut):
        coef = host[_kind(s.view)].get("W_launch", [np.nan] * 3)
        price = np.dot(coef, fitting._host_x(s))
        left.append(f"{s.cut} | {_told(s, s.host['W_launch'], price)}")
    for step, s in (r for rank in ranks for r in rank):
        if step["evicted_s"] and not s.cut:
            why = f"queues stopped {1e3 * step['evicted_s']:.0f} ms"
            left.append(f"{why} | {_told(s, step['elapsed_s'], _priced(law, s))}")
    keys = next(iter(records.values()))["keys"]
    law |= {"vllm_key": keys[Kind.STEP_LINEAR_LAW.value], "node": node}
    law |= {"operators_run": timed} if timed else {}
    law["settings"] = {name: r["settings"] for name, r in records.items()}
    whole = {k: c for k, c in host.items() if len(c) == len(SEGMENTS)}
    entry = {"key": keys[Kind.HOST_LAWS.value], "node": node, "laws": whole}
    checked = elapsed(ranks, law, host, sides)
    args.out.mkdir(parents=True)
    json_file.write_json(law, args.out / "step_linear.json")
    json_file.write_json(entry, args.out / "host.json")

    print(f"node: {json.dumps(node)}")
    print(f"steps: {len(samples)}, {len(held)} held and {len(free)} free with labels")
    print(f"unfitted: {json.dumps(law['unfitted'])}")
    print("\n".join(left) if left[1:] else "left out: none")
    for name, vector in fitting._vectors(law):
        fitted, told = vector["coefficients"], vector["fit"]
        print(f"{name}, {told['samples']} steps for {len(fitted)} coefficients:")
        print(f"  {json.dumps(fitted)} {json.dumps(told)}")
        print(f"  {furthest(held, law, name)}")
    for kind in KINDS:
        for segment, told in law["host_fit"][kind].items():
            fitted = dict(zip(fitting.HOST_FEATURES, host[kind].get(segment, ())))
            told = {k: v for k, v in told.items() if k != "hull"}  # `host_fit` has it
            print(f"host {kind} {segment}: {json.dumps(fitted)} {json.dumps(told)}")
    print(f"\nheld out: {HELD_OUT}")
    print(fitting._table(fitting.held_out(held, form) | cut | errors))
    print(f"\n{by_requests(held, folds)}")
    print("\nfree steps' elapsed time less the recurrence's")
    print(_elapsed_table(checked))


if __name__ == "__main__":
    main()
