# SPDX-License-Identifier: MIT
"""Schedule agreement and end-to-end results: a simulated cell against N real runs of it.

    python -m atom.compass.validate.runs SIMULATED REAL...

Each argument is a run directory: its step record in `steps/` and aiperf's
export in `artifacts/profile_export_aiperf.json`. SIMULATED is the cell at its
backend, and REAL two or more real runs of it, spaced in time. A run with no
export yet, one still recording, is refused by name, and so is a run
`cctraces_sim.sh` wrote with no `artifacts/client_run.json` yet, one still
finishing, when another such run holds one.

A directory `cctraces_sim.sh` wrote is graded as below when it holds
`artifacts/client_run.json`, whole when it does not. When a real run is graded
whole, so is every run of its cell: one `record` or `run` wrote, below, on
every step from its warmup's start, refused for the reasons below but its
warmup's, and when steps of a request its export does not name follow its own,
unless the export states `server_stopped`, as `client.sh --stop` sets it once
it stopped the server: those steps are then of requests aiperf cancelled at
its cutoff, since no later client run reached the server. SIMULATED is refused
when its run.json, the run file it ran, skips host segments, adds host and
device time (`host_additive`), has no host laws, or turns the step roofline on
with no step grid; a real run's server never
reads the run file it was handed. It is also refused when an engine's hand-in
in it, `lp-engine*.json`, states an assumed `memory_readings` member, naming
each assumption. In one `record` or `run` wrote, whose run.json
states a `format_version`, the graded client run is the one whose export is
`artifacts/client_run.json`, split from the record by `parity.served`: only
its steps are graded, and every run's client must have been given the same
`traces` and `arguments`, as its export states them; which traces its finished
requests came from moves with its schedule. A step holding only requests its
export names as its warmup's (`warmup`) is its warmup, and not graded; so is a
step holding only requests of the earlier client runs against its servers its
export names (`after`, each by its directory relative to its own, as
`client.sh --after` writes it), whose exports name every request they sent
that aiperf recorded; and so is a step before its warmup's start, of requests
no export names, as a smoke request or one aiperf lost when killed: grading
never replays it, so naming it changes no grade. It is refused, naming every
reason, when steps of any other request precede its own from its warmup's
start on: they are then of a client run no export names,
whose prefix cache it meets; when an earlier client run holds no export; when
any step from its first on, its warmup's included, holds a request of an
earlier client run, which had then not ended when it started; when its export
names no warmup, since its first steps may then be cold; when no step before
its own first holds a request the export names as the warmup's, since its
graded steps may then precede it; when any step from its own first on, its own
or not, holds such a request, since its warmup has then not ended when it
starts; when its export lacks traces or
arguments; when its export lists `unnamed` requests, naming each by its
`x_request_id`, since no step can be matched to them; and when its run.json
names `aiter_jit_builds`, the JIT compiles its server ran or began while
it served, since a step may have waited on a build (`compass record` and a real
`cctraces_sim.sh` cell write it), or its steps hold `arrivals.json`. A real run is
refused when its run.json holds `run_file`. A simulated run, refused without
`run_file`, is also refused when it skips host segments or adds host and device
time (`host_additive`), or its run file has no host laws and so prices no host
time; when the step roofline was on in a run of
another backend than the step grid, which always prices below it; when its
first client run refused anything, or has no summary to say, or priced no step,
since the graded client run then came later; when it ran the step grid without
a coverage check; when its backend's fit inputs were profiled or served a trace
it served; and when its engines read an assumed `memory_readings` member,
naming each assumption its `provenance` lists, since its KV blocks rest on
readings no start took. The step grid's plan, an input of `source` `plan`, is
not one: it placed the points from shapes alone, so it may have read any trace,
a graded one included.
Beside the table, the command states how many of that client run's steps its
backend extrapolated and a fallback below it priced.

A deployment `deploy.sh` wrote holds a server's directory per side,
`prefill/` and `decode/`, or per instance above one of a side, `prefill0/`,
`decode1/`, ..., and its client's export beside them. Each is checked and
graded as a run `record` or `run` wrote, against that export, and the step
families below are per side (`counts prefill`, `counts decode`, ...); end to
end is the deployment's, once. The export names decode's response ids; a
prefill instance's record names a request by its own, so it is split through
every decode instance's `transfers`, which join prefill's DP rank and request
id, or under early handoff the prefill request's own transfer id, to the
decode response id. Above one prefill instance, each numbers its
request ids on its own, so only the transfers that name it by the instance
fields `report.split` reads take part (`prefill_join`). A record of several
DP ranks is graded over every rank's steps: counts summed over ranks,
distributions over every rank's steps, and the warmup checks on its steps in
step order, every rank's step k one forward.

The tolerance of a metric is the real runs' own spread: its distance between
every ordered pair of real runs, at most. A metric's result is its distance
from the simulated cell to each real run. The families:

- counts, from the step record and the export: steps and tokens per kind,
  preemptions, prefill streaks, requests completed. Distance `|a - b|`.
  `exact` where every real run has the simulated cell's value. `prefill
  tokens` counts only the requests both runs issued, since which turns a
  cc-traces run issues before its cutoff moves with its end-to-end time; the
  values it reports are the cell totals.
- one run, `prefill tokens`: the prefill tokens of the requests only the first
  run issued less those only the second did, `not gated`. A request is its
  prompt length and its place in arrival order among the run's requests of
  that length, which a prefix-cache hit does not move; the requests a record
  never names, their prefill unfinished, are one request.
- distributions, per step from the step record: batch width, scheduled
  tokens, context tokens, and the cached fraction of a prefill step's context.
  Distance: the two-sample KS statistic. A distribution no run samples, as
  a decode side's cached fraction, is left out.
- end to end, from the export: TTFT and TPOT (aiperf's inter-token latency)
  at p90, request and output-token throughput. Distance `|a / b - 1|`.
  `ungradeable` where the real spread exceeds the target, 10% for each;
  else `within target` where every result is inside it. A run whose export
  lacks one of them is refused, naming the field.

Every metric is `inside the real spread` where each result is at most the
spread, else `outside`.

A step is prefill when any of its rows is. A preemption is a request's row
that is prefill after one of its decode rows, or that reads no more context
than its previous row did.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from itertools import permutations
from pathlib import Path

from scipy.stats import ks_2samp

from compass.cost.json_file import read_json, read_jsonl
from compass.engines.atom.drive import aiter_jit
from compass.engines.atom.parity import ARRIVALS, prefill_transfer_ids, read, transfers
from compass.engines.atom.parity.served import served
from compass.engines.atom.report.split import _instances
from compass.engines.atom.run import (
    CLIENT_DIR,
    ENGINE,
    HOST_ADDITIVE,
    LP_FILE,
    STEP_GRID,
    SUMMARY_FILE,
    entries,
)

EXPORT = "artifacts/profile_export_aiperf.json"
#: The export of the client run a `record` or `run` directory grades.
CLIENT_RUN = "artifacts/client_run.json"
#: The export's list of the earlier client runs against its servers.
AFTER = "after"
#: A deployment's sides, each its servers' directory in it.
SIDES = ("prefill", "decode")
#: The one target of every end-to-end metric.
TARGET = 0.10
ASSUMED = "its engines read assumed memory_readings members: {}"
END_TO_END = {
    "ttft p90": ("time_to_first_token", "p90"),
    "tpot p90": ("inter_token_latency", "p90"),
    "request throughput": ("request_throughput", "avg"),
    "output token throughput": ("output_token_throughput", "avg"),
}


def sides(run) -> list[Path]:
    """Where `run`'s servers wrote their records: the prefill/ and decode/ of a
    deployment `deploy.sh` wrote, or, above one instance of a side, that side's
    prefill<k>/ or decode<k>/, in index order, else `run` itself."""
    run = Path(run)
    found = []
    for side in SIDES:
        if (run / side).is_dir():
            found.append(run / side)
            continue
        indexed = (p for p in run.glob(f"{side}*") if p.name[len(side) :].isdigit())
        found += sorted(
            (p for p in indexed if p.is_dir()), key=lambda p: int(p.name[len(side) :])
        )
    return found or [run]


def _steps(cell) -> list[dict]:
    """Every DP rank's steps, rank by rank, their dummy runs left out."""
    # Each rank's record, and not the cost lines a simulated run writes beside it.
    ranks = sorted((Path(cell) / "steps").glob("dp*[0-9].jsonl"))
    if not ranks:
        raise ValueError(f"{cell} holds no DP rank's record")
    return [s for r in ranks for s in read_jsonl(r) if not s["is_dummy_run"]]


def _requests(steps) -> collections.Counter:
    """Prefill tokens per request, keyed by (prompt length, arrival place)."""
    tokens, length = collections.Counter(), {}
    for step in steps:
        rank = step.get("dp_rank")  # each rank numbers its own requests
        named = {request for request, _key, *_response_id in step["named"]}
        for (request, _n, context), (q, _c, decode) in zip(step["batch"], step["rows"]):
            tokens[rank, request] += 0 if decode else q
            if request in named:  # its final chunk: the context is the prompt
                length[rank, request] = context
    out, seen = collections.Counter(), collections.Counter()
    for request in sorted(tokens):  # request ids number a rank's arrivals
        n = length.get(request)
        out[None if n is None else (n, seen[n])] += tokens[request]
        seen[n] += 1
    return out


def _both(a, b) -> int:
    return abs(sum(n - b[k] for k, n in a.items() if k in b))


def _one_run(a, b) -> int:
    only_a = sum(n for k, n in a.items() if k not in b)
    return abs(only_a - sum(n for k, n in b.items() if k not in a))


def _prefill(step) -> bool:
    return not all(decode for _q, _c, decode in step["rows"])


def _counts(steps, export) -> dict:
    out = dict.fromkeys(
        (
            "prefill steps",
            "decode steps",
            "prefill tokens",
            "decode tokens",
            "preemptions",
            "prefill streaks",
        ),
        0,
    )
    # Summed over DP ranks: each rank's streaks and requests are its own.
    last, was_prefill = {}, {}
    for step in steps:
        prefill, rank = _prefill(step), step.get("dp_rank")
        out["prefill steps" if prefill else "decode steps"] += 1
        out["prefill streaks"] += int(prefill and not was_prefill.get(rank))
        was_prefill[rank] = prefill
        for (request, _n, _c), (q, context, decode) in zip(step["batch"], step["rows"]):
            out[f"{'decode' if decode else 'prefill'} tokens"] += q
            before = last.get((rank, request))
            if before and not decode and (before[1] or context <= before[0]):
                out["preemptions"] += 1
            last[rank, request] = (context, decode)
    out["requests completed"] = export["request_count"]["avg"]
    return out


def _distributions(steps) -> dict:
    cached = [
        sum(c - q for q, c, _ in s["rows"]) / sum(c for _, c, _ in s["rows"])
        for s in steps
        if _prefill(s)
    ]
    return {
        "batch width": [len(s["rows"]) for s in steps],
        "scheduled tokens": [sum(q for q, _, _ in s["rows"]) for s in steps],
        "context tokens": [sum(c for _, c, _ in s["rows"]) for s in steps],
        "cached fraction": cached,
    }


def _end_to_end(cell, export) -> dict:
    """The end-to-end metrics `export`, `cell`'s, states; refuses it naming
    each field it lacks."""
    lacks = [
        f"{k} {stat}"
        for k, stat in END_TO_END.values()
        if stat not in export.get(k, {})
    ]
    if lacks:
        raise ValueError(f"{cell}'s {EXPORT} states no {lacks}; it is not graded")
    return {name: export[k][stat] for name, (k, stat) in END_TO_END.items()}


def named_by_prefill(
    export, prefill, decode, fields=None, keys=("requests", "warmup")
) -> dict:
    """`export`, whose names are decode's response ids, with each request of
    its mappings at `keys` renamed by the response id `prefill`'s record names
    it by: its prefill DP rank and request id, or under early handoff its own
    transfer id (`parity.prefill_transfer_ids`), join the decode response id in
    `decode`'s `transfers`. `decode` is one decode instance's directory or a
    list of them; `fields`, the instance fields `prefill_join` gives, keeps
    only the transfers that came from `prefill`."""
    decodes = [decode] if isinstance(decode, (str, os.PathLike)) else decode
    sent = {}
    for d in decodes:
        sent |= transfers(Path(d) / "steps", fields)
    own, names = prefill_transfer_ids(Path(prefill) / "steps"), {}
    for rank, steps in read(Path(prefill) / "steps").items():
        for step in steps:
            for key, request in step.get("request_ids", {}).items():
                response = step["response_ids"][key]
                if (name := sent.get((rank, own.get(response, request)))) is not None:
                    names[name] = response

    def renamed(requests):
        return {names.get(n, n): r for n, r in (requests or {}).items()}

    return export | {k: renamed(export.get(k)) for k in keys}


def prefill_join(record) -> tuple[list[Path], dict] | None:
    """The decode instances and the instance fields through which `record`, a
    prefill instance of a deployment, joins its client's export
    (`named_by_prefill`), as `report.split` reads them: a real instance's
    handshake port, which the deployment's run.json states, a simulated one's
    engine id, and none where it is its side's only instance. None for any
    other record, and for a prefill side with no decode side."""
    record = Path(record)
    run = record.parent
    if record not in sides(run) or not record.name.startswith(SIDES[0]):
        return None
    path = run / "run.json"
    meta = read_json(path) if path.is_file() else {}
    prefills, decodes = _instances(run, meta, simulated="run_file" in meta)
    return (decodes, dict(prefills)[record]) if decodes else None


def deployment_side(record) -> bool:
    """Whether `record` is an instance of a side of a deployment with a prefill
    side, behind its router: one of the directories `sides` finds beside it."""
    found = sides(Path(record).parent)
    return Path(record) in found and any(p.name.startswith(SIDES[0]) for p in found)


def _earlier(client, export) -> tuple[dict, list[str]]:
    """The requests of the earlier client runs against its servers that
    `export`, the graded run's in `client`, names, their warmups' included,
    each to None; and why any cannot be read. Each is named by its directory
    relative to the graded run's, so a copy of the two, or links to their
    files, still find each other."""
    base = (Path(client) / CLIENT_RUN).resolve().parents[1]
    names, why = {}, []
    for after in export.get(AFTER) or ():
        path = base / after / CLIENT_RUN
        if not path.is_file():
            why.append(f"its earlier client run {after} holds no {CLIENT_RUN}")
            continue
        earlier = read_json(path)
        names |= dict.fromkeys([*earlier["requests"], *(earlier.get("warmup") or ())])
    return names, why


def _client_run(cell, run, client, whole=False, simulated=False) -> tuple:
    """The steps of the client run `cell` grades, the traces its client was
    given, and its warmup: how many requests its export, in `client`, names as
    the warmup's, how many steps hold only those, and under `unnamed` the steps
    before it holding requests no export names, where any do; refuses, naming every
    reason, a run grading does not take. Its DP ranks step together, so their
    steps are taken in step order, every rank's step k one."""
    if (Path(cell) / "steps" / ARRIVALS).exists():
        raise ValueError(f"{cell} is not graded: its {ARRIVALS} renumbers its steps")
    steps = _steps(cell)
    export = read_json(Path(client) / CLIENT_RUN)
    earlier, why = _earlier(client, export)
    joined = prefill_join(cell) if Path(cell).parent == Path(client) else None
    if joined is not None:
        keys = ("requests", "warmup", "earlier")
        export = named_by_prefill(export | {"earlier": earlier}, cell, *joined, keys)
        earlier = export["earlier"]
    warmup_names, earlier = set(export.get("warmup") or ()), set(earlier)
    record = served(Path(cell) / "steps", [export["requests"]])
    split = [s for rank in record.values() for s in rank if not s["is_dummy_run"]]
    order = sorted(range(len(split)), key=lambda i: split[i]["step"])
    steps, split = [steps[i] for i in order], [split[i] for i in order]
    # Each DP rank keys its own requests, so two ranks' keys meet.
    ids = {
        (s.get("dp_rank"), k): v
        for s in split
        for k, v in s.get("response_ids", {}).items()
    }
    held = [
        {ids.get((s.get("dp_rank"), r[0]), r[0]) for r in s["batch"]} for s in split
    ]
    warm = [bool(names) and names <= warmup_names for names in held]
    mine = [s["client_run"] == 0 for s in split]
    traces = sorted({t for s, m in zip(split, mine) if m for t in s["traces"]})
    first = mine.index(True)
    # Its warmup starts it: an earlier run's steps all end before, on every rank.
    at = next(i for i, (m, n) in enumerate(zip(mine, held)) if m or n & warmup_names)
    start = split[at]["step"]
    # Each step from its warmup's start to its own first holds only its
    # warmup's or earlier runs' requests; one before, never graded, may hold any.
    unsent = [i for i, n in enumerate(held[:first]) if n - warmup_names - earlier]
    passed = [i for i in unsent if split[i]["step"] < start]
    if refused := [split[i]["step"] for i in unsent if split[i]["step"] >= start]:
        why.append(
            "steps of requests it did not send precede its own from its warmup's "
            f"start on, {len(refused)} from step {refused[0]}, and no earlier "
            "client run's export names them"
        )
    crossed = [
        s["step"] for s, n in zip(split, held) if s["step"] >= start and n & earlier
    ]
    if crossed:
        why.append(
            f"steps from its first on, its warmup's included, hold a request of an "
            f"earlier client run, {len(crossed)} from step {crossed[0]}, so that run "
            "had not ended when it started"
        )
    if whole:  # its warmup's steps are graded too, and so would a later client run's be
        after = zip(split[first:], mine[first:], warm[first:])
        later = [s["step"] for s, m, w in after if not (m or w)]
        # A server stopped after it served no later one: those steps are of its
        # requests aiperf cancelled at its cutoff and recorded nothing of.
        if later and not export.get("server_stopped"):
            why.append(
                f"steps of requests it did not send follow its own, {len(later)} "
                f"from step {later[0]}, and it is graded whole"
            )
        warmup = (export.get("warmup") or {}).values()
        traces = sorted({*traces, *(r["trace"] for r in warmup)})
    elif not warmup_names:
        why.append("its export names no warmup, so its first steps may be cold")
    elif not any(names & warmup_names for names in held[:first]):
        why.append(
            "no step before its own first holds its warmup, so its first steps may be cold"
        )
    late = [s["step"] for s, n in zip(split[first:], held[first:]) if n & warmup_names]
    if late and not whole:
        why.append(
            "steps from its own first on hold a request of its warmup, "
            f"{len(late)} from step {late[0]}, so its warmup has not ended when it starts"
        )
    if "traces" not in export:
        why.append("its export names no traces its client was given")
    if "arguments" not in export:
        why.append("its export names no arguments its client was given")
    if unnamed := [u["x_request_id"] for u in export.get("unnamed") or ()]:
        why.append(f"its export lists requests no step can be matched to: {unnamed}")
    if built := aiter_jit.refusal(run):
        why.append(built)
    if simulated and "run_file" in run:
        why += _not_graded(run, traces)
    elif simulated and "format_version" in run:
        why.append("its run.json holds no run_file, so no `run` wrote it")
    elif "run_file" in run:
        why.append("its run.json holds a run_file, so `run` wrote it")
    if why:
        raise ValueError(f"{cell} is not graded: " + "; ".join(why))
    if whole:  # from its warmup's start on: no step before is graded
        return [s for s in steps if s["step"] >= start], None, None
    warmup = {"requests": len(warmup_names), "steps": sum(warm)}
    if passed:
        ends = [steps[i].get("t_exit_ns") for i in passed]
        begins = steps[at].get("t_enter_ns")
        timed = None not in (begins, *ends)
        # A request id no response id names is its own DP rank's.
        unnamed = {
            (split[i].get("dp_rank"), n) for i in passed for n in held[i] - earlier
        }
        warmup["unnamed"] = {
            "steps": len(passed),
            "requests": len(unnamed),
            "before_s": (begins - max(ends)) / 1e9 if timed else None,
            "before_steps": start - split[passed[-1]]["step"],
        }
    return [s for s, m in zip(steps, mine) if m], export["traces"], warmup


def _run_file_not_graded(run_file, roofline) -> list[str]:
    """Why a simulated run of `run_file`, the step roofline on if `roofline`,
    is not graded, as its run file says."""
    why = []
    if "host" not in run_file:
        why.append("its run file has no host laws, so it prices no host time")
    if roofline and STEP_GRID not in run_file:
        why.append("the step roofline was on")
    if run_file.get(HOST_ADDITIVE):
        why.append("it adds host and device time, a what-if run")
    return why


def _not_graded(run, traces) -> list[str]:
    """Why a simulated run, `run` its run.json, whose client run served
    `traces`, is not graded."""
    why, refused, coverage = [], run.get("refusals"), run["coverage"]
    if run["skip"]:
        why.append(f"it skips host segments {run['skip']}, a what-if run")
    why += _run_file_not_graded(run["run_file"], run["step_roofline"])
    if refused is None:
        why.append("its first client run has no summary, so its refusals are unknown")
    elif refused["count"]:
        why.append(f"it refused {refused['count']}: {refused['reasons']}")
    if refused and refused.get("steps") == 0:
        why.append("its first client run priced no step, so it is not the graded one")
    if STEP_GRID in run["run_file"] and not coverage:
        why.append("it ran the step grid without a coverage check")
    provenance = run["provenance"]["provenance"] or {}
    inputs = [i for i in provenance.get("inputs") or () if i.get("source") != "plan"]
    if fitted := sorted({t for i in inputs for t in i["traces"]} & set(traces)):
        why.append(f"its backend was fitted on traces it served: {fitted}")
    if profiled := [i["run"] for i in inputs if i.get("profiled")]:
        why.append(f"its backend was fitted on profiled inputs: {profiled}")
    if assumed := run["provenance"].get("memory_readings_assumed"):
        why.append(ASSUMED.format(assumed))
    return why


def graded(cell, client=None, whole=False, simulated=False) -> tuple:
    """The steps `cell` grades, every DP rank's; the traces its client was
    given, and its warmup, as `_client_run` gives them, both None where it is
    graded whole, as it is when `whole`. `client` holds the client's export,
    `cell` itself unless `cell` is a deployment's side."""
    client = client or cell
    path = Path(cell) / "run.json"
    run = read_json(path) if path.exists() else {}
    if "format_version" in run or (Path(client) / CLIENT_RUN).is_file():
        return _client_run(cell, run, client, whole, simulated)
    return _steps(cell), None, None


def graded_whole(real) -> bool:
    """Whether a cell of the `real` runs grades every run whole: when one holds
    no client run. A run.json with a `format_version` and no client run is
    refused when graded, either way."""
    return not all((Path(r) / CLIENT_RUN).is_file() for r in real)


def _refuse_by_run_file(cell) -> None:
    """Refuse the simulated `cell`, a directory `cctraces_sim.sh` wrote, when
    the run file it ran, its run.json, says it is not graded, or when an
    engine's hand-in in it, of either side of a 1P1D cell, states an assumed
    `memory_readings` member."""
    path = Path(cell) / "run.json"
    if not path.exists():
        return
    run = read_json(path)
    # `_client_run` checks a `record` or `run` cell, and a deployment's sides.
    if "format_version" in run or len(sides(cell)) > 1:
        return
    if any(h.get("skip") for h in entries(run, "host")):
        raise ValueError(f"{cell} skips host segments; a what-if run is not graded")
    engines = Path(cell).glob(LP_FILE.format(f"{ENGINE.name}*"))
    memory = [read_json(p).get("memory") or {} for p in engines]
    why = _run_file_not_graded(run, run.get("step_roofline"))
    if assumed := sorted({m["assumed"] for m in memory if m.get("assumed")}):
        why.append(ASSUMED.format(assumed))
    if why:
        raise ValueError(f"{cell} is not graded: " + "; ".join(why))


def _read(cell, whole, simulated=False) -> dict:
    export = read_json(Path(cell) / EXPORT)
    out = {"end to end": _end_to_end(cell, export), "sides": {}}
    for side in sides(cell):
        steps, traces, _warmup = graded(side, cell, whole, simulated)
        out["sides"]["" if side == Path(cell) else f" {side.name}"] = {
            "counts": _counts(steps, export),
            "distributions": _distributions(steps),
            "requests": _requests(steps),
        }
    # A run graded whole states its arguments in run.json.
    client = {} if traces is None else read_json(Path(cell) / CLIENT_RUN)
    return out | {"traces": traces, "arguments": client.get("arguments", {})}


DISTANCE = {
    "counts": lambda a, b: abs(a - b),
    "distributions": lambda a, b: ks_2samp(a, b).statistic,
    "end to end": lambda a, b: abs(a / b - 1.0),
}


def _grade(family, real, simulated, d=None) -> dict:
    d = d or DISTANCE[family]
    spread = max(d(a, b) for a, b in permutations(real, 2))
    result = [d(simulated, r) for r in real]
    out = {"spread": spread, "result": result}
    if family != "distributions":
        out.update(real=real, simulated=simulated)
    if family == "counts" and max(result) == 0:
        verdict = "exact"
    elif family == "end to end" and spread > TARGET:
        verdict = "ungradeable"
    elif max(result) <= spread:
        verdict = "inside the real spread"
    elif family == "end to end" and max(result) <= TARGET:
        verdict = "within target"
    else:
        verdict = "outside"
    out["verdict"] = verdict
    return out


def grade(real_cells, simulated_cell) -> dict:
    """Every metric's grade: {family: {metric: grade}}, as the module says."""
    if len(real_cells) < 2:
        names = [str(c) for c in real_cells]
        raise ValueError(f"{names}: a real spread needs two or more real runs")
    cells = (*real_cells, simulated_cell)
    if bare := [str(c) for c in cells if not (Path(c) / EXPORT).is_file()]:
        raise ValueError(
            f"{bare} hold no {EXPORT}; a run still recording is not graded"
        )
    # A `cctraces_sim.sh` run, its run.json with no `format_version`, writes
    # its client run's export after aiperf's, once its server has left.
    held = {}
    for c in map(Path, cells):
        path = c / "run.json"
        if not path.is_file() or "format_version" not in read_json(path):
            held[str(c)] = (c / CLIENT_RUN).is_file()
    done = [c for c, h in held.items() if h]
    if done and (finishing := [c for c, h in held.items() if not h]):
        raise ValueError(
            f"{finishing} hold no {CLIENT_RUN} and {done} do; "
            "a cctraces_sim.sh run still finishing is not graded"
        )
    _refuse_by_run_file(simulated_cell)
    whole = graded_whole(real_cells)
    real = [_read(c, whole) for c in real_cells]
    simulated = _read(simulated_cell, whole, simulated=True)
    given = {
        str(c): r["traces"]
        for c, r in zip((*real_cells, simulated_cell), (*real, simulated))
    }
    if len({json.dumps(t) for t in given.values()}) > 1:
        every = set.intersection(*(set(t or ()) for t in given.values()))
        odd = {c: sorted(set(t or ()) - every) for c, t in given.items()}
        raise ValueError(
            f"the runs were given different traces; beyond those all were: {odd}"
        )
    args = {c: r["arguments"] for c, r in zip(given, (*real, simulated))}
    first, *rest = args.values()
    odd = {
        k: {c: a.get(k) for c, a in args.items()}
        for k in sorted(set().union(*args.values()))
        if any(a.get(k) != first.get(k) for a in rest)
    }
    if odd:
        raise ValueError(f"the runs' clients were given different arguments: {odd}")
    named = {c: sorted(r["sides"]) for c, r in zip(given, (*real, simulated))}
    if len({json.dumps(s) for s in named.values()}) > 1:
        raise ValueError(f"the runs' servers wrote different sides: {named}")

    def every(family, theirs, mine) -> dict:
        return {
            name: _grade(family, [t[name] for t in theirs], mine[name])
            for name in mine
            # A distribution no run samples, a decode side's cached fraction.
            if family != "distributions" or any(t[name] for t in (*theirs, mine))
        }

    # A deployment's schedule per side, `counts prefill` and up; its end to end once.
    report, one_run = {}, {}
    for at, mine in simulated["sides"].items():
        theirs = [r["sides"][at] for r in real]
        for family in ("counts", "distributions"):
            report[family + at] = every(
                family, [t[family] for t in theirs], mine[family]
            )
        counts = report["counts" + at]
        totals = {k: counts["prefill tokens"][k] for k in ("real", "simulated")}
        requests = [t["requests"] for t in theirs], mine["requests"]
        counts["prefill tokens"] = _grade("counts", *requests, _both) | totals
        once = _grade("counts", *requests, _one_run) | totals
        one_run["one run" + at] = {"prefill tokens": once | {"verdict": "not gated"}}
    end = [r["end to end"] for r in real], simulated["end to end"]
    report["end to end"] = every("end to end", *end)
    return report | one_run


def _text(report: dict) -> str:
    out = ["family | metric | spread | result | verdict"]
    for family, metrics in report.items():
        for name, g in metrics.items():
            result = " ".join(f"{r:.4g}" for r in g["result"])
            out.append(
                f"{family} | {name} | {g['spread']:.4g} | {result} | {g['verdict']}"
            )
    return "\n".join(out)


def priced_apart(cell) -> str | None:
    """How many steps of the simulated `cell`'s graded client run, or of the
    whole run, its backend extrapolated and a fallback below it priced, as that
    run's summary counts them; None for a cell with no summary."""
    for path in (Path(cell) / CLIENT_DIR.format(0), Path(cell)):
        if (path / SUMMARY_FILE).is_file():
            schedule = read_json(path / SUMMARY_FILE)["schedule"]
            n = [schedule.get(f"{k}_steps") for k in ("extrapolated", "fallback")]
            total = schedule["refusals"]["steps"]
            return f"of {total} steps priced: extrapolated {n[0]}, fallback {n[1]}"
    return None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m atom.compass.validate.runs",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("simulated", help="the simulated cell at its backend")
    parser.add_argument("real", nargs="+", help="two or more real runs of the cell")
    args = parser.parse_args(argv)
    print(_text(grade(args.real, args.simulated)))
    if apart := priced_apart(args.simulated):
        print(apart)


if __name__ == "__main__":
    try:
        main()
    except json.JSONDecodeError:  # it names no file, so it keeps its traceback
        raise
    except ValueError as refused:  # a refusal: its reason, exit 1, no traceback
        raise SystemExit(str(refused)) from refused
