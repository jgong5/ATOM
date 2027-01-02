# SPDX-License-Identifier: MIT
"""Each forward's device busy time per pass, reduced from a trace run's traces.

A trace run is `compass record --trace`: its server ran under ATOM's kineto
profiler on every TP rank, without Python stacks, from before the first
request to its stop, and each rank wrote ``OUT/trace/rank_<r>/`` one gzipped
chrome trace, or under pipeline stages ``OUT/trace/pp<k>_rank_<r>/``, stage
k's. Each stage is reduced on its own, against its own record: `reduce` writes
``OUT/steps/dp0.busy.jsonl`` beside stage 0's and ``pp<k>.dp0.busy.jsonl``
beside stage k's ``pp<k>.dp0.jsonl``: per line of the record, its ``step``
and ``b_target_ns``, and on an MTP record ``b_draft_ns``
and, for each drafter pass `PASSES` names that the line times, its busy time
under that pass's ``b_`` name. `step_labels` labels a prefill pass by them, and
under a `step_labels.Floor` by `floored`'s: each drafter part's busy time on
each rank less the terms of its kernels (`drafter`), at its largest rank.

The n-th ``ATOM::forward`` range on each rank is the record's n-th line, its
``tokens=`` the line's; the ranks and the record must agree on both. A
forward's kernels, memcpys and memsets are those whose launch call opens
between its ``ATOM::run_model`` start and its end, on a stream that runs
kernels. A stream that runs none is ATOM's copy stream: the host waits for its
copies to the host and no kernel does, so they are left out. The target's are
launched before the recorder's `TARGET_DONE` range opens, on a forward with
none before its first drafter pass, and outside every drafter pass range; the
rest are the draft's, and those launched inside a drafter pass's range that
pass's too. A stage's handoff, the receive of its input and the send of its
output, is the recorder's `PP_RECV` and `PP_SEND` ranges: a kernel launched
inside one joins no pass, and neither range ends one.

A pass's busy time is the union of its kernels' device intervals plus each gap
before one of them on the forward's device timeline: whole where that kernel's
launch call had returned when the gap opened, so the device idled on its own,
else capped at the rank's median such queued gap, since the device then waited
for the host's launch. That median leaves out each queued gap of `ROUNDING` or
less, one timestamp rounding step between two kernels that abut. No gap counts
the receive's device span, from its first kernel's start to its last one's
end: a kernel the host queued behind the receive waited there for the stage
before. A TP
collective's kernel on one rank includes its wait for the peers: the n-th
collective kernel (`COLLECTIVE`) of a forward, the target's or the drafter's,
counts on every rank from its latest rank's start, and as queued once its
latest rank's launch call returned. Each pass's busy time is its largest over
the stage's ranks.

A trace directory named neither ``rank_<r>`` nor ``pp<k>_rank_<r>``, a DP
run's, refuses: per-rank busy time under DP is not reduced. So does a trace
that lacks a forward's device rows: a forward with no kernel, or a launch call naming a
kernel whose device row the trace does not hold. kineto keeps at most
ROCTRACER_MAX_EVENTS rows a process, launch calls and device rows alike, and
drops every later row unmarked; on a TP4 trace run its default of 5,000,000
filled 149 s in on rank 0 and 156 s in on the others, and a run whose ranks
all fill at once agrees on every forward after it, each with no kernel and
no busy time (#3106).
"""

import gzip
import json
import re
import statistics
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from compass.cost.json_file import read_json, read_jsonl
from compass.engines.atom.parity import MARK, PP_RECV, PP_SEND, TARGET_DONE
from compass.pricing.step.step_labels import TRACE

RECORD = "steps/dp0.jsonl"
#: A trace directory: a TP rank's, or under pipeline stages a stage's TP rank's.
RANK = re.compile(r"(?:pp(\d+)_)?rank_\d+")
#: The recorder's ranges around a pipeline stage's handoff.
HANDOFF = (PP_RECV, PP_SEND)
GPU = ("kernel", "gpu_memcpy", "gpu_memset")
RUNTIME = ("cuda_runtime", "cuda_driver")
#: A kernel whose name matches is a TP collective: aiter's custom all-reduces,
#: its low-latency ones for small messages included, its all-gathers and
#: reduce-scatters, RCCL's kernels, and the mono runner's step-begin peer fence,
#: which holds each rank until every rank has launched it.
COLLECTIVE = re.compile(
    r"cross_device_reduce|allgather|all_gather|all_?reduce|allReduce|\bar_ll"
    r"|reduce_scatter|nccl|mono_step_begin"
)
#: The longest queued gap, in us, the cap's median leaves out: one timestamp
#: rounding step, which two kernels that abut read as their gap.
ROUNDING = 2e-3
#: The drafter passes a busy line times apart, by their record line field.
PASSES = ("d_propose_ns", "d_draft_kv_ns")
#: Each drafter part `drafter` times, by the busy line field of its label.
LABELS = {"draft": "b_draft_ns", "d_propose_ns": "b_propose_ns"}
LABELS["d_draft_kv_ns"] = "b_draft_kv_ns"
#: Characters read from a trace at a time.
CHUNK = 1 << 24
_SKIP = re.compile(r"[\s,]*")


def events(path):
    """A kineto trace's events, streamed: the trace is one JSON object whose
    ``traceEvents`` list holds them, too large to load whole."""
    decode = json.JSONDecoder().raw_decode
    with gzip.open(path, "rt") as f:
        buf = ""
        while (at := buf.find('"traceEvents"')) < 0:
            if not (chunk := f.read(CHUNK)):
                raise ValueError(f"{path} holds no traceEvents")
            buf += chunk
        buf, pos = buf[buf.index("[", at) + 1 :], 0
        while True:
            pos = _SKIP.match(buf, pos).end()
            if buf.startswith("]", pos):
                return
            try:
                event, pos = decode(buf, pos)
            except json.JSONDecodeError:
                if not (chunk := f.read(CHUNK)):
                    raise
                buf, pos = buf[pos:] + chunk, 0
                continue
            yield event


def forwards(path) -> list[dict]:
    """One rank's forwards: each its ``tokens``, its ``kernels``, each
    (start, end, launch return, pass, its drafter pass's line field or None,
    name, grid), in start order, the grid None for a copy, a memory set or a
    kernel replayed from a graph, and ``lost``, its launch calls that name a
    kernel whose device row the trace does not hold. A kernel launched in a
    handoff range has no pass and the range's name for its field."""
    ranges, runs, marks, launches, kernels, computes = [], [], [], {}, [], set()
    named, rows = [], set()
    for e in events(path):
        cat, ts = e.get("cat"), e.get("ts")
        if cat == "user_annotation":
            span = (ts, ts + e["dur"], e["name"])
            if e["name"].startswith("ATOM::forward"):
                ranges.append(span)
            elif e["name"] == "ATOM::run_model":
                runs.append(ts)
            elif e["name"].startswith(MARK):
                marks.append(span)
        elif cat in RUNTIME and "correlation" in e.get("args", {}):
            launches[e["args"]["correlation"]] = (ts, ts + e["dur"])
            if "kernel" in e["args"]:
                named.append((ts, e["args"]["correlation"]))
        elif cat in GPU:
            stream = e["args"].get("stream")
            rows.add(e["args"]["correlation"])
            grid = e["args"].get("grid")
            kernels.append(
                (ts, ts + e["dur"], e["args"]["correlation"], e["name"], stream, grid)
            )
            if cat == "kernel":
                computes.add(stream)
    ranges.sort()
    starts = [r[0] for r in ranges]
    out = []
    for f0, f1, name in ranges:
        mine = [m for m in marks if f0 <= m[0] <= f1]
        done = [m[0] for m in mine if m[2] == TARGET_DONE]
        handoff = [m for m in mine if m[2] in HANDOFF]
        drafts = [m for m in mine if m[2] != TARGET_DONE and m[2] not in HANDOFF]
        out.append(
            {
                "tokens": int(re.search(r"tokens=(\d+)", name).group(1)),
                "run": min((t for t in runs if f0 <= t <= f1), default=f0),
                "end": min(done or [m[0] for m in drafts] or [f1 + 1]),
                "drafts": drafts,
                "handoff": handoff,
                "kernels": [],
                "lost": 0,
            }
        )
    for start, stop, corr, name, stream, grid in kernels:
        if stream not in computes:
            continue
        launch, queued = launches.get(corr, (None, None))
        i = bisect_right(starts, launch) - 1 if launch is not None else -1
        if i < 0 or not out[i]["run"] <= launch <= ranges[i][1]:
            continue
        f = out[i]
        inside = [m[2] for m in f["drafts"] if m[0] <= launch <= m[1]]
        part = "target" if launch < f["end"] and not inside else "draft"
        key = next((m[len(MARK) :] for m in inside), None)
        if hand := [m[2] for m in f["handoff"] if m[0] <= launch <= m[1]]:
            part, key = None, hand[0]
        f["kernels"].append((launch, start, stop, queued, part, key, name, grid))
    for launch, corr in named:
        i = bisect_right(starts, launch) - 1
        if corr not in rows and i >= 0 and out[i]["run"] <= launch <= ranges[i][1]:
            out[i]["lost"] += 1
    for f in out:
        f["kernels"] = sorted(k[1:] for k in f["kernels"])
    return out


def _whole(dirs, ranks: list[list[dict]]) -> None:
    """Refuse a trace that lacks a forward's device rows, naming each such
    rank's first and its count."""
    gaps = []
    for d, fs in zip(dirs, ranks):
        bad = [i for i, f in enumerate(fs) if f["lost"] or not f["kernels"]]
        if bad:
            at = (fs[bad[0]]["run"] - fs[0]["run"]) / 1e6
            gaps.append(
                f"{d.name} from forward {bad[0]}, {at:.1f} s in ({len(bad)} of "
                f"{len(fs)})"
            )
    if gaps:
        raise ValueError(
            "a rank's trace lacks device rows of its forwards: "
            f"{'; '.join(gaps)}. kineto drops every row past "
            "ROCTRACER_MAX_EVENTS unmarked (#3106)"
        )


def _align(ranks: list[list[dict]]) -> None:
    """Start each forward's n-th collective kernel of a pass on every rank no
    earlier than its latest rank's start, queued at its latest launch return."""
    for fs in zip(*ranks):
        calls = [
            [
                j
                for j, k in enumerate(f["kernels"])
                if k[3] is not None and COLLECTIVE.search(k[5])
            ]
            for f in fs
        ]
        if len({len(c) for c in calls}) > 1:
            raise ValueError(
                f"the ranks' forward of {fs[0]['tokens']} tokens runs "
                f"{[len(c) for c in calls]} collective kernels"
            )
        for n in range(len(calls[0])):
            ks = [f["kernels"][c[n]] for f, c in zip(fs, calls)]
            last, queued = max(k[0] for k in ks), max(k[2] for k in ks)
            for f, c, k in zip(fs, calls, ks):
                f["kernels"][c[n]] = (min(max(k[0], last), k[1]), k[1], queued, *k[3:])
        for f in fs:
            f["kernels"].sort()


def _walk(kernels):
    """Per kernel of a pass in start order: its passes, the union it adds, and
    the gap before it, less its overlap with the receive's device span, with
    whether it was queued when the gap opened."""
    recv = [k[:2] for k in kernels if k[4] == PP_RECV]
    span = (min(a for a, _ in recv), max(b for _, b in recv)) if recv else None
    end = None
    for start, stop, queued, part, key, *_ in kernels:
        if part is None:
            continue
        gap = start - end if end is not None and start > end else 0.0
        if gap and span:
            gap -= max(min(start, span[1]) - max(end, span[0]), 0.0)
        was = end is not None and queued is not None and queued <= end
        add = stop - max(start, end) if end is not None else stop - start
        end = stop if end is None else max(end, stop)
        yield (part, key) if key else (part,), max(add, 0.0), gap, was


def busy(fs: list[dict]) -> list[dict]:
    """One rank's busy time per forward and pass, in ns."""
    queued = [g for f in fs for _, _, g, q in _walk(f["kernels"]) if q and g > ROUNDING]
    if not queued:
        raise ValueError(
            "no kernel was queued at a gap past one rounding step, so no gap "
            "measures the cap"
        )
    cap = statistics.median(queued)
    out = []
    for f in fs:
        got = {}
        for parts, add, gap, was in _walk(f["kernels"]):
            for p in parts:
                got[p] = got.get(p, 0.0) + add + (gap if was else min(gap, cap))
        out.append({p: round(us * 1e3) for p, us in got.items()})
    return out


def _stages(out) -> dict[int, list[Path]]:
    """The trace run in `out`'s trace directories by pipeline stage, in order:
    a one-stage run's ``rank_<r>`` stage 0's, else ``pp<k>_rank_<r>`` stage k's."""
    dirs = sorted((Path(out) / TRACE).iterdir())
    names = [RANK.fullmatch(d.name) for d in dirs]
    if not dirs or not all(names) or len({m[1] is None for m in names}) > 1:
        raise ValueError(
            f"{Path(out) / TRACE} holds {[d.name for d in dirs]}, not rank_<r> "
            "alone or pp<k>_rank_<r> alone: a trace run under DP is not reduced"
        )
    stages = defaultdict(list)
    for d, m in zip(dirs, names):
        stages[int(m[1] or 0)].append(d)
    return dict(sorted(stages.items()))


def _record(out, stage: int) -> Path:
    """Stage `stage`'s record in the run directory `out`."""
    path = Path(out) / RECORD
    return path.with_name(f"pp{stage}.{path.name}") if stage else path


def _stage(record) -> int:
    """The pipeline stage `record` is: k of ``pp<k>.dp<r>.jsonl``, else 0."""
    named = re.match(r"pp(\d+)\.", Path(record).name)
    return int(named[1]) if named else 0


def _ranks(out, stage: int = 0) -> tuple[list[dict], list[list[dict]]]:
    """The trace run in `out`'s `stage`: its record lines and each of its
    ranks' forwards, whole and with their collectives aligned."""
    out, stages = Path(out), _stages(out)
    if stage not in stages:
        raise ValueError(f"{out / TRACE} holds no trace of pipeline stage {stage}")
    dirs = stages[stage]
    ranks = []
    for d in dirs:
        traces = sorted(d.glob("*.pt.trace.json.gz"))
        if len(traces) != 1:
            raise ValueError(f"{d} holds {len(traces)} traces, not one")
        ranks.append(forwards(traces[0]))
    lines = read_jsonl(_record(out, stage))
    tokens = [sum(r[0] for r in s["rows"]) for s in lines]
    if any([f["tokens"] for f in fs] != tokens for fs in ranks):
        raise ValueError(
            f"the ranks' forwards ({[len(fs) for fs in ranks]}) are not the "
            f"record's {len(lines)} lines with their tokens"
        )
    _whole(dirs, ranks)
    _align(ranks)
    return lines, ranks


def reduce(out) -> Path:
    """Write the trace run in `out`'s busy lines beside each pipeline stage's
    record; return the first stage's path."""
    paths = [_reduce(out, stage) for stage in _stages(out)]
    return paths[0]


def _reduce(out, stage: int) -> Path:
    """Write the busy lines of the trace run in `out`'s `stage` beside its
    record; return their path."""
    lines, ranks = _ranks(out, stage)
    per_rank = [busy(fs) for fs in ranks]
    rows = []
    for i, s in enumerate(lines):
        got = {
            p: max(r[i].get(p, 0) for r in per_rank)
            for p in ("target", "draft", *PASSES)
        }
        row = {"step": s["step"], "b_target_ns": got["target"]}
        if "d_target_ns" in s:
            row["b_draft_ns"] = got["draft"]
        for key in PASSES:
            if key in s:
                row["b" + key[1:]] = got[key]
        rows.append(row)
    path = _record(out, stage).with_suffix(".busy.jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def drafter(out, stage: int = 0) -> list[list[tuple[dict, list]]]:
    """Per line of the trace run in `out`'s `stage`'s record, per rank: the
    busy ns of each drafter part `reduce` times on it, ``draft`` and each of `PASSES` the
    line times, and the draft's kernels, each (its pass's line field or None,
    name, grid, recorded ns), the grid None as `forwards` holds it; a line
    with no drafter has neither."""
    lines, ranks = _ranks(out, stage)
    per_rank = [busy(fs) for fs in ranks]
    got = []
    for i, s in enumerate(lines):
        parts = ["draft", *(p for p in PASSES if p in s)] if "d_target_ns" in s else []
        got.append(
            [
                (
                    {p: r[i].get(p, 0) for p in parts},
                    [
                        (k[4], k[5], k[6], (k[1] - k[0]) * 1e3)
                        for k in fs[i]["kernels"]
                        if parts and k[3] == "draft"
                    ],
                )
                for fs, r in zip(ranks, per_rank)
            ]
        )
    return got


def floored(record, floor) -> list[dict]:
    """Per line of the trace run's `record`, each drafter part's busy time
    less its kernels' known terms under `floor` (`step_labels.Floor.term`) on
    each rank, at its largest rank, by its busy line field; and under
    ``floor`` why a term is not known, per field. A kernel's shape is its
    pass's, as `capture.population_steps` places the step in the record's
    stage under the run's drafter: the draft-KV pass at the step's, the rest
    of the draft at its drafter's."""
    from compass.pricing.op.capture import population_steps

    run = Path(record).parent.parent
    if not (run / TRACE).is_dir():
        raise ValueError(
            f"{record} is a trace run's record whose run directory holds no "
            f"{TRACE}/, from which the profiler's floor reads each drafter kernel"
        )
    shapes, stage = defaultdict(list), _stage(record)
    engine = read_json(run / "run.json").get("host_key", {}).get("engine", {})
    drafts = (engine.get("speculative") or (None, 0))[1]
    held = population_steps([run], drafters=True, stage=stage, run_drafts=drafts)
    for shape, line in held:
        if shape.phase == "prefill" or not line["is_dummy_run"]:
            shapes[line["step"]].append(str(shape))
    rows = []
    for s, ranks in zip(read_jsonl(record), drafter(run, stage)):
        at, best, why = shapes[s["step"]], {}, defaultdict(set)
        for parts, kernels in ranks:
            got = dict(parts)
            for key, name, grid, ns in kernels:
                shape = at[0] if key == "d_draft_kv_ns" else at[-1]
                term = floor.term(name, grid, ns, shape)
                for part in [p for p in ("draft", key) if p in got]:
                    if isinstance(term, str):
                        why[LABELS[part]].add(term)
                    else:
                        got[part] -= term
            for part, ns in got.items():
                best[LABELS[part]] = max(best.get(LABELS[part], ns), ns)
        row = {f: round(ns) for f, ns in best.items()}
        rows.append(row | {"floor": {f: sorted(t) for f, t in why.items()}})
    return rows
