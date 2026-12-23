# SPDX-License-Identifier: MIT
"""Gate the host/device recurrence on a real record's measurements.

    python -m compass.tools.parity.recurrence RECORD_DIR

`HostDeviceRecurrence` charges each forward with `d_busy_ns` as its device
time, plus `d_gap_ns` on a decode, and its line's host segments: `E` from the previous exit to the entry,
`W_pre` to the launch less the staging gate's and MTP status waits, `W_launch` to the
recv wait (the sampler's launch included), and `W_post` from the recv wait to the exit
less the draft copy wait; a runner that does not defer its output stamps its read of its own tokens
(`t_read_ns`) as its recv wait, released at its own target end, and a record stamping none defers; with
`d_target_ns`, under MTP, the target runs to `forward_done_event`, with
`d_draft_kv_ns` on an output forward, the rest of `d_busy_ns` is draft; where
the device reached the `propose` pass before the host's draft copy wait
(`step_labels.host_paced_drafts`), that rest holds the device's wait for the
host, which starting the draft at the exit already counts, so the draft is
`d_propose_ns`, and a line without it is refused. `W_inputs` is the part of
`W_pre` after the MTP status wait, `L_mtp` is `step_labels.mtp_copy`'s time,
and a decode's `d_gap_ns` is the work queued ahead of its launch
(`check`). Each forward is called at the
exit predicted for the one before, so only the waits and device times move it.
A record that stamps its read of its own draft ids (`t_draft_read_ns`), its draft copy
wait, leaves each output forward no earlier than its device end; one stamping none keeps that read in `W_post`.
Such a forward's draft is that read: its host queued the draft before it, and `W_post`
holds the host's time up to it, the draft's preparation included.
A pipeline record is gated step by step, each stage charged with the predicted
times of the others (`pipeline`), its sends priced on a machine spec's PP
carriers when one is given:

    python -m compass.tools.parity.recurrence RECORD_DIR MACHINE_JSON ROW_BYTES

`ROW_BYTES` is one token's `hidden_states` in bytes, the hidden size times
the model's dtype size. The carriers price whole tensors with no all-gather,
so a record whose `.engine.json` states TP above 1 is refused there.

With a law file, as `step_linear_fit` writes it with host laws, each forward is
charged on priced inputs in place of measured ones (`priced`), and graded the
same way, the steps the law names warm on this record left out, and those
its host fit names as paying a first-use JIT compile, each with the forward
after it, reported apart:

    python -m compass.tools.parity.recurrence RECORD_DIR --law LAW

Per kind (decode, output prefill, middle chunk, and idle: after an idle engine,
`step_labels.busy_gaps`), p10 and p90 of charge over measured exit-to-exit
period, less one, in percent, lie within `STEP_BAND`, the run total within
`TOTAL_BAND`. Each percentile is a step's own value, the one on the outer side
where it would fall between two, so a kind of ten steps or fewer passes only
if every step is in the band.
A failing kind's steps outside the band are named with their residual, the
device work queued at their launch, and their recv release less the measured.
A sending stage names the steps where the flush it infers and the record's
`t_flush_ns` disagree.
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compass.cost.deployment import Deployment
from compass.cost.json_file import read_json
from compass.cost.records import ARRIVALS, read
from compass.cost.shape import sum_tokens
from compass.cost.spec import MachineSpec
from compass.engines.atom.features import stated
from compass.engines.atom.runner.overrides import (
    ADMISSION_IN_E,
    FORWARD_KINDS,
    MTP_COPY,
    HostDeviceRecurrence,
    forward_shape,
)
from compass.engines.atom.runner.pp_send import carrier_models, recv_done
from compass.pricing import CostRefused, build_backend
from compass.pricing.step import step_labels
from compass.pricing.step.accuracy import RecordedRoutes
from compass.pricing.step.launch import LONG_TOKENS, PATHS
from compass.pricing.step.step_linear_fit import WARM_FACTOR

STEP_BAND, TOTAL_BAND, SHOWN = 2, 0.5, 10  # bands in percent
KINDS = ("decode", "prefill", "middle", "idle")
#: A send's gloo parts: the size, and aiter's metadata of `hidden_states` and
#: `residual` pickled, 179 bytes at bf16 from 256 to 65535 tokens.
# ponytail: one length for every batch; it moves by a few bytes, about a
# nanosecond on gloo, so pickle aiter's metadata here only if that changes.
META = [("gloo", 8), ("gloo", 179)]
#: A later stage flushes its last send once `recv_metadata` has waited this
#: long (`_downstream_busy_loop`'s poll); the head flushes whenever it waits.
IDLE_FLUSH_S = 0.1


def _kind(step, busy: bool) -> str:
    """A step's kind; `busy`, whether the engine was busy in the gap before it."""
    # ponytail: a DP dummy counts as idle; split it out once a DP record is gated.
    if step.get("is_dummy_run") or not busy:
        return "idle"
    if not step["produces_output"]:
        return "middle"
    return "decode" if all(d for *_, d in step["rows"]) else "prefill"


def pipeline(stages: list[list[dict]], carriers=None, cap=None) -> list[dict]:
    """One DP rank's stages charged step by step, `check`'s report for each:
    each entry released as `step_labels.released` releases it, on the measured
    exits, and called at that release on the predicted ones: the head's at the
    last stage's exit of the forward whose ack it waits for, each
    downstream entry at the head's call. With `carriers`, ``(models,
    row_bytes)``, each send rides the carriers (`_charged`). The head keeps at
    most `cap` forwards in flight, the stage count where None
    (`step_labels.in_flight_cap`)."""
    if len({len(s) for s in stages}) > 1:
        raise ValueError(f"stages of {[len(s) for s in stages]} steps")
    pp, head = len(stages), stages[0]
    cap = pp if cap is None else cap
    out, held = [[] for _ in stages], [[] for _ in stages]
    runs = [
        _charged(s, (i, pp), out[i - 1] if i else None, held[i], carriers, nxt)
        for i, (s, nxt) in enumerate(zip(stages, [*out[1:], None]))
    ]

    def measured(k: int, m: int) -> int:
        return stages[k][m]["t_exit_ns"]

    def predicted(k: int, m: int) -> int:
        return out[k][m][3]

    for n in range(len(head)):
        (tokens, call), (due, called) = (
            step_labels.released(head, n, pp, cap, exits)
            for exits in (measured, predicted)
        )
        held[0].append(tokens is not None and (tokens, due))
        out[0].append(next(runs[0]))
        for i in range(1, pp):
            held[i].append(call is not None and (call, called))
            out[i].append(next(runs[i]))
    return [next(r) for r in runs]


def check(steps: list[dict]) -> dict:
    """One DP rank's steps charged on their measured inputs: the gate's report.

    Under MTP a decode's `d_gap_ns` is the device work its prepare queues
    ahead of its launch, its `compass_queued_s`: its device starts where the
    record measured it. An idle launch's gap also holds the device idle,
    which the prepare end covers, and the first command's dispatch."""
    *_, report = _charged(steps, None, None, None)
    return report


def _charged(steps, stage, upstream, held, carriers=None, downstream=None):
    """`check`, yielding each step's predicted send, device end, call, exit and
    received tensors' end before the report. On pipeline stage `stage = (rank, pp)`, the launch
    after `W_recv` waits for the stage before's predicted send in `upstream[n]` and the
    device for its end, in place of the measured `t_pp_recv_ns` and
    `d_recv_ns`. With `carriers`, ``(models, row_bytes)``, the send's
    `hidden_states` and `residual` ride the carriers, posted at the prepare
    end plus `W_recv`: the launch's rest waits for the metadata's arrival and the
    device for the tensors', which leave once the previous frame's are done
    and are taken once this stage's device work and its own send's hold are.
    A stage's device starts no earlier than that hold, the tensors' end of
    its send before last in `downstream`, or of its last if it waited idle
    to flush it: the head for its tokens, a later stage `IDLE_FLUSH_S`.
    The report's `flush` holds a sending stage's steps that flushed so and
    those stamped `t_flush_ns`, None on the last stage.
    Step `n` is called no earlier than `held[n] = (measured, predicted)`'s
    `predicted`, its `E` from `measured` if after the last exit; a step
    entered before `measured` is refused."""
    now, prev, rows, done = 0.0, None, [], -math.inf
    flush = None if downstream is None else ([], [])  # steps inferred, stamped
    origin = steps[0]["t_enter_ns"]
    mtp = any("d_target_ns" in s for s in steps)
    copy = step_labels.mtp_copy(steps) if mtp else {}
    waited = step_labels.host_paced_drafts(steps) if mtp else set()
    defer = not any("t_read_ns" in s for s in steps)
    rec = HostDeviceRecurrence({}, (), lambda: now, stage, mtp=mtp, defer=defer)
    rec.own_draft = any("t_draft_read_ns" in s for s in steps)
    kinds = [_kind(s, b) for s, b in zip(steps, step_labels.busy_gaps(steps))]
    for n, s in enumerate(steps):
        if "d_busy_ns" not in s:
            raise ValueError(f"step {s['step']} has no device window to charge")
        (g0, g1), (l0, l1) = s["t_gate_ns"], s["t_launch_ns"]
        r0, r1 = s.get("t_recv_ns", s.get("t_read_ns", (l1, l1)))
        m0, m1 = s.get("t_mtp_ns", (l0, l0))
        d0, d1 = s.get("t_draft_recv_ns", s.get("t_draft_read_ns", (0, 0)))
        p0, p1 = s.get("t_pp_recv_ns", (l0, l0))
        last = prev["t_exit_ns"] if prev else s["t_enter_ns"]
        e, called = s["t_enter_ns"] - last, now
        if held and held[n]:  # E runs from the release, called at its prediction
            if (e := s["t_enter_ns"] - max(last, held[n][0])) < 0:
                raise ValueError(
                    f"stage {stage[0]} step {s['step']} enters {-e * 1e-6:.3f} ms "
                    "before the release it waits for"
                )
            called = max(now, (held[n][1] - origin) * 1e-9)
        pre = l0 - s["t_enter_ns"] - (g1 - g0) - (m1 - m0)
        post = s["t_exit_ns"] - r1 - (d1 - d0)
        entry = max(called + e * 1e-9, rec.ends[0])
        # The last send settled: the one before the last, or the last if flushed.
        flushed = called - now > (IDLE_FLUSH_S if stage and stage[0] else 0)
        settled = n - 2 + flushed
        if flush is not None:
            flush[0].extend([s["step"]] * flushed)
            flush[1].extend([s["step"]] * ("t_flush_ns" in s))
        hold = -math.inf
        if downstream and settled >= 0:
            hold = (downstream[settled][4] - origin) * 1e-9
        sent = ready = -math.inf
        if upstream:  # the stage before's send holds the launch
            sent, ready = ((t - origin) * 1e-9 for t in upstream[n][:2])
            if carriers:
                models, width = carriers
                posted = entry + (pre + p0 - l0) * 1e-9  # prepare end, then W_recv
                sent = recv_done(models, sent, posted, META)[1]
                tensors = [("rccl", sum(r[0] for r in s["rows"]) * width)] * 2
                posted = max(sent, rec.ends[-1], hold)
                done, ready = recv_done(models, max(ready, done), posted, tensors)
        launch = r0 - l0 - (p1 - p0)
        law = {"E": e, "W_pre": pre - (l0 - m1), "W_launch": launch, "W_post": post}
        law |= {"W_inputs": l0 - m1, "W_recv": p0 - l0}
        law[MTP_COPY] = copy.get(s["step"], (0,))[0]
        law = {g: (v * 1e-9, 0, 0) for g, v in law.items()}
        rec.laws = {k: law for k in FORWARD_KINDS}
        queued = rec.ends[1] - max(entry + pre * 1e-9, sent)
        # Under MTP, the wait for the previous output's MTP status sits inside
        # W_pre: released where it starts or once that output's target ends
        # and its status copy is in.
        head = (m0 - s["t_enter_ns"] - (g1 - g0)) * 1e-9
        due = max(entry + head, rec.output_end + law[MTP_COPY][0])
        batch = SimpleNamespace(total_tokens_num=0, total_seqs_num=0)
        batch.compass_pp_host = (called, sent)
        batch.total_seqs_num_prefill = sum(not d for *_, d in s["rows"])
        batch.produces_output = lambda out=s["produces_output"]: out
        gap = 0 if batch.total_seqs_num_prefill else s.get("d_gap_ns", 0)
        batch.compass_queued_s, gap = (gap * 1e-9, 0) if mtp else (0.0, gap)
        if stage is not None:
            # A stage's host may trail its device, so the gap may be idle: it
            # follows the last forward's device end. The tensors' arrival holds it too.
            start = rec.ends[-1] + gap * 1e-9
            batch.compass_pp_release = max(ready, start, hold)
            gap = 0
        busy = s["d_busy_ns"]
        target = s.get("d_target_ns", busy)
        if "d_target_ns" in s and s["produces_output"]:
            target += s.get("d_draft_kv_ns", 0)  # it precedes forward_done_event
        own = gap + target - s.get("d_recv_ns", 0)  # the receive is a wait, not work
        draft = busy - target
        if "t_draft_read_ns" in s:  # the read, after its host queued it in W_post
            draft = d1 - d0
        elif s["step"] in waited:  # the rest holds the device's wait for the host
            if "d_propose_ns" not in s:
                raise ValueError(
                    f"step {s['step']}'s device reached its propose pass before "
                    "its host's draft copy wait, and it states no `d_propose_ns` "
                    "to tell the pass from the device's wait for the host"
                )
            draft = s["d_propose_ns"]
        charge = rec.charge(batch, own * 1e-9, draft * 1e-9)
        times = (now + charge - post * 1e-9, rec.ends[-1], called, now + charge, done)
        period = (s["t_exit_ns"] - last) * 1e-9
        r1_ms = None
        if "t_mtp_ns" in s:  # released before the launch
            r1_ms = (due - now - (m1 - last) * 1e-9) * 1e3
        elif "t_recv_ns" in s:
            r1_ms = (charge - (post + r1 - last) * 1e-9) * 1e3
        res, queued = (charge - period) * 1e3, max(queued, 0.0) * 1e3
        rows.append(
            (s["step"], kinds[n], 100 * (charge / period - 1), res, queued, r1_ms)
        )
        now, prev = now + charge, s
        yield [origin + round(t * 1e9) if t > -math.inf else t for t in times]
    yield _report(steps, rows, now, flush)


def _report(steps, rows, now, flush=None) -> dict:
    """The gate's report on `rows`, one per graded step, and the run's
    predicted span `now`."""
    kinds = {}
    for k in KINDS:
        if err := [r[2] for r in rows if r[1] == k]:
            r1 = [r[5] for r in rows if r[1] == k and r[5] is not None]
            p10 = np.percentile(err, 10, method="lower")
            p50, p90 = np.median(err), np.percentile(err, 90, method="higher")
            ok = bool(-STEP_BAND <= p10 and p90 <= STEP_BAND)
            kinds[k] = (len(err), p10, p50, p90, np.median(r1) if r1 else None, ok)
    span = (steps[-1]["t_exit_ns"] - steps[0]["t_enter_ns"]) * 1e-9
    total = 100 * (now / span - 1)
    return {
        "kinds": kinds,
        "total": total,
        "pass": abs(total) <= TOTAL_BAND and all(v[-1] for v in kinds.values()),
        "failures": [r for r in rows if not kinds[r[1]][-1] and abs(r[2]) > STEP_BAND],
        "flush": flush,
    }


def priced(steps: list[dict], samples, law: dict, warm=(), jit=()) -> dict:
    """`check`'s report with each forward priced in place of measured: its
    device time, target then draft, by `law`'s step linear law
    (`StepLinearBackend` on its `step_labels` sample's view, from `samples`),
    and its host segments by the law's host laws, `law["host"]["laws"]`, its
    `E` with what its admissions cost (`law["host"]["admit"]`), and its
    launch columns (`law["host"]["columns"]`) on the features its sample's view
    predicts under the host key's graph sets, and the constants its launch
    path takes where the host laws state `paths`, a launch in a kind their
    `step_labels.WAITS` names starting no earlier than the device end of the
    forward before it, and one whose MTP status wait the record stamps after
    its launch's start waiting for no status before it
    (`compass_status_deferred`),
    graded against the same measured period. After each forward the engine
    runs its `E_out` before the next call. An idle forward's `E`, the first's
    too, stays measured from the last pull or exit, admissions and all: it
    holds the wait for an arrival, which no law or column prices. Steps in `warm` are charged and not graded,
    as is a forward whose period ran more than `WARM_FACTOR` times its charge,
    a one-off first touch the laws do not price; so are steps the law
    refuses, charged 0 s of device time as a run charges them and counted per
    kind under the report's `refused`. Steps in `jit` paid a first-use JIT
    compile: each and the forward after it, whose period takes up the stall,
    are charged and not graded, and the report's `jit` holds their count and
    the measured time their charges leave out, in seconds."""
    routes = Deployment(features=RecordedRoutes(samples))
    backend = build_backend({"step_linear": law}, routes)
    hosts, views = law["host"]["laws"], {s.step: s.view for s in samples}
    mtp = any("d_target_ns" in s for s in steps)
    clock, exit_, out_s, prev, rows, refused = [0.0], 0.0, 0.0, None, [], {}
    apart, uncharged = {*jit, *(n + 1 for n in jit)}, 0.0
    admit = law["host"].get("admit", ADMISSION_IN_E)
    columns = law["host"].get("columns") or {}
    launch = stated(law["host"].get("key"), law["host"].get(LONG_TOKENS))
    defer = not any("t_read_ns" in s for s in steps)
    rec = HostDeviceRecurrence(
        {},
        (),
        lambda: clock[0],
        mtp=mtp,
        admit=admit,
        columns=columns,
        launch=launch,
        defer=defer,
        paths=law["host"].get(PATHS),
        waits=law["host"].get(step_labels.WAITS, ()),
    )
    rec.own_draft = any("t_draft_read_ns" in s for s in steps)
    kinds = [_kind(s, b) for s, b in zip(steps, step_labels.busy_gaps(steps))]
    admits = step_labels.admissions(steps)
    # A law with the save column (`step_labels.SAVE_POLL_ENV`) prices it from
    # the steps' own saves.
    saving = any(
        step_labels.SAVE_POLL_COLUMN in c for v in columns.values() for c in v.values()
    )
    save_q = step_labels.save_poll_q(steps) if saving else [0.0] * len(steps)
    for s, kind, admitted, sq in zip(steps, kinds, admits, save_q):
        if (view := views.get(s["step"])) is None:
            raise ValueError(f"step {s['step']} has no labelled sample to price")
        rec.laws, rec.columns = hosts, columns
        last = prev["t_exit_ns"] if prev else s["t_enter_ns"]
        if kind == "idle":
            pull = prev.get("t_pull_ns", last) if prev else last
            e = [(s["t_enter_ns"] - pull) * 1e-9, 0, 0]
            rec.laws = {k: {**v, "E": e} for k, v in hosts.items()}
            rec.columns = {
                k: {g: c for g, c in v.items() if g != "E"}
                for k, v in rec.columns.items()
            }
        batch = SimpleNamespace(
            total_tokens_num=sum_tokens(view.requests),
            total_seqs_num=len(view.requests),
            total_seqs_num_prefill=len(view.prefill),
            produces_output=lambda out=s["produces_output"]: out,
            compass_admitted=None if kind == "idle" else admitted,
            # One rank's record: its own parks (`step_labels.parked_tokens`),
            # where a run takes its group's largest.
            compass_parked=step_labels.parked_tokens(s),
            compass_launch=(
                {**rec.predicted(view), step_labels.SAVE_POLL_COLUMN: sq}
                if saving
                else rec.predicted(view)
            ),
            compass_path=rec.path(view),
            # ATOM took its MTP status after its launch: its wait began after
            # the launch's start, as its `L_mtp` label reads it (`step_labels`)
            compass_status_deferred=s.get("t_mtp_ns", (-math.inf,))[0]
            > s["t_launch_ns"][0],
        )
        clock[0] = exit_ + out_s
        shape = forward_shape(batch)
        prepared = rec.prepare_end(
            clock[0],
            *shape,
            rec.admit_s(batch),
            batch.compass_launch,
            batch.compass_path,
            batch.compass_status_deferred,
        )
        queued = rec.ends[1] - prepared[0]
        graded = s["step"] not in {*warm, *apart}
        try:
            cost = backend.price(view)
            device = cost.target_seconds, cost.draft_seconds
        except CostRefused:  # a run charges it 0 s of device time
            device, graded = (0.0, 0.0), False
            refused[kind] = refused.get(kind, 0) + 1
        charge = out_s + rec.charge(batch, *device)
        period = (s["t_exit_ns"] - last) * 1e-9
        if s["step"] in apart:
            uncharged += period - charge
        if graded and period <= WARM_FACTOR * charge:
            res, queued = (charge - period) * 1e3, max(queued, 0.0) * 1e3
            rows.append(
                (s["step"], kind, 100 * (charge / period - 1), res, queued, None)
            )
        exit_, out_s, prev = exit_ + charge, rec.out_s or 0.0, s
    n = sum(s["step"] in jit for s in steps)
    return _report(steps, rows, exit_) | {"refused": refused, "jit": (n, uncharged)}


def jit_steps(law: dict, run: str) -> set[int]:
    """The steps `law`'s host fit names as paying a first-use JIT compile on
    `run`, a run it was fitted on; none on another."""
    return set(law.get("host_fit", {}).get("jit_steps", {}).get(run, ()))


def warm_steps(law: dict, run: str) -> set[int]:
    """The steps `law` and its draft law name warm on `run`, a run they were
    fitted on (`step_linear_fit`); none on another."""
    return {
        n
        for fitted in (law, law.get("draft", {}))
        if run in fitted.get("runs", ())
        for n in fitted["warm_steps"][fitted["runs"].index(run)]
    }


def main(record: str, machine=None, row_bytes=None, law=None) -> int:
    """Print the gate per DP rank and pipeline stage of `record`, each
    pipeline's head keeping the forwards in flight its engine file states
    (`step_labels.in_flight_cap`), or with the law file `law` its `priced`
    grade per DP rank; 1 if any fails."""
    carriers = None
    if machine:
        spec = MachineSpec.from_mapping(json.loads(Path(machine).read_text()))
        carriers = carrier_models(spec), int(row_bytes)
    ok, stages = True, [read(record)]
    while more := read(record, len(stages)):
        stages.append(more)
    pp, runs = len(stages), []
    engines = [json.loads(p.read_text()) for p in Path(record).glob("*.engine.json")]
    tp = max((e["tensor_parallel_size"] for e in engines), default=1)
    # ponytail: ATOM_PP_SEND_ALLGATHER=0 is refused too, since the record does
    # not state it; price shards and gathers as `StageSends.receive` once one is gated.
    if carriers and pp > 1 and tp > 1:
        raise ValueError(
            f"{record} ran at TP {tp}: each stage sends shards its receiver "
            "all-gathers, and the gate prices whole tensors with no all-gather"
        )
    if law is not None and (pp > 1 or (Path(record) / ARRIVALS).exists()):
        raise ValueError(
            f"{record} is a pipeline's or renumbers its steps from the first "
            "send; a law grades one stage's steps as the record numbers them"
        )
    paths = [Path(record) / f"dp{rank}.jsonl" for rank in stages[0]]
    run = ", ".join(map(step_labels.digest, paths)) if law else None
    law = law and read_json(law)
    for path, (rank, steps) in zip(paths, stages[0].items()):
        if law:
            samples = step_labels.label(path)[0]
            warm, jit = warm_steps(law, run), jit_steps(law, run)
            reports = [priced(steps, samples, law, warm, jit)]
        elif pp > 1:
            cap = step_labels.in_flight_cap(path, pp)
            reports = pipeline([d[rank] for d in stages], carriers, cap)
        else:
            reports = [check(steps)]
        runs += [(i, rank, report) for i, report in enumerate(reports)]
    for i, rank, report in runs:
        ok &= report["pass"]
        name = f"dp{rank} pp{i}" if pp > 1 else f"dp{rank}"
        print(f"{name} kind      n      p10      p50      p90  recv p50 ms  gate")
        for k, (n, p10, p50, p90, r1, good) in report["kinds"].items():
            r1 = "-" if r1 is None else f"{r1:.3f}"
            gate = "pass" if good else "FAIL"
            print(
                f"    {k:8} {n:6} {p10:+.2f}% {p50:+.2f}% {p90:+.2f}% {r1:>9}  {gate}"
            )
        gate = "pass" if abs(report["total"]) <= TOTAL_BAND else "FAIL"
        print(f"    total {report['total']:+.3f}% {gate}")
        for k, n in report.get("refused", {}).items():
            print(f"    {k}: {n} steps the law refuses, charged 0 s of device time")
        if "jit" in report:
            n, s = report["jit"]
            print(
                f"    jit: {n} forwards and the one after each not graded, {s:.3f} s uncharged"
            )
        if report["flush"] is not None and not report["flush"][1]:
            print("    flush: the record stamps no flush")
        elif report["flush"] is not None:
            inferred, stamped = map(set, report["flush"])
            off = sorted(inferred ^ stamped)
            print(
                f"    flush: {len(off)} steps disagree, {len(inferred)} inferred, "
                f"{len(stamped)} stamped"
            )
            for step in off[:SHOWN]:
                side = "inferred" if step in inferred else "stamped"
                print(f"      step {step}: {side} only")
        bad = sorted(report["failures"], key=lambda r: -abs(r[2]))
        for k in KINDS:
            if mine := [r for r in bad if r[1] == k]:
                print(f"    {k}: {len(mine)} steps outside the band, worst first")
            for step, _, err, res, queued, r1 in mine[:SHOWN]:
                r1 = "-" if r1 is None else f"{r1:+.3f}"
                print(
                    f"      step {step}: {err:+.2f}%, residual {res:+.3f} ms, "
                    f"queued {queued:.3f} ms, recv {r1} ms"
                )
    return 0 if ok else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[1] == "--law":
        sys.exit(main(args[0], law=args[2]))
    sys.exit(main(*args) if len(args) in (1, 3) else __doc__)
