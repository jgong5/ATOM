# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What limits a simulated prefill-decode run, and what each neighbouring xPyD
could gain at most, read from that one run:
`python -m compass.tools.report.bottleneck OUT [--slo KEY=VALUE ...]
[--against REAL] [--json]`

OUT is a deployment's directory as `deploy.sh` leaves it once its client's
export and its `request_split.json` (`report.split`) are written. Nothing in it
changes. Four parts are printed, or, with ``--json``, one document:

- ``turn``: the run is a closed loop of C sessions, so C over its request rate
  is a session's mean seconds a request, its turn. `PARTS` are its parts, in the
  order a request meets them: means over the profiling phase's requests, which
  sum to the turn. ``thinking`` is what they leave of it: the time a session held
  no request, or less where a session holds several at once. A request's
  hand-over, from its prefill's last return to its first decode
  forward, holds three: the decode engines' own histograms give the KV transfer
  and the wait to be admitted there, and the rest is the way between the two
  engines: the prefill's reply, the router and the decode side's frontend.
- ``cards``: the share of the measured window each engine's device ran, a
  prefill's by pipeline stage, and the 90th percentile of that share over
  `WINDOW_S` windows, which a load that comes in bursts raises. A decode side is
  busy whenever a request decodes, so its share alone says nothing. The window is
  the client's, from its first request's send to its last one's end.
- ``limits``: the parts but thinking, longest first, each with what acts on it,
  the what-if switch that tests it where there is one, and the throughput the
  run would gain at most were it 0. The prefill's queue holds two waits: for its
  cards, and for KV a request loads from the store or the host tier. The mean
  wait of the requests that load any stands beside that of the others, if any.
- ``neighbours``: one prefill instance, decode instance or stage of a pipelined
  prefill more or fewer (`_neighbours`), each with the most its throughput per
  GPU could gain, and a verdict: ``ruled out`` where the neighbour at its best
  still misses a bound of ``--slo`` this run misses, by over `NEAR_PERCENT`, `at_best`
  then its value, or, for a run that misses none, where even the most is a loss;
  ``simulate next``; or ``not decided``, for a neighbour with fewer cards whose load
  would come close to filling them, or whose other side would have less to do by an
  amount this run does not bound. The bound holds this run's prefix hits, its lengths
  and the waits the change does not act on. A neighbour's own differ a little, so its
  simulation can pass the bound by as little. It is no prediction, and no verdict
  recommends a deployment. Whether a neighbour fits its cards' memory is not read
  here: `compass advice` checks that before it simulates one.

``--slo`` takes the space file's bounds (`SLO`), a bound the run holds no value
of missed, as `compass advice` reads it. A run that misses none, or is given
none, is compared by throughput per GPU alone.

Under early handoff a decode side takes a request in while its prefill still
runs, so its histograms hold more than the hand-over: that is then printed whole.

``--against`` adds ``against``: the turn beside that of REAL, a real run of the
same deployment and load, each part's mean, median and 90th percentile, so what
the simulation misses is placed in one part before its cause is looked for. The
parts are those both runs' splits give (`SHARED`), a hand-over whole, and the
differences of their means sum to the turns'. The cards' shares are not set side
by side: a real step record times a forward's device from its launch to its end,
its idle waits for the host and for other ranks included, and a cost line its
work alone. Settings the two runs' engine records state apart are listed: any may
be the cause. A pair is refused, naming what differs, whose client's arguments,
workload or cards by instance are not the same, and one whose simulated run is a
what-if.

It is refused, saying why: one server's run, a real run, a run whose client was
given no concurrency, one whose split is missing or refused, or whose split's
requests are fewer or last other than the client's export says by more than
`SUMS`, one with no cost lines, and one whose sessions hold more than one request
at a time on average, which no turn is a sum over.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from statistics import fmean

from compass.core.carriers import EPOCH_NS
from compass.cost.json_file import read_json
from compass.cost.records import (
    CLIENT_RUN,
    EXPORT,
    FILE,
    SIDES,
    STEPS,
    TRANSFERS,
    _side,
)
from compass.engines.atom.run import what_if, what_if_refusal
from compass.tools.report.curves import (
    CONCURRENCY,
    ENGINE_RECORD,
    gpus,
    percentile,
)

#: A turn's parts: each with what acts on it and the switch that tests it.
PARTS = {
    "thinking": ("the workload", None),
    "prefill queue": (
        "prefill cards, or loading stored KV",
        "--device-time-factor prefill=F",
    ),
    "prefill": ("the prefill's device time", "--device-time-factor prefill=F"),
    "way to decode": ("the router and the frontends: no card", None),
    "decode admission": (
        "the decode side's KV memory and --max-num-seqs",
        "--kv-blocks-factor decode=F",
    ),
    "KV transfer": ("the KV link and its senders", None),
    "first token out": ("the decode side's step", "--device-time-factor decode=F"),
    "decode": ("decode cards", "--device-time-factor decode=F"),
}
#: The parts a real run's split gives too, each of one request.
SHARED = {
    "prefill queue": lambda r: r["queue_s"],
    "prefill": lambda r: r["prefill_s"],
    "hand-over": lambda r: r["kv_transfer_s"],
    "first token out": lambda r: r["ttft_s"]
    - (r["queue_s"] + r["prefill_s"] + r["kv_transfer_s"]),
    "decode": lambda r: r["e2el_s"] - r["ttft_s"],
}
#: The workload `client.sh` sent, by its dataset's and its traces' digests.
WORKLOAD = "artifacts/workload.json"
#: The space file's SLO bounds, each of the 90th percentile of a request field in
#: seconds: that field, and what turns the bound into seconds, and seconds into it.
SLO = {
    "max_ttft_p90_s": ("ttft_s", float),
    "min_interactivity_p90": ("native_itl_s", lambda v: 1 / v),
}
#: The window of the busy share's 90th percentile, in seconds.
WINDOW_S = 10.0
#: How far the split's requests, by count or mean latency, may be from the export's.
SUMS = 0.01
#: How far past a bound of ``--slo``, in percent, a neighbour's value at best rules it
#: out: its own hits and lengths move it a little.
NEAR_PERCENT = 2
#: The busy share, at this run's batches, above which a side that would lose cards is
#: not decided: fewer cards batch more, so its own share is less.
CLOSE = 0.8
_COST = re.compile(
    rb'"t_s": ([-0-9.e]+).*?"device_s": ([-0-9.e]+), "draft_s": ([-0-9.e]+)'
)
_RECORD = re.compile(r"((?:pp\d+\.)?dp\d+)\.jsonl")
_SAMPLE = re.compile(
    r"^atom:(pd_kv_transfer_seconds|request_queue_time_seconds)_(sum|count)"
    r"(?:\{[^}]*\})? (\S+) (\S+)$"
)


def _busy(path: Path) -> list[tuple[float, float]]:
    """Each forward's entry and device seconds, from the cost lines at `path`."""
    with open(path, "rb") as lines:
        hits = (_COST.search(line) for line in lines)
        return [(float(h[1]), float(h[2]) + float(h[3])) for h in hits if h]


def _cards(run: Path, start: float, end: float) -> dict:
    """Each engine's busy share from `start` to `end`, by side and
    `<instance>/<record>`."""
    held = {}
    for side in SIDES:
        for instance in _side(run, side):
            for path in sorted((instance / STEPS).glob("*.cost.jsonl")):
                name = f"{instance.name}/{path.name.removesuffix('.cost.jsonl')}"
                held[side, name] = _busy(path)
    if not all(any(s == side and v for (s, _), v in held.items()) for side in SIDES):
        raise ValueError("a side holds no cost lines, so its cards are unknown")
    count, out = max(1, int((end - start) // WINDOW_S)), {side: {} for side in SIDES}
    for (side, name), steps in held.items():
        steps = [(t, s) for t, s in steps if start < t <= end]
        windows = [0.0] * count
        for t, s in steps:
            k = int((end - t) // WINDOW_S)  # counted back from the end
            if k < count:
                windows[k] += s / WINDOW_S
        share = sum(s for _, s in steps) / (end - start)
        out[side][name] = {"share": share, "p90": percentile(windows, 90)}
    return out


def _decode_waits(run: Path, start: float, end: float) -> dict:
    """The decode engines' mean seconds a request from `start` to `end`: in their
    queue, its KV transfer included, and in that transfer; empty where they
    wrote no such series."""
    sums = {}
    for path in run.glob("metrics-engine-D*.om.gz"):
        first, last = {}, {}
        with gzip.open(path, "rt") as lines:
            for line in lines:
                if hit := _SAMPLE.match(line):
                    key, value, at = (hit[1], hit[2]), float(hit[3]), float(hit[4])
                    if at <= end:
                        last[key] = value
                    if at <= start:
                        first[key] = value
        for key, value in last.items():
            sums[key] = sums.get(key, 0.0) + value - first.get(key, 0.0)
    names = ("request_queue_time_seconds", "pd_kv_transfer_seconds")
    if not all(sums.get((n, "count")) for n in names):
        return {}
    return {n: sums[n, "sum"] / sums[n, "count"] for n in names}


def _turn(requests: list[dict], turn: float, waits: dict) -> dict:
    """`PARTS`' seconds: `requests`' means and, of the hand-over, `waits`'."""
    mean = {
        k: fmean(r[k] for r in requests)
        for k in ("queue_s", "prefill_s", "kv_transfer_s", "ttft_s", "e2el_s")
    }
    over = mean["kv_transfer_s"]
    transfer = min(waits.get("pd_kv_transfer_seconds", 0.0), over)
    queued = min(waits.get("request_queue_time_seconds", 0.0), over)
    admitted = max(queued - transfer, 0.0)
    known = mean["queue_s"] + mean["prefill_s"] + over
    seconds = (
        turn - mean["e2el_s"],
        mean["queue_s"],
        mean["prefill_s"],
        over - transfer - admitted,
        admitted,
        transfer,
        mean["ttft_s"] - known,
        mean["e2el_s"] - mean["ttft_s"],
    )
    return dict(zip(PARTS, seconds))


def _loading(requests: list[dict]) -> dict | None:
    """The requests that load stored KV before their prefill: how many, and their
    mean wait for it beside the others', None where every one loads; None for none."""
    loads = [r["queue_s"] for r in requests if r.get("lmcache_load_tokens")]
    others = [r["queue_s"] for r in requests if not r.get("lmcache_load_tokens")]
    if not loads:
        return None
    rest = fmean(others) if others else None
    return {"requests": len(loads), "seconds": fmean(loads), "others": rest}


def _missed(requests: list[dict], slo: dict) -> dict:
    """Each bound of `slo` the run misses, with its value, None for none."""
    out = {}
    for key, bound in slo.items():
        field, unit = SLO[key]
        value = percentile([r[field] for r in requests if r.get(field)], 90)
        if value is None or value > unit(bound):
            out[key] = value and unit(value)
    return out


def _spared(values: list[float], seconds: float) -> float:
    """The least the 90th percentile of `values` can be once `seconds` in all are
    taken off them, whichever of them they come off."""
    held = sorted(values)[: int(0.9 * (len(values) - 1)) + 1]
    total = 0.0
    for n, v in enumerate(reversed(held), 1):
        total += v
        level = (total - seconds) / n  # the `n` highest, brought down to one level
        if n == len(held) or level >= held[-n - 1]:
            return level


def _neighbours(run: Path, requests, turn, cards, missed, slo) -> list[dict]:
    """Each neighbour's bound and verdict.

    One more of a side at best leaves none of what waits on it: a prefill stage's
    queue and forwards, a prefill instance's way to decode and KV transfer too; a
    decode instance's whole hand-over, and its decoding shorter by its share of
    the batch. One fewer at best leaves that side as it is and the other with no
    wait, on the same turn: fewer cards on one side also slow what reaches the
    other. The hand-over's parts are known as means, not by request, so what a change
    takes off some of them comes off the requests that lower the TTFT most."""
    prefills, decodes = _side(run, "prefill"), _side(run, "decode")
    x, y = len(prefills), len(decodes)
    stages = 1 + len(list((prefills[0] / STEPS).glob("pp*.dp0.cost.jsonl")))
    whole = gpus(run)
    p, d = gpus(prefills[0]), gpus(decodes[0])
    load = fmean(c["share"] for c in cards["prefill"].values())
    s = sum(turn.values())
    p_work = turn["prefill queue"] + turn["prefill"]
    sent = turn["way to decode"] + turn["KV transfer"]
    over = sent + turn["decode admission"]
    shorter = y / (y + 1)

    def ttft(left) -> float:
        return percentile([left(r) for r in requests], 90)

    def early(r) -> float:
        return r["queue_s"] + r["prefill_s"]

    def token_out(r) -> float:
        return r["ttft_s"] - early(r) - r["kv_transfer_s"]

    waiting = [r["kv_transfer_s"] + token_out(r) for r in requests]
    itl = percentile([r["native_itl_s"] for r in requests if r.get("native_itl_s")], 90)

    def moved(what, extra, best, first, token, note=None) -> dict:
        """`best`, the shortest turn; `first` and `token`, the least TTFT and ITL
        p90, in seconds, None where nothing here bounds it."""
        gain = s / best * whole / (whole + extra) - 1
        least = {"max_ttft_p90_s": first, "min_interactivity_p90": token}
        at_best = {k: least[k] and SLO[k][1](least[k]) for k in missed}
        unmet = {
            k: at_best[k]
            for k in missed
            if least[k] is not None
            and least[k] > SLO[k][1](slo[k]) * (1 + NEAR_PERCENT / 100)
        }
        if unmet:
            named = ", ".join(f"{k}, {v:.3g} at best" for k, v in unmet.items())
            verdict, why = "ruled out", f"cannot meet {named}"
        elif not missed and gain < 0:
            verdict, why = "ruled out", "at best less throughput per GPU"
        elif note:
            verdict, why = "not decided", note
        elif missed:
            verdict, why = "simulate next", f"could meet {', '.join(missed)}"
        else:
            verdict, why = "simulate next", "at best more throughput per GPU"
        return {
            "change": what,
            "gpus": whole + extra,
            "gain_at_most": gain,
            "at_best": at_best,
            "verdict": verdict,
            "why": why,
        }

    def fewer(what, extra, ratio) -> dict:
        then, note = load * ratio, None
        if missed:
            note = "the decode side would have less to do, by how much is not bounded"
        elif then > CLOSE:
            note = f"batched as here, its prefill would be {then:.0%} busy"
        return moved(what, extra, s, ttft(early), None, note)

    out = [
        moved(
            "one prefill instance more",
            p,
            s - p_work - sent,
            max(ttft(token_out), _spared(waiting, sent * len(requests))),
            itl,
        )
    ]
    if stages > 1:
        out.append(
            moved(
                "one prefill stage more",
                x * p // stages,
                s - p_work,
                ttft(lambda r: r["kv_transfer_s"] + token_out(r)),
                itl,
            )
        )
        out.append(
            fewer("one prefill stage fewer", -x * p // stages, stages / (stages - 1))
        )
    if x > 1:
        out.append(fewer("one prefill instance fewer", -p, x / (x - 1)))
    out.append(
        moved(
            "one decode instance more",
            d,
            s - over - (turn["decode"] + turn["first token out"]) * (1 - shorter),
            ttft(lambda r: early(r) + token_out(r) * shorter),
            itl and itl * shorter,
        )
    )
    if y > 1:
        out.append(
            moved(
                "one decode instance fewer",
                -d,
                s,
                ttft(lambda r: r["kv_transfer_s"] + token_out(r)),
                itl,
                "its decoding would be longer, by how much is not bounded",
            )
        )
    return out


def _load(run: Path) -> tuple[list[dict], dict]:
    """The requests of `run`'s profiling phase, as its split holds them, and of
    its load the sessions, the measured ``span``, the ``turn``, in seconds, and
    the ``count`` of requests its client measured."""
    if not (run / FILE).exists():
        raise ValueError(f"it holds no {FILE}: `report.split` writes it as a run ends")
    split = read_json(run / FILE)
    if "refused" in split:
        raise ValueError(f"its {FILE} is refused: {split['refused']}")
    requests = [r for r in split["requests"] if r.get("phase") == "profiling"]
    if not requests:
        raise ValueError(f"its {FILE} splits no request of the profiling phase")
    sessions = read_json(run / CLIENT_RUN)["arguments"].get(CONCURRENCY)
    if not sessions:
        raise ValueError("its client was given no concurrency: it is no closed loop")
    export = read_json(run / EXPORT)
    span, count, latency = (
        export[k]["avg"]
        for k in ("benchmark_duration", "request_count", "request_latency")
    )
    if len(requests) < (1 - SUMS) * count:
        raise ValueError(f"its {FILE} splits {len(requests)} of {count:.0f} requests")
    lasted, latency = fmean(r["e2el_s"] for r in requests), latency * 1e-3
    if abs(lasted - latency) > SUMS * latency:
        raise ValueError(
            f"its {FILE}'s requests last {lasted:.3f} s on average and its export "
            f"says {latency:.3f} s"
        )
    turn = sessions * span / count
    if lasted > turn:
        raise ValueError(
            f"its sessions each hold {lasted / turn:.2f} requests at a time on "
            "average, so a turn is no sum of one request's parts"
        )
    return requests, {"sessions": sessions, "span": span, "turn": turn, "count": count}


def read(run, slo: dict | None = None) -> dict:
    """`run`'s report, as the module says."""
    run, slo = Path(run), slo or {}
    if not (_side(run, "prefill") and _side(run, "decode")):
        raise ValueError("it holds no prefill/ and decode/: this reads a deployment")
    ran = read_json(run / "run.json")
    if "run_file" not in ran:
        raise ValueError("it is a real run: give it to --against")
    requests, load = _load(run)
    end = max((int(r["start_ns"]) - EPOCH_NS) * 1e-9 + r["e2el_s"] for r in requests)
    start = end - load["span"]
    cards = _cards(run, start, end)
    waits, why = _decode_waits(run, start, end), None
    if any((p / STEPS / TRANSFERS).exists() for p in _side(run, "prefill")):
        waits, why = {}, "under early handoff the decode engines' waits hold more"
    elif not waits:
        why = "the decode engines wrote no waits"
    turn = _turn(requests, load["turn"], waits)
    missed = _missed(requests, slo)
    limits = [
        {
            "part": part,
            "seconds": seconds,
            "acts": PARTS[part][0],
            "switch": PARTS[part][1],
            "gain_at_most": load["turn"] / (load["turn"] - seconds) - 1,
        }
        for part, seconds in sorted(turn.items(), key=lambda kv: -kv[1])
        if part != "thinking"
    ]
    return {
        "what_if": what_if(ran["run_file"]),
        "sessions": load["sessions"],
        "requests": len(requests),
        "measured_requests": round(load["count"]),
        "extrapolated": _extrapolated(run),
        "handover_whole": why,
        "slo": slo,
        "missed": missed,
        "turn": turn,
        "cards": cards,
        "limits": limits,
        "loading": _loading(requests),
        "neighbours": _neighbours(run, requests, turn, cards, missed, slo),
    }


def _layout(run: Path) -> dict[str, str]:
    """How each of `run`'s instances is spread over its cards."""
    out = {}
    for instance in (i for side in SIDES for i in _side(run, side)):
        engine = read_json(instance / ENGINE_RECORD)
        spread = [f"{k} {engine[k]}" for k in sorted(engine) if k.endswith("l_size")]
        names = (_RECORD.fullmatch(p.name) for p in (instance / STEPS).glob("*.jsonl"))
        ranks = sorted(name[1] for name in names if name)
        out[instance.name] = ", ".join([*spread, *ranks])
    return out


def _apart(run: Path, real: Path) -> list[str]:
    """What the two runs differ in that a comparison needs them to share."""
    named = []
    there, here = (
        read_json(r / CLIENT_RUN)["arguments"] | _layout(r) for r in (real, run)
    )
    for k in {**there, **here}:
        if there.get(k) != here.get(k):
            named.append(f"{k} is {there.get(k)!r} there and {here.get(k)!r} here")
    sent = [read_json(p) if (p := r / WORKLOAD).exists() else {} for r in (real, run)]
    if sent[0] != sent[1]:
        named.append(f"the workload, by {WORKLOAD}")
    return named


def _parts(run: Path) -> tuple[dict, dict]:
    """`run`'s turn, its requests split and measured, and its parts: `SHARED`'s
    means, medians and 90th percentiles, and the mean of what they leave of it."""
    requests, load = _load(run)
    parts = {}
    for part, of in SHARED.items():
        values = [of(r) for r in requests]
        parts[part] = {
            "mean": fmean(values),
            "p50": percentile(values, 50),
            "p90": percentile(values, 90),
        }
    left = load["turn"] - sum(p["mean"] for p in parts.values())
    counted = {
        "turn": load["turn"],
        "requests": len(requests),
        "measured_requests": round(load["count"]),
    }
    return counted, {"thinking": {"mean": left}} | parts


def _settings(run: Path, real: Path) -> list[str]:
    """The settings the two runs' engine records state apart, by instance."""
    named = {}
    for instance in (i for side in SIDES for i in _side(run, side)):
        there, here = (
            {
                f"{k} {s}".rstrip(): v
                for k, held in read_json(r / instance.name / ENGINE_RECORD).items()
                for s, v in (held.items() if isinstance(held, dict) else [("", held)])
            }
            for r in (real, run)
        )
        for k in sorted({**there, **here}):
            if there.get(k) != here.get(k):
                values = f"{k}: {here.get(k)} / {there.get(k)}"
                named.setdefault(values, []).append(instance.name)
    return [f"{', '.join(names)} {values}" for values, names in named.items()]


def against(run, real) -> dict:
    """`run`'s turn beside that of the real run `real`, as the module says."""
    run, real = Path(run), Path(real)
    if why := what_if_refusal(read_json(run / "run.json")):
        raise ValueError(why)
    if "run_file" in read_json(real / "run.json"):
        raise ValueError(f"{real} is a simulated run")
    if apart := _apart(run, real):
        raise ValueError(f"{real} is not the same run: {'; '.join(apart)}")
    simulated, there = _parts(run)
    try:
        measured, here = _parts(real)
    except ValueError as refused:
        raise ValueError(f"{real}: {refused}") from refused
    parts = {
        k: {
            "simulated": there[k],
            "real": here[k],
            "difference": there[k]["mean"] - here[k]["mean"],
        }
        for k in there
    }
    return {
        "out": str(real),
        "simulated": simulated,
        "real": measured,
        "parts": parts,
        "largest": max(parts, key=lambda k: abs(parts[k]["difference"])),
        "settings": _settings(run, real),
    }


def _extrapolated(run: Path) -> float | None:
    """The share of the run's priced steps its laws were extrapolated for."""
    priced = [read_json(p)["priced"] for p in sorted(run.glob("lp-engine-*.json"))]
    steps = sum(p["steps"] for p in priced)
    return sum(p["extrapolated_steps"] for p in priced) / steps if steps else None


def lines(report: dict) -> list[str]:
    """`report` as the lines `main` prints."""
    whole = sum(report["turn"].values())
    out = []
    if report["what_if"]:
        out.append(f"what-if run: {json.dumps(report['what_if'])}")
    share = report["extrapolated"]
    known = "unknown" if share is None else f"{share:.0%}"
    out.append(
        f"{report['sessions']} sessions, {report['requests']} of "
        f"{report['measured_requests']} requests split, "
        f"{known} of the priced steps extrapolated"
    )
    if not report["slo"]:
        out.append("no --slo given: neighbours are compared by throughput per GPU")
    for key, bound in report["slo"].items():
        mark = "met"
        if key in report["missed"]:
            value = report["missed"][key]
            mark = "missed, no value" if value is None else f"missed, {value:.3g}"
        out.append(f"{key} {bound:g}: {mark}")
    out.append(f"\na turn, {whole:.2f} s")
    out += [f"  {k:<18}{v:>8.2f} s" for k, v in report["turn"].items()]
    if report["handover_whole"]:
        out.append(f"  {report['handover_whole']}: the way holds the whole hand-over")
    out.append(f"\nbusy share of the cards, and its p90 over {WINDOW_S:g} s")
    for side in report["cards"].values():
        out += [f"  {k:<18}{c['share']:>8.0%}{c['p90']:>6.0%}" for k, c in side.items()]
    out.append("\nwhat limits it, longest first")
    for r in report["limits"]:
        most = f"{r['seconds']:>8.2f} s, at most {r['gain_at_most']:+.0%}"
        switch = f"; test with {r['switch']}" if r["switch"] else ""
        out.append(f"  {r['part']:<18}{most}: {r['acts']}{switch}")
        if r["part"] == "prefill queue" and (held := report["loading"]):
            others = held["others"]
            out.append(
                f"  {'':<18}{held['requests']} requests load stored KV and wait "
                f"{held['seconds']:.2f} s, the others "
                + ("are none" if others is None else f"{others:.2f} s")
            )
    out.append("\nneighbours, by throughput per GPU")
    for r in report["neighbours"]:
        most = f"{r['gpus']:>3} GPUs, at most {r['gain_at_most']:+.0%}"
        out.append(f"  {r['change']:<28}{most}: {r['verdict']}, {r['why']}")
    return out


def beside(pair: dict) -> list[str]:
    """`against`'s table as the lines `main` prints."""
    here, there = pair["simulated"], pair["real"]
    out = [f"\nbeside {pair['out']}: seconds, simulated / real"]
    out.append(
        f"  {there['requests']} of its {there['measured_requests']} requests split"
    )
    out.append(f"  {'':<18}{'mean':>15}{'difference':>12}{'p50':>17}{'p90':>17}")

    def row(name, a, b, more=""):
        return f"  {name:<18}{a:>7.2f} /{b:>6.2f}{a - b:>+12.2f}{more}"

    out.append(row("a turn", here["turn"], there["turn"]))
    for part, r in pair["parts"].items():
        of = [r["simulated"], r["real"]]
        more = ""
        if "p50" in of[0]:
            more = "".join(
                f"{of[0][q]:>9.3f} /{of[1][q]:>6.3f}" for q in ("p50", "p90")
            )
        out.append(row(part, *(v["mean"] for v in of), more))
    out.append(f"the largest difference is in: {pair['largest']}")
    if pair["settings"]:
        out.append("engine settings that differ, simulated / real")
        out += [f"  {s}" for s in pair["settings"]]
    return out


def _bound(value: str) -> tuple[str, float]:
    key, _, number = value.partition("=")
    if key not in SLO:
        raise argparse.ArgumentTypeError(f"{key!r}; it takes {', '.join(SLO)}")
    try:
        bound = float(number)
    except ValueError:
        bound = 0.0
    if not 0 < bound < float("inf"):
        raise argparse.ArgumentTypeError(f"{key} is {number!r}, not a positive number")
    return key, bound


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        "python -m compass.tools.report.bottleneck",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("out", metavar="OUT")
    bound = {
        "action": "extend",
        "nargs": "+",
        "type": _bound,
        "default": [],
        "metavar": "KEY=VALUE",
    }
    parser.add_argument("--slo", **bound)
    parser.add_argument("--against", metavar="REAL")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = read(args.out, dict(args.slo))
        if args.against:
            report["against"] = against(args.out, args.against)
    except (OSError, ValueError) as refused:
        sys.exit(f"bottleneck: {args.out}: refused: {refused}")
    if args.json:
        print(json.dumps(report, indent=1))
        return
    pair = beside(report["against"]) if args.against else []
    print("\n".join([*lines(report), *pair]))


if __name__ == "__main__":
    main(sys.argv[1:])
