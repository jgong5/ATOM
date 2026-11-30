# SPDX-License-Identifier: MIT
"""The P device-contention term `COMPASS_DEVICE_CONTEND_PD` prices (`runner.overrides.CONTEND_PD`), fitted on a
pipelined prefill's records under ``COMPASS_FIT_DEVICE_CONTEND`` (opt-in; #3720 item 42).

A forward's own device time, per pipeline stage and forward of a record's parity steps (`launch_pd.stage_files`):
``d_busy`` less the drafter's ``d_draft_kv`` (the draft law prices that part), on stage 0 and on a later stage whose
input was ready at its launch event (the stage before's launch event plus its ``d_busy`` plus the hop, `HOP`);
on a later stage whose input came after, the part after it: its device end less the later of its device start and
the stage before's device end, each on the host clock (the record's device timeline, ``d_gap`` and ``d_busy``
chained, shifted so that no forward starts before its launch event over `LEAD_SPAN` forwards either side). Its
price is the step law's vector for its stage (``prefill``, ``stage_prefill``) on its batch's prefill rows.
Labels are a segment window's forwards less stalled ones (launch or staging gate over `launch_pd.STALL_S`, and the
one after), paced ones (device end within `PACED_S` of the launch end: the host set their pace), steps the segment
names, the law's warm steps on the record it was fitted on, and forwards with a decode row. Each label's state is
the P->D RDMA calls in flight on its stage's NIC at its device start (the ``rdma`` calls of the stage's
``<stage>.tp0.writes.jsonl``), which read the stage GPU's HBM while it runs.

The term adds ``coef_s x min(calls, cap)`` to the law's price; ``coef_s`` not negative, fitted over every stage's
labels pooled, each segment weighted 1 in total: ``median`` centring by weighted least absolute deviations,
``mean`` by weighted least squares. `CAP` is stated (as `launch_pd.CAP`). On MiniMax-M3.1's CAL (cal2 c24/c64/c120,
caladd1 xf, caladd3 lb; #739 per forward, leave one segment out) the median-centred term lowered the held-out device
error in every segment (fold-mean MAE 5.534 -> 5.475 ms, |bias| 4.013 -> 3.695 ms) and kept the pipeline replay's
ring, run-ahead and cadence errors; mean centring over-slowed the replay's c120 and xf pipelines."""

from __future__ import annotations

import bisect
import json
import os
from pathlib import Path

import numpy as np

from atom.compass.fit.launch_pd import (
    CAP,
    CENTRINGS,
    SKIP_LINES,
    STALL_S,
    _calls,
    _solve,
    aligned_window,
    raw_window,
    stage_files,
)

#: The fit switch: ``median`` or ``mean``, the centring (unset: no term is fitted).
FIT_ENV = "COMPASS_FIT_DEVICE_CONTEND"
#: A forward whose device end is within this of its launch end ran at its host's pace (the law's own ``paced`` cut).
PACED_S = 0.002
#: The stage-to-stage hop a later stage's input takes after the stage before's device end: seconds, seconds a token
#: (#3720 item 24's, the chained-stage reading of the P records).
HOP = (7.208754512229366e-05, 3.9973575213020585e-07)
#: Forwards either side over which the device timeline's shift onto the host clock is taken.
LEAD_SPAN = 200
#: The prefill columns a stage's vector prices here, in the law's order.
COLUMNS = ("step", "tokens", "query_square", "query_cached", "history", "short_hinge")


def centring() -> str | None:
    """`FIT_ENV`'s centring; None unset. Raises on any other value."""
    value = os.environ.get(FIT_ENV, "")
    if not value:
        return None
    if value not in CENTRINGS:
        raise ValueError(f"{FIT_ENV}={value} is not one of {CENTRINGS}")
    return value


def vectors(law: dict) -> dict:
    """Each stage's prefill vector of a step law: ``(coefficients in COLUMNS order, short_knee)``; a vector with any
    other column is refused."""
    specs = {0: law["prefill"], **{int(k): v for k, v in (law.get("stage_prefill") or {}).items()}}
    out = {}
    for k, spec in specs.items():
        coef = spec["coefficients"]
        if extra := sorted(set(coef) - set(COLUMNS)):
            raise ValueError(f"stage {k}'s prefill vector has columns {extra}, which this fit does not price")
        out[k] = (np.array([float(coef.get(c, 0.0)) for c in COLUMNS]), spec.get("short_knee") or 0)
    return out


def price(vec: tuple, batch: list) -> float:
    """A prefill forward's price: `vec` on its batch rows ``[req, query, context]``."""
    coef, knee = vec
    q = np.array([r[1] for r in batch], float)
    c = np.array([r[2] for r in batch], float)
    tok = q.sum()
    x = np.array([1.0, tok, (q * q).sum(), (q * (c - q)).sum(), c.sum() - tok, max(0.0, knee - tok)])
    return float(coef @ x)


def timeline(lines: list) -> tuple[np.ndarray, np.ndarray]:
    """A stage's device starts and ends on the host clock, seconds."""
    dev, st, en = 0, [], []
    for s in lines:
        x = dev + s.get("d_gap_ns", 0)
        dev = x + s["d_busy_ns"]
        st.append(x)
        en.append(dev)
    st, en = np.array(st, float), np.array(en, float)
    le = np.array([s.get("t_launch_event_ns", s["t_launch_ns"][0]) for s in lines], float)
    bound = le - st
    lead = np.array([bound[max(0, i - LEAD_SPAN): i + LEAD_SPAN + 1].max() for i in range(len(bound))])
    return (st + lead) / 1e9, (en + lead) / 1e9


def labels(steps: Path, window: tuple[float, float], law: dict, cut=(), warm=()) -> dict:
    """The labels of one segment: ``stage``, ``label`` (own device time, s), ``price`` (s), ``calls`` arrays."""
    files = stage_files(steps)
    vecs = vectors(law)
    if missing := [k for k in range(len(files)) if k not in vecs]:
        raise ValueError(f"the law states no prefill vector for stages {missing}")
    lines = [[json.loads(l) for l in open(f) if '"d_busy_ns"' in l] for f in files]
    times = [timeline(L) for L in lines]
    index = [{s["step"]: i for i, s in enumerate(L) if not s.get("is_dummy_run")} for L in lines]
    a, b = window
    out = {"stage": [], "label": [], "price": [], "calls": []}
    for k, L in enumerate(lines):
        ds, de = times[k]
        stalled = set()
        for i, s in enumerate(L):
            l0, l1 = s["t_launch_ns"]
            g = s.get("t_gate_ns") or (l0, l0)
            if (l1 - l0) / 1e9 > STALL_S or (g[1] - g[0]) / 1e9 > STALL_S or s["step"] in cut:
                stalled |= {i, i + 1}
        calls = _calls(Path(str(files[k])[: -len(".jsonl")] + ".tp0.writes.jsonl"))
        starts = [c[0] for c in calls]
        for i, s in enumerate(L):
            if s.get("is_dummy_run") or i < SKIP_LINES or i in stalled or s["step"] in warm:
                continue
            if not a <= s["t_enter_ns"] / 1e9 <= b:
                continue
            batch = s["batch"]
            if not batch or any(r[1] < 1 for r in batch) or any(row[2] for row in s.get("rows", [])):
                continue
            le, l1 = s["t_launch_event_ns"] / 1e9, s["t_launch_ns"][1] / 1e9
            busy, dk = s["d_busy_ns"] / 1e9, s.get("d_draft_kv_ns", 0) / 1e9
            if abs(le + busy - l1) <= PACED_S:
                continue
            start, own = ds[i], busy - dk
            if k:
                j = index[k - 1].get(s["step"])
                if j is None:
                    continue
                p = lines[k - 1][j]
                tok = sum(r[1] for r in batch)
                ready = p["t_launch_event_ns"] / 1e9 + p["d_busy_ns"] / 1e9 + HOP[0] + HOP[1] * tok
                if le < ready:
                    start = max(ds[i], times[k - 1][1][j])
                    own = max(de[i] - start - dk, 0.0)
            m = bisect.bisect_right(starts, start)
            live = sum(1 for c in calls[max(0, m - 400): m] if c[1] > start)
            out["stage"].append(k)
            out["label"].append(own)
            out["price"].append(price(vecs[k], batch))
            out["calls"].append(live)
    return {f: np.asarray(v, float) for f, v in out.items()}


def fit(segments: dict, how: str, cap: int = CAP) -> tuple[dict, dict]:
    """The term (`runner.overrides.CONTEND_PD`) and its report from `segments` {name: `labels`} under `how`'s
    centring, each segment weighted 1 in total: label - price = coef_s x min(calls, cap)."""
    if how not in CENTRINGS:
        raise ValueError(f"the centring {how!r} is not one of {CENTRINGS}")
    xs, ys, ws = [], [], []
    for name, seg in segments.items():
        if not len(seg["label"]):
            raise ValueError(f"segment {name} has no label")
        xs.append(np.minimum(seg["calls"], cap)[:, None])
        ys.append(seg["label"] - seg["price"])
        ws.append(np.full(len(seg["label"]), 1.0 / len(seg["label"])))
    b = _solve(np.vstack(xs), np.concatenate(ys), np.concatenate(ws), how == "median")
    term = {"coef_s": float(b[0]), "cap": cap, "centring": how}
    report = {"centring": how, "segments": {}}
    for name, seg in segments.items():
        p = seg["price"] + term["coef_s"] * np.minimum(seg["calls"], cap)
        e, e0 = p - seg["label"], seg["price"] - seg["label"]
        report["segments"][name] = {
            "labels": int(len(e)),
            "label_mean_s": float(np.mean(seg["label"])),
            "law_mean_s": float(np.mean(seg["price"])),
            "priced_mean_s": float(np.mean(p)),
            "law_mae_s": float(np.mean(np.abs(e0))),
            "mae_s": float(np.mean(np.abs(e))),
            "law_bias_s": float(np.mean(e0)),
            "bias_s": float(np.mean(e)),
            "calls_share": float(np.mean(seg["calls"] > 0)),
        }
    return term, report


def of_spec(spec: dict, law: dict) -> dict:
    """`labels` of each segment a spec states: ``steps``, ``window`` (``raw`` export, or ``export`` with
    ``first_step``, or ``[t0, t1]``), ``cut`` steps and ``warm`` (true: the law's warm steps of its first run are
    cut, for the record the law was fitted on)."""
    out = {}
    warm_steps = set((law.get("warm_steps") or [[]])[0])
    for seg in spec["segments"]:
        win = seg["window"]
        if isinstance(win, list):
            window = tuple(win)
        elif "raw" in win:
            window = raw_window(Path(win["raw"]))
        else:
            window = aligned_window(Path(win["export"]), Path(seg["steps"]), int(win["first_step"]))
        out[seg["name"]] = labels(
            Path(seg["steps"]), window, law, set(seg.get("cut", ())), warm_steps if seg.get("warm") else set()
        )
    return out
