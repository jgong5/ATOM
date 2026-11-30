# SPDX-License-Identifier: MIT
"""The P host launch term `COMPASS_HOST_LAUNCH_PD` prices (`runner.overrides.LAUNCH_PD`), fitted on a pipelined
prefill's records under ``COMPASS_FIT_HOST_LAUNCH_PD`` (opt-in; #3720 item 41).

A launch's own part, per pipeline stage and forward of a record's parity steps (`stage_files`): the launch window
``t_launch_ns`` less, on a later stage, its wait for the stage before's launch end (the IPC metadata it receives
first), ``l1 - max(l0, l1 of stage k-1's forward)``; what a run's `W_launch` prices. Labels are the forwards of a
segment's window the ring rule leaves (a stage's forward whose launch ends within `RING_CUT_S` of the next stage's
launch end of forward n-3 waited for its IPC slot, which a run charges itself, as `COMPASS_FIT_RING_CUT` cuts it from
the host fit; the last stage uncut), less every stalled forward (launch or staging gate over `STALL_S`, and the one
after) and any step a segment names. Each label's state is the P->D RDMA calls in flight on its stage's NIC at its
launch start, ``s < l0 < e`` over the ``rdma`` calls of the stage's KV writes (``<stage>.tp0.writes.jsonl``).

The term is ``W_launch[kind] + coef_s x min(calls, cap)``, ``kind`` the forward's (``middle``: no output,
``prefill``: its output forward), the coefficient not negative, fitted over every stage's labels pooled, each segment
weighted 1 in total: ``median`` centring by weighted least absolute deviations (the median of label over price),
``mean`` by weighted least squares (the mean). `CAP` is stated, not fitted: two transfers' writes at decode TP4.
On MiniMax-M3.1's CAL (cal2 c24/c64/c120, caladd1 xf, caladd3 lb; #739 per forward, leave one segment out) the term
lowered the held-out launch error under both centrings (MAE 15.00 -> 14.06 ms median-centred, |bias| 10.89 -> 10.62
and RMSE 41.52 -> 40.54 ms mean-centred) and, in a replay of the run's recurrence on the records' device times, the
run-ahead the constant law leaves (lead error 29.9 -> 27.3 ms median, 22.6 -> 18.1 ms mean)."""

from __future__ import annotations

import bisect
import gzip
import json
import os
from pathlib import Path

import numpy as np

#: The fit switch: ``median`` or ``mean``, the centring (unset: no term is fitted).
FIT_ENV = "COMPASS_FIT_HOST_LAUNCH_PD"
CENTRINGS = ("median", "mean")
#: The calls a launch's price counts at most.
CAP = 8
#: The ring rule's cut (`step_linear_fit.RING_CUT_ENV` at 20 ms, as P's host law was fitted).
RING_CUT_S = 0.020
#: A launch or staging gate over this is a stall (the stall gate's 1 s), cut with the forward after it.
STALL_S = 1.0
#: A record's first lines are its warm-up's; the labels start after them.
SKIP_LINES = 5
#: ``COMPASS_FIT_HOST_LAUNCH_PA=median|mean`` (#3720 item 45): fit the launch-share term
#: `COMPASS_HOST_LAUNCH_PA` prices (`runner.overrides.LAUNCH_PA`, `fit_pa`) on the same labels.
FIT_PA_ENV = "COMPASS_FIT_HOST_LAUNCH_PA"
#: The launch-share term's base window, stated: the share of ``[l0, l0 + WINDOW_S]`` a stage's P->D calls cover.
#: About two of the law's constant launches (20-25 ms), so it is the launch's own length and not the record's
#: stretched one; 25 ms gated alike on MiniMax-M3.1's CAL (item 45).
WINDOW_S = 0.050


def centring(env: str = FIT_ENV) -> str | None:
    """`env`'s centring (`FIT_ENV`, or `FIT_PA_ENV`); None unset. Raises on any other value."""
    value = os.environ.get(env, "")
    if not value:
        return None
    if value not in CENTRINGS:
        raise ValueError(f"{env}={value} is not one of {CENTRINGS}")
    return value


def stage_files(steps: Path) -> list[Path]:
    """A pipelined prefill record's per-stage parity steps: ``dp0.jsonl``, then ``pp<k>.dp0.jsonl``."""
    steps = Path(steps)
    out, k = [steps / "dp0.jsonl"], 1
    while (steps / f"pp{k}.dp0.jsonl").exists():
        out.append(steps / f"pp{k}.dp0.jsonl")
        k += 1
    return out


def raw_window(export: Path) -> tuple[float, float]:
    """A raw client export's profiling window on the record's step clock (``start_perf_ns`` to the last response)."""
    a = b = None
    with gzip.open(export, "rt") as f:
        for line in f:
            x = json.loads(line)
            if x["metadata"].get("benchmark_phase") != "profiling":
                continue
            s = x["start_perf_ns"] / 1e9
            e = max([r["perf_ns"] for r in x.get("responses") or []] or [x["start_perf_ns"]]) / 1e9
            a = s if a is None else min(a, s)
            b = e if b is None else max(b, e)
    return a, b


def aligned_window(export: Path, steps: Path, first_step: int) -> tuple[float, float]:
    """A wall-clock client export's profiling window on the step clock, its first request aligned to the
    segment's first forward (the first stage-0 forward at or after `first_step`)."""
    w = pa = pb = None
    for line in open(export):
        m = json.loads(line)["metadata"]
        s = m["request_start_ns"] / 1e9
        e = (m.get("request_end_ns") or m["request_start_ns"]) / 1e9
        w = s if w is None else min(w, s)
        if m["benchmark_phase"] == "profiling":
            pa = s if pa is None else min(pa, s)
            pb = e if pb is None else max(pb, e)
    first = None
    for line in open(Path(steps) / "dp0.jsonl"):
        x = json.loads(line)
        if x.get("is_dummy_run") or "t_enter_ns" not in x or x["step"] < first_step:
            continue
        first = x["t_enter_ns"] / 1e9
        break
    if first is None or w is None or pa is None:
        raise ValueError(f"{export}: no profiling request, or no forward at step {first_step} or later")
    return pa + first - w, pb + first - w


def _calls(path: Path) -> list:
    """A stage's P->D RDMA calls ``(start, end)`` in seconds, by start."""
    out = []
    if not Path(path).exists():
        return out
    for line in open(path):
        w = json.loads(line)
        out += [(s / 1e9, e / 1e9) for s, e, _ in w.get("rdma") or ()]
    return sorted(out)


def covered(calls: list, start: float, end: float) -> float:
    """The share of ``[start, end]`` that the union of `calls` (``(s, e)``, by start) covers."""
    if end <= start:
        return 0.0
    j = bisect.bisect_left(calls, (end,))
    spans = sorted((max(s, start), min(e, end)) for s, e in calls[max(0, j - 400):j] if e > start)
    total, cur = 0.0, None
    for s, e in spans:
        if cur is None or s > cur[1]:
            if cur is not None:
                total += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur is not None:
        total += cur[1] - cur[0]
    return total / (end - start)


def labels(steps: Path, window: tuple[float, float], cut=()) -> dict:
    """The labels of one segment: ``stage``, ``kind`` (0 middle, 1 prefill), ``label`` (s), ``calls`` arrays, and
    ``share``, the share of the launch's base window ``[l0, l0 + WINDOW_S]`` the stage's calls cover (`fit_pa`)."""
    files = stage_files(steps)
    lines = [[json.loads(l) for l in open(f) if '"d_busy_ns"' in l] for f in files]
    ends = [{s["step"]: s["t_launch_ns"][1] / 1e9 for s in L if not s.get("is_dummy_run")} for L in lines]
    a, b = window
    out = {"stage": [], "kind": [], "label": [], "calls": [], "share": []}
    for k, L in enumerate(lines):
        stalled = set()
        for i, s in enumerate(L):
            l0, l1 = s["t_launch_ns"]
            g = s.get("t_gate_ns") or (l0, l0)
            if (l1 - l0) / 1e9 > STALL_S or (g[1] - g[0]) / 1e9 > STALL_S or s["step"] in cut:
                stalled |= {i, i + 1}
        calls = _calls(Path(str(files[k])[: -len(".jsonl")] + ".tp0.writes.jsonl"))
        starts = [c[0] for c in calls]
        for i, s in enumerate(L):
            if s.get("is_dummy_run") or i < SKIP_LINES or i in stalled:
                continue
            if not a <= s["t_enter_ns"] / 1e9 <= b:
                continue
            n = s["step"]
            l0, l1 = s["t_launch_ns"][0] / 1e9, s["t_launch_ns"][1] / 1e9
            if k < len(lines) - 1 and (n - 3) in ends[k + 1] and l1 - ends[k + 1][n - 3] <= RING_CUT_S:
                continue
            up = ends[k - 1].get(n, -np.inf) if k else -np.inf
            j = bisect.bisect_left(starts, l0)
            live = sum(1 for c in calls[max(0, j - 400):j] if c[1] > l0)
            out["stage"].append(k)
            out["kind"].append(1 if s.get("produces_output") else 0)
            out["label"].append(l1 - max(l0, up))
            out["calls"].append(live)
            out["share"].append(covered(calls, l0, l0 + WINDOW_S))
    return {f: np.asarray(v, float) for f, v in out.items()}


def _solve(x, y, w, median: bool):
    from scipy.optimize import lsq_linear

    bounds = (np.zeros(x.shape[1]), np.full(x.shape[1], np.inf))
    sw = np.sqrt(w)
    b = lsq_linear(x * sw[:, None], y * sw, bounds=bounds).x
    if not median:
        return b
    for _ in range(60):  # least absolute deviations by reweighting
        r = np.abs(y - x @ b)
        s2 = np.sqrt(w / np.maximum(r, 5e-5))
        nb = lsq_linear(x * s2[:, None], y * s2, bounds=bounds).x
        done = np.max(np.abs(nb - b)) < 1e-7
        b = nb
        if done:
            break
    return b


def design(seg: dict, cap: int = CAP) -> np.ndarray:
    """A segment's columns: a middle and a prefill constant, then the calls in flight up to `cap`."""
    k = seg["kind"]
    return np.column_stack([k == 0, k == 1, np.minimum(seg["calls"], cap)]).astype(float)


def fit(segments: dict, how: str, cap: int = CAP) -> tuple[dict, dict]:
    """The term (`runner.overrides.LAUNCH_PD`) and its report from `segments` {name: `labels`} under `how`'s
    centring, each segment weighted 1 in total."""
    if how not in CENTRINGS:
        raise ValueError(f"the centring {how!r} is not one of {CENTRINGS}")
    xs, ys, ws = [], [], []
    for name, seg in segments.items():
        if not len(seg["label"]):
            raise ValueError(f"segment {name} has no label")
        xs.append(design(seg, cap))
        ys.append(seg["label"])
        ws.append(np.full(len(seg["label"]), 1.0 / len(seg["label"])))
    b = _solve(np.vstack(xs), np.concatenate(ys), np.concatenate(ws), how == "median")
    term = {"W_launch": {"middle": float(b[0]), "prefill": float(b[1])}, "coef_s": float(b[2]), "cap": cap}
    report = {"centring": how, "segments": {}}
    for name, seg in segments.items():
        p = design(seg, cap) @ b
        e = p - seg["label"]
        report["segments"][name] = {
            "labels": int(len(e)),
            "label_p50_s": float(np.median(seg["label"])),
            "label_mean_s": float(np.mean(seg["label"])),
            "priced_mean_s": float(np.mean(p)),
            "mae_s": float(np.mean(np.abs(e))),
            "bias_s": float(np.mean(e)),
            "calls_share": float(np.mean(seg["calls"] > 0)),
        }
    return {**term, "centring": how}, report


def design_pa(seg: dict) -> np.ndarray:
    """A segment's columns for the launch-share term: a middle and a prefill constant, then the covered share."""
    k = seg["kind"]
    return np.column_stack([k == 0, k == 1, seg["share"]]).astype(float)


def fit_pa(segments: dict, how: str, window_s: float = WINDOW_S) -> tuple[dict, dict]:
    """The launch-share term (`runner.overrides.LAUNCH_PA`) and its report from `segments` {name: `labels`} under
    `how`'s centring, each segment weighted 1 in total: ``W_launch[kind] + coef_s x share``, the coefficient not
    negative (#3720 item 45). On MiniMax-M3.1's CAL (leave one segment out) it lowered the held-out launch error
    below the count's (MAE 14.06 -> 13.54 ms median-centred; |bias| 10.62 -> 10.24, RMSE 40.54 -> 40.46 ms
    mean-centred) and the replay's run-ahead error (lead 27.3 -> 25.8 ms median, 18.1 -> 17.4 ms mean)."""
    if how not in CENTRINGS:
        raise ValueError(f"the centring {how!r} is not one of {CENTRINGS}")
    if window_s != WINDOW_S:
        raise ValueError(f"labels state the share over {WINDOW_S} s, not {window_s}")
    xs, ys, ws = [], [], []
    for name, seg in segments.items():
        if not len(seg["label"]):
            raise ValueError(f"segment {name} has no label")
        xs.append(design_pa(seg))
        ys.append(seg["label"])
        ws.append(np.full(len(seg["label"]), 1.0 / len(seg["label"])))
    b = _solve(np.vstack(xs), np.concatenate(ys), np.concatenate(ws), how == "median")
    term = {"W_launch": {"middle": float(b[0]), "prefill": float(b[1])}, "coef_s": float(b[2]), "window_s": window_s}
    report = {"centring": how, "segments": {}}
    for name, seg in segments.items():
        p = design_pa(seg) @ b
        e = p - seg["label"]
        report["segments"][name] = {
            "labels": int(len(e)),
            "label_p50_s": float(np.median(seg["label"])),
            "label_mean_s": float(np.mean(seg["label"])),
            "priced_mean_s": float(np.mean(p)),
            "mae_s": float(np.mean(np.abs(e))),
            "bias_s": float(np.mean(e)),
            "share_mean": float(np.mean(seg["share"])),
        }
    return {**term, "centring": how}, report


def of_spec(spec: dict) -> dict:
    """`labels` of each segment a spec states: ``steps``, ``window`` (``raw`` export, or ``export`` with
    ``first_step``, or ``[t0, t1]`` on the step clock) and ``cut`` steps."""
    out = {}
    for seg in spec["segments"]:
        win = seg["window"]
        if isinstance(win, list):
            window = tuple(win)
        elif "raw" in win:
            window = raw_window(Path(win["raw"]))
        else:
            window = aligned_window(Path(win["export"]), Path(seg["steps"]), int(win["first_step"]))
        out[seg["name"]] = labels(Path(seg["steps"]), window, set(seg.get("cut", ())))
    return out
