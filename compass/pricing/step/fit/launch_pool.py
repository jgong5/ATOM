# SPDX-License-Identifier: MIT
"""The P host send-pool launch term `COMPASS_HOST_LAUNCH_POOL` prices (`runner.overrides.LAUNCH_POOL`), fitted on a
pipelined prefill's records under ``COMPASS_FIT_HOST_LAUNCH_POOL`` (opt-in; #3720).

A launch's own part, per pipeline stage and forward of a record's parity steps (`stage_files`): the launch window
``t_launch_ns`` less, on a later stage, its wait for the stage before's launch end (the IPC metadata it receives
first), ``l1 - max(l0, l1 of stage k-1's forward)``; what a run's `W_launch` prices. Labels are a segment's forwards
after the record's warm-up lines (`SKIP_LINES`) less every stalled forward (launch or staging gate over `STALL_S`, and
the one after) and any step the segment names, the ring-held ones (a stage's launch ending within `RING_CUT_MS` of the
next stage's launch end of forward n-3, which waited for its IPC slot; the last stage uncut), which a run charges
itself, and the stage's interprocess-event frames, whose launch a run holds to its device end itself
(`runner.pp_send.EVENT_SYNC`): ATOM's `pp_ipc` replaces a slot's event every ``EVENT_USES`` uses, so a stage's
replacement frames are ``SLOTS`` consecutive forwards every ``SLOTS x EVENT_USES`` (`pp_send.ipc_constants`), whose
place in a record's forward count is the ``SLOTS``-wide window of the forward ordinal modulo that period carrying the
most launch time over the stage's median (73-93 % of the long launches at the drain of the CAL's c120, #3720).

Each label's state ``w`` is the P->D write tasks in service in its stage's process at its launch's own start: the
lines of the stage's ``<stage>.tp0.writes.jsonl`` (one a consumer worker's write request) whose ``t_serve_ns`` span
holds it, at most the record's send pool (``num_worker_threads``, `CAP` unless a spec states its own). The term is
``W_launch[kind] + c1_s x w + c2_s x w^2``, ``kind`` the forward's (``middle``, ``prefill``: its output forward), the
coefficients not negative, fitted over every stage's labels pooled, each segment weighted 1 in total: ``mean``
centring by weighted least squares, ``median`` by weighted least absolute deviations. On MiniMax-M3.1's CAL (#3720;
every segment left out in turn, mean-centred) the held-out launch RMSE was 31.52 ms against the share term's 36.76
and the count term's 37.52, |bias| 6.98 against 8.47 and 9.28 ms, and the same form on the state read 24 frames
earlier or later explained no more than the constants (RMSE 40.1 / 39.9 against 40.9).

Under `CLEAN_ENV` (``COMPASS_FIT_HOST_LAUNCH_POOL_CLEAN=1``, opt-in, with the fit switch; #3720) every spec segment names a
``clean`` file: per stage the intervals (s, on the record's step clock) a run under ``COMPASS_PP_IPC_HOLD=1`` charges itself
inside a launch, its PP IPC event-destroy ``holds`` and its sender's ring-ack waits (``acks``, `atom.distributed.pp_ipc`'s
``_recv_obj`` in ``send``), and each label loses the time their union covers inside ``[own start, l1]``: the rule above (leave
out what a run charges itself) extended to the holds and acks a held run prices on every frame. A segment without one, or one
for another record, is refused. Unset, a ``clean`` field is refused and the labels are as above."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np

from compass.core.switches import switch_on

#: The fit switch: ``median`` or ``mean`` (unset: no term is fitted).
FIT_ENV = "COMPASS_FIT_HOST_LAUNCH_POOL"
#: `FIT_ENV`'s values, the centrings.
CENTRINGS = ("median", "mean")
#: Opt-in (with `FIT_ENV`): each segment's labels less its ``clean`` file's holds and acks (the module text).
CLEAN_ENV = "COMPASS_FIT_HOST_LAUNCH_POOL_CLEAN"
#: The ring rule's cut in milliseconds, as P's host law was fitted.
RING_CUT_MS = 20
#: A launch or staging gate over this is a stall (the stall gate's 1 s), cut with the forward after it.
STALL_S = 1.0
#: A record's first lines are its warm-up's; the labels start after them.
SKIP_LINES = 5


def centring() -> str | None:
    """`FIT_ENV`'s centring; None unset. Raises on any other value."""
    value = os.environ.get(FIT_ENV, "")
    if not value:
        return None
    if value not in CENTRINGS:
        raise ValueError(f"{FIT_ENV}={value} is not one of {CENTRINGS}")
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


def _solve(x, y, w, median: bool):
    """Non-negative coefficients of ``x`` for ``y``, weighted by ``w``: least squares, or with `median` least absolute
    deviations by reweighting."""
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


def clean_on() -> bool:
    """`CLEAN_ENV` set to 1 (`atom.compass.switches.switch_on`)."""
    return switch_on(CLEAN_ENV)


def clean_intervals(path: Path, steps: Path) -> dict:
    """A clean file's union of ``holds`` and ``acks`` per stage, merged and by start, as ``{stage: (starts, ends)}``; the
    file must name `steps` as its record."""
    body = json.loads(Path(path).read_text())
    if Path(body.get("steps", "")).resolve() != Path(steps).resolve():
        raise ValueError(f"{path} cleans {body.get('steps')!r}, not {str(steps)!r}")
    out = {}
    for stage, parts in body["stages"].items():
        iv = sorted((float(a), float(b)) for key in ("holds", "acks") for a, b in parts.get(key, ()) if b > a)
        starts, ends = [], []
        for a, b in iv:
            if starts and a <= ends[-1]:
                ends[-1] = max(ends[-1], b)
            else:
                starts.append(a)
                ends.append(b)
        out[int(stage)] = (np.array(starts), np.array(ends))
    return out


def _covered(iv, a: float, b: float) -> float:
    """Seconds of ``[a, b]`` inside the merged intervals `iv` (``(starts, ends)``)."""
    starts, ends = iv
    i = int(np.searchsorted(ends, a, side="right"))
    t = 0.0
    while i < len(starts) and starts[i] < b:
        t += max(0.0, min(b, ends[i]) - max(a, starts[i]))
        i += 1
    return t


#: ATOM's default send pool (`atom.kv_transfer.disaggregation.types.DEFAULT_SHARDED_STAGING_WORKERS`), the cap of
#: a record whose producer states no ``num_worker_threads``.
CAP = 16


def _serve_spans(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """A stage's write tasks ``t_serve_ns`` spans in seconds, by start, and the running maximum of their ends."""
    out = []
    if Path(path).exists():
        for line in open(path):
            w = json.loads(line)
            v = w.get("t_serve_ns")
            if v and v[0] and v[1]:
                out.append((v[0] / 1e9, v[1] / 1e9))
    out.sort()
    a = np.array([x[0] for x in out]); b = np.array([x[1] for x in out])
    return a, b


def _in_service(a: np.ndarray, b: np.ndarray, t: float) -> int:
    if not len(a):
        return 0
    j = int(np.searchsorted(a, t, side="right"))
    lo = max(0, j - 2000)
    return int(np.sum(b[lo:j] > t))


def labels(
    steps: Path, window: tuple[float, float], events: tuple[int, int], cut=(), cap: int = CAP, clean=None
) -> dict:
    """The labels of one segment: ``stage``, ``kind`` (0 middle, 1 prefill), ``label`` (s) and ``tasks`` arrays, a
    stage's replacement frames left out by the engine's `events`, its ``(SLOTS, EVENT_USES)``; with `clean`
    (`clean_intervals`), each label less its stage's intervals inside ``[own start, l1]`` and a ``cleaned`` array of
    the seconds taken off."""
    slots, uses = events
    period = slots * uses
    files = stage_files(steps)
    lines = [[json.loads(l) for l in open(f) if '"d_busy_ns"' in l] for f in files]
    ends = [{s["step"]: s["t_launch_ns"][1] / 1e9 for s in L if not s.get("is_dummy_run")} for L in lines]
    a0, b0 = window
    out = {"stage": [], "kind": [], "label": [], "tasks": []}
    if clean is not None:
        out["cleaned"] = []
    for k, L in enumerate(lines):
        stalled = set()
        for i, s in enumerate(L):
            l0, l1 = s["t_launch_ns"]
            g = s.get("t_gate_ns") or (l0, l0)
            if (l1 - l0) / 1e9 > STALL_S or (g[1] - g[0]) / 1e9 > STALL_S or s["step"] in cut:
                stalled |= {i, i + 1}
        sa, sb = _serve_spans(Path(str(files[k])[: -len(".jsonl")] + ".tp0.writes.jsonl"))
        cand, ordinal = [], 0
        for i, s in enumerate(L):
            if s.get("is_dummy_run"):
                continue
            n_ord = ordinal
            ordinal += 1
            if i < SKIP_LINES or i in stalled or not a0 <= s["t_enter_ns"] / 1e9 <= b0:
                continue
            n = s["step"]
            l0, l1 = s["t_launch_ns"][0] / 1e9, s["t_launch_ns"][1] / 1e9
            up = ends[k - 1].get(n, -np.inf) if k else -np.inf
            own = max(l0, up)
            ring = k < len(lines) - 1 and (n - 3) in ends[k + 1] and l1 - ends[k + 1][n - 3] <= RING_CUT_MS / 1e3
            cand.append((n_ord, l1 - own, own, ring, 1 if s.get("produces_output") else 0))
        if not cand:
            continue
        lab = np.array([c[1] for c in cand]); ords = np.array([c[0] for c in cand])
        excess = np.maximum(lab - np.median(lab), 0.0)
        w = np.bincount(ords % period, weights=excess, minlength=period)
        w3 = sum(np.roll(w, -j) for j in range(slots))
        r = int(np.argmax(w3))
        frames = {(r + j) % period for j in range(slots)}
        for (n_ord, y, own, ring, kind) in cand:
            if ring or (n_ord % period) in frames:
                continue
            if clean is not None:
                l1 = own + y
                off = _covered(clean[k], own, l1) if k in clean else 0.0
                out["cleaned"].append(off)
                y -= off
            out["stage"].append(k)
            out["kind"].append(kind)
            out["label"].append(y)
            out["tasks"].append(min(_in_service(sa, sb, own), cap))
    return {f: np.asarray(v, float) for f, v in out.items()}


def design(seg: dict) -> np.ndarray:
    """A segment's columns: a middle and a prefill constant, then the tasks in service and their square."""
    k, w = seg["kind"], seg["tasks"]
    return np.column_stack([k == 0, k == 1, w, w * w]).astype(float)


def fit(segments: dict, how: str, cap: int = CAP) -> tuple[dict, dict]:
    """The term (`runner.overrides.LAUNCH_POOL`) and its report from `segments` {name: `labels`} under `how`'s
    centring, each segment weighted 1 in total. ``record_cap`` states the records' pool; a run reads its own."""
    if how not in CENTRINGS:
        raise ValueError(f"the centring {how!r} is not one of {CENTRINGS}")
    xs, ys, ws = [], [], []
    for name, seg in segments.items():
        if not len(seg["label"]):
            raise ValueError(f"segment {name} has no label")
        xs.append(design(seg))
        ys.append(seg["label"])
        ws.append(np.full(len(seg["label"]), 1.0 / len(seg["label"])))
    b = _solve(np.vstack(xs), np.concatenate(ys), np.concatenate(ws), how == "median")
    term = {"W_launch": {"middle": float(b[0]), "prefill": float(b[1])}, "c1_s": float(b[2]), "c2_s": float(b[3]),
            "record_cap": int(cap)}
    report = {"centring": how, "segments": {}}
    for name, seg in segments.items():
        p = design(seg) @ b
        e = p - seg["label"]
        report["segments"][name] = {
            "labels": int(len(e)),
            "label_mean_s": float(np.mean(seg["label"])),
            "priced_mean_s": float(np.mean(p)),
            "mae_s": float(np.mean(np.abs(e))),
            "bias_s": float(np.mean(e)),
            "rmse_s": float(np.sqrt(np.mean(e * e))),
            "tasks_mean": float(np.mean(seg["tasks"])),
            **({"cleaned_mean_s": float(np.mean(seg["cleaned"]))} if "cleaned" in seg else {}),
        }
    return {**term, "centring": how}, report


def of_spec(spec: dict, events: tuple[int, int]) -> dict:
    """`labels` of each segment a spec states, under the engine's `events` (`labels`), at the spec's ``cap`` or
    `CAP`: each segment's ``name``, ``steps`` (the record's prefill steps directory), ``window`` (``{"raw": <profile_export_raw.jsonl.gz>}``, `raw_window`;
    ``{"export": <profile_export.jsonl>, "first_step": n}``, `aligned_window`; or ``[t0, t1]`` on the step clock),
    ``cut`` (steps left out) and, under `CLEAN_ENV`, ``clean``."""
    out = {}
    cap = int(spec.get("cap", CAP))
    for seg in spec["segments"]:
        win = seg["window"]
        if isinstance(win, list):
            window = tuple(win)
        elif "raw" in win:
            window = raw_window(Path(win["raw"]))
        else:
            window = aligned_window(Path(win["export"]), Path(seg["steps"]), int(win["first_step"]))
        clean = None
        if clean_on():
            if "clean" not in seg:
                raise ValueError(f"{CLEAN_ENV}=1: segment {seg['name']} names no clean file")
            clean = clean_intervals(Path(seg["clean"]), Path(seg["steps"]))
        elif "clean" in seg:
            raise ValueError(f"segment {seg['name']} names a clean file and {CLEAN_ENV} is unset")
        out[seg["name"]] = labels(Path(seg["steps"]), window, events, set(seg.get("cut", ())), cap, clean)
    return out
