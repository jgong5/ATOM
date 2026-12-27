# SPDX-License-Identifier: MIT
"""Device contention from copies: a forward priced above its step law by the
copy traffic its GPU moves while it runs (wuhuikx/LLM-Booster#752, F2').

On a P/D producer that offloads to a Mooncake Store, a prefill forward runs
while the GPU also moves KV it does not compute: the Store's loads into HBM
(the requests the step resumes from the tier) and the P->D RDMA writes of
finished requests' KV. wuhuikx/LLM-Booster#752's DeepSeek-V4.1 1P1D calibration records (cal,
hi, caladdps) price their burst forwards 1.45-1.65% above the P step law and
those outside the bursts at ~0; the excess follows the copy bytes.

**The column.** For one forward on one GPU and one copy kind, `overlap_bytes`:
the bytes of each copy of that kind on that GPU, spread evenly over the
copy's own interval, that fall inside the forward's window. The window is
``[entry, entry + p]``, the forward's entry and its step law's own price
``p`` of that rank (the prefill vector's terms, `PREFILL_TERMS`, before this
term and before any draft-KV pass). A copy counts only once the engine
holds it when it dispatches the forward: a Store load the step's own
schedule queues counts, a write whose request reaches the producer while
the forward runs does not (a simulated engine cannot know it yet). A rank's
contention is ``sum_kind seconds_per_byte[kind] x bytes[kind]``, added to
its device seconds; a step's price is the largest of its ranks', as the
group waits for its slowest. A DP dummy forward and a decode step take
none. With no copy in flight the term is 0, on any xPyD.

The kinds (`KINDS`):

- ``load``: a Mooncake Store load into this rank's HBM. A record states it as
  a step line's kv ``load`` entry (the step that dispatched it), joined in
  order per request to the server log's ``[OFFLOAD-LOAD-PROF]`` line, whose
  ``total_bytes`` it moves over ``[t_enter of that step, + total_ms]``; a run,
  as the Store shell's load lane times it (`kv.lmcache_offload.Lanes`), its
  chunks times the entry's ``chunk_bytes``.
- ``write``: a P->D write of this rank's KV. A record states each RDMA chunk
  of ``dp<r>.tp0.writes.jsonl`` (``rdma`` ``[start, end, bytes]``), held from
  the request's ``t_receipt_ns``; a run, the write's bytes over its rank
  pair's `kv_transfer.Link` from the write's start to its last byte, held
  from the write request's arrival. A write moves the producer DP rank's KV,
  which its TP group holds: each GPU of the group is charged an even share
  (exact at TP 1, the layout fitted).

A Store save's device-to-host pack (``[OFFLOAD-SAVE-PROF]`` ``pack_ms``) is
no kind: on the calibration records its fitted coefficient is 0.

**The switches.** ``COMPASS_FIT_COPY_CONTENTION=<kinds>`` (`FIT_ENV`, kinds
comma separated) makes `compass fit steps --backend step-linear` fit, after
the law and with it held fixed, the prefill vector's ``copy_contention``
(`fit`): seconds per byte for each kind, a >= 0 minimising the squared
seconds by which each prefill step's label misses the largest of its ranks'
law price plus contention, over every prefill step of its records and of
each ``--contention-run`` record (`step_linear_fit.fit_copy_contention`).
``COMPASS_COPY_CONTENTION=<kinds>`` (`RUN_ENV`) makes a run's engines hand
their forwards the copies they hold (`Board`, the engine's call to its
workers' ``forward``), and a runner whose law states ``copy_contention``
prices it (`runner.overrides`); a law pricing a kind the run does not
track is refused. Unset, nothing changes.

Stdlib only.
"""

from __future__ import annotations

import bisect
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from compass.cost.json_file import as_float

#: The copy kinds a law prices.
KINDS = ("load", "write")
#: The run's switch: the kinds its engines track and hand their forwards.
RUN_ENV = "COMPASS_COPY_CONTENTION"
#: The fit's switch: the kinds the prefill vector's ``copy_contention`` fits.
FIT_ENV = "COMPASS_FIT_COPY_CONTENTION"
#: The prefill vector's entry: ``{"seconds_per_byte": {kind: s}, "fit": ...}``.
LAW_KEY = "copy_contention"
#: The cost terms whose seconds are the forward's window: the target law's
#: prefill vector, the price the fit holds fixed (`step_linear` names them).
PREFILL_TERMS = "prefill."
#: The shortest interval a copy is spread over, in seconds: a stamp with no
#: length moves its bytes in one nanosecond.
TICK_S = 1e-9


def kinds(env: str, environ=None) -> tuple[str, ...]:
    """The kinds `env` names, comma separated, in `KINDS`' order; () when unset,
    empty or ``0``. Any other word refuses."""
    value = (os.environ if environ is None else environ).get(env, "")
    if value.strip() in ("", "0"):
        return ()
    named = [w.strip() for w in value.split(",")]
    unknown = [w for w in named if w not in KINDS]
    if unknown:
        raise ValueError(
            f"{env}={value!r} names {', '.join(map(repr, unknown))}; the copy "
            f"kinds are {', '.join(KINDS)}, comma separated"
        )
    return tuple(k for k in KINDS if k in named)


def run_kinds(environ=None) -> tuple[str, ...]:
    """`RUN_ENV`'s kinds."""
    return kinds(RUN_ENV, environ)


def fit_kinds(environ=None) -> tuple[str, ...]:
    """`FIT_ENV`'s kinds."""
    return kinds(FIT_ENV, environ)


def overlap_bytes(copies, start: float, end: float) -> dict[str, float]:
    """Per kind, the bytes of `copies`, each ``(kind, a, b, nbytes)``, that fall
    in ``[start, end]``, each copy's bytes spread evenly over ``[a, b]`` (at
    least `TICK_S` long). The one definition both sides use."""
    out: dict[str, float] = {}
    for kind, a, b, nbytes in copies:
        b = max(b, a + TICK_S)
        ov = min(b, end) - max(a, start)
        if ov > 0 and nbytes:
            out[kind] = out.get(kind, 0.0) + nbytes * ov / (b - a)
    return out


def contention_s(seconds_per_byte: dict, nbytes: dict) -> float:
    """The seconds a rank's forward pays for `nbytes` per kind."""
    return sum(seconds_per_byte.get(k, 0.0) * v for k, v in nbytes.items())


def law_entry(entry) -> dict[str, float] | None:
    """A prefill vector's ``copy_contention`` entry as ``{kind: seconds per
    byte}``, None when it has none; a kind outside `KINDS` or a negative or
    non-finite coefficient refuses."""
    if entry is None:
        return None
    rates = entry.get("seconds_per_byte") if isinstance(entry, dict) else None
    if not isinstance(rates, dict) or not rates:
        raise ValueError(
            f"the prefill vector's {LAW_KEY} states {entry!r}; it states "
            "seconds_per_byte, {kind: seconds} for kinds of " + ", ".join(KINDS)
        )
    out = {}
    for kind, value in rates.items():
        if kind not in KINDS:
            raise ValueError(f"the prefill vector's {LAW_KEY} prices kind {kind!r}")
        value = as_float(value)
        if not 0.0 <= value < float("inf"):
            raise ValueError(
                f"the prefill vector's {LAW_KEY} {kind} coefficient is {value}; a "
                "term is a non-negative duration"
            )
        out[kind] = value
    return out


def rank_seconds(
    seconds_per_byte: dict, copies, start: float, window_s: float, tp: int = 1
):
    """A forward's contention seconds on its TP group over ``[start, start +
    window_s]``: each TP rank ``k`` takes its own copies (``(kind, k, a, b,
    nbytes)``) and an even share of those its group shares (rank None); the
    group pays its largest rank's. Returns ``(seconds, {kind: bytes} of that
    rank)``."""
    end = start + window_s
    own = defaultdict(list)
    for kind, k, a, b, nbytes in copies:
        own[k].append((kind, a, b, nbytes))
    shared = overlap_bytes(own.pop(None, ()), start, end)
    best = None
    for k in range(max(tp, 1)):
        got = overlap_bytes(own.get(k, ()), start, end)
        for kind, v in shared.items():
            got[kind] = got.get(kind, 0.0) + v / max(tp, 1)
        s = contention_s(seconds_per_byte, got)
        if best is None or s > best[0]:
            best = (s, got)
    return best


class Board:
    """An engine's copies in flight, by kind and TP rank, for its forwards:
    each ``(kind, rank, start, end, nbytes)``, rank None for one its TP group
    shares (a write). `snapshot` drops those that ended by `now`."""

    def __init__(self, tracked: tuple[str, ...]) -> None:
        self.tracked = tracked
        self._copies: list[tuple] = []

    def add(self, kind: str, start: float, end: float, nbytes: float, rank=0) -> None:
        if kind in self.tracked and nbytes > 0:
            self._copies.append((kind, rank, float(start), float(end), float(nbytes)))

    def snapshot(self, now: float) -> tuple:
        self._copies = [c for c in self._copies if max(c[3], c[2] + TICK_S) > now]
        return tuple(self._copies)

    def stretch(
        self, kind: str, start: float, end: float, nbytes: float, rank, new_end: float
    ) -> None:
        """A copy `add` took over ``[start, end]`` ends at `new_end` instead:
        a Store load whose window LP fabric answered with an extra
        (`kv.mooncake_store.DeferredLanes`). Forwards dispatched from now on
        spread its bytes over the new interval; one a snapshot already
        dropped as ended comes back while the new end is ahead."""
        if kind not in self.tracked or not nbytes > 0 or new_end == end:
            return
        old = (kind, rank, float(start), float(end), float(nbytes))
        new = old[:3] + (float(new_end), old[4])
        try:
            self._copies[self._copies.index(old)] = new
        except ValueError:
            if new_end > end:
                self._copies.append(new)


_BOARD: Board | None = None


def board(kind: str | None = None) -> Board | None:
    """This process's `Board` when `RUN_ENV` names copy kinds (and `kind` among
    them), else None; built at the first call."""
    global _BOARD
    tracked = run_kinds()
    if not tracked or (kind is not None and kind not in tracked):
        return None
    if _BOARD is None or _BOARD.tracked != tracked:
        _BOARD = Board(tracked)
    return _BOARD


# -- the fit's side: a record's copies --------------------------------------

LOAD_PROF = re.compile(
    r"\[OFFLOAD-LOAD-PROF\] rank=(\d+) req=(\d+) .*?total_bytes=(\d+) .*?total_ms=([\d.]+)"
)


class Intervals:
    """One rank's copies of one kind from a record, sorted by start, in
    seconds from the record's origin: ``(start, end, nbytes, held)``, `held`
    when the engine first held it (a write's request receipt; the start for a
    load)."""

    def __init__(self, kind: str, rows) -> None:
        self.kind = kind
        self.rows = sorted(rows)
        self.starts = [r[0] for r in self.rows]
        self.longest = max(
            (max(r[1], r[0] + TICK_S) - r[0] for r in self.rows), default=0.0
        )

    def held_by(self, start: float, end: float, entry: float) -> list[tuple]:
        """The copies that may overlap ``[start, end]`` and that the engine held
        by `entry`, as `overlap_bytes` takes them."""
        i = bisect.bisect_left(self.starts, start - self.longest)
        j = bisect.bisect_left(self.starts, end)
        return [
            (self.kind, a, b, n) for a, b, n, held in self.rows[i:j] if held <= entry
        ]


def record_copies(directory, tracked: tuple[str, ...]) -> dict:
    """A P record's copies of the `tracked` kinds and its forwards' entries,
    per DP rank: ``{rank: {"entry": {step: seconds}, kind: Intervals}}``, in
    seconds from the record's first stamped entry. Forwards are the lines
    with a batch that are no DP dummy. A kv ``load`` entry that no
    ``[OFFLOAD-LOAD-PROF]`` line joins, and a record above TP 1, refuse."""
    directory = Path(directory)
    steps = directory / "steps"
    files = sorted(steps.glob("dp*[0-9].jsonl"), key=lambda p: int(p.stem[2:]))
    if any(p for p in steps.glob("dp*.tp*.writes.jsonl") if ".tp0." not in p.name):
        raise ValueError(f"{directory}: copy contention is fitted per GPU at TP 1")
    loads = defaultdict(list)
    if "load" in tracked:
        with open(directory / "server.log", errors="replace") as log:
            for line in log:
                if "LOAD-PROF" in line and (m := LOAD_PROF.search(line)):
                    if int(m[1]):
                        raise ValueError(
                            f"{directory}: copy contention is fitted at TP 1"
                        )
                    loads[int(m[2])].append((int(m[3]), float(m[4])))
    lines = {int(p.stem[2:]): p.read_text().splitlines() for p in files}
    lines = {r: [json.loads(x) for x in ls if x.strip()] for r, ls in lines.items()}
    origin = min(
        s["t_enter_ns"] for ls in lines.values() for s in ls if "t_enter_ns" in s
    )

    def sec(ns):
        return (ns - origin) / 1e9

    out, missing = {}, 0
    for rank, ls in lines.items():
        got = {"entry": {}}
        rows = defaultdict(list)
        used = defaultdict(int)
        for s in ls:
            if "t_enter_ns" not in s:
                continue
            if s["batch"] and not s["is_dummy_run"]:
                got["entry"][s["step"]] = sec(s["t_enter_ns"])
            if "load" not in tracked:
                continue
            for kv in s.get("kv", ()):
                if kv[1] != "load":
                    continue
                j = used[kv[0]]
                used[kv[0]] += 1
                if j >= len(loads.get(kv[0], ())):
                    missing += 1
                    continue
                nbytes, ms = loads[kv[0]][j]
                a = sec(s["t_enter_ns"])
                rows["load"].append((a, a + ms / 1e3, nbytes, a))
        if "write" in tracked and (w := steps / f"dp{rank}.tp0.writes.jsonl").exists():
            for line in w.read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                held = sec(d["t_receipt_ns"])
                for a, b, nbytes in d.get("rdma", ()):
                    rows["write"].append((sec(a), sec(b), nbytes, held))
        for kind in tracked:
            got[kind] = Intervals(kind, rows[kind])
        out[rank] = got
    if missing:
        raise ValueError(
            f"{directory}: {missing} kv load entries have no [OFFLOAD-LOAD-PROF] "
            "line to join, so their bytes and lengths are unknown"
        )
    return out


def record_columns(copies: dict, rank: int, step: int, window_s: float) -> dict | None:
    """A record's bytes per kind on `rank`'s forward at `step` over its window
    ``[entry, entry + window_s]`` (`overlap_bytes` over the copies the engine
    held at its entry); None where the rank ran no forward at that step."""
    mine = copies.get(rank)
    entry = None if mine is None else mine["entry"].get(step)
    if entry is None:
        return None
    end = entry + window_s
    held = [
        c
        for k, iv in mine.items()
        if k != "entry"
        for c in iv.held_by(entry, end, entry)
    ]
    return overlap_bytes(held, entry, end)


def fit(steps, tracked: tuple[str, ...]) -> tuple[list[float], dict]:
    """``seconds_per_byte`` for the `tracked` kinds over `steps`, each
    ``(label, [(law price, {kind: bytes}) per rank])``: a >= 0 minimising
    ``sum (label - max_r (price_r + a . bytes_r))^2``, started from the NNLS
    of each step's label less its law-priced rank's price, then L-BFGS-B on
    the max form (its gradient at each step's priced rank). Returns ``(a, how)``."""
    import numpy as np
    from scipy.optimize import minimize, nnls

    width = max(len(r) for _, r in steps)
    P = np.full((len(steps), width), -np.inf)
    X = np.zeros((len(steps), width, len(tracked)))
    y = np.array([label for label, _ in steps], dtype=np.float64)
    for i, (_, ranks) in enumerate(steps):
        for r, (price, got) in enumerate(ranks):
            P[i, r] = price
            # In GB: a well-scaled solve.
            X[i, r] = [got.get(k, 0.0) / 1e9 for k in tracked]
    rows = np.arange(len(steps))
    k = np.argmax(P, axis=1)
    start, _ = nnls(X[rows, k], y - P[rows, k])
    scale = 1e3  # seconds per GB to ms per GB, for the optimiser's tolerance

    def loss(u):
        q = P + X @ (u / scale)
        kk = np.argmax(q, axis=1)
        r = y - q[rows, kk]
        return float(r @ r), -2.0 * (X[rows, kk].T @ r) / scale

    done = minimize(
        loss,
        start * scale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(tracked),
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500},
    )
    best = done.x if loss(done.x)[0] <= loss(start * scale)[0] else start * scale
    how = {
        "objective": "sum (label - max over ranks (law price + a . bytes))^2, a >= 0",
        "steps": len(steps),
        "nnls_start_s_per_gb": [float(v) for v in start],
        "loss_law_s2": loss(np.zeros(len(tracked)))[0],
        "loss_s2": loss(best)[0],
        "converged": bool(done.success),
    }
    return [float(v) / scale / 1e9 for v in best], how
