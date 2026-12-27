# SPDX-License-Identifier: MIT
"""``COMPASS_KV_HELPER_HOST=1`` (opt-in; unset or 0, nothing changes; #3720): a serving P stage's send workers' host
time under contention.

On MiniMax-M3.1's CAL records a send worker's host time grows with the helpers of its stage that are in service and NOT inside
an RDMA call (against placebo runs): the first staging slot's gather launch loop (``_write_staging_slot``'s ``gather_units``
per region, under the GIL) of a 1-call write 7 -> 31 ms, the gap between calls at a fixed number of writes in service (more
writes in Python, fewer on the wire: longer gaps), and the write's tail after its last call -- the final LANDING_READY send and
``stream.synchronize`` (A), then the write-done sends under ``_notify_sockets_lock`` (B) -- 0.2 -> 4-5 ms each. The
fair-share NIC (`transfer.NicPS`) already prices the calls themselves; the host launch laws price the main thread's
wait. This prices the helpers' own wall, by

    m = the stage's write tasks in service (`transfer.settle_ps`'s tasks, the pool's cap) - the stage's calls on the wire,

the write itself included (>= 1), from CAL tables and a CAL refit read from the ``helper_host`` object of the call law's file
(``COMPASS_KV_CALL_LAW``):

- a write's first call posts ``head_excess_s[size][bin(m)]`` later than the serve model's head (its host share at m 1-2
  replaced by the CAL host head at m), m read at its ask;
- a call that leaves bytes asks the next after ``gap_m_g0_s + gap_m_g1_s x (c1 m + c2 m^2) / K`` (the base law's K / c1 / c2),
  m read at its end, REPLACING `transfer.CallLaw.gap` of the writes in service;
- a write whose last call ends at e tells decode at ``e + tail_a_s`` and frees its worker (ends) at ``e + tail_a_s +
  tail_b_s``, m read at e.

Sizes by the write's calls (1 / 2-8 / 9+); m bins ``m_bins``. ``m_fixed`` (a placebo control): every lookup at a fixed m per
kind (head / tail / gap), no contention. Refused without `connector.SERIAL_SLOTS`, `transfer.CALL_GAP` and
`transfer.CALL_NIC_PS` (whose calls on the wire it reads). Nothing here imports the engine."""

from __future__ import annotations

import json

from compass.core.switches import switch_on
from compass.cost.json_file import finite

HELPER_HOST = "COMPASS_KV_HELPER_HOST"
SIZES = ("1", "2-8", "9+")
KINDS = ("head", "tail", "gap")


def helper_host_on() -> bool:
    """`HELPER_HOST` set to 1 (`compass.core.switches.switch_on`)."""
    return switch_on(HELPER_HOST)


def size_of(calls: int) -> str:
    """A write's size class by its calls."""
    return "1" if calls <= 1 else ("2-8" if calls <= 8 else "9+")


class HelperHost:
    """The ``helper_host`` law: tables by size x m bin and the gap's refit on m (seconds)."""

    def __init__(self, doc: dict, law: dict) -> None:
        bins = doc.get("m_bins")
        if not isinstance(bins, list) or not bins or any(len(b) != 2 or b[0] > b[1] for b in bins):
            raise ValueError("helper_host: m_bins must be a list of [lo, hi] pairs")
        if bins[0][0] != 1 or any(bins[i + 1][0] != bins[i][1] + 1 for i in range(len(bins) - 1)):
            raise ValueError("helper_host: m_bins must tile 1, 2, ... without a hole")
        if not all(finite(b[1]) for b in bins):
            raise ValueError("helper_host: m_bins must end at a finite m")
        self.bins = [tuple(int(x) for x in b) for b in bins]
        self.tabs = {}
        for name in ("head_excess_s", "tail_a_s", "tail_b_s"):
            t = doc.get(name)
            if not isinstance(t, dict) or set(t) != set(SIZES):
                raise ValueError(f"helper_host: {name} must state sizes {SIZES}")
            for s in SIZES:
                row = t[s]
                if len(row) != len(self.bins) or not all(isinstance(v, (int, float)) and finite(v) for v in row):
                    raise ValueError(f"helper_host: {name}[{s}] must hold {len(self.bins)} finite seconds")
                if name != "head_excess_s" and min(row) < 0:
                    raise ValueError(f"helper_host: {name}[{s}] must not be negative")
            self.tabs[name] = {s: [float(v) for v in t[s]] for s in SIZES}
        for name in ("gap_m_g0_s", "gap_m_g1_s"):
            v = doc.get(name)
            if not isinstance(v, (int, float)) or not finite(v) or v < 0:
                raise ValueError(f"helper_host: {name} must be a finite second >= 0")
        self.g0, self.g1 = float(doc["gap_m_g0_s"]), float(doc["gap_m_g1_s"])
        self.k, self.c1, self.c2 = float(law["gap_k_s"]), float(law["gap_c1_s"]), float(law["gap_c2_s"])
        if self.k <= 0:
            raise ValueError("helper_host: the base law's gap_k_s must be positive")
        mf = doc.get("m_fixed")
        if mf is not None and (not isinstance(mf, dict) or set(mf) != set(KINDS)
                               or not all(isinstance(v, (int, float)) and finite(v) and v >= 1 for v in mf.values())):
            raise ValueError(f"helper_host: m_fixed must be None or {{{', '.join(KINDS)}}} each >= 1")
        self.m_fixed = None if mf is None else {k: float(v) for k, v in mf.items()}

    @classmethod
    def load(cls, path: str) -> HelperHost:
        """The ``helper_host`` object of the call law's file at `path` (with its ``law``'s K / c1 / c2)."""
        with open(path) as f:
            return cls.from_doc(json.load(f), path)

    @classmethod
    def from_doc(cls, doc, where: str) -> HelperHost:
        """The ``helper_host`` object of `doc`, a call law file's content, as `load` reads it; `where` names it in a
        refusal (the file, or the run file's ``kv_call_law``: `transfer.least_notice_s`)."""
        hh = doc.get("helper_host") if isinstance(doc, dict) else None
        if not isinstance(hh, dict):
            raise ValueError(  # noqa: TRY004 - a refusal of a law
                f"{where} holds no 'helper_host' object: {HELPER_HOST}=1 reads its tables there"
            )
        return cls(hh, doc.get("law") or {})

    def _m(self, kind: str, m: float) -> float:
        return self.m_fixed[kind] if self.m_fixed is not None else m

    def bin(self, m: float) -> int:
        """The bin of m (rounded; below the first bin -> the first, above the last -> the last)."""
        x = int(round(m))
        for i, (a, b) in enumerate(self.bins):
            if x <= b:
                return i if x >= a else 0
        return len(self.bins) - 1

    def head(self, calls: int, m: float) -> float:
        """The first call's extra host head (s) of a write of `calls` calls at `m`."""
        return self.tabs["head_excess_s"][size_of(calls)][self.bin(self._m("head", m))]

    def tail(self, calls: int, m: float) -> tuple:
        """``(A, B)`` (s): the write-done leaves A after the last call's end, the worker frees B after that."""
        i, s = self.bin(self._m("tail", m)), size_of(calls)
        return self.tabs["tail_a_s"][s][i], self.tabs["tail_b_s"][s][i]

    def gap(self, m: float) -> float:
        """The per-call gap (s) at `m` (the base law's shape, the refit's g0 / g1)."""
        x = self._m("gap", m)
        return self.g0 + self.g1 * (self.c1 * x + self.c2 * x * x) / self.k

    def least(self, name: str, calls: int | None = None) -> float:
        """``serve_lead`` (D3.9 decision 3): the least of table `name` (``head_excess_s``, ``tail_a_s``) over every m
        bin, at a write of `calls` calls or, with None, at every size (`transfer.serve_least_notice_s`). Every m a
        lookup reads falls in a bin, `m_fixed`'s too. The least gap is `gap` at m 1: m is at least 1 where it is read
        (`transfer.settle_ps`), and the gap rises with m (g1, the base law's c1 and c2 at least 0)."""
        rows = self.tabs[name]
        return min(rows[size_of(calls)]) if calls is not None else min(min(rows[s]) for s in SIZES)

    def __repr__(self) -> str:
        return f"HelperHost(m_fixed={self.m_fixed!r}, g0={self.g0!r}, g1={self.g1!r}, bins={self.bins!r})"
