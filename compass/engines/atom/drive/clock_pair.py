# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A deployment's clock pairs read back for a run's split
(compass/engines/atom/report/split.py), as `compass.tools.drive.clock_pair`
writes them: `Offsets`, the offset at an instant of that node's clock,
piecewise linear between its pairs and the nearest pair's outside them.
"""

import bisect
import json

#: Where a deployment keeps its pairs (`deploy.sh` record).
FILE = "clock_pairs.jsonl"


class Offsets:
    """A node's pairs, as FILE holds them: its offset, that node's clock less
    this one's, at an instant of that node's clock, in seconds."""

    def __init__(self, rows: list):
        """`rows`, each ``(mono_ns, offset_ns, error_ns)``. Each pair is an
        instant of that node's clock, its `mono_ns` plus its `offset_ns`; of
        two at or out of that order, as only an exchange's error can put them,
        the one of smaller error is kept."""
        kept = []
        for row in sorted(rows):
            if kept and row[0] + row[1] <= kept[-1][0] + kept[-1][1]:
                if row[2] < kept[-1][2]:
                    kept[-1] = row
                continue
            kept.append(row)
        self.rows = kept
        self._there = [(m + o) * 1e-9 for m, o, _ in kept]

    def at(self, there_s: float) -> tuple[float, float]:
        """The offset at `there_s` on that node's clock and its error, in
        seconds: linear between the pairs either side, whose larger error it
        takes, and the nearest pair's outside them. Its offset is linear in
        this node's clock between two pairs, as c2verify's c2split.py takes
        it, and so in that node's too, between the same two instants."""
        k = bisect.bisect_right(self._there, there_s)
        if k in (0, len(self.rows)):
            _, offset, error = self.rows[min(k, len(self.rows) - 1)]
            return offset * 1e-9, error * 1e-9
        (_, a, ea), (_, b, eb) = self.rows[k - 1], self.rows[k]
        x0, x1 = self._there[k - 1], self._there[k]
        offset = a * 1e-9 + (there_s - x0) / (x1 - x0) * (b - a) * 1e-9
        return offset, max(ea, eb) * 1e-9


def read(path) -> dict:
    """The pairs in the file at `path`, an `Offsets` a node."""
    rows = {}
    with open(path, "rb") as lines:
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                held = json.loads(line)
                row = (held["mono_ns"], held["offset_ns"], held["error_ns"])
                name = held["node"]
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path} line {n} is no clock pair: {error}")
            rows.setdefault(name, []).append(row)
    return {name: Offsets(held) for name, held in rows.items()}
