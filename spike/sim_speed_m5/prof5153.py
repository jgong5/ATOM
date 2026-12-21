# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""prof5153.py DIR PID START END [TOP] [MATCH]: the main-thread cProfile of process PID, whose
snapshots ``_prof5153`` wrote under DIR, over [START, END] (``HH:MM:SS`` UTC on the snapshots'
day, or unix seconds): the latest snapshot at or before START and the earliest at or after END
(their times printed), differenced. Prints the top TOP (default 40) functions by self time and
by total time, with calls and microseconds a call; MATCH keeps keys containing it (a second
listing)."""

import datetime as dt
import glob
import os
import pickle
import sys


def _when(s: str, day: dt.date) -> float:
    if ":" not in s:
        return float(s)
    h, m, sec = s.split(":")
    t = dt.datetime.combine(day, dt.time(int(h), int(m)), tzinfo=dt.timezone.utc)
    return t.timestamp() + float(sec)


def main() -> None:
    d, pid, a, b = sys.argv[1:5]
    top = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    match = sys.argv[6] if len(sys.argv) > 6 else None
    snaps = sorted(
        (float(os.path.basename(p).split(".", 1)[1][:-4]), p) for p in glob.glob(os.path.join(d, f"{pid}.*.pkl"))
    )
    if not snaps:
        raise SystemExit("no snapshots")
    day = dt.datetime.fromtimestamp(snaps[0][0], dt.timezone.utc).date()
    ta, tb = _when(a, day), _when(b, day)
    before = [s for s in snaps if s[0] <= ta] or snaps[:1]
    after = [s for s in snaps if s[0] >= tb] or snaps[-1:]
    s0, s1 = before[-1], after[0]
    p0 = pickle.load(open(s0[1], "rb"))["stats"]
    p1 = pickle.load(open(s1[1], "rb"))["stats"]
    span = s1[0] - s0[0]
    rows = []
    for k, (c, tt, it) in p1.items():
        c0, tt0, it0 = p0.get(k, (0, 0.0, 0.0))
        if c - c0 > 0 or it - it0 > 1e-9:
            rows.append((k, c - c0, tt - tt0, it - it0))
    self_sum = sum(r[3] for r in rows)
    fmt = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%H:%M:%S")
    print(f"snapshots {fmt(s0[0])} .. {fmt(s1[0])} ({span:.1f} s wall); self time summed {self_sum:.1f} s")

    def table(title, key, rs):
        print(f"\n{title}")
        print(f"{'self_s':>9} {'share':>6} {'total_s':>9} {'calls':>10} {'us/call':>8}  function")
        for k, c, tt, it in sorted(rs, key=key, reverse=True)[:top]:
            print(f"{it:9.2f} {it / self_sum:6.1%} {tt:9.2f} {c:10d} {1e6 * it / max(c, 1):8.1f}  {k}")

    groups = {}
    for k, c, tt, it in rows:
        g = k.rsplit(":", 2)[0]
        if g == "~":  # a C function: by its name's owner
            g = k
        s = groups.setdefault(g, [0, 0.0])
        s[0] += c
        s[1] += it
    print("\nby file (self time; a C function on its own)")
    for g, (c, it) in sorted(groups.items(), key=lambda x: -x[1][1])[:top]:
        print(f"{it:9.2f} {it / self_sum:6.1%} {c:12d}  {g}")
    table("by self time", lambda r: r[3], rows)
    table("by total time (inclusive; a coroutine's per resume)", lambda r: r[2], rows)
    if match:
        table(f"keys containing {match!r}, by self time", lambda r: r[3], [r for r in rows if match in r[0]])


if __name__ == "__main__":
    main()
