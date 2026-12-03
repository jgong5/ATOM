# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`LPRuntime`'s grant intake against the one it replaced, on generated runs.

`OldIntake` keeps the intake as it was before #4418: each grant sorted every
message, tested every wake per message and scanned every frame held back. Both
runtimes take one generated sequence of frame reads, grants (ceilings and
messages sent ahead among them) and own steps, and must agree after each one:
the clock, every release and handling count, the messages kept ahead, the order
of wakes and offered sends, and the straggler or refusal that ends a run.
"""

import math
import random

import pytest

from atom.compass.clock import LpId, Released, single_engine_table
from atom.compass.clock.channels import ReceiveMode
from atom.utils.clock import LPRuntime

FRONTEND = LpId("frontend")
HTTP = "traffic->frontend:http"
OUT0, OUT1 = "engine->frontend:output#dp0", "engine->frontend:output#dp1"
INTO = (HTTP, OUT0, OUT1)


class OldIntake(LPRuntime):
    """The intake before #4418, verbatim but for its stall diagnostic, which
    these runs never reach: every thread message is handled as it is woken."""

    def _grant(self, G, released):
        ceiling = getattr(released, "ceiling", None)
        below = -math.inf if ceiling is None else ceiling
        offering = self.table.offering
        self.woken = any(msgs and offering(ch) for ch, msgs in released.items())
        if self.member is None:
            self.ceiling = below
        else:
            self.owed_ceiling = below
        if ceiling is None and not self.ahead:
            self._step_through(G, released)
            return
        if any(a > G for a, _, _ in self.ahead):
            self._refuse(f"a grant to {G} short of messages sent ahead: {self.ahead}")
        walk = {
            ch: [(s, a) for s, a in msgs if a <= G] for ch, msgs in released.items()
        }
        for a, ch, seq in self.ahead:
            walk.setdefault(ch, []).append((seq, a))
        self.ahead = sorted(
            (a, ch, s) for ch, msgs in released.items() for s, a in msgs if a > G
        )
        self.asks_ahead |= ceiling is not None and self.member is None
        self._step_through(G, walk)

    def _step_through(self, G, released):
        order = sorted((a, ch, seq) for ch, msgs in released.items() for seq, a in msgs)
        with self.lock:
            for a, ch, seq in order:
                self.now = max(self.now, a)
                if seq not in self.released[ch]:
                    self.released[ch].add(seq)
                    if seq not in self.arrived[ch]:
                        self.unread[ch].add(seq)
                    if seq not in self.handled[ch]:
                        self.unhandled[ch] += 1
                self.unreleased.pop((ch, seq), None)
                for w in self.wakes.values():
                    if w.channels is None or ch in w.channels:
                        w.set()
                if self.table.recv_mode(ch) is ReceiveMode.INLINE:
                    continue
                while seq not in self.handled[ch]:
                    self.cv.wait(self.diag_s)
                self._make_offers()
            if G == math.inf:
                self.before_inf = self.now
            self.now = G
            late = [(a, ch, s) for (ch, s), a in self.unreleased.items() if a < G]
            if late:
                self._straggler(*min(late))


class Wake:
    """A receiving thread's wake, as the release loop sees it. A handler's set
    handles every released message on its channels at once and offers a send."""

    def __init__(self, rt, name, channels, log, handles=False):
        self.rt, self.name, self.channels, self.log = rt, name, channels, log
        self.handles = handles

    def set(self):
        rt = self.rt
        self.log.append((self.name, rt.now))
        if self.handles:
            for ch in sorted(self.channels):
                for seq in sorted(rt.released[ch] - rt.handled[ch]):
                    rt.count_done_locked(ch, seq)
            rt.offers.append(lambda: self.log.append(("sent", self.name, rt.now)))


class Conn:
    def __init__(self, member):
        self.member = member


def _runtime(cls, member):
    table = single_engine_table(admission_s=0.5, ipc_s=0.25, stream_s=0.25, dp=2)
    table.mark_offering(OUT1)
    rt, log = cls(FRONTEND, table, Conn(member)), []
    for name, channels, handles in [
        ("all", None, False),
        ("handler", frozenset({OUT0, OUT1}), True),
        ("reader", frozenset({HTTP}), True),
        ("owner", frozenset(), False),
    ]:
        w = Wake(rt, name, channels, log, handles)
        rt.wakes[w] = w
    return rt, log


def _ops(seed, member):
    """A run's reads, grants and own steps, as the authority and the sockets
    would hand them over; now and then a frame is never released (a straggler)
    or a grant falls short of what was sent ahead (a refusal)."""
    r = random.Random(seed)
    now, ceiling, seq, pending, ahead, unread = 0.0, -math.inf, {}, {}, [], []
    ops = []
    for _ in range(r.randint(5, 40)):
        for ch in INTO:
            for _ in range(r.choice([0, 0, 1, 1, 2, 3])):
                s = seq[ch] = seq.get(ch, -1) + 1
                pending[ch, s] = now + r.choice([0.0, 0.25, 0.5, 1.0, 1.5, 2.0])
                unread.append((ch, s, pending[ch, s]))
        r.shuffle(unread)
        while unread and r.random() < 0.4:
            ops.append(("read", unread.pop()))
        if ahead and now < ceiling and r.random() < 0.3:
            now = r.choice([now, (now + ceiling) / 2])
            ops.append(("own", now))
            ahead = [m for m in ahead if m[0] > now]
            continue
        G = now + r.choice([0.0, 0.25, 0.5, 1.0])
        if ahead and r.random() < 0.05:
            G = max(now, ahead[-1][0] - 0.25)
        above = G + r.choice([0.5, 1.0]) if r.random() < 0.5 else None
        released = Released({ch: [] for ch in INTO})
        released.ceiling = above
        for (ch, s), a in list(pending.items()):
            if (a <= G or (above and a < above)) and r.random() > 0.03:
                released[ch].append((s, a))
                del pending[ch, s]
        ops.append(("grant", G, released))
        ahead = sorted(ahead + [(a, ch, s) for ch, m in released.items() for s, a in m])
        ahead = [m for m in ahead if m[0] > G] if above else []
        now, ceiling = G, -math.inf if above is None else above
    left = Released(
        {ch: [(s, a) for (c, s), a in pending.items() if c == ch] for ch in INTO}
    )
    ops.append(("grant", math.inf, left))
    return ops


def _state(rt, log):
    sets = ("released", "arrived", "handled", "unread")
    return (
        (rt.now, rt.before_inf, rt.ceiling, rt.owed_ceiling, rt.asks_ahead, rt.woken),
        [{ch: sorted(s) for ch, s in getattr(rt, name).items()} for name in sets],
        (dict(rt.unhandled), dict(rt.unreleased), list(rt.ahead), list(rt.steps)),
        (list(log), len(rt.offers), list(rt.refusals)),
    )


def _apply(rt, op):
    try:
        if op[0] == "read":
            ch, seq, arrival = op[1]
            rt.check_arrival(ch, arrival, seq)
        elif op[0] == "own":
            rt._own_step("NER", op[1], op[1])
        else:
            rt._grant(op[1], op[2])
    except Exception as e:  # noqa: BLE001 - both runtimes must end alike
        return f"{type(e).__name__}: {e}"
    return None


@pytest.mark.parametrize("member", [None, "dp0"])
def test_the_intake_leaves_the_state_the_old_one_left_after_every_grant(member):
    seen = {"refused": 0, "straggler": 0, "ahead": 0, "own": 0, "sent": 0, "inf": 0}
    for seed in range(300):
        old, old_log = _runtime(OldIntake, member)
        new, new_log = _runtime(LPRuntime, member)
        for k, op in enumerate(_ops(seed, member)):
            ended = _apply(old, op)
            assert _apply(new, op) == ended, (seed, k, op)
            assert _state(new, new_log) == _state(old, old_log), (seed, k, op)
            seen["ahead"] += bool(old.ahead)
            seen["own"] += op[0] == "own"
            if ended:
                seen["refused" if "short of" in ended else "straggler"] += 1
                break
        seen["sent"] += sum(e[0] == "sent" for e in old_log)
        seen["inf"] += old.before_inf is not None
    # The runs reach every path the intake has.
    assert all(seen.values()), seen
