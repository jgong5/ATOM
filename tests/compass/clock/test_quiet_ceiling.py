# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ceiling stops at a quiet arrival, as it stops at an offering one.

A quiet message (LP fabric's answers, the Store's failed-call answers) is read
at its receiver's own next look, so an LP never steps to its arrival unless
nothing else would wake it. Sent ahead of an LP that answers its own calls
below a ceiling (an engine with no DP members: a TP decode, one DP rank), it
could strand the LP: with its next own event (a daemon deadline, a target) at
or past the ceiling, the owner may not step there on its own, and an NER with
a message sent ahead unreached is refused, on its side and the authority's.
That stopped the c32 recipe's D TP8 under LP fabric at its first KV writes:
``engine-D: next_event with messages sent ahead unreached: [(4.65,
'fabric->engine-D:kv#dp0', 4)]``.

So no quiet message goes ahead: the ceiling stops at the earliest one, it
stays registered, and the grant that reaches past it releases it, as without a
ceiling. An LP with members takes no ceiling of this kind (its rounds release
its messages), and an LP that did not ask for messages ahead already had its
ceiling at its earliest registered arrival, so neither changes.
"""

import math

from atom.compass.clock import NER, TAR, ClockAuthority, LpId, single_engine_table
from atom.compass.clock.channels import add_lmcache
from atom.utils.clock import LPRuntime

INF = math.inf
IPC = 1.0
ENGINE, FRONTEND = LpId("engine"), LpId("frontend")
TRAFFIC, LMCACHE = LpId("traffic"), LpId("lmcache")
BACK = "lmcache->engine:transfer#dp0"  # quiet
LOUD = "lmcache->engine:transfer#dp1"  # not quiet; inline, so no handler thread


def _table():
    table = single_engine_table(admission_s=IPC, ipc_s=IPC, stream_s=IPC, dp=2)
    add_lmcache(table, "engine", IPC, dp=2)
    table.mark_quiet(BACK)
    return table


def _ca(ceilings=True):
    """The frontend in TAR(5.0); lmcache's answer on a loud channel arrives at
    1.25, its answer on the quiet one at 1.5."""
    table = _table()
    ca = ClockAuthority(table, ceilings=ceilings)
    assert ca.on_request(TRAFFIC, NER, INF, []) == []
    assert ca.on_request(LMCACHE, NER, INF, [(LOUD, 0, 1.25), (BACK, 0, 1.5)]) == []
    assert ca.on_request(FRONTEND, TAR, 5.0, []) == []
    return table, ca


class _AuthorityConn:
    """The engine's connection, straight into the authority: a request's
    reply, when due at once, is the next `recv`."""

    member = None

    def __init__(self, ca):
        self.ca, self.replies = ca, []

    def send(self, msg):
        kind, t, log, t_daemon, *extra = msg
        steps, ahead = (extra[0], extra[1]) if extra else ((), False)
        for to, g, released in self.ca.on_request(
            ENGINE, kind, t, log, t_daemon, steps=steps, ahead=ahead
        ):
            if to == ENGINE:
                self.replies.append((g, released))

    def recv(self):
        return self.replies.pop(0)


def test_no_quiet_arrival_is_sent_ahead_of_an_lp_that_asks_for_messages_ahead():
    """The engine asks ahead and is granted the loud answer at 1.25: the
    quiet answer at 1.5 stays registered and the ceiling stops at it."""
    _, ca = _ca()
    [(lp, g, released)] = ca.on_request(ENGINE, NER, INF, [], ahead=True)
    assert (lp, g) == (ENGINE, 1.25)
    assert released[LOUD] == [(0, 1.25)] and not released[BACK]
    assert released.ceiling == 1.5
    # Its next NER is not refused, and its grant releases the answer as an
    # authority without ceilings grants it: at the daemon deadline 4.0.
    [(lp, g, released)] = ca.on_request(ENGINE, NER, INF, [], 4.0, ahead=True)
    assert (lp, g, released[BACK]) == (ENGINE, 4.0, [(0, 1.5)])


def test_without_ahead_the_ceiling_already_stopped_at_the_quiet_arrival():
    _, ca = _ca()
    [(lp, g, released)] = ca.on_request(ENGINE, NER, INF, [])
    assert (lp, g, released.ceiling) == (ENGINE, 1.25, 1.5)
    assert not released[BACK]


def _engine_steps(ceilings):
    """The engine's runtime on the authority: a first own target 0.5 (its
    grant carries a ceiling, so it asks ahead from then on), an idle NER, then
    an idle NER with a daemon deadline at 4.0 past the ceiling."""
    table, ca = _ca(ceilings)
    rt = LPRuntime(ENGINE, table, _AuthorityConn(ca))
    rt.in_run = True
    got = [rt.next_event(0.5), rt.next_event(INF)]
    got.append(rt.next_event(INF, 4.0))
    return got, rt


def test_an_engine_with_a_daemon_deadline_past_its_ceiling_is_not_stranded():
    """The repro: before, the answer went ahead with the grant to 1.25, the
    ceiling stayed at the cycle (3.25), and `next_event(inf, 4.0)` raised
    "next_event with messages sent ahead unreached"."""
    got, rt = _engine_steps(ceilings=True)
    assert got == [0.5, 1.25, 4.0]
    assert rt.released[BACK] == {0} and rt.released[LOUD] == {0}
    assert not rt.ahead and not rt.refusals


def test_the_engine_steps_as_it_does_without_ceilings():
    with_ceilings, rt = _engine_steps(ceilings=True)
    without, plain = _engine_steps(ceilings=False)
    assert with_ceilings == without
    assert rt.released == plain.released
