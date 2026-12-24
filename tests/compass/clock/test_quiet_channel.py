# SPDX-License-Identifier: MIT
"""Quiet channels (wuhuikx/LLM-Booster#752): a message its receiver reads at its own next look.

LP fabric's answers are quiet (`compass.engines.atom.kv.fabric.add_fabric`): an engine
reads them where it polls the completions it would have priced itself, so an
engine idling in NER is not granted a quiet arrival; the grant that reaches
past it releases it. An LP with nothing else to wait for is still woken by
one, and the LP's own steps below a ceiling follow the same rule."""

import math

import pytest

from compass.core.clock import NER, ClockAuthority, LpId
from compass.core.runtime import LPRuntime
from compass.engines.atom.topology import add_lmcache, single_engine_table

INF = math.inf
IPC = 2.0**-10
ENGINE, FRONTEND, TRAFFIC, LMCACHE = (
    LpId(n) for n in ("engine", "frontend", "traffic", "lmcache")
)
BACK = "lmcache->engine:transfer#dp0"


def _ca(quiet=True):
    table = single_engine_table(admission_s=IPC, ipc_s=IPC, stream_s=IPC)
    add_lmcache(table, "engine", IPC)
    if quiet:
        table.mark_quiet(BACK)
    ca = ClockAuthority(table)
    for lp in (TRAFFIC, FRONTEND):
        assert ca.on_request(lp, NER, INF, []) == []
    return ca


@pytest.mark.parametrize("quiet", [True, False], ids=["quiet", "loud"])
def test_an_idle_lp_is_not_granted_a_quiet_arrival(quiet):
    """Engine idles to 1.0; lmcache answers at 0.5. Quiet: granted 1.0 with
    the answer released; loud (today's channels): granted 0.5."""
    ca = _ca(quiet)
    assert ca.on_request(ENGINE, NER, 1.0, []) == []  # lmcache still runs
    [(lp, g, released)] = ca.on_request(LMCACHE, NER, INF, [(BACK, 0, 0.5)])
    assert lp == ENGINE and released[BACK] == [(0, 0.5)]
    assert g == (1.0 if quiet else 0.5)


def test_a_quiet_arrival_wakes_an_lp_with_nothing_else_to_wait_for():
    ca = _ca()
    assert ca.on_request(ENGINE, NER, INF, []) == []
    [(lp, g, released)] = ca.on_request(LMCACHE, NER, INF, [(BACK, 0, 0.5)])
    assert (lp, g, released[BACK]) == (ENGINE, 0.5, [(0, 0.5)])


def test_a_loud_arrival_still_ends_the_grant_before_a_quiet_one():
    """The frontend still runs, so nothing is granted at the quiet answer;
    its control message at 0.5 ends the engine's grant there, releasing both."""
    table = single_engine_table(admission_s=IPC, ipc_s=IPC, stream_s=IPC)
    add_lmcache(table, "engine", IPC)
    table.mark_quiet(BACK)
    ca = ClockAuthority(table)
    ctl = "frontend->engine:control#dp0"
    assert ca.on_request(TRAFFIC, NER, INF, []) == []
    assert ca.on_request(ENGINE, NER, 1.0, []) == []
    assert ca.on_request(LMCACHE, NER, INF, [(BACK, 0, 0.25)]) == []
    [(lp, g, released)] = ca.on_request(FRONTEND, NER, INF, [(ctl, 0, 0.5)])
    assert (lp, g) == (ENGINE, 0.5)
    assert released[BACK] == [(0, 0.25)] and released[ctl] == [(0, 0.5)]


def test_an_offering_channel_cannot_be_quiet():
    table = single_engine_table(admission_s=IPC, ipc_s=IPC, stream_s=IPC)
    add_lmcache(table, "engine", IPC, driven=True)
    with pytest.raises(ValueError, match="offering"):
        table.mark_quiet("lmcache->engine:lookup#dp0")


class _Conn:
    pass


def test_an_own_step_below_the_ceiling_passes_a_quiet_message_sent_ahead():
    """With a ceiling, a message sent ahead on a quiet channel is walked when
    the owner steps past it, not stepped to; nothing else waiting, it is."""
    table = single_engine_table(admission_s=IPC, ipc_s=IPC, stream_s=IPC)
    add_lmcache(table, "engine", IPC)
    table.mark_quiet(BACK)
    rt = LPRuntime(ENGINE, table, _Conn())
    rt.in_run, rt.ceiling = True, 2.0
    rt.ahead = [(0.5, BACK, 0)]
    assert rt.next_event(1.0) == 1.0 and rt.released[BACK] == {0}
    rt.ahead, rt.now = [(1.5, BACK, 1)], 1.0
    assert rt.next_event(INF) == 1.5
