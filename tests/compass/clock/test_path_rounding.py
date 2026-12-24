# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A message two hops out rounds below its sender's start plus its path.

A sender stamps a message's arrival as its clock plus its channel's
lookahead, and an LP that forwards it, as the router does a decode stream's
``[DONE]`` under a stream bypass, stamps the forward on the arrival it took:
the message reaches its receiver at ``(t + L1) + L2``, which floats can round
below ``t + (L1 + L2)``, the sum a term of the Clock Authority's LBTS, or of a
ceiling's cycle, adds to the sender's start. A grant resting on that sum can
pass the message.

What each group defends:

* **The failing runs.** g1280_3P1D (3P1D, decode lead and stream bypass)
  ended at sim 1051.18 s: a decode frontend stamped a ``[DONE]`` at
  1051.1761531654515, traffic's ceiling rested on that start plus its stream
  hop, 1051.1777142006079, and traffic stepped on its own to
  1051.1777142006076, which the router's forward of that ``[DONE]`` reached.
  g512_4P2D ended alike at 1197.25 s, from a ``[DONE]`` stamped at
  1197.2456008036763 under a router hop in of 8.841 us, and g1280_5P2D, with
  no decode lead, at 1258.43 s, from one stamped at 1258.4245157466053. Those
  runs' decode had four API servers; at one, the decode frontend's own term
  is the same, and the cases here run that.
* **Every path.** For random starts, each term of an LBTS is at or below what
  any path of one or two hops with no delay between brings, hop by hop, and
  every term, one hop's included, leaves off `PATH_SLACK_S`.
* **A return through an LP in TAR** (#4510). A ceiling adds that term to its
  grant ``g``, ``g + ((N[j] - g) + L)``, where the LP sends at ``N[j] + L``;
  with the term's whole lookahead, some of #4510's draws put the ceiling above
  that send.
* **The run file's refusals**, which keep the slack above what a path rounds
  by: a ``bound_s`` past 2**24 s, and a lookahead under twice the slack.
"""

import json
import math
import random

import pytest

from compass.core.clock import NER, TAR, ClockAuthority, LpId
from compass.core.clock.authority import PATH_SLACK_S
from compass.core.clock.channels import ANY, ChannelTable, DecodeLead
from compass.core.clock.registry import LpRegistry
from compass.engines.atom import run as compass_run
from compass.engines.atom.topology import prefill_decode_table

INF = math.inf
#: g1280_3P1D's run file: prefill's ipc_s and the router's hop in, the
#: router's forward cost, and the floor every unstated hop takes.
ROUTER_IN, ROUTER_S, FLOOR = 8.930000000000001e-06, 0.0015, 2.0**-14
#: The decode frontend's clock as it stamped the [DONE] the run ended on.
T = 1051.1761531654515
#: Each failing run's: that clock, and its router hop in (its prefill ipc_s).
FAILED = {
    "g1280_3P1D": (T, ROUTER_IN),
    "g512_4P2D": (1197.2456008036763, 8.841e-06),
    "g1280_5P2D": (1258.4245157466053, ROUTER_IN),
}
TRAFFIC, ROUTER, SENDER = LpId("traffic"), LpId("router"), LpId("frontend-D")
FORWARD = "router->traffic:final"


def _table(lead=True, bypass=True, router_in=ROUTER_IN):
    return prefill_decode_table(
        admission_s=FLOOR,
        ipc_s=router_in,
        stream_s=FLOOR,
        router_s=ROUTER_S,
        kv_write_req_s=1.06e-4,
        decode_ipc=(1.5631e-05, FLOOR),
        router_in_s=router_in,
        stream_bypass=bypass,
        decode_lead=DecodeLead(0.01, 0.002) if lead else None,
    )


@pytest.mark.parametrize("run", sorted(FAILED))
@pytest.mark.parametrize("lead", [True, False], ids=["lead", "no_lead"])
def test_traffic_takes_the_forwarded_done_of_the_failing_run_at_its_arrival(run, lead):
    T, router_in = FAILED[run]
    table = _table(lead, router_in=router_in)
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    final = f"{SENDER.name}->router:final"
    hop_in = T + table.lookahead(final)
    done = hop_in + table.lookahead(FORWARD)
    straight = T + table.lookahead(f"{SENDER.name}->traffic:stream")
    assert done < straight  # the run's numbers: one ulp apart
    for lp in table.registry.ids():
        if lp not in (TRAFFIC, SENDER):
            assert ca.on_request(lp, NER, INF, []) == []
    assert ca.on_request(SENDER, TAR, T, []) == []
    # Traffic waits for a timer between the sender's step and the [DONE]'s
    # arrival: the sender is granted its step, then traffic its timer.
    timer = T + 1e-4
    grants = {lp: (g, r) for lp, g, r in ca.on_request(TRAFFIC, NER, timer, [])}
    assert grants[SENDER][0] == T and grants[TRAFFIC][0] == timer
    ceiling = grants[TRAFFIC][1].ceiling
    # The sender stamps its [DONE], the router forwards it hop by hop.
    (got,) = ca.on_request(SENDER, NER, INF, [(final, 0, hop_in)])
    assert got[:2] == (ROUTER, hop_in)
    assert ca.on_request(ROUTER, NER, INF, [(FORWARD, 0, done)]) == []
    # Traffic's next event is at the [DONE]'s arrival. Below its ceiling it
    # answers that itself, as `LPRuntime.next_event` does, and reports the
    # step with its next request, after the forward was registered: the
    # failing runs ended there (BackdatedEvent). At or past it, it asks.
    if done < ceiling:
        ca.on_request(TRAFFIC, NER, INF, [], steps=[(NER, done, done, 0)])
    ((lp, g, released),) = ca.on_request(TRAFFIC, NER, done, [])
    assert (lp, g, released[FORWARD]) == (TRAFFIC, done, [(0, done)])


def _paths(table, i: LpId):
    """Each path to `i` of one hop, ``(c,)``, or two with no delay at the LP
    between, ``(c, out)``."""
    for c in table.channels_into(i):
        yield (c,)
    for out in table.channels_into(i):
        for c in table.channels_into(out.source):
            if c.source != i and table.reaction_delay(c.name, out.name) == 0.0:
                yield (c, out)


def _term(ca, table, j: LpId, i: LpId, first) -> float:
    """What `ca` adds to `j`'s start, running, for a send on `first` in its
    term of LBTS(`i`)."""
    if j in ca._groups:
        groups = ca._grouped(j, channels=True)
        hs = dict(ca._from_lead[i])[j]
        return next(h for g, h in zip(groups, hs) if first in g)
    declared = {k: d for k, d, _ in ca._from_declared[i]}
    return declared[j] if j in declared else dict(ca._from[i])[j]


@pytest.mark.parametrize("lead, bypass", [(True, True), (True, False), (False, True)])
def test_each_term_is_at_or_below_what_any_path_brings_hop_by_hop(lead, bypass):
    table = _table(lead, bypass)
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    draw = random.Random(20261205)
    starts = [draw.uniform(0.0, 4000.0) for _ in range(300)] + [T]
    checked = 0
    for i in table.registry.ids():
        for path in _paths(table, i):
            j = path[0].source
            if j == i:
                continue
            term = _term(ca, table, j, i, path[0])
            if len(path) == 1:
                assert term <= path[0].lookahead_s - PATH_SLACK_S
            for t in starts:
                arrival = t
                for hop in path:
                    arrival += hop.lookahead_s
                assert t + term <= arrival, (j, i, [c.name for c in path], t)
                checked += 1
    assert checked > 1000


def test_every_term_leaves_off_the_path_slack_one_hop_included():
    table = _table()
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    straight = table.lookahead(f"{SENDER.name}->traffic:stream")
    final = table.channel(f"{SENDER.name}->router:final")
    assert _term(ca, table, SENDER, TRAFFIC, final) == straight - PATH_SLACK_S
    engine = LpId("engine-D")
    output = table.channel(f"{engine.name}->{SENDER.name}:output#dp0")
    assert _term(ca, table, engine, SENDER, output) == (
        output.lookahead_s - PATH_SLACK_S
    )


#: #4510's lookaheads, g1280_3P1D's hops and sums of them.
LOOKAHEADS = (
    0.000106,
    6.103515625e-05,
    8.93e-06,
    1.5631e-05,
    0.00156103515625,
    0.00149107,
    0.00155210515625,
)


def _pair(back: float) -> ClockAuthority:
    """LP a's request to b at `FLOOR`, which b, under a decode lead, answers
    at once on its output to a at `back`; b waits in TAR."""
    a, b = LpId("a"), LpId("b")
    registry = LpRegistry()
    registry.register(a)
    registry.register(b)
    table = ChannelTable(registry)
    table.declare("a->b:request", a, b, FLOOR, "inline")
    table.declare("b->a:output", b, a, back, "inline")
    table.decode_lead = True
    table.mark_reactions(b, {ANY: {ANY: 0.0}})
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    ca._state[b] = TAR
    return ca


def test_a_ceiling_on_a_return_through_an_lp_in_tar_is_at_or_below_its_send():
    a, b = LpId("a"), LpId("b")
    cas = {back: _pair(back) for back in LOOKAHEADS}
    draw = random.Random(20261207)
    above = []
    for _ in range(2_000_000):
        g = draw.uniform(1.0, 4000.0)
        n = g + draw.uniform(-1.0, 1.0)
        back = draw.choice(LOOKAHEADS)
        ca = cas[back]
        ca._nv[b] = n  # b waits in TAR at n
        # b answers a's request at the later of n and its arrival.
        send = max(n + back, (g + FLOOR) + back)
        if g + ca._cycle_of(a, g) > send:  # as `_ceiling_of` adds it
            above.append((g, n, back))
    assert above == []


def test_a_run_file_refuses_a_bound_past_2_24_s(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    monkeypatch.setenv(compass_run.ENV, str(path))
    path.write_text(json.dumps({"bound_s": 2.0**24}))
    assert compass_run.spec()["bound_s"] == 2.0**24
    path.write_text(json.dumps({"bound_s": 2.0**24 + 1.0}))
    with pytest.raises(ValueError, match=r"bound_s is 16777217.0; past 2\*\*24 s"):
        compass_run.spec()


def test_a_run_file_refuses_a_hop_under_twice_the_slack():
    run = {"bound_s": 10.0, "ipc_s": 2 * PATH_SLACK_S}
    compass_run.channel_table(run)
    with pytest.raises(ValueError, match=r"leaves off PATH_SLACK_S"):
        compass_run.channel_table(dict(run, ipc_s=1.5 * PATH_SLACK_S))
