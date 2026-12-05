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

* **The failing runs.** g1280_3P1D (3P1D, decode at four API servers, decode
  lead and stream bypass) ended at sim 1051.18 s: a decode frontend stamped a
  ``[DONE]`` at 1051.1761531654515, traffic's ceiling rested on that start
  plus its stream hop, 1051.1777142006079, and traffic stepped on its own to
  1051.1777142006076, which the router's forward of that ``[DONE]`` reached.
  g512_4P2D ended alike at 1197.25 s, from a ``[DONE]`` stamped at
  1197.2456008036763 under a router hop in of 8.841 us, and g1280_5P2D, with
  no decode lead, at 1258.43 s, from one stamped at 1258.4245157466053. At one
  API server, the decode frontend's own term is the same.
* **Every path.** For random starts, each term of an LBTS is at or below what
  any path of one or two hops with no delay between brings, hop by hop, and a
  single hop's term is its lookahead, as before.
"""

import math
import random

import pytest

from atom.compass.clock import NER, TAR, ClockAuthority, LpId
from atom.compass.clock.authority import PATH_SLACK_S
from atom.compass.clock.channels import DecodeLead, prefill_decode_table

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
TRAFFIC, ROUTER = LpId("traffic"), LpId("router")


def _table(api_servers=1, lead=True, bypass=True, router_in=ROUTER_IN):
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
        decode_api_servers=api_servers,
    )


def _sender(api_servers: int) -> LpId:
    return LpId("frontend-D" if api_servers == 1 else "frontend-D-w1")


@pytest.mark.parametrize("run", sorted(FAILED))
@pytest.mark.parametrize("api_servers", [1, 4])
@pytest.mark.parametrize("lead", [True, False], ids=["lead", "no_lead"])
def test_traffic_s_ceiling_stops_at_the_forwarded_done_of_the_failing_run(
    api_servers, run, lead
):
    T, router_in = FAILED[run]
    table = _table(api_servers, lead, router_in=router_in)
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    sender = _sender(api_servers)
    final = f"{sender.name}->router:final"
    hop_in = T + table.lookahead(final)
    done = hop_in + table.lookahead("router->traffic:final")
    straight = T + table.lookahead(f"{sender.name}->traffic:stream")
    assert done < straight  # the run's numbers: one ulp apart
    for lp in table.registry.ids():
        if lp not in (TRAFFIC, sender):
            assert ca.on_request(lp, NER, INF, []) == []
    assert ca.on_request(sender, TAR, T, []) == []
    # Traffic waits for a timer between the sender's step and the [DONE]'s
    # arrival: the sender is granted its step, then traffic its timer.
    timer = T + 1e-4
    grants = {lp: (g, r) for lp, g, r in ca.on_request(TRAFFIC, NER, timer, [])}
    assert grants[sender][0] == T and grants[TRAFFIC][0] == timer
    ceiling = grants[TRAFFIC][1].ceiling
    # The sender stamps its [DONE], the router forwards it hop by hop.
    (got,) = ca.on_request(sender, NER, INF, [(final, 0, hop_in)])
    assert got[:2] == (ROUTER, hop_in)
    assert ca.on_request(ROUTER, NER, INF, [("router->traffic:final", 0, done)]) == []
    # Below its ceiling traffic answers its own next event: one at the
    # [DONE]'s arrival, stepped to before the forward was registered, was
    # past it, and the run ended (BackdatedEvent).
    assert ceiling <= done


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


@pytest.mark.parametrize(
    "api_servers, lead, bypass",
    [(1, True, True), (4, True, True), (4, True, False), (4, False, True)],
)
def test_each_term_is_at_or_below_what_any_path_brings_hop_by_hop(
    api_servers, lead, bypass
):
    table = _table(api_servers, lead, bypass)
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
                # One hop: the sender adds its lookahead as the term does.
                assert term <= path[0].lookahead_s
            for t in starts:
                arrival = t
                for hop in path:
                    arrival += hop.lookahead_s
                assert t + term <= arrival, (j, i, [c.name for c in path], t)
                checked += 1
    assert checked > 1000


def test_a_two_hop_term_leaves_off_the_path_slack_and_one_hop_none():
    table = _table(4)
    ca = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    w1 = _sender(4)
    straight = table.lookahead("frontend-D-w1->traffic:stream")
    final = f"{w1.name}->router:final"
    assert _term(ca, table, w1, TRAFFIC, table.channel(final)) == pytest.approx(
        straight - PATH_SLACK_S, abs=0.0
    )
    hub = LpId("frontend-D")
    add = table.channel("frontend-D-w1->frontend-D:add")
    assert _term(ca, table, w1, hub, add) == add.lookahead_s
