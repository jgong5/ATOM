# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`compass.core.clock.pd`: the relay and the dual prefill-decode table, each
DP rank its own LP, against rows written out here."""

import pytest

from compass.core.clock.channels import ChannelTable
from compass.core.clock.identity import LpId
from compass.core.clock.pd import ROUTER_REACTIONS, prefill_decode_rows
from compass.core.clock.registry import LpRegistry

#: Exact in binary, so a hop out is exactly its path less the hop in.
HOPS = {
    "admission_s": 0.25,
    "stream_s": 0.5,
    "router_s": 2.0,
    "router_in_s": 0.5,
    "kv_write_req_s": 0.125,
}

#: channel -> its lookahead and receive mode.
RELAY = {
    "traffic->router:http": (0.5, "thread"),
    "router->frontend-P:http": (1.75, "inline"),
    "frontend-D->router:stream": (0.5, "thread"),
    "router->traffic:stream": (2.0, "inline"),
    "frontend-P->router:relay": (0.5, "thread"),
    "router->frontend-D:relay": (1.5, "inline"),
    "frontend-P->router:answer": (0.5, "thread"),
    "router->traffic:answer": (2.0, "inline"),
}
DUAL = {
    "traffic->router:http": (0.5, "thread"),
    "router->frontend-P:http": (1.75, "inline"),
    "router->frontend-D:http": (1.75, "inline"),
    "frontend-D->router:stream": (0.5, "thread"),
    "router->traffic:stream": (2.0, "inline"),
    "frontend-P->router:relay": (0.5, "thread"),
    "frontend-P->router:answer": (0.5, "thread"),
    "router->traffic:answer": (2.0, "inline"),
}
#: channel into LP ``router`` -> the channels out a message on it provokes.
RELAY_REACTIONS = {
    "traffic->router:http": {"router->frontend-P:http", "router->frontend-D:relay"},
    "frontend-D->router:stream": {"router->traffic:stream"},
    "frontend-P->router:relay": {"router->frontend-D:relay"},
    "frontend-P->router:answer": {"router->traffic:answer"},
}
DUAL_REACTIONS = {
    "traffic->router:http": {"router->frontend-P:http", "router->frontend-D:http"},
    "frontend-D->router:stream": {"router->traffic:stream"},
    "frontend-P->router:relay": set(),
    "frontend-P->router:answer": {"router->traffic:answer"},
}

#: The KV channels of the relay table, a notice from decode to prefill, by the
#: LPs of the prefill and the decode ranks.
RELAY_KV = {
    (("engine-P",), ("engine-D",)): ["engine-D->engine-P:kv_read_done"],
    (("engine-dp0-P", "engine-dp1-P"), ("engine-dp0-D", "engine-dp1-D")): [
        "engine-dp0-D->engine-dp0-P:kv_read_done#dp0.dp0",
        "engine-dp0-D->engine-dp1-P:kv_read_done#dp0.dp1",
        "engine-dp1-D->engine-dp0-P:kv_read_done#dp1.dp0",
        "engine-dp1-D->engine-dp1-P:kv_read_done#dp1.dp1",
    ],
    (("engine-P",), ("engine-dp0-D", "engine-dp1-D")): [
        "engine-dp0-D->engine-P:kv_read_done#dp0.dp0",
        "engine-dp1-D->engine-P:kv_read_done#dp1.dp0",
    ],
}
#: Those of the dual table, a request from decode to prefill and an end back.
DUAL_KV = {
    (("sched-P",), ("sched-D",)): [
        "sched-D->sched-P:kv_write_req",
        "sched-P->sched-D:kv_write_done",
    ],
    (("sched-dp0-P", "sched-dp1-P"), ("sched-dp0-D", "sched-dp1-D")): [
        "sched-dp0-D->sched-dp0-P:kv_write_req#dp0.dp0",
        "sched-dp0-D->sched-dp1-P:kv_write_req#dp0.dp1",
        "sched-dp1-D->sched-dp0-P:kv_write_req#dp1.dp0",
        "sched-dp1-D->sched-dp1-P:kv_write_req#dp1.dp1",
        "sched-dp0-P->sched-dp0-D:kv_write_done#dp0.dp0",
        "sched-dp0-P->sched-dp1-D:kv_write_done#dp0.dp1",
        "sched-dp1-P->sched-dp0-D:kv_write_done#dp1.dp0",
        "sched-dp1-P->sched-dp1-D:kv_write_done#dp1.dp1",
    ],
    (("sched-P",), ("sched-dp0-D", "sched-dp1-D")): [
        "sched-dp0-D->sched-P:kv_write_req#dp0.dp0",
        "sched-dp1-D->sched-P:kv_write_req#dp1.dp0",
        "sched-P->sched-dp0-D:kv_write_done#dp0.dp0",
        "sched-P->sched-dp1-D:kv_write_done#dp0.dp1",
    ],
}


@pytest.mark.parametrize("name", list(HOPS)[:3])
def test_a_hop_too_large_for_a_float_is_refused_by_name(name):
    with pytest.raises(ValueError, match=f"{name} is 10+"):
        prefill_decode_rows(dual=False, kv=[], **HOPS | {name: 10**400})


def built(dual: bool, p: tuple, d: tuple) -> ChannelTable:
    """The table an adapter declares from the rows, less its own channels."""
    kv = [("kv_write_req", d, p), ("kv_write_done", p, d)]
    router, writes = prefill_decode_rows(
        dual=dual, kv=kv if dual else [("kv_read_done", d, p)], **HOPS
    )
    registry = LpRegistry()
    for lp in ("traffic", "frontend-P", *p, "frontend-D", *d, "router"):
        registry.register(LpId(lp))
    table = ChannelTable(registry)
    for src, dst, kind, lookahead_s, receive in router + writes:
        table.declare(
            f"{src}->{dst}:{kind}", LpId(src), LpId(dst), lookahead_s, receive
        )
    table.mark_reactions(LpId("router"), ROUTER_REACTIONS)
    return table


@pytest.mark.parametrize(
    "dual, ranks, kv",
    [(False, *case) for case in RELAY_KV.items()]
    + [(True, *case) for case in DUAL_KV.items()],
    ids=[f"{shape}-{w}" for shape in ("relay", "dual") for w in ("1x1", "2x2", "1x2")],
)
def test_the_table_is_the_written_one(dual, ranks, kv):
    table = built(dual, *ranks)
    rows = {
        c.name: (c.source.name, c.target.name, c.lookahead_s, str(c.receive))
        for lp in table.registry.ids()
        for c in table.channels_from(lp)
    }
    expected = (DUAL if dual else RELAY) | dict.fromkeys(kv, (0.125, "inline"))
    assert rows == {
        name: (*name.partition(":")[0].split("->"), *hop)
        for name, hop in expected.items()
    }
    router = LpId("router")
    provoked = {
        into.name: {
            out.name
            for out in table.channels_from(router)
            if table.reaction_delay(into.name, out.name) == 0.0
        }
        for into in table.channels_into(router)
    }
    assert provoked == (DUAL_REACTIONS if dual else RELAY_REACTIONS)
