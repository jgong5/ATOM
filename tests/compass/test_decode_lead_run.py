# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file's ``decode_lead``.

What each group defends:

* **The declarations come from the run file's laws.** A prefill engine's
  least output step is its step linear law's, 0 s under ``step_roofline``,
  another backend or a pipelined prefill side; a decode frontend's least
  intake is the lesser of its host entry's ``http_intake`` ``fixed_s`` and
  ``idle_s``, the decode side's entry picked by its DP width.
* **The key.** It needs wide local grants and LP ``router``, is a bool, and
  builds the lead's table in every process alike; ``--decode-lead`` writes it,
  off by default, and it is part of the configuration.
* **The decode frontend's relayed cancel.** It charges the least intake its LP
  declares from ``relay`` to ``control``, and nothing without a lead. A
  cancel at the instant of the request it names is taken after that request
  and hangs it up, which aborts it to its engine: a decode frontend's relayed
  one that least intake later, a prefill frontend's, on ``http``, at once.
* **The cancel's stamp.** It names its channel after its seq, which the
  router LP holds it on, and still parses to its arrival and seq.
"""

import asyncio
import dataclasses
import json
import math
import threading
import uuid

import pytest
from test_decode_lead_backends import OUT, SEQS, _output_law
from test_drive_runfile import build

from compass.core import clock_transport
from compass.core import runtime as clock
from compass.core.carriers import (
    cancel_body,
    tracestate_jitter,
    tracestate_stamp,
    tracestate_with,
)
from compass.core.clock import NER, ClockAuthority, LpId
from compass.core.clock.channels import DecodeLead
from compass.core.loop import CompassEventLoop, HttpChannel
from compass.core.runfile import LOCAL_GRANTS, WIDE_LOCAL_GRANTS
from compass.core.runtime import LPRuntime
from compass.engines.atom import run as compass_run
from compass.engines.atom import topology
from compass.engines.atom.topology import prefill_decode_table
from compass.pricing.step.step_stub import Coefficients

STEP = 0.023 + SEQS + OUT
INTAKE_P = {"fixed_s": 0.00234, "per_byte_s": 6e-9, "idle_s": 0.00234}
INTAKE_D = {"fixed_s": 0.0018, "per_byte_s": 1.4e-8, "idle_s": 0.0019}


def _host(dp, intake):
    return {"key": {"engine": {"data_parallel_size": dp}}, "http_intake": intake}


def _run(**more):
    """A prefill-decode run file at DP 2 and 4 behind LP router, with the
    lead on, a prefill law and a decode law, and a host entry a side."""
    decode_law = {k: v for k, v in _output_law().items() if k != "prefill"}
    return {
        "router_s": 1.5e-3,
        "router_in_s": 1.3e-5,
        "kv_write_req_s": 1e-4,
        "prefill_data_parallel_size": 2,
        "decode_data_parallel_size": 4,
        WIDE_LOCAL_GRANTS: True,
        topology.DECODE_LEAD: True,
        compass_run.STEP_LINEAR: [decode_law, _output_law()],
        "host": [_host(2, INTAKE_P), _host(4, INTAKE_D)],
    } | more


def test_the_least_output_step_is_the_prefill_law_s():
    assert topology.least_output_step(_run()) == pytest.approx(STEP)
    for zero in (
        _run(step_roofline=True),
        _run(prefill_pipeline_parallel_size=2, prefill_data_parallel_size=1),
        {k: v for k, v in _run().items() if k != compass_run.STEP_LINEAR},
    ):
        assert topology.least_output_step(zero) == 0.0


def test_the_least_intake_is_the_decode_entry_s_lesser_of_fixed_and_idle():
    assert topology.least_intake(_run()) == 0.0018
    idle_less = INTAKE_D | {"idle_s": 0.0012}
    assert topology.least_intake(_run(host=[_host(4, idle_less)])) == 0.0012
    assert topology.least_intake(_run(host=_host(4, INTAKE_P))) == 0.00234
    # No entry states the decode width: the least of every entry's.
    assert (
        topology.least_intake(_run(host=[_host(1, INTAKE_P), _host(8, INTAKE_D)]))
        == 0.0018
    )
    for zero in (
        _run(host=[_host(2, INTAKE_P), _host(4, None)]),
        _run(host=_host(4, INTAKE_D | {"per_byte_s": -1e-9})),
        {k: v for k, v in _run().items() if k != "host"},
    ):
        assert topology.least_intake(zero) == 0.0


def test_the_key_builds_the_lead_s_table_from_the_laws():
    table = compass_run.channel_table(_run())
    assert table.decode_lead and table.promising("traffic->router:cancel")
    assert table.reaction_delay(
        "frontend-P->engine-P:request#dp1", "engine-P->frontend-P:finish#dp1"
    ) == pytest.approx(STEP)
    assert table.reaction_delay(
        "router->frontend-D:relay", "frontend-D->engine-D:control#dp3"
    ) == pytest.approx(0.0018)
    off = compass_run.channel_table(_run(**{topology.DECODE_LEAD: False}))
    assert not off.decode_lead and "traffic->router:cancel" not in off._channels


@pytest.mark.parametrize(
    "more, error, named",
    [
        ({topology.DECODE_LEAD: "yes"}, TypeError, "decode_lead is 'yes'"),
        ({WIDE_LOCAL_GRANTS: False}, ValueError, "wide_local_grants"),
        ({LOCAL_GRANTS: False}, ValueError, "wide_local_grants"),
        ({"router_in_s": None}, ValueError, "router_in_s"),
    ],
    ids=["no-bool", "narrow", "no-local-grants", "no-router-lp"],
)
def test_the_key_needs_wide_local_grants_and_lp_router(more, error, named):
    with pytest.raises(error, match=named):
        compass_run.channel_table(_run(**more))


@pytest.mark.parametrize("flags, on", [((), False), (("--decode-lead",), True)])
def test_the_lead_is_off_unless_the_command_turns_it_on(tmp_path, flags, on):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))
    run = build(tmp_path, "--step-stub", str(stub), *flags)
    assert run.get(topology.DECODE_LEAD) is (True if on else None)
    assert (topology.DECODE_LEAD in compass_run.configuration(run)) is on


class _Conn:
    def send(self, msg):
        raise AssertionError(f"no clock call: {msg}")


@pytest.mark.parametrize("lead", [True, False])
def test_a_relayed_cancel_charges_the_least_intake_the_frontend_declares(lead):
    table = compass_run.channel_table(_run(**{topology.DECODE_LEAD: lead}))
    rt = LPRuntime(LpId("frontend-D"), table, _Conn())
    channel = HttpChannel(None, None)
    least = channel._cancel_s(rt, "router->frontend-D:relay")
    assert least == (pytest.approx(0.0018) if lead else 0.0)


def _stamped(scope):
    """A prefill frontend's request carrier, as tests write it:
    ``x-test-stamp: <arrival> <seq>``."""
    for name, value in scope["headers"]:
        if name == b"x-test-stamp":
            arrival, seq = value.split()
            return float(arrival), int(seq)
    return None


@pytest.mark.parametrize("lead", [True, False], ids=["lead", "no-lead"])
@pytest.mark.parametrize("side", ["D", "P"])
def test_a_cancel_is_taken_after_its_request_and_hangs_it_up_on_time(side, lead):
    """The router hands frontend-<side> request 0 and, at the same instant, the
    cancel naming it, seq 1; the cancel's handler starts first. The request is
    taken first, and the app serving it reads its hang-up, on which ATOM's
    frontend sends its engine the abort on ``control``. A decode frontend's
    cancel comes on ``relay``, and under a decode lead hangs up the decode
    side's least intake past its arrival; a prefill frontend's comes on
    ``http``, and like any without a lead hangs up at its arrival."""
    table = prefill_decode_table(
        admission_s=2.0**-14,
        ipc_s=1e-5,
        stream_s=2.0**-14,
        router_s=1.5e-3,
        kv_write_req_s=1e-4,
        router_in_s=1.03e-5,
        decode_lead=DecodeLead(STEP, INTAKE_D["fixed_s"]) if lead else None,
    )
    hop = {"D": "router->frontend-D:relay", "P": "router->frontend-P:http"}[side]
    router, me = LpId("router"), LpId(f"frontend-{side}")
    endpoint = f"inproc:test-decode-lead-{uuid.uuid4().hex}"
    authority = ClockAuthority(table, ceilings=True, wide_ceilings=True)
    server = clock_transport.serve(authority, endpoint)
    for lp in table.registry.ids():
        if lp not in (router, me):
            clock_transport.connect(lp, endpoint).send((NER, math.inf, [], math.inf))
    rt = LPRuntime(me, table, clock_transport.connect(me, endpoint))
    rt.start_run()
    clock.install(rt)

    def router_lp():
        rt = LPRuntime(router, table, clock_transport.connect(router, endpoint))
        rt.start_run()
        rt.stamp_send(hop)  # request 0
        rt.stamp_send(hop)  # the cancel naming it, at the same instant
        rt.next_event(math.inf)

    thread = threading.Thread(target=router_lp, name="router", daemon=True)
    thread.start()
    arrival = table.lookahead(hop)
    loop = CompassEventLoop()
    guard = threading.Timer(20, loop.call_soon_threadsafe, (loop.stop,))
    served, answered = [], []
    if side == "D":  # each one's stamp in its body
        request = json.dumps({"kv_transfer_params": {"compass": f"a:{arrival!r};s:0"}})
        bodies = [
            cancel_body(0)[:-1]
            + b', "kv_transfer_params": {"compass": "a:%r;s:1"}}' % arrival,
            request.encode(),
        ]
        scopes = [{"type": "http", "headers": []}] * 2
    else:  # in its carrier
        bodies = [cancel_body(0), b"{}"]
        scopes = [
            {"type": "http", "headers": [(b"x-test-stamp", b"%r %d" % (arrival, s))]}
            for s in (1, 0)
        ]

    async def app(scope, receive, send):
        served.append(("request", loop.time()))
        await receive()
        served.append(((await receive())["type"], loop.time()))

    def wire(body: bytes):
        parts = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return parts.pop(0) if parts else {"type": "http.disconnect"}

        return receive

    async def answer(message):
        answered.append(message.get("status"))

    async def go():
        channel = HttpChannel(app, _stamped)
        await asyncio.gather(
            channel(scopes[0], wire(bodies[0]), answer),
            channel(scopes[1], wire(bodies[1]), None),
        )

    guard.start()
    try:
        loop.run_until_complete(go())
        loop.run_forever()
    finally:
        guard.cancel()
        thread.join(10)
        clock.install(None)
        server.close()
    loop.close()
    # Taken before the request, the cancel would find nothing to hang up.
    hangup = arrival + (INTAKE_D["fixed_s"] if lead and side == "D" else 0.0)
    assert served == [("request", arrival), ("http.disconnect", pytest.approx(hangup))]
    assert answered == [204, None]


def test_a_cancel_s_stamp_names_its_channel_after_its_seq():
    header = tracestate_with("k=v", 2.0, 3, channel="traffic->router:cancel")
    assert header == "compass=a:2.0;s:3;c:traffic->router:cancel,k=v"
    assert tracestate_stamp(header) == (2.0, 3)
    jittered = tracestate_with(None, 2.0, 3, 12.5, channel="traffic->router:cancel")
    assert jittered == "compass=a:2.0;s:3;j:12.5;c:traffic->router:cancel"
    assert tracestate_jitter(jittered) == 12.5
    with pytest.raises(ValueError, match="cannot ride"):
        tracestate_with(None, 2.0, 3, channel="a;b")
