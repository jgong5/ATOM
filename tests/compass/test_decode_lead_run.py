# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The run file's ``decode_lead`` (`01` D3.7, decisions 8, 9 and 11).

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
  declares from ``relay`` to ``control``, and nothing without a lead.
* **The cancel's stamp.** It names its channel after its seq, which the
  router LP holds it on, and still parses to its arrival and seq.
"""

import dataclasses
import json

import pytest
from test_decode_lead_backends import OUT, SEQS, _output_law
from test_drive_runfile import build

from atom.compass import run as compass_run
from atom.compass.backends.step_stub import Coefficients
from atom.compass.carriers import tracestate_jitter, tracestate_stamp, tracestate_with
from atom.compass.clock import LpId
from atom.utils.clock import LPRuntime
from atom.utils.compass_loop import HttpChannel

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
        compass_run.WIDE_LOCAL_GRANTS: True,
        compass_run.DECODE_LEAD: True,
        compass_run.STEP_LINEAR: [decode_law, _output_law()],
        "host": [_host(2, INTAKE_P), _host(4, INTAKE_D)],
    } | more


def test_the_least_output_step_is_the_prefill_law_s():
    assert compass_run.least_output_step(_run()) == pytest.approx(STEP)
    for zero in (
        _run(step_roofline=True),
        _run(prefill_pipeline_parallel_size=2, prefill_data_parallel_size=1),
        {k: v for k, v in _run().items() if k != compass_run.STEP_LINEAR},
    ):
        assert compass_run.least_output_step(zero) == 0.0


def test_the_least_intake_is_the_decode_entry_s_lesser_of_fixed_and_idle():
    assert compass_run.least_intake(_run()) == 0.0018
    assert compass_run.least_intake(_run(host=_host(4, INTAKE_P))) == 0.00234
    # No entry states the decode width: the least of every entry's.
    assert (
        compass_run.least_intake(_run(host=[_host(1, INTAKE_P), _host(8, INTAKE_D)]))
        == 0.0018
    )
    for zero in (
        _run(host=[_host(2, INTAKE_P), _host(4, None)]),
        _run(host=_host(4, INTAKE_D | {"per_byte_s": -1e-9})),
        {k: v for k, v in _run().items() if k != "host"},
    ):
        assert compass_run.least_intake(zero) == 0.0


def test_the_key_builds_the_lead_s_table_from_the_laws():
    table = compass_run.channel_table(_run())
    assert table.decode_lead and table.promising("traffic->router:cancel")
    assert table.reaction_delay(
        "frontend-P->engine-P:request#dp1", "engine-P->frontend-P:finish#dp1"
    ) == pytest.approx(STEP)
    assert table.reaction_delay(
        "router->frontend-D:relay", "frontend-D->engine-D:control#dp3"
    ) == pytest.approx(0.0018)
    off = compass_run.channel_table(_run(**{compass_run.DECODE_LEAD: False}))
    assert not off.decode_lead and "traffic->router:cancel" not in off._channels


@pytest.mark.parametrize(
    "more, error, named",
    [
        ({compass_run.DECODE_LEAD: "yes"}, TypeError, "decode_lead is 'yes'"),
        ({compass_run.WIDE_LOCAL_GRANTS: False}, ValueError, "wide_local_grants"),
        ({compass_run.LOCAL_GRANTS: False}, ValueError, "wide_local_grants"),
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
    assert run.get(compass_run.DECODE_LEAD) is (True if on else None)
    assert (compass_run.DECODE_LEAD in compass_run.configuration(run)) is on


class _Conn:
    def send(self, msg):
        raise AssertionError(f"no clock call: {msg}")


@pytest.mark.parametrize("lead", [True, False])
def test_a_relayed_cancel_charges_the_least_intake_the_frontend_declares(lead):
    table = compass_run.channel_table(_run(**{compass_run.DECODE_LEAD: lead}))
    rt = LPRuntime(LpId("frontend-D"), table, _Conn())
    channel = HttpChannel(None, None)
    least = channel._cancel_s(rt, "router->frontend-D:relay")
    assert least == (pytest.approx(0.0018) if lead else 0.0)


def test_a_cancel_s_stamp_names_its_channel_after_its_seq():
    header = tracestate_with("k=v", 2.0, 3, channel="traffic->router:cancel")
    assert header == "compass=a:2.0;s:3;c:traffic->router:cancel,k=v"
    assert tracestate_stamp(header) == (2.0, 3)
    jittered = tracestate_with(None, 2.0, 3, 12.5, "traffic->router:cancel")
    assert jittered == "compass=a:2.0;s:3;j:12.5;c:traffic->router:cancel"
    assert tracestate_jitter(jittered) == 12.5
    with pytest.raises(ValueError, match="cannot ride"):
        tracestate_with(None, 2.0, 3, channel="a;b")
