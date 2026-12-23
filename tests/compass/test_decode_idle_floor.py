# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode DP group's send floor at a step every rank of it idles (#5381).

Under early handoff a decode group holds requests whose KV has not landed, and
every rank steps a dummy, each a TAR one step on. Under the run file's
``decode_idle_floor`` each member that owes no send of its own states a send
floor with that TAR, its next metrics push, and another LP waits on the floor
instead of the group's target. What each group defends:

* **The authority.** A group's floor is in force once every member states it,
  and raises another LP's term for the group to the floor, or to the group's
  earliest message on its way, plus the distance. A message released to the
  group, a prefill engine's write-done among them, voids it; a send logged
  under it aborts the run.
* **The member.** It states the floor with its step's first TAR only where its
  reply says every rank idles and it owes no send, at the daemon deadline its
  step loop's idle point was last handed.
* **The reply.** A runner's reply says every rank idles only where every rank of
  the group runs a dummy and its own stream holds back no rows.
* **What a decode member owes.** A write request queued, a receive due, done or
  failed and not reported, or a notice released and unread; not a receive still
  listening for its notice. A transfer reported and waiting for the next step.
* **The key.** On unless ``--no-decode-idle-floor``, out of the configuration,
  and a run file's value is a bool.
"""

import dataclasses
import json
import math
from types import SimpleNamespace

import pytest
from test_dp_step_max import decode, dp2, runner  # noqa: F401  the dp2 fixture
from test_drive_runfile import build

from compass.core import runtime
from compass.core.clock import (
    NER,
    TAR,
    ChannelTable,
    ClockAbort,
    ClockAuthority,
    LpId,
    LpRegistry,
)
from compass.core.runfile import DECODE_IDLE_FLOOR
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.connector import SimulatedKVConnectorScheduler
from compass.pricing.step.step_stub import Coefficients, StepStubBackend

INF = math.inf
D, F, P = LpId("engine-D"), LpId("frontend-D"), LpId("engine-P")
RANKS = ("dp0", "dp1")
DONE = "engine-P->engine-D:kv_write_done#dp0"
OUT0 = "engine-D->frontend-D:output#dp0"


# --- the authority ------------------------------------------------------------


def _authority():
    """A decode group of two members, its frontend and a prefill engine whose
    write-done reaches the group's dp0; every hop 1 s."""
    registry = LpRegistry()
    for lp in (D, F, P):
        registry.register(lp)
    table = ChannelTable(registry)
    owned = {}
    for rank in RANKS:
        req, out = (
            f"frontend-D->engine-D:request#{rank}",
            f"engine-D->frontend-D:output#{rank}",
        )
        table.declare(req, F, D, 1.0, "thread")
        table.declare(out, D, F, 1.0, "thread")
        owned[rank] = [req, out]
    table.declare(DONE, P, D, 1.0, "thread")
    owned["dp0"].append(DONE)
    return ClockAuthority(table, members={D: owned})


def _step(ca, t, floors):
    """Each member's TAR to `t`, each stating its floor in `floors` (None: none)."""
    replies = []
    for rank, floor in zip(RANKS, floors):
        replies += ca.on_request(D, TAR, t, [], member=rank, floor=floor)
    return replies


def _granted(replies, lp):
    return [g for i, g, *_ in replies if i == lp]


@pytest.mark.parametrize(
    "floors, frontend",
    [((8.0, 8.0), [5.0]), ((8.0, None), []), ((None, None), [])],
    ids=["every-member", "one-member", "none"],
)
def test_a_group_s_floor_holds_another_lp_only_once_every_member_states_it(
    floors, frontend
):
    ca = _authority()
    ca.on_request(P, NER, INF, [])
    # The group runs at 0: its frontend's term is 0 plus the hop.
    assert ca.on_request(F, TAR, 5.0, []) == []

    replies = _step(ca, 2.0, floors)

    assert [_granted(replies, (D, r)) for r in RANKS] == [[2.0], [2.0]]
    # Unfloored, the group at 2 holds the frontend to 3; floored, to the floor plus the hop.
    assert _granted(replies, F) == frontend


def test_a_prefill_engine_s_write_done_voids_the_floor_and_a_member_restates_it():
    ca = _authority()
    assert ca.on_request(F, TAR, 6.0, []) == []
    # A prefill engine's write-done to dp0, arriving at 3.
    assert ca.on_request(P, NER, INF, [(DONE, 0, 3.0)]) == []

    # Floored at 2, the group holds the frontend to the write-done plus the hop, 4.
    replies = _step(ca, 2.0, (8.0, 8.0))
    assert _granted(replies, (D, "dp0")) == [2.0]
    assert _granted(replies, F) == []

    # The group's next step releases it: the floor is void, the frontend held at 5.
    replies = _step(ca, 4.0, (8.0, 8.0))
    assert [(g, r[DONE]) for i, g, r in replies if i == (D, "dp0")] == [
        (4.0, [(0, 3.0)])
    ]
    assert _granted(replies, F) == []

    # Both members state it again: the frontend is let past the group.
    assert _granted(_step(ca, 4.5, (8.0, 8.0)), F) == [6.0]


def test_a_member_s_send_under_the_floor_aborts_the_run():
    ca = _authority()
    ca.on_request(F, TAR, 2.5, [])
    ca.on_request(P, NER, INF, [])
    _step(ca, 2.0, (8.0, 8.0))
    with pytest.raises(ClockAbort, match="below engine-D's send floor 8.0"):
        ca.on_request(D, TAR, 3.0, [(OUT0, 0, 3.0)], member="dp0")


def test_a_member_s_statement_before_a_release_completes_no_later_floor():
    """dp0 states a floor and dp1 none; the step releases a write-done to dp0;
    dp1 states one at the next step before dp0 answers the write-done."""
    ca = _authority()
    ca.on_request(F, TAR, 2.5, [])
    ca.on_request(P, NER, INF, [(DONE, 0, 1.5)])
    replies = _step(ca, 2.0, (8.0, None))
    assert [(g, r[DONE]) for i, g, r in replies if i == (D, "dp0")] == [
        (2.0, [(0, 1.5)])
    ]

    ca.on_request(D, TAR, 4.0, [], member="dp1", floor=8.0)
    # dp0's answer is no send under a floor: its statement went with the release.
    ca.on_request(D, TAR, 4.0, [(OUT0, 0, 3.0)], member="dp0")


# --- the member ---------------------------------------------------------------


class _Conn:
    """A member's connection granting each request its target, keeping each request."""

    member = "dp0"

    def __init__(self):
        self.sent = []

    def send(self, request):
        self.sent.append(request)

    def recv(self):
        request = self.sent[-1]  # a member returns at the last round it asked
        rounds = request[6] if len(request) > 6 else []
        return (rounds[-1] if rounds else request[1]), {}


@pytest.fixture
def member(monkeypatch):
    """dp0 of `_authority`'s group, in its run, its idle point last handed 7.5
    s as its daemon deadline."""
    table = _authority()._channels
    rt = runtime.LPRuntime(D, table, _Conn())
    monkeypatch.setattr(runtime, "_installed", rt)
    rt.in_run, rt.idle_floor_owed = True, lambda: False
    rt.calls = 1  # the pass made a clock call, so its idle point waits for nothing
    runtime.idle(lambda: INF, 7.5)
    return rt


def _reply(all_idle):
    return SimpleNamespace(
        predicted_s=0.002,
        out_s=0.0003,
        group_targets=(0.002, 0.002),
        group_out=(0.0023, 0.0023),
        compass_all_idle=all_idle,
    )


def _floors(rt):
    """The floor each TAR stated, None for none: a TAR with one rides last."""
    return [r[8] if len(r) > 8 else None for r in rt.conn.sent if r[0] == TAR]


def test_a_member_states_its_next_metrics_push_with_an_all_idle_step_s_tar(member):
    assert member.daemon_at == 7.5
    runtime.charge(_reply(True))
    runtime.charge(_reply(False))
    assert _floors(member) == [7.5, None]


def test_a_member_that_owes_a_send_states_no_floor(member):
    member.idle_floor_owed = lambda: True
    runtime.charge(_reply(True))
    assert _floors(member) == [None]


# --- the reply ----------------------------------------------------------------


def test_the_reply_says_every_rank_idles_only_when_every_rank_runs_a_dummy(
    dp2,  # noqa: F811
):
    backend = StepStubBackend(
        Coefficients.constant(prefill_seconds=0.004, decode_seconds=0.001)
    )
    ranks = [runner(backend, dp_size=2, dp_rank=r) for r in range(2)]

    beside = dp2(lambda: ranks[0].forward(decode(40)), ranks[1].dummy_execution)
    idle = dp2(ranks[0].dummy_execution, ranks[1].dummy_execution)
    again = dp2(ranks[0].dummy_execution, ranks[1].dummy_execution)

    assert [r.compass_all_idle for r in beside] == [False, False]
    # dp0's stream holds its decode's rows back for the dummy that follows.
    assert [r.compass_all_idle for r in idle] == [False, True]
    assert [r.compass_all_idle for r in again] == [True, True]


# --- what a decode member owes ------------------------------------------------


def _decode_side(**held):
    kv = object.__new__(SimulatedKVConnectorScheduler)
    kv.is_producer = False
    kv._queued, kv._due, kv._snapshot, kv._failed, kv._failed_snapshot = (
        [],
        {},
        [],
        {},
        [],
    )
    kv._done_socks, kv._listening = {}, {}
    for name, value in held.items():
        setattr(kv, name, value)
    return kv


@pytest.mark.parametrize(
    "held, owes",
    [
        ({}, False),
        ({"_listening": {"t1": [None, 1, -INF]}}, False),
        ({"_queued": [("r1", {}, 4)]}, True),
        ({"_due": {"r1": 5.0}}, True),
        ({"_snapshot": ["r1"]}, True),
        ({"_held": [["r1"]]}, True),
        ({"_failed": {"r1": 9.0}}, True),
        (
            {
                "_done_socks": {
                    ("engine-P", 0): SimpleNamespace(poll=lambda timeout: True)
                }
            },
            True,
        ),
    ],
    ids=["nothing", "listening", "queued", "due", "done", "held", "failed", "notice"],
)
def test_a_decode_connector_owes_its_own_work_but_not_a_receive_still_listening(
    held, owes
):
    assert _decode_side(**held).owes_own_event() is owes


@pytest.mark.parametrize("ready", [[], ["r1"]], ids=["none", "landed"])
def test_a_transfer_reported_and_not_yet_scheduled_is_owed(ready):
    kv = _decode_side()
    scheduler = SimpleNamespace(kv_connector=kv, finished_recving_kv_req_ids=ready)
    owed = compass_run.idle_floor_owed(SimpleNamespace(scheduler=scheduler))
    assert owed() is bool(ready)


def test_a_decode_engine_that_reports_its_prefill_backlog_states_no_floor():
    """Under ``--dp-load-balance share_cache`` the backlog report is a send of
    its own, made a pass after the backlog changed."""
    scheduler = SimpleNamespace(
        kv_connector=_decode_side(), finished_recving_kv_req_ids=[]
    )
    engine = SimpleNamespace(scheduler=scheduler, _report_backlog=True)
    assert compass_run.idle_floor_owed(engine) is None
    engine._report_backlog = False
    assert compass_run.idle_floor_owed(engine)() is False


def test_a_prefill_side_or_another_connector_states_no_floor():
    kv = _decode_side()
    kv.is_producer = True
    producer = SimpleNamespace(scheduler=SimpleNamespace(kv_connector=kv))
    other = SimpleNamespace(scheduler=SimpleNamespace(kv_connector=object()))
    assert compass_run.idle_floor_owed(producer) is None
    assert compass_run.idle_floor_owed(other) is None


# --- the key ------------------------------------------------------------------


@pytest.mark.parametrize("on", [True, False])
def test_the_key_is_on_unless_the_command_turns_it_off_and_is_no_configuration(
    tmp_path, on
):
    stub = tmp_path / "stub.json"
    stub.write_text(json.dumps(dataclasses.asdict(Coefficients())))

    run = build(
        tmp_path, "--step-stub", str(stub), *([] if on else ["--no-decode-idle-floor"])
    )

    assert run[DECODE_IDLE_FLOOR] is on
    assert compass_run.configuration(run) == compass_run.configuration(
        dict(run, **{DECODE_IDLE_FLOOR: not on})
    )


def test_a_run_file_s_key_is_a_bool(tmp_path, monkeypatch):
    path = tmp_path / "run_file.json"
    path.write_text(json.dumps({"bound_s": 100.0, DECODE_IDLE_FLOOR: "yes"}))
    monkeypatch.setenv(compass_run.ENV, str(path))
    with pytest.raises(ValueError, match="decode_idle_floor is 'yes'"):
        compass_run.spec()
