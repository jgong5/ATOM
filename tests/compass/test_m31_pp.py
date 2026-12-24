# SPDX-License-Identifier: MIT
"""The M3.1 P pipeline's host and stage-boundary switches, each opt-in (unset or 0, nothing changes):

* ``COMPASS_PP_IPC``: a stage boundary priced as ATOM's HIP IPC one; the sender's copy stream pushes the tensors into
  the receiver's ring, the receiver waits for the lead two only, no stream is held by a send, and a sender waits for
  the ack freeing a slot `SLOTS` sends back. The stage loops are real `StageSends` on an `LPRuntime` driven by the LP
  runtime tests' scripted connection.
* ``COMPASS_PP_IPC_EVENT_SYNC``: the forwards on which a stage makes an interprocess event end their launch at their
  device end (`EventCadence`).
* ``COMPASS_PP_IPC_HOLD`` (+ ``_KEND``): the retired events' destroys hold the device (`HoldCadence`, `reap`), priced
  by `HostDeviceRecurrence` IN PLACE OF the event-sync rule, and a Store copy's fence in a hold returns at its end.
* ``COMPASS_HOST_LAUNCH_POOL``: a P stage's launch priced by the P->D write tasks in service (`launch_pool`).
* ``COMPASS_COST_WINDOW``: each cost line also states its forward's launch and device run.
"""

import math
import pickle
import random
from functools import partial
from types import SimpleNamespace

import pytest
from test_host_device_recurrence import cost_lines, streak  # noqa: F401

from compass.core.clock import LpId
from compass.core.runtime import LPRuntime
from compass.cost.kv_transfer import ServeModel
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv import connector
from compass.engines.atom.kv.stage_stream import (
    Copy,
    StageTimeline,
    StreamCopies,
    window_of,
)
from compass.engines.atom.kv.transfer import DeviceQueue, StageServe
from compass.engines.atom.runner import overrides, pp_send
from compass.engines.atom.runner.overrides import (
    COST_WINDOW_ENV,
    FORWARD_KINDS,
    HOST_SEGMENTS,
    LAUNCH_POOL,
    HostDeviceRecurrence,
    launch_pool_entry,
    tasks_at,
)
from compass.engines.atom.runner.pp_send import (
    DESTROY_S,
    CarrierModel,
    EventCadence,
    StageSends,
    reap,
)
from compass.engines.atom.topology import single_engine_table
from compass.pricing.step import stage_parts
from tests.compass.clock.test_lp_runtime import FakeConn, _owner

# -- COMPASS_PP_IPC: the stage loops -------------------------------------------------------------------------------

CARRIER = CarrierModel(1024, 2.0**-10, 2.0**-12, 2.0**-20, 2.0**-8)
MODELS = {"rccl": CARRIER, "gloo": CarrierModel(0, 2.0**-10, 2.0**-12, 2.0**-20, 2.0**-8)}
L_DATA, L_ACK = pp_send.lookaheads(MODELS)
C = 2.0**-6
DATA, ACK = "engine-pp0->engine-pp1:pp_data#dp0", "engine-pp1->engine-pp0:pp_ack#dp0"
#: Size and metadata on gloo, then hidden states, residual and an aux block.
PARTS = [("gloo", 8), ("gloo", 64), ("rccl", 4096), ("rccl", 4096), ("rccl", 8192)]


@pytest.fixture
def ipc(monkeypatch):
    monkeypatch.setenv(pp_send.PP_IPC, "1")


def _stage(rank, *grants, frames=(), ready=C, end=None, pp=2):
    """Stage `rank` of `pp`, whose forward takes `C` of host time and ends its device work `ready` after the call
    (`end`, absolute, its reply's ``device_end``)."""
    table = single_engine_table(admission_s=0.54e-3, ipc_s=0.5, stream_s=0.5, pp=pp, pp_links=(L_DATA, L_ACK))
    thread, on_owner = _owner()
    rt = LPRuntime(LpId(f"engine-pp{rank}"), table, FakeConn(*grants), owner=thread)
    rt.start_run()
    frames, calls = list(frames), []

    def call(name, *args, wait_out=False):
        calls.append((name, *args))
        if name == "forward":
            rt.advance_to(rt.now + C)
            return SimpleNamespace(pp_send=(ready, 0.0, PARTS), device_end=end)
        if name == "pp_recv_posted":
            return args[0], 99.0  # its device is busy long after: nothing waits on it
        return frames.pop(0) if name == "recv_pp_frame" else True

    sends = StageSends(rt, call, rank, pp, MODELS)
    return rt, partial(on_owner, sends), calls, sends


def _fwd():
    return SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8, total_seqs_num=1, produces_output=lambda: True)


def _frames(calls, kind="pp_data"):
    return [c[2] for c in calls if c[0] == "send_pp_frame" and c[1] == kind]


def test_ipc_off_by_default_and_the_ring_is_atoms(monkeypatch):
    monkeypatch.delenv(pp_send.PP_IPC, raising=False)
    assert not pp_send.ipc_on()
    monkeypatch.setenv(pp_send.PP_IPC, "0")
    assert not pp_send.ipc_on()
    pp_ipc = pytest.importorskip("atom.distributed.pp_ipc", reason="ATOM's HIP IPC ring")
    assert (pp_send.SLOTS, pp_send.IPC_LEAD) == (pp_ipc.SLOTS, len(pp_ipc._KEYS))


def test_the_copies_run_on_one_stream_the_lead_first():
    lead, end = pp_send.ipc_copies(CARRIER, 1.0, PARTS[2:])
    each = 2.0**-12
    assert lead == 1.0 + 2.0**-10 + 2 * each + 8192 * 2.0**-20
    assert end == lead + each + 8192 * 2.0**-20


@pytest.mark.usefixtures("ipc")
def test_an_ipc_send_holds_no_stream_and_carries_its_copies():
    ready = 4 * C
    rt, run, calls, _ = _stage(0, (C, {}), (2 * C, {}), ready=ready)
    batches = [_fwd(), _fwd()]
    for b in batches:
        run("forward", b)
    first, second = _frames(calls)
    lead0, end0 = pp_send.ipc_copies(CARRIER, ready, PARTS[2:])
    assert (first["t_send"], first["t_ready"], first["ipc"]) == (C, ready, (lead0, end0))
    assert second["ipc"] == pp_send.ipc_copies(CARRIER, max(C + ready, end0), PARTS[2:])
    assert not any(hasattr(b, "compass_pp_release") for b in batches)
    assert [m[:2] for m in rt.conn.sent] == [("TAR", C), ("TAR", 2 * C)]
    assert rt.send_log[-1] == (DATA, 1, 2 * C + L_DATA)


@pytest.mark.usefixtures("ipc")
def test_an_ipc_receiver_takes_the_lead_copy_and_frees_its_slot():
    t_send, lead, end = 0.25, 0.5, 0.75
    frame = {"seq": 0, "t_send": t_send, "t_ready": 0.4, "parts": PARTS, "ipc": (lead, end)}
    arrival = t_send + L_DATA
    rt, run, calls, sends = _stage(1, (arrival, {DATA: [(0, arrival)]}), (arrival + C, {}), frames=[frame], end=7.0)
    b = _fwd()
    run("forward", b)
    assert b.compass_pp_host == (0.0, pp_send.recv_done(MODELS, t_send, 0.0, PARTS[:2])[1])
    assert b.compass_pp_release == lead and sends.aux_in == end
    assert _frames(calls, "pp_ack") == [{"seq": 0, "freed": 7.0}]
    assert rt.send_log == [(ACK, 0, arrival + C + L_ACK)]


@pytest.mark.usefixtures("ipc")
def test_the_fourth_ipc_send_waits_for_the_ack_freeing_its_slot():
    acked, freed = 1.0, 1.5
    grants = [(C, {}), (2 * C, {}), (3 * C, {}), (4 * C, {}), (acked, {ACK: [(0, acked)]})]
    rt, run, calls, _ = _stage(0, *grants, frames=[{"seq": 0, "freed": freed}])
    for _ in range(4):
        run("forward", _fwd())
    assert [m[:2] for m in rt.conn.sent] == [("TAR", k * C) for k in (1, 2, 3, 4)] + [("NER", math.inf)]
    sent = _frames(calls)
    assert sent[3]["t_send"] == acked
    assert sent[3]["ipc"] == pp_send.ipc_copies(CARRIER, max(4 * C, sent[2]["ipc"][1], freed), PARTS[2:])


# -- COMPASS_PP_IPC_EVENT_SYNC / _HOLD / _HOLD_KEND ----------------------------------------------------------------

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.020, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.020, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}


def batch(output=False, sync=None, hold=None, tasks=None, meta=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: output
    for name, v in (("compass_ipc_sync", sync), ("compass_ipc_hold", hold), ("compass_pd_tasks", tasks)):
        if v is not None:
            setattr(b, name, v)
    if meta is not None:
        b.compass_pp_host = (0.0, meta)
    return b


def hold(rx=None, tx=None, copy_free=-math.inf, rx_n=0, aux_n=0):
    return {"rx": rx, "tx": tx, "copy_free": copy_free, "retire": {"rx": rx_n, "aux": aux_n}}


def run(batches, stage=(1, 4), laws=LAWS, **kw):
    """Each forward's window, target, charge and holds on one stage's `HostDeviceRecurrence` (`kw` its switches)."""
    clock = [0.0]
    rec = HostDeviceRecurrence(laws, kw.pop("skip", ()), lambda: clock[0], stage, **kw)
    out = []
    for b in batches:
        charge = rec.charge(b, 0.08 if "launch_pool" not in kw else 0.05, 0.0)
        out.append(SimpleNamespace(window=rec.window, target=rec.target_end, charge=charge, now=clock[0],
                                   holds=rec.ipc_holds, lists=rec.ipc_hold_lists, kend=rec.kernels_end,
                                   seg=dict(rec.segments), tasks=rec.pool_tasks))
        clock[0] += charge
    return out


def test_the_event_sync_switch_and_cadence(monkeypatch):
    monkeypatch.delenv(pp_send.EVENT_SYNC, raising=False)
    monkeypatch.delenv(pp_send.PP_IPC, raising=False)
    assert not pp_send.event_sync_on()
    monkeypatch.setenv(pp_send.EVENT_SYNC, "1")
    with pytest.raises(ValueError, match=f"{pp_send.EVENT_SYNC}=1 is refused without {pp_send.PP_IPC}=1"):
        pp_send.event_sync_on()  # the events of a boundary no switch prices: no effect
    monkeypatch.setenv(pp_send.PP_IPC, "1")
    assert pp_send.event_sync_on()
    cad = EventCadence(3, 2)  # a slot's event made at its first record and every 2 records after
    assert [cad.record(i % 3) for i in range(9)] == [True] * 3 + [False] * 3 + [True] * 3


def test_the_hold_switches(monkeypatch):
    for name in (pp_send.HOLD, pp_send.HOLD_LAUNCHED, pp_send.PP_IPC, pp_send.EVENT_SYNC, pp_send.HOLD_KEND):
        monkeypatch.delenv(name, raising=False)
    assert not pp_send.hold_on() and not pp_send.kend_on()
    monkeypatch.setenv(pp_send.HOLD_KEND, "1")
    with pytest.raises(ValueError, match="without"):
        pp_send.kend_on()
    monkeypatch.setenv(pp_send.HOLD, "1")
    monkeypatch.setenv(pp_send.HOLD_LAUNCHED, "1")
    # No boundary and no events to hold on: refused by name, not inert.
    hold_ipc = f"{pp_send.HOLD}=1 is refused without {pp_send.PP_IPC}=1 and {pp_send.EVENT_SYNC}=1"
    with pytest.raises(ValueError, match=hold_ipc):
        pp_send.hold_on()
    with pytest.raises(ValueError, match=hold_ipc):
        pp_send.kend_on()
    monkeypatch.setenv(pp_send.PP_IPC, "1")
    with pytest.raises(ValueError, match=hold_ipc):
        pp_send.hold_on()
    monkeypatch.setenv(pp_send.EVENT_SYNC, "1")
    assert pp_send.hold_on() and pp_send.kend_on()
    monkeypatch.delenv(pp_send.HOLD_LAUNCHED)
    with pytest.raises(ValueError, match="LAUNCHED"):
        pp_send.hold_on()
    monkeypatch.setenv(pp_send.HOLD_LAUNCHED, "1")
    monkeypatch.setenv(pp_send.HOLD, "2")
    with pytest.raises(ValueError, match="refused"):
        pp_send.hold_on()


def test_the_head_prices_a_queue_column_and_a_later_stage_takes_none():
    """The host_queue pin, kept: a PP4 prefill's host laws whose only columns are queue columns build on every
    stage (the head prices them, a later stage takes none); a launch column, or the save column, still refuses."""
    laws = {"middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.0, 0.0, 0.0], "W_launch": [0.02, 0.0, 0.0]}}
    columns = {"middle": {"E": {"queue_sat4": 0.002}, "W_launch": {"queue_sat4": 0.003}}}
    launch = (SimpleNamespace(features=()), None)  # a provider that declares no launch feature
    head = HostDeviceRecurrence(laws, (), lambda: 0.0, (0, 4), columns=columns, launch=launch)
    assert head.queue_columns() == {"queue_sat4": 4}
    assert head.predicted(None) == {}  # no launch column: nothing to predict
    _, seg = head.prepare_end(0.0, "middle", (1, 8192, 1), features={"queue_sat4": 4})
    assert seg["E"] == pytest.approx(0.008) and seg["W_launch"] == pytest.approx(0.032)
    later = HostDeviceRecurrence(laws, (), lambda: 0.0, (1, 4), columns=columns, launch=launch)
    assert later.columns == {} and later.queue_columns() == {}
    with pytest.raises(ValueError, match="launch columns"):
        HostDeviceRecurrence(
            laws, (), lambda: 0.0, (0, 4),
            columns={"middle": {"E": {"graphs": 0.001}}},
            launch=(SimpleNamespace(features=("graphs",)), None),
        )
    with pytest.raises(ValueError, match="launch columns"):
        HostDeviceRecurrence(
            laws, (), lambda: 0.0, (0, 4),
            columns={"middle": {"E": {"queue_sat4": 0.002, "save_q12": 0.001}}},
            launch=launch,
        )


def test_reap_frees_the_completed_and_holds_to_idle_and_a_destroy_cost_each():
    assert DESTROY_S == pytest.approx(1.3817e-3)  # the pooled CAL constant `DESTROY_S` states
    holds = []
    left, t = reap([1.0, 2.0, 5.0], 3.0, 4.5, holds, "tx")
    assert left == [5.0] and t == pytest.approx(4.5 + 2 * DESTROY_S) and holds == [(3.0, t, "tx")]
    left, t = reap([5.0], 3.0, 9.0, holds, "tx")  # nothing complete: no hold
    assert left == [5.0] and t == 3.0 and len(holds) == 1


def test_without_the_batch_field_or_a_pipeline_nothing_changes():
    on, off = run([batch(), batch()], price_ipc_holds=True, ipc_sync=True), run([batch(), batch()], ipc_sync=True)
    assert [(o.window, o.target, o.charge) for o in on] == [(o.window, o.target, o.charge) for o in off]
    assert all(o.holds is None for o in on)
    assert all(o.holds is None for o in run([batch()], stage=None, price_ipc_holds=True, ipc_sync=True))


def test_ev_s_launch_rule_is_replaced_by_the_holds_not_added():
    ev = run([batch(), batch(sync="launch")], ipc_sync=True)
    assert ev[1].window[1] == pytest.approx(ev[1].target)  # EV alone: the flagged launch ends at its device end
    hm = run([batch(hold=hold([], [])), batch(sync="launch", hold=hold([], []))], ipc_sync=True, price_ipc_holds=True)
    assert hm[1].window[1] == pytest.approx(hm[1].window[0] + 0.020) and hm[1].window[1] < hm[1].target
    assert hm[1].holds == []


def test_a_send_entry_hold_ends_the_launch_at_the_device_s_idle():
    (o,) = run([batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5))], ipc_sync=True, price_ipc_holds=True)
    assert o.holds[0][2] == "tx" and o.window[1] == pytest.approx(max(o.target, 0.5) + DESTROY_S) and o.lists == ([], [])


def test_a_receive_entry_hold_delays_the_launch():
    a, b = run([batch(hold=hold(rx=[], tx=None)), batch(hold=hold(rx=[0.0], tx=None))], (3, 4), ipc_sync=True, price_ipc_holds=True)
    assert b.holds[0][2] == "rx" and b.window[0] == pytest.approx(a.target + DESTROY_S)
    assert b.window[1] == pytest.approx(a.target + DESTROY_S + 0.020)


def test_kend_is_the_launch_end_before_the_holds_and_off_it_is_none():
    (o,) = run([batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5))], ipc_sync=True, price_ipc_holds=True, ipc_kend=True)
    assert o.holds and o.window[1] > o.kend == pytest.approx(o.window[0] + 0.020)
    (off,) = run([batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5))], ipc_sync=True, price_ipc_holds=True)
    assert off.kend is None and off.window == o.window


def test_window_of_states_the_holds_and_kend_only_when_given():
    r = SimpleNamespace(device_window=(0, 1, 2, 3))
    assert window_of(r) == (0, 1, 2, 3)
    r.device_target, r.device_holds = 2.5, ((0.5, 0.7, "tx"),)
    assert window_of(r) == (0, 1, 2, 3, 2.5, ((0.5, 0.7),))
    r.device_kend = 0.4
    assert window_of(r) == (0, 1, 2, 3, 2.5, ((0.5, 0.7),), 0.4)


def copies(timeline, holds=True, handoff=0.0):
    sc = StreamCopies([{"save": 1}], [timeline], {"save": 0.0}, launched=True, **({"holds": True} if holds else {}))
    sc.counts = {"hold_waits": 0, "hold_wait_s": 0.0} if holds else None
    sc.queue(Copy(0, "save", "r", handoff, [(0.0, 0.001, 0.0)], 1))
    sc.advance(1e9)
    (done,) = sc.done()
    return done, sc


def test_a_store_fence_in_a_hold_returns_at_its_end_and_outside_every_hold_nothing_changes():
    tl = StageTimeline()
    tl.add(0.0, 0.01, 0.0, 0.02, None, ((0.0, 0.5),))
    c, sc = copies(tl, handoff=0.1)
    assert c.end == pytest.approx(0.5) and sc.counts["hold_waits"] == 1
    far, plain = StageTimeline(), StageTimeline()
    far.add(0.0, 0.01, 0.0, 0.02, None, ((5.0, 6.0),))
    plain.add(0.0, 0.01, 0.0, 0.02)
    (on, sc), (off, _) = copies(far, handoff=0.1), copies(plain, holds=False, handoff=0.1)
    assert on.end == pytest.approx(off.end) and sc.counts["hold_waits"] == 0


def test_launched_spreads_the_work_over_the_kernel_launch():
    tl, tk = StageTimeline(), StageTimeline()
    tl.add(0.0, 1.0, 0.0, 2.0, 2.0, ((0.4, 1.0),))
    tk.add(0.0, 1.0, 0.0, 2.0, 2.0, ((0.4, 1.0),), 0.4)
    assert tl.launched(0.2) == pytest.approx(0.4)  # 0.2 / 1.0 of the run, over the held launch
    assert tk.launched(0.2) == pytest.approx(1.0)  # 0.2 / 0.4 of it, over the kernel launch
    assert tk.launched(0.5) == pytest.approx(2.0)  # past the kernels: all of it is queued ahead


# -- COMPASS_HOST_LAUNCH_POOL --------------------------------------------------------------------------------------

TERM = {"W_launch": {"middle": 0.0239, "prefill": 0.0270}, "c1_s": 0.0023, "c2_s": 0.00083, "record_cap": 16,
        "centring": "mean"}
PA_TERM = {"W_launch": {"middle": 0.031, "prefill": 0.025}, "coef_s": 0.076, "window_s": 0.05, "centring": "mean"}
PD_TERM = {"W_launch": {"middle": 0.021, "prefill": 0.0225}, "coef_s": 0.0066, "cap": 8, "centring": "median"}


def price(kind_out: bool, w: int) -> float:
    return TERM["W_launch"]["prefill" if kind_out else "middle"] + TERM["c1_s"] * w + TERM["c2_s"] * w * w


def pooled(batches, cap=16, **kw):
    return run(batches, launch_pool={**TERM, "cap": cap}, **kw)


def test_the_pool_switch_and_a_run_s_term_with_its_own_send_pool(monkeypatch):
    assert not hasattr(overrides, "launch_pool_on")  # one home: the connector's
    monkeypatch.delenv(connector.HOST_LAUNCH_POOL, raising=False)
    host = {"laws": LAWS, LAUNCH_POOL: TERM, "launch_pa": PA_TERM, "launch_pd": PD_TERM}
    cfg = SimpleNamespace(kv_transfer_config={"kv_role": "kv_producer", "kv_connector": "mooncake"})
    assert not connector.launch_pool_on() and compass_run.host_launch_pool(host, cfg) is None
    monkeypatch.setenv(connector.HOST_LAUNCH_POOL, "true")
    with pytest.raises(ValueError, match=f"{connector.HOST_LAUNCH_POOL}='true' is refused"):
        compass_run.host_launch_pool(host, cfg)
    monkeypatch.setenv(connector.HOST_LAUNCH_POOL, "1")
    assert connector.launch_pool_on()
    assert compass_run.host_launch_pool(host, cfg) == {**TERM, "cap": 16}  # ATOM's default pool
    four = SimpleNamespace(kv_transfer_config={"kv_role": "kv_producer", "num_worker_threads": 4})
    assert compass_run.host_launch_pool(host, four)["cap"] == 4 and connector.send_workers({}) == 16
    with pytest.raises(ValueError, match="do not state"):
        compass_run.host_launch_pool({"laws": LAWS}, cfg)
    with pytest.raises(ValueError, match="send pool"):
        HostDeviceRecurrence(LAWS, (), lambda: 0.0, (1, 4), launch_pool=TERM)


def test_a_host_entry_states_the_term_and_the_retired_launch_terms_are_accepted():
    compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_POOL: TERM, "launch_pa": PA_TERM, "launch_pd": PD_TERM})
    with pytest.raises(ValueError, match="c2_s"):
        compass_run._check_host("run_file.json", {"laws": LAWS, LAUNCH_POOL: {**TERM, "c2_s": -1.0}})
    assert launch_pool_entry(TERM, 12) == {"W_launch": TERM["W_launch"], "c1_s": 0.0023, "c2_s": 0.00083, "cap": 12}
    for bad in ({**TERM, "c1_s": -1e-3}, {**TERM, "W_launch": {"x": 0.02}}, {**TERM, "W_launch": {}}, [1, 2]):
        with pytest.raises(ValueError):
            launch_pool_entry(bad)
    with pytest.raises(ValueError):
        launch_pool_entry(TERM, 0)


def test_tasks_in_service_count_each_span_s_tasks_up_to_the_pool():
    spans = [(0.0, 1.0, 4), (0.5, math.inf, 4), (2.0, 3.0, 4), (0.2, 0.6, 4)]
    assert tasks_at(spans, 0.7, 16) == 8  # [0.2, 0.6) ended, [2, 3) not begun
    assert tasks_at(spans, 0.55, 16) == 12 and tasks_at(spans, 0.55, 10) == 10  # the pool caps them
    assert tasks_at([], 1.0, 16) == 0 and tasks_at(spans, -1.0, 16) == 0


def test_the_term_prices_the_tasks_in_service_at_the_launch_start():
    assert run([batch(tasks=[(0.0, 9.0, 4)])])[0].tasks is None  # no term: the law's launch
    # prepared = W_pre = 0.001: two transfers of four writes in service, one ended before, one not begun
    (o,) = pooled([batch(tasks=[(-1.0, 0.5, 4), (0.0, math.inf, 4), (-2.0, 0.0005, 4), (0.002, 0.9, 4)])])
    assert o.tasks == 8 and o.seg["W_launch"] == pytest.approx(price(False, 8))
    assert o.window[1] - o.window[0] == pytest.approx(o.seg["W_launch"])
    (o,) = pooled([batch(True, tasks=[(-1.0, 9.0, 4)] * 7)], cap=4)
    assert o.tasks == 4 and o.seg["W_launch"] == pytest.approx(price(True, 4))
    (o,) = pooled([batch(tasks=[(0.150, 0.300, 4)], meta=0.200)])  # a later stage: counted once the metadata is in
    assert o.window[0] == pytest.approx(0.200) and o.tasks == 4


SERVE = ServeModel(chunk_bytes=4, call_bandwidth_bytes_per_s=2.0, call_s=0.1, gather_s=0.5, gather_one_s=0.0,
                   stagger_s=0.0, device_wait=0.0, writes=4)


class Sent:
    def __init__(self):
        self.msgs = []

    def send(self, body, at=None):
        self.msgs.append((pickle.loads(body), at))


def test_a_decided_transfer_is_kept_until_its_end_only_with_the_switch(monkeypatch):
    cls = connector.SimulatedKVConnectorScheduler

    def settle():
        job = StageServe(SERVE, 0.0, 16)
        st = SimpleNamespace(_jobs=[(job, "A", 7, 4)], _queue=DeviceQueue(), _tasks_ended=[],
                             _done_socks={"A": Sent()}, _latency_s=0.001, _stage=1)
        cls._serve_settle(st, 100.0)  # decided at once: every call asked by 100 s
        return job, st

    monkeypatch.delenv(connector.HOST_LAUNCH_POOL, raising=False)
    assert settle()[1]._tasks_ended == []
    monkeypatch.setenv(connector.HOST_LAUNCH_POOL, "1")
    job, st = settle()
    assert st._jobs == [] and st._tasks_ended == [(0.0, job.done, 4)] and job.done is not None
    open_job = StageServe(SERVE, 2.0, 16)
    st = SimpleNamespace(_jobs=[(open_job, "A", 7, 4)], _tasks_ended=[(1.0, 2.5, 4), (0.5, 1.5, 4)])
    assert sorted(cls.pd_tasks(st, 2.0)) == [(1.0, 2.5, 4), (2.0, math.inf, 4)]  # the one ended by 2.0 forgotten
    assert open_job.done is None  # nothing decided by reading


# -- COMPASS_COST_WINDOW -------------------------------------------------------------------------------------------


def test_under_the_cost_window_each_line_is_as_before_plus_its_forwards_window(streak, tmp_path, monkeypatch):  # noqa: F811
    rng = random.Random(27)
    laws = {k: {s: [rng.uniform(0, 1e-2), rng.uniform(0, 1e-5), 0] for s in HOST_SEGMENTS} for k in FORWARD_KINDS}
    monkeypatch.delenv(COST_WINDOW_ENV, raising=False)
    off, charged_off = cost_lines(streak, tmp_path / "off", monkeypatch, laws)
    assert off and all("window" not in line for line in off)
    monkeypatch.setenv(COST_WINDOW_ENV, "1")
    on, charged_on = cost_lines(streak, tmp_path / "on", monkeypatch, laws)
    assert charged_on == charged_off
    assert [{k: v for k, v in line.items() if k != "window"} for line in on] == off
    clock = 0.0
    for line, charge in zip(on, charged_on):
        l0, l1, d0, d1 = line["window"]
        assert line["t_s"] == clock <= l0 <= l1 <= d1 and d0 >= line["t_s"]
        assert l1 - l0 == pytest.approx(line["W_launch"], abs=1e-12)
        clock += charge


@pytest.mark.parametrize(
    "switch, pp, mono, exposed",
    [
        (None, 4, False, False),
        ("0", 1, True, False),
        ("1", 4, False, True),
        ("1", 1, True, True),
        ("1", 1, False, False),
    ],
)
def test_the_stand_in_answers_language_model_only_under_its_switch(
    monkeypatch, switch, pp, mono, exposed
):
    """``COMPASS_EXPOSE_LANGUAGE_MODEL=1``: a pipeline stage's or a mono tree's
    stand-in answers `language_model` with the tree's language model, which
    ATOM's readers that walk it then reach; unset or 0, it has no such attribute."""
    if switch is None:
        monkeypatch.delenv(overrides.EXPOSE_LANGUAGE_MODEL, raising=False)
    else:
        monkeypatch.setenv(overrides.EXPOSE_LANGUAGE_MODEL, switch)
    language_model = SimpleNamespace(lm_head="the tree's head")
    if mono:
        language_model._mono = object()
    model = overrides.UnbuiltModel(SimpleNamespace)
    model.tree = SimpleNamespace(language_model=language_model)
    model.exposes_language_model = overrides.exposes_language_model(pp, model.tree)
    assert hasattr(model, "language_model") is exposed
    if exposed:
        assert model.language_model is language_model


def test_the_language_model_switch_refuses_a_value_but_1_or_0(monkeypatch):
    monkeypatch.setenv(overrides.EXPOSE_LANGUAGE_MODEL, "yes")
    refused = r"COMPASS_EXPOSE_LANGUAGE_MODEL='yes' is refused"
    with pytest.raises(ValueError, match=refused):
        overrides.exposes_language_model(4, SimpleNamespace())


@pytest.mark.parametrize("vector", [{"stage_prefill": {"a": 1.0}}, {"draft_stage": 3}])
def test_a_law_stating_stage_parts_beside_stage_vectors_is_refused(vector):
    assert stage_parts.stage_vectors(vector) is True
    assert stage_parts.stage_vectors({"stages": [{}, {}]}) is False
    with pytest.raises(ValueError, match="stage_prefill or draft_stage beside them"):
        stage_parts.stage_vectors({"stages": [{}, {}], **vector})


def test_a_host_entry_with_stage_parts_is_refused_under_stage_vectors():
    host = {"laws": {"x": 1.0}}
    assert compass_run.stage_host(host, {"draft_stage": 3}, None) is host
    with pytest.raises(ValueError, match="holds a part per stage under stages"):
        compass_run.stage_host({"stages": [host, host]}, {"draft_stage": 3}, None)
