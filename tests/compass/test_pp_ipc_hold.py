# SPDX-License-Identifier: MIT
"""``COMPASS_PP_IPC_HOLD=1`` (#3720 S88 holdmodel; with ``COMPASS_STORE_LAUNCHED_QUEUE=1``, inert without ``COMPASS_PP_IPC``
and ``COMPASS_PP_IPC_EVENT_SYNC``): ATOM's PP IPC boundary destroys each retired interprocess event at the first reap of its
`_Retired` list after its fence completed, and ROCm clr's ``hipEventDestroy`` then waits for every stream of the device
under the process-wide ``eventSetLock``. `pp_send.HoldCadence` counts the retirements as `pp_ipc._Rotating` makes them,
`pp_send.reap` frees and holds, `HostDeviceRecurrence` prices the holds IN PLACE OF `EVENT_SYNC`'s launch rule, and
`stage_stream.StreamCopies` holds a Store copy's fence created or destroyed in one. Unset, nothing changes."""

import math
from types import SimpleNamespace

import pytest

from atom.compass.kv import stage_stream
from atom.compass.kv.stage_stream import Copy, StageTimeline, StreamCopies, window_of
from atom.compass.runner import pp_send
from atom.compass.runner.overrides import HostDeviceRecurrence
from atom.compass.runner.pp_send import DESTROY_S, HoldCadence, StageSends, ipc_constants, reap

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.020, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.020, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}


def batch(output=False, sync=None, hold=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: output
    if sync is not None:
        b.compass_ipc_sync = sync
    if hold is not None:
        b.compass_ipc_hold = hold
    return b


def hold(rx=None, tx=None, copy_free=-math.inf, rx_n=0, aux_n=0):
    return {"rx": rx, "tx": tx, "copy_free": copy_free, "retire": {"rx": rx_n, "aux": aux_n}}


def run(batches, stage=(1, 4), device_s=0.08, ipc_hold=True, ipc_sync=True):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, (), lambda: clock[0], stage, ipc_sync=ipc_sync, ipc_hold=ipc_hold)
    out = []
    for b in batches:
        charge = rec.charge(b, device_s, 0.0)
        out.append(SimpleNamespace(window=rec.window, target=rec.target_end, charge=charge, now=clock[0],
                                   holds=rec.ipc_holds, lists=rec.ipc_hold_lists))
        clock[0] += charge
    return out


# -- the switch ---------------------------------------------------------------------------------------------------


def test_the_switch(monkeypatch):
    for name in (pp_send.HOLD, pp_send.HOLD_LAUNCHED, pp_send.PP_IPC, pp_send.EVENT_SYNC):
        monkeypatch.delenv(name, raising=False)
    assert not pp_send.hold_on() and not pp_send.hold_active()
    monkeypatch.setenv(pp_send.HOLD, "0")
    assert not pp_send.hold_on()
    monkeypatch.setenv(pp_send.HOLD, "1")
    with pytest.raises(ValueError, match="LAUNCHED"):
        pp_send.hold_on()
    monkeypatch.setenv(pp_send.HOLD_LAUNCHED, "1")
    assert pp_send.hold_on()
    monkeypatch.setenv(pp_send.HOLD, "2")
    with pytest.raises(ValueError, match="refused"):
        pp_send.hold_on()


def test_inert_without_pp_ipc_or_event_sync(monkeypatch):
    monkeypatch.setenv(pp_send.HOLD, "1")
    monkeypatch.setenv(pp_send.HOLD_LAUNCHED, "1")
    monkeypatch.delenv(pp_send.PP_IPC, raising=False)
    monkeypatch.setenv(pp_send.EVENT_SYNC, "1")
    assert not pp_send.hold_active()  # no IPC boundary priced
    monkeypatch.setenv(pp_send.PP_IPC, "1")
    monkeypatch.delenv(pp_send.EVENT_SYNC, raising=False)
    assert not pp_send.hold_active()  # no EV: inert
    monkeypatch.setenv(pp_send.EVENT_SYNC, "1")
    assert pp_send.hold_active()


# -- the cadence: pp_ipc's retirements ------------------------------------------------------------------------------


def test_the_cadence_is_pp_ipc_s_retirements(monkeypatch):
    from atom.distributed import pp_ipc

    class Stub:  # torch.cuda.Event without a device
        def __init__(self, *a, **kw):
            pass

        def ipc_handle(self):
            return b"h"

        def record(self, stream=None):
            pass

    monkeypatch.setattr(pp_ipc.torch.cuda, "Event", Stub)
    retired = []
    rot = pp_ipc._Rotating(SimpleNamespace(add=lambda e, s: retired.append(e)))
    slots, uses = ipc_constants()
    cad = HoldCadence(slots, uses)
    mine = []
    for i in range(6 * slots * uses):
        before = len(retired)
        rot.record(i % slots, None)
        theirs = len(retired) > before
        m = cad.record(i % slots)
        assert m == theirs, i
        mine.append(m)
    # three running frames every SLOTS x EVENT_USES, from the second round on (the first record retires nothing)
    assert [i for i, m in enumerate(mine) if m][:6] == [slots * uses + j for j in range(3)] + [2 * slots * uses + j for j in range(3)]


def test_reap_frees_the_completed_and_holds_to_idle_and_a_destroy_cost_each():
    assert DESTROY_S == pytest.approx(1.3817e-3)  # HOLD88M2_RULE.txt's pooled calseg2 constant
    holds = []
    left, t = reap([1.0, 2.0, 5.0], 3.0, 4.5, holds, "tx")
    assert left == [5.0] and t == pytest.approx(4.5 + 2 * DESTROY_S) and holds == [(3.0, t, "tx")]
    left, t = reap([5.0], 3.0, 9.0, holds, "tx")  # nothing complete: no hold
    assert left == [5.0] and t == 3.0 and len(holds) == 1
    left, t = reap([1.0], 3.0, 2.0, holds, "rx")  # freed on an idle device: the destroy's own cost
    assert left == [] and t == pytest.approx(3.0 + DESTROY_S) and len(holds) == 2


# -- the stage loop's lists (PP4 / PP2 roles) ---------------------------------------------------------------------


def loop(data_in, data_out):
    s = StageSends.__new__(StageSends)
    slots, uses = ipc_constants()
    s.data_in, s.data_out = data_in, data_out
    s.received, s.sent, s.copy_free, s.aux_frame = 0, 0, -math.inf, True
    s.hold = {r: HoldCadence(slots, uses) for r in ("rx_ready", "rx_aux", "rx_consumed", "tx_ready", "tx_aux", "tx_consumed")}
    s.hold_slots, s.hold_rx, s.hold_tx = slots, [], []
    return s


@pytest.mark.parametrize("pp", [2, 4])
def test_the_stage_roles_and_their_retirements(pp):
    slots, uses = ipc_constants()
    stages = [loop(k > 0, k < pp - 1) for k in range(pp)]
    first = slots * uses
    for f in range(3 * first):
        for k, s in enumerate(stages):
            if s.data_in:
                s.received += 1
            h = s._hold_in()
            assert (h["rx"] is None) == (k == 0) and (h["tx"] is None) == (k == pp - 1)
            want = first <= f and (f // slots) % uses == 0
            if s.data_in:  # opened ready at the receive; aux_ready and consumed at finish_aux (an aux block travels)
                assert h["retire"] == ({"rx": 1, "aux": 2} if want else {"rx": 0, "aux": 0}), (k, f)
            else:
                assert h["retire"] == {"rx": 0, "aux": 0}
            if s.data_out:
                n = len(s.hold_tx)
                s._hold_send(f, 10.0 * f, 10.0 * f + 1, 10.0 * f + 2, True)
                got = s.hold_tx[n:]
                cons = f >= slots and first <= f - slots and ((f - slots) // slots) % uses == 0
                assert got == ([10.0 * f] if cons else []) + ([10.0 * f + 1, 10.0 * f + 2] if want else []), (k, f)


def test_no_aux_block_releases_consumed_in_the_receive():
    slots, uses = ipc_constants()
    s = loop(True, False)
    s.aux_frame = False
    for f in range(slots * uses + 1):
        s.received += 1
        h = s._hold_in()
    assert h["retire"] == {"rx": 2, "aux": 0}  # ready and consumed, both at the receive


# -- the price: holds in place of EV's rule -------------------------------------------------------------------------


def test_without_the_batch_field_nothing_changes():
    on = run([batch(), batch()], ipc_hold=True)
    off = run([batch(), batch()], ipc_hold=False)
    assert [(o.window, o.target, o.charge) for o in on] == [(o.window, o.target, o.charge) for o in off]
    assert all(o.holds is None for o in on)


def test_ev_s_launch_rule_is_replaced_not_added():
    # EV alone: the flagged launch ends at its own device end
    ev = run([batch(), batch(sync="launch")], ipc_hold=False)
    assert ev[1].window[1] == pytest.approx(ev[1].target)
    # under HOLD with no retired event due: the law's launch, EV's extension not applied
    hm = run([batch(hold=hold([], [])), batch(sync="launch", hold=hold([], []))], ipc_hold=True)
    assert hm[1].window[1] == pytest.approx(hm[1].window[0] + 0.020) and hm[1].window[1] < hm[1].target
    assert hm[1].holds == []
    # an exit flag on the last stage is not applied either
    ex = run([batch(sync="exit", hold=hold([], None))], stage=(3, 4), ipc_hold=True)
    assert ex[0].charge < ex[0].target


def test_a_send_entry_hold_ends_the_launch_at_the_device_s_idle():
    (o,) = run([batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5))], stage=(1, 4))
    assert o.holds[0][2] == "tx" and o.holds[0][1] == pytest.approx(max(o.target, 0.5) + DESTROY_S)
    assert o.window[1] == pytest.approx(max(o.target, 0.5) + DESTROY_S) and o.lists == ([], [])


def test_a_pending_fence_is_not_freed():
    (o,) = run([batch(hold=hold(rx=[], tx=[99.0]))], stage=(1, 4))
    assert o.holds == [] and o.lists == ([], [99.0]) and o.window[1] == pytest.approx(o.window[0] + 0.020)


def test_a_receive_entry_hold_delays_the_launch():
    # the previous forward's device runs to ~0.101; a retired event completed before this receive: it waits for that end
    a, b = run([batch(hold=hold(rx=[], tx=None)), batch(hold=hold(rx=[0.0], tx=None))], stage=(3, 4))
    prev_end = a.target
    assert b.holds[0][2] == "rx" and b.holds[0][1] == pytest.approx(prev_end + DESTROY_S)
    assert b.window[0] == pytest.approx(prev_end + DESTROY_S) and b.window[1] == pytest.approx(prev_end + DESTROY_S + 0.020)
    assert b.window[2] >= prev_end - 1e-12  # its kernels run after the launch restarts


def test_retirements_join_the_list_at_their_fence():
    a, b = run([batch(hold=hold(rx=[], tx=[])), batch(hold=hold(rx=[], tx=[], rx_n=1, aux_n=2))], stage=(1, 4))
    rx, tx = b.lists
    assert rx == [pytest.approx(a.target), pytest.approx(b.target), pytest.approx(b.target)]  # ready before the frame, aux after


def test_the_last_stage_s_finish_aux_holds_its_exit():
    # an event retired at frame 0 completes at its target; frame 1's finish_aux (after run_model) frees it and holds
    a, b = run([batch(hold=hold(rx=[], tx=None, aux_n=2)), batch(hold=hold(rx=[0.03], tx=None, aux_n=1))], stage=(3, 4))
    assert [h[2] for h in b.holds] == ["add_aux"] and b.charge >= b.target - b.now - 1e-12


def test_no_pipeline_no_holds():
    out = run([batch(), batch()], stage=None, ipc_hold=True)
    assert all(o.holds is None for o in out)


# -- the Store copies' fences ----------------------------------------------------------------------------------------


def test_window_of_carries_the_holds_only_when_stated():
    r = SimpleNamespace(device_window=(0, 1, 2, 3))
    assert window_of(r) == (0, 1, 2, 3)
    r.device_target = 2.5
    assert window_of(r) == (0, 1, 2, 3, 2.5)
    r.device_holds = ((0.5, 0.7, "tx"),)
    assert window_of(r) == (0, 1, 2, 3, 2.5, ((0.5, 0.7),))


def test_the_timeline_merges_and_forgets_holds():
    tl = StageTimeline()
    tl.add(0.0, 0.1, 0.0, 0.2, None, ((0.05, 0.2),))
    tl.add(0.3, 0.4, 0.3, 0.5, None, ((0.15, 0.25), (0.45, 0.5)))
    assert tl.hold_end(0.1) == pytest.approx(0.25) and tl.hold_end(0.26) is None and tl.hold_end(0.46) == 0.5
    for i in range(70):
        tl.add(1.0 + i, 1.1 + i, 1.0 + i, 1.2 + i)
    tl.forget_before(100.0)
    assert tl.hold_end(0.1) is None


def copies(timeline, holds=True, steps=((0.0, 0.001, 0.0),), handoff=0.0):
    sc = StreamCopies([{"save": 1}], [timeline], {"save": 0.0}, launched=True, **({"holds": True} if holds else {}))
    sc.counts = {"hold_waits": 0, "hold_wait_s": 0.0} if holds else None
    c = Copy(0, "save", "r", handoff, list(steps), 1)
    sc.queue(c)
    sc.advance(1e9)
    (done,) = sc.done()
    return done, sc


def test_a_fence_created_in_a_hold_returns_at_its_end():
    tl = StageTimeline()
    tl.add(0.0, 0.01, 0.0, 0.02, None, ((0.0, 0.5),))
    c, sc = copies(tl, handoff=0.1)
    assert c.end == pytest.approx(0.5) and sc.counts["hold_waits"] == 1


def test_a_fence_whose_kernel_ends_in_a_hold_returns_at_its_end_chained():
    tl = StageTimeline()
    tl.add(0.0, 0.01, 0.0, 0.3, None, ((0.25, 0.4), (0.4, 0.6)))  # merged to [0.25, 0.6)
    c, _ = copies(tl, handoff=0.02)  # queued behind the forward: device end 0.301 in the hold
    assert c.end == pytest.approx(0.6)


def test_outside_every_hold_and_off_nothing_changes():
    tl = StageTimeline()
    tl.add(0.0, 0.01, 0.0, 0.02, None, ((5.0, 6.0),))
    on, sc = copies(tl, handoff=0.1)
    tl2 = StageTimeline()
    tl2.add(0.0, 0.01, 0.0, 0.02)
    off, _ = copies(tl2, holds=False, handoff=0.1)
    assert on.end == pytest.approx(off.end) and on.waited == pytest.approx(off.waited) and sc.counts["hold_waits"] == 0


# -- HM3 (c): COMPASS_PP_IPC_HOLD_KEND=1, the kernel-launch end ----------------------------------------------------


def test_the_kend_switch(monkeypatch):
    for name in (pp_send.HOLD, pp_send.HOLD_LAUNCHED, pp_send.PP_IPC, pp_send.EVENT_SYNC, pp_send.HOLD_KEND):
        monkeypatch.delenv(name, raising=False)
    assert not pp_send.kend_on() and not pp_send.kend_active()
    monkeypatch.setenv(pp_send.HOLD_KEND, "1")
    with pytest.raises(ValueError, match="without"):
        pp_send.kend_on()  # not under HOLD alone's absence
    monkeypatch.setenv(pp_send.HOLD, "1")
    monkeypatch.setenv(pp_send.HOLD_LAUNCHED, "1")
    assert pp_send.kend_on() and not pp_send.kend_active()  # no PP_IPC / EVENT_SYNC: inert
    monkeypatch.setenv(pp_send.PP_IPC, "1")
    monkeypatch.setenv(pp_send.EVENT_SYNC, "1")
    assert pp_send.kend_active()
    monkeypatch.setenv(pp_send.HOLD_KEND, "2")
    with pytest.raises(ValueError, match="refused"):
        pp_send.kend_on()


def run_k(batches, stage=(1, 4), device_s=0.08, kend=True, laws=LAWS):
    clock = [0.0]
    rec = HostDeviceRecurrence(laws, (), lambda: clock[0], stage, ipc_sync=True, ipc_hold=True, ipc_kend=kend)
    out = []
    for b in batches:
        charge = rec.charge(b, device_s, 0.0)
        out.append(SimpleNamespace(window=rec.window, kend=rec.kernels_end, holds=rec.ipc_holds))
        clock[0] += charge
    return out


def test_kend_is_the_launch_end_before_the_holds():
    (o,) = run_k([batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5))])
    assert o.holds and o.window[1] > o.kend and o.kend == pytest.approx(o.window[0] + 0.020)


def test_a_frame_without_holds_keeps_its_launch_and_the_pool_tail_stays_in():
    # no hold: kend is the whole launch, a long (launch-pool-tail-like) W_launch included
    long = {k: dict(v, W_launch=[0.150, 0.0, 0.0]) for k, v in LAWS.items()}
    (o,) = run_k([batch(hold=hold(rx=[], tx=[]))], laws=long)
    assert o.holds == [] and o.kend == pytest.approx(o.window[1]) and o.window[1] == pytest.approx(o.window[0] + 0.150)


def test_off_kend_is_none_and_hm2_is_unchanged():
    on = run_k([batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5))], kend=False)
    assert on[0].kend is None
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, (), lambda: clock[0], (1, 4), ipc_sync=True, ipc_hold=True)
    rec.charge(batch(hold=hold(rx=[], tx=[0.0], copy_free=0.5)), 0.08, 0.0)
    assert rec.window == on[0].window


def test_window_of_states_kend_only_with_it():
    r = SimpleNamespace(device_window=(0, 1, 2, 3), device_target=2.5, device_holds=((0.5, 0.7, "tx"),))
    assert window_of(r) == (0, 1, 2, 3, 2.5, ((0.5, 0.7),))
    r.device_kend = 0.4
    assert window_of(r) == (0, 1, 2, 3, 2.5, ((0.5, 0.7),), 0.4)


def test_launched_spreads_the_work_over_the_kernel_launch():
    tl, tk = StageTimeline(), StageTimeline()
    tl.add(0.0, 1.0, 0.0, 2.0, 2.0, ((0.4, 1.0),))
    tk.add(0.0, 1.0, 0.0, 2.0, 2.0, ((0.4, 1.0),), 0.4)
    assert tl.launched(0.2) == pytest.approx(0.4)  # 0.2 / 1.0 of the run, over the held launch
    assert tk.launched(0.2) == pytest.approx(1.0)  # 0.2 / 0.4 of it, over the kernel launch
    assert tk.launched(0.5) == pytest.approx(2.0)  # past the kernels: all of it is queued ahead
    t2 = StageTimeline()
    t2.add(0.0, 1.0, 0.0, 2.0, 2.0, ((0.4, 1.0),), 1.0)  # kend = l1: as without it
    assert t2.launched(0.2) == tl.launched(0.2) and t2.launched(0.7) == tl.launched(0.7)


def test_a_copy_queued_after_the_kernels_waits_for_the_whole_frame_and_keeps_its_place():
    tk = StageTimeline()
    tk.add(0.0, 1.0, 0.0, 2.0, 2.0, (), 0.4)
    c, _ = copies(tk, handoff=0.5)  # enqueued in the held part of the launch (no hold window here)
    assert c.end == pytest.approx(2.0 + 0.001)  # behind the frame's kernels, then its own
