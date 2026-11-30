# SPDX-License-Identifier: MIT
"""``COMPASS_PP_IPC_EVENT_SYNC=1`` (#3720 item 51, under ``COMPASS_PP_IPC=1``): ATOM's IPC boundary makes each ring slot's
interprocess event at its first record and every ``EVENT_USES`` records after (`atom.distributed.pp_ipc._Rotating`), and
the host then waits for its device to finish all it queued (on #3720's CAL a stage's launch on those frames ended within
0.1 ms of its own forward's device end). `pp_send.EventCadence` counts the records as `_Rotating` does, `pp_send.sync_site`
says where ATOM makes the event (inside the launch, or after it on the last stage with an aux block), and
`HostDeviceRecurrence` ends a flagged launch (or exit) no earlier than its target's device end. No fitted constant;
``SLOTS`` and ``EVENT_USES`` are read from pp_ipc's source. Unset, nothing changes."""

from types import SimpleNamespace

import pytest

from atom.compass.runner import pp_send
from atom.compass.runner.overrides import HostDeviceRecurrence
from atom.compass.runner.pp_send import EventCadence, ipc_constants, sync_site

LAWS = {
    "middle": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.020, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
    "prefill": {"E": [0.0, 0.0, 0.0], "W_pre": [0.001, 0.0, 0.0], "W_launch": [0.020, 0.0, 0.0],
                "W_post": [0.0001, 0.0, 0.0], "W_recv": [0.0, 0.0, 0.0]},
}


def batch(output=False, sync=None):
    b = SimpleNamespace(total_seqs_num_prefill=1, total_tokens_num=8192, total_seqs_num=1)
    b.produces_output = lambda: output
    if sync is not None:
        b.compass_ipc_sync = sync
    return b


def run_forwards(batches, ipc_sync=True, stage=(1, 4), device_s=0.08):
    clock = [0.0]
    rec = HostDeviceRecurrence(LAWS, (), lambda: clock[0], stage, ipc_sync=ipc_sync)
    out = []
    for b in batches:
        charge = rec.charge(b, device_s, 0.0)
        out.append((rec.window, rec.target_end, charge, rec.ipc_synced))
        clock[0] += charge
    return out


# -- the switch and the constants ------------------------------------------------------


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(pp_send.EVENT_SYNC, raising=False)
    assert not pp_send.event_sync_on()
    monkeypatch.setenv(pp_send.EVENT_SYNC, "1")
    assert pp_send.event_sync_on()
    monkeypatch.setenv(pp_send.EVENT_SYNC, "0")
    assert not pp_send.event_sync_on()


def test_the_constants_are_pp_ipc_s_read_from_its_source():
    from atom.distributed import pp_ipc

    assert ipc_constants() == (pp_ipc.SLOTS, pp_ipc.EVENT_USES)
    assert pp_send.SLOTS == pp_ipc.SLOTS


def test_the_cadence_is_pp_ipc_s_rotating(monkeypatch):
    from atom.distributed import pp_ipc

    class Stub:  # stands in for torch.cuda.Event: nothing on a device
        def __init__(self, *a, **kw):
            pass

        def ipc_handle(self):
            return b"h"

        def record(self, stream=None):
            pass

    monkeypatch.setattr(pp_ipc.torch.cuda, "Event", Stub)
    rot = pp_ipc._Rotating(SimpleNamespace(add=lambda e, s: None))
    slots, uses = ipc_constants()
    cad = EventCadence(slots, uses)
    made = []
    for i in range(10 * slots * uses):
        k = i % slots
        theirs = rot.record(k, None) is not None
        mine = cad.record(k)
        assert mine == theirs, i
        made.append(mine)
    # three running frames every SLOTS x EVENT_USES, from the first
    assert [i for i, m in enumerate(made) if m][:6] == [0, 1, 2, slots * uses, slots * uses + 1, slots * uses + 2]


# -- where ATOM makes it ------------------------------------------------------------------


def test_the_site_follows_pp_ipc():
    # a sender makes ready/aux_ready at its send, inside run_model
    assert sync_site(True, True, False, True) == "launch"
    # a middle stage's consumed at finish_aux, inside run_model (before its own send)
    assert sync_site(True, False, True, True) == "launch"
    # the last stage's consumed at finish_aux, after run_model, when an aux block travels ...
    assert sync_site(False, False, True, True) == "exit"
    # ... and in its receive when none does
    assert sync_site(False, False, True, False) == "launch"
    assert sync_site(True, False, False, True) is None and sync_site(False, False, False, False) is None


def test_a_two_stage_pipeline_flags_both_ends_on_the_same_frames():
    slots, uses = ipc_constants()
    send, release = EventCadence(slots, uses), EventCadence(slots, uses)
    s0 = [sync_site(True, send.record(n % slots), False, True) for n in range(3 * slots * uses)]
    s1 = [sync_site(False, False, release.record(n % slots), True) for n in range(3 * slots * uses)]
    assert [n for n, s in enumerate(s0) if s] == [n for n, s in enumerate(s1) if s]
    assert {s for s in s0 if s} == {"launch"} and {s for s in s1 if s} == {"exit"}


# -- the price ------------------------------------------------------------------------


def test_a_flagged_launch_ends_at_its_own_device_end():
    (w0, t0, c0, s0), (w1, t1, c1, s1) = run_forwards([batch(), batch(sync="launch")])
    assert s0 is None and w0[1] == pytest.approx(w0[0] + 0.020)  # unflagged: the law's launch
    assert s1 == "launch" and w1[1] == pytest.approx(t1) and w1[1] > w1[0] + 0.020
    assert w1[0] == pytest.approx(w0[1] + 0.001)  # the launch still starts where it did


def test_off_the_flag_is_ignored():
    on = run_forwards([batch(), batch(sync="launch")], ipc_sync=False)
    off = run_forwards([batch(), batch()], ipc_sync=False)
    assert [o[:3] for o in on] == [o[:3] for o in off]
    assert all(o[3] is None for o in on)


def test_an_exit_flag_leaves_no_earlier_than_its_target():
    (w, t, c, s), = run_forwards([batch(sync="exit")], stage=(3, 4))
    assert s == "exit" and c >= t - 1e-12  # the charge runs from 0: the exit at the target's end or later
    (w2, t2, c2, s2), = run_forwards([batch()], stage=(3, 4))
    assert c2 < t2  # a middle chunk otherwise leaves at its launch end


def test_without_a_pipeline_nothing_is_flagged_or_priced():
    # no PP: no stage loop sets compass_ipc_sync, and a batch without it prices as before
    on = run_forwards([batch(), batch()], ipc_sync=True, stage=None)
    off = run_forwards([batch(), batch()], ipc_sync=False, stage=None)
    assert [o[:3] for o in on] == [o[:3] for o in off]
