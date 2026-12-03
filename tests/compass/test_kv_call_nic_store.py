# SPDX-License-Identifier: MIT
"""``COMPASS_KV_CALL_NIC_STORE=1`` (#3720 L6 e8sfu), under ``COMPASS_KV_CALL_NIC_PS=1`` and ``COMPASS_STORE_STAGE_STREAM=1``: each
rank's Store get / put windows, as the Store's head decides them on its stage streams, join the fair-share fluid of the serving stage
on the rank's NIC -- the head's own stage at once, a later stage's with the next Store metadata. Unset, nothing is called or sent."""

from types import SimpleNamespace

import pytest

from atom.compass.kv import connector, mooncake_store, stage_stream, transfer
from atom.compass.kv.stage_stream import Copy, StageTimeline, StreamCopies
from atom.compass.kv.transfer import NicPS, PSLaw

PS = PSLaw(call_ps_c0_s=0.1, call_ps_solo_bytes_per_s=4.0, call_ps_nic_bytes_per_s=6.0, call_ps_get_weight=1.5,
           call_ps_put_weight=0.5, call_ps_issue_hold_s=0.0)


@pytest.fixture
def clean(monkeypatch):
    for env in (connector.CALL_NIC_STORE, transfer.CALL_NIC_PS):
        monkeypatch.delenv(env, raising=False)
    stage_stream._WINDOWS_OUT.clear()
    yield monkeypatch
    stage_stream._WINDOWS_OUT.clear()


def copies():
    return StreamCopies([{"load": 1, "save": 1}], [StageTimeline()], {"load": 0.0, "save": 0.0})


def test_a_load_reports_each_window_s_get_and_a_save_each_put():
    seen = []
    sc = copies()
    sc.on_window = lambda k, kind, s, e: seen.append((k, kind, round(s, 9), round(e, 9)))
    sc.queue(Copy(0, "load", "l", 1.0, [(0.2, 0.01, 0.0), (0.3, 0.01, 0.05)], 8))
    sc.queue(Copy(0, "save", "s", 2.0, [(0.0, 0.02, 0.4), (0.1, None, 0.0)], 4))
    sc.advance(100.0)
    gets = [x for x in seen if x[1] == "get"]
    puts = [x for x in seen if x[1] == "put"]
    assert gets == [(0, "get", 1.0, 1.2), (0, "get", 1.21, 1.51)]  # window 1 after window 0's unpack kernel
    assert puts == [(0, "put", 2.02, 2.42)]  # after the pack kernel; a step with no kernel puts nothing


def test_unset_nothing_is_called():
    sc = copies()
    assert sc.on_window is None
    sc.queue(Copy(0, "load", "l", 1.0, [(0.2, 0.01, 0.0)], 8))
    sc.advance(100.0)  # no hook: as before


def test_the_windows_reach_the_serving_stage_s_fluid(clean):
    st = SimpleNamespace(_nic=NicPS(PS))
    other = SimpleNamespace(_nic=None)  # a stage without the fluid takes nothing
    clean.setattr(connector, "_SERVING", [st, other])
    connector.add_store_windows([("get", 1.0, 2.0), ("put", 1.5, 3.0)])
    assert st._nic.gets.count(1.5) == 1 and st._nic.puts.count(2.0) == 1 and st._nic.gets.count(2.5) == 0


def test_the_head_routes_a_rank_s_window_to_its_stage(clean):
    shell = SimpleNamespace(_per_stage=2)
    got = []
    clean.setattr(connector, "add_store_windows", lambda items: got.extend(items))
    rec = mooncake_store.StoreShell._record_window
    rec(shell, 0, "get", 1.0, 2.0)  # stage 0's first rank: at once
    rec(shell, 1, "get", 1.0, 2.0)  # stage 0's second rank: not on the served NIC
    rec(shell, 2, "put", 3.0, 4.0)  # stage 1's first rank: with the next metadata
    assert got == [("get", 1.0, 2.0)] and stage_stream._WINDOWS_OUT == {1: [("put", 3.0, 4.0)]}


def test_the_windows_ride_the_metadata_and_a_composite_s(clean):
    stage_stream.windows_out(2, "get", 1.0, 2.0)
    meta = SimpleNamespace(metas=[SimpleNamespace(), SimpleNamespace(compass_nic_windows={2: [("get", 1.0, 2.0)]})])
    assert stage_stream._windows_of(meta) == {2: [("get", 1.0, 2.0)]}
    assert stage_stream._windows_of(SimpleNamespace()) is None


def test_the_refusals(clean, tmp_path):
    clean.setenv(connector.CALL_NIC_STORE, "1")
    with pytest.raises(ValueError, match="COMPASS_KV_CALL_NIC_PS"):
        connector.ps_law_check(None, object(), True)
    assert connector.ps_law_check(None, object(), False) is None  # decode: inert
