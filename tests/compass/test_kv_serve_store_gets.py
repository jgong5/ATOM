# SPDX-License-Identifier: MIT
"""``COMPASS_KV_SERVE_STORE_GETS=1`` (item 46, #3720): a serving prefill stage's
P->D calls share its NIC with the Store gets of the rank on it, each get in
service at a call's ask weighing the link's ``serve_get_weight`` of a transfer
(`transfer.settle_shared`'s ``extra``). The Store's head hands each load
window's get to the stage on its rank's NIC: its own at once, a later stage's
on the Store metadata it sends (`stage_stream`). Unset, nothing changes.
"""

import dataclasses
import math
import weakref
from types import SimpleNamespace

import pytest
from test_kv_remote_prefill import L
from test_kv_serve_share_nic import SERVE as SHARE_SERVE, _alone
from test_kv_stage_serve import served  # noqa: F401  (the fixture)

from atom.compass.fit import serve_get_weight as sgw
from atom.compass.kv import Scope, connector, stage_stream
from atom.compass.kv.transfer import DeviceQueue, NicGets, StageServe, settle_shared

PAIR = ("engine-D", 0)


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(connector.SERVE_STORE_GETS, raising=False)
    assert not connector.serve_store_gets()
    monkeypatch.setenv(connector.SERVE_STORE_GETS, "1")
    assert connector.serve_store_gets()


def test_gets_in_service():
    g = NicGets()
    g.add(1.0, 2.0)
    g.add(1.5, 3.0)
    g.add(4.0, 4.0)  # empty: not kept
    assert [g.in_service(t) for t in (0.5, 1.0, 1.7, 2.0, 2.5, 3.0)] == [0, 1, 2, 1, 1, 0]
    g.forget_before(2.5)
    assert g.in_service(1.7) == 1


def test_without_extra_settle_shared_is_unchanged():
    a = StageServe(SHARE_SERVE, 0.0, 40)
    settle_shared([a], 1e9, DeviceQueue(), extra=None)
    assert a.done == _alone(0.0, 40)


def test_a_get_in_service_shares_the_nic_as_its_weight():
    """One transfer beside one get at weight 1 moves as two transfers do."""
    a, b = StageServe(SHARE_SERVE, 0.0, 40), StageServe(SHARE_SERVE, 0.0, 40)
    settle_shared([a, b], 1e9, DeviceQueue())
    c = StageServe(SHARE_SERVE, 0.0, 40)
    settle_shared([c], 1e9, DeviceQueue(), extra=lambda e: 1.0)
    assert c.done == pytest.approx(a.done)
    d = StageServe(SHARE_SERVE, 0.0, 40)
    settle_shared([d], 1e9, DeviceQueue(), extra=lambda e: 0.5)
    assert _alone(0.0, 40) < d.done < a.done


@pytest.fixture
def gets_on(monkeypatch):
    monkeypatch.setenv(connector.SERVE_STORE_GETS, "1")
    monkeypatch.setenv("COMPASS_KV_SERVE_SHARE_NIC", "1")
    monkeypatch.setattr(connector, "_GET_WEIGHT", [1.0])


def test_a_stage_s_write_slows_under_its_rank_s_gets(gets_on, served, monkeypatch):  # noqa: F811
    stage, rt = served.last, served.rts["engine-P-pp2"]
    assert stage._gets is not None and stage._get_w == 1.0
    monkeypatch.setattr(connector, "_SERVING", weakref.WeakSet([stage]))
    connector.add_gets([(0.0, 100.0)])  # a get in service throughout
    stage._serve_take(PAIR, "t", 0.5, 2)
    rt.conn.grants.append((1.0, {}))
    rt.advance_to(1.0)
    stage.has_pending_work()
    (notice,) = [e for e in rt.send_log if ":kv_write_done" in e[0]]
    alone = 1.0 + (1.0 + 2.0) + 0.1 + 2.0  # test_kv_stage_serve's last stage
    assert notice[2] == pytest.approx(1.0 + (1.0 + 2.0) + 0.1 + 4.0 + L)  # its bytes at half the rate
    assert notice[2] > alone + L


def test_the_run_reads_the_weight_or_refuses():
    from atom.compass.run import serve_get_weight

    ok = SimpleNamespace(values={"interconnect.inter_node.serve_get_weight": 0.5})
    assert serve_get_weight(ok, Scope.INTER_NODE) == 0.5
    with pytest.raises(ValueError, match="serve_get_weight"):
        serve_get_weight(SimpleNamespace(values={}), Scope.INTER_NODE)


# -- the Store's head ------------------------------------------------------------


def test_the_stream_reports_each_load_window_s_get():
    tl = [stage_stream.StageTimeline() for _ in range(2)]
    copies = stage_stream.StreamCopies([{"load": 1, "save": 1}] * 2, tl, {"load": 0.0, "save": 0.25})
    seen = []
    copies.on_get = lambda k, s, e: seen.append((k, s, e))
    c = stage_stream.Copy(rank=1, kind="load", req=None, handoff=2.0, steps=[(0.5, 0.1, 0.0), (0.25, 0.1, 0.0)], chunks=2)
    copies.queue(c)
    copies.advance(100.0)
    assert seen[0] == (1, 2.0, 2.5)
    assert seen[1][0] == 1 and seen[1][2] - seen[1][1] == pytest.approx(0.25)


def test_the_head_hands_gets_to_the_stage_on_their_nic(monkeypatch):
    from atom.compass.kv.mooncake_store import StoreShell

    got = []
    monkeypatch.setattr(connector, "add_gets", lambda g: got.extend(g))
    monkeypatch.setattr(stage_stream, "_GETS_OUT", {})
    shell = SimpleNamespace(_per_stage=1)
    StoreShell._record_get(shell, 0, 1.0, 2.0)
    StoreShell._record_get(shell, 2, 3.0, 4.0)
    assert got == [(1.0, 2.0)] and stage_stream._GETS_OUT == {2: [(3.0, 4.0)]}


def test_a_composite_metadata_carries_the_gets():
    inner = SimpleNamespace(compass_gets={1: [(0.0, 1.0)]})
    assert stage_stream._gets_of(SimpleNamespace(metas=[SimpleNamespace(), inner])) == {1: [(0.0, 1.0)]}
    assert stage_stream._gets_of(SimpleNamespace()) is None


# -- the fit ------------------------------------------------------------------------

FIT_SERVE = dataclasses.replace(SHARE_SERVE, chunk_bytes=8, call_bandwidth_bytes_per_s=8.0, call_s=0.0, writes=1)


def _stage(w, shift):
    tr = [(shift + 3.0 * i, shift + 3.0 * i, 24) for i in range(12)]
    gets = [(shift + 3.0 * i + 0.5, shift + 3.0 * i + 2.5) for i in range(0, 12, 2)]
    st = sgw.Stage(k=0, transfers=tr, forwards=[], keep=list(range(len(tr))), gets=gets)
    ends = sgw.replay(st, FIT_SERVE, w, None)
    st.transfers = [(a, e, nb) for (a, _, nb), e in zip(tr, ends)]
    return st


def test_the_fit_recovers_the_weight_its_records_were_priced_at():
    segs = {n: [_stage(0.5, s)] for n, s in (("a", 0.0), ("b", 100.0), ("c", 200.0))}
    rep = sgw.fit(segs, FIT_SERVE, None)
    assert rep["weight"] == 0.5 and rep["passed"] and rep["better"] == 3


def test_a_later_stage_takes_its_gets_off_the_metadata(monkeypatch):
    """`stage_stream._install_stage` under the switch: the stage's hook hands
    its rank's gets from the Store metadata to its serving connector, and still
    forwards the call (the same name `connector` is local to the hook further
    down, for COMPASS_STORE_GET_PD)."""
    monkeypatch.setenv(connector.SERVE_STORE_GETS, "1")
    monkeypatch.setenv(stage_stream.GET_PD_ENV, "1")
    got = []
    monkeypatch.setattr(connector, "add_gets", lambda g: got.extend(g))
    monkeypatch.setattr(connector, "drain_pd_delta", lambda: [])
    sent = []
    transport = SimpleNamespace(_kv_status_send=SimpleNamespace(send=lambda b, copy=False: sent.append(b)))
    calls = []

    def inner(name, *args, **kwargs):
        calls.append(name)
        return SimpleNamespace(device_window=(0.0, 1.0, 0.0, 2.0))

    mgr = SimpleNamespace(call_func=inner)
    engine = SimpleNamespace(pp_rank=2, runner_mgr=mgr)
    from atom.utils import clock

    monkeypatch.setattr(clock, "installed", lambda: SimpleNamespace(read_clock=lambda: 5.0))
    stage_stream._install_stage(engine, transport)
    meta = SimpleNamespace(compass_gets={2: [(1.0, 2.0)], 3: [(9.0, 9.5)]})
    mgr.call_func("process_kvconnector_output", meta)
    mgr.call_func("forward", object())
    assert got == [(1.0, 2.0)] and calls == ["process_kvconnector_output", "forward"] and len(sent) == 1
