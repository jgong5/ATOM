# SPDX-License-Identifier: MIT
"""``COMPASS_KV_SERVE_LAST_WAIT=1`` (item 46, #3720): the last prefill stage
queues its forwards and its KV write calls wait the link's
``serve_device_wait_last`` of that backlog (fitted on CAL records by
`atom.compass.fit.serve_last_wait`); unset, the last stage keeps no queue.
"""

import dataclasses
import math
from types import SimpleNamespace

import pytest
from test_kv_remote_prefill import L
from test_kv_stage_serve import SERVE, served  # noqa: F401  (the fixture)

from atom.compass.fit import serve_last_wait as slw
from atom.compass.kv import Scope, connector
from atom.compass.kv.transfer import DeviceQueue, StageServe, TransferModel

PAIR = ("engine-D", 0)
WINDOW = (0.0, 1.0, 0.0, 20.0)


@pytest.fixture
def last_wait(monkeypatch):
    monkeypatch.setenv(connector.SERVE_LAST_WAIT, "1")


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(connector.SERVE_LAST_WAIT, raising=False)
    assert not connector.serve_last_wait()
    monkeypatch.setenv(connector.SERVE_LAST_WAIT, "1")
    assert connector.serve_last_wait()
    monkeypatch.setenv(connector.SERVE_LAST_WAIT, "0")
    assert not connector.serve_last_wait()


def test_unset_the_last_stage_keeps_no_queue(served):  # noqa: F811
    stage = served.last
    assert not stage._queue_last
    stage.served_forward(WINDOW)
    assert not stage._queue._windows


def test_set_the_last_stage_queues_its_forwards_and_its_calls_wait(last_wait, served):  # noqa: F811
    stage, rt = served.last, served.rts["engine-P-pp2"]
    assert stage._queue_last
    stage.served_forward(WINDOW)
    assert len(stage._queue._windows) == 1
    # The run prices the last stage's ServeModel with its own wait; here the
    # fixture's SERVE (device_wait 1.0) applies: the calls wait the backlog as
    # the middle stage's do in test_kv_stage_serve.
    stage._serve_take(PAIR, "t", 0.5, 2)
    rt.conn.grants.append((1.0, {}))
    rt.advance_to(1.0)
    assert not stage.has_pending_work()
    (notice,) = [e for e in rt.send_log if ":kv_write_done" in e[0]]
    assert notice[2] == pytest.approx(1.0 + 19.0 + (1.0 + 2.0) + 0.1 + 2.0 + L)


def _models(n=4):
    m = TransferModel(1e-4, 1e9, 4, serve=SERVE)
    return tuple(m for _ in range(n))


def test_the_run_gives_the_last_stage_its_own_wait():
    from atom.compass.run import last_stage_wait

    spec = SimpleNamespace(values={"interconnect.inter_node.serve_device_wait_last": 0.1})
    out = last_stage_wait(_models(), spec, Scope.INTER_NODE)
    assert [m.serve.device_wait for m in out] == [SERVE.device_wait] * 3 + [0.1]
    assert dataclasses.replace(out[-1].serve, device_wait=SERVE.device_wait) == SERVE


def test_the_run_refuses_the_switch_without_the_field():
    from atom.compass.run import last_stage_wait

    with pytest.raises(ValueError, match="serve_device_wait_last"):
        last_stage_wait(_models(), SimpleNamespace(values={}), Scope.INTER_NODE)
    with pytest.raises(ValueError, match="share"):
        last_stage_wait(_models(), SimpleNamespace(values={"interconnect.inter_node.serve_device_wait_last": 1.5}), Scope.INTER_NODE)


# -- the fit ------------------------------------------------------------------

#: 8-byte calls at 8 B/s, no fixed cost, one write: a call is 1 s of bytes.
FIT_SERVE = dataclasses.replace(SERVE, chunk_bytes=8, call_bandwidth_bytes_per_s=8.0, call_s=0.0, gather_s=0.0,
                                gather_one_s=0.0, stagger_s=0.0, device_wait=0.2, writes=1)


def _segment(name, true_wait, shift):
    """Transfers whose recorded ends are the serve model's at `true_wait` on a
    busy stage (one long forward after another)."""
    fw = [(shift + 10.0 * i, shift + 10.0 * i + 1.0, shift + 10.0 * i, shift + 10.0 * i + 9.0) for i in range(20)]
    arr = [(shift + 3.0 + 10.0 * i, 24) for i in range(18)]
    seg = slw.Segment(name, [(a, a, nb) for a, nb in arr], fw, list(range(len(arr))))
    ends = slw.replay(seg, FIT_SERVE, true_wait)
    seg.transfers = [(a, e, nb) for (a, _, nb), e in zip(seg.transfers, ends)]
    return seg


def test_the_fit_recovers_the_wait_its_records_were_priced_at():
    segs = [_segment(n, 0.1, s) for n, s in (("a", 0.0), ("b", 1000.0), ("c", 2000.0))]
    rep = slw.fit(segs, FIT_SERVE)
    assert rep["wait"] == 0.1
    assert all(v["pick"] == 0.1 for v in rep["loso"].values())
    assert rep["passed"] and rep["better"] == 3 and rep["fold_mean"] < 1e-9 < rep["base_mean"]


def test_the_fit_keeps_no_wait_when_the_records_waited_for_none():
    segs = [_segment(n, 0.0, s) for n, s in (("a", 0.0), ("b", 1000.0), ("c", 2000.0))]
    rep = slw.fit(segs, FIT_SERVE)
    assert rep["wait"] == 0.0 and not rep["passed"]


def test_the_replay_is_the_connector_s_serve_model():
    """`replay` alone on one transfer = `StageServe.advance` on the same queue."""
    seg = _segment("a", 0.1, 0.0)
    one = slw.Segment("one", seg.transfers[:1], seg.forwards, [0])
    q = DeviceQueue()
    for f in seg.forwards:
        q.add(*f)
    job = StageServe(dataclasses.replace(FIT_SERVE, device_wait=0.1), seg.transfers[0][0], seg.transfers[0][2])
    assert slw.replay(one, FIT_SERVE, 0.1)[0] == pytest.approx(job.advance(math.inf, q))
