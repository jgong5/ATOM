# SPDX-License-Identifier: MIT
"""An engine whose workers run `CompassModelRunner` answers its KV aggregation
poll itself, with what ATOM's pipelined poll returns from the simulated
workers' empty replies, where every leaf connector's worker is a
`SimulatedKVConnector` keeping its `get_finished`; under `COMPASS_AGG_CHECK`
the poll still goes to the workers, and a reply that is missing or not empty
raises. No device."""

import logging
import queue
from types import SimpleNamespace

import pytest

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.async_proc import AsyncIOProcManager
from compass.core import runtime as clock
from compass.engines.atom import run as compass_run
from compass.engines.atom.kv.connector import SimulatedKVConnector

POLL = "async_proc_aggregation"


class _Ring:
    def __init__(self):
        self.sent = []

    def enqueue(self, msg):
        self.sent.append(msg)


class _Reporting(SimulatedKVConnector):
    """A simulated worker that reports a finished receive."""

    def get_finished(self):
        return set(), {"r"}


def _config(connector="compass"):
    return SimpleNamespace(
        kv_transfer_config={"kv_connector": connector, "kv_role": "kv_consumer"}
    )


def _atom_gather():
    """ATOM's own `call_func_with_aggregation`, under any answer an earlier
    `engine()` of this process installed."""
    f = AsyncIOProcManager.call_func_with_aggregation
    while getattr(f, "compass_answered", False):
        f = f.__wrapped__
    return f


def _manager(runner="CompassModelRunner", ranks=2):
    mgr = object.__new__(AsyncIOProcManager)
    mgr.proc_num, mgr.runner_label = ranks, runner
    mgr.label = f"AsyncIOProcManager({runner})"
    mgr.kv_output_aggregator = mgr._pending_kv_aggregation = None
    mgr.kv_outputs_queues = [queue.Queue() for _ in range(ranks)]
    mgr.rpc_broadcast_mq = _Ring()
    return mgr


def _reporting_compass(monkeypatch):
    """Register `compass`'s worker half as `_Reporting`."""
    entry = KVConnectorFactory._registry["compass"]
    entry = dict(entry, worker_module=__name__, worker_class="_Reporting")
    monkeypatch.setitem(KVConnectorFactory._registry, "compass", entry)


@pytest.fixture
def answered(monkeypatch):
    monkeypatch.setattr(
        AsyncIOProcManager, "call_func_with_aggregation", _atom_gather()
    )
    compass_run._answer_kv_aggregation(_config())
    monkeypatch.setattr(clock, "installed", lambda: object())
    monkeypatch.delenv(compass_run.AGG_CHECK, raising=False)
    return monkeypatch


def test_a_simulated_engine_answers_its_poll_with_no_worker_call(answered):
    mgr = _manager()
    for _ in range(3):
        out = mgr.call_func_with_aggregation(POLL)
        assert out is not None and out.is_empty()
    assert mgr.rpc_broadcast_mq.sent == []
    assert mgr.kv_output_aggregator.world_size == 2


@pytest.mark.parametrize(
    "runner, installed", [("ModelRunner", True), ("CompassModelRunner", False)]
)
def test_a_real_runner_or_no_clock_still_asks_the_workers(answered, runner, installed):
    if not installed:
        answered.setattr(clock, "installed", lambda: None)
    mgr = _manager(runner)
    assert mgr.call_func_with_aggregation(POLL) is None  # no reply in yet
    assert mgr.rpc_broadcast_mq.sent == [(POLL,)]


def test_under_the_check_the_workers_answer_and_each_reply_must_be_empty(answered):
    answered.setenv(compass_run.AGG_CHECK, "1")
    mgr = _manager()
    for q in mgr.kv_outputs_queues:
        q.put(KVConnectorOutput(finished_sending=set(), finished_recving=set()))
    out = mgr.call_func_with_aggregation(POLL)
    assert out is not None and out.is_empty()
    # ATOM's pipelined poll: the first call's and the next one's.
    assert mgr.rpc_broadcast_mq.sent == [(POLL,), (POLL,)]
    mgr.kv_outputs_queues[0].put(KVConnectorOutput())
    mgr.kv_outputs_queues[1].put(KVConnectorOutput(finished_sending={"r"}))
    with pytest.raises(RuntimeError, match=f"{compass_run.AGG_CHECK}: .* not empty"):
        mgr.call_func_with_aggregation(POLL)


def test_under_the_check_a_missing_reply_raises(answered):
    answered.setenv(compass_run.AGG_CHECK, "1")
    mgr = _manager()
    mgr.kv_outputs_queues[0].put(KVConnectorOutput())
    with pytest.raises(RuntimeError, match=f"{compass_run.AGG_CHECK}: .* did not come"):
        mgr.call_func_with_aggregation(POLL)


def test_a_leaf_whose_simulated_worker_reports_leaves_every_poll_to_the_workers(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        AsyncIOProcManager, "call_func_with_aggregation", _atom_gather()
    )
    _reporting_compass(monkeypatch)
    monkeypatch.setattr(clock, "installed", lambda: object())
    monkeypatch.delenv(compass_run.AGG_CHECK, raising=False)
    with caplog.at_level(logging.INFO, logger=compass_run.__name__):
        compass_run._answer_kv_aggregation(_config())
    call = AsyncIOProcManager.call_func_with_aggregation
    assert not getattr(call, "compass_answered", False)
    left = "compass: KV aggregation left to the workers: leaf 'compass'"
    assert any(left in r.getMessage() for r in caplog.records)
    mgr = _manager()
    assert mgr.call_func_with_aggregation(POLL) is None  # no reply in yet
    assert mgr.rpc_broadcast_mq.sent == [(POLL,)]


def test_every_leaf_of_a_multi_is_read(monkeypatch):
    multi = SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "multi",
            "connectors": [{"kv_connector": "compass"}, {"kv_connector": "compass"}],
        }
    )
    assert compass_run._simulated_leaves(multi) is None
    assert compass_run._simulated_leaves(_config()) is None
    _reporting_compass(monkeypatch)
    assert "leaf 'compass'" in compass_run._simulated_leaves(multi)
    none = SimpleNamespace(kv_transfer_config=None)
    assert "no leaf connector" in compass_run._simulated_leaves(none)
