# SPDX-License-Identifier: MIT
"""An engine whose workers run `CompassModelRunner` answers its KV aggregation
poll itself, with what ATOM's pipelined poll returns from the simulated
workers' empty replies, where every leaf connector's worker is a
`SimulatedKVConnector` keeping its `get_finished`; under `COMPASS_AGG_CHECK`
the poll still goes to the workers, and a reply that is missing or not empty
raises. No device."""

import logging
import queue
import threading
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
    mgr.kv_progress_event = threading.Event()
    return mgr


def _register(monkeypatch, name, module, worker_class):
    """Register connector `name`'s worker half as `module`'s `worker_class`."""
    entry = KVConnectorFactory._registry[name]
    entry = dict(entry, worker_module=module, worker_class=worker_class)
    monkeypatch.setitem(KVConnectorFactory._registry, name, entry)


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
    # Set as each rank's reply would: the engine's wait for KV progress ends.
    assert mgr.kv_progress_event.is_set()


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
    _register(monkeypatch, "compass", __name__, "_Reporting")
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
    subs = [{"kv_connector": "compass"}, {"kv_connector": "lmcache_offload"}]
    multi = SimpleNamespace(
        kv_transfer_config={"kv_connector": "multi", "connectors": subs}
    )
    # The second leaf simulated, as `lmcache_offload.substitute` registers it.
    simulated = SimulatedKVConnector.__module__, SimulatedKVConnector.__name__
    _register(monkeypatch, "lmcache_offload", *simulated)
    assert compass_run._simulated_leaves(multi) is None
    assert compass_run._simulated_leaves(_config()) is None
    # Behind a simulated first leaf, a second whose worker reports.
    _register(monkeypatch, "lmcache_offload", __name__, "_Reporting")
    assert "leaf 'lmcache_offload'" in compass_run._simulated_leaves(multi)
    none = SimpleNamespace(kv_transfer_config=None)
    assert "no leaf connector" in compass_run._simulated_leaves(none)
