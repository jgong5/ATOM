# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's adapter at TP and DP width above one: the LP an engine core process
runs, the channels its sockets carry, the coordinator's poll, the request counts
an engine core sends its coordinator, a step charged once on the engine LP's clock
whatever the TP width, and the reason a run ends on. vLLM is a stand-in but for the
`WorkerProc` of a TP rank's step, vLLM's own where it is installed."""

import contextlib
import importlib.util
import logging
import math
import queue
import sys
import threading
import time
from concurrent.futures import Future
from socket import setdefaulttimeout
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import zmq

import compass.engines
from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.core.clock import NER, ClockAbort, ClockAuthority, LpId
from compass.core.clock_transport import connect, serve
from compass.engines.vllm import plugin
from compass.engines.vllm.clock_modules import CLOCK_MODULES

if importlib.util.find_spec("vllm"):  # before a test's stand-ins
    from vllm.v1.executor.multiproc_executor import WorkerProc
else:

    class WorkerProc:
        """Its answer to a step's error: only the output's rank passes it on."""

        def _execute_worker_rpc(self, rpc_request):
            method, args, kwargs, output_rank = rpc_request
            try:
                getattr(self.worker, method)(*args, **kwargs)
            except Exception as error:
                name = "vllm.v1.executor.multiproc_executor"
                logging.getLogger(name).exception("a step's error")
                if output_rank is None or self.rank == output_rank:
                    self.handle_output(error)


@pytest.mark.parametrize(
    "dp, name, lp",
    [
        (1, "EngineCore", "engine"),
        (2, "EngineCore_DP0", "engine-dp0"),
        (2, "EngineCore_DP1", "engine-dp1"),
    ],
)
def test_each_engine_core_runs_its_ranks_lp(dp, name, lp):
    run = {"engine": "vllm", "data_parallel_size": dp}
    table, _ = compass.engines.topology(run)
    assert plugin._engine_lp(run, name) == LpId(lp)
    r = int(lp[-1]) if dp > 1 else 0
    names = {
        c.name for c in table.channels_into(LpId(lp)) + table.channels_from(LpId(lp))
    }
    assert f"frontend->{lp}:{plugin._ranks('request', dp)[r]}" in names
    assert f"{lp}->frontend:{plugin._ranks('output', dp)[r]}" in names


@pytest.mark.parametrize(
    "dp, name", [(1, "EngineCore_DP0"), (2, "EngineCore"), (2, "EngineCore_DP2")]
)
def test_an_engine_core_off_the_run_files_width_is_refused(dp, name):
    with pytest.raises(ValueError, match="serve at its DP width"):
        plugin._engine_lp({"data_parallel_size": dp}, name)


class _Rt:
    """An LP clock that an idle point moves to its bound."""

    def __init__(self):
        self.now, self.in_run = 0.0, False

    def advance_to(self, t):
        self.now = t

    def holds_work(self):
        return True

    def next_event(self, target, bound):
        self.now = bound


class _Executor:
    """A TP executor: each non-blocking step's reply is a future the test sets."""

    def __init__(self):
        self.replies = []

    def execute_model(self, scheduler_output, non_block=False):
        return None

    def sample_tokens(self, grammar_output, non_block=False):
        self.replies.append(Future())
        return self.replies[-1]


def _step(tokens):
    return SimpleNamespace(total_num_scheduled_tokens=tokens)


def test_each_step_is_charged_once_after_the_step_before_it():
    rt, executor = _Rt(), _Executor()
    plugin._charge(executor, rt)
    executor.execute_model(_step(8), non_block=True)
    first = executor.sample_tokens(None, non_block=True)
    rt.now = 0.5
    executor.execute_model(_step(1), non_block=True)
    second = executor.sample_tokens(None, non_block=True)
    assert not hasattr(first, "poll")  # the engine core waits on a step whole
    executor.replies[0].set_result(SimpleNamespace(seconds=1.0, batch=[]))
    executor.replies[1].set_result(SimpleNamespace(seconds=1.0, batch=[]))
    assert first.result().seconds == 1.0 and rt.now == 1.0
    assert first.result().seconds == 1.0 and rt.now == 1.0  # charged once
    second.result()
    assert rt.now == 2.0  # dispatched at 0.5, it runs after the first


def test_an_empty_step_is_not_charged():
    rt, executor = _Rt(), _Executor()
    plugin._charge(executor, rt)
    executor.execute_model(_step(0), non_block=True)
    empty = executor.sample_tokens(None, non_block=True)
    executor.replies[0].set_result(SimpleNamespace())
    empty.result()
    assert rt.now == 0.0
    rt.now = 0.5
    executor.execute_model(_step(1), non_block=True)
    priced = executor.sample_tokens(None, non_block=True)
    executor.replies[1].set_result(SimpleNamespace(seconds=1.0, batch=[]))
    priced.result()
    assert rt.now == 1.5  # the empty step left no dispatch time behind


def test_request_counts_go_to_the_coordinator():
    relay = plugin._Relay.__new__(plugin._Relay)
    relay.rt, relay.q, relay.out, relay.stats = (
        _Rt(),
        queue.Queue(),
        "output#dp1",
        "stats#dp1",
    )
    relay.put((-1, "counts"))
    relay.put((0, "outputs"))
    assert [relay.q.get()[0] for _ in range(2)] == ["stats#dp1", "output#dp1"]


class _Sock(clock.WrappedSocket):
    def __init__(self, ready):
        self.is_ready = ready

    def settle(self):
        pass

    def ready(self):
        return self.is_ready


def test_the_coordinators_poll_waits_on_the_lp_clock():
    rt = _Rt()
    poller = plugin._Poller(rt)
    poller.register(object())  # a socket no channel carries
    poller.register(_Sock(False))
    assert poller.poll(250) == [] and rt.now == 0.25
    ready = _Sock(True)
    poller.register(ready)
    assert poller.poll(250) == [(ready, zmq.POLLIN)] and rt.now == 0.25


def test_the_coordinators_poll_parks_once_the_run_is_over():
    """A poll with no bound idles to the +inf grant: it parks the coordinator's
    thread rather than return to a loop whose next clock read would raise."""
    rt = _Rt()
    poller = plugin._Poller(rt)
    poller.register(_Sock(False))
    polling = threading.Thread(target=poller.poll, daemon=True)
    polling.start()
    polling.join(0.5)
    assert rt.now == math.inf and polling.is_alive()


def test_an_engine_core_starts_its_run_once_the_server_starts_serving(monkeypatch):
    rt = _Rt()
    rt.starts = 0

    def start_run():
        rt.in_run, rt.starts = True, rt.starts + 1

    rt.start_run = start_run
    monkeypatch.setattr(clock, "installed", lambda: rt)
    core = SimpleNamespace(input_queue=plugin._IdleQueue())
    core.input_queue.put("startup ask")
    assert core.input_queue.get() == "startup ask" and not rt.in_run
    plugin._start_run(core)
    core.input_queue.put("request")
    assert core.input_queue.get() == "request" and rt.starts == 1
    rt.in_run = False  # the run has ended
    core.input_queue.put("shutdown")
    assert core.input_queue.get() == "shutdown" and rt.starts == 1


@pytest.fixture
def joined(monkeypatch):
    """A DP2 run and another process's connection to its clock, with vLLM a stand-in."""
    engine, uniproc = mock.Mock(), mock.Mock(UniProcExecutor=object)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", engine)
    monkeypatch.setitem(sys.modules, "vllm.v1.executor.uniproc_executor", uniproc)
    run = {"engine": "vllm", "data_parallel_size": 2}
    authority = ClockAuthority(compass.engines.topology(run)[0])
    with contextlib.closing(serve(authority, "tcp://127.0.0.1:0")) as server:
        run["clock_endpoint"] = server.endpoint
        monkeypatch.setattr(runfile, "spec", lambda: run)
        monkeypatch.setattr(clock, "_installed", None)
        monkeypatch.setattr(plugin.hooks, "install", mock.Mock())
        yield engine, run, connect(LpId("traffic"), server.endpoint)


@pytest.mark.parametrize("lp", ["engine-dp1", "coordinator"])
@pytest.mark.parametrize(
    "error, reason",
    [
        (ValueError("no price"), "ended the run: ValueError: no price"),
        (SystemExit(), "closed its connection, so the run ends here"),
    ],
)
def test_an_error_out_of_a_loop_ends_the_run_with_its_text(joined, error, reason, lp):
    """Every other process gets it; vLLM ends a served loop by `SystemExit`."""
    engine, run, other = joined
    loop = mock.Mock(side_effect=error)
    core, coordinator = engine.core.EngineCoreProc, engine.coordinator.DPCoordinatorProc
    core.run_busy_loop = coordinator.run_coordinator = loop
    with pytest.raises(type(error)):
        if lp == "coordinator":
            plugin._coordinator(front_publish_address="", back_output_address="")
        else:
            plugin._engine(run, LpId(lp))
            core.run_busy_loop(mock.Mock(input_queue=queue.Queue()))
    clock.installed().conn.close()  # as its process ends
    other.send((NER, math.inf, [], math.inf))
    with pytest.raises(ClockAbort, match=f"^{lp} {reason}"):
        other.recv()


@pytest.mark.parametrize("who", ["engine-dp1 member TP rank 1", "frontend"])
def test_an_error_outside_the_loops_ends_the_run_with_its_text(
    joined, monkeypatch, who
):
    """A TP rank's, whose step's output is another rank's, where vLLM logs only
    CRITICAL records, and the API server's."""
    _, run, other = joined
    fails = mock.Mock(side_effect=ValueError("no price"))
    if who == "frontend":
        cli = mock.Mock()
        cli.serve.ServeSubcommand.cmd = fails
        monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli", cli)
        monkeypatch.setenv(plugin.laws.ASKED, "")
        monkeypatch.setattr(plugin.kv, "serve_side", mock.Mock())
        join = lambda run: compass.engines.runtime(LpId("frontend"), run)
        monkeypatch.setattr(plugin, "_frontend", join)
        plugin._serve(run)
        with pytest.raises(ValueError, match="no price"):
            cli.serve.ServeSubcommand.cmd(mock.Mock(disable_log_stats=0, numa_bind=0))
    else:
        logger = logging.getLogger("vllm.v1.executor.multiproc_executor")
        monkeypatch.setattr(logger, "filters", [])  # put back after
        level = logger.level
        logger.setLevel(logging.CRITICAL)  # as VLLM_LOGGING_LEVEL=CRITICAL has it
        config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_index=1))
        worker = SimpleNamespace(rank=1, vllm_config=config, execute_model=fails)
        plugin.tells(worker)
        rank = SimpleNamespace(rank=1, worker=worker, handle_output=mock.Mock())
        try:
            WorkerProc._execute_worker_rpc(rank, ("execute_model", (), {}, 0))
        finally:
            setdefaulttimeout(None)  # `tells` limits the whole process
            logger.setLevel(level)
        rank.handle_output.assert_not_called()
        assert clock.installed(), "vLLM logged no error, so none was told to the clock"
    clock.installed().conn.close()  # as its process ends
    other.send((NER, math.inf, [], math.inf))
    with pytest.raises(ClockAbort, match=f"^{who} ended the run: ValueError: no price"):
        other.recv()


@pytest.mark.parametrize(
    "name",
    [
        "vllm.v1.executor.multiproc_executor",
        "vllm.distributed.device_communicators.shm_broadcast",
    ],
)
def test_a_wait_on_a_tp_rank_is_timed_in_real_seconds(monkeypatch, name):
    """`MultiprocExecutor` terminates its workers `time.time()` seconds after a
    rank's load error, before the run's clock starts, and `MessageQueue` counts the
    limit on a rank's answer, for which that clock stands still."""
    monkeypatch.setenv(runfile.ENV, "run.json")
    held = [f for f in sys.meta_path if not isinstance(f, hooks._PostImport)]
    monkeypatch.setattr(sys, "meta_path", held)
    module = ModuleType(name)
    module.time = time
    monkeypatch.setitem(sys.modules, name, module)
    hooks.install({m: names for m, names in CLOCK_MODULES.items() if m == name})
    monkeypatch.setattr(clock, "_installed", SimpleNamespace(read_clock=lambda: 0.0))
    assert module.time.time() == pytest.approx(time.time(), abs=60)
