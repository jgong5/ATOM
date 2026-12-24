# SPDX-License-Identifier: MIT
"""An idle engine parks on its wake event (`_wait_for_input`, ATOM's idle park)
instead of spinning, and each kind of work its busy loop serves wakes it: a
request, a utility command (an abort is one), a shutdown, the metrics push and
pending KV work. A request or utility command queued before the wait is not
waited out; one put while the queues are checked is ATOM's own test
(`tests/test_engine_core_idle_wait.py`). A simulated run never parks there.

ATOM's `EngineCore.busy_loop` and input thread (`process_input_sockets`) run on
the real clock over a fake wire, with ATOM's utility handler and a scheduler
that has nothing to run. The metrics interval is long, so a wake that is
missing shows as work taken a whole interval late; the metrics test moves the
loop's clock by hand, so a loaded node's late wake cannot read as a late push.
"""

import contextlib
import pickle
import queue
import statistics
import threading
import time
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter

from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.sequence import Sequence
from compass.core import runtime as clock

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.engine_utility import EngineUtilityHandler

QUIET_S = 30.0  # the metrics interval: no timeout ends a wait inside a test
PROMPT_S = 1.0  # a woken loop takes its work well inside this
SERVED = ("served input", "served loop")  # `_serving`'s thread names


@pytest.fixture(autouse=True)
def served_threads_end():
    """No served engine's thread outlives its test: a live input thread holds
    its zmq context, which a later test or pytest's exit would wait on."""
    yield
    threads = [t.name for t in threading.enumerate() if t.name in SERVED]
    assert not threads, threads


class Wire:
    """The input thread's two sockets and their poller: `poll` parks until the
    test sends a frame, as zmq's does, and `recv` returns it."""

    def __init__(self):
        self.frames, self.frame = queue.Queue(), None

    def deliver(self, frame) -> float:
        """Hand the input thread `frame`; returns when it was sent."""
        sent = time.perf_counter()
        self.frames.put(pickle.dumps(frame))
        return sent

    def send(self, _):  # the input thread's greeting on each socket
        pass

    def register(self, *_):
        pass

    def poll(self):
        self.frame = self.frames.get()
        return [(self, engine_core.zmq.POLLIN)]

    def recv(self, copy=True):
        return self.frame


class Scheduler:
    """Nothing to run. Notes each request and abort the loop hands it, and its
    KV work stays pending until `kv_done` is set."""

    prefill_delayer = None
    # A utility command's dispatch reads it (`_drain_refusal`, upstream PR 3961):
    # admission is open.
    admission_closed = False
    # The busy loop notes each pass on the engine stats.
    engine_stats = SimpleNamespace(
        note_busy=lambda now: None, note_idle=lambda now: None, bump_step=lambda: None
    )

    def __init__(self):
        self.got, self.passes = queue.Queue(), 0
        self.deferred_free_blocks, self.kv_done = [], threading.Event()

    def is_finished(self):
        self.passes += 1
        return True

    def extend(self, seqs):
        for seq in seqs:
            self.got.put(("request", seq))

    def abort_request(self, req_id):
        self.got.put(("abort", req_id))
        return False

    def _update_from_kv_xfer_finished(self, output):
        if self.kv_done.is_set() and self.deferred_free_blocks:
            self.deferred_free_blocks.clear()
            self.got.put(("kv", output))

    def heartbeat_throughput(self, now):
        pass

    def publish_kv_events(self):
        pass

    def shutdown_kv_events(self):
        pass

    def close_kv_connector(self):
        pass


def _engine(kv: bool = False, cls=EngineCore) -> EngineCore:
    engine = cls.__new__(cls)
    engine.label, engine.scheduler = "engine", Scheduler()
    engine.input_queue, engine.utility_queue = queue.Queue(), queue.Queue()
    engine.output_queue = queue.Queue()
    engine._has_pending_utility = engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced, engine._next_idle_kv_drain = False, 0.0
    engine._generation_paused, engine._ingested_seqs = False, 0
    engine._wake_event = threading.Event()
    engine.kv_transfer_enabled = kv
    engine.runner_mgr = SimpleNamespace(
        call_func_with_aggregation=lambda name: SimpleNamespace(
            name=name, is_empty=lambda: True
        )
    )
    engine.utility_handler = EngineUtilityHandler(
        engine.runner_mgr, engine.output_queue, scheduler=engine.scheduler
    )
    engine.pushes = []
    engine.utility_handler.push_metrics = lambda: engine.pushes.append(time.monotonic())
    return engine


@contextlib.contextmanager
def _serving(engine, monkeypatch, interval=QUIET_S):
    """Run the input thread and the busy loop; yield the wire and the loop's
    thread. On the way out a shutdown frame ends both."""
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", str(interval))
    wire = Wire()
    monkeypatch.setattr(
        engine_core, "make_zmq_socket", lambda *a, **k: contextlib.nullcontext(wire)
    )
    # In the module's dict: `zmq_shim` serves `Poller` from its `__getattr__`,
    # and a setattr's undo would leave pyzmq's class there for later tests.
    monkeypatch.setitem(vars(engine_core.zmq), "Poller", lambda: wire)
    threads = [
        threading.Thread(
            target=engine.process_input_sockets, args=("in", "ctl"), name=SERVED[0]
        ),
        threading.Thread(target=EngineCore.busy_loop, args=(engine,), name=SERVED[1]),
    ]
    for t in threads:
        t.daemon = True
        t.start()
    try:
        yield wire, threads[1]
    finally:
        wire.deliver((EngineCoreRequestType.SHUTDOWN, None))
        for t in threads:
            t.join(QUIET_S + PROMPT_S)


def _taken(engine):
    try:
        return engine.scheduler.got.get(timeout=PROMPT_S)
    except queue.Empty:
        pytest.fail(f"the idle loop took nothing within {PROMPT_S} s")


def test_an_idle_engine_parks_instead_of_spinning(monkeypatch):
    engine = _engine()
    # Only a wake ends a wait here, not ATOM's poll interval.
    monkeypatch.setattr(engine_core, "IDLE_WAIT_S", QUIET_S)
    with _serving(engine, monkeypatch):
        time.sleep(0.3)
        passes = engine.scheduler.passes
    assert passes <= 2, f"{passes} passes over an idle 0.3 s"


def test_a_request_reaching_an_idle_engine_is_received_at_once(monkeypatch):
    engine = _engine()
    late = []
    with _serving(engine, monkeypatch) as (wire, _):
        for _ in range(10):
            time.sleep(0.03)
            seq = Sequence([1, 2, 3], block_size=4)
            sent = wire.deliver((EngineCoreRequestType.ADD, [seq]))
            kind, got = _taken(engine)
            assert (kind, got.id) == ("request", seq.id)
            late.append(got.queue_timing.received_at - sent)
    assert statistics.median(late) < 0.001, late


def test_a_utility_command_wakes_an_idle_engine(monkeypatch):
    engine = _engine()
    abort = {"cmd": "abort_request", "req_id": 7}
    with _serving(engine, monkeypatch) as (wire, _):
        time.sleep(0.1)
        wire.deliver((EngineCoreRequestType.UTILITY, abort))
        assert _taken(engine) == ("abort", 7)


def test_a_shutdown_wakes_an_idle_engine(monkeypatch):
    engine = _engine()
    with _serving(engine, monkeypatch) as (wire, loop):
        time.sleep(0.1)
        wire.deliver((EngineCoreRequestType.SHUTDOWN, None))
        loop.join(PROMPT_S)
        assert not loop.is_alive()


def _goes_round(engine, passes=2):
    """Wait for the idle loop's next `passes` passes: the last one read the
    loop's clock after this call began."""
    end, want = time.monotonic() + PROMPT_S, engine.scheduler.passes + passes
    while engine.scheduler.passes < want:
        if time.monotonic() > end:
            pytest.fail(f"the idle loop made no {passes} passes within {PROMPT_S} s")
        time.sleep(0.001)


def test_an_idle_engine_pushes_its_metrics_on_time(monkeypatch):
    """The parked loop goes round on its own and pushes as its clock reaches
    each period, never between."""
    engine = _engine()
    now = [0.0]
    monkeypatch.setattr(engine_core, "monotonic", lambda: now[0])
    engine.utility_handler.push_metrics = lambda: engine.pushes.append(now[0])
    with _serving(engine, monkeypatch, interval=1.0):
        for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            _goes_round(engine)
            now[0] = t
        _goes_round(engine)
        assert engine.pushes == [0.0, 1.0, 2.0, 3.0]


def test_pending_kv_work_is_polled_while_the_engine_is_idle(monkeypatch):
    engine = _engine(kv=True)
    engine.scheduler.deferred_free_blocks.append(1)
    with _serving(engine, monkeypatch):
        time.sleep(0.1)
        engine.scheduler.kv_done.set()
        assert _taken(engine)[0] == "kv"


def _parks(engine, monkeypatch) -> bool:
    """Whether `_wait_for_input`, under a poll interval no test reaches, is
    still waiting after `PROMPT_S`; one that is gets woken."""
    monkeypatch.setattr(engine_core, "IDLE_WAIT_S", QUIET_S)
    waiter = threading.Thread(target=engine._wait_for_input, daemon=True)
    waiter.start()
    waiter.join(PROMPT_S)
    parked = waiter.is_alive()
    engine._wake_event.set()
    return parked


def test_a_simulated_engine_never_parks(monkeypatch):
    monkeypatch.setattr(clock, "_installed", SimpleNamespace(read_clock=time.monotonic))
    assert not _parks(_engine(), monkeypatch)


def test_a_request_queued_before_the_wait_is_not_waited_out(monkeypatch):
    engine = _engine()
    engine.input_queue.put_nowait([])
    assert not _parks(engine, monkeypatch)


def test_a_utility_command_queued_before_the_wait_is_not_waited_out(monkeypatch):
    engine = _engine()
    engine.utility_queue.put_nowait(("abort_request", {"req_id": 7}))
    assert not _parks(engine, monkeypatch)
