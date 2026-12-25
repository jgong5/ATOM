# SPDX-License-Identifier: MIT
"""A SIGINT or SIGTERM stops a simulated server where its run stands.

The frontend's event loop ends its run at the signal, as the ``+inf`` grant
ends it at the finish, and after the finish the signal changes nothing; closing
the loop gives each signal back the handler it had. A server whose engine waits
for a grant no client run will give, since no traffic LP binds, leaves on the
signal alone, its summary written as an early end naming the signal, whether
or not a stamped request it holds, which only a grant would release, is open.
The stop first ends every LP's run through the authority, so an engine in a
process of its own leaves its loop and hands in what its steps cost, whether
the signal reaches the server alone or its process group, whose SIGTERM would
have ATOM's handler stop the engine's workers. That holds from just before
the engine says it is ready, while its construction goes on after that and
before its loop asks its workers for a step grid bundle; ATOM's handler is
back once the engine leaves. An engine whose input thread has read a request the
authority has not released leaves the same way: the stop's ``+inf`` grant
releases it, and the input thread takes it even when the server's SHUTDOWN
reached it first.
"""

import asyncio
import contextlib
import http.client
import json
import math
import os
import pickle
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_lmcache_mp_scenario as scenario
import zmq
from aiter_stub import stubbed_aiter
from test_lmcache_lp import lmcache_port  # noqa: F401  the lmcache_port fixture
from test_vertical_slice import CONSTANT, NEEDS_A_RUN, _run_file, server_command

from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.sequence import SequenceStatus
from atom.utils import get_open_zmq_ipc_path, make_zmq_socket
from compass.core import clock_transport, zmq_shim
from compass.core import runtime as clock
from compass.core.carriers import tracestate_with
from compass.core.clock import NER, PARK, TAR, LpId, Released
from compass.core.loop import CompassEventLoop, charge
from compass.core.runtime import LPRuntime, WrappedSocket
from compass.engines.atom import run as compass_run
from compass.engines.atom.topology import single_engine_table
from tests.compass.held_ports import held_ports

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.engine_core_mgr import CoreManager

TREE = Path(__file__).resolve().parents[2]
TABLE = single_engine_table(admission_s=0.54e-3, ipc_s=0.001, stream_s=0.002)
SIGNALS = pytest.mark.parametrize(
    "sig", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"]
)
#: What a server script starts with: the modules it serves with, and the
#: deployment a co-hosting frontend reads.
BOOTSTRAP = """\
import math, subprocess, sys
from types import SimpleNamespace
import uvicorn
from compass.engines.atom import run as compass_run
from atom.entrypoints.openai import api_server

deployment = SimpleNamespace(
    parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
    tensor_parallel_size=1,
    enable_dp_attention=False,
    pipeline_parallel_size=1,
    enable_rapidserve=False,
    runner_qualname=compass_run.ATOM_RUNNER,
    kv_transfer_config={},
)
"""
#: The API server's sequence on a co-hosting frontend, with an app that only
#: answers behind the server's `HttpChannel`: the run bootstrap, uvicorn on the
#: loop it names, `frontend_done`. It prints each stamp it reads.
SERVER = BOOTSTRAP + """\
from compass.core.clock_transport import connect
from compass.core.loop import HttpChannel

with compass_run.frontend(deployment):
    engine = connect(compass_run.ENGINE, compass_run.spec()["clock_endpoint"])
    engine.send(("NER", math.inf, [], math.inf))

async def app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})

def stamp(scope):
    got = api_server._tracestate_stamp(scope)
    print("stamped", got, flush=True)
    return got

uvicorn.run(HttpChannel(app, stamp), host="127.0.0.1", port=int(sys.argv[1]),
            loop=api_server._loop_impl(), lifespan="off", log_level="warning")
print("frontend_done:", compass_run.frontend_done(SimpleNamespace(close=lambda: None)))
"""


#: An engine in a process of its own: the run bootstrap's engine LP over its
#: loop, which asks for time until the ``+inf`` grant. Its workers answer what
#: their steps cost until a SIGTERM to its handler, standing in for ATOM's,
#: stops them. It says ``ready`` once bound to the authority.
ENGINE = """\
import math, signal
from types import SimpleNamespace
from compass.engines.atom import run as compass_run
from compass.core import runtime as clock

rank = SimpleNamespace(data_parallel_size=1, data_parallel_rank=0)
with compass_run.engine(SimpleNamespace(parallel_config=rank, kv_transfer_config={})):
    pass
stopped = []
signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
said = {"refused_commands": [], "predicted_memory": {}}
said["priced_steps"] = {"steps": 3, "seconds": 0.75}

def call_func(name, wait_out):
    if stopped:
        raise RuntimeError("the workers stopped")
    return said[name]

print("ready", flush=True)
with compass_run.engine_loop(SimpleNamespace(runner_mgr=SimpleNamespace(call_func=call_func))):
    while not clock.idle(lambda: math.inf):
        pass
"""
#: `ENGINE` as ATOM's engine is built: its handler is set inside the
#: construction, which says ``ready`` through ATOM's `_send_ready_signal` and
#: then goes on until the test has signalled the server's process group.
BUILDING_ENGINE = """\
import math, signal, time
from pathlib import Path
from types import SimpleNamespace
from compass.engines.atom import run as compass_run
from atom.model_engine.engine_core import EngineCore
from compass.core import runtime as clock

stopped = []
said = {"refused_commands": [], "predicted_memory": {}}
said["priced_steps"] = {"steps": 3, "seconds": 0.75}

def call_func(name, wait_out):
    if stopped:
        raise RuntimeError("the workers stopped")
    return said[name]

engine = SimpleNamespace(
    runner_mgr=SimpleNamespace(call_func=call_func),
    output_queue=SimpleNamespace(put_nowait=lambda _: print("ready", flush=True)),
    _ready_payload=lambda: None,
)
signalled = Path(compass_run.spec()["out_dir"]) / "signalled"
rank = SimpleNamespace(data_parallel_size=1, data_parallel_rank=0)
with compass_run.engine(SimpleNamespace(parallel_config=rank, kv_transfer_config={})):
    signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
    EngineCore._send_ready_signal(engine)
    while not signalled.exists():
        time.sleep(0.01)
with compass_run.engine_loop(engine):
    while not clock.idle(lambda: math.inf):
        pass
"""
#: A co-hosting frontend, as `SERVER`'s, over `ENGINE` in a process it starts.
#: Its app closes the engine at shutdown, before `frontend_done`, as the API
#: server's lifespan does: it waits for the engine, then kills it, as
#: `CoreManager.close` does.
ENGINE_SERVER = BOOTSTRAP + """\
with compass_run.frontend(deployment):
    engine = subprocess.Popen([sys.executable, "-c", sys.argv[2]], stdout=subprocess.PIPE)
    assert engine.stdout.readline() == b"ready\\n"

def close():
    try:
        engine.wait(timeout=10)
    except subprocess.TimeoutExpired:
        engine.kill()

async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        for kind in ("startup", "shutdown"):
            await receive()
            if kind == "shutdown":
                close()
            await send({"type": f"lifespan.{kind}.complete"})
        return
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})

uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]),
            loop=api_server._loop_impl(), lifespan="on", log_level="warning")
print("frontend_done:", compass_run.frontend_done(SimpleNamespace(close=lambda: None)))
"""


def _answers(port: int) -> bool:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except OSError:
        return False


@contextlib.contextmanager
def _serve(tmp_path, script, *argv):
    """`script` as a co-hosting simulated server on ports held for it, in a
    session of its own, once ``/health`` answers: its process, port and log.
    Leaving kills what is left of its process group."""
    with held_ports(2) as (clock_port, port):
        run_file = tmp_path / "run.json"
        run_file.write_text(
            json.dumps(
                {
                    "clock_endpoint": f"tcp://127.0.0.1:{clock_port}",
                    "bound_s": 100.0,
                    "admission_s": 0.54e-3,
                    "ipc_s": 2.0**-10,
                    "stream_s": 2.0**-9,
                    "out_dir": str(tmp_path),
                }
            )
        )
        env = dict(os.environ, PYTHONPATH=str(TREE), **{compass_run.ENV: str(run_file)})
        log = tmp_path / "server.log"
        with log.open("w") as sink:
            server = subprocess.Popen(
                [sys.executable, "-c", script, str(port), *argv],
                cwd=TREE,
                env=env,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + 120
            while not _answers(port):
                assert server.poll() is None, log.read_text()
                assert time.monotonic() < deadline, "no answer in 120 wall seconds"
                time.sleep(0.2)
            yield server, port, log
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
            server.wait()


@SIGNALS
@pytest.mark.parametrize("finished", [False, True], ids=["in-run", "after-finish"])
def test_a_stop_signal_ends_a_run_in_progress_and_closing_puts_the_handler_back(
    monkeypatch, sig, finished
):
    had = []

    def mine(*_):
        had.append(sig)

    previous = signal.signal(sig, mine)
    rt = LPRuntime(LpId("frontend"), TABLE, conn=SimpleNamespace())
    rt.start_run()
    if finished:  # as the +inf grant leaves it
        rt.now = math.inf
        rt.end_run()
    monkeypatch.setattr(clock, "_installed", rt)
    try:
        loop = CompassEventLoop()
        signal.raise_signal(sig)
        # In the run, the stop ends it with nothing asked of the clock.
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()
        stopped = None if finished else sig.name
        assert (loop.stopped, rt.in_run, had) == (stopped, False, [])
        assert signal.getsignal(sig) is mine
    finally:
        signal.signal(sig, previous)


@SIGNALS
@pytest.mark.parametrize("held", [False, True], ids=["idle", "holding-a-request"])
def test_a_stopped_server_leaves_with_its_summary_written(tmp_path, sig, held):
    with (
        _serve(tmp_path, SERVER) as (server, port, log),
        contextlib.closing(
            http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        ) as client,
    ):
        if held:  # stamped by a client no grant lets in; its connection stays open
            client.request(
                "POST", "/", b"{}", {"tracestate": tracestate_with("", 1.0, 0)}
            )
            deadline = time.monotonic() + 120
            while "stamped (1.0, 0)" not in log.read_text():
                assert time.monotonic() < deadline, "not held in 120 wall seconds"
                time.sleep(0.2)
        server.send_signal(sig)
        server.wait(timeout=30)
    out = log.read_text()
    assert server.returncode == 0 and "frontend_done: True" in out, out
    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    reasons = dict(summary["schedule"]["refusals"]["reasons"])
    assert reasons == {f"ended:frontend stopped by {sig.name}": 1}
    assert summary["coverage_report"] is True


@pytest.mark.parametrize("group", [False, True], ids=["server", "group"])
def test_a_stopped_servers_summary_carries_its_engines_priced_steps(tmp_path, group):
    with _serve(tmp_path, ENGINE_SERVER, ENGINE) as (server, _, log):
        if group:
            os.killpg(server.pid, signal.SIGTERM)
        else:
            server.send_signal(signal.SIGTERM)
        server.wait(timeout=30)
    out = log.read_text()
    assert server.returncode == 0 and "frontend_done: True" in out, out
    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    reasons = dict(summary["schedule"]["refusals"]["reasons"])
    assert reasons == {"ended:frontend stopped by SIGTERM": 1}, out
    assert summary["schedule"]["predicted_seconds"] == 0.75, out


@pytest.mark.parametrize("refused", [False, True], ids=["answered", "refused"])
def test_a_sigterm_while_an_engine_asks_for_its_bundle_stops_no_worker(
    monkeypatch, tmp_path, refused
):
    """An engine has said it is ready before its loop asks its workers for the
    step grid bundle, so a group SIGTERM can come then. It reaches no handler,
    and the one that stops the workers is back once the engine leaves."""
    run = {"bound_s": 100.0, "out_dir": str(tmp_path), "step_grid": {}}
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    monkeypatch.setattr(compass_run, "_member", None)
    engine = LPRuntime(compass_run.ENGINE, TABLE, None)
    engine.now = math.inf  # the finish: the loop leaves at once
    monkeypatch.setattr(clock, "_installed", engine)
    stopped, said = [], {"refused_commands": [], "predicted_memory": {}}
    said["priced_steps"] = {"steps": 3, "seconds": 0.75}

    def call_func(name, wait_out):
        if stopped:
            raise RuntimeError("the workers stopped")
        if name != "step_grid_bundle":
            return said[name]
        signal.raise_signal(signal.SIGTERM)
        if refused:
            raise RuntimeError("no bundle")
        return {}

    previous = signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
    atom = signal.getsignal(signal.SIGTERM)
    workers = SimpleNamespace(call_func=call_func)
    try:
        with (
            pytest.raises(RuntimeError) if refused else contextlib.nullcontext(),
            compass_run.engine_loop(SimpleNamespace(runner_mgr=workers)),
        ):
            pass
        assert (stopped, signal.getsignal(signal.SIGTERM)) == ([], atom)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if not refused:
        hand_in = tmp_path / compass_run.LP_FILE.format("engine")
        assert json.loads(hand_in.read_text())["priced"] == said["priced_steps"]


def test_a_group_stop_while_an_engine_is_built_after_ready_stops_no_worker(tmp_path):
    """ATOM's engine says it is ready before its construction ends, so a group
    SIGTERM can come while it is still being built."""
    with _serve(tmp_path, ENGINE_SERVER, BUILDING_ENGINE) as (server, _, log):
        os.killpg(server.pid, signal.SIGTERM)
        (tmp_path / "signalled").touch()
        server.wait(timeout=30)
    out = log.read_text()
    assert server.returncode == 0 and "frontend_done: True" in out, out
    summary = json.loads((tmp_path / compass_run.SUMMARY_FILE).read_text())
    reasons = dict(summary["schedule"]["refusals"]["reasons"])
    assert reasons == {"ended:frontend stopped by SIGTERM": 1}, out
    assert summary["schedule"]["predicted_seconds"] == 0.75, out


@pytest.mark.parametrize("raised", [False, True], ids=["looped", "raised"])
def test_an_engine_has_the_handler_it_set_aside_at_ready_back_as_it_leaves(
    monkeypatch, tmp_path, raised
):
    """From READY on a SIGTERM reaches no handler. The one set aside then is
    back once the engine leaves its loop, or its construction if that raises,
    and ATOM's `_send_ready_signal` is its own again."""
    run = {"clock_endpoint": "", "bound_s": 100.0, "out_dir": str(tmp_path)}
    run |= {"admission_s": 0.54e-3, "ipc_s": 0.001, "stream_s": 0.002}  # TABLE
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    monkeypatch.setattr(compass_run, "_member", None)
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    monkeypatch.setattr(clock, "_installed", None)
    monkeypatch.setattr(clock, "settle_before_collectives", lambda: None)
    monkeypatch.setattr("atom.utils.distributed.utils.LP_OF_RANK", None, raising=False)
    stopped, sent = [], []
    said = {"refused_commands": [], "priced_steps": {}, "predicted_memory": {}}
    engine = SimpleNamespace(
        runner_mgr=SimpleNamespace(call_func=lambda name, wait_out: said[name]),
        output_queue=SimpleNamespace(put_nowait=sent.append),
        _ready_payload=lambda: None,
    )
    rank = SimpleNamespace(data_parallel_size=1, data_parallel_rank=0)
    config = SimpleNamespace(parallel_config=rank, kv_transfer_config={})
    # The module `compass_run.engine` reads, not this file's `EngineCore`: that
    # was imported under the aiter stub, which drops the module again.
    from atom.model_engine import engine_core

    ready = engine_core.EngineCore._send_ready_signal
    previous = signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
    atom = signal.getsignal(signal.SIGTERM)
    try:
        with (
            pytest.raises(RuntimeError) if raised else contextlib.nullcontext(),
            compass_run.engine(config),
        ):
            engine_core.EngineCore._send_ready_signal(engine)
            signal.raise_signal(signal.SIGTERM)
            if raised:
                raise RuntimeError("the disaggregated init failed")
        if not raised:
            clock.installed().now = math.inf  # the finish: the loop leaves at once
            with compass_run.engine_loop(engine):
                pass
        assert (sent, stopped) == ([("READY", None)], [])
        assert signal.getsignal(signal.SIGTERM) is atom
        assert engine_core.EngineCore._send_ready_signal is ready
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_an_engine_stopped_holding_a_read_request_hands_in_no_straggler(
    monkeypatch, tmp_path
):
    """The frontend sends request 0 and the engine's input thread reads it; the
    stop comes before the frontend asks for time again, so no grant before the
    stop's ``+inf`` one has released it."""
    endpoint, request = f"inproc:{uuid.uuid4().hex}", "frontend->engine:request#dp0"
    run = {"clock_endpoint": endpoint, "bound_s": 100.0, "out_dir": str(tmp_path)}
    run |= {"admission_s": 0.54e-3, "ipc_s": 0.001, "stream_s": 0.002}  # TABLE
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    monkeypatch.setattr(compass_run, "_member", None)
    server = clock_transport.serve(compass_run._RecordingAuthority(run), endpoint)
    ctx, address = zmq.Context(), f"inproc://{uuid.uuid4().hex}"
    push, pull = ctx.socket(zmq.PUSH), ctx.socket(zmq.PULL)
    push.bind(address)
    pull.connect(address)
    engine = LPRuntime(
        compass_run.ENGINE, TABLE, clock_transport.connect(compass_run.ENGINE, endpoint)
    )
    engine.start_run()
    monkeypatch.setattr(clock, "_installed", engine)
    sock = WrappedSocket(engine, pull, request)

    def read():  # the engine's input thread: it takes the request, then waits again
        sock.recv()
        engine.back_at_wait_point()

    def stop():
        conn = clock_transport.connect(compass_run.FRONTEND, endpoint)
        frontend = compass_run._StoppingClock(compass_run.FRONTEND, TABLE, conn)
        frontend.start_run()
        WrappedSocket(frontend, push, request).send(b"request 0")
        while 0 not in engine.arrived[request]:
            time.sleep(0.01)
        frontend.end_run()  # the stop, as the frontend's event loop makes it

    threads = [threading.Thread(target=f, daemon=True) for f in (read, stop)]
    for t in threads:
        t.start()
    said = {"refused_commands": [], "priced_steps": {}, "predicted_memory": {}}
    workers = SimpleNamespace(call_func=lambda name, wait_out: said[name])
    loop = compass_run.engine_loop(SimpleNamespace(runner_mgr=workers))
    with contextlib.suppress(clock.Straggler), loop:  # it hands a raise in first
        while not clock.idle(lambda: math.inf):
            pass
    hand_in = tmp_path / compass_run.LP_FILE.format("engine")
    assert json.loads(hand_in.read_text())["refusals"] == []
    for t in threads:
        t.join(10)
    server.close()
    ctx.destroy(linger=0)


@pytest.mark.parametrize("dies", ["in the wait", "before the request"])
def test_a_frontend_whose_authority_dies_leaves_with_the_first_error(tmp_path, dies):
    """The authority's connection closes while the frontend waits for a grant,
    or before it asks for one: the stop its runtime then makes gets no reply, or
    cannot be sent, and raises nothing over the error the wait ended with."""
    ca = compass_run._RecordingAuthority(json.loads(_run_file(tmp_path).read_text()))
    server = clock_transport.serve(ca, "tcp://127.0.0.1:0")
    conn = clock_transport.connect(compass_run.FRONTEND, server.endpoint)
    conn._server._sock.settimeout(10)
    frontend = compass_run._StoppingClock(compass_run.FRONTEND, TABLE, conn)
    frontend.start_run()
    if dies == "before the request":
        server.close()
    frontend.ask_next_event(math.inf)
    if dies == "in the wait":
        deadline = time.monotonic() + 10
        while {r.lp: r.state for r in ca.lp_table()}[compass_run.FRONTEND] != NER:
            assert time.monotonic() < deadline, "the authority never read the request"
            time.sleep(0.01)
        server.close()
    with pytest.raises(clock_transport.MalformedMessage, match="no reply") as left:
        frontend.take_grant()
    assert left.value.__context__ is None
    assert not frontend.in_run


def _over_an_authority(
    monkeypatch, tmp_path, lp=compass_run.FRONTEND, cls=compass_run._StoppingClock
):
    """`lp` in its run, installed, and the authority it asks, with its server."""
    run = _run_file(tmp_path)
    monkeypatch.setenv(compass_run.ENV, str(run))
    ca = compass_run._RecordingAuthority(json.loads(run.read_text()))
    server = clock_transport.serve(ca, "tcp://127.0.0.1:0")
    conn = clock_transport.connect(lp, server.endpoint)
    conn._server._sock.settimeout(10)
    rt = cls(lp, TABLE, conn)
    monkeypatch.setattr(clock, "_installed", rt)
    rt.start_run()
    return rt, ca, server


@pytest.mark.parametrize("dies", ["before the stop", "before its answer"])
def test_a_stop_whose_authority_dies_hands_in_the_error_and_raises_it(
    monkeypatch, tmp_path, dies
):
    _, ca, server = _over_an_authority(monkeypatch, tmp_path)
    if dies == "before the stop":
        server.close()
    else:
        asked = threading.Event()
        monkeypatch.setattr(ca, "on_request", lambda *_, **__: asked.set() or [])
        threading.Thread(target=lambda: asked.wait(10) and server.close()).start()
    loop = CompassEventLoop()
    loop.stop_run(signal.SIGTERM)
    loop.close()
    with pytest.raises(clock_transport.MalformedMessage, match="no reply") as left:
        compass_run.frontend_done(SimpleNamespace(close=lambda: None))
    hand_in = tmp_path / compass_run.LP_FILE.format("frontend")
    assert json.loads(hand_in.read_text()) == {
        "refusals": [f"ended:frontend raised {left.value!r}"],
        "stopped": "SIGTERM",
    }


def test_an_advance_whose_authority_died_ends_the_run_with_the_first_error(
    monkeypatch, tmp_path
):
    frontend, _, server = _over_an_authority(monkeypatch, tmp_path)
    server.close()
    with pytest.raises(clock_transport.MalformedMessage, match="no reply") as left:
        frontend.advance_to(0.5)
    assert left.value.__context__ is None
    assert not frontend.in_run


@pytest.mark.parametrize("then", ["charges", "idles"])
@pytest.mark.parametrize("call", ["advance_to", "next_event"])
def test_an_engine_that_swallowed_its_clock_error_leaves_with_that_error(
    monkeypatch, tmp_path, call, then
):
    """ATOM's offload schedulers log what their tier lookup raised and go on: the
    engine's next charge or idle point raises that same error, not a later one,
    and an engine with nothing to charge does not go round its loop for ever."""
    engine = compass_run.ENGINE
    rt, _, server = _over_an_authority(monkeypatch, tmp_path, engine, LPRuntime)
    server.close()
    with pytest.raises(clock_transport.MalformedMessage, match="no reply") as first:
        getattr(rt, call)(0.5)
    with pytest.raises(clock_transport.MalformedMessage) as left:
        if then == "charges":
            clock.charge(SimpleNamespace(predicted_s=0.5))
        for _ in range(3):  # passes of a loop that charges nothing
            clock.idle(lambda: math.inf)
    assert left.value is first.value


@NEEDS_A_RUN
def test_an_lmcache_mp_server_whose_authority_dies_in_a_lookup_leaves(
    tmp_path, monkeypatch, lmcache_port  # noqa: F811
):
    """The authority is gone once the engine asks it for time inside a tier
    lookup. ATOM's scheduler logs the lookup's error and goes on, and the engine
    still leaves with that error, before the frontend's shutdown would kill it."""
    monkeypatch.setattr(scenario, "BURST_S", 0.0)
    args = [*scenario.ATOM_ARGS, "--no-enable_prefix_caching"]
    machine = json.loads(scenario.CRS005.read_text())
    scenario._publish(tmp_path, machine, args, lmcache_port)
    law = {"lookup_s": [scenario.STATION_S, 0.0], "request_s": scenario.STATION_S}
    law |= {"server": scenario._server(lmcache_port), "lookup_thread": False}
    machine = json.loads((tmp_path / "machine.json").read_text())
    log, ended = tmp_path / "server.log", []
    with held_ports(2) as (clock_port, port):
        endpoint = f"tcp://127.0.0.1:{clock_port}"
        at = {"clock_endpoint": endpoint, "step_stub": CONSTANT}
        run_file = _run_file(tmp_path, **at, machine=machine, lmcache=law)
        run = json.loads(run_file.read_text())
        ca = compass_run._RecordingAuthority(run)
        served, real = clock_transport.serve(ca, endpoint), ca.on_request

        def on_request(lp, kind, t, sent, *args, **kwargs):
            if not ended and any(":lookup#" in ch for ch, *_ in sent):
                ended.append(time.monotonic())
                served._server._closed_at.set()  # no LP hears of another's close
                threading.Thread(target=served.close).start()
            return [] if ended else real(lp, kind, t, sent, *args, **kwargs)

        monkeypatch.setattr(ca, "on_request", on_request)
        args += ["--host", "127.0.0.1", "--server-port", str(port)]
        args += ["--compass-clock-endpoint", endpoint]
        env = os.environ | scenario._offload(lmcache_port)
        env |= {"PYTHONPATH": str(TREE), "AITER_LOG_LEVEL": "WARNING"}
        env["ATOM_SHUTDOWN_TIMEOUT_S"] = "60"  # past the bound on the exit below
        command = server_command(args, run_file)
        with log.open("w") as sink:
            to = {"stdout": sink, "stderr": subprocess.STDOUT}
            server = subprocess.Popen(
                command, cwd=TREE, env=env, **to, start_new_session=True
            )
        late = threading.Timer(300, served.close)
        late.start()
        try:
            requests = scenario.bodies(scenario.MODEL, 3, scenario.PREFIX_WORDS)
            with pytest.raises(clock_transport.MalformedMessage):
                scenario.Workload(requests, run, port, server).run()
            assert ended, log.read_text()[-4000:]
            assert server.wait(30)
            print(f"left {time.monotonic() - ended[0]:.2f} s after its authority")
        finally:
            late.cancel()
            served.close()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
            server.wait()
    assert "async lookup failed for request 0" in log.read_text()
    first = clock_transport.MalformedMessage(
        "the clock closed the connection with no reply"
    )
    left = json.loads((tmp_path / "lp-engine.json").read_text())
    assert left["refusals"] == [f"ended:engine raised {first!r}"]


def test_a_loop_whose_callback_met_a_dead_authority_leaves_with_its_error(
    monkeypatch, tmp_path
):
    """asyncio reports the error the callback's charge raised and goes on: the
    loop, whose run that ended, still raises it, not waits on wall time."""
    _, _, server = _over_an_authority(monkeypatch, tmp_path)
    loop = CompassEventLoop()
    server.close()
    loop.call_soon(charge, 0.5)
    late = threading.Timer(10, loop.call_soon_threadsafe, [loop.stop])
    late.start()
    died = pytest.raises(clock_transport.MalformedMessage, match="no reply")
    with died, contextlib.closing(loop):
        try:
            loop.run_until_complete(asyncio.sleep(1))
        finally:
            late.cancel()


@pytest.mark.parametrize("held_by", ["a call naming a later round", "a park"])
def test_a_stop_hands_a_dp_member_what_was_held_for_it(tmp_path, held_by):
    """Request 0 reaches dp0 at 0.25 and a round grants it while dp0 waits, in a
    call that named a later round or parked; then the frontend stops. dp0's one
    reply, the stop's ``+inf``, carries request 0, whose release row its round's
    grant wrote once."""
    req0 = "frontend->engine:request#dp0"
    run = json.loads(_run_file(tmp_path, data_parallel_size=2).read_text())
    ca = compass_run._RecordingAuthority(run)
    engine, inf = compass_run.ENGINE, math.inf
    ca.on_request(LpId("traffic"), NER, inf, [])
    ca.on_request(compass_run.FRONTEND, NER, inf, [(req0, 0, 0.25)])
    if held_by == "a park":
        replies = ca.on_request(engine, PARK, inf, [], member="dp0")
        replies += ca.on_request(engine, NER, inf, [], member="dp1")
    else:  # dp0 returns at 0.5, dp1 at 0.3
        replies = ca.on_request(engine, TAR, 0.3, [], member="dp0", rounds=[0.5])
        replies += ca.on_request(engine, TAR, 0.3, [], member="dp1")
    replies += ca.on_request(compass_run.FRONTEND, TAR, inf, [])  # the stop

    dp0 = [(g, released) for to, g, released, *_ in replies if to == (engine, "dp0")]
    assert [(g, {c: r for c, r in held.items() if r}) for g, held in dp0] == [
        (inf, {req0: [(0, 0.25)]})
    ]
    # Marked as a stop's, so dp0 names what the stop cut off rather than refuse it.
    assert [held.stopped for _, held in dp0] == [True]
    assert [at for _, _, at, _, ch, *_ in ca.steps.rows if ch == req0] == [0.25]


def test_an_engine_whose_input_thread_reads_shutdown_first_takes_the_released_request(
    monkeypatch, tmp_path
):
    """The stop releases request 0 at the engine's ``+inf`` grant, and the
    server's SHUTDOWN, sent after the stop, reaches ATOM's input thread before
    the engine, busy in wall time, takes that grant. The input thread still
    takes the request first, then leaves on SHUTDOWN, and the engine hands in."""
    endpoint, request = f"inproc:{uuid.uuid4().hex}", "frontend->engine:request#dp0"
    run = {"clock_endpoint": endpoint, "bound_s": 100.0, "out_dir": str(tmp_path)}
    run |= {"admission_s": 0.54e-3, "ipc_s": 0.001, "stream_s": 0.002}  # TABLE
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    monkeypatch.setattr(compass_run, "_member", None)
    server = clock_transport.serve(compass_run._RecordingAuthority(run), endpoint)
    ctx = zmq_shim._Context()
    try:
        conn = clock_transport.connect(compass_run.FRONTEND, endpoint)
        frontend = compass_run._StoppingClock(compass_run.FRONTEND, TABLE, conn)
        addrs = [get_open_zmq_ipc_path() for _ in range(2)]
        monkeypatch.setattr(clock, "_installed", frontend)
        clock.name_endpoints(0, *addrs, "")
        mgr = CoreManager.__new__(CoreManager)
        mgr.input_sockets, mgr.control_sockets = (
            [make_zmq_socket(ctx, a, zmq.ROUTER, bind=True)] for a in addrs
        )
        mgr._control_send_lock = threading.Lock()

        said = {"refused_commands": [], "priced_steps": {}, "predicted_memory": {}}
        workers = SimpleNamespace(call_func=lambda name, wait_out: said[name])

        # The loop runs on a thread here, so a hang fails the test instead of
        # holding it; only the main thread may set a signal handler.
        monkeypatch.setattr(signal, "signal", lambda sig, handler: signal.SIG_DFL)

        def engine_loop():
            with compass_run.engine_loop(SimpleNamespace(runner_mgr=workers)):
                while not clock.idle(lambda: math.inf):
                    pass

        owner = threading.Thread(target=engine_loop, daemon=True)
        connection = clock_transport.connect(compass_run.ENGINE, endpoint)
        rt = LPRuntime(compass_run.ENGINE, TABLE, connection, owner=owner)
        monkeypatch.setattr(clock, "_installed", rt)
        clock.name_endpoints(0, *addrs, "")
        engine = EngineCore.__new__(EngineCore)
        engine.label, engine.input_queue = "engine", queue.Queue()
        engine._wake_event = threading.Event()
        reader = threading.Thread(
            target=engine.process_input_sockets, args=addrs, daemon=True
        )
        reader.start()
        try:
            assert mgr.input_sockets[0].raw.poll(5000)
            assert mgr.control_sockets[0].raw.poll(5000)
            mgr.engine_core_identities = [mgr.input_sockets[0].recv_multipart()[0]]
            mgr.control_identities = [mgr.control_sockets[0].recv_multipart()[0]]
            frontend.start_run()
            rt.start_run()
            add = (EngineCoreRequestType.ADD, [SimpleNamespace(id=7)])
            mgr._send_request(0, pickle.dumps(add))
            deadline = time.monotonic() + 10
            while 0 not in rt.arrived[request]:
                assert (
                    time.monotonic() < deadline
                ), "request 0 not read in 10 wall seconds"
                time.sleep(0.01)
            frontend.end_run()  # the stop, as the frontend's event loop makes it
            mgr._send_control(0, pickle.dumps((EngineCoreRequestType.SHUTDOWN, None)))
            reader.join(1)  # SHUTDOWN reaches the input thread before the engine asks
            owner.start()
            owner.join(10)
            reader.join(10)
            assert not owner.is_alive(), "the engine never took the released request"
            assert not reader.is_alive()
            taken = [engine.input_queue.get_nowait()[0] for _ in range(2)]
            assert taken[0].id == 7
            assert taken[1].status == SequenceStatus.EXIT_ENGINE
            hand_in = tmp_path / compass_run.LP_FILE.format("engine")
            assert json.loads(hand_in.read_text())["refusals"] == []
        finally:
            # An input thread that a failure left polling, once connected,
            # leaves on a SHUTDOWN neither run holds back: sent after the stop,
            # read once the engine's run ends.
            if reader.is_alive() and hasattr(mgr, "control_identities"):
                if frontend.in_run:
                    frontend.end_run()
                rt.end_run()
                shutdown = (EngineCoreRequestType.SHUTDOWN, None)
                mgr._send_control(0, pickle.dumps(shutdown))
                reader.join(10)
    finally:
        # A context left to the garbage collector can hang the session in
        # `Context.term`, so every path past its creation closes it and the
        # server, a refused stop in the `finally` above included.
        server.close()
        ctx.destroy(linger=0)


@pytest.mark.parametrize("workers", ["answer", "once", "stopped"])
def test_an_engine_whose_step_a_stop_ends_hands_in_as_at_the_finish(
    monkeypatch, tmp_path, workers
):
    """A stop's ``+inf`` grant answers the TAR of an engine's priced forward:
    the engine leaves its step there, asking none of its later rounds, and
    hands in what its workers say their steps cost as at the finish, the
    grant's place under `ENDED_MID_STEP`, asking them once (``once``: workers
    that answer no second ask); with workers that say nothing it hands in the
    exception, as before."""
    run = {"bound_s": 100.0, "out_dir": str(tmp_path)}
    (tmp_path / "run.json").write_text(json.dumps(run))
    monkeypatch.setenv(compass_run.ENV, str(tmp_path / "run.json"))
    monkeypatch.setattr(compass_run, "_member", None)
    sent = []
    stop = Released()
    stop.stopped = True  # a stop's +inf grant, as the run's authority marks it
    conn = SimpleNamespace(send=sent.append, recv=lambda: (math.inf, stop))
    engine = LPRuntime(compass_run.ENGINE, TABLE, conn)
    engine.start_run()
    monkeypatch.setattr(clock, "_installed", engine)
    said = {"refused_commands": ["a refused command"], "predicted_memory": {}}
    said["priced_steps"] = {"steps": 3, "seconds": 0.75}

    asked = []

    def call_func(name, wait_out):
        if workers == "stopped" or (workers == "once" and name in asked):
            raise RuntimeError("the workers stopped")
        asked.append(name)
        return said[name]

    ended = "engine: the +inf grant ended the run at its TAR to 0.25, from 0.0"
    raised = pytest.raises(LPRuntime.RunEnded) if workers == "stopped" else None
    loop = compass_run.engine_loop(
        SimpleNamespace(runner_mgr=SimpleNamespace(call_func=call_func))
    )
    with raised or contextlib.nullcontext(), loop:
        clock.charge(SimpleNamespace(predicted_s=0.25, out_s=0.05))
        raise AssertionError("the step went on past the +inf grant")
    assert sent == [("TAR", 0.25, [], math.inf)]
    hand_in = json.loads((tmp_path / compass_run.LP_FILE.format("engine")).read_text())
    if workers != "stopped":
        assert hand_in["refusals"] == ["a refused command"]
        assert hand_in["priced"] == said["priced_steps"]
        assert hand_in[compass_run.ENDED_MID_STEP] == ended
    else:
        assert hand_in["refusals"] == [f"ended:engine raised RunEnded({ended!r})"]
        assert compass_run.ENDED_MID_STEP not in hand_in


def test_a_frontend_hands_in_what_a_stop_signal_after_the_run_s_end_cancelled(
    monkeypatch, tmp_path
):
    """At the finish, not at a client run's end, the frontend's hand-in names a
    stop signal that came after the run's end and the requests it cancelled."""
    run = {"bound_s": 100.0, "out_dir": str(tmp_path)}
    monkeypatch.setattr(clock, "_installed", None)
    frontend = LPRuntime(compass_run.FRONTEND, TABLE, None)
    after = {"signal": "SIGTERM", "cancelled": 2}
    frontend.loop = SimpleNamespace(
        executor=SimpleNamespace(refusals=[]), after_end=after
    )
    compass_run._frontend_hand_in(run, frontend)
    compass_run._frontend_hand_in(run, frontend, 0)
    lp = compass_run.LP_FILE.format("frontend")
    assert json.loads((tmp_path / lp).read_text()) == {
        "refusals": [],
        "teardown": after,
    }
    assert json.loads(
        (tmp_path / compass_run.CLIENT_DIR.format(0) / lp).read_text()
    ) == {"refusals": []}


def test_an_lp_hands_in_the_frames_a_stop_cut_off_at_the_finish(monkeypatch, tmp_path):
    """The frames a stop's +inf grant left unreleased are named in the LP's
    hand-in at the finish (`CUT_OFF`), not at a client run's end."""
    run = {"bound_s": 100.0, "out_dir": str(tmp_path)}
    store = LPRuntime(
        compass_run.ENGINE, TABLE, None
    )  # LP mooncake_store, as it hands in
    store.cut_off = [("engine-P-pp0->mooncake_store:transfer#dp0", 16036, 762.29)]
    monkeypatch.setattr(clock, "_installed", store)
    compass_run._hand_in(run, "mooncake_store", [])
    compass_run._hand_in(run, "mooncake_store", [], 0)
    lp = compass_run.LP_FILE.format("mooncake_store")
    cut = [["engine-P-pp0->mooncake_store:transfer#dp0", 16036, 762.29]]
    assert json.loads((tmp_path / lp).read_text()) == {
        "refusals": [],
        compass_run.CUT_OFF: cut,
    }
    client = tmp_path / compass_run.CLIENT_DIR.format(0) / lp
    assert json.loads(client.read_text()) == {"refusals": []}
