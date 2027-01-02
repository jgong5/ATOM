# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's plugin at TP2 and DP2: each manager's constructor hook wires its
sockets to channels its LP holds in the adapter's topology, and a scheduler
past TP rank 0 installs no runtime. Under a load-aware dispatch method the
ranks' loads cross real zmq sockets to the controller, on channels. Every
scheduler refuses a beam search, and the HTTP server an endpoint that is neither
chat nor completion, a profile, and a pause that stops the schedulers.

SGLang is in no gate image, so the modules the hooks read are stand-ins:
`get_parallel` with the rank's coordinates, and the loads' address and shared
memory reader. The HTTP server's module is SGLang's own where it is installed.
"""

import asyncio
import functools
import importlib.util
import select
import socket
import sys
import types
from unittest import mock

import fastapi
import pytest
import zmq

import compass.engines
from compass.core import clock_transport, hooks, loop, runfile
from compass.core import runtime as clock
from compass.core.clock import NER, ClockAbort, ClockAuthority, LpId
from compass.core.runtime import LPRuntime
from compass.engines.sglang import plugin
from tests.compass.clock.test_lp_runtime import FakeConn

PORTS = types.SimpleNamespace(
    scheduler_input_ipc_name="ipc://request",
    detokenizer_ipc_name="ipc://output",
    tokenizer_ipc_name="ipc://reply",
)


class Socket:
    def __init__(self):
        self.channels = None

    def wrap(self, rt, channels):
        self.channels = set(channels)


@pytest.fixture
def sglang(monkeypatch):
    """The parallel context the hooks read, set per test."""
    parallel = types.SimpleNamespace(
        tp_rank=0, dp_rank=None, dp_size=1, load_balance_method="round_robin"
    )
    modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.runtime_context": types.ModuleType("rc"),
    }
    modules["sglang.srt.runtime_context"].get_parallel = lambda: parallel
    modules["sglang.srt.managers.load_snapshot"] = types.SimpleNamespace(
        ShmLoadSnapshotReader=lambda path, dp_size: (path, dp_size),
        _zmq_addr_for=lambda port_args: "ipc://load",
        should_use_zmq=lambda: True,
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return parallel


@pytest.fixture
def runtimes(monkeypatch):
    """Each runtime a hook installs: its LP, socket kinds, and run start."""
    made = []
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    monkeypatch.setattr(clock, "install", made.append)
    monkeypatch.setattr(LPRuntime, "start_run", lambda rt: setattr(rt, "started", True))
    return made


def _run(dp: int, **more) -> dict:
    return {
        "engine": "sglang",
        "data_parallel_size": dp,
        "clock_endpoint": "tcp://127.0.0.1:1",
    } | more


def _named(runtimes) -> dict[str, tuple[str, ...]]:
    """The channels of each address the last installed runtime names, or {} if its
    run has started or none is installed."""
    return {
        a: clock.socket_channels(rt, k)
        for rt in runtimes[-1:]
        if not rt.started
        for a, k in rt.endpoints.items()
    }


def _construct(hook, manager, runtimes) -> dict[str, tuple[str, ...]]:
    """What is `_named` inside the constructor, where SGLang opens its sockets."""
    calls = []
    hook(lambda self, *a: calls.append((a, _named(runtimes))), manager, None, PORTS)
    ((args, opened),) = calls
    assert args == (None, PORTS)
    return opened


@pytest.mark.parametrize("dp", [1, 2])
def test_each_dp_rank_scheduler_installs_its_own_lp(sglang, runtimes, dp):
    hook = plugin._lp(_run(dp), plugin._scheduler)
    sglang.dp_size = dp
    for r in range(dp):
        sglang.dp_rank = r if dp > 1 else None
        lp = "scheduler" if dp == 1 else f"scheduler-dp{r}"
        sender = "frontend" if dp == 1 else "controller"
        assert _construct(hook, object(), runtimes) == {
            "ipc://request": (f"{sender}->{lp}:request#dp{r}",),
            "ipc://output": (f"{lp}->detokenizer:output#dp{r}",),
            "ipc://reply": (f"{lp}->frontend:reply#dp{r}",),
        }
        assert len(runtimes) == r + 1
        assert runtimes[r].me == LpId(lp) and runtimes[r].started


def test_a_scheduler_past_tp_rank_0_joins_its_rank_0(sglang, runtimes):
    sglang.tp_rank = 1
    hook = plugin._lp(_run(1), plugin._scheduler)
    assert _construct(hook, object(), runtimes) == {}
    assert runtimes == []


@pytest.fixture
def registered(monkeypatch):
    """The hook `plugin.general` registers on each target under a run."""
    registered = {}
    registry = types.SimpleNamespace(
        HookRegistry=types.SimpleNamespace(
            register=lambda target, hook, hook_type: registered.update({target: hook}),
            apply_hooks=None,
        ),
        HookType=types.SimpleNamespace(AROUND="around", REPLACE="replace"),
    )
    managers = types.SimpleNamespace(io_struct=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", registry)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", managers)
    monkeypatch.setitem(sys.modules, "sglang.srt.environ", mock.Mock())
    monkeypatch.setattr(hooks, "install", lambda modules: None)
    monkeypatch.setattr(runfile, "spec", lambda: _run(1))
    plugin.general()
    return registered


@pytest.mark.parametrize(
    "loop",
    [
        "scheduler.Scheduler.run_event_loop",
        "detokenizer_manager.DetokenizerManager.event_loop",
        "data_parallel_controller.DataParallelController.event_loop",
    ],
)
@pytest.mark.parametrize(
    "error, told",
    [
        (ValueError("logprob_start_len 0"), ["ValueError: logprob_start_len 0"]),
        (SystemExit(1), []),
        (KeyboardInterrupt(), []),
    ],
)
def test_an_error_out_of_a_loop_is_told_to_the_clock(
    registered, monkeypatch, loop, error, told
):
    conn = FakeConn()
    table, _ = compass.engines.topology(_run(1))
    rt = LPRuntime(LpId("scheduler"), table, conn)
    monkeypatch.setattr(clock, "_installed", rt)
    broken = mock.Mock(side_effect=error)
    # The controller's loop is Compass's own, which first idles on the clock.
    monkeypatch.setattr(clock, "idle", broken)
    hook = registered[plugin.MANAGERS + loop]
    with pytest.raises(type(error)) as left:
        hook(*([] if "DataParallel" in loop else [broken]), mock.Mock())
    assert left.value is error
    assert conn.sent == [("FAILED", text) for text in told]


@pytest.mark.parametrize("hung", [False, True])
def test_a_scheduler_past_tp_rank_0_tells_the_clock_its_error(
    registered, sglang, monkeypatch, hung
):
    # Plain TP has no DP rank; the ranks of the other case differ.
    dp, sglang.tp_rank, sglang.dp_rank = (1, 1, None) if hung else (2, 2, 1)
    table, _ = compass.engines.topology(_run(dp))
    server = clock_transport.serve(ClockAuthority(table), "tcp://127.0.0.1:0")
    silent = socket.create_server(("127.0.0.1", 0))  # accepts, and never answers
    end = f"tcp://127.0.0.1:{silent.getsockname()[1]}" if hung else server.endpoint
    monkeypatch.setattr(runfile, "spec", lambda: _run(dp, clock_endpoint=end))
    monkeypatch.setattr(clock, "_installed", None)
    limit = socket.setdefaulttimeout
    if hung:
        monkeypatch.setattr(plugin, "setdefaulttimeout", lambda s: limit(s / 100))
    frontend = clock_transport.connect(LpId("frontend"), server.endpoint)
    frontend.send((NER, float("inf"), [], float("inf")))
    error = ValueError("no price")
    try:
        with pytest.raises(ValueError) as left:
            registered[plugin.MANAGERS + "scheduler.Scheduler.run_event_loop"](
                mock.Mock(side_effect=error), mock.Mock()
            )
        assert left.value is error
        if not hung:
            assert select.select([frontend], [], [], 10)[0], "the clock was not told"
            named = (
                "^scheduler-dp1 member TP rank 2 ended the run: ValueError: no price"
            )
            with pytest.raises(ClockAbort, match=named):
                frontend.recv()
    finally:
        limit(None)
        silent.close()
        server.close()


def test_a_scheduler_refuses_a_beam_search_by_name(registered):
    coordinator = "sglang.srt.beam_search.coordinator.BeamCoordinator."
    refuse = registered[coordinator + "validate_and_init"]
    # As the scheduler calls it: the text it returns is the HTTP 400's.
    assert refuse(None, req=None, recv_req=None).startswith("beam_width: ")


@pytest.mark.parametrize(
    "module, name, served",
    [
        ("serving_chat", "OpenAIServingChat", True),
        ("serving_completions", "OpenAIServingCompletion", True),
        ("serving_score", "OpenAIServingScore", False),
    ],
)
def test_only_chat_and_completion_requests_are_served(registered, module, name, served):
    async def handle_request(self, request, raw_request):
        return "served"

    def convert(self): ...

    convert.__module__ = "sglang.srt.entrypoints.openai." + module
    convert.__qualname__ = name + "._convert_to_internal_request"
    serving = mock.Mock(create_error_response=lambda message: message)
    type(serving)._convert_to_internal_request = convert
    base = "sglang.srt.entrypoints.openai.serving_base.OpenAIServingBase."
    raw = types.SimpleNamespace(url=types.SimpleNamespace(path="/v1/x"))
    hook = registered[base + "handle_request"]
    reply = asyncio.run(hook(handle_request, serving, None, raw))
    assert (reply == "served") is served and (served or reply.startswith("/v1/x: "))


CONTROL = plugin.MANAGERS + "tokenizer_control_mixin.TokenizerControlMixin."


@pytest.mark.parametrize(
    "target, route",
    [
        (CONTROL + "start_profile", "/start_profile"),
        (CONTROL + "stop_profile", "/stop_profile"),
        (
            plugin.OPENAI
            + "serving_transcription.OpenAIServingTranscription.create_transcription",
            "/v1/audio/transcriptions",
        ),
    ],
)
def test_a_route_a_run_cannot_serve_is_refused_by_name(registered, target, route):
    with pytest.raises(fastapi.HTTPException) as refused:
        asyncio.run(registered[target](mock.Mock()))
    assert refused.value.status_code == 400
    assert refused.value.detail.startswith(route + ": ")


@pytest.mark.parametrize("mode", ["abort", "in_place", "retract"])
def test_only_a_pause_that_aborts_reaches_the_manager(registered, mode):
    manager = plugin.MANAGERS + "tokenizer_manager.TokenizerManager."
    pause = registered[manager + "pause_generation"]
    orig, obj = mock.AsyncMock(), types.SimpleNamespace(mode=mode)
    if mode == "abort":
        asyncio.run(pause(orig, "manager", obj))
        orig.assert_awaited_once_with("manager", obj)
        return
    with pytest.raises(
        fastapi.HTTPException, match=f"/pause_generation: mode '{mode}'"
    ):
        asyncio.run(pause(orig, "manager", obj))
    orig.assert_not_called()


def test_the_controller_hands_each_rank_its_own_channel(sglang, runtimes):
    controller = types.SimpleNamespace(workers=[Socket(), Socket()])
    hook = plugin._lp(_run(2), plugin._controller, plugin._controller_wired)
    opened = _construct(hook, controller, runtimes)
    (rt,) = runtimes
    assert rt.me == LpId("controller") and rt.started
    assert opened == {"ipc://request": ("frontend->controller:request",)}
    assert [w.channels for w in controller.workers] == [
        {"controller->scheduler-dp0:request#dp0"},
        {"controller->scheduler-dp1:request#dp1"},
    ]


def test_the_detokenizer_takes_every_rank_s_outputs(sglang, runtimes):
    run = _run(2)
    detokenizer = types.SimpleNamespace(recv_from_scheduler=Socket(), tokenizer=None)
    wired = functools.partial(plugin._detokenizer_wired, run)
    hook = plugin._lp(run, plugin._detokenizer, wired)
    opened = _construct(hook, detokenizer, runtimes)
    assert opened == {"ipc://reply": ("detokenizer->frontend:output",)}
    assert detokenizer.recv_from_scheduler.channels == {
        "scheduler-dp0->detokenizer:output#dp0",
        "scheduler-dp1->detokenizer:output#dp1",
    }


class TokenizerManager:
    def __init__(self, server_args, port_args):
        pass


@pytest.fixture
def http_server(monkeypatch):
    """SGLang's HTTP server module, its app a mock."""
    if importlib.util.find_spec("sglang") is None:
        server = types.SimpleNamespace(app=None, TokenizerManager=TokenizerManager)
        entrypoints = types.SimpleNamespace(http_server=server)
        environ = types.SimpleNamespace(envs=mock.MagicMock())
        monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints", entrypoints)
        monkeypatch.setitem(sys.modules, "sglang.srt.environ", environ)
    from sglang.srt.entrypoints import http_server

    monkeypatch.setattr(http_server, "app", mock.MagicMock())
    monkeypatch.setattr(loop, "_parts", {})
    return http_server


@pytest.mark.parametrize(
    "dp, request_channel",
    [(1, "frontend->scheduler:request#dp0"), (2, "frontend->controller:request")],
)
def test_the_frontend_sends_its_requests_to_the_lp_that_takes_them(
    http_server, runtimes, dp, request_channel
):
    manager = types.SimpleNamespace(recv_from_detokenizer=Socket())
    opened = {}

    init = mock.create_autospec(
        http_server.TokenizerManager.__init__,
        side_effect=lambda *_: opened.update(_named(runtimes)),
    )
    plugin._frontend(_run(dp))(init, manager, None, PORTS)
    init.assert_called_once_with(manager, None, PORTS)
    (rt,) = runtimes
    assert rt.me == LpId("frontend") and rt.started
    assert opened == {"ipc://request": (request_channel,)}
    ranks = ["scheduler"] if dp == 1 else ["scheduler-dp0", "scheduler-dp1"]
    assert manager.recv_from_detokenizer.channels == {
        "detokenizer->frontend:output",
        *(f"{lp}->frontend:reply#dp{r}" for r, lp in enumerate(ranks)),
    }


@pytest.mark.parametrize("stated", [True, False])
def test_the_frontend_charges_a_requests_intake_as_the_run_file_states_it(
    http_server, runtimes, caplog, stated
):
    term = {"fixed_s": 1e-3, "per_byte_s": 2e-9, "idle_s": 3e-3, "bytes": [10, 90]}
    run = _run(1) | ({"host": {"http_intake": term}} if stated else {})
    manager = types.SimpleNamespace(recv_from_detokenizer=Socket())
    init = mock.create_autospec(http_server.TokenizerManager.__init__)
    plugin._frontend(run)(init, manager, None, PORTS)
    channel = loop.HttpChannel(None, None)
    assert channel.per_event is None and channel.relay is None
    if not stated:
        assert channel.intake is channel.hull is channel.intake_b is None
        return
    assert channel.intake == (1e-3, 2e-9, 3e-3) and channel.hull == (10, 90)
    assert channel.intake_b(50) == pytest.approx(1e-7)
    channel.extrapolated("frontend", 100, (10, 90), 0.0, 3e-3)
    assert "a request body of 100 B, outside the 10 to 90 B" in caplog.text


LOADS = {f"scheduler-dp{r}->controller:load#dp{r}" for r in (0, 1)}


def test_a_load_aware_scheduler_names_the_address_of_its_loads(sglang, runtimes):
    sglang.dp_size, sglang.dp_rank = 2, 1
    run = _run(2, load_balance_method="total_requests")
    opened = _construct(plugin._lp(run, plugin._scheduler), object(), runtimes)
    assert opened["ipc://load"] == ("scheduler-dp1->controller:load#dp1",)


def test_a_rank_s_loads_reach_the_controller_on_its_channel(
    sglang, monkeypatch, tmp_path
):
    # More than the socket pair holds at zmq's default high-water marks.
    burst = 3000
    table, _ = compass.engines.topology(_run(2, load_balance_method="total_requests"))
    addr, ch = f"ipc://{tmp_path}/load", "scheduler-dp1->controller:load#dp1"
    arrival = table.channel(ch).lookahead_s
    grant = (1.0, {ch: [(k, arrival) for k in range(burst)]})
    controller = LPRuntime(LpId("controller"), table, FakeConn(grant))
    monkeypatch.setattr(clock, "_installed", controller)
    reader = types.SimpleNamespace()
    plugin._load_reader(reader, addr, "shm", 2)
    pull = reader._socket
    plugin._controller_wired(
        types.SimpleNamespace(
            workers=[Socket(), Socket()], load_snapshot_reader=reader
        ),
        controller,
    )
    scheduler = LPRuntime(LpId("scheduler-dp1"), table, FakeConn())
    scheduler.endpoints[addr] = "load#dp1"
    monkeypatch.setattr(clock, "_installed", scheduler)
    writer = types.SimpleNamespace()
    plugin._load_writer(writer, addr, 2, 1, 0)
    try:
        assert set(pull.into) == LOADS and writer._socket.into == (ch,)
        assert reader._shm_reader == ("shm", 2) and writer.publish_interval == 1
        controller.start_run()
        scheduler.start_run()
        for k in range(burst):
            writer._socket.send(b"load %d" % k, zmq.NOBLOCK)
        with pytest.raises(zmq.Again):  # sent, and not yet released
            plugin._recv(pull, zmq.NOBLOCK)
        controller.next_event(2.0)
        read = [plugin._recv(pull, zmq.NOBLOCK) for _ in range(burst)]
        assert read == [b"load %d" % k for k in range(burst)]
        with pytest.raises(zmq.Again):
            plugin._recv(pull, zmq.NOBLOCK)
    finally:
        writer._socket.close()
        pull.close()


@pytest.mark.parametrize(
    "tp_rank, writer, load, raises",
    [
        (0, types.SimpleNamespace(publish_counter=0), "load", False),
        (0, types.SimpleNamespace(publish_counter=1), None, False),  # held back
        (0, types.SimpleNamespace(publish_counter=0), None, True),  # not sent
        (0, None, None, True),  # not built
        (1, None, None, False),
    ],
)
def test_a_load_a_rank_cannot_send_stops_it(sglang, tp_rank, writer, load, raises):
    sglang.tp_rank = tp_rank
    scheduler = types.SimpleNamespace(load_snapshot_writer=writer)

    def publish():
        return plugin._publish_load(lambda self, force: load, scheduler, force=True)

    if raises:
        with pytest.raises(RuntimeError, match="load did not reach the DP controller"):
            publish()
    else:
        assert publish() == load


def test_a_prefill_rank_s_unsent_load_does_not_stop_it(sglang):
    loads = sys.modules["sglang.srt.managers.load_snapshot"]
    loads.should_use_zmq = lambda: False
    scheduler = types.SimpleNamespace(load_snapshot_writer=None)
    assert plugin._publish_load(lambda self, force: None, scheduler) is None


@pytest.mark.parametrize("fault", [None, "decode", "write", "read"])
def test_a_load_the_controller_cannot_take_stops_it(sglang, fault):
    slots = {}

    def step(name):
        if fault == name:
            raise ValueError(name)

    def decode(frame):
        step("decode")
        return types.SimpleNamespace(dp_rank=int(frame[:1]), reqs=int(frame[1:]))

    def writer(path, dp_size, dp_rank):
        def write(load):
            step("write")
            slots[dp_rank] = load

        return types.SimpleNamespace(write=write)

    loads = sys.modules["sglang.srt.managers.load_snapshot"]
    loads.snapshot_decoder = types.SimpleNamespace(decode=decode)
    loads.ShmLoadSnapshotWriter = writer
    frames = [b"01", b"12", b"03"]

    def recv(flags):
        if not frames:
            raise zmq.Again()
        return frames.pop(0)

    reader = types.SimpleNamespace(
        _socket=types.SimpleNamespace(recv=recv),
        _shm_path="shm",
        dp_size=2,
        _shm_writers={},
        _shm_reader=types.SimpleNamespace(
            read=lambda r: None if fault == "read" else slots[r]
        ),
    )
    if fault is None:
        plugin._poll_loads(reader)
        assert {r: load.reqs for r, load in slots.items()} == {0: 3, 1: 2}
        return
    error = "does not read back from shm" if fault == "read" else fault
    with pytest.raises((RuntimeError, ValueError), match=error):
        plugin._poll_loads(reader)


@pytest.mark.parametrize("load_aware", [True, False])
def test_the_controller_drains_the_loads_each_pass_of_a_load_aware_method(
    monkeypatch, load_aware
):
    ended = iter([False, False, True])
    monkeypatch.setattr(clock, "idle", lambda deadline: next(ended))
    parked = types.SimpleNamespace(wait=lambda: None)
    monkeypatch.setattr(
        plugin, "threading", types.SimpleNamespace(Event=lambda: parked)
    )
    passes = []

    def recv(socket, flags):
        passes.append("requests")
        raise zmq.Again()

    monkeypatch.setattr(plugin, "_sock_recv", recv)
    plugin._controller_loop(
        types.SimpleNamespace(
            refresh_load_budget_on_dispatch=load_aware,
            load_snapshot_reader=types.SimpleNamespace(
                poll=lambda: passes.append("loads")
            ),
            soft_watchdog=types.SimpleNamespace(feed=lambda: None),
            recv_from_tokenizer=None,
        )
    )
    assert passes == (["loads", "requests"] if load_aware else ["requests"]) * 2
