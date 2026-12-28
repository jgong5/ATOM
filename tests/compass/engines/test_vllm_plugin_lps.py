# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's DP coordinator and engine core at DP2, each started as its process
starts it: the LP it installs, and the channels its sockets' addresses carry
as vLLM opens them. Then the requests its API server refuses.

The modules are vLLM's own where it is installed, as in its engine image, and
otherwise the stand-ins below, whose functions take vLLM's arguments, those
that are passed here. No socket is opened: vLLM's functions that open them are
replaced, by signature.
"""

import importlib.util
import queue
import sys
import threading
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import zmq
from test_vllm_plugin_ranks import _Rt

from compass.core import clock_transport, loop, runfile
from compass.core import runtime as clock
from compass.core.clock import LpId
from compass.engines.vllm import plugin


class DPCoordinatorProc:
    @staticmethod
    def run_coordinator(
        engine_count,
        front_publish_address,
        back_output_address,
        back_publish_address,
        enable_wave_coordination=True,
    ):
        DPCoordinatorProc().process_input_socket(
            front_publish_address, back_output_address, back_publish_address
        )

    def process_input_socket(
        self, front_publish_address, back_output_address, back_publish_address
    ):
        pass


class EngineCoreProc:
    @staticmethod
    def run_engine_core(*args, dp_rank=0, local_dp_rank=0, **kwargs):
        pass

    def process_input_sockets(
        self, input_addresses, coord_input_address, identity, ready_event
    ):
        pass

    def process_output_sockets(self, output_paths, coord_output_path, engine_index):
        pass

    def run_busy_loop(self):
        pass

    def _handle_client_request(self, request_type, request):
        pass


@pytest.fixture
def vllm(monkeypatch):
    """`vllm.v1.engine`, in a DP2 run whose clock is not connected."""
    if importlib.util.find_spec("vllm") is None:
        coordinator = NS(DPCoordinatorProc=DPCoordinatorProc, zmq=zmq)
        core = NS(
            EngineCoreProc=EngineCoreProc,
            EngineCoreRequestType=NS(WAKEUP="wakeup"),
            EngineZmqAddresses=NS,
        )
        stand_ins = {
            "vllm.v1.engine": NS(coordinator=coordinator, core=core),
            "vllm.v1.executor.uniproc_executor": NS(UniProcExecutor=object),
        }
        for name, module in stand_ins.items():
            monkeypatch.setitem(sys.modules, name, module)
    from vllm.v1.engine import coordinator, core

    # What the plugin rebinds is put back, or is a subclass's.
    monkeypatch.setattr(coordinator, "zmq", coordinator.zmq)
    engine_core = type("EngineCoreProc", (core.EngineCoreProc,), {})
    monkeypatch.setattr(core, "EngineCoreProc", engine_core)
    run = {
        "engine": "vllm",
        "data_parallel_size": 2,
        "clock_endpoint": "tcp://127.0.0.1:1",
    }
    monkeypatch.setattr(runfile, "spec", lambda: run)
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    monkeypatch.setattr(clock, "_installed", None)
    return NS(coordinator=coordinator, core=core)


def _opened(monkeypatch, cls, name: str, addresses) -> list:
    """Replace `cls`'s `name`, which opens its sockets. Each call lists the
    installed LP and, for each of ``addresses(*args)``, its channels or None."""
    calls = []

    def call(*args):
        rt = clock.installed()
        kinds = {a: rt.endpoints.get(a) for a in addresses(*args)}
        channels = {a: k and clock.socket_channels(rt, k) for a, k in kinds.items()}
        calls.append((rt.me, channels))

    opens = mock.create_autospec(getattr(cls, name), side_effect=call)
    monkeypatch.setattr(cls, name, opens)
    return calls


def test_the_api_server_refuses_what_it_cannot_price(monkeypatch):
    if importlib.util.find_spec("vllm") is None:
        online = NS(
            BeamSearchOnlineMixin=type("Mixin", (), {"beam_search": mock.Mock()})
        )

        class SamplingParams:
            def __init__(self, logprobs=None):
                self.num_logprobs = logprobs
                self._verify_args()

            def _verify_args(self):
                if self.num_logprobs == -2:
                    raise RuntimeError("got -2")

        asks = lambda: SamplingParams(logprobs=0)
    else:
        from vllm.entrypoints.generate.beam_search import online
        from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
        from vllm.sampling_params import SamplingParams

        # What the Responses API calls before its stream or background task starts.
        responses = ResponsesRequest(
            input="a", include=["message.output_text.logprobs"], stream=True
        )
        asks = lambda: responses.to_sampling_params(16)
    mixin = online.BeamSearchOnlineMixin
    monkeypatch.setattr(mixin, "beam_search", mixin.beam_search)  # put back after
    labels = NS(merge_async_iterators=None)
    verify = SamplingParams._verify_args
    monkeypatch.setattr(SamplingParams, "_verify_args", verify)
    coordinator = NS(DPCoordinator=type("C", (), {}), DPCoordinatorProc=NS())
    core = NS(EngineCoreProc=type("E", (), {}))
    # `_frontend` sets its other hooks on these.
    modules = {
        "vllm.entrypoints.launchers": mock.MagicMock(),
        "vllm.entrypoints.launchers.api_server": mock.MagicMock(),
        "vllm.renderers": mock.MagicMock(),
        "vllm.v1.engine": mock.MagicMock(coordinator=coordinator, core=core),
        "vllm.sampling_params": NS(SamplingParams=SamplingParams),
        "vllm": mock.MagicMock(),
        "vllm.entrypoints.generate": NS(label_reads=labels),
        "vllm.entrypoints.generate.beam_search": NS(online=online),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(loop, "_parts", {})
    monkeypatch.setattr(clock_transport, "connect", lambda *_: None)
    monkeypatch.setattr(clock, "_installed", None)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    run = {"engine": "vllm", "clock_endpoint": "tcp://127.0.0.1:1"}
    plugin._frontend(run)
    assert core.EngineCoreProc.run_engine_core is plugin._engine_core
    asks()  # the roofline prices it
    plugin._frontend(run | {"step_linear": {}})
    # As vLLM's handlers do both: before a request is sent or a stream begins.
    with pytest.raises(ValueError, match="^use_beam_search: "):
        mixin().beam_search(prompt=None, request_id="r", params=None)
    with pytest.raises(ValueError, match="^logprobs: "):
        asks()
    # vLLM's own check still comes first; its error is no ValueError.
    with pytest.raises(Exception, match="got -2"):
        SamplingParams(logprobs=-2)
    SamplingParams()
    # A label read passes it its requests before any is sent.
    with pytest.raises(
        ValueError, match="^/generative_scoring, /v1/decisions, /v1/sys"
    ):
        labels.merge_async_iterators()


def test_the_coordinator_opens_its_sockets_on_its_lps_channels(vllm, monkeypatch):
    calls = _opened(
        monkeypatch,
        vllm.coordinator.DPCoordinatorProc,
        "process_input_socket",
        lambda self, front, back, *_: (front, back),
    )
    plugin._coordinator(
        engine_count=2,
        front_publish_address="ipc://front",
        back_output_address="ipc://back",
        back_publish_address="ipc://publish",
        enable_wave_coordination=False,
    )
    channels = {
        "ipc://front": (
            "frontend->coordinator:subscribe",
            "coordinator->frontend:stats",
        ),
        "ipc://back": (
            "engine-dp0->coordinator:stats#dp0",
            "engine-dp1->coordinator:stats#dp1",
        ),
    }
    assert calls == [(LpId("coordinator"), channels)]


def _as_engine_core(monkeypatch, r: int) -> None:
    """Install the plugin as vLLM does in the process of DP rank `r`'s engine core."""
    process = NS(name=f"EngineCore_DP{r}")
    monkeypatch.setattr(
        plugin,
        "multiprocessing",
        NS(current_process=lambda: process, parent_process=lambda: "the API server"),
    )
    plugin.general()


def test_an_error_as_an_engine_core_is_built_is_told_to_the_clock(vllm, monkeypatch):
    def build(**kwargs):
        _as_engine_core(monkeypatch, kwargs["dp_rank"])
        raise ValueError("no price")

    cls, conn = vllm.core.EngineCoreProc, NS(send=mock.Mock())
    target = mock.create_autospec(cls.run_engine_core, side_effect=build)
    monkeypatch.setattr(cls, "run_engine_core", target)
    monkeypatch.setattr(clock_transport, "connect", lambda *_: conn)
    with pytest.raises(ValueError, match="no price"):
        plugin._engine_core(dp_rank=1)
    assert clock.installed().me == LpId("engine-dp1")
    assert conn.send.call_args.args == (("FAILED", "ValueError: no price"),)


def _engine_core(vllm, r: int):
    """DP rank `r`'s engine core, its input thread's sockets opened."""
    core = object.__new__(vllm.core.EngineCoreProc)
    core.engine_index = r
    core.vllm_config = NS(parallel_config=NS(data_parallel_rank=r))
    core.input_queue, core.output_queue = queue.Queue(), queue.Queue()
    core.addresses = vllm.core.EngineZmqAddresses(
        inputs=["ipc://in"],
        outputs=["ipc://out"],
        coordinator_input="ipc://publish",
        coordinator_output="ipc://back",
    )
    core.process_input_sockets(core.addresses.inputs, "ipc://publish", b"", None)
    return core


@pytest.mark.parametrize("r", [0, 1])
def test_an_engine_core_opens_its_sockets_on_its_ranks_channels(vllm, monkeypatch, r):
    cls = vllm.core.EngineCoreProc
    calls = _opened(
        monkeypatch,
        cls,
        "process_input_sockets",
        lambda self, *_: ("ipc://in", "ipc://out", self.addresses.coordinator_output),
    )
    _as_engine_core(monkeypatch, r)
    _engine_core(vllm, r)
    lp = f"engine-dp{r}"
    channels = {
        "ipc://in": (f"frontend->{lp}:request#dp{r}",),
        "ipc://out": (f"{lp}->frontend:output#dp{r}",),
        "ipc://back": (f"{lp}->coordinator:stats#dp{r}",),
    }
    assert calls == [(LpId(lp), channels)]


def test_a_refusal_on_the_input_thread_is_sent_by_the_loop(vllm, monkeypatch):
    """Only the clock's owner, which runs the loop, may stamp the reply."""
    cls, handled = vllm.core.EngineCoreProc, mock.Mock()
    _opened(monkeypatch, cls, "process_input_sockets", lambda *_: ())
    monkeypatch.setattr(cls, "_handle_client_request", lambda _, *item: handled(*item))
    _as_engine_core(monkeypatch, 1)
    core, rt = _engine_core(vllm, 1), clock.installed()
    rt.in_run, rt.stamp_send = True, lambda ch: (rt.owner, ch)
    refusal = (0, "vLLM's error reply")
    refusing = threading.Thread(target=core.output_queue.put_nowait, args=(refusal,))
    refusing.start()
    refusing.join()
    assert core.output_queue.q.empty()
    core._handle_client_request(*core.input_queue.get_nowait())
    out = "engine-dp1->frontend:output#dp1"
    assert core.output_queue.q.get_nowait() == (out, (rt.owner, out), refusal)
    handled.assert_not_called()
    wakeup = (vllm.core.EngineCoreRequestType.WAKEUP, None)
    core._handle_client_request(*wakeup)
    handled.assert_called_once_with(*wakeup)


@pytest.mark.parametrize("fitted", [{}, {"step_linear": {}, "host": {"laws": "its"}}])
def test_an_engine_core_charges_the_run_files_host_laws(vllm, monkeypatch, fitted):
    cls, charge = vllm.core.EngineCoreProc, mock.create_autospec(plugin._charge)
    monkeypatch.setattr(cls, "run_busy_loop", lambda self: "ran")
    monkeypatch.setattr(plugin, "_charge", charge)
    runfile.spec().update(fitted)
    _as_engine_core(monkeypatch, 0)
    core = object.__new__(cls)
    core.input_queue, core.model_executor = queue.Queue(), None
    assert core.run_busy_loop() == "ran"
    assert charge.call_args.args[-1] == ("its" if fitted else None)


@pytest.mark.parametrize(
    "priced, caching", [(True, True), (True, False), (False, True)]
)
def test_an_engine_core_finds_a_request_once_its_prompt_is_hashed(
    vllm, monkeypatch, priced, caching
):
    cls, rt = vllm.core.EngineCoreProc, _Rt()
    monkeypatch.setattr(cls, "run_busy_loop", lambda self: None)
    monkeypatch.setattr(plugin, "_charge", mock.Mock())
    rate = {"fixed_s": 1.0, "tokens_per_s": 100}
    term = {"block_hash": rate} if priced else {"encode": rate}
    runfile.spec()["host"] = {"tokenizer": term}
    _as_engine_core(monkeypatch, 0)
    core = object.__new__(cls)
    core.input_queue, core.model_executor = queue.Queue(), None
    core.request_block_hasher = mock.Mock() if caching else None
    core.run_busy_loop()
    monkeypatch.setattr(clock, "_installed", rt)
    rt.calls = rt.idle_calls = 0
    rt.next_event, rt.notify = lambda t, _: rt.advance_to(t), mock.Mock()
    rt.in_run, waiting = True, core.input_queue
    add, abort = NS(name="ADD"), (NS(name="ABORT"), ["a"])
    for tokens in (200, 100):  # hashed at 3 s, then at 5 s
        waiting.put_nowait((add, (NS(num_prompt_tokens=tokens), 0)))
    waiting.put_nowait(abort)
    rt.now = 2.0  # a step ends, which the hashes ran beside
    assert waiting.empty() is (priced and caching)
    found = []
    for _ in range(3):
        waiting.get()
        found.append(rt.now)
    assert found == ([3.0, 5.0, 5.0] if priced and caching else [2.0] * 3)
