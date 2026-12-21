# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's entry points into Compass, named in ``compass/pyproject.toml``.

`general`, a ``sglang.srt.plugins`` entry, installs the clock hooks; SGLang
calls it in every process it starts. Under a run it also registers, with
SGLang's hook registry, the LP runtime each process installs as its manager is
constructed: the tokenizer manager's (``frontend``), the detokenizer's and the
scheduler's, each wiring its sockets to its channels. The scheduler builds the
simulated worker (`runner.Worker`) and idles on its LP's clock. Before the DP
controller starts, it refuses a dispatch method the run's channels do not
carry (`topology.check_dispatch`). `platform`, a ``sglang.srt.platforms``
entry, names `Platform`, an out-of-tree SGLang platform answering the run's
device from its machine spec, so a simulated run needs no driver. Without a
run file (`compass.core.runfile.ENV`) both return at once and SGLang runs as
it would.
"""

import functools
import math
import threading

import compass.engines
from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.core.clock.identity import LpId
from compass.engines.sglang import topology
from compass.engines.sglang.clock_modules import CLOCK_MODULES
from compass.engines.sglang.topology import DETOKENIZER

SCHEDULER = LpId("scheduler")
#: The run's channel kind of each of a process's socket addresses, by the
#: `PortArgs` field that holds it. The tokenizer manager's own socket takes two
#: channels, the detokenizer's and the scheduler's replies, so it names none.
ENDPOINTS = {
    "scheduler": {
        "scheduler_input_ipc_name": "request#dp0",
        "detokenizer_ipc_name": "output#dp0",
        "tokenizer_ipc_name": "reply#dp0",
    },
    DETOKENIZER: {
        "detokenizer_ipc_name": "output#dp0",
        "tokenizer_ipc_name": "output",
    },
    "frontend": {"scheduler_input_ipc_name": "request#dp0"},
}
MANAGERS = "sglang.srt.managers."
OPENAI = "sglang.srt.entrypoints.openai."
#: The jobs a chat or completion request hands the API server's pool: its
#: conversion to SGLang's request, the chat template rendered.
REQUEST_JOBS = frozenset(
    {
        OPENAI + "serving_chat.OpenAIServingChat._convert_to_internal_request",
        OPENAI
        + "serving_completions.OpenAIServingCompletion._convert_to_internal_request",
    }
)
#: The tokenizer manager's wait for a shutdown signal, which wakes every 5 s:
#: a timer that does not keep the run alive.
DAEMON_TIMERS = frozenset({"TokenizerManager.sigterm_watchdog"})

CONTROLLER_INIT = (
    "sglang.srt.managers.data_parallel_controller.DataParallelController.__init__"
)


def general() -> None:
    hooks.install(CLOCK_MODULES)
    run = runfile.spec()
    if run is None:
        return
    if run.get("data_parallel_size", 1) != 1:
        raise ValueError(
            f"the run file's data_parallel_size is {run['data_parallel_size']}; "
            "the SGLang adapter installs no runtime in the DP controller, so it "
            "serves one scheduler"
        )
    from sglang.srt.managers import io_struct
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(CONTROLLER_INIT, check_dispatch, HookType.BEFORE)

    # A pickled frame goes out on pyzmq's own socket, past its channel's stamp:
    # a run's sockets carry SGLang's msgpack frames, whatever the environment.
    io_struct._USE_PICKLE_IPC = False

    around = functools.partial(HookRegistry.register, hook_type=HookType.AROUND)
    replace = functools.partial(HookRegistry.register, hook_type=HookType.REPLACE)
    replace(MANAGERS + "io_struct.sock_recv", _sock_recv)
    # The server's own GC freeze after warmup is no request of the run's traffic:
    # its send to the scheduler has no trigger to take its time from.
    replace(
        "sglang.srt.entrypoints.http_server._freeze_gc_after_server_warmup",
        lambda server_args: None,
    )
    around(MANAGERS + "scheduler.Scheduler.__init__", _lp(SCHEDULER, run))
    replace(
        MANAGERS + "scheduler.Scheduler.init_tp_model_worker", _init_tp_model_worker
    )
    around(MANAGERS + "scheduler.Scheduler.on_idle", _on_idle)
    around(
        MANAGERS + "detokenizer_manager.DetokenizerManager.__init__",
        _lp(LpId(DETOKENIZER), run),
    )
    around(MANAGERS + "tokenizer_manager.TokenizerManager.__init__", _frontend(run))


def check_dispatch(*args, **kwargs) -> None:
    """Refuse the DP controller's ``--load-balance-method`` unless the run's
    channels carry what it reads."""
    from sglang.srt.runtime_context import get_parallel

    topology.check_dispatch(get_parallel().load_balance_method)


def _runtime(lp: LpId, run: dict, port_args) -> clock.LPRuntime:
    from compass.core.clock_transport import connect

    table, _ = compass.engines.topology(run)
    rt = clock.LPRuntime(lp, table, connect(lp, run["clock_endpoint"]))
    clock.install(rt)
    rt.endpoints |= {
        getattr(port_args, field): kind for field, kind in ENDPOINTS[lp.name].items()
    }
    return rt


def _lp(lp: LpId, run: dict):
    """A manager's constructor that installs `lp`'s runtime before it opens its
    sockets, and starts the run once they are open."""

    def init(orig, self, server_args, port_args, *args, **kwargs):
        rt = _runtime(lp, run, port_args)
        orig(self, server_args, port_args, *args, **kwargs)
        rt.start_run()

    return init


def _sock_recv(socket, flags: int = 0):
    """`io_struct.sock_recv` on a channel's socket: a non-blocking read of a
    socket that holds no released frame raises `zmq.Again`, as pyzmq's does."""
    import zmq
    from sglang.srt.managers.io_struct import msgpack_decode

    if isinstance(socket, clock.WrappedSocket):
        if flags & zmq.NOBLOCK and not socket.poll(0):
            raise zmq.Again()
        return msgpack_decode(socket.recv())
    return msgpack_decode(socket.recv(flags=flags))


def _init_tp_model_worker(self) -> None:
    from sglang.srt.runtime_context import get_device

    from compass.engines.sglang.runner import Worker

    self.tp_worker = Worker(
        server_args=self.server_args,
        gpu_id=get_device().gpu_id,
        nccl_port=self.nccl_port,
    )


def _on_idle(orig, self) -> None:
    orig(self)
    # The scheduler's loop never blocks: an idle pass waits on its LP's clock,
    # and after the run it waits for the harness to stop it.
    if clock.idle(lambda: math.inf):
        threading.Event().wait()


def _frontend(run: dict):
    from compass.core import loop
    from compass.core.carriers import tracestate_stamp
    from compass.core.clock.channels import FRONTEND

    def stamp(scope):
        headers = scope["headers"]
        return tracestate_stamp(
            ",".join(v.decode("latin-1") for k, v in headers if k == b"tracestate")
        )

    def init(orig, self, server_args, port_args, *args, **kwargs):
        from sglang.srt.entrypoints import http_server
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_serving

        if not get_serving().skip_server_warmup:
            raise ValueError(
                "the server's warmup request is no request of the run's traffic, "
                "so its send has no trigger to take its time from: start SGLang "
                "with --skip-server-warmup"
            )
        loop.register(
            fast_paths=lambda: None,
            record_dir=lambda: None,
            intake_terms=lambda: loop.IntakeTerms(
                intake=None,
                hull=None,
                extrap=None,
                extrapolated=lambda *a: None,
                intake_bytes=None,
                relay=None,
                relay_bytes=None,
                stream=None,
                knot=False,
            ),
            stamp_router_conn=lambda *a: None,
            inline_extra=lambda body: 0,
            id_count=len,
            settle_at_send=_no_send_floor,
            service_jobs=frozenset(),
            module_service_jobs=REQUEST_JOBS,
            uv_step_jobs={},
            daemon_timers=DAEMON_TIMERS,
            admit_params_dir=None,
            server_keep_alive=lambda: float(envs.SGLANG_TIMEOUT_KEEP_ALIVE.get()),
            early_handoff_header=None,
        )
        rt = _runtime(FRONTEND, run, port_args)
        orig(self, server_args, port_args, *args, **kwargs)
        channels = (clock.channel_of(rt, "output"), clock.channel_of(rt, "reply#dp0"))
        self.recv_from_detokenizer.wrap(rt, channels)
        http_server.app.add_middleware(loop.HttpChannel, stamp=stamp)
        rt.start_run()

    return init


def _no_send_floor() -> None:
    raise ValueError(
        "the send floor holds the engine's request sends to their triggers; the "
        "SGLang adapter has no such hook, so run without it"
    )


def platform() -> str | None:
    return f"{__name__}.Platform" if runfile.spec() is not None else None


@functools.cache
def _platform() -> type:
    from sglang.srt.platforms.device_mixin import PlatformEnum
    from sglang.srt.platforms.interface import SRTPlatform

    from compass.cost.spec.machine import MachineSpec

    machine = MachineSpec.from_mapping(runfile.spec()["machine"])
    name = machine.value("device.product_name")
    memory = int(machine.value("device.memory.capacity_bytes"))

    class Platform(SRTPlatform):
        """The run's device: its name and memory from the machine spec, its
        tensors on the host, as the simulated runner holds no device tensor."""

        _enum = PlatformEnum.OOT
        device_name = "compass"
        device_type = "cpu"

        def get_device(self, device_id: int | None = None) -> str:
            return "cpu"

        def get_device_name(self, device_id: int = 0) -> str:
            return name

        def get_device_total_memory(self, device_id: int = 0) -> int:
            return memory

        def get_default_attention_backend(self) -> str:
            return "torch_native"

    return Platform


def __getattr__(name: str):
    # SGLang resolves `Platform` by name; it imports SGLang, so it is built on
    # first read, not at entry-point load.
    if name != "Platform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _platform()
