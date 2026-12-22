# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's entry points into Compass, named in ``compass/pyproject.toml``.

`general`, a ``vllm.general_plugins`` entry, installs the clock hooks; vLLM
calls it once in every process it starts. Under a run it also installs the LP
runtime of the API server (``frontend``), as ``vllm serve`` dispatches, and of
the engine core (``engine``), as the engine core is constructed, each
before its loop starts, and wires each process's sockets to its channels. The
API server's run starts once its engine client is built, the engine core's as
its busy loop starts. `platform`, a ``vllm.platform_plugins`` entry, names `Platform`,
vLLM's ROCm platform answering the run's device from its machine spec, so a
simulated run needs no driver. Without a run file (`compass.core.runfile.ENV`)
both return at once and vLLM runs as it would.
"""

import asyncio
import functools
import math
import multiprocessing
import os
import queue
import threading
from unittest import mock

import compass.engines
from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.core.clock.channels import FRONTEND
from compass.core.clock.identity import LpId
from compass.core.clock_transport import connect
from compass.engines.vllm.clock_modules import CLOCK_MODULES

ENGINE = LpId("engine")
#: The API server's timers that do not keep the run alive: its engine-error
#: watchdog and its periodic stats log.
DAEMON_TIMERS = frozenset({"watchdog_loop", "lifespan.<locals>._force_log"})
#: The renderer's jobs a request hands its pool: its chat template render, its
#: prompt's tokenization and a detokenization, each charged what its encode
#: and decode calls charge.
RENDERER_JOBS = frozenset(
    {
        "vllm.renderers.hf.safe_apply_chat_template",
        "vllm.renderers.base.BaseRenderer._tokenize_text_prompt",
        "vllm.renderers.base.BaseRenderer._decode",
    }
)


def general() -> None:
    hooks.install(CLOCK_MODULES)
    run = runfile.spec()
    if run is None:
        return
    if multiprocessing.parent_process() is None:
        _serve(run)
    elif multiprocessing.current_process().name == "EngineCore":
        _engine(run)


def _serve(run: dict) -> None:
    # Not at plugin load: vLLM runs its model inspection in a subprocess that
    # loads the plugins too, and is no API server.
    from vllm.entrypoints.cli.serve import ServeSubcommand

    cmd = ServeSubcommand.cmd

    def serve(args):
        _frontend(run)
        return cmd(args)

    ServeSubcommand.cmd = staticmethod(serve)


def _runtime(lp: LpId, run: dict) -> clock.LPRuntime:
    table, _ = compass.engines.topology(run)
    rt = clock.LPRuntime(lp, table, connect(lp, run["clock_endpoint"]))
    clock.install(rt)
    return rt


def _frontend(run: dict) -> None:
    if run.get("data_parallel_size", 1) != 1:
        raise ValueError(
            f"the run file's data_parallel_size is {run['data_parallel_size']}; "
            "the vLLM adapter installs no runtime in the DP coordinator, so it "
            "serves one engine core"
        )
    # Forked, an engine core would hold this process's runtime and plugins.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import envs

    from compass.core import loop
    from compass.core.carriers import tracestate_stamp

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
        module_service_jobs=RENDERER_JOBS,
        uv_step_jobs={},
        daemon_timers=DAEMON_TIMERS,
        admit_params_dir=None,
        server_keep_alive=lambda: float(envs.VLLM_HTTP_TIMEOUT_KEEP_ALIVE),
        early_handoff_header=None,
    )
    rt = _runtime(FRONTEND, run)
    from vllm.entrypoints.launchers import app as app_module
    from vllm.renderers import base as renderers
    from vllm.v1.engine import core_client

    bind = core_client.get_engine_zmq_bind_addresses

    def get_engine_zmq_bind_addresses(*args, **kwargs):
        addresses = bind(*args, **kwargs)
        clock.name_endpoints(0, addresses.inputs[0], "", addresses.outputs[0])
        return addresses

    middleware = app_module.init_entrypoints_middleware

    def stamp(scope):
        headers = scope["headers"]
        return tracestate_stamp(
            ",".join(v.decode("latin-1") for k, v in headers if k == b"tracestate")
        )

    def init_entrypoints_middleware(args, app, *rest):
        middleware(args, app, *rest)
        app.add_middleware(loop.HttpChannel, stamp=stamp)

    # The renderer's pool runs its jobs off the loop, so its jobs go to the
    # loop's executor, which times them on the frontend LP's clock.
    def submit(self, fn, /, *args, **kwargs):
        executor = asyncio.get_running_loop().executor
        return executor.submit(fn.func, *fn.args, *args, **fn.keywords, **kwargs)

    make_client = core_client.EngineCoreClient.make_async_mp_client

    # Its run starts with the engine client built: the client's first sends
    # are stamped, as the engine core, idle in its run, waits on them.
    def make_async_mp_client(*args, **kwargs):
        client = make_client(*args, **kwargs)
        rt.start_run()
        return client

    core_client.get_engine_zmq_bind_addresses = get_engine_zmq_bind_addresses
    core_client.EngineCoreClient.make_async_mp_client = staticmethod(
        make_async_mp_client
    )
    app_module.init_entrypoints_middleware = init_entrypoints_middleware
    renderers._SwappableExecutor.submit = submit


def _no_send_floor() -> None:
    raise ValueError(
        "the send floor holds the engine's request sends to their triggers; the "
        "vLLM adapter has no such hook, so run without it"
    )


def _engine(run: dict) -> None:
    rt = _runtime(ENGINE, run)
    from vllm.v1.engine.core import EngineCoreProc

    relayed = threading.Event()
    inputs = EngineCoreProc.process_input_sockets
    outputs = EngineCoreProc.process_output_sockets
    busy_loop = EngineCoreProc.run_busy_loop

    def process_input_sockets(self, input_addresses, *args):
        clock.name_endpoints(0, input_addresses[0], "", self.addresses.outputs[0])
        relay = clock.relay_queue(self.vllm_config.parallel_config)
        while not self.output_queue.empty():
            relay.put(self.output_queue.get_nowait())
        self.output_queue = relay
        relayed.set()
        return inputs(self, input_addresses, *args)

    def process_output_sockets(self, *args):
        relayed.wait()  # the output thread reads the relay, not the queue it replaced
        return outputs(self, *args)

    def run_busy_loop(self):
        self.input_queue.__class__ = _IdleQueue
        rt.start_run()
        return busy_loop(self)

    EngineCoreProc.process_input_sockets = process_input_sockets
    EngineCoreProc.process_output_sockets = process_output_sockets
    EngineCoreProc.run_busy_loop = run_busy_loop


class _IdleQueue(queue.Queue):
    """The engine core's input queue in the run: a blocking get of an empty
    queue is the engine LP's idle point until a request is in it."""

    def get(self, block=True, timeout=None):
        rt = clock.installed()
        # `idle` waits from its second call of a pass that made no clock call.
        while block and rt.in_run and self.empty() and not clock.idle(lambda: math.inf):
            pass
        return super().get(block, timeout)


def platform() -> str | None:
    return f"{__name__}.Platform" if runfile.spec() is not None else None


@functools.cache
def _platform() -> type:
    import torch

    from compass.cost.spec.machine import MachineSpec

    machine = MachineSpec.from_mapping(runfile.spec()["machine"])
    vendor, arch = machine.value("device.vendor"), machine.value("device.arch")
    if vendor != "amd":
        raise ValueError(
            f"the run's device is {vendor}'s; the vLLM adapter simulates vLLM's "
            "ROCm platform, an amd device"
        )
    # vLLM reads the arch once, as it imports its ROCm platform: from amdsmi,
    # else from torch, which takes a driver.
    props = mock.Mock(gcnArchName=arch)
    with mock.patch.object(torch.cuda, "get_device_properties", return_value=props):
        from vllm.platforms import rocm
    if rocm._GCN_ARCH != arch:
        raise ValueError(
            f"vLLM's ROCm platform read arch {rocm._GCN_ARCH} from this host, and "
            f"the run's device is {arch}; simulate where no driver answers"
        )
    # vLLM names a device as its own table does: "AMD_Instinct_MI308X".
    name = machine.value("device.product_name").replace(" ", "_")
    memory = int(machine.value("device.memory.capacity_bytes"))
    count = machine.value("device.count_per_node")

    class Platform(rocm.RocmPlatform):
        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return name

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return memory

        @classmethod
        def device_count(cls) -> int:
            return count

    return Platform


def __getattr__(name: str):
    # vLLM resolves `Platform` by name; it imports vLLM, so it is built on
    # first read, not at entry-point load.
    if name != "Platform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _platform()
