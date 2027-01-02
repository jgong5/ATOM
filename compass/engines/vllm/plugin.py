# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's entry points into Compass, named in ``compass/pyproject.toml``.

`general`, a ``vllm.general_plugins`` entry, installs the clock hooks; vLLM
calls it once in every process it starts. Under a run it also installs the LP
runtime of the API server (``frontend``), as ``vllm serve`` dispatches, of
each engine core (``engine``, or ``engine-dp<r>`` per DP rank), as the engine
core is constructed in the process that runs `_engine_core`, and of the DP
coordinator (``coordinator``), whose process runs `_coordinator`, each before its
loop starts, and wires each process's sockets to its channels. A TP worker's
process holds no runtime but to tell an error of its own (`tells`): its engine core
charges the step (`_charge`). The API server's startup is answered outside the run;
as it starts serving (`entry.serve_http`), each engine core
starts its run (`START_RUN`), then the server. The coordinator's run starts
once every engine core has subscribed to it. On a prefill-decode run each
server's LPs are its side's (`compass.engines.vllm.kv.side`), and every process
takes MoRI-IO's connector from `kv.standin`. In a recorded real serve, which has
no run, each engine core stamps its steps (`record.stamp`), and a NUMA binding
vLLM would drop ends the start. A run's and a recording's API server tells its
workers what it was asked (`laws.ASKED`).

`platform`, a ``vllm.platform_plugins`` entry, names `Platform`, vLLM's ROCm
platform answering the run's device from its machine spec, and reports Triton's
AMD driver active, so a simulated run needs no driver. Without a run file
(`compass.core.runfile.ENV`) or a recording both return at once and vLLM runs as it
would.
"""

import asyncio
import collections
import contextlib
import dataclasses
import functools
import json
import logging
import math
import multiprocessing
import os
import queue
import threading
from concurrent.futures import Future
from socket import setdefaulttimeout
from unittest import mock

import zmq

import compass.engines
from compass.core import hooks, runfile
from compass.core import runtime as clock
from compass.core.clock.channels import FRONTEND
from compass.core.clock.identity import LpId
from compass.engines.vllm import kv, laws, project
from compass.engines.vllm.clock_modules import CLOCK_MODULES
from compass.engines.vllm.topology import COORDINATOR, engines, lp_name, width

logger = logging.getLogger("compass")

#: The engine core's utility the API server calls as it starts serving: the
#: engine LP's run starts at the next get of its input queue.
START_RUN = "compass_start_run"
#: What the recording command tells each process of its serve, as JSON: ``out``,
#: the ``cards`` of the start, their ``platform`` and the ``image``.
RECORD = "COMPASS_VLLM_RECORD"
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
#: The ``tokenizer`` term's kinds: the API server charges the renderer's jobs'
#: encodes and decodes and the output tokens its event loop detokenizes, and each
#: engine core the hash of a prompt's blocks.
TOKENIZER_KINDS = ("encode", "decode", "decode_stream", "block_hash")


def general() -> None:
    hooks.install(CLOCK_MODULES)
    run = runfile.spec()
    if run is None:
        if RECORD in os.environ:
            _recording()
        return
    if "router_s" in run:
        kv.install()
    name = multiprocessing.current_process().name
    if multiprocessing.parent_process() is None:
        _serve(run)
    elif name.startswith("EngineCore"):
        kv.pick_laws(run)
        _engine(run, _engine_lp(run, name))


def _recording() -> None:
    from vllm.utils import numa_utils

    numa_utils._resolve_numactl_args = _whole(numa_utils._resolve_numactl_args)
    if multiprocessing.parent_process() is None:
        _serve(None)
    elif multiprocessing.current_process().name.startswith("EngineCore"):
        from vllm.v1.engine import core

        from compass.engines.vllm import record

        record.stamp(core)


def _whole(resolve):
    """vLLM's `resolve`, which drops what ``numactl`` rejects of a binding, raising
    where that binding was asked for: vLLM asks ``--membind`` for no other."""

    @functools.wraps(resolve)
    def resolved(numactl_args):
        left = resolve(numactl_args)
        if left != numactl_args and "--membind=" in numactl_args:
            raise ValueError(
                f"numactl rejects the asked NUMA binding {numactl_args!r} here, and "
                f"vLLM would start with {left or 'no binding'!r}, which the host law's "
                "key does not state; record without --numa-bind, or where numactl "
                "accepts it"
            )
        return left

    return resolved


def _engine_lp(run: dict, name: str) -> LpId:
    """The LP of the engine core process `name`: ``engine`` for vLLM's one
    ``EngineCore``, ``engine-dp<r>`` for its ``EngineCore_DP<r>``, with this
    process's side of a prefill-decode run."""
    lps = engines(run, kv.side(run))
    dp = len(lps)
    one = name == "EngineCore"
    rank = "0" if one else name.removeprefix("EngineCore_DP")
    if one == (dp == 1) and rank.isdigit() and int(rank) < dp:
        return LpId(lps[int(rank)])
    raise ValueError(
        f"engine core process {name!r} under a run file whose DP width is {dp}: "
        "the topology is the run file's, so serve at its DP width"
    )


def _serve(run: dict | None) -> None:
    """Hook ``vllm serve`` under `run`, or in a recording, which has none."""
    # Not at plugin load: vLLM runs its model inspection in a subprocess that
    # loads the plugins too, and is no API server.
    from vllm.entrypoints.cli import serve as serve_module

    cmd = serve_module.ServeSubcommand.cmd

    def serve(args):
        asked = {n: getattr(args, n) for n in ("disable_log_stats", "numa_bind")}
        os.environ[laws.ASKED] = json.dumps(asked)
        if run is None:
            return cmd(args)
        kv.serve_side(run, args)
        kv.pick_laws(run)
        with _gives_reason():
            _frontend(run)
            return cmd(args)

    def run_multi_api_server(args):
        raise ValueError(
            f"{args.api_server_count} API servers: the vLLM adapter's topology "
            "declares one, so serve with --api-server-count 1"
        )

    serve_module.ServeSubcommand.cmd = staticmethod(serve)
    if run is not None:
        serve_module.run_multi_api_server = run_multi_api_server


def _frontend(run: dict) -> None:
    from compass.pricing.step import serve_laws
    from compass.pricing.step.tokenizer import stated_term

    side = kv.side(run)
    dp = width(run, side)
    # The engine cores charge the host laws.
    term = stated_term(serve_laws.tokenizer_alone(run), TOKENIZER_KINDS, "vLLM")
    # Forked, an engine core would hold this process's runtime and plugins.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import envs

    from compass.core import loop
    from compass.core.carriers import tracestate_stamp

    loop.register(
        fast_paths=lambda: None,
        record_dir=lambda: None,
        intake_terms=lambda: serve_laws.intake_terms(run),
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
    rt = compass.engines.runtime(LpId(lp_name(FRONTEND.name, side)), run)
    from vllm.entrypoints.generate import label_reads
    from vllm.entrypoints.generate.beam_search import online
    from vllm.entrypoints.launchers import app as app_module
    from vllm.entrypoints.launchers.api_server import entry
    from vllm.renderers import base as renderers
    from vllm.renderers import hf
    from vllm.v1.engine import coordinator, core, core_client, detokenizer

    bind = core_client.get_engine_zmq_bind_addresses

    # The input ROUTER and the output PULL are each one socket every engine core shares.
    def get_engine_zmq_bind_addresses(*args, **kwargs):
        addresses = bind(*args, **kwargs)
        rt.endpoints[addresses.inputs[0]] = _ranks("request", dp)
        rt.endpoints[addresses.outputs[0]] = _ranks("output", dp)
        return addresses

    coordinator_init = coordinator.DPCoordinator.__init__

    def dp_coordinator_init(self, parallel_config, enable_wave_coordination=True, **kw):
        if enable_wave_coordination:
            raise ValueError(
                "a MoE model's DP ranks step in lockstep waves; the vLLM adapter's "
                "topology declares DP ranks that step on their own"
            )
        coordinator_init(self, parallel_config, enable_wave_coordination, **kw)
        rt.endpoints[self.stats_publish_address] = ("stats", "subscribe")

    middleware = app_module.init_entrypoints_middleware

    def stamp(scope):
        headers = scope["headers"]
        return tracestate_stamp(
            ",".join(v.decode("latin-1") for k, v in headers if k == b"tracestate")
        )

    def init_entrypoints_middleware(args, app, *rest):
        middleware(args, app, *rest)
        app.add_middleware(loop.HttpChannel, stamp=stamp)

    serving = _renderer(run, term, renderers, hf, detokenizer)
    serve = entry.serve_http

    # The server's startup asks its engine cores outside the run: the traffic
    # LP joins once the server listens, and until then holds every LP's clock
    # under its first request's hop. Each engine core, then the server, starts
    # its run as the server starts serving.
    async def serve_http(app, *args, **kwargs):
        serving(app)
        await app.state.engine_client.engine_core.call_utility_all_async(START_RUN)
        rt.start_run()
        return await serve(app, *args, **kwargs)

    core_client.get_engine_zmq_bind_addresses = get_engine_zmq_bind_addresses
    client = core_client.AsyncMPClient
    client._call_utility_async = _answered(client._call_utility_async)
    entry.serve_http = serve_http
    coordinator.DPCoordinator.__init__ = dp_coordinator_init
    coordinator.DPCoordinatorProc.run_coordinator = staticmethod(_coordinator)
    core.EngineCoreProc.run_engine_core = staticmethod(_engine_core)
    app_module.init_entrypoints_middleware = init_entrypoints_middleware
    online.BeamSearchOnlineMixin.beam_search = _no_beam_search
    label_reads.merge_async_iterators = _no_label_read
    if "step_linear" in run:
        from vllm.sampling_params import SamplingParams

        SamplingParams._verify_args = _no_logprobs(SamplingParams._verify_args)


def _answered(call):
    """vLLM's utility call `call`, raising once an engine core dies: vLLM leaves
    it unanswered. The task that reads the engine cores' output ends only then."""

    @functools.wraps(call)
    async def answered(self, method, *args, engine):
        self._ensure_output_queue_task()
        reader = self.resources.output_queue_task
        answer = asyncio.ensure_future(call(self, method, *args, engine=engine))
        await asyncio.wait({answer, reader}, return_when=asyncio.FIRST_COMPLETED)
        if not answer.done():
            answer.cancel()
            raise RuntimeError(
                f"an engine core died before it answered {method}; its own error is "
                "above"
            )
        return await answer

    return answered


def _renderer(run: dict, term: dict | None, base, hf, detokenizer):
    """Hook vLLM's renderer, `base` and `hf` its ``vllm.renderers.base`` and
    ``vllm.renderers.hf`` modules: its pool's jobs go to the loop's executor,
    which times them on the frontend LP's clock, and under the stated
    ``tokenizer`` term `term` its encodes and decodes are charged the term's
    price, as its pool and the pool's tokenizer copies run them. Each output
    token `detokenizer`, its ``vllm.v1.engine.detokenizer``, decodes on the
    event loop is charged there the term's ``decode_stream``. Returns the
    API server's call as it starts serving, given its app: it checks `term`
    against the renderer's tokenizer and sets the station's width to the
    renderer's ``renderer_num_workers``."""
    from compass.core import loop
    from compass.pricing.step.tokenizer import served

    def submit(self, fn, /, *args, **kwargs):
        executor = asyncio.get_running_loop().executor
        return executor.submit(fn.func, *fn.args, *args, **fn.keywords, **kwargs)

    price = {}
    decode = base.BaseRenderer._decode
    priced = {"decode": lambda ids, self, *a, **k: decode(self, ids, *a, **k)}

    def serving(app) -> None:
        client = app.state.engine_client
        if term is not None:
            price.update(served(run, term, client.renderer.tokenizer))
            priced["decode"] = loop.wrap_decode(priced["decode"], price.get("decode"))
        width = client.vllm_config.model_config.renderer_num_workers
        asyncio.get_running_loop().executor.width = width

    def encoded(tokens: int, text: str) -> None:
        rate = price.get("encode")
        seconds = loop._price(rate, tokens)
        if rate and "chars_per_s" in rate:
            seconds += len(text) / rate["chars_per_s"]
        loop._charge_encode(seconds, tokens)

    def tokenize_prompt(tokenize):
        @functools.wraps(tokenize)
        def charged(self, prompt, *args, **kwargs):
            tokens = tokenize(self, prompt, *args, **kwargs)
            encoded(len(tokens["prompt_token_ids"]), prompt["prompt"])
            return tokens

        return charged

    @functools.wraps(decode)
    def _decode(self, ids, *args, **kwargs):
        return priced["decode"](ids, self, *args, **kwargs)

    template = hf.safe_apply_chat_template

    @functools.wraps(template)
    def safe_apply_chat_template(*args, **kwargs):
        out = template(*args, **kwargs)
        if isinstance(out, list):  # tokenized: its ids
            encoded(len(out), template(*args, **kwargs | {"tokenize": False}))
        return out

    update = detokenizer.BaseIncrementalDetokenizer.update

    @functools.wraps(update)
    def _update(self, new_token_ids, stop_terminated):
        stop = update(self, new_token_ids, stop_terminated)
        # A stop token left out of the text is not decoded.
        left_out = stop_terminated and not self.include_stop_str_in_output
        if (tokens := len(new_token_ids) - left_out) > 0:
            loop.charge(tokens * term["decode_stream"]["fixed_s"])
        return stop

    base._SwappableExecutor.submit = submit
    if term is not None:
        # HfRenderer's override calls no super(): each class's is wrapped.
        for cls in (base.BaseRenderer, hf.BaseHfRenderer):
            cls._tokenize_prompt = tokenize_prompt(cls._tokenize_prompt)
        base.BaseRenderer._decode = _decode
        hf.safe_apply_chat_template = safe_apply_chat_template
        if "decode_stream" in term:
            detokenizer.BaseIncrementalDetokenizer.update = _update
    return serving


def _ranks(kind: str, dp: int) -> tuple[str, ...]:
    return tuple(f"{kind}#dp{r}" for r in range(dp))


def _coordinator(**kwargs) -> None:
    """The DP coordinator process's target in place of vLLM's, which it then
    runs: vLLM loads no plugin there, so this installs the clock hooks and the
    ``coordinator`` LP's runtime, and wires its front publish socket and its
    stats PULL. The socket the engine cores subscribe to stays pyzmq's: a
    dense model's coordinator only answers their subscriptions on it, before
    the run."""
    hooks.install(CLOCK_MODULES)
    run = runfile.spec()
    side = kv.side(run)
    rt = compass.engines.runtime(LpId(lp_name(COORDINATOR, side)), run)
    rt.endpoints |= {
        kwargs["front_publish_address"]: ("subscribe", "stats"),
        kwargs["back_output_address"]: _ranks("stats", width(run, side)),
    }
    from vllm.v1.engine import coordinator

    coordinator.zmq = _CoordinatorZmq(coordinator.zmq, rt)
    with _gives_reason(rt):
        coordinator.DPCoordinatorProc.run_coordinator(**kwargs)


def _engine_core(**kwargs) -> None:
    """An engine core process's target in place of vLLM's, which it then runs: vLLM
    loads the plugin in the engine core's constructor, too late to wrap an error there.
    """
    from vllm.v1.engine import core

    with _gives_reason():
        core.EngineCoreProc.run_engine_core(**kwargs)


@contextlib.contextmanager
def _gives_reason(rt: clock.LPRuntime | None = None):
    """An error out of a process's loop told to the clock, by `rt` or else the runtime
    installed, before it leaves: vLLM then stops the server, and with it this process.
    """
    try:
        yield
    except Exception as error:
        if rt := rt or clock.installed():
            rt.fail(error)
        raise


def tells(worker) -> None:
    """Have each error vLLM logs in a TP `worker`'s process, which holds no clock,
    told by a member of its engine core's LP, named by its TP rank: vLLM drops a
    step's error of any rank but the output's."""

    def tell(record) -> bool:
        if record.exc_info:
            with contextlib.suppress(Exception):  # vLLM goes on where the clock is gone
                run, parallel = runfile.spec(), worker.vllm_config.parallel_config
                lp = LpId(engines(run, kv.side(run))[parallel.data_parallel_index])
                # A bind waits for its answer, which must not keep the error from the log.
                setdefaulttimeout(10)
                rt = compass.engines.runtime(lp, run, f"TP rank {worker.rank}")
                rt.fail(record.exc_info[1])
        return True

    logger = logging.getLogger("vllm.v1.executor.multiproc_executor")
    # A filter sees no record its logger's level drops, as VLLM_LOGGING_LEVEL=CRITICAL does.
    logger.setLevel(min(logger.getEffectiveLevel(), logging.ERROR))
    logger.addFilter(tell)


class _CoordinatorZmq:
    """The coordinator module's `zmq`: the clock hooks', except `Poller`, which
    vLLM makes once every engine core has subscribed; it starts the run."""

    def __init__(self, shim, rt: clock.LPRuntime) -> None:
        self.shim, self.rt = shim, rt

    def __getattr__(self, name: str):
        return getattr(self.shim, name)

    def Poller(self) -> "_Poller":
        self.rt.start_run()
        return _Poller(self.rt)


class _Poller(clock.WrappedPoller):
    """The coordinator's poller: a poll is the clock owner's `owner_poll` over
    its channel sockets. A socket no channel carries is not polled."""

    def register(self, sock, flags: int = zmq.POLLIN) -> None:
        if isinstance(sock, clock.WrappedSocket):
            self.socks.append(sock)

    def poll(self, timeout: int | None = None) -> list[tuple]:
        ready = clock.owner_poll(self.rt, self.socks, timeout)
        if self.rt.now == math.inf:
            # The run is over, and a clock read would raise: vLLM stops
            # the coordinator with the server.
            threading.Event().wait()
        return [(s, zmq.POLLIN) for s in ready]


def _no_send_floor() -> None:
    raise ValueError(
        "the send floor holds the engine's request sends to their triggers; the "
        "vLLM adapter has no such hook, so run without it"
    )


def _no_beam_search(self, *args, **kwargs) -> None:
    raise ValueError(
        "use_beam_search: the simulated worker returns one token a row and no "
        "other to search over, so send the request without it"
    )


def _no_label_read(*args) -> None:
    raise ValueError(
        "/generative_scoring, /v1/decisions, /v1/systemone: each reads the logprobs "
        "of labels and the simulated worker returns none"
    )


def _no_logprobs(verify):
    """vLLM's check `verify` of sampling parameters, refusing output logprobs."""

    @functools.wraps(verify)
    def checked(self):
        verify(self)
        if self.num_logprobs is not None:
            raise ValueError(
                "logprobs: the run's step_linear law has no term for the GPU work of "
                "output logprobs, so send the request without them, or price the run "
                "by the step roofline"
            )

    return checked


def _engine(run: dict, lp: LpId) -> None:
    rt = compass.engines.runtime(lp, run)
    from vllm.v1.engine import core
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    from compass.core import loop

    price = ((run.get("host") or {}).get("tokenizer") or {}).get("block_hash")
    EngineCoreProc = core.EngineCoreProc
    if kv.side(run):
        core.time = _CoreTime(core.time)
    relayed = threading.Event()
    inputs = EngineCoreProc.process_input_sockets
    outputs = EngineCoreProc.process_output_sockets
    busy_loop = EngineCoreProc.run_busy_loop

    def process_input_sockets(self, input_addresses, *args):
        r = self.engine_index
        clock.name_endpoints(r, input_addresses[0], "", self.addresses.outputs[0])
        relay = clock.relay_queue(self.vllm_config.parallel_config)
        relay.__class__, relay.out = _Relay, relay.wsock.ch
        relay.inputs = self.input_queue
        if self.addresses.coordinator_output is not None:
            relay.stats = clock.channel_of(rt, f"stats#dp{r}")
            rt.endpoints[self.addresses.coordinator_output] = f"stats#dp{r}"
            rt.relays[relay.stats] = relay
        while not self.output_queue.empty():
            relay.put(self.output_queue.get_nowait())
        self.output_queue = relay
        relayed.set()
        return inputs(self, input_addresses, *args)

    def process_output_sockets(self, *args):
        relayed.wait()  # the output thread reads the relay, not the queue it replaced
        return outputs(self, *args)

    @_gives_reason(rt)
    def run_busy_loop(self):
        self.input_queue.__class__ = _IdleQueue
        if price and self.request_block_hasher:
            self.input_queue.hash_s = functools.partial(loop._price, price)
            self.aborts_queue = _AbortsQueue(self.input_queue)
        transfers = None
        if kv.side(run):
            transfers = kv.Transfers(
                rt, run, self.scheduler.connector, self.vllm_config
            )
        inline = isinstance(self.model_executor, UniProcExecutor)
        host = run["host"]["laws"] if "step_linear" in run else None
        _charge(self.model_executor, rt, transfers, inline, host)
        return busy_loop(self)

    EngineCoreProc.process_input_sockets = process_input_sockets
    EngineCoreProc.process_output_sockets = process_output_sockets
    EngineCoreProc.run_busy_loop = run_busy_loop
    setattr(EngineCoreProc, START_RUN, _start_run)


class _CoreTime:
    """The engine core module's `time` on a prefill-decode run: the clock hooks',
    except `sleep`, which idles on the engine LP's clock. An engine core with
    nothing to schedule but requests that wait on a notice sleeps between its
    looks for one, so only that wait moves the clock to the notice."""

    def __init__(self, shim) -> None:
        self.shim = shim

    def __getattr__(self, name: str):
        return getattr(self.shim, name)

    def sleep(self, seconds: float) -> None:
        clock.sleep(seconds, self.shim.sleep)


def _host_seconds(host: dict, so) -> list[float]:
    """The `laws.SEGMENTS` of the step `so` schedules, by the host laws `host`, then
    its `laws.LOOP`, 0 s where they do not state it."""
    rows = [n for _, n, _ in project.scheduled(so)]
    law = laws.seconds(host, laws.step_kind(rows), sum(rows), len(rows))
    return [law.get(s, 0.0) for s in (*laws.SEGMENTS, laws.LOOP)]


@dataclasses.dataclass(slots=True)
class _Step:
    """A step dispatched to the device, its output not yet taken."""

    now: float  # its dispatch
    host: list[float]  # its `laws.SEGMENTS`, then its `laws.LOOP`
    launch: float | None = None
    start: float | None = None  # its reads' last end, its launch where it has none
    end: float | None = None
    elapsed: float | None = None  # as vLLM's iteration log has it, reads included
    output: Future | None = None


def _charge(
    executor,
    rt: clock.LPRuntime,
    transfers: kv.Transfers | None = None,
    inline: bool = False,
    host: dict | None = None,
) -> None:
    """Charge each step `executor` runs on `rt`, the engine LP's clock, at the
    price its output carries (`runner.Priced`) and the host time the run file's
    host laws `host` give it, none without them.

    A step is dispatched with its batch, launched once the host has launched the
    one before (`laws.launch`), and runs after that one on the device; its output
    is ready when the clock reaches its end (`laws.charge`), and handed over
    `W_post` and `W_loop` after the engine core takes it. An `inline` executor, which
    runs its worker in the engine core, holds the engine core until the step is
    launched, so it takes the output of the step before no sooner.

    With `transfers`, a prefill-decode run's, a step also starts after the KV
    reads its connector metadata names. They start at its launch, or, where
    the metadata orders them after the compute stream, at the end of the step
    before, or when the engine core takes that step's output, if later. The worker
    waits for them before it launches the step and before it takes the next one,
    whose reads start no earlier than theirs end. A step's output carries the KV
    sends that ended by its end; one with no tokens to run, by its dispatch.
    """
    steps: collections.deque[_Step] = collections.deque()
    # Each step whose reads have not started, its metadata, and the step they wait for.
    waiting: collections.deque[tuple[_Step, object, _Step]] = collections.deque()
    finish = launched = -math.inf  # of the last step settled, and of the last started
    execute, sample = executor.execute_model, executor.sample_tokens

    def start(step: _Step, reads, after: float) -> None:
        nonlocal launched
        E, W_launch, *_ = step.host
        step.launch = step.start = laws.launch(step.now, E, launched)
        if transfers is not None:
            step.start = transfers.read(reads, max(step.start, after))
        launched = step.start + W_launch

    def settle(step: _Step, seconds: float) -> float:
        nonlocal finish
        if step.end is None:
            _, step.end = laws.charge(step.start, step.host[1], seconds, finish)
            step.elapsed = step.end - max(step.launch, finish)
            finish = step.end
        return step.end

    def ready(output):
        seconds = getattr(output, "seconds", None)
        if seconds is None:
            return output
        step = steps.popleft()
        end = settle(step, seconds)
        logger.info(
            "compass step batch: %s",
            json.dumps({"requests": output.batch, "elapsed_s": step.elapsed}),
        )
        if end > rt.now:
            rt.advance_to(end)
        if transfers is not None:
            while waiting and waiting[0][2].end is not None:
                behind, reads, _ = waiting.popleft()
                start(behind, reads, rt.now)
            output = kv.reported(output, transfers.sent())
        # `W_loop` also holds the loop from the hand-over to the next schedule, by which
        # charging it here hands the output over late.
        if after := sum(step.host[2:]):
            rt.advance_to(rt.now + after)
        return output

    def whole(out, then):
        return _Whole(out, then) if isinstance(out, Future) else then(out)

    def execute_model(scheduler_output, non_block=False):
        tokens = scheduler_output.total_num_scheduled_tokens
        priced = host is not None and tokens
        step = _Step(
            rt.now, _host_seconds(host, scheduler_output) if priced else [0.0] * 4
        )
        reads, ordered, after, sent = None, False, -math.inf, []
        if transfers is not None:
            reads = scheduler_output.kv_connector_metadata
            ordered = steps and reads.order_reads_after_compute_stream
        if inline and ordered:
            for before in steps:
                after = settle(before, before.output.result().seconds)
        if not inline and (ordered or waiting):
            waiting.append((step, reads, steps[-1] if ordered else waiting[-1][2]))
        else:
            start(step, reads, after)
        if inline and launched > rt.now:
            rt.advance_to(launched)
        if transfers is not None and not tokens and not steps:
            sent = transfers.sent()
        if tokens:
            steps.append(step)
        out = execute(scheduler_output, non_block)
        return whole(out, lambda out: kv.reported(out, sent) if sent else out)

    def sample_tokens(grammar_output, non_block=False):
        out = sample(grammar_output, non_block)
        if steps and isinstance(out, Future):
            steps[-1].output = out
        return whole(out, ready)

    executor.execute_model, executor.sample_tokens = execute_model, sample_tokens


class _Whole(Future):
    """`future`'s result passed through `then`, taken when it is asked for.

    It has no ``poll``, so the engine core waits on a step whole: the output
    is ready at the step's end on the LP clock, and inputs that arrive during
    the step are handled before the next schedule, as at TP1.
    """

    def __init__(self, future: Future, then) -> None:
        super().__init__()
        self.future, self.then = future, then

    def result(self, timeout=None):
        if not self.done():
            self.set_result(self.then(self.future.result()))
        return super().result(timeout)


class _Relay(clock.RelayQueue):
    """An engine core's relay queue. The reply its input thread gives a request
    it refuses in the run is an `LPRuntime.offer`, and leaves once that thread has
    hashed the prompts before it in `inputs`. Under a DP coordinator its request
    counts, the items it puts for client -1, go on its ``stats#dp<r>`` channel,
    through its socket to the coordinator, and all else on its output channel."""

    def put(self, item, after: float = -math.inf) -> None:
        rt = self.rt
        if rt.in_run and threading.current_thread() is not rt.owner:
            return rt.offer(functools.partial(self.put, item, self.inputs.hashed))
        ch = self.stats if isinstance(item, tuple) and item[0] == -1 else self.out
        stamp = (None, None)
        if rt.in_run:
            stamp = rt.stamp_send(ch, max(rt.now, after) + rt.table.lookahead(ch))
        self.q.put((ch, stamp, item))

    put_nowait = put


def _start_run(self) -> None:
    # Answered outside the run: a reply stamped in it would reach a server
    # outside its own.
    self.input_queue.starting = True


class _Hashed(tuple):
    """An added request in the input queue, its prompt's blocks hashed at `at`."""


class _IdleQueue(queue.Queue):
    """The engine core's input queue: once the API server has called
    `START_RUN`, its next get starts the engine LP's run, in which a blocking
    get of an empty queue is the engine LP's idle point until a request is in
    it. The input thread hashes a prompt's blocks, one prompt after another and
    beside the steps, before it puts the request: the queue is empty until then."""

    starting = False
    hash_s = None  # the seconds to hash a prompt of so many tokens, where charged
    hashed = -math.inf  # when the input thread has hashed the last prompt

    def put(self, item, block=True, timeout=None):
        rt = clock.installed()
        if self.hash_s and rt.in_run and item[0].name == "ADD":
            tokens = item[1][0].num_prompt_tokens
            self.hashed = max(self.hashed, rt.now) + self.hash_s(tokens)
            item = _Hashed(item)
            item.at = self.hashed
        super().put(item, block, timeout)

    def _due(self) -> float:
        now = clock.installed().now
        return getattr(self.queue[0], "at", now) if self.queue else math.inf

    def empty(self) -> bool:
        return super().empty() or self._due() > clock.installed().now

    def get(self, block=True, timeout=None):
        rt = clock.installed()
        if self.starting and not rt.in_run:
            self.starting = False
            rt.start_run()
        # `idle` waits from its second call of a pass that made no clock call.
        while block and rt.in_run and self.empty() and not clock.idle(self._due):
            pass
        return super().get(block, timeout)


class _AbortsQueue(queue.Queue):
    """The aborts an engine core's running step takes. Its input thread puts one
    here only once it has hashed the prompts before it in `inputs`; until then it is
    `held`, apart from the queue, which vLLM's idle loop clears."""

    def __init__(self, inputs: _IdleQueue) -> None:
        super().__init__()
        self.inputs, self.held = inputs, collections.deque()

    def put(self, item, block=True, timeout=None):
        self.held.append((self.inputs.hashed, item))

    def empty(self) -> bool:
        while self.held and self.held[0][0] <= clock.installed().now:
            super().put(self.held.popleft()[1])
        return super().empty()


def platform() -> str | None:
    return f"{__name__}.Platform" if runfile.spec() is not None else None


def _triton_amd_active() -> None:
    """Reports Triton's AMD driver active, as it is on the run's device. vLLM reads
    it once, at import: with none active it puts a placeholder for Triton, which an
    attention backend it lists cannot import over."""
    from triton.backends import backends

    backends["amd"].driver.is_active = staticmethod(lambda: True)


@functools.cache
def _platform() -> type:
    _triton_amd_active()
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
        from vllm.platforms import interface, rocm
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

        @classmethod
        def get_device_communicator_cls(cls) -> str:
            # vLLM's base communicator, on the TP group's CPU group: no device.
            return interface.Platform.get_device_communicator_cls()

        @classmethod
        def set_device(cls, device) -> None:
            pass  # a TP worker's output thread sets its device, and it has none

    return Platform


def __getattr__(name: str):
    # vLLM resolves `Platform` by name; it imports vLLM, so it is built on
    # first read, not at entry-point load.
    if name != "Platform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _platform()
