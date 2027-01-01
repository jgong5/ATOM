# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's entry points into Compass, named in ``compass/pyproject.toml``.

`general`, a ``sglang.srt.plugins`` entry, installs the clock hooks; SGLang
calls it in every process it starts. Under a run it also registers, with
SGLang's hook registry, the LP runtime each process installs as its manager is
constructed: the tokenizer manager's (``frontend``), the detokenizer's, the
data-parallel controller's, and each data-parallel rank's scheduler's, each
wiring its sockets to its channels. A rank's schedulers past TP rank 0 open no
socket and step on the input rank 0 broadcasts each pass, so they join its LP
and hold no clock; one that fails connects to say so. The schedulers build the
simulated worker (`runner.Worker`); the scheduler and the controller idle on
their LP's clock. Under a load-aware dispatch method the ranks' loads
reach the controller over SGLang's ZMQ transport, on channels, in
place of its shared memory; a prefill server, whose controller reads
no loads, keeps the shared memory. A server of a prefill-decode run
takes the LPs of its side from ``--disaggregation-mode``, and
its transfer backend's classes are `kv`'s: each scheduler takes the KV messages
the clock released after each intake, and idles no later than its next write's
end or request's timeout. `check_server` refuses the settings a run does not
simulate, in SGLang's main process before it starts another. `platform`, a
``sglang.srt.platforms`` entry, names `Platform`, an out-of-tree SGLang platform
answering the run's device from its machine spec, so a simulated run needs no
driver; the server's arguments resolve as on that GPU. An error in `general`, or
a registered hook SGLang does not apply, stops the process it happens in.
Without a run file (`compass.core.runfile.ENV`) both return at once and SGLang
runs as it would.
"""

import contextlib
import functools
import inspect
import logging
import math
import os
import threading
import traceback
from socket import setdefaulttimeout
from unittest import mock

import compass.engines
from compass.core import hooks, runfile, time_shim
from compass.core import runtime as clock
from compass.core.clock.identity import LpId
from compass.engines.sglang import topology
from compass.engines.sglang.clock_modules import CLOCK_MODULES
from compass.engines.sglang.topology import CONTROLLER, DETOKENIZER, ROUTER_S

MANAGERS = "sglang.srt.managers."
OPENAI = "sglang.srt.entrypoints.openai."
#: The seconds an ``http_intake`` term states, as `loop.IntakeTerms` orders them.
INTAKE_SECONDS = ("fixed_s", "per_byte_s", "idle_s")
#: The jobs a chat or completion request hands the API server's pool: its
#: conversion to SGLang's request, the chat template rendered.
REQUEST_JOBS = frozenset(
    {
        OPENAI + "serving_chat.OpenAIServingChat._convert_to_internal_request",
        OPENAI
        + "serving_completions.OpenAIServingCompletion._convert_to_internal_request",
    }
)
#: The ``tokenizer`` term's kinds a run charges: the prompt encodes and the
#: decodes of the API server, the detokenizer's decodes of the output, and the
#: scheduler's of a request's last ids, which it checks for a stop string.
TOKENIZER_KINDS = ("encode", "encode_batch", "decode", "decode_batch")
#: The values of ``TOKENIZERS_PARALLELISM`` the tokenizers library reads as off,
#: in any case.
PARALLELISM_OFF = frozenset({"", "off", "false", "f", "no", "n", "0"})
#: The tokenizer manager's wait for a shutdown signal, which wakes every 5 s:
#: a timer that does not keep the run alive.
DAEMON_TIMERS = frozenset({"TokenizerManager.sigterm_watchdog"})

#: What `compass.engines.sglang.measure` tells each rank of the start it makes, as
#: `compass.cost.measure.run` says.
MEASURE_ENV = "COMPASS_SGLANG_MEASURE"
#: What `compass.engines.sglang.record` tells the scheduler of the serve it records.
RECORD_ENV = "COMPASS_SGLANG_RECORD"
LOADS = MANAGERS + "load_snapshot."
CONTROLLER_INIT = (
    "sglang.srt.managers.data_parallel_controller.DataParallelController.__init__"
)
#: ``--disaggregation-mode`` to the suffix of a prefill-decode run's LPs.
SIDES = {"prefill": "P", "decode": "D"}


def general() -> None:
    # SGLang's `load_plugins` logs an `Exception` and serves on without the hooks
    # not yet registered; a `SystemExit` passes it. Without a run nothing here raises.
    try:
        _install()
    except Exception:  # noqa: BLE001 - any error here ends the run, named
        raise SystemExit(
            f"compass: the SGLang plugin failed\n{traceback.format_exc()}"
        ) from None


def _install() -> None:
    hooks.install(CLOCK_MODULES)
    run = runfile.spec()
    if run is None:
        if MEASURE_ENV in os.environ:
            _measure()
        if RECORD_ENV in os.environ:
            _record()
        return
    from sglang.srt.environ import envs
    from sglang.srt.managers import io_struct
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # A pickled frame goes out on pyzmq's own socket, past its channel's stamp:
    # a run's sockets carry SGLang's msgpack frames, whatever the environment.
    io_struct._USE_PICKLE_IPC = False
    # A probe has no send time to give the scheduler, so `/health` sends it nothing.
    envs.SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION.set(False)

    targets = set()

    def register(hook_type, target, hook) -> None:
        targets.add(target)
        HookRegistry.register(target, hook, hook_type=hook_type)

    HookRegistry.apply_hooks = _apply_hooks(HookRegistry, targets)
    around = functools.partial(register, HookType.AROUND)
    replace = functools.partial(register, HookType.REPLACE)
    around("sglang.srt.arg_groups.pipeline.run_resolution_pipeline", _resolve)
    # SGLang asks torch, which on a host with no card answers no.
    for gfx in ("gfx95", "gfx1250"):
        replace(
            f"sglang.srt.utils.device.is_{gfx}_supported",
            functools.cache(lambda gfx=gfx: gfx in _machine().value("device.arch")),
        )
    # A host with no card has no capability, which SGLang compares with a scheme's.
    replace(
        "sglang.srt.utils.device.get_device_capability",
        lambda device_id=0: _machine().value("device.capability"),
    )
    around(
        "sglang.srt.configs.model_config.ModelConfig._verify_quantization",
        _verify_quantization,
    )
    around(
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors"
        ".CompressedTensorsConfig._check_scheme_supported",
        _check_scheme,
    )
    around("sglang.srt.layers.rotary_embedding.factory.get_rope_wrapper", _rope)
    around("sglang.srt.runtime_context.publish", _publish(run))
    replace(MANAGERS + "io_struct.sock_recv", _sock_recv)
    # The server's own GC freeze after warmup is no request of the run's traffic:
    # its send to the scheduler has no trigger to take its time from.
    replace(
        "sglang.srt.entrypoints.http_server._freeze_gc_after_server_warmup",
        lambda server_args: None,
    )
    around("sglang.srt.entrypoints.http_server._setup_and_run_http_server", _serve)
    # SGLang binds threads only where the device is "cpu": the GPU serve a run
    # models binds none, and only `Platform.device_type` makes this one bind.
    replace(
        "sglang.srt.distributed.bootstrap._bind_threads_if_cpu",
        lambda *, device: None,
    )
    around(MANAGERS + "scheduler.Scheduler.run_event_loop", _gives_reason)
    around(
        MANAGERS + "detokenizer_manager.DetokenizerManager.event_loop", _gives_reason
    )
    around(
        MANAGERS + "scheduler.Scheduler.__init__",
        _lp(run, _scheduler, functools.partial(_scheduler_wired, run)),
    )
    replace(
        MANAGERS + "scheduler.Scheduler.init_tp_model_worker", _init_tp_model_worker
    )
    # The idle pass waits on the LP's clock, not in --sleep-on-idle's poll.
    replace(MANAGERS + "scheduler.Scheduler.maybe_sleep_on_idle", lambda self: None)
    around(MANAGERS + "prefill_delayer._State.__init__", _delay_start)
    replace(
        "sglang.srt.beam_search.coordinator.BeamCoordinator.validate_and_init",
        _no_beam_search,
    )
    around(OPENAI + "serving_base.OpenAIServingBase.handle_request", _handle_request)
    # A router or a user reads `/server_info` with no stamp, so a request to the
    # scheduler can have no time: the answer takes none.
    replace(
        MANAGERS + "tokenizer_control_mixin.TokenizerControlMixin.get_internal_state",
        _no_internal_state,
    )
    for route in ("start_profile", "stop_profile"):
        replace(
            MANAGERS + "tokenizer_control_mixin.TokenizerControlMixin." + route,
            _refuse(f"/{route}: a simulated run has no device to profile"),
        )
    replace(
        OPENAI
        + "serving_transcription.OpenAIServingTranscription.create_transcription",
        _refuse(
            "/v1/audio/transcriptions: a simulated run prices no audio, so send a "
            "chat or completion request"
        ),
    )
    around(MANAGERS + "tokenizer_manager.TokenizerManager.pause_generation", _pause)
    if ROUTER_S in run:
        around("sglang.srt.disaggregation.utils.get_kv_class", _kv_class)
        around(MANAGERS + "scheduler.Scheduler.ingest_requests", _ingest)
        around(MANAGERS + "scheduler.Scheduler.on_idle", _on_idle_pd)
    else:
        around(MANAGERS + "scheduler.Scheduler.on_idle", _on_idle)
    around(
        MANAGERS + "detokenizer_manager.DetokenizerManager.__init__",
        _lp(run, _detokenizer, functools.partial(_detokenizer_wired, run)),
    )
    around(CONTROLLER_INIT, _lp(run, _controller, _controller_wired))
    replace(
        MANAGERS + "data_parallel_controller.DataParallelController.event_loop",
        _controller_loop,
    )
    if topology.load_aware(run):
        replace(LOADS + "ZmqLoadSnapshotWriter.__init__", _load_writer)
        replace(LOADS + "ZmqShmLoadSnapshotReader.__init__", _load_reader)
        replace(LOADS + "ZmqShmLoadSnapshotReader._poll", _poll_loads)
        around(MANAGERS + "scheduler.Scheduler.publish_load_snapshot", _publish_load)
    around(MANAGERS + "tokenizer_manager.TokenizerManager.__init__", _frontend(run))


def _measure() -> None:
    """A measuring start's one hook: each rank writes its memory readings as it
    sizes its KV pool."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from compass.engines.sglang.measure import record

    target = "sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool"
    HookRegistry.apply_hooks = _apply_hooks(HookRegistry, {target})
    HookRegistry.register(target, record, hook_type=HookType.AROUND)


def _record() -> None:
    """A recorded serve's hooks, around the scheduler's passes and its forward, and
    around the API server's intake of a request."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from compass.engines.sglang.record import Intake, Recorder

    around = Recorder().hooks() | Intake().hooks()
    HookRegistry.apply_hooks = _apply_hooks(HookRegistry, {*around})
    for target, hook in around.items():
        HookRegistry.register(target, hook, hook_type=HookType.AROUND)


def _apply_hooks(registry, targets: set[str]):
    """SGLang's `apply_hooks`, which only logs a target it cannot resolve, then
    the refusal of each of `targets` it did not patch."""
    orig = registry.apply_hooks

    def apply_hooks() -> None:
        orig()
        if dropped := sorted(targets - registry._patched):
            raise SystemExit(
                "SGLang did not apply the run's hooks to " + ", ".join(dropped)
            )

    return apply_hooks


def _side(run: dict) -> str:
    """The suffix of this server's LPs: its side of a prefill-decode run, else
    none."""
    if ROUTER_S not in run:
        return ""
    from sglang.srt.runtime_context import get_disagg

    return SIDES[get_disagg().disaggregation_mode]


def _resolve(orig, server_args) -> None:
    """SGLang's arguments, resolved as on the GPU a run models: for the device
    "cpu" it picks a CPU server's attention backend and graph sizes, and from
    them another `mem_fraction_static`. The tensors then stay on the host."""
    from sglang.srt.arg_groups import model_override_base
    from sglang.srt.arg_groups.model_overrides import gemma4
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.configs import model_config
    from sglang.srt.platforms.rocm import RocmSRTPlatform
    from sglang.srt.runtime_context import override_platform

    # An out-of-tree platform answers one backend for every model.
    model_override_base.current_platform = RocmSRTPlatform()
    gemma4.current_platform = RocmSRTPlatform()
    # It imports `is_hip`, which asks torch, by name: no platform reaches it.
    model_config.is_hip = lambda: True
    declare_resolution(server_args, "compass", device="cuda")
    with override_platform(is_hip=True):
        orig(server_args)
    declare_resolution(server_args, "compass", device="cpu")


def _verify_quantization(orig, config) -> None:
    """SGLang's check of a model's quantization, with what the quantization
    modules asked of the card as they loaded, before this plugin, answered by the
    run's machine: whether `mxfp4` is a method, what `mxfp4` and `mxfp8` run
    on, and whether AITER multiplies fp8 weights. Every process that loads a model
    makes the check before the load."""
    from sglang.srt.layers import quantization
    from sglang.srt.layers.quantization import fp8, fp8_utils, mxfp4
    from sglang.srt.utils.device import is_gfx95_supported, is_gfx1250_supported

    gfx95 = is_gfx95_supported()
    mxfp4._is_hip = fp8._is_hip = True
    fp8._is_gfx95_supported = gfx95
    fp8._mxfp8_to_block_fp8_required = not gfx95 or fp8.get_bool_env_var(
        "SGLANG_FORCE_MXFP8_BLOCK_CONVERT"
    )
    aiter = fp8.get_bool_env_var("SGLANG_USE_AITER")
    fp8_utils._use_aiter = aiter and not is_gfx1250_supported()
    if gfx95:
        quantization.QUANTIZATION_METHODS["mxfp4"] = mxfp4.Mxfp4Config
    orig(config)


def _check_scheme(orig, config, *args, **kwargs) -> bool:
    """SGLang's check of a compressed-tensors scheme, which asks torch itself for the
    card's capability, answered by the run's machine."""
    capability = _machine().value("device.capability")
    with mock.patch("torch.cuda.get_device_capability", lambda: capability):
        return orig(config, *args, **kwargs)


def _rope(orig, *args, device=None, **kwargs):
    """The rotary embedding SGLang builds on the run's GPU, where `device` names the
    host's CPU: aiter's, or on a gfx1250, which cannot run that, SGLang's own."""
    import torch
    from aiter.rotary_embedding import get_rope
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.utils.device import is_gfx1250_supported

    if is_gfx1250_supported():
        return orig(*args, **kwargs)
    # aiter makes the table of a `rope_scaling` on the card by name.
    arange = torch.arange
    with mock.patch("torch.arange", lambda *a, device=None, **k: arange(*a, **k)):
        rope = get_rope(*args, **kwargs)
    # The walk reads the option off this, which SGLang's own class holds.
    rope._force_native = get_exec().deterministic.rl_on_policy_target is not None
    return rope


def _publish(run: dict):
    """SGLang's `publish`, which each process calls once its settings are
    resolved. The main process, whose role is ``tokenizer``, calls it before it
    starts any other, so `check_server` refuses there, and there a load-aware
    run picks the server's load transport, which the others inherit: by side, as
    a prefill server's ZMQ loads would go to a socket on no channel."""

    def publish(orig, *args, role: str, **kwargs):
        context = orig(*args, role=role, **kwargs)
        if role == "tokenizer":
            check_server(run, args[0])
            if topology.load_aware(run):
                from sglang.srt.environ import envs

                on_channels = topology.load_aware(run, _side(run))
                envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.set(on_channels)
        return context

    return publish


def check_server(run: dict, server_args) -> None:
    """Refuse, by its name, a setting of this server, whose arguments are
    `server_args`, or of the run file that the adapter does not simulate.

    Every such refusal that needs no model is here: later, the first LP to
    connect fails on the clock with an error that names no setting.
    """
    from sglang.srt.arg_groups.model_override_base import use_mla_backend
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import (
        attention_backends,
        get_disagg,
        get_exec,
        get_lora,
        get_memory,
        get_parallel,
        get_schedule,
        get_serving,
        get_spec,
    )

    import compass.pricing  # noqa: F401  (registers the backends priced_key reads)
    from compass.core import loop
    from compass.engines import refuse_environment
    from compass.engines.sglang.memory import environment, rank_readings
    from compass.pricing.step.tokenizer import stated_term

    p, mode = get_parallel(), get_disagg().disaggregation_mode
    if (mode in SIDES) != (ROUTER_S in run):
        raise ValueError(
            f"--disaggregation-mode {mode}: the run file states "
            + (
                f"{ROUTER_S}, so each server is its prefill or its decode"
                if ROUTER_S in run
                else f"no {ROUTER_S}, and a prefill-decode run's file states its "
                "router's hops"
            )
        )
    drafter = get_spec().speculative_algorithm
    tokenizers = get_serving().tokenizer_worker_num
    detokenizers = get_serving().detokenizer_worker_num
    receives = get_schedule().scheduler_recv_interval
    polls = get_disagg().disaggregation_decode_polling_interval
    # 1 lays dense layers out by rows; the TP size pads each batch to a multiple of it.
    dense = p.moe_dense_tp_size
    # The last two count passes, and an idle scheduler makes none until an event.
    for flag, value, on in (
        ("--nnodes", p.nnodes, p.nnodes != 1),
        ("--pp-size", p.pp_size, p.pp_size != 1),
        ("--dcp-size", p.dcp_size, p.dcp_size != 1),
        ("--attn-cp-size", p.attn_cp_size, p.attn_cp_size != 1),
        ("--moe-dense-tp-size", dense, p.tp_size > 1 and dense is not None),
        ("--enable-layernorm-sp", p.enable_layernorm_sp, p.enable_layernorm_sp),
        ("--attn-dp-size", p.attn_dp_size, p.attn_dp_enabled),
        ("--speculative-algorithm", drafter, drafter is not None),
        ("--tokenizer-worker-num", tokenizers, tokenizers != 1),
        ("--detokenizer-worker-num", detokenizers, detokenizers != 1),
        ("--scheduler-recv-interval", receives, receives > 1),
        ("--disaggregation-decode-polling-interval", polls, polls != 1),
    ):
        if on:
            raise ValueError(
                f"{flag} {value}: the SGLang adapter simulates TP and DP on one node "
                "over one pipeline stage, with no attention DP, context or sequence "
                "parallelism, no TP size of its own for dense layers and no drafter, a "
                "scheduler that receives and polls on every pass, and one tokenizer and "
                "one detokenizer process"
            )
    refuse_environment("SGLang", environment(envs))
    if envs.SGLANG_RUST_SERVER.get():
        raise ValueError(
            "SGLANG_RUST_SERVER is on: its server takes requests inside the "
            "schedulers, past the tokenizer and the sockets a run simulates: "
            "start SGLang with it unset"
        )
    if (port := get_serving().grpc_port) is not None:
        raise ValueError(
            f"--grpc-port {port}: its server hands requests to the tokenizer past the "
            "HTTP server a run simulates: start SGLang without it"
        )
    graph = get_exec().graph.cuda_graph_config.prefill.backend
    # A decode server runs no prefill.
    if graph != "disabled" and mode != "decode":
        raise ValueError(
            f"--cuda-graph-backend-prefill {graph}: SGLang pads a prefill to the size of "
            "a graph it captured, and a run prices the prefill's own tokens: start "
            "SGLang with it disabled"
        )
    if get_exec().overlap.enable_two_batch_overlap:
        raise ValueError(
            "--enable-two-batch-overlap: SGLang runs a batch it can split as two "
            "overlapping halves, which the SGLang runner does not price"
        )
    if get_lora().enable_lora:
        raise ValueError("--enable-lora: the SGLang runner prices no LoRA adapter")
    memory, disagg = get_memory(), get_disagg()
    backup = disagg.disaggregation_decode_retraction_backup
    offload = disagg.disaggregation_decode_enable_offload_kvcache
    linker = memory.enable_unified_cache_external_linker
    for flag, on in (
        ("--enable-hierarchical-cache", memory.enable_hierarchical_cache),
        ("--enable-lmcache", memory.enable_lmcache),
        ("--enable-flexkv", memory.enable_flexkv),
        ("--enable-hisparse", memory.enable_hisparse),
        ("--enable-unified-cache-external-linker", linker),
        ("--disaggregation-decode-enable-offload-kvcache", offload),
        ("--disaggregation-decode-retraction-backup", backup == "host_pool"),
    ):
        if on:
            raise ValueError(
                f"{flag}: SGLang keeps KV in a cache off the device, and a simulated "
                "worker holds no KV to copy there and prices no such copy: start "
                "SGLang without it"
            )
    if "fa3" in attention_backends():
        raise ValueError(
            "attention backend fa3: SGLang's ROCm image lacks its package, sgl_fa3, so "
            "a real server fails to start on it; --enable-deterministic-inference "
            "picks it where none is named: add --attention-backend triton"
        )
    if p.tp_size > 1 and get_exec().comm.enable_symm_mem:
        raise ValueError(
            "--enable-symm-mem: SGLang's ROCm image lacks the library its allocator "
            "links to, libnccl, so a real server fails to start on it above one TP "
            "rank: start SGLang without it"
        )
    prefill, decode = attention_backends()
    # A P/D decode server prefills nothing, and a prefill one decodes nothing.
    runs = {"prefill": [prefill], "decode": [decode]}.get(mode, [prefill, decode])
    gfx1250 = "gfx1250" in _machine().value("device.arch")
    if gfx1250 and "aiter" in runs and not use_mla_backend(server_args):
        raise ValueError(
            "attention backend aiter: neither its prefill nor its decode has a kernel "
            "on a gfx1250 but for an MLA model; set --attention-backend triton, with "
            "aiter in neither --prefill-attention-backend nor --decode-attention-backend"
        )
    side = _side(run)
    dp = topology.dp_width(run, side)
    if p.dp_size != dp:
        key = topology.DP_WIDTHS[side] if side else "data_parallel_size"
        raise ValueError(
            f"--dp-size {p.dp_size}: the run file's {key} is {dp}, and the "
            "topology is the run file's"
        )
    if dp > 1:
        topology.check_dispatch(run, p.load_balance_method, side)
    if not get_serving().skip_server_warmup:
        raise ValueError(
            "the server's warmup request is no request of the run's traffic, "
            "so its send has no trigger to take its time from: start SGLang "
            "with --skip-server-warmup"
        )
    _check_intake(run)
    if stated_term(_tokenizer_alone(run), TOKENIZER_KINDS, "SGLang") is not None:
        _check_tokenizer(run, get_serving())
    if loop.send_floor_on():
        _no_send_floor()
    if run.get("on_refusal", "mark") != "abort":
        raise ValueError(
            "the run file marks refused steps; the SGLang runner writes no run "
            "summary to mark them in, so it runs only with on_refusal abort"
        )
    _check_laws(run, server_args)
    for r in range(dp * p.tp_size):
        rank_readings(run, server_args, dp_rank=r // p.tp_size, tp_rank=r % p.tp_size)
    if side:
        from compass.engines.sglang import kv

        kv.check(run)


def _check_laws(run: dict, server_args) -> None:
    """Refuse the run file's step law and host law, if it states either, where they were
    not fitted on the engine `server_args` describe, on one node. The host
    CPU is the laws' own: they predict the host they timed, from any."""
    from sglang.srt.runtime_context import get_disagg, get_parallel

    from compass.cost.artifacts import Kind, keyed_platform, machine_platform
    from compass.engines.sglang import laws
    from compass.pricing.step import serve_laws

    host, p = run.get("host") or {}, get_parallel()
    mode = get_disagg().disaggregation_mode
    wide = mode in SIDES or p.tp_size > 1 or p.dp_size > 1
    if wide and (serve_laws.STEP_LAW in run or host.get("laws")):
        width = f"TP {p.tp_size}, DP {p.dp_size}"
        where = f"a {mode} server" if mode in SIDES else width
        raise ValueError(
            "the run file prices its steps by fitted laws, which are of one card's "
            f"serve, and this is {where}: the SGLang runner prices them by the step "
            "roofline alone"
        )
    if not serve_laws.priced_by_laws(run, "SGLang runner", "sglang_image"):
        return
    from sglang.srt.arg_groups.overrides import resolved_view
    from sglang.srt.environ import envs

    step, platform = run["step_linear"], machine_platform(_machine())
    stated = server_args, resolved_view(server_args), envs, run["sglang_image"]
    for name, kind, key, theirs in (
        ("step_linear.sglang_key", Kind.STEP_LINEAR_LAW, laws.key, step),
        ("host.key", Kind.HOST_LAWS, laws.host_key, host),
    ):
        theirs = theirs.get(name.rpartition(".")[2]) or {}
        ours = key(*stated) | keyed_platform(kind, platform)
        if "host_cpu" in ours:
            ours["host_cpu"] = theirs.get("host_cpu")
        serve_laws.refuse_key(name, theirs, ours)
    serve_laws.refuse_unfitted(step.get("node") or {}, host, laws.KINDS, ("idle",))


def _tokenizer_alone(run: dict) -> dict:
    """`run` less what its ``host`` entry states beside the ``tokenizer`` term."""
    from compass.pricing.step.serve_laws import without_laws

    host = run.get("host")
    if isinstance(host, dict):
        host = {k: v for k, v in host.items() if k != "http_intake"}
        run = run | {"host": host}
    return without_laws(run)


def _check_intake(run: dict) -> None:
    """Refuse an ``http_intake`` term stated otherwise than `fit` writes it."""
    from compass.pricing.step.ingress import _number

    host = run.get("host")
    if not isinstance(host, dict) or "http_intake" not in host:
        return
    term = host["http_intake"]
    if not (
        isinstance(term, dict)
        and term.keys() == {*INTAKE_SECONDS, "bytes"}
        and all(_number(term[k]) for k in INTAKE_SECONDS)
        and isinstance(term["bytes"], list)
        and len(term["bytes"]) == 2
        and all(map(_number, term["bytes"]))
        and term["bytes"][0] <= term["bytes"][1]
    ):
        raise ValueError(
            f"the run file's host http_intake is {term!r}: state exactly "
            f"{', '.join(INTAKE_SECONDS)}, each a finite number of at least 0, and "
            "bytes, the [lo, hi] of the bodies it was fitted on"
        )


def _intake_terms(run: dict):
    """What `loop.HttpChannel` charges: the ``http_intake`` term, if stated."""
    from compass.core import loop

    terms = dict.fromkeys(loop.IntakeTerms._fields)
    terms |= {"extrapolated": _outside_hull, "knot": False}
    if term := (run.get("host") or {}).get("http_intake"):
        fixed, per_byte, idle = (term[k] for k in INTAKE_SECONDS)
        terms |= {
            "intake": (fixed, per_byte, idle),
            "hull": tuple(term["bytes"]),
            "intake_bytes": lambda nbytes: per_byte * nbytes,
        }
    return loop.IntakeTerms(**terms)


def _outside_hull(lp, nbytes, hull, at, seconds) -> None:
    logging.getLogger(__name__).warning(
        "%s takes in a request body of %d B, outside the %d to %d B the run file's "
        "host http_intake was fitted on, for %.6f s",
        *(lp, nbytes, *hull, seconds),
    )


def _tokenizer_term(run: dict) -> dict | None:
    """The run file's ``tokenizer`` term, which `check_server` has checked."""
    return (run.get("host") or {}).get("tokenizer")


def _check_tokenizer(run: dict, serving) -> None:
    """Refuse a stated ``tokenizer`` term, or a setting of `serving`, under
    which a run would not charge the server's tokenizer by the term."""
    if (backend := _tokenizer_term(run).get("backend")) != "fast":
        raise ValueError(
            f"the run file's host tokenizer.backend is {backend!r}: the SGLang "
            "adapter charges the calls of a fast tokenizer alone"
        )
    for on, setting, why in (
        (
            serving.skip_tokenizer_init,
            "--skip-tokenizer-init",
            "the server loads no tokenizer to charge",
        ),
        (
            serving.enable_dynamic_batch_tokenizer,
            "--enable-dynamic-batch-tokenizer",
            "it encodes on a thread of its own, which holds no LP's clock",
        ),
        (
            serving.tokenizer_backend != "huggingface",
            f"--tokenizer-backend {serving.tokenizer_backend}",
            "the term's fast backend is the tokenizers library",
        ),
    ):
        if on:
            raise ValueError(
                f"{setting}: {why}, so run without it or state no host tokenizer"
            )


def _price_tokenizer(run: dict, tok) -> None:
    """Charge the calls SGLang makes from now on of `tok`, a tokenizer this
    process loaded, by the run file's ``tokenizer`` term; none stated, nothing.
    Its ``encode`` stays its own: SGLang splits no long prompt of a tokenizer
    whose ``encode`` is replaced."""
    from compass.core import loop
    from compass.pricing.step.tokenizer import served

    term = served(run, _tokenizer_term(run), tok)
    if term is None:
        return
    rust = tok._tokenizer
    rust.encode_batch = loop.wrap_encode_batch(
        rust.encode_batch, term.get("encode"), term.get("encode_batch")
    )
    tok.decode = loop.wrap_batch_decode(
        tok.decode, term.get("decode"), term.get("decode_batch")
    )


def _price_from_startup(run: dict, manager, router) -> None:
    """`_price_tokenizer` of the tokenizer manager `manager`'s tokenizer as the
    startup of `router`'s app ends: SGLang encodes probes in it, inside the run.
    There too SGLang's split of long prompts is set on, or off where
    ``TOKENIZERS_PARALLELISM`` is, in place of its timing of the first one."""
    startup = router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with startup(app) as state:
            from sglang.srt.entrypoints.openai import parallel_prompt_encode

            if not hasattr(parallel_prompt_encode, "_parallel_ok"):
                raise RuntimeError(
                    f"{parallel_prompt_encode.__name__} has no _parallel_ok: a run "
                    "sets it, or this host's speed decides whether long prompts split"
                )
            _price_tokenizer(run, manager.tokenizer)
            on = os.environ.get("TOKENIZERS_PARALLELISM", "true").lower()
            parallel_prompt_encode._parallel_ok = on not in PARALLELISM_OFF
            yield state

    router.lifespan_context = lifespan


def _lp(run: dict, wiring, wired=lambda manager, rt: None):
    """A manager's constructor that installs its LP's runtime before it opens
    its sockets, and starts the run once they are open. `wiring(run,
    port_args)` is the LP and the channel kind of each address its sockets
    open, or None where the process holds no clock; `wired(manager, rt)` wraps
    the sockets whose channels no address names, and the tokenizer of
    the scheduler or the detokenizer."""

    def init(orig, self, server_args, port_args, *args, **kwargs):
        named = wiring(run, port_args)
        if named is None:
            return orig(self, server_args, port_args, *args, **kwargs)
        lp, endpoints = named
        rt = compass.engines.runtime(lp, run)
        rt.endpoints |= endpoints
        orig(self, server_args, port_args, *args, **kwargs)
        wired(self, rt)
        rt.start_run()

    return init


def _into(rt: clock.LPRuntime) -> tuple[str, ...]:
    return tuple(c.name for c in rt.table.channels_into(rt.me))


def _scheduler(run: dict, port_args):
    """A DP rank's TP rank 0 is that rank's LP. A rank past it opens no socket
    and steps on the input rank 0 broadcasts each pass: it joins the LP and
    holds no clock, so its step is charged once, by rank 0."""
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if p.tp_rank:
        return None
    r = p.dp_rank or 0
    endpoints = {
        port_args.scheduler_input_ipc_name: f"request#dp{r}",
        port_args.detokenizer_ipc_name: f"output#dp{r}",
        port_args.tokenizer_ipc_name: f"reply#dp{r}",
    }
    side = _side(run)
    if topology.load_aware(run, side):
        from sglang.srt.managers.load_snapshot import _zmq_addr_for

        endpoints[_zmq_addr_for(port_args)] = f"{topology.LOAD}{r}"
    return LpId(topology.schedulers(run, side)[r]), endpoints


def _scheduler_wired(run: dict, scheduler, rt: clock.LPRuntime) -> None:
    # None is loaded under --skip-tokenizer-init, which a stated term refuses.
    _price_tokenizer(run, scheduler.tokenizer)


def _detokenizer(run: dict, port_args):
    lp = topology.lp(DETOKENIZER, _side(run))
    return LpId(lp), {port_args.tokenizer_ipc_name: "output"}


def _detokenizer_wired(run: dict, manager, rt: clock.LPRuntime) -> None:
    # Every DP rank's scheduler sends its outputs to the one socket it binds.
    manager.recv_from_scheduler.wrap(rt, _into(rt))
    _price_tokenizer(run, manager.tokenizer)


def _controller(run: dict, port_args):
    lp = topology.lp(CONTROLLER, _side(run))
    return LpId(lp), {port_args.scheduler_input_ipc_name: "request"}


def _controller_wired(manager, rt: clock.LPRuntime) -> None:
    # A rank's socket is bound at an address SGLang draws as it starts the rank.
    for r, socket in enumerate(manager.workers):
        socket.wrap(rt, (clock.channel_of(rt, f"request#dp{r}"),))
    loads = tuple(c for c in _into(rt) if f":{topology.LOAD}" in c)
    if loads:
        # Every rank's scheduler sends its loads to the one socket it binds.
        manager.load_snapshot_reader._socket.wrap(rt, loads)


def _load_socket(self, kind: int):
    """The socket of `self`, an end of SGLang's ZMQ load transport, with SGLang's
    options for a Unix socket but two. ``CONFLATE`` would cut a message to its
    stamp, and a message dropped at a high-water mark would leave the controller
    waiting for it."""
    from compass.core import zmq_shim

    self._zmq = zmq_shim
    self._ctx = zmq_shim.Context.instance()
    self._socket = self._ctx.socket(kind)
    self._socket.setsockopt(zmq_shim.LINGER, 0)
    self._socket.set_hwm(0)
    return self._socket


def _load_writer(self, endpoint, dp_size, dp_rank, publish_interval=1) -> None:
    """`ZmqLoadSnapshotWriter.__init__` over `_load_socket`."""
    import zmq

    self.publish_interval = max(1, publish_interval)
    self.publish_counter = 0
    self.dp_size, self.dp_rank = dp_size, dp_rank
    _load_socket(self, zmq.PUSH).connect(endpoint)


def _load_reader(self, endpoint, shm_path, dp_size) -> None:
    """`ZmqShmLoadSnapshotReader.__init__` over `_load_socket`."""
    import zmq
    from sglang.srt.managers.load_snapshot import ShmLoadSnapshotReader

    _load_socket(self, zmq.PULL).bind(endpoint)
    self._endpoint, self._shm_path, self.dp_size = endpoint, shm_path, dp_size
    self._shm_reader = ShmLoadSnapshotReader(shm_path, dp_size)
    self._shm_writers = {}


def _publish_load(orig, self, force: bool = False):
    """`Scheduler.publish_load_snapshot`, raising where SGLang only logs that the
    rank's writer could not be built or its load not sent: the controller would
    go on dispatching without it. A prefill server's controller reads no loads."""
    from sglang.srt.managers.load_snapshot import should_use_zmq
    from sglang.srt.runtime_context import get_parallel

    load = orig(self, force)
    writer = self.load_snapshot_writer
    # A load SGLang holds back to a later step leaves the writer's count above 0.
    if (
        load is None
        and should_use_zmq()
        and not get_parallel().tp_rank
        and (writer is None or not writer.publish_counter)
    ):
        raise RuntimeError(
            "this rank's load did not reach the DP controller, which dispatches by "
            'it: the log\'s "load snapshot" warning names the error'
        )
    return load


def _poll_loads(self) -> None:
    """`ZmqShmLoadSnapshotReader._poll`, raising where SGLang only logs a load it
    could not decode or store: the controller would go on dispatching by the
    rank's last one."""
    import zmq
    from sglang.srt.managers.load_snapshot import (
        ShmLoadSnapshotWriter,
        snapshot_decoder,
    )

    latest = {}
    while True:
        try:
            load = snapshot_decoder.decode(_recv(self._socket, zmq.NOBLOCK))
        except zmq.Again:
            break
        latest[load.dp_rank] = load
    for r, load in latest.items():
        if r not in self._shm_writers:
            self._shm_writers[r] = ShmLoadSnapshotWriter(
                self._shm_path, self.dp_size, r
            )
        self._shm_writers[r].write(load)
        # SGLang's reader answers None for a slot it cannot open or decode.
        if self._shm_reader.read(r) != load:
            raise RuntimeError(
                f"DP rank {r}'s load does not read back from {self._shm_path}"
            )


def _past_rank_0(run: dict) -> clock.LPRuntime:
    """The runtime of a scheduler past TP rank 0, which held no clock, for its
    error alone: a member of its rank 0's LP, named by its TP rank."""
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    lp = LpId(topology.schedulers(run, _side(run))[p.dp_rank or 0])
    # The clock answers a bind: one that hangs must not keep the error from the log.
    setdefaulttimeout(10)
    return compass.engines.runtime(lp, run, f"TP rank {p.tp_rank}")


def _gives_reason(loop, self) -> None:
    """A manager's event `loop`, an error in it told to the clock before it leaves:
    SGLang's process entry then kills the server, and with it this process."""
    try:
        loop(self)
    except Exception as error:
        # The error leaves whether or not the clock is there to take it.
        with contextlib.suppress(OSError, ValueError):
            (clock.installed() or _past_rank_0(runfile.spec())).fail(error)
        raise


def _controller_loop(self) -> None:
    """`DataParallelController.event_loop`, which never blocks, with an idle
    point on its LP's clock before each drain of the tokenizer's socket, and of
    the ranks' loads under a method that reads them; after the run it waits for
    the harness to stop it."""
    import zmq

    while not clock.idle(lambda: math.inf):
        if self.refresh_load_budget_on_dispatch:
            self.load_snapshot_reader.poll()
        while True:
            self.soft_watchdog.feed()
            try:
                recv_req = _sock_recv(self.recv_from_tokenizer, flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                break
            self._request_dispatcher(recv_req)
    threading.Event().wait()


_controller_loop = functools.partial(_gives_reason, _controller_loop)


def _recv(socket, flags: int = 0) -> bytes:
    """pyzmq's `recv` on a channel's socket too: a non-blocking read of one that
    holds no released frame raises `zmq.Again`."""
    import zmq

    if isinstance(socket, clock.WrappedSocket):
        if flags & zmq.NOBLOCK and not socket.poll(0):
            raise zmq.Again()
        return socket.recv()
    return socket.recv(flags=flags)


def _sock_recv(socket, flags: int = 0):
    """`io_struct.sock_recv` by `_recv`."""
    from sglang.srt.managers.io_struct import msgpack_decode

    return msgpack_decode(_recv(socket, flags))


def _serve(orig, *args, **kwargs) -> None:
    """SGLang's HTTP server, which under a run returns only after the run's
    end; then the subprocess watchdog it was passed stops, as SGLang's own
    SIGTERM shutdown stops it: `launch_server.py` next kills the schedulers,
    which the watchdog would take for a crash and answer with SIGQUIT."""
    bound = inspect.signature(orig).bind(*args, **kwargs).arguments
    watchdog = bound.get("subprocess_watchdog")
    if watchdog is None:
        raise ValueError(
            "SGLang's HTTP server was passed no subprocess_watchdog, which a run "
            "stops at its end: left running, it answers the schedulers' exit with "
            "SIGQUIT"
        )
    orig(*args, **kwargs)
    watchdog.stop()


def _init_tp_model_worker(self) -> None:
    from sglang.srt.runtime_context import get_device

    from compass.engines.sglang.runner import Worker

    self.tp_worker = Worker(
        server_args=self.server_args,
        gpu_id=get_device().gpu_id,
        nccl_port=self.nccl_port,
    )


def _no_beam_search(self, req, recv_req) -> str:
    return (
        "beam_width: the simulated worker returns one token a row and no "
        "other to search over, so send the request without it"
    )


async def _handle_request(orig, self, request, raw_request):
    job = type(self)._convert_to_internal_request
    if f"{job.__module__}.{job.__qualname__}" in REQUEST_JOBS:
        return await orig(self, request, raw_request)
    return self.create_error_response(
        f"{raw_request.url.path}: a simulated run prices chat and completion "
        "requests only, so send one of those"
    )


def _refuse(why: str):
    """A hook whose route answers HTTP 400 with `why` and sends the schedulers nothing."""

    async def refuse(*args, **kwargs):
        from fastapi import HTTPException

        raise HTTPException(400, why)

    return refuse


async def _pause(orig, self, obj) -> None:
    if obj.mode != "abort":
        # The scheduler's loop would spin without idling, which holds the run's clock.
        await _refuse(
            f"/pause_generation: mode {obj.mode!r} stops the scheduler, and the "
            "run's clock with it, so send mode 'abort'"
        )()
    await orig(self, obj)


def _on_idle(orig, self, deadline=None) -> None:
    orig(self)
    # The delayer counts the passes it holds a prefill for, so none of them waits.
    delayer = self.prefill_delayer
    if delayer is not None and delayer._curr_state is not None:
        self.tp_worker.hold()
        return
    # The scheduler's loop never blocks: an idle pass waits on its LP's clock,
    # and after the run it waits for the harness to stop it.
    if clock.idle(deadline or (lambda: math.inf)):
        threading.Event().wait()


def _delay_start(orig, self, **fields) -> None:
    # The class binds its real default clock before the hooks reach its module,
    # which subtracts this start from the run's clock.
    orig(self, **{"start_time": time_shim.perf_counter()} | fields)


# `kv` imports SGLang's transfer modules, which import the hooked ones: each
# hook imports it as it is first called.
def _on_idle_pd(orig, self) -> None:
    from compass.engines.sglang import kv

    _on_idle(orig, self, kv.manager.next_end)


def _ingest(orig, self, *args, **kwargs):
    from compass.engines.sglang import kv

    requests = orig(self, *args, **kwargs)
    kv.manager.settle()
    return requests


async def _no_internal_state(self) -> list:
    return []


def _kv_class(orig, transfer_backend, class_type):
    from compass.engines.sglang import kv

    return kv.kv_class(orig, transfer_backend, class_type)


def _frontend(run: dict):
    from compass.core import loop
    from compass.core.carriers import tracestate_stamp
    from compass.core.clock.channels import FRONTEND

    def stamp(scope):
        headers = scope["headers"]
        return tracestate_stamp(
            ",".join(v.decode("latin-1") for k, v in headers if k == b"tracestate")
        )

    def health(app):
        # SGLang matches its switch to the path as sent, a root path included.
        async def call(scope, receive, send):
            if loop._route_path(scope) == "/health":
                scope = scope | {"path": "/health", "root_path": ""}
            await app(scope, receive, send)

        return call

    def init(orig, self, server_args, port_args, *args, **kwargs):
        from sglang.srt.entrypoints import http_server
        from sglang.srt.environ import envs
        from starlette.middleware import Middleware

        loop.register(
            fast_paths=lambda: None,
            record_dir=lambda: None,
            intake_terms=lambda: _intake_terms(run),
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
        # Under DP the tokenizer sends to the controller, else to the scheduler.
        side = _side(run)
        request = "request#dp0" if topology.dp_width(run, side) == 1 else "request"
        lp = LpId(topology.lp(FRONTEND.name, side))
        rt = compass.engines.runtime(lp, run)
        rt.endpoints[port_args.scheduler_input_ipc_name] = request
        orig(self, server_args, port_args, *args, **kwargs)
        # The detokenizer's outputs and every DP rank's replies reach one socket.
        http = clock.channel_of(rt, "http")
        self.recv_from_detokenizer.wrap(rt, tuple(c for c in _into(rt) if c != http))
        http_server.app.add_middleware(loop.HttpChannel, stamp=stamp)
        # Innermost, so SGLang's API key check still reads the path as sent.
        http_server.app.user_middleware.append(Middleware(health))
        if _tokenizer_term(run) is not None:
            _price_from_startup(run, self, http_server.app.router)
        rt.start_run()

    return init


def _no_send_floor() -> None:
    from compass.core.loop import SEND_FLOOR_ENV

    raise ValueError(
        f"{SEND_FLOOR_ENV} is set: the send floor holds the engine's request sends to their triggers; the "
        "SGLang adapter has no such hook, so run without it"
    )


def platform() -> str | None:
    return f"{__name__}.Platform" if runfile.spec() is not None else None


def _machine():
    """The machine spec of the run file."""
    from compass.cost.spec.machine import MachineSpec

    return MachineSpec.from_mapping(runfile.spec()["machine"])


@functools.cache
def _platform() -> type:
    from sglang.srt.platforms.device_mixin import PlatformEnum
    from sglang.srt.platforms.interface import SRTPlatform

    machine = _machine()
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

    return Platform


def __getattr__(name: str):
    # SGLang resolves `Platform` by name; it imports SGLang, so it is built on
    # first read, not at entry-point load.
    if name != "Platform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _platform()
