# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's clock modules and allow-lists, for `compass.core.hooks.install` and
`python -m compass.tools.clock_scan TREE --adapter atom`.

`CLOCK_MODULES` names each ATOM module whose clock reads, sockets and event
loop take a simulated run's, with the globals `install` rebinds in it. The run's
process entries (`compass.engines.atom.run`'s `frontend`, `engine` and
`tokenizer`) install it; without a run it rebinds nothing, so a real run's
modules read the standard library's clock and pyzmq's sockets themselves. A
module whose reads are not all simulated binds the simulated ones through a
listed name (`from time import monotonic`) and keeps `time` unlisted for the
reads `ALLOW_SITES` keeps real.

`ALLOW_FILES` and `ALLOW_SITES` are the reads the scan finds and leaves real,
over ATOM's tree and over Compass's own.
"""

#: Module -> the globals `install` rebinds in it.
CLOCK_MODULES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        (
            "atom.distributed.kv_events",
            "atom.entrypoints.grpc.server",
            "atom.entrypoints.grpc.session",
            "atom.entrypoints.openai.api_server",
            "atom.entrypoints.openai.protocol",
            "atom.entrypoints.openai.request_timing",
            "atom.entrypoints.openai.serving_chat",
            "atom.entrypoints.openai.serving_completion",
            "atom.entrypoints.openai.serving_responses",
            "atom.entrypoints.openai.streaming_dispatch",
            "atom.kv_transfer.offload.mp.lookup",
            "atom.kv_transfer.offload.mp.native_state_worker",
            "atom.kv_transfer.offload.mp.scheduler",
            "atom.kv_transfer.offload.mp.transfer",
            "atom.metrics.exporter",
            "atom.metrics.scheduler",
            "atom.model_engine.engine_stats",
            "atom.model_engine.llm_engine",
            "atom.model_engine.pp_engine_core",
            "atom.model_engine.prefill_delayer",
            "atom.model_engine.scheduler",
            "atom.observability.tracing",
        ),
        ("time",),
    ),
    **dict.fromkeys(
        (
            "atom.kv_transfer.offload._offload_common",
            "atom.kv_transfer.offload.chunked_scheduler",
            "atom.kv_transfer.offload.kv_store.scheduler",
            "atom.kv_transfer.offload.mooncake_store.scheduler",
            "atom.model_engine.block_manager",
            "atom.model_engine.block_pool",
            "atom.model_engine.page_unit_checkpoint",
        ),
        ("monotonic",),
    ),
    **dict.fromkeys(
        (
            "atom.distributed.pp_transport",
            "atom.kv_transfer.disaggregation.mooncake.early_answer",
            "atom.model_engine.engine_core_mgr",
        ),
        ("zmq",),
    ),
    "atom.model_engine.engine_core": ("monotonic", "perf_counter", "zmq"),
    # The SDK stamps a span opened or ended without a time, as `atom.request` is.
    "opentelemetry.sdk.trace": ("time_ns",),
}

_BENCH_CLIENT = (
    "a benchmark client, a process of its own outside the server; a simulated "
    "run's client is its traffic LP"
)
_DIFFUSION = "the diffusion engine, which a simulated run never starts"
_PLUGIN = (
    "ATOM's vLLM or SGLang plugin, which runs inside another engine; a "
    "simulated ATOM run never loads it"
)
_RUN_ENDED = (
    "the wall seconds since the grant that ended the run, which a hooked read "
    "past it adds to the last LP clock"
)
_WALL = (
    "each client run's wall seconds, from its client's first request to its end: "
    "the speed result, which no simulated time reads"
)

#: Files whose real-clock reads are deliberate, and why. A path matches on whole
#: directory names ending at the entry, so the same entry works from any root
#: the check is run from and a directory that merely ends in the same letters
#: does not collect the exemption.
ALLOW_FILES: dict[str, str] = {
    "compass/engines/atom/run/__init__.py": (
        "each lazy trace's wall seconds: the speed result, which no simulated "
        "time reads; the waits for files other processes write, up to a real "
        "deadline that only raises (_published_plans, _read_hand_ins); and a "
        "recorded real run's tokenizer-call, HTTP intake, KV pull and handoff "
        "stamps, which a simulated run never installs"
    ),
    "compass/engines/atom/run/grpc_stamps.py": (
        "a recorded real server's gRPC Session stamps, which a simulated run "
        "never installs"
    ),
    "compass/engines/atom/run/prewarm.py": (
        "the wall seconds compass trace prewarm took to trace earlier runs' "
        "shapes, for its own output; the command runs between simulated runs, "
        "never inside one, and no simulated time reads them"
    ),
    "compass/engines/atom/parity/runner.py": (
        "a real runner's step timestamps; a simulated run runs its own runner "
        "and never imports this module"
    ),
    "compass/engines/atom/parity/holds.py": (
        "a recorded real engine's load-wait holds, on the clock its runner's "
        "step timestamps read; installed only on a real recording, and a "
        "simulated run's hold is the clocked hook's (compass/engines/atom/kv/load_wait.py)"
    ),
    "compass/engines/atom/parity/traffic.py": (
        "a real run's send times, on the clock its runner's step timestamps "
        "read; a simulated run's traffic LP sends on the run's clock"
    ),
    "compass/tools/drive/trace_steps.py": (
        "when trace steps published its population, for the entry's provenance; "
        "the command reads it after its simulated server has stopped"
    ),
    "compass/cost/artifacts/publishing.py": (
        "when a fit published its entry, for the entry's provenance; a fit runs "
        "offline on recorded steps and never inside a simulated run"
    ),
    "compass/cost/spec/fit_device.py": (
        "when fit device published its entry, for the entry's provenance and "
        "date; it runs offline on probe records and never inside a simulated run"
    ),
    "compass/engines/atom/drive/identity.py": (
        "a command's phase boundaries in run.json, and the clock pair that places "
        "its server's JIT compiles among its steps, which are wall and monotonic "
        "time by definition, and when it saw the cards' PTL state change; the tool "
        "process reads them, and no simulated time"
    ),
    "compass/engines/atom/drive/bundle.py": (
        "when a bundle was exported, for its manifest; the export is a command of "
        "its own, outside any simulated run"
    ),
    "compass/engines/atom/bench/measure.py": (
        "when measure steps published an entry, for the entry's provenance; the "
        "bench runs on a GPU and never inside a simulated run"
    ),
    "compass/engines/atom/bench/ops.py": (
        "when measure ops published each point, for the entry's provenance; the "
        "op bench runs on a GPU and never inside a simulated run"
    ),
    "compass/pricing/op/capture/__init__.py": (
        "when trace ops published each graph, for the entry's provenance; a "
        "capture runs no device, and in a simulated run only in a process of its "
        "own, whose clock no simulated time reads"
    ),
    "compass/engines/atom/capture/__init__.py": (
        "how long trace ops took on each shape; a capture runs no device, and in "
        "a simulated run only in a process of its own, whose clock no simulated "
        "time reads"
    ),
    "compass/engines/atom/drive/measure_memory.py": (
        "when measure memory published its entry, for the entry's provenance; it "
        "starts a real engine and never runs inside a simulated run"
    ),
    "compass/tools/drive/measure_device.py": (
        "when measure device published its record, for the entry's provenance; "
        "it probes real devices and never runs inside a simulated run"
    ),
    "compass/tools/drive/pp_probe.py": (
        "the PP carrier probe's send and receive stamps, on the monotonic clock "
        "both its ranks share; it times two real devices and never runs inside "
        "a simulated run"
    ),
    "compass/pricing/step/serve_record.py": (
        "how long a calibration's launches on a real card took, for its file; a "
        "simulated run never imports the module"
    ),
    "compass/engines/vllm/record.py": (
        "a recorded real serve's step stamps, on the clock its processes share; "
        "a simulated run never imports the module"
    ),
    "compass/engines/sglang/record.py": (
        "a recorded real serve's step stamps, on its scheduler's clock; a simulated "
        "run never imports the module"
    ),
    "compass/tools/validate/project.py": (
        "when compass project published its projection, for the entry's "
        "provenance; it prices recorded steps offline and never runs inside a "
        "simulated run"
    ),
    "compass/tools/drive/clock_pair.py": (
        "another node's CLOCK_MONOTONIC paired with this one's for a real "
        "record's split, which deploy.sh pairs beside a real deployment alone; "
        "a simulated run's instances share the run's clock and pair nothing"
    ),
    **dict.fromkeys(
        (
            "atom/benchmarks/backend_request_func.py",
            "atom/benchmarks/benchmark_serving.py",
            "atom/benchmarks/results/io.py",
            "atom/benchmarks/results/lifecycle.py",
            "atom/benchmarks/results/records.py",
            "atom/benchmarks/results/telemetry.py",
        ),
        _BENCH_CLIENT,
    ),
    **dict.fromkeys(
        (
            "atom/diffusion/engine/core_manager.py",
            "atom/diffusion/engine/diffusion_engine.py",
            "atom/diffusion/engine/engine_core.py",
            "atom/diffusion/engine/job_scheduler.py",
            "atom/diffusion/engine/pipeline_runner.py",
            "atom/diffusion/pipeline.py",
        ),
        _DIFFUSION,
    ),
    **dict.fromkeys(
        (
            "atom/plugin/sglang/deepseek_v41_bridge.py",
            "atom/plugin/vllm/kv_transfer/connector.py",
            "atom/plugin/vllm/kv_transfer/kda_state.py",
            "atom/plugin/vllm/kv_transfer/page_ride.py",
            "atom/plugin/vllm/kv_transfer/plugin_schedulers.py",
        ),
        _PLUGIN,
    ),
}

_REPLACED_RUNNER = "the real model runner, which a simulated run replaces"
_REPLACED_TRANSFER = "a transfer backend the simulator replaces with a priced one"
_LOG_ONLY = "times real work for a log line; nothing in the simulated record reads it"
_LOG_PACE = "paces a log line or a warning; nothing in the simulated record reads it"
_COMPILE = "torch.compile at startup, before the simulated window"
_LOAD = "loads or warms up the model at startup, before the simulated window"
_WORKER_RPC = (
    "a real-time bound on the engine's RPC to its own workers, a wait inside one "
    "tensor-parallel group; the simulated runner answers within real "
    "milliseconds, so the bound never fires"
)
_STARTUP = "waits for the deployment to come up, before the simulated window"
_STATE_TIER = (
    "the request-state offload tier's ages, on the run's clock in a simulated run "
    "that builds the tier (compass.engines.atom.run.state_clock.install)"
)
_DSV4_OFFLOAD = (
    "DeepSeek-V4's offload worker; a simulated run refuses its layout "
    "(compass.engines.atom.kv.lmcache_offload.tier_config)"
)
_STORE_STATE = (
    "the Mooncake Store's request-state tier, which a simulated run refuses "
    "(compass.engines.atom.run._store_shell)"
)
#: ATOM's Store halves run in a simulated run, inside
#: `compass.engines.atom.kv.mooncake_store.StoreShell`.
_STORE_LOOKUP = (
    "never runs: StoreShell gives each pool its client and answers each query"
)
_STORE_FAILURE = (
    "acted on after a failed Store call alone; StoreShell's StandInClient fails only a "
    "get of a missing key, a failure ATOM takes alike however long the call took"
)
_STORE_DEADLINE = (
    "for a deadline only the worker's start_load_kv sets; StoreShell never calls it"
)
_STEP_HOOK = (
    "the KV offload load wait (#3772) and the forward timing it reads, an engine "
    "step hook installed only when the offload tier loads early; a simulated "
    "engine's is the Store shell's clocked hook (compass.engines.atom.kv.load_wait), "
    "which holds, answers and takes its tick on the LP clock, so only its log "
    "windows read these, and the wall seconds handed to it are ignored"
)
_ASYNC_RENEW = (
    "the asynchronous lease renewal (ATOM_STORE_ASYNC_RENEW), which a simulated "
    "run refuses"
)
_UMBP = (
    "the MORI-UMBP shared KV pool (umbp_pool connector), which Compass does not "
    "model: a simulated run has no mori_umbp_l1 to fetch from or stamp for"
)
_UMBP_STORE = (
    "the Mori UMBP standalone-server KV offload (umbp_store connector, upstream "
    "PR 3194), which a simulated runner refuses (NonAllocatingRunner."
    "allocate_kv_cache): it has no UMBP server to look up in or probe"
)
_DEBUG_DUMP = (
    "times the state_checksum debug command's dump of a runner's loaded state, "
    "sent by hand to diff two real runs; no simulated result reads it"
)
_SHIM = "the shim's own read, taken only while no LP runtime is installed"
_EPLB = "plans and moves expert weights inside the real forward, which a simulated run replaces"
_CONTROL_DEADLINE = (
    "the reply deadline of an out-of-band control command, which produces no "
    "simulated event; it stays real on purpose, because the LP clock moves only "
    "while its owner takes a grant, so a deadline on it would never expire while "
    "the owner waits for the reply"
)

#: Real-clock reads in ATOM's core that stay real, by site: (file, the innermost
#: def holding the read, the call) -> (class, reason, how many such reads the
#: def holds). A def holding a different number fails, so a new read beside a
#: kept one is not excused by it. K8 stays real on purpose, out of the clock
#: authority's reach; K9 is outside the model -- outside the simulated window,
#: in code a simulated run replaces, refuses or never calls, or a timing nothing
#: in its record reads -- or is hooked outside `CLOCK_MODULES` (`_STATE_TIER`).
#: Every other read takes the LP clock through a name `CLOCK_MODULES` lists.
# fmt: off
_KEPT_REAL = (
    ("atom/model_engine/async_proc.py", "exit", "time.monotonic",
     "K9", "the runner processes' shutdown grace period, after the simulated window", 2),
    ("atom/model_engine/async_proc.py", "_start_kv_aggregation", "time.monotonic",
     "K9", _LOG_ONLY, 1),
    ("atom/model_engine/async_proc.py", "call_func_with_aggregation", "time.monotonic",
     "K9", _LOG_ONLY, 1),
    ("atom/model_engine/async_proc.py", "_collective_rpc", "time.monotonic",
     "K9", _WORKER_RPC, 1),
    ("atom/model_engine/async_proc.py", "_await_rank_reply", "time.monotonic",
     "K9", _WORKER_RPC, 1),
    ("atom/model_engine/engine_core.py", "exit", "time.monotonic",
     "K9", "the runner processes' shutdown grace period, after the simulated window", 2),
    ("atom/model_engine/engine_core.py", "_drain_kv_work_at_exit", "time.monotonic",
     "K9", "bounds the KV drain at shutdown, after the last step is charged", 2),
    ("atom/model_engine/engine_core.py", "_process_engine_step", "time.perf_counter",
     "K9", _LOG_ONLY, 2),
    ("atom/model_engine/engine_core.py", "_process_engine_step_inner", "time.perf_counter",
     "K9", _LOG_ONLY, 2),
    ("atom/model_engine/engine_core.py", "_process_engine_step_inner", "time.monotonic",
     "K9", _STEP_HOOK, 2),
    ("atom/model_engine/engine_core.py", "_execute_dummy_batch", "time.monotonic",
     "K9", _STEP_HOOK, 2),
    ("atom/model_engine/engine_core_mgr.py", "close", "time.monotonic",
     "K9", "the engine processes' shutdown grace period, after the simulated window", 2),
    ("atom/model_engine/engine_core_mgr.py", "collective_rpc", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 2),
    ("atom/model_engine/engine_core_mgr.py", "collective_rpc", "time.time",
     "K8", _CONTROL_DEADLINE, 1),
    ("atom/model_engine/engine_core_mgr.py", "_broadcast_and_wait", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 3),
    ("atom/model_engine/engine_core_mgr.py", "_broadcast_and_wait", "time.time",
     "K8", _CONTROL_DEADLINE, 1),
    # A dp_sync command's budget and a drain's deadline (upstream PRs 4000, 3961).
    ("atom/model_engine/engine_core_mgr.py", "broadcast_utility_command_sync",
     "time.monotonic", "K8", _CONTROL_DEADLINE, 2),
    ("atom/model_engine/engine_core_mgr.py", "drained", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 3),
    ("atom/model_engine/engine_core.py", "_sync_dp_state", "time.time",
     "K8", _CONTROL_DEADLINE, 1),
    ("atom/model_engine/engine_utility.py", "_execute_utility_command", "time.monotonic",
     "K9", _LOG_ONLY, 2),
    ("atom/model_engine/engine_utility.py", "_remaining_timeout", "time.time",
     "K8", _CONTROL_DEADLINE, 1),
    ("atom/model_engine/engine_utility.py", "_prepare_engine", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 1),
    ("atom/model_engine/engine_utility.py", "_handle_pause_generation", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 1),
    ("atom/model_engine/engine_utility.py", "_handle_weights_stopped", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 1),
    ("atom/model_engine/engine_core.py", "prepare_kv_change", "time.monotonic",
     "K8", _CONTROL_DEADLINE, 2),
    *(
        ("atom/model_engine/early_load.py", scope, "time.monotonic", "K9", _LOG_ONLY, 1)
        for scope in ("__init__", "note_submitted", "note_prefill", "maybe_log")
    ),
    *(
        ("atom/model_engine/state_offload.py", scope, "time.monotonic", "K9", _STATE_TIER, 1)
        for scope in ("_mark_verified", "take_touches", "hold_admission")
    ),
    ("atom/model_engine/tp_multinode.py", "release_remote_readers", "time.monotonic",
     "K9", _STARTUP, 2),
    ("atom/entrypoints/openai/frontend_workers.py", "wait_for_workers", "time.monotonic",
     "K9", _STARTUP, 2),
    ("atom/entrypoints/openai/frontend_workers.py", "longest_silence", "time.monotonic",
     "K9", ("the age of a front-end worker's last GC report, read by its health "
     "metric only; no simulated result reads it"), 1),
    *(
        ("atom/entrypoints/openai/images.py", scope, "time.monotonic", "K8",
         ("the deadline of fetching a prompt's image over the network, real I/O "
          "that must time out in real seconds"), 1)
        for scope in ("_download", "__init__", "remaining")
    ),
    ("atom/kv_transfer/offload/mp/transfer_thread.py", "fence", "time.monotonic", "K9",
     "the vLLM plugin's fence on reused blocks; ATOM's engine never calls it", 2),
    ("atom/model_engine/model_runner.py", "_build_and_load_model", "time.perf_counter",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/model_engine/model_runner.py", "_build_and_load_drafter", "time.perf_counter",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/model_engine/model_runner.py", "_on_trace_ready", "time.time",
     "K9", _REPLACED_RUNNER, 1),
    ("atom/model_engine/model_runner.py", "_on_trace_ready", "time.localtime",
     "K9", _REPLACED_RUNNER, 1),
    ("atom/model_engine/model_runner.py", "_on_trace_ready", "time.monotonic",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/model_engine/model_runner.py", "stop_profiler", "time.monotonic",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/model_engine/model_runner.py", "warmup_model", "time.time",
     "K9", _REPLACED_RUNNER, 3),
    ("atom/model_engine/model_runner.py", "capture_cudagraph", "time.time",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/model_engine/model_runner.py", "_disagg_collect_rank_files", "time.monotonic",
     "K9", _REPLACED_RUNNER, 2),
    *(
        ("atom/kv_transfer/disaggregation/mooncake/rail_engine_pool.py", scope,
         "time.monotonic", "K9", _REPLACED_TRANSFER, 2)
        for scope in ("_initialize", "initialize_rails")
    ),
    ("atom/kv_transfer/disaggregation/moriio/moriio_connector.py", "_execute_handshake",
     "time.perf_counter", "K9", _REPLACED_TRANSFER, 3),
    ("atom/kv_transfer/offload/_offload_common.py", "_perf_maybe_log", "time.monotonic",
     "K9", _LOG_ONLY, 1),
    ("atom/kv_transfer/offload/chunked_scheduler.py", "get_num_new_matched_tokens",
     "time.perf_counter", "K9", _LOG_ONLY, 2),
    ("atom/kv_transfer/offload/chunked_scheduler.py", "prefetch_lookups", "time.perf_counter",
     "K9", _LOG_ONLY, 2),
    ("atom/kv_transfer/offload/chunked_scheduler.py", "_fresh_tier_lookup", "time.perf_counter",
     "K9", _LOG_ONLY, 2),
    ("atom/kv_transfer/offload/chunked_scheduler.py", "build_connector_meta",
     "time.perf_counter", "K9", _LOG_ONLY, 2),
    ("atom/kv_transfer/offload/dense/connector.py", "_do_load_req", "time.perf_counter",
     "K9", _LOG_ONLY, 4),
    ("atom/kv_transfer/offload/dense/connector.py", "_do_save_req", "time.perf_counter",
     "K9", _LOG_ONLY, 4),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "_load_page", "time.perf_counter",
     "K9", _DSV4_OFFLOAD, 4),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "_do_save_req", "time.perf_counter",
     "K9", _DSV4_OFFLOAD, 4),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "_save_retries_expired",
     "time.monotonic", "K9", _DSV4_OFFLOAD, 1),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "_release_save_watermark",
     "time.monotonic", "K9", _DSV4_OFFLOAD, 1),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "request_finished", "time.monotonic",
     "K9", _DSV4_OFFLOAD, 1),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "_wait_for_publication",
     "time.monotonic", "K9", _DSV4_OFFLOAD, 1),
    ("atom/kv_transfer/offload/hybrid/dsv4/connector.py", "_wait_for_session_publication",
     "time.monotonic", "K9", _DSV4_OFFLOAD, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/connector.py", "_refresh_save_stall",
     "time.monotonic", "K9", _STATE_TIER, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/state_tier.py", "oldest_store_age_s",
     "time.monotonic", "K9", _STATE_TIER, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/state_tier.py", "submit_store", "time.monotonic",
     "K9", _STATE_TIER, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/state_tier.py", "submit_load", "time.monotonic",
     "K9", _STATE_TIER, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/state_tier.py", "_do_load", "time.monotonic",
     "K9", _STATE_TIER, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/state_tier.py", "arm", "time.monotonic",
     "K9", _STATE_TIER, 1),
    ("atom/kv_transfer/offload/hybrid/kimi_k3/state_tier.py", "reclaim_stale_parks",
     "time.monotonic", "K9", _STATE_TIER, 1),
    *(
        (f"atom/kv_transfer/{path}", scope, f"time.{call}", "K9", why, n)
        for path, why, sites in (
            ("disaggregation/mooncake/landing.py", _REPLACED_TRANSFER, (
                ("acquire", "monotonic", 2), ("begin", "monotonic", 1),
                ("__init__", "monotonic", 1), ("quarantine", "monotonic", 1),
                ("_retire_locked", "monotonic", 1), ("_scatter", "monotonic", 2),
                ("sweep", "monotonic", 1), ("_unquarantine_locked", "monotonic", 1))),
            ("disaggregation/chunked_prefill.py", _REPLACED_TRANSFER, (
                ("__init__", "monotonic", 1), ("publish", "monotonic", 1),
                ("finish", "monotonic", 1), ("source_safe", "monotonic", 1),
                ("release", "monotonic", 1))),
            ("disaggregation/mooncake/send_process.py", _REPLACED_TRANSFER, (
                ("__init__", "monotonic", 1), ("_await_bound", "monotonic", 1),
                ("_get_kv_cache_ready_event", "monotonic", 1),
                ("child_main", "monotonic", 2))),
            ("disaggregation/mooncake/mooncake_connector.py", _REPLACED_TRANSFER, (
                ("admission_ready", "monotonic", 1), ("build_connector_meta", "monotonic", 1),
                ("_complete_recv", "monotonic", 1),
                ("_dispatch_ready_chunked_requests", "monotonic", 1),
                ("_execute_chunked_transfer", "monotonic", 1),
                ("_expire_pending_recvs", "monotonic", 1),
                ("get_finished", "monotonic", 1), ("_rdma_write", "monotonic", 3),
                ("record_kv_cache_ready", "monotonic", 1), ("_record_write_ack", "monotonic", 1),
                ("_report_held_failures", "monotonic", 1), ("start_load_kv", "monotonic", 1),
                ("_write_listener", "monotonic", 2), ("_passed_deadline", "monotonic", 1))),
            ("disaggregation/moriio/moriio_connector.py", _REPLACED_TRANSFER, (
                ("_accept_write_request", "monotonic", 1),
                ("_collect_write_reports", "time", 1), ("_finish_write", "monotonic", 1),
                ("_forget_finished_writes", "monotonic", 1), ("_hold_failure", "monotonic", 1),
                ("_issue_ready_reads", "monotonic", 1),
                ("_report_held_failures", "monotonic", 1), ("_request_write", "time", 1),
                ("_service_write_requests", "monotonic", 2),
                ("_service_write_requests", "time", 1), ("start_load_kv", "monotonic", 1))),
            ("offload/mooncake_store/async_lookup.py", _LOG_PACE, (
                ("_warn_failure", "monotonic", 1),)),
            ("offload/mooncake_store/async_lookup.py", _STORE_LOOKUP, (
                ("_query", "monotonic", 1),)),
            ("offload/mooncake_store/client.py", _STORE_FAILURE, (
                ("__init__", "monotonic", 1), ("__init__", "time", 1),
                ("seconds", "monotonic", 1), ("seconds", "time", 1))),
            ("offload/mooncake_store/state_tier.py", _STORE_STATE, (
                ("_past", "monotonic", 1), ("_stamp_state_dispatch", "monotonic", 1),
                ("_state_transfer_deadline", "monotonic", 1))),
            ("offload/mooncake_store/scheduler.py", _STORE_LOOKUP, (("_connect", "monotonic", 1),)),
            ("offload/mooncake_store/scheduler.py", _STORE_FAILURE, (
                ("_exists_on", "monotonic", 1), ("_pools_to_ask", "monotonic", 1))),
            ("offload/mooncake_store/scheduler.py", _LOG_ONLY, (("lookup", "perf_counter", 2),)),
            # The Store's lookup pause and warning, shared by the stores since
            # upstream main moved them here from mooncake_store's `_pause`, `_warn`.
            ("offload/kv_store/scheduler.py", _STORE_DEADLINE, (
                ("_build_save_request", "monotonic", 1),)),
            ("offload/kv_store/scheduler.py", _LOG_PACE, (
                ("_count_lookup", "monotonic", 1), ("__init__", "monotonic", 1),
                ("warn", "monotonic", 1))),
            ("offload/kv_store/scheduler.py", _STORE_FAILURE, (("pause_lookups", "monotonic", 1),)),
            ("offload/kv_store/worker.py", _LOG_ONLY, (
                ("_do_load_req", "perf_counter", 6), ("_do_save_req", "perf_counter", 8),
                ("_save_segments", "perf_counter", 2))),
            ("offload/kv_store/worker.py", _LOG_PACE, (
                ("_maybe_log_store_stats", "monotonic", 1), ("register_kv_caches", "monotonic", 1),
                ("_warn_rate_limited", "monotonic", 1))),
            ("offload/kv_store/worker.py", _STORE_DEADLINE, (
                ("_do_save_req", "monotonic", 1), ("start_load_kv", "monotonic", 1))),
            ("offload/kv_store/save_pipeline.py", _LOG_ONLY, (("_put_native", "perf_counter", 2),)),
            ("offload/kv_store/save_pipeline.py", "the drain bound at shutdown, after the window", (
                ("close", "monotonic", 2),)),
        )
        for scope, call, n in sites
    ),
    ("atom/model_engine/segment_tokenizer.py", "_encode_cached", "time.perf_counter",
     "K9", _LOG_ONLY, 2),
    # The prefix-owner session policy's clock (upstream PR 3644), a parameter
    # default the hooks cannot rebind.
    ("atom/model_engine/dp_routing/prefix_owner.py", "__init__", "time.monotonic", "K9",
     ("paces the prefix-owner session policy's counters log line; nothing in the "
      "simulated record reads it"), 1),
    ("atom/model_loader/expert_staging.py", "_ensure_staging", "time.perf_counter",
     "K9", _LOAD, 2),
    ("atom/model_loader/loader.py", "load_model", "time.perf_counter", "K9", _LOAD, 2),
    *(
        ("atom/model_loader/loader.py", "_save_online_quant_info", call, "K9",
         "names a file the loader writes at startup, before the simulated window", 1)
        for call in ("time.strftime", "time.time_ns")
    ),
    ("atom/model_loader/loading_core.py", "_load", "time.perf_counter",
     "K9", _LOAD, 8),
    ("atom/model_loader/weight_iterator.py", "_run", "time.perf_counter", "K9", _LOAD, 2),
    ("atom/model_loader/weight_utils.py", "download_weights_from_hf", "time.perf_counter",
     "K9", _LOAD, 2),
    ("atom/spec_decode/drafter.py", "_warmup_draft_graphs", "time.time", "K9", _LOAD, 2),
    ("atom/model_ops/engram/host_memory.py", "_fill_segment", "time.monotonic",
     "K9", _LOAD, 2),
    *(
        (f"atom/model_loader/weight_cache/{path}", scope, f"time.{call}", "K9", (
            "the weight cache daemon (ATOM_PRELOAD) and its client, which hold and "
            "hand over real weights at startup; a simulated runner builds its model "
            "on the meta device and asks no daemon"), n)
        for path, scope, call, n in (
            ("__main__.py", "_status", "time", 1),
            ("client.py", "__init__", "perf_counter", 2),
            ("client.py", "_wait_serving", "monotonic", 5),
            ("client.py", "load_drafter_from_cache", "perf_counter", 2),
            ("client.py", "load_from_cache", "perf_counter", 4),
            ("daemon.py", "__call__", "perf_counter", 2),
            ("daemon.py", "__init__", "perf_counter", 1),
            ("daemon.py", "_lap", "perf_counter", 1),
            ("daemon.py", "_load", "monotonic", 3),
            ("daemon.py", "begin", "perf_counter", 1),
            ("daemon.py", "_load_and_serve", "perf_counter", 1),
            ("daemon.py", "_serve_rank", "perf_counter", 1),
            ("daemon.py", "run_daemon", "monotonic", 2),
            ("preload.py", "_hold_unused", "monotonic", 2),
            ("preload.py", "await_freed", "monotonic", 5),
            ("preload.py", "record_launch", "time", 1),
            ("preload.py", "_spawn_daemon", "strftime", 1),
            ("session.py", "change_weights", "monotonic", 2),
            ("preload.py", "stop_daemon", "monotonic", 4),
            ("transport.py", "__init__", "monotonic", 3),
            ("transport.py", "__init__", "perf_counter", 2),
            ("transport.py", "__init__", "time", 1),
            ("transport.py", "_answered", "monotonic", 2),
            ("transport.py", "_handle", "monotonic", 2),
            ("transport.py", "_hold", "monotonic", 1),
            ("transport.py", "_idle_for", "monotonic", 1),
            ("transport.py", "set_state", "time", 1),
            ("transport.py", "_use", "monotonic", 1),
            ("transport.py", "watch", "monotonic", 1),
        )
    ),
    *(
        ("atom/kv_transfer/offload/mooncake_store/async_lookup.py", scope,
         "time.monotonic", "K9", _ASYNC_RENEW, n)
        for scope, n in (("renew_async", 2), ("arm", 1), ("_run", 1))
    ),
    *(
        ("atom/kv_transfer/offload/load_wait.py", scope, "time.monotonic", "K9", _STEP_HOOK, n)
        for scope, n in (
            ("__init__", 1), ("_collect_answer_after", 1), ("_fetch_fresh_answer", 1),
            ("_take_doorbell", 1), ("_wait_for_loads", 2), ("before_schedule", 2),
            ("maybe_log", 1))
    ),
    *(
        ("atom/kv_transfer/pool/umbp/pool.py", scope, f"time.{call}", "K9", _UMBP, n)
        for scope, call, n in (
            ("fetch", "perf_counter", 2), ("fetch_async", "perf_counter", 1),
            ("flush", "monotonic_ns", 1), ("poll_fetches", "perf_counter", 1),
            ("writes_issued", "monotonic_ns", 1))
    ),
    *(
        (f"atom/kv_transfer/offload/umbp_store/{path}", scope, f"time.{call}", "K9",
         _UMBP_STORE, n)
        for path, scope, call, n in (
            ("scheduler.py", "lookup", "perf_counter", 2),
            ("scheduler.py", "lookup", "monotonic", 2),
            ("scheduler.py", "_client_to_ask", "monotonic", 2),
            ("worker.py", "_probe_store", "monotonic", 2))
    ),
    *(
        ("atom/utils/debug_helper/state_checksum.py", scope, "time.perf_counter", "K9",
         _DEBUG_DUMP, 2)
        for scope in ("write_state_checksum", "snapshot")
    ),
    # The V4.1 standalone indexer's width precompile (upstream PR 4117) and a
    # mono runner's AOT kernel preload, both where the real runner is built.
    ("atom/models/deepseek_v41/mono/indexer.py", "_precompile", "time.monotonic",
     "K9", _REPLACED_RUNNER, 2),
    *(
        ("atom/mono/runtime/aot_preload.py", scope, "time.monotonic", "K9",
         _REPLACED_RUNNER, n)
        for scope, n in (("_build_one", 2), ("start", 1), ("_work", 2), ("launchers", 1))
    ),
    ("atom/ec_transfer/mooncake.py", "__init__", "time.monotonic", "K9",
     ("the lease clock of an encoder-only instance's image-embedding pool, which "
      "loads its vision modules on a GPU; a simulated run starts no such instance"), 1),
    ("atom/rollout/rdma_weight_receiver.py", "receive_weight_stream", "time.perf_counter",
     "K9", "times the rollout runner's RDMA weight stream, which a simulated runner refuses", 2),
    ("atom/models/deepseek_v41/mono/hi_contract.py", "main", "time.time", "K9",
     "a check of the mono runner's programs run by hand, outside any run", 2),
    ("atom/models/deepseek_v41/mono/hi_runner.py", "__init__", "time.time",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/models/deepseek_v41/mono/hi_runner.py", "_check_host_shard", "time.time",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/models/deepseek_v41/mono/gfx1250/debug.py", "mark", "time.perf_counter",
     "K9", _REPLACED_RUNNER, 1),
    ("atom/models/deepseek_v41/mono/gfx1250/inputs.py", "_hm", "time.perf_counter",
     "K9", _REPLACED_RUNNER, 1),
    ("atom/models/deepseek_v41/mono/gfx1250/runner.py", "__init__", "time.perf_counter",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/models/deepseek_v41/mono/weight_refresh.py", "rebuild", "time.perf_counter",
     "K9", _REPLACED_RUNNER, 2),
    ("atom/model_ops/eplb.py", "plan", "time.perf_counter", "K9", _EPLB, 2),
    ("atom/model_ops/eplb.py", "_migrate", "time.perf_counter", "K9", _EPLB, 2),
    ("atom/model_ops/eplb_swap.py", "plan", "time.perf_counter", "K9", _EPLB, 2),
    ("atom/structured_output/validation.py", "_prepare", "time.monotonic", "K8", (
        "the 60 s bound on structured-output admission's worker grammar "
        "preflight; a simulated run does not model structured output"), 3),
    ("atom/rollout/weight_sync.py", "load_weights_via_ipc", "time.time",
     "K9", "pushes real weights to the GPU, which a simulated run never holds", 2),
    ("atom/utils/__init__.py", "shutdown_all_processes", "time.monotonic",
     "K9", "the process shutdown grace period, after the simulated window", 2),
    ("atom/utils/backends.py", "compile", "time.time", "K9", _COMPILE, 3),
    ("atom/utils/backends.py", "__call__", "time.time", "K9", _COMPILE, 1),
    ("compass/core/loop.py", "select", "time.monotonic", "K9",
     "times a stall's diagnostic in wall seconds; the LP clock stands still", 1),
    ("compass/core/loop.py", "_flush_writes", "time.monotonic", "K9",
     "times the unsent-bytes diagnostic in wall seconds; no LP time passes", 2),
    *(
        ("compass/core/runtime.py", scope, "time.monotonic", "K9", _RUN_ENDED, 1)
        for scope in ("_step_through", "served_clock")
    ),
    *(
        ("compass/core/time_shim.py", f"read_{call}", f"time.{call}", "K9", _SHIM, 1)
        for name in ("time", "monotonic", "perf_counter")
        for call in (name, f"{name}_ns")
    ),
    *(
        ("compass/core/datetime_shim.py", call, f"datetime.datetime.{call}", "K9", _SHIM, 1)
        for call in ("now", "today", "utcnow")
    ),
    ("compass/core/recording.py", "on_request", "time.monotonic", "K9", _WALL, 3),
    ("compass/core/recording.py", "wall", "time.monotonic", "K9", _WALL, 1),
    ("atom/utils/decorators.py", "start_monitoring_torch_compile", "time.time",
     "K9", _COMPILE, 1),
    ("atom/utils/gc_utils.py", "_log", "time.perf_counter", "K9", _LOG_ONLY, 2),
)
# fmt: on
ALLOW_SITES: dict[tuple[str, str, str], tuple[str, str, int]] = {
    (path, scope, call): (kind, why, count)
    for path, scope, call, kind, why, count in _KEPT_REAL
}
