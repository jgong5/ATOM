# SGLang hook points

Every hook Compass holds in SGLang v1.0.0. The hooks reach SGLang through its
plugin groups, a module global, or SGLang's hook registry
(`sglang.srt.plugins.hook_registry.HookRegistry`), which `plugin.general`
registers with.

| Hook | SGLang site | What it carries |
|---|---|---|
| `sglang.srt.plugins` entry `compass` | `sglang/srt/plugins/__init__.py` `load_plugins`, called as each process starts: `launch_server.py`, `cli/serve.py`, `srt/entrypoints/engine.py`, and the scheduler, detokenizer and DP controller process entries | `plugin.general`: `compass.core.hooks.install(CLOCK_MODULES)` |
| `time`, `monotonic`, `perf_counter` globals and their aliases | each module `CLOCK_MODULES` lists with them; `req_time_stats.real_time` and `monotonic_time` are rebound in it and in each module that imports them | the run's clock |
| `datetime` global, the module or its `datetime` class | `srt/entrypoints/ollama/serving.py`, `srt/entrypoints/v1_loads.py` | the run's clock for `datetime.now`, `utcnow` and `today`: an Ollama reply's `created_at`, `/v1/loads`'s `timestamp` |
| `zmq` global | `srt/managers/tokenizer_manager.py`, `detokenizer_manager.py`, `data_parallel_controller.py`, `scheduler_components/ipc_channels.py`, `scheduler_components/idle_sleeper.py` | the tokenizer's, detokenizer's, DP controller's and schedulers' sockets, and the idle scheduler's poller |
| `uvloop.Loop` | `srt/entrypoints/http_server.py`: uvicorn's `loop="uvloop"` takes `uvloop.new_event_loop`, which builds a `Loop`; `uvloop.run`, which builds one and checks for one; and the `uvloop.EventLoopPolicy` set at import, whose factory is `new_event_loop`. Each reads `Loop` at the call | the HTTP server's event loop |
| `sglang.srt.platforms` entry `compass` | `sglang/srt/platforms/__init__.py` `_resolve_platform`, as `current_platform` is first read | `plugin.platform`: under a run, `plugin.Platform`, the device name and memory of the run's machine spec, its tensors on the host |
| `io_struct._USE_PICKLE_IPC` global | `srt/managers/io_struct.py` `sock_send`, `sock_recv` and their async forms | set False: msgpack frames, which go through each channel's stamped send |
| `io_struct.sock_recv` (`HookRegistry`, replace) | `srt/managers/io_struct.py`, and each module that imports it | a non-blocking read of a channel's socket with no released frame raises `zmq.Again` |
| `http_server._freeze_gc_after_server_warmup` (replace) | `srt/entrypoints/http_server.py` `_wait_and_warmup` | nothing: the server's own GC freeze is no request of the run's traffic |
| `http_server._setup_and_run_http_server` (around) | `srt/entrypoints/http_server.py` `launch_server`, `srt/ray/http_server.py` `launch_server` | `plugin._serve`: once the HTTP server returns, which under a run is after the run's end, the watchdog passed as its `subprocess_watchdog` argument stops, as `TokenizerManager.sigterm_watchdog` stops it; otherwise `launch_server.py`'s `kill_process_tree` kills the schedulers under it and it answers with SIGQUIT. A server without that argument, or passed `None`, is refused before it runs |
| `bootstrap._bind_threads_if_cpu` (replace) | `srt/distributed/bootstrap.py` `init_parallel_runtime` | nothing: SGLang binds threads only where the device is `cpu`, so the GPU serve a run models binds none; only `Platform.device_type` would make this one bind |
| `Scheduler.__init__`, `DetokenizerManager.__init__`, `DataParallelController.__init__` (around) | `srt/managers/scheduler.py`, `detokenizer_manager.py`, `data_parallel_controller.py` | the LP's runtime, installed before the manager opens its sockets; the run started once they are open. A scheduler past TP rank 0 installs none: it joins its rank 0's LP. The DP controller's hook, before it installs any, refuses a dispatch method the run's channels do not carry (`plugin.check_dispatch`: `topology.check_dispatch(get_parallel().load_balance_method)`) |
| `DataParallelController.event_loop` (replace) | `srt/managers/data_parallel_controller.py` | SGLang's loop with an idle point on the controller LP's clock before each drain |
| `TokenizerManager.__init__` (around) | `srt/managers/tokenizer_manager.py` | the frontend's runtime and the event loop's parts (`compass.core.loop.register`): the API server's request jobs (`REQUEST_JOBS`) and the shutdown watchdog's timer that keeps no run alive (`DAEMON_TIMERS`); the HTTP channel middleware; the refusal without `--skip-server-warmup` |
| `Scheduler.init_tp_model_worker` (replace) | `srt/managers/scheduler.py` | `runner.Worker`, whose model runner is `runner.Runner` |
| `Scheduler.on_idle` (around) | `srt/managers/scheduler.py` | an idle pass waits on the scheduler LP's clock; a scheduler past TP rank 0 holds none and waits on its rank 0's broadcast |
