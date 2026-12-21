# SGLang hook points

Every hook Compass holds in SGLang v1.0.0. The hooks reach SGLang through its
plugin group or a module global.

| Hook | SGLang site | What it carries |
|---|---|---|
| `sglang.srt.plugins` entry `compass` | `sglang/srt/plugins/__init__.py` `load_plugins`, called as each process starts: `launch_server.py`, `cli/serve.py`, `srt/entrypoints/engine.py`, and the scheduler, detokenizer and DP controller process entries | `plugin.general`: `compass.core.hooks.install(CLOCK_MODULES)` |
| `time`, `monotonic`, `perf_counter` globals and their aliases | each module `CLOCK_MODULES` lists with them; `req_time_stats.real_time` and `monotonic_time` are rebound in it and in each module that imports them | the run's clock |
| `zmq` global | `srt/managers/tokenizer_manager.py`, `detokenizer_manager.py`, `data_parallel_controller.py`, `scheduler_components/ipc_channels.py`, `scheduler_components/idle_sleeper.py` | the tokenizer's, detokenizer's, DP controller's and schedulers' sockets, and the idle scheduler's poller |
| `uvloop.Loop` | `srt/entrypoints/http_server.py`: uvicorn's `loop="uvloop"` takes `uvloop.new_event_loop`, which builds a `Loop`; `uvloop.run`, which builds one and checks for one; and the `uvloop.EventLoopPolicy` set at import, whose factory is `new_event_loop`. Each reads `Loop` at the call | the HTTP server's event loop |
| `HookRegistry` BEFORE hook on `DataParallelController.__init__`, registered by `plugin.general` | `srt/plugins/__init__.py` `apply_hooks`, after `load_plugins` in each process | `plugin.check_dispatch`: `topology.check_dispatch(get_parallel().load_balance_method)` |
