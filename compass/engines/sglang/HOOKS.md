# SGLang hook points

Every hook Compass holds in SGLang v1.0.0. The hooks reach SGLang through its
plugin group or a module global. Two reads in SGLang's source change in the fork
`jgong5/sglang` branch `compass`, listed last, so that a hooked module keeps them
real.

| Hook | SGLang site | What it carries |
|---|---|---|
| `sglang.srt.plugins` entry `compass` | `sglang/srt/plugins/__init__.py` `load_plugins`, called as each process starts: `launch_server.py`, `cli/serve.py`, `srt/entrypoints/engine.py`, and the scheduler, detokenizer and DP controller process entries | `plugin.general`: `compass.core.hooks.install(CLOCK_MODULES)` |
| `time`, `monotonic`, `perf_counter` globals and their aliases | each module `CLOCK_MODULES` lists with them; `req_time_stats.real_time` and `monotonic_time` are rebound in it and in each module that imports them | the run's clock |
| `zmq` global | `srt/managers/tokenizer_manager.py`, `detokenizer_manager.py`, `data_parallel_controller.py`, `scheduler_components/ipc_channels.py`, `scheduler_components/idle_sleeper.py` | the tokenizer's, detokenizer's, DP controller's and schedulers' sockets, and the idle scheduler's poller |
| `uvloop.Loop` | `srt/entrypoints/http_server.py`: uvicorn's `loop="uvloop"` takes `uvloop.new_event_loop`, which builds a `Loop`; `uvloop.run`, which builds one and checks for one; and the `uvloop.EventLoopPolicy` set at import, whose factory is `new_event_loop`. Each reads `Loop` at the call | the HTTP server's event loop |
| fork: `from time import monotonic_ns` | `sglang/srt/managers/scheduler.py`, the import at line 28 and the four reads in `ingest_requests`, `_on_step_launch`, `on_idle` and `_record_scheduler_state_for_paused_engine` | the scheduler's active-time accounting stays real, read beside its hooked `time`, whose shim has no `monotonic_ns` |
| fork: `from time import time_ns` | `sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py`, the import at line 12 and the read in `_synth_backup_trace_id` | a trace id's stamp stays real, read beside its hooked `time`, whose shim has no `time_ns` |
