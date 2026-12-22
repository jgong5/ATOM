# vLLM hook points

Every hook Compass holds in vLLM v0.35.0. Each reaches vLLM through vLLM's own
plugin groups, its arguments and environment, a module global or a class
attribute; none edits vLLM's source, and the fork
`jgong5/vllm` branch `compass` holds no change for them.

| Hook | vLLM site | What it carries |
|---|---|---|
| `vllm.general_plugins` entry `compass` | `vllm/plugins/__init__.py` `load_general_plugins`, called in every process vLLM starts | `plugin.general`: `compass.core.hooks.install(CLOCK_MODULES)` |
| `vllm.platform_plugins` entry `compass` | `vllm/platforms/__init__.py` `resolve_current_platform_cls_qualname` | `plugin.platform`: under a run, `plugin.Platform`, the ROCm platform answering the run's device |
| `time`, `monotonic`, `perf_counter` globals | each module `CLOCK_MODULES` lists with them | the run's clock |
| `zmq` global | `vllm/v1/engine/core.py`, `coordinator.py`, `core_client.py` | the engine core's, the coordinator's and the client's sockets |
| `uvloop.Loop` | `vllm/entrypoints/cli/serve.py`: `uvloop.run(run_server(args))`, whose `new_event_loop` builds a `Loop` and whose runner checks for one, both read at the call | the API server's event loop |
| `VLLM_WORKER_MULTIPROC_METHOD=spawn` | set in the API server's environment as `vllm serve` dispatches | an engine core spawned, not forked, so it installs its own runtime |
| `ServeSubcommand.cmd` | `vllm/entrypoints/cli/serve.py`, the `vllm serve` subcommand | the API server's LP runtime and the hooks below it, installed as `vllm serve` dispatches |
| `app.init_entrypoints_middleware` | `vllm/entrypoints/launchers/app.py`, a module global `build_app` reads at the call | the HTTP channel's middleware on the app, added before the app builds its middleware stack |
| `EngineCoreClient.make_async_mp_client` | `vllm/v1/engine/core_client.py`, the static method `AsyncLLM` builds its engine client with | the frontend LP's run start, once the client is built |
| `_SwappableExecutor.submit` | `vllm/renderers/base.py`, the renderer's pool | the renderer's jobs on the API server loop's executor, timed on the frontend LP's clock |
| `core_client.get_engine_zmq_bind_addresses` | `vllm/v1/engine/core_client.py`, a module global | the API server's request and output endpoints, named as the engine channels |
| `EngineCoreProc.process_input_sockets` | `vllm/v1/engine/core.py`, the engine core's input thread | the engine's endpoints named, and its output queue the run's relay queue |
| `EngineCoreProc.process_output_sockets` | `vllm/v1/engine/core.py`, the engine core's output thread | waits for that relay queue before it reads |
| `EngineCoreProc.run_busy_loop` | `vllm/v1/engine/core.py` | the input queue's empty get as the engine LP's idle point, and the engine LP's run start |
| `--worker-cls compass.engines.vllm.runner.Worker` | vLLM's own argument, `ParallelConfig.worker_cls` | the meta build, the KV cache size from the readings, each step priced and charged on the engine LP's clock |
