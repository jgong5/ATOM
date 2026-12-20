# vLLM hook points

Every hook Compass holds in vLLM v0.35.0. Each reaches vLLM through vLLM's own
plugin groups or a module global; none edits vLLM's source, and the fork
`jgong5/vllm` branch `compass` holds no change for them.

| Hook | vLLM site | What it carries |
|---|---|---|
| `vllm.general_plugins` entry `compass` | `vllm/plugins/__init__.py` `load_general_plugins`, called in every process vLLM starts | `plugin.general`: `compass.core.hooks.install(CLOCK_MODULES)` |
| `vllm.platform_plugins` entry `compass` | `vllm/platforms/__init__.py` `resolve_current_platform_cls_qualname` | `plugin.platform`: under a run, `plugin.Platform`, the ROCm platform answering the run's device |
| `time`, `monotonic`, `perf_counter` globals | each module `CLOCK_MODULES` lists with them | the run's clock |
| `zmq` global | `vllm/v1/engine/core.py`, `coordinator.py`, `core_client.py` | the engine core's, the coordinator's and the client's sockets |
| `uvloop.Loop` | `vllm/entrypoints/cli/serve.py`: `uvloop.run(run_server(args))`, whose `new_event_loop` builds a `Loop` and whose runner checks for one, both read at the call | the API server's event loop |
