# vLLM hook points

Every hook Compass holds in vLLM v0.35.0. Each reaches vLLM through vLLM's own
plugin groups, its arguments and environment, a module global or a class
attribute; none edits vLLM's source. The two `measure` rows hold in a measuring
start on real devices, with no run. The last row is the one change on the fork
`jgong5/vllm` branch `compass`: it is for a run on real devices, and no hook
needs it.

| Hook | vLLM site | What it carries |
|---|---|---|
| `vllm.general_plugins` entry `compass` | `vllm/plugins/__init__.py` `load_general_plugins`, called in every process vLLM starts | `plugin.general`: `compass.core.hooks.install(CLOCK_MODULES)` |
| `vllm.platform_plugins` entry `compass` | `vllm/platforms/__init__.py` `resolve_current_platform_cls_qualname` | `plugin.platform`: under a run, `plugin.Platform`, the ROCm platform answering the run's device, whose TP group communicator is vLLM's base one, on the group's CPU group, and which sets no device |
| `backends["amd"].driver.is_active` in `triton.backends` | `vllm/triton_utils/importing.py`, which sets `HAS_TRITON` from it once, at import | `plugin._triton_amd_active`: under a run, Triton's AMD driver active before vLLM's ROCm platform is imported, so vLLM's own search picks the attention backend it picks on the device |
| `time`, `monotonic`, `perf_counter` globals | each module `CLOCK_MODULES` lists with them | the run's clock |
| `datetime` global, the module or its `datetime` class | `vllm/snapshot/runtime.py`, `vllm/usage/usage_lib.py` | the run's clock for `datetime.now`, `utcnow` and `today`: a snapshot manifest's `created_at`, a usage report's timestamp |
| `zmq` global | `vllm/v1/engine/core.py`, `coordinator.py`, `core_client.py` | the engine core's, the coordinator's and the client's sockets; in `coordinator.py`, `plugin._CoordinatorZmq`, whose `Poller` starts the coordinator's run and polls on its LP clock |
| `uvloop.Loop` | `vllm/entrypoints/cli/serve.py`: `uvloop.run(run_server(args))`, whose `new_event_loop` builds a `Loop` and whose runner checks for one, both read at the call | the API server's event loop |
| `VLLM_WORKER_MULTIPROC_METHOD=spawn` | set in the API server's environment as `vllm serve` dispatches | an engine core spawned, not forked, so it installs its own runtime |
| `ServeSubcommand.cmd` | `vllm/entrypoints/cli/serve.py`, the `vllm serve` subcommand | the API server's LP runtime and the hooks below it, installed as `vllm serve` dispatches |
| `app.init_entrypoints_middleware` | `vllm/entrypoints/launchers/app.py`, a module global `build_app` reads at the call | the HTTP channel's middleware on the app, added before the app builds its middleware stack |
| `entry.serve_http` | `vllm/entrypoints/launchers/api_server/entry.py`, the module global the API server awaits once its startup is done | the `tokenizer` term checked against the renderer's tokenizer and the frontend station's width set to `renderer_num_workers`, then each engine core's `compass_start_run` utility called, then the frontend LP's run start |
| `EngineCoreProc.compass_start_run` | `vllm/v1/engine/core.py`, a utility set on the class, called by name over the engine core's input socket | the engine LP's run start at the input queue's next get |
| `_SwappableExecutor.submit` | `vllm/renderers/base.py`, the renderer's pool | the renderer's jobs on the API server loop's executor, timed on the frontend LP's clock |
| `BaseRenderer._tokenize_prompt`, `BaseHfRenderer._tokenize_prompt` | `vllm/renderers/base.py` and `hf.py`, class attributes `_tokenize_text_prompt` calls through the renderer; `HfRenderer` resolves the second, which calls no `super()` | under a `tokenizer` term, each prompt encode charged the `encode` price over its ids |
| `BaseRenderer._decode` | `vllm/renderers/base.py`, a class attribute the renderer binds into its decode job at construction | under a `tokenizer` term, each decode charged the `decode` price |
| `hf.safe_apply_chat_template` | `vllm/renderers/hf.py`, a module global `HfRenderer.__init__` binds into its template job | under a `tokenizer` term, a template rendered to ids charged the `encode` price over them |
| `core_client.get_engine_zmq_bind_addresses` | `vllm/v1/engine/core_client.py`, a module global | the API server's request ROUTER and output PULL, each named as every DP rank's engine channel |
| `AsyncMPClient._call_utility_async` | `vllm/v1/engine/core_client.py`, every utility call the API server awaits | `plugin._answered`: an error once an engine core dies; vLLM leaves the call unanswered |
| `EngineCoreProc.process_input_sockets` | `vllm/v1/engine/core.py`, the engine core's input thread | the engine's endpoints named, and its output queue the run's relay queue, which under a DP coordinator sends the request counts on `stats#dp<r>` |
| `EngineCoreProc.process_output_sockets` | `vllm/v1/engine/core.py`, the engine core's output thread | waits for that relay queue before it reads |
| `EngineCoreProc.run_busy_loop` | `vllm/v1/engine/core.py` | the input queue's empty get as the engine LP's idle point, the executor's `execute_model` and `sample_tokens` wrapped (`plugin._charge`) so each step is charged once on the engine LP's clock; on a prefill-decode run, also the KV reads a decode step waits for, their `kv_read_done` notices, and on prefill the sent requests those notices name |
| `KVConnectorFactory._registry["MoRIIOConnector"]` | `vllm/distributed/kv_transfer/kv_connector/factory.py` | on a prefill-decode run, `kv.standin`: vLLM's own connector and scheduler half, with no worker half; it adds the prefill's DP rank to `kv_transfer_params` and frees sent blocks in the order their requests finished |
| `time` global | `vllm/v1/engine/core.py`, on a prefill-decode run | `plugin._CoreTime`: the clock hooks' `time`, with a `sleep` that runs on the engine LP's clock; an engine core that holds only sent blocks sleeps between its looks for a notice |
| `COMPASS_VLLM_PD_SIDE` | set in the API server's environment as `vllm serve` dispatches, from `--kv-transfer-config`'s `kv_role` | the server's side, `P` or `D`, read by every process it starts to name its LPs; what the side cannot serve is refused there, before the model loads |
| `sys.modules["aiter.ops.triton.unified_attention"]` | `vllm/v1/attention/backends/rocm_aiter_unified_attn.py`, the attention backend vLLM picks where a KV connector is set | an empty module where none is imported yet: the kernel's import reads the device, and no step runs it |
| `--worker-cls compass.engines.vllm.runner.Worker` | vLLM's own argument, `ParallelConfig.worker_cls` | the meta build, the KV cache size from the readings, each step priced and charged on the engine LP's clock |
| `extensible_kv_cache_unsupported_reason` on that worker | `vllm/v1/engine/core.py`, asked of every worker where the extensible KV cache is on | None: the simulated worker backs that cache; a reason returned would have vLLM turn it off |
| `compile_or_warm_up_model` and `extend_kv_cache` on that worker | `vllm/v1/engine/core.py`, called of every worker as the engine core starts, the second where the extensible KV cache is on | no warmup: the blocks vLLM's `measure_kv_cache_bytes` gives that cache over the readings; nothing grows |
| `extensible_kv_cache.ExtensibleTensor` | `vllm/v1/worker/extensible_kv_cache.py`, a module global `ExtensibleKVCache` builds its buffer from, set by `runner.Worker` | a stand-in with the readings' granularity and no device memory |
| `--worker-cls compass.engines.vllm.measure.Worker` | vLLM's own argument, `ParallelConfig.worker_cls` | vLLM's GPU worker, writing its rank's memory readings once `determine_available_memory` returns, or `compile_or_warm_up_model` under the extensible KV cache |
| `gpu_worker.maybe_rocm_profiling_fallback` | `vllm/v1/worker/gpu_worker.py`, a module global `determine_available_memory` calls, wrapped by `measure.Worker` for that call | the memory profile vLLM sized the KV cache from, and whether its ROCm fallback replaced it |
| `extensible_kv_cache.measure_kv_cache_bytes` | `vllm/v1/worker/extensible_kv_cache.py`, a module global `measure_kv_cache_blocks` calls, wrapped by `measure.Worker` for the warmup | the memory vLLM sized the extensible KV cache from |
| `serve.run_multi_api_server` | `vllm/entrypoints/cli/serve.py`, a module global `ServeSubcommand.cmd` calls at `--api-server-count` above 1 | refused: the topology declares one API server |
| `DPCoordinator.__init__` | `vllm/v1/engine/coordinator.py`, built by the API server at `data_parallel_size` 2 and above | a MoE model's wave coordination refused, and the coordinator's publish endpoint named as the `stats` and `subscribe` channels |
| `DPCoordinatorProc.run_coordinator` | `vllm/v1/engine/coordinator.py`, the static method the coordinator process runs | `plugin._coordinator`: the clock hooks and the `coordinator` LP runtime, its endpoints named, then vLLM's coordinator |
| `MoRIIOConnector._offset_dense_dp_ports`, on the fork | `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py`, called as a connector is built | each DP rank of a dense model gets its own handshake and notify ports, so a server at `data_parallel_size` 2 starts and its `kv_transfer_params` name the rank that holds the blocks; a simulated run binds neither port |
