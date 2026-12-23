# ATOM's Compass hooks

A simulated ATOM run takes its clock reads, ZMQ sockets and pollers from the
run's own through `compass.core.hooks.install`, which rebinds the globals of
the modules `clock_modules.py` lists (`CLOCK_MODULES`) when a run's process
starts (`run`'s `frontend`, `engine` and `tokenizer`). A real run installs
nothing. `python -m compass.tools.clock_scan atom --adapter atom` reports
every real clock read outside that list and its allow-lists.

What stays a call in ATOM's source is what carries more than a clock read.

| Hook | ATOM site | What it carries |
|---|---|---|
| `--compass-run`, `--compass-clock-endpoint` | `atom/entrypoints/openai/api_server.py` `main` | the run file and the clock authority's endpoint (`ATOM_COMPASS_RUN`, `ATOM_COMPASS_CLOCK_ENDPOINT`) |
| `run.frontend` | `atom/model_engine/llm_engine.py` `LLMEngine._start` | the frontend LP, its checks of the deployment against the run file, the clock authority when co-hosted, the LP servers it starts |
| `run.engine`, `run.engine_loop` | `atom/model_engine/engine_core.py` `run_engine` (each process main) | the engine LP and its runner, the step loop's charges and hand-in |
| `run.tokenizer` | `api_server.py` `main` | the tokenizer's host law, charged to the clock |
| `run.frontend_done` | `api_server.py` `_serve` | the run's end after the server stops |
| `run.answers_early`, `producer_engine_id`, `early_answer_address` | `api_server.py` `_early_handoff_connector`, `_early_handoff_endpoint`, `_early_answers` | the simulated prefill's early answer in a prefill-decode run |
| `clock.installed` with `compass_loop` (`CompassEventLoop`, `HttpChannel`) and `carriers.tracestate_stamp` | `api_server.py` `_loop_impl`, `_served_app` | the frontend's event loop on the LP clock, and each request's arrival stamp |
| `clock.relay_queue`, `clock.name_endpoints` | `engine_core.py` `EngineCore.__init__`; `atom/model_engine/engine_core_mgr.py` `__init__`, `_connect_proc` | the engine's output relay, and each channel's endpoint in the run's table |
| `clock.idle` | `engine_core.py` `busy_loop`; `atom/model_engine/pp_engine_core.py` `_head_busy_loop`, `_downstream_busy_loop` | the engine's idle point, where it waits for its next arrival on the LP clock |
| `clock.installed` | `engine_core.py` `_wait_for_input`; `atom/kv_transfer/offload/mp/deployment.py` `_make_scheduler_adapter` | a simulated engine waits at `clock.idle`; the lmcache MP adapter on the clock |
| `clock.reply_queue`, `clock.charge` | `atom/model_engine/async_proc.py` `__init__`, `call_func` | the runner's replies and the priced step time they carry |
| `clock.wait_output` | `engine_core_mgr.py` `get_output` | the frontend's wait for engine output on the LP clock |
| `clock.finish` | `llm_engine.py` `close` | the frontend LP's end |
| `clock.sleep` | `atom/kv_transfer/offload/mp/lookup.py` `lookup` | a lookup poll's wait as the clock owner's idle point |
| the `compass` connector | `atom/kv_transfer/disaggregation/factory.py` | the simulated KV transfer, registered in ATOM's connector factory |
| the Compass runner qualnames | `atom/config.py` `RAPIDSERVE_RUNNERS` | the simulated RapidServe runner and the memory-reading one |

A recorded real server's gRPC Session stamps need no call in ATOM's source:
`run.tokenizer` (`_record_host`) replaces
`atom/entrypoints/grpc/server.py` `start_grpc_server` with a start that, under
the same record, has `run/grpc_stamps.py` patch the server's
`AtomEngineServicer`, `Sessions`, `Session` and codec functions to stamp each
stage of a Session call into ``steps/grpc.stamps``. A real run without a
record, and a simulated run, patch nothing.

Two adapter functions call `hooks.install` with modules outside
`CLOCK_MODULES`, because they hold only under a condition the list cannot
state:

- `run/state_clock.py` `install`: the KV state tier's reads (`STATE_CLOCK_READS`),
  when `kv/lmcache_offload.py` builds a state tier. `StateOffloadIndex` also
  serves an engine that offloads KV without one, whose reads stay real.
- `kv/mooncake_store.py` `substitute`: the kv_store scheduler's `time`, under
  `COMPASS_STORE_LP_CLOCK=1` only.
