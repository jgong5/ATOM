# What a what-if change costs in Compass, and how to set it

Checked at `feature/atomcompass_new` @65eb826a54 (2026-12-20), which holds ROCm/ATOM `main` through cb55b491b
(#5048). Paths are this repository's; a name marked as an open PR or a branch build is not at the head. If the
head has moved, diff `compass/engines/atom/run/step_grid.py` (`keyed`, `keyed_env`),
`compass/engines/atom/run/mono_plan.py` (`keyed_entry`, `refusal`), the refusals it calls
(`atom/models/deepseek_v41/mono/config.py`, `atom/models/deepseek_v41/mono/hi_gate.py`,
`atom/mono/runtime/deployment.py`), `compass/engines/atom/run/memory.py` (`key_fields`),
`compass/pricing/step/step_grid_plan.py` (`UNKEYED`) and `atom/benchmarks/results/metadata.py`
(`PERFORMANCE_KEYS`) against 65eb826a54 before you quote a tier from this file. Section 10 states no commit: check
it against the head through the symbols it cites. Where this file and the code disagree, the code wins.

## 1. What a run reads, and what keys each

Compass replaces only ATOM's forward pass. The scheduler, KV block manager, prefix cache, API server and
router run as real ATOM code on a simulated clock. A configuration change therefore reaches a result in one
of two ways:
- **as real code**: scheduler, admission, chunking, prefix cache, DP placement, router policies. Changing them
  needs no GPU work, and the simulation runs the new decisions;
- **through a priced input**: step laws (or the roofline), host laws, memory readings, the KV link file, the
  Store entry, the acceptance rates. A change that moves what a forward costs is only as good as the input
  that prices it.

Under **step linear laws** a run loads these keyed inputs:

| Input | Keyed by | Code |
|---|---|---|
| step linear law | model, engine config = `keyed(config)`, ATOM digest, form and fit, platform (device, ROCm/AITER/RCCL stack, PTL, torch) | `compass/cost/artifacts/keys.py`, `compass/engines/atom/run/step_grid.py` `keyed` |
| host laws | host CPU, ATOM digest, model, `keyed(config)` | `compass/engines/atom/run/__init__.py` `host_key` |
| memory readings | model, layout (dp/pp/pcp/tp widths, EP, DP attention, DCP), `keyed(config)` plus `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`, the resolved `index_cache_dtype`, any KV offload connector, `enable_rapidserve`; platform; ATOM source as a condition | `compass/engines/atom/run/memory.py` `key_fields` |

`keyed(config)` always holds `kv_cache_block_size`, `kv_cache_dtype`, `quantization` (a hash of the quant
config), `tensor_parallel_size`, `data_parallel_size`, `enable_dp_attention`, `enable_expert_parallel`,
`enable_tbo`, `enable_tbo_decode`, the CUDA-graph ladder (`[]` under `--enforce-eager`) and `env`. It holds
these only where they apply: the speculative method and K, a draft model whose config differs from the
target's, PP width with each stage's layer span, `mori_imports: false`, DCP width above 1 with the
`dcp_config` knobs, PCP width above 1, `disable_custom_all_reduce` above one rank,
`hf_overrides`, `indexer_dcp_only` (MiniMax-M3's indexer context
parallelism, `ATOM_M3_INDEXER_CP`), DeepSeek-V4.1's mono-decode entry (below), the compilation `--level` off 3,
and, off their defaults, `moe_backend`, `moe_all2all_backend`, `eplb_enable`,
`enable_decoder_swa_bounded_replay`, `index_cache_dtype` (where it differs from the KV dtype) and
`sequence_parallel_size`.

DeepSeek-V4.1's mono-decode entry (`compass/engines/atom/run/mono_plan.py` `keyed_entry`) is keyed only where
ATOM's mono decode serves the deployment, alone (`mono_plan.refusal` names no refusal) or beside the hi
monokernels (it names `HI`): its poll spacing (`ATOM_MONO_POLL_SLEEP_UNITS`; unset, 16 beside a KV
connector and 4 without one), under TP whether aiter's custom all-gather is on (`ATOM_USE_CUSTOM_ALL_GATHER`),
a DSpark draft's fp8 KV (`--dspark-config` `draft_kv_dtype`), and `hi` where the hi monokernels serve the verifies of up to 8 requests and mono the other
decodes (`ATOM_DSV41_MONO_HI`, on by default on MI355X at TP2, TP4 or TP8 without DP attention, with a bf16 KV
cache, an fp4 index cache, DSpark and no KV connector), so switching them with `ATOM_DSV41_MONO_HI` there moves
the key.

On V4.1, then, a setting those refusals read moves the key wherever it starts or stops mono, whether or not a
list below holds it. The refusals are `config_refusal` and `atom_refusal` in
`atom/models/deepseek_v41/mono/config.py` and `refusal` in `atom/models/deepseek_v41/mono/hi_gate.py`; the
settings they read that no other field of the key holds:
- under `--enable-eplb`, redundant experts above 0 (`--eplb-config` `num_redundant_experts`) and
  `ATOM_EPLB_DECODE_STATS=1` stop mono;
- `ATOM_DSV41_SIDE_STREAMS` above 0 stops mono and the hi monokernels alike;
- a KV connector, an offload tier on one server among them (a P/D side already holds one), stops the hi
  monokernels, so mono serves every decode, and where mono serves sets its poll spacing to 16 unless
  `ATOM_MONO_POLL_SLEEP_UNITS` is set.

Where the key holds the entry neither before nor after a change, as at DP attention over 4 ranks or with an fp4
KV cache, the change keeps the tier the rest of this file gives it.

`env` (`keyed_env`) holds:
- `PERFORMANCE_KEYS` (`atom/benchmarks/results/metadata.py`), keyed whenever set, at any value:
  `OMP_NUM_THREADS`, `GPU_MAX_HW_QUEUES`, `MORI_SHMEM_HEAP_SIZE`, `AITER_AR_1STAGE_MAX_BYTES/KB`,
  `AITER_BF16_FP8_MOE_BOUND`, `AITER_LOG_LEVEL`, `AITER_QUICK_REDUCE_QUANTIZATION`,
  `AITER_USE_FLYDSL_MOE_SORTING`, `ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION`, `ATOM_FORCE_ATTN_TRITON`,
  `ATOM_USE_TRITON_GEMM/_MOE/_MOE_A4W4/_MOE_DECODE`, `ATOM_MOE_GU_ITLV`, `ATOM_MONO_ENABLE`, `ATOM_NUMA_BIND`,
  `ATOM_DSV41_BENCHMARK_SYNTHETIC`, the profiler switches;
- `READ_OFF_DEFAULT`, keyed where ATOM reads them off their default: `ATOM_TOKEN_GRAPH_SIZES`,
  `ATOM_REPLICATE_VOCAB_EMBED`, `ATOM_FUSE_SHARED_EXPERT`, `ATOM_DISABLE_MORI_EP`,
  `ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4`, `ATOM_V4_UNIFIED_MQA`, `ATOM_PCP_MOE_MERGE`, `ATOM_M3_SP_*`;
- `KERNEL_SWITCHES`: the MiniMax-M3.1 amd-kernel switches (`ATOM_M3_AK_*`, `ATOM_P1_*`, `ATOM_M3_DRAFT_*`, ...),
  keyed where set off their default;
- torch's allocator variables (`PYTORCH_*` of `SIZING`), where off the value they have unset;
- HIP's and HSA's variables (`FAMILIES` of `compass/engines/__init__.py`), such as `HIP_LAUNCH_BLOCKING`, where not as
  ATOM starts a worker with them; not those of its `IDLE_ENV`, nor `HSA_ENABLE_IPC_MODE_LEGACY`;
- `COLLECTIVES`: every `AITER_CUSTOM_*` and `AITER_AR_*` variable, keyed on more than one rank wherever set, at
  aiter's default too;
- RCCL's and torch's variables in `CHOOSING` and `SIZING` (`compass/cost/measure.py`), such as `NCCL_ALGO`, from the
  environment or RCCL's configuration file: keyed on more than one rank, one of `SIZING` only where off the value it
  has unset.
  `NCCL_NET_DISABLE_INTRA` and `RCCL_P2P_NET_DISABLE` off `1` are refused there, not keyed;
- every `AITER_CONFIG_*` tuned-table variable, keyed by the file's content.

**A variable in none of these lists moves no key, unless V4.1's mono entry or refusals read it (above).**
`AITER_LOG_LEVEL` does: set it the same way on every run you compare.

Coverage rules beyond the key:
- A law must hold a decode vector for every rung the configuration schedules: each capture size at or below
  `min(max_num_seqs, max_num_batched_tokens // (1 + K))`, plus `eager` once that bound passes the widest
  captured size (`compass/engines/atom/runner/overrides.py`). Otherwise `--check` prints `stale (coverage)`.
- A step outside a vector's hull is **priced, not refused**, and counted as extrapolated
  (`compass/pricing/step/step_linear.py`).
- `compass advice`'s reuse check (`compass/engines/atom/drive/reuse.py`) refuses a law whose held-out figures
  miss the 5% gate where its records ran at the head's ATOM digest, and asks for a calibration otherwise
  (`atom/compass/design/19_adoption.md`, requirement 4). A side pair's law, one a `pairs/` entry of its store
  names by token, as a side pair's calibration (`scripts/compass/pair/calibrate.sh`) publishes its P/D laws, is
  reused instead: the check reports each figure past 5% and names the entry, since IRSW4's validation stands for
  the gate there. `compass run` and `deploy.sh run` apply no such gate: read the law's figures yourself.
- A P/D prefill side's host laws must hold the `relay` term, which only a record of the side pair times
  (requirement 5): single-server laws do not serve a P/D side, and a run on them charges each relayed request
  nothing for the relay.

Under the **step roofline** nothing is fitted. A step is priced from the modules ATOM builds at the run's layout
and the card's datasheet or probed peaks, with no host time and every hop at its floor. Its only
per-configuration input is the memory readings.

## 2. The tiers

| Tier | Meaning | GPU work before the first simulation |
|---|---|---|
| **free** | no key moves and Compass models the mechanism | none |
| **unpriced** | the run starts, but Compass does not price the change (section 4). A result is not evidence about it | none, but the answer is not there |
| **readings** | only the memory readings' key moves; the laws still answer | one engine start per side configuration: minutes |
| **calibration** | a law's key moves (or a law lacks a rung or the `relay` term) | records and fits: hours. Brings readings with it |
| **refused** | Compass refuses it by name, or deploy/advice cannot express it | none possible on this head |

Rules under laws:
- **calibration**: any change to `keyed(config)` except a ladder cut to a prefix of the law's, DeepSeek-V4.1's
  mono entry included (section 1); another model config.json, ATOM digest (any edit to ATOM's Python), platform
  (device, stack, PTL, torch) or host CPU; a ladder that grows past the law's; aggregated → P/D (relay term).
- **readings**: `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`; a ladder cut to a prefix of the law's
  (lower `max_num_seqs`, a list trimmed from the top); the resolved `index_cache_dtype` (any
  `kv_transfer_config` resolves DeepSeek-V4's indexer to fp8); adding or removing a KV offload connector, unless
  it moves V4.1's mono entry (section 1); `enable_rapidserve`; readings taken at an older ATOM digest. A bounds
  change is a calibration where a `max_num_batched_tokens` changes the prefill token-graph buckets the runner
  records, and where a ladder cut below the batch bound needs an `eager` vector the law lacks (section 9).
- **free**: everything else that Compass models (section 3).

Under the roofline, every keyed or readings change is **readings**; host-side changes are not priced at all.

## 3. Tier table

"laws" and "roofline" are the tier under each backend.

| Parameter or family | laws | roofline | Why / how |
|---|---|---|---|
| Workload: traces, `--agentx`/`--recipe`, duration | free (check extrapolation) | free | No key holds a workload; out-of-hull steps are extrapolated |
| Concurrency | free, extrapolated away from the law's records | free | A law fitted at one concurrency misprices another: decode totals +15% at c=8 under a c=128 law, +44% above 400k context (`scripts/compass/DSV41_MI355.md`). Fit on records either side of C. A space file's `per_concurrency` moves BOUNDS: readings per point |
| SLO | free (advice reranks in seconds) | free | |
| P/D instance counts x, y (same per-side args) | free | free | "x and y move no key" (`scripts/compass/ADVICE.md`); each side's share past its covered load is reported |
| Aggregated → P/D | calibration (relay term) | readings | |
| TP, DP, DP attention, EP | calibration | readings | `keyed`; law transfer across TP width is unchecked (open item T21) |
| DCP width, `--dcp-config` knobs; PCP width | calibration | readings | PCP only by the designed-calibration route |
| PP on a prefill side or a single server | calibration (per-stage laws) | readings | PP accuracy is post-v1 |
| PP on a decode side; PP × DP | refused | refused | `compass/engines/atom/run/__init__.py`; ATOM refuses PP × DP |
| `--sequence-parallel-size` > 1 | refused | refused | |
| Multi-node DP group | refused | unverified | `refuse_unfitted_law` |
| `--enable-tbo` (prefill/all) | calibration | readings (overlap analytical) | DeepSeek-V4.1 refuses decode TBO |
| `--kv-cache-dtype`, `--block-size`, `--index-cache-dtype` (apart from KV dtype) | calibration | readings | ATOM forces block 256 on DeepSeek-V4 and 128 on V4.1 |
| Quantization, checkpoint, `--online_quant_config`, `--hf-overrides` | calibration | readings | quant hash, model digest |
| `--cudagraph-capture-sizes` trimmed to a prefix | readings, while min(max_num_seqs, MNBT // (1+K)) stays within the new top size; otherwise calibration (`stale (coverage)`: the law needs an `eager` vector) | readings | laws accept a prefix (`at_ladder`); readings hold the exact ladder |
| Capture sizes grown, a new top rung | calibration | readings | |
| `--enforce-eager`, `--level` | calibration | readings | |
| `--cudagraph-mode` (FULL vs TR_HYBRID) | **unpriced** where the model takes TR_HYBRID; refused on DeepSeek-V4.1 at level 3 (FULL or eager only; its level is 0 or 3, `atom/models/deepseek_v41/config.py`) | unverified | not in `keyed` |
| `--moe-backend`, `--all2all-backend`, mori presence | calibration | readings (refused if the MoE method is unclassified) | |
| EPLB (`--enable-eplb`) | calibration; simulated without rebalancing (`compass/engines/atom/runner/overrides.py` `eplb_runtime_unbuilt`), DeepSeek-V4.1 included (jgong5/ATOM#4700) | refused (EP + EPLB) | a law fitted under EPLB absorbs it on average |
| `--eplb-config` (redundant experts, policy), `ATOM_EPLB_*` | **unpriced**; on DeepSeek-V4.1 where mono serves, redundant experts 0 → above 0 and `ATOM_EPLB_DECODE_STATS=1` stop it: calibration (section 1) | unpriced; readings where they move V4.1's mono entry | not in `keyed`: R=8 and R=64 share a key, as R=0 does but on V4.1 where mono serves |
| Decoder SWA bounded replay off | calibration | readings | |
| Keyed environment (section 1) | calibration | readings (price moves only if `compass/engines/atom/run/modules.py` reads it) | |
| DeepSeek-V4.1 mono decode: `ATOM_DSV41_MONO_HI` where the hi monokernels can serve; where mono serves, `ATOM_MONO_POLL_SLEEP_UNITS`, under TP `ATOM_USE_CUSTOM_ALL_GATHER`, `--dspark-config` `draft_kv_dtype`, and each setting section 1 lists as starting or stopping mono | calibration | readings | its mono entry in `keyed` (section 1); elsewhere these are unpriced, as `ATOM_DSV41_MONO_INDEXER` is everywhere |
| Other kernel variables (e.g. `ATOM_MORI_FP4_DISPATCH`, `ATOM_PA_FLYDSL`, `ATOM_MEGA_MOE_QUANT`, `ATOM_TBO_PREFILL_MIN_TOKENS`; list in `parallel.md` "Read first") | **unpriced** | unpriced, unless `compass/engines/atom/run/modules.py` reads it | `scripts/compass/PD_CONFIG_SEARCH.md`: hold them at one value across a store's records |
| MoRI high-throughput vs low-latency (`--all2all-backend`) | **unpriced** (both resolve to `mori`; `enable_low_latency` is not keyed) | unpriced | |
| Scheduling environment: prefill delayer (`ATOM_ENABLE_PREFILL_DELAYER`, `ATOM_PREFILL_DECODE_INTERVAL`, `ATOM_PREFILL_DELAYER_*`), short-first prefill order (`ATOM_PREFILL_SHORT_FIRST_*`), `ATOM_DP_LB_REQ_EQUIV`, `ATOM_DP_SESSION_AFFINITY`, prefix-owner DP routing (`ATOM_DP_SESSION_PREFIX_OWNER_*`), `ATOM_DP_IDLE_WHEN_BLOCKED`, a stateful producer's output deferral (`ATOM_PD_PRODUCER_DEFER_OUTPUT`) | free | free | real ATOM code; no key list holds them (section 1) |
| `--max-num-seqs` | readings; calibration if the ladder grows past the law's; needs an `eager` vector once the bound passes the widest size | readings | |
| `--max-num-batched-tokens` | readings; **calibration** where it changes the prefill token-graph buckets the runner records (buckets ≤ the value, on DeepSeek-V4.1, Kimi-K3 outside DP, MiniMax-M3 outside DP/SP/PCP): laws and host laws state their buckets and a run refuses others (`refuse_other_buckets`); under speculation it also bounds the ladder | readings | |
| `--max-model-len` | readings (contexts past the records are extrapolated) | readings | |
| `--gpu-memory-utilization` | free | free | ATOM's own budget arithmetic over the readings |
| `--enable_prefix_caching`, eviction policy | free (a hit-heavy what-if needs high-hit steps in the calibration) | free | `UNKEYED` |
| Chunked prefill, `--long-prefill-token-threshold`, `--scheduler-delay-factor`, `--prefill-admit-policy`, `--dp-load-balance`, `--dp-share-cache-lockstep`, `--disagg-prefill-max-num-seqs` | free | free | real scheduler code |
| `--state-checkpoint-interval-tokens`, `--state-checkpoint-demand` | free | free | |
| `--attn-prefill-chunk-size` | **unpriced** (MLA kernel chunk) | unverified | stated but not modelled |
| `--enable-dynamic-chunking` | refused | refused | only the step stub prices attention-free sweeps |
| `--enable-mixed-prefill-decode` | refused | refused | |
| `--api-server-count` > 1 | **unpriced** (the check passes; one API server a side is simulated) | unpriced | `PD_CONFIG_SEARCH.md` |
| RapidServe | readings; laws unverified | readings | `--disagg-constrained` refused |
| Speculative method, K, draft model | calibration | readings | |
| Acceptance: `--spec-decode-acceptance-length/-rate/-rates`, `--acceptance-record` | free (the result is conditional on it) | free | design topic 14; per-request acceptance spread is lost (TPOT read 10-15% low in a smoke) |
| `--dspark-config` confidence schedule (and the ragged verify it drives) | refused | refused | ATOM refuses it beside forced acceptance, and a simulation needs a stated acceptance |
| Other `--dspark-config` knobs (e.g. `draft_window_state`), `--spec-decode-kv-cache-dtype`, `ATOM_ENABLE_RELAXED_MTP` | **unpriced**; on DeepSeek-V4.1, `draft_kv_dtype` is calibration where mono serves (section 1), and ATOM refuses relaxed MTP and `--spec-decode-kv-cache-dtype` beside its DSpark | **unpriced**; readings where `draft_kv_dtype` moves V4.1's mono entry | not in `keyed` (open item T59) |
| Speculative K on DeepSeek-V4.1 | refused unless 5 ("requires native DSpark with five draft tokens") | refused | the model's own check |
| KV link: `--network` file (latency, bandwidth, derate, NIC bandwidth, link setup), `--kv-over-network` | free | free | `compass/cost/networks/*.json` |
| Early handoff (`ATOM_PD_EARLY_HANDOFF`, on unless 0) | free in `deploy.sh run`, with a router LP (`--dp-aware`, or more than one instance a side): a 1P1D without `--dp-aware` hangs (jgong5/ATOM#4426, open); its hit column misreports cached tokens (#4430, open); refused beside a PP prefill; ADVICE.md leaves it out of a search, so a deployment that runs it waits for that support (section 5) | same | `compass/engines/atom/drive/runfile.py` `answers_early`, `compass/engines/atom/topology.py` |
| Chunked transfer (`enable_chunked_transfer` in `PREFILL_KV_EXTRA`) | free | free | `deploy.sh` `SIM_KV_KEYS`; not beside early handoff |
| `pd_admission` (in `DECODE_KV_EXTRA`) | free | free | `SIM_KV_KEYS` |
| Other Mooncake settings: protocol, `num_worker_threads`, NICs and rails, `ATOM_MOONCAKE_MATCHED_RAILS`, `ATOM_PD_WRITE_EVENT_FENCE`, `MC_*` | **unpriced** | **unpriced** | a simulated instance takes only `SIM_KV_KEYS` and names the rest on stderr; the link is the `--network` file |
| MoRI-IO transfer (an unset `kv_connector`), UMBP (`umbp_pool`, `umbp_offload`) | refused | refused | a simulated runner builds only the compass, lmcache_mp, lmcache_offload and mooncake_store connectors (`compass/engines/atom/runner/overrides.py`) |
| Mooncake Store on a prefill side or one server | readings, plus a Store entry fitted on a record (calibration without one); calibration on one DeepSeek-V4.1 server where it moves the mono entry (section 1); refused where the Store keeps the model's request state (Kimi-K3; MiniMax-M3 under DSpark's `draft_window_state`) | same; a placeholder entry is "assumed" | under DP the host laws need `dp_wake_s`; the state refusal is `_store_shell` in `compass/engines/atom/run/__init__.py` |
| Store `capacity_bytes`, master lease and eviction flags | free (edit a copy of the entry) | free | case: `PD_CONFIG_SEARCH.md` |
| Store protocol, chunk size, world, save/load pool slots, `OFFLOAD_COPY_WORKERS`/`_LOAD_WORKERS` | calibration (a new entry from a record) | calibration | the entry's matched fields |
| Store on a decode side | refused | refused | |
| LMCache MP server flags | free | free | |
| `lmcache_offload` tier | readings plus an entry fitted from logs; refused at DP > 1 and on a layout other than dense, MiniMax-M3's or Kimi-K3's | same | `compass/engines/atom/kv/lmcache_offload.py` `LAYOUTS` |
| Router policies round_robin, random, dp_sticky, cache_aware, prefix_hash; cache_aware thresholds; `--dp-aware`; `--max-tree-size`, `--eviction-interval` | free | free | real atomesh code on the simulated clock |
| Router `agentic` and `least_load` policies, `--dp-aware-pools`, `--session-id-headers`, `--session-affinity-ttl-secs`, `--session-affinity-max-entries`, `--session-parent-mode` | unverified | unverified | real atomesh code that nothing refuses, but no simulated run at this head has used it |
| Router `--kv-events`, `--kv-storage-weight`, gRPC workers (`grpc://`), `--atom-grpc-session` | unverified | unverified | a simulated launch passes none of them, so their paths keep wall-clock code (`tests/compass/rust_router.py`); the #945 gRPC sims ran on local branches |
| Router `power_of_two` | refused | refused | polls `/get_load` on wall time |
| Router limiters (`--max-concurrent-requests`, `--rate-limit-tokens-per-second`); retries under a router LP; a `--backend` (or `--runtime`) other than `atom`, or none (atomesh's default is SGLang's PD dispatch, which Compass does not simulate) | refused | refused | `scripts/compass/_lib.sh` `compass_sim_router_refusal`; every simulated launch also switches the health check and circuit breaker off |
| Router `--request-timeout-secs`, `--prepare-queue-timeout-ms`, `--prepare-timeout-ms`, `--prepare-queue-capacity` | refused (deploy sets them) | refused | same |
| Router CPU cost | not priced unless `COMPASS_ROUTER_QUEUE=1` (fitted queue) | not priced | `compass/tools/drive/router_queue.py` |
| ATOM tree (digest) | calibration (re-key by owner ruling only) | readings (stale) | |
| Platform: device, ROCm/AITER/RCCL, torch, PTL | calibration plus platform readings | readings plus platform readings | |
| Host CPU | calibration (a run predicts the host its laws timed) | not priced | |

## 4. Accepted but not priced: say these out loud

A run that starts is not a run that answers. The kinds:

1. **Unkeyed settings that change kernels.** The law prices the kernels its records ran:
   `--cudagraph-mode` (where the model takes TR_HYBRID), `--attn-prefill-chunk-size`,
   `--spec-decode-kv-cache-dtype` (refused beside DeepSeek-V4.1's DSpark), `--dspark-config` knobs other than
   the confidence schedule, `ATOM_ENABLE_RELAXED_MTP` (refused on DeepSeek-V4.1), `ATOM_DECODER_GRAPH_SIZES`,
   `ATOM_GDN_SSM_DTYPE`, `ATOM_DRAFT_CUDAGRAPH`, `ATOM_DSPARK_DISABLE_COMPILE`, `ATOM_GRAPH_SIDE_STREAMS`,
   MoRI high-throughput vs low-latency, the `--eplb-config` contents and `ATOM_EPLB_*`,
   `ATOM_TBO_PREFILL_MIN_TOKENS`, `ATOM_TBO_TP_AR_MODE`, the `ATOM_MEGA_*` knobs, the MoRI wire formats,
   `ATOM_DP_LM_HEAD_MODE`, the `ATOM_DCP_*` prefill variables, the mono sub-variables outside V4.1's mono entry
   (`ATOM_DSV41_MONO_INDEXER` among them), `ATOM_PP_*`, and any kernel variable outside section 1's lists
   (`parallel.md` "Read first" lists them). A what-if on one of them reproduces the baseline. Only a
   calibration recorded under the new value answers, and then only if you keep it apart from the old one
   (nothing in the key tells them apart). On DeepSeek-V4.1 those its mono entry or refusals read are the
   exception where they move the entry, a calibration: `draft_kv_dtype`, redundant experts and
   `ATOM_EPLB_DECODE_STATS` under EPLB, `ATOM_DSV41_SIDE_STREAMS` (section 1).
2. **Mechanisms Compass does not model.** The simulation shows no effect, which says nothing about hardware:
   - several API servers a side; GIL contention between frontend calls;
   - Mooncake transport internals (rails, worker threads, write-event fence stalls, QP settings, timeouts,
     failures); per-rank unequal KV shares in one transfer;
   - several prefill instances writing to one decode: the link is priced per rank pair, so fan-in congestion at
     D is missing unless the `--network` file states NIC bandwidth (DSV4.1 4P4D: throughput +2.4%, but D
     receive-KV wait p90 −72%, `evidence.md` §11);
   - Store read failures (`-800` loads that fall back to recompute): once they start, real TTFT parts from the
     simulation;
   - Store owner contention (laws fitted with one prefill instance price three), a get's own master call,
     Store failures and quarantine, allocator fragmentation;
   - EPLB rebalancing (a law fitted under EPLB absorbs it on average); MoE routing skew (uniform routing
     understates the busiest rank's rows by ~10% in decode, ~27% in prefill at p50);
   - copy contention with the forward for the LMCache tier (opt-in law term only);
   - neighbours on the device (no OOM, fragmentation or admission cliff from them).
3. **Outside what the calibration saw.** Concurrency, context lengths, batch compositions or hit rates the
   records did not hold are extrapolated, never refused. Read the extrapolated share
   (`python -m compass.tools.report.extrapolation OUT/runs/<point>`) and the coverage report. A decode law fitted
   on P-bound 1P1D records reached only rungs ≤ 20-30; at c1280 3P1D it priced y 170k vs 524k real per GPU,
   and a designed decode calibration (rows 1-128) brought it to +2.1% (`evidence.md` §11).

## 5. How to set each change

One server (`scripts/compass/USER_QUICKSTART.md`):

```
compass run --step-linear KEY --host-laws KEY --device D --ptl P --store S --check -- <ATOM args>
compass run --step-linear KEY --host-laws KEY --device D --ptl P --store S --out OUT -- <ATOM args>
client.sh OUT --traces A-B | --agentx | --recipe  --concurrency C [--duration S] --stop
```

- Engine changes are ATOM's own arguments after `--`, verbatim; keyed variables are the process's
  environment. Compass has no flags of its own for them.
- Compass's own assumptions are run flags before `--`, on `compass run` and `deploy.sh run` alike (section 10).
- `--check` lists every lacking input with the command that makes it; `stale (<field>)` names the field that
  moved, e.g. `env.GPU_MAX_HW_QUEUES`. Run it first: it is the tier check.
- Acceptance: ATOM's `--spec-decode-acceptance-length/-rate/-rates`, or `--acceptance-record REC` (a real
  decode record's per-position rates).
- Offload entries: `--mooncake-store FILE`, `--lmcache FILE`, `--lmcache-offload FILE`.
- Each compared run is a fresh server: a later client run meets the prefix cache an earlier one left.

P/D and xPyD (`scripts/compass/PD_CONFIG_SEARCH.md`, `scripts/compass/deploy.sh`):

```
deploy.sh OUT run <run flags> [--network FILE] [--kv-over-network] \
  --prefill [--env N=V]... -- <P args> [--prefill ...] --decode -- <D args> [--decode ...] \
  --router -- --backend atom --disable-health-check --disable-circuit-breaker --disable-retries [<router args>]
```

- The ratio: repeat `--prefill` / `--decode`. Every instance of a side takes the same ATOM arguments; one
  instance apart from its side cannot be set.
- Per-side variables: `PREFILL_ENV` / `DECODE_ENV`, or an instance's `--env`. Early handoff is
  `ATOM_PD_EARLY_HANDOFF` there (on unless 0; every prefill instance the same).
- Transfer settings: `PREFILL_KV_EXTRA` / `DECODE_KV_EXTRA` JSON. A simulated instance honours only
  `pd_admission`, `enable_chunked_transfer` and `chunked_admission_timeout_s`, and names each other key it
  leaves out on stderr. Never pass `--kv-transfer-config` among ATOM's arguments: the script refuses it.
- The Store: the prefill's `--env ATOM_KV_OFFLOAD=mooncake_store` and `ATOM_KV_OFFLOAD_EXTRA_CONFIG`, plus the
  Store entry. Capacity is a field of a copy of that entry.
- The KV link: `--network FILE` with `latency`, `bandwidth`, `derate`, optional `nic_bandwidth_bytes_per_s`,
  `link_setup_s`.
- Router arguments go after `--router --`. The router runs as LP `router` under `--dp-aware` or with more than
  one instance a side, which needs an `ATOMESH` built from this tree's `atom/mesh`. `SEED` /
  `COMPASS_ROUTER_SEED_FROM_ORDER` draw its tie-breaks.

A search (`compass advice SPACE OUT`, `scripts/compass/ADVICE.md`, the `compass-advice` skill): the space file
holds `model`, `machine`, `store`, `workload`, then `dimensions` and `exclude`, or a `budget` and its `layouts`;
optionally `commit`, `calibration_config`, `backend`, `slo`, `common`. Blocks hold `args`, `env`,
`per_concurrency`, `basis`, `departures`, `deployment` (`single`, `<x>p<y>d`, or `pd` for counts advice
sizes), `prefill`/`decode`, `mooncake_store`, `lmcache_offload`, `lmcache_server`, `topology`, `router`
(`compass/tools/advice/space.py`); `router` is a P/D candidate's `atomesh launch` words after advice's own
flags. ADVICE.md leaves early-handoff points out of a search, though nothing in `compass advice` refuses one
and ATOM runs it unless `ATOM_PD_EARLY_HANDOFF` is 0, the prefill's `enable_chunked_transfer` is on, or the
decode TP is no multiple of the prefill TP: a deployment that runs it waits for that support, as the `compass`
skill says, and one that turns it off states `ATOM_PD_EARLY_HANDOFF=0` in each prefill side's `env`.
`per_concurrency` is refused above one instance a side and on `pd`, and advice runs only at the head's ATOM
digest.

## 6. What a result may claim, and the baseline check

The accuracy targets are the design's [Acceptance targets](../../../../atom/compass/design/README.md#acceptance-targets).
Known results:
- DeepSeek-V4.1 aggregated DPA4-EP4, one pooled law over c=1..256 (`scripts/compass/DSV41_MI355.md`):
  throughput and TPOT p50 within ±2.3% (c ≤ 128); TTFT p50 −5.5% to −1.8% in sample, +15.8%/+19.7% at c=256;
  TTFT p99 up to +42.2% at c=64, inside that real run's own interval (−38%..+44%); GPU hit rate within 0.9
  points.
- P/D complete case, DeepSeek-V4.1 P DEP2 / D DEP8 (`PD_CONFIG_SEARCH.md`): c512 2P1D throughput per GPU −1.1%,
  ITL p50 +5.5%, TTFT p50 +9.8%; c1280 3P1D throughput −0.4%/−0.2%, ITL +0.5%, TTFT p50 +8.9%/+7.7%.
- Router what-ifs (LLM-Booster #945): the sim resolves throughput, hit split, TTFT mean/p50, ITL and e2e above
  ~2-3 points; tails only as multi-seed means.
- Roofline: ungraded; it orders configurations, it does not give levels (c512 2P1D P90 interactivity 413
  roofline vs 230 laws vs 225 real).

So a what-if may claim means, medians and throughput; p90/p99 only as multi-seed means, inside the real run's
own interval; at saturation throughput but not scheduling detail.

Before trusting a delta, check the baseline:
1. `compass run --check` (or the advice check): nothing lacking; held-out figures inside the 5% gate, or on a
   side pair's law the figures the advice check reports past it, quoted with the result (section 1); `run.json`
   `provenance.memory_readings_assumed` false.
2. In sample: simulate the recorded configuration and workload, then
   `PYTHONPATH=$T python3 scripts/compass/one_real.py REAL SIM` (per-metric errors, the real run's tail
   intervals, per-request paired E2E, hits).
3. Where they part: `python -m compass.engines.atom.report.split OUT` (per request: queue, prefill, kv_transfer,
   decode); `compass.tools.parity.compare` on the real and simulated `steps/`.
4. The trust table in `summary.json` / `report.html`: coverage report, seconds by method (estimated,
   unvalidated, declared, analytical), treatments, refusals, uncharged host terms, unmeasured hops, and the
   extrapolated share.

## 7. Cost

| Work | Cost (as the docs state) |
|---|---|
| Memory readings | one engine start per side configuration: 2-8 min (`07_calibration_toolchain.md`, `ROOFLINE.md`) |
| Platform readings | ~20 min a stack on 2 idle cards; ~0.75 node-hours once per image on pit2 |
| Single-server calibration | ~35 min per concurrency record (`QUICKSTART.md`) |
| Designed one-server decode calibration | one D DEP8 server, ~1 h with its smoke record |
| IRSW4 side pair | ~4.5 h of one node (`ADVICE.md`) |
| MiniMax-M3.1 calibrations | 4.9 and 6.4 node-hours (`.claude/skills/compass-advice/PIT2.md`) |
| A simulation | minutes (Qwen3.8 TP1, 2-4 min a concurrency) to hours (a 900 s M3.1 point: 20-80 CPU min; a searched point "can take hours"); nothing estimates a point before it runs |

## 8. Gaps that bite what-ifs

Not at this head, so not simulatable here:
- `--engine-decode-rank`, which exists only in open ROCm/ATOM#4174; this head's `--dp-aware-pools prefill`
  leaves the decode rank to the engine too, unverified in simulation (section 3);
- the branch builds and private branches `evidence.md` marks.

ROCm/ATOM main has moved past cb55b491b: before tiering a setting the user read about on main, `git grep` it at
the head.

Defaults that differ between the trees:
- `ATOM_TOKEN_GRAPH_SIZES`: ROCm/ATOM main records prefill graph buckets up to 3072 tokens, this head up to
  7168. A law recorded at one default is off-default (re-keyed) at the other.

Limits of `compass advice` for a what-if:
- ADVICE.md leaves early-handoff points out until jgong5/ATOM#4426 and #4430 close, while `deploy.sh run`
  simulates early handoff with those two defects open;
- it runs only at the head's ATOM digest.

## 9. Validated with `compass run --check`

One `compass run --check decode` per change on DeepSeek-V4.1-Flash's decode side (D DEP8; IRSW4-method laws of a
1P1D c768 record; tree 4eb110eb5, CPU only, 2026-12-18). The recorded arguments check clean; each row changes one
setting. The two trees key apart only where 65eb826a54's `keyed` adds a field: the PCP width,
`ATOM_PCP_MOE_MERGE` and `ATOM_M3_SP_*`, and DeepSeek-V4.1's mono entry. No row's change moves one of them, D
DEP8's mono entry included, so each row's tier stands at 65eb826a54.

| Change | Tier above | `--check` printed |
|---|---|---|
| `--long-prefill-token-threshold 4096`; `--gpu-memory-utilization 0.85`; `--spec-decode-acceptance-length 3.0`; `--dp-load-balance least_tokens` | free | nothing lacking |
| `--attn-prefill-chunk-size 8192`; `ATOM_DSPARK_DISABLE_COMPILE=0` | unpriced | nothing lacking: the run starts on the recorded law |
| `--cudagraph-mode TR_HYBRID` | refused on V4.1 | refused: "DeepSeek-V4.1 runtime does not support level 3 CUDA Graph mode" |
| `--dspark-config {"confidence_schedule":true}` | refused | refused: forced acceptance "cannot be combined with the DSpark confidence scheduler" |
| `--max-num-seqs 64` | readings | memory readings missing; laws answer |
| `--max-num-batched-tokens 512` | calibration here (buckets) | step law and host laws stale: the run records prefill buckets [256, 512], the laws [256, 512, 1024]; readings missing |
| capture sizes cut to ≤ 64 at `--max-num-seqs 128` | calibration here (coverage) | step law `stale (coverage)`: no decode vector for rung `eager`; readings missing |
| `--kv_cache_dtype bf16`; `AITER_LOG_LEVEL=INFO`; `GPU_MAX_HW_QUEUES=5`; `--max-num-seqs 256` with capture sizes grown to 168 | calibration | step law and host laws stale; readings missing |
| `--num-speculative-tokens 3` | refused on V4.1 | refused: "DeepSeek-V4.1 requires native DSpark with five draft tokens" |

## 10. Compass's own assumptions: the what-if switches

Sections 1 to 9 change a configuration, which a real run of it can grade. A switch here changes an assumption
Compass prices by, so no real run can match a run under it: that run is a what-if
([topic 23](../../../../atom/compass/design/23_what_if_runs.md), D161). Each switch is a `compass run` flag, which
`deploy.sh run <run flags>` passes on (`compass/engines/atom/drive/runfile.py` `add_arguments`), and sets one key
of the run file's what-if registry (`compass/engines/atom/run/__init__.py` `WHAT_IF`). No space file or variable
sets one, so `compass advice` runs none. A switch has no tier: it needs nothing beyond its baseline's inputs.

| Flag | What-if key | What it changes | Refused |
|---|---|---|---|
| `--host-skip SEG[,SEG...]`, repeated to extend | `host.skip` (`run.HOST_SKIP`): each host entry's `skip` | each named host segment costs 0 s in every host entry, and in a pipeline stage's part that holds a `skip` of its own, so on every instance and stage, both P/D sides alike; it takes no side | a segment outside `SEGMENTS` (`compass/engines/atom/runner/overrides.py`), when the flag is parsed (`runfile._segments`); a run without `--host-laws`, where it would take no effect (`runfile._built`) |
| `--host-additive` | `host_additive` (`run.HOST_ADDITIVE`) | each forward's device starts no earlier than its launch's end and its exit waits for its device end, so it charges its host segments plus its device time (`overrides.py` `HostDeviceRecurrence`, `additive`) | on a pipeline stage (`HostDeviceRecurrence`); beside a run file's `replay` (`run.runner`) |
| `--kv-blocks-factor F`, or `prefill=F,decode=G`, either key alone | `kv_blocks_factor` (`run.KV_BLOCKS_FACTOR`) | each engine's KV pool, the block count ATOM's budget arithmetic gives over the substituted readings, or the `COMPASS_KV_BLOCKS` pin's, times its factor, a P/D side not named keeping its own; a request's state slots keep their count (`overrides.py` `NonAllocatingRunner.get_num_blocks`, `run.kv_pool_factor`) | a factor that is not a number above 0, or is 1 (`compass/cost/device_time_factor.py` `checked_factor`); a mapping that names no side, or a key other than `prefill` and `decode` (`device_time_factor.checked`); a side's factor on a single server (`run.kv_blocks_factor`, through `runfile.build`); a factor that leaves no block (`NonAllocatingRunner.get_num_blocks`) |
| `--device-time-factor prefill=F,decode=G`, either key alone | `device_time_factor` (`compass/cost/device_time_factor.py` `KEY`) | each forward's device seconds, its drafter's too, times its P/D side's factor, or on one server its kind's: a forward with a prefill row, a middle chunk among them, takes `prefill`, a DP rank's dummy takes `prefill` at a step its group prefills, and every other forward `decode`; a kind not named keeps its time. Each scaled term is `declared`, its note naming the factor. Host segments, hops, the KV link, the Store and a pipeline stage's all-gather keep their prices. It wraps any backend, the step roofline included (`DeviceTimeFactorBackend`, built by `compass/cost/registry.py` `build_backend`), and the decode lead's least output step takes the prefill factor (`compass/engines/atom/topology.py` `least_output_step`) | no key, or a key other than `prefill` and `decode` (`device_time_factor.checked`); a factor not above 0, or of 1 (`checked_factor`); beside a `replay` (`run.runner`) |

A bundle's replay takes each switch's flag beside `--bundle` (`compass/engines/atom/drive/bundle.py` `WHAT_IFS`, in
`USERS`), its configuration digests leaving the what-if keys out (`configuration_digests`, through `run.less_what_if`);
`scripts/compass/USER_QUICKSTART.md` gives the command. A copy of a stated input, the KV link (`--network`), the
Store entry, acceptance, the router's CPU queue (`COMPASS_ROUTER_QUEUE`) or the card's datasheet (`--device PATH`), is
a configuration, not a switch (topic 23, D168): its run is graded as any other.

**The graders refuse it.** A run under a switch states each key it sets, with its value, as `what_if` in its
run.json (`compass/engines/atom/drive/run.py` `write_grading`, and `deploy.sh`'s `OUT/run.json`) and its run summary
(`run.what_if`); a prediction's is empty. Its `report.html` and `prometheus.html` titles end `what-if: <keys>`.
Every reader that compares a simulated run with real ones refuses it through one check (`run.what_if_refusal`),
naming each key and value ("it is a what-if run, which no real run can match: ..."): `python -m
compass.tools.validate` (`compass/tools/validate/runs.py` `_run_file_not_graded`), its `--curves`
(`compass/tools/report/curves.py` `point`) and `scripts/compass/one_real.py` (`what_if_run`, exit 1);
`scripts/compass/compare_dashboard.py` lists it under "Not shown" from `prometheus.json`'s `meta.what_if` (`build`).
`compass trace steps` refuses one too (`compass/tools/drive/trace_steps.py` `main`). A run without host laws, and one
with the step roofline on but no step grid, stay refused as before, outside the registry (`_run_file_not_graded`).

**What a run under one may claim.** Only its difference from its baseline, run with the same laws, tree, workload,
seeds and configuration, each on a fresh server, the baseline first checked against its real run (section 6). The
difference makes section 6's claims, conditional on the assumption:
- `--host-skip`: what the named segments cost as the host laws price them, with ATOM's scheduler answering the time
  freed; not what removing their code would save;
- `--host-additive`: what the overlap of host and device time is worth, as the host laws and the backend price it;
- `--kv-blocks-factor`: what a pool that size changes in KV waits, preemptions and prefix-cache hits, decided by
  ATOM's own block manager. The pool need not fit the card, and the larger batches it admits are priced past the
  laws' records: read the extrapolated share (section 4, kind 3);
- `--device-time-factor`: what device work that much faster or slower moves; the trust table counts the scaled
  seconds as declared.

**An unbounded pool.** A factor is unbounded for a run when no engine's pool fills: `atom:scheduler_kv_cache_blocks`
(`atom/metrics/exporter.py`; used + evictable + vacant = total, per `dp_rank` and `engine_role`) never reads
`state="vacant"` at 0. Each frontend samples it at ATOM's metrics timer into OUT's `metrics-frontend*.om.gz`, adding
the P/D side's `role` (`compass/engines/atom/run/metrics.py` `FAMILIES`, `Sampler`). The least value over every rank
and side:

```
zcat OUT/metrics-frontend*.om.gz | grep '^atom:scheduler_kv_cache_blocks{.*state="vacant"' | sort -g -k2 | head -1
```

Above 0, no sample saw a pool full; at 0, raise the factor and run again. A fill shorter than the timer's interval
goes unseen, and `prometheus.html`'s KV block utilization panel sums a side's ranks, so one rank can fill while the
panel's vacant share stays above 0.
