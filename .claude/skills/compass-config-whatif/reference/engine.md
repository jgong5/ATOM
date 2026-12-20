# Engine settings: scheduling, batching, CUDA graphs, KV cache, speculative decoding, DP placement

What each setting does to performance, and its Compass tier (`coverage.md` defines **free**, **unpriced**,
**readings**, **calibration**, **refused**). A tier here is under step linear laws; `coverage.md` section 3
gives each under the step roofline. Paths are this repository's at `coverage.md`'s check point. Evidence tags:
[doc] an ATOM doc or recipe states it; [code] read in the code path; [measured] a measurement as its source
states it; [unknown] none found.

## Read first

- **Limits are per DP rank.** `--max-num-seqs` and `--max-num-batched-tokens` apply per engine (DP rank); the
  token budget is not divided by DP or PCP size (`atom/model_engine/mixed_budget.py`;
  `recipes/DeepSeek-V4.1-Flash.md`).
- **The scheduler is prefill-first.** With mixed prefill/decode off, a step that carries any prefill carries no
  decode rows (`atom/model_engine/scheduler.py`). A long chunked prompt runs back-to-back prefill steps while
  running decodes wait; only the prefill delayer or `--enable-mixed-prefill-decode` interleaves them.
- **Decode batch ≤ min(max_num_seqs, max_num_batched_tokens // (k+1))**, k = speculative tokens
  (`mixed_budget.py`). Capture sizes above that bound are dropped (`atom/model_engine/model_runner.py`).
- **Preemption is recompute-only**, the victim from the tail of `running`
  (`docs/scheduling_kv_cache_guide.md`). KV pressure turns into redone prefill (`atom:preemptions`).
- **CLI graph mode is FULL**, not TR_HYBRID: `EngineArgs.cudagraph_mode="FULL"`; TR_HYBRID is chosen only when a
  programmatic config leaves it unset at level 3 (`atom/model_engine/arg_utils.py`, `atom/config.py`).
  `docs/configuration_guide.md`'s "default at level 3" describes the programmatic path.
- **Forced block sizes**: DeepSeek-V4 runs block 256 and V4.1 block 128 whatever `--block-size` says; V4.1
  recipes pass 16, which is overridden (`atom/config.py`).
- **Stale doc**: `num_speculative_tokens` is not limited to 1. MTP takes up to 8 (or the draft's maximum),
  EAGLE3 up to 4, DSpark up to 16 standalone or 128 inline (`atom/config.py`).
- **The trees differ** here: `ATOM_TOKEN_GRAPH_SIZES` defaults to buckets up to 3072 on ROCm/ATOM main and up
  to 7168 at this head.

## Summary

| Setting | Default | Raising or enabling it | Tier |
|---|---|---|---|
| `--max-num-seqs` | 512 | bigger decode batches: throughput up, TPOT up, KV pressure up; below client concurrency it queues (TTFT up) | readings (calibration if the ladder grows past the law's) |
| `--max-num-batched-tokens` | 16384 | bigger prefill chunks: lower long-prompt TTFT at low load, longer prefill-only steps; bigger warmup peak, fewer KV blocks | readings; calibration where it changes the recorded prefill token-graph buckets |
| `--max-model-len` | the model's | bigger block tables and workspaces, fewer KV blocks | readings |
| `--enable_chunked_prefill` | on | long prompts spread over steps | free |
| `--long-prefill-token-threshold` | 0 (off) | caps one request's prefill tokens per step, so short prompts behind it start sooner | free |
| `--enable-mixed-prefill-decode` | off | decodes keep stepping during prefill (DeepSeek-V4 only) | refused |
| `--scheduler-delay-factor` | 0 | fewer, larger prefills, TTFT up | free |
| Prefill delayer: `ATOM_ENABLE_PREFILL_DELAYER`, `ATOM_PREFILL_DECODE_INTERVAL`, `ATOM_PREFILL_DELAYER_*` | on under DP; interval 0 | coalesces prefills; interval protects decode passes: TTFT ↔ ITL | free |
| `--prefill-admit-policy adaptive` | interval | rent-or-buy admission on measured step costs | free |
| `ATOM_PREFILL_INITIAL_RAMP` | 0 | fills slots fast after start or a drain | free |
| `ATOM_PREFILL_SHORT_FIRST_ROWS` | 0 | short prompts first inside a prefill step | free |
| `--enable-dynamic-chunking` | off | PP>1 prefill: later chunks sized to the first chunk's latency | refused |
| `--gpu-memory-utilization` | 0.9 | more KV, OOM risk | free |
| `--kv-cache-dtype` | bf16 | fp8 ≈ 2× tokens of bf16; changes attention kernels | calibration |
| `--index-cache-dtype` | resolved per model | fp4 halves index bytes, switches scorer kernels | calibration where apart from the KV dtype |
| `--block-size` | 16 (forced on V4/V4.1) | coarser prefix reuse, smaller block tables | calibration |
| `--enable_prefix_caching` | on | hits skip prefill; on stateful models costs checkpoints | free (needs high-hit steps in the calibration) |
| `ATOM_PREFIX_CACHE_POLICY` slru, `_PROTECTED_RATIO` | lru, 0.5 | protects reused prefixes from one-off prompts | free |
| State checkpoints (`--state-checkpoint-interval-tokens`, `--state-checkpoint-demand`) | 8192, on | more resumable hits, more forwards | free |
| `--decoder-swa-bounded-replay` off (V4.1) | on | full prefill of layers 20-39 | calibration |
| `ATOM_GDN_SSM_DTYPE` | fp32 | fp16 halves the KDA state pool and its traffic | unpriced |
| `--enforce-eager` | off | no graphs: TPOT up at small batches, graph memory to KV | calibration |
| `--level` | 3 (CLI) | 0 = eager PyTorch, no Inductor fusion | calibration |
| `--cudagraph-mode` | FULL | TR_HYBRID: token graphs with eager attention | unpriced; refused on DeepSeek-V4.1 at level 3 |
| `--cudagraph-capture-sizes` | [1..8,16,32,48,64,128,256,512] | fewer padding gaps, more capture time and pool | readings if cut to a prefix; calibration if grown |
| `ATOM_TOKEN_GRAPH_SIZES` | ≤3072 main, ≤7168 here | prefill token graphs: −30..40 ms short-prefill TTFT, GB of pool | calibration (off default) |
| `ATOM_DECODER_GRAPH_SIZES`, `ATOM_TOKEN_GRAPH_DP_MAX_TOKENS`, `ATOM_DRAFT_CUDAGRAPH`, `ATOM_DSPARK_DISABLE_COMPILE`, `ATOM_GRAPH_SIDE_STREAMS` | see below | graph and draft-path costs | unpriced |
| `--method`, `--num-speculative-tokens`, `--draft-model` | off | AL tokens per target step; step cost and lookahead up | calibration |
| Forced acceptance (`--spec-decode-acceptance-length/-rate`, `-rates` here only) | off | throughput follows the stated AL | free (result conditional on it) |
| `--dspark-config` confidence schedule | off | per-request verify length | refused (forced acceptance excludes it) |
| Other `--dspark-config` knobs, `--spec-decode-kv-cache-dtype`, `ATOM_ENABLE_RELAXED_MTP`, `ATOM_SPEC_LOSSLESS_SAMPLING`, ReplaySSM | see below | draft state, draft KV, acceptance | unpriced; on DeepSeek-V4.1, `draft_kv_dtype` is calibration where mono serves, and its DSpark refuses relaxed MTP and `--spec-decode-kv-cache-dtype` |
| `--dp-load-balance` | least_requests | which DP rank takes a request; lockstep makes the busiest rank the step | free |
| DP knobs (`ATOM_DP_LB_REQ_EQUIV`, `ATOM_DP_SESSION_AFFINITY`, `ATOM_DP_SESSION_PREFIX_OWNER_*`, `ATOM_DP_PREFIX_IDLE_TOKENS`, `ATOM_DP_IDLE_WHEN_BLOCKED`, `ATOM_DP_SYNC_INTERVAL`, `ATOM_DP_PREFILL_BALANCE_*`) | see below | placement and lockstep behaviour | free |
| Host path: `ATOM_GC_FREEZE`, `ATOM_GC_THRESHOLD`, prefix hash in the API server, tokenize cache, detokenizer delta reuse | on / CPython / on | host time | unpriced (host laws price what was recorded) |
| `ATOM_NUMA_BIND`, `OMP_NUM_THREADS`, `GPU_MAX_HW_QUEUES` | 1 / unset / unset | worker placement, threads, HW queues | calibration (keyed environment) |

## Batching and admission

**`--max-num-seqs`** (512). Caps running sequences per DP rank: admission stops at it, decode takes at most
this many a step (`scheduler.py`). Larger → bigger decode batches, more throughput and longer steps until KV
fills, then recompute preemption [code]. A cap below the client concurrency "queues requests and inflates
TTFT" [doc `recipes/DeepSeek-V4.1-Flash-Agentic.md`]. On stateful models (V4/V4.1 compressor ring, GDN, KDA)
the state pool reserves max_num_seqs requests' worth before paged KV is sized, so raising it shrinks KV
[doc `docs/scheduling_kv_cache_guide.md`]. Decode TBO rounds it down to even. On a P/D decode node it counts
running requests plus receives still in flight (`scheduler.py`). Recipes: TP4 64 / DEP4 512 (V4.1-Flash
gfx1250), 2×CONC (Kimi-K3 agentic, "so the in-flight window can keep up with the client"), 64 or 128 on P/D
decode nodes. Tier: readings; calibration if the schedulable ladder grows past the law's.

**`--max-num-batched-tokens`** (16384). Per-step token budget: a prefill chunk counts its tokens, a decode row
k+1. Sizes the per-token buffers and the warmup prefill whose peak sets KV sizing (`model_runner.py`). Larger
→ fewer, fuller prefill chunks and lower TTFT for long prompts at low load, but each prefill-only step is
longer and decodes wait [code]; under speculation it caps the decode batch at MNBT // (k+1). Chunk size is a
large lever for long-context TTFT [measured `docs/dynamic_chunking_guide.md`, Kimi-K2.5 PP4×TP1 prefill,
MI355X: a fixed 32K chunk vs dynamic, ±40% at 128K c1]. Recipes: 16384 mostly; 32768 MiniMax-M3, GLM-5,
Kimi-K2; 8192 Kimi-K3 agentic; 1024 on V4.1 P/D decode nodes. Tier: readings; calibration where the new value
changes the prefill token-graph buckets the runner records (buckets ≤ the value; V4.1, Kimi-K3 outside DP,
MiniMax-M3 outside DP/SP/PCP): a V4.1 decode at 512 instead of 1024 records [256, 512], and its laws, recorded with
[256, 512, 1024], were refused (`coverage.md` §9).

**`--max-model-len`** (the model's `max_position_embeddings`). Rejects longer prompts; sizes block tables
([max_num_seqs, max_model_len/block] int32, held twice, copied every forward: "17 MB here against 134 MB at the
16" for V4.1 [doc `atom/config.py` comment]), the sparse-indexer workspace and the warmup length. Leaving the
HF default (128K-1M) inflates all of them [code]. The startup log's "Concurrent capacity vs context length"
table is the direct reading of KV capacity. Tier: readings (contexts past the records are extrapolated).

**`--enable_chunked_prefill`** (on). Off → each prompt in one forward, prompts > MNBT refused. Mixed
prefill/decode and dynamic chunking need it. No recipe turns it off. Tier: free.

**`--long-prefill-token-threshold`** (0, off; ≥ block size, ≤ max_model_len). Caps one request's prefill tokens
per step; the rest of the budget admits other prefills, so short requests behind a long one start sooner; a
lone long prompt takes more, smaller steps [code]. The help text's "interleave long prefills with decode for
lower ITL" holds only with mixed prefill/decode or delayer holds, since a prefill step carries no decode
[code]. Recipes: 8192 on V4.1 P/D prefill nodes, 131072 GLM-5.2 DPA. Simulated: with `--dp-aware` routing
(BE), P 4096 cut 3600 s TTFT p90 by 25.9% over 5 seeds; on recipe A it made p90 +5.7% [sim, LLM-Booster
#945, real A/B pending]. Tier: free.

**`--enable-mixed-prefill-decode`** (off; DeepSeek-V4 only). One forward carries prefill chunks and decode
rows, decodes reserved first, ≥1/8 of the budget kept for prefill. Lower ITL tails expected, TTFT up [code];
no measurement. Refused beside TR_HYBRID, TBO, PCP/DCP, EPLB, non-DSpark speculation, P/D producers,
RapidServe. Tier: refused.

**`--scheduler-delay-factor`** (0). Admits a new prefill only after the oldest waiting request waited
factor × last prompt latency, or when nothing decodes: fewer, larger prefills, TTFT cost. "For large concs,
`--scheduler-delay-factor 1` is recommended for boost throughputs" [doc `recipes/Kimi-K2.md`, no numbers].
Tier: free.

**Prefill delayer**: `ATOM_ENABLE_PREFILL_DELAYER` (1; built on every DP>1 engine, on DP=1 only with an interval
or the adaptive policy) and `ATOM_PREFILL_DECODE_INTERVAL` (0). A Nagle-style coalescer: holds prefill
admission while decode runs; the interval protects N decode passes after each prefill-only forward. Fewer,
fuller prefills; under DP it keeps ranks in phase so MoE collectives align; holding costs TTFT, the interval
trades TTFT for ITL [doc `atom/model_engine/prefill_delayer.py`]. "Keep `ATOM_PREFILL_DECODE_INTERVAL=4`:
shorter protection costs p90 interactivity and throughput, longer gains nothing" [doc
`recipes/Agentic-Qwen3.5.md`]. V4.1-Flash agentic tunes it by load: TP2 c1 1000000, c2 192, c16 96, c32 40;
DP layouts 10 [doc]. P/D recipes turn it off on both sides; `ATOM_DP_IDLE_WHEN_BLOCKED` needs it off.
Bounds (`ATOM_PREFILL_DELAYER_TARGET_FILL` 0.9, `_TTFT_MAX_TICKS` 200, `_PARTIAL_MAX_TICKS` 100, `_STALL_TICKS`
10, `_COST_GATE` 1, `_KV_HIGH_WATERMARK` 0.9, `_MAX_QUEUE_MS` unset): higher fill → fewer, larger prefills.
TARGET_FILL 0.8 with a DP4 shared Store and `share_cache` vs main with session affinity: c256 throughput
+5.2%, mean TTFT −50.9%; c512 +4.7%, −31.4% [measured `recipes/DeepSeek-V4.1-Flash.md`, confounded with the
Store and routing change]. Tier: free.

**`--prefill-admit-policy adaptive`**. Rent-or-buy on measured step costs, never firing before the 40th
decision; the floor was "picked from our end-to-end DEP8 A/B runs (DeepSeek-V4.1-Flash, c128–c512)", TP-only
gains unverified [doc `docs/configuration_guide.md`]. Tier: free.

**`ATOM_PREFILL_INITIAL_RAMP`** (0). Releases prefill every pass while every rank can fill a chunk: "on
DeepSeek-R1 MLPerf offline (DP4 + EP, interval 32) the slots fill in about 1 minute instead of 7.5" [measured
`docs/environment_variables.md`]; V4.1-Flash DTP2/DEP2 agentic c128 "match ramp off". Leave off for
latency-tuned low concurrency. Tier: free.

**`ATOM_PREFILL_SHORT_FIRST_ROWS`** (0; `_LONG_ROWS` 4096, `_MAX_SKIPS` 32). Short prompts first inside a
prefill step; long prompts keep `LONG_ROWS`. Lower TTFT for short requests under mixed lengths [doc], not
measured. Tier: free (`atom/model_engine/prefill_order.py`, scheduler code).

**`--enable-dynamic-chunking`** (off; PP>1 prefill only). Later chunks shrink to the first chunk's latency
with a fitted t(L, x) model. Kimi-K2.5 PP4×TP1 prefill, MI355X: +2.9% throughput / +3.3% mean TTFT vs the
best fixed chunk at 128K c1; +10.7% / +11.3% vs 16384; vs a 32K chunk +43.7% / +34.3% at c1 but −15.5% /
−19.1% at c4 [measured `docs/dynamic_chunking_guide.md`]. Tier: refused (its calibration times real forwards).

## KV cache and memory

**`--gpu-memory-utilization`** (0.9). KV budget = total × util − (peak torch incl. weights and warmup
activations + non-torch + graph estimate + 2% of total) − connector reserve; state pools first
(`model_runner.py`). Each 0.01 moves 1% of device memory into or out of KV; raising it risks OOM: the graph
estimate is "an estimate, not a measured upper bound", and prefill token-graph buckets "come out of the
safety margin" [doc]. Recipes: 0.9 mostly; 0.93 Kimi-K3; 0.95 MiniMax-M3 agentic; 0.65 V4.1 P/D decode
nodes; 0.4-0.8 elsewhere. On a single V4.1 producer the HBM hit rate fell to 6-18% at c128 from eviction
(97-98% at c32): "Raise it where the cluster allows, or add producers" [measured
`recipes/pd_disaggregation_guide.md`]. Tier: free (ATOM's arithmetic over the readings).

**`--kv-cache-dtype`** (bf16; fp8; fp4/nvfp4 only on MiniMax-M3.1, DeepSeek-V4.1 and NVFP4 MLA on
DeepSeek-V3/R1 gfx1250). fp8 halves bytes per token vs bf16: ~2× tokens, more concurrency, fewer
preemptions [code]; NVFP4 MLA "holds 1.5x the tokens" of FP8 [doc]. Also switches attention kernels: V4.1 warns
FP4 KV attention "is still being optimized. Consider benchmarking --kv_cache_dtype fp8" on gfx950 with 64/128
heads per GPU [code]. Throughput comparison [unknown]. Tier: calibration.

**`--index-cache-dtype`** (resolved: V4 native fp4, fp8 on gfx942, in plugin mode or with KV transfer; V4.1
fp8; others the KV dtype). fp4 halves index bytes and switches the scorer kernels [doc]. Recipes: fp4 in V4.1
agentic and P/D. Tier: calibration where it differs from the KV dtype; any `kv_transfer_config` resolves
V4's to fp8, which moves the readings key.

**`--block-size`** (16; forced 256 on V4, 128 on V4.1; M3 FP4 KV needs 128). Larger → coarser prefix reuse
("only full blocks receive a hash") and up to block−1 idle tokens per request; smaller → bigger block tables
copied every forward [doc, code]. Tier: calibration.

**`--enable_prefix_caching`** (on). Hits skip prefill: TTFT and throughput up on shared-prefix and multi-turn
traffic; without hits it costs host hashing (in the API server by default). On stateful models a hit resumes
only at a checkpoint or by replay: "checkpointing unconditionally at the last eligible boundary cost 17.5% of
total throughput for zero resumes" (Qwen3.5-27B TP2, 1024/1024) [measured `docs/scheduling_kv_cache_guide.md`].
The engine's "Prefix cache hit rate" counts HBM only; read a tier's share from the realised hit. Off in some
recipes (random-dataset benchmarks; Kimi-K3 base serving). Tier: free, but a hit-heavy what-if needs high-hit
steps in the calibration (`atom/compass/design/03_memory_and_kv_model.md`).

**Eviction**: `ATOM_PREFIX_CACHE_POLICY` (lru | slru) and `ATOM_PREFIX_CACHE_PROTECTED_RATIO` (0.5). SLRU keeps
reused blocks in a protected segment "so a stream of one-off prefixes cannot evict the whole hot set";
"nobody has run SLRU on/off with everything else held" [doc `recipes/MiniMax-M3-Agentic-InferenceX.md`].
Tier: free.

**State checkpoints** (hybrid models): `--state-checkpoint-interval-tokens` 8192, `--state-checkpoint-demand`
on, `ATOM_STATE_CHECKPOINT_END_MARGIN`, `ATOM_DSV4_STATE_REPLAY`, `ATOM_GDN_STATE_MIDSTEP`. More rungs → more
resumable hits but more forwards: "a demand is 47% of all checkpoint writes but reads back 2.8% of the time,
against 85.2% for an anchor" [measured `atom/model_engine/arg_utils.py`]; M3.1 `draft_window_state` anchors
"TTFT +51 to +128 ms at C1-C128 on TP4" [measured `recipes/DSpark.md`]. Tier: free.

**V4.1 bounded replay**: `--decoder-swa-bounded-replay` (on) runs layers 20-39 on each request's last 128 rows
("Faster prefill; not numerically equivalent"); `--encoder-swa-bounded-replay` (on) resumes a hit without a
checkpoint. Tier: decoder off = calibration; encoder = free.

**`ATOM_GDN_SSM_DTYPE`** (fp32; Kimi-K3, GLM-5.3-Flash). fp16 halves the KDA state pool, whose per-token
traffic "dominates KDA decode" [doc]. Tier: unpriced.

## CUDA graphs and compilation

**`--enforce-eager`** (off). No capture, every step eager, no graph memory reserved: TPOT up, worst at small
batches; the pool's memory goes to KV [code]. Debug only in recipes. Tier: calibration (ladder `[]`).

**`--level`** (CLI 3; programmatic 0). 0 eager PyTorch, 1 Dynamo eager, 2 Inductor whole graph, 3 Inductor
piecewise. Per-step speed for startup compile time; "a first `--level 3` start can stall while ranks compile
and autotune at different times" [doc]. Magnitude [unknown]. Tier: calibration when off 3.

**`--cudagraph-mode`** (CLI FULL). FULL: one request graph per decode bucket, least host work per step.
TR_HYBRID: token graphs with eager attention between segments, avoiding per-collective copies (the removed
PIECEWISE copy-in cost "about 0.9 ms per DeepSeek-V4-Flash DP decode step" [measured
`docs/compilation_cudagraph_guide.md`]). NONE does not stop capture in the native runner; only
`--enforce-eager` does [code]. No FULL vs TR_HYBRID throughput comparison exists. Tier: **unpriced** — a law
recorded under FULL prices a TR_HYBRID what-if as FULL. DeepSeek-V4.1 refuses TR_HYBRID at level 3, the CLI's
("does not support level 3 CUDA Graph mode (use FULL or enforce_eager=True)", `atom/models/deepseek_v41/config.py`;
seen in a `compass run --check`), and any compile level but 0 or 3.

**`--cudagraph-capture-sizes`** (default above). A decode step pads to the smallest captured size ≥ its batch;
batches above the largest run eagerly. Gaps cost padding: with the default ladder a batch of 129 runs as 256
[code]. More sizes → longer capture; under TR_HYBRID the KV-sizing estimate sums every bs·q. Recipes: V4.1
agentic captures 1-32 dense plus 48, 64, 128 (256 at c256); Kimi-K3 agentic dense to 2·CONC·(1+k); P/D decode
nodes dense to 64 or 128. Tier: readings when cut to a prefix of the law's while min(max_num_seqs, MNBT // (1+K))
stays within the new top size; otherwise, and when grown, calibration (a cut below the batch bound needs an `eager`
vector: `stale (coverage)`).

**`ATOM_TOKEN_GRAPH_SIZES`** (main 256..3072; here 256..7168). Prefill token graphs on V4.1, Kimi-K3 (outside
DP) and MiniMax-M3 (outside DP, SP, PCP); a P/D decode instance records them up to its batch budget,
RapidServe's decode process none. "Below 3072 a prefill step is CPU-bound, so a graph cuts its TTFT by
30–40 ms"; pool per GPU on V4.1 TP4: FULL decode 1.15 GB, five default buckets 3.1 GB, buckets to 16384
10.8 GB [measured, ROCm/ATOM main's `docs/environment_variables.md`]. Here: prefills of 3,500-5,500
tokens launch in 81-82 ms eagerly vs 48 ms replayed; pool 2.08 GB to 3072, 4.03 GB to 7168 [measured]. Tier:
calibration (keyed off ATOM's default; main's default is off-default here).

**Other graph and draft switches** — tier unpriced for all:
- `ATOM_DECODER_GRAPH_SIZES` (1..8,12,16; V4.1 decoder-on-tail graphs): "on a 16k-token prefill step the
  decoder in one graph cuts the step's CPU time from 84 to about 45 ms" [measured].
- `ATOM_TOKEN_GRAPH_DP_MAX_TOKENS` (512): under DP with a drafter, larger decode token buckets are not recorded.
- `ATOM_DRAFT_CUDAGRAPH` (1), `ATOM_DSPARK_DISABLE_COMPILE` (0): V4-Flash-DSpark TP4 "draft kernel launches went
  30 → 0 per pass and draft wall time 915.8 → 118.9 µs" [measured].
- `ATOM_GRAPH_SIDE_STREAMS` (1, or 0 when `GPU_MAX_HW_QUEUES` > 4 on gfx950): 0 records every graph on one
  stream; on MI355X a branch on a shared pipe "ran its kernels several times slower" [doc].

## Speculative decoding

**`--method`** (mtp | eagle3 | dspark), **`--num-speculative-tokens`** (k), **`--draft-model`**. Each target step
verifies k+1 rows per sequence and emits AL tokens (1 ≤ AL ≤ k+1), so TPOT ≈ step time / AL; step time rises
(k+1 rows, draft passes), decode capacity falls to MNBT // (k+1), KV lookahead grows [code]. P/D producers never
speculate. DeepSeek-R1 FP8 TP8 MI300X, 1024/1024, MTP3: c128 4,274 → 6,913 tok/s, TPOT 28.8 → 17.5 ms; c256
6,039 → 7,284, 40.8 → 33.0 ms — the gain shrinks as the batch grows [measured `recipes/DeepSeek-R1.md`].
Kimi-K3 DSpark golden AL: k=1 1.84, k=3 2.87, k=5 3.44, k=7 3.78, k=8 3.88 [doc
`docs/forced_acceptance_length.md`]. V4.1 DSpark: "a general throughput improvement [has] not been
established" [doc `docs/deepseek_v41_dspark.md`]. Kimi-K3 agentic uses k=7 at C1-4 and 4 at C≥8. Tier:
calibration (method, k and draft are keyed). DeepSeek-V4.1 refuses any k but 5 ("requires native DSpark with five
draft tokens"; seen in a `compass run --check`).

**Forced acceptance** (`--spec-decode-acceptance-length` / `-rate`; `-rates` per position here only). The
sampler accepts drafts with fixed probabilities; requests run greedy; throughput follows the stated AL (a
Kimi-K3 run at 3.78 realised 3.7699 [measured]). Recipes replay golden ALs (V4.1 DSpark5 3.51; V4 MTP3 2.49;
Kimi-K3 3.36/3.84; GLM-5.2 2.99/3.33; Qwen3.5 3.39; M3 2.78; Qwen3.8 2.32). Tier: **free** — "what if
acceptance improved" is a what-if on the same laws; per-request acceptance spread is lost (TPOT read 10-15%
low in a smoke).

**`--dspark-config`** (confidence schedule, ragged verify, q buckets, `draft_window_state`, ...). A confidence
head picks a verify length per request; ragged forwards ℓ+1 rows with no padding: freed verify rows lift
throughput [doc `recipes/DSpark.md`]. V4-Pro TP8 FP8 KV, k=7, confidence + ragged, ISL ≈7387 / OSL ≈922: AL 5.45,
2,996.97 output tok/s [measured, under PIECEWISE]. Kimi drafts return no confidence (no effect).
`draft_window_state` (M3.1): +18.9% KV blocks at 128 seats. Tier: the confidence schedule (and the ragged verify
it drives) is **refused** in simulation — ATOM refuses it beside forced acceptance, which a simulation needs (seen
in a `compass run --check`); the other knobs are **unpriced**, except DeepSeek-V4.1's `draft_kv_dtype` (fp8: its
draft's attention reads the target's pool in fp8) where mono serves, since its mono entry keys it: calibration
there (`coverage.md` section 1).

**`--spec-decode-kv-cache-dtype`**, `ATOM_SPEC_LOSSLESS_SAMPLING`, `ATOM_ENABLE_RELAXED_MTP`, ReplaySSM
(`ATOM_ENABLE_REPLAYSSM`, `_CACHE_LEN` 16; "Kimi-K3 at mtp_k=2, 64 seqs, tp=8 drops from 10.3 GiB to ~3.5 GiB"
[measured]), DSpark kernel switches (`ATOM_DSPARK_FUSED_MARKOV_SAMPLE`: −145 µs per draft step at B=1). Tier:
unpriced. DeepSeek-V4.1's DSpark refuses `ATOM_ENABLE_RELAXED_MTP` ("requires strict target verification") and
`--spec-decode-kv-cache-dtype` (its draft KV dtype is `--dspark-config` `draft_kv_dtype`).

## DP placement inside an engine

**`--dp-load-balance`** (least_requests | round_robin | least_tokens | share_cache | prefix_spread). Ranks run in
lockstep: "the step time is bounded by the busiest rank while lighter ranks burn cycles on dummy batches"
[doc `docs/distributed_guide.md`]. least_tokens "helps most with heterogeneous prompt lengths under moderate
load"; share_cache and prefix_spread place by the prefixes a shared tier holds (need prefix caching and
`ATOM_FRONTEND_PREFIX_HASH=1`, exclude session affinity). Recipes: least_tokens + session affinity (V4.1
agentic DP), share_cache on P/D prefill with a Store, least_requests on decode. With the router's `--dp-aware`
the router picks the rank and this policy is bypassed (`router.md`). Tier: free.

**DP knobs** — all free: `ATOM_DP_LB_REQ_EQUIV` 512 (token equivalent of one request; keep equal to the router's
`--agentic-request-token-equivalent`), `ATOM_DP_SESSION_AFFINITY` 0 (sticky session → rank),
`ATOM_DP_PREFIX_IDLE_TOKENS` 32768, `--dp-share-cache-lockstep`, `ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT` 360000 /
`_SLACK` 0.1 / `_MIN_TOKENS` 4096 (costlier ranks take fewer prefill tokens so lockstep steps end together),
`ATOM_DP_SYNC_INTERVAL` 1 (fewer CPU syncs; not measured), `ATOM_DP_IDLE_WHEN_BLOCKED` (on for P/D prefill; P
queueing outside bursts 0.22 → 0.083 s [measured `recipes/DeepSeek-V4.1-Flash-PD.md`]; needs the delayer off),
`ATOM_DP_SESSION_PREFIX_OWNER_TOKENS` 0 (off) / `_MAX_EXTRA_REQS` 16 (a new session goes to the rank whose
completed prefills cover the longest prefix of its prompt, where that is worth the load it adds,
`atom/model_engine/dp_routing/prefix_owner.py`; not measured).

## Host-side settings

Host laws price the host time their records ran, so these are **unpriced** in a what-if:
- `ATOM_GC_FREEZE` (1): before it, gen-2 pauses measured 242.8 ms in the EngineCore and up to 596 ms (979 ms in
  a worker) [measured]; `ATOM_GC_THRESHOLD` makes passes rarer, not cheaper.
- `ATOM_FRONTEND_PREFIX_HASH`, `ATOM_PREFIX_FAST_WALK`, `ATOM_PREFIX_WALK_MEMO`, `ATOM_TOKENIZE_CACHE_*`,
  `ATOM_DETOKENIZER_DELTA_REUSE` ("1.74x at one token per update" [measured]).
- Overheads to keep off in perf runs: `ATOM_ENABLE_METRICS_DEVICE_TIMER`, `--enable-request-context-metrics`,
  `--sampler-independent-noise`. The torch and RTL profiler switches are keyed (calibration).

`ATOM_NUMA_BIND` (1), `OMP_NUM_THREADS` and `GPU_MAX_HW_QUEUES` are keyed environment (calibration). Unbound
workers "on the far [NUMA node] launch late every step" [doc].

## Not measured anywhere in ATOM's docs

FULL vs TR_HYBRID; level 0 vs 3; eager vs graphs; KV dtype throughput; max_num_seqs or max_num_batched_tokens
sweeps at fixed load; long_prefill_token_threshold alone; mixed prefill/decode; short-first; SLRU; the
adaptive admit policy; `ATOM_DP_SYNC_INTERVAL`. A what-if on the free ones is new evidence; label it as
simulated.
