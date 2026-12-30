# P/D ratio, KV transfer, Mooncake Store and other KV tiers

What each setting does to performance, and its Compass tier (`coverage.md`: **free**, **unpriced**,
**readings**, **calibration**, **refused**). A tier here is under step linear laws; `coverage.md` section 3
gives each under the step roofline. Paths are this repository's at `coverage.md`'s check point. Evidence tags:
[doc], [code], [measured], [sim], [unknown]. "Flash-PD" is `recipes/DeepSeek-V4.1-Flash-PD.md`, "PD-SA"
`recipes/DeepSeek-V4.1-Flash-PD-SA.md`, "PD-Max" `recipes/DeepSeek-V4-Agentic-PD-Max.md`; their figures are
AgentX/InferenceX single runs on MI355X with forced acceptance unless stated.

## Read first

- **In a simulation the P/D transfer is Compass's `compass` connector**: a FIFO per rank-pair link priced from
  the `--network` file (latency + bytes / bandwidth, optional NIC fan-in). Mooncake's own transport settings
  do not run. `deploy.sh` writes each instance's `--kv-transfer-config` and refuses one among ATOM's
  arguments; from `PREFILL_KV_EXTRA` / `DECODE_KV_EXTRA` a simulated instance honours only `pd_admission`,
  `enable_chunked_transfer` and `chunked_admission_timeout_s` and names each other key it drops on stderr.
- **Early handoff is on by default** (`ATOM_PD_EARLY_HANDOFF=1`) in ATOM and in a simulation
  (`compass/engines/atom/drive/runfile.py`). The latest Flash-PD stack and every PD-SA point ran with it **off**:
  set 0 to reproduce them. In simulation it needs a router LP: a 1P1D without `--dp-aware` hangs
  (jgong5/ATOM#4426, open), and the hit column misreports cached tokens under it (#4430, open). A pipelined (PP)
  prefill refuses it; ADVICE.md leaves it out of a search: a deployment that runs it waits for that support,
  and one that runs without it states 0 in each prefill side's `env` (`coverage.md` section 5).
- **An omitted `kv_connector` means MoRI-IO**, not Mooncake (`atom/kv_transfer/disaggregation/factory.py`).
  MoRI-IO is refused in simulation and by DeepSeek-V4.1.
- **The engine's prefix-cache hit rate counts HBM only.** Read a tier's contribution from the realised hit
  (prompt tokens actually prefilled) [doc `recipes/MiniMax-M3-Agentic-InferenceX.md`].
- **UMBP is refused in simulation** (`umbp_pool`, `umbp_offload`): a simulated runner builds only the `compass`,
  `lmcache_mp`, `lmcache_offload` and `mooncake_store` connectors (`compass/engines/atom/runner/overrides.py`).
- **A Mooncake Store that keeps the model's request state is refused in simulation**: Kimi-K3's, and
  MiniMax-M3's under DSpark's `draft_window_state` (`_store_shell` in `compass/engines/atom/run/__init__.py`;
  ATOM's `store_state_tier`).
- **`ATOM_PD_PRODUCER_DEFER_OUTPUT`** (0): a producer whose attention keeps recurrent state (Kimi-K3, GDN
  hybrids, DeepSeek-V4.1's CSA2) holds each hand-off request's first token in flight, instead of decoding it,
  only when it is 1; a paged producer always defers, a pipelined one never (`atom/utils/envs.py`). Scheduler
  code: free.
- **Stale text**: `recipes/DeepSeek-V4.1-Prefix-Spread-Store.md` says V4.1 cannot combine the Store with
  Mooncake P/D; the code admits `multi` = [mooncake, mooncake_store] and Flash-PD, PD-SA and 6P16D run it.
  Recipes still set variables no tree reads (`ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS`, `ATOM_GPU_UUID_ORDER`,
  `ATOM_PD_ENDPOINT_RECOVERY`, `OFFLOAD_ASYNC_UNPACK`, `ATOM_PREFILL_SHORT_BYPASS_TOKENS`,
  `ATOM_PD_EARLY_HANDOFF_SPECULATIVE`).

## Choosing the P/D ratio

What the recipes measured (DeepSeek-V4.1-Flash AgentX, MI355X):
- **Read P load** as new prefill tokens/s per rank over the per-rank prefill ceiling (46K tok/s per rank for a
  DEP4 P), with P's busy fraction and its waiting queue [doc Flash-PD].
- **P saturated → add P.** At c768 and c1280 P was busy 97-99% with 18-27 requests waiting: "TTFT tails come from
  P queueing; more P capacity, not D, raises y there" [measured Flash-PD]. PD-SA: P is the limit from c1280
  (busy 0.91-0.93 at c1280, 1.00-1.01 at c2048) [measured].
- **D saturated → add D.** c2048 on 18 GPUs: D at 126.5 rows per rank and ~52 ms per step while P was nearly idle
  [measured Flash-PD].
- **Spare P shows in TTFT and interactivity, not throughput per GPU**: at c512 both P ran at ~0.47 of capacity
  and "the gain shows in x and TTFT rather than in y" [measured].
- **Smaller P raises throughput per GPU; larger P protects TTFT.** c1-c64: P DEP4 → one DEP2 bought ~+20% y per
  GPU at the same x; at c256 one DEP2 gave +15% x, +22% y but TTFT mean +32% (P busy 0.61 vs ~0.33). At c1280,
  2× DEP4 → DEP4 + DEP2 saved two GPUs, y +11.5%, but P load reached 0.80/0.89 and TTFT mean doubled [measured
  PD-SA, Flash-PD].
- **Use identical P instances**: the router balances P by in-flight count, not capacity; in a mixed layout the
  DEP4 took ~64% of arrivals [measured Flash-PD].
- **Wide P instances lose slots to DP lockstep**: at c2048 P tokens were at 0.71 of capacity while busy 98-99%,
  "26% of the token slots are lost to imbalance between ranks" [measured Flash-PD]. Even so 4× DEP2 P was worse
  than 2× DEP4 there [measured PD-SA].
- **Extra D costs throughput per chip when D is not the constraint**: V4-Pro 1P2D at c256 bought +34%
  interactivity for −27% tok/s/chip [measured PD-Max].
- **Low concurrency may not need P/D**: below ~32 concurrency one node gave ~2× tok/s/chip; "PD earns its keep
  from 64 up" [measured PD-Max]. V4.1 1P1D (4+4) vs one DEP8 at C256: P/D better on TTFT mean/p50/p90, the
  single instance better on p99 TTFT, ITL (6-12%) and tok/s/GPU (3-4%) [measured Flash-PD].
- **P's own prefix cache can cap P**; a Store sized to concurrency keeps P's recompute low (below).

In Compass the instance counts are **free** (`deploy.sh` repeats `--prefill` / `--decode`; "x and y move no
key"), so the ratio is the cheapest what-if there is, once each side's configuration has laws.

## Summary

| Setting | Default | Effect | Tier |
|---|---|---|---|
| P/D instance counts (xPyD) | aggregated | the saturated side sets the metric (above) | free |
| Aggregated → P/D | — | P/D wins from ~64 concurrency up | calibration (relay term) |
| `ATOM_PD_EARLY_HANDOFF` (P) | 1 | D allocates and pulls while P computes: P finish → first token 0.309 → 0.136 s | free in `deploy.sh run` with a router LP (1P1D without `--dp-aware` hangs, #4426); hit column wrong (#4430); refused beside a PP prefill |
| `enable_chunked_transfer` (P) | false | P publishes finished chunks while later ones compute; P admission gated by D's reservation | free (`PREFILL_KV_EXTRA`); not beside early handoff |
| `pd_admission` (D) | disabled | bounds the KV that pending receives reserve on D | free (`DECODE_KV_EXTRA`) |
| `chunked_admission_timeout_s` | 300 s | failure mode only | free |
| Hand-off hold (deferred free; no knob) | — | P's KV held until D's pull lands | modelled (the simulated connector defers free) |
| Mooncake transport: `protocol`, `num_worker_threads` (16), staging pools, `ATOM_PD_SEND_PROCESS`, MLA staging/landing, `ATOM_PD_WRITE_EVENT_FENCE`, `ATOM_PD_FAILED_WRITE_HOLD_S`, HCA/rail selection, `ATOM_MOONCAKE_MATCHED_RAILS`, `MC_*` | various | reliability and per-transfer overheads | unpriced (set the link in `--network`) |
| `ATOM_PD_LATE_KV` + router `--atom-pd-concurrent` | 0 / off | D gets the request 4-11 ms earlier, no end-to-end change | unverified |
| `kv_connector` moriio | default when omitted | — | refused |
| Mooncake Store on P (`ATOM_KV_OFFLOAD=mooncake_store`) | off | extends P's prefix cache: fewer recomputed tokens, lower TTFT | readings + a Store entry (calibration without one); refused where it keeps the model's request state (Read first) |
| Store capacity, master lease/eviction flags | — | too small → LRU eviction, recompute, P saturates | free (a copy of the entry) |
| Store protocol, chunk tokens, pools, owners, copy/load workers | 256 tokens, 1024/256 MiB, 1/1 | per-chunk cost and contention | calibration (new entry from a record) |
| `OFFLOAD_MIN_LOAD_TOKENS` | 512 Store / 8192 else | load vs recompute cutoff | free (ATOM policy) |
| `ATOM_OFFLOAD_LOAD_EVENT_WAIT`, `ATOM_OFFLOAD_LOAD_WAIT_HOLD` | 1, 1 | landed loads prefill a forward earlier: TTFT mean −20.2% | free (off beside the prefill delayer under DP, #4672) |
| `ATOM_OFFLOAD_MIDFORWARD_LOAD` | 0 | Store loads start during a forward: TTFT of loaded requests −13-20% | refused |
| `ATOM_STORE_ASYNC_RENEW` | 0 | lease renewal off the scheduler thread | refused |
| `max_pending_saves` / `OFFLOAD_MAX_PENDING_SAVES` | unbounded for the Store | save admission | free (ATOM policy) [unverified for the Store shell] |
| `ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK` / `_MAX_FRAC`, `OFFLOAD_LOOKUP_*` | 0.7 / 0.15; 2 s, 32, 32 | early loads vs running work; lookup wait vs hit | free (ATOM policy) [unverified] |
| `ATOM_STORE_SAVE_BATCH_CHUNKS`, staging buffer sizes | 0; 48 MiB | worker-side copy mechanics | unpriced |
| `ATOM_DP_IDLE_WHEN_BLOCKED` | on for P | a blocked rank idles instead of forcing DP dummies: P queueing 0.22 → 0.083 s | free |
| `--dp-load-balance share_cache` / `prefix_spread` | least_requests | place by what the shared tier holds | free |
| LMCache MP server flags | — | CPU tier size, eviction watermark | free |
| `lmcache_offload` tier | off | +18.6% throughput at MiniMax-M3 c40, no gain ≤ c32 | readings + an entry fitted from logs; refused at DP > 1 and on a layout other than dense, MiniMax-M3's or Kimi-K3's |
| UMBP offload tier | off | pays above HBM working set | refused (no simulated connector) |
| `--enable-rapidserve` | off | P and D on separate streams of one GPU set | readings; laws unverified; `--disagg-constrained` refused |

## Producer side and the hand-off

**`ATOM_PD_EARLY_HANDOFF`** (1; router kill switch `ATOMESH_ATOM_PD_EARLY_HANDOFF`). P answers at its first
prefill commit; D allocates and pulls KV while P computes. Asked per request only when D declares
`chunked_receive` and D's TP is a multiple of P's (`atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py`).
Same-host 1P1D: P finish → first token 0.309 → 0.136 s [measured Flash-PD]; TTFT mean 543 → 495 ms (−8.8%) at
1P1D c256 with ITL and throughput flat, ~−19% on 4P8D c256, earlier revisions [measured
`docs/environment_variables.md`]. Under bursts D reserves pages for requests still on P (D's mean waiting
requests 1.1 → 7.5) [measured]; PD-SA lists it as a cause of high TTFT and advises 0. Set
`--timeout-keep-alive 75` on P and D (router pool idles 50 s): send errors 103 → 0 [measured Flash-PD].

**`enable_chunked_transfer`** (false; P turns it on implicitly under early handoff in ATOM). Each finished
prefill chunk is published while later chunks compute; P waits at `admission_ready` until D has reserved its
pages, so P admission is gated by D capacity; pages are pinned from the first forward. Shortens the hand-off for
long prompts [doc, magnitude unknown]. Needs chunked prefill.

**Hand-off hold** (no knob). A finished P request keeps its KV in `deferred_free_blocks` until D's pull completes;
gauges `atom:requests_deferred_free`, `atom:kv_cache_blocks_deferred_free`. It "can be seconds when the decode
is full" and can block new prefills [doc `docs/scheduling_kv_cache_guide.md`].

**`num_worker_threads`** (16 Mooncake, 4 MoRI-IO), staging pools (min(workers × 8 MiB, 256 MiB) per GPU from the
KV budget), **`ATOM_PD_SEND_PROCESS`** (0; MiniMax-M3 PP send path in its own process, 1 GiB KV budget per P
GPU), **`ATOM_PD_MLA_STAGING`/`_LANDING`** (1/1; fewer RDMA descriptors, ≤256 MiB P staging and 256 MiB D landing
from KV), **`ATOM_PD_MINIMAX_LANDING`** (0). Throughput effects [unknown]. Unpriced: the simulated connector
does not run them, and their KV-budget cost is not in the readings key.

**`state_transfer_slots`** (0; MoRI-IO producer of a KDA/GDN model): finished requests' state moves out so live
slots return to admission. MoRI-IO only (refused in simulation).

## Decode side

**`ATOM_PD_WRITE_EVENT_FENCE`** (1). D posts each receive's write request after a per-receive event instead of
`torch.cuda.synchronize()`; the synchronize version "stalled all eight DP ranks for 8-21 ms several times a
second" [doc Flash-PD]. The wait itself is required: without it 33 of 1231 transfers arrived partly overwritten
[measured `recipes/pd_disaggregation_guide.md`]. Unpriced.

**`pd_admission`** (`enabled`, `max_pending_kv_fraction` 0.15 by default when enabled, `max_pending_kv_bytes`,
`num_reserved_decode_tokens`). Mooncake reserves D's destination blocks before P writes, so "a backlog of
pending receives can hold most of D's KV pool while few requests decode" [doc]. The budget defers new receives
past it: protects the decode batch and ITL, can delay TTFT [magnitude unknown]; never preempts; needs D PP=1,
DCP=1, PCP=1, SP=1. D's `--max-num-seqs` already caps running plus parked receives. Free in simulation
(`DECODE_KV_EXTRA`).

**`ATOM_PD_FAILED_WRITE_HOLD_S`** (60 s): D holds a failed receive's pages this long; failure mode only.
Unpriced (no failures are simulated).

## Fabric (real deployments; unpriced in simulation)

- HCA selection (`ib_enable_alternate_hca`, `ib_hca_count`, `ib_device`, `ATOM_MOONCAKE_IB_DEVICE`) and
  `ATOM_MOONCAKE_MATCHED_RAILS` (`auto` in every recent V4.1 recipe): reachability and rank pairing; matched rails
  do "not establish a throughput improvement" and add ~30 s startup with 8 rails [doc
  `docs/mooncake_matched_rails.md`]; lazily registered rails once took 35-86 s, past the 60 s lookup timeout.
- `MC_TRANSFER_TIMEOUT` (30 s; recipes 300 from c256), `MC_NUM_QP_PER_EP` (must be 1 with a Store: at 2
  concurrent Store reads "stalled for 30-60 s and failed"), `MC_RDMA_NOTIFY_ENABLED=0`, `MC_DISABLE_HIP=1`
  (Mooncake's intra-node HIP path returned garbled output), `MC_MAX_MR_SIZE`.
- ATOM's Mooncake connector has no XGMI/IPC path: a single-node P/D split still moves KV through the NICs [code].
  Compass prices that with `--kv-over-network`.

## Mooncake Store (prefix-KV tier on P)

**On/off** (`ATOM_KV_OFFLOAD=mooncake_store` + `ATOM_KV_OFFLOAD_EXTRA_CONFIG`, or the `multi` connector). P
workers put and get 256-token chunks to owner DRAM; lookups run in the scheduler; a loaded prefix is published
into the HBM prefix index. Prompt-cache reads 96-98% across the AgentX ladder; loads land at 45-49 GB/s per NIC
into HBM [measured]. Costs 1.25 GiB per worker plus ≤48 MiB staging per thread from the KV budget. A `-800`
read falls back to recompute: at c768 ~43% of P0's Store reads were recomputed [measured Flash-PD]. P only; DCP>1
refused; `MC_NUM_QP_PER_EP=1`. In simulation: readings (the readings key records the offload connector) plus a
Store entry fitted on a record; without the entry, calibration. On one DeepSeek-V4.1 server, which holds no P/D
connector before it, the Store can also move the mono entry: a calibration there (`coverage.md` section 1).

**Capacity** (owner mounts, outside ATOM). 256 GiB at c768: LRU eviction after AgentX's 300 s idle gaps raised
uncached prompt tokens per request from ~3.3K to 10-11K and P saturated [measured Flash-PD]; 1 TiB at c768
starts evicting after ~60 min at 96.8% prompt-cache hits [measured PD-SA]; 2 TiB at c2048 filled after ~40 min.
MiniMax-M3.1 1P2D (Compass, LLM-Booster #841): 800 GiB per pool holds C240, 1024 holds C280, 1152 holds C300
(+14%) once Store contention and the P→D send bottleneck are solved [sim]. Store on the P/D hosts vs a separate
host: "About -2%, within noise" [measured Flash-PD]. Owner setup: ≤512 GiB per NIC, THP owners, owner NICs
apart from requester NICs. Free in simulation: edit `capacity_bytes` in a copy of the entry
(`scripts/compass/PD_CONFIG_SEARCH.md`). Compass models leases and high-watermark eviction
(`compass/engines/atom/kv/mooncake_store_server.py`); it does not model owner contention (a law fitted with one P
instance prices three), Store failures or fragmentation.

**`OFFLOAD_MIN_LOAD_TOKENS`** (512 for the Store and UMBP, 8192 otherwise): the smallest hit worth loading.
V4.1-Flash TP2/DPA2, idle target, TTFT load vs recompute [measured `recipes/DeepSeek-V4.1-Prefix-Spread-Store.md`]:

| Missing tokens | Load | Recompute |
|---:|---:|---:|
| 3072 | 399 ms | 277 ms |
| 6144 | 396 ms | 367 ms |
| 8192 | 386 ms | 407 ms |
| 8192, owner decoding | 756 ms | 1,526 ms |

**Save admission** (`max_pending_saves` / `OFFLOAD_MAX_PENDING_SAVES`, with DSV4 `slot_sidecar_staging_slots`).
V4-Pro 1P1D c256, DSV4 in-process path: 2 / 1 slot → 8 / 4 slots took save rejections 6,758 → 160, tok/s/chip
21,599 → 30,686, TTFT p90 192.8 → 36.0 s, hit 91.0 → 94.6% (a longer trace may account for a fifth of the gain)
[measured PD-Max]. The Store path is unbounded by default.

**Load-wait hooks** (`ATOM_OFFLOAD_LOAD_EVENT_WAIT`, `ATOM_OFFLOAD_LOAD_WAIT_HOLD`, both 1). A landed load
prefills one forward earlier; the hold waits for started loads at most one tick. 1P1D (P DEP4 with Store, D
DEP4) V4.1 c256: TTFT mean −20.2%, p90 −24.9%, ITL −1.0%, throughput +0.55% [measured
`docs/environment_variables.md`]. Modelled by `compass/engines/atom/kv/load_wait.py`; a DP member with the prefill
delayer on runs as if off (#4672, stated in the run record).

**`ATOM_OFFLOAD_MIDFORWARD_LOAD`** (0): TTFT of Store-loaded requests −13-20% in a stand-alone P A/B [doc PD-SA];
refused in simulation. **`ATOM_STORE_ASYNC_RENEW`** (0): refused in simulation.

## LMCache and UMBP

**LMCache** (`lmcache_offload` in-process, `lmcache_mp` server; P only in P/D). MiniMax-M3 TP4 aggregated: c40
+18.6% throughput over c32 at the same interactivity, realised hit 97.1% vs the engine's HBM-only 83.1%; at
c32 and below no gain and p90 interactivity −12% [measured `recipes/MiniMax-M3-Agentic-InferenceX.md`].
Without `PYTHONHASHSEED=0` the hit rate is zero; the MP server's default eviction watermark 0.8 "evicts a fifth
of a pool that is far from full" [doc]. `OFFLOAD_LOAD_WORKERS` 1 "is enough until the CPU tier serves real
traffic" [doc].

**UMBP** (`umbp_pool`, `umbp_offload`): refused in simulation (Read first); DeepSeek-V4.1 admits either only
alone, not beside a P/D connector.

## Not measured anywhere in ATOM's docs

`pd_admission`, chunked transfer, send workers, MoRI-IO, UMBP, RapidServe, batched or asynchronous Store saves,
TCP vs RDMA. A Compass what-if on the free ones (`pd_admission`, chunked transfer) is new evidence; label it as
simulated.
