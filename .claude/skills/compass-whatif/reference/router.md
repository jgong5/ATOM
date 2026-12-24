# The atomesh router and the serving frontend

What each router setting does to performance, its Compass tier (`coverage.md`), and how to attribute a
routing change to prefix hits, queueing or DP balance. Paths: `atom/mesh/src/...` at `coverage.md`'s check
point. Team evidence is LLM-Booster #945 / #929 / #930-#934 (cited `#945 c<comment id>`).

The #945 arms used below: DeepSeek-V4.1-Flash 2P1D, P 2× DEP2 + EPLB, D DEP8, gRPC Session, Mooncake Store,
AgentX c512, both pools `cache_aware`; a triple is cache / balance-abs / balance-rel thresholds.
- **A** (recipe): 1.0/0/1.0, no `--dp-aware`; the router picks the P instance by fewest in-flight requests, the
  engines pick ranks (P `share_cache`, D `least_requests`).
- **B**: `--dp-aware` 0.8/2/2.0, `--max-tree-size 268435456`. **C**: `--dp-aware` 1.0/0/1.0.
- **BE**: B with the decode rank left to the engine (`--engine-decode-rank`, open ROCm/ATOM#4174; at this head
  the same intent is `--dp-aware-pools prefill`, unverified in simulation).

## Read first

- **The router runs as real code** in a simulation, on the simulated clock (an LP under `--dp-aware` or with
  more than one instance a side, which needs `ATOMESH` built from this tree's `atom/mesh`). Most routing
  settings are **free** what-ifs on existing laws.
- **Compass's deploy owns some flags**: it runs the router with `--disable-retries --disable-health-check
  --disable-circuit-breaker`, sets the prepare-pool bounds and `--request-timeout-secs`, and refuses the
  limiters (`scripts/compass/_lib.sh`, `deploy.sh`).
- **`--backend` defaults to `sglang`**; ATOM workers need `--backend atom` (`atom/mesh/src/cliargs.rs`).
- **Unverified in simulation**: `--dp-aware-pools`, `least_load`, `--session-id-headers`, the session TTL, size
  and parent-mode flags, and the `agentic` policy are real router code that nothing refuses, but no simulated run
  at this head has used them. `--engine-decode-rank` exists only in open ROCm/ATOM#4174.
- **gRPC workers, `--atom-grpc-session`, `--kv-events`, `--kv-storage-weight`**: a simulated launch passes none of
  them, so their router paths keep wall-clock code (`tests/compass/rust_router.py`); the #945 gRPC sims ran on
  local branches. Treat as unverified.
- **In every #945 arm total hit and throughput stayed put**: routing moved where hits come from (HBM vs Store)
  and how queues spread, not how much is reused [measured + sim #945 c7721441688, c7797675160].

## Summary

| Setting | Default | Effect | Tier |
|---|---|---|---|
| `--policy`, `--prefill-policy`, `--decode-policy` | cache_aware | per-pool placement rule | free (except below) |
| cache_aware triple `--cache-threshold` / `--balance-abs-threshold` / `--balance-rel-threshold` | 0.3 / 64 / 1.5 | affinity vs fewest-in-flight: moves HBM share 56% ↔ 76% at equal total hit | free |
| `--dp-aware` | off | the router picks DP ranks (overrides the engine balancer) | free |
| Who picks the decode rank (`--dp-aware-pools prefill`, `--engine-decode-rank`) | router under `--dp-aware` | engine-picked D rank removes the ITL cost | unverified / open PR |
| `agentic` (prefill/regular pools) | — | token-cost placement: highest HBM share | free per #945 sims; unverified at this head |
| `dp_sticky` | — | session table: sticky P ranks | free |
| `round_robin`, `random` | — | no load signal | free |
| `prefix_hash` | — | consistent hash on the first 256 tokens with a load bound | free (not exercised) |
| `power_of_two` | — | on ATOM effectively uniform random (no `/get_load`) | refused |
| `least_load` (decode) | — | lowest prompt tokens charged + 512 × in-flight | unverified |
| `--max-tree-size`, `--eviction-interval` | 67,108,864 chars, 120 s | affinity memory per worker | free |
| `--kv-events` (+ `--kv-storage-weight`) | off (0) | place by the engines' real block caches (+ Store) | unverified |
| `--atom-pd-rank-mapping-policy idx2idx` | none | D first, P ranks matching D's index | unverified |
| `--api-server-count` (engine) | 1 | 1 at c512 fell ~12k → ~5k tok/s/GPU in 1 h; 4 stayed flat | unpriced (one API server a side is simulated) |
| HTTP + encoding ingress vs gRPC (`grpc://`, `--atom-grpc-session`) | HTTP | parity at c256 | unverified (gRPC) |
| Prepare pool `--prepare-*`, `--request-timeout-secs` | 250 ms queue, 5 s, 10 slots/thread | 503/504 under agentic bursts | refused (deploy sets them) |
| Limiters `--max-concurrent-requests`, `--rate-limit-tokens-per-second`; retries, health checks, circuit breaker | off / 5 retries / 60 s | reliability | refused |
| Engine `--timeout-keep-alive` vs the router's 50 s idle pool | 5 s | send errors 103 → 0 at 75 s | unpriced (no transport failures simulated) |
| Router CPU (prepare, relay, SSE) | — | ~0.9 ms prepare per request at c256 (gRPC) | not priced unless `COMPASS_ROUTER_QUEUE=1` |

## Policies

**cache_aware** (`atom/mesh/src/policies/cache_aware.rs`). Load signal: requests this router has in flight on
the worker, event-driven, never polled. A P worker counts a request from reservation until P's answer (early
handoff: until P's second line); a D worker from reservation (prefill time included) until the D response ends.
Per request: (1) if max − min > abs AND max > rel × min over the pool → least-loaded, random tie-break
(`imbalanced`); (2) with `--kv-events`, the worker with the largest device-cache share if above the threshold
(`kv_affinity`); (3) else the character-prefix tree: match ratio > threshold → holder (`affinity`), else
least-loaded (`relocate`). Every placement inserts the routing text for the chosen worker, so an
`imbalanced` or `relocate` placement re-homes the session. The tree counts characters, not tokens, and does
not see engine eviction or Store tiers; P and D have separate trees but **one threshold triple for every
pool**.
- 1.0/0/1.0 never routes by cache (the ratio cannot exceed 1.0): pure fewest-in-flight.
- Defaults 0.3/64/1.5: at c512 (~5 in flight per P rank, ~12 per D rank) no pool reaches a 64 gap, so placement
  is pure affinity with no correction [doc #945 c7554580750].
- 0.8/2/2.0: P 7 vs 3 is imbalanced, 6 vs 3 is not; D ranks may differ by almost 2×.
- Simulated hit split HBM/CPU %: A 56.8/39.2; B 75.7/20.3; BE8t (0.8/1/1.25) 66.5/29.5; I88a (0.8/2/2.0
  without `--dp-aware`) 70.9/25.1. Total hit 95.8-96.0% and tok/s within 0.6% for all 20 configs; sim vs
  hardware split within 1-1.9 points [sim + measured #945 c7721441688, c7722933154].
- Tails: 3600 s hardware p90/p99 A 1.48-1.67/8.41-9.56 s, B 1.52/9.03, BE 1.56/8.77, BE8t 1.47/8.38: no
  difference beyond A's run-to-run noise (p90 ±6.3%, p99 ±4.8%) [measured #945 c7797675160].
- Recipes: 1.0/0/1.0 (V4.1 PD, PD-SA, 6P16D Share-Cache); 0.8/20/2.0 with `--eviction-interval 300` (V4-Agentic-PD-Max,
  CI).

**agentic** (`atom/mesh/src/policies/agentic.rs`, `atom/mesh/docs/agentic_cost.md`). cost = in-flight prefill
tokens + uncached tokens + 512 × in-flight requests; minimum wins. Highest HBM share seen: with `--dp-aware`
80.7/15.3, without 67.8/28.2, tok/s 0.0/−0.2% [sim #945 c7721441688]. Needs router tokenization; keep
`--agentic-request-token-equivalent` equal to the engine's `ATOM_DP_LB_REQ_EQUIV`.

**dp_sticky** (`atom/mesh/src/policies/dp_sticky.rs`). A session table around an inner policy: P → least prefill
load, then fewest bindings; D → fewest bindings. Sessions stick to one P rank: hit split = A's, TTFT p50 +7.3%,
ITL +0.9/+2.8% vs A [sim #945]. Keyed on the first header of `--session-id-headers` (`x-session-id` when that
list is empty), with `X-Dynamo-Parent-Session-ID`; check which headers the simulated traffic sends
(`scripts/compass/_lib.sh` adds X-Dynamo-Session-ID only when aiperf is told to). `X-Correlation-ID` is a
per-request id in the HTTP router, not a session key.

**round_robin / random**. No load signal. Decode round_robin under `--dp-aware` (B'): D max-rank batch 16.60 vs
12.46 (A), max/mean p50 1.33 vs 1.07, ITL +7.9% vs A — output lengths vary, so equal counts are not equal load
[sim].

**power_of_two**. Loads come from each worker's `/get_load`, polled every `--worker-startup-check-interval`
(30 s); ATOM serves no `/get_load`, failed polls tie, so on ATOM it acts as uniform random [code, inferred].
Refused in simulation (wall-clock polling, `atom/mesh/src/policies/power_of_two.rs`).

**prefix_hash**. Consistent-hash ring on the first `--prefix-token-count` (256) tokens; the owner is kept while
its in-flight load ≤ (total+1)/n × `--prefix-hash-load-factor` (1.25). Needs router tokenization. No team
measurement.

## DP and P/D placement

**`--dp-aware`** (off). Registers one worker per DP rank (`url@rank`); requests carry `data_parallel_rank`,
overriding the engine's balancer and session affinity. B vs A on hardware: TTFT mean −5.9%, p50 +1.7%, ITL
+3.4/+3.1%, tok/s −0.4% [measured #945 c7653553305]; hits 75.5/20.5 vs 56.0-56.5/39.2-39.7; Store load wait
per hour 91 s vs 189-196 s, yet tails within noise [measured c7722933154]. The ITL cost is D rank imbalance:
D max-rank batch 15.67 vs 12.51, consecutive turns on the same D rank 95.6% vs 12.8% [sim]. C (`--dp-aware`,
1.0/0/1.0) keeps A's hit split: the shift comes from the affinity rule, not from the router choosing ranks.
Risk: at c768 (Store off) B put 1428/6702 and 6205/1341 requests on the two ranks of each P instance, −35%
throughput c512 → c768 [measured #945 c7685811105]. In simulation it needs `--disable-retries` and makes the
router an LP.

**Who picks the decode rank.** BE vs B: ITL −3.4/−3.8% [measured #945 c7653553305]; D running-request spread p90
9.4 → 2.7. BE ties A on the body, TTFT p50 +3.9% worse [sim]. With BE, P `--long-prefill-token-threshold 4096`
cut 3600 s TTFT p90 by 25.9% over 5 seeds, throughput and total hit unchanged; on A the same threshold made p90
+5.7% [sim #945 c7797675160, c7828741940]; hardware A/B pending. `--dp-aware-pools prefill` is at this head,
unverified in simulation; `--engine-decode-rank` is not.

**P/D relay** (no flag). ATOM pairs are pull-after-prefill: P runs the request with `max_tokens` 1, the router
moves P's `kv_transfer_params` into D's body, D pulls the KV and streams. The router adds a decision and two
HTTP round trips; P and D overlap only under early handoff or `--atom-pd-concurrent`. Simulated: the router's
hop is a stated per-request lookahead (`router_s`), or the fitted router queue under `COMPASS_ROUTER_QUEUE=1`
(`atom/mesh/src/compass_router.rs`).

## Frontend

**`--api-server-count`** (engine, 1). Front-end processes sharing the port; each parses, templates, tokenizes and
streams its own requests. DeepSeek-V4.1-Flash DEP4 c512: one process fell from ~12k to ~5k tok/s/GPU in 1 h,
four stayed flat over 40 min [doc `docs/serving_benchmarking_guide.md`]; recipes use 4 on D at c512+ (HTTP).
Watch `atom:stream_longest_silence_seconds`. Not modelled in Compass: `compass record` refuses > 1, and the
check passes it silently.

**HTTP + encoding ingress vs gRPC.** c256, 900 s: gRPC TTFT mean 518 ms (p50 297, p90 867, p99 5,587) vs HTTP +
ingress 531 ms (304 / 898 / 5,607); atomesh at 9-26% of one core, 0.9 ms prepare per request [measured, single
runs, PD-SA]. `--grpc-port` needs `--api-server-count 1`. `--atom-grpc-session`: one Session stream per
instance; hard limits 256 MiB of unsent request bytes per Session and 4096 unread outputs per streamed request.

**Tokenizer and SSE costs** are fitted host-law terms in Compass, not settings: fastokens, the segment cache and
tokenizer caches are not what-if axes there.

## How to attribute a routing change: hit, queueing or DP balance

Check total hit first, then its split, then queues, then per-rank balance.

1. **Hit effect** (did reuse change, and from which tier?)
   - Engine truth per request: total = `cached_tokens`, CPU = `lmcache_load_tokens`, HBM = the difference;
     series `atom:prefix_cache_cached_tokens`, `_offload_tokens`, `_full_tokens`.
   - Router: `mesh_route_branch_total{pool,policy,branch}` (`affinity` / `relocate` / `imbalanced` /
     `kv_affinity`), `mesh_route_prefix_match_ratio`, `mesh_route_cache_tokens_total` (HTTP only). A mix
     dominated by `imbalanced` means the triple acts as load balancing, not affinity.
   - Store: P `[LOAD-WAIT]` lines (`waits`, `timed_out`, `skipped`), share of requests with a Store load. In #945
     B halved hour-long load waits but burst loads were hidden behind queueing, so the tail change was not a
     load-wait effect [measured #945 c7722933154] — the explanation "B reduced Store waits" was retracted.
2. **Queueing effect** (did requests wait less, or elsewhere?)
   - TTFT split per request: router + P queue + P compute + KV transfer + D first token; Compass writes queue,
     prefill, kv_transfer and decode per request (`python -m compass.engines.atom.report.split OUT`). P queue ≈ 70% of
     TTFT in every #945 arm [sim].
   - Router: `mesh_worker_requests_active{worker}`, `mesh_worker_prefill_tokens{worker}`,
     `mesh_route_selected_worker_active_requests{branch}` (high on `affinity` = hits queue behind others).
     Engine: `atom:request_queue_time_seconds`, `atom:dp_queued_prefill_tokens{rank}`, running/waiting per rank.
   - Bursts decide tails: B/BE improved 900 s p90 by redistributing burst queues across ranks.
3. **DP-balance effect** (lockstep cost)
   - Decode: per-rank batch spread (max-rank batch, max/mean p50/p90) and ITL; D running-request spread.
   - Prefill: requests per rank per instance, the DP pair's step spread, idle-rank dummy steps;
     `atom:gpu_forward_seconds` per rank.
   - Who picked the rank: `mesh_selected_dp_rank_total{pool,worker,dp_rank}` (HTTP); the engine's
     `atom:dp_route_explicit` grows only when the router sends ranks. Stickiness: share of consecutive turns on
     the same rank vs 1/ranks.
4. **In simulation** `mesh_route_branch_total` and `atom:dp_route_explicit` are not harvested; use per-request
   step records and the split instead. Call a change only when all paired seeds agree, |mean| > 2% and the
   change exceeds the validated error; read tails only as multi-seed means (per-run p90 ±10%, p99 ±15-25%)
   [sim #945 c7685811105, c7797675160].
