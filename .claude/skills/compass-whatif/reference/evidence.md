# Evidence: measured and simulated effects of configuration changes

Collected 2026-12-18 from wuhuikx/LLM-Booster issues, ROCm/ATOM recipes and docs, and team notes. Numbers are
copied as the sources state them. Read a row before you quote it: most are single runs; many DeepSeek-V4.1 P/D
points used a forced acceptance length (3.51) above the real one (~2.87-2.89), which overstates decode speed.

Conventions: HW is MI355X unless stated. **real** = measured on hardware; **sim** = Compass (step-linear laws
unless stated; *m31-hour* / *m31-satfix* are #841's private branches); *estimate* / *replay* = an author's own
model, not Compass. y = tok/s/GPU over all P+D GPUs; x = P90 interactivity (1000 / ITL p90). AgentX = InferenceX
agentic replay (closed loop, multi-turn, idle gaps capped at 300 s). `LB#N` = https://github.com/wuhuikx/LLM-Booster/issues/N.

## 1. Scheduling and batching

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| P `--max-num-seqs` 32 → 64 | M3.1-Pro 1P3D (P PP8×TP1, D TP8×DCP8), DSpark k3 forced AL 2.53, AgentX C640 | 35,691 → 38,105 tok/s/GPU (+6.8%); P90 TPOT 40.9 → 49.1 ms; TTFT p50 29.4 → 11.2 s | real | LB#821 c7266394893 |
| D `--max-num-seqs` uncapped → 14 / 12 per DP rank | M3.1-Flash MI455X 1P1D (P PP4, D DEP4), DSpark K=7 AL 4.04, AgentX C256 | x +4.9% / +6.9%; tok/s/chip −1.9% / −10.8%; TTFT p90 5.28 → 6.61 / 11.24 s | real | LB#838 c7404428975 |
| D `--max-num-seqs` 48 → 128 per lane | DSV4.1 8P16D (4 P TP2 DPA2 EP2, 4 D TP4 DPA4), AgentX C1228, forced AL 3.51 | TTFT mean 2.42 → 2.15 s, P99 23.6 → 14.5 s; ITL 8.44 → 8.60 ms; output +0.5% ("not independently established as statistically significant") | real | ATOM `recipes/DeepSeek-V4.1-6P16D-C1228-Share-Cache.md` |
| D seats 80 → 112 + KV-aware admission + swap (ROCm/ATOM#4050, #4052) | Kimi-K3 MI455X 1P1D 16 GPUs, agentic c1024 | 1,050 → 1,120 tok/s/GPU; TTFT p50 5.64 → 3.19 s; same-day A/B +26.6% | real | LB#864 c7341759492 |
| P `--max-num-batched-tokens` 16384 → 24576 → 28672 | M3.1-Pro producer PP8 | µs per new token −5.5% / −7.0%; 32256 does not start (probe plans 53-97 GiB workspace) | real | LB#821 c7458870160 |
| P MNBT 32768 + delayer on → 16384 + delayer off | DSV4.1-Flash 1P1D (DEP4 + DEP4), C256 | TTFT 3.74 → 2.84 s | real | ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` (items 2, 4) |
| P `--long-prefill-token-threshold` unset → 8192 | same | P90 TTFT 3.2 → 1.5 s (stacked config; 12K threshold and 8K chunk gave nothing) | real | same (item 3) |
| P `--long-prefill-token-threshold` 8192 → 4096, router BE | DSV4.1-Flash 2P1D gRPC, AgentX c512, 3600 s | TTFT p90 −25.9% (all 5 seeds), throughput and total hit unchanged; with recipe router A: p90 +5.7% | sim | LB#945 c7828741940, c7797675160 |
| `--enable-dynamic-chunking` | Kimi-K2.5 MXFP4, P PP4×TP1, 128K/256K prompts | c1 128K throughput/TTFT +10.7%/+11.3% vs MNBT 16384; vs a 32K chunk +43.7%/+34.3% at c1, −15.5%/−19.1% at c4 | real | ATOM `docs/dynamic_chunking_guide.md` |
| `ATOM_PREFILL_DECODE_INTERVAL=4` + `MAX_QUEUE_MS=5000`, or `--prefill-admit-policy adaptive` | Kimi-K3.1 TP8 DCP8, AgentX c16 | tok/s/GPU 9063 → 8948 / 9037; TTFT p50 0.51 → 1.46 / 1.44 s; interactivity 48.4 → 57.3 / 56.6 | real | LB#584 c6967612804 |
| `ATOM_PREFILL_DELAYER_TARGET_FILL` 0.8 + `share_cache` + shared Store vs main | DSV4.1 DP4 aggregated, AgentX 1800 s | c256 throughput +5.2%, mean TTFT −50.9%; c512 +4.7%, −31.4% (arms also differ in routing and Store) | real | ATOM `recipes/DeepSeek-V4.1-Flash.md` |
| D DP placement balance knobs | M3.1-Flash MI455X 1P1D DEP4, C192 | busiest-rank excess 1.83 → 1.31; TTFT p90 −19%; tok/s/chip +1.9% | real | LB#838 c7345493044 |

## 2. Graphs and compilation

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| D capture sizes 16/24 step → dense to 24, then 28..48, 64, 96, 128 | DSV4.1-Flash 1P1D D DEP4, C256 | step at batch 17 2.67 ms faster, at 19 2.49 ms; graph memory unchanged | real | ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` (item 10) |
| Capture sizes stock → dense [1..18, 20, ..., 64] | MiniMax-M3 MXFP4 TP4 + EAGLE3, AgentX CONC 24 | +9.2% throughput, +50.7% interactivity (stock pads 9 → 16, 17 → 32) | real | ATOM `recipes/MiniMax-M3-Agentic-InferenceX.md` |
| Peak D batch reaching bucket 80 → 88 → 96 | M3.1-Pro 1P3D C320 | step 60.6 / 66.5 / 67.7 ms; capping at 80 est. −9% per token | real + estimate | LB#821 c7275888565 |
| `ATOM_PP_CUDAGRAPH=1` (P prefill graphs; a MI455X branch build, not on main or this head) | M3.1-Flash MI455X 1P1D, C192 | 132,571 → 136,322 tok/s/GPU; TTFT p50 0.60 → 0.36 s | real | LB#838 c7273877930 |
| `ATOM_MONO_ENABLE` off → on | Kimi-K3.1 TP8 DCP8 c64; GLM-5.2 TP4 C2 | Kimi +12%; GLM +15.9% output tok/s/user | real | ATOM `recipes/Kimi-K3.1.md`, `recipes/Agentic-GLM-5.2.md` |
| Decode rows crossing tuned-kernel limits (rows = seqs × (K+1)) | M3.1-Flash D DEP4 K=7; M3.1-Pro decode | crossing 64 rows +2.75 ms, 128 rows +1.22 ms; step 41.5 → 55.0 ms jump | real | LB#838 c7232762771; LB#821 c7410733499 |

## 3. KV and memory

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| D `--gpu-memory-utilization` 0.95 → 0.98 | M3.1-Pro 1P2D C560 | KV blocks +10%; P→D per request 1.60 → 0.95 GB; TTFT p50 5.1 → 4.3 s (a slow node confounds throughput) | real | LB#821 c7443178777 |
| `--gpu-memory-utilization` up (Kimi 0.85 → 0.88; GLM D 0.94) | Kimi-K3.1 TP8 DCP8 c16; GLM-5.2 1P1D decode | Kimi 8225 → 9063 tok/s/GPU; GLM D blocks +28% | real | LB#584 c6967612804; ATOM `recipes/Agentic-GLM-5.2.md` |
| VRAM near full vs memory-probe coverage | M3.1-Pro 1P3D C640 | VRAM 99.2-99.99%, KFD eviction, stage step 200 → 810 ms, never recovered | real | LB#821 c7453477458 |
| `--kv_cache_dtype` bf16 → fp8 | DSV4.1; Qwen3.8 | pool holds 1.84× / ~1.65× the tokens (capacity only; no serving speedup established) | real (sizing) | ATOM `docs/deepseek_v41_performance.md`, `recipes/Qwen3.8-Flash-Next.md` |

## 4. Speculative decoding

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| DSpark K 3 (AL 2.53) → 7 (forced AL 4.0) | M3.1-Pro 1P3D C640 | −6.9% throughput, TPOT −8.6%; decode step 39 → 51 ms; k7 needs AL > ~3.3 to beat k3 (golden AL at k7 is 2.94) | real + estimate | LB#821 c7519324007 |
| DSpark 4-token draft on | Kimi-K3 TP8 DCP8, AgentX C48 / C56 / C72 | output +41% / +36% / +21% for TTFT +55% / +97% / +220%; costs 25-29% of KV; rolls over past C72 | real | ATOM `recipes/Agentic-Kimi-K3.md` |
| EAGLE3 k=3 on | MiniMax-M3 MXFP4 TP4, random 8K/1K | C4 502 → 851 tok/s; C64 2433 → 2974; P99 TPOT C64 29.8 → 40.4 ms | real | ATOM `recipes/MiniMax-M3.md` |
| MTP-3 on | DSV4 TP8 FP8 KV 1K/1K | TPOT C4 19.66 → 7.25 ms, C256 57.55 → 43.06 ms (gain shrinks with concurrency) | real | ATOM `recipes/DeepSeek-V4.md` |
| Forced vs real acceptance | Kimi-K3 DSpark; DSV4.1 8P16D D | golden AL k=1..8: 1.84 / 2.45 / 2.87 / 3.22 / 3.44 / 3.54 / 3.78 / 3.88; DSV4.1 real D acceptance ~2.87-2.89 vs forced 3.51 on every PD ladder point | real | ATOM `docs/forced_acceptance_length.md`, 6P16D recipe |
| Faster decode on a producer-bound system (draft ring on GPU) | M3.1-Pro 1P3D C480 | P90 TPOT 23.9 → 12.4 ms, throughput +0.9%, TTFT p50 16.6 → 25.7 s | real | LB#821 c7322757655 |

## 5. Parallel layout, EPLB, TBO

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| `--enable-tbo` prefill / all | GPT-OSS-120B 2×MI355X, DP + EP MoRI | c256 +4.0% / −21.8%; c512 +16.9% / −8.7% | real | ATOM `recipes/TBO.md` |
| EPLB off → naive r0 / naive r64 / biased r64 | DSV4-Pro EP + DPA prefill 8k/1 | req/s +16.7% / +24.4% / +34.0% | real | ATOM `docs/eplb_guide.md` |
| D-side EPLB with decode stats, R=8 | DSV4.1 P 2×DEP4 + D DEP8, 2048 sessions | x +12.0%, tok/s/GPU +3.7%; hurts at 20-22 rows/rank (c768) | real | ATOM `docs/eplb_guide.md`; PD-SA recipe |
| Decode DCP8 vs DEP8 | M3.1-Pro decode-only | DCP8 faster below ~116 seqs/node, DEP8 faster above ~146 (22-33%); in a full 1P2D C480 run DEP8 fell to 25,597 vs 71,952 tok/s/GPU (P→D writes to TP1 receivers) | real | LB#821 c7550137454, c7576814600 |
| D DEP4 → DEP8 (8 → 12 GPUs) | M3.1-Flash MI455X 1P1D C256 | tok/s/GPU −45%, x +40%, TTFT p90 4.31 → 9.49 s | real | LB#838 c7369233104 |
| TP8 → DPA | DSV4-Pro 8 chips AgentX, forced AL 2.49 | c48 TP 20,308 tok/s/chip TTFT 1.1 s; DPA c256 44,722, TTFT 13.4 s | real | ATOM `recipes/DeepSeek-V4-Agentic-InferenceX.md` |
| Prefill layout | M3.1-Flash MI455X P-only, 157K context | PP2 64.6K, PP4 −7%, DEP2 −16%, TP1 +8% | real | LB#838 c7769579152 |
| PP stage split rebalanced | M3.1-Pro 1P3D C640 | +5.8%; PP imbalance 6.30 → 2.56 points (bundled) | real | LB#821 c7449734671 |
| D TP8 vs DEP8; P 1×DEP4 vs 2×DEP2 | DSV4.1-Flash 12-GPU P/D, c1-c1024 | roofline x: TP8 ahead at c1-c16, DEP8 at c64; P split within 1-3%; roofline x 1.26-1.84× optimistic, ranking matches the recipes | sim (roofline, laws) + real check | LB#899 c7475337051 |

## 6. Quantization and kernels

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| `--moe-backend mega` (P, then D) | DSV4.1-Flash 1P1D C256 | P forward 761 → 463 ms, TTFT −36%; D ITL 6.37 → 5.88 ms | real | ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` |
| MegaMoE A8W4 → A4W4 | DSV4.1-Flash P DEP2; P/D C2048 | single node 321 → 302 ms/step; P/D C2048 y 645.4K → 610.8K | real | LB#857 c7398818604, c7791078084 |
| Weight format MXFP8 → MXFP4 | MiniMax-M3 TP4, 8K/1K | C64 1929 → 2433 tok/s, TPOT 31.7 → 25.0 ms | real | ATOM `recipes/MiniMax-M3.md` |
| `ATOM_PA_FLYDSL` | MiniMax-M3 agentic | p90 interactivity +4.0% / +11.8% / +20.5% at C10 / C15 / C20 | real | ATOM `recipes/MiniMax-M3-Agentic-InferenceX.md` |
| `ATOM_M3_INDEXER_CP` | MiniMax-M3 TP4 FP8 KV | +3.7% / +12.3% / +16.7% interactivity at C15/24/28; 1.55× slower at batch ~2 | real | same |

## 7. P/D ratio and KV transfer

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| xPyD grid 1P1D … 6P2D (P DEP2, D DEP8) | DSV4.1-Flash AgentX c512/c768/c1280, 3600 s | per-GPU best: c512 1P1D +7.5% over recipe 2P1D (TTFT p50 2.5 s vs 0.4 s); c768 recipe 2P1D best; c1280 2P1D ≈ recipe 3P1D; +1 P: per-GPU −11-14%, TTFT p99 to 1/2-1/3; +1 D: per-GPU −27-35%, ITL −15-33% | sim | LB#899 c7475337051 |
| Real check of the c512 pick: 2P1D → 1P1D | same, c512 | per-GPU +3.3% (sim said +7.5%); TTFT p50/p90/p99 0.37/0.88/4.0 → 3.5/10.6/19.0 s | real | LB#899 c7475337051 |
| 12 → 10 GPUs (P DEP2), three ways | DSV4.1-Flash c32/c64 | y +20% in roofline, laws and real alike; TTFT P90 roofline +9.7-13.5%, laws +3.1-5.4%, real +3.9-9.2% (per-GPU gain is mechanical at fixed closed-loop concurrency) | sim + real | unpublished team note |
| P instance mix 2×DEP4 → DEP4 + DEP2 | DSV4.1 c1280 | y +11.5%, TTFT mean ×2, DEP4 took ~64% of arrivals | real | ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` |
| 1P1D → 1P2D | DSV4-Pro c256; M3.1-Flash MI455X C256 | V4-Pro +34% interactivity, −27% per chip; M3.1 x +27%, tok/s/GPU −37% | real | ATOM `recipes/DeepSeek-V4-Agentic-PD-Max.md`; LB#838 c7308255763 |
| `ATOM_PD_EARLY_HANDOFF` 0 → 1 | DSV4.1 1P1D C256 | P finish → first token 0.309 → 0.136 s; D waiting requests 1.1 → 7.5 | real | ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` |
| `ATOM_MORIIO_INCREMENTAL_PUSH_ALL=1` (D under UMBP; a MI455X branch build, not on main or this head) | M3.1-Flash MI455X 1P1D, C200 | P→D 47.7 → 4.5 GB/s; D hit 0 → 90.4%; +6.0% tok/s/GPU | real | LB#838 c7688636770 |
| Mooncake QoS / ZMQ socket cap | DSV4.1 P/D on pit2 | Store write timeouts (−800) in 4 of 5 records on some nodes; read failures made real TTFT 2-4× | real | LB#945 c7828741940; LB#857 c7468376762 |

## 8. Store and offload

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| Store 3,963 → 5,720 GiB | M3.1-Pro 1P3D C640 | +15% tok/s/GPU; TTFT p50 28.7 → 19.1 s | real | LB#821 c7379600249 |
| Store per pool 800 / 848 / 1024 / 1152 GiB | M3.1 1P2D, 1-h window | highest healthy concurrency C240 / C260 / C280 / C300 | sim (m31-hour) | LB#841 |
| Virtual speedups at the collapse point (C280 @ 848 GiB, base 118.7K) | M3.1 1P2D | prefill per-token ×0.8 125.7K; Store load ×0.5 125.1K; prefill fixed ×0.5 120.0K; P→D ×0.5 118.5K; decode ×0.8 116.7K (faster decode lowers throughput) | sim (m31-hour, `COMPASS_WHATIF`, not on this branch) | LB#841 c7259441080 |
| Store draft window + eviction tuning | M3.1-Flash NVFP4 1P2D, AgentX C220 | 75,045 → 99,896 tok/s/GPU (+33%); TTFT mean 14.0 → 4.2 s | real | LB#686 |
| Store transport TCP → UALink relay, new Store | M3.1-Flash MI455X, C200 | load 316 → 42 ms; E2E 63,235 → 194,410 tok/s/GPU | real | LB#838 c7798032449, c7830208570 |
| Load-wait hooks on | DSV4.1 1P1D + Store c256 | TTFT mean −20.2%, P90 −24.9% | real | ATOM `docs/environment_variables.md` |
| CPU/DRAM KV tier on P | Kimi-K3 MI455X c1024 (UMBP); Qwen3.8 TP1 (LMCache) | Kimi +42% (without it P hit falls 96% → ~15% after minute 20); Qwen 31K → 81K tok/s/GPU at c32 | real | LB#864 c7341759492; LB#156 c6306950878 |
| Save path `max_pending_saves` / sidecar slots 2/1 → 8/4 | DSV4-Pro P/D c256 | +42% tok/s/chip; TTFT p90 192.8 → 36.0 s | real | ATOM `recipes/DeepSeek-V4-Agentic-PD-Max.md` |
| Store 256 GiB → 2 TiB at high concurrency | DSV4.1 P/D c768-c2048 | 256 GiB at c768: uncached tokens/request ~3.3K → 10-11K, P saturated | real | ATOM `recipes/DeepSeek-V4.1-Flash-PD.md` |

## 9. Router and frontend

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| `--dp-aware` 0.8/2/2.0 (B) vs recipe A | DSV4.1-Flash 2P1D gRPC, Store, AgentX c512 | real: TTFT mean −5.9%, p90 −3.7%, ITL +3.4/+3.1%, tok/s −0.4%; hits HBM/CPU 56/39 → 75.5/20.5; sim: TTFT mean −5.5%, ITL +3.3/+4.5% | real + sim | LB#945 c7653553305, c7797675160 |
| 20 router / engine rank policies | same | tok/s within 0.6%, total hit 95.8-95.9%; affinity lifts HBM share 57% → 73-81%; router-picked D rank raises ITL 2-6% | sim (4 seeds) | LB#945 c7721441688 |
| Prefill policy dp_sticky → agentic / cache_aware with session migration | DSV4.1-Flash vLLM P/D C512 / C1280 | P hit 95% → 70-72%, y 308.2K → 76.9K, TTFT p90 21 → 343 s (each relocated session re-prefills ~125K tokens) | real | LB#857 c7341793269 |
| New-session placement by in-flight prompt tokens | DSV4.1-Flash vLLM P/D C1280 | y +7.3%, TTFT p90 21.3 → 12.4 s | real | same |
| Decode routing round_robin → cache_aware | M3.1-Flash 1P2D c240 | +4.4% tok/s/GPU, TTFT p90 ~1/3 lower, decode hit 58-76% vs 12-14% (opposite of DSV4.1) | real | LB#757 c7240274300 |
| `--api-server-count` 1 → 4 | DSV4.1-Flash DEP4 c512 | one process fell ~12k → ~5k tok/s/GPU in 1 h; four flat | real (doc) | ATOM `docs/serving_benchmarking_guide.md` |
| Prompt as `prompt_token_ids_b64` | MI355X 1P1D c512 | TTFT mean 6.93 → 1.18 s, +10.8% | real (PR) | LB#890 c7367634354 |
| Encoding-ingress stall | DSV4.1 8P16D C1228 | TTFT P90 44.7 s vs recipe 3.4 s, output −29.3% | real | LB#745 c7124298058 |

## 10. Workload and concurrency

| Change | Where | Effect | Kind | Source |
|---|---|---|---|---|
| C192 → C256 → C320 | M3.1-Flash MI455X 1P1D | 136K → 170K → 99K tok/s/GPU (C320 collapses); HBM hit 84 → 79 → 56% | real | LB#838 c7273877930 |
| C200 → C220 at 2.66 TiB Store | M3.1 1P2D | −17.5%; reuse 95.9 → 94.3%; each 1-point reuse drop ≈ +25% prefill compute | real | LB#626 |
| c256 → c512 → c768 | DSV4.1-Flash P/D 12 GPUs | x/y 257.7/151.9K → 203.6/273.1K → 160.7/375.9K; TTFT p90 0.67 → 2.11 → 5.89 s | real | LB#857 c7341793269 |
| AgentX 300 s idle-gap burst | DSV4.1 c512-C1228 | ~330 requests in one second at c512; 91-96% of p90+ TTFT requests sent at 300-450 s; C1024 never recovers, C512 recovers in ~3 min | real | LB#945 c7722933154 |

## 11. Where the simulator and hardware disagreed

What to trust: on the DSV4.1 recipe configurations, calibrated step-linear sims had per-GPU throughput within
1.1% in normal periods, ITL +0.5-6.4%, TTFT p50 7.7-9.8% high (IRSW4 prefill method) — while D batch sizes stayed
inside the recorded rungs (LB#899 c7521884238).
- **Store saturation and low state** (#841, private branch): the uncorrected sim showed no collapse at C280 @ 896
  GiB (137.3K) where hardware collapsed (98.1K); the real Store saturates at 8.86 loads/s vs the sim's 10.15, and
  P→D send contention was not modelled. After the fix: C240 +1.1%, collapse reproduced (LB#841 c7262169495,
  c7545031380).
- **Several P writing to one D** (DSV4.1 4P4D C1228): throughput +2.4%, TTFT P90 +1.7%, but D receive-KV wait
  P90 −72%, decode TTFT P90 −38%, D queue P90 −33%: the link is priced per rank pair, so fan-in congestion at D is
  missing unless the network file states NIC bandwidth (LB#745 c7140337948).
- **D law extrapolated beyond its recorded rungs**: c1280 3P1D sim y 170k vs real 524k/GPU, ITL 55 vs 6.9 ms; after
  a designed D calibration (rows 1-128): y +2.1%, ITL +1.5% (unpublished team note; see LB#899).
- **Store read failures (−800)** are not simulated: once they start, real TTFT splits from the sim (c768 p50
  1342 vs 654 ms); compare normal periods only (LB#899; jgong5/ATOM#4505).
- **Step roofline**: c512 recipe layout x 413 vs 230 (laws) vs 225 (real); D DEP8 step 4.78 vs 6.96 ms (c64), 8.46
  vs 15.1 ms (c512). M3.1-Pro DEP8/DCP8: roofline 0.95× vs real 0.64× — uniform routing hides expert imbalance
  (LB#867 c7370955196).
- **Router tails**: sim vs real A→B TTFT p90 off by −9.2 points (wrong sign), p99 by +18.6; across send-order
  seeds p90 moves ±10-15 points; the sim drains the 300-480 s burst 10-30% faster (LB#945 c7685811105,
  c7653553305). A local sim before the real B said p90 −19.6%, ITL +6.2%; real: p90 −3.7%, ITL +3.4/+3.1%.
- **Fit biases** that inflated sim TTFT p50 (+70% → +11% after fixes) while y stayed within 1.8%: D host loop
  priced 2×, small Store loads priced ~6× slow, the sim frontend tokenizing prompts the real P never encodes
  (unpublished team notes).
- **Real data goes stale when ATOM changes**: GLM-5.3-Flash TP4 c64 at the tip vs 9 real runs from an older tree:
  throughput +93%, TTFT p90 −93% (the tip serves 113.6M prefix-cached tokens vs 66.7M real). Re-record before
  comparing across trees.
- **Early handoff**: simulated at this head (`answers_early`), with two open defects: a 1P1D without
  `--dp-aware` hangs (jgong5/ATOM#4426), and cached prompt tokens read 0 on about half the responses (#4430; 52.7%
  of requests vs 12-15% real in an earlier run) while TTFT is unaffected.

## 12. Nonlinear effects

- **Bistable prefill**: at the boundary, speeding only prefill or only decode tips the system into a low state;
  a queue wait above 4 s leaves the HBM prefix share at 0.01-0.18 (0.28-0.53 below 2 s) (LB#841). Real analogs:
  M3.1-Pro 1P2D C600 hand-off lock; DEP8 locking in a burst while DCP8 recovers.
- **Speeding the non-bottleneck side** leaves throughput flat and raises TTFT (draft-ring row, §4; EP16 decode
  step −11% gave +0.3% tok/s and TTFT p50 6.76 → 8.24 s).
- **Past saturation throughput falls** (§10).
- **Capacity cliffs**: Store reuse −1 point ≈ +25% prefill compute; VRAM near 99.9% → KFD eviction (~4× slower
  producer); D KV at 92% → preemption; kernel row limits at 64/128 rows.
- **Gains that change sign with load**: prefill TBO (+4.0% at c256, +16.9% at c512; decode TBO always negative);
  D-side EPLB (negative at 20-22 rows/rank); dynamic chunking (wins at c1, loses at c4); DSpark (rolls over past
  C72); indexer CP and FlyDSL PA (~0 or negative at small batch); long-prefill 4096 (helps with BE, hurts with
  router A); DCP8 vs DEP8 (crossover ~116-146 seqs/node).
- **Closed loop**: at fixed concurrency total throughput barely moves with GPU count (c512 total 3.00-3.48M for
  10-26 GPUs), so per-GPU throughput is mostly 1/GPUs until P saturates.

## 13. Contradictions between sources

- Decode layout for M3.1-Flash 1P1D: DEP4 ahead of TP4 + indexer CP (LB#757) vs TP4 + CP ahead everywhere (LB#781);
  MoE backend, metric and code differ.
- Expert imbalance: ≤1.6-1.8% for Kimi-K3 decode at c512 (LB#740) vs the main cause of the M3.1-Pro DEP8 lag
  (LB#867).
- Decode-side cache affinity helps M3.1 (LB#757, LB#838) and hurts DSV4.1 (LB#945).
- A4W4: faster on one node, lower y in P/D C2048 (LB#857).

## 14. No numeric evidence found

Block size (V4.1 forces 128); KV dtype throughput; `--cudagraph-mode`, `--enforce-eager`, compile level;
`--all2all-backend`; MoRI-IO vs Mooncake; DCP width sweeps; PP8 vs PP4; D `--max-num-batched-tokens`;
`--scheduler-delay-factor`; mixed prefill-decode; K sweeps at real acceptance; a clean EPLB A/B for M3.1 or Kimi;
TBO on DSV4.1 P/D; any Compass simulation of MI455X.

Measurement gotchas: DSpark draft weights loaded from NFS silently gave zero acceptance on one rank in 8 of 24
starts (LB#838 c7822026923); slow nodes (a D DEP8 step ~45% slower on one node; pit2 g01/g25 decode 1.35-1.41×
slower); 900 s windows read lower than 3600 s runs; a router listen backlog of 128 reset connections at the
c768/c1280 burst start (fixed to 65535).
