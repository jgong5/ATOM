# Parallel layout, MoE and expert parallelism, overlap, quantization, kernel switches

What each setting does to performance, which models support it, and its Compass tier (`coverage.md`:
**free**, **unpriced**, **readings**, **calibration**, **refused**). Paths are this repository's at
`coverage.md`'s check point. Evidence tags: [doc], [code], [measured], [unknown].
DPA = `--enable-dp-attention`; EP = `--enable-expert-parallel`; DEPn = DPA + EP on n GPUs.

## Read first

- **Almost everything here is in a law's key.** Under step linear laws a layout what-if is a calibration
  (GPU hours per side configuration; open item T21: whether a law transfers across TP width is unchecked).
  Under the step roofline it is new memory readings only, and the roofline gives an order, not levels.
- **Settings that change kernels but are not keyed: unpriced.** A law reuses its recorded kernels for them:
  MoRI high-throughput vs low-latency (both resolve to `mori`; `enable_low_latency` is not keyed), the
  `--eplb-config` contents (redundant experts, policy) and `ATOM_EPLB_*` (but DeepSeek-V4.1's, below),
  `ATOM_TBO_PREFILL_MIN_TOKENS`,
  `ATOM_TBO_TP_AR_MODE`, every `ATOM_MEGA_*` knob, the MoRI wire formats (`ATOM_MORI_FP4_DISPATCH`,
  `ATOM_MORI_COMBINE_QUANT`, `ATOM_MORI_V2`, `ATOM_MORI_V1_LL`), `ATOM_DP_LM_HEAD_MODE`,
  `ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD`, the `ATOM_DCP_*` prefill variables, the mono sub-variables outside
  DeepSeek-V4.1's mono entry (`ATOM_DSV41_MONO_INDEXER`; Kimi-K3's `ATOM_MONO_MLA_PREP`, `ATOM_MONO_MLA_POST`),
  `ATOM_PP_*` transport variables, `ATOM_M3_TP_SMALL_MOE`, and kernel selectors such as `ATOM_PA_FLYDSL`,
  `ATOM_DSV41_A8W4_ATTN`, `ATOM_GLM52_FUSED_INDEXER`, `ATOM_V4_INDEXER_QSPLIT`, `AITER_FLY_AR_PULL`. Under the
  roofline a few of them do move the price (`compass/engines/atom/run/modules.py` reads e.g.
  `ATOM_DP_LM_HEAD_MODE`, `ATOM_MORI_COMBINE_QUANT`).
- **DeepSeek-V4.1's mono decode is keyed where it serves** (`coverage.md` section 1): there its poll spacing
  (`ATOM_MONO_POLL_SLEEP_UNITS`) and, under TP, `ATOM_USE_CUSTOM_ALL_GATHER` are calibration changes, unpriced
  elsewhere. Where the hi monokernels serve instead, the key holds no mono entry, so switching them with
  `ATOM_DSV41_MONO_HI` is a calibration change. A setting that stops mono where it serves moves the key too,
  keyed list or not: under `--enable-eplb`, redundant experts above 0 or `ATOM_EPLB_DECODE_STATS=1` on DEP2 and
  DEP8, the layouts with EP where mono serves; `ATOM_DSV41_SIDE_STREAMS` above 0.
- **What Compass does not model here** (`atom/compass/design/15_parallelism_support.md`): EPLB rebalancing (no step
  routes a token; a law fitted under EPLB absorbs it on average); MoE routing skew (uniform routing understates
  the busiest rank's rows by ~10% in decode and ~27% in prefill at p50); DP spread and padding cost (open item
  T67); multi-node EP (T85). Expert imbalance matters a lot on some layouts (M3.1-Pro DEP8: max/mean 1.65-1.98)
  [measured LLM-Booster #867].
- **`ATOM_MEGA_MOE_QUANT=auto`** takes the checkpoint's declared activation quant: a4w4 for MXFP4 activations,
  such as MiniMax-M3.1's, else a8w4.
- **MiniMax-M3.1 amd-kernel switches** (`ATOM_M3_AK_*`, `ATOM_P1_*`, `ATOM_M3_DRAFT_*`, ...): nothing under
  `atom/` reads them, at this head or on ROCm/ATOM main; the amd-kernels plugin stack does (the amd-kernels 1P2D
  AgentX recipe's `env/d_env*.sh`, outside this repository). Compass keys them (`KERNEL_SWITCHES`) so
  plugin-based records stay apart.
- **Doc vs code**: `docs/context_parallel_guide.md` says PCP is DeepSeek-V4 only, but GLM-5.2 has a PCP recipe;
  `docs/distributed_guide.md` says `-tp 4 -dp 2 --enable-expert-parallel` spans EP over dp×tp, but the code folds
  DP into the MoE group only under DPA (`atom/model_ops/moe.py`), and no recipe uses EP without DPA.

## Summary

| Setting | Default | Effect | Tier (laws / roofline) |
|---|---|---|---|
| `-tp` | 1 | weights and FLOPs per GPU ↓, TPOT ↓, one all-reduce per layer; MLA keeps the full KV on every TP rank | calibration / readings |
| `-dp` (without DPA) | 1 | replicas; lockstep makes the busiest rank the step | calibration / readings |
| `--enable-dp-attention` | off | per-rank attention and KV, no attention all-reduce: throughput ↑ at high concurrency, TTFT ↑ | calibration / readings |
| `--enable-expert-parallel` | off | whole experts per rank, dispatch/combine; straggler ranks from imbalance | calibration / readings |
| `--all2all-backend` | auto (MoRI if it imports) | MoRI HT/LL, rccl (sync, no TBO), none (gather) | calibration (HT vs LL unpriced) / readings |
| `--moe-backend mega` | standard | FlyDSL MegaMoE: P forward 761 → 463 ms on V4.1 | calibration / readings |
| `ATOM_MEGA_*` | various | dispatch quant, decode rows, fused stages | unpriced |
| EPLB (`--enable-eplb`) | off | removes dispatch stragglers: +16.7% to +34% req/s on V4-Pro prefill | calibration (simulated without rebalancing) / refused (EP + EPLB) |
| `--eplb-config`, `ATOM_EPLB_*` | R=0, naive | redundancy and policy | unpriced / unpriced; on DeepSeek-V4.1 DEP2 and DEP8 where mono serves, R 0 → above 0 and `ATOM_EPLB_DECODE_STATS=1` calibration / readings (they stop its mono decode) |
| `-pp` (+ `VLLM_PP_LAYER_PARTITION`) | 1 | no TP comms, eager only: prefill-side | calibration (prefill or single server) / readings; refused on a decode side |
| `-pcp` (+ `ATOM_PCP_MOE_MERGE`) | 1 | long-prefill TTFT ↓, decode unchanged | calibration (designed-calibration route) / readings |
| `-dcp` (+ `--dcp-config`) | 1 | KV per GPU ↓ 1/dcp, more per-step collectives | calibration / readings |
| `-sp` (Ulysses) | 1 | heads ↔ sequence around attention | refused |
| MiniMax-M3 SP prefill (`ATOM_M3_SP_*`) | off | long-prefill comms ↓ | calibration (keyed off default) |
| `ATOM_M3_INDEXER_CP` | off | M3 indexer context parallel: +16.7% p90 interactivity at C28 (FP8 caches) | calibration where it turns on |
| `--enable-tbo prefill|all` | off | overlaps one micro-batch's comms with the other's compute | calibration / readings (analytical) |
| `ATOM_MONO_ENABLE` | 1 | fused decode kernels at listed widths | calibration (keyed env) |
| Checkpoint quantization, `--online_quant_config` | checkpoint | weight bytes and GEMM kernels | calibration / readings |
| Shared-expert fusion (`ATOM_FUSE_SHARED_EXPERT`, `ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4`) | 1 / 0 | one fewer GEMM | calibration (keyed off default) |
| `ATOM_USE_TRITON_MOE*`, `ATOM_MOE_GU_ITLV`, `AITER_USE_FLYDSL_MOE_SORTING`, `AITER_QUICK_REDUCE_QUANTIZATION`, `ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION`, `AITER_AR_1STAGE_MAX_*` | — | kernel selection | calibration (`PERFORMANCE_KEYS`) |
| `AITER_CONFIG_*` tuned tables | aiter's | per-op tuning | calibration (keyed by file content) |

## Parallel layout

**`-tp`** (1; 1..8). Shards every linear layer; one all-reduce (or fused AR + RMSNorm) per layer. Higher TP: TPOT
↓, throughput per GPU usually ↓. MLA models (DeepSeek, GLM-5.x, Kimi) keep one latent KV head, so every TP rank
holds the full KV and KV capacity per GPU does not grow with TP [doc `docs/context_parallel_guide.md`]; GQA
shards KV heads. Qwen3-235B TP8+EP8 vs TP4+EP4 (1000/1000, c256): TTFT 2452.83 vs 3214.23 ms, TPOT 20.55 vs
27.79 ms, total 22239.78 vs 16506.71 tok/s (totals, not per GPU) [measured `recipes/Qwen3-235b.md`]. Kimi-K3
needs TP8 to fit. Multi-node TP: cross-node collectives over RCCL; refuses DP, DPA, PP, PCP, mono.

**`-dp` / `--enable-dp-attention`**. DPA sets dp *= tp, tp = 1: each GPU a DP rank with its own scheduler and
KV, attention weights replicated, the MoE sharded over the flattened group (all-gather / reduce-scatter
without EP, all-to-all with EP). "DP buys throughput by queueing": DeepSeek-V4 one node, AgentX, forced AL
2.49 [measured `recipes/DeepSeek-V4-Agentic-InferenceX.md`]:

| Mode | Concurrency | tok/s/chip | ITL p90 | TTFT |
|---|---|---|---|---|
| TP8 | 48 | 20,308 | 36.1 ms | 1.1 s |
| DPA | 64 | 21,888 | — | 10.5 s |
| DPA | 256 | 44,722 | 97.6 ms | 13.4 s |

Lockstep: a step lasts as long as the busiest rank (`docs/distributed_guide.md`). Refusals: PP + DP, DPA + PP,
DPA + PCP; V4.1 refuses DP without DPA; Qwen3.8 refuses DPA. In P/D, M3.1-Flash MI455X 1P1D C256 D DEP4 →
DEP8 (8 → 12 GPUs): tok/s/GPU −45%, P90 interactivity +40%, TTFT p90 4.31 → 9.49 s [measured LLM-Booster
#838].

**`--enable-expert-parallel`**. Whole experts per rank; tokens exchanged only when EP spans real DP ranks
(DPA). With standard MoE "87% of a P forward went to the EP dispatch kernel" on V4.1 [measured
`recipes/DeepSeek-V4.1-Flash-PD.md`]. GPT-OSS-120B 2×MI355X: DP without EP beat DP+EP-MoRI, 17,560 vs 15,449
output tok/s at c512 [measured `recipes/TBO.md`]. Needs `MORI_SHMEM_MODE=ISOLATION`; FP8 MoE under MoRI v1 needs
`ATOM_FUSE_SHARED_EXPERT=0`.

**`--all2all-backend`** (auto | high-throughput | low-latency | rccl | none). auto picks MoRI if it imports and
`ATOM_DISABLE_MORI_EP` is unset, else falls back silently. rccl is synchronous: TBO is forced off and the routed
path refuses graph capture. V4.1 D TP8 at c1-c32 runs `none` with `ATOM_DISABLE_MORI_EP=1`. No backend-vs-backend
measurement exists [unknown].

**`-pp`** with `VLLM_PP_LAYER_PARTITION`. Splits layers into stages; requires `--enforce-eager` (no decode
graphs), so it suits prefill. Refuses TBO, kv_consumer, DP and DPA, and speculation except DSpark on Kimi-K3;
V4.1 and Qwen3.8 refuse PP. An even split can OOM rank 0 (GLM-5.2 PP4: use 18,20,20,20 [doc]). Knobs (unpriced):
`ATOM_PP_MAX_INFLIGHT` (Kimi-K3 PP8 prefill C88: "~15% more throughput" at 16 than at 8 [measured]),
`ATOM_PP_IPC` (MiniMax-M3 PP4×TP1 producer +6%, single unverified run), `ATOM_PP_SEND_ALLGATHER`. Prefill layout
on M3.1-Pro one node: DEP8 / PP8 throughput 0.60-0.63 [measured LLM-Booster #821]; M3.1-Flash MI455X P-only:
PP2 64.6K, PP4 60.2K (−7%), DEP2 54.2K (−16%), TP1 69.8K (+8%) [measured #838].

**`-pcp`** with `ATOM_PCP_MOE_MERGE` (1). Round-robin splits prefill tokens; every rank keeps the full KV; decode
runs unsplit. tp4·pcp2 vs tp8 on gfx942: −35 to −43% mean TTFT, up to ~49% throughput [doc
`docs/context_parallel_guide.md`]; "can hurt TPOT" on long outputs. Refused with DPA, decode TBO, by V4.1,
GLM-5.3-Flash, Qwen3.8, Kimi-K3/K3.1 DSA layers and the FP4 DSA indexer.

**`-dcp`** with `--dcp-config` (`interleave_size` 1, `enable_query_replication` true, `enable_project_before_merge`
true, `comm_backend` auto → mailbox on gfx950). KV per GPU and decode attention fall to 1/dcp; per-step Q gather
and LSE merge. Not worth it when KV is not the constraint [doc]. GLM-5.2 switches TP4 → TP4+DCP4 from C16; Kimi-K3
TP8+DCP8 from C8. M3.1-Pro decode-only: DCP8 faster below ~116 seqs/node, DEP8 faster above ~146, and DEP8's fast
region does not fit in HBM (DEP8 21.6M vs DCP8 40.6M tokens/node) [measured LLM-Booster #821]. Query replication
shrinks the KV pool ~5% (R1 tp8/dcp8 235,016 → 221,020 blocks). Refused by V4.1, GLM-5.3-Flash, Qwen3.8 and M3
with FP4 caches; speculation + DCP only on gfx950.

**`-sp`** (Ulysses). "Validated only on MiniMax-M3 MXFP4 at SP4" [doc]; needs tp 1, dp 1, MHA. Refused in
simulation.

**MiniMax-M3 indexer context parallel** (`ATOM_M3_INDEXER_CP`). Needs TP == 4, DCP 1, no DPA. TP4, FP8 caches
[measured `recipes/MiniMax-M3-Agentic-InferenceX.md`]: C15 / C24 / C28 p90 interactivity +3.7% / +12.3% / +16.7%,
throughput +0.67% / +0.24% / +2.7%; 1.55× slower at batch ≈ 2; with MXFP4 caches −0.4 to −2.9% ("leave it off").

## Overlap

**`--enable-tbo [prefill|all]`**. Two micro-batches on two threads: one's MoE dispatch/combine (or all-reduce)
overlaps the other's compute; a prefill splits only when some rank holds ≥ `ATOM_TBO_PREFILL_MIN_TOKENS` (8192).
GPT-OSS-120B, 2×MI355X, 1k/1k, output tok/s [measured `recipes/TBO.md`]:

| Layout | c256 prefill | c256 all | c512 prefill | c512 all |
|---|---|---|---|---|
| DP + EP MoRI | +4.0% | −21.8% | +16.9% | −8.7% |
| DP + AG/RS | +2.1% | −22.2% | +13.6% | −15.2% |

Decode TBO regresses (split and sync overhead). M3.1 TP4 AgentX c32 prefill TBO with min tokens 16384 (+ SP
prefill): throughput +2.4%, P90 interactivity +15%, P90 TTFT −35% [measured LLM-Booster #615, branch build].
Refused on GDN/KDA/QSA hybrids (Qwen3.5, Qwen3-Next, Qwen3.8, Kimi-K3/K3.1, GLM-5.3-Flash), with PP and SP; forced
off for rccl and for DPA + EP without MoRI; V4.1 allows prefill TBO only with multi-rank DPA; mono refuses decode
TBO. DPA + TBO recipes pair it with `GPU_MAX_HW_QUEUES=5` (keyed).

## MoE implementation and balancing

**`--moe-backend mega`**. FlyDSL MegaMoE owns dispatch, both GEMMs and combine. V4.1-Flash single DEP8 C256:
TTFT mean 1.875 → 1.268 s, ITL 7.81 → 5.97 ms, tok/s/GPU 883 → 952; in P/D, P forward 761 → 463 ms (TTFT −36%),
D ITL 6.37 → 5.88 ms; at a 32K chunk "falls back to the staged route and gives no gain"; GSM8K 95.5% vs 96.0%
[measured `recipes/DeepSeek-V4.1-Flash-PD.md`]. EP mega needs DPA when tp > 1 and MXFP4/A8W4 experts; pure-TP
mega is MiniMax-M3/M3.1 only. A4W4 vs A8W4: −19 ms per step on one node, but lower y in P/D C2048 (610.8K vs
645.4K) [measured LLM-Booster #857].

**EPLB** (`--enable-eplb`; `--eplb-config`: `num_redundant_experts`, `placement_policy` naive/biased/swap,
`rebalance_interval` 3000, ...). V4-Pro prefill 8k/1, EP + DPA: off 6.48 req/s, naive r0 7.56 (+16.7%), naive r64
8.06 (+24.4%), biased r64 8.68 (+34.0%); V4.1 DEP8 AgentX 135.1k → 138.5k tok/s/GPU; V4.1 D side with decode stats
R=8: P90 interactivity +12.0%, output +3.7%, 1.8% of D's KV blocks; each swap plan stalls the group 0.6-0.8 s
[measured `docs/eplb_guide.md`]. At c256-c768 (5-22 rows per rank) "the redundant layout's own cost cancels the
balance gain" [doc PD-SA]. Default stats count prefill passes only, so a decode-only D rebalances on the wrong
load unless `ATOM_EPLB_DECODE_STATS=1`. In simulation, `--enable-eplb` keys the laws and readings but no
rebalancing runs (`compass/engines/atom/runner/overrides.py` `eplb_runtime_unbuilt`), DeepSeek-V4.1 included
(jgong5/ATOM#4700). DeepSeek-V4.1's mono decode refuses redundant experts and decode statistics, so on its DEP2
and DEP8 either one moves the key (Read first).

**Shared-expert fusion**. `ATOM_FUSE_SHARED_EXPERT` (1) runs the shared expert inside the routed kernel; V4.1
c768 x/y 190.7/411.7K without, 199.2/416.3K with D fusion [measured PD-SA]. `ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4`
(0; M3.1-Flash recipe sets 1).

## Fused decode (mono)

**`ATOM_MONO_ENABLE`** (1). Fused per-layer decode kernels with peer mailboxes on the deployments a model's mono
gate admits (gfx950, listed TP, no PP/PCP/SP/decode TBO). Served: V4 pure TP8; V4.1 TP2/4/8 or DPA 2/8; M3 TP4 ≤ 12
rows; K3/K3.1 TP8 ≤ 64 rows; GLM-5.2 TP4/8 batch 1-2; Qwen3.8 TP1. V4.1 TP4 step 3.7 vs 10.9 ms at 1 request;
K3.1 c64 2713 → 3038 tok/s; GLM-5.2 C2 +15.9% [measured recipes]. **Cliff**: a V4.1 D TP8 mono run at c64 had 19%
of steps above 8 requests, the mono limit; x ~252 vs 431 for DEP8 [measured Flash-PD]. Keyed environment; on
V4.1 the mono entry is keyed too, and `ATOM_DSV41_SIDE_STREAMS` above 0 stops its mono (Read first).

## Quantization

**Checkpoint format and `--online_quant_config`** (`ptpc_fp8`, `per_block_fp8`, `mxfp4`). Fewer weight bytes →
decode bandwidth time ↓ and more KV. MiniMax-M3 MXFP4 vs MXFP8, 4×MI355, 8K/1K: C4 502.35 vs 448.82 tok/s, TPOT
7.50 vs 8.43 ms; C64 2432.75 vs 1929.04, 25.00 vs 31.69 ms [measured `recipes/MiniMax-M3.md`]. "The MI300 series
(CDNA 3) does not accelerate MXFP4" [doc]. Online quant uses the same runtime kernels as the matching checkpoint
format. Keyed through the quant config hash.

## Model support (recipes; refusals in code)

| Model | Prefill / aggregated | Decode | Refused or limited |
|---|---|---|---|
| DeepSeek-V4 / V4-Pro | TP8 low c; TP8 + DPA (+TBO) c64-256; P/D P DEP8 + mega + EPLB; PCP tp4·pcp2 | TP8 low c; TP8 + DPA from c64 | mono pure TP8 only; no PP; block forced 256 |
| DeepSeek-V4.1-Flash | TP4 whole-expert EP primary; TP2 c1-32, DTP2 c64, DEP2 c128/256; P/D P DEP2/DEP4 + mega + EPLB | D TP8 mono with `none` at c1-32; D DEP8 mega from c64; D-side EPLB only at c1280/c2048 | no PP, PCP, DCP; no DP without DPA; no decode TBO; prefill TBO only with multi-rank DPA; block forced 128; DSpark with 5 draft tokens only, no relaxed MTP, no `--spec-decode-kv-cache-dtype` (the draft caches in the target's pool; its dtype is `--dspark-config` `draft_kv_dtype`); compile level 0 or 3, and at level 3 FULL graphs or eager only |
| DeepSeek-R1 / V3 | TP8 (MTP3); TP8 + DCP8; DPA + EP + TBO | TP8 (± DCP8) | FP8 MoE needs `ATOM_FUSE_SHARED_EXPERT=0` under MoRI v1; EP mega needs MXFP4/A8W4 |
| GLM-5 / 5.2 | TP4 (MI355 FP4), TP8 (MI300X FP8), DPA (+EP), PCP tp2·pcp2; P/D P TP1×PP4 | TP4 mono C1-2; TP4 C4-10; TP4+DCP4 C16-48; P/D D TP4×DCP4 | DPA + PCP; DPA + EP with fp8 KV at gqa 8 |
| GLM-5.3-Flash | TP4 / TP8 | TP4 / TP8 | PCP, DCP, TBO refused; no mono |
| MiniMax-M3 / M3.1 | TP4; SP prefill and pure-TP mega opt-in; P/D P TP4 (+DPA+TBO prefill), TP1 or PP4×TP1 | TP4; indexer CP from C15 (FP8 caches); P/D D TP4 (+DPA) | FP4 caches refuse DCP, PCP, SP; mono TP4 ≤ 12 rows |
| Kimi-K2 / K2.5 | TP4 / TP8 | TP4 / TP8 | DCP not validated |
| Kimi-K3 / K3.1 | TP8 (required to fit); PP2×TP4 eager; P/D P PP8×TP1 | TP8, +DCP8 from C8 | TBO refused (KDA); PCP refused on DSA layers; PP only with DSpark |
| Qwen3-235B | TP8 + EP8 (TP4 + EP4 measured worse) | same | TP > experts refused |
| Qwen3.5 / Qwen3-Next | TP4/TP2; TP8 | same | TBO refused (GDN) |
| Qwen3.8-Flash-Next | TP1 | TP1 (mono c1-16) | PP, CP, DPA, TBO refused |
| GPT-OSS | TP1; TP2 DPA + EP (+TBO) | same | expert biases block mega; no mono |

## Not measured anywhere

MoRI vs rccl vs none; Ulysses SP and M3 SP prefill end to end; DCP width sweeps; PP8 vs PP4 on one model; PP vs
TP prefill on most models; DP + EP without DPA; FULL-graph vs eager at fixed layout; KV dtype throughput.
