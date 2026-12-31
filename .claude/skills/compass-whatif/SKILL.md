---
name: compass-whatif
description: "Route 6 of the `compass` skill, a what-if: load `compass` first, which sends one here. Plans, runs and reads 'what if this ATOM deployment changed setting X' - engine scheduling and batching, CUDA graphs, KV cache, speculative decoding, parallel layout, the P/D ratio and KV transfer, the Mooncake Store, the atomesh router, the workload - or one of Compass's own assumptions (--host-skip, --host-additive, --kv-blocks-factor, --device-time-factor): no host time on named segments, host and device time added, a larger or unbounded KV pool, faster or slower prefill or decode. Knows which ATOM parameters move performance, how and in which direction, what each change costs in Compass - free on existing laws, new memory readings, a new calibration, refused, or accepted but not priced - and how to set it or each assumption switch."
---

# compass-whatif

This skill takes an agent from "what if we changed X" to a simulated answer it can defend, X an ATOM setting
or one of Compass's own assumptions. It owns what the other Compass skills do not: which ATOM settings move
performance and how (the catalog in `reference/`), what each change costs in Compass and whether Compass prices
it at all (`reference/coverage.md`), and how to read a what-if delta. Commands stay with the guides:
[USER_QUICKSTART.md](../../../scripts/compass/USER_QUICKSTART.md) for one server,
[PD_CONFIG_SEARCH.md](../../../scripts/compass/PD_CONFIG_SEARCH.md) for P/D by hand,
[ADVICE.md](../../../scripts/compass/ADVICE.md) with the [`compass-advice`](../compass-advice/SKILL.md) skill
for a search. The entry skill [`compass`](../compass/SKILL.md) sends a what-if here. If you did not come from it,
load it first: it asks which backend prices the steps, reads what past tasks taught, and writes down what
this one does. Where this skill, a guide and the code disagree, the code wins: say so to
the user.

## What a what-if rests on

- **Compass replaces only the forward pass.** The scheduler, KV block manager, prefix cache, API server and
  router run as real ATOM code on a simulated clock, so a change to them is simulated by the code itself. A
  change to what a forward costs reaches the result only through a priced input: step laws keyed per
  configuration, host laws, memory readings, the KV link file, the Store entry, the acceptance rates.
- **A what-if is a difference between two simulations** on the same laws, tree, workload and seeds, never a
  simulation against a real run. Its baseline must first match its own real run.
- **Every change has a tier** (`reference/coverage.md`, with the code behind each):

| Tier | GPU work first | Examples |
|---|---|---|
| **free** | none | workload, concurrency, P/D instance counts, router policy and thresholds, `--dp-aware`, scheduler flags (`--long-prefill-token-threshold`, prefill delayer, `--dp-load-balance`), `--gpu-memory-utilization`, prefix caching, forced acceptance, early handoff, `pd_admission`, chunked transfer, Store capacity, the KV link |
| **unpriced** | none, and no answer | `--cudagraph-mode` (where the model takes TR_HYBRID), `--attn-prefill-chunk-size`, `--dspark-config` knobs other than the confidence schedule, `--spec-decode-kv-cache-dtype`, MoRI high-throughput vs low-latency, the `--eplb-config` contents, `ATOM_MEGA_*`, kernel variables outside the keyed lists, each unless it moves DeepSeek-V4.1's mono entry (below); Mooncake transport settings, more than one API server, Store owner contention, EPLB rebalancing |
| **readings** | one engine start per side: minutes | `--max-num-seqs`, `--max-model-len`, `--max-num-batched-tokens` (unless it changes the recorded prefill token-graph buckets), a capture list cut to a prefix (while the batch bound stays within it), an offload connector on or off, unless it moves DeepSeek-V4.1's mono entry (below) |
| **calibration** | records and fits: hours | TP, DP, EP, DP attention, PP, DCP, PCP, TBO, KV dtype, block size, quantization, speculative method or K, a grown capture list, `--enforce-eager`, `--level`, MoE backends, EPLB, keyed variables (`AITER_LOG_LEVEL` and `OMP_NUM_THREADS` among them), a change that moves DeepSeek-V4.1's mono entry (below), another ATOM tree, platform or host CPU |
| **refused** | not possible at this head | mixed prefill-decode, dynamic chunking, SP > 1, PP on a decode side, MoRI-IO or UMBP transfer, `power_of_two` routing, router limiters, mid-forward Store loads, async Store renewal, a Store that keeps the model's request state (Kimi-K3; MiniMax-M3 under `draft_window_state`), DSpark's confidence schedule (forced acceptance excludes it); ATOM itself refuses some settings per model (DeepSeek-V4.1: PP, PCP, DCP, decode TBO, DP without DP attention, TR_HYBRID graphs at level 3, DSpark K other than 5, relaxed MTP, `--spec-decode-kv-cache-dtype`; `reference/parallel.md` "Model support") |

  **DeepSeek-V4.1's mono entry cuts across the tiers.** Its key holds the entry only where ATOM's own mono decode
  serves, alone or beside the hi monokernels, so a setting that starts or stops either, or changes a field of the
  entry, moves the key whatever tier it has elsewhere: redundant experts above 0 or `ATOM_EPLB_DECODE_STATS=1` under
  EPLB, `ATOM_DSV41_SIDE_STREAMS`, `ATOM_DSV41_MONO_HI`, a KV connector such as an offload tier on one server,
  `ATOM_MONO_POLL_SLEEP_UNITS`, `ATOM_USE_CUSTOM_ALL_GATHER`, `--dspark-config` `draft_kv_dtype`. Where it moves
  the entry the change is a calibration; `reference/coverage.md` section 1 says where it does.

  Under the step roofline every calibration-tier change is a readings-tier one, and host-side changes are not
  priced at all.
- **A result may claim** means, medians and throughput; p90/p99 only as multi-seed means inside the real run's
  own interval; at saturation throughput but not scheduling detail; under the roofline an order, never levels.

## Compass's own assumptions

A what-if may also change an assumption Compass prices by, rather than a setting ATOM has. Each is one
`compass run` flag, which `deploy.sh run <run flags>` passes on; no space file or variable sets one:

| Switch | What it changes |
|---|---|
| `--host-skip SEG[,SEG...]` | the named host segments cost 0 s on every instance, both P/D sides |
| `--host-additive` | each forward charges its host segments plus its device time |
| `--kv-blocks-factor F`, or `prefill=F,decode=G` | each engine's KV pool, or each P/D side's, times its factor |
| `--device-time-factor prefill=F,decode=G`, either key alone | each forward's device seconds times its kind's factor, or its P/D side's |

- A switch has no tier: it needs nothing beyond its baseline's inputs. A run it cannot apply to refuses it, naming
  why.
- A run under one is a **what-if run**: run.json and the run summary state its `what_if` keys, its report titles end
  `what-if: <keys>`, and every grader refuses it, naming each key. Only its difference from its baseline is a result.
- A copy of a stated input (the KV link, the Store entry, acceptance, the router's CPU queue, the card's datasheet)
  is a configuration, not a switch.

`reference/coverage.md` section 10 holds each switch's code, refusals and claims, and how to read an unbounded pool.

## Rules

The entry skill's rules hold: ask, never pick; no GPU work without the user's yes (on pit2 under a gpool
lease); say how long a simulation takes before starting it; a refusal is a result; report as printed. Also:

1. **Tier every change before promising anything**, and prove the tier with `compass run --check`: it names
   each lacking input and each key field that moved. A switch has no tier: check its baseline.
2. **Say "unpriced" out loud.** A run that starts is not a run that answers. Never report a no-change result on
   an unpriced setting as "it does not matter". A refused or unpriced setting the user's real deployment can run
   is supported first, as the entry skill's
   [table](../compass/SKILL.md#a-refusal-and-what-compass-does-not-support-yet) says for its kind; no other
   setting stands in for it.
3. **One change at a time** against the baseline, with the same laws, tree, workload and seeds, each run on a
   fresh server. An interaction is a run of its own.
4. **State the expected direction before running**, from the catalog. A result against it is a finding to
   explain with the per-request split, never one to drop.
5. **Mind the tree.** A setting only ROCm/ATOM main has cannot be simulated here until the tree is aligned
   (the entry skill's [Step 1](../compass/SKILL.md#step-1-align-with-what-the-user-runs)), and a default that differs
   between the trees (`ATOM_TOKEN_GRAPH_SIZES`) moves a law's key.

## Step 0. Read

On the head of `origin/feature/atomcompass_new`, before showing the user anything:
1. `reference/coverage.md`, whole.
2. The catalog entry of every setting the user names, and its rows in `reference/evidence.md`:
   - `reference/engine.md`: scheduling, batching, CUDA graphs, KV cache, speculative decoding, DP placement,
     host-side settings;
   - `reference/parallel.md`: TP, DP, EP, PP, DCP, PCP, EPLB, TBO, MoE backends, quantization, kernel
     switches, what each model supports;
   - `reference/pd_store.md`: the P/D ratio, KV transfer, the Mooncake Store and other KV tiers;
   - `reference/router.md`: router policies, the frontend, how to attribute a routing change.
3. The guide of the route: USER_QUICKSTART.md for one server, PD_CONFIG_SEARCH.md for P/D by hand, ADVICE.md
   and the `compass-advice` skill for a search.

The references were checked at 65eb826a54. If the head has moved, read
`git diff 65eb826a54 -- compass/engines/atom/run/step_grid.py compass/engines/atom/run/mono_plan.py atom/models/deepseek_v41/mono/config.py atom/models/deepseek_v41/mono/hi_gate.py atom/mono/runtime/deployment.py compass/engines/atom/run/memory.py compass/pricing/step/step_grid_plan.py atom/benchmarks/results/metadata.py scripts/compass/deploy.sh`
before quoting a tier. `reference/coverage.md` section 10 states no commit: check it against the head through the
symbols it cites.

## Step 1. State the what-if

Write down with the user, as values they gave:
- the baseline: model; deployment (one server, 1P1D, xPyD); each side's ATOM arguments and variables (a
  recipe's or a real run's); the backend and its laws or store; the platform;
- the workload, concurrency and duration;
- each change, as `setting: from → to`, or a switch as its flag;
- the metrics that answer the question (throughput per GPU, TTFT p50/p90, TPOT or ITL p50/p90, interactivity,
  hit rate) and the SLO, if any.

Searching many P/D ratios or layouts is the `compass-advice` skill's job; this skill takes a few named changes,
and the reading of any what-if.

## Step 2. Look up each setting

From its catalog entry, tell the user what it controls, the mechanism, the expected direction on each metric,
its interactions, and the evidence behind them: measured, simulated, or read from the code only. Check the
interactions that bite most often:
- `--max-num-seqs` and `--max-num-batched-tokens` bound the schedulable capture ladder at
  min(max_num_seqs, MNBT // (1+K)), so a change can drop graph rungs or need new ones;
- batch limits are per DP rank;
- early handoff and chunked transfer exclude each other; in simulation early handoff needs a router LP (a 1P1D
  without `--dp-aware` hangs, jgong5/ATOM#4426), misreports cached tokens (#4430), and a PP prefill refuses it;
- `--dp-aware` bypasses the engine's `--dp-load-balance`, and one cache_aware threshold triple serves the P and
  D pools;
- DeepSeek-V4 and V4.1 force their block size whatever `--block-size` says.

## Step 3. Tier and cost

For each change give its tier from `reference/coverage.md`, then prove it with `compass run <run flags> --check
-- <ATOM args>` on each side with the change applied (`--check prefill` or `--check decode` on a P/D side, as
USER_QUICKSTART.md writes them). Show that command in the same reply, any value still open as a placeholder,
and the line it must print for the tier. Show the user:
- **free**: nothing to run on GPUs;
- **unpriced**: why, and what would price it, usually a calibration recorded under the new value and kept
  apart, since no key tells the two apart; or that nothing can;
- **readings** or **calibration**: each GPU command in its guide's form, with the cards it takes and its time;
- **refused**: the refusal, verbatim;
- **a switch**: nothing to run on GPUs; its flag on the baseline's command.

## Step 4. Design the runs

- **Baseline first.** Simulate the recorded configuration and workload, and compare it with its real run
  (`PYTHONPATH=$T python3 scripts/compass/one_real.py REAL SIM`), as the entry skill's
  [check of the base](../compass/SKILL.md#the-base-checked-first) says. If the baseline misses on the metric in
  question, find the cause before any what-if; only the user goes on past a miss, and each delta then says so.
- **Same everything but the change**: laws, tree, workload, concurrency, duration, seeds; each run a fresh
  server.
- **Seeds.** For tails, and for any routing what-if, run paired seeds (four or five) and compare their means.
  Call a change only when every pair agrees, |Δ| > ~2% and it exceeds the validated error.
- **Coverage.** A concurrency, context length or hit rate far from the records is extrapolated, never refused:
  read the extrapolated share (`python -m compass.tools.report.extrapolation OUT/runs/<point>`) and say it.
- **Express the change** as `reference/coverage.md` section 5 says: ATOM arguments after `--`; a side's
  variables in `PREFILL_ENV` / `DECODE_ENV` or an instance's `--env`; `pd_admission` and chunked transfer in
  `PREFILL_KV_EXTRA` / `DECODE_KV_EXTRA`; router arguments after `--router --`; the KV link in `--network`;
  Store capacity in a copy of its entry; acceptance with `--spec-decode-acceptance-*` or
  `--acceptance-record`; a switch as its run flag, before `--`.
- **Say the wall time** before starting: a guide case's, or "unknown, a point can take hours".

Simulations run on CPU. On pit2, pure-CPU work runs only on the functional-test nodes that the `node groups`
line of `gpool status` names (gpu-pool rule 15).

## Step 5. Read the result

1. Tabulate each metric: baseline, variant, Δ, with the backend and what it may claim.
2. Compare each Δ with the expected direction from Step 2.
3. Attribute it: `python -m compass.engines.atom.report.split OUT` (queue, prefill, kv_transfer and decode per request)
   on both runs, and for a P/D run `python -m compass.tools.report.bottleneck OUT`, which sums them into a session's
   turn; for a routing change, `reference/router.md` "How to attribute a routing change" (total hit,
   HBM vs Store split, queues, per-rank balance).
4. Read each run's trust table (`summary.json`, `report.html`): coverage report, seconds by method, refusals,
   uncharged host terms, unmeasured hops, extrapolated share, `memory_readings_assumed`.
5. A Δ against the expected direction, or one that rests on something the simulation does not model, is the
   finding: report it as such.

## Step 6. Report

Report as printed, each number beside its backend and tier:
- baseline and variant per metric, the Δ and the seeds;
- the mechanism the split shows, and whether it matched the expected direction;
- every unpriced or unverified setting in play, every switch and what it assumes, and every extrapolation;
- what would make it stronger: a real A/B, a calibration under the new value, more seeds.

## FAQ

| Situation | What to do |
|---|---|
| "Which settings matter for my deployment?" | Read the Summary tables of the catalog for the user's model and deployment. List settings with measured effects first, then free ones, then calibration-only ones, each with its tier, and offer what-ifs on the free ones first. For a P/D deployment with a simulated run, start from what limits it: `python -m compass.tools.report.bottleneck OUT` names each part and, where there is one, the switch that tests it. A neighbouring xPyD it does not rule out is a candidate: simulate it before any real run |
| `--check` prints `stale (env.X)` for a variable the user did not mean to change | A keyed variable differs from the law's records (`AITER_LOG_LEVEL` is the usual one). Match the records' value, or treat the change as a calibration |
| A what-if on `--cudagraph-mode` (or another unpriced setting) shows no change | Expected: the law prices the kernels its records ran. Compass has no answer without a calibration under the new value |
| The user wants a setting the head lacks: `git grep` finds it only on ROCm/ATOM main, a branch or an open PR (`--engine-decode-rank`, open ROCm/ATOM#4174) | Not simulatable at this head: say so. Align the tree with the one that has it (route 5), or build the support ([entry skill](../compass/SKILL.md#a-refusal-and-what-compass-does-not-support-yet)). A near setting is no answer to this one |
| A router setting `reference/router.md` marks unverified (`agentic`, `least_load`, `--dp-aware-pools`, the session flags, `--kv-events`, gRPC workers) | Say so before running: nothing refuses it, but no simulated run at this head has used it, or its path keeps wall-clock code. Report a result as unverified |
| A tail (p90/p99) moves in one seed | Not a result. Run paired seeds, compare means, and quote the real run's own interval |
| The variant is faster, but the split puts the gain in a stage the change cannot touch | Check that the two runs differ only in the change: fresh servers, same seeds, same workload slice. Prefix-cache state and warmup differ otherwise |
| Several changes at once | One at a time first, then together; the interaction is its own run |
| "What if prefill were 20% faster, host time were 0, or the KV cache were unbounded?" | A switch (Compass's own assumptions): `--device-time-factor prefill=0.8`, `--host-skip` with the segments, `--kv-blocks-factor F` raised until the pool never fills (`reference/coverage.md` section 10) |
| `one_real.py` or `validate` refuses the variant: "it is a what-if run, which no real run can match" | Expected: the variant sets a switch. Grade the baseline against its real run; report the variant only as its difference from the baseline |
| The question is the P/D ratio | x and y are free. Read `reference/pd_store.md` "Choosing the P/D ratio"; for many ratios use `compass-advice` |

## Example: LLM-Booster #945's routing arms as advice points (S1)

- **Baseline**: DeepSeek-V4.1-Flash 2P1D (P 2× DEP2 with EPLB, D DEP8), Mooncake Store, AgentX c512, 3600 s, over
  the HTTP router; arm A is #945's real arm A (brecAx2): the recipe's router, cache_aware 1.0/0/1.0, with the
  engines picking DP ranks. Laws: IRSW4's side pair, recorded at 557e58f305 on the owner's yes.
- **Question**: what each of #945's simulatable routing arms does to throughput, the hit split, ITL and the P side.
- **Tier**: every change is a router argument or a P `--dp-load-balance` or `--long-prefill-token-threshold`, so
  free on the same laws and readings. One `compass advice` space ran them all, each arm a point through its
  `router` and `prefill` blocks, under `seeds` 0 to 3 (topic 23, D171).
- **Departures** from the real arms, stated in the space and the #945 report: the HTTP router and frontends for
  gRPC Sessions; AAC for pit2; aiperf 1.0.9 for 0.12.0; P's mid-forward Store loads off, which a simulated Store
  refuses; a KV pool P -5.5 % and D -1.1 % of the real run's.
- **Baseline check** (`one_real.py`, arm A seed 0 against brecAx2, seeds 1 to 3 alike): throughput (-3.0 %) and
  total prefix hit (96.6 against 96.7 %) hold. A departs on TPOT p90 (-6.8 %, the real run's own interval -1.8 to
  +3.0 %), E2E p50 (+37.9 %, real ±1 %), TTFT (p90 4.9 s against 1.5 s: the HTTP transport and a residual it does
  not explain, [jgong5/ATOM#5622](https://github.com/jgong5/ATOM/issues/5622)) and the HBM share (53.7 against
  56.6 %). So A is not validated: ITL, E2E and TTFT are unvalidated, no p90 is a claim, and every delta below is
  against the simulated A.
- **Expected** (`reference/router.md`): affinity moves hits from the Store to HBM at equal total hit; a
  router-picked decode rank (`--dp-aware`) raises ITL through D rank imbalance.
- **Simulated** (4 paired seeds; a change counts when all four agree in sign and its mean passes 2 %, or 1 pp for
  a hit share):
  - throughput within 1 % of A for every arm but DS (B with prefill `dp_sticky`), -5.7 %; total hit unchanged;
  - hits Store → HBM: DS +39.3 pp, B4096 +19.2, B +18.9, BRR +18.6, I88a +17.4, Aps +15.6, B1125 +9.5; C, Alr and
    Alt none;
  - ITL p50: BRR +3.5 %, B +3.0 %, B4096 +3.0 %, DS +2.5 %; the arms without `--dp-aware` within 0.1 %;
  - P side (queue + prefill, mean): I88a -14.3 %, Aps -11.2 %, B1125 -7.0 %, Alr -2.5 %; DS +215 %, B4096
    +10.3 %, B +6.0 %, BRR +4.6 %, C +4.2 %.
- **Read**: the claims are deltas from the simulated A in the hit split, ITL p50 and the P side, each conditional
  on the departures: ITL stays unvalidated while A's TPOT departs, and the P side ran without mid-forward Store
  loads. Only B has a real run: its +18.9 pp hit shift departs from the real B's +16.2 to +16.6 pp at 3600 s by
  more than #945's 1.9 pp hit-split error, and its ITL p50 is +3.0 % against the real +3.4 %. The other arms'
  deltas are the model's.
- **Runs**: AAC `/shared/amdgpu/home/xingjche_qle/agent_team/5333/search_admit/points/<arm>-s<seed>/`; the table
  and the paired deltas in [jgong5/ATOM#5421](https://github.com/jgong5/ATOM/pull/5421)'s
  `spike/s1_routing/results/`; the report on
  [LLM-Booster #945](https://github.com/wuhuikx/LLM-Booster/issues/945#issuecomment-8005679140).
