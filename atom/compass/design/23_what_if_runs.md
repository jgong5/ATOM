# ATOM Compass — Design Topic 23: What-If Runs That Tune ATOM With No GPU

**Status:** drafted 2026-12-21 by an AI assistant for the design issue
[#5150](https://github.com/jgong5/ATOM/issues/5150), M5's exit item A2 under
[#5065](https://github.com/jgong5/ATOM/issues/5065) (the
[Ruling on #5065](https://github.com/jgong5/ATOM/issues/5065#issuecomment-7880736265)).
The owner answered its grilling on 2026-12-21
([1](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905336528),
[2](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905440074),
[3](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905646402),
[4](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905759863)). Code is cited at
`origin/feature/atomcompass_new` @ `3e7e1a24d`. Its tasks are cut from *Summary*.
Revised 2026-12-23 for the design issue [#5483](https://github.com/jgong5/ATOM/issues/5483):
D176 to D181 simulate atomesh's gRPC Session transport, so S1's arm A runs as LLM-Booster#945
ran it, for [#5469](https://github.com/jgong5/ATOM/issues/5469) under the
[Ruling on #5333](https://github.com/jgong5/ATOM/issues/5333#issuecomment-7976240701); their
code is cited at `7ffeed6018`, and the prototype they port at `86f23b5aa3`. Revised again
2026-12-23 for the design issue [#5499](https://github.com/jgong5/ATOM/issues/5499): D180
names the tree #5503 records on and #5469 simulates on once the head leaves #5333's ATOM
digest, its code cited at `2e30fdff32`. Revised 2026-12-28 for
[#5768](https://github.com/jgong5/ATOM/issues/5768) and the tasks after it: D184 and D185
place the bottleneck report, its code cited at `37a826dd93`.

What ATOM's settings do and what each costs in Compass is the
[`compass-whatif`](../../../.claude/skills/compass-whatif/SKILL.md) skill's,
landed by [#5189](https://github.com/jgong5/ATOM/pull/5189) for
[#5087](https://github.com/jgong5/ATOM/issues/5087): its tiers, its catalog and
[`reference/coverage.md`](../../../.claude/skills/compass-whatif/reference/coverage.md),
which this topic links and never restates. This topic settles the rest: which runs are
what-ifs and how they stay apart from graded ones, the three assumption switches A2 names,
the guide's route, and the two scenarios.

Principles in force: agent-team's default list and this design's own (`README.md`,
*Design principles*). Principle 6 (refuse rather than guess) and principle 3 (simplicity)
decide most of what follows; principle 7 (no aggregate without its decomposition) decides
how a what-if is reported.

---

## The settings

The named result: one row per what-if setting, what it changes, how it is set, whether it
exists at `3e7e1a24d`, and the task that adds it (*Summary*).

**ATOM's settings**, one row per family (D164). Each family's tier, free, unpriced,
readings, calibration or refused, is coverage.md's
[section 3](../../../.claude/skills/compass-whatif/reference/coverage.md#3-tier-table)
per setting, and how to set it is its
[section 5](../../../.claude/skills/compass-whatif/reference/coverage.md#5-how-to-set-each-change).
A run under any of them is a configuration, not a what-if (D161).

| Family | What it changes | How it is set | Exists | Task |
|---|---|---|---|---|
| Engine scheduling: chunking, `--long-prefill-token-threshold`, the prefill delayer, `--dp-load-balance`, prefix caching | ATOM's real scheduler, on the simulated clock | ATOM's arguments after `--`; a side's variables in `PREFILL_ENV` or `DECODE_ENV` | yes, free | none |
| Batching bounds: `--max-num-seqs`, `--max-num-batched-tokens`, `--max-model-len`, the capture ladder | admission and the decode rungs a law must hold | ATOM's arguments | yes, readings or calibration | none |
| CUDA graphs, kernels, MoE backends, quantization, KV dtype and block size | what each forward costs | ATOM's arguments and keyed variables | yes, calibration, some unpriced | none |
| Speculative decoding: method, K, acceptance | draft and verify passes; acceptance is a stated input (`14`) | ATOM's arguments; `--acceptance-record` | yes; acceptance free | none |
| Parallel layout: TP, DP, EP, DP attention, PP, DCP, PCP, TBO | the deployment's shape | ATOM's arguments | yes, calibration; PP on a decode side and SP refused | none |
| P/D ratio and KV transfer: instance counts, early handoff, chunked transfer, `pd_admission` | the deployment and its transfers | `deploy.sh`'s `--prefill` and `--decode`, `PREFILL_KV_EXTRA`, `DECODE_KV_EXTRA` | yes, free; early handoff in a search no ([#4426](https://github.com/jgong5/ATOM/issues/4426), [#4430](https://github.com/jgong5/ATOM/issues/4430)) | none |
| Mooncake Store and the other KV tiers | offload, its capacity and its prices | a copy of the Store entry (`--mooncake-store`), `--lmcache-offload` | yes | none |
| Router: policies, cache_aware thresholds, `--dp-aware`, `--max-tree-size` | the real atomesh router, on the simulated clock | `deploy.sh`'s `--router --` | yes by hand; in a search no | T5 (D171) |
| Router transport: `--atom-grpc-session`, `--fastokens-models` | the router renders and tokenizes, and reaches P and D over ATOM's gRPC Session | `deploy.sh`'s `--router --` | no; early handoff, chunked transfer and stream bypass over it refused (D178) | G1 to G8 (D176 to D181) |
| Workload: traces, concurrency, duration | the client | `client.sh`; a space's `workload` | yes, free | none |
| Refused or unverified at this head: mixed prefill-decode ([#4777](https://github.com/jgong5/ATOM/pull/4777)), dynamic chunking, MoRI-IO and UMBP, router limiters and `power_of_two`, `agentic`, `--engine-decode-rank` (open ROCm/ATOM#4174) | n/a | n/a | no, listed with their tiers and issues (D164) | none |

**Compass's own assumptions**, each in full. *A run under it* says which make a run a
what-if (D161): only a switch does; a run on a copy of a stated input is a configuration
(D168).

| Setting | What it changes | How it is set | A run under it | Exists | Task |
|---|---|---|---|---|---|
| No host time on named forward segments | each forward's `E`, `W_pre`, `W_launch`, `W_post` or another of `SEGMENTS` costs 0 s | `compass run --host-skip SEG[,SEG...]`, run-file `host.skip` in every host entry | a what-if | the key yes, the flag no | T2 (D165) |
| No host laws | every host term 0 s and each hop at its floor | `compass run` without `--host-laws` | refused by the graders, outside the registry (D162) | yes | none |
| Host and device time added | each forward charges its host segments plus its device time | `--host-additive`, run-file `host_additive` | a what-if | yes ([#4920](https://github.com/jgong5/ATOM/issues/4920)) | T1 moves it into the registry |
| More KV cache, to unbounded | each engine's KV pool times a factor | `--kv-blocks-factor F`, or `prefill=F,decode=G` | a what-if | no | T3 (D166) |
| Faster prefill or decode | each forward's device seconds of a kind times a factor | `--device-time-factor prefill=F`, `decode=G`, or `prefill=F,decode=G` | a what-if | no | T4 (D167) |
| The KV link | latency, bandwidth, derate, NIC rate | a `--network` file; `--kv-over-network` | a configuration | yes | none (D168) |
| The Store's speed and size | the entry's terms, capacity, lease and eviction | a copy of the entry | a configuration | yes | none (D168) |
| The router's CPU | a fitted queue in front of the router | `deploy.sh`'s `COMPASS_ROUTER_QUEUE`; on a gRPC run the prefill entry's `router_queue` (D179) | a configuration | yes (`compass/tools/drive/router_queue.py`); the gRPC term no | none (D168); G5, G6 |
| The card's capacity and peaks | the `total` reading and the roofline's peaks | `--device PATH`, a datasheet copy | a configuration | yes | none (D168) |

A what-if on a bundle (`19` D122) takes the same flags, and any argument change that keeps
the bundle's keys: T11 (D169).

---

## Scenarios

### U. A user tunes ATOM on a machine with no GPU

```
  user: "what if X changed?"
    |
    v
  compass skill, route 6 -> compass-whatif (D170)
    |   asks the backend; reads coverage.md for X
    |
    +-- X is an ATOM, router or workload setting, or a -- a configuration (D161, D168)
    |   copy of a stated input: link, Store, router CPU, card
    |     tier from coverage.md section 3, proved with `compass run --check`
    |       free           -> runs now, on the baseline's laws
    |       readings/calib -> GPU commands shown with cards and time; none started
    |       refused        -> the refusal, verbatim
    |
    +-- X is one of Compass's assumption switches ------- a what-if (D161)
          --host-skip | --host-additive | --kv-blocks-factor | --device-time-factor
          refused where it takes no effect (D165, D166, D167)
    |
    v
  baseline run and variant run, same laws, tree, workload, seeds
    on a host that reads the store, or from a bundle (D169)
    |
    v
  run.json, compass run's or deploy.sh's:
    what_if = {key: value, ...}  (empty for a configuration; D162)
    |
    +-- validate / validate.runs / one_real.py / compare_dashboard.py
    |     what_if not empty -> refused, naming each key
    |
    +-- report.html, prometheus.html, summary: titled "what-if: <keys>"
    |
    v
  delta per metric, its split by request (report.split), its trust table,
  each number beside its backend and what that backend may claim
```

The outcome is the skill's Step 6 report, and no grader can mistake the variant for a
graded run.

### S1. A Mesh routing policy search

```
  T9: name the real run arm A is compared with
      list every IRSW4 calibration run of P DEP2 + D DEP8 at the head,
        its cards and time ------------------------> owner approves
      calibrate (PD_CONFIG_SEARCH.md step 3; no re-key)
    |
    v
  space file: DeepSeek-V4.1-Flash 2P1D, P DEP2, D DEP8, Mooncake Store,
              AgentX c512, HTTP router, EPLB as arm A's real run
    dimensions: arm = A | B | C | B-1-1.25 | I88a | Aps | Alr | Alt |
                      BRR | DS | B+4096                    (router block, T5)
    seeds: [0, 1, 2, 3]                                    (T6)
    |
    v
  compass advice SPACE OUT  (on CPU)
    each arm x seed: deploy.sh run, router LP, client.sh with its send order
    |
    +-- arm A, seed 0 vs its real run: one_real.py  (baseline check)
    |
    v
  result table: each metric's seed mean and each seed's value, SLO mark
  attribution per arm (router.md): total hit, HBM / Store split,
    queue from the split, per-rank balance
    |
    v
  posted on LLM-Booster#945 with each run directory
```

The arms are those
[wuhuikx/LLM-Booster#945](https://github.com/wuhuikx/LLM-Booster/issues/945) compared that
the head simulates (D171): A is cache_aware at 1.0/0/1.0 with the engine picking ranks; B
is `--dp-aware` at 0.8/2/2.0, and C and B-1-1.25 the same at 1.0/0/1.0 and 0.8/1/1.25;
I88a is 0.8/2/2.0 without `--dp-aware`; Aps, Alr and Alt are A with the prefill side's
`--dp-load-balance` at `prefix_spread`, `least_requests` and `least_tokens`; BRR is B with
decode `round_robin`; DS is prefill `dp_sticky`; B+4096 is B with the prefill side's
`--long-prefill-token-threshold 4096`.

### S1g. Arm A over atomesh's gRPC Session

```
  the tree (D180): B, the newest integration commit at #5333's atom_digest
    32561f57a52c, plus a port of each landed PR the spike consumes;
    digest.py prints that digest before any lease
    |
    v
  calibration at #5333's ATOM, once (D180)
    deploy.sh record, router --atom-grpc-session --fastokens-models '*',
      P DEP2 + D DEP8 on two AAC nodes, AgentX c512 900 s
      frontends: steps/grpc.stamps   router: router.stamps   clock pairs
    compass fit host, at its own head, keyed at the record's digest
      -> P entry: grpc_*, grpc_relay, hops, router_queue (D179)
         D entry: grpc_*, hops
    |
    v
  deploy.sh run on the tree, arm A's router arguments; run file: grpc,
    router_in_s, router_queue from P's entry; #5333's step laws, Store entry, link
    |
  traffic --http, tracestate--> router LP (D178)
                                 request turn: parse, render, encode, pick;
                                 request_s per body byte (D179); its stamp
                                 into P's kv_transfer_params.compass (D177)
                                   |
                                   v
            frontend-P Session (D176): held to its stamp's turn, grpc_intake;
              _preprocess a station job, grpc_prep; engine-P prefills;
              flush, grpc_stream; the Completions item's
              kv_transfer_params_output.compass, its relay send
                                   |
                                   v
                 router LP relay turn, relay_s; restamped into D's leg
                                   |
                                   v
            frontend-D Session: the relay's service, grpc_intake;
              engine-D decodes; each flush grpc_stream; each entry and
              item the next seq on frontend-D->router:stream (D177)
                                   |
                                   v
                 router LP output turn: decode, parsers, 0..n SSE events,
                 each chunk_s, stamped on router->traffic:stream
                                   |
                                   v
  traffic's records -> one_real.py against brecAx2: TTFT p50 and p90
                       inside its 95% intervals (#5469's named result)
```

### S2. A bottleneck analysis that L1 reads

```
  S1's arm A, seed 0, simulated          arm A's real run, where its
  (run directory OUT)                    report-data exists
    |                                        |
    v                                        v
  L1 (atom-serving-profile, past run) ---- side by side ----+
    reads OUT as D173 states it                            |
    TTFT split, ITL vs batch, forward verdict, anomalies   |
    names each input a simulated run lacks                 |
    |                                                      |
    v                                                      v
  three what-ifs against arm A, one per part L1 points to:
    --device-time-factor prefill=0.8   (or decode=0.8)
    --host-skip E
    --kv-blocks-factor decode=4        (or prefill=, or whole)
    |
    v
  the part whose change moves the metric most is the bottleneck,
  shown with each run's per-request split;
  posted on atom_profiling_skills#244 and LLM-Booster#971
```

If jgong5 prefers a single instance first in
[jgong5/atom_profiling_skills#244](https://github.com/jgong5/atom_profiling_skills/issues/244), S2 falls back to DeepSeek-V4.1's DPA4
single instance (`scripts/compass/DSV41_MI355.md`'s aggregated cell, graded against real
runs); T10 then lists that instance's laws and runs with their GPU use for the owner's
approval before any starts (D172).

---

## Decisions

### D161. A what-if run changes one of Compass's own assumptions

A run that sets one of Compass's assumption switches is a what-if: no real run can match
it. A run that changes a configuration, ATOM's or the router's arguments, a variable, the
workload, the instance counts, or an input file stating another card, link or Store, is an
ordinary prediction of that configuration, gradeable against real runs of it.

- Basis. code: `compass/tools/validate/runs.py: _not_graded` and `_run_file_not_graded`
  refuse `host.skip` and `host_additive` and no ATOM argument. principle: `01` D4's
  *What-ifs* ("never graded, and refused by the graders") names only assumption switches;
  `13` D78 puts the machine in input files a run echoes (D79 rule 3). reference: LLM-Booster#945
  grades a routing arm (BE8t against A) by a hardware A/B, as a configuration.
- Rejected: every variant run a what-if. S1's arms could then never be graded against
  their own hardware A/B.

### D162. One registry keeps a what-if run apart from a graded one

The run file's what-if keys are one registry beside its keys. `compass run` writes
`what_if`, each registered key the run sets with its value, into `run.json` and the run
summary (`compass/engines/atom/drive/run.py: write_grading`), each instance of a deployment
into its own. `scripts/compass/deploy.sh` writes the deployment's `OUT/run.json` itself,
its run file under `run_file`, so it writes `what_if` there from that run file through the
same registry. Every reader that compares a simulated run with real ones, `validate`,
`validate.runs`, `scripts/compass/one_real.py` and `scripts/compass/compare_dashboard.py`,
refuses a run whose `what_if` is not empty, naming each key, through one check.
`report.html`, `prometheus.html` and the summary title the run a what-if, naming its keys. `host.skip` and `host_additive` join the registry; no
host laws and the step roofline stay the refusals they are.

- Basis. principle: High cohesion (a rule over a class written once, fixed where it is
  shared); README finding 3 (every failure mode is silent, so the marker is loud). code:
  `compass/tools/validate/runs.py: _run_file_not_graded` and `_not_graded` name each
  switch by hand; `scripts/compass/one_real.py` and `scripts/compass/compare_dashboard.py`
  check neither; `scripts/compass/deploy.sh` builds `OUT/run.json` in its own script, which
  `write_grading` never reaches.
- Rejected: each new switch added to `_run_file_not_graded`. Each must then be remembered
  in every reader, and two readers already miss the existing two.

### D163. Each assumption is a `compass run` flag

An assumption switch is a `compass run` flag with its run-file key, a row of `13` D80,
which `deploy.sh run <run flags>` passes on as it passes `--host-additive`. No environment
variable sets one. Neither `compass advice` nor a new command takes one: a what-if is two
or a few runs, compared by the skill's Steps 4 to 6, the baseline first checked against its
real run.

- Basis. principle: `13` D78 (a setting belongs to Compass only if it means nothing in a
  real run) and D79 rule 2 (no environment level); KISS (an option waits for a second
  user). code: `compass/engines/atom/drive/runfile.py` writes `--host-additive` as
  `host_additive`; the skill's Steps 4 to 6 compare any two runs.
- Rejected: the `COMPASS_WHATIF="p_step_fixed=0.5,..."` variable LLM-Booster#841 ran on an
  unpushed branch: an environment level D79 removed, which no
  artifact records. Also rejected: `compass whatif BASE VARIANT`, which would repeat
  `compass advice`'s point runner for two points, and a `what_if` block in a space file,
  which no scenario sweeps.

### D164. ATOM's settings are listed by family; tasks only for what this topic adds

*The settings* lists ATOM's settings one row per family, each linking coverage.md's
sections 3 and 5. Tasks are cut only for the settings this topic adds (D162, D165 to D167,
D170) and for what the two scenarios need (D171 to D173). A setting Compass refuses or
leaves unverified at the head gets a row with its tier and existing issue, no A2 task.

- Basis. The owner on #5150, 2026-12-21 ([answer 1](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905336528)).
  agent-team's rules, *What gets published* ("do not restate a fact another document owns; link to
  it"); coverage.md carries its own re-check rule, a diff of the key functions.
- Rejected: one row and one task per ATOM setting. Two copies drift, and several refused
  settings are engine-coverage projects of their own that A2 does not name.

### D165. `--host-skip` sets every host entry's `skip`

`compass run --host-skip SEG[,SEG...]` writes `skip` into every host entry the run file
holds, a registered what-if key: the named forward segments cost 0 s on every instance,
both sides of a P/D deployment alike. It takes no side. It is refused beside a run with no
host laws, where it would take no effect, and for a segment outside `SEGMENTS`
(`compass/engines/atom/runner/overrides.py`).

- Basis. code: `compass/engines/atom/run/__init__.py: _check_host` checks `skip` against
  `SEGMENTS`, but only a hand-edited host-laws law file reaches it:
  `compass/engines/atom/drive/runfile.py` has no flag for it. A P/D run file holds a host
  entry per engine config, not per side (`compass/engines/atom/run/__init__.py: entries`,
  `_host_term`; `compass/engines/atom/topology.py: least_intake` tells the decode side's
  entries apart only by their DP width), so a side's skip has no entry of its own where
  both sides share one. principle: `13` D79 rule 2 and D80 (no user writes the run file);
  agent-team's default principles, *Make illegal states unrepresentable; fail fast* ("a
  setting that would take no effect is refused when it is validated"). [#5034](https://github.com/jgong5/ATOM/pull/5034)
  measured no host laws at 8.5/4.5/1.9% mean error (TTFT p90, TPOT p90, throughput per
  GPU) against the max form's 4.5/3.5/1.6%: segment and whole-host answers differ.
- Rejected: document the law-file edit. The user then edits a calibrated artifact by hand,
  its digest moves under unchanged provenance, and the run file holds a value no flag
  resolved. Also rejected: a side key, as `--kv-blocks-factor` takes. It would split a
  shared entry into two, and S2 asks whether host time is the bottleneck, not one side's;
  the device-time factor already takes a side.

### D166. `--kv-blocks-factor` multiplies each engine's KV pool

`compass run --kv-blocks-factor F` multiplies every engine's KV pool;
`--kv-blocks-factor prefill=F,decode=G` multiplies each P/D side's, a side not named
keeping its own. Each factor is above 0 and not 1, one registered what-if key. The pool is
the block count ATOM's own budget arithmetic gives over the substituted readings, then
times its side's factor. A single server has no sides: it takes only the bare `F`, and a
side key there is refused by name. "Unbounded" is a factor large enough that the run's
`atom:scheduler_kv_cache_blocks` never reaches full, which the guide says how to read.

- Basis. The owner on #5150, 2026-12-21 ([answer 2](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905440074),
  [answer 4](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905759863)).
  principle: `03` D14, "substitute the readings, never the arithmetic": the factor
  applies after ATOM's arithmetic and copies none of it. code: the pool reaches
  `atom/model_engine/block_manager.py: BlockManager.__init__` as
  `config.num_kvcache_blocks`, planned in `atom/model_engine/model_runner.py`
  (`plan.with_paged_entries`) over the readings `compass/cost/memory/readings.py`
  substitutes; `atom/config.py: Config.num_kvcache_blocks` has no argument; a deployment's
  run file already keys a value by side (`compass/engines/atom/topology.py: DP_WIDTHS`,
  each side's DP width).
- Rejected: a datasheet copy with a larger `device.memory.capacity_bytes`, which works
  today (`compass/cost/artifacts/keys.py: machine_platform` keys the device by its name
  and arch, never its capacity). It grows the pool by bytes rather than a factor, and, an
  input file stating another card, its run is a configuration (D161, D168): no grader
  refuses it, though no real run of that card exists to grade it against. A literal
  `--kv-unbounded` switch loses as well: a pool no admission waits for still evicts a
  prefix cache the workload outgrows.

### D167. `--device-time-factor` scales device time by side or forward kind

`compass run --device-time-factor prefill=F,decode=G` scales both kinds; either key alone
scales its kind, and the kind not named keeps its device time, as a side not named keeps
its pool under `--kv-blocks-factor` (D166). Each factor is above 0 and not 1, one
registered what-if key. `compass/cost/registry.py: build_backend` composes a wrapper over
the run's backend, as it composes `StepFallbackBackend`. The wrapper multiplies each
forward's device seconds by its factor (below), a decode's target and draft passes alike,
and states each scaled term `declared`, its note naming the factor. Host segments, hops,
the KV link and the Store keep their prices. It serves step linear laws and the step
roofline alike.

Which factor a forward takes:

- Under P/D, its side's (`compass/cost/deployment.py: Deployment.side`): the prefill
  factor on the prefill side, the decode factor on the decode side; a side whose kind is
  not named keeps its device time.
- On one server, its kind's. A forward with a prefill row takes the prefill factor, a
  middle chunk among them (`compass/engines/atom/runner/overrides.py: FORWARD_KINDS`, a
  prefill chunk that produces no output). A DP rank's dummy forward (`overrides.py:
  DUMMY_KIND`) takes the prefill factor at a step its group prefills
  (`compass/cost/shape.py: BatchView.group_prefills`), the decode factor at any other.
  Every other forward takes the decode factor.

The wrapper's `least_output_step_s` is the inner backend's times the least factor it
applies, 1 for a kind not named. The decode lead (`01` D3.7) declares from
`compass/engines/atom/topology.py: least_output_step`, which builds each law's backend
apart from the run's; T4 passes the run file's factor key to that `build_backend` too, so
the step it declares is the wrapper's and never exceeds a scaled one.

LLM-Booster#841 scaled a kind's fixed and per-token work apart (prefill per-token x0.8 gave +5.9%
throughput, prefill fixed x0.5 +1%). That split is a later extension of this flag's
syntax, a kind's key split into parts, which only a step linear law's form can price; no
task builds it now.

- Basis. The owner on #5150, 2026-12-21: answer 2 names the flag and gives the KV factor
  Q8's syntax, a side not named keeping its own; answer 3 has S2 scale prefill or decode,
  so either key stands alone. principle: `01` D4 (a forward's charge composes the
  backend's device time with host time, by one recurrence per runner), so device time has
  one seam whatever the backend. code: `compass/cost/fallback.py:
  StepFallbackBackend` wraps a backend and replaces its terms' provenance; `compass/cost/base.py:
  CostBackend.least_output_step_s` is the bound a wrapper must keep;
  `compass/engines/atom/topology.py: least_output_step` calls `build_backend({STEP_LINEAR:
  law}, Deployment())`, so a wrapper only the run's backend holds never reaches the decode
  lead; `compass/cost/cost.py: CostTerm.__post_init__` raises on a fallen-through term
  priced at 0 s, which a factor of 0 makes of the roofline term a step grid run falls
  through to. README glossary: declared is "the method of a term some input of which is
  assumed".
- Rejected: port `COMPASS_WHATIF`'s parts: fixed, per-token, draft and host per side;
  Store load, save and master; the P/D link. Its split exists only in a step linear
  law's form, it is a variable (D163), and its Store and link factors repeat what an
  entry copy or network file states (D168). Also rejected: both keys required, a
  decode-only change writing `prefill=1`. A factor of 1 takes no effect, so it is
  refused, as `--kv-blocks-factor` refuses one. Also rejected: refuse the factor beside
  `--decode-lead`. A what-if compares a variant with its baseline under the same
  configuration (the skill's Steps 4 to 6), so no deployment run with the decode lead
  could take the factor.

### D168. Every other assumption stays a stated input

The KV link (`--network`), the Store (a copy of its entry), acceptance
(`--spec-decode-acceptance-*`, `--acceptance-record`), the router's CPU
(`COMPASS_ROUTER_QUEUE`) and the card (`--device PATH`) are set as they are today. A run on
a copy of one of them is a configuration (D161): the copy is echoed with its digest
(`13` D79 rule 3), and its row says so.

- Basis. principle: KISS (A2 names no host cost, an unbounded KV cache and faster prefill or
  decode, and nothing else). code: coverage.md section 3 tiers the Store and link rows
  free; `compass/engines/atom/drive/runfile.py` holds each flag.
- Rejected: factor flags for the Store and the link, LLM-Booster#841's largest lever being Store load
  x0.5. Each is already a stated input whose copy prices the change, so a flag would be a
  second way to set one thing.

### D169. A bundle takes the what-if flags and the free tier

`compass run --bundle` and `deploy.sh run --bundle` take the what-if flags, and any ATOM or
router argument change whose resolution reads the bundle's same entries, the free tier. A
change that moves a key is refused, naming the key. The replay's comparison with its
export (`compass/engines/atom/drive/bundle.py: _compared`) digests each run file with the
registry's keys taken out, `skip` from each host entry among them, so a what-if flag moves
no key; T11 changes `_compared`. The seal check is unchanged. This amends `19` D122, under
which a replay takes nothing beside `--bundle` but the user's own flags.

- Basis. The owner on #5150, 2026-12-21 (answer 1). code:
  `compass/engines/atom/drive/bundle.py` replays one command, refusing every flag and ATOM
  argument but `USERS` and the per-run keys (`compass/core/runfile.py: PER_RUN`), and any
  changed `configuration_digests`, which digest each top-level key whole, `host` with its
  `skip`; `19` D122 makes the bundle the carrier to a CPU machine.
- Rejected: what-ifs only on a host that reads the shared store. That changes no code and
  serves both scenarios, but a user holding only a bundle cannot tune.

### D170. Route 6 and one what-if skill, renamed `compass-whatif`

The `compass` skill's route 6 sends both kinds of what-if to one skill. Its
`reference/coverage.md` gains the assumption switches: their flags, what each changes,
what a run under one may claim, and that the graders refuse it. Its examples become S1
and S2 with their runs linked. Route 6's row adds "or one of Compass's own assumptions" to
the changes it names. Its content then outgrows "config", so T8 renames it
`compass-whatif`, updating route 6 in `.claude/skills/compass/SKILL.md` and `SKILL_zh.md`,
`19` D108 and its file-table row, and every link.

- Basis. The owner on #5150, 2026-12-21 (answers 2 and 4). principle: High cohesion (one
  home for "what if X changed", which both kinds answer with the same steps). code: the
  skill holds how-to-set commands (coverage.md section 5), its Steps 4 to 6 compare a
  baseline with any variant, and route 6's row names only configuration changes; `git
  grep compass-config-whatif` finds the name in those two skills and in `19` alone.
- Rejected: a separate guide or skill for the assumptions. Two places would then answer
  "what if prefill were 20% faster" and "what if `--long-prefill-token-threshold` were
  4096" with the same steps.

### D171. S1 searches LLM-Booster#945's simulatable arms on the head's calibration

S1 runs DeepSeek-V4.1-Flash 2P1D, P DEP2 and D DEP8, with the Mooncake Store, AgentX c512
over the HTTP router, as *Scenarios* lists its arms. Its laws come from the IRSW4 side-pair
calibration at the head (`scripts/compass/PD_CONFIG_SEARCH.md`, step 3), never a re-key;
T9 names the real run arm A is compared with, sets EPLB and every other argument as that
run, and lists each calibration run with its cards and time for the owner's approval
before any starts. The arms run as `compass advice` points through `19` D110's `router`
block field (T5, the open backlog issue [#3496](https://github.com/jgong5/ATOM/issues/3496),
which `plan` moves under #5065), each once per seed of a top-level `seeds` list in the
space file (T6), its client under `COMPASS_HARNESS_SEND_ORDER_SEED` and its deployment under
`COMPASS_ROUTER_SEED_FROM_ORDER=1`; the result table gives each metric's seed mean and
each seed's value. S1 is shown as: arm A checked against its real run with `one_real.py`;
the table; per arm the attribution `reference/router.md` names; all posted on LLM-Booster#945.

- Basis. The owner on #5150, 2026-12-21 ([answer 3](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905646402)).
  code: coverage.md section 3 marks the gRPC router path and `agentic` unverified and
  section 8 places `--engine-decode-rank` in open ROCm/ATOM#4174;
  `scripts/compass/PD_CONFIG_SEARCH.md` says the complete case's laws "are keyed by that
  tree's ATOM source, which the head's is not"; `compass/tools/advice/space.py` refuses
  the `router` field `19` D110 states, code departing from a design decision, a defect to fix; the
  send-order seed exists per client run (`scripts/compass/client.sh`, recorded in its
  export as `send_order_seed`) and `compass advice` sets none. The skill's Step 4: a
  routing what-if takes four or five paired seeds.
- Rejected: reproduce LLM-Booster#945's gRPC arms. That needs simulated gRPC sessions, whose paths
  keep wall-clock code, and ROCm/ATOM#4174 landed upstream and synced. Revised by D176 to
  D181 (#5483): arm A also runs over simulated gRPC Sessions (S1g), for #5469's named
  result; S1's fan over the HTTP router stands as the
  [Ruling on #5333](https://github.com/jgong5/ATOM/issues/5333#issuecomment-7976240701) has
  it, its TTFT and SLO marks an HTTP deployment's; an arm needing ROCm/ATOM#4174 still
  waits for it. Also rejected: run
  `compass advice` once per seed under the two variables, which works today
  (`compass/engines/atom/advice/check.py: Command` runs under `os.environ`): an environment
  level (D163), and the pairing left to an agent's arithmetic.

### D172. S2 reads S1's arm A with L1, then three what-ifs

L1 reads S1's arm A simulation as a past run, side by side with arm A's real run's
report-data where it exists. Its TTFT split, ITL against batch, forward verdict and anomaly
windows name where time goes; then one what-if per part it points to, against arm A
(*Scenarios*), finds the bottleneck: the part whose change moves the metric most, shown
with each run's per-request split. If jgong5 prefers a single instance first in atom_profiling_skills#244, S2
uses DeepSeek-V4.1's DPA4 single instance instead, and T10 lists its laws and runs with
their GPU use for the owner's approval before any starts.

- Basis. The owner on #5150, 2026-12-21 (answers 3 and 4). reference:
  [wuhuikx/LLM-Booster#971](https://github.com/wuhuikx/LLM-Booster/issues/971)'s acceptance
  (say whether a change comes from hits, queueing or DP balance) and
  [wuhuikx/LLM-Booster#786](https://github.com/wuhuikx/LLM-Booster/issues/786); one
  deployment for both scenarios takes one calibration.
- Rejected: the DPA4 single instance from the start. L1's PD TTFT split, its richer
  reading, would go unshown; it stays the fallback.

### D173. What L1 needs from a simulated run

L1 reads a run directory `compass run` or `deploy.sh` writes, with one Compass change:

1. **Client records.** `artifacts/profile_export.jsonl`, aiperf's own records, stamped on
   the simulated clock plus `EPOCH_NS`, 1 s. Only the records sit on that clock: the log,
   `artifacts/logs/aiperf.log`, stamps its lines on the host's wall clock, so L1 reads its
   phase counts and none of its times.
2. **Report-data.** `prometheus.json`, CI's report data in the form `export_report.py
   --save-data` writes, every time the simulated clock's from 0, its two GPU forward
   panels predicted. The records thus sit a fixed 1 s ahead of the series, not a host
   clock skew. The client export, `artifacts/client_run.json`, states both axes (T7), so
   L1 reads them rather than copying the constant.
3. **The deployment.** Each instance's role from the directory (`prefill/`, `decode/`,
   `prefill<k>/`), its ATOM arguments, chunked transfer among them, from `run.json`'s run
   file, and each instance's log, `<name>.log`.
4. **Its kind.** Simulated where `run.json` holds `run_file`, and its what-if keys
   (D162), which L1's verdict states.
5. **What it lacks by construction**, each to be named, never read as 0: the host view
   (per-process CPU, GPU clocks and node telemetry would measure the simulator), the PD
   user-visible TTFT `mesh_ttft` (the router times it on the wall clock, so L1 takes
   aiperf's), KV transfer and Store failures, engine tracepoints and OTLP spans, GC
   pauses.

Compass also offers each request's split, `request_split.json` (queue, prefill,
kv_transfer, decode), in place of OTLP spans. L1's reader is atom_profiling_skills#244's.

- Basis. code: `compass_harness/compass_harness/timesource.py: sim_ns` and
  `compass/core/carriers.py: EPOCH_NS` stamp the records, and its import hook rebinds
  `time` only in aiperf's phase lifecycle and agentic replay, and the worker's
  `process_clock` (`timesource.py`'s docstring); `scripts/compass/one_real.py:
  AIPERF_LOG` is the log's path; `compass/tools/report/prometheus.py` writes `DATA`
  and states `NOTES` and `OVERALL_TTFT`; `compass/engines/atom/run/metrics.py:
  FAMILIES` holds TTFT, ITL, queue time, KV transfer, decode batch size, context tokens
  and GPU forward; `scripts/compass/deploy.sh` writes each instance's log. reference:
  atom_profiling_skills `skills/l1-serving/SKILL.md` (Inputs, a past run) and its
  `recipes.md` (the panels its breakdown reads); atom_profiling_skills#244 ("Depends on
  jgong5/ATOM#5150, whose design states what L1 needs"). README scope table: the Atomesh
  router takes no Compass change, so no simulated `mesh_ttft`. agent-team's rules, *What
  gets published*: a fact that must stay in step with code is held by the code, which
  L1, in another repository, cannot import.
- Rejected: simulated stand-ins for L1's host view, such as per-process CPU from the host
  laws. A stand-in reads as a measurement of a server that never ran (principle 6). Also
  rejected: L1 hard-coding a 1 s offset, which a change to `EPOCH_NS` would misalign
  silently.

### D176. A simulated P/D server answers atomesh's gRPC Session on its frontend's clock

On a gRPC run (D178) each frontend serves ATOM's own `AtomEngineServicer`, its handlers on
the API process's `CompassEventLoop`, the frontend LP's clock owner, and its wire, grpc.aio's
reads and writes, on a loop of its own in thread `AtomGrpcServer`, as in a real run. The
wire hands each message it reads to the API loop, and writes each message the servicer
sends as soon as it is stamped. A Session's requests are held as `HttpChannel` holds
HTTP's: each RequestSpec is handed on alone once its stamp (D177) is released and has its
turn, in (arrival, seq) order rather than wire order, charged `grpc_intake`, its stamp
taken out; an unstamped one inside the run is rejected INVALID, as an unstamped HTTP
generation is answered 400. `_preprocess` is a service job of the frontend's executor,
charged `grpc_prep`, and each `Session.flush` is charged `grpc_stream` before what it
queues is stamped. The unary calls (PrepareStructuredOutput, GetServerInfo, GetModelInfo,
HealthCheck) pass unstamped and uncharged, as `/health` does. A Generate call inside the
run, which atomesh sends for a request with `n` above 1, is refused by name and counted in
the run summary's refusals, as an unstamped HTTP generation is. This amends `01` D5.1: the
servicer joins that loop, and the wire keeps its thread.

- Basis. requirement: the [Ruling on #5333](https://github.com/jgong5/ATOM/issues/5333#issuecomment-7976240701)
  names simulated gRPC transport. principle: README principle 1, so the Session's own
  admission (`atom/entrypoints/grpc/session.py: Session.submit`, `ADMISSIONS`), its int32
  prompt frames (`atom/entrypoints/grpc/frames.py: _request`) and a decode server that detokenizes nothing run as
  ATOM's. code: `atom/entrypoints/grpc/server.py: start_grpc_server` serves grpc.aio under
  `asyncio.run` in thread `AtomGrpcServer`, and `AtomEngineServicer._submit` runs
  `_preprocess` through the loop's default executor; `compass/core/loop.py: HttpChannel`
  holds an HTTP request so, and `classify` registers a service job by its qualified name.
  Prototype: with the whole server on the API loop (`5eaab0fe6f`), a Session's second
  message waited for the loop to take the first one's write, while the loop sat in a
  2.1 ms `grpc_intake` charge past the router's horizon and the router waited for that
  message (fixed by `8f3968ffc0`); under the router queue a request written later can
  arrive first (`3450f1cc0c`). `atom/mesh/src/routers/grpc/engine/atom/mod.rs:
  AtomCalls::start` sends a request with `n` above 1 as a Generate call, never on the
  Session.
- Rejected: the HTTP path priced with gRPC-fitted terms (*Simpler alternative*). Also
  rejected: the whole server on the API loop, the stall above; and the server's own loop
  as a second clock owner of the frontend LP, which has one (`01` D5.1).

### D177. A Session request's stamp rides each leg's `kv_transfer_params`; D's outputs are counted

A request's stamp is the `compass` entry, `a:<arrival>;s:<seq>`, of P's RequestSpec's
`kv_transfer_params` on `router->frontend-P<k>:http`. P's Completions item carries its
relay stamp in `kv_transfer_params_output` on `frontend-P<k>->router:relay`, with
`compass_relay_s` beside it where P's entry prices a relay (D180), and the router restamps
only `compass` onto D's RequestSpec, on `router->frontend-D<j>:relay`. D's outputs carry
nothing: each StreamBatch entry and each Completions or Rejected item a decode Session sends
takes the next seq on `frontend-D<j>->router:stream`, in send order, at its flush's time,
and the router counts them in read order. A cancel stays HTTP: the router LP sends its
stamped cancel body to the instance's HTTP port, and `HttpChannel` takes it at its turn,
aborting the Session request whose stamp held that seq.

- Basis. code: `atom/entrypoints/grpc/frames.py: _request` refuses every RequestSpec field
  `_READ` does not list, `trace` and `arrive_time` among them; it lists `kv_transfer_params`,
  which `atom/mesh/src/routers/grpc/engine/atom/pair.rs: run` sets on both legs, copying
  P's output into D's; `compass/core/carriers.py` already carries an HTTP relay's stamp and
  `RELAY_SERVICE` there; `session.py: Session.send` writes one ordered stream a Session;
  `atom/mesh/src/compass_router.rs: Lp::hold` holds a message by channel and seq;
  engine_v1's `Abort` holds `seq_ids` alone.
- Rejected: `RequestSpec.trace`, which the Session refuses, so reading it changes ATOM's
  `frames.py` (D181). Also rejected: gRPC call metadata, per call where one Session carries
  an instance's every request; and a stamp per StreamBatch entry, bytes and a parse on
  every decode step where the Session's order already names each message.

### D178. On a gRPC run the router is LP `router` and holds the gRPC P/D path

A router whose arguments carry `--atom-grpc-session` makes a gRPC run. `deploy.sh run` gives
it each instance's `grpc_url` from `server.json`, keys `ATOM_COMPASS_ROUTER_WORKERS` and
`_ORDER` by those URLs, and names each one's HTTP URL for cancels; the run file states
`grpc` and `router_in_s` whatever the instance counts, so a 1P1D router is LP `router` too.
`compass_router.rs` takes the gRPC path in the turns it gives HTTP's: `placed` once
`plan_for` picks the pair and its loads are reserved; each leg's stamp written (D177); P's
Completions item held and restamped for D (`Job::Relay`); each D output held by its seq,
its turn ending once the response task has handled it, each SSE event written meanwhile,
none or several, stamped on `router->traffic:stream` (`Job::Event`). Under the LP alone, a
SubmitBatch holds one RequestSpec, each Session opens before the run, and request ids are
drawn from the run's seed. Refused by name: `--atom-grpc-session` where an instance names
no `grpc_url`, and on a gRPC run a prefill answering early, a chunked transfer, a stream
bypass and `COMPASS_ROUTER_QUEUE`, since the prefill entry's queue prices the router there
(D179).

- Basis. code: `compass/engines/atom/drive/runfile.py: deployment` gives `router_in_s` only
  under `--dp-aware` or several instances, and a router outside the LP passes on the
  client's `tracestate`, which reaches no Session (D177); `compass_router.rs`'s P/D turns
  (`placed`, `relay`, `stream`) are called from `routers/http_pd_router.rs` alone;
  `routers/grpc/engine/atom/session.rs`'s writer
  drains what is queued into one SubmitBatch a wake, and bounds a Session's opening by
  `OPENING`, 10 wall seconds; a decode output can end in no SSE event or several
  (`routers/render/chat_streaming.rs`); `atom/mesh/src/cliargs.rs:
  determine_connection_mode` serves HTTP when no worker URL is `grpc://`, so the flag
  beside `deploy.sh`'s `http://` URLs does nothing. Owner ruling on #449 (`01` D7): the
  router is an LP, its policy code untouched. brecAx2's prefill runs
  `ATOM_PD_EARLY_HANDOFF=0` with no chunked transfer. principle: agent-team's default
  principles, *KISS and YAGNI* and *fail fast*.
- Rejected: `01` D7's channel segment at 1P1D, through which no carrier passes over gRPC.
  Also rejected: early handoff and chunked transfer over gRPC now, two prefill answers held
  for runs nobody named.

### D179. The router's queue prices its rendering, encoding and decoding

On a gRPC run the router's CPU is its queue (`compass_router.rs: Queue`), mode `replace`,
with the terms a gRPC record fits (D180): `request_s` over the client body's bytes, for its
parse, render, encode, policy picks, hash chains and leg calls; `relay_s`; `chunk_s` an SSE
event, for decoding, parsers and SSE encoding; the prepare pool, for the JSON parse. They are
a `router_queue` term of the prefill side's host entry, where `ingress` is, which `runfile`
writes into the run file's `router_queue`; a gRPC run whose prefill entry lacks it is
refused. P and D charge no tokenizer call there, making none (`06` D33).
`COMPASS_ROUTER_QUEUE` and its bench file serve HTTP runs as before; on a gRPC run the
router's CPU is no switch, which amends D168's row.

- Basis. measured: brecAx2's `router.stamps`, 89,849 requests: the router's `prep` CPU
  (render and encode) is 2.7 to 3.4 ms per MB of client body from 100 kB to 2.5 MB,
  fastokens' encode under 1 ms of it, so linear in bytes, `QueueSpec.request_s`'s form; it
  spans 0.15 to 6.7 ms, which a constant `router_s` cannot hold, hence `replace`. code:
  `compass/cost/networks/atomesh-router-queue-b3.json` is an HTTP bench with no render or
  encode; `compass/tools/drive/router_queue.py: build_entry` reads an unkeyed file;
  `compass/engines/atom/drive/runfile.py` writes a prefill-decode run's `ingress` from its
  prefill entry. principle: README principle 6, since a gRPC run without the term would
  charge its tokenizing 0 s.
- Rejected: a tokenizer term on the router a token, a second form for one router's CPU,
  where rendering, not encoding, dominates. Also rejected: a fitted file named by
  `COMPASS_ROUTER_QUEUE_PARAMS`, unkeyed, so HTTP bench values could price a gRPC run
  unseen.

<a id="d180-a-grpc-record-at-the-head-fits-the-sessions-host-terms"></a>

### D180. A gRPC record at #5333's ATOM fits the Session's host terms

A gRPC host entry prices `grpc_intake {fixed_s, per_token_s}` at a request's turn, the
loop's other work a request fitted into it; `grpc_prep {fixed_s, per_token_s}`, the
`_preprocess` job; `grpc_stream {per_flush_s, per_entry_s}`; on a prefill entry
`grpc_relay {fixed_s, per_token_s}`, the relay's service on decode's loop beyond
`router_s`, as HTTP's `relay`; and the hops `router_in_s`, `router_s`, `admission_s` and
`stream_s`, fitted from paired clocks rather than stated. `_check_host` refuses a gRPC run
whose entry lacks one; `http_intake`, `http_stream` and `tokenizer` go uncharged there.
`compass fit host` fits them from a record's `steps/grpc.stamps`, written by a recording
frontend serving `--grpc-port`, which `compass record` assigns and names as `server.json`'s
`grpc_url`, and from `router.stamps`, written by atomesh under `ATOM_COMPASS_ROUTER_STAMPS`,
which `deploy.sh record` sets for a gRPC router; `compass record` refuses
`ATOM_GRPC_DECODE_KV_OUTPUT=1`, which changes D's outputs. #5469's record is S1's pair under
arm A's gRPC router, on AAC at #5333's ATOM (*The tree*, below): P DEP2 and D DEP8 on two
nodes in one `-g 2,8` lease, AgentX c512 for 900 s, every engine argument and variable as
#5333's calibration plus arm A's gRPC one, `ATOM_GRPC_ROUTER_PREFIX_HASH=1` on P and D, its
run list posted as a record; S1g's simulated run sets the same. The entry names its record's
`ATOM_GRPC_ROUTER_PREFIX_HASH`, which decides whether `_preprocess` hashes each prompt or
takes the router's chain, and a gRPC run whose servers set another is refused by name.
brecAx2 fits nothing and stays the graded run.

- Basis. The [Ruling on #5101 of 2026-12-21](https://github.com/jgong5/ATOM/issues/5101#issuecomment-7900074081)
  (a host refit reads new calibration records on AAC, graded reals validate only); the
  owner on #5150 ([answer 3](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7905646402):
  S1's laws come from a calibration at the head, not a re-key) and
  [the owner's directive](https://github.com/jgong5/ATOM/issues/5150#issuecomment-7915913674)
  (topic 23's GPU runs need no per-run approval); #5101's Scope (GPU spend under the pool's
  rules, no further ruling). code: `atom/entrypoints/grpc/server.py:
  AtomEngineServicer._submit` drops a Session request's `prompt_hash_chain` unless
  `ATOM_GRPC_ROUTER_PREFIX_HASH` is set, which brecAx2's `prefill0.sh` and `decode.sh` set
  and `compass/engines/atom/run/step_grid.py: keyed_env` keys no law by; brecAx2's
  `prefill0/run.json` and `decode/run.json` hold
  `host_key.atom` `c1b72cb2d0d0...` and were recorded on pit2, where #5333's laws are AAC's
  at `32561f57a52c`; `compass/engines/atom/run/__init__.py: _check_host` and `HOST_TERMS`
  know the HTTP terms alone; `compass/engines/atom/drive/serve.py: OWNED` assigns no
  `--grpc-port`; `compass/engines/atom/run/__init__.py: _stamp_intake` stamps HTTP in a
  record by patches from Compass. A
  PrepareStructuredOutput call waits on the frontend's loop, so a router's time read as a gap
  between the client's send and P's read holds that loop's backlog: the router's stages need
  stamps of their own.
- Measured. The prototype's terms (`5ce5a2b459`, `5b14a02035`) priced recipe A in sample
  over 3600 s (`/share_nfs/xingjche/grpc_ab/fit/recA_v3/insample.txt`): throughput +0.1%,
  TTFT p50 +6.5% and p90 +19.9%, the paired KV-transfer p50 at 0.95 of the real's, where
  HTTP's arm A prices it at 603 against 62 ms. TTFT p90's excess sits in `queue_s`, the
  client's send to the first prefill forward (1.204 of the real on totals, +457 ms at the
  paired p90), and in `prefill_s` (1.106). This design's terms hold little of it. At
  brecAx2's p90 client body, 1.2 MB, the router's `request_s` is 10.7 ms, its prepare pool
  1.9 ms and the hops 0.75 ms; P's `grpc_intake` and `grpc_prep` charge 2.9 ms at their p90,
  in all 1.4 times the record's own loop and executor CPU, and the record's P front, a Session
  message read to its engine send, stays within 26 ms at p90 in every 60 s window
  (`/share_nfs/xingjche/agent_team/scratch/5483/pfront.py`). The rest is P's engine queue
  behind its prefill steps, which the prototype's own P step law priced: from 600 s on, the
  paired median excess of `queue_s` per 60 s window follows `prefill_s`'s (correlation 0.81
  over 50 windows), while in the first-turn burst before it `queue_s` swings by up to 1.36 s
  either way with `prefill_s` within 52 ms. #5469's named result therefore rests on #5333's
  step laws and on P's queue in that burst far more than on these terms.
- Rejected: fit from brecAx2's own stamps, which it holds: no GPU, but a re-key across
  digest and host CPU that the owner ruled out for S1, and the graded run pricing itself.
  Also rejected: the HTTP terms refitted on a gRPC record, naming code a Session never runs.

**The tree (#5499).** #5503 records and #5469 simulates at #5333's ATOM, `atom_digest`
`32561f57a52c` (X), at which #5333's step laws, host laws and memory readings are keyed,
wherever the head has moved. Each spike cuts its branch from B, the newest commit of
`feature/atomcompass_new` at X when the spike starts: the tip while the tip holds X, else
the first parent of the first commit that moved the digest. Each landed PR that the
spike's `Depends on` lines reach, directly or through their own, and that B lacks is a port
on that branch: its squash commit cherry-picked whole, in landing order, the commit naming
the landed commit and PR and stating that `atom_digest` is unchanged, as `22` D154's ports
onto its pin do. A port that conflicts takes the landed commit it needs as a port too,
named. Nothing is merged: a task branch's parents carry whatever moved the digest. Before
the spike takes the lease its record or run uses, `scripts/compass/pair/digest.py` prints X
for the tree commit, run as `scripts/compass/PD_CONFIG_SEARCH.md` (*Simulating your own
ATOM tree*) runs it: over the commit's `atom/` and `compass/core` runtime and shims from
`git archive`, with the tree's own `compass/engines/atom/run/__init__.py`. The run list
names the tree commit, B, each port and X. #5503's record then shows X as each instance's
`run.json` `host_key.atom` before #5505 fits. #5505 fits at its own head, and the code
tasks develop and land at the integration branch as cut. A change a spike needs that moves
the digest is not ported: it is a re-pin, #5333's pair calibrated again at a new pin, which
the owner decides.

- Basis. The owner's [Ruling (c) on #5470](https://github.com/jgong5/ATOM/issues/5470#issuecomment-7977528385)
  lands it at the integration branch, off PD's critical path, where its launchers in
  `atom/models/deepseek_v41/mono/` move the digest, while topic 22's work keeps its pin;
  `22` D154 keeps a pin and its ports, and leaves a re-pin to the owner; README principle
  10 (costly measurements reused, stated where used); agent-team's default principle
  *Measure first; prefer two-way doors* (no GPU spent, and a recalibration stays open).
  code: `compass/engines/atom/drive/runfile.py: law_readings` looks laws up at the run's
  own `run.atom_source()`, so #5469 at another digest refuses on the CPU, while nothing
  refuses a record at another digest, whose fit would key the gRPC entries apart from
  #5333's step laws; `compass/pricing/step/fit/samples.py` takes each record's `run.json`
  `host_key`, by whose `atom` `fit/host.py` keys the entry, so a fit at any head keys G4's
  entries at X; `digest.py` and `compass/engines/atom/run/__init__.py:
  committed_atom_digest` read a commit's digest with no GPU. #5333 calibrated at
  `557e58f305`; since then the digest's inputs changed only inside names `COMPASS_ONLY`
  lists, and `digest.py` prints X at `2e30fdff32`. D154's ports are commits on `task-5075`
  and `task-5384`, each naming its landed PR.
- Rejected: recalibrate #5333's pair at the moved head. About 4.2 h of 10-card AAC leases
  and fits over about 11 h of CPU-only leases by #5333's run records, while AAC cards are
  scarce, for an ATOM change whose every launch, by #5470's exit criterion, packs what it
  packed before; and it still needs a pin, since the head can move again between the
  calibration, the record and the run. Also rejected: re-key #5333's laws, which the owner's answer 3 on #5150 rules out
  for S1; a base fixed now, which makes every G PR landing while the head still holds X a
  port; and the tip less the commits that moved the digest (their revert, or
  `PD_CONFIG_SEARCH.md`'s aligned tree): one commit per mover instead of a port per PR, but
  the tip's Compass, written against the moved ATOM, then runs on X's, a mismatch only a
  run or the CPU gate shows, and a mover that Compass later adapts to does not revert alone.

### D181. One bootstrap patch hooks ATOM's gRPC server; atomesh takes the router's calls

No call is added to ATOM's Python. `compass.engines.atom.run.frontend`, on a run file that
states `grpc`, replaces `atom.entrypoints.grpc.server.start_grpc_server` with Compass's
start: ATOM's `AtomEngineServicer` given a Compass subclass of its `Sessions` and
`Session`, whose `send` stamps each message and hands it to the wire, and whose `flush` on
a prefill writes the relay stamp (D176, D177). A recording frontend's stamps (D180) patch
the same way, as `_stamp_intake` does. `compass/engines/atom/HOOKS.md` lists both. Atomesh
takes Compass's calls in its gRPC router (D178) and for its stamps (D180), each returning at
once without its variable, as its HTTP router's do.

- Basis. overlay: *Few ATOM hook points* allows "a bootstrap patch applied only when Compass
  is on", Compass off byte-identical. code: `atom/entrypoints/openai/api_server.py: main`
  imports `start_grpc_server` where it calls it, after `create_engine` has run
  `run.frontend` (`atom/model_engine/llm_engine.py`);
  `compass/engines/atom/clock_modules.py: CLOCK_MODULES` already gives
  `atom.entrypoints.grpc.server` and `.session` the LP clock;
  `compass/engines/atom/run/__init__.py: atom_digest` hashes ATOM's Python less
  `COMPASS_ONLY`, and #5333's step laws, host laws and readings are keyed at
  `32561f57a52c`. The owner ruling on #449 put the router LP's calls in atomesh.
- Rejected: a call in `start_grpc_server`, as `_served_app` hands HTTP to `HttpChannel`:
  one line, but it moves `atom_digest`, and every law and reading #5333 published refuses
  at the new head. Also rejected, for atomesh: a Compass proxy between the router and the
  servers, holding Session messages with no atomesh call. It sees neither the router's
  placement turn and its policies' clock, which #449 keeps in the router's own process, nor
  its render and encode stages, and adds a hop the deployment lacks. And for the record:
  atomesh's own tracing, which opens no span under `routers/grpc/`, `routers/prepare/` or
  `routers/render/`.

---

### D184. One read-only command says what limits a simulated P/D run

`python -m compass.tools.report.bottleneck OUT` reads one finished run and prints a
session's turn by part, the cards' busy shares, the parts in order of size with the switch
that tests each, and a bound and a verdict per neighbouring xPyD. It is neither a what-if
switch, so D163 stands, nor a field or a step of `compass advice`: it changes no run and
starts none, and the `compass` skill's route 7 and `compass-advice` name it.

- Basis. Phi-C's decision, 2026-12-28 ([#6500](https://github.com/jgong5/ATOM/issues/6500)). code: `request_split.json`, the cost lines and the decode engines' histograms
  already hold every number it prints. S2 (D172) keeps the operator-level reading, L1's.
- Rejected: a part of `compass advice`. A run that no search started, a user's own
  deployment, would then have no reading.

### D185. A bound rules a neighbour out; only a simulation recommends one

A neighbour is `ruled out` where it cannot meet a limit the run misses or, for a run that
misses none, where the most it could gain is still a loss: a run that misses a limit may need
cards that lose throughput per GPU. Every other neighbour is `simulate next` or `not decided`:
one with fewer cards on one side slows what reaches the other, whose waits then shrink by an
amount one run does not give. No line recommends a deployment, and what follows a candidate is a
simulation, never a real run.

- Basis. Phi-C's decision, 2026-12-28 ([#6500](https://github.com/jgong5/ATOM/issues/6500)). code: a bound assumes the parts a change
  acts on fall to 0 and holds the run's prefix hits and lengths fixed, so it is not a
  prediction; `19` D111 leaves the recommendation to simulated points.
- Rejected: a predicted gain per neighbour. It would need the neighbour's queueing and
  prefix hits, which are what a simulation gives.

## Simpler alternative

The simplest design adds no code: document the switches that exist (`host.skip` through a
hand-edited law file, no host laws, `--host-additive`, a datasheet copy for more KV) and run
S1 by hand with `deploy.sh`, one seed. It fails A2's "Compass's own assumptions", since no
input makes prefill or decode faster by a stated factor; it breaks `13` D79, since a user
would write the run file's `host.skip` by hand; and a datasheet copy standing in for more
KV is a configuration of a card nobody has (D166), which no grader refuses, where A2 names
an unbounded KV cache among Compass's own assumptions. One seed cannot call a routing
difference by the skill's own rule.

For the gRPC arms (D176 to D181) the simplest design keeps the HTTP path and prices it with
gRPC-fitted terms: `http_intake` and `http_stream` at a Session's values, decode's
tokenizer at 0, the router's queue at its rendering and encoding (the prototype's notes,
`/share_nfs/xingjche/grpc_ab/notes/grpc_design.md`, section 3.5). It fails the Ruling on
#5333, which asks for simulated gRPC transport, and principle 1: the Session's admission,
its routing on prepared text and ids, and decode's intake of ids would be HTTP's, not
ATOM's.

## Low confidence

None. Every decision whose answer rested on a preference, D164, D166, D167 and D169 to
D172, the owner answered on #5150; D180's record rests on the owner's answer 3 and
directive there.

## Dependencies

- No spike: no decision waits on data. D179's form rests on brecAx2's router stamps, D176
  to D180 on the prototype's in-sample run (D180).
- No sync issue: every interface named is in this repository at `3e7e1a24d`, and D176 to
  D181's at `7ffeed6018` (`atom/entrypoints/grpc/`, `atom/mesh/src/routers/grpc/`);
  ROCm/ATOM#4174 is open upstream, so `--engine-decode-rank` stays a listed, unsimulated
  setting.
- [#5482](https://github.com/jgong5/ATOM/issues/5482): `one_real.py`'s TTFT p50 interval,
  which #5469's named result reads.
- [#5189](https://github.com/jgong5/ATOM/pull/5189), landed as `b933ad9eb`: the skill T8
  extends and renames.
- jgong5/atom_profiling_skills#244, assigned jgong5: L1's reader of D173's contract. T10
  waits on it.

---

## Summary

**Deliverable.** This topic; `13` D80's rows for the three flags and its `--bundle` row;
the run bullet of `13`'s command table; `01` D4's *What-ifs* pointer; `19` D122's pointer
to D169; README's index rows. For D176 to D181: `01` D5.1's and D7's pointers, `06` D30's
and D33's, and README's scope rows "API server, tokenizer" and "Atomesh router". No code.

**Scope.** The what-if registry and its refusal; `--host-skip`, `--kv-blocks-factor` and
`--device-time-factor`; bundles taking what-ifs; advice's `router` field and `seeds`; the
client export's clock axes; the skill's assumption switches and its rename; S1 and S2.
For #5469: simulated P/D servers answering atomesh's gRPC Session, its carriers, the router
LP on the gRPC P/D path with its queue, the gRPC host terms, their stamps, fit and record,
and arm A over gRPC against brecAx2 (S1g), the record and the run at #5333's ATOM (D180).

**Non-goals.** ATOM settings Compass refuses or leaves unverified (D164),
`--engine-decode-rank` and `agentic` among them; over gRPC, early handoff, chunked
transfer and a stream bypass (D178), Generate calls and a single server; S1's fan rerun
over gRPC; #5333's pair recalibrated at a head past its digest (D180); a perfect-routing
upper bound, which LLM-Booster#945 asked for on 2026-12-17 (the owner on #5150, answer 1); LLM-Booster#841's fixed and
per-token split (D167); Store or link factors (D168); a `compass whatif` command and
what-if blocks in a space (D163); any change in jgong5/atom_profiling_skills.

**What plan cuts.** One task per module, each with its named result:

| Task | Files | Named result |
|---|---|---|
| T1 the registry (D162) | `compass/engines/atom/run/__init__.py`, `compass/engines/atom/drive/run.py`, `scripts/compass/deploy.sh`, `compass/tools/validate/runs.py`, `scripts/compass/one_real.py`, `scripts/compass/compare_dashboard.py`, `compass/tools/report/html.py`, `compass/tools/report/prometheus.py` | a run, `compass run`'s and `deploy.sh`'s, holding each registered key, `host.skip` and `host_additive` among them, refused by each reader naming the key, and titled a what-if |
| T2 `--host-skip` (D165) | `compass/engines/atom/drive/runfile.py` | the named segments cost 0 s in every host entry, both sides of a P/D run; refused with no host laws and for an unknown segment |
| T3 `--kv-blocks-factor` (D166) | `compass/engines/atom/drive/runfile.py`, `compass/engines/atom/runner/overrides.py` | each side's pool, and the whole deployment's, times its factor; a side key refused on one server; a start at F = 10 on S1's deployment with its CPU and memory |
| T4 `--device-time-factor` (D167) | `compass/cost/registry.py`, a wrapper module under `compass/cost/`, `runfile.py`, `compass/engines/atom/topology.py` | each kind's device seconds times its factor, `declared`, a middle chunk's and a DP dummy's as D167 says; `decode=G` alone leaves prefill unscaled, and `prefill=F` alone decode; its least output step and the decode lead's scaled; a factor of 0 refused; host time unchanged |
| T5 advice's `router` field (D171), as [#3496](https://github.com/jgong5/ATOM/issues/3496) | `compass/tools/advice/space.py`, `compass/tools/advice/simulate.py` | a block's router arguments reach the point's router after Compass's own; two blocks setting them apart refused |
| T6 advice's `seeds` (D171) | `compass/tools/advice/space.py`, `simulate.py`, the result table | each point once per seed under its send-order seed; seed means and each seed's value |
| T7 the clock axes (D173) | `scripts/compass/client.sh` | `client_run.json` states the records' epoch and the series' origin |
| T8 the skill (D170) | `.claude/skills/compass-config-whatif/` renamed `compass-whatif`, `.claude/skills/compass/`, `19_adoption.md` | coverage.md's assumption switches; route 6's row; every link to the new name |
| T9 S1 (D171) | none; runs and a report | the owner's approval of the calibration's runs; arm A against its real run; the seeded table and attribution, posted on LLM-Booster#945 |
| T10 S2 (D172) | none; runs and a report | L1's reading of arm A beside the real run's; the three what-ifs; posted on atom_profiling_skills#244 and LLM-Booster#971. Waits on atom_profiling_skills#244 |
| T11 bundles (D169) | `compass/engines/atom/drive/bundle.py` | a replay with a free-tier change and each what-if flag, `--host-skip` included, runs, `_compared` leaving the registry's keys out; a keyed change refused by key; the seal check unchanged |

A2 is met when these close: a user tunes ATOM on a CPU host or from a bundle, every
setting listed here with how to set it, and S1 and S2 linked with their runs.

**#5469's tasks** (D176 to D181), one module plus tests each, Python, Rust and shell apart.
Sizes are code / test lines, estimated from the prototype's pieces at `86f23b5aa3` and
`ad8d20ec03`, which the tasks port to `compass/`'s paths. A block lands in one stack with
the task that wires it (`Wired by`):

| Task | Kind | Files | Code / tests | Named result | Depends on |
|---|---|---|---|---|---|
| G1 a frontend's gRPC record stamps (D180, D181) | Python | `compass/engines/atom/run/` (a stamps module, armed by `_record_host`), `compass/engines/atom/drive/serve.py`, `compass/engines/atom/drive/record.py`, `compass/engines/atom/HOOKS.md` | 600 / 700 | `compass record` of a server with `--grpc-port` names `grpc_url` and writes `steps/grpc.stamps`; `ATOM_GRPC_DECODE_KV_OUTPUT=1` refused; `atom_digest` unchanged | none |
| G2 atomesh's record stamps (D180) | Rust | `atom/mesh/src/compass_stamps.rs` (new); calls in `routers/ingress.rs`, `routers/prepare/mod.rs`, `routers/grpc/pipeline.rs`, `routers/grpc/engine/atom/pair.rs`, `session.rs`, `routers/render/chat_streaming.rs`, `server.rs` | 900 / 660 | a streamed chat over gRPC P/D Sessions against scripted ATOM instances stamps every stage; nothing without the variable. Wired by G3 | none |
| G3 `deploy.sh record` over gRPC (D178, D180) | shell | `scripts/compass/deploy.sh`, `scripts/compass/_lib.sh` | 45 / 140 | the router takes each `grpc_url`, its stamps land in `OUT/router.stamps`; `--atom-grpc-session` refused where an instance names no `grpc_url` | G1, G2, stacked |
| G4 the gRPC calibration record (D180) | spike: runs | none | one `-g 2,8` AAC lease, about 2.5 h | S1's pair under arm A's gRPC router and `ATOM_GRPC_ROUTER_PREFIX_HASH=1`, c512 for 900 s, on D180's tree, `digest.py` printing #5333's digest before the lease; its run list posted, naming the tree commit, its base and each port | G3 |
| G5 `compass fit host`'s gRPC terms (D179, D180) | Python | `compass/pricing/step/fit/` (a gRPC host module, `host.py`, a router queue module), `compass/tools/cli.py` | 1,400 / 800 | G4's P and D entries with every gRPC term, the record's `ATOM_GRPC_ROUTER_PREFIX_HASH` and P's `router_queue`, in #5333's store | G1, G2; G4 for its named result |
| G6 the simulated gRPC frontend (D176, D177, D181) | Python | `compass/engines/atom/run/` (a frontend module, installed by `frontend`; `_check_host`), `compass/core/loop.py`, `compass/engines/atom/drive/runfile.py`, `compass/engines/atom/HOOKS.md` | 830 / 1,270 | ATOM's servicer between a scripted router and engine LP: each request held, charged and stamped at its LP time, a cancel's abort at its turn; refused: a gRPC run lacking a term or setting another `ATOM_GRPC_ROUTER_PREFIX_HASH` than its entry, and a Generate call. Wired by G8 | none |
| G7 the router LP over gRPC (D178, D179) | Rust | `atom/mesh/src/compass_router.rs`; calls in `routers/grpc/pipeline.rs`, `routers/grpc/engine/atom/pair.rs`, `request.rs`, `session.rs`, `routers/render/chat_streaming.rs`, `generate_streaming.rs` | 850 / 680 | ingress, relay and decode outputs held and restamped against a scripted clock and ATOM instances, none or several events an output; a cancel to the HTTP port. Wired by G8 | none |
| G8 `deploy.sh run` over gRPC (D178) | shell | `scripts/compass/deploy.sh`, `scripts/compass/_lib.sh`, `compass/engines/atom/drive/run.py` | 75 / 140 | a simulated 1P1D gRPC deployment serves its client to the end; early handoff, a chunked transfer, a stream bypass and `COMPASS_ROUTER_QUEUE` refused | G3, G6, G7, stacked |
| #5469 arm A over gRPC (S1g) | runs | none | CPU-only `agp` leases | on D180's tree, its digest checked as G4's: `one_real.py` puts arm A seed 0's TTFT p50 and p90 inside brecAx2's 95% intervals | G4, G5, G8, #5482 |

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D161 | A run that sets one of Compass's assumption switches is a what-if; a run that changes a configuration, an input file stating another card, link or Store among them, is an ordinary prediction, gradeable against real runs of it. | 2026-12-21 (#5150) |
| D162 | One registry of the run file's what-if keys; `run.json`, `compass run`'s and `deploy.sh`'s, and the summary state `what_if`; `validate`, `validate.runs`, `one_real.py` and `compare_dashboard.py` refuse a run with any, naming each, through one check; reports title it a what-if; `host.skip` and `host_additive` join it. | 2026-12-21 (#5150) |
| D163 | Each assumption switch is a `compass run` flag with its run-file key, passed by `deploy.sh run`; no variable, no `compass advice` field and no new command takes one. | 2026-12-21 (#5150) |
| D164 | ATOM's settings are listed one row per family, linking the what-if skill's coverage.md; tasks only for what this topic adds and the scenarios need; a refused or unverified setting is listed with its issue. | 2026-12-21 (#5150) |
| D165 | `--host-skip SEG[,SEG...]` writes `skip` into every host entry, taking no side; refused with no host laws and for a segment outside `SEGMENTS`. | 2026-12-21 (#5150) |
| D166 | `--kv-blocks-factor F` or `prefill=F,decode=G` multiplies each engine's KV pool after ATOM's budget arithmetic; a side key is refused on one server. | 2026-12-21 (#5150) |
| D167 | `--device-time-factor prefill=F,decode=G`, either key alone too, the kind not named unscaled, each above 0, scales each forward's device seconds by side under P/D and by kind on one server through a wrapper `build_backend` composes, its terms `declared` and its least output step scaled, the decode lead's too; the fixed and per-token split is a later extension. | 2026-12-21 (#5150) |
| D168 | The KV link, the Store, acceptance, the router's CPU and the card stay stated inputs; a run on a copy of one is a configuration. | 2026-12-21 (#5150) |
| D169 | A bundle's replay takes the what-if flags and changes that keep its keys, refusing a change that moves one, its comparison leaving the registry's keys out; amends `19` D122. | 2026-12-21 (#5150) |
| D170 | Route 6 sends both kinds to one what-if skill, which gains the assumption switches and is renamed `compass-whatif`. | 2026-12-21 (#5150) |
| D171 | S1: DeepSeek-V4.1-Flash 2P1D at c512 over the HTTP router, LLM-Booster#945's simulatable arms as advice points through D110's `router` field, a `seeds` list, laws calibrated at the head on the owner's approval of the runs. | 2026-12-21 (#5150) |
| D172 | S2: L1 reads S1's arm A beside its real run's report-data, then three what-ifs find the bottleneck; DPA4 single instance as the fallback atom_profiling_skills#244 may ask for, its runs approved first. | 2026-12-21 (#5150) |
| D173 | What L1 needs from a simulated run: aiperf's records 1 s ahead of `prometheus.json`'s series, both axes stated in the client export; roles, arguments and logs from the run directory; its kind; each input it lacks named, never zero. | 2026-12-21 (#5150) |
| D176 | A simulated P/D server answers atomesh's gRPC Session: ATOM's servicer on the frontend's `CompassEventLoop`, its wire on thread `AtomGrpcServer`; each RequestSpec held to its stamp's turn, charged `grpc_intake`; `_preprocess` a service job, `grpc_prep`; each flush `grpc_stream`; a Generate call in the run refused; amends `01` D5.1. | 2026-12-23 (#5483) |
| D177 | A Session request's stamp rides each leg's `kv_transfer_params`, P's relay stamp its `kv_transfer_params_output`; D's outputs take seqs in Session order; cancels stay HTTP. | 2026-12-23 (#5483) |
| D178 | `--atom-grpc-session` makes a gRPC run: `grpc_url`s to the router, LP `router` at any instance count, its HTTP turns on the gRPC P/D path; refused without `grpc_url`, and with early handoff, a chunked transfer, a stream bypass or `COMPASS_ROUTER_QUEUE`. | 2026-12-23 (#5483) |
| D179 | On a gRPC run the router's queue, mode `replace`, prices rendering, encoding and decoding per body byte and event, a `router_queue` term of the prefill entry; P and D charge no tokenizer; amends D168's router row. | 2026-12-23 (#5483) |
| D180 | `grpc_intake`, `grpc_prep`, `grpc_stream`, `grpc_relay` and fitted hops, from a record's frontend and router stamps; #5469's record on AAC under arm A's `ATOM_GRPC_ROUTER_PREFIX_HASH=1`, which the entry names and a run must match; brecAx2 fits nothing. #5503 records and #5469 simulates at #5333's `atom_digest`, on the newest integration commit at it plus a port of each landed PR the spike consumes, `digest.py` printing it before any lease; a change a spike needs that moves the digest is a re-pin, the owner's. | 2026-12-23 (#5483); revised 2026-12-23 (#5499) |
| D181 | One bootstrap patch of `start_grpc_server` from `run.frontend`, no call in ATOM's Python, so `atom_digest` holds; atomesh takes the router's calls. | 2026-12-23 (#5483) |
| D184 | One read-only command, `compass.tools.report.bottleneck`, says what limits a finished simulated P/D run; neither a what-if switch nor part of `compass advice`; the operator-level reading stays S2's. | 2026-12-28 (#5768) |
| D185 | A bound rules a neighbour out and never recommends one; what follows a candidate is a simulation. | 2026-12-28 (#5768) |
