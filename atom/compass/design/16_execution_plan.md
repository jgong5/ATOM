# ATOM Compass — Design Topic 16: The Execution Plan

**Status:** reviewed and approved, 2026-09-20. Drafted by an AI assistant during a design
interview and reviewed by jgong5 across two review rounds on PR #3. No code has been
written against it yet; implementation follows the execution plan in `16`.

**Depends on:** all of `01`–`15`, `17` and `19`. This document turns those topics' decisions,
and the register of open items in [`12_open_items.md`](12_open_items.md), into work that
can be allocated. Neither is counted here. The register is owned by `12`, restated once on
`README.md`'s front page, and it moves as tasks land; a third copy in a document that does
not own it has been stale before, and "open items" and "registered items" are two different
numbers that a single figure here cannot distinguish.

**Revised 2026-09-30 by D95, and aligned with the e2e stage order
of [#627](https://github.com/jgong5/ATOM/issues/627).** Priorities changed: M1 is #627's
stages 1 and 1b, and M2 is v1, its stage 3. Phase 0 through Wave 3 stand, with
the rows D95 changes marked in place; Phase 0b is new; Waves 4–6 replace the rough
sketch that followed Wave 3.

**Revised 2026-10-13 by the owner's ruling on
[#851](https://github.com/jgong5/ATOM/issues/851#issuecomment-6140384791).** The
toolchain's steps half (`13` D80) is stage 2's, S2.7, built ahead of the ops half, which
stays W4.1's; the module layout names where each piece goes. Revised 2026-10-14 by the
owner's [ruling on #937](https://github.com/jgong5/ATOM/pull/937#issuecomment-6161726104):
S2.7 adds `measure memory`, and grading decides whether a run is gradeable.

**Revised 2026-10-14 by the naming record in
[#952](https://github.com/jgong5/ATOM/issues/952):** tasks and gates carry its names, the
step linear law, the step grid (`17`), the analytical laws, and the CPU and GPU gates.

**Revised 2026-10-17 by the owner's ruling on
[#1392](https://github.com/jgong5/ATOM/issues/1392):** Wave 5 is #627's stage 3c, the
analytical projection at step and op level, its tasks the issues #1392 tracks; the
projection's first check is the analytical bound on every measured step (D95).

**Revised 2026-10-18 by the owner's ruling on
[#1489](https://github.com/jgong5/ATOM/issues/1489):** *Stage 3d* is #627's empirical op
level on measured devices, its tasks the issues #1489 tracks; it carries W4.1's ops half
and the op-level parts of W4.4, W4.5 and W4.12, and its S3d.12 makes stage 3c's capture
concrete.

**Revised 2026-10-25 by the owner's ruling on
[#2138](https://github.com/jgong5/ATOM/issues/2138), and 2026-10-27 by its rulings there:**
*Stage 4* measures DeepSeek-V4.1-Flash on MI455 and grades it in two cells of its own, the
last step of v1; stage 3c's projection stays frozen as the before side of the method error
(D95).

**Revised 2026-11-12 by the owner's rulings on
[#3256](https://github.com/jgong5/ATOM/issues/3256) and
[#3257](https://github.com/jgong5/ATOM/issues/3257):** *Stage M3-Agentic* simulates ATOM's
MiniMax-M3 AgentX submission on MI355X and grades it point by point (D95.1).

**Revised 2026-11-13 by [#3355](https://github.com/jgong5/ATOM/issues/3355):** *After v1*
lists adoption (`19`) and the order its work runs in.

**Revised 2026-11-14 by the owner's ruling on
[#3423](https://github.com/jgong5/ATOM/issues/3423):** *Stage DSv41-DPEP* simulates the DP
points of ATOM's DeepSeek-V4.1-Flash AgentX submission on MI355X and grades them as
M3-Agentic does (D95.2).

**Revised 2026-11-30 by the owner's
[ruling on #3954](https://github.com/jgong5/ATOM/pull/3954#issuecomment-7276346424):**
*Stage M3-Agentic* is closed as not planned and *Stage DSv41-DPEP* paused, as their
rulings of 2026-11-24 made them (D95.1, D95.2).

**Revised 2026-11-28, 2026-11-30, 2026-12-02 and 2026-12-14 by the owner's decisions:** M3
is v1 plus one month. Its exit is DeepSeek-V4.1-Flash's on pit2's MI355X, its scale,
simulation speed and profiling. Adoption on MiniMax-M3.1-Flash's one-node 1P1D recipe,
[#4145](https://github.com/jgong5/ATOM/issues/4145)'s acceptance as amended, is outside
M3's exit, in the backlog
([Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7686359921)). Each
graded cell binds its own commit, and the CPU gate's scenario cases guard later commits;
the system tests that rerun each cell at the tip are built outside M3's exit
([Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7688814672), D95.3).

**Scope.** How the work is organised, allocated and gated; what happens first; and what
each stage must produce. It is **detailed through M2**, and through M3's exit (D95.3).
Work after v1 is listed, not planned — see *After v1*. Phase 0b's answers can still
reshape Waves 4–6, and the plan marks where rather than pretending the DAG is stable
across them.

---

## D95. Priority change: M1 is redefined, M2 is v1

### Context

The milestones of `README.md` ran from a fake-model M1 through Qwen3.8-27B on MI308X-class
hardware (M2–M4) to Kimi-K3 at TP8 with DP, PP and EP (M5–M7). Priorities changed: the
focus is now an **MoE model with wide expert parallelism and P/D disaggregation**, with
**full support on MI355X** and **roofline projection for MI455**. Calibration and pricing
move onto MI455 once MI455 hardware is available; *Stage 4* does so for
DeepSeek-V4.1-Flash on two 4-card MI455 nodes
([#2138](https://github.com/jgong5/ATOM/issues/2138)).

Owner rulings shape the milestones below: Compass work is ordered by the end-to-end
cc-traces stages of [#627](https://github.com/jgong5/ATOM/issues/627); the real side is
re-run on hardware this project books ([#503](https://github.com/jgong5/ATOM/issues/503));
a host that holds a GPU may run a GPU-free stage
([#472](https://github.com/jgong5/ATOM/issues/472)); stage 3 runs first on the nightly
DP-attention cells as written, with expert parallelism off
([#501](https://github.com/jgong5/ATOM/issues/501#issuecomment-6077912835)); and EP8 is
part of v1, added after that
([#646](https://github.com/jgong5/ATOM/issues/646#issuecomment-6078555307)).

### Decision

- **The model is DeepSeek-V4-Pro as ATOM ships it** — routed experts in FP4 (e2m1
  microscaling), the rest in FP8. ATOM already serves it 1P+1D through atomesh and
  Mooncake at TP8, with DP-attention, TBO and MTP, nightly on MI355X
  (`recipes/mesh/DeepSeek-V4.md`), and carries gfx1250 paths for it. No nightly cell
  enables expert parallelism. The nightly runs define the configurations to measure; they
  are not ground truth. The real side runs on the dedicated MI355X pair (P0b.3).
- **M2 runs in two steps, expert parallelism off and then EP8.** First the nightly cells
  as written: TP8, DP-attention where the cell sets it, expert parallelism off (#501).
  There is no MORI all-to-all; the DP group's exchange is the variable-size gather sized by
  the peers' token counts. Then, before v1 is done, DP-attention + EP8 within a node,
  with uniform routing declared and MORI absorbed by the step linear law (W4.10), graded
  the same way; its real side is this project's own run with
  `--enable-expert-parallel`, since no nightly cell passes it. A P/D deployment is one
  prefill node and one decode node. EP beyond one node is out of scope, not projected.
- **M1 is #627's stages 1 and 1b** (`README.md` owns its text): cc-traces end to end on a
  simulated run, at TP1 and then 1P+1D through atomesh, each ended by the finish. The run
  is GPU-free: no compute and no allocation on the device. The scheduling-parity test
  leaves M1 for M2. Its exit criterion is under *Wave 3*.
- **M2 is v1, #627's stage 3**: DeepSeek-V4-Pro 1P+1D on MI355X, in the nightly
  configurations and then at EP8, each step first with the same
  scheduling decisions as the real engine, then within the acceptance targets; the
  MI455 roofline projection, stage 3c's; and, last, **stage 4**: DeepSeek-V4.1-Flash
  measured on MI455 and graded in two cells, with the analytical bound checked on the
  same runs (*Stage 4*). **Stage 2 is its first gate**: Qwen3.8-27B TP1 on MI308X,
  paired real and simulated cc-traces graded by `08`. Its grading is under *Waves 4–6*.
- **The TTFT target is 15%, not 10%** (`README.md`). TTFT is the hardest serving metric
  to predict in every surveyed tool, and it carries prefill, queueing and P/D transfer at
  once. The other targets stand.
- **The analytical laws move onto the critical path.** `10` D68 authored analytical laws during the
  empirical campaign as a side wave; the MI455 projection makes them an M2 deliverable.
- **A projection is sound, not graded.** MI455 had no ground truth when stage 3c
  projected onto it, so the projection is held to these checks instead of an error bar
  (`08` D50.2, revised by #1392): on every measured step, at both granularities,
  analytical is at most measured; every MI455 input is sourced or marked assumed; and the
  same projection method, run MI308X → MI355X on Qwen3.8-27B (DeepSeek-V4-Pro's FP4
  experts do not run on gfx942), is reported against real MI355X runs to give the method
  an error estimate.
- **MI455 is measured and graded in stage 4** (#2138), on DeepSeek-V4.1-Flash rather
  than V4-Pro, because the stage has two 4-card MI455 nodes. Their cards are A0 samples:
  the real runs on them are graded by the step linear backend in two TP4 DSpark5 cells,
  A0's spec is probed there, and the bound is checked on A0's records at step and op
  level. The B0 performance machines keep MI355X's ratios, carried, until a B0 node is
  probed (#2141, #2438). The stage-3c projection stays frozen, and the same A0 records
  bounded at the frozen spec and at A0's probed spec give the method's error (*Stage 4*).
- **The other milestones are retired, not renumbered.** Each maps as follows, so an older
  citation still resolves:

| Old | Where its scope went |
|---|---|
| M1 | Redefined above as #627 stages 1 and 1b; its scheduling-parity test moves to M2, and PP2 leaves that test |
| M2 | M2's first gate, #627 stage 2: Qwen3.8-27B TP1 on MI308X, paired and graded by `08` |
| M3 | Not a milestone: Qwen3.8-27B is the development and CI model and the projection check of M2. The name is reused by D95.3 for the milestone after v1; this row's scope stays where it went |
| M3.5 | Into M2: MTP runs in the nightly configurations |
| M4 | Into M1 (the simulated 1P+1D run) and M2 (accuracy, on DeepSeek-V4-Pro and MI355X) |
| M5, M6 | Replaced by DeepSeek-V4-Pro |
| M7 | DP as DP-attention, then EP8, into M2; PP deferred |

### Consequences

- W3.2 (PP) is deferred. W3.3 (EP) moves to M2's EP8 step as W4.10. W3.5 is M1's 1P+1D
  slice, two containers on one node; W4.9 carries it to DeepSeek-V4-Pro's topology in M2.
  T84 is answered by this decision: EP2 means
  `-tp 2 --enable-dp-attention --enable-expert-parallel`, the form in which the all-to-all
  runs, and is the cheap leg of the EP8 step's parity test.
- The width-transfer question (T21) leaves the critical path: M2 is graded at the widths
  the nightly configurations run, not projected across width.
- Target dates live outside the design; the plan stays sized in lines of code, per
  *What this plan does not contain*.

---

## D95.1. The M3-Agentic stage: MiniMax-M3's AgentX submission on MI355X

Owner rulings of 2026-11-12, on [#3256](https://github.com/jgong5/ATOM/issues/3256) for
the stage and on [#3257](https://github.com/jgong5/ATOM/issues/3257) for its design. The
stage is named for the model; it is not the retired milestone M3 of D95.

**Closed as not planned** on 2026-11-24 by the
[ruling on #3256](https://github.com/jgong5/ATOM/issues/3256#issuecomment-7123712715),
with its open tasks; its pit2 move went with #3953. It may be set up again as new
issues. What follows is the stage as ruled, with no platform or freeze current.

- **Target.** Compass reproduces every point of ATOM's MiniMax-M3 AgentX submission to
  InferenceX on MI355X, entry `minimaxm3-fp4-mi355x-atom-agentic-mtp` as InferenceX run
  [37598205362](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/37598205362)
  ran it. #3256 holds its arms, their arguments and concurrencies, and InferenceX's values;
  this document does not copy them. The 8k/1k and disaggregated MiniMax-M3 entries are out
  of scope, and MiniMax-M3.1 until ATOM's InferenceX entry for it lands.
- **The real curve is this branch's ATOM** serving the submission's arguments on
  mi355-gpu-40, three spaced rounds per point (`08` D45). The submission's own image is
  not run again and InferenceX's published points are not drawn: Compass grades a
  simulated run against real runs of its own tree.
- **Platform and freeze, as ruled.** gpu-40 on the nightly 20261026 stack, not
  InferenceX's nightly 20261007, and the commit frozen at #3266's first registration;
  #3266 closed with the stage. A later ATOM change re-keys the laws
  ([#2350](https://github.com/jgong5/ATOM/issues/2350)), so a stage set up again
  registers its own.
- **What Compass adds for it:** EAGLE3 (`14` D87.1), ATOM's `lmcache_offload` connector
  (`03` D13.1), InferenceX's `agentx` client (`06` D35.1) and the overlap criterion that
  grades each point (`08` D45.1).
- **Memory readings per point.** `--max-num-seqs` is twice the concurrency, and a
  readings entry is keyed by the scheduler's bounds (`run/memory.py::key_fields`), so
  each point takes its own entry.
- **Laws per arm:** one step linear law each for TP4, TP4 with indexer CP and TP2. The
  TP4 law is fitted on records from its own arm's points; the TP2 law on records from the
  TP2 arm's and the TP2 LMCache arm's points, and the TP4 indexer-CP law on records from
  its own arm's and the TP4 indexer-CP LMCache arm's, so each pools records with the tier
  off and on. The LMCache arms reuse those two laws with the offload terms of `03` D13.1.
  A law's key holds the capture ladder (`run/step_grid.py::keyed`), which ATOM clips at
  `--max-num-seqs`; a law, its host laws and a step grid bundle serve each point whose
  ladder is a prefix of their own ([#3275 Ruling](https://github.com/jgong5/ATOM/issues/3275#issuecomment-6890757114)), so an arm's entry keyed at its
  top point serves its lower ones. `fit steps` and `fit host` pool the arm's records at
  every point into it; a bundle's plan and step measurements stay at one point. An indexer-CP arm's law
  waits on #3054's indexer-CP key, without which its runs would read a law fitted
  without indexer CP.

---

## D95.2. The DSv41-DPEP stage: DeepSeek-V4.1-Flash's DP points on MI355X

Owner ruling of 2026-11-14 on [#3423](https://github.com/jgong5/ATOM/issues/3423), for the
stage and its design ([#3424](https://github.com/jgong5/ATOM/issues/3424)). The stage is
named for the model and the parallelism of its arms.

**Paused** on 2026-11-24 by the
[ruling on #3423](https://github.com/jgong5/ATOM/issues/3423#issuecomment-7124665920),
since #3936 landed DP attention with EP on this branch. Its platform and freeze are set
when it resumes ([ruling on #3954](https://github.com/jgong5/ATOM/pull/3954#issuecomment-7276346424)).

- **Target.** Compass reproduces the DP points of ATOM's DeepSeek-V4.1-Flash AgentX
  submission to InferenceX on MI355X, entry `dsv41flash-fp4-mi355x-atom-agentic-dspark`
  as InferenceX run
  [43180092301](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43180092301)
  ran it: DTP2 (DP attention, MoE over TP) at concurrency 64, and DEP2 (DP attention
  with expert parallelism) at 128 and 256. #3423 holds their arguments and InferenceX's
  values; this document does not copy them. The entry's nine plain-TP points stay with
  [#3126](https://github.com/jgong5/ATOM/issues/3126).
- **The real curve is this branch's ATOM**, as D95.1 ruled for M3-Agentic. Its ATOM
  base is ROCm/ATOM `b7b5ec3f2`, the base of #3936's `9cec2a782`, the freeze candidate
  the stage paused at: the submission's `e5b74bc86` and 96 first-parent commits after
  it. The branch has moved on since: #4111 merged ROCm/ATOM `a62134f99` into it on
  2026-11-25. Every DP change the submission names is in the base, and so are later ones that
  change a DP point
  ([#3423](https://github.com/jgong5/ATOM/issues/3423#issuecomment-7121492015) lists
  them), so each registration states the gap
  [#3425](https://github.com/jgong5/ATOM/issues/3425) measures.
- **Platform and freeze are set when the stage resumes.**
- **What Compass adds for it:** a V4.1 engine's DP routing and prefill scheduling checked
  against a real record (`15` D90.1), MoE over TP and over EP2 keyed apart (`15` D92.1)
  and DSpark5 under DP attention (`14` D87.2). The client, the overlap criterion and the
  curves are M3-Agentic's (`06` D35.1, `08` D45.1).
- **Keys.** ATOM serves V4.1 at a KV block of 128 whatever `--block-size` says
  (`atom/config.py`, its `deepseek_v41_text` branch), so the submission's 16 changes no
  key. Every point keeps ATOM's default `--max-num-seqs`; c=64 and c=128 share a capture
  ladder and c=256 adds 256. One step linear law and one `host_laws` entry each for DTP2
  c=64 and for DEP2, keyed at c=256's ladder, which serves c=128 at its prefix
  ([#3275 Ruling](https://github.com/jgong5/ATOM/issues/3275#issuecomment-6890757114)), with memory readings per point. `fit host` compares the graph
  sets V4.1's host key records exactly, so DEP2's two points pool into one `host_laws`
  entry only where their decoder's graph keys agree.
- **Two backends**, the step linear law and the step grid, each graded by `08` D45.1, as
  #3256 rules for M3-Agentic: the submission's inputs reach 525k tokens at p95, past a
  law's hull.
- **Small case** at DTP2 c=16 and c=64. c=16 is not a submission point, but it keys as
  c=64 does, so one law serves both.

---

## D95.3. M3: v1 plus one month, its exit on DeepSeek-V4.1-Flash

The owner's decisions of 2026-11-28: M3's exit is defined on DeepSeek-V4.1-Flash, and
adoption stays on MiniMax-M3.1-Flash, met by #4145's acceptance on the integration branch
once `pit2/m31pd` lands there. Of 2026-11-30: the graded set is cells X, P and T below,
each point on three spaced real rounds, as are adoption's held-out points; X is graded
out of sample; `08` D45.1 is the bar; MI455 is a projection, reported and not graded; the
speed bar is Q1's; the 1P2D recipe stays out of M3. Of 2026-12-02
([Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7329786533),
[sequencing](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7333271243)): no
shared freeze; each graded cell binds its own commit and is not regraded after an
upgrade, decodes A and B binding theirs on the integration branch after `pit2/m31pd`
lands there. Of 2026-12-14
([Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7686359921),
[Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7688814672)): adoption,
item AD1, is outside M3's exit, with #4145, #4310 and #4314 open in the backlog, so M3
closes on the DeepSeek-V4.1-Flash items; ST1 holds only the CPU gate's scenario case of
each graded cell's configuration (#4370, after #4321), which guards later commits, and
the system tests `08` D50.4 designs, build tasks ST.1 to ST.5, are outside M3's exit. M3
is the milestone the `M3` label names, "v1 + one month, adoption and scale, focused on
MI455". It reuses the name of the M3 that D95 retired, which stays retired, and it is not
the M3-Agentic stage (D95.1).

### Context

- **v1 is done.** Stage 4's exit holds since 2026-11-23: cells A and B pass on MI455 at
  c = 1, 4, 16 and 64, and the bound holds on every recorded step
  ([#2138](https://github.com/jgong5/ATOM/issues/2138#issuecomment-7102558765)).
- **Nothing stated M3's exit.** 468 issues carried `M3` on 2026-11-28, 145 of them open,
  across the label families `adoption:`, `scale:` and `quality:`. The M3-Agentic stage
  closed on 2026-11-24 (#3256); the DSv41-DPEP stage left M3 for the backlog that day
  ([#3423](https://github.com/jgong5/ATOM/issues/3423#issuecomment-7124665920)).
- **Two acceptance sets for adoption disagreed:** `19`'s Summary items 1 to 12, item 11
  the MiniMax-M3 showcase (D117), and #4145's A1 to A6 on MiniMax-M3.1-Flash, whose
  template D116 called ungraded. The owner keeps #4145's, graded.
- **The V4.1-Flash work sat on several branches.** `dsv41/dev` landed at `2fdaae22c` by
  #3936 (`9cec2a782`); #4028 landed its two later fit commits on 2026-11-29. Its third,
  #3854's ATOM fix `19605a86f`, is not on the integration branch by SHA. `752/dev` landed
  whole on 2026-11-29 by [#4292](https://github.com/jgong5/ATOM/pull/4292) (`09121af34`).
  `pit2/m31pd` is 63 commits ahead and 122 behind on 2026-11-30. The 8P16D
  real-against-simulated run of 2026-11-24 ran on a local merge of ROCm/ATOM `5effb67d4`
  and `dsv41/dev`
  ([LLM-Booster #745](https://github.com/wuhuikx/LLM-Booster/issues/745#issuecomment-7140337948)).
  At `4926228ec` the integration branch held no law for the C1228 recipe's two sides
  and no MiniMax-M3.1 space file (`scripts/compass/laws/`, `scripts/compass/spaces/`).
- **A re-probe on `97e81c843`** (2026-11-29, ATOM digest `181ef317aaf4`; not on GitHub):
  #4292 fixed the decode side's `refuse_other_buckets` refusal, so cells X and P pass
  `compass run --check` and run end to end on re-keyed laws; `python -m
  atom.compass.validate` grades cell T, its TTFT p50 outside the real spread (+11.1% and
  +15.2% against a spread of 3.7%), the real record's JIT builds accepted.

### Decision

- **Model and recipe.** DeepSeek-V4.1-Flash as ROCm/ATOM `5effb67d4`'s
  `recipes/DeepSeek-V4.1-6P16D-C1228-Share-Cache.md` serves it: fp8 KV and index cache;
  each prefill `-tp 2 --enable-dp-attention --enable-expert-parallel` over MoRI, routed
  by `share_cache`; each decode `-tp 4 --enable-dp-attention`, no expert parallelism,
  `--max-num-seqs 128`; DSpark with five drafts at a forced acceptance length of 3.51;
  Mooncake P/D with a Mooncake Store of 1.2818 GiB a client lane; atomesh
  `cache_aware --dp-aware`; the `agentx` workload (`06` D35.1) over the recipe's 900 s
  window ([#3720](https://github.com/jgong5/ATOM/issues/3720), comment 7033768849;
  [#3807](https://github.com/jgong5/ATOM/issues/3807#issuecomment-7033779371)). The
  recipe's encoding ingress is not modelled, and a run's report says so (#3809).
- **Platform.** pit2's MI355X nodes (pit2-p03-gXX) through the team's GPU pool, a
  lease per test, three RDMA-linked nodes for the 8P16D cell. Each registration states
  the image and the nodes.
- **Bound commits.** Each graded cell binds a commit of `feature/atomcompass_new` once
  its own code has landed there, registers it before its first real run (`08` D50), and
  is graded there; it is not regraded after a later upgrade, so no cell waits for
  another's code. X, P and T each bind their own. Decodes A and B bind one together,
  after PerryZhang01 has landed `pit2/m31pd` on the integration branch as a merge. Each
  registration names the commit, its ATOM digest, the image, the nodes, every switch and
  the CPU gate there. Every graded law is fitted at its cell's ATOM digest, or
  re-validated there by #2311's short re-validation if it exists by then (`19` D112); a
  law fitted elsewhere, #4256's among them, serves a grade only where its digest matches.
  A law re-keyed without either serves a check, never a grade. A result on a dev or local
  branch shows a cell can be graded; it is not exit evidence. The real side is the bound
  commit's ATOM, as D95.1 rules for M3-Agentic, so a real run taken at another tree's
  ATOM is run again. Later commits are guarded, not regraded: the CPU gate runs a
  scenario case of each graded cell's configuration on every landing (ST1,
  [#4370](https://github.com/jgong5/ATOM/issues/4370), after #4321). The system tests that
  rerun each graded cell at the integration tip (`08` D50.4,
  [#4369](https://github.com/jgong5/ATOM/issues/4369)) join that guard once built,
  outside M3's exit (owner, 2026-12-14,
  [Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7688814672)).
- **Cells**, the M3 set of `08` D50 and adoption's set, decodes A and B, which is outside
  M3's exit since the owner's decision of 2026-12-14
  ([Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7686359921)) and is
  graded by #4145 in the backlog. N is three spaced real rounds a point (`08` D45), for X,
  P and T and for decodes A and B at #4145's held-out points.
  `one_real.py`'s 95% interval, resampled from 60 s send blocks inside one run
  (`3e77ba2d2`), shows within-run spread, not run-to-run, so it is reported beside each
  point as a diagnostic, never as the bar:

| Cell | Bound commit | Deployment | GPUs | Concurrency | Laws fitted on | Real side |
|---|---|---|---|---|---|---|
| X | its own | 8P16D C1228: four prefill and four decode instances at the recipe's flags, the Store at 1574 GiB, no encoding ingress | 24, three nodes | 1228 | one 1P1D record at c = 307, one instance's share of the load: out of sample | N rounds |
| P | its own | 1P1D on one node: one prefill on two GPUs and one decode on four, the Store at c × 1.2818 GiB | 6 | 1, 8, 32, 64, 128, 256, each over the recipe's 900 s | calibration records, none a graded run | N rounds a point |
| T | its own | Aggregated TP and EP: `-tp 4 --enable-expert-parallel`, data parallel 1, fp8 KV, DSpark | 4 | 64 | a calibration record of this configuration | N rounds |
| A, B, outside M3's exit | one, after `pit2/m31pd` lands | MiniMax-M3.1-Flash's one-node 1P1D at ROCm/ATOM `0368ec741`, decode A TP4 with indexer CP, decode B DEP4 (`19` D116) | 8 | #4145's search; held out at 16, 32, 64, 140, and at advice's pick if it lies elsewhere | `compass advice`'s own calibration | N rounds a held-out point |

- **What X and P need before they bind**, from the re-probe: recalibration with
  `fit_src`; `75d98a6d5`'s opt-in `COMPASS_IDLE_DP_GROUP_PERIOD_S`, measured per cell
  (X's idle device time 53.8 ms against #3720 cell B's 4.5 ms), and
  `COMPASS_DP_DUMMY_NO_DRAFT=1` (P at c = 32: refused share 20.8% without it, 0.3% with
  it); a host refit with `COMPASS_FIT_DUMMY_LOOP=1` for `dummy.E` and `E_out`; real
  records that carry an earlier client run, the rail warmup, which grading takes once
  #4306 lands, and steps of requests no export names, as the P-to-D smoke the recording
  keeps, which grading passes when they end before the graded run's warmup once #4325
  does, so a record whose rail warmup has no export, as r8's, grades the same steps as
  with one; and, for X,
  #4258's router fix (#4261, `236c98168`), landed by #4301 as `250fdaa3e`. Pricing a KV
  write's fan-in on its decode rank's NIC (#4307) moves X's simulated write by about 9.5
  ms at p50 and 26 ms at p90, under 1% of its TTFT p90, so X did not wait for that code,
  which #4447 and #4449 landed.
  Each per-cell value is measured from that cell's calibration records only, and its
  registration states every switch it runs with; making them defaults comes after M3.

- **Exit criteria.** Each item names its check and its bar. A point passes `08` D45.1
  when every metric does: throughput per GPU, p90 interactivity and median TPOT within
  5% of the real rounds' mean or inside their min-to-max band, p90 TTFT within 10%, the
  GPU prefix hit rate within 2 points. For a P/D point the hit rate is the prefill
  side's (#4168), and the Store's hit rate is reported, not gated, until a counter names
  it (#3808). Beside each point, not gated: `08` D44's and D47's figures per side, and
  its extrapolated and refused shares (`08` D49, D50.1).

| # | Item | Check | Bar |
|---|---|---|---|
| **Scale** | | | |
| S1 | Cell X graded, the recipe as a several-instance deployment | N real rounds by `deploy.sh record`; one simulated run by `deploy.sh run` at the 1P1D c = 307 laws; `python -m atom.compass.validate --curves` over the cell | `08` D45.1 at the point; the in-sample run, fitted on a graded round, reported beside it |
| S2 | Cell P graded, one prefill and one decode on one node | as S1, a cell per concurrency | `08` D45.1 at every point |
| S3 | Cell T graded, tensor and expert parallelism with no DP attention | N real rounds by `compass record` under `client.sh`'s `agentx` client, after a JIT sweep; one simulated run by `compass run`; `--curves` over the cell | `08` D45.1 at the point, on rounds that compiled nothing while serving (`08` D52) |
| **Profiling** | | | |
| PF1 | Each graded run, real and simulated, writes its per-request split (`19` D114), `report.html`, and, simulated, `prometheus.html` (`19` D115) | the three files in each run directory of S1 to S3 | the split's segments sum to each request's end-to-end latency within the clock's resolution; a request the split cannot join names why |
| PF2 | Where cell X's time goes, real against simulated | the split's queue, prefill, KV transfer and decode segments at p50 and p90 for X's real rounds and its simulated run, on the page of PF3 | reported, not gated, decode's KV receive wait included; each segment off by more than its real spread is filed with its cause or stated as the cell's residual |
| PF3 | One page holds every graded cell, each with its bound commit and ATOM digest | `scripts/compass/compare_dashboard.py --scan` over S1 to S3's cells | every graded cell shown, none under "Not shown" |
| **Adoption, outside M3's exit** | | | |
| AD1 | Outside M3's exit, #4145 open in the backlog (owner, 2026-12-14, [Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7686359921)): #4145's A1 to A6 met at the commit decodes A and B bind, with laws keyed to its digest | #4145's checks A1 to A6 at that commit, every law fitted there, re-validated by #2311, or #4256's where its digest matches; started only after `pit2/m31pd` lands on the integration branch | each held-out point by `08` D45.1 on three spaced real rounds, `one_real.py`'s interval beside it as a diagnostic; A5 gates on both: no point refused for `http_intake` (`COMPASS_INTAKE_HULL_EXTRAP`, `5a8e62333`, prices such a body as extrapolated, its share reported), and advice's recommended point is the real best by throughput per GPU among the graded points, or its gap to the real best lies inside the three rounds' band; real rounds also run at advice's recommended concurrency when it is not 16, 32, 64 or 140 |
| **Quality** | | | |
| Q1 | Simulation speed, on X, P and T | each graded cell's simulated whole client run, warmup and profiling window as LLM-Booster #596 measures it, timed on a node running nothing else, its CPUs stated, in exact mode; a run timed at a commit other than its cell's bound one states that its client records equal that commit's simulated run | at most 1.2 times the wall time of the real client run; bounded slack reported, not counted, unless @jgong5 rules otherwise on LLM-Booster #596; #4148's profiling window at 1x stays the goal after M3 |
| Q2 | Reproducibility, at each cell's bound commit | two simulated runs of X, and of one point of P, each at its cell's bound commit with no send-order seed | identical step tables and client records (`01` D3.4); three seeded runs' spread reported (#3742) |
| Q3 | Each bound commit passes its gates | `scripts/compass/gate_cpu.sh` at each bound commit | green (`08` D43.1), or each red an issue the owner admits to a known-failures list before that commit is registered |
| **MI455** | | | |
| MI1 | What MI455 says about cells X and P | a projection, reported, not graded: see *MI455* below | `08` D50.2's items 1 and 2 |
| **Landing and hand-off** | | | |
| L1 | Each bound commit holds its graded runs' code | `git merge-base --is-ancestor` of each landed head under its cell's bound commit, and of each bound commit under the integration tip when M3 closes; each registration names its commit and ATOM digest | X and P: the rail warmup's grading and recording (#4306, #4325); X: the router fix (#4301); no graded run on another tree |
| U1 | Each ATOM defect the graded cells meet is handed off | the `atom-issue` list on [#2848](https://github.com/jgong5/ATOM/issues/2848) | each one filed with its upstream state, not merged upstream, and its residual stated in the cell's named result (principle 9) |
| **Guarding later commits** | | | |
| ST1 | The CPU gate guards each graded cell's configuration on every landing | a scenario case of each graded cell's configuration in `scripts/compass/gate_cpu.sh`, with no driver (#4370, after #4321); the system tests that rerun each graded cell at the integration tip, built by PerryZhang01 as `08` D50.4 designs them (#4369), are outside M3's exit (owner, 2026-12-14, [Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7688814672)) | each graded cell's case named and passing in the CPU gate, as #4370's exit criteria state |

- **MI455.** "Focused on MI455" cannot mean measured MI455 cells for this exit: MI455
  hardware is the constraint. The team's pool holds MI355X only; stage 4's two A0 sample
  nodes have four cards each, shared with their other users, and V4.1-Flash TP4 serves
  there hang 25 to 51 minutes into profiling
  ([#2922](https://github.com/jgong5/ATOM/issues/2922)); no B0 node has been probed
  ([#2438](https://github.com/jgong5/ATOM/issues/2438)). Cell X needs 24 GPUs across
  three RDMA-linked nodes, and no issue records V4.1-Flash served P/D on MI455 (#2347).
  The team's tracker accepts v1 on MI355X and leaves MI455 out of this period
  ([LLM-Booster #592](https://github.com/wuhuikx/LLM-Booster/issues/592), 2026-11-25).
  MI1 is therefore a projection, reported and not graded, as the owner ruled on
  2026-11-30: cells X and P priced on `mi455-b0.json` by the step roofline (`10` D69),
  every assumed input listed, held to `08` D50.2's items 1 and 2. Item 1 already holds
  on stage 4's A0 records (#2151). The projection waits on the step roofline pricing a
  P/D deployment end to end ([#2665](https://github.com/jgong5/ATOM/issues/2665), held
  by #2713's ruling) and on A0's readings in a store
  ([#3943](https://github.com/jgong5/ATOM/issues/3943)).

  **Revised 2026-12-17 by [`21`](21_mi455x_b0_simulation.md) D140, D150
  ([#5002](https://github.com/jgong5/ATOM/issues/5002)).** Item 2 of LLM-Booster #953
  grades two B0 points, S8 c2560 and S7 c64, and reports its other cells. Each of those
  cells binds to its lane tree at its model's calibration snapshot: one image, one ATOM
  sha and one aiter sha. Its graded real rounds run that same snapshot, and its laws key
  to that snapshot's ATOM digest. A later code change opens a new round only when the
  owner asks for one. MI1 above stays as stated for cells X and P.
- **Not in the graded set**, reported where they exist: single-node DP attention with EP
  (#3720's cell A, `752/dev`'s DEPA2), the DSv41-DPEP stage's points (D95.2, in the
  backlog), the other models of #4012, MiniMax-M3.1's 1P2D recipe, and MiniMax-M3's
  showcase (`19` D117), which leaves M3.

**Reason.** One model carries scale, speed and profiling, so every graded number of it
comes from one recipe, one platform and one tree; the C1228 recipe is the deployment the
team searches (#3720, #3809), and its 1P1D record already predicts its 8P16D run about as
well as the run's own records do (LLM-Booster #745). Adoption stays where `compass
advice` already answers (#4145), held to the same three rounds and the same bar, in the
backlog: M3 closes on DeepSeek-V4.1-Flash. A bound commit keeps a law's version the
commit it was fitted at (`19` D117); binding per cell keeps each cell's grading off every
other cell's code, and the scenario cases catch, on every landing and at CPU cost, a
later commit that breaks a graded configuration.
**Basis.** The owner's decisions of 2026-11-28, 2026-11-30, 2026-12-02 and 2026-12-14;
`08` D44, D45, D45.1, D47, D50, D50.2, D50.4; `19` D112, D114, D115; #4145; #4148;
LLM-Booster #745 and #592.

**Rejected.** The 8P16D cell graded in sample: a law fitted on the run it grades shows
the simulator, not the prediction a user acts on. One shared freeze: every cell would
wait for the slowest one's code, V4.1's for `pit2/m31pd`'s landing, and laws and real
rounds taken before it, about 32 node-hours, would be redone at the new digest. Two
frozen commits, V4.1's and adoption's, as this entry first stated: every V4.1 cell waits
for X's fixes, and adoption's waited on `pit2/m31pd`'s landing and then about 31
node-hours (#4314). Regrading a cell after an upgrade: the scenario cases guard later
commits instead, and the system tests once built. Decodes A and B bound on `pit2/m31pd`
itself: the owner ruled on 2026-12-02 that they bind on the integration branch after it
lands. Measured MI455 cells in the exit: no MI455 hardware can hold X or P.
`one_real.py`'s interval as adoption's bar: it shows within-run spread only. MiniMax-M3's
showcase as adoption's acceptance: the owner keeps #4145's. AD1 in M3's exit: #4256
graded #4145's search on `pit2/m31pd`, eight held-out points on one real run each within
2.3% of throughput per GPU and 3.8% of TPOT, and regrading it at a bound commit needs a
fresh calibration, the tip's ATOM digest keeping none of #4256's laws, and about 20
node-hours. The system tests' first run in M3's exit: none of ST.1 to ST.5 is cut, and
their runner, three jobs, a recalibration and a real round per point on GPU at the tip
(cell X alone takes 12 GPUs) would make them M3's last item.

---

## The module layout, which is also the task boundary

Tasks are cut so each touches one module plus its tests.

```
atom/compass/
  clock/      CA core, grant rule, channel table and path distances, LP registry, both transports
  detect/     straggler check, stall diagnostic (the CI clock-source lint lives in tests/compass/)
  runner/     CompassModelRunner - the seam, RPC surface, forward semantics
  backends/   CostBackend interface, StepCost, provenance and method; the step-level and op-level backends
  memory/     device-reading substitution, per-term model
  ir/         Cost IR (Seq/Repeat/Par), nested-Repeat detector, opaque leaves
  capture/    FakeTensorMode capture, one concrete graph per shape, leaf contracts
  spec/       machine-spec schema, the reader, layer composition, the cross-rank spread check
  artifacts/  store, keys, digests, invalidation matrix
  drive/      serving ATOM for record, trace steps and run; measure memory; run.json; the GPU checks
  bench/      the step bench: replay by rule, the window, measure; the op bench
  fit/        samples for fit and publishing; each backend owns its fit
  validate/   grading: whether a client run is gradeable, the separable results
  metrics/    not built: the series is run/metrics.py, its report in report/ (11 D74)
  kv/         simulated KV connector
  cli.py      the `compass` console script, registered in pyproject.toml (13 D80); it parses and dispatches only
tests/compass/          mirrors the above
<out-of-tree package>   the aiperf adapter (never inside ATOM)
```

Edits to ATOM outside `atom/compass/` are deliberately few and are enumerated per task —
clock-read substitutions, the channel wrappers and idle points of `01` D4, the config flags of `13` D80, and
the two ATOM-owned additions (`--preprocess-pool-width`, `--spec-decode-acceptance-rates`).

---

## Phase 0 — de-risking, everything parallel

Nothing here depends on anything else. All seven can be claimed at once, subject to the
five-slot cap.

| ID | Task | Module | Effort | Hardware |
|---|---|---|---|---|
| **P0.1** | Environment: worktree layout, container mounts covering the worktree parent, `PYTHONPATH` wrapper with verification, GPU pre-flight script | tooling | ~150 LOC | — |
| **P0.2** | Baselines: record ATOM suite and ruff pass/fail state | — | ~0 | — |
| **P0.3** | **T10** — can `AgenticReplayStrategy` be subclassed rather than vendored? | spike | ~50 LOC | laptop |
| **P0.4** | **T5** — trace the 27B under `FakeTensorMode` at TP1 **and TP2**; diff the captured structures | spike → `capture/` | ~200 LOC | clean node |
| **P0.5** | **T64** — does ATOM microbatch PP? | reading + 1 run | ~0 | clean node |
| **P0.6** | **T65** — EP group membership per supported configuration | reading | ~0 | — |
| **P0.7** | **T52** — root-cause the `DeviceContext` `__torch_function__` guard 8-rank hang. **Only if P0.4 hits it.** | spike | — | quiet node |

**Why these seven.** Each can invalidate work that would otherwise be built on top of it.
P0.3 swung an estimate by ~2,000 lines for one hour's work; it has since run and the swing
did not happen. P0.4 decides whether the op-level backend has an IR at all, and **it is the task most
likely to reshape Waves 2–4** — if tracing does not work at TP>1, `capture/` and `ir/`
change shape. The plan marks that edge rather than pretending the DAG is stable across it.

**P0.7 is conditional.** `15` and `04` both argue a fake-tensor trace should be GPU-free
and collective-free, so the known hang should not be reachable from P0.4. If P0.4 confirms
that, T52 drops to ordinary priority and gates nothing on the critical path.

**Each of P0.3–P0.7 ends in an escalation, not a decision.** The result plus its options
and their costs go to the project owner; the scope call is theirs (see Escalation points below).

---

## Phase 0b — de-risking for D95, everything parallel

D95 brings in unknowns of the kind Phase 0 exists for: each can invalidate work built on
top of it, and each is cheap to settle first. Same rules as Phase 0 — nothing here depends
on anything else, and each ends in an escalation, not a decision.

| ID | Task | Module | Effort | Hardware |
|---|---|---|---|---|
| **P0b.1** | Trace DeepSeek-V4-Pro under `FakeTensorMode` with `--load_dummy empty` at the nightly shape (TP8 with DP-attention, MTP on), with expert parallelism off as the nightly runs it and at EP8. Name every operator with no fake or meta implementation — the FP4 MoE, the CSA indexer, mHC, MORI dispatch/combine at EP8, the MTP draft path are the expected ones — and whether each needs a shape rule only or more. **Answered on #501** | spike → `capture/` | ~200 LOC | CPU container; a clean node only if model construction reaches the driver |
| **P0b.2** | DP-attention in the fake-model run, expert parallelism off and at EP8: which per-step exchanges the DP group makes (metadata sync, dummy batches for idle ranks, the variable-size gather of the peers' tokens with EP off, the MORI all-to-all at EP8), and whether each is already a classified site in `tests/compass/sync_sites.json` | reading + one CPU run | ~50 LOC | — |
| **P0b.3** | What the real side needs recorded: per-request timings and the exact launch configuration. The nightly P/D runs of `recipes/mesh/DeepSeek-V4.md` define the configurations, not ground truth: the owner ruled on #503 that the paired runs are re-run on the dedicated MI355X pair. What is left is reading what a run records from the upstream workflow (`.github/workflows/atomesh-benchmark.yaml`) and its bench scripts, so W4.3 records the same | reading | ~0 | — |
| **P0b.4** | The MI455 inputs: which fields of the `05` machine spec the analytical laws need for DeepSeek-V4-Pro's operator families (matrix-core rate per precision including FP4 and FP8, HBM and LDS bandwidth, the in-node fabric), and for each one a source or an "assumed" mark | reading + owner input | ~0 | — |

**P0b.1 is the one most likely to reshape Waves 4–6**, for the reason P0.4 was: if the
trace fails, `capture/` and the whole pricing path change shape. **P0b.4 needs the
owner** for its second half, pre-release MI455 numbers, because it is an organisational
question, not an engineering one.

---

## The measured test and lint baselines

P0.2's result, and the reason the agents' original test gate cannot be run as written.
That gate, `08` D43.1 and ATOM's own `CLAUDE.md` all assert the same thing — that the
187-file suite under `tests/` runs GPU-free and green — and P0.2 measured both halves
false. What is GPU-free is the **CPU gate**, run per landing batch; the rest is the GPU gate, a superset,
run on a batch that touches a trigger and daily by hand, as a delta. Re-derived on 2026-09-20 after review: the first derivation iterated
*whole-suite collection* to a fixed point, which measures a property of the collection
order, not of the files.

**Derivation — one `pytest <file>` per fresh process,** over all 157 non-plugin files under
`tests/`, in container `xiaobizh_n18_cpu` on hjbog-srdc-18, against a `git archive` snapshot
of `b963c9411` with `PYTHONPATH` asserted to resolve `atom` under that root (Python 3.12.3,
pytest 9.0.3):

| run alone, the file… | files |
|---|---|
| fails collection — `RuntimeError: Get GPU arch from rocminfo failed` | **30** |
| collects, fails 2 tests `RuntimeError: hipHostMalloc failed: 100`, then **never exits** (killed at 600 s) | 1 — `test_lmcache_offload_disk_integration.py` |
| collects **zero** tests (module-level skip) | 20 |
| runs at least one test | 106 |

One cause for all 30 — but only per file. Collected as a whole suite the same tree gives 37
errors, 7 under `tests/plugin/` and 30 elsewhere, and those 30 wear four faces: 25
`rocminfo`, one `KeyError: 'aiter'` (`test_dcp_topk.py`), one `AttributeError` on
`atom.model_ops.attentions.gdn_attn` (`test_kda_checkpoint_slot_copy.py`), and three with no
exception recorded. Alone, all five resolve: the two "import defects" are `rocminfo` reached
through a half-initialised `aiter` left by an earlier file, not defects in ATOM's mocks; and
`test_dp_metadata`, `test_dp_sync_layout`, `test_forward_mode` are **CPU-green** — 31 passed
in 0.18 s — and were excluded on that non-evidence. The sentence that `08` and this document
both carried, "32 files reach the driver, 28 of them at collection time via `rocminfo`",
joined two real numbers wrongly: the 28 counts `rocminfo` across the *whole* suite,
`tests/plugin/` included (25 + 3), and was attached to a non-plugin set of 32.

- **The CPU gate, re-measured by P0.1 and superseding the counts above.**
  `tests/` minus `tests/plugin/` (30 files) minus the 29 driver-dependent files in
  `scripts/compass/cpu_gate_exclude.txt`, driven by `scripts/compass/gate_cpu.sh`:
  **130 of the 189 test files at `105ca4197`, 4030 passed, 0 failed, 149 skipped, 3 xfailed,
  rc=0** in `xiaobizh_n18_cpu` on hjbog-srdc-18. `105ca4197` is P0.1's head and landed as
  `4c16792d9`, the same tree. Six runs at two of that branch's commits before its restack, `d737f15e7` and
  `7ff80cc4b`, gave the same counts, and the clock read **25.6-30.8 s of pytest inside
  31.6-36.9 s of wall (`time` real)**, which is a measured spread rather than a bound: it tracks
  what else is on the node. Run against a `git archive` snapshot of the tree, with
  `PYTHONPATH` asserted to resolve `atom` under that root and pytest's own exit status
  captured before any pipe. The 4030 at `105ca4197` is **3956 ATOM tests + 74 `tests/compass/` tests**,
  stated as its parts because a single total cannot show which half moved (principle 7). The
  3956 is P0.1's control, `042aad97d` with P0.1's `scripts/compass/` copied in and, like the
  P0.2 readings above, no `tests/compass/`; `105ca4197` adds `tests/compass/test_cpu_gate_exclude.py`
  and `tests/compass/test_gate_gpu_surplus.py`, so the file count moves 128 → 130. **4005** was the same gate at
  `3afcb4880`, with `tests/compass` at 49 tests. The 49 → 74
  growth is two steps: `tests/compass/test_cpu_gate_exclude.py` parametrises one case per
  entry of `gpu_gate_triggers.txt`, and correcting that file's derivation took it from 13
  entries to 30 (+17); `tests/compass/test_gate_gpu_surplus.py`, added here, is the other 8.
- **Green is the bar, but green is not "exercised".** Of the 130 files handed at `105ca4197`, **22 collect
  no test at all**: 16 declare a device dependency, 3 need PyAV, 2 are dead since ATOM #690
  split `kv_transfer_engine` into `moriio` (`test_kv_connector_scheduler.py`,
  `test_transfer_engine.py`), and `test_prefix_cache_accuracy.py` has **no test function at
  all** — it is an `argparse` script that drives a live server on `localhost:8000`. That
  decomposition was measured per file by P0.2 at `b963c9411`, where the same 22 sat inside a
  128-file gate whose 149 skips were 68 distinct reasons: 66 skipped tests name a device, 83
  do not. Both carry to `105ca4197`: its `tests/` and code differ from `b963c9411`'s only by
  the two `tests/compass/` files above, which collect tests and skip none.
- **The GPU superset, re-measured by P0.1.** `tests/ --ignore=tests/plugin` in the
  GPU container, driven by `scripts/compass/gate_gpu.sh`, judged as a **delta**, never as
  "green". The baseline is **4779 passed / 5 failed**, 0 errors, 105 skipped, 3 xfailed,
  72.6 s, measured 2026-09-20 at `fe9ea043c` on node 18 in `xiaobizh_n18` with
  `HIP_VISIBLE_DEVICES=1` — torch **2.10.0+rocm7.2.4.git3d3aa833**, `torch.version.hip`
  **7.2.53211**, ROCm **7.2.4**, AITER **v0.1.21.dev0-49-gf4e7c7509** — over two runs with
  byte-identical failing sets. It supersedes P0.2's **4730 / 5** at `83daf636d`, whose torch,
  AITER and ROCm versions were unrecorded and which therefore could not be reproduced as
  recorded; **T77**, which tracked that gap, is closed by this measurement. The five are
  pre-existing and unrelated to Compass, and they are **four ULP comparisons plus one bitwise
  check**, not "five bf16 ULP failures": four `allclose` cases in
  `tests/test_fused_compress_ragged.py` off by one bf16 ULP
  (`max|diff| = 0.001953125`, exactly 2⁻⁹, against `atol=rtol=1e-3`), plus
  `tests/test_dcp_merge_ops.py::test_row_view_matches_output_slicing_bitwise`, a
  `torch.equal` with **no tolerance at all** — a tolerance bump would not move it. All five
  node-ids are on file verbatim in `scripts/compass/gpu_gate_baselines/gfx950/gpu_gate_known_failures.txt` and compared
  by name, so "5 failed" is checked against "the *same* 5 failed". A review record that
  claims "green" instead of citing the delta has not read the baseline. The pass count moves
  by construction — the superset includes `tests/compass/`, so every test this phase adds
  raises it above 4779, and `gate_gpu.sh` therefore expects
  `4779 + (this tree's tests/compass count - 49)` and refuses a bare "no worse than".

**The exclusion list lives in the tree.** P0.2 derived it here, in prose, because
`scripts/compass/` did not yet exist on this branch and a gate may not name a file its own
tree does not contain. P0.1 mechanises it: `scripts/compass/cpu_gate_exclude.txt`, with
`gate_cpu.sh` to run it and `regen_cpu_gate_exclude.sh` to rewrite the generated half. From
this commit that file is the source of truth and is regenerated rather than edited, and the
prose derivation above is superseded. Its 29 entries are **28 GENERATED + 1 MANUAL**: the
generator iterates batch collection to a fixed point and produces 28, and the single manual
entry — `test_lmcache_offload_disk_integration.py`, which collects cleanly and then fails on
`hipHostMalloc failed: 100` — carries the observed failure text above it, which is the only
evidence such an entry can have. Both reviewers found that the earlier 32-entry list could
not be reproduced by its own generator: four entries had been hand-added to a file whose
header read "never hand-edit", and three of those four — `test_dp_metadata.py`,
`test_dp_sync_layout.py` and `test_forward_mode.py` — collect *and pass* in a driverless
container. Prose saying the list is 32, or that those three need the driver, is stale.

The list is regenerated under the *batch* the CPU gate runs, because that is the configuration
whose green is claimed — and the per-file census above is a separate question, not a
replacement for it. Both are needed: `test_postprocess_width.py` and
`test_v4_checkpoint_slot_copy.py` sit inside the CPU gate, module-skip in the batch
("model_runner imports aiter at module load", "the V4 builder's module imports aiter at
load"), and fail collection with `rocminfo` when run alone; the three CPU-green files above
go the other way. That pair is also the whole difference between the two counts of silent
files — 20 per file, 22 in the CPU gate. Recording only the batch is how three CPU-green files
stayed excluded and how one attributed cause replaced four.

**The CPU gate's blind spot is a file, not a sentence.** P0.2 stated it as prose naming four
areas — EPLB, DP metadata, cudagraph bounds, block tables — which nothing read, and which
named two files (`test_dp_metadata`, `test_dp_sync_layout`) the CPU gate does in fact cover.
It is now `scripts/compass/gpu_gate_triggers.txt` (**30 paths** at `236abfd9a`),
generated by `regen_gpu_gate_triggers.sh` and never hand-edited — the counts in its own
header included (at `fada7424e`: 189 test files, 130 CPU gate, 108 of them collecting, 47 candidates, 99
covered). The rule it applies: an `atom` module named by an excluded test is a blind spot
**unless a CPU-gate test that actually runs names it too**. A module both gates import is
covered when the CPU gate runs, so triggering on it would make the gate cry wolf. A trailing
`/` matches a subtree. `gate_cpu.sh` matches the diff against that file and **exits 98 unless
`COMPASS_GPU_GATE_DONE` names this tree's own HEAD, or a tree whose diff from this one touches
no trigger**, read from git or from a snapshot's `.compass-gpu-carry` stamp (the
[ruling on #3590](https://github.com/jgong5/ATOM/issues/3590#issuecomment-6910498913)); where
it can compute neither a diff nor a supplied file list — a `git archive` snapshot with no
`.git` — it refuses rather than reporting "not required", per principle 6.

The rule has three parts. One was forced by a counter-example measured in this tree, one is
what kept the headline example at `236abfd9a`, and one changed no path there:

- *Imports are read at any indentation on the excluded side.* At `fada7424e` 190
  of the tree's `import atom.*` lines were indented — inside a function, a `try`, or a
  `skipif(not torch.cuda.is_available())` guard. An earlier draft anchored the match at
  column 0 on both sides and silently dropped `atom/model_ops/topK.py`, whose only
  excluded-side reference is `test_moe_dp_token_capacity.py::test_dpa_capacity_fits_gathered_topk_metadata`, indented under exactly such
  a guard.
- *Coverage is credited only for a module-level import.* An indented import in a CPU-gate
  file is not proof that the CPU gate executes it, and crediting it would let a never-taken
  branch suppress a trigger. At `236abfd9a` **this was the part that kept
  `atom/model_engine/model_runner.py`** — the module Compass's runner seam replaces.
  `tests/test_mla_index_cache.py::test_model_runner_local_total_layers_adds_mtp_only_on_drafter_stage`
  imported `ModelRunner` indented four spaces inside the test, so that import was never
  credited whatever the file collected. Measured there in `xiaobizh_n18_cpu`: crediting
  coverage at any indentation dropped the set 30 → 29, losing `topK.py`; doing that *and*
  crediting non-collecting files dropped it 30 → 27, losing `model_runner.py`,
  `aiter_mla.py` and `topK.py`. Later CPU-gate tests import `ModelRunner` at module level,
  which credits it; `scripts/compass/gpu_gate_triggers.txt` is the current list.
- *Coverage is credited only from a CPU-gate file that collects at least one test.* At
  `236abfd9a` (measured in `xiaobizh_n18_cpu`) 22 of the 129 CPU-gate files collected none,
  and that probe **removed no path**: 30 triggers with it, 30 without, difference empty. It
  withheld 15 coverage paths, and the only one of those that was also a candidate,
  `atom/model_ops/v4_kernels/state_writes.py`, was absorbed either way by the candidate
  subtree entry above it. It is kept as a forward guard for trees this one does not
  represent, and it is not free: a full `pytest --collect-only` over the CPU gate and one
  more refusal path (exit 97). Whether that guard earns its cost is an open call
  (principle 3), not a settled one.

**That file errs in both directions, so do not cite it as a floor.** Toward *firing*: an
indented import in a CPU-gate test that does run is not credited, so a module can be listed
although the CPU gate reaches it, and coverage is subtracted by exact string, so a candidate
subtree entry is never cancelled by coverage of a file under it. Toward *silence*: imports
are read as text, not resolved as a graph, so a transitive import, an `importlib` call or a
re-export is invisible. A path *absent* from `gpu_gate_triggers.txt` is not a claim that the
CPU gate covers it, and a path *present* is not proof that it does not. Of the two mistakes
this gate prefers the first, because running the GPU gate when in doubt is never the wrong
one. Judging that a change sits outside the blind spot remains its reviewer's call.

**A change touching a path in `scripts/compass/gpu_gate_triggers.txt` lands in a batch of its
own, and its lander runs `gate_gpu.sh` on the batch commit.** The overlay
(`.claude/agent-team.md`, "The GPU gate") states the same rule.
EPLB, CUDA-graph capture bounds, block tables, the paged index builders and the prefix-cache
kernels are where the files running nothing here concentrate — 29 excluded plus 22 exercising
nothing, 51 in all; the silent 22 include `test_pool_index.py`,
`test_prefill_indices_paged.py`, `test_decode_indices_paged.py`, `test_postprocess_width.py`
and `test_prefill_prefix_vs_native.py`, the paged-index and prefix-cache areas `03` D13 and
`01` D6 lean on. `test_dp_metadata` and `test_dp_sync_layout` are **not** among them: they
are CPU-green, measured above, and booking a GPU for them spends the resource the booking
queue below exists to ration.
The paged index builders and the prefix-cache kernels sit under `atom/model_ops/v4_kernels/`,
a trigger-list entry. The block tables are on the trigger list by name (`NAMED` in
`regen_gpu_gate_triggers.sh`), because the derivation cannot see them: the CPU gate runs their
tests, but without a device, and no excluded test imports their files. EPLB and the capture
bounds are not on it: neither gate runs their device code, so a GPU gate would test nothing of
a change there.

**Three files are covered by neither gate**, measured in `xiaobizh_n18` at `83daf636d`:
`test_prefix_cache_accuracy.py` (`no tests ran`), `test_kv_connector_scheduler.py` and
`test_transfer_engine.py` (`1 skipped`, ATOM #690). The first and the second are cited by
`08` D43.1 as coverage Compass keeps. See T80 in [`12_open_items.md`](12_open_items.md).

**Lint, same day.** In `xiaobizh_n18_cpu`, `ruff check .` gives **1003 errors, 640 fixable**
and `black --check .` is clean over **660 files** (ruff 0.16.7, black 26.5.1 — the GPU
container has neither, so lint and the GPU superset cannot be run in one place). Both
reproduce at `83daf636d` on 2026-09-20. So the lint bar is "**no new** ruff error, and black
stays clean" — never "ruff is clean", which it has never been.

Every number above is stated here rather than cited. The task record lives outside the tree
and the raw pytest output lives only in the containers that produced it; a citation to either
is not resolvable from a checkout, which is the same defect as naming a script that is not in
the tree. The commits carrying P0.2's measurements are `9c8df1328` and `b963c9411`, landed as
`947d5b282`; the ones that supersede them are on this branch. P0.1's GPU re-measurement has
an **in-tree** record, because a plan of record cannot cite one that is not: the five failing
node-ids verbatim in `scripts/compass/gpu_gate_baselines/gfx950/gpu_gate_known_failures.txt`, and the pair, the tree and
the toolchain as the `BASE_*` constants, now one `gpu_gate_baseline.env` per GPU target under `scripts/compass/gpu_gate_baselines/`, which
`scripts/compass/regen_gpu_gate_baseline.sh` rewrites with the list on a new image. P0.2's own task
record predates that measurement and contains neither `4779` nor `fe9ea043c`; it is a source
for the superseded 4730 / 5 above and for nothing else.

---

## Wave 1 — foundations

Ten independent tasks. No task here depends on another in this wave; each depends only on
Phase 0's environment. All CPU-only.

| ID | Task | Module | Effort | Implements / consumes |
|---|---|---|---|---|
| **W1.1** | CA core as the HLA RTI (`01` D3): TAR/NER/TAG, a grant strictly below the lookahead-distance LBTS with in-transit messages counted, a channel table addressed by LP and channel name with the path distances `D(j->i)` computed once by Floyd-Warshall (`atom/compass/clock/channels.py`, #453), LP registry, **both transports** (in-process and socket) from one implementation | `clock/` | 600–900 | implements the clock client API |
| **W1.2** | Synthetic-LP harness modelling ATOM's **verified** topology — the ZMQ/shm/Gloo links of `01` D1 and the K1–K9 mechanisms of D4 — plus adversarial scenarios: a send missing from the sender's send log (induced straggler), a duplicate seq on one channel, a wait the CA cannot see | `tests/compass/clock/` | 400–600 | consumes W1.1 |
| **W1.3** | Causality detectors (`01` D3.2): straggler check on arrival and at each drain (fails the run), `DIAG_S` stall diagnostic (keeps waiting, never aborts), CI clock-source lint | `detect/` | 250–400 | consumes W1.1 |
| **W1.4** | `CompassModelRunner` skeleton: the `--runner-qualname` subclass, the full RPC surface, and the three forward semantics of `02` D10 (deferred output, the meaningful-step unit, `produces_output`) | `runner/` | 400–600 | implements the runner seam |
| **W1.5** | `CostBackend` interface, `StepCost` with its breakdown, the provenance vocabulary and the resolver | `backends/` | 200–300 | implements the backend API |
| **W1.6** | M1 fake model: HF-config geometry plus the step stub of `02` D12, including the quadratic query term | `backends/` | 300–450 | consumes W1.5 |
| **W1.7** | Machine-spec schema, `merge` / `validate` / `explain`. No probes yet | `spec/` | 400–600 | implements the spec artifact |
| **W1.8** | Wire-contract fields on ATOM's real endpoint: one `compass` object each direction (`06` D28) | ATOM entrypoints | 100–200 | implements the wire contract |
| **W1.9** | aiperf adapter package, out of tree: clock client, pacing redirect, latency anchors from response fields | out-of-tree | 450–650, reopened | consumes W1.8 |
| **W1.10** | Cost IR: `Seq` / `Repeat` / `Par`, the **nested** Repeat detector with its index binding, and the provably-free grouping rule (`04` D19) | `ir/` | 500–700 | implements the IR |

**W1.2 is the one that earns its keep.** It is where the distributed CA — the riskiest
component, and the one whose failures are silent — gets exercised without ATOM and without
a GPU, so it runs in CI on every change thereafter.

**W1.9's estimate is no longer conditional on vendoring. P0.3 resolved T10 on
2026-09-20:** subclassing works and nothing is vendored. The spike also found that a
strategy subclass alone is **not sufficient** — further pacing sites live in
`BranchOrchestrator` and `ReplayBarrierCoordinator`, which a subclass never sees.

**Owner decision, 2026-09-20 — rebind *and* assert (option C).** W1.9 rebinds the shared
`LoopScheduler` module global from a Compass bootstrap, **and** registers a strategy
subclass that raises unless the scheduler it receives is already clock-paced (`06` D34).
The subclass does no wrapping; it exists because the rebind's failure mode is silent, and
a silently wall-clocked run is the worst result this design can produce.

**Review of P0.3 then showed the tripwire is load-bearing, not belt-and-braces**, and that
the 450–650 range needs re-costing before W1.9 starts:

| Correction | Effect on W1.9 |
|---|---|
| A bootstrap that precedes the first `PhaseRunner` **does** exist. `discover_plugins()` resolves each entry point with `importlib.util.find_spec`, which on a *dotted* value imports the parent package, so `compass_harness.plugin:plugins.yaml` executes `compass_harness/__init__.py` during discovery. The rebind is deferred from there by a stdlib import hook, because that bootstrap runs inside `aiperf.plugin.plugins`' own module body and cannot import `aiperf` — executed, five combinations, 7/7 in the working shape (`06` D34, T73) | **T73 is a packaging choice plus ~20 lines of import hook, inside the existing "plugin manifest, bootstrap, config glue" row — not a precondition of the seam and not W1.9's first deliverable.** The bootstrap shape that *would* be too late is a side effect of the strategy module: phase 0 on the real clock, phase 1 rebound, smoke test passes. That is why the tripwire ships regardless |
| aiperf's `timing/phase/runner.py::PhaseRunner.__init__` calls `LoopScheduler()` with no arguments, so the rebound class must be no-arg constructible — `ClockPacedLoopScheduler(LoopScheduler)`, a subclass, not the spike's `ClockPacedScheduler(inner)` wrapper | The spike validated option A's shape. "About five lines" was costed against the wrong object, so that component row is **open** |
| One scheduler per `PhaseRunner`, and `seamless=True` keeps two live | T76 — reconcile, or assert `seamless=False` |
| Two `loop.call_later` idle-cap timers the rebind cannot reach, one of which upstream deliberately keeps outside the scheduler | T75 — override the two `_arm_*` methods, or declare the feature unsupported and assert both caps are `None` |

**W1.9's acceptance is a list, not a count:** every one of the nine enumerated pacing calls
in `06` D34 is observed to advance on the virtual clock — plus a stated disposition for the
two timers in T75. Those line numbers are pinned to agentx-harness
`56a0cf70f4c0359454ee4bd15a17770b541a3e3e`; re-verify them against that revision, or
re-derive them from the whole-tree grep in `06` D34, before building the test to them.
"None of the seven advances on the real clock" was unimplementable as written; the seven
added four *methods* to three *call sites*.

It does **not** cover the 32 `asyncio.wait_for` timeout sites, which bypass `LoopScheduler`
entirely (T74).

---

## Wave 2 — integration

Depends on Wave 1. The first three are the vertical slice.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **W2.1** | **The vertical slice**: one simulated request end to end at TP1 with the co-hosted CA — runner + clock + fake backend + ATOM's **real** scheduler, block manager and prefix cache | `runner/`, wiring | 300–500 | W1.1, W1.4, W1.6 |
| **W2.2** | Memory: substitute the five device readings, reuse ATOM's budget arithmetic and `plan_pools`; per-term validation, never a sum | `memory/` | 400–600 | W1.7 |
| **W2.3** | Simulated KV connector registered into ATOM's existing factory; `latency + bytes/bandwidth` from the spec | `kv/` | 250–400 | W1.7 |
| **W2.4** | Artifact store: keys, digests, source-root fingerprints, the invalidation matrix | `artifacts/` | 500–700 | W1.7 |
| **W2.5** | ~~`FakeTensorMode` capture with the three mandatory disciplines and post-trace assertions; guard-domain evaluation~~ **Superseded by concrete capture** since 2026-10-18 (#1489): one graph per decode width and prefill (T, B), with no disciplines and no guard domain (`04` D18, D19); carried by S3c.8 and S3d.12 | `capture/` | ~~500–800~~ | W1.10, **P0.4** |
| **W2.6** | Metrics under virtual time: ~~per-step sampling~~, the class taxonomy, OpenMetrics backfill. **Revised 2026-11-16** ([#3584](https://github.com/jgong5/ATOM/issues/3584)): each engine and frontend LP samples at ATOM's metrics timer, the class taxonomy as the sampler's class table, the backfill into CI's Prometheus report (`11` D74, D77, *The first build*); carried by #3585 to #3587 | ~~`metrics/`~~ `run/`, `runner/`, `report/` | 300–500 | W2.1 |
| **W2.7** | Determinism test: byte-diff of two step tables from one configuration, in CI (`01` D3.4) | `tests/compass/` | ~100 | W2.1 |
| **W2.8** | Model construction under `FakeTensorMode` with `--load_dummy empty` (`02` D10.1), including the buffer audit of T68 | `runner/` | 200–350 | W2.5 |

---

## Wave 3 — M1 completion

| ID | Task | Effort | Notes |
|---|---|---|---|
| **W3.1** | LP structure for DP: the DP group is one LP with one member process per rank, joined by the CA (#528); each member's step is one TAR at its own release from the group's device end, the `max` over ranks, no operator-level TAR/NER (`01` D4, `15` D90); both collectives run for real; dummy-batch pricing for idle ranks (`15` D90) | 300–500 | |
| ~~**W3.2**~~ | ~~LP structure for PP: one LP per stage; transfer as a size from the spec; layer split via `get_pp_indices`~~ | ~~400–600~~ | **deferred by D95** — see *After v1* |
| ~~**W3.3**~~ | ~~EP: `exclusive` occupancy honoured in the IR; group membership per P0.6~~ | ~~200–350~~ | **moved to W4.10 by D95**, M2's EP8 step |
| **W3.4** | Standalone CA exercised against the synthetic-LP harness at multi-container topology | 200–300 | consumes W1.2 |
| **W3.5** | The 1P+1D slice: a prefill and a decode container on one node, each a full ATOM deployment with W2.3's KV connector, `atomesh launch --pd-disaggregation` between them, a standalone CA; one request end to end (#637) | 400–600 | consumes W2.1, W2.3 |
| **W3.6** | cc-traces harness driving a simulated run end to end | 300–500 | consumes W1.9 |
| **W3.7** | CA observability: timeline log, stall diagnostic, run summary (`01` D3.5) | 300–450 | |

**M1's exit criterion** is #627's stages 1 and 1b, and needs no cost model: cc-traces
through agentx-harness on a simulated TP1 run (W3.6), then through agentx-harness and
atomesh on a simulated 1P+1D run (W3.5), each ended by the finish and both GPU-free.

**The scheduling-parity test opens M2**, per `15` D94 as revised by D95: **does a
fake-model run reach the same scheduling decisions as the real engine at the same
configuration** — first at TP2 / DP2 on one node, where it is cheap,
`-tp 2 --enable-dp-attention`; then at DeepSeek-V4-Pro's 1P+1D in the nightly DP-attention
configuration, expert parallelism off, where it counts? M2's EP8 step repeats both legs
with expert parallelism on: EP2 in its non-degenerate form,
`-tp 2 --enable-dp-attention --enable-expert-parallel` (T84), then EP8. PP2 left the test
with W3.2. ATOM's own `test_dp_load_balance.py`, `test_dp_metadata.py`,
`test_dp_sync_layout.py` and `test_forward_mode.py` already cover the pieces, CPU-only —
all four are in the CPU gate at `3afcb4880`, which was not true when this was written: the
last three sat in a 32-entry exclusion list until they were re-measured and found green.

**Schedule early: a saturated cell on the PDES runtime.** As soon as the vertical slice
runs on the PDES runtime (#472), time one saturated cell. The prior clock design ran
**0.30x** under saturation — slower than the system it simulates. If the speed target fails
structurally, that is worth knowing while the fake model is still the only thing in play.

---

## Waves 4–6 — M2, which is v1

Detailed now, because M2 overlaps M1: calibration and the analytical laws run alongside Waves 1–3 on
their own hardware, and a rough wave cannot be claimed as an issue. Every row that Phase
0b can reshape says so.

### Stage 2 — Qwen3.8-27B TP1 on MI308X, M2's first gate

#627's stage 2 (D95): paired real and simulated cc-traces, graded by `08`. S2.1, the real
side, serves any candidate backend. #627 ruled on 2026-10-10 that stage 2 prices with
`09` D54's step linear law, whose tasks #627 files, and that the step grid stays off the stage-2 path
for now. The rows after S2.1 are the step grid's stage-2 evaluation (`17` D96), off stage 2's
critical path: no stage-2 issue waits on them, their MI308X measurements run only when node
18 is idle from that path, S2.4 builds on the step linear backend #738 delivered (#759), and none
of S2.2 to S2.6 depends on or edits #741's or #742's code. S2.7 builds the toolchain's
steps half that the step grid's rows run on (`13` D80), ahead of the ops half (W4.1); it edits
`validate/`, #741's and #742's code, through #902 and #920, and no stage-2 issue waits on
it.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **S2.1** | The real side: Qwen3.8-27B TP1 on MI308X, aggregated, driven by cc-traces at `08` D50's stage-2 client counts; three or more spaced runs per client count (`08` D45), with per-request records and per-step tables, each forward's batch and unprofiled seconds (`08` D49 item 1). Filed under #627's stage-2 plan; the step grid reads #743's registered runs read only, or, if they do not exist when it is ready, runs its own under the same rules, named apart from stage 2's (`17` D96) | `scripts/compass/` | 150–300 | GPU queue |
| **S2.2** | The step grid: a grid definition with its margin, and the boundary nodes the planner adds from the target's bounds (per decode rung, each B node's KV limit and `max_model_len - 1` as c nodes and B nodes where shapes cross the rung's limit; prefill on `(B, T, c)` with the token budget, `max_num_seqs` and `max_model_len - max_num_batched_tokens` as nodes), planned by the step grid's planner, beside its backend and run inside `measure steps` (#909) from Phase 0 on the registered case set, then from the shapes of S2.1's step tables, any trace's shapes and never its timings; the cells the planned shapes fall in measured on MI308X per point by `measure steps` while node 18 is idle from the critical path, then topped up in the cells real batches fall in (`17` D98) | `backends/`, calibration | 300–500 | S2.7, S2.1, T27, GPU queue |
| **S2.3** | The step grid's residual, fitted on real-run step times, bench replays or both, of traces 256 to 392, pooled with no source term and reported by source; the bundle from `fit steps --backend step-grid` (`17` D100; #907, #919) | `backends/`, calibration | 250–400 | S2.2 |
| **S2.4** | `StepGridBackend` with its production wiring, built on the step linear backend #738 delivered (#759): lookup, residual, bundle and startup checks, the run record and the `step_grid` run-file key (`17` D99–D104) | `backends/`, wiring | 500–800 | W2.4, S2.3 |
| **S2.5** | `09` D59's validation of the residual: data held out from the fit within traces 256 to 392, three or more candidate families, a second axis (`17` D96) | calibration | 150–250 | S2.3 |
| **S2.6** | Grading the step grid by stage 2's protocol: `08` D44's three results on traces 0 to 255 of S2.1's real runs, no ranking gate; a run with any refusal is a coverage report (`17` D102) | `validate/` | 150–250 | S2.4, S2.5 |
| **S2.7** | The toolchain's steps half (`13` D80): `record`, `trace steps`, `measure steps` on the bench of `07` D39, `measure memory`, `fit steps` and `fit host`, `run` with `--coverage` and what grading reads, the artifact kinds and rows of `07` D41 and D43, and the one entry; its tasks are #901 to #920 but for #909 (S2.2's) and #907 and #919 (S2.3's), and an issue for `measure memory` | `drive/`, `bench/`, `fit/`, `artifacts/` | 2700–3800 | W2.4, GPU queue |

### Wave 4 — DeepSeek-V4-Pro on MI355X

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **W4.1** | The toolchain's ops half (`13` D80): `trace ops` (Phase 1a), `measure ops` with collectives (`07` D40), `fit ops`, and the ops-half settings of `run`. **Carried by Stage 3d** since 2026-10-18 (#1489): `trace ops` by S3c.8 and S3d.12, the rest by S3d.2 to S3d.5 and S3d.7, on the op bench rather than S2.7's | `capture/`, `bench/`, `backends/` | 400–700 | W2.4, W2.5, S2.7 |
| **W4.2** | DeepSeek-V4-Pro capture: a fake or meta implementation for every operator P0b.1 names — shape and dtype rules, no math — plus #501's launch interceptor for Triton, FlyDSL and MORI and its two host-query rules, with no ATOM change; carried by S3c.9 ([#1401](https://github.com/jgong5/ATOM/issues/1401)) | `capture/`, `ir/` | 600–1000 | **P0b.1** |
| **W4.3** | The real side: the nightly P/D configurations of `recipes/mesh/DeepSeek-V4.md` (TP; DP-attention + TBO; TP + MTP3; DP-attention + MTP1) on the MI355X pair, driven by cc-traces, with per-request records and a real-vs-real repeat per cell for the noise floor (`08` D45) | `scripts/compass/` | 200–350 | **P0b.3**, GPU queue |
| **W4.4** | Calibration Phases 1b / 1c on MI355X for DeepSeek-V4-Pro's operator families: FP4 MoE GEMMs, attention with its compressors, the CSA indexer, mHC, the DP group's variable-size gather | `backends/`, calibration | 400–700 | W4.1, W4.2, GPU queue |
| **W4.5** | Fitting and law selection for those families (`09`) | `backends/` | 300–500 | W4.4 |
| **W4.6** | The DP-attention step: the `max` over the DP group's ranks (W3.1) with the gather priced from W4.4, and TBO's overlap | `backends/` | 300–500 | W3.1, W4.5 |
| **W4.7** | MTP: acceptance fixed on each cell's real and simulated runs alike through `--spec-decode-acceptance-rates`, rates rounded from W4.3's measured real records, feeding the spec-decode pricing of `14` (`14` D87, *Milestone placement*). #1499's cells drew rates measured on `real1` against unforced real runs and stand with the per-request acceptance gap as their TPOT residual; [#4296](https://github.com/jgong5/ATOM/issues/4296) reruns them forced in M3 ([Ruling](https://github.com/jgong5/ATOM/issues/4296#issuecomment-7253033716)) | `runner/`, `backends/` | 200–350 | W4.3 |
| **W4.8** | Mooncake transfer time from the spec, checked against the transfer timings W4.3 records | `kv/` | 150–250 | W2.3, W4.3 |
| **W4.9** | DeepSeek-V4-Pro 1P+1D at the nightly topology: W3.5's slice with one container per node, TP8 and DP-attention on each side as the cell sets it | wiring | 150–300 | W3.1, W3.5, W4.2 |
| **W4.10** | M2's EP8 step at step granularity: uniform routing declared (owner ruling on [#627](https://github.com/jgong5/ATOM/issues/627#issuecomment-6194442788), 2026-10-15); the step linear law fitted under the EP8 engine config on #1106's captures absorbs MORI dispatch and combine through its `moe_rows` term and intercepts, `T_moe` being the rows the group dispatches (`15` D90), with the measured received-row imbalance reported beside its accuracy (#1108). Group membership is P0.6's answer; under TBO MORI dispatch and combine overlap the other micro-batch's compute, on the comm stream or, under `--all2all-backend low-latency` within one node, as split send and receive (`04` D19, [#531](https://github.com/jgong5/ATOM/issues/531)); MORI's analytical price is stage 3c's ([#1392](https://github.com/jgong5/ATOM/issues/1392)) | `backends/` | 15–50 | W4.6, #1106 |
| **W4.11** | The EP8 real side: W4.3's DP-attention cells re-run with `--enable-expert-parallel` on the MI355X pair, with the same records and repeat, since no nightly cell passes it | `scripts/compass/` | 50–100 | W4.3, GPU queue |
| ~~**W4.12**~~ | ~~MORI dispatch/combine within a node on MI355X, measured and fitted (`09`) for W4.10's routing model~~ | ~~`backends/`, calibration~~ | ~~150–300~~ | **deferred**: nothing consumes it at step granularity, where W4.10's law absorbs MORI; re-planned with the op-level backend at EP8. The analytical MORI price is stage 3c's ([#1392](https://github.com/jgong5/ATOM/issues/1392)) |
| **W4.13** | The step grid evaluated on DeepSeek-V4-Pro, not graded (`17` D105): a workload-planned grid and fit on the nightly TP cell (TP8, no DP-attention, no MTP, expert parallelism off) on MI355X, prefill node and decode node, compared with W4.3's per-step tables and with the op-level backend where available, reported per `08` D47. Competes with W4.4 for MI355X | calibration | 200–350 | S2.2–S2.6, W4.3, GPU queue |

### Wave 5 — MI455 by roofline

#627's stage 3c, tracked on [#1392](https://github.com/jgong5/ATOM/issues/1392) and ruled
there on 2026-10-17: the analytical projection (`10` D64) at step and op level, for
DeepSeek-V4-Pro on MI455, built so that a new model needs only new extractors, and checked
by `08` D50.2. Every issue carries `e2e-stage3c`. The step-level rows do not wait on
capture: step level is a second projection, independent of capture, as hedge and
cross-check.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **S3c.1** | Simplify first: the IR package shrunk to what capture needs ([#1393](https://github.com/jgong5/ATOM/issues/1393)), the spec package to its production callers ([#1394](https://github.com/jgong5/ATOM/issues/1394)) | `ir/`, `spec/` | net negative | — |
| **S3c.2** | The spec fields the attainable-peak roofline reads: the bandwidth curve, the kernel floor, a derate per compute format (`05` D25; [#1407](https://github.com/jgong5/ATOM/issues/1407)) | `spec/` | 40–80 | S3c.1 |
| **S3c.3** | The probes on MI308X and MI355X: per-format GEMM rate, the bandwidth curve, the kernel floor, link latency and bandwidth (`05` D26; [#1396](https://github.com/jgong5/ATOM/issues/1396)) | `scripts/compass/` | 200–300 | S3c.2, GPU queue |
| **S3c.4** | Work primitives and the one price, shared by both granularities: GEMM, grouped GEMM, attention, elementwise, the collectives' lower bounds, MoE in expectation (`10` D64, D66; [#1397](https://github.com/jgong5/ATOM/issues/1397)) | `backends/` | 200–300 | S3c.2 |
| **S3c.5** | The MI455 machine spec in the `05` schema: datasheet peaks times MI355X's probed ratios, every field sourced or marked assumed, with its assumed `memory_readings` entry ([#1291](https://github.com/jgong5/ATOM/issues/1291)) | `spec/`, `scripts/compass/` | 120–220 | **P0b.4**, S3c.3, #1226 |
| **S3c.6** | Step level, dense models: module extractors over the meta build and a step roofline summing one roofline per module ([#1398](https://github.com/jgong5/ATOM/issues/1398)) | `run/`, `backends/` | 250–350 | S3c.4 |
| **S3c.7** | Step level, DeepSeek-V4-Pro's modules: attention with its compressors and CSA indexer, mHC, the FP4 MoE with its shared expert, the DP gather and reduce-scatter over `T_moe`, MORI at EP8 ([#1399](https://github.com/jgong5/ATOM/issues/1399)) | `run/` | 250–350 | S3c.6, #1387, #530 |
| **S3c.8** | Op level, capture into the IR on Qwen3.8-27B ([#1400](https://github.com/jgong5/ATOM/issues/1400)) | `capture/` | 400–500 | S3c.1 |
| **S3c.9** | Op level, DeepSeek-V4-Pro capture at the nightly shapes, which is W4.2 ([#1401](https://github.com/jgong5/ATOM/issues/1401)) | `capture/` | 500–600 | S3c.8, #530 |
| **S3c.10** | The extractor registry for aten and dense opaque op kinds ([#1402](https://github.com/jgong5/ATOM/issues/1402)) | `backends/` | 200–300 | S3c.4, S3c.8 |
| **S3c.11** | Extractors for DeepSeek-V4-Pro's opaque op kinds ([#1403](https://github.com/jgong5/ATOM/issues/1403)) | `backends/` | 250–300 | S3c.10, S3c.9 |
| **S3c.12** | `OpGraphBackend` prices an IR graph analytically, composed by the IR's joins and TBO's overlap ([#1404](https://github.com/jgong5/ATOM/issues/1404)) | `backends/`, `run/` | 250–350 | S3c.10, #531 |
| **S3c.13** | The bound gate and the gap reports at both granularities (`08` D50.2 item 1; [#1405](https://github.com/jgong5/ATOM/issues/1405)) | `validate/` | 150–250 | S3c.6, S3c.12 |
| **S3c.14** | The projection: MI455's artifact for the four P/D cells, EP off and EP8, at both granularities, every assumed input listed; and the method's error, Qwen3.8-27B from MI308X to MI355X (`08` D50.2 items 2 and 3; [#1406](https://github.com/jgong5/ATOM/issues/1406)) | `validate/`, `artifacts/` | 150–250 | S3c.13, S3c.5, S3c.7, S3c.11 |
| **S3c.15** | The projection re-priced at ±20% of each ratio carried from MI355X, capped at the datasheet, with the ranking each gives (`10` D69; [#1466](https://github.com/jgong5/ATOM/issues/1466)) | `validate/` | 40–80 | S3c.14 |

**W5.1–W5.5 are retired by the ruling**, so an older citation resolves here: W5.1 is
S3c.5; W5.2's laws are S3c.4 with the extractors of S3c.6, S3c.7, S3c.10 and S3c.11;
W5.3's soundness check is S3c.13, at probed peaks rather than the spec's at derate 1; W5.4
and W5.5 are S3c.14, whose projection carries no implementation efficiency (`10` D68).

MI455 hardware arrived during M2, as A0 sample cards rather than the B0 performance
machines the projection targets. The projection stays frozen as this wave delivered it,
and MI455's real side, probes, calibration and grading are *Stage 4*'s, on
DeepSeek-V4.1-Flash in two cells of its own rather than a repeat of W4.3–W4.5 and W4.11.
S3c.3's probes run on the A0 node there (S4.4), so A0's peaks are probed; B0's stay
carried from MI355X until a B0 node is probed (S4.18).

### Stage 3d — the empirical op-level price on measured devices

#627's stage 3d, tracked on [#1489](https://github.com/jgong5/ATOM/issues/1489) and ruled
there on 2026-10-18: each IR leaf priced from measurements on the device (`07` D38–D40),
composed by the IR's joins with no residual, and graded through the `compass` CLI by `08`
D50.3. Built on stage 3c's capture, made concrete with leaf contracts by S3d.12, its
IR and `OpGraphBackend`. Every issue carries `e2e-stage3d`.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **S3d.1** | The design text, and the region-term artifact retired from the store ([#1490](https://github.com/jgong5/ATOM/issues/1490)) | design, `artifacts/` | 20–40 removed | — |
| **S3d.2** | `measure ops` on one device: each leaf timed from its contract at points ATOM's runner prepares, cold, with its kernels, warm-over-cold and the PTL state; its runner revised by S3d.13 (`07` D38, D39; [#1491](https://github.com/jgong5/ATOM/issues/1491)) | `bench/`, `cli.py` | 300–400 | S3c.8, S3d.12, GPU queue |
| **S3d.3** | The point planner inside `measure ops`, and its coverage check (`07` D37; [#1492](https://github.com/jgong5/ATOM/issues/1492)) | `bench/` | 150–200 | S3d.2 |
| **S3d.4** | `fit ops`: a `price_list` interpolating only between same-kernel neighbours (`07` D38, `09` D60; [#1493](https://github.com/jgong5/ATOM/issues/1493)) | `fit/`, `cli.py` | 200–250 | S3d.2 |
| **S3d.5** | `OpGraphBackend` resolves each leaf from the `price_list`, then analytically (`07` D36; [#1494](https://github.com/jgong5/ATOM/issues/1494)) | `backends/`, `run/` | 100–150 | S3d.4, S3c.12 |
| **S3d.6** | Qwen3.8-27B TP1 on MI308X through the CLI, graded on #974's real runs (`08` D50.3; [#1495](https://github.com/jgong5/ATOM/issues/1495)) | `scripts/compass/` | 40–80, README | S3d.3, S3d.5, GPU queue |
| **S3d.7** | `measure ops` across every rank of the layout, collectives included (`07` D40; [#1496](https://github.com/jgong5/ATOM/issues/1496)) | `bench/` | 250–350 | S3d.3, S3c.9, GPU queue |
| **S3d.8** | MoE leaves on independent uniform routing ([#1497](https://github.com/jgong5/ATOM/issues/1497)) | `bench/` | 50–100 | S3d.2, S3c.9 |
| **S3d.9** | DeepSeek-V4-Pro's DPA and TP cells under the op-level backend, graded ([#1498](https://github.com/jgong5/ATOM/issues/1498)) | `scripts/compass/` | 40–80, README and a run file | S3d.5, S3d.7, S3d.8 |
| **S3d.10** | The MTP cells, and the four-configuration ranking ([#1499](https://github.com/jgong5/ATOM/issues/1499)) | `scripts/compass/` | 30–60, README and two run files | S3d.9, #1270, #1090 |
| **S3d.11** | MORI dispatch and combine measured at EP8, priced over their analytical bound ([#1500](https://github.com/jgong5/ATOM/issues/1500)); the EP8 cells are graded after S3d.9 by [#3409](https://github.com/jgong5/ATOM/issues/3409) ([Ruling](https://github.com/jgong5/ATOM/issues/1500#issuecomment-6870338230)) | `bench/`, `scripts/compass/` | 150–250 | #1111 |
| **S3d.12** | Concrete capture per decode width and prefill (T, B), with each leaf's contract (`04` D18, D20; [#1539](https://github.com/jgong5/ATOM/issues/1539)) | `capture/`, `ir/`, `cli.py` | 300–400, about 100 removed | S3c.8, S3c.9 |
| **S3d.13** | `measure ops` runs no forward: its runner holds meta weights and skips warmup, each point prepared by `ModelRunner.prepare_model`, a weight argument random at its contract's spec (`07` D38, D39; [#1869](https://github.com/jgong5/ATOM/issues/1869)) | `bench/` | 120–200 | S3d.8, #1837, GPU queue |
| **S3d.14** | `measure ops` times a DP-attention layout's leaves other than collectives on one GPU, the runner at one rank's own width, the records keyed by the deployed layout (`07` D39; [#1870](https://github.com/jgong5/ATOM/issues/1870)) | `bench/` | 60–120 | S3d.13, GPU queue |

**Wave 4 rows it carries**, so an older citation resolves here: W4.1's `trace ops` is S3c.8
and S3d.12, its `measure ops` and `fit ops` S3d.2 to S3d.4, its run settings S3d.5; W4.4's
Phase 1b is S3d.7 and S3d.8, and its Phase 1c feeds the op level nothing (`07` D38); W4.5's
fit is S3d.4's same-kernel interpolation; W4.12, deferred, is S3d.11.

### Wave 6 — M2 acceptance

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **W6.1** | Paired acceptance over W4.3's cells, expert parallelism off: the separable results of `08` D44, plus the ranking gate — the same best configuration as hardware at each concurrency, and rank correlation across all cells | `validate/` | 250–400 | W4.6–W4.9 |
| **W6.2** | The speed check on a saturated acceptance cell, against the target in `README.md` | `validate/` | ~100 | W6.1 |
| **W6.3** | M2's EP8 step graded the same way: W6.1 over W4.11's cells, with W4.3's cells in the ranking | `validate/` | ~100 | W4.10, W4.11, W6.1 |

### Stage 4 — MI455 measured and graded

The last step of v1, tracked on [#2138](https://github.com/jgong5/ATOM/issues/2138) and
ruled there on 2026-10-25 and 2026-10-27: DeepSeek-V4.1-Flash measured on MI455 and graded
by the step linear backend in two cells, with the analytical bound checked on the same runs
at step and op level. Every issue carries `e2e-stage4`, and work is ordered by `Depends on`
alone.

- **Device and model.** DeepSeek-V4.1-Flash on two 4-card MI455 nodes, one cell to a
  node, served through S4.2's merged tree. Other users share the nodes, so graded runs go
  in windows booked with them. Their cards are A0 samples, 192 compute units and 288 GiB
  against the datasheet's 256 and 432 GiB
  ([measured](https://github.com/jgong5/ATOM/issues/2138#issuecomment-6440931928)), with
  no aiter FP4 GEMM, so MI455 has two machine specs
  ([ruling](https://github.com/jgong5/ATOM/issues/2141#issuecomment-6467960187)):
  `mi455-a0.json`, probed on the A0 node, a value not probed staying assumed (`05` D25);
  and `mi455-b0.json` for the B0 performance machines, device `MI455X B0`, MI455X's
  datasheet peaks times MI355X's probed ratios, assumed, until S4.18 probes a B0 node.
  What the A0 node measures keys to `mi455-a0.json`, never to B0. Stage 3c's projections
  stay frozen, `1dedbac561b6` (#2036) and `af1ea3021902` (#2070), and the spec they read
  is the before side of the method error.
- **Cells**, each TP4 with DSpark5 (`14`): `-tp 4 --kv_cache_dtype bf16
  --index-cache-dtype fp8 --method dspark --num-speculative-tokens 5
  --spec-decode-acceptance-length 3 --level 0` on the real and the simulated runs alike
  ([ruling](https://github.com/jgong5/ATOM/pull/2683#issuecomment-6578751421)). Cell A
  adds whole-expert EP4, `--enable-expert-parallel`; cell B shards the routed experts
  across TP. Each runs concurrency 1, 4, 16, 64 and 256 on cc-traces 0 to 255, three real
  rounds at `--duration 3600` as #975 ran them; traces 256 to 392 calibrate (`08` D50).
- **Gates.** The step linear backend: each cell's three separable results (`08` D44)
  within the targets of `README.md`. The analytical bound: on every measured MI455 step,
  at step and op level, analytical at A0's probed peaks is at most measured (`08` D50.2).
  Speed: faster than real; 5× is reported. No ranking gate.
- **Reported, not gated.** Measured over analytical (`10` D68), and the method error: the
  same A0 records bounded at the frozen spec and at A0's probed spec (`08` D50.2). A
  derate probed on A0 against the datasheet absorbs A0's missing units, so the method
  error includes that gap; B0's probed derates beside A0's (S4.18) separate the two.
- **Scope.** A new configuration is smoke-tested on MI355X and graded only on MI455; the
  MI455 calibration does not wait for the smokes
  ([ruling](https://github.com/jgong5/ATOM/issues/2145#issuecomment-6442414256)). ATOM's
  bring-up on MI455 is upstream's: merged, not fixed here, and an ATOM defect is filed
  `atom-issue`. S4.7, S4.8 and S4.17 wait on one,
  [#2359](https://github.com/jgong5/ATOM/issues/2359), until an image starts V4.1-Flash
  at TP4 on the A0 node
  ([ruling](https://github.com/jgong5/ATOM/issues/2145#issuecomment-6467601502)). 1P+1D
  left the stage, because DeepSeek-V4.1 refuses every KV transfer but `lmcache_mp`
  ([#2347](https://github.com/jgong5/ATOM/issues/2347)).

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **S4.1** | The design text ([#2139](https://github.com/jgong5/ATOM/issues/2139)) | design | 120–240 design text | — |
| **S4.2** | Upstream `e893780f4` and the head of `ROCm/ATOM#2617`, which serves DeepSeek-V4.1-Flash on gfx1250, merged and labelled `land as merge`, with the Compass fixes for its reds ([#2140](https://github.com/jgong5/ATOM/issues/2140)) | the merge, `scripts/compass/` | 50–300 | — |
| **S4.3** | The merged tree serves DeepSeek-V4.1-Flash on one MI455 node, in the MI455 image ([#2360](https://github.com/jgong5/ATOM/issues/2360)) | `scripts/compass/` | 0–30 | S4.2, GPU queue |
| **S4.4** | MI455's two machine specs: `mi455-a0.json` from probes on the A0 sample node, and `mi455-b0.json` for the B0 performance machines, MI455X's datasheet peaks times MI355X's probed ratios, assumed (`05` D26; [#2141](https://github.com/jgong5/ATOM/issues/2141)) | `scripts/compass/`, `drive/` | 200–350, 101 removed | S4.2, S4.3, GPU queue |
| **S4.5** | Cell A smoked on one MI355X node ([#2143](https://github.com/jgong5/ATOM/issues/2143)) | `scripts/compass/` | 0–20 | GPU queue |
| **S4.6** | Cell B smoked on one MI355X node ([#2144](https://github.com/jgong5/ATOM/issues/2144)) | `scripts/compass/` | 0–20 | GPU queue |
| **S4.7** | Cell A calibrated on MI455: memory readings, host laws and the step linear law ([#2145](https://github.com/jgong5/ATOM/issues/2145)) | `scripts/compass/laws/` | 0–20, laws generated | S4.2, S4.4, #2359, GPU queue |
| **S4.8** | Cell B calibrated on MI455 ([#2146](https://github.com/jgong5/ATOM/issues/2146)) | `scripts/compass/laws/` | 0–20, laws generated | S4.2, S4.4, #2359, GPU queue |
| **S4.9** | Cell A on MI455, registered, run and graded (`08` D50; [#2147](https://github.com/jgong5/ATOM/issues/2147)) | `scripts/compass/` | ~10 | S4.7, GPU queue |
| **S4.10** | Cell B on MI455, registered, run and graded ([#2148](https://github.com/jgong5/ATOM/issues/2148)) | `scripts/compass/` | ~10 | S4.8, GPU queue |
| **S4.11** | DeepSeek-V4.1's op kinds captured as leaves and priced by op extractors ([#2344](https://github.com/jgong5/ATOM/issues/2344)) | `capture/`, `backends/` | 200–300 | — |
| **S4.12** | The DSpark5 drafter captured at op level, its draft terms apart (`04`; [#2345](https://github.com/jgong5/ATOM/issues/2345)) | `capture/`, `backends/` | 150–250 | S4.11 |
| **S4.13** | DeepSeek-V4.1's module extractors for the step roofline, the DSpark draft's included ([#2346](https://github.com/jgong5/ATOM/issues/2346)) | `run/`, `backends/` | 150–450 | — |
| **S4.14** | The bound prices a speculative step's target at op level, its draft terms reported apart ([#2149](https://github.com/jgong5/ATOM/issues/2149)) | `validate/` | 30–80 | #2108, S4.11, S4.12, S4.8 |
| **S4.15** | The MI455 cells' op graphs captured on the card, with the extractors they lack ([#2150](https://github.com/jgong5/ATOM/issues/2150)) | `capture/`, `backends/` | 60–150, plus extractors | S4.2, S4.3, S4.11, S4.12, GPU queue |
| **S4.16** | The analytical bound and the method error on the MI455 cells (`08` D50.2; [#2151](https://github.com/jgong5/ATOM/issues/2151)) | none, results on the issue | 0, CPU only | S4.9, S4.10, S4.13, S4.14, S4.15 |
| **S4.17** | MI455's HTTP intake fitted from real bursts on the A0 node, in place of the terms carried from an MI355X host ([#2365](https://github.com/jgong5/ATOM/issues/2365)) | `scripts/compass/` | 10–30 | S4.3, S4.4, #2359, GPU queue |
| **S4.18** | MI455 B0 probed, and B0 cards told from the A0 samples, so that every device field of `mi455-b0.json` is probed or datasheet ([#2438](https://github.com/jgong5/ATOM/issues/2438)) | `scripts/compass/`, `drive/` | 50–100 | S4.4, a B0 node |

**Exit:** S4.9, S4.10 and S4.16 closed with their named results.

Not exit criteria, lower priority, run in parallel where resources do not conflict; one
still open at exit loses `e2e-stage4`:

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **S4.19** | The step grid under EP4 and DSpark5: topic `17` amended and its implementation cut into issues ([#2152](https://github.com/jgong5/ATOM/issues/2152)) | design | 100–200 design text | — |
| **S4.20** | The step grid graded on the MI455 cells ([#2153](https://github.com/jgong5/ATOM/issues/2153)) | `scripts/compass/` | ~10 | S4.19 and the issues it cuts, S4.9, S4.10 |
| **S4.21** | `measure ops` on MI455 ([#2154](https://github.com/jgong5/ATOM/issues/2154)) | `bench/` | 30–80 | S4.15, GPU queue |
| **S4.22** | The op-level empirical backend graded on the MI455 cells (`08` D50.3; [#2155](https://github.com/jgong5/ATOM/issues/2155)) | `scripts/compass/` | ~10 | S4.21, S3d.10, S3d.11, S4.9, S4.10 |

### Stage M3-Agentic — MiniMax-M3's AgentX submission on MI355X

Tracked on [#3256](https://github.com/jgong5/ATOM/issues/3256) and ruled there and on
#3257 on 2026-11-12 (D95.1); closed as not planned there on 2026-11-24. Every issue
carries `scale: agentic`. MA.1 to MA.9 were done; MA.10 to MA.15 closed unfinished with the
stage, so its exit below was not met.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **MA.1** | The design text ([#3257](https://github.com/jgong5/ATOM/issues/3257)) | design | 200–300 design text | — |
| **MA.2** | MiniMax-M3 served on gpu-40 with the submission's arguments, every arm ([#3258](https://github.com/jgong5/ATOM/issues/3258)) | none, results on the issue | 0 | GPU queue |
| **MA.3** | `compass run --check` on gpu-40's platform lacking only the stage's own records ([#3259](https://github.com/jgong5/ATOM/issues/3259)) | none, results on the issue | 0 | — |
| **MA.4** | A fractional forced acceptance length through record, fit and run ([#3260](https://github.com/jgong5/ATOM/issues/3260)) | `runner/` | up to 50 | — |
| **MA.5** | The `agentx` client, its per-trace idle cap on the Compass clock (`06` D35.1; [#3261](https://github.com/jgong5/ATOM/issues/3261)) | `compass_harness/`, `scripts/compass/` | 100–200 | MA.1 |
| **MA.6** | EAGLE3 run, recorded and priced (`14` D87.1; [#3262](https://github.com/jgong5/ATOM/issues/3262)) | `runner/`, `backends/`, `run/` | 150–300 | MA.1 |
| **MA.7** | The `lmcache_offload` connector simulated (`03` D13.1; [#3263](https://github.com/jgong5/ATOM/issues/3263)) | `kv/`, `run/`, `backends/` | 300–500 | MA.1 |
| **MA.8** | Real and simulated curves drawn, with a verdict per point (`08` D45.1; [#3264](https://github.com/jgong5/ATOM/issues/3264)) | `validate/` | 150–250 | MA.1 |
| **MA.9** | The small case, TP4 at concurrency 1 and 4 for 600 s ([#3265](https://github.com/jgong5/ATOM/issues/3265)) | none, results on the issue | 0 | MA.2–MA.6 |
| **MA.10** | Calibration: memory readings at every point, a law per arm and the offload terms ([#3266](https://github.com/jgong5/ATOM/issues/3266)) | `scripts/compass/laws/` | ~10 | MA.9, MA.7, #3054 |
| **MA.11** | Cell A, TP4 ([#3267](https://github.com/jgong5/ATOM/issues/3267)) | `scripts/compass/` | ~10 | MA.10, MA.8 |
| **MA.12** | Cell B, TP4 with indexer CP ([#3268](https://github.com/jgong5/ATOM/issues/3268)) | `scripts/compass/` | ~10 | MA.10, MA.8, #3054 |
| **MA.13** | Cell C, TP2 ([#3269](https://github.com/jgong5/ATOM/issues/3269)) | `scripts/compass/` | ~10 | MA.10, MA.8 |
| **MA.14** | Cell D, TP2 with LMCache ([#3270](https://github.com/jgong5/ATOM/issues/3270)) | `scripts/compass/` | ~10 | MA.10, MA.8, MA.7 |
| **MA.15** | Cell E, TP4 with indexer CP and LMCache ([#3271](https://github.com/jgong5/ATOM/issues/3271)) | `scripts/compass/` | ~10 | MA.10, MA.8, MA.7, #3054 |

**Exit:** MA.11 to MA.15 closed, each with a chart that meets `08` D45.1 at every point.

### Stage DSv41-DPEP — DeepSeek-V4.1-Flash's DP points on MI355X

Tracked on [#3423](https://github.com/jgong5/ATOM/issues/3423) and ruled there on 2026-11-14
(D95.2); paused there on 2026-11-24, its open issues moved from `M3` to `backlog`, and
its platform, gpu-40 below, set again when it resumes. Every issue carries
`scale: agentic`; #3423 holds the stage's coordination and the work outside the stage
that it waits on.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **DPEP.1** | The design text ([#3424](https://github.com/jgong5/ATOM/issues/3424)) | design | 120–200 design text | — |
| **DPEP.2** | DeepSeek-V4.1-Flash served on gpu-40 at DTP2 and DEP2 with the submission's arguments ([#3425](https://github.com/jgong5/ATOM/issues/3425)) | none, results on the issue | 0 | GPU queue |
| **DPEP.3** | `compass run --check` lacking only the stage's own records ([#3426](https://github.com/jgong5/ATOM/issues/3426)) | none, results on the issue | 0 | — |
| **DPEP.4** | The submission's session header, and each request's rank compared real against simulated (`15` D90.1; [#3427](https://github.com/jgong5/ATOM/issues/3427)) | `scripts/compass/` | 20–60 | DPEP.1 |
| **DPEP.5** | A simulated V4.1 DP run's prefill scheduling against a real record (`15` D90.1; [#3428](https://github.com/jgong5/ATOM/issues/3428)) | `runner/` | 50–150 | DPEP.1 |
| **DPEP.6** | DSpark5 at DTP2 and DEP2 recorded and priced on an MXFP8 pool (`14` D87.2, `15` D92.1; [#3429](https://github.com/jgong5/ATOM/issues/3429)) | `backends/`, `run/` | 100–250 | DPEP.1 |
| **DPEP.7** | The step grid at DTP2 and DEP2, EP2 routing replayed ([#3430](https://github.com/jgong5/ATOM/issues/3430)) | `run/`, `backends/` | 50–150 | DPEP.1, #3285–#3287 |
| **DPEP.8** | The small case, DTP2 at concurrency 16 and 64 for 600 s ([#3431](https://github.com/jgong5/ATOM/issues/3431)) | none, results on the issue | 0 | DPEP.2–DPEP.6 |
| **DPEP.9** | Calibration: memory readings at each point, the DTP2 and DEP2 laws ([#3432](https://github.com/jgong5/ATOM/issues/3432)) | `scripts/compass/laws/` | ~10 | DPEP.8, #3275 |
| **DPEP.10** | Cell A, DTP2 at 64 ([#3433](https://github.com/jgong5/ATOM/issues/3433)) | `scripts/compass/` | ~10 | DPEP.9, DPEP.7 |
| **DPEP.11** | Cell B, DEP2 at 128 and 256 ([#3434](https://github.com/jgong5/ATOM/issues/3434)) | `scripts/compass/` | ~10 | DPEP.9, DPEP.7 |

**Exit:** DPEP.10 and DPEP.11 closed, each with a chart that meets `08` D45.1 at every
point on both backends.

### Stage M3 exit — DeepSeek-V4.1-Flash on pit2's MI355X

Tracked on [#4302](https://github.com/jgong5/ATOM/issues/4302) and ruled by D95.3. Every
issue carries `M3`; work is ordered by `Depends on` alone.

| ID | Task | Module | Effort | Depends on |
|---|---|---|---|---|
| **EX.1** | The design text: this entry and the rows of `README.md`, `08` and `19` ([#4303](https://github.com/jgong5/ATOM/issues/4303)) | design | about 255 design text | — |
| ~~**EX.2**~~ | ~~#4028 and #4012's fit PRs landed~~ — **done 2026-11-29**: #4292 (`09121af34`) merged `752/dev` whole, and #4028, #4034 and #4032 merged; #4033, #4055, #4059 and #4080 closed | `fit/`, `backends/` | — | — |
| ~~**EX.3**~~ | ~~#4258's router fix and #4268's traffic report order landed from `sim-speed-8p16d`~~, **done 2026-11-30**: #4301 merged them as `250fdaa3e` ([#4304](https://github.com/jgong5/ATOM/issues/4304)) | the merge | — | — |
| **EX.4** | `pit2/m31pd` landed, `agent-team/land-as-merge`, by PerryZhang01, outside the M3 run ([#4305](https://github.com/jgong5/ATOM/issues/4305)). Context, not criteria: 126 commits ahead on 2026-11-28 and 63 on 2026-11-30; a trial merge on 2026-11-28 conflicted in 9 compass files | the merge | a merge | — |
| **EX.5a** | X, P and T each registered at its own bound commit by its cell's task, before that cell's first real round, the registrations collected on [#4309](https://github.com/jgong5/ATOM/issues/4309) | none, results on the issue | 0 | EX.8, EX.9, EX.10 |
| **EX.5b** | Outside M3's exit, open in the backlog with AD1 (owner, 2026-12-14): decodes A and B registered at their bound commit of the integration branch after EX.4 lands, with its CPU gate green or its reds admitted ([#4310](https://github.com/jgong5/ATOM/issues/4310)) | none, results on the issue | 0 | EX.1, EX.4 |
| **EX.6** | Recording and `python -m atom.compass.validate` take a real record with an earlier client run, the rail warmup, and a several-instance deployment whose decode served requests before the graded client run (the r8 refusal, [#4106](https://github.com/jgong5/ATOM/issues/4106) handoff; the re-probe) ([#4306](https://github.com/jgong5/ATOM/issues/4306)) | `validate/`, `parity/`, `scripts/compass/` | 50–150 | — |
| **EX.7** | A design first: the P→D KV transfer priced under several writers to one decode's NICs and rails, in `01` D6 ([#4307](https://github.com/jgong5/ATOM/issues/4307), design PR #4324); X does not wait for its code task; #4323 holds the rest of decode's KV receive wait | design | 80–200 design text | — |
| **EX.8** | Cell X at its own bound commit: registered, recalibrated with `fit_src` at c = 307, its idle DP group period from its calibration records, `COMPASS_DP_DUMMY_NO_DRAFT=1`, a host refit with `COMPASS_FIT_DUMMY_LOOP=1`; N real rounds, simulated, graded (S1, PF2) ([#4311](https://github.com/jgong5/ATOM/issues/4311)) | none, results on the issue | 0 | EX.1, EX.6, EX.15, #4325, GPU queue |
| **EX.9** | Cell P at its own bound commit: registered, recalibrated as EX.8 sets out, N real rounds a point, graded (S2) ([#4312](https://github.com/jgong5/ATOM/issues/4312)) | none, results on the issue | 0 | EX.1, EX.6, EX.15, #4325, GPU queue |
| **EX.10** | Cell T at its own bound commit: registered, calibrated, a JIT sweep, N real rounds, graded (S3) ([#4313](https://github.com/jgong5/ATOM/issues/4313)) | none, results on the issue | 0 | EX.1, EX.15, GPU queue |
| **EX.11** | Outside M3's exit, open in the backlog with AD1 (owner, 2026-12-14): #4145's A1 to A6 at the commit A and B bind, laws keyed to its digest or #4256's where it matches (AD1): the advice rerun, three real rounds at each held-out point and at advice's pick, A3 and A4 ([#4314](https://github.com/jgong5/ATOM/issues/4314)) | none, results on #4145 | 0 | EX.4, EX.5b |
| **EX.12** | Q1 timed on X, each point of P and T, with the decode lead #4331 built on `sim-speed-8p16d` ([#4315](https://github.com/jgong5/ATOM/issues/4315)) | none, results on the issue | 0 | EX.8, EX.9, EX.10, #4331 |
| **EX.13** | Q2's two-run check at each cell's bound commit, and the page of PF3 holding every graded cell with its commit and digest ([#4316](https://github.com/jgong5/ATOM/issues/4316)) | none, results on the issue | 0 | EX.8–EX.10 |
| **EX.14** | MI1: cells X and P projected on `mi455-b0.json` by the step roofline, every assumed input listed, reported ([#4317](https://github.com/jgong5/ATOM/issues/4317)) | none expected, results on the issue | 0–50 | EX.8, EX.9, #2665, #3943 |
| **EX.15** | The CPU gate green or its reds admitted, so each bound commit of X, P and T passes it ([#4308](https://github.com/jgong5/ATOM/issues/4308); the fixes are [#4022](https://github.com/jgong5/ATOM/issues/4022)'s) | none, results on the issue | 0 | — |
| **ST1** | A CPU-gate scenario case of each graded cell's configuration ([#4370](https://github.com/jgong5/ATOM/issues/4370)), after #4321 (owner, 2026-12-14, [Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7688814672)) | `tests/compass/` | per #4370 | #4321, EX.4 |
| **ST.1** | `08` D50.4's runner and sim job: `scripts/compass/system_test.sh CELL JOB` over a cell file per graded cell, the ATOM digest check, each job's commit, the re-key, each run's drift reference and the red rules; cut under #4302 by PerryZhang01 once D50.4 is approved, as are ST.2 to ST.5, all outside M3's exit, which does not wait on them (owner, 2026-12-14) | `scripts/compass/`, `tests/compass/` | 200–350, tests 150–250 | `08` D50.4 ([#4369](https://github.com/jgong5/ATOM/issues/4369)) |
| **ST.2** | D50.4's cal job: each cell's registered calibration as commands, the CPU refit on its newest records, new records under a lease when the ATOM digest or image moved, #2311's re-validation once it lands, the resume, the pre-run and the closing sim run | `scripts/compass/` | 100–200, tests 50–100 | ST.1 |
| **ST.3** | D50.4's real job: one round a point, two more at a point that misses, judged by `08` D45.1 | `scripts/compass/` | 80–150, tests 50–100 | ST.2 |
| **ST.4** | D50.4's results: the standing issue's table and a comment per run, each cell's latest run on PF3's page | `scripts/compass/` | 50–100 | ST.1, EX.13 |
| **ST.5** | Each graded cell's file from its registration and graded result, and its three system tests run at the tip once, results posted, each red filed: the system tests' named result | none, results on the standing issue | 0; GPU as D50.4's table | ST.1–ST.4, EX.8–EX.11 |

A cell whose code lands later binds a later commit; no other cell waits for it, and none
is regraded.

**Exit:** S1 to S3, Q1, Q2 and MI1 met, each at its cell's bound commit; PF1 to PF3, Q3,
L1 and U1 for every graded cell; ST1, each graded cell's scenario case passing in the CPU
gate; each with its named result on the umbrella, and M3's report naming each bound
commit and its ATOM digest. AD1 with EX.5b and EX.11, and the system tests' ST.1 to ST.5,
are outside it (owner, 2026-12-14:
[Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7686359921),
[Ruling](https://github.com/jgong5/ATOM/issues/4302#issuecomment-7688814672)).

---

## After v1

Listed so it is not mistaken for an omission; each is re-planned when v1 lands.

- PP: W3.2, T64, and PP's accuracy.
- EP beyond one node, and the multi-node rank mapping of T85.
- GLM-5.2, Kimi-K3 and other models; MXFP4 beyond DeepSeek-V4-Pro's own experts.
- DCP (decode context parallelism).
- The step grid for Kimi-K3 with DCP: a grid and fit for that target, with DCP's correction as
  an optional recipe (`17` D100).
- Width transfer (T21) as a claim.
- The upstream RFC for ATOM-core edits.
- Adoption (`19`), its tasks cut from [#3355](https://github.com/jgong5/ATOM/issues/3355):
  first with no GPU compute, on DeepSeek-V4-Pro's laws that pass `19` D112, the search,
  the reuse check, the record list, the per-request split, the views and the guide's
  draft; then on GPUs, `calibrate.sh`'s store and status, the development calibration and
  the guide walked through; last, the op-family split once #1498 closes. MiniMax-M3's
  showcase (`19` D117) comes after M3, re-planned when M3 lands, its steps in D117's order;
  #4145's acceptance on MiniMax-M3.1-Flash waits in the backlog, outside M3's exit
  (D95.3).
- MiniMax-M3.1's 1P2D (`recipes/mesh/MiniMax-M3.1-PD-1P2D-AgentX.md`, ROCm/ATOM
  `Jasen/m31-pd-pp4-store-recipes`) joins the search once its Store load pipeline, PP-stage
  send process and NIC-from-PCI changes (ROCm/ATOM#3864 to ROCm/ATOM#3866, ROCm/ATOM#3884)
  reach ROCm/ATOM main and the integration branch.

---

## The GPU booking queue

**M2's hardware, by D95.** An RDMA-connected MI355X pair for the paired runs of W4.3 and W4.11, and a
third MI355X node for W4.4, so that calibration does not queue behind the pairs; an MI308X
node for development, the CPU-and-GPU gates, S3c.3's MI308X probes, stage 2's real side
(S2.1), and the step grid's measurement (S2.2) while it is idle from stage 2's critical
path. *Stage 4* adds two 4-card MI455 nodes, shared with their other users in booked
windows (#2138). Until dedicated nodes exist, the shared pools below serve, with the
pre-flight gate as written.

**M3's hardware, by D95.3:** pit2's MI355X pool, three RDMA-linked nodes for cell X, one
node for P and T.

GPU is the scarce resource; almost everything else is CPU-only by design principle 2.
Only calibration Phases 1b/1c/2, `--measure` runs, the real side of pairings, and the
T52 root-cause need one.

**One queue.** A GPU task declares in its issue body, before it is claimable: what it
measures, which width, how long it needs, and which artifact it writes. A quiet window is
never spent deciding what to run in it.

**Wall-clock is quoted only where it was actually measured.** A TP2 engine run is priced
at ~1 h (`12` T21) because that is what engine runs take, and the long calibration sweep
is priced at six hours because it was measured at six hours — not estimated from
throughput. Effort elsewhere is sized in lines of code, not wall-clock, precisely because
most tasks have no such measurement to quote (`agent-team` plugin, `plan.md`).

### The pre-flight gate — four checks, not one

```
  0.  D-state census               -> thousands in D state? node is WEDGED.
  1.  timeout 25 rocminfo          -> hangs?  node is WEDGED. Do not use.
  2.  rocm-smi --showuse           -> compute busy?
  3.  rocm-smi --showmemuse        -> VRAM held?     <- the one that gets missed
```

**Check 3 is not optional.** A node can show 0% utilisation and ~99% VRAM — a loaded,
idle model. A pre-flight testing only utilisation calls that node free, and `non_torch` is
a **device-wide** reading, so a neighbour's allocation is indistinguishable from ours.

**Check 0 states its own scope, because in a container it cannot answer the question.** It
was added by P0.2 on the reasoning that `timeout` cannot kill a probe already in D state.
But a container's PID namespace is private, so the census counts the container, not the
node. Measured 2026-09-20T08:45Z on hjbog-srdc-39, the same second from both sides: the host
had **10840 processes of which 2236 were in D state**, while the `jgong5_vllm` container on
it saw **3171 and 103** — 4.6% of the D-state processes that were actually there, against a
threshold of 20 calibrated on host-wide readings. `docker inspect
-f '{{.HostConfig.PidMode}}'` is empty and no host procfs is bind-mounted, so there is
nothing to look through. `preflight.sh` therefore reads a host procfs when one *is* mounted
(`/host/proc`, `/hostfs/proc`, `/rootfs/proc`), detects the container positively
(`/.dockerenv` or `/proc/1/cgroup`) rather than inferring it from a low count, prints
`scope:` on every run, and when the scope is container-local and under threshold reports
**PARTIAL** — "nothing is wedged inside this container, the node was not examined" — instead
of a clear (principle 6: an unanswered question is not a "no"). Check 1 is what still sees a
host wedge from inside a container, because `rocminfo` goes through the driver.

**Check before *and* after.** Three of the last five prior pilot attempts were lost or
degraded by other tenants; a check that only runs first cannot see a tenant that arrived
mid-run (`08` D49.5).

### Node status at time of writing — a snapshot, not a fact

| node | compute | VRAM | D-state procs | usable |
|---|---|---|---|---|
| 18 | GPU0 100%, rest idle | GPU0 90% | 0 | 7 GPUs |
| 19 | idle | **0%** | 0 | **yes** |
| 20 | idle | **0%** | 0 | **yes** |
| 21 | idle | 99% | 0 | no — VRAM held |
| 22 | idle | 98% | 0 | no — VRAM held |
| 39 | idle | 71% | **2183** | **no — wedged** |

Node 39's 2,183 D-state processes are the ROCm wedge signature: `rocm-smi` answers
normally, which is precisely why the node looks healthy. The durable artifact here is the
pre-flight script, not this table.

---

## Escalation points

The checks below can each reshape the plan; T10 has been run and did not fire. Each ends in a
decision that belongs to the project owner, not to the agent that ran it.

| Trigger | What the escalation carries |
|---|---|
| ~~**T10** fails~~ | ~~adapter cost rises to ~2,000 vendored lines — vendor, fork, or restrict the harness~~ — **did not fire.** P0.3, 2026-09-20: the subclass works and nothing is vendored. The escalation this row prepared for never arose |
| **T5** fails | the op-level backend has no IR at TP>1 — options and their effect on M2 onward |
| ~~**P0b.1** finds an operator that needs more than a shape rule~~ | **ruled by the owner on #501**: two rows needed more, MORI at EP8 and the DP gather with EP off, both sized by the peers' token counts. W4.2 takes the launch interceptor; M2 runs expert parallelism off first, then EP8 with a MORI routing model (W4.10) — superseded 2026-10-15 ([#627](https://github.com/jgong5/ATOM/issues/627#issuecomment-6194442788)): uniform routing declared |
| ~~**P0b.3** finds the nightly runs unusable~~ | **ruled by the owner on #503**: every paired cell is re-run on the dedicated pair, and W4.3 is booked for it |
| **P0b.4** leaves an MI455 input unsourced | the projection ships with that input marked assumed, or waits — the owner's call |
| ~~**T21** fails~~ | ~~calibration does not transfer across width~~ — **off the critical path by D95**: M2 is graded at the nightly widths |
| **T25** fails | the noise floor swamps 10% at high client count — those cells are **ungradeable**, and the acceptance set needs re-scoping |
| ~~**T64** answers "yes"~~ | ~~ATOM microbatches PP~~ — **deferred with W3.2 by D95** |

**Each escalation is prepared, not improvised.** When a check completes, its result
arrives with the options and their costs already worked out, so the decision is one round
trip rather than a fresh analysis under time pressure.

The stop-and-diagnose rule (`agent-team` plugin, `rules.md`) is the general case: any surprise stops and
is diagnosed, and becomes an escalation only when it needs an owner ruling.

Reaching any of these, like the loop's halt above, is an escalation — so it applies
`need human` too (`agent-team` plugin, `rules.md`), for the same reason: the stop should be visible on
GitHub, not only inside an agent's report.

---

## What this plan does not contain

Stated so it is not mistaken for an omission.

- **Dates.** Effort is LOC; wall-clock appears only where it is machine time with a
  measurement behind it (`agent-team` plugin, `plan.md`).
- **Detail past v1.** Deliberate — see *After v1*.
- **Agent prompts.** Task briefs are written to be close to a prompt and generated from at
  launch, because embedded prompts go stale as tasks move.
- **A test plan separate from `08`.** Validation is `08`; this document schedules it.
- **Upstreaming to ATOM's `main`.** Out of scope until the project agrees a milestone is
  ready; the integration branch is the destination until then.

---

## TODO register

This topic's items only. The consolidated register is [`12_open_items.md`](12_open_items.md).

| # | Item | Why deferred |
|---|---|---|
| ~~T71~~ | ~~Add Wave 4+ detail as Phase 0 and T21 answers arrive~~ — **done by D95**: Waves 4–6 are detailed | — |
| T72 | Decide whether reviewer agents use ATOM's existing `review-pr` skill or a Compass-specific checklist | needs one review cycle to tell |
| T80 | Raise with ATOM's owners: `tests/test_prefix_cache_accuracy.py` has no test function — it is an `argparse` script driving a live server — and `test_kv_connector_scheduler.py` / `test_transfer_engine.py` have been dead since #690. Measured: all three run nothing in **either** gate | not a Compass change; needs the disaggregation and prefix-cache owners |
