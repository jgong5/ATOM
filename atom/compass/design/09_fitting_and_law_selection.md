# ATOM Compass — Design Topic 9: Fitting and Law Selection

**Status:** reviewed and approved, 2026-09-20. Drafted by an AI assistant during a design
interview and reviewed by jgong5 across two review rounds on PR #3. No code has been
written against it yet; implementation follows the execution plan in `16`.

**Depends on:** `07_calibration_toolchain.md` (the measurements being fitted),
`04_model_capture_and_cost_ir.md` (the leaves a law prices).

**Revised 2026-10-14 by the naming record in
[#952](https://github.com/jgong5/ATOM/issues/952):** the fitted step-level law is the step
linear law (`backends/step_linear.py::StepLinearBackend`), its terms `estimated` and
validated only inside the hull of its held-out steps, with its support domain stated
(D54, D58); a treatment Compass assumes is an assumed treatment (D61).

**Revised 2026-10-18 by the owner's
[band ruling on #1489](https://github.com/jgong5/ATOM/issues/1489#issuecomment-6249950252):**
at the op level, `measure ops` records each point's kernel identity, and a leaf query with
no same-kernel bracket is declined by the price list and answered by the leaf's analytical
law, counted (D60).

**Revised 2026-11-03 by [#2716](https://github.com/jgong5/ATOM/issues/2716):** host laws
key the device, the software stack and torch in place of the machine-spec digest, as
`07`'s artifact key table keys them (D54, `07` D41).

**Revised 2026-11-10 by [#2899](https://github.com/jgong5/ATOM/issues/2899):** a run
predicts the host its host laws timed, from any CPU (D54).

**Revised 2026-11-14 by the [Ruling on #3383](https://github.com/jgong5/ATOM/issues/3383#issuecomment-6870431423):** each equation is
divided by its price under the fitted coefficients, not its label, iterated until the
prices settle, and the MAD test reads the same residuals (D53); host laws drop no sample
([Ruling](https://github.com/jgong5/ATOM/issues/3383#issuecomment-6891448532), 2026-11-15; D54, D57).

**Revised 2026-11-24 by [#4050](https://github.com/jgong5/ATOM/issues/4050):** a pipeline
stage's step linear law and host laws price its own work, a part per stage of one entry,
labelled from per-stage trace runs with the handoff in no pass (D54.1).

**Revised 2026-12-03 by the [Ruling on #3945](https://github.com/jgong5/ATOM/issues/3945#issuecomment-7298861551):**
`measure ops` draws an EP decode point's expert ids at the model's measured live reach,
not uniformly (D61.1).

**Revised 2026-12-23 by the [Ruling on #5356](https://github.com/jgong5/ATOM/issues/5356#issuecomment-7972223527):**
the DP group's `all_gatherv` where it runs RCCL, and its `reduce_scatterv`, are keyed by
how the ranks split their rows, a step's read from every rank's rows (D60).

**Revised 2026-12-24 by the [Ruling on #5431](https://github.com/jgong5/ATOM/issues/5431#issuecomment-7981569608) and the [Ruling on #5643](https://github.com/jgong5/ATOM/issues/5643#issuecomment-8019130428):**
`measure ops` draws a decode point's expert ids at the live reach of each routing a
reach table states, EP on or off, a drafter's at a point stating its real rows, at each
rung where that reads nearer the replay than uniform ids, and `fit ops` names the tables
its points drew at (D61.1).

**Revised 2026-12-24 by the [Ruling on #5384](https://github.com/jgong5/ATOM/issues/5384#issuecomment-8037530024):**
a prefill point's target expert ids draw at the live reach of its routing's prefill bin
holding the rows they route, uniformly where none does (D61.1).

**Revised 2026-12-29 by the [Ruling on #5075](https://github.com/jgong5/ATOM/issues/5075#issuecomment-8083495313):**
a DP prefill's block drafter's expert ids draw at its routing's decode bins, every row of
its group's pass taken as real (D61.1).

**Scope.** How measurements become a model: objective, feature construction, outlier
handling, guards, and how a functional form is chosen and shown to be right. This is a
separate concern from the toolchain that produces the data and from the protocol that
judges the result.

**Why it needs its own document.** Nearly every wrong number in the prior effort came from
a fitting decision, not a measurement error — the measurement was usually fine. Four
distinct failures: an objective that weighted by magnitude, a feature computed against the
wrong rectangle, a guard that could not see a hole, and a family validated by a method that
cannot validate families.

---

## D53. Fit relative error, not absolute seconds

### The failure

Ordinary least squares on squared seconds makes a 250 ms sample count roughly **60×** a
32 ms one. The symptom was diagnostic and almost invisible: widening the sweep to cover
decode rungs 32–64 added large prefill samples, dropped the share of sub-1024-token prefill
steps from **17% to 9%**, doubled the median token count to **13,008** — and moved the
512-token prediction from **−13% to −17%**, *against a measurement that did not move*
(32.51 → 32.53 ms).

> **An unweighted fit is a weighted average whose weights are the sample values.** Adding
> evidence in one region degraded prediction in another, which is not something a coverage
> check can catch.

### Decision

**Every equation is divided by its price under the fitted coefficients, and the MAD outlier
test runs on the same relative residuals, a sample's price less its label, over its price.**
The solve divides each equation by its own target first, as this decision first read;
then, until no kept sample's price moves by more than the square root of the float epsilon
of the price it was divided by, it divides each by its price under the vector reached and
solves again. That is iteratively reweighted least squares for a Gamma model with identity
link, so a law prices its samples' mean ([Ruling on #3383](https://github.com/jgong5/ATOM/issues/3383#issuecomment-6870431423), 2026-11-14).

| prefill prediction | absolute fit | relative fit | measured |
|---|---|---|---|
| at 512 tokens | −11.8% | **−5.3%** | 32.53 ms |
| at 2512 tokens | +18.3% | **+3.9%** | 43.78 ms |
| median over 121 rows | 9.51% | **9.03%** | |

**Divided by its label, a fit prices scattered samples low.** One shape's samples at once
and twice a price are priced at 1.2 times it, `sum(1/y) / sum(1/y^2)`, against their mean,
1.5 times. MiniMax-M3 TP4's c=4 tokenizer encode law priced its calibration records' lone
encodes' total 4.2% low with each divided by its label, and 0.9% low with each divided by
its price and none dropped ([#3383](https://github.com/jgong5/ATOM/issues/3383)). A sample priced at no time,
which no equation can be divided by, ends the reweighting, and its residual drops it.

---

## D54. What is fitted separately

**Prefill and decode are separate fits.** Prefill is compute-bound in new tokens; decode is
bandwidth-bound in KV history. Total context is **summed** across the batch, never
averaged.

**Decode is fitted per CUDA-graph rung, with *both* coefficients per rung:**

| decode model | median \|err\| | RMSE | worst region |
|---|---|---|---|
| `[1, batch, total_context]` | 5.04% | 0.4216 ms | −3.7% |
| per-rung intercept, shared slope | 8.09% | 0.3952 ms | −12.6% |
| **per-rung intercept and slope** | **0.93%** | **0.1259 ms** | **−1.3%** |

In place over 2,174 measured decode steps: **0.73% median**, per rung 0.46 / 0.45 / 0.69 /
1.67 / 2.11 / 1.57 / 0.25 / 0.37% for rungs 1 → 64.

### A sign that was wrong, not merely a curve that was

**Decode cost *falls* as batch grows.** At matched total context over 1,662 decode steps:

| batch | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| TP=1 | 3.640 | 3.564 | 3.393 | 3.317 | 3.532 ms |
| TP=2 | 3.636 | 3.563 | 3.403 | 3.351 | 3.310 ms |

Twelve sequences cost *less* per step than one. A model assuming monotone growth in batch
is wrong in direction, not just in magnitude.

### Under TP, DP and EP: one per-rank law per engine config

Owner's DP ruling, 2026-10-01
([#470](https://github.com/jgong5/ATOM/issues/470#issuecomment-5933154215)). The step linear law covers
DP and EP with a **per-rank** law: it prices one rank's step, and the group's device end is
the `max` over ranks (`15` D90).

Under TP the law prices TP rank 0's step at the width its engine config states, the
TP collectives inside it; the other TP ranks charge nothing. A law fitted at TP4 prices a
TP4 run and is refused at any other width, like any other layout field
([#2490](https://github.com/jgong5/ATOM/issues/2490)).

- **Key.** The engine config, the one source of the parallel layout (owner ruling on
  [#973](https://github.com/jgong5/ATOM/issues/973#issuecomment-6210598012), 2026-10-16):
  a law at one layout is no evidence about another (`15` D89), so a run under another
  engine config refuses it, naming each field that differs. A law stating `(dp, ep)`
  is refused, and no store key holding the engine config states `parallel`. Its capture
  ladder reads as the longest among the law's records: a run whose ladder is a non-empty
  prefix of it is served, since a batch pads to one rung under every ladder holding that
  rung, and an eager run's empty ladder matches only an empty one
  ([#3275 Ruling](https://github.com/jgong5/ATOM/issues/3275#issuecomment-6890757114)). The key keeps the ladder as fitted, and the prefix is checked
  where a law meets a run (`backends/step_grid_plan.py::at_ladder`). A fit pools records
  whose ladders are non-empty prefixes of the longest among them and keys the law there
  (`step_grid_plan.py::pooled`): each decode rung's vector takes every record's steps at
  that rung, and a batch a shorter ladder ran eager joins the eager vector. Any other
  ladder refuses, naming it. The engine config
  states ATOM's prefill token-graph buckets only off ATOM's default, which moves, so a run
  whose runner records them also refuses a law whose engine config states none and whose
  prefill vector (D55) states none or others
  ([#2862 Ruling](https://github.com/jgong5/ATOM/issues/2862#issuecomment-6785244480)).
- **Features.** The rank's own batch features (D55), plus two the group decides: the
  DP-unified rung every rank shares, settled by `ForwardMode.decide`, and the MoE row
  count, which the MoE terms read alone. That count is `T_moe` (`BatchView.moe_routed_rows`)
  with EP on or off: with EP off the rows the group's MoE gather carries, with EP on the
  rows the group dispatches to MORI (`15` D90).
- **The capture.** Full-engine steps on a real deployment at the law's layout,
  logging per forward each rank's batch features and the MoE row count beside the
  measured step seconds. Under DP-attention the local segment runs at TP 1, as in the
  TP1-only full-engine calibration of `07` D38; with EP off the MoE segment does not,
  since `flatten_tp_across_dp` shards every expert `dp` ways; with EP on it does, each
  rank running its own experts whole on the rows MORI delivers.
- **The fit: line-searched alternating max-affine regression.** The ranks wait for each
  other inside the forward, so a rank's measured step is the group's step and its own
  cost is never seen: the observation is `y = max_r f(x_r)`. The fit minimises
  `F(c) = sum_i ((max_r x_ir.c - y_i) / s_i)^2`, each equation divided by its scale
  `s_i`, its label in the first round and its price under the vector reached after it
  (D53), under non-negative coefficients. It starts from the fit on every rank's row and, per
  feature that differs between some step's ranks, from that feature's axis scaled to the
  labels ([#3042](https://github.com/jgong5/ATOM/issues/3042): the fit on every rank's
  row alone settles in a local minimum on a real DP record). Each start runs the first
  round with every step kept; the lowest `F` goes on, and its start is recorded. Each pass
  assigns each step to the rank with the largest prediction under the current
  coefficients and refits the one law on the assigned ranks' features: a Gauss-Newton
  step on `F`. A backtracking line search halves the step until `F` falls, so `F` falls
  on every pass and the passes cannot cycle. They end settled, the refit assigning
  each step the rank it was fitted on, or at a tie between ranks, when no step larger
  than a numerical tolerance (the square root of the float epsilon, on the relative
  prices) lowers `F`. Each kept step's scale then becomes its price and the passes rerun,
  until no price moves (D53); `F` falls on every pass at one scale. MAD drops are its
  outer loop. A fit whose passes reach
  `step_linear_fit.FIT_PASSES`, over every round, ends there with stop `limit` and keeps
  the vector it reached, the lowest `F` it found at its scale, since `F` falls every pass
  ([Ruling on #3043](https://github.com/jgong5/ATOM/pull/3043#issuecomment-6841006184),
  2026-11-13, in place of refusing the fit): a start whose first round reaches the limit
  still competes on `F`, and a winner at the limit runs none of the MAD rounds left.
  This is the least-squares partition heuristic for max-affine fitting (Magnani and Boyd,
  2009), with the ranks in place of the affine pieces and one coefficient vector shared
  by all of them, damped so that it descends; it ends at the iteration limit as theirs
  does, with the best fit found.
- **Each vector on the rows it prices.** Owner's decision on
  [#2904](https://github.com/jgong5/ATOM/issues/2904), 2026-11-06: a DP vector is solved,
  chosen among forms, held out, hulled and warm-cut on the rows it prices itself, the
  rank `priced_rank` picks under it. One entry, `step_linear_fit._fit_form`, fits a form
  and returns its vector with those rows. It fits each form a decode rung weighs, no MoE
  column, a column or a `rowmod(k)`, each of its held-out folds and each `rowmod` shuffle;
  a fold prices a held-out step as the max over its ranks under the fold's vector, and the
  form adopted is the rung's vector.

### The label: device time per step kind, and the host laws beside it

**Replaced in part by [`18`](18_pass_record_and_host_paced_time.md) D107**: one pass
record and one rule take the place of this section's decode cuts (the launch-exposed
cut, the MTP decode label without its gap, the `propose` label's host-paced cut and the
trace-run decode cut) and restate *Traced prefill*'s gap rule per kernel. That rule's
cap is the rank's median queued gap, and [#3312](https://github.com/jgong5/ATOM/issues/3312)
([PR #3357](https://github.com/jgong5/ATOM/pull/3357)) leaves gaps of one rounding step,
2 ns or less, out of the median: on #2415's trace run it moves from 0.98 ns to 8.12 us.
*Traced prefill*'s "the capped gaps added none of a host-paced final's busy time" was
read at a cap of 0.001 us ([#2072](https://github.com/jgong5/ATOM/issues/2072#issuecomment-6387348851));
at #3312's cap an output prefill's target on #2415's run gains 1.35 ms at p50
([PR #3357's review](https://github.com/jgong5/ATOM/pull/3357#issuecomment-6844685877)).
The code applies the rules below, the cap as `parity.busy.busy` takes it, until the
implementation `18`'s *Summary* cuts lands, and that implementation rewrites them here.

Owner ruling on [#815](https://github.com/jgong5/ATOM/issues/815), 2026-10-11, superseding
ruling 2 of
[#627's 2026-10-10 plan](https://github.com/jgong5/ATOM/issues/627#issuecomment-6096543740).
That ruling labelled a step with its period, from one forward's host entry to the next,
with host gaps in the intercepts. A pure middle chunk's device tail then lands in the next
step's period: about +4% after idle and -8% after a pure middle chunk, at c1 and c4
(#801). That label and the law fitted under it are retired
([#845](https://github.com/jgong5/ATOM/issues/845)): a record without device windows has
no label, and the fit and the cost check refuse it.

**The step linear law's label is one forward's device time**, built from the window from a device
event at `run_model` entry to one at the forward's exit (`01` D4, *Measured, not hooked*),
and the device gap, from the previous forward's exit event to this forward's entry event.
Owner ruling on [#843](https://github.com/jgong5/ATOM/issues/843#issuecomment-6116328961),
2026-10-12, sets it per step kind:

| step kind | label | cut |
|---|---|---|
| decode | device gap + busy window | launch-exposed |
| output prefill, middle chunk | a trace run's busy time, per pass | no trace run |

- **Decode.** The gap is device work between forwards that no other term carries; leaving
  it out charged decode about 0.29% short on #824's c=1 record (#841). A forward whose
  device start precedes its host launch end is cut as launch-exposed and counted apart: a
  launch event that finds the device idle completes on enqueue, so the cut also keeps
  device idle out of the gap.
- **Prefill and middle chunks.** No gap: after an idle engine the gap holds the idle time.
  No launch-exposed cut: under an eager launch the device starts the first kernel while the host still
  launches the rest, so device start precedes launch end on every eager forward, and the
  cut would leave prefill unpriced.
- **Traced prefill.** Owner ruling on
  [#2072](https://github.com/jgong5/ATOM/issues/2072#issuecomment-6380112358), 2026-10-24,
  replacing [#1983](https://github.com/jgong5/ATOM/issues/1983)'s interim cut of
  host-paced prefills: a window holds the device's idle between launches the host paced,
  so every prefill pass, target and draft, is labelled with busy time from a **trace run**,
  a second run of the record's recipe and client under ATOM's kineto profiler on every TP
  rank, without Python stacks (`07` D38, Phase 1c). Per forward and pass, split at
  `forward_done_event`, busy time is the union of the pass's kernels plus each gap before
  one of them: whole where that kernel was already queued when the gap opened, else capped
  at the trace's median such queued gap. Copies on ATOM's copy stream, the stream that runs
  no kernel, are left out: the host waits for them and no kernel does, and `01` keeps the
  copy stream off the timeline
  ([Ruling](https://github.com/jgong5/ATOM/pull/2086#issuecomment-6707000151)). A TP
  collective, the target's or the drafter's, counts from its last rank's start, and each
  pass's busy time is its largest over the ranks. Every rank is profiled throughout and
  none pauses
  ([Ruling](https://github.com/jgong5/ATOM/pull/2086#issuecomment-6702728444)): on
  crsuse2-m2m-v3-005 a pause ran `hipDeviceSynchronize` on its rank, and the peer waited
  about 107 ms at the drafter's step-begin fence. kineto's ROCm tracer keeps at most
  `ROCTRACER_MAX_EVENTS` rows a process and drops the rest unmarked: at its default of
  5,000,000 every rank of a 300 s V4.1-Flash TP4 trace run stopped recording launches
  and kernels about 150 s in. The driver sets it to its largest, and a trace that lacks a
  forward's device rows refuses ([#3106](https://github.com/jgong5/ATOM/issues/3106)).
  With both ranks profiled the draft-KV
  concatenation runs about 6% long; drafter labels keep that, and
  [#2945](https://github.com/jgong5/ATOM/issues/2945) finds its cause. A traced kernel
  queued behind another and shorter than the profiler's floor, the spec's
  `device.profiler_floor_s` (`05`), runs to that floor, which held drafter labels 5 to 11%
  over unprofiled time ([Ruling](https://github.com/jgong5/ATOM/pull/2086#issuecomment-6460474362)).
  `fit steps --ops` takes it out ([#2415](https://github.com/jgong5/ATOM/issues/2415)): each
  drafter kernel recorded under twice the floor loses its recorded length, up to the floor,
  less its own, the `warm_ns` of the `measure ops` points that launch it alone, found by its
  name and grid, or, replayed from a graph and so gridless, by its name at its pass's shape.
  A kernel no point gives alone, as one launched beside others, keeps its recorded
  length, named in the fit's report.
  No cut, threshold or interval. The
  prefill device law fits from trace runs only, and a fit given none names its prefill
  vector unfitted; a trace run's decodes and host segments are profiled, so it gives no
  decode or host label, and an ordinary record fits the decode and host laws. A trace run
  under DP refuses; under pipeline stages each stage is reduced on its own (D54.1).
  Checked-in laws keep their labels until refitted, and a refit needs a trace run. A DP
  law's prefill vector keeps its window labels at a refit, its provenance naming them and the tree it was fitted at, until [#3010](https://github.com/jgong5/ATOM/issues/3010)
  gives DP ranks a trace run ([Ruling](https://github.com/jgong5/ATOM/issues/2853#issuecomment-6717057158)).
  On Run 4B's TP0 trace the busy time of device-paced forwards sat within 0.6%
  of the window per target pass and the final's draft at +2.3%, where copy-stream copies
  ran past the window's last event; the capped gaps added none of a host-paced final's
  busy time ([#2072](https://github.com/jgong5/ATOM/issues/2072#issuecomment-6387348851)).
- **Profiler check.** A measurement run by hand, which no fit, trace run or record
  computes: a law fitted on ordinary records prices a trace run's busy time on the
  forwards no kernel of which waited on its launch, per kind and pass, so a pass the
  profiler slows reads apart. An ordinary record's prefill is cut `untraced`, so that law
  is fitted on its windows, which hold the idle of the forwards the host paced. It is run
  when the profiler setup, the machine or the model changes, or when a cell's prefill
  grade misses; it refuses nothing, and that grade
  ([#3028](https://github.com/jgong5/ATOM/issues/3028)) is the gate on trace-run prefill
  labels ([Ruling](https://github.com/jgong5/ATOM/issues/3029#issuecomment-6849552961)). A
  measurement names the windows its law was fitted on. On Run 4B, traced with Python
  stacks, the final's draft read 9% over such a law, its target within 1%. On #2086's two
  DeepSeek-V4.1-Flash DSpark5 TP2 trace runs on crsuse2-m2m-v3-005, a law fitted on the
  ordinary records' windows less the host-paced ones priced the finals' after-event draft
  12.9% under busy time at p50, their propose pass 9.2% under and their draft-KV pass 5.6%
  under, their target 3.1% over and the middles within 0.5%
  ([#2086](https://github.com/jgong5/ATOM/pull/2086#issuecomment-6707575848)).

The R1 wait's exit, a host time at which a known device event has completed, anchors the
host and device clocks to each other. With MTP the label splits at
`forward_done_event` into target and draft
([#829](https://github.com/jgong5/ATOM/issues/829)). A decode's draft-KV pass runs
before that event, so its target label holds it; the draft law's `draft_kv` vector
prices it on `[1, seqs]` among the target's terms, and the target's vectors fit the rest
([#2080](https://github.com/jgong5/ATOM/issues/2080)). An output prefill's pass runs
before it too: its target label holds it, and the draft law's prefill vector, which
prices a middle chunk's pass as draft, prices it among the target's terms, as the
draft law's `output_prefill_kv` states; the output prefill's draft label, all after
the event, fits the `propose` vector ([#2100](https://github.com/jgong5/ATOM/issues/2100)).
A P/D producer's DSpark drafter writes its context K/V and proposes nothing
(`Drafter.context_kv_only`), so on a record with draft-KV passes and no `propose` pass
nothing past the event is draft: an output prefill's target label is its whole window
and it states no draft label, a middle chunk's target label is its window less its pass
and its draft label that pass alone, and the draft law's prefill vector is fitted on
every forward's pass
([#4666](https://github.com/jgong5/ATOM/issues/4666)).
The pass replays one draft graph at any prefill length, yet on the DeepSeek-V4.1-Flash
DSpark TP4 records its window ran about three times as long when the device reached it a
few milliseconds behind the host's return from the R1 wait, where the host queues it, as
when the device ran further behind, after a long prefill or a middle chunk
([#2492](https://github.com/jgong5/ATOM/issues/2492)). That extra window is host time
([Ruling](https://github.com/jgong5/ATOM/pull/2086#issuecomment-6684001197), 2026-11-06):
a trace run's busy time leaves it out, so the propose labels fit one `propose` vector, and
one unsplit law priced trace runs A and B's host-paced propose busy within 2.4%. The
recurrence starts the draft no earlier than the forward's exit, before which the host
queues it (`01` D4, [#2917](https://github.com/jgong5/ATOM/issues/2917)). On an ordinary
record a decode's draft label, its `propose` pass, is cut where the device reached the
pass, placed on the host clock by the lead, before the host's draft copy wait began: the
host queues the pass just before that wait, so the window may hold the device's wait for
it.

**Host laws** price the host segments of `01` D4: `E`, `W_pre`, `W_launch` and
`W_post`, each linear in `(1, tokens, seqs)`, fitted separately for decode, output
prefill and pure middle chunk. A pure middle chunk returns from `ModelRunner.forward`
before `postprocess`: no sampler launch, no output and no R1 wait, so a prefill law that
mixed the two would misprice both. Its `W_post` is zero and not fitted. On a record
that stamps the MTP status wait, an output forward's `W_pre` ends at that wait and a
further law, `W_inputs`, is fitted from it to the launch
([#829](https://github.com/jgong5/ATOM/issues/829)). A forward that waits after its
launch, as MiniMax-M3.1's and DeepSeek-V4.1's DSpark output prefills do, has its `W_pre`
run to the launch and its `W_inputs` and `L_mtp` labelled 0; a segment whose every label
is 0 fits a zero law, so a run prices it at no time rather than refusing the forward
([#4253](https://github.com/jgong5/ATOM/issues/4253),
[#4615](https://github.com/jgong5/ATOM/issues/4615)). On an output forward whose line
states no `blocked_ns`, that wait also leaves its `W_launch` label: it waits for the
previous output forward's `forward_done_event`, and a run's exit waits for that
forward's target end after the launch (`01` D4's R1), so the label would charge it
twice ([#4682](https://github.com/jgong5/ATOM/issues/4682)). The host work after it,
about 1 ms on cell T's record, then runs before the release in a run. `L_mtp`, `01` D4's status copy
latency, is fitted from the previous output forward's `forward_done_event`, placed on
the host clock by the lead, to the wait's return, on each forward whose wait began
before the event and before its launch. The lead places the event no later than it ran,
so the label bounds the latency from above
([#2080](https://github.com/jgong5/ATOM/issues/2080)). The clocks
drift apart, about 1 ms in 30 minutes on the MI455 records, so a forward's lead is the
largest launch bound moved along the tightest recent status-wait returns, leaving out any
launch bound above them, which only a stalled entry stamp or drift faster than the recent
returns follow reaches; it keeps the bound while the fastest status copy holds still
([#3096](https://github.com/jgong5/ATOM/issues/3096)).
A launch bound reads the host clock once the launch's event exists and just before its
record, so no stall after the read lifts the bound and the event's creation does not
lower it; a record without that stamp reads the launch's entry, after the event
([#3133](https://github.com/jgong5/ATOM/issues/3133)).
On a record that stamps the engine's input pulls (`dp<r>.pulls.jsonl`), every kind also
fits `E_out`, from a forward's exit to the pull after it, and `E` runs from that pull to
the next entry ([#1480](https://github.com/jgong5/ATOM/issues/1480)).
A record whose engine wrote each stamp as it came holds in its `E` the loop's own write
of the pull stamp, which no unrecorded run makes. On the DeepSeek-V4.1-Flash DSpark TP4
records kept on NFS it blocked about 1 ms in most forwards after one that put an output,
and in none after one that put none, such as an output prefill after a middle chunk or
an idle engine, so their `E` laws charge it to every forward; records taken since hold
their stamps until the engine stops (`01` D4, *Measured, not hooked*;
[#2726](https://github.com/jgong5/ATOM/issues/2726)).
Under DP, `E` runs from the latest pull over the group before the same forward, as `01`
D4 places it ([#1893](https://github.com/jgong5/ATOM/issues/1893)).
On a record that stamps its engine's offload load-wait holds (`dp<r>.holds.jsonl`), each
rank's `E` leaves out its own holds, which run ahead of `schedule()` and which a
simulated run prices on its own clock; a peer's wait for the holding rank stays in its
`W_pre` ([#4665](https://github.com/jgong5/ATOM/issues/4665)).
The first time ATOM's scheduler schedules a request, a prefill row, it allocates the whole
prompt inside `schedule()`: it walks the prefix-cache hit and takes a fresh block for
each block past it. So a forward that admits requests carries their admission in its
`E`, which grows with their prompts, and its kind's `E` law is fitted without it. A
further law, `admit`, linear in `(admits, uncached, cached)`, 1 for a forward that
admits and its requests' tokens past the hit and within it, prices what those forwards' `E`
spends beyond their kind's law, pooled over every kind: one scheduler admits for all
of them. On the DeepSeek-V4.1-Flash DSpark TP4 records the admission ran about 26 ns a
token past the hit and 10 ns a token within it, all of it `schedule()`'s CPU time
([#2620](https://github.com/jgong5/ATOM/issues/2620)). A further request in the same
forward adds its tokens and about 0.13 ms, against 0.66 ms for the first, in a probed
simulated run; the records hold too few such forwards to fit that part, so it is left
unpriced ([#2705](https://github.com/jgong5/ATOM/issues/2705)). Records with too few admitting
forwards fit no `admit`, and a run refuses a forward that admits a request; an
entry fitted before `admit` existed, whose `E` laws hold the admissions, charges
none apart.
They use the step linear law's solver, D53's relative error, with D57's report and D58's hull,
and drop no sample: a host term slowed by an idle CPU keeps that sample (principle 11),
which a MAD test cannot tell from scatter ([Ruling on #3383](https://github.com/jgong5/ATOM/issues/3383#issuecomment-6891448532)). The
JIT cut below keeps its MAD test. An
`E` sample whose gap spans an idle engine is cut as idle and counted apart.
`W_launch` is the host's launch time: its wall time less the launch thread's time inside
HIP's blocking calls, the stream, event and device synchronizes and the synchronous copies
and frees, which a recording real runner reads from a rocprofiler-sdk tool at the launch's
entry and at the token copy wait's (`parity/blocked.py`). Inside a launch ATOM blocks only
where it departs from its design, which is filed under `atom-issue` with its residual, as
DeepSeek-V4-Pro's TBO split reading its KV total off the device is
([#2413](https://github.com/jgong5/ATOM/issues/2413),
[#2984](https://github.com/jgong5/ATOM/issues/2984)). A launch that waits for HIP queue
space, or on an async copy from pageable memory, stays in the label
([#3071](https://github.com/jgong5/ATOM/issues/3071)). A record without the stamp labels
`W_launch` by its wall time, and the fit's report names it
([Ruling on #2980](https://github.com/jgong5/ATOM/issues/2980#issuecomment-6729555447)).
A forward whose `W_launch` its kind's JIT solve, with D57's MAD drops, drops above the law paid a first-use JIT
compile, on a decode only past five times its price, since a decode's launch
of a millisecond or so drops on host noise. It and the forward after it, whose period
takes up the stall, are left out of every host law, and the fit lists them per run. The
recurrence's priced grade charges both and grades neither, and reports their count and
the time their charges leave out: a compile is cold-start cost, measured and reported as
D62 treats leading warmth, never charged
([#1983](https://github.com/jgong5/ATOM/issues/1983)).
A model whose launch takes another path from step to step, a graph replayed or run eagerly,
a batch split into micro-batches or not, names those paths as features of its launch provider (`backends/launch_features.py`), keyed
by architecture; a model without one fits as above. A recording real runner writes the
provider's `observe` on each line and the graph sets ATOM recorded in its key's engine
config; the fit refuses a step the provider `predict`s otherwise, and offers each host law
each feature as a column under D55's MoE-column rule, a feature at a time while it lowers
the held-out error, with every feature a column of the JIT cut's solve. That error takes each
held-out record's p50 per launch path, its launches of one value of every feature, weighted by
its launches: one p50 over all of a record's launches is its commonest path's, which a column
a rarer path needs barely moves ([#3088](https://github.com/jgong5/ATOM/issues/3088)). A run prices an
adopted column from `predict` under the graph sets its host laws' key states, a simulated
runner recording none, and refuses a column whose feature the provider lacks
([Ruling on #2958](https://github.com/jgong5/ATOM/issues/2958#issuecomment-6729555201)).
DeepSeek-V4.1's provider (`launch_features.DeepseekV41`) declares an eager body and an eager
decoder tail. On four records of [#2218](https://github.com/jgong5/ATOM/issues/2218)'s TP2
DSpark recipe with prefill token graphs to 3072 tokens, an output prefill's launch ran 11 ms at
p50 with both replayed, 43 ms with an eager body, 55 ms with an eager tail and 91 ms with both;
the fit adopted both columns, at 32 and 43 ms ([#2958](https://github.com/jgong5/ATOM/issues/2958)).
DeepSeek-V4's provider (`launch_features.DeepseekV4`) declares a split launch: a step its
data-parallel group splits for two-batch overlap launches each micro-batch in turn through
ATOM's `UBatchWrapper`, unless it is a decode replaying a graph recorded split. On
[#3069](https://github.com/jgong5/ATOM/issues/3069)'s DPA8 c=256 record a split middle chunk of
16k tokens or more launched in 357 ms at p50, its blocked time left out, against 140 ms for a
plain one, and the JIT cut named all 2,448 split launches. Fitted with a second run of the recipe
whose lines carry the provider's `observe`, that record's `launch` restated from each line's
split, the cut names 0.3% of split middle chunks against 0.5% of plain ones, the middle chunk
and output prefill laws adopt the column at 193 and 197 ms, and a split middle chunk is priced
6.1% low at p50 ([#3114](https://github.com/jgong5/ATOM/issues/3114)).

- **Key:** the host CPU they timed, the `atom` source digest, the model, the engine
  config, the device, the software stack and torch (`07` D41). A mismatch refuses, save a
  run's capture ladder that is a non-empty prefix of the key's, as for the step linear law,
  whose fit pools records the same way; the graph sets a key states must agree. Nor does
  the host CPU refuse: a run takes it from the laws it prices by and predicts that host from
  any CPU, since the CPU it runs on moves only its wall time, never a predicted second
  (`01` D4). Keyed by the CPU it ran on, a run refused every CPU but the one its laws
  timed: on 2026-11-10, the Intel Xeon Platinum 8480C for the shipped Qwen3.8-27B TP1
  MI308X law and the AMD EPYC 9575F for the DeepSeek-V4-Pro laws. `compass advice`'s reuse
  check (`19` D112, requirement 1) takes the host CPU from the laws too, where it refused
  another (`atom/compass/drive/reuse.py::_judged`, `19` D109). There is no transfer
  mode: a prediction for another host needs that host's records, and the MI455 projection
  prices no host floor (`08` D50.2).
- **Home:** beside the step linear law; the entry also holds the tokenizer and HTTP
  intake terms (`05` D25), which the machine spec no longer states.
- **Use:** the runner composes them with any backend's device time by `01` D4's
  recurrence; no backend adds them to its own price.

---

## D54.1. A step linear law of a pipeline stage

Decided 2026-11-24 by [#4050](https://github.com/jgong5/ATOM/issues/4050), for the
development template's PP4 x TP1 prefill, whose law `19` D116 calibrates anew. It answers
[#3030](https://github.com/jgong5/ATOM/issues/3030)'s questions and narrows `07` T129.

### Problem

No step linear law prices or is fitted for a pipeline stage. `_group_step_seconds`
(`atom/compass/runner/overrides.py`) refuses a stage whose backend states no `stage_share`,
and only the step stub states one. `atom/compass/fit/samples.py::_record` reads stage 0
alone, its `dp<r>.jsonl`, where stage `k` above 0 writes `pp<k>.dp<r>.jsonl` (`parity`).
`atom/compass/drive/record.py::refuse_trace` refuses a trace run under stages and
`parity/busy.py::_ranks` reduces only `rank_<r>` traces, so a stage has no prefill label
(D54, *Traced prefill*). `atom/compass/run/step_grid.py::keyed` states no pipeline field, so
a PP4 law and a one-stage law of one model and width share an engine config.

### Decision

1. **A stage's law prices its own device work**: its layers, stage 0's embedding, the last
   stage's head, sampler and drafter. Its handoff, the receive of its input and the send
   of its output, is `15` D91's, priced on the carriers with the waits through `pp_data`
   and `pp_ack`. Basis: `atom/compass/parity/recurrence.py::_charged` charges a later
   stage its target less `d_recv_ns`, and `18` D107 leaves that receive wait out of its
   target. Rejected: the stage's whole window, which the run would charge the handoff
   again and which carries a neighbour's pace: the receive waits for the stage before,
   and `commit_pp_send_work` holds the stream until the next stage takes the last send.
2. **One law per stage, fitted on that stage's steps.** The stages differ past their layer
   count: `ModelRunner.__init__` builds the drafter on the last stage alone, only the first
   embeds, and a stage holding DSpark taps packs them into its send
   (`ModelRunner.run_model`, `PP_AUX_KEY`). Rejected: one law scaled per stage by its
   layer share, as `stage_share` prices the stub (*Simpler alternative*).
3. **Prefill labels from trace runs, each stage reduced on its own.** `compass record
   --trace` admits pipeline stages and still refuses DP
   ([#3010](https://github.com/jgong5/ATOM/issues/3010)). ATOM names stage `k`'s traces
   `pp<k>_rank_<r>` (`ModelRunner.__init__`) and starts the profiler on every stage
   (`atom/model_engine/engine_core_mgr.py::CoreManager._utility_phases`); `parity.busy`
   reduces each stage's ranks against that stage's lines into busy lines beside them,
   `pp<k>.dp0.busy.jsonl` above stage 0, which `step_labels._read` joins. Within a stage, collectives align and a
   pass takes its largest rank, as now. Basis: *Traced prefill*'s rulings, and the recipe's
   prefill runs `--enforce-eager`, where the host paces launches. Rejected: each stage's
   window less its receive under `COMPASS_PREFILL_LABEL=record`
   (`step_labels.PREFILL_LABEL_ENV`): it holds the idle the host paced, and its `paced`
   cut drops the eager forwards that do.
4. **The handoff counts in no pass.** The recorder opens a range of its own around a
   stage's receive and around its send, as around a drafter pass
   (`atom/compass/parity/__init__.py::StepRecording._draft_pass`). The reducer puts the
   kernels launched inside them in no pass, ends no pass at them, and counts no gap over
   the receive's device span, its first kernel's start to its last one's end: a kernel the
   host queued behind the receive would count its wait whole (`parity/busy.py::_walk`).
   The recorder also records a device event at the send's start, `d_send_ns`, so a
   sending stage's window less its handoff is `d_send_ns - d_recv_ns`. Rejected: handoff
   kernels told by name: `busy.COLLECTIVE` matches `nccl`, which RCCL's TP collectives
   share, and nothing in the tree pins RCCL's point-to-point kernel names.
5. **The last stage's draft.** Only the last stage's law holds a draft law, labelled from
   its busy lines as on one stage; the taps the earlier stages relay ride the handoff,
   which `runner/overrides.py::PipelineFrames._pp_output` sizes. `_group_step_seconds`
   asks for draft terms on the last stage alone. Basis: `ModelRunner.__init__` builds the
   drafter only where `get_pp_group().is_last_rank`. Rejected: a draft part on every
   stage, a drafter priced where none runs.
6. **Host laws per stage**, fitted on each stage's lines in the untraced records, a
   pipeline's stages labelled together: a stage's `E` runs from its release, the head's at
   the last stage's exit of the forward whose ack it waits for, a later stage's at the
   head's call, as `parity/recurrence.py::pipeline` derives them, and a later stage's
   `W_recv` is fitted as `fit host` fits it now. Basis: `01` D4 refuses a later stage
   whose law lacks `W_recv`, and a pipeline's record stamps no input pull
   (`atom/compass/run/__init__.py::engine`), so `E` from the previous exit holds a later
   stage's wait for the head's metadata, a channel the run prices. Rejected: the head's
   host laws on every stage, which lack `W_recv` and carry scheduling no later stage runs.
7. **One entry per pipeline, a part per stage.** A pipeline's `step_linear_law` and
   `host_laws` are one entry each at the configuration's key, each stage's vectors with
   their held-out figures, or its host laws, under `stages` in stage order; the platform,
   engine config, provenance, `records_atom` and the frontend's tokenizer, intake and hop
   terms stay at the top, once. `run/__init__.py::runner` builds the backend from the part
   at its `pipeline_parallel_rank` and `HostDeviceRecurrence` from the host part there;
   the backend states the stage it prices, which `_group_step_seconds` admits as it admits
   `stage_share`. The reuse check holds each stage's figures to `19` D112's gate
   (`atom/compass/drive/reuse.py::_judged`). Basis: a configuration's memory readings are
   one entry, a member per rank with its stage among the coordinates
   (`run/memory.py::coords`), and `19` D113 borrows a 1P1D side at one key. Rejected: an
   entry per stage, the stage in its key: the readings' key would part from the laws', the
   frontend's terms would be fitted once a stage, and a side's reuse verdict would span a
   key a stage.
8. **The key.** Above one stage `keyed` states `pipeline_parallel_size` and each stage's
   layer span as `get_pp_indices` gives it, never re-derived (`15` D91 Q4); one stage
   states neither, so no key moves. The memory readings' key reads `keyed`, so a
   pipeline's readings key apart too. Rejected: `VLLM_PP_LAYER_PARTITION` among the keyed
   variables, which keys the override, not the split: the default split and an equal
   override would key apart.
9. **The record list, and a stage's decode.** `19` D113's list is unchanged: a prefill
   above one stage takes D113's trace runs, which `drive/lacking.py::calibration` plans
   wherever `refuse_trace` passes, and a 1P1D producer schedules no decode rung
   (`lacking.uncovered_rungs`). A stage's decode is not designed: the fit cuts a pipeline
   stage's decode step as `pipelined`, and `calibration` prints no command for a server
   above one stage that decodes, naming `07` T129. Basis: `run/__init__.py::frontend`
   refuses a pipelined decode side, and a stage's decode window holds the last send's
   stream hold and its wait for the stage before, which no rule parts. Rejected: designed
   prefill at a stage (`07` D119): `EngineCore.__init__` builds no PrefillDelayer above
   one stage, so a point's rows are not one batch (`07` T105).
10. **The label check.** One trace run of the template's prefill at c=16 on a pit2 MI355X
    node, under a gpool lease: per stage, on the forwards no kernel of which waited on its
    launch, the target's busy time against its window less its handoff (`d_send_ns -
    d_recv_ns` on a sending stage, its target window less `d_recv_ns` on the last), p10
    and p90 within 2%, the pipeline gate's band (`parity/recurrence.py::STEP_BAND`). A
    miss goes to the owner. Basis: *Traced prefill*, where device-paced busy time sat
    within 0.6% of its window ([#2072](https://github.com/jgong5/ATOM/issues/2072)).
    Rejected: the stage laws' held-out figures alone: a label holding a handoff wait fits
    and folds as well as one without.

### Scenarios

A's calibration, its prefill side (`19` D116, step 3), into one store:

```
 deploy.sh record, each RECORD (calibrate.sh, #4053); the prefill PP4 x TP1
   rung records     prefill untraced: dp0.jsonl, pp1..pp3.dp0.jsonl
   trace 16, 4      prefill --trace, every stage profiled
                      trace/pp<k>_rank_0 -> busy per stage, handoff in no pass
                      -> pp<k>.dp0.busy.jsonl beside its lines
 fit steps          per stage: prefill vector on trace 16 and 4, each folded
                    stage 3 also: its draft law
 fit host           per stage: the rung records' lines, E from its release,
                    W_recv on stages 1 to 3
   -> one step_linear_law, one host_laws at A's key (PP 4, spans 0-16 16-32
      32-48 48-60), each with stages[0..3]
 compass advice     reuse check: every stage's figures within 5% -> reuse
```

A simulated A prefill, once #4049 and #4051 land:

```
 engine-P-pp<k>: runner() -> StepLinearBackend(law.stages[k]),
                             HostDeviceRecurrence(host.stages[k], stage (k, 4))
   _group_step_seconds: a stage priced; draft terms asked of pp3 alone
   pp<k> -> pp<k+1>: pp_data and pp_ack, each send on its carriers (15 D91)
```

The label check, on #4047's merge:

```
 pit2-p03-gXX, a gpool lease of the node; deploy.sh record, prefill --trace,
   c=16, 120 s
   per stage, forwards no kernel of which waited on its launch:
     busy target  vs  d_send_ns - d_recv_ns (stages 0-2), target - d_recv_ns (3)
     p10 and p90 within 2% -> the labels hold; a miss -> the owner
```

A server above one stage that decodes:

```
 compass advice   lacking: no calibrate.sh command, a stage's decode is not
                  fitted (07 T129)
 fit steps        its decode steps cut `pipelined`; prefill fitted as above
```

### Simpler alternative

One law fitted at one stage and priced per stage by its layer share, as `stage_share`
prices the stub: no stage records, no trace run under stages, no new law shape. It fails
the requirement: the recipe's prefill runs only at PP4 x TP1, so such a law comes from
another engine config, every term `declared` (README glossary), and a layer share prices
neither the last stage's head, sampler and drafter nor the first's embedding. The next
simplest, window labels per stage, fails *Traced prefill*'s rulings (decision 3).

### Low confidence

None. Decision 10's check measures whether the labels hold; no decision waits on it.

### Dependencies

No spike and no sync issue. The recipe's ATOM is
[#4047](https://github.com/jgong5/ATOM/issues/4047)'s merge, which the label check waits for;
a simulated A prefill also waits for [#4049](https://github.com/jgong5/ATOM/issues/4049) (a
drafter on a pipeline) and
[#4051](https://github.com/jgong5/ATOM/issues/4051) (the Store under one).

### Summary

**Deliverable.** A pipeline stage's step linear law and host laws: its own work, a part
per stage of one entry, labelled from per-stage trace runs with the handoff in no pass.
**Not in scope:** a stage's decode and designed load at a stage (`07` T129); DP trace runs
(#3010); a stage at TP above 1 under ATOM's PP send all-gather and a step roofline
fallback over a stage, both refused as today (`run/__init__.py::runner`,
`_group_step_seconds`); the Store under a pipeline (#4051).

| Issue | Where | Change | Named result |
|---|---|---|---|
| [#4066](https://github.com/jgong5/ATOM/issues/4066) | `drive/record.py`, `parity/__init__.py`, `parity/busy.py` | `--trace` under stages; the handoff's ranges and `d_send_ns`; each stage reduced, the handoff in no pass | planted stage traces: each stage's busy lines, a queued kernel behind the receive counting none of its wait |
| [#4067](https://github.com/jgong5/ATOM/issues/4067) | `run/step_grid.py`, `fit/samples.py`, `fit/steps.py`, `backends/step_linear_fit.py`, `backends/step_labels.py` | the key; every stage's samples; one law with `stages`, each folded; a stage's decode cut | a planted PP2 trace pair's law: two parts, the second with its draft |
| [#4068](https://github.com/jgong5/ATOM/issues/4068) | `backends/step_labels.py`, `parity/recurrence.py`, `fit/host.py` | a pipeline's stages labelled together, `E` from its release; host laws with `stages` | a planted PP2 record's host laws: `W_recv` on stage 1, its `E` free of the head's wait |
| [#4069](https://github.com/jgong5/ATOM/issues/4069) | `run/__init__.py`, `runner/overrides.py`, `backends/step_linear.py` | each stage's parts built; the backend states its stage; draft terms on the last stage alone | a simulated PP2 run on a planted law: every step priced, draft on stage 1 alone |
| [#4070](https://github.com/jgong5/ATOM/issues/4070) | `drive/reuse.py`, `drive/lacking.py` | each stage's figures judged; no command for a decoding pipeline | the verdicts on planted laws, one stage past 5% |
| [#4071](https://github.com/jgong5/ATOM/issues/4071) | pit2 [GPU] | decision 10's check | the per-stage table |

**Acceptance.** Each task's named result; decision 10's check within 2% on every stage;
A's prefill law fitted with every stage's held-out figures inside `19` D112's 5% gate, and
reused by `compass advice`.

---

## D55. Feature construction

```
prefill:  [ 1,  tokens,  Σ_req N_Q²,  Σ_req N_Q·(ctx − N_Q) ]
          + history: Σ_req (ctx − N_Q), in `step_linear_fit`'s `history` form
          + padding: b − tokens, where the records state their prefill buckets
decode:   [ 1,  batch,   Σ ctx ]
per rung: [ 1,  Σ ctx,   rung·max(ctx) − Σ ctx ]
          + n or E·(1 − (1 − K/E)^m), on a rung that adopts one (`--moe-routing E,K`),
            m = n with the step's DP dummy forwards counted as one token
          + rowmod(k), on a rung that adopts one (D61)
```

A decode rung may adopt one MoE column over `n`, the real tokens the step's MoE runs on:
the DP group's gathered tokens (`BatchView.moe_tokens`), a rank's own on one rank. The
gather pads every rank to the rung, and a pad row reaches no expert since
[#2340](https://github.com/jgong5/ATOM/pull/2340), and before it only the one expert set
of token 0, so a decode step's MoE work follows the group's real tokens, not the rung. An
uneven spread over the ranks leaves them well below the rung's rows: a 1P1D decode side at
about 11 rows over 8 ranks decodes at rung 4 with 13 real of 32 gathered rows (p50), where
lone decode servers at rung 4 run 26, and a rung-only vector fitted on the lone servers
prices that side 10% high at rung 4 and 14% at rung 8. The candidates are `n` itself,
`moe_tokens`, for the GEMM rows, and `moe_experts`, `X = E·(1 − (1 − K/E)^m)`, the routed
experts `m` tokens reach in expectation, each routed to `K` of `E`
(`work.activated_experts`), for the expert weights read. `m` is `n` with a step's DP dummy
forwards counted as one token: a rank with no work runs one dummy row, token 0 at position
0, which reaches the gate where a pad row does not, and every dummy's row is the same, so
`d` dummies read one token's experts and `m = n − (d − 1)` for `d ≥ 1`. Under a drafter a
dummy runs `mtp_k + 1` rows, and `m` merges one row per dummy until a data-parallel MTP
record tests a MoE column there. A record states
`d` in its ranks' lines (`is_dummy_run`); a simulated step sums it over the DP group's CPU
group, since ATOM's DP sync carries no dummy flag, a dummy reporting one token as a rank
decoding one request does (`BatchView.group_dummies`,
[#2536](https://github.com/jgong5/ATOM/issues/2536)). Nothing assumes decode is memory-
or compute-bound; the data picks. Each of the three forms, no column, `n` and `X`, is fitted
on its own rows (D54) with each record held out of the rung's steps, each held-out step
priced as the max over its ranks, and its held-out error is the magnitude of
each held-out record's p50 error per MoE-token band (the rung's real MoE tokens cut at its
quartiles), averaged with the band's steps as weights, as a host law's columns are graded
per launch path. One p50 over a whole record is its commonest token count's: at cell B's D
rung 16 (384 experts, top-6) `X`, which nearly every expert reached past ~200 group tokens
holds flat, held out nearest by record (0.25% to `n`'s 0.35%) and priced the rung's fullest
steps 2-5% low out of sample, the load the requests that make TPOT p90 decode at
([#3720](https://github.com/jgong5/ATOM/issues/3720)). A rung adopts
the form of smallest held-out error, none on a tie; a rung that adopts neither column keeps
its three columns, and a rung of one record has no held-out error to pick by. No bar vetoes
the pick: a veto counts the records a column pushes out of a bar and none it brings in (at
the crs005 decode law's rung 8, `X` brings 9,442 steps inside its records' own dispersion
and pushes 2,015 out), and a bar read from another machine's law is a rule for one refit
([#2735](https://github.com/jgong5/ATOM/issues/2735#issuecomment-6607642403)).
Two columns at once were tried and refused: on the small
rungs `n` and `X` are nearly collinear, and the non-negative solve kept one of the two at
every rung ([#2493](https://github.com/jgong5/ATOM/issues/2493)). The column is a hull
coordinate, so a step whose `n`, or under `X` whose `m`, falls outside those its rung was
fitted on is priced as an extrapolation (D58). Prefill needs no such column: its gather is variable-length, so
`moe_rows` is its real tokens. An MTP draft law's decode vectors take no MoE column until
a data-parallel MTP record tests it there.

A prefill vector adds `padding`, `b − tokens`, where the records' engine files state the
prefill token-graph buckets their runner recorded, and states those buckets. A record whose
engine file predates that field states them in its host key only where its runner wrote graph
sets there, and the fit reads them there; records stating them nowhere, which may come from a
runner that captured no prefill graph, fit no `padding`, and the law names that under
`unfitted`. Fitted so unseen on #2958's records, the vector priced eager bodies 5 to 7% high
and graph bodies 3 to 7% low ([#3128](https://github.com/jgong5/ATOM/issues/3128)). ATOM replays
a prefill's first layers as a token graph at `b` rows, the smallest bucket holding the
most tokens any rank of the DP group scheduled (`BatchView.group_max_tokens`), and runs
past the largest bucket, on a step the group splits for two-batch overlap, or on one an
attention backend refuses a graph for (`BatchView.group_needs_eager`), eagerly, where
`padding` is 0. On the V4.1-Flash DSpark TP2 trace runs the 2048 bucket cost the
same at 1033 and 1830 tokens, and 0.0114 ms a padded token matches 0.0105 ms a bucket
token. Without the column the law priced one-request output prefills of 1033 to 1314
tokens 13 to 20% low and of 124 to 248 tokens 10 to 19% high; with it, 2.7 to 3.1% low
and −0.2 to +10.5% high. An intercept per bucket carries only the mechanism's mean and
left the first group 4.7 to 11.3% low ([#2976
Ruling](https://github.com/jgong5/ATOM/issues/2976#issuecomment-6730261854)). What the
column leaves is the MoE's content: at like tokens one request's MoE ran 1.2 to 4.2 ms
longer on one run's prompts than on the other's, a residual no shape feature carries. A
data-parallel step stating no `group_max_tokens` is refused; a draft law adds no column.

Two constructions are load-bearing and both were originally wrong.

**1. Attention terms are summed per request**, not computed from batch-collapsed scalars.
Collapsing the batch to `tokens × history` and multiplying was a rank deficiency. ATOM
already computes the correct form: `ScheduledBatch.detailed_sqsq / detailed_sqsk /
detailed_sk` are **Σ N_Q², Σ N_Q·N_KV, Σ N_KV**, produced by `compute_detailed_aggregates`
(`scheduler.py`).

**2. The padding term is the *rung's* rectangle, not the batch's.** `rung·max(ctx) − Σctx`,
**not** `len(ctx)·max(ctx) − Σctx`. Error tracked the ratio between them exactly:

| rung | ratio | error with the wrong rectangle |
|---|---|---|
| 2 | 1.00 | −0.34% |
| 8 | 1.40 | −2.41% |
| 4 | 2.26 | −3.91% |
| **16** | **5.59** | **−22.64%** |

---

## D56. A rank deficiency is not a coverage gap

### The failure, and how it hid

Decode error at rungs 8 and 16 was diagnosed as missing evidence. It was not — it was **a
column of zeros where a feature should be**. Every calibration round ran sequences of one
length, so raggedness was exactly **1.00 in all 2,997 samples**. Filling the *context* gap
moved rung 8 from **−32.6% to −32.1%**. Adding ragged rounds plus the padding feature took
it to **−7.4%**.

### And the second-order trap

> **A wrongly-computed feature reads as an unconstrained one.**

Two rounds of sweep changes were spent on the theory that the padding coefficient was
unconstrained. It was constrained — it was fitted to the wrong number (D55). The symptom
worth remembering: **widening the evidence twice moved rung 16 by 0.07 points.**

### Decision

Before concluding "we need more samples", check the design matrix:

1. **Any feature with no variance in the samples is dropped and its coefficient returned as
   zero**, explicitly, in the fit's description — never silently absorbed into the
   intercept.
2. **Report the condition number and the per-feature variance** with every fit.
3. **If widening the evidence does not move the error, the feature is not unconstrained —
   it is wrong.** That is a diagnostic rule, not a heuristic.

---

## D57. Outliers, and what a fit must report

- **MAD rejection on relative residuals, then refit.** The number dropped is reported in
  the fit's description, never silently. A host law drops none, and the JIT cut keeps
  the test (D54).
- **A fit's description names its provenance** (`07` terminology), its sample count, the
  dropped count, the condition number, and the hull it is valid over.
- **Report an interval or report nothing.** A difference smaller than ~5% needs repeats
  before it means anything, and repeats must be spaced (`08` D45).

---

## D58. Guards: refuse an unseen kind, extrapolate outside the hull

### Refuse rather than fall back

An oracle asked about a step kind it has no samples of **raises**. The prior fallback was
the mean of an empty list — zero — producing *"a confident, precise, entirely fictional
answer"*: a TTFT of **0 ms against a real 7.6 s**.

### The extrapolation guard must see the joint distribution

A per-feature guard **cannot see a hole**. The concrete case: batch 8 was covered (1–16
seen), context ~2,650 was covered (57–41,052 seen), and nothing warned — but the sweep's
batch-8 steps run 1,776–2,288 and then jump to 5,360. *"The query sits in a hole, and the
guard reported it as interpolation."*

This cost **three** iterations to abandon:

1. context bounds hid a gap — rung 8's bounds `[264, 327168]`, a step at 33,045 inside them
   *and* inside a gap; 117/117, 512/512 and 1,642/1,642 real steps fell in the hole
2. raggedness bounds hid a gap
3. rung 16 was covered on both axes **separately** and still came out **22.6% low**, holding
   64 samples at raggedness exactly 1.00 against a run at 1.18–1.32

**Decision: a convex hull or k-NN distance with a threshold, never a per-feature bounding
box.** The k-NN oracle already computes the distance. The guard decides the answer's
source and validation, not whether a step is answered: a step outside the hull is priced
by the same law, `estimated` and unvalidated, its `source` naming the extrapolation, and
not refused (`08` D50.1; #627's
[ruling 3](https://github.com/jgong5/ATOM/issues/627#issuecomment-6096543740)). Cost accuracy
grades it with the validated steps and also reports it apart (`08` D47, the owner's
[ruling on #2011](https://github.com/jgong5/ATOM/issues/2011#issuecomment-6365512377), which
ends ruling 3's exemption from the 5% gate).

**The step linear law's support domain** (#952, `backends/step_linear.py`). A discrete
value it has no vector for refuses: a prefill step when the law has no prefill vector, a
decode rung with none. Outside the continuous domain, the fitted hull, it extrapolates as
above.

**A law fitted on DeepSeek-V4.1 mono records keys each decode vector by rung and route**
([#4667 Ruling](https://github.com/jgong5/ATOM/issues/4667#issuecomment-7614150487),
option (d)). Mono routes a decode by its rows and its group: the mono kernels (`mono`),
their MoE on MegaMoE past the plan's width (`mega`), or the original path (`std`), as a
DP decode beside a prefilling peer takes at a mono rung. Each route runs other kernels,
so a route is a discrete value like a rung. Such a law states the records' plan
(`backends.mono`) and keys each decode vector by (rung, route), a draft law's by the
draft's route: the fit groups steps by the route their lines recorded, no vector mixes
two routes, a step whose (rung, route) has no vector refuses, and records under two
plans refuse. The shared decode solves, whose slopes span the rungs, refuse such records.
A law fitted on no such record keys by rung alone, as before. A term is `validated` only inside a second hull, the steps `step_linear_fit`
priced with a law fitted on the other records, whose errors per band it writes into the
law beside that hull; a law without one prices every term unvalidated.

**Past six free features the hull is pairwise** (#3720, `step_linear_fit.HULL_EXACT_FREE`).
qhull's exact hull of a prefill vector's eight features held 430k facets on one c=128
record; pooled with a c=1 record it failed qhull's precision checks, and hulled joggled
held 2.9M, a 1.8 GB law whose runs advanced about 3x slower, every prefill step checked
against every facet. Past six free features the hull is the unit box cut by each pair of
features' 2-D hull (`_pair_hull`): it holds every point and sees each pair's joint
distribution, so it still finds a hole like rung 16's above, which two features show, but
not one only three or more show, where it calls a step inside that the exact hull would
call outside. Decode, host and propose vectors have at most four free features and keep
the exact hull. Whether a k-NN distance should replace it is T29's open choice.

A vector fitted on another subject, which the law states under `declared`, prices
`declared` terms with that note, never validated ([owner ruling on #2660](https://github.com/jgong5/ATOM/issues/2660#issuecomment-6575668068),
2026-11-02). The prefill side's records, the crs005 prefill law's own and #975's warm pass,
hold 2 fittable rung-2 decode steps for 3 coefficients, so that law prices rung 2, about
one step a run, by the crs005 decode law's rung-2 vector: a median 8% high on the 12.

**A captured rung no record reached is filled, declared** (#3720, #3737,
`step_linear_fit.fill_rungs`). `compass fit steps` gives each rung of the law's capture
ladder that holds no vector one, in the law and its draft law: coefficient by
coefficient, linear in the rung between the fitted rungs on either side and clipped at
0; past them, the nearest fitted rung's vector as it is (#3796: a line through the two
nearest on one side multiplied their slopes' noise by the distance, and priced the steps
it filled +56%). Two vectors under different `rowmod` moduli combine to none: the nearer
rung's is taken, a tie to the wider. Under a mono plan the rung's vector is the route a
step replaying its graph takes (`step_linear.rung_key`), filled from that route's fitted
rungs alone; with none, the rung stays without one, named under the law's `unfitted`,
and a step there refuses. A filled vector is `declared`, its rule its note, so never
validated, and its hull holds no point, so every step it prices is also extrapolated;
the law and the fit report list each under `filled`. A rung's graph pads its batch to the rung, so its step costs
between its neighbours'. On cell A's per-record laws, rung 40 interpolated from
c=256's rungs 32 and 64 read +2% against c=128's fitted rung 40, and rung 64
extrapolated (the rule before #3796) from c=128's rungs 32 and 40 read -8% against
c=256's fitted rung 64. No
record of the six reached rung 48 (a rank at c=256 decodes 64 rows or at most 32), so
the pooled law's rung 48 is filled between 40 and 64. A step kind with no samples at all,
a law with no prefill vector or no fitted decode rung, still refuses.

And the dimensions are **workload-dependent** — 0.6B batches ran at raggedness 2.82–3.85,
27B at 1.11–1.42 — so:

> **"The sweep covers this" is a statement about a pair, never about a sweep alone.**

---

## D59. Law selection, and why leave-one-out cannot do it

### The failure

Attention cost was fitted as a power law `a·L^p` on three geometrically spaced lengths:
LOO median **0.75%**, worst 1.08%. Two independently traced graphs at 3,194 and 6,594 then
came in at **−6.2% and −6.7% — the same direction**. Cross-run repeatability is 0.2%, so
this was model bias, not noise.

> **LOO perturbs the sample; it does not test the family.** Where a sample is small and
> geometrically spaced, LOO reports how stable the fit is, not whether the family is right.

### What the data actually looked like

A dense 13-point ladder (2,294 → 10,094 in steps of 600) shows cost per token sitting on
**flat plateaus**: 3.67, 6.28, 6.10, 5.90, 6.01, 8.31, 8.45, 8.17, 8.22, 10.58, 10.41,
10.47, 10.50 µs/token. Four plateaus, steps of ~2.27 µs/token, plateau index
`ceil(L / 2530)`.

**The quadratic term is computed in whole chunks of keys** — attention is quantised in
sequence length. `f(L) = L·(a + b·ceil(L/S))` with a = 1.461 µs, b = 2.272 µs, S = 2530
gives LOO median **1.59%** against 7.78% for the power law, and predicts the independently
traced graphs to **0.13%, 0.62%, 1.21%**.

### And it still does not survive batching

`2×3194` is **+23.9%**. Tracing 3,194 at one and two sequences: **19.967 ms/seq at one,
15.470 ms/seq at two** — a 22.5% drop per sequence from adding a neighbour, while the same
comparison moves 2.8% at 2,294 and 0.9% at 4,694.

> The chunking is a property of the **batch**, not the sequence.

### Decision

1. **A family is validated on independently gathered data, never by LOO.** LOO ranks
   candidates within a family; a held-out measurement decides the family.
2. **Rank at least three candidate laws** and report all of them with their held-out error,
   not only the winner. The prior tool ranked five.
3. **A law that fits one axis must be tested on a second** before it ships — the batching
   test above is the pattern, and so is the rotary-buffer formula that matched the 0.6B
   exactly and was **4× wrong** on the 27B. *Tested on a second model, failed, did not
   ship.*

---

## D60. Cost is piecewise; interpolation is not sound-but-imprecise

### The cliffs are real and reproducible

**GEMM tile cliff.** One gemm at 20 values of M: flat at ~9.2 µs to M=12, then climbing,
then **jumping 58.07 µs at M=768 → 137.45 µs at M=1024 where the trend says ~77**. Each
signature already records which kernels it launched: M=256/384 → `MT128x1…`; 512/768 →
`MT256x1…`; 1024 → `MT256x2…`. **The price list already knows the band.**

**Prefill is non-monotone in token count, reproducibly** (five repeats each, tight to a
tenth of a percent):

| shape | tokens | step |
|---|---|---|
| 8×100 | 3,952 | 55.32 ± 0.07 ms |
| 4×200 | 4,376 | 63.16 ± 0.02 ms |
| 2×400 | 4,588 | **52.14 ± 0.03 ms** |
| 1×800 | 4,694 | 65.13 ± 0.05 ms |

Two independent causes: a gemm tile cliff (M=4,376 at 536.80 µs `MT256x224x64` against
M=4,500 at 259.68 µs `MT256x192x64`) and attention's quadratic. And the extreme case: at
~9–10k tokens, **one long sequence costs 174.5 ms where four shorter ones totalling 9,176
tokens cost 100.3 ms — 74% more time for 10% more tokens.**

### What interpolation measures

| measured shapes | n | median | worst |
|---|---|---|---|
| every other shape | 10 | 5.5% | **57.8%** |
| powers of two | 11 | 2.8% | **60.1%** |
| 1, 8, 64, 512 | 4 | 3.7% | **64.7%** |
| 1, 32, 1024 | 3 | 8.6% | **80.1%** |

And the obvious guard — interpolate only between same-kernel neighbours — **refuses almost
everything**: twelve distinct tile configurations across twenty M values, so 8 of 10
held-out shapes have no same-kernel bracket. The two that do come out at 0.4%.

> **Interpolation is not sound-but-imprecise; it is accurate most of the time with no way to
> tell when it is not. For a tool whose output is a ranking of configurations, an occasional
> silent 60% is worse than a uniform 10%.**

Prefill steps do not interpolate either, even averaged over hundreds of kernels: median
**12.2%**, worst **32.1%**, against 2.1% for a measured ladder.

### Decision

**Laws are piecewise over dispatch bands.** A band boundary is read from the
recorded kernel identity, not inferred from a residual. A query between bands with no
bracket **refuses** rather than interpolating.

**At the op level**, revised 2026-10-18 by the owner's
[band ruling on #1489](https://github.com/jgong5/ATOM/issues/1489#issuecomment-6249950252):
`measure ops` records the kernels each leaf launched at each point, and `fit ops`
interpolates a leaf only between two neighbours that launched the same kernel (`07`
D38). The refusal is the price list's: the leaf falls to its analytical law, and that
share of priced seconds is counted (`08` D50.3). The cost is the larger analytical share
the measurements above predict, 8 of 10 held-out GEMM shapes with no same-kernel bracket,
and it is reported rather than hidden. Revised 2026-10-19 by the
[ruling on #1493](https://github.com/jgong5/ATOM/issues/1493#issuecomment-6260357438):
a line whose held-out points show a hidden band (a point that launched other kernels
than the neighbours it is priced from) or an error over 5% does not interpolate. Its
measured points still answer; every other query along it goes to the analytical law,
and the price list names each such line with its reason. Revised 2026-10-25 by the
[Ruling on #2107](https://github.com/jgong5/ATOM/pull/2107#issuecomment-6397946907):
such a point declines only the two gaps beside it, between its neighbours on that line;
the line's other gaps interpolate. Revised 2026-10-20 by the
[ruling on #1746](https://github.com/jgong5/ATOM/pull/1746#issuecomment-6293302382):
a point whose neighbours lie one coordinate below and one above it is not held out,
because every query between those neighbours is that measured point; decode attention
steps within one kernel between contexts 512 and 513. A collective's coordinate is its
message bytes, so its neighbours one row's bytes away are one apart ([#1908](https://github.com/jgong5/ATOM/issues/1908)),
except where ranks' row counts can differ (`all_gatherv` and `reduce_scatterv` in the
DP group, MORI's dispatch and combine): their bytes follow the group's gathered rows,
which a step can hold between two points' rows, so there one apart stays one byte. The
padded pair (`all_gather_with_padding`, `reduce_scatter_with_unpadding`) pads every rank
to the same rows, so its neighbours stay one row's bytes apart. Revised 2026-11-18 by the
[Ruling on #3688](https://github.com/jgong5/ATOM/issues/3688#issuecomment-6974199257):
MORI's dispatch and combine at a shape stating G are a family of their own, whose
coordinate is the bytes of EP times the rows its largest rank sends, since an exchange
whose ranks send unlike rows takes about what its largest sender sends, not G
([#3729](https://github.com/jgong5/ATOM/issues/3729)). A measured point's largest rank is
the one `capture.peers.split` gives of its T and G, as the bench sends them; a run's step
reads the most tokens a rank of its DP group scheduled (`BatchView.group_max_tokens`).
`measure ops --plan` does not densify that family: it traces a shape stating G only at a
record's step. In a step whose MoE gathers off its default,
[`22`](22_op_level_dsv41_cell_a.md) D155 keys by G only the leaves whose signature holds
the gathered rows, at prefill and decode alike; every other leaf of it prices from its
G-free family. The DP group's gathers on RCCL are keyed by their split too (below).

Revised 2026-10-23 by the
[Ruling on #2011](https://github.com/jgong5/ATOM/issues/2011#issuecomment-6365512377):
an interpolated leaf is `estimated` and validated when, on every line it interpolates
along, a held-out point was priced from neighbours that bracket it. `fit ops` records each
such bracket except one of a point that declines its gaps, and a line of two
points holds no held-out point, so it validates nothing. A prefill whose rows' cached
tokens differ is priced at their mean, which no held-out point tested, and stays
unvalidated. An `op.<kind>.price_list` term is validated when each of its estimated
leaves is.

### RCCL's DP gathers, by their split

Revised 2026-12-23 by the
[Ruling on #5356](https://github.com/jgong5/ATOM/issues/5356#issuecomment-7972223527).
Where the DP group's `all_gatherv` runs RCCL, aiter hands it to RCCL as one NCCL group
of one broadcast per rank, each of that rank's rows (an equal split, one all-gather), and
`reduce_scatterv`, at every size, as one reduce per rank alike (aiter's
`communicator_pynccl.py: PyNcclCommunicator.all_gatherv` and `reduce_scatterv`, in
`nightly_202612101503`, the image #5075 measured in). Their time at one gathered size
moves with how the ranks split the rows, which bytes do not see; #5075's four-card units
on DeepSeek-V4.1-Flash's DPA4 rows, cold medians ([#5208](https://github.com/jgong5/ATOM/pull/5208#issuecomment-7940624168),
[every point](https://github.com/jgong5/ATOM/issues/5452#issuecomment-7973276925)):

| G rows | split | rest | `all_gatherv` | `reduce_scatterv` |
|---|---|---|---|---|
| 4,199 | [4196, 1, 1, 1] | 3 | 165.0 us | 353.3 us |
| 4,343 | [1897, 816, 815, 815] | 2,446 | 333.6 us | 291.6 us |
| 5,959 | [5956, 1, 1, 1] | 3 | 223.0 us | 480.6 us |
| 6,071 | [311, 1920, 1920, 1920] | 5,760 | 496.2 us | 404.7 us |
| 6,659 | [6656, 1, 1, 1] | 3 | 244.0 us | 530.9 us |
| 6,733 | [2637, 1366, 1365, 1365] | 4,096 | 412.6 us | 424.0 us |

At each pair's near-equal G the spread split takes 1.69 to 2.23 times the `all_gatherv`
time of one rank holding all, and 0.80 to 0.84 times its `reduce_scatterv` time. One rank
prefilling beside three idle ones of a row each lies on one line in G: `all_gatherv`
within 6.1% from 1,579 to 6,659 rows, `reduce_scatterv` within 0.5% from 4,199 to 6,659.
Spread splits inside that range read 1.16 to 2.14 times the `all_gatherv` line, in no
order of their rest: 1.16 at 738, 1.94 at 2,446, 1.62 at 4,096, 2.14 at 5,760.

**Decision.**

1. **The split feature is the rest.** A split, every rank's rows of one gather, is
   *stated* when one rank set apart leaves the others within one row of each other, the
   form `capture.peers.split` gives every measured point. Its odd rank is the largest
   rank when setting it apart leaves the others so, else the smallest; its rest is the
   rows the others hold together.
   Rejected: the largest rank's rows, as MORI's G family and aiter's switch read them:
   one rank prefilling holds G less 3, so no two such points share a value and no step
   between them interpolates.
2. **Both sides read the rows the gather sends.** A measured point reads its leaf's
   `sizes`: `peers.split`'s counts once ATOM's DP sync gives an idle peer its row, two
   under two-batch overlap (`sync_dp_metadata`), each rank sent its own
   (`bench.ops._own_rows`). A step reads every rank's rows of it
   (`DPMetadata.get_sizes_across_dp`: an idle rank's row, every rank a token graph's
   bucket where one replays (`ForwardMode._pad_to_token_graph`), a micro-batch's own),
   alike on every rank, a dummy's view included; its `all_gatherv`'s kernel follows the
   largest of them (`exchange.gatherv_path`). Rejected: the scheduled counts, an idle
   rank's 0 where the gather sends a row; `BatchView.group_max_tokens` alone, which names
   the kernel but no rest.
3. **The rest is a key, exact.** It joins the family of an RCCL `all_gatherv`, beside
   its kernel path, and of every `reduce_scatterv`; bytes stays the one dimension, one
   byte apart. Rests one row apart are two families, and a query at a rest no point holds
   refuses, as does a list fitted before the key ("refit it"). Rejected: the rest as a
   second dimension: the spread splits show no trend across rests to interpolate, and
   `measure ops --plan` traces a shape stating G only at a record's step, so a spread
   rest holds one point.
4. **An unstated split refuses**, naming its rows: two prefilling ranks beside idle
   ones, or decoders of unlike rows beside a prefill. The leaf falls to its analytical
   law, counted. Rejected: pricing it at the stated split of its largest rank and its
   rest, which prices a split no point measured as measured (principle 6).
5. **aiter's path keeps its bytes**, as do the padded pair and MORI's G family.
   Rejected: aiter's path keyed too: the Ruling keys RCCL's family, and one aiter pair
   alone suggests aiter moves ([#5456](https://github.com/jgong5/ATOM/issues/5456)).

**Scenarios.**

```
a DP gather: a point in fit ops, or a step's leaf on each rank of the group
 |  sizes: a point's leaf's; a step's, every rank's rows its gather sends
 +- all_gatherv, largest rank x row bytes <= aiter's 2 MiB x ranks ... aiter's family, bytes
 +- RCCL: an all_gatherv past that, every reduce_scatterv
     +- unstated (a step only) .............. refused by name -> analytical, counted
     +- stated, rest r -> family (path, r) over bytes
          +- on a point, or between two of one kernel ... priced, validated in a bracket
          +- else ................................ declined -> analytical, counted

 [4196, 1, 1, 1] ................... RCCL, rest 3: the one-rank line
 [1897, 816, 815, 815] ............. RCCL, rest 2,446: its own point
 [4720, 1, 1, 1] at a dummy's view . RCCL, rest 3, as at its prefilling peer, not aiter
 [2444, 1897, 1, 1] ................ RCCL, unstated: refused
```

**Simpler alternative.** The rest as G less the largest rank's rows for every split, no
stated test. It prices a step whose other ranks split unlike any point from such a
point, as measured: principle 6 refuses that, and #5356's exit has each split price from
its own points. The Ruling's option (a), bytes alone, keeps the 2x it ruled out.

**Low confidence.** None.

**Residuals.** aiter's `allgatherv` took 138.1 us at [149, 1214, 1213, 1213] (19.4 MB)
against 117.1 us with four ranks of 1,024 (21.0 MB), #5456. The bench sends the odd rank
as rank 0, and no point states another order. Unstated steps' gathers are priced
analytically until a point can state a step's own split.

**Dependencies.** #5075's units, read, not re-measured (above); the kernel path, #5352, landed as #5355.

**Summary.** RCCL's DP `all_gatherv` and `reduce_scatterv` price from their stated
split's own family. Non-goals: aiter's path, the padded pair, MORI, densifying
`measure ops --plan`, a point stating a step's own split. #5356 builds it, for both
leaves: `exchange.py` (`exchange` keys the rest), `fit/ops.py` (`fit` reads each point's
rest from its leaf; `PriceList.price` reads the step's rows and refuses an unstated split
or an unkeyed list), `op_graph.py` (`_bound` carries every rank's rows), `cost/shape.py`
(`BatchView` holds them), `runner/projection.py` (the DP sync's rows), `cost/records.py`
(a record step's rows per rank), tests. Accepted when, at one G, one rank's line and a
spread split price from their own families, a dummy's view prices its group's gather as
its prefilling peer does, and an unstated split refuses by name; #5356's named result
reads the held-out error near 22 MB and c8's prefill error before and after, the
unstated steps' seconds counted.

---

## D61. Assumed treatments

A treatment is a factor that moves cost and is **invisible to every feature in the model**.
It must be stated and the calibration population matched to the target, or the fit is
silently averaging over it. A treatment Compass assumes rather than observes is an
**assumed treatment**: a property of the query, recorded in the run summary (#952).

**Decode row order: a treatment, then a feature.** At one fixed 32-row context multiset,
row order alone moves measured decode attention across **1.77×** — grouped-descending 276.1 µs,
grouped-ascending 292.2 µs, alternating 376.5 µs, ladder-interleaved 489.5 µs. Refuted as
causes: KV pool footprint (2.42× pool maximum moves the price −0.5%), co-residency, shape,
and launch-wave packing.

> Every feature in every candidate law — `crit_waves`, `work_waves`, `launch_waves` — is a
> function of the context multiset, so all four orders are the same vector. **No
> coefficient over those features can separate them, and a corpus that mixes orderings is
> fitting an unstated treatment.**

Consequence, already in `07` D39: calibration batches are **replayed** from the real
scheduler's step table, with explicit `block_tables`. Hand-built ladders are grouped by
construction.

**Since #941, row order is a decode feature of the step linear law, not a treatment.** `rowmod(k)` is the
largest summed context over the rows `i ≡ r (mod k)` of a batch in scheduled order; `k = 1`
is `Σ ctx`. It names no kernel, split rule, head count or CU count. A rung adopts one `k`
as a fourth column (D55) only when all four hold:

1. the column cuts the rung's scaled MAD, by at least a tenth;
2. shuffling each rank's rows in each step takes that cut away, read as the mean MAD over 8
   seeded shuffles;
3. no calibration cell, held out of a fit on the others, gets a p50 error further from zero;
4. every cell holds at least 100 steps at the rung, and there are two cells or more.

Candidates are the powers of two up to the rung; the qualifying `k` with the smallest MAD
wins, and the law records `k` with the MADs and held-out errors that chose it. A rung
that adopts none keeps its three columns and prices exactly as before. Pricing reads the
rows in the order the scheduler built the batch, the order the real engine's attention
metadata takes them in; a simulated run prices the batch ATOM's own scheduler built.

On the hjbog-srdc-39 law's records the rule adopts `k = 16` at rung 32 alone: scaled MAD
7.59% to 2.21%, held-out p50 −13.7% to −2.2% (c=64) and +11.7% to +3.7% (c=256)
([evidence](https://github.com/jgong5/ATOM/issues/941#issuecomment-6162749853)). At rung 32
the gfx942 decode attention grid places workgroups so that the rows `i mod 16` share a
dispatch class; the fit found 16 from the data alone.

**Assumed treatment: uniform routing** (owner's DP ruling, 2026-10-01). Under DP the
MoE segment is priced under independent uniform routing over the experts, at every
granularity, from `T_moe` with EP on or off (`15` D90); the analytical laws price it in
expectation, under EP at the expected maximum rank load (`10` D64). The op bench draws
a decode point's expert ids, and a prefill point's target expert ids at rows a prefill bin
holds, at the measured live reach of each routing a reach table states instead, EP on or
off (D61.1). Real
routing is data-dependent (`15` D92 Q2) and no feature carries it, so whatever skew a
capture's routing has is folded into the fitted MoE terms; a step linear decode rung's MoE
column (D55) prices the real tokens, or the experts uniform routing has them reach in
expectation. The gate's skew is invisible at step granularity, so it stays this treatment
and is counted in the error budget: each record's held-out p50 at a decode rung, under each
MoE form, is written with the law (`fit.moe_column`) and reported, not gated; a cell's cost
accuracy (`08`) grades what the skew leaves. `max` over ranks is the
per-layer critical path, by construction with EP off and under this treatment with EP on
(`15` D90); where routing is not uniform under EP, `max` underestimates the step.
Stage 3 keeps this treatment at EP8 (owner ruling on
[#627](https://github.com/jgong5/ATOM/issues/627#issuecomment-6194442788), 2026-10-15):
the step linear law fitted under the EP8 engine config absorbs MORI dispatch and combine
through its prefill `moe_rows` term and its intercepts, and no received-rows feature is
fitted. A decode vector needs no `moe_rows` term, since at a replayed rung `T_moe` is
fixed by the rung and the rung's intercept holds it; the real tokens among those rows
are another matter, since a pad row reaches no expert, and a rung's MoE column fits them
(D55). The measured received-row
imbalance, whose size `15` D90 states, is reported beside the law's accuracy
([#1108](https://github.com/jgong5/ATOM/issues/1108)).

**Assumed treatment: eager DP dummy** (owner ruling on
[#1959](https://github.com/jgong5/ATOM/issues/1959#issuecomment-6338036921), 2026-10-22).
A DP rank with no work runs a dummy forward beside a peer that has work; when the group
replays no graph the dummy runs eagerly. A step linear law fitted under DP has no `eager`
decode vector, since the fit drops dummies, and a replay step grid has no eager decode.
Both price such a dummy at 0 s under this treatment, which the run summary counts by
step, instead of refusing it: in real records its device time is its busiest peer's
(p50 0.999 at DP2, 0.9999 at DPA8 EP8), and the group's device-end max (`15`, #1267)
already charges the peer. A decode step that replays no graph and is no dummy is still
refused, unless a peer prefills (below).

**Assumed treatment: eager decode beside prefill** (owner ruling on
[#2660](https://github.com/jgong5/ATOM/issues/2660#issuecomment-6573151549), 2026-11-02).
A DP group replays request graphs only on a step every rank runs alike, so a rank that
decodes while a peer prefills runs eagerly. A 1P1D prefill side runs such a decode for
each request its deferred output holds (#2655). The fit cuts a step whose ranks fall to
different vectors, so no law fits an `eager` vector for it. A step linear law with no
`eager` vector and a replay step grid price it at 0 s under this treatment, counted by
step like the dummy's: the rank waits on its prefilling peers inside the forward, and the
group's device-end max already charges the slowest. It assumes, unchecked, that such a
decode ends before its slowest prefilling peer; device busy times cannot show it, since
under DP every rank's is the group's. Any other decode step that replays no graph is still
refused.

**Suspected treatments to check before fitting:** raggedness (workload-dependent, and it
was a zero column for 2,997 samples), cached fraction, and the prefill chunk's position in
its streak.

## D61.1. An op point's routed experts: the measured live reach

<a id="d611-an-ep-op-points-routed-experts-the-measured-live-reach"></a>

The [Ruling on #3945](https://github.com/jgong5/ATOM/issues/3945#issuecomment-7298861551)
kept uniform routing for EP op points only if live rows reach within 20% of uniform's
experts at 16 and 64 group rows, the rows the EP group's MoE routes in a step.
[#4346](https://github.com/jgong5/ATOM/issues/4346#issuecomment-7369517115) read
DeepSeek-V4-Pro DPA8-EP8 decode at #1111's decode arguments, traces 0 to 255, against
uniform draws of the same rows, experts reached of a rank's 48:

| group rows | steps | live / uniform, p50 | ratio, p50 | ratio of means | p50 ratio by time window |
|---|---|---|---|---|---|
| 16 (12 to 22) | 1,238 | 9 / 12 | 0.75 | 0.79 | 0.75, 0.85 |
| 64 (46 to 90) | 2,049 | 23 / 34 | 0.68 | 0.68 | 0.65 to 0.71 |

64 rows sits outside 20% on its own, so uniform does not stay; 16 rows straddles 0.80,
its steps from two transient stretches of one client run. Live rows reach as many ranks as
uniform's (received rows 10 against 10, 42 against 43) but fewer experts within each.
Drawn uniformly (`bench/routing.py::uniform_ids` through `bench/ops.py::Stub._route`), an
EP8 16-row `fused_moe_` point runs its two expert GEMMs in 50.0 and 24.4 us against live's
27.5 and 15.4 ([#3930](https://github.com/jgong5/ATOM/pull/3930#issuecomment-7106718924)).
Counted past each run's start ([#4428](https://github.com/jgong5/ATOM/issues/4428)), 46 to 90
rows read 0.71 and a steady 12 to 22 rows 0.85; `scripts/compass/reach/` holds the table of
both spikes' bins, and `bench/ops.py` draws at it (#4429).


Revised 2026-12-24 by the
[Ruling on #5431](https://github.com/jgong5/ATOM/issues/5431#issuecomment-7981569608) and
its [Ruling (auto)](https://github.com/jgong5/ATOM/issues/5431#issuecomment-8014014768),
and the [Ruling on #5643](https://github.com/jgong5/ATOM/issues/5643#issuecomment-8019130428),
for DeepSeek-V4.1-Flash's DPA4 decode, whose MoE runs over TP 4 with EP off. An ungraded
c128 routing capture ([#5208](https://github.com/jgong5/ATOM/pull/5208#issuecomment-7941578702))
reads live rows reaching 0.51 to 0.75 of uniform's experts by rung, and the drafter's MoE,
at its own 128 experts and top-3, 0.35 to 0.55 (#5075's `reach5075b.py`; the table
[round 11](https://github.com/jgong5/ATOM/pull/5208#issuecomment-7999978181) names). Timed
at c128's rows and context
([routing step C](https://github.com/jgong5/ATOM/pull/5208#issuecomment-7942391595)), the
target's `fused_moe_` takes 1.11 to 1.82 times as long on uniform ids as on the capture's
replayed ids. On ids pooled at each rung's live reach, one pool of the layer's experts, it
reads within 5% of the replay at rungs 8, 16 and 48, 5.5% over at rung 4, and 5.6% and
13% under at rungs 24 and 32, nearer the replay than uniform at every rung but 32, where
uniform reads 12% over:

| rung | real rows | uniform | pooled | replay | uniform / replay | pooled / replay |
|---|---|---|---|---|---|---|
| 4 | 48 | 179.4 us | 104.1 us | 98.7 us | 1.82 | 1.055 |
| 8 | 126 | 277.3 us | 159.7 us | 154.6 us | 1.79 | 1.033 |
| 16 | 210 | 312.9 us | 195.5 us | 198.2 us | 1.58 | 0.986 |
| 24 | 390 | 326.9 us | 241.0 us | 255.2 us | 1.28 | 0.944 |
| 32 | 672 | 338.9 us | 261.7 us | 301.7 us | 1.12 | 0.867 |
| 48 | 714 | 416.0 us | 328.0 us | 335.3 us | 1.24 | 0.978 |

At prefill the measured shape prices `fused_moe_` within 1% on uniform ids
([attribution](https://github.com/jgong5/ATOM/pull/5208#issuecomment-7946808862)). The c128
capture's lowest rung routes about 19 real rows a step; at its share, 0.56, the decode steps
that route one request's 6 rows, 59% of c8's graded decode steps, price at 0.82 of their
in-situ `fused_moe_` time ([#5588](https://github.com/jgong5/ATOM/issues/5588)).

Revised 2026-12-24 by the
[Ruling on #5384](https://github.com/jgong5/ATOM/issues/5384#issuecomment-8037530024),
for the prefill side of DeepSeek-V4.1-Flash's 1P1D, P, whose MoE runs at EP 2 over MoRI
(DEPA2). An ungraded c128 routing capture of P with #5075's probe reads live rows
reaching 0.44 to 0.51 of uniform's experts per rank at G 128 to 511, G the rows the EP
group's MoE routes in a step, both ranks' routes summed since P gathers no DP rows; past
them, 0.59 at G 1,024 to 1,535 and 0.69 at 2,048 to 4,096
([#5760](https://github.com/jgong5/ATOM/issues/5760)):

| G | steps | live experts per rank | uniform | live / uniform |
|---|---|---|---|---|
| 128 to 191 | 49 | 78.1 | 176.8 | 0.442 |
| 192 to 255 | 64 | 83.7 | 186.2 | 0.449 |
| 256 to 319 | 26 | 89.7 | 190.0 | 0.472 |
| 320 to 383 | 38 | 93.2 | 191.2 | 0.487 |
| 384 to 447 | 50 | 95.1 | 191.7 | 0.496 |
| 448 to 511 | 69 | 98.3 | 191.9 | 0.512 |

On uniform points `fused_moe_` prices a lone prefill of about 217 tokens at a flat floor,
and on #5384's four graded reals the per-step p50 error of P's 0-512-token band reads
+20.5% to +23.6%. With that band's points drawn at these bins (spike code
`5384/prefill-reach` @ `7bd9546890`) it reads +12.7% to +15.9%, each real's overall p50
holding and its roofline share up about a point.

**Decision.**

1. **A reach table**, given as `measure ops --reach FILE`, states the model's config
   sha256, the EP width (1 with EP off) and the decode drafts of the runs it was measured
   on; how they were measured (`measured`: the command, each script's digest, each
   capture's tree, run and prompt set); and its routings, each a routed-expert count and
   top-k with its decode bins, its prefill bins or both (item 2), each bin a range of rows
   (a decode bin's real rows, a prefill bin's G) with live's mean experts reached per rank
   over uniform's at the same rows, and the bin's steps. The single-routing form #4429
   wrote, `experts`, `top_k` and `bins` at the top, reads as one routing's decode bins,
   so V4-Pro's EP8 table keeps its text, its digest and its points' keys; a table
   holding both forms refuses. At any EP width a table refuses where its model, EP width
   or drafts are not the run's, where it states a routing the run's MoE layers do not
   take, and where it states one both the target's and the drafter's take, whose bins
   could be either's. A routing the run takes and the table leaves out draws uniformly. At
   each decode rung, its B, a routing draws whichever of its pooled draw and uniform ids
   reads nearer the rung's replay, by the owner's
   [Ruling on #5643](https://github.com/jgong5/ATOM/issues/5643#issuecomment-8019130428):
   its `uniform` lists the rungs where uniform reads nearer, and every other rung, one no
   replay read included, draws at the table. No bar past that sends a rung to uniform, so
   step C's rungs 4 and 24 keep the pooled draw at 1.055 and 0.944 of the replay, against
   uniform's 1.82 and 1.28, and its rung 32 draws uniformly, at 1.12 against the pooled
   draw's 0.867, by the
   [Ruling on #5431](https://github.com/jgong5/ATOM/issues/5431#issuecomment-8030282918).
   The mean, not the p50 the Ruling on
   #3945's bar reads: a point's price is per call over one graph cycling its copies
   (`bench/ops.py::_replay`), a mean over its draws. Rejected: a table the bench finds by
   the model's digest, which would price a run on another prompt set's routing without
   saying so (D61: the calibration population matched); EP8's table rewritten in the
   routings form, which re-keys every EP8 point for no new figure; a run refused where the
   table leaves a routing out, which would let a drafter routing that fails its replay
   check block the target's; per that Ruling, a routing reading past 5% at a rung left out
   of the table, which prices rungs 4 and 24 at uniform's 1.82 and 1.28 times the replay
   where the pooled draw reads 1.055 and 0.944.
2. **Decode and prefill bins.** A routing holds its experts, its top-k, `decode`,
   `prefill` or both, and, where it lists a rung, `uniform` (item 1), nothing else:
   another key refuses the table, naming it, and so does `prefill` on the drafter's
   routing. A prefill bin is a range of G, the rows the EP group's MoE routes in a
   prefill step. At a prefill point the target's expert leaf (item 3) draws at the
   prefill bin holding the rows its ids hold (`exchange.py::routed_rows`), item 4's `R`
   at a point stating none: under MoRI the capture sizes dispatch's output, and so the
   leaf's ids, at the DP ranks' rows summed, times EP over DP
   (`pricing/op/capture/peers.py::install_mori`), so at P they are its G. Where no
   prefill bin holds them, and at the drafter's prefill leaf but a DP prefill's block
   drafter's (item 8), the point draws uniformly with today's key. A prefill bin draws at
   its share at every G it holds; `uniform` lists decode rungs alone.
   Basis: the Ruling on #5384 measures P's prefill points at the live reach, and with
   them drawn each real's band p50 moved toward zero (above); no capture has read a
   drafter's prefill routing, so bins stated for it would rest on no measurement and
   take no effect (principles: a setting that would take no effect is refused).
   Rejected: a prefill point refused at rows no bin holds, as a decode point is (item 5):
   P's bins span the band the Ruling measured, G 128 to 511, where its prefill G runs to
   32,768, so every other EP prefill chunk would fall to its analytical law; a point
   binned by its step's G, else its T (the spike's first cut, `5856f4601d`): a leaf whose
   ids hold fewer rows than the step routes, a 2-row MoE pass in a step a bin holds, was
   keyed at the table and then refused by its own draw; decode's replay choice per
   prefill bin: neither Ruling orders a prefill replay, and the band's p50 moved toward
   zero on every real; a table per phase: a run whose MoE runs both states its routing
   twice and needs two tables; a prefill key on the single-routing form: a second place
   for prefill bins, in a form kept for one table that states none.
3. **Only the expert leaf draws at the table**, the target's or the drafter's, at a
   routing the table states: a leaf that takes its layer's expert mask
   (`bench/ops.py::EXPERT_MASK`), or one of aiter's fused-MoE leaves
   (`capture/forward.py::FUSED_MOES`), which with EP off take none. Any other leaf whose
   ids `Stub._route` draws, MORI's dispatch and combine among them, keeps the uniform draw
   and its key: MORI's cost follows the rows each rank receives, which live and uniform
   share. Rejected: every leaf `Stub._route` draws for, which re-keys every EP8 MORI point
   and re-measures it on eight cards for received rows that do not move.
4. **The draw.** Each copy draws its ids uniformly and distinct within a seeded pool of `m`
   of each of the `W` ranks' experts, `W` the EP width, so one pool of the layer's experts
   with EP off. `m` is the pool, at least `k/W` so a row finds `k` experts, whose reach
   `m·(1 − (1 − 1/m)^d)`, at `d = R·k/W` routes per rank, is nearest the bin's ratio times
   uniform's over all the rank's experts. For the target's leaf `R` is the point's real
   rows, or every row its ids route where it states none; a drafter's is item 8's. Equal
   pools leave the ranks a row reaches nearly as uniform's. Basis: it reuses `uniform_ids`
   over the pooled experts, and routing step C drew it at `W = 1` within 5% of the replay
   at three of six rungs and nearer than uniform at five, 0.944 to 1.055 of the replay
   against uniform's 1.24 to 1.82; at rung 32 uniform's 1.12 reads nearer than its 0.867. Rejected: a popularity-weighted draw (Zipf, or each
   expert's measured frequency) fitted to reach and the busiest expert: a fitted artifact
   per layer for a figure the Ruling does not name, and its reach at #4346's rows
   unmeasured.
5. **A decode point whose rows no bin holds refuses**, naming them (principle 6): `fit ops`
   then has no point there, and a run prices those rows by the leaf's analytical law,
   counted (D60). A rung's every-row point can refuse so where its real-row points do not:
   c128's rung 48 gathers 1,152 rows, and a c128 step routes 768 at most (128 requests of
   6). `measure ops --plan` still places the real-row points of a rung whose every-row
   point refused at the table, which today it places only after that point records its
   routing (`bench/ops.py::plan`). Rejected: interpolating between bins, or the end bins'
   ratios past them, a guess past the measurement; #4428 measures the rows #3409's EP8
   cells reach, and item 7 the rows V4.1's c8 and c128 cells reach.
6. **The key.** A point drawn at a table holds the table's digest in its key
   (`exchange.py::point_digest`), with EP off and for a drafter's leaf alike, so a store's
   uniform points neither answer for it nor are answered by it; its `routing` record
   names the bin and the reach drawn. Every other point keeps its key. Rejected: a new
   `PROTOCOL`, which the key does not hold
   ([#3930](https://github.com/jgong5/ATOM/pull/3930#issuecomment-7120509808)), so a store
   would still serve uniform points for it.
7. **The bins.** V4.1 DPA4's table comes from two ungraded runs at the graded cells'
   arguments, prompt sets and clients, c128's above (tree `8b878c83db`) and one at c8 at
   the same tree, each with #5075's probe (`reach_probe5075.py`), which writes each MoE
   call's top-k ids beside the step record. A bin counts a decode step's real routed rows
   as the pricer counts them (`op_graph.py::real_rows`: the DP group's real tokens, its
   dummy forwards' rows as one), and a drafter's routing the rows its pass routes for
   those requests, its ids at or past 0. A routing's bins run contiguous from one
   request's rows in its pass, 6 for the target and 5 for DSpark5's drafter, to the most
   rows a capture routes. A count's share is read in one capture, the one holding most of
   its steps, the growing bin's on a tie, so a count both captures hold reads that one. A
   bin grows over the next count while the count's capture is the bin's and its share lies
   within 2% of the bin's, the instrument's floor (*Five findings*, 5 in the README), and
   takes its capture's mean over its steps; else that count opens the next bin. A count no
   step holds has no share and joins the bin growing over it, untested. Basis: the EP8
   table takes each bin from the run reaching its rows (its bins' `run`), and c128's
   target share moves 0.59 to 0.70 from 204 to 426 rows, about 0.5% of itself per
   request's 6 rows, so a gap of a few requests' rows moves it less than the 2% a bin
   allows. Rejected: a count no step holds refused, which sends a graded step at a count
   the captures missed to its analytical law between two measured counts; the Ruling's
   `routes.jsonl`, the frontend's DP routing file (`cost/records.py::ROUTES`), which holds
   no expert ids; a graded real's ids, which would calibrate the run graded on them; c128
   alone, its lowest share carried down to one request's rows, a guess past the
   measurement; whole requests cut out of c128's steps, which lets c128's requests stand
   for c8's; bins by rung, as #5075's builder bins, whose rows overlap; EP8's doubling
   bins, whose mean leaves about 7% reach error at the ends of 200 to 400 rows, past the
   5% #5431 is held to.

   A routing's prefill bins come from an ungraded prefill routing capture at the graded
   cell's arguments, prompt set and client, P's from #5384's c128 capture above, each
   step's G its EP group's routes summed over the ranks. They are cut at fixed edges of G
   that the builder's command in `measured` names, each bin its capture's mean over its
   steps; an edge range no step holds makes no bin, and its rows draw uniformly. Basis:
   P's capture holds 296 steps over the band's 384 counts of G, so a count's own share
   rests on about one step, where its 64-row bins hold 26 to 69. Rejected: the decode
   bins' growth rule, whose 2% test would read each count's share from about one step.
8. **A drafter's expert leaf** draws at its routing's bins at a point stating real rows
   `R`, by its pass's rows for the point's ⌈R/(1+drafts)⌉ real requests, as many each as
   its pass runs a request, its other rows routed to no expert, as ATOM routes a pass's
   pad rows (`atom/utils/forward_context.py::pass_scheduled_tokens_gpu`). At a point
   stating none it draws uniformly, with its key. A point stating real rows records the
   rows its expert ids routed to an expert (`real_rows`; the target's are `R`), and a
   block drafter's leaf is planned and priced at them (#5660). At each rung its steps
   ran, `measure ops --plan` measures that leaf at every request's rows first, then at
   one request's and at each count of real requests the steps ran, each point stating
   the target's rows for those requests, and at no point stating none; a rung no step
   ran keeps its every-row point, drawn uniformly. `fit ops` reads its `pad` as its
   pass's rows less those the point routed, less `R` on a point recorded before points
   stated them, and the pricer asks it at its pass's rows for the step's real requests
   (`op_graph.py::drafted_rows`). Basis: a pricer asking a drafter's leaf with no real
   rows prices every step at its rung by one every-row point, which no bin's share fits;
   #5431's named result read the drafter's draw against its replayed ids. The real-row
   points share a family along `pad` with the leaf's every-row points (`fit/ops.py`'s
   docstring), and item 9's `fit` refuses a family drawn at the table and uniformly at one
   rung; `fit ops` reads every round a `--plan` directory lists, so the plan measures no
   every-row point where it measures real-row ones. The every-request point closes the
   measured range at the top, so a step with more real requests than the records' stays
   inside it; at c128's rung 48 it refuses, its 960 drafter rows past the 640 a c128 step
   routes (128 requests of 5), which no c128 step reaches. `fit` reads neither DP nor
   drafts, so each point states the rows it routed. Rejected: the target's every-row rule
   for the drafter: one full rung's share then prices every step at its rung; the
   every-row points drawn at the table too, which re-keys them at every rung, those no
   step ran among them, for rows the every-request point measures; the every-row point
   dropped from `plan.jsonl` alone, which the round that measured it still lists.

   A DP prefill's block drafter runs its pass at the batch its group runs, W
   (`BatchView.draft_group_bs`), a rung of the ladder: `drafts` rows for each of W
   requests on every rank, all of which its MoE gathers. By the
   [Ruling on #5075](https://github.com/jgong5/ATOM/issues/5075#issuecomment-8083495313)
   (F1) its expert leaf draws at its routing's decode bins at rung W, at its group's rows.
   A view states no peer's requests, so every row of the pass is taken as real, as the
   step roofline takes it (`pricing/roofline/step_roofline.py::_drafter_group`).
   `measure ops --plan` measures the leaf at its prefill shape stating every request's
   rows, `R` = DP·W·(1+drafts), and at no point stating none; rows no bin holds refuse.
   The pricer asks it at W, as it asks the block's other leaves, stating no real rows, so
   `fit ops` reads its `pad` as 0. A rank's rows past its own requests are priced as
   routed: a stated residual. Rejected: the leaf read at rung W's every-request decode
   point, which asks a prefill graph's leaf in a decode family whose signature need not
   be its own.
9. **The price list names its tables.** `fit ops --reach FILE`, repeatable, reads each
   table's text, digest and `measured`, and states them in the params' `reach`; it refuses
   a point drawn at a table it was not given, naming the digest, and a table no point drew
   at. `fit` refuses a family whose points drew at two tables, or at one and uniformly at
   one rung, naming both, so `measure ops --coverage`, which calls `fit` and takes no
   table, refuses there too; a family's rungs may draw apart, as a routing's `uniform`
   rungs do (item 1). The table's digest rule has one home, a function beside
   `point_digest` that `Reach` and `fit ops` both call. Basis: the Ruling (auto) on #5431
   puts the check in `fit ops`' `main`, the only caller that publishes a list; `fit` takes
   a coordinate's points at their mean time, so two draws of one leaf at a rung would
   average, where a decode step reads its own rung's points; and a decision has one home
   (principles). Rejected: per that Ruling, `--coverage` taking `--reach`, or no check; a
   copy of the digest rule in `fit ops`, pinned by a test against `Reach`'s.

   A prefill family is read along its rows, so `fit` refuses one drawn at a table and
   uniformly at rows a bin its drawn points name holds (their `routing` record, item 6),
   as it refuses a decode family drawn two ways at a rung. Past its bins a family's
   uniform points share it with its drawn ones, and a query between the two interpolates
   as between any same-kernel neighbours (D60). `measure ops --plan` is unchanged: under
   the table it draws each prefill point by its own rows, and a `--plan` run under the
   table over the records a uniform plan read measures only the drawn points its store
   lacks, listing the rest that the store holds, so its directory holds one draw a bin.
   Basis: within a bin the table states one draw, and `fit` interpolates between
   neighbours, so a uniform point there beside drawn ones prices a mix of the two; #5384's
   spike, which measured drawn points beside a uniform plan, had to leave such points out
   by hand (its `fit_reach.py`). Rejected: the check at one coordinate alone, which still
   interpolates two draws in one bin; such uniform points left out, counted, as the spike
   did, a second rule choosing points by draw where the plan already gives one; a plan
   rule placing drawn points every 8 to 16 rows, the
   [Ruling](https://github.com/jgong5/ATOM/issues/5384#issuecomment-8041361217)'s (b'),
   which directs the spike's units beside a uniform plan, where a plan under the table
   puts a drawn point wherever its uniform plan put one, and `--coverage` counts any gap
   before a graded run.
10. **Scope.** The step bench (`17`), the analytical laws (`10` D64), a prefill point at
    rows no prefill bin holds, a drafter's prefill point, a routing a table leaves out, a
    rung a routing lists in `uniform`, a drafter's point stating no real rows and a run
    given no table keep D61's uniform routing (the
    [Ruling on #4195](https://github.com/jgong5/ATOM/issues/4195#issuecomment-7273952441));
    the fork/join floor's live share is the
    [Ruling on #5075](https://github.com/jgong5/ATOM/issues/5075#issuecomment-7998661777)'s,
    which revises `10` D64. One table prices every MoE layer of a routing. Rejected: hash
    and gated layers' tables apart: a copy stands for no layer.

**Scenarios.**

```
a routing's bins from the c8 and c128 captures, count c from one request's rows up
 +- c no step holds .................................. joins the growing bin, untested
 +- c held: read in the capture holding most of c's steps, the growing bin's on a tie
 |   +- the bin's capture, c's share within 2% of the bin's ....... the bin grows over c
 |   +- another capture, or c's share past 2% of the bin's ......... c opens the next bin
 +- past the most rows a capture routes ...................... no bin: a point refuses
 each bin: its rows, its capture's mean live over uniform reach, its steps

a routing's prefill bins from a prefill capture, G each step's EP group's routes summed
 +- an edge range holding steps ...... a bin: its steps' mean live over uniform reach
 +- an edge range holding none, or G past the edges ............ no bin: uniform_ids

measure ops, a point of a leaf with routed ids
 |
 +- no --reach ............................................... uniform_ids, today's key
 +- --reach T
     +- T's model, EP width or drafts not the run's; a routing the run lacks, or both
     |  its target and drafter take; a key past experts, top_k, decode, prefill, uniform;
     |  prefill on the drafter's routing; both forms ......... the run refuses, naming it
     +- a leaf but the expert leaf; a routing T leaves out ................. uniform_ids
     +- a prefill point of the expert leaf at a routing T states
     |   +- the drafter's, or G in no prefill bin ............. uniform_ids, today's key
     |   +- the target's, G in prefill bin b .... pool m from b's share at d = G*k/W, ids
     |                                            within the pools; key holding T's digest
     +- a decode point of the expert leaf at a routing T states
         +- a drafter's, the point stating no real rows .......... uniform_ids, today's key
         +- at a rung the routing lists in uniform ............... uniform_ids, today's key
         +- R in no bin ...... the point refuses -> fit ops: none -> run: analytical, counted
                               (a rung's every-row point: --plan still places its real-row
                               points, below)
         +- R in bin b ....... pool m from b's share at d = R*k/W, ids within the pools,
                               a drafter's other rows to no expert; key holding T's digest

  R: the target's, the point's real rows, or every row its ids route where it states none;
     a drafter's, its pass's rows for the point's ceil(R/(1+drafts)) real requests
  G: a prefill point's, the rows its ids hold; under MoRI its EP group's routed rows

  V4-Pro DPA8-EP8, W = 8: 64 rows, m = 26, about 22 of 48 reached, not 31;
     16 rows, m = 19, about 9 of 48, not 11
  V4.1 DPA4, W = 1, c128 rung 8, decode B=8 R=126 (its MoE gathers 4 x 8 x 6 = 192 rows):
     target (384, 6): d = 756; uniform reaches 330.5 of 384, at share 0.537 177.3:
       m = 180, every real row's ids in the pool, 66 pad rows to no expert
     drafter (128, 3): 21 requests x 5 = 105 of its pass's 160 rows; d = 315;
       uniform reaches 117.2 of 128, at share 0.392 46.0: m = 46, 55 rows to no expert
     shares: rung 8's in #5075's capture, standing in for the bins #5431 builds
  V4.1 DEPA2 (P), W = 2, a lone prefill of 217 tokens, G = 217:
     target (384, 6): d = 651; uniform reaches 185.6 of 192, at bin 192 to 255's share
       0.449 83.3: m = 83

measure ops --plan --reach T, a rung's target expert leaf, full = dp x B x (1+drafts)
 +- round 0, its every-row point at R = full
 |   +- full in a bin ................................ drawn at it, its routing recorded
 |   +- full in no bin ............................... refused, naming it, no routing
 +- either way, a point at each count n < full its steps ran, and at a request's rows
     +- n in a bin ................................... drawn at it, key holding T's digest
     +- n in no bin .................................. refused, naming it
fit ops --reach T: the leaf's family along B and pad = full - n, 0 at the every-row point
 +- a step at rung B stating n real rows ............. its point at (B, full - n)

  V4.1 DPA4, c128 rung 48: full = 4 x 48 x 6 = 1,152, past the 768 a c128 step routes,
     refused; the counts rung 48's steps ran, 768 at most, and 6 drawn at their bins;
     each rung-48 step priced at its own count's point, measured

measure ops --plan, a block drafter's expert leaf at a rung its steps ran, its pass
     drafts rows a request: no point stating no real rows
 +- round 0, at every request's rows, R = full ............. its pass's every row, pad 0
 +- a point at one request's rows and at each count of real requests its steps ran,
     R the target's rows for them, drawn at T where a bin holds the rows it routes
fit ops: pad = its pass's rows - the rows the point routed (real_rows)
 +- a step at rung B stating R ...... its point at (B, pass - ceil(R/(1+drafts)) x drafts)

  V4.1 DPA4 DSpark5, c128 rung 8: R = 126, 21 requests: 105 of its pass's 160 rows,
     pad 55

measure ops --plan --reach T, a prefill family of the target's expert leaf
 +- each point where Phase 1b's ladder, halving and filling put it, by its own G
     +- G in a prefill bin ............................ drawn at it, key holding T's digest
     +- G in none .............. uniform_ids, today's key; S's own point where S holds it
fit ops --reach T: one family along G, drawn inside the bins and uniform past them; a query
     between a drawn and a uniform neighbour of one kernel interpolates between them

compass fit ops DIR... [--reach F]...
 +- a point drawn at a table no F gives ............... refused, naming its digest
 +- an F no point drew at ............................. refused, naming it
 +- a family drawn at two tables, or two ways at a rung .. refused, naming both draws
 +- a prefill family drawn two ways within a bin its drawn points name .... refused, too
 +- else .. the price list, its params' reach: each F's digest, what it states, measured
measure ops --coverage, no table: a family drawn two ways at a rung or within a prefill
     bin refuses, else counts
```

**Simpler alternative.** Keep the uniform draw and scale the point's price by live over
uniform reach. The Ruling on #3945 has the bench draw; a scaled price is no measurement
at the point (principle 8), and it would scale the point's sorting and quantize kernels,
which read within 2.5 us of live (#3930). For V4.1, the target's routing alone in the
single-routing form, drafters and the price list as they were: it fails #5643's drafter
criterion, a drafter draw at the table, which #5431's replay check reads before #5660
plans and prices it, and the Ruling on #5431's price list naming its table. For
prefill, one set of bins a routing serving its decode and prefill points alike, as the
spike's single-routing table does: it fails D61's matched calibration population, a
decode point then drawing at prompt tokens' routing or a prefill point at decode's.

**Low confidence.** None.

**Residuals.** At 16 rows live's GEMM times fit about 6 reached experts
([#3930](https://github.com/jgong5/ATOM/pull/3930#issuecomment-7106719355)) against
#4346's 8 to 9, so a draw at live's reach may leave the GEMMs more than 20% over live's;
#4429's named result reads it, and an issue takes what is left. The busiest expert's
tokens are not drawn: a pool spreads a rank's routes about evenly, where live's busiest
takes 23 tokens at p90 against uniform's 5 at 64 EP8 rows, and 51 rows against 8 at V4.1's
c128 rung 8. V4-Pro's three hash layers reach near uniform (31 against the gated layers'
23 at 64 rows) and are priced at the pooled reach. Step C's pools, at #5075's share for
each rung rather than item 7's bins, read V4.1's target 5.5% over its replay at c128 rung
4, 5.6% under at rung 24 and 13% under at rung 32; by the Ruling on #5643 rungs 4 and 24
keep the pooled draw, nearer than uniform's, and rung 32 draws uniformly, 12% over, by the
Ruling on #5431; #5431's named result states each rung's pooled and uniform over replay,
the error left at each. A drafter's routed leaf other than a block drafter's is planned
and priced at every row of its pass, pad rows included. Until
the Ruling on #5075's pricer side lands, the fork/join floor's roofline prices uniform
reach. Another prompt set's routing is unmeasured.

At prefill, G no bin holds draws uniformly, where P's capture reads live reach at 0.59 to
0.69 of uniform's past G 1,024, so P's `fused_moe_` there keeps uniform's overpricing; the
traced P window of the
[Ruling](https://github.com/jgong5/ATOM/issues/5384#issuecomment-8041361217) attributes
the 2048-8192-token band's. A G between a family's last drawn point and its first uniform
one prices between the two draws. With P's band drawn, its per-step p50 still reads
+12.7% to +15.9% on #5384's reals, past the 5% #5101's A7 grades. The busiest expert's
prefill load is not drawn either: V4.1 DPA4's c128 capture puts 27 to 29 times uniform's
busiest load on it ([#5208](https://github.com/jgong5/ATOM/pull/5208#issuecomment-7941578702)).
A drafter's prefill routing is unmeasured.

**Dependencies.** #4346, the reach above (spike PR #4423, closed at `448122b1e`). #4428,
a steady 16-row run and the rows #3409's EP8 cells reach outside #4346's bins. #5075's
c128 capture and routing step C (spike PR #5208 at `task-5075` @ `487b24c050`),
read, not re-measured; the c8 capture is #5431's. #5384's c128 P routing capture, its
prefill table and its (b) units at the table, read, not re-measured (spike code
`5384/prefill-reach` @ `7bd9546890`, on #5075's pin, never landed).

**Summary.** Decode points of the expert leaf draw at the measured live reach of each
routing a table states, EP on or off, a drafter's at a point stating its real rows, at
each rung where that reads nearer the replay than uniform ids, and a prefill point of the
target's at rows a routing's prefill bin holds; `fit ops` names the tables its points
drew at. Non-goals: item 10's points, a drafter's prefill routing, the busiest
expert's tokens, a run summary naming op-level routing (#4195 states it per backend),
and re-timing #5075's store. #4429 built the EP draw. #5431 changes `bench/routing.py` (`Reach`:
routings, the single-routing form, the phase refusal, a draw at a routing and at `W = 1`,
a routing's `uniform` rungs), `bench/ops.py` (`at_reach` and `_reach`'s check at any EP
width, `Stub._route` for a drafter's real requests, `plan`'s real-row points past a
refused every-row point) and `exchange.py` (the table's digest), and adds V4.1 DPA4's
table under `scripts/compass/reach/` with README's V4.1 recipe passing it; it is accepted
on target and drafter `fused_moe_` at the table over the capture's replayed ids, c128
rungs 4 to 48 and c8 rungs 1 and 2, each rung's pooled and uniform over replay stated and
the nearer drawn, with EP8's points keeping their keys. #5644 changes `fit/ops.py`
(`--reach`, `main`'s table check, `fit`'s refusal of a family drawn two ways at a rung)
and README's EP8 and V4.1 fit lines; it is accepted on a fit over #5431's pooled
directories whose params name V4.1 DPA4's table. #5660, stacked on #5644, changes
`bench/ops.py` (the rows a point's leaf routed, `plan`'s block drafter's real-row points
in place of its every-row ones at a rung its steps ran, `coverage`), `fit/ops.py` (`fit`'s
`pad` off those rows) and `op_graph.py` (`_bound`'s block drafter's rows,
`drafted_rows`); it is accepted on c128's decode draft `fused_moe_` priced from a fit over
its `--plan` directories alone. A task stacked above #5644 changes
`bench/routing.py` (`Reach`'s `prefill` bins, in place of #5431's phase refusal, and
their refusal on a drafter's routing), `bench/ops.py` (`at_reach`'s prefill branch, by
the rows the leaf's ids hold) and `fit/ops.py` (`fit`'s refusal of a prefill family
drawn two ways within a bin), and adds P's DEPA2 table under `scripts/compass/reach/`
with a P recipe in README passing it; it is accepted on the target's prefill expert
leaf drawn within its bin's pools and keyed at the table at rows a bin holds, uniform
with today's key elsewhere and for the drafter, each refusal by name, and #5384's four
P reals re-priced from a store re-planned under the table, the 0-512-token band's
per-step p50 and each real's roofline share stated beside the spike's.

---

## D62. Two biases that must be modelled or excluded, not left to cancel

**1. Leading warmth does not transfer, and charging it is wrong.** The 27B sweep's first
three prefill steps cost **47.5 / 19.5 / 6.1 s** at 8 / 32 / 96 tokens where the same shapes
later cost **0.11 s**. Replaying that onto a simulated run's first step gives **+31.03%** on
the prefill total against a real cold start of 6.87 s. *"A server does a profile run and
captures graphs before its first measured step, so most of the process-level warmth is
spent by then; a sweep meets it head-on."*

**Decision:** the fit **measures and reports** its leading warmth and charges nothing
(`leading warmup in table = 3 steps totalling 72.80 s, not charged`). A per-deployment
`warmup_seconds` constant defaults to 0 — measured at 6.68 s on 27B TP=4 (steady to 1.3%
over four repeats), 0.01 s on the 0.6B.

**2. The prefill bias is shape-dependent, so scaling cannot fix it.** Split by the history
each chunk attends over:

| history band | chunks | error |
|---|---|---|
| 16k–50k | 44 | −1.16% |
| 50k–100k | 50 | +3.74% |
| 100k–150k | 11 | **+13.36%** |

Not extrapolation — the sweep has 16 samples in that band and reaches 258k. *"It is a
balance problem: 77% of the sweep sits in 16k–50k, the workload never goes past 131k, and
one linear coefficient is fitted across the whole range."*

**Decision:** report error **stratified by the axes the law is linear in**, not only in
aggregate. A single coefficient across a range the workload samples unevenly is a design
choice that must be visible.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D53 | Fit relative error, not absolute seconds, each equation divided by its price under the fitted coefficients, from its label until the prices settle. MAD outlier test on the same relative residuals, price less label over price. | 2026-09-18; revised 2026-11-14 (fitted price, #3383) |
| D54 | Prefill and decode fitted separately; decode per CUDA-graph rung with both coefficients per rung. Under TP, DP and EP, the step linear law is one per-rank law per engine config, which states the parallel layout, pools records and serves runs at prefixes of its capture ladder, with the DP-unified rung and the MoE row count as features (`T_moe`, EP on or off), captured on a real deployment at that layout and fitted by line-searched alternating max-affine regression, each vector on the rows it prices. Its label is one forward's device busy time, plus the device gap before it on a decode, with launch-exposed decodes cut and a decode's `propose` label cut where the device reached the pass before the host's draft copy wait, and on prefill a trace run's busy time per pass; host laws (`E`, `W_pre`, `W_launch`, `W_post`, and under MTP `W_inputs`, `W_pre` split at the MTP status wait, and `L_mtp`, the status copy's latency), each `(1, tokens, seqs)` per decode, output prefill and pure middle chunk (a middle chunk has no sampler launch, output or R1 wait, so its `W_post` is zero and not fitted), and `admit`, `(admits, uncached, cached)` over every kind, on what a forward's `E` spends admitting requests, which its kind's `E` is fitted without, are fitted beside it, keyed by host CPU, `atom` digest, model, engine config, device, software stack, torch and their own digest, the sha256 of the fitted `host` entry without its key, with no transfer; a run takes the host CPU and that digest from the laws, predicting the host they timed from any CPU. The step linear law's key holds its own digest too, the sha256 of the published law, so a refit whose law differs is another entry, of which the reuse check takes the newest. | 2026-09-18; revised 2026-10-01, 2026-10-09 (`T_moe`, #502) and 2026-10-11 (#815); label per step kind 2026-10-12 (#843); named 2026-10-14 (#952); `W_inputs` 2026-10-16 (#829); EP on 2026-10-15 (#627, #1106); engine config as the key 2026-10-16 (#973); machine-spec digest in the host-law key 2026-10-16 (#952); host-paced prefill cut 2026-10-24 (#1983); traced prefill 2026-10-24 (#2072); `L_mtp` and the decode draft-KV vector 2026-10-25 (#2080); output prefill draft-KV pass 2026-10-25 (#2100); a prefill launch the device held gives no `W_launch` 2026-10-26 (#2256); TP above 1 2026-10-30 (#2490); a short output prefill's propose pass split off 2026-10-31 (#2492), at the device's lag 2026-11-01 (#2572); a forward's admissions priced apart, `admit` 2026-11-02 (#2620), its intercept once a forward 2026-11-03 (#2705); device, software stack and torch in place of the machine-spec digest 2026-11-03 (#2716); the propose pass unsplit on trace runs 2026-11-06 (#2072); a decode's host-paced `propose` label cut 2026-11-06 (#2917); line-searched alternation, each vector on the rows it prices, 2026-11-06 (#2904); host-law columns from a model's launch features, the recorded graph sets in the host key, 2026-11-09 (#3068); `W_launch` less the launch thread's blocking HIP calls, the held cut gone, 2026-11-09 (#3069); the lead carried across the clocks' drift 2026-11-10 (#3096); the launch bound read before its event 2026-11-10 (#3133); a launch column's held-out error per launch path 2026-11-12 (#3088); DeepSeek-V4's split launch a launch feature 2026-11-12 (#3114); a fit at the pass limit ends there with its vector 2026-11-13 (#2906); a run at a prefix of the capture ladder served, and records at one pooled, 2026-11-15 (#3275); host laws drop no sample 2026-11-15 (#3383); the host CPU taken from the laws, 2026-11-10 ([#2899](https://github.com/jgong5/ATOM/issues/2899)); the laws' own digest in the key, 2026-11-25 ([Ruling on #4035](https://github.com/jgong5/ATOM/pull/4035#issuecomment-7152398301)); the step linear law's own digest in its key, 2026-11-25 ([#4124](https://github.com/jgong5/ATOM/issues/4124)) |
| D54.1 | A pipeline stage's step linear law and host laws price its own work, the receive and send of its handoff left to `15` D91: one entry per pipeline, a part per stage under `stages`, keyed above one stage by the pipeline width and each stage's layer span; prefill labelled from trace runs, each stage reduced on its own, the handoff in no pass; the draft law on the last stage alone; each stage's host `E` from its release. A stage's decode is cut. | 2026-11-24 ([#4050](https://github.com/jgong5/ATOM/issues/4050)) |
| D55 | Attention terms summed per request; the padding term is the rung's rectangle, not the batch's. A decode rung may add `rowmod(k)` (D61), and, given the model's routing, one MoE column, the step's real MoE tokens `n` or the experts `X` they reach, the step's DP dummy forwards counted in `X` as one token: the form of smallest step-weighted held-out error, no column among them, adopted with no bar. | 2026-09-18; revised 2026-10-14 (#941), 2026-11-01 (MoE column, #2493), 2026-11-03 (no bar, #2735; dummies in `X`, #2536) and 2026-11-06 (each form fitted on its own rows, #2904) |
| D56 | Distinguish rank deficiency from coverage gap: drop zero-variance features explicitly, report the condition number, and treat "widening the evidence does not move the error" as evidence the feature is wrong. | 2026-09-18 |
| D57 | Every fit reports provenance, sample count, dropped count, condition number and validity hull. Report an interval or report nothing. MAD rejection drops no host-law sample; the JIT cut keeps it. | 2026-09-18; revised 2026-11-15 (#3383) |
| D58 | Refuse rather than fall back on a step kind with no samples. The extrapolation guard is a convex hull or k-NN distance, never a per-feature bounding box; an out-of-hull step is priced `estimated` and unvalidated, its source naming the extrapolation, not refused, and graded by cost accuracy as well as reported apart. The step linear law refuses a discrete value it has no vector for, extrapolates outside its fitted hull, and is validated only inside the hull of its held-out steps; a vector it states `declared`, fitted on another subject, prices declared terms; a captured rung no record reached is filled from the fitted rungs beside it, declared and outside its hull. A law fitted on DeepSeek-V4.1 mono records keys each decode vector by rung and route, and fills a rung from its own route's fitted rungs only. | 2026-09-18; revised 2026-10-11 (#765), 2026-10-14 (#952), 2026-10-23 (#2011), 2026-11-02 (#2660), 2026-11-19 (#3737) and 2026-12-11 (#4667) |
| D59 | A family is validated on independently gathered data, never by LOO. Rank at least three candidates and report all held-out errors. A law that fits one axis is tested on a second before it ships. | 2026-09-18 |
| D60 | Laws are piecewise over dispatch bands read from recorded kernel identity. A query with no same-band bracket refuses. At the op level `measure ops` records each point's kernels and `fit ops` interpolates only between same-kernel neighbours, and across neither gap beside a hidden band or a point with a held-out error over 5%, holding out no point whose neighbours are one coordinate away on each side, one row's bytes for a collective whose ranks move the same rows (one byte for `all_gatherv`, `reduce_scatterv` and MORI); MORI at a shape stating G is a family of its own over EP times its largest rank's rows, undensified; the DP group's `all_gatherv` on RCCL and its `reduce_scatterv` are keyed by their split's rest, the rows its ranks but one hold where the others hold within a row of each other, a point's read from its leaf and a step's from every rank's rows, the kernel by the largest, any other split refused; a declined leaf falls to its analytical law, counted. An interpolated leaf is validated inside a held-out bracket on each line it interpolates along. | 2026-09-18; op level 2026-10-18 (#1489); declined lines 2026-10-19 (#1493), per gap 2026-10-25 (#2107); adjacent neighbours 2026-10-20 (#1746), a collective's 2026-10-22 (#1908); validated brackets 2026-10-23 (#2011); MORI at G 2026-11-18 (#3688); RCCL's DP gathers by split 2026-12-23 ([Ruling on #5356](https://github.com/jgong5/ATOM/issues/5356#issuecomment-7972223527)) |
| D61 | Treatments are stated and the calibration population matched; an assumed treatment is a property of the query, recorded in the run summary. Decode row order, worth 1.77× at a fixed multiset, is a decode feature, `rowmod(k)` in scheduled order, adopted per rung by a four-condition rule. Uniform routing of the MoE segment under DP and EP is an assumed treatment, at every granularity but a decode op point's expert leaf, a prefill op point's target expert leaf at rows a prefill bin holds, and a DP prefill op point's block drafter's expert leaf, of a routing a reach table states (D61.1); a decode rung's MoE column counts experts under it, and the skew it cannot see is counted in the error budget, each record's held-out p50 per rung reported, not gated. An eager DP dummy, and a decode that replays no graph while a peer prefills, are priced 0 s under assumed treatments of their own. | 2026-09-18; revised 2026-10-01, 2026-10-14 (#941, #952), 2026-10-22 (#1959), 2026-11-01 (#2493), 2026-11-02 (#2660), 2026-11-03 (#2735), 2026-11-06 (`rowmod` fitted on its own rows, #2904), 2026-12-03 (EP op points, #3945), 2026-12-24 (decode op points with EP off too, #5643) and 2026-12-24 (prefill op points at a bin of G, #5384) |
| D61.1 | `measure ops` draws a decode point's expert ids at the model's measured live reach: a reach table given by `--reach`, its model, EP width (1 with EP off) and drafts the run's, states routings, each (experts, top-k) the run's target's or drafter's, with decode bins of real rows, live over uniform mean experts reached per rank, its single-routing form read as one routing; a routing's bins run contiguous from one request's rows in its pass, each row count a step holds read in the ungraded capture holding most of its steps and within 2% of its bin's share, a bin from one capture, a count no step holds in the bin growing over it; at a decode point the expert leaf (an expert-mask leaf or aiter's fused MoE) of a stated routing draws within a pool of each rank's experts sized to its bin's reach, a drafter's only at a point stating real rows, by its pass's rows for those requests, its other rows routed to no expert; rows no bin holds refuse the point, and `--plan` still places a rung's real-row points where its every-row point refuses so; at each decode rung a routing draws whichever of that draw and uniform ids reads nearer the rung's replay, its `uniform` listing the rungs drawn uniformly, with no 5% bar; the table's digest is in the point's key. A routing may state prefill bins of G, the rows the EP group's MoE routes in a prefill step, cut at fixed edges from an ungraded prefill capture, each its steps' mean; at a prefill point the target's expert leaf draws at the prefill bin holding the rows its ids hold, uniformly where none does, with no replay choice, and `prefill` on the drafter's routing refuses. Other leaves, a prefill point at rows no prefill bin holds or of the drafter's but a DP prefill's block drafter's, a routing the table leaves out, a drafter's point stating no real rows and a run given no table draw uniformly. A point stating real rows records those its expert ids routed; at a rung its steps ran, `--plan` measures a block drafter's expert leaf at every request's rows, one request's and each count of real requests the steps ran, and at no point stating none, `fit` reads its `pad` off the rows each point routed, and the pricer asks it at its pass's rows for the step's real requests; a DP prefill's block drafter's draws at its routing's decode bins at its group's batch, every row of its group's pass real, at a point stating every request's rows. `fit ops --reach` names each table's digest and `measured` and refuses a point drawn at a table not given and a table no point drew at; `fit` refuses a family drawn at two tables, or two ways at one rung or within one prefill bin. | 2026-12-03 ([Ruling on #3945](https://github.com/jgong5/ATOM/issues/3945#issuecomment-7298861551), #4346); revised 2026-12-24 ([Ruling on #5431](https://github.com/jgong5/ATOM/issues/5431#issuecomment-7981569608), [Ruling (auto)](https://github.com/jgong5/ATOM/issues/5431#issuecomment-8014014768), [Ruling on #5643](https://github.com/jgong5/ATOM/issues/5643#issuecomment-8019130428), [Ruling on #5384](https://github.com/jgong5/ATOM/issues/5384#issuecomment-8037530024)) , 2026-12-26 (a block drafter's leaf at real rows, #5660) and 2026-12-29 (a DP prefill's block drafter's leaf at its group's rows, [Ruling on #5075](https://github.com/jgong5/ATOM/issues/5075#issuecomment-8083495313)) |
| D62 | Leading warmth is measured and reported, never charged. Error is reported stratified by the axes the law is linear in. | 2026-09-18 |

---

## TODO register

This topic's items only. The consolidated register across all topics, with the
load-bearing assumptions and their check plans, is [`12_open_items.md`](12_open_items.md).

| # | Item | Why deferred |
|---|---|---|
| T29 | Choose the hull implementation (convex hull vs k-NN distance threshold) and its threshold | needs one calibration corpus to tune against |
| T30 | Enumerate candidate laws per leaf family, with their held-out validation shapes | needs the leaf list frozen (`04` T3) |
| T31 | Test raggedness, cached fraction and chunk-position for treatment status | each needs a controlled experiment like the row-order one |
| T32 | Decide whether the step linear law is derived from the op level's composed prices or fitted independently | `04` T8; if derived, most of this document applies only to leaves |
| T33 | Establish `warmup_seconds` for Qwen3.8-27B under the current stack | per-deployment constant, currently defaulting to 0 |
