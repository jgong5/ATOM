# ATOM Compass — Design Topic 22: Empirical Op-Level Pricing on DeepSeek-V4.1-Flash's Cell A v2 D Configuration and Its 1P1D

**Status:** drafted 2026-12-20 by an AI assistant for the design issue
[#5102](https://github.com/jgong5/ATOM/issues/5102), under the umbrella
[#5101](https://github.com/jgong5/ATOM/issues/5101), whose requirement this topic walks
through the op-level path. The [Ruling on #5102](https://github.com/jgong5/ATOM/issues/5102#issuecomment-7880565917)
sets its targets. Code is cited at `origin/feature/atomcompass_new` @ `65eb826a5` and at
the pin `2169599ae` (#5115), which the spike [#5075](https://github.com/jgong5/ATOM/issues/5075)
chose; where the two differ, the text says which. Its tasks are cut from *Summary*.
Revised 2026-12-21 for the design issue [#5225](https://github.com/jgong5/ATOM/issues/5225)
by the [Ruling on #5206](https://github.com/jgong5/ATOM/issues/5206#issuecomment-7899419392):
A3 reads e, h and f off the reals' own records (D160), and the record replay leaves A3
(D157); that revision cites code at `ee0d8f8c7e` and at the pin.
Revised 2026-12-22 for the design issue [#5382](https://github.com/jgong5/ATOM/issues/5382)
by the [Ruling on #5101](https://github.com/jgong5/ATOM/issues/5101#issuecomment-7947848781):
the 1P1D under A6 to A8 (D174, D175; D154, D154.1 and D159 extended to the spike #5384);
that revision cites code at `ebb603787` and at the pin.

#5101 asks that Compass's empirical op-level backend price every step of
DeepSeek-V4.1-Flash's Cell A v2 D configuration (four MI355X, `-tp 4
--enable-dp-attention`, fp8 KV and index cache, DSpark 5 drafts at forced acceptance
3.51, `--level 3`) at cells c8 and c128, within its acceptance items A1 to A5. The spike
#5075 runs every check and owns its steps, data paths and GPU budget; this topic says
what carries each item, settles what no issue settles yet, and maps the rest to issues.

The Ruling on #5101 adds the 1P1D under A6 to A8, per side and against each fresh real
alone: P on Cell A v2's P configuration (DEPA2: two cards, `-tp 2 --enable-dp-attention
--enable-expert-parallel`, MoRI), D on the D configuration above, Mooncake KV transfer
and Store, c8 and c128, at the same pin and ports. The spike
[#5384](https://github.com/jgong5/ATOM/issues/5384) runs those checks and owns its steps,
placement (pit2 for measure-ops units after its cross-cluster check, AAC for the pair's
records) and GPU budget; [#5383](https://github.com/jgong5/ATOM/issues/5383) lets one run
price each side from its own price list. Both run ahead of this revision, by the Ruling.

Principles in force: agent-team's default list and this design's own (`README.md`,
*Design principles*). Principle 6 (refuse rather than guess, and report every fallback's
share), principles 7 and 8 (decomposition and source, #5101's goal 4) and principle 9
(model the engine as it is meant to run) decide most of what follows.

---

## The path

Every acceptance item reads one path. Each check's table is the spike's script under
`spike/dsv41_op_level/`, as #5101's Acceptance says; `python -m compass.tools.validate
CELL` grades A4 and A5.

```
  pin 2169599ae, plus each Compass-only fix ported onto it (D154);
  grading round k on its own store S[k], S[0] = #5075's store S (D154.1)
    |
    +-- [GPU] two c8 and two c128 reals, 1800 s ---------- [GPU] two 3600 s reals a cell (A5)
    |
    +-- [CPU] trace ops --population (the reals), --width (every rung) -> store S
    |
    +-- [GPU] measure ops --plan, one unit a decode rung, one prefill, one for collectives
    |     [CPU] fit ops -> price list, keyed by the pin's ATOM digest
    |
    v
  OpGraphBackend, leaf by leaf: the price list; else the leaf's roofline (analytical
  fallback); else the step is refused
    |
    +-- re-price each real's own steps (validate.cost.cost_accuracy) ... A1 reals, A2
    +-- its host labels and frontend stamps priced by the host laws (D160);
    |     e, h and f off the reals, no run of the simulator .................... A3
    +-- compass run --op-graph at c8 and c128, 1800 s, three times ...... A1 sims, A4
    +-- compass run --op-graph at c8 and c128, 3600 s, once (D158) ............. A5
```

The 1P1D reads a second path, at the same pin, its tables the spike #5384's script under
`spike/dsv41_pd_op_level/`:

```
  pin 2169599ae, #5075's ports, #5213, #5276 and #5383 ported (D154);
  grading round k on its own store SPD[k], seeded with #5075's D entries (D154.1)
    |
    +-- [GPU, AAC] P's memory readings (compass measure memory; D's are #5075's);
    |     the pair's calibration records, then two c8 and two c128 1P1D reals,
    |     1800 s: P on two cards of one node, D on four of another, Mooncake KV
    |     and Store over RDMA between them
    |
    +-- [CPU] pair/fit.sh over pd.json: each side's step and host laws, the host
    |     laws alone pricing here; calibrate.sh's params step (fit_admit.py,
    |     aps_fit.py, pwfit.py): P's admission, start and wake; writes_fit.py:
    |     the KV link; rdma_link.py nic: its NIC rate; fit_offload: the Store
    |     entry (D175)
    +-- [CPU] trace ops per side -> SPD[k]
    +-- [GPU] measure ops --plan: P's kinds and D's top-up on pit2 where #5384's
    |     cross-cluster check passes, P's collectives on AAC
    |     [CPU] fit ops -> P's price list (dp 2, EP on), D's (dp 4: #5075's key)
    v
  each side's OpGraphBackend from its own layout's list (D174); else the leaf's
  roofline; else the step is refused
    |
    +-- re-price each real's steps, side by side (cost_accuracy) ...... A6 reals, A7
    +-- compass run --op-graph, the pair, c8 and c128, 1800 s, three times:
          KV on inter_node, a D rank's NIC shared; LP mooncake_store; LP fabric
          off (D175) ................................................. A6 sims, A8
```

## Targets

[`README.md`'s acceptance targets](README.md#acceptance-targets) bind. At the pin,
`compass/tools/validate/runs.py: TARGET` and `END_TO_END` still grade TTFT at 15% and
latency at mean and p50; [#5148](https://github.com/jgong5/ATOM/issues/5148) brings
`validate` to the targets and reaches the graded tree as a port (D154). `08` D45.1 and
`07` D119 still grade median TPOT within 5%; [#5176](https://github.com/jgong5/ATOM/issues/5176)
asks the owner to reconcile them with the Ruling on #5102.

---

## Scenarios

Each diagram walks one acceptance item to its outcome. A bracket names the issue that
carries a step; "pin" marks one landed at `2169599ae`.

### A1. Coverage: no refused step, analytical fallback at most 5% of priced seconds

```
  a real's step (re-priced) or a simulation's step
    |
    v
  each DP rank's graphs in S[k]? ----no---> lazy trace in its own process [#5125]
    |                                          | fails -> the run ends, naming it [#5126]
    v                                          v
  each leaf: an op-work rule?  --no--> refused step: A1 fails, its kind is filed
    |   [#4788, #5072 pin; #3007's kinds among them]
    |   a DP prefill's drafter at its rows, or at its target's G [#4283, #5106 pin]
    v
  price list answers at the leaf's (T, B, G, context)?
    |-- yes --------------------------------------> measured or estimated seconds
    '-- no: G off the points at its T [#3702, #4282: D155],
            or past the plan's range --------------> roofline: analytical seconds
    v
  per row (cell, stage, label), G bins beside: refused = 0 and analytical / priced
  <= 5%; reals: cost_accuracy's declines and methods; sims: re-priced step records
  beside the run summary's seconds_by_method and fallback_reasons
```

The reals are measure ops' own plans, so every in-sample prefill (T, G) is a measured
point; a decode rank's G off its default is not (#4282), and the simulations reach
prefill pairs no real planned (#5075 steps 0.5 and 0.6).

### A2. Device accuracy: total and per-step p50 within 5%, per cell, stage and label

```
  a real's steps, dp0..dp3, one step index
    |
    v
  step_labels.label_run: label = the smallest rank's device time
  OpGraphBackend: price = the costliest rank's, target and draft apart
    |
    v
  error = price / label - 1, per step
    |
    v
  per cell x stage (prefill, decode, mixed) x label (target, draft):
  total error and per-step p50 within 5%
```

What can move it, each measured by #5075 before any fix: the indexer at a
32768-token prefill timed as three calls [#5099: D156]; Inductor's fusion at `--level 3`
against leaves measured at `--level 0` [#3667], measured by step 0.3's level-0 records;
the DSpark draft-KV tail at a replayed prefill [#4606]; the DP group's prefill phase
premium, which no op term carries (D159), binned by step 0.5.

### A3. Residual: |e + h + f| at most 10% per cell and metric

```
  a cell's graded reals, each on its own record (D160): the steps of the
  client run validate grades; the intake stamps and tokenizer calls of its window
    |
    +-- device: each step's price - label, target and draft (cost_accuracy) --> e
    +-- host: W_pre, W_launch, E_out, W_inputs, law - label, rank mean -------> h
    +-- frontend: http_intake and tokenizer against their fits' samples ------> f
    |   each over B, the same samples' real seconds added
    v
  each metric's population           steps (e, h)        frontend (f)
    TTFT p90                         prefill, mixed      intakes, calls but decode
    TPOT p90                         decode              none
    request, output-token throughput every step          intakes, every call
    |
    v
  per cell (c8, c128): |e + h + f| <= 10% for each metric; beside it, derived and
  not gated, A4's error less e + h + f, a throughput's error taken on its
  reciprocal, the reals' mean over the simulation's value [#5075 step 0.5]
```

Worked by hand on #5075's c8 real1 at the pin, round 0's store and the re-keyed host
laws `f0181b0013ab`: one decode step and one request. Round 0 has no price list (#5187), so
e here is the roofline's; the figures show the arithmetic and grade nothing, and c8 real1
is a void real (#5208: in-window compiles), its step outside them. The step is the middle
one of the graded client run's decode steps that two or more ranks ran: step 77412, ranks
1 to 3 each decoding one request at rung 1. The request is the first lone one
(`_intakes`) after that step's entry whose intake holds a lone tokenizer call other than
a decode: 3.44 s later, a 404,003-byte body. Inputs, script and output: #5225's PR.

| sample | real, ms | priced, ms | priced less real, ms | term |
|---|---|---|---|---|
| device: target, draft | 8.752, 0.696 | 5.152, 0.360 | -3.937 | e |
| host, mean of the three ranks: `W_pre`, `W_launch`, `E_out`, `W_inputs` | 0.697, 2.126, 0.282, 0.202 (3.306) | 0.599, 2.452, 0.302, 0.464 (3.818) | +0.512 | h |
| frontend: intake (loop CPU and its template render), `encode_batch` of 192 tokens, `segment`'s own work | 3.949, 0.387, 0.558 (4.894) | 3.193, 0.906, 1.155 (5.255) | +0.360 | f |

- TPOT p90 reads the step alone: B = 9.448 + 3.306 = 12.754 ms; e = -3.937 / 12.754 =
  -30.9%, h = +0.512 / 12.754 = +4.0%, e + h = -26.9%.
- The throughputs read the step and the request: B = 17.649 ms; e = -22.3%, h = +2.9%,
  f = +2.0%; e + h + f = -17.4%, which is 14.584 / 17.649 - 1, the three models' priced
  seconds over the real ones. Run at those seconds alone, a simulation's throughput would
  read 17.649 / 14.584 - 1 = +21.0% over the real; its A4 error on the reciprocal is
  -17.4%, and the rest 0.
- TTFT p90 reads the request beside the prefill and mixed steps, not beside this step.

### A4. Short simulations: four metrics within 10% of the fresh reals

```
  compass run --op-graph, c8 and c128, seed 0, 1800 s, --on-refusal abort,
  host laws re-keyed to the pin (#5075 step 0.4), three runs each
    |   lazy traces [#5125, #5126]
    v
  CELL = op_graph/ + real1 + real2   (the 1800 s reals)
    |
    v
  validate CELL: graded at p90, one 10% target [#5148, ported: D154]
    |   refused if the run refused a step or had no host laws
    v
  TTFT p90, TPOT p90, request and output-token throughput: inside the real
  spread or within target
```

A price list fitted on the cell's own reals is graded: `validate.runs._not_graded`
refuses a backend whose inputs served the graded traces, and a price list's report states
no inputs (`compass/engines/atom/drive/runfile.py: _backend` reads them from it;
`compass/cost/artifacts/publishing.py: publish`, at the pin
`compass/pricing/step/fit/publish.py: publish`, writes `fit ops`' report without them).

### A5. Full-length run: the same four metrics on 3600 s cells

```
  two 3600 s reals a cell, spaced: c8, c128, c8, c128 (#5075 step 0.8)
    |
    v
  one compass run --op-graph a cell at the pin, its round's price list (D158)
    |   shapes past the population: lazy traces [#5125]
    v
  validate CELL at p90 [#5148]; its fallback rows beside the grade
  spike script: TTFT per 150 s window; when c128's 393-session trace wraps
```

### A6. PD coverage: per side, no refused step, roofline at most 5% of priced seconds

```
  a 1P1D real's step (re-priced) or a pair simulation's step, P's or D's
    |
    v
  its side's graphs in SPD[k]? ----no---> lazy trace in its own process [#5125]
    |
    v
  each leaf: an op-work rule?  --no--> refused step: A6 fails, its kind is filed
    |   P's leaves at DEPA2 [#5384 gap 2]: the router and top-k at a rank's
    |   rows, the shared expert at TP 2, MoRI's quantization and exchange,
    |   fused_moe_ on 192 local experts, heads sharded two ways
    v
  its side's price list (D174) answers at the leaf's point?
    |-- yes ------------------------------------------> measured or estimated
    '-- no, or the side has no list ------------------> roofline: analytical
    v
  per side, per real and per simulation run: refused = 0 and
  analytical / priced <= 5% [#5384 table 1 for the reals, table 3 for the runs]
```

A point measured on pit2 prices an AAC real only for the kinds #5384's cross-cluster
check passes (its step 0.4); the others are measured on AAC. A point's key holds its
platform fields, so a pit2 point that keys apart would not answer at all.

### A7. PD device accuracy: total and per-step p50 within 5%, per side, on each real

```
  a 1P1D real: P's steps (prefill: target and the drafter's pass),
  D's steps (decode: target and draft)
    |
    v
  step_labels.label_run: label = the side's smallest DP rank's device time
  its side's price list: price = the side's costliest rank's
    |
    v
  error = price / label - 1, per step
    |
    v
  per real alone x cell x side x stage x label: total error and per-step p50
  within 5% [#5384 table 1; its attribution table beside, by op kind]
```

D runs no prefill row in the pair, so the decode wait through a colocated prefill, most
of Cell A's c128 TPOT miss (#5208), does not arise. P's MoE runs at EP 2 through MoRI,
so a reach table at D's width does not serve P's `fused_moe_` (#5384, its Reuse table).

### A8. PD short simulations: four metrics within 10% of each real alone

```
  compass run --op-graph, the pair, c8 and c128, 1800 s, --on-refusal abort,
  three runs a cell; each side's host laws (pair/fit.sh over pd.json); P's
  admission, start and wake params (calibrate.sh's params step)
    |   each side's KV pool sized by its own memory readings: P's measured on
    |   AAC [#5384 gap 5], D's #5075's; validate grades no run on assumed ones
    |   P's forwards from P's list, D's from D's (D174)
    |   KV: each P rank's writes into a D rank on inter_node, its NIC shared;
    |   Store: LP mooncake_store, P's puts and gets on its own lanes (D175)
    v
  CELL = one run + the cell's two 1800 s 1P1D reals; validate CELL once per run
    |
    v
  runs._grade: the run's distance to each real apart; "inside the real
  spread" or "within target" only when each distance is within 10%
    |
    v
  per cell, metric and run, against each real: TTFT p90, TPOT p90, request
  and output-token throughput within 10% [#5384 table 2]; beside, not gated:
  KV write-done per D rank, replayed against real; Store hits and loads
```

`compass/tools/validate/runs.py: _grade` keeps the distance to each real (`result`),
calls a cell whose reals spread past 10% `ungradeable`, and passes a run inside the spread
or within 10% of every real, so its verdict is A8's bar for that run; table 2 prints the
distances.

### The FIX loop: each fix ported and the gates graded again

#5101's Scope takes in "the issues a FIX verdict files, each fixed and the gates graded
again".

```
  round k: the pin plus ports 1..k, on its store S[k]
  (round 0: the pin alone, on #5075's store S)
    |
    v
  #5075's tables and validate CELL over S[k]: A1 to A5
    |-- every gate met ----------------------------------------------> GO
    |-- a failed gate's main cause is no fixable hole ---------------> STOP
    |-- its main cause is a DP bias a runner rule could carry -------> the owner rules
    '-- each failed gate traced to a hole: FIX, its issue filed (D159)
          |
          v
        the issue's PR lands on the integration branch
          |
          v
        port k+1 on the spike branch, naming that PR (D154)
          |-- it moves atom_digest ----------------> re-pin: the owner's call
          v
        S[k+1] = S[k]'s entries copied, less those port k+1 re-makes (D154.1):
        the price list always, the op graphs when it changes a trace,
        the points of the leaves it re-times
          |
          v
        [CPU] trace ops into S[k+1], when it changes a trace
        [GPU] measure ops --plan over the same plans: only the points S[k+1] lacks
        [CPU] fit ops -> S[k+1]'s price list
          |
          v
        round k+1: the same reals; re-pricing with e, h and f, simulations
        and validate CELL again, over S[k+1] -------------------> back to the top
```

The reals stay through every round: a port leaves `atom_digest`, under which they
recorded, as it was.

The 1P1D runs the same loop on #5384's tables and its own stores SPD[k], with A6 to A8
in place of A1 to A5 (D154, D154.1, D159). A FIX round of the pair takes every port
landed since, #5075's D-side fixes included, and grades the same 1P1D reals again.

---

## Decisions

### D154. The graded tree is the pin plus ported Compass-only fixes

Every check runs at `2169599ae` plus, for each fix the open work lands, a commit on the
spike branch that ports it and names its landed PR. Each port states that `atom_digest`
is unchanged and which artifacts it re-makes (D154.1). `validate` runs there too. A fix
that changes what `atom_digest` reads is a re-pin, which the owner decides.

This departs from #5101's Goal 1, which reads "at a pinned integration tip": once a fix is
ported, the graded tree is a spike-branch commit no integration tip holds. The pin
stands by the [Ruling on #5075](https://github.com/jgong5/ATOM/issues/5075#issuecomment-7881774472)
of 2026-12-20 (pin and readings kept), and stage A's reals record at it (#5075 step 0.2:
every later step runs at the pin); Scope's fixes, "each fixed and the gates graded
again", reach it only as ports.

- Basis. code: `compass/engines/atom/run/__init__.py: atom_digest` reads `atom/` less
  `COMPASS_ONLY`, and those three files of the top-level `compass/`, `core/runtime.py`,
  `core/time_shim.py` and `core/zmq_shim.py`, less the names `COMPASS_ONLY` lists
  (`atom_text`); `compass/engines/atom/drive/runfile.py: _price_list_key` keys the price
  list by it, and host laws key the ATOM source too. `6b54425182` (#5048) follows the pin
  on the integration branch, so every later tip holds it. `validate CELL` builds its
  op-graph backend as `compass run` does (`compass/tools/validate/__main__.py`). #5075
  step 0.2 never merges the integration branch into the spike's.
- Rejected: re-pin at a tip holding the fixes. It holds #5048, which moves the digest:
  reals, readings, host laws and price list refuse, and stages A and B run again, 65 to
  148 GPU-h by #5075's budget, plus the kinds #5048's standalone indexer renames.

**The 1P1D (#5382).** #5384 grades at the same pin and #5075's ports, plus the landed
#5213 and #5276, which P's fit needs, and #5383 once it lands (its step 6 prices with it),
each a port naming its PR. D's price list key is then #5075's, and D's decode points
answer the pair's D steps as they stand.

- Basis. code: none of #5383's files (`compass/engines/atom/drive/runfile.py`,
  `compass/engines/atom/run/__init__.py`, `compass/tools/validate/__main__.py`) is one
  `atom_digest` reads, and `_price_list_key` keys by the digest. The Ruling on #5101: "at
  the same pin and ports".
- Rejected: grade the pair at the integration tip, where #5383 lands. The rejection
  above holds: the digest moves, and D's list and decode points, #5075's, would be
  measured again for the pair alone.

### D154.1. Each grading round reads a store of its own

Round k grades on its store S[k]; S[0] is #5075's store S. S[k+1] starts as a copy of
S[k]'s entry directories less every entry port k+1 re-makes: the price list always; the
op graphs when the port changes what a trace records; the op points of the leaves it
re-times, found by the token `measure ops` writes beside each point's op in its units'
`ops.jsonl`. Round k+1 then traces into S[k+1] (CPU), runs `measure ops --plan` over the
same plans, which measures only the points S[k+1] lacks (GPU), and fits S[k+1]'s price
list (CPU). Its run files, re-pricing and `validate` read S[k+1]; S[k] stays as round k's
grades read it. The copy may hard-link, since a published entry is never written again.

- Basis. code: a port of the capture moves the op graph's key alone, as does an edit to a
  datasheet property a trace declares (`07` D41), and any other Compass-only port moves no
  artifact key.
  `compass/pricing/op/capture/__init__.py: graph_key` keys an op graph by the files its
  trace ran under the roots `ROOTS` holds: `atom`, `aiter`,
  `compass/engines/atom/capture` and `compass/pricing/op/capture`;
  `compass/engines/atom/bench/ops.py: point_key` keys a point by the run's ATOM source
  (`run_fields`) and the point's shape, context and leaf; `_price_list_key` keys by
  `atom_digest`. `compass/cost/artifacts/store.py: ArtifactStore.publish` refuses a
  second entry at a key (`_refuse_overwrite`). So on S itself `fit ops` is
  refused, `measure ops` takes a stored point in place of measuring it
  (`bench/ops.py: plan` and `main` skip a point whose key the store holds), and, unless
  the port is of the capture, `trace ops` is refused and a run's `capture.lookup` answers
  from the old graph. The store has no index, and each entry restates its key and its
  members' digests (`store.py`'s module docstring), so a copied entry reads back as
  published; #5075 step 0.3 already copies S to the GPU node.
  principle: README principle 8 (each round's grades name a store that still holds what
  they priced); README principle 10 (costly measurements reused and stated where used:
  each round names what it copied and what it re-made); Measure first; prefer two-way
  doors (a port that misfires is backed out by grading on S[k] again).
- Rejected: remove the re-made entries from S and publish again in place. No copy, but
  round k's grades then name a store that no longer holds what they priced, so #5075's
  reproduction from the stores its PR names fails for every round but the last. Keying
  the three kinds by the Compass source too costs more: a key change every campaign's
  store reads, after which every port re-makes every entry, its GPU points included.

**The 1P1D (#5382).** The pair's rounds read stores of their own, SPD[k], never #5075's.
SPD[0] holds #5075's latest graded store's D entries (D's price list, op graphs and decode
points), copied as above, less those the pair's ports beyond that round re-make, so D's
list is fitted again over the same points where the ports differ; P's op graphs, points
and price list are made into it. A FIX round of the pair makes SPD[k+1] from SPD[k] by
the rule above.

- Basis. code: `ArtifactStore.publish` refuses a second entry at a key, and D's list key
  holds no Compass source (`_price_list_key`), so a refit of D's list under the pair's
  ports would be refused in #5075's store at #5075's own key. A non-collective point
  answers at every layout (`compass/pricing/op/exchange.py: point_key`, at the pin in
  `bench/ops.py`), so #5075's points serve P's leaves of the same signature. principle:
  README principle 8, as above.
- Rejected: publish P's entries into #5075's current store. P's keys are new and would
  be taken, but D's refit would not, and each campaign's reproduction would hang on when
  the other wrote.

### D155. G keys a leaf only where its signature holds the gathered rows

In a DP step whose MoE gathers off its default, a leaf is priced from a `G` family only
where its signature holds the gathered rows, at prefill and decode alike. Every other
leaf prices from its G-free family at its own rows. The plan measures the G-keyed leaves
over the G range the graded steps reach. This one rule closes #3702's prefill hole and
#4282's decode hole.

- Basis. code: `compass/pricing/op/fit/ops.py: PriceList.price` appends ` G=<g>` to the
  shape of every non-collective leaf of such a step, `family` heads it `<phase> G`, and
  `interpolate` declines outside the measured range; `compass/pricing/op/op_graph.py:
  gathered_off_default` sets G for the whole step. #4282's evidence: 6 of 48 target
  kinds differ between `decode B=1 G=16391 V=0` and `decode B=1 V=0`. principle: High
  cohesion, low coupling (one rule over the class). The Ruling on #3702 (2026-12-19) has
  the planner brief it once this topic lands.
- Rejected: plan every (T, G) pair the graded steps reach, #3702's first option. It
  measures again leaves whose work does not change with G, and a simulation reaches
  pairs no real planned.

### D156. The bench times the indexer bands ATOM calls

At a 32768-token prefill over 8192 cached tokens, `measure ops` times a layer's indexer
band leaves as ATOM's two calls over the step's rows, [0, 26112) and [26112, 32768), not
as three (#5099).

- Basis. reference: `07` D38, Phase 1b times each leaf from its contract at a point
  ATOM's runner prepares. #5099's evidence: the point times 26112 + 6528 rows and 128
  rows apart, where ATOM's `fp8_rows` cuts 26112 + 6656. principle: README principle 6.
  The Ruling on #5099 (2026-12-19) has the planner brief it once this topic lands.
- Rejected: state the third call as a known gap. No code, but every priced T = 32768
  step carries a call ATOM does not make, unmeasured and unnamed.

### D157. A record real is replayed by its own client, aligned at its first intake

A record real's replay is a simulated run whose run file names the real's `steps/` as
`replay`, as `scripts/compass/parity_one_node.sh` writes one, with the real's own
`client.sh` command as its client. The replay cuts the record's steps before the graded
client run's first HTTP intake (`intake.stamps`) and aligns that intake with the
simulated run's own first, in place of `arrivals.json`. The graded window is the client
run `validate.runs` splits. No real holds `arrivals.json`. #5129 built it (#5207).

Revised 2026-12-21 (#5225, Ruling on #5206): the replay no longer serves A3, which reads
e, h and f off the reals' own records (D160). A replay holds only while both runs batch
alike, under stated arrivals. `ReplayHost.charge` ends step i at the real step i's return,
by index; under a closed-loop client, as `client.sh` drives, any difference other than
device time re-batches the simulated run, so its steps part from the real ones and the
replay measures how far the two schedules part, with host time at its real value and the
frontend charged nothing. On c8 real1 (#5206) the batches part at step 0, where the
replay's warmup sends its eight requests to all four ranks at once, and 25,265 of a DP
rank's 138,118 steps end late, the worst by 19.44 s. The replay stays for scheduling
parity (#5221).

- Basis. code: `compass/engines/atom/parity/replay.py: ReplayHost` takes its origin from
  `arrivals.json`, or without it from `graded_intake` (#5207), and its `charge` ends
  step i at real step i's return; `compass/cost/records.py: read` (at the pin
  `compass/engines/atom/parity/__init__.py: read`) cuts the steps before the first send
  only with `arrivals.json`; `compass/tools/validate/runs.py` refuses a record holding it;
  `compass/engines/atom/drive/record.py` writes `steps/intake.stamps`, and
  `compass/engines/atom/run/__init__.py: _stamp_sim_intake` stamps a simulated run's
  intakes on its LP clock; `scripts/compass/parity_one_node.sh`'s run file names
  `replay` and `step_stub` and no host laws, and `compass/core/loop.py: HttpChannel`
  charges no intake where no `http_intake` term is stated. A record keeps each
  request's body size, not its body, so only aiperf can send the same AgentX requests
  again. The revision: the Ruling on #5206.
- Rejected: write `arrivals.json` from the intake stamps and send open loop through
  `parity.traffic`. Its LP sends its own synthetic prompts, not the AgentX sessions, and
  `validate` would refuse the real holding the file.

### D158. A5's simulation prices from A4's price list; the spike's script reports its windows

A5's simulation prices from its round's price list (D154.1), which the 1800 s reals'
plans measured, with lazy traces for shapes the population lacks. `validate CELL` prints its fallback share and
refusals beside its grade. The spike's script reports TTFT per 150 s window and when
c128's 393-session trace wraps.

- Basis. #5101's A5: "one op-level simulation of them at the same pin", and its
  Acceptance names the spike's script for every table. principle: Measure first (the
  3600 s run's own fallback share says whether its longer contexts leave the plan);
  README principle 6; KISS and YAGNI (the window table has one user).
- Rejected: trace and measure the 3600 s reals' plan before simulating, which spends GPU
  before any data asks for it; and `validate` rows for the window table, code with one
  user.

### D159. Holes only data shows wait for #5075's tables and a FIX verdict

#3667 (Inductor's fusion at `--level 3`), #4606 (the draft-KV tail at a replayed
prefill), the DP prefill phase premium at op level, and decode error by ranks running
are not briefed ahead of #5075's steps 0.3 and 0.5 to 0.7. A FIX verdict names those a
failed gate traces to. A DP bias that a runner rule over op terms could carry waits for
the owner's ruling, as #5075's named result says. An issue assigned to another login
(#3667 and #3007 to jgong5, #4606 to PerryZhang01) is reassigned by the owners before a
run of #5101's acts on it.

- Basis. #5101's Scope: the open work includes "the issues a FIX verdict files". code:
  `compass/engines/atom/runner/overrides.py: phase_wait` sums only `HISTORY_TERMS`
  and a step law's `EAGER_TERMS`, step-linear term names, so an op-level run adds no
  phase wait whatever `COMPASS_PREFILL_PHASE_MAX` says. principle: Measure first. Overlay
  (`.claude/agent-team.md`, *Several owners*): a run acts only on issues assigned to its
  own login.
- Rejected: brief them all now. #3667 is a design question by its labels, and its size
  at this cell is what step 0.3's level-0 records measure; the others key on bins only
  step 0.5 prints.

**The 1P1D (#5382).** The same holds for #5384's tables. P's `fused_moe_` beyond its
routing-capture points, MoRI's overlap with the experts (#4646's subject), the router
hops and the pair's KV and Store terms (D175) get an issue, and the open #5352, #5355 and
#5356 a brief for P's graphs where they keep a DP gather, only when a failed A6 to A8
gate traces to them. A P decode step under `ATOM_MONO_ENABLE=1` at DP 2, which has no
extractor or bench binding, is filed if one appears.

- Basis. As above: op level sums the leaves, so an overlap or a gather's kernel choice
  shows only as a residual the tables bin by side, stage and op kind. #5075's routing
  correction, whose form P's live-load points take, is still queued (#5208).
- Rejected: brief P's holes with #5384. Their size at P's rows is unmeasured, and a
  brief would guess the correction's form.

### D160. A3 reads e, h and f off the reals' own records

Per cell and metric, A3 reads three terms off the cell's graded reals, with no run of the
simulator, each the seconds one model misprices over one base B, the real seconds of the
same samples, device, host and frontend added:

```
  e = sum(device price - device label) / B
  h = sum(host price - host label) / B
  f = sum(frontend price - frontend seconds) / B
  B = sum(device labels) + sum(host labels) + sum(frontend seconds)
  so e + h + f = the three models' priced seconds / B - 1
```

A3 is met when |e + h + f| is at most 10% in each cell and metric. Beside it, derived
and not gated: A4's error less e + h + f, A4's error signed and taken in seconds, as the
terms are (`validate.runs._grade` keeps each value). For TTFT p90 and TPOT p90 it is the
simulation's value over the mean of the same reals' values, less one; for both
throughputs, the reals' mean over the simulation's value, less one, since a rate is work
over seconds: seconds priced under real raise it. The populations are the Ruling's:

| metric | steps (e, h) | frontend samples (f) |
|---|---|---|
| TTFT p90 | prefill and mixed | intakes; tokenizer calls but `decode` |
| TPOT p90 | decode | none |
| request and output-token throughput | every step | intakes; every tokenizer call |

- Reals and steps. Each graded real of the cell, on its own record, at the steps of the
  client run `validate` grades (`_client_run`, its warmup left out). Numerators and B
  add over the cell's reals; each real's own terms print beside.
- Device. `cost_accuracy`'s priced group on those steps, graded and declared as a run
  charges them: a DP group's step labelled by its smallest rank and priced as one step,
  target and draft both. A refused, warm or paused step enters no term and no B; its
  real seconds print beside, as `cost_accuracy` counts them, and A1 fails on a refused one.
- Host. The four segments the Ruling names, `W_pre`, `W_launch`, `E_out` and `W_inputs`:
  `_host_rows`' labels priced by `_host_price` with the run's host laws, each segment the
  mean over the step's ranks that ran a forward, so a group's step counts once, as on the
  device. The segments the laws also price (`E`, `W_post`, `L_mtp`, admission's `E`) enter
  no term; #5075 step 0.4's host check, every segment's priced over real, prints beside h.
- Frontend. The samples each frontend law's own fit reads: for `http_intake`, `_intakes`'
  lone requests, priced `idle_s + per_byte_s x bytes`, and its bursts' later requests,
  `fixed_s + per_byte_s x bytes`, or `_busy`'s periods where the law's report says it was
  fitted on them; for the tokenizer, `tokenizer_rows`' lone calls and segment calls' own
  work, each by its kind's term. TTFT p90's f leaves out `decode` calls, which detokenize
  output after the first token. A sample counts when it starts in the client run's
  window: from the first intake after every step before its first graded step returned
  (`parity/replay.py: graded_intake`'s rule, over its own requests) to its last graded
  step's exit. The window's requests and calls no reader isolates enter no term; their
  count prints beside f.
- Queueing does not count in TTFT p90's base. B holds only seconds a model prices, each
  once; the wait a queue adds is the schedule's answer to them, A4's rest. A request
  waits through other requests' prefills, so its TTFT's error follows the error of that
  work, which e, h and f state; a base holding the wait would shrink them by its share,
  most of a tail TTFT at c128 (inferred from its graded 1800 s reals' TTFT p90 of 8.92 and
  9.36 s against c8's 0.83 and 0.94 s on the same traces, #5208 at `a84450a31`).
- #5075's script computes them at step 0.5, in place of the replay run; no Compass code.

- Basis. The Ruling on #5206 sets the terms, their populations, the gate and the derived
  rest. code: `compass/tools/validate/__main__.py: _cost` prices `_client_run`'s steps with
  `cost_accuracy`, which measures a DP step as its smallest rank's label and prices it as
  one group step; `compass/pricing/step/step_linear_fit.py: _host_rows` gives one row per
  rank that ran a step and `_host_price` its law's price; `fit_intake` and `fit_tokenizer`
  read `_intakes` (or `_busy`) and `tokenizer_rows`, within host-clock windows (`within`);
  `compass/core/loop.py: HttpChannel` charges `idle_s` to a request that finds no intake
  under way and `fixed_s` otherwise; a stamp names no request (`_stamps`), and a request's
  wall in the stamps holds other requests' loop work (`_intakes`). principle: README
  principles 7 and 8 (a decomposition that adds to its total, each part from a named
  reader); KISS and YAGNI (the readers A2 and step 0.4 already run; a table with one
  user stays in the spike's script, as D158's does).
- Rejected: charge each step through the host/device recurrence with one model's prices
  in place (`compass/tools/parity/recurrence.py: priced`), each term the change in the
  step's wall. That tool prices with a step-linear law only and counts a DP dummy forward
  as idle (`_kind`), so it needs new code for an op graph over DP groups, and its own
  check is provisional (`01` D4, #827): a wait-rule error would sit inside e and h. Nor is
  the wall a base for plain misprices: device and host overlap inside a step, so their sum
  over the wall is the error of nothing. Nor each graded request's TTFT, queueing
  included, with each term summing the steps inside it: that counts a step once per
  request waiting through it, the queue's weighting, which is the schedule's, and reads
  the decode steps the Ruling maps to TPOT p90 and the throughputs. Nor a throughput's
  A4 error taken as a latency's, the simulation's value over the reals' mean: it runs
  opposite in sign to e + h + f, so on the worked example's -17.4% its rest would read
  about +38% where the terms explain the whole error.

### D174. A prefill-decode op-graph run prices each side from its own layout's price list

A prefill-decode run file built with `--op-graph` names as `price_list` the key of each
side's price list the store holds, one entry per engine config, as `--step-linear` and
`--host-laws` repeat; each engine process loads the entry whose layout fields equal its
own config's (`run._price_list`), or none. A side whose list the store lacks prices by
its leaves' rooflines, its share counted by the coverage gate (A6), and is not refused
for that alone. `backend`'s digest is over every list named, in any order, their
provenance `entries`; `_warm_over_cold` and `check` (`--coverage`) read each side's. A
pair whose two sides share a layout keeps its run file as it is. #5383 builds it.

- Basis. code: `compass/engines/atom/drive/runfile.py: prefill_decode` refuses two lists
  ("one run file names one"), and `_built` names a list only at the prefill side's key,
  so a store holding D's list alone builds a run file with none and D prices by the
  roofline; `_price_list_key` keys by DP width, EP, DP attention and the rest, so DEPA2
  and DPA4 never share a key; the module docstring states the per-config rule for
  `--step-linear` and `--host-laws`. No design states the one-list rule this replaces.
  principle: High cohesion, low coupling (one job done the way the code beside it does
  it); README principle 6 (the roofline is the fallback along method, its share
  reported).
- Rejected: one list fitted over both sides' points under one key. A list's key names
  one layout, and a collective's points are keyed by their group's layout (`point_key`),
  so the merged list's key would name neither side and its collective families would mix
  EP 2 with TP 4. Nor refuse a side with no list: every pair run would stop until both
  lists exist, #5384's CPU smoke (P by the roofline) included, while A6 already fails a
  side whose roofline share passes 5%.

### D175. The pair's KV link and Store are fitted on its own AAC nodes; LP `fabric` stays off

The 1P1D runs on two AAC nodes and prices its KV transfer and Store as `01` does, with
values from the pair's own nodes and records:

- KV transfer: the simulated Mooncake connector ([`01` D6](01_execution_and_time_model.md#d6-kv-transfer-simulated-not-carried))
  on the run file's `inter_node` link, its NIC rate stated, so the writes into one D rank
  share its NIC ([`01`, fan-in](01_execution_and_time_model.md#fan-in-on-a-decode-ranks-nic-4307)).
  The link's latency, port rate and derate are fitted on the solo writes of the pair's
  own calibration record into a network file (#5384's kit adapts #5333's
  `writes_fit.py`), its NIC rate by `scripts/compass/rdma_link.py nic` on that link. Each
  graded real's writes are replayed by `nic ROUND --check`, per D rank, reported and not
  gated.
- Store: LP `mooncake_store` plays the master ([`01` D6.2](01_execution_and_time_model.md#d62-kv-offload-to-a-shared-mooncake-store-the-master-an-lp-of-its-own)),
  each P rank's puts and gets on its own lanes, its entry from
  `step_linear_fit.fit_offload` on the calibration record's Store lines, its capacity the
  owners' mounted bytes the reals ran. The master runs on P's node and the owner on D's,
  as the reals place them: two NICs of one AAC node do not reach each other over RDMA
  (#5333).
- LP `fabric` off: `COMPASS_NIC_MODEL` and `COMPASS_STORE_OWNER_MODEL` unset. The other
  run switches of `pair/dsv41.json` stay set; `COMPASS_COPY_CONTENTION`, which has no
  op-level counterpart, is inert and named so. `--peer-share` is a `compass fit steps`
  flag in its `fits`, shaping only step laws this run does not price with.
- Router hops: `pair/dsv41.json`'s stated `router_s` and `kv_write_req_s`, a pit2 node's,
  named as stated beside the host check, and fitted when a FIX verdict traces TTFT to
  them (D159).

- Basis. code: `compass/engines/atom/kv/fabric.py: PARAMS_FILE` is
  `pit2-mi355x-fabric-b12.json`, the b12 bench on a pit2 node, and `NODE_KINDS` holds
  `pit2-mi355x` alone; `scripts/compass/pair/dsv41_1p1d_topology.json` places P and D on
  one pit2 node, where AAC's pair spans two nodes with ionic NICs. `rdma_link.py: nic`
  reads `link_latency_s`, `link_bandwidth_bytes_per_s` and `derate` from its `--network`
  and fits `nic_bandwidth_bytes_per_s` alone; the network files in
  `compass/cost/networks/` are pit2's, Crusoe's (`ionic-400g.json`) or assumed
  (`nic-400g.json`); `rdma_link.py fit` reads a TransferEngine bench whose `target` and
  `bench` drive all eight cards of each node (`GPUS`), more than the pair's lease holds. Fan-in over pair links: on M3's cell X, pair links read the writes
  20% short at p50, the NIC at its fitted rate within 0.8% (#4467). The hops: 1.5 ms is
  about 0.2% of colocated c8's graded TTFT p90 (0.83 and 0.94 s, #5208). principle:
  README principles 6 and 10 (no bench of one cluster prices another's NICs unstated);
  Measure first.
- Rejected: LP `fabric` on, over a two-node topology written out
  (`Topology.from_mapping` takes explicit `gpus` and `nics`). The topology could be
  written, but every path-class ratio, link cap and Store owner cap would still be pit2's
  bench on another cluster's NICs; an AAC bench of them is a measurement no acceptance
  item gates, asked for when a FIX verdict traces a gate to the KV wait or the Store
  (D159). Nor #5333's AAC link fit: another search's records, D at DEP8, another digest;
  the owner keeps them a reference, printed beside the pair's own.

### D183. An op-level DP group's prefill step meets at each of its exchanges

A step some rank of a DP group prefills is charged, on every rank, the sum over its
segments of the largest rank's seconds. An op-level backend states a step's target
seconds in run order, cut at every DP group exchange its graph holds
(`op_work.DP_GROUP`), each exchange's own price a segment (`StepCost.segments`,
`op_graph._segments`). The runner gathers every rank's segments in one `all_gather`
(`overrides.exchange_wait`) and `run_accuracy` reads the group's costs; both charge
through `cost.exchange_waits`.

- A rank's count is its graph's, not its pricing's. A two-stream region whose price
  lists none of the exchanges it holds (priced as one unit, or by a longest branch
  without them) cuts after the region's price, each such exchange at 0 s of its own
  (`_priced` hangs them on the region's last price). So a middle-chunk rank, whose
  exchanges sit at top level, and a decode rank, whose exchanges sit in regions, meet
  alike. The placement is biased upward: the region's whole price lies before its
  exchanges, so a mixed group can pay up to that price again for each such region.
- Where some rank finishes a prompt (`BatchView.group_tail`), a rank whose graph skips
  the finishing layers joins their exchanges with nothing to run. A dummy, whose graph
  holds them, runs only as many as the rank that meets the most.
- Ranks that are not dummies meeting two numbers of exchanges with no rank finishing,
  or more than two with one, refuse the step on every rank, as does a rank stating no
  segments. No fallback, no fitted share, no op kind named but the exchanges.
- One rank, a decode every rank decodes in and a step-level backend price as before.
  `COMPASS_PREFILL_PHASE_MAX` stays step-linear's.
- Basis. [Ruling on #5075](https://github.com/jgong5/ATOM/issues/5075#issuecomment-8066451337),
  rule 3' (a) without its fallback, after the 2026-12-22
  [lockstep Ruling](https://github.com/jgong5/ATOM/issues/5075#issuecomment-7955777275).
  In #5075's traced c128 window, over 45 four-rank prefill steps, the per-layer largest
  exceeds the slowest rank's whole pass by 2.52%. Collectives are timed after a barrier,
  so their prices hold no wait.
- Rejected: rule 3's share k of the largest history attention, a fitted constant; and
  falling back to it where a rank states no segments. Counting a rank's exchanges from
  its prices, which made a group's counts follow how each rank's regions priced.

---

## Simpler alternative

The simplest design is none: the spike as briefed, with only the issues already briefed
(#5125, #5126, #5148). It fails A1, A4 and A5 at the pin, since those fixes land after
#5048 and no merge brings them to it without moving the ATOM digest (D154). It also
leaves the Rulings on #3702 and #5099 unmet: each is briefed once this topic lands. For
A3 the simplest is A2's e alone, mapped by stage as before the replay's r: it fails the
Ruling on #5206, which gates |e + h + f|.

For the 1P1D the simplest is the run file as it is: one price list, D's, and P by the
roofline. It fails A6 on every P row, whose roofline share is then all of P's priced
seconds. Grading each side in a run of its own fails A8, which grades the pair's
end-to-end metrics, KV wait and Store included, in one run.

## Low confidence

None.

## Dependencies

- #5075, the spike running the checks: PR [#5208](https://github.com/jgong5/ATOM/pull/5208)
  at `a84450a31`, verdict FIX, with no decode point measured at the pin (#5187). No
  decision rests on its verdict, which feeds D159. D160 quotes its graded reals' TTFT
  p90 to size the wait a TTFT base would hold, and A3's worked example reads its round-0
  store and c8 real1 at the pin, as inputs alone.
- #5384, the 1P1D spike, and #5383, its per-side price lists: no PR yet; both run ahead
  of this revision by the Ruling on #5101, and no decision rests on their data. D174 is
  #5383's brief; D154, D154.1, D159 and D175 state what #5384's brief runs. Its gap 8
  names `rdma_link.py nic` for the whole link, which fits only the NIC rate on a link
  given to it; D175 names the kit's `writes_fit.py` for the rest (noted on #5384).
- No sync issue: every interface this topic uses is in this repository at the pin.

---

## Summary

**Deliverable.** This topic; README's acceptance targets, `08` D45 and `16`'s TTFT line
restated at 10% and p90; their index rows. Its revision for #5225: D160, D157 revised,
the A3 scenario worked by hand, and the replay's limit in
`compass/engines/atom/parity/replay.py`'s module docstring. No code. Its revision for
#5382: the 1P1D path, A6 to A8, D154, D154.1 and D159 extended to #5384, D174, D175, and
README's rows for this topic.

**Scope and non-goals.** #5101's, as the Ruling on #5101 revised it. In scope: the D
configuration's cells (A1 to A5) and the 1P1D's (A6 to A8). Non-goals: Cell A v2's P
configuration outside the pair; other PD shapes (2P1D and wider); 3600 s PD cells and
A3's terms for the pair; other models and other hardware; "waiting for #5047's upstream
merge (#5048)"; per-kernel attribution and new c64 reals. The pair's placement and the
cross-cluster check are #5384's, by the Ruling; this topic records them. `08` D45.1 and
`07` D119 are not changed (#5176).

**Acceptance to issues.** "Pin" is landed at `2169599ae`; "open" needs work; "FIX" is
named by a FIX verdict only when #5075's tables, or #5384's for A6 to A8, trace a failed gate
to it.

| Item | Pin | Open | FIX |
|---|---|---|---|
| A1 | #4788, #5072 (they rule #3007's kinds), #4283, #5106, #5069, #3935, #3220 | #5125, #5126, #3702 per D155, #5075 steps 0.5 and 0.6 | refusals step 0.5 or 0.6 names |
| A2 | #5089, #3220, #3935, #5069, #4788, #5072 | #5099 per D156, #5075 steps 0.3 and 0.5 | #3667, #4606, the DP phase premium, #4282's decode rows on the reals |
| A3 | | #5075 step 0.4 (the host laws) and step 0.5 (e, h and f per D160) | what e, h or f traces to |
| A4 | | #5148, #5125, #5126, #5075 step 0.6 | as A1 to A3 |
| A5 | | #5075 step 0.8, #5148, #5125 | the fallback past the 1800 s plan (D158) |
| A6 | as A1; MoRI's exchange family (`exchange_at`) | #5384 tables 1 and 3: P's kinds and the CPU pair smoke (step 0.3), P's memory readings (gap 5, step 1), traces and units per side (steps 4 and 5); #5383 per D174 | refusals steps 6 or 7 name; P's `fused_moe_` past its routing capture (D159) |
| A7 | as A2 | #5384 table 1 per real (step 6), P's units, D's top-up | #3667, #4606, MoRI's overlap with the experts (#4646), #5352, #5355, #5356 where P's graphs keep a DP gather (D159) |
| A8 | | #5384 table 2 (step 7): P's memory readings (gap 5, step 1); each side's host laws, P's admission, start and wake params, the KV link and the Store entry per D175 (step 2); #5383 per D174; #5148, #5125 and #5126 as #5075's ports | as A6 and A7; the router hops, the KV wait or the Store (D175) |

Every open fix that lands reaches the spike as a port (D154), graded in a round on a
store of its own (D154.1); for the pair, #5384's tree and SPD[k]. #5130 is no task: it is ATOM's own (principle 9,
`atom-issue`), and a fix in ATOM would move the pin's digest.

**What plan cuts.** No new issue: the gaps are briefs of issues already filed. What each
brief holds:

- #5129: D157's replay, landed as #5207; no longer A3's, kept for scheduling parity
  (#5221).
- #3702: D155, answering #4282 too; the round after its port measures the G-keyed
  leaves over the G range the graded steps reach, one measure-ops unit.
- #5099: D156; the round after its port drops the T = 32768 prefill indexer points from
  its store and measures them again (D154.1).
- #5075: D154's port rule, D154.1's round stores, D158, and D160: step 0.5 computes e,
  h and f in its script in place of the replay run, and its per-cell table's r column
  becomes e, h, f, e + h + f, pass and the derived rest.
- #5125, #5126 and #5148: nothing from this topic; each reaches the graded tree as a
  port.
- #5383: D174, as briefed.
- #5384: D154's tree for the pair, D154.1's SPD rounds, D159 for P's holes, and D175;
  its gap 8 fits the link's latency, port rate and derate on the record's solo writes
  before `nic` fits the NIC rate on that link (D175).

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D154 | Every check of #5101 runs at the pin `2169599ae` plus each Compass-only fix ported onto the spike branch, `atom_digest` unchanged and each port naming its landed PR; `validate` runs there too; a fix that moves the digest is a re-pin, the owner's call. The 1P1D spike #5384 grades at the same pin and ports, plus #5213, #5276 and #5383 as ports. | 2026-12-20 (#5102); extended 2026-12-22 (#5382) |
| D154.1 | Grading round k reads its own store S[k], S[0] being #5075's store S; S[k+1] is S[k]'s entries copied less those port k+1 re-makes (the price list always, the op graphs when it changes a trace, the points of the leaves it re-times), which round k+1 makes again into it; S[k] stays as round k's grades read it. The 1P1D's rounds read stores of their own, SPD[k], SPD[0] seeded with #5075's latest graded store's D entries, never #5075's store. | 2026-12-20 (#5102); extended 2026-12-22 (#5382) |
| D155 | In a DP step whose MoE gathers off its default, a leaf is keyed by G only where its signature holds the gathered rows, at prefill and decode alike; every other leaf prices from its G-free family; the plan measures the G-keyed leaves over the G range graded steps reach (#3702, #4282). | 2026-12-20 (#5102) |
| D156 | `measure ops` times a 32768-token prefill's indexer band leaves as ATOM's two calls over the step's rows (#5099). | 2026-12-20 (#5102) |
| D157 | A `compass record` real is replayed by a run naming its steps as `replay` under its own `client.sh` command, cut and aligned at the graded client run's first HTTP intake in place of `arrivals.json` (#5129); it no longer serves A3, and holds only while both runs batch alike, under stated arrivals. | 2026-12-20 (#5102); revised 2026-12-21 (#5225) |
| D158 | A5's simulation prices from its round's price list, which the 1800 s reals' plans measured, its fallback share printed beside its grade; the spike's script reports TTFT per 150 s window and the trace's wrap. | 2026-12-20 (#5102) |
| D159 | #3667, #4606, the op-level DP prefill phase premium and decode error by ranks running wait for #5075's tables and a FIX verdict; a DP bias a runner rule could carry waits for the owner; another owner's issue is reassigned first. The same for #5384's tables: P's holes, the router hops and the pair's KV and Store terms wait for a FIX verdict that traces a gate to them. | 2026-12-20 (#5102); extended 2026-12-22 (#5382) |
| D160 | A3 reads, off the cell's graded reals with no simulator run, e, h and f, the device, the four ruled host segments' and the frontend laws' priced less real seconds over one base, those samples' real seconds added; queueing is not in TTFT p90's base; met when \|e + h + f\| <= 10% per cell and metric, A4's error less e + h + f printed beside it, derived, a throughput's error taken on its reciprocal. | 2026-12-21 (#5225) |
| D174 | A prefill-decode `--op-graph` run file names each side's price list the store holds, one entry per engine config; each process loads its own layout's or none, a side with none priced by the roofline and counted by coverage; `backend`'s digest is over every list (#5383). | 2026-12-22 (#5382) |
| D175 | The 1P1D on AAC's two nodes prices KV on its own `inter_node` link, fitted on its calibration record's solo writes, the NIC rate by `rdma_link.py nic`, writes into a D rank sharing its NIC; the Store as LP `mooncake_store` from `fit_offload`; LP `fabric` off, its bench and topologies being pit2's; router hops stated, fitted on a FIX verdict. | 2026-12-22 (#5382) |
| D183 | A step some rank of a DP group prefills is charged, on every rank, the sum over its segments, cut in run order at every DP group exchange its graph holds (`op_work.DP_GROUP`), of the largest rank's seconds, in the runner and `run_accuracy` alike; a region's unlisted exchanges cut after its price at 0 s, biased upward; where a rank finishes a prompt (`group_tail`), a rank skipping the finishing layers joins their exchanges and a dummy runs only as many as the rank that meets the most; two counts with none finishing, more than two with one, or a rank stating none, refuse (#5879). | 2026-12-25 (#5879); revised 2026-12-27 (#6296) |
