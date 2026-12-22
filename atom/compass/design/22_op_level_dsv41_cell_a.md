# ATOM Compass — Design Topic 22: Empirical Op-Level Pricing on DeepSeek-V4.1-Flash's Cell A v2 D Configuration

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

#5101 asks that Compass's empirical op-level backend price every step of
DeepSeek-V4.1-Flash's Cell A v2 D configuration (four MI355X, `-tp 4
--enable-dp-attention`, fp8 KV and index cache, DSpark 5 drafts at forced acceptance
3.51, `--level 3`) at cells c8 and c128, within its acceptance items A1 to A5. The spike
#5075 runs every check and owns its steps, data paths and GPU budget; this topic says
what carries each item, settles what no issue settles yet, and maps the rest to issues.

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

### D154.1. Each grading round reads a store of its own

Round k grades on its store S[k]; S[0] is #5075's store S. S[k+1] starts as a copy of
S[k]'s entry directories less every entry port k+1 re-makes: the price list always; the
op graphs when the port changes what a trace records; the op points of the leaves it
re-times, found by the token `measure ops` writes beside each point's op in its units'
`ops.jsonl`. Round k+1 then traces into S[k+1] (CPU), runs `measure ops --plan` over the
same plans, which measures only the points S[k+1] lacks (GPU), and fits S[k+1]'s price
list (CPU). Its run files, re-pricing and `validate` read S[k+1]; S[k] stays as round k's
grades read it. The copy may hard-link, since a published entry is never written again.

- Basis. code: a Compass-only port moves no artifact key.
  `compass/pricing/op/capture/__init__.py: graph_key` keys an op graph by the `atom` and
  `aiter` files its trace ran (`ROOTS`, `files_reading`);
  `compass/engines/atom/bench/ops.py: point_key` keys a point by the run's ATOM source
  (`run_fields`) and the point's shape, context and leaf; `_price_list_key` keys by
  `atom_digest`. `compass/cost/artifacts/store.py: ArtifactStore.publish` refuses a
  second entry at a key (`_refuse_overwrite`). So on S itself `trace ops` and `fit ops`
  are refused, `measure ops` takes a stored point in place of measuring it
  (`bench/ops.py: plan` and `main` skip a point whose key the store holds), and a run's
  `capture.lookup` answers from the old graph. The store has no index, and each entry
  restates its key and its members' digests (`store.py`'s module docstring), so a copied
  entry reads back as published; #5075 step 0.3 already copies S to the GPU node.
  principle: README principle 8 (each round's grades name a store that still holds what
  they priced); README principle 10 (costly measurements reused and stated where used:
  each round names what it copied and what it re-made); Measure first; prefer two-way
  doors (a port that misfires is backed out by grading on S[k] again).
- Rejected: remove the re-made entries from S and publish again in place. No copy, but
  round k's grades then name a store that no longer holds what they priced, so #5075's
  reproduction from the stores its PR names fails for every round but the last. Keying
  the three kinds by the Compass source too costs more: a key change every campaign's
  store reads, after which every port re-makes every entry, its GPU points included.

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

---

## Simpler alternative

The simplest design is none: the spike as briefed, with only the issues already briefed
(#5125, #5126, #5148). It fails A1, A4 and A5 at the pin, since those fixes land after
#5048 and no merge brings them to it without moving the ATOM digest (D154). It also
leaves the Rulings on #3702 and #5099 unmet: each is briefed once this topic lands. For
A3 the simplest is A2's e alone, mapped by stage as before the replay's r: it fails the
Ruling on #5206, which gates |e + h + f|.

## Low confidence

None.

## Dependencies

- #5075, the spike running the checks: PR [#5208](https://github.com/jgong5/ATOM/pull/5208)
  at `a84450a31`, verdict FIX, with no decode point measured at the pin (#5187). No
  decision rests on its verdict, which feeds D159. D160 quotes its graded reals' TTFT
  p90 to size the wait a TTFT base would hold, and A3's worked example reads its round-0
  store and c8 real1 at the pin, as inputs alone.
- No sync issue: every interface this topic uses is in this repository at the pin.

---

## Summary

**Deliverable.** This topic; README's acceptance targets, `08` D45 and `16`'s TTFT line
restated at 10% and p90; their index rows. Its revision for #5225: D160, D157 revised,
the A3 scenario worked by hand, and the replay's limit in
`compass/engines/atom/parity/replay.py`'s module docstring. No code.

**Scope and non-goals.** #5101's, unchanged: the P configuration, other models and other
hardware; "waiting for #5047's upstream merge (#5048)"; per-kernel attribution and new
c64 reals. `08` D45.1 and `07` D119 are not changed (#5176).

**Acceptance to issues.** "Pin" is landed at `2169599ae`; "open" needs work; "FIX" is
named by a FIX verdict only when #5075's tables trace a failed gate to it.

| Item | Pin | Open | FIX |
|---|---|---|---|
| A1 | #4788, #5072 (they rule #3007's kinds), #4283, #5106, #5069, #3935, #3220 | #5125, #5126, #3702 per D155, #5075 steps 0.5 and 0.6 | refusals step 0.5 or 0.6 names |
| A2 | #5089, #3220, #3935, #5069, #4788, #5072 | #5099 per D156, #5075 steps 0.3 and 0.5 | #3667, #4606, the DP phase premium, #4282's decode rows on the reals |
| A3 | | #5075 step 0.4 (the host laws) and step 0.5 (e, h and f per D160) | what e, h or f traces to |
| A4 | | #5148, #5125, #5126, #5075 step 0.6 | as A1 to A3 |
| A5 | | #5075 step 0.8, #5148, #5125 | the fallback past the 1800 s plan (D158) |

Every open fix that lands reaches the spike as a port (D154), graded in a round on a
store of its own (D154.1). #5130 is no task: it is ATOM's own (principle 9,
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

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D154 | Every check of #5101 runs at the pin `2169599ae` plus each Compass-only fix ported onto the spike branch, `atom_digest` unchanged and each port naming its landed PR; `validate` runs there too; a fix that moves the digest is a re-pin, the owner's call. | 2026-12-20 (#5102) |
| D154.1 | Grading round k reads its own store S[k], S[0] being #5075's store S; S[k+1] is S[k]'s entries copied less those port k+1 re-makes (the price list always, the op graphs when it changes a trace, the points of the leaves it re-times), which round k+1 makes again into it; S[k] stays as round k's grades read it. | 2026-12-20 (#5102) |
| D155 | In a DP step whose MoE gathers off its default, a leaf is keyed by G only where its signature holds the gathered rows, at prefill and decode alike; every other leaf prices from its G-free family; the plan measures the G-keyed leaves over the G range graded steps reach (#3702, #4282). | 2026-12-20 (#5102) |
| D156 | `measure ops` times a 32768-token prefill's indexer band leaves as ATOM's two calls over the step's rows (#5099). | 2026-12-20 (#5102) |
| D157 | A `compass record` real is replayed by a run naming its steps as `replay` under its own `client.sh` command, cut and aligned at the graded client run's first HTTP intake in place of `arrivals.json` (#5129); it no longer serves A3, and holds only while both runs batch alike, under stated arrivals. | 2026-12-20 (#5102); revised 2026-12-21 (#5225) |
| D158 | A5's simulation prices from its round's price list, which the 1800 s reals' plans measured, its fallback share printed beside its grade; the spike's script reports TTFT per 150 s window and the trace's wrap. | 2026-12-20 (#5102) |
| D159 | #3667, #4606, the op-level DP prefill phase premium and decode error by ranks running wait for #5075's tables and a FIX verdict; a DP bias a runner rule could carry waits for the owner; another owner's issue is reassigned first. | 2026-12-20 (#5102) |
| D160 | A3 reads, off the cell's graded reals with no simulator run, e, h and f, the device, the four ruled host segments' and the frontend laws' priced less real seconds over one base, those samples' real seconds added; queueing is not in TTFT p90's base; met when \|e + h + f\| <= 10% per cell and metric, A4's error less e + h + f printed beside it, derived, a throughput's error taken on its reciprocal. | 2026-12-21 (#5225) |
