# ATOM Compass — Design Topic 22: Empirical Op-Level Pricing on DeepSeek-V4.1-Flash's Cell A v2 D Configuration

**Status:** drafted 2026-12-20 by an AI assistant for the design issue
[#5102](https://github.com/jgong5/ATOM/issues/5102), under the umbrella
[#5101](https://github.com/jgong5/ATOM/issues/5101), whose requirement this topic walks
through the op-level path. The [Ruling on #5102](https://github.com/jgong5/ATOM/issues/5102#issuecomment-7880565917)
sets its targets. Code is cited at `origin/feature/atomcompass_new` @ `bb9b22547` and at
the pin `2169599ae` (#5115), which the spike [#5075](https://github.com/jgong5/ATOM/issues/5075)
chose; where the two differ, the text says which. Its tasks are cut from *Summary*.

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
  pin 2169599ae, plus each Compass-only fix ported onto it (D154)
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
    +-- replay run of each real (D157): r; with A2's e ......................... A3
    +-- compass run --op-graph at c8 and c128, 1800 s, three times ...... A1 sims, A4
    +-- compass run --op-graph at c8 and c128, 3600 s, once (D158) ............. A5
```

## Targets

TTFT within 10%, every metric with a p90 graded at its p90, and request and output-token
throughput graded as they are: the Ruling on #5102, project-wide, restated in
`README.md`'s acceptance targets, `08` D45 and `16`. At the pin,
`compass/tools/validate/runs.py: TARGET` and `END_TO_END` still grade TTFT at 15% and
latency at mean and p50; [#5148](https://github.com/jgong5/ATOM/issues/5148) brings
them to these targets and reaches the pin as D154 says.

`08` D45.1 and `07` D119 grade median TPOT within 5%, as their own Rulings set them; this
topic does not change them. [#5176](https://github.com/jgong5/ATOM/issues/5176) asks
the owner to reconcile them with the Ruling on #5102.

---

## Scenarios

Each diagram walks one acceptance item to its outcome. A bracket names the issue that
carries a step; "pin" marks one landed at `2169599ae`.

### A1. Coverage: no refused step, analytical fallback at most 5% of priced seconds

```
  a real's step (re-priced) or a simulation's step
    |
    v
  each DP rank's graphs in store S? --no--> lazy trace in its own process [#5125]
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

### A3. Residual: |r + e| at most 10% per cell and metric

```
  e: A2's error, prefill and mixed -> TTFT p90, decode -> TPOT p90,
     every step -> both throughputs
  r: replay run of the real [#5129: D157] against the real, per metric
     (every step ends where the real one did; what differs is not device time)
    |
    v
  per cell (c8, c128): |r + e| <= 10% for TTFT p90, TPOT p90,
  request throughput, output-token throughput
```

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
  one compass run --op-graph a cell at the pin, A4's price list (D158)
    |   shapes past the population: lazy traces [#5125]
    v
  validate CELL at p90 [#5148]; its fallback rows beside the grade
  spike script: TTFT per 150 s window; when c128's 393-session trace wraps
```

---

## Decisions

### D154. The graded tree is the pin plus ported Compass-only fixes

Every check runs at `2169599ae` plus, for each fix the open work lands, a commit on the
spike branch that ports it and names its landed PR. Each port states that `atom_digest`
is unchanged, and whether it changes a capture; a capture it changes is traced again.
`validate` runs there too. A fix that changes what `atom_digest` reads is a re-pin, which
the owner decides.

- Basis. code: `compass/engines/atom/run/__init__.py: atom_digest` reads `atom/` less
  `COMPASS_ONLY`, and of the top-level `compass/` only the names `COMPASS_ONLY` lists in
  `core/runtime.py`, `core/time_shim.py` and `core/zmq_shim.py`;
  `compass/engines/atom/drive/runfile.py: _price_list_key` keys the price list by it, and
  host laws key the ATOM source too. `6b54425182` (#5048) follows the pin on the
  integration branch, so every later tip holds it. `validate CELL` builds its op-graph
  backend as `compass run` does (`compass/tools/validate/__main__.py`). #5075 step 0.2
  never merges the integration branch into the spike's.
- Rejected: re-pin at a tip holding the fixes. It holds #5048, which moves the digest:
  reals, readings, host laws and price list refuse, and stages A and B run again, 65 to
  148 GPU-h by #5075's budget, plus the kinds #5048's standalone indexer renames.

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

A3's r comes from a simulated run whose run file names the real's `steps/` as
`replay`, as `scripts/compass/parity_one_node.sh` writes one, with the real's own
`client.sh` command as its client. The replay cuts the record's steps before the graded
client run's first HTTP intake (`intake.stamps`) and aligns that intake with the
simulated run's own first, in place of `arrivals.json`. The graded window is the client
run `validate.runs` splits. No real holds `arrivals.json`. #5129 builds it.

- Basis. code: `compass/engines/atom/parity/replay.py: ReplayHost` takes its origin from
  `arrivals.json`; `compass/cost/records.py: read` (at the pin
  `compass/engines/atom/parity/__init__.py: read`) cuts the steps before the first send
  only with it; `compass/tools/validate/runs.py` refuses a record holding it;
  `compass/engines/atom/drive/record.py` writes `steps/intake.stamps`, and
  `compass/engines/atom/run/__init__.py: _stamp_sim_intake` stamps a simulated run's
  intakes on its LP clock. A record keeps each request's body size, not its body, so
  only aiperf can send the same AgentX requests again.
- Rejected: write `arrivals.json` from the intake stamps and send open loop through
  `parity.traffic`. Its LP sends its own synthetic prompts, not the AgentX sessions, and
  `validate` would refuse the real holding the file.

### D158. A5's simulation prices from A4's price list; the spike's script reports its windows

A5's simulation prices from the price list the 1800 s reals' plans measured, with lazy
traces for shapes the population lacks. `validate CELL` prints its fallback share and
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
  `compass/engines/atom/runner/overrides.py: history_phase_wait` sums only
  `HISTORY_TERMS`, step-linear term names, so an op-level run adds no phase wait
  whatever `COMPASS_PREFILL_PHASE_MAX` says. principle: Measure first. Overlay
  (`.claude/agent-team.md`, *Several owners*): a run acts only on issues assigned to its
  own login.
- Rejected: brief them all now. #3667 is a design question by its labels, and its size
  at this cell is what step 0.3's level-0 records measure; the others key on bins only
  step 0.5 prints.

---

## Simpler alternative

The simplest design is none: the spike as briefed, with only the issues already briefed
(#5125, #5126, #5148). It fails A3, since no replay of a `compass record` real exists
(`ReplayHost` needs `arrivals.json`). It fails A1, A4 and A5 at the pin, since those fixes
land after #5048 and no merge brings them to it without moving the ATOM digest (D154).
It also leaves the Rulings on #3702 and #5099 unmet: each is briefed once this topic lands.

## Low confidence

None.

## Dependencies

No spike result is an input here: #5075 runs the checks, and its verdict feeds D159.
No sync issue: every interface this topic uses is in this repository at the pin.

---

## Summary

**Deliverable.** This topic; README's acceptance targets, `08` D45 and `16`'s TTFT line
restated at 10% and p90; their index rows. No code.

**Scope and non-goals.** #5101's, unchanged: the P configuration, other models and other
hardware, #5048's kernel path, per-kernel attribution and new c64 reals stay out.
`08` D45.1 and `07` D119 are not changed (#5176).

**Acceptance to issues.** "Pin" is landed at `2169599ae`; "open" needs work; "FIX" is
named by a FIX verdict only when #5075's tables trace a failed gate to it.

| Item | Pin | Open | FIX |
|---|---|---|---|
| A1 | #4788, #5072 (they rule #3007's kinds), #4283, #5106, #5069, #3935, #3220 | #5125, #5126 (PR #5131), #3702 per D155, #5075 steps 0.5 and 0.6 | refusals step 0.5 or 0.6 names |
| A2 | #5089, #3220, #3935, #5069, #4788, #5072 | #5099 per D156, #5075 steps 0.3 and 0.5 | #3667, #4606, the DP phase premium, #4282's decode rows on the reals |
| A3 | | #5129 per D157, #5075 steps 0.4 and 0.5 | what r or e traces to |
| A4 | | #5148, #5125, #5126, #5075 step 0.6 | as A1 to A3 |
| A5 | | #5075 step 0.8, #5148, #5125 | the fallback past the 1800 s plan (D158) |

Every open fix that lands reaches the spike as a port (D154). #5130 is no task: it is
ATOM's own (principle 9, `atom-issue`), and a fix in ATOM would move the pin's digest.

**What plan cuts.** No new issue: the gaps are briefs of issues already filed.

- #5129: brief per D157; it has none yet.
- #3702: brief per D155, answering #4282 too; one measure-ops unit for the G-keyed
  leaves after the port.
- #5099: brief per D156; the T = 32768 prefill points measured after the port.
- #5075: its brief gains D154's port rule and D158.
- #5125 and #5148 keep their briefs; #5126 is in PR #5131.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D154 | Every check of #5101 runs at the pin `2169599ae` plus each Compass-only fix ported onto the spike branch, `atom_digest` unchanged and each port naming its landed PR; `validate` runs there too; a fix that moves the digest is a re-pin, the owner's call. | 2026-12-20 (#5102) |
| D155 | In a DP step whose MoE gathers off its default, a leaf is keyed by G only where its signature holds the gathered rows, at prefill and decode alike; every other leaf prices from its G-free family; the plan measures the G-keyed leaves over the G range graded steps reach (#3702, #4282). | 2026-12-20 (#5102) |
| D156 | `measure ops` times a 32768-token prefill's indexer band leaves as ATOM's two calls over the step's rows (#5099). | 2026-12-20 (#5102) |
| D157 | A `compass record` real is replayed by a run naming its steps as `replay` under its own `client.sh` command, cut and aligned at the graded client run's first HTTP intake in place of `arrivals.json` (#5129). | 2026-12-20 (#5102) |
| D158 | A5's simulation prices from the 1800 s reals' price list, its fallback share printed beside its grade; the spike's script reports TTFT per 150 s window and the trace's wrap. | 2026-12-20 (#5102) |
| D159 | #3667, #4606, the op-level DP prefill phase premium and decode error by ranks running wait for #5075's tables and a FIX verdict; a DP bias a runner rule could carry waits for the owner; another owner's issue is reassigned first. | 2026-12-20 (#5102) |
