---
name: compass
description: "The one entry to ATOM Compass on jgong5/ATOM's feature/atomcompass_new, the simulator that replaces ATOM's forward pass. Load it first for every simulation task, also where the user names compass advice, a what-if or a calibration: it reads what past tasks taught, takes the ask to its route (one simulated case, a configuration search, a calibration, sim vs real, the user's own ATOM tree, a what-if, what limits a P/D deployment), asks which backend prices the steps, and keeps what this task taught. Use when asked for compass, simulate, simulation, one case, step linear, step roofline, compass advice, a space file, the best configuration, a GPU budget, xPyD, a P/D ratio, a parallel strategy such as DEP8 or TP8, a calibration, re-key, recalibrate, sim vs real, a what-if, which settings matter, a setting's tier, unpriced, a bottleneck, or 仿真, 单个 case, 后端, 配置寻优, 最佳配置, PD 配比, 并行策略, 并行配置, 校准, 仿真对实测, 改参数会怎样, 哪些参数影响性能, 路由策略对比, 瓶颈, 仿真经验."
---

# compass

This skill is where every simulation task enters Compass, and where it ends. It reads what past
tasks taught, holds the simulation to the code and the recipe the user runs, takes the user's ask to
one route, asks which backend prices the steps (a search
aside), and hands over to the route's guide or skill, which owns every command. When the route is
done, it writes down what this task taught. Where this skill and a guide or the code disagree, the
guide and the code win: say so to the user.

## What Compass is

- **Compass replaces only ATOM's forward pass.** ATOM's scheduler, KV block manager,
  prefix cache, API server and router run as real code on a simulated clock, so a
  simulated run makes a real run's scheduling decisions
  ([the design](../../../atom/compass/design/README.md#the-one-idea-that-explains-all-the-others)).
- **A simulation runs on CPU**, in a container with no GPU device. GPUs are taken only to
  measure what a backend prices from: records for laws, memory readings for every backend.
- **Memory is a real start's.** Each side's KV pool is sized from the memory readings a
  real engine start of its configuration took on the target's cards.

## The backend: asked, never picked

Ask the user which backend prices the steps, but for a search (below), with this table,
and start nothing before the answer; when the user names one, confirm it. In the same
reply, show the GPU work each backend takes for this ask: each command in its guide's
form, the values still open as placeholders, with the cards it takes and its time (Rule 2).

| Backend | Prices each step from | GPU before the first simulation | What its result may claim |
|---|---|---|---|
| **step linear laws** | laws fitted on records a real server wrote on the target's GPUs, and host laws; keyed per instance configuration: the model, the platform, the head's ATOM digest, one instance's ATOM arguments and keyed variables | none where a law at the key exists, as for USER_QUICKSTART's committed DeepSeek-V4-Pro laws; else a calibration of each side configuration, hours: a P/D side pair's records take P's cards plus D's, and both sides' laws are fitted from them on CPU ([PD_CONFIG_SEARCH.md, step 3](../../../scripts/compass/PD_CONFIG_SEARCH.md#3-calibrate-each-side-pair-by-irsw4) gives each run's cards and its time in the complete case, whose P DEP2 and D DEP8 take 10 cards) | a prediction: a law is held to real runs before a search reuses it ([D112](../../../atom/compass/design/19_adoption.md#d112-calibrated-data-is-reused-only-when-every-requirement-holds)), a point can be graded against real runs of it (route 4), and each point states its extrapolated share of steps |
| **step roofline** | the card's datasheet and probed peaks, and the modules of the model ATOM builds; no host time, each hop at its floor | each side configuration's memory readings, minutes: [ROOFLINE.md, step 1](../../../scripts/compass/ROOFLINE.md#1-memory-readings) gives the cards and the times | ungraded: a lower bound on device time with no host time, so throughput and interactivity read high; it ranks shapes against each other, never against a real run, and sizes no deployment ([ROOFLINE.md](../../../scripts/compass/ROOFLINE.md#what-it-rests-on-and-what-it-leaves-uncharged)) |

A side's other TP, DP or EP is another key: under laws, another calibration; under the
roofline, other readings. Routes 3 and 5 run under laws alone: say so in place of asking. Nor
does route 2 ask: a search recommends from step linear results, and takes the step roofline
before them to prune and as the ideal case; only a user who wants the roofline alone changes
that.

## Rules

1. **Ask; never pick.** The backend (route 2 aside), the model and the recipe or real-run
   arguments, each side's parallel layout, the shapes, the concurrencies, the workload and its
   duration, the SLO and every departure from the recipe are the user's; in a search, what the
   user's scenario leaves to the search is not asked. A value the user has not given stays a
   question, even where a template or a guide's case holds one; offer that value as the case's,
   never as the answer.
2. **GPUs serve three uses, each on the user's yes.** A calibration (a law's records, memory and
   platform readings); a real run that checks a simulation, of the user's own configuration
   ([The base](#the-base-checked-first)) or of one they ask to check (route 4); and, once a search
   has reported, a real run of its pick, to verify it. While a search or a what-if goes on, no real
   run compares candidates or tries a setting: simulation alone does. Building a feature Compass lacks
   ([below](#a-refusal-and-what-compass-does-not-support-yet)) may take a record or a GPU gate of its
   own, asked for the same way. Show each GPU command with the cards it takes and its time: as
   printed, `unknown` where it prints so, or a guide's case's, said to be that case's. On a yes,
   start it in the background and do not wait; on pit2 it holds a gpool lease
   (`/share_nfs/yajizhan/gpu-pool/skill/SKILL.md`), released when it ends.
3. **Say how long a simulation takes before starting one.** A guide's case gives its
   wall time; a searched point can take hours on CPU.
4. **A refusal is a result.** Report it verbatim, then act by its kind
   ([below](#a-refusal-and-what-compass-does-not-support-yet)). Never edit a key, a law, a space
   file or the tree to get past one without the user, and never drop the setting it names, but as
   that table says.
5. **Report as printed**, with no judgement of your own, each number beside its backend
   and what that backend's result may claim (the table above).
6. **A concurrency is the whole deployment's**: the clients `client.sh --concurrency` holds open,
   whatever x and y are. Asked for 128, simulate 1P1D and every xPyD at 128. Never multiply it by
   the number of prefill or decode instances, and never rank a shape at one concurrency against a
   shape at another. A result table's frontier spans all its concurrencies: for the best at one,
   compare that concurrency's rows alone.

## Step 0. Read

On the head of `origin/feature/atomcompass_new`, before showing the user anything, read
whole the lessons ([below](#lessons-read-before-the-route-written-after-it)) and the documents the
route's row names under **Reads first**, then follow its guide or skill.

## Step 1. Align with what the user runs

On every route but 7, which reads a run already made, and before anything is calibrated or
simulated. A simulation answers for the code and the recipe it ran, so both must be the user's.
Ask for every missing item at once, beside the backend's question, and wait for the answer:

| Item | Ask the user for | Aligned when |
|---|---|---|
| ATOM | the repository and commit they serve, or the image that holds it; its uncommitted patches; each out-of-tree package it loads (`ATOM_EXTENSIONS`), with its commit | its digest is the head's, as `scripts/compass/pair/digest.py` computes it, else route 5. The digest covers no out-of-tree package: the simulation loads the same one |
| router, KV tier | the router's commit and command; the LMCache or Mooncake Store version, start command and settings | the simulated router is built from that source, by route 5 where its `atom/mesh` differs from the head's by more than Compass's own changes; the settings are in the run command, the space file or the Store entry |
| platform | the GPU, and the image or its aiter, ROCm and torch | the calibration and the readings are, or will be, taken on that stack |
| recipe | each side's whole command and variables, as its launcher passes them, and the instance counts | each value is in the run command or the space file, or is a departure the user made or the guide lists |
| values in force | the server log of one real run, where they have one | the first simulated start logs the same KV blocks, batched tokens and layer split: compare them before using its numbers |
| client | the benchmark and its version, the traces, the concurrency, the duration and the warmup | `client.sh` runs the same; a version it does not run is named |

Then show the user this table filled: each item aligned, not aligned and why, or missing and who
can give it.

- **Nothing is calibrated or simulated while an item is missing or not aligned**, but for the values
  in force, which the first simulated start shows. Ask the user for the code or the setting. Never
  fill it from the head, a template, or a rule rebuilt from a recipe's prose. Only the user waives
  an item, in their own words; the report then names it beside every result.
- A user with no deployment of their own names a recipe, or takes one of the repository's at its
  commit: that is what the table is held to.
- Look each setting of the recipe up in `compass-whatif`'s
  [tier table](../compass-whatif/reference/coverage.md#3-tier-table), and each default the user's ATOM
  has on, such as early handoff. What Compass
  [refuses, or takes without pricing](#a-refusal-and-what-compass-does-not-support-yet) then shows
  before the first calibration, whose laws a later change to ATOM would void.
- A recipe changes: read it again before each new round of runs.

### The base, checked first

The base is the user's configuration, aligned. Under step linear laws, before a search, a what-if or
a comparison of shapes:

1. Simulate the base at the workload and the concurrency of a real run of it. Without one, offer
   that run, with its cards and time (Rule 2).
2. Compare the two over the same window (route 4), against the error bounds the user gives. Ask for
   them, offering the design's
   [targets](../../../atom/compass/design/README.md#acceptance-targets) for throughput, TPOT and TTFT.
3. Within the bounds, go on. Outside them, stop, find the cause, fix it and compare again: no
   candidate is simulated meanwhile.

A user may go on without a real run, or past a miss, in their own words; every result then says that
its base is unchecked, or by how much it misses. The step roofline is an ideal case no real run
matches, so its own numbers take no such check.

## Routes

| The user asks | Route | Reads first |
|---|---|---|
| how one configuration serves one workload: a single server, 1P1D or xPyD at a concurrency | 1. one case | laws: [USER_QUICKSTART.md](../../../scripts/compass/USER_QUICKSTART.md); roofline: [ROOFLINE.md](../../../scripts/compass/ROOFLINE.md), steps 0 to 5 |
| the best configuration at a concurrency, within a GPU count or with no limit; how many prefill and decode instances (a P/D ratio, xPyD); or a side's TP, DP or EP, such as a decode side's DEP8 against its TP8 | 2. a search | the [`compass-advice`](../compass-advice/SKILL.md) skill, under any backend |
| fit laws for a configuration, or adapt a calibration to a changed deployment | 3. calibration, laws only | the [`compass-calibration`](../compass-calibration/SKILL.md) skill; a P/D side pair, [PD_CONFIG_SEARCH.md, step 3](../../../scripts/compass/PD_CONFIG_SEARCH.md#3-calibrate-each-side-pair-by-irsw4) |
| how far a simulation is from a real run | 4. sim vs real | one real run: `scripts/compass/one_real.py`'s docstring and [DSV41_MI355.md](../../../scripts/compass/DSV41_MI355.md); two or more: [README.md, `python -m compass.tools.validate`](../../../scripts/compass/README.md#a-cell-graded-from-every-source--python--m-compasstoolsvalidate) and [QUICKSTART.md](../../../scripts/compass/QUICKSTART.md) step 6 |
| the user's own ATOM tree, whose ATOM digest is not the head's | 5. own tree, laws only | [PD_CONFIG_SEARCH.md, Simulating your own ATOM tree](../../../scripts/compass/PD_CONFIG_SEARCH.md#simulating-your-own-atom-tree) |
| what one or a few changed settings would do to a deployment (an ATOM argument or variable, a router threshold, the workload, or one of Compass's own assumptions), which settings matter for it, or what a change costs in Compass | 6. a what-if | the [`compass-whatif`](../compass-whatif/SKILL.md) skill, under any backend |
| what limits a P/D deployment, where a request's time goes, or which configuration to try next | 7. what limits it | the help of `python -m compass.tools.report.bottleneck` |

An ask that fits two rows, such as one case the user then wants searched, takes them in
turn; ask which comes first. Route 5 is not taken in turn: on the user's own tree, it is how
the other route's steps are run.

### 1. One case

- Under laws, `compass run --check` on each side lists what it lacks. A configuration no
  law serves needs route 3 first: show its runs with their cards and times.
- Under the roofline, ROOFLINE.md's worked case is DeepSeek-V4.1-Flash's P DEP4 and
  D DEP8, 1P1D and 2P1D at 64 clients, on placeholder readings and a placeholder Store
  entry. The user's case takes readings of its own sides; a prefill offloading to a
  Mooncake Store also takes a Store entry, which the guide says how to make.

### 2. A search

`compass-advice` takes it from the user's scenario to the report, once
[the base](#the-base-checked-first) holds. The space file's `backend`
field says which pass it is, the step roofline's or the step linear one
([ADVICE.md, step 1](../../../scripts/compass/ADVICE.md#1-fill-the-space-file)).
Under laws, each side configuration a search names is a calibration the store lacks; under
the roofline, readings.

### 3. Calibration

GPU hours, always shown run by run before any starts. A P/D side pair is calibrated by
IRSW4: designed real 1P1D records of the pair, fitted by IRSW4's tools
([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799),
[D123](../../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)).
For a pair on one node's cards `compass advice` prints its one `pair/calibrate.sh`
command; a wider pair runs by hand, as `compass-advice`'s Step 3 shows. The roofline takes no calibration: an ask for one
under the roofline is an ask for readings.

### 4. Sim vs real

- Both commands need a real run of the simulated configuration under the same client
  arguments. Without one, a real run is GPU work: show it with its cards and time.
- `one_real.py` prints each error against one real run and grades nothing; `python -m
  compass.tools.validate` grades a cell holding two or more real runs.
- Under the roofline, a result is a bound, not a prediction: no grade applies.
  `python -m compass.engines.atom.validate.bound` checks that it prices a real record's steps at
  most at their measured device time ([README.md](../../../scripts/compass/README.md#the-analytical-bound--python--m-compassenginesatomvalidatebound)).

### 5. Own tree

`compass advice` refuses a tree off the head, so the guide aligns the tree and runs each
step by its own command: show the alignment's preview and each calibration run with its
cards and time; start neither without the user's yes. The case it walks found the step
roofline did not serve its tree (its *Limits the case met*).

### 6. A what-if

`compass-whatif` tiers each change: free on the baseline's laws, unpriced, new readings, a
calibration, or refused, proved with `compass run --check` on each side. One of Compass's own
assumptions (`--host-skip`, `--host-additive`, `--kv-blocks-factor`, `--device-time-factor`) has no
tier: it runs on the baseline's inputs as a what-if run, which every grader refuses. Many P/D
ratios or layouts are route 2's search.

### 7. What limits a deployment

`python -m compass.tools.report.bottleneck OUT` reads one finished simulated P/D run and starts
nothing. Without such a run, route 1 comes first. Ask the user for their TTFT and interactivity
limits and give them as `--slo`; with a real run of the same configuration, add `--against REAL`,
which shows in which part of a turn the two differ.

- Report its lines as printed. Its limits are ordered by the throughput they cost: where the run
  misses a TTFT limit, lead with the parts before the first token and with the neighbours that could
  meet it. Where the part that limits the run names a switch, route 6 tests it.
- Where the requests that load stored KV do most of the waiting for the prefill, the wait may be the
  loads', not the cards'. `--device-time-factor prefill=0.8` tells them apart: the wait should fall
  clearly where it is for the cards, and hardly where it is for the loads.
- A neighbour it does not rule out is a candidate, not a recommendation: simulate it, as route 2's
  [Candidates from the bottleneck](../compass-advice/SKILL.md#candidates-from-the-bottleneck) says,
  before any real run. Of two candidates, take first the one the run's own calibration serves: one
  instance more or fewer. Another number of stages may need GPUs for its own.

## A refusal, and what Compass does not support yet

Report the words, then act by the kind:

| Kind | How it shows | What to do |
|---|---|---|
| an input is missing | a law or readings `missing` or `stale` | route 3, or the readings command it prints |
| another tree | `only the head is supported` | route 5 |
| a setting no key tells apart | [coverage.md, section 4](../compass-whatif/reference/coverage.md#4-accepted-but-not-priced-say-these-out-loud), its first kind | records under the user's own value price it: calibrate under that value, in a store of its own |
| a setting of the real machine alone | the guides name it: ADVICE.md's [What a space file leaves out](../../../scripts/compass/ADVICE.md#what-a-space-file-leaves-out), and a node's addresses, ports, cards, NICs and Mooncake transport variables | a departure with the guide's reason, for what the run sets itself alone. What else such a setting carries goes where the guide says: `enable_chunked_transfer` and `pd_admission` of `--kv-transfer-config`, the router's policy |
| the deployment cannot run | ATOM's own refusal, and the user's ATOM refuses it too | a result: it stays out; where it is the user's base, ask which command they really serve. Where the user's ATOM runs it, the two trees differ: [Step 1](#step-1-align-with-what-the-user-runs) |
| **Compass lacks a feature** | the user's deployment runs it, and Compass refuses it, fails or hangs on it, or takes it without effect, as it does `--api-server-count` above 1 | support it first, as below |

Of the mechanisms Compass does not model (the same section's second kind), several API servers are a
feature it lacks. [The base](#the-base-checked-first) judges the others, such as transport internals
and Store read failures: within the bounds, a limit to report; where one explains a miss, a feature
Compass lacks. One that only a candidate meets, such as several prefills writing to one decode, is
named beside that candidate.

**Support it first**, then go on:

1. **Stop every simulation that holds the feature.** Do not drop the setting, put a near one in its
   place, leave the configuration out, or report a number taken without it.
2. **Tell the user** which feature it is, how it showed, and which results wait for it.
3. **Build the support by the agent-team flow** ([agent-team.md](../../agent-team.md)). Search the
   open issues and PRs first, and join one that covers it. Else write the brief, which the user sees
   before it is published; then the PR, its review, its gates and its landing. Its named result is
   the simulation that failed, now running with the feature on, and, where the feature costs time,
   its price against a real record that holds it. Publish nothing private.
4. **Go on once it has landed**: update the clone, take Step 1 again, since the change may have moved
   ATOM's digest, and rerun what stopped. On the user's own tree, merge the change into it (route 5).

Configurations without the feature may be simulated meanwhile, but none is named the best while one
that has it waits. Only the user leaves a feature out, in their own words, never at your suggestion;
the report then names it beside every result.

## Lessons: read before the route, written after it

Two files hold what past tasks taught that no guide says. [LESSONS.md](LESSONS.md) is this
repository's, and public. The **notebook**, `~/.claude/compass/LESSONS.md`, is the user's own on this
machine: it may hold what a public repository cannot, and it may not exist yet.

1. **Before the route**, read both whole. Tell the user, in a line each, which lessons this ask meets
   and what each one changes, and keep that list for the report. A lesson changes what you propose; it
   answers no question of Rule 1 and gives no permission of Rule 2.
2. **During it**, note each of these when it happens: a run thrown away, and why; a result that you,
   the user or a reviewer corrected; a configuration better than the search's, and how it was found; a
   setting or a refusal that no guide explains; a time or a size twice or half what you had told the user.
3. **Before the final report**, write each one into the notebook, with the four fields of LESSONS.md,
   its evidence and its date. This needs no question. Where an entry of the notebook already covers
   it, correct that entry or add the new case to its **Why**; where one of LESSONS.md does, the
   notebook's entry holds the new case and names that lesson. Then report which lessons the task used
   and which it added; with none, say none.
4. **From the notebook to LESSONS.md**: propose an entry when it holds beyond one deployment, its
   evidence is open to this repository's readers, and it names nothing private. Show the user its
   text. On their yes it goes in by a PR, never by an edit left in the clone. Where a guide, a skill
   or a command can state the rule or check it, change that instead.

## Out of scope

By the owner: `compass project` (real records priced on another device), the op-level
backend and the step grid. Tell the user no route here covers them.

## FAQ: the first refusal each route meets

| Route | Symptom | Cause | What to do |
|---|---|---|---|
| any | `lacking model shard headers: missing` | the model directory holds no shard headers | `shard_headers`, as [ROOFLINE.md, step 0](../../../scripts/compass/ROOFLINE.md#0-set-up) runs it (CPU) |
| 1, roofline | `lacking memory readings: missing` | no start of this side's configuration was measured | its printed `compass measure memory` command, with its cards and time, on the user's yes |
| 1, 2, roofline | `the step roofline refuses each step it is asked for, leaving these modules unclassified: ...` | the roofline has no form for a module of the model | ROOFLINE.md's [FAQ](../../../scripts/compass/ROOFLINE.md#faq) |
| 1, 2, roofline | `the step roofline refuses steps it is asked for: ... which the machine spec does not state` | the platform states no matrix rate for a format the model uses | give the platform the rate, as the same [FAQ](../../../scripts/compass/ROOFLINE.md#faq) says |
| 1, laws | `lacking step linear law <token>: missing` or `stale (<what moved>)` | no law at this configuration's key | route 3, shown run by run |
| 2 | every candidate `refused`, `... only the head is supported` | the clone is off the head | ADVICE.md's [Traps](../../../scripts/compass/ADVICE.md#traps), or route 5 for the user's own tree |
| 3 | `--api-server-count <n> is among ATOM's arguments; its front-end workers record no response ids, ...` | `compass record` refuses more than one API server ([#4411](https://github.com/jgong5/ATOM/issues/4411)) | record with one API server; a recipe that serves with more runs [a feature Compass lacks](#a-refusal-and-what-compass-does-not-support-yet) |
| 4 | `<cell> holds 1 of real*/; a cell holds two or more real runs` | one real run | `one_real.py` |

Each guide's FAQ or Traps lists the refusals met after the first.

## Complete cases

- Under laws, `compass-advice`'s [Complete case](../compass-advice/SKILL.md#complete-case):
  DeepSeek-V4.1-Flash's P/D ratio study by IRSW4, its decode step law from one server
  instead, P DEP2 and D DEP8. Its scripts
  are bound to its nodes and its tree: read them for parameters, run none.
- Under the roofline, [ROOFLINE.md's worked case](../../../scripts/compass/ROOFLINE.md#the-worked-case-deepseek-v41-flashs-p-dep4-and-d-dep8):
  one case at 1P1D and 2P1D, then the same shapes as a search, on placeholder readings.
