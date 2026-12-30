---
name: compass-advice
description: "Route 2 of the `compass` skill, a configuration search with `compass advice`: load `compass` first, which sends a search here. Takes a P/D ratio (xPyD shapes), a parallel strategy (each instance's TP, DP and EP), or the best configuration at a concurrency, within a GPU count or with no limit, step by step. It first asks which of three scenarios the user wants: listed configurations, a GPU count, or no limit; then goes from a recipe to a space file, the check, a side pair's calibration by IRSW4 (designed real 1P1D records of the pair, fitted by IRSW4's tools) or memory readings started only on the user's yes, the search and the report. It recommends from step linear results; the step roofline only prunes before them and gives the ideal case."
---

# compass-advice

The [`compass`](../compass/SKILL.md) skill sends a search here. If you did not come from it, load it
first: it reads what past searches taught, and writes down what this one does.

[`scripts/compass/ADVICE.md`](../../../scripts/compass/ADVICE.md) is the guide: each step's
command and what it prints. This skill is the order an agent takes it in, what it asks the
user, and what it checks before it reports. Where this skill and the guide or the code
disagree, the guide and the code win: say so to the user.

## What a search rests on

- Compass replaces the forward pass. Each step costs what the space file's backend prices:
  a step linear law, fitted on records a real server wrote on GPUs, or the step roofline
  alone. The search itself runs on CPU, with no GPU device.
- Laws are keyed per instance configuration: the model, the platform, the head's ATOM digest,
  and the engine config `keyed` reads off one instance's ATOM arguments and variables, which
  [calib/README.md](../../../scripts/compass/calib/README.md#1-which-variables-re-key-the-laws-and-the-readings)
  lists; any other moves no law's key. x and y move no key either, so one calibration of
  a P/D side pair serves every xPyD shape over it
  ([D123](../../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)).
  A side's other TP, DP or EP is another key, and another calibration.
- Under the step roofline (`"backend": "step_roofline"`), no law is looked up: each point
  takes each side's memory readings and no calibration, and is read against its peers,
  ungraded ([ROOFLINE.md](../../../scripts/compass/ROOFLINE.md)). A search takes both, each in
  its place ([The two backends](#the-two-backends)).

## Rules

1. **Ask the scenario first; then ask, never pick.** The scenario, the concurrencies, the SLO
   and every departure from the recipe are the user's; in scenario 1 so are the shapes and each
   side's parallel layout. A value the user has not given stays a question, even where a
   template holds one. In scenarios 2 and 3 the layouts and the counts are the search's: do not
   ask for them, and never narrow the search without the user's yes.
2. **No GPU work without the user's yes, and none to search with.** The search and its candidates
   run on CPU. GPUs take a calibration or its readings, a real run of [the base](#the-base-first)
   where the user has none, and after the report a real run of the pick, if the user wants it
   verified: never a real run to compare candidates. Show each command with the cards it takes and
   its time: as printed, `unknown` where it prints so, or the complete case's, said to be that
   case's. On a yes, start it in the background and do not wait; on pit2 it holds a gpool
   lease (`/share_nfs/yajizhan/gpu-pool/skill/SKILL.md`), released when it ends.
3. **A refusal is a result.** Report it verbatim, then act by its kind, as the entry skill's
   [table](../compass/SKILL.md#a-refusal-and-what-compass-does-not-support-yet) says: a feature of
   the user's deployment that Compass lacks is supported first, never departed from or left out.
   Never edit a key, a law or the space file to get past one without the user.
4. **Report as printed**, with no judgement of your own: every point with its SLO mark, its
   grading state and its extrapolated share of steps. In scenario 1 none is picked: the user
   chooses
   ([D111](../../../atom/compass/design/19_adoption.md#d111-results-the-frontier-the-recommendation-the-runner-up)).
   In scenarios 2 and 3 the recommendation is the cell's last line under step linear laws, which
   names the best found
   ([A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget)): give it, say
   whether every other deployment was bounded out or some stayed open, and add no pick of your own
   but a point simulated by [Candidates from the bottleneck](#candidates-from-the-bottleneck),
   named as such.
   Where no simulated point meets the SLO, that line names the lowest TTFT p90 instead: there is
   no recommendation, so say that none met.
5. **The recommendation rests on step linear laws.** A law is fitted on real records, so its
   points err less against a real run than the step roofline's, an ideal case with no host time.
   A roofline result is never the recommendation: give it as the ideal-case reference beside the
   step linear one ([The two backends](#the-two-backends)).
6. **Compare at one concurrency, the whole deployment's.** Every shape, 1P1D or xPyD, is simulated
   at the concurrency the user asked for, never at that times its number of prefill or decode
   instances, and is ranked against points at that concurrency alone. A table that holds several
   concurrencies is read one at a time; its frontier spans them all.

## First, the scenario

Before any reading, space file or command, ask the user which search they want, as one
question with these three choices, unless their words already settle it: then say which one
you took, and why.

| | The user gives | `compass advice` | Space file |
|---|---|---|---|
| **1. Listed configurations** | each configuration whole: how many P and how many D instances, and each side's parallel layout (TP, attention TP or DP, MoE TP or EP, PP, PCP on P, DCP) | simulates exactly those | `dimensions`, each value a whole configuration with its `deployment` `<x>p<y>d` |
| **2. A GPU count** | the most GPUs, and nodes where they limit them | generates layouts and counts, and names the best found within that many GPUs | `budget`: `gpus` as given, `nodes` as given, else the fewest nodes that hold them |
| **3. No limit** | nothing of layouts, counts or GPUs | searches layouts, counts and GPU count freely, and names the best found | `budget`, wide enough that a larger one cannot win (below) |

"Best" is the most throughput per GPU among the points at one concurrency (Rule 6) meeting the SLO
with no refusal.

Then ask only what the scenario leaves open and the user has not said:

- **Every scenario**: the concurrencies, the workload, the recipe and the SLO, and each item the
  entry skill's [Step 1](../compass/SKILL.md#step-1-align-with-what-the-user-runs) finds missing:
  the user's code versions and settings come before any space file. The backend is not
  a question here: [The two backends](#the-two-backends) says which one does what.
  Before asking the SLO, read the `slo` row of
  [ADVICE.md step 1](../../../scripts/compass/ADVICE.md#1-fill-the-space-file), and say what
  an SLO left out means in this scenario as that row does.
- **Scenario 1**: whatever a listed configuration does not state. Never fill in a count or a
  layout. Where the user gives layouts and no counts, on an AgentX workload, offer the
  [sized search](../../../scripts/compass/ADVICE.md#a-sized-search-pd) (`"deployment": "pd"`):
  it estimates N\*, the fewest GPUs that stay stable at the concurrency, and searches the
  counts near it.
- **Scenario 2**: tell the user the search takes G as a ceiling only: it names the best within
  G GPUs, which may use fewer. Its points of exactly G GPUs are not the best at G: the walk skips
  a deployment whose bound is at most the best found on fewer GPUs, and once a level meets the
  SLO it walks only down. A user who needs all G GPUs lists configurations of G GPUs (scenario 1).
- **Scenarios 2 and 3**: do not ask for layouts or counts; they are the search's.

**A search with no limit** widens a `budget` until a larger one cannot win: how, and when nothing
can prove it, is in
[A budget search, No GPU limit](../../../scripts/compass/ADVICE.md#a-budget-search-budget). Where
nothing can, ask the user for the largest budget to search, and report its best found as not
proven. Report the largest GPU count tried.

### The two backends

| | Step roofline | Step linear laws |
|---|---|---|
| What it gives | an ideal case: no host time, each step at the roofline's price | a prediction, from laws fitted on real records |
| What it takes | memory readings | memory readings, and a calibration of each layout |
| Its place in scenarios 2 and 3 | first: which layouts a bound rules out, which are worth calibrating | last: the ranking and the recommendation |

In scenarios 2 and 3, once [the base](#the-base-first) holds, take them in this order:

1. Search the space with `"backend": "step_roofline"` into ROOF_OUT.
2. Search the same space under step linear laws with `--roofline ROOF_OUT`. The layouts with laws
   are simulated; each one lacking a law reads `bounded out`, `past 1 + s`, `no bound` or `open`.
3. Calibrate the `open` layouts on the user's yes, highest bound first (Step 3), and search again.
4. Ask what limits the best point and simulate the neighbours not ruled out
   ([Candidates from the bottleneck](#candidates-from-the-bottleneck)).
5. Give the best of the step linear search's last line and those points as the recommendation.

Rule a layout out by its bound, never by its place in the roofline's ranking: the roofline can
order layouts wrongly. While a layout is `open`, the recommendation is the best among the layouts
with laws: name the open ones beside it. With no law at all, there is no recommendation: report
the roofline's order as a reference, and what calibrating would take. In scenario 1 step linear is
the default too; a user who asks for the roofline alone gets it, marked as the ideal case.

**The scope, said before the search starts**, in a few lines: the scenario, the concurrencies,
the SLO, the backend, and each limit with who set it (the user, the recipe, or Compass). Add no
limit of your own. Compass's own: scenarios 2 and 3, like the sized search, run on an AgentX
workload only (`"select": "agentx"`), so on another workload only listed configurations are
searched; in scenarios 2 and 3, the layouts' widths and the points a cell simulates, as *The
layouts* and *The ceiling* in
[A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) state them; and a
layout without memory readings, or under step linear laws without a law, is not simulated until
the user agrees to measure it. Every PP width from 1 to 8 is listed, and most models have readings
at few of them: name the widths that lack theirs. A decode side runs one stage only: ATOM refuses
more.

## Step 0. Read

On the head of `origin/feature/atomcompass_new`:

- `scripts/compass/ADVICE.md`, whole: the space file, the states, the calibration commands,
  the results, xPyD, the traps.
- For a P/D ratio or a side's parallel shape,
  [`scripts/compass/PD_CONFIG_SEARCH.md`](../../../scripts/compass/PD_CONFIG_SEARCH.md), whole:
  ADVICE.md's steps in a P/D search's order, a side pair's IRSW4 calibration by hand, and
  the complete DeepSeek-V4.1-Flash latest-stack case.
- When the user deploys an ATOM tree whose digest is not the head's, PD_CONFIG_SEARCH.md's
  [Simulating your own ATOM tree](../../../scripts/compass/PD_CONFIG_SEARCH.md#simulating-your-own-atom-tree):
  `compass advice` refuses that tree, so its alignment and calibration run by hand. Show the
  alignment's preview and each calibration run with its cards and time; start neither without
  the user's yes.
- Under the step roofline, [`scripts/compass/ROOFLINE.md`](../../../scripts/compass/ROOFLINE.md),
  whole: what it leaves uncharged, the readings, and its worked case as a search.
- `scripts/compass/USER_QUICKSTART.md` (the CPU container) and `scripts/compass/QUICKSTART.md`
  (the GPU container, the variables, the platform readings).
- `atom/compass/design/19_adoption.md`, D109 to D123: the command, the space file, the results,
  the reuse check and xPyD.
- [`scripts/compass/pair/README.md`](../../../scripts/compass/pair/README.md):
  IRSW4's fit tools.
- [`scripts/compass/calib/README.md`](../../../scripts/compass/calib/README.md): the designed
  one-server calibration the complete case's decode side took.
- The model's own guide, such as
  [`scripts/compass/DSV41_MI355.md`](../../../scripts/compass/DSV41_MI355.md) for
  DeepSeek-V4.1-Flash on MI355X, or [PIT2.md](PIT2.md) for MiniMax-M3.1-Flash's 1P1D search
  on pit2 with the scripts in `scripts/compass/pit2/`.

## Step 1. The space file from the recipe

Start from the template under `scripts/compass/spaces/` nearest the ask; cell X's
(`deepseek-v4.1-cell-x-mi355x-pit2.json`) is DeepSeek-V4.1-Flash xPyD. Fill each field as
[ADVICE.md step 1](../../../scripts/compass/ADVICE.md#1-fill-the-space-file) says:

- each value from the recipe or the user's real-run command, and each value it cannot take from
  them asked (Rule 1);
- each departure with its reason, as
  [What a space file leaves out](../../../scripts/compass/ADVICE.md#what-a-space-file-leaves-out)
  and [What the user decides](../../../scripts/compass/ADVICE.md#what-the-user-decides) say, and none
  to get past a feature Compass lacks (Rule 3);
- a P/D ratio as one dimension of shapes, each `{"deployment": "<x>p<y>d"}`, the sides once in
  `common`; a parallel strategy as values that set a side's TP, DP or EP arguments;
- one candidate per concurrency where the recipe varies a value with it: above one instance a
  side, `per_concurrency` is refused;
- in scenarios 2 and 3, a budget of GPUs and nodes in place of shapes and counts: a
  `*-budget-*.json` template, filled as
  [A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) says, with
  `mooncake_store` one entry a prefill world, or a prefill layout whose chunks its world's
  entry does not state, and `margins` only where the user widens one;
- `backend` left out, for step linear laws, which the recommendation rests on; `step_roofline`
  for the search that comes before it in scenarios 2 and 3, or where the user asks for the
  roofline alone.

## Step 2. The check

Set up as [Before the first search](../../../scripts/compass/ADVICE.md#before-the-first-search)
says: a clone at the head, a container with no GPU device, every path the space file names
mounted there, and `ATOMESH` built from the clone for xPyD. Then run `compass advice SPACE OUT`
and report each candidate's state as printed:
[Each candidate's state](../../../scripts/compass/ADVICE.md#each-candidates-state) lists them.
The same command simulates each searchable point on CPU, which can take hours a point: say so
before a run that has searchable points. So, under step linear laws, the base's space goes through
Steps 2 to 4 first, on its own ([The base first](#the-base-first)), and the search's space only once
the base holds.

## Step 3. Calibrate by IRSW4

Skipped under `"backend": "step_roofline"`: no candidate is missing a law. A point missing
its readings prints its `compass measure memory` command: show it with its cards and time
([ROOFLINE.md, step 1](../../../scripts/compass/ROOFLINE.md#1-memory-readings)), start it
only on the user's yes, then go to Step 4.

The [Ruling on #4483](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129)
calibrates a P/D side pair by IRSW4, PerryZhang01's calibration
([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799),
[D123](../../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)):
designed Cell B 1P1D records of the pair, fitted by the IRSW4 tools. For a pair on one
node's cards, in a space naming its `calibration_config`, `compass advice` prints its one
`pair/calibrate.sh` command: show it as printed, with the node's variables it names
(`STORE_RESET`, `RAILS`, `HARNESS_PYTHON`) and its GPU time, about 4.5 hours of one node in
IRSW4's case. For a wider pair it prints why none serves, and the records run by hand.

Cell X's pair, which IRSW4 recorded flag for flag, waits on
[#4691](https://github.com/jgong5/ATOM/issues/4691), the reproduction
[the Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711)
sets: IRSW4's laws re-keyed to the head and checked on one real record. Its re-key is not a
step of this skill. Until it lands, cell X takes the by-hand route below like any other pair;
tell the user they may wait for that task instead.

Show the user the by-hand route, each step with its cards and its time in the complete case:

1. **The pair's records**: IRSW4's designed segments, generated for the pair's deployment and
   run through `deploy.sh record` of the pair, plus high-load 1P1D records at two
   concurrencies. One node when the pair fits on it, two when it is wider. The complete case:
   P DEP2 on 2 cards and D DEP8 on 8 cards, two nodes, about 2.5 hours for the Cell B records.
2. **The fits**, on CPU: the IRSW4 tools in the order and with the flags its README gives, the
   prefill side's host laws with the stated hops; the decode side's step law by `compass fit
   steps` on the records' `decode/`, as IRSW4's
   [recipe](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7452110254)
   fitted DeepSeek-V4.1's (`sD_A`, about 54 minutes), and its host laws by `compass fit host`
   on a record of the pair. The complete case took its decode step law instead from a
   designed one-server calibration,
   [calib/README.md section 3](../../../scripts/compass/calib/README.md#3-the-steps-with-their-commands):
   one D DEP8 server on 8 cards, about 1 hour with its smoke record.
3. **Each side's memory readings**: the `compass measure memory` command the check prints.

Run each GPU step alone on its node. Then run `compass advice SPACE OUT` again, later or in a
new session, with the same SPACE and OUT.

A budget space under step linear laws calibrates only the layouts a bound leaves open: run it
with `--roofline` as
[A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) says, and show
the user each `open` layout's command, highest bound first; a layout `bounded out` or
`past 1 + s` takes none. After each calibration, rerun SPACE unchanged before widening a margin.

## Step 4. The search

Once both sides of a pair are at their keys, every shape over it is searchable: rerun
`compass advice SPACE OUT` and let it simulate. A rerun skips each finished point; a changed
SLO alone marks the rows again in seconds.

### The base first

Under step linear laws, before any other point, the entry skill's
[check of the base](../compass/SKILL.md#the-base-checked-first): list the recipe's own configuration
alone under `dimensions`, in a space and an OUT of its own, at the concurrency of the user's real run
of it, calibrate its pair (Step 3), simulate it, and compare:
`PYTHONPATH=$T python3 $T/scripts/compass/one_real.py REAL SIM`. Report each error against the
user's bounds. Outside them, no search starts: find the cause first. The complete case checked two
real 900 s runs this way, by per-request pairing, before its grid.

### Candidates from the bottleneck

A search can miss the best layout: it lacks its memory readings or a law, or the estimate calls
it unstable when it is not, as it may where the sessions' contexts do not all fit in the Store,
which it then leaves out. So once the search's last round has ended, ask what limits two of its
simulated points, the recipe's own configuration and the best found so far, each under step linear
laws at the concurrency asked:

```bash
PYTHONPATH=$T python3 -m compass.tools.report.bottleneck OUT/runs/<point> \
    --slo max_ttft_p90_s=<bound> min_interactivity_p90=<bound>
```

Give it the space file's `slo`, each bound that file states. Its help says what each line means.
It reads the simulated point, so **no step here starts a real run**. In scenario 1, offer what it
finds to the user, and add none to the list without their yes.

1. **Report its lines as printed**: the turn's parts, each card's busy share, and each neighbour's
   bound and verdict. A bound is the most a neighbour could gain, never what it will gain. Where
   the requests that load stored KV do most of the waiting for the prefill, the wait may be the
   loads', not the cards': simulate the point with `--device-time-factor prefill=0.8` before any
   candidate that adds prefill cards for it.
2. **List the candidates**: each neighbour not `ruled out`. A neighbour moves one instance or one
   pipeline stage; where the part it eases is a side's cards, add that side's other layouts (TP,
   DP or EP) on as many GPUs. PP takes every width from 1 to 8 that fits the node, 3, 5, 6 and 7
   too. In scenario 2, stay within G GPUs.
3. **Check each candidate's KV memory**, which the command does not read. An engine holds `blocks`
   x `block_size` x `dcp` tokens, the least over its ranks, in the
   `OUT/starts/<point>/now-engine-*.size.json` its start writes; the longest prompt is the `max`
   of `input_sequence_length` in the point's `artifacts/profile_export_aiperf.json`. An engine
   that holds little more than that one prompt did not finish its warmup in one case, so leave
   room for the other requests it serves at once. Keep the recipe's memory fraction unless the
   user agrees to another.
4. **Arrange the simulations.** Tell the user which candidates you would simulate, why, and what
   each still needs. List them whole under `dimensions` in a space of their own, with a new OUT and
   everything else as in the search. Then take [the two backends](#the-two-backends) in order. Each
   PP width, and each layer split, is another key: its memory readings and its calibration take
   GPUs, so they start only on the user's yes (Step 3). Another number of instances takes none, so
   simulate those first.
5. **Compare, and repeat** from the new best, at the search's concurrency (Rule 6): throughput per
   GPU in use, and per whole node beside
   it, since a layout that leaves a card idle may gain nothing per node. Where one stage is much
   busier than the others, move layers off it with `VLLM_PP_LAYER_PARTITION`. Stop when every
   neighbour is ruled out or simulated. Where the point misses the SLO and every neighbour is ruled
   out, one step is not enough: of the neighbours with more GPUs, take those that miss the fewest
   bounds `at best`, simulate the one of them that comes nearest the bounds it misses, and go on
   from it, within the GPUs the user gave.

The recommendation is then the best of the search's last line and these points, each under step
linear laws, meeting the SLO with no refusal. Say where each configuration came from: generated by
the search, or listed from the bottleneck. After the report the user may ask for a real run of the
final pick, to check it.

## Step 5. Before trusting a ranking

- **Extrapolated share**: read each point's share of steps a law extrapolated, and its share
  per instance beside its covered load. A point past what its calibration held has metrics from
  steps nothing measured: say so beside it.
- **The base's errors** ([The base first](#the-base-first)) stand beside the ranking. A base changed
  since its check, by a merge, a new law or a new setting, is checked again.
- **Under the step roofline**, each point reads `ungraded` and 0% extrapolated, and no
  comparison with a real run applies: the roofline prices a lower bound with no host time,
  so report the points' order, not their levels, as an ideal-case reference (Rule 5).

## Step 6. The report

The result table as printed, read one concurrency at a time, each point with its SLO mark,
`OUT/dashboard.html`, each
point's grading state and extrapolated share, the alignment table, the base's errors, each feature
the search waited for or the user left out, and each limit below that the
search met. For a budget space, each cell's lines too: each skip with its bound, `unproven`
where it reads so, each deployment left open at the ceiling with its bound and each level's
simulated, met and open counts there, and the last line. For the candidates from the bottleneck:
the report they came from, each one simulated, and each one left out with its bound or its KV
memory.

## Limits

- Early handoff: xPyD takes no point under it until its simulation is on the branch
  ([#4426](https://github.com/jgong5/ATOM/issues/4426),
  [#4430](https://github.com/jgong5/ATOM/issues/4430)). A deployment that runs it waits for that
  support (Rule 3): ATOM does unless `ATOM_PD_EARLY_HANDOFF` is 0, the prefill's
  `enable_chunked_transfer` is on, or the decode TP is no multiple of the prefill TP.
- A side pair wider than one node: no command is printed; the records run on two nodes by hand.
- A budget search: the open items its
  [guide section](../../../scripts/compass/ADVICE.md#a-budget-search-budget) links.

## FAQ

The guide's [Traps](../../../scripts/compass/ADVICE.md#traps) first. Met beyond them:

| Symptom | Cause | Fix |
|---|---|---|
| `refused: ATOM's config: ValueError: Unrecognized model in <dir>` | the model directory's files are links to a path the container does not mount | mount the links' target too, read-only |
| `readings ...: measure, requirement 1: ... ATOM src` | the store's readings were measured on another tree | the printed `compass measure memory` command, on the user's yes |
| `refused: ... DeepSeek-V4.1 runtime does not support decode TBO` | the branch's DeepSeek-V4.1 refuses decode TBO (`--enable-tbo all`) | the words are ATOM's, and a server it refuses never starts: where the user's ATOM takes the flag, align the tree (the entry skill's Step 1); where it refuses it too, ask which command they really serve |
| `compass record` refuses `--api-server-count` above 1 | its front-end workers record no response ids, tokenizer lines or intake stamps ([#4411](https://github.com/jgong5/ATOM/issues/4411)) | record with one API server; a deployment that runs several waits for their support (Rule 3), and is calibrated after it |
| a simulated 1P1D under early handoff hangs | no router LP starts without `--dp-aware` ([#4426](https://github.com/jgong5/ATOM/issues/4426)) | a feature Compass lacks: support it first (Limits, Rule 3) |
| a run refuses with `0 < router_in_s < router_s` | prefill host laws with no stated router hop | refit them with the stated hops (Step 3) |
| a fitted `prefill.peer_small` of seconds (2.37 s in the complete case) | `--keep-peer-tail`, a flag of `pair/dsv41.json`'s prefill step fit, keeping a few slow steps | refit without it, as the complete case's `cbfit3` did |
| real TTFT 2 to 4 times the simulated one at c768 and c1280 | the real Store's prefix reads failing ([#4505](https://github.com/jgong5/ATOM/issues/4505)) | compare the windows before the failures |

## Complete case

Under the step roofline, ROOFLINE.md's
[worked case](../../../scripts/compass/ROOFLINE.md#the-worked-case-deepseek-v41-flashs-p-dep4-and-d-dep8)
searches 1P1D and 2P1D of P DEP4 and D DEP8 in its step 6. Under laws:

DeepSeek-V4.1-Flash's P/D ratio study by IRSW4, its decode step law from one server
instead, on the team NFS under
`/share_nfs/xingjche/c512opt/`: P DEP2 and D DEP8 at c = 512, 768 and 1280, an 18-point xPyD
grid. Read its scripts for parameters; do not run them. They are bound to its nodes and its
experiment tree, and its laws do not load at the branch's ATOM digest.

| What | Where |
|---|---|
| Cell B records | `runsL/cbcal1` (designed segments), `runsL/cbcal1c` (c64 to c8 points); recorded by `perry/ours/goCB.sh` and `recCB.sh` |
| Designs | `perry/ours/design_b8.py`, `design_pbadd8.py`: IRSW4's, adapted to this pair |
| Fits | `perry/ours/fitCB.sh` into `perry/ours/fitout/cbfit3`: each concurrency's tokens in `laws_c<C>.env`, the run switches in `switches.env` |
| Decode step law, from one server in place of IRSW4's fit | `calD/`: `calD_go.sh`, `calD_rec.sh` |
| Checks before the grid | `perry/ours/val/` |
| Grid | `gridq8.sh` with `irsw4/simIR.sh` |
| Results | `analysis/perryA_grid_metrics.jsonl`, `analysis/errA*.txt` |
| IRSW4, as the case took it | `perry/README.md`, `perry/RECIPE_zh.md`, `perry/CAL_DESIGN_zh.md` |
