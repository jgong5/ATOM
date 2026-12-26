---
name: compass-advice
description: Take a user through a Compass configuration search with `compass advice` on jgong5/ATOM's feature/atomcompass_new, step by step - a P/D ratio (xPyD shapes), a parallel strategy (each instance's TP, DP and EP) or a budget of GPUs and nodes (the layouts and counts generated) - under step linear laws or the step roofline, from a recipe to a space file, the check, a side pair's calibration by IRSW4 (designed real 1P1D records of the pair, fitted by IRSW4's tools) or memory readings started only on the user's yes, the search and the report. The `compass` entry skill routes a search here once the user has chosen the backend. Use when asked for a configuration search, compass advice, a space file, xPyD, a P/D ratio, a parallel strategy, a GPU budget, or 配置寻优, PD 配比, 并行策略, 并行配置.
---

# compass-advice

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
  ungraded ([ROOFLINE.md](../../../scripts/compass/ROOFLINE.md)). The backend is the user's:
  the [`compass`](../compass/SKILL.md) skill asks it.

## Rules

1. **Ask; never pick.** The shapes, each side's parallel layout, the concurrencies, the SLO and
   every departure from the recipe are the user's. A value the user has not given stays a
   question, even where a template holds one.
2. **No GPU work without the user's yes.** Show each command with the cards it takes and its
   time: as printed, `unknown` where it prints so, or the complete case's, said to be that
   case's. On a yes, start it in the background and do not wait; on pit2 it holds a gpool
   lease (`/share_nfs/yajizhan/gpu-pool/skill/SKILL.md`), released when it ends.
3. **A refusal is a result.** Report it verbatim. Never edit a key, a law or the space file to
   get past one without the user.
4. **Report as printed**, with no judgement of your own: every point with its SLO mark, its
   grading state and its extrapolated share of steps, and none picked: the user chooses
   ([D111](../../../atom/compass/design/19_adoption.md#d111-results-the-frontier-the-recommendation-the-runner-up)).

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
  and [What the user decides](../../../scripts/compass/ADVICE.md#what-the-user-decides) say;
- a P/D ratio as one dimension of shapes, each `{"deployment": "<x>p<y>d"}`, the sides once in
  `common`; a parallel strategy as values that set a side's TP, DP or EP arguments;
- one candidate per concurrency where the recipe varies a value with it: above one instance a
  side, `per_concurrency` is refused;
- a budget of GPUs and nodes in place of shapes and counts: a `*-budget-*.json` template, filled
  as [A budget search](../../../scripts/compass/ADVICE.md#a-budget-search-budget) says, with
  `mooncake_store` one entry a prefill world, or a prefill layout whose chunks its world's
  entry does not state, and `margins` only where the user widens one;
- `backend` as the user chose it: left out for step linear laws, `step_roofline` for the
  roofline.

## Step 2. The check

Set up as [Before the first search](../../../scripts/compass/ADVICE.md#before-the-first-search)
says: a clone at the head, a container with no GPU device, every path the space file names
mounted there, and `ATOMESH` built from the clone for xPyD. Then run `compass advice SPACE OUT`
and report each candidate's state as printed:
[Each candidate's state](../../../scripts/compass/ADVICE.md#each-candidates-state) lists them.
The same command simulates each searchable point on CPU, which can take hours a point: say so
before a run that has searchable points.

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

## Step 5. Before trusting a ranking

- **Extrapolated share**: read each point's share of steps a law extrapolated, and its share
  per instance beside its covered load. A point past what its calibration held has metrics from
  steps nothing measured: say so beside it.
- **The basis candidate against its real run**: where the user has a real run of the recipe's
  own configuration, compare its simulated point with it,
  `PYTHONPATH=$T python3 $T/scripts/compass/one_real.py REAL SIM`, and report each error. The
  complete case checked two real 900 s runs this way, by per-request pairing, before its grid.
- **Under the step roofline**, each point reads `ungraded` and 0% extrapolated, and no
  comparison with a real run applies: the roofline prices a lower bound with no host time,
  so report the points' order, not their levels.

## Step 6. The report

The result table as printed, each point with its SLO mark, `OUT/dashboard.html`, each
point's grading state and extrapolated share, Step 5's errors, and each limit below that the
search met. For a budget space, each cell's lines too: each skip with its bound, `unproven`
where it reads so, each deployment left open at the ceiling with its bound and each level's
simulated, met and open counts there, and the last line.

## Limits

- Early handoff: xPyD leaves out a point under it until its simulation is on the branch
  ([#4426](https://github.com/jgong5/ATOM/issues/4426),
  [#4430](https://github.com/jgong5/ATOM/issues/4430)).
- A side pair wider than one node: no command is printed; the records run on two nodes by hand.
- A budget search: the open items its
  [guide section](../../../scripts/compass/ADVICE.md#a-budget-search-budget) links.

## FAQ

The guide's [Traps](../../../scripts/compass/ADVICE.md#traps) first. Met beyond them:

| Symptom | Cause | Fix |
|---|---|---|
| `refused: ATOM's config: ValueError: Unrecognized model in <dir>` | the model directory's files are links to a path the container does not mount | mount the links' target too, read-only |
| `readings ...: measure, requirement 1: ... ATOM src` | the store's readings were measured on another tree | the printed `compass measure memory` command, on the user's yes |
| `refused: ... DeepSeek-V4.1 runtime does not support decode TBO` | the branch's DeepSeek-V4.1 refuses decode TBO (`--enable-tbo all`) | ask the user: a departure without it, or the candidate stays out |
| `compass record` refuses `--api-server-count` above 1 | its front-end workers record no response ids, tokenizer lines or intake stamps ([#4411](https://github.com/jgong5/ATOM/issues/4411)) | record with one API server |
| a simulated 1P1D under early handoff hangs | no router LP starts without `--dp-aware` ([#4426](https://github.com/jgong5/ATOM/issues/4426)) | leave early handoff out (Limits) |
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
