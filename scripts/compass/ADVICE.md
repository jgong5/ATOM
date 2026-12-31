<!-- SPDX-License-Identifier: MIT -->
# Compass advice: from a space file to its simulated configurations

This page takes a user from the configurations they would deploy to each one
simulated, with its SLO mark, for the user to choose; Compass recommends none,
but for a budget search's cell, whose last line names the deployment meeting
the SLO with the most throughput per GPU ([A budget search](#a-budget-search-budget)).
You write them into a space file, run `compass advice SPACE OUT`, start
the calibrations it prints for what the store lacks, and run it again until every
point is simulated. Each step below is one command and the output it prints. A
person and an agent follow the same steps; an agent also keeps the rules in
[With an agent](#with-an-agent).

[QUICKSTART.md](QUICKSTART.md) is the developer's path for one configuration:
records, fits, real runs and grading. This page uses its variables, its platform
readings and, for a search that prints a command and the commands it prints, its
GPU container, and never grades. [USER_QUICKSTART.md](USER_QUICKSTART.md) predicts
one configuration on a host with no GPU at all.
[PD_CONFIG_SEARCH.md](PD_CONFIG_SEARCH.md) orders these steps for a P/D ratio
and parallel-shape search, and walks a complete case.

## Limits

- **A GPU only to calibrate.** The search needs no GPU device and runs on any
  host's CPU: a simulated server starts with no ROCm driver, and host laws fitted
  on another CPU serve, predicting the host they timed. A search whose candidates
  the store serves runs in a container with no GPU device, as USER_QUICKSTART's
  [Environment](USER_QUICKSTART.md#environment) sets one up. Each command a
  search prints for step 3, a calibration or a readings measurement, takes the
  target's GPUs, so a search that prints one runs on a node of the type it
  predicts, in the GPU container of QUICKSTART's
  [Environment](QUICKSTART.md#environment).
- **The integration head.** The tree runs at the tip of
  `origin/feature/atomcompass_new` as last fetched, or at the commit the space file
  freezes. A tree whose ATOM digest (`compass/engines/atom/run/__init__.py::atom_digest`)
  differs from that commit's is refused, both digests named. A change outside
  ATOM's Python and the real-run code of the LP runtime and the clock shims in `compass/core/{runtime,time_shim,zmq_shim}.py`, such
  as most Compass tasks' own, leaves the digest alone and passes.
  PD_CONFIG_SEARCH.md's
  [Simulating your own ATOM tree](PD_CONFIG_SEARCH.md#simulating-your-own-atom-tree)
  simulates another tree without this command.

## Before the first search

Set up QUICKSTART's [Environment](QUICKSTART.md#environment) and
[Variables](QUICKSTART.md#variables), with these differences.

- **A search whose candidates the store serves takes no GPU device.** It runs in
  the container [Limits](#limits) names, set up as USER_QUICKSTART's
  [Environment](USER_QUICKSTART.md#environment) does, not in QUICKSTART's GPU
  container, which takes `--device /dev/kfd`. The GPU container, on a node of the
  type the search predicts, is for a search that prints a calibration or a
  readings measurement, and for the commands it prints.

- **The tree is a clone, not a snapshot.** The check reads the head from git, so
  `$T` is a clone of `https://github.com/jgong5/ATOM` checked out at the head, and
  the container mounts it at its own path. A `snapshot.sh` tree is refused: `the
  tree atom resolves under, ..., is not a git repository's root`. Before each
  search:

  ```bash
  # host, in the clone
  git fetch origin
  git checkout --detach origin/feature/atomcompass_new   # or the commit SPACE freezes
  ```

  Once, in the container, since git there runs as root on your files:

  ```bash
  git config --global --add safe.directory "$T"
  ```

- **The variables a search and a calibration read**, in every shell that runs one:

  ```bash
  export HARNESS_PYTHON=$SIM_PY    # each simulated point's client; unset, no point runs
  export AIPERF_PYTHON=$REAL_PY    # a calibration's real clients
  export AITER_LOG_LEVEL=WARNING   # as QUICKSTART: a law's key holds the environment
  compass() { $T/scripts/compass/compass "$@"; }
  cd /
  ```

A search reads the platform readings of the target's cards (QUICKSTART's
Environment, "The platform") from the store the space file names. Where that
store holds none at SPACE's machine, it reads the copy committed for that
machine under [laws/platform_readings/](laws/platform_readings/), and looks
every law and readings entry up at the copy's stack, the `software_stack` and
`torch` of its `key`; with neither, every candidate is refused with the store's
reason. A calibration publishes at the stack it ran at, so a store holding no
platform readings serves what it published only when that stack is the copy's:
unless the target runs that stack, publish the target's readings into the shared
store, as QUICKSTART's Environment does, before the first calibration.

## 1. Fill the space file

A space file is one JSON object. Its fields, their values and the expansion are
[19_adoption.md, D110](../../atom/compass/design/19_adoption.md#d110-the-space-file);
read it first. The templates under [spaces/](spaces/) show the shape, and no
command reads one unless you name it as SPACE.

Take each field from what the user asks for:

| Field | From |
|---|---|
| `model` | the model directory the user serves; the recipe's `--model` names one too |
| `machine` | `device`, the target's datasheet under `compass/cost/devices/` (`mi355x`); `ptl`, what `cat /sys/bus/pci/devices/*/ptl/ptl_enable` prints on the target, `disabled` where it finds no file; `network`, the link a P/D candidate's KV moves over, when its sides are on two nodes or it is xPyD: a file under `compass/cost/networks/` named without `.json`, or a network file's absolute path, such as the link a record's own KV writes were fitted to; `stack`, left out until a search refuses, listing the store's several readings, then the one the user runs |
| `store` | the shared store, an absolute path |
| `commit` | only when the user freezes the search at one commit |
| `backend` | left out, for step linear laws; `step_roofline` when the user asks for a search on memory readings alone ([below](#a-search-on-the-step-roofline-alone)), and for the pass before a budget search's step linear one ([A budget search](#a-budget-search-budget), Bounded calibration) |
| `workload` | the traces file's absolute path; `select`, the traces (`0-255`) or `agentx`; each concurrency the user asks for, whatever band a recipe runs its variant at, the whole deployment's clients at every shape and never times its instances; `duration_s` only when the user names one |
| `slo` | the user's bounds; a bound they do not state is left out, and bounds nothing; a space holding a `pd` candidate or a `budget` may leave `slo` out, which then reads TTFT p90 at most 5 s ([A sized search](#a-sized-search-pd)); `{}` bounds nothing |
| `seeds` | left out, unless the user compares send orders, as a routing what-if's paired seeds: a list of send-order seeds, such as `[0, 1, 2, 3]`. Each point then runs once per seed, its client under `COMPASS_HARNESS_SEND_ORDER_SEED` and a P/D deployment's router LP seeded from it; a space with a point offloading to an lmcache server takes none |

Then the configurations. One dimension whose values are whole configurations, as
the DeepSeek-V4-Pro template's `config`, fits any list of configurations. Several
dimensions, such as `tp` and `mtp`, fit a product the user asks for, with `exclude`
removing the combinations they do not want.

### From a recipe's server command to a block

Each configuration has a basis: a recipe and the variant in it, or the user's own
real-run command. Copy its server command into blocks by these rules.

- **`basis`** names the recipe's path and its variant, in any words that tell it
  from the recipe's others, such as
  `recipes/DeepSeek-V4-Agentic-InferenceX.md, DP attention`; for a user's command,
  where it came from.
- **What every candidate shares goes into `common`**, the rest into the value's
  block. Each argument or variable is set in one block only: two blocks that set
  one thing to different values refuse the candidate.
- **`--model`** is the `model` field, never an argument, and the recipe's own
  path takes no departure.
- **An argument is a long flag** mapped to its value: `--level 3` is
  `"--level": 3`, a number written as a number; a bare flag is `true`, such as
  `"--enable-dp-attention": true`, and its negation keeps the `--no-` spelling,
  `"--no-enable_prefix_caching": true`. A short flag takes its long name from
  `atom/model_engine/arg_utils.py`: `-tp` is `--tensor-parallel-size`, `-pp`
  `--pipeline-parallel-size`, `-dp` `--data-parallel-size`. The parser reads
  `--a_b` as `--a-b`, so either spelling of the recipe's serves, once.
- **A value the recipe computes from the concurrency** goes into
  `per_concurrency` as the factor: `--max-num-seqs $(( CONC * 2 ))` is
  `"per_concurrency": {"--max-num-seqs": 2}`.
- **Each `export` before the server** is `env`, its value a string.
- **A 1P1D recipe** gives the candidate `"deployment": "1p1d"`. What both sides'
  commands share goes into the block's own `args` and `env`, what one side alone
  takes into its `prefill` or `decode` block. A recipe with several instances of
  a side is [xPyD](#xpyd-x-prefill-and-y-decode-instances).
- **The router's arguments**, on a P/D candidate, are the block's `router`: a
  list of `atomesh launch` words its points' router takes after `compass
  advice`'s own flags, such as `["--dp-aware", "--cache-threshold", "0.8"]`.
  Two blocks of one candidate give it one list or none, and a single-node
  candidate takes none. A word `deploy.sh run` refuses for a simulated router,
  such as `--prefill`, a limiter or a wall-clock bound, refuses the candidate
  at its start.
- **A variant that adds to another**, as the single-node recipe's LMCache variant
  adds variables to the DP attention one, is written whole in its own value.
- **An LMCache server's command** (`lmcache server ...`) goes into the block's
  `lmcache_server`, each flag written as an argument is, but `--host` and
  `--port`: `compass advice` gives each point its own server address.
- **A Mooncake Store**, on a configuration whose prefill offloads to one
  (`ATOM_KV_OFFLOAD=mooncake_store`), is the block's `mooncake_store`: the
  absolute path of the file holding the `mooncake_store` entry that `compass run
  --mooncake-store` takes, with the master's flags, the owners' bytes and the
  laws pricing the Store's lookups and copies. Every point of the candidate runs
  with that file, each deployment starting its own Store at a port it draws, so
  the block gives the Store no address. A budget space's `common` may name one
  entry a prefill world or a prefill layout
  ([A budget search](#a-budget-search-budget)).
- **ATOM's in-process LMCache tier**, on a configuration whose instances offload
  through it (`ATOM_KV_OFFLOAD=lmcache`), is the block's `lmcache_offload`: the
  absolute path of the file holding the `lmcache_offload` entry that `compass run
  --lmcache-offload` takes, with the chunk size and replica width it was fitted
  at and the laws pricing the tier's lookups, stores and loads. Every start of
  the candidate's points, on one server or xPyD, runs with that file; the tier
  lives in each rank, so the block gives it no address.
- **Every other argument and variable** of the server command is kept as the
  recipe gives it; only the next two sections take any out or change one.

### What a space file leaves out

A recipe's command also holds what `compass run`, `deploy.sh` and `client.sh`
set themselves. Leave each of these out. Where it is an argument or a variable of
the server, write it into the block's `departures` with this reason, in `common`
when every candidate's recipe sets it:

| Left out | Reason to write |
|---|---|
| `--host`, `--server-port` | unset: compass run and compass record assign it and refuse it among ATOM's arguments |
| `--served-model-name`, when the recipe sets it to the model path | unset: ATOM then serves the model under its --model path, the value the recipe gives |
| `--kv-transfer-config` | unset: deploy.sh adds each side's and refuses one among ATOM's arguments; the recipe's other keys, such as `enable_chunked_transfer` and `pd_admission`, are `PREFILL_KV_EXTRA`'s and `DECODE_KV_EXTRA`'s, JSON variables of the block's `env` outside `prefill` and `decode`, which deploy.sh merges into that side's |
| `HIP_VISIBLE_DEVICES` | unset: a real side's cards are deploy.sh's --gpu, and a simulated side uses none |
| `ATOM_HOST_IP` | unset: a node's own address, which a real side takes from scripts/compass/README.md's 1P1D deployment |
| `MC_ENABLE_DEST_DEVICE_AFFINITY` | unset: a real side on crsuse2-m2m-v3-005 and -013 takes scripts/compass/README.md's Mooncake variables instead |
| `ATOM_PD_RANK_MAPPING_POLICY` | unset: CI's router script reads it, and ATOM does not |
| `AITER_LOG_LEVEL`, on a 1P1D side | unset: deploy.sh sets WARNING itself |
| `PYTHONUNBUFFERED` | unset: it orders log lines, not the engine's work |
| `--block-size`, on a DeepSeek-V4 checkpoint | unset: ATOM sets 256 on any DeepSeek-V4 checkpoint, so the recipe's value has no effect |
| `ATOM_KV_OFFLOAD_EXTRA_CONFIG`, when it names only the LMCache server's host and port | unset: compass advice sets it to each point's own lmcache server, whose host and port it assigns |
| the router's `--policy` | unset where the block gives no `router`: compass advice starts the router with its own flags, then the block's `router`; with one worker a side no policy chooses, and with more atomesh's default, cache_aware, does; the policy a recipe sets for several workers goes into the block's `router` |

Some things a recipe sets are no instance's and take no departure: the rest of
the router's command (`deploy.sh` starts it, with `compass advice`'s flags), the
client's with its `AIPERF_*` variables (`client.sh` runs it from `workload`), a
variable ATOM does not read that the recipe sets only to build another value, as
`NODE_IP` builds `ATOM_HOST_IP` and `--kv-transfer-config`, the Mooncake
variables the README's 1P1D deployment gives a real side, and the commands that
start a Mooncake Store's master and owners (the entry holds their flags). Keep
each other variable the recipe gives the server for LMCache, such as
`ATOM_KV_OFFLOAD`, as it gives it, and any key of `ATOM_KV_OFFLOAD_EXTRA_CONFIG`
but `lmcache.mp.host` and `lmcache.mp.port`. Keep the variables the recipe gives
a side for a Mooncake Store, `ATOM_KV_OFFLOAD` and its
`ATOM_KV_OFFLOAD_EXTRA_CONFIG`, as it gives them: a start refuses a protocol,
chunk size or pool size there other than the entry's.

### What the user decides

Some values no recipe gives: one value where the recipe varies it with the
concurrency, a switch turned the other way, a memory fraction the target needs.
Take each from the user, write it in its block, and give it a departure with the
user's reason. A departure is keyed by the argument in either spelling, `--a_b`
or `--a-b`, `--no-x` and `--x` being one. It sits in the block of each candidate
whose recipe it departs from, even when the value sits in `common`, as S1's
`--max-num-seqs` does below, and never in a side's: a value that differs by side
states each side's in one reason. Without the user's value, keep the recipe's
and the decision open: an agent asks, and never picks one. A configuration that
does not start on the target, such as one out of memory, comes back from step 2
refused, with the start's error.

### Example: S1 from its recipe

The DeepSeek-V4-Pro template's S1 is the TP server of
`recipes/DeepSeek-V4-Agentic-InferenceX.md`, with one decision of the user's:
`--max-num-seqs` 512, not twice the concurrency, so each configuration takes one
memory-readings entry. Its two variables, `AITER_BF16_FP8_MOE_BOUND` and
`ATOM_MOE_GU_ITLV`, and its `-tp 8`, `--kv_cache_dtype fp8` and
`--enable_prefix_caching` are every configuration's, so they sit in `common` with
`--max-num-seqs`, and S1's block holds the rest:

```json
"S1": {
  "basis": "recipes/DeepSeek-V4-Agentic-InferenceX.md, TP",
  "args": {
    "--index_cache_dtype": "fp4", "--method": "mtp", "--num-speculative-tokens": 3,
    "--spec-decode-acceptance-length": 2.49, "--gpu-memory-utilization": 0.9,
    "--max-num-batched-tokens": 16384, "--attn-prefill-chunk-size": 16384,
    "--state-checkpoint-interval-tokens": 8192, "--level": 3, "--cudagraph-mode": "FULL"
  },
  "departures": {
    "--served-model-name": "unset: ATOM then serves the model under its --model path, the value the recipe gives",
    "--max-num-seqs": "512, not twice the concurrency: one value keeps one memory-readings entry per configuration"
  }
}
```

`--host` and `--server-port` take their departures in `common`, since every
recipe sets them.

### A search on the step roofline alone

`"backend": "step_roofline"` prices every point by the step roofline alone, from
its memory readings: no law is looked up and no calibration printed, so a P/D
ratio or parallel search over many side configurations takes minutes of GPU for
readings, not hours of calibration each. The rule is
[19_adoption.md, D109](../../atom/compass/design/19_adoption.md#d109-compass-advice-one-command-three-steps).
What changes:

- The check prints `roofline <instance>: classified` in place of each law
  verdict, and no candidate is `missing a law` or `calibrating`.
- A model holding a module the roofline cannot price is `refused` with `the step
  roofline refuses each step it is asked for, leaving these modules
  unclassified: <modules>`, and stays out; the user's own model is supported
  first, as a configuration Compass refuses is (below).
- One whose steps reach a matrix rate the platform does not state is `refused` with
  `the step roofline refuses steps it is asked for: <kind> reads ..., which the machine
  spec does not state`: give the platform that rate, as ROOFLINE.md's
  [FAQ](ROOFLINE.md#faq) says.
- A point missing its readings prints its `compass measure memory` command, as
  under laws.
- Each point runs with `--step-roofline` and no host laws, every hop at its
  floor. The text reads `Laws: none; the step roofline alone priced every
  step.`, and a coverage report names no command.

## 2. Run the search

```bash
compass advice SPACE OUT
```

OUT is the search's directory, made when absent; keep it for every rerun. The
command checks, simulates and writes the results in one run. Each step prints its lines once
it has ended, so the simulation prints nothing until its last point ends:

1. **The expansion.** A space file it cannot expand is refused in one line naming
   the file and the field, such as `compass advice: SPACE: candidate S1:
   --max-num-seqs 512 in common, but --max-num-seqs 256 in
   dimensions.config.S1`, and nothing is
   written. Otherwise `OUT/candidates.json` holds each candidate and point with
   its full arguments.
2. **The check.** First the head it took, `the reuse check at <commit>
   (origin/feature/atomcompass_new), ATOM digest <digest>: verdicts in
   OUT/reuse.json`, or `the reuse check refuses: <reason>`. Then each candidate:
   its deployment and basis, each departure, where it was looked up, each law and
   readings verdict, and its state (below). It ends `<N> points searchable, each
   state in OUT/states.json`. A searchable point has started once with no traffic,
   its log under `OUT/starts/`. Nothing is calibrated or measured. On the
   DeepSeek-V4-Pro template with no law in the store, this took about a minute on
   16 cores ([#3497](https://github.com/jgong5/ATOM/pull/3497)).
3. **The simulation.** Each searchable point runs on a fresh server with one
   client run, into `OUT/runs/<candidate>-c<concurrency>/`, its server's output in
   `<point>.log` and its client's in `<point>.client.log` beside it. Points run in
   parallel, as many as the host's CPUs hold at one CPU per rank. Meanwhile
   `OUT/runs/<point>/point.json` appears as each point finishes. At the end,
   each prints `<point>: finished in <dir>, <s> CPU s`, or `failed after 2
   tries` with each try's reason, then a total line. A rerun skips a finished
   point. Under `seeds`, each seed's run is `OUT/runs/<point>-s<seed>/`,
   printed as `<point> seed <seed>`.
4. **The results**, in `OUT/results.json`: the SLO, the backend and the result
   table, each row with its SLO mark; the printed lines add the command that
   makes what each coverage report lacks. Nothing is recommended.

Ctrl-C stops every point; a finished point keeps its run, and the next search
takes up the rest. A second Ctrl-C is ignored while they stop: a server still up
30 minutes after the first is killed.

### Each candidate's state

| State | What it prints | Next |
|---|---|---|
| `searchable` | `N of M points searchable`, each other point with its own state | step 3 simulates it |
| `missing a law` | `made by:` the command that makes the law, or why none can; `calibration:` the last line of one that stopped | [3. Calibrate what is missing](#3-calibrate-what-is-missing) |
| `calibrating` | `calibration:` its status file, how many steps have ended and its last line; `resumed, once no calibrate.sh runs, by:` its command | run the search again later |
| `missing readings`, a point of a searchable candidate | `made by:` its `compass measure memory` command | [3. Calibrate what is missing](#3-calibrate-what-is-missing) |
| `refused` | `refused:` ATOM's or Compass's refusal, verbatim | below |
| `failed` | `failed:` each line of a start that found a port already in use twice, its first attempt kept beside it as `OUT/starts/<point>.clashed` | run the search again, which starts it again |

A refusal is a result, not a step to work around:

- **An argument ATOM rejects** (`ATOM's parser: ...`, `ATOM's config: ...`) or a
  start's error, such as an out-of-memory one: correct the space file with the
  user, and run the search again.
- **Another tree**: check the clone out at the head again (Before the first
  search).
- **A law whose own held-out figure misses the 5% gate** at the head: no
  calibration of the same configuration fixes it. Tell the user; the candidate
  stays out.
- **A configuration Compass refuses**, such as `--disagg-constrained` under
  `--enable-rapidserve`: it stays out. Where the user's own deployment runs it,
  Compass supports it before the search goes on, as the
  [compass skill](../../.claude/skills/compass/SKILL.md#a-refusal-and-what-compass-does-not-support-yet)
  says; no departure takes its place.

## 3. Calibrate what is missing

Each `made by:` command runs on the target's GPUs. An agent shows it to the user
and starts it only on the user's yes ([With an agent](#with-an-agent)).

**A single-node law** is one `calibrate.sh` command: the records the law's backend
plans from the configuration, then the fits. It prints as one line of variables,
the script, its OUT and one quoted argument per record, followed by indented
notes:

```
AITER_BF16_FP8_MOE_BOUND=0 ... MODEL=... GPU=0,1,2,3,4,5,6,7 SERVER_ARGS='...' STORE=<the shared store> <T>/scripts/compass/calibrate.sh OUT/cal/S1 '1 --trajectory-start-min-ratio 0 ...' ... 'trace 16' 'trace 4'
  before it runs, set AIPERF_PYTHON, which calibrate.sh requires and this environment does not set
  expected time: unknown, as no earlier calibration's status is read for it
```

The first line is the command. `GPU` names every card the configuration uses.
Its GPU time is those cards times its wall time: say `unknown` as printed, with
the number of records and cards, and add no estimate of your own. A note `no
trace run, which compass record refuses` says why the law's prefill will stay
unfitted; show it with the command.

Start it in the background, so it outlives the shell, its output beside its
directory, with the variables set as Before the first search sets them:

```bash
mkdir -p OUT/cal
setsid nohup env <the first line> > OUT/cal/S1.log 2>&1 < /dev/null &
```

Run it alone on the node, on idle GPUs, as QUICKSTART's Environment says: a
calibration beside other work fits that load into its laws.

**Where it publishes.** With `STORE=<the shared store>`, as printed when the
shared store holds neither readings at the configuration's key nor a law of it
at the head, it publishes the law and the memory readings there, and the next
`compass advice SPACE OUT` reads them. Without
`STORE`, as printed when the shared store holds one of them, which a second
publish at its key would meet, it publishes into its own
`OUT/cal/<candidate>/store`. Once a calibration has started, its printed command
keeps the store it started with, which its `OUT/cal/<candidate>/inputs` names,
so a resume publishes where the first run did. A search looks each candidate up
in those stores, the latest published into first, then in the shared store. A
store holding no platform readings, as a calibration's own store starts, is read
with the copy committed for SPACE's machine (Before the first search), and
passed by where there is none. So once a calibration has ended whose stack is
not the copy's, or whose machine has no copy, take the platform readings into
its store on two idle cards of the target, as QUICKSTART's Environment ("The
platform") takes them:

```bash
compass measure device --gpu <a card>,<another card> --store OUT/cal/S1/store --out OUT/cal/S1.device
compass fit device OUT/cal/S1.device --store OUT/cal/S1/store --out OUT/cal/S1.readings
```

- **Check on it**: `compass advice SPACE OUT` prints the candidate `calibrating`
  with a `calibration:` line: its status file, `OUT/cal/S1/status`, how many
  steps have ended and the file's last line. The file holds a line per step's
  start, its end with its wall seconds, or its failure with its reason, each
  stamped in UTC: `cat OUT/cal/S1/status`. Each step's own log is in
  `OUT/cal/S1/`, and the script's in `OUT/cal/S1.log`. A status file whose last
  line is a start long past, with no `calibrate.sh` running, is a calibration
  killed with no chance to record it, as a node's job end kills one: resume it
  with the command its `resumed, once no calibrate.sh runs, by:` line prints.
- **Resume a stopped one**: run the same command again, in the background as
  above. A failed calibration's state is `missing a law`, its `calibration:`
  line naming the step that failed and why, and its `made by:` command is the
  same. `calibrate.sh` skips each step whose output exists and takes a stopped
  one again; its other refusals and exit codes are in its header.
- **Its end** prints the published tokens, the law's held-out errors, a table of
  each step's wall seconds, the node-hours every take of every step held, and
  this run's wall time; the status file's last line is then `end calibration
  <h> node-hours`.
- **Calibrate again**: once a calibration has ended, a search that still finds
  the law missing, as after the head has moved or the performance variables
  have changed, prints the next one into a new directory, `OUT/cal/S1+2`, then
  `OUT/cal/S1+3`, and reads that one's status; start it as above, its log in
  `OUT/cal/S1+2.log`. Where the next one would take the ATOM arguments, traces
  and records the ended one took (on 1P1D, each side's ATOM arguments, the
  router's and the sides it fits), and each law that one fitted is at its
  configuration's key (its model, the machine's platform, the head's ATOM
  digest, and its engine config with the performance variables), it would refit
  those laws, so `made by:` says so in place of a command and names the store
  they are in; the law's verdict line says what it lacks.

**A missing point's readings** take `compass measure memory --gpu G --out D
--store <store> -- <ATOM's arguments>`, as printed, under the variables it
names: `G` the cards the configuration uses, `D` a fresh directory. It is one
engine start on those cards. Where the store the candidate is looked up in holds
stale readings at one point's key, which it refuses a second publish at, every
point's command names a new store, `OUT/cal/readings@<digest>/store`, those
whose readings that store holds too, as a run reads one store. A search looks
it up as it does a calibration's own: it starts with no platform readings, so
take them into it as a calibration's store takes them (above).

**A P/D side pair's laws**, a 1P1D or an xPyD candidate's, come from IRSW4,
PerryZhang01's calibration of a side pair
([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799),
[D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)):
designed real 1P1D records of the pair, fitted by IRSW4's tools
([pair/](pair/README.md)). For a P/D candidate a side of which lacks a law,
`compass advice` prints, once a side pair, one
[`pair/calibrate.sh`](pair/README.md#recording-a-side-pair-calibratesh-and-recordsh)
command into `OUT/cal/<candidate>`. It takes the space's `calibration_config`,
a config's name in `pair/`, as `dsv41`, or an absolute path; each side's cards,
the prefill side's first, its ATOM arguments and its own variables, as the check
resolved its key; `compass advice`'s own router flags
(`compass/engines/atom/advice/check.py::ROUTER`), never a block's `router`; the
space's traces; the candidate's `mooncake_store` as `STORE_ENTRY`; and the
store:

```
AITER_LOG_LEVEL=WARNING ... TRACES=... MODEL=... PREFILL_GPU=0,1 DECODE_GPU=2,3,4,5 PREFILL_ARGS='...' DECODE_ARGS='...' PREFILL_ENV='...' ROUTER_ARGS='--backend atom ...' STORE_ENTRY=<the Store's entry> STORE=<the shared store> <T>/scripts/compass/pair/calibrate.sh OUT/cal/4p4d <T>/scripts/compass/pair/dsv41.json
  before it runs, set HARNESS_PYTHON and STORE_RESET and RAILS, which calibrate.sh requires and this environment does not set
```

`STORE_RESET` and `RAILS` are the node's own setup: the command that empties
its Store at a capacity, and the `PD_RAIL_READY` lines its NICs give
([pair/README.md](pair/README.md#recording-a-side-pair-calibratesh-and-recordsh)).
Set them and `HARNESS_PYTHON`, then run the command on a node of the target
type under a whole-node lease, in the background; IRSW4's four records took
about 4.5 hours of one node. It fits both sides, into the shared store when
that holds neither side's law nor readings at its key, else into its own,
`OUT/cal/<candidate>/store`. Every other candidate over the same side pair, at
any shape, prints `<candidate>'s calibration in OUT/cal/<candidate>, whose law
is at this configuration's key, publishing into <store>`. A prefill side whose
host laws hold no `relay` term, as a law fitted on one server or a law file,
reads `calibrate`, requirement 5: only a record of the pair times the relay.
`compass advice` reads its status file as one server's, above, and its resume
is [pair/README.md](pair/README.md#recording-a-side-pair-calibratesh-and-recordsh)'s.
Show the user every command the candidate prints. Where none serves, it prints
`no calibrate.sh command:` and why: the sides take more cards than one node
holds, as two TP8 sides on an 8-card MI355X do, a deployment on two nodes, as
[the 1P1D deployment](README.md#a-1p1d-deployment-across-crsuse2-m2m-v3-005-and--013)
takes one, being no one command; the space names no `calibration_config`; or
the config calibrates another architecture than the model's `config.json`
names. `calibrate.sh`'s 1P1D record list stays a command you may run by hand;
`compass advice` prints it for no P/D candidate.

Then run `compass advice SPACE OUT` again, now or in a later session, rather than
waiting on the calibration: a candidate whose law has published is searchable,
and one whose calibration is still running reads `calibrating` until it has.

## 4. Read the results

Once every point you need is simulated, the last lines of `compass advice SPACE
OUT` are the result. The table holds one row per point: configuration,
concurrency, both throughputs per GPU, both interactivities, P90 TTFT, P90
end-to-end latency, its SLO mark, whether it is on the frontier, its grading
state, its pricing-method shares, its extrapolated share of steps and its
refusal. The mark reads `met`, or each bound the point misses with its value
against the bound, such as `p90 TTFT 7.200 s over 5 s`; a bound whose metric
has no value is missed, and a point with no metrics has no mark. A coverage
report keeps its mark beside its refusal. Compass recommends none: choose among
the rows. For the best shape at a concurrency, compare that concurrency's rows
alone: the frontier spans every concurrency of the space. The metrics, the mark
and the frontier are
[19_adoption.md, D111](../../atom/compass/design/19_adoption.md#d111-results-the-frontier-the-recommendation-the-runner-up).
No search point is graded, so every point reads `ungraded` or `coverage report`.
A P/D row also names its shape, its router's arguments and each side's share
beside its covered load, and a row on a side pair's laws each side's verdict and
its figures past 5% ([xPyD](#xpyd-x-prefill-and-y-decode-instances)).
Under `seeds`, a row's metrics are its seeds' means, each shown before each
seed's value, such as `512.3 (s0 498.1, s1 526.5)`; the mark and the frontier
read the means, and a seed's coverage report or failed run is the row's, named
by its seed.

**The dashboard.** The same run writes `OUT/dashboard.html` and prints
`the dashboard in OUT/dashboard.html`: one static page of the search, opened
from the file in a browser with no server. It draws each point's throughput per
GPU against its interactivity, each axis switching between its two definitions,
then the table; each point's SLO mark is in its row and its hover text, and a
point whose run wrote `OUT/runs/<point>/report.html` opens it. What it shows is
[19_adoption.md, D115](../../atom/compass/design/19_adoption.md#d115-the-dashboard-and-the-per-run-report).
To draw another source's curves on it, such as InferenceX's for the same model,
write them into a file and name it:

```bash
compass advice SPACE OUT --reference REFERENCE
```

REFERENCE is one JSON object, its fields as `dashboard.reference` in
`compass/tools/advice/dashboard.py` reads them: `source`, which labels the
curves on the page, and `curves`, each name to its points. A file of any other
shape is refused by name, and nothing is written. The page drawn without
`--reference` has no such curves, an SLO-only rerun's included.

**Another SLO.** Change only `slo` in the space file and run `compass advice
SPACE OUT` again. It prints `SPACE differs from the search in OUT only in its
SLO: its results again, nothing checked or simulated`, and the results follow in
seconds. A change to any other field checks again and simulates every point that
has not finished at the head. On a space holding a `pd` candidate it prints
`..., nothing checked, each pd point's rounds planned again`, and simulates
only the points the rounds planned again add
([A sized search](#a-sized-search-pd)).

## xPyD: x prefill and y decode instances

An xPyD deployment runs x prefill and y decode instances behind one router, each
side priced by its own laws
([19_adoption.md, D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)).
[spaces/deepseek-v4.1-cell-x-mi355x-pit2.json](spaces/deepseek-v4.1-cell-x-mi355x-pit2.json)
searches cell X's side pair as 4P4D, 5P4D and 4P3D at 512 clients;
[PD_CONFIG_SEARCH.md](PD_CONFIG_SEARCH.md) walks a P/D search from a recipe to
its results, its calibration included.

- **The shapes.** A block's `deployment` takes `<x>p<y>d`, x and y positive
  integers with no leading zero; `1p1d` is one instance a side. List the shapes
  the user asks for as the values of one dimension, each value
  `{"deployment": "<x>p<y>d"}`, and write the sides once, in `common`: every
  instance of a side takes the side's block, its arguments and its variables,
  and no block sets one instance apart. The search covers the shapes listed, no
  range of x or y. `OUT/candidates.json` gives each point's instances a side as
  its `counts`.
- **No `per_concurrency`.** A shape with more than one instance of a side takes
  none, on any side, and is refused by name: each instance would take the
  factor times the whole concurrency, not its share. Write the value the recipe
  gives each instance in `args`.
- **One calibration for every shape.** A law is keyed by its side's engine
  config, which x and y leave alone, so every shape over one side pair takes
  the same verdicts. A P/D side pair is calibrated as the
  [Ruling on #4483](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129)
  has it, by IRSW4: `compass advice` prints its one `pair/calibrate.sh`
  command ([step 3](#3-calibrate-what-is-missing)), and
  [PD_CONFIG_SEARCH.md](PD_CONFIG_SEARCH.md#3-calibrate-each-side-pair-by-irsw4)
  takes a pair wider than one node by hand.
- **The KV link.** Mooncake moves a point's KV through the NICs, never the
  GPUs' links, so an xPyD space names in `machine.network` the link its KV
  moves over; cell X's names the link its 1P1D record's own writes were fitted
  to. Without one, every transfer is priced on the intra-node link.
- **The router** starts with `compass advice`'s own flags
  (`compass/engines/atom/advice/check.py::ROUTER`), then the candidate's
  `router`; without one, atomesh's default policy, `cache_aware`, chooses among
  the instances, the recipe's router command left out (What a space file leaves
  out). Above one instance a side, or with `--dp-aware`, `deploy.sh` runs the router as LP `router`, from the binary `ATOMESH` names,
  and refuses one built from an uncommitted tree or from router source other
  than the searched tree's `atom/mesh`, as the containers'
  `/usr/local/bin/atomesh` is. Build it in the clone with the image's
  lockfile (`Cargo.lock` is ignored, so the clone stays clean), and export it
  in the shell that runs the search:

  ```bash
  cp /app/ATOM/atom/mesh/Cargo.lock $T/atom/mesh/
  (cd $T/atom/mesh && cargo build --release --bin atomesh)
  export ATOMESH=$T/atom/mesh/target/release/atomesh
  ```

- **The Store.** A candidate naming a `mooncake_store` entry starts one Store a
  point, from prefill instance 0's frontend, and every prefill instance shares
  it. The entry, its capacity included, is the candidate's at every shape.
- **The ranks.** The check prints the ranks of each point of a searchable
  candidate, TP times DP over every instance: 24, 26 and 20 for cell X's 4p4d,
  5p4d and 4p3d. The simulation runs as many points at once as the host's CPUs
  hold the widest point's ranks, one CPU a rank. Nothing estimates a point's
  wall time before it runs.
- **The results.** A row's `shape`; its `router arguments`, the words its
  router ran with; its `share per instance, beside its covered load`: per side,
  the concurrency over the side's instances, C/x and C/y, beside the `covered`
  load the side pair entry naming its laws states, `pairs/<calibration>.json`
  in their store
  ([pair/README.md](pair/README.md#the-params-and-pairjson-from-a-config)): the
  most requests a point of the pair's records held in flight, or `covered
  unknown` where no entry names its laws or the entry states none. And its
  `verdict on a side pair's laws, figures past 5%`: on a pair's laws, each
  side's verdict and each held-out figure past 5% the reuse check reported
  rather than refused, as it words them; `-` on any other laws. A share past
  its covered load is reported, never refused: ATOM's scheduler runs at most
  `--max-num-seqs` a rank, and the rest wait in its queue. Throughput per GPU
  counts every instance's GPUs.

xPyD leaves out:

- a point under early handoff, which ATOM runs unless `ATOM_PD_EARLY_HANDOFF`
  is 0, the prefill's `enable_chunked_transfer` is on, or the decode TP is no
  multiple of the prefill TP, until its simulation is on the integration branch
  ([#4426](https://github.com/jgong5/ATOM/issues/4426),
  [#4430](https://github.com/jgong5/ATOM/issues/4430)): a deployment that runs
  it waits for that support;
- a setting for one instance apart from the rest of its side;
- a Store whose capacity scales with the concurrency, which 1P1D lacks too.

## A sized search: `pd`

On an AgentX workload a space may list a P/D deployment's shapes and leave its
counts to `compass advice`, which sizes it near an estimate and simulates the
deployments around it
([19_adoption.md, D139](../../atom/compass/design/19_adoption.md#d139-a-pd-deployment-sized-by-compass-the-estimate-n-and-the-search-near-it)).

- **The shape.** A block's `deployment` takes `pd`: write the `prefill` and
  `decode` blocks as for an xPyD shape, and no counts. Each `pd` candidate is
  one shape pair, so two prefill shapes are two values of a dimension.
  Refused by name: a `workload.select` other than `agentx`, `per_concurrency`
  on either side, a `topology`, and a side pair whose `pair.json` run switches
  price a placement (`COMPASS_NIC_MODEL`, `COMPASS_STORE_OWNER_MODEL`). `slo`
  may be left out, reading TTFT p90 at most 5 s.
- **Its start.** Before the check, `compass advice` replays the space's traces
  at each `pd` point's concurrency and writes the candidate's probe file,
  `OUT/probes/<candidate>.json`, which `OUT/candidates.json` names as its
  `size_probe`. The check judges the point one instance a side and starts it
  once, 1P1D, under that file; its state in `OUT/states.json` names the
  start's directory, where each rank leaves its pool record and its side's
  step prices. A side the step roofline cannot price refuses the candidate
  before any start, as `prefill side <its arguments>: no step price: <the line
  compass run --check prints>`; an input the start, the recipe or the network
  cannot give refuses it naming the side, its arguments and the input.
- **The rounds.** The estimate judges each deployment's checks from the
  start's records, the replay and the recipe, finds N*, the smallest GPU count
  with a stable deployment, and plans the first round near it; each later
  round brackets the smallest simulated deployment meeting the SLO and steps
  up once, at most 8 points a `pd` point. Each deployment a round plans runs as
  the P/D point `<candidate>-<x>p<y>d-c<n>`, simulated as a listed shape's into
  `OUT/runs/<point>/`, its row in the result table naming its shape. A point
  with no stable deployment of at most C instances a side is refused naming
  the check that binds there.
- **`OUT/sizing.json`**, by `pd` point: each input's value and source; each
  judged deployment's GPUs, each check's ratio, the one that binds and whether
  it is stable; N*; each round's deployments and why. It holds no metric. The
  printed lines add each simulated point, in the order the rounds ran it, with
  its row's metrics and SLO mark, then the smallest meeting the SLO, whether
  it is bracketed and at the top edge, or that none meets it. Nothing is
  recommended: choose among the rows.
- **Another SLO.** A rerun changing only `slo` plans the rounds again from the
  outcomes OUT holds and simulates only the points they add; nothing is
  checked again.

## A budget search: `budget`

On an AgentX workload a space may state a budget of GPUs and nodes, and no
shapes or counts: `compass advice` generates each side's layouts, judges
them, pairs them and searches each concurrency within the budget, skipping
a GPU level, a deployment or a layout's calibration only where a bound
proves it cannot beat the best point found
([19_adoption.md, D140](../../atom/compass/design/19_adoption.md#d140-a-pd-deployments-layouts-and-counts-chosen-within-a-gpu-and-node-budget),
[D140.1](../../atom/compass/design/19_adoption.md#d1401-the-budget-search-pruned-only-by-bounds-on-either-backend),
[D140.2](../../atom/compass/design/19_adoption.md#d1402-a-mooncake-store-entry-per-prefill-world)).
`scripts/compass/spaces/*-budget-*.json` are DeepSeek-V4.1-Flash's and
MiniMax-M3.1-Flash's; another budget is the same file with `budget` changed.

- **The space.** `budget` is `{"gpus": G, "nodes": N}` in place of
  `dimensions`; `common` holds the recipe's blocks for each side, as any
  space's, and `layouts` what the recipe sets by layout. Refused by name:
  `dimensions`, `exclude`, a block's `deployment`, `topology` or
  `per_concurrency`, a `workload.select` other than `agentx`, and more GPUs
  than the nodes of the machine's device hold. `slo` may be left out.
- **A Store entry a prefill world or layout.** `common.mooncake_store` takes
  one path, or an object from a prefill world or a prefill layout's name to
  an entry's absolute path, such as `{"1": ..., "2": ..., "4": ...,
  "TP4": ...}`. A prefill layout's world is 1 under attention DP, else its
  TP, times its PP. Each pair takes its prefill layout's entry, else its
  world's, which `OUT/candidates.json` names; with neither it has none, so
  its start is refused as the Store's [trap](#traps) says. A layout whose
  ranks plan other chunks than its world's entry states takes an entry of
  its own: the layouts planning one chunk form share one. Refused by name:
  an empty object, a key neither a world from 1 nor a prefill layout's name
  `--layouts` lists, a relative path, an entry whose `world` is not its
  key's, and the object anywhere but a budget space's `common`.
- **The layouts.** Each side's widths in ATOM's words: TP 1, 2, 4 or 8,
  attention TP or DP, MoE TP or EP, PP 1 to 8, on the prefill side PCP
  1, 2, 4 or 8, DCP over TP's divisors, and `ATOM_M3_INDEXER_CP=1`, an
  instance within one node and the budget less one. Each PP width takes
  ATOM's default layer split, which is uneven where it does not divide the
  layers, unless a rule sets another, such as `{"when": {"side": "prefill",
  "pp": 3}, "env": {"VLLM_PP_LAYER_PARTITION": "20,21,19"}}` for 60 layers.
  Set one where the bottleneck report shows one stage much busier than the
  others. ATOM runs a decode side of one stage only, so a longer one reads
  `refused`. A layout is named
  `TP<t>`, `DP<t>`, `TEP<t>` or `DEP<t>`, then `.PP<p>`, `.PCP<k>`, `.DCP<d>`
  and `.ICP`; a pair `<prefill>-<decode>`, then `-mtp` where the recipe
  states speculative words.
- **`layouts` rules.** Each rule is a `when`, naming the `side` and any of
  `tp`, `pp`, `pcp`, `dcp`, `dp_attention`, `ep`, `indexer_cp` and `mtp`,
  with the `args` and `env` it sets over that side's `common` block for each
  layout it matches. A rule under `"mtp": true` holds the speculative words,
  and each layout is then generated once, with them; with no such rule, once
  without them. Two rules setting
  one word apart for a layout are refused, naming both; so is a block or rule
  setting a width's flag or variable, `--data-parallel-size`,
  `--sequence-parallel-size` or a `-local` or rank flag.
- **`--layouts`.** `compass advice SPACE OUT --layouts` judges each layout
  once and starts and simulates nothing. `OUT/layouts.json` holds each side's
  layouts, their words and state: searchable; lacking readings, with the
  `compass measure memory` command; under step linear laws, lacking a law,
  with the fits its side takes; refused, with ATOM's or the step roofline's
  line; or the same as another, which ATOM resolves alike. A space with no
  `budget` refuses `--layouts`.
- **The pairs.** Without `--layouts`, each pair of layouts searchable or
  lacking a law whose 1P1D fits the budget is a `pd` candidate, its state
  added to `OUT/layouts.json` and printed as `pair <pair>: <state>`. A pair
  of searchable layouts is checked and started once, as above; one with a
  side lacking a law is `missing a law`, with its side pair's
  `pair/calibrate.sh` command ([step 3](#3-calibrate-what-is-missing)), and
  starts nothing.
- **The bounds.** Per concurrency one cell judges every deployment of every
  started pair that the budget's nodes place, and prints `the margins in
  force:`, each `<name> <value>: worst <worst>, <where>; <source>; client
  aiperf <version>` (the roofline's `no client`). Only a
  deployment within the stability margin s, its binding check's ratio at most
  1 + s, is walked or bounded; one past it reads `past 1 + s, <1 + s>:
  <check> <ratio>`. B\* is the most throughput per GPU among the simulated
  points meeting the SLO with no refusal, printed as `B*: <point>'s
  throughput per GPU, <value> tok/s/GPU`. The closed-loop bound, C x (ISL +
  OSL) / (Z x G), C the cell's concurrency and Z, ISL and OSL the replay's
  lanes at C, times 1 plus its margin, skips a GPU level G once it is at
  most B\*: `level <G>'s deployments not
  simulated skipped: C <C>, Z <Z> s, ISL <ISL>, OSL <OSL>, G <G>, margin
  <m>: ...`. A deployment's bound is the lesser of that and its estimated
  throughput per GPU times 1 plus the estimate's margin; one skipped by the
  estimate's bound reads `its bound <b> at most B*, <point>'s: closed-loop
  <b1>, estimate <b3>`. Below c = 64 (`bounds.BOUNDED_FROM`) neither bound
  skips anything: after its margins the cell prints `below c = 64, ...,
  neither the closed-loop nor the estimate's bound skips anything`. Nor do
  they where a simulated point ran another client than the margins'
  (*Margins*, below): `no bound under aiperf <version>, the margins'
  <version>: neither ...`, or `no bound with <point> stating no aiperf
  version, ...`.
- **The walk.** Rounds of up to three open deployments, each within 1 + s,
  not simulated, its bound above B\* or with no B\* yet, until none is open.
  Round 1 takes the three with the highest estimated throughput per GPU,
  each why reading `level <G>, the estimate's three`. Each later round takes
  one level's: first those holding a side no deployment taken holds, one
  taken earlier in the round counting, each why ending `tries <side>, ...`,
  then the rest, each in the estimate's order. A side is a role, its layout
  and its instance count, such as `P TP1.PP4 x1` or `D DEP4 x1`. While no
  simulated point meets the SLO the level climbs: of the n open levels
  above the greatest taken, the one at place ceil(n / r) from the lowest, r
  the rounds the ceiling leaves, so the largest level is tried within the
  ceiling (`the climb: <n> open levels above level <G>, <r> rounds left`;
  with none above, the largest open level). Once one meets, rounds go down
  from the least level holding a meeting point, to the greatest open level
  below it (`the descent below level <G>, the least meeting`); with none,
  the open deployments in the estimate's order. A simulated point past a
  bound of its own prints `<point> passed its <bound> bound: ...`, and each
  skip resting on that bound reads `, unproven`. With no deployment within
  1 + s, the first round takes three of the deployments no other beats, and
  later ones B\*'s one-smaller deployments.
- **The ceiling.** A cell simulates at most 12 points. Stopped there with a
  deployment still open, it prints `the walk stopped at the 12-point
  ceiling: each open deployment is not proven`, each such one reading `open
  at the 12-point ceiling, not proven: its bound <b>`, or where no bound
  holds `no bound below c = 64; estimated <e> a GPU` (or `no bound under
  aiperf <version>, ...`). Then it lists each open deployment with its
  bound, highest first (where no bound holds, its estimate),
  and each level's line, `level <G>: <n> simulated, <m> met, <k> open,
  bounds <low> to <high>`. Where no simulated point meets the SLO, one left
  open there may still meet it: the walk tried each level's untried sides
  first, not every deployment.
- **No GPU limit.** `gpus` and `nodes` are required, so a search with no limit
  takes a budget of whole nodes and widens it until no larger one can win. The
  closed-loop bound falls as G grows, so once the step linear cell's largest
  level reads `skipped` with no `, unproven` after it, no larger G can beat B\*.
  A skip ending `, unproven` proves nothing, nor does the step roofline cell's,
  whose B\* is not the laws'. Until such a skip, double both and search the wider
  space into a new OUT, after its own step roofline search into a new ROOF_OUT,
  as another budget is another space. Below c = 64, or under another client than
  the margins' (*The bounds*, above), no level is ever skipped, so widening never
  ends: the user names the largest budget, and its best found is not proven.
  Nor is it where the walk stops at its ceiling with a deployment open.
- **What it writes.** `OUT/sizing.json` holds each cell by concurrency, no
  metric: each pair's inputs and judged rows, the levels, each round's
  points and why, each simulated deployment's layouts, counts, GPUs of the
  budget, placement and checks, each other with why it was not simulated,
  and each skip's bound. The lines join each simulated point with its row's
  metrics and SLO mark. The cell's last line names, among the simulated
  points meeting the SLO with no refusal, the one with the most throughput
  per GPU, each tied one too, with its layouts, counts, GPUs of the budget,
  throughput per GPU and TTFT p90; where none meets the SLO, it names the
  lowest TTFT p90. The result table recommends none.
- **Bounded calibration, `--roofline ROOF_OUT`.** Under step linear laws,
  search the same space with `"backend": "step_roofline"` into ROOF_OUT at
  the same head first, then run `compass advice SPACE OUT --roofline
  ROOF_OUT`. Each pair lacking a law is sized from ROOF_OUT's start of it,
  each step price lowered by the roofline's margin, and bounded, never
  walked. The cell then prints `each layout lacking a law, at step roofline
  prices lowered by its margin:`, each layout `open` first, highest bound
  first, each with its pair's command to calibrate on the user's yes (step
  3); then `no bound`, with why ROOF_OUT holds no start of a pair; `bounded
  out`, at most B\*; and `past 1 + s`, with its least binding ratio. Where
  no bound holds a layout within 1 + s reads `open, no bound below c = 64,
  at <point>` (or `no bound under aiperf <version>, ...`). A
  layout lacking a law that pairs with nothing within the budget gets no
  line. Refused by name: with `--layouts`, on a space with no budget or on
  the step roofline, and where ROOF_OUT's search is not on the step
  roofline, its expansion differs from SPACE's but in `backend`, or its
  `layouts.json` states another head.
- **Margins.** `bounds.MARGINS` in `compass/tools/advice/bounds.py` holds
  each, its worst case, its source and its client, the aiperf version its
  points' exports state (`aiperf_version` in each run's
  `artifacts/profile_export_aiperf.json`), none for the roofline's, which
  compares step prices alone. The closed-loop and the estimate's margins
  hold only for their client's points: a cell holding a simulated point of
  another version, or one whose export states none, skips nothing by either
  bound, as below c = 64, until margins measured on that client
  (`python -m compass.tools.advice.margins`) replace them. The stability
  margin holds under any client. A space's `margins`, from
  `closed-loop`, `estimate`, `stability` or `roofline` to a number, widens
  that one, its source then naming the space; another name, a value
  narrower than the code's, a roofline margin of 1 or more, or `margins`
  outside a budget space is refused by name.
- **Another SLO or margins.** A rerun changing only `slo` or `margins` prints
  `<SPACE> differs from the search in <OUT> only in its SLO or its margins:
  its results again, nothing checked, each cell's rounds planned again`, and
  simulates only what the rounds add. It keeps `OUT/layouts.json` too, so
  after a calibration rerun SPACE unchanged before widening a margin.
- **The case.** [#5247](https://github.com/jgong5/ATOM/issues/5247)'s
  MiniMax-M3.1-Flash search runs in
  [scenario 27](../../atom/compass/design/19_adoption.md#27-the-case-end-to-end)'s
  order, as the owner's
  [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)
  sets it. Attention-DP prefills of two or more ranks hang there without
  `--dp-aware`, pending [#5306](https://github.com/jgong5/ATOM/issues/5306).

## With an agent

An agent loads the [compass skill](../../.claude/skills/compass/SKILL.md), which sends a
search to the [compass-advice skill](../../.claude/skills/compass-advice/SKILL.md). That one
takes it through these steps in order, and keeps these rules. Before the first,
it aligns the code and the recipe with the user's, as the compass skill's
[Step 1](../../.claude/skills/compass/SKILL.md#step-1-align-with-what-the-user-runs)
says. Under step linear laws the base, the user's own configuration, goes through
the steps alone and is held to its real run before any other point is simulated. No step compares
candidates by real runs: GPUs take calibrations, readings and the base's real run,
and, after the report, a real run of its pick.

1. Ask which search the user wants, unless their words settle it: listed
   configurations (`dimensions`), the best within a GPU count, or the best with
   no limit (both a `budget`). Then fill the space file from what the user asks
   for and the recipes or real-run arguments they name (step 1). Each value it
   cannot take from them is a question to the user, but for the layouts and
   counts a budget search generates.
2. Run `compass advice SPACE OUT` and report each candidate's state as printed.
3. For each command step 3 runs, show the user the command and its GPU time:
   the cards it names, times its expected time as printed, `unknown` while it
   prints so. Start none without the user's yes.
4. On a yes, start it in the background (step 3) and do not wait for it. Run
   `compass advice SPACE OUT` again later, or in a new session, with the same
   SPACE and OUT.
5. Report the result table as printed, each point with its SLO mark, with no
   judgement of its own. Of listed configurations it picks none: the user
   chooses. Of a budget search it recommends the cell's last line under step
   linear laws, the best found, and says which layouts stayed open; where none
   meets the SLO, that line names the lowest TTFT p90, which is no
   recommendation. A step roofline result is an ideal-case reference, never the
   recommendation.
6. After a budget search, ask what limits its best point
   (`python -m compass.tools.report.bottleneck OUT/runs/<point>`) and simulate, as
   listed configurations, the neighbours it does not rule out, a pipeline width
   that lacked its memory readings among them (the skill's *Candidates from the bottleneck*).
   One that does better under step linear laws, meeting the SLO with no
   refusal, is the recommendation instead, named as listed. No real run is part
   of this.

## Traps

| Symptom | Cause | Fix |
|---|---|---|
| `the reuse check refuses: the tree atom resolves under, ..., is not a git repository's root` | a snapshot tree, or git refusing a clone it does not own | a clone, with `safe.directory` set in the container (Before the first search) |
| `... has 0 commits at a remote-tracking ref of feature/atomcompass_new` | the clone has not fetched the branch | `git fetch origin` on the host |
| every candidate `refused`, requirement 1, both digests named | the clone is checked out off the head | check it out at the head again |
| `the frozen commit <c> is not one of origin/feature/atomcompass_new's` | the commit is not on the branch, or the fetch is older than it | `git fetch origin`; freeze a commit of the branch |
| every point `not run`: `HARNESS_PYTHON is unset` | the simulated client's Python is not set | `export HARNESS_PYTHON=$SIM_PY` (Before the first search) |
| `before it runs, set AIPERF_PYTHON` under a printed command | the shell that ran the search did not set it | set it in the shell that starts the calibration |
| a candidate `refused` with `ATOM's parser: unrecognized arguments: ...` | a flag ATOM does not have, such as a misspelt one | correct the space file |
| a candidate `refused` with `--server-port ... is among ATOM's arguments; the driver owns it` | an argument `compass run` assigns, `--host` or a port | leave it out, as What a space file leaves out says |
| a candidate `refused` with `this deployment offloads KV through lmcache_offload and the run file has no lmcache_offload entry`, or `offloads no KV ... has an lmcache_offload entry` | its instances offload through ATOM's LMCache tier and no block of it names the entry, or a block names one and no instance offloads | the entry's path in its block's `lmcache_offload`, or none (step 1) |
| a candidate `refused` with `this deployment offloads KV to a Mooncake Store and the run file has no mooncake_store entry` | its prefill offloads to a Mooncake Store and no block of it names the entry | the entry's path in its block's `mooncake_store` (step 1) |
| an xPyD candidate `refused` with `deploy: router binary ...`, or `deploy: ... No such file or directory: 'atomesh'` | `ATOMESH` names a router built from other router source than the clone's, or is unset with no `atomesh` on `PATH` | build it in the clone and export it ([xPyD](#xpyd-x-prefill-and-y-decode-instances)) |
| a calibrated candidate still `missing a law` | its calibration failed, or it published into a store holding no platform readings, at another stack than the committed copy's or on a machine with none | its `calibration:` line; resume it, or take its store's `measure device` and `fit device` (step 3), the store `made by: no calibrate.sh command` names when it ended |
