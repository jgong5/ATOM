<!-- SPDX-License-Identifier: MIT -->
# DeepSeek-V4.1 Cell B / Cell C IRSW4: the calibration's fit tools

These are the tools that fitted the calibrated parts of DeepSeek-V4.1's Cell B / Cell C arm IRSW4
(wuhuikx/LLM-Booster#752; the method is written up in LLM-Booster#799, the arm in jgong5/ATOM#4479). Every fit reads
CAL real records only; Cell C records are validation data and never a fit input. Each tool is listed with the exact
command that made the shipped artifact, its inputs and its outputs.

| Artifact (shipped) | Switch | Made by |
|---|---|---|
| Law set `v2gA_h0bsq_r3kpsC` (not in the tree: a store dir + `.laws` token list) | the run's law file | the four fits `fit.sh` builds from `dsv41.json`; the P host refit + `graft_law.py` (r3k → r3kps), the P step refit + `graft_law.py` (r3kps → r3kpsC) |
| `compass/engines/atom/admit_params/dsv41_cal2.json` | `COMPASS_HTTP_ADMIT=dsv41_cal2` | `fit_admit.py`, `fit_loop.py`, `mk_admit_params.py` |
| `compass_harness/compass_harness/aiperf_start_params/dsv41_cal2.json` | `COMPASS_HARNESS_AIPERF_START=dsv41_cal2` | `aps_fit.py`, `mk_aps_params.py` |
| `P_WAKE_PARAMS["dsv41_cal1"]` in `compass/engines/atom/run/__init__.py` | `COMPASS_P_WAKE=dsv41_cal1` | `pwfit.py` |
| the law set re-keyed for a head that keys laws with `fit_src` (main since #4291) and reads its DP wake from them (#4437) | — | `rekey.py` |
| checking a reproduction against the shipped artifact | — | `repro_compare.py` |

The inputs are the CAL records' derived files (step records' `intake.stamps`, aiperf exports, intake and wake dumps)
and the records themselves for the law fits. They are not in the tree: the data package that holds them, with every
file's sha256 and a step-by-step recipe, is described in LLM-Booster#799 (`compass_dsv41_irsw4_calib/`: `inputs/`,
`laws/`, `params/`, `tools/`, `MANIFEST.sha256`). Below, `$PKG` is that package, `$T` the tree a fit runs on.

## Environment

- A CPU container of the image the fits ran in, `rocm/atom-dev:nightly_202611151511`, with `$T` on `PYTHONPATH` for the
  law fits (`compass fit host` / `compass fit steps`); no GPU. Python 3.12 (the image's). The other tools are stdlib only.
- `fit_loop.py` and `aps_fit.py` reproduce the shipped bytes under Python 3.10 (g08's host python, 3.10.12, where they
  first ran). Under 3.12 the compensated float `sum()` moves their last bits (about 1e-13 relative): equal values, other
  bytes. `fit_admit.py` and `pwfit.py` give the same bytes under both.
- `PYTHONDONTWRITEBYTECODE=1`, run from `/` (the law fits `cd /` themselves).
- The law fits read the records at whatever path they are given and write that path into the entries' provenance;
  `repro_compare.py --map` reads a copy's path as the original's.

## Recording a side pair: `calibrate.sh` and `record.sh`

```bash
MODEL=<checkpoint> TRACES=<agentx traces.jsonl> HARNESS_PYTHON=<the client's Python> PREFILL_GPU=<cards> \
  DECODE_GPU=<cards> PREFILL_ARGS=<ATOM args> DECODE_ARGS=<ATOM args> PREFILL_ENV=<NAME=VALUE ...> \
  DECODE_ENV=<NAME=VALUE ...> ROUTER_ARGS=<router args> STORE=<store> STORE_ENTRY=<the Store's run-file entry> \
  STORE_RESET=<command> RAILS=<count> setsid nohup scripts/compass/pair/calibrate.sh OUT CONFIG &
```

`calibrate.sh OUT CONFIG` calibrates a side pair in one command, on one node holding both sides' cards, each step one
line of `OUT/status` as it starts, ends or fails:

| Step | What it runs | Writes |
|---|---|---|
| `memory_prefill`, `memory_decode` | `compass measure memory` of each side, on its cards, under its variables and Mooncake's connector | `OUT/memory_<side>/`, the readings into `STORE` |
| `design` | `design.py OUT/design CONFIG --prefill PREFILL_ARGS --decode DECODE_ARGS`, where a record sends a designed segment | `OUT/design/` |
| `record_<r>` | `record.sh OUT CONFIG <r>`, for each record a fit or a params fit reads, in `records`' order | `OUT/<r>/` |
| `fit` | `fit.sh OUT CONFIG` | `OUT/fit/`, the four laws into `STORE` (default `OUT/store`) |
| `derive` | `derive_start.py` and `derive_admit.py` on each input `params` names (sections 7 and 8), where the config has `params` | `OUT/derived/` |
| `params` | the params fits, `fit_loop.py` on the prefill host laws `fit.sh` published, `pwfit.py` on `STORE_ENTRY`, where the config has `params` | `OUT/params/` |
| `pair` | `write_pair.py`, the four tokens from `fit.sh`'s `DONE` files | `STORE/pairs/<OUT's name>.json` |

A rerun skips each step whose last line in `OUT/status` is its end and takes each other again, its directory removed
first, `fit.sh` keeping the fits it finished. It refuses inputs other than the first run's (`OUT/inputs`) and a second
`calibrate.sh` into an `OUT` one still runs in. Only the records take the GPUs: once status ends the last record, the
run may be stopped and rerun, with the same inputs, on a CPU node that sees `OUT`, `STORE`, `MODEL` and this tree at
their paths.

`record.sh OUT CONFIG RECORD` takes one record into `OUT/RECORD/`: the Store mounted at the first point's capacity;
`deploy.sh record --kv-over-network` of the pair into `real/` (with `STORE` set, the servers' JIT cache library from
it; a record the config's `records.traced` names, its prefill side under `compass record --trace`, given serve's
`TRACE_STOP_S` more to stop); a warm client run no fit reads, the agentx workload at concurrency 8, until the prefill side's logs hold `RAILS`
`PD_RAIL_READY` lines, then drained; each point one `client.sh` run into `<point>/`; and the record's check. A point
`c<C>:<S>` is the agentx workload at concurrency C for S graded seconds, its `warmup` requests a lane; or, with
`traces` A-B in place of a warmup, `client.sh`'s base mode over `TRACES`' traces A to B at concurrency C for S seconds,
each trajectory starting between `start`'s two ratios of it where the point states them. Any other is the designed
segment `OUT/design/plan.json`'s `segments` names, every trace sent once at the plan's concurrency, each
from its first turn, with the chat template. Each sends with `--random-seed`, its `seed`, after `CLIENT_ARGS`. Before
a point the Store is emptied, or shrunk, at its capacity, unless the point keeps the Store; after it the deployment is
drained, every instance's running and waiting requests at 0, and its JIT gate, `jit_<point>.txt`, lists each compile
the servers' JIT roots took during it. The check, `check.txt`, holds each instance to this tree's source, clean, and
ATOM digest, its engine key to the one its side's arguments resolve on CPU under its variables, each decode rank's
mean acceptance length to within 0.05 of a forced one, and each point to no request without a response id.

| Variable | What `record.sh` reads |
|---|---|
| `MODEL`, `TRACES`, `HARNESS_PYTHON` | the checkpoint, the agentx traces and the client's Python, as `client.sh` takes them |
| `PREFILL_GPU`, `DECODE_GPU`, `PREFILL_ARGS`, `DECODE_ARGS`, `ROUTER_ARGS` | each side's cards and ATOM arguments after `--model`, and the router's, as `deploy.sh` takes them; `PREFILL_ENV`, `DECODE_ENV`, `KV_EXTRA`, `PREFILL_KV_EXTRA`, `DECODE_KV_EXTRA` and `WAIT_S` reach it as set |
| `STORE_RESET` | a command that, given a capacity in bytes, leaves the node's Store empty at it, mounting it when down |
| `RAILS` | the `PD_RAIL_READY` lines the prefill side logs once each of its ranks has every decode rail ready |
| `CLIENT_ARGS`, `STORE` | aiperf arguments every client run takes; the store of the servers' JIT cache library |

The node's own setup, its NICs, NUMA placement, page cache and Store service, stays the user's: `STORE_RESET` and
`RAILS` state it. `record.sh OUT dsv41.json check` takes the reproduction's record alone.

`compass advice` prints this command for a P/D candidate lacking a law ([ADVICE.md, step 3](../ADVICE.md#3-calibrate-what-is-missing)), CONFIG
its space's `calibration_config`: a config's name here, as `dsv41`, or an absolute path. A config's `architecture` is
the model's, one its `config.json` `architectures` names, and a space serving another model gets why no command serves.

## Both sides' laws from a config: `fit.sh`

```bash
MODEL=<the checkpoint> STORE=<the store> scripts/compass/pair/fit.sh OUT scripts/compass/pair/dsv41.json [TREE]
```

`fit.sh` fits a side pair's four laws, each side's step linear law and host law, into the store from the pair's
records, by the `compass fit` commands it builds from the config's `fits`. From `dsv41.json` it builds, word for word,
the four that fitted `v2gA_h0bsq_r3kpsC`'s entries: the prefill side's, run by `fit_host.sh` and `fit_steps.sh` (section
1), and the decode side's, by `fit_v2g.sh`'s jobs `hD_h0` and `sD_A` (`tests/compass/test_pair_fit.py`).

- **OUT** holds the records: `OUT/<record>/real/`, the `deploy.sh record` directory with its `prefill/` and `decode/`;
  `OUT/<record>/<point>/artifacts/client_run.json`, each point's client run; `OUT/<record>/jit_<point>.txt`, each
  point's JIT gate. A point whose gate names a file is left out of every fit.
- **TREE** runs `compass fit`, by default the tree `fit.sh` is in. A TREE whose ATOM digest (`digest.py`) is not the one
  the records ran at, each record's `run.json` `host_key.atom`, is refused.
- **`MODEL`** is the checkpoint the records served (required); **`STORE`** the store the laws are published into
  (default `OUT/store`).
- Each fit runs under its `env` and `COMPASS_ACCEPT_JIT_BUILDS=1`, every other `COMPASS_` variable unset, into
  `OUT/fit/<side>/<kind>/`: `argv.txt` and `env.txt`, what it ran; `log`; `DONE`, `rc=<rc> <s> s token=<token>`; `out/`.
- A traced record, one the config's `records.traced` names, is read by the prefill step fit alone: its prefill
  steps carry their trace's busy time, the only labels a pipeline stage's prefill takes (`step_labels`), and a host or
  decode fit naming it is refused.
- A rerun keeps each fit whose `DONE` holds `rc=0`, as the store refuses a second publish at one key, and takes the
  others again. Before any fit runs it refuses a kept fit that ran another command or environment, a missing record
  or client run, and a config key it does not read; it stops at the first fit that fails.

The config's `fits`, per side (`prefill`, `decode`) and kind (`host`, `steps`):

| Key | Kind | What `fit.sh` passes |
|---|---|---|
| `env` | both | the `COMPASS_` switches the fit runs under |
| `client_runs` | both | `{record: [point, ...]}`: its records, in order, as the fit's inputs, then `--client-run` for each point |
| `burst_runs` | host | `{record: [point, ...]}`: `--intake-burst-run` |
| `stated_hops` | host | `{name: seconds}`: `--stated-hop name=seconds` |
| `ladder_runs` | steps | `{record: {point: [rung, ...]}}`: `--ladder-run` |
| `contention_runs` | steps | `{record: [point, ...]}`: `--contention-run` |
| `flags` | steps | words after the runs; a step fit opens with `--backend step-linear --form history --model MODEL`, then `--cold-peer-rows` unless every record's `steps/dp0.engine.json` states one data-parallel rank, which `compass fit steps` refuses it at |

The config's `records` hold `points`: per record, its points in the order they are served, each with its `seed`, an
agentx point's `warmup` (requests a lane), `store`, the Store's capacity in units of concurrency of
`store_unit_bytes` each, `keep_store` where the point keeps the objects the point before it left, and a base-mode
point's `traces` and `start`; and `traced`, the records whose prefill side runs under `--trace`. `dsv41.json`'s
are IRSW4's records
([how they were designed and recorded](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7453753263)), and
`check`, the reproduction's own record, `hi`'s c307:900 alone.

## The designed segments: `design.py`

```bash
PYTHONPATH=$T python3 scripts/compass/pair/design.py OUT scripts/compass/pair/dsv41.json \
  --prefill <the prefill side's ATOM args> --decode <the decode side's ATOM args>
```

`design.py` writes the designed segments a pair's records serve, each a traces file `client.sh --traces` sends whole
at its plan's concurrency: `OUT/<segment>.jsonl`, `OUT/plan.json` and `OUT/pbadd.plan.json`. Each side's DP ranks,
`--max-num-seqs` and capture sizes, the prefill side's step budget and the decode side's acceptance length come from
its ATOM arguments as ATOM's parser reads them; the rest from the config's `design`, whose keys the script's docstring
names, each segment with its own. It refuses a `design` key it does not read or lacks, and a pair its design cannot
pace. From `dsv41.json` and cell X's two sides, as `compass advice` resolves them from
`scripts/compass/spaces/deepseek-v4.1-cell-x-mi355x-pit2.json`, with OUT `traces_v5`, it writes IRSW4's nine segments
and two plans byte for byte (`tests/compass/test_pair_design.py`).

## The params and `pair.json` from a config

```bash
D=scripts/compass/pair
python3 $D/fit_admit.py OUT CONFIG; python3 $D/fit_loop.py OUT CONFIG HOST_LAWS; python3 $D/mk_admit_params.py OUT
python3 $D/aps_fit.py OUT CONFIG [--jobs J]; python3 $D/mk_aps_params.py OUT
python3 $D/pwfit.py OUT STORE_ENTRY
PYTHONPATH=$T python3 $D/write_pair.py OUT CONFIG STORE PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST
```

A side pair's params, those of `COMPASS_HTTP_ADMIT`, `COMPASS_HARNESS_AIPERF_START` and `COMPASS_P_WAKE`, are fitted
on inputs derived from its records (sections 7 and 8), each where the fits read it: a point's
`OUT/derived/<record>/<point>/<name>.json.gz`, its `:` written `_` (`derive_common.py::derived`), and the wakes
`OUT/derived/wakes.json.gz`. The config's `params` name each fit's inputs by point:

| Key | What it names | Read by |
|---|---|---|
| `admit.runs` | `{record: [point, ...]}`: each point's intake segment `seg` (section 8's `seg` on its `cohort`), a burst named `<record>_<point up to its ':'>` | `fit_admit.py` |
| `admit.at_s` | the seconds after a point's first send its segment starts | the derivation |
| `loop.runs` | `{record: point}`: the record's prefill intake stamps and that point's `cohort` | `fit_loop.py` |
| `loop.window_s` | the window W | `fit_loop.py` |
| `aiperf_start.runs` | `{record: [point, ...]}`: each point's aiperf start export `aps` and conversation sizes `conv` (section 7) | `aps_fit.py` |
| `aiperf_start.flags` | the fit's flags | `aps_fit.py` |
| `p_wake.records` | the records the wakes are derived over (section 7's `wakes`) | the derivation |

- `fit_loop.py` holds F10's intake term at the one HOST_LAWS holds, the prefill side's host laws entry `fit.sh`
  published (`STORE/host_laws/<...>-<token>`); `pwfit.py` reads the Store's lookup law, `lookup_s` over keys of
  `chunk_tokens`, from STORE_ENTRY, the Mooncake Store run-file entry the records' Store is priced by.
- Each writes into `OUT/params/`: `head.json`, `loop.json` and `aps_fit.json`, then the params, `admit.json`,
  `aiperf_start.json` (named OUT's name, the calibration's) and `p_wake.json`. `COMPASS_P_WAKE` takes that file's path
  (`compass/engines/atom/run/__init__.py::p_wake`), as the other two take theirs; a name still reads `P_WAKE_PARAMS`.
- `write_pair.py` writes the pair's `pair.json` into STORE as `pairs/<OUT's name>.json`, which no kind of the store
  reads and `compass/engines/atom/drive/reuse.py` finds by its `tokens`, the four laws' tokens, each side's step law then its
  host laws, prefill first, each resolved in STORE as `ArtifactStore.key_from_token` resolves it; `run_switches`, the
  config's `run_switches`, each one `atom.compass.run.RUN_SWITCHES` names, and the three params switches naming
  `OUT/params/` by absolute path; `covered`, each side's covered load, the most requests a point the config's `fits`
  name held in flight, its client run export's `phases.profiling.concurrency`; `config`; and `records`. Its docstring
  lists what it refuses.

`dsv41.json`'s `params` name the inputs IRSW4's params were fitted on (sections 2 to 4), and its `run_switches` are
IRSW4's 2P2D set.

## MiniMax-M3.1-Flash's config: `m31.json`

`m31.json` calibrates a MiniMax-M3.1-Flash side pair as the `minimax-m31-pd` package's laws were calibrated
(`/share_nfs/xingjche/compass_store/minimax-m31-pd/SOURCE.md`: calibration A, P PP4 + D TP4, and B, P PP4 + D DEP4,
recorded 2026-11-25 under `/share_nfs/xingjche/m31pd/search/cal/`), with a second client record beside A's, as
`dsv41.json` has. Its first use is the case of jgong5/ATOM#5247, whose budget space names it as `calibration_config`
for each pair lacking a law (jgong5/ATOM#5285).

- `records`, each point `client.sh`'s base mode over traces 256 to 392, in this order:
  - `trace16` and `trace4`, traced, calibration A's trace points, concurrency 16 and 4 for 120 s at seed 20260707,
    each on a deployment of its own as A's were: on one, c4's lanes would resend c16's first prompts, which the prefix
    cache serves.
  - `trace16b`, traced, `trace16`'s point again at seed 20260708. A pipeline prefill's step law labels only traced
    records' steps, and the first traced record in a fresh container compiles the FlyDSL AOT builds the JIT library
    does not keep (jgong5/ATOM#5433), so its JIT gate leaves it out of every fit: `trace16b` keeps two labelled runs
    for the fit to hold each out.
  - `cal`, calibration A's client points, concurrency 1 to 256, doubling, 900 s each at seed 20260707, every
    trajectory from its first turn.
  - `hi`, the second client record, the case's concurrency 64 and the rung above, 900 s each at seed 20260708, every
    trajectory from its first turn. With two records, each law's fit holds each out, so each law states the
    cost-accuracy figures the reuse check requires (jgong5/ATOM#5247's
    [Ruling on the step-linear comparison](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7998927914)).
    Recorded after `cal`, its servers take the kernels `cal`'s points compiled from the JIT cache library, so the
    compiles whose JIT gate leaves one of `cal`'s points out do not leave `hi`'s out too.

  The traced records go first: `compass record --trace` refuses a prefill running data-parallel ranks, so such a
  pair's calibration stops before `cal`'s hours.
- The Store: `store_unit_bytes` is 1,717,986,918,400 B and each point's `store` 1, the Store of the case's recipe,
  four 400 GiB owners in one master (jgong5/ATOM#5530's
  [Ruling (c)](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7998662794)), the `capacity_bytes` of the
  Store entries the case's spaces name.
- `fits`: each side's step linear and host law on `cal`'s and `hi`'s points, and the prefill step law on the traced
  records' too, as the package's were fitted, under no `COMPASS_` switch.
- No `design`, `params` or switch in `run_switches`: no record sends a designed segment, and the package's laws were
  fitted and searched under none.

## 1. The law set `v2gA_h0bsq_r3kpsC`

Lineage: `v2gA_h0bsq_r3k` (Cell B, #4292) → `v2gA_h0bsq_r3kps` (P host law 78e61d86647c refitted with
`COMPASS_FIT_ADMIT_PARK=1 COMPASS_FIT_SAVE_POLL=1`) → `v2gA_h0bsq_r3kpsC` (P step law 1ef15307edea refitted with
`COMPASS_FIT_COPY_CONTENTION=load`, F2′: load 8.127 ms/GB). Each step is one fit and one graft; every other entry is
the parent's byte for byte. The trees' atom digest is 7d7bd41e… for all three fit trees (cd5fd9683, 07db70f49) and
for 7df2238af, so the keys and tokens do not move.

```bash
# fit_host.sh and fit_steps.sh, each one refit into its own copy of STORE, as the package keeps them
D=$PKG/tools/repo/scripts/compass/fit/dsv41_irsw4
# r3k -> r3kps: the P host law (tree cd5fd9683, the one r3kps was fitted on; MODE burst)
RUNS=$PKG/inputs/runs STORE=$PKG/inputs/store \
  $D/fit_host.sh $W/fits/parksave_on $T burst \
  'COMPASS_FIT_HOST_QUEUE=8:prefill.E,prefill.W_pre,prefill.E_out;16:prefill.W_inputs,prefill.W_launch,prefill.W_post;4:dummy.E' \
  COMPASS_FIT_HOST_EQUAL_RUNS=prefill.E,prefill.W_pre,prefill.E_out,prefill.W_launch,prefill.W_post \
  COMPASS_FIT_DUMMY_LOOP=1 COMPASS_FIT_ADMIT_PARK=1 COMPASS_FIT_SAVE_POLL=1
python3 scripts/compass/pair/graft_law.py $W/laws/v2gA_h0bsq_r3k $W/laws/v2gA_h0bsq_r3kps \
  $W/fits/parksave_on --kind host_laws --token 78e61d86647c --same http_intake
# r3kps -> r3kpsC: the P step law (tree 07db70f49)
RUNS=$PKG/inputs/runs STORE=$PKG/inputs/store MODEL=/models/dsv41 \
  $D/fit_steps.sh $W/fits/c07 $T COMPASS_FIT_COPY_CONTENTION=load
python3 scripts/compass/pair/graft_law.py $W/laws/v2gA_h0bsq_r3kps $W/laws/v2gA_h0bsq_r3kpsC \
  $W/fits/c07 --kind step_linear_law --token 1ef15307edea --fit-env append \
  --label 'P step law 1ef15307edea refit by c2fix_f2p fit_f2p.sh c07'
# check
python3 scripts/compass/pair/repro_compare.py law $PKG/laws/v2gA_h0bsq_r3kpsC $W/laws/v2gA_h0bsq_r3kpsC \
  --map /var/tmp/perzhang_cellb2/runs=$PKG/inputs/runs --map <the original fit dirs>=<yours>
```

- Both fits also read each record's D side (`$RUNS/<record>/real/decode`, beside `prefill`): `compass fit host` takes a
  record's `../decode`, and without it the client runs match no request ("client runs [...] name no request this
  record's steps hold").
- `fit_host.sh OUT TREE MODE [ENV=VAL...]` and `fit_steps.sh OUT TREE [ENV=VAL...]` (the package's README and recipe
  name their arguments), with the arguments above, run the `compass fit` commands `fit.sh` builds from `dsv41.json`'s
  prefill `host` and `steps` fits, each into `OUT/store`, a copy of `STORE`, writing the fit dir `graft_law.py` takes,
  `OUT/{store,host|steps,log,env.txt,DONE}`.
- `graft_law.py PARENT OUT FIT --kind host_laws|step_linear_law --token TOKEN [--fit-env copy|append] [--label L]
  [--same KEY]`: OUT = PARENT with that one entry replaced by the fit's; `OUT.laws` = `PARENT.laws`; `FIT_ENV.txt` as
  the originals wrote it; refuses a failed fit, a token or entry name that does not match, or any other difference;
  writes `OUT.graft.json` (inputs, sha256s, `tree_sha256` of OUT).
- `digest.py ATOM_PKG_DIR RUN_INIT_PY`: `atom.compass.run.atom_digest` without importing atom.

## 2. `COMPASS_HTTP_ADMIT=dsv41_cal2`

The package laid out as a calibration OUT named `dsv41_cal2` (section "The params and `pair.json`"): `OUT/<record>`
its `inputs/runs/<record>`, and each point's derived files linked from `$PKG/inputs/derived/admit/`:

| `OUT/derived/` | `seg.json.gz` | `cohort.json.gz` |
|---|---|---|
| `hi/c307_900/` | `real307` | |
| `hi/c256_900/` | `real256` | `coh_real_hi` |
| `caladdps/c307_900/` | `real_addps` | `coh_real_addps` |
| `cal/c64_600/` | `real_c64` | `coh_real_c64` |
| `cal/c32_600/` | `real_c32` | |
| `addp/pbadd/` | | `coh_real_pbadd` |

```bash
D=scripts/compass/pair; LAW=$PKG/laws/v2gA_h0bsq_r3kpsC/host_laws/<...>-78e61d86647c   # r3kpsC's prefill host laws
python3 $D/fit_admit.py OUT $D/dsv41.json
python3 $D/fit_loop.py OUT $D/dsv41.json $LAW
python3 $D/mk_admit_params.py OUT
python3 $D/repro_compare.py json compass/engines/atom/admit_params/dsv41_cal2.json OUT/params/admit.json \
  --map ORIGINAL_INPUT=COPY ... --ignore fit_tool_sha256 --ignore law   # one --map per input the shipped file names
```

- `fit_admit.py OUT CONFIG`: `head_s_per_byte`, the alpha (ns/B, grid 0..40 step 0.25) maximising the mean over bursts
  of Spearman(client send + alpha x body bytes, P app stamp); LOSO, 400 block bootstraps (seed 752). The bursts' order
  is the shipped one (it is the order of the output's dicts). Seconds. `OUT/params/head.json`.
- `fit_loop.py OUT CONFIG HOST_LAWS`: `loop.response_s` / `response_token_s`, NNLS of the P loop's CPU beyond F10's
  intake price (HOST_LAWS' `http_intake`, which r3kpsC's file held as constants) per W s window on the responses and
  their prompt tokens; W = 2. Reads each record's `real/prefill/steps/intake.stamps`. A minute or two.
  `OUT/params/loop.json`, its `fit.law` the host laws read.
- `mk_admit_params.py OUT`: `OUT/params/admit.json`, the shipped file's layout, named OUT's name; `fit_tool_sha256` =
  the sha256 of the `fit_admit.py` and `fit_loop.py` beside it (see "Versions" for what that means for the shipped
  file).

## 3. `COMPASS_HARNESS_AIPERF_START=dsv41_cal2`

The same OUT, each point's aiperf start export `aps.json.gz` and conversation sizes `conv.json.gz` linked from
`$PKG/inputs/derived/aiperfstart/rec/`: `hi/c307_900/` `hi_c307_900` and `conv_41aac45c…`, `hi/c256_900/`
`hi_c256_900` and `conv_0cbd7669…`, `caladdps/c307_900/` `caladdps_c307_900` and `conv_b5d3fba4…`, `cal/b48/`
`cal_b48` and `conv_dd6ddcb3…`, `cal/pb64/` `cal_pb64` and `conv_2c99e349…`.

```bash
python3 $D/aps_fit.py OUT $D/dsv41.json --jobs 8
python3 $D/mk_aps_params.py OUT
python3 $D/repro_compare.py json compass_harness/compass_harness/aiperf_start_params/dsv41_cal2.json \
  OUT/params/aiperf_start.json --map rec/<file>=OUT/derived/<point>/<aps|conv>.json.gz ... --ignore fit_tool_sha256
```

- `aps_fit.py OUT CONFIG [--jobs J]`: the start model's per-class costs, `post_s_per_mb`, `gap_s`, `release_gap_s` and
  bursts, RMSE per record, and with `--boot` the 90% CIs over (record, worker) block resamples, under the config's
  `flags` (`--miss-feats mb,convmb --miss-yield --boot 100 --seed 752 --boot-sweeps 1` in `dsv41.json`). `--jobs` does
  not change the result. `--boot-sweeps 1` is the bootstrap the shipped file's `ci90` came from (default 3, the point
  fit's own; see "Versions"). `OUT/params/aps_fit.json`.
- `mk_aps_params.py OUT`: `OUT/params/aiperf_start.json`, the shipped file's layout, named OUT's name, with
  `inputs_sha256` of every `fitted_on` file and `fit_tool_sha256` of the `aps_fit.py` beside it.

## 4. `COMPASS_P_WAKE=dsv41_cal1`

```bash
# OUT/derived/wakes.json.gz linked from $PKG/inputs/derived/pwake/wakes_real.json.gz
python3 $D/pwfit.py OUT $PKG/tools/recording/kit/mooncake_store_entry.json
#   => probe_s = 0.000000, phase2_s = 0.000518323, phase2_per_token_s = 8.800349e-09
```

`pwfit.py OUT STORE_ENTRY` prints the per-segment wake outcomes, the feasible region, the chosen values, LOSO and the
residual, with the lookup law of STORE_ENTRY, here the CAL Store entry. It writes the `=> probe_s` line's values to
`OUT/params/p_wake.json`; `COMPASS_P_WAKE` naming that file gives `P_WAKE_PARAMS["dsv41_cal1"]` as the tree states it,
which was transcribed from that line.

## 5. Re-keying the laws for a head

```bash
HOST_TERMS='{"idle_group_period_s": 0.00542, "dp_wake_s": 0.00134}' STEP_TERMS='{"1ef15307edea": {"idle_group_s": 0.0045}}' \
ENGINE_TERMS='{"1ef15307edea": {"mono": {"poll_sleep_units": 16}}, "78e61d86647c": {"mono": {"poll_sleep_units": 16}},
  "6281b2dfba98": {"mono": {"poll_sleep_units": 16}}}' \
PYTHONPATH=$HEAD python3 scripts/compass/pair/rekey.py OLD_STORE NEW_STORE \
  $(cd / && PYTHONPATH=$HEAD python3 -c 'from atom.compass.run import atom_digest; print(atom_digest())') \
  'rocm 7.2.4 / aiter <the image aiter> / rccl 2.27.7' 1ef15307edea 9d1144915c99 -- 78e61d86647c 81218f891e9b
```

`rekey.py OLD NEW ATOM_DIGEST STACK STEP_TOKEN... -- HOST_TOKEN...` moves every step, host, memory, platform and
probe entry to the head's atom digest and software stack and adds `fit_src` to the step and host keys, without a refit;
prints each named token's new one and `TOKENS ...`. It needs a head whose `atom.compass.backends.step_linear_fit` has
`fit_src` (main since #4291, so this tree once merged there); on 752/dev trees, this branch's base, it cannot import.

`HOST_TERMS`, a JSON object, adds those top-level terms to each host entry's params before its `fit_src` is computed;
an entry that already holds a term at another value refuses. A head since #4437 reads `dp_wake_s` and
`idle_group_period_s` from the host laws, and a DP member of a Mooncake Store engine refuses laws without `dp_wake_s`,
so `v2gA_h0bsq_r3kpsC` runs there only re-keyed with them. The two values are carried from the r3k runner env, not
refitted: `COMPASS_DP_WAKE_S=0.00134 COMPASS_IDLE_DP_GROUP_PERIOD_S=0.00542`, which #4292's brief Notes list and every
IRSW4 run set (c2int's `run_int4.sh`); IRSW4 neither fitted nor changed them. jgong5/ATOM#4479's named result ran on
the store this command writes: step tokens `188dc34c0b3a 696b83187c31`, host tokens `57c5cd5bd3de 00fb71323687` at
atom digest `ced8cfb678b0…` and aiter `82b6b4f19`.

`STEP_TERMS`, a JSON object of terms by the old token of the step entry that takes them, adds them to that entry's
params alone, as `HOST_TERMS` does to every host entry; a token that names no step entry refuses. A head since #4518
prices an idle DP-attention group's dummy step from the step law's `idle_group_s` and refuses a law holding neither it
nor a decode vector at the dummy's rung (`compass/engines/atom/run/__init__.py::idle_group_s`), as the prefill law
`1ef15307edea` was fitted. Its value is the one `compass fit steps` states, from the head's tree, on the records the
law was fitted on, run with the arguments `fit.sh` builds for that law into a scratch store; only the term is taken.

`ENGINE_TERMS`, a JSON object of engine-config fields by the old token of each entry that takes them, adds them to that
entry's engine config: its key's and fingerprint cell's, a step law's own and a host law's key engine. A head since
#4674 keys mono decode's plan where it serves, `mono`, and refuses laws and readings whose engine config lacks it. Cell
X's prefill keys `{"poll_sleep_units": 16}` beside its KV connector, the spacing IRSW4's records ran at (their tree's
default, `ATOM_MONO_POLL_SLEEP_UNITS` unset), so its step law, host laws and memory readings take it; the decode side
keys none.

```bash
PYTHONPATH=$HEAD python3 scripts/compass/pair/rekey.py --pair NEW_STORE scripts/compass/pair/dsv41.json $PKG/inputs/runs \
  CHECK PREFILL_STEP PREFILL_HOST DECODE_STEP DECODE_HOST \
  COMPASS_HTTP_ADMIT=dsv41_cal2 COMPASS_HARNESS_AIPERF_START=dsv41_cal2 COMPASS_P_WAKE=dsv41_cal1
```

Once the re-keyed laws are checked, `rekey.py --pair` writes NEW_STORE's `pairs/<NEW_STORE's name>.json` by
`write_pair.py`'s writer, with the params the tree ships by name in place of a calibration's files, the covered load
of the records the config names under RUNS, each law's re-key (its entry's `produced_by`) and CHECK, a JSON object
holding `"passed": true`, which the reproduction's report writes. `dsv41_1p1d_topology.json` is the 1P1D layout the
records ran, which a replay of one reads as `COMPASS_TOPOLOGY`.

## 6. Checking a reproduction

`repro_compare.py law SHIPPED REPRO [--map SHIPPED_PREFIX=REPRO_PREFIX] [--ignore KEY] [--rtol R]` and
`repro_compare.py json ...`: IDENTICAL (bytes), NORMALIZED (equal once the copy's paths read as the original's, the
ignored keys dropped — `produced_at` by default in law mode — and an entry's member sha256 dropped where the member
itself compares equal) or DIFFERENT, a verdict line, exit 1 on any DIFFERENT.

## 7. The start inputs, derived from the records

```bash
cd $PKG/inputs/runs   # the shipped exports' `point` field holds the point as given, relative to here
python3 $T/scripts/compass/pair/derive_start.py aps hi/c307:900 $W/rec/hi_c307_900.json.gz
python3 $T/scripts/compass/pair/derive_start.py conv /root/.cache/aiperf/dataset_mmap/41aac45c6fc96bfbe81ae15a4461ddac \
  $W/rec/conv_41aac45c6fc96bfbe81ae15a4461ddac.json.gz
python3 $T/scripts/compass/pair/derive_start.py wakes $PKG/inputs/runs/cal $PKG/inputs/runs/addp --out $W/wakes_real.json.gz
```

- `derive_start.py aps POINT OUT`: section 3's aiperf start export of one client run, a row per request of
  `POINT/artifacts/profile_export.jsonl` (or `.jsonl.gz`), warm-up and profiling; `rec/<record>_<point>.json.gz` in the
  package, for `hi` c307:900 and c256:900, `caladdps` c307:900, and `cal` b48 and pb64.
- `derive_start.py conv CACHE_DIR OUT`: the conversation sizes of the aiperf dataset cache entry that client run read
  (`manifest.json`, `index.dat`), each conversation's turns and serialized bytes; `rec/conv_<hash>.json.gz`, the hash
  section 3 pairs with each export. The shipped files' `cache` field is the client container's
  `/root/.cache/aiperf/dataset_mmap/<hash>`; the package holds each entry's two files under `inputs/aiperf_dataset_mmap/`.
- `derive_start.py wakes RECORD... --out OUT`: section 4's wakes, every request each record's prefill side received
  (`RECORD/real/prefill/steps`), with the point whose client sends span it; `pwake/wakes_real.json.gz` over `cal` and
  `addp`. A first chunk's class reads the chunk grid from the prefill side's `run.json` (its KV block size, under ATOM's
  floor) and the DP ranks from its step files.
- `derive_common.py`: the readers and the writer the derivations share, each record's stamps on its one node's
  monotonic clock.

On the package's records, each output's decompressed bytes equal the shipped file's (jgong5/ATOM#4687).

## 8. The admit inputs, derived from the records

```bash
cd $PKG/inputs/runs
python3 $T/scripts/compass/pair/derive_admit.py cohort real_c64 cal/real cal/c64:600 --out $W/coh_real_c64.json.gz
python3 $T/scripts/compass/pair/derive_admit.py seg real_c64 cal/real/prefill/steps $W/coh_real_c64.json.gz 300 \
  --out $W/real_c64.json.gz
```

- `derive_admit.py cohort NAME DEPLOY POINT --out OUT`: section 2's cohort, every sequence the prefill side of DEPLOY
  (a `deploy.sh record` deployment, `<record>/real`) ran, joined to its route, hand-off, receipt, chunks, KV transfer
  and, for a request POINT profiled, its client send and TTFT. In the package, `coh_real_c64` (`cal`, `c64:600`),
  `coh_real_hi` (`hi`, `c256:900`), `coh_real_addps` (`caladdps`, `c307:900`) and `coh_real_pbadd` (`addp`, `pbadd`);
  `real_c32`'s segments read a cohort of `cal`'s `c32:600` the package does not ship. A simulated deployment, or one
  without a single `prefill/`, is refused.
- `derive_admit.py seg NAME STEPS COHORT AT --out OUT [--win S]`: section 2's intake segments, each profiled request
  of COHORT sent in the S seconds (1) from AT seconds after its first send, split at STEPS' intake stamps; `real_c64`,
  `real_c32` and `real_addps` in the package, each at AT 300. `real307` and `real256` came from an earlier version of
  the original that is not kept, so they are not derived here.
- Routes line i is taken as sequence i's, as the original joined them. Two requests routed together can swap ids,
  and each row then holds the other's line, hand-off and receipt, and its segment the other's intake stamps (`stats`
  counts them under `bad_rank` and `handoff_tok_mismatch`). Shipped segments `fit_admit.py` reads hold such rows:
  `real_c64` k 2886 and 2887, `real_addps` k 5698 to 5700, 5773, 5841 and 5842, and `real307` and `real256` five each;
  `real_c32` none. Without them `fit_admit.py` still fits 6.0 ns/B. The join by the routed sequence's id is
  jgong5/ATOM#4708.

On the package's records, the four shipped cohorts and the three segments each equal the shipped file, decompressed
(jgong5/ATOM#4688).

## Versions

The shipped params record their fit tools by sha256. The files here are those tools reformatted for this repository's
`black` / `ruff` gate (dict literals, context-managed files, `itertools.pairwise`, the sort of imports) and with their
fixed paths made arguments; no fitted value moves (`tests/compass/test_pair_tools.py` holds them to the
originals' outputs, and the reproduction in LLM-Booster#799 ran both versions on the real inputs). So a params file
made here records the sha256 of the file here, not the original's; `repro_compare.py --ignore fit_tool_sha256`.

| Here | Original (wuhuikx/LLM-Booster#752 scratch) | Original sha256 | Note |
|---|---|---|---|
| `fit_admit.py` | `admitorder/tools/fit_admit.py` | `29e91eac1de6f100…` (= shipped `fit_tool_sha256`) | reformatted; its inputs from the config |
| `fit_loop.py` | `admitorder/tools/fit_loop.py` | `3a9cf731eca85e3a…` (= shipped) | reformatted; its inputs from the config, its intake term from the host laws given, where it held r3kpsC's |
| `mk_admit_params.py` | `admitorder/tools/mk_params2.py` | `69ff1fcf27968745…` | reformatted; named OUT's name, where it held `dsv41_cal2` |
| `aps_fit.py` | `aiperfstart/tools/aps_fit.py` | `e96412ff64055526…` | shipped records `6538dd75652f0efd…`, the version one minute before `--boot-sweeps` was added; it is not kept. `e96412ff…` with `--boot-sweeps 1` is that bootstrap. Reformatted; `_boot` takes the sweeps with its task; its inputs and flags from the config |
| `mk_aps_params.py` | `aiperfstart/tools/mk_params.py` | `aab70c99554dc351…` | reformatted; tool path beside it; named OUT's name |
| `pwfit.py` | `pbaddpf/tools/pwfit.py` | `b6ff1430f0d478cf…` | reformatted; the lookup law from the Store's entry, where it held the CAL entry's; writes the params it prints |
| `rekey.py` | `task-4291/rekey.py` | `29276f4782b6180f…` | header, an unused name; `HOST_TERMS` (jgong5/ATOM#4479) |
| `digest.py` | `cellb/tools/digest.py` | `fb18cf9902fc0686…` | reformatted; hashes the `COMPASS_ONLY` files outside the package too, as `atom_digest` does |
| `fit.sh` and `dsv41.json` | `cellb/intake/fit_host_q.sh`, `c2fix_f2p/tools/fit_f2p.sh`, `cellb/fit/fit_v2g.sh` (`hD_h0`, `sD_A`) | `82c0c8f6729b4d32…`, `c0ded746da947287…`, `ece70391663ebbf9…` | the four fits' commands built from a config; LLM-Booster#799's package keeps the first two as `fit_host.sh` and `fit_steps.sh`, their paths as arguments |
| `graft_law.py` | `cellb/intake/mk_h0bsq.py`, `c2fix_f2p/tools/mk_law.sh` | `9e833facc9522892…`, `06478b1246fb9f2f…` | one scripted graft for both, writes the same law dir plus a manifest |
| `repro_compare.py` | — | — | new |
| `write_pair.py` | — | — | new |
| `derive_start.py` | `aiperfstart/tools/extract.py`, `aiperfstart/tools/convmeta.py`, `pbaddpf/tools/wakes.py` | `eb581010ddd0cd38…`, `b03d9d70d90594b7…`, `10647ca66a9b5a93…` | one command a subcommand each; `wakes` reads its DP ranks and chunk grid from the record, where the original held two ranks and a grid of 128 |
| `derive_common.py` | `cellb/refix/tools/c2common.py` | `8f35ea41b93ecfe3…` | the readers `derive_start.py` and `derive_admit.py` import, `jl`, `plain_or_gz`, `metric`, `profiling` and `is_sim`, on one node's clock, and their writer, `dump` |
| `derive_admit.py` | `intaketail/tools/cohort2.py`, `intaketail/tools/seg.py` | `3d120514a52cd8dc…`, `ab69c1bd448b6d55…` | one command a subcommand each, a 1P1D record's real side only: the original's simulated side, its `--split`, `--clock`, `--remote`, `--P` and `--off` (Cell C's 2P2D across two nodes) and `seg.py`'s printed bands are left out |
| `design.py` | the package's `tools/recording/design/design_b.py` (run with `--ldl`), `tools/recording/addp/design_pbadd.py` | `bdcc8c792b59bf64…`, `c076821818dfd194…` | one command for both; each side's sizes read from its ATOM arguments, the rest from the config |

Tests: `python -m pytest tests/compass/test_pair_*.py` (CPU, about two minutes; fixtures are synthetic).
