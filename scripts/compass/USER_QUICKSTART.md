<!-- SPDX-License-Identifier: MIT -->
# Compass for users: predict one configuration with no GPU

This page predicts how one configuration serves an agentic workload, on a host with
no GPU. ATOM's scheduler, KV block manager and API server run unchanged on a
simulated clock, and each forward step costs what a committed law file predicts.
Nothing is recorded, fitted or graded. The configuration is DeepSeek-V4-Pro served
1P1D on two nodes of eight MI355X each, crsuse2-m2m-v3-005 (prefill) and -013
(decode), each side DP attention over its eight cards: `P3` of the template
[spaces/deepseek-v4-pro-mi355x-crs005.json](spaces/deepseek-v4-pro-mi355x-crs005.json).

[QUICKSTART.md](QUICKSTART.md) is the developer's path, which fits such laws on a GPU
and grades a simulation against real runs; [ADVICE.md](ADVICE.md) searches several
configurations for the one to deploy. [ROOFLINE.md](ROOFLINE.md) predicts a
configuration that has no law, every step priced by the step roofline from its memory
readings alone.

## What the prediction rests on

| Input | Where | What it holds |
|---|---|---|
| step and host laws | `laws/deepseek-v4-pro-dpa8-mi355x-crs005-{prefill,decode}.json.xz` | each side's forward-step cost and the host CPU time around each step, fitted on real runs of that side ([README](README.md#the-step-linear-law-from-real-cells--step_linear_fit)) |
| memory readings | the same files, as `memory_readings` | what each side's engine start read off its cards, which sizes its KV pool |
| platform readings | `laws/platform_readings/` | the cards' measured peaks at the laws' software stack |
| datasheet and link | `compass/cost/devices/mi355x.json`, `compass/cost/networks/ionic-400g.json` | the card, and the inter-node link the KV moves over |

You choose the traces, the concurrency and the duration. The model, ATOM's arguments
and environment, the device and the tree are fixed: the laws and readings are keyed
by them, and a run under another value is refused, naming it. Another configuration
needs its own laws, which take its GPUs (ADVICE.md, step 3). A P/D side pair, as this
page's, takes by default IRSW4, PerryZhang01's calibration of a side pair: designed
real 1P1D records of the pair, fitted by IRSW4's tools
([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799),
[D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)),
by one [`pair/calibrate.sh`](pair/README.md) command, which `compass advice`
prints for a pair on one node's cards (ADVICE.md, step 3), or by hand, for a
wider pair, as [PD_CONFIG_SEARCH.md, step 3](PD_CONFIG_SEARCH.md#3-calibrate-each-side-pair-by-irsw4)
says.

## Environment

- **A container with no GPU device**, from the image the laws' stack was measured in,
  with your data directory mounted at its own path and an empty directory over
  `/sys/class/kfd`, so a host's GPUs stay out of it as well
  ([README](README.md#the-cpu-gate-container)):

  ```bash
  # host
  mkdir -p <data dir>/empty_kfd
  docker run -d --init --name ${USER}_compass --network host \
    -v <data dir>:<data dir> -v <data dir>/empty_kfd:/sys/class/kfd:ro \
    rocm/atom-dev:vllm-v0.31.0-nightly_20261026 sleep infinity
  docker exec -it ${USER}_compass bash
  ```

  Every other block runs in that container, as root.
- **CPUs.** The deployment runs two processes per DP rank, its engine core
  (`ATOM::EngineCore_DP<n>`) and its runner (`ATOM::DP<n>TP0`), 32 in all, beside the
  clock authority, two API servers, the router and the client. The times below were
  measured in a container of 16 cores of an AMD EPYC 9575F host, on 2026-11-19.
- **Disk.** About 700 MB for the tree, the inputs and the client's Python, 16 MB of it
  the model's shard headers, and 1.6 GB for the run below, 330 MB of it the client's
  copy of the traces.

## Set up, once

```bash
DATA=<data dir>
git clone --depth 1 --branch feature/atomcompass_new https://github.com/jgong5/ATOM $DATA/ATOM
hf download deepseek-ai/DeepSeek-V4-Pro --revision b5968e9190ef611bbf34a7229255be88a0e937c1 \
  --exclude '*.safetensors' --local-dir $DATA/DeepSeek-V4-Pro
PYTHONPATH=$DATA/ATOM python3 -m compass.engines.atom.drive.shard_headers $DATA/DeepSeek-V4-Pro \
  --repo deepseek-ai/DeepSeek-V4-Pro --revision b5968e9190ef611bbf34a7229255be88a0e937c1
hf download semianalysisai/cc-traces-weka-062126-256k traces.jsonl --repo-type dataset \
  --revision 8fecd2fc56694469f758f0afbbb6335ad3043740 --local-dir $DATA/cc-traces
rm -rf /tmp/ch_src && cp -r $DATA/ATOM/compass_harness /tmp/ch_src
/opt/venv/bin/python3 -m venv --system-site-packages $DATA/venv
echo 'import site; site.addsitedir("/opt/venv/lib/python3.12/site-packages")' \
  > $DATA/venv/lib/python3.12/site-packages/zz_opt_venv.pth
$DATA/venv/bin/pip install --no-deps --no-build-isolation /tmp/ch_src
```

- **The tree** is a clone of the integration branch, made in the container so that
  git there owns it. Keep it clean: the laws load only at the ATOM source their host
  key names, which `tests/compass/test_platform_keys.py` holds every commit of the
  branch to.
- **The model** is its configuration, tokenizer, index and each shard's safetensors
  header, no tensor: a simulated engine builds the model on meta tensors, and ATOM's
  quantization config reads each header for the layers a shard stores unquantized.
  `shard_headers` fetches each header by HTTP range requests, about 30 s for the 64,
  and a rerun resumes. The revision is the one whose `config.json` the laws and
  readings are keyed by.
- **The traces** are cc-traces' agentic sessions, 569 MB.
- **The client's Python** is the image's, with agentx-harness's aiperf, plus the
  tree's `compass-harness`, which paces aiperf on the simulated clock.

## Predict

In each shell that predicts:

```bash
DATA=<data dir>
T=$DATA/ATOM
OUT=$DATA/run-c16                        # the run's directory, absent or empty
LAW=$T/scripts/compass/laws/deepseek-v4-pro-dpa8-mi355x-crs005
RUN=(--step-linear $LAW-prefill.json.xz --step-linear $LAW-decode.json.xz
  --host-laws $LAW-prefill.json.xz --host-laws $LAW-decode.json.xz
  --device mi355x --ptl disabled --network ionic-400g --store $DATA/store)
ARGS=(--model $DATA/DeepSeek-V4-Pro --tensor-parallel-size 8 --kv-cache-dtype fp8
  --enable-prefix-caching --max-num-seqs 512 --trust-remote-code --enable-dp-attention)
PREFILL=("${ARGS[@]}" --gpu-memory-utilization 0.72 --enable-tbo)
DECODE=("${ARGS[@]}" --gpu-memory-utilization 0.75 --cudagraph-capture-sizes "[1,2,$(seq -s, 4 4 256)]")
export AITER_BF16_FP8_MOE_BOUND=0 ATOM_MOE_GU_ITLV=1
export PREFILL_ENV="GPU_MAX_HW_QUEUES=5 ATOM_NUMA_BIND=1"
export MODEL=$DATA/DeepSeek-V4-Pro TRACES=$DATA/cc-traces/traces.jsonl HARNESS_PYTHON=$DATA/venv/bin/python
cd /
```

`RUN` is `compass run`'s flags. `--store` names a store that holds nothing and need
not exist: the run reads the platform readings from `laws/platform_readings/` and
each side's memory readings from its law file, where a store holds none. Each side's
ATOM arguments and variables are `P3`'s as `compass advice` expands the template.
`PREFILL_ENV` holds the prefill side's own, `GPU_MAX_HW_QUEUES` and `ATOM_NUMA_BIND`:
`deploy.sh` starts that side under it, over the shell's variables, and `--check
prefill` resolves the side so; the decode side runs under the shell's alone, as each
side's laws are keyed.

**1. Check each side** (seconds; no server starts):

```bash
$T/scripts/compass/compass run "${RUN[@]}" --check prefill -- "${PREFILL[@]}"
$T/scripts/compass/compass run "${RUN[@]}" --check decode -- "${DECODE[@]}"
```

Each lists what its side's run lacks, with the command that makes it, and exits 1
when anything is lacking. The prefill side lacks nothing: a prefill-decode producer
schedules no decode rung (`lacking.uncovered_rungs`). The decode side lacks one thing,
`step linear law: stale (coverage)`: no decode vector for rungs 32 up and eager,
each a captured batch size or eager, that this configuration schedules. Its
calibration recorded no decode step at those rungs but eager ones, which the fit
leaves out, as each ran beside a DP peer's prefill. A step at such a rung is
refused, which the run reports; at concurrency 16 none is. Any other line is a trap
(below).

**2. Run** (11 min: a minute to start, then 1875 simulated seconds in 490 wall seconds):

```bash
$T/scripts/compass/deploy.sh $OUT run --kv-over-network "${RUN[@]}" \
  --prefill -- "${PREFILL[@]}" \
  --decode -- "${DECODE[@]}" \
  --router -- --backend atom --disable-health-check --disable-circuit-breaker --disable-retries \
  > $OUT.log 2>&1 &
DEPLOY=$!
until [ -s $OUT/server.json ]; do kill -0 $DEPLOY || break; sleep 5; done
$T/scripts/compass/client.sh $OUT --traces 0-255 --concurrency 16 --stop
wait $DEPLOY; echo "deploy.sh exit $?"
```

- **`deploy.sh run`** starts each side as a `compass run`, both on one simulated
  clock, and the router between them.
- **`--kv-over-network`** makes the KV link `inter_node`, priced by `--network`, as
  the real pair spans two nodes, while both sides run here.
- **The router's flags** switch its wall-clock detectors off, which a simulated
  router needs (`deploy.sh`'s header).
- **`client.sh`** replays traces 0 to 255 at concurrency 16 for 1800 s on the
  simulated clock, its default `--duration`, after aiperf's scenario warmup, then
  stops the deployment. Its flags are in its header.

It ends `deploy.sh exit 0` once the deployment has written its report.

## Read the prediction

Open `$OUT/report.html` in a browser, from the data directory on the host: the run's
arguments and law sources, the headline metrics (throughput per GPU, interactivity,
TTFT, TPOT, hit rates), the trust table, and each request's split into queue,
prefill, KV transfer and decode.
The trust table's figures are in `$OUT/summary.json`:

```bash
jq '{coverage_report} + (.schedule | {seconds_by_method, treatments, refusals: .refusals.by_source})' $OUT/summary.json
jq -r '(.memory.readings[][], .memory.predicts[]?) | [.name, .method, .nbytes] | @tsv' $OUT/lp-engine-P.dp0.json
```

- **`seconds_by_method`** splits the predicted seconds by how they were priced:
  `estimated`, by a fitted vector inside the region its fit validated by holding out
  each record; `unvalidated`, by a fitted vector outside that region; `declared`,
  below. A step outside a vector's fitted hull is priced by it all the same, and
  counted among the trust table's steps extrapolated. The prefill law's records
  ran before ATOM's upstream merge of `b7b5ec3f2`
  ([#3936](https://github.com/jgong5/ATOM/pull/3936)). Since it, a DP rank with no
  request forwards an empty batch at its group's phase, which no longer vetoes a
  two-batch-overlap split, so most prefill steps split, a shape few records held.
  That idle forward is priced by the prefill vector beside a peer's prefill. Both
  read `unvalidated` until the law is refitted on records of this ATOM.
- **`treatments`** names what the steps assume: `uniform routing`, every step's MoE
  priced as if routing spread tokens evenly over the experts, and the treatments the
  table below names.
- **Refusals.** A host call outside the range its law was fitted on, such as a
  tokenizer decode of more tokens than any the calibration timed, is charged 0 s and
  named in the report's refusal table, as is a step at a rung its law has no vector for.
  Any refusal makes the run a coverage report (`coverage_report: true`). An HTTP body
  outside the bytes its intake law was fitted on is not refused: it is charged by the
  law and listed under `extrapolated_intakes` ([Ruling on #5286](https://github.com/jgong5/ATOM/issues/5286#issuecomment-8120019922)).

### What the run reports `declared`, and why

A `declared` term is stated, not fitted on this configuration's records.

| Term | Where | Why |
|---|---|---|
| `decode_beside_prefill`, treatment `eager decode beside prefill` | the prefill side's steps that prefill nothing, 0 s | a decode that replays no graph while a DP peer prefills ends before that peer; unchecked |
| `load residue`, `persistent`, `activations`, `driver and collective reserve`, the graph `pool` | each engine's `memory`, in `$OUT/lp-engine-<P or D>.dp<rank>.json` | the readings the law file carries, stating `assumed`: `compass measure memory` on crsuse2-m2m-v3-005 for [#3498](https://github.com/jgong5/ATOM/issues/3498), at an earlier ATOM digest; a host with no GPU cannot start the engine to take its own. `prefill/run.json` and `decode/run.json` state that note at `.provenance.memory_readings_assumed` |
| `0.2 x peak activations` | each engine's `memory`, as `cudagraph_overhead` | ATOM's coefficient for the CUDA graph overhead it reserves (`ModelRunner._estimate_cudagraph_overhead`), times the `activations` reading above, whose method it takes (`compass/cost/memory/graph_pool.py`: `reserves`); the law carries that reading `assumed` |

A prefill side that decodes at rung 2 also prices it by the decode law's rung-2
vector, `declared`, since the prefill side's records held too few such steps
([#2660](https://github.com/jgong5/ATOM/issues/2660)).

## Carry a calibration to a CPU machine

A calibration takes the device machine's GPUs; a prediction runs on any CPU. A bundle
carries one command's calibration between them: a directory B holding `store/`, a copy
of each store entry the run reads; `inputs/`, each file the command names outside the
tree; and `manifest.json`, the command whole, its environment and each digest
([bundle.py](../../compass/engines/atom/drive/bundle.py)).

**Export B on the device machine.** Export resolves the command the run would take
as `--check` does, and writes B in place of serving: it needs no GPU and starts no
server. It refuses what the run lacks, naming the command that makes it; a decode rung
with no vector it prints and carries, as the run refuses only a step that meets one. `calibrate.sh` ends by exporting `OUT/bundle`, or prints the export command
with what is left to name. By hand, B absent or empty: `compass run <run flags> --store
S --export B -- <ATOM args>`, or `deploy.sh B export <run flags> --prefill -- <ATOM
args> --decode -- <ATOM args> --router -- <router args>`, with the run's flags as `RUN`
holds them, the store `S` holding the calibration, and ATOM's and the router's
arguments as step 2 gives them. This page's 1P1D, in the shell that predicts (a
minute):

```bash
$T/scripts/compass/deploy.sh $DATA/bundle export --kv-over-network "${RUN[@]}" \
  --prefill -- "${PREFILL[@]}" --decode -- "${DECODE[@]}" \
  --router -- --backend atom --disable-health-check --disable-circuit-breaker --disable-retries
```

Its laws, platform readings, datasheet and network file are the tree's, written
`{tree}/...`, so the bundle holds its manifest alone: the command and its variables,
`PREFILL_ENV` and the shell's `AITER_BF16_FP8_MOE_BOUND` and `ATOM_MOE_GU_ITLV` among
them. A calibration's own store fills `store/`, and a file it names outside the tree,
such as a measured network file, `inputs/`.

**Copy B** by any means, `tar`, `scp` or `rsync`; the check finds a partial or altered
copy.

**Replay it on the CPU machine**, in a container with no GPU device from your image
(Environment), with Set up's tree, model directory, traces and client's Python. The
tree is at the manifest's `made.tree.commit` (the `git` line below, run once), or any
commit at its ATOM digest `made.tree.atom`; the model directory at the revision whose
tokenizer the host laws were fitted on. Where the router runs as LP `router`, `atomesh`
is built from that tree (`deploy.sh`'s header). The replay sets the manifest's
variables, so none of Predict's is needed (step 2's time, and a minute for the check):

```bash
DATA=<data dir>
T=$DATA/ATOM
B=$DATA/bundle                           # the copy
D=$DATA/replay-c16                       # the replay's directory, absent or empty
C=<commit>                               # the manifest's made.tree.commit
git -C $T fetch --depth 1 origin $C && git -C $T checkout FETCH_HEAD
export MODEL=$DATA/DeepSeek-V4-Pro TRACES=$DATA/cc-traces/traces.jsonl HARNESS_PYTHON=$DATA/venv/bin/python
cd /
$T/scripts/compass/compass run --bundle $B --check -- --model $MODEL
$T/scripts/compass/deploy.sh $D run --bundle $B -- --model $MODEL > $D.log 2>&1 &
DEPLOY=$!
until [ -s $D/server.json ]; do kill -0 $DEPLOY || break; sleep 5; done
$T/scripts/compass/client.sh $D --traces 0-255 --concurrency 16 --stop
wait $DEPLOY; echo "deploy.sh exit $?"
```

- **The check** runs each time `--bundle` is given, before any server, and refuses in
  order: another ATOM digest; the seal, an entry or file changed, missing or unlisted;
  a run switch set; what export refuses, each side resolved as `deploy.sh run` starts
  it, under the manifest's variables, which replace yours; and the replay's
  configuration, key by key. Here it prints the decode law's missing rungs, as step 1
  does, and exits 0: export carried them. `--check` stops there.
- **The replay** runs the manifest's command, its `{model}` your `--model`. Beside
  `--bundle` stay only yours: `D` or `--out`, `--check`, `-- --model DIR`, and the
  per-run flags `--local-grants`, `--wide-local-grants`, `--ids-by-ref`,
  `--select-serve`, `--store-paired`, each or its `--no-` form, and
  `--rare-full-gc`. Those and
  `ATOM_BASE_IMAGE`, the image's name for its base, stay yours.
- **A what-if or a change on the bundle**: beside `--bundle` also stand the what-if flags
  (`WHAT_IF` in `compass/engines/atom/run/__init__.py`), and after `-- --model DIR` ATOM
  arguments, both sides', then `--prefill -- ...`, `--decode -- ...` or `--router -- ...`,
  that side's or the router's, each in place of the bundle's. A change whose entries the
  bundle does not hold, or that moves a key of the run file, is refused naming it.
- **What the check does not hold**: Compass's own code, which the ATOM digest leaves
  out but for the real-run code of the LP runtime and the clock shims in `compass/core/{runtime,time_shim,zmq_shim}.py`, and the tokenizer, which no key holds; a run only warns on a `tokenizer.json`
  other than the host laws'. A replay equals its source on a tree at the export's
  commit with that tokenizer, and a deployment of several instances a side once each
  instance is renamed to the one that served the same requests: each draws its port
  at random.

## Traps

| Symptom | Cause | Fix |
|---|---|---|
| a check's `lacking host laws: stale`, `refused: the run file's host laws were fitted under another ['atom']` | the tree's ATOM source is not the one the laws are keyed at, as after an edit to its Python | a clean clone of the branch (Set up) |
| a check's `lacking step linear law: stale` and `lacking host laws: stale`, `refused: no ... entry was fitted under this engine config`, naming fields such as `env.GPU_MAX_HW_QUEUES` | an argument or variable not as above; for those two, set in the shell, which the decode side then runs under too | the variables and arrays as above, those two in `PREFILL_ENV` alone |
| a check's `lacking memory readings: missing`, `refused: ... no entry for memory_readings(...)` | an argument the readings are keyed by, such as `--max-num-seqs`, not as above | `P3`'s arguments; another value takes its own readings, on the target's GPUs, by the `made by:` command |
| a check's, the bundle's too, `lacking model shard headers: missing`, naming shards | the model directory lacks their headers, as when Set up's `shard_headers` stopped early | the `made by:` command, with `--repo` and `--revision` as Set up has them |
| `$OUT.log`: `deploy: OUT holds an earlier deployment's files` | `$OUT` holds a finished or stopped run | a fresh `OUT` |
| `--bundle B was exported at ATOM digest X, commit C, and this tree is at Y` | the tree's ATOM source is not the export's | the tree at C, or at X |
| `--bundle B is not as its export wrote it`, each entry or file `changed`, `missing` or `unlisted` | a partial or altered copy | copy B whole again |
| `--bundle B refuses the run switch NAME set`, or export's | a variable of `RUN_SWITCHES` (`compass/engines/atom/run/__init__.py`) set | unset it |
| `--bundle B refuses what prefill lacks`, or `decode`, then lacking lines | the entries do not resolve here, as under another image, model or engine config | the image, model directory and tree the export ran on |
| `--bundle B: the replay's configuration differs from its export's at KEY`, such as `machine` | the tree holds a datasheet, network file or platform readings copy apart from the export's, or a change beside `--bundle` moves KEY | the tree at the export's commit, or the change left out |
| `--bundle B replays its flags: ... here, ... in the bundle`, `names no model`, or `run --bundle replays its bundle's instances and router` | a flag or instance the bundle replays given beside it, or no `--model` | `--bundle` with yours, the what-if flags and changes, as above |
| `--bundle B holds a deploy.sh deployment, which deploy.sh replays`, or `deploy: --bundle B holds a compass run command, which compass run replays` | `--out` beside a deployment's bundle, or `deploy.sh` given a `compass run` one | the command it names |
| `deploy: export refuses --on` | an `--on` prefix at export | `--kv-over-network` and the side's variables, as step 2 |
