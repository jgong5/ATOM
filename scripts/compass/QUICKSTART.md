<!-- SPDX-License-Identifier: MIT -->
# Compass quickstart: simulate a model and grade it against real runs

This page takes one model from an empty store to a graded simulation. The example
is the cell Compass is graded on: Qwen3.8-27B, TP1, on one MI308X, driven by
cc-traces agentic sessions at concurrency 1, 4 and 16. Not at 64 or 256: there
aiperf's own warmup of these sessions cannot finish within a capture's window, so
the owner dropped them for this model and machine, in calibration and grading, as
not a sustainable configuration
([ruling on #1590](https://github.com/jgong5/ATOM/issues/1590#issuecomment-6281930268)).
`smoke_cell.sh` runs the same path at one concurrency in about an hour, so start
there (below), then run the full cell.

To search several configurations, from a space file to each one simulated with
its SLO mark for you to choose among, follow [ADVICE.md](ADVICE.md); it runs in
this page's Environment, with its Variables.

## Concepts

Compass replaces only ATOM's forward pass. The scheduler, the KV block manager,
the prefix cache and the API server run unchanged, on a simulated clock, and each
forward step costs what a fitted law predicts. No GPU is used.

| Term | Meaning |
|---|---|
| record | `compass record`: a real ATOM server on a GPU that writes a step record, each forward step's batch and timing, until it is stopped. |
| client run | One `client.sh` invocation against a server: aiperf replays cc-traces sessions, then the client writes `artifacts/client_run.json`, which names every request it sent. One client run per server. |
| calibration | The records the cost laws are fitted on. They replay traces 256 to 392, never the traces the cell is graded on (0 to 255). |
| fit | `compass fit steps` fits the step cost law (here the step linear law). `compass fit host` fits the host laws, the CPU time around each step. |
| store | The artifact store (`--store`). A command publishes what another reads, and prints its token: `published ... as <token>`. Records and logs stay in `--out`. |
| memory readings | What an engine start reads off the device. `compass measure memory` takes them once per configuration, and a simulated run sizes its KV pool from them. |
| run | `compass run`: the same server, simulated. Its forward steps are priced by the fitted laws. |
| cell | One configuration and workload in one directory: two or more real runs (`real1/`, `real2/`) and one simulated run (`step_linear/`). |
| grading | `python -m compass.tools.validate CELL`: the simulated run against the real runs, each metric against the real runs' own spread. A developer check, outside the `compass` CLI. |

## Environment

Blocks marked `# host` run on the node; every other block runs in the GPU
container, entered with `docker exec -it ${USER}_compass_gpu bash`.

- **Image.** `rocm/atom-dev:vllm-v0.31.0-nightly_20261013`. Node 18 holds it as
  `compass-next:nightly-20261013`, the same image: name that tag there, or Docker
  pulls. The platform readings were measured in it, and a run refuses entries
  of two stacks.
- **One GPU container**, named for its owner and purpose, with the GPU devices,
  host networking, the inputs mounted read-only, the data directory (Disk) at
  its own path, and a tmpfs over each cache the runs fill:

  ```bash
  # host
  mkdir -p <data dir>
  docker run -d --init --name ${USER}_compass_gpu --network host \
    --device /dev/kfd --device /dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    --tmpfs /root/.cache:exec --tmpfs /root/.aiter:exec --tmpfs /tmp:exec \
    -v <model repo>:/models/qwen38:ro -v <traces dir>:/cc:ro -v <data dir>:<data dir> \
    <image> sleep infinity
  ```

  `--init` reaps what a stopped server leaves; without it, processes stay
  defunct. A tmpfs needs `exec`, since the engine loads the shared objects built
  there, and it empties when the container stops: treat a restarted container as
  fresh (step 0).
- **GPUs are shared.** Use a GPU that `rocm-smi --showuse --showmemuse` reads at 0%
  use and 0% VRAM, with no process in `rocm-smi --showpids --showpidgpus`. Every
  GPU command checks this before and after it runs and refuses a busy GPU. Never
  stop another user's process or container. Real runs time the host too, so run
  at most two real runs at once, and step 2's calibration alone on the node:
  start it when `rocm-smi --showpids` prints `No KFD PIDs currently running`. On
  a busy node, wait for that before step 2, since a calibration beside other
  work fits their load into its laws. The smoke cell checks the path, not the
  laws, so it may run beside them.
- **One tree.** Snapshot the integration branch's tip from a clone of
  `https://github.com/jgong5/ATOM` (its `origin`), with no uncommitted change,
  and extract it into the data directory:

  ```bash
  # host, in the clone
  git fetch origin
  git checkout --detach origin/feature/atomcompass_new
  mkdir -p <data dir>/tree
  COMPASS_INTEGRATION_REF=origin/feature/atomcompass_new scripts/compass/snapshot.sh <data dir>/tree
  mkdir -p <data dir>/tree/<sha> && tar -x -C <data dir>/tree/<sha> -f <data dir>/tree/compass-<sha>.tar
  ```

  `snapshot.sh` archives HEAD, which `git fetch` does not move: without the
  checkout it snapshots a stale commit and says nothing. It names the tarball,
  `<sha>` being the commit's first 9 characters;
  its lines on commits behind, changed files and `gate_cpu.sh` are for the gates.
  `<data dir>/tree/<sha>/ATOM` is `$T`. Run every step from it. Records, fits and
  runs keyed by another tree's source refuse each other. A git worktree used in a
  root container fails git's ownership check, so a fit refuses it as "neither a
  git checkout nor a stamped snapshot"; a snapshot avoids that. After switching
  trees, clear ATOM's compile cache in the container (`rm -rf /root/.cache/atom/*`)
  while no server runs.
- **The platform** of your node's GPUs: their datasheet, by SKU from
  `compass/cost/devices/` (`mi308x` on node 18), their PTL state, which
  `cat /sys/bus/pci/devices/*/ptl/ptl_enable` prints, and their readings, a
  `platform_readings` entry in the store. Publish the readings once per node and
  stack, on two or more idle cards:
  `compass measure device --gpu $G,<another card> $S --out $R/device`, then
  `compass fit device $R/device $S --out $R/readings`. `run` reads them at the
  stack its law and host laws state, and refuses a store with none.
- **Inputs you supply:** a model directory; a cc-traces `traces.jsonl` (sha256
  `e39cd2ff3eba...`, 568,864,747 bytes); and two client Pythons (Variables). On
  node 18 the model repo is `/data/xingjche/compass/inputs/models--Qwen--Qwen3.8-27B`,
  mounted at `/models/qwen38`, and the traces directory
  `/data/xingjche/compass/inputs/cc-traces-weka-062126-256k`, mounted at `/cc`.
  A simulated step on a host without the weights takes the model directory less its
  `*.safetensors`, then each shard's header, which ATOM's quantization config reads:
  `PYTHONPATH=$T python3 -m compass.engines.atom.drive.shard_headers DIR --from CHECKPOINT`,
  CHECKPOINT the full directory.
- **Disk.** At most about 400 MB a run, 8 GB the full cell and 180 MB the smoke
  cell, measured when the raw export kept every prompt; it now keeps none and is
  gzipped once the client run's export is written. A client of 256 traces maps about
  1.4 GB more in its `OUT/client` while it runs. The container's `/root/.cache`
  tmpfs grows by about 1 GB in the smoke cell and 3.5 GB on the full path, 2.3 GB
  of it aiperf's dataset maps, and `/root/.aiter`, where aiter builds its
  templated modules, by about 230 MB: about 1.5 GB in all for the smoke cell.
  aiter's JIT directory, `/app/aiter-test/aiter/jit`, holds the image's prebuilt
  modules, so it stays in the container's layer on Docker's storage disk
  (`docker info -f '{{.DockerRootDir}}'`), gaining each module a server builds:
  through step 0 the layer grew by 22 MB (`docker ps -s`), 14 MB of aiter's build
  and 6 MB of aiperf's bytecode. Keep data off the root disk. When no disk has room for the data
  directory, use the host's tmpfs, such
  as `/tmp/<user>_compass`: memory, lost at reboot, its files written as root,
  so copy out what should stay and remove the rest from inside the container.

## Variables

Paste this and `serve` (below) into every container shell, with your data
directory, tree and GPU. Run steps 4 and 5 in one shell: step 5 reads step 4's
`LAW` and `HOST`.

```bash
DATA=<data dir>                  # the data directory (Disk)
T=$DATA/tree/<sha>/ATOM          # the snapshot tree (One tree)
R=$DATA/qwen38-tp1               # this cell's data directory
G=<gpu>                          # the GPU, as rocm-smi numbers it
MODEL=/models/qwen38/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0  # client.sh reads it too
TRACES=/cc/traces.jsonl          # the cc-traces file; client.sh reads it
ATOM="--model $MODEL --max-model-len 262144"   # ATOM's arguments, identical for every step
P="--device mi308x --ptl enabled"   # this node's datasheet and PTL state (Environment)
S="--store $R/store"
V=$DATA/venv-sim                 # the compass-harness venv (below)
REAL_PY=/opt/venv/bin/python3    # a real server's client: the image's, with agentx-harness's aiperf
SIM_PY=$V/bin/python             # a simulated server's: also compass-harness
compass() { $T/scripts/compass/compass "$@"; }   # the CLI, from its own tree; the image does not install it
export MODEL TRACES AITER_LOG_LEVEL=WARNING
cd /                             # so no checkout's atom shadows $T's
```

Its `AITER_LOG_LEVEL` counts: a law refuses a run whose
environment differs from its records', and `smoke_cell.sh` sets that level too.
Every `python3 -m compass...` below runs with `PYTHONPATH=$T`: without it,
`atom` is the image's own copy in `/app/ATOM`.

The simulated client's venv, once:

```bash
rm -rf /tmp/ch_src && cp -r $T/compass_harness /tmp/ch_src
/opt/venv/bin/python3 -m venv --system-site-packages $V
echo 'import site; site.addsitedir("/opt/venv/lib/python3.12/site-packages")' \
  > $V/lib/python3.12/site-packages/zz_opt_venv.pth
$V/bin/pip install --no-deps --no-build-isolation /tmp/ch_src
```

One server and its client run, used by steps 0, 2, 3 and 5:

```bash
# serve OUT TRACES C PYTHON COMMAND...: start a compass server writing to OUT,
# send it one client run of D seconds (default 1800), or with C `sweep` the
# JIT sweep, and stop it. The server
# logs to OUT/server.log; the compass command's own output, empty unless it
# refuses, goes to $R/logs/. It refuses an OUT that exists, and fails when the
# server dies or does not answer within 30 min, or the client run fails.
serve() {
  local out=$1 traces=$2 c=$3 py=$4 log=$R/logs/${1#$R/}.log pid end=$((SECONDS + 1800))
  shift 4
  [ ! -e $out ] || { echo "serve: $out exists; leave a finished run out, rm -rf a stopped one" >&2; return 1; }
  mkdir -p ${log%/*}
  $T/scripts/compass/compass "$@" --out $out -- $ATOM > $log 2>&1 &
  pid=$!
  until [ -s $out/server.json ]; do
    kill -0 $pid 2>/dev/null && ((SECONDS < end)) ||
      { kill $pid 2>/dev/null; echo "serve: no server; see $log" >&2; return 1; }
    sleep 5
  done
  local run=(--concurrency $c --duration ${D:-1800})
  [ $c != sweep ] || run=(--sweep)
  HARNESS_PYTHON=$py $T/scripts/compass/client.sh $out --traces $traces \
    "${run[@]}" --stop || { kill $pid 2>/dev/null; wait $pid; return 1; }
  wait $pid
}
```

To stop a step, press Ctrl-C until the prompt returns: a Ctrl-C can end a
client run early and let its loop go on to the next. Then run `jobs`; if it
lists a compass command, `kill %%; wait` stops its server and waits for it to
leave. To take a stopped loop again, `rm -rf` the `--out` of the stopped run and
of any run a Ctrl-C cut short, and loop over only the concurrencies still to
do, such as `for C in 4 16`: `serve` refuses an `--out` that exists.

`client.sh`'s flags and exit codes are in its header. Before the graded window
it runs aiperf's scenario warmup, the one `calib_capture.sh` runs: for each session
active at a trajectory's sampled start, its last request before it. At c=16 on
traces 0 to 255 that is 15 requests, which took 1334 s on one MI308X of
hjbog-srdc-39 ([#1760](https://github.com/jgong5/ATOM/issues/1760)). Grading
refuses a run whose warmup is missing or overlaps its graded steps.

The scenario also wants a first token or a request's end in the duration's last
5%, and aiperf exits 1 when none falls there. At low concurrency one long request
can span that window, and aiperf cancels it at the cutoff and records nothing of
it, as step 2's c=1 record did once on node 18
([#2330](https://github.com/jgong5/ATOM/issues/2330)). Such a run is complete.
`client.sh` prints `client: aiperf failed its coverage check alone: ...` and
writes the export; any other aiperf failure fails the client run.

## The path

Times were measured on node 18 for the cell in
[PR #1336](https://github.com/jgong5/ATOM/pull/1336), at concurrencies 1, 4, 16,
64 and 256 with a 1800 s benchmark each.

**0. Sweep a fresh container** (GPU, once per container; not timed on this cell:
a round sends one prefill step for every token count up to the budget, 16384 here,
then designed steps whose rows queue behind parked decodes).

```bash
for k in 1 2 3; do
  rm -rf $R/sweep$k   # a restarted container's earlier round, which serve would refuse
  serve $R/sweep$k 0-392 sweep $REAL_PY record --sweep --gpu $G $S || break
  grep -qF '"missing": []' $R/sweep$k/sweep.json && break
done
```

A server builds an aiter, FlyDSL or `compile_hsaco` kernel, or a Triton or Inductor one outside ATOM's compile cache, the first time it meets a variant its image did
not prebuild, such as `mha_varlen_fwd`'s for a prefill step of one new token a
row, about 60 s inside the run, and the container keeps it for every later
server. A record whose server built one names it in run.json's
`aiter_jit_builds` and times it. The fits and `validate.cost` cut each step
that overlaps it, refusing the record when they would cut too many; grading
refuses the run, since the stall delays every later request.
Each round sends the server the JIT sweep of this cell for the traces every
later step serves, the points its records' keys are selected by, and
after the stop keeps what it compiled and the points its record covered in the
store's JIT cache library (`scripts/compass/README.md`, the full path); nothing
reads its record. A round sends only the steps still missing, and its last
line says whether the cell is `swept`. `record --sweep` starts the server with
the pacing variables those steps need, and `client.sh --sweep` refuses one
started without them. A third round's missing points, in
`sweep3/sweep.json`, are the residual to report. The next container on the same
stack starts from the library, and its sweep returns at once. `smoke_cell.sh`
serves a record before its calibration instead, so a container it ran in is
warm only for its own traces. A restarted container takes this step again
(Environment). Success: the last round's line reads `swept`.

**1. Memory readings** (GPU, 2 to 3 min after step 0; 5 min as a fresh
container's first start, as in
[PR #1762](https://github.com/jgong5/ATOM/pull/1762)'s smoke cell at 829cf661a).

```bash
compass measure memory --gpu $G $S --out $R/memory -- $ATOM
```

Writes a `memory_readings` entry to the store. Success: exit 0 and a `published
memory_readings(...)` line.

**2. Calibration records** (GPU, alone on the node; per concurrency, its warmup
plus 1800 s, about 35 min with the server's start and stop: 1 h 45 min in all),
each with the blocking-call tool, then two trace runs, without it, the c=16 and c=4
recipes for 120 s under ATOM's profiler, which the prefill law fits from alone: each
its warmup, 120 s and a stop that writes and reduces the traces, about 11 min on
DeepSeek-V4.1-Flash TP4
([README](README.md#the-stage-2-cell-through-the-compass-cli-from-an-empty-store)).

```bash
TOOL=$(PYTHONPATH=$T python3 -m compass.tools.parity.blocked $R/tool)   # the blocking-call tool
for C in 1 4 16; do ROCP_TOOL_LIBRARIES=$TOOL serve $R/cal/c$C 256-392 $C $REAL_PY record --gpu $G || break; done
for C in 16 4; do D=120 serve $R/trace/c$C 256-392 $C $REAL_PY record --trace --gpu $G || break; done
```

Writes per record `steps/dp0.jsonl` (the step record), `run.json` (with the
engine's bounds under `engine`) and `artifacts/client_run.json`, and per trace
run its traces in `trace/` and their busy time in `steps/dp0.busy.jsonl`. Success:
`client.sh` exits 0, and `run.json` and `artifacts/client_run.json` exist, and
for a trace run `steps/dp0.busy.jsonl`.

**3. Real runs** (GPU; per run about 35 min, as in step 2: 3 h 30 min on one GPU,
1 h 45 min on two).

```bash
for C in 1 4 16; do serve $R/cell/c$C/real1 0-255 $C $REAL_PY record --gpu $G || break; done
for C in 4 16 1; do serve $R/cell/c$C/real2 0-255 $C $REAL_PY record --gpu $G || break; done
```

Each graded run is a fresh server: a second client run would meet the prefix
cache the first left. The second loop takes the concurrencies in another order,
so on one GPU at least one run comes between the two runs of each concurrency,
and on two GPUs at once the two start at least one run apart; repeats run back
to back or together understate the real spread every metric is judged against.
On two GPUs, run the two loops at once, each with its own `$G`; no more than two
real runs at once, since real runs time the host. Success as in step 2.

**4. Fit** (CPU, under a minute each).

```bash
set -o pipefail   # a fit's exit status, not tee's
RUNS=$(for d in $R/cal/c*; do echo --client-run $d $d/artifacts/client_run.json; done)
TRACE_RUNS=$(for d in $R/trace/c*; do echo --client-run $d $d/artifacts/client_run.json; done)
compass fit steps --backend step-linear --form history --model $MODEL $R/cal/c* $R/trace/c* \
  $RUNS $TRACE_RUNS $S --out $R/fit/steps 2>&1 | tee $R/logs/fit_steps.log
compass fit host $R/cal/c* $RUNS $S --out $R/fit/host 2>&1 | tee $R/logs/fit_host.log
token() { awk '/^published / {t = $NF} END {print t}' "$1"; }
LAW=$(token $R/logs/fit_steps.log) HOST=$(token $R/logs/fit_host.log)
```

Each prints its token last, `published step_linear_law(...) as <token>` and
`published host_laws(...) as <token>`, which `LAW` and `HOST` keep. Success: exit
0, and `$R/fit/steps/step_linear_law.json` reads `"unfitted": {}`; a vector named
there refuses every step it prices. `fit host` takes no trace run: a trace run's
host segments ran under the profiler.

**Steps 1, 2 and 4 in one command.** `calibrate.sh` takes a warm record, the
readings, the records and both fits, publishing into `STORE`, and resumes a
stopped run without taking a finished step again; its variables are in its
header. In the background, so it outlives the shell:

```bash
setsid nohup env STORE=$R/store GPU=$G AIPERF_PYTHON=$REAL_PY $T/scripts/compass/calibrate.sh \
  $R/calibration 1 4 16 'trace 16' 'trace 4' > $R/calibration.log 2>&1 < /dev/null &
```

`$R/calibration/status` holds each step's start, its end with its wall seconds, or its
failure with its reason. Its end prints the tokens to take as `LAW` and `HOST`,
each step's wall seconds and the node-hours, and exports `$R/calibration/bundle`, which
carries the calibration to a CPU machine
([USER_QUICKSTART.md](USER_QUICKSTART.md#carry-a-calibration-to-a-cpu-machine)), or
prints the export command with what is left to name. Run it again to resume one that
failed.

A P/D side pair is calibrated by default by IRSW4, PerryZhang01's calibration of a
side pair: designed real 1P1D records of the pair, fitted by IRSW4's tools
([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799),
[D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)).
[PD_CONFIG_SEARCH.md, step 3](PD_CONFIG_SEARCH.md#3-calibrate-each-side-pair-by-irsw4)
takes a pair wider than one node by hand. For a pair on one node's cards,
`compass advice` prints its one [`pair/calibrate.sh`](pair/README.md) command
(ADVICE.md, step 3); `calibrate.sh`'s 1P1D form is the older route, which it
prints for no P/D side.

**5. Simulated runs** (CPU, 2 to 4 min per concurrency).

```bash
for C in 1 4 16; do
  serve $R/cell/c$C/step_linear 0-255 $C $SIM_PY run --step-linear $LAW --host-laws $HOST $P $S || break
done
```

Writes the step record, `step_table.txt`, `run.json` (what grading reads) and
`client-0/summary.json`. Success: that summary reads `"coverage_report": false`.

**6. Grading** (developer check, CPU, seconds per cell, outside the `compass` CLI).

```bash
PYTHONPATH=$T python3 -m compass.tools.validate $R/cell/c1 $R/cell/c4 $R/cell/c16
```

Grade a cell once its `real1`, `real2` and `step_linear` runs are complete; a
cell short of one refuses in one line, such as `<cell> holds 1 of real*/; a cell
holds two or more real runs`. It prints one table per cell, a header
row and then the verdict: `graded`, or `coverage report` when the simulated run
refused any step; a run that cannot be graded at all, such as one fitted on the
traces it grades, refuses with the reason. `graded` says the cell could be
graded, not that every metric met its target; an `outside` row is a result.
The rows hold three results, read side by side and never as one number: cost
accuracy (`cost` rows, on each real run's own steps), schedule agreement
(`counts`, `distributions`) and end to end (`ttft`, `tpot`, throughput). Each
metric's verdict is `within target` (the targets `validate.runs` states), `inside the
real spread`, `outside`, or `ungradeable` when the real runs disagree by more than
the target. A graded row's value is the `spread`, the largest distance between
two real runs, and the `result`, the simulated run's distance to each real run:
`|a / b - 1|` end to end, the KS statistic for distributions, `|a - b|` for
counts. Counts and distributions cover only the graded steps, after the warmup,
so real runs that schedule them alike read `spread 0`. `within target` and
`ungradeable` are end to end's only. The other verdicts:

- `exact`: a count every real run shares with the simulated run.
- `not gated`, alone or after a count's verdict (all but `preemptions` and
  `prefill tokens`): reported, not gated.
- `-`: cost on graded steps, which the protocol's cost gate reads; and rows with
  nothing to judge: steps cost left out, declined or extrapolated, a TTFT band
  with no request, the graph pool.
- `not graded`: the `warmup` rows, each run's warmup requests and steps.
- Memory, per term of a real run against the simulated engine's: `pass` or
  `fail` against its gate; `not discharged`, within it but predicted from a
  declared input or that same run; `refused`, the two sides not comparable.
- The summary's `refusals`: `none`, or `coverage report` when the simulated run
  refused a step or was stopped early. Its `speed`, simulated over wall seconds against the target
  N: `meets <N>x`, `below <N>x`, or `no result for <N>x` with no wall time.

The protocol is [08_validation_protocol.md](../../atom/compass/design/08_validation_protocol.md).

Two more developer checks, the recurrence gate on each calibration record and
the step-for-step comparison with `cctraces_sim.sh`, are in the README's
[stage-2 recipe](README.md#the-stage-2-cell-through-the-compass-cli-from-an-empty-store).

Reference results: the graded tables of
[PR #1336](https://github.com/jgong5/ATOM/pull/1336) (this path) and
[PR #1547](https://github.com/jgong5/ATOM/pull/1547) (the step grid, below).

## The smoke cell

`smoke_cell.sh MODEL OUT` runs steps 0 to 6 at c=1 on one GPU, step 1 first:
step 0's record, one calibration record of traces 353 to 360 with the
blocking-call tool and a trace run of it, two real runs and one simulated run of
traces 0 to 7, each client run 600 s. It fits before the real runs, so a failed
fit, or a law that leaves a vector unfitted, costs no more GPU time. Its
variables are in its header. It may run on a busy node (GPUs are shared), and
its real runs count toward the two at once.

```bash
GPU=$G DEVICE=mi308x PTL=enabled READINGS=$R/store HARNESS_PYTHON=$SIM_PY AIPERF_PYTHON=$REAL_PY \
  $T/scripts/compass/smoke_cell.sh $MODEL $R/smoke
```

It prints each step as it starts, then the grading table, then one line with the
verdict, the wall time and each run's warmup. It refuses a GPU that is not idle,
names the step that failed, and exits 1 unless the cell is graded. At abc5f542f
on node 18, in a container that held step 0's build, it took 61 min: 2 min for
step 1, 14 min for calibration, 14 to 15 min per server of traces 0 to 7, step
0's included, each with one warmup request of 113 s, and 2 min for the simulated
run; the cell was graded. That run took no trace run, which adds a server's
start, its warmup, `TRACE_S` and a stop that writes and reduces its traces.

A law has a decode vector only for the batch sizes its calibration took. At
`client.sh`'s seed, traces 0 to 7 start mid-session and batch up to 4 requests a
step; trace 256 starts at a first request and batched none, so the cell was a
coverage report ([#1832](https://github.com/jgong5/ATOM/issues/1832)), while trace
353's start reaches its subagents and calibration batched 1 to 7. A higher
concurrency does not help: aiperf sends each lane's next request at its
trace-time offset from the lane's start and caps an idle gap only while no lane
is busy, so at c=4 one lane carried the 600 s. Its cost rows all read
`unvalidated` too: `fit steps` marks the
region it validates by holding out each record in turn, so a vector needs two
or more records that label it, and the smoke cell has one calibration record and
one trace run. The smoke cell checks the path, not the law's accuracy.

## Traps

| Symptom | Cause | Fix |
|---|---|---|
| `<tree>/atom is neither a git checkout nor a stamped snapshot` | a git worktree in a root container fails git's ownership check | use a `snapshot.sh` tree (this page), or `git config --global safe.directory <tree>` in the container |
| grading or a check imports `/app/ATOM` | `python -m` without `PYTHONPATH=$T`, or run from inside a checkout | `PYTHONPATH=$T`, from `/` |
| `run`: `... holds 0 platform_readings entries for MI308X gfx942 at PTL enabled ...` | no readings in the store for these cards, at this PTL state | `compass measure device` and `compass fit device` on this node (Environment) |
| a GPU command refuses: `GPU N has PID P on it before the run` | the GPU is not idle | another GPU; never stop another user's work |
| `run` refuses its law or host laws | records, fits and runs from two trees, two `$ATOM`s, two platforms or two environments | one tree, one `$ATOM`, one platform and one environment (Variables) for every step |
| `... holds an earlier run's files`, or `client.sh` refuses its OUT | one server per `--out`, one client run per server | a fresh `--out` for every server |
| `fit` refuses `... is not a record directory (no run.json, or measurements.json beside it)` | a log file matched `$R/cal/c*` | keep logs outside the record directories |
| `fit` refuses: `[Errno 2] No such file or directory: '<record>/artifacts/client_run.json'` | a stopped calibration record under `$R/cal/` | `rm -rf` it and take it again |
| the law's `unfitted` names `prefill`, `no prefill step carries a trace run's busy time`, and step 5 refuses every prefill step | `fit steps` was given no trace run | step 2's trace runs, named before the first `--client-run`; a trace run refused at its stop, naming the rank and forward that lost device rows, has no `steps/dp0.busy.jsonl`: `rm -rf` it and take it again |
| `kill: %%: no such job` | `serve` already stopped that server, when its client run failed or ended | nothing to stop; run `jobs` first |
| `serve: OUT exists; leave a finished run out, rm -rf a stopped one` | a loop taken again over a run it already took | leave a finished concurrency out of the loop; `rm -rf` a stopped or short run's `--out` |
| `Triton cache error`, or `failed to map segment from shared object` | a `--tmpfs` without `exec` | the container as Environment starts it |
| grading, a fit or `validate.cost` refuses a record: `its server ran a JIT compile of [...] while it served` | the server compiled a kernel the container had not met, aiter's, Triton's, Inductor's, FlyDSL's or `compile_hsaco`'s, inside the record | take the record again, since the container now holds the build; warm a fresh container first (step 0) |
| verdict `coverage report`, `no decode vector for rung N` | no calibration step decoded N requests at once (a rung is the batch's captured-graph size). Concurrency alone does not reach N, since each lane replays from its own sampled start: for Qwen3.8-27B TP1 on one MI308X, calibration at c=16 (traces 256 to 392) decoded at most 7 at once, the graded cell (traces 0 to 255) up to 8 ([#1840](https://github.com/jgong5/ATOM/issues/1840)) | add a calibration record that starts every trajectory at its first turn, at concurrency N, to step 4's records: `calib_capture.sh` with `CELLS=N AIPERF_EXTRA_ARGS="--trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0"` (`cctraces_sim.sh`'s header); such records at c=8, 10 and 12 give the shipped law its rung 8 |
| grading refuses a run: `its export names no warmup` | no session was in flight at any lane's sampled start, so aiperf sent no warmup request: `artifacts/client_run.json` has an empty `warmup` and `client/aiperf.log` says `nothing to warm`. `client.sh` pins aiperf's seed, so the same traces and concurrency draw the same starts | no run of this cell is graded, since its first steps may be cold, and a fresh run repeats the draw; a higher concurrency adds lanes, each keeping its start; another trace range draws other starts |
| grading refuses a run: warmup | its warmup overlapped its graded steps | a fresh server and client run |
| grading refuses a run: fitted on the traces it grades | calibration and cell traces overlap | calibration 256 to 392, cell 0 to 255 |
| disk full | caches with no tmpfs fill the container's layer | the data directory where Disk puts it, and the container's tmpfs mounts (Environment) |

## Appendix: the step grid

The step grid prices each step from points measured on a grid of batch shapes
instead of a linear law; the README's
[step grid section](README.md#the-same-cell-under-the-step-grid) takes this cell
through it.
