<!-- SPDX-License-Identifier: MIT -->
# Compass on the step roofline alone: a prediction with no calibration

This page predicts how a configuration serves an agentic workload with every forward
step priced by the step roofline alone
([#2661](https://github.com/jgong5/ATOM/issues/2661)): from the card's datasheet, its
probed peaks and the modules of the model ATOM builds, with no law fitted on real runs.
A configuration then takes minutes of GPU for its memory readings, not hours of
calibration, so a shape nobody has run is priced, and many shapes compare on one
footing. The case is DeepSeek-V4.1-Flash's prefill DEP4 and decode DEP8 on MegaMoE
([LLM-Booster#778](https://github.com/wuhuikx/LLM-Booster/issues/778)), served 1P1D and
2P1D, then the same two shapes as a search. [中文版](ROOFLINE_zh.md).

[USER_QUICKSTART.md](USER_QUICKSTART.md) predicts one configuration by step linear laws
fitted on its real runs; [ADVICE.md](ADVICE.md) is the reference of `compass advice`;
[PD_CONFIG_SEARCH.md](PD_CONFIG_SEARCH.md) searches P/D ratios on calibrated laws.

## What it rests on, and what it leaves uncharged

- **Only the forward pass is priced.** ATOM's scheduler, prefix cache, KV pool, API
  servers and router run as real code on a simulated clock, as in every Compass run
  ([the design](../../atom/compass/design/README.md)).
- **A step is a sum of module rooflines.** Each module of one rank, read off the model
  ATOM builds on the meta device, costs `max(t0, F / peak, M / BW(M))` plus the
  collective it joins, at the card's attainable peaks: the platform readings probed on
  it, else its datasheet
  ([10_analytical_laws.md, D64](../../atom/compass/design/10_analytical_laws.md#d64-the-attainable-peak-roofline-at-step-and-op-level)).
  Nothing is fitted, and a module it has no form for is refused by name.
- **No host time.** A run with no host laws charges 0 s to the scheduler, input
  preparation, launches, the tokenizer, HTTP intake and the relay, and each hop between
  two processes takes its floor, 2^-14 s (`compass/engines/atom/topology.py::HOP_FLOOR_S`).
  The run summary names them under `uncharged_host_terms` and `unmeasured_hops`.
- **A bound, not a prediction.** The roofline is smooth through GEMM tile cliffs and
  attention plateaus
  ([D65](../../atom/compass/design/10_analytical_laws.md#d65-four-places-roofline-is-known-to-be-wrong-with-numbers)),
  and its own gate is that it prices at most the measured time
  ([D67.1](../../atom/compass/design/10_analytical_laws.md#d671-the-accuracy-goal-for-the-analytical-method)).
  So a result ranks shapes against each other and is not graded against real runs. On
  the 2026-12-04 experiment ([below](#beside-the-2026-12-04-experiment)), the recipe's
  c512 2P1D read P90 interactivity 413 tok/s/user under the roofline, 230 under step
  linear laws fitted on real records, and 225 on the real run; both simulations ranked
  one D DEP8 above two D DEP4.
- **Memory is a real start's.** Each side's KV pool is sized from the memory readings
  a real engine start of its configuration took, as under laws.

## What a run needs

| Input | Where the run reads it | Made by |
|---|---|---|
| the model's configuration, tokenizer, index and each shard's safetensors header | `--model` | `hf download` and `shard_headers` ([step 0](#0-set-up)) |
| the card's datasheet; the KV link across nodes | `--device` under `compass/cost/devices/`; `--network` under `compass/cost/networks/` | in the tree |
| the card's platform readings | the store, else the copy committed under [laws/platform_readings/](laws/platform_readings/) | `compass measure device` and `compass fit device` on two cards, as QUICKSTART's [Environment](QUICKSTART.md#environment) takes them |
| each instance configuration's memory readings | the store `--store` names | `compass measure memory` on its cards ([step 1](#1-memory-readings)) |
| the Mooncake Store's entry, where a prefill offloads to one | `--mooncake-store` | fitted from a 1P1D record of the pair, as [PD_CONFIG_SEARCH.md, step 3](PD_CONFIG_SEARCH.md#3-calibrate-each-side-pair-by-irsw4) does beside the pair's IRSW4 calibration (designed real 1P1D records of the pair, fitted by IRSW4's tools) |

`compass run --step-roofline <flags> --check <side> -- <ATOM args>` lists each input
its side lacks with the command that makes it, and exits 1 when one is. Apart from
that list and its exit status, it names each module the roofline leaves unclassified on
the model those arguments build or, with none, each other reason the roofline refuses
its steps for, such as a rate the platform does not state ([FAQ](#faq)).

## The worked case: DeepSeek-V4.1-Flash's P DEP4 and D DEP8

The sides are LLM-Booster#778's, from ROCm/ATOM's `recipes/DeepSeek-V4.1-Flash-PD.md`
at c256: a prefill DEP4 and a decode DEP8, each on MegaMoE with DSpark's five draft
tokens and an fp8 KV cache, the prefill offloading to a Mooncake Store. Both shapes run
an agentx client at 64 clients for 600 simulated seconds. Every block below is as it
ran on 2026-12-09, at the tree of this page (ATOM digest `691724f6a2d2`), in a container
of 64 cores of an AMD EPYC 9575F host on `rocm/atom-dev:nightly_202611240650`.

### 0. Set up

A container with no GPU device, started as USER_QUICKSTART's
[Environment](USER_QUICKSTART.md#environment) starts one, from the image
`scripts/compass/README.md` names ([The CPU gate container](README.md#the-cpu-gate-container)),
with the tree cloned as its [Set up](USER_QUICKSTART.md#set-up-once) clones it. Then, in
the container:

```bash
DATA=<data dir>
T=$DATA/ATOM
AIPERF_WHEEL=<the aiperf wheel>   # README.md: "The compass_harness tests need an agentx-harness wheel"
hf download deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 \
  --exclude '*.safetensors' --local-dir $DATA/DeepSeek-V4.1-Flash
PYTHONPATH=$T python3 -m compass.engines.atom.drive.shard_headers $DATA/DeepSeek-V4.1-Flash \
  --repo deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6
hf download semianalysisai/cc-traces-weka-062126 traces.jsonl --repo-type dataset \
  --revision 23f152f6f0f9399a85901b89a6458def0ef16729 --local-dir $DATA/cc-traces
/opt/venv/bin/python3 -m venv --system-site-packages $DATA/venv
echo 'import site; site.addsitedir("/opt/venv/lib/python3.12/site-packages")' \
  > $DATA/venv/lib/python3.12/site-packages/zz_opt_venv.pth
$DATA/venv/bin/pip install -q --no-deps $AIPERF_WHEEL -r $T/scripts/compass/cpu_gate_aiperf_deps.txt
rm -rf /tmp/ch_src && cp -r $T/compass_harness /tmp/ch_src
$DATA/venv/bin/pip install -q --no-deps --no-build-isolation /tmp/ch_src
```

- **The model** is its configuration, tokenizer, index, `encoding/` and each shard's
  header, 27 MB: `shard_headers` wrote the 48 headers in under 30 s. The memory
  readings are keyed by its `config.json`, `sha256:8be45ce0…`.
- **The traces** are cc-traces' full-length corpus, 1.8 GB, which `client.sh --agentx`
  replays; a server with a shorter context takes the 256k copy (`client.sh`'s header).
- **The client's Python** is the image's with the aiperf wheel and the tree's
  compass-harness: this image's `/opt/venv` holds no aiperf
  ([README.md](README.md#the-cpu-gate-container)).

In every shell that checks or runs, the sides' arguments and variables:

```bash
DATA=<data dir>
T=$DATA/ATOM
MODEL=$DATA/DeepSeek-V4.1-Flash
RUN=(--step-roofline --device mi355x --ptl disabled --network nic-400g
  --store $DATA/store --mooncake-store $DATA/mooncake_store.json)
ARGS=(--model $MODEL --trust-remote-code --kv-cache-dtype fp8 --block-size 16
  --gpu-memory-utilization 0.9 --max-num-seqs 128 --method dspark --num-speculative-tokens 5
  --spec-decode-acceptance-length 3.51 --dspark-config '{"confidence_schedule":false}'
  --state-checkpoint-interval-tokens 8192 --index-cache-dtype fp4 --attn-prefill-chunk-size 16384
  --cudagraph-mode FULL --level 3 --tool-call-parser dsml_v41 --disable-uvicorn-access-log
  --enable-dp-attention --enable-expert-parallel --moe-backend mega --all2all-backend high-throughput)
PREFILL=("${ARGS[@]}" --tensor-parallel-size 4 --max-num-batched-tokens 16384
  --cudagraph-capture-sizes "[1,2,4,8,16,24,32,48,64,96,128]"
  --dp-load-balance share_cache --long-prefill-token-threshold 8192)
DECODE=("${ARGS[@]}" --tensor-parallel-size 8 --max-num-batched-tokens 1024
  --cudagraph-capture-sizes "[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64,96,128]"
  --dp-load-balance least_requests)
ROUTER=(--backend atom --disable-health-check --disable-circuit-breaker --disable-retries)
export HSA_ENABLE_IPC_MODE_LEGACY=1 ATOM_DISABLE_MMAP=true ATOM_MONO_ENABLE=1 ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 \
  MORI_SHMEM_HEAP_SIZE=17179869184 PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN ATOM_ENABLE_PREFILL_DELAYER=0 \
  ATOM_PROMPT_IDS_B64=1 AITER_LOG_LEVEL=WARNING
STORE_CFG='{"mooncake_store.local_hostname":"127.0.0.1","mooncake_store.protocol":"rdma","mooncake_store.master":"127.0.0.1:30470","mooncake_store.metadata":"http://127.0.0.1:30471/metadata","mooncake_store.owner_rdma_devices":"rdma7"}'
export PREFILL_ENV="OFFLOAD_LOAD_WORKERS=1 ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 ATOM_DP_IDLE_WHEN_BLOCKED=1 ATOM_KV_OFFLOAD=mooncake_store ATOM_KV_OFFLOAD_EXTRA_CONFIG=$STORE_CFG"
export MODEL TRACES=$DATA/cc-traces/traces.jsonl HARNESS_PYTHON=$DATA/venv/bin/python ATOMESH=$DATA/atomesh
compass() { $T/scripts/compass/compass "$@"; }
cd /
```

- **`RUN`** is `compass run`'s flags: `--step-roofline` with no `--step-linear` or
  `--host-laws` prices every step by the roofline alone. `--network nic-400g` prices
  the KV link across nodes, an assumed one (50 GB/s, 5 us).
- **Each side's arguments** are the recipe's, less what `deploy.sh` owns: the host,
  ports, data-parallel addresses and `--kv-transfer-config`.
- **The shell's variables** are both sides'; `PREFILL_ENV` holds the prefill's own,
  the Store's among them, on one line: `deploy.sh` reads its first line alone.

### 1. Memory readings

A roofline run sizes each side's KV pool from that side's memory readings, which a real
start of its configuration takes on the target's cards: `compass measure memory`, the
command step 2's check prints with `--gpu G --out D` left for you. P DEP4 takes four
cards, D DEP8 eight. On 2026-12-03 the readings of the same two shapes, at the recipe's
c512 settings, took about 7 and 8 minutes, started side by side on two nodes
(`/share_nfs/xingjche/c512opt/runsL/recL1_c512_c/readings/`). On pit2, take the cards
under a `gpool` lease and release it when the readings are published.

A store holding no platform readings is read with the copy committed for `--device`,
and every entry is looked up at that copy's stack. Readings taken under another stack
need the target's platform readings in the same store first, as ADVICE.md's
[Before the first search](ADVICE.md#before-the-first-search) says.

**The worked case's readings are placeholders.** No cards were free on the
functional-test node for this page, so `$DATA/store` holds #4547's two entries,
round numbers each stating `assumed`, `a CPU smoke's placeholder (#4547): no start of
this configuration was measured`. The KV pools below are sized from them, not from a
start.

The prefill's Store entry, `$DATA/mooncake_store.json`, is #4368's placeholder too:
assumed laws for the Store's lookups and copies, fields matched to the deployment, and
256 GiB, as the recipe's c256 Store mounts:

```json
{"lookup_s": [0.0002, 1e-06], "store_s": [0.0005, 0.0002], "load_s": [0.0005, 0.0002],
 "protocol": "rdma", "chunk_tokens": 256, "chunk_bytes": 381440, "world": 1,
 "save_slots": 697, "load_slots": 2788, "save_workers": 1, "load_workers": 1,
 "master": ["--rpc_port=30470", "--enable_http_metadata_server=true",
  "--http_metadata_server_host=127.0.0.1", "--http_metadata_server_port=30471",
  "--metrics_port=30472", "--rpc_thread_num=16"],
 "capacity_bytes": 274877906944}
```

### 2. Check each side

Each check builds its side's model on the meta device and resolves every input, in
about 25 s:

```bash
compass run "${RUN[@]}" --check prefill -- "${PREFILL[@]}"
compass run "${RUN[@]}" --check decode -- "${DECODE[@]}"
```

With the store empty, after ATOM's own log lines, each prints the readings it lacks and
the command that takes them, and exits 1 (the key and the arguments cut here):

```
lacking memory readings: missing
  refused: resolution names its answer: no entry for memory_readings(model='sha256:8be45ce0…', dp=4, …, software_stack='rocm 7.2.4 / aiter 41d4d8d7e / rccl 2.27.7', …). nothing is published at …
  made by: OFFLOAD_LOAD_WORKERS=1 … ATOM_KV_OFFLOAD=mooncake_store ATOM_KV_OFFLOAD_EXTRA_CONFIG='{…}' compass measure memory --gpu G --out D --store <data dir>/store -- --model … --tensor-parallel-size 4 … --kv-transfer-config '{"kv_role": "kv_producer", "kv_connector": "mooncake"}'
```

The decode side's reads the same at `dp=8`, with no variables before `compass` and
`"kv_role": "kv_consumer"`. With the readings in the store, each prints

```
nothing lacking: every input the run reads resolves and holds
```

and exits 0. No line names an unclassified module: the roofline prices every module of
both sides' builds.

### 3. One case: 1P1D

`deploy.sh run` starts each side as a `compass run` on one simulated clock, and the
router between them; `client.sh` replays the agentx scenario at 64 clients for 600
simulated seconds, then stops the deployment. It took 50 minutes on a host other jobs
loaded, 1009 simulated seconds, warmup included, in 2720 wall seconds:

```bash
OUT=$DATA/1p1d-c64
$T/scripts/compass/deploy.sh $OUT run --kv-over-network "${RUN[@]}" \
  --prefill -- "${PREFILL[@]}" \
  --decode -- "${DECODE[@]}" \
  --router -- "${ROUTER[@]}" > $OUT.log 2>&1 &
DEPLOY=$!
until [ -s $OUT/server.json ]; do kill -0 $DEPLOY || break; sleep 5; done
$T/scripts/compass/client.sh $OUT --agentx --concurrency 64 --duration 600 --stop
wait $DEPLOY; echo "deploy.sh exit $?"
```

- **`--kv-over-network`** prices the KV link on `--network`'s, as the real pair spans
  two nodes, while both sides run here.
- **The router's flags** switch its wall-clock detectors off, which a simulated router
  needs (`deploy.sh`'s header).
- **The Store**: the prefill's `ATOM_KV_OFFLOAD=mooncake_store` and `--mooncake-store`
  start LP `mooncake_store`, a Store holding no bytes, priced by the entry's laws.

It ends `deploy.sh exit 0` once the deployment has written its report.

A single server is one `compass run --step-roofline <flags> --out OUT -- <ATOM args>`,
started in the background, its client `client.sh OUT ...` as above.

### 4. xPyD: 2P1D

Each `--prefill` or `--decode` is one more instance of that side, with the same
arguments. Above one instance a side, the router chooses among them and runs as LP
`router`, from the binary `ATOMESH` names, built from the tree's `atom/mesh` as
ADVICE.md's [xPyD section](ADVICE.md#xpyd-x-prefill-and-y-decode-instances) builds it.
Beside step 3's run it took 55 minutes, 972 simulated seconds in 2986 wall seconds:

```bash
OUT=$DATA/2p1d-c64
$T/scripts/compass/deploy.sh $OUT run --kv-over-network "${RUN[@]}" \
  --prefill -- "${PREFILL[@]}" --prefill -- "${PREFILL[@]}" \
  --decode -- "${DECODE[@]}" \
  --router -- "${ROUTER[@]}" > $OUT.log 2>&1 &
DEPLOY=$!
until [ -s $OUT/server.json ]; do kill -0 $DEPLOY || break; sleep 5; done
$T/scripts/compass/client.sh $OUT --agentx --concurrency 64 --duration 600 --stop
wait $DEPLOY; echo "deploy.sh exit $?"
```

With no host laws the router's hop takes the floor, half of it into LP `router`
([#4540](https://github.com/jgong5/ATOM/issues/4540)). The instances write `prefill0/`
and `prefill1/` in place of `prefill/`, and the Store, which both prefills share,
starts from `prefill0`'s frontend.

### 5. Read the report

Open `$OUT/report.html` in a browser: the run, with each side's arguments and the
machine spec; the workload; the headline metrics; trust; and each request's split into
queue, prefill, KV transfer and decode. Two of its rows misread a roofline-alone run on
a Store: the run's backend reads `no backend stated`, and the split's LMCache tokens
stored read negative ([#4588](https://github.com/jgong5/ATOM/issues/4588)). Its figures
come from files in `$OUT`, and two commands print the ones a comparison needs. The headline metrics are InferenceX's, as
`compass advice` shows them ([19_adoption.md, D111](../../atom/compass/design/19_adoption.md#d111-results-the-frontier-the-recommendation-the-runner-up)):

```bash
PYTHONPATH=$T python3 -c 'import sys; from compass.tools.report import curves; print(curves.metrics(sys.argv[1], simulated=True))' $OUT
python3 - $OUT/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
schedule = s["schedule"]
print("coverage report:", s["coverage_report"], "| refused steps:", schedule["refusals"]["count"], "of", schedule["refusals"]["steps"])
print("seconds by method:", {k: round(v["fraction_of_predicted_seconds"], 3) for k, v in schedule["seconds_by_method"].items() if v["steps"]})
print("treatments:", schedule["treatments"])
print("uncharged host terms:", s["uncharged_host_terms"])
print("unmeasured hops:", s["unmeasured_hops"])
PY
```

For `$DATA/1p1d-c64`:

```
{'concurrency': 64, 'throughput per GPU': 37959.42854581411, 'p90 interactivity': 530.0559388263274, 'p90 E2E-normalized interactivity': 308.4904797152064, 'p90 TTFT': 0.42323985319999985, 'median TPOT': 0.0015867639874155453, 'GPU hit rate': 0.7257837302513365, 'CPU hit rate': 0.05939560455917106}
coverage report: False | refused steps: 0 of 1255304
seconds by method: {'analytical': 0.594, 'declared': 0.406}
treatments: {'idle DP group dummy': 150836}
uncharged host terms: ['http_intake', 'relay', 'tokenizer']
unmeasured hops: ['admission_s', 'decode_hops.ipc_out_s', 'decode_hops.ipc_s', 'decode_hops.stream_s', 'ipc_out_s', 'ipc_s', 'kv_write_req_s', 'router_s']
```

For `$DATA/2p1d-c64`:

```
{'concurrency': 64, 'throughput per GPU': 28797.738286074364, 'p90 interactivity': 537.0258544155568, 'p90 E2E-normalized interactivity': 363.9088321850252, 'p90 TTFT': 0.285670139, 'median TPOT': 0.0015923026067415729, 'GPU hit rate': 0.7460925170874391, 'CPU hit rate': 0.04175623117561323}
coverage report: False | refused steps: 0 of 1299008
seconds by method: {'analytical': 0.598, 'declared': 0.402}
treatments: {'idle DP group dummy': 192560}
uncharged host terms: ['http_intake', 'relay', 'tokenizer']
unmeasured hops: ['admission_s', 'decode_hops.ipc_out_s', 'decode_hops.ipc_s', 'decode_hops.stream_s', 'ipc_out_s', 'ipc_s', 'kv_write_req_s', 'router_s']
```

- **The headline**: throughput per GPU counts the input and output tokens, cache hits
  included, over every GPU of the deployment, 12 for 1P1D and 16 for 2P1D. The second
  prefill cuts P90 TTFT from 0.423 to 0.286 s and costs a quarter of throughput per
  GPU; P90 interactivity, which the one decode sets, moves 1.3%.
- **Both read high.** The roofline prices a lower bound on each step's device time and
  no host time ([10_analytical_laws.md, D67.1](../../atom/compass/design/10_analytical_laws.md#d671-the-accuracy-goal-for-the-analytical-method)),
  so throughput and interactivity sit above what the shapes serve. Compare the two
  points with each other, not with a real run.
- **`seconds by method`**: `analytical` from the datasheet and probed peaks; `declared`
  is the MoE's and the LM head's terms, whose collectives read the intra-node topology
  the datasheet assumes (`compass/cost/devices/mi355x.json`). No step was refused, so
  neither run is a coverage report.
- **`treatments`**: the steps an idle prefill group ran as its dummy forward
  ([#4501](https://github.com/jgong5/ATOM/issues/4501)).
- **Memory.** Each engine's `$OUT/lp-engine-<P or D>.dp<rank>.json` holds its memory
  terms. Under `memory.readings`, the weights and buffers are `analytical`, from the
  model's build; every term the readings give is `declared`, with their `assumed`
  note, as step 1 says.

### 6. A search

A space file names the step roofline with `"backend": "step_roofline"`, and `compass
advice` then checks and simulates its candidates on readings alone. Everything
else is ADVICE.md's: the fields and the rules that copy a recipe into blocks
([step 1](ADVICE.md#1-fill-the-space-file)), what changes under the roofline
([A search on the step roofline alone](ADVICE.md#a-search-on-the-step-roofline-alone)),
and the results ([step 4](ADVICE.md#4-read-the-results)). The worked case's space file,
`$DATA/space.json`, holds steps 0 to 2's inputs and the two shapes as one dimension.
Its `common` block holds the recipe line as its `basis`,
`ROCm/ATOM recipes/DeepSeek-V4.1-Flash-PD.md, c256: P DEP4, D DEP8, MegaMoE (#778's sides)`,
and the sides as step 0 sets them: `ARGS` less `--model` as its `args`, the shell's
variables as its `env`, the Store's entry as its `mooncake_store`, and each side's own
arguments and `PREFILL_ENV` in its `prefill` and `decode` blocks.
The rest, as written (`<data dir>` for the path):

```json
{
 "model": "<data dir>/DeepSeek-V4.1-Flash",
 "machine": {"device": "mi355x", "ptl": "disabled", "network": "nic-400g"},
 "store": "<data dir>/store",
 "backend": "step_roofline",
 "workload": {"traces": "<data dir>/cc-traces/traces.jsonl", "select": "agentx",
  "concurrency": [64], "duration_s": 600},
 "slo": {},
 "dimensions": {"shape": {"1p1d": {"deployment": "1p1d"}, "2p1d": {"deployment": "2p1d"}}}
}
```

```bash
compass advice $DATA/space.json $DATA/search
```

It ran both points at once and took 36 minutes. After ATOM's own log lines, the check,
one candidate shown (`2p1d` prints the same verdicts, with `ranks: 2p1d-c64 16`):

```
the reuse check at 9a1d55e0105a8b8f296aca1e4140228360a288a1 (origin/feature/atomcompass_new), ATOM digest 691724f6a2d2a2d97f9443c4870917e3b129cbf70c2c7a4202852d03db2c320d: verdicts in <data dir>/search/reuse.json
1p1d: 1p1d, ROCm/ATOM recipes/DeepSeek-V4.1-Flash-PD.md, c256: P DEP4, D DEP8, MegaMoE (#778's sides)
  looked up in <data dir>/store
  roofline prefill: classified: the step roofline classifies every module of the model it builds
  roofline decode: classified: the step roofline classifies every module of the model it builds
  readings prefill: reuse: at their key in <data dir>/store
  readings decode: reuse: at their key in <data dir>/store
  state: searchable, 1 of 1 points searchable
  ranks: 1p1d-c64 12
```

Then the results, the table's columns as ADVICE.md's
[step 4](ADVICE.md#4-read-the-results) names them:

```
1p1d | 64 | 37959.4 | 1555.5 | 530.06 | 308.49 | 0.423 | 3.274 | met | yes | ungraded | analytical 59.4%, declared 40.6% | 0.0% | - | 1p1d | --backend atom --disable-health-check --disable-circuit-breaker --disable-retries | prefill 64, covered unknown; decode 64, covered unknown | -
2p1d | 64 | 28797.7 | 1175.5 | 537.03 | 363.91 | 0.286 | 3.227 | met | yes | ungraded | analytical 59.8%, declared 40.2% | 0.0% | - | 2p1d | --backend atom --disable-health-check --disable-circuit-breaker --disable-retries | prefill 32, covered unknown; decode 64, covered unknown | -
```

Each point's metrics are steps 3 and 4's: the search starts the same deployments with
the same arguments. With no SLO both meet it and both are on the frontier: 1P1D has
the more throughput per GPU, 2P1D the lower P90 TTFT. A P90 TTFT bound between 0.286
and 0.423 s would mark 1P1D `p90 TTFT 0.423 s over` the bound and leave 2P1D `met`;
which to deploy is the user's choice. `covered unknown` says no
calibration states a covered load, which under the roofline none does.

## Beside the 2026-12-04 experiment

On 2026-12-04 the team priced the same two shapes by the step roofline alone, by hand,
as cases 3 and 7 of a 56-point search, before a space file could name the backend
(`/share_nfs/xingjche/dsv41roof`, its points in `summary/g08.jsonl` as `k3_c64` and
`k7_c64`). Its metrics are InferenceX's as its `bin/summ.py` computes them, throughput
over aiperf's benchmark window:

| Shape | Run | Window | Throughput per GPU (tok/s) | P90 interactivity | P90 E2E-normalized | P90 TTFT (s) | P90 E2E (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1P1D | this page | 600 s | 37,959 | 530.1 | 308.5 | 0.423 | 3.274 |
| 1P1D | 2026-12-04, case 3 | 3600 s | 45,480 | 558.7 | 234.5 | 0.346 | 3.669 |
| 2P1D | this page | 600 s | 28,798 | 537.0 | 363.9 | 0.286 | 3.227 |
| 2P1D | 2026-12-04, case 7 | 3600 s | 34,077 | 558.5 | 280.9 | 0.259 | 3.634 |

Both order the shapes alike: the second prefill costs a quarter of throughput per GPU
(24% here, 25% there), lowers P90 TTFT, and leaves the decode's interactivity where it
was. Their figures differ by what differs between the runs:

- **The window**: 600 s here, 3600 s there.
- **The tree**: the experiment's was the recipe's ATOM with this branch merged and a
  MegaMoE price of its own, at A4W4 activations; this tree prices MegaMoE by
  [#4547](https://github.com/jgong5/ATOM/issues/4547), at the activations
  `MegaMxfp4MoEMethod.mega_quant` names.
- **The inputs**: the experiment's readings were measured at the recipe's aiter builds,
  and its KV link and Store entry fitted from a real c512 record
  (`/share_nfs/xingjche/c512opt/fitsL/recL1_c512_c/`); this page's are step 1's
  placeholders and `nic-400g`.

## FAQ

| Symptom | Cause | What to do |
|---|---|---|
| a check prints `the step roofline refuses each step it is asked for, leaving these modules unclassified: <class> at <module> (<why>)` | the roofline has no form for that module (`compass/engines/atom/run/modules.py`), so a run refuses every step and is a coverage report | look its issue up by the class name, `gh issue list --repo jgong5/ATOM --state all --search '<class> unclassified'`, or in titles scoped `compass(run.modules)`: a closed one names the commit that prices it, so run a tree that holds it; an open one is the work in flight; with none, open one quoting the line, the model and its arguments |
| a check prints `the step roofline refuses steps it is asked for: <kind> reads device.compute.<format>_flops, device.compute.derate.<format>, which the machine spec does not state` | the model multiplies matrices in that format and the platform states no rate for it: its datasheet gives no peak, or its readings no measured rate; a run refuses every step that uses it | give the platform the rate; no module needs classifying: the peak, with its source, in the card's datasheet under `compass/cost/devices/`, the measured rate by `compass measure device` and `compass fit device`. Where the card does not run that format, take another card or another quantization of the model |
| a check prints `lacking memory readings: stale (ATOM src)`, `recorded '<digest>', this run reads '<digest>'` | the store's readings were taken by a start of another ATOM tree, which can reserve memory otherwise | take them again at this tree, into the new store its `made by:` line names, `cal@<digest>/store` in the current directory, and name that store in `RUN` |
| a 2P1D or 1P2D start refuses `router_in_s is 6.103515625e-05 and router_s 6.103515625e-05; each hop through the router LP needs a positive lookahead, so 0 < router_in_s < router_s` | a tree before [#4540](https://github.com/jgong5/ATOM/issues/4540): with no host laws, the hop into LP `router` took the router's whole floor | a tree that holds #4540 |
| `deploy: the prefill instance exited before it answered`, its `server.log` ending `this deployment offloads no KV to a Mooncake Store and the run file has a mooncake_store entry` | `PREFILL_ENV` written over several lines, of which `deploy.sh` reads the first alone ([#4587](https://github.com/jgong5/ATOM/issues/4587)), so `ATOM_KV_OFFLOAD` never reached the prefill | `PREFILL_ENV` on one line, as step 0 writes it |
| a 2P1D start refuses `deploy: router binary ... router source at .../atom/mesh: it differs from the tree's` | `ATOMESH` names a router built from other source, such as the image's `/usr/local/bin/atomesh` | build it from the tree and export it ([step 4](#4-xpyd-2p1d)) |

ADVICE.md's [Traps](ADVICE.md#traps) list the refusals a search meets.

## Limits

- **Placeholder inputs in the worked case**: its memory readings and Store entry, and
  the `nic-400g` link, are assumed (step 1). Its numbers rank its two shapes; they size
  no real deployment.
- **Beside idle data-parallel ranks**, a MoE step routes too few distinct tokens, so a
  lightly loaded D DEP8 prices its MoE low
  ([#4568](https://github.com/jgong5/ATOM/issues/4568)): at 64 clients, 0.690 ms a
  step against 1.054 ms once fixed, as [#4547](https://github.com/jgong5/ATOM/issues/4547)
  measured.
- **No host time and no hop above its floor**, by design: a shape whose cost is on the
  host, such as many small decode steps, reads faster than it runs.
- **A shape the model refuses**, such as DeepSeek-V4.1's pipeline parallel, is
  refused here as under laws (PD_CONFIG_SEARCH.md's
  [FAQ](PD_CONFIG_SEARCH.md#faq-refusals-and-hangs)).
