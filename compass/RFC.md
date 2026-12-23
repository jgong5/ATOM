# RFC: Compass, a performance simulator for LLM serving, in ATOM

This RFC asks ATOM's maintainers to accept Compass into the ATOM repository, in
stages, as a top-level `compass/` package. It describes the problem, the package's
layers and interfaces, the evidence so far, and the pull requests that would make up
the first stage.

Code is described at
[`99e0bf6b33`](https://github.com/jgong5/ATOM/tree/99e0bf6b330d4958afc308bacc3cb7f8de666d08)
of the development branch, in the public fork `jgong5/ATOM`. Every line count below is
taken there.

## The problem

Someone who plans to serve a model has to answer a question before there is hardware to
answer it on: for this model, this parallelism and this workload, what latency and
throughput will the server give, and does it fit in memory? The same question returns
for every scheduler change, every new device and every candidate deployment.

Measuring is the reliable answer, and it needs the GPUs, the weights and hours of runs
for each candidate. A formula is cheap, but serving latency is not a formula. It comes
out of queueing, batching, prefix-cache hits, chunked prefill and data-parallel
dispatch, which the engine's own scheduler decides one step at a time.

Compass keeps the engine and replaces the forward pass. The HTTP server, tokenizer,
scheduler, block manager and message passing are the engine's real code. The model is
built on PyTorch's meta device, so no weights are read and no GPU is touched. A cost
model says how long each step would have taken, and a virtual clock moves by that much.
What comes out is what a load generator reports from a real server: TTFT, TPOT,
throughput, and the steps the engine scheduled.

What a run answers, and how far to trust it:

- **Capacity.** The KV pool is sized by the engine's own arithmetic, from memory
  readings that are measured or stated as assumed.
- **Scheduling.** The engine makes its own decisions, on the times the cost model gives
  it. A scheduler change needs no change to the simulator to be tried.
- **Latency and throughput.** These are only as good as the price of a step. Stage 1
  prices steps by a roofline, which is optimistic. Stages 3 and 4 add prices fitted to
  measurements.
- **Repeatability.** Two runs of one run file schedule the same steps at the same
  virtual times. The acceptance scripts compare the digests of the two step tables.

A simulated run produces no meaningful text. Output tokens are placeholders, and the
workload fixes how many each request generates.

### How a step runs

Each process that takes part in serving is a logical process with its own clock: the
traffic generator, the frontend, each engine. A clock authority grants time to them, in
the manner of a conservative parallel discrete-event simulation. A process that waits
for a message or a deadline is granted the time of whichever comes first, and never a
time at which an earlier message could still reach it.

```mermaid
sequenceDiagram
    participant T as "traffic (aiperf)"
    participant F as "engine frontend"
    participant E as "engine core and scheduler"
    participant B as "cost backend"
    participant A as "clock authority"
    T->>F: "HTTP request, stamped with its virtual arrival"
    F->>E: "request over the engine's own channel"
    E->>E: "the real scheduler forms a batch"
    E->>B: "price(BatchView)"
    B-->>E: "StepCost"
    E->>A: "advance my clock by the step's seconds"
    A-->>E: "granted"
    E-->>F: "output tokens at the step's end"
    F-->>T: "streamed response"
```

## The layers and their contracts

`compass/` has five layers. A module may import its own layer and the ones below it.

```mermaid
flowchart TB
    L4["L4 compass.tools: CLI, tools, clock scan"] --> L3
    L3["L3 compass.engines: atom, vllm, sglang"] --> L2
    L2["L2 compass.pricing: roofline, step, op"] --> L1
    L1["L1 compass.cost: backend interface, work, devices, memory, artifacts"] --> L0
    L0["L0 compass.core: virtual clock, transport, event loop, step table"]
```

| Layer | What it promises the layer above |
|---|---|
| L0 `compass.core` | A process that uses `LPRuntime` for its clock, sockets and event loop runs on virtual time. L0 knows channels and logical processes, and no engine, model or device. |
| L1 `compass.cost` | `CostBackend.price(BatchView)` gives a `StepCost` with its breakdown, or refuses by name. A backend with no basis for a step never substitutes a number. Device and memory data are files, and each value states where it comes from. |
| L2 `compass.pricing` | Each subpackage is one way to price a step, registered under the run-file key that selects it. |
| L3 `compass.engines` | Each subpackage gives Compass what it must know of one engine, as an `EngineAdapter`. Only `compass.engines.atom` imports `atom`. |
| L4 `compass.tools` | The commands. A tool that has to run ATOM keeps its ATOM part in `compass.engines.atom`. |

`compass_harness`, which drives the aiperf load generator on the virtual clock, is a
separate distribution. It depends on Compass and aiperf, so Compass itself does not
depend on aiperf.

The rules are import-linter contracts in the root `pyproject.toml`, and
`tests/compass/test_layers.py` runs them. They hold with no list of ignored imports:

| Contract | Rule |
|---|---|
| `compass-layers` | Imports go down the layers only, chains included. |
| `compass-no-atom` | `compass.core`, `compass.cost`, `compass.pricing` and `compass.tools` do not import `atom` directly. |
| `compass-pricing-independent` | The pricing subpackages do not import each other. |
| `compass-engines-independent` | The engine adapters do not import each other. |
| `compass-tools-acyclic` | No import cycle among the modules and subpackages of `compass.tools`. |
| `compass-drive-not-validate` | ATOM's run driver does not import its validation code. |

The second contract allows indirect chains because the command line reaches ATOM through
ATOM's adapter on purpose. For the lower layers the first contract closes that path.

`scripts/compass/acceptance/standalone.sh` checks the same boundary from outside. It
installs the `compass` distribution into an empty environment without ATOM, and imports
every module of L0, L1 and L2. The distribution is named `compass-sim`, because
`compass` on PyPI is an unrelated project.

## The extension points

New prices, new model behaviour and new observers each have one place to go. None of
them needs a change in L0.

**Cost backends.** `compass/cost/registry.py` maps a run-file key to a builder, which
takes the key's value and the `Deployment` and returns a `CostBackend`. A pricing
package registers its builders on import, and `build_backend` is the one function that
builds what a run file names. The run file can put the roofline below a fitted backend,
so that it prices the steps the fitted one refuses. The registry is a plain dictionary.
Discovery through package entry points can follow when a backend outside the tree needs it.

**Step feature providers.** Some engines do more in a step than the batch shows: a
fused decode kernel serves some shapes, or a step splits into two micro-batches. A
`FeatureProvider` (`compass/cost/features.py`) names such features for one engine and
model architecture. It has a pair of methods: `observe` reads the features off a real
step, and `predict` states them for a simulated one. The default provider declares
nothing, and the vLLM and SGLang adapters use it for every model.

**Lifecycle observers.** `LPRuntime.observe(event, fn)` calls `fn` when a logical process
starts, before each step, and before it hands in its results. ATOM's Prometheus sampler
is one such observer. An observer that raises fails the run.

## The engine adapter interface

An adapter is one frozen dataclass, `EngineAdapter` in `compass/engines/__init__.py`. An
adapter that leaves out a required field cannot be constructed.

| Field | What the adapter supplies |
|---|---|
| `topology` | From the run file, the engine's logical processes and the channels between them. |
| `clock_modules` | The engine modules that read a clock or open a socket, and which of their globals to rebind. |
| `project` | From a scheduled batch, a `BatchView` with one row a request. |
| `walk` | From a model built on the meta device, the `Module` descriptions to price. |
| `features` | The step feature providers, by model architecture. |
| `metrics` | Optional: the sampler of the engine's metric series. |
| `kv_connector` | Optional: the simulated KV connector, used from stage 2 on. |

The interface has two companions that are not fields.

- **The clock hooks.** `compass.core.hooks.install` rebinds the listed globals when a
  simulated process starts, and does nothing in a real one. The scan
  `python -m compass.tools.clock_scan <package> --adapter <engine>` reads the engine's
  source and reports each real clock read that no hook or reviewed exception covers.
- **The simulated runner.** Each engine has its own way to replace the object that runs
  the model, so Compass uses the engine's way. The runner builds the model on the meta
  device, sizes the KV pool from the run's memory readings, returns output of the right
  shape, and charges the backend's seconds to the clock once a step.

### The evidence: three engines

| | ATOM | vLLM v0.35.0 | SGLang v1.0.0 |
|---|---|---|---|
| How Compass loads | calls in ATOM's source | vLLM's plugin entry points | SGLang's plugin entry points and hook registry |
| How the runner is replaced | `runner_qualname` | `--worker-cls` | the plugin replaces `Scheduler.init_tp_model_worker` |
| Python lines in the adapter | see stage 1 below | 1,189 | 1,261 |
| Changes to the engine's source | yes, listed in the hook map | none | none |
| Every hook and its reason | [ATOM hook map](engines/atom/HOOKS.md) | [vLLM hook map](engines/vllm/HOOKS.md) | [SGLang hook map](engines/sglang/HOOKS.md) |

vLLM and SGLang need no source change: every hook goes in through a plugin group, an
argument, a module global or a class attribute. ATOM keeps explicit calls where a hook
carries more than a clock read, such as the engine's idle point.

The vLLM and SGLang adapters share one model walk. It matches the engine's layer classes
and no model class, so a dense decoder built from those layers needs no code of its own.
A layer it does not know stops the run and is named.

These two adapters are a minimum, written to test the interface. They cover Qwen3-8B,
online serving on one instance, at tensor parallel 1 and 2 and at data parallel 2, with
the engine's defaults and the step roofline. They refuse pipeline parallelism and
speculative decoding, and vLLM's refuses CUDA graphs. Mixture-of-experts models and
quantization are outside their scope. Prefill-decode disaggregation on both, with one
prefill and one decode instance, is planned and not done.

### Runs without a GPU

[`mvp.sh`](../scripts/compass/acceptance/README.md) serves Qwen3-8B on each engine in its
released ROCm image with no GPU device. It replays agentic coding traces through aiperf at
concurrency 1 for 60 virtual seconds, twice, and compares the two step tables. It also
counts the clock reads the hooks miss.

The six results, recorded at commit `3a4fd14a3` of the fork:

| Engine | Width | Exit code | Step tables equal | Unhooked clock reads | Requests |
|---|---|---|---|---|---|
| vLLM | TP1 | 0 | yes | 0 | 8 |
| vLLM | TP2 | 0 | yes | 0 | 10 |
| vLLM | DP2 | 0 | yes | 0 | 8 |
| SGLang | TP1 | 0 | yes | 0 | 8 |
| SGLang | TP2 | 0 | yes | 0 | 10 |
| SGLang | DP2 | 0 | yes | 0 | 8 |

The SGLang DP2 row is a second attempt. The first one exited 131 after its first serve had
written the same step table: SGLang's subprocess watchdog raced the server's shutdown. That
race is fixed.

### The same runs beside real servers

[`mvp_compare.sh`](../scripts/compass/acceptance/README.md) then serves the same model with
the same flags and traces on real MI308X GPUs, with Compass uninstalled. The six results,
recorded at commit `6bfde1789` of the fork. Each cell is simulated / real:

| Engine | Width | TTFT p90, ms | TPOT p90, ms | Requests/s | Output tokens/s | Requests finished |
|---|---|---|---|---|---|---|
| vLLM | TP1 | 4145 / 23030 | 7.046 / 20.21 | 0.1202 / 0.0656 | 86.74 / 15.37 | 8 / 4 |
| vLLM | TP2 | 1442 / 10740 | 4.155 / 26.77 | 0.1667 / 0.08276 | 110.8 / 20.79 | 10 / 5 |
| vLLM | DP2 | 9719 / 35360 | 7.046 / 28.23 | 0.1022 / 0.03475 | 73.8 / 7.876 | 8 / 3 |
| SGLang | TP1 | 4150 / 10640 | 7.036 / 17.43 | 0.1202 / 0.09945 | 86.75 / 25.79 | 8 / 6 |
| SGLang | TP2 | 1300 / 5184 | 4.049 / 11.18 | 0.1667 / 0.07778 | 110.8 / 23.12 | 10 / 7 |
| SGLang | DP2 | 9726 / 20580 | 7.036 / 17.18 | 0.1023 / 0.06103 | 73.81 / 14.3 | 8 / 4 |

**These numbers do not show that Compass predicts vLLM or SGLang. They show that it does
not yet.** The real TTFT p90 is 2.1 to 7.4 times the simulated one, and the real TPOT p90 is
2.4 to 6.4 times. The comparison was run to report the gap, and no error bound was set for
it. What a reader should know about the gap:

- The roofline counts the least work a step needs, at rates the device can attain. The run
  file states no host time. A gap in this direction is expected, and its parts have not
  been measured.
- Neither engine was calibrated. The share of its peak rates that MI308X attains is taken
  from MI355X's readings, and the KV pool is sized from ATOM's readings at TP1. Both are
  stated as assumed in the run.
- The two sides finish different sets of requests in 60 seconds, so the percentiles and
  the throughput cover different turns of the traces.
- The SGLang TP1 row is a rerun on a warm server. The first run finished one request, with
  a TTFT of 66890 ms, because that request waited 60.2 s for a kernel build. The other
  rows were not rerun warm.
- Both sides read a model configuration with Qwen's YaRN rope at factor 8, because the
  traces outgrow the 40960 tokens the stock configuration covers.

What the runs do support is the interface. Three engines with different process layouts,
schedulers and plugin mechanisms run on one core, one cost interface and one device
description, and two of them run unmodified.

## Stages

Stages 1 to 4 would go upstream in this order, and each is useful by itself. The
Metrics stage depends on stage 1 only, so it can go beside stages 2 to 4.

| Stage | What it adds | Where it lives today |
|---|---|---|
| 1. Core and step roofline | The virtual clock, the cost interface, the step roofline and ATOM's adapter: one ATOM instance, with tensor, data, expert and pipeline parallelism. Needs no GPU. | the cut below |
| 2. Disaggregation and KV offload | Prefill-decode deployments behind the router, KV transfer over a priced network, and the KV offload tiers. | `compass/engines/atom/kv`, `compass/cost/networks` |
| 3. Step-level measured prices | A recorder on real runs, step prices and host times fitted to the records, and the tools that measure, fit and grade them. | `compass/pricing/step`, `compass/engines/atom/bench`, `fit`, `validate` |
| 4. Op-level prices | A step's operators captured without a device, each priced from measurements of that operator. Work counting that differs by vendor arrives here. | `compass/pricing/op`, `compass/engines/atom/capture` |
| Metrics | The engine's Prometheus series sampled on the virtual clock. | `compass/engines/atom/run/metrics.py`, `compass/tools/report` |

Devices are data in every stage. A device is a JSON file with a vendor, an architecture,
memory, compute rates and links, and the origin of each value. An NVIDIA H100 file built
from its datasheet prices an ATOM run today (`roofline_nogpu.sh --device h100`). ATOM then
still builds its model for `gfx942`, so the run is ATOM's step at H100 rates.

## Stage 1 as pull requests

Stage 1 is cut into five pull requests, each on top of the one before. Each brings its own
tests and passes them without the later ones.

| Pull request | Code lines | Test lines |
|---|---|---|
| 1. The core | 10,900 | 4,800 |
| 2. The cost interface, the step roofline and device data | 6,800 | 5,800 |
| 3. The memory model, the artifact store and `measure device` | 7,600 | 4,900 |
| 4. The ATOM adapter | 16,800 | 36,800 |
| 5. Serving end to end and `measure memory` | 7,800 | 21,600 |
| **Total** | **49,900** | **73,900** |

These are large pull requests, the fourth most of all. It does not split along a file
boundary: the adapter's `run/` and `runner/` packages import each other.

**How the files were assigned.** A script read the imports of every stage-1 file at the
commit above: at the top level, inside functions, by module name in a string, and in the
tests' fixtures and helpers. Each file goes to the first pull request that holds everything
it needs, and no file is in two of them. A test that starts an ATOM process therefore comes
with the adapter or with serving, even where its subject is the clock or the roofline. That
is why the first two have few tests for their size.

**How the cut was checked.** We made the cut with a script and built five trees: ATOM's main
at `cb55b491b` with the first pull request, then with the first two, and so on. In each
tree we ran the test files that its last pull request brings, each in a process of its own,
with no GPU visible. Every file that the
[appendix](#appendix-the-test-files-of-each-pull-request) leaves unmarked passes there as it
stands, with two exceptions that hold on the commit above too:

- `test_kv_budget_engine.py` skips where no GPU driver is found, so it did not run.
- `test_pp_send_parts.py` leaves a stand-in module behind, and the suite's own check reports it
  when the file runs alone. So do four marked files, which the appendix names. The development
  branch fixes them before the cut.

The mark on any other file says what changes in it. Seven files are to be rewritten, and those
rewrites are not made yet. In the rest of the marked files, every case that stays passes. ATOM's
own tests that name an edited ATOM module pass in the fourth tree as they do in the third, with
the updates listed below.

**How the lines were counted.** The numbers are the lines that each of those trees adds to
the one before, rounded to the hundred. Comments, data files and fixtures are included. A
function that serves only a later stage is left out. A function that stays is counted whole,
later-stage branches included, so the code numbers lean high.

The cut is an edit, not a copy. These are the edits the assignment assumes:

- **Later stages' branches.** At the commit above, stage-1 modules still import later
  stages. The pricing package registers the step grid, for example, and the run module
  imports the fitted host terms. Each pull request removes those branches from what it
  brings, and the later stage brings them back. A few small functions of later-stage modules
  move into the stage-1 modules that call them. The same holds for the edits of ATOM's own
  files, whose KV transfer branches come with stage 2.
- **Branches on later pull requests.** `measure_device.py` gains `--pp` in pull request 4,
  with the module it calls. The model walk's `walked`, which reads a run's arguments, comes
  in pull request 5. The tables of clock users, of commands and of environment writes gain a
  row with each module they name. The table of clock reads counts two in ATOM's
  `warmup_model`, where ours counts three: the third is in an edit that is not part of Compass.
- **Tests on later stages' data.** Some test files have a stage-1 subject but use a fitted
  law, an operator graph or another later module as sample data. They are rewritten on the
  data of the pull requests so far.
- **Shared test helpers.** Helpers that one test file borrows from a later one move to shared
  fixture modules.
- **Shared files.** Two of ATOM's files are edited by several pull requests, each bringing its part:

  | Part | Pull request |
  |---|---|
  | `tests/conftest.py`: the fixture that puts back a test's choice of socket shim | 1 |
  | `tests/conftest.py`: the process number the probe's GPU checks leave out | 3 |
  | `tests/conftest.py`: the clock hooks installed on ATOM's modules, the event loop registered with them, the mock configuration's fields, the fixture for a step with no price | 4 |
  | `pyproject.toml`: `compass` in `packages.find`, the import contracts over `compass/core/` | 1 |
  | `pyproject.toml`: `compass/cost/` and `compass/pricing/` in the contracts | 2 |
  | `pyproject.toml`: the `compass` console script, `compass/tools/` in the contracts | 3 |
  | `pyproject.toml`: `compass/engines/` in the contracts | 4 |

  The rest of our `tests/conftest.py` stays out of stage 1: the undo of the metrics samplers
  comes with the Metrics stage, and `driver_run_skips.py`, with the lines that call it, serves
  only the development branch's own test runs.
- **Names.** Compass began inside ATOM, as `atom.compass` and a few modules under
  `atom/utils/` such as `atom.utils.clock`. At the commit above, ATOM's hook calls and part
  of Compass still use those names, through a temporary alias package and four small
  modules. The development branch replaces every use with the `compass` name and deletes
  the alias before the pull requests are cut. The descriptions of our own machines that some
  tests read are renamed then too. No pull request brings an old name or an alias.

The pull requests are cut from the development branch after this RFC is accepted, so their
sizes will move with it. The [appendix](#appendix-the-test-files-of-each-pull-request) names
every test file.

### 1. The core

The virtual clock and everything a process needs to live on it.

- `compass/__init__.py`, `compass/pyproject.toml` (without the vLLM and SGLang entry points)
- `compass/core/`: the clock authority, its transport, the logical-process runtime, the
  event loop, the clock hooks, the run-file reader and the step table
- in the root `pyproject.toml`, `compass` in `packages.find` and the import-linter contracts
- in ATOM's CI, `compass/` as product code: `.github/scripts/ci_gate/suites.py` with its
  `README.md`, and `.github/workflows/atom-test.yaml`
- tests: the parts of `tests/compass/clock/` and `tests/compass/core/` that need no engine,
  the import contracts, and the tests of the carriers, the switches and the tokenizer lock.
  Two of ATOM's own tests are updated for the new package:
  `tests/test_atom_package_discovery.py` and `tests/test_ci_gate_suites.py`

It can be reviewed with no knowledge of engines. Its tests run logical processes against
each other and check the order of grants and messages. The rest of the clock's tests build
their processes from ATOM's topology, so they come with pull request 4.

### 2. The cost interface, the step roofline and device data

- `compass/cost/`: the backend interface, `BatchView`, `StepCost`, provenance, the
  registry, the fallback, the feature-provider interface, the work counting, and
  `compass/cost/spec/` for the machine description, without `fit_device.py`
- `compass/cost/devices/`: MI308X, MI355X and H100
- `compass/pricing/__init__.py`, `compass/pricing/roofline/`, and from
  `compass/pricing/step/` the constant-time stub and the request-ingress price
- tests: the backend interface, the resolver, the stub, the work counting, the machine
  description, and the roofline on shapes written by hand. They read the descriptions of our
  MI308X and MI355X machines, five data files of 1,600 lines

It is arithmetic over shapes: no process, engine or device takes part. Most roofline tests
price a model that ATOM's model walk reads, so they come with pull request 4.

### 3. The memory model, the artifact store and `measure device`

- `compass/cost/memory/`: the KV budget and the memory readings it is computed from
- `compass/cost/artifacts/`, `compass/cost/records.py`, `compass/cost/node.py`: the store
  that keys a measurement by what it was measured on
- `compass/cost/spec/fit_device.py`: a machine's rates from a probe record, or from another
  device's readings, then stated as assumed
- `scripts/compass/laws/platform_readings/`: one committed set of MI355X readings
- `compass/tools/drive/`: `device_probe.py`, `measure_device.py`, `gpu.py`
- `compass/tools/cli.py`: the `compass` command, with `measure device` and `fit device` only,
  and its console script in the root `pyproject.toml`. Each later pull request adds its own
  commands to this file's table.
- tests: the store, the records, the memory comparison, the probe, and both commands

`compass measure device` is an **optional probe**. It measures the compute rates, memory
bandwidth and link rates of the cards in one node. Here it comes without its `--pp` option,
which needs ATOM's pipeline send. Pull request 4 adds the option, and with it the four cases
that pass `--pp` in `test_measure_device.py` and `test_fit_device.py`. The first file also
imports `serve`, a module of pull request 5, only to reach `os` through it, and that import
goes. The tests of the KV budget and the memory readings run ATOM's runner, so they come with
pull request 4 too.

### 4. The ATOM adapter

- `compass/engines/__init__.py`: the adapter interface
- `compass/engines/atom/`: the topology, the clock modules, `HOOKS.md`, the event loop's
  ATOM parts, the feature providers, `run/` (the start of each logical process, the model
  walk), `runner/`, two files of admission readings, and from `capture/` the module that builds
  a model with no driver
- `compass/pricing/step/launch.py`: the facts about a step's kernel launch that the feature
  providers state
- `compass/tools/clock_scan.py`, and `compass/tools/drive/pp_probe.py`, the pipeline send
  measurement, with the `--pp` option of `measure device`
- the edits of ATOM, against its main at `cb55b491b`: 330 lines added and 90 removed in 21
  files, listed below
- tests: the simulated runner, the model walk, the roofline per model, pipeline
  parallelism, the event loop, the KV budget, and the clock on ATOM's topology

| ATOM files, under `atom/` | What the edit does |
|---|---|
| `entrypoints/openai/api_server.py`, `plugin/prepare.py`, `utils/distributed/utils.py`; in `model_engine/`: `engine_core.py`, `engine_core_mgr.py`, `pp_engine_core.py`, `llm_engine.py`, `async_proc.py`, `prefill_delayer.py` | The hook calls, and the server's `--compass-run` and `--compass-clock-endpoint` options |
| `diffusion/engine/diffusion_engine.py` | Refuses a Compass run, which the diffusion engine cannot serve |
| `model_engine/scheduler.py` | A step's output can carry a predicted duration, for the step and for each data-parallel rank |
| `model_engine/model_runner.py` | The device memory readings behind the KV budget become a method that a runner can override |
| `model_engine/segment_tokenizer.py`, `model_engine/sequence.py` | Prompt ids stay one array to the sequence, with no Python integer built for each |
| `config.py`, `model_engine/arg_utils.py` | A drafter's acceptance rate can be given per position |
| `model_ops/linear.py` | Defers an import that a host with no GPU does not have |
| in `kv_transfer/offload/`: `_offload_common.py`, `chunked_scheduler.py`, `kv_store/scheduler.py`, `mooncake_store/scheduler.py` | The modules import `monotonic` by name, so that the hooks can put the virtual clock in its place |

Thirteen of ATOM's own tests are updated for these edits, all under `tests/`:
`test_admission_host_overhead.py`, `test_arg_utils_spec.py`, `test_dp_sync_interval.py`,
`test_engine_core_idle_wait.py`, `test_engine_loop_idle_accounting.py`,
`test_mooncake_store_offload.py`, `test_offload_load_event_wait.py`, `test_pd_pp.py`,
`test_pp_kv_status.py`, `test_prefix_block_hashes.py`, `test_process_env_rule.py`,
`test_scheduler_metrics.py` and `test_segment_tokenizer.py`.

Our branch edits more files under `atom/` that stage 1 runs without: the KV transfer code of
stage 2, the capture hook of stage 4, and engine, model and kernel changes that are not part
of Compass.

This is the only pull request that edits ATOM's own source, and so the one that most needs
ATOM's maintainers. Without a run file the hooks install nothing, and a real server keeps
its own clock, sockets, loop and runner.

### 5. Serving end to end and `measure memory`

- `compass_harness/`: aiperf on the virtual clock
- `compass/tools/authority.py`: a standalone clock authority
- `compass/tools/parity/client_run.py`: the client run's summary
- `compass/engines/atom/drive/`: `run.py`, `runfile.py`, `serve.py`, `identity.py`, `gpu.py`,
  `on_arch.py`, `shard_headers.py`, `measure_memory.py`, `memory_runner.py`, and the `run`
  and `measure memory` commands
- `scripts/compass/preflight.sh`, the GPU check that `drive/gpu.py` runs
- `scripts/compass/cctraces_sim.sh` with its `_lib.sh`, and from
  `scripts/compass/acceptance/` the scripts `standalone.sh` and `roofline_nogpu.sh` with
  their data. The first script's option to run on a real GPU also times kernel builds, with
  modules that come with stage 3
- tests: aiperf on the virtual clock, the run file, the server's start and stop, whole
  simulated runs, and `measure memory`

`compass measure memory` is an **optional probe**. It starts a real ATOM engine once and
records what its memory went to.

Stage 1 is complete when `roofline_nogpu.sh` serves Qwen3-8B on ATOM with no GPU and prints
`ROOFLINE_NOGPU_RC=0 DIGESTS_EQUAL=1`, for MI308X and for H100, and `standalone.sh` prints
`STANDALONE_RC=0`.

### Why the probes are optional

A stage-1 run needs two kinds of data that a datasheet does not state: how much of its peak
a device attains, and how much memory an engine takes besides weights and KV. Data files in
the pull requests state both, each value marked `assumed` with the measurement it was
borrowed from. That is enough for a run on a machine with no GPU. Someone with the device
runs the probes, and their readings replace the assumed ones. No stage-1 run or test
requires a probe.

## What we ask the maintainers

- **Is a top-level `compass/` package acceptable?** It cannot live under `atom/` and stay
  importable without ATOM, because `import atom` loads ATOM's SGLang plugin.
- **Are the hook calls in pull request 4 acceptable where they are?** They sit at process
  start, at the engine's idle point and at its message queues. The
  [ATOM hook map](engines/atom/HOOKS.md) gives each one and its reason.
- **Is the size workable?** The alternative to large pull requests is more of them, each
  less complete.
- **Where should the vLLM and SGLang adapters live?** They are evidence for the interface
  here, and no stage above includes them. They could join ATOM or go to their own engines.

## Appendix: the test files of each pull request


The paths are under `tests/compass/`. A file with no mark comes unedited. One that takes its
cases from the files present may run fewer of them than on the development branch. A mark says
what changes in the file:

- `*`: no case goes. A helper that the file borrows from a later one moves to a shared fixture
  module, or a table or helper in it covers only what the pull requests so far bring.
- `+`: rewritten on the data and modules of the pull requests so far.
- `-` with a suffix: the cases that need something later are left out, and come back with it.
  Its borrowed helpers move as for `*`. The suffix names what those cases need:
  - `2`, `3` or `4`: that stage
  - `p`: a later pull request of stage 1. This is the fourth for the `--pp` cases of
    `test_measure_device.py` and `test_fit_device.py`, and the fifth for the one case of
    `test_meta_build_device.py`, which starts a server. `test_fit_device.py` also takes the
    MI308X file as its sample where it took one that stage 1 does not bring
  - `d`: a device whose files stage 1 does not bring
  - `v`: the vLLM and SGLang adapters

`test_pp_send_parts.py`, `test_pp_launch_send.py`, `test_pp_recv_wake.py`,
`test_pp_send_allgather.py` and `test_pp_stream_holds.py` are the five that leave a stand-in
module behind when they run alone.

Pull request 1:

```text
clock/__init__.py clock/deployments.py* clock/test_ca_select.py-2
clock/test_clock_transport_socket.py-2 clock/test_clock_transport_threads.py
clock/test_grant_scan.py-2 clock/test_lbts_in_place.py clock/test_member_ceiling.py
clock/test_pdes_protocol.py core/test_channels_hops.py-2v core/test_datetime_shim.py
core/test_hooks.py core/test_observers.py core/test_shared_sockets.py* core/test_time_shim.py
test_batch_longest_under_gil_token.py test_ca_calls_hold_no_lock.py test_carriers.py-2
test_clock_lp_identity.py test_clock_order_across_processes.py test_layers.py
test_lp_id_one_per_name.py test_relay_carrier.py-2 test_switches.py-2
test_tokenizer_batch_longest.py test_tokenizer_gil.py test_tokenizer_gil_token.py
```

Pull request 2:

```text
qwen3_5_27b_config.json test_backend_interface.py test_backend_kv_geometry.py
test_backend_provenance.py-4 test_backend_resolver.py test_backend_step_cost.py-4
test_backend_step_roofline_glm5_next.py* test_backend_step_stub.py test_cost_work_moves.py-4
test_moe_gather_pad_rows.py-4 test_pipeline_minimum.py test_pp_kv_shard_key.py
test_spec_bands.py test_spec_layers.py-2d test_spec_origin.py* test_spec_ranks.py
test_spec_roofline_fields.py* test_spec_scale_up.py* test_work.py*
```

Pull request 3:

```text
platforms.py test_artifact_invalidation.py test_artifact_store.py+ test_carried_match.py
test_fit_device.py-p test_measure_device.py-p test_memory_compare.py* test_memory_method.py*
test_probe_device.py test_records.py test_refusal.py test_spec_schema.py
```

Pull request 4:

```text
clock/test_channels.py-2 clock/test_cheaper_clock_paths.py clock/test_client_runs.py-2
clock/test_clock_transport.py clock/test_grant_rule.py clock/test_lp_runtime.py
clock/test_m31_clock.py-2 clock/test_member_join.py clock/test_observability.py
clock/test_path_rounding.py-2 clock/test_wrappers.py-2 clock_source.py core/test_loop_parts.py
core/test_loop_split.py core/test_zmq_shim_asyncio.py core/test_zmq_shim_multipart.py
core/test_zmq_shim_sndmore.py core/topology_base.json.xz deepseek_v3_config.json
deepseek_v4_pro_config.json glm5_3_flash_config.json gpt_oss_120b_config.json
kimi_k3_config.json mimo_v2_flash_config.json process_env_writes.py* qwen3_0_6b_config.json
qwen3_5_0_8b_config.json qwen3_8_flash_next_config.json qwen3_next_80b_a3b_config.json
runner/test_one_blas_thread.py set_iteration.py test_admission_e.py-3 test_atom_clock_modules.py
test_backend_step_roofline.py-3 test_backend_step_roofline_dpa_prefill.py
test_backend_step_roofline_dsa.py-4 test_backend_step_roofline_kda.py*
test_backend_step_roofline_mla.py test_backend_step_roofline_mla_dcp.py-4
test_backend_step_roofline_pcp.py-3 test_backend_step_roofline_qwen38.py
test_backend_step_roofline_v4.py-4 test_backend_step_roofline_v41.py-3d test_channel_sites.py-v
test_client_run_summary.py* test_clock_scan.py test_clock_source_lint.py
test_compass_event_loop.py-23 test_cost_backend_install.py test_detok_station.py
test_doorbell.py test_dp_park.py-2 test_dp_slice.py-3 test_draft_after_exit.py-3
test_engine_adapter.py-2 test_engine_clock_refusals.py test_fe_fastpaths.py
test_feature_providers.py-3 test_filler_tokens.py test_group_waited_seconds.py-4
test_host_device_recurrence.py-3 test_http_admit.py test_idle_engine_waits_for_input.py
test_key_kernel_switches.py test_kv_budget.py-3 test_kv_budget_engine.py test_launch_short.py-3
test_loop_post_order.py test_m31_pp.py-23 test_memory_check.py+ test_memory_readings.py
test_meta_build_device.py-p test_meta_build_patches_together.py test_meta_build_tp_gather.py
test_mono_projection.py-3 test_mono_route.py test_mono_run_plan.py test_mtp_prepare_split.py-3
test_pp_carriers.py-3 test_pp_drafter.py-2 test_pp_frames_retire.py* test_pp_launch_once.py-3
test_pp_launch_send.py* test_pp_recv_wake.py-3 test_pp_send.py test_pp_send_allgather.py-3
test_pp_stage_idle.py test_pp_stages.py-3 test_pp_store_hand_in.py test_pp_stream_holds.py*
test_prefill_delayer_clock.py test_prompt_ids_reach_the_sequence_as_an_array.py
test_refused_bootstraps.py test_refused_serving_forms.py-2 test_registry.py+
test_run_modules_dspark_draft.py test_run_modules_dspark_v4.py test_run_modules_eagle3.py*
test_run_modules_fp4.py test_run_modules_glm5_next.py test_run_modules_gpt_oss.py
test_run_modules_kimi_k3.py test_run_modules_mega.py test_run_modules_mtp.py*
test_run_modules_mtp_next.py* test_run_refusal_summary.py-34 test_run_speculative_summary.py*
test_run_summary_identity.py test_run_summary_wall.py test_runner_control_refusals.py
test_runner_dynamic_chunking.py test_runner_eplb_unbuilt.py test_runner_no_device.py-d
test_runner_non_allocating.py* test_runner_projection.py test_send_floor_settle.py
test_served_tokenizer.py-3 test_serving_clock_reads.py test_set_iteration_lint.py-2
test_spec_vendor.py-d test_status_deferred.py-3 test_step_loop_hooks.py-3
test_stop_between_client_runs.py test_summary_on_early_end.py test_token_ids.py*
test_tokenizer_station.py test_weights_meta_build.py*
```

Pull request 5:

```text
core/recording_step_table_client_run_0.txt core/recording_step_table_end.txt
core/test_recording.py core/test_topology.py-2 held_ports.py muse_spark_open_config.json
on_arch_apart.py test_aiperf_offline_switches.py-3 test_cctraces_sim_compass_run.py*
test_cctraces_sim_compiled_cache.py test_cctraces_sim_no_export.py test_cctraces_sim_smoke.py*
test_cctraces_sim_triton_cache.py test_cctraces_sim_wait.py test_check_fp8_arch.py-3
test_client_runs_slice.py test_cohosted_frontend_clock.py test_compass_cli.py-3
test_declared_arch_prebuilt.py-d test_dp_member_step_end.py-3 test_dp_step_max.py
test_drive_gpu.py-3 test_drive_grpc_port.py-3 test_drive_identity.py+ test_drive_run.py+
test_drive_runfile.py+ test_drive_serve.py-34 test_eager_decode_beside_prefill.py-3
test_fractional_acceptance.py test_gc_threshold.py test_harness_aiperf_start.py
test_harness_pacing.py test_harness_start_method.py test_harness_timesource.py
test_harness_traffic_lp.py-2 test_harness_transport.py test_held_ports.py
test_key_index_cache_dtype.py-34 test_measure_memory.py-3 test_meta_build_qwen38_ep.py
test_meta_build_qwen38_ple.py test_meta_build_shared_mxfp8.py test_moe_empty_dummies.py-4
test_moe_gather_rows.py test_moe_tmoe_binding.py test_page_bound_reading.py-3
test_parity_client_run.py-3 test_pp_send_parts.py test_preflight_gfx1250.py
test_process_group_lp.py test_refused_step_continues.py-3 test_run_check_side.py-3
test_run_modules_muse_spark.py test_runner_gpu_forward.py-3 test_runner_prefill_buckets.py
test_runner_rpc_surface.py-3 test_runner_step_semantics.py test_shard_headers.py-2
test_shm_collectives.py test_sim_glm_build.py test_sim_kimi_dcp_build.py
test_simulated_spawn_arch.py* test_speculative_step.py-3 test_stage_price.py*
test_standalone_sh.py test_start_model_beside_send_order.py test_stopped_server.py-3
test_tbo_forward_mode.py test_tp_slice.py+ test_traffic_credit.py test_vertical_slice.py-3
test_wide_local_grants.py-2
```
