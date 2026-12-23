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

The six results, from [PR #5380](https://github.com/jgong5/ATOM/pull/5380) (issue
[#4865](https://github.com/jgong5/ATOM/issues/4865)), at commit `3a4fd14a3`:

| Engine | Width | Exit code | Step tables equal | Unhooked clock reads | Requests |
|---|---|---|---|---|---|
| vLLM | TP1 | 0 | yes | 0 | 8 |
| vLLM | TP2 | 0 | yes | 0 | 10 |
| vLLM | DP2 | 0 | yes | 0 | 8 |
| SGLang | TP1 | 0 | yes | 0 | 8 |
| SGLang | TP2 | 0 | yes | 0 | 10 |
| SGLang | DP2 | 0 | yes | 0 | 8 |

The SGLang DP2 row is a second attempt. The first one exited 131 after its first serve had
written the same step table: SGLang's subprocess watchdog raced the server's shutdown.
[#5435](https://github.com/jgong5/ATOM/issues/5435) tracked it and is fixed.

### The same runs beside real servers

[`mvp_compare.sh`](../scripts/compass/acceptance/README.md) then serves the same model with
the same flags and traces on real MI308X GPUs, with Compass uninstalled. The six tables,
from [PR #5559](https://github.com/jgong5/ATOM/pull/5559) (issue
[#4866](https://github.com/jgong5/ATOM/issues/4866)), at commit `6bfde1789`. Each cell is
simulated / real:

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
  rows were not rerun warm ([#5553](https://github.com/jgong5/ATOM/issues/5553)).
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

Stage 1 is cut into five pull requests, each on top of the one before. Each is to bring its
own tests and pass them without the later ones.

| Pull request | Code lines | Test lines |
|---|---|---|
| 1. The core | 10,700 | 17,000 |
| 2. The cost interface, the step roofline and device data | 5,900 | 9,100 |
| 3. The memory model, the artifact store and `measure device` | 7,500 | 6,800 |
| 4. The ATOM adapter | 11,700 | 17,600 |
| 5. Serving end to end and `measure memory` | 6,300 | 11,500 |
| **Total** | **42,100** | **62,000** |

These are large pull requests. If the maintainers want a sixth, the fourth splits into the
adapter with its hooks (7,300) and the simulated runner (4,400).

**How the lines were counted.** The unit is a file's lines at the commit above, comments and
fixtures included, rounded to the hundred. Several files also serve later stages:
`run/__init__.py`, `runner/overrides.py`, `topology.py`, `drive/run.py` and
`drive/runfile.py` of the ATOM adapter, and two files below it. There, a function that
serves only a later stage is left out, and the lines outside functions are scaled by the
share that stays. A function that stays is counted whole, with its later-stage branches, so
the code estimates lean high. Test files are counted whole.

The cut is an edit, not a copy. At the commit above, stage-1 modules still import later
stages at their top level: the pricing package registers the step grid, and the run module
imports the fitted host terms. Some tests do too: one of the core's reads the vLLM and
SGLang topologies. Each pull request removes those branches from what it
brings, and the later stage brings them back. The pull requests are cut from the
development branch after this RFC is accepted, so their sizes will move with it.

### 1. The core

The virtual clock and everything a process needs to live on it.

- `compass/__init__.py`, `compass/pyproject.toml` (without the vLLM and SGLang entry points)
- `compass/core/`: the clock authority, its transport, the logical-process runtime, the
  event loop, the clock hooks, the run-file reader and the step table
- the import-linter contracts in the root `pyproject.toml`, over the layers present
- tests: `tests/compass/core/`, `tests/compass/clock/`, `tests/compass/test_layers.py` and
  the tests of the event loop, carriers and switches

It can be reviewed with no knowledge of engines. Its tests run logical processes against
each other and check the order of grants and messages.

### 2. The cost interface, the step roofline and device data

- `compass/cost/`: the backend interface, `BatchView`, `StepCost`, provenance, the
  registry, the fallback, the feature-provider interface, the work counting, and
  `compass/cost/spec/` for the machine description
- `compass/cost/devices/`: MI308X, MI355X and H100
- `compass/pricing/__init__.py`, `compass/pricing/roofline/`, and from
  `compass/pricing/step/` the constant-time stub and the request-ingress price
- tests: `tests/compass/test_backend_*.py` for the interface, the roofline and the stub,
  and `tests/compass/test_spec_*.py`

It is arithmetic over shapes: no process, engine or device takes part.

### 3. The memory model, the artifact store and `measure device`

- `compass/cost/memory/`: the KV budget and the memory readings it is computed from
- `compass/cost/artifacts/`, `compass/cost/records.py`, `compass/cost/node.py`: the store
  that keys a measurement by what it was measured on
- `compass/cost/spec/fit_device.py`: a machine's rates from a probe record, or from another
  device's readings, then stated as assumed
- `scripts/compass/laws/platform_readings/`: one committed set of MI355X readings
- `compass/tools/drive/`: `device_probe.py`, `measure_device.py`, `gpu.py`
- tests: `tests/compass/test_artifact_*.py`, `test_memory_*.py`, `test_kv_budget.py`,
  `test_platform_*.py`, `test_measure_device.py`, `test_probe_device.py`

`compass measure device` is an **optional probe**. It measures the compute rates, memory
bandwidth and link rates of the cards in one node. Until pull request 5 brings the command
line, it runs as a Python module.

### 4. The ATOM adapter

- `compass/engines/__init__.py`: the adapter interface
- `compass/engines/atom/`: the topology, the clock modules, `HOOKS.md`, the event loop's
  ATOM parts, `run/` (the start of each logical process, the model walk) and `runner/`
- `compass/tools/clock_scan.py`, and `compass/tools/drive/pp_probe.py`, the pipeline send
  measurement that `measure device --pp` adds
- the hook calls in ATOM: about 190 lines added and 45 removed, against ATOM's main at
  `cb55b491b`, in `atom/entrypoints/openai/api_server.py`, `atom/plugin/prepare.py`,
  `atom/utils/distributed/utils.py`, and in `atom/model_engine/`: `engine_core.py`,
  `engine_core_mgr.py`, `pp_engine_core.py`, `llm_engine.py`, `async_proc.py` and
  `prefill_delayer.py`
- tests: `tests/compass/runner/`, `test_vertical_slice.py`, `test_tp_slice.py`,
  `test_dp_slice.py`, `test_pp_*.py`, `test_runner_*.py`, `test_run_modules*.py`,
  `test_engine_adapter.py`, `test_clock_scan.py`

This is the only pull request that edits ATOM's own source, and so the one that most needs
ATOM's maintainers. Without a run file the hooks install nothing, and a real server keeps
its own clock, sockets, loop and runner.

### 5. Serving end to end and `measure memory`

- `compass_harness/`: aiperf on the virtual clock
- `compass/tools/cli.py`, `compass/tools/authority.py`: the `compass` command and a
  standalone clock authority
- `compass/engines/atom/drive/`: `run.py`, `runfile.py`, `serve.py`, `identity.py`, `gpu.py`,
  `measure_memory.py`, `memory_runner.py`
- `scripts/compass/cctraces_sim.sh`, and from `scripts/compass/acceptance/` the scripts
  `standalone.sh` and `roofline_nogpu.sh` with their data
- tests: `tests/compass/test_harness_*.py`, `test_drive_*.py`, `test_compass_cli.py`,
  `test_measure_memory.py`, `test_cctraces_sim_*.py`, `test_standalone_sh.py`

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
