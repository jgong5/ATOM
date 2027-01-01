# ATOM Compass — Design

**Status: reviewed and approved, 2026-09-20. Design only — no code has been written
against it yet.** Every document carries a matching header.
**Decisions D0–D120, D122–D140 and D154–D185, and their sub-decisions** are indexed at the
end of this file; D121 is held for the open design PR
[#3955](https://github.com/jgong5/ATOM/pull/3955), and D141–D153 for the open design PR
[#5017](https://github.com/jgong5/ATOM/pull/5017). The TODOs are registered in **`12_open_items.md`**, with the load-bearing assumptions
and the cross-cutting issues. Implementation follows the execution plan in `16`.

---

## What Compass is

A performance simulator for ATOM. It answers one question:

> **For this model, this parallelism, and this workload — what latency and throughput, and
> does it fit in memory?**

Memory is part of the question, not an afterthought: it decides which configurations exist
at all, and predicting the speed of a configuration that cannot start is answering the
wrong question.

## The one idea that explains all the others

> **Compass replaces only the forward pass.**

ATOM's real scheduler, real block manager, real admission logic and real prefix cache all
run unchanged. A simulated run therefore makes **the same scheduling decisions** as a real
one; it only substitutes a predicted duration for the work.

Almost every decision in these documents follows from taking that literally.

---

## Design principles

Inherited from the task, and every decision in these documents is traceable to one of them.
Where a decision looks odd, it is usually principle 1 or 2 being applied literally.

| # | Principle | Where it bites |
|---|---|---|
| **1** | **Reuse the engine's API server and scheduling modules.** For the engine under simulation (ATOM, and since `20` D133 vLLM and SGLang), replace only the model layer and the modules it depends on (KV cache management, communication). Modify or refactor the reused parts where discrete time requires it — but do not reimplement them. | `01` D1 keeps ATOM's whole multi-process topology rather than collapsing it. `03` D13 refuses to simulate the KV pool. `07` Phase 0 forbids re-deriving admission to get shapes. |
| **2** | **Simulated execution touches no GPU.** No compute, no device allocation. Compute capability, memory size, bandwidth and interconnect are **configured**, never read from a device runtime. | `05` exists at all. `03` D14 substitutes the five device readings. `04` D18 captures under `FakeTensorMode`. |
| **3** | **Prioritise simplicity.** Add only what is necessary, and nothing more. | `02` D11: the runner has no modes. `01` D4: the K9 synchronization sites are deliberately left outside the model, measured. |
| **4** | **Prefer clean abstractions and refactoring over ad-hoc changes.** | `02`'s `CostBackend` boundary, which forbids ATOM imports. `05` D24 pushes thread-pool width into ATOM's config rather than Compass's. |
| **5** | **Start small; cut work into stages that are individually verifiable.** | M1's fake model exists to validate the clock, the KV path and the harness *before* any real cost model. |
| **6** | **Refuse rather than guess. The only fallback is along method inside one granularity, and its share is always reported.** A declined answer with a named reason is a result. A guessed one is a defect. | Everywhere. The archetypal failure is in *Conventions* below. |

Added later, from the evidence and the owner's rulings, and not in the original brief:

| # | Principle | Why it was added |
|---|---|---|
| **7** | **Never report an aggregate without its decomposition.** | Aggregates have hidden compensating errors here at least six times. See finding 2. |
| **8** | **Every claim carries its measurement.** A number without a source is a defect. | Several "known" constants turned out to be one data point. |
| **9** | **Model the engine as it is meant to run.** A functional or performance bug of the engine under simulation gets no price term, probe field, host segment or planner rule. It is filed in this repository under that engine's label, [`atom-issue`](https://github.com/jgong5/ATOM/issues?q=label%3Aatom-issue) for ATOM, or [`vllm-issue`](https://github.com/jgong5/ATOM/issues?q=label%3Avllm-issue) for vLLM and [`sglang-issue`](https://github.com/jgong5/ATOM/issues?q=label%3Asglang-issue) for SGLang, which also take the faults of the libraries under the engine, for the engine's side to fix, and the residual it leaves is stated in the named result of the task that found it. An ATOM bug that blocks work here also gets a temporary fix on the integration branch: its code comment says it is temporary, and it goes once ROCm/ATOM's own fix is merged. A Compass bug is fixed in Compass. | Measured gaps that were ATOM's own: PP's gloo round trip before the RCCL receive and its serial RCCL parts ([#1559 Ruling](https://github.com/jgong5/ATOM/issues/1559#issuecomment-6266312440)), and gluon `pa_decode` running a 128- or 256-token split faster than its neighbours ([#1752 Ruling](https://github.com/jgong5/ATOM/issues/1752#issuecomment-6306960229)). One that blocked work here: atomesh's listen backlog of 128, raised by a temporary fix ([#5809 Ruling](https://github.com/jgong5/ATOM/issues/5809#issuecomment-8107484152)). |
| **10** | **No algorithm that serves one refit, machine move or task enters the code.** A rule the code applies holds for every fit, machine and task it can meet. The one expedient is reusing costly measurements, such as a law re-keyed without a refit, the memory readings it carries, or a vector fitted on another subject, and it is stated where used: in the law's provenance, the readings' `assumed` note or the vector's `declared` note. | `step_linear_fit --reference` let the gpu-45 decode law's held-out band veto the crs005 decode law's MoE column, a bar borrowed from another machine for one refit; it left the code by the [#2727 Ruling](https://github.com/jgong5/ATOM/issues/2727#issuecomment-6602866038) ([#2735](https://github.com/jgong5/ATOM/issues/2735)). |
| **11** | **Compass does not model CPU cache state, in any host term.** A host term that costs more after an idle gap, or after other work evicts its data, keeps those samples in its fit, and the task that finds it states the residual. | Host terms that moved with it: the decode right after an output prefill runs its `W_inputs` longer ([#2218](https://github.com/jgong5/ATOM/issues/2218)), and a tokenizer decode 1 ms or more after its thread's previous call takes 2.8 to 9 times the pooled law's price ([#2919](https://github.com/jgong5/ATOM/issues/2919), [its Ruling](https://github.com/jgong5/ATOM/issues/2919#issuecomment-6768687256)). |
| **12** | **Compass does not model a card's own hardware speed.** One law prices the card mix of its records, and a card faster or slower than that mix leaves a residual, which `validate.cost` states per DP rank with its cards' PCI buses, as `run.json` records them. No key or fit reads a bus. | crsuse2-m2m-v3-005's cards run one DeepSeek-V4-Pro prefill chunk 0.6% under to 1.1% over the shared crs005 law, and rank 0's offset moved about 10 ms between 10-29 and 11-02, when no record named the card a rank ran on ([#2992](https://github.com/jgong5/ATOM/issues/2992), [#3048 Ruling](https://github.com/jgong5/ATOM/issues/3048#issuecomment-6851366020)). |

---

## Scope: what is simulated, what is reused, what is stubbed

The single most important table here, and the one most easily got wrong. "Compass replaces
only the forward pass" is a statement about *decisions*, not about tensors — several things
ATOM's real code owns still never touch a device.

| Component | Status | What that means concretely |
|---|---|---|
| **Forward pass** | **SIMULATED** | No kernels run. `CompassModelRunner.forward` evaluates a cost model and returns a predicted duration plus a correctly-shaped `ScheduledBatchOutput`. `02` D10 |
| **Model weights** | **STUBBED** | Constructed on meta/fake tensors for geometry; no tensor bytes are read and nothing is resident on a device. ATOM's quantization config reads each shard's safetensors header, so a directory without weights holds each header alone (`atom/compass/drive/shard_headers.py`). `02`, and see `12_open_items.md` M-c |
| **KV cache *tensors*** | **STUBBED** | `allocate_kv_cache` allocates no bytes. It passes an empty registry to ATOM's `set_kv_cache_data`, which sets the registry to `{}` and builds the worker-side KV connector for a `compass` `kv_transfer_config`. `03` D13 |
| **KV block accounting** | **REUSED, unmodified** | `BlockManager`, `BlockPool`, the prefix index, `plan_pools`, ref counting, eviction, preemption. It is pure arithmetic over integers, so running the real thing is *more* faithful than simulating it, and free. `03` D13 |
| **KV *transfer* (PD disagg)** | **SIMULATED** | No RDMA, no real bytes on a fabric. A simulated connector registered in ATOM's existing factory charges `latency + bytes/bandwidth` from the machine spec, a rank pair's writes moved one at a time, or, where the link states the NIC's rate, the writes into one decode rank sharing its NIC. `allocate_kv_cache` refuses, by name, any `kv_connector` other than `compass`, `lmcache_mp` and `lmcache_offload`, and on `dsv41/dev` `mooncake_store` (`01` D6.2), alone or in a `multi`, including a non-empty `kv_transfer_config` with no `kv_connector` key, which reads as `moriio`. A `kv_transfer_config` of `{}` (ATOM's default) or `None` builds no connector and refuses nothing; a config that lacks the field is refused by name. `01` D6 |
| **KV offload server (`lmcache_mp`)** | **SIMULATED** | The lmcache MP server is LP `lmcache`: a Compass stand-in on the real ZMQ channels, holding a content index without bytes and pricing its work on two stations; stores and loads complete as stamped replies, which the engine's shell sends and takes on its step loop. `01` D6.1 |
| **KV offload tier (`lmcache_offload`)** | **SIMULATED** | Each rank's CPU tier is a chunk index without bytes, evicted by ATOM's SLRU policy; lookup, store and load are priced, and ATOM's scheduler half runs as real code. `03` D13.1 |
| **Shared KV offload Store (`mooncake_store`)** | **SIMULATED**, on `dsv41/dev` | The Mooncake Store's master is LP `mooncake_store`, holding objects without bytes, their leases and Mooncake's eviction; each rank's lookups are requests and replies to it, its saves and loads are priced on its own lanes, and ATOM's scheduler half runs as real code. `01` D6.2 |
| **Prefix caching** | **REUSED, unmodified** | The hit *is* ATOM's hit, at ATOM's 64-token block granularity. Its effect on prefill cost is a cost-model term, not an inference. `03` |
| **Scheduler / admission / chunking** | **REUSED, unmodified** | The whole point. Same decisions as a real run. `01`, `03` |
| **API server, tokenizer** | **REUSED, real** | Real HTTP, real uvicorn, real tokenizer — run for its *effect*, with a modelled duration charged for its *time*. Over atomesh's gRPC Session, ATOM's real gRPC servicer on the frontend's clock, its host terms charged per request and step; P and D then tokenize nothing, and the router's tokenizing is priced by its queue. `06` D33, `23` D176, D179 |
| **Device memory readings** | **SUBSTITUTED** | The five readings are built from the machine spec, the model and a `memory_readings` entry `compass measure memory` took on the target, or the readings a shipped law carries, assumed, instead of the runtime, so a host without the device can model it. The budget *arithmetic* around them is ATOM's. `03` D14, `07` D38, D41 |
| **Wall-clock time** | **SUBSTITUTED** | Every clock read and timer the Clock Authority can reach runs on virtual time, failure detectors and metrics cadence included. Only the Atomesh router's bounds and health check, set by its flags, OS-level process-death detection and the control-command reply deadline stay real ([`01` K8](01_execution_and_time_model.md#d4-the-interception-contract-which-waits-must-be-touched)). `01` D5, `11` D72 |
| **Collectives / comms** | **SIMULATED** (cost only) | Priced from measurements or the spec; no collective actually runs on a device. `07` D40 |
| **Atomesh router** | **REUSED, configured** | Its routing code runs unchanged; a simulated launch sets `--worker-request-timeout-secs` (#478) and `--request-timeout-secs` large and switches the health check and circuit breaker off. Where its decisions read time-varying state, and on every gRPC run, it is LP `router` through Compass's calls in atomesh, which do nothing without the clock endpoint. The simulated timeline rides carriers the router relays: over HTTP the `compass` entry of the `tracestate` header on requests, a field in `kv_transfer_params` on the prefill-to-decode forward, and SSE comment lines on streamed output; over ATOM's gRPC Session an entry of each leg's `kv_transfer_params` and the Session's message order. `01` D7, `06` D30, `23` D177, D178 |
| **Serving *decisions*** | **NOT MODELLED** | Compass predicts the time decisions consume, not the decisions themselves — because it reuses the code that makes them. *(A simple serving simulation is planned as a future part of Compass; explicitly out of scope for this work.)* |

**The rule underneath the table:** anything that is *arithmetic* is reused; anything that is
*a device* is substituted or stubbed. The KV pool is the clearest case of the first and the
one most often assumed to be the second.

### Not modelled at all

Fragmentation. Neighbour contention. The GIL. CPU cache state, in any host term (principle 11). A card's own
hardware speed (principle 12). A device that
has never been measured (except by the analytical projection, whose peaks carried from a probed
device make its terms declared). See **Scope and non-goals** below for where each is recorded.

---

## Architecture

Four views. **A** shows where Compass sits inside ATOM; **A2** is Compass alone, layered;
**B** follows one step; **C** splits offline from online; **D** is the two axes of a cost, granularity and method.

### A. Where Compass sits

```
   Dotted (:) borders are Compass. Solid borders are ATOM's own code, or a
   third-party harness, running unmodified.

   harness (any vendor)              ATOM, unmodified
   +----------------+       +-----------------------------+
   |  agentx-harness|  HTTP |  api_server                 |
   |  / aiperf      |------>|  LLMEngine / CoreManager    |
   |                |<------|  Scheduler                  |
   | +............+ |       |  BlockManager / BlockPool   |
   | :  adapter   : |       |  prefix cache, admission    |
   | : clock cli  : |       |  tokenizer (real)           |
   | +............+ |       +--------------+--------------+
   +----------------+                      |
           :                 ScheduledBatch |  ScheduledBatchOutput
           :                                v
           :  +...........................................................+
           :  :                        C O M P A S S                      :
           :  :   +-----------------------------------------------+       :
           :  :   |  CompassModelRunner          <-- THE SEAM     |       :
           :  :   |  --runner-qualname; no ATOM change needed     |       :
           :  :   |  no weights, no KV tensors, no GPU            |       :
           :  :   +-----------------------+-----------------------+       :
           :  :                           |                               :
           :  :   +-----------------------v-----------------------+       :
           :  :   |  CostBackend (step-level / op-level)          |       :
           :  :   |  MemoryModel . Cost IR . ArtifactStore        |       :
           :  :   +-----------------------+-----------------------+       :
           :  :                           |                               :
           :  :   +-----------------------v-----------------------+       :
           :..:   |  Clock Authority                              |       :
   TAR/NER    :   |  grants virtual time to every logical process |       :
   requests,  :   |  co-hosted by default; standalone for 1P+1D   |       :
   TAG grants :   +-----------------------------------------------+       :
              :                                                           :
              :   +-----------------------------------------------+       :
              :   |  simulated KV connector                       |       :
              :   |  latency + bytes/bandwidth, from the spec     |       :
              :   |  (registered into ATOM's connector factory)   |       :
              :   +-----------------------------------------------+       :
              +...........................................................+
```

**Yes, the Clock Authority is a Compass component.** It ships in Compass, it is started by
Compass, and it has no meaning in a real ATOM run. It deploys two ways from one
implementation — co-hosted in the API-server process by default, standalone for the
multi-container 1P+1D runs of M1 and M2 (`01` D3.3).

The seam needs **no ATOM change**: `Config.runner_qualname` already exists and already has
two in-tree users.

### A2. Compass alone, layered

Every component in the detailed design documents appears here exactly once, with the
document that owns it. Nothing in `01`–`11` is outside this diagram.

```
  +=====================================================================+
  |  L5  TOOLING          compass record | trace {steps,ops} |          |
  |                       measure {steps,ops,memory,device} |           |
  |                       fit {steps,ops,host,device} | run; the bench; |
  |                       step grid's planner, inside measure steps     |
  |                       device datasheets, network files; the spec    |
  |                       a run composes from them and its readings     |
  |                       flags, precedence, the `compass` entry        |
  |                       advice: a space searched, with its dashboard  |
  |                       each run's per-request split and report       |
  |                                                docs 07, 05, 13, 19  |
  +=====================================================================+
  |  L4  WORKLOAD         clock client  |  compass stamps on the wire   |
  |                       per-harness adapter (out of tree)             |
  |                                                    doc 06           |
  +=====================================================================+
  |  L3  MODELLING        CostBackend          MemoryModel              |
  |                       +- op-level graph    +- weights               |
  |                       +- step-level: stub, +- KV (ATOM's arithmetic)|
  |                          linear, grid      +- activations           |
  |                       +- step roofline, a fallback or alone         |
  |                       each term: analytical, declared, measured     |
  |                       or estimated                                  |
  |                       Cost IR: Seq/Repeat/Par, opaque leaves        |
  |                       fitting, law selection, hull guard            |
  |                       pass registry, pass record, one label rule    |
  |                       for host-paced device time                    |
  |                       spec-decode: draft/verify structures,         |
  |                       acceptance inputs, draft KV                   |
  |                                    docs 02,03,04,09,10,14,17,18     |
  +=====================================================================+
  |  L2  EXECUTION        CompassModelRunner (the seam)                 |
  |                       simulated KV connector                        |
  |                       metrics under virtual time                    |
  |                                             docs 02, 01 D6, 11      |
  +=====================================================================+
  |  L1  TIME             Clock Authority: grant rule, lookahead matrix |
  |                       LP registry . TAR/NER/TAG protocol            |
  |                       causality detectors (straggler check at       |
  |                       receipt and drain, one DIAG_S stall           |
  |                       diagnostic, CI clock lint)                    |
  |                       LP topology per strategy: TP/DP/EP collapse,  |
  |                       PP adds one LP per stage                      |
  |                                                docs 01, 15          |
  +=====================================================================+
  |  L0  ARTIFACTS        probe_record  platform_readings  op_graph     |
  |                       price_list  op_measurement  memory_readings   |
  |                       shape_population  step_measurement            |
  |                       step_linear_law  host_laws  step grid bundle  |
  |                       keys . digests . fingerprints . invalidation  |
  |                                                    docs 05, 07      |
  +=====================================================================+

  Dependencies point downward. L0 is written offline and read by everything;
  L1 is the only layer every other layer talks to at run time.
```

### Component map — where each piece is designed

| Layer | Component | Document | Decisions |
|---|---|---|---|
| L1 | Clock Authority, grant rule, LP collapse | [`01_execution_and_time_model.md`](01_execution_and_time_model.md) | D3, D3.1, D3.6, D3.7 |
| L1 | Causality detectors | [`01`](01_execution_and_time_model.md) | D3.2 |
| L1 | CA deployment (co-hosted / standalone) | [`01`](01_execution_and_time_model.md) | D3.3 |
| L1 | Wait interception contract (K1–K9 mechanisms) | [`01`](01_execution_and_time_model.md) | D4, D5 |
| L1 | Arrival gate | [`01`](01_execution_and_time_model.md) | D8 |
| L2 | `CompassModelRunner`, the seam | [`02_model_runner_and_cost_backend.md`](02_model_runner_and_cost_backend.md) | D10, D11 |
| L2 | M1 fake model | [`02`](02_model_runner_and_cost_backend.md) | D12 |
| L2 | Simulated KV connector, the shared offload servers | [`01`](01_execution_and_time_model.md) | D6, D6.1, D6.2 |
| L2 | Atomesh handling | [`01`](01_execution_and_time_model.md), [`06`](06_workload_harness_contract.md), [`23`](23_what_if_runs.md) | D7, D30, D177, D178 |
| L2 | Prometheus metrics under virtual time | [`11_metrics_support.md`](11_metrics_support.md) | D71–D77 |
| L3 | `CostBackend` interface, granularity, the method vocabulary | [`02`](02_model_runner_and_cost_backend.md) | D11 |
| L3 | Memory model, KV pool reuse, the `lmcache_offload` tier | [`03_memory_and_kv_model.md`](03_memory_and_kv_model.md) | D13–D16 (+ D13.1) |
| L3 | Model capture, Cost IR | [`04_model_capture_and_cost_ir.md`](04_model_capture_and_cost_ir.md) | D17–D23 (+ D18.1) |
| L3 | Fitting, law selection, hull guard; a pipeline stage's law | [`09_fitting_and_law_selection.md`](09_fitting_and_law_selection.md) | D53–D62 (+ D54.1, D61.1) |
| L3 | Analytical laws, the step roofline | [`10_analytical_laws.md`](10_analytical_laws.md) | D63–D70 |
| L3 | Step grid backend (step-level), a stage-2 candidate | [`17`](17_step_grid_backend.md) | D96–D105 |
| L3 | The pass record and the one label rule for host-paced device time | [`18`](18_pass_record_and_host_paced_time.md) | D107 |
| L4 | Harness contract, wire fields, adapter | [`06_workload_harness_contract.md`](06_workload_harness_contract.md) | D27–D35 (+ D35.1) |
| L5 | The calibration phases, the measurement bench and the recommended flow | [`07_calibration_toolchain.md`](07_calibration_toolchain.md) | D36–D43 |
| L5 | The JIT sweep and the per-stack cache library that warm a container before a graded run | [`07`](07_calibration_toolchain.md) | D106 |
| L5 | Three bars a cut in calibration time meets; the step bench on several cards, its repeats, the op plan's rungs, and a step grid prediction planned from its simulated runs | [`07`](07_calibration_toolchain.md) | D118 |
| L5 | A step linear law calibrated from designed load on the real server, every feature it fits, a candidate beside `19` D113's record list | [`07`](07_calibration_toolchain.md) | D119 |
| L5 | Machine spec layers, their schema, `measure device` and `fit device` | [`05_machine_spec_and_probes.md`](05_machine_spec_and_probes.md) | D24–D26 |
| L5 | `compass advice`, a user's configuration space searched with calibration kept apart; each run's per-request split and report; the dashboard; a calibration carried to a CPU machine as one bundle; xPyD deployments, each side pair priced by IRSW4's calibration from designed 1P1D records; on AgentX, the counts of a P/D deployment of listed shapes sized by Compass, and within a GPU and node budget its layouts generated at widths 1, 2, 4 and 8, each once with the recipe's MTP, each cell's lines ending with the simulated deployment meeting the SLO with the most throughput per GPU; in every space the points it simulates shown, each with its SLO mark, for the user to choose, the result table recommending none; the budget search pruned only by bounds on either backend, its margins validated on the client its points ran, its walk by levels at the ceiling's pace, a Store entry per prefill world | [`19_adoption.md`](19_adoption.md) | D108–D117, D122, D123, D139, D140 (+ D140.1, D140.2) |
| L0 | Artifact store, keys, invalidation | [`07`](07_calibration_toolchain.md) | D41, D43 |
| — | Validation protocol (judges all of it) | [`08_validation_protocol.md`](08_validation_protocol.md) | D43.1, D44–D52 (+ D45.1, D50.1, D50.2, D50.3, D50.4), D120 |
| L5 | Configuration surface: flags, precedence, the `compass` commands with their inputs and outputs | [`13_configuration_surface.md`](13_configuration_surface.md) | D78–D81 |
| L2/L3 | Speculative decoding and MTP | [`14_speculative_decoding.md`](14_speculative_decoding.md) | D82–D87 (+ D87.1, D87.2) |
| L1/L3 | Parallelism: TP, DP, PP, EP | [`15_parallelism_support.md`](15_parallelism_support.md) | D88–D94 (+ D90.1, D92.1) |
| — | Open items, assumptions, gaps | [`12_open_items.md`](12_open_items.md) | — |
| — | How it gets built: tasks, waves, gates, GPU queue | [`16_execution_plan.md`](16_execution_plan.md) | — |
| all | The engine-neutral package: its layers and contracts, the move from `atom/compass`, the backend registry, feature providers, lifecycle observers, clock hooks, the engine adapter interface, the vendor-neutral device schema, the split of the tool modules that run ATOM, the vLLM/SGLang MVP with its prefill-decode, and the upstream RFC | [`20_engine_neutral_refactor.md`](20_engine_neutral_refactor.md) | D124–D138, D182 |
| L3/L5 | Empirical op-level pricing on DeepSeek-V4.1-Flash's Cell A v2 D configuration and its 1P1D: the graded tree and each grading round's store, gathered-row keys, the indexer's bands, a record real's replay and its limit, A3's terms read off the reals' own records, the full-length run, each side of the pair from its own price list, the pair's KV link and Store fitted on its own nodes, each acceptance item mapped to its issues, and a DP group's step meeting at each exchange | [`22_op_level_dsv41_cell_a.md`](22_op_level_dsv41_cell_a.md) | D154–D160, D174–D175, D183 |
| L5 | What-if runs that tune ATOM with no GPU: which runs are what-ifs and how the graders refuse them, the host-skip, KV and device-time switches, what-ifs on a bundle, the what-if skill's route, a Mesh routing policy search and a bottleneck analysis L1 reads, and what L1 needs from a simulated run; the search's arm A over atomesh's gRPC Session: the simulated servers' Session, its carriers, the router LP and its queue on the gRPC path, the gRPC host terms and the record that fits them, ATOM's hook points; the report that says what limits a simulated P/D run | [`23_what_if_runs.md`](23_what_if_runs.md) | D161–D173, D176–D181, D184–D185 |

### B. A simulated step, end to end

```
  harness                api_server        Scheduler         CompassModelRunner
     |                       |                 |                     |
     |--- POST /v1/... ----->|                 |                     |
     |                       |-- tokenize ---->|                     |   modelled as a
     |                       |   (real)        |                     |   bounded-width queue
     |                       |--- add_request->|                     |
     |                       |                 |-- schedule() ------>|   REAL decisions:
     |                       |                 |   ScheduledBatch    |   admission, chunking,
     |                       |                 |                     |   prefix hits, preemption
     |                       |                 |                     |
     |                       |                 |                     |-- cost model
     |                       |                 |                     |   -> predicted seconds
     |                       |                 |<-- BatchOutput -----|
     |                       |                 |    + predicted dt   |
     |                       |                 |                     |
     |                       |          advance_to(now + dt) --------------> Clock Authority
     |                       |                 |                     |
     |                       |<-- postprocess -|                     |
     |<-- SSE chunk ---------|                 |                     |
     |    + ": compass a=..  |                 |                     |
     |       s=.." comment   |                 |                     |
     |    line before each   |                 |                     |
     |    event              |                 |                     |
```

Wall-clock time passes while that HTTP round trip happens. **Virtual time does not** — it
advances only for durations the cost model produced.

### C. Offline / online split

This is what makes "no GPU at simulation time" work.

```
  OFFLINE, needs a GPU, run rarely          ONLINE, device-free, every run
  ================================          ==============================

   measure device   Phase 1b price
   Phase 1c in-situ Phase 2 memory
        |                  |
        v                  v
   +--------------------------------+       +---------------------------+
   |        ARTIFACT STORE          |------>|  Phase 0  discovery       |
   |  key + digest + fingerprint    |       |  Phase 1a trace (JIT)     |
   |                                |<------|  cost model -> seconds    |
   |  platform_readings  price_list |  JIT  |  memory model -> blocks   |
   |  op_graph                      | trace |                           |
   |  memory_readings               |       |  -> simulated run         |
   +--------------------------------+       +---------------------------+
```

Artifacts are keyed, digested and fingerprinted; a stack or source change **refuses**
rather than answering from stale data.

### D. Two axes: granularity and method

```
  GRANULARITY, a property of the backend
  +--------------------------------------------------------------+
  |  op-level     concrete IR per shape; each leaf priced from a |
  |               price_list or else by its analytical law;      |
  |               no residual                                    |
  |               needs: a calibration campaign                  |
  |               used for: acceptance cells                     |
  +--------------------------------------------------------------+
  |  step-level   one whole forward per answer: the step stub,   |
  |               linear law and grid; the step roofline         |
  |               needs: measured steps; the roofline only the   |
  |               machine spec and the meta build's modules      |
  |               used for: structure discovery, sweeps,         |
  |               plumbing; day zero, a device never measured    |
  +--------------------------------------------------------------+

  METHOD, a property of each term
    analytical | declared | empirical: measured, estimated (+ validated)
```

A backend has a **granularity** (`backends/base.py::Granularity`) and no method of its own;
every term it returns carries a **method** (`backends/provenance.py::Method`), and a step
reports its seconds by method (`08` D50.1). Fallback runs only along method inside one
granularity: an op-level backend answers an unpriced leaf by its analytical law, a
step-level run falls to the step roofline only where its run file composes
`StepFallbackBackend`, as every step grid run does, and nothing falls from op-level to
step-level (#952).

One step-level backend goes beyond its "used for" line by ruling: `17`'s step grid is
graded as a candidate for #627's stage 2 (`17` D96, `07` D36).

---

## Acceptance targets

| Requirement | Target |
|---|---|
| Throughput prediction | error ≤ 10%, request and output-token throughput each |
| Time per output token (TPOT) | error ≤ 10%, at p90 |
| Time to first token (TTFT) | error ≤ 10%, at p90 |
| Each non-KV memory term | error ≤ 10% |
| KV capacity / block count | **error ≤ 5%** |
| Generalization | predict beyond the configurations used for calibration |
| Simulation speed | aim ≥ 5×; negotiable, but **faster than a real run** is the floor |

Every metric with a p90 is graded at its p90, and request and output-token throughput,
having none, as they are; TTFT's target is 10%, as every metric's. Both are the owner's
[Ruling on #5102](https://github.com/jgong5/ATOM/issues/5102#issuecomment-7880565917),
project-wide; cells graded before it keep their grades at their own commits. TTFT was
graded at 15% from `16` D95 until then. `08` D45.1 and `07` D119 still grade median TPOT
within 5% ([#5176](https://github.com/jgong5/ATOM/issues/5176)).

The analytical method has its own gate, stated in advance: on every measured step, at both
granularities, it prices **at most the measured time**; configuration ranking and the
method's error are reported, not gated (`10` D67.1, #1392). Stage 4 checks it on MI455's own
runs at peaks probed there, and reports the method's error as the same MI455 records
bounded at the frozen projection's spec and at the probed one (`16` *Stage 4*, `08` D50.2).

The M3-Agentic and DSv41-DPEP stages' cells grade each point by its overlap with the
real curve (`08` D45.1).

Final proof is **paired simulated and real execution of cc-traces proper**.

### Milestones

| # | Milestone |
|---|---|
| **M1** | **[#627](https://github.com/jgong5/ATOM/issues/627) stages 1 and 1b: cc-traces end to end on a GPU-free simulated run** (`16` D95). Stage 1 drives cc-traces through agentx-harness at TP1; stage 1b adds atomesh at 1P+1D; each run ends by the finish. Built on the discrete-event foundation, fake models covering prefill, decode and KV need, and the test harness |
| **M2 — v1** | **#627 stage 3: DeepSeek-V4-Pro 1P+1D on MI355X within the targets above**, first in the nightly configurations with expert parallelism off, then at EP8 — each step first the same scheduling decisions as the real engine, then the separable results of `08` D44 and the configuration-ranking gate; **the MI455 roofline projection** of stage 3c, held to the soundness checks of `16` D95 and then frozen; last, **stage 4: DeepSeek-V4.1-Flash measured on MI455 and graded by the step linear backend in two TP4 DSpark5 cells**, with the analytical bound checked on the same runs (`16` *Stage 4*, [#2138](https://github.com/jgong5/ATOM/issues/2138)). **First gate, #627 stage 2:** Qwen3.8-27B TP1 on MI308X, paired real and simulated cc-traces graded by `08` |
| **M3** | **v1 plus one month: DeepSeek-V4.1-Flash's C1228 recipe on pit2's MI355X**, its 8P16D deployment from a 1P1D record, its 1P1D sweep and a TP and EP point, each point lying on its bound commit's real curve by `08` D45.1, with the split, the report and one page for every graded run, each whole client run simulated in at most 1.2 times the real one's wall time; adoption's exit is #4145's on MiniMax-M3.1-Flash, decodes A and B, graded the same way; MI455 by projection; each graded cell bound to its own commit, later commits guarded by scenario cases and system tests (`16` D95.3, `08` D50.4). Reuses the retired M3's name |
| ~~M3–M7~~ | Retired by `16` D95, which maps each one to where its scope went. PP, EP beyond one node, and further models come after v1. The name M3 is reused by `16` D95.3 |
| **M3-Agentic** | **[#3256](https://github.com/jgong5/ATOM/issues/3256): ATOM's MiniMax-M3 AgentX submission to InferenceX, simulated on MI355X**, every arm and point, each simulated curve lying on this branch's real one by `08` D45.1, with EAGLE3 and the `lmcache_offload` tier (`16` D95.1). Named for the model, not the retired M3 |
| **DSv41-DPEP** | **[#3423](https://github.com/jgong5/ATOM/issues/3423): the DP points of ATOM's DeepSeek-V4.1-Flash AgentX submission to InferenceX, simulated on MI355X**, DTP2 and DEP2 with DSpark5, each point graded by `08` D45.1 on both backends (`16` D95.2) |

Sequencing, dependencies and parallelisable work are in the execution plan (`16`). `00_initial_prompt.md` is the original seed and is
**not** a design document — see *Development history*.

---

## Scope and non-goals

Stated here so they are not discovered at review.

| Not in scope | Where it is recorded |
|---|---|
| A device that has never been measured — except by the analytical projection, declared while its peaks are carried from a probed device | `10` D69 |
| Neighbour contention. Compass models a **dedicated** device, so it will not predict an OOM a shared box produces | `03` D14 |
| Memory fragmentation — not modelled, not planned, and nobody models it | `03` D16 |
| The GIL. Host terms are fitted on lone calls and on the CPU clock, so none carries a wait for it; the waits a lone call still holds are a stated residual | `07` D38, Phase 1c |
| CPU cache state, in any host term (principle 11). An output prefill evicts the worker's input-prep data from the core's L3, so the decode right after it runs its `W_inputs` longer, while its `E` runs more scheduling work; the decode host law keeps those decodes, and their residual is stated. A tokenizer decode costs more the longer its thread sat idle since its previous call; the tokenizer law keeps those calls, and each cell's residual is stated | [#2218](https://github.com/jgong5/ATOM/issues/2218), [#2919](https://github.com/jgong5/ATOM/issues/2919#issuecomment-6768687256) |
| A card's own hardware speed (principle 12). A step law prices the card mix of its records; a DP rank whose card runs faster or slower leaves a residual, which `validate.cost` states per rank with its cards' PCI buses | [#3048 Ruling](https://github.com/jgong5/ATOM/issues/3048#issuecomment-6851366020) |
| **Cancellation** — `status` is `"completed"` on all 1,697 subagent wrappers in both corpora. There is nothing to replay. | `06` D35 |
| Serving *decisions* as a simulated subsystem — a simple serving simulation is planned for a later phase of Compass, not this one | — |

One thing that **is** in scope and is worth stating as a limit rather than a non-goal:

- **Predicting what acceptance rate a speculative draft head will achieve.** Speculative
  decoding and MTP *are* in scope (`14`), but acceptance is a behaviour Compass cannot
  compute — it is a **stated input**, like device bandwidth. A speculative throughput
  result is conditional on that input, whose method the run summary reports and which
  does not propagate into any cost term (`14` D83, D87).

### In scope, and worth naming because they are easily assumed otherwise

- **Speculative decoding and MTP.** Now topic `14`. Three of the four things it changes are
  routine — more structures, a `K+1`-token query per sequence, two extra memory terms — and
  the fourth, acceptance, is handled by ATOM's existing `--spec-decode-acceptance-*`
  mechanism rather than by anything Compass builds.
- **Closed-loop arrivals.** These *are* reproduced (`06` D35) and the clock contract makes
  them work: the harness holds a clock client and its pacing is a Clock Authority call, so
  a closed-loop replay runs against the global virtual timeline. What is genuinely
  *reconstructed rather than recorded* is the **join**: no field in the corpus says a parent
  resumed because a child finished, so the harness imposes SPAWN/JOIN linkage. That is a
  fidelity caveat on the workload, not a scope exclusion.
- **Asymmetric parallelism (EP, PP, DP).** DP-attention and EP8 within a node are in M2;
  PP and EP beyond one node come after v1 (`16` D95). `15` designs all three.

---

## Load-bearing assumptions

Five assumptions hold up large parts of the design. **One has been tested** — T10, resolved
by P0.3 on 2026-09-20; the other four have not. Each now carries a named check, a place it
runs, and a cost — in **`12_open_items.md` §1**, so they are schedulable work rather than
caveats.

| # | Assumption | If false |
|---|---|---|
| **T21** | The in-situ calibration transfers across TP width | the "calibrate at TP1, predict TP2/4/8" recipe collapses. Overhead constants have **already** been measured moving 12% and 7% in *opposite directions* between TP1 and TP2 on the same GPUs. |
| **T25** | The real-vs-real noise floor stays narrow under closed-loop replay at high client count | those cells become ungradeable. All prior data is 20 requests, one session, stated arrivals. |
| **T5** | ATOM's model classes trace cleanly under `FakeTensorMode` at TP>1 | the op-level backend has no IR, and docs `04`, `07`, `09` rest on it |
| **T52** | `TorchDispatchMode` instrumentation does not hang ATOM at width | capture is unusable at TP>1; gates T5. A mode-induced 8-rank hang was observed while `dspark_scheduler.py::schedule_prefix_lengths_tensor` was written; no landed version makes the call that hung, and the hang is to be root-caused, not worked around. |
| ~~**T10**~~ | ~~`AgenticReplayStrategy` can be subclassed rather than vendored~~ — **resolved 2026-09-20 by P0.3: yes, and nothing is vendored** | the ~2,000-line consequence does not occur. What the spike found instead is that a subclass reaches only four of the nine pacing calls, so the adapter rebinds the runner's `LoopScheduler` (`06` D34.1) |

**Order to settle the four that remain:** T52 → T5 → T21, T25. T10 came first — an hour, no
hardware, largest swing per hour — and is done. The last two are designed-in steps of the
calibration and validation flows, not extra work — but they can each invalidate an
acceptance claim, so they should not drift to the end.

---

## Development history

Two prior attempts exist on this repository, and the measurements quoted throughout these
documents come from them.

| Branch | Relationship | What it contributed |
|---|---|---|
| `feature/atomcompass_take2` | the pruned PoC baseline; equals PR jgong5/ATOM#2 | the seam, the arrival field, the provenance vocabulary, the first cc-traces pilots |
| `feature/atomcompass` | **not** an earlier abandoned attempt — it is take2 plus ~350 commits | the calibration campaign, the memory evidence, the op-pricing method, and every failure mode listed in *Five findings* |
| `feature/atomcompass_new` | this branch, a clean fork of upstream `main` | design only, so far |

**This is a fresh design.** The prior work is referred to at the level of *design*, never as
a code-port plan: where a prior mechanism is the right answer it is re-derived on its
merits; where it is not, it is not carried. What *is* inherited wholesale is the evidence —
roughly forty measurements, most of which were got wrong once before they were got right,
and which is why several decisions here look more defensive than a first design would.

`00_initial_prompt.md` is preserved as the **original seed**: the task as first written,
sketchy and partly superseded. It is not a design document and is not normative. Where it
disagrees with a design topic, the design topic wins.

---

## Five findings that shaped everything

Anyone reading one section should read this one.

1. **Aggregate cost accuracy does not bound schedule accuracy.** A prior run was within
   **1.0% on prefill seconds, 1.1% on decode, 1.0% on run length — and 90% wrong on median
   TTFT**, because TTFT hung on two comparisons with 1.5 s and 1.2 s of slack. Hence `08`
   D44's three separable results.
2. **Aggregates hide compensating errors — at least six times.** A +13.8% memory sum was
   three errors two of which cancelled, the largest being 25% of one term. A cc-traces
   latency within 5% was **+52% TTFT against −30% decode**. Hence per-term validation
   everywhere.
3. **Every failure mode in this design is silent.** A causality violation, a specialized
   trace, a dead gate, a contaminated reading — none of them crash. They produce a
   plausible table. Hence always-on assertions, loud aborts, and gates whose state is
   written into the artifact rather than inferred from a flag.
4. **Concentration rescues the cost model.** Sixteen operators cover a step, half the time
   in two, twelve kinds cover 99.7%. 60–75% of step time sits in 8–20 **opaque leaves**. So
   the job is pricing ~20 leaves well, not decomposing everything.
5. **The instrument has a floor.** Pricing repeats to 0.96% summed, 1.18% median per
   signature, **p90 32%**. *Any residual quoted below about 2% is quoting the instrument,
   not the model.*

---

## Glossary

The documents use these precisely; a reader will bounce off without them.

| Term | Meaning |
|---|---|
| **granularity** | what a backend prices as one unit: a whole step (step-level) or the ops in it (op-level), `backends/base.py::Granularity`. A property of the backend, which has no method of its own; no fallback crosses it. |
| **method** | how one term was produced, `backends/provenance.py::Method`: `analytical`, `declared`, or empirical, which is `measured` or `estimated`. *Analytical*: a form from first principles whose every parameter is model geometry, deployment config, or a device parameter from a datasheet or a model-independent probe on this platform. *Measured*: the query equals an observation of the subject in every variable that affects the value, with no projection. *Estimated*: anything else derived from observations of the subject. One input can give two methods: a probed value used as a parameter is analytical, used as the answer it is measured; its `origin` says where it came from and the term decides the method. A term built from several is declared if any part is, analytical if all are, measured if all are, and estimated otherwise. A price at a measured point is `measured`, and one interpolated between points `estimated`; a real run's reading is `measured`, and the prose calls it *real*. |
| **validated** | on an estimated term only: true when the query lies inside the region where its algorithm's held-out error was measured, false by default. Extrapolation is one algorithm, named in `source`. Each algorithm states its support domain: an unseen discrete value refuses; outside the continuous domain it answers if it extrapolates and refuses otherwise. |
| **declared** | the method of a term some input of which is assumed, or was observed on another subject (another platform, width, model or engine config). Its note states the origin, and the successor or why there is none. A declared memory term can fail its gate but cannot pass it; declared cost seconds are reported apart and not gated. The word is reserved for the method; for anything else these documents say *stated*. |
| **subject** | what an empirical term observes: the model, the deployment config, the source root, and the platform the run's machine spec describes, device and software stack, host driver, firmware and power settings included. There is no machine-identity mechanism. |
| **source** | one thing a resolver asks for a price (`backends/resolver.py::CostSource`). A term's provenance names the source that answered, every one that declined before it, and the algorithm behind an estimated answer. |
| **analytical fallback** | the analytical law that answers what an empirical source declines, inside one granularity: an op-level backend's law for an unpriced leaf, always on, or the step roofline a run file composes with `StepFallbackBackend`, as every step grid run does (`17` D102). Its terms carry their own method, declared while an input is assumed, and its share of seconds is always reported. |
| **opaque leaf** | an operator the tracer records as one node whose internal kernels are invisible, because ATOM deliberately registers a whole subsystem as a single dispatcher op. ~20 of them hold 60–75% of step time. |
| **logical process (LP)** | the unit the Clock Authority coordinates. *Not* an OS process — a TP group is one LP, a DP group is one LP, because both already have a hardware barrier. |
| **structure** | a distinct operator list, independent of shape: the discrete part of a graph's applicability key (`04` D19). Prefill has two (chunked, unchunked). Graphs are captured per shape, one per decode width and prefill (T, B) (`04` D18). |
| **treatment** | a factor that moves cost and is invisible to every feature in the model. Uniform MoE routing under DP is one. Decode **row order** is one to the op-level IR. The step linear law prices it with `slot(k)` (`09` D61); the step grid's residual reads it (`17` D100). |
| **refusal** | a declined answer with a named reason. Refusals are results, not errors, and are preferred to guesses everywhere. A **refused step** is one with some term still unanswered after method fallback, its reasons listed per term: each unanswered term costs 0 s, and a step the cost backend refuses charges no device time, its answered terms included; the run continues, and any refusal makes the run a coverage report (`08` D50.1). A source that declines while a later one answers is a fall-through, and an answer of any method, unvalidated included, is reported by its method; neither is a refusal. |
| **step grid** | the step-level backend of `17`, run-file key `step_grid`: a grid of step measurements looked up per batch, plus a residual, fitted on real-run step times, bench replays or both, for what the grid's coordinates cannot see (row order, raggedness). |
| **complete cell** | a cell of the step grid whose every corner was measured. The step grid interpolates only inside one; it extrapolates a decode cell past the KV pool, and anywhere else declines to the step roofline (`17` D99, D102). |
| **recipe** | the step grid's feature functions and the constants frozen with them. Configuration supplies geometry and hardware values, a fit supplies coefficients, and a recipe's version changes only when a function does. |
| **bundle** | the step grid's artifact: a grid, a recipe and the residual fitted with them, identified by a `07` D41 key and a digest, never by a path. |

---

## Conventions

- Every document opens with a **status header** recording its review state.
- Each file is a **design topic**; the numbered `D*` items inside it are **design points**.
  A topic owns several points. Sub-numbered points (`D3.1`, `D25.1`) extend the
  point they hang off, rather than renumbering everything downstream.
- Decisions are numbered **`D*`**, continuous across documents, with a decision log at the
  end of each. TODOs are **`T*`**, likewise continuous.
- Documents cite each other by number and decision — *"`07` D41"*.
- Claims carry their measurement. A number without a source is a defect.
- **Refuse rather than guess.** The archetypal failure was an oracle asked about a step
  kind it had no samples of falling back to the mean of an empty list — zero — producing
  *"a confident, precise, entirely fictional answer"*: a TTFT of 0 ms against a real 7.6 s.

---
## Start here

| If you are… | Read |
|---|---|
| new to the project | the top of this file through *Architecture*, then Part I below |
| reviewing a specific decision | the decision map below, then straight to that document |
| about to implement | Part I, then the document owning your area, then `12_open_items.md` |
| wondering what is *not* settled | **`12_open_items.md`** — assumptions, missing topics, TODOs, cross-cutting issues, all in one place |
| looking for the original task | `00_initial_prompt.md` — a seed, not a design doc |

---

## Reading order

### Part I — Architecture: what a simulated run *is*

| Doc | Title | What it settles |
|---|---|---|
| [`01`](01_execution_and_time_model.md) | Execution and Time Model | Keep ATOM's multi-process topology. A central **Clock Authority** acts as the HLA RTI (TAR, NER, TAG); an LP is a process group with one clock owner per member process, the CA joins a DP group's members, and zero-lookahead couplings share one LP. Every synchronization site maps to one PDES mechanism, K1–K9. A straggler fails the run; a stall the Clock Authority cannot see prints one diagnostic and never aborts. KV transfer is simulated, reproducing Mooncake through scheduler-side hooks; the Atomesh router is a configured segment of a channel; arrivals are messages in transit. |
| [`02`](02_model_runner_and_cost_backend.md) | Model Runner Seam and Cost Backend | Attach at `ModelRunner.forward`, delivered by a `--runner-qualname` subclass — **no ATOM change for the injection**. The runner has no modes; the algorithm comes from a pluggable backend. Trace is device-free and may be lazy; measure needs a device and never is. The milestone-1 fake model. |

### Part II — What is modelled

| Doc | Title | What it settles |
|---|---|---|
| [`05`](05_machine_spec_and_probes.md) | Machine Specification and its Probes | A value lives in the layer that names what it varies with: a device datasheet per SKU, platform readings per device, stack, PTL state and torch, folded from each node's probe record, and a network file per scale-out network for a run across nodes, composed into one machine spec for a run; the host's tokenizer and HTTP intake terms are host laws, fitted from served records; every artifact keys the platform its row depends on. Read this before `03` and `04`, both of which consume it. Probe tools and their contamination refusals. |
| [`03`](03_memory_and_kv_model.md) | Memory Model and the KV Pool | **Do not simulate the KV pool** — ATOM's real one is pure arithmetic. Substitute the five device readings, never the arithmetic. How a prefix-cache hit reaches the cost model. Validate per term, never as a sum. |
| [`04`](04_model_capture_and_cost_ir.md) | Model Capture and the Cost IR | Capture with `TorchDispatchMode` + `FakeTensorMode`, concrete, one graph per decode width and prefill (T, B). A hierarchical, stream-annotated IR whose leaves carry their call contract and whose `Repeat` nests and tolerates non-contiguous layer patterns. **Opaque leaves** are priced, not decomposed. |
| [`10`](10_analytical_laws.md) | Analytical Laws | Cost and memory from device parameters and model geometry, with no observation of the subject. Three classes: exact from geometry, device-parameterised, policy-determined. The analytical fallback, the step roofline and the MI455 projection. Its gate is a **bound**, at most the measured time on every measured step; ranking is reported. **The most speculative document here.** |
| [`17`](17_step_grid_backend.md) | Step Grid Backend | A measured grid of whole forwards, answered only from complete cells, plus a residual fitted on real-run step times, bench replays or both. A stage-2 candidate, graded by stage 2's protocol and off the stage-2 path for now (#627). |

### Part III — How the data is made

| Doc | Title | What it settles |
|---|---|---|
| [`07`](07_calibration_toolchain.md) | Calibration and Benchmarking Toolchain | The phases and the commands that run them; the backend that needs a measurement plans it; the step bench is `EngineCore` without its scheduler, with one window for every step; the op bench times each leaf from its contract, cold, at points ATOM's runner prepares without a forward, and `fit ops` interpolates only between same-kernel neighbours. One recommended flow per half, steps and ops. The minimal recipe: one full-engine run at TP1, plus one TP2 transfer test, plus an engine start per configuration (`measure memory`). Four classes of communication pricing. The artifact store, its keys and its invalidation matrix. A constructed JIT sweep and a per-stack cache library warm a container before a graded run. A cut in calibration time keeps the same bytes, stays within the measurement's own repeatability, or loses no coverage. A step linear law may be calibrated from designed load on the real server, a candidate beside the record list `compass advice` prints. |
| [`09`](09_fitting_and_law_selection.md) | Fitting and Law Selection | How measurements become a model: fit relative error, per-rung decode, hull guards not bounding boxes, and why leave-one-out cannot choose a family. Owns coverage geometry for every other document. |
| [`18`](18_pass_record_and_host_paced_time.md) | One Pass Record and One Rule for Host-Paced Device Time | A registry of each drafter flavor's passes; a record of when the host enqueued each pass; one rule that labels every pass and starts it in the recurrence, so a host-paced wait is counted once. Replaces `09` D54's decode cuts and part of `01` D4's recurrence. |

### Part IV — How it is driven and judged

| Doc | Title | What it settles |
|---|---|---|
| [`06`](06_workload_harness_contract.md) | Workload Harness Contract | A three-part contract, not a bespoke client. agentx-harness reused with **zero edits** via an out-of-tree plugin. One namespaced stamp each direction, audited for minimality: a `tracestate` entry in, an SSE comment line per event out. The timeline rides carriers Atomesh already forwards, so it needs no change. Tokenizer cost is a queue, not a constant. |
| [`08`](08_validation_protocol.md) | Validation Protocol | ATOM's own test suite as the first validation layer, in two gates: a CPU gate over every test file outside `tests/plugin/` and `cpu_gate_exclude.txt`, driver-free **as a batch** and held to green, and a GPU gate, a superset less the files its GPU target's pair cannot record (`gpu_gate_skip.txt`, under `08`'s GPU-gate row), judged as a **delta** against a recorded baseline per GPU target (`gpu_gate_baselines/<target>/gpu_gate_baseline.env`, every failing node-id on file in `gpu_gate_known_failures.txt` beside it, both rewritten by `regen_gpu_gate_baseline.sh`). Three separable results, never one number. **The real-vs-real spread is the tolerance.** A metric is admissible if stable; sensitivity is deferred. System tests rerun each graded cell at the integration tip; a red is an issue, and the bound grade stands. |
| [`11`](11_metrics_support.md) | Engine Metrics under Virtual Time | ATOM's Prometheus exporter under a virtual clock. Metrics are classified by the **provenance of their value**, not their type. The metrics push and refresh are daemon timers on simulated time, and at each one an engine or frontend LP samples its own processes' instruments, on its own clock, into the series CI's Prometheus report is drawn from beside a simulated run's `report.html`. |

### Part V — Cross-cutting

| Doc | Title | What it settles |
|---|---|---|
| [`13`](13_configuration_surface.md) | The Configuration Surface | Three homes for a setting, and the test that assigns them. Precedence is CLI > artifact > **refuse**, with no environment level. `compass run`'s flags, handed to ATOM in a run file; one `compass` entry, the only way users reach Compass, whose commands, with their inputs and outputs, run the toolchain, the original ones deprecated; one instance per `record` or `run`, serving client runs started apart; and an audit of what is deliberately *not* a flag. |
| [`14`](14_speculative_decoding.md) | Speculative Decoding and MTP | Three of the four changes are routine. Acceptance is a **stated input** carrying a method, through ATOM's existing flags, a per-position distribution rather than a mean, and a graded cell states one on its real and simulated runs alike (#4296). No new cost form — decode becomes the `N_Q = 1` case of the general one. |
| [`15`](15_parallelism_support.md) | Parallelism Support | One frame of four questions per strategy. **Only PP adds logical processes** - TP, DP and EP each sit behind a barrier ATOM already has. DP is the one that couples *scheduling decisions*, through a per-forward collective that rewrites the batch; both its collectives run for real, because both reduce over scheduling metadata rather than model outputs. Explicit M1/M2 split; PP after v1. |

### Part VI — What is not settled

| Doc | Title | What it holds |
|---|---|---|
| [`12`](12_open_items.md) | Open Items | The five load-bearing assumptions and their check plans; the missing-topic register; the TODO register; cross-cutting issues; pending amendments. |

### Part VII — How it gets built

| Doc | Title | What it settles |
|---|---|---|
| [`16`](16_execution_plan.md) | The Execution Plan | Tasks are a **pool**, capped at 5 in flight, with context durable in the task's GitHub issue and PR rather than in an agent. Phase 0 de-risks five assumptions before any build work. Effort in lines of code, not dates. Detailed through Wave 3, deliberately sketched beyond. |
| [`22`](22_op_level_dsv41_cell_a.md) | Empirical Op-Level Pricing on DeepSeek-V4.1-Flash's Cell A v2 D Configuration and Its 1P1D | #5101's acceptance items walked through the op-level path at a pin before #5048: Compass-only fixes ported onto the pin, each grading round on a store of its own; G keys only the leaves that run on the gathered rows; the indexer timed in ATOM's bands; A3's device, host and frontend misprices read off the reals' own records, a `compass record` real's replay kept for scheduling parity; the 1P1D's sides priced each from its own layout's price list, its KV link and Store fitted on its own AAC nodes with LP `fabric` off; the rest waits for #5075's and #5384's tables. |

### Part VIII — How a user searches, after v1

| Doc | Title | What it settles |
|---|---|---|
| [`19`](19_adoption.md) | Adoption | One `compass advice` command checks a space the user provides, simulates every candidate whose law exists and shows each point with its SLO mark for the user to choose, recommending none; calibration stays apart, reached through the store, and calibrated data is reused only under the reuse requirements. Every run writes its per-request split and a report. Developed on MiniMax-M3.1-Flash's 1P1D recipe on pit2's MI355X, shown on MiniMax-M3. An xPyD deployment, x prefill and y decode instances, is one more shape, priced by its sides' laws, each side pair calibrated by IRSW4's designed real 1P1D records and run under IRSW4's switches. On AgentX, a space listing shapes and no counts has advice estimate the smallest stable size from Compass's own inputs and simulate only near it, the smallest simulated deployment meeting the SLO bracketed from below. Given a budget of GPUs and nodes and no shapes, advice generates each side's layouts ATOM supports at widths 1, 2, 4 and 8, each once with the recipe's MTP, sizes each pair and searches across them, by GPU level, within the budget, and shows each deployment it simulates for the user to choose, each cell's last line naming the one meeting the SLO with the most throughput per GPU, or that none meets it; the result table recommends none. On either backend it skips a level, a deployment or a layout's calibration only where a bound proves it cannot beat the best SLO-meeting point found: the closed-loop bound, the estimate with its validated margin, the estimate's checks past a validated stability margin, and the step roofline below a law's price; after the estimate's three, a round takes one level, climbing at the ceiling's pace while no simulated point meets the SLO and descending below the least level that met once one does, each level's sides, a layout and its count, not yet taken first; each margin holds only for the client its points ran; a budget space names a Store entry for each prefill world. |
| [`23`](23_what_if_runs.md) | What-If Runs That Tune ATOM With No GPU | A what-if changes one of Compass's own assumptions and is never graded: one registry of its keys, which `run.json` records and every grader refuses. Three switches A2 names, host time skipped by segment, the KV pool by a factor and device time by a factor per side or forward kind, run on a CPU host or from a bundle. ATOM's own settings are the what-if skill's, linked, and that skill, renamed `compass-whatif`, takes both kinds through the entry skill's route 6. Shown on a Mesh routing policy search and on a bottleneck analysis L1 reads, with what L1 needs from a simulated run. |

### Part IX — Engine-neutral Compass and its upstream path

| Doc | Title | What it settles |
|---|---|---|
| [`20`](20_engine_neutral_refactor.md) | An Engine-Neutral Core, its Engine Adapters and the Upstream RFC | Compass moves to a top-level `compass/` package of five layers (core, cost, pricing, engines, tools) and its own distribution, checked by import-linter; `atom.compass` stays an alias. One registry builds every backend; step features come from per-engine providers; LP lifecycle observers replace direct metrics calls. The tool modules that run ATOM go to its adapter and split there: what is ATOM's stays, the rest leaves for the tools or the cost layer. Each engine supplies one adapter: LP topology, clock hooks installed at run time from a declared module list and checked by a scan, runner replacement, `BatchView` projection, a model walker by layer type. Devices name their vendor. vLLM and SGLang prove the adapter at TP1, TP2 and DP2; the RFC takes stage 1 upstream. |

---

## Decision map

| Decisions | Document |
|---|---|
| D0 – D9 (+ D3.1–D3.7, D5.1, D6.1, D6.2) | `01` Execution and Time Model |
| D10 – D12 (+ D10.1) | `02` Model Runner Seam and Cost Backend |
| D13 – D16 (+ D13.1) | `03` Memory Model and the KV Pool |
| D17 – D23 (+ D18.1) | `04` Model Capture and the Cost IR |
| D24 – D26 (+ D25.1) | `05` Machine Specification and its Probes |
| D27 – D35 (+ D34.1, D35.1) | `06` Workload Harness Contract |
| D36 – D43 (+ D38.1, D40.1), D106, D118, D119 | `07` Calibration and Benchmarking Toolchain |
| D43.1, D44 – D52 (+ D45.1, D50.1, D50.2, D50.3, D50.4), D120 | `08` Validation Protocol |
| D53 – D62 (+ D54.1, D61.1) | `09` Fitting and Law Selection |
| D63 – D70 (+ D67.1) | `10` Analytical Laws |
| D71 – D77 | `11` Engine Metrics under Virtual Time |
| D78 – D81 | `13` The Configuration Surface |
| D82 – D87 (+ D87.1, D87.2) | `14` Speculative Decoding and MTP |
| D88 – D94 (+ D90.1, D92.1) | `15` Parallelism Support (TP, DP, PP, EP) |
| D95 (+ D95.1, D95.2, D95.3) | `16` The Execution Plan |
| D96 – D105 | `17` Step Grid Backend |
| D107 | `18` One Pass Record and One Rule for Host-Paced Device Time |
| D108 – D117, D122, D123, D139, D140 (+ D140.1, D140.2) | `19` Adoption |
| D124 – D138, D182 | `20` An Engine-Neutral Core, its Engine Adapters and the Upstream RFC |
| D154 – D160, D174 – D175, D183 | `22` Empirical Op-Level Pricing on DeepSeek-V4.1-Flash's Cell A v2 D Configuration and Its 1P1D |
| D161 – D173, D176 – D181, D184 – D185 | `23` What-If Runs That Tune ATOM With No GPU |

### Headline decisions

| # | Decision |
|---|---|
| D1 | Keep ATOM's multi-process and multi-thread topology; every change is additive |
| D3 | A central **Clock Authority** acting as the HLA RTI; a grant stays strictly below the lookahead-distance LBTS and waits for messages in transit; zero-lookahead couplings collapse into one LP |
| D4 | Every synchronization site maps to one of the PDES mechanisms K1–K9; the boundary is the LP, not the process. A forward's charge composes the backend's device time with measured host time, by one recurrence per runner |
| D10 | Attach at `ModelRunner.forward` via `--runner-qualname`; no ATOM change for the injection |
| D13 | Do not simulate the KV pool; run ATOM's real one |
| D14 | Substitute the five device readings, never the arithmetic |
| D18 | Capture with dispatch mode + FakeTensor at concrete shapes, one graph per decode width and prefill (T, B) |
| D19 | Hierarchical, concrete, stream-annotated IR; no branches in the IR — applicability is a discrete key and the captured shape |
| D20 | Opaque leaves are priced, not decomposed; each carries a stated parameter extractor |
| D28 | Stamps on the **real** endpoint, both directions, in carriers a real server ignores: a `tracestate` entry in, SSE comment lines out |
| D30 | Ride the simulated timeline on carriers Atomesh already forwards, `kv_transfer_params` on the prefill-to-decode hop among them; Atomesh needs zero changes |
| D36 | Two axes: a backend's granularity, step-level or op-level, and each term's method, analytical, declared, measured or estimated; fallback runs only along method inside one granularity. Compass models a device it has been measured on |
| D37 | The tool tells the user what to measure: the backend that needs a measurement plans it |
| D45 | The real-vs-real spread is the tolerance; a metric must be stable, and sensitivity is deferred |
| D109 | One `compass advice` command searches a user's configuration space by simulation and shows each point with its SLO mark, recommending none (D111); the calibration it lacks stays apart (D108) |
| D3.2 | Always-on causality detectors: a straggler, checked on receipt and at each drain, fails the run rather than warning; a stall the Clock Authority cannot see waits for ever and prints one `DIAG_S` diagnostic, never aborting; a CI clock-source lint |
| D3.3 | The Clock Authority ships two deployment forms from one implementation: co-hosted by default, standalone for multi-container runs |
| D43.1 | ATOM's suite is a merge gate on every Compass change, unmodified, in two gates: a CPU gate (every test file outside `tests/plugin/` and `cpu_gate_exclude.txt`, driver-free as a batch, held to green) on every landing batch, with only the test files a change adds or edits per task, and a GPU gate, less the files `gpu_gate_skip.txt` names for its GPU, judged as a delta against `gate_gpu.sh`'s recorded baseline, by an equality on a per-tree expectation rather than "no worse than", run on a landing batch that touches a GPU-gate trigger, which holds that change alone, and, as the superset, by hand about daily on the integration tip. The CPU gate **exits 98** rather than reporting "GPU not required" when it cannot tell; a passed GPU gate carries to a tree whose diff from the gated tree touches no GPU-gate trigger (#3590) |
| D67.1 | The analytical method's gate is a **bound**: on every measured step, at both granularities, analytical is at most measured; configuration ranking and measured over analytical are reported, not gated |
