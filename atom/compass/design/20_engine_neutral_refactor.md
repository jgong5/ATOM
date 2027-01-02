# ATOM Compass — Design Topic 20: An Engine-Neutral Core, its Engine Adapters and the Upstream RFC

**Status:** drafted 2026-12-14 by an AI assistant for the design issue
[#4815](https://github.com/jgong5/ATOM/issues/4815), under the umbrella
[#4814](https://github.com/jgong5/ATOM/issues/4814), whose requirement document this
topic implements. The refactor plan in [#4810](https://github.com/jgong5/ATOM/issues/4810)
(its Decision record and its two Rulings,
[first](https://github.com/jgong5/ATOM/issues/4810#issuecomment-7693705509) and
[second](https://github.com/jgong5/ATOM/issues/4810#issuecomment-7693706160), both
2026-12-14) binds it: every decision here either builds one of #4810's or settles what
#4810 left open, and the two
[Rulings on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7699275180)
([second](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7703218751)) bind it too.
Code is cited at `fork/feature/atomcompass_new` @ `68b7adb8f`, D138's census at
`e9e71dc48`, which changes no import the move table reads, and D182's at `d7c0db86c`,
with vLLM v0.35.0's and SGLang v1.0.0's sources. Its code tasks are cut from *Summary*.

Compass today lives in `atom/compass` (about 98k lines) and in four `atom/utils` modules,
and every part of it assumes ATOM is the engine under simulation and an AMD device is the
target. This topic moves it into a top-level `compass/` package of five layers, gives the
engine and the device each one seam, proves the engine seam with vLLM and SGLang, and
writes the RFC that takes stage 1 upstream.

Principles in force: agent-team's default list and this design's own (`README.md`,
*Design principles*), principles 1 and 9 now naming the engine under simulation rather
than ATOM. Principle 4 (clean abstractions over ad-hoc changes) overrides the default
"an abstraction waits until a second user needs it" where the alternative is an ad-hoc
change: vLLM and SGLang are the second and third users of every seam below.

---

## Scenarios

### 1. Stage 1 with no GPU: ATOM, Qwen3-8B, TP1, step roofline (A4)

`scripts/compass/acceptance/roofline_nogpu.sh` writes a run file naming the engine
`atom`, the device `mi308x`, `step_roofline: true`, no `store`, and the Qwen3-8B TP1
readings checked in beside it, marked `assumed` (D129). It runs the simulated serve twice
in the CPU gate container and compares the two runs' step tables (D135), each recorded by
the authority ATOM's frontend co-hosts (D126).

```mermaid
sequenceDiagram
    participant S as "roofline_nogpu.sh"
    participant H as "compass_harness (traffic LP)"
    participant F as "ATOM api_server (frontend LP)"
    participant E as "ATOM EngineCore (engine LP)"
    participant C as "compass.core runtime"
    participant P as "compass.pricing roofline"
    S->>F: "compass run, run file engine=atom"
    F->>C: "adapter atom: install hooks, topology(run)"
    E->>C: "install hooks, LP runtime, observers"
    E->>P: "build_backend(run, deployment)"
    H->>F: "requests stamped on the virtual clock"
    E->>P: "price(BatchView) per step"
    P-->>E: "StepCost"
    E->>C: "advance_to(now + dt)"
    S->>S: "second run, step table digests compared"
    S-->>S: "ROOFLINE_NOGPU_RC=0 DIGESTS_EQUAL=1"
```

### 2. The MVP: vLLM at TP2 in its own container (A5)

The pinned vLLM image (D134) runs with no GPU device, `compass` and `compass_harness`
installed editable. vLLM loads the compass plugins through its own entry points; each is a
no-op unless the run file's environment variable is set. Before vLLM starts, `mvp.sh`
starts the run's authority process, `python -m compass.tools.authority`, which records
the step table (D126).

```mermaid
flowchart TD
    A["mvp.sh vllm tp2"] --> R["python -m compass.tools.authority: L0's recording authority over topology(run)"]
    A --> B["vllm serve, run env set"]
    B --> C["general plugin: hooks.install(vLLM clock modules)"]
    B --> D["platform plugin: device declared from the run's device file"]
    B --> E["worker class: compass worker, model on meta"]
    C --> F["frontend LP and engine LP from topology(run)"]
    E --> G["scheduler output to BatchView, walker to Modules"]
    G --> H["build_backend: step roofline"]
    H --> I["each step charged on the engine LP"]
    F --> J["harness drives the workload on the virtual clock"]
    F -->|"grants over the clock transport"| R
    I --> R
    J --> R
    R --> K["step table written at the finish, two runs, digests compared"]
    K --> L["clock_scan over vLLM sources"]
    L --> M["MVP_RC=0 DIGESTS_EQUAL=1 UNHOOKED_TIME_READS=0"]
```

The TP2 workers sit behind the engine core's barrier and join its LP, as ATOM's do
(`01` D3); the step roofline prices the all-reduce from the device file.

### 3. The MVP: SGLang at DP2 x TP1 (A5)

SGLang's data-parallel controller and its two schedulers are declared in
`compass/engines/sglang/topology.py` over constructs L0 already has (D127, D134): no L0
change. Each scheduler's step is priced as scenario 2's, the same authority process
records the step table, and the scan runs over SGLang's sources.

```mermaid
flowchart TD
    A["mvp.sh sglang dp2"] --> R["python -m compass.tools.authority: L0's recording authority over topology(run)"]
    A --> B["sglang serve, run env set"]
    B --> C["sglang.srt.plugins entry: hooks installed, runner replaced"]
    B --> D["engines/sglang/topology.py: the controller LP and two scheduler LPs"]
    D --> E["L0's DP-group and independent-LP constructs, unchanged"]
    C --> F["each scheduler's step priced by the step roofline"]
    E --> F
    F -->|"grants over the clock transport"| R
    R --> G["step table written at the finish, two runs, digests compared"]
    G --> H["clock_scan over SGLang sources"]
    H --> I["MVP_RC=0 DIGESTS_EQUAL=1 UNHOOKED_TIME_READS=0"]
```

### 4. The core alone (A2)

`scripts/compass/acceptance/standalone.sh` makes a fresh virtualenv, installs torch (CPU
wheel), then `pip install ./compass`, imports every module under `compass.core`,
`compass.cost` and `compass.pricing`, and checks no `atom` module was loaded:
`STANDALONE_RC=0`.

```mermaid
flowchart LR
    A["standalone.sh"] --> B["fresh virtualenv, torch CPU wheel"]
    B --> C["pip install ./compass"]
    C --> D["walk_packages over compass.core, compass.cost, compass.pricing"]
    D --> E["no atom module in sys.modules"]
    E --> F["STANDALONE_RC=0"]
```

### 5. A layer violation (A1)

A change makes `compass.cost.registry` import `compass.engines.atom`. `lint-imports`
reports `compass-layers` broken; `tests/compass/test_layers.py`, which runs it, fails in
the task gate, which selects it for every change under `compass/`, and in the CPU gate
(D125). While the refactor runs, each contract carries an `ignore_imports` list of the
violations left; a task may delete lines from it, never add one, and the last task
deletes the lists.

```mermaid
flowchart LR
    A["compass.cost.registry imports compass.engines.atom"] --> B["the change touches compass/"]
    B --> C["gate_targeted.sh selects tests/compass/test_layers.py"]
    C --> D["lint-imports: compass-layers broken"]
    D --> E["GATE_TARGETED_RC is not 0, the task cannot pass"]
```

### 6. An NVIDIA device (A8)

`roofline_nogpu.sh --device h100` writes the same run file with the device `h100` and
`build_arch: gfx942`: ATOM builds its meta model at an AMD arch, and the roofline prices
that model's work on H100's datasheet. `h100.json` is a datasheet layer: it states the
vendor and H100's datasheet values, and no ROCm, aiter, RCCL or other software field. The
run's machine composes it with MI355X's committed `platform_readings` entry, assumed,
which states the roofline's derates, bandwidth curve and kernel floor and the
`software_pinned_to` map (D132).

```mermaid
flowchart LR
    A["roofline_nogpu.sh --device h100"] --> B["run file: device h100, build_arch gfx942"]
    B --> C["ATOM builds its meta model at gfx942"]
    B --> D["h100.json datasheet, vendor nvidia, composed with MI355X readings, assumed"]
    C --> E["Qwen3-8B's Modules priced on H100's datasheet"]
    D --> E
    E --> F["ROOFLINE_NOGPU_RC=0"]
```

### 7. A framework change (A6)

The SGLang adapter finds a process its plugin entry point does not reach. The fix is a
one-line import in `jgong5/sglang` branch `compass`, cut from `v1.0.0`, landed by the
owner. `compass/engines/sglang/HOOKS.md` gets a row: file, line range, reason. A6 reads
`git diff --stat v1.0.0..compass` against that table.

```mermaid
flowchart LR
    A["a process the entry point misses"] --> B["one-line import, jgong5/sglang branch compass"]
    B --> C["landed by the owner"]
    B --> D["HOOKS.md row: file, line range, reason"]
    C --> E["git diff --stat v1.0.0..compass"]
    D --> F["each changed range has its row: A6 met"]
    E --> F
```

### 8. Simulated against real (A7)

`mvp_compare.sh vllm tp1` on an MI308X node serves Qwen3-8B for real with the same
workload, then simulates it as scenario 2 with the MI308X device file, and prints TTFT,
TPOT and throughput side by side. It has no threshold, except under `LAWS`: each metric's
error then has a bar of 10%, and one past it exits 3 (D134).

```mermaid
flowchart LR
    A["mvp_compare.sh vllm tp1, MI308X node"] --> B["real vllm serve, the workload"]
    A --> C["simulated serve as scenario 2, mi308x.json"]
    B --> D["TTFT, TPOT, throughput side by side, exit 0"]
    C --> D
```

### 9. Nothing stops working (A3)

The move landed with `atom.compass` an alias of the moved modules, so every test and
`mock.patch` target on an old name resolved while the tasks rewrote the names (D124). The
alias is gone: an old name raises `ModuleNotFoundError`. The CPU gate runs on every
landing batch; the last task runs it on the tip against `68b7adb8f`.

```mermaid
flowchart LR
    A["the move, with atom.compass an alias"] --> B["each task rewrites the old names it touches"]
    B --> C["the last old names rewritten, the alias deleted"]
    C --> D["import atom.compass.run raises ModuleNotFoundError"]
    E["the last task: gate_cpu.sh on the tip and on 68b7adb8f"] --> F["GATE_CPU_RC=0, or only the expected failures"]
    D --> F
```

### 10. Extending Compass after the refactor

A new pricing plugin registers a builder in `compass/pricing/__init__.py` (D129); a new
execution path of one engine's model is a feature of that engine's provider (D130); a new
per-step observation registers an LP lifecycle observer (D126). None edits L0 or L1.

```mermaid
flowchart LR
    A["a new pricing plugin"] --> B["a builder in compass/pricing/__init__.py"]
    C["a new execution path of one engine"] --> D["a feature of that engine's provider"]
    E["a new per-step observation"] --> F["an LP lifecycle observer"]
    B --> G["L0 and L1 unchanged, contracts kept"]
    D --> G
    F --> G
```

### 11. The RFC (A9)

`compass/RFC.md` states the layers, the three extension points, the engine adapter
interface, stages 1 to 4 and the Metrics stage, stage 1 cut into PRs with line estimates,
and links A5's and A7's results (D137).

```mermaid
flowchart LR
    A["A5: mvp.sh results"] --> C["compass/RFC.md"]
    B["A7: mvp_compare.sh results"] --> C
    C --> D["layers, extension points, adapter interface"]
    C --> E["stages 1 to 4 and the Metrics stage"]
    C --> F["stage 1 in 3 to 6 PRs, each with its estimate"]
```

### 12. A tool module that runs ATOM, split (#4832)

After the move, `drive/serve.py` (it starts ATOM) and `drive/gpu.py` (it reads
rocm-smi, imports no `atom`, and `serve` imports it) both sit in
`compass/engines/atom/drive/`. The split (D138) keeps what only ATOM's commands read
there: `serve` and `gpu`'s preflight, `quiet`. The GPU checks that `serve` and the
engine-neutral `measure device` probe both read go to `compass/cost/node.py`, and
`gpu`'s `smi_gpus`, which nothing in the ATOM part reads, to `compass/tools/drive/gpu.py`.

```mermaid
flowchart TD
    CLI["tools/cli.py: compass run, compass measure device"] --> SERVE["engines/atom/drive/serve.py: serve"]
    CLI --> PROBE["tools/drive/measure_device.py"]
    SERVE --> GPUA["engines/atom/drive/gpu.py: quiet, the preflight"]
    SERVE --> NODE["cost/node.py: smi, hip_visible, kfd_pid, GpuRefusal"]
    GPUA --> NODE
    PROBE --> NODE
    TOOL["tools/drive/gpu.py: smi_gpus"] --> NODE
    NODE --> OK["no neutral part imports engines/atom, no adapter module imports tools: contracts kept"]
```

The neutral parts never call the ATOM part: a definition that did would be ATOM-bound
and stay. The CLI reaches both, downward.

### 13. vLLM prefill-decode, one instance a side, TP or DP (D182)

`mvp.sh vllm pd` starts two `vllm serve`, each with the deployment's own
`--kv-transfer-config` (`MoRIIOConnector`, READ mode, `kv_producer` or `kv_consumer`),
and atomesh with `--backend vllm --vllm-kv-connector moriio-read` (the connector's
default, `mooncake`, routes vLLM's push flow). The command lines are the real run's; under the
run the general plugin rebinds the connector's name to Compass's stand-in, which keeps
vLLM's scheduler half and prices the read. At DP2 a side, engine-P below is the prefill
rank that `kv_transfer_params` names, and engine-D the decode rank that frontend-D chose.

```mermaid
sequenceDiagram
    participant T as traffic
    participant FP as frontend-P
    participant EP as engine-P
    participant FD as frontend-D
    participant ED as engine-D
    T->>FP: http at router_s plus admission_s
    EP->>FP: first token and kv_transfer_params from request_finished
    FP->>FD: relay at router_s
    ED->>ED: allocate, then the read priced on the rank-pair Link
    ED->>EP: kv_read_done, prefill frees its blocks
    ED->>FD: tokens
    FD->>T: stream
```

### 14. SGLang prefill-decode, one instance a side, TP or DP (D182)

`mvp.sh sglang pd` starts two `sglang serve` with `--disaggregation-mode prefill` and
`decode` on the default `mooncake` backend, and atomesh with `--backend sglang`, which
sends each request to both at once with one `bootstrap_room`. Under the run `get_kv_class`
returns Compass's classes; SGLang's prefill and decode queues run as they are. At DP2 a
side, scheduler-P below is prefill rank `bootstrap_room % 2`, the rank prefill's DP
controller sends the request to and decode resolves, and scheduler-D the decode rank its
DP controller chose by the run file's `load_balance_method`, round robin by default.

```mermaid
sequenceDiagram
    participant T as traffic
    participant SP as scheduler-P
    participant SD as scheduler-D
    T->>SP: http to frontend-P, then the scheduler
    T->>SD: http to frontend-D, then the scheduler
    SD->>SP: kv_write_req, the decode pages and the metadata slot
    SP->>SP: prefill, then the write priced on the rank-pair Link
    SP->>SD: kv_write_done with the first token row
    SD->>T: stream through frontend-D
```

### 15. vLLM's two laws, from a recording serve to a run file (D134)

A real serve of the pinned image runs on one card with a recording worker. Held steps
label the device's time and free steps the host's, and each law is fitted on its own
labels. The step law takes its `k` from the held-out errors of one serve priced by the
others, before any serve is graded. A run file carries both.

```mermaid
flowchart TD
    A["vllm serve on a real card, eager, no profiler, --worker-cls the recording worker"] --> B["each step's rows as project.batch_view reads them"]
    B --> C["held step: a long kernel queued ahead"]
    B --> D["free step: nothing queued ahead"]
    C --> E["label D, the device's time"]
    D --> F["labels E, W_launch and W_post, the host's time"]
    E --> G["step law: prefill, mixed and decode vectors, one fit, k by held-out p90 over the recorded serves"]
    F --> H["host law: decode and prefill kinds"]
    D --> I["vLLM's own elapsed time checks the two laws together"]
    G --> I
    H --> I
    G --> J["run file: the step law and the host entry, each with its key and its node"]
    H --> J
    J --> K["simulated vllm serve: a setting that differs from a key is refused by name"]
    K --> L["mvp_compare.sh: a real serve at another PTL state stops, one on another node or card gets a warning naming both"]
```

### 16. A vLLM decode step that reads KV, priced by both laws (D134)

The read holds the launch, and the launch holds the output where it outlasts the device.
A step without a read goes straight from `execute_model` to its launch.

```mermaid
sequenceDiagram
    participant C as engine core
    participant L as launch, in the worker
    participant K as KV read
    participant G as device
    C->>L: execute_model, E after the schedule began and once the launch before has returned
    L->>K: the step's reads, before the forward
    K->>L: read_end, the last block has arrived
    L->>G: kernels launched one by one over W_launch
    G->>G: runs D from read_end, or from when the step before is done, the later
    L->>C: launch_end, sample_tokens returns
    G->>C: output ready once the device is done and launch_end has passed
    C->>C: W_post, then the tokens go to the frontend
```

### 17. An SGLang pass priced by both laws, a decode behind a decode (D134)

One thread runs SGLang's scheduler, so its host time and its waits are one clock. Under
the overlap schedule it launches a step before it reads the last one's result; with
`--disable-overlap-schedule` it reads the step it has just launched.

```mermaid
sequenceDiagram
    participant S as scheduler
    participant G as device
    Note over G: step n runs
    S->>S: E, intake and scheduling
    S->>G: launches step n+1 over W_launch
    G->>S: step n ends, its result is read
    G->>G: step n+1 runs its D, from the end of step n or its launch, the later
    S->>S: W_post, the tokens of step n go out
```

---

## D124. The package, its distribution and the move-only PR

**The package.** Compass becomes the top-level package `compass/` of this repository:

```
compass/
  pyproject.toml          the compass distribution
  core/                   L0
  cost/                   L1
  pricing/                L2  roofline/  step/  op/
  engines/                L3  atom/  vllm/  sglang/
  tools/                  L4
  RFC.md
atom/compass/design/      the design documents, nothing else
compass_harness/          its own distribution, unchanged in place
```

**The distribution.** `compass/pyproject.toml` maps the package to its own directory
(`[tool.setuptools] package-dir = {"compass" = "."}`), declares the third-party imports of
L0 to L2 (torch, numpy, scipy, pyzmq, msgspec) and owns no console script. A toy of that
layout installed as a wheel and as an editable install into a fresh virtualenv
(container, 2026-12-14). ATOM's root `pyproject.toml` adds `compass` and `compass.*` to
its `packages.find`, so `pip install -e .` and the `compass` console script
(`compass.tools.cli:main`) are unchanged.
*Rejected:* `atom` depending on a `compass` distribution: no index holds it, so the
repository's own `pip install -e .` would fail to resolve.

**The move.** One mechanical PR, held after approval until the owner names its landing
time (#4810's second Ruling). It moves every file of `atom/compass` but `design/` to its
layered path at once, by the table below, so in-flight branches meet one rename. Moving
flat first and per layer later was rejected: every moved file would be renamed twice,
and every in-flight M3 branch would conflict twice.

| From `atom/compass/` | To `compass/` | Layer |
|---|---|---|
| `clock/`, `clock_transport/`, `carriers.py`, `switches.py` | `core/` (same names) | L0 |
| `backends/{base,cost,shape,provenance,resolver,geometry,work,hull,json_file}.py` | `cost/` | L1 |
| `spec/`, `memory/`, `artifacts/`, `devices/`, `networks/` | `cost/` (same names) | L1 |
| `fit/device.py` | `cost/spec/fit_device.py` | L1 |
| `backends/step_roofline.py` | `pricing/roofline/step_roofline.py` | L2 |
| `backends/{step_stub,step_linear,step_linear_fit,step_linear_plan,step_grid,step_grid_fit,step_grid_plan,step_grid_residual,step_labels,accuracy,copy_contention}.py`, `fit/` but `device.py` and `ops.py`, `calib/`, `ingress.py` | `pricing/step/` (`fit/`, `calib/` as subpackages) | L2 |
| `backends/{op_graph,op_work,flydsl_signature}.py`, `fit/ops.py`, `ir/`, `capture/{__init__,graph,peers}.py` | `pricing/op/` (`ir/`, `capture/` as subpackages) | L2 |
| `backends/__init__.py` | `pricing/__init__.py` | L2 |
| `backends/{launch_features,mono}.py`, `run/`, `runner/`, `kv/`, `admit_params/` | `engines/atom/` (same names) | L3 |
| a module of `bench/`, `drive/`, `parity/`, `detect/`, `report/`, `validate/`, `advice/` that imports `atom` anywhere (at module level or in a function), or that a module going to `engines/atom/` imports anywhere, `cli.py` excepted | `engines/atom/<its subpackage>/`; `capture/{driverless,forward}.py` the same | L3 |
| `cli.py` and every other module of those subpackages | `tools/` (same subpackage) | L4 |

The rule is a fixpoint the script computes. Its import test excludes `atom.utils.clock`,
`atom.utils.compass_loop`, `atom.utils.time_shim` and `atom.utils.zmq_shim`, which become
L0 (D126, D128). At `68b7adb8f` (and at `07482fdc77`, which changes no file under
`atom/compass`, `atom/utils` or `compass_harness`) it sends to `engines/atom/`:
`advice/check.py`; `bench/{engine,measure,ops,ragged,ranks,replay,routing,window}.py`;
`capture/{driverless,forward}.py`; `detect/{determinism,scenario}.py`;
`drive/{aiter_jit,bundle,clock_pair,gpu,identity,jit_cache,lacking,measure_memory,memory_runner,on_arch,rapidserve_memory_runner,record,reuse,run,runfile,serve,shard_headers,sweep,sweep_plan}.py`;
`parity/{__init__,blocked,busy,client_run,holds,mono,replay,runner,served,traffic,writes}.py`
with `parity/blocked.cpp` and `parity/README.md`; `report/{extrapolation,split}.py`;
`validate/bound.py`. A subpackage split between the two layers gets an `__init__.py` on
the `engines/atom/` side. These 44 then split, each into the ATOM part that stays and
the engine-neutral parts that leave for `compass/tools/` or L1 (D138,
[Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7703218751)).

The rule follows the layering itself: imports only go down, so a module an L3 module
imports cannot stay in L4, and moving it in this PR renames it once, the reason per-layer
moves were rejected above. Moving only the modules that import `atom` at module level
leaves 64 imports from L3 to L4 and 35 `atom` imports in L4 at `68b7adb8f`, each a
second move later; this rule leaves two, both into `cli.py` (D136). `cli.py` stays in L4
because it dispatches every command. `artifacts/` sits in L1, not L4 as #4810's list has
it: a run reads the store from L2 and L3, and imports only go down
([Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7699275180), Q2).

The move's script, `scripts/compass/move_compass.py`, derived the table from these rules
and the tree, performed the move (#4876) with `git mv`, and was deleted with the alias (#5219).
It rewrote:

- every import of a moved module inside the moved package to its new name, the only
  import rewrite #4810's second Ruling allowed;
- every repository path naming a moved file in a file outside `atom/compass/` (scanners,
  gate selection, gate trigger lists, tests reading data files, scripts and skills), by
  the same table. No alias served a path, so without this the gate would have failed.
  The [Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7699275180)
  (Q1) settled it: these rewrites were script-generated like the import rewrites, so they
  counted no code line, and the reviewer reran the script for them too.

The reviewer reran the script on the PR's base and compared the result with the PR byte
for byte.

**The alias served the migration and is gone.** From the move until every caller used a
`compass` name, `atom.compass` was a `sys.modules` alias whose finder returned the moved
module for an old one, and four `atom/utils` modules kept the clock's old names the same
way, so tests, scripts and the ATOM runtime moved to the new names in the tasks that
touched them (#4810's second Ruling). The owner ruled its deletion on 2026-12-21 (#5219):
no module resolves under `atom.compass`, whose directory holds the design documents, and
one name reaches each module.

**What does not move.** `atom/compass/design/` stays, so the overlay's `design_entry`
and every brief citing a design document keep their paths; no acceptance item needs it
moved.

## D125. The layers and their contracts

| Layer | Package | Holds | May import |
|---|---|---|---|
| L0 core | `compass.core` | the clock authority and its recorder with the step table, its transport, the LP runtime, the event loop, the clock hooks, carriers, run-file reading | stdlib, torch, pyzmq, msgspec |
| L1 cost | `compass.cost` | `CostBackend`, `BatchView`, `StepCost`, `Provenance`, `Resolver`, `work` with the `Module` schema, `StepFallbackBackend`, the backend registry, the feature-provider interface, the spec and device data, the memory model, the artifact store, the record format (`records`), the measured node's readers (`node`), the extrapolation tally, the refusal base | L0 |
| L2 pricing | `compass.pricing.{roofline,step,op}` | one plugin each; none imports another | L0, L1 |
| L3 adapters | `compass.engines.{atom,vllm,sglang}` | each engine's adapter (D133), ATOM's with the ATOM parts of the tool modules that run ATOM (D124, D138); only `engines.atom` imports `atom`; no adapter imports another | L0 to L2 |
| L4 tools | `compass.tools` | the CLI, the tool modules that do not run ATOM, the neutral parts of those that do (D138), the clock scan | L0 to L3 |

`compass_harness`, the client adapter, is L3 by role and stays its own distribution,
depending on `compass` (D127).

The contracts, in the root `pyproject.toml` under `[tool.importlinter]`,
`root_packages = ["compass", "atom"]`. The first three are A1's:

- `compass-layers`, a `layers` contract: `compass.tools`, `compass.engines`,
  `compass.pricing`, `compass.cost`, `compass.core`, top to bottom;
- `compass-no-atom`, a `forbidden` contract: `compass.core`, `compass.cost`,
  `compass.pricing` and `compass.tools` may not import `atom`, with
  `allow_indirect_imports = true`. Each MVP adapter's first task adds its package
  (`compass.engines.vllm` in W20, `compass.engines.sglang` in W22): import-linter 2.17
  refuses a contract naming a module that does not exist (toy, container, 2026-12-14);
- `compass-pricing-independent`, an `independence` contract over
  `compass.pricing.roofline`, `compass.pricing.step` and `compass.pricing.op`;
- `compass-engines-independent`, an `independence` contract over `compass.engines.*`
  ([Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7703218751)).
  The wildcard names the adapters present: it lands in W2 over `engines.atom` alone, kept,
  and holds each MVP adapter as its package lands (toy, container, 2026-12-14);
- `compass-tools-acyclic`, an `acyclic_siblings` contract, ancestor `compass.tools`,
  `depth = 0`: no import cycle among the subpackages and modules directly under it (D136);
- `compass-drive-not-validate`, a `forbidden` contract: `compass.engines.atom.drive` may
  not import `compass.engines.atom.validate`, chains included (D136).

**Direct imports only in `compass-no-atom`.** import-linter 2.17's `forbidden` contract
counts indirect chains unless `allow_indirect_imports` is set, and L4 importing
`compass.engines.atom`, which imports `atom`, is such a chain: the CLI and the tools that
run ATOM take it on purpose (`advice/simulate.py` imports `drive/serve.py`, which moves
to `engines/atom/`). A1 reads "no compass layer but the ATOM adapter imports `atom`", a
direct import. L0 to L2 lose nothing: an indirect chain from them to `atom` passes either
through a module of theirs that imports `atom` directly, which this contract breaks, or
through L3 or L4, which `compass-layers` (chains included) breaks. What direct imports
leave, an MVP adapter reaching `atom` through `compass.engines.atom`, is a chain between
two adapters, which `compass-engines-independent` breaks, chains counted by default:
`compass/engines/__init__.py` reaches the adapters only through `importlib` (D133), and an
adapter's other paths run through L0 to L2, which cannot import L3. *Rejected:*
indirect chains forbidden, with L4 reaching ATOM only through
`importlib` in `adapter("atom")`: import-linter does not see a dynamic import, so the
edges the contracts exist to check would leave the graph.

**The task gate reaches the contracts.** `tests/compass/test_layers.py` runs
`lint-imports` from the repository root and passes when it exits 0; the CPU gate runs it
with the suite. `gate_targeted.sh` runs only the test files a change adds or edits, so
the contracts' task adds a rule there: a change touching `compass/` or the root
`pyproject.toml` also selects `tests/compass/test_layers.py`.
`scripts/compass/cpu_gate_aiperf_deps.txt` pins `import-linter==2.17`. *Rejected:*
naming the test in each brief's targeted command, which a brief can forget, and which
runs nothing when the change edits no test file (`gate_targeted.sh` stops at `select:
none`); and a step in `gate_cpu.sh`, which the task gate does not run.

The first four contracts land in the task after the move, each with `ignore_imports`
listing every violation at that head, written by `scripts/compass/layer_ignores.py`. Every
later task deletes the lines it resolves and adds none; the last task deletes the lists
(A1). The two cycle contracts land with W31, which breaks both cycles, with no list.
Adding the contracts only at the end was rejected: the tasks between would reshape
imports with nothing checking them.

**What the lists hold at the move, and which task empties each class.** Read off
`68b7adb8f` under the move table; *Summary*'s tasks own the rows.

| Class | Imports (importer → imported) | Removed by |
|---|---|---|
| L0 → `atom`: the runtime's present module | `carriers.py` (`channel_of`, in a function), `clock_transport/service.py` (`DIAG_S`) → `atom.utils.clock` | W3 (D126) |
| L0 → L3: the event loop's ATOM parts | `atom/utils/compass_loop.py` → `parity`, `run` (`fe_fastpaths`, the intake and relay terms `http_intake*`, `http_stream`, `relay*`, `stamp_router_conn`, `handoff`), `atom.model_engine` | W5 (D126) |
| L2 → the roofline's shared code | `op_graph`, `op_work`, `capture/__init__` (`micro_batches`) and `accuracy` (`StepFallbackBackend`) → `step_roofline` | W9 (D129) |
| L2 → the pricing root | `accuracy`, `capture/__init__` → `backends/__init__`'s re-exports | W10 (D129) |
| L2 → ATOM's backend builders | `fit/{publish,samples}` → `run.step_grid` | W10 (D129) |
| L2 → ATOM's step features | `step_labels`, `step_linear`, `step_linear_fit`, `fit/{host,host_blocks,samples}` → `launch_features`, `mono`; `fit/samples`, `capture/__init__` → `validate/bound._split` (ATOM's two-batch-overlap split) | W11 (D130) |
| L2 → the record format | `fit/{host,host_blocks,samples,publish,steps}`, `calib/check` → `parity` (`served`, `client_run.RAW`, `busy`, `ARRIVALS`), `run` (`DP_WAKE`, `INTAKE_RECORD`, `LOCAL`, `TOKENIZER_RECORD`, `source_root`, `_file_digest`), `drive/identity.PTL_CHANGES`, `drive/aiter_jit`, `validate/runs` | W15 (D136) |
| step and op plugins → each other | `step_labels`, `fit/host` → `flydsl_signature`; `fit/ops` ↔ `fit/{publish,samples}`; `capture/__init__` → `step_labels` | W15 (D136) |
| L2 → ATOM's drivers and `atom` | `fit/ops` → `bench/ops`; `fit/steps` → `bench/measure`, `atom.config`; `fit/launch_pool` → `runner/pp_send`; `calib/deploy` → `drive/runfile`; `capture/__init__` → `capture/{driverless,forward}`, `run`; `capture/peers` → `atom.model_ops`, `atom.utils` | W16 (D136) |
| L3 → L4 | `drive/record` (`OPS`), `validate/bound` (`refusing`) → `cli` | W16 (D136) |

The event-loop row has no ignore line: `atom/utils/compass_loop.py` is outside every
contract until W5 moves its engine-neutral part into `compass.core`, so no list can hold
those imports, and W5's split, not a deleted line, removes them.
L4 importing `compass.engines.atom` is allowed and has no row. `compass_harness` is
outside the contracts; W4 removes its `atom` imports (D127).

## D126. L0: the LP runtime, the event loop, the run file and lifecycle observers

**What moves into L0.**

| From | To |
|---|---|
| `atom/utils/clock.py` (`LPRuntime`, the wrapped sockets and queues) | `compass/core/runtime.py` |
| the engine-neutral part of `atom/utils/compass_loop.py` (`CompassEventLoop`, `HttpChannel`) | `compass/core/loop.py` |
| its ATOM parts (front-end fast paths, the intake and relay terms it reads from `run`, `stamp_router_conn`, the handoff references, `engine_core_mgr`, parity, the API server's executor job names and periodic timers, the shipped admit parameters' directory, `--timeout-keep-alive` and its default, the early-handoff header) | `compass/engines/atom/loop.py`, registered with the loop; an engine without an early handoff registers no header. L0 logs to its own `compass` logger, which the run package (`compass/engines/atom/run/__init__.py`), imported by every process of an ATOM run, hangs under ATOM's `atom` logger |
| `atom/utils/time_shim.py`, `atom/utils/zmq_shim.py` | `compass/core/time_shim.py`, `compass/core/zmq_shim.py` (D128) |
| `run.spec` (its checks of the keys every engine reads; ATOM's keys stay checked in `run.spec`), `run.ENV`, `run.CLOCK_ENV` (`atom/compass/run/__init__.py`) | `compass/core/runfile.py` |

`atom/utils/clock.py` imports only `atom.compass.clock` today, and `compass_harness`
needs exactly the runtime, the transport, the carriers and the run file (its
`traffic_lp.py` and `transport.py`), so these are the core an engine-free process needs.
`carriers.py` (`channel_of`) and `clock_transport/service.py` (`DIAG_S`), already L0,
read the runtime at its present path and import it from `compass/core/runtime.py` in the
same task. Leaving the runtime in `atom/utils` was rejected: the core would need ATOM
installed, which A2 forbids. The environment variables keep their names (`ATOM_COMPASS_RUN`,
`ATOM_COMPASS_CLOCK_ENDPOINT`): the CLI stays compatible.

**LP lifecycle observers.** `LPRuntime.observe(event, fn)` registers `fn(runtime)` for
one of three events: `start` (as the LP enters its run), `step` (before each step the owner
takes) and `hand_in` (before the final hand-in of a client run's summary). Observers run
in registration order; an observer's exception fails the run (fail fast). The four direct
calls in `atom/compass/run/__init__.py` (`metrics.Sampler` with
`metrics.sample_frontend` in `frontend`, `metrics.Sampler` in `engine`,
`metrics.sample_engine` in `engine_loop`, `Sampler.final`) become one observer ATOM's
adapter registers, and L0 no longer names Prometheus. *Rejected:* observers passed to
`LPRuntime`'s constructor, which every constructing site would then have to know.

**The recording authority.** Every run's step table, the one A4's and A5's digests read
(D135), is recorded by the clock authority, so the recorder is L0's, beside
`ClockAuthority`, for every engine. Today it is ATOM's: `run/__init__.py`'s
`_RecordingAuthority`, over `detect/determinism.py`'s `StepTable`, hosted by ATOM's
`frontend` or by `authority()` (`python -m atom.compass.run`), and
`compass-engines-independent` keeps the MVP adapters off all three. The step table
module becomes `compass/core/step_table.py` whole (D138), because `compare_step_tables`
parses the text `StepTable` writes, and the recorder splits:

| Part | Holds | Goes to |
|---|---|---|
| engine-neutral | a row per grant and per release, a `frontend` LP's stop, the client runs' wall time, the finish, the step table written at each client run's end and at the finish | `compass/core/recording.py`: `RecordingAuthority(ClockAuthority)`, built from the run file, the channel table and members (D127) and the configuration header |
| ATOM's | the source root it reads from `atom`, the hand-ins, the run and client-run summaries, and the header's input digests (a step grid's store, carried laws, an acceptance record) | a subclass in `compass/engines/atom/run/`, called at each client run's end and at the finish |

`FRONTEND` and `TRAFFIC` join L0's channel vocabulary, and every adapter's topology names
the LP of its HTTP server `frontend`, so a stop reads alike on every engine. The header's
engine-neutral part, the run file less its per-run keys (`PER_RUN`), goes to
`runfile.py`.

ATOM's hosts are unchanged: its frontend co-hosts the authority in a single-instance run,
and `python -m atom.compass.run` hosts it beside the engines otherwise. An MVP run's
authority is its own process, `python -m compass.tools.authority --compass-run <run>
--compass-clock-endpoint <endpoint>`, which `mvp.sh` starts before the engine as
`deploy.sh` starts ATOM's: it builds L0's recorder over `compass.engines.topology(run)`,
serves it, writes the out_dir's `authority_endpoint.txt`, and writes the step table at
the finish. It sits in L4 because it reads the adapter's topology; the MVP processes
reach it over the clock transport and import none of it. *Rejected:* each MVP adapter
co-hosting the authority in its engine's API server as ATOM's frontend does, a hook in a
process a separate one serves with none, which A6's hook maps would carry for nothing.

## D127. LP topology comes from the adapter

`compass/core/clock/channels.py` keeps the channel vocabulary (`Channel`,
`ChannelTable`, `ReceiveMode`, `kind_of`, `DecodeLead`); the table builders that name
ATOM's processes (`single_engine_table`, `prefill_decode_table`, `add_lmcache`,
`add_mooncake_store` and their helpers) move to `compass/engines/atom/topology.py`.

`compass.engines.topology(run)` reads the run file's `engine` (absent: `atom`, so every
existing run file keeps working) and calls that adapter's `topology` module, which
imports no engine. It gives the channel table and its members, the DP ranks the table's
`#dp<r>` tags name (`run/__init__.py`'s `_members`, which moves with the builders), which
the recording authority reads (D126). Every LP builds its table this way, the traffic LP
in `compass_harness` included. The harness then
imports only `compass` and `aiperf`, and its `pyproject.toml` depends on `compass`; the
encoding ingress it prices (`ingress.py`) is a fitted law and sits in
`compass/pricing/step/`.
*Rejected:* the clock authority sending each LP its table when the LP binds, a protocol
change to every LP for no gain.

## D128. Clock hooks: runtime patching from a declared list, and a scan

**The installer.** `compass.core.hooks.install(modules)` takes an adapter's declared
mapping from module name to the names it hooks and, in each listed module's namespace,
rebinds:

- `time` to `compass.core.time_shim`, and every global bound to `time.time`,
  `time.monotonic` or `time.perf_counter` or their `_ns` forms (as `from time import
  monotonic` binds it) to the shim's reader;
- `datetime` to `compass.core.datetime_shim`, and a global bound to the `datetime.datetime`
  class (as `from datetime import datetime` binds it) to the shim's class stand-in, whose
  `now`, `utcnow` and `today` read the wall time at the LP clock and whose every other
  attribute and call is the standard class's, so the values it builds are standard ones;
- `zmq` to `compass.core.zmq_shim`, whose sockets and pollers are the runtime's wrapped
  ones;
- the asyncio loop factory the module starts its server with to
  `compass.core.loop.CompassEventLoop`.

A module already imported is patched at once; one not yet imported is patched right after
its import, by a post-import hook. Without a run (`ATOM_COMPASS_RUN` unset) `install`
returns at once, so a real run's modules are untouched. The shims behave as today's
`atom/utils` ones: on a real clock read, the LP clock while a runtime is installed. Every
read of what time it is or how long something took takes it, the nanosecond forms in
integer nanoseconds and `clock_gettime` for a wall or monotonic clock id; the CPU clocks
(`process_time`, `thread_time`, the CPU-time clock ids) stay real, as host CPU time is
not modelled. The calendar reads `ctime`, `localtime`, `gmtime`, `asctime` and `strftime`
take it as the current time when given none, or a `None` the standard one accepts, and
convert a time they are given as the standard ones do. `install` refuses a global bound to
one of the five itself (`from time import ctime`), and `datetime.date` stays the standard
class.
*Rejected:* replacing `sys.modules["time"]` for the process, which reaches every library
loaded in it and the reads that must stay real (the `DIAG_S` stall diagnostic).

**The scan.** `compass/tools/clock_scan.py`, grown from `tests/compass/clock_source.py`,
parses an engine's source tree and reports each real clock read that is outside the
adapter's listed modules, or in a form the installer cannot reach (a default argument, a
class attribute, an argument of a call such as `functools.partial`, a side of an `or`, an
`and` or a conditional), and not on the adapter's allow-list with its reason. A calendar read
counts when it is given no time, unless made through a listed module's `time`;
`datetime.date.today` always counts. It prints `UNHOOKED_TIME_READS=<n>`;
`tests/compass/test_clock_source_lint.py` keeps its checks over ATOM by calling it.
*Rejected:* a runtime trap on real clock reads, which sees only the paths a run executes.

**ATOM moves to the same mechanism.** The ATOM lines that use `time_shim`, `zmq_shim`
or a `clock` function (73 at `68b7adb8f`, about 30 files) go back to the standard library,
and their modules join `compass/engines/atom/clock_modules.py`. What stays a source hook
is what carries Compass semantics beyond a clock read: the run's context managers
(`compass_run.frontend`, `engine`, `engine_loop`, `tokenizer`, `frontend_done`), the relay
and reply queues, `charge`, `finish`, `idle`, `name_endpoints`, the `--compass-run` flags,
the connector factory entry and the two runner qualnames in `atom/config.py`.
`compass/engines/atom/HOOKS.md` lists them. Patching those too was rejected: a patch into
ATOM's own functions breaks silently when the function changes, while a patched standard
library name cannot.

**What this revises in `01`.** D1's change 2 and D9's item 2, clock-read substitution at
each business-logic site, become a rebinding at run time from the declared module list;
D9's note that no ATOM class is monkeypatched at import holds for classes, while the
installer now rebinds module globals; D1's detector (3), the clock-source audit, becomes
the scan, its allow-list per adapter. #4810's Decision record settles all three ("Python
components are patched at runtime from a declared module list, with a static scan"), and
its first Ruling makes that record binding.

**Native components.** A clock read in Rust or C++ is out of the installer's and the
scan's reach, and gets a source change, as #4810 rules: in the engine's fork, listed in
its `HOOKS.md` (A6), for vLLM and SGLang; in this repository for ATOM, whose native
components keep their present treatment (atomesh off the virtual clock by `01` D7's flags,
`parity/blocked.cpp` timing real HIP calls on a real run only).

## D129. The backend registry and `build_backend`

`compass/cost/registry.py` holds `BUILDERS: dict[str, Builder]` and
`build_backend(run, deployment) -> CostBackend`. A builder is
`(entry, deployment) -> CostBackend`; `entry` is the run file's value under the builder's
key. `compass/pricing/__init__.py` registers `step_roofline`, `step_stub`, `step_linear`,
`step_grid` and `op_graph`, each importing its plugin only when built. `build_backend`
applies today's rules from `atom/compass/run/__init__.py`'s `runner`: one priced key, or
`step_roofline: true` alone; `step_roofline: true` beside a key, and `step_grid` always,
wrap it in `StepFallbackBackend` with the roofline.

`compass/cost/deployment.py`'s `Deployment` is what a builder may read of the engine, as
plain fields the adapter fills: TP, PP and the stage, DP and whether attention is
data-parallel, the EP width, the walked `Module` list, the hidden size, the drafter, the
P/D side, the machine spec and the feature provider (D130). A builder never sees an
engine config.

Today's two builders outside `backends/` become registered ones: `run/step_grid.py`
`load` the `step_grid` builder in `compass/pricing/step/`, with the grid keys its callers
read (`keyed`, `keyed_of`), and `run/__init__.py` `op_graph` the `op_graph` builder in
`compass/pricing/op/`; what each reads of ATOM (the driverless arch install, the config)
reaches it through `Deployment`. Every construction site then calls `build_backend`:
`run/__init__.py` `runner`; `topology.py` `least_output_step`; `drive/run.py` `check`;
`drive/lacking.py` `lacking`; `validate/__main__.py` `_op_graph` and `_grid`;
`validate/bound.py` `backends`; `calib/columns.py`; `calib/engine.py`;
`parity/recurrence.py` `priced`; `backends/accuracy.py` `run_accuracy`. A plugin imports
what it needs from the defining module, never through `compass/pricing/__init__.py`,
whose builders import every plugin: through it, one plugin would reach another.
*Rejected:* entry-point discovery, which #4810 defers until an out-of-tree plugin exists.

**L1 receives what L2 shared.** `step_roofline.Module` and the helpers `op_work` and
`op_graph` import from `step_roofline` (`_reads`, `micro_batches`, `overlap`,
`_index_scores`, `_sparse_products`, `_work`, `routing_rows`) move into
`compass/cost/work.py`; `StepFallbackBackend` moves to `compass/cost/fallback.py`. Then
no plugin imports another.

**Readings without a store.** A run file may carry its `memory_readings` member, a path
that exists today (`run/memory.py`, `carried_by`); `store` becomes optional when it does.
Stage 1's Qwen3-8B TP1 member is taken once with `compass measure memory` on an MI308X
node, checked in beside `roofline_nogpu.sh`, and marked `assumed` with that origin for
every device it is used on. An analytical reading was rejected: nothing derives the
driver and collective reserve.

## D130. Step feature providers

`compass/cost/features.py` holds the interface #4810 names, generalised from
`backends/launch_features.py`'s `LaunchFeatures`:

```python
class FeatureProvider:
    features: tuple[str, ...]          # what it declares; empty for the default
    routes: tuple[str, ...]            # the routes a plan may take a step on
    def install(self, runner) -> None  # before a recorded run's first step: watch its path
    def recorded(self, runner) -> dict # the graphs the record names for the run
    def observe(self, runner) -> dict  # on a real step: the path it took
    def predict(self, view, graphs) -> dict  # on a simulated step, from its BatchView
    def split(self, lines)             # a step's two micro-batches from its ranks' lines, or None
    def routing(self, graphs)          # the routing plan the graph sets state, or None
    def routed(self, plan) -> FeatureProvider  # this provider routing under `plan`
    def route(self, view)              # (target, draft) route of a view under the plan, or None
    def route_of(self, launch)         # the route a recorded step's features state, or None
    def floored(self, record, floor) -> list[dict]  # per line of a trace run's record, its drafter busy time less the profiler's floor
```

The five before `floored` are how the step backends and labels ask the provider for the
micro-batch split and the mono route; the default answers None, or itself for
`routed`. *Revised (2026-12-20, #4855,
[Ruling](https://github.com/jgong5/ATOM/pull/5139#issuecomment-7879553887)):* `floored`
is how the step fit (`fit/publish.py`) reads a trace run's drafter busy time less the
profiler's floor without importing ATOM: ATOM's provider answers with
`parity/busy.py`'s walk over ATOM's kineto trace, which stays in ATOM's adapter
(D136, D138), and the default refuses, naming the record. If spike
[#4332](https://github.com/jgong5/ATOM/issues/4332) retires trace-run prefill labels,
the method goes with them.

`install` and `recorded` keep `LaunchFeatures`' contract: `parity/__init__.py`'s
`StepRecording` calls both on a recorded run, and `parity/mono.py`'s `Recording` wraps a
base provider's two with the mono plan. The registry is keyed by `(engine,
architecture)`, and its default declares nothing. ATOM's providers (`DeepseekV41`,
`DeepseekV4`, `Mono`, `LongContext`, `ShortLaunch`'s ATOM part), `backends/mono.py` and
`parity/mono.py`'s `Recording` move to `compass/engines/atom/features.py`, and so does the
two-batch-overlap split (`validate/bound.py` `_split`), ATOM's micro-batch feature, which
`fit/samples.py` and `capture/__init__.py` then ask the provider for. The two features
read off a view alone (`SHORT`, `LONG_CONTEXT`) stay with the step plugin.
`BatchView.mono` goes: the step backends ask the deployment's provider for the mono route
instead of the view carrying it. *Rejected:* a feature mapping on `BatchView`, the
free-form extras field #4810 rules out.

## D131. `BatchView`'s engine-neutral fields

A checked-in script, `scripts/compass/rename_batchview.py`, renames the fields across
`compass/`, `tests/compass/` and `scripts/compass/*.py` at once; its output is generated (#1196). The renames:

| Today | Neutral name |
|---|---|
| `capture_rung` | `graph_rows` |
| `moe_rows`, `draft_moe_rows` | `moe_routed_rows`, `draft_moe_routed_rows` |
| `tbo_tokens` | `micro_batch_tokens` |
| `kda` | `recurrent_state` |
| `mono` | removed (D130) |

The other fields already name what they count (`draft_*`, `group_*`, `dp_*`,
`image_tokens`, `prefill_duty`, `skips_attention`) and stay. Keeping the old names as
aliases was rejected: every field would answer to two names.

## D132. The device schema, vendor-neutral, and an NVIDIA device

In `compass/cost/spec/fields.py`:

- `device.vendor` is required (`amd`, `nvidia`), and the existing device files gain it;
- `device.software_pinned_to` becomes one field of kind map, `{name: version}`, at least
  one entry, in place of the four required `rocm`, `aiter`, `rccl`, `torch` fields;
  `artifacts/keys.py` keys on the whole map;
- `interconnect.intra_node.pp.<carrier>.*` takes any carrier name a device file states,
  in place of the fixed `rccl` and `gloo`; the engine names the carrier it sends on;
- the arch tables in `capture/driverless.py` (`DEVICES`, `NAMES`, `PROPERTIES`,
  `REVISIONS`) become optional device fields (`device.compute_units`,
  `device.capability`, `device.product_name`, `device.properties.*`,
  `device.revision`), and `capture` and `validate/project.py` read them from the spec.

**The readers of the fixed pins and carriers**, each changed in the same task:

| Reader | Reads | Change |
|---|---|---|
| `spec/fields.py` | `PINNED`, the four pin fields, the carrier loop over `rccl` and `gloo` | the map field and named carriers above |
| `spec/layers.py` | writes each pin from an artifact key's `software_stack` and `torch` | writes the map's entries |
| `artifacts/keys.py` `platform_of` and the machine key | the pins by `PINNED`, `torch` apart | the map in its own order, a device file's as the file lists it; `torch` an axis only where stated; a spec whose map pins no `torch` refuses its platform by name |
| `run/__init__.py` `with_aiter` | sets `software_pinned_to["aiter"]` | unchanged on a map; refuses a device without an `aiter` entry by name |
| `drive/identity.py` `_stack` | rocm, aiter, rccl and torch from the process | unchanged: ATOM's stack on an AMD card, written as the map's entries |
| `report/html.py` `_stack` | the pins as a mapping | none |
| `runner/pp_send.py`, `runner/overrides.py`, `parity/recurrence.py` | `rccl` and `gloo` as the carriers ATOM sends on | read `interconnect.intra_node.pp.<carrier>` for the carrier named; a device file without it refuses the PP run by name |
| `drive/pp_probe.py` | probes `rccl` and `gloo` | unchanged: it measures ATOM's two carriers on an AMD node |

**The roofline keeps its terms.** The per-format derates (`device.compute.derate.<format>`,
`device.memory.derate`), the bandwidth curve (`device.memory.bandwidth_curve`) and the
kernel floor (`device.kernel_floor_s`) stay as they are; no per-op-class constant is added
(#4810). A device file is a datasheet layer (`spec/layers.py` `DATASHEET`) and states none
of them: they and `software_pinned_to` come from the `platform_readings` entry the machine
is composed with (`layers.composed`). H100 has no measured entry, so its run composes
`h100.json` with MI355X's, every reading `assumed` (`fit_device.assumed_entry`).

`compass/cost/devices/h100.json` states H100 SXM's datasheet values, each `datasheet`
with its source. *Rejected:* an NVIDIA schema beside the AMD one, two schemas for one
question.

**An engine on a device it does not build for.** ATOM's meta build asks aiter's arch
probes, which the simulated runner answers with the device's arch
(`runner/overrides.py`, `simulated_arch`). On a device whose vendor ATOM does not build
for, the run file states `build_arch`, the arch ATOM builds at; without it the run
refuses by name, and the run's summary reports it. A8 then prices ATOM's Qwen3-8B
module list on H100. *Rejected:* refusing a non-AMD device in ATOM, which A8 could not
pass (*Low confidence*).

**Stage 1's probes.** `compass measure device` and `compass measure memory` ship in stage 1
as optional probes (#4810): a stage-1 run takes `assumed` readings and derates from its
data files without them (D129), and a probe's reading replaces an `assumed` one where a
user runs it.

## D133. The engine adapter interface

`compass/engines/__init__.py`:

```python
@dataclass(frozen=True)
class EngineAdapter:
    name: str
    topology: Callable[[dict], tuple[ChannelTable, dict | None]]  # run file -> LP channels, members (D127)
    clock_modules: Mapping[str, tuple[str, ...]]       # module -> hooked names (D128)
    project: Callable[..., BatchView]                  # scheduled batch -> BatchView
    walk: Callable[..., list[Module]]                  # meta model -> Modules
    features: Mapping[str, FeatureProvider]            # architecture -> provider (D130)
    metrics: Callable | None = None                    # the Metrics stage's sampler
    kv_connector: str | None = None                    # stage 2's connector module

def adapter(name: str) -> EngineAdapter: ...           # imports compass.engines.<name>
```

Every part #4810 lists but the runner has a field; the frozen dataclass refuses an adapter
missing one. The runner has no field: each engine replaces its model runner through its own
entry point (ATOM's `run.runner(model_runner, tree)`, vLLM's `--worker-cls`, SGLang's plugin
entry), and no generic code calls it with a process role ([Ruling on #5114](https://github.com/jgong5/ATOM/pull/5114#issuecomment-7868739834)).
The optional two stay `None` in the MVP adapters (the Metrics stage and stage 2 are out
of scope). *Rejected:* an abstract base class each adapter subclasses, which checks
nothing until a method is called.

The contract each part keeps, so an adapter is held to it rather than to ATOM's code:

- **The runner seam**, each engine's own entry point, keeps this contract though no field
  holds it: the model is built on the meta device, no weight byte is read, no device is touched
  (principle 2); the readings the engine's own KV sizing takes are substituted from the
  run's `memory_readings`, its arithmetic run unchanged (`03` D14); each forward returns
  a correctly shaped output and charges the backend's seconds on the LP clock.
- **project** reads the integers off the engine's scheduled batch into a `BatchView`
  (D131), one row a request.
- **walk** matches the engine's layer types (linear, fused MoE, attention, embedding,
  norm) to L1 `Module`s; a layer with parameters it does not match refuses the run by its
  class name. *Revised (2026-12-29, #6382,
  [Ruling](https://github.com/jgong5/ATOM/issues/6382#issuecomment-8173240800)):* a model's own
  attention or decoder layer may be a layer type of the walk too. It is listed by its full
  class name where its `forward` changes what its layers launch and the layers do not show
  it, with a comment that says what. No other model class is matched. Finding the ones not
  listed is a spike, #6617. *Revised (2026-12-29, #6619,
  [Ruling](https://github.com/jgong5/ATOM/issues/6619#issuecomment-8176453598)):* those limits
  are the vLLM and SGLang walk's. ATOM's own walk may match any class of ATOM's models: whole
  models, drafters, feed-forward and MoE blocks. Each is listed by its full class name, with
  a comment that says why: a launch no layer shows, a form the walk refuses, or a part it
  must skip or count once. `mono_plan.py` may look up a whole model by its bare class name.
- **topology** declares the engine's processes as LPs over L0's constructs; DP2 needing
  an L0 change means the seam is wrong, and is escalated (#4810). *Revised (2026-12-21, #5220,
  [Ruling](https://github.com/jgong5/ATOM/pull/5209#issuecomment-7896842342)):* a socket several of those LPs share, a ROUTER, a PULL
  or an XPUB with its XSUBs, is L0's job, not a seam error: `WrappedSocket` keeps each
  message on its sender's channel, and a ROUTER sends on the channel its peer's identity
  named; the address is recorded in `LPRuntime.endpoints` with each kind it carries.

`compass/engines/atom/__init__.py` builds ATOM's `ADAPTER` from what exists:
`topology.py`, `clock_modules.py`, `runner/projection.py` `batch_view`, `run/modules.py`
`walk`, and `features.py`. Its runner seam is `run.runner` with `runner/model_runner.py`.

## D134. The vLLM and SGLang MVP

**Scope** (#4810): Qwen3-8B; TP1, TP2, DP2 x TP1; one instance serving online, driven by
`compass_harness`; each engine's defaults; the step roofline; no speculative decoding,
EP or quantization. *Revised (2026-12-23, #5533, owner's ruling):* P/D joins M4, one
prefill and one decode instance, each side in one of the three layouts, as D182 decides.
*Revised (2026-12-25, #5465):* vLLM leaves the step roofline for two laws of its own, below.
*Revised (2026-12-27, #6130, [owner's decision](https://github.com/jgong5/ATOM/issues/6046#issuecomment-8107301170)):*
SGLang leaves it too, for two laws in the same form, below.

**Images and branches**, read 2026-12-14:

| Engine | Release | Image, pinned by digest | Fork branch `compass` cut from |
|---|---|---|---|
| vLLM | v0.35.0 (2026-12-08) | `vllm/vllm-openai-rocm:v0.35.0@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7` | `v0.35.0` |
| SGLang | v1.0.0 (2026-12-04) | `lmsysorg/sglang:v1.0.0-rocm724-mi30x@sha256:b1284dbf87da3bbdc38937d84d19e4dbe8d2da1247496ccc9ee3d7401b17ed9b` | `v1.0.0` |

`rocm/vllm` was rejected: its newest image carries vLLM 0.32.0. Both images exist, which
settles #4810's first open fact; its second, Qwen3-8B serving on both ROCm builds, is
settled by the first real run (`mvp_compare.sh`), and a failure is escalated. A branch
`compass` is cut only when the first change is needed.

**Loading.** vLLM: a `vllm.general_plugins` entry point installs the hooks, a
`vllm.platform_plugins` entry point declares the run's device without a driver, and
`--worker-cls` names the compass worker. SGLang: a `sglang.srt.plugins` entry point
installs the hooks and replaces the runner; where it does not reach a process SGLang
starts, a one-line import in the fork does, listed in `HOOKS.md`. Every entry point
returns at once without a run, and ATOM's own entry points in those groups are absent
from the engine images. *Rejected:* fork edits first, which would grow the hook map A6
audits.

**Packages.** `compass/engines/{vllm,sglang}/`: `__init__.py` (`ADAPTER`),
`plugin.py`, `topology.py`, `clock_modules.py`, `runner.py`, `project.py`, `walk.py`,
`HOOKS.md`. The entry points are in `compass/pyproject.toml`.

**DP2.** vLLM's data-parallel engines with their coordinator, and SGLang's controller
with its schedulers, are declared in each `topology.py` over L0's DP-group and
independent-LP constructs. An adapter needing an L0 change stops and escalates.
*Revised (2026-12-21, #5220, [Ruling](https://github.com/jgong5/ATOM/pull/5209#issuecomment-7896842342)):* a
socket several LPs share is not such a change; L0 carries it (D133).

**Containers.** `scripts/compass/acceptance/mvp_env.sh <engine>` starts the pinned
image with no GPU device, installs `compass` and `compass_harness` editable from the tree
and aiperf at the harness's pinned commit.

### The step laws' columns on SGLang and vLLM

*Revised (2026-12-29, #6482, [Ruling](https://github.com/jgong5/ATOM/issues/6481#issuecomment-8172835989)):*
no column of either engine's step law names a kernel, its split or where it places work.
[#941](https://github.com/jgong5/ATOM/issues/941#issuecomment-6162749853) bars that and
[holds here](https://github.com/jgong5/ATOM/issues/4814#issuecomment-8152289130). Each column
is a statistic of the batch, or the matrix products timed alone.

*Revised (2026-12-30, #6833, [Ruling](https://github.com/jgong5/ATOM/issues/6203#issuecomment-8222336808)):*
SGLang's prompt steps take plain sums and no `k`.

*Revised (2026-12-31, #6626):* vLLM's prompt vectors hold the longest cached context, and `k` is
picked over the steps two values weigh apart too. Decodes gain no column.

*Revised (2026-12-31, #6903):* SGLang's prompt vector holds what its longest cached context exceeds
the step's other work by (`longest_excess`).

*Revised (2026-12-31, #6888):* SGLang's decodes that replay no graph have their own vector, `eager`,
as in ATOM's law. No column is added.

*Revised (2027-01-02, #7038, [Ruling](https://github.com/jgong5/ATOM/pull/7067#issuecomment-8295312152)):*
SGLang's prompt vector holds the longest cached context itself (`longest_cached`) beside `longest_excess`.

*Revised (2027-01-02, #7124):* vLLM's prompt vectors take both columns too.

*Revised (2027-01-02, #7095):* a row count of vLLM's decodes with more recorded steps than columns has a vector of
its own, of the same columns, as each rung of ATOM's law has. `eager`, fitted on every decode, prices the other
counts, 4 to 14 of a layout's recorded steps. One vector on all of them takes its slopes from the steps of few rows,
most of a recording, and is wrong at many. Errors at the median, held out by span:

| vLLM decodes | One vector | By row count, or `eager` |
|---|---|---|
| 15 and 16 rows, TP1, TP2 and DP2 | +5.4%, +2.9%, +4.0% | +0.3%, 0.0%, +0.1% |
| 15 and 16 rows, the pair's decode side | +7.5% | −0.5% |
| 17 to 32 rows, the pair's decode side | +11.0%, +21.9% at p90 | +0.2%, +5.5% at p90 |

No column is added, and all decode vectors share one `k`. The
[rule](https://github.com/jgong5/ATOM/issues/7095#issuecomment-8292386631) that let the form in was posted
before any fit; one vector with every count weighed alike failed it. Two things are open: why the seconds are no one
line in the rows ([#7122](https://github.com/jgong5/ATOM/issues/7122)), and what should price a step outside the
recorded range of its count's vector, which that vector prices now
([#7123](https://github.com/jgong5/ATOM/issues/7123)).

Each row below is one vector, for every row count, but vLLM's decode, which is one a row count and `eager`; SGLang's
first is for every graph size. N_Q is a row's query tokens, N_KV its context with them, cached is N_KV − N_Q, and n is
the step's rows.

| Vector | Columns | Order of the rows |
|---|---|---|
| SGLang, a decode that replays a graph, and one that replays none | `step`, `rows` n, `context` Σ N_KV, `graph_padding` n·max N_KV − Σ N_KV, `slot(k)` of N_KV, `products` at n rows | Scheduled, padding last |
| SGLang, a prompt in the step | `step`, `tokens` Σ N_Q, `rows` n, Σ N_Q², Σ N_Q·cached and Σ cached (`history`), max cached (`longest_cached`), max cached − Σ N_Q·cached / `at_once`, at least 0 (`longest_excess`), `products` at Σ N_Q rows | None: a sum has no order |
| vLLM, decode: one vector for each row count with steps enough, and `eager` for the others | As SGLang's | Scheduled |
| vLLM, prompts only | As SGLang's with a prompt, `slot(k)` in place of its last three sums | By N_Q, ties as scheduled |
| vLLM, a prompt and a one-token row | The same, and `ones_context`, Σ cached of the one-token rows, which weigh 0 in the slots and in max cached | By N_Q, ties as scheduled |

**`slot(k)`.** For n rows of weights w and g = gcd(n, k), it is g times the largest sum of w
over the rows i ≡ r (mod g). It is Σ w at k = 1, and n·max w where n divides k. It says how
unevenly the weight falls on every g-th row. The rows are those the step runs. A graph's
padding rows count, in every decode column, at a context of 1, the length SGLang fills them
with (ATOM's law has 0, `09`): over the real rows alone, `slot(k)` is up to 71% away on a
part-filled graph. vLLM's laws take an eager serve alone, which pads none. vLLM's model
runner sorts a prompt step's requests by N_Q before any kernel sees them, so that order is
the batch's.

**What picks `k`.** The recorded steps alone, never the card or a kernel's source. A load is
one recorded serve. Candidates are every power of two up to the most rows a step has, as for
ATOM, where that is the rung (`09` D61). Each load is priced by a fit on the others. The
smallest `k` is taken that no larger one beats by over one point of held-out p90, over all steps
or over the steps the two weigh apart, those whose gcd(n, k) differs, where they are 100 or
more. The law states `k`, the p90 at each candidate and what beat each smaller one. ATOM's rule
picks none on these records: one load's p50 grows, and shuffled rows keep most of the gain, since
where n divides `k` the slot is n·max N_KV.

- On #6481's records it gives 16 for both engines' decodes (held-out p90 4.2% on each, against
  38.8% on SGLang and 23.0% on vLLM at 1) and for vLLM's prompts (43.5% against 81.5%). No code
  names 16. It is also this card's 4 dies times 4 engines, so `slot(k)` has the form of a
  placement rule, which the ruling above accepts. A stated `k` holds for the recorded card and
  model alone.
- vLLM's two prompt vectors share one `k`, since neither has 100 steps in each load. Alone they
  disagree: prompt-only steps read 7.8% at 1 and 13.4% at 16, mixed ones 94.5% and 51.5%.
- With under two loads of 100 steps, `k` is 1, a plain sum that claims no order, and the law
  says so. #6203's two loads decide SGLang's decodes: 16, at a held-out p90 of 3.3%.
- *Revised (2026-12-31, #6588):* #6588's two loads decide vLLM's: 8 for decodes, at a held-out p90
  of 3.4% against 13.0% at 1, and 16 for prompts, at 21.4% against 86.3%.
- *Revised (2026-12-31, #6626):* those decodes take 16. The p90 over all steps, 3.4% at 8 and 3.0%
  at 16, hides the uneven ones: 75 of 16,588 steps, 2.4 s of 196 s, have a `slot(16)` over 1.25
  times their `slot(8)`, and read 23% low at 8 and 5% at 16. The rule was the smallest `k` within
  a point of the least over all steps. Over the 394 steps that 8 and 16 weigh apart the p90 goes
  from 22.1% to 4.3%; 32 against 16 has 60 steps, under the 100, and loses. SGLang's decodes keep 16.

**SGLang's prompts take no `k`.** They take plain sums, and the law says why. A step of one
prompt weighs the same at any `k`, while one of uneven rows weighs more at 2 than at 1. One
coefficient serves both, so `k` 2, which the rule picks on #6203's two loads, prices a lone
prompt of 6,000 tokens or more 3 to 13% low. ATOM's prefill law takes plain sums too. Held out
by span, steps of 8,192 new tokens or more go from +18.0% to +2.9% at p90. The cost is the
steps of 512 or fewer, from +40.0% to +52.3%. A form states a kind's `k` in its `slots`, and
the rule picks the kinds it leaves out.

**No step is dropped.** Each engine's `fit` keeps the outliers, as the code does today, with one
load or more. Dropping them gains under a point held out on SGLang: 3.9% against 4.2% on those
decodes, 40.5% against 41.4% on 234 whole prompt steps of one serve, by span. On vLLM it loses,
6.6% against 4.2% and on prompts 46.7% against 43.5%, since it drops the slowest.
*Revised (2027-01-02, #6941):* the host law leaves out an eager launch of over five times its kind's median. That
is a kernel's first use, which ATOM's fit leaves out too ([#1983](https://github.com/jgong5/ATOM/issues/1983)).

**The longest cached context.** *Added (2026-12-31, #6626).* A vLLM prompt step of few new tokens
costs what its longest cached context does, and the vectors held only sums: rows of even contexts
read dear, uneven or single ones cheap. A column enters when the held-out p90 over all prompt
steps, or all decodes, falls by over one point. The list was
[fixed before any fit](https://github.com/jgong5/ATOM/issues/6626#issuecomment-8242472252), and no
serve chose from it. Each was tried alone, then on top of the one that entered. Held out by span
and by load, on #6588's recordings:

| Column tried | Held-out p90 |
|---|---|
| Prompt steps, none added | 20.1%, 21.4% |
| **max cached** | **13.9%, 13.1%**; 20.1%, 20.6% if one-token rows count |
| Longest prompt | 20.2%, 21.4% |
| Longest prompt times max cached | 19.2%, 19.3% |
| max over rows of N_Q·cached | 19.7%, 21.4% |
| Σ N_Q, squared | 20.0%, 21.4% |
| Σ N_Q times max cached | 19.1%, 19.4% |
| n·max cached − Σ cached | 18.1%, 17.6% |
| Best second column on top | 12.1%, 12.4%, the longest prompt times max cached |
| Decodes, none added | 3.3%, 3.0% |
| Decodes, max N_KV | 2.6%, 2.5% |
| Decodes, Σ N_KV² / Σ N_KV | 2.8%, 2.6% |

- The second column would enter by the rule and is left out: on #5988's and #6315's recordings it
  reads 3.2 and 1.7 points worse, and no cause is known for it. The longest cached context alone
  gains on each: 81.6% to 63.7% on #5988's, 46.7% to 35.9% on #6315's and 55.9% to 18.8% on #6092's.
- On SGLang the column took the held-out p90 of all prompt steps from 44.9% to 15.6%, but priced
  short prompts alone behind a long cached text worse, so it takes the next one too.
- A mixed step's hull has seven free columns, past the six an exact hull takes, so it is
  the looser one over pairs. So is a prompt step's since #7124.

**The longest context less the work.** *Added (2026-12-31, #6903).* Every work group of SGLang's
attention reads one row's whole cached context for its share of the query tokens. A few query tokens
leave the card partly idle, so the step lasts one pass over the longest context, and more pay for their
N_Q·cached. A step costs the larger of the two, and a prompt past the first pass also pays for that
context (#7038, below). At 32,000 cached a layer takes 2.3 to 2.7 ms at 2 to 128 new tokens; at 8,000 cached and 128 new, 0.6 ms with 1 row and 3.7 with 20. max cached alone
charges both. `longest_excess` is what the pass costs beyond the work, with `at_once` for the query
tokens that fill the card. The candidates and the rule were
[fixed before any fit](https://github.com/jgong5/ATOM/issues/6903#issuecomment-8247405966): a form
enters when the held-out p90 over all prompt steps falls by over one point and that of one prompt of 256 to
3,072 new tokens behind 25,000 to 120,000 cached does not rise. On two recordings of 121 and 122 such
steps, held out by span and by load:

| Form | All prompt steps | One such prompt | Slowest tenth | Every row one new token |
|---|---|---|---|---|
| As before | 39.4%, 40.0% | 15.5%, 15.5% | 3.0%, 3.0% | 62.8%, 62.5% |
| max cached | 16.1%, 15.6% | 21.0%, 20.5% | 7.1%, 6.7% | 20.2%, 19.9% |
| Steps of one-token rows by the decode vector, as ATOM's | 28.9%, 30.0% | 14.4%, 15.7% | 4.1%, 4.3% | 43.0%, 43.1% |
| Both of these | 27.9%, 28.2% | 21.8%, 20.7% | 7.2%, 6.8% | 43.0%, 43.1% |
| **`longest_excess`** | **13.4%, 13.1%** | **11.9%, 11.9%** | 8.3%, 8.4% | 21.7%, 21.2% |

- `fit` picks `at_once` as it does `k`, from the recorded steps alone, as the power of two from 16 to
  16,384 of the least held-out p90: 512 here (13.1%, against 14.5% at 1,024), and 1,024 on one of
  these with #6203's two (14.8%, against 15.1%). It is a property of the card and the model, and no
  code names it. With under two loads of 100 steps it is 0, and the column with it.
- The slowest tenth reads worse, 8.3% against 3.0%, by the prompts of over 3,072 new tokens behind
  20,000 cached or more (*#6888*, below). The serves below stay within 3%.

**A prompt whose attention waits for a compute unit.** *Added (2027-01-02, #7059).* At TP2 one prompt of 321
to 384 new tokens takes twice its neighbours' time in attention. With 16 heads to a card AITER cuts such a
prompt into 96 work groups for the MI308X's 80 compute units, and each group needs nearly all of a unit's
local memory. So 16 groups start only when a first one ends. Timed alone on a card, against a
[plan posted first](https://github.com/jgong5/ATOM/issues/7059#issuecomment-8287598040), in µs per cached
token of 36 layers, behind 32,000 cached tokens, each range at its two ends:

| New tokens | The step past its products, TP2 | The kernel, 16 heads | Its work groups | The kernel, 32 heads |
|---|---|---|---|---|
| 257 to 320 | 2.68 to 2.94 | 2.74, 2.49 | 80 of 64 query tokens | 4.10, 4.11 |
| **321 to 384** | **5.16 to 5.46** | **4.92, 4.92** | 96 of 64 | 4.11, 4.00 |
| 385 to 448 | 3.20 to 3.52 | 3.12, 3.12 | 64 of 128 | 4.10, 4.11 |

- *How it was read.* Each group wrote its begin, end and unit. In every launch 80 groups began at once, each on a
  unit of its own, and 16 about 1 µs after another ended on theirs. It is the same behind 64,000 cached and behind
  a step's other kernels. Made to use groups of 128 query tokens, the kernel takes 3.10 and 2.67.
- *Where else.* Each head cuts each prompt into groups of its own. AITER takes 64 query tokens a group where all
  the groups of 128 would number under 64, counting every prompt as long as the longest. Such a launch waits where
  over 80 of its groups have work, counting each prompt at its own length: 16 empty groups beside 80 cost next to
  nothing, 2.23 ms against 2.21. Timed: three prompts of 128 new tokens at 16 heads and, at 8 heads, as TP4 has,
  one alone of 641 and of 896. By AITER's rule others wait too, for example one of any length between those, three
  of 65 to 128 each at 16 heads, or two of 321 to 384 each at 8, which make 48 groups of 128 or 96 of 64.
  At 32 heads, as TP1, DP2 and the pair have, no launch can.
- *What it leaves.* No column or ratio prices it, since it is AITER's to avoid (principle 9,
  [#7090](https://github.com/jgong5/ATOM/issues/7090)). The law prices TP2's steps of this kind behind
  25,000 or more cached 31% to 38% short, by 50 to 222 ms. They are 21 of the 244 lone prompts of 256 to 3,072
  new tokens behind such text, and take that kind's held-out p90 from 13.4% to 16.4%. *Revised (2027-01-02, #7038):* with
  `longest_cached` beside `longest_excess`, 29% to 36% short, by 47 to 207 ms, and from 16.0% to 20.1%.

**A long prompt behind long cached text was dear.** *Added (2026-12-31, #6888).* On #6903's two
recordings such a step is priced 8.4% long at the median where the prompt is alone, 17 steps of 114 s,
and 0.6% where other rows share it, 34 steps. Alone, a prompt costs less for each N_Q·cached the
longer it is: 9.1 ns at 641 to 767 new tokens, 7.2 at 1,024 to 2,047 and 6.2 past 3,072. The law has
one coefficient, 6.9 ns, since 243 of the 260 prompts alone behind such text hold 256 to 3,072. The
0.7 ns between makes 9.07 of the 9.61 s too many. Fitted without those 243 it is 6.5 ns, and the 17
read 4.8% long. Before `longest_excess` they read 2.6%: the steps of one new token a row held `step`
and `history` at twice what they are now, and these paid part of the pass. No remedy passes the rule,
so the law stayed, until #7038 (below):

| Tried | Those 17 | All prompt steps at p90 |
|---|---|---|
| **As it was** | **+8.4%** | **13.1%** |
| `at_once` at 1,024 | +4.4% | 14.5% |
| max cached beside `longest_excess` | +1.4% | 13.6% |
| The 17 counted 7 times, as a longer recording would | +5.5% | 13.9% |

**Why it was dear, and the column that ends it.** *Added (2027-01-02, #7038,
[Ruling](https://github.com/jgong5/ATOM/pull/7067#issuecomment-8295312152)).* On #6180's recordings the error
grew with the prefix, up to 17% at TP2. `query_cached` held the seconds: 3.81 ns at TP2, where the card's time at 16,384
new tokens rises by 3.05 ns for each more N_Q·cached. So SGLang's prompt vector holds max cached beside
`longest_excess`, and each layout was fitted again on its own recordings:

| Lone prompts of 16,384 new tokens, before → now | TP1 | TP2 | DP2 | Pair, prefill |
|---|---|---|---|---|
| `query_cached` in the law, ns | 6.39 → 5.93 | 3.81 → 3.02 | 6.94 → 6.14 | 6.18 → 6.06 |
| The card's, ns | 6.11 | 3.05 | 6.20 | 6.14 |
| The difference at the longest prefix, ms | 306 → −198 | 1,024 → −31 | 1,001 → −73 | 67 → −136 |
| Priced too long there, ms | 301 → −78 | 978 to 981 → 77 to 80 | 755 to 1,089 → −179 to 156 | 82 to 87, both |

- *The cause.* The attention runs in passes over the longest cached context, each about 1.9 µs a cached token at any
  layout, and a step pays whole ones. So beside its N_Q·cached a prompt pays about 2 µs for each token of that context,
  at 256 new tokens and at 3,072 alike, but for the pair: 3.4 µs at 256 to 640 and 2.7 µs at 2,048 to 3,072.
  `longest_excess` is 0 from `at_once` on (512 or 1,024), and `query_cached` took what was left. Prompts of 512 to 3,072 new tokens hold 69% of the weight that sets it at TP2. A long prompt then
  paid it for each of its own tokens.
- *Why both columns.* On the steps of up to 3,072 new tokens alone, max cached in place of `longest_excess` was to bring
  `query_cached` within 5% of the card's. It went 17% to 23% under, but for the pair: the part that ends with the
  first pass is real too. With both it is 1% to 3% off, and 10% under on #6203's, which hold 7 such prompts.
- *The pair* is priced as before, every step. Its fit had picked 16,384 for `at_once`, so the excess ended nowhere. Now it
  picks 4,096 and puts 0 on the excess and the same seconds on max cached.
- *ATOM's four columns* beside the products have the error too: +19% past 75,000 cached at TP2, and up to +25% on the
  pair. They have nothing for the pass, so their one N_Q·cached carries it. At TP1 and DP2 they stay within 4% here, with
  over 180% at p90 on all prompt steps.

Each form was fitted on one recording and graded on the other, against a
[rule posted first](https://github.com/jgong5/ATOM/issues/7038#issuecomment-8282699758). Over the steps of 16,384 new
tokens the error may move by 2 points from 9,000 cached tokens to the longest. No kind of step may read over a point
worse at p90. Each cell holds that move, then the p90 of one prompt of 256 to 3,072 new tokens behind 25,000 or more cached.
The first and the last row have the `at_once` their own fit picks, the others the one the law had:

| Columns | TP1, #6203's | TP1, #6903's | TP2 | DP2 | Pair, prefill |
|---|---|---|---|---|---|
| As they were | +2.3, 7.1% | +7.5, 11.9% | +15.7, 16.4% | +7.5, 11.6% | +2.3, 14.7% |
| ATOM's four | +4.9, 26.1% | +1.3, 29.6% | +18.3, 35.3% | +3.0, 25.9% | +17.8, 31.7% |
| max cached for `history` and `longest_excess` | −1.1, 22.1% | −12.1, 27.6% | −14.5, 26.8% | −13.0, 27.2% | −2.1, 11.2% |
| max cached for `longest_excess` | −2.3, 10.5% | −6.7, 20.5% | −8.5, 24.5% | −7.4, 18.3% | +2.3, 14.7% |
| max cached for `history` | −0.8, 20.8% | +2.8, 19.7% | +3.8, 26.4% | +0.6, 9.8% | −2.1, 11.2% |
| **max cached beside `longest_excess`** | **−0.3, 7.3%** | **+0.8, 10.8%** | **+1.5, 20.1%** | **+0.2, 10.6%** | **+2.3, 14.7%** |

None passes everywhere. The last one fails at TP2, on the short prompts, and was taken by the ruling above: it is off by far
the least in sum, and what it costs is small beside it. Held out, in % of each step, before → now. `fit` refuses #6903's
two recordings together, since their nodes differ in processes, so their columns here are of its solve run outside it:

| Prompt steps | TP1, #6203's | TP1, #6903's | TP2 | DP2 | Pair, prefill |
|---|---|---|---|---|---|
| All, median | 2.6 → 2.2 | 4.0 → 2.9 | 4.7 → 4.0 | 3.9 → 2.7 | 4.9, both |
| All, p90 | 14.8 → **15.0** | 13.1 → **13.6** | 15.8 → **16.5** | 12.6 → **12.7** | 14.1, both |
| Lone prompts, median | 1.1 → 0.6 | 3.3 → 1.9 | 4.6 → 3.1 | 3.4 → 1.5 | 4.0, both |
| Lone prompts, p90 | 6.2 → **7.0** | 10.8 → 9.0 | 14.5 → **16.0** | 10.4 → 8.7 | 9.8, both |
| 256 to 3,072 new behind 25,000 or more cached, median | 4.8 → 2.2 | 5.6 → 4.4 | 6.8 → **6.9** | 5.7 → 4.0 | 4.8, both |
| The same, p90 | 7.1 → **7.3** | 11.9 → 10.8 | 16.4 → **20.1** | 11.6 → 10.6 | 14.7, both |
| Over 3,072 new behind 8,000 or more cached, p90 | 4.1 → 1.0 | 8.9 → 1.6 | 15.3 → 2.0 | 9.5 → 1.6 | 3.5, both |
| All, seconds too many in sum | 2.8 → −0.2 | 14.1 → 1.3 | 9.9 → 0.2 | 30.3 → 2.0 | 1.8, both |

- *Worse, in bold:* the p90 of all prompt steps rises everywhere but on the pair, by 0.1 to 0.7 points. At TP2 the short
  prompts behind long caches rise by 3.7 points and the lone ones by 1.5.
- Part of TP2's rise is the 21 steps of 321 to 384 new tokens above, which no form prices. Without them in the grade those
  short prompts rise from 13.4% to 16.0%. Without them in the solve too, they read 10.9% before and 11.4% now, but the
  error on the long ones then moves by 4.7 points. Compass prices no placement, so those steps get no column.
- The vector has seven free columns now, so its hull is the looser one over pairs, as vLLM's. Fewer steps are marked
  extrapolated: 472 log lines of TP1's simulated run before and 75 now, 453 and 62 at TP2, 422 and 2 at DP2, and 327 and 10 on the pair.
- A law fitted before is refused, and the message says to fit it again.
- On the same stamped serves the step law's part of the conversation's TTFT p90 falls from 167 ms to −53 at TP1, from 492
  to 30 at TP2 and from 1,026 to 142 at DP2.
- vLLM's vectors take both columns too (#7124, next).

**Both columns on vLLM's prompts.** *Added (2027-01-02, #7124).* vLLM's prompt vectors held max cached alone. Its
recordings could not tell whether that is enough, with 2 to 4 timed steps a layout of a short prompt behind a long cached
text. `vllm_laws.py record` now ends each load but the pair's with 80 prompts more, each alone, of 256 to 3,072 new tokens
behind 25,000 to 84,000 cached. It times 20 of them, and no earlier step moves. These were recorded in short starts
of their own, and both forms were fitted on them and the stored recordings together by the same code, each load held out. The
[rule posted first](https://github.com/jgong5/ATOM/issues/7124#issuecomment-8301987570): vLLM takes both columns if the
held-out p90 of all prompt steps rises by at most one point at each of TP1, TP2 and DP2. It rises at DP2 alone, by 0.1
points. One column → both, each at the `at_once` of its own law, then the steps:

| Prompt steps | TP1, at 256 | TP2, at 256 | DP2, at 64 |
|---|---|---|---|
| All, p90 | 14.2% → 13.0%, 484 | 15.4% → 13.6%, 519 | 13.8% → **13.9%**, 510 |
| 256 to 3,072 new behind 25,000 or more cached, p90 | 18.4% → 14.7%, 46 | 41.5% → 21.5%, 44 | 12.9% → **17.2%**, 44 |
| The same, median of the signed errors | +2.9% → +0.4% | +5.5% → +1.5% | +2.0% → +1.5% |
| The same, median | 4.7% → **5.5%** | 9.6% → 8.2% | 5.1% → **5.7%** |
| All the others, p90 | 13.9% → 12.8%, 438 | 12.7% → 11.9%, 475 | 13.8% → 13.6%, 466 |
| Lone prompts, p90 | 7.6% → 6.7%, 229 | 13.9% → 9.6%, 225 | 8.7% → 8.0%, 231 |
| Lone prompts, median | 2.3% → 1.4% | 4.6% → 1.9% | 2.9% → 2.2% |

- *Worse, in bold:* at DP2 the short prompts behind long cached text, the steps the second column is for, get worse: their
  p90 rises by 4.2 points. Those of 272 to 300 new tokens were priced 8% to 11% short and are now 12% to 18% short, while
  those of 530 to 627, 21% to 28% long, still are 19% to 25% long. Their median error rises at TP1 too, by 0.8 points.
- *What TP2 still misses* is a jump in the card's time between 593 and 658 new tokens: 228 ms behind 41,000 cached, and
  351 behind 35,000. Prompts of 523 to 593 new tokens are priced 19% to 31% long, of 658 to 760 15% to 23% short, and the
  rest within about 13%. A column for the jump would state a kernel's split rule, which no law does.
- *The pair* has no such recording. On its stored ones every figure is the same, and its fit puts 0 on the excess.
- *TP1's law* is fitted on its stored recordings alone, since the new ones are of another card and `fit` pools no two. It
  prices the 42 new steps 16.8% off at p90, where the law before it read 23.9%.
- *`at_once`:* `fit` picks it by all prompt steps, 256 at TP1 and TP2 and 64 at DP2. There 64, 128, 2,048 and 4,096 tie at
  13.8%, with no value over 0.3 points above, and the first is taken. The short prompts read 11.9% at 2,048, but they are
  44 of 510 steps, and the pick does not look at them apart.
- *What else moves:* a law fitted before is refused by name. A prompt step's vector has seven free columns now, so its hull
  is the looser one over pairs, as SGLang's. The longer recordings move no decode's price by over 0.1%. Of the host laws
  they move the constant of a prompt step most, by up to 1 ms.

**Decodes that replay no graph.** *Added (2026-12-31, #6888).* One vector priced graph decodes of over
34 rows 1.5 ms, 2 to 4%, long on #6428's two graded serves. The 63 eager decodes of its recording, of
516 to 594 rows, doubled the `rows` coefficient, 5.5 to 12.9 µs, which is 1.7 and 1.4 ms at those
graphs' rows. The graded serves' wide decodes share pages as the recorded ones do. ATOM keeps
an eager decode out of its rungs' vectors, by the `eager` key, and this takes the same key. The two
vectors share one `k`. Held out by span on #6903's recordings, at p90:

| Vectors | Graph, over 34 rows | Eager | Graph, 1 to 34 | All decodes |
|---|---|---|---|---|
| One | 8.3% | 8.3% | 3.2% | 3.4% |
| **One for graphs, one for eager** | **7.5%** | **5.4%** | **3.2%** | **3.3%** |
| Split at 34 rows | 4.9% | 7.1% | 3.2% | 3.3% |

The last reads best past 34 rows and is left out: no engine states that boundary. A law whose
recordings hold no eager decode refuses one, as ATOM's does.

**One fit.** Each vector is solved once, all its columns together, by the engine's `fit`.
`products` has a coefficient of 1, and a law reads nothing else from the operators file: a
layer's products times the layers, or for vLLM's decodes the whole step's back to back, each layer
on weights of its own. They stay timed alone at every row count, since their time jumps with it:
7,000 rows take longer than 14,000. #6481 fitted `step` and `rows` twice, which moved its vLLM TTFT p90 from +0.1% to +16.7%.

**What was split and no longer is.** vLLM's decodes at 5 rows, where its small product kernel
ends: within a point held out (3.2% split, 4.2% not), and the products hold that change. Also
its steps at 131,072 tokens of context, where it leaves its paged attention kernel: the hull
marks a step past the recorded contexts as `EXTRAPOLATED`.
*Revised (2026-12-31, #6588):* past 131,072 tokens a one-request decode takes 501 ms and is priced
at 19, for no recording holds such a step
([#6877](https://github.com/jgong5/ATOM/issues/6877)). No fit and no grade here holds one. The
price stays, by #6877's ruling, and the run warns once that it is far too low. The limit is vLLM's
adapter's, no feature of the law, and counts the longest context of the step, a prompt row's too.

**Recordings.** Rows, longest context, mean context and a long row's place vary apart, and
prompts of unequal length share a step; else the columns take each other's cost. SGLang has
two such loads, #6203's, and two more that end with 240 such single prompts, #6903's, and vLLM four,
#6588's and #6910's. #6315's is left out: that start of the server ran its one-request decodes 0.8 to
1.0 ms slower than #6588's (#6768).
*Revised (2027-01-01, #6910):* #6588's two hold 21 timed steps of two or more prompts over 512 new
tokens, too few. The recorder now sends 120 calls of 2 to 6 such prompts beside 1 to 12 decoding requests,
and #6910's two hold 58 more. With them the 41 of those 58 with no empty tile (below) read 6.1% off at
p90 against 6.7%, each recording held out.
`fit` refuses #5988's and #6092's first together: they come from two cards and two KV cache
settings.

**What stays wrong.** Errors of these laws, fitted once, on loads they were not fitted on unless
said. vLLM's rows without a date are before [#6626](https://github.com/jgong5/ATOM/issues/6626), on
#6092's second load and an earlier recording of #5988's.

| Steps | Off by |
|---|---|
| SGLang decodes, four serves | 3.1% at p90, 7.3% with a longest context past 4 times the mean, 5.8% and 9.5% at 32 and 40 graph rows, 18% at most |
| SGLang prompt steps, held out by span | 41.4% at p90; the slowest tenth 7.5%, the steps whose rows all have one new token 48.6% |
| *2026-12-31, #6888:* SGLang decodes on #6428's two graded serves, in graphs of over 34 rows | 0.2% and 1.7% long at the median, 1.9% and 2.9% at p90 (2.5% and 3.9%, 4.1% and 5.2% before); of 1 to 34 rows 2.0% and 3.5% at p90 (2.2%, 3.7%) |
| *2026-12-31, #6903:* the same prompt steps, on its two recordings | 13.4% at p90 (39.4% before); the slowest tenth 8.3% (3.0%), one new token a row 21.7% (62.8%), one prompt of 256 to 3,072 new tokens behind 25,000 to 120,000 cached 11.9% (15.5%) |
| *2027-01-02, #7038:* the same steps, held out by load | 13.6% at p90 (13.1% before), 2.9% at the median (4.0%), one prompt of 256 to 3,072 new tokens behind 25,000 or more cached 10.8% (11.9%) |
| vLLM decodes | 5.1% at p90 on #6092's; 3.1% on #5988's, where 3,521 of 6,570 repeat a fitted shape |
| vLLM prompt steps | 20.1% at p90 on #6092's, 15.0% on #5988's; the slowest tenth, 20 steps of #5988's, 14.6%. Held out of the fit, 43.5% |
| vLLM steps with two or three unequal prompts | #5988's: 71.3 s priced 49% low, 11.0 s 29% low. #6092's: 0.07 s, 35% low |
| vLLM prompts of a few tokens, 2 to 8 rows, both loads | 8 of 14 are 20 to 63% dear, the rest within 11% |
| vLLM decodes of 9 to 16 rows on #6588's real serve, by longest context | 32,000 to 48,000 tokens 14.1% low, to 64,000 21.3%, past it 28.7%; every other decode +0.5% |
| vLLM prompts on that serve | up to 512 new tokens 16.8% high, longer 3.4%; one step of 15 prompts, 24.2 s, 68.5% low |
| *2026-12-31, #6626:* vLLM decodes on that serve, by longest context | to 16,384 tokens 0.8% low, to 32,768 3.2% high, to 65,536 3.1% low (16.9% before), to 131,072 2.6% low (28.7%) |
| *#6626:* vLLM prompts on it | under 512 new tokens beside 8 or more one-token rows 8.5% high (17.5% before), longer 0.9% (3.4%); two steps of 2 or more prompts over 512, 25.6 s, 66% low (65%) |
| *#6626:* vLLM prompt steps, held out by span | 13.9% at p90 (20.1%); the slowest tenth 14.8% (14.9%), under 512 new tokens beside 8 or more one-token rows, 21 steps, 23.0% (21.7%) |
| *#6626:* vLLM decodes held out by span, longest context to 16,384, 32,768, 65,536 and 131,072 | 3.2%, 3.7%, 4.9%, 3.1% (3.3%, 4.3%, 3.8%, 4.6%) |
| *2027-01-01, #6910:* vLLM prompt steps with no empty tile, held out by recording | 2.5% at the median and 11.8% at p90, on 635 (2.6% and 11.8%, on #6588's 423) |
| *#6910:* of these, two or more prompts over 512 new tokens | 2.4% and 8.9%, on 55 (6.7% and 10.8%, on 14) |
| *#6910:* vLLM prompt steps with an empty tile (next) | 28.6% and 56.3%, on 33 (19.8% and 40.3%, on 7) |

**A prompt with cached text beside a longer one.** *Added (2027-01-01, #6910).* vLLM's prefill kernel
runs every prompt of a step over as many tiles of query tokens as the longest one fills. Past its own
end a shorter prompt still loops over its cached text in each, so the step takes up to 8 times its own time.
That is a defect of the kernel ([#6924](https://github.com/jgong5/ATOM/issues/6924)), so no column prices
it, and such steps stay far too low. The test of this cause posted before the runs came out neither way.
Two runs of one load, compared step by step afterwards, support it: with the kernel fixed the 16 steps
it slows most took 0.385 of their time, 0.393 computed, and the 120 with no empty tile took what they did.

For the other steps no column passed the
[rule posted first](https://github.com/jgong5/ATOM/issues/6910#issuecomment-8250768338), a fall of over
one point of p90 over all prompt steps. The best it allows, the largest N_Q·cached of one row, takes them from 11.8%
to 11.1%, and this kind from 8.9% to 5.6%.

**A decode step of 12 rows or more on vLLM.** *Added (2027-01-01, #6962).* On the recordings a law is
fitted on, such steps were priced up to 10% high at TP2 and 18% on the prefill-decode pair, for two causes:

- *How the products were timed, mended.* One layer's weights stood in for all 36. At TP2 they are 192 MB, less than
  the card's 256 MB cache, so 6 to 16 rows read 0.64 to 0.71 ms short and 17 to 32 rows 0.4, and `rows` took the
  difference. At TP1's widths nothing moves by over 0.08 ms. Each layer now has its own weights.
- *vLLM's own copies, left.* On ROCm `rms_norm` in vLLM's `kernels/vllm_c.py` reshapes each layer's queries and keys.
  Those are a slice of a wider tensor, contiguous at one row alone, so from two rows on PyTorch copies them: 72
  launches, 0.39 ms at any row count. That is most of the 0.5 ms a step gains from one row to two, and 56% of the
  0.7 ms it gains under the pair's attention kernel. `rows` takes it and overshoots at many. By reading, the norm's
  kernel needs no copy, so this is a defect of vLLM ([#7066](https://github.com/jgong5/ATOM/issues/7066)).

So the columns stay, by the [Ruling](https://github.com/jgong5/ATOM/pull/7054#issuecomment-8284163587), and no term
prices the copies. The pair's steps of 17 to 32 rows stay up to 18% high; TP2's are within 3.5%.
*Revised (2027-01-02, #7095):* each row count's own vector now holds the copies in its constant, and these steps are
priced as [the columns](#the-step-laws-columns-on-sglang-and-vllm) say. The forms below were graded with one vector.

Nor does a form tried pass the [rule posted first](https://github.com/jgong5/ATOM/issues/6962#issuecomment-8279709485):
fitted on one recording and graded on the other, each of #6962's cells of 100 steps or more within 3%, and no other
cell worse by over a point.

| Decode columns | Fails on |
|---|---|
| Without `rows`, or with the longest context | steps of 17 to 32 rows, over 10% off |
| With a constant from two rows on | 12 to 16 rows past 65,536 tokens at TP2, 3.6%, small cells at TP1 and DP2, and, over a point worse, one row past 65,536 tokens: 1,551 steps at TP1, 536 at TP2, 534 at DP2 |
| With one-row steps fitted apart, ATOM's nearest form | four cells of 17 to 32 rows at TP1 and DP2, 1.6 to 3.8 points worse |
| With that constant and the longest context | five such cells, 1.7 to 4.1 points worse |

On the real serves, TTFT p90, TPOT p90 and tokens/s are off by:

| Serve | TTFT p90 | TPOT p90 | Tokens/s |
|---|---|---|---|
| vLLM, #5988's conversation | +0.3% | +0.8% | −1.1% |
| vLLM, #6588's conversation | +0.8% each | +4.4%, +2.0%, +3.5% | −2.2%, −1.5%, −1.8% |
| vLLM, 16 unequal streams | +3.3%, +3.3%, +3.4% | +2.4% each | +3.4% each |
| SGLang, the conversation | −1.4% each | −1.2%, −1.0%, −1.0% | +1.1%, +0.9%, +1.0% |
| SGLang, 1 stream | +0.1%, −0.1%, −0.3% | −0.7%, −0.5%, −0.6% | +0.6%, +0.4%, +0.5% |
| SGLang, 8 streams | +0.8%, +0.7%, +0.7% | −1.4%, −1.3%, −1.4% | +1.4%, +1.3%, +1.4% |
| SGLang, 32 streams | +1.8% each | −0.8% each | +0.7% each |
| SGLang, 16 unequal streams | +2.8%, +2.5%, +2.5% | +1.2% each | 0.0%, 0.0%, +0.1% |

- *Revised (2026-12-31, #6203):* SGLang's rows are three valid serves against one simulated run,
  under laws fitted once on two loads with every step kept, prompts on plain sums. All meet the
  10% bar. With `slot(2)` for prompts the conversation's TTFT p90 was 11.1% low, a miss.
- *Revised (2026-12-31, #6588):* #6588's rows are three valid serves of each engine, all inside the
  bar; one more vLLM serve was void. vLLM's laws were fitted once, on two loads that hold neither
  graded load; #6203's were not fitted again.
- *Revised (2026-12-31, #6626):* vLLM's rows are the same serves against a run under laws fitted
  again. No serve chose the column or the rule, and none was tuned to. Before, serve 1 read +2.6%,
  +4.5% and −3.0% on the conversation, and +9.3%, +0.9% and +5.5% on the unequal streams, whose TPOT
  p90 was near only because decodes priced low offset prompts priced high: its move to +2.4% is
  accepted. #6315's three serves move from +0.6% to +0.3% on TTFT p90 and stay at +8.4% to +8.7%
  on TPOT p90.
- *Revised (2026-12-31, #6903):* SGLang's rows are the same serves, the unequal streams on #6588's,
  under laws fitted again on the same two recordings, with `longest_excess`. No serve chose it. Before,
  TTFT p90 read +1.4% on the conversation, −1.0% to −0.6% at 1 stream, −1.0% at 8 and −1.4% at 32,
  whose move to +2.9% is the largest away from the real serve.
- *Revised (2026-12-31, #6888):* SGLang's rows are the same serves under laws fitted again on the same
  two recordings, with `eager` apart. No step there has over 34 rows, and no prompt's price moved. Of the
  decodes' seconds, the conversation's rose 0.2%, 1 stream's 0.4%, and 32 streams' fell 0.2%.
- *Revised (2027-01-01, #6910):* #6588's vLLM rows are the same serves under laws fitted again, with
  #6910's two recordings and, as planned before the runs, without the 33 of 668 timed prompt steps with an
  empty tile. Before, TTFT p90 read +2.4% on the conversation and +3.2% on the unequal streams. The `fit`
  command keeps every timed step ([Ruling](https://github.com/jgong5/ATOM/pull/6957#issuecomment-8268122643)):
  so fitted it reads +2.8% and **+15.3%**, and the streams' TPOT p90 **+11.5%**, a miss. #5988's row is not graded again.
- *Revised (2027-01-01, #7034):* a new connection's body of three reads or more is in behind those it lets
  pass. No row with one scheduler moves, since it takes the swapped bodies in one batch. Both engines' DP2
  rows do, and vLLM's reads further off (#6970). #5988's was not simulated again: it sends one request at a time.
- *Revised (2027-01-02, #7060):* a pair's servers take a burst in so too. Before, each of
  the router's requests counted as on a kept-open connection. Now the pool of connections it keeps to each server,
  by the rule of atomesh's own client, says which open one. A connection is idle again at its response's last byte,
  not at the handler's return, which SGLang delays 2 s. Each pair's figures on the unequal streams move, and SGLang's
  at 32 streams. Under #6941's laws vLLM's TTFT p90 comes within the bar, +26.6% to +5.3%, by errors that cancel
  (#7097). SGLang's requests/s reads further off, +8.1% to +18.6%.
- *Revised (2027-01-02, #7038):* SGLang's rows are the same serves under laws fitted again on the same
  recordings, with `longest_cached` beside `longest_excess`. Before, TTFT p90 read +1.0% on the conversation,
  +0.2% to +0.6% at 1 stream, +1.4% to +1.5% at 8, +2.8% to +2.9% at 32, and +1.0% to +1.2% on the unequal
  streams, whose move to +2.5% to +2.8% is the largest away from the real serve. Tokens/s move by 0.4
  points at most, to +1.4% at 8 streams.
- *Revised (2027-01-02, #7095):* with a decode vector for each row count, and no prompt's price moved, #6588's unequal
  streams read +2.7%, +2.8% and +2.8% on TPOT p90 (+2.5% each before) and +3.4%, +3.3% and +3.4% on requests/s. The
  pair's TPOT p90 comes within the bar, +15.3% to +6.4%, and its requests/s go from −7.2% to −1.3%. DP2's TPOT p90
  goes from −10.0% to −15.1% against one serve. Graded against three, it reads `ungradeable` (#6970).
- *Revised (2027-01-02, #7124):* vLLM's rows are the same serves under laws with both columns of the longest cached text.
  TTFT p90 moves further off at TP1, and by less at TP2 and DP2, all within the bar: on #6588's conversation +2.4%,
  +2.4% and +2.5% to +3.9%, +3.8% and +3.9%, at TP2 −0.8% to +1.5% and on its unequal streams +1.9% to +2.4%, and on
  DP2's conversation −0.2% to −1.4%, −1.3% and −1.3%. TPOT p90 moves by 0.3 points at most, and requests/s by 0.9 on DP2's
  conversation and 0.3 on the other graded loads. DP2's unequal streams stay `ungradeable`: their simulated TTFT p90 goes from 1,129 to
  1,386 ms, below all three serves, and p75 from 9% to 14% low to 12% to 17%. No figure of the pair moves.
- vLLM's conversation tests no decode law: every decode there has one row, whose end the host law
  sets. The 16 unequal streams do: 89% of their decodes have a longest context past 2 times the
  mean, 80% past 4. On vLLM the totals held while the decodes with the longest contexts were priced
  low. *Revised (2026-12-31, #6626):* `slot(k)` is that shape, at the `k` the uneven steps want.

*Rejected:* plain sums alone, which meet the bar on the serves these do (read with #6481's double
fit), but with even a vector a graph size are 13.7% off at p90 on SGLang's very uneven decodes, and
97.6% on vLLM's slowest prompts; and `slot(k)` with that vector, 3.7% held out against 4.2%.

**Code tasks.** Lines are estimates, added and removed apart. None needs a card, and each lands
green alone. K1 moves no price. K2 refuses a law file made before it, by name, so a run that names
one stops, and a run without laws takes the step roofline: vLLM's until K3 fits its laws, SGLang's
until #6203. K4 and K5 move none.

| # | Task | File set | Code | Tests | Depends on |
|---|---|---|---|---|---|
| K1 | `slot(k)` replaces `rowmod(k)` in ATOM's law, its fit and its bench (`09` D61), names included. Every law in the tree prices to the same digit | `compass/pricing/step/{step_linear,step_linear_fit,step_grid_fit,calib/columns}.py`, `compass/engines/atom/bench/ops.py`, `tests/compass/{test_backend_step_labels,test_backend_step_linear_fit,test_calib_v1,test_step_linear_moe_column,test_step_linear_rowmod_vif}.py`, `scripts/compass/cpu_gate_durations.txt`, `07`, `09`, `12` | +45 −45 | +40 −40 | this design |
| K2 | The five vectors, the rule for `k`, and one fit. The splits at 5 rows and 131,072 tokens go. A law reads `layers` and the products from an operators file and ignores the rest, so files timed before K4 serve. An engine's law with an `attention` column is refused | `compass/pricing/step/{step_linear,step_linear_fit,serve_fit}.py`, `compass/engines/{sglang,vllm}/{fit.py,README.md}`, `scripts/compass/cal_coverage.py`, `scripts/compass/acceptance/{README.md,vllm_laws.py}`, `tests/compass/{test_step_linear_sglang,test_step_linear_mixed,test_cal_coverage}.py`, `tests/compass/engines/{test_vllm_laws,test_vllm_fit,test_vllm_operators,test_sglang_laws}.py` | +220 −90 | +180 −80 | K1 |
| K3 | vLLM's laws fitted once on #6315's recording, and graded by simulation against its three valid real serves, each metric printed beside the bar | `scripts/compass/acceptance/README.md` | +10 | 0 | K2 |
| K4 | The `operators` commands time the products alone: the attention launches, the kernels built for them and the fit of their costs go | `compass/engines/{sglang,vllm}/{operators.py,README.md}`, `compass/pricing/step/serve_record.py`, `scripts/compass/acceptance/{README.md,vllm_laws.sh}`, `tests/compass/engines/{test_sglang_operators,test_vllm_operators}.py`, `tests/compass/sync_sites.json` | +20 −510 | +20 −310 | K3 |
| K5 | The rest of the removal: the walk, vLLM's prefill queue `attention_s`, `engine_context`, the counts of heads, dies, engines and units | `compass/pricing/step/{attention_walk.c,attention_walk.py,step_linear.py,step_linear_fit.py}`, both `pyproject.toml`, `tests/compass/{test_step_linear_sglang,test_step_linear_mixed,test_backend_interface}.py`, `tests/compass/engines/{test_vllm_laws,test_vllm_fit}.py`, `tests/compass/sync_sites.json` | −495 | −240 | K4 |

In all about 295 lines of code and 240 of tests come, and 1,140 and 670 go. #6203 follows K5,
since its fixed commit stands only while `compass/pricing/step/` does.

| Issue | Verdict | Reason |
|---|---|---|
| [#6203](https://github.com/jgong5/ATOM/issues/6203) | Changed | Records two seeds and fits both laws once on both; states its commit again; waits for K5 and #6492. The bound at two other speeds goes, as do its rows for #6275, #6334 and #6364. Its serves, rules and bar stay |
| [#6293](https://github.com/jgong5/ATOM/issues/6293) | Changed | K4 ends its attention launches. vLLM's decode products stay timed behind the same 288 MB write (`serve_record.py::time_operators`), at a coefficient of 1: after K4 it times those behind a kernel that only reads |
| [#6171](https://github.com/jgong5/ATOM/issues/6171) | Closed | It explains attention timed alone, which no law reads now. Served steps and products agreed between its two cards |
| [#6275](https://github.com/jgong5/ATOM/issues/6275), [#6334](https://github.com/jgong5/ATOM/issues/6334), [#6407](https://github.com/jgong5/ATOM/issues/6407) | Closed | Each corrects how the walk places groups |
| [#6364](https://github.com/jgong5/ATOM/issues/6364) | Closed | Another kernel's own costs. The error on such steps is in the table above, and #6903 took most of it |
| [#6228](https://github.com/jgong5/ATOM/issues/6228) | Changed | Read: no column. Page order is the cache's state and no statistic of the batch, so it stays among what the laws leave out |
| [#6031](https://github.com/jgong5/ATOM/issues/6031) | Changed | Each layout fits these columns on its own recordings, two of each for a `k` other than 1, and times its products alone. [#6180](https://github.com/jgong5/ATOM/issues/6180) likewise |
| [#6428](https://github.com/jgong5/ATOM/issues/6428) | Kept | A wait before the first kernel, in no column |
| [#6588](https://github.com/jgong5/ATOM/issues/6588) | Changed | The first serve to test `slot(k)` on uneven contexts. It adds a vLLM request past 131,072 tokens, read apart from the bar |

### vLLM's step law and host law

*Revised (2026-12-25, #5465, [Ruling](https://github.com/jgong5/ATOM/issues/5465#issuecomment-8068236111)):*
vLLM gets a step law for device time and a host law, both measured on real serves of vLLM.
Until they land its steps keep the step roofline, and no constant is fitted meanwhile.
#4814's acceptance does not wait for them.

**What they close.** [#5874's split](https://github.com/jgong5/ATOM/issues/5874#issuecomment-8067941919)
of a real serve against the simulated one, Qwen3-8B TP1 on one MI308X card:

| Real minus simulated, s | TTFT | Decode | Both | Closed by |
|---|---|---|---|---|
| Step price | 16.715 | 2.543 | 19.258 | TTFT: the step law. Decode: the host law's `W_launch` |
| Host inside a step | 0.003 | 13.350 | 13.353 | the host law's `W_launch` |
| Different batches | 0 | 0 | 0 | nothing to close |
| Host between steps | 0.021 | 0.478 | 0.499 | the host law's `E` and `W_post` |
| Frontend and transfer | 0.662 | −0.005 | 0.657 | neither law |
| A missing record | 0 | 0 | 0 | nothing to close |
| Gap | 17.401 | 16.366 | 33.767 | 33.110 by the two laws, 0.657 by neither |

The step law corrects decode's device time too, but those steps end with their launch, so
their price moves with the host law alone. The table assigns seconds to laws; what the laws
leave is known once they are fitted.

The split is one run, with no spread. It ran one request at a time, so it holds no mixed
step and no decode step of several rows. It is also one node's:
[#5900](https://github.com/jgong5/ATOM/pull/5900)'s real serves took 32.15 s to the first
token of the 63,737-token prompt that took 23.86 s here, on another node of the same card
model. The cause is not proven. The nodes' PTL states are a candidate, which
[#5901](https://github.com/jgong5/ATOM/issues/5901) looks into. The split's decode kernel
time was read under the profiler and has no unprofiled check. Prefill kernels took 1.6 to
3.6 times their roofline price and decode's 1.3 times, for a cause not known. The step law
measures the seconds and scales no roofline price.

**The host time is the eager mode's own work.** With `enforce_eager`, vLLM
launches a decode step's kernels one by one, near 500 a step. In #5874's
trace the last kernel of a decode step ends as its launch returns, and no blocking HIP call
falls inside a launch. The 13.350 s is therefore the launch loop, vLLM's intended work in
this mode, and the host law prices it. A serve with compiled graphs launches otherwise,
stays refused, and would need its own laws. A blocking call inside a launch, if a recording
shows one, is left out of the label and reported, since Compass does not model an engine's
stalls.

**What records a step.** A real serve of the pinned image, eager, without a profiler and
warmed as `mvp_compare.sh` warms its real servers, whose `--worker-cls` is a recording
subclass of vLLM's own worker. For each step it writes the rows as `project.batch_view`
reads them, so a mixed step is recorded as one, and one of two labels. Every rank takes the
same kind of step, by step index in fours: a held step, the step behind it, the step after
that, a free step.

- **Held steps give the device time.** The worker queues one long kernel ahead of the step,
  sized at start to run 100 ms on that card, so that the step's own kernels wait for it and
  then run back to back. `D` is the time between a device event after that kernel and one
  after the step's last. At TP2 a one-element all-reduce follows the long kernel, so that
  the ranks leave it together. A step whose first event completed before its launch returned
  is cut: ATOM's launch-exposed cut (`09`), which without holding would take every decode
  step of #5874's serve but those behind a prefill. A step that reads KV is not held.
- **Free steps give the host time.** `E` runs from the start of `Scheduler.schedule` to the
  worker's `execute_model`; `W_launch` from there to `sample_tokens`' return; `W_post` from
  the output's arrival to its hand-over to the frontend. On a step that reads KV, the time in
  the connector's `start_load_kv` is cut from `W_launch`, which so starts at the read's end.
  The wait for the output is in none of them, and time in blocking HIP calls elsewhere comes
  out through `compass/tools/parity/blocked.cpp`.

The other two give no label. The step behind a held one runs behind its long kernel. The step
after that launches straight from the wait for the held step, as no step of a plain serve
does, and is slower for it.

Free steps also keep vLLM's own elapsed time (`IterationTimer`), which checks the two laws
together. The serve runs concurrency 1, 2, 4, 8 and 16, each with 22 sessions of two turns.
The first turns' prompts are 500, 8,000, 24,000 and 72,000 tokens in rotation, a second
turn's is its first with 1,000 tokens more, and every answer is 300 tokens. Batches of 2 to
32 requests follow, of long and short contexts. So it holds prefill, decode and mixed steps,
and prefill behind a cached prefix. Its lengths enclose #5874's serve, whose first prompt
had 660 tokens and whose longest context reached 68,309.

**Holding a step works in the data at hand.** #5874's trace, taken under the profiler, has
five decode steps that vLLM itself queued behind a prefill. All 496 kernels of each were
still waiting when its last launch returned, and no launch call took over 0.13 ms:

| Prompt tokens in the step before | Kernels, ms | First start to last end, ms |
|---|---|---|
| 660 | 5.81 | 5.85 |
| 14,585 | 8.86 | 8.90 |
| 1,682 | 8.87 | 8.91 |
| 1,484 | 9.06 | 9.10 |
| 1,110 | 9.13 | 9.16 |

V1 opens with the part the trace cannot show, a hold by a kernel that is not vLLM's and no
profiler. One TP1 request of 2,000 prompt tokens and 121 output tokens gives 120 decode
steps in threes, 40 held and 40 free. The script that runs it stays out of the tree, and
V1's PR states its three figures. If any passes its bound, V1 stops there and escalates,
before the rest of the recorder is written:

| V1 stops if | Bound | Where the bound comes from |
|---|---|---|
| A launch waits for the held queue | The long kernel has ended when the last launch returns, in more than 2 of the 40 held steps | A launch that waits returns only once that kernel ends, at 100 ms. One that does not wait returned its step's last launch at most 31 ms after entry in the five steps above, and a whole decode step takes about 19 ms without the profiler |
| `D` does not repeat | `D` is over 5% from the median of the 40, in more than 2 of them | In the trace, none of the 1,251 decode steps has a kernel time over 3.1% from its turn's median |
| `D` is the launch time | The median `D` is over 0.75 of the free steps' median `W_launch` | A step that is not held ends with its launch, a ratio of 0.99 in the trace. A held one should give its 8.7 ms of kernels over about 19 ms, 0.45 |

The first two allow 2 steps for the host's own stalls: one decode step in the trace took over
100 ms to launch, with nothing held. The profiler slows the launches, to about 27 ms a step
from 19 ms, so the trace's launch times are high for V1's serve, and the third bound compares
with that serve's own. A single launch call gets no bound: 9 decode steps of the trace have
one over 1 ms with nothing held.

The five held steps' kernels took 1.4 to 3.1% longer than their turn's median, so a held `D`
may read that much high. The laws do not correct it, and V3's elapsed-time check includes it.

*Rejected:* vLLM's iteration log alone, whose time includes the host's gaps and whose
workload fields are sums that do not give each row's context; a profiled window, which
slows the host and whose kernel times carry the profiler's own error; and only the decode
steps a serve queues behind a prefill, which are the first of each answer, so they come one
a request and hardly cover the contexts and row counts the vectors are fitted over.

**The step law's form.** `StepLinearLaw`, its non-negative solver, hulls and held-out errors
are reused, over [the columns above](#the-step-laws-columns-on-sglang-and-vllm), which name
no kernel ([#941](https://github.com/jgong5/ATOM/issues/941#issuecomment-6162749853)). The
two prompt vectors are told apart by the batch, whether a row of it has one token. A step
whose rows all do takes a decode vector, its row count's or else `eager` (#7095).

So a mixed step is priced whole by one vector. Adding a prefill price to a decode price would
count the body's fixed cost twice. A one-token prompt row counts as a decode row:
`project.batch_view`, which both the record and the simulated step read, marks every
one-token row as decode. ATOM's laws, without the mixed vector, still refuse a mixed step.
Graph rungs and padding do not apply to an eager step.

**The host law's form.** `fit_host`'s solver and its features (step, tokens, rows) are
reused, with the kinds `decode` and `prefill`. A mixed step is `prefill`: every step with a
prompt row launches both attention kernels. Its launch provider and its other segments read
ATOM's runner and are left out. Jitter and waits for another request stay out, as in `09`.
*Revised (2027-01-02, #6941):* a decode's `W_launch` takes a constant and one more past five tokens, in place of its
tokens and rows. There vLLM leaves its own matrix kernel for torch's, which takes longer to launch. It is a launch
path as a column, which the engine's provider predicts, as in ATOM's host law
([#2958](https://github.com/jgong5/ATOM/issues/2958#issuecomment-6729555201)), and the law names no kernel. vLLM's
README states the measured launches, the part of the rise that is not explained, and where the column does not hold.

**Each law's key.** A run whose settings differ from a law's key is refused, naming the
field.

| Key | Step law | Host law |
|---|---|---|
| Model, dtype, KV cache dtype, block size, `enforce_eager` | yes | yes |
| vLLM image digest, card model, ROCm stack, torch | yes | yes |
| PTL state | yes | no |
| TP width, attention backend, KV connector and its side | yes | yes |
| vLLM's environment variables off their default | yes | yes |
| Host CPU, NUMA settings, executor class, `async_scheduling` and its depth, `disable_log_stats`, DP width | no | yes |

The card model, stack, torch and PTL state come from `keyed_platform(kind, platform)`, as
`memory.key` takes them, so `matrix.py` puts PTL in the step law's key and not in the host
law's ([ruling](https://github.com/jgong5/ATOM/issues/1434#issuecomment-6245078946)). The
recorder and `mvp_compare.sh`, for its real serve, read PTL with `node._ptl`, which refuses
cards that disagree. A simulated run states its machine's, and `mvp.sh` builds that at PTL
`disabled`. V5 therefore serves on cards that read `disabled`: `vllm_laws.sh` checks them
before it serves, and changes no card's state. `mvp_compare.sh` reads its cards before either
run, and stops where they differ from the step law's.

That machine's stack and torch are MI355X's, so `mvp.sh` states the run's in the laws, as it
does in the memory readings. The image digest is what holds two stacks apart: `vllm_laws.sh`
reads it with `docker inspect` and passes it to the recorder, and `mvp.sh` writes its own
container's into the run file. Partition mode and power cap are not in the key. ATOM keys
neither, and the same ruling found them equal on the hosts it compared.

The host CPU tells two host laws apart and refuses no run. The simulated side takes it from
the law, as `refuse_unfitted_host` does, and compares the row's other fields. DP width is not
in the step law's key, since a dense model's DP ranks step alone.

The environment variables are all that vLLM's `envs.compile_factors()` returns, since a switch
such as `VLLM_ROCM_USE_SKINNY_GEMM` or `VLLM_BATCH_INVARIANT` changes the kernels within one
image. A hand-picked part would silently miss a switch that a later vLLM adds. The rule is
the memory readings' key's: a variable off its default is in the key, unless listed with a
reason as unable to change what is measured. One function applies it from the list it is
given, which [#5899](https://github.com/jgong5/ATOM/issues/5899) adds to
`compass/engines/vllm/memory.py`. The laws pass it their own list, since a switch can change
a kernel's time and leave memory alone. A setting in vLLM's config that is off its default and
in no row is refused by name, by `memory.key`'s own check (`_moved`) with the laws' list.

A KV connector is in the key because vLLM drops its ROCm attention backend under one. The
image digest covers vLLM, torch and ROCm. `max_model_len`, `max_num_batched_tokens`,
`max_num_seqs`, `long_prefill_token_threshold` and the scheduler's other limits change which
steps are made, not what a given step costs. The law file records them, and the hull marks a
step outside the measured range `EXTRAPOLATED`.

**The node is stated, not keyed.** The record names the node its serve ran on (`host`) and its
cards' PCI buses, and both laws carry them into the run file. `host` is the docker host's name,
since `socket.gethostname()` in the container gives the container's id. `vllm_laws.sh` (V5)
runs on the docker host and passes its `hostname` to V1's recorder, which does not start
without it. `mvp_compare.sh` (V5) runs there too and compares its own `hostname`. A
simulated serve prices by the laws whatever node it stands for, and its worker logs which
node and cards they predict. `mvp_compare.sh`, which sets a real serve beside it, prints a
warning naming both sides where the real one ran on another node or card: that difference is
then no measure of the laws. No ratio carries a law from one node to another; the other node
gets its own serve.

This is a warning and not a refusal because no key of ATOM's laws names a node or a card. They
refuse another card model, stack or torch, and the step law another PTL state. A run predicts
the host its laws timed from any machine (`09` D54), and `validate.cost` states the cards
beside a residual (README, principle 12). A simulated run also has no node of its own to
compare. ATOM's laws print no warning either, but the gap between the two nodes above, over a
third, is too large to leave unsaid. If #5901 finds that a setting causes it, that setting
joins the key of each law whose time it moves. PTL is in the step law's already.

*Rejected:* the node in the key. It would refuse every run that does not repeat the
recording node's name, which a user can only copy from the law.

**How the two add up.** `plugin.py`'s `_charge` runs `01` D4's recurrence, with the engine
core's own order of calls:

```
launch     = max(now + E, launch_end of the step before)
read_end   = the last end of the step's KV reads, started at launch; launch if it has none
launch_end = read_end + W_launch
end        = max(max(read_end, end of the step before) + D, launch_end)
```

The output is ready at `end`, and `W_post` follows, with `W_loop`, the rest of the engine
core's loop to the next schedule, where the law states it. An executor that runs its worker
in the engine core holds the engine core until `launch_end`; the others do not. vLLM waits for a
step's reads inside `execute_model`, before the forward, so a read moves both the launch and
the device's start. It counts once either way: the step ends at `read_end` plus `W_launch`
or at `read_end` plus `D`. Reads that vLLM orders after its compute stream start no earlier
than the end of the step before, as today. No wait is measured: the device's wait for the
host and the host's wait for the device both come out of `max`, once each. A decode step
ends at `launch_end` and a long prefill at its start plus `D`. The accepted error is on a
step where some kernels wait for their launch and others do not, which `max` prices as if
all did or none. V3 reports it, with no bar: the free steps' elapsed time less the
recurrence's, for decode and prefill.

**What neither law covers.** The frontend and transfer's 0.657 s: where the run file's `host`
entry states them, its `tokenizer` term prices the tokenizer's part and its `http_intake` term
the API server's intake of a request. The rest stays unpriced. The first cold forward, the
CPU's cache state and the host's jitter are not modelled. A step kind with no fitted vector
aborts the run. It does not fall back to the roofline, which would mix two prices in one run.

**Code tasks.** Lines are `line_count.py` code / test lines. W27 does not wait for them.

| # | Task | File set | Code / test | Depends on |
|---|---|---|---|---|
| V1 | First the check of held steps, on one MI308X card. Then the recording worker, the engine core's stamps, the laws' key with the platform read at the serve, the node and cards in the record, and one-token rows as decode | `compass/engines/vllm/{record,plugin,project,laws}.py`, `HOOKS.md`, `compass/cost/node.py`, `compass/engines/atom/parity/blocked.py`, `tests/compass/engines/{test_vllm_record,test_vllm_walk}.py`, `tests/compass/sync_sites.json` | 330 / 155 | this design, #5899 |
| V2 | The mixed vector and the eager decode vectors, in the law and its fit; K2 replaces their columns | `compass/pricing/step/{step_linear,step_linear_fit}.py`, `tests/compass/test_step_linear_mixed.py` | 185 / 135 | this design |
| V3 | Samples from V1's record, the host law's fit on them, and the node and cards in both laws | `compass/engines/vllm/fit.py`, `compass/pricing/step/step_linear_fit.py`, `tests/compass/engines/test_vllm_fit.py` | 235 / 120 | V1, V2 |
| V4 | The adapter prices by both laws: keys checked, the laws' node and cards logged, each step's batch logged, the `host` entry read, `_charge`'s recurrence | `compass/engines/vllm/{runner,plugin}.py`, `README.md`, `tests/compass/engines/{test_vllm_laws,test_vllm_runner}.py`, `tests/compass/sync_sites.json` | 160 / 160 | V1, V2 |
| V5, the scripts (#6196) | What records a serve, fits both laws, compares them with a real serve under the node warning, the PTL check and the bar, and splits the gap | `scripts/compass/acceptance/{vllm_laws.sh,vllm_laws.py,mvp.sh,mvp_compare.sh,mvp_serve.sh,README.md}` | 590 / 0 | V3, V4, #5887 |
| V5, the laws (#5988) | The recording serve and the real serves on one MI308X card, both laws fitted, the comparison and the gap split again, held to the bar | `scripts/compass/acceptance/{README.md,vllm_laws.py}` | 20 / 0 | #6196, #6190, #6191, #6128 |

V5 takes the recording serve, then three real serves of #5874's conversation by
`mvp_compare.sh`, each against one simulated run. All four run on one card of one node, one
after the other, with #5874's server flags. #5874's own real serve is not compared with the
laws. `vllm_laws.sh` runs the whole, `vllm_laws.py` sends the recording serve's requests and
splits the gap, and `mvp.sh` takes the laws into its run file.
`warm`, `warmed` and `waited` move from `mvp_compare.sh`'s embedded script to `mvp_serve.sh`,
so that `vllm_laws.sh` warms its serve by the same code.

The split matches the two sides step by step. The simulated side's batches come from V4, whose
engine core logs `project.scheduled` and the step's elapsed seconds once a step. The real side's come from vLLM's iteration log,
which `MVP_SERVER_ARGS` turns on. vLLM prints an iteration once a later one runs, so
`mvp_compare.sh` sends its real server one last request after aiperf. The laws are accepted,
and #5988 closes, when they meet the bar below and, from these serves:

- both laws are fitted, with their held-out errors and V3's elapsed-time check printed;
- the node warning stays silent on this pair, and prints on it once the law's `host` is edited;
- `mvp_compare.sh` runs on this pair, and stops naming `ptl` once the step law's is edited;
- the gap over the turns both sides finish is split by phase into three rows, time inside
  matched steps, different batches, and time outside steps, which sum to it.

TTFT p90, TPOT p90 and both throughput rows of `mvp_compare.sh` each have a bar, 10% of the
real serve, on each of the three ([Ruling](https://github.com/jgong5/ATOM/issues/5465#issuecomment-8082982132)).
The three rows of the split have none. They are #5874's with its first two
joined, since separating kernels from launch takes a profiled serve, and with its last three
joined as time outside steps.

V5 fits Qwen3-8B at TP1, and #6031 at TP2, at DP2 x TP1 and for each side of a TP1
prefill-decode pair: these differ in key, so each has its own recordings and its own two laws.
Of #6031's layouts TP2 and the pair meet the bar on 16 unequal streams, one real serve a layout,
the pair's TTFT p90 by errors that cancel (#7097). DP2's three serves of them differ by more
than the bar, so it is neither met nor missed (#6970).
`scripts/compass/acceptance/README.md` states each one's errors.

### SGLang's step law and host law

*Revised (2026-12-27, #6130, [owner's decision](https://github.com/jgong5/ATOM/issues/6046#issuecomment-8107301170)):*
SGLang gets both laws too, in the form of ATOM's, each departure below naming the SGLang
behaviour that needs it. The step law's columns name no kernel
([#941](https://github.com/jgong5/ATOM/issues/941#issuecomment-6162749853)). What is not
said here is as [vLLM's](#vllms-step-law-and-host-law). A run without them keeps the step
roofline. SGLang's files are v1.0.0's, under `sglang/srt`.

**What they close.** [#6046](https://github.com/jgong5/ATOM/issues/6046#issuecomment-8098131490)
at one stream, Qwen3-8B TP1 on one MI308X card. The step law's part runs from the simulated
step, 66.7 ms a prompt and 4.47 a decode, to the spikes' held one, 220.0 and 10.0:

| ms | Real | Simulated | Gap | Step law | Host law | Neither |
|---|---|---|---|---|---|---|
| TTFT | 227.9 | 67.0 | 160.9 | 153.3 | 2.7 | 4.9 |
| TPOT | 10.44 | 4.47 | 5.97 | 5.53 | 0 | 0.44 |
| TTFT, both laws (#6203's stamped serve) | 227.1 | 224.0 | 3.1 | 1.4 | −0.8 | 2.5 |
| TPOT, both laws | 10.11 | 9.99 | 0.11 | 0.09 | 0 | 0.02 |

TTFT's 4.9 is 3.2 in the processes outside the scheduler and 1.7 that a prompt step on an
idle server lasts past its held reading. TPOT's 0.44 is 0.20 of bursts and other time
between steps, and 0.24 between #6046's decode step and the spike's, its cause not read.

**What sets a step's time.** From the kernels' source and the two spikes,
[#6149](https://github.com/jgong5/ATOM/pull/6149) and [#6164](https://github.com/jgong5/ATOM/pull/6164),
which hold each reading, its run and its range:

| Part | Depends on | Read as |
|---|---|---|
| Matrix products, 206 of 220 ms at 1,000 prompt tokens | The row count alone, by jumps, since hipBLASLt picks a kernel by it: 7,000 rows take longer than 14,000. A decode graph runs its padded rows (`BaseCudaGraphRunner._pad_to_bucket`) | Timed alone at every row count, and given |
| Prompt attention | Each request's new and cached tokens | Fitted: the sums of N_Q², N_Q·cached and cached |
| Decode attention | Each row's context and place, and the graph's size. The summed context alone hardly matters | Fitted: `context`, `graph_padding` and `slot(k)` of N_KV |
| The rest: norms, rotary, sampling | The step's rows | Fitted: `step`, `rows`, `tokens` |

**The step law's form.** Three vectors, a graph decode's, an eager one's and a prompt step's, over
[the columns above](#the-step-laws-columns-on-sglang-and-vllm). A decode's rows are its graph's
padded rows, or its own past the largest graph, so one vector serves graph decodes of every
size, where ATOM has a vector a graph size. A prompt step's rows are its
requests, and a decode mixed into it is a request of one token.

**What records a step.** Hooks on a real serve of the pinned image, through SGLang's own hook
registry and without a profiler. They write each batch as `project.batch_view` reads it, and:

- **Device time.** Events on `forward_stream` around the step. *Revised (2026-12-31, #6933):* a
  decode's holds the stream's time since the step before too, as ATOM's label does
  ([#843](https://github.com/jgong5/ATOM/issues/843#issuecomment-6116328961)): the wait for the
  schedule's stream and the gather of the last tokens. It is the median of the decodes of its kind,
  graph or eager, that waited for that step, less the recorder's part, timed on two pairs of its events
  with nothing between. A decode on an idle card is charged it too, about 0.01 ms of its 10.
  An eager step is held as vLLM's are, in fours, so that no label comes from the launch straight after the wait for a
  held step. Its long kernel is queued right after `init_forward_metadata`: before the step it
  would hold a prompt's launch, which waits there (below). A step that replays a graph is not
  held: it launches in 1.2 to 1.5 ms, and a hold moves its reading by at most 0.06.
- **Host time.** `E` runs from the pass's start, intake included, to the forward's entry;
  `W_launch` from there to the wait for a result, or the pass's end, less blocking HIP calls; `W_post` from the result's
  arrival to the pass's end, at the kind of the step it reads. `W_graph` runs from the forward's entry
  to the step's first kernel, its graph or an eager step's first after the attention metadata, and is
  kept where the card has run out of work by the launch's end. An idle pass is timed to its read, or whole.
  `E` keeps the passes that admit requests, which ATOM's law leaves out: here that work is
  most of an idle server's 2.7 ms.

Two serves of this load, at two seeds, fit both laws, and each is a load of the rule for
the decodes' `k`. Held-out errors say nothing of a batch they lack: #6128 found vLLM's law up
to 377% off on long rows among short. So each holds, with row count, longest and mean context,
and place drawn independently from seeds posted before it:

- decodes of 1 to 34 rows at least, on both sides of a graph size;
- eager decodes, of over 512 short requests at once: past the largest graph by SGLang's
  defaults, as #6143 ran 520, so no key field moves. The host law's eager kind has no other
  sample, and the decode vector's rows need them: what is neither product nor attention
  takes 1.5 ms at 40 rows and 5.2 at 520, more than a line up to 40 gives;
- requests of 18,000 to 75,000 tokens among short ones, first, last, in the middle and
  several together, and batches of equal length, short and long;
- cached prefixes from none to most of the prompt, a one-token remainder included;
- prompt steps of one token to the chunk limit, when idle, after a decode and after a prompt.

The fit prints each column's variance inflation.

**The host law's form.** vLLM's features, over four kinds: a decode that replays a graph, an
eager decode, a step with a prompt, and an idle pass. It has no path column. A replay launches in 1 to 2 ms and the
next two in about 40, so one vector would price neither.

**Each law's key.** vLLM's rows with SGLang's settings, and these. The environment variables
are found by the adapter's `memory.environment`, with the laws' own list.

| Key | Step law | Host law |
|---|---|---|
| Captured graph sizes and padding, context length (it ends the last partition bucket), page size | yes | whether graphs are captured |
| `--disable-overlap-schedule` | no: it changes no kernel | yes |

**How the two add up.** The adapter runs SGLang's own loop, so the read falls where the
schedule puts it, and only the launch and the clock's advances are the law's:

```
launch = now + E
return = launch + W_launch
end    = max(max(launch + W_graph, end of the step before) + D, return)
read   = max(return, end of the step read), then W_post
```

`event_loop_overlap` reads the step before, and `event_loop_normal` the one just launched.
Each wait is one `max`, so it counts once: host time behind a running step delays nothing.
`W_graph` is topic 18's: the part of `W_launch` before the graph's launch, fitted per kind on
steps that start on an idle card. Here an eager step has it too, up to its first kernel after
`init_forward_metadata`, since `D` starts there; ATOM's multi labels run from the entry. A law
without it starts each step at its launch.
A control that held the launch 1, 2 and 4 ms before the graph moved the end of a step on an idle
card by 0.97 to 4.02 ms under either schedule, and of one behind a running step by at most 0.05.

| Case | Priced or refused |
|---|---|
| Mixed batch (`--enable-mixed-chunk`) | One prompt step, whose decode rows are requests of one token, as `ScheduleBatch.mix_with_running` runs them |
| Decode past the largest graph | By its own rows; a row count with no timed products is refused |
| Short prompt behind a cached prefix | Its attention over the whole context. Its launch, about 40 ms, is the floor if the step before ends `D` or more before the launch returns; behind a longer one `D` alone sets the end. Either way it is too early by the launch's wait below |
| A pass that holds a prefill (`PrefillDelayer`) | With decodes, an ordinary pass. With nothing to run, one idle pass, 0.17 ms where it is 0 today. The delayer's gather over TP ranks is not priced |
| `--disable-overlap-schedule` | As above, by a host law of its own serve; refused without one |
| A pass that reads a result and launches nothing | One idle pass, then the read and its `W_post` as above |
| A result read before the launch (`should_process_last_batch_early`) | Refused, as today: it takes `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL`, or a grammar under a drafter |
| Bursts | Slow passes on a shared node, 0.23 to 0.27 ms a decode on average, cause not traced. The host fit's outlier rule drops them, and no run prices them |

**What neither law covers.** The frontend, as for vLLM, and these, until each issue closes:

| Left out | A run is off by |
|---|---|
| A prompt's launch waits for the step before, in SGLang's `masked_fill_` ([#6144](https://github.com/jgong5/ATOM/issues/6144)): an inefficiency, which Compass does not price | The earlier result is early, by a median of 11 to 12 ms after a decode and 39 to 40 after a prompt step. A prompt step shorter than its launch also ends early, by the difference or by what the step before had left, the smaller: at one token about 29 ms behind a long prompt step and 11 to 12 behind a decode, at 200 none. Each such step adds its own, so over a queue the loss adds up and delays every running decode |
| Page order ([#6228](https://github.com/jgong5/ATOM/issues/6228)) | Cheap once two or more streams have filled the pool. On the pages of simulated serves of 2 to 8 streams it adds up to 6% to a prompt's attention. It adds 4 to 10% to a decode's over 4 or 8 rows (about 3% of the step), and up to 28% to a one-row decode's (at most 7% of the step). No price has a term for it: the cost follows how many separate regions of the pool nearby tokens lie on, which no statistic of a batch states |
| An idle server's prompt step | It was cheap by 1.6 to 2.7 ms from 200 tokens. It has the same wait: its first kernel launches 1.1 ms after the entry, which `W_graph` states. That is read, not shown by the control, since these steps scatter by more than its delays. The other 0.5 to 1.6 ms, by subtraction, is not isolated and no constant is added. In two graded serves the median error is +0.16 ms under the overlap schedule and -0.38 without it |
| A prompt step of 5 to 16 tokens on an idle card ([#6890](https://github.com/jgong5/ATOM/issues/6890)): an inefficiency, which Compass does not price | Read with Qwen3-8B on one MI308X. It ends early, by a median of 2.6 ms under the overlap schedule and 2.1 without it. aiter rounds these sizes up to 8 or 16 rows, the only two at which it has a tuned kernel for this model's qkv product on this card. At each of the 36 calls its Python checks and converts its arguments again, which a plan kept for each shape would mostly spare ([#6929](https://github.com/jgong5/ATOM/issues/6929)). In [a trace](https://github.com/jgong5/ATOM/issues/6890#issuecomment-8251305215) such a call takes 53 to 57 us longer than one that goes to `F.linear`, about 2 ms a step: most of the error, not all of it. The kernel itself gains about 1 us. No column of the token count states it: which sizes have a tuned kernel is aiter's table, not a property of the batch |
| A prompt step of one token on an idle card ([#6928](https://github.com/jgong5/ATOM/issues/6928)): the longer ones have an inefficiency, which Compass does not price | It ends 2.2 ms late under the overlap schedule and 3.1 without it, by the median. With a `rope_scaling`, here YaRN, SGLang does not take its one kernel for the norms and the rotary: `_reshape_for_qk_norm` reshapes slices of the qkv product. At one token that is a view. From two on it copies, twice a layer, 72 launches a step. ATOM's Qwen3 copies the same slices by default, whatever the rotary: its one kernel needs `ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION`. Either engine could spare the copy |

**Shared code.** An engine may not import another (`compass-engines-independent`), so what
both call moves to `compass/pricing/step`: from vLLM's `laws.py` the kinds, the launch rule,
`charge` and what a run refuses of the two laws; `fit.py`; the recorder's hold, files,
guards and server run; and the timing loop of `operators.py`, which launches the matrix
products. They stay functions, which an engine calls with its key and its kinds. Hooks, key
fields and kernel launches stay with their engine. SGLang's step reads no KV, so its
`charge` starts at the launch. *Rejected:* a copy in SGLang's adapter, which each later
correction would have to reach twice.

**Code tasks.** Estimated as vLLM's. K4 and K5 above take out S2's walk and #6272's attention
launches.

| # | Task | File set | Code / test | Depends on |
|---|---|---|---|---|
| S1 | The shared code moves, vLLM's prices unchanged to the digit | `compass/pricing/step/{serve_laws,serve_fit,serve_record}.py`, `compass/engines/vllm/{laws,fit,record,operators,runner}.py`, their tests | 230 / 40, about 600 lines moved | #6190, #6099 |
| S2 | The walk, each attention kernel's groups and costs, and a decode vector over `MIXED` | `compass/pricing/step/{attention_walk.c,attention_walk.py,step_linear.py,step_linear_fit.py,serve_fit.py}`, both `pyproject.toml`, `tests/compass/test_step_linear_sglang.py` | 510 / 200 | S1 |
| #6272 | SGLang's kernels and products timed alone, the two speeds with their spread, and the step law's key | `compass/engines/sglang/{operators,laws,memory}.py`, `compass/pricing/step/serve_record.py`, `tests/compass/engines/{test_sglang_laws,test_sglang_operators}.py` | 570 / 145 | S2 |
| S3 | First the check of a held step on a mixed batch and behind a cached prefix. Then the recorder's hooks and the host law's key | `compass/engines/sglang/{record,laws}.py`, `HOOKS.md`, `tests/compass/engines/test_sglang_record.py` | 290 / 150 | #6272 |
| S4 | SGLang's fit; the adapter prices by both laws under either schedule, with the idle pass and the pass that only reads; `check_server` takes them; the README's statement | `compass/engines/sglang/{fit,runner,plugin}.py`, `HOOKS.md`, `README.md`, `compass/pricing/step/{serve_fit,serve_laws,step_linear}.py`, `tests/compass/engines/{test_sglang_laws,test_sglang_runner}.py` | 300 / 215 | S2, S3 |
| S5 (#6203) | Two recording serves, eager decodes included, and three real serves on their card, both laws fitted once, the comparison and the gap split again | `scripts/compass/acceptance/{sglang_laws.sh,sglang_laws.py,mvp.sh,mvp_compare.sh,README.md}` | 480 / 0 | S4, #5988, K5, #6492 |

S3's check has V1's bounds. A batch that cannot be held is refused, not priced on trust.
S5 does V5's work at TP1. [#6180](https://github.com/jgong5/ATOM/issues/6180) does it at TP2, at
DP2 x TP1 and for each side of a TP1 prefill-decode pair, each on its own recordings. Only TP2
meets the bar: the pair misses it at 32 streams and, with Mooncake's wait (#7131) taken away, there and
on unequal ones (#7132), and DP2 misses TTFT p90 at 8 streams and throughput on unequal ones (#7156). DP2's three
serves differ by more than the bar on the unequal ones' TTFT and TPOT p90, so these are neither met nor missed.
`scripts/compass/acceptance/README.md` states each one's errors.
TP2's conversation reads −0.7% on TTFT p90 since #7038 (above), +8.8% before. On the stamped serve it is 40 ms low:
the step law 30 ms high, where it was 492, and other parts 70 ms low.

**S5's bar.** TTFT p90, TPOT p90 and throughput of the simulated run, each within 10% of a
real serve's on the recording card ([Ruling](https://github.com/jgong5/ATOM/issues/5102#issuecomment-7880565917), D45),
on `mvp_compare.sh`'s conversation, and on #6046's load at 1, 8 and 32 streams, which fills
the first table again. No constant is fitted to meet it. On a miss S5 reports the gap by the
left-out table's causes, late results and lost device time apart. The launch's wait would go
to the owner, since a rule keeps it unpriced. *Result (2026-12-31):* met, each metric within
1.9% on all three serves, in the two tables above.

## D135. The acceptance scripts

All under `scripts/compass/acceptance/`, each exiting with the code it prints:

| Script | Item | Prints |
|---|---|---|
| `standalone.sh` | A2 | `STANDALONE_RC=<rc>` |
| `roofline_nogpu.sh [--device D]` | A4, A8 | `ROOFLINE_NOGPU_RC=<rc> DIGESTS_EQUAL=<0/1>` |
| `mvp.sh <engine> <tp1/tp2/dp2>` | A5 | `MVP_RC=<rc> DIGESTS_EQUAL=<0/1> UNHOOKED_TIME_READS=<n>` |
| `mvp_compare.sh <engine> <config>` | A7 | simulated and real TTFT, TPOT, throughput side by side |

A digest is the sha256 of the step table `compass/core/step_table.py` builds from a run
and the recording authority writes for every engine (D126). It holds virtual time and no
wall time; two runs of one run file are equal
when their digests are. Hashing a run's output files was rejected: they carry wall
stamps. `mvp.sh` takes `UNHOOKED_TIME_READS` from `compass.tools.clock_scan` over the
engine's installed sources. `standalone.sh` imports every module under `compass.core`,
`compass.cost` and `compass.pricing` with `pkgutil.walk_packages` and checks
`sys.modules` for `atom`.

## D136. The five cycles, and every upward edge out of L2

#4810 names five module-level cycles: fit with bench, drive and validate; drive with
validate; validate with report. Under D124's placement the three of `fit` cross from L2
upward, beside `calib` and `capture`: D125's rows for W15 and W16, below. The other two
cross no layer, so `compass-layers` does not see them: drive/validate stays inside
`engines/atom`, validate/report inside `tools`. W31 breaks both (*The two cycles inside
a layer*, below).

**Every upward edge out of L2.** Each shared helper moves to the lowest layer that holds
its inputs, with a name that says what it does; what an L2 module reads of ATOM itself
becomes an argument.

| D125 class | Helpers | To | Task |
|---|---|---|---|
| the record format | `parity`: `served.served`, `client_run.RAW`, `ARRIVALS`; `run`: `DP_WAKE`, `INTAKE_RECORD`, `LOCAL`, `TOKENIZER_RECORD`, `source_root`, `_file_digest`; `drive.identity.PTL_CHANGES`, `drive.aiter_jit`; `validate.runs`: `SIDES`, `deployment_side`, `named_by_prefill`, `prefill_join` | `compass/cost/records.py`, the names and readers of what a recorded run writes; the L3 writers and the L4 readers import it | W15 |
| step and op | `flydsl_signature`; `step_labels.group_dummies`, `group_peaks`; `fit.samples.run_fields`, `fit.publish.conditions`, `ranks` | `compass/cost/flydsl_signature.py`; the grouping to `cost/records.py`; the publishing both plugins share to `cost/artifacts` | W15 |
| ATOM's drivers | `bench.ops`: `_split`, `exchange`, `exchange_at`, `routed_rows`, `signature`, `DP_GROUP`, `_dependent`, `_launched`; `bench.measure`: `read_inputs`, `grid_plan`, `measurement_key`, `view_of`, `_span` | the op plugin (`pricing/op/exchange.py`); `measurement_key`, `view_of` and `_span` to `cost/records.py`, since they read a measurement's files; `read_inputs` and `grid_plan` to `pricing/step/fit/steps.py`, since they read L2's `plan`, `keyed_of`, `recorded_level` and `step_labels.digest` | W16 |
| ATOM's drivers and `atom` | `fit/steps.py`'s `get_hf_config`; `capture/peers.py`'s MoE backend and two-batch-overlap reads; `capture/__init__.py`'s `run.atom_source`, `atom_text`, `host_cpu` and its `capture.{driverless,forward}` calls; `fit/launch_pool.py`'s `runner.pp_send.ipc_constants`; `calib/deploy.py`'s `drive.runfile._engine_args` | an argument the caller passes: the ATOM adapter, or the CLI entry through it, reads ATOM and hands the value down | W16 |
| L3 → L4 | `cli.OPS`; `cli.refusing` | `OPS` to `engines/atom/drive/record.py`; `refusing` to `compass/cost/refusal.py`, catching a `Refusal` base that `ArtifactRefusal`, `SpecRefusal` and `GpuRefusal` subclass | W16 |

*Revised (2026-12-20, #4855,
[Ruling](https://github.com/jgong5/ATOM/pull/5139#issuecomment-7879553887)):* `parity.busy`,
which the record format's row first sent to `cost/records.py`, stays in ATOM's adapter. It
walks ATOM's kineto trace, so it reads ATOM rather than naming a run's files, and D138's
cohesion rule keeps it with ATOM's part. The step fit reaches its `floored` through the
engine's feature provider (D130), which L2 already reads, so the edge goes without the
move. Where a row here and D138's split rule place a definition differently, D138's rule
decides.

*Rejected:* leaving a helper where it is and importing it upward inside a function, as
several do today: import-linter counts a function-level import like a module-level one,
so the edge stays in the ignore list and A1 is never met.

**The two cycles inside a layer** (W31,
[Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7703218751)).

- drive/validate, in `engines/atom`: `drive/run.py` imports `validate.bound`'s `_split` and
  `_build`, `drive/lacking.py` its `walked`, `drive/sweep_plan.py` its `_split`, and
  `validate/bound.py` imports `drive.runfile`. `_split` goes to ATOM's feature provider
  (W11, D130). `_build` and `walked`, ATOM's meta build and the walk over it, go to
  `compass/engines/atom/run/modules.py` beside `walk`, the adapter's walker (D133). Then
  `drive` imports nothing of `validate`, and `compass-drive-not-validate` keeps it so.
  *Rejected:* `validate/bound.py` moved into `drive/`, which hides the cycle inside one
  subpackage and files the bound check under a name that does not say what it is.
- validate/report, in `tools`: `validate/__main__.py` imports `report.html`, and report's
  `html`, `ops`, `prometheus` and `kv_receive` import `validate.runs` (`sides`,
  `CLIENT_RUN`, `EXPORT`) and `validate.curves`. Those three names name a run's files and
  go to `compass/cost/records.py` with W15's other `validate.runs` names;
  `validate/curves.py`, the curves a report draws, becomes `compass/tools/report/curves.py`,
  which `validate` and `advice` import there. Then `report` imports nothing of `validate`,
  and `compass-tools-acyclic` keeps every sibling under `compass.tools` acyclic, the only
  sibling cycle there at `e9e71dc48` being this one. *Rejected:* `report/html.py` moved
  into `validate`, which files the report a run writes (`python -m
  atom.compass.report.html`) under validation, and `advice/dashboard.py` would read it
  there.

**What stays cyclic.** Inside `engines/atom`, `run`, `runner`, `kv`, `parity` and `bench`
still import each other after W31 and D138's split: `run` builds the runner and the KV
connectors, and `runner/overrides.py`, `kv`, `parity/runner.py` and `bench/ops.py` call
back into `run`. No task of #4814 owns it: #4810 names five cycles, the Ruling above gives
a task to drive/validate alone, and the cycle is one adapter's own structure, which no
contract of A1 reads. [#4834](https://github.com/jgong5/ATOM/issues/4834) tracks it, in
the backlog.

## D137. The RFC

`compass/RFC.md`, written for ATOM's upstream maintainers, after A5 and A7 have results.
Its outline: the problem and what Compass answers; the five layers and their contracts;
the three extension points; the engine adapter interface with the ATOM, vLLM and SGLang
adapters as its evidence; stages 1 to 4 and the Metrics stage; stage 1 cut into 3 to 6
PRs, each with its file set and line estimate at the commit it cites; A5's and A7's
results linked. Stage 1's cut ships `compass measure device` and `compass measure memory`
as optional probes beside the `assumed` data files (#4810, D132). A design topic was
rejected as its home: its readers are upstream's, not this design set's.

## D138. The split of the tool modules that run ATOM

The move sends 44 tool modules to `engines/atom/` whole (D124); the
[Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7703218751) has
each split into an ATOM part that stays and engine-neutral parts in `compass/tools/` or
lower (#4832). The rule decides per top-level definition, so a script computes it:
`scripts/compass/split_census.py`, which W28 adds, prints each module's definitions by
part and destination, the named result of #4832's tasks.

**What is ATOM's.** #4832's census rule, made exact. A top-level definition (a function,
a class, or a name assignment) is ATOM-bound when it imports `atom` outside the four L0
shims, reads a name bound from `atom` or from a fixed-L3 module (`run`, `runner`, `kv`,
`admit_params`, `launch_features`, `mono`, `capture.{driverless,forward}`), or reads an
ATOM-bound definition, in its module or another. A read is a bare name, or an attribute
chain off an imported module.

**What reads a definition.** The package's code that reads it: a definition, or
module-level code, which stays with its module's ATOM part where there is one. Two
readers show no import, and the script counts both. The CLI's `importlib` dispatch reads
the `main` of each module `cli.COMMANDS` names. `python -m` runs a module's
`if __name__ == "__main__":` block, which reads what it calls and goes with the part it
calls into: the ATOM part when it reads anything ATOM-bound, else the tools part. A reader
one of #4814's tasks adds counts as one the tree has: D126's recorder reads
`detect/determinism.py`, the only such reader in this design; that module moves whole,
because `compare_step_tables` parses the text `StepTable` writes. Tests and scripts are not
readers; they follow the code they name.

**Cohesion settles the definitions free of ATOM** (agent-team `principles.md`, *High
cohesion, low coupling*: what changes together lives together). One the ATOM part reads
and nothing else does (each reader an ATOM-bound definition, a fixed-L3 module, or another
definition staying by this rule) changes only with the ATOM part, so it stays with it.
That keeps what #4832 names as free of `atom` yet not engine-neutral: `parity/busy.py`'s
walk over ATOM's kineto trace and `bench/window.py`, a mixin of ATOM's runner, are read
only by ATOM's parts. `drive/gpu.py`'s rocm-smi reads are AMD's, not ATOM's:
engine-neutral and vendor-bound, like `drive/pp_probe.py`'s carriers (D132). Every other
definition free of ATOM leaves `engines/atom`, one no reader reaches included, since
nothing ties it to ATOM. #4810's deletion test is not this rule's basis: it asks whether
a module earns its keep, not which part a definition belongs to. *Rejected:* every
definition free of ATOM leaving, as #4832's census counts it: a helper only the ATOM part
calls would sit below it with no other reader, a seam with one side.

**Where a leaving definition goes.** Imports only go down, so:

1. One an L0 to L2 module reads goes where D136 sends it, in W15 or W16, or, for the step
   table, where D126 does, in W32.
2. One the ATOM part also reads, or one such a definition reads, goes below L3:
   `compass/cost/records.py` (D136's) for the names and readers of the files a run
   writes; `compass/cost/node.py` for the node a real run measures on (its GPUs and KFD
   holders, its software stack and JIT library, a measured process's stop);
   `compass/cost/extrapolation.py` for the tally of what a run's cost sources priced past
   their support, which a run's summary prints. `bench/ops.py`'s
   collective names go with D136's exchange to `compass/pricing/op/exchange.py`, and
   `drive/reuse.py`'s cost-accuracy `GATE` to `compass/pricing/step/accuracy.py`.
3. Any other goes to `compass/tools/<subpackage>/<module>.py`, beside that subpackage's
   L4 modules.

An ATOM part that would hold name assignments alone sends them with its module's L1 part.
L1 imports a third-party module beyond torch inside the function that reads it (`triton`
in the JIT library), since A2 imports every `compass.cost` module with torch alone.

**How the parts reach each other** (scenario 12). A neutral part reads nothing of the ATOM
part: a definition that did would be ATOM-bound. The ATOM part imports its L1 part, the
CLI and the L4 tools that run ATOM import the ATOM part, and no L3 module imports an L4
part, which `compass-layers` checks.

**The parts at `e9e71dc48`**, in definition lines. These modules keep every definition:
`bench/{engine,ragged,ranks,replay,routing,window}`, `detect/scenario`,
`drive/{lacking,measure_memory,memory_runner,on_arch,rapidserve_memory_runner,record,run,runfile,shard_headers,sweep,sweep_plan}`,
`parity/{busy,holds,mono,replay,runner,traffic,writes}` and `validate/bound` (less what
W11 and W31 move). `parity/traffic` is whole because its `__main__` block calls `Traffic`,
which is ATOM-bound, and only that block, `Traffic` and `drive/sweep.py`'s ATOM part read
the rest. The others:

| Module | Stays | Leaves, to |
|---|---|---|
| `advice/check` | 962 | `REUSE`, `STATES`: `records` |
| `bench/measure` | 466 | `_digest`, `_kind`, with W16's `measurement_key`, `_span`, `view_of`, `VIEW`: `records`; W16's `grid_plan`, `read_inputs`, `_read`, `AGAINST`: `pricing/step/fit/steps.py` |
| `bench/ops` | 4565 | `_specs`, `_values`, `_mori_counts`, `_dtype`, `COLLECTIVES`, `GATHERV`, with W16's `exchange` helpers: `pricing/op/exchange.py` |
| `detect/determinism` | none | all: `core/step_table.py` (D126) |
| `drive/aiter_jit` | 57 | `_roots`: `node` |
| `drive/bundle` | 577 | `recorded_platform`: `tools/drive/bundle.py` |
| `drive/clock_pair` | none | `FILE`, `node`, `Offsets`, `read`: `records`; the `pair` command, `main` and the rest: `tools/drive/clock_pair.py` |
| `drive/gpu` | 61: `quiet`, its preflight | `smi`, `hip_visible`, `kfd_pid`, `add_gpu_flag`, `GpuRefusal`, `KFD` and their helpers: `node`; `smi_gpus`: `tools/drive/gpu.py` |
| `drive/identity` | 73: `identity`, `ptl_changes`, `phase`, `clock_ns` | `_stack`, `_device`, `_ptl`, `_model`, `_commit`, `PCI`, `BRAND`, `MODELS`, `AITER_ABBREV`: `node`; W15's `PTL_CHANGES`: `records` |
| `drive/jit_cache` | none | `library`, `restore`, `save`, `stack_key`, `RULES` and their helpers: `node`; `main`: `tools/drive/jit_cache.py` |
| `drive/reuse` | 316 | `GATE`: `pricing/step/accuracy.py` |
| `drive/serve` | 273 | `RUN_JSON`: `records`; `POLL_S`, `STOP_GRACE_S`, `_stop_signals`, `_stop`, `_kfd`, `_live`: `node`; `DEPLOY_PORTS`: `tools/drive/serve.py` |
| `parity/__init__` | 683 | `TRANSFERS`, `ROUTES`, `read`, `prefill_transfer_ids`, with W15's `ARRIVALS`: `records`; `compare`, `compare_routes`, `transfers`, `TIMESTAMPS`, `_request_ranks`: `tools/parity/__init__.py` |
| `parity/blocked` | none | `LIBRARY`, `Blocked`, `loaded`: `node`; `build`, `SOURCE`, with `blocked.cpp`: `tools/parity/blocked.py` |
| `parity/client_run` | none | `response_id`, with W15's `RAW`: `records`; the export writer (`write`, `records`, `arguments`, `given` and their names): `tools/parity/client_run.py` |
| `parity/served` | none | all, W15's `served` and what it reads: `records` |
| `report/extrapolation` | none | `of_run` and its tally, `FIELD`, `REFUSED`: `cost/extrapolation.py`; `main`, `USAGE`: `tools/report/extrapolation.py` |
| `report/split` | 331 | `FILE`, `STEPS`, `_side`: `records` |

The task's script recomputes the table at its own base: W15 and W16 change what L2 reads,
so a definition this table places may change part. `parity/busy.py`'s `floored` stays in
ATOM's part: ATOM's feature provider reads it (D130), and the cohesion rule keeps a walk
over ATOM's trace with ATOM. *Revised (2026-12-20, #4855,
[Ruling](https://github.com/jgong5/ATOM/pull/5139#issuecomment-7879553887)):* it first
left with W15. `bench/runner.py`, which the move leaves in L4
since nothing imports it by name, is ATOM's: a subclass of ATOM's recording runner that
`bench/engine.py` names by qualname, part of ATOM's runner seam (D133). W30 moves it to
`engines/atom/bench/`.

**The tasks** cut #4832 under `split_loc` by subpackage: W28 drive (with the script and
`node`), W29 parity, W30 bench, report and advice; W31 takes the two cycles
(D136); W32 takes `detect/determinism` with the recorder (D126). Each moves definitions
without changing them, so its tests are the existing ones, their import lines rewritten,
plus W28's test of the script.

## D182. Prefill-decode on the vLLM and SGLang adapters

The owner ruled on 2026-12-23 (#5533) that P/D on the vLLM and SGLang adapters joins M4,
which revises D134's scope.

**Scope.** One prefill and one decode instance, each side in one of the MVP's three
layouts (TP1, TP2, DP2 x TP1), the same TP width on both sides and either DP width on
either side; Qwen3-8B; the step roofline. The rest is
[#5541](https://github.com/jgong5/ATOM/issues/5541) (backlog): the push flows, other
transfer backends, more than one instance a side, unequal TP, and PP. Unequal TP needs
each engine's TP fan-in and fan-out (vLLM's `moriio_tp_mapping.py`, SGLang's
`CommonKVManager._resolve_rank_mapping`), and more instances need the router LP to choose
a worker.

**DP2 a side.** A side's DP ranks are one instance's, behind its one frontend: atomesh
sees one worker a side, and MoRI-IO already refuses `dp_aware` routing
(`atom/mesh/src/config/validation.rs`). vLLM's producer `request_finished` states a
`remote_dp_rank` and `remote_dp_size` with `remote_dp_rank_override`, and its handshake
and notify ports; the decode rank frontend-D chose reads from the rank they name. For a
MoE model, `remote_dp_rank` names the prefill rank. For a dense model, the ports name it:
v0.35.0 starts each of its DP ranks as rank 0 of 1, so both of Qwen3-8B's prefill ranks
state 0 of 1, and the fork `jgong5/vllm` gives each rank its own ports
([#5614](https://github.com/jgong5/ATOM/issues/5614)). Compass's stand-in adds the
producer's own rank to the parameters and reads that one. atomesh's
`atom/mesh/src/core/placement/backend/vllm_moriio.rs` `validate_decode_kv` accepts a DP
size of one only; it is changed to accept a `remote_dp_rank` below `remote_dp_size`, with
the override set and `remote_dp_size_local` zero or the size (W39). SGLang's prefill side
balances by `follow_bootstrap_room` (its `auto` on a prefill side), rank
`bootstrap_room % dp_size`, and decode resolves the same rank from the same room. The
SGLang adapter's `DISPATCH_METHODS` gains `follow_bootstrap_room`, which reads only the
request's room, so its `check_dispatch` accepts a prefill side. atomesh's
`core/placement/backend/sglang.rs` `generate_room_id` draws from `rand::random`, which no
run seeds; under a run it draws from `determinism::rng()` (W37). Each adapter refuses a
side whose engine flag states a DP width other than the run file's.

**The setups.** Each is the engine's own P/D at its pinned image, under atomesh, whose
clock flags are the router's (`01` D7):

| Engine | Engine flags | atomesh | Router flow |
|---|---|---|---|
| vLLM | `--kv-transfer-config` `MoRIIOConnector`, READ, `kv_role` `kv_producer` or `kv_consumer` | `--backend vllm --vllm-kv-connector moriio-read` | `PdFlow::PullAfterPrefill`, `dispatch_relay_internal` |
| SGLang | `--disaggregation-mode prefill` or `decode`, the default transfer backend `mooncake` | `--backend sglang` | `PdFlow::Dual`, `execute_dual_dispatch_internal` |

vLLM's image ships MoRI and NIXL and no Mooncake, atomesh has no NIXL backend, and the
READ mode is the one flow whose dispatch ATOM's runs already simulate.
SGLang's `ServerArgs` defaults the backend to `mooncake`, and its ROCm Dockerfile builds
Mooncake by default and MoRI only on request. *Rejected:* MoRI-IO WRITE and vLLM's
Mooncake, whose push dispatch carries #5224 and #5408's push half; SGLang's own router,
which has no clock flags.

**No transfer engine runs under a run.** `MoRIIOConnectorWorker.register_kv_caches` and
`MooncakeKVManager.register_buffer_to_engine` register device memory with the RDMA
engine, and a run touches no device (principle 2). So Compass stands in for the transfer
engine and nothing else. Each engine's P/D scheduling (vLLM's `MoRIIOConnectorScheduler`,
SGLang's bootstrap, prealloc and inflight queues) runs as it is, and the command lines
are the real run's, so A7 compares the same deployment. The modules these
paths read are already in each adapter's `clock_modules.py`. The bootstrap and the
handshake are not priced: like the cold first forward, they are one-off costs before the
first transfer.

**vLLM's stand-in**, `compass/engines/vllm/kv.py`. Under a run the general plugin
rebinds the `MoRIIOConnector` entry of `KVConnectorFactory._registry` to it; WRITE mode
is refused as `vllm serve` dispatches, before the model loads. It subclasses `MoRIIOConnector`, keeps `MoRIIOConnectorScheduler` unchanged,
and replaces `MoRIIOConnectorWorker`. In READ mode the scheduler half opens no socket,
and its `request_finished` builds the `kv_transfer_params` that `validate_decode_kv`
checks, so they stay exact. The worker half does nothing: a worker holds no clock, so
`plugin._charge`, in the engine core, prices the reads. A READ is synchronous. The
request is `RUNNING` in the step that reads its KV, and the real worker's
`start_load_kv` waits for all of a step's reads before it runs the step. So
`execute_model` starts the reads of the step's connector metadata together, at the step's
dispatch or the last read's end, the later. The step starts at their last end or the end
of the step before, the later, and each read's `kv_read_done` leaves for the producer's
engine-P at that last end. At TP1 the worker runs in the engine core, which the reads then
hold. On prefill, a step's output names as sent the requests whose notice arrived by its
end, and the scheduler frees their blocks. The MVP's cancels reach decode (*Why the
abort is in scope*, below). A request aborted before decode allocated reaches the metadata with no
local blocks, which the real worker's `_read_blocks` answers with the release notice
alone; the stand-in sends `kv_read_done` as the step's reads start, with no read priced.
One aborted later has its read priced already, in the step it was `RUNNING` in.

*How the worker builds it.* vLLM's `get_kv_connector` returns `NO_OP_KV_CONNECTOR`
unless the transfer group exists, and the real `gpu_worker.Worker.initialize_from_config`
builds the group through `kv_transfer_state.ensure_kv_transfer_initialized`. Compass's
`compass/engines/vllm/runner.py` `Worker.initialize_from_config` allocates nothing.
It calls `ensure_kv_transfer_initialized(self.vllm_config,
kv_cache_config)`, which agrees the engine id over the TP group (on the gloo group the
Compass worker already initialises) and builds the stand-in through the factory registry;
without `--kv-transfer-config` it does nothing. Its `Worker.execute_model` calls no
connector hook, since the engine core prices the reads. *Rejected:*
`kv_connector_module_path`, vLLM's own external path, which would make the simulated command line differ from the real one; a connector written
from `KVConnectorBase_V1`, which rewrites the scheduler half and its parameters.

**SGLang's stand-in**, `compass/engines/sglang/kv.py`. Under a run `plugin.general`
registers a `HookRegistry` AROUND of `sglang.srt.disaggregation.utils.get_kv_class`,
the one place SGLang maps a backend to its classes. It returns Compass's Manager, Sender,
Receiver and bootstrap server for `mooncake`; a server started with another backend is
refused by name before it does any work. `_propagate_patch` rebinds the from-imports in
`prefill.py`, `decode.py` and `managers/disagg_service.py`.

*What stands in for bootstrap.* Prefill's `start_disagg_service` builds the backend's
bootstrap server from `get_kv_class`; Compass's takes the host and port and binds and
serves nothing. Decode's queues read the prefill side's layout from
`kv_manager.prefill_info_table`, which `CommonKVManager.try_ensure_parallel_info` fills
from that server's `/route`. Compass's Manager holds the table, and its
`try_ensure_parallel_info` fills the entry from the run file with no request: the prefill
side's DP width (`prefill_data_parallel_size`), the TP width both sides share, CP and PP
of one, decode's own `KVArgs` page size and KV dtype (both sides run the same model and
flags), and `follow_bootstrap_room` true, prefill's `auto`. `_resolve_prefill_dp_rank`
then takes `bootstrap_room % dp_size` with no query. The Manager's
`register_buffer_to_engine`, `deregister_buffer_to_engine` and `set_kv_buffer_tensors` do
nothing. Its `submit_prefill_recompute` is refused by name. SGLang calls it only for a
decode request that rebootstraps, so that prefill recomputes its prefix
(`disaggregation/decode.py` `DecodePreallocQueue._submit_prefill_recompute`). A request
rebootstraps in two cases. One is a memory retraction on a pool that keeps no host copy
(`mem_cache/common.py` `retraction_needs_rebootstrap`: a HiSparse allocator or a
DeepSeek-V4 pool). The other is a `/pause_generation` in `retract` mode, which holds the
retracted requests until `/continue_generation` (`Scheduler._retract_batches`,
`hold_rebootstrap`). The MVP takes neither path. Qwen3-8B without `--enable-hisparse`
backs a retracted request up to the host and restores it, and the MVP's traffic sends no
`/pause_generation`.

The Manager subclasses `BaseKVManager`, as `fake/conn.py`'s does, and takes each base
default Mooncake's Manager does not override. `supports_host_destination` stays false,
as Mooncake's does, so a decode host-receive threshold below one fails as it does on
Mooncake. `should_verify_kv_checksum` stays true, as Mooncake's does. The checksum
digests device KV, which a run never holds, so the adapter refuses
`--disaggregation-enable-kv-checksum` by name. The deferred decode KV release is
Mooncake's too: the Manager sets `supports_deferred_decode_kv_release`, as
`MooncakeKVManager` does, and enables `enable_deferred_decode_kv_release` when
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE` is on, its default, as
`CommonKVManager` does.

*Why the abort is in scope.* The MVP can abort a transfer in flight. At a phase's grace
deadline the harness cancels each request still in flight (`compass_harness/compass_harness/strategy.py`
`ClockPhaseRunner`, `traffic_lp.py` `cancel`), and the MVP's aiperf runs
`--benchmark-duration` with the default grace. The router LP forwards the cancel to each
leg that holds the request (`atom/mesh/src/compass_router.rs` `forward_cancel`), and
L0 hands the frontend `http.disconnect` (`compass/core/loop.py`), on which SGLang's
`TokenizerManager` calls `abort_request`. On
decode, `DecodeTransferQueue._abort_receiving` calls the Receiver's `abort`, the failed
poll holds the request's pages (`_defer_release`), and `resolve_deferred_releases` frees
them once every prefill rank has acked, or at
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT`. That path is SGLang's own
and runs as it is. The stand-in carries the two messages Mooncake's transfer engine
adds:

- the Receiver's `abort` records the failure and sends the ABORT on `kv_write_req`, the
  channel its metadata took. As `CommonKVReceiver._send_abort_notification` does, it
  arms the ack tracker only once its metadata has gone out. Its `bootstrap_infos` holds
  one entry per prefill rank it reads from, one at equal TP, which
  `_required_abort_acks` counts;
- the prefill Manager marks the room failed, so a write not yet started never starts.
  It sends `ABORT_ACK` on `kv_write_done` when the room's priced write ends, or at once
  with none in flight, as `MooncakeKVManager._handle_deferred_abort_notification` and
  `CommonKVManager._maybe_ack_drained_abort` do. The Sender's own `abort`, from prefill's leg of the
  cancel, marks the room failed the same way (`CommonKVSender.abort`);
- the Manager takes `CommonKVManager`'s tracker methods as they are:
  `register_deferred_abort_room`, `note_abort_ack`, `is_abort_release_safe` and
  `clear_deferred_abort_state`.

*Rejected:* leaving the release off, which runs a decode path Mooncake does not take
(principle 1): it frees an aborted request's pages at its next poll, where Mooncake
holds them until the write drains.

The Manager, Sender and Receiver follow `disaggregation/fake/conn.py`'s shape with
Mooncake's order:

- the decode Receiver's `send_metadata` sends its pages and its `aux_index` as `kv_write_req`;
- the prefill Sender polls `WaitingForInput` until they arrive; its last `send` starts
  the priced write, and it polls `Success` at the end;
- `kv_write_done` carries prefill's metadata row (the first token and its logprobs),
  which the Receiver writes into decode's `MetadataBuffers` at `aux_index` before it
  polls `Success`.

*Rejected:* `--disaggregation-transfer-backend fake`, which changes the command line,
ends every transfer at once and carries no metadata.

**Topology.** A P/D run file states `router_s` and each side's DP width under ATOM's keys
(`prefill_data_parallel_size`, `decode_data_parallel_size`), as ATOM's does, and each
process takes its side from its engine's own flag (`kv_role`, `--disaggregation-mode`).
Every adapter reader of the run file's `data_parallel_size` reads its side's width
instead: vLLM's `runner.py` `Worker.member`, which names the readings member a rank sizes
its KV cache from, and its `plugin.py` and `topology.py`; SGLang's `plugin.py` and
`topology.py`. Each side's
rows are the adapter's single-instance rows with its LP names suffixed `-P` or `-D`
(`frontend-P`, `engine-P`; `scheduler-D`), so the router's LP names are ATOM's.
`prefill_decode_table`'s engine-neutral half moves to L0, `compass/core/clock/pd.py`:

- the router paths, relay or dual;
- the router LP's hops under `router_in_s`;
- `ROUTER_REACTIONS`;
- one KV channel a rank pair, at equal or unequal DP widths;
- the side width keys, `DP_WIDTHS`.

ATOM's `prefill_decode_table` calls it and builds the same table; its own options stay
in it, and every existing test that builds ATOM's P/D table passes unmodified. Each
adapter's `channel_table` lifts its refusal of `router_s` for this case and keeps it for
PP.

| Engine | Router paths | KV channels, at `kv_write_req_s` |
|---|---|---|
| vLLM | `http` traffic to frontend-P, `relay` frontend-P to frontend-D, `stream` frontend-D to traffic, `answer` frontend-P to traffic | `kv_read_done` engine-D to engine-P |
| SGLang | `http` traffic to frontend-P and frontend-D at once, `stream` and `answer` as vLLM's, ATOM's `chunked` shape | `kv_write_req` scheduler-D to scheduler-P, `kv_write_done` back |

*Rejected:* each adapter copying ATOM's router rows; all of `prefill_decode_table` in L0,
whose decode lead, early hand-off, serve, PP and stream bypass are ATOM's.

**Pricing.** The link model of `compass/engines/atom/kv/transfer.py` moves to L1 as
`compass/cost/kv_transfer.py`: `Scope`, `SERVE_FIELDS`, `ServeModel`, `TransferModel` and
`Link`, which read only the machine spec. ATOM's serve, call-law and NIC code stays in
`transfer.py` (`DeviceQueue`, `StageServe`, `SerialServe`, `CallLaw`, `NicPS`, the store
NIC laws, `SharedNic`, `ChunkedSend`) and imports the L1 part: the split goes by top-level
definition, as D138's does, and these carry ATOM's fitted laws. Each stand-in prices a transfer with
`TransferModel.from_spec` over the machine's `kv_link`, latency plus bytes over
bandwidth, on one `Link` a rank pair. At TP2 each TP rank's shard has its own link,
and the transfer ends when the last does. The bytes come from the pool the engine planned:
vLLM's `kv_cache_config` page bytes a block over its layers, SGLang's
`KVArgs.kv_item_lens` a page. A link stating ATOM's fitted serve fields
(`SERVE_FIELDS`) or `nic_bandwidth_bytes_per_s`, or a run setting
`COMPASS_KV_CALL_LAW`, is refused by name: they were fitted on ATOM's Mooncake (#3720),
and #5191 re-keys no ATOM law for another engine. A vLLM read starts at the decode step
that loads it, and a SGLang write starts when prefill's last chunk is ready and decode's
pages have arrived. *Rejected:* moving all of `transfer.py`, which puts ATOM's fitted
laws in L1 with no other engine to read them; moving only `TransferModel` and `Link`,
which leaves `TransferModel.from_spec`'s `ServeModel` behind.

**The router issues.** vLLM's READ flow needs neither: `dispatch_relay_internal` already
registers its guards with `crate::compass_router::cancellable` and carries #5178's
decode refusal; DP2 a side needs W39's `validate_decode_kv`. SGLang's dual flow needs
#5408's Dual half, which the planner files as an M4 task under #4814 (W37): guards that
`cancellable` registers, its refusals pinned where they are read, the flow simulated, and
the run's room ids. #5408 stays in the backlog with its push half and #5224. `mvp.sh pd`
calls `scripts/compass/_lib.sh` `compass_sim_router_refusal` as `deploy.sh` and
`pd_sim.sh` do and appends `COMPASS_SIM_ROUTER_BOUNDS`; the backend the refusal accepts
becomes its argument, `atom` from those two scripts and the engine's backend from
`mvp.sh`. For `vllm` it also requires `--vllm-kv-connector moriio-read` and refuses
any other connector by name, the default `mooncake` included: `atom/mesh/src/routers/http_pd_router.rs`
routes `mooncake` and `moriio-write` through vLLM's push flows, which Compass does not
simulate.

**The adapters.** `ADAPTER.kv_connector` (D133) is `compass.engines.vllm.kv` and
`compass.engines.sglang.kv`. A simulated run needs no fork edit: the registry entry,
`get_kv_class` and the worker are all reached from `compass`.

**The cells.** Qwen3-8B, 1P1D, one MI308X node, the sides on separate GPUs, `kv_link`
`intra_node` as `scripts/compass/parity_pd.sh` composes ATOM's, the MVP's aiperf
workload. The sides are TP1, TP2 or DP2 x TP1, the same on both, plus TP1 prefill with
DP2 x TP1 decode, which pairs unequal DP widths. `mvp.sh <engine> pd` prints A5's line
for each. `mvp_compare.sh <engine> pd` runs the same deployments for real under atomesh,
MoRI-IO READ or Mooncake, and prints A7's side by side. Whether both transfer engines
serve on that node is settled by the first real run, and a failure is escalated, as
D134's Qwen3-8B fact is.

---

## Simpler alternative

**Keep `atom.compass`, add vLLM and SGLang adapters beside ATOM's, and move nothing.**
It is far less churn: no move, no alias, no contracts. It fails A1 and A2: the core
cannot be installed or imported without ATOM, because `import atom` loads
`atom.plugin.sglang` (#4810), and nothing machine-checks a layer. It also fails #4810's
Decision record, which rules the top-level package.

**Move flat, without layers.** One `git mv` and a prefix alias. It fails A1 until a
second rename of most files, the double conflict D124 avoids.

**The engines' steps by ATOM's columns, refitted (D134).** No `slot(k)`, so K1 goes, and K2 gets
smaller. It meets the bar on the real serves the chosen laws do, all of even contexts, and
misses the recorded steps of uneven ones by 13.7% at p90 on SGLang's decodes and 97.6% on vLLM's slowest
prompts. A ratio on the roofline's price is shorter still, and the owner's rule bars a factor
with no shown cause.

**Leave the 44 tool modules whole in the ATOM adapter.** No W28 to W30. It fails the
[Ruling on #4816](https://github.com/jgong5/ATOM/pull/4816#issuecomment-7703218751), which
has each split.

**P/D with `kv_connector_module_path` and `--disaggregation-transfer-backend fake`
(D182).** Each engine's own switch loads a stand-in with no hook. It fails A7's
like-for-like comparison, since the simulated command line differs from the real one, and
SGLang's `fake` ends every transfer at once and carries no metadata.

## Low confidence

- **D134: vLLM's held steps.** Five steps queued behind a prefill ran back to back in
  #5874's trace. They had one row each, at TP1 and under the profiler. A hold by a kernel of
  the recorder's own, a mixed or many-row step, and TP2's all-reduce are not tried. V1's
  opening check settles the first and can stop the task.
- **D134: SGLang's held steps.** #6149 and #6164 held prompt steps and graph replays. A mixed
  batch and a prompt behind a cached prefix are not tried, and S3 opens with them.
- **D134: `slot(k)` off the recorded steps.** #6588's serves of uneven contexts meet the bar, but
  vLLM's decodes with a longest context past 32,000 tokens read 14 to 29% low. A load of longer
  such batches could miss. Every law is one model's, on one card model with PTL disabled.
- **D132: `build_arch` for ATOM on H100.** A8 checks `roofline_nogpu.sh --device h100`,
  and A4 defines that script as ATOM's. Pricing ATOM's module list on a device ATOM does
  not run on reads A8 as a test of the device schema, which is what A8's text checks.

## Dependencies

No open spike or sync issue. #4810's open facts: the ROCm images exist (D134, read
2026-12-14); Qwen3-8B on both engines is settled by the first real run, inside
`mvp_compare.sh`'s task.

D134, SGLang's laws: two spikes, both closed. #6142 (PR #6149 at
41ea8d3693337ce15198803c0695ec09042222f8) found where to hold a prompt step and that its
products, not its attention, hold the time the roofline lacks. #6143 (PR #6164 at
43809e7fe5e4c53364f371cd7a084c975a4a0397) found the decode attention's queue and one vector
for the graph sizes. S1 waits on #6099, and on #6190, which may change the code it moves.
#6144, #6228 and #6626 block no task; the section states what each leaves a run
off by.

D134, both engines' step laws: spike #6481 (PR #6493 at
d5486b9ebb07828c2bb53f8b04486141cc2acff5), closed, gave the columns, the rules and the errors.
#6492, which blocked S5's TTFT bar, is closed.

D182: SGLang's P/D task waits on W37, #5408's Dual half, which the planner files as an
M4 task under #4814; #5408 stays in the backlog with its push half and #5224. P/D past
D182's scope is [#5541](https://github.com/jgong5/ATOM/issues/5541) (backlog). MoRI-IO
and Mooncake serving on the MI308X node is settled by W38's first real run.

---

## Summary

**Deliverable.** A top-level `compass/` package in five layers, its own distribution,
machine-checked by the import-linter contracts D125 lists; ATOM running on it through
an adapter, with stage 1 running without a GPU; vLLM and SGLang MVP adapters on the same
interface, with prefill-decode, one instance a side in any of the MVP's layouts (D182); a vendor-neutral device schema with
H100; the RFC.

**Scope.** #4814's Scope: the move of all of `atom/compass`, the registry, feature
providers and observers, ATOM's clock migration, the two MVP adapters with their scans
and hook maps, the device schema and H100, the RFC, and the split of the tool modules that
run ATOM into ATOM and engine-neutral parts (#4832, D138), with #4810's five cycles
removed (D136), and P/D on the vLLM and SGLang adapters, one instance a side, TP1, TP2
or DP2 x TP1 (D182).

**Non-goals.** #4814's Non-goals; and in this design: moving the design documents;
splitting `kv/` into stage 2's layers; renaming the `ATOM_COMPASS_*` variables; the
import cycle inside the ATOM adapter ([#4834](https://github.com/jgong5/ATOM/issues/4834),
backlog, D136); P/D past D182's scope ([#5541](https://github.com/jgong5/ATOM/issues/5541), backlog).

**Acceptance.** A1 to A9 of #4814, each delivered by the task the table names. A1's
`lint-imports` lists A1's contracts and the others D125 adds, every one kept, so the
briefs of W2, W20, W22, W27 and W31 name every contract D125 lists; #4832's exit criteria
name A1's. D182's cell holds A5 and A7 too: `mvp.sh <engine> pd` prints A5's line and
`mvp_compare.sh <engine> pd` A7's, for both engines.

### Work breakdown

Estimates are `line_count.py` code lines; moved lines weigh a quarter; a script's
generated output counts as generated data (#1196, #4810's second Ruling).

| # | Task | Layer | File set | Code / test | Items | Depends on |
|---|---|---|---|---|---|---|
| W1 | Move-only PR and the alias | all | `scripts/compass/move_compass.py`, `compass/**` (moved), `atom/compass/__init__.py`, `pyproject.toml`, the rewritten paths, `tests/compass/test_compass_alias.py` | 350 / 80 | A3 | this design |
| W2 | Layer contracts with their ignore lists, and the task gate's rule | all | `pyproject.toml` `[tool.importlinter]` (`compass-layers`, `compass-no-atom`, `compass-pricing-independent`, `compass-engines-independent`), `scripts/compass/layer_ignores.py`, `scripts/compass/cpu_gate_aiperf_deps.txt`, `scripts/compass/gate_targeted.sh`, `tests/compass/test_layers.py`, `tests/compass/test_gate_targeted_layers.py` | 150 / 80 | A1 | W1 |
| W3 | L0 runtime and lifecycle observers | L0 | `compass/core/runtime.py` (from `atom/utils/clock.py`), `atom/utils/clock.py` (alias), `compass/core/carriers.py`, `compass/core/clock_transport/service.py`, `compass/engines/atom/run/{__init__,metrics}.py`, `tests/compass/core/test_observers.py` | 500 / 120 | A2 | W2 |
| W4 | Run file and topology from the adapter | L0, L3 | `compass/core/runfile.py`, `compass/core/clock/channels.py`, `compass/engines/atom/topology.py`, `compass/engines/atom/run/__init__.py` (`channel_table`, `_members`), `compass/engines/__init__.py` (`topology`), `compass_harness/**`, `tests/compass/core/test_topology.py` | 300 / 80 | A2 | W2 |
| W5 | L0 event loop | L0, L3 | `compass/core/loop.py` (from `atom/utils/compass_loop.py`), `compass/engines/atom/loop.py`, `atom/utils/compass_loop.py` (alias), `tests/compass/core/test_loop_split.py` | 1000 / 60 | A2 | W3 |
| W6 | Clock hook installer and shims | L0 | `compass/core/{hooks,time_shim,zmq_shim}.py`, `atom/utils/{time_shim,zmq_shim}.py` (aliases), `tests/compass/core/test_hooks.py` | 350 / 200 | A5 | W3 |
| W7 | Clock scan tool | L4 | `compass/tools/clock_scan.py` (from `tests/compass/clock_source.py`), `tests/compass/clock_source.py`, `tests/compass/test_clock_scan.py` | 350 / 120 | A5 | W6 |
| W8 | ATOM on the hook mechanism | L3 | the ATOM files importing `time_shim`/`zmq_shim` or calling `clock.now`, `compass/engines/atom/{clock_modules.py,HOOKS.md}`, `tests/compass/test_atom_clock_modules.py` | 450 / 100 | A3 | W7 |
| W9 | L1 work, `Module` and the fallback | L1, L2 | `compass/cost/{work,fallback}.py`, `compass/pricing/roofline/step_roofline.py`, `compass/pricing/op/{op_graph,op_work}.py`, `compass/pricing/op/capture/__init__.py`, `compass/pricing/step/accuracy.py` | 250 / 40 | A1 | W2 |
| W10 | Backend registry, `Deployment`, readings without a store | L1, L2, L3, L4 | `compass/cost/{registry,deployment}.py`, `compass/pricing/__init__.py`, `compass/pricing/step/step_grid_load.py` (from `run/step_grid.py`), `compass/pricing/op/op_graph.py` (the builder from `run.op_graph`), `compass/engines/atom/run/{__init__,memory,step_grid}.py`, `compass/engines/atom/drive/{run,lacking}.py`, `compass/engines/atom/validate/bound.py`, `compass/tools/validate/__main__.py`, `compass/pricing/step/calib/{columns,engine}.py`, `compass/tools/parity/recurrence.py`, `compass/pricing/step/accuracy.py`, `compass/pricing/step/fit/{publish,samples}.py`, `compass/pricing/op/capture/__init__.py`, `tests/compass/test_registry.py` | 750 / 150 | A4 | W9 |
| W11 | Step feature providers | L1, L2, L3 | `compass/cost/features.py`, `compass/engines/atom/features.py` (from `launch_features.py`, `mono.py`, `parity/mono.py`'s `Recording`, `validate/bound.py`'s `_split`), `compass/engines/atom/parity/{__init__,mono}.py`, `compass/engines/atom/validate/bound.py`, `compass/pricing/step/{step_linear,step_labels,step_linear_fit}.py`, `compass/pricing/step/fit/{host,host_blocks,samples}.py`, `compass/pricing/op/capture/__init__.py`, `compass/engines/atom/runner/projection.py`, `tests/compass/test_feature_providers.py` | 700 / 120 | A1 | W10 |
| W12 | `BatchView`'s neutral fields | L1 | `scripts/compass/rename_batchview.py`, `compass/cost/shape.py`, the renamed uses | 250 / 0 | A1 | W11 |
| W13 | Vendor-neutral device schema | L1, L3 | `compass/cost/spec/{fields,layers,machine}.py`, `compass/cost/artifacts/keys.py`, `compass/cost/devices/*.json`, `compass/engines/atom/capture/driverless.py`, `compass/tools/validate/project.py`, `compass/engines/atom/run/__init__.py` (`with_aiter`), `compass/engines/atom/runner/{pp_send,overrides}.py`, `compass/tools/parity/recurrence.py`, `tests/compass/test_spec_vendor.py` | 500 / 150 | A8 | W2 |
| W14 | Engine adapter interface and ATOM's adapter | L3 | `compass/engines/__init__.py` (`EngineAdapter`, `adapter`), `compass/engines/atom/__init__.py`, `compass/engines/atom/runner/overrides.py` (`build_arch`), `tests/compass/test_engine_adapter.py` | 300 / 100 | A4, A8 | W4, W6, W11, W13 |
| W15 | The record format in L1; step and op independent | L1, L2, L3, L4 | `compass/cost/{records,flydsl_signature}.py`, `compass/cost/artifacts/` (the shared publishing), `compass/pricing/step/fit/{host,host_blocks,samples,publish,steps}.py`, `compass/pricing/step/calib/check.py`, `compass/pricing/step/step_labels.py`, `compass/pricing/op/fit/ops.py`, `compass/pricing/op/capture/__init__.py`, the writers and readers in `compass/engines/atom/{parity,run,drive}/` and `compass/tools/validate/runs.py`, `tests/compass/test_records.py` | 500 / 80 | A1 | W11 |
| W16 | L2 free of ATOM's drivers; the CLI's two edges | L1, L2, L3, L4 | `compass/pricing/op/exchange.py` (from `bench/ops.py`), `compass/pricing/op/fit/ops.py`, `compass/pricing/op/capture/{__init__,peers}.py`, `compass/pricing/step/fit/{steps,launch_pool}.py`, `compass/pricing/step/calib/deploy.py`, `compass/engines/atom/bench/{ops,measure}.py`, `compass/engines/atom/drive/{record,runfile}.py`, `compass/engines/atom/validate/bound.py`, `compass/cost/refusal.py`, `compass/tools/cli.py`, `tests/compass/test_refusal.py` | 450 / 60 | A1 | W14, W15 |
| W17 | The compass distribution | all | `compass/pyproject.toml`, `compass_harness/pyproject.toml`, `scripts/compass/acceptance/standalone.sh` | 150 / 0 | A2 | W5, W8, W12, W16 |
| W18 | Stage 1 with no GPU, and H100 | L1, L4 | `scripts/compass/acceptance/roofline_nogpu.sh`, its run templates and readings file (one `measure memory` on MI308X), `compass/cost/devices/h100.json` | 250 / 0 | A4, A8 | W14, W17 |
| W19 | MVP containers | L4 | `scripts/compass/acceptance/mvp_env.sh` | 150 / 0 | A5 | W17 |
| W20 | vLLM adapter: plugins, device, topology, hooks | L3 | `compass/engines/vllm/{__init__,plugin,topology,clock_modules}.py`, `HOOKS.md`, `compass/pyproject.toml` entry points, `pyproject.toml` (`compass.engines.vllm` in `compass-no-atom`), `tests/compass/engines/test_vllm_topology.py` | 600 / 120 | A5, A6 | W18, W19 |
| W21 | vLLM adapter: runner, projection, walker | L3 | `compass/engines/vllm/{runner,project,walk}.py`, `tests/compass/engines/test_vllm_walk.py` | 700 / 150 | A5 | W20 |
| W22 | SGLang adapter: plugins, device, topology, hooks | L3 | `compass/engines/sglang/{__init__,plugin,topology,clock_modules}.py`, `HOOKS.md`, `compass/pyproject.toml` entry points, `pyproject.toml` (`compass.engines.sglang` in `compass-no-atom`), `tests/compass/engines/test_sglang_topology.py` | 600 / 120 | A5, A6 | W18, W19 |
| W23 | SGLang adapter: runner, projection, walker | L3 | `compass/engines/sglang/{runner,project,walk}.py`, `tests/compass/engines/test_sglang_walk.py` | 700 / 150 | A5 | W22 |
| W24 | The MVP check | L4 | `scripts/compass/acceptance/mvp.sh` | 250 / 0 | A5, A6 | W7, W21, W23, W32 |
| W25 | Simulated against real on MI308X | L4 | `scripts/compass/acceptance/mvp_compare.sh` | 250 / 0 | A7 | W24 |
| W26 | The RFC | — | `compass/RFC.md` | prose 500 / 0 | A9 | W25 |
| W28 | Split drive's tool modules (#4832) | L1, L2, L3, L4 | `scripts/compass/split_census.py` with its line in `scripts/compass/README.md`, `compass/cost/{node,records}.py`, `compass/pricing/step/accuracy.py` (`GATE`), `compass/tools/drive/{bundle,clock_pair,gpu,jit_cache,serve}.py`, `compass/engines/atom/drive/{aiter_jit,bundle,clock_pair,gpu,identity,jit_cache,reuse,serve}.py`, the modules reading what moves, the alias table, the tests and scripts naming what moves, `tests/compass/test_split_census.py` | 550 / 120 | A1 | W15, W16 |
| W29 | Split parity's tool modules (#4832) | L1, L3, L4 | `compass/cost/{node,records}.py`, `compass/tools/parity/{__init__,blocked,client_run}.py`, `blocked.cpp`, `compass/engines/atom/parity/{__init__,blocked,client_run,served}.py`, the modules reading what moves, the alias table, the tests and scripts naming what moves | 300 / 40 | A1 | W28 |
| W30 | Split bench, report and advice; ATOM's bench runner into the adapter (#4832) | L1, L2, L3, L4 | `compass/cost/{extrapolation,records}.py`, `compass/pricing/op/exchange.py`, `compass/tools/report/extrapolation.py`, `compass/engines/atom/advice/check.py`, `compass/engines/atom/bench/{measure,ops,runner}.py` (`runner` from `compass/tools/bench/`), `compass/engines/atom/report/{extrapolation,split}.py`, the modules reading what moves, the alias table, the tests and scripts naming what moves | 250 / 30 | A1 | W28 |
| W31 | The two cycles inside a layer, and their contracts | L1, L3, L4 | `compass/engines/atom/run/modules.py` (`_build`, `walked`), `compass/engines/atom/validate/bound.py`, `compass/engines/atom/drive/{run,lacking}.py`, `compass/tools/validate/{__main__,runs}.py`, `compass/cost/records.py` (`sides`, `CLIENT_RUN`, `EXPORT`), `compass/tools/report/curves.py` (from `validate/curves.py`), `compass/tools/report/{html,ops,prometheus,kv_receive}.py`, `compass/tools/advice/{results,dashboard}.py`, `pyproject.toml` (`compass-tools-acyclic`, `compass-drive-not-validate`), the alias table, the tests and scripts naming what moves | 200 / 0 | A1 | W11, W15 |
| W32 | The recording authority in L0, and the MVP's authority process | L0, L3, L4 | `compass/core/{step_table,recording,runfile}.py` (from `engines/atom/detect/determinism.py`, `run/__init__.py`'s `_RecordingAuthority` and `PER_RUN`), `compass/core/clock/channels.py` (`FRONTEND`, `TRAFFIC`), `compass/engines/atom/run/{__init__,__main__}.py`, `compass/engines/atom/detect/scenario.py`, `compass/tools/authority.py`, the alias table, the tests and scripts naming what moves, `tests/compass/core/test_recording.py` | 300 / 120 | A5 | W4 |
| W33 | The L0 P/D builder (D182); every existing test that builds ATOM's P/D table (`git grep -l prefill_decode_table tests`) passes unmodified | L0, L3 | `compass/core/clock/pd.py` (from `compass/engines/atom/topology.py` `prefill_decode_table`'s router paths, router hops, `ROUTER_REACTIONS`, rank pairs and `DP_WIDTHS`), `compass/engines/atom/topology.py`, `tests/compass/core/test_pd_table.py` | 200 / 100 | A3, A5 | W4 |
| W34 | The KV link model in L1 (D182) | L1, L3 | `compass/cost/kv_transfer.py` (`Scope`, `SERVE_FIELDS`, `ServeModel`, `TransferModel`, `Link` from `compass/engines/atom/kv/transfer.py`), `compass/engines/atom/kv/transfer.py`, the readers of what moves, the alias table, the tests and scripts naming what moves | 200 / 20 | A1, A3 | W2 |
| W35 | vLLM P/D: the MoRI-IO READ stand-in, its reads priced by the engine core (`plugin.py` `_charge`; `kv_read_done` alone for a request aborted before allocation), the transfer group in the worker (`runner.py` `Worker.initialize_from_config`), the sides' topology at TP1, TP2 and DP2 x TP1, each side's DP width where `data_parallel_size` is read today (`runner.py` `Worker.member`, `plugin.py`, `topology.py`) | L3 | `compass/engines/vllm/{__init__,kv,plugin,runner,topology}.py`, `HOOKS.md`, `tests/compass/engines/test_vllm_pd.py` | 630 / 240 | A5 | W21, W33, W34 |
| W36 | SGLang P/D: the `get_kv_class` stand-in with its bootstrap server and `prefill_info_table` from the run file, `follow_bootstrap_room` in `DISPATCH_METHODS`, the Manager's `BaseKVManager` defaults set against Mooncake's and `--disaggregation-enable-kv-checksum` refused, Mooncake's deferred decode KV release kept (the ABORT on `kv_write_req`, `ABORT_ACK` on `kv_write_done` when the priced write drains, `CommonKVManager`'s ack tracker), the sides' topology at TP1, TP2 and DP2 x TP1, each side's DP width where `data_parallel_size` is read today (`plugin.py`, `topology.py`) | L3 | `compass/engines/sglang/{__init__,kv,plugin,topology}.py`, `HOOKS.md`, `tests/compass/engines/test_sglang_pd.py` | 720 / 270 | A5 | W23, W33, W34, W37 |
| W37 | atomesh's Dual flow on the router LP (#5408's Dual half, an M4 task under #4814), its room ids from the run's RNG | atomesh | `atom/mesh/src/routers/http_pd_router.rs` (`execute_dual_dispatch_internal`), `atom/mesh/src/compass_router.rs`, `atom/mesh/src/core/placement/backend/sglang.rs` (`generate_room_id`), their Rust tests | 270 / 170 | A5 | none |
| W38 | The P/D cells | L4 | `scripts/compass/acceptance/{mvp,mvp_compare}.sh` (`pd`), their run templates, `scripts/compass/_lib.sh` (`compass_sim_router_refusal`'s backend argument, and `--vllm-kv-connector moriio-read` required for `vllm`), `scripts/compass/{deploy,pd_sim}.sh` | 250 / 0 | A5, A7 | W24, W25, W35, W36, W39 |
| W39 | atomesh's MoRI-IO READ check past DP1 a side | atomesh | `atom/mesh/src/core/placement/backend/vllm_moriio.rs` (`validate_decode_kv`, `prepare_pair`'s doc), its Rust tests | 60 / 60 | A5 | none |
| W27 | Contracts without ignore lists; the gate and the standalone check at the tip | all | `pyproject.toml` `[tool.importlinter]` | 20 / 0 | A1, A2, A3 | W1 to W26, W28 to W39 |

W1 is held after approval and lands at the owner's time; every other task waits for it.
W20 and W22, W21 and W23, and W29 and W30 run in parallel. W18's one reading and W25's
runs take an MI308X node; every other task runs on the CPU gate container. Each task from
W3 on deletes the ignore lines of the D125 rows it owns. W28 to W39 come after W27 in
number only: W27 is the last task. W35, W36 and W39 run in parallel, and W38's real runs
take an MI308X node.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D124 | Compass becomes the top-level package `compass/` in five layers and its own distribution (`compass/pyproject.toml`, package dir `.`), ATOM's `pyproject.toml` also packaging it; one held move-only PR moves every file of `atom/compass` but `design/` to its layered path by a script-derived table, a tool module going to the ATOM adapter when it imports `atom` or an adapter module imports it, then split (D138); it rewrites the moved package's imports and the repository paths naming moved files (Ruling on #4816, Q1), and left `atom.compass` a `sys.modules` alias whose finder returned the moved module objects. Revised: the alias served the migration and is deleted with its table; no old name resolves. | 2026-12-14 (#4815); revised 2026-12-21 ([#5219](https://github.com/jgong5/ATOM/issues/5219)) |
| D125 | Layers L0 core, L1 cost, L2 pricing, L3 engines, L4 tools; `artifacts` in L1 (Ruling on #4816, Q2); contracts `compass-layers`, `compass-no-atom` (direct imports), `compass-pricing-independent`, `compass-engines-independent` (Ruling on #4816), `compass-tools-acyclic` and `compass-drive-not-validate` in `pyproject.toml`, run by a test the task gate selects for any change under `compass/`, landed after the move with shrinking ignore lists, each class of their lines owned by a task. | 2026-12-14 (#4815) |
| D126 | L0 takes the LP runtime, the engine-neutral event loop, the shims and run-file reading; `LPRuntime.observe` gives three lifecycle events, and ATOM's metrics sampler is one observer; the recording authority and its step table move to L0, ATOM keeping its summaries in a subclass, and an MVP run's authority is the process `python -m compass.tools.authority`. | 2026-12-14 (#4815) |
| D127 | Each LP's channel table and its members come from its engine's adapter, chosen by the run file's `engine`; `compass_harness` depends only on `compass`. | 2026-12-14 (#4815) |
| D128 | Clock hooks are installed at run time from each adapter's declared module list, revising `01` D1's change 2, D9's item 2 and D1's detector (3); `compass.tools.clock_scan` reports reads outside it; ATOM's plain clock reads move to the list, its semantic hooks stay and are listed; native clock reads get source changes. Revised: the shim takes the nanosecond and `clock_gettime` reads of the wall and monotonic clocks too, the CPU clocks staying real. Revised: a `datetime` shim takes `datetime.datetime`'s current-time reads in a listed module. Revised: the shim's calendar reads (`ctime`, `localtime`, `gmtime`, `asctime`, `strftime`) take the LP clock when given no time, and the scan reports such a read elsewhere and every `datetime.date.today`. | 2026-12-14 (#4815); revised 2026-12-20 (#5171, [Ruling](https://github.com/jgong5/sglang/pull/1#issuecomment-7886839059)); revised 2026-12-23 (#5222); revised 2026-12-25 (#5409) |
| D129 | A dict registry and one `build_backend(run, deployment)` in L1, called at every construction site, with `Deployment` the engine facts a builder reads; `Module`, the shared roofline helpers and `StepFallbackBackend` move to L1; a run file may carry its readings in place of a store. | 2026-12-14 (#4815) |
| D130 | Step feature providers: an L1 interface keyed by engine and architecture with `LaunchFeatures`' four methods, ATOM's implementations and its two-batch-overlap split in its adapter, `BatchView.mono` removed. Revised: the interface adds `floored`, a trace run's drafter busy time less the profiler's floor, which ATOM's provider answers from `parity/busy.py` and the default refuses. | 2026-12-14 (#4815); revised 2026-12-20 ([#4855](https://github.com/jgong5/ATOM/issues/4855), [Ruling](https://github.com/jgong5/ATOM/pull/5139#issuecomment-7879553887)) |
| D131 | `BatchView` fields renamed to engine-neutral names by a checked-in script. | 2026-12-14 (#4815) |
| D132 | The device schema names its vendor, pins software as a map, declares PP carriers by name and holds the arch tables, each reader changed with it; the roofline keeps its derates, bandwidth curve and kernel floor; H100 from its datasheet; a non-AMD device under ATOM states `build_arch`; `measure device` and `measure memory` are optional stage-1 probes. | 2026-12-14 (#4815) |
| D133 | `EngineAdapter`, a frozen dataclass of the parts #4810 lists but the runner, with the contract each part keeps; the runner stays each engine's own entry point under the same contract (Ruling on #5114). Revised: a socket several LPs share, a ROUTER, a PULL or an XPUB with its XSUBs, is L0's job, not a seam error. Revised: the walk may list a model's own attention or decoder layer, by its full class name, where its `forward` changes what its layers launch and the layers do not show it, and matches no other model class. Revised: that limit is the vLLM and SGLang walk's; ATOM's own walk may match any class of ATOM's models, by its full class name with a comment that says why, and `mono_plan.py` may look up a whole model by its bare class name. | 2026-12-14 (#4815); revised 2026-12-21 ([#5220](https://github.com/jgong5/ATOM/issues/5220), [Ruling](https://github.com/jgong5/ATOM/pull/5209#issuecomment-7896842342)) and 2026-12-29 ([#6382](https://github.com/jgong5/ATOM/issues/6382), [Ruling](https://github.com/jgong5/ATOM/issues/6382#issuecomment-8173240800); [#6619](https://github.com/jgong5/ATOM/issues/6619), [Ruling](https://github.com/jgong5/ATOM/issues/6619#issuecomment-8176453598)) |
| D134 | The MVP on vLLM v0.35.0 and SGLang v1.0.0 images pinned by digest, loaded through each engine's plugin entry points, DP2 declared over L0's constructs. Revised: DP2's shared sockets are L0's, not an adapter's escalation (D133). Revised: P/D joins M4, as D182 decides. Revised: vLLM's steps are priced by a step law and a host law measured on serves of vLLM, a mixed step by one vector, and by the step roofline until they land. Revised: SGLang's steps are priced by two laws of the same form, measured on serves of SGLang, and by the step roofline until they land. Revised: both engines' step laws take their columns from the batch and from the matrix products timed alone, `slot(k)` among them, and no kernel's placement. Revised: SGLang's prompt steps take plain sums, with no `k`. | 2026-12-14 (#4815); revised 2026-12-21 ([#5220](https://github.com/jgong5/ATOM/issues/5220), [Ruling](https://github.com/jgong5/ATOM/pull/5209#issuecomment-7896842342)); revised 2026-12-23 ([#5533](https://github.com/jgong5/ATOM/issues/5533), owner's ruling); revised 2026-12-25 ([#5465](https://github.com/jgong5/ATOM/issues/5465), [Ruling](https://github.com/jgong5/ATOM/issues/5465#issuecomment-8068236111)); revised 2026-12-27 ([#6130](https://github.com/jgong5/ATOM/issues/6130), [Ruling](https://github.com/jgong5/ATOM/issues/6046#issuecomment-8107301170)); revised 2026-12-29 ([#6482](https://github.com/jgong5/ATOM/issues/6482), [Ruling](https://github.com/jgong5/ATOM/issues/6481#issuecomment-8172835989)); revised 2026-12-30 ([#6833](https://github.com/jgong5/ATOM/issues/6833), [Ruling](https://github.com/jgong5/ATOM/issues/6203#issuecomment-8222336808)) |
| D135 | Four acceptance scripts under `scripts/compass/acceptance/`; a run's digest is its step table's, which L0's recording authority writes. | 2026-12-14 (#4815) |
| D136 | The five cycles and every upward edge out of L2 removed by moving each shared helper to the lowest layer holding its inputs: the record format to `cost/records.py`, ATOM reads passed down as arguments; drive/validate broken by ATOM's meta build moving to `run/modules.py`, validate/report by `validate/curves.py` moving to `report`, both kept by a contract; the cycle inside the ATOM adapter left to #4834. Revised: `parity.busy` stays in ATOM's adapter, reached through the feature provider (D130), and where the upward-edge table and D138's split rule disagree, the split rule decides. Revised: `bench.measure`'s `read_inputs` and `grid_plan` go to `pricing/step/fit/steps.py`, not `cost/records.py`: they read L2's step plan, so L2 is the lowest layer holding their inputs. | 2026-12-14 (#4815); revised 2026-12-20 ([#4855](https://github.com/jgong5/ATOM/issues/4855), [Ruling](https://github.com/jgong5/ATOM/pull/5139#issuecomment-7879553887)); revised 2026-12-20 ([#4857](https://github.com/jgong5/ATOM/issues/4857), [Ruling](https://github.com/jgong5/ATOM/pull/5169#issuecomment-7886098494)) |
| D137 | The RFC is `compass/RFC.md`, written after the MVP's results, its stage 1 shipping the two probes. | 2026-12-14 (#4815) |
| D138 | Each of the 44 tool modules the move sends to the ATOM adapter splits per definition: ATOM-bound by #4832's census rule, or read by ATOM's part and nothing else, readers counting the CLI's `importlib` dispatch, `__main__` blocks and the readers #4814's tasks add (cohesion), stays; the rest leaves for `cost/records.py`, `cost/node.py`, `cost/extrapolation.py` or a D136 destination when the ATOM part or L2 reads it, else for `compass/tools/`; `scripts/compass/split_census.py` computes it; cut into W28 to W30 by subpackage, `detect/determinism` going to L0 in W32 (Ruling on #4816). Revised: `parity/busy.py`'s `floored` stays in ATOM's part, read by ATOM's feature provider. Revised: `bench/measure`'s `grid_plan`, `read_inputs`, `_read` and `AGAINST` leave for `pricing/step/fit/steps.py`, not `records`, since they read L2's step plan (D136). Revised: a split module's old name went with the alias, and with it the rule and its exceptions for the part it resolved to. | 2026-12-14 (#4815); revised 2026-12-20 ([#4855](https://github.com/jgong5/ATOM/issues/4855), [Ruling](https://github.com/jgong5/ATOM/pull/5139#issuecomment-7879553887)); revised 2026-12-20 ([#4857](https://github.com/jgong5/ATOM/issues/4857), [Ruling](https://github.com/jgong5/ATOM/pull/5169#issuecomment-7886098494)); revised 2026-12-21 ([#4832](https://github.com/jgong5/ATOM/issues/4832), [Ruling](https://github.com/jgong5/ATOM/pull/5200#issuecomment-7896553869)); revised 2026-12-21 ([#4868](https://github.com/jgong5/ATOM/issues/4868), [Ruling](https://github.com/jgong5/ATOM/pull/5238#issuecomment-7902688897)); revised 2026-12-21 ([#4869](https://github.com/jgong5/ATOM/issues/4869)) |
| D182 | P/D on the vLLM and SGLang adapters, one instance a side, each side TP1, TP2 or DP2 x TP1 with equal TP: vLLM's `MoRIIOConnector` READ under atomesh `--backend vllm --vllm-kv-connector moriio-read`, its `validate_decode_kv` past DP1, SGLang's `mooncake` under atomesh `sglang` with run-seeded room ids, the command lines the real run's; Compass stands in for the transfer engine only, through vLLM's connector registry with `MoRIIOConnectorScheduler` kept and the transfer group built in the worker's `initialize_from_config`, and through a REPLACE of SGLang's `get_kv_class` whose bootstrap server serves nothing and whose Manager fills `prefill_info_table` from the run file, each engine's abort of a transfer in flight kept (vLLM's release notice alone, Mooncake's deferred decode KV release); `prefill_decode_table`'s router and rank-pair half in L0 `compass/core/clock/pd.py`, the link model in L1 `compass/cost/kv_transfer.py` with ATOM's fitted laws left in the adapter and refused; #5408's Dual half an M4 task, the rest #5541. | 2026-12-23 ([#5533](https://github.com/jgong5/ATOM/issues/5533), owner's ruling) |
