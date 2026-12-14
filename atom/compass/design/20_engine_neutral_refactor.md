# ATOM Compass — Design Topic 20: An Engine-Neutral Core, its Engine Adapters and the Upstream RFC

**Status:** drafted 2026-12-14 by an AI assistant for the design issue
[#4815](https://github.com/jgong5/ATOM/issues/4815), under the umbrella
[#4814](https://github.com/jgong5/ATOM/issues/4814), whose requirement document this
topic implements. The refactor plan in [#4810](https://github.com/jgong5/ATOM/issues/4810)
(its Decision record and its two Rulings,
[first](https://github.com/jgong5/ATOM/issues/4810#issuecomment-7693705509) and
[second](https://github.com/jgong5/ATOM/issues/4810#issuecomment-7693706160), both
2026-12-14) binds it: every decision here either builds one of #4810's or settles what
#4810 left open. Code is cited at `fork/feature/atomcompass_new` @ `68b7adb8f`.
Its code tasks are cut from *Summary*.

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
in the CPU gate container and compares the two runs' step tables (D135).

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
no-op unless the run file's environment variable is set.

```mermaid
flowchart TD
    A["mvp.sh vllm tp2"] --> B["vllm serve, run env set"]
    B --> C["general plugin: hooks.install(vLLM clock modules)"]
    B --> D["platform plugin: device declared from the run's device file"]
    B --> E["worker class: compass worker, model on meta"]
    C --> F["frontend LP and engine LP from topology(run)"]
    E --> G["scheduler output to BatchView, walker to Modules"]
    G --> H["build_backend: step roofline"]
    H --> I["each step charged on the engine LP"]
    F --> J["harness drives the workload on the virtual clock"]
    I --> K["two runs, digests compared"]
    J --> K
    K --> L["clock_scan over vLLM sources"]
    L --> M["MVP_RC=0 DIGESTS_EQUAL=1 UNHOOKED_TIME_READS=0"]
```

The TP2 workers sit behind the engine core's barrier and join its LP, as ATOM's do
(`01` D3); the step roofline prices the all-reduce from the device file.

### 3. The MVP: SGLang at DP2 x TP1 (A5)

SGLang's data-parallel controller and its two schedulers are declared in
`compass/engines/sglang/topology.py` over constructs L0 already has (D127, D134): no L0
change. Each scheduler's step is priced as scenario 2's; the scan runs over SGLang's
sources.

### 4. The core alone (A2)

`scripts/compass/acceptance/standalone.sh` makes a fresh virtualenv, installs torch (CPU
wheel), then `pip install ./compass`, imports every module under `compass.core`,
`compass.cost` and `compass.pricing`, and checks no `atom` module was loaded:
`STANDALONE_RC=0`.

### 5. A layer violation (A1)

A change makes `compass.cost.registry` import `compass.engines.atom`. `lint-imports`
reports `compass-layers` broken; `tests/compass/test_layers.py`, which runs it, fails in
the task gate and the CPU gate (D125). While the refactor runs, each contract carries an
`ignore_imports` list of the violations left; a task may delete lines from it, never add
one, and the last task deletes the lists.

### 6. An NVIDIA device (A8)

`roofline_nogpu.sh --device h100` writes the same run file with the device `h100` and
`build_arch: gfx942`: ATOM builds its meta model at an AMD arch, and the roofline prices
that model's work on H100's datasheet. The device file states no ROCm, aiter or RCCL
field; `software_pinned_to` is a map (D132).

### 7. A framework change (A6)

The SGLang adapter finds a process its plugin entry point does not reach. The fix is a
one-line import in `jgong5/sglang` branch `compass`, cut from `v1.0.0`, landed by the
owner. `compass/engines/sglang/HOOKS.md` gets a row: file, line range, reason. A6 reads
`git diff --stat v1.0.0..compass` against that table.

### 8. Simulated against real (A7)

`mvp_compare.sh vllm tp1` on an MI308X node serves Qwen3-8B for real with the same
workload, then simulates it as scenario 2 with the MI308X device file, and prints TTFT,
TPOT and throughput side by side. No threshold.

### 9. Nothing stops working (A3)

The move lands with `atom.compass` an alias: `import atom.compass.backends.step_linear`
returns the module object `compass.pricing.step.step_linear`, so every test and
`mock.patch("atom.compass....")` target still resolves (D124). The CPU gate runs on every
landing batch; the last task runs it on the tip against `68b7adb8f`.

### 10. Extending Compass after the refactor

A new pricing plugin registers a builder in `compass/pricing/__init__.py` (D129); a new
execution path of one engine's model is a feature of that engine's provider (D130); a new
per-step observation registers an LP lifecycle observer (D126). None edits L0 or L1.

### 11. The RFC (A9)

`compass/RFC.md` states the layers, the three extension points, the engine adapter
interface, stages 1 to 4 and the Metrics stage, stage 1 cut into PRs with line estimates,
and links A5's and A7's results (D137).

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
atom/compass/__init__.py  the alias, nothing else beside design/
compass_harness/          its own distribution, unchanged in place
```

**The distribution.** `compass/pyproject.toml` maps the package to its own directory
(`[tool.setuptools] package-dir = {"compass" = "."}`), declares the third-party imports of
L0 to L2 (torch, numpy, scipy, pyzmq, msgspec) and owns no console script. A toy of that
layout installed as a wheel and as an editable install into a fresh virtualenv
(container, 2026-12-14). ATOM's root `pyproject.toml` adds `compass` and `compass.*` to
its `packages.find`, so `pip install -e .` and the `compass` console script
(`atom.compass.cli:main`, resolved through the alias) are unchanged.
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
| a module of `bench/`, `drive/`, `parity/`, `detect/`, `report/`, `validate/`, `advice/` that imports `atom` at module level | `engines/atom/<its subpackage>/`; `capture/{driverless,forward}.py` the same | L3 |
| `cli.py` and every other module of those subpackages | `tools/` (same subpackage) | L4 |

The rule's import test excludes `atom.utils.clock`, `atom.utils.compass_loop`,
`atom.utils.time_shim` and `atom.utils.zmq_shim`, which become L0 (D126, D128). At
`68b7adb8f` it sends `bench/{engine,measure,ops,replay}.py`, `capture/{driverless,forward}.py`,
`drive/{memory_runner,on_arch,rapidserve_memory_runner,record,reuse,serve,shard_headers,sweep_plan}.py`,
`parity/runner.py` and `report/split.py` to `engines/atom/`. Modules that import `atom`
only inside a function stay in their layer, and their imports join the contracts' ignore
lists (D125) until a later task removes them. `artifacts/` sits in L1, not L4 as #4810's
list has it, because a run reads the store from L2 and L3 (*Low confidence*).

`scripts/compass/move_compass.py` derives the table from these rules and the tree,
performs the move with `git mv`, and rewrites:

- every import of a moved module inside the moved package to its new name, the only
  import rewrite #4810's second Ruling allows;
- every repository path naming a moved file outside the package (scanners, gate
  selection, gate trigger lists, tests reading data files; 43 files at `68b7adb8f`), by the
  same table. A path has no alias, and without this the gate goes red at the move
  (*Low confidence*).

The reviewer reruns the script on the PR's base and compares the result with the PR byte
for byte.

**The alias.** `atom/compass/__init__.py` sets `sys.modules["atom.compass"]` to `compass`
and installs a meta path finder holding the move's table: asked for an old dotted name,
it imports the new module and returns that same object, so `import`, `importlib` and
`mock.patch` on an old name reach the moved module, and `python -m atom.compass.<old>`
runs the new file. A test holds all three. `atom/utils/clock.py`,
`compass_loop.py`, `time_shim.py` and `zmq_shim.py` keep their names the same way when
their tasks move them. Tests, scripts and the ATOM runtime keep `atom.compass` names
until the task that touches them (#4810's second Ruling).

**What does not move.** `atom/compass/design/` stays, so the overlay's `design_entry`
and every brief citing a design document keep their paths; no acceptance item needs it
moved.

## D125. The layers and their contracts

| Layer | Package | Holds | May import |
|---|---|---|---|
| L0 core | `compass.core` | the clock authority, its transport, the LP runtime, the event loop, the clock hooks, carriers, run-file reading | stdlib, torch, pyzmq, msgspec |
| L1 cost | `compass.cost` | `CostBackend`, `BatchView`, `StepCost`, `Provenance`, `Resolver`, `work` with the `Module` schema, `StepFallbackBackend`, the backend registry, the feature-provider interface, the spec and device data, the memory model, the artifact store | L0 |
| L2 pricing | `compass.pricing.{roofline,step,op}` | one plugin each; none imports another | L0, L1 |
| L3 adapters | `compass.engines.{atom,vllm,sglang}` | each engine's adapter (D133); only `engines.atom` imports `atom` | L0 to L2 |
| L4 tools | `compass.tools` | the CLI, drive, bench, validate, report, advice, parity, detect, the clock scan | L0 to L3 |

`compass_harness`, the client adapter, is L3 by role and stays its own distribution,
depending on `compass` (D127).

The three contracts of A1, in the root `pyproject.toml` under `[tool.importlinter]`,
`root_packages = ["compass", "atom"]`:

- `compass-layers`, a `layers` contract: `compass.tools`, `compass.engines`,
  `compass.pricing`, `compass.cost`, `compass.core`, top to bottom;
- `compass-no-atom`, a `forbidden` contract: `compass.core`, `compass.cost`,
  `compass.pricing`, `compass.engines.vllm`, `compass.engines.sglang` and `compass.tools`
  may not import `atom`;
- `compass-pricing-independent`, an `independence` contract over
  `compass.pricing.roofline`, `compass.pricing.step` and `compass.pricing.op`.

`tests/compass/test_layers.py` runs `lint-imports` from the repository root and passes
when it exits 0, so the task gate and the CPU gate run it without a script change;
`scripts/compass/cpu_gate_aiperf_deps.txt` pins `import-linter==2.17`. A step in
`gate_cpu.sh` was rejected: `gate_targeted.sh` runs test files, and a change breaking a
layer would pass its task gate.

The contracts land in the task after the move, each with `ignore_imports` listing every
violation at that head, written by `scripts/compass/layer_ignores.py`. Every later task
deletes the lines it resolves and adds none; the last task deletes the lists (A1).
Adding the contracts only at the end was rejected: the twenty tasks between would
reshape imports with nothing checking them.

## D126. L0: the LP runtime, the event loop, the run file and lifecycle observers

**What moves into L0.**

| From | To |
|---|---|
| `atom/utils/clock.py` (`LPRuntime`, the wrapped sockets and queues) | `compass/core/runtime.py` |
| the engine-neutral part of `atom/utils/compass_loop.py` (`CompassEventLoop`, `HttpChannel`) | `compass/core/loop.py` |
| its ATOM parts (front-end fast paths, the handoff references, `engine_core_mgr`, parity) | `compass/engines/atom/loop.py`, registered with the loop |
| `atom/utils/time_shim.py`, `atom/utils/zmq_shim.py` | `compass/core/time_shim.py`, `compass/core/zmq_shim.py` (D128) |
| `run.spec`, `run.ENV`, `run.CLOCK_ENV` (`atom/compass/run/__init__.py`) | `compass/core/runfile.py` |

`atom/utils/clock.py` imports only `atom.compass.clock` today, and `compass_harness`
needs exactly the runtime, the transport, the carriers and the run file (its
`traffic_lp.py` and `transport.py`), so these are the core an engine-free process needs.
Leaving the runtime in `atom/utils` was rejected: the core would need ATOM installed,
which A2 forbids. The environment variables keep their names (`ATOM_COMPASS_RUN`,
`ATOM_COMPASS_CLOCK_ENDPOINT`): the CLI stays compatible.

**LP lifecycle observers.** `LPRuntime.observe(event, fn)` registers `fn(runtime)` for
one of three events: `start` (the LP's first grant), `step` (before each step the owner
takes) and `hand_in` (before the final hand-in of a client run's summary). Observers run
in registration order; an observer's exception fails the run (fail fast). The four direct
calls in `atom/compass/run/__init__.py` (`metrics.Sampler` with
`metrics.sample_frontend` in `frontend`, `metrics.Sampler` in `engine`,
`metrics.sample_engine` in `engine_loop`, `Sampler.final`) become one observer ATOM's
adapter registers, and L0 no longer names Prometheus. *Rejected:* observers passed to
`LPRuntime`'s constructor, which every constructing site would then have to know.

## D127. LP topology comes from the adapter

`compass/core/clock/channels.py` keeps the channel vocabulary (`Channel`,
`ChannelTable`, `ReceiveMode`, `kind_of`, `DecodeLead`); the table builders that name
ATOM's processes (`single_engine_table`, `prefill_decode_table`, `add_lmcache`,
`add_mooncake_store` and their helpers) move to `compass/engines/atom/topology.py`.

`compass.engines.topology(run)` reads the run file's `engine` (absent: `atom`, so every
existing run file keeps working) and calls that adapter's `topology` module, which
imports no engine. Every LP builds its table this way, the traffic LP in `compass_harness`
included (today `compass_run.channel_table(run)`). The harness then imports only
`compass` and `aiperf`, and its `pyproject.toml` depends on `compass`; the encoding
ingress it prices (`ingress.py`) is a fitted law and sits in `compass/pricing/step/`.
*Rejected:* the clock authority sending each LP its table when the LP binds, a protocol
change to every LP for no gain.

## D128. Clock hooks: runtime patching from a declared list, and a scan

**The installer.** `compass.core.hooks.install(modules)` takes an adapter's declared
mapping from module name to the names it hooks and, in each listed module's namespace,
rebinds:

- `time` to `compass.core.time_shim`, and every global bound to `time.time`,
  `time.monotonic` or `time.perf_counter` (as `from time import monotonic` binds it) to
  the shim's reader;
- `zmq` to `compass.core.zmq_shim`, whose sockets and pollers are the runtime's wrapped
  ones;
- the asyncio loop factory the module starts its server with to
  `compass.core.loop.CompassEventLoop`.

A module already imported is patched at once; one not yet imported is patched right after
its import, by a post-import hook. Without a run (`ATOM_COMPASS_RUN` unset) `install`
returns at once, so a real run's modules are untouched. The shims behave as today's
`atom/utils` ones: on a real clock read, the LP clock while a runtime is installed.
*Rejected:* replacing `sys.modules["time"]` for the process, which reaches every library
loaded in it and the reads that must stay real (the `DIAG_S` stall diagnostic).

**The scan.** `compass/tools/clock_scan.py`, grown from `tests/compass/clock_source.py`,
parses an engine's source tree and reports each real clock read that is outside the
adapter's listed modules, or in a form the installer cannot reach (a default argument, a
class attribute, `functools.partial`: the blind spots `clock_source.py` names), and not
on the adapter's allow-list with its reason. It prints `UNHOOKED_TIME_READS=<n>`;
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

Every construction site uses it: the run's install (`runner`), `validate/__main__.py`,
`validate/bound.py`, `calib/columns.py`, `calib/engine.py`, `parity/recurrence.py` and
`backends/accuracy.py`. *Rejected:* entry-point discovery, which #4810 defers until an
out-of-tree plugin exists.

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
    def observe(self, runner) -> dict  # on a real step: the path it took
    def predict(self, view, graphs) -> dict  # on a simulated step, from its BatchView
```

and a registry keyed by `(engine, architecture)`, whose default declares nothing. ATOM's
providers (`DeepseekV41`, `DeepseekV4`, `Mono`, `LongContext`, `ShortLaunch`'s ATOM part)
and `backends/mono.py` move to `compass/engines/atom/features.py`. The two features read
off a view alone (`SHORT`, `LONG_CONTEXT`) stay with the step plugin. `BatchView.mono`
goes: the step backends ask the deployment's provider for the mono route instead of the
view carrying it. *Rejected:* a feature mapping on `BatchView`, the free-form extras field
#4810 rules out.

## D131. `BatchView`'s engine-neutral fields

A checked-in script, `scripts/compass/rename_batchview.py`, renames the fields across
`compass/` and `tests/` at once; its output is generated (#1196). The renames:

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

## D133. The engine adapter interface

`compass/engines/__init__.py`:

```python
@dataclass(frozen=True)
class EngineAdapter:
    name: str
    topology: Callable[[dict], ChannelTable]           # run file -> LP channels (D127)
    clock_modules: Mapping[str, tuple[str, ...]]       # module -> hooked names (D128)
    install: Callable[[str], None]                     # process role -> runner replaced
    project: Callable[..., BatchView]                  # scheduled batch -> BatchView
    walk: Callable[..., list[Module]]                  # meta model -> Modules
    features: Mapping[str, FeatureProvider]            # architecture -> provider (D130)
    metrics: Callable | None = None                    # the Metrics stage's sampler
    kv_connector: str | None = None                    # stage 2's connector module

def adapter(name: str) -> EngineAdapter: ...           # imports compass.engines.<name>
```

Every part #4810 lists has a field; the frozen dataclass refuses an adapter missing one.
The optional two stay `None` in the MVP adapters (the Metrics stage and stage 2 are out
of scope). *Rejected:* an abstract base class each adapter subclasses, which checks
nothing until a method is called.

The contract each part keeps, so an adapter is held to it rather than to ATOM's code:

- **install** replaces the engine's model runner for the process role it is called in:
  the model is built on the meta device, no weight byte is read, no device is touched
  (principle 2); the readings the engine's own KV sizing takes are substituted from the
  run's `memory_readings`, its arithmetic run unchanged (`03` D14); each forward returns
  a correctly shaped output and charges the backend's seconds on the LP clock.
- **project** reads the integers off the engine's scheduled batch into a `BatchView`
  (D131), one row a request.
- **walk** matches the engine's layer types (linear, fused MoE, attention, embedding,
  norm), never its model classes, to L1 `Module`s; a layer with parameters it does not
  match refuses the run by its class name.
- **topology** declares the engine's processes as LPs over L0's constructs; DP2 needing
  an L0 change means the seam is wrong, and is escalated (#4810).

`compass/engines/atom/__init__.py` builds ATOM's `ADAPTER` from what exists:
`topology.py`, `clock_modules.py`, the runner seam (`runner/model_runner.py`,
`run.runner`), `runner/projection.py` `batch_view`, `run/modules.py` `walk`, and
`features.py`.

## D134. The vLLM and SGLang MVP

**Scope** (#4810): Qwen3-8B; TP1, TP2, DP2 x TP1; one instance serving online, driven by
`compass_harness`; each engine's defaults; the step roofline; no speculative decoding,
PD, EP or quantization.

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

**Containers.** `scripts/compass/acceptance/mvp_env.sh <engine>` starts the pinned
image with no GPU device, installs `compass` and `compass_harness` editable from the tree
and aiperf at the harness's pinned commit.

## D135. The acceptance scripts

All under `scripts/compass/acceptance/`, each exiting with the code it prints:

| Script | Item | Prints |
|---|---|---|
| `standalone.sh` | A2 | `STANDALONE_RC=<rc>` |
| `roofline_nogpu.sh [--device D]` | A4, A8 | `ROOFLINE_NOGPU_RC=<rc> DIGESTS_EQUAL=<0/1>` |
| `mvp.sh <engine> <tp1/tp2/dp2>` | A5 | `MVP_RC=<rc> DIGESTS_EQUAL=<0/1> UNHOOKED_TIME_READS=<n>` |
| `mvp_compare.sh <engine> <config>` | A7 | simulated and real TTFT, TPOT, throughput side by side |

A digest is the sha256 of the step table `atom/compass/detect/determinism.py` builds
from a run, which holds virtual time and no wall time; two runs of one run file are equal
when their digests are. Hashing a run's output files was rejected: they carry wall
stamps. `mvp.sh` takes `UNHOOKED_TIME_READS` from `compass.tools.clock_scan` over the
engine's installed sources. `standalone.sh` imports every module under `compass.core`,
`compass.cost` and `compass.pricing` with `pkgutil.walk_packages` and checks
`sys.modules` for `atom`.

## D136. Five cycles out of L4

`fit` (now `pricing/step/fit`) imports `bench`, `drive` and `validate`, and `drive`,
`validate` and `report` import each other (#4810 names the five pairs). Each shared
helper moves to the lowest layer that holds its inputs, with a name that says what it
does:

| Edge | Helpers | To |
|---|---|---|
| fit, bench | `bench.ops`: `_split`, `exchange`, `exchange_at`, `routed_rows`, `signature`; `fit.samples.run_fields`, `fit.publish.conditions` | the op plugin, and `cost/artifacts` |
| fit, drive | `drive.aiter_jit`, `drive.identity.PTL_CHANGES`; `fit.device.compose`, `fit.publish.RANK` | `cost/spec`, `cost/artifacts` |
| fit, validate | `validate.runs`: `SIDES`, `deployment_side`, `named_by_prefill`, `prefill_join`; `validate.bound._split` | `cost` |
| drive, validate | `validate.bound`: `walked`, `_split`, `_build`; `drive.runfile.engine_only` | `cost`, `tools/drive` |
| validate, report | `report.split`: `_instances`, `_client`; `validate.curves.percentile`, `validate.runs.sides` | `tools/report` |

The same task removes the `atom` imports left in L4 modules (`advice/check.py`,
`detect/scenario.py`, `validate/bound.py`, the lazy ones in `drive/`), each reaching ATOM
through `adapter("atom")`.

## D137. The RFC

`compass/RFC.md`, written for ATOM's upstream maintainers, after A5 and A7 have results.
Its outline: the problem and what Compass answers; the five layers and their contracts;
the three extension points; the engine adapter interface with the ATOM, vLLM and SGLang
adapters as its evidence; stages 1 to 4 and the Metrics stage; stage 1 cut into 3 to 6
PRs, each with its file set and line estimate at the commit it cites; A5's and A7's
results linked. A design topic was rejected as its home: its readers are upstream's, not
this design set's.

---

## Simpler alternative

**Keep `atom.compass`, add vLLM and SGLang adapters beside ATOM's, and move nothing.**
It is far less churn: no move, no alias, no contracts. It fails A1 and A2: the core
cannot be installed or imported without ATOM, because `import atom` loads
`atom.plugin.sglang` (#4810), and nothing machine-checks a layer. It also fails #4810's
Decision record, which rules the top-level package.

**Move flat, without layers.** One `git mv` and a prefix alias. It fails A1 until a
second rename of most files, the double conflict D124 avoids.

## Low confidence

- **D124: paths outside the package rewritten by the move script.** #4810's second Ruling
  says the move rewrites only imports inside the moved package. This design reads that as
  governing module names, which the alias preserves, and rewrites the 43 files whose
  repository paths name moved files, because no alias exists for a path and A3 forbids
  the red gate. If the Ruling meant no edit outside the package at all, the move PR grows
  symlinks instead, which `git archive` snapshots keep but some tools do not follow.
- **D124, D125: `artifacts/` in L1.** #4810 lists `artifacts` among L4's tools; its
  layering rule forbids the L2 and L3 run-time reads of the store from importing L4.
  This design keeps the rule and moves the package. The alternative, keeping it in L4
  and passing every loaded artifact down from the CLI, fails where an engine process
  reads its run file itself, which every simulated run does.
- **D132: `build_arch` for ATOM on H100.** A8 checks `roofline_nogpu.sh --device h100`,
  and A4 defines that script as ATOM's. Pricing ATOM's module list on a device ATOM does
  not run on reads A8 as a test of the device schema, which is what A8's text checks.

## Dependencies

No spike or sync issue. #4810's open facts: the ROCm images exist (D134, read
2026-12-14); Qwen3-8B on both engines is settled by the first real run, inside
`mvp_compare.sh`'s task.

---

## Summary

**Deliverable.** A top-level `compass/` package in five layers, its own distribution,
machine-checked by three import-linter contracts; ATOM running on it through an adapter,
with stage 1 running without a GPU; vLLM and SGLang MVP adapters on the same interface; a
vendor-neutral device schema with H100; the RFC.

**Scope.** #4814's Scope: the move of all of `atom/compass`, the registry, feature
providers and observers, ATOM's clock migration, the two MVP adapters with their scans
and hook maps, the device schema and H100, the RFC.

**Non-goals.** #4814's Non-goals; and in this design: moving the design documents;
splitting `kv/` into stage 2's layers; renaming the `ATOM_COMPASS_*` variables.

**Acceptance.** A1 to A9 of #4814, each delivered by the task the table names.

### Work breakdown

Estimates are `line_count.py` code lines; moved lines weigh a quarter; a script's
generated output counts as generated data (#1196, #4810's second Ruling).

| # | Task | Layer | File set | Code / test | Items | Depends on |
|---|---|---|---|---|---|---|
| W1 | Move-only PR and the alias | all | `scripts/compass/move_compass.py`, `compass/**` (moved), `atom/compass/__init__.py`, `pyproject.toml`, the rewritten paths, `tests/compass/test_compass_alias.py` | 350 / 80 | A3 | this design |
| W2 | Layer contracts with their ignore lists | all | `pyproject.toml` `[tool.importlinter]`, `scripts/compass/layer_ignores.py`, `scripts/compass/cpu_gate_aiperf_deps.txt`, `tests/compass/test_layers.py` | 120 / 60 | A1 | W1 |
| W3 | L0 runtime and lifecycle observers | L0 | `compass/core/runtime.py` (from `atom/utils/clock.py`), `atom/utils/clock.py` (alias), `compass/engines/atom/run/{__init__,metrics}.py`, `tests/compass/core/test_observers.py` | 500 / 120 | A2 | W2 |
| W4 | Run file and topology from the adapter | L0, L3 | `compass/core/runfile.py`, `compass/core/clock/channels.py`, `compass/engines/atom/topology.py`, `compass/engines/__init__.py` (`topology`), `compass_harness/**`, `tests/compass/core/test_topology.py` | 300 / 80 | A2 | W2 |
| W5 | L0 event loop | L0, L3 | `compass/core/loop.py` (from `atom/utils/compass_loop.py`), `compass/engines/atom/loop.py`, `atom/utils/compass_loop.py` (alias), `tests/compass/core/test_loop_split.py` | 1000 / 60 | A2 | W3 |
| W6 | Clock hook installer and shims | L0 | `compass/core/{hooks,time_shim,zmq_shim}.py`, `atom/utils/{time_shim,zmq_shim}.py` (aliases), `tests/compass/core/test_hooks.py` | 350 / 200 | A5 | W3 |
| W7 | Clock scan tool | L4 | `compass/tools/clock_scan.py` (from `tests/compass/clock_source.py`), `tests/compass/clock_source.py`, `tests/compass/test_clock_scan.py` | 350 / 120 | A5 | W6 |
| W8 | ATOM on the hook mechanism | L3 | the ATOM files importing `time_shim`/`zmq_shim` or calling `clock.now`, `compass/engines/atom/{clock_modules.py,HOOKS.md}`, `tests/compass/test_atom_clock_modules.py` | 450 / 100 | A3 | W7 |
| W9 | L1 work, `Module` and the fallback | L1, L2 | `compass/cost/{work,fallback}.py`, `compass/pricing/roofline/step_roofline.py`, `compass/pricing/op/{op_graph,op_work}.py` | 250 / 40 | A1 | W2 |
| W10 | Backend registry, `Deployment`, readings without a store | L1, L2, L3 | `compass/cost/{registry,deployment}.py`, `compass/pricing/__init__.py`, `compass/engines/atom/run/{__init__,memory}.py`, `compass/tools/validate/{__main__,bound}.py`, `compass/pricing/step/calib/{columns,engine}.py`, `compass/tools/parity/recurrence.py`, `compass/pricing/step/accuracy.py`, `tests/compass/test_registry.py` | 650 / 150 | A4 | W9 |
| W11 | Step feature providers | L1, L2, L3 | `compass/cost/features.py`, `compass/engines/atom/features.py` (from `launch_features.py`, `mono.py`), `compass/pricing/step/{step_linear,step_labels,step_linear_fit}.py`, `compass/engines/atom/runner/projection.py`, `tests/compass/test_feature_providers.py` | 550 / 120 | A1 | W10 |
| W12 | `BatchView`'s neutral fields | L1 | `scripts/compass/rename_batchview.py`, `compass/cost/shape.py`, the renamed uses | 250 / 0 | A1 | W11 |
| W13 | Vendor-neutral device schema | L1 | `compass/cost/spec/{fields,layers,machine}.py`, `compass/cost/artifacts/keys.py`, `compass/cost/devices/*.json`, `compass/engines/atom/capture/driverless.py`, `compass/tools/validate/project.py`, `compass/tools/drive/identity.py`, `tests/compass/test_spec_vendor.py` | 450 / 150 | A8 | W2 |
| W14 | Engine adapter interface and ATOM's adapter | L3 | `compass/engines/__init__.py` (`EngineAdapter`, `adapter`), `compass/engines/atom/__init__.py`, `compass/engines/atom/runner/overrides.py` (`build_arch`), `tests/compass/test_engine_adapter.py` | 300 / 100 | A4, A8 | W4, W6, W11, W13 |
| W15 | Five cycles out of L4, no `atom` in tools | L4 | the modules D136 names, `tests/compass/test_tools_no_atom.py` | 400 / 40 | A1 | W14 |
| W16 | The compass distribution | all | `compass/pyproject.toml`, `compass_harness/pyproject.toml`, `scripts/compass/acceptance/standalone.sh` | 150 / 0 | A2 | W5, W8, W12, W15 |
| W17 | Stage 1 with no GPU, and H100 | L1, L4 | `scripts/compass/acceptance/roofline_nogpu.sh`, its run templates and readings file (one `measure memory` on MI308X), `compass/cost/devices/h100.json` | 250 / 0 | A4, A8 | W14, W16 |
| W18 | MVP containers | L4 | `scripts/compass/acceptance/mvp_env.sh` | 150 / 0 | A5 | W16 |
| W19 | vLLM adapter: plugins, device, topology, hooks | L3 | `compass/engines/vllm/{__init__,plugin,topology,clock_modules}.py`, `HOOKS.md`, `compass/pyproject.toml` entry points, `tests/compass/engines/test_vllm_topology.py` | 600 / 120 | A5, A6 | W17, W18 |
| W20 | vLLM adapter: runner, projection, walker | L3 | `compass/engines/vllm/{runner,project,walk}.py`, `tests/compass/engines/test_vllm_walk.py` | 700 / 150 | A5 | W19 |
| W21 | SGLang adapter: plugins, device, topology, hooks | L3 | `compass/engines/sglang/{__init__,plugin,topology,clock_modules}.py`, `HOOKS.md`, `compass/pyproject.toml` entry points, `tests/compass/engines/test_sglang_topology.py` | 600 / 120 | A5, A6 | W17, W18 |
| W22 | SGLang adapter: runner, projection, walker | L3 | `compass/engines/sglang/{runner,project,walk}.py`, `tests/compass/engines/test_sglang_walk.py` | 700 / 150 | A5 | W21 |
| W23 | The MVP check | L4 | `scripts/compass/acceptance/mvp.sh` | 250 / 0 | A5, A6 | W7, W20, W22 |
| W24 | Simulated against real on MI308X | L4 | `scripts/compass/acceptance/mvp_compare.sh` | 250 / 0 | A7 | W23 |
| W25 | The RFC | — | `compass/RFC.md` | prose 500 / 0 | A9 | W24 |
| W26 | Contracts without ignore lists; the gate against the base | all | `pyproject.toml` `[tool.importlinter]` | 20 / 0 | A1, A3 | W1 to W25 |

W1 is held after approval and lands at the owner's time; every other task waits for it.
W19 and W21, and W20 and W22, run in parallel. W17's one reading and W24's runs take an
MI308X node; every other task runs on the CPU gate container.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D124 | Compass becomes the top-level package `compass/` in five layers and its own distribution (`compass/pyproject.toml`, package dir `.`), ATOM's `pyproject.toml` also packaging it; one held move-only PR moves every file of `atom/compass` but `design/` to its layered path by a script-derived table, rewrites the moved package's imports and the repository paths naming moved files, and leaves `atom.compass` a `sys.modules` alias whose finder returns the moved module objects. | 2026-12-14 (#4815) |
| D125 | Layers L0 core, L1 cost, L2 pricing, L3 engines, L4 tools; `artifacts` in L1; contracts `compass-layers`, `compass-no-atom` and `compass-pricing-independent` in `pyproject.toml`, run by a test, landed after the move with shrinking ignore lists. | 2026-12-14 (#4815) |
| D126 | L0 takes the LP runtime, the engine-neutral event loop, the shims and run-file reading; `LPRuntime.observe` gives three lifecycle events, and ATOM's metrics sampler is one observer. | 2026-12-14 (#4815) |
| D127 | Each LP's channel table comes from its engine's adapter, chosen by the run file's `engine`; `compass_harness` depends only on `compass`. | 2026-12-14 (#4815) |
| D128 | Clock hooks are installed at run time from each adapter's declared module list; `compass.tools.clock_scan` reports reads outside it; ATOM's plain clock reads move to the list, its semantic hooks stay and are listed. | 2026-12-14 (#4815) |
| D129 | A dict registry and one `build_backend(run, deployment)` in L1, with `Deployment` the engine facts a builder reads; `Module`, the shared roofline helpers and `StepFallbackBackend` move to L1; a run file may carry its readings in place of a store. | 2026-12-14 (#4815) |
| D130 | Step feature providers: an L1 interface keyed by engine and architecture, ATOM's implementations in its adapter, `BatchView.mono` removed. | 2026-12-14 (#4815) |
| D131 | `BatchView` fields renamed to engine-neutral names by a checked-in script. | 2026-12-14 (#4815) |
| D132 | The device schema names its vendor, pins software as a map, declares PP carriers by name and holds the arch tables; H100 from its datasheet; a non-AMD device under ATOM states `build_arch`. | 2026-12-14 (#4815) |
| D133 | `EngineAdapter`, a frozen dataclass of the parts #4810 lists, with the contract each part keeps. | 2026-12-14 (#4815) |
| D134 | The MVP on vLLM v0.35.0 and SGLang v1.0.0 images pinned by digest, loaded through each engine's plugin entry points, DP2 declared over L0's constructs. | 2026-12-14 (#4815) |
| D135 | Four acceptance scripts under `scripts/compass/acceptance/`; a run's digest is its determinism step table's. | 2026-12-14 (#4815) |
| D136 | The five L4 cycles broken by moving each shared helper down; L4 reaches ATOM through its adapter. | 2026-12-14 (#4815) |
| D137 | The RFC is `compass/RFC.md`, written after the MVP's results. | 2026-12-14 (#4815) |
