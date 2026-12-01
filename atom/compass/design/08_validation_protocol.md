# ATOM Compass — Design Topic 8: The Validation Protocol

**Status:** reviewed and approved, 2026-09-20. Drafted by an AI assistant during a design
interview and reviewed by jgong5 across two review rounds on PR #3. No code has been
written against it yet; implementation follows the execution plan in `16`.

**Depends on:** `07_calibration_toolchain.md` (the artifacts being validated),
`06_workload_harness_contract.md` (the workload driving both sides).

**Revised 2026-10-09 for `16` D95:** the acceptance cells are M2's (D50), the TTFT target is
15%, the ranking gate is explicit (D50), and the MI455 projection has its own gate (D50.2).

**Revised 2026-10-16 by the owner's
[ruling on #1025](https://github.com/jgong5/ATOM/issues/1025#issuecomment-6205795319):** a
metric is admissible on stability alone; grading's ×0.97 sensitivity control is dropped
until a need appears (D45, `12` T101).

**Revised 2026-10-17 by the owner's ruling on
[#1392](https://github.com/jgong5/ATOM/issues/1392):** the MI455 projection's first check is
the analytical bound, at most the measured time on every measured step at both
granularities, priced at attainable peaks probed on the device; the method's error and the
configuration ranking are reported, not gated (D50.2).

**Revised 2026-10-18 by the owner's ruling on
[#1489](https://github.com/jgong5/ATOM/issues/1489):** the op-level empirical backend is
graded by this protocol as the step-level backends are, on the same real runs, with its
fallback share, its composed-over-measured gap and warm-over-cold reported beside it
(D50.3).

**Revised 2026-10-20 by the owner's
[ruling on #1590](https://github.com/jgong5/ATOM/issues/1590#issuecomment-6281930268):**
stage 2 runs at 1, 4 and 16 clients; 64 and 256 were dropped on a real-side limit, not on a
simulated error (D50).

**Revised 2026-10-23 by the owner's
[ruling on #2011](https://github.com/jgong5/ATOM/issues/2011#issuecomment-6365512377):**
cost accuracy grades every answered step with no declared term, at every backend, under
#627's 5% gate; validated and unvalidated steps are also reported beside it, not gated (D47).
This replaces #627's [ruling 3](https://github.com/jgong5/ATOM/issues/627#issuecomment-6096543740) exemption from that gate only:
extrapolation still neither refuses nor aborts a cell (D50.1).

**Revised 2026-10-25 by the owner's ruling on
[#2138](https://github.com/jgong5/ATOM/issues/2138), 2026-10-27 by its rulings there, and
2026-10-28 by the
[ruling on #2141](https://github.com/jgong5/ATOM/issues/2141#issuecomment-6467960187):**
stage 4 grades DeepSeek-V4.1-Flash on MI455's A0 sample cards in two cells of its own, with
no ranking gate (D50); the bound is checked on their records at A0's probed spec, and the
method's error compares the frozen projection's spec with A0's on those records (D50.2).

**Revised 2026-11-12 by the owner's ruling on
[#3257](https://github.com/jgong5/ATOM/issues/3257):** the M3-Agentic stage grades each
point by its overlap with the real curve (D45.1), its arms a set of their own (D50).

**Revised 2026-11-13 by [#3355](https://github.com/jgong5/ATOM/issues/3355):** the
adoption showcase grades the configuration its MiniMax-M3 search recommends and the
runner-up, a set of their own, and compares their order, each point's D45.1 verdict
reported beside its grade (D50, `19` D117).

**Revised 2026-11-14 by the owner's ruling on
[#3423](https://github.com/jgong5/ATOM/issues/3423):** the DSv41-DPEP stage grades its DP
points by D45.1 too, without the CPU hit rate, a set of their own (D50).

**Revised 2026-11-18 by the owner's
[ruling on #3590](https://github.com/jgong5/ATOM/issues/3590#issuecomment-6910498913):** a
passed GPU gate carries to a tree whose diff from the gated tree touches no GPU-gate trigger
(D43.1, rule 4).

**Revised 2026-11-20 by [#3828](https://github.com/jgong5/ATOM/issues/3828):** the GPU gate
runs, of `tests/compass`, only the driver-run files by default, and every compass file on
request (D43.1, the two gates).

**Revised 2026-11-21 by [#3830](https://github.com/jgong5/ATOM/issues/3830):** the CPU gate
runs per landing batch, a task runs only the test files it adds or edits, and the GPU gate
runs on a batch that touches a trigger and, as the superset, by hand about daily (D43.1, the
two gates).

**Revised 2026-12-01 by [#2483](https://github.com/jgong5/ATOM/issues/2483):** a cell moved
to a machine its records never ran on, its host CPU, its GPU or both changed, is calibrated
again there by its model's own method, and graded at three of its old machine's client
counts at the old cell's bar; a miss grades the full set (D121, amending D50).

**Scope.** What counts as evidence: which results are reported, how each is measured, what
tolerance applies and where that tolerance comes from, and what invalidates a run.
Acceptance is paired simulated and real execution of cc-traces proper, so every rule here
applies symmetrically to both sides.

---

## D43.1. ATOM's own test suite is the first validation layer, in two gates — one of them free

Asked directly: can Compass reuse existing ATOM unit tests? **Yes, and the CPU gate over that
suite is the cheapest correctness evidence in this document — but it validates a different
property than everything else here.**

**Revised 2026-09-20; the original claim was measured false.** This decision used to read
*"187 test files under `tests/`, and ATOM's own `CLAUDE.md` states they need **no GPU** —
AITER and `torch.cuda` are mocked"*. Neither half survived measurement. At `fada7424e` there are **189**
test files under `tests/`, and the **29 of the 159 outside `tests/plugin/`** that
`scripts/compass/cpu_gate_exclude.txt` lists **reach the driver**, each run alone: 28
at *collection* time, via `rocminfo` reached on import, so pytest cannot even build the node
list, plus 1 that collects cleanly and then fails at run time on a pinned-host allocation
(`hipHostMalloc failed: 100`). That numerator is non-plugin, so its denominator must be too —
quoting 29 against 189 is the defect `16` L4 fixes and it is not repeated here. **At the
whole-suite denominator the figure is at least 34 of 189**, because `tests/plugin/` is not
purely a packaging problem: collecting it alone at `236abfd9a`, and again at `fada7424e`, in `xiaobizh_n18_cpu` gives
`153 tests collected, 7 errors`, rc=2, and those 7 decompose as **3 `rocminfo`**
(`test_gdn_target_verify_batched_equiv.py`, `test_rtpllm_forward_context_semantics.py`,
`test_vllm_deepseek_v4_proxy_state_arena_layout.py`), **1 `ModuleNotFoundError: No module
named 'sglang'`**, and **3 `ImportError: cannot import name 'fused_gdn_gating' from
'atom.model_ops.attention_gdn' (unknown location)`** — a module left half-initialised by the
first three, not a fourth cause. With the 2 CPU-gate files the table below names, which reach
`rocminfo` run alone at `fada7424e` too, 29 + 2 + 3 = 34 is a floor: the other 23 plugin files collect
here and are never run, so nothing is measured about what they would touch.
`tests/plugin/`'s 30 files at `fada7424e` are dropped whole because the CPU gate targets ATOM and sglang
and vllm are in neither image — the measured reason for 27 of them, not for all 30. The
suite as a whole is **not** GPU-free and never was. What is GPU-free is a *subset* of it, the CPU gate's, and
that subset is genuinely green.

### The two gates

| Gate | What runs | Measured result |
|---|---|---|
| **CPU gate** — per landing batch, and green is the bar | Every test file outside `tests/plugin/` and `scripts/compass/cpu_gate_exclude.txt`. Driven by `scripts/compass/gate_cpu.sh` on the batch commit before every landing; per task, `scripts/compass/gate_targeted.sh` runs only the test files the change adds or edits, collected as this gate collects them. No driver is touched **as a batch**. That is the weaker and correct claim: `test_postprocess_width.py` and `test_v4_checkpoint_slot_copy.py` were both in the gate at `236abfd9a`, and each reached `rocminfo` when run *alone* (`no tests collected, 1 error`, rc=2, each, measured in `xiaobizh_n18_cpu`); inside the gate they module-skipped on the mock an earlier file installs. Driver-freedom here is a property of the batch, not of every file in it. | Green, `GATE_CPU_RC=0`, read at `bdd244c57` in `xiaobizh_n18_cpu`. The counts are not restated here, because they move with every test the gate gains or loses: `gate_cpu.sh` prints them under the `commit:` line of the tree it ran, and `scripts/compass/README.md` says what the gate runs. |
| **GPU gate** — per landing batch that touches a trigger, and daily by hand, judged as a **delta**, never as "green" | `tests/ --ignore=tests/plugin` in the GPU container, driven by `scripts/compass/gate_gpu.sh`. Of `tests/compass`, by default only the driver-run files `scripts/compass/gpu_gate_driver_run.txt` lists, the ones that skip in the CPU gate for want of a driver-run input: every other compass file already runs there, and a driver-run skip in a file the list does not name fails the CPU gate, which holds the list complete. A batch whose diff touches a trigger (rule 4) holds that change alone (`.claude/agent-team.md`, The GPU gate), and its lander runs this default on the batch commit before the CPU gate accepts it. With `COMPASS_GPU_GATE_SCOPE=all` it runs every compass file, the superset of the CPU gate: the owner or an orchestrator runs that by hand on the integration tip about daily, and each failure outside the known-failures list is a finding issue. No gate runs after each landing. Less any file `scripts/compass/gpu_gate_skip.txt` names for the GPU target it runs on: a file whose result on that target its pair cannot record. A suite file's collected tests come off the expectation; a `tests/compass` file only leaves its run. A target whose nodes hold no driver-run inputs has one line saying so, and there the gate sets none, needs one card and accepts a driver-run skip. | The commit, its counts and the toolchain it ran under are in `scripts/compass/gpu_gate_baselines/<GPU target>/gpu_gate_baseline.env`, one pair per GPU target, and every failing node-id is on file verbatim in the same directory's `gpu_gate_known_failures.txt` and compared by name, so "N failed" is checked against "the *same* N failed". `scripts/compass/regen_gpu_gate_baseline.sh` rewrites both from two runs that pass the same count and fail the same node-ids, so a new image or GPU is re-baselined by one command. |

`test_dp_metadata.py`, `test_dp_sync_layout.py`
and `test_forward_mode.py` were once excluded and were re-measured CPU-green (`16`); prose
saying those three need the driver is stale.

### The tests that matter to Compass, and which gate runs each

| Test | Gate | Covers |
|---|---|---|
| `test_scheduler.py` | CPU | `Scheduler` public API — admission, `ScheduledBatch`, `ScheduledBatchOutput`, spec stats |
| `test_prefill_scheduler.py`, `test_scheduler_partial_prefill_tail.py` | CPU | chunked prefill boundaries |
| `test_block_manager.py`, `test_block_pool.py` | CPU | the block accounting D13 relies on running unmodified |
| `test_prefix_cache_accuracy.py` | **neither** | nothing. It holds **no test function at all** — it is an `argparse` script that drives a live server on `localhost:8000`, and `pytest` reports `no tests ran` for it in both containers. The prefix-cache behaviour doc `03` states is correct by construction is not covered by this file. |
| `test_prefill_prefix_vs_native.py` | **GPU only** | the prefix-cache behaviour doc `03` states is correct by construction. It module-skips on the CPU gate ("needs a real GPU") and gives 4 passed in the GPU container (`xiaobizh_n18`, one card, at `cb684287f`), so the prefix-cache row is GPU-gate evidence and nothing else. |
| `test_scheduled_batch_marshal.py` | CPU | the IPC payloads the channel wrappers timestamp (`01` D4, K4/K5) |
| `test_block_table_marshal.py` | **GPU only** | the block-table half of those same payloads — excluded at collection time, so the CPU gate does not see it |
| `test_kv_connector_scheduler.py` | **neither** | the connector factory doc `01` D6 registers a simulated connector into — except that it runs nothing in either gate: `1 skipped`, because ATOM #690 split `kv_transfer_engine` into `moriio` and the test's imports were never updated. |
| `test_disagg_modes.py`, `test_disagg_types.py` | CPU | the PD paths of M1's simulated 1P+1D run and of M2's 1P+1D cells |
| `test_dp_load_balance.py`, `test_dp_metadata.py`, `test_dp_sync_layout.py` | CPU | the DP paths of M2's DP-attention cells |

**The two "neither" rows above are a finding, not a gap in the table**, and there is a
third file in the same position that was never listed here at all.
`test_prefix_cache_accuracy.py`, `test_kv_connector_scheduler.py` and
`test_transfer_engine.py` run nothing in *either* gate — measured per file by P0.2 in both
containers, `no tests ran` for the first and `1 skipped` for the other two. That
measurement was taken at `83daf636d`, a tree superseded for every pass count in this
document; it is retained because it is a statement about whether these files contain
runnable tests, which no later re-measurement has changed. Two of the three were cited here
as coverage Compass keeps, and are not. Raised with ATOM's owners as **T80** in `16`.

### What this does and does not prove

**What it proves, and it is exactly the claim Compass's central design choice rests on:**
that the scheduler, block manager and admission logic still behave identically after
Compass's changes. Every one of doc `01` D4's edits — clock reads on the LP clock (K2), idle points as
`next_event` (K3), timestamped sends and counted receives (K4, K5), timers on the LP clock
(K7) — lands in code these tests cover. A
simulated run "makes the same scheduling decisions as a real one" is not a hope if the CPU
gate passes unchanged and the GPU gate's delta is zero; it is the definition of what the
suite checks.

**What it does not prove:** nothing about accuracy. No ATOM test knows what a step should
*cost*. The three results of D44 below are untouched by it.

### How it is used, as four rules

1. **The suite is a merge gate, run on every Compass change, unmodified.** Not adapted, not
   subsetted by hand. The CPU gate's exclusion list is not an exception to that: it is
   *generated* — `regen_cpu_gate_exclude.sh` iterates collection to a fixed point — and every
   hand-kept entry carries its observed failure above it, so an inconvenient test cannot be
   quietly removed. The moment a Compass change requires editing an ATOM test to keep it
   green, that change has altered ATOM's behaviour and needs justifying on its own terms.
2. **A red test is never "expected under simulation".** If a clock substitution breaks
   `test_scheduler.py`, the substitution is at a business-logic site that changes a
   decision — which is precisely the sorting rule doc `01` D5 exists to apply, and the test
   found a misclassification.
3. **New Compass components get tests in the same suite**, in `tests/compass/`, in ATOM's
   style, so they run in the CPU gate on the same driverless box. The clock protocol, the
   straggler detector and the cost-backend interface are all testable without a device.
   Those tests are the 74 in the decomposition above.
4. **The CPU gate refuses rather than reporting "not required" (principle 6).** Green at the
   CPU gate is not green for the batch when the diff lands in what the CPU gate cannot see. That
   blind spot is a file, not a sentence: `scripts/compass/gpu_gate_triggers.txt`, **30 paths**,
   generated rather than hand-written — the counts in its own header included. The rule:
   an `atom` module named by an excluded test is a blind spot unless a CPU-gate test that
   **actually runs** names it too. Imports are read at any indentation on the excluded side
   (190 of this tree's `import atom.*` lines are indented), but coverage is credited only for
   a module-level import in a CPU-gate file that collects at least one test — the only
   imports that provably execute. `regen_gpu_gate_triggers.sh` reproduces it, and a trailing
   `/` matches a subtree.
   `gate_cpu.sh` exits **98** when a changed path matches a trigger and
   `COMPASS_GPU_GATE_DONE=<sha>` is absent or names a different tree whose diff from this
   one touches a trigger — and also when it cannot determine the diff at all (no git, no
   `COMPASS_CHANGED_FILES`) or cannot name the tree the attestation would apply to. A GPU
   gate passed on tree G carries to a later tree whose diff from G touches no trigger:
   landing G first already allows that tree, so the blind spot does not grow. G is a full
   sha; a snapshot carries the diff in the `.compass-gpu-carry` stamp `snapshot.sh` writes,
   and with no stamp from G to its own HEAD it is refused. An unanswerable question is refused, not answered "no".
   The previous form of this rule was a prose list of areas — "EPLB, DP metadata,
   cudagraph bounds, block tables" — which both missed modules and named two the CPU gate
   does cover.

   **The trigger file errs in both directions, so do not cite it as a floor.** Toward
   *firing*: an indented import in a CPU-gate test that does run is not credited, so its
   module can be listed although the CPU gate reaches it. Toward *silence*: imports are read
   as text and not resolved as a graph, so a module reached only transitively is invisible.
   A path **absent** from the file is not a claim that the CPU gate covers it, and a path
   **present** is not proof that it does not. `16`'s measured test and lint baselines say
   which of the two mistakes to prefer — running the GPU gate when in doubt is never the wrong one — and the asymmetry
   above is that preference written down. Cite it that way wherever it is cited.

`16` states the same rule as the CPU gate, under its measured test and lint
baselines; the two must be amended together.

**Baseline caveat.** Take each gate's *current* pass/fail state as the baseline before the
first Compass commit, and record it with the tree, container and versions it was measured on
— the GPU baseline above is a standing example of what an unrecorded torch/ROCm version
costs. A pre-existing failure attributed to Compass costs a day; this has already happened
once on this codebase with a lint baseline.

---

## D44. Three separable results, never one number

### The finding this exists to respect

The prior effort reached, on one run: **prefill seconds within 1.0%, decode within 1.1%,
run length within 1.0% — and median TTFT wrong by 90%.**

> *"Aggregate cost accuracy does not bound schedule accuracy when the scheduler has a
> discontinuity in it."*

TTFT there was decided by two comparisons with **1.5 s and 1.2 s of slack**. Prefill-first
means a decode window opens only in the gap between one request's last prefill chunk and
the next request's arrival; the simulated run reached the same point 3.9 s later, both
margins went negative, both windows closed, and ten requests got a first token at 271.6 s
instead of 213.1 and 231.2.

### Decision

**Three results, reported side by side, always:**

| Result | Question | Measured on |
|---|---|---|
| **cost accuracy** | is a step priced correctly? | the **real** run's own step sequence |
| **schedule agreement** | does the engine do the same things? | both step tables |
| **end-to-end** | TTFT / TPOT / throughput | the engine's own readings |

And the standing prohibition:

> **Aggregate latency is the one number this benchmark must never be judged on.** It would
> have called the first cc-traces pilot a success at −5.0% and the second a regression at
> −48.4%, when the second was the more truthful model.

That −5.0% was **+52% TTFT cancelling −30% decode**. Compensating errors inside an
aggregate have happened here at least six times.

---

## D45. Noise-floor first, and admissibility on stability

### Problem

Every schedule metric needs a tolerance, and an arbitrary one is indefensible. Two *real*
runs do not agree exactly either — so the question is not "how close must simulation be"
but "how close is real to itself".

### Decision

**The real-vs-real spread is the tolerance. Measure it; do not assume it.**

```
  1. run the REAL side N>=3 times, SPACED (not back to back)
  2. metric(real_i, real_j) for all pairs        -> the NOISE FLOOR
  3. metric(sim, real_i) for each i              -> the RESULT
  4. GATE: the result lies inside the noise floor
```

Self-calibrating per cell, and it makes an ungradeable cell visible instead of passed or
failed: **if a cell's real-vs-real spread swamps the metric's acceptance target — 10%, or
15% for TTFT (`README.md`) — that cell demonstrates nothing** for that metric and must be
reported as such.

**Repeats must be spaced or interleaved.** Consecutive repeats reported **−2.2% ± 0.1**
where five separated runs of the same command spanned **−6.1 / −14.0 / −14.7 / −14.4 /
−0.5%, mean −9.9 ± 6.4 — a standard deviation larger than the mean**. *"A tight sd from
consecutive repeats is a lower bound and not a measurement."*

### What the noise floor looked like before, and why it may not hold

| | spread |
|---|---|
| 27B, 4 real runs: streak structure | **identical** (36, 6, 42, 7, 15), breaks at the same two places, margins varying by at most **0.1 s** |
| 27B, 4 real runs: TTFT | 27.54 / 27.57 / 27.61 / 27.62 s — **0%** |
| 27B, 4 real runs: latency | 74.50–74.89 s — **1%** |
| 0.6B, 5 real runs: TTFT | 3.55–3.89 s — **9%** |

The conclusion then was *"the real machine is not on the knife edge; only the simulator
is."* **That was 20 requests from one session under stated arrivals.** Under closed-loop
replay at 256 clients, request *k+1* arrives at `finish(k) + delay`, so step-time jitter
feeds back into arrival times and *which* requests coexist depends on arrival ordering
across independent sessions. Mitigating: within-session inter-arrival p50 is **5.61 s** and
`think_time` p50 is **1.17 s**, against ~1% latency jitter. But that is an argument, not a
measurement, and this protocol replaces it with one.

### A metric is admissible if it is stable

**Stable** — small real-vs-real spread. Otherwise it cannot discriminate, and the cell
reports it **ungradeable** as above, not silently dropped.

### Sensitivity is deferred

A metric that does not move under a known perturbation cannot grade a cost model either.
The control that tested it, a second simulated run per cell at **×0.97** of the prefill
price, costs more than it returns at this stage, so grading does not run it; it is rebuilt
when a need appears (`12` T101). What it measured, re-pricing prefill and re-simulating:

| prefill price | TTFT median | prefill streaks | longest |
|---|---|---|---|
| real | 27.63 s | 5 | 42 |
| ×1.00 | 52.40 s | 6 | 63 |
| **×0.97** | **37.31 s** | **8** | **42** |
| ×1.03 | 54.33 s | 6 | 63 |

At ×0.97 the 63-chunk streak splits back into the real run's exact **42 + 7 + 15**,
breaking where the real run breaks (213.7 vs 213.1 s; 230.6 vs 231.2 s).

---

## D45.1. Overlap: a simulated point lies on the real curve

Owner ruling on [#3257](https://github.com/jgong5/ATOM/issues/3257), 2026-11-12, for the
M3-Agentic stage (`16` D95.1), whose exit is a simulated curve that lies on the real one.

**Revised 2026-11-14 by the owner's ruling on
[#3423](https://github.com/jgong5/ATOM/issues/3423):** the DSv41-DPEP stage (`16` D95.2)
grades its points by this criterion on both its backends, the step linear law and the step
grid. Its arms offload nothing, so the CPU hit rate does not apply.

### Decision

**At every point, each metric's simulated value lies inside the real rounds' min-to-max
band, or within a stated distance of their mean:**

| Metric | Distance from the real rounds' mean |
|---|---|
| throughput per GPU, p90 interactivity, median TPOT | 5% |
| p90 TTFT | 10% |
| GPU hit rate, CPU hit rate | 2 percentage points |

- **The real curve** is this branch's ATOM on gpu-40, three spaced rounds per point (D45),
  not InferenceX's published values. A point is one arm at one concurrency, and its
  simulated value is one run (D50, *Repeats*).
- **The metrics are InferenceX's**, as its agentic results code computes them at the
  submission's commit
  ([`request_metrics.py`](https://github.com/SemiAnalysisAI/InferenceX/blob/4b94f096b74191b8af6b7c89e50e0b6bc69f7aba/inferencex-e2e/infx/results/agentic/request_metrics.py));
  #3264 computes them from client exports and draws both curves on InferenceX's axes.
- **The hit rates** are its ATOM adapter's
  ([`backends/atom.py`](https://github.com/SemiAnalysisAI/InferenceX/blob/4b94f096b74191b8af6b7c89e50e0b6bc69f7aba/inferencex-e2e/infx/results/agentic/backends/atom.py)):
  the changes across aiperf's profiling window of `atom:prefix_cache_cached_tokens` (GPU) and
  `atom:lmcache_loaded_tokens` (CPU), each over that of `atom:prefix_cache_full_tokens`. A
  simulated run's counters are ATOM's own, kept by its real prefix cache and the
  connector's real scheduler half (`03` D13.1).
- **A simulated run's hit rates come from its own counters**, not from aiperf's scrape
  (owner ruling on [#3326](https://github.com/jgong5/ATOM/issues/3326), 2026-11-13). Each
  engine records `cached_tokens`, `full_tokens` and `loaded_tokens` on its clock after
  every step that changed one, into the client run's summary (#3347), and `validate
  --curves` takes their change, summed over engines, from each one's sample in force
  when the client's first request, warmup's included, was sent to its last. Warmup's
  admissions count because they do on the real side: aiperf's export of a real
  `--agentx` run starts its profiling window at the scrape before warmup (owner ruling
  on [#3326](https://github.com/jgong5/ATOM/issues/3326), 2026-11-13, option (a)).
  aiperf stamps that send on the Compass clock plus an epoch,
  `atom/compass/carriers.py::EPOCH_NS`, which the harness and `validate` share. A real
  run keeps aiperf's scrape (#3332). Residuals, stated per point:
  - a real edge is a snapshot up to about 2 s old (one engine push plus one exporter
    refresh), so the admissions of those 2 s at each edge fall on the other side;
  - a real server renders a scrape about every 400 ms, which a simulated one never does,
    and the TTFT and TPOT rows compare across that load.
- **A point passes when every metric does.** For the stage's cells this is D45's gate made
  concrete: the band is the real spread at that point, and the distance keeps a narrow
  band from failing a value near the mean. The verdict prints each band beside its pass,
  so a pass on a band wider than its distance shows, as D45 asks of a spread that swamps
  its target.

### Open issues

- ~~A simulated run's client export carries no server metrics: `CompassAgenticReplay`
  refuses aiperf's scrape (`06` D35.1). #3264, which reads a real run's hit rates from
  that export, needs the simulated run's counters across the same window from
  elsewhere.~~ Settled by #3326: from its engines' own counters, above.

---

## D46. Three metric families, ordered by robustness

An extensible registry. Each metric states a **family**, an **extractor** (step table →
value) and a **comparator** (value, value → distance). Admission is measured by D45's
stability test, not asserted. New metrics are expected; the families and the admission
procedure are the stable part.

### Family 1 — counting invariants. Preemptions and prefill tokens grade a cell, each against the real runs' spread; every other count is reported, not gated.

| Metric | Prior observation |
|---|---|
| prefill step count | 106 on both sides |
| decode step count | 4,346 vs 4,333 |
| total decode tokens | 1 past a 534 real spread on #742's cell (#774) |
| total prefill tokens | a cc-traces run issues a turn only after the previous one returns and none after its cutoff, so which turns fall inside moves with end-to-end time; on a hybrid model a prefix hit also stops at a state checkpoint that arrival order decides (#896). Ruled 2026-10-13 (#897). |
| preemption count | `spread 0; result 0 ...`, `exact`, on every cell graded so far (#1474 at c=4, #1681 at c=1) |
| prefill streak count | 58 against 59 on every real run of #742's cell (#774) |
| requests admitted / completed | — |

The graded counts are the set `GATED_COUNTS` holds in `atom/compass/validate/__main__.py`:
`preemptions` and `prefill tokens`. Each is graded against the real runs' own spread, the
largest distance between any two real runs (`_grade` in `atom/compass/validate/runs.py`):
`exact` when the simulated value equals every real run's, `inside the real spread` when its
distance from each is at most the spread, else `outside`. While the real runs agree, the
spread is 0 and the grade is an exact match.

A preemption needs the KV pool to run out, and which requests share the pool at a step
moves with timing, so at a concurrency that fills the pool the real runs may disagree;
their spread is then the tolerance.

Total prefill tokens is graded over the requests both runs issued, against the real
runs' own spread; a turn only one run issued is reported, not gated (#897).

Every other count (prefill steps, decode steps, decode tokens, prefill streaks, requests
completed) is reported with its verdict marked `not gated`, with no relative floor (ruled
2026-10-11, #743). A discrete count's real spread is often 0, so one merged prefill streak
or one request crossing the cutoff reads `outside`; TTFT, TPOT, throughput and the step
distributions still grade the schedule.

### Family 2 — distributional. The family to weight most.

Compare **histograms**, never step-*k*-to-step-*k*: batch-width distribution,
scheduled-token distribution, per-step context-length distribution, cached-fraction
distribution. Graded by a distance (KS or Wasserstein) against the real-vs-real distance
for the same quantity.

Two reasons this family carries the most weight:

1. **It sidesteps alignment drift entirely** — no step has to correspond to a step, which
   is exactly the failure mode a per-step alignment rate suffers from. A per-step rate is
   dominated by long uniform decode runs, so it reads ~99% while the handful of steps that
   decide TTFT all disagree.
2. **The batch-width histogram is literally what determines throughput**, so it is
   meaningful rather than merely computable.

### Family 3 — event timing. Most diagnostic, least robust.

Structural events — prefill streak boundaries, admission points, preemptions — matched in
order, reporting the offset distribution of matched boundaries. Graded against the
real-vs-real offsets, which on the 27B were **0.1 s**.

### What does not need measuring

Scheduler **policy** agreement. **0 of 4,378 real decode steps and 0 of 4,621 simulated
ones** took a decode step while an arrived request still owed prefill. *"There is no
scheduling disagreement to find."* Keep the decision-record diff as a **regression guard**,
not a discriminator.

### Open issues

- The distance function for family 2 is unchosen (KS vs Wasserstein vs something
  workload-aware).
- Family 3's "structural event" needs a definition that survives past prefill-first
  scheduling; streaks may be an artefact of that policy.

---

## D47. Cost accuracy, on a fixed real step sequence

### Method

Apply the cost model to the **real** run's own steps. A within-run comparison that
separates cost error from schedule error by construction. *"Use the real sequence to assess
cost predictions first; use controlled durations to assess the scheduler separately."*

### Reporting rule: never the total alone

The tool reports **three numbers side by side** — on totals, holding out the largest single
contributor, and the median per step:

```
prefill  106 steps   real 235.56 s       priced 228.20 s
  on totals                 -3.13 %
  holding out step 0        -0.27 %      <- the unmodelled cold start
  median per step           -0.09 %

decode  4346 steps   real  73.17 s       priced  73.10 s
  on totals                 -0.09 %
  holding out step 148      -0.07 %
  median per step           +0.09 %
```

One step moved the prefill total by **3.0 points**. *The total was describing that step,
not the model.*

### The sign trap, and why the running sum is what matters

Prefill priced against a real run's own steps came to **+0.10% overall** but **+3.06%
excluding step 0** — a single cold-start error of **−6.75 s** almost exactly offsetting
**+6.99 s** spread over the other 105 chunks.

> *"The scheduler never sees the total. It sees the running sum, which is 3% high from the
> second step onward and never gets the 6.75 s back."*

So cost accuracy must be reported **with outliers held out**, and the cold start priced or
excluded deliberately rather than left to cancel a real bias.

### What is graded

**The owner's [ruling on #2011](https://github.com/jgong5/ATOM/issues/2011#issuecomment-6365512377), 2026-10-23.** The graded figures
hold every answered step whose priced rank has no declared term, at every backend: a step
linear law step outside its held-out hull, a step-grid step outside its residual's held-out hull and
an op-graph step with an unvalidated leaf are graded with the validated ones, and #627's 5%
gate applies to all of them. It replaces #627's [ruling 3](https://github.com/jgong5/ATOM/issues/627#issuecomment-6096543740) exemption of
out-of-hull steps from that gate. Beside the graded figures, not gated, are the same three
numbers over the validated steps and over the unvalidated ones. A step with a declared term
is reported apart and enters no graded figure; a draft is grouped by its draft terms the
same way. A real run measures every step, so none is left out, and no validated share
refuses or makes a coverage report (D50.1).

---

## D48. Memory: per term, never as a sum

### The rule

A summed check reported **+13.8%**. It was three errors, two of which cancelled: weights
over-counted by +0.280 GB (a tied head never resident), activations compared at the wrong
shape (−0.015 GB), and −0.084 GB of *"a resident term nobody had noticed was there at
all"*. **The largest single error was 25% of a term and the sum said 13.8%.**

`peak_torch` was consequently split at source into three non-subtractive readings —
`parameter_bytes`, `weights_torch`, `current_torch` — so a sum can never hide a term again.

Validation costs **no GPU time**: every hardware run already prints the real breakdown.

### The decision the byte error exists to produce

| | modelled | real | error |
|---|---|---|---|
| 0.6B TP=1 | 96,033 | 96,051 | **−0.02%** |
| 0.6B TP=2 | 183,709 | 183,745 | **−0.02%** |
| 0.6B TP=4 | 367,614 | 367,364 | **+0.07%** |
| 27B TP=2 | 37,825 | 37,858 | **−0.09%** |

TP=1 and TP=2 land **under**, which is the safe direction. TP=4's +250 blocks is
contamination — the calibration takes the minimum `non_torch` across ranks and the compared
run had 144 MiB more on rank 0. **+0.07% is inside the contamination band and its sign
carries no information.**

### The gate that actually matters

> **The gate is not the byte error, it is whether the top-1 configuration choice survives.
> A byte error of a few percent that never changes which configuration wins is a better
> outcome than a tighter one that does.**

---

## D49. Measurement hygiene, as refusals

Each of these voided real percentages before.

1. **Never mix profiled and unprofiled numbers.** Being profiled costs ~**0.7–1.05 µs per
   kernel** — **8.1% of a 27B decode step** (951 kernels, +1.002 ms) and 8.5% on the 0.6B;
   a profiled run is ~16% slower end to end (TPOT 3.619 vs 3.115 ms). *The cost model is
   validated against the measure table (CUDA events, no profiler). A profile is for
   attribution within a step and never for an absolute.*
2. **Never mix machines.** The same unprofiled 27B TP=4 decode step is **9.774 ms on one
   box and 12.365 ms on another — 26%**, larger than the difference between TP=4 and TP=8
   on one box.
3. **Read the spread before the mean**, and report an interval or report nothing. A
   difference smaller than ~5% needs repeats before it means anything.
4. **Any residual below about 2% is quoting the instrument.** Pricing repeatability across
   two back-to-back runs of one graph: summed **0.96%**, median per signature **1.18%**,
   **p90 32%**.
5. **Check the machine before *and* after, not only before.** Three of the last five prior
   pilot attempts were lost or degraded by other tenants — two refused to start with a
   negative KV budget at 141 GB of neighbour, one ran **64% slow**. A check that only runs
   first cannot see a tenant that arrived mid-run.
6. **Coverage is a hull, not a bounding box**, and **leave-one-out does not validate a
   family**. Both are doc `09` D58/D59 — the geometry of coverage and the choice of a
   functional form are fitting questions and are argued there, with the measurements.
   Named here because a validation run applies both: a step outside the hull is priced
   `estimated`, unvalidated, graded with the rest and also reported apart (D47), not refused, and a law whose family was
   chosen by LOO alone is not admissible evidence. An op-level leaf is not extrapolated:
   with no same-kernel bracket it is priced by its analytical law, counted in D50.3's
   fallback share (`09` D60; revised 2026-10-18, #1489).
7. **A speculative acceptance cell whose simulated run assumes an acceptance its real run
   did not run under is not acceptance evidence.** It is exploration. An acceptance cell's
   two runs take one acceptance: M2's MTP cells feed the *measured* per-position
   distribution of the paired real run to the simulated one, and stage 4's cells state the
   same acceptance length on both (`14` D84, *Milestone placement*); the run summary
   reports the acceptance input's method.

---

## D50.1. What a refusal does to a run

### Problem

Several documents emit refusals — an unpriced leaf, a missing runtime constant, an
unmatched tokenizer, a shape no graph holds with lazy trace off, a refused control command — and
none of them says what happens next. Abort the run? Continue and mark the step? And which
declines are refusals at all, when a later source or the analytical fallback can still answer?
The answer changes what a result *is*, so it belongs here rather than in any one of them.

### Options

| | abort on first refusal | mark and continue | continue, exclude from grading |
|---|---|---|---|
| Bring-up usability | **poor** — one unforeseen shape kills a 300 s run | good | good |
| Diagnostic value | names one refusal | **names all of them, with counts** | names all of them |
| Risk of a partial result being read as complete | none | **real** | real |
| Schedule fidelity | n/a | a refused step charges less than it ran, so the schedule after it is not the real one | same |

### Decision

**A step is refused only when some term is still unanswered after method fallback. Each
unanswered term costs 0 s, a step the cost backend refuses charges no device time, its
answered terms included, and the run continues; any refusal makes the run a coverage
report** (owner ruling on
[#765](https://github.com/jgong5/ATOM/pull/765#issuecomment-6104630073), 2026-10-11, in
the terms of [#952](https://github.com/jgong5/ATOM/issues/952); its cost under host laws,
owner ruling on [#2294](https://github.com/jgong5/ATOM/pull/2294#issuecomment-6430137755),
2026-10-26). Concretely:

1. **Refused means some term is still unanswered after method fallback**, and the
   reasons are listed per term. A source that declines while a later one answers is a
   fall-through, not a refusal, and the term carries the provenance of the source that
   answered, every declined one listed before it. An answer of any method is not a
   refusal either: `analytical` (the analytical fallback, where the run has one),
   `declared`, or `estimated` and unvalidated (outside the hull, `09` D58). Each
   unanswered term costs 0 s. A step the cost backend refuses charges no device time, its
   answered terms included, and still charges the host segments it has laws for; a
   forward the host laws refuse keeps its device time and charges each segment it lacks
   at 0 s. The run continues, and the step is not skipped, since ATOM's scheduler has
   already applied the batch.
2. **The run artifact carries the refused count and the distinct reasons with counts,
   and reports the priced seconds by method apart from them**: analytical, declared,
   measured, estimated and unvalidated, each with its step count and share of predicted
   seconds (`seconds_by_method` in the run summary, grouped as
   `backends/cost.py::GROUPS`). Declared and analytical seconds are reported and not
   gated. Refusals carry no seconds: an unanswered term has none, and a step the cost
   backend refuses adds none for its answered terms either. Each assumed treatment
   the steps were priced under (`09` D61) is listed with its step count (`treatments`
   in the run summary); it is a property of the query and changes no term's method.
3. **Any refusal, of any source, makes the run a coverage report** (`coverage_report` in
   the run summary, `01` D3.5), not acceptance evidence. It names exactly what to
   measure next. There is no threshold. No answered step invalidates a run, whatever its
   method or share, and no validated share does: an unvalidated step is graded (D47).
4. **`compass run --on-refusal abort` exists** (`13` D80) for the case where a refusal is a
   bug being chased. It stops the run at the first refusal, and the run summary is still
   written. It is not the default.

**Why not abort by default.** Refusals are the design's main *diagnostic* output — the
toolchain is built so that a refusal tells you what to measure (`07` D37). Aborting makes
that one refusal per run instead of a complete list, which turns a single coverage gap
into as many iterations as there are gaps.

**Why any refusal makes a coverage report, with no threshold.** A refused step charges
less than it ran, each unanswered term 0 s and, when the cost backend refuses, no device
time at all, so a run with refusals understates its time by an amount nothing measured; a
threshold on refused seconds would gate on a number that is zero by construction.
Steps answered by any method are priced, so their shares of seconds are real, and each
method is reported apart so none reads as measured. At step level the roofline answers
under the step grid, which always composes it below the grid (`17` D102), or in a run
whose run file composes it (`step_roofline`, `13` D80); at op level the analytical
fallback is always on. Either way its share sits beside the verdict, so it
cannot become a silent fallback — the exact failure the *refuse rather than guess*
principle exists to prevent. No cap on that share: an analytical law is expected to differ
from the hardware, and no fraction of seconds says by how much; the cell's error against
the real runs does.

---

## D50. Registration and the cell matrix

### Registration

Everything is frozen **before** evaluation and hashed into the artifact: dataset version,
scope, request identities and order, token lengths, arrival pacing, the session split, the
machine spec, every artifact fingerprint, and the gate states of D43.

**The case set may never shrink after errors are seen.** And a development workload may
never be called held-out: the prior pilot corpus was iterated against during development,
so it could not be — *"the held-out axis the user actually wants is configuration."*

### The cell matrix

**Revised for `16` D95.** The cells are the configurations ATOM's nightly runs define, not
widths chosen to span what calibration did not see: M2 is graded at the widths those
configurations run, so width transfer (T21) is not on the acceptance path. The nightly runs
define the configurations, never the real side, which this project runs itself (`16`
P0b.3). The sets, each driven by cc-traces:

| Set | Model and hardware | Configurations | Client counts |
|---|---|---|---|
| **Stage 2**, M2's first gate | Qwen3.8-27B on MI308X | TP1, aggregated | 1, 4, 16; 64 and 256 dropped on a real-side limit (below) |
| **M2** | DeepSeek-V4-Pro, 1P+1D on the MI355X pair | the four nightly configurations of [`recipes/mesh/DeepSeek-V4.md`](../../../recipes/mesh/DeepSeek-V4.md) as written, expert parallelism off: TP, DPA, TP MTP3, DPA MTP1 | each configuration's benchmark concurrencies in that recipe |
| **Stage 4**, the last step of v1 | DeepSeek-V4.1-Flash on MI455, one 4-card node per cell | TP4 DSpark5, aggregated: A with whole-expert EP4, B with the routed experts sharded across TP | 1, 4, 16, 64, 256 on traces 0 to 255; traces 256 to 392 calibrate |
| **M3-Agentic** (`16` D95.1) | MiniMax-M3 MXFP4 on MI355X, mi355-gpu-40 | the arms of ATOM's AgentX submission, as [#3256](https://github.com/jgong5/ATOM/issues/3256) states them, EAGLE3 in each | each arm's concurrencies there, graded at every point by D45.1 |
| **DSv41-DPEP** (`16` D95.2) | DeepSeek-V4.1-Flash on MI355X, mi355-gpu-40 | the DP points of ATOM's AgentX submission, as [#3423](https://github.com/jgong5/ATOM/issues/3423) states them: DTP2 and DEP2, DSpark5 in each | 64; 128 and 256; graded at every point by D45.1 |
| **Adoption showcase** (`19` D117), after v1 | MiniMax-M3 MXFP4 on MI355X, crsuse2-m2m-v3-005 and -013 | the configuration `compass advice` recommends and the runner-up, registered before their real runs | the recommended point's concurrency, each cell graded by D44 and their real order compared with the simulated one; each point's D45.1 verdict reported beside its grade, not gated |

M2's flags and concurrencies are the recipe's; this document does not copy them. Stage 4's
cells and flags are the owner's ([#2138](https://github.com/jgong5/ATOM/issues/2138)),
stated in `16` *Stage 4*; each is smoke-tested on MI355X and graded only on MI455.
**M2's EP8 step** adds the two DPA configurations re-run with `--enable-expert-parallel`
(`16` W4.11), graded the same way, and joins them to the ranking gate below. The aggregated DPA+TBO
variant in `.github/benchmark/models.json` is not a cell: D95 grades M2 on MI355X at its
P/D configurations only. Stage 4's cells are aggregated because DeepSeek-V4.1 serves no
P/D ([#2347](https://github.com/jgong5/ATOM/issues/2347)).

Stage 2 was registered at 1, 4, 16, 64 and 256 and now runs 1, 4 and 16, in calibration
and grading. The case set shrank on a real-side limit, not on a simulated error: at 64 and
256, aiperf's own warmup of the cc-traces sessions cannot finish within a capture's window
on that model and machine, so a real capture there ends in its warmup, without a client run, and the
owner dropped both as not a sustainable configuration
([study](https://github.com/jgong5/ATOM/issues/1590#issuecomment-6273433338),
[ruling](https://github.com/jgong5/ATOM/issues/1590#issuecomment-6281930268)).

Client count means **agent session trees**, not requests; in-flight exceeds it during
fan-out. Each cell is one `aiperf profile` invocation — the scenario rejects
comma-separated sweeps.

**One corpus limit to design around:** only **175 of 393** sessions contain any subagent
and only **144** offer a multi-request episode containing a descendant. A 256-client cell
requiring genuine fan-out in every root is not constructible without reusing sessions, and
the recipe's largest DPA concurrency exceeds the corpus's sessions, so the cells at that
concurrency reuse sessions whatever they require. Whatever is done there must be stated,
not discovered (T27).

**A cell moved to a machine its records never ran on**, its host CPU, its GPU or both
changed, is calibrated again there by its model's own method and graded at three of its old
machine's client counts, the lowest, the median and the highest, registered by rule before
the new machine's real runs, at the old cell's bar; a miss grades it at the full set
(D121).

### The ranking gate

T28 asked whether ranking becomes an explicit gate; for M2 it does. The prior effort
called it the gate that matters, and D48 already makes the top-1 choice the memory gate.
Over M2's cells, for each end-to-end metric of D44 separately — throughput, TPOT, TTFT,
never a combination of them:

1. **The same best configuration as hardware at each concurrency.** Among the
   configurations run at one client count, the simulated best is the real best. Where the
   real best and runner-up differ by less than their real-vs-real spread (D45), that client
   count has no determined best and is reported ungradeable, not passed.
2. **Rank correlation across all cells.** Spearman's ρ between simulated and real values
   over every cell must pass two tests together: ρ ≥ 0.9, and, graded as D45 grades any
   metric, ρ inside the spread of the same ρ taken real-vs-real. A wide real-vs-real spread
   never admits a ρ under 0.9. Client count alone orders much of a matrix spanning one to
   hundreds of clients, so ρ is the weaker check of the two.

Every configuration one ranking orders is simulated at one tree, which the ranking's
registration names: two trees are two simulators, and between `ef8d20ed5` and `2aa7f8477`
#3399 cut a padded DP decode's MoE term from 7.53 to 3.94 ms, DPA's price alone. A run
simulated at another tree is simulated again at that one before it is ranked
([ruling on #3179](https://github.com/jgong5/ATOM/issues/3179#issuecomment-6887067640)).
A configuration simulated at a tree that differs from the named one only in how `deploy.sh`
builds a run file counts as simulated at the named one when every other configuration's run
file builds at the differing tree to its registered hash, so one simulator prices them all
([ruling on #3179](https://github.com/jgong5/ATOM/issues/3179#issuecomment-6965210050)).
A configuration simulated at a tree whose pricing code differs from the named one's counts as
simulated at the named one too when every step of each of its ranked runs replays through the
named tree's pricing to the same terms, so one simulator prices them all; a run whose replay
differs in any line is void, and its cell is simulated again at the named tree
([ruling on #1499](https://github.com/jgong5/ATOM/issues/1499#issuecomment-6970448413)).

Stage 2 runs one configuration, so it has no ranking to grade; it is graded by D44's
results alone. Stage 4 has no ranking gate either, by the owner's ruling on #2138: each
MI455 cell is graded by D44's results and by the speed floor of `README.md`, faster than
real, with 5× reported. The adoption showcase has none either: it compares the order of its
two configurations by throughput per GPU, an order inside their real spread reported
undetermined (`19` D117).

### The DP cells

The owner's DP ruling of 2026-10-01
([#470](https://github.com/jgong5/ATOM/issues/470#issuecomment-5933154215)) puts DP
acceptance on DeepSeek-V4-Pro's DP-attention configurations on MI355X and no other model;
D95 narrows those to the recipe's DPA and DPA MTP1 configurations above. Each is judged by
cc-traces e2e and by the per-step error spread (D47), never by a total. TBO under DP (#531)
and op-level pricing for V4-Pro are prerequisites, so neither cell is acceptance evidence
before both exist.

The mechanism tests run device-free on a CPU fake-model DP2: with no host time both
output ranks report the same step seconds, equal to the larger of the two; with host
time two members share the later device end and each returns at its own release; an
idle rank's dummy batch is priced and enters the `max`; the batch view refuses a DP run that states no `num_tokens_across_dp`
(#470); and the CA refuses members whose call counts differ (#528).

### Repeats

The simulator is **deterministic by construction** under doc 01 D3 (Clock Authority, ties
broken by LP id) — so: **one simulated run plus an asserted reproducibility test**, and
N≥3 **spaced** real runs per cell to establish the noise floor.

---

## D50.2. A projection is sound, not graded

### Problem

M2's MI455 projection (`16` D95) had no real side when stage 3c made it. D45's tolerance
had no real-vs-real spread to measure and D44's results had nothing to compare against, so
any error bar quoted on the projection would have been invented. Stage 4 gives MI455 a real
side (`16` *Stage 4*): its own runs are graded by D44 in D50's stage-4 cells, and the
projection stays frozen as stage 3c delivered it.

### Decision

**Revised 2026-10-17 by the owner's ruling on
[#1392](https://github.com/jgong5/ATOM/issues/1392), 2026-10-25 and 2026-10-27 by the
owner's rulings on [#2138](https://github.com/jgong5/ATOM/issues/2138), and 2026-10-28 by
the ruling on [#2141](https://github.com/jgong5/ATOM/issues/2141).** **The projection is
held to the checks below instead of an error bar.** A projection that fails item 1 or
2, or ships without item 3's measurement, is not M2's result.

1. **On every measured step, at both granularities, analytical is at most measured.** The
   step-level and op-level projections of `10` D64 price each step at the attainable peaks
   probed on the device that ran it, composed by the joins of
   [topic 10](10_analytical_laws.md#d64-the-attainable-peak-roofline-at-step-and-op-level).
   Applied as D47 applies cost accuracy, on the real runs' own unprofiled steps (D49), the
   stage-2 MI308X record, the stage-3 MI355X records and the stage-4 MI455 records: no
   step's analytical price may exceed its measured time. One that does is a defect in an
   extractor, a join or the spec, reported with its op kind or module; it is a bound, not a
   statistic, so none is tolerated. Beside it, not gated: the measured-over-analytical
   report of `10` D68.
2. **Every MI455 input is sourced or marked assumed.** A machine-spec field's origin is
   recorded per field across save, `MachineSpec.origin()` (`05` D26); which fields
   are assumed is rule 5 of `05` D25's schema rules. MI455 has two specs
   ([#2141](https://github.com/jgong5/ATOM/issues/2141)): the A0 sample node's attainable
   peaks are probed there, a value not probed staying assumed; the B0 performance
   machines' are MI455X's datasheet times the ratios probed on MI355X, assumed, as the
   frozen projection's are (`10` D69), until a B0 node is probed
   ([#2438](https://github.com/jgong5/ATOM/issues/2438)). What the A0 node measures keys
   to A0, never to B0. A projection artifact lists the assumed fields it reads, and a term
   that reads one is declared. A field no fragment supplies is refused (principle 6).
3. **The method's error is measured where both sides exist.** On MI455, the same stage-4
   records are bounded by item 1 twice, at the frozen projection's spec and at the spec
   probed on the A0 node, and measured over analytical is reported at each, per cell and
   level, not gated: the difference is the error of the carried peaks on MI455's A0
   samples, A0's missing compute units included (`16` *Stage 4*), taken on
   DeepSeek-V4.1-Flash, the model stage 4 runs, rather than the V4-Pro the projection
   priced. Before MI455 ran, the same method, an MI355X spec carried from MI308X's probed ratios as
   MI455's was carried from MI355X's, projected Qwen3.8-27B onto MI355X and was reported
   against real MI355X runs by item 1's reports, not gated. That error stays quoted with
   the frozen projection. It estimates the method, not MI455: it is taken on another model
   and another device pair, because DeepSeek-V4-Pro's FP4 experts do not run on gfx942.

**Reported, not gated:** configuration ranking, top-1 and top-3, over M2's four P/D cells
(`10` D67.1). Where a claim from the frozen projection about MI455 can be a ranking rather
than an absolute, prefer the ranking (`10` D69). Stage 4 reports no ranking. `16` *Wave 5*
carries the projection, and `16` *Stage 4* the MI455 records.

---

## D50.3. The op-level empirical backend is graded as the step-level ones are

### Problem

The op-level backend prices each leaf from measurements on the device (`07` D38) and
composes the step by the IR's joins, with no residual. A composed step can be wrong in
ways a step-level fit absorbs, so its grade needs the reports that say where its error
sits.

### Decision

**Owner's ruling on [#1489](https://github.com/jgong5/ATOM/issues/1489), 2026-10-18.**
**Graded by this protocol as the step-level backends are, on the same real runs:** D44's
three results inside D45's tolerance, D47's cost accuracy on the real runs' own steps (an
op-graph step with an unvalidated leaf graded with the rest), and
D50's cells. Qwen3.8-27B TP1 on MI308X is graded on
[#974](https://github.com/jgong5/ATOM/issues/974)'s real runs, then DeepSeek-V4-Pro's four
nightly configurations on MI355X and the DPA two at EP8, with D50's ranking gate. A refused
step is D50.1's. Faster than real is gated; 5× is reported (D51).

**Reported beside the grade, not gated:**

1. the analytical fallback's share of priced seconds, per phase (D50.1);
2. the per-step gap of the composed step over its measured one, per phase and op kind, on
   the real runs' unprofiled steps (D49);
3. the step-level backend's D47 table on the same steps, beside it;
4. `measure ops`'s warm-over-cold ratio, per op kind (`07` D38).

`16` *Stage 3d* carries it.

---

## D51. Simulation speed

### What was measured before

| workload | real | simulated | ratio |
|---|---|---|---|
| 64 requests, Poisson 8/s, 0.6B TP1 | 9,426 ms | 639 ms | **14.8×** |
| cc-traces, 20 requests, 27B TP4 | 309 s | 3 s | **~103×** |
| **saturated, 300 requests, 0.6B** | **36 s** | **122 s** | **0.30× — slower** |

The discrete-event jump only pays when there is idle to skip. Partly explained by the
arrival barrier spinning **89,336 scheduling ticks** before the first step — machinery doc
01 D8 removes.

### Rules

- **Measure a saturated cell early**, before the architecture is load-bearing. The
  ≥5× target is negotiable; *faster than real* is not.
- **Account cold costs once.** Factory build is 9.5–11 s; first `graph_for` on a new shape
  is 0.27 s. Journal them rather than folding them into a per-step average.
- **Beware the cold-loop artefact** — an average over a loop whose first iteration is a
  cache miss reads **3–7× high**. Measure a second, warm loop.
- Report the simulator's own CPU cost per step alongside the ratio. Previously **4.3 ms**
  per step with the allocation carried in the cache key, against a 32.7 ms modelled step.

---

## D52. What invalidates a run

Fail closed. Each of these has a prior incident behind it.

| Condition | Why |
|---|---|
| **machine contamination** before or after | a tenant compute-bound in 0.7 GB was caught by a health check and would have passed any free-memory test |
| a **`--measure` flag** on an acceptance run | the instrument changes what it measures — ~11 ms of TTFT on the 27B |
| an **artifact fingerprint mismatch** | doc 07 D43 |
| a **gate state** in the artifact disagreeing with the stated configuration | *"a dead gate is worse than no gate"* — a `PRICE_KERNELS` gate read `WORLD_SIZE`, which the engine never sets, so it was false in every worker and the proof was in the artifact: breakdowns present for 164 of 237 entries |
| **saturation** where scheduling fidelity is being claimed | see below |
| a real run whose `run.json` names **`aiter_jit_builds`**: grading refuses it whole | a stall delays every request after it, so the error is no longer the simulator's ([#3817 Ruling](https://github.com/jgong5/ATOM/pull/3817#issuecomment-7025229005)) |
| a real record whose `run.json` names **`aiter_jit_builds`** and does not time them (`jit_compiles` and `clock_ns`), or whose timed compiles overlap more of a rank's forwards than `step_labels.JIT_BOUND`: the fits and `validate.cost` refuse the whole record. Under the bound they cut each rank's steps that overlap a compile, whole, and take no host label from a forward whose host segments overlap one ([#3739](https://github.com/jgong5/ATOM/issues/3739)) | a step may have waited on the compile: about 60 s for an aiter module build, 53.6 s and 56.4 s for a fresh container's first two prefills under Inductor ([#1319](https://github.com/jgong5/ATOM/issues/1319)) |
| any **refusal**, of any source | the run is a coverage report (D50.1); name every reason |

### Saturation deserves its own note

**Scheduling fidelity is unobservable on a saturated workload.** Every loaded prior
experiment ran at essentially 100% utilisation, *"where the queue term swamps everything
and no scheduling property is observable."* Concretely: both runs executed the same **1,028
steps**, the simulated ones cost **3.8% more**, the engine was **99.6% utilised real and
100.0% simulated** — and *"adding 3.8% to every step is enough to take 99.6% to 100%, and
the wait follows."*

A previously-reported *"constant quarter-second admission delay"* was **withdrawn** on
exactly this ground: per quartile the simulator admits the **first** requests *faster*
(0.000 s vs 0.046 s) and then falls progressively behind. The question as posed —
*"find why the simulator admits requests late"* — had no answer, because it does not.

So a scheduling claim needs a workload **with slack**, or controlled step durations that
remove cost error by construction. Throughput claims at saturation are fine; scheduling
claims there are not.

---

## D121. A cell moved to a machine its records never ran on: calibrated again there, graded at three points

**Proposed 2026-11-24 by [#2483](https://github.com/jgong5/ATOM/issues/2483), rewritten
2026-11-30 and 2026-12-01 to the owner's direction there.** It amends D50's cell matrix and
`19` D112's requirement 1. It reverses no ruling: host time stays measured, with no
transfer, as #815 ruled (`09` D54, `12` T37).

### The move, by what changes

A move is a cell, one model in one deployment, served on a machine none of its records
ran on. Its host CPU changes, its GPU changes, or both. What changed decides what no longer
serves there, by `07` D43's invalidation table (`atom/compass/artifacts/matrix.py`,
`MATRIX`):

| The move changes | Invalidated there, so made again | Still serves |
|---|---|---|
| the host CPU only | `host_laws`, the one row the host CPU column marks | the step linear law, step grid bundle, memory readings, price list and platform readings |
| the GPU only: the device, and with it most often the stack, torch and PTL state | every row the device column marks: the step linear law, step grid bundle, memory readings, price list, probe records and platform readings, and `host_laws`, whose key holds the device, stack and torch | the shape population, and the op graph unless torch changed |
| both | the union, every row either column marks | the shape population, and the op graph unless torch changed |

Of the invalidated, the rerun below makes again what the cell's run reads; a step linear
cell reads no price list. A machine with the old one's CPU model and platform meets every
key, so it is no move: its laws serve there, as today.

The cases this decision was opened for change both. mi355-gpu-40 to MI455 A0 changed the
GPU (MI355X to MI455X, ROCm 7.2.4 to 10.0.0) and the host CPU (an AMD EPYC 9575F to an
engineering sample); stage 4 calibrated A0's cells on A0's own records (`16` *Stage 4*), as
(1) below has it, save the two terms *The MI455 hosts* names. MI455 A0 to B0 changes the
device, whose key names the stepping (`10` D69), and the host CPU unless B0's machines
carry A0's.

### Problem

Host laws price the host CPU they timed, from any CPU (`09` D54), and its host time is not
small. On the checked-in laws, a one-row decode's host segments (`E`, `E_out`, `W_pre`,
`W_inputs`, `W_launch`, `W_post`) sum to 2.01 ms for Qwen3.8-27B TP1 on node 18's Intel Xeon
Platinum 8480C, and to 4.82 ms for DeepSeek-V4.1-Flash TP4 EP4 DSpark5 on mi355-gpu-40's AMD
EPYC 9575F, 2.79 ms of it `W_launch`. The gaps:

- A GPU move is caught: the step linear law, memory readings and host laws all key the
  device, stack and torch, so the reuse check finds no entry at the new platform's key and
  says *calibrate* or *measure* (`19` D112, requirement 1). A CPU move is not. The check
  sorts the host laws at a law's key with this host's CPU first, then the newest, and takes
  the first (`atom/compass/drive/reuse.py::law`); a law file's host member serves whatever
  CPU it names (`_law_file`). With no entry for this CPU, it takes another CPU's and can
  still say *reuse*: the search prices the host those laws timed
  ([#2899](https://github.com/jgong5/ATOM/issues/2899)), and the verdict does not name that
  CPU.
- The MI455 projection charges every host segment 0 s (D50.2). MI455 B0's performance
  machines have no record yet.
- The two MI455 A0 law files state mi355-gpu-40's fitted `tokenizer` term, timed on an EPYC
  9575F, for A0's engineering-sample CPU, and an `http_intake` copied from a machine spec
  ([#3932](https://github.com/jgong5/ATOM/pull/3932)). Only their provenance calls them
  assumed, and a run that charges them reports nothing.

No rule says how a moved cell is graded on its new machine.

### Decision

**1. A move is a recalibration by the model's own method.** Each model's cell already has a
settled calibration method, and a move reruns it whole on the new machine, whatever
changed:

- **The same deployment:** ATOM's arguments and environment, and on 1P1D both sides' and
  the router's (`19` D113).
- **The same calibration design:** `calibrate.sh`'s records as its `inputs` file states
  them, `design K` and `trace design K` included (`07` D119), or the model's design config
  under `scripts/compass/calib/`, such as `cellA_m31.json` for MiniMax-M3.1-Flash or
  `cellA_k31.json` for Kimi-K3.1-Pro, generated again from a smoke record on the new
  machine (`gen_v1.py --record`). The generator takes no seed
  ([#4060](https://github.com/jgong5/ATOM/issues/4060)): on a CPU move the same config gives
  the old machine's traces byte for byte, and on a GPU move the sizes a record states, as
  the KV pool's tokens, follow the new GPU (`scripts/compass/calib/README.md`, section 2).
- **The same fits,** under the same opt-in variables: `compass measure memory`, `compass fit
  steps`, `compass fit host`, and, where the old cell had an encoding ingress, `compass fit
  ingress` on the new machine's ingress stamps, handed to `fit host --ingress` (#3720). A
  pipeline's laws are fitted part by part from per-stage trace runs (`09` D54.1). A GPU
  never probed takes `compass measure device` and `compass fit device` first (`05` D26).

It publishes into a new store, as `19` D113 calibrates a configuration again. The entries
the move needs are the invalidated ones of the table above, each keyed by the new machine:
host laws by its CPU, their digest in the key (`09` D54, #4035), and on a GPU move every
platform-keyed entry by its device, stack, PTL state and torch. What the rerun fits beside
them, such as a CPU move's step linear law, is a second entry at the old one's key under
its own digest (#4124), which the reuse check, taking the newest, then serves. Each law's
provenance names the calibration it reran. No term crosses machines, so `10` D68 stands.

**2. The reuse check takes no other CPU's host laws.** A GPU move needs nothing new: the
platform keys catch it, as above. For the host CPU, the check holds host laws to the
deployment's host CPU: the space file's `machine.host_cpu`, this host's when unstated
(`19` D110). With no entry at the key that timed that CPU, store entry or law file, the
verdict is *calibrate* (`19` D112, requirement 1), naming that CPU and the CPUs the entries
timed. The calibration it prints is (1)'s, rerun on a machine of that CPU, which publishes
the entry the check then takes. A search run away from its deployment's machines, as a user
predicting with no GPU runs one (`19` D109), states `machine.host_cpu`.

`compass run` is not held to a CPU, nor is a bundle's run (`19` D122). It names its host
laws, a store key or a law file, and predicts the CPU they timed from any CPU (#2899), so a
run file may name another CPU's host laws. Such a run is marked, not refused:

- The run summary and `run.json` gain `host_laws_cpu`, the CPU its host laws timed, beside
  `host_key`, which names the CPU the run ran on.
- `compass run --check` (`atom/compass/drive/lacking.py`) holds host laws as the run does,
  so it refuses no CPU either. It prints `host_laws_cpu` apart, outside its exit status.
- `validate` names both CPUs beside a grade whose simulated run's `host_laws_cpu` is not
  its real runs' `host_key.host_cpu`. Grading under (3) counts no such run.

**3. The moved cell is graded at three of the old machine's concurrencies.** Of the client
counts the old machine's cell was graded at (D50), these three: the lowest, the highest,
and the median, the lower middle one when the count is even. Of stage 4's 1, 4, 16, 64 and
256, that is 1, 16 and 256. A set of three or fewer is graded whole. The three are
registered by this rule before the new machine's first real run, so the case set is fixed
before any error is seen (D50, *Registration*). Each point keeps the old cell's real
rounds, three or more spaced (D45, D50 *Repeats*), and they give the new machine's noise
floor too. The rule is the same for a CPU move, a GPU move and both.

The bar is the one the old machine's cell was graded at, the same figures at the same
distances. That is D47's cost accuracy under #627's 5% gate (the owner's
[ruling on #2011](https://github.com/jgong5/ATOM/issues/2011#issuecomment-6365512377)),
and the end-to-end bar of the cell's stage: D45's real-vs-real spread, D45.1's overlap (the
owner's rulings on [#3257](https://github.com/jgong5/ATOM/issues/3257) and
[#3423](https://github.com/jgong5/ATOM/issues/3423)), or `07` D119's p90 TTFT within 10%
and median TPOT and throughput per GPU within 5%
([Ruling on #3668](https://github.com/jgong5/ATOM/issues/3668#issuecomment-7008540288)).

**A miss ends the reduction.** If any of the three misses its bar, the moved cell is graded
at the old machine's full set, as a cell of its own, and each miss is assigned and answered
as any cell's is, by D47's three figures. Recalibrating and grading the same three again is
not the rule: the method passed on the old machine, so a miss says the new one differs, and
only the full set shows where. This fallback is the open question to jgong5.

### What the 2026-11-24 proposal had, and why it is gone

It carried host time to a new CPU. Terms outside the forward were fitted from a simulated
run there with no device, and forward segments were carried from a recorded host by two
probed CPU ratios, one for interpreter time and one for HIP enqueue time. Another model
needed a call census. It added `compass measure host`, `compass fit host --carry`, a
`methods` key and `host_seconds_by_method`. It reversed #815, and it carried ATOM's
per-call cost, an efficiency `10` D68 keeps out of prices. None of it is needed once no
term crosses machines.

Carrying also fit poorly. On the one cell checked in on two machines, DeepSeek-V4.1-Flash
TP4 EP4 DSpark5 on mi355-gpu-40 and on MI455 A0, a segment's price ratio ranges from 0.46 to
2.87 over 34 points. The best single CPU factor, 0.85, leaves a p50 error of 23% and a
largest of 237%. Those laws also differ in device, stack, torch and `OMP_NUM_THREADS`, the
GPU move the table above says no ratio can carry.

### The MI455 hosts

A0's `tokenizer` and `http_intake` terms were timed on other hosts, a carry this decision
does not admit. A0's next calibration, run by its cells' own method, fits both from A0's own
records, since `compass record` times the tokenizer calls and stamps the intake (`07` D38,
Phase 1c). Until then the terms stay as #3932 left them, named assumed in the files'
provenance, as D50.2 marks every MI455 input not sourced. No run marks them: that marker
went with the carry. B0's machines take A0's cells' method, rerun on B0. Until a B0 record
exists, the MI455 projection keeps charging host time 0 s (D50.2).

### Not built here

Code after approval: `machine.host_cpu` and the CPU-held verdict (`drive/reuse.py`, `law`
and `_law_file`); `host_laws_cpu` in the run summary, `run.json` and `--check`; and
`validate`'s CPU line. `scripts/compass/ADVICE.md` and `scripts/compass/README.md`, which
say a search takes host laws of another CPU, change with that code. T137 checks the three
points against the full set on the first cell that moves.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D44 | Three separable results — cost accuracy, schedule agreement, end-to-end — reported side by side. Aggregate latency is never the judgement. | 2026-09-18 |
| D45 | Noise-floor first: the real-vs-real spread is the tolerance. A metric is admissible if stable; sensitivity, tested against the ×0.97 counterfactual, is deferred until a need appears. | 2026-09-18; revised 2026-10-16 (#1025) |
| D45.1 | Overlap, ruled by the owner for the M3-Agentic stage: at every point each simulated value lies inside the real rounds' min-to-max band, or within 5% of their mean for throughput per GPU, p90 interactivity and median TPOT, 10% for p90 TTFT, and 2 points for the GPU and CPU hit rates; InferenceX's metric definitions, against this branch's ATOM on gpu-40. A simulated run's hit rates are its engines' own counters across the client run, warmup included, as aiperf's real export reads them. | 2026-11-12 (#3257); simulated hit rates 2026-11-13 (#3326); the DSv41-DPEP stage 2026-11-14 (#3423) |
| D46 | Three metric families ordered by robustness, as an extensible registry: counting invariants (preemptions and prefill tokens graded against the real spread, prefill tokens over the requests both runs issued; every other count reported, not gated), distributional (weighted most), event timing (most diagnostic). Policy agreement is a regression guard, not a discriminator. | 2026-09-18; revised 2026-10-11 (#743) and 2026-10-13 (#897) |
| D47 | Cost accuracy on the real run's own step sequence; report totals, held-out-worst, and median per step together. Graded: every answered step with no declared term, at every backend, under #627's 5% gate; validated and unvalidated steps reported beside, not gated; declared steps apart. | 2026-09-18; revised 2026-10-23 (#2011) |
| D48 | Memory per term, never as a sum. The gate is whether the top-1 configuration choice survives, not the byte error. | 2026-09-18 |
| D49 | Seven hygiene refusals, each with a prior incident behind it. An op-level leaf is not extrapolated: with no same-kernel bracket it falls to its analytical law. An out-of-hull step is graded and also reported apart. | 2026-09-18; op-level leaf 2026-10-18 (#1489); out-of-hull graded 2026-10-23 (#2011) |
| D50.1 | A step is refused only when some term is still unanswered after method fallback, its reasons listed per term; a fall-through and an answer of any method are not refusals, and the priced seconds are reported by method (analytical, declared, measured, estimated, unvalidated) with their steps and share of predicted seconds. Each unanswered term costs 0 s, and a step the cost backend refuses charges no device time, its answered terms included; the run continues, `--on-refusal abort` stops at the first, and the summary is written either way. Any refusal, of any source, makes the run a coverage report: no refused-seconds fraction, no threshold, and no answered step invalidates a run, whatever its method or share. No validated share refuses or makes a coverage report. | 2026-09-19; revised 2026-10-11 (#765, and again to drop the analytical cap); 2026-10-14 (#952); 2026-10-23 (#2011); 2026-10-26 (#2294) |
| D50 | Everything registered and hashed before evaluation; the case set never shrinks, though the owner dropped stage 2's 64 and 256, whose aiperf warmup cannot finish within a capture's window (#1590). One simulated run plus a reproducibility assertion; N≥3 spaced real runs. The cells are stage 2's Qwen3.8-27B TP1 on MI308X and M2's four nightly P/D configurations of DeepSeek-V4-Pro on MI355X at their concurrencies, then the DPA two at EP8; stage 4's two DeepSeek-V4.1-Flash TP4 DSpark5 cells on MI455, with and without EP4, graded with no ranking gate; the M3-Agentic stage's MiniMax-M3 arms on gpu-40, graded point by point by D45.1, and the DSv41-DPEP stage's DeepSeek-V4.1-Flash DP points there, graded the same way; after v1, the adoption showcase's recommended MiniMax-M3 configuration and its runner-up on crsuse2-m2m-v3-005 and -013, graded by D44 with their order compared, each point's D45.1 verdict reported beside its grade. M2's ranking gate: the same best configuration as hardware at each concurrency, and rank correlation across all cells, per end-to-end metric, each inside its real-vs-real spread, with Spearman's ρ also at least 0.9, every configuration it orders simulated at one tree, named in its registration, or at a tree differing from it only in how `deploy.sh` builds a run file, where every other configuration's run file builds to its registered hash, or at a tree whose pricing replays every step of the configuration's ranked runs to the named tree's terms. DP mechanism tests run on a CPU fake-model DP2. A cell moved to another machine is graded there at three of its client counts (D121). | 2026-09-18; revised 2026-10-01, 2026-10-09, 2026-10-10, 2026-10-20, 2026-10-25 and 2026-10-27 (#2138), 2026-11-12 (#3257), 2026-11-13 ([#3355](https://github.com/jgong5/ATOM/issues/3355)), 2026-11-14 (#3423), 2026-11-15 ([#3179](https://github.com/jgong5/ATOM/issues/3179#issuecomment-6887067640)), 2026-11-18 ([#3179](https://github.com/jgong5/ATOM/issues/3179#issuecomment-6965210050)), 2026-11-28 ([#1499](https://github.com/jgong5/ATOM/issues/1499#issuecomment-6970448413)), 2026-12-01 (D121, [#2483](https://github.com/jgong5/ATOM/issues/2483)) |
| D50.2 | The MI455 projection is sound, not graded: on every measured step, at both granularities, the analytical price at attainable peaks probed on the device, composed by the IR's own joins, is at most the measured time, with measured over analytical per op kind and phase reported beside it; every MI455 input is sourced or marked assumed: the A0 samples' peaks probed on their node since stage 4, the frozen projection's the datasheet times MI355X's probed ratios, and the B0 machines' too until a B0 node is probed; the method's error, the same A0 records bounded at the frozen spec and at A0's probed spec, and before them MI308X to MI355X on Qwen3.8-27B, and the configuration ranking are reported, not gated. Replaces the bound first stated at the spec's peaks with derates at 1, and the method that carried implementation efficiencies onto the target. | 2026-10-09; revised 2026-10-17 (#1392), 2026-10-25 and 2026-10-27 (#2138), 2026-10-28 (#2141) |
| D50.3 | The op-level empirical backend is graded by this protocol as the step-level backends are, on the same real runs: Qwen3.8-27B TP1 on MI308X on #974's runs, then M2's cells with the ranking gate. Faster than real is gated; 5× is reported. Reported, not gated: the analytical fallback's share of priced seconds, the per-step composed-over-measured gap per phase and op kind, the step-level backend's table beside it, and warm-over-cold. | 2026-10-18 (#1489) |
| D51 | Measure a saturated cell early. Account cold costs once; report the simulator's own per-step CPU cost alongside the ratio. | 2026-09-18 |
| D52 | Fail-closed invalidation conditions; any refusal is one, an answered step is not, whatever its method or share (D50.1). Scheduling claims require slack; throughput claims at saturation are fine. A real run that compiled while serving is refused by grading; the fits and `validate.cost` cut its compiles' steps, up to a bound. | 2026-09-18; revised 2026-10-11 twice, 2026-11-19 |
| D121 | A move serves a cell on a machine its records never ran on: its host CPU changes, invalidating `host_laws`; its GPU changes, invalidating every platform-keyed artifact and `host_laws` (`07` D43); or both. It reruns the model's own calibration method there, the same deployment, calibration design and fits, and publishes that machine's own laws: host time stays measured with no transfer (#815). The platform keys catch a GPU move; the reuse check takes host laws only of the deployment's host CPU, `machine.host_cpu`, else gives *calibrate* naming it; `compass run` may name another CPU's, marked `host_laws_cpu`. The moved cell is graded at three of the old machine's client counts, the lowest, the median and the highest, registered before its real runs, at the old cell's bar; a miss grades it at the full set. Amends D50 and `19` D112. | proposed 2026-11-24, rewritten 2026-11-30 and 2026-12-01 ([#2483](https://github.com/jgong5/ATOM/issues/2483)) |

---

## TODO register

This topic's items only. The consolidated register across all topics, with the
load-bearing assumptions and their check plans, is [`12_open_items.md`](12_open_items.md).

| # | Item | Why deferred |
|---|---|---|
| T23 | Choose the family-2 distance function | needs one cell's real-vs-real data to compare candidates |
| T24 | Define "structural event" for family 3 beyond prefill streaks | streaks may be an artefact of prefill-first scheduling |
| T25 | Measure the real-vs-real noise floor under **closed-loop** replay at high client count | the only prior data is 20 requests, one session, stated arrivals |
| T26 | Assert simulator bit-reproducibility as a test | depends on the Clock Authority existing |
| T27 | Decide the construction of the cells the corpus cannot fill without reusing sessions: 256 clients with fan-out in every root, and the recipe's largest DPA concurrency | doc 06 T14, surfaces again here |
| ~~T28~~ | ~~Establish whether ranking/regret becomes an explicit acceptance gate~~ — **done**: M2's ranking gate, D50 | — |
| T137 | Whether D121's three client counts stand for a moved cell's full set: the first cell moved to another machine is graded there at its old machine's full set once too, each point outside the three that misses while the three pass reported | until a cell first moves to a new host CPU |
