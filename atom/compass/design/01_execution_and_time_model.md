# ATOM Compass — Design Topic 1: Execution and Time Model

**Status:** reviewed and approved, 2026-09-20. Drafted by an AI assistant during a design
interview and reviewed by jgong5 across two review rounds on PR #3. No code has been
written against it yet; implementation follows the execution plan in `16`.

**Branch:** `feature/atomcompass_new` (clean fork of upstream `main` at `0b4f1ddb`).

**Revised 2026-10-14 by the naming record in
[#952](https://github.com/jgong5/ATOM/issues/952):** the run summary reports predicted
seconds by method (`seconds_by_method`), each with its step count and share (D3.5).

**Revised 2026-10-16 by the owner's ruling on
[#1087](https://github.com/jgong5/ATOM/issues/1087):** D6.1 makes the lmcache MP server an
LP of its own; inside a DP group a park request amends D3's member join rules 1, 2 and 5
(ruling on [#1162](https://github.com/jgong5/ATOM/pull/1162)).

**Revised 2026-11-17 by [#3687](https://github.com/jgong5/ATOM/issues/3687):** D6.1's LP
`lmcache` sizes a chunk and the state image from the plan its deployment's runners
publish, and its transfer channels are one per DP rank, so no run file states either.

**Revised 2026-11-19 by the owner's rulings on
[#3762](https://github.com/jgong5/ATOM/issues/3762):** D6.2 makes a shared Mooncake Store's
master LP `mooncake_store`, each rank's copies priced on its own lanes, on `dsv41/dev`;
its renewal waits as D6.1's blocking lookup does, with D6.1's park in a DP group.

**Revised 2026-11-20 by [#3767](https://github.com/jgong5/ATOM/issues/3767)'s landed variant
(b), as the owner's ruling on [#3804](https://github.com/jgong5/ATOM/issues/3804) directs:**
D3 grants a TAR an arrival on an offering channel first, and I4 lets a handler offer a send.

**Revised 2026-11-24 by [#3799](https://github.com/jgong5/ATOM/issues/3799):** D6.2's LP
answers a put of a key in flight as Mooncake does; the allocator flags are accepted, not
modelled.

**Revised 2026-11-25 by [#3968](https://github.com/jgong5/ATOM/issues/3968):** D3's wide
local grants, behind a flag, count in a ceiling's cycle only the LPs that can react before
their own next grant, and send a TAR's messages below its ceiling ahead.

**Revised 2026-11-25 by [#4135](https://github.com/jgong5/ATOM/issues/4135):** D3.6 lets an
LP declare which outbound channels a message can provoke, so LBTS and the local-grant
cycle follow the router's declared reactions.

**Revised 2026-11-26 by [#4144](https://github.com/jgong5/ATOM/issues/4144):** D3.6 is
built, under D3's wide local grants.

**Revised 2026-11-27 by the owner's
[ruling on #4161](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7219859822):**
under the key `decode_lead`, D3.7 adds declared delays and promises, from which a running
LP's term takes its channels and, on a promised one, its time.

**Revised 2026-11-28 by the owner's [ruling on #4161](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7232626576):**
the channels a running LP's term takes are D3's second departure from `now[j]`, beside
the promise.

**Revised 2026-11-28 by the owner's [amending ruling on #4161](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7237452108):**
channels stay the PDES model's, with no message classes; D3.7 adds two channels, step and
idle promises past the pull by each cost backend's least output step, and a relayed cancel
taking the decode intake, a stated fidelity exception.

**Revised 2026-11-30 by [#4307](https://github.com/jgong5/ATOM/issues/4307):** D6 prices
fan-in on a decode rank's NIC where the link states the NIC's rate: decode times every
write into its rank, prefill its own, and no message is added.

**Revised 2026-12-01 by the owner's [ruling on #4331](https://github.com/jgong5/ATOM/issues/4331#issuecomment-7297829492):**
D3.7 floors a running or TAR start at `N[j]`, and its roofline states the one-token output
batch's price, which no output batch prices below.

**Revised 2026-12-04 by the owner's [ruling on #4448](https://github.com/jgong5/ATOM/issues/4448#issuecomment-7400312106):**
D6's fan-in subsection states `rdma_link.py nic` as #4449 and #4447 landed it, a replayed
DeepSeek-V4.1 write paying the link latency once, so X's NIC rate is 9.40 GB/s.

**Revised 2026-12-12 by [#4748](https://github.com/jgong5/ATOM/issues/4748):** under the
key `store_paired`, D3.7's decision 12 has LP `mooncake_store` answer calls in pairs, so a
prefill frontend's LBTS holds on the Store only while a call of its own engine is on its
way or unanswered.

**Revised 2026-12-21 by [#5150](https://github.com/jgong5/ATOM/issues/5150):** D4's
*What-ifs* are the keys of one registry, which `run.json` records and every grader refuses,
`host.skip` set by `--host-skip` (`23` D162, D165).

**Revised 2026-12-27 by the owner's ruling on [#6216](https://github.com/jgong5/ATOM/issues/6216):**
under the keys `serve_lead`, `pipeline_lead` and `relay_floor`, off by default, D3.8 lets K2P's
decode side run beside its pipelined prefill: standing bounds on the serving stages'
notices, stage least sends past a forward's start and past a meta, and floors per channel
group, each checked where its send is stamped, at its departure; `decode_lead` runs without
LP `router`.

**Scope of this document.** The execution architecture: what a simulated run *is*,
which processes exist, how virtual time advances, and what contract the rest of the
system must honour. It does **not** cover the cost model, the memory model, model
capture, or the workload harness. Those are separate design topics.

---

## 0. Ground rules inherited from the task

- Compass replaces **only the forward pass**. ATOM's real scheduler, real block
  manager, real admission logic run unchanged. A simulated run makes the same
  scheduling decisions as a real one; it substitutes a predicted duration for the work.
- Simulated execution must not compute on a GPU and must not allocate GPU memory.
  Compute capability, memory size, bandwidth and interconnect are **configured**, not
  read from a device runtime.
- Prefer clean abstractions and refactoring over ad-hoc changes. Add only what is
  necessary.
- Final proof is paired simulation and real execution of cc-traces proper.

---

## Relationship to the prior PoC branches

Not a design point — a one-paragraph statement of provenance, recorded here so the
evidence cited throughout this document has an origin. The fuller account is
**Development history** in `README.md`.

Two prior attempts exist (`feature/atomcompass_take2`, `feature/atomcompass`; the
history is linear, the second is the first plus ~350 commits). This design is **fresh,
referring to the prior work at the level of *design* only**. No code-port plan is
defined up front. Where a prior mechanism is the right answer it is described here on
its merits and re-derived; where it is not, it is not carried. Every quantitative claim
below that is attributed to "the prior work" or "a prior run" is a measurement taken on
one of those branches, on this hardware.

### What the prior work established that this design relies on

These are measurements, not opinions, and they are load-bearing below:

- **The seam needs no ATOM change.** `Config.runner_qualname` (`atom/config.py`),
  consumed in `engine_core.py::EngineCore.__init__` and `async_proc.py::AsyncIOProc.__init__`. Two in-tree precedents:
  `RLHFModelRunner` (`atom/rollout/async_engine.py::AsyncLLMEngine.__init__`) and `RapidServeModelRunner`
  (`Config.__post_init__`, `config.py`).
- **Rank-0 single-sourcing of the clock is correct for symmetric TP.** TP=2 over 1727
  steps: per-step rank difference median 0.03%, worst 0.82%, rank 1 slower on 51% of
  steps. TP=4 over 2295 steps: rank totals within ±0.02%; charging every step to its
  **slowest** rank adds **0.06%** to the total.
- **Speedup has two independent sources, and only one of them survives saturation.**
  (i) *Not doing the compute* — the forward pass evaluates a cost model instead of
  running kernels, so every step is cheaper by construction, at every load. (ii) *The
  idle jump* — when every LP is blocked, the clock leaps to the next event instead of
  sleeping through real seconds. Measured: 64 requests Poisson 8/s, 9,426 ms real vs
  639 ms simulated (14.8x); cc-traces 20 requests 27B TP=4, 309 s vs 3 s (~103x). Under
  saturation, where there is no idle to skip, only (i) is left — and it was not enough:
  **122 s vs 36 s, i.e. 0.30x, slower than the system it simulates.**

  **Why source (i) is worth so much less than it sounds, which is the whole explanation
  of that 0.30x.** Removing the kernels does not remove the step. A real decode step runs
  its kernels on the device *while the host is busy* with `prepare_inputs`, block-table
  marshalling, sampling setup and the scheduler's own bookkeeping — the two overlap, and
  on small shapes the host side is the longer of the two. Doc `10` D64 measures exactly
  this from the other direction: at 794 tokens the device window is 36.745 ms of which
  **23.360 ms (63.6%) is idle**, waiting on the host. So deleting the kernel time deletes
  the *shorter* of two overlapped costs on precisely the steps a decode-heavy workload is
  made of, and the host work that remains is not replaced — Compass still runs all of it,
  plus the cost model on top.

  Two consequences: the ≥5x target is a statement about **the arrival process**, not only
  about the cost backend; and the thing worth optimising for speed is the per-step host
  path, which is what doc `08`'s "cost of a simulated step" work measures.
- **Aggregate cost accuracy does not bound schedule accuracy when the scheduler has a
  discontinuity.** The prior run was within 1.0% on prefill seconds, 1.1% on decode,
  1.0% on run length — and **90% wrong on median TTFT**, because TTFT was decided by two
  comparisons with 1.5 s and 1.2 s of slack. A counterfactual at x0.97 on the prefill
  price split a 63-chunk streak back into the real run's exact 42+7+15.
  **Consequence for this design: schedule agreement must be a first-class, separately
  reported result, never inferred from latency error.**
- **The real machine is not on the knife edge; only the simulator is.** All four real
  repeats produced the identical streak structure (36, 6, 42, 7, 15) breaking at the
  same two places, margins varying by at most 0.1 s.

---

## D1. Process and thread model

### Problem

ATOM is a multi-process system. A minimal TP1/DP1 serving run is **3 processes**: one
API server, one `EngineCore`, one `ModelRunner` worker. Wider configurations multiply:
`dp_size x pp_size` engine cores, each with `tp_world_size x pcp_size` workers.

A discrete-event simulator needs a coherent notion of "now". The question is whether to
keep that topology or collapse it.

Verified topology (path and symbol):

| Link | Mechanism |
|---|---|
| API server <-> CoreManager | in-process |
| CoreManager -> EngineCore | ZMQ ROUTER/DEALER (`engine_core_mgr.py::CoreManager.__init__`, `engine_core.py::EngineCore.process_input_sockets`) |
| EngineCore -> CoreManager | ZMQ PUSH/PULL (`engine_core.py::EngineCore.process_output_sockets`) |
| EngineCore -> workers | `aiter.dist.shm_broadcast.MessageQueue`, POSIX shm, 16 MiB chunks (`async_proc.py::AsyncIOProcManager.__init__`, `AsyncIOProcManager.call_func`) |
| worker rank0 -> EngineCore | ZMQ PUSH/PULL (`async_proc.py::AsyncIOProcManager.__init__`, `AsyncIOProcManager.process_output_sockets`) |
| every worker -> EngineCore | per-rank ZMQ PUSH/PULL for KV status (`async_proc.py::AsyncIOProcManager.__init__`, `AsyncIOProcManager.process_kv_output_sockets`) |
| cross-DP | `torch.distributed` Gloo CPU group (`engine_core.py::DPEngineCoreProc._init_data_parallel`, `DPEngineCoreProc._sync_dp_state`, `_sync_shutdown_state`, `_has_global_unfinished_reqs`) |
| PP stage <-> stage | ZMQ metadata + NCCL tensors (`atom/distributed/pp_comm.py`, `pp_transport.py`) |

`multiprocessing` start method is forced to `spawn` (`engine_core_mgr.py::CoreManager.__init__`,
`launch_engine_core`, `atom/utils/__init__.py::get_mp_context`). **There is no in-process / single-process
mode**: `LLMEngine.__init__` unconditionally constructs a `CoreManager`
(`llm_engine.py`) and `EngineCore.__init__` unconditionally constructs an
`AsyncIOProcManager` (`engine_core.py`). Offline examples still go through the full
stack.

### Options

**A. Single process, virtual-time asyncio loop.** Replace `CoreManager` and
`AsyncIOProcManager` with in-process equivalents; every engine core, worker and the
traffic source become coroutines on one loop whose `time()` is virtual. IPC becomes
in-process queues with modelled latency.

- *Pros:* one clock, no races, no distributed time, trivially reproducible. Scales to
  PP/DP/EP/PD because "two nodes" is two coroutine groups. Fastest wall clock.
- *Cons:* large, invasive refactor of ATOM's process layer. Diverges from the design
  principle of reusing ATOM's structure. A simulated run would no longer be "the same
  program with a different forward".

**B. Keep ATOM's multi-process topology; give it coordinated virtual time.**

- *Pros:* minimal intrusion. The simulated deployment *is* the real deployment. Every
  ATOM change is additive (a clock module, clock-read substitutions, channel
  wrappers, config flags).
- *Cons:* requires a time-coordination protocol between processes, and causality
  violations are silent.

**C. Hybrid:** single-process for single-deployment runs, multi-process later.

- *Cons:* defers the hard problem while designing the kernel around assumptions that
  break when it arrives.

### Decision

**Option B — keep ATOM's process and thread design.** No process is removed, no thread
is removed. The changes are:

1. an injectable clock module,
2. clock-read substitution at business-logic sites,
3. wrappers on the cross-LP channels ATOM already has: the channel sockets, the pollers
   that wait on them, and the engine's output queue, which becomes a `RelayQueue` that
   stamps each item when the step loop puts it. Threads no longer declare themselves
   blocked or running; an LP is idle when its clock owner sits at an idle point with
   nothing left to release (D3),
4. the failure-detector treatment of D5,
5. a simulated KV connector and a simulated model runner.

**One substitution that is not a topology change.** A simulated run starts the API server
on a stdlib-asyncio `CompassEventLoop` instead of uvloop, through the `loop=` setting
uvicorn already takes (`api_server.py::main` picks `"uvloop"` or `"auto"` there;
uvicorn also accepts a `"module:Class"` loop factory). Processes, threads and the service
topology are unchanged; only the event loop's implementation differs. The reason is
mechanical: the API server's event loop is an LP clock owner (D3), and virtual time can
only be hooked into a loop written in Python. The stdlib loop decides timer expiry and its
`select` timeout from `self.time()` and blocks in `self._selector.select(timeout)`, so
overriding `time()` puts every timer on LP time and the selector becomes the idle point.
uvloop hands timers to libuv in real milliseconds and blocks inside C (`uv_run`), where
neither hook reaches. Keeping uvloop would take process-wide syscall interception
(`LD_PRELOAD` over `clock_gettime` and `epoll_wait`), which is not an additive change at
an existing site. No fidelity is lost: the frontend's service times come from the model,
not from the wall clock.

Rationale: the design principle is explicit that ATOM's api server and scheduling
modules are reused and only the model layer and its dependencies are replaced. Option A
replaces the process layer, which is neither the model layer nor a dependency of it.
Option B's stated cost — a coordination protocol — is addressed in D3 and turns out to
be small **because ATOM's own structure supplies most of the synchronization already**
(see D3's logical-process collapse).

### Mitigating option B's real cost: causality violations are silent

Option A's safety is structural — one thread cannot race itself. Option B has to *earn*
the same property, and a violation under option B produces a plausible number rather
than a crash. Accepting option B without a detector would mean accepting that class of
error into the acceptance evidence. So the detectors below are always on, sized to be
cheap enough that none of them is a mode anyone can forget to enable.

**What class of error these detect — and it matters which.** They all catch
**implementation defects, not holes in the PDES algorithm.** The grant rule (D3: grant
strictly below `LBTS(i) = min over j≠i of (N[j] + D(j→i))`, with in-transit messages
counted) is conservative by construction: given correct inputs it *cannot* produce a
violation, which is the standard Chandy–Misra–Bryant guarantee and is not in question
here. What the detectors watch for is the inputs being wrong — a send nobody
registered, a channel nobody wrapped, a clock read nobody substituted. Those are
bugs in *our* code and configuration.

This distinction is worth stating plainly because the two cases warrant opposite
responses. If a detector fires, the fix is local: register the send, wrap the
channel, substitute the clock read. **If one fired and none of those explained it, the
mechanism itself would be in question** — and that would be a much larger problem than a
detector, because it would mean the conservative rule is not conservative on this
topology. Nothing observed so far suggests that, and the grant rule is standard rather
than invented here. But the detectors are also the only thing that would *tell us*, which
is a second reason to have them.

**Where violations actually come from.** Each way the inputs go wrong maps to a detector.

| Failure | What it looks like | Detector |
|---|---|---|
| **A send the CA never saw** — an unregistered channel, or a send from a non-owner thread that slipped the thread-identity assertion; no grant counts it | Receiver has already released messages past the arrival time. Silent; the message lands "in the past" | **(1) Straggler check** |
| **A duplicate sequence number** on one channel. Out of order is fine (release is per `(channel, seq)`); a missing one shows as a wait that (2) names | Two frames claim one registered send | **Seq assertion** (D3): fails the run |
| **A cross-LP send off the clock owner** — a `RelayQueue.put` from another thread, or a second thread sending on one channel (I3, I4) | The send would bypass registration | **Thread-identity assertion**: raises at once |
| **A wait the CA cannot see** — an unwrapped channel, or a real collective spanning two LPs; an LP blocks for real while the CA believes it is running | A run that stops making progress. Nothing times out, so nothing is released wrongly, but nothing names the site either | **(2) Coverage audit** |
| **A clock read was missed** — business logic still calls `time.monotonic()` | Two timestamps on one timeline disagree; durations mix scales. Silent | **(3) Clock-source audit** |

**(1) Straggler check — receive side, always on.** Every cross-LP
message passes through the channel wrappers (decision item 3). Each frame carries its
channel, its sequence number and its arrival time `a = t_send + L(ch)`, stamped when the
clock owner produced it. A straggler is a buffered message that no grant has released
(its `(channel, seq)` is in no grant's released set) and whose `a` is below the
receiver's last drain time — the LP time up to which it has already released messages
to ATOM. The wrapper checks this on receipt and again at each drain, over every message
still buffered: a frame read before the receiver passed `a`, and never released because
its send was never registered, would otherwise wait in the buffer for ever with no
straggler and no diagnostic. A message a grant *did* release may arrive with `a` below
the grant time; that is normal TSO delivery (D3) and does not fire the check. A
violation means the receiver has already delivered past the moment this message
arrives, i.e. the local-causality constraint is broken. (It compares the arrival time,
not the send time against the receiver's current clock, which fails correct runs when
`L > 0`.) It is the direct test of the property the whole protocol exists to provide.
On failure: record `(channel, seq, a, drain time, stated lookahead)` and
**fail the run** — not a warning, because a straggler invalidates every number
downstream of it.

A lookahead stated larger than reality cannot fire this check: every arrival is stamped
`t_send + L(ch)` by the sender, and a strict grant never passes an unreported message (its
arrival is at least its sender's `now + L`), so the model just delivers later than reality.
That is a calibration error, invisible to any causality check; validation against real
runs (`08`) or a stated-vs-measured channel-delay check catches it.

**(2) Coverage audit — a stall diagnostic, never an abort.** A wait the CA cannot see is
one no wrapper covers. In a valid run every such wait ends; one that does not can only
be a fault (a bug or a dead process). So nothing waits on a timer: the CA and every LP
wait for as long as it takes, which consumes no virtual time, cannot change the result,
needs no threshold tuned, and cannot kill a valid but slow run. After `DIAG_S` = 30 wall
seconds without progress, one diagnostic is printed (D3.5) and the wait continues.
`DIAG_S` is a reporting threshold, not a model
parameter. Its value is that it names the uncovered wait **during development** rather
than leaving it to be discovered as a hang with no name. A stall the CA *can* see —
every LP waiting at the CA — is not a fault and is not this detector's business: D3's
finish ends the run if it applies, and D3's deadlock recovery handles it otherwise. The
preventive half runs at startup: a process group whose ranks map to more than one LP
raises (D3).

**(3) Clock-source audit — static, run in CI.** D4's categorisation rests on a
by-hand audit of clock-read sites. A grep-level lint over the simulated-path modules
that flags `time.time`, `time.monotonic`, `time.perf_counter`, `datetime.now` and
`asyncio.sleep` outside an allow-list keeps that audit from rotting as ATOM's main
branch moves. The allow-list is the set left on real time deliberately: transport, and
the bounds the CA cannot reach, which D5 sends to configuration. Metrics are not on it:
`11` D72 runs every metric clock on virtual time, so `metrics.py::AtomMetricsExporter.update` is a
substituted clock read like any other. Anything new lands as a CI failure on the day it
is added, not at validation time.

**What this costs.** One float comparison per buffered message at receipt and at each
drain, which is on the per-step path and bounded by the buffer depth; one wall-clock
check in waits that already block; one CI lint. **What it buys:** the statement "no
causality violation occurred" becomes a reported result of every run rather than an
assumption, which is what doc `08` needs in order to treat a simulated number as
evidence at all.

**What it does not cover.** A wrong lookahead: no detector sees it (above). Recorded as
**T47**.

### Open issues

- Simulation wall-clock cost is higher than Option A's. The >=5x target is stated as
  negotiable with a bottom line of "faster than real runs". Under saturation the prior
  design was 0.30x. This must be measured early, not assumed.
- `torch.cuda.set_device` (in `model_runner.py::ModelRunner._setup_device_and_distributed`) and
  `torch.cuda.mem_get_info` (in `model_runner.py::ModelRunner._read_device_memory`) are the two
  hard GPU dependencies a simulated runner must not inherit.

---

## D2. What "PD disaggregation on two nodes" means

### Problem

ATOM contains **three unrelated mechanisms** that are all called prefill/decode
disaggregation. Conflating them invalidates any performance model.

| Name | Scope | Processes | How KV moves |
|---|---|---|---|
| **RapidServe** (`--enable-rapidserve`) | one node, one GPU set | 2 `EngineCore` procs on the **same** devices | **Never moves.** Decode owns the KV tensor; prefill imported it by CUDA IPC and writes directly into decode's buffer. Only the sampled first token crosses ZMQ. `PrefillScheduler.block_manager = None` (`scheduler.py::PrefillScheduler.__init__`). |
| **True PD disagg** (`--kv-transfer-config`) | two node groups | independent full servers | RDMA — MoRI-IO (read/pull) or Mooncake (write/push) |
| **Atomesh** (`atom/mesh/`) | fleet router | Rust binary, **or** `libmesh.so` in-process via PyO3 | Never touches KV. HTTP relay only. |

### Decision

**True PD disaggregation**, with two qualifications from the project owner:

1. The two "nodes" are **two containers on one physical node**. This removes the real
   network, lets both sides share a filesystem, and lets the time-coordination channel
   be local ZMQ/shm rather than a network protocol.
2. **KV transfer is simulated**, not carried by real RDMA. See D6.

### Consequences

- Atomesh is in the loop. Its treatment is D7.
- ATOM's CI-benchmarked multi-node PD path exists (`.github/scripts/atomesh/pd_server_atom.sh`),
  so real-run baselines for pairing are obtainable.
- The ATOM relay is **strictly sequential and blocking**
  (`http_pd_router.rs::PDRouter::dispatch_atom_relay_internal`): POST prefill, await the full JSON, extract
  `kv_transfer_params` (hard error if absent), enrich the decode body, POST decode.
  Unlike the SGLang path (`tokio::join!` on both, `PDRouter::execute_dual_dispatch_internal`) and the vLLM path (detached
  `tokio::spawn`, `PDRouter::dispatch_vllm_mooncake_internal`). **This sequentiality is a gift: the prefill->decode causal
  edge is explicit, one-way, and per-request.**

### Open issues

- Both containers on one physical node contend for the same CPUs. This does not affect
  fidelity (no GPU work) but it does affect simulation wall time, and it means the
  simulator's own CPU cost is on the critical path twice.
- `MORI_SHMEM_MODE=ISOLATION` is required for DP+TP so MoRI (MoE all-to-all) and MoRI-IO
  (KV) heaps stay apart. With a simulated connector this may become moot; confirm.

---

## D3. Virtual time coordination protocol

### Problem

With ATOM's topology kept (D1) and two engine deployments (D2), more than one process
advances time. The local-causality constraint must hold:

> A logical process may not advance its clock past the timestamp of any message it has
> not yet received.

Violating it does not crash. It produces a plausible latency table. Every historically
expensive failure in this project has had exactly that shape.

### Survey of what the field does

Verified against source, not only papers:

- **SimAI** is the only true parallel DES in the LLM/ML simulator space. It achieves it
  by vendoring **UNISON** (EuroSys'24) — conservative, lookahead-based, barrier-windowed
  YAWNS. The safe-window computation, verbatim from
  `ns-3-alibabacloud/simulation/src/mtp/model/logical-process.cc:155`:
  `grantedTime = Min(MtpInterface::GetSmallestTime() + m_lookAhead, MtpInterface::GetNextPublicTime())`.
  Its auto-partitioner cuts p2p links whose delay >= the median — i.e. **it partitions on
  where the lookahead is**.
- **ASTRA-sim** avoids the problem entirely: it has no second clock. `Sys::boostedTick()`
  is a *read* of `comm_NI->sim_get_time()`, and every rank reads rank 0's network
  interface. The system layer never advances time; it only registers callbacks.
- **LLMServingSim** is more extreme still: its frontend parses ASTRA-sim's cycle count
  out of stdout and adopts it.
- **LLMCompass** is not a DES at all — analytical tile-recurrence plus a brute-force
  mapper; its only cycle-level component is memoized into a shipped CSV.
- **No optimism, no rollback, no GVT anywhere in the space.** This is the right call
  here: rolling back a live Python `Scheduler` + `BlockManager` + prefix-cache index is
  not cheap and probably not sound.

Summary: **every system that parallelizes uses conservative barrier windows; every
system that avoids the problem collapses to one clock.**

### The move that makes this small: collapse already-barriered groups into one LP

A *logical process* (LP) is the unit the protocol coordinates. It need not be an OS
process. ATOM already contains hardware barriers that make several processes behave as
one LP:

| ATOM group | OS processes | LPs | Why |
|---|---|---|---|
| TP group | 1 EngineCore + N workers | **1** | Workers are slaved by a blocking RPC (`async_proc.py::AsyncIOProcManager.call_func`) and hold no clock. Rank-0 authority validated at 0.06% (D0). |
| DP group | N EngineCores | **1** | Already `all_reduce`s every step for lockstep (`DPEngineCoreProc._sync_dp_state`) and runs `dummy_execution` on idle ranks (`DPEngineCoreProc._execute_dummy_batch`). Every rank prices its own forward; with host time the ranks share one device end, the latest over ranks, and each leaves at its own release (below). |
| API server | 1 process: uvicorn, `CoreManager` and its threads | **1** (frontend) | Its asyncio event loop is a clock owner of its own: it tokenizes and streams while the engine runs a forward, so it overlaps the step loop in simulated time and cannot be folded into it. Offline, the owner is the loop that calls `get_output`. |
| PD container (prefill or decode) | one full ATOM deployment | **2** | its frontend LP and its engine LP |
| Traffic source | — | **1** | |
| Atomesh router | 1 Rust process | **0** in 1P1D, or **1** under `--dp-aware` or with several P or D instances | Part of the channels that cross it: with one P and one D it has no choice to make, so it contributes only a fixed per-request forward cost, stated in those channels' lookahead (D7). Under `--dp-aware` (DP attention) it chooses among DP ranks on load that responses move, and with several P or D instances among those instances, and is then LP `router` (D7, `compass/engines/atom/topology.py::prefill_decode_table`). |
| lmcache MP server (`ATOM_KV_OFFLOAD=lmcache_mp`) | 1 process | **1** (`lmcache`) | Its cached chunks decide later hits for every engine that reaches it, so it is a Compass stand-in on the real channels (D6.1). |
| Mooncake Store master (`mooncake_store`, on `dsv41/dev`) | 1 process, and its owners | **1** (`mooncake_store`) | Its objects, leases and eviction decide what every prefill rank sharing the Store is told, so it is a Compass stand-in; each rank's copies are priced in its own engine (D6.2). |
| RapidServe (`--enable-rapidserve`) | 2 EngineCores on the same devices | **2** (`engine-P`, `engine-D`) | Each runs its own scheduler and step loop, and no collective joins them: they exchange only `prefill_done` and `block_assignment` over ZMQ, each taken by a handler thread (`compass/engines/atom/topology.py::_rapidserve`). Sharing the devices is a cost question, not a time domain. This holds only without `--disagg-constrained`: with it, decode writes its decode-token count to shared memory and prefill reads it on wall time, off every channel, to pick its CU split, so `run/__init__.py::frontend` refuses the combination. |
| PP stages | N EngineCores | **N** | The collapse does not cover them either. |

LP counts for the milestones (`16` D95):

| Milestone | LPs |
|---|---|
| M1, #627 stage 1 (one deployment, TP1) | **3** — traffic, frontend, engine |
| M1, #627 stage 1b (atomesh 1P+1D, two containers on one node) | **5** — traffic, frontend-P, engine-P, frontend-D, engine-D |
| M2 (DeepSeek-V4-Pro 1P+1D, one container per node, TP8 on each side, DP-attention where the nightly cell sets it) | **5**; the EP8 step keeps the same LPs |
| After v1: PP | the engine LP becomes one LP per stage |

So each side of M2 is **one** engine LP, not eight: ATOM runs `-tp 8
--enable-dp-attention` as eight `EngineCore`s in one DP group (`15`).

**The partition principle.** Where LP boundaries fall is a modelling choice: a finer
partition is not more correct, it only adds grants and wrapped channels, and the speedup
here comes from skipping idle time, not from parallelism. So: as few LPs as satisfy these
constraints.

1. **Zero-lookahead couplings stay inside one LP.** A per-step barrier or collective, a
   synchronous RPC, or a read of the other side's live state lets one side's action at `t`
   change the other at `t`; no positive lookahead exists. Split across LPs, the protocol
   is still correct (deadlock recovery, below) but fully serial: attention-DP + EP with
   one LP per rank would cost ~960 grants per step (60 layers x 2 collectives x 8 ranks),
   ~48 ms of wall time at ~50 us each against a ~30 ms simulated step. Worse, the real
   collectives would bypass the CA, where it cannot see them, and making them visible
   would mean rewriting them as CA rendezvous, which D1 forbids.
2. **One clock owner per LP process** — a step loop, a PP stage loop, or an asyncio event
   loop; a DP group's LP has one per rank (below). Only the owner calls TAR/NER (below); every other thread is transport (receives into a
   queue, or relays sends the owner registered) or a handler running on a message the
   owner released. Activities that overlap in simulated time and each have a duration
   are either events on the owner's timer list or separate LPs.
3. **LPs interact only through timestamped channels.** A cross-process shared-memory or
   collective interaction is out of model if it touches only replaced code or hardware
   scheduling; otherwise it is a channel with lookahead > 0, or its two sides are one LP.
   A startup assertion enforces the collective case: creating a process group whose ranks
   map to more than one LP raises.

**A DP group is one LP, and its ranks share one device end per forward** (owner ruling
2026-10-01, `15` D90; revised 2026-10-16, #1267). Every rank prices its own batch; with
host time one `all_reduce(MAX)` takes the latest device end over ranks, each rank leaves
at its own release from it, and one `all_gather` on the DP group carries every rank's
step target (the rule is below); `15` D90 owns the `T_moe` and uniform-routing argument. Every rank then calls
the CA as a member of the LP (below). No operator-level TAR/NER. Per-rank LPs are right only if the ranks decouple at step level (no per-step
collective) and interact only with lookahead > 0.

**A DP group's LP has one member process per rank, and the CA joins them** (owner
ruling 2026-10-01, `12` T91, #528). Each DP rank is its own `EngineCore` process with its
own `#dpN` channels and input and output threads, and holds its own LP runtime: its step
loop is that member's clock owner, registers that rank's sends and releases its received
frames. The CA completes each round of the LP only when every member has asked it:

1. Every member asks the same rounds per loop iteration; rounds are counted, not calls
   (owner ruling on #2820, 2026-11-08). A member's TAR call may ask several rounds,
   ascending, which the CA queues per member, and a round joins once it heads every
   member's queue. A member that calls again before its round has joined is refused by
   name.
2. One request kind per round: TAR with equal `T` on every member, or NER with `t`
   and `t_daemon` each the minimum over members. Unequal `T` or mixed kinds are refused.
3. Every member's send log is merged before any grant is computed, so the LP's promised
   time never rises on a partial request. Under local grants a group's rounds below its
   ceiling are granted before the members that owe them report, and the LP's `N` stays
   at the least clock among those members until each has (#2993, *Local grants* below).
4. One common grant `G`; each member is released only the messages on its own channels.
5. A member never advances time alone, but through rounds granted ahead of it under
   local grants; a lone call only ships its send log.

With `lmcache_mp` above DP width 1, a park request amends rules 1, 2 and 5 (D6.1).
A message on an offering channel (Grant rule, below) amends rules 1 and 5: in a TAR
round only the member it is for takes the grant at its arrival and asks its round again,
the others staying in the round, their replies held for its grant; a member whose call
named later rounds gets its reply at that grant, a parked member leaves its park there
and parks again, and no round is granted ahead past such a message (#3767).

Every member's step end is a round, and so is every member's input pull (owner ruling
2026-10-15, #988; revised 2026-10-16, #1267, and 2026-10-18, #1345).
With host time, one `all_reduce(MAX)` over the DP group, which every forward kind joins, the DP
dummy included, gives each forward the group's device end on the LP clock, as per-layer
collectives hold every rank's device until the slowest, and under MTP the latest target
end beside it. Each rank writes the device end back as its last device end and, on an
output forward, as its output end, the target end in its place under MTP; its forward ends
at its own
release, as a real rank returns at its own launch end. A replay rank's forward ends at its
own replayed return. With no host time, a rank whose forward
waits on its device, one with output other than the DP dummy, ends at the group's `max`;
any other ends at its own seconds, as a real idle rank's forward returns on its own. Where
`out_s` is set, each member then returns at its own pull, its end plus its `out_s`, and
takes in arrivals there before `_sync_dp_state`; the pulls join the ends as rounds
(`group_out`). Each member asks every distinct round, ascending: those up to its own pull
in one TAR call, which returns at its pull (its own end where there is no `out_s`), and
the rest, which it owes, in one more call when it pays them (#2820); under local grants
those below the ceiling of the grant it returned at are granted ahead, and it steps
through them and reports them when it pays (#2993). Each round is still its own grant, and a call's one reply releases what each of its rounds released to the
member. Until the owed rounds are paid its sends are stamped at its own end; a TAR before
the last owed round and any NER are refused; and every host collective on its clock owner
thread, a `torch.distributed` collective whose tensors are all on the CPU or that has none,
pays them first, as it returns at the latest arrival. A device collective returns once
enqueued and pays nothing.

One LP per rank is rejected: under NER a rank woken by a message blocks in the lockstep
`all_reduce` on a rank that waits at the CA with no message. Precedents: dist-gem5, where
each process holds its own connection to the synchronising switch that joins them; and
Pham and Bagrodia (WSC 1998), where a parallel federate's time is the minimum over its
members.

### Options for the protocol

**A. Central Clock Authority.** One small process owns global virtual time; LPs request
grants.

- *Pros:* simplest to reason about and to audit. Trivially reproducible. Makes causality
  violations detectable at a single choke point. Degenerates gracefully — with one LP it
  is the prior design's local clock, with zero lookahead it is a single global event loop.
- *Cons:* one RPC round trip per advance; a new component; a single point of failure
  (which is acceptable — its failure is loud).

**B. Conservative barrier window (SimAI/UNISON style).** No central process; each LP
computes its own safe window from a distributed LBTS reduction plus a lookahead matrix.

- *Pros:* what the only true PDES in this field does. No bottleneck.
- *Cons:* more machinery; the LBTS reduction still needs a collective, so at 3-10 LPs it
  buys nothing over A.

**C. Fixed-quantum lockstep.** Barrier every fixed quantum of virtual time.

- *Cons:* the quantum must be smaller than the shortest modelled delay or fidelity is
  lost; at 100 us quanta a 300 s cc-traces run is 3M barriers.

### Decision

**Option A — a central Clock Authority (CA).**

#### State

The CA plays the part of an HLA RTI, and an LP's clock owner uses HLA's time
services:

| LP call | PDES term | Meaning |
|---|---|---|
| `advance_to(T)` | TAR (time advance request) | the owner prices an event of duration `d` (a forward) and asks for `T = now + d`; the grant is `T`, or first an earlier arrival on one of its offering channels (Grant rule) |
| `next_event(t, t_daemon)` | NER (next event request) | the owner is idle; `t` is its next essential event and `t_daemon` its next daemon deadline, each or `+inf`; the grant is `min(t, t_daemon, earliest undelivered arrival)`, a daemon deadline held until it is at most the essential horizon `H` (Invariants, below); a one-argument `next_event(t)` means `t_daemon = +inf` |
| grant reply | TAG (time advance grant) | carries `G` and the `(channel, seq)` set it releases |

**Guarantee: a grant to `T` means every message with timestamp `<= T` has been delivered
to that LP.** The one exception is a deadlock-recovery grant (Invariants, below): it
guarantees delivery below `T`, and a message at exactly `T` arrives in that instant's next
round.

Per LP *i*: `now[i]`; a state in `{running, TAR, NER}`; and the target it asked for (`T`,
or `t` and `t_daemon`). Per channel: every registered message as `seq -> arrival`, and
which of them a grant has already released. Static: the channel table (lookahead sources, below), from
which the CA computes once, by Floyd–Warshall, `D(j->i)` — the least total lookahead
over any channel path from *j* to *i*. Each `LBTS(i)` term and each ceiling's cycle leaves
off the path slack once (Grant rule).

#### Grant rule

```
N[j] = now[j]                                                     j running
     = min(T_j, earliest undelivered arrival into j on an         j waiting in TAR(T_j)
           offering channel)
     = min(t_j, t_daemon_j, earliest undelivered arrival into j)  j waiting in NER(t_j, t_daemon_j)

LBTS(i) = min over j != i of ( N[j] + D(j->i) )
a waiting LP i is granted G = N[i]  only if  G < LBTS(i)      -- strictly
```

Waiting LPs are tried in `(N, LP id)` order; a grant changes state, so the check restarts.
PDES term: Ayani's distance-between-objects LBTS (Fujimoto, ch. 3). Each part matters:

- **A running LP contributes `now[j]`, not its next event.** It can produce a message at
  any moment from `now[j]` on. With `next[j]`, LP A can be behind LP B (A had the minimum,
  B ran ahead earlier), and an event A generates at `A.now + 0` lands in `[A.now, B.now)`
  — B's past. Under D3.7's key the rule has two departures ([the owner's ruling](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7232626576)).
  First, an LP that declares contributes `now[j]` only on the channels that its own events
  and the messages released to it since its last NER can provoke, a timer pending at that
  NER on every channel from its deadline. This is the argument D3.6 makes for an idle LP
  that declares: each send answers an own event or a message the LP takes, and a
  declaration bounds what a message provokes. Second, on a channel it has promised it
  contributes the later of `now[j]` and the promise, which its runtime refuses any send to
  break (D3.7, decisions 3 and 4).
- **An LP waiting in TAR contributes its target, or an earlier arrival on an offering
  channel.** Its owner is inside the CA call and produces nothing (I1, below). A message
  released to it meanwhile is handled by a receiver or handler thread, which sends nothing
  across LPs itself; on an *offering* channel the handler may offer a send, which the owner
  makes at that message's arrival (I4). So a TAR holding such an arrival before its target
  is granted that arrival first, `G = N[i]` short of `T`, and its owner makes the offered
  sends and asks for `T` again. The step table records that grant as `ARRIVAL`, which
  `detect/scenario.py::_rows` reads with the TAR it splits as one row; an own step under
  local grants makes the same sends with no such grant (*Local grants*, below). With
  `now[j]` instead, two LPs in TAR whose targets cross would wait on each other for ever
  under the strict rule. The channel table marks the offering channels
  (`ChannelTable.mark_offering`), alike in the authority's process and each engine's: each
  `mooncake_store` engine's `request#dpN` (D6.2), and, where the run file's `lmcache` entry
  states `lookup_thread` (which `OFFLOAD_MP_LOOKUP_THREAD` must match), an
  `lmcache_mp` engine's `request#dpN` and lookup replies (`compass/engines/atom/topology.py::add_lmcache`). Not
  chosen ([#3767](https://github.com/jgong5/ATOM/issues/3767#issuecomment-7037825830)):
  holding the LP's output bound at the arrival until its owner's next call reports, which
  refuses as a cyclic wait a lookup reply held for a parked DP member while another member
  waits on the server; and stamping at the releasing grant's clock, a send up to one
  forward late, which [the ruling](https://github.com/jgong5/ATOM/issues/3767#issuecomment-7027191204)
  rejected.
- **Distance, not direct neighbours.** In a 1P+1D run, with illustrative lookaheads
  `L(traffic->frontend-P:http) = 0.1` and `L(frontend-P->frontend-D:relay) = 0.5`:
  traffic is running at 9.0, and frontend-P, engine-P and engine-D are idle with `t = inf`
  and nothing undelivered, so each has `N = inf`; frontend-D waits. Its direct
  neighbours are frontend-P and engine-D, both `inf`, but treating the idle frontend-P as
  `inf` is unsafe — traffic's 9.0 request reaches frontend-D through frontend-P at 9.6 —
  and using frontend-P's stale `now` stalls frontend-D for nothing. By distance,
  `D(traffic->frontend-D) = 0.1 + 0.5`, so
  `LBTS(frontend-D) = min(9.0 + 0.6, inf, inf, inf) = 9.6`: correct.
- **Strict.** A message not yet reported to the CA has arrival `>=` its sender's
  `now + L`, so a strict grant never reaches it.
- **Every term leaves off a slack.** Each LP stamps a send on the clock it holds, and
  one that sends on what it took, as the router forwards a `[DONE]` under a stream
  bypass (D7), holds the arrival: a message two hops out lands at `(t + L1) + L2`, which
  floats round below `t + (L1 + L2)`, the sum a term adds to a start, by up to half an
  ulp of the time at each addition. A ceiling adds its cycle's term to its grant `g`, not
  to the sender's start, so even one hop rounds: through an LP *j* waiting in TAR it is
  `g + ((N[j] - g) + L)`, against *j*'s send at `N[j] + L`. So every precomputed term,
  here and in D3.6 and D3.7, one hop included, leaves off `PATH_SLACK_S`, 2^-26 s, once.
  `D` stays the whole least lookahead: an `LBTS(i)` term is `N[j] + D(j->i)` less the
  slack, a ceiling's cycle `D(i->j) + D(j->i)`, or under wide local grants
  `L(c) + D(j->i)`, less it once, and a class's reach, a decode-lead group's least
  `L(c) + reach(c, i)` and a TAR hop are each their least total lookahead less it. The
  slack covers 16 roundings at times below 2^24 s. A run file refuses a `bound_s` above
  2^24 s and a lookahead under twice the slack, so every term stays above zero. Without
  the slack, DeepSeek-V4.1 grid runs g1280_3P1D, g512_4P2D and g1280_5P2D ended with
  `BackdatedEvent`: traffic stepped on its own, below a ceiling resting on the sum, to
  the arrival of a `[DONE]` the router had forwarded one ulp below it
  ([#4508](https://github.com/jgong5/ATOM/issues/4508),
  [#4510](https://github.com/jgong5/ATOM/issues/4510)).
- **With wide local grants, `D` follows the declared channel reactions**, and an LP that
  declares them has a term of its own (*Wide local grants*, below; D3.6).

**Messages in transit are counted, not assumed away.** `min(now + L)` alone only
guarantees that no *future* message is earlier. ATOM's sends are asynchronous (ZMQ PUSH,
then a receiver thread), so when the CA sees a sender's clock move, an earlier message may
still be in flight — the case Fujimoto notes the classic rule does not cover. The fix is
the standard counting one (Fujimoto, Mattern):

1. **Registered when produced, reported with the advance.** Only the clock owner registers
   a send, at the moment it produces the message, with `arrival = now + L(ch)`. The
   engine's output thread relays through a `RelayQueue` whose `put` registers on the step
   loop, so a late physical send changes nothing. Inside the simulation window (below) the
   output thread sends every item it takes (its one skip, an all-`EXIT_ENGINE` list at
   `engine_core.py::EngineCore.process_output_sockets`, occurs only at shutdown), so an item it never sends raises
   `UnsentRelayItem` rather than being covered by a null message. The send log
   rides in the same request as the owner's next TAR/NER, so the CA knows every message
   an LP produced before it moves that LP's clock.
2. **The grant carries the expected `(channel, seq)` set**: every registered message into
   *i* with `arrival <= G` not yet released. The receiver waits locally until each has
   physically arrived; nothing is acknowledged back to the CA.
3. **TSO delivery in `_step_through`.** The receive wrappers hold arrived frames back from
   ATOM. Before returning from the CA call, the owner walks the released set in
   `(arrival, channel, seq)` order: it sets `now = arrival`, releases one message, and
   for a thread-received channel waits until the receiving thread is back at its wait
   point before releasing the next. A handler thread (RapidServe's `_recv_prefill_done`)
   therefore runs with the LP clock at the message's timestamp, with nothing else in the
   LP moving.
   Inline channels are taken by the owner at its own receive point.

**The simulation window.** Each LP's window opens once its process is ready to serve, a
frontend's or an engine's when its own construction ends
(`run/__init__.py::_start_on_leaving`). A frontend's construction waits for its engines'
READY (`engine_core.py::EngineCore._send_ready_signal`), and an engine's goes on after it
(`run/__init__.py::_ignoring_sigterm_from_ready` names what follows), so a frontend can be
in its window while an engine is not. The window closes at that LP's `+inf` grant, before
its process begins to shut down (`LPRuntime.next_event` calls `end_run` on that grant).
Inside it every cross-LP frame is stamped, registered and counted, and the thread-identity
assertion (I3, I4) applies. Frames sent outside the sender's window — READY, SHUTDOWN and
the rest of startup and teardown — are not counted. A receiver outside its own window hands
them to ATOM at once; one inside it holds them while a frame a thread-received channel
brought in is unhandled, and its `+inf` grant releases any still held
(`LPRuntime.holds_unstamped`). That keeps a SHUTDOWN behind such frames read before it is
taken (#1278). It also holds a frame from before its sender's window, so one read in one
poll with a stamped frame sent after it reaches ATOM second. A send stamped after the
`+inf` grant carries arrival `+inf`, which no grant releases. A hooked clock read after it,
such as a trace exporter's at shutdown, takes the LP's last finite clock plus the wall
seconds since the grant (`compass/core/runtime.py::served_clock`), so it stays finite and
never goes back.

Counting is exact: release and completion are per `(channel, seq)`, so a channel need not
be FIFO and arrivals on one channel need not be monotone — concurrent HTTP requests do
reorder through the router. The sequence number also asserts no duplicate.

Not chosen: CMB null messages (a standing stream on every idle channel, and the time
promise would have to travel on ATOM's own sockets); RTI message forwarding (ATOM's ZMQ
traffic would route through the CA, against D1); per-message acknowledgement (Samadi:
one extra message per message and a round trip before each grant).

At zero lookahead the strict rule grants nothing once every LP waits, and deadlock
recovery (below) grants one LP at a time: a single global event loop across processes —
correct, serialized, no parallelism. That is why zero-lookahead couplings stay inside one
LP (partition principle, above).

**Local grants** (on by default, `compass run --no-local-grants` turns them off; the
owner's ruling (c) on
[#2542](https://github.com/jgong5/ATOM/issues/2542#issuecomment-6539617449) and the
[#3086 ruling](https://github.com/jgong5/ATOM/pull/3086#issuecomment-6739389313)). A grant to an
LP without members, other than a recovery's, also carries a ceiling: the least of
`LBTS(i)`, `G` plus the LP's shortest cycle `min over j of D(i->j) + D(j->i)` less the
path slack (Grant rule), its earliest unreleased arrival, and the bound on simulated
time. Nothing reaches the LP below
it: a message not yet sent arrives at or past `LBTS(i)`, and one its own sends provoke at
or past the cycle; a time past the bound is asked for, and aborts as any grant past it
does. Its owner answers its own TAR and NER below the ceiling as the CA would and reports
each such step with its next request, with how many of that request's logged sends
preceded it; the CA keeps `N[i]` at the last grant meanwhile. The CA replays each step as
the grant its own request would have had: it registers the sends made before it, records
the reply with what it releases and counts the grant, so the step table and the grant
counts are those of a run with local grants off, which is why the run-file key is per-run. An
NER may ask for its messages ahead: every message registered for it below the ceiling goes
with the grant, and the owner releases each in the step that reaches it. A step outside
the LP's clock and ceiling, or past a message registered for it since, aborts the run.

The step table and the grant counts part from a run without local grants in one case
(#3767). An own TAR step that walks an arrival on an offering channel sent ahead to it
makes the sends its handler offers at that arrival, as the owner does under the
`ARRIVAL` grant (Grant rule), but reports one step, which the CA replays as one `TAR`
grant (`LPRuntime._own_step`, `ClockAuthority._replay`): one row and one grant where the
run without them has an `ARRIVAL` and a `TAR`. The sends, their stamps and what
`detect/scenario.py::_rows` reads, as it joins an `ARRIVAL` to the TAR it splits, are
the same. Not chosen: the own step splitting at the arrival and reporting an `ARRIVAL`
step, which `_replay` would take short of its target: the step table would match byte
for byte, for a split `_rows` joins again.

A DP group's LP gets its ceiling at a grant at which some members return while others
still ask later rounds (#2993): the least of `LBTS(i)`, `G` plus the LP's shortest cycle,
and the bound. The CA grants each later round below it at once, each its own grant, the
returned members standing in it, as they owe it, and holds each such member's reply until
the last of them, so that it carries what those rounds release to the member beside the
ceiling. When it pays its owed rounds, the member steps its own clock through those below
the ceiling, releasing each message in the step that reaches it, and reports the steps
with its send log: in its call for the rounds left, or with none left in a `REPORT` that
waits for no reply. Until it has, the LP's `N` is no later than that member's clock, as
its sends are stamped there and not yet logged. No step is replayed, since each round was
granted, and a request from such a member that does not report exactly those rounds
aborts the run.

**Wide local grants** (on with local grants by default, the owner's decision on
[#4432](https://github.com/jgong5/ATOM/issues/4432), `compass run --no-wide-local-grants` turns
them off; [#3968](https://github.com/jgong5/ATOM/issues/3968)). Three changes raise a ceiling:

- **The cycle term counts only the LPs that can react.** It is the least, over each
  channel `c` out of `i` to an LP `j` that is running, waits in NER, or is reached on an
  offering channel, of `L(c) + D(j->i)`; with every LP able to react, it is the static
  cycle. A message `i` sends on a channel that is not offering to `j` waiting in
  `TAR(T_j)` provokes nothing from `j` before `j`'s next grant: `j`'s owner is inside its
  call (I1), and its handlers send nothing (I4). That grant is at `N[j]` or later, and
  what `j` then sends reaches `i` at or past `N[j] + D(j->i)`, at least `LBTS(i)`, unless
  an arrival on an offering channel lowers `N[j]` first. Such an arrival ends a chain of
  sends. A chain starting at another LP's own event, or at a message already registered,
  lands at or past `LBTS(i)`. A chain starting at a send of `i`'s after its grant `G`, over
  a channel `c` to an LP `k`, lands back at `i` at or past `G + L(c) + D(k->i)` when `k`
  can react, a term the cycle counts, `j` reached on an offering channel included; when
  `k` waits in TAR on a channel that is not offering, this argument bounds it by
  `LBTS(i)` in turn. Every return through `j` therefore lands at or past the ceiling. An
  LP with members counts as unable to react only while it waits in TAR as a whole, every
  member in the round. The decode frontends of the 8P16D C1228 cell are the case: the
  static cycle runs through each one's engine and caps each grant near one SSE event's
  charge ([#3968](https://github.com/jgong5/ATOM/issues/3968), from
  [#4029](https://github.com/jgong5/ATOM/issues/4029)'s ranking).
- **A grant answering a TAR sends every message below its ceiling ahead**, as one
  answering an NER that asks for them does, so the next message to arrive no longer caps
  a TAR's ceiling. The owner releases each in the own step that reaches it
  (`LPRuntime._own_step`), and a frontend's event loop, which asks its NER without
  waiting on the reply, walks messages sent ahead by its own NER step instead
  (`compass/core/loop.py::CompassSelector.select`). A grant that sends messages ahead has its
  ceiling at or below the LP's earliest unreleased arrival on an offering channel, so no
  such message goes ahead: a TAR past a message sent ahead is granted its target, and an
  arrival there would have its offered sends registered only at the LP's next call,
  after other LPs may have moved past them. The TAR is granted that arrival first, as
  without a ceiling, and the step table is that of a run without local grants.
- **The distances follow the declared channel reactions** (D3.6,
  [#4144](https://github.com/jgong5/ATOM/issues/4144)). `D(j->i)`, and the cycle term's
  return past its first hop `c`, D3.6's `reach(c, i)`, are taken over the sends each LP's
  declaration allows (`ChannelTable.reaction_distance`, `ChannelTable.reach`), and LP
  `router`, which declares its own
  (`compass/engines/atom/topology.py::prefill_decode_table`), has its term in `LBTS(i)` split by the kind of its
  undelivered messages while it waits in NER (`ClockAuthority._declared_term`). A stream
  event pending at the router then holds a decode frontend at the event's way back through
  traffic, not at the router's relay hop. Under the key `decode_lead` the distances add
  declared delays, an LP that declares or promises takes one term per channel out in every
  state, and the cycle drops a first hop into an LP waiting in TAR only where that LP's
  term is the plain one (D3.7). Under D3.8's keys a floor per channel group raises a term on
  its covered channels, and a chain stops at a channel under a standing bound (D3.8).

#### Invariants

- **Safety (asserted, always on):** every message registered into LP *j* must have
  `arrival >= now[j]` at the CA; equality is that instant's next round (below). A
  backdated message **aborts the run with a full LP state dump**. It must not be a
  warning and must not be behind a flag.
- **Deadlock: detected and recovered, never aborted.** When every LP waits at the CA and
  the strict rule grants none — possible only with a zero-lookahead channel, once the
  finish (below), which the CA checks first, does not apply — the CA
  grants the LP with the least `(N, LP id)`: no other LP's `N` is smaller, so nothing
  earlier can reach it. PDES term: Chandy–Misra deadlock detection and recovery. A
  message that then arrives at the receiver's current instant counts toward that
  instant's next round, not as a violation: the CA asserts `>=`, and the LP sets
  `now = max(now, arrival)`. A stall the CA cannot see can only be a fault; it waits and
  prints one diagnostic after `DIAG_S` (D1's detector (2)). Never a quiet timeout that
  releases. (The prior arrival barrier's 120 s timeout released on a run that was
  invalid, the client printed "0 failed", and a day's conclusions came off it.)
- **A run finishes when no essential work is left** (#533). Housekeeping timers (the
  metrics push and refresh, uvicorn's server tick, keep-alive, the periodic scrape) are
  daemon deadlines: they fire as usual but do not keep the run alive. The CA keeps an
  essential horizon `H`, the largest TAR target, finite essential NER target or
  registered arrival seen so far, and grants a daemon deadline only once it is at most
  `H`. When every LP waits, nothing is undelivered, no essential target is pending and
  every daemon deadline exceeds `H`, the CA grants every LP `+inf`. The clock cannot tell
  a lost message from a finished run, so on its `+inf` grant the traffic LP raises unless
  every request it sent has its final response, naming those that do not (#534). On a
  server that serves several client runs this test ends a client run, and only the last
  one's end is the finish (Client runs, below).
- **Determinism:** ties at equal timestamps broken by `(time, LP id, channel, seq)`.
  Without this the 126-vs-189-decode-steps nondeterminism returns.

The grant rule relies on these invariants inside each LP:

- **I1** An LP's clock moves only inside its clock owner's CA call (TAR/NER), or under local
  grants in a step below its last grant's ceiling, which its next call reports. In a DP
  group's LP each member's clock moves only inside its own owner's call, to the common
  grant (above).
- **I2** In a CA call the owner holds no lock another thread of its LP needs; otherwise a
  handler thread deadlocks. Checked at `f87413a7a` by searching `atom/model_engine`,
  `atom/entrypoints/openai`, `atom/distributed` and `atom/utils` for
  `threading.Lock/RLock/Condition/Semaphore`, the serving-path locks are
  `PrefillScheduler._pending_lock` (`scheduler.py`) and
  `DecodeScheduler._prefill_lock`, both RapidServe;
  `CoreManager._lb_lock` (`engine_core_mgr.py::CoreManager._init_shared_state`) and `_control_send_lock`;
  the metrics exporter's `_lock` (`metrics/exporter.py::AtomMetricsExporter`); and the KV-event
  publisher's `_lock` (`distributed/kv_events.py::ZmqEventPublisher`). Each is held only in a short
  `with` block, none around a CA call site; an AST test asserts no TAR/NER call sits
  lexically inside a `with ...lock` block.
- **I3** One sending thread per channel (a ZMQ socket is not thread-safe either).
- **I4** Receiver and handler threads produce no cross-LP message; only the clock owner
  does, directly or by registering on a `RelayQueue`. A handler, or a thread it wakes,
  that would send *offers* the send instead (`atom/utils/clock.py::LPRuntime.offer`): the
  owner makes it once that handler is back at its wait point, stamped at the arrival of
  the message it was given, before it releases the next; any other offer, at the owner's
  next clock call. Checked: the frontend output thread, `_recv_prefill_done` and
  `_recv_block_assignments` send nothing inside the simulation window; the engine input
  thread sends nothing, and offers an arrival's tier lookup
  (`EngineCore._offer_tier_lookups`: D6.2, and `lmcache_mp` under
  `OFFLOAD_MP_LOOKUP_THREAD`, whose lookup driver's passes are offers too,
  `kv/lmcache_mp.py::_OwnedDriver`); and the simulated KV connector sends only from
  scheduler-side hooks on the step loop (D6).

#### Client runs: termination in a federation open to clients

A server outlives its client and serves client runs one after another, each a client
started apart (`13` D80). The finish above is termination detection, and on such a
server it detects less than the end of the run.

**The PDES concept.** A distributed computation has terminated when every process is
passive and no message is in transit (Dijkstra and Scholten 1980; the counting form,
Mattern 1987). The CA is the centralised detector: every LP's state reaches it in a
request and it counts every message, so the finish's test is that predicate. It means
termination only in a closed system. A server open to clients is not one: after the test
holds, a new client can still send. HLA's federation management is the standard shape
for that case, and Compass takes it as it stands:

- **A federate joins and resigns** (Join and Resign Federation Execution). The traffic
  LP is the run's *client*: the CA is built naming it, and it alone joins and resigns.
  Server LPs join once, at startup.
- **A late joiner regulates time from a point none of its messages can precede** (Enable
  Time Regulation hands it its logical time). A client binding gets in the bind's reply
  the client row's clock and the next sequence number of each channel out of it. Its
  first send arrives at that clock plus the channel's lookahead, in no LP's past, and
  sequence numbers run on across client runs, so counting stays exact and no receiver
  resets anything.
- **A federation ends by an explicit act, not by quiescence** (Destroy Federation
  Execution). Here the act is stated before the run: the run file's `client_runs`, the
  number of client runs the server serves, 1 when absent and `null` for a server that
  serves until it is stopped.
- **A boundary every federate acts on is a synchronization point** (Register, Announce
  and Achieve Synchronization Point). The end of a client run is one.

**The rule.** When every LP waits and none is grantable, the open client run ends at
`E`, the latest LP clock.

1. If it is the last client run the run file declares, the CA finishes the run as above.
2. Otherwise the CA announces the end in one round. The client is granted `+inf`, which
   resigns it, and on which it raises as above unless each request it sent has its final
   response. Every server LP, and every member of one, is granted its own clock with
   nothing released, marked as the end of client run `k`, counted from 0. It hands in its
   part of the summary and asks for time again, which achieves the point. No clock moves.
3. The client's row then runs at `E`, as the first client's runs at 0 before it binds,
   holding every LP at `E + D(client->i)`. The CA cannot find every LP waiting again until
   a client has bound, so it announces each end once and grants nothing between client
   runs: every daemon deadline stays above `H`, and virtual time stands at `E` until the
   next client's first send.
4. The connection of a client granted `+inf` may close and the next client binds the same
   LP. A connection that closes at any other time still ends the run
   (`clock_transport/service.py::_Server._loop`). The bound on simulated time bounds the
   server's clock across client runs.

**What a later client run meets.** Virtual time does not pass between client runs, so
the next starts at `E` with every server LP idle, as a fresh server's first starts at 0
(`13` D80). What carries over is state: the prefix cache earlier client runs left
(`03` D13); the phase of daemon timers, which make no scheduling decision; request ids,
which pick the token a simulated step reports
(`atom/compass/runner/step_output.py::DeferredTokenStream`); and the stream
detokenizer's audit count, which charges a decode to the first stream update of a fresh
server and to every `audit_every`-th after it
(`atom/entrypoints/openai/streaming_dispatch.py::_DeltaReuse`). Traces sharing no prefix
block with an earlier client run take the steps a fresh server takes, shifted by `E` to
rounding; their stream differs from a fresh server's only by the audits that fall
elsewhere.

**Its summary.** Once every server LP has handed in at the end of client run `k`, the
CA's host writes the step table and client run `k`'s summary: its index, start and end;
steps, predicted seconds, the seconds by method, refusals and
`coverage_report` over its own steps, as each LP's hand-in less its hand-in at client run
`k - 1`'s end; and final clocks, grants and wall seconds as the server's at `E` (`13`
D80). The finish also writes the server's summary over its whole life (D3.5). A server
stopped between client runs, by a kill, has written every ended client run's summary.

**Not chosen.**

- *Ending the client run when its connection closes.* A close is not a time, and the
  clock cannot tell a lost message from a finished run (#534); only the test above says
  the client's work is done.
- *Restarting virtual time at 0 for each client run.* Server LPs keep timestamps in their
  state, a request's arrival and their timers among them, which a restart would put in
  the future.
- *Reading the hand-ins only at the finish.* Their counts would not split by client run,
  and a server stopped by a kill would leave no summary of the client runs it served.

#### Lookahead sources

Every one is physical and configurable, which is also a project requirement
(interconnect must be configurable and not read from a device). Lookahead is stated
**per channel**, not per LP pair: one pair of LPs can have several sockets between them,
and one LP can span several processes. A channel is one real communication path from a
sending endpoint to a receiving endpoint, named `src->dst:kind#inst`. Only channels the
real deployment already has: the simulation adds none, and stamps ride in existing
headers or fields. A component the simulation replaces reproduces the real component's
channel — same endpoints, message and trigger. D3.7's key adds two where a declaration
needs one, each a link with its own lookahead and seqs on an existing path: traffic's
cancels and a prefill engine's finishing outputs. The table is the channel list: wrapping an
unknown channel name raises.

Receive mode: **thread** — a transport or handler thread receives, and the owner releases
each message in `_step_through` and waits for it to be handled; **inline** — the owner
receives it itself, at its own receive point.

| Channel | Sender | Receiver (mode) | Lookahead |
|---|---|---|---|
| `traffic->frontend:http` | Compass traffic source | event loop (inline) | `admission_s`, the HTTP transport alone, client send to the ASGI app call (#1381): the loop's intake after that call is the host laws' `http_intake`, charged by `HttpChannel` (`06` D33). Prior work measured 13.7 ms end-to-end, worth ~4 points of TTFT. 1P+1D adds the router hop. |
| `frontend->traffic:stream` | event loop, writing the SSE stream | traffic source (inline) | `stream_s` |
| `frontend->engine:request#dpN` | event loop, `engine_core_mgr.py::CoreManager._send_request` | engine input thread, `poller.poll()` in `engine_core.py::EngineCore.process_input_sockets` (thread) | `ipc_s` |
| `frontend->engine:control#dpN` | event loop, `engine_core_mgr.py::CoreManager._send_control`. Its second writer, the frontend output thread sending SHUTDOWN (`process_outputs_socket -> CoreManager._shutdown_engine_core_rank`), runs only outside the window | same (thread) | `ipc_s` |
| `engine->frontend:output#dpN` | step loop `put` on the `RelayQueue`; output thread sends (`engine_core.py::EngineCore.process_output_sockets`) | frontend output thread, `poller.poll()` in `engine_core_mgr.py::CoreManager._create_output_thread` (thread) | `ipc_out_s` |
| `frontend-P->frontend-D:relay` | frontend-P's event loop writes prefill's JSON; the router moves `kv_transfer_params` into the decode request (D2) | frontend-D's event loop (inline) | `router_s`, the router's per-request forward cost (D7) |
| `engine-D->engine-P:kv_write_req` | decode step loop, in the scheduler-side hook `update_state_after_alloc` (`scheduler.py::Scheduler._notify_connector_after_prefill_alloc`); Mooncake's write request, sent from the engine process rather than the worker. For a request that finishes before its write request, aborted while it waits, the scheduler-side `request_finished` (`scheduler.py::Scheduler._cleanup_aborted_load`) sends instead the notice that none will come, which retires prefill's send claim (Mooncake's `MSG_ABORT`) | prefill step loop, drained in `process_completions` (`scheduler.py::Scheduler._update_from_kv_xfer_finished`) (inline); under prefill PP the head's, `engine-P-pp0` (D6) | `kv_write_req_s`, a stated request latency (D6) |
| PP stage to stage: `meta`, `tokens`, `kv_status` | stage loop, `pp_transport.py::PPStageTransport.send_metadata` / `send_tokens` / `send_kv_status` | the stage loop's own poll and receive (inline) | stated IPC delay: each is one ZMQ message, as on the frontend channels; the head's batch to stage `k` is `meta#pp<k>`. The hidden states between stages are `pp_data` (`15` D91). |
| `engine-P->engine-D:prefill_done` (RapidServe only, in neither M1 nor M2) | prefill step loop, direct send in `engine_core.py::PrefillEngineCore._process_engine_step` | decode handler thread `DecodeEngineCore._recv_prefill_done`, `sock.recv()` (thread) | stated IPC delay |
| `engine-D->engine-P:block_assignment` (RapidServe only, in neither M1 nor M2) | decode step loop, direct send in `engine_core.py::DecodeEngineCore._send_block_assignment` | prefill handler thread `PrefillEngineCore._recv_block_assignments`, `sock.recv()` (thread) | stated IPC delay |
| `engine->lmcache:lookup#dpN`, `engine->lmcache:transfer#dpN` and their replies (`ATOM_KV_OFFLOAD=lmcache_mp` only) | D6.1 | D6.1 | stated `lmcache_ipc_s` |
| `engine-P<i>->mooncake_store:lookup#dpN` and its reply, `engine-P<i>->mooncake_store:transfer#dpN` (`mooncake_store` only) | D6.2 | D6.2 | `store_rpc_s`, half of the fitted `lookup_s`'s fixed term |

Each hop's lookahead is the run-file key of its name, which `drive/runfile.py` writes
from the `hops` of the `host_laws` entry (`09` D54): `admission_s`, `ipc_s`,
`ipc_out_s`, `stream_s`, `kv_write_req_s` and `router_s`. A prefill-decode run takes each
side's from its own instance's entry, the one fitted under that instance's engine config:
the top-level keys are prefill's, `decode_hops` holds decode's `ipc_s`, `ipc_out_s` and
`stream_s`, and the write request, received by prefill, and the router's forward are
prefill's. A hop no entry
states takes one floor, 2^-14 s (`compass.core.clock.channels.HOP_FLOOR_S`), and the run summary lists it under
`unmeasured_hops`. Not 0 s: a zero lookahead puts every serving run on the
deadlock-recovery path (Invariants). Each hop is one value, the delay it charges.

The RapidServe rows exist only under `--enable-rapidserve` (D2), whose prefill and decode
`EngineCore`s are two engine LPs of one deployment; they are the only channels received
by a handler thread. No M1 or M2 channel is.

The 1P+1D channel list at DP1, M1's stage 1b (M2's DP-attention sides carry each engine
channel once per rank, `#dp0` to `#dp7`):

- `traffic->frontend-P:http` and `frontend-D->traffic:stream`, both through the router;
- `frontend-P->frontend-D:relay`;
- `frontend-P->engine-P:request#dp0`, `frontend-P->engine-P:control#dp0`,
  `engine-P->frontend-P:output#dp0`;
- `frontend-D->engine-D:request#dp0`, `frontend-D->engine-D:control#dp0`,
  `engine-D->frontend-D:output#dp0`;
- `engine-D->engine-P:kv_write_req`.

Mooncake's write-done message is not a channel: both ends compute its time (D6). Under
prefill PP, Mooncake's decode-to-prefill `MSG_RELEASE` is not a channel either: it follows
only writes both ends already see, so both compute its time too (D6, owner ruling on
#1385).

**Declaring a lookahead floor on every channel is a design commitment, not a constant to
tune later.** Zero lookahead is correct under the grant rule above but serializes
everything.

### Sizing

PP8, 27B, ~10 ms step, 300 s modelled run: ~30k steps x 8 stages ~= **240k grants**. At
~50 us per local IPC round trip, ~12 s of overhead against a 300 s real run — still
~25x. For M1 and M2, with 3-5 LPs, the grant traffic is negligible.

**PP is therefore an efficiency concern, not a correctness concern.** It is also
single-node only (every PP address is ZMQ IPC, `engine_core_mgr.py::CoreManager.__init__`), and ATOM
*rejects* PP+DP and multi-node DP+PP (both in `CoreManager.__init__`). Defer it on scope
grounds.

### Open issues

- The ~50 us per grant in Sizing above is the old estimate. The grant cost is measured in
  [Sizing against a measured workload](#sizing-against-a-measured-workload); PP8's
  sizing has not been redone on it.
- Whether the CA should be a process or a thread in the API-server process is open. A
  separate process is cleaner for the PD case where the API server is not obviously the
  right host.
- PP's microsecond lookahead will make the CA the bottleneck. When PP arrives after v1,
  re-evaluate option B for the PP sub-graph specifically.

---

## D3.1. Clock Authority deployment and scalability

### Problem

The CA is a logical service. Where it runs, and whether one instance can serve a
deployment that grows from one container to many nodes, is a separate decision from the
protocol itself.

### The finding that settles the sizing: LP count does not scale with hardware

A DP group is **one** LP however many ranks it holds, because it already
`all_reduce`s every step (`engine_core.py::DPEngineCoreProc._sync_dp_state`). A TP group is **one** LP however
wide, because its workers are slaved by a blocking RPC (`async_proc.py::AsyncIOProcManager.call_func`) and hold no
clock. Adding GPUs to either does not create a time domain.

Every ATOM deployment is two LPs: its API server's event loop (the frontend LP) and its
engine's step loops, one per DP rank, together the engine LP; plus one traffic LP per
run (D3). Beyond that, only these create an LP:

1. a **PD role boundary** — prefill fleet vs decode fleet, each its own deployment
2. a **PP stage**, which replaces the engine LP with one LP per stage
3. an **independent replica** behind the router. `.github/scripts/atomesh/pd_server_atom.sh`
   deploys *xP* prefill servers and *yD* decode servers, each an independent deployment
   with its own `Scheduler`, none synchronizing with the others. With more than one
   replica per role the router chooses among them and is LP `router`, as under
   `--dp-aware`; in 1P1D without `--dp-aware` it is transport (D7,
   `compass/engines/atom/topology.py::prefill_decode_table`).
4. **RapidServe** (`--enable-rapidserve`, never with `--disagg-constrained`), which
   replaces the engine LP with two, `engine-P` and `engine-D`
   (`compass/engines/atom/topology.py::_rapidserve`); the RapidServe row of D3's LP table says why.

| Deployment | GPUs | LPs |
|---|---|---|
| M1, #627 stage 1: TP1, one server | 1 | **3** |
| M1, #627 stage 1b: TP1 prefill + TP1 decode, two containers on one node | 2 | **5** |
| M2: DeepSeek-V4-Pro 1P+1D, one container per node, TP8 on each side, DP-attention where the nightly cell sets it; the EP8 step the same | 16 | **5** |

After v1 (`16` D95), kept as sizing:

| Deployment | GPUs | LPs |
|---|---|---|
| TP8 + PP4, one server | 32 | **6** |
| 8 prefill + 8 decode replicas, each TP8 | 128 | **34** |
| ... the same with PP4 | 512 | **82** |

The replica rows are traffic + router + 16 deployments of 2 LPs (34), or of a frontend
and 4 stages (82).

### Sizing against a measured workload

The prior 27B cc-traces run executed 106 prefill + 4,346 decode steps over 267 s of
modelled time — about **4,450 events per LP**. A frontend LP is counted at the same rate:
it takes one delivery per engine output step plus its requests' HTTP events, so it is
about as busy as its engine. That is an assumption, not a measurement.

The CA's cost was measured on 2026-11-01 with `scripts/compass/ca_grant_cost.py` over
`aea9b15b5`'s clock and `tcp` carrier: one CA process over N synthetic LPs, each LP its
own process and one lookahead from every other, asking `TAR` one step past its clock
1,000 times. At a lookahead of one step each round is a barrier, an LP granted only once
every other has asked, so each request rescans every waiting LP's LBTS: the O(LPs²) worst
case. **Local**: CA and LPs on hjbog-srdc-18 (224 CPUs, shared, load 27 to 53), over
loopback. **Cross-node**: CA on hjbog-srdc-18, LPs on hjbog-srdc-39. CPU is the CA
process's, every thread, per request served; the two columns' runs are independent. The
round trip is an LP's, from its `TAR` to its grant, p50 with p10 to p90.

| LPs | Grants per run | CA CPU per request, local / cross-node | CA CPU per run | Round trip, local | Round trip, cross-node |
|---|---|---|---|---|---|
| 3 | 13k | 43 / 46 us | 0.6 s | 132 us (129 to 139) | 275 us (267 to 327) |
| 5 | 22k | 63 / 55 us | 1.4 s | 272 us (238 to 385) | 394 us (377 to 430) |
| 34 | 151k | 179 / 169 us | 27 s | 5.4 ms (5.2 to 6.3) | 5.3 ms (5.1 to 6.2) |
| 82 | 365k | 600 / 605 us | 219 s | 43.5 ms (42.2 to 49.5) | 43.0 ms (41.7 to 49.7) |

CA CPU per run is the grants times the local figure. These replace an estimate of 50 us
per grant at local IPC and 500 us cross-node. With a lookahead of two steps, so an LP may
run one round ahead of the slowest, the CA's CPU per request is 54 to 67 us at 3 and 5
LPs, 100 to 106 us at 34 and 167 to 255 us at 82.

Against the **cost model on the same steps**: previously measured at **4.3 ms per step**
with the bound allocation carried in the cache key (2.3 ms with a shape-only key, but
that key is unsound — a second valid allocation for the same shape moves 64 of 2,439
operator signatures; 41.7 ms with no cache at all). 4,450 steps x 4.3 ms = **~19 s per
LP, running in parallel across LPs.**

**At the milestones' 3 and 5 LPs, the CA's whole run is 3% and 7% of that pricing, and
an LP's grants (4,450 round trips) are 3% and 6% of it locally, 6% and 9% cross-node.**
The simulator's own pricing still dominates there, by 10x or more, and optimising the time
protocol before the cost model would be optimising the wrong thing.

**At the replica scale the CA dominates.** Under the barrier, its 34- and 82-LP runs take
27 s and 219 s of one CPU, serialised, beside the 19 s of pricing each LP does in
parallel; at 34 and 82 LPs the round trip is the CA serving every other LP's request in
turn, so the cross-node hop no longer shows. One CA serves at most the inverse of its CPU
per request: ~23k requests/s at 3 LPs, ~1.7k/s at 82, against the ~19k/s the 82-LP case asks
(365k grants over the ~19 s the pricing takes). Before the replica rows run, the LBTS
scan per request must stop growing with the square of the LPs, or the CA must split as
Option B below describes.

**Measured again on 2026-11-26, after the in-place LBTS
([#4231](https://github.com/jgong5/ATOM/issues/4231)).** `ca_grant_cost.py` on pit2-p03-g27
(AMD EPYC 9575F, Python 3.12 in `rocm/atom-dev:nightly_202611240650`, CPUs 0-63, shared with
other runs: load 46 to 207, those CPUs 15% to 72% busy), at `a0d1ad600` and with #4231
reverted: `a0d1ad600` with `_lbts` back to its body before #4231, the minimum over
`_row(i)`, whose terms still include #4144's declared ones, which this table never declares.
`tcp` is the CA process, every thread, as above; `direct` serves the same requests through
the authority's `on_request` alone, in one thread with no carrier. Each figure is the median
of three runs, each paired with the other arm's in the same window; per run is the request
figure times 4,450 per LP. The host and the Python differ from hjbog-srdc-18's, so the two
tables compare only within themselves.

| LPs | `direct`, in place / reverted | `tcp`, in place / reverted | CA CPU per run, `tcp` in place / reverted | `direct` per run, in place / reverted |
|---|---|---|---|---|
| 3 | 5.6 / 6.7 us | 28 / 31 us | 0.4 / 0.4 s | 0.07 / 0.09 s |
| 34 | 58 / 89 us | 110 / 130 us | 17 / 20 s | 8.7 / 13 s |
| 82 | 133 / 264 us | 257 / 444 us | 94 / 162 s | 49 / 96 s |

`direct`'s replies have one sha256 in both arms at each size (`f4d4a332...` at 3 LPs,
`7005c7df...` at 34, `9971910d...` at 82), so the in-place LBTS grants what the row minimum
did, call for call. In `direct` at 82 LPs, cProfile puts `_lbts` at 49% of `on_request`'s
time in place and 88% reverted, and `_grant_due`, which calls it, at 96% and 99%. In place,
`_grant`, whose reply names each of the LP's 81 inbound channels, takes 31%, and the sort and
lists `_grant_due` builds on each pass take 15%. cProfile charges each call, so it weighs
`_lbts`'s 41 calls a request above `_grant`'s one.

The in-place LBTS halves the authority's own work at 82 LPs, and the run still takes 94 s of
CA CPU beside ~19 s of pricing: 257 us a request against the 52 us that pricing allows. The
pricing is the 4.3 ms a step above, measured on a host this section does not name, so the
gap mixes hosts; the authority alone, 133 us, exceeds the 52 us either way. The carrier is
the largest part of the gap, 257 - 133 = 124 us. The selector serve side, which the run-file
option `select_serve` turns on, takes most of it. In a later window at load 152 to 179, three
runs each, medians: this probe's `serve` with `clock_transport.serve`'s `select` on, set by a
wrapper since the probe has no option for it, took 187 us a request, with reader threads
289 us, and `direct` 142 us, a carrier of about 45 us against 147 us.
The run commands turn the option on unless `--no-select-serve`
([#4432](https://github.com/jgong5/ATOM/issues/4432)). Behind it
the authority alone still exceeds 52 us, its LBTS scan first.

### Options

**A. Single CA with a hierarchy-ready interface.** One instance. Deployed as a thread in
the API-server process for the single-node case, or as a standalone process addressed by
`host:port` for multi-node — the same shape as `--data-parallel-master-ip`. The LP-facing
interface is identical in both.

- *Pros:* zero deployment cost single-node; one address to configure multi-node; one
  choke point that knows global state, which is where the safety assertion, the stall
  diagnostic, and a "who is holding up the simulation" query naturally live. A node-CA can
  later slot between an LP and a root CA without either side changing, because a node-CA
  runs the same algorithm as the root — the CA is recursive.
- *Cons:* a single point of failure. Acceptable: its failure is a hang, which is loud,
  and a simulation is a batch job rather than a service.

**B. Hierarchical CA built now.** Node-local CA per physical node, root CA over them.

- *Pros:* cross-node grant traffic drops from O(LPs) to O(nodes). The correct end state
  at the replica scale, where the sizing above measures one CA outweighing the pricing
  from 34 LPs.
- *Cons:* two levels to debug and a global-min protocol to get right, at a scale no
  milestone reaches. The sizing above says this is premature.

**C. No CA — carry time on a Compass-owned `torch.distributed` collective.**
`all_reduce(MIN)` over a Gloo group built with ATOM's existing
`stateless_init_torch_distributed_process_group` (`utils/distributed/utils.py`).

- *Pros:* no new process; scales exactly as `torch.distributed` scales; the collective
  **is** the barrier, so the safety property is structural rather than asserted.
- *Cons, and the first is probably disqualifying:* a Gloo `all_reduce` requires every
  rank to call it, and **a blocked LP cannot**. An LP parked in `zmq.recv` awaiting a
  peer's message would need a separate time-service thread sharing mutable `now`/`next`
  with its main thread under a lock — a concurrency hazard placed exactly where silent
  failure is most expensive. It also gives up the single choke point for the safety
  assertion and the stall diagnostic.

**D. Single CA with no hierarchy provision.** Least code now; if a hierarchy is ever
needed the LP-facing interface changes, which touches every LP.

### Decision

**Option A — a single CA with a hierarchy-ready interface.**

Requirements that follow, and they are cheap only if honoured from the start:

1. The LP-facing interface must not name the CA's location or its level. An LP knows an
   endpoint, nothing more.
2. The CA's own interface to *its* peers must be the same as its interface to LPs, so a
   node-CA is a CA whose "LPs" are other CAs.
3. The channel table must be addressable by LP and channel name, not by index, so
   inserting a level does not renumber anything.
4. Partition guidance for a future hierarchy is already implied by the topology, and
   matches what SimAI's auto-partitioner does (it cuts p2p links whose delay is at or
   above the median): **PP stages have microsecond lookahead and must stay under one
   node-local CA; PD role boundaries have millisecond lookahead and are the cheap links
   to cross a node.** The hardware already lays out that way.

### Where the CA runs: both, selected by one flag

Settled: **two deployment forms of one implementation, not two implementations.**

| Form | When | How it is reached |
|---|---|---|
| **Co-hosted in the API-server process** (default) | single-container runs — M1's stage 1, M2's first gate (#627 stage 2), and every calibration or debug run | the LP's endpoint resolves to an in-process transport; no socket, no extra process to start or reap |
| **Standalone CA server** | multi-container and multi-node runs — M1's stage 1b, M2, and anything with an Atomesh router between roles | `--compass-clock-endpoint tcp://host:port`; the CA is its own process, started before the engines |

This is cheap precisely because requirement 1 above already forbids the LP-facing
interface from naming the CA's location. The two forms differ only in which transport
the endpoint resolves to. The in-process form is *not* a shortcut that skips the
protocol — the same grant rule, the same channel table, the same `(channel, seq, arrival)`
stamps —
so a bug found in one form is a bug in the other, and the cheap single-container runs
are a real test of the expensive multi-container path.

Default co-hosted rather than always-standalone because the overwhelming majority of
runs are single-container, and a standalone CA there is one more process to start,
supervise and leak. Standalone for 1P+1D because neither container is obviously the
right host and making one of them the clock owner would give the two roles asymmetric
failure behaviour that the real deployment does not have.

**What must be true for this to stay one implementation:** the co-hosted form must not
acquire an in-process fast path that bypasses what detector (1) above reads: the
`(channel, seq, arrival)` stamp on each frame and the `(channel, seq)` set each grant
releases. If either stops travelling in-process, the single-container runs stop testing
the property they are supposed to be testing.

### Open issues

- The CA is the only component that knows every LP's virtual time. It should therefore
  own the global timeline log and the stall diagnostic. That makes it an observability
  component as well as a coordination one, which is a benefit but also means its output
  format is part of the acceptance evidence and should be designed, not improvised.

---


---

## D3.4. Determinism: what a simulated run must reproduce, and what it need not

### Problem

`08` T26 asks for bit-reproducibility as a test, and the whole paired-comparison protocol
leans on it: a simulated side that disagrees with *itself* between runs cannot be compared
with a real side at all. But a multi-process simulator has several genuine sources of
non-determinism, and demanding that all of them vanish would mean rebuilding the process
model that D1 deliberately kept.

### The distinction that makes this tractable

> **Wall-clock interleaving may vary between runs. The sequence of
> `(LP, virtual time, event)` may not.**

Nothing downstream reads wall time. Every graded number, every step-table row and every
artifact is a function of virtual time, so reproducibility is a property of the *virtual*
schedule and of nothing else. Two runs may take different real durations, issue grants in
different real orders, and schedule their threads differently, and still be identical
runs.

### The sources, and what each needs

| Source | Deterministic? | What makes it so |
|---|---|---|
| **Grant order at the CA** when two LPs are eligible at the same virtual time | **not by default** — real arrival order decides | **Tie-break by LP identity, never by arrival order.** The CA holds a total order over LP ids and grants in it; messages released at one instant go in `(channel, seq)` order. This is the single most important rule here, and it costs one comparison. |
| **Cost model output** | yes, if the backend is pure | no iteration over a `dict` or `set` whose order depends on insertion or on object identity; a fixed summation order over IR nodes, since float addition is not associative |
| **Speculative acceptance draw** | already handled | `14` D83: one host draw seeded from the step counter, not `world_size` draws that must agree |
| **`dict` iteration** over request or block ids | **yes** | insertion-ordered since Python 3.7, and insertion order is the schedule's order, which is itself deterministic |
| **`set` iteration** | **NO — and this is the trap** | see below |
| **Thread scheduling inside an LP** | irrelevant **only under D3's delivery rules** | without in-transit counting and TSO delivery (D3 grant rule), a race inside the LP decides which drain sees a message and at what logical time a handler thread runs; with them, a handler runs only on a released message, at its timestamp, while the owner waits |
| **Timers due at one instant on the frontend's event loop** (D5.1) | **not by default** — asyncio's timer heap compares deadlines only, so equal ones fire in an order the heap's history decides, which a timer that changes nothing else, such as a cancelled keep-alive timeout, can change (#1338) | **They fire in the order they were set.** `CompassEventLoop.call_at` (`compass/core/loop.py`) pushes each timer as a `_Timer`, ordered by deadline, then by a counter it takes when set; `call_later` and `asyncio.sleep` go through it. A tokenizer result is one such timer (`06` D33). |
| **Deliberately-real clock reads** (transport; bounds the CA cannot reach) | irrelevant | they never enter the virtual schedule. Metrics are not in this row (D1 detector (3)) |

### `set` is the trap, and it is worse than "unordered"

`dict` preserves insertion order; **`set` does not, and its order is not even stable
between processes.** Iteration order follows hash values and the insertion history that
produced the table's layout. For the ids Compass actually holds:

- **string ids** — request ids, block hashes, LP names — are hashed with
  **`PYTHONHASHSEED` randomisation**, on by default. So a `set` of request ids iterates
  in a *different order in every process*, and two runs of one configuration diverge with
  no code change at all.
- **integer ids** hash to themselves, so a small-int set looks stable — which is worse,
  because it works in testing and then reorders the moment the values spread out or the
  table resizes.

This is the one source in the table that produces a divergence with nothing to point at:
no error, no warning, and a diff between two runs of identical code.

**Rule: no `set` iteration on the simulated path.** Where set *semantics* are wanted, use
a `dict` with `None` values as an ordered set, or sort explicitly at the point of
iteration. Membership tests against a `set` are fine — it is only iteration that leaks
order.

This is mechanically checkable, so it joins the CI clock-source lint of D3.2 as a second
rule in the same check rather than a convention anyone has to remember.

### The rule, and the test

**Rule:** the CA's grant order is a total order over LP identity, and ties at one instant
fall to `(time, LP id, channel, seq)`; the cost backend is a
pure function of its `batch_view`; and no simulated-path code iterates a `set` or any
container whose order depends on object identity.

**Test** (this is `08` T26, now with a mechanism): run the same configuration twice and
diff the step tables byte for byte. It is CPU-only, it needs no GPU, and it belongs in CI
from the first stage that produces a step table — because the failure it catches is one
that gets *much* harder to localise once several tracks are contributing.

**What the test does not cover:** a run that is reproducible and wrong in the same way
twice. Determinism is a precondition for comparison, not evidence of fidelity.

---

## D3.5. Observability: the Clock Authority owns the timeline

### Problem

D3.1 records that the CA is the only component that knows every LP's virtual time, and
that it should therefore own the global timeline log and the stall diagnostic — and that
*"its output format is part of the acceptance evidence and should be designed, not
improvised."* This is that design. It is deliberately small.

Note the boundary with `11`: that topic covers ATOM's **Prometheus engine metrics**, which
describe the *simulated system*. This covers the **simulator itself** — whether the run was
valid, not what the modelled engine did. Different consumers, different lifetimes, no
overlap.

### Three outputs, and nothing else

**1. The timeline log.** One append-only record per granted advance:

```
  lp_id . virtual_time_from . virtual_time_to . event . detail
```

Written by the CA because it is the only place with a consistent global view, and the
only place where the ordering is authoritative. It is what makes a causality report
actionable: when the straggler check (D3.2) fails, the log already contains both LPs'
histories up to the violation.

**2. The stall diagnostic.** A stall the CA can see — every LP waiting at the CA, none
grantable under the strict rule — is not a failure: unless D3's finish applies, it
takes D3's recovery branch, and the timeline marks that grant as a recovery grant, the
one kind whose TAG guarantee is weaker (D3). A stall the CA cannot see can only be a
fault. The run keeps waiting, and after `DIAG_S` = 30 wall seconds without progress the
CA prints once, for every LP: its virtual time, its state (`running` / `TAR` / `NER`)
and target, the registered messages not yet delivered to it, and the `N[j] + D(j->i)`
term that bounds its grant. An LP stuck delivering a message it released prints its
channel, its sequence number and every thread's stack. An LP that has waited at the CA
for `DIAG_S` also prints the buffered frames no grant has released, which is where a
frame whose send was never registered sits when no later drain runs the straggler check.
None of these aborts. This is what makes a hang
diagnosable rather than merely silent.

**3. The run summary**, written once at the end of every run, an early end (an abort on
refusal, an engine that raises) included, and once at the end of every client run (D3,
Client runs), and carried in the run artifact:

| Field | Why |
|---|---|
| `schema_version` | two summaries are compared only at one format |
| `source_root`: ATOM's tree, or a snapshot's stamped commit, read when the authority is built | two summaries from different code are not one result; a tree with neither `.git` nor a stamp is refused before the run |
| grants issued, per LP | the protocol's own cost; the number that says whether PP degree is affordable |
| wall seconds vs simulated seconds | the speed result (`08`), and the only place the ≥5x target is measured |
| lazy traces: count and wall seconds | `02` — they consume real time inside a simulated run and must not silently degrade the speed result |
| causality detector state | straggler count (must be 0), stall diagnostics printed, clock-lint status |
| refusals: count and distinct reasons; predicted seconds by method (`seconds_by_method`), each with its step count and share; `coverage_report` | `08` D50.1: any refusal makes the run a coverage report, no share of seconds by method does; analytical and declared seconds are reported, not gated, and unvalidated ones are graded by cost accuracy (`08` D47) |

### Rules

1. **The timeline log is off by default and costs nothing when off.** It is a debugging
   and evidence artifact, not a per-step tax; at millions of grants it would dominate a
   fast run. The *summary* is always written, an early end included — it is small and it
   is what the acceptance gate reads.
2. **The summary is part of the run artifact, not a log line.** `13` D81's rule applies:
   recorded by value, so a result can be audited without the machine that produced it.
3. **Each quantity is counted in one place.** The summary, the step table and the
   timeline read it and do not count it again. The refusal denominator once counted the
   engine's clock rows while the refusals were counted per priced step.
4. **The summary does not copy the simulated system's latency and throughput.** TTFT,
   ITL and request counts stay in the benchmark's own output and ATOM's metrics (`11`).

### Open issue

- The timeline log's volume at PP degree > 1 is unestimated. Grants scale with PP stages
  and with the microsecond lookahead between them, so the log could be very large exactly
  where it is most wanted. Recorded as **T70**.

---

## D3.6. Overlapping LPs' wall work: channel reactions

**Status:** designed 2026-11-25 for [#4135](https://github.com/jgong5/ATOM/issues/4135);
built under `--wide-local-grants` by [#4144](https://github.com/jgong5/ATOM/issues/4144).

### Problem

A conservative protocol overlaps LPs' wall work only as far as their ceilings and LBTS
let them run apart in simulated time. [#4029](https://github.com/jgong5/ATOM/issues/4029)'s
run 2 of the 8P16D C1228 recipe (4 P instances at DP2, 4 D instances at DP4, LP `router`,
LP `mooncake_store`; tree a5691dd27 with #3996, #3997 and #4004) spends 6.03 wall seconds
per simulated second in its profiling window
([#4029's table](https://github.com/jgong5/ATOM/issues/4029#issuecomment-7151883313)).
#4029's walk of that window, cut into 300 s slices, counts 3,713 critical-path hops per
simulated second at 1.64 ms each, while the LPs' own work averages 1.6 cores, and puts
2,846 of the hops on the decode frontends
([the breakdown](https://github.com/wuhuikx/LLM-Booster/issues/596#issuecomment-7153595726)). Their ceiling is the local-grant rule's
`G + cycle` (D3, *Local grants*), and their shortest cycle runs through their engine,
`request` 9.57 us plus `output` 61 us. [#3968](https://github.com/jgong5/ATOM/issues/3968)
drops that cycle while the engine waits in TAR, which leaves the cycle through LP `router`:
`stream` in at 10.3 us, `relay` out at 1,490 us, 1.5 ms, about 22 of the frontend's
66.8 us stream events. The same 1.5 ms also bounds LBTS, as `N[router] + D(router->i)`:
the router waits in NER with the frontend's own stream events undelivered, so its `N` is
their arrival. Yet the router never answers a stream event with a relay.

### Scenarios

**A decode frontend streams one engine step's events while the router waits in NER**
(the requirement's second mechanism). `r` is a member's release, `T'` the engine's next
round:

```text
engine-D0 (waits in TAR(T'))   frontend-D0                    router (NER)
output at r ----------------->  NER grant at r+61us; its ceiling:
                                 today    G + 70.6us   (cycle through the engine)
                                 #3968    G + 1.5ms    (cycle through the router)
                                 D3.6     min(T'+61us, G + 3.06ms)
                                events e1..en: TARs of 66.8us,
                                own steps below the ceiling
                                stream e_k at t_k -----------> pending at t_k+10us:
                                                               bounds frontend-D0 at
                                                               t_k+3,061us, not +1,500us
                                ceiling reached: one CA call
                                reports the steps, sends logged
```

**A cancel through the router.** aiperf's hang-up at the end of its duration (D7,
*Cancels*) is why the router keeps `http` in, `relay` out:

```text
traffic                      router (NER)                    frontend-D0
cancel on http at c ------>  pending at c+10us: bounds
                             frontend-D0 at c+1,500us
                             its turn: relay at c+1.5ms -->  takes the cancel at c+1.5ms
```

Before traffic sends it, traffic's own term, `N[traffic] + 10us + 1,490us`, holds the same
bound.

**A DP group's step** (the requirement's first mechanism). Each member asks its step's
rounds up to its pull in one call (D3, member rule 1):

```text
engine-D0 (4 members)          CA                                 frontend-D0
each: TAR(end, releases,
      its pull), one call ---> `end` granted once LBTS > end;
                               LBTS: frontend-D0's reported
                               clock + 9.57us
                               a release below LBTS: granted
                               the next one waits .............> takes the output, steps
                                                                 its events, calls at its
                                                                 ceiling, that round + 61us
                               granted; the rounds a returned
                               member owes, below the ceiling:
                               granted ahead (#2993)
the next step's `end`, about 28 ms on: past any ceiling (cycle 70.6us)
```

A ceiling at every DP group grant would not move a round: a round that waits, waits on
LBTS, which a ceiling never passes.

### Decisions

1. **Builds on #3968, and rides its flag.** #3968's TAR ships messages ahead and its cycle
   counts only first hops that can react; this section changes the distances both use.
   Basis: code, `authority.py::ClockAuthority._ceiling_of` ships only for an NER that
   asked. Rejected: a flag of its own, a mode nobody runs: without #3968 the engine's
   70.6 us cycle still binds (principle: no generality for speculative needs).
2. **Channel reactions.** An LP may declare, per inbound channel kind, the outbound kinds a
   message there can provoke; an LP that declares none reacts on every outbound channel.
   `reach(c, i)` is the least lookahead from a message on `c`, at its receiver, to a
   message arriving at `i`, over the declared reactions; `D(j->i)` is the least
   `L(c) + reach(c, i)` over `j`'s outbound channels `c`. Basis: code,
   `atom/mesh/src/compass_router.rs` (module doc, `Lp::restamp`): each released message
   sends on its own kind alone, one message but under a chunked transfer, and a cancel
   on `http` goes on as `http` or `relay`. Rejected: counting the router unable to react
   while it waits in NER: it answers a relay or a cancel at once.
3. **Only the router declares**: `http` to `http` and `relay`, `relay` to `relay`, `stream`
   to `stream`, and `final`, a stream's last event under the stream bypass
   ([#4228](https://github.com/jgong5/ATOM/issues/4228)), to `final`. Basis: code. Traffic receives only `stream` and sends only `http`, so its
   declaration would be every reaction. A frontend sends to its engine on an output: the
   output thread re-feeds held requests
   (`engine_core_mgr.py::CoreManager._bp_dispatch_or_refill`). Rejected: a decode
   frontend's `output` to `stream` only, which that send breaks. Under D3.7's key traffic
   also sends `cancel`, and the frontends declare too: that re-feed runs on the output
   thread, which `LPRuntime.stamp_send` refuses as no clock owner (I4), so no run that
   completes makes it.
4. **Declared in the channel table**, by `ChannelTable.mark_reactions`, which
   `compass/engines/atom/topology.py::prefill_decode_table` calls where it declares LP `router`. Basis:
   principle, follow the project's conventions: `mark_offering` declares offering
   channels the same way, alike in every process. Rejected: the authority inferring it
   from LP names, a second source for one fact.
5. **LBTS keeps one term per LP that reacts on every channel, and splits a declaring LP's
   by reaction class.** For `j` without a declaration the term stays `N[j] + D(j->i)`, its
   undelivered messages each provoking what `j` itself can. While the router runs or waits
   in TAR, its term stays `N[router] + D(router->i)`. While it waits in NER, it is the
   least of its own events' term, `min(t, t_daemon) + D(router->i)`, and, per class, the
   earliest undelivered arrival on the class's channels plus that class's `reach`. Basis: code,
   `ClockAuthority._row` and `_n` keep `N[j]` per LP; for an LP without a declaration
   every class has the same distance. Rejected: per-channel terms for every LP: the same
   LBTS at more CA work per request.
6. **The cycle term is #3968's over `reach`**: the least `L(c) + reach(c, i)` over `i`'s
   outbound channels `c` whose receiver runs, waits in NER or takes `c` as offering.
   Basis: #3968's cycle rule, taken over decision 2's `reach`; code,
   `ClockAuthority._ceiling_of` adds the cycle to the grant. Rejected: `D` as today in the
   cycle, which keeps 1.5 ms through the router.
7. **No ceiling for an LP with members.** Run 2's later window (simulated 1890 s to
   1920 s): an `engine-D` LP takes 236 rounds per simulated second, and each of its members
   makes about 59 requests (the 16 decode members about 950 together), so one call already
   covers about 4 rounds. Basis: data, run 2's step table and frames; code,
   `ClockAuthority._grant_ahead`. Rejected: a ceiling at every
   grant of a DP group, a member-protocol change that saves no call (scenario above).
8. **No input points.** Letting an engine's rounds that read no input pass without LBTS
   would remove the ping-pong between a decode engine's releases and its frontend's reports.
   It relaxes D3's safety invariant and the straggler check on the request channels, and
   its gain is bounded by the engines' on-path hops, 247 of 3,793 per simulated second
   in run 2's later window. Basis: data, #4029's per-slice walk. Rejected for that cost.

The soundness argument. A message not yet registered into `i` ends a chain of sends. The
chain starts at an LP's own event, no earlier than that LP's own term (its clock while it
runs, its target in TAR, `min(t, t_daemon)` in NER), or at a message already registered.
Each later link is a send its sender makes in reaction to the link before, since I4 keeps
a receiver or handler from sending: it offers, and the owner sends at that message's
arrival. A reaction the sender's declaration rules out does not occur. So the chain
arrives no earlier than its start plus the least lookahead over chains the declarations
allow: `D(j->i)` from `j`'s own event, `reach(c, i)` from a registered message on `c`.
The cycle term covers chains starting at `i`'s own sends after its grant the same way,
and #3968's argument drops a first hop into an LP waiting in TAR. A stream event that
`BackdatedEvent` or the straggler check catches still aborts the run.

### Predictions on run 2

Low confidence (below). From run 2's step table and frames over simulated 1890 s to
1920 s, the later, slower part of its profiling window (6.72 wall s per simulated s,
3,793 hops, parallelism 1.55). A replay of the decode frontends' steps under each ceiling
rule gives their CA calls; it gives 7,979 per simulated second for today's rule, where
the frames count 8,251. The decode frontends' on-path hops are taken as the same share
of their calls as measured (0.358); the other groups' 837 on-path hops are kept. Wall is
the sum, over windows of the rule's frontend cycle, of the busiest LP's own work, plus
81 us per window, the figure that fits today's 6.72.

| rule | decode frontends' CA calls per sim s | critical-path hops per sim s | wall s per sim s | LPs' parallelism |
|---|---|---|---|---|
| today, measured | 8,251 | 3,793 | 6.72 | 1.55 |
| #3968 | 869 | 1,150 | 4.0 | 2.6 |
| #3968 and D3.6 | 543 | 1,030 | 3.5 | 3.0 |
| any protocol: traffic's own work | | | 1.73 | 6.0 |

Under D3.6 the decode frontends' calls left are 397 at the 3.06 ms cycle, 131 at their
engine's next round and 15 idle waits. The last row is a floor no protocol passes:
traffic, one LP, does 1.73 s of own work per simulated second, which
[#4116](https://github.com/jgong5/ATOM/issues/4116) cuts.

### Low confidence

The predictions above bound the gain from above. The replay restarts a decode frontend's
ceiling a full cycle past each of its calls. The protocol holds its LBTS at the first
stream event of its last window plus 3.06 ms, or 1.5 ms while the router runs, until
the router and traffic have taken that window. A frontend, router and traffic chain per
window adds calls and puts the router's and traffic's turns on the path; today's 70.6 us
cycle hides the gap, so the replay's fit to today does not test it. The flagged
prototype ([#4140](https://github.com/jgong5/ATOM/pull/4140)) grades them on a short
cell of the recipe: #3968 alone against #3968 with channel reactions, each against its
lane's base. No decision here rests on the figures: decisions 2 to 6 follow from the
bound they lift, decisions 7 and 8 from run 2's measured rounds and hops.

### Dependencies

No spike and no sync issue: the clock is Compass's own. #3968's flag and rule come first;
its PR lands before this one's. The router's per-event turns, 13,041 stream releases
per simulated second in run 2, wait for [#4117](https://github.com/jgong5/ATOM/issues/4117)'s
split of its share into its own work and transport.

### Summary

The deliverable: channel reactions on #3968's flag, the router's declared. Out of scope:
a ceiling for an LP with members, input points, the router's per-event turns (#4117),
and every per-step cost (#4114, #4115, #4116, #4134).

---

## D3.7. The decode lead: delays and promises

**Status:** designed 2026-11-27 for [#4161](https://github.com/jgong5/ATOM/issues/4161), as
[the owner's ruling](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7219859822) sets it and [its amendment](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7237452108) of 2026-11-28 changes it, under
the run-file key `decode_lead` (`13`), off by default.

### Problem

Under wide local grants a decode engine and its frontend still advance in turn. The engine
waits in TAR for its next step, about 19 ms on, behind the frontend's term, which while it
streams the last step's outputs, 2.7 to 3.2 ms of simulated time
([#4161](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7157538978)), is its clock
plus `request`'s lookahead. So in wall time each waits for the other. Past the pair, a
traffic request reaches a decode engine through a prefill frontend's relay in about 3 ms of
C1228's lookaheads, and aiperf's cancel in 1.5 ms. #4161's prototype (`b5/fe-engine` at
98aed973e) declared what each LP can send and when, and cut the 8P16D C1228 full window's
profiling wall by 24%, client metrics identical
([its measurement](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7211218591)).
This section builds that lead from declared delays and promises.

### Scenarios

**A decode engine runs its next step while its frontend streams.** `r` and `T'` are pulls:

```text
engine-D0              frontend-D0                 frontend-D0's term in LBTS(engine-D0)
pull r: outputs --->   streams e1..en as own       took only `output` since its NER, so:
TAR(T')                steps                       stream -> traffic -> http -> frontend-P
                                                   -> engine-P -> finish, 29 ms on -> ...
granted T' while e_k streams, once the other LPs' terms are past T' as well
```

**A prefill engine's promises.** The least output step is 29 ms on C1228's law:

```text
engine-P0: TAR(.., pull p), batch with output     promise finish#dp0 >= p
engine-P0: TAR(.., pull p), batch without         promise finish#dp0 >= p + 29 ms
engine-P0 idle after that step                    promise finish#dp0 >= its clock + 29 ms
engine-P0 at p: finish#dp0 --> frontend-P0 relays; a rejected seq on output#dp0 --> no relay
```

**aiperf's grace deadline, and a relayed cancel.**

```text
traffic: grace deadline D, promise cancel >= D     a decode engine's term: about D + 3.3 ms
traffic granted D: cancel of r on cancel --> router (D + 10 us) --> relay --> frontend-D0
frontend-D0 at about D + 1.5 ms: after r's own intake, charges the least intake, 1.8 ms,
  then hangs r up --> control to engine-D0 at about D + 3.3 ms; ATOM's at D + 1.5 ms
or every credit back before D: next deadline D2 >= D, promise raised, lead resumes
```

**A send before its promise** (decision 4):

```text
engine-P0: TAR(.., pull p), promise finish#dp0 >= p    CA grants others on finish's term p + ...
engine-P0 stamps finish#dp0 at s < p                   LPRuntime.stamp_send refuses it there:
                                                       nothing is sent, the run ends refused
```

**A delay set too high** (decision 10). The least output step is 29 ms, but a step outside
the law's hull charges no device time under `mark`:

```text
engine-P0: request at a, a refused step: finish at a + 5 ms --> frontend-P0 --> relay -->
  frontend-D0 --> request into engine-D0 at about a + 10 ms
engine-D0 already granted a + 20 ms (LBTS held a + 29 ms + ...) --> ClockAuthority._register:
  behind its clock, BackdatedEvent, the run aborts
engine-D0 not yet past a + 10 ms --> registered in time, the run goes on exact
```

**A promise lowered when a phase starts** (decision 4):

```text
traffic: promise cancel >= D1, warmup's grace deadline; warmup's credits all back early
profiling starts, grace deadline D2 < D1: traffic lowers its promise to D2
CA: no LP's clock or ceiling past its term from D2, the router's about 10 us past D2 --> accepted
    a grant or ceiling past one already --> the run aborts with the LP table
```

### Decisions

1. **Two channels where a declaration needs one** ([the amendment](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7237452108), item 1). A
   channel stays one link with its own lookahead and seqs (*Lookahead sources*). Under the
   key, `traffic->router:cancel` carries traffic's cancels at `traffic->router:http`'s
   lookahead (`carriers.py::cancel_body`), and `engine-P<k>->frontend-P<k>:finish#dpN` a
   prefill engine's finishing outputs at `output#dpN`'s, each through the same socket as
   before. One instant's arrivals keep the tie-break `(arrival, channel, seq)`. Rejected:
   channels by message class on a shared carrier, which the amendment overturned.
   - `RelayQueue.put` puts on `finish#dpN` a `("STREAM", outputs)` batch holding an output
     whose `finished` is set, which only `Scheduler.postprocess` builds, after a forward.
     All else goes on `output#dpN`: backlog reports, metrics, and the lists of finished
     seqs from `postprocess` and `take_rejected` (`EngineCore._process_engine_step_inner`).
     An aborted request leaves in such a list, a waiting one through `take_rejected` and a
     running one through `postprocess` with no stream output; its frontend answers it in
     `CoreManager._deliver_terminal_output`, with no `kv_transfer_params`, so with no relay.

2. **Delays** (the first Ruling's item 2). An LP declares, per inbound kind, the outbound
   kinds a message there can provoke, each with its least delay from arrival to send; a kind
   not listed is never provoked, and an inbound kind left out provokes every kind at 0.
   D3.6's reactions are delays of 0. `reach(c, i)` is the least, over chains the
   declarations allow, of their lookaheads plus each intermediate receiver's delay;
   `D(j->i)` is the least `L(c) + reach(c, i)` over `j`'s channels out, with no delay at
   `j`. Basis: code, `ChannelTable.mark_reactions` and `_reach_into`'s shortest path, each
   step adding its delay. Rejected: the prototype's delay table beside the reactions, two
   sources for one fact.
3. **One term for an LP that declares or promises** (the first Ruling's items 3 and 6),
   generalising `ClockAuthority._declared_term`; an LP that does neither keeps `N[j] +
   D(j->i)`. The term in `LBTS(i)` is the least, over its channels out `c`, of `max(P_c,
   s_c) + L(c) + reach(c, i)`, `P_c` its promise on `c` (`-inf` without one) and `s_c` its
   earliest send on `c`:
   - in NER, the least of `t_j`, `t_daemon_j` and, per inbound kind, its earliest unreleased
     arrival plus its delay to `c`: D3.6's split;
   - running or in TAR, `N[j]` if an own event woke it since its last NER or a kind released
     to it since then provokes `c`; the later of `N[j]` and that NER's `min(t_j, t_daemon_j)`,
     a timer set before it went idle, which fires once a TAR moves its clock past it
     (`compass/core/loop.py::CompassSelector.select`); and per kind its earliest unreleased
     arrival plus its delay to `c`; the least of these, no sooner than `N[j]`. Running, an
     unreleased message arrives at or past its clock (*Invariants*, safety); in TAR, the
     grant releases it, and an arrival on an offering channel lowers `N[j]` itself.

   At an NER its owner is idle and its handlers back at their wait points (I4), so nothing
   it took is unanswered but through its timed events. Each later send answers an own event,
   one that woke it or a timer pending at that NER, or a message released to it, a timer
   its handling sets included: at `N[j]` or later, no sooner than the timer, and no sooner
   than an unreleased message's arrival plus its delay. Basis: [the owner's ruling](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7232626576),
   1(a): the second departure from "a running LP contributes `now[j]`", on D3.6 decision 5's
   argument for an idle LP that declares, here over the messages released since its last
   NER; code, `_declared_term`; the prototype's busy-state term, among its measured flags.
   The floor at `N[j]` is [the owner's ruling on #4331](https://github.com/jgong5/ATOM/issues/4331#issuecomment-7297829492), as
   #4335 builds it in `ClockAuthority._starts_of`. Rejected: running or TAR at `N[j] +
   D(j->i)` (D3.6 decision 5), which holds a decode engine at its streaming frontend's clock
   plus `request`'s lookahead: the serial chain itself.
4. **Promises** (the first Ruling's items 3 and 5). An LP promises, per channel out, no send
   before a time; the promise rides its clock call and binds the sends logged after it.
   `LPRuntime.stamp_send` refuses a send before its channel's promise, and the authority
   refuses one at registration. Raising a promise is always sound. Lowering or withdrawing
   one the LP's clock has not reached is accepted only if no LP's clock reaches, and no
   ceiling passes, the terms the lower promise gives; otherwise the run aborts. Traffic
   lowers its promise when a phase starts with an earlier deadline, and a prefill engine its
   step or idle promise when its backend refuses an output step under `--on-refusal mark`
   and so charges it no device time (decision 10): the same check covers both. Basis: D3's
   grant guarantee, every message at or below a grant delivered, and a ceiling's, none below
   it: a grant or ceiling past the lowered term rested on the old promise, one short of it
   did not. The check is new here; the prototype (`b5/fe-engine` 98aed973e) made it for
   traffic's falling cancel horizon. Rejected: lowering freely, past grants resting on it;
   never lowering, though a phase can start with an earlier deadline than the promise.
5. **The local-grant cycle** (*Wide local grants*) takes `reach` with delays; a return
   through `i`'s own promised channel `c` starts at `max(G, P_c)`. A first hop `c` into an
   LP `j` in TAR, which #3968 drops, is dropped only where `j`'s term is the plain one;
   into a `j` that declares it counts the later of its own term, `L(c) + reach(c, i)`, and
   `N[j] - G` plus the distance, no delay at `j`, over what `c`'s kind provokes there: the
   later term #4262's cell measured in the prototype's `_cycle_now`. Basis: #3968 takes the
   return as at least `N[j] + D(j->i)`, a term of `LBTS(i)`, which a declaring LP's term can
   exceed while `c`'s kind is not released to it; both terms bound the return. Rejected:
   the prototype's drop for every TAR receiver.
6. **A prefill engine's step and idle promises** ([the amendment](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7237452108), item 2). At each
   step's clock call (`LPRuntime.advance_group`) a member promises `finish#dpN` no earlier
   than its pull when its batch produces output or its deferred stream holds rows back for
   the next output step (`runner/step_output.py::DeferredTokenStream`), and no earlier than
   its pull plus the least output step otherwise. At its step loop's idle point, after a pass
   that made clock calls and a last step that promised past its pull, it promises from its
   clock plus the least output step, gated as the prototype gated it (`LPRuntime.promise`
   and `_promise_bound` at 98aed973e): not while an NER is out, a park is due, messages sent
   ahead are unreached or rounds granted ahead are unreported. The runner's reply says which
   (the prototype's `compass_finish_soon`, from `NonAllocatingRunner`). Basis: a finish
   leaves only an output step's `Scheduler.postprocess`; the next step is scheduled no
   sooner than the pull, or the idle point, and charged at least the least output step;
   rows held back can surface at the next step, which a DP dummy can be. Rejected: the first
   Ruling's promise at the pull alone, about 60% of the gap #4267 measured.
7. **The least output step is the cost backend's own bound** (the amendment, item 3).
   `CostBackend` (`backends/base.py`) states the least device time it charges an output
   step, 0 by default. A step linear law states its `step`, `seqs` and `out` at one
   sequence when none of its coefficients is negative, else 0: 29.0 ms on C1228's prefill
   law (`step_linear.py` prices `seqs` and `out` only on a step with output). The step
   roofline states the price of its one-token output batch, one prefill row of one token,
   a data-parallel MoE's gather carrying it alone, or 0 where it refuses that batch, once a
   property test shows that no output batch prices below it. Its price can fall as a batch
   grows: a decoder replayed on each finishing row's last rows is counted at the least
   row's tail (`step_roofline.py`'s module doc), so a short finishing row shrinks it. Basis:
   [the owner's ruling on #4331](https://github.com/jgong5/ATOM/issues/4331#issuecomment-7297829492), amending the amendment's
   item 3. `StepFallbackBackend` states the lesser of its two; any other backend 0.
8. **A relayed cancel takes the decode intake** (the amendment, items 4 and 5). Under the
   key a decode frontend's `HttpChannel` takes a relayed cancel only after the request it
   names, and charges it the least intake before the hang-up, so its `relay` provokes
   `request` and `control` after the least intake. This is a stated exception: ATOM's decode
   frontend aborts at once, and `HttpChannel` today charges a cancel nothing. Its cost: a
   cancelled request aborts at least one least intake late, 1.8 ms on C1228's decode law,
   and its engine may decode it that long more; and the charge advances the frontend's
   loop, so a burst of `k` relayed cancels holds that frontend's other streams and intakes
   for up to `k` least intakes. Cancels sit off the main path, and a run's performance is
   rarely read where they fire, so simplicity wins over fidelity here. The rule holds only
   while traffic promises `cancel` (the amendment), and with per-request cancels traffic
   promises nothing ([the first Ruling](https://github.com/jgong5/ATOM/issues/4161#issuecomment-7219859822), item 4): such
   a cancel is taken at once, as ATOM takes it. The harness refuses per-request
   cancellation today (`compass_harness/strategy.py::CompassAgenticReplay`), so every
   cancel a run makes is promised; a task that paces them must take a decode frontend's
   `relay` to `control` at 0 wherever such a cancel can come. Rejected: the intake on every cancel, promised or not, against both
   Rulings.
9. **The declarations**, computed in `compass/engines/atom/topology.py::prefill_decode_table` under the key from
   the laws its caller reads in the run file, alike in every process (D3.6 decision 4),
   never from the environment (the first Ruling's item 4). Decode engines declare nothing,
   an all-idle one stating a send floor instead (decision 13),
   and `mooncake_store` nothing but decision 12's pairs. The least intake is the lesser of
   the decode host entry's `http_intake` `fixed_s` and `idle_s`
   (`atom.compass.run.http_intake`).

   | LP | provokes, at delay 0 unless named | promise | basis |
   |---|---|---|---|
   | traffic | `stream`, `final`, `answer`: `http` | `cancel`, to the earliest grace deadline of its running phases, kept while none runs; ends at its `+inf` grant | `compass_harness/strategy.py::ClockPhaseRunner._wait_for_event_with_timeout` cancels only when a phase's grace deadline fires, a timed event |
   | `router` | `http`: `http`; `cancel`: `http`, `relay`; `relay`, `stream`, `final`, `answer`: their own | none | first Ruling; `compass_router.rs` |
   | `frontend-P<k>` | `http`: `request`, `control`, `answer`; `output`: `request`, `control`, `answer`; `finish`: `relay`, `request`, `control`, `answer` | none | a refusal is sent on `answer` as its request comes or once its engine stepped on it (`loop.py::_stamping_events`); a relay is stamped only on a body with `kv_transfer_params` (`carriers.py::with_relay_stamp`), set at a request's finish (`kv/connector.py::request_finished`), absent from a rejected seq's output (`CoreManager._deliver_terminal_output`) |
   | `frontend-D<k>` | `relay`: `request` and `control` after the least intake, `stream`, `final`; `output`: `stream`, `final` | none | `HttpChannel` charges a relayed request its service and intake before the app runs, and a cancel as decision 8 says; the output thread's engine sends are refused off the clock owner (`LPRuntime._require_owner`); the loop aborts only a stream that did not reach its end (`api_server.py::cleanup_stream`) |
   | `engine-P<k>` | every kind: `finish` after the least output step | decision 6 | a finish leaves only `postprocess`, after an output step's pull |

10. **A refused step** (the first Ruling's item 5). Under `--on-refusal mark` a
    step outside its law's hull charges no device time, so a send can beat its delay (an
    intake outside its bytes is charged by its term since the
    [Ruling on #5286](https://github.com/jgong5/ATOM/issues/5286#issuecomment-8120019922));
    a prefill engine lowers its promise first, through decision 4's check. Where a grant rested on the delay the message lands behind
    its receiver's clock or ceiling, which `ClockAuthority._register` or the local-step
    check aborts; elsewhere it changes nothing. Rejected: no delays under `mark`,
    how C1228 runs.
11. **One key**, `decode_lead`, needing `wide_local_grants` and LP `router`; it adds
    channels, so it is part of the configuration, as `stream_bypass` is. Basis: principle,
    follow the project's conventions: `13`'s run switches are flat keys, and "needs" is how
    one hangs under another. Rejected: a key per concept, none gaining alone; sub-keys inside
    `wide_local_grants`, giving that switch two shapes.
12. **The Store answers calls in pairs** ([#4748](https://github.com/jgong5/ATOM/issues/4748)),
    under the key `store_paired`, which needs `decode_lead` and a `mooncake_store` entry.
    `mooncake_store` declares (`ChannelTable.mark_paired`) that into it each channel is a
    class of its own, that a call on `lookup#dpN` (a query, a renewal or a get) provokes only
    its reverse, at 0, and that a put on `transfer#dpN` provokes nothing; so each reply
    channel is a group of its own. The authority counts, per reply channel, the calls
    released on its reverse and not yet answered. A group with none starts only from its
    call class's earliest unreleased arrival, its own events giving it `+inf`, and the
    Store's daemon deadline, its put starts and publications and eviction rounds, starts no
    group, idle or running. A reply with no call unanswered on its channel, an orphan or a
    second reply to one call, is refused at registration (`ClockAuthority._register`).
    Basis: code, `MooncakeStoreLP` sends only from `StationLP._at`, one reply per call it
    takes, on that call's reverse, at its job's end, no sooner than the call's arrival or
    its NER's target; a put schedules index events only, and its daemon work sends nothing.
    Without it every prefill frontend waits on the Store's clock, though the Store replies
    only to the engine whose call it took. It changes how many calls a run makes, not its
    schedule or its sends, so the key is per-run, and the run commands write it on with
    the decode lead and a Store entry unless `--no-store-paired`, as the owner's rule for
    such switches asks ([#4432](https://github.com/jgong5/ATOM/issues/4432)). Measured on
    paired full windows, client records identical and grants equal: profiling wall per
    simulated second 7.6% lower on 8P16D C1228 and 7.3% lower on DeepSeek-V4.1 k768 3P2D
    (#4748). Rejected: pairing every LP that serves calls, as LP `lmcache`'s station
    allows a job with no reply.
13. **An all-idle decode group states a send floor** ([#5381](https://github.com/jgong5/ATOM/issues/5381),
    its Rulings [(a)](https://github.com/jgong5/ATOM/issues/5381#issuecomment-7975414495) and
    [(a')](https://github.com/jgong5/ATOM/issues/5381#issuecomment-7981530846)),
    under the key `decode_idle_floor`. Under early handoff a decode instance holds requests
    whose KV has not landed, and every rank of its DP group steps a dummy (`cost.idle_group`),
    each a TAR one step on; as it declares nothing, every other LP waited on that target.
    At such a step a member that owes no send of its own states a send floor with its TAR:
    its step loop's next metrics push, the daemon deadline `idle` was handed, its earliest
    own send (`LPRuntime.advance_group`, which reads `idle`'s deadline and `charge`'s reply
    from their frames, both being in `atom_digest`, until #4339 passes them). It owes one while a write request is queued, a
    deferred row is held, or a transfer is reported or due on its own clock
    (`run.idle_floor_owed`). The authority takes the group's floor, the least of its
    members', once every member's latest TAR or NER states one. As a quiet pipeline stage's
    floor, it covers every channel out of the group, and every channel in is a trigger:
    another LP's term for the group is then the later of `N` and the earlier of the floor
    and its earliest unreleased message, plus the distance (`ClockAuthority._raised`). A
    message released to the group voids it and each member's statement of one, in force or
    not, so a statement made before the release never completes a later floor; a send
    logged under it aborts the run.
    ATOM and the runner still run every step, so the schedule and the sends are those of a
    run without the key, which is per-run and on unless `--no-decode-idle-floor`. Basis:
    code, a decode engine's loop makes two sends of its own while every rank idles: the
    metrics push (`EngineUtilityHandler.push_metrics`), which the floor waits for, and,
    under `--dp-load-balance share_cache`, the prefill backlog report
    (`DPEngineCoreProc._report_prefill_backlog`), sent a pass after its change, under which
    a member states no floor; measured, 8P16D C1228 with early
    handoff on, its window 4429.7 s to 3698.8 s on AAC, the warmup, which holds nearly all
    the idle steps, 1594.2 s to 959.3 s, client records and step tables identical with the
    key off. The profiling phase's busy decode steps keep the rest
    ([#5496](https://github.com/jgong5/ATOM/issues/5496)). Rejected: a run of idle steps
    granted as one (#5264), whose skipped iterations' state, the engine's step count, the
    runner's host-device recurrence and its records, would be carried over by hand; members
    answering their own idle TARs, which reach the warmup's idle steps alone (#5381's split).

The soundness argument is D3.6's, with two more bounds on a link. A message not yet
registered into `i` ends a chain of sends that starts at an LP's own event or a registered
message. Each later link answers the one before, no sooner than its arrival plus the
sender's declared delay, nor than the sender's promise on that channel, so the chain
arrives no sooner than its start's term. A broken promise is refused where it is made. A
delay longer than the fact reaches a receiver behind a grant resting on it, which
`BackdatedEvent` or the straggler check aborts, or reaches none and changes nothing.

### Simpler alternative

The first Ruling's design: promises at the pull, no idle promise, and a cancel taken at once.
#4262 measured it at 13.9% to 15.4% against off, short of the 18% acceptance.

### Low confidence

- **One instant across an added channel.** A finishing batch and an output an engine put
  at one instant are released by name, `finish` first, though its socket delivered them in
  the order put; so is a cancel before a request traffic sent at one instant. A client
  metric that moves, past decision 8, points here.
- **The key's shape** (decision 11), cheap to change.

### Dependencies

- Spike [#4262](https://github.com/jgong5/ATOM/issues/4262), PR #4266 at 6c551c435,
  closed unmerged ([handoff](https://github.com/jgong5/ATOM/issues/4262#issuecomment-7226112332)):
  the first Ruling's design gains 13.9% to 15.4% against off on paired short cells at 8
  CPUs a cell, the prototype 19.2% to 20.2%. Client records identical in every cell.
- Spike [#4267](https://github.com/jgong5/ATOM/issues/4267), PR #4269 at 88c42c905,
  closed unmerged ([handoff](https://github.com/jgong5/ATOM/issues/4267#issuecomment-7235339333)):
  leave-one-out shares of that gap, medians: the step promise 61.5%, the relay's intake
  30%, the idle promise 22.6%, the pending timer 10.8%, the TAR hop 2.9%, each give or
  take about 10 points; the two soundness fixes stayed exact.
- The code task depends on [#4268](https://github.com/jgong5/ATOM/issues/4268). #4259
  confirms on paired cells before it lands (the amendment).

No sync issue: the clock is Compass's own. #4196 closed by #4201. Built on D3.6 (#4144).

### Summary

The deliverable: the lead under `decode_lead`. Out of scope: message classes, pacing
per-request cancels, a ceiling for an LP with members, input points, every per-step cost. One code task:

- `clock/channels.py`: the two channels, delays in `mark_reactions` and `reach`, the
  declarations in `prefill_decode_table`.
- `clock/authority.py`: decision 3's term, the cycle, promises and their checks.
- `atom/utils/clock.py`: a promise and its refusal in `stamp_send`, the step and idle
  promises, `finish` in `RelayQueue.put`; `compass/core/loop.py`: `HttpChannel`'s relayed cancel.
- `backends/base.py`, `step_linear.py`, `step_roofline.py`: the least output step, and the
  roofline's property test.
- `compass_harness/compass_harness/transport.py`: the cancel channel.
- Beside the brief's file set, as the prototype changed them:
  `atom/compass/runner/overrides.py`, the reply saying whether a batch produced output or
  holds rows back; `compass_harness/compass_harness/traffic_lp.py` and `strategy.py`,
  traffic's promise to its phases' grace deadlines.
- `atom/mesh/src/compass_router.rs`: a cancel held on `cancel`. The run file and
  `compass run`: `decode_lead`.
- `tests/compass/`: on the 8P16D table, the distances with delays; a decode frontend that
  took only outputs leaving its engine's LBTS at the long return; a send before its promise
  refused where it is made; a lowered promise refused where a grant rests on it.

Acceptance: paired short cells at 8 CPUs a cell, the key on against off, client metrics
identical and a wall gain of at least 18%; wall per simulated second and the LPs'
parallelism each way. A client metric that moves points at decision 8 first.

---

## D3.8. The decode side beside a pipelined prefill: notices, stage sends and floors

**Status:** designed 2026-12-27 for [#6216](https://github.com/jgong5/ATOM/issues/6216), under
the run-file keys `serve_lead`, `pipeline_lead` and `relay_floor` (`13`), each off by
default, beside `decode_lead`, which it lets run without LP `router`. Design only: no code
lands until the owner and jgong5 have read it; the prototype is on branch
`task-6216-proto`, not run until the owner agrees to its runs. The owner's
ruling of 2026-12-27, as #6216's body carries it: every lookahead states why it is a true
least delay, a run that breaks one refuses by name and never continues silently, and LPs
running beside each other keep the simulation causal and deterministic (decisions 11 and 12).

### Problem

K2P, MiniMax-M3.1 1P1D on K2's inputs, runs one LP at a time: LP work holds 86% to 91% of its
critical path ([#5855](https://github.com/jgong5/ATOM/issues/5855)). Its prefill is
`-tp 1 -pp 4`, each stage serving its own layers' KV writes (`kv_serve`) beside the Mooncake
Store; its decode is `-tp 4`; its router is no LP. The decode engine's LBTS rests on every
prefill stage: on each stage's `kv_write_done` at its clock plus `kv_write_req_s`, 0.106 ms,
and on each stage through `output`, frontend-P's `relay` and frontend-D's `request` at its
clock plus about 1.6 ms (`topology.py::prefill_decode_table`, `pd.py::prefill_decode_rows`).
So decode steps only as far as the prefill clocks, and its LP work adds to theirs on the
path. D3.7 does not reach it: `decode_lead` refuses a run with no `router_in_s`
(`topology.py::_decode_lead`), gives a pipelined prefill no promise (`least_output_step`),
and leaves `kv_write_done` plain. With every drafted serial fix and the idle-poll fix, c120,
c140 and c160 stay short of twice real (Projection, below).

### Scenarios

**Decode steps while the pipeline computes.** Each term of engine-D's LBTS rests on a least
delay, a floor or a promise, none on a prefill clock alone:

```text
engine-D: TAR(T') granted once every term below is past T'    (s<k>: stage k's least send)
  engine-P-pp3, in a forward to f3      f3 + 3.2 ms: report, finish, relay, intake, request
  engine-P-pp1, in a forward to f1      f1 + s2 + s3 + 3.3 ms
  engine-P-pp0, idle or computing       its next send + s1 + s2 + s3 + 3.4 ms
  each serving stage                    its notice bound + 0.106 ms
  frontend-P, taking new requests       its next finish's arrival + 3.1 ms (its relay floor)
  traffic, the Store                    through frontend-P or the head, later still
```

**A KV write's notice** (`serve_lead`):

```text
engine-D: kv_write_req, arriving at a --> stage k serves its share on its device queue
stage k, each clock call: promise = least notice time over its writes open since their release
stage k's bound = min(promise, a + least notice for each request since, its clock + least notice)
stage k: a notice leaving at c (its arrival less 0.106 ms), never below the bound --> engine-D
```

**A finish reaching decode** (`pipeline_lead`, `relay_floor`). Each floor is stated with every
TAR and NER, `+inf` while nothing it covers can come; its trigger voids it as it is released:

```text
engine-P-pp3: forward returns, tokens at r      engine-P-pp0's finish floor: +inf, trigger tokens
engine-P-pp0: tokens released, floor voided      stated again at its clock until postprocessed
engine-P-pp0: postprocess, finish at f >= r      frontend-P's relay floor: +inf, trigger finish
frontend-P: finish released, floor voided        stated again at its clock until relayed or answered
frontend-P: relay at s, past finish's arrival    frontend-D: relay released at s + 1.5 ms
frontend-D: request at >= s + 1.5 + 1.43 ms      engine-D: the request, one IPC hop on
a finish under engine-P-pp0's floor, a relay under frontend-P's, a request under its
least intake: refused by name where stamped (LPRuntime.stamp_send), nothing sent
```

**A send that breaks a declaration** refuses where it is stamped:

```text
engine-P-pp2: its forward began at b, pp_data leaving at s < b + s2
LPRuntime.stamp_send refuses it by name (LP, channel, s, b, s2): nothing is sent, the run ends refused
```

**Two runs of one input, one beside other CPU load**: each grant releases the messages at or
below it, in `(arrival, channel, seq)`; wall order moves which grants are local and how many
calls run, never a row of the step table or a client record.

### Decisions

1. **The lead without LP router.** `decode_lead` runs a prefill-decode run with no
   `router_in_s`. Traffic declares `stream`, `final` and `answer` provoking `http`, and
   promises nothing: its cancels go to frontend-P's own URL on `http`
   (`compass_harness/compass_harness/traffic_lp.py`'s module text), where they provoke no
   `relay` (D3.7 decision 9's frontend-P row). D3.7's other rows stand. Basis: code, as
   cited. Rejected: running K2P's router as LP `router`, which has no choice to make in 1P1D
   (D3's LP table) and adds a hop and a turn a message.
2. **A serving stage's notices: a standing bound** (`serve_lead`). At each clock call a
   serving stage promises no `kv_write_done` before the least notice time of each write
   open there, `+inf` with none; a write is open from its request's release to the stage,
   and its least notice time is its next undecided call's ask plus the least its remaining
   calls take, then the least tail before the notice (a request not yet taken: its arrival
   plus the least notice). Its `kv_write_req` opens `kv_write_done` no sooner than the least
   notice (decision 3). Its bound is the least of that promise, each request's arrival
   plus the least notice for a request released since the promise, and its clock plus the
   least notice, which a request not yet released arrives no sooner than. The
   bound never falls (decision 9). Why it is a true least delay: a notice leaves at
   `max(c_n, now)` (`kv/connector.py::SimulatedKVConnectorScheduler._serve_decide`), `c_n`
   its write's notice time, no earlier than its least notice time; a call is decided only
   at or past its ask, takes at least its least and moves the next ask past it
   (`kv/transfer.py::StageServe.advance`, `SerialServe`, `settle_ps`), so no decision lowers
   a least notice time; and a write opens only from a request, no sooner than its arrival
   plus the least notice. Each check reads a notice's departure, its arrival less the
   lookahead, not the clock that stamps it: 11% to 25% of K2P's notices are stamped before
   they leave, by up to 4.5 ms ([#6222's first review](https://github.com/jgong5/ATOM/pull/6222#issuecomment-8118954593)). Basis: code, as cited. Rejected:
   `kv_write_req` provoking `kv_write_done` after the least notice, declared alone: a
   forward's price can decide a write and send its notice at once
   (`SimulatedKVConnectorScheduler.served_forward`, `serial_priced`), so `meta` and
   `pp_data` would provoke `kv_write_done` at 0, and the head's chain through any stage would
   hold decode at the head's clock plus 0.2 ms.
3. **The least notice is the serving model's own, from the run file.** The serving code
   states the least seconds from a write request's arrival to its notice from its own
   terms, the least over a write's call count `n` (`least_notice_s`, which the code task adds
   to `kv/transfer.py` beside `ServeModel`): the
   gather, `serve_gather_s` plus `serve_gather_one_s` over `n`; `n` calls, each its fixed
   part, `serve_call_s`, or under `CALL_NIC_PS`, whose calls charge none (`settle_ps`), the
   call law's `call_ps_c0_s`, and its bytes at the solo rate, `n - 1` whole chunks moved;
   `n - 1` least gaps; under the helper host its least first-call head (`head_excess_s`,
   which may be negative) and least tail before the notice (`tail_a_s`) for `n`'s size;
   every wait at least 0. The serving mode and the call law are environment switches
   (`COMPASS_KV_SERIAL_SLOTS`, `COMPASS_KV_HELPER_HOST`, `COMPASS_KV_CALL_LAW` and
   others), while #4161's first Ruling (item 4) computes every declaration from the run
   file. So the declared least is the least over every mode the code can run, and the run
   command copies the call law into the run file as `kv_call_law`, a per-run key; a
   process whose variable names another law refuses by name, and a run file without it
   declares 0, which `serve_lead` refuses. A stage's own promise reads the mode it runs,
   never below the declared least. Property tests hold that no write a mode prices beats
   its least, as D3.7 decision 7's roofline bound is held. A one-call write is not the
   least: on the CAL serve fields (`ServeModel`) one call gives 11.8 ms and three about
   8.5 ms, 7.8 ms with a helper-host law whose head excess reaches -1.5 ms; K2P's own law
   file gives its figure. Measured, the least of 55,104 notices over 13,776 transfers in
   K2P's c120, c128 and c256 runs is 18.70 ms (#6216's design PR, its Evidence). Basis: code,
   `kv/transfer.py`, `kv/helper_host.py::HelperHost`. Rejected: the measured least: a
   record's least is not a bound.
4. **A standing bound ends a chain.** No send on a standing channel precedes its bound,
   whatever provoked it, so `ChannelTable.reach` takes no path out on such a channel: its
   sender's term there is the bound, never below its clock, plus the lookahead and `reach`
   on (`ClockAuthority._standing_start`), and a chain into the sender continues only on its
   other channels. The floor is its clock, not its N: a message on an offering channel can
   wake it before its N, a Store's request on K2P, and under `COMPASS_KV_NOTICE_AT_DONE` it
   decides writes at such a wake (`_at_stop`). So the bound caps the requester's lead at
   the stage's clock plus the least notice; a request released since the promise bounds its
   own notice at its arrival plus the least notice, not at a promise made before it. `_ceiling_of` takes LBTS, so a chain the bound ends still bounds a write's
   return to its requester. D3.7's promises, which may be lowered (D3.7 decision 4), keep
   their place in chains. Basis: D3's grant guarantee; D3.7 decision 3's term. Rejected:
   the promise in the sender's own term only, as D3.7 has it: a chain through any stage, on
   `meta` or `pp_data`, would pass it.
5. **A pipeline stage's least send** (`pipeline_lead`). A stage sends down the pipeline only
   at a forward's launch end: past the head, `pp_data` at its launch end and the last stage's
   report on `tokens` after its forward returns
   (`pp_engine_core.py::PPEngineCoreProc._downstream_busy_loop`, `_report_last_stage`;
   `runner/pp_send.py::StageSends.send`); the head sends `meta#pp<k>` before its own
   forward, or with none for a connector-only batch, and `pp_data` at its launch end
   (`PPEngineCoreProc._pp_head_step`, `_dispatch_connector_only_batch`). The host
   recurrence states each stage's `least_send_s`, the least host seconds it charges from a
   forward call's start to its launch end, from the run file's host entry alone (decision
   14), 0 where a column may fall below 0 without bound, held by a property test
   (`runner/overrides.py::HostDeviceRecurrence`), with nothing received inside the launch
   (`W_recv` 0). Each stage then declares: every inbound kind provokes its pipeline
   send (`pp_data`, the last stage's `tokens`) no sooner than its `least_send_s`; an inbound
   `meta#pp<k>` provokes stage k's pipeline send no sooner than the head's and each stage's
   least sends up to its own, with the `pp_data` lookaheads between, less the meta's
   lookahead, since the batch it names reaches stage k only through the head's forward and
   each stage's before it; `pp_ack#dp0` provokes `pp_data` at 0 (a slot of the IPC ring
   freed); every other send at 0. Why it is a true least delay: a stage starts a forward
   only on a batch it has taken, after the message that let it start, and sends no sooner
   than that forward's launch end; the head's meta for a batch leaves before the head's
   forward on it, and each stage's input for that batch leaves at the stage before's launch
   end. Measured on K2P's three runs: a forward's least charge is 23.23 ms on the head and
   20.94 ms on stages 1 to 3, over 50,433 forwards a stage, with no refused step in 92,526
   to 203,890. Basis: code, as cited. Rejected: the cost backend's least device time: a
   stage's message leaves at its host launch end, and its device time reaches the next stage
   as the release, data no declaration reads.
6. **The head finishes only on a report** (`pipeline_lead`). The head postprocesses only a
   report from the last stage, as it takes it (`PPEngineCoreProc._collect_pp_completions`), so a
   `finish` follows a `tokens` released to it. With each TAR and NER it states a floor on
   `finish`: its clock while a report released to it is not yet postprocessed, else `+inf`;
   `tokens` is the floor's trigger. A stage past the head postprocesses nothing, so it
   declares its `finish` provoked by nothing and keeps it under a floor no trigger voids.
   Basis: code, as cited; D3.7 decision 13's floor, taken for one channel group. Rejected: a
   promise on `finish`: it must bound the finishes that reports not yet arrived provoke, so
   it can stand no later than the clock.
7. **Frontend-P relays only a finish** (`relay_floor`). It relays a request only once its
   engine finished it (`carriers.py::with_relay_stamp`, `kv/connector.py::request_finished`).
   With each TAR and NER it states a floor on `relay`: its clock while a `finish` released to
   it is unsettled, its response not yet relayed or answered, else `+inf`; `finish` is the
   trigger. `COMPASS_SEND_FLOOR` states the same shape for a frontend's channels into its
   engines (`loop.py::CompassEventLoop.send_floor`). Basis: code, as cited. Rejected: D3.7's
   plain term: frontend-P's own events, an intake a new request, would hold decode at its
   clock plus about 3 ms.
8. **A floor per channel group.** The channel table names each floored group, its covered
   channels and its triggers, beside `mark_promising`; an LP states each group's floor with
   its TAR or NER, and a trigger released to it voids that group's. Another LP's term on a
   covered channel is the later of its start and the group's floor lowered to its earliest
   unreleased trigger, as `ClockAuthority._raised` raises a plain term today, now in
   `_starts_of` too. The floors today are groups of one LP: a quiet stage's and an idle
   decode group's cover every channel out, `COMPASS_SEND_FLOOR`'s the channels into engines.
   Basis: code, `ClockAuthority` (`_floor`, `_covered`, `_triggers`, `_raised`,
   `_starts_of`). Rejected: one floor over an LP's union of groups: the relay floor and the
   engine floor have different triggers.
9. **Refused where the send is stamped.** `LPRuntime.stamp_send` refuses, by name and before
   anything is sent, each bound read at the send's departure, its arrival less the
   lookahead, as `ClockAuthority._register` reads it (today it reads the stamping clock): a
   send before its promise or standing bound; a send on a floored group under its floor in
   force; a pipeline send earlier than its least past the start of the forward that makes
   it, or than its least past the `meta#pp<k>` of the batch it forwards, metas and sends
   taken in order (a meta whose batch runs no forward is answered by none); and a decode
   frontend's `request` or `control` earlier than its least intake past the relay it
   answers, D3.7's delay, which no sender checks today (an intake outside its fitted bytes
   is charged by its term since #6265, D3.7 decision 10, so it never beats the delay). `LPRuntime.promise` refuses a
   promise below its standing bound. Each reads the sender's own state, so a broken
   declaration refuses every run of the input alike.
   `BackdatedEvent`, the authority's floor check and the straggler check stay behind them.
   Basis: the owner's ruling; code, `LPRuntime.stamp_send`. Rejected: the authority's checks
   alone, as D3.7 decision 10 has them: they fire only where a grant already rested on the
   broken bound, which wall order decides.
10. **Keys.** `serve_lead` needs `decode_lead`, whose terms alone read it
    (`ClockAuthority._starts_of`), and `kv_serve`; `pipeline_lead` needs `decode_lead` and a
    pipelined prefill; `relay_floor` needs `decode_lead`. Each is a flat run-file key, off by
    default, so per deployment, and per run (`runfile.PER_RUN`): none adds a channel, and a
    run's schedule and sends are those of the run without it. A bundle carries no per-run
    key (`drive/bundle.py::LEFT_OUT`), so a deployment records them on its run command, with
    its other run switches. None gains alone, so each key's timed pair is every key on
    against that one off; a key goes on for a deployment only once its pair is faster with
    it. Basis: the owner's ruling (each
    declaration a per-deployment key, off by default); `13`'s run switches. Rejected: one key
    for the three, D3.7 decision 11's shape, which the ruling replaces.
11. **Causality.** A message not yet registered into engine-D ends a chain that starts at an
    LP's own event or a registered message. Each link is no sooner than its sender's least
    delay past the link before (decision 5, D3.7), its floor's trigger (decisions 6 to 8) or
    its standing bound (decisions 2 to 4), so the chain arrives at or past the term LBTS
    took for it. Each bound is checked where the send is stamped (decision 9), and every run
    the acceptance names ends with `DetectorState.stragglers` 0.
12. **Determinism.** Each LP's records are a function of what it takes and when (D3.4). A
    grant to `G` releases exactly the messages at or below `G`, in `(arrival, channel, seq)`,
    since every term is a lower bound; the declarations raise terms only by such bounds, so
    they change when, in wall time, grants are made, not what they release. No standing
    bound falls, so no lowering check races a grant, and every refusal reads the sender's
    own state, D3.7's least intake included (decision 9). So LPs running beside each other
    give one step table and one set of client records whatever the wall order; local grants replay as D3 has them.
13. **K2P's timing settings stay.** `COMPASS_SEND_FLOOR` is decision 8's engine group;
    `COMPASS_PP_QUIET`'s floor covers a stage's every channel. Under these keys a per-LP send
    floor in force raises each group it covers in `_starts_of`, as `_raised` raises a plain
    term: under `decode_lead` every engine LP of K2P declares, so its floors would otherwise
    not reach its terms. `COMPASS_NER_WIDE` and `COMPASS_CA_TAR_CUT` widen own steps up to a
    ceiling the declarations only raise. The refined LBTS (`ClockAuthority._refined_eit`)
    reads no declaration and no group floor, a lower bound consulted only when no LP is due
    on the main rule. Basis: code, as cited. Rejected: refusing them under these keys: K2P's
    walls today rest on them.
14. **The least send from the run file.** K2P's least send is its launch pool's least
    constant, priced only under `COMPASS_HOST_LAUNCH_POOL=1`, an environment switch, while
    #4161's first Ruling (item 4) computes every declaration from the run file. So
    `least_send_s` is the lesser of its bound under the host laws' own launch and under the
    host entry's `launch_pool` constants, both in the run file, a bound whichever the switch
    picks (`least_pipeline_sends`, which the code task adds to `runner/overrides.py`, from
    `launch_pool_entry` and `HostDeviceRecurrence._launch_pool`). On K2's run file (#5671's
    `K2_c1_r1`) it gives 22.65 ms at the head and 20.84 ms past it; the projection took
    20.9 ms. A forward of a kind no host law prices is charged nothing under `--on-refusal
    mark`, so the bound counts only the kinds the entry prices, as under `abort`, and such a
    forward's send under its least is refused at the sender (decision 9), every run alike;
    K2P's three runs refused no step. Basis: code, as cited; K2's run file. Rejected: moving
    the switch into the run file, which changes every K2 run's recorded configuration for a
    bound the lesser of the two gives; the least over every kind, 0 under `mark`.

| LP | send toward decode | its bound, and what provokes it | on K2P | refused as |
|---|---|---|---|---|
| `engine-P-pp<k>`, serving | `kv_write_done` | standing bound: its promise over its open writes; each request since, and its clock, plus the least notice | least notice about 8 ms on the CAL serve fields (decision 3); measured 18.70 ms | a departure below its bound; a promise below it |
| `engine-P-pp<k>` | `pp_data`, `tokens` | `least_send_s` past its forward's start; past an inbound `meta#pp<k>`, the stages' least sends up to its own; `pp_ack` at 0 | 20.84 ms, head 22.65 ms (decision 14); measured least charge 20.94 ms, 23.23 ms | a send before its least past its forward or its meta |
| `engine-P-pp0` | `finish` | floor: only on a report not yet postprocessed | 0 past the report, by construction | a finish under its floor |
| `frontend-P` | `relay` | floor: only on a finish not yet relayed or answered | 0 past the finish, by construction | a relay under its floor |
| `frontend-D`, traffic | `request`; `http` | D3.7's rows, without LP router | least intake 1.43 ms (K2P's run file) | a request under its least intake past its relay |

### Projection

From #5855's route (PR #5882 at c260b2cebe): real over simulated client wall, each point's
timed run less #5813's cut and each measure's share of its traced phase. The base is the
drafted serial fixes (Store get pricing, the KV projection, #5814, head logging) and the
idle-poll fix (#6213), without PP merge, which
[the Ruling on #6212](https://github.com/jgong5/ATOM/issues/6212#issuecomment-8141374405)
stopped. The bound
hides the decode side's on-path working hops behind the rest (`route.py`'s `pd_overlap`). The
estimate hides them where the declared terms leave the decode engine a lead: at each of its
forwards in K2P's c120, c128 and c256 runs, the lead `H` before the least term above
(pp3's report, pp2's next send plus pp3's least, a notice due within 10 ms), and the hidden
share `min(1, rho (H + 3.2 ms) / T)`, `T` the forward's spacing and `rho` the rest of the
path over the decode side's hops: 0.93 of the bound at c120 and c128 (c128's run taken at
c64, c140 and c160) and 0.97 at c256. aiperf 0.16 is carried from #5758's tip runs as #5855
carries it, PP merge's window share added back. The estimate leaves out each serving
stage's own bound, which caps decode at that stage's clock plus the least notice
(decision 4), below pp3's report chain while pp3 computes, so it is high by a share no run
has measured; the bound column is not.

```text
point  real s  today | 0.12: drafted  bound  estimate | 0.16: tip  drafted  bound  estimate
c64     1152   1.15  |        1.97    2.61    2.55    |      -       -       -       -
c120    1134   0.74  |        1.44    2.03    1.98    |    0.88    1.47    2.08    2.02
c128    1458   0.97  |        1.88    2.67    2.59    |    1.17    1.96    2.76    2.69
c140    1512   0.80  |        1.80    2.45    2.39    |    1.10    2.08    2.82    2.75
c160    1566   0.77  |        1.74    2.38    2.32    |    0.93    1.79    2.45    2.39
c256    2346   1.34  |        3.09    3.77    3.75    |    1.46    2.79    3.81    3.77
```

Neither c120 point is shown to reach 2: on aiperf 0.12 it is 7 s short at the estimate and
over it at the bound; on aiperf 0.16 its 2.02 needs a hidden share of at least 0.90, inside
the estimate's overstatement above. Every other point reaches 2 at these columns, which read
as upper bounds (below); c160 on aiperf 0.12 does only with a hidden share of at least 0.48.
What is left at c120: c120
has no trace of its own and takes c128's shares, and the authority, socket and clock seconds
no drafted fix takes out are 37 s of it (#5855's `spec_rest`). The projection counts none
of the calls [#5853](https://github.com/jgong5/ATOM/issues/5853)'s probe bounds on K2P
c256's profiling path, each at most, as
[the Ruling on #5853](https://github.com/jgong5/ATOM/issues/5853#issuecomment-8142759430)
lets them stand on a quiet node (each 1.099 times the probe run's): GIL-dropping calls
8.35%, 61% of them waiting; the doorbell ring 4.15%; the worker wake the owner sees 1.71%.
The profile's earlier 28.5%, 11.2% and 11.9% sampled only where the owner
releases the GIL, which these calls do, so it over-weighted them. No column and no point's
2 rests on any of these shares. The scenario's paths take a least intake of 1.48 ms, 0.05 ms
over K2P's run file's. The drafted fixes' gains assume the CPU they save becomes wall time
one for one, which [#6214](https://github.com/jgong5/ATOM/issues/6214)'s first measurement
did not show: on K2P c128, untimed and to be rechecked, it cut the P head's logging by
52.8 s while the head's on-path time stayed flat, the freed time reappearing as zmq send
waits, which #5853's probe puts at no more than 3.3% of c256's path. Read the drafted,
bound and estimate columns as upper bounds until #6214's recheck.

With no serial fix, the decode side beside the prefill side alone, its seconds taken as
with the fixes (#5855's `+ P/D` against `+ PP merge`, 136 s to 242 s a point) off today's
client wall, at the same shares:

```text
point  0.12: today  bound  estimate | 0.16: tip  bound  estimate
c64          1.15   1.34   1.33     |      -      -      -
c120         0.74   0.87   0.86     |    0.88   1.07   1.05
c128         0.97   1.14   1.12     |    1.17   1.41   1.40
c140         0.80   0.91   0.90     |    1.10   1.28   1.26
c160         0.77   0.88   0.87     |    0.93   1.08   1.07
c256         1.34   1.45   1.45     |    1.46   1.70   1.69
```

So these keys alone take no point to 2: they add 0.1 to 0.24, and c120, c140 and c160
stay under 1 on aiperf 0.12. In c128's run the
lead is under 10 ms at 11% of decode's forwards and 73 ms at the median.

### Simpler alternative

`decode_lead` without LP router alone, or `serve_lead` alone. Each leaves the other coupling
at a stage's clock plus 0.1 ms or 1.6 ms, so decode still steps at the prefill clocks and no
point gains: it fails #6216's exit at c120, c140 and c160.

### Low confidence

- **The estimate.** It reads each term from a run's records as if the prefill side's front
  sat at the decode forward it holds, leaves out each serving stage's clock-plus-least-notice
  cap (Projection), and scales the hidden share linearly in the lead. The
  prototype's untimed identity runs and timed pairs on K2P c120, c128 and c160 settle it;
  they wait for the owner's OK, by the node rules.

### Dependencies

- Spike [#5855](https://github.com/jgong5/ATOM/issues/5855), PR #5882 at c260b2cebe, closed
  unmerged ([handoff](https://github.com/jgong5/ATOM/issues/5855#issuecomment-8085218303)):
  its traces and `route.py`, the projection's base.
- The base's fixes: [#6213](https://github.com/jgong5/ATOM/issues/6213) (idle polls),
  [#6210](https://github.com/jgong5/ATOM/issues/6210), [#6211](https://github.com/jgong5/ATOM/issues/6211),
  [#5814](https://github.com/jgong5/ATOM/issues/5814), [#6214](https://github.com/jgong5/ATOM/issues/6214).
  None gates the code tasks; each moves the projection's base.
- [The Ruling on #6212](https://github.com/jgong5/ATOM/issues/6212#issuecomment-8141374405):
  the one-process pipeline (#6220, closed unmerged) is stopped, so the stages stay LPs of
  their own, which these keys need.

No sync issue: the clock is Compass's own.

### Summary

The deliverable: the decode side beside a pipelined prefill under `serve_lead`,
`pipeline_lead` and `relay_floor`, and `decode_lead` without LP router; the prototype first,
on a branch. Out of scope: the one-process pipeline, which [the Ruling on #6212](https://github.com/jgong5/ATOM/issues/6212#issuecomment-8141374405) stopped, message classes, a decode side above PP 1,
a pipeline at DP above 1, `store_paired` (its own key, D3.7 decision 12). Code tasks:

- Clock: `compass/core/clock/channels.py`, floored groups, standing channels and their
  opening requests, least sends, `reach` stopping at a standing channel; `authority.py`, a
  floor per group and a send floor in `_starts_of`, the standing bound
  (`_standing_start`), `_refined_eit` unchanged; `clock_transport/wire.py`, a TAR's or NER's
  group floors; `compass/core/runtime.py`, a floor per group stated with each TAR and NER,
  the standing bound and every check of decision 9 at the departure; `tests/compass/`:
  each refusal, a chain stopping at a standing channel, a group floor voided by its trigger.
- ATOM's declarations: `compass/engines/atom/topology.py`, `decode_lead` without LP router
  and the three keys' declarations and refusals; `compass/engines/atom/run/__init__.py`,
  `compass/core/runfile.py` and `13`'s run switches, the keys; `runner/overrides.py`,
  `least_send_s` (decision 14); `kv/connector.py`, `kv/transfer.py`, `kv/helper_host.py`,
  the least notice and the promise; `compass/core/loop.py`, the relay floor, the least
  intake's check at frontend-D (decision 9), and the floor the pipeline head's runtime
  states on `finish`;
  `compass_harness/compass_harness/traffic_lp.py`, the lead without a cancel channel;
  `tests/compass/`: the least notice's and `least_send_s`'s property tests, K2P's table's
  distances.

Acceptance:
- K2P c128 at one tree, `decode_lead` on: step tables and client records byte-identical with
  the three keys on and off; `decode_lead` on against off, which adds channels (D3.7
  decision 11), client records byte-identical; two runs with every key on byte-identical,
  one untimed beside other CPU load; `DetectorState.stragglers` 0 in every run.
- K2P c120, c128 and c160 timed with every key on against each one off, and against none,
  base and head alternating, on both aiperf workloads; a key goes on for K2P only where its
  pair is faster by more than its line. GLM-5.2's PP4 cell the same; #4921's five cells, 8P16D c1228 and the K table no
  slower than their line, the protocol in #6216's body.

---

## D4. The interception contract: which waits must be touched

### Problem

ATOM's serving path contains many distinct synchronization points: blocking ZMQ
recvs, bounded pollers, queue gets with timeouts, Gloo and NCCL collectives,
`multiprocessing` barriers and joins, busy-waits, and literal sleeps. "Intercept every
blocking call" is the obvious reading of what a virtual clock demands. It is also the
reading that turns this project into reimplementing a scheduler on top of the OS
scheduler.

### The contract

Each site is answered by **the PDES mechanism a simulated run applies there**, not by the
shape of the wait. What decides it is which LP owns the waiting thread and what the wait
means for that LP's clock. Each LP process has one clock owner — its step loop or its
asyncio event loop; a DP group's LP has one per rank — and only a clock owner moves the
LP's clock (D3); every other thread in the LP is transport. Every site maps to one of the mechanisms K1–K9, and **none is left
undecided**.

| Class | Mechanism | PDES rule | Representative sites |
|---|---|---|---|
| K1 | Event cost | TAR: `advance_to(now + d)`, `d` from the cost model or a resource station; for a forward, from the runner's host and device recurrence (below) | the forward, the idle DP rank's dummy batch, KV-transfer completion, tokenization, the DP lockstep `all_reduce`, multimodal preprocessing |
| K2 | Clock read | returns the LP's logical time | the arrive / leave / first-token stamps, `_passed_delay`, the waiting-prefill age |
| K3 | Idle point | NER: `next_event(t, t_daemon)` | the step loops' spin, the PP bounded polls, offline `get_output`, a step-loop wait on an lmcache reply (D6.1) or on a Store renewal's (D6.2) |
| K4 | Channel send | timestamped send, logged on the clock owner | PD direct sends, PP sends, output sends through the relay queue |
| K5 | Channel receive | counted at the wait point, then TSO delivery | the engine input thread, the frontend output thread, the PD handler threads, the PP receives and zero-bound drains, the PP `flush_pp_send` |
| K6 | Wait inside one LP | LP aggregation: never reported to the CA | TP worker RPC and barriers, frontend coroutines awaiting their own process's data, control commands' calls to workers, the DP group's reductions (the `PrefillDelayer` all_reduce, and the device-end `all_reduce(MAX)` and step-target `all_gather` in the predicted forward) |
| K7 | Virtual timer | the timer runs on the LP clock | idle KV drain, metrics push and refresh, Anthropic ping, keep-alive, the silence warning |
| K8 | Real bound | the CA cannot reach it, or it stays real on purpose: configuration | the Rust router's bounds and health check, process-death detection, the control-command reply deadline |
| K9 | Outside the model | outside the simulation window, inside replaced code, cannot park, or a timing only a log line reads | startup and shutdown, the replaced runner and RDMA backends, collectives inside the real forward, text scanners, the step-loop timings that only feed a log line |

Each site's mechanism is the `mechanism` field #476 adds to its row in
`tests/compass/sync_sites.json`, produced by the scanner beside it. A row's
first classification (#53) maps naturally to A→K1, B→K5, C1→K8, C2→K7, ignore→K9; the
rules below say where a site moved off that map.

The rules that settle the boundaries #53's categories left in the wrong place:

- **Inside or across an LP, not the same or another process.** A wait whose peer is in
  the same LP is K6: the LP never reports it to the CA, and its duration belongs to the
  event the clock owner is pricing. The TP group is one LP, so the engine's RPC to its
  workers — `call_func(..., wait_out=True)`, which parks in `self.outputs_queue.get()`
  in `AsyncIOProcManager.call_func` (`atom/model_engine/async_proc.py`) and carries every
  forward — is K6 although its peer is another process; the forward's duration is
  charged by the clock owner's TAR. #53 drew this line at the process and put such waits
  in B. K5 holds only the receives that cross an LP: those, the PP zero-bound drains, and
  the PP idle flushes.
- **Zero-lookahead couplings go inside one LP.** A barrier or collective, a synchronous
  RPC, or a live read of the peer's state lets one side's action at *t* change the other
  at *t*. Split across LPs, every round of such a coupling serializes through the CA, and
  ATOM's real collectives would bypass it ([D3](#d3-virtual-time-coordination-protocol)
  sizes both). So the TP workers and every rank of a lockstep DP group sit in the engine
  LP, and a startup assertion refuses a process group whose ranks map to more than one
  LP.
- **A DP step is one TAR round per member release and per member pull; each member
  returns at its own pull** (D3, #988, #1267, #1345, #2820). Each rank charges its own forward by the recurrence below, from the group's
  device end, the `max` over ranks of each rank's absolute device end by one
  `all_reduce(MAX)`; the ranks exchange the step targets by one `all_gather` inside the
  predicted forward, and every rank calls the CA as a member of the LP (D3). With no host
  time an output rank's target is the `max` of the step seconds (D3). Both collectives
  are K6 and carry no cost (`15` D90). The lockstep `all_reduce`
  (`DPEngineCoreProc._sync_dp_state`, `atom/model_engine/engine_core.py`) keeps its payload; it is K1 rather than ignored because it has a cost of its own, not
  because the step is decided there. **Second-order bound:** the shared device end
  leaves out each rank's own tail after its last cross-rank collective; with no host
  time a fast rank's output is stamped at the group's `max`, late by at most the
  difference between its own cost and the `max`. The step is split with in-step TAR
  only if that is measured to affect TPOT.
- **A bound in Python is a virtual timer; only what the CA cannot reach is a real
  bound.** #53 split bounded waits by purpose, failure detector (C1) against pacing (C2).
  Both run on the LP clock now (K7, D5). The K8 row above lists what stays real. The C1 bounds inside the TP group
  (`AsyncIOProcManager.process_output_sockets`, `process_kv_output_sockets` and
  `call_func_with_aggregation`) are K6: real-time bounds on in-LP transport that the
  simulated runner answers in real milliseconds, so they never fire and stay as they are.
  The one exception is the non-blocking drain in `call_func_with_aggregation`: a reply
  still in flight would move a transfer's report to a later step, so on a simulated run
  `clock.reply_queue` (`atom/utils/clock.py`) makes each worker's reply queue wait for
  it, up to `REPLY_WAIT_S`.
- **Sends are counted.** #53 ignored sends because they do not park. Under D3 a send is
  one end of the in-transit message count: it carries the timestamp and is logged on the
  clock owner, so the sends are K4. A direct send (the clock owner calls `send`:
  `PrefillEngineCore._process_engine_step` and `DecodeEngineCore._send_block_assignment`
  in `engine_core.py`, the `PPStageTransport` sends in `atom/distributed/pp_transport.py`)
  is stamped by a socket wrapper. The engine's output sends go through its output thread
  (`EngineCore.process_output_sockets`), so `output_queue`, created in
  `EngineCore.__init__`, becomes a relay queue that stamps at `put`, on the step loop:
  the timestamp is the step's, not the moment the output thread wakes. Inside the
  simulation window every item put is sent — the one skip is a list of `EXIT_ENGINE`
  sequences, which exist only at shutdown — so there are no null messages, and an item
  never sent raises `UnsentRelayItem`.

#### K1–K3 — what #53 called category A, as measured

- **K1**, the forward pass: `EngineCore._process_engine_step_inner` (the main step),
  `PrefillEngineCore._process_engine_step` and `DecodeEngineCore._process_engine_step`
  (the two halves of RapidServe) in `atom/model_engine/engine_core.py`, and
  `PPEngineCoreProc._pp_head_step` and `_downstream_busy_loop` (the PP head and a
  downstream stage) in `atom/model_engine/pp_engine_core.py`
- **K1**, the idle rank's empty batch, `DPEngineCoreProc._execute_dummy_batch` — it
  consumes a step and is charged like any other
- **K1**, KV-transfer completion (D6): `EngineCore._poll_kv_transfer_progress`,
  `PPEngineCoreProc._poll_kv_transfer_progress` and `_poll_and_send_kv_status`
- **K1**, **tokenization**, at the `run_in_executor` hand-offs `06` D33 names, in
  `generate_async`, `generate_async_multimodal`, `generate_async_fanout`,
  `setup_streaming_request` and `setup_streaming_request_fanout`
  (`atom/entrypoints/openai/api_server.py`): a multi-server resource station in the
  frontend LP whose completion times come from D33's service model. The multimodal
  preprocessing hand-off in `chat_completions` is K1 too, a service job on the same
  station charged a run-file price per image (#1089). A tokenizer call on the event loop thread itself, such
  as the final `decode` of a non-streaming completion, is no station job: the loop is the
  LP's clock owner, so the call is a TAR on the loop, `advance_to(now + d)` with `d` from
  the same service model, and nothing else on the loop runs until it ends.
- **K1**, the DP lockstep `all_reduce` (`DPEngineCoreProc._sync_dp_state`), for its own
  cost, per the DP rule above
- **K3**, **the idle jump, which is a real site in ATOM even though the name this list
  once gave it is not.** `Scheduler._advance_to_next_arrival` does not exist here — but
  the loops it would have served do, and each spins rather than waits when there is
  nothing to run, because `pull_and_process_input_queue` drains with `get_nowait` and
  nothing else in the turn blocks: `EngineCore.busy_loop`, `DPEngineCoreProc.busy_loop`
  and `PPEngineCoreProc._head_busy_loop`. On a real run `EngineCore.busy_loop` parks on
  its input queue instead (`_wait_for_input`, #2613), which returns at once under a
  simulated clock. D8's measurement of the prior design — first
  real step is tick 1, first simulated step is tick **89,336** — is this loop counted.
  Each becomes `next_event(t, t_daemon)`, `t` the LP's earliest essential local event and
  `t_daemon` its next daemon deadline (the metrics push). The PP bounded polls
  (`PPStageTransport.recv_tokens` and `recv_metadata`) follow the owner's ruling (b) on
  #468: a stage holding no pending send and no pending KV work polls on a daemon
  deadline, `next_event(inf, now + bound)`, so an idle stage keeps no run alive; one
  holding either polls on an essential one, `next_event(now + bound)`, so its idle flush
  and KV status report still run on time. The stage loop decides which, since only it
  knows what is pending; that choice is #468's. Until then the shim asks the daemon form
  on every bounded poll, which is the same while the simulated runner holds no pending
  send; and
  the offline driver's `CoreManager.get_output` (`atom/model_engine/engine_core_mgr.py`)
  is `next_event(inf)`.
- **K2**, `Scheduler._passed_delay` / `--scheduler-delay-factor`,
  `Scheduler._oldest_waiting_prefill_age_ms` feeding `PrefillDelayer`, and the stamps the
  result reports: `seq.arrive_time` in `InputOutputProcessor.preprocess_fanout` and
  `req.leave_time` in `InputOutputProcessor.postprocess` (`atom/model_engine/llm_engine.py`),
  `seq.first_token_time` in `Scheduler.postprocess` and `DecodeScheduler.on_prefill_done`
  (`atom/model_engine/scheduler.py`) — D5 lists these as business logic

**One entry of the original list is not ATOM code at all.** The arrival gate (D8) is
something Compass adds: `_arrival_barrier_unmet`, `compass_workload_size` and
`ARRIVAL_BARRIER_TIMEOUT_S` return nothing on the whole `atom/` tree, so there is no
site to intercept, only a mechanism to build.

#### K5 and K6 — what #53 called category B

**Nothing is annotated.** #53's category B wrapped each cross-process wait in
`declare_blocked()` / `declare_running()`. Under D3 an LP's idleness is inferred by the
CA from its clock owner parking at an idle point with nothing left to release, so no
thread declares anything:

- **K6**, `call_func(..., wait_out=True)`, per the first rule above, and the out-of-band
  control commands' calls to the worker in the `EngineUtilityHandler._handle_*` methods
  (`atom/model_engine/engine_utility.py`); D5 says which of those commands a simulated
  run refuses.
- **K6**, the streaming endpoints' collector reads in `stream_chat_response` and
  `stream_chat_response_fanout` (`serving_chat.py`), `stream_completion_response` and
  `stream_completion_response_fanout` (`serving_completion.py`), and the same call in
  `anthropic_messages` (`api_server.py`): a frontend coroutine awaiting data its own
  process produces.
- **K5**, the engine's input thread (`EngineCore.process_input_sockets`), the frontend's
  output thread (`CoreManager._create_output_thread`), and the RapidServe handler threads
  (`PrefillEngineCore._recv_block_assignments`, `DecodeEngineCore._recv_prefill_done`).
  A receiving thread is counted when it returns to its wait point, so every branch is
  counted, including a frame dropped on a decode error; the poller is wrapped where it is
  created, and a handler thread's socket is wrapped. Then **TSO delivery**: a received
  message is held at the wait point until the clock owner's `advance_to` walks past its
  arrival time, and released one at a time in arrival order.
- **K5**, the PP idle flush, `flush_pp_send` in `PPEngineCoreProc._pp_head_step` and
  `_downstream_busy_loop`: it waits on the host for the gloo parts of the stage's
  previous send, whose completion a rendezvous gloo part learns from the next stage. The stage loop receives that send's
  `stage(k+1)->stage(k):pp_ack#dp0` inline before the call; an eager (small) send has a
  local completion and no ack, and the loop advances to it by K1's rule. The forward's
  own wait for the previous send is the same receive, made at the forward call site after
  its compute TAR. The shutdown call in `_downstream_busy_loop` is the same call as the
  idle one and shares its answer; it runs outside the simulation window, so sharing
  changes nothing. The head's shutdown call in `_head_busy_loop` is outside the window
  too and stays K9. The real `isend` and `wait()` inside the replaced runner are K9
  (`15` D91 Q3).
- **K9**, `CoreManager._wait_for_all_ready_signals`, reached only from
  `CoreManager.__init__`: waiting for READY is outside the simulation window. #53 kept
  these as B with the contradiction recorded; the LP rule resolves it.

**On the send side (K4), "it cannot park" is true of most of them and has to be said per
socket, not once.** The PP stage loop also registers its `pp_data` and `pp_ack` sends at
the forward call sites (`15` D91). Of the sends the scanner finds, the ones built by
`make_zmq_socket` (`atom/utils/__init__.py`) carry `SNDHWM=0` and provably cannot park.
The rest are bare `ctx.socket(...)` and keep ZeroMQ's default thousand-message bound: the
`PPStageTransport` sends, the disagg bootstrap sends, and — the two that matter at
runtime — `PrefillEngineCore._process_engine_step` on the **prefill step loop** and
`DecodeEngineCore._send_block_assignment` on the decode one, whose sockets each class's
`_init_disagg` creates bare. Their protocol is one message per sequence and the peer
drains it every tick, so a thousand-message backlog is not reachable in a run; the rows
say that rather than claiming the bound does not exist.

#### Which mistakes fall on the loud side

A channel site this table got wrong — a send or a receive — leaves an LP waiting: a
message logged but never delivered, or an LP stuck in a primitive the CA cannot see. Such
a wait produces no simulated time, so the run waits for it, prints one stall diagnostic
naming the channel and sequence number after `DIAG_S` wall seconds, and keeps waiting
(D3). The opposite failure — advancing past a message — is what the send count and the
strict grant rule rule out. So for sends and receives, mistakes fall on the loud side.
The other mechanisms do not: a missed event cost charges no modelled time, and a clock
read or timer left real stamps wall time, both silent at run time. The clock-source lint
(D9) catches a clock read left real; validation against real runs (`08`) catches a
missed event cost.

### A forward's charge: host and device, composed per runner

**Replaced in part by [`18`](18_pass_record_and_host_paced_time.md) D107**, which
starts and ends every pass by one rule: a target that replays one graph starts at its
graph launch, after a new `W_graph`; one launched otherwise ends no earlier than its
launch end; and the check no longer feeds an MTP decode's gap as `compass_queued_s`.
The code applies the recurrence below until the implementation `18`'s *Summary* cuts
lands, and that implementation rewrites it here.

Owner ruling on [#815](https://github.com/jgong5/ATOM/issues/815), 2026-10-11. It
supersedes ruling 2 of
[#627's 2026-10-10 plan](https://github.com/jgong5/ATOM/issues/627#issuecomment-6096543740),
under which the step linear law fitted the step period with host gaps in its intercepts.

**A backend prices device time only.** Its answer is one forward's device busy time `D`,
with no launch gaps (`02` D11, `09` D54). With MTP, `D` splits at `forward_done_event`
into `D_target` and `D_draft`; without it `D_draft = 0`. A drafter pass ATOM queues
before that event, DSpark's draft-KV pass on an output forward, is in `D_target`. Host time is priced by the
host laws (`09` D54), never by a backend, and the runner composes the two into the
forward's K1 charge by one recurrence. There is one recurrence per runner: one per PP
stage and per DP rank, with a TP group modelled on its rank 0.

**Host segments**, serial on the host timeline, waits excluded:

- `E`: `scheduler.postprocess()`, `scheduler.schedule()` and the dispatch to the worker,
  measured as the gap from one forward's exit to the next one's entry. It is the
  recurrence's first term.
  Under host laws that carry `E_out` (below), it runs from the engine's input pull
  to the entry, `E_in`, and `postprocess()` and the output put fall in `E_out`.
  Under DP it runs from the latest input pull over the group before the same
  forward, where `_sync_dp_state` releases every member, so a member's wait for that
  pull is the group round's, not `E`
  ([#1893](https://github.com/jgong5/ATOM/issues/1893)).
  A forward that schedules a request for the first time also runs its admission
  inside `schedule()`, priced apart by the host laws' `admit` (`09` D54).
- `W_pre`: prepare (`ModelRunner.prepare_model`), which waits only at its two ends;
  under MTP, an output forward's prepare up to R1's wait, or to the launch on one that
  takes its status after it (below).
- `W_inputs`: under MTP, an output forward's prepare after R1's wait: the input ids,
  `prepare_inputs` and the drafter's staging; 0 on one that takes its status after its
  launch. A run without MTP never runs it; an MTP run whose law lacks it is refused by
  name.
- `W_launch`: the launch (`ModelRunner.run_model`), under MTP `compute_draft_kv`, then
  `ModelRunner.postprocess` up to the token read: the sampler, the TP broadcast of its tokens and the logprobs. A forward
  that reads no tokens ends it at `run_model`'s return.
- `W_recv`: on a pipeline stage after the first, the part of `W_launch` that
  `run_model` runs before `recv_intermediate_tensors`; the stage posts its receive
  after it (`15`). It is inside `W_launch`, never charged beside it. A first stage
  never runs it; a later stage whose law lacks it is refused by name.
- `W_post`: the rest of the forward, from the token read to its exit: the output and,
  under MTP, the draft.

**The recurrence**, for forward `n`, where `now` is the clock owner's time when the
forward is called (the previous forward's exit, or the grant that ended an idle wait) and
`R*` is the release time of a wait rule below:

```
entry      = now + E
h          = max(entry, R4) + W_pre
h          = max(h, R1) + W_inputs             # MTP only: R1 waits before launch,
                                               # unless the status is taken after it
launch_end = max(h, R7 - W_recv) + W_launch    # non-first PP stage: R7, the metadata,
                                               # holds the launch after W_recv
start      = max(end[n-1], h, R7)
target_end = start + D_target
exit       = max(launch_end, R1) + W_post      # no MTP: R1 for an output forward
end        = max(target_end, exit) + D_draft   # no draft: max(target_end, launch_end)
charge     = exit - now                        # the K1 TAR: advance_to(exit)
```

`end` and `target_end` are the runner's device state, kept across forwards; they never
touch the clock. A device-bound forward charges device time and a host-bound one host
time.

**The draft starts no earlier than the exit** (owner ruling on
[#2917](https://github.com/jgong5/ATOM/issues/2917#issuecomment-6686075949), 2026-11-06).
The host queues a forward's drafter passes before it exits (the `propose` pass in
`postprocess`, just before the draft copy wait), and a pass the device reaches first waits
for it. So `max(target_end, exit)` bounds the draft's start for every drafter, one graph
or serial passes alike, adds no host segment, and errs only by the host time after the
pass. The draft's end reaches the timeline through the next forward's `start` and
R4, which a late pass moves only when it outlasts the next forward's `E + W_pre +
W_inputs`, and on a runner that does not defer its output through R8, which holds the
forward's exit for it. There the recurrence's own check (below) charges as the draft the
forward's read of its own draft ids: its host queued the draft before that read, and
`W_post` holds the host's time up to it, the draft's preparation included.

**After the return: `E_out`** (owner ruling on
[#1345](https://github.com/jgong5/ATOM/issues/1345), 2026-10-18). `Scheduler.postprocess`,
the output put and the loop's way back to `pull_and_process_input_queue` run after the
forward returns. `clock.charge` advances the reply's `predicted_s`, the forward's exit,
then its `out_s`, `E_out`, so the engine's input pull and output send sit at
`exit + E_out`; the forward's charge stays the forward. `E` stays the recurrence's first
term and, where `out_s` is set, covers the pull to the next entry, `E_in`. A replay sends
a real record's `t_pull_ns - t_exit_ns`; predict sends the charged forward's `E_out` host
law, fitted on records that stamp the pull
([#1480](https://github.com/jgong5/ATOM/issues/1480)). Host laws with no `E_out` leave `E` whole
and the pull at the exit; once any kind has one, a kind without one is refused. Under DP
each member's pull, its own release plus its `out_s`,
joins the group's rounds (`group_out`), never the device-end `max`; the member returns
at its own pull and `group_targets` keeps releases only. The put lands at the pull,
after the real put: the records' `t_put_ns` measure that gap.

**What the ruled order implies.**

- **The sampler launch runs under R1.** `ModelRunner.postprocess` launches the sampler,
  and with TP above 1 the `get_tp_group().broadcast` of its tokens, before
  `prepare_sampled_ids` reaches the R1 or R8 wait. They end `W_launch`, so a device-bound
  output forward launches them while it waits, as ATOM does
  ([#1409](https://github.com/jgong5/ATOM/issues/1409)).
- **With every host law at zero**, a forward exits at the latest of `now`, R4's release
  and, for an output forward, R1's: in a run of output forwards, forward `n` charges the
  previous output forward's device time and the first output forward charges 0, one
  output forward later than a charge of each forward's own device time.

**The wait rules.** Rule numbers are #815's.

| rule | applies to | where | waits for | ATOM site |
|---|---|---|---|---|
| R1 | output forward, single stage, on a runner that defers output | after launch; with MTP also before launch, unless the forward takes its status after its launch | the previous output forward's `target_end`; with MTP before launch, then `L_mtp` | `tokenIDProcessor.recv_async_output`, from `prepare_sampled_ids`; with MTP, `tokenIDProcessor.recv_spec_status`, from `prepare_input_ids` in `ModelRunner.prepare_model`, or after the launch from `take_deferred_spec_status` in `ModelRunner.forward` |
| R4 | every forward, single stage | forward entry | `end[n-2]` | `ModelRunner._gate_staging_reuse` |
| R6 | every forward, PP | forward entry | this stage's `end[n-pp]` | `ModelRunner._advance_forward_vars`, the `forward_vars` ring |
| R7 | non-first PP stage | device start, host launch | the upstream stage's `end`, and its host send | `GroupCoordinator.recv_tensor_dict`, from `recv_intermediate_tensors` (`atom/distributed/pp_comm.py`) in `ModelRunner.run_model`: the metadata on gloo holds the host, the tensors the device |
| R8 | output batch, on the last PP stage or a single stage whose runner does not defer output | after launch; with a drafter, also before the exit | its own `target_end`; with a drafter, then its own `end`: the forward leaves no earlier than it | `tokenIDProcessor.prepare_sampled_ids`'s `tolist`, on a runner that does not defer output ([#3174](https://github.com/jgong5/ATOM/issues/3174)); with a drafter, then `prepare_draft_ids`'s `cpu` ([#3544](https://github.com/jgong5/ATOM/issues/3544)) |

**The MTP status copy, `L_mtp`** (owner ruling on
[#2080](https://github.com/jgong5/ATOM/issues/2080), 2026-10-25). With MTP, R1 releases
`L_mtp` after the previous output forward's `target_end`: the time from its
`forward_done_event` to `recv_spec_status`'s return, the status copy's latency.
A host law prices it on the waiting forward's `(1, tokens, seqs)`, fitted beside the
others (`09` D54). The device's first-command dispatch on an idle queue, from the
launch's host record to its device start, is not modelled; #2080's named result
measures its share of a decode period.

**A status taken after the launch** (owner Ruling (a) on
[#4647](https://github.com/jgong5/ATOM/issues/4647#issuecomment-7611002264), 2026-12-11).
`ModelRunner.prepare_model` builds a step without the previous verify's status and
takes it after the target's launch (`spec_status_deferred`, then
`take_deferred_spec_status`) when the step is a prefill with no decode rows, a DP
dummy at a step its group prefills included, or when its attention builder advances it
from the previous verdict on the device (`consumes_device_verdict`). Such a forward
waits for no status before its launch: it launches at its own prepare end, and R1
holds only its exit, as without MTP. Its `W_inputs` and `L_mtp` labels are 0 (`09`). A
mixed step and any other decode wait before their launch. A run reads ATOM's condition
(`runner.overrides.status_deferred`), asking the builder every step, as ATOM does; a
law's priced check reads it off the record, a status wait begun after the launch's
start.

The DP barriers are not wait rules: the step-seconds `all_gather` carries each
member's charge, and the CA's member join grants each member's step end in turn (D3, `15` D90). PD's
KV transfer keeps its own model (D6).

Stage 2 builds R1 and R4 ([#825](https://github.com/jgong5/ATOM/issues/825)). R6 and R8
come with the stage sends ([#468](https://github.com/jgong5/ATOM/issues/468)), R7 with
[#1200](https://github.com/jgong5/ATOM/issues/1200): a simulated stage loop receives `pp_data`
at the forward's call, its launch after `W_recv` waits for the metadata's arrival (#1529) and its device start for
the tensors', and a non-last stage sends at its launch end (#1324).
The gate charges a PP record's stages together, step by step, and predicts both waits
between them that ATOM's stage loops hold outside the recurrence: the head's
`recv_tokens` before it schedules, released at the last stage's exit of forward `n - c`
or of a later output forward holding a request it schedules, and a downstream stage's
`recv_metadata`, released at the head's call ([#1325](https://github.com/jgong5/ATOM/issues/1325)).
`c` is the head's cap on forwards in flight, ATOM's `pp_max_inflight`: the stage count
`pp`, twice it over the HIP IPC stage boundary, or `ATOM_PP_MAX_INFLIGHT`. A pipelined
record's engine files state it, and a record without it reads `pp`
([#4736](https://github.com/jgong5/ATOM/issues/4736)); R6's `forward_vars` ring keeps `pp`
slots.
On a machine spec's carriers it prices each send as `StageSends` does (`15` D91): the
receive posted at the prepare end plus `W_recv`, the RCCL parts behind the previous
frame's, the receiver's device end and its own send's hold, and a sender's device start
behind the send it last settled. The gate infers idle flushes: the head flushes whenever
it waits for tokens, a later stage once `recv_metadata`'s 100 ms poll times out (#1449,
#1450, #1457). The record stamps each idle `flush_pp_send` that settles a send, and the
gate names, per sending stage, the steps where the two disagree (#1532).
A simulated run prices a speculative step with `D_target` and `D_draft` from the cost
backend, its `draft_terms` making the latter, and R1 holds its launch with MTP
([#1090](https://github.com/jgong5/ATOM/issues/1090)), unless it takes its status after
its launch (#4647). Under DP, each forward's
`target_end` joins the device end's `all_reduce(MAX)` under MTP, and each rank writes the
group's latest back as its output end. Its accepted drafts are `14` D83's draw.

**What-ifs.** The run-file key `host.skip` (`13`'s `--host-skip`) zeroes the named
segments, and `host_additive` (`13`'s `--host-additive`, refused on a pipeline stage)
starts each forward's device no earlier than its `launch_end` and holds its exit until
its `end`, so it charges its host segments plus its device time, where the recurrence
above overlaps them ([#4920](https://github.com/jgong5/ATOM/issues/4920)). Such a run is a
what-if: never graded, and refused by the graders. Both are keys of `23` D162's registry,
beside the KV and device-time factors (`23` D166, D167), which `run.json` records as
`what_if`.

**Measured, not hooked.** The parity recorder, `RecordingModelRunner`
(`atom/compass/parity/runner.py`), stamps host time around the staging gate, the launch
and the R1 wait (with MTP also the draft copy wait; on a non-first PP stage also the R7
receive, and on the last stage its own token read, which a single stage whose runner does not defer its output stamps too, as `t_read_ns`; with a drafter, either also stamps its own draft read as the draft copy wait, `t_draft_read_ns`; on a sending stage an idle
`flush_pp_send` that settles a send), and records device events at
`run_model` entry, with MTP at the target's end, on a non-first PP stage where the
received tensors are in, on a sending stage where its send starts, before it settles the
previous send, and at the forward's exit, drained with `query()`, never `synchronize()`
([#824](https://github.com/jgong5/ATOM/issues/824)). It edits no ATOM file. The
recording's engine process stamps the first input pull (`clock.idle`) and output put
(`clock.relay_queue`'s queue) after each reply, `t_pull_ns` and `t_put_ns`, into
`dp<rank>.pulls.jsonl` on the same monotonic clock; `parity.read` joins them to the
steps (#1345). It holds these stamps and its IO-thread handoff lines in memory and
writes them when the engine leaves its loop or takes its SIGTERM, as a worker holds its
step lines: a write on the loop is time the loop spends, and on a record kept on NFS the
pull stamp's write, tens of microseconds after the put stamp's, blocked about 1 ms in
most forwards, inside the `E` it opens
([#2726](https://github.com/jgong5/ATOM/issues/2726)).

**The recurrence's own check, provisional.** Fed each real record's measured device
windows and host segments, and under MTP each forward's `L_mtp` measured as `09` D54
labels it, whether or not its wait began before the event, the recurrence must
reproduce the measured host period from
p10 to p90 within 2% per step kind (decode, output prefill, middle chunk, first after
idle), and the run total within 0.5%
([#827](https://github.com/jgong5/ATOM/issues/827)). Each percentile is read at a step,
outward of where interpolation would fall, so a kind of ten steps or fewer passes only
with every step in the band ([#1463](https://github.com/jgong5/ATOM/issues/1463)). Without it a wrong wait rule reads as
cost error. T97 records settling the thresholds.

**Accepted approximations**, each added back only if that check shows its error: TP ranks
are symmetric; PP send backpressure; the MTP plus DP draft barrier; the overlaps of the
copy stream, staging and `prep_stream`; in a run, the device work an MTP decode's prepare queues
ahead of its launch (metadata uploads, the SWA cursor probe, index and input-id fills), so
a launch that finds the device busy starts its device early by that work, which no cost
backend prices (owner ruling on
[#2092](https://github.com/jgong5/ATOM/issues/2092#issuecomment-6397638783), 2026-10-25).
The check feeds each MTP decode's `d_gap_ns` as that work, after the last device end:
uncharged, #2144's c=1 and c=16 DSpark records measure -0.73% at decode p50 at `debfaf80a`
([#2491](https://github.com/jgong5/ATOM/issues/2491)). One more follows from #815's ruling 2, which
makes `E` the recurrence's first term: `E` is charged inside forward `n`'s TAR, but
`scheduler.postprocess()` and `schedule()` run before the forward is called, at `now`, so
their clock reads (the first-token stamps, the waiting-prefill age, the arrivals a
`schedule()` admits) sit up to `E` early. Where the reply carries an `out_s` they run at
the pull: `postprocess()`'s reads up to `E_out` late, `schedule()`'s up to `E_in` early. **Detected, not modelled:** implicit waits on
pageable copies, and launches blocking on a full hardware queue. The check names each
failing step with its residual against the device work queued at its launch.

**ATOM's bugs are fixed in ATOM, not simulated** ([principle 9](README.md#design-principles)).
Here that means a sync stall in ATOM's step adds no host segment or wait rule to the
recurrence above. Every ATOM bug Compass leaves unpriced, a stall or not, is an issue
under the
[`atom-issue`](https://github.com/jgong5/ATOM/issues?q=label%3Aatom-issue) label; each
states its estimated effect, and its named result measures it.

### The case that is not a "wait" problem at all

`DecodeEngineCore._recv_prefill_done` blocks in a background thread and calls
`DecodeScheduler.on_prefill_done`, which stamps `seq.first_token_time = time.time()`.
Intercepting the block fixes nothing. The rule is about **when the handler runs**:

> **Handler threads stay where they are. TSO delivery runs each one at its message's
> timestamp, while the clock owner waits.**

Moving `on_prefill_done`'s logic into the step loop instead would change ATOM's thread
model (D1).

Left alone, the handler runs whenever its thread wins the race, so which step's
`schedule()` sees the sequence changes from run to run. TSO delivery fixes that without
touching the handler: the receive wrapper holds the frame, and the clock owner's
`advance_to` walks the pending arrivals in order — set the LP clock to the arrival time,
release one message, wait until the handler thread is back at its wait point, release
the next. `time.time()` inside the handler then reads the arrival time, and `schedule()`
never sees a message from its future. While the handler runs, the clock owner is parked
in its CA call, so one executor handles events in the LP at a time, as with HLA's
single-threaded callbacks. **`on_prefill_done` needs no change.** The cost is that a
simulated run never reproduces the real lock-free race between this handler and the step
loop.

### Open issues

- ~~The counts above are estimates from a synchronization inventory, not from a completed
  pass over the code. The first implementation task should be to produce the exact
  classified list and check it in.~~ **Done, 2026-09-21.** `tests/compass/sync_scan.py` and `sync_sites.json`.
- ~~The literal `time.sleep(2)` in `DecodeEngineCore._post_model_load_hook` ... it must
  be *checked*, not assumed.~~ **Checked, 2026-09-21, and both halves hold.** It is
  reached only from that hook, and `DecodeEngineCore` is constructed only by
  `DisaggCoreManager`, which `LLMEngine.__init__` selects only under
  `config.enable_rapidserve` — so "RapidServe-only" is exact.
  Its purpose is verified by the code around it: the sleep sits between importing
  decode's weight IPC handles and acknowledging to prefill, and prefill measures free
  VRAM for KV sizing only after that ACK. It must stay on the real clock. Nothing in ATOM
  couples it to whether weights are real, but `Config` keeps a simulated runner from it:
  `--enable-rapidserve` selects `RapidServeModelRunner` only when `runner_qualname` is
  still the default (`Config.__post_init__`), and otherwise `Config` raises `ValueError`
  unless `runner_qualname` is in `RAPIDSERVE_RUNNERS`. The cost, for a runner that list
  names, is two real seconds of startup and no modelled time, because it runs before
  READY and therefore before any arrival.
- The scanner's boundary is a list of exclusions, not a graph. It reads every `.py`
  file under `atom/` except the entries `UNSCANNED_ROOTS` names, each with its reason,
  so a package added anywhere is caught; but a blocking call under an excluded entry is
  invisible to the test, and so is one reached through a call shape the scanner does
  not know.

---

## D5. Timers, clock reads and control commands

### Problem

Some time-dependent behaviour in ATOM changes what the scheduler does; some only decides
when to declare something broken; some is a command from outside the request path. Each
needs a stated answer, and a wrong one either changes the schedule or hides a cost.

### The sorting rule

> **Can the CA reach it?**
> Yes (a Python `time.*` read, an asyncio timer) -> it runs on the LP clock.
> No (a compiled Rust constant, an OS-level wait) -> configuration, or left real on purpose.

This replaces the earlier rule, *"does it change which batch gets scheduled? — if not,
disable it"*. Deterministic-simulation testing (FoundationDB, madsim, turmoil) puts every
timer on the virtual clock and stops sorting them by purpose: a failure detector then
fires in simulated time, only when the simulated system really is that slow, which is
the right behaviour. Disabling it was a second mechanism for no gain.

### Configured, because the CA cannot reach them (K8)

| Thing | Where | Simulated run |
|---|---|---|
| Atomesh health check + circuit breaker | `--disable-health-check --disable-circuit-breaker` | switched off; the flags are already used in ATOM's own CI launcher |
| Atomesh fan-out request bound, default 5 s (`request_timeout` in `atom/mesh/src/core/worker_manager.rs`) | `--worker-request-timeout-secs` (#478) | set large |
| Atomesh request bound, default 1800 s: reqwest's total timeout on each request to a worker, its streamed response included (`AppContextBuilder::with_client` in `atom/mesh/src/app_context.rs`) | `--request-timeout-secs` | set to a year by `deploy.sh` and `pd_sim.sh`; a simulated stream outlasted 1800 wall s at c=256 (#2450) |
| Atomesh prepare queue, default 10 jobs a prepare thread, the threads half the host's CPUs (`PREPARE_QUEUE_SLOTS_PER_WORKER` in `atom/mesh/src/config/types.rs`); a full queue answers `503 prepare_queue_full` | `--prepare-queue-capacity` | set past any run's requests in flight by `deploy.sh` and `pd_sim.sh` (`COMPASS_SIM_ROUTER_BOUNDS` in `scripts/compass/_lib.sh`), under a recorded router's pool too; in 1P1D the traffic LP's bursts, released faster in wall time than requests arrive, overflowed 60 jobs at c=256, and a refused request, already stamped on both frontends' channels, left frontend-P and frontend-D each waiting on the other (#4541) |

The 30 s `DEFAULT_WORKER_HTTP_TIMEOUT_SECS`
(`atom/mesh/src/core/worker.rs`) is never reached: it is the default of a client whose
only request is the health check, which a simulated launch switches off and which sets
its own timeout (#477). The fan-out bound bites whenever the CA holds an LP while wall
time passes, which includes virtual time running **slower** than wall under saturation
(0.30x measured). It is not optional.

### On the LP clock (K7), and why nothing needs a flag

Every Python-side `time.*` read goes through the clock substitution of D9 item 2 and
returns LP time. Every asyncio timer becomes a virtual timer with no code change, because
the frontend's event loop itself runs on LP time (D5.1): the Anthropic SSE ping
(`_ANTHROPIC_PING_INTERVAL_SECONDS`, 5.0 s, read in `anthropic_messages` in
`atom/entrypoints/openai/api_server.py`), uvicorn's `--timeout-keep-alive` (parsed and
applied in that file's `main`), and the stream silence warning (`SILENCE_LOG_SECONDS`,
30.0 s, clock reads in `FrameWait` and `longest_silence_seconds` in
`atom/entrypoints/openai/streaming_dispatch.py`).
Each fires only if the simulated system is really that slow, which is when a real one
would fire it too.

The pacing timers are local next events the clock owner hands to
`next_event(t, t_daemon)` (D4, K3):

- `KV_IDLE_DRAIN_INTERVAL_S = 0.001` (`atom/model_engine/engine_core.py`), gated in
  `EngineCore._advance_idle_kv_transfer`, is essential and joins `t`.
- Daemon deadlines (#533), which join `t_daemon`: the engine's metrics push
  (`EngineCore.busy_loop` and `DPEngineCoreProc.busy_loop`) and the API server's refresh
  loop (`_periodic` running `_refresh_metrics_once` in `api_server.py`), both paced by
  `ATOM_METRICS_UPDATE_INTERVAL_S`. **Metric cadence is virtual time again**,
  as revised `11` D72 also decides (its first version kept it on the real clock): an
  observer in the traffic LP scrapes `/metrics` every `scrape_interval` of simulated
  time. `11` D72 carries the observer and the reasons.
- uvicorn's server tick, a 0.1 s `asyncio.sleep` in `Server.main_loop`, and its
  keep-alive timeout are daemon deadlines too. They are uvicorn's code, not ATOM's, so the
  sync inventory (`tests/compass/sync_sites.json`) has no row for them; the frontend
  declares them in `DAEMON_TIMERS` (`compass/core/loop.py`), and ATOM's adapter the
  refresh loop in the loop's `daemon_timers` part (`compass/engines/atom/loop.py`).

### Must read the LP clock — these three change scheduling (K2)

- **`PrefillDelayer`** (`atom/model_engine/prefill_delayer.py`, gated by
  `ATOM_ENABLE_PREFILL_DELAYER`). Its `should_allow_prefill` performs a cross-DP
  `all_reduce(SUM)` every tick on every rank. Its input `oldest_waiting_age_ms` reads
  `time.time()` in `Scheduler._oldest_waiting_prefill_age_ms`. The delayer's own module
  docstring says it is deliberately *tick*-based for determinism; **this is its one
  wall-clock leak, and skew between DP ranks would make them decide differently and
  desynchronize.** Fix the leak, keep the delayer.
- **`Scheduler._passed_delay`** / `--scheduler-delay-factor`.
- **The arrive, leave and first-token stamps** D4 lists under K2.

### Leave on real time, deliberately

- `AsyncIOProcManager.monitor_procs` (`atom/model_engine/async_proc.py`) —
  `multiprocessing.connection.wait` on process sentinels. OS-clock, unreachable from
  Python, and it is a **death detector**, not a timeout. Keeping it real is correct (K8).
- Shutdown joins (`CoreManager.close`, `AsyncIOProcManager.exit`), outside the
  simulation window (K9).

The only requirement is that these stay on the *same* clock as each other:
`CoreManager.close`'s `time.monotonic() + 5` is patchable while `monitor_procs`'s wait
is not, so virtualizing only the former makes the two halves of shutdown disagree.

The control-command reply deadline stays real too (K8, ruling on #964, 2026-10-14; its
reads are in `_KEPT_REAL`, `compass/engines/atom/clock_modules.py`): a control command is
out-of-band and produces no simulated event (#886), and the LP clock moves only while
its owner takes a grant, so a deadline on it would never expire while the owner waits.

### D5.1. The simulated run uses stdlib asyncio, not uvloop

The frontend's clock owner is its event loop, and hosting LP time needs two things from
it: timers that expire on the loop's `time()`, and a Python-level point where the loop
blocks, to call `next_event`. The stdlib loop has both — `_run_once` judges timer expiry
and the select timeout from `self.time()`, and blocks in `self._selector.select(timeout)`,
whose selector is replaceable. uvloop has neither: `call_at` becomes a libuv timer counted
in real milliseconds, and the loop blocks inside `uv_run` in C. The only way to keep
uvloop is to intercept `clock_gettime` and `epoll_wait` for the whole process, which is not
an additive change at an existing site. So a simulated run passes uvicorn a stdlib loop
class through `loop="module:Class"`, where `main` in `api_server.py` already chooses the
loop. Only the loop implementation changes; processes, threads and the serving topology
do not (D1), and the frontend's service times come from the model, not from the wall.

ATOM's gRPC server is the one exception to D1 here (`23` D176). In a real run it serves
grpc.aio on a stdlib loop of its own in thread `AtomGrpcServer`; on a simulated gRPC run its
servicer's handlers move onto this loop, the frontend LP's one clock owner, while its wire
keeps that thread and loop, handing each message it reads to this loop and writing each one
the servicer sends.

### Control commands

The engine registers its out-of-band commands in `EngineUtilityHandler._UTILITY_HANDLERS`
(`atom/model_engine/engine_utility.py`). Each arrives on the control channel, runs on the
step loop between steps, reaches a worker, if at all, through the in-LP RPC (K6), and
replies on the output channel, except the fire-and-forget `abort_request` and
`get_mtp_stats` (`FIRE_AND_FORGET_UTILITY_CMDS`), which never reply.

| Commands | Simulated run | Why |
|---|---|---|
| `abort_request`, `get_mtp_stats`, `get_mtp_statistics`, `get_cache_statistics`, `finish_weight_sync`, `get_weight_sync_status` — call no worker | **run as usual** in the engine; `get_mtp_statistics` and `get_cache_statistics` are refused by the frontend from its clock owner (below), as `/debug/mtp_stats` and `/debug/cache_stats` send them | engine state only, inside the LP. `abort_request` fires when a client disconnects and changes scheduling, so it must stay |
| `start_profile`, `stop_profile` (HTTP routes `start_profile` and `stop_profile` in `api_server.py`), reaching worker methods `start_profiler`, `stop_profiler` | **refused**, by the frontend from its clock owner and by the runner | a real profiler slows every later step; charging it zero is a silent simplification, and a profiled system is not what is simulated |
| `update_weights`, `update_weights_shm`, `update_weights_ipc` (worker methods `update_weights_from_shm`, `update_weights_from_ipc`), `discard_failed_weight_sync`, `release_memory`, `resume_memory`, `clear_kv_cache`, `configure_hidden_states` | **refused** | RL weight sync and sleep/wake. The API server has no route to them; the only senders in the tree are in `atom/rollout/` (`async_engine.py`, `weight_sync.py`), a Python interface for external RL frameworks whose `AsyncLLMEngine` a simulated run refuses at startup as an offline engine. Simulating them needs cost models for weight transfer and memory release that do not exist |
| `collective_rpc` | **as the worker method it names** | it runs a method `COLLECTIVE_RPC_METHODS` (`atom/model_engine/collective_rpc.py`) opens, on every rank; the runner refuses `configure_hidden_states` and answers a name it does not define with ATOM's missing-method reply. Its only sender is `AsyncLLMEngine`, refused as above |

A command is refused by the **simulated runner**, in the worker method it reaches, with a
reply naming that method (`command:<method>`), not an exception, and is counted in the run
summary's refusals (D3.5). An exception would end the engine for a command a client sent
while serving; the reply goes back through ATOM's handler, and the run continues. Any
`command:` refusal makes the run a coverage report, not acceptance evidence, as every
refusal does (`08` D50.1), and for a reason of its own: ATOM's handler still applies its
own half of the command (it marks the profiler active, or the engine asleep), so what runs
after it is no longer the deployment being simulated.
ATOM's handlers are unchanged, the command travels its real channel, and a refusal is
visible rather than a silent zero.

The frontend refuses `CoreManager.broadcast_utility_command_sync` called on its clock
owner (`_refuse_sync_utility_commands`, `atom/compass/run/__init__.py`; ruling on #1076,
2026-10-15): the replies reach it only at that owner's next clock call. The HTTP route
answers 500 naming the command, and the frontend hands in a `clock:` refusal. Off the
clock owner the call is ATOM's.

### Deleted for free by D6

In `atom/kv_transfer/disaggregation/`:

- the MoRI-IO bare-`continue` spin with no sleep and no deadline
  (`MoRIIOConnector.start_load_kv`)
- the Mooncake staging-pool busy-wait (`MooncakeConnector._acquire_staging_slot`)
- Mooncake's `PREFILL_LOOKUP_TIMEOUT = 60` blocking `Condition.wait_for`
  (`MooncakeConnector._wait_for_prefill_data`) and its 2.0 s doubling RDMA retry
  (`_rdma_write_with_retry`)

### Open issues

- A real bound configured off removes a safety net from a long unattended run. The
  simulator should log, once at startup, exactly which K8 bounds it configured, so a hung
  run is diagnosable.

---

## D6. KV transfer: simulated, not carried

### Problem

True PD disaggregation (D2) moves KV between deployments by RDMA. The project
requirement is that simulated execution must not depend on real devices, and that
bandwidth and interconnect are configurable rather than read from hardware. Real RDMA is
therefore out.

### Connector landscape (verified)

`KVConnectorFactory` (`atom/kv_transfer/disaggregation/factory.py`) registers:

| Name | Model | Classes |
|---|---|---|
| `moriio` (**default** when unset, `factory.py::KVConnectorFactory.create_connector`) | RDMA **read**, pull: decode reads from prefill | `moriio_connector.py` |
| `mooncake` | RDMA **write**, push: producer writes into consumer | `mooncake_connector.py` |
| `multi` | fan-out wrapper | |
| `lmcache_offload` | CPU/NVMe offload, **not** P/D | `offload/connector.py` |

There is **no NIXL connector** in this tree.

The ABC is small and has **no `send_kv` / `recv_kv` verb** to fake
(`disaggregation/base.py`):

- worker (`KVConnectorBase`): `register_kv_caches`, `start_load_kv`, `get_finished`,
  `get_finished_recv_blocks`
- scheduler (`KVConnectorSchedulerBase`): `get_num_new_matched_tokens`, `build_connector_meta`,
  `update_state_after_alloc`, `request_finished`, and the send-claim hooks
  `should_defer_free`, `send_finished`, `source_blocks_released`

Another scheduler-side hook is not on the ABC: `process_completions`, which the scheduler
calls on each completion report when the connector defines it
(`scheduler.py::Scheduler._update_from_kv_xfer_finished`).
The offload and `multi` connectors define it; Mooncake and MoRI-IO do not.

### The seam

Every connector's completion reaches the scheduler through **one** method:

```
model_runner.py::ModelRunner.async_proc_aggregation
  -> engine_core.py::EngineCore._poll_kv_transfer_progress
     -> scheduler.py::Scheduler._update_from_kv_xfer_finished
```

That single funnel covers any backend, which is why a simulated connector is cheap.
It is pipelined: `async_proc.py::AsyncIOProcManager.call_func_with_aggregation` keeps one
aggregation in flight, so each poll returns the workers' `get_finished` snapshot taken at
the previous poll, which started that aggregation. A transfer that ends between two polls
is reported at the second poll after it ends, not the first (#1155).

### Design

A `SimulatedKVConnector` is registered through the existing factory. It reproduces
**Mooncake**, the backend ATOM's PD CI deploys (`.github/scripts/atomesh/pd_server_atom.sh`,
`start_prefill` and `start_decode`), and implements **scheduler-side hooks only**: sends
and receives both run on the engine's step loop, and no worker takes part.

- Each decode and prefill rank pair is one FIFO link, unless the link states the NIC's
  rate; then the writes into one decode rank share its NIC (*Fan-in on a decode rank's
  NIC*, below). On a pair link a write arriving at `a` starts
  once the pair's earlier writes have moved their bytes, holds the link for
  `bytes / bandwidth`, and completes `latency` after its last byte, at `c`. Alone on
  the link, `c = a + latency + bytes / bandwidth`. FIFO, not processor sharing: on the
  #1152 record, Mooncake TCP finished a wave posted at once smallest-first in posting
  order, the smallest within one step, which processor sharing cannot do (#1157).
  A pair's first write starts `setup` later, the link's optional `link_setup_s` (`05`),
  zero when absent: on node 18 Mooncake TCP every first write of 2 to 7 blocks on a
  pair took 9.0 to 28.1 ms longer than the pair's later writes, and its second write
  was back at their median (#1172). RDMA is unmeasured. `bytes` is exactly computable from block count x
  per-block bytes — no measurement needed. Mooncake posts a transfer as two writes,
  each paying `latency`: the blocks, with a DeepSeek-V4 request's state slot, then a
  Kimi-K3 request's KDA state slot, or DeepSeek-V4's compressor state again from a
  staging row; a write with no bytes is not posted (#2325, #2341, #2342). `latency` and `bandwidth` are
  configuration (`05`, the `interconnect` link the run file's `kv_link` names),
  satisfying the "interconnect is configurable" requirement directly.
- **Decode** posts the write request in `update_state_after_alloc` (called from
  `Scheduler._notify_connector_after_prefill_alloc`): channel
  `engine-D->engine-P:kv_write_req`, sent at `t`, arriving at `a = t + request latency`.
  It computes its own ready time `c + notify latency` and reports the request in
  `finished_recving` from `process_completions` as the pipelined funnel would: at the
  call after the first one whose clock reached it. A local event of engine-D. A request
  that finishes before it posts one, aborted while it waits, sends instead, from
  `request_finished` (called from `Scheduler._cleanup_aborted_load`), the notice that
  none will come, on the same channel, as Mooncake's consumer sends `MSG_ABORT`
  (`mooncake_connector.py::MooncakeConnectorScheduler._abort_unwritten`).
- **Prefill** records the data-ready time `r` in `request_finished` and takes the write
  request in `process_completions`, which the step loop receives inline.
  `Scheduler._mark_finished` calls `request_finished` once per finished request. There
  the producer takes Mooncake's send claim
  (`mooncake_connector.py::MooncakeConnectorScheduler.request_finished`), owner ruling
  (a) on #858: it adds the request to `_awaiting_send` when the request is not aborted
  and its `kv_transfer_params` carry `do_remote_decode`, which the router sets on every
  request it sends to prefill (`atom/mesh/src/core/placement/backend/atom.rs`).
  `Scheduler.postprocess` parks a finished request in `deferred_free_blocks` only while
  `should_defer_free` finds the claim; any other finished request frees at once. At
  `c`, reported the same way, prefill reports `finished_sending`, and
  `Scheduler._update_from_kv_xfer_finished` retires the claim through `send_finished`
  and frees the parked blocks. `source_blocks_released` does nothing. A local event of
  engine-P. Scheduler code is unchanged. Decode's notice that no write will come retires
  the claim the same way, done at the notice's arrival, and a later write request for
  the request is refused, as Mooncake's listener does through
  `mooncake_connector.py::MooncakeConnector._abort_transfers`.
- **Write-done is not a message.** Real Mooncake sends `MSG_WRITE_DONE` when the write
  ends (`mooncake_connector.py::MooncakeConnector._send_write_done`). Both ends compute
  that time instead, for two reasons: the router forwards strictly in sequence (D2), so
  the decode request, and with it the write request, exists only after prefill has
  returned, i.e. `r <= a`, which prefill asserts and refuses otherwise, so a write starts
  at `a`; and `c` depends only on the writes on this rank pair, which both ends see:
  decode sends them and prefill receives them, in the channel's order, and each `c` is
  fixed at its write's arrival, so both compute the same `c` (owner ruling on #1157). No channel is added; one message whose time both
  ends already know is not simulated. On a shared NIC only decode sees every write into
  its rank: decode computes `c`, and prefill a lower bound from its own writes (below).
- **The write request keeps Mooncake's channel** (D3). The real `MSG_WRITE_REQUEST`
  leaves a decode worker (`MooncakeConnector.start_load_kv`) for a prefill worker's
  listener thread (`MooncakeConnector._write_listener`); the simulated one leaves and
  reaches the engine process of the same two LPs, so the LP-level channel is the same
  and no worker ever sends or receives across LPs. A prefill-side local timer would not
  do: when decode posts depends on its own admission, which prefill cannot know, and
  assuming "at once" frees prefill's blocks early exactly when decode is congested.
- **Ceiling: the sharing units under RDMA.** On pair links, writes on different pairs
  never contend: FIFO per rank pair is measured on Mooncake TCP and was kept under RDMA
  through v1 by the owner ruling on #1179. The real sharing unit depends on the fabric:
  - With matched rails (`ATOM_MOONCAKE_MATCHED_RAILS`, as on the MI355X nodes crs005 and
    crs013), a producer writes through the rail engine of the consumer's HCA
    (`RailEnginePool.get`), so writes into one decode rank share its rail across prefill
    engines and queue within one engine, and one prefill GPU's writes stay under its cap
    across rails (#3051). A prefill node's HCA `N` carries its writes into the decode
    rank on HCA `N` of every decode node.
  - Without matched rails, it is the prefill rank's HCA set, which `_select_ib_devices`
    resolves for its GPU.
  - Either way, `MooncakeConnector._write_listener` hands each prefill rank's write
    requests, from any decode rank, to one `_send_executor` of `send_worker_count`
    (`num_worker_threads`) threads.

  A shared NIC prices the decode rank's NIC; the other units stay unpriced, each with its
  reading on cell X's record (*Fan-in on a decode rank's NIC*). On pair links, fan-in on
  a rail is priced at a lone writer's rate, so contended writes finish early, and decode
  admission and prefill's block release come early with them. It grows with concurrency,
  prefill ranks per decode rank and KV bytes. #3051 has its size on crs005 and crs013,
  and #2991 its share of TTFT at #1111's cell.
- It must still emit the `kv_transfer_params` blob that Atomesh relays, so
  `AtomAdapter` works unmodified. The router hard-errors if it is absent
  (`http_pd_router.rs::PDRouter::dispatch_atom_relay_internal`). The two backends emit
  **different shapes** — thirteen fields and twenty — and Mooncake's is the
  twenty; see *The blob, per backend* below. The relay timestamp (D7) is a field
  frontend-P adds to `kv_transfer_params` after the connector has emitted it, so the
  connector's blob stays the twenty.
- The consumer side must still return `(len(prompt), True)` from
  `get_num_new_matched_tokens` when `do_remote_prefill` is set, i.e. park the request
  (`mooncake_connector.py::MooncakeConnectorScheduler.get_num_new_matched_tokens`), so
  `Scheduler._park_for_remote_load` (`scheduler.py`) and the `WAITING_FOR_REMOTE_KVS`
  state behave identically. It also clears the flag in `update_state_after_alloc`, as
  Mooncake does (`MooncakeConnectorScheduler.update_state_after_alloc`), so every call
  that posts a write request is followed by that park.

### The blob, per backend

Each connector assigns `seq.kv_transfer_params_output` exactly once, so there is no
second site either row below could be describing. Each row's field set is the key
list of that one dict literal, walked out of the AST at `faab717bc`.

| Backend | Assignment | Keys | Field set, in source order |
|---|---|---|---|
| `moriio` (pull, the default) | `moriio_connector.py::MoRIIOConnectorScheduler.request_finished` | 13 | `do_remote_prefill`, `do_remote_decode`, `remote_block_ids`, `remote_engine_id`, `remote_host`, `remote_port`, `remote_handshake_port`, `tp_size`, `dp_rank`, `transfer_id`, `first_token_id`, `draft_token_ids`, `prefix_cache_hit_tokens` |
| `mooncake` (push) | `mooncake_connector.py::MooncakeConnectorScheduler.request_finished` | 20 | `do_remote_prefill`, `do_remote_decode`, `remote_block_ids`, `remote_swa_block_ids`, `remote_engine_id`, `remote_host`, `remote_port`, `remote_handshake_port`, `tp_size`, `dp_rank`, `remote_pp_size`, `hash_block_size`, `block_size`, `dcp_size`, `transfer_id`, `first_token_id`, `draft_token_ids`, `local_slot_index`, `remote_slot_index`, `prefix_cache_hit_tokens` |

The push shape is the pull shape plus seven: `remote_swa_block_ids`, `remote_pp_size`,
`hash_block_size`, `block_size`, `dcp_size`, `local_slot_index`, `remote_slot_index`.
They are a second backend's blob, not optional fields of one, and the simulated
connector, standing in for `mooncake`, emits the twenty
(`atom/compass/kv/handoff.py::transfer_params`).

Three of the seven, `hash_block_size`, `block_size` and `dcp_size`, are load-bearing
rather than descriptive. The push consumer skips its cached prefix only when every check
in `mooncake_connector.py::MooncakeConnectorScheduler.update_state_after_alloc` holds:

- the producer's pages line up with the consumer's
  (`MooncakeConnectorScheduler._remote_page_geometry`). With `block_size` and `dcp_size`
  both present, the producer's `block_size` equals the consumer's and its `dcp_size` is 1
  or the consumer's. Otherwise (either field missing), the producer's `hash_block_size`
  equals the consumer's `block_size` (an unsharded producer) or the consumer's
  `hash_block_size` (symmetric DCP);
- the request keeps no per-request cache (`seq.has_per_req_cache` is false), since a
  block delta does not carry state such as an SWA ring slot;
- the consumer's `hash_block_size` is positive.

It then sets `num_computed_blocks = seq.num_cached_tokens // hash_block_size` and
`src_block_skip_factor` to the consumer's `dcp_size` over the producer's. When any check
fails, `num_computed_blocks = 0`, a full transfer, so a blob carrying only the thirteen
never takes the incremental path. The simulated consumer applies the page rule in
`atom/compass/kv/connector.py::SimulatedKVConnectorScheduler._pages_line_up` and the
other two checks in its `update_state_after_alloc`, then prices the consumer blocks left.
It does not model `src_block_skip_factor`, and needs no term for it: the factor only picks
which producer blocks fill the consumer's, and the blocks left are Mooncake's
`dst_block_ids`, priced at decode's own `TransferModel.bytes_per_block`
(`tests/compass/test_kv_mooncake_per_req_cache.py::test_an_unsharded_producer_into_dcp2_is_priced_on_mooncakes_slices`).

`tests/compass/test_kv_blob_site.py` holds the one-site claim above. Nothing re-checks
the field sets: they describe the connectors' code as read at `faab717bc`, and where the
two differ the code is right.

### Pros

- Removes RDMA, drivers and the handshake entirely.
- Makes interconnect a first-class configured parameter, which a real RDMA run could not.
- Deletes three busy-waits and two long blocking timeouts (D5).
- Every cross-LP send and receive stays on the engine's step loop, so no LP state has
  to be shared with a worker process.
- The parked-duration gauge `_num_parked_remote_kv` (`scheduler.py::Scheduler._count_inflight_load`, logged in
  `Scheduler.schedule`) is already almost the instrumentation needed to validate it.

### Cons / open issues

- A link's `latency` and `bandwidth` are as good as its network spec, whose provenance
  says per value whether it came from a datasheet, was assumed or was probed; a link no
  probe fills prices every transfer on assumed or datasheet numbers. #3051 probed the
  MI355X rails between crs005 and crs013 (`compass/cost/networks/ionic-400g.json`).
- Mooncake requires **all** `(pp_rank, tp_rank)` pairs to report before a request
  completes (`mooncake_connector.py::MooncakeConnector._record_write_done`). The
  simulated write is one event per request, priced on the whole block table, so ranks
  with unequal shares are not modelled.
- **Refused by name under PP:** a decode side above PP 1 (ATOM has none: a producer stage
  maps its regions onto a consumer holding every layer, `consumer_region_indices`, and a
  decode head reports `finished_recving` from its own stage only); `lmcache_mp` under PP
  (ATOM's `mp/deployment.py::_validate_mp_config`); any other connector (`allocate_kv_cache`,
  above); PP with DP (ATOM's `CoreManager`, and the channel table); Kimi-K3's KDA state
  regions above PP 1 (ATOM's `_KimiMLAGDNCommon._with_kda_disagg_regions`, restated by
  `overrides.py::_refuse_kda_regions_across_stages` as a runner publishes its planned
  transfer, since no simulated runner builds the regions); DeepSeek-V4 above PP 1 (ATOM's
  `ModelRunner.get_num_blocks`, which refuses its copied state checkpoints there and which
  the simulated runner runs).

### Prefill pipeline parallelism (owner ruling on #1385)

Only prefill runs PP with Mooncake. Real Mooncake under prefill PP `K`: decode sends a
`MSG_WRITE_REQUEST` to every stage, and stage `k` writes its own layer window
(`MooncakeConnector._consumer_region_map`) from its `_send_executor`. Decode's
`_notification_listener` runs `_complete_recv` at the last stage's `MSG_WRITE_DONE`, which
reports the receive and sends `MSG_RELEASE` to stage 0 (`_send_release`); stage 0's
`_record_release` adds the request to `done_sending` after `consumer_tp_size` releases,
and the head passes it to the scheduler. Stages above 0 add nothing to `done_sending`, and
`kv_status` and `PPKVAggregator` carry offload completions only.

Simulated:

- Each prefill stage is engine LP `engine-P-pp<k>` with the PP channels (`15` D91). The
  write request reaches the head only, `engine-D->engine-P-pp0:kv_write_req`: the head is
  the one stage that receives the release and owns a scheduler, and every stage gets the
  same write requests in the same order, so one message carries what every stage's write
  needs. Stages above 0 build an inert connector.
- Each decode rank and prefill stage pair is one FIFO link, as above, pricing that
  stage's paged layers (`get_pp_indices`). Both ends feed every stage's link the same
  arrivals, so both compute each stage's write-done `c_k`.
- **`MSG_RELEASE` is not a message either.** It follows only writes both ends see: decode
  is ready at `max_k c_k + L` and sends the release then, so the head is done at
  `max_k c_k + 2L`, `L` the `kv_write_req` lookahead, and reports `finished_sending` as
  above. A channel sent from decode's step loop would free prefill's blocks up to a decode
  step late, as #1179's rejected (b).
- The PP head passes its workers' non-offload output to
  `Scheduler._update_from_kv_xfer_finished` on every poll, empty included, as
  `EngineCore._poll_kv_transfer_progress` does: this connector's workers report nothing,
  so a head that passed only non-empty output never called `process_completions`.

**Dynamic chunking** (`--enable-dynamic-chunking`, owner ruling on
[#2567](https://github.com/jgong5/ATOM/issues/2567)) sizes a sole prefill's chunks from a
latency model ATOM fits to its own device timings (`docs/dynamic_chunking_guide.md`).
Simulated, ATOM's sweep, fits and scheduler run unchanged: each device time ATOM reads, a
startup sweep forward's and a sampled prefill's, is the cost backend's price of the forward
it brackets, read on `PredictedEvent`s as the forward metrics read it
(`runner/overrides.py::_time_target`).

- **Startup.** A sweep forward runs no attention, as ATOM's dummy forward returns from it,
  and its view says so (`BatchView.skips_attention`): the step stub counts `query_square`
  and `query_cached` zero, its terms noting the price as estimated, from no observed forward
  without attention. Any other backend is refused, beside the `stage_share` check; the step
  linear law's reading is #4319's. The sweep runs before the engine's window, charged to no
  host; its forwards, a warmup and each grid size twice, count among the run summary's
  priced steps (`priced_steps`). A TP rank other than 0 prices nothing, so its sweep reads
  0 ms, and ATOM answers from TP rank 0 alone.
- **Serving.** The head's TP rank 0 hands ATOM's worker each sampled prefill's price, and
  the engine's poll installs ATOM's fit of them. A stage whose backend holds ATOM's form,
  as a step stub does whose cached query term is twice its query square, chunks as ATOM's
  predictor on that backend's terms (`tests/compass/test_runner_dynamic_chunking.py`).
- **Timing noise is not modelled**, as host jitter is not (#2808): a simulated fit passes
  ATOM's gates at its first due poll, where a real fit may be rejected, retried or given up.

### Fan-in on a decode rank's NIC (#4307)

Where the link states the NIC's attained rate (`interconnect.<scope>.nic_bandwidth_bytes_per_s`,
`spec/fields.py::FIELDS`), the writes into one decode rank share its NIC instead of
queueing on their pairs' links. `kv/transfer.py::SharedNic` builds it, opt-in (d1fb5ce17,
#3720's cell B). Cell X of M3 (#4302) needs it: four prefill instances at DP 2 write into
each of four decode instances at DP 4, under matched rails. On X's real round r8, at its own
link, pair links read its writes 20% short at p50, and the decode rank's NIC at its fitted
rate within 0.8% ([#4467](https://github.com/jgong5/ATOM/pull/4467)'s Evidence).

#### Scenarios

**Several prefill ranks write into one decode rank.** `L` is the `kv_write_req` lookahead:

```text
engine-P0, dp0          engine-P1, dp1          engine-D2, dp0 (step loop)
                                                admits r1 (from P0.dp0), r2 (from
                                                P1.dp1); device_done at t: posts both
           <--- kv_write_req#dp0.dp0 ---------- r1, arrival a = t + L
                        <- kv_write_req#dp0.dp1 r2, arrival a
                                                its NIC: r1 and r2 move from a, each at
                                                min(link, NIC / 2); one left, the link's
takes r1 inline; its    takes r2 inline; its    a poll past r1's last byte: due at
NIC to D2.dp0 holds r1  NIC to D2.dp0 holds r2    c1 + L, c1 its last byte + latency
alone: c1' <= c1        alone: c2' <= c2          per write; finished_recving a poll
poll after c1':         poll after c2':           later, as on a pair link
finished_sending,       finished_sending,       r2 the same at c2 + L
blocks freed            blocks freed
```

Alone on its decode rank, a write moves at the link's rate and completes where its pair
link puts it, its rank pair's first write paying the link's setup on both ends.

**Two decode ranks on one rail index** (X: prefill on g48, decode on g53 and g52):

```text
g48 HCA rdma0 --+--> g53 HCA rdma0: engine-D0, dp0's NIC, shared, priced
                +--> g52 HCA rdma0: engine-D2, dp0's NIC, shared, priced
g48's rdma0 carries both decode ranks' writes: not priced
```

**X's calibration and the check of its rounds:**

```text
X's calibration record (1P1D, c = 307, one decode node: an HCA per decode rank)
  rdma_link.py nic RECORD --network LINK --out NET  -> NET: the link and the NIC rate,
    each write keyed by its decode rank,               probed, the record's sha256
    paying the link latency once
  #4311 registers NET on #4309 with X's switches
X's simulated run on NET's inter_node link          -> writes into each decode rank share it
each graded real round of X
  rdma_link.py nic ROUND --network NET --check      -> overall and per decode rank: replayed
    each write keyed by its decode rank,               and real write-done p50/p90/p99,
    replayed at NET's rate, no fit                     signed median and mean |rel err|,
                                                       beside pair links; reported, not
                                                       gated (#4302 decision 2)
```

#### Decisions

- **Priced unit: the decode rank's NIC**, its rail's ingress. Decode posts every write
  into its rank (`connector.py::SimulatedKVConnectorScheduler._post`), so its LP holds
  each arrival on that NIC before it happens. Rejected: the prefill node's NIC, the rail's
  egress, which on r8 reads mean |rel err| 0.218 against 0.228, p50 and p90 alike; no LP
  sees its writes, so it needs #1179's one transfer LP per run, five tasks.
- **Unpriced, with r8's reading:** the prefill node's NIC (above); a prefill rank's
  `num_worker_threads` executor (`pd_producer.py::send_worker_count`, 16 by default),
  whose queue reads p99 6.0 ms; one prefill GPU's cap across rails, since writes with
  company only on their prefill rank keep 7.15 to 7.48 GB/s against 7.56 alone; fabrics
  without matched rails, where the unit is the prefill rank's HCA set. #1179 keeps them.
  Rejected: an executor queue before the NIC, which no r8 write waited on.
- **Discipline: processor sharing, each write capped at the link's rate** (`SharedNic`).
  Rejected: FIFO per prefill engine inside the shared NIC (#3051), new code for the 20%
  of r8's writes that had company on their own engine, with no accuracy target to buy.
- **The LP: the decode deployment's engine LP**, in that DP rank's connector, one
  `SharedNic` for its rank (`connector.py::_write`); each decode rank has its own
  `kv_write_req#dp<d>.dp<p>` channels (`compass/engines/atom/topology.py::prefill_decode_table`).
  Rejected: a transfer LP per run, 600 to 800 lines over five tasks by #1179's estimate.
- **Prefill's done time is a lower bound, not a message.** Prefill times its own writes
  into a decode rank on a `SharedNic` of its own, so `finished_sending` comes no later
  than decode learns of the write, earlier by what other prefill ranks' writes cost, and
  frees the blocks that much early. On r8 prefill's pool is far from full (KV used 11%),
  so no admission moves. Rejected: decode sending prefill each write's done time, the
  message the #1179 Ruling refuses. This departs from #1157's "both ends the same times",
  which #1157 scoped to 1P1D, xPyD out of its scope.
- **Setup per rank pair, on both ends.** A shared NIC pays `link_setup_s` on a rank pair's
  first write that moves bytes, as a pair link does (`05`'s `link_setup_s` row, #1172), so
  both ends add the same setup to the same write and prefill's bound holds under every
  file. A real start-up is the prefill rank's: `rail_engine_pool.py::RailEnginePool`
  starts a prefill rank's engine on a rail at its first request. `SharedNic.add` takes the
  write's rank pair (#4447); no network file states a setup, so no run moved. Rejected:
  once per NIC, as `SharedNic` paid it before #4447, under which a second prefill rank's
  first write pays it on prefill only and can end after decode learns of it.
- **Opt-in by the network file.** A link without the NIC rate keeps the pair `Link`,
  unchanged (`TransferModel.from_spec` reads 0); X's network file states it. Rejected:
  sharing every inter-node link, which needs a NIC rate no other network file states.
- **The check keys a write by its decode rank**, read from the consumer's write-done line
  it joins on `request_id` and `write_nonce` (`rdma_link.py::nic_writes`, #4449), and
  refuses a write that joins none, or lines of several decode ranks. Keyed by `hca`, as
  `nic` was before #4449, a write's key is its decode rank only with one decode node: on
  the c = 307 record both keys fit 9.40 GB/s, but on X's rounds one HCA carries two decode
  ranks, on g53 and g52, and on r8 the fitted rate per HCA, 11.35 GB/s, is not the decode
  rank's 10.54. Rejected: checking X's rounds by `hca`.

X's NIC rate comes from its calibration record, as its link does: #4302 decisions 1 and
10, and #4309's rule for a value measured from calibration records. `nic --out` fits it
there at 9.40 GB/s, each write paying the link latency once, as the run prices a
DeepSeek-V4.1 transfer ([#4448 Ruling](https://github.com/jgong5/ATOM/issues/4448#issuecomment-7400312106)).
That record runs on one node, its rail a loopback. At its link, 0.286 ms + bytes / 7.52
GB/s, and that rate, r8's writes read write-done p50/p90/p99 31.9/100.6/238.1 ms against
28.3/83.3/206.1 real, signed median +8.5% against -14.1% on pair links, which read
22.4/74.7/155.6 ([#4449](https://github.com/jgong5/ATOM/pull/4449)'s Evidence): p90 +21%,
where pair links read -10%; p99 +15.5%, pair links -24.5%. So at X's calibration rate the
shared NIC is closer at p50 and p99 and further at p90. A shared NIC prices one prefill
stage, and refuses more.

**What it moves.** On r8 at the c = 307 link and rate, sharing the decode rank's NIC
lengthens the write's p50 by about 9.5 ms and its p90 by 26 ms. Decode's KV receive wait
panel reads p90 566 ms real against 159 simulated (LLM-Booster #745), but its window holds
the write, whose real p90 is 97 ms; most of the gap comes after the write lands (#4323).

#### Simpler alternative

The shared NIC as d1fb5ce17 landed it, with `rdma_link.py nic` keyed by HCA and no code
task. It fits X's rate, but it checks X's rounds by HCA, and there an HCA carries two
decode ranks: the check would replay writes on a NIC the run does not price and report its
error as the run's (README principle 6). Its setup once per NIC breaks prefill's bound
under any file that states a setup. Simpler still, pair links kept, as the #1179 Ruling
had them through v1: they price fan-in at a lone writer's rate, which #4302 prices for
cell X (EX.7, PF2), and r8 reads them 14 to 20% short at p50.

#### Low confidence

None.

#### Dependencies

No spike: r8 (`x8_c1228_r8`) and the c = 307 record hold every figure above. No sync issue.
The mechanism landed as d1fb5ce17.

#### Summary

The deliverable is fan-in priced on a decode rank's NIC for cell X, its rate fitted from
X's calibration record and checked on each graded round. Non-goals: the prefill node's
NIC, the send executor, a prefill GPU's cap, fabrics without matched rails, prefill PP,
and #4323's post-write tail. Code tasks under #4302, both landed:

1. **`rdma_link.py nic` by decode rank** (`scripts/compass/rdma_link.py`, #4449,
   647be38f0): `nic_writes` joins each producer write to its consumer's write-done line on
   `request_id` and `write_nonce` and keys it by that decode rank, refusing a write that
   joins none, or lines of several decode ranks, by name; `--check` replays at the
   network file's stated rate, refusing one that states none; output overall and per
   decode rank. CPU tests in `tests/compass/test_rdma_link.py`: two decode ranks behind
   one HCA fitted apart; an unjoined write refused; `--check` on the stated rate. Named
   result: r8 replayed by decode rank at the c = 307 link and rate, beside pair links.
2. **Setup per rank pair on a shared NIC** (`atom/compass/kv/transfer.py`,
   `atom/compass/kv/connector.py`, #4447, 76880deb9): `SharedNic.add` takes the write's
   rank pair and pays `setup_s` on that pair's first write that moves bytes; decode's NIC
   passes the pair it posts on. CPU tests in `tests/compass/test_kv_remote_prefill.py`:
   two prefill ranks' first writes into one decode rank's NIC each pay the setup; under a
   stated setup, no prefill write is done after decode's. Named result: those tests, red
   at the base and green at the head.

X's recalibration (#4311) fits the NIC rate with `nic --out` on its c = 307 record, and
its registration on #4309 names the network file. `nic --check` reads X's graded rounds,
whose records stay, once #4311 records them (#4441). Neither task held cell X or #4309.
Acceptance: design review, @jgong5 asked as #1179's ruler.

---

## D6.1. KV offload to the lmcache MP server: an LP of its own

Owner ruling on [#1087](https://github.com/jgong5/ATOM/issues/1087), 2026-10-16.

### Problem

`ATOM_KV_OFFLOAD=lmcache_mp` (`arg_utils.py::kv_offload_connector_config`), which the
V4 PD-Max recipe sets on prefill beside Mooncake (a `multi` connector), stores and loads
KV through a separate `lmcache server` process. The scheduler half's adapter
(`mp/deployment.py::_make_scheduler_adapter`) and each worker's
(`_make_worker_adapter`) hold a client that lmcache 0.5.6.dev, the nightly image's,
builds with `lmcache/v1/multiprocess/transport/factory.py::RequestClientFactory.create`:
for a ZMQ URL a `transport/zmq_impl/mq.py::MessageQueueClient`, a DEALER to the server's
ROUTER at `lmcache.mp.host:port`. One `ClientPollingLoop` thread per process sends every
client's queued requests and resolves each reply's future. Stores and loads finish steps
after they are submitted, and the
server's cached chunks decide later hits for every engine that reaches it.
`NonAllocatingRunner.allocate_kv_cache` refuses the connector today.

### Decision

**One LP, `lmcache`, per server process, played by a Compass stand-in.** The server's
state (cached chunks, read locks, its queue) decides what every engine sharing it is
told, which is D7's test for an LP. The real server cannot be instrumented as the router
is: it maps each engine's KV pool over CUDA IPC and copies on the device (README
principle 2). The stand-in reproduces its channel (D3, *Lookahead sources*): it binds
the same URL, decodes and encodes lmcache's own MQ frames, answers the request types
ATOM's adapters send with the reply payloads the real server returns, and takes the
`lmcache server` flags the run names, refusing by name any it does not model. Its clock
owner is its one loop: it receives inline at its own receive point, runs the work on the
stations below, sends each reply when its job completes, and asks only NER, with `t` its
next job completion. No other thread sends.

**State.** A content index keyed as lmcache keys a chunk (model namespace and chunk
token hashes), with the `--l1-size-gb` byte budget, the eviction policy and watermark,
lookup read locks, sessions, and the read TTL. A store's chunks become visible at the
store's completion on the server clock. A TTL expiry is a daemon deadline (`t_daemon`,
#533): it changes later hits but keeps no run alive.

**Channels.** Every one is a real ZMQ path to the server's URL; the
stamp is its own header frame, as on every wrapped socket
(`clock.py::WrappedSocket`). `N` is the DP rank.

| Channel | Sender (K-class) | Receiver (mode, K-class) | Lookahead |
|---|---|---|---|
| `engine->lmcache:lookup#dpN` | step loop, at `MessageQueueClient.submit_request` (LOOKUP, QUERY_PREFETCH_STATUS, FREE_LOOKUP_LOCKS, END_SESSION); the `ClientPollingLoop` thread sends it as a relay (K4, registered at the put, as the engine output queue is) | stand-in loop (inline, K5) | `lmcache_ipc_s` (below) |
| `lmcache->engine:lookup#dpN` | stand-in loop, at the job's completion (K4) | the `ClientPollingLoop` thread, which sets the future (thread, K5); TSO delivery resolves it at the reply's arrival | `lmcache_ipc_s` |
| `engine->lmcache:transfer#dpN` | STORE or RETRIEVE of each writer rank's connector in DP rank `N`, in rank order: every TP rank, or one per group under `lmcache.mp.tp_rank_collapse` (K4) | stand-in loop (inline, K5) | `lmcache_ipc_s` |
| `lmcache->engine:transfer#dpN` | stand-in loop, at the copy's completion (K4) | step loop, in `process_completions` (inline, K5) | `lmcache_ipc_s` |

In a 1P+1D run the engine end is `engine-P`. Every cycle through the server crosses two
channels, so its lookahead is `2 x lmcache_ipc_s`, positive. `lmcache_ipc_s` is a run-file
key defaulting to the run's `ipc_s` (`2**-14` s in `scripts/compass/parity_one_node.sh`):
the recipe runs the server on loopback TCP beside prefill, the same one-host ZMQ hop as
the engine's IPC channels; sample (c) records the adapter's measured LOOKUP round trip
beside it. Startup and teardown frames
(GET_CHUNK_SIZE, REGISTER_KV_CACHE, UNREGISTER_KV_CACHE) fall outside the window and are
not counted (D3).

**The transfer channels end on the step loop, not in the worker**, as D6's write request
does. The worker connector is replaced code (it registers device tensors and records
CUDA IPC events), and its two contacts with the step loop are a fire-and-forget dispatch
(`process_kvconnector_output`) and an aggregation that answers one poll behind
(`AsyncIOProcManager.call_func_with_aggregation`). Neither lets the owner register the
worker's send before its next clock call or release a reply at its arrival, so the
PP pattern (`15` D91: the loop stamps, the worker moves bytes in a call the loop makes)
would need new ATOM call sites. The shell keeps one DEALER per transfer channel where a
real run has a client per writer rank: the stand-in keys every object by the worker id
each request carries and reads the client only to route the reply, and the writer ranks'
requests of one step leave in rank order at one instant, so the stations still serve
them in rank order. One channel per DP rank keeps the writer count out of the channel table,
which every LP and a standalone authority build from the run file before any engine
exists (`compass/engines/atom/topology.py::channel_table`; amended by #3687).

**A completion is a stamped message.** On the step loop, the Compass shell around the
scheduler half (below) sends, from `build_connector_meta`, the STORE or RETRIEVE each
writer rank's worker would submit for that metadata (`mp/worker.py::LMCacheMPConnector`
and `native_state_worker.py`, their range arithmetic reused rather than copied). The
server starts the copy at `max(arrival, server free)` and replies at its end `t_c`,
arriving at `t_c + lmcache_ipc_s`. The grant that reaches that arrival releases the
reply in `(arrival, channel, seq)` order; the shell takes it inline in
`process_completions` and reports what TP aggregation of the workers' `get_finished`
would have: `finished_saving` with the store and source-safe completions, or
`finished_loading` / `failed_loading`, once every writer rank's reply is in. It reports
at each call what it held at its previous call, as D6's connector does, because the
aggregation answers one poll behind (#1159). ATOM's scheduler half then runs unchanged.

**Idle points.** The idle offload work (`EngineCore._dispatch_idle_offload_work`, from
`_advance_idle_kv_transfer`) stays where D4 put it: the busy loop's idle point
(`clock.idle` with `_idle_deadline`), the `KV_IDLE_DRAIN_INTERVAL_S` drain a K7 timer
joining `t`. What changes is how a completion is found: a released message, not a
future polled against the wall clock. The other sites in `kv_transfer/offload/mp/` and
`chunked_scheduler.py`, scanned once #1080 drops their exclusion:

- K3: a step-loop wait on a reply, the blocking lookup below.
- K2: the defer clock in `chunked_scheduler.py::lookup_pending`
  (`OFFLOAD_LOOKUP_DEFER_S`), which decides whether admission passes over a request.
- K7: the transfer deadlines (`mp/transfer.py::_enforce_transfer_deadline`, the
  scheduler's `_enforce_transfer_deadlines`); they fire only if the simulated tier is
  that slow.
- K9: the worker connector and its heartbeat, which the simulated runner replaces; the shutdown
  drain (`_drain_kv_work_at_exit`); `perf_counter` reads that only feed counters. The
  stand-in runs no worker reaper: process death is K8.

**Blocking lookups are request and reply.** Admission reaches the blocking
`mp/lookup.py::_MPLookupClient.lookup` under the recipe's normal load, by two triggers:
a waiting request beyond the first `OFFLOAD_ASYNC_LOOKUP_DEPTH`, which
`Scheduler.schedule` never prefetched, and a prefetched lookup deferred past
`OFFLOAD_LOOKUP_DEFER_S`. Its `maybe_submit_lookup_request` (LOOKUP) and
`check_lookup_result` (QUERY_PREFETCH_STATUS) each put a request on the client (K4,
arriving at `now + lmcache_ipc_s`) and wait on its future (K5). The wait is an idle
point, `next_event(+inf, now + mq_timeout)`: the bound is a daemon deadline, not a K7
timer. While a reply is on its way, the server's job end is essential at LP `lmcache`,
so the grant reaches the reply first, as a real 300 s timeout never fires. An essential
bound would itself be work: it keeps the run alive to `now + mq_timeout` and lets LP
`lmcache`'s daemon ticks fire up to it, past the run's `bound_s`. With no reply coming,
the authority grants `+inf` and the wait returns false. The poll loop's `time.sleep`
between QUERY_PREFETCH_STATUS calls is `next_event(now + poll interval)`, an essential target, since the
loop acts then on its own, and `lmcache.mp.lookup_timeout` is a deadline it reads on the
LP clock. The stand-in takes requests in
timestamp order and replies at its job's end `t_c`; the grant that reaches
`t_c + lmcache_ipc_s` releases the reply to the `ClientPollingLoop` thread, which sets
the future before the owner returns. With positive lookahead both ways, the server's
grant to `t_c` needs only the engine's NER target, so at DP width 1 nothing more is
needed.

**In a DP group the members park** (owner ruling on #1162, 2026-10-16). The waiting
member asks NER alone. Its peers have scheduled and dispatched their forwards, and wait
on it in the step-seconds `all_gather` (`overrides.py::_group_step_seconds`;
`chunked_scheduler.py::lookup_pending`: "every DP rank waits in lockstep"), so they make
no CA call. The member join rules alone deadlock here: rule 5 lets the lone NER move no
time, and rule 3 holds the grant for the peers' send logs, which carry their own lookups
and stores to `lmcache`. While the peers count as running, the server's LBTS stays at
the group's `now + lmcache_ipc_s`, below `t_c`, so the reply is never sent.

A *park* request amends rules 1, 2 and 5, at DP width above 1 with `lmcache_mp` or
`mooncake_store` (D6.2):

- **The park.** Each member's last CA call before it dispatches a forward (real or the
  DP dummy) is a park, which ships its send log. A parked member stops regulating time
  until the group's collective completes, since it sends nothing before then but what a
  message on an offering channel brings (below): until
  every member is parked, its park stands in every round as NER with `t` and
  `t_daemon` at `+inf`.
- **Rule 1.** A park is one call however many rounds it stands in, so the NER calls a
  waiting member makes while its peers are parked are not a count mismatch.
- **Rule 2.** A round may mix NER and parks; a TAR meeting either is still refused.
  That is why the park is the last call before the dispatch: a K1 TAR between
  `_sync_dp_state` and the dispatch would meet the waiting member's NER in one round.
- **Rule 5.** The waiting member's NER rounds complete with its peers parked and move
  its time alone. A parked member moves no time, and walks the thread-channel messages
  a round releases to it inside its call, so I1 holds.
- **Release.** The round in which the last member parks releases every member at the
  group's time, the latest member's `now`, not its own. A peer parked at `t0` leaves at
  the waiting member's `now` after the reply, so its forward starts when the late
  member dispatches, and #988's step-end rounds keep one base (rule 2's equal `T`).

A parked member's call takes no reply until the release, or until a grant releases it a
message on an offering channel (D3): it then walks what was held for it, makes the sends
its handlers offered, and parks again (D6.2's *A stale hit renewed inside a DP group*
walks it). The authority holds what a
round releases on its channels; at the release the member walks those messages inside
its park call, its clock at each one's arrival in turn, then leaves at the group's
time. Its clock therefore moves only inside its own call, and the step table records
each held release from the clock the releasing grant found. The check refuses any TAR
from the return of `_sync_dp_state` to the park. On an idle DP step,
`_advance_idle_kv_transfer` runs `_poll_kv_transfer_progress` inside that window,
before `_execute_dummy_batch`. D4 lists the poll as K1, but it asks the authority
nothing: a completion is a released message, taken inline. The check therefore passes
an idle step.

`settle_before_collectives` cannot host the park: the collective the peers wait in,
the step-seconds `all_gather`, runs in the runner, not on the clock owner thread. The
park is one call on the step loop before the forward dispatch, and costs one CA round
per step per member.

**Service time.** Two stations in the server LP: the request loop, one server, FIFO,
pricing a LOOKUP by a declared law in prompt chunks and the bookkeeping requests at a
declared constant; and the copy engine, a stated width, pricing a STORE or RETRIEVE as a
`TransferModel` (`compass/cost/kv_transfer.py`) over the machine spec's host link, `bytes` the
chunks moved times a chunk's bytes (*Sizing*, below). The copy engine applies no
derate, unlike `TransferModel.from_spec` on a fabric link: the spec states the host link
as a copy reaches it, not as a peak (`spec/fields.py`, `interconnect.host_link`;
`run/__init__.py::_lmcache_stations`). Both stations' laws are declared until measured;
their accuracy is out of scope here.

**Sizing** (amended by #3687). LP `lmcache` takes a chunk's bytes and the state image from
the plan of the deployment it serves, the prefill side's in a P/D run, as the simulated
P/D connector takes its transfer (`run/__init__.py::_planned_transfer`). At
`get_num_blocks` each member's TP rank 0 runner publishes in its engine's `.kv_block` file
(`runner/overrides.py::publish_planned_transfer`) its paged KV block's bytes, the block
that file carries for a P/D transfer, and its state image: the `image_bytes` of its
PAGE-backed checkpoint spec where native-state saves carry an image
(`native_state_worker.py::stores_state_images` of `Config.state_replay_tokens`), else 0.
Under DeepSeek-V4's bounded replay (`ATOM_DSV4_STATE_REPLAY`) saves store the PAGE KV
alone and `native_state_layout.py::build_native_state_mp_layout` registers no image group,
so the image is 0 there. A chunk's bytes are the block's times the server's `--chunk-size`
over the block's tokens, `kv_cache_block_size`, which `Config` fixes before
`_launch_lmcache` reads it and hands LP `lmcache` at launch. ATOM's workers register their
PAGE regions per block of those tokens
(`mp/worker.py::LMCacheMPConnector.register_kv_caches`; for DeepSeek-V4
`native_state_worker.py::NativeStateLMCacheMPConnector.register_kv_caches` through
`build_native_state_mp_layout`), and DeepSeek-V4's planned block is exactly those regions
(`DeepseekV4AttentionMetadataBuilder.get_kv_transfer_tensors` refuses any other sum). A
pool whose charged entry carries alignment padding is overstated here as in the P/D price.
The image comes from the spec the scheduler half binds, whose presence makes ATOM's
scheduler half native-state
(`mp/connector.py::LMCacheMPConnectorScheduler.bind_block_manager`).

LP `lmcache` reads the plan before it starts its first job, on the first stamped request
released to it, and builds the copy station's `TransferModel` then. Every member has
published by that time: an engine plans its pool before it builds its scheduler and the
lmcache client in it (`engine_core.py::EngineCore.__init__`), and the API server sends no
request until every DP rank is ready (`CoreManager._wait_for_all_ready_signals`). Until
then the stand-in answers the unstamped startup frames, which need no bytes, over an
empty index. It reads every member's file under `_planned_transfer`'s wait and refuses,
by name, a member that published none within `PLANNED_BLOCK_WAIT_S` and members that plan
different blocks or images. The publication's P/D refusals
(`_refuse_kda_regions_across_stages`, `_refuse_fp4_indexer_regions`) stay with a P/D side.

No run file states either value or a writer count (*Channels*). `_launch_lmcache` still
refuses before the start what needs no plan: a deployment and a run file that disagree on
whether LP `lmcache` runs, the decode side, an entry without `server`, `lookup_s` or
`request_s`, a server flag the stand-in does not model, a chunk size that is not a
multiple of `kv_cache_block_size`, as ATOM's workers refuse it, and an entry that states
`writers` or `state_bytes`, which nothing reads any more. `compass advice` writes the
entry it writes today, the server's flags and the request loop's declared laws, and
`lookup_thread` as its instances turn `OFFLOAD_MP_LOOKUP_THREAD`
(`compass/engines/atom/advice/check.py::_lmcache`); `scripts/compass/parity_one_node.sh`
writes the same entry, with no image read from the real run's log.

#3641 builds the sizing: the image published where saves carry one and the block file of
an `lmcache_mp` deployment, the plan read shared with `_planned_transfer`, LP `lmcache`
started with the block's tokens and no size, the chunk-size check at launch, and the
shell's image check dropped (`runner/overrides.py`, `run/__init__.py`,
`kv/lmcache_server.py`, `kv/lmcache_mp.py`). #3674 builds the channels and the retired
keys: one transfer channel per DP rank, the writer check dropped and both keys refused
(`clock/channels.py`, `kv/lmcache_mp.py`, `run/__init__.py`,
`scripts/compass/parity_one_node.sh`).

**Scenarios** (#3687). #3641's exit, an S5 point of `19` D116 starting under a step stub:

```text
DeepSeek-V4-Pro, DP attention over 8 ranks, --chunk-size 256 --separate-object-groups

frontend                 engine.dp0 ... engine.dp7          LP lmcache
_launch_lmcache:
  flags, laws, no
  writers/state_bytes;
  256 % block 256 == 0
  start LP lmcache(256) ----------------------------------> bind the URL, serve
                         EngineCore.__init__, each member:
                           get_num_blocks: rank 0 writes
                           now-engine.dpN.kv_block
                           {block_bytes, image_bytes}
                           Scheduler, shell, client
                           GET_CHUNK_SIZE, unstamped -----> 256, at once
                         READY from all 8: API server up
request                  LOOKUP on lookup#dpN ----------> first job: read the 8
                                                            files, all alike; chunk
                                                            = block x 256 / 256;
                                                            build the copy station
                         STORE on transfer#dpN ---------> copy: KV chunks and image
                                                            on host_link, ends at t_c
                         process_completions <----------- reply at t_c + lmcache_ipc_s
```

#3674's exit, a `compass advice` point at TP8 without DP attention whose pages are
sharded, so every TP rank writes (an MLA model collapses to one writer):

```text
compass advice   entry: server flags, lookup_s, request_s
compass run      run file: data_parallel_size 1 and the entry as written
channel table    lookup#dp0, transfer#dp0: no writer count
_launch_lmcache  no writer check; starts LP lmcache

engine, its shell on the step loop               LP lmcache
build_connector_meta, one step:
  rank 0 STORE, worker_id 0 --+
  rank 1 STORE, worker_id 1 --+  transfer#dp0,
  ...                         +- 8 seqs, one ---> copy queue in (arrival, channel,
  rank 7 STORE, worker_id 7 --+  DEALER, one       seq) order: ranks 0 to 7;
                                 instant           objects keyed by worker_id
process_completions <---------- 8 replies on ---- each at its copy's end, routed
  finished_saving once all 8    transfer#dp0      to the DEALER's identity
```

**Fake-model duties.**

- The simulated runner's worker half is a null connector, as `compass`'s is: it
  registers nothing, sends nothing and reports nothing; the forward's duration is the
  backend's.
- A Compass shell, built in place of the `lmcache_mp` connector through
  `KVConnectorFactory`, wraps ATOM's real scheduler half (PAGE-only or native-state, as
  `mp/connector.py::LMCacheMPConnectorScheduler.bind_block_manager` picks) and carries
  the transfer channels above. The scheduler adapter is lmcache's own; its client's
  queue and socket get the relay and wrapped-socket treatment at
  `_make_scheduler_adapter`, its one construction site.
- Inside a `multi`, the composite's scheduler half is a Compass subclass of ATOM's
  through the same factory, whose `process_completions` lets `compass`'s scheduler half
  add its writes before the one offload sub-connector reads the output. ATOM's composite
  calls that method on one sub only, since a real P/D connector reports through its
  workers' `get_finished`; the two write disjoint fields.
- The stand-in server replies to every request with the real payload: a hit count from
  its index, a success flag, a chunk size.

**Accepted approximations**, each added back only if the parity sample shows it:

- A STORE waits on a CUDA event recorded at dispatch; the stand-in takes it as ready at
  the send, early by at most one forward's device time.
- Source-safe chunk events are device events the worker polls, not messages; every
  chunk is reported with the store's reply, so early block release comes no earlier
  than real.
- A native-state load's device restore after the copy is charged nothing.

**Refusals that remain.** ATOM's own (`mp/deployment.py::_validate_mp_config`: PP, DCP,
PCP, DP across hosts, `engine_driven`, more than one server) stand as they are. The
stand-in refuses a server flag or request type it does not model, by name, and the shell
refuses a server URL that `RequestClientFactory` hands to gRPC (`grpc://`,
`grpc+unix://`), a carrier with no wrapped socket, by its scheme. A `multi`
connector runs only when each sub-connector is simulated (`compass`, `lmcache_mp`, and
`lmcache_offload`, which `ATOM_KV_OFFLOAD=lmcache` selects, by `03` D13.1);
`mooncake_store` is D6.2's, on `dsv41/dev`.

**Acceptance**, per #1076's ruling:

- (a) A one-deployment run, and one at DP2 whose ranks share the server, on a workload
  that stores a prefix, evicts it from HBM and loads it back, and holds more than
  `OFFLOAD_ASYNC_LOOKUP_DEPTH` waiting requests on each rank with a lookup deferred past
  `OFFLOAD_LOOKUP_DEFER_S`, so both blocking triggers fire on every rank: each run
  reaches its finish with no refusal, a seed pair gives byte-identical step tables, every
  `(channel, seq)` on every channel is received once and none before its receiver's
  clock, every request gets its full output, and the runs carry at least one load hit,
  the DP2 run one across ranks. The DP2 run reports the CPU cost per step of the park's
  CA round.
- (b) Under the constant step stub and constant station laws, the same workload's
  sends, server job starts and ends, reply arrivals, the parked request's release and,
  at DP2, each member's park and release match a hand-derived timeline event by event.
  (a) and (b) run in the gate that can start a simulated run
  (`atom/compass/detect/scenario.py` checks the channels).
- (c) One scheduling-parity sample on node 18 MI308X (`xiaobizh_n18_next13`), in the
  style of `scripts/compass/parity_one_node.sh`: a real run against a real
  `lmcache server`, then its replay; per-step batches and each request's load and save
  decisions compared.

**Not chosen.**

- *A station on each engine LP* (#1087 option (b)): it cannot express one server shared
  by several engines, which the recipe's eight prefill ranks are.
- *The real server under Compass*: README principle 2.
- *Refusing a blocking lookup above DP width 1* (#1162 option (b)): it refuses the
  recipe, whose prefill runs at DP8.
- *A `KvGeometry` case per cache layout* (#3641): a second copy of the pool plan's
  arithmetic, which DeepSeek-V4's compressed and indexer planes would need first.
- *The run file states the image and the writer count* (#1427, #1281): nothing
  `compass advice` reads states the image before a start, and the writer count would have
  every run-file builder resolve ATOM's config to run `_tp_replication_factor`, a value
  `_launch_lmcache` re-derives to check.
- *LP `lmcache` takes the writer count `_launch_lmcache` computes* (#3674's plan): the
  authority and the engines would keep the per-writer table they build from the run file.

---

## D6.2. KV offload to a shared Mooncake Store: the master an LP of its own

Owner rulings on [#3762](https://github.com/jgong5/ATOM/issues/3762), 2026-11-19:
[option (b)](https://github.com/jgong5/ATOM/issues/3762#issuecomment-7002648960), and
[the renewal, the master's flags, no six-requester check, the branches and the calibration
hardware](https://github.com/jgong5/ATOM/issues/3762#issuecomment-7002761844). The text is
this branch's; the code lands on `dsv41/dev`, the only branch with the Store's asynchronous
lookup (`kv_transfer/offload/mooncake_store/async_lookup.py`), `offload/tier.py` and
`model_engine/dp_routing/`. Code below is read there unless it names this branch.

### Problem

ROCm/ATOM's [6P16D C1228 share-cache recipe](https://github.com/ROCm/ATOM/blob/lirzhang/recipe-6p16d-c1228-share-cache-20261117/recipes/DeepSeek-V4.1-6P16D-C1228-Share-Cache.md)
runs DeepSeek-V4.1-Flash as three prefill instances of two DP ranks
(`-tp 2 --enable-dp-attention`) and four decode instances behind atomesh `--dp-aware`.
Each prefill's `kv_transfer_config` is a `multi` of Mooncake's producer and the
`mooncake_store` offload connector, and all six prefill ranks share one Mooncake Store:
one master, and owners whose mounted bytes are 1690069630976. Each rank puts and gets one
object per 256-token chunk straight between HBM and the owners, and its scheduler asks the
master over tcp which objects exist (`mooncake_store/scheduler.py::_StoreLookup`). A chunk
any rank saved is a hit for every rank, and `--dp-load-balance share_cache` needs such a
tier (`engine_core_mgr.py::CoreManager._build_prefix_router` refuses it unless
`KVConnectorFactory.offload_tier(config).loads`). The master's index, leases and eviction
decide what every rank is told. `NonAllocatingRunner.allocate_kv_cache` refuses the
connector on both branches.

### Decision

**One LP, `mooncake_store`, plays the master; each rank's puts and gets are priced on its
own lanes in its engine; ATOM's scheduler half runs as real code.** The master's state
decides what every engine sharing it is told, D7's test for an LP, as LP `lmcache`'s does
(D6.1, #1087). Its requesters reach it through Mooncake's C++ client, which no wrapped
socket can carry, and its owners copy through the device (README principle 2), so a
stand-in plays it.

**Real, unchanged.**

- `mooncake_store/scheduler.py::MooncakeStoreOffloadScheduler` on
  `chunked_scheduler.py::ChunkedOffloadSchedulerBase`: the save frontier, load decisions,
  `min_load_tokens`, early block release and exact completions; `AsyncStoreLookup`'s
  bookkeeping and `_StoreLookup`'s hit arithmetic (the shortest present run over ranks,
  the taint key, a key no pool answered as `None`); the early tier loads
  (`Scheduler._early_load_tier_prefixes` through `lookup_ready`) and the chunk-floor
  lowering (`BlockManager.lower_hit_to_chunk`).
- `offload/tier.py::OffloadTierProfile` and the `share_cache` router.
  `KVConnectorFactory.offload_tier` reads the registry's `shared_tier`, `chunk_tokens`
  and `lowers_hbm_hit_to_chunk`, which the substitution leaves alone: it rewrites only an
  entry's modules and classes, as `kv/lmcache_offload.py::substitute` does.
- The Store's HBM reserve in the KV budget,
  `mooncake_store/worker.py::MooncakeStoreOffloadConnector.kv_budget_reserve_bytes`: the
  save and load pools, 2 MiB to align them and one staging bound per copy and load worker,
  2434 MiB a rank at the recipe's pools and workers. `ModelRunner.get_num_blocks` reads
  it from the registry's worker class (`KVConnectorFactory.kv_budget_reserve_bytes`) in
  the runner process, which substitutes only later, at `allocate_kv_cache` (`03` D13,
  D14).

**Simulated**, as `03` D13.1 substitutes `lmcache_offload`: the factory builds a Compass
shell around ATOM's scheduler half, and the worker is `compass`'s null connector. Inside
the `multi`, the composite's scheduler half is D6.1's (`kv/lmcache_mp.py::MultiShell`).
The shell builds the scheduler half under `runner/overrides.py::simulated_arch`, so the
Store's namespace (`mooncake_store/keys.py::kv_storage_formats`, aiter's `get_gfx`)
names the run's device, not the host's.

**The master.** LP `mooncake_store` holds objects keyed as ATOM keys them
(`{namespace}/w{rank}of{world}/{digest}`), each in its chunk's group
(`keys.py::chunk_group_id`), and the used bytes against the owners' mounted capacity.
An object's bytes come from the plan each prefill member publishes, as LP `lmcache`
sizes a chunk (D6.1, *Sizing*): the planned block's bytes times `chunk_tokens` over
`kv_cache_block_size`, which is what each worker puts
(`_block_gpu_connector.py::BlockGPUConnector.gpu_staging_chunk_bytes` over
`page_codec.py::pure_page_codec`'s `block_regions`). It follows the master at the Mooncake
commit ATOM's image pins (`docker/atom_release.dockerfile`,
[`206d634`](https://github.com/kvcache-ai/Mooncake/tree/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store),
which keeps v0.3.14's rules below):

- **Leases.** A group's members share one lease, a deadline that only grows. An
  existence query grants each present key's group `--default_kv_lease_ttl` from the
  query ([`MasterService::ReadExistence`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/src/master_service.cpp)),
  a published object's lease starts at its publication (`PutEnd`'s zero-length grant),
  and a put of a key the Store holds is a read of it (`PutStart`). A put of a key an
  earlier put holds in flight, from that save's start to its end (*Saves*), takes no
  bytes and grants no lease, and the object stays the earlier put's: `PutStart` answers
  it `OBJECT_ALREADY_EXISTS` and leases only a readable replica, which an unpublished
  object lacks, and Mooncake's client answers the key 0 with no transfer
  ([`client_service.cpp`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/src/client_service.cpp)),
  so ATOM's worker counts the chunk saved
  (`worker.py::MooncakeStoreOffloadConnector._do_save_req`). A later put that comes
  more than `put_start_discard_timeout_sec` after the key's `PutStart` (30 s,
  [`types.h`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/include/types.h);
  the entry refuses the flag) discards the earlier put instead, but `_do_save_req`
  makes one `client.put` per window, so that time runs from the key's window, not the
  save's start: a put 30 s into a save meets each key absent, published or inside its
  window's put, and neither save fails. The LP's save-long span is `12` T135's.
- **Eviction**, `MasterService::EvictionThreadFunc` every 10 ms
  (`master_service.h::kEvictionThreadSleepMs`): while used bytes over capacity exceed
  `--eviction_high_watermark_ratio`, a round evicts
  `ceil(filed x max(eviction_ratio, used_ratio - mark + eviction_ratio))` objects, `filed`
  the objects filed when it starts
  ([`Evictor::Aim::Met`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/src/eviction/evictor.cpp)).
  It walks groups as
  [`LeaseEvictionIndex`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/include/metadata/lease_eviction_index.h)
  files them: by the deadline a group's last write saw, in 100 ms buckets, in filing order
  within one, up to the bucket holding now; a group a read extended is filed again at its
  deadline when the walk reaches it. A group leaves whole
  ([`replica.h`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/include/replica.h),
  `group_ids`), and one whose lease has not run out is skipped (`Evictor::Pass::Judge`).
  ATOM puts data with one replica and no soft pin (`client.py::_new_replicate_config`),
  so the round's second pass, over soft-pinned objects, never runs.
- **Ticks** are daemon deadlines (`t_daemon`, #533): they change later hits but keep no
  run alive. While used bytes are above the mark, the next tick is the first 10 ms
  boundary of the LP clock at or after the earliest deadline among filed groups; a tick
  that would evict nothing is not run.
- **Service.** One station `--rpc_thread_num` wide, the master's handler threads
  ([`master.cpp`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/src/master.cpp):
  as many as `--rpc_thread_num` unless `--handler_worker_thread_num` sets them;
  `pd_server_atom.sh` starts the master with 32; an entry without it is refused, below):
  a lookup or renewal is busy on it for `lookup_s`'s per-key term. A put takes
  no station time; its master calls are inside `store_s`. The loop is LP `lmcache`'s,
  factored out of `kv/lmcache_server.py::LMCacheLP` (settling, release in (arrival,
  channel, seq) order, jobs on stations of stated widths, NER with `t` the next job end
  and `t_daemon` the next tick), a server class supplying decoding, pricing, routing and
  ticks; LP `lmcache` serves on it unchanged.

**Channels.** Mooncake's master is reached over coro_rpc from C++, so the frames are
Compass's, on a socket the shell opens per channel, as D6.1's transfer DEALERs are.
`P<i>` is the prefill instance as `compass/engines/atom/topology.py::prefill_decode_table` names it,
`N` its DP rank.

| Channel | Sender (K-class) | Receiver (mode, K-class) | Lookahead |
|---|---|---|---|
| `engine-P<i>->mooncake_store:lookup#dpN` | step loop, at a query's submit or a renewal (K4); an offer from the input thread is stamped by the owner (below) | LP loop (inline, K5) | `store_rpc_s` |
| `mooncake_store->engine-P<i>:lookup#dpN` | LP loop, at the job's end (K4) | step loop (inline, K5), at its next poll of the query or in the renewal's wait | `store_rpc_s` |
| `engine-P<i>->mooncake_store:transfer#dpN` | step loop, as the shell queues a save; every rank of DP rank `N` in rank order, one channel per DP rank as #3687 set for LP `lmcache` (K4) | LP loop (inline, K5) | `store_rpc_s` |

`store_rpc_s` is half of `lookup_s`'s fixed term, so a lookup's cycle, two hops and the
station's per-key time, is the fitted `lookup_s`; the entry refuses a fixed term that is
not positive. The lookup client is tcp to the master whatever
`mooncake_store.protocol` says (`mooncake_store/config.py`), and `lookup_s` times that
call (below). The recipe runs 17 LPs: traffic, router, seven frontends, seven engines and
`mooncake_store` (`15` D93).

**Lookups.** The shell replaces `AsyncStoreLookup`'s query and renew threads and each
pool's Store client. A query is sent when `AsyncStoreLookup.submit` or `submit_if` is
called; `AsyncStoreLookup.lookup` never blocks, so the step loop's next poll of the
query (`pump`, `is_pending`, `poll`, `answered`, `lookup`) takes a released reply, runs
`_StoreLookup.lookup` there over a stand-in client whose `exists` returns the reply's
answer per key, and sets the query's future. The LP answers `batch_is_exist` as the
master does: present or absent per key, the taint key absent, each present key's group
leased. It reproduces `async_lookup.py::_BackendSlot`, one call at a time per scheduler:
a channel's query `k` starts at `max(arrival_k, end_(k-1) + 2 x store_rpc_s)`, when the
real client would have sent it after the previous reply, plus the hop; a renewal goes
ahead of the channel's queued queries, behind the one in flight. Each reply carries its
start and its groups' lease deadline. The query thread's body,
`AsyncStoreLookup._query`, which stamps `asked_at` on a real run, does not run: the
shell writes the query's `asked_at`, which `query_started` returns, as the reply's start
less `store_rpc_s`, when the real client sent it, as it takes the reply.

**Renewal.** `MooncakeStoreOffloadScheduler._ensure_lookup_pin` renews a hit more than
1 s old (`_LOOKUP_REUSE_S`) right before the load is dispatched, waiting in
`AsyncStoreLookup.renew` on `future.result(timeout=RENEW_TIMEOUT_S)`, 1 s. That wait is
a request and reply on the lookup channel and an idle point,
`next_event(+inf, now + RENEW_TIMEOUT_S)`, its bound a daemon deadline, as D6.1's blocking
lookup is; a renewal while one is outstanding returns 0 without a send (`_renewing`), as
real. In a DP group the waiting member asks NER alone and every member parks before its
forward: D6.1's park, `run/__init__.py::engine` arming it for `mooncake_store` as for
`lmcache_mp`.

**Saves.** Each rank's save waits on that rank's save lanes, `OFFLOAD_COPY_WORKERS` wide,
priced `store_s` as `[fixed, per chunk]` seconds: `kv/lmcache_offload.py::OffloadShell`'s
lanes, shared (`03` D13.1). When the shell queues a rank's save it sends the put,
carrying the rank's keys, each chunk's group and the lane's priced start and end. The LP
takes the bytes at the start and publishes the objects at the end, each no earlier than
the put's arrival, as Mooncake counts used bytes from `PutStart` and makes an object visible at
`PutEnd`; a save puts its windows tail first, so the prefix from chunk 0 is usable only
when the last window lands (offload `README.md`, *Data path*). The put gets no reply. At
the end ATOM's `_do_save_req` runs over stand-ins for the slot pool, the GPU copy and the
client (`OffloadShell._run_due`), so its windows, source-safe groups and terminal are
ATOM's. #3505's rule for a copy's overlap with forwards applies to these lanes once
ruled.

**Loads.** On the rank's load lanes, `OFFLOAD_LOAD_WORKERS` wide, priced `load_s`. At the
end ATOM's `_do_load_req` runs over stand-ins, all or nothing
(`MooncakeStoreOffloadConnector._do_load_req` fails a load on any key short of a chunk),
its client answering each key as the request's last lookup or renewal reply did. A load
whose lane starts after that reply's lease deadline is refused by name: whether the
master still held the objects then is what the get would have asked it. As a load lands
the shell rings the KV progress doorbell, as the worker's load pool rings at a job's end,
for ROCm/ATOM #3772's offload load wait, which the engine runs on the LP clock
(*Interception sites*).

**Interception sites**, classed as D4 names them:

| Site | Class | Under Compass |
|---|---|---|
| `EngineCore._offer_tier_lookups` -> `offer_lookups` -> `AsyncStoreLookup.submit_if`, on the engine's input thread, on every arrival (no flag gates the Store's `offer_lookups`) | K4 from a handler | the shell offers the send (`StoreShell._send_lookup`); the owner makes it at the ADD's arrival once the input thread is back at its wait point, before releasing the next message (D3, I4); the engine's request channels are offering (`compass/engines/atom/topology.py::add_mooncake_store`), so inside a forward's TAR that arrival is granted first: [#3767](https://github.com/jgong5/ATOM/issues/3767)'s (b) (*Scenarios*) |
| `prefetch_lookups`, `detach_lookup`, `_fresh_tier_lookup` through `AsyncStoreLookup.lookup` | K4 | sent at the submit |
| a query's future: `pump`, `is_pending`, `poll`, `answered`, `lookup` | K5 | released replies taken at the poll |
| `AsyncStoreLookup.renew`'s `future.result(timeout=RENEW_TIMEOUT_S)` | K3 | idle point; the park in a DP group |
| `MooncakeStoreOffloadScheduler._fresh_tier_lookup` (`_looked_up_at`), `_ensure_lookup_pin`'s reuse window | K2 | `monotonic`, hooked (`clock_modules.py`) |
| `_may_emit_save`, `_retry_or_retire_failed_save` (the save pause, set only by a failed save) | K2 | `monotonic`, hooked (`clock_modules.py`) |
| `ChunkedOffloadSchedulerBase.activate_block_leases`, `reclaim_stale_leases` (a save source's age, which `_refresh_save_reclaim_clock` already stamps on the hooked `monotonic`), shared with `lmcache_mp` and `lmcache_offload` | K2 | `monotonic`, hooked (`clock_modules.py`); `lookup_would_defer` reads it since #3759 |
| `_StoreLookup`'s pool pauses and reconnects, `_build_save_request`'s `dispatched_at`, perf counters, stats and warnings, and everything in `worker.py`, `client.py`, `pool.py`, `taint.py` | K9 | the worker is replaced; no simulated call fails |
| `load_wait.py::OffloadLoadWait` (#3772), the engine step hook `load_wait_hook` builds where the tier loads early: its hold before `schedule()` for the loads it started, on a `threading.Event` to a bound of one forward's wall time, and its fresh answer after a doorbell ring | K3 (the hold), K5 (the answer) | `kv/load_wait.py::ClockedLoadWait`, ATOM's decisions on the engine LP's clock: the hold is an idle point to its bound, the next load's priced end (`StoreShell.next_load_end`) or an arrival, the doorbell rung as each load lands, the tick the forward's span on the clock. Under the Store owner model a load lands when LP fabric's quiet answer is read, so past its priced end, the answer still due, the hold looks again every `ANSWER_LOOK_S`, never past its bound: it ends at most one look after the answer, where ATOM's hold wakes on the doorbell at the load's end. At DP width above 1 beside the prefill delayer, whose all_reduce in `schedule()` holds the peers outside the clock while a holding member waits for them to park, no hook is built, as with `ATOM_OFFLOAD_LOAD_EVENT_WAIT=0`, and the run states `load-wait hold off: prefill delayer on, #4672`. The run summary states each engine's hold totals over the run (`load_wait`), which ATOM's wall-clock log windows reset. Refused by name: `ATOM_OFFLOAD_MIDFORWARD_LOAD` |
| `progress_doorbell.serve`, the engine's doorbell channel and its listener | K9 | not opened: a simulated engine's rings are its shell's, on the step loop |

**Calibration.** No new probe, command or store kind. One run-file entry,
`mooncake_store`, beside `lmcache_offload`'s, by `compass run --mooncake-store FILE`
(`13` D80): the laws and matched fields `fit_offload` writes, the master's flags and the
owners' mounted bytes. On the recipe's cards and NICs, one prefill and one decode
instance on a live master and owners:

1. `compass measure memory` on the prefill side with the Store on: the readings key
   carries `kv_offload: ["mooncake_store"]` (`run/memory.py::key_fields`), and the worker
   probes the Store at start (`_probe_store`).
2. `scripts/compass/deploy.sh OUT record`, then `compass fit steps` and `compass fit
   host`, at the recipe's flags with the Store on and no profiling: the P and D laws.
   Packs and unpacks run on the forward's stream (`worker.py::_pin_in_place_stream`), so
   the P law's records carry them.
3. Two more prefill records at `OFFLOAD_PROFILE=1 ATOM_LOG_LEVEL=DEBUG`.
   `step_linear_fit.py::fit_offload` fits `store_s` and `load_s` on their
   `[OFFLOAD-SAVE-PROF]` and `[OFFLOAD-LOAD-PROF]` lines with `status=ok`, read with the
   Store worker's start line (`rank=N world=W:`, `chunk_bytes=`), which its
   `OFFLOAD_WORKER` pattern misses today; and `lookup_s` on `_StoreLookup.lookup`'s
   `[OFFLOAD-LOOKUP] ... keys= ... elapsed_ms=` lines, logged only at DEBUG: the
   `[OFFLOAD-PERF]` `lookup_us` that fits `lmcache_offload`'s is
   `_fresh_tier_lookup`'s, which for the Store times taking an answered query, not the
   call. Its report keeps `pack_ms`, `put_ms`, `get_ms` and `unpack_ms`
   apart, for the overlap #3505 is measuring (#3606). The DEBUG lines stay out of item
   2's records, so the step law's host terms carry no logging.

**Validation.** One of item 3's records replayed simulated at its flags: the Store's hit
tokens over prompt tokens, loads, saves, and per-request save and load seconds land
within the two records' spread (`08` D45). Calibration hardware is open (the ruling,
`12` T136); GPU time is one memory reading and item 2's and item 3's records, not
estimated here.

**Refusals.** By Compass, by name:

- `mooncake_store` on a decode side, and prefill pipeline parallelism, which
  `check_engine_compatibility` does not refuse;
- `mooncake_store.pools` addressing more than one master
  (`MooncakeStoreOffloadConfig.store_masters()`), under any DP policy: LP
  `mooncake_store` plays one master, and ATOM refuses several only when
  `CoreManager._build_prefix_router` asks `KVConnectorFactory.offload_tier`
  (`share_cache`, `prefix_spread`); every other policy keeps per-NIC pools on distinct
  masters;
- a master flag other than those the entry models (`--default_kv_lease_ttl`,
  `--eviction_high_watermark_ratio`, `--eviction_ratio`, `--rpc_thread_num`) or accepts.
  It accepts as changing nothing a requester is told `--rpc_address`, `--rpc_port`,
  `--enable_http_metadata_server`, `--http_metadata_server_host`,
  `--http_metadata_server_port`, `--metrics_port` and `--client_ttl` (no simulated
  client dies). It accepts `--allocation_strategy` and `--memory_allocator` as not
  modelled (`12` T135): the LP holds one pool of the owners' summed bytes, used counted
  at the requested size as `OffsetBufferAllocator::allocate` records it, where the
  master places each object on one owner's segment, tried from a random start
  ([`RandomAllocationStrategy::Allocate`](https://github.com/kvcache-ai/Mooncake/blob/206d6340a8b578f44519ccef90bdbfe8483d0231/mooncake-store/include/allocation_strategy.h)),
  so a put can fail with `NO_AVAILABLE_HANDLE` below the summed capacity, and that
  failure starts an eviction round below the mark (`MasterService::AllocateReplicas`
  sets `need_mem_eviction_`, which `EvictionThreadFunc` reads). Soft pins, SSD or DFS
  offloading, NoF and tenants refuse with the rest;
- master flags that set no positive `--rpc_thread_num`: the master then runs as many
  handler threads as the smaller of 16 and its host's cores
  (`master.cpp::LoadConfigFromCmdline`), a width Compass cannot know;
- a deployment whose `mooncake_store.protocol`, `chunk_tokens`, pool sizes, copy and load
  workers, world or chunk bytes differ from the entry's: the laws are fitted there, the
  requester pools and windows not modelled apart;
- a put the capacity left cannot hold, which Mooncake fails at once
  (`AllocateReplicas`: `NO_AVAILABLE_HANDLE`) and ATOM answers with its failed-save path;
- a load whose lane starts after its lease (*Loads*).

ATOM refuses by itself DCP above 1, other layouts and a chunk off the block
(`mooncake_store/config.py::check_engine_compatibility`).

**Not modelled**: `12` T135 lists it.

### Scenarios

**A prefix one instance saved loads on another** (code task 5's exit). `r` is
`store_rpc_s`:

```text
engine-P0.dp1 (step loop)        LP mooncake_store               engine-P2.dp0 (step loop)
build_connector_meta: save of
chunks 0-3 on a save lane,
start s, end e
put{keys, groups, s, e} -------> transfer#dp1, at t+r
                                 at s: take 4 objects' bytes
                                 at e: publish; leases to e
                                                                 prefetch_lookups:
                                                                 AsyncStoreLookup.submit
                                 lookup#dp0, at u+r <----------- query{chunks 0-3}
                                 slot free; station: 4 keys
                                 all present; leases to v+ttl
                                 reply at v --------------------> next poll at v+r:
                                                                 _StoreLookup.lookup over the
                                                                 reply: hit 1024 tokens
                                                                 schedule: load on a load lane,
                                                                 start l < v+ttl, end m
                                                                 at m: _do_load_req, all keys
                                                                 present: finished_loading
```

**Two instances save one new prefix at once** (#3799). Both missed it, and their ranks
put the same keys:

```text
engine-P0.dp0 (step loop)        LP mooncake_store               engine-P1.dp0 (step loop)
save of chunks 0-3 on a save
lane, start s0, end e0
put{keys, groups, s0, e0} -----> at s0: take 4 objects' bytes
                                                                 save of chunks 0-3 on a save
                                                                 lane, start s1, end e1
                                 at s1 <------------------------ put{keys, groups, s1, e1}
                                 s0 < s1 < e0:
                                 in flight, no bytes, no lease
                                 at e0: publish P0's objects;
                                 leases to e0
                                                                 at e1: _do_save_req, every
                                                                 key 0: counted saved
```

**A stale hit renewed inside a DP group:**

```text
engine-P0: dp0, dp1 (one LP)                             LP mooncake_store
both pass _sync_dp_state and schedule
dp0's build_connector_meta dispatches a load whose lookup is 1.4 s old:
  _ensure_lookup_pin -> renew on lookup#dp0 -----------> ahead of dp0's queued queries,
  wait: next_event(+inf, now + 1 s), NER alone             behind its call in flight;
dp1 parks before its forward                               leases to t_c + ttl
                                                         reply at t_c
an ADD for dp1 on request#dp1, an offering channel,
arrives at a < t_c + r: the round of dp0's NER and
dp1's park is granted a
  dp0: no reply yet; asks the same NER again
  dp1 leaves its park at a, releasing the ADD; its
  input thread offers query{chunks}; dp1 makes it,
  stamped at a, ---------------------------------------> lookup#dp1, at a+r; dp1 takes
  and parks again, the query in its send log               the reply at a poll after
                                                           the release
grant reaches t_c + r: reply released <-----------------
dp0: renew returns; load queued on a load lane; parks
release: both leave at dp0's now; the forwards run
```

**An eviction round:**

```text
LP mooncake_store: mark 0.90, eviction_ratio 0.05, ttl 10 s

a publish takes used/capacity to 0.91
next tick: first 10 ms boundary >= earliest filed deadline   (daemon deadline)
tick at t1: target max(0.05, 0.91 - 0.90 + 0.05) = 0.06; goal ceil(0.06 x filed)
  walk buckets of 100 ms up to t1's:
    group A, deadline t1 - 30 s, lease out   -> evicted whole
    group B, a lookup leased it to t1 + 4 s  -> skipped
    ...                                       until the goal's objects are gone
used/capacity 0.85: no tick until a publish takes it over the mark
a later lookup of A's keys: absent; the hit ends before A's chunk
```

**Calibration and validation:**

```text
recipe's cards, one P and one D instance, a live master and owners (hardware open)
(1) compass measure memory, P side, Store on   -> memory_readings, kv_offload [mooncake_store]
(2) deploy.sh OUT record; compass fit steps;   -> P and D step laws, host laws
    compass fit host; Store on, no profiling
(3) two P records, OFFLOAD_PROFILE=1,          -> fit_offload: store_s, load_s, lookup_s,
    ATOM_LOG_LEVEL=DEBUG                          chunk_tokens, world, chunk_bytes
                                               -> entry: + master flags, owners' bytes
compass run --mooncake-store ENTRY ..., record 3a's workload and flags
    -> Store hit tokens / prompt tokens, loads, saves, per-request save and load
       seconds, each within records 3a and 3b's spread
```

**An arrival's lookup offered from the input thread** (#3767's (b)). `a` is the ADD's
arrival at `engine-P0`, inside a forward's TAR to `T`; `r` is `store_rpc_s`:

```text
engine-P0 input thread          engine-P0 step loop (clock owner)      LP mooncake_store
                                advance_to(T), a forward; the ADD on
                                request#dp0, an offering channel,
                                arrives at a < T: the CA grants a
                                (ARRIVAL), releasing the ADD;
                                waits for the input thread
input_queue.put_nowait(reqs)
_offer_tier_lookups -> offer_lookups
  -> submit_if: WAITING holds;
  the shell offers query{seq}
back at its wait point -------> makes the offer, stamped at a:
                                arrival a+r, before the next release
                                query{chunks 0-3} -------------------> lookup#dp0, at a+r
                                asks TAR(T) again, the send logged     slot free; station
                                                                       reply at v, start a+r
                                next poll at v+r or later: <---------
                                _StoreLookup.lookup over the reply;
                                asked_at = a
```

At an idle point the grant is `a` itself and no TAR is asked again. In a DP group only
dp0, the member the ADD is for, takes the grant at `a` and asks again; dp1 stays in the
round. A parked member given the ADD leaves its park at `a` and parks again (*A stale hit
renewed inside a DP group*).

**The C1228 run** (the named result):

```text
deploy.sh on dsv41/dev (#3769): three --prefill sides (-tp 2 --enable-dp-attention,
  multi: mooncake producer + mooncake_store) and four --decode sides
  (-tp 4 --enable-dp-attention), --mooncake-store ENTRY
frontend-P0 (compass_instance 0) starts LP mooncake_store; frontend-P1 and -P2 start none
pd_sim.sh: 17 LPs
  traffic -> router (--dp-aware cache_aware) -> frontend-P0..P2 -> engine-P0..P2 (dp0, dp1)
                                             -> frontend-D0..D3 -> engine-D0..D3 (dp0..dp3)
  engine-P<i> <-> mooncake_store: lookup#dp0, lookup#dp1 both ways; transfer#dp0, #dp1
every request names its DP rank (--dp-aware), so share_cache only accounts
-> TTFT p50 and p99, ITL p50, output throughput; the LP's lookups, hit chunks, loads of
   another instance's saves, evicted objects and renewals
```

### Simpler alternative

#3762's option (a): an index in each rank's engine process, as `lmcache_offload`'s tier
(`03` D13.1), about 520 code lines against this design's 830. No rank would load another's
saves, which `share_cache` and the recipe exist for; the owner ruled (b). Within (b), the
simplest is a master without eviction that refuses a run once its Store reaches the mark:
the ruled option holds the master's eviction, and whether the recipe's Store reaches 90%
at C1228 is what the run would tell, not something known before it.

### Low confidence

None.

### Dependencies

No spike. No sync issue: the code lands on `dsv41/dev`, which carries what the Store
needs. [The plan](https://github.com/jgong5/ATOM/issues/3762#issuecomment-7017567733) cuts
the code into #3800 to #3809. [#3767](https://github.com/jgong5/ATOM/issues/3767), landed
as (b) (D3's grant rule and I4), gates the shell, #3805, and the P and D step laws of
calibration item 2 (#3807) gate the validation and the C1228 run.
[#2665](https://github.com/jgong5/ATOM/issues/2665),
[#3417](https://github.com/jgong5/ATOM/issues/3417) and
[#3505](https://github.com/jgong5/ATOM/issues/3505) gate no code task: the C1228 run goes
through `deploy.sh`, which #3769 made run several instances, not through #2665's xPyD
pricing; `fit_offload` needs no command #3417 names (code task 4); and the lanes take
#3505's overlap rule only once it is ruled (*Saves*).
[#3759](https://github.com/jgong5/ATOM/issues/3759) closed with `share_cache` in a
simulated DP2 run over `lmcache_mp`, on `dsv41/dev`.

### Summary

The deliverable is LP `mooncake_store` and the `mooncake_store` shell on `dsv41/dev`, so
the recipe's prefill side runs simulated at any DP width and several instances sharing
one Store. Out of scope: the decode side, PP, several masters, failures, the taint
marker, contention at the owners, fragmentation. Code tasks, after this text lands:

1. **LP and master index** (`kv/lmcache_server.py`'s loop factored, a new
   `kv/mooncake_store_server.py`, `clock/channels.py`, `run/__init__.py`,
   `drive/runfile.py`), about 380 lines. Started from `run/__init__.py::frontend`, as
   `_launch_lmcache` is, by prefill instance 0's frontend alone (`compass_instance` 0,
   or the one prefill deployment); every other frontend checks its deployment against the
   entry and starts none. Its channels from `channel_table`. CPU tests: a lease keeps a
   group through a round; groups leave whole; the round's count at the mark; no tick
   below it, and none that would evict nothing; an unplaceable put refused; two queries
   on one channel serialize and a renewal passes a queued one; each refusal by name; the
   channel table for three instances at DP2.
2. **Shell** (a new `kv/mooncake_store.py`, lanes shared with `kv/lmcache_offload.py`,
   `runner/overrides.py`, the park's condition in `run/__init__.py`, and the K2 lines
   above in `mooncake_store/scheduler.py`, `async_lookup.py` and `chunked_scheduler.py`),
   about 330. Built from `NonAllocatingRunner.allocate_kv_cache` and
   `run/__init__.py::engine`, as `lmcache_offload`'s is.
3. **The input thread's offers**: #3767, landed as (b): the owner-stamped send and the
   TAR granted an offering arrival first (D3).
4. **`fit_offload` reads the Store's lines**, about 60, recorded lines its test; reached
   from `step_linear_fit.py::offload_main` until #3417 names its command.
5. **Scenario under the step stub** [GPU gate]: two prefill instances at DP2 and one
   decode on one LP `mooncake_store`, `share_cache` on, a small capacity: a prefix one
   instance saved loads on the other, `check_run` passes, a seed pair gives byte-identical
   step tables, an eviction round runs, and the simulated KV budget holds the real
   reserve.
6. **Calibration and validation** [GPU], then the C1228 run through `deploy.sh`.
7. **The allocator flags stated as not modelled**
   ([#3998](https://github.com/jgong5/ATOM/issues/3998)):
   `kv/mooncake_store_server.py`'s module docstring and `ACCEPTED`'s comment state
   `--allocation_strategy` and `--memory_allocator` as accepted, not modelled. About 5
   lines; a CPU test: a put of a key in flight, through the LP's frames, takes no bytes
   and grants no lease.

Acceptance: the C1228 run's TTFT p50 and p99, ITL p50 and output throughput; the Store's
lookups, hit chunks, loads across instances, evicted objects and renewals; the
validation's table.

### Not chosen

- *An index per rank* (#3762 option (a)): no rank loads another's saves.
- *The LP prices the copies* (option (c)): about 150 more lines, and the lanes leave the
  engine, where #3505 settles a copy's overlap with forwards.
- *A one-way renewal charging nothing*: leaves out a master round trip per stale load
  dispatch on every DP rank.
- *lmcache's index, parametrized*: its LRU order, read locks and sessions are not the
  master's leases and eviction order.
- *One FIFO server for the master, as LP `lmcache`'s request loop*: it serializes lookups
  the master serves on `--rpc_thread_num` threads.
- *A tick every 10 ms while above the mark*: the same evictions, and a hundred CA rounds
  per simulated second with nothing to evict.
- *A put reply and ATOM's failed-save path*: one more channel for a full Store, refused
  instead.
- *A get request to the LP at each load*: a round trip per load to cover only a lane
  queued past its lease.
- *One set of records for the step law and the offload laws*: the DEBUG lookup lines
  would sit in the step law's host terms, unmeasured.

---

## D7. Atomesh: no virtual clock, three flags and a constant

### Problem

Atomesh is Rust. Every timing primitive in it is `tokio::time` or `std::time::Instant`,
unreachable from a Python virtual clock. In standalone mode it runs a tokio runtime
**inside the Python process** via PyO3 (`src/python.rs::launch_mesh`, `startup_runtime`), so the engine and the
router share an OS process and run on two different clocks.

### Analysis

The ATOM relay is strictly sequential and blocking (D2). Atomesh therefore contributes
exactly two things to a request: a **routing decision**, and **two HTTP round trips of
overhead**. It never overlaps prefill and decode.

Every milestone's PD run is **1P1D**, the only layout ATOM's single-node PD launch supports
(`.github/scripts/atomesh/pd_server_atom.sh` refuses any other `SINGLE_NODE_PD` layout):
one prefill and one decode instance, two containers on one node in M1, one container per
node in M2 (`16` D95). The routing decision then has nothing to choose between, so no load
count, random draw or clock read reaches its result, and the router is **one segment of a
channel**, not an LP. Each of the three channels through it,
`traffic->frontend-P:http`, `frontend-P->frontend-D:relay` and
`frontend-D->traffic:stream`, has a real LP at both ends; D3's channel table names their
senders.

The router's per-request overhead is part of these channels' lookahead. The wall time
it really takes only lengthens a message's time in flight, which the `(channel, seq)`
counting covers (D3, D8). FIFO is not required: concurrent requests through the router's
tokio tasks can arrive out of order, and messages are released by `(channel, seq)`. A
response the router makes itself, such as the error for a missing blob
(`PDRouter::dispatch_atom_relay_internal`) or for a failed decode
(`PDRouter::handle_decode_error_response`), is no message on
`frontend-D->traffic:stream`, since no LP sends it: it is a fault, a stall the CA cannot
see (D3.2).

This holds only while the router sees one worker per role and its limiter is off. A
`--dp-aware` launch, which CI uses with DP attention (`pd_server_atom.sh`,
`start_router`), registers every DP rank as a separate worker, and the policy then
chooses among them; the router is then an LP (below, #449). `--max-concurrent-requests`
defaults to `-1` and the token bucket to unset (`cliargs.rs::CliArgs`), and CI sets
neither; with either on, a wall-time queue or refill decides admission.

So its only time-dependent behaviours are **failure detectors**, which by the D5 rule
get disabled — not virtualized.

### Design

1. **Run mesh-only mode, not standalone.** In standalone, the SSE drain at
   `atom_standalone.rs::AtomStandaloneRouter::run_sse_service_stream` is a `loop { ... if chunks.is_empty() { continue } }`
   paced only by a Python `queue.get(timeout=0.05)`. Under a fast virtual clock that
   degenerates into a GIL-hammering spin. A separate binary keeps the two clocks from
   touching.
2. **Disable the detectors** (D5 table). `--request-timeout-secs` is set large there too:
   its default 1800 s cut a simulated c=256 stream (#2450).
3. **Model the relay overhead as a stated per-request delay**, exactly as the prior
   work modelled admission (13.7 ms measured; worth ~4 points of TTFT; applied as a
   delay on the request, *not* as time the engine consumes — advancing a global clock
   per admission double-counts concurrent arrivals). The delay is the lookahead of the
   three channels above.
4. Atomesh's routing **decision** is business logic and is reused unchanged. Only its
   latency is modelled.
5. **Timestamps ride carriers the router already forwards**, so the router is not
   changed. Verified against `http_pd_router.rs` and `openai-protocol 1.0.0`, the crate
   it pins:

   | Channel | What the router does | Carrier |
   |---|---|---|
   | `traffic->frontend-P:http` | Parses the body into a typed request and re-serializes it. `CompletionRequest` keeps unknown fields (`#[serde(flatten)]` on `CompletionRequest.other`, `completion.rs`); `ChatCompletionRequest` (`chat.rs`) has no such field, so **an unknown top-level chat field is dropped**. Request headers are forwarded by allow-list, `tracestate` included (`header_utils.rs::should_forward_request_header`), to decode as well. | The `compass` entry of the W3C `tracestate` header, e.g. `tracestate: compass=a:12.345;s:17`, added before any existing entry, as W3C Trace Context adds a new entry, so real tracing is unaffected. The same for chat and completion. |
   | `frontend-P->frontend-D:relay` | Takes `kv_transfer_params` from prefill's JSON, lets the ATOM adapter insert fields, and writes it into the decode body (`http_pd_router.rs::PDRouter::dispatch_atom_relay_internal`). | A field inside `kv_transfer_params`, added by frontend-P after the connector has emitted its blob (D6). frontend-D also receives the original `tracestate`, so a request carrying `kv_transfer_params` takes its stamp from there (relay channel), any other from `tracestate` (traffic channel). |
   | `frontend-D->traffic:stream` | Streamed: passes the ATOM stream through byte for byte; `PDRouter::create_streaming_response` rewrites only with `return_logprob` and prefill logprobs, and the ATOM path has neither. Not streamed: returns decode's body unchanged with decode's response headers, less hop-by-hop ones (`header_utils.rs::preserve_response_headers`). | Streamed: an SSE comment line before each event, e.g. `: compass a=12.345 s=18`; SSE clients ignore lines starting with a colon. A refusal not streamed: a `compass` response header naming its channel, e.g. `compass: a=12.345;s=18;c=frontend-D->traffic:stream`. |

   A single deployment (M1's stage 1 and M2's first gate, no router) uses the same carriers.

   Over ATOM's gRPC Session (`--atom-grpc-session`, `23` D177 and D178) no header reaches P
   or D: the router is LP `router` at any instance count, a request's and a relay's stamps
   ride each leg's `kv_transfer_params`, D's outputs take seqs in their Session's order,
   and a cancel still goes over HTTP.

**Under `--dp-aware`, or with several instances per role, the router is an LP.** With several
instances per role, or `--dp-aware`, every policy this router ships
(`atom/mesh/src/policies/`) reads state that changes over time:
`power_of_two`, `cache_aware` and `prefix_hash` compare `load()`, which moves as
requests start and finish; `random` draws from an unseeded generator; `round_robin`
counts requests in the order they reach the router, which is wall-clock order under
concurrency; `dp_sticky` reads `Instant::now()`. A component whose time-varying state
decides its output is an LP, so the router would have to become one, instrumented in its
own process with the policy code untouched. It is (owner ruling on
#449, 2026-10-15; several instances per role, #1085).

- **Channels.** A run file with `router_in_s` declares LP `router`
  (`compass/engines/atom/topology.py::prefill_decode_table`): each path through the router is a hop in,
  with lookahead `router_in_s`, and a hop out with the rest of the path's. `pd_sim.sh`
  chooses the router's arguments as `start_router` does: a DP-attention cell is
  `--dp-aware` when it is agentic (as `cctraces_sim.sh` cells are) or maps ranks, and
  then `pd_sim.sh` writes `router_in_s` at the run's `ipc_s`. Any other DP-attention cell
  keeps a router without `--dp-aware`, and ATOM's own DP dispatch picks the rank.
- **Delivery.** `atom/mesh/src/compass_router.rs` binds the LP when
  `ATOM_COMPASS_CLOCK_ENDPOINT` is set. A request (ingress layer), a prefill response
  (`PDRouter::dispatch_atom_relay_internal`) and each decode stream event
  (`PDRouter::create_streaming_response`) wait until released, and are handled one at a
  time in (arrival, channel, seq) order. So does a frontend's refusal, as the message
  its `compass` response header names (`06`); it goes on to traffic on the router's
  channel of its kind, `router->traffic:answer` from a prefill frontend, restamped in
  the same header, and ends its request (`compass_router.rs::Lp::answered`). Each sends exactly one message on, stamped at
  its arrival plus the hop out's lookahead, which keeps every path's total, except a
  prefill response read after its request's cancel and a cancel whose request is
  nowhere (below), which send nothing; and, under a chunked transfer (below), a request
  or a cancel while its request is at both sides, which sends two, and a drained
  prefill reply, which sends none. A request is
  handled once its pair holds load, a prefill response once prefill's load is dropped,
  and a stream's last event once decode's load is dropped. The router prices no work and
  waits with NER only.
- **Policy inputs.** `determinism::enable` runs before the policies are built, with the
  run's seed (`ATOM_COMPASS_SEED`, the cell's `SEED`): the policies read the LP clock, a
  seeded RNG and a fixed hasher. Without the endpoint nothing changes. `power_of_two` is
  refused by name when it is built: its loads come from each worker's `/get_load`,
  polled on a wall-clock interval (`LoadMonitor`), which no channel carries (#1134).
- **Cancels** (#1966). aiperf's hang-up at the end of its duration takes the
  single-server cancel's path (#884), hop by hop. The traffic LP stamps it on
  `traffic->router:http` as a request whose body names the cancelled request's seq
  (`carriers.py::cancel_body`), on a channel of its own, `traffic->router:cancel`, under
  D3.7's key, where a decode frontend takes a relayed cancel after its intake. The router LP answers it 204 at its arrival and sends it
  on to where the request is then, naming the request's seq on that channel: on
  `router->frontend-P:http` before the request's relay is handled, on
  `router->frontend-D:relay` after, its stamp in the body's `kv_transfer_params`. A
  request that has ended, or was never placed, is nowhere, and its cancel sends nothing
  on. The cancel ends its request: the loads it still holds drop in the cancel's turn,
  as a client hang-up drops them in a router outside a run, so neither a prefill's 499
  to the cancel, which carries no stamp, nor a decode stream ended with no `[DONE]`
  drops one outside a handled turn (#1988). frontend-D's `HttpChannel` reads a cancel on `relay` as frontend-P's does on
  `http`: the request it names reads `http.disconnect` at the cancel's arrival.
  No hop hands on its client's socket closing. The router handles each request apart
  from its client connection, so a hang-up drops only the response forwarding: every
  message the clock releases for a cancelled request is still read, its stream events
  are sent on to traffic, and a prefill response read after the cancel is dropped,
  with no decode request. The clock owes that response no send: an LP's `N` is bounded
  by its own target and the messages still to reach it, never by a send it has yet to
  make (`authority.py`), as a frontend's 204 to a cancel already shows.
- **Stream bypass** ([#4228](https://github.com/jgong5/ATOM/issues/4228); off by default,
  `compass run --stream-bypass` turns it on, run-file key `stream_bypass`). The router
  does no work on a stream event but the last, yet holding each one puts the router's turn
  on every token's path. Under the key a decode stream's events but its last go straight
  to traffic, on `frontend-D<k>->traffic:stream` at the path's whole lookahead, each
  naming that channel in its stamp (`c=`), and the router passes them on as they are. The
  last, `[DONE]`, whose turn drops decode's load, takes the router's two hops as `final`
  (`compass/engines/atom/topology.py::prefill_decode_table`); the router reads the bypass off its lookaheads,
  which then name `router->traffic:final`. Each event arrives within a rounding of when it
  would through the router: `t + (stream_s + router_s)` and the two hops'
  `(t + router_in_s) + (stream_s + router_s - router_in_s)` round apart by an ulp or two,
  so a `[DONE]` can reach traffic a grant before or after the events written with it
  ([#4238's review](https://github.com/jgong5/ATOM/pull/4238#issuecomment-7191663937)
  counts them), and the traffic LP takes either order. A straight event is not stamped
  with the two hops' sum: for some `t` it rounds below `t` plus the channel's lookahead,
  which the authority refuses as backdated. The channel table differs, so the key is part
  of the configuration the step table names. A run file with the key and no `router_in_s`
  refuses.
- **Chunked transfer** ([#4383](https://github.com/jgong5/ATOM/issues/4383); run-file key
  `kv_chunked`, set from a prefill's `enable_chunked_transfer`). Atomesh sends a request to
  prefill and decode at once and drains prefill's reply
  (`PDRouter::dispatch_atom_chunked_internal`). Under LP `router` the turn that places the
  request sends both: on `router->frontend-P<k>:http` and on `router->frontend-D<j>:http`,
  each with its own stamp, and the decode request's `kv_transfer_params` names the prefill
  frontend as `compass_prefill`, since a chunked request reaches decode before prefill has
  named itself and carries no `remote_engine_id`; decode's KV connector writes to that
  frontend's engine (`connector.py::SimulatedKVConnectorScheduler._send`). Each prefill
  frontend has a hop into the router, `frontend-P<k>->router:relay`, on which the reply is
  held and drained: its turn drops prefill's load and sends nothing on
  (`compass/engines/atom/topology.py::prefill_decode_table`). A cancel goes to both while the request is at both,
  to decode alone once the reply is drained. Decode's stream is held from its response's
  start, so an event that reaches the router before prefill's reply is handled in its turn.
- **Unchanged.** A clock error ends the router process.
- **Periodic tasks.** Under the LP, `PeriodicTask` (cache_aware's tree eviction) starts
  no thread: the task's next deadline is the daemon deadline of each NER, and it runs
  before any message arriving at or after that deadline (#1093).
- **Several instances.** A run file's `prefill_instances` and `decode_instances`
  declare LPs `frontend-P<k>` and `engine-P<k>` (`-D<k>` for decode) per deployment
  (`compass/engines/atom/topology.py::prefill_decode_table`), each with its own hops and write-request
  channels; without `router_in_s` the table refuses them. Each server names its index as
  `compass_instance` in its `kv_transfer_config`; `pd_sim.sh` starts them and names each
  worker URL's frontend LP to the router (`ATOM_COMPASS_ROUTER_WORKERS`). A request goes
  on, stamped, to the prefill it was placed on, and a relay to its decode; decode finds
  the prefill deployment by the relayed `remote_engine_id`.

### An unused hook worth knowing about

`mocker/virtual_workers/mock_case.rs` declares
`SimulationFixture { ttft_ms, chunk_interval_ms }`, threads it through
`MockCase.simulation`, and ships it in all 8 fixtures — with **zero consumers**
anywhere in the crate. A purpose-built latency-injection point that nobody wired up. If
router-side latency injection is ever wanted, this is where it goes.

### Open issues

- `worker.rs::DEFAULT_WORKER_HTTP_TIMEOUT_SECS` is the one Atomesh timeout still compiled
  in; changing it means touching the Rust crate, with `ATOM_MESH_BUILD=1` and a Rust
  toolchain in the loop. D5 finds a simulated launch never reaches it, so this stays open
  only if that launch ever keeps the health check on.
  `worker_manager.rs::DEFAULT_WORKER_REQUEST_TIMEOUT_SECS` is only the default of
  `--worker-request-timeout-secs` (#478), which D5 sets large.
- Mesh-only mode has not been exercised by this project. Confirm it serves the ATOM
  relay path correctly against two ATOM servers before depending on it.

---

## D8. Arrivals

### Problem

A discrete-event clock may only advance when it knows no earlier event will still turn
up. An HTTP client posts concurrently, so requests reach the engine in a different order
from the one they were stated in.

Measured cost of getting this wrong (64 requests, Poisson 8/s, Qwen3-0.6B TP=1):

| | real | stated arrivals, no barrier | + barrier |
|---|---|---|---|
| TTFT mean | 42.23 ms | **213.50 ms** | 37.39 ms |
| TTFT max | 82.10 ms | **1653.09 ms** | 67.63 ms |
| wall clock | 9,417 ms | 495 ms | 847 ms |

### The prior mechanism and why it is replaced

take2 solved it with an **arrival barrier**: the engine runs nothing until
`len(waiting) >= compass_workload_size`. It works, and it has four costs:

1. It needs a **count**, so it cannot serve open-ended arrival.
2. It is bounded by `ARRIVAL_BARRIER_TIMEOUT_S = 120.0` on the **real** clock, and on
   timeout the run's latencies are invalid. In one case the client still reported
   "0 failed" and a day's conclusions came off it.
3. It forces a client design of one connection per request, hard-bounded at
   `MAX_IN_FLIGHT = 1024` — a 64-thread pool against a 300-request stated workload
   deadlocks, because the server produces no response until all 300 have arrived.
4. It spins: the real run's first step is scheduling tick 1; the simulated run's is
   tick **89,336**. Virtual time is frozen so it costs no fidelity, but it is real CPU
   and it scales with the workload.

### Design

With a CA, the traffic source is simply **an LP that publishes one thing: "no arrival
before time T."** No LP it feeds can be granted past `T` plus its lookahead distance
from traffic (D3), so none can miss an arrival.

This is the same mechanism every other LP uses. Consequences:

- `_arrival_barrier_unmet`, `compass_workload_size`, the 120 s timeout, and the 89,336
  spinning ticks are all removed.
- **Open-ended serving works**, because the CA needs the next arrival time, never the
  total count.
- The one-connection-per-request constraint relaxes, because the server no longer
  withholds every response until the whole workload has landed.

### The delivery-lag wrinkle

A POST travels uvicorn -> `LLMEngine.preprocess` -> ZMQ -> EngineCore input thread ->
`scheduler.waiting`. The traffic LP must not publish a bound past an arrival that has not
landed in `waiting`.

This is not special to arrivals: it is the general **transient message**, sent but not
yet received, and the send/receive counting of D3 already covers it (PDES term:
Fujimoto/Mattern message counting under an HLA time-advance grant). The traffic LP
registers each POST as a `(channel, seq)` with its arrival time, reported with its next
advance request; a grant past that time carries the `(channel, seq)` set it releases,
and the receiver does not return from the grant until each has arrived. The frontend's
send to the engine is counted the same way, and a frame is held at the receive wrapper
until its grant, so ATOM never sees a request before its arrival time. There is no
enqueue acknowledgement, and **closed and open-ended workloads are handled alike**.

The arrival time rides the `compass` entry of the `tracestate` request header (D7). take2
put it in a body field, `CompletionRequest.compass_arrival`, which the router drops from a
chat request because the typed chat request keeps no unknown top-level field.

### What the corpus cannot supply

The requirement mentions "faithful agentic behaviour: branching, joins, delays,
completion-driven recycling, cancellation". Verified against the corpus:

- **Joins are not represented.** No field says a parent resumed because a child finished.
- **Cancellation is not represented.** `status` is `"completed"` on all 1,697 subagent
  wrappers; `tool_use_count` is `null` on all 1,697; `subagent_type` is `"Subagent"` on
  all 1,697. There is no other value in either corpus.
- **Branching is represented** — 1,697 wrappers across 175 of 393 sessions, up to 10
  concurrent branches, max 153 branches in one session.
- **Delays are present but undefined on the dataset card** (`think_time`, p50 1.17 s,
  p90 10.45 s).
- Arrivals are therefore **open-loop** by necessity, and the prior tooling deliberately
  keeps them so.

**This must be stated in the acceptance scope rather than claimed.** It belongs to the
workload design topic, but it is recorded here because it is what licenses the
stated-arrival model.

### Open issues

- Whether the workload schedule is owned by the client (stated arrivals, take2's
  model) or handed to the engine as an input file. The prior notes concluded the general
  serving case "needs the schedule handed over up front, with HTTP demoted to fetching
  results". The CA makes the client-owned version viable, so this is now a preference
  rather than a forced move — but it should be decided, not drifted into.
- A client stopwatch cannot time a simulated engine. Measurement egress must come from
  the engine's own readings. take2 used `GET /compass/requests` returning
  `{request_id, seq_id, arrive_time, first_token_time, finish_time, ttft, latency}` plus
  a top-level `clock: "virtual"|"wall"`. Something equivalent is required.

---

## D9. The ATOM diff, and how completeness is enforced

### Expected change set

Every item is additive at an existing site; no process and no thread is removed (D1).

1. **`atom/utils/clock.py`** — an injectable clock. take2 designed this in 148 lines:
   a `Clock` protocol, `WallClock`, `VirtualClock`, `get/set/reset_clock`. One detail
   worth preserving: `WallClock.epoch` returns `None`, deliberately not `0.0`, because a
   caller offsetting from the Unix epoch would get a 1970 timestamp and a duration in the
   billions; `epoch is None` then becomes the engine-wide discriminator for "real clock,
   none of this applies". Add an `AuthorityClock` that talks to the CA, and with it the
   LP runtime and the CA's side of D3: the send log, the expected counts, the strict
   grant, and walking pending arrivals in order. **~550**
2. **Clock-read substitution** at the K2 and K7 sites of D4 and D5, including the
   `_last_refresh` stamp in `AtomMetricsExporter.update`
   (`atom/metrics/exporter.py`, `11` D72), and the Store's scheduler half's (D6.2).
   take2 did four in `scheduler.py`.
   **~30**
3. **TAR and NER hooks.** `EngineCore._process_engine_step_inner` calls
   `advance_to(now + predicted)` after the forward; take2's `_advance_clock_for` is
   this hook. The predicted duration rides back on a new field of
   `ScheduledBatchOutput`, which is `None` on a real run so the advance is a no-op and a
   real run is untouched. The same at the other forward sites and the idle rank's
   dummy batch (K1).
4. **`Scheduler._advance_to_next_arrival`**, which does not exist, is not added: the step
   loops' spin and the offline `get_output` become `next_event` calls (K3), and the CA
   performs the jump. Items 3 and 4 together: **~100**
5. **Socket wrappers** at the channel creation points, one line each. The message
   header is (channel, arrival time, sequence number); on a ROUTER socket it goes after
   the identity frame (K4, K5). **~150**
6. **The relay queue**, one line replacing `output_queue` in `EngineCore.__init__` (K4).
   **~80**
7. **Poller wrappers** where the receiving threads create their pollers,
   `EngineCore.process_input_sockets` and `CoreManager._create_output_thread` (K5).
   **~40**
8. **Frontend virtual time**: the stdlib event loop class and its selector hook (D5.1);
   the tokenizer thread pool as a resource station and detokenization as one per output
   thread; wrappers on `tokenizer.encode` / `decode`; an HTTP middleware that counts and
   releases requests (`06` D33). **~350**
9. **Configuration** for the K8 bounds of D5 — atomesh's two disable flags and
   `--worker-request-timeout-secs` set large, no Rust change — and uvloop off (D5.1).
   **~20**
10. **The process-group assertion** (D4): a collective group never spans two LPs.
    **~30**
11. **`SimulatedKVConnector`** registered through the existing factory (D6). **~80**
12. **Control-command refusal** in the simulated runner's worker methods that the refused
    commands reach (D5). **~40**
13. **The metrics observer and the end of a run**: a periodic `/metrics` scrape in the
    traffic LP, the engine's push gate on a virtual timer (D5, `11` D72), and the traffic
    LP's end-of-run check (D3, #534). **~60**
14. **A simulated `ModelRunner`** injected via `--runner-qualname` (no ATOM change needed
    for the injection itself).

### Size estimate

Items 1-13 come to ~1,530 lines, and the tests below to ~450: **~1,980 lines**, against
the ~1,200 this section estimated while the change set was status annotation at the
category-B sites. take2's whole clock integration was **+148 new lines and ~771 modified
across 11 files, with 13 deletions** — almost pure addition, no import-time
monkeypatching of any ATOM class.

The tests, all CPU-only:

- **In-transit messages**: two fake LPs with 5 ms of added transport delay; the drain at
  10.2 sees a message sent at 9.6, and two runs choose the same batches.
- **TSO delivery**: a handler thread reads its message's arrival time as the clock, and
  `schedule()` never sees a message from its future.
- **Relay queue contract**: three puts are all sent, received in order, each stamped with
  the LP time of its `put`; an output thread made to skip one raises `UnsentRelayItem` on
  the next `get()`; a `put` from another thread raises.
- **Inventory completeness**: `test_sync_inventory.py` extended so every row carries a
  mechanism consistent with its peer and bound fields.
- **Determinism** (D3.4): two runs of one configuration, byte-diffed step tables.
- **PD release**: two fake engine LPs and the simulated connector, with decode admission
  delayed: prefill frees its KV blocks at the write's completion and decode is ready a
  notify latency later (D6); prefill finishing after the write request arrives raises.
- **I2 guard**: an AST test that no `advance_to` / `next_event` call sits lexically inside
  a `with ...lock` block, so a clock owner never parks in the CA holding a lock another
  thread in its LP needs.

### The enforcement mechanism

Clock-site completeness **cannot be verified by reading.** take2 solved the narrow
version with an AST-walking test (`tests/compass/test_serving_timings.py`) asserting that
no assignment to `first_token_time` / `finish_time` / `arrive_time` in `scheduler.py`
calls `time.*`.

Generalize it: a test that walks the serving path and **fails on any un-allowlisted
`time.time` / `time.monotonic` / `time.perf_counter`**, where the allowlist is exactly
what D5 leaves on real time. That test is what makes this design safe rather than
merely careful, and it should exist before the substitution work starts, not after.

A second test should assert the CA's safety invariant fires: construct a backdated
cross-LP event and assert the run aborts.

---

## Cross-cutting open issues

Ordered by how much they could cost.

1. **Silent failure is the dominant risk mode.** Every failure in D3-D5 produces a
   plausible latency table rather than an exception. The mitigations — always-on
   assertions, the D3 stall rules (recovery, or one `DIAG_S` diagnostic, never an
   abort), the AST test — are the design, not decoration. This
   project's history contains at least four instances of a plausible artifact from a
   broken run being read as a result for a day or more.
2. **Simulation speed is unmeasured under this architecture.** The prior design was
   0.30x under saturation. Multi-process with per-advance RPCs is not obviously faster.
   Measure a saturated cell early, before the architecture is load-bearing.
3. **Per-step replay CPU cost.** Previously measured device-free against a 32.7 ms
   modelled step: 41.7 ms uncached, 2.3 ms with a shape-keyed cache (**unsound** — a
   second valid allocation for the same shape moves 64 of 2439 operator signatures), and
   4.3 ms with the allocation carried in the key. Cold costs are separate: ~9.5-11 s for
   a factory build, 0.27 s for the first graph of a new shape. Beware a cold-loop
   artefact: an average over a loop whose first iteration is a cache miss reads 3-7x
   higher than steady state.
4. **Schedule agreement must be reported separately from latency.** See D0. The prior
   best result reproduced five prefill streaks with identical chunk counts, every break
   within half a second across a 267-second run — and that agreement was established two
   changes *before* the latency numbers were right. It is the more diagnostic metric.
5. **Scheduling fidelity is unobservable on a saturated workload.** Every loaded prior
   experiment ran at essentially 100% utilisation, where the queue term swamps
   everything. A scheduler comparison needs a workload with slack, or controlled step
   durations that remove the cost error by construction.
6. **Multi-node DP is implemented but not hardware-validated** — `docs/distributed_guide.md`
   §9 carries an explicit banner, and the MoRI `InterNodeV1` path and RDMA behaviour are
   unverified. If paired real-vs-simulated evidence is needed there, the real side may
   not exist yet.
7. **CA placement and grant latency** are unresolved (D3).
8. **PP will make the CA the bottleneck** when it arrives after v1 (D3).

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D0 | Fresh design; prior branches referenced at the design level only, not as a code-port plan | 2026-09-17 |
| D1 | Keep ATOM's multi-process / multi-thread topology; additive changes only | 2026-09-17 |
| D2 | "Two nodes" means true PD disaggregation, realised as two containers on one physical node | 2026-09-17 |
| D3 | Central Clock Authority acting as the HLA RTI (`advance_to` = TAR, idle point = NER, grant = TAG); an LP is a process group with one clock owner per process, and zero-lookahead couplings collapse into one LP; the CA grants a DP group's LP a round only after every rank has asked it or, under local grants below a ceiling, owes it; a grant is strictly below the lookahead-distance LBTS and waits for the messages already in transit (Fujimoto counters); a TAR holding an arrival on an offering channel is granted that arrival first, so the clock owner makes the send a handler offered at its message's arrival; a run finishes when no essential work is left; on a server open to clients that test ends a client run, as HLA's join, resign and synchronization point frame it, and the finish comes after the client runs the run file declares; under wide local grants a ceiling's cycle counts only the LPs that can react, and a TAR's grant sends its messages below the ceiling ahead; every LBTS and cycle term leaves off a path slack, 2^-26 s, as a forwarded message's arrival rounds below its sender's start plus the path's sum, and a run file bounds simulated time at 2^24 s | 2026-09-18; revised 2026-09-28, 2026-10-02, 2026-10-14 (#966), 2026-11-08 (#2820), 2026-11-09 (#2993), 2026-11-20 (#3767), 2026-11-25 (#3968) and 2026-12-07 (#4508) |
| D3.1 | Single CA with a hierarchy-ready interface; LP count scales with replicas and PP stages, not with GPUs | 2026-09-18 |
| D3.2 | Always-on causality detectors: a straggler check against the receiver's last drain (fails the run); a stall the CA cannot see prints one diagnostic after 30 wall seconds and keeps waiting, never aborting; clock-source CI lint | 2026-09-19; revised 2026-09-28 |
| D3.3 | CA deploys two ways from one implementation: co-hosted in the API-server process by default, standalone server via `--compass-clock-endpoint` for multi-container runs (1P+1D in M1 and M2) | 2026-09-19 |
| D3.4 | Wall-clock interleaving may vary between runs; the `(LP, virtual time, event)` sequence may not. Thread scheduling inside an LP is irrelevant only under in-transit counting and TSO delivery; ties break by **(time, LP id, channel, sequence number), never arrival order**; the cost backend is a pure function of its batch view; **no `set` iteration on the simulated path** - string ids are hashed under `PYTHONHASHSEED` randomisation, so a set of request ids iterates differently in every process. Test is a byte-diff of two step tables, CPU-only, in CI. | 2026-09-20; revised 2026-09-28 |
| D3.5 | The CA owns three outputs: an opt-in timeline log, a stall diagnostic (a stall the CA can see is resolved by deadlock detection and recovery; one it cannot see gets a diagnostic, never an abort), and a run summary written always, an early end included, carrying grants, speed ratio, lazy-trace cost, detector state, the refusals with their reasons, the predicted seconds by method, and `coverage_report` (`08` D50.1). Each quantity is counted in one place, which the summary, the step table and the timeline read; the simulated system's latency and throughput (TTFT, ITL, request counts) stay in the benchmark's output and ATOM's metrics, not the summary. | 2026-09-20; revised 2026-09-28, 2026-10-11 and 2026-10-14 (#952) |
| D3.6 | On #3968's flag, an LP may declare which outbound channel kinds a message on each inbound kind can provoke; LBTS and the local-grant cycle follow the declarations, and the router declares its own kind, and a cancel's relay; an LP with members takes no ceiling past its rounds, and no round passes without LBTS | 2026-11-25 (#4135) |
| D3.7 | Under the key `decode_lead`, an LP may declare a least delay per inbound and outbound kind, and promise per channel out no send before a time, with `traffic->router:cancel` and `finish#dpN` added where a declaration needs one; one term per declaring or promising LP generalises the router's, a running LP's at its clock on the channels what woke it can provoke, the second departure from `now[j]`, and at the promise on a promised one; a prefill engine promises past its pull, or from its idle clock, by its cost backend's least output step; a decode frontend takes a relayed cancel after its intake, a stated fidelity exception; the declarations come from the run's laws | 2026-11-27 (#4161); revised 2026-11-28 twice (the second departure; no message classes, step and idle promises, the cancel's intake) and 2026-12-01 (#4338: the start's floor, the roofline's bound); revised 2026-12-12 (#4748: `store_paired`, the Store's calls in pairs) |
| D3.8 | Under the keys `serve_lead`, `pipeline_lead` and `relay_floor`, each off by default and per run, a serving prefill stage stands at a bound on its write-done notices, its promise over the writes open since their release, each request released since and its clock plus the serving model's least notice, never below its clock, at which a chain stops; each pipeline stage declares its least send past a forward's start and past its meta, from the run file's host entry; the pipeline head's `finish` and frontend-P's `relay` take floors per channel group, triggered by a report and a finish; every bound is refused by name where its send is stamped, at its departure; `decode_lead` runs without LP `router` | 2026-12-27 (#6216); revised 2026-12-28 twice (#6222's reviews: the departure, the run file, the Ruling on #6212) |
| D4 | Every synchronization site maps to one of the PDES mechanisms K1-K9, none undecided; the boundary is the LP, not the process; a DP member's step is one TAR at its own release from the group's device end, the `max` over ranks by an `all_reduce(MAX)` (with no host time, an output rank's at the `max` of the step seconds), exchanged inside the forward by K6 waits with no cost, and the lockstep `all_reduce` is K1 for its own cost; handler threads stay and TSO delivery runs them at their message's timestamp. A forward's K1 charge is one recurrence per runner over the backend's device busy time and host segments (`E`, `W_pre`, `W_launch`, `W_post`, and under MTP `W_inputs` after R1), with wait rules R1, R4 and R6 to R8; after the return the engine LP advances the host's `out_s` (`E_out`) to its input pull, a DP member's pull joining the group rounds; `host.skip` makes a what-if; ATOM's bugs, its sync stalls included, are fixed in ATOM and listed under the `atom-issue` label | 2026-09-18; revised 2026-09-28, 2026-10-01, 2026-10-11 (#815), 2026-10-16 (#829, #1267), 2026-10-18 (#1345), 2026-10-19 (#1409) and 2026-10-21 (#1859) |
| D5 | Every timer and clock read the CA can reach runs on the LP clock, except the out-of-band control-command reply deadline; only what it cannot reach is configured or left real; metric cadence is virtual time (revising `11` D72); the profiler and RL control commands are refused by the simulated runner with a reply, counted, and make the run a coverage report; a synchronous command from the frontend's clock owner is refused by the frontend | 2026-09-18; revised 2026-09-28, 2026-10-09, 2026-10-14, 2026-10-15 |
| D5.1 | The simulated run uses stdlib asyncio, not uvloop: only a Python event loop can host virtual time; on a gRPC run ATOM's gRPC servicer joins that loop, its wire keeping its own thread (`23` D176) | 2026-09-28; revised 2026-12-23 |
| D6 | KV transfer is simulated through a connector registered in the existing factory, reproducing Mooncake (what ATOM's PD CI deploys) through scheduler-side hooks only; a rank pair's writes queue on its link, or, where the link states the NIC's rate, the writes into one decode rank share its NIC, decode timing every write into it and prefill its own | 2026-09-18; revised 2026-09-28; link sharing 2026-10-16 (#1157); first-write setup 2026-10-16 (#1172); per-pair links kept under RDMA 2026-11-09 (#1179); fan-in on a decode rank's NIC 2026-11-30 (#4307) |
| D6.1 | The lmcache MP server is LP `lmcache`, a Compass stand-in on the real ZMQ channels with a content index and two stations; a store or load completes as a stamped reply that the step loop takes in timestamp order; a blocking lookup is a request and reply whose wait is an idle point; inside a DP group each member parks before its forward, amending member join rules 1, 2 and 5, and the last park releases every member at the group's time; it sizes a chunk and the state image from its deployment's published plan before its first job, and its transfer channels are one per DP rank | 2026-10-16 (#1087, #1162); revised 2026-11-17 (#3687) |
| D6.2 | A shared Mooncake Store's master is LP `mooncake_store`, a Compass stand-in holding objects, leases and Mooncake's eviction, its loop LP `lmcache`'s factored; each rank's lookups and renewals are requests and replies on its lookup channel, a renewal's wait an idle point with D6.1's park in a DP group; each rank's saves and loads are priced on its own lanes (`03` D13.1), a put sent as the save is queued carrying its priced start and end; ATOM's scheduler half runs as real code; the code is `dsv41/dev`'s | 2026-11-19 (#3762); revised 2026-11-24 (#3799) |
| D7 | Atomesh gets no virtual clock: mesh-only mode; in 1P1D the router is one segment of a channel, not an LP, and its relay latency is that channel's lookahead; its bounds are configured (health check and circuit breaker off, `--worker-request-timeout-secs` set large); timestamps ride carriers it already relays; under `--dp-aware`, or with several instances per role, the router is LP `router`, handling requests, prefill responses and stream events in timestamp order (#449, #1085), and under a stream bypass of a stream's events only its last (#4228); under a chunked transfer a request goes to prefill and decode in one turn and prefill's reply is drained (#4383); over ATOM's gRPC Session the router is always LP `router` and its stamps ride each leg's `kv_transfer_params` (`23` D177, D178) | 2026-09-18; revised 2026-09-30, 2026-10-15, 2026-10-16, 2026-11-26, 2026-12-02, 2026-12-23 |
| D8 | Arrivals are messages in transit, covered by the send and receive counts for closed and open workloads alike; the arrival timestamp rides the `tracestate` header | 2026-09-18; revised 2026-09-28 |
| D9 | The ATOM diff is enumerated (~1,980 lines with tests) and completeness enforced by test rather than by review; ATOM's own suite is the gate (`08` D43.1) | 2026-09-18; revised 2026-09-28 |

---

## Appendix: verified reference points

Facts this design leans on, with their source, so a later reader can re-check rather than
re-derive.

**The seam**
- `Config.runner_qualname` — `atom/config.py`; consumed `engine_core.py::EngineCore.__init__`,
  `async_proc.py::AsyncIOProc.__init__`
- `model_runner.py::ModelRunner.forward`, whose signature is
  `forward(batch: ScheduledBatch) -> ScheduledBatchOutput`
- the RPC boundary — `engine_core.py::EngineCore._process_engine_step_inner`
- `ScheduledBatch` fields — `scheduler.py::ScheduledBatch.__init__`; notably `detailed_sqsq` /
  `detailed_sqsk` / `detailed_sk`, which are sum(N_Q^2), sum(N_Q * N_KV),
  sum(N_KV) per batch, computed by `Scheduler.compute_detailed_aggregates` and
  currently gated on `profile_active and ATOM_ENABLE_DETAILED_ANNOTATION`
- `ScheduledBatchOutput` — `scheduler.py`; `ScheduledBatch.produces_output()`

**Existing simulation-shaped hooks in ATOM**
- `--load_dummy {empty,zero,xavier}` — `config.py::Config.load_dummy`, `arg_utils.py::EngineArgs.add_cli_args`,
  `loader.py::initialize_dummy_weights`, `load_model`, `loading_core.py::load_weights_into_model`
- meta-device model construction —
  `model_runner.py::RapidServeModelRunner._init_weight_params_on_meta`
- a working non-allocating runner template — `model_runner.py::RapidServeModelRunner`,
  which overrides `_build_and_load_model`, `_maybe_warmup`, `_kv_budget_extra_reserve`,
  `get_num_blocks`, `allocate_kv_cache` and `forward`
- `model_runner.py::ModelRunner.dummy_execution` shows how to hand-build
  a `ScheduledBatch`
- `ScheduledBatch.is_dummy_run` — `scheduler.py::ScheduledBatch.__init__`
- simulated TP (`--fake-eplb`) — `atom/distributed/simulated_tp.py`; explicit precedent
  for a shape-accurate, value-meaningless run
- synthetic speculative acceptance — `config.py::SpeculativeConfig._resolve_synthetic_acceptance`,
  `atom/model_ops/rejection_sampler.py::RejectionSampler`, `rejection_sample`; the closest existing behaviour simulator
- profiler label taxonomy — `atom/model_engine/run_labels.py`; consumed by
  `tools/parse_trace.py`

**Memory sizing (needed because it decides which configurations exist)**
- `model_runner.py::ModelRunner.get_num_blocks`, with its four `torch.cuda`
  reads in `model_runner.py::ModelRunner._read_device_memory`. Five device readings plus
  arithmetic: `mem_get_info`, `allocated_bytes.all.peak`,
  `(total - free) - memory_reserved()`, `_estimate_cudagraph_overhead()`, a 2% safety
  margin, then `min(budget - ..., free)` and `plan_pools`. Consumed
  `engine_core.py::EngineCore.__init__`.
- `BlockManager.__init__` asserts `num_blocks > 0` (`block_manager.py`), so a simulated
  runner must return a plausible count.
- The prior work's rule: **substitute the readings, never the arithmetic.**

**Prefix caching** (default on, `config.py::Config.enable_prefix_caching`)
- hash: `BlockManager.compute_hash` — `block_manager.py`, xxhash xxh64 chained
  with the parent hash
- hit scan: `BlockManager.can_allocate` — `block_manager.py`
- publish, deferred until after the forward computed the KV: `BlockManager.hash_blocks` —
  `block_manager.py`, called from `scheduler.py::Scheduler.postprocess`

**Timing call sites in the serving path**
- request latency uses **`time.time()`** (wall) because `arrive_time` is stamped in the
  API process and `first_token_time` in the EngineCore process: `llm_engine.py::InputOutputProcessor.preprocess_fanout`,
  `scheduler.py::Scheduler.postprocess`, `scheduler.py::DecodeScheduler.on_prefill_done`, `llm_engine.py::InputOutputProcessor.postprocess`; TTFT/TPOT computed in
  `llm_engine.py::InputOutputProcessor.postprocess`
- loop pacing uses `time.monotonic()`; benchmark clients use `time.perf_counter()`
- **the main `EngineCore._process_engine_step_inner` does not time the forward.** Only the
  RapidServe prefill/decode cores do (`engine_core.py::PrefillEngineCore._process_engine_step`, `DecodeEngineCore._process_engine_step`).

**Test harness that a compatible seam inherits**
- `tests/conftest.py::MockConfig` — a GPU-free, download-free stand-in giving
  `BlockManager` / `Scheduler` exactly the fields they read
- `tests/aiter_stub.py::stubbed_aiter` — so `async_proc` imports on a CPU runner
- directly relevant existing tests: `test_scheduler.py`, `test_block_manager.py`,
  `test_block_pool.py`, `test_prefill_scheduler.py`, `test_scheduled_batch_marshal.py`,
  `test_forward_mode.py`, `test_prefill_delayer.py`, `test_dp_load_balance.py`,
  `test_simulated_tp.py`, `test_kv_drain_liveness.py`
