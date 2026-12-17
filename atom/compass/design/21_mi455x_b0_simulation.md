# ATOM Compass — Design Topic 21: Simulating MI455X B0 for Item 2 of LLM-Booster #953

**Status:** drafted 2026-12-17 by an AI assistant for the design issue
[#5002](https://github.com/jgong5/ATOM/issues/5002), for item 2 of
[wuhuikx/LLM-Booster#953](https://github.com/wuhuikx/LLM-Booster/issues/953) and its plan
[wuhuikx/LLM-Booster#966](https://github.com/wuhuikx/LLM-Booster/issues/966). Its input
is [#4947](https://github.com/jgong5/ATOM/issues/4947), with its splits #4964 to #4981 and
its PRs #4950 to #4956, which the owner sent back on 2026-12-17 so that this design frames
them first, and [#5003](https://github.com/jgong5/ATOM/issues/5003), folded here the same
day. The requirement owner answered which cells are graded and the bar each meets on
2026-12-17 (D140). Code is cited at `origin/feature/atomcompass_new` @ `677fcba9d`.
Closed branches are cited at their heads: `task-4947-traylink` `3836b27a4`,
`task-4947-coll` `63c3487a8`, `task-4947-fabric` `f5f0c20b7`, `task-4947-accept`
`fba82cc40`, `task-4948` `88611ac51`, `task-4949` `b16ac4a4a`.

Item 2 asks Compass to stand in for real runs of eight serving scenarios on MI455X B0,
across four models, each run by a lane team on its own ROCm/ATOM branch. Compass has never
run on a B0 node ([#2438](https://github.com/jgong5/ATOM/issues/2438)), and its owners have
no MI455 GPU (#966). This topic says which parts of that are general Compass capabilities,
useful on any device, and which are MI455X B0's own, and what it leaves out.

Principles in force: agent-team's default list and this design's own (`README.md`,
*Design principles*). Principle 1 (reuse the engine's processes), principle 6 (refuse
rather than guess), principle 9 (model the engine as meant), principle 10 (no algorithm
for one machine) and principle 12 (no card's own speed) decide most of what follows.
`08` D50.2 holds every B0 projection to a bound and to sourced inputs; it is not revised.

---

## Scenarios

The acceptance items, from D140:

- **A1.** S8 (DeepSeek-V4.1-Flash, P8D16) at c2560 is graded by `08` D45.1 on the MLPerf
  Endpoints client's metrics, three rounds at its round's snapshot.
- **A2.** S7 (MiniMax-M3.1-Flash, TP4) at c64 is graded by `08` D45.1 on InferenceX's
  AgentX metrics, three rounds at its round's snapshot.
- **A3.** Every other item 2 cell is reported: the step roofline on the B0 spec, at most
  measured on every measured step, every input sourced or assumed (`08` D50.2 items 1
  and 2), with `10` D69's sensitivity band and a configuration ranking.
- **A4.** Each cell states the B0 records and checks it still needs (D152).
- **A5.** A spec, run file or record that states none of the new inputs prices and runs
  as before: the collective, KV and pipeline prices print byte-identical.

### 1. S8 at c2560, graded (A1)

The production deployment, as the lane's scripts run it: P is two DEP4 instances on one
tray each, `--api-server-count 4`; D is DP16 EP16 over four trays, `--api-server-count 16`,
lossless DSpark, EPLB on (at c2560 only); KV moves over Mooncake RDMA on each tray's NIC;
both sides run MegaMoE over MoRI v2. The client is the MLPerf Endpoints agentic client
(`scripts/compass/client.sh --mlperf-endpoints`).

```mermaid
flowchart TD
    snap["S8 calibration round: one snapshot, image plus ATOM and aiter"] --> tree["lane tree at the snapshot's ATOM (D150)"]
    tree --> recP["P record, DEP4, one tray"]
    tree --> recD["D record, DP16 EP16 over four hosts (D142)"]
    recD --> mem["memory readings across hosts (D142, D146)"]
    recD --> acc["measured acceptance curve by context (D145)"]
    recD --> eplb["laws fitted after the one rebalance (D149)"]
    recP --> laws["step and host laws, keyed to the snapshot"]
    eplb --> laws
    laws --> sim["simulated P8D16: K front ends (D147), MoRI v2 MoE (D148), KV on the NIC (D151)"]
    mem --> sim
    acc --> sim
    real["three fresh-server real rounds at the snapshot"] --> grade["08 D45.1 on the MLPerf Endpoints summary"]
    sim --> grade
```

The P records need nothing new: DEP4 sits on one tray. The D record needs one instance
recorded across four hosts, keyed by its local DP size so no one-host law prices it. Its
acceptance pairs through the measured curve its own record holds, since ATOM refuses a
forced rate beside lossless sampling (D145). The simulated run starts sixteen front-end
workers as ATOM does (D147); until that is built, the point cannot be simulated, and a
run refuses by name.

### 2. S7 at c64, graded (A2)

TP4 on one tray, aggregated, DSpark k=7 at a forced acceptance length, AgentX c64 over
3,600 s. Nothing in this topic's general capabilities is on its path: one host, one front
end, a forced rate, no P/D. What it needs is the lane tree with M3.1's NVFP4 caches
(D150), a snapshot whose image carries ROCm/aiter#9471, which fixes the per-step leak in
`fused_allreduce_rmsnorm` that ran a c64 server out of memory
([#4933](https://github.com/jgong5/ATOM/issues/4933)), and memory readings measured on that
same stack (D146). The method is rehearsed on MI355X: on S7 c64 over 3,600 s on two nodes,
the law sat inside the real-to-real spread on every metric (throughput -0.9 to -0.4%,
TTFT p90 +0.4 to +0.9%, TPOT p90 +0.6 to +0.8%, against a 3.7% and 4.0% real spread),
while the roofline read throughput 49% high.

### 3. A reported cell: S4, K3 P/D over the fabric (A3)

P is PP8 x TP1 over two trays; D is DP8 EP8; KV moves by MoRIIO's fabric write. The run
names `--kv-over-fabric`, so each transfer prices on the hop between trays (D144); the
pipeline boundary between stages 3 and 4 crosses trays and prices on that hop as a
plain transfer (D143); D's MoE classifies over MoRI v2 (D148); a TP8 or EP8 group across
two trays rides the two-level bound (D141). Every B0 value is assumed (D151), and the
cell reports the roofline with D69's band and its rank among the cells priced.

```mermaid
flowchart LR
    spec["B0 spec: datasheet plus assumed values (D151)"] --> roof["step roofline on the lane tree"]
    roof --> coll["collectives: tray hop, or two-level bound (D141)"]
    roof --> pp["PP boundary across trays: link transfer (D143)"]
    roof --> kv["KV: kv_link intra_domain (D144)"]
    roof --> moe["MoRI v2 MoE (D148)"]
    coll --> rep["reported: bound, band, ranking (08 D50.2)"]
    pp --> rep
    kv --> rep
    moe --> rep
```

### 4. A reported cell becomes graded (A4)

When a cell's layout settles and a lane runs a B0 calibration round for it, the cell
moves to graded with the machinery of scenarios 1 and 2: its round pins a snapshot, its
records are taken on its lane tree, and D152's row for it lists what that round must
record. A K3 or M3.1 P/D cell brings two deferred parts of D144 with it: the MoRIIO
record and the transfer slots.

### 5. A B0 node is probed (A5)

When #2438 probes a B0 node, `compass measure device` and `--peer HOST` (D141) give
probed readings that replace D151's assumed values field by field, and `08` D50.2 item 3
measures the method's error where the assumed and the probed specs both bound the same
records. A spec that states no `intra_domain` keeps pricing every collective on
`intra_node`, as today.

---

## D140. The problem: which cells, graded or reported, and the bar each meets

Item 2 lists eight scenarios on MI455X B0. The requirement owner's answers of 2026-12-17:

| Cell | Model and deployment | Client | Tier |
|---|---|---|---|
| S8 c2560 | DeepSeek-V4.1-Flash, P 2 x DEP4, D DP16 EP16 over four trays, lossless DSpark, EPLB on, Mooncake RDMA | MLPerf Endpoints, agentic | **graded** |
| S7 c64 | MiniMax-M3.1-Flash, TP4 on one tray, DSpark k=7 forced | InferenceX AgentX | **graded** |
| S8 other points | the same, EPLB off at c1408 and below | MLPerf Endpoints | reported |
| S7 other points | the same at c4, c8, c128 | AgentX | reported |
| S6 | M3.1 P/D: P PP4 x TP1 with LMCache, D DEP4, MoRIIO | AgentX | reported |
| S4, S5 | Kimi-K3 P/D: P PP8 x TP1, D DP8 EP8 (S4) or DP16 EP16 (S5), MoRIIO | MLPerf Endpoints | reported |
| S1 to S3 | Kimi-K3.1, TP8 on two trays, DCP8 for S2 and S3 | AgentX | reported |

A reported cell moves to graded when its layout settles and someone runs a B0 calibration
round for it (Scenario 4).

**The bar.** A graded point meets `08` D45.1's distances on its own client's metrics: three
spaced real rounds, each metric inside the rounds' band or within the distance of their
mean, an error counted only beyond the larger of the two. S7 reads InferenceX's agentic
metrics, as D45.1 states them. S8 reads the MLPerf Endpoints summary: throughput per GPU,
p90 interactivity, median TPOT and p90 TTFT at D45.1's distances, and the hit rate of its
prefill side (D45.1, #4168). S8 runs no Store, so no CPU hit rate applies. No error bar is
set on the B0 roofline: `10` D67.1 and D70 and `08` D50.2 stand.

**The snapshot.** Each model's calibration round pins one snapshot: the image, and the
ATOM and aiter commits inside it. The graded real rounds run that same snapshot, so a law
and the run it is graded against share an ATOM digest (`16` D95.3). A later code change
starts a new round only when the requirement owner asks for one.

Basis: the requirement owner's answers; `08` D45.1 and D50.2; `16` D95.3.

Rejected: grade every cell (#966's L4 rows read as a target): no B0 record exists for most
layouts, and several layouts are still moving.

---

## D141. A scale-up domain that spans nodes

### Decision

1. **A second link.** A spec may state an optional block `interconnect.intra_domain`, whole
   or absent: the datasheet's `link_bandwidth_bytes_per_s`, and readings
   `link_latency_s` and `derate`. It is the hop between two nodes inside
   `intra_node.domain_devices`. With it stated, `intra_node` is one node's link; without
   it, every group inside the domain rides `intra_node`, as today.
2. **Which hop a group rides.** Ranks sit as ATOM lays them out, TP innermost in
   contiguous blocks (`ParallelConfig.__post_init__`). A group inside one node rides
   `intra_node`. A group of whole nodes rides the two-level bound below. A group that
   straddles a node boundary unevenly, or a collective with no kind, sends every byte
   over `intra_domain`. A strided group spanning nodes is refused by name where the spec
   states `intra_domain`.
3. **The two-level bound** keeps `10` D66's form: one latency, the cross-node hop's, paid
   once. Of the least bytes, the share that must leave a node crosses on `intra_domain`
   through the rank's one port: (G-1)/(N-1) for all-reduce, all-gather and
   reduce-scatter, and (N-L)/(N-1) for all-to-all, over G nodes of L ranks. The rest moves
   on `intra_node`, after the crossing on a switched node and beside it on a fully
   connected one. MoE dispatch and combine are an all-to-all of the per-rank copies, with
   no node-level dedup.
4. **A derate is a sweep's slope.** A link's derate is the slope of a latency-plus-bytes
   fit over its sweep, never one size's point and never a curve by size. Its
   `link_latency_s` stays the link's measured one-way latency, not the fit's intercept,
   which holds the transport's setup.
5. **The probe.** `compass measure device --peer HOST` runs the link probe between two
   nodes of one domain and writes a pair record keyed by both hosts; `compass fit device`
   folds pair records into `intra_domain` with `05` D25's rules. It is built with the
   first B0 probe (#2438). Until then the hop's values are assumed (D151).

### Basis

- code: `compass/cost/work.py: _comm_seconds` prices every collective inside the domain
  on `intra_node` and refuses only one wider than `domain_devices`; `10` D66 states "a
  group rides `intra_node` while it fits in `intra_node.domain_devices`, whatever
  `count_per_node` is". `compass/cost/devices/mi455x-b0.json` states `count_per_node` 4
  and `domain_devices` 72.
- code: `task-4947-coll`'s `compass/cost/work.py: node_share, _nodes, _spanning_seconds`
  implement items 2 and 3; `task-4947-traylink` implements item 1.
- reference, measured on B0: one way, 2.0 us in a tray and 6.2 to 7.9 us across trays;
  TP8 across two trays all-reduces in 7.4, 7.7, 9.1 and 11.4 us at 5, 8, 20 and 40 rows,
  and 43, 58 and 66 us at 14, 21 and 28 MiB; the bound prices below each (#4952).
- reference, measured on B0: the fabric sweep fits 11.2 us + B / 1.1106 TB/s within 0.3%
  from 4 to 256 MB ([LLM-Booster 716](https://github.com/wuhuikx/LLM-Booster/issues/716#issuecomment-7538473544));
  its 60 GB/s at 1 MB is that fixed cost, not a curve.
- principle: `05` D24's second rule, a value lives where what it varies with is named;
  principle 6 for the strided refusal.

### Rejected

- Every byte across (the tray-link branch): 1.65 us/MB is steeper than the measured
  1.57 us/MB and crosses above it near 150 MB, so it is no lower bound. A latency per phase
  prices the measured 7.4 us all-reduce at 11.05 us.
- Nesting the hop under `intra_node`: every reader of `intra_node.*` would choose between
  two hops. Pricing strided groups as contiguous: a silent misprice of a DP gather at
  attention TP above 1.
- The 256 MB point as derate (0.58833): prices the 256 MB write 2.9% above measured. The
  sweep's intercept as latency: 11.2 us would price the measured 7.4 us all-reduce above
  itself.
- Keeping the pair probe a kit tool: the hop would stay assumed on a device Compass could
  probe.

---

## D142. One instance recorded across hosts, and its keys

### Decision

1. **Record across hosts.** `compass record` and `compass measure memory` start one
   instance over several hosts with `--peer NODE=PREFIX`. Each host writes its own ranks'
   files under one `--out` that every host sees at one path; the first host gathers them.
   It sits behind `COMPASS_MULTIHOST=1` until a two-node DP and EP record passes the GPU
   gate.
2. **One platform.** Every host of one record runs one ATOM source, stack, PTL state,
   card, host CPU and engine key; a difference refuses, naming each.
3. **One clock.** Each peer's CLOCK_MONOTONIC is paired with the first host's every 60 s
   over the peer's own command prefix, as `drive/clock_pair.py` pairs a P/D split's nodes.
   Each host's pair error is stated, and one above 1% of the median step refuses.
   `label_run` refuses ranks still on two clocks, naming them, when one forward's entries
   differ by more than a step's window.
4. **Keys.** A law or memory entry recorded over N hosts keys `data_parallel_size_local`,
   and `tensor_parallel_size_local`, where they are below the group; a one-host key is
   unchanged. The run's refusal "the step linear law states no data_parallel_size_local"
   becomes a key comparison, so a four-host D law prices a run stating
   `--data-parallel-size-local 4` and no one-host DP16 run.
5. **`non_torch` stays judged per stage across every rank**, hosts included, as
   `_stage_reserves` judges it. A host whose buffers break `SPREAD_LIMIT` shows as that
   refusal, a finding then.

S8's D needs all five. Batch 1 of the S8 lane's c2560 logs reads D's KV pools at 2.60M
to 2.78M blocks a rank. The first multi-host `measure memory` of S8's D states which term
carries that spread; each rank keeps its own member of the entry, so per-rank pools are
reproduced, not averaged.

### Basis

- reference: #966 names this record a main blocker; R_XFER (MI355X) finds a law moves
  only to a narrower DP: DEP2 to DEP8 refuses 87% of steps, so a four-host D law cannot
  come from one-host records.
- reference: the prototype on `i953/455-cal-common-mh1` `04e1e231d` recorded M3.1 DEP4 as
  2 x 2 GPUs: prefill MAD 0.24%, decode 0.5 to 2.7% a rung.
- code: `compass/engines/atom/drive/clock_pair.py` (CLOCK_MONOTONIC pairs,
  `clock_pairs.jsonl`); each host's monotonic clock counts from its own boot (AAC gpu-40
  and gpu-44 read 2,167.5 s apart), and a CPU test follows 50 ppm of drift within 2 ns.
- code: `compass/engines/atom/run/__init__.py` raises "the step linear law states no
  data_parallel_size_local"; `compass/engines/atom/drive/measure_memory.py:
  _stage_reserves`; `compass/cost/spec/ranks.py: across_ranks`.
- principle: `05` D25 rule 3, entries one run reads must agree, refused by name; fail
  fast for an ungathered record, which today publishes another law than the gathered one.

### Rejected

- One-host stand-ins for wide layouts (DEP4 for EP16): R_XFER's widening refuses most
  steps and grades the rest at 17 to 67%.
- A PTP-disciplined wall clock: an environment Compass does not control on the lanes'
  hosts.
- The local size left unkeyed with a stated departure: a four-host law would price a
  one-host DP16 run silently.

---

## D143. A pipeline boundary on a link with no probed carrier

### Decision

A pipeline boundary prices on its link's probed carrier (`intra_node.pp.rccl` or `.gloo`,
from `measure device`) where the readings state one, as today. Where they state none, it
prices as a plain transfer on its link: the link's latency plus the bytes at its
attainable rate. That covers a device never probed and a boundary whose two stages sit
on two nodes, which rides `intra_domain`; a boundary crosses where stage k's ranks
`[k tp, (k+1) tp)` change node. `fit device --assume-from` no longer carries another
device's PP carrier constants into an assumed entry. No `intra_domain.pp.rccl` block is
added.

### Basis

- reference: `08` D50.2 item 1 and `10` D69. MI355X's RCCL carrier is its own software
  on its own fabric: carried to B0, it moves K3's 58.7 MB hidden state between stages 3
  and 4 in about 1.09 ms, where the fabric moves it in 64.6 us
  ([LLM-Booster 813](https://github.com/wuhuikx/LLM-Booster/issues/813), #4970). A
  pessimistic price breaks the bound.
- code: `compass/cost/work.py` prices a transfer as latency plus bytes over rate;
  `task-4947-fabric` `f5f0c20b7`'s `runner/pp_send.py` finds the crossing boundary.
- principle: KISS, one rule in place of a second carrier block.

### Rejected

`intra_domain.pp.rccl` with the lane's pull-mode values (7.05 us, 5.1 us a segment,
11.74 us + B / 1.1106 TB/s), keeping MI355X's 59 GB/s inside a tray: two value sets
that make the cross-tray carrier faster than the in-tray one, and a per-segment cost
whose two measurements disagree tenfold (D153).

---

## D144. KV over a scale-up fabric

### Decision

1. **A third KV link.** `kv/transfer.py`'s `Scope` gains `INTRA_DOMAIN`. A run file's
   `prefill_decode` states `kv_link: intra_domain`, which `deploy.sh run --kv-over-fabric`
   chooses. Each transfer prices on `interconnect.intra_domain`: its latency once and its
   bytes at peak times derate, with no setup and no shared NIC, the state slot at the
   link's rate. A spec without the block refuses the flag before any instance starts,
   naming the field.
2. **Mooncake-only features refuse by name** under the fabric: early handoff
   (`ATOM_PD_EARLY_HANDOFF`), chunked transfer, the NIC model's and the Store model's
   egress, `deploy.sh record` and `--on`; so does `--kv-over-fabric` beside
   `--kv-over-network`. A Mooncake run keeps each of them.
3. **Who uses it.** K3's S4 and S5 and M3.1's S6 move KV by MoRIIO's fabric write. S8's
   production moves KV over Mooncake RDMA, so S8 stays on `inter_node` with D151's
   network file.
4. **Deferred until a MoRIIO P/D cell is graded**, both designed here:
   - `deploy.sh record` deploys the connector the deployment states, MoRIIO as well as
     Mooncake, with `ATOM_MORIIO_TRANSFER_STATS=1` on both sides, on the lane tree whose
     ATOM has the stats; the reader refuses a record without them, naming the switch.
   - The simulated producer carries MoRIIO's `state_transfer_slots` and the write thread
     (`deploy.sh run --state-transfer-slots N --write-thread`). ATOM itself then reserves,
     relocates and frees the slots. Stage k's data-ready time is the device end of its
     first forward after the finish plus the slot's copy at the HBM rate. The head learns
     that end from each stage's exit riding the `pp_ack` chain (`15` D91), so no new
     channel is added. With the write thread a push is served once asked and ready.

### Basis

- code: `compass/engines/atom/kv/transfer.py: Scope` (`INTRA_NODE`, `INTER_NODE`) and
  `compass/engines/atom/drive/runfile.py: prefill_decode` carry the link as data.
  `task-4947-fabric` `6223931d8` builds items 1 and 2, and a run naming no new link builds
  the same run file.
- code: `atom/entrypoints/openai/api_server.py: _early_handoff_connector` answers early
  only for Mooncake's connector or Compass's standing in for it; principle 9 then forbids
  pricing what a fabric producer cannot do.
- reference, measured on B0: four tray pairs writing at once moved 4,408 GB/s, four times
  one pair's 1,059 GB/s at 256 MB (LLM-Booster 716), so writes on different links do not
  contend, as `transfer.py` assumes.
- reference: S8's production `pd_serve.sh` sets Mooncake over RDMA, and no production log
  registers MoRIIO's fabric (the lane's scripts, confirmed by the lane on 2026-12-16).
  #4947 M9's "S4 to S8 all run MoRIIO" is wrong for S8.
- code, for item 4: `atom/model_engine/block_manager.py: num_state_transfer_slots`,
  `atom/kv_transfer/disaggregation/factory.py: warn_unsized_state_transfer_slots` (only a
  MoRIIO producer sizes them), `moriio_connector.py: _state_source_ready`;
  `scripts/compass/deploy.sh` writes `"kv_connector":"mooncake"` for every real instance.
- reference, for item 4: without the slots, K3's TTFT at c1024 reads about 1.6 to 1.9 s
  optimistic; D's wait measured 1.94 s p50 on MI455X
  ([LLM-Booster 578](https://github.com/wuhuikx/LLM-Booster/issues/578#issuecomment-7624147338)).

### Rejected

- A placement-aware `intra_node`: the same name would price a tray or a domain hop by where
  P and D sit, which the run file does not state.
- Fabric KV on `inter_node` with a NIC model: MoRIIO's fabric mode uses no NIC.
- A new channel from each stage's connector for item 4: a new LP edge for one time stamp.

---

## D145. Acceptance by context, and a lossless decode

### Decision

1. **A context axis.** The per-position acceptance rates of `14` D84 gain a context axis:
   each verify row draws from the rates of the context band its request is in. A constant
   is the case of one band. This is `14` D84.1.
2. **The input.** `compass run` and `deploy.sh run` take `--acceptance-curve FILE`:
   per-position rates by context band, bands' edges stated, the last band open. The run
   file holds it whole. The curve replaces the forced rates in the draw. ATOM's forced
   flag stays required, so constant and curve runs share one config key, and
   `run._acceptance` states the curve, its method and that it replaces the flag's value.
   No ATOM flag is added.
3. **Method words.** A curve read off a record is `measured`; a stated curve is
   `declared`, its values' origin `assumed` with sources in the file (D146).
4. **A lossless graded decode** pairs through a curve read off that real decode's own
   record: `--acceptance-record` gains context bands and hands the run its measured curve.
   This amends `14` D87 item 1 for lossless cells: acceptance is matched by context band
   rather than fixed on both runs, so requests keep their own acceptance on the real side
   only, and the cell's report says so. S8's D at c2560 is such a cell. **Fallback**, if
   the amendment is refused: D87 as written, the graded real D run forced at the lane's
   measured rates, not lossless.

### Basis

- reference, measured: K3's released draft falls from 4.0 to 1.3 tokens a forward past
  128K ([LLM-Booster 878](https://github.com/wuhuikx/LLM-Booster/issues/878)). V4.1's
  lossless acceptance length rises with context on MI355X over AgentX traces to 838K:
  3.23 below 32K, 3.43 at 32K to 160K, 3.67 past 160K, pooled 3.48 (R_X5). On S8 c512 a
  what-if collapse moves TPOT +61%.
- reference: `14` D84, "the mean is not enough": a mean matched over one context mix is
  wrong at every other mix.
- code: `compass/engines/atom/runner/step_output.py: DeferredTokenStream` draws each verify
  row's accepted count from `rates`, per row; `compass/engines/atom/run/__init__.py:
  _acceptance` states `declared` for a flag-stated input and `measured` for a record's;
  `compass/engines/atom/drive/run.py`'s `--acceptance-record` already hands a record's
  rates to the run file. `task-4947-accept` builds items 1 to 3.
- reference: ATOM refuses lossless sampling beside a forced rate, and S4, S5 and S8 run D
  lossless (#4947 SA1). D87 item 1 rests on the
  [#4296 Ruling](https://github.com/jgong5/ATOM/issues/4296#issuecomment-7253033716):
  per-request acceptance needs no model because both sides are fixed. Item 4 changes that
  condition for lossless cells.

### Rejected

- One constant rate: wrong in both directions across the item 2 lanes.
- An ATOM flag for the curve: an engine change on every lane tree for a real run nobody
  forces by context.
- `assumed` as a method word (#4947 SA4): README's methods are analytical, declared,
  measured and estimated; `assumed` is an origin (`05` D25 rule 5).
- Lossless cells left unpaired: S8 could not be graded at its production sampler.

---

## D146. Measurements Compass did not record

### Decision

The lanes' published measurements enter a run as inputs only, each `assumed` with its
sources, and a term that reads one is `declared`, never graded. One form serves every
kind: a person's sourced values file under `compass/cost/assumed/`, read by the command
that already builds that input.

- **Device readings:** `compass fit device --assume-from DEVICE --assume-values FILE`
  states sourced values over the carried ones. It may state fields no probe states beside
  a probed entry, never over a probed or measured value. A rate entered must be an
  attainable peak (a sweep's slope, a peak read), so `08` D50.2 item 1's bound holds.
- **Memory readings:** `compass fit memory --assume-values FILE` takes a start log's
  `peak_torch`, `non_torch` and graph estimate, and derives the load residue at run time
  against the run's own meta build, refusing a build larger than the logged peak and
  naming each term. A member assumed this way comes from the start log of the image and
  deployment it serves, keys to that stack, and is accepted only when the simulated pool
  equals the logged one to the block.
- **Acceptance curves:** committed under `scripts/compass/acceptance/`, `declared` (D145).
- **Offload entries** gain the `assumed` field memory readings have, carried to the run
  summary.
- **Host laws are never carried** across platforms: `09` D54 stands, and a graded point's
  host laws come from its lane's B0 records.

A graded point's memory readings are measured on the graded stack. The key already
enforces it; nothing new is built for it.

### Basis

- reference: `08` D50.2 item 2, "every MI455 input is sourced or marked assumed ... a term
  that reads one is declared"; `05` D25 rule 5 and D26; `07` D41; `09` D54, "There is no
  transfer mode: a prediction for another host needs that host's records, and the MI455
  projection prices no host floor".
- code: `compass/cost/spec/fit_device.py` has `--assume-from`; `run._acceptance` and
  run.json's `memory_readings_assumed` state assumed inputs; `compass/cost/memory/
  readings.py` keys an entry "by the configuration the run is".
- reference, measured on MI355X (R_REGRADE): K3.1 S1 c8 graded throughput -24.9% and TTFT
  p90 +133% with step prices within 3%, because its readings came from a clean stack and
  its pool was 5.0% smaller than the patched real run's. aiter#9471 alone moves M3.1
  TP4's pool from 28,294 to 31,856 blocks.
- reference: the lanes' starts reproduce to the block on CPU: S7's pool, 95,632 blocks of
  3,179,520 B, and an MI355X M3.1 TP4 start, 28,307 against 28,306.
- reference: on S7, MI355X host laws add 1.2 ms before and 0.8 ms after each small decode
  step against 2.75 ms of device time (#4947 H1).

### Rejected

- Keeping MI355X's carried readings until Compass probes B0: a sourced B0 measurement is a
  better assumption than a ratio, and D50.2 asks only that it be marked.
- An `--assume-from` carry for host laws, about 150 lines: the transfer mode D54 rules out.
- Loosening the memory key so a neighbouring stack's reading serves: R_REGRADE is the
  counter-example.

---

## D147. Several front-end processes

### Decision

The target is ATOM's own topology. With `--api-server-count K`, ATOM keeps the engine
cores, the DP router and the metrics in one hub process and starts K worker processes
that share the public port and do the per-request work
(`atom/entrypoints/openai/frontend_workers.py`). A simulated run starts the same K
workers, each priced by the per-call host laws a front end already has (`http_intake`,
`tokenizer`), and a record records each worker's intake and tokenizer stamps and response
ids as it records one front end's. The client's connections are spread by the kernel, as
on hardware. Each worker joins the run's LPs as its process does (`01` D1, D3), and the
worker-to-hub hop is the ZMQ hop it is.

Until that is built, `compass run`, `--check` and `compass record` all refuse a count
above 1 by name. Today `--check` passes it and a run then hangs at the first relayed
request, a defect of the simulator's discrete-time path, not of ATOM. S8 at c2560 needs
it: P runs 4 workers and D 16.

### Basis

- reference: README principle 1, "Reuse the engine's API server and scheduling modules",
  and `01` D1, which keeps ATOM's whole multi-process topology; principle 6 makes the hang
  a named refusal.
- code: `atom/entrypoints/openai/frontend_workers.py` (hub and workers, `SO_REUSEPORT`);
  `compass/engines/atom/drive/record.py` refuses `--api-server-count` above 1 because its
  workers "record no response ids, tokenizer lines or intake stamps".
- reference: ATOM's own reason for the workers is that one loop "stops reading sockets in
  time" past a request rate on agentic traffic (`frontend_workers.py`). At c2560 one
  simulated process would carry sixteen processes' intake and tokenizing.

### Rejected

- One front end as a stated departure, after measuring 1 against K (#4986's plan): the
  measurement could justify a departure, but principle 1 already sets the target, and S8's
  graded point runs at the concurrency where ATOM itself needed the workers.

---

## D148. MegaMoE over MoRI v2

### Decision

A MoE that runs MegaMoE over MoRI v2 (`ATOM_MORI_V2=1`) is classified from the wire
settings ATOM reads, as `_mega` classifies MegaMoE: the exchange inside the kernel when
stage 1 is fused; dispatch and the experts at `MEGA_DISPATCH_WIRE`; combine at
`ATOM_MEGA_COMBINE_WIRE` on a step where the group prefills, else BF16 unless
`ATOM_MEGA_DECODE_COMBINE_QUANT`. The `--moe-backend mega` stand-ins go. These settings key
a law and its memory readings apart. The first B0 decode record is checked by `08` D50.2
item 1, which applies to every MI455 record, so no separate check is filed.

### Basis

- code: `compass/engines/atom/run/modules.py` sets `mori` false under `envs.ATOM_MORI_V2`
  and returns None, so every MoRI v2 MoE is unclassified and the roofline refuses every
  step of S4, S5 and S8 (#4948); `_mega` already classifies MegaMoE by its wire;
  `atom/model_ops/fused_moe/mori_v2_prepare_finalize.py` is in this tree. `task-4948`
  `6d31c68f5` (`_mega_v2`) builds it.
- reference: the [#4718 Ruling](https://github.com/jgong5/ATOM/issues/4718), Key 3: key
  each switch off its default, and the roofline refuses a keyed switch it does not read.

### Rejected

A `--moe-backend mega` stand-in: another kernel's work. It prices the experts at the FP8
rate under load, and its K3 DP8 EP8 decode meta build holds 73.8 GiB a rank against MoRI
v2's 232.3 GiB and a real `peak_torch` of 264.5 GiB.

---

## D149. EPLB

### Decision

1. **The roofline** prices an EPLB run as uniform routing over the placement's physical
   experts (400 at EP16, 25 a rank, for V4.1's 384 logical experts and 16 redundant
   slots). That is the least the busiest rank can carry, so it stays `08` D50.2 item 1's
   bound for every placement. The roofline's EPLB refusal (#4719) lifts.
2. **A law** prices the placement its record settled on. The steps before the one
   rebalance, and the migration forward, are labelled and left out of the fit; the window
   they cover in a graded round is a stated residual.
3. **Keys.** Each `EPLBConfig` field off its default keys a law and its readings while
   `eplb_enable` is on, and so does each of ATOM's EPLB switches where ATOM declares it:
   `ATOM_EPLB_DECODE_STATS` turns V4.1's mono decode off.

No skew input and no expert-popularity model.

### Basis

- reference, measured on MI355X DEP8 with production's EPLB settings (R_X5): one
  rebalance. The steps before it run 0.6 to 1.7% slower at up to 64 rows a rank and 2.9
  to 4.7% at 80 to 128, and a per-row term fits them within -1.1% to +0.8%, so no
  expert-load model is needed.
- reference, measured on MI455X: the lane's A/B at c2560 moves throughput +1.6% and D's
  step -1.3% to -1.5% ([LLM-Booster 890](https://github.com/wuhuikx/LLM-Booster/issues/890)).
- reference: the [#4718 Ruling](https://github.com/jgong5/ATOM/issues/4718), Key 1, "key
  each `EPLBConfig` field off its default while `eplb_enable` is on".
- code: `compass/engines/atom/run/modules.py: _eplb_on` refuses EPLB in the roofline;
  `compass/engines/atom/run/step_grid.py: OFF_DEFAULT` keys `eplb_enable` alone.

### Rejected

- Keep the refusal (#5003 (a)): S8 at c2560 gets no price.
- A sourced skew file `COMPASS_MOE_SKEW` with the reciprocal of the logged balancedness
  (#5003 (b)): balancedness read 0.504 on MI355X and 0.373 at the S8 lane's aggregate
  minimum, so the factor would price the busiest rank 2 to 2.7 times the mean, where the
  measured gap is under 5%. It breaks the bound.
- An expert-popularity model (#5003 (c)): no log holds V4.1's, and R_X5 shows none is
  needed.

---

## D150. Lane trees and snapshots (MI455X-specific)

### Decision

1. **One lane tree per lane**, for DeepSeek-V4.1 and MiniMax-M3.1 first, then K3 and
   K3.1. A point compared with a lane's real run is recorded, simulated and graded on that
   lane's tree; its laws and readings key to that tree's ATOM digest, so they price no
   other tree's run.
2. **What a lane tree is.** A branch in this repository made of:
   - the ATOM commit of the lane's snapshot, with any production ports cherry-picked and
     named (S8: `cb4a48b99` plus the EPLB port of ROCm/ATOM#4178);
   - Compass's own paths taken whole from a named `feature/atomcompass_new` commit;
   - Compass's ATOM hooks ported onto the lane's files.

   A hook the lane's ATOM has no symbol for is a lane-only patch, listed in the tree's
   manifest with its reason.
3. **Code flows one way.** Every Compass change lands on `feature/atomcompass_new` first
   and reaches a lane tree by retaking the paths at a newer commit.
4. **Engine paths come from the lane trees**, none ported here for item 2: M3.1's NVFP4 KV
   and FP4 index and its row chunks, DSpark with DCP on gfx1250 once a lane image carries
   the aiter parts ROCm/ATOM#4510 needs, PP token graphs and the RadixArk draft under PP
   for K3, and Kimi's mono decode on gfx1250 (recorded as run, no roofline route).
5. **A snapshot binds a round.** The tree's base is its round's snapshot (D140). S8's
   production c2560 run used image `-20261213`, and the S8 tree is built on `cb4a48b99`,
   the ATOM of image `-20261215`. Before S8's round, its snapshot is pinned and the tree
   is built or checked at that snapshot's ATOM.
6. **The idle flush's wait is the simulated run's own, on a peer** (B-WPRE). On the V4.1
   lane tree an output prefill can wait about 100 ms before its launch. The cause is
   ROCm/ATOM#4289, the lane's base. A request whose last token is in flight after its
   output prefill is held. A rank with nothing to schedule then calls
   `flush_owed_output`, whose `flush_deferred_output` blocks until that prefill's device
   end. Only then does the rank run its DP dummy, whose `ForwardMode.decide` collective
   holds every peer with a real forward. `fit host` took that peer wait as a 28.48 ms
   constant `W_pre` on every output prefill. So:
   - **Fit.** A DP-attention host fit sets `COMPASS_FIT_DP_PEER_CUT=1`, the existing
     fit-time switch, so each peer's `W_pre` leaves out its wait at the forward's DP
     collective (`step_labels.dp_peer_cuts`). It is no run switch (`RUN_SWITCHES`), and
     the fit's report records it.
   - **Run.** `NonAllocatingRunner.flush_deferred_output`, the override of mainsync's
     `c1e9ac1e6`, prices the flush as local host time: the rank's clock moves to the held
     forward's device end, plus about 0.6 ms. The next host collective makes the peers
     wait, as on the GPU. Its `tests/compass/sync_sites.json` row moves from K6 to K1.
   - **Record.** The recorder stamps the idle flush, as it stamps `flush_pp_send`'s
     `t_flush_ns`, so the 0.6 ms is fitted from records.

   A replay of the lane's calibration with the cut checks it: TTFT p90 within 10% of the
   lane's real run. It is running on MI355X.

### Basis

- reference: `16` D95.3, "the real side is the bound commit's ATOM ... a real run taken at
  another tree's ATOM is run again"; the lanes' real runs are on the lanes' ATOM, and B0
  cannot be rerun here.
- reference: the lane tree `i953/lane-v41-cb4a48b99` @ `b1b11f11f` was built this way
  (`cb4a48b99`, paths from `dc60bf56c`, 54 hook files ported, 10 conflicts). On S8 c16 its
  roofline differs from this tree's by -0.02%, so the tree matters for laws and grading,
  not for the roofline.
- measured on MI355X (R_LANEV41), S8's P DEP4 on that lane tree at AgentX c16, simulated
  against its own real run: throughput per GPU +0.1%, median TPOT -0.4%, hit rate +0.1 pp,
  and two simulated runs byte-identical. TTFT p90 is +11.1% (six send orders: +4.4% to
  +19.7%) against -25% on this tree, so TTFT stays unvalidated.
- measured, the same steps priced by each tree's law: the lane's law is +3.6% on prefill,
  about +6% on the deep and symmetric prefill segments, and +0.5% on decode. The lane
  runs MegaMoE as a8w4 and this tree as a4w4, so a law never prices another tree's run
  (item 1).
- measured, item 6 (R_LANEV41): 351 of 1,537 calibration output prefills (22.8%) wait
  over 20 ms before launch; on this tree 4 of 1,533. `fit host` takes a 28.48 ms
  constant `W_pre`, against the real run's 1.50 ms median.
- code, item 6 (B_WPRE): ROCm/ATOM#4289 adds the hold (`_settle_deferred_holds` in
  `scheduler.py`) and the idle flush (`engine_core.flush_owed_output`), which blocks in
  `tokenIDProcessor.recv_async_output` on the D2H copy's event. The peers wait in
  `ForwardMode.decide`'s `sync_dp_metadata`. This tree's calibration commit `6057cfe13`
  predates #4289 and holds nothing. `i953-mainsync` at `61df0f709` carries it, so this
  tree meets the same wait once the sync lands.
- measured, item 6: all 351 long waits sit on flush steps. Each prefill launches about
  1.6 ms after its last peer enters. That peer is a dummy right after its own output
  prefill in 351 of 351, entering 0.58 ms (p50) after that prefill's device end. The
  flush step's device gap is 2.23 ms (p50) against 0.13 ms elsewhere, so a flush costs
  about 2.1 ms, not 100 ms.
- measured, item 6: the peer cut applied offline takes the output prefill's `W_pre`
  label from a 26.72 ms mean to 1.90 ms (this tree: 1.79 ms); the lane's middle and
  dummy labels fall likewise.
- code, item 6: the lane's simulated run drops the hold at zero time, since
  `NonAllocatingRunner` has no `flush_deferred_output`; mainsync's `c1e9ac1e6` returns
  the held tokens but prices nothing (`sync_sites.json` K6).
- code and measured, item 6: in production the P/D producer caps each handoff request
  at `max_tokens=1`, so every P request is held. The flush fires at about one queued
  request a rank: P-backlog 81 of 123 output prefills, P-rows-b 230 of 320, P-deep and
  P-rows-a none. D rarely meets it.
- principle: high cohesion: Compass's code has one home, the integration branch. Two
  hunks were lost to merges between branch copies while that tree was built, the drift a
  second home makes.
- reference: `16` *Stage 4*, "ATOM's bring-up on MI455 is upstream's: merged, not fixed
  here"; README principle 9.

### Rejected

- Grading on `feature/atomcompass_new` (#4976 (b)): its engine lacks the lanes' changes
  (K3's c192 decode fusions +3.6 to +5.3%, partial mono +1.3%, P token graphs +3.2%; M3.1's
  NVFP4 KV, MoRI v2 path, MoRIIO), so a grade there compares two engines.
- Porting the lanes' switches here: M3.1's NVFP4 alone is 33 files, and the result is
  still not the lane's engine. A Compass-only flag accepting NVFP4 on a simulated gfx1250
  (#4947 E1 (c)): a simulated start a real one refuses.
- Item 6 as a host-law term on an output prefill whose peer flushes: the wait is the
  peer's remaining device time, 20 to 200 ms, not this rank's host work, and knowing
  when a peer flushes needs the simulated flush anyway.
- Item 6 by leaving the flush steps out of the fit: it removes the bias but drops valid
  prefill samples, prices none of the 2.1 ms, and this tree meets the same steps after
  the sync.
- Item 6 by a store edit, this tree's `W_pre` in the lane's law: a handed-off entry is
  immutable (`07` D41), and the value would come from another tree's record.
- Item 6 by a refit with `COMPASS_PREFILL_WAITS_PREVIOUS`: it acts on an output prefill's
  `W_inputs`, after the MTP status wait, not on the collective before it. It left
  `W_pre` at 28.48 ms, and `--export` refuses that run switch, which no artifact records.

---

## D151. The B0 values (MI455X-specific)

### Decision

| Layer | File | Values |
|---|---|---|
| datasheet | `compass/cost/devices/mi455x-b0.json` | gains `interconnect.intra_domain.link_bandwidth_bytes_per_s` 1.8e12, one GPU's scale-up rate per direction, since a cross-tray send leaves by that port; `count_per_node` 4 and `domain_devices` 72 stay |
| assumed values | `compass/cost/assumed/mi455x-b0.json`, read by `fit device --device mi455x-b0 --assume-from MI355X --assume-values mi455x-b0` | kernel floor 1.23 us; `intra_node.link_latency_s` 2.0 us; `intra_domain.link_latency_s` 7.05 us, the midpoint of 6.2 to 7.9 us; `intra_domain.derate` 0.61698, the sweep's slope; HBM read cap 0.75536 (17.6 over 23.3 TB/s) |
| network file | `compass/cost/networks/mi455x-b0-ionic.json` | S8's per-tray 400G NIC for Mooncake RDMA, assumed from the 24 to 30 GB/s a node the S8 lane measured |

The compute derates and the in-tray derate stay carried from MI355X, assumed, since
nothing comparable was measured on B0. An in-tray pipeline boundary prices on the tray
link (D143), so MI355X's carried 59 GB/s carrier goes. Every value stays assumed until a
B0 node is probed (#2438).

`10` D69 already reports each link latency at 0.8, 1.2, 2 and 4 times. On the cross-tray
hop 0.8 to 1.2 times spans the measured range, 5.64 to 8.46 us. Its 1.2 side lies above
the measured 7.4 us all-reduce, so the report states that side is a sensitivity, not a
bound. D69 itself is unchanged.

### Basis

- reference: `05` D24 (datasheet, readings and network file as separate layers) and D25
  rule 5; `08` D50.2 item 2; `10` D69 item 1.
- reference: `task-4947-traylink` holds the assumed file with every source (LLM-Booster
  716, 838 and 890, and the lane's measurement card of 2026-12-15); the S8 lane's NIC
  reading for the network file.

### Rejected

The traylink file's 256 MB-point derate, 0.58833: superseded by D141 item 4. A separate
band for the cross-tray hop (#4968): D69 already states its band is a sensitivity.

---

## D152. The item 2 cells and what each still needs (MI455X-specific)

### Decision

The item 2 set is one row of `08` D50's cell matrix, registered before any evaluation:
model and hardware per lane on MI455X B0, configurations as each lane's own scripts write
them at its snapshot, client counts from #953's table. This document names each lane's
scripts and does not copy their flags. Every place a simulated cell runs otherwise is a
departure stated on the cell.

| Cell | Tier | Still needed | Departures today |
|---|---|---|---|
| S8 c2560 | graded | round snapshot pinned; P DEP4 records and readings; D records and readings across four hosts (D142); D's acceptance curve (D145); laws after the rebalance (D149); K workers (D147); the idle flush cut, priced and stamped (D150 item 6); D's `measure memory` on B0 clear of V9b; three fresh-server rounds | none once D142, D145, D147, D149 and D150 item 6 land |
| S7 c64 | graded | round snapshot with ROCm/aiter#9471; one c128-ladder record and its readings; three 3,600 s rounds | none |
| S8 c16 to c1024 | reported | the roofline on the S8 tree; the c1024 EPLB-off point (8,207.98 tok/s/GPU) is a reported check | one front end until D147 |
| S7 c4, c8, c128 | reported | the S7 record serves them | none |
| S6 | reported | the roofline; on grading, D144 item 4 and the LMCache entry | FP8 caches where a tree lacks NVFP4 |
| S4, S5 | reported | the roofline; on grading, D142 for S5's D, D144 item 4, and the K3 lane tree's PP token graphs and RadixArk draft | eager PP stages; one front end |
| S1 to S3 | reported | the roofline; on grading, the mono and DSpark-DCP paths on the K3.1 tree and the Store's KDA state leg | module-by-module steps where the tree lacks mono |

### Basis

- reference: `08` D50, "Everything is frozen before evaluation and hashed into the
  artifact", "The case set may never shrink after errors are seen", and "The nightly runs
  define the configurations ... this document does not copy them".
- reference: S8's deployment was corrected twice in one day once the production scripts
  were read (no Store, Mooncake RDMA, 4 and 16 front ends), so the scripts, not notes
  about them, define the cells.
- reference: V9b, D DEP4's `measure memory` with the decoder's bounded SWA replay, fails
  with `hipErrorInvalidValue` on B0. It passes on gfx950 on both trees (R_V9B,
  R_LANEV41), so only a B0 run can find its cause.

### Rejected

Copying each lane's flags here: a second home that drifted from the scripts. Scenario
files on `feature/atomcompass_new`: that tree cannot run the lanes' switches (D150).

---

## D153. What is dropped, and where each item went

| Item | What | Why, and where it went |
|---|---|---|
| M12 | a per-rank slow-down file | README principle 12: a card's own speed is a stated residual per DP rank |
| M13 | a sustained clock reading under the power cap | the roofline is a bound (`10` D67.1); a law carries its record's clocks. R_WARM's M3.1 clock elasticity is 0.04 to 0.12 |
| M10, R-MX1 | MoRIIO's per-write and per-segment costs | each under 0.1% of a measured hand-off; the per-segment cost reads 5.1 us on K3's bench against 0.24 to 0.41 us fitted on M3.1. Reopened by D144 item 4's records |
| M6 | a band for the cross-tray hop | already `10` D69 item 1 (D151) |
| M11 | MI355X's in-tray PP carrier on B0 | replaced by D143 |
| X2 to X11 (#4956) | the lanes' step curves as a backend | the requirement owner wants no interim numbers; `10` D68 forbids efficiency as a projection input |
| #4981 | a step-law column for V4.1's decoder tail beside a decoding peer | S8's P and D never mix phases; its own issue, with R_V41TTFT's evidence. Its law under-prices those prefills by a median 23% on the lane tree and 26% on this one (R_LANEV41), so the tree is not the cause |
| CD1 | fewer steps a calibration rung | a calibration change argued against `07` D118 in its own issue, with R_GRID's evidence |
| width transfer | a law moved between widths (R_XFER) | `08` D50 keeps it off the acceptance path; D142 records each width |
| O1, E5 | K3.1's Store KDA state leg and draft window ring | model capabilities, their own issues, needed when an S1 to S3 cell is graded |
| H5 | a DP-sync host term | measure first: only if LLM-Booster 876 measures it above 2% of a step |
| #4985 | a separate B0 decode check of D148 | `08` D50.2 item 1 covers it |

Findings, each fixed on its own with its residual stated: H3 (the ReplaySSM cursor counted
once where it lands, `task-4949`), N1 (the launch provider predicts V4.1's decoder tail),
O2 (`--check` runs the start-time offload refusals), B2 (`ATOM_MLA_ABSORB_BF16` read), B3
(K3's readings derived on the MoRI v2 build), CD2 (`-1` read as the block), B7 (a
simulated start refuses lossless beside a forced rate, as a GPU start does), B10 and B11,
the dp-aware P/D simulated hang (R_WARM, off S8's path), and the grader that hides dropped
bands (R_GRID). From R_LANEV41: B-CLK, VIF (`check_v1` fails S8's P design on
`query_square`, VIF 12.2, on both trees, a collinearity of the design), and K4 (prewarm
leaves 3 aiter builds and 6 compiles in the calibration). B-CLK is no clock fault:
`report/split.py` takes a request's hand-over at its rank's next forward that produces
output, a rule older than ROCm/ATOM#4289. Since #4289 a middle chunk with `flush_prev`,
or an idle flush, hands the tokens over earlier: 32 of the lane's 773 real requests
break the rule (0 on this tree), and the split refuses the record. Already ruled: CD3
(#4736 (a)) and N3 (#4718 Key 3). Reported to ATOM:
B4 (#4933), B5 (#4745), B6 (#4936), B8.

---

## Where each #4947 item went

| Item | Class | Section | Reuses |
|---|---|---|---|
| M1, M5 | general | D141 | `task-4947-traylink` |
| M2, M3 | general | D141 | `task-4947-coll` (`_nodes`, `node_share`, `_spanning_seconds`) |
| M4 | general rule, MI455X value | D141, D151 | `task-4947-coll` |
| M14 | general | D141 | none (kit tool) |
| MH1-a to MH1-f, N4 | general | D142 | `i953/455-cal-common-mh1` `04e1e231d` |
| M8 | general, changed | D143 | `task-4947-fabric` `f5f0c20b7`, boundary detection only |
| M7, M9 | general | D144 | `task-4947-fabric` `6223931d8` |
| N5, H4 and its choice | general, deferred | D144 | none |
| SA2, SA3, SA5 | general | D145 | `task-4947-accept` |
| SA4 | general, changed | D145 | `task-4947-accept` |
| A1, A2, A2b, A3, A3b, SA1, SA6, O3 | general mechanism, MI455X values | D146, D151 | `task-4947-traylink` (`--assume-values`), `task-4947-accept` (curves) |
| H1 | already ruled (`09` D54) | D146 | none |
| H2 | general | D147 | `task-4949`, refusal part |
| MM1, N2 | general | D148 | `task-4948` |
| V8 (#5003) | general | D149 | none |
| CK1, E1, E2, E3, E6, E7, MO1 | MI455X-specific | D150 | the lane trees |
| A2 values, M6, V10 | MI455X-specific | D151 | `task-4947-traylink` |
| M10, M11, M12, M13, X2 to X11, CD1, O1, E5, H5, E1 (c), R-MX1 | dropped | D153 | none |
| H3, N1, O2, B2, B3, B7, B10, B11, CD2 | findings | D153 | `task-4949` (H3), `i953/455-dev-v41-calfix` (N1) |
| E4, B1 | landed | — | #4944, #4945 |
| CD3, N3 | ruled | D153 | none |

---

## Simpler alternative

**Report everything, grade nothing.** Price all eight scenarios by the step roofline on
the B0 spec as it stands, on this tree, with no lane tree, no record across hosts and no
new link. It fails A1 and A2: the requirement owner grades S8 c2560 and S7 c64. A graded
S8 needs a D law over four hosts, which no one-host record yields (R_XFER, D142), and a
real side at its own ATOM (`16` D95.3, D150). It also fails A3 on S4 and S5, whose MoE the
roofline refuses at every step today (D148).

**Grade on this tree with the lanes' switches ported.** No lane trees. It fails `16` D95.3
for every graded cell, since the real rounds run the lanes' ATOM, and costs a 33-file
NVFP4 port for M3.1 alone (D150).

---

## Low confidence

None. Every decision rests on code, a reference or a principle. Two facts are checked
before S8's round, not decided here: the ATOM inside image `-20261213` against the S8
tree's base (D150 item 5), and which memory term carries D's 2.60M to 2.78M block
spread across ranks (D142). D150 item 6's replay is a check of a decided branch, not a
choice.

## Dependencies

No spike and no new sync issue. The lanes' engine code is not on ROCm/ATOM's main, so no
sync brings it here; the lane trees carry it (D150). External: a B0 node probe
([#2438](https://github.com/jgong5/ATOM/issues/2438)), until which every B0 value stays
assumed; V9b's runs on B0 (D152); the S8 and S7 lanes' calibration rounds and real
rounds on B0. T13 waits for the ROCm/ATOM main sync already under way (`i953-mainsync`),
which brings ROCm/ATOM#4289 and the flush override `c1e9ac1e6` here.

---

## Summary

**Deliverable.** Two graded MI455X B0 points, S8 c2560 and S7 c64, and every other item 2
cell reported by the step roofline. The general capabilities they need: a scale-up domain
over nodes, records across hosts, a pipeline boundary on an unprobed link, KV over a
fabric, acceptance by context, assumed inputs, several front ends, MegaMoE over MoRI v2
and EPLB. The MI455X-specific parts: lane trees, B0 values and the cell set.

**Scope.** D140 to D152. **Non-goals:** D153's items; an error bar on the B0 roofline;
any engine port to `feature/atomcompass_new` for item 2.

**Change per document.**

| Document | Change |
|---|---|
| `21` (new) | D140 to D153 |
| `README.md` | the component map, Part X of the reading order and the decision map name `21` |
| `05` | D24's schema gains `intra_domain`; D25 a link derate is a sweep's slope and assumed values sit beside probed fields; D26 the pair probe (D141, D146) |
| `07` | D38: `compass record` and `measure memory` across hosts (D142); the MoRIIO record, deferred (D144); front-end workers recorded (D147) |
| `08` | D45.1: item 2's metrics per client; D50: the item 2 row (D140, D152) |
| `09` | D54: local DP and TP sizes key a law recorded across hosts; EPLB fits after the rebalance (D142, D149) |
| `10` | D64: EPLB's physical experts and MoRI v2's wires; D66: the hop a group rides and the two-level bound; D69: a PP boundary with no probed carrier (D141, D143, D148, D149) |
| `14` | D84.1 acceptance by context; D87 item 1 amended for a lossless decode (D145) |
| `15` | D91: a boundary across nodes on the domain hop (D143); stage exits on the `pp_ack` chain for MoRIIO's staging ride, deferred (D144) |
| `16` | D95.3: an item 2 cell's bound commit is its lane tree at its round's snapshot (D150) |
| `17` | D101: the local sizes, MoRI v2 wires and EPLB settings are keyed conditions (D142, D148, D149) |

**Acceptance.** A1 to A5 above.

### Work breakdown

Estimates are `line_count.py` code / test lines.

| # | Task | File set | Code / test | Items | Depends on |
|---|---|---|---|---|---|
| T1 | The `intra_domain` link and the two-level bound | `compass/cost/spec/{fields,layers,machine}.py`, `compass/cost/work.py`, `compass/cost/devices/mi455x-b0.json`, tests | 350 / 400 | A3, A5 | this design |
| T2 | Assumed values and B0's files | `compass/cost/spec/fit_device.py`, `compass/cost/assumed/mi455x-b0.json`, `compass/cost/networks/mi455x-b0-ionic.json`, tests | 200 / 150 | A3 | T1 |
| T3 | A PP boundary on an unprobed link | `compass/engines/atom/runner/pp_send.py`, `compass/cost/spec/fit_device.py`, tests | 150 / 200 | A3 | T1 |
| T4 | KV over the fabric | `compass/engines/atom/kv/{transfer,fabric}.py`, `compass/engines/atom/drive/runfile.py`, `scripts/compass/deploy.sh`, tests | 200 / 250 | A3 | T1 |
| T5 | MegaMoE over MoRI v2 | `compass/engines/atom/run/modules.py`, `compass/pricing/roofline/step_roofline.py`, `compass/engines/atom/run/step_grid.py`, tests | 200 / 150 | A1, A3 | this design |
| T6 | EPLB in the roofline, keys and fits | `compass/engines/atom/run/{modules,step_grid}.py`, `compass/pricing/step/fit/steps.py`, tests | 250 / 250 | A1 | this design |
| T7 | Records across hosts | `compass/engines/atom/drive/{record,measure_memory,clock_pair}.py`, `compass/pricing/step/step_labels.py`, tests | 600 / 400 | A1 | this design |
| T8 | Keys across hosts | `compass/engines/atom/run/{__init__,step_grid}.py`, tests | 120 / 150 | A1 | T7 |
| T9 | Acceptance by context and the lossless pairing | `compass/engines/atom/runner/step_output.py`, `compass/engines/atom/run/__init__.py`, `compass/engines/atom/drive/{run,runfile}.py`, `compass/engines/atom/runner/acceptance_curve.py` (from `task-4947-accept`), `compass/tools/cli.py`, tests | 400 / 400 | A1 | this design |
| T10 | Assumed memory readings and offload provenance | `compass/cost/memory/readings.py`, `compass/engines/atom/drive/measure_memory.py`, tests | 250 / 200 | A2 | this design |
| T11 | Front-end workers refused by name in `--check` and run | `compass/engines/atom/drive/{run,serve}.py`, tests | 40 / 60 | A3 | this design |
| T12 | Front-end workers run and recorded | `compass/engines/atom/drive/{record,serve}.py`, `compass/engines/atom/run/__init__.py`, the worker hooks, tests | 600 / 300 | A1 | T11 |
| T13 | The idle flush: priced to the held forward's device end, stamped by the recorder, its peer wait cut in DP-attention fits | `compass/engines/atom/runner/{overrides,step_output}.py`, `tests/compass/sync_sites.json`, `compass/engines/atom/parity/__init__.py`, `compass/pricing/step/fit/host.py` (the flush's host time from the stamp), tests | 160 / 220 | A1 | the `i953-mainsync` landing (`c1e9ac1e6`) |

T1 to T6 and T10 to T11 serve the reported cells and run in parallel; T7, T8, T9, T12 and T13
serve S8's graded point. The MoRIIO record and transfer slots (D144 item 4) and the pair
probe (D141 item 5) wait for their triggers. Each finding in D153 is its own issue.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D140 | Item 2 grades S8 c2560 (MLPerf Endpoints) and S7 c64 (AgentX) by `08` D45.1 on each client's metrics, three rounds at the round's snapshot; every other cell is reported by the roofline; no error bar on the B0 roofline. | 2026-12-17 (#5002) |
| D141 | An optional `interconnect.intra_domain` link; a group rides `intra_node` inside a node, the two-level bound as whole nodes, `intra_domain` when it straddles; strided groups across nodes refuse; a derate is a sweep's slope and the latency the one-way latency; `measure device --peer` with #2438. | 2026-12-17 (#5002) |
| D142 | `compass record` and `measure memory` across hosts behind `COMPASS_MULTIHOST=1`, one platform, clock pairs every 60 s, ungathered records refused; local DP and TP sizes keyed below the group. | 2026-12-17 (#5002) |
| D143 | A pipeline boundary with no probed carrier prices as a transfer on its link; no carried carrier constants. | 2026-12-17 (#5002) |
| D144 | `kv_link: intra_domain` by `--kv-over-fabric`; Mooncake-only features refuse under it; the MoRIIO record and transfer slots deferred to a graded MoRIIO cell. | 2026-12-17 (#5002) |
| D145 | Acceptance by context band through `--acceptance-curve`, the forced flag kept; a lossless graded decode pairs through its record's measured curve, amending `14` D87 item 1. | 2026-12-17 (#5002) |
| D146 | Non-Compass measurements enter as assumed inputs through sourced values files; memory readings from the graded stack; host laws never carried. | 2026-12-17 (#5002) |
| D147 | Several front ends run as ATOM's hub and K workers, recorded and simulated; refused by name until built. | 2026-12-17 (#5002) |
| D148 | MegaMoE over MoRI v2 classified from its wire settings, which key a law apart. | 2026-12-17 (#5002) |
| D149 | EPLB priced as uniform routing over physical experts; laws fitted after the one rebalance; EPLB settings keyed. | 2026-12-17 (#5002) |
| D150 | One lane tree per lane at its round's snapshot, Compass code flowing one way; engine paths from the lane trees; ROCm/ATOM#4289's idle flush is the run's own wait: DP-attention fits cut it at the collective, the run prices it to the held forward's device end, the recorder stamps it. | 2026-12-17 (#5002) |
| D151 | B0's datasheet `intra_domain` rate, sourced assumed values, and S8's NIC network file. | 2026-12-17 (#5002) |
| D152 | The item 2 cells registered in `08` D50 from the lanes' scripts, each with what it still needs. | 2026-12-17 (#5002) |
| D153 | What is dropped and where each item went. | 2026-12-17 (#5002) |
