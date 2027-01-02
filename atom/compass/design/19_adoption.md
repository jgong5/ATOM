# ATOM Compass — Design Topic 19: Adoption, a User's Configuration Space Searched

**Status:** drafted 2026-11-13 by an AI assistant from the decisions of the design issue
[#3355](https://github.com/jgong5/ATOM/issues/3355), which the owner took from 2026-11-10
to 2026-11-13, and the owner's rulings on its design PR #3363
([first](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6845852318),
[second](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6851839086),
[third](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6854911957),
[fourth](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6857982216),
[fifth](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6869501859),
[sixth](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6871001927)). Its code tasks are cut from *Summary* by
[#3355's plan](https://github.com/jgong5/ATOM/issues/3355#issuecomment-6878189760).

**Depends on:** `01` (D6.2), `07` (the store, D37, D119), `08` (D44, D45, D45.1, D50, D50.1),
`13` (D78, D79, D80, D81), `16` (D95.1), the M3-Agentic stage's `03` D13.1, `06` D35.1 and `14`
D87.1, and, for D139, `20` (D129, D138), for D140, D140.1 and D140.2, `20` D138, and for D140.1, `10` D67.1.

| Touches | How | Decision |
|---|---|---|
| `13` D79: precedence has no level but CLI and artifact, and no Compass config file | not amended: the space file is the search's input, as traces are a client's, not the config file D79 rejects, as the [sixth ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6871001927) settles | D110 |
| `13` D80: `run`'s flags | `--lmcache FILE` and `--lmcache-offload FILE`, the run file's `lmcache` and `lmcache_offload` entries | D110 |
| `13` D80: no command starts the client or takes a workload | `compass advice` does both | D109 |
| `13` D80: a prefill or decode `run` refuses without `--join` | not under `--check`, which resolves the side as `deploy.sh` does | D109 |
| `13` D80: what `run --check` lists | a step linear law's scheduled decode rungs with no vector, too | D112 |
| `13` D80: what `run`, `record` and `deploy.sh` leave | each run's per-request split and `report.html`, and a simulated run's `prometheus.html`, written as it ends by `client.sh --stop` for an instance and by `deploy.sh` for a deployment | D114, D115 |
| `08` D50: the cell matrix | a MiniMax-M3 showcase set: two configurations read from the search's result rows | D117 |
| `13` D80: what `advice` writes | the result table, each point with its SLO mark, and no recommendation | D111 |
| `13` D80: `run`'s flags and `deploy.sh`'s modes | `run --export B` and `deploy.sh B export` write a calibration's bundle; `--bundle B` checks and replays it, refusing beside it every flag it replays but the per-run ones | D122 |
| `13` D81: nothing recorded by reference | a path a run read an input at is no part of its configuration | D122 |
| `13` D78, D79: the idle and wake values, read from environment variables | held by the laws of the side they price, fitted from its records; the variables go | D122 |
| `13` D80: what `deploy.sh run` and `run --check prefill\|decode` resolve a side's laws under | the variables its instances start with, `PREFILL_ENV` or `DECODE_ENV` and `--env` over the process's | D122 |
| `07` D119: a designed calibration of a 1P1D side left open (T121) | settled: a side pair is calibrated by IRSW4's designed real 1P1D records of the pair and its fits, from `scripts/compass/pair/`, not by D119's design on one server | D123 |
| D110: `slo` required | optional in a space holding a `pd` candidate, where it reads TTFT p90 at most 5 s | D139 |
| D109: a rerun changing only the SLO simulates nothing | a space holding a `pd` candidate re-plans its later rounds and simulates what they add | D139 |
| D123: x and y searched over no range | a `pd` candidate's counts are sized, by the requirement on #4881; a listed shape stays as D123 has it | D139 |
| D110: `dimensions` required | not in a space that states `budget`, whose layouts `compass advice` generates; its `layouts` rules set the recipe's settings by layout | D140 |
| D109: `compass advice SPACE OUT` checks and simulates | `--layouts` lists a budget space's layouts and stops | D140 |
| D139: a `pd` point searched alone, at most 8 points | a budget space's pairs searched together at each concurrency, at most 12 points | D140 |
| D111: a recommendation and a runner-up over every point | none in a budget space's results, each simulated point shown with its SLO mark; none in any space's since the [Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746) (D111) | D140 |
| D140: a cell's level rounds from N* and its pivot's bracket | one walk: the estimate's three, then a level a round at the ceiling's pace while none meets, then down from the lowest meeting level; a level, a deployment or a layout's calibration skipped only by a bound whose margin was measured on the client the cell's points ran; on step linear laws each layout lacking a law paired and bounded by the roofline search's starts | D140.1 |
| D110: the space file's fields | `margins`, each a margin `bounds.MARGINS` names, widened and never narrowed | D140.1 |
| D110: one `mooncake_store` path a candidate | in a budget space, a path for each prefill world and for a prefill layout by its name | D140.2 |

---

## Scenarios

Each walks one use #3355 names through the decisions to its outcome, 11 to 14 those
#4483 and #4492 name, 15 to 19 those #4881 names, 20 to 24 those #5015 names, 25 the one #5007 names; *Summary* lists the outcomes as acceptance items. A and B are D116's
configurations, on pit2's MI355X nodes;
D117's development nodes are crsuse2-m2m-v3-005 and -013.

### 1. A search, from the space file to the result table

```
 a space file (D110), by hand or by an agent following the guide (D108);
 the two templates are space files in scripts/compass/spaces/, never a default
   |
   v
 compass advice SPACE OUT (D109)
   1 check     expand into candidates and points (D110); give each a state from
               the reuse check (D112), run --check and a start with no traffic
               (scenario 2)
   2 simulate  each searchable point on a fresh server: compass run, or deploy.sh
               run on 1P1D (scenario 5), one client.sh run; no step roofline
               unless SPACE names it the backend; a finished point skipped
   3 results   each point's metrics from its client export (D111): the frontier,
               the result table, a row per point with its SLO mark (met, or each
               bound missed with its value) and its extrapolated share (D112);
               dashboard.html (D115): the frontier, the table, no ring
   |
   v
 OUT: dashboard.html, the result table, runs/<config>-c<n>/; no recommendation,
 runner-up or their text: the user chooses among the rows
   a point with a refusal: a grey coverage report, out of the frontier (D111)
   a point not simulated: its row with its state and reason, and the command
     that makes what it lacks
   a changed SLO in SPACE: step 3 again, each mark anew, nothing simulated (D109)
```

### 2. A candidate the store cannot serve yet

```
 step 1's state (D109): per candidate, and per point for its readings
   searchable ......... simulated in step 2
   missing a law ...... the calibrate.sh command of its record list, every
                        argument and the expected time (D113); on a P/D
                        side scenario 12's command (D123)
                        -> started by the user on the target machine type, in
                           the background (D108): it publishes into STORE and
                           appends each step to its status file
                        -> compass advice again: calibrating, then searchable
   calibrating ........ its status file's progress; compass advice again later
   missing readings ... one point: the compass measure memory command that
                        run --check prints for it (D113)
                        -> compass advice again: searchable
   refused ............ ATOM's or Compass's refusal verbatim, never simulated:
                        another tree or a law at the head past the 5% gate
                        (D112) but a side pair's, which reports its figures
                        (D123), a flag Compass refuses
                        (--disagg-constrained under RapidServe)
```

### 3. The reuse check's verdicts

```
 the ATOM digest of the tree atom resolves under, against the head's: the
   digest of the integration branch's tip as last fetched, or of the commit
   SPACE freezes (D110), computed where the check runs
     another digest -> refused, both digests named (requirement 1)
     the head's     -> each input by its key (07 D41), its ATOM digest
                       against the tree's (D112)

 the candidate's law, before the search      verdict
   none at its key                           calibrate
   a store entry at another digest           calibrate, or in development
                                             checked in re-keyed
   re-keyed past a change moving costs (2)   calibrate
   IRSW4's set re-keyed into a store of its
     own (2, D123), its records at another
     digest: its store's pairs/ entry
       names it and the passed check         on to (3)
       names it not                          calibrate: scenario 12's command
   a scheduled decode rung with no vector (3)
                                             calibrate, the rungs listed
   a 08 D47 figure past 5% (4)
     on a side pair's law, its store's
       pairs/ entry naming it (D123)         reuse, each figure reported
     else, the law's records at the
       head's digest                         refused, the figure named
     else, re-keyed from an older tree       calibrate
   a P/D prefill side's host laws with no
     relay term (5)                          calibrate: the side pair's
                                             calibration (D123)
   otherwise                                 reuse
 each point's readings
   none at its key, or another digest        measure
   otherwise                                 reuse
 each point, after the search
   steps outside a vector's hull (3)         extrapolated, never refused;
                                             its share reported
```

### 4. A recalibration and the configurations that borrow its law

```
 the reuse check: MiniMax-M3's TP2 law lacks a decode rung (D112, requirement 3)
   |
   v
 compass advice prints together (D113):
   calibrate.sh on TP2's old records and the missing ones  -> a new OUT, store N
   compass measure memory for TP2_LMCache, which borrows
     TP2's law (D117)                                      -> store N
   |
   v
 both done: N is the latest store holding all of TP2's and TP2_LMCache's inputs,
 so their points run on N (compass run --store N); the shared store is unchanged
```

### 5. A 1P1D candidate

```
 A, then B: one PP4 prefill beside a Mooncake Store; A's decode TP4, B's DEP4 (D116)
   check      each side by compass run --check, resolved as deploy.sh resolves it,
              with --kv-transfer-config, each under its own variables (D109); a
              law and readings per side, B's prefill side at A's keys (D112)
   calibrate  as A and B were, before D123; a candidate calibrated since takes
              scenario 12, both sides of a pair together:
              A: one calibrate.sh, each record a deploy.sh record of both sides,
              fitting both sides into one store S (D113)
              B: its prefill side named as A's calibration, which publishes its
              law and readings into S; one calibrate.sh fitting B's decode alone
              into S, its records the decode's rungs, no second law at a key
   both done  S holds A's two sides and B's decode: both searchable on S
   simulate   deploy.sh run with the Store's entry (D110): both sides, LP
              mooncake_store, the router, one client.sh run
   results    both sides' GPUs counted, each from its own engine record (D111)
   the run    its per-request split joins both sides on each request (D114)
```

### 6. With an agent

```
 the user asks an agent for a search (D108)
   -> the agent loads the compass skill, which routes a search to the
      compass-advice skill, which asks which search the user wants (listed
      configurations, the best within a GPU count, or the best with no limit)
      and takes it through the guide in order (D108)
   -> the agent fills SPACE from what the user asks for, a recipe or the
      user's real-run arguments, following the guide (D110)
   -> compass advice SPACE OUT: each state and printed command (D109)
   -> the agent shows the user each calibration's command and its GPU time
   -> on the user's yes, the agent starts it in the background and does not
      wait (D108, D113)
   -> later, or in a new session: compass advice SPACE OUT again, reading each
      status file and the store, finished points skipped
   -> the result table and dashboard.html, each point with its SLO mark, with
      no judgement of the agent's: the user chooses among listed
      configurations, and a budget search's best found under step linear laws
      is the agent's recommendation (D108)
```

### 7. What each run writes, and the views

```
 a run stops: client.sh --stop on an instance, a deploy.sh deployment (D114, D115)
   -> its per-request split, a file of its own: queue, prefill, KV transfer,
      decode, LMCache store and load, from dp<r>.jsonl, transfers.jsonl and
      aiperf's per-request export
   -> on an op-level run, its op-family split: op.<kind> summed per step phase
   -> a simulated run's prometheus.html: CI's Prometheus report over its LPs'
      series on the simulated clock (`11` D74), or prometheus.txt saying why not
   -> report.html: the run, headline metrics, trust, both splits, its
      cell's grades.json once the cell is graded, and a link to prometheus.html
 compass advice ends -> dashboard.html: the frontier, two marks per point, each
   point's SLO mark in its row and hover text; a point opens its run's report.html
```

### 8. The showcase on MiniMax-M3

```
 MiniMax-M3's Compass features landed and #3265 passes -> the move (D117)
   the environment check on the development nodes: each arm served once
   the template: the arms kept, at every concurrency; SPACE freezes commit C
   calibration at C, step linear laws alone: TP4, TP4 with indexer CP and TP2,
     pooling the LMCache arms' records if they came up; readings per point;
     a step past the records extrapolated and its share reported; the step
     grid revisited only on the M3-Agentic stage's grades
   compass advice at C -> each point's row and its SLO mark (D111)
   the rows -> at the concurrency of the most throughput per GPU meeting the
     SLO with no refusal, that configuration and the next by the same rule
   an 08 D50 set of the two registered -> each run real three times, spaced, 3600 s
     -> each cell graded by 08 D44; the real order against the simulated one
     -> beside each grade, not gated: its 08 D45.1 verdict, and the
        M3-Agentic stage's verdict on gpu-40, as another platform
```

### 9. A calibration carried to a CPU machine

```
 the device machine: a store S holding the calibration (D122)
   compass run <run flags> --store S --export B -- <ATOM args>
   deploy.sh B export <run flags> --prefill ... --decode ... --router -- ...
   calibrate.sh's end: OUT/bundle, or the export command with what is left
     resolved as run --check resolves it, each instance under its side's
       variables (D122); refused, each by name: a lacking input with its
       command, --op-graph, --coverage, a run switch set, and --on, naming
       --kv-over-network and the side's variables
     a decode rung with no vector: printed and carried
     a law fitted before the idle and wake terms (D122):
       DP 2 or more, no vector at the idle dummy's rung, no idle term -> stale
       an offloading DP member's host laws with no wake term          -> stale
       each named with its refit on its own records, CPU only
     B/store/          each entry the run reads, copied whole
     B/inputs/         each file it names outside the tree
     B/manifest.json   the command whole, a path in the tree as {tree}/...,
                       its environment, each digest, run.configuration per key
   |
   v  the user's own copy: tar, scp, rsync
 a CPU machine with no GPU device: the user's image, tree at the export's
 commit, model directory less weights, atomesh built from that tree
   compass run --bundle B --out D -- --model DIR    a compass run bundle
   deploy.sh D run --bundle B -- --model DIR        a deploy.sh bundle
   compass run --bundle B --check -- --model DIR    either
     the tree: an ATOM digest other than made.tree.atom -> refused, both
       digests and the export's commit, before any entry is read
     the seal: an entry or file changed, missing or unlisted -> refused
     the environment: the manifest's, the user's recorded ones gone;
       a run switch set -> refused
     the replayed command's run --check against B/store, each instance as
       deploy.sh run starts it: refused where export refuses
       another model, engine config or platform -> refused as run refuses
       a decode rung with no vector -> printed, passing
     the replay's run.configuration: a key other than the export's -> refused,
       each key named (a tree's datasheet or network file moves machine)
     a flag it replays given beside it -> refused, both values named
     --check beside --bundle: stops here, exit 0
     else the run: one configuration with its source run, at any path;
       an idle group's dummies and an offloading member's wakes priced from
       its laws' terms, no variable read

 USER_QUICKSTART's 1P1D, carried (D122); export needs no GPU
   PREFILL_ENV="GPU_MAX_HW_QUEUES=5 ATOM_NUMA_BIND=1", the prefill side's alone
   deploy.sh B export --kv-over-network <RUN> --prefill -- <PREFILL>
       --decode -- <DECODE> --router -- <router args>            no --on
     prefill resolved under the process's and PREFILL_ENV, decode under the
       process's: each its own committed law, as the --on prefix gave
     decode: no vector at rungs 32 up and eager -> printed, carried
     B/store/ empty: the law files, their readings, the platform copy, the
       datasheet and the network file are the tree's, run as {tree}/...
     manifest env: PREFILL_ENV as set; process holding the exported
       AITER_BF16_FP8_MOE_BOUND and ATOM_MOE_GU_ITLV
   |
   v
 a CPU machine, the tree at the export's commit
   compass run --bundle B --check -- --model DIR
     tree, seal, environment; both sides resolved; the decode's rungs
     printed; exit 0
   deploy.sh D run --bundle B -- --model DIR -> the configuration --on gave
```

### 10. A deployment's sides under their own variables

```
 an instance starts under (D122): its command's environment, deploy.sh's or
 an --on prefix's, with compass_env's defaults; then PREFILL_ENV or
 DECODE_ENV; then its own --env
   compass run --check prefill -- <PREFILL>    PREFILL_ENV over the process's
   compass run --check decode -- <DECODE>      DECODE_ENV over the process's
     an instance's own --env: unseen; export and the bundle's check read it
   deploy.sh OUT run <flags> --prefill [--env ...] -- ... --decode ... --router -- ...
     each instance's variables -> its pick of the host laws' hops and ingress
       a side's picks alike  -> the side's hops in the run file
       two instances differ  -> refused before any server, naming both
                                instances and the field
     each instance started under its variables -> its own laws in-process
 compass advice, a 1P1D point (D109)
   deploy.sh runs under compass advice's environment, neither side's, but
     each side's KV setting (check.KV_EXTRAS, #4527): the prefill's
     PREFILL_KV_EXTRA and the decode's DECODE_KV_EXTRA, which the script
     reads from its own environment alone into that side's kv config
   --prefill --env K=V ...  the prefill block's variables
   --decode --env K=V ...   the decode block's: --env adds a variable and
                            unsets none, so the decode inherits none of the
                            prefill's
   SPACE names a network -> --kv-over-network --network NET; no --on
```

### 11. An xPyD search: cell X's shapes at c = 512

```
 SPACE (D110, D123): cell X's recipe (#4311), P -tp 2 with DP attention and EP, D -tp 4
 with DP attention, each side in common; one dimension, shape: 4p4d, 5p4d, 4p3d, each
 {"deployment": "<x>p<y>d", "topology": its placement's file}; c = 512; no router field;
 the Store's entry; calibration_config dsv41; store: IRSW4's laws re-keyed to the head,
 holding their pairs/ entry once one real hi c307:900 record checks them (scenario 13)
   |
   v
 compass advice SPACE OUT
   expand    three candidates; every prefill instance takes the prefill block, every
             decode instance the decode block; a per_concurrency -> refused by name
   check     one prefill and one decode instance judged (D112): the same keys at every
             shape, so one verdict pair for all three
               both laws at the head's key -> searchable
               a side without one          -> missing a law: scenario 12's command,
                                              printed once for the side pair
             a start with no traffic: deploy.sh run, x --prefill and y --decode, the
             router as LP router (ATOMESH built from this tree), Compass's router flags
             and atomesh's default policy; LP mooncake_store from prefill instance 0;
             the pair's pair.json switches, COMPASS_TOPOLOGY the shape's file
   simulate  each point as its start, one client.sh run at c = 512; as many points at
             once as the CPUs hold the widest point's ranks, every instance counted
   results   GPUs over prefill<k>/ and decode<k>/: 24, 26, 20
             rows: shape; router: Compass's flags, cache_aware by default;
             prefill share C/x 128, 102.4, 128 and decode share C/y 128, 128, 170.7,
             each beside its side's covered load
   |
   v
 OUT: the frontier, each shape's row with its SLO mark, dashboard.html; the
 4p4d point's client metrics equal a hand-run deploy.sh run of its command
```

### 12. A P/D side pair calibrated by IRSW4's records

```
 a P/D candidate's side whose law verdict is calibrate (D112), or a prefill side whose
 host laws hold no relay term (D112, requirement 5)
   -> compass advice prints, once per side pair, and runs nothing (D108, D123):
        PREFILL_GPU, DECODE_GPU, PREFILL_ARGS, DECODE_ARGS, PREFILL_ENV, DECODE_ENV
        as the check resolved each side's key, ROUTER_ARGS, MODEL, TRACES, STORE
        scripts/compass/pair/calibrate.sh OUT/cal/<pair> CONFIG
      or why no command serves: SPACE names no calibration_config; the config's
      architecture is not the model's; both sides' cards pass one node
   the user starts it on a node of the target type under a lease, in the background,
   STORE_RESET naming the command that empties the node's Store
     readings   each side's compass measure memory, under its connector
     designs    design.py: the segments, sized from each side's arguments
     records    cal, hi, caladdps, addp: each a deploy.sh record of the pair, a warm
                run, its points one client.sh run each, drained between, the Store
                emptied before each, each point's JIT gate, the record's check
     fits       fit.sh: both sides' step and host laws into STORE, the prefill
                side's host laws with relay, from prefill/ beside decode/
     params     admit, aps and P wake, from the records -> OUT/params/
     pair.json  the laws' tokens, the run switches, the params by path, each side's
                covered load -> STORE's pairs/
     each step appended to OUT/status
   |
   v
 compass advice again: calibrating, with status's progress; then both sides at their
 keys in STORE -> searchable at every shape over the pair, each point under pair.json's
 switches and its shape's topology, its shares beside pair.json's covered load
```

### 13. Cell X's side pair re-keyed and checked: the reproduction

```
 IRSW4's v2gA_h0bsq_r3kpsC, readable in LLM-Booster#799's package on g08
   |
   v
 1 re-key, CPU    rekey.py with #4480's HOST_TERMS -> store R of its own: the tokens at
                  the head's ATOM digest, their records' digest IRSW4's, no pairs/ entry,
                  so the reuse check reads calibrate (D112, requirement 2)
                  the one departure from "no refit", which the Ruling on #4492 of
                  2026-12-08 07:33Z allows: STEP_TERMS gives the prefill step
                  law, which the head refuses without it (#4518, #4380), idle_group_s,
                  0.0045 s, from compass fit steps run from the head on IRSW4's prefill
                  records into a scratch store; no coefficient refitted, the decode law
                  untouched
   |
   v
 2 check, GPU     record.sh OUT dsv41.json check under a whole-node lease, about
                  1 node-hour: cell X's 1P1D on one node, hi's c307:900 point alone at
                  seed 117, warm-up 10 a lane, Store at 307 units
                  replay: deploy.sh run of the record's command on R, canonical order,
                  IRSW4's 1P switches, the 1P1D layout's topology file
                  both client exports over the 900 graded seconds, warm-up left out:
                  condition 1, the record against IRSW4's own hi c307:900: median TPOT,
                  median TTFT and output throughput each within 5%
                  condition 2, the replay against the record: TTFT p90 within 7.1%
                  either side (IRSW4's own hi c307 replay, -7.1%); TTFT p50, TPOT p50
                  and p90 and throughput per GPU reported
   |
   +-- 3 both      rekey.py writes R's pairs/ entry: the tokens, IRSW4's 2P2D switches
   |               with the shipped params, IRSW4's covered load, the re-key and the
   |               check -> cell X's space names R as its store -> every shape
   |               searchable on R (scenario 11)
   |
   +-- 3 either fails  no pairs/ entry; R's laws read calibrate -> scenario 12's command
                   re-records IRSW4's four records, about 4.5 node-hours, and fits them
```

### 14. M3's case: cell X's 4P4D on IRSW4's re-keyed laws, CPU only

```
 a script of the case's own, on the functional-test node's CPU, no deferred task:
   copy        IRSW4's v2gA_h0bsq_r3kpsC from LLM-Booster#799's package to scratch
   term        fit_steps.sh OUT HEAD COMPASS_FIT_COPY_CONTENTION=load, from the
               head's tree on IRSW4's cal and hi prefill records, STORE a scratch
               copy -> its law's idle_group_s, nothing else taken
               -> written into the copied prefill step entry's params
   re-key      scripts/compass/fit/dsv41_irsw4/rekey.py with #4480's HOST_TERMS
               -> store R at the head's key, the prefill step law with the term
   pairs/      R's entry naming the four re-keyed tokens, as the reuse task reads it
   space       cell X's space file with its 4p4d value alone, store R; a 4P4D
               topology file placed by r8's rule
   |
   v
 compass advice SPACE OUT, its environment holding IRSW4's 2P2D switches with the
 shipped params and COMPASS_TOPOLOGY, which deploy.sh and client.sh inherit
   check      both sides reuse: the prefill law's fold figures reported (D112,
              requirement 4, a pair's law), its idle term holding it at DP 2
   simulate   4p4d at c = 512, 900 s, under those switches
   |
   v
 deploy.sh run of the command the point's record names, by hand, at the same commit
 and environment -> its client metrics equal the point's (item 22)
```

### 15. A sized search: MiniMax-M3.1-Flash at c = 256

```
 SPACE (D110, D139): backend step_roofline; workload agentx, c = 256; no slo, so
 TTFT p90 <= 5 s; one value {"deployment": "pd"}: prefill PP4 TP1, decode TP4 with
 indexer CP, as the recipe the verification ran (roof4/bin/env_m31.sh), the decode's
 kv_transfer_config pd_admission 0.15 with 512 reserved tokens; the Store's entry;
 machine.network roof4/m31/link.json; no router field: cache_aware, threshold 0.3
   |
   v
 compass advice SPACE OUT
   expand    one pd candidate; its point at c = 256 holds no counts
   lanes     __main__ replays the space's traces at c = 256 (replay.py), before
             any start: Z, the mean OSL and ISL, the mean first-turn prompt; it
             writes the candidate's probe file into OUT, the designed steps, and
             names it in the candidate's size_probe (candidates.json)
   check     one instance a side judged (D112, D123); the point's one start, 1P1D,
             no traffic, under COMPASS_SIZE_PROBE = that file (check.serving): each
             rank writes its pool record (P 11.46M tokens, D 12.33M, 256 slots) and
             prices its side's designed steps through the backend its run installed
   size      size_inputs.py reads the start's records: each input with its source
             (sizing.json); the replay's caches at the records' capacities: the hit
             per P count; deployments by GPUs, each check over its bound:
                          load    WS    slots   KV   admission   binds       call
               3P1D, 16   1.21  1.10   0.30  0.94   0.40 (1.04)  load        unstable
               4P1D, 20   0.60  0.79   0.30  0.89   0.31 (0.89)  KV          stable
               4P2D, 24   0.67  0.79   0.11  0.31   0.12 (0.31)  working set stable
             N* = 20 GPUs: 4P1D, the one stable deployment at 20
             round 1: 4P1D; 3P1D (4P0D does not exist); 5P1D, 4P2D
   simulate  the four points (each about 5 h of CPU)
   size      the pivot: the smallest of them meeting the SLO with no refusal, in
             N*'s order; 4P1D missed in the verification (TTFT p90 29 s); with
             4P2D meeting, the pivot is 4P2D, ahead of 5P1D at 24 GPUs on fewer
             prefill instances, and among the largest:
             round 2: 3P2D (its bracket), 5P2D, 4P3D (the search's one step up)
             -> 7 points
   simulate, results (D111)
   size      3P2D misses: 4P2D stays the pivot, bracketed; round 3 adds nothing
   |
   v
 the point's lines, on that branch (stated outcomes; <row> is the point's result row
 as D111's table shows it, <t> its TTFT p90):
   c = 256; SLO TTFT p90 <= 5 s; N* = 20 GPUs; every judged deployment's checks,
     the one that binds and its call; each input's value and source
   round 1, N*'s stable deployment, its one-smaller and its one-larger
     4P1D, 20 GPUs, KV 0.89 binds          <row>; SLO missed: TTFT p90 <t> s over 5 s
     3P1D, 16 GPUs, load 1.21 binds        <row>; SLO missed: TTFT p90 <t> s over 5 s
     5P1D, 24 GPUs                         <row>; its SLO mark
     4P2D, 24 GPUs, working set 0.79 binds <row>; SLO met
   round 2, 4P2D's bracket and the search's one step up
     3P2D, 20 GPUs                         <row>; SLO missed: TTFT p90 <t> s over 5 s
     5P2D, 28 GPUs; 4P3D, 28 GPUs          each <row> and its SLO mark
   the smallest simulated deployment meeting the SLO: 4P2D, 24 GPUs, bracketed by
     3P2D and 4P1D missing it; not at the top edge
   the walk ends: the next round adds nothing; 7 points of 8
 no recommendation, runner-up or answer; D111's table holds the seven rows
```

The values are the requirement's rules on the prototype's inputs for this pair: mu_P
185K computed tokens a second, its fitted ITL, Z 17.72 s, the hit 78.2% at 3P and
84.7% at 4P; the admission hold prices the transfer at `link.json`'s derated
8.23 GB/s a stage rank, the four ranks at once, in parentheses one at a time
([the computation, every deployment to 28 GPUs](https://github.com/jgong5/ATOM/issues/4882#issuecomment-7723183271)). The prototype's own
admission values, at the 5.8 GB/s m31_V41_c256 measured, are 1.41, 1.22 and 0.41:
there 4P1D binds on admission and N* is 24 GPUs, 4P2D (*Low confidence*). The Store
counts at no P count: its entry's 9.85M usable tokens are far below the working set of the
256 sessions it would serve, about 38M tokens. The inputs task prices mu_P and the
ITL at the start and states them beside these.

### 16. The backtest: the estimate against the grid points

```
 python -m atom.compass.advice.size --backtest roof4/summary dsv41roof/summary
     --points scripts/compass/backtest_points.json --store GRID TASK ... --out OUT
   each summary row  ->  its configuration
     roof4: results/<tag>/run.json's deploy.sh command (each side's arguments,
            the router's, the network, the store, the Store entry and the
            lmcache_offload entry as it ran) under the variables env_<model>.sh
            exports, and where that script defines role_env (Kimi-K3's), each
            side's as sim_<model>.sh exports them (scenario 25)
     DeepSeek-V4.1: its layout and envR.sh beside the summary
   each distinct shape pair  ->  the replay's lanes and probe file first, then a
                                 1P1D start under it, size_inputs.py's own through
                                 check.serving and check.launched: its pool records
                                 and prices (D139's inputs)
   each point  ->  the estimate at its counts and concurrency: stable or not
   label  ->  the summary's TTFT p90 <= 5 s
   |
   v
 points called right / 140 (A1: at least 133); (model, concurrency) groups whose
 smallest stable GPU count matches / 26 (at least 25); each wrong point with its
 checks; the rows not counted
```

The points counted are those `backtest_points.json` lists: the grid points of
GLM-5.3-Flash, MiniMax-M3.1-Flash, Kimi-K3's cases K1 to K3 and DeepSeek-V4.1, each pair
started at the integration tip; Qwen3.8-Flash-Next's are out, ATOM refusing its P/D at
the tip, and so is Kimi-K3's case K4, another shape pair with no tier, as the
requirement's A1 counts them ([Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859)).

### 17. A shape without an input

```
 SPACE: a pd candidate whose prefill shape holds a module the step roofline leaves
 unclassified (backend step_roofline)
   |
   v
 compass advice SPACE OUT
   check  the prefill side's ROOFLINE verdict refused, with the line compass run
          --check --step-roofline prints; sizing would lack mu_P, so the candidate
          is refused: "prefill side <its arguments>: no step price: <that line>"
   size, simulate   nothing for it; other candidates go on
   |
   v
 results: the candidate out of the search with its refusal (D111)
```

Each other input refuses the same way, naming the side, its arguments and the input:
no traces with `hash_ids`, a start that wrote no pool record, a designed step a law
refuses, speculative decoding with no stated acceptance length, `pd_admission` with
no network, a tier with no capacity, a pipelined prefill's `lmcache_offload` tier, a
router policy the replay does not model.

### 18. A space that lists its counts

```
 SPACE: every candidate single or <x>p<y>d, as before D139
   |
   v
 compass advice SPACE OUT: expand, check, simulate, results as D109 to D111 and D123;
 slo required; no start for sizing, no sizing.json; a rerun changing only the SLO
 simulates nothing
```

### 19. Two prefill shapes at two concurrencies

```
 SPACE: GLM-5.3-Flash, workload agentx, c = 64 and 128; common: deployment pd and
 the decode TP4 block; one dimension, prefill: tp4 {"prefill": TP4's block} and tp8
 {"prefill": TP8's block}
   |
   v
 compass advice SPACE OUT
   expand    two pd candidates, tp4 and tp8, each one shape pair; four pd points,
             each pair at c = 64 and at c = 128, none holding counts
   lanes     __main__ replays the traces at c = 64 and 128, before any start; each
             candidate's probe file holds its designed steps for both concurrencies
   check     each candidate judged one instance a side; one 1P1D start a candidate,
             under its probe, serving both its concurrencies, since no argument
             varies with them
   size      each pd point apart, from its candidate's start records: its own
             estimate, N* and rounds, at most 8 points
             a pd point, its planned points named <candidate>-<x>p<y>d-c<n>
   simulate  every planned point, as any P/D point
   results   per pd point, its lines: N*, its rounds, each simulated deployment
             with its SLO mark, and the smallest meeting the SLO with its bracket
             and edge, or that none meets; D111's table, a row per simulated point
   |
   v
 four sized searches shown, one per prefill shape and concurrency, and one table;
 none recommended
```

### 20. A budget search: DeepSeek-V4.1-Flash, 12 GPUs, c = 256

```
 SPACE (D110, D140): DeepSeek-V4.1-Flash on pit2's MI355X, backend step_roofline;
 workload agentx, c = 256; no slo, so TTFT p90 <= 5 s; budget {"gpus": 12,
 "nodes": 2}; common: each side's block of the recipe as the grid ran it
 (dsv41roof/envR.sh), the router cache_aware at threshold 1.0, the Store's entry;
 layouts: the rules the grid's arguments differ by (a DEP side's mega MoE and
 all2all, its redundant experts by width; D TP8's 64 sequences, 0.65 utilization
 and standard MoE; each side's variables), the speculative words under "mtp": true
   |
   v
 compass advice SPACE OUT
   phase one  each side's layouts within one node (8 GPUs) and 11 GPUs (the budget
              less one for the other side), TP and PCP each 1, 2, 4 or 8, PP 1 to
              8, each once with the speculative words, judged once by the check:
                ATOM refuses its arguments           refused, with ATOM's line
                ATOM resolves it as another layout   the same as that one
                no readings at its key               lacking readings, with its
                                                     compass measure memory command
                readings at its key, classified      searchable
              searchable, with the speculative words: P DEP2, P DEP4, D DEP4 (the
              store's readings hold the recipe's draft); D DEP8 and D TP8 not at
              the tip, their readings taken before #4674 keyed engine_config.mono
              (D139, The backtest), until #5006's task measures them again
   phase two  the pairs whose 1P1D fits 12 GPUs: DEP2-DEP4-mtp (6 GPUs) and
              DEP4-DEP4-mtp (8); after #5006's task also P DEP2 and P DEP4 with D
              DEP8 and D TP8 (10, 12); each a pd candidate: the replay's lanes, its
              probe, its one 1P1D start, which judges the pair too (D139)
   cell       every deployment of each pair placed on two nodes within 12 GPUs, judged;
              levels 6, 8, 10, 12; N* = 6 GPUs
              round 1: 1P1D P DEP2 + D DEP4, the one stable deployment at 6
   simulate, results (D111): each point's row and its SLO mark
              it meets the SLO: no bracket, as its pair has no smaller deployment,
                and no level above it: 1 point
              it misses: round 2, level 8: 1P1D P DEP4 + D DEP4 (load 0.37 of its
                bound) and 2P1D P DEP2 + D DEP4 (0.38), equal in estimated
                throughput; once one meets, the pivot's bracket is round 1's
                point or does not exist: 3 points
              both miss: level 10 next, at most three, then level 12
   |
   v
 the cell's lines, on the branch where round 2's 2P1D alone meets the SLO (stated
 outcomes; <row> is the point's result row as D111's table shows it, <t> its TTFT p90):
   c = 256 within 12 GPUs on 2 nodes; SLO TTFT p90 <= 5 s; levels 6, 8, 10, 12
   simulated, in the order the rounds ran them:
     round 1, N*'s stable deployment
       1P1D P DEP2 + D DEP4 (DEP2-DEP4-mtp-1p1d-c256), 6 of 12 GPUs, node 0
         load 0.76 binds, working set 0.16, slots 0.14, KV 0.02
         <row>; SLO missed: TTFT p90 <t> s over 5 s
     round 2, level 8, no simulated point meeting the SLO
       1P1D P DEP4 + D DEP4 (DEP4-DEP4-mtp-1p1d-c256), 8 of 12 GPUs, node 0
         load 0.37 binds, working set 0.07, slots 0.14, KV 0.02
         <row>; SLO missed: TTFT p90 <t> s over 5 s
       2P1D P DEP2 + D DEP4 (DEP2-DEP4-mtp-2p1d-c256), 8 of 12 GPUs, node 0
         load 0.38 binds, working set 0.12, slots 0.14, KV 0.02
         <row>; SLO met
     the walk ends: the next round adds nothing
   not simulated, each with why: every 10- and 12-GPU row of the table below, a
     smaller level's point meeting the SLO
   each pair's inputs, each value with its source (D139): mu_P and ITL from its
     start's step prices, KV tokens and slots from its pool records, Z, the means
     and the hits from the replay, the router and the Store from the recipe
   last, the one meeting the SLO with the most throughput per GPU: 2P1D P DEP2 +
     D DEP4 (DEP2-DEP4-mtp-2p1d-c256), 8 of 12 GPUs, its throughput per GPU, <t>
   no answer, recommendation or runner-up by name; in D111's table these three rows
     with their SLO marks, none recommended
```

The rows are the requirement's rules on the prototype's inputs for these pairs (estimator
v6.2, as scenario 15's; rerun in `scratch/5016/proto`), each check's value over its bound,
with the estimated throughput per GPU, input and output tokens a second, and beside them
the grid's points at c = 256 (`/share_nfs/xingjche/dsv41roof/summary`). The prototype's
inputs state no decode admission for this recipe.

| Deployment | GPUs | load | working set | slots | KV | binds | Estimated, K a GPU | Grid: TTFT p90, K a GPU |
|---|---|---|---|---|---|---|---|---|
| 1P1D P DEP2 + D DEP4 | 6 | 0.76 | 0.16 | 0.14 | 0.02 | load | 272.4 | not run |
| 1P1D P DEP4 + D DEP4 | 8 | 0.37 | 0.07 | 0.14 | 0.02 | load | 204.3 | 0.63 s, 225.9 |
| 2P1D P DEP2 + D DEP4 | 8 | 0.38 | 0.12 | 0.14 | 0.02 | load | 204.3 | not run |
| 1P1D P DEP2 + D DEP8 | 10 | 0.88 | 0.16 | 0.04 | 0.01 | load | 189.6 | 1.12 s, 192.4 |
| 1P1D P DEP2 + D TP8 | 10 | 0.85 | 0.16 | 0.73 | 0.09 | load | 183.2 | 1.30 s, 186.4 |
| 1P2D P DEP2 + D DEP4 | 10 | 0.84 | 0.16 | 0.05 | 0.01 | load | 180.2 | not run |
| 3P1D P DEP2 + D DEP4 | 10 | 0.25 | 0.10 | 0.14 | 0.02 | load | 163.4 | not run |
| 1P1D P DEP4 + D DEP8 | 12 | 0.43 | 0.07 | 0.04 | 0.01 | load | 158.0 | 0.60 s, 161.6 |
| 2P1D P DEP2 + D DEP8 | 12 | 0.44 | 0.12 | 0.04 | 0.01 | load | 158.0 | 0.55 s, 161.7 |
| 1P1D P DEP4 + D TP8 | 12 | 0.42 | 0.07 | 0.73 | 0.09 | slots | 152.7 | 0.74 s, 156.1 |
| 2P1D P DEP2 + D TP8 | 12 | 0.43 | 0.12 | 0.73 | 0.09 | slots | 152.7 | not run |
| 1P2D P DEP4 + D DEP4 | 12 | 0.41 | 0.07 | 0.05 | 0.01 | load | 150.2 | 0.61 s, 153.2 |
| 2P2D P DEP2 + D DEP4 | 12 | 0.42 | 0.12 | 0.05 | 0.01 | load | 150.2 | 0.55 s, 153.7 |
| 2P1D P DEP4 + D DEP4 | 12 | 0.19 | 0.05 | 0.14 | 0.02 | load | 136.2 | not run |
| 4P1D P DEP2 + D DEP4 | 12 | 0.19 | 0.08 | 0.14 | 0.02 | load | 136.2 | not run |

The grid's five 12-GPU layouts all met the SLO, the best P DEP2 + D DEP8 at 161.7K, so
A2's bar is 98% of it, 158.5K, and every deployment below 12 GPUs estimates more. The estimate
calls each row stable, as the grid's points were, and orders the 12-GPU rows as the grid
did. The 6-GPU deployment never ran in the grid: whether it meets the SLO is the acceptance
run's to show. Without #5006's task the levels are 6, 8, 10 (1P2D and 3P1D P DEP2 + D
DEP4) and 12, and the walk is the same up to level 10.

### 21. The layout listing: MiniMax-M3.1-Flash, 8 GPUs

```
 SPACE: MiniMax-M3.1-Flash on pit2's MI355X, budget {"gpus": 8, "nodes": 1};
 common and layouts: the recipe as the grid ran it (roof4/bin/env_m31.sh): P eager,
 128 sequences, 8192 batched tokens, its layer partition at PP4; D at 256 sequences
 under TP, 64 and the MoRI heap under DEP; the speculative words under "mtp": true
   |
   v
 compass advice SPACE OUT --layouts
   phase one alone: each side's layouts up to 7 GPUs, TP, PP and PCP each 1, 2 or
   4, each once with the speculative words, each judged once
   |
   v
 layouts.json and its lines, each side's layouts by state:
   searchable        with the speculative words: P TP1.PP4; D TP4.ICP, D DEP4
                     (the store's readings)
   lacking readings  D TP4, the grid's D TP4 points having all run indexer CP
                     (env_m31.sh, case_of); each other layout ATOM accepts; each
                     with its compass measure memory command
   the same as       D DEP4.ICP as D DEP4, D TP2.ICP as D TP2: ATOM turns indexer CP
                     off under DP attention and at a TP other than the KV heads
                     (atom/config.py::indexer_cp_unsupported_reason)
   refused           each with ATOM's line or the roofline's
 the rule for an instance wider than a node, once; no start, no simulation
```

### 22. None within the budget: MiniMax-M3.1-Flash, 12 GPUs, c = 256

```
 SPACE: scenario 21's, budget {"gpus": 12, "nodes": 2}, c = 256
   |
   v
 compass advice SPACE OUT
   phase one, phase two   the pairs TP1.PP4-TP4.ICP-mtp and TP1.PP4-DEP4-mtp
   cell   every deployment within 12 GPUs unstable, the prefill load binding:
            1P1D (8)   TP4.ICP 14.79   DEP4 14.87
            2P1D (12)  TP4.ICP 3.40    DEP4 3.41
            1P2D (12)  TP4.ICP 16.42   DEP4 16.26
          no level; round 1, the frontier's three nearest: 2P1D with D TP4.ICP
          (3.40) and with D DEP4 (3.41), 1P1D with D TP4.ICP (14.79); both
          1P2D beaten by the 1P1D (147.6K and 146.2K a GPU estimated, against
          199.4K and 200.4K)
   simulate  three points, about 5 h of CPU each; the grid ran the first at TTFT
             p90 143 s and the third at 253 s
   |
   v
 the cell's lines, none of the three meeting (stated outcomes; <row> and <t> as in
 scenario 20):
   c = 256 within 12 GPUs on 2 nodes; SLO TTFT p90 <= 5 s; no level, no deployment
   within 12 GPUs stable
   simulated, round 1, the frontier's three nearest to stable:
     2P1D P TP1.PP4 + D TP4.ICP, 12 of 12 GPUs, on 2 nodes
       load 3.40 binds, working set 1.75, slots 0.30, KV 0.99, admission 1.73
       <row>; SLO missed: TTFT p90 <t> s over 5 s
     2P1D P TP1.PP4 + D DEP4, 12 of 12 GPUs, on 2 nodes
       load 3.41 binds, working set 1.75, slots 0.30, KV 0.86, admission 1.56
       <row>; SLO missed: TTFT p90 <t> s over 5 s
     1P1D P TP1.PP4 + D TP4.ICP, 8 of 12 GPUs, node 0
       load 14.79 binds, working set 3.43, slots 0.30, KV 0.97, admission 2.08
       <row>; SLO missed: TTFT p90 <t> s over 5 s
   the walk ends: no level left and no simulated point meeting the SLO
   not simulated, each with why: 1P1D P TP1.PP4 + D DEP4, a place after the
     frontier's three; each 1P2D, a deployment on the frontier that beats it
   each pair's inputs, each value with its source, as in scenario 20
   none of the simulated points meets the SLO: the lowest TTFT p90, <t> s, is
     <that point>'s; no answer, recommendation or runner-up
 A2 holds where no point of the cell's reference space met the SLO (the grid's three
 ran 143 to 353 s)
```

The ratios are the requirement's rules on the prototype's inputs, as scenario 20's
(`scratch/5016/proto/work/m31_c256_tput.log`); the admission ratios are the prototype's,
at its 5.8 GB/s transfer, where D139 prices the network file's (scenario 15).

The same rule at DeepSeek-V4.1-Flash's c = 1024 on 12 GPUs, where the estimate calls each
deployment within 12 GPUs unstable while the grid met the SLO on 8 and on 12 (scenario
20's inputs; `scratch/5016/proto/work/cell_c1024.log`):

| Deployment | GPUs | Binds | Ratio | Estimated, K a GPU | Frontier | Grid: TTFT p90, K a GPU |
|---|---|---|---|---|---|---|
| 3P1D P DEP2 + D DEP4 | 10 | slots | 1.03 | 475.1 | on it | not run |
| 2P1D P DEP4 + D DEP4 | 12 | slots | 1.03 | 395.9 | beaten by 3P1D | not run |
| 4P1D P DEP2 + D DEP4 | 12 | slots | 1.03 | 395.9 | beaten by 3P1D | not run |
| 1P1D P DEP4 + D DEP4 | 8 | load | 1.08 | 593.8 | on it | 3.61 s, 811.5 |
| 2P1D P DEP2 + D DEP4 | 8 | load | 1.10 | 593.8 | beaten by the row above | not run |
| 1P2D P DEP4 + D DEP4 | 12 | load | 1.30 | 476.7 | beaten by 8-GPU 1P1D | 3.65 s, 549.0 |
| 1P1D P DEP4 + D DEP8 | 12 | load | 1.45 | 529.7 | beaten by 8-GPU 1P1D | 4.02 s, 586.3 |
| 1P1D P DEP2 + D DEP4 | 6 | load | 2.20 | 791.8 | on it | not run |

Each other row within 12 GPUs is beaten by one of the three on the frontier, which round 1
takes. The grid met the SLO with the 8-GPU 1P1D at 811.5K a GPU, above A2's bar, 98% of
the 12-GPU grid's best meeting point, 574.6K; so the cell meets A2 wherever the tip's
simulation of that point meets as the grid's did, the 6-GPU one being the point A2 reads
instead only if it meets too with more throughput per GPU, which clears the bar as well.
By ratio alone the three at 1.03 would come first and the 8-GPU point fourth.

### 23. A space that lists shapes or counts

```
 SPACE: no budget; dimensions as before D140, each candidate single, <x>p<y>d or pd
   |
   v
 compass advice SPACE OUT: D109 to D111, D123 and D139 as each reads, D140 changing
 none of them for this space; no layouts.json and no cell; --layouts refused, the
 space generating no layouts
```

### 24. A2's reference: DeepSeek-V4.1-Flash, 12 GPUs

```
 REFERENCE SPACE: no budget; one dimension, a value a grid deployment at 12 GPUs
 (dsv41roof/summary): 1p1d P DEP4 + D TP8, 1p1d P DEP4 + D DEP8, 1p2d P DEP4 + D DEP4,
 2p1d P DEP2 + D DEP8, 2p2d P DEP2 + D DEP4; each side's arguments and variables those
 the budget space generates for that layout; backend step_roofline; the search's
 traces, harness, slo and concurrencies
   |
   v
 compass advice REFERENCE OUT   (D109 to D111, D123): each point checked, started and
                                simulated at the tip
   |
   v
 at each concurrency, from REFERENCE's result rows, the point with the most throughput
 per GPU among those meeting the SLO with no refusal: A2's bar is 98% of its
 throughput per GPU (at c = 256, were the tip's values the grid's, 2p1d P DEP2 + D
 DEP8's 161.7K, so 158.5K)
 beside it, from the budget space's rows of the cell's simulated points (scenario
 20), the one by the same rule, which A2 holds to the bar: on scenario 20's branch,
 2P1D P DEP2 + D DEP4
 with no reference point meeting: a simulated point of the cell meets the SLO, or the
 cell says none does
```

### 25. Kimi-K3's CPU tier: its grid pair and `kimi_V22a_c128`

```
 SPACE (D110, D139): Kimi-K3, backend step_roofline; workload agentx, c = 128; no slo;
 no router field, so cache_aware at 0.3 as kimi_V22a_c128 ran; common: deployment
 pd and "lmcache_offload": "/share_nfs/xingjche/roof4/kimi/
 lmcache_offload_k3cellA_c128fit.json", the K3 Cell A fit that run took; prefill
 TP8 DCP8 under env_kimi.sh's role_env P8 (ATOM_KV_OFFLOAD=lmcache,
 LMCACHE_MAX_LOCAL_CPU_SIZE=224, LMCACHE_CHUNK_SIZE=1024, OFFLOAD_STATE_CPU_SIZE=128
 among them); decode TP8 DCP8 under role_env D8; machine.network pit2-link.json
   |
   v
 compass advice SPACE OUT
   expand   the entry's path in the candidate and in candidates.json
   check    the pd point's one start, 1P1D under its probe (check.serving):
              deploy.sh AT run --device mi355x --ptl disabled --store STORE
                --step-roofline --lmcache-offload ENTRY --kv-over-network
                --network pit2-link.json --prefill --env ... -- P ARGS
                --decode --env ... -- D ARGS --router -- check.ROUTER
            the prefill's pool record: 8,205 blocks x 128 x DCP 8, 8,401,920 tokens
   size     the tier (size_inputs): ATOM_KV_OFFLOAD=lmcache selects lmcache_offload;
            a rank's pool 224 GiB less the state tier's 128 GiB, over the entry's
            2,138,112 B a chunk: 48,210 chunks x 1024, 49,367,040 tokens;
            counted where a cache's sessions x mean ISL fits in it: at 2P, 64
            sessions x 157K, 10.0M; at 1P, 20.1M
   simulate, results   as scenario 15
   |
   v
 every judged deployment's checks and inputs' sources, the tier's naming
 LMCACHE_MAX_LOCAL_CPU_SIZE, OFFLOAD_STATE_CPU_SIZE and ENTRY's chunk_bytes

 python -m atom.compass.advice.size --backtest roof4/summary ...   (scenario 16)
   kimi_K1_c1 to kimi_K3_c256, one shape pair, P TP8 DCP8 + D TP8 DCP8
     words      results/<tag>/run.json's command, --lmcache-offload read (READ)
     entry      its run file's lmcache_offload, into OUT/entries/, its candidate's
     variables  env_kimi.sh's exports, then case_of's roles for the row's case:
                PREFILL_ENV = role_env P8, DECODE_ENV = role_env D8, as
                sim_kimi.sh exports them
   the pair's one 1P1D start: the command above, from the grid store's copy
   each point: the tier above, 49,367,040 tokens, from its own entry
```

The mean ISL is the prototype's replay of the traces at c = 128 (156,770 tokens,
`/share_nfs/xingjche/roof4/nstar_prototype/backtest_v62.json`); `kimi_V22a_c128`, 2P2D
under `cache_aware`, met the SLO at 32 GPUs (TTFT p90 3.7 s). The state images hold the
rest of a rank's pool once they reach their cap: in the grid, rank 0's tier held 48,217
chunks beside 4,351 images at K1 c64 and K2 c64, the cap's whole images, aligned, leaving
room for exactly that many, and at every point from c64 up 47,651 to 74,651 chunks, at
most 66% of the whole pool's 112,490 (`results/kimi_*/summary.json`, `offload`). At c = 256 each grid cache's working
set, 39.3M, is 0.80 of the tier, the grid's 2P spreading sessions at random, so the tier
counts at all three c256 points: their estimated hit is 82 to 88%, where the grid simulated
84 to 91% and the half share left 4 to 18%. Each is still called unstable, its prefill load
6 to 10 times its bound, and each missed the SLO (TTFT p90 115 to 156 s).

### 26. The bounds on the case: MiniMax-M3.1-Flash, 12 GPUs on 2 nodes, c = 64

Worked by hand from #5032's 12-GPU search at 589b8cea1, its c = 64 cell rebuilt as `compass
advice` builds it (`__main__._searches`, `size.Cell`) from its output on the functional-test
node: step-roofline prices, the 64 searchable pairs, every prefill of world 4 (D140.2 not
yet).

```
 SPACE: the budget space #5032 searches (minimax-m31-budget-mi355x-pit2.json), c = 64,
 TTFT p90 <= 5 s
   |
   v
 the replay at c = 64, seed 42: Z 18.474 s, ISL 140,594.2, OSL 1,032.1
 B1(G) = 64 x (140,594.2 + 1,032.1) / (18.474 x G) = 490,645 / G tokens/s a GPU
   |
   v
 each level G: B1(G) x (1 + closed-loop margin) <= B*  ->  G and every larger G skipped
 each deployment within 1 + s, its binding ratio at most 1.19, highest estimate first:
   bound = min(B1 x (1 + m_cl), estimate x (1 + m_est)) <= B*  ->  skipped, with both
   |
   v
 rounds of three open deployments, until none is open or 12 points are simulated
```

| G | B1 | Placed | Stable | Within 1 + s | Best estimate within | B1 x 1.048 | At B* 59,505 |
|---|---|---|---|---|---|---|---|
| 5 | 98,129 | 8 | 0 | 0 | none (each ratio past 1.5) | 102,839 | past 1 + s |
| 6 | 81,774 | 20 | 8 | 8 | 61,678, 1P1D P TP1.PP4 + D DEP2 | 85,699 | open |
| 7 | 70,092 | 8 | 0 | 0 | none (each ratio past 1.5) | 73,456 | past 1 + s |
| 8 | 61,331 | 48 | 20 | 22 | 52,851, 1P1D P TP1.PP4 + D TEP4.ICP | 64,275 | 1P1D open, 1P2D and 1P4D B3 |
| 9 | 54,516 | 16 | 2 | 8 | 41,255 | 57,133 | B1 |
| 10 | 49,065 | 40 | 28 | 28 | 40,967 | 51,420 | B1 |
| 11 | 44,604 | 16 | 8 | 8 | 36,427 | 46,745 | B1 |
| 12 | 40,887 | 112 | 76 | 78 | 37,769 | 42,850 | B1 |

The margins here are the c = 64 evidence alone, until V1 and V2 measure them over every
point: the roof4 grid's m31_M5_c64 (2P1D P PP4 + D TP4 with indexer CP, 12 GPUs) ran 42,836
a GPU, 4.8% over B1(12) (its 12,198 requests averaged 152,097 tokens against the replay's
141,626, at 3.38 requests a second against C / Z's 3.46), and 21.3% over its estimate,
35,328. The cell's own round-1 points still run, so B* is the best SLO-meeting simulated
point on record within the budget: the grid's m31_M2_c64, 1P1D P PP4 + D DEP4 on 8 GPUs,
59,505 a GPU at TTFT p90 4.16 s, simulated at an older tree.

The stability margin s is #5159's 0.19 here, until V2 measures it. Within 1 + s and
unstable are ten deployments, each with width-1 decodes on P TP1.PP4 or TEP1.PP4, decode
KV binding: two 1P4D on D DEP1 at level 8 (ratio 1.180, estimate 44,395, bound 53,829), six
1P5D on D TP1, DP1 or TEP1 at level 9 (1.001 to 1.003) and two 2P4D on D DEP1 at level 12
(1.184). The next ratios are 1.42 and up. So s opens nothing new: each of the ten is
skipped by B3 or B1, and no level gains a deployment.

At that B*, B1 skips levels 9 to 12 whole, and B3 the eight 1P2D deployments of level 8,
whose bounds reach 58,694, and its two 1P4D. Open are level 6's eight and level 8's twelve
1P1D, more than the ceiling, so the cell would stop at 12 points and list the rest as not
proven. A level-6
point meeting the SLO at 64,275 or more, 79% of its B1, closes level 8 by B1; at 74,785 or
more, 91%, B3 closes the rest of level 6 and the walk ends after its first round. The grid's
c = 64 points ran at 97% to 99% of their B1 (m31_M1_c64 at 0.994, M2 0.970, M3 0.989, M4
0.976), so the walk turns on whether one P TP1.PP4 instance with a 2-GPU decode meets TTFT
p90 5 s: the grid's M2 did at 4.16 s, its M1 missed at 5.80 s, and #5032's reference 1P1D P
TP1.PP4 + D TP4.ICP missed at 6.98 s, a coverage report, at 27596c864.

The calibration bound on the same rows, the roofline's margin 0 for the illustration (a
positive one raises every bound):

| Layout | Highest bound of a deployment using it within 1 + s | At B* 59,505 |
|---|---|---|
| P TP1.PP4, TEP1.PP4 | 74,785 (G 6) | open |
| P TP2.PP2, TEP2.PP2 | 43,786 (G 10) | bounded out |
| P TP4, TEP4, TP4.ICP, TEP4.ICP | 42,715 (G 12) | bounded out |
| D DEP2, DP2, TEP2, TP2 | 72,997 to 74,785 (G 6) | open |
| D TEP4.ICP, TP4.ICP, TEP4, TP4, DEP4, DP4 | 63,099 to 64,082 (G 8) | open, out once B* reaches 64,082 |
| D DEP1 | 53,829 (G 8, 1P4D at 1.180) | bounded out |
| D TP1, DP1, TEP1 | 50,022 (G 9, 1P5D at 1.00) | bounded out |
| D TP8, DP8, TEP8, DEP8 | 42,850 (G 12, B1) | bounded out |

With B* at 64,082 or more, the open layouts are the two P TP1.PP4 forms and the four width-2
decodes. Beside the pairs its top-ranked deployments use, calibrated anew
([Ruling on the step-linear comparison](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7998927914)),
the case's step-linear search lists each layout still lacking a law, open ones highest
bound first with their pair's command
([Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920)).
By the [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)
the case calibrates the open pairs in that order, the top 2 within its cap, searching again
after each, and names any layout still open beside the recommendation, not proven. Prefill
worlds 1 and 2 add pairs this output refused; their bounds come with the step-roofline
search under D140.2's entries.

### 27. The case end to end

As the owner's
[Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298) runs
it, in place of item 3 of the
[Ruling on the proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7985098755),
whose items 1 and 2 stand, with the
[Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920),
[Ruling (c) on #5530](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7998662794)
and the
[Ruling on the step-linear comparison](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7998927914):
the recipe settled first, as `rr2`'s three settings; the step roofline prunes and ranks;
step linear recommends, first on laws calibrated anew for the pairs the top-ranked
deployments use; its open layouts are calibrated highest bound first, the top 2 pairs, each
followed by the search again; real runs verify the recommendation against R*. No layout is
calibrated anyway for A6. At the right, the items of the Ruling on the proposal (`12-23`)
and of the Ruling of 12-27 (`12-27`), and #5247's acceptance items, each step serves.

```
 V1: bound.py --law over each law's records        V2: margins.py over one client's
     (functional-test node)                            points: aiperf 0.12.0's #4881's and
                \                                     #5032's, 0.16.0's #5287's (29)
                 bounds.MARGINS, each with its worst case, report and client
                                    |
 Store entries at worlds 1 and 2: P records on a perf node under gpool, fit_offload on CPU
                                    |
 the recipe: rr2's three settings, by Ruling (c) on #5530: Store 4 x 400 GiB,
   chunked transfer off (ATOM_PD_EARLY_HANDOFF=0 on the prefill), prefill
   --max-num-seqs 24; #5530's 3,600 s window check on both layouts
 the case's spaces carry it at the case's head (#5284), with its prefill
   layouts' memory readings at --max-num-seqs 24 (#5578)                      12-23 item 1
                                    |
 Store entries for the forms of P TP1.PP2, TP2.PP2 and TP4 on that recipe (#5747),
   recorded and fitted as above; the spaces name each layout's entry (#5748)
                                    |
 compass advice ROOF_SPACE ROOF_OUT  (step_roofline, c = 64, CPU: #5287; again after
   #5977 (#5996) and at #6112's sizing fix, 30ceefcc3 (#6126))
   the cell's walk and last line on the roofline, its bounds pruning  12-27 item 1, A1, A5
   spot check: the three ranked next at the last line's level, past 1 + s
     or not; one past 1 + s meeting the SLO: s widens, the search reruns                A6
   the ranking: each deployment the bounds leave, by roofline throughput
     per GPU, each skip with its bound and B*'s point                         12-23 item 2
                                    |
 the pair #5287's top-ranked deployments use, P TP1.PP2 + D TP4.ICP, calibrated
   anew on the recipe (#5579): pair/calibrate.sh on a pit2 perf node under gpool,
   two records a side (#5576), fits on CPU, each law passing the reuse check;
   #5285's laws moved aside
                                    |
 compass advice SPACE OUT --roofline ROOF_OUT  (step linear laws, CPU, #5286)
   at #6126's head; its last line: the recommendation among the layouts
   with laws                                                                  12-27 item 2
   each layout lacking a law: bounded out with its bound, past 1 + s, no bound,
     or open, highest bound first, with its pair's pair/calibrate.sh command            A1
                                    |
 the open pairs calibrated on pit2, highest bound first, one lease at a time  12-27 item 3
   #6159: the first open pair, recorded on a whole perf node and fitted on CPU,
     each law passing the reuse check; then the search again in #5286's OUT
   #6160: the first pair still open, the same; its search again is the last
   the top 2 pairs within 60 GPU-hours beyond #5579's 32.9; a pair past one
     node, or with its prefill past GPUs 0 to 3, passed over and named
   each layout lacking a law in the last search: bounded out, past 1 + s,
     calibrated, or open and named not proven; one open past the cap,
     a ruling request                                                                   A6
                                    |
 the recommendation: the last search's last line, each layout still open named
   beside it; none where no simulated point meets the SLO
                                    |
 real runs verify it against R*, the best real run meeting the SLO        12-27 item 4, A5
   (#5288's runs 1 and 2, under the earlier loop); seed 42, one lease a run
   R*'s deployment: run 1 verifies it, its head and session header named
   another: run at the search's head; if it meets the SLO, R*'s deployment
     runs again there, and the one with more throughput per GPU is R* there
   the roofline's B* runs only as the recommendation; at 6 runs or
     90 GPU-hours, a ruling request
                                    |
 the acceptance report on #5247 (#5289)                   the Rulings' items, A1, A5 to A8
```

The recipe takes the three settings together: neither backend ranked them one by one on
#5530's points, and the real TTFT p90 was 7.89 s on the current recipe (#4256, D TP4.ICP)
against 0.746 s for `rr2`. #5530's report names what else `rr2` changed, which the case does
not take.

### 28. None meeting: #5032's MiniMax-M3.1-Flash c = 64 cells, 8 and 12 GPUs

Worked from #5032's outputs at 589b8cea1 on the functional-test node, each c = 64 cell
rebuilt at 5c0bbac89 as `compass advice` builds it (`__main__._searches`, `size.Cell`),
beside every deployment #5032 simulated at c = 64 with a result by 2026-12-22 06:00 UTC:
both searches' rounds (the 12-GPU cell's level 10 included), the spot checks and the
references, whose two 8-GPU rows equal the search's. Step-roofline prices, TTFT p90 at most
5 s; the estimate and the simulated throughput in tokens a second a GPU; one P TP1.PP4
instance unless named; "both" is P TP1.PP4 and TEP1.PP4, priced within 0.002%. Each ratio
is over its bound; every row binds on the prefill working set, 0.785 to 0.789 at one
prefill and 0.394 at two, so the estimate calls each stable.

| Deployment | GPUs | Estimate | Prefill load | Decode KV | TTFT0 s | Simulated | TTFT p90 s |
|---|---|---|---|---|---|---|---|
| 2P1D, D TP4.ICP | 12 | 35,328 | 0.102 | 0.110 | 0.030 | 42,196 | 0.43, met |
| 1P3D, D TEP2, both | 10 | 40,966 | 0.546, 0.548 | 0.106 | 0.094 | 46,535, 46,314 | 4.27, 3.27, met |
| 1P1D, D DEP4 | 8 | 52,149 | 0.556 | 0.104 | 0.094 | 59,017 | 4.83, met |
| 1P3D, D TP2 | 10 | 40,964 | 0.546 | 0.107 | 0.094 | 44,676 | 5.10 |
| 1P2D, D DEP4 | 12 | 35,826 | 0.573 | 0.043 | 0.094 | 39,860 | 6.20, a Store coverage report |
| 1P1D, D TP4.ICP | 8 | 52,842 | 0.564 | 0.109 | 0.094 | 59,618 | 6.98, a Store coverage report |
| 1P1D, D TEP4.ICP, both | 8 | 52,851 | 0.564, 0.566 | 0.109 | 0.094 | 58,200, 58,416 | 8.50 (a coverage report), 13.15 |
| 1P1D, D DEP2, both | 6 | 61,678 | 0.493, 0.495 | 0.499 | 0.094 | 63,510, 63,555 | 12.07, 11.99 |
| 1P1D, D DP2, both | 6 | 61,595 | 0.493, 0.494 | 0.509 | 0.094 | 61,431, 61,920 | 13.99, 12.78 |
| 1P2D, D TP4.ICP | 12 | 36,996 | 0.592 | 0.037 | 0.094 | 38,930 | 15.08, a Store coverage report |
| 1P1D, D TEP2, both | 6 | 60,214 | 0.482, 0.483 | 0.516 | 0.094 | 56,059, 56,240 | 15.94, 16.03 |

Nothing the estimate holds before simulating separates the four that met. TTFT0 and the
binding check are one value at one prefill; the prefill load ran 0.546 to 0.556 where they
met and 0.546 where D TP2 x3 missed, with misses below it (the width-2 single decodes) and
above it; the decode KV ratio 0.104 to 0.110 where they met and 0.107 to 0.109 where four
points missed. Only the 2P1D stands apart, and it met at under a tenth of the bound. The
verdict follows the sides: each of the five "both" pairs agreed; at one P TP1.PP4 the decode
side changed it (D DEP4 x1 met, TP4.ICP x1 missed; D TEP2 x3 met, TEP2 x1 and TP2 x3
missed); at D TP4.ICP x1 a second prefill did (6.98 s to 0.43 s).

Scenario 29 walks these cells, with #5517's and #5518's points beside them. At c = 1 and
c = 16, round 1 at 5c0bbac89 holds at both budgets a deployment #5032 ran meeting the SLO
(c = 1 P TP1.PP4 + D DEP1 1P1D, 0.215 s; c = 16 P TP1.PP4 + D TEP2 1P1D, 0.248 s), so
their walks stay as D140.1 had them.

### 29. One algorithm, replayed: #5287's cell and #5032's two

#5977's replay, on CPU from points already simulated: each cell rebuilt as `compass advice`
builds it, each method walking rounds of three up to 12 points under D140.1's bounds and
margins, a deployment with no simulated outcome counted as missing. At the tip a pair with a
one-GPU side cannot hold the lanes' longest prompt at c = 64 (#5715), so #5032's cells drop
those pairs as #5287's sizing did. The script and its logs are in
`/share_nfs/xingjche/agent_team/scratch/5977/`.

| Cell | Client and head | Levels | Within 1 + s | Points on record, meeting | Best known meeting |
|---|---|---|---|---|---|
| #5287, 12 GPUs on 2 nodes | aiperf 0.16.0, 3e25ef32f | 4, 6, 8, 10, 12 | 732 | 22 (the walk's 12, the spot check's 3, the 7 listed), 5 | 2P1D P TP1.PP2 + D TP4.ICP, 8 GPUs, 63,944 |
| #5032, 8 GPUs | aiperf 0.12.0, 2bd75a381 ([#5518](https://github.com/jgong5/ATOM/issues/5518#issuecomment-8009555583)) and 589b8cea1 | 6, 8 | 28 | 15, 3 | 1P1D P TP1.PP4 + D TEP4, 8 GPUs, 59,746 |
| #5032, 12 GPUs on 2 nodes | aiperf 0.12.0, 589b8cea1 ([#5517](https://github.com/jgong5/ATOM/issues/5517#issuecomment-7994577847)) and 2bd75a381 | 6, 8, 10, 12 | 116 | 21, 6 | the same 1P1D |

The points each method takes to reach the first deployment meeting the SLO, then the best
known one:

| Cell | A: the estimate's order (#5274) | B: the side rule (#5363, the tip) | C: a level a round | D: levels at the ceiling's pace (D140.1 as revised) |
|---|---|---|---|---|
| #5287, 12 GPUs | none in 12 | none in 12, all 12 on record | none on record; level 8 from point 7 | none on record; level 8 at points 4 to 6 |
| #5032, 8 GPUs | none in 12 | 8, 8 | 6, 6 | 6, 6 |
| #5032, 12 GPUs | none in 12 | 8, 8 | 6, 6 | 6, 6 |

```
 #5287, 12 GPUs, under aiperf 0.16.0's margins, its points' client: levels 4 to 12
 round 1, the estimate's three, level 4: P TP1.PP2 or TEP1.PP2 + D DEP2, P TP1.PP2 + D DP2
   11.98, 11.98, 12.51 s: all miss
   |  four levels above, three rounds left: the climb skips level 6
 round 2, level 8, sides not taken first: P TP1.PP4 + D TEP4.ICP, P TEP1.PP4 + D TEP4.ICP,
   P TP1.PP4 + D TP4.ICP, 1P1D: not on record
   |-- one meets: B1 closes 10 and 12 (51,616, 43,013); rounds 3 and 4 go down to level 6
   |-- none meets:
 round 3, level 10: P TP1.PP2, DEP2 or DP2 + D TEP8, 1P1D: not on record, counted missing
 round 4, level 12, the largest: 1P1D P DEP4 + D TEP8, 2P1D P TP1.PP2 or TEP1.PP2 + D TEP8:
   the same
 the walk stopped at the 12-point ceiling: each open deployment is not proven
   720 open, no B* closing any, each with its bound: 1P1D P TEP1.PP2 + D DP2 at level 4
     first, 112,789, down to 36,597 at level 12
   level 4: 3 simulated, none met, 17 open, bounds 109,755 to 112,789
   level 6: none simulated, 84 open, bounds 73,176 to 86,026
   level 8: 3 simulated, none met, 141 open, bounds 54,888 to 64,520
   level 10: 3 simulated, none met, 181 open, bounds 43,916 to 51,616
   level 12: 3 simulated, none met, 297 open, bounds 36,597 to 43,013
 last line: none meets the SLO, naming the lowest TTFT p90 of the 12

 The same cell under aiperf 0.12.0's margins, as at 3e25ef32f or at any head whose harness
 moves aiperf before V2 runs again; its points' exports state 0.16.0:
 the margins in force: closed-loop 0.048, estimate 0.213, stability 0.19, aiperf 0.12.0
   this cell's points ran aiperf 0.16.0, the margins' 0.12.0: neither the closed-loop nor
   the estimate's bound skips anything
 rounds 1 to 4 as above: with no B*, no bound skips in either case
   |-- one meets at level 8: levels 10 and 12 stay open, 484 deployments, not proven;
   |   rounds 3 and 4 still go down to level 6, by the descent, not by a bound
 at the ceiling each open deployment reads `no bound under aiperf 0.16.0, the margins'
   0.12.0; estimated <e> a GPU`, and each level its points, met and open, as above
 a point past 1.048 of its B1, as #5917's 4P1D at 1.0513, voids no skip: none rested on
   0.12.0's margins in this cell

 #5032, 12 GPUs, under aiperf 0.12.0's margins, its points' client: levels 6, 8, 10, 12, a
   round for each level above
 round 1, level 6: P TP1.PP4 or TEP1.PP4 + D DEP2, P TP1.PP4 + D DP2: 12.07, 11.99, 13.99 s
   |
 round 2, level 8: D TEP4.ICP 8.50 s, D TP4.ICP 6.98 s, D TEP4 4.34 s, met: B* 59,746
   |  B1 closes 10 and 12; level 8's other 1P1D stay open, bounds 63,100 to 64,100
 rounds 3 and 4, level 6, the greatest below 8: its five left, all miss (12.78 to 16.17 s)
 point 12, the estimate's order: P TEP1.PP4 + D TEP4.ICP, 13.15 s
   the ceiling: 8 open, each with its bound, not proven
```

B cannot reach a deployment meeting the SLO in #5287's cell: its 12 points are on record,
all missing, at levels 4 and 6, each with one 2-GPU prefill. A reaches none in any cell. C
and D reach #5032's best at point 6, two points before B. In #5287's cell they reach level
8, where both simulated deployments of 4 prefill and 4 decode GPUs met, D at point 4 and C
at 7, through 1P1D P TP1.PP4 deployments #5287 did not simulate; whether those meet is
what the case's search, run again at the revised walk's head, shows. Whatever they give, B
never leaves level 6 there, and C comes a round later and never tries level 12.

D's pace costs where the levels outnumber the rounds: a skipped level is reached only by the
descent below a point meeting the SLO. As built at 5c0bbac89, before the tip refused one-GPU
decodes, #5032's 12-GPU cell held levels 9 and 11 through them alone; D then takes 9, 11 and
12 and reaches no point on record, where C meets at point 6.

Under aiperf 0.16.0 the 22 points over their level's B1 and their estimate, no margin, by
`margins.py`'s arithmetic:

| Point | GPUs | Throughput | TTFT p90 (s) | Over B1 | Over its estimate |
|---|---|---|---|---|---|
| 4P1D P TP1.PP2 + D TP4.ICP | 12 | 42,986 | 0.56 | 1.0513 | 1.2172 |
| 3P1D P TP1.PP2 + D TP4.ICP | 10 | 51,367 | 0.70 | 1.0469 | 1.2121 |
| 2P1D P TP1.PP2 + D TP4.ICP | 8 | 63,944 | 1.01 | 1.0426 | 1.2072 |
| 1P1D P TP4 + D TP4 | 8 | 62,934 | 1.08 | 1.0261 | 1.1993 |
| 4P2D P TP1.PP2 + D DEP2 | 12 | 38,592 | 2.67 | 0.9439 | 1.1932 |
| the 17 missing | 4 to 8 | 17,741 to 95,564 | 10.70 to 170.75 | at most 0.9326 | at most 1.0798 |

The five that met ran past aiperf 0.12.0's margins or close to them, the faster the closer;
no point met past a binding ratio of 0.46. So V2 under 0.16.0 gives a closed-loop margin of
0.052, an estimate margin of 0.218 and the stability margin's floor, 0.19.

---

## D108. Fitting apart from searching

**Rule.** A candidate, one configuration of the user's space, is simulated once its law
exists; fitting and searching meet only through the artifact store and a calibration's
`status` file (D113). The search consumes laws and calls the reuse check (D112); it owns
no calibration, fitting, reuse judgement or version management, and reaches profiling
(D114) and the views (D115) only through files in each run's directory. A user guide
comes first: `scripts/compass/ADVICE.md`, linked both ways with `QUICKSTART.md` and
#2893's page, gives each step one command and its expected output, has a section on
filling the space file (D110) and states D109's limits, exact enough that an agent
following it fills the development template's space file from the recipe D116 names.
An agent enters Compass through the `compass` skill (`.claude/skills/compass/`), which takes
the user's ask to its route (one case, a search, a calibration, a sim-vs-real check, the
user's own tree, a what-if), asks the backend, but not of a search, and names the route's
guide or skill. First it aligns the code and the recipe with the user's, asking for what is
missing, and holds the base, the user's own configuration, to its real run; a feature the
user's deployment runs and Compass lacks is built before the simulation goes on; a
concurrency is the whole deployment's at every xPyD; and GPUs serve a calibration, that check
and, after a search, its pick's verification, never the search. A search goes on through the `compass-advice` skill
(`.claude/skills/compass-advice/`), which asks first which of three searches the user wants
(listed configurations, the best within a GPU count, the best with no limit), follows the
guide step by step and restates none of its commands, and a what-if, a few named settings
or one of Compass's own assumptions changed, through the `compass-whatif` skill
(`.claude/skills/compass-whatif/`, `23` D170), which says what each setting does and what
Compass needs before it prices the change, proved with `compass run --check`. An agent shows
the user a printed calibration's GPU time, starts it in the background only on the
user's yes, reruns `compass advice` later rather than waiting, and adds no judgement of
its own. Within a GPU count or with no limit, it takes the step roofline first, to rule
layouts out by their bounds, and step linear laws last, and recommends what D140's cell
names under those laws, or a neighbour the bottleneck report (`23` D184) did not rule
out, listed and simulated under those laws, where that does better. A step roofline result is an
ideal-case reference, never the recommendation; the search's own results still hold none
(D111).

**Reason.** A calibration spends GPU hours and a search CPU minutes: apart, each half is
built and replaced alone, and a rerun takes up whatever calibration has finished; a guide
an agent follows saves the user the split's round trips. **Basis.** The owner on #3355 and
#3363; `07` D37; #2317 (`calibrate.sh` plans nothing). A skill needs its own ruling: the
[#2722 Ruling](https://github.com/jgong5/ATOM/issues/2722#issuecomment-6678010091)
removed `compass-onboard`; the owner's
[ruling on #4533](https://github.com/jgong5/ATOM/pull/4539#issuecomment-7511780917)
added `compass-advice`, the owner's decision of 2026-12-09, recorded by
[#4565](https://github.com/jgong5/ATOM/issues/4565), the entry skill `compass`, and the
owner's decision of 2026-12-18, recorded by [#5087](https://github.com/jgong5/ATOM/issues/5087),
the what-if skill, named `compass-whatif` by `23` D170. The three searches, the order of the
two backends and the recommendation are the owner's decision of 2026-12-26, recorded by
[#6047](https://github.com/jgong5/ATOM/issues/6047). The alignment, the support before a
simulation goes on, the concurrency and the uses of GPUs are the owner's decision of
2026-12-30, recorded by [#6795](https://github.com/jgong5/ATOM/issues/6795).

**Rejected.** `compass advice` calibrating what a candidate lacks, one command from space
to results: it would spend GPU hours without the user's yes and own the
calibration #3355 keeps outside the search.

---

## D109. `compass advice`: one command, three steps

**Rule.** `compass advice SPACE OUT` is a `compass` subcommand whose steps are its own:

1. **Check.** Expand SPACE (D110) and give each candidate one state: *searchable*;
   *missing a law*, the reuse check's *calibrate*, a law absent or short of a decode
   rung, with the `calibrate.sh` command of D113's record list, or on a P/D side its side
   pair's `scripts/compass/pair/calibrate.sh` command (D123); *calibrating*, with its
   `status` file's progress; or *refused*, with ATOM's or Compass's refusal verbatim. A
   searchable candidate's point whose readings D112 answers *measure* is *missing
   readings*, with the `compass measure memory` command `compass run --check` prints for
   it (`atom/compass/drive/lacking.py::MADE_BY`): a readings entry keys the scheduler's
   bounds and the KV offload (`atom/compass/run/memory.py::key_fields`), so each
   MiniMax-M3 point takes its own, and an LMCache arm its own beside its base arm's law,
   whose key holds no connector. The check runs the reuse check (D112), `compass run
   --check`, which on 1P1D resolves each side as `scripts/compass/deploy.sh` does, and a
   start with no traffic, for what only a start shows: arguments ATOM rejects, a model
   that does not fit memory, a configuration Compass refuses, such as
   `--disagg-constrained` under RapidServe. It never calibrates.
2. **Simulate.** Each searchable point, a fresh server per point (`13` D80): `compass
   run`, or `deploy.sh run` on 1P1D, driven by one `client.sh` run, points in parallel
   over the host's cores and ports, a failed one retried and then listed with its
   reason, a finished one skipped. A 1P1D point's router takes Compass's own flags, the
   same for every candidate: `--backend atom`, and the health check, circuit breaker and
   retries off, as `scripts/compass/pd_sim.sh` starts it
   (the [#3477 Ruling](https://github.com/jgong5/ATOM/issues/3477#issuecomment-6887140315)),
   then a block's `router` arguments, where one gives them (D123). A P/D point runs under
   its side pair's run switches and its shape's topology (D123).
   Each side's variables are its instance's `--env` words, `deploy.sh` itself running under
   `compass advice`'s environment with neither side's but each side's KV setting, the
   prefill side's `PREFILL_KV_EXTRA` and the decode side's `DECODE_KV_EXTRA`
   (`check.KV_EXTRAS`, #4527), which the script reads from its own environment alone, so a
   prefill's chunked transfer reaches the run (`kv_chunked`). A SPACE naming a network adds
   `--kv-over-network`; no `--on` (D122, scenario 10).
   An offloading point's lmcache server runs at its own port (D110). No
   `--step-roofline` beside a law: a refusal means a calibration is missing, and the law
   is completed, as stages 3 (#975, #2660) and 4 (#2544) completed theirs.
   **The step roofline as the backend.** A SPACE whose `backend` is `step_roofline`
   (D110) prices every point by the step roofline alone, from its memory readings (`10`):
   the check judges no law and names no calibration, so no candidate is missing a law or
   calibrating; it refuses a candidate whose model holds a module the roofline leaves
   unclassified, with the line `compass run --check --step-roofline` prints for it; it
   judges the readings as above; and each start and point runs `compass run` or
   `deploy.sh run` with `--step-roofline` and no `--host-laws`, every hop at its floor.
3. **Results.** D111's, with D115's dashboard; a changed SLO reruns this step only.

OUT holds `dashboard.html`, the result table and `runs/<config>-c<concurrency>/`, each
point's run directory. The search runs at the integration head (D112), on any host's CPU
and with no GPU device (the
[#4006 Ruling](https://github.com/jgong5/ATOM/pull/4006#issuecomment-7130990480)): a
simulated server starts with no ROCm driver (#3750), and host laws fitted on another CPU
serve, predicting the host they timed (#3751). Only the commands it prints, a
calibration or a readings measurement (D113), take the target's GPUs, on a node of its
type. It wraps the commands it runs, so no user step needs `python -m` (the owner's
ruling on #1108, recorded in #1527).

**Reason.** A command rerun until every point is searchable leaves the user nothing to
compute; with no roofline every point is priced by its own law; a later client run meets
the prefix cache an earlier one left (`03` D13). A law costs each side configuration
GPU hours of calibration, and readings minutes, so a P/D ratio or parallel search over
many side configurations may name the step roofline instead, its points ungraded like
every search point; the DeepSeek-V4.1-Flash roofline P/D search of 2026-12-04 ran its
points by hand for want of it (#4563). **Basis.** The owner on #3355; the
[ruling on #2312](https://github.com/jgong5/ATOM/issues/2312#issuecomment-6462166589);
`08` D50.1. `run --check` refuses a P/D side's arguments, and without
`--kv-transfer-config` DeepSeek-V4's index cache resolves to fp4, not fp8
(`atom/config.py`), a value both the law's and the readings' keys hold.

**Rejected.** Three commands, a check, a simulation and a report, each run by hand: #3355
makes the search one command whose rerun is the whole loop, and step 3 alone already
answers a changed SLO.

---

## D110. The space file

**Rule.** The user provides the space, by hand or through an agent that fills it,
following the guide, or the skill on it (D108), from what the user asks for, a recipe or the
user's real-run arguments. It states the model, the machine, the shared store (D113), the
workload (traces and concurrencies), the SLO, the ATOM arguments every candidate shares,
the dimensions searched with their values, exclusions, arguments that vary with the
concurrency, as MiniMax-M3's `--max-num-seqs` is twice it, and, for a search frozen at
one commit as the showcase is, that commit, whose ATOM digest stands for the head's
(D112). It expands into the product of the dimensions less the exclusions, always into
the same candidates in the same order, and refuses by name an unknown field,
contradictory values or an empty expansion. Each candidate names its ATOM basis, the
recipe its arguments follow, and each departure with its reason. Its format follows.
The two templates, D116's and D117's, are space files in `scripts/compass/spaces/`,
beside `laws/`; `compass advice` reads the SPACE it is given and falls
back on neither. The file is the search's input, as traces are a client's: each
candidate's run takes `compass run`'s flags and ATOM's arguments from `compass advice`,
so the file adds no level to `13` D79's precedence and is not the Compass config file D79
rejects.

**The format.** One JSON object, as the law and machine files beside the templates are. A
field not listed here, or a key given twice in one object, is refused by name.

| Field | Values | Default |
|---|---|---|
| `model` | ATOM's `--model`, every instance's first argument | required |
| `machine` | `device`; `ptl`, `enabled` or `disabled`; `stack`; `network`: `compass run`'s platform flags | `stack` and `network` unset |
| `store` | the shared store (D113), an absolute path | required |
| `commit` | the frozen commit, 7 to 40 hex digits (D112) | unset: the integration head |
| `calibration_config` | the model's config of a side pair's calibration, a config's name in `scripts/compass/pair/` or an absolute path, which a P/D side's printed calibration takes (D123) | unset: a P/D side lacking a law prints why no command serves |
| `backend` | what prices each point's steps: `step_linear`, its step linear law and host laws (D112), or `step_roofline`, the step roofline alone (D109) | `step_linear` |
| `workload` | `traces`, a traces file's absolute path; `select`, `A-B` or `agentx`, as `client.sh`'s `--traces A-B` or `--agentx`; `concurrency`, distinct positive integers; `duration_s`, as `client.sh`'s `--duration` | `traces`, `select` and `concurrency` required; `duration_s` `client.sh`'s |
| `slo` | `min_interactivity_p90`, tokens a second per user, and `max_ttft_p90_s`, seconds, each positive (D111) | required; a bound left out bounds nothing |
| `common` | a block every candidate takes | none |
| `dimensions` | each dimension's name to its values, each value's name to a block; names of letters, digits, `.` and `_` | required, with at least one dimension and one value each |
| `exclude` | a list of objects, each naming a value of some dimensions; a combination holding every one of them is left out | none |

A block's fields are all optional: `basis`, the recipe its arguments follow; `deployment`,
`single` or `<x>p<y>d`, x prefill and y decode instances, `1p1d` among them (D123), `single`
when no block names one; `args`, each ATOM long flag to its
value, a string, a number, or `true` for a bare flag; `env`, each environment variable to
its value; `per_concurrency`, each ATOM long flag to a positive integer, its value at a
point that integer times the point's concurrency, as MiniMax-M3's `--max-num-seqs` is 2;
`departures`, each argument, by its long flag, or variable that departs from the basis to
its reason, the flag read as an argument is and written with dashes; `lmcache_server`, on a
candidate offloading to an lmcache server (`lmcache_mp`), each `lmcache server` long flag
to its value as `args` takes one, `--host` and `--port` refused by name;
`mooncake_store`, on a candidate offloading to a Mooncake Store (`mooncake_store`), the
absolute path of the run file's `mooncake_store` entry (`01` D6.2); `lmcache_offload`, on
a candidate offloading through ATOM's in-process LMCache connector (`ATOM_KV_OFFLOAD=lmcache`,
which ATOM reads as `lmcache_offload`), the absolute path of the run file's
`lmcache_offload` entry (`03` D13.1, `13` D80); and, on a P/D
candidate, `prefill` and `decode`, each holding one side's `args`, `env` and
`per_concurrency`, which every instance of the side takes; `router`, `atomesh launch`
arguments a point's router takes after Compass's own (D109, D123); and `topology`, the
deployment's topology file, an absolute path or one relative to the space file, which its
pair's NIC and Store-owner terms price its placement from (D123).

**The expansion.** Each combination of the dimensions' values that no exclusion names is a
candidate, named by its values joined with `-`, the first dimension varying slowest and each
dimension's values in the file's order. A candidate takes `common`'s block, then each of its
values' blocks in the dimensions' order; an instance's arguments are `--model`, then each
block's, a side's after its own block's. It is refused, naming both blocks, when two of
them set one thing apart: an argument, which ATOM's parser reads with `--a_b` as `--a-b`
and `--no-x` as `--x`'s negation, a variable, an lmcache server flag, which lmcache's
parser reads with `--no-x` as `--x`'s negation, a departure's reason, the basis, the
deployment, the Store's entry, the offload entry, the router's arguments or the topology;
or an argument both fixed and varying with the concurrency. It is refused when
no block names its basis, when a block gives a single-node candidate a side, and when a
shape with more than one instance of a side takes `per_concurrency` (D123). An
excluded combination is never judged. A point is a candidate at one concurrency, in the
workload's order, named `<candidate>-c<concurrency>`. A setting that holds only for some
combination of values is written in one value of one dimension, as D116's template writes
each of its decodes as one value of one dimension. Each point of an offloading candidate
takes its own lmcache server port, from 5555 up in the points' order, so points run at
once on one host each reach their own server: `compass advice` writes it, with host
127.0.0.1, into the server's `--host` and `--port` and into the
`ATOM_KV_OFFLOAD_EXTRA_CONFIG` of each instance offloading through `lmcache_mp`, refusing
a block's value of it that names either, and hands the
point's `compass run` or `deploy.sh run` the run file's `lmcache` entry, those flags with
the request loop's declared laws (`atom/compass/kv/lmcache_server.py::DECLARED_LAWS`,
`01` D6.1) and `lookup_thread` as the point's instances turn `OFFLOAD_MP_LOOKUP_THREAD`,
refusing instances that turn it apart, through `--lmcache FILE` (`13` D80); on xPyD the
deployment's variables carry the switch when on, so each of its processes matches the
entry. Each point of a candidate naming a
Store's entry hands its `compass run` or `deploy.sh run` that file through
`--mooncake-store FILE` (`13` D80), the same file for every point: each point's
deployment starts its own LP `mooncake_store`, which binds a random port and names it in
the run's endpoint file (`atom/compass/run/__init__.py::mooncake_store`), so points run at
once need no port assigned. Each point of a candidate naming an offload entry hands its
`compass run` or `deploy.sh run` that file through `--lmcache-offload FILE` (`13` D80),
the same file for every point: the tier lives in each rank, with no server or address.
Whether the candidate's instances offload through `lmcache_offload` is ATOM's reading of
their variables, so the start holds the two together: an entry no instance of the
deployment offloads through, or an offloading prefill with none, is refused there
(`compass/engines/atom/run/__init__.py::refuse_offload_tier`), as is an entry fitted at
another chunk size or replica width (`compass/engines/atom/kv/lmcache_offload.py::tier_config`),
and the check refuses the candidate with that line (D109).
`compass advice` writes the expansion
into OUT's `candidates.json`: the space file's path, its model, machine, store, commit,
workload, SLO and backend; each candidate with its values, deployment, basis, departures, each
instance's arguments, variables and per-concurrency factors, and an offloading one's
`lmcache_server` flags, Store's entry or offload entry; and each point with each
instance's arguments and variables, and an offloading one's `lmcache_port`.

**Reason.** The user, not Compass, knows what they would deploy; a template shows the
shape, and an agent saves the user copying arguments by hand; the frozen commit has to be
stated before the calibration it governs, which precedes the search. A setting given twice
is refused rather than one overriding the other, so what a candidate runs is what its
blocks say. An lmcache server's flags set its hit rate, so a candidate states them, as it
states ATOM's arguments; its address is the search's, since points run at once on one host.
A Store's entry holds the master's flags, the owners' bytes and the laws its copies and
lookups are priced by, so a candidate names it as it names an lmcache server's flags; an
offload entry holds the tier's chunk geometry and the prices of its lookups and copies,
fitted on real runs, so a candidate names it the same way, and the run file holds one for
the whole deployment, so the candidate, not a side, holds it.
**Basis.** The owner
on #3355 and #3363, the [sixth ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6871001927) settling that the file is no config file;
the [#3477 Ruling](https://github.com/jgong5/ATOM/issues/3477#issuecomment-6887140315) on
the lmcache server's flags and the router's;
`13` D79; `08` D50, whose registration freezes a set before evaluation; `client.sh`'s
`--traces`, `--agentx` and `--duration`; `atom/utils/arg_parser.py::FlexibleArgumentParser`,
which reads both spellings of a long flag;
`atom/compass/run/__init__.py::_launch_mooncake_store`, which refuses a deployment
offloading to a Store whose run file has no entry;
`compass/engines/atom/run/__init__.py::refuse_offload_tier`, which refuses a deployment
and a run file that disagree on the offload entry, a decode side that offloads nothing
excepted; the [Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859),
which asks the field for Kimi-K3's points (#5007); and #3417, which decides what command
writes an offload entry.

**Rejected.** A shipped default space, the development template, that the command falls
back on: a default is the silent answer `13` D79 refuses, and it would search a space the
user never chose. YAML, as #3355 sketched the file: the law and machine files beside the
templates are JSON, which the standard library parses. A block keyed by a combination of values: a
value of one dimension already holds a whole configuration, and a setting then has one
source to trace it to. A Store port per point, as an lmcache server takes one: LP
`mooncake_store` binds a random port of its own and writes it to its run's endpoint file,
so no point needs one assigned. The offload entry named on a side: the run file holds one
entry for every instance of a deployment, and a single-node candidate has no side. The
expansion refusing an entry no instance offloads through, or an offloading instance with
none: a second reading of ATOM's `ATOM_KV_OFFLOAD`
(`atom/model_engine/arg_utils.py::kv_offload_connector_config`) and of the start's rule,
which exempts a decode side; nor does the check judge the entry before the start, as
`compass run --check` does (`drive/lacking.py`): the start refuses the same, minutes later,
by name. A copy of the offload entry beside each start, as the `lmcache` entry is written
with each point's port: it names no address.

---

<a id="d111-results-the-frontier-the-recommendation-the-runner-up"></a>

## D111. Results: the frontier and each point's SLO mark

**Restated 2026-12-18 by the owner's
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746):** no
space's results hold a recommendation, a runner-up or their text; every point is shown
with its SLO mark, for the user to choose. The anchor above keeps the decision's earlier
heading reachable, as the Rulings on #4881 and #5015 and the guides link it.

**Rule.** A point's metrics come from its client export. InferenceX's are computed by
#3264's code (`atom/compass/validate/curves.py`), which follows InferenceX's
`request_metrics.py` and grades the M3-Agentic stage (`08` D45.1): throughput per GPU of
the input and output tokens, cache hits included; P90 interactivity, one over the P90 ITL,
and the normalised one, one over the P90 of each request's end-to-end latency per output
token; P90 TTFT. The search adds two of its own from the same export: throughput per GPU
of the tokens the engine computed, the input and output tokens less
`usage_prompt_cache_read_tokens`; P90 end-to-end latency, from `request_latency`. A
point's GPUs are those its engine records state, each tensor parallel times data
parallel: a P/D point's are every instance's, summed, each read from that instance's own
record, in the `prefill/` and `decode/`, or `prefill<k>/` and `decode<k>/`, that
`deploy.sh` writes (D123).

- **Frontier**: throughput per GPU, InferenceX's, against P90 interactivity; the points
  no other dominates on both.
- **The SLO mark**: a point meets the SLO when its P90 TTFT and P90 interactivity meet
  SPACE's bounds, a bound left out bounding nothing and one with no value missed. Its mark
  is *met*, or each bound it misses with its value against the bound (TTFT p90 7.2 s over
  5 s); the row keeps whether it met, `slo_met`.
- **A point with a refusal** is a coverage report (`08` D50.1), out of the frontier,
  listed with what it lacks and the command that calibrates it; under the step roofline it
  names no command, as none calibrates it. Its mark stands beside its refusal, and no rule
  that reads a point meeting the SLO counts it (D117, D139, D140).
- **The result table**, a row per point: configuration, concurrency, both throughputs,
  both interactivities, P90 TTFT, P90 end-to-end latency, its SLO mark, on the frontier,
  grading state, pricing-method shares under `08` D50.1's names, extrapolated share of
  steps (D112), refusal reason; on a P/D point its shape, its router's arguments and each
  side's share beside its covered load (D123). A point not simulated keeps its row, with
  its state and why, and the printed results add each command that makes what it lacks.
- **No recommendation, runner-up or text**, in any space: `results.json` holds the SLO,
  the backend and the rows, and the user chooses among them.

**Reason.** InferenceX's definitions, so a user reads the curves as InferenceX's, from the
code that grades the M3-Agentic stage, so a search and a grade share them; the search's
own add the engine's work net of prefix-cache hits and a request's whole wait; a refused
step charges less than it ran by an amount nothing measured (`08` D50.1). Both sides of a
1P1D point hold their cards for the whole run, and their widths may differ, so each side
counts its own. The user chooses among the simulated points, so the results pick none and
mark each: a mark names the bound missed and by how much, which a yes or no does not, and
the row's `slo_met` stays what the tests of a listed space read, as A4 restated holds them
(`compass/tools/advice/results.py::results`). A point's row already holds its refusal, so
nothing lists the points left out a second time. **Basis.** The owner on #3355; #3264,
landed by #3325; the GPU count, #3454; `08` D45.1, D50.1; the
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746).

**Rejected.** The frontier on the computed-token throughput: the tokens a user is served,
cache hits included, are what InferenceX ranks and the M3-Agentic stage grades, so the
computed throughput stands beside them in the table. The recommendation's keys kept in
`results.json` at nothing: a field no code sets. `slo_met` replaced by the mark: it edits
tests no recommendation reaches, which A4 restated keeps. A third mark on the dashboard's
chart for the SLO: the table and each point's hover text show it, beside D115's two marks.

---

## D112. Calibrated data is reused only when every requirement holds

**Rule.** Laws, memory readings and platform readings, in a store or under
`scripts/compass/laws/`, serve a candidate only when every requirement below holds. The
reuse check gives each candidate's law one verdict, *reuse*, *calibrate* or *refused*,
and each point's readings one, *reuse*, *measure* or *refused*, naming the requirement
that failed; `compass advice` calls it and judges nothing. A reused input is stated in
the run's provenance.

1. **Same key**, as `07` D41 keys each kind, at the head's ATOM, a law's and its host
   laws' capture ladder one the candidate's is a non-empty prefix of (`09` D54). The check compares the
   ATOM digest of the tree `atom` resolves under
   (`compass/engines/atom/run/__init__.py::atom_digest`, the sha256 of ATOM's Python less
   Compass's own code, then of the real-run code of the LP runtime and the clock shims in `compass/core/{runtime,time_shim,zmq_shim}.py`,
   which every key reads) with the head's: the digest of the `atom/` and the runtime and shim files
   the integration branch's tip holds, or the commit the space file freezes (D110), which
   must be one of that branch's. It computes that digest where it runs, in the search's
   container, over the `atom/` and the runtime and shim files that `git archive` ships from the clone the tree belongs
   to, at the integration branch's remote-tracking ref, which the guide fetches on the
   host before a search, or at the frozen commit: git reads the local repository, which
   needs git in the container, as the ATOM images carry it, and no network. It names the
   commit it took as the head, so a stale fetch shows, and refuses by name a tree with no
   repository to read. A tree whose digest differs, as an older checkout, a release or a
   local patch may, is *refused*, both digests named:
   only the head is supported, other trees waiting for after v1 (#3122). A tree that
   differs from the head only outside ATOM's Python and the runtime's and the shims' real-run code, most
   Compass code tasks' own included,
   reads every key the head reads, and passes. Each input's ATOM digest (a step law's
   `source_root`, host laws' `atom`, readings' `atom_src`) is then held against the
   tree's. A law with no entry at its key is *calibrate*; readings with none, or measured
   at another digest, *measure*, since they re-key with a law only under #3122's design,
   but for readings `rekey.py` re-keys alone into a store of their own, which pass as
   declared (requirement 2).
   A law's stack may be the machine's but for the aiter build
   (`atom/compass/drive/runfile.py::apart_by_aiter_alone`), as `compass run --stack` reads
   each P/D side's laws at its own aiter (`05` D25 rule 3,
   [#4507 Ruling](https://github.com/jgong5/ATOM/pull/4512#issuecomment-7475359423)): its
   host laws and readings are then read at that aiter, and its starts name the platform the
   check composed as `--stack`. Laws of one engine config that would be reused at two
   aiter builds are *refused*, each named, since a configuration runs one (#4516).
2. **Not invalidated**: no ATOM change since the calibration moves step costs, and only
   then is a law re-keyed onto the new tree (README principle 10, #2594); a change that
   moves what a start under the law's engine config holds takes its readings again
   (`07` D41, *A law file's readings*). A store entry is never re-keyed: it is immutable
   and keyed by the digest its records ran at. A store law reaches a later head as a checked-in law
   file: checked in under `scripts/compass/laws/` re-keyed to the head, its provenance
   naming the commit its records ran at and saying re-keyed, not re-validated. The
   commits that re-key the checked-in laws carry it from then on,
   `tests/compass/test_platform_keys.py::test_every_checked_in_law_stamps_this_trees_atom_digest`
   holding each to its tree's digest, and a run takes it as `compass run --step-linear
   LAW --host-laws LAW`. A search may mix laws fitted at different commits, each point's
   provenance naming its law's; the showcase fits all its laws at one frozen commit (D117)
   and measures again after a later source change, until #2311 settles who judges "moves
   step costs" and how. One exception, by the [Ruling on
   #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711): IRSW4's law
   set, re-keyed to the head by `rekey.py` into a store of its own, serves cell X's side
   pair from that store once one real record at the head checks it (D123), the check
   standing for the measurement that no ATOM change since moved its costs. M3's one case
   reads it before that check, which is backlog, as the [Ruling of
   2026-12-09](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7537305242) has it,
   IRSW4 having priced many simulations since it landed. Failing: *calibrate*. Memory
   readings re-keyed so, into a store of their own without a re-measure, pass as declared,
   by the [Ruling on #4891](https://github.com/jgong5/ATOM/issues/4891#issuecomment-7732950655):
   `rekey.py` writes into each member `assumed`, naming the ATOM digest and software stack
   it was measured at, or, after a note the member states already, those it is re-keyed
   from, so each term `compass/cost/memory/readings.py::MemoryReadings` reads off it is
   declared, never measured (README principle 10), until a `compass measure memory` start
   at the head replaces them (#4919).
3. **Enough coverage**, judged in two parts, as the
   [fourth ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6857982216) has
   it. Before the search, from the configuration alone: the law has a decode vector for
   every rung the capture ladder schedules
   (`atom/compass/runner/overrides.py::schedulable_ladder`), and for the eager rung where
   the scheduler's bound passes the widest captured size, since the law refuses a decode
   step at a rung it has no vector for (`atom/compass/backends/step_linear.py`); `compass
   run --check` names each such rung. Failing: *calibrate*, the rungs listed. After the
   search, each point reports its extrapolated share of steps from its own simulated
   steps: a step outside a vector's hull, such as a context past the law's longest record,
   is priced by that vector and never refused, counted apart (`08` D49), and its point is
   no coverage report (`08` D50.1). No priced run is added before the search, and a shape
   outside the records that is no rung, such as that context, reaches no record list this
   round.
4. **Accurate enough**, as the
   [fifth ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6869501859) has it: the
   fit reports `08` D47's three figures, on totals, holding out the step that contributes
   most and the median per step, per kind, a drafter's draft included, as
   `atom/compass/validate/cost.py` computes them, over each of its leave-one-run-out folds
   (`atom/compass/backends/step_linear_fit.py::mark_held_out`), the held-out run's steps
   priced by the law fitted on the others. Each run is taken alone, as `08` D47 grades a
   run's own step sequence. A law with any figure past #627's 5% gate fails. One whose
   records ran at the head's digest is *refused*, the run, kind and figure named, since a
   calibration of the same configuration takes the same record list (D113) and refits the
   same miss; one re-keyed from an older tree is *calibrate*. The check tells them apart by
   the records' ATOM digest, `records_atom`, which the fit writes into the law beside its
   host key and re-keying leaves alone, since a re-key moves only the host key's `atom`; a
   law that states none counts as re-keyed. A law fitted before the fit reported the
   figures, as the shipped DeepSeek-V4-Pro laws are, gains them in a commit to its law
   file, on the head's fit, CPU only, its provenance saying so: each source its `sources`
   splits the vectors over is folded with that source's own records, form and options, as
   `sources` and the provenance state them, and a law with no `sources` as one fit. A law
   with no figures is *calibrate*. **A side pair's laws** (D123) report their figures and
   are neither refused nor sent to calibrate for them: IRSW4's Cell C 2P2D validation,
   −15.3 ± 1.2% over six seeds, accepted on #4479, stands for this requirement on a pair's
   laws, as the
   [Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7473817973)
   has it. A pair's law is fitted on two records, so each fold prices one record by the law
   fitted on the other alone, and IRSW4's prefill step law misses there: +15.9% on prefill
   totals in one fold, −98% and −99% on draft totals in both (LLM-Booster#799's package,
   `provenance/fits/c07/steps/step_linear_law.json`). A pair's laws are those the
   `pair.json` of their calibration names by token, in the store the law is read from
   (D123); a law whose `pair.json` the check cannot find keeps the
   gate, as it would run without the switches the validation ran under. Every other law
   keeps the gate.
5. **A P/D prefill side's relay** (D123): its host laws hold the `relay` term, which only a
   record of its side pair times. Failing: *calibrate*, with its side pair's calibration.

**Reason.** Each requirement guards one way a reused law stops matching the subject it was
fitted on, and one check outside the search gives every caller one answer. A law fitted at
an older tree and a user on one miss a key alike; only the head's digest, read from the
integration branch apart from both, tells which is behind. A point the search has not run
has no steps, and a law's own records lie inside its hulls, so only its rungs can be judged
before a run. A law the head's fit misses with cannot be calibrated into passing, so it is
refused, not sent round again. Readings are measured, not calibrated: a law's records take
hours, and a second law at a borrowed law's key is refused by the store. **Basis.** The
owner on #3355 and #3363: the
[third ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6854911957) tells the
head by ATOM's digest, the
[fourth](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6857982216) judges coverage in
two parts, the [fifth](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6869501859) sets the accuracy bar, and the [Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7473817973) lets IRSW4's validation stand for it on a side pair's laws; `07` D41, D43; `08` D47;
`atom/compass/backends/step_linear.py`, which refuses a rung with no vector and
extrapolates outside a hull; README principle 10; #2594, under which `compass
run` takes a law file's step law and host laws at the key the file states
(`atom/compass/drive/runfile.py::resolve`); #2899's head-only rule; `13` D80, under which a
backend fitted under another engine configuration refuses to run.

**Rejected.** Comparing commits to tell the head: it also refuses every tree that differs
from the head only outside ATOM's Python and the runtime's and the shims' real-run code, most trees and
most Compass code tasks' own among them, though each reads the head's keys; in the week to `671e2ac9d`, 250 integration
commits moved the tree and 8 moved the digest (`07` D41). A re-keyed copy of a store law
published at the head's key: it would answer as fitted at the head, the re-validation
#2311 designs; IRSW4's set for cell X alone is re-keyed so, checked by one real record
(requirement 2). For that set, the checked-in law file requirement 2 otherwise takes: each
later commit re-keying the checked-in laws would carry it to the next head unchecked
(`tests/compass/test_platform_keys.py::test_every_checked_in_law_stamps_this_trees_atom_digest`
holds each to its tree's digest alone), its `pair.json` would have no store to sit in, and
its entries are another user's, to copy into the tree only with their owner's leave. A priced run per point before the search, `trace steps` and the coverage
check as `07` D37 answers a new workload: it adds a run per point beside the search's own,
which the fourth ruling rules out. The folds' steps pooled into one figure per kind: a
run priced high and one priced low cancel in a pooled total, where each run's own shows
both (README finding 2).

---

## D113. Calibrating what the search lacks

**Rule.**

- **The record list.** For a configuration missing a law or a decode rung, the step
  linear backend derives the records from the configuration alone: from its capture
  ladder, the concurrencies and the decode rungs, each recorded from every trajectory's
  first turn (#1840), and the trace runs. `compass advice` prints them as one
  `calibrate.sh` command with every argument and its expected time, unknown for a
  configuration never calibrated. Planning sits beside the backend (`07` D37).
- **`calibrate.sh`** publishes into the shared store `STORE` names, or, with none named,
  its own `store/` as today; its `GPU` names every card the configuration uses, as
  `--gpu` takes them; each step appends its start, end or failure to `status` in its
  output directory (`cal/<config>/` under the search's OUT), which `compass advice`
  reads; a failed calibration resumes where it stopped. The guide runs it under `setsid`
  or `nohup`, its exit trap unchanged.
- **A P/D configuration** is calibrated a side pair at a time, by IRSW4's records of the
  pair and both sides' fits, one `scripts/compass/pair/calibrate.sh` command (D123). Both
  sides publish into one store, since its candidate's runs read the one store holding both
  sides' inputs (`atom/compass/drive/reuse.py::stores`): the shared one when it holds
  neither side's law at its key, else the calibration's own; a later candidate over the
  same side pair names that calibration, as on one server
  (`atom/compass/advice/check.py::_borrowing`), with no readings command of its own where
  its readings key is the calibration's. Both sides take cards of one node: a
  configuration whose sides take more cards than one node holds gets why no command
  serves, as a deployment across two nodes is not one command, and lends no side.
  D116's A and B were calibrated before D123, by `calibrate.sh`'s 1P1D record list, each
  record a `deploy.sh record` of both sides (#4053, #4256), which stays a command a user may
  run; scenario 5 walks them.
- **A readings gap is measured**: `compass measure memory` for the point, the command
  `compass run --check` prints, into the store its candidate's law is read from, the
  shared one for a checked-in law.
- **No top-up in place.** A store entry is immutable, a second publish at its key
  refused, and `calibrate.sh` takes no record once a fit has run: a configuration lacking
  a decode rung is calibrated again, old records with new, in a new output directory and
  into that calibration's own store. Every configuration that borrows its law, as
  MiniMax-M3's LMCache arms borrow their base arms' (D117), has its
  readings measured into that store too, `compass advice` printing them with the
  calibration command. A readings key holds no ATOM digest, so after an ATOM change an
  entry measured before it still holds its key: a calibration or a readings measure that
  meets one publishes into a new store too. The reuse check looks a candidate up in the
  latest store holding all its store inputs, a new one before the shared one, and the
  candidate's runs read that store; `compass run` keeps its one `--store`.
- **Timing.** Each calibration records each step's wall time (the warm record, `measure
  memory`, each record, the trace runs, `fit steps`, `fit host`) and its node-hours.

**Reason.** The backend whose law prices the steps knows which it lacks; an immutable
entry cannot change under a run that read it, so a gap is filled by a new law beside the
old one, and a borrower's readings go with it, or its one store would keep it on the old
law; the timing sets fitting-efficiency targets (#2678). **Basis.** The owner on #3355 and
#3363; `07` D37, D41; #2317; #1840; `atom/compass/artifacts/store.py`, whose entries
refuse a second publish; `atom/compass/artifacts/keys.py::OWN_FIELDS`, whose readings key
holds no ATOM digest; `atom/compass/drive/gpu.py::add_gpu_flag`, whose `--gpu` takes a
list.

**Rejected.** Topping a law up in place, the new records fitted into the configuration's
existing entry: store entries are immutable and `calibrate.sh` refuses a record once a fit
has run, and #3355 defers changing either.

---

## D114. Profiling: the per-request split and the op-family split

**Rule.**

- **The per-request split**: each request's queue, prefill, KV transfer and decode time,
  both 1P1D sides mapped to one request, and its LMCache store and load, read from the
  step record (`dp<r>.jsonl`), a P/D run's `transfers.jsonl` and aiperf's per-request
  export, which simulated and real runs both have, so one code path serves both. A real
  forward's entry and return are its record line's; a simulated one's are on its cost
  line, the engine's clock at its entry and that plus its charge. Every run writes it
  when it ends, into its own file in its run directory, never `summary.json`, changing
  none of the run's results: `client.sh --stop` for an instance, as it stops `compass
  run` or `compass record`, `deploy.sh` for a deployment, both sides joined. The
  segments run from the request's send to its first prefill forward's entry, to its
  final prefill chunk's return, to its decode side's first forward's entry, to its end
  at the client, so they sum to its end-to-end latency within the clock's resolution. A
  real deployment's decode node's clock is joined to its client's, the bounds its
  forwards and first tokens set stated in the file. On a real run its TTFT, from the
  send to the return of the forward that hands its first token over, matches aiperf's
  within a tolerance measured first; off a pipeline, the ATOM runner a client's tokens
  come from hands an output-producing forward's tokens over at the return of its rank's
  next one. A run the split cannot be made for gets the reason in its file, a
  pipeline's among them. Its format, `request_split.json`: each request aiperf finished
  as an `atom-benchmark/v1` request record with its segments, that TTFT, its LMCache
  tokens loaded and stored and its response id; every other request with why; the
  clock.
- **The op-family split**, op level only: the prices per op kind a `compass run
  --op-graph` run holds per step (`op.<kind>` in `dp<r>.cost.jsonl`), summed per step
  phase into MoE, attention, dense GEMM, collectives, norms and elementwise, and other,
  with no recomputation or estimate. Each phase's families reconcile with its predicted
  time, a remainder listed with its cause: host time, its steps' charge less their priced
  device time, which under a host law holds the DP group's slowest device end, and the DP
  group's slowest rank, their `group_s` less their charge; a refused op is reported as
  coverage. A term no one op kind holds shows whole with the reason, since a split by
  kind would estimate it: a TBO step's one `op.tbo` term, the finish time of its two
  micro-batches on a compute and a comm stream, and a `resource_bound` `Par`'s
  `par.resource_bound`, one roofline over its branches' summed work, which a run with a
  price list charges only where it is at least as long as the longest branch. That term
  hides the kinds it holds, so their families read short where it is charged until the
  split files a `Par` under one
  ([#3706](https://github.com/jgong5/ATOM/issues/3706)). A step-level run says it has no
  op split.

**Reason.** The split says where a request's time went, the same way for a simulated and
a real run; the op split adds no estimate. **Basis.** The owner on #3355; `01` D3.5;
`08` D50.1. #2763's one-off script split TTFT only and is not in the tree.

**Rejected.** The split inside `summary.json`: a run summary copies no latency of the
simulated system (`01` D3.5, rule 4).

---

## D115. The dashboard and the per-run report

**Rule.** Two static HTML views, served by no server, reading files and never calling the
search's or profiling's code.

- **The dashboard**, the search's `dashboard.html`: the frontier curves, then each point
  with its SLO mark (D111), opening its run's report; no point ringed and no
  recommendation's section, as no space has one. The main chart draws throughput per GPU
  against interactivity, both definitions of each switchable, with TTFT, total
  throughput, GPU count, versions and law sources. Each point carries two
  marks, its grading state (graded, ungraded, coverage report) and its pricing-method
  shares under `08` D50.1's names; a point with a refusal is grey with its reason. An
  optional reference layer, labelled with its source: none on the development template
  (D116), whose recipe publishes no results; on MiniMax-M3, the M3-Agentic stage's
  per-point verdicts on mi355-gpu-40, as another platform; never InferenceX's MiniMax-M3
  points. The layer is
  the file `compass advice --reference` names, its source and its curves, each point's
  metrics under the result table's names, so no code branches on the model. The page is
  Compass's own (`atom/compass/advice/dashboard.py`), its four views drawn when it is
  written and switched with no script; ATOM's Benchmark Dashboard was tried first and
  serves neither mark (T111, below).
- **The per-run report**, `report.html`, which every run, simulated or real, writes into
  its directory when it ends: the run (configuration, machine, ATOM tree, law sources
  from `run.json`, workload); headline metrics by #3264's code, as the dashboard computes
  them, and the speed ratio; trust, from `summary.json` (method shares of seconds,
  refusals, extrapolated and fallback steps as shares of steps, whether it is a coverage
  report); a graded cell's grades, from the `grades.json` that `python -m
  atom.compass.validate CELL...` writes into each cell it grades, the table it prints,
  rendering again the `report.html` of each run in that cell, since a run writes its own
  before grading; the per-request split, beside the real run's when the cell has one; the
  op-family split on op-level runs. Each number comes from a file in the run directory or
  its cell's `grades.json`, a part with no data says so, and the page changes none of the
  run's results. It links `prometheus.html`, or quotes `prometheus.txt`.
- **The Prometheus report**, `prometheus.html`, which every simulated run writes beside
  `report.html` when it ends (`python -m atom.compass.report.prometheus OUT`, after the
  split and before `report.html`): ATOM's CI report, `export_report.py` imported unchanged
  from the run's source tree, its panels for the run's deployment kind (`pd` when OUT holds
  `prefill/` and `decode/`, else `standalone`) over the run's series (`11` D74) from their
  first instant to the first grid point at or past their last, as CI's
  `wait_for_final_scrape` ends its query, at CI's 5 s step and `max(60, 4 x interval)`
  window, the interval the shortest step between two instants of one file, each file's
  last step left out, since its final sample lands under one interval after the timer's
  last (`11` D74). Each sampler's file is decompressed, since promtool reads no gzip, and
  backfilled by promtool into one TSDB that a Prometheus with no scrape
  serves to `collect_report`; both come from `collect_metrics.py::ensure_prometheus`, which takes a
  `tool` argument, reads `ATOMESH_PROMTOOL_BIN` beside `ATOMESH_PROMETHEUS_BIN`, and reuses a
  tool it extracted into the directory it is given, here `~/.cache/compass/prometheus-3.5.0`,
  so a node downloads the checksummed 3.5.0 archive once and one that cannot is given both
  binaries beforehand. Each file lands there under its name only once whole, written under
  a per-process name and renamed, the archive once its checksum holds, so `compass
  advice`'s parallel points, each stopped by `client.sh --stop`
  (`atom/compass/advice/simulate.py`), never run another's part-written tool; two racing on
  a node's first use each download the archive. The page says it is simulated through the
  data it renders: its title ("Simulated agentic PD inference report", "Simulated agentic
  aggregated inference report"), its notes (the simulated clock from the run's start shown
  from 1970-01-01 00:00 UTC, the GPU panels' predicted target device time on TP rank 0,
  any frontend or engine member with no file, any family it queries that the sampler's class table lacks, `11`
  D77), and the two GPU panels' label and description, which say predicted (`11` D75). A
  deployment's Overall
  TTFT, the router's `mesh_router_ttft_seconds`, stays empty and the notes say why: the
  router times it on the wall clock (`atom/mesh/src/observability/ttft.rs::track_http_ttft`),
  and the client's TTFT is on `report.html`. Its data goes to `prometheus.json`, from which
  `export_report.py --input-json` rebuilds the page. When none can be made (no series, a
  real run's included; no tool and no download; no `export_report.py` in the tree; a backfill
  or query that failed), `prometheus.txt` says why. It exits 0 either way; `client.sh` and
  `deploy.sh` report a failure and keep their exit status.

**Reason.** A static page travels with its run; reading files keeps the views apart from
the code they show (D108); two marks keep an ungraded or guessed number from reading as
measured. CI's own report shows a simulated run in the view a real run's is read in,
from series sampled on the simulated clock. **Basis.** The owner on #3355; `08` D50.1;
`11`, which owns `/metrics`; `atom/compass/validate/__main__.py`, which prints its grades
and writes none; for the Prometheus report, the owner's answers at #3584's plan review (no
Compass report for a real run; predicted GPU panels; the tools fetched or placed, a missing
one not failing the stop), and `export_report.py`'s public `collect_report` and
`write_report`.

**Rejected.** ATOM's own report in place of `report.html`: it plots Prometheus series and
holds no run, law source, trust or split, so it sits beside it. ATOM's Benchmark Dashboard
(`.github/dashboard/index.html`) for the search's dashboard (T111, settled by
[#3465](https://github.com/jgong5/ATOM/issues/3465)): its points are CI benchmark entries
from `data.js`, with no field for a grading state, method shares or a refusal; its
Disaggregated view (`renderAtomeshPerformanceTab`) switches between InferenceX's two
interactivities, but draws the throughput of the tokens served alone, with
no computed-token throughput; a point links only an `https://` URL (`safeHref`), never a
run's `report.html` beside the page; and it loads Chart.js from a CDN, so it draws nothing
offline. Each would change ATOM's CI page for one Compass view. For the Prometheus report:
moving `export_report.py` into `atom/`, which moves CI's module and its test for a caller
that imports it in place; reimplementing `rate` and `histogram_quantile` in Python, a second
copy of PromQL that drifts from CI's numbers; a "SIMULATED" badge in CI's page, an edit to
CI's template for what the title says; a router TTFT built from aiperf's, a client
measurement under the router's name; CI's `metrics/` layout, a second `report.html` in one
run directory; writing it after `report.html`, which could then only link a file it
cannot know exists; a grid shifted to end on the last instant, which then starts after the
first, unlike CI's from the benchmark's start; the interval read from
`ATOM_METRICS_UPDATE_INTERVAL_S`, which in the report's environment under `client.sh` need
not be the server's (#3630); and a lock around the tools' download,
which a killed report leaves blocking every later one, against a download each node makes
once (#3611).

---

## D116. The development template: MiniMax-M3.1-Flash's 1P1D recipe on pit2's MI355X, graded on held-out real runs

**Revised 2026-11-28, 2026-11-30 and 2026-12-02 by the owner's decisions (`16` D95.3):** the
template is #4145's at ROCm/ATOM `0368ec741`, decodes A and B, on one node. Its held-out
points are graded by `08` D45.1 on three spaced rounds, as `08` D50's M3 adoption set, and
it is M3's adoption exit, at the commit decodes A and B bind on the integration branch.
The open design PR #4171 carries the recipe revision.

**Rule.** The search, profiling and views are developed on MiniMax-M3.1-Flash's one-node
1P1D recipe,
[ROCm/ATOM `b32dca87` `recipes/mesh/MiniMax-M3.1-PD-PP4-MooncakeStore.md`](https://github.com/ROCm/ATOM/blob/b32dca87380cd1ed8dcbd975516a3f603c4bc8bc/recipes/mesh/MiniMax-M3.1-PD-PP4-MooncakeStore.md),
in its two decodes, under the `agentx` workload (`06` D35.1) at 1, 2, 4, ..., 256 clients,
256 the most either decode admits, on pit2's MI355X nodes (pit2-p03-gXX). Only its
held-out points are graded and entered in `08` D50, as the revision above states; every
other point reads ungraded. Its space file writes the decodes as the values of one
dimension and the prefill in `common` (D110).

| # | Prefill, GPUs 0-3 | Decode, GPUs 4-7 | Recipe | Law |
|---|---|---|---|---|
| A | PP4 x TP1 (`VLLM_PP_LAYER_PARTITION=16,16,16,12`), DSpark k=7, eager; a Mooncake Store its prefix tier (`ATOM_KV_OFFLOAD=mooncake_store`) | TP4 with indexer CP (`ATOM_M3_INDEXER_CP=1`), DSpark k=7 | `minimax_m31_pd_store/`: `store.sh`, `prefill.sh`, `decode.sh` at `MODE=tp4`, `router.sh` | calibrated anew, both sides |
| B | A's | DEP4: DP attention, MoE EP4 over MoRI, `--dp-load-balance least_requests` | `decode.sh` at `MODE=dep4`, with ROCm/ATOM#3563 and ROCm/ATOM#3564 | the decode calibrated anew; the prefill's law and readings A's, at the same keys (D112), which B's calibration borrows and publishes beside (D113) |

Each takes the recipe's arguments and variables, with `FORCE_AL=4.04` on both sides as its
benchmarks set it, since a simulated step draws its drafts from a declared acceptance; a
fractional stated length has the gaps #3355's template lists, ungraded here. The
departures:

- **Capture sizes** thinned to powers of two, A's to 256 and B's to 64 a rank, against the
  recipe's 32 and 20 sizes: each decode rung is one record (D113), so the calibration
  takes about a third of the node-hours, as the
  [#3468 Ruling](https://github.com/jgong5/ATOM/issues/3468#issuecomment-6944202685)
  thinned the earlier template's.
- **The P/D options.** `deploy.sh` fills each side's `--kv-transfer-config` and merges
  into it that side's KV setting, `PREFILL_KV_EXTRA` or `DECODE_KV_EXTRA`. The space file
  sets both in `common`: the prefill's chunked transfer and the decode's `pd_admission` and
  `ib_device`. `compass advice` starts `deploy.sh` under them (`check.KV_EXTRAS`, #4527),
  so a simulated run is chunked (`kv_chunked`) and its decode admits under `pd_admission`,
  both of which the simulated connector carries (#3720). The records the calibration
  `compass advice` prints take both too: the space's `common` variables, alike on both
  sides, precede its `calibrate.sh` command (`lacking.deployment_calibration`), whose
  `deploy.sh record` merges each into its side's real kv config, every key but the role,
  connector and port the script sets. A calibration run by hand under neither setting
  records without them.
- **`OFFLOAD_PROFILE=1`** only in the Store's two profiled records (`01` D6.2's
  calibration).
- **The router** takes Compass's flags (D109), without `--dp-aware`: ATOM's
  `least_requests` places B's requests, as the recipe's default `POLICY=random` does;
  `dp_sticky` waits on #3496.

The space file's machine names a network file of pit2's NICs, so `compass advice` starts
the decode apart under its own variables and prices the KV on that link (D109), as the
recipe moves it through the NICs (`MC_DISABLE_HIP=1`); every point takes the Store's
`mooncake_store` entry (D110).

**Calibration**, on pit2 under a gpool lease of a whole node, at the integration head once
it holds the recipe's ATOM (below):

1. pit2's platform readings (`compass fit device`) and a network file of its NICs, probed
   as `atom/compass/networks/crs005-013-ionic.json` was; the Store's master and owners as
   `store.sh` starts them.
2. An environment check: each configuration served once by the recipe's scripts and its
   200-question GSM8K check run; one that does not serve leaves the template until it
   does.
3. A: the warm record; both sides' readings, the prefill's with the Store on; D113's
   records at A's rungs and the prefill's trace runs; `01` D6.2's two profiled prefill
   records for the Store's entry. The fits run on CPU, after the lease.
4. B: the warm record, the decode's readings and its records, published into the store
   A's calibration publishes into; the prefill's law and readings are A's there (D113).

At the thinned rungs A takes about 7 node-hours and B about 4.3, against about 20 and 12
at the recipe's; the environment check about 1, estimated; step 1 is untimed. Derived
from #3468's steps on DeepSeek-V4-Pro at crs005, a record 2034 to 2059 s and the warm
record 907 s measured
([#3468](https://github.com/jgong5/ATOM/issues/3468#issuecomment-7001160408)), readings
0.1 h and a trace run 0.15 h estimated; `calibrate.sh`'s `status` records the real hours
(D113).

**What Compass lacks**, read at the integration head, each with its task:

| Lacks | For | Task |
|---|---|---|
| ATOM main `a62134f99` and image `nightly_202611240650`: the branch's upstream base, `b7b5ec3f2`, has neither MiniMax's PP-to-TP PAGE staging, nor `pd_admission`'s decode reserve, nor the shared kv_store layer | A, B | #4047, a sync |
| the upstream tip holding ROCm/ATOM#3563 and ROCm/ATOM#3564, which B waits for. No Compass code: the step linear law prices DP-attention ranks, their experts over the group (`run/__init__.py::runner`), as DeepSeek-V4-Pro's DPA8-EP8 law (`scripts/compass/laws/`) does | B | #4048, a sync to that tip, checking DEP4 |
| a pipeline with a drafter, refused on a stale reason (`runner/overrides.py::NonAllocatingRunner._build_and_load_model`) | the prefill | #4049 |
| a step linear law of a pipeline stage: `_group_step_seconds` refuses one, `fit steps` reads stage 0 alone, `record --trace` refuses PP; designed in `09` D54.1 | the prefill | #4066 to #4071 |
| the Store under a pipelined prefill, which `01` D6.2 refuses, its entry one chunk size for every writer | the prefill | #4051, a design |
| a space file naming the Store's entry | A, B | #4052 (D110) |
| a 1P1D calibration through `calibrate.sh` (D113) | A, B | #4053 |

`compass advice`'s check starts every point (D109), and whatever MiniMax-M3.1 forces to
change there is filed as a defect, as for MiniMax-M3 (D117). A does not wait on #4048.

The configurations cut from it can come back: DeepSeek-V4-Pro's S1 (TP8, MTP3), S2 (DPA8,
MTP3, TBO), S5 (S2 with LMCache), P1 (1P1D TP8) and P3 (1P1D DPA8), with S3, S4, P2 and P4
to P7 cut before them; and the recipe's `MODE=mega`. DeepSeek-V4.1-Flash, which #3468's
Ruling of 2026-11-19 named, never entered it.

**Reason.** The owner's Rulings on #3670 move the template to pit2's MI355X under the
team's GPU pool, crsuse2-m2m-v3-005 staying reserved for stage 3d/3e
([first](https://github.com/jgong5/ATOM/issues/3670#issuecomment-7127634115)), and to
this recipe in its two decodes
([second](https://github.com/jgong5/ATOM/issues/3670#issuecomment-7130535680)),
superseding #3468's move to DeepSeek-V4.1-Flash; nothing more runs on DeepSeek-V4-Pro,
whose calibration the owner stopped on #3468. Both decodes share one prefill, so B's
calibration borrows A's prefill law and B's points reuse it: the template runs a new law
and a borrowed one, and A against B puts the
recipe's own comparison, TP4 against DEP4 on one AgentX workload, on its frontier.
**Basis.** The Rulings; the recipe and its scripts at `b32dca87`; D112's keys
(`atom/compass/drive/reuse.py`, `atom/compass/drive/lacking.py::_producer`); D113 and
`atom/compass/backends/step_linear_plan.py::records`; `01` D6.2.

**Rejected.** Departing from the recipe where Compass lacks a feature, a TP prefill or one
without the Store, to calibrate sooner: the second Ruling names the PP4 x TP1 prefill and
its Store tier among the configurations' parts.

---

## D117. MiniMax-M3: the move, its template and the showcase

**Revised 2026-11-28 by the owner's decisions (`16` D95.3):** the move and the showcase
come after M3, not part of its exit; the showcase's `08` D50 set stays registered for when
it runs.

**Rule.**

- **The move**, once the Compass features MiniMax-M3 needs have landed and the M3-Agentic
  stage's small case (#3265) passes, whatever the development template's work has
  reached; #3256 (`16` D95.1) tracks that support.
- **Our platform.** Laws, readings, offload terms and real runs are taken on the
  development nodes at one frozen commit, which the template's space file states (D110):
  every candidate's law is fitted there, a recalibration included, and the showcase's
  simulations and validation runs run there, since a law's version is the commit it was
  fitted at, not only the code a simulation runs. The M3-Agentic stage runs on
  mi355-gpu-40 at a frozen commit of its own, its spec pinning another aiter (`09d256420`
  against crs005's `41d4d8d7e`) and so another platform key, on another host CPU: its
  code and method are reused, not its laws, readings or real runs.
- **The environment check**, first: each of #3256's arms served once with the
  submission's arguments, as #3258 did on gpu-40: whether it comes up, fits memory at
  `--gpu-memory-utilization 0.95`, has the host memory its LMCache tier pins, places
  across NUMA nodes and reads its checkpoints; an arm that does not leaves the template.
- **The template**: #3256's arms with the submission's arguments as #3256 records them,
  `--max-num-seqs` twice the concurrency, EAGLE3 at `14` D87.1's forced length and the
  `agentx` workload (`06` D35.1), each arm at every concurrency InferenceX ran; a point
  that cannot be priced is a grey coverage report. A law serves each point whose capture
  ladder is a prefix of its own, so an arm's law keyed at its top point serves its lower
  ones (#3275, T113).
- **Calibration** as `16` D95.1's, after the environment check: a base law each for TP4,
  TP4 with indexer CP and TP2, the last two pooling their LMCache arms' records, with `03`
  D13.1's offload terms, only if those arms come up; a readings entry per point; each step
  timed (D113). Every point is priced by the step linear law alone, departing from
  [#3256's ruling](https://github.com/jgong5/ATOM/issues/3256#issuecomment-6822133541),
  which prices the M3-Agentic stage's cells with the step grid beside it because the law's
  records end near 255k tokens a request while the submission serves contexts to 1048576:
  the search runs with no step roofline (D109), while every step grid run composes one
  below its grid (`17` D102), and the coverage check (D112) and the record list (D113) are
  the step linear law's. The `agentx` client sends every cc-trace at full length (`06`
  D35.1), so a step past the law's records is priced by extrapolation, never refused,
  counted apart and shown as its point's extrapolated share (`08` D49), unless the
  calibration records it. If the M3-Agentic stage's grading shows the step linear law
  failing `08` D45.1 where the step grid passes, on a cell the showcase runs, the
  showcase's pricing is a design change before the showcase runs (the
  [fourth ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6857982216),
  correcting the second's last sentence).
- **The showcase run**: `compass advice` on that template, the model differing only in
  the space file, no search, profiling or view code branching on it; whatever MiniMax-M3
  forces to change is filed as a defect; an op-family split only where the op-level
  backend prices the cell (#3126 records MiniMax-M3's sparse layers as missing at op
  level). Its CPU time, the machine stated, is set against an InferenceX-style sweep's GPU
  time, 3600 s a point plus the measured start cost.
- **The showcase validation**, an `08` D50 set registered and frozen before it runs, its
  two configurations read from the search's result rows (D111): at the concurrency of the
  row with the most throughput per GPU, InferenceX's, among those meeting the SLO with no
  refusal, that row's configuration and another configuration's row there by the same
  rule. Each runs real three times on the development nodes, spaced (`08` D45), 3600 s
  each as the `agentx` workload runs. Each cell is graded by `08` D44, and their real
  order by throughput per GPU, InferenceX's, is compared with the simulated one: it
  matches, or the gap lies within the real runs' spread and is reported undetermined.
  Each point also reports its `08` D45.1 verdict beside its grade, reported and not
  gated, to compare with the M3-Agentic stage's step linear verdicts, a simulated run's
  hit rates being its engines' own counters across the client run (`08` D45.1, #3326).
  The M3-Agentic stage's verdict on the same arm at the same concurrency stands beside
  too, labelled as another platform. The simulation is not
  compared with InferenceX's published results. How calibration and grading divide the
  traces is T112.

**Reason.** MiniMax-M3 is ATOM's AgentX submission to InferenceX, for which the M3-Agentic
stage builds what Compass needs, so the search is shown on a space users deploy; a law is
keyed to its platform and host; the two rows a user ranking by InferenceX's metric reads
first are where a choice turns, and their order is what real runs confirm. No search
recommends (D111), so the set's rule reads the rows, as D140's A2 reference does.
**Basis.** The owner on #3355 and #3363, the second ruling settling the pricing and the
overlap verdict and the fourth what a step past the law's records costs and when the
pricing is reopened; `16` D95.1; `08` D44,
D45, D45.1, D49; `14` D87.1; `03` D13.1; `06` D35.1; `17` D102; for the set's two, the
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746), D140
and `08` D50.

**Rejected.** Pricing with the step grid beside the step linear law, as #3256's ruling has
the M3-Agentic stage do: it reaches the step roofline the search runs without, and the
coverage check and record list that complete a law are the step linear law's; the stage's
grades reopen it. Two points the owner chooses when the set is registered: `08` D50's row
would name no configuration until then, and the same rows could give another set.

---

## D122. A calibration carried to a CPU machine as one bundle

**Rule.**

- **The bundle** is a directory B: `store/`, an artifact store holding a byte-for-byte copy
  of each entry the exported command's run reads, its `entry.json` included; `inputs/`,
  each file the command names outside the tree; and `manifest.json`. One bundle is one
  command, a `compass run` or a `scripts/compass/deploy.sh` deployment. The user carries it
  by any copy, and the check below finds a partial or altered one.
- **The entries** are those the run's resolution loads, found by the code `compass run
  --check` runs (`atom/compass/drive/lacking.py::lacking`,
  `atom/compass/drive/runfile.py::build` and `prefill_decode`): per engine config its step
  linear law or step grid bundle and its host laws, each instance's memory readings, and
  the platform readings the spec composes. No probe record, JIT library or record goes in:
  no simulated run reads one.
- **The files** are each one the command names by a path outside the tree: `--network`,
  `--mooncake-store`, `--lmcache`, `--lmcache-offload`, `--step-stub`, a law file
  `--step-linear` or `--host-laws` names, `--device` given as a path, the acceptance files
  of `--acceptance-record` (`<record>/steps/dp<r>.acceptance.json`, as
  `atom/compass/drive/run.py::with_measured_rates` reads them), the router log
  `COMPASS_SIM_ROUTER_LOG` names, and the file each `AITER_CONFIG_*`, `NCCL_TOPO_FILE` and
  `NCCL_GRAPH_FILE` variable names, in the process's environment, a side's variables or an
  instance's `--env`. The variable then names the copy, a side's by an `--env` word put first
  among the own words of each of its instances, since the path of a copy may hold whitespace,
  at which a side's variables are split (below). What the tree holds stays the tree's: a
  datasheet or network file named by its name, a committed platform readings copy, a
  checked-in law file.
- **The command** goes in whole: its run flags; each instance's ATOM arguments and own words
  (`--env`); the router's arguments; and its environment: on `deploy.sh`, `PREFILL_ENV`,
  `DECODE_ENV`, `PREFILL_KV_EXTRA`, `DECODE_KV_EXTRA` and `SEED` as set, and on both commands each variable of the exporting
  process that `atom/utils/envs.py::environment_variables` names, that starts `ATOM_`,
  `OFFLOAD_` or `LMCACHE_` (LMCache reads its own, `LMCacheEngineConfig.from_env` in
  `atom/kv_transfer/offload/config.py`, sizing the simulated tier), `VLLM_PP_LAYER_PARTITION`,
  and those `atom/compass/run/step_grid.py::keyed_env` reads, less `ATOM_HOST_IP`, this
  machine's address, and `ATOM_BASE_IMAGE`, which the image sets to name its base image and
  nothing under `atom/` reads: the image is the user's.
- **Each side's environment.** A deployment's side resolves its laws under the variables its
  instances start with: those its command starts in, `deploy.sh`'s or an `--on` prefix's,
  with `compass_env`'s defaults, then the side's `PREFILL_ENV` or `DECODE_ENV`, then the
  instance's own `--env` (`scripts/compass/deploy.sh::instance`). `deploy.sh run` picks a
  side's hops and ingress (`atom/compass/drive/runfile.py::prefill_decode`, `_picked`) under
  each of its instances' and, as the run file holds one set a side, refuses instances whose
  picks differ, naming both and the field; export and the bundle's check resolve each
  instance so. `--check prefill` and `--check decode` read the side's `PREFILL_ENV` or
  `DECODE_ENV` over the process's, as `13` D80 has them resolve the side as `deploy.sh run`
  starts it; an instance's own `--env` only export and the bundle's check see. A variable
  one side alone runs under goes in that side's variables, never through `--on`:
  `scripts/compass/USER_QUICKSTART.md`'s 1P1D puts the prefill side's `GPU_MAX_HW_QUEUES`
  and `ATOM_NUMA_BIND` in `PREFILL_ENV` and prices its KV on `--network` by
  `--kv-over-network`, the configuration its `--on` prefix gave; `compass advice` runs
  `deploy.sh` under its own environment, neither side's, as `--env` adds a variable and
  unsets none, but each side's KV setting, the prefill side's `PREFILL_KV_EXTRA` and the
  decode side's `DECODE_KV_EXTRA` (`check.KV_EXTRAS`), which the script reads from its own
  environment alone; it gives each side's variables as `--env` words, both settings among
  them, which keep a value's whitespace that `PREFILL_ENV`'s split words lose (D109).
- **The manifest** is one JSON object: `schema_version`; `made`, the export's time and host,
  its tree's commit and ATOM digest and its image's stack, provenance only but for the
  digest, which the check compares first; `command`, `compass run` or `deploy.sh`; `run`, the
  run flags less `--store` and the per-run ones (below), a path inside the tree written
  `{tree}/` and that path, any other into B;
  `args` for `compass run`, or `sides` for `deploy.sh`, each side's ATOM arguments and each
  instance's own words, those of its side's files (above) first; `env`, the exporting
  process's variables as `process` and, on `deploy.sh`, `PREFILL_ENV`, `DECODE_ENV`,
  `PREFILL_KV_EXTRA`, `DECODE_KV_EXTRA` and `SEED`; `router`; `entries`, each entry's
  kind, token and document
  digest (`ArtifactStore.read`'s `digest`); `inputs`, each file's name and sha256;
  `configuration`, each top-level key of the export's `run.configuration` to `sha256:` and
  the first 16 hex digits of its value's digest, as `step_grid.TABLES` keys a table. `{model}`
  stands for the model directory in every `--model` and in the router's `--model-path`. It
  restates no key or identity an entry holds but `made`'s digest, read before any entry can
  be: each entry restates its own, and the store keeps no second record of a fact
  (`atom/compass/artifacts/store.py`).
- **Export**, on the device machine, is the command a simulation would take with its serving
  replaced: `compass run <run flags> --export B -- <ATOM args>`, or `scripts/compass/deploy.sh
  B export <run flags> --prefill ... --decode ... --router -- <router args>`, B absent or
  empty. It resolves as `--check` does and refuses where the run would not start, naming
  each lacking input with the command that makes it; what the run would refuse step by step,
  as a decode rung with no vector, it carries and prints as `--check` prints it. It refuses
  by name `--op-graph` and `--coverage`, whose entries a run reads by step shape or from
  records; `NCCL_CONF_FILE` among a side's variables or an instance's own, since a bundle
  carries only the settings of the process's file, asking that one naming no file be dropped;
  `--on`, naming the homes of its uses, `--kv-over-network`, which prices the KV on
  `--network`'s link on one node, and the side's variables (above); and a run switch set
  in its environment (below). It needs no GPU. `calibrate.sh`,
  once its store holds every input its configuration's run reads, ends by exporting
  `OUT/bundle` with the run it prints, under the datasheet and PTL its records' `run.json`
  states (`atom/compass/drive/identity.py::identity`), by `deploy.sh export` on 1P1D fitting
  both sides; else it prints that export command with what is left to name: the platform's
  readings to take (`compass measure device`, `compass fit device`), a borrowed side's tokens.
- **Use**, on a CPU machine with no GPU device: `compass run --bundle B --out D -- --model
  DIR`, or `scripts/compass/deploy.sh D run --bundle B -- --model DIR`. `--bundle` replays
  the manifest's command, its store `B/store`, each file from `B/inputs/`, a variable that
  names one (above) set to its copy, and each `{model}`
  the user's DIR, under the user's environment less each variable the command records
  (above) and `PREFILL_ENV`, `DECODE_ENV`, `PREFILL_KV_EXTRA`, `DECODE_KV_EXTRA` and
  `SEED`, with the manifest's set. Each command
  replays its own kind: `--out` beside a `deploy.sh` bundle is refused naming `deploy.sh D
  run --bundle B`, and `deploy.sh` refuses a `compass run` bundle naming `compass run
  --bundle B`, as the script owns a deployment's authority (`13` D80). It takes the place of
  every run-file flag, instance, ATOM argument and router argument it replays, each refused
  beside it naming both values, as `--join` takes the place of the run-file flags (`13`
  D80). The user's stay beside it: `--out`, `--check`,
  `--model`, and the flags whose run-file keys are per-run
  (`atom/compass/run/__init__.py::PER_RUN`): `--local-grants`, `--wide-local-grants`,
  `--ids-by-ref`, `--select-serve` and `--store-paired`, each or its `--no-` form, and
  `--rare-full-gc`; and, by `23` D169, the what-if flags and the ATOM and router arguments
  a change keeps every key of, a change that moves a key refused naming it. A bundle is
  checked without serving by `compass run --bundle B --check -- --model DIR`, a `deploy.sh`
  bundle too: `deploy.sh` takes no `--check`, so `compass run` checks each of its instances
  as `deploy.sh run` resolves it, under its side's variables (above).
- **The check** runs each time `--bundle` is given, before any server or authority. First the
  tree: the user's tree's ATOM digest against `made.tree.atom`, which export holds equal to
  every entry's by refusing an entry at another, refused naming both and the export's
  commit, before any entry is read, as `ArtifactStore.read` refuses another
  `schema_version` and `Key.of` a key field its kind lacks. Then the seal: each listed
  entry, found by its token (`ArtifactStore.key_from_token`), at its document digest
  (`ArtifactStore.read`), each file at its sha256, and nothing in `store/` or `inputs/` it
  does not list. Then the environment: a run switch set refused, naming it, as export
  refuses one. Then the replayed command's
  `--check` resolution against `store/`, which holds each key to the user's tree, model,
  engine config with its keyed environment, and platform, failing exactly where export
  refuses: a step linear law's scheduled decode rungs with no vector
  (`atom/compass/drive/lacking.py::uncovered_rungs`), which export carries, print as
  `--check` prints them and pass, though `compass run --check` alone still exits 1 on them.
  Last the replay's `run.configuration` against the manifest's `configuration`, each key that
  differs named: a datasheet, network file or committed platform readings copy the user's
  tree holds apart from the export's moves `machine`, which no key holds. A deployment's
  configuration states `kv_chunked` where `PREFILL_KV_EXTRA` turns the chunked transfer on,
  as `deploy.sh`'s run file does, so a replay whose variables lose it is refused naming it
  (#4527). `--check` beside `--bundle` stops there.
- **The user's** are the image, the model directory less its weights, the tree, the atomesh
  build and the workload. The tree is the export's commit or any tree at its ATOM digest
  (D112, requirement 1); the model's `config.json` is held to the entries' `model` key; the
  image is any whose resolution gives the entries' keys, mori importing among them
  (`atom/compass/run/step_grid.py::MORI`); atomesh is built from that tree
  (`atom/compass/run/__init__.py::router_binary`). Two of the user's pass the check unheld
  and may still move a run: Compass's own code, which `atom_digest` leaves out
  (`COMPASS_ONLY`) but for the real-run code of the LP runtime and the clock shims in `compass/core/{runtime,time_shim,zmq_shim}.py`,
  and the tokenizer, since the model key holds `config.json` alone
  (`atom/compass/drive/runfile.py::_model_digest`) and the run only warns on a
  `tokenizer.json` other than the host laws' (`atom/compass/run/__init__.py::tokenizer`). A
  replay equals its source on a tree at the export's commit with the model revision the host
  laws' tokenizer fingerprint names, a deployment's once each instance is renamed to the one
  that served the same requests: each server draws its port at random
  (`atom/compass/drive/serve.py::_held_ports`), and where a node's newest holder leaves and
  others tie on their timestamp, the cache-aware tree picks the next by iterating a map keyed
  by worker URL under the run's fixed hasher (`atom/mesh/src/policies/tree.rs::Node::forget`,
  `determinism::hasher`), so two runs of a deployment of several instances a side number
  them apart, as building this decision found.
- **A carried path is no part of the configuration.**
  `atom/compass/spec/layers.py::composed` names the readings by token and by whether a store
  or a committed copy held them, with no path; `atom/compass/run/__init__.py::configuration`
  leaves out, beside `PER_RUN`, a step grid bundle's `store`, a carried readings' `law` and
  `acceptance_record`, the last named instead by the digest of the acceptance files it reads.
  One configuration then reads as one at any path, a bundle's replay and the run it was
  exported from included.
- **The idle and wake values are recorded inputs**, held by the laws of the side they price
  and fitted from the records that already time them, and `COMPASS_IDLE_DP_GROUP_S`,
  `COMPASS_IDLE_DP_GROUP_PERIOD_S` and `COMPASS_DP_WAKE_S` go. Each term, and what a law
  fitted before does without it:
  - the idle-group dummy's device seconds, in the step linear law, as `idle_group_s` at
    its top beside `decode` (#4380). `compass fit steps` on DP records takes the steps every
    rank ran as a dummy, from each record's first sample to its last, each rank's median
    of their forward's entry to exit, and states the mean of those medians over every rank
    of every record, rounded to 0.1 ms (`atom/compass/fit/host.py::idle_group`); records
    holding no such step name it unfitted. `atom/compass/backends/step_linear.py` prices
    from it, estimated, only at a rung the law holds no vector for, so `--check` names
    stale a law at DP-attention width 2 or more with no vector at the rung an idle group's
    dummy runs at, its one padding row's, or `eager` on a runner capturing none or on a P/D
    producer keeping its drafter whose capture records no query length 1 (#4532), and no
    idle term, and the run refuses it;
  - the dummy step's whole period and the wake, in the host laws (#4341). Without the
    period, the dummy's host segments refuse, as they do with the variable unset today.
    Without the wake, the host laws of a DP member offloading to `lmcache_mp` or
    `mooncake_store`, where `_wake_before_pull` waits, refuse: `--check` names them stale,
    never 0 s.

  Each stale law's refit takes its own records on CPU alone. Among the checked-in laws the
  rules stale none: each DP prefill law there holds a vector at rung 1, where #3689 found
  the idle group's dummies replay, and none was fitted on an offloading DP member's records
  (no law file names `lmcache_mp` or `mooncake_store`). The other switches a run reads from
  its environment, `COMPASS_HOST_QUEUE`, `COMPASS_PREFILL_PHASE_MAX` and the rest, are
  listed in one tuple, those `compass/core/loop.py` reads among them; export refuses
  while one is set, naming it: a bundle carries no environment level (T139).

**The r8 manifest.** The 8P16D calibration of the C1228 recipe, in the store
`/share_nfs/xingjche/x8p16d/laws_r8` at the tokens `fits/x8_c1228_r8/laws.env` names, as
`deploy.sh B export` writes it from the command its in-sample simulation ran (that run's
`run.json`) under the environment its driver script set, once its stale entries are refit
(below): each refit stands where the entry it replaces is shown. `made.at`, `made.host` and
the tree's commit are the export's own; the stack is the image's, here its records'.

```json
{
  "schema_version": 1,
  "made": {
    "at": "<the export's UTC time>",
    "host": "<the device host it ran on>",
    "tree": {"commit": "<the export tree's commit>", "atom": "9b7c3613db8d39be5837f0c6fa82d7ce1e901e8697fa5d272d90fd1d08157464"},
    "stack": {"rocm": "7.2.4", "aiter": "183a6ce66", "rccl": "2.27.7", "torch": "2.10.0+rocm7.2.4.git3d3aa833"}
  },
  "command": "deploy.sh",
  "run": [
    "--kv-over-network", "--network", "inputs/link.json", "--step-linear", "6ab163e889e0",
    "--step-linear", "35b6ec8306d3", "--host-laws", "73d86163b51a", "--host-laws",
    "468d72598857", "--device", "mi355x", "--ptl", "disabled", "--mooncake-store",
    "inputs/mooncake_store_entry.json"
  ],
  "sides": {
    "prefill": {
      "args": [
        "--model", "{model}", "--trust-remote-code", "-tp", "2", "--enable-dp-attention",
        "--enable-expert-parallel", "--moe-backend", "standard", "--all2all-backend",
        "high-throughput", "--dp-load-balance", "share_cache", "--kv_cache_dtype", "fp8",
        "--index-cache-dtype", "fp8", "--gpu-memory-utilization", "0.85", "--max-num-seqs", "64",
        "--max-num-batched-tokens", "32768", "--attn-prefill-chunk-size", "65536",
        "--enable_prefix_caching", "--block-size", "16", "--state-checkpoint-interval-tokens",
        "8192", "--level", "3", "--cudagraph-mode", "FULL", "--cudagraph-capture-sizes",
        "[1,2,4,8,16,24,32,40,48,64]", "--method", "dspark", "--num-speculative-tokens", "5",
        "--tool-call-parser", "dsml_v41", "--dspark-config", "{\"confidence_schedule\":false}",
        "--spec-decode-acceptance-length", "3.51", "--disable-uvicorn-access-log"
      ],
      "instances": [
        [
          "--env", "ATOM_KV_OFFLOAD=mooncake_store", "--env",
          "ATOM_KV_OFFLOAD_EXTRA_CONFIG={\"mooncake_store.master\":\"10.19.0.148:27151\",\"mooncake_store.metadata\":\"http://10.19.0.148:27180/metadata\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.local_hostname\":\"10.19.0.148\",\"mooncake_store.rdma_devices\":\"rdma0,rdma1\",\"mooncake_store.owner_rdma_devices\":\"\",\"mooncake_store.load_pool_mib\":1024,\"mooncake_store.save_pool_mib\":1024}",
          "--env", "OFFLOAD_MIN_LOAD_TOKENS=512", "--env", "OFFLOAD_LOAD_WORKERS=4", "--env",
          "OFFLOAD_COPY_WORKERS=4"
        ],
        [
          "--env", "ATOM_KV_OFFLOAD=mooncake_store", "--env",
          "ATOM_KV_OFFLOAD_EXTRA_CONFIG={\"mooncake_store.master\":\"10.19.0.148:27151\",\"mooncake_store.metadata\":\"http://10.19.0.148:27180/metadata\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.local_hostname\":\"10.19.0.148\",\"mooncake_store.rdma_devices\":\"rdma2,rdma3\",\"mooncake_store.owner_rdma_devices\":\"\",\"mooncake_store.load_pool_mib\":1024,\"mooncake_store.save_pool_mib\":1024}",
          "--env", "OFFLOAD_MIN_LOAD_TOKENS=512", "--env", "OFFLOAD_LOAD_WORKERS=4", "--env",
          "OFFLOAD_COPY_WORKERS=4"
        ],
        [
          "--env", "ATOM_KV_OFFLOAD=mooncake_store", "--env",
          "ATOM_KV_OFFLOAD_EXTRA_CONFIG={\"mooncake_store.master\":\"10.19.0.148:27151\",\"mooncake_store.metadata\":\"http://10.19.0.148:27180/metadata\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.local_hostname\":\"10.19.0.148\",\"mooncake_store.rdma_devices\":\"rdma4,rdma5\",\"mooncake_store.owner_rdma_devices\":\"\",\"mooncake_store.load_pool_mib\":1024,\"mooncake_store.save_pool_mib\":1024}",
          "--env", "OFFLOAD_MIN_LOAD_TOKENS=512", "--env", "OFFLOAD_LOAD_WORKERS=4", "--env",
          "OFFLOAD_COPY_WORKERS=4"
        ],
        [
          "--env", "ATOM_KV_OFFLOAD=mooncake_store", "--env",
          "ATOM_KV_OFFLOAD_EXTRA_CONFIG={\"mooncake_store.master\":\"10.19.0.148:27151\",\"mooncake_store.metadata\":\"http://10.19.0.148:27180/metadata\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.local_hostname\":\"10.19.0.148\",\"mooncake_store.rdma_devices\":\"rdma6,rdma7\",\"mooncake_store.owner_rdma_devices\":\"\",\"mooncake_store.load_pool_mib\":1024,\"mooncake_store.save_pool_mib\":1024}",
          "--env", "OFFLOAD_MIN_LOAD_TOKENS=512", "--env", "OFFLOAD_LOAD_WORKERS=4", "--env",
          "OFFLOAD_COPY_WORKERS=4"
        ]
      ]
    },
    "decode": {
      "args": [
        "--model", "{model}", "--trust-remote-code", "-tp", "4", "--enable-dp-attention",
        "--moe-backend", "standard", "--all2all-backend", "high-throughput", "--dp-load-balance",
        "least_requests", "--kv_cache_dtype", "fp8", "--index-cache-dtype", "fp8",
        "--gpu-memory-utilization", "0.75", "--max-num-seqs", "128", "--max-num-batched-tokens",
        "1024", "--attn-prefill-chunk-size", "16384", "--enable_prefix_caching", "--block-size",
        "16", "--state-checkpoint-interval-tokens", "8192", "--level", "3", "--cudagraph-mode",
        "FULL", "--cudagraph-capture-sizes", "[1,2,4,8,16,24,32,48,64,96,128]", "--method",
        "dspark", "--num-speculative-tokens", "5", "--tool-call-parser", "dsml_v41",
        "--dspark-config", "{\"confidence_schedule\":false}", "--spec-decode-acceptance-length",
        "3.51", "--disable-uvicorn-access-log"
      ],
      "instances": [[], [], [], []]
    }
  },
  "env": {
    "PREFILL_ENV": "AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN MC_LOG_LEVEL=INFO ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_GID_INDEX=1 MC_IB_TC=104 ATOM_MOONCAKE_MATCHED_RAILS=auto NCCL_IB_DISABLE=0 NCCL_IB_GID_INDEX=1 NCCL_IB_TC=104 NCCL_SOCKET_IFNAME=eno0 GLOO_SOCKET_IFNAME=eno0 ATOM_ENABLE_METRICS_DEVICE_TIMER=1",
    "DECODE_ENV": "AITER_LOG_LEVEL=WARNING ATOM_MONO_ENABLE=1 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_SESSION_AFFINITY=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DSPARK_DISABLE_COMPILE=1 ATOM_DISABLE_MMAP=true PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN MC_LOG_LEVEL=INFO ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 MC_NUM_QP_PER_EP=1 HSA_ENABLE_IPC_MODE_LEGACY=1 MOONCAKE_DISABLE_HIP_DMABUF=1 MC_GID_INDEX=1 MC_IB_TC=104 ATOM_MOONCAKE_MATCHED_RAILS=auto NCCL_IB_DISABLE=0 NCCL_IB_GID_INDEX=1 NCCL_IB_TC=104 NCCL_SOCKET_IFNAME=eno0 GLOO_SOCKET_IFNAME=eno0 ATOM_ENABLE_METRICS_DEVICE_TIMER=1",
    "process": {
      "AITER_LOG_LEVEL": "WARNING",
      "ATOM_DISABLE_MMAP": "true",
      "ATOM_DP_SESSION_AFFINITY": "0",
      "ATOM_DSPARK_DISABLE_COMPILE": "1",
      "ATOM_DSV41_MOE_FP8_ACTIVATIONS": "0",
      "ATOM_ENABLE_METRICS_DEVICE_TIMER": "1",
      "ATOM_FRONTEND_PREFIX_HASH": "1",
      "ATOM_MONO_ENABLE": "1",
      "ATOM_MOONCAKE_MATCHED_RAILS": "auto",
      "ATOM_USE_CUSTOM_ALL_GATHER": "0"
    }
  },
  "router": [
    "--dp-aware", "--prefill-policy", "cache_aware", "--decode-policy", "cache_aware",
    "--cache-threshold", "1.0", "--balance-abs-threshold", "0", "--balance-rel-threshold", "1.0",
    "--atom-pd-rank-mapping-policy", "none", "--backend", "atom", "--model-path", "{model}",
    "--disable-circuit-breaker", "--disable-health-check", "--disable-retries"
  ],
  "entries": [
    {"kind": "step_linear_law", "token": "6ab163e889e0", "digest": "sha256:67e408bc3a1e8089a38764d63a9d831f59229681edfb1983e9059cb398918098"},
    {"kind": "step_linear_law", "token": "35b6ec8306d3", "digest": "sha256:745579d736f4ce41af6ba6ccc9bfd75a4c2467c16b9cda59e6a94f23fd68436a"},
    {"kind": "host_laws", "token": "73d86163b51a", "digest": "sha256:f9b3f9e56bf01a79cf2d002940a5932bde0482265c57a5acde57313cdde1c198"},
    {"kind": "host_laws", "token": "468d72598857", "digest": "sha256:99ed4c90cab80b8ea0f03de83a76466769e9a134d42e8de5fad04eb8101ad7f8"},
    {"kind": "memory_readings", "token": "5d3932cd6451", "digest": "sha256:827fa912453247d3fb876a77de7e9521b63ff4716313b4b80e91bc152722c4e7"},
    {"kind": "memory_readings", "token": "6ec3bf6ad9e7", "digest": "sha256:866a10433578098f9dc88c53f9935b30a9a2de94bd720d9d1e6409861ca872df"},
    {"kind": "platform_readings", "token": "7cc5cb34d704", "digest": "sha256:a0d65f981c55f4bb5c41b5d8d614ac4c1e5c319b3618ebeca2613c6e1f821585"}
  ],
  "inputs": {
    "link.json": "sha256:fa429f8002cb29fb86d99609a04768490204a93620a76e4d6c42993a793bdd64",
    "mooncake_store_entry.json": "sha256:c8794a64a64de8be728c58e5ac517d4c6c245196a7fb397ba8eb6d2b334395e2"
  },
  "configuration": {
    "backend": "sha256:f02e4be37dae7256",
    "bound_s": "sha256:5737eea195ae4de0",
    "decode_data_parallel_size": "sha256:4b227777d4dd1fc6",
    "decode_hops": "sha256:51f4c8f2ef6e7899",
    "decode_instances": "sha256:4b227777d4dd1fc6",
    "host": "sha256:44b2a2778b8f03b2",
    "ipc_s": "sha256:4229cd49c012039a",
    "kv_link": "sha256:602af7cd32171a4c",
    "kv_write_req_s": "sha256:35eb6139991e0901",
    "machine": "sha256:bdd5e5c87a096641",
    "mooncake_store": "sha256:f5c6fd43991a3b35",
    "on_refusal": "sha256:839ad40585f204dd",
    "prefill_data_parallel_size": "sha256:d4735e3a265e16ee",
    "prefill_instances": "sha256:4b227777d4dd1fc6",
    "router_in_s": "sha256:4229cd49c012039a",
    "router_s": "sha256:14af13ae3e34736b",
    "step_linear": "sha256:cc343441fd1016fd",
    "step_roofline": "sha256:fcbcf165908dd18a"
  }
}
```

- The datasheet, `mi355x`, is named by name, so it is the tree's; the network file and the
  Store's entry are named by path, so they are `inputs/`. The prefill instances take the
  side's arguments and differ only in their own words, each its pair of NICs.
- Two entries are stale under the idle and wake rules, so export at `laws_r8` today refuses,
  naming them. The prefill law `6ab163e889e0` holds no decode vector and no idle term; the
  simulation set the term by hand, 53.8 ms, the mean of the prefill ranks' median wall times
  over the record's whole-group idle dummies (`fits/x8_c1228_r8/idle.txt`). The prefill host
  laws `73d86163b51a` serve DP members offloading to the Store and hold no wake term. Each
  refit on the same records publishes a new entry, whose token and digest then stand in
  `run` and `entries` in its place; the other entries and both files are unchanged.
- `configuration` is shown as the in-sample run file gives it, less `PER_RUN`; the refits
  move `backend`, `host`, `step_linear` and the prefill side's hops, and this decision's
  notes move `machine`.
- The laws were fitted at `f67c4e4d2`, the memory readings measured at `a2b0c51c5` and the
  platform readings at `9dc0ae90e`; the laws' keys hold the ATOM digest, `9b7c3613...`. Those
  trees predate `--export` and `--bundle`, so both machines run this decision's Compass code
  on an `atom/` at that digest, which the digest allows since it leaves Compass out
  (`COMPASS_ONLY`); that tree's commit is the one `made.tree` names.

**Reason.** A calibration costs GPU hours on one machine, and a search or a simulation runs
on any CPU (D109), so the store's entries, the files beside them and the command they were
resolved under have to reach that CPU together and be found intact there. A copy of each
entry keeps its `entry.json`, so the CPU machine's run certifies it as the device machine's
did and reads measured readings; the command replayed whole makes the keys match by
construction, where a hand-typed one meets a key refusal at best and, on a variable no key
reads, nothing. A path is where an input was read, not what it holds, so leaving it out of
the configuration is what lets a replay be compared with its source. A value measured on a
real run belongs to the artifact fitted from that run, not to a flag or a variable. A side's
laws resolve where its instances run, so a variable one side alone runs under travels as
that side's, and `--on` keeps what only a prefix does, starting an instance elsewhere. The
check asks whether the bundle is what export wrote and resolves here as there, so it fails
where export refused and passes a gap export carried, which the run meets step by step; it
reads the tree's digest first, as entries read only in their own tree's schema. **Basis.**
`atom/compass/artifacts/store.py`, a directory convention with no index, each entry
restating its key and its members' digests; `atom/compass/drive/runfile.py::carried` and
`atom/compass/run/memory.py::carried_by`, under which a law file's readings are read
assumed, which `13` D80 makes ungradeable; `atom/compass/drive/lacking.py`, the
resolution a run meets; `13` D80's `--join`, which
takes the place of the flags it replays; `atom/compass/run/__init__.py::configuration`,
which heads the step table (`atom/compass/detect/determinism.py::StepTable`) and the
summary; `atom/compass/backends/cost.py::idle_group_dummy`, which prices from a variable
no artifact records, and `atom/compass/backends/step_linear.py::StepLinearBackend.price`,
which reaches it only at a rung the law holds no vector for; `13` D78's home rule, D79 rule
2 and D81; #3689, which asks for a fit that samples the idle group's steps, and #4341, the
period's and the wake's; `scripts/compass/deploy.sh::instance`, which starts an instance
under its side's variables, then its own; `atom/compass/drive/runfile.py::_picked`, one host
entry a side; [#4358](https://github.com/jgong5/ATOM/issues/4358).

**Rejected.** `--bundle` standing for the calibration's flags alone, the store, backend, host
laws, platform, network and entries, with every instance's arguments and environment typed
as today: that is what travels by hand now, r8's being eight instances, their own offload
variables and the router's flags, and the keys catch only the keyed part of a mistyped one.
Law files as the carrier, as USER_QUICKSTART's committed laws are: their readings are read
assumed, so no CPU run of them is gradeable, and a law file loads only at the tree its host
key names, which re-keying keeps for checked-in laws (D112, requirement 2). The whole store,
less `jit/`: other configurations' entries ride along, and no list says which serve the
run, so the seal cannot hold the replay to the entries its source read. Recording the idle
and wake variables in the bundle and setting them on replay: it carries the environment level `13`
D79 rules out into one more artifact, and a run without a bundle stays unrecorded. `--on`
carried as its prefix's variables: a prefix is any command, `ssh` among them, which no
bundle replays, and #4358 keeps export refusing it. The bundle's check exiting as `--check`
does: a bundle of a law short of a rung, USER_QUICKSTART's decode law among them, would fail
the check its export passed. A side's hops priced from its first instance's pick, as
`deploy.sh` prices an `--on` decode's today: the run file holds one hops set a side, so the
side's other instances would be priced from an entry fitted under another engine config,
where README principle 6 refuses rather than guesses.

---

## D123. xPyD deployments: x prefill and y decode instances, each side priced by its own designed calibration

Decided 2026-12-06 on [#4483](https://github.com/jgong5/ATOM/issues/4483): the owner's
decision that a P/D block's router is optional; the
[first Ruling](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7454167831), that each
side's laws come from the designed calibration of #4012, not from one 1P1D record at one
concurrency; and the [second](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129),
that the calibration is PerryZhang01's IRSW4 ([#4479](https://github.com/jgong5/ATOM/issues/4479),
landed by #4480): each side pair calibrated from designed real 1P1D records, fitted by its
tools, and xPyD runs under its opt-in terms. Its validation is its own, Cell C's 2P2D, whose
−15.3% residual the owner accepted on #4479. Restated by
[#4492](https://github.com/jgong5/ATOM/issues/4492).

**Rule.**

- **The shape.** A block's `deployment` takes `single` or `<x>p<y>d`: x prefill and y decode
  instances, each a positive integer with no leading zero. `1p1d` is the shape of one each and
  reads as before. A space lists the shapes it searches as the values of a dimension, which
  combine with the sides' settings and the exclusions as any value does; `compass advice`
  searches no range of x or y. Every instance of a side takes that side's block, its
  arguments and its variables, as `deploy.sh` runs one engine config a side, and no block sets
  one instance apart. `per_concurrency` on a shape with more than one instance of a side is
  refused by name: a factor times the concurrency on each instance would give each x or y
  times its share. `candidates.json` states each candidate's shape and each point's instances
  a side.
- **The laws.** Laws are looked up by key (D112), and x and y move none:
  `atom/compass/run/step_grid.py::keyed` holds no instance count or concurrency and reads no
  `--kv-transfer-config`, which `atom/compass/drive/run.py::side_args` adds with the side's
  role and `scripts/compass/deploy.sh` with each instance's `compass_instance` above one
  instance a side. The reuse check judges one instance a side, so every shape over one side
  pair takes that pair's verdicts and calibration. To D112's requirements it adds a fifth:
  a P/D prefill side's host laws hold the `relay` term, which only a record of the pair
  times; without it the side is *calibrate*, since a run would charge each relayed request
  nothing (`atom/compass/run/__init__.py::relay`), and its command is the side pair's
  calibration below. That calibration's prefill host laws hold the term, fitted from each
  record's `prefill/` beside its `decode/` (`atom/compass/fit/host.py::host_laws`), and a
  run reads it under IRSW4's `COMPASS_RELAY_LATENCY=fixed` too
  (`compass/core/loop.py::_stamping`), so the requirement still holds: a prefill law
  fitted on one server, or a law file, lacks it. The fourth requirement, as the
  [Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7473817973)
  amends it, holds a side pair's laws to IRSW4's Cell C validation in place of the 5% gate
  on their fold figures, which they report (D112). The check tells a pair's laws by the
  `pair.json` that names them, which only the pair's calibration, or the re-key of IRSW4's
  laws below, writes, beside the switches that validation ran under; any law fitted from a
  prefill record beside its decode record would also take D116's A and B, which keep the
  gate.
- **A side pair's calibration** is IRSW4's: designed real 1P1D records of the pair,
  both sides on cards of one node, each one `deploy.sh record` serving its points one after
  another, drained between, so a step belongs to one client run, and the fits of
  `scripts/compass/pair/` on them. Its records, as IRSW4 took DeepSeek-V4.1's
  (wuhuikx/LLM-Booster#799,
  [how they were designed and recorded](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7453753263)):

  | Record | Points | What reads it |
  |---|---|---|
  | `cal` | the designed segments `sd`, `sp`, `b40`, `b48`, `ldp`, `ldl`, `ldl2`, `pb64`, then the agentx workload at c = 64, 32, 16 and 8 | both sides' step and host laws, `ldl` and `ldl2` as ladder runs and `ldp` for the Store prefixes they restore; `sd`, `b40`, `b48` and `pb64` as the prefill intake's burst runs; the params |
  | `hi` | the agentx workload at the top shares, c = 307 and 256 | both sides' laws; the params |
  | `caladdps` | the top share again, at a seed no other record took | the prefill step law's copy contention alone, never its vectors; the params |
  | `addp` | the designed segment `pbadd` | the prefill loop's and wake's params |

  A designed segment is a traces file `client.sh --traces` sends whole at its plan's
  concurrency: `sd` walks the decode side's capture sizes down from its `--max-num-seqs`,
  `sp` the prefill side's sequences a step, `b<N>` and `pb64` prefill bursts of N and 64 a
  rank, `ldl` and `ldl2` long contexts `ldp` left in the Store through decode rungs 64 to 1,
  `pbadd` short prefills behind a busy step. IRSW4 ran every designed segment on a Store of
  64 units of concurrency, `sd` at client concurrency 512 among them, and each agentx point
  on its own concurrency's.
- **The recipe in the tree**, `scripts/compass/pair/`, IRSW4's tools moved from
  `scripts/compass/fit/dsv41_irsw4/` and taken beyond DeepSeek-V4.1:
  - **A config a model**, `<name>.json`, holds what no argument gives: the model's
    architecture; each record's points, seeds and warm-ups; the designed segments' prompt
    ranges, dwells, long-context levels and the decode step times that pace a ladder; per
    side and law kind the client, burst, ladder and contention runs by point and the
    `COMPASS_FIT_*` switches and flags each fit takes; the prefill side's stated hops,
    `router_s` and `kv_write_req_s`; each params fit's inputs by point; the Store's bytes a
    unit of concurrency and each point's capacity in those units; the run switches.
    `dsv41.json` states IRSW4. A new model's config
    is a person's, as `scripts/compass/calib/README.md` section 6 leaves a new model's
    design, and its validation is not IRSW4's.
  - **`design.py`** writes the designed segments: IRSW4's generators (`design_b.py`,
    `design_pbadd.py`, in LLM-Booster#799's package), each rank count, capture size,
    `--max-num-seqs`, batched-token budget and acceptance read from each side's arguments
    as ATOM's parser resolves them, the rest from the config.
  - **`record.sh`** takes one record: `deploy.sh record` of the pair; a warm client run no
    fit reads, until each prefill rank logs every decode rail ready (`PD_RAIL_READY`), then
    drained; each point one `client.sh` run into `<record>/<point>/`; the Store at each
    point's capacity, mounted by the command `STORE_RESET` names before the deployment
    starts, at its first point's, then emptied, or shrunk, before each point but `ldl` and
    `ldl2`, which keep `ldp`'s objects, and refused where a later point's would grow it;
    each point's JIT gate, which names a point whose server wrote a JIT cache file, one the
    law fits leave out; then the stop and the record's check: commit, ATOM digest, each
    side's engine key, acceptance length, no request without an id. The node's own setup,
    its NICs, NUMA placement, page cache and Store service, stays the user's, as
    `scripts/compass/calibrate.sh` takes `GPU`.
  - **`fit.sh OUT CONFIG [TREE]`** fits both sides' step linear and host laws into the
    store, each from the records and runs the config names, as IRSW4 fitted them: the
    prefill side by `fit_steps.sh` and `fit_host.sh`, the decode side by `fit_v2g.sh`'s
    `sD_A` and `hD_h0`
    ([the recipe](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7452110254)),
    under `MODEL`, the user's checkpoint. `compass fit` runs from `TREE`, by default the tree
    `fit.sh` lives in, as `fit_host.sh` takes its tree; a `TREE` whose ATOM digest is not
    the one the records ran at is refused, where IRSW4's scripts held DeepSeek-V4.1's.
    `graft_law.py`, `rekey.py` and `repro_compare.py` stay, for IRSW4's shipped lineage.
  - **The params**, those of `COMPASS_HTTP_ADMIT`, `COMPASS_HARNESS_AIPERF_START` and
    `COMPASS_P_WAKE`, fitted by IRSW4's `fit_admit.py`, `fit_loop.py`, `aps_fit.py` and
    `pwfit.py` on inputs derived from the records by IRSW4's extractors brought into the
    tree: `derive_start.py` the aps exports, conversation sizes and wakes (`extract.py`,
    `convmeta.py`, `wakes.py`), `derive_admit.py` the cohorts and intake segments
    (`cohort2.py`, `seg.py`; `cohort_adm.py` gives the same cohorts and stays out), both on
    `derive_common.py`'s helpers (`c2common.py`). `fit_loop.py` reads the intake term from the prefill host laws `fit.sh`
    published, and `pwfit.py` the Store's lookup from the Store's entry, where IRSW4's
    held constants. They are written into `OUT/params/`, and `COMPASS_P_WAKE` takes a JSON
    file, as the other two take one (`compass/core/loop.py::http_admit`).
  - **`calibrate.sh OUT CONFIG`** is the one command: each side's memory readings under
    its connector, as `scripts/compass/calibrate.sh` measures a 1P1D side's; the designs;
    each record; the fits; the params; and its `pair.json`, written into the store it
    publishes into as `pairs/<calibration>.json`, beside the entries, where no kind of the
    store reads: the four laws' tokens, the run switches with the params by absolute path,
    each side's covered load, the config and the records.
    Each step appends to `OUT/status` as D113's `calibrate.sh` does, and a rerun resumes.
    IRSW4's records took about 4.5 hours of one node under a whole-node lease, the Store's
    owner on a NIC no rank uses: about 36 GPU-hours. The fits took about 1.5 hours of CPU.
- **The run switches** a P/D point runs under are its side pair's `pair.json`'s: IRSW4's
  2P2D set in `dsv41.json`, `COMPASS_HOST_QUEUE=1`, `COMPASS_DP_DUMMY_NO_DRAFT=1`,
  `COMPASS_TOKENIZER_GIL=1`, `COMPASS_HTTP_INTAKE_ORDER=send`, `COMPASS_DP_WAKE_ASYM=1`,
  `COMPASS_RELAY_LATENCY=fixed`, `COMPASS_HTTP_INTAKE_UVLOOP=1`, `COMPASS_ROUTER_POOL=1`,
  `COMPASS_ROUTER_SEED_FROM_ORDER=1`, `COMPASS_NIC_MODEL=1`, `COMPASS_STORE_OWNER_MODEL=1`,
  `COMPASS_COPY_CONTENTION=load`, `COMPASS_LP_PLACE=2`, and `COMPASS_HTTP_ADMIT`,
  `COMPASS_HARNESS_AIPERF_START` and `COMPASS_P_WAKE` naming the pair's params. A pair
  entry written before the
  [Ruling on #5286](https://github.com/jgong5/ATOM/issues/5286#issuecomment-8120019922)
  still sets `COMPASS_INTAKE_HULL_EXTRAP=1.10`, which nothing reads: every intake outside
  its term's bytes is extrapolated. Every shape
  takes them, `1p1d` included: a searched point replays no record's history, which IRSW4's
  1P runs replayed under `COMPASS_ROUTER_POOL_SEED=auto`. A point sends in the canonical
  order, with no send-order seed, so its router draws from the base seed
  (`atom/compass/drive/router_seed.py`): one draw, where Cell C's residual is a mean over
  six seeds. Left out are `COMPASS_SIM_INTAKE_STAMPS`, which Cell C set and which charges
  nothing (`atom/compass/run/__init__.py::SIM_INTAKE_STAMPS_ENV`), and
  `COMPASS_ROUTER_QUEUE` and `COMPASS_CLIENT_CREDIT_S`, which Cell C ran without; the DP
  wake and idle period are host-law terms (#4437). The reuse check takes a side's
  `pair.json` from the `pairs/` of the store its laws are read from, the one naming that
  side's step and host tokens. Finding none, the point runs
  under no switch, as D116's A and B run, and a law fitted under the host-queue column
  refuses its forwards (`atom/compass/run/__init__.py::QUEUE_ENV`). The
  switches go into `deploy.sh run`'s environment and `COMPASS_HARNESS_AIPERF_START` into the
  client's, both in the point's record of what it ran.
- **The topology.** The NIC and Store-owner terms price a point's placement from its
  topology file (`atom/compass/kv/fabric.py::Topology`: each node's GPUs and NICs, each
  instance's node and GPUs, the write NIC rule and the Store's owners), without which
  `deploy.sh run` refuses them (`fabric.build_entry`). A block's field `topology` names it,
  by an absolute path or one relative to the space file, so a template in the tree names
  its own and each shape's value states its placement, as a real deployment of it is
  placed; `compass advice` sets it as `COMPASS_TOPOLOGY` and refuses by name a P/D
  point under either switch with none. The KV link and the Store's entry stay the space's,
  `machine.network` and the block's `mooncake_store` (D110), which IRSW4's runs took from
  benches and #3802, and which the calibration does not refit.
- **What `compass advice` prints** for a P/D candidate a side of which is *calibrate*: once
  a side pair, `scripts/compass/pair/calibrate.sh` into `OUT/cal/<candidate>/`, the first
  candidate over the pair, with the config, each side's cards, and its arguments and
  variables as the check resolved its key, the router's arguments, the space's traces and
  the store; or, where no command serves, why: a space naming no `calibration_config`, a
  config for another architecture than the model's, or sides whose cards pass one node
  (D113). The store is the shared one when it holds neither side's law at its key, else the
  calibration's own, which then takes both sides, as the switches and params are the pair's;
  a later candidate over the same side pair, at any shape, names that calibration. The state
  is *missing a law*, then *calibrating* with `status`'s progress, then searchable. D116's
  template names no config, as none is written for MiniMax-M3.1-Flash, so a law it lacks
  prints why. `calibrate.sh`'s 1P1D record list stays a command a user may run, and `compass
  advice` prints it for no P/D candidate.
- **The reproduction: cell X's side pair, IRSW4's laws re-keyed and checked.** Cell X's side
  pair states IRSW4's recorded pair flag for flag (prefill TP2, DP attention, EP,
  `share_cache`, memory 0.85, 64 sequences; decode TP4, DP attention, `least_requests`,
  memory 0.75, 128 sequences; DSpark 5 at acceptance 3.51), so, as the
  [Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711)
  has it, it is not recalibrated at the head, and IRSW4's reproduction at the head is, as
  the [later Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7488043905)
  has it, three steps:
  1. **Re-key**, on CPU, no coefficient refitted: `scripts/compass/pair/rekey.py` moves
     IRSW4's law set `v2gA_h0bsq_r3kpsC`, readable in LLM-Booster#799's package, to the
     head's key in a store R of its own, with the `HOST_TERMS` #4480's named result took, as
     the package's recipe re-keys it
     ([section 7](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7452110254)).
     **One departure from the [12-08 Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7488043905)'s "CPU only, no refit"**, an exception
     the [Ruling of 2026-12-08 07:33Z](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7509688365) allows: #4518
     (#4380), landed on 2026-12-08 at 05:43Z after that Ruling, makes the head refuse the
     shipped prefill step law `1ef15307edea`. Fitted before it, the law holds no decode
     vector at any rung and no `idle_group_s`, so at DP attention 2 on a capture ladder
     `atom/compass/run/__init__.py::idle_group_s` refuses it (checked on CPU at
     `876e72384`); the decode step law holds rung 1 and passes. So the re-key adds that
     one measured term to the prefill step law, and refits no coefficient: `rekey.py`'s
     `STEP_TERMS` adds it to the step entry it names by token, the prefill law's alone,
     never the DP-4 decode law, as `HOST_TERMS` adds its terms to the host entries.
     **The term's value** is `atom/compass/fit/host.py::idle_group`'s on IRSW4's own `cal`
     and `hi` prefill records: the mean over ranks of each rank's median whole-group dummy
     forward, rounded to 0.1 ms, 0.0045 s (rank medians 4.499 to 4.513 ms). It is read from
     `compass fit steps` run from the head's tree with the arguments `fit.sh` builds for the
     prefill step law from `dsv41.json`, outside `fit.sh`, whose digest check refuses the
     head's tree on records that ran at `7df2238af`, into a scratch store of the task's own,
     never R or the shared store. Only its `idle_group_s` is taken; its coefficients are
     reported beside the shipped ones, which stay, as Cell C validated them. A fit that
     names the term `unfitted` leaves the law refused, which the check reads as a failure.
     IRSW4's runs charged each idle step the 5.42 ms period `HOST_TERMS` carries, its device
     part 0 s, so their clock moved; the term moves only the device share of that period
     (`atom/compass/runner/overrides.py::HostDeviceRecurrence.idle_period_end`). It equals
     the `COMPASS_IDLE_DP_GROUP_S=0.0045` Cell B's earlier runs set
     ([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799), section 7.2),
     which #4517's test takes. Cell X's producer captures graphs, yet keeping its drafter it
     runs its idle dummies at rung eager in simulation, as ATOM does (#4531), and the term
     prices those eager dummies there (#4520, #4517's fix).
  2. **Check** with one real record at the head, since what could move the laws' costs is
     the engine code since IRSW4's tree `7df2238af`: 61 commits under `atom/models`,
     `atom/model_ops` and `atom/model_engine` to `a75ddccaa`. The record is cell X's 1P1D on
     one node, IRSW4's `hi` c307:900 point at its seed 117 and warm-up of 10 requests a
     lane, its Store at 307 units: about 1 node-hour under a whole-node lease. `dsv41.json`
     holds it as a record of its own, `check`, that one point, so `record.sh` takes it as
     any record. The re-keyed laws replay it: `deploy.sh run` of the record's command on R,
     in canonical order, under IRSW4's 1P switches as IRSW4 replayed its own records, the
     NIC and Store-owner terms reading the 1P1D layout IRSW4 placed (decode on GPUs 0 to 3,
     prefill on 4 and 5, the Store's owner on `rdma6`) from a topology file the task
     writes. Each run's client export is read over the point's 900 graded seconds, its
     warm-up requests left out. The check passes only when both conditions hold, as the
     [Ruling of 2026-12-07](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711) set them and the [Ruling of 2026-12-08](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7508139871) keeps them:
     - **Real against real**: the new record's median TPOT, median TTFT and output
       throughput each within 5% of IRSW4's own `hi` c307:900 record of 2026-11-25 (the
       package's `inputs/runs/hi/`), which shows whether the engine code moved the real
       costs.
     - **Simulated against real**: the replay's TTFT p90 within 7.1% of the new record's,
       either side, the miss IRSW4's replay of its own `hi` c307:900 record showed in its
       Cell B validation, −7.1% (5,311.8 ms against the record's 5,720.8 ms, the replay
       #4480's table grades at 5.312 s;
       [IRSW4's method](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7450224637),
       section 9, the *long* row; #4480 re-ran that replay step-identical at `4ff46b140`),
       which shows whether the re-keyed laws, the added term among them, still price it.

     Reported beside them: the replay's TTFT p50, TPOT p50 and p90 and output throughput
     per GPU, for which the source states no figure on that record, and the seven-run
     perturbation ensemble's 3.31% mean error, the check running one replay. Cell B's
     held-out headline, 1P1D w1 c16 at −6.3% TTFT p90 against the mean of its two real
     rounds (#4479's Notes), is cited and not the band: it is another load, and IRSW4's own
     `hi` c307 replay, at its own tree, misses by more.
  3. **When both hold**, `rekey.py` writes R's `pairs/` entry: the re-keyed tokens, IRSW4's
     2P2D switches with the params the tree ships (`COMPASS_HTTP_ADMIT=dsv41_cal2`,
     `COMPASS_HARNESS_AIPERF_START=dsv41_cal2`, `COMPASS_P_WAKE=dsv41_cal1`), the covered
     load of IRSW4's records, and the re-key and the check, which each point's provenance
     then names; cell X's space file names R as its `store`, and the re-keyed laws price the
     acceptance search. **When either fails**, no entry is written, R's laws read
     *calibrate*, and `scripts/compass/pair/calibrate.sh` re-records IRSW4's four records at
     the head, about 4.5 node-hours, about 36 GPU-hours under a whole-node lease, and fits
     them. With no entry, a law fitted under the host-queue column refuses its forwards, so
     no point runs on laws the check has not passed, M3's case aside: its script writes its
     store's entry before any check, as D112 requirement 2's one exception allows. The
     pair-law exemption from D112's 5% gate covers the laws that entry names, the prefill
     step law with its added term among them: their fold figures are the shipped ones,
     which the term leaves alone; Cell C's validation stands for the shipped coefficients,
     and the passed check, both conditions, for the term and the head's engine.

  This replaces a byte reproduction of IRSW4's laws on their own trees: the package's
  recipe reproduced them byte for byte from its records (its section 8), and the tree's
  tasks check their commands, designs and derived inputs against IRSW4's in their named
  results.
- **M3: one code task and one case.** By the [Ruling of 2026-12-09](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7537305242), M3 delivers
  this decision with one code task, the reuse check admitting a side pair's laws with
  their figures reported (D112, requirement 4), and one case, CPU only: cell X's 4P4D
  point at c = 512, priced by IRSW4's laws re-keyed to the head, whose client metrics equal
  a hand-run `deploy.sh run` of it at the same commit (item 22). The rest above is backlog
  and keeps its definition for when it runs: the recipe in the tree, the printed
  calibration, the run switches and topology as fields, the pair's row, the reproduction's
  check with its two conditions and the idle term, and the three-shape search. The case's
  store needs none of the deferred tasks; a script of its own, run on the functional-test
  node, prepares it (scenario 14):
  1. it copies `v2gA_h0bsq_r3kpsC` from the package; runs the tree's
     `scripts/compass/fit/dsv41_irsw4/fit_steps.sh` from the head's tree on IRSW4's
     prefill records, with `COMPASS_FIT_COPY_CONTENTION=load` as IRSW4 ran it and a scratch
     copy as its `STORE`, and takes only its law's `idle_group_s`; and writes that term into
     the copied prefill step entry's params, with the entry's digest of that member, the one
     change the backlog's `STEP_TERMS` makes;
  2. it re-keys the set into R with that directory's `rekey.py` and #4480's `HOST_TERMS`,
     so the prefill step law's `fit_src` covers the term, and writes R's `pairs/` entry
     naming the four tokens, as the reuse task reads it;
  3. it runs `compass advice` on a copy of cell X's space file holding its `4p4d` value
     alone, its `store` R, with IRSW4's 2P2D switches, the shipped params named, and
     `COMPASS_TOPOLOGY`, a 4P4D topology file placed by r8's rule, in its environment,
     which `deploy.sh` and `client.sh` inherit (`atom/compass/advice/check.py::Command`
     runs each under `os.environ` and its own variables); then `deploy.sh run` of the
     command the point's record names, by hand, under the same environment, and compares
     the two client exports.

  Two runs of a 900 s 4P4D point at c = 512, each some hours of CPU at #4483's rates;
  no GPU.
- **Coverage of a point's load.** A point at concurrency C holds about C/x sessions an
  instance on the prefill side and C/y on the decode side, as the router's policy spreads
  them. Whatever the share, ATOM's scheduler runs at most `--max-num-seqs` a rank, so a
  larger share runs more steps inside the range the records span, not wider ones, its
  other requests waiting in the scheduler's queue. Each point reports C/x and C/y beside
  its side's covered load: `pair.json`'s, the most requests any point of the pair's
  records held in flight, its client's concurrency, since one instance a side serves a
  1P1D record. Laws that lead to no `pair.json` report it unknown. A share past it is
  reported, never refused, as an extrapolated share is (D112).
- **The router.** A P/D block's field `router`, `atomesh launch` arguments after Compass's own
  (D109), refused when two blocks set it apart, is optional; its code is
  [#3496](https://github.com/jgong5/ATOM/issues/3496)'s, and no other task waits on it.
  Left out, Compass's flags and atomesh's default policy, `cache_aware`
  (`atom/mesh/src/cliargs.rs::CliArgs`), choose among the instances. The results name the
  arguments the router ran with. Above one instance a side, or with `--dp-aware`, `deploy.sh`
  runs the router as LP `router`, so `ATOMESH` is built from the searched tree
  (`atom/compass/run/__init__.py::router_binary`), and `deploy.sh run`'s refusals of router
  arguments apply; the check's start meets both.
- **The Store.** One a point: LP `mooncake_store` starts once, from prefill instance 0's
  frontend, and every prefill instance shares it, as the searched recipes deploy it
  (`atom/compass/run/__init__.py::_launch_mooncake_store`, `01` D6.2). Its entry, and with it
  its capacity, is the candidate's at every shape, since the entry's `world` is an
  instance's width, not a count of instances.
- **The GPU count** is D111's, over every instance's own engine record:
  `atom/compass/validate/runs.py::sides` reads `prefill<k>/` and `decode<k>/` beside
  `prefill/` and `decode/`. Per-GPU metrics stay InferenceX's. Nodes are modelled by the
  point's topology under its pair's switches; with none, no further than the network file,
  where it states the NIC's rate, the writes into one decode rank share its NIC (`01`,
  *Fan-in on a decode rank's NIC*).
- **Cost bounds.** The point count is the space's, every shape listed by the user. The check
  prints each point's ranks, every instance's as `atom/compass/advice/simulate.py::_plan`
  counts them, and the simulation runs as many points at once as the host's CPUs hold the
  widest point's ranks (`simulate.py::simulate`); points whose instances run alike start
  once in the check, as now. No wall time is estimated before a run.
- **Results.** The frontier and each row's SLO mark are D111's. A row gains the shape, the
  router's arguments and each side's share beside its covered load. On a side pair's
  laws the row also states each side's reuse verdict and its held-out figures past 5%, each
  with its run, kind and figure, as the check words them, reported and not refused, so the
  user reads what the 5% gate would have said.
- **Out.** A point under early handoff, until its simulation is on the integration branch
  (#4426, #4430); per-instance settings; a
  Store's capacity that scales with the concurrency, which 1P1D lacks too; the node's setup
  in the recipe; a refit of the KV link or the Store's entry; a validation of another
  model's pair, IRSW4's being Cell C's alone; a bundle of a point under its pair's
  switches, which export refuses (D122, `12` T139).

**Reason.** A shape is one more value of the field that already names a deployment, so a
dimension lists shapes as it lists any setting, and the refusal of two blocks that set it
apart already holds. Laws are keyed by the engine config an instance runs, which x and y
leave alone, so one side pair's calibration serves every shape over it, and a shape costs
the search CPU alone. IRSW4 records the pair, so each side's own step loop, its device time
beside the connector's copies and the relay are in the records the fits read, where one
server showed none of them. Its tools hard-coded DeepSeek-V4.1's records, points, hops and
checkpoint; a config a model holds those, the arguments give each count a design reads, and
the same tools then serve another model. The switches are those Cell C's residual was
measured under, and only the calibration that fitted their params can name them, so they
travel in its `pair.json`; the placement they price is the deployment's, so the space
states it. **Basis.** The owner on #4483 and both Rulings;
`atom/compass/advice/space.py::_candidate`, which takes `deployment` once across a
candidate's blocks; `scripts/compass/deploy.sh`, whose instances of a side take one set of
ATOM arguments and whose router runs as LP `router` above one instance a side;
`atom/compass/fit/host.py::host_laws`; `scripts/compass/fit/dsv41_irsw4/README.md` and
#4479's Notes (the run switches); wuhuikx/LLM-Booster#799's three comments of 2026-12-06
(the method, the recipe, the records' design); `atom/compass/kv/fabric.py::build_entry`;
D110 (the user states the space); README principle 6.

**Rejected.**

- `deployment` `xpyd` beside a block field `instances` naming x and y, as #4483's brief
  sketched: two fields that must agree, and a new field with its own refusals, for what one
  value names.
- x and y searched over a range: the user states the space (D110), and a range adds points
  nobody chose.
- A block for one instance, as the r8 deployment gives each prefill instance its own pair of
  NICs (D122's manifest): no simulated input reads what sets them apart, and `deploy.sh`
  runs one engine config a side.
- `per_concurrency` on each instance's share, rounded: a rounding rule no recipe states,
  where the searched recipes fix each instance's bounds.
- Each side's designed calibration on one server, with the `relay` term from one record of
  the pair, the route the first Ruling's design took: the second Ruling replaces it, and
  the spike that was to measure it is dropped.
- `atom/compass/calib/design.py` writing the pair's segments: it expresses `sd` and the
  bursts, not `sp`'s shrinking waves, `ldl`'s prefixes kept in the Store across segments or
  `pbadd`'s offset subagents, and holds one deployment, not a pair
  ([the records' design](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7453753263),
  section 3); IRSW4's generators, ported, write its traces byte for byte.
- IRSW4's recording kit whole: its paths, container names and NICs are pit2's.
- The switches in the space file: the user would copy params paths that can disagree
  with the laws. The switches held by the laws, a home `12` T139 asks for: every site that
  reads one would move.
- A topology made from the shape: a placement no recipe states (README principle 6).
- The params committed to the tree, as `dsv41_cal2` was: no search could use a calibration
  before a PR lands.
- IRSW4's xPyD terms alone, the NIC and Store-owner models: no run measured them apart from
  the set, and Cell C's −15.3% is the set's.
- D113's per-side borrowing within a pair: half a pair's calibration names no switch set.
- `pair.json` found through the records a side's host laws' report names: a re-keyed law
  set keeps its records' paths, here another user's, so no `pair.json` could sit beside
  them, and a moved record would lose its pair.
- Cell X's side pair recalibrated at the head, about 4.5 node-hours: the
  [Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711)
  re-keys IRSW4's laws and checks them on one record, about a quarter of that GPU time,
  re-recording IRSW4's four records only when the check fails.
- The check's band from Cell B's held-out w1 c16, −6.3% TTFT p90: another load than the
  record checked, and IRSW4's own `hi` c307:900 replay, at IRSW4's tree, misses by −7.1%,
  so a band of 6.3% would fail the laws with no engine change.
- IRSW4's prefill step law refitted whole at the head, with IRSW4's own command on its own
  records: 43 commits to `atom/compass/fit` and `step_linear_fit.py` since its tree,
  `07db70f49`, counted to `876e72384`, may move every coefficient, so the set would no
  longer be the one Cell C validated, where the head refuses the law only for want of one
  term the records time.
- `idle_group_s` of 0 s, as IRSW4's runs had the step's device part: `StepLinearLaw`
  refuses a term that is not positive (`atom/compass/backends/step_linear.py`), and the
  records time the step.
- A pair's laws told by having been fitted from a prefill record beside its decode record:
  D116's A and B were fitted so too, by `calibrate.sh`'s 1P1D list, and the Ruling on
  #4492 keeps every law but a side pair's IRSW4 laws at the 5% gate.
- D113's record list for a P/D side: the first Ruling rules it out.
- A Store per prefill instance: no searched recipe deploys one, and the router's spread of a
  session over the prefill instances rides on the shared Store.
- Ranking by total throughput: InferenceX ranks per GPU (D111). At c = 512 the hand-run
  shapes of #4483 put out total throughput within 1% of each other, so per GPU orders them
  by GPU count, and p90 interactivity is what an SLO trades.
- A wall-time estimate per point before a run, from the 2026-12-02 rates: one host and one
  recipe give no basis for another shape (#4148).

---

## D139. A P/D deployment sized by Compass: the estimate, N* and the search near it

Decided on [#4882](https://github.com/jgong5/ATOM/issues/4882) for the requirement on
[#4881](https://github.com/jgong5/ATOM/issues/4881), the owner's of 2026-12-11 to 15: on
an AgentX workload a space lists the shapes and no counts, and `compass advice` sizes the
deployment itself. The estimate is the requirement's, taken from its prototype, estimator
v6.2 (`/share_nfs/xingjche/roof4/nstar_prototype`, whose README reproduces its backtest),
with every input read from Compass in place of the simulations the prototype read them
from. The requirement fixes the checks, their bounds, the search's ring, its cap of 8 and
the default SLO; this decision fixes how Compass builds them.

**Restated 2026-12-18 by the owner's
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746):** a `pd`
point recommends none; its later rounds read the smallest simulated deployment meeting the
SLO, the point A2 as restated grades, and its lines show each simulated deployment with its
SLO mark.

**Rule.**

- **The shape.** A block's `deployment` takes `pd` beside `single` and `<x>p<y>d`: a
  P/D deployment of the candidate's `prefill` and `decode` blocks whose counts `compass
  advice` sizes. Listed shapes combine as any values do, so each `pd` candidate is one
  shape pair, and each of its points, a concurrency, holds no counts until sized. Refused
  by name: a `pd` candidate on a workload whose `select` is not `agentx`; `per_concurrency`
  on either side, since a sized side may run any count; and a side pair whose `pair.json`
  sets `COMPASS_NIC_MODEL` or `COMPASS_STORE_OWNER_MODEL`, which price a placement from a
  topology file a sized count has none of (D123). A space holding a `pd` candidate may leave
  `slo` out, which then reads TTFT p90 at most 5 s and no interactivity bound; every other
  space still requires it.
- **Where it runs.** Inside `compass advice`, around the check. After the expansion and
  before any start, `compass advice`'s `__main__` replays the space's traces at each `pd`
  point's concurrency (the lanes alone: Z, the mean ISL and OSL, the mean first-turn
  prompt), writes each `pd` candidate's probe file into OUT, the designed steps for every
  concurrency of its points, and names it in the candidate's `size_probe`, which
  `candidates.json` holds. The check judges a `pd` point one instance a side, as every P/D
  point (D112, D123), and gives it its one start, 1P1D with no traffic, under
  `COMPASS_SIZE_PROBE` set to that file, as it hands a start `COMPASS_TOPOLOGY`
  (`check.serving`): it reads a path from the expansion and imports nothing of the tools.
  There each rank writes its pool record and its side's step prices. Sizing then reads
  that start's records through `size_inputs.py`, runs the replay's caches at the
  capacities they give, estimates the point and adds the first round's deployments as P/D
  points
  `<candidate>-<x>p<y>d-c<n>`, which the check judges and starts, the simulation runs and
  the results show as it does a listed shape's; each later round adds points the same way.
- **The inputs**, each with its value and source, a side's per instance:
  - *The memory plan*: each rank's pool record, which the runner's `get_num_blocks`
    override writes into the start's directory from the reply it already keeps as
    `kv_pool_sizing` (`compass/engines/atom/runner/overrides.py`): blocks, block size,
    block bytes, the plan's entries (`pool_entries`, `pool_entry_bytes`,
    `pool_entries_per_req`), the paged blocks a PAGE-backed state checkpoint takes, DP and
    DCP widths and `max_num_seqs`. A side's KV tokens are its blocks times block size times
    DP ranks times DCP width, on the prefill side less the blocks a state checkpoint takes
    every checkpoint interval (GLM-5.3-Flash's), which ATOM keeps in the paged pool. A
    decode writes none for the context it receives, taking a request's state whole, and
    those its output crosses are left out; its slots `max_num_seqs` times DP ranks.
  - *The step prices*: at the same `get_num_blocks`, each rank prices the probe's
    designed `BatchView`s of its side through the backend `run.runner` installed for the
    run (`install_cost_backend`), the one its simulation would price with, and writes them
    beside its pool record: no construction of its own and no second meta build; a
    pipeline stage prices its own layers. **mu_P** is the P instance's tokens over the
    summed price of the chunked prefill of the workload's mean first-turn prompt with no prefix hit, each
    step `max_num_batched_tokens` new tokens at its chunk's context; a pipelined side's is
    its slowest stage's. **ITL(b)** is the price of a decode step of b rows on one D rank,
    each row at the mean ISL plus half the mean OSL, over the tokens a step yields a
    request: the acceptance length the side states (`--spec-decode-acceptance-length`,
    `14` D82), else 1.
  - *The workload*: the space's traces, replayed (below): Z, the mean OSL, and each cache's
    hit and mean ISL.
  - *The recipe*: the router's prefill and decode policies and `cache_threshold`, the
    block's `router`, else atomesh's defaults (`atom/mesh/src/cliargs.rs::CliArgs`); a P
    instance's CPU tier from its offload configuration, the connector ATOM selects from its
    `ATOM_KV_OFFLOAD` under its variables
    (`atom/model_engine/arg_utils.py::kv_offload_connector_config`): under `lmcache_mp` its
    server's L1; under `lmcache_offload` the candidate's entry's chunks that fit in a
    rank's CPU pool, times the chunk size: the pool as ATOM's workers build LMCache's
    config under the instance's variables
    (`atom/kv_transfer/offload/config.py::build_lmcache_config`), less the state tier's
    bytes where the entry prices one
    (`atom/model_engine/state_offload.py::state_tier_cpu_bytes`, which ATOM carves from
    that pool), over the largest chunk bytes the entry states a rank (scenario 25);
    refused above pipeline width 1, where ATOM scales each stage's pool to its layers;
    the Store from the candidate's
    entry, its `capacity_bytes` times the master's `--eviction_high_watermark_ratio`, one
    for the P side (D123); `pd_admission` from the D side's resolved `kv_transfer_config`
    (`atom/kv_transfer/disaggregation/pd_admission.py::PdAdmissionController.from_config`).
  - *The network*: one transfer as the simulated connector prices it,
    `compass/cost/kv_transfer.py::TransferModel` over the space's
    `machine.network`, latency plus bytes over the derated link, the bytes from the record
    the start's prefill side already writes for its connector
    (`compass/engines/atom/runner/overrides.py::publish_planned_transfer`: the planned
    block, the state slot a transfer moves beside it and the staging row after it).
- **The replay**, the prototype's, in Compass, in two parts: its lanes run before any
  start and set the probe's steps; its caches run in sizing, at the capacities the start's
  records give. A traces file's requests become context
  chains by their `hash_ids`: each extends its chain's tip or branches off it. C lanes
  replay them as `client.sh --agentx` has aiperf do: a trajectory started at a uniform
  0.25 to 0.75 of its span, each trace idle gap capped at 300 s, 10 warm-up requests a
  lane, the next trace from its start. Each cache is an LRU of 64-token blocks that evicts a
  chain's tail first; a hit is the cached prefix of a prompt, counted after the warm-up.
  Sessions reach the P caches by the prefill policy as
  `atom/mesh/src/policies/cache_aware.rs` routes: `cache_aware` with a `cache_threshold`
  below 1 keeps a session on the instance holding its prefix, C/x lanes a cache, each
  cache an even share of a Store that counts; `round_robin`, `random`, or `cache_aware` at a
  threshold of 1, which no AgentX next turn passes since its prompt extends the cached one,
  send each request to one of x caches at random; a spread P side whose Store counts as
  cache is one cache, every instance's KV and the Store. Any other policy that
  `CliArgs`'s `value_parser` accepts is refused by name: the replay holds no model of where
  it sends a session. The decode caches follow the decode policy and DP ranks alike. Z is
  the mean idle between a lane's response and its next request. The four lane values sit beside a test that runs `client.sh --agentx` on
  the stub harness of `tests/compass/test_client_sh.py` and fails when its flags part from
  them.
- **The estimate**, the requirement's fluid model at concurrency C: request rate
  lam = C / (Z + S), S = TTFT0 + OSL x ITL(b), TTFT0 the mean request's computed tokens at
  mu_P, b the requests decoding on a D rank, iterated to a fixed point. Each check is a
  value over its bound; the one with the largest ratio binds; a deployment is stable when
  no ratio passes 1.

  | Check | Value | Bound |
  |---|---|---|
  | Prefill load | lam x ISL x (1 - h) / (x mu_P) | 0.5 |
  | Prefill working set, where a cache keeps its sessions (one per instance under `cache_aware`, or the side's one shared cache) | its sessions x mean ISL / its capacity | 1 |
  | Decode slots | requests decoding a D instance / its slots | 0.9 |
  | Decode KV | requests decoding x (ISL + OSL) / the D KV tokens | 0.9 |
  | Decode admission, when enabled | lam / y x hold / credits | 0.8 |

  A P cache's capacity is its KV tokens plus each tier that counts: a tier counts only where
  the working set it serves fits in it. The requirement's half share dropped the whole Store of
  a deployment that a real run held stable ([#6383](https://github.com/jgong5/ATOM/issues/6383)),
  and Kimi-K3's CPU tier at c = 256 (scenario 25). The replay at KV plus the tier prices what
  leaves a nearly full one: 88.1% hit where the working set is 91% of the Store. An over-full
  tier is left out as a caution, not on evidence that it serves nothing: MiniMax-M3.1's Stores
  served at most 4.4% of the prefill tokens, over-full or not, and counting every tier always
  calls the backtest's points alike. Credits are the
  `max_pending_kv_fraction` of the D KV over ISL plus `num_reserved_decode_tokens`; a
  request holds them for the transfer of the context the D does not hold, plus its prefill
  at mu_P; what the D holds is its hit in the replay at a cache of 0.9 less that fraction of
  the D KV, the share its running requests and the pending reserve leave.
- **N\***. Deployments in order of GPUs, each instance's as `compass/tools/report/curves.py::gpus`
  counts a side's, its parallel widths multiplied, ties by fewer prefill instances.
  N* is the first GPU count with a stable deployment. A side holds at most C instances,
  one session each; with none stable inside that bound the point is refused, naming the
  check that binds there.
- **The search**, at most 8 points a shape pair and concurrency:
  - Round 1: the stable deployments at N*, at most three, the one furthest below its bounds
    first; then each one's one-instance-smaller deployments, (x-1, y) and (x, y-1), those
    with both counts at least 1 (the others do not exist); then each one's one-larger, (x+1,
    y) and (x, y+1); without repeats, in that order, cut at 8.
  - Each later round reads the pivot: the smallest of the pair's simulated deployments at
    that concurrency meeting the SLO with no refusal (D111), in N*'s order, taken again
    after each round, so a bracket point that meets the SLO becomes the pivot and brings
    its own bracket. A round takes the pivot's one-smaller deployments not yet simulated,
    its bracket. It takes the search's one step up, once a search in either case, the
    first time the pivot is among the simulated points with the most GPUs or no simulated
    point meets the SLO: the pivot's one-larger deployments, or with no pivot, those of the
    points with the most GPUs. A round is cut at what is left of 8; the search ends when
    one adds nothing.
  - The pivot is bracketed when each one-smaller deployment was simulated and missed the
    SLO, or does not exist; else the lines name each that was not simulated or is a
    coverage report. It is at the top edge when it is among the largest and no step up is
    left.
- **What it writes and prints**: OUT's `sizing.json` and its lines, per `pd` point, each
  input's value and source; a row per deployment judged, every one up to N* and each a round
  plans, with its GPUs, each check's ratio, the check that binds, stable or not; N*; each
  round's points and why. The lines then show each simulated deployment, in the order the
  rounds ran it, joined by its point's name with its result row's metrics and SLO mark
  (D111); then the pivot, named as the smallest simulated deployment meeting the SLO, with
  its bracket and edge, or that no simulated deployment meets the SLO. `sizing.json` holds
  no metric. Nothing is printed as an answer, a recommendation or a runner-up; the planned
  points' result rows are a P/D point's (scenario 19).
- **A rerun changing only the SLO** of a space holding a `pd` candidate re-plans the later
  rounds from the outcomes OUT holds and simulates what they add, finished points skipped;
  a space with none keeps D109's rule.
- **The backtest**, A1's check: `python -m atom.compass.advice.size --backtest DIR...`,
  `compass.tools.advice.size` through the alias. Each summary row's configuration comes
  from its point's `run.json` command (`DIR/../results/<tag>/run.json`: each side's
  arguments, the router's, the network, the store, and the Store entry and the
  `lmcache_offload` entry as the point ran, each from its run file, `--lmcache-offload`
  among the run flags a configuration reads), under the variables its grid's
  `env_<model>.sh` exports, and, where that script defines `role_env` as Kimi-K3's does,
  each side's `PREFILL_ENV` or `DECODE_ENV` as `sim_kimi.sh` exports them, `role_env` of
  the roles `case_of` names for the row's case (scenario 25);
  or, for a summary whose points kept no run files, DeepSeek-V4.1's, from its layout and the
  `envR.sh` beside it; each distinct shape pair takes the replay's lanes and a probe file
  first, then one 1P1D start under it, `size_inputs.py`'s own; a point is stable when its summary's TTFT p90 is at most 5 s. It prints
  the points called right and the (model, concurrency) groups whose smallest stable GPU
  count matches, each over its total, and each wrong point with its checks.
  DeepSeek-V4.1's four pairs with a D TP8 or DEP8 side are refused at their start by
  `compass/engines/atom/run/memory.py::load`: their decode readings were measured before
  #4674 keyed `engine_config.mono`, and the D DEP8 start ran no mono, which the head runs.
  By the [Ruling on #5006](https://github.com/jgong5/ATOM/issues/5006#issuecomment-7795434735)
  both decode entries are measured again at the head (*Code tasks*); until then A1 is
  judged without the four pairs' points, as the
  [Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859) has it,
  and without Kimi-K3's until its offload entry and variables are rebuilt (#5007's
  tasks).
- **Where the code goes** (topic 20 D138). `compass/tools/advice/replay.py` and the
  estimate's functions in `compass/tools/advice/size.py` read nothing of ATOM; `size.py`'s
  `__main__`, the backtest, imports the ATOM part, as advice's `__main__` imports `check`.
  The records are written in `compass/engines/atom/runner/overrides.py`.
  `compass/engines/atom/advice/size_inputs.py` reads a start's records, the recipe and the
  transfer price into inputs: for `compass advice` the check's start of the point, for the
  backtest a start of its own, the one start it makes, through `check.serving` and
  `check.launched` under a probe file its caller writes. It imports `check`, which imports
  nothing of it, and nothing of `compass.tools`, which `compass-layers` forbids an engine
  module; it hands plain values, each with its source. The wiring is
  `compass/tools/advice/__main__.py`, `results.py` and `compass/engines/atom/advice/check.py`;
  it and #4869, which splits them, merge whichever lands second ([Ruling on #4893](https://github.com/jgong5/ATOM/issues/4893#issuecomment-7880565688)).
- **Cost.** One 1P1D start and its pricing per `pd` candidate, minutes of CPU; up to 8
  simulated points a shape pair and concurrency, MiniMax-M3.1-Flash's at c = 256 about
  5 hours of CPU each on the functional-test node, GLM-5.3-Flash's, Qwen3.8-Flash-Next's or
  Kimi-K3's at c = 128 one to two.

**Reason.** The requirement asks for a search near an estimate that judges a deployment
before any run, so every input comes from what Compass already holds for the deployment:
the pool ATOM sizes at a start, the backend that start's run installed, the connector's
record and price of a transfer and the recipe's settings, each read where the run reads it.
The check already starts each point, so pricing there costs no meta build, construction
site or dependency of its own. One shape value and
one more step in the existing command keep a sized point a P/D point to the check, the
simulation and the results, so D111, D112 and D123 apply to it unchanged. mu_P is priced as
the warm-up throughput the 0.5 bound was fitted against, and the grid points it was fitted
on were priced by the step roofline with no host time (`/share_nfs/xingjche/roof4/CONTRACT.md`).
The rounds keep the requirement's ring and step and add the pivot's bracket, because A2,
as the Ruling on #4881 restates it, holds the smallest simulated deployment meeting the SLO
to it: in scenario 15 the estimate centres on 4P1D, and 3P2D, one smaller than 4P2D, is
simulated only by bracketing 4P2D. One point steers the bracket and the step up: where the
pivot is among the largest so is every meeting point, and on AgentX the throughput per GPU
falls as the GPUs grow (D140's Reason), so the step up fires where goal 2's best point
would. The rows hold the metrics, so the lines join them by point name, as D140's cell
does, and an SLO-only rerun's marks reach the lines with nothing copied.
An `lmcache_offload` tier is read as the run builds it: LMCache's pool under the
instance's variables, the state images' share carved from it as ATOM carves it, in the
entry's chunks; once the images reach their cap the chunks hold exactly that room, as
Kimi-K3's grid measured it (scenario 25). A grid point is rebuilt from what it ran: its
run file's entries, and the variables its sim script gave each side.
**Basis.** The requirement on #4881 and its grill log, A2 and goal 1 as the
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746) restates them;
topic 20 D129 and D138; D111, D112, D123, D140; `compass/tools/advice/space.py::_candidate` and `SHAPE`;
`compass/engines/atom/runner/overrides.py` (`kv_pool_sizing`, `publish_planned_transfer`);
`compass/engines/atom/run/__init__.py::runner` (the readings and the backend installed
before ATOM sizes the pool); `compass/engines/atom/topology.py::least_output_step` (a step roofline is priced only from
a meta build); `compass/engines/atom/advice/check.py::serving` (`fabric.TOPOLOGY_ENV` handed
to a start); `compass/cost/kv_transfer.py`; `atom/mesh/src/policies/cache_aware.rs`;
`atom/kv_transfer/disaggregation/pd_admission.py`; `scripts/compass/client.sh`'s agentx
flags; `tests/compass/test_advice_space.py`, which refuses a space without `slo`; README
principles 6, 7 and 8. For the `lmcache_offload` tier and Kimi-K3's rebuild (#5007):
`compass/engines/atom/kv/lmcache_offload.py::OffloadShell` (each rank's tier over its
pool, chunks and state images in its slots), `stage_pools`;
`atom/kv_transfer/offload/config.py::build_lmcache_config`;
`atom/model_engine/state_offload.py::state_tier_cpu_bytes`;
`atom/model_engine/arg_utils.py::kv_offload_connector_config`;
`compass/tools/advice/size.py::configuration` and `_variables`; the Kimi-K3 grid's
`summary.json` files and `/share_nfs/xingjche/roof4/bin/{env_kimi,sim_kimi}.sh`; the
[Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859).

**Rejected.**

- A field `size: true` beside `deployment`: two fields that must agree, as D123 rejected
  `instances`.
- The default SLO for every space: `test_advice_space.py`'s refusal of a missing `slo`
  would become a run, and A4 holds that file unchanged.
- A command of its own that prints counts for the user to copy into the space: D109's one
  command whose rerun is the whole loop.
- The pool read from ATOM's `Concurrent capacity` log line, as the prototype's `extract.py`
  did: a log line states no plan entries and is no interface; or the pool computed without
  a start: ATOM's arithmetic repeated (`compass/cost/memory/readings.py`).
- Each side's backend built again for sizing, through `build_backend` over a `Deployment`
  (topic 20 D129, #4849) from a second meta build: the backend the start installed
  already prices, and sizing would wait for #4849 and the issues it depends on. Or a
  construction of the step roofline in the sizing code now, as `validate/bound.py::backends`
  builds one: a site #4849's brief does not list, without the `stage_share` a PP4 prefill
  needs.
- The probe as a flag of `compass run` and `deploy.sh run`, in the run file: a flag on both
  commands for a record only the check's start asks for, where the check already hands its
  starts Compass's variables.
- The prefill rate priced at the cached context of a steady request's uncached tail: a truer
  cost per computed token, but not what the requirement's 0.5 was fitted against.
- The prototype's ITL fit, `a + beta sqrt(b)`, its 5.8 GB/s transfer and Z fitted from
  healthy runs: each read from simulations before the search, which the requirement
  excludes; its TTFT0 of 0.3 s: a number with no source.
- ATOM's `BlockManager` driven by the replay: the estimate is no simulation, a block manager
  needs a pool and a config per cache, and its per-block eviction is not the replay A1's
  evidence was measured with.
- A routing class per model, as the prototype's `facts()` gives one: the members seen,
  where the router's policy and threshold name the class.
- Every stable deployment at N* in round 1: Qwen3.8-Flash-Next's TP1 pair has up to four at
  N* = 5, whose neighbours pass 8.
- One step up from the pivot and no bracket for a new pivot: in scenario 15, 3P2D would
  never be simulated and A2 would fail there. A step up for each of its two triggers: two
  steps above the ring, which the requirement's one further step rules out.
- The pivot as the most throughput per GPU among the meeting points, D111's former rule
  and D140's pivot: with 4P2D and 5P1D both meeting at 24 GPUs and 5P1D ahead per GPU, it
  brackets 5P1D, whose one-smaller 4P1D ran, and stops, so 3P2D, one smaller than the
  deployment A2 reads, is never simulated. Or that point kept for the step up alone: a
  second rule steering one walk, firing apart only where a larger meeting deployment beats
  the smallest per GPU, which no grid group does (`/share_nfs/xingjche/roof4/summary`,
  `/share_nfs/xingjche/dsv41roof/summary`).
- Naming, where none meets, the point with the lowest TTFT p90, as D140's cell does:
  #5015's goal 1 asks it, #4881's does not, and each row's mark states its TTFT p90 over
  the bound.
- The backtest as a test under `tests/compass`: its summaries live outside the tree, and a
  gate cannot start every grid shape pair.
- One module in the ATOM part for the estimate, its inputs and the backtest: the estimate
  reads nothing of ATOM, so D138 sends it to the tools, and an engine module importing a
  tool breaks `compass-layers`.
- A topology generated for each planned shape under a pair's fabric switches: a placement no
  recipe states, which D123 rejects.
- An `lmcache_offload` tier as its whole pool, as the prototype's `TIER_KIMI`: from c64 up,
  no Kimi-K3 grid point's rank 0 held more than 66% of it in chunks, the state images
  holding the rest (scenario 25). Or each rank's size record stating its tier's chunk room from the
  shell's arithmetic: the same number through a new record field and writer, where the
  instance's variables and the entry already give it. Or the GPU pool's bytes a token, as
  `lmcache_mp`'s L1 is read: this tier stores the entry's chunks, not paged blocks.
- The offload connector matched on the raw `ATOM_KV_OFFLOAD`, `lmcache` beside the raw
  `lmcache_mp`: a second copy of ATOM's mapping, which strips and lowercases the value.
- A pipelined prefill's tier, each stage's pool through `lmcache_offload.stage_pools`: an
  ATOM config resolved again in sizing, for a case no recipe of A1 or A2 runs.
- Kimi-K3's side variables from each point's `sim.log` lines (`P env:`, `D env:`): a log
  line is no interface, as `extract.py`'s are not (above). Or the prefill's alone: its
  decode would start under none of the variables its readings are keyed under. Or a copy
  of them in `size.py` or the points file: a second home of `env_kimi.sh`'s roles.

---

## D140. A P/D deployment's layouts and counts chosen within a GPU and node budget

Decided on [#5016](https://github.com/jgong5/ATOM/issues/5016) for the requirement on
[#5015](https://github.com/jgong5/ATOM/issues/5015), the owner's of 2026-12-17: on an
AgentX workload a space states a budget of GPUs and nodes and lists no shapes and no
counts; `compass advice` generates each side's layouts, judges them, sizes each pair of
the searchable ones by D139 and, at each concurrency, shows the deployments within the
budget it simulated, each with the GPUs it uses, for the user to choose. By the owner's
[Ruling on #5015](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7800180089) the
layouts and counts the cell chooses are those it simulates; by the
[Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890)
its last line names the one meeting the SLO with the most throughput per GPU, or that none
meets it; and by the [Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900014043), item 1,
its layouts take widths 1, 2, 4 and 8, each once with the recipe's MTP. By the owner's
direction of 2026-12-28 ([#6384](https://github.com/jgong5/ATOM/issues/6384)) PP takes every
width from 1 to 8. The requirement fixes the budget's form, the dimensions searched, the SLO,
the metric A2 grades by (D111's throughput per GPU) and the cap of 12 points; this decision
fixes how Compass builds them.

**Rule.**

- **The budget space.** A space may state `budget`, `{"gpus": G, "nodes": N}`, in place
  of `dimensions`; it then lists no shape and no count, and `dimensions`, `exclude`,
  `deployment`, `topology` and `per_concurrency` are refused in it by name, as is a budget
  of more GPUs than its nodes hold (`device.count_per_node` of the machine's device). Its `workload.select` is `agentx`, and `slo` is optional, as
  for a `pd` candidate (D139). `common` holds the recipe's block for each side, as any
  space's does, and `layouts` (below) what the recipe sets by layout. A space without
  `budget` runs as before.
- **The layouts.** For each side, every combination of ATOM's parallel dimensions, in
  ATOM's own words: TP 1, 2, 4 or 8 (`--tensor-parallel-size`, which ATOM caps at 8);
  attention TP or DP (`--enable-dp-attention`); MoE TP or EP (`--enable-expert-parallel`);
  PP 1 to 8 (`--pipeline-parallel-size`), each at ATOM's default layer split unless a rule
  below sets `VLLM_PP_LAYER_PARTITION`; on the prefill side PCP 1, 2, 4 or 8
  (`--prefill-context-parallel-size`); DCP over TP's divisors
  (`--decode-context-parallel-size`, which must divide TP), so 1, 2, 4 or 8 too; and
  MiniMax-M3's indexer-only CP (`ATOM_M3_INDEXER_CP=1`). An instance takes TP x PP x PCP
  GPUs, at most one node's and at most the budget less one. Where the recipe states
  speculative settings (`layouts` rules under `"mtp": true`), each layout is generated
  once, with them, a pair's two sides alike; else once, without them. Both narrowings are
  the [Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900014043)'s,
  item 1. Not generated: an instance across
  nodes, which Compass does not simulate (README *In scope*: EP and PP beyond one node
  come after v1), its rule printed once; DP engines (`--data-parallel-size`), replicas,
  which the counts are; SP (`--sequence-parallel-size`), which ATOM refuses beside KV
  transfer; TBO, EPLB and every other setting, which are the recipe's. A layout is named
  by its widths, `TP<t>`, `DP<t>` (attention DP, MoE TP), `TEP<t>` (attention TP, MoE EP)
  or `DEP<t>`, then `.PP<p>`, `.PCP<k>` and `.DCP<d>` above one and `.ICP`; a pair is
  `<prefill>-<decode>`, then `-mtp` where the recipe states speculative settings.
- **The recipe by layout.** `layouts` is a list of rule blocks, each a `when` naming the
  side and any of a layout's values (`tp`, `pp`, `pcp`, `dcp`, `dp_attention`, `ep`,
  `indexer_cp`, `mtp`), and the `args` and `env` it sets for each layout it matches, over
  that side's block in `common`. Two matching rules that set one argument or variable
  apart are refused, naming both; a block or rule setting a word the layouts own (the
  dimensions' flags and variable, `--data-parallel-size`, `--sequence-parallel-size`, the
  `-local` and rank flags) is refused by name.
- **Phase one: each layout judged**, before any pair. The check judges each layout of each
  side as one instance (D112, D123), once, in this order: ATOM's parser and config resolve
  its arguments under its variables (`check._resolved`), a refusal verbatim; layouts ATOM
  resolves alike, by their readings key less its variables
  (`compass/engines/atom/run/memory.py::key_fields`), are one, the first by name, each
  other listed as the same as it. Under step linear laws, the law's verdict (D112), a
  lacking law with its command, then the readings verdict, as `check._judged` takes them:
  the readings are judged at the law's aiter build (`runfile.at_own_aiter`) and may be
  those a reused law carries (`reuse.readings`). Under the step roofline, the readings
  verdict first, `measure` with the `compass measure memory` command where the store
  holds none at the key, and the meta build's classification (`check._classified`) only
  where they are at their key: `check._judged` classifies first, and phase one reverses
  that so no layout lacking readings is built on the meta device. A layout is searchable
  when nothing refuses it and its readings are at their key.
  Resolution is batched, many layouts a child, each under its own variables.
- **Phase two: the pairs.** Each searchable prefill layout with each searchable decode
  layout whose 1P1D fits the budget is a `pd` candidate, which the check judges and starts
  once, 1P1D under its probe, as D139 has it. That start also judges the pair: ATOM's own
  start of each side, its pool sizing included, and Compass's connector, which refuses
  before the run a pair whose planned blocks, slots and rows differ, except where a TP1
  prefill writes rank by rank or ATOM lands a write
  (`compass/engines/atom/run/__init__.py::_planned_transfer`, `_rank_writes`), the pairs
  ATOM's Mooncake connector carries. A refused pair is listed
  with the start's line. The pairs' starts run at once, as many as the check's CPUs
  (`os.sched_getaffinity`) hold their ranks, one CPU a rank, a start wider than them
  alone, each drawing its own ports; each pair's state is the one a check starting them
  one after another gives it (`compass/engines/atom/advice/check.py::states`). A start
  whose line names a port already in use, as ATOM's processes, ZMQ and the router word it
  (`Address already in use`, `AddrInUse`, OS error 98: `check.IN_USE`), starts once more
  into its emptied directory, drawing its ports again, its first attempt's logs kept
  beside it; a second such line gives the pair the state `failed`, with both lines, in
  `states.json` and `layouts.json`, never `refused`, since a port another process holds
  proves nothing of the pair ([#5174](https://github.com/jgong5/ATOM/issues/5174)). A
  start failing otherwise, the first or the second, refuses the pair with its line. SIGINT or
  SIGTERM stops every running start, and `compass advice` exits naming the signal. Sizing
  then refuses, before the walk, a pair whose instance on a side cannot hold the longest
  prompt the replay's lanes send at the cell's concurrency, warm-up included: the least
  `max_pool_tokens` its engines' block managers state at that start, a ceiling ATOM's
  frontend enforces only while serving, refused with the frontend's line
  (`compass/engines/atom/advice/size_inputs.py::check_ceilings`;
  [Ruling (auto) on #5287](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8028141054)).
- **The cell**, one concurrency within the budget. The estimate (D139) judges each
  deployment of each pair, x prefill and y decode instances, that the budget's nodes
  place: N nodes of `device.count_per_node` GPUs, each instance within one node and G GPUs
  at most in all, a placement found widest first by an exact search, which each simulated
  deployment prints. The levels are the GPU counts holding a stable deployment; the
  least is N*.
  - Round 1: N*'s stable deployments, at most three, the highest estimated throughput per
    GPU first, the request rate times the mean ISL plus OSL over the GPUs; a tie goes to
    the one furthest below its bounds, then to fewer prefill instances.
  - While no simulated point meets the SLO, each round takes the next level's stable
    deployments likewise.
  - Once one meets it, the walk's pivot is, among the cell's simulated points that meet
    the SLO with no refusal, the one with the most throughput per GPU (D111's metric and
    filter), a tie going to the one simulated first in the order the rounds ran, taken
    again after each round. A round takes the
    pivot's one-smaller deployments in its own pair not yet simulated, its bracket; a
    bracket point that becomes the pivot brings its own.
  - With no stable deployment within the budget, round 1 takes three from its frontier,
    the deployments no other within the budget beats, one beating another when it is no
    worse on both the binding check's ratio and the estimated throughput per GPU and ahead
    on one: the nearest to stable first, a tie to the higher
    estimated throughput, then fewer GPUs, then fewer prefill instances. One that meets the
    SLO is the pivot and brings its bracket; else no simulated point meets the SLO.
  - A round is cut at what is left of 12 points; the search ends when a round adds
    nothing, or with no level left and no simulated point meeting the SLO.
  - The pivot steers the walk, and nothing marks its row: a bracket round's why names the
    point it brackets, as a level round's names its level.
- **What it writes and prints.** OUT's `layouts.json`: each side's layouts, their words and
  state (searchable; lacking readings, with the command; refused, with ATOM's, the
  roofline's or the start's line; the same as another) and each pair's. Per cell, in
  `sizing.json`, D139's record of each pair, each input's value and source and each judged
  row, then the levels, each round's points and why, each simulated deployment with its
  point, the GPUs it uses of the budget, its layouts, counts and placement, each check's
  ratio and the one that binds, and each judged deployment not simulated with why
  (unstable: its binding check and ratio; else the step that passed it, a smaller
  level's point meeting the SLO, a place after the three at its level, a deployment on the
  frontier that beats it, a place after the frontier's three, or the 12-point cut). A
  simulated deployment's metrics and SLO mark stay in its point's result row (D111), and
  the cell's lines join them by the point's name: each simulated deployment, in the order
  the rounds ran it, with all of the above, its pair's inputs and their sources, its
  row's metrics as D111's table shows them, and its SLO mark, met or the bound missed and
  its value; then each judged deployment not simulated with why. The last line names,
  among the simulated points meeting the SLO with no refusal, the one with the most
  throughput per GPU (D111's metric), every one tied with it too, each with its point,
  counts, layouts and GPUs of the budget, its throughput per GPU and its TTFT p90
  ([Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890)).
  Where no simulated point meets the SLO, the last line says so and names, among those
  with no refusal, the one with the lowest TTFT p90 and that value. The last line uses
  none of the words answer, recommendation or runner-up, and nothing else is printed as
  one: a budget space's results hold D111's rows, each
  simulated point with its SLO mark, and no recommendation, runner-up or their text, as
  the [Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)
  has it for every space.
- **The listing**, A1's: `compass advice SPACE OUT --layouts` runs phase one alone, writes
  `layouts.json` and its lines, and starts and simulates nothing; a space without
  `budget` refuses it.
- **A2's reference**, for each cell the requirement's A2 names: a space a model and budget
  listing each grid deployment of the cell as an `<x>p<y>d` candidate (D123), each side's
  arguments and variables those the budget space generates for that layout, priced on the
  step roofline and run on the same traces, harness and SLO as the search, simulated at
  the tip by `compass advice`. At the cell's concurrency, the bar is 98% of the throughput
  per GPU of the reference space's point with the most among those meeting the SLO with
  no refusal, and A2 holds to it the cell's simulated point found by the same rule, each
  read from its space's result rows: the acceptance report reads both sides from the two
  outputs. The requirement's "listed-shape path" is read as listed counts: a `pd`
  reference would size its own counts, not the grid's. The requirement's grill (Q12) costs
  it at about 70 simulations, one a grid point (scenario 24).
- **A rerun changing only the SLO** re-plans each cell's later rounds from the outcomes
  OUT holds, as D139's does, the layouts, pairs and starts kept.
- **Where the code goes** (topic 20 D138). `compass/tools/advice/layouts.py` holds the
  dimensions and their words, the widths (`WIDTHS`, and `PP_WIDTHS` for PP), the
  enumeration, the rules, the names and the placement on nodes, and reads nothing of ATOM;
  `compass/tools/advice/space.py` the budget space, its refusals and the pairs as `pd`
  candidates; `compass/engines/atom/advice/check.py` phase one, which reads ATOM's
  resolved configs, and `layouts.json`;
  `compass/tools/advice/size.py` the cell, over its pairs' `Search` objects;
  `compass/tools/advice/__main__.py` and `results.py` the two phases, `--layouts`, the
  cells, their lines joined with the result rows and their last line read from the rows
  (`results.cells`), a budget space's results with no recommendation or runner-up, and
  the rerun.
- **Cost.** Phase one resolves each generated layout of both sides, a config ATOM builds,
  and builds on the meta device each layout with readings; phase two makes one 1P1D start
  a pair, minutes of CPU each (2 to 3 in MiniMax-M3.1-Flash's 12-GPU search,
  [#5233](https://github.com/jgong5/ATOM/issues/5233)), as many at once as the CPUs hold;
  a cell simulates at most 12 points, a MiniMax-M3.1-Flash point at c = 256 about 5 h of
  CPU.

**Reason.** The requirement asks advice for every layout ATOM supports for the model and
its recipe, simulating only what the estimate favours, so the generator holds only ATOM's
dimensions and their words and leaves each judgement to the code that already makes it:
ATOM's resolution and start, the roofline's classification, the store's readings, the
connector's pairing and D139's estimate. A layout's readings are keyed by its whole engine
config, so the recipe's settings by layout are what let the grid's layouts find theirs:
the DeepSeek-V4.1 grid ran D TP8 at 64 sequences and 0.65 utilization with standard MoE
beside DEP sides on mega MoE with 64 or 32 redundant experts by width
(`/share_nfs/xingjche/dsv41roof/envR.sh`). Judging the sides before pairing keeps the check
to one judgement a layout. On AgentX the throughput per GPU of the stable deployments at
one concurrency falls as their GPUs grow (DeepSeek-V4.1 at c = 256: 225.9K tokens a second
a GPU at 8 GPUs, 186.4K to 192.4K at 10, 153.2K to 161.7K at 12,
`/share_nfs/xingjche/dsv41roof/summary`), so the cell walks the levels up from N* and
stops at the first that meets the SLO; within a level the estimate's throughput orders the
layouts as their simulations did (scenario 20), A2's bar being 2%; and a step up has to
reach other pairs, which D139's inside one pair cannot. Where nothing within the budget is
stable, the estimate still orders two deployments when one is no farther from stable and
no lower in throughput, and ahead on one, so the frontier keeps the cell's best bets
(scenario 22). The budget
states GPUs and nodes alone, so any placement within them counts, and it is a ceiling, so
no deployment has to fill it (the requirement's grill, Q2).

By the Ruling on #5015 the user chooses among the simulated deployments, so the cell shows
them all; by the [Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890)
its last line names the one meeting the SLO with the most throughput per GPU, by the rule
A2 grades by, every tied one named since no rule of the requirement breaks a tie. The walk
still needs a point to bracket and a place to stop: it takes that point too, a tie to the
one simulated first, read from the result rows the output already holds, so the walk, the
lines and A2 read one set of numbers. Those rows are the metrics' one home, so an SLO-only
rerun's new marks reach the cell's lines, the last included, with nothing copied; and the
rounds' order is the walk's own, the last line alone naming a point by throughput. A
budget space's results drop D111's recommendation and runner-up whichever of this and
#4881's update lands first, since the Ruling on #5015 holds for a budget space either way.

**Basis.** The requirement on #5015 and its grill log; the
[Ruling on #5015](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7800180089), its
two Rulings of 2026-12-21
([the layouts](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900014043),
[the last line](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890)) and
the [Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746);
`compass/tools/advice/results.py::results` (a row per point and its `slo_met`); D111,
D112, D123, D139; topic 20 D138; `atom/model_engine/arg_utils.py` (the parallel flags and
their help); `atom/config.py` (the TP bound and DCP divisor `Config` asserts,
`indexer_cp_unsupported_reason`); `compass/engines/atom/advice/check.py` (`_judged`,
`_resolved`, `_classified`, the `measure` verdict);
`compass/engines/atom/run/memory.py::key_fields`; `compass/engines/atom/run/__init__.py`
(`_planned_transfer`, `_rank_writes`, a step linear law refused for a DP group across
nodes); `compass/tools/advice/space.py`; `compass/tools/report/curves.py::gpus`;
`compass/cost/spec/fields.py` (`device.count_per_node`); README principles 1, 2, 6, 7 and
8.

**Rejected.**

- `deployment: "budget"` in a block: a block value is per candidate, and two blocks
  holding two budgets would be two searches.
- Whole nodes first, the last holding the rest: it assumes how the G GPUs sit on the
  nodes, which the budget does not state, and refuses TP6 + TP6 on 12 GPUs over two nodes
  and 8 GPUs on two nodes; with widths that divide a node, as all but PP's 3, 5, 6 and 7
  do, both accept the same deployments. The GPUs spread evenly, 12 on two nodes as 6 and 6:
  no D DEP8 or TP8 instance would fit, which the 12-GPU grid ran.
- Every width of TP and PCP from 1 to a node's, as D140 first had it: "every layout ATOM
  supports" read whole, a model whose heads divide by 3 or 6 included, but each width past
  1, 2, 4 and 8 is a layout no grid ran, lacking memory readings a GPU start measures; the
  [Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900014043)
  narrowed it. PP is wide again: ATOM splits any layer count over any number of stages, and
  the best prefill of a real search had 3, which no list of 1, 2, 4 and 8 could propose
  ([#6384](https://github.com/jgong5/ATOM/issues/6384)). A width without readings is listed
  as lacking them and starts nothing. A decode side of more than one stage is listed too, as
  before, and reads `refused`: ATOM runs none, and that judgement stays ATOM's.
- Each layout with the recipe's speculative settings and without them, as D140 first had
  it: two layouts to judge and measure for each one the recipe runs; the same Ruling keeps
  the recipe's.
- Instances across nodes, each refused at its start: minutes of CPU a layout to say what
  one rule says.
- One block a side for every layout: no grid layout would find its readings, so A2 could
  simulate none without a GPU. A recipe file a model in the tree: a table of the members
  seen, apart from the space that holds the recipe (`principles.md`, High cohesion).
- A support table a model in the generator: ATOM's rules restated, stale at its next
  change.
- A fit computed without readings, from the meta build's weights per rank: new arithmetic
  and a meta build per unmeasured layout, to say early what the measurement says.
- ATOM's own pairing check: it runs in the real connector's handshake, at first contact,
  over RDMA on a GPU.
- Each layout paired at expansion: the check would judge each prefill layout times each
  decode layout. One start a side: the transfer depends on the pair (`_rank_writes`).
- D139's search per pair: up to 8 points a pair against 12 a cell.
  D139's search over the union, its neighbours inside one pair: its step up never leaves
  N*'s pair, while DeepSeek-V4.1 at c = 512 on 12 GPUs ran P DEP4 + D DEP8 at 304K a GPU
  and P DEP4 + two D DEP4 at 285K, 6.7% apart.
- D139's order at a level, furthest below the bounds first: at c = 256 on 12 GPUs it takes
  2P1D P DEP4 + D DEP4 first (load 0.19), the lowest estimated throughput there (scenario
  20). A `pd` point keeps that order: #4881's A2, as the Ruling on #4881 restates it,
  grades the smallest simulated deployment meeting the SLO with its bracket simulated,
  not its throughput against other layouts, so its round 1 favours the margin, where
  D140's A2 grades throughput within 2%.
- The three nearest by ratio alone where none is stable: at DeepSeek-V4.1's c = 1024 on
  12 GPUs three deployments bind at 1.03, so it skips the 8-GPU 1P1D P DEP4 + D DEP4
  (1.08) the grid met the SLO with, and it leaves ties at equal GPUs unordered (scenario
  22). One point: the same miss. Every deployment, nearest first, until one meets: up to
  12 points where none can, about 30 hours of CPU for a MiniMax-M3.1-Flash cell at c =
  256 on 12 GPUs. A spike simulating that cell's near-stable deployments: it settles one
  cell, where the frontier rests on dominance alone.
- Every draft width up to the recipe's: each needs an acceptance length no input states
  (`14` D82).
- The whole search for A1: hours of CPU a space to print what phase one holds.
- The pivot's row marked, or the result table ordered by throughput: the Ruling on #5015
  keeps D111's table as it is, the
  [Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890)
  adding the cell's last line alone, and A2 reads its point from the rows.
- The last line naming the pivot alone: a tie broken by the walk's order, which the
  Ruling's rule does not name.
- The simulated deployments in throughput order, highest first: the rounds' order is the
  walk's record, and the last line already names the first meeting row.
- A bracket point meeting the SLO taken as the pivot whatever its throughput per GPU: two
  rules for one point, and a bracket of a point A2 does not read.
- A simulated deployment's metrics copied into `sizing.json`: one number in two files,
  which part when an SLO-only rerun marks the rows again.
- A coverage report counted as meeting the SLO on either side of A2, or named as the
  lowest TTFT p90: a refused step charges less than it ran (`08` D50.1), so its metrics
  flatter it.

---

## D140.1. The budget search pruned only by bounds, on either backend

Decided on [#5248](https://github.com/jgong5/ATOM/issues/5248) for the requirement on
[#5247](https://github.com/jgong5/ATOM/issues/5247), the owner's of 2026-12-21: on either
backend a budget cell skips a GPU level, a deployment or a layout's calibration only where
a stated bound proves it cannot beat the best SLO-meeting point found, and prints each skip
with its bound; a ranking alone skips nothing. The requirement fixes the bounds' forms, the
12-point ceiling, calibration best roofline price first, the margins' sources and the case;
this decision fixes how Compass builds them. By the
owner's [Ruling (c) on #5251](https://github.com/jgong5/ATOM/pull/5251#issuecomment-7915495371)
a deployment the estimate calls unstable is skipped only past a stability margin V2
measures. By the owner's [Ruling on #5318](https://github.com/jgong5/ATOM/issues/5318#issuecomment-7938688648)
a cell whose simulated points all miss the SLO still walks to one that meets it, within the
ceiling, before the case's search. By jgong5's Rulings on
[#5916](https://github.com/jgong5/ATOM/issues/5916#issuecomment-8082970434) and
[#5917](https://github.com/jgong5/ATOM/issues/5917#issuecomment-8082970777), the walk's
order, how it spends the ceiling and how its margins are set and voided are one algorithm,
designed on [#5977](https://github.com/jgong5/ATOM/issues/5977) from #5287's and #5032's
points (scenario 29): the estimate's order, which this decision first read as the
requirement's, gives way to it. #5977's goal asks what the search promises, and the two
differ: the Ruling on #5318 sets the walk's aim, a meeting deployment within the ceiling,
which the side rule met on #5032's cells (scenario 28) and missed on #5287's (#5916); no
bound speaks to TTFT p90, so the search promises the aim to no cell (*What the search
promises*). By the owner's
[Ruling (c) on #5282](https://github.com/jgong5/ATOM/issues/5282#issuecomment-7979175913)
the closed-loop and the estimate's bounds hold from c = 64 up, where their margins were
measured. It amends D140's cell, whose level rounds and pivot bracket give way to one
bounded walk, and phase two on step linear laws. D140's placement, frontier, last line and
lines stand. For the case, the owner's
[Ruling on the proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7985098755)
replaces #5247's A0 and A2 to A4, and the owner's
[Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)
replaces that Ruling's item 3, real runs pruning the ranking. The step-roofline search
prunes by its bounds and ranks what they leave by roofline throughput per GPU. The
step-linear search with `--roofline ROOF_OUT` recommends: its last line is the
recommendation among the layouts with laws. Its open layouts are calibrated on pit2,
highest bound first, one lease at a time: the top 2 pairs within 60 GPU-hours beyond
#5579's 32.9, each followed by the search again, and past that cap a ruling request. Real
runs verify the recommendation against R*, the best real run meeting the SLO. The owner's
[Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920)
adds no calibration for A6: its two layouts calibrated anyway give way to the real-run
loop's re-check, and, since the Ruling of 12-27 ended that loop, to the last step-linear
search's bounds (*A6's points*). The owner's
[Ruling on the step-linear comparison](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7998927914)
meets D112's requirement 4 for the case's step-linear laws by calibration, not by a design
change: the pairs the top-ranked deployments use are calibrated anew on the case's recipe,
two records a side, each law passing the reuse check, and every other layout is named
lacking a law until a calibration above gives it one;
[Ruling (c) on #5530](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7998662794)
settles that recipe as `rr2`'s three settings. None changes what the code does; scenario
27 draws the case as they rule it.

**Rule.**

- **What the search promises.** Each deployment it does not simulate is skipped by a bound
  below, past 1 + s, or open at the ceiling, not proven; its last line names B*'s point
  (D140). Its walk looks for the least level holding a deployment that meets the SLO: while
  none meets it climbs the levels at the ceiling's pace, so the largest is tried within the
  ceiling, then it descends below the least level that met. It promises no deployment
  meeting the SLO: no bound speaks to TTFT p90, and at one level the estimate holds nothing
  that tells a meeting deployment from a missing one (scenario 28). The Ruling on #5318's
  walk to a meeting deployment is the walk's aim, short of this promise, as #5977's goal
  asks under the Rulings on #5916 and #5917. Stopped at the ceiling, the cell says so and
  lists each open deployment with its bound, then each level with its simulated points,
  how many met and how many are open (scenario 29).
- **B\*, the best found.** Among a cell's simulated points meeting the SLO with no refusal,
  the most throughput per GPU (D111's metric): the point the last line names (D140). A cell
  has none until a point meets the SLO.
- **The closed-loop bound (B1).** On an AgentX workload a lane sends its next request only
  after its latest response and its idle, so a deployment of G GPUs serves at most C / Z
  requests a second, C x (ISL + OSL) / (Z x G) tokens a second a GPU, the tokens D111's
  throughput counts (`compass/tools/report/curves.py::metrics`, input and output). C is
  the cell's concurrency; Z, ISL and OSL are the replay's lane values at C
  (`compass/tools/advice/replay.py::lanes`: `idle`, `isl`, `osl`), the ones D139's estimate
  reads. It is applied times (1 + the closed-loop margin), since a window's tokens a request
  can pass the replay's mean (scenario 26). A level G whose bound is at most B* is skipped
  whole, and every larger level with it, the bound falling as G grows. The cell prints each
  skipped level once: C, Z, ISL, OSL, G, the margin, the bound and B*'s point.
- **The stability margin (s).** A deployment is within the margin when its binding check's
  ratio (D139) is at most 1 + s, and only such a deployment is walked, bounded and counted
  for calibration, a stable one or not. One past 1 + s is skipped with its binding check,
  its ratio and 1 + s. The levels are the GPU counts holding a deployment within the
  margin, the least N*.
- **The estimate's bound (B3).** A deployment's bound is the lesser of its level's B1 and
  its estimated throughput per GPU (`compass/tools/advice/size.py::Cell.throughput`) times
  (1 + the estimate's margin).
- **The walk.** A deployment is open while it is within the stability margin, not
  simulated, and its bound is above B*, or with no B* yet. Round 1 takes the three open
  deployments the estimate puts first (`Cell._order`: the estimated throughput per GPU,
  highest first, ties as D140 breaks them). Each later round takes up to three open
  deployments of one level: first those holding a side no deployment the walk has taken
  holds, one taken earlier in the round counting, then the rest, each in the estimate's
  order (`Cell._untried`); a side is one layout and its instance count, P TP1.PP4 x1 or D
  DEP4 x1. The round's level:
  - while no simulated point meets the SLO with no refusal: of the n levels above the
    greatest level the walk has taken that hold an open deployment, the one at place
    ceil(n / r) from the lowest, r the rounds the ceiling leaves (its points left over
    three, rounded up). So the walk takes the levels in order while a round is left for
    each, and skips evenly when not, a walk missing every round taking the largest in its
    last; with no level above, the largest level holding an open deployment;
  - once one meets, with hi the least level holding a point that meets and lo the greatest
    level below hi whose simulated points all missed: the greatest open level strictly
    between lo and hi; with none, the greatest open level below hi; with none, the open
    deployments in the estimate's order.

  A level holding fewer open deployments than a round takes gives what it has. The walk
  ends when none is open; at 12 points (`CELL_POINTS`) it stops. Each round's why names its
  level, the rule that chose it and each side it tries. Nothing leaves the walk but by a
  bound, past 1 + s or at the ceiling. A cell with no deployment within the margin keeps
  D140's frontier rounds.
- **A bound violated.** A simulated point whose throughput per GPU passes its own bound, or
  its level's B1, is printed with both and their ratio, and the cell's lines mark each of
  its skips unproven. No margin widens at run time: a wider margin comes from the
  validation below, and the cell reruns under it.
- **The margins.** `compass/tools/advice/bounds.py::MARGINS` holds the closed-loop margin,
  the estimate's and the stability margin (V2) and the roofline's (V1), each with its worst
  case, where it was found, its report and its client: the aiperf version its points'
  client exports state (`aiperf_version` in `compass/cost/records.py::EXPORT`), none for
  the roofline's, which compares step prices alone. Each cell's lines print them. A margin
  holds only for points of its client: a cell any of whose simulated points' export states
  another version, or states none, skips nothing by the closed-loop or the estimate's
  bound, as below c = 64, and its lines name both versions, or that a point states none;
  each open deployment at the ceiling then reads no bound and its estimate (scenario 29).
  The stability margin holds under any client, at least the Ruling's 0.19, V2 under a new
  client widening it where a point met past it. A PR that changes the replay's lanes or the
  estimate's arithmetic moves every point's ratio, so it runs V2 again and sets what V2
  reports. A space may state `margins` (D110) to widen any of them, refused by name where
  it narrows one or names another, its check in `compass/tools/advice/space.py`. A rerun
  changing only the SLO or the margins re-plans each cell from OUT's outcomes and simulates
  only what its rounds add, as D140's SLO-only rerun does.
- **Where the bounds hold.** The closed-loop and the estimate's margins come from the points
  at c = 64 and up (`bounds.BOUNDED_FROM`). A cell below c = 64 skips nothing by either
  bound: no level, no deployment, no layout lacking a law; its walk goes on in its order
  until the ceiling or until no deployment within 1 + s is left, it marks no bound passed,
  and its lines say that neither bound skips. The stability margin holds at every
  concurrency.
- **V1, the roofline's margin.** `compass/engines/atom/validate/bound.py --law` prices each
  step of a law's records as `bound` does, by the step roofline, and by the store's step
  linear law at the record's key, and reports the law over the roofline per step, the
  lowest and where. The margin is 1 less the lowest ratio, 0 where no step is below. It runs
  over every calibrated law whose records are present (MiniMax-M3.1-Flash, GLM-5.3-Flash,
  Kimi-K3, DeepSeek-V4.1-Flash), then over each law the case calibrates, as it lands.
- **V2, the estimate's, the closed-loop and the stability margins.**
  `compass/tools/advice/margins.py` reads each simulated point beside its estimate and its
  level's B1: #4881's points through the backtest's `backtest.json` and the summaries they
  come from, and #5032's through its budget outputs, each cell rebuilt as `compass advice`
  builds it (`compass/tools/advice/__main__.py::_searches`, `size.Cell`) beside its result
  rows. It prints each with its point: the worst simulated over estimated throughput among
  the points at c = 64 and up within the stability margin, the estimate's margin; the worst
  over B1 among the points at c = 64 and up, the closed-loop margin; and the largest
  binding ratio less 1 among the points that met the SLO, at any concurrency, the
  stability margin, at least 0.19, kimi_K3_c64's (a 2P1D called unstable at prefill load
  1.19 that met at TTFT p90 3.82 s, #5159's A1). Each margin is over the points of one
  client, a budget point's read from its export, a backtest point's named by the caller
  since its summary states none; two clients are never pooled. Beside a budget output it
  reads a listed search of the same space's points as points of that output's cell, by
  pair and counts, as #5287's spot check and listed points are. Under aiperf 0.12.0 the
  points are #4881's and #5032's. Under 0.16.0, the head's since #5788, they are #5287's
  22: closed-loop 0.052, estimate 0.218, stability 0.19 (scenario 29); a later point past
  one marks its cell's skips unproven and V2 runs again with it. #5247's A7 names #4881's
  and #5032's points; they ran aiperf 0.12.0 and bound no point the head's client runs, and
  by the Ruling on #5917 how margins are set is this decision's.
- **A6's points.** The spot check is #5247's: the three deployments the estimate ranks
  next at the last line's level after those the cell simulated, by estimated throughput
  per GPU, past 1 + s or not. A6's other half, two bounded-out layouts calibrated anyway,
  is dropped by the
  [Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920).
  The real-run loop's re-check of each skip against R* took its place until the owner's
  [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)
  ended the loop. In its place stand the last step-linear search's bounds, that Ruling's
  item 3: each layout lacking a law there is bounded out, past 1 + s, calibrated, or open
  and named not proven.
- **A6 widens s.** A deployment past 1 + s among the spot check's points that meets the SLO
  sets s to its ratio less 1, through `margins`, and the cell reruns.
- **Bounded calibration, on step linear laws.** `compass advice SPACE OUT --roofline
  ROOF_OUT` names the same space's step-roofline search at the same head; it is refused by
  name where ROOF_OUT's expansion differs from SPACE's but in `backend`, or its `layouts.json`
  states another `head`, and on the step roofline. Phase two pairs each layout lacking a law
  as it pairs a searchable one, so the check gives each such pair its side-pair command
  (`compass/engines/atom/advice/check.py::_pairing`, D123) and starts none of them. Each
  pair with a side lacking a law takes the inputs of ROOF_OUT's start of that pair
  (`compass/engines/atom/advice/size_inputs.py::inputs`), each step price lowered by the
  roofline's margin m: mu_P over (1 - m), ITL(b) times (1 - m). It is judged and bounded
  as above and never walked. A layout lacking a law is bounded out of a cell when every
  deployment using it within the stability margin at those prices has its bound at most
  B*, printed with the deployment holding its highest bound, that bound and B*'s point; one
  with no deployment within 1 + s at those prices is skipped past 1 + s, printed with its
  least binding ratio and 1 + s. Else it is open: open layouts print highest bound first,
  each with the command of the pair holding that bound.
- **If #5236 or #5237 move.** B* is read from the rows by its own rule, not from the last
  line's text, so a change to `results.cells` moves no bound; #5236's widths change which
  layouts exist, not how one is bounded; #5237's concurrent starts change phase two's wall
  time alone. Should #5236 land with another last-line rule, B* is restated with it.
- **Where the code goes** (topic 20 D138). `compass/tools/advice/bounds.py` (new) holds the
  bounds' arithmetic, the lowered prices and `MARGINS`, and reads nothing of ATOM;
  `size.py`'s `Cell` the walk and whether a cell's points ran its margins' client;
  `__main__.py` `--roofline`, the pairs lacking a law and the margins-only rerun;
  `space.py` the `margins` field and its refusals; `results.py` each row's client from its
  export and each skip's, level's and layout's lines; `margins.py` (new) V2;
  `validate/bound.py`, in the ATOM part, V1.
- **Cost.** CPU only. B1 and B3 read the rows the cell judges already; V1 prices each
  recorded step on the roofline, as `bound` does now; V2 runs the backtest's starts (item
  26) and rebuilds each budget output's cells; bounded calibration takes one step-roofline
  search of the space, A5's.

**Reason.** Each bound is the requirement's and prints its inputs and its source (principles
7 and 8). B1 needs no simulation and falls as G grows, so one point near its level's bound
closes every level above it: at c = 64 the grid's points ran at 97% to 99% of it (scenario
26). That does what D140's "stop at the first level meeting the SLO" did, with a proof.
The estimate's checks are thresholds #4881 fitted, and kimi_K3_c64 met
the SLO at 1.19, so a skip for instability is a bound only past a margin measured as the
others are, by the Ruling (c); within it, a deployment is one more the bounds judge. The
margins are measured facts, so they live in code with their sources,
and a space may only widen them, which is A6's rerun with nothing simulated again: a code
change would make every finished point run again (`simulate` reuses a point on its tree
alone). A roofline price exists for any layout with readings and a law only after its
recording, so the calibration bound reads the roofline search of the same space, which A5
runs anyway; taking its starts leaves `check.py` as it is, where #5237 edits it.
V1 reuses `bound`'s roofline over recorded steps, the steps a law was fitted on, which its
hull guard lets it price.

#5318's and #5916's misses and #5917's bounds have one cause: the walk read two things off
the estimate that it does not hold. The first is the SLO. At c = 64 the estimate's
throughput per GPU is 0.73 to 0.93 of its level's B1, the levels' ranges apart up to level
8 and barely overlapping above it, so its order is nearly the levels' order, fewest GPUs
first; its one latency, TTFT0, is 0.03 to 0.11 s on #5032's 12-GPU rows, where TTFT p90 ran
0.43 to 16.2 s, and on #5287's points TTFT p90 ran 0.56 to 171 s (scenarios 28, 29). A walk
in that order spends its points where throughput is highest and the SLO hardest: #5318's on
#5032's levels 6 and 8, and #5916's, the side rule's, across the sides of #5287's levels 4
and 6, each with one 2-GPU prefill. The second is its own error. The margins were the worst
simulated over B1 and over the estimate among aiperf 0.12.0's points; aiperf 0.16.0 holds a
session slot per subagent tree and staggers the trajectories' starts
([#5287](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8059509688)), which the
replay's lanes do not model, and its fastest point ran past both (#5917).

So the walk orders by level, which it can see. Meeting points ran at 0.93 to 1.05 of their
level's B1, so where levels lie more than 13% apart in GPUs a meeting point outruns any at
a larger level, and by B1 it closes them: the best lies at the least level holding a
meeting deployment, and the climb looks for it. Taking the levels in order spends the
fewest GPUs first, as the estimate's order did, and leaves a level after one round, which
it did not; the pace adds only that the largest level is never left untried for want of
rounds. Below the least meeting level the nearest is the likeliest to meet, so the descent
goes down from it. At one level the estimate holds nothing that tells meeting from missing
(scenario 28), so a round tries sides it has not taken, as #5318 found the verdicts follow
them. Round 1 stays the estimate's three, which keeps every cell whose round 1 meets. A
margin measures one client's traffic against the lanes, so it is held by the client each
point's export states, and a cell under another skips nothing by it until V2 measures
again.

**Basis.** The requirement on #5247 (goals 1 and 2, goal 2's three bounds, its Scope, A1,
A6, A7) and the owner's answers quoted there; the owner's
[Ruling on the proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7985098755)
and [Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920),
with the [proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7978994241)'s
evidence that roofline prices bound real runs; the
[Ruling (c) on #5251](https://github.com/jgong5/ATOM/pull/5251#issuecomment-7915495371) and
#5159's A1 (kimi_K3_c64); the
[Ruling on #5318](https://github.com/jgong5/ATOM/issues/5318#issuecomment-7938688648) and
#5032's c = 64 outputs at 589b8cea1 with their spot checks and references (scenario 28);
the [Ruling (c) on #5282](https://github.com/jgong5/ATOM/issues/5282#issuecomment-7979175913)
and #5282's V2 report; jgong5's Rulings on
[#5916](https://github.com/jgong5/ATOM/issues/5916#issuecomment-8082970434) and
[#5917](https://github.com/jgong5/ATOM/issues/5917#issuecomment-8082970777), #5287's
[report](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8072695342) and
[ranking](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8066780285), #5517's and
#5518's c = 64 cells, and #5977's replay (scenario 29); D110, D111, D139, D140, topic 20
D138, `10` D67.1 (the roofline
at most the measured step); `compass/tools/advice/size.py` (`Cell`, `throughput`, `_order`,
`AT_LEVEL`, `CELL_POINTS`, `_untried`), `replay.py::lanes`,
`compass/tools/report/curves.py::metrics`, `compass/cost/records.py::EXPORT` (each point's
aiperf export, which states `aiperf_version` under 0.12.0 and 0.16.0 alike),
`results.py::_measured` (a row read from its run's client output),
`compass/engines/atom/validate/bound.py` (`steps`, `gate`, `backends`),
`compass/engines/atom/advice/check.py` (`_laid_by_law`, a lacking layout with no side-pair
command; `_pairing`), `size_inputs.py::inputs`; #5032's 12-GPU output and the roof4 grid's
summaries (scenario 26); README principles 6, 7, 8 and 10.

**Rejected.**

- Every placed deployment walked, the estimate bounding an unstable one too, the Ruling's
  (b): at c = 64 the 5-GPU 1P1D with a width-1 decode estimates 62,798 a GPU (decode KV at
  7.46 its bound) and tops the order, and no layout with a width-1 or width-2 neighbour is
  ever bounded out, about 38 calibrations against the requirement's 6 to 10.
- Every deployment the estimate calls unstable skipped, the Ruling's (a): the checks are
  fitted thresholds, and kimi_K3_c64 met the SLO past one.
- B1 with the replay's means taken as exact: the grid's m31_M5_c64 ran 4.8% above it
  (scenario 26). The window's own lanes at zero service time as B1: a slower deployment's
  window sits later in each trajectory, where prompts are longer, so it is no exact bound
  either.
- D140's level rounds kept, the bound only their stop: they stop at the first level
  meeting the SLO, a ranking skip.
- Margins widened at run time from the cell's own points: the margin would rest on which
  points one search ran (principle 10). Margins in the space alone: a user could narrow
  one below what was measured. The `margins` check in `__main__.py`: `space._check`
  refuses a field it does not list, so the field is the space's.
- The closed-loop and the estimate's margins over every concurrency's points, as first
  built, the Ruling's (a): at c = 1 the replay leaves out the idle aiperf skips (#5366), so
  c = 1 points ran up to 11.1 times their B1 and 11.3 times their estimate, margins that
  prune nothing; that excess is a model error, not a margin. At c = 16 points passed their
  B1 by up to 1.35 for a cause not yet found.
- A margin per concurrency over its own points, the Ruling's (b): c = 8 holds four points,
  all GLM-5.3-Flash, and c = 96 none.
- V1 at the size probe's designed steps: a start a law, its arguments rebuilt from its
  key. V2 inside `size.py`'s backtest: the walk's task edits that file.
- Each pair lacking a law started on the roofline inside the step-linear search: the
  check's verdicts change, meeting #5237 in `check.py`.
- A step-roofline shortlist calibrated and the rest dropped: the owner rejected it in the
  requirement's source. The case calibrates its open pairs highest bound first (scenario
  27) and drops none: each layout it leaves uncalibrated is listed lacking a law, with its
  state and bound.
- A6's two bounded-out layouts, those whose highest bound is closest to B*, calibrated
  anyway, each simulating the deployment holding that bound within 1 + s and the
  best-estimated one past 1 + s: dropped by the
  [Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920),
  which adds no calibration. Recording a pair costs about 25 GPU-hours and an 8-GPU real
  run about 14 ([proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7978994241)),
  and the [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)'s
  bounded calibration takes its place: the open layouts calibrated highest bound first,
  within its cap, and every other layout left with its bound (*A6's points*).
- While none meets, the SLO's headroom first, the lowest prefill load ratio, then the
  estimate's throughput, the recommendation folded under the Ruling on #5318: the lowest
  loads are the slowest decodes (four D DEP1, the width-2 decodes), and replayed on
  scenario 28 it reaches no meeting point within 12 at either budget. At one prefill the
  TTFT p90 is not monotone in the load: met at 0.546 to 0.556, missed below and above.
- One deployment per decode layout among the estimate's ties, #5318's option: on scenario
  28 it walks as the side rule does, but a decode layout alone holds back D TEP2 x3 (met,
  3.27 s) behind D TEP2 x1 (16.03 s), and the 2P1D (0.43 s) behind one prefill's D TP4.ICP
  x1 (6.98 s); a tie within the estimate's margin, 21.3%, is a width with no TTFT basis.
- The walk past 12 points while none meets: the requirement fixes the ceiling, and in the
  estimate's order the first point measured meeting is P TP1.PP4 + D DEP4 1P1D, the 17th at
  both budgets (at 12 GPUs the 1P3D is the 39th and the 2P1D the 101st), 5 points more at
  2.7 to 6.4 CPU hours each.
- While none meets, the frontier on the prefill load and the decode side's largest ratio,
  the open deployments no other is below on both, in the estimate's order, as D140's
  frontier does on two other values: replayed on scenario 28 it takes P TP1.PP4 + D DEP4
  1P1D 9th at 8 GPUs and 4th at 12, sooner than the side rule. It orders by the two ratios
  scenario 28 shows do not separate met from missed, so its reach rests on how their
  decimals fall: at 12 GPUs P TP1.PP4 + D DEP4 1P1D (decode KV 0.1041) stays on it because
  the two 2P1D on D DEP4, never simulated, sit at 0.1045; at 8 GPUs its second round is P
  TEP1.PP4 + D DP2, both sides round 1's, and the two D TEP2 1P1D, the lowest loads, all
  measured missing (12.78 to 16.03 s). The side rule rests on what the verdicts followed,
  not on a ratio.
- A TTFT queueing term in the estimate: the gap from TTFT0's 0.094 s to the measured 3.27 to
  16.03 s is the prefill queue under AgentX's bursts, the Store's loads past their lease
  and the decode side's admission; a model of it is fitted on simulations, which D139
  rejects for its inputs, and needs a validated margin of its own under goal 2.
- The side rule from round 1: on #5032's cells round 1 is the same, but a cell whose top
  three repeat their sides would lose a point the estimate ranks highest before any miss.
  The pace from round 1: it moves every cell whose round 1 meets (#5032's c = 1 and c = 16).
- D140.1's walk as #5363 built it, the side rule over the estimate's order while none meets:
  #5287's 12 points are all on record and all miss, at levels 4 and 6 (scenario 29), short
  of the Ruling on #5318; #5032's best comes at point 8 against 6.
- A level a round while none meets: as good where the levels above N* are no more than the
  rounds left (#5032's cells, 6 and 6), but at #5287's cell, four levels above against three
  rounds, it reaches level 8 a round later and never level 12; a 12-GPU budget whose sides
  take widths 1 and 2 holds up to 11 levels, of which it tries 4.
- The levels halved while none meets: #5032's 12-GPU cell first meets at level 10, 46,535,
  and reaches its best at point 9 against 6. The largest level first: that cell's round 2
  reaches nothing on record.
- Once a point meets, the estimate's order, as D140.1 had it: it walks up from the least
  open level, where every round so far missed; under the levels halved it leaves the
  12-GPU cell at 46,535 against 59,746.
- Within a level, two sides not taken first: no cell gains, and under the levels halved the
  12-GPU cell meets two points later.
- A capacity bound, skipping a deployment with no more GPUs on either side than a simulated
  miss: a fourth bound #5247 does not name, and false on #5518's points: 1P1D P TP1.PP4 + D
  TP4 missed at 12.78 s where D TEP4, on the same GPUs, met at 4.34 s.
- The margins held to compass_harness's pinned aiperf by a test: a harness bump, #4814's,
  would edit `bounds.py`, and a pin is not what each point ran. A factor over each margin
  for a new client: a number with no source (README principle 8).
- V2 under aiperf 0.16.0 over #4881's and #5032's points simulated again: 116 points, the
  c = 256 ones about 5 hours each, to bound the cells #5287's 22 already measure. aiperf
  0.12.0's margins kept: #5917's point ran past both.

---

## D140.2. A Mooncake Store entry per prefill world

Decided on [#5248](https://github.com/jgong5/ATOM/issues/5248) for the requirement on
[#5247](https://github.com/jgong5/ATOM/issues/5247), which takes
[#5244](https://github.com/jgong5/ATOM/issues/5244): a budget space names a Store entry
for each prefill world, so prefill worlds 1 and 2 are searchable beside 4 on either backend.
At 589b8cea1 the 12-GPU search refused each pair whose prefill's world was 1 or 2 with the
Store check's line, its one entry fitted at P TP1.PP4
([Ruling (a) on #5032](https://github.com/jgong5/ATOM/issues/5032#issuecomment-7906667736)).
[Ruling (a) on #5745](https://github.com/jgong5/ATOM/issues/5745#issuecomment-8056237041)
adds a key by prefill layout: at d036252ea the Store's plan check, replayed over the
search's starts, refused each pair of 8 prefill layouts whose chunks their world's entry
does not state ([#5287's run](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8036724689)).

**Rule.**

- **The field.** A budget space's `mooncake_store`, where D110 sets it, takes a path, as
  before, or an object whose keys are prefill worlds and prefill layout names, as
  `compass/tools/advice/layouts.py::Layout.name` names them (`TP1.PP2`, `TEP4.ICP`). Each key
  maps to the absolute path of an entry whose `world` is the key's: the world itself, or
  the named layout's. A key whose entry breaks that, or a name no generated prefill layout
  has, is refused by name. A layout's world is counted as Compass's Store check counts a
  DP replica's writer ranks (`compass/engines/atom/run/__init__.py::_launch_mooncake_store`):
  1 under attention DP, else TP, times PP, read off the layout's values
  (`layouts.py::Layout.store_world`). Each pair takes its prefill layout's path where the
  space names one, else its world's; with neither it has none, and its start refuses with
  the check's line, as now. `candidates.json` states each pair's one path. A space without
  `budget` keeps one path.
- **One entry a chunk form.** The Store prices each save and load by its chunk, the KV a
  rank's block holds for the chunk's tokens: a pipelined prefill's rank holds its own
  stage's layers, and a TP rank its part of each layer, so the forms of one world plan
  different chunks. At world 4, P TP1.PP4's ranks plan 2,654,208 or 4,612,096 B by stage,
  P TP2.PP2's 2,764,800 or 4,075,520 B, and P TP4's 3,973,120 B each. The start's check
  compares the world, protocol, chunk tokens, workers and each rank's slots, the slots
  derived from the entry's own chunk bytes, so it compares no chunk bytes: at 589b8cea1 P
  TP4's and P TP2.PP2's starts passed against the entry fitted at P TP1.PP4. Chunk bytes
  are compared only by LP `mooncake_store`'s plan check
  (`compass/engines/atom/kv/mooncake_store_server.py::check_plans`), run once a point's
  engines publish their plans, which refuses a rank whose chunk or world is not its
  entry's. Layouts whose ranks plan alike share a form and its entry, as P TEP4 shares
  TP4's.
- **The entries.** Recorded as `01`'s Store calibration does, P records with
  `OFFLOAD_PROFILE=1` at the client runs the world-4 entry was fitted on (its `fit.logs`):
  world 1 at P DEP2, whose ranks each hold the whole KV and half the experts, beside D TP4,
  world 2 at P TP2 beside D TP2, since ATOM's connector cuts KV heads only from a TP1 producer
  (`atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py::MooncakeConnector._unit_plan`,
  [Ruling (a) on #5305](https://github.com/jgong5/ATOM/issues/5305#issuecomment-7930680369)),
  each on one perf node under one gpool lease; fitted by
  `compass/pricing/step/step_linear_fit.py::fit_offload` on the functional-test node, with
  the world-4 entry's `capacity_bytes` and master. The 8 layouts whose chunks their world's
  entry does not state take a form's entry, which
  [#5747](https://github.com/jgong5/ATOM/issues/5747) recorded as above on the case's
  recipe (scenario 27), each beside a decode ATOM's connector serves, and fitted on CPU
  with world 4's master and `capacity_bytes`, under
  `/share_nfs/xingjche/agent_team/advreal/m31/`:
  - `mooncake_store_TP1.PP2_cap4x400.json`, world 2: P TP1.PP2 and TEP1.PP2, recorded at
    P TP1.PP2 beside D TP4;
  - `mooncake_store_TP2.PP2_cap4x400.json`, world 4: P TP2.PP2 and TEP2.PP2, recorded at
    P TP2.PP2 beside D TP2;
  - `mooncake_store_TP4_cap4x400.json`, world 4: P TP4, TP4.ICP, TEP4 and TEP4.ICP,
    recorded at P TP4 beside D TP4.

  Each entry's chunk bytes, slots and terms are in
  [#5747's report](https://github.com/jgong5/ATOM/issues/5747#issuecomment-8053677905). The
  case's spaces name the three world entries and each of the 8 layouts' form entry.

**Reason.** The entry's fields are what its laws were fitted at, so each chunk form needs
its own, and a layout's world and name are values the generator already holds: choosing
the path at pairing leaves the run file, the start, the check and sizing reading one path
as they do.

**Basis.** The requirement on #5247 (scope, A1); #5244; D110, D123, `01` D6.2;
`compass/engines/atom/run/__init__.py::_launch_mooncake_store`, `step_linear_fit.py::fit_offload`,
`/share_nfs/xingjche/roof4/m31/mooncake_store.json`; #5032's 12-GPU `layouts.json` at
589b8cea1. For the layout key: the
[Ruling on #5287](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8037446844),
which has Compass price the 8 layouts; `mooncake_store_server.py::check_plans`; #5747's
entries, against which its replay over #5287's d036252ea starts refuses none of the 8
layouts' pairs; and [the canary on #5287](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8055414905)
at 9527c3c3b, which simulated each of them on its form's entry with no Store refusal.

**Rejected.**

- A list of entries a world, each pair taking the one its start's chunk matches (option (b)
  on #5745): the run file, `compass run`'s flag, the check and `size_inputs` would each
  take a list, where a layout's key leaves each pair one path.
- A prefill rule of the space's `layouts` setting `mooncake_store` over a class (`when` on
  `tp`, `pp`, `dp_attention`), one rule a form (option (c) on #5745): a second way to fill
  the one field beside the world object, or that object retired.
- A form priced from its world's entry by its chunk bytes, with no recording, which the
  Ruling on #5287 did not take: bytes do not set a chunk's price. World 4's entry fits a
  per-chunk store term of 0.49 to 0.62 ms at 2,654,208 B and 1.12 ms at 4,612,096 B, and a
  per-chunk load term of 0.70 to 0.95 ms and 0.15 ms.
- World 1 recorded at P TP1: 224 GB of weights on a 288 GB card leave little KV for the
  case's 140K-token prompts.

---

## Simpler alternative

A guide over the commands that exist, with no `compass advice`: `compass run --check` per
candidate (`atom/compass/drive/lacking.py`), which lists each missing or stale input with
the command that makes it; `compass run` and one `client.sh` run per point; and `python
-m atom.compass.validate --curves` for the curves. It fails #3355: the search is not one
command; `--check` holds no law's decode rungs against the ladder and has no accuracy
bar, so reuse requirements 3 and 4 go unjudged; `--check` refuses a prefill or decode
side's arguments (`13` D80), so no 1P1D candidate is checked; and a user step needs
`python -m`, which the owner's ruling on #1108, recorded in #1527, rules out.

For D122, a guide's section on copying the store and the files a run names by hand, with
`--store` and the other flags typed again on the CPU machine. It fails #4334: there is no
one bundle and no one flag; a partial copy or another tree shows only as a key refusal, and
a changed file outside the store not at all; the idle value stays recorded nowhere; and a
store at another path still reads as another configuration, so a replay cannot be compared
with its source.

For D122's side environment, the bundle's check alone resolving each instance under its
side's variables, `deploy.sh run` and `--check prefill|decode` left on the process's. It
fails #4358's first point: where a side's host laws state other hops than its peer's,
`deploy.sh run` picks them under variables its instances do not start with, and
USER_QUICKSTART's `--check prefill`, its variables moved into `PREFILL_ENV`, finds no step
law fitted under the side's engine config.

For D123, a guide's section running `deploy.sh run` by hand for each shape, as the
2026-12-02 search of #4483 did, with `compass advice` left at one server and 1P1D. It fails
#4483's named result, one space file listing the shapes, and #3355's one command whose rerun
is the whole loop. For D123's calibration, IRSW4's tools as they landed, DeepSeek-V4.1's
alone, `compass advice` pointing a P/D side lacking a law at LLM-Booster#799's package and
its recording kit. It fails the second Ruling on #4483, which takes the tools beyond
DeepSeek-V4.1 and the recording recipe into the tree, and #3355's one command: a user would
run a recipe kept outside the tree, its paths pit2's, by hand.

For D139, the prototype ported whole: its tables per model and shape, the prefill rate from
warm-up logs, the ITL fit and Z from low-load runs, a routing class and tier sizes per
model, beside the estimate and a search over the ring. It fails the requirement's inputs
from Compass itself and its goal 3, each input's source: a new model or shape would need
simulations before its search, which the requirement rejects, and a table per model lists
the members seen where the recipe names the class (`principles.md`, High cohesion).

For D140, a guide's section listing the layouts a model's recipes run, which the user
copies into a space as `pd` candidates, each pair sized by D139 at up to 8 points. It fails
the requirement's goal 2, each layout ATOM supports generated by advice and each one it
drops named with its reason, and A3: two pairs alone may simulate 16 points at one
concurrency, against 12. For D140's output under the Ruling on #5015, D111's table alone
shows the simulated deployments, with no cell lines and `sizing.json` holding the rest. It
fails A5 as the Ruling restates it: a result row names a pair's layouts and counts, but
holds no GPU count, no check ratio and no input source (`compass/tools/advice/results.py::COLUMNS`),
so a user would join two files by point name.

For #5007's additions to D110 and D139, the start alone taking the entry, sizing leaving
an `lmcache_offload` prefill's tier at zero. It fails A1 as the
[Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859)
states it: Kimi-K3's prefill cache would be HBM's 8,401,920 tokens, below its c64 working
set, about 9.0M at the prototype's replay ISL. With the prototype's inputs, K1's and K2's
c64 points, both meeting the SLO (TTFT p90 3.31 s and 3.64 s), pass the prefill load bound
once their hit falls below about 96% (load 0.35 and 0.40 at 97%), and their simulations'
HBM served 58% and 60% of the prompt tokens, the tier 37% and 36% (`summary.json`'s
`gpu_hit_rate` and `cpu_hit_rate`): both would be called unstable, 131 of 140, where the
bar is 133.

For the Ruling on #4881, D111's recommendation, runner-up and text dropped and nothing else
restated, D139's later rounds reading D111's former rule unnamed. It fails A2 as the Ruling
restates it: in scenario 15, with 4P2D and 5P1D both meeting at 24 GPUs and 5P1D ahead per
GPU, the rounds bracket 5P1D and stop, and 3P2D, one smaller than the smallest simulated
deployment meeting the SLO, is never simulated.

For D140.1, the step-roofline search's top deployments calibrated and simulated on laws, and
the rest left: one roofline search and a few calibrations. It fails #5247's goal 2, a skip
only by a bound's proof, and the owner's answer in its source, which rejects a step-roofline
shortlist. For D140.2, one entry a space and every other world's pairs refused: it fails
#5247's A1, prefill worlds 1 and 2 searchable where ATOM accepts them.

For the Ruling on #5318, the walk's order kept and the ceiling lifted while none meets, one
condition in `Cell.plan`. It fails the requirement's 12-point cap, which D140.1 keeps: in
the estimate's order the first point #5032 measured meeting, P TP1.PP4 + D DEP4 1P1D, is
the 17th at both budgets (scenario 28). For #5977, D140.1's walk as #5363 built it, the
side rule while none meets, with no change: it fails the same Ruling at #5287's cell, whose
12 points are all on record and all miss (scenario 29). A level a round is as simple as the
pace and fails the Ruling where a cell's least meeting level sits above N* + 3.

---

## Low confidence

D116's entries are departures of its template from its recipe, the owner's trade; D122's
rest on facts nothing lists or on a reading of `13` D79. No measurement settles any of
them. D139's rests on a preference, and so does D140's settings by layout; its speculative
decoding, each layout once with the recipe's setting, is the
[Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900014043)'s;
#5007's additions to D110 and
D139 rest on code and Kimi-K3's grid measurements, and none is low; nor is any of the
restatement for the Ruling on #4881, whose one choice, the point D139's rounds read, the
grids' summaries settle (D139, Rejected). D123 has none: the second Ruling on #4483 settles its calibration and the
[Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7473817973) its accuracy requirement. The earlier entry on D110's space file
against the config file
`13` D79 rejects, is settled by the
[sixth ruling](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6871001927).

- **Thinned capture sizes.** The decodes calibrate at powers of two, about 11 node-hours
  for both, against about 32 at the recipe's sizes; the template then departs from the
  recipe in the batches its graphs pad to. It rests on the #3468 Ruling that thinned the
  earlier template's, a Ruling on another template.
- **The P/D options.** The calibration's records and the simulated runs alike take the
  chunked transfer and `pd_admission` from the space file's KV settings (D116, #4527). The
  recipe notes its decodes are bound by KV capacity near 100 clients, where `pd_admission`
  acts, so the template's upper points rest most on how the simulated connector admits
  (#3720).
- **The recorded environment** (D122). Its names, ATOM's registry, the `ATOM_`, `OFFLOAD_`
  and `LMCACHE_` prefixes, `VLLM_PP_LAYER_PARTITION` and `keyed_env`, come from a survey of
  what `atom/` reads at `250fdaa3e`: the rest are GPU kernels' switches (`FLA_`, `MONO_`,
  `MEGA_`), which a model on the meta device never launches, Mooncake's transport (`MC_`),
  which the simulated connector replaces, cache paths, and CI's and the benchmark client's.
  A library a simulated run imports may read others, which no survey of `atom/` lists.
- **The other run switches refused** (D122). It applies `13` D79 rule 2 to switches the 1P1D
  and 8P16D work prices with today, `COMPASS_HOST_QUEUE` among them, which a law fitted under
  `COMPASS_FIT_HOST_QUEUE` needs; no Ruling has applied the rule to them. Recording them and
  setting them on replay, as D79 rule 3's echo of the resolved configuration reads, is the
  alternative, at the cost of carrying an environment level.

- **D139's admission check binds later than the prototype's.** Priced from the network
  file, as the requirement has every input, the hold at MiniMax-M3.1-Flash c = 256 4P1D
  uses 0.31 of the bound with the four stage ranks writing at once and 0.89 with one at a
  time, against 1.22 at the 5.8 GB/s m31_V41_c256 measured (scenario 15): the estimate
  calls 4P1D stable, which its simulation was not (TTFT p90 29 s). No acceptance item turns
  on it: v6.2's admission check changed no grid point's call
  (`/share_nfs/xingjche/roof4/verify/README.md`), and the search reaches 4P2D with its
  bracket in 7 points. Whether the owner wants a hold that models the decode side's
  receive queue is a preference, not a measurement.
- **D140's settings by layout, as rules in the space.** A rule names a layout's values,
  and a reader may take it for the shapes the requirement says a budget space lists none
  of. The generator still makes every layout, a rule only setting the recipe's arguments
  for those it matches, and without the rules no grid layout finds its readings. The
  alternative, a recipe file a model in the tree, holds the same settings in a second
  place.

- **D140.1's calibration bound counts the deployments within the stability margin at
  roofline prices.** A slower decode law with an unchanged prefill lowers the request rate
  and with it the prefill load, so a deployment past 1 + s at roofline prices can be within
  it on laws. #5247's goal 2 names the roofline as the bound on a calibrated price and its
  Scope puts that bound on calibration; the margin s absorbs part of the shift. The case
  does not check it: by the
  [Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920)
  and the [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)
  it calibrates, beyond the pairs the top-ranked deployments use, only open layouts, the
  top 2 pairs by bound, so no law shows whether a layout the bound left out would have
  beaten B*.
- **The estimate's and the stability margins, measured on step-roofline simulations, bound
  step-linear ones.** #4881's, #5032's and #5287's points ran on the step roofline. The
  spot check checks s on the step roofline; the step-linear search, which recommends by the
  [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298), is
  checked only by its own points printed against their bounds, so a violation shows in the
  cell that meets it.
- **The real-run loop's bound.** The loop the Ruling on the proposal set (#5288) dropped a
  deployment unrun when its roofline throughput per GPU was below R*, the best real run
  meeting the SLO, or its roofline TTFT p90 passed 7 s. It rested on the
  [proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7978994241)'s
  evidence, the dashboard's 61 points with a real run: roofline throughput per GPU at or
  above the real one at 59 (the two others DeepSeek-V4.1 DEPA2 at c = 256 and 512,
  overloaded), and roofline TTFT p90 above the real one at 10, by up to 1.4 times. By the
  [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298) the
  bound no longer prunes: runs 1 and 2 set R*, and real runs verify the step-linear
  recommendation against it. Each run is priced on the step roofline beside its real
  figures (A5), which tests the bound only at the deployments run.
- **The case may stop at the ceiling with none meeting.** #5287's cell did, at 3e25ef32f:
  its round 1 ran at level 4, not 6, and its 12 points missed, 720 deployments open. The
  revised walk reaches level 8 at its 4th point and the largest level within 12, but
  promises no meeting point (scenario 29); the case's search run again shows whether it
  finds one, its lines naming each level's points and each open deployment's bound.
- **What D140.1's walk tries within a level.** At one level the estimate holds nothing
  that tells a meeting deployment from a missing one (scenario 28), so the sides not taken
  first is a hedge over what the verdicts followed, not a ranking: #5518's D TEP4 met at
  4.34 s where D TP4, the same GPUs, missed at 12.78 s. No measurement settles it short of a
  model of TTFT p90, which D139 rejects fitting on simulations. In #5287's cell its level-8
  round takes three 1P1D on one 4-GPU prefill. The order skips nothing, so a wrong pick costs
  points, not a proof.
- **The pace skips levels where they outnumber the rounds.** A skipped level is reached only
  by the descent below a meeting point: #5032's 12-GPU cell as built at 5c0bbac89, with
  levels 9 and 11 of one-GPU decodes the tip now refuses, skipped its meeting level 8
  (scenario 29). A level a round never skips one but leaves the largest untried; which costs
  more turns on where a cell's least meeting level sits, which no cell shows before it is
  searched.
- **The MiniMax-M3.1-Flash side-pair config.** `scripts/compass/pair/` holds DeepSeek-V4.1's
  alone; the M3.1 config's records and fits follow its world-4 recipe and #5032's spaces,
  and the first calibration is its test.

---

## Dependencies

No spike: the second Ruling on #4483 settles D123's calibration, validated by IRSW4's own
Cell C (#4479), and the first route's spike is dropped. M3's case needs no GPU: it reads
IRSW4's laws from LLM-Booster#799's data package on g08, whose step, host and readings
entries are readable ([Ruling of 2026-12-09](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7537305242)). The backlog's reproduction holds the
only GPU time its acceptance needs: one record, and IRSW4's four when the check fails
([Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7488043905),
[kept](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7508139871)). Its prefill
step law needs #4380's `idle_group_s`, which the head's fit states on IRSW4's records, CPU
only.
D116's template waits on two syncs with
ROCm/ATOM, each labelled `agent-team/land-as-merge`: #4047 takes upstream main `a62134f99`
and the image `nightly_202611240650`, and #4048, after it, the tip holding ROCm/ATOM#3563
and ROCm/ATOM#3564, which decode B needs. Its other tasks are in
[D116's table](#d116-the-development-template-minimax-m31-flashs-1p1d-recipe-on-pit2s-mi355x-graded-on-held-out-real-runs)
of what Compass lacks, and #3468 takes the template's inputs. No configuration
of the template offloads through LMCache, so #3712's two points on their own LMCache ports
have no subject in it. Other issues settle what decisions leave to them: #3256's
grading, which reopens the showcase's pricing if it fails the step linear law where the
step grid passes on a cell the showcase runs (D117); #3054 the indexer-CP key MiniMax-M3's move waits on (D117); #2311 who judges a change that
moves step costs (D112); `12` T107 trees other than the head, after v1 (D112); #1498 the
op-family split's inputs on DeepSeek-V4-Pro (D114); #4380 the idle-group dummy's term
and #4341 the period's and the wake's, which a bundle of a DP deployment that
needs them waits on (D122); #3496 the block field `router`, which no D123 task waits on,
the router being optional; #4426 and #4430 a P/D run under early handoff, which D123 leaves out until
its simulation is on the integration branch; #4148 the speed an xPyD point runs at (D123).

No spike: the requirement on #4881 fixes the checks and their bounds, and its prototype's
backtest and verification runs are the evidence. No sync with ROCm/ATOM: every interface
D139 reads is in this tree. No task of the engine-neutral refactor (#4814) holds the wiring
back: #4869, which splits `check`, `results`, `simulate` and `__main__`, and the wiring merge
whichever lands second ([Ruling on #4893](https://github.com/jgong5/ATOM/issues/4893#issuecomment-7880565688)). #4870
(`results.py`'s imports) and #4857 (`cli.refusing` moved, which `__main__.py` imports) edit
lines the wiring edits too; #4853 and #4854 other functions of `runner/overrides.py`, which
the record task edits; and #4851 and #4852 rename `BatchView` fields its designed views set.
A merge meets each, whichever lands first.

No spike for D140: the requirement on #5015 fixes the dimensions, the budget, A2's metric
and the cap, and the estimate's evidence is #4881's. No sync with ROCm/ATOM: every
interface D140 reads is in this tree. It builds on #4881's open tasks: the budget space and
phase one on #4887's `pd` shape; the cell's search, the wiring and the acceptance runs on
#4893, which returns N*, the rounds and the bracket to `size.py` and wires sizing into
`compass advice`, meeting #4869 in a merge, whichever lands second. DeepSeek-V4.1's A2
cells wait on #5006's task, the decode readings at the head (D139's code tasks), since
each of those cells' reference holds a grid layout with a D TP8 or DEP8 side; MiniMax-M3.1's do not. Of #4814's tasks, #4869 (`advice/check`'s
split) and #4857 (`cli.refusing`) meet phase one's edits of `check.py` and `__main__.py`,
and #4870 the wiring's of `results.py`: a merge, whichever lands first.

No spike for #5007's additions: ATOM's and Compass's code and Kimi-K3's grid summaries
settle each, and every interface they read is in this tree, so no sync with ROCm/ATOM. A1's
full bar waits on #5006's task, the four DeepSeek-V4.1 pairs' decode readings at the head;
the backtest's task otherwise waits on no open issue, its code reached from the backtest's
own entry point. The field's task follows #4887, whose PR edits `space.py`'s `_block` and
`_candidate`. Kimi-K3's A2 run waits on #4893's sizing and #4894's
`test_advice_template_sized.py`, and reads A2 as the
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)
restates it, the smallest simulated deployment meeting the SLO, which D139's rounds bracket.
Of #4814's tasks, #4869 splits `check.py`, whose `serving` reads `runfile`, `fabric` and
the platform's composition and so stays in its ATOM part (topic 20 D138): a merge.

No spike or sync for the restatement the
[Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746) asks:
it fixes what goes, the grids' summaries settle the point D139's rounds read, and every
interface named is in this tree. #4145's acceptance conflicts with it: its goal 1, A1 and
A5 read advice's recommendation and runner-up, A1 a text starting `Recommended:`, which no
space's results hold now. The passages stating that acceptance stay as written until
#4145's owner rules, by the
[Ruling (auto) on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7830053061):
`16` AD1, EX.11 and its cell row of A and B ("advice's pick"), `08` D50's M3 adoption row,
D116's decision-log entry, and `08` D50.4's drift item 4 with its decision-log entry. The
results task waits on no issue, and #4893 and #5031 follow it, their lines joining each
simulated deployment with its row's SLO mark. It meets #4869 and #4870 in the advice
modules' imports, and the open PRs #4808 and #5052 in the guides: a merge, whichever lands
second.

No spike for D140.1 and D140.2: #5247's requirement fixes the bounds and their sources, and
#5032's output and the grids' summaries are the evidence (scenario 26). No sync with
ROCm/ATOM: every interface they read is in this tree. They are written on #5237's head,
which carries #5236. The walk's task and the Store's stack on #5236, whose last-line rule
B* follows and whose `layouts.py` the Store's task edits; #5237 changes neither `size.py`
nor `results.py`, so no task waits on it. The `margins` field stacks on the Store's task
and the lines task, whose `space.py` and `__main__.py` it edits. #4869's split of `check`,
`results`, `simulate` and `__main__` landed as #5252 before them. #5032 keeps its own
acceptance on the step roofline; the case reads its output and the margins read its points.

No spike or sync for the Ruling on #5318: #5032's c = 64 outputs settle the order (scenario
28), and every interface it reads is in this tree. Its task waits on no issue; the case's
searches, from #5284 on, run at a head holding it.

No spike or sync for #5977: its replay reads points already simulated (scenario 29), and
every interface it reads is in this tree. The walk's task waits on no issue; the margins'
task follows it, both editing `size.py` and `results.py`. #5288 prices each real run on
the roofline at the head it ran, no margin entering it: runs 1 and 2 by #5287's 22, a run at
the search's head by #6126's or, where #6126 did not simulate it, as a listed candidate of
ROOF_SPACE simulated at that head. #5286 cannot use #5287's: none is a
step-linear point, they reach it only as V2's points, and its `--roofline` refuses a
ROOF_OUT of another head. So the case's roofline search runs again at the head holding both
tasks (#5996), and again at #6112's sizing fix (#6126), whose ROOF_OUT #5286 takes;
`simulate` reuses a point on its tree alone, so each rerun simulates again what its walk
takes. By the
[Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298) the
open pairs of #5286's listing are calibrated by bound (#6159, #6160), each followed by the
search again in its OUT at that head, and real runs verify the last search's
recommendation against R* (#5288).

---

## Summary

**Deliverable.** `compass advice`, which searches a space the user provides and shows each
point with its SLO mark for the user to choose, recommending none (D111); the reuse check it calls and the calibration it prints; each run's
per-request split, op-family split and report; the dashboard; the guide. Built on
MiniMax-M3.1-Flash's 1P1D recipe on pit2's MI355X, shown on MiniMax-M3. A calibration
carried from the device machine to a CPU machine as one bundle, written by export and
checked and replayed by `--bundle` (D122). xPyD deployments in the search, x prefill and y
decode instances, each side pair priced by IRSW4's calibration from designed real 1P1D
records, recorded and fitted by one command of the tree, and run under IRSW4's switches
(D123); M3 delivers its reuse check's admission of a side pair's laws and one CPU case,
the rest backlog (D123, *M3*). `compass advice` sizes a P/D deployment of listed shapes on an AgentX workload: from
each side's pool at a 1P1D start, its backend's step prices, the network's transfer price,
the recipe and a replay of the space's traces, it estimates the smallest stable size N*,
simulates near it with the smallest simulated deployment meeting the SLO bracketed from
below, at most 8 points a shape pair, and shows each (D139); a backtest command holds the estimate to the grid points A1
counts. A space names an `lmcache_offload` entry, which every start of its candidate takes,
and sizing reads such a prefill's CPU tier; the backtest rebuilds Kimi-K3's grid points as
they ran (D110, D139).
Given a budget of GPUs and nodes and no shapes, `compass advice` generates every prefill and
decode layout ATOM supports within one node, PP at every width from 1 to 8 and the others
at 1, 2, 4 and 8, each once with the recipe's MTP, from the recipe's blocks and rules, judges
each, sizes each pair of the searchable ones by D139 and searches each concurrency across the pairs by GPU level, at
most 12 points; it shows each deployment it simulated with the GPUs it uses, its checks and
its results, then the one meeting the SLO with the most throughput per GPU, or that none
meets the SLO; its result table recommends none (D140).
`compass advice`'s budget search skips a GPU level, a deployment or a layout's calibration
only by a bound: the closed-loop bound, the estimate times its margin, the estimate's
checks past a stability margin, and on step linear laws the step roofline lowered by its
margin, each margin validated with its worst case and printed, a space widening one, never
narrowing it, and each holding only for the client its points ran; a layout lacking a law
is bounded out, or named open, highest bound first, with its pair's command; its walk
takes the estimate's three, then a level a round at the ceiling's pace while none meets
and down from the least meeting level once one does, each level's sides not yet taken
first; a space names a Store entry for each prefill world (D140.1, D140.2).

**Scope and non-goals.** How a user finds the configuration to deploy, what each run
writes for a person to read, and where the tool is built, on pit2's MI355X, and shown, on
the development nodes. Out: #3355's *Deferred* list, among it topping a law up in
place, less search from any host (D109); and work the search meets, such as the
simulated connector's P/D options (#4054) and `inferencex_export` labelling every row
single-node, tracked apart. Out of D122: op-level runs and runs with `--coverage` inputs
(T138), a deployment across nodes as `--on` starts it, the run switches other than the idle
and wake values (T139), a bundle in `compass advice`, the image, tree, model and
atomesh, the user's, an instance's own `--env` on `--check prefill|decode`, and numbering a
deployment's instances alike across runs. Out of D123: a point under early handoff,
per-instance settings, a Store's capacity scaling with the
concurrency, a P/D side pair whose cards pass one node's, the node's setup in the
recipe, a refit of the KV link or the Store's entry, and another model's validation. Out of D139, as #4881's requirement: shapes the space does not list, latency values and
their tails, single-instance deployments, any change to ATOM's scheduler, router or
admission, and the prototype's side findings; and, of D139's own, a sized candidate under a
side pair's fabric switches and `per_concurrency` on one. Out of D140, as #5015's
requirement: aggregated deployments, workloads other than AgentX, real runs as the
reference and any change to ATOM; and, of D140's own, an instance across nodes, a TP or PCP
width other than 1, 2, 4 or 8, a draft width other than the recipe's, a layout without the
recipe's draft where it states one, and a memory fit computed without readings. Out of
#5007's additions: a pipelined prefill's `lmcache_offload` tier in sizing, a decode side's
tier, Kimi-K3's case K4, and the command that writes an offload entry (#3417).
Out of D140.1 and D140.2, as #5247's requirement and the owner's Rulings on it: other
models, concurrencies or budgets, router policies the replay does not model, tuning ATOM,
placing prefill ranks under the Store's NICs (#5239), real runs past the case's cap of 6
runs and 90 GPU-hours, calibrations past the Ruling of 12-27's top 2 pairs or its 60
GPU-hours beyond #5579's 32.9, and op-level laws pricing a layout
without its own calibration; and, of their own: bounds in D139's sized search, a margin
widened at run time, and a Store entry at world 8. Out of #5977: a model of TTFT p90 in the
estimate, a bound on the SLO, the replay's model of aiperf 0.16.0's sending, and a point
reused across heads.

**Changes.**

| Where | Change | Decisions |
|---|---|---|
| `atom/compass/advice/` (new), `atom/compass/cli.py` | `compass advice`: the space file, its Store entry included, the check's states, the simulation, the results, `dashboard.html` | D109, D110, D111, D115 |
| `atom/compass/drive/reuse.py` (new), `drive/lacking.py`, `drive/run.py`, `run/__init__.py::atom_digest` | the reuse check, the head's digest taken over the `atom/` and the LP runtime and shim files a commit holds; `run --check` on a P/D side, resolved as `deploy.sh` does, and naming a step linear law's scheduled decode rungs with no vector | D109, D112 |
| `atom/compass/backends/step_linear_plan.py` (new), beside `step_grid_plan.py` | the record list | D113 |
| `atom/compass/backends/step_linear_fit.py` | `08` D47's three figures per kind over each leave-one-run-out fold, as `validate/cost.py` computes them, in the law and its report; the records' ATOM digest, `records_atom` | D112 |
| `scripts/compass/calibrate.sh`, `drive/lacking.py`, `advice/check.py` | `STORE`, a GPU list, `status`, per-step timing; a 1P1D configuration, each record a `deploy.sh record`, fitting only the sides its store will lack, a side an earlier candidate's calibration publishes there borrowed | D113 |
| `atom/compass/report/` (new), called where `client.sh --stop` and `deploy.sh` stop a run | the per-request split, the op-family split, `report.html`, a simulated run's `prometheus.html` | D114, D115 |
| `atom/compass/run/metrics.py` (new), `run/__init__.py`, `runner/overrides.py`, `drive/run.py`, `.github/scripts/atomesh/observability/collect_metrics.py` | the series the Prometheus report reads, its predicted GPU panels, and its tools (`11`, *The first build*) | D115 |
| `atom/compass/validate/__main__.py`, `validate/curves.py` | `grades.json` in each graded cell, its runs' `report.html` rendered again; a 1P1D point's GPUs over both sides | D115, D111 |
| `scripts/compass/spaces/` (new) | the development template, MiniMax-M3.1-Flash's 1P1D, and MiniMax-M3's | D110, D116, D117 |
| `scripts/compass/ADVICE.md` (new), `QUICKSTART.md`, `.claude/skills/compass-advice/` (new), `.claude/skills/compass/` (new), `.claude/skills/compass-whatif/` (new) | the guide, linked both ways; the skill an agent follows it through, the entry skill that routes an agent there, and the what-if skill | D108 |
| `atom/compass/drive/bundle.py` (new), `drive/run.py`, `drive/runfile.py`, `drive/lacking.py` | the bundle: export's copy and manifest from what `--check`'s resolution loads, a path in the tree as `{tree}/`; the tree's digest before the seal, the seal, the replay's environment, `--check`'s resolution failing where export refuses, and the flags it refuses beside it; each command replaying its own kind | D122 |
| `scripts/compass/deploy.sh`, `calibrate.sh` | `deploy.sh B export` and `run --bundle B -- --model DIR`; `calibrate.sh` ending with `OUT/bundle`, or the export command with what is left | D122 |
| `scripts/compass/deploy.sh`, `drive/runfile.py::prefill_decode`, `drive/run.py`, `advice/check.py::serving` | each side's hops picked under each of its instances' variables, a disagreement refused; `--check prefill\|decode` reading `PREFILL_ENV` or `DECODE_ENV`; `compass advice`'s 1P1D sides by `--env`, `deploy.sh` under neither side's variables but each side's KV setting (`check.KV_EXTRAS`), `--kv-over-network` for a network | D122 |
| `atom/compass/run/__init__.py::configuration`, `spec/layers.py::composed` | a carried path out of the configuration | D122 |
| `atom/compass/backends/cost.py`, `run/__init__.py`, `backends/step_linear_fit.py`, the host fit | the idle and wake values from the laws (#4380, #4341), their variables gone; the other run switches in one tuple, which export refuses | D122 |
| `scripts/compass/USER_QUICKSTART.md` | carrying a calibration to a CPU machine; the 1P1D's prefill variables in `PREFILL_ENV`, `--kv-over-network` in place of `--on` | D122 |
| `atom/compass/advice/space.py` | the shape `<x>p<y>d`, every instance of a side taking its block, `per_concurrency` refused above one instance a side; the space's `calibration_config`, by a config's name or an absolute path; the block field `topology` | D110, D123 |
| `atom/compass/advice/space.py`, `advice/check.py::serving` | the block field `router`, after Compass's own (#3496) | D110, D123 |
| `atom/compass/advice/check.py`, `advice/simulate.py` | a P/D point judged one instance a side, started and simulated with x prefill and y decode instances, its ranks over every instance; under its pair's `pair.json` switches and its shape's topology | D109, D123 |
| `atom/compass/advice/check.py`, `drive/lacking.py`, `drive/reuse.py` | a P/D side's calibration printed as one `scripts/compass/pair/calibrate.sh` command a side pair, under each side's variables, into the store D123 chooses; a prefill side without `relay` sent to calibrate; a law its pair's `pair.json` names reporting its figures past 5%, not refused for them; no `calibrate.sh` record list, `lacking.deployment_calibration` and `check._deployed` deleted | D112, D113, D123 |
| `scripts/compass/pair/` (moved from `scripts/compass/fit/dsv41_irsw4/`), `atom/compass/run/__init__.py::p_wake` | IRSW4's recipe: a config a model, `dsv41.json` IRSW4's; the designs; one record of the pair; both sides' fits; the params and the extractors they read; `calibrate.sh` and `pair.json` in the store's `pairs/`; `rekey.py`'s `pairs/` entry for IRSW4's re-keyed set on a passed check, its prefill step law's `idle_group_s` added; `COMPASS_P_WAKE` from a JSON file | D112, D123 |
| `atom/compass/advice/results.py`, `advice/dashboard.py`, `scripts/compass/ADVICE.md`, `scripts/compass/spaces/` | each row's shape, router arguments and each side's share beside its covered load, read from `pair.json`; the guide's xPyD section and its pair calibration; cell X's space file, its `calibration_config` and each shape's topology | D111, D123 |
| `compass/tools/advice/space.py` | the shape `pd`, refused off AgentX, with `per_concurrency` and under a pair's fabric switches; `slo` optional where a `pd` candidate is, TTFT p90 5 s | D110, D139 |
| `compass/tools/advice/replay.py` (new) | AgentX traces as context chains, lanes as `client.sh --agentx` runs them, an LRU per cache, Z and the means | D139 |
| `compass/tools/advice/size.py` (new) | the estimate's fixed point and its checks, N*, each round's plan, the lines; the backtest's `__main__` | D139 |
| `compass/engines/atom/runner/overrides.py` | each rank's pool record at `get_num_blocks` and, under `COMPASS_SIZE_PROBE`, its side's designed steps priced through the backend `run.runner` installed | D139 |
| `compass/engines/atom/advice/size_inputs.py` (new) | a start's records read into each side's inputs with their sources, the recipe's router, tiers and admission, and the transfer `publish_planned_transfer` records, priced by `TransferModel`; the backtest's own 1P1D start through `check.serving` and `check.launched` | D139 |
| `compass/tools/advice/__main__.py`, `results.py`, `compass/engines/atom/advice/check.py` | the replay's lanes and each `pd` candidate's probe file before the check, named in its `size_probe`; a `pd` point judged and given its one start, 1P1D under that probe, by the check; sized from that start's records, simulated in rounds; its refusals; each `pd` point's N*, rounds and simulated deployments joined with their SLO marks, and the bracket and edge of the smallest meeting the SLO; the SLO-only rerun | D109, D111, D139 |
| `scripts/compass/spaces/` | the three sized spaces A2 runs, GLM-5.3-Flash's, Kimi-K3's and MiniMax-M3.1-Flash's, and A3's refusal space | D139 |
| `compass/tools/advice/space.py`, `scripts/compass/ADVICE.md` | the block field `lmcache_offload`, an absolute path set once a candidate, in `candidates.json`; the guide's field and its refusal | D110 |
| `compass/engines/atom/advice/check.py::serving` | `--lmcache-offload` with the candidate's entry, on every start | D110 |
| `compass/engines/atom/advice/size_inputs.py::_tier` | the connector ATOM selects; an `lmcache_offload` prefill's tier from LMCache's pool, the state tier's bytes and the entry's chunks; a pipelined one refused | D139 |
| `compass/tools/advice/size.py`, `scripts/compass/backtest_points.json` | `--lmcache-offload` read; a run file's offload entry in its point's candidate; each side's variables as `sim_kimi.sh` exports them where the env script defines `role_env`; the points A1 counts, Kimi-K3's and the four DeepSeek-V4.1 pairs' added | D139 |
| `compass/tools/advice/layouts.py` (new) | ATOM's parallel dimensions and their words, each side's layouts within a node and the budget, PP at widths 1 to 8 and the others at 1, 2, 4 and 8, each once with the recipe's MTP, the `layouts` rules, the names, the placement on the budget's nodes | D140 |
| `compass/tools/advice/space.py` | `budget` in place of `dimensions`, `layouts`, their refusals; the searchable sides' pairs as `pd` candidates | D110, D140 |
| `compass/engines/atom/advice/check.py` | phase one: each layout resolved once, batched, the readings verdict and command, the roofline's classification, layouts ATOM resolves alike grouped; `layouts.json` | D140 |
| `compass/tools/advice/size.py` | the cell: its pairs' rows within the budget, the levels, the rounds, the pivot from the simulated points' outcomes, the frontier's three nearest when none is stable, each simulated deployment and why each judged one was not simulated, 12 points at most | D140 |
| `compass/tools/advice/__main__.py`, `results.py`, `scripts/compass/ADVICE.md` | the two phases, `--layouts`, a cell a concurrency, each cell's simulated deployments with the GPUs each uses joined with their result rows, its last line the one meeting the SLO with the most throughput per GPU, every tied one, or that none meets the SLO, a budget space's results with no recommendation or runner-up, the SLO-only rerun; the guide's budget space | D109, D111, D140 |
| `scripts/compass/spaces/` | DeepSeek-V4.1-Flash's and MiniMax-M3.1-Flash's budget spaces, their rules the grids' arguments, and A2's reference spaces, each cell's grid deployments as listed counts | D140 |
| `compass/tools/advice/results.py`, `dashboard.py`, `__main__.py`, the guides under `scripts/compass/` and `.claude/skills/compass-advice/` | no recommendation, runner-up or text in any space's results, dashboard or guide; each row's SLO mark, met or each bound missed with its value | D111, D115 |
| `compass/tools/advice/bounds.py` (new), `compass/tools/advice/size.py` | the closed-loop bound and the estimate's, the lowered prices, `MARGINS` with their sources and clients; `Cell`'s walk: the estimate's three, then a level a round at the ceiling's pace while none meets and down from the least meeting level once one does, each level's sides not yet taken first; the ceiling, each skip and violation in its record; no B1 or B3 skip where a point ran another client than the margins' | D140.1 |
| `compass/tools/advice/__main__.py`, `results.py` | `--roofline ROOF_OUT` and its refusals; layouts lacking a law paired; each pair lacking a law bounded from ROOF_OUT's start; each row's client from its export; each cell's lines: each skip with its bound and inputs, the ceiling and each level's points there, each violation, a client other than the margins', each layout lacking a law bounded out or open with its command | D140.1 |
| `compass/tools/advice/space.py`, `__main__.py` | the space's `margins`, each a margin `bounds.MARGINS` names, refused by name where it narrows one; a rerun changing only the SLO or the margins re-planning each cell from OUT's outcomes | D110, D140.1 |
| `compass/tools/advice/margins.py` (new), `compass/engines/atom/validate/bound.py` | V2's report and margins over the backtest's and the budget outputs' points, one client a margin, a listed search's points beside a budget output's cell; V1's `--law`, a law's price beside the roofline's on each recorded step | D140.1 |
| `compass/tools/advice/space.py`, `layouts.py` | a budget space's `mooncake_store` by prefill world and by prefill layout name, each pair taking its layout's path where named, else its world's | D140.2 |
| `scripts/compass/pair/m31.json` (new), `scripts/compass/pair/README.md` | MiniMax-M3.1-Flash's side-pair calibration config | D140.1 |
| `scripts/compass/ADVICE.md`, `.claude/skills/compass-advice/` | the bounds, `--roofline`, `margins`, the Store entry by world or prefill layout | D140.1, D140.2 |

**Acceptance items**, each walked by the scenario named:

1. A space file, by hand or filled by an agent from the recipe D116 names, expands twice
   into the same candidates; an unknown field, contradictory values or an empty expansion
   is refused by name (1).
2. Every candidate is searchable, missing a law with its `calibrate.sh` command,
   calibrating with its progress, or refused verbatim; every point missing readings
   carries its `measure memory` command; the search calibrates nothing (2).
3. Each reuse verdict names its requirement: a tree whose ATOM digest differs from the
   head's refused with both digests, a key mismatch, an invalidation, a scheduled decode
   rung with no vector listed before the search, and a `08` D47 figure past 5% on a
   held-out run, refused at the head and sent to calibration when re-keyed, but on a side
   pair's law, which is reused with each figure reported (item 20); after the search each
   point reports its extrapolated share of steps (3).
4. A recalibration is printed with its borrowers' readings commands, and both run on the
   new store (4).
5. A 1P1D candidate is checked per side as `deploy.sh` resolves it; one lacking a law is
   calibrated a side pair at a time (item 20), as A and B were before D123 by one
   `calibrate.sh` command each, B naming A's calibration for its prefill and publishing its
   decode beside it, no publish refused; simulated by `deploy.sh run` with the Store's entry
   its space file names; and counts both sides' GPUs (5).
6. Each searchable point leaves a run directory with `summary.json` and `report.html`; a
   rerun skips finished points; the same inputs give the same results; a changed SLO
   simulates nothing (1).
7. InferenceX's metrics equal #3264's on the same export; the frontier holds exactly the
   points no other dominates; each row's SLO mark reads met or names each bound missed with
   its value; no space's results, printed lines or dashboard hold a recommendation, a
   runner-up or their text (1).
8. An agent following the guide fills the development template's space file and
   reaches the result table and the dashboard, starting a calibration only on the user's
   yes (6).
9. A request's split segments sum to its end-to-end latency within the clock's
   resolution; an op-level run's families reconcile with its predicted time (7).
10. The dashboard and each report read files only; each number on a report comes from its
    run directory or its cell's `grades.json`, a graded cell's reports rendered again by
    grading; a part with no data says so (7).
11. The showcase, after M3 (`16` D95.3), calibrates and runs at one frozen commit, prices
    by the step linear law alone, a step past its records extrapolated and its share
    reported, grades both cells by `08` D44 with their order compared, and reports each
    point's `08` D45.1 verdict beside its grade, not gated (8).
12. Every simulated run's end writes `prometheus.html` beside `report.html`, CI's panels
    over its series on the simulated clock, or `prometheus.txt` with why, its stop not
    failing; `report.html` links or quotes it (7; `11`, *The first build*).
13. Export writes, for a `compass run` and for a `deploy.sh` deployment, `store/` holding
    exactly the entries the run reads, `inputs/` each file it names outside the tree, and
    `manifest.json`, a path in the tree as `{tree}/`, no per-run flag or `ATOM_BASE_IMAGE`;
    it refuses, each by name, a run that would not start, `--op-graph`, `--coverage`,
    `--on`, naming `--kv-over-network` and the side's variables, and a run switch set;
    `calibrate.sh` ends with `OUT/bundle` or the export command with what is left (9).
14. On a CPU machine with no GPU device, `--bundle` refuses before any server another tree,
    with both ATOM digests and the export's commit, before reading an entry; a changed,
    missing or unlisted entry or file; a run switch set; what export refuses, passing a
    law's scheduled decode rungs with no vector, printed, where `compass run --check` exits
    1; a `run.configuration` key other than the export's, named; and a flag it replays given
    beside it with both values. The replay runs under none of the user's recorded variables;
    `--check` beside it, on `compass run`, checks a `deploy.sh` bundle too and stops after
    the check; `--out` beside a `deploy.sh` bundle is refused naming `deploy.sh`, and
    `deploy.sh` refuses a `compass run` bundle (9).
15. A run from a bundle and the same command run from the store it was exported from, on a
    tree at the export's commit and with the tokenizer the host laws were fitted on, state
    one configuration at any two paths, and their step tables compare equal
    (`atom/compass/detect/determinism.py`), a deployment's once each instance is renamed to
    the one that served the same requests (9).
16. A run reads its idle and wake values from its laws and none from the environment;
    `--check` names stale a law at DP 2 or more with no vector at the rung an idle group's
    dummy replays and no idle term, and an offloading DP member's host laws with no wake
    term, and no checked-in law (9).
17. `deploy.sh run`, `--check prefill` and `--check decode`, export and the bundle's check
    resolve each side under the variables its instances start with: the process's, then
    `PREFILL_ENV` or `DECODE_ENV`, then, but on `--check`, `--env`; `deploy.sh run` refuses
    instances of a side whose hop picks differ, naming both; `compass advice` starts a 1P1D
    point with no `--on`, `deploy.sh` under neither side's variables but each side's KV
    setting, `PREFILL_KV_EXTRA` from the prefill side and `DECODE_KV_EXTRA` from the decode
    side (`check.KV_EXTRAS`), so the M3.1 space's points run chunked (10).
18. USER_QUICKSTART's 1P1D, its prefill variables in `PREFILL_ENV` and `--kv-over-network`
    in place of `--on`, states the configuration `--on` gave; it exports with no `--on`, and
    on a CPU machine its bundle checks, exit 0, printing the decode law's missing rungs, and
    replays (9).
19. A dimension lists shapes `<x>p<y>d`, `1p1d` reading as before; every instance of a side
    takes its block; `per_concurrency` above one instance a side is refused by name;
    `candidates.json` states each shape (11).
20. A P/D candidate's verdicts are one instance a side's, alike at every shape over one side
    pair; a prefill side whose host laws hold no `relay` is *calibrate*; a side lacking a
    law, in a space naming its `calibration_config` by name or path, prints once a side pair
    one `scripts/compass/pair/calibrate.sh` command, each side's arguments and variables as
    its key was resolved, into the store D123 chooses, never `calibrate.sh`'s record list,
    or why none serves; once started it reads *calibrating* from `status`; a law its pair's
    `pair.json` names, with a fold figure past 5%, is *reuse* with that figure reported, and
    any other law past 5% keeps D112's verdict (3, 11, 12).
21. An xPyD point starts and finishes with x prefill and y decode instances, the router as LP
    `router` under Compass's flags, one Store, its pair's `pair.json` switches and its
    shape's topology, a point under a fabric switch with no topology refused by name; its
    GPUs are every instance's; its row names the shape, the router's arguments, each side's
    share beside its covered load, and on a pair's laws each side's verdict and held-out
    figures past 5% (11). With #3496, a block's `router` follows
    Compass's flags.
22. M3's case, CPU only: on a store R holding IRSW4's `v2gA_h0bsq_r3kpsC` re-keyed to the
    head, its prefill step law with the `idle_group_s` the head's fit states on IRSW4's
    prefill records, and an R `pairs/` entry naming the four tokens, `compass advice` on
    cell X's 4P4D point at c = 512, under IRSW4's 2P2D switches and the 4P4D topology in its
    environment, reads both sides *reuse*, the prefill law's fold figures reported, and
    finishes the point; its client metrics equal those of a hand-run `deploy.sh run` of the
    command the point's record names, at the same commit and under the same environment,
    as D122's replay equals its source (14).
23. Backlog: the reproduction, IRSW4's laws at the head: `rekey.py` moves
    `v2gA_h0bsq_r3kpsC` to the head's key in a store of its own, on CPU, no coefficient
    refitted, departing from the 12-08 Ruling's "no refit" in one term, as the [Ruling on
    #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7509688365) allows: the
    prefill step law, which #4518 (#4380) makes the head refuse, gains the `idle_group_s` a
    scratch-store fit from the head states on IRSW4's prefill records, and the decode law
    none. One real `hi` c307:900 record of cell X's 1P1D at the head, at seed 117, and the
    re-keyed laws' canonical replay of it, each client export read over the 900 graded
    seconds. The check passes when both hold: the record's median TPOT, median TTFT and
    output throughput each within 5% of IRSW4's own record's, and the replay's TTFT p90
    within 7.1% of the record's, either side. Then the re-keyed store's `pairs/` entry names
    the re-key and the check; else none is written and IRSW4's four records are re-recorded
    at the head and fitted (11, 13).

24. Backlog: one space file over cell X's recipe (#4311) lists 4P4D, 5P4D and 4P3D at
    c = 512, each with its topology, priced by IRSW4's laws re-keyed to the head and
    checked (item 23), or, when the check fails, by the laws
    `scripts/compass/pair/calibrate.sh` fits on IRSW4's four records re-recorded at the
    head, each point's provenance naming them; every point finishes, and the 4P4D point's
    client metrics equal a hand-run `deploy.sh run` of its command under the same switches
    (11).

25. A `pd` candidate expands to one shape pair whose points hold no counts; it is refused by
    name off AgentX, with `per_concurrency`, and under a side pair's fabric switches; a space
    holding one and no `slo` reads TTFT p90 at most 5 s; each `pd` point, a shape pair at a
    concurrency, is sized and searched apart, its lines printing N*, the rounds, each
    simulated deployment with its SLO mark, and the smallest meeting the SLO with its
    bracket and edge, or that none meets; none recommends, as the
    [Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)
    restates goal 1 (15, 18, 19).
26. `python -m atom.compass.advice.size --backtest` on the roof4 and DeepSeek-V4.1 grid
    summaries, counting the points `scripts/compass/backtest_points.json` lists, each pair
    started at the integration tip, prints at least 133 of 140 points called right and at
    least 25 of 26 groups' smallest stable GPU count, as the
    [Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859)
    restates A1 (16, 25).
27. The three spaces of #4881's A2, each one prefill and one decode shape on the step
    roofline alone, GLM-5.3-Flash and Kimi-K3 at c = 128 with `cache_aware` and
    MiniMax-M3.1-Flash at c = 256, each simulate at most 8 points, and in each the smallest
    simulated deployment meeting TTFT p90 at most 5 s has its bracket simulated, the first
    two at most 16 and 32 GPUs, as the
    [Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)
    restates A2; each prints every judged deployment's checks, the one that binds and each
    input's source; a space whose prefill shape has no step price is refused naming the
    side, its arguments and the input (15, 17, 25).
28. A space listing counts runs as before D139 but recommends none:
    `tests/compass/test_advice_space.py`, `test_advice_simulate.py` and
    `test_advice_results.py` pass in the CPU gate container, unchanged but for the tests
    asserting the recommendation, the runner-up or their text, as the Ruling on #4881
    restates A4 (18).
29. `compass advice SPACE OUT --layouts` on the functional-test node, over DeepSeek-V4.1-Flash's
    and MiniMax-M3.1-Flash's budget spaces at 8, 10, 12, 16 and 24 GPUs, lists among each
    side's searchable or lacking layouts every layout the hand grid ran at that count
    (DeepSeek-V4.1: P DEP2, P DEP4, D DEP4, D DEP8, D TP8; MiniMax-M3.1: P TP1.PP4, D TP4,
    D TP4.ICP, D DEP4), and each refused one with its line (21).
30. In each A2 cell, DeepSeek-V4.1-Flash at 10 and 12 GPUs from c1 to c1024 and
    MiniMax-M3.1-Flash at 8 and 12 GPUs from c1 to c256, each a concurrency where the grid
    ran two layouts or more: wherever a point of the cell's reference space met TTFT p90 at
    most 5 s, the cell's simulated deployment with the most throughput per GPU among those
    meeting it exists and has at least 98% of the reference space's best meeting point's,
    each read from its space's result rows, that space as D140's A2 reference states it;
    where none did, a simulated deployment of the cell meets the SLO, or the cell says none
    does and names its lowest TTFT p90 (20, 22, 24).
31. Each cell simulates at most 12 points, each judged deployment printed with its checks
    and the one that binds, and each not simulated with why: its binding check, or the
    step of the walk that passed it (20, 22).
32. A space that lists shapes or counts runs as before D140: the integration branch's
    `tests/compass/test_advice_*.py` pass unchanged in the CPU gate container (23).
33. Each simulated deployment of a cell prints its layouts, its counts and the GPUs it
    uses of the budget, each check's ratio and the one that binds, its point's results
    with its SLO mark, and each input's source; the cell's last line names the simulated
    deployment meeting the SLO with the most throughput per GPU, every tied one, or that
    none meets it with the lowest TTFT p90
    ([Ruling of 2026-12-21](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890));
    no cell prints an answer, a recommendation or a runner-up by those words, nor does a
    budget space's result table (20, 22).
34. A block's `lmcache_offload` names the run file's entry by an absolute path, refused
    otherwise or when two blocks of a candidate name it apart; `candidates.json` states it;
    every start of the candidate's points, on one server or on xPyD, takes
    `--lmcache-offload` with that file; a candidate whose instances and entry disagree is
    refused with its start's line (25).
35. Sizing reads an `lmcache_offload` prefill's tier as the entry's chunks that fit in a
    rank's CPU pool, LMCache's pool under the instance's variables less the state tier's
    bytes where the entry prices one, times the chunk size, its source naming both
    variables and the entry: Kimi-K3's is 49,367,040 tokens; a pipelined one is refused
    naming the side, its arguments and the input (25).

36. #5247's A0, as the
    [Ruling on the proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7985098755)
    replaces it with its items 1 and 2. The case's AgentX recipe is `rr2`'s three settings
    by [Ruling (c) on #5530](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7998662794):
    a Store of 4 x 400 GiB, chunked transfer off with `ATOM_PD_EARLY_HANDOFF=0` on the
    prefill, and prefill `--max-num-seqs` 24, checked over #5530's 3,600 s window on both
    its layouts; the case's spaces carry it at the case's head, and its store holds the
    prefill layouts' memory readings at 24. There the step-roofline search ranks every
    deployment its bounds leave by roofline throughput per GPU, each skip with its bound
    (27).
37. #5247's A1 and goal 2, whose case ran before #6384 widened PP: on the step roofline,
    `--layouts` and the cell's lines list every layout at widths 1, 2, 4 and 8 searchable,
    refused with ATOM's or the connector's line, or bounded out with its bound, none lacking readings; prefill worlds 1, 2 and 4 are
    searchable where ATOM accepts them; each skipped level, deployment and layout prints its
    bound, its inputs and B*'s point, and on scenario 26's rows the walk skips as listed
    there. On step linear laws, as the
    [Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920)
    grades it, the last search lists each searchable layout calibrated (#5579, and the top
    2 open pairs by the
    [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298))
    or lacking a law with its state and bound, bounded out, past 1 + s, no bound or open,
    and the report lists those lacking a law ungraded (26, 27).
38. #5247's A2, A3 and A4, as the Ruling on the proposal replaces them with its items 3
    and 4 and the Ruling of 12-27 replaces its item 3. By the
    [Ruling on the step-linear comparison](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7998927914),
    the pairs the top-ranked deployments use are calibrated anew on the case's recipe, two
    records a side, each closing once every law it publishes passes the reuse check. The
    step-linear search with `--roofline` on the case's laws recommends: its last line names
    the best among the layouts with laws. Its open layouts' pairs are calibrated on pit2,
    highest bound first, one lease at a time, the top 2 within 60 GPU-hours beyond #5579's
    32.9, each followed by the search again; a layout still open past that cap is a ruling
    request. Real runs verify the last search's recommendation against R*, the best real
    run meeting the SLO, seed 42, one lease a run, each read by D111's rule from its aiperf
    export: met when it meets the SLO with at least 0.98 of R*'s throughput per GPU at the
    search's head, A2's 2%, or is R*'s deployment, verified by run 1. At 6 runs or 90
    GPU-hours the runs stop with a ruling request, by the Ruling on A1 and A6 (27).
39. #5247's A5: each real run and the step-roofline search's last line, each priced by the
    step roofline at the run's own head beside its real figures with its errors, and by
    the step-linear search where it simulated the deployment, not graded (27).
40. #5247's A6, as the Ruling on A1 and A6 grades it: no spot-check point meets the SLO and
    beats the step-roofline search's last line by more than 2%, and no deployment past
    1 + s among them meets the SLO, else s widens through `margins`, to that deployment's
    ratio less 1, and the search reruns. In place of the real-run loop's re-check, which
    the Ruling of 12-27 ended, each layout lacking a law in the last step-linear search is
    bounded out, past 1 + s or calibrated; one left open is named with its bound, not
    proven, once its ruling request is answered. Deployments of searchable pairs open at
    that search's 12-point ceiling are listed with their bounds, not proven (27).
41. #5247's A7: V1's and V2's reports each state the worst case, where and the margin,
    V2's over one client's points, `MARGINS` holds them with their clients, and each cell's
    lines print them; under aiperf 0.16.0, V2 over #5287's 22 points (26, 27, 29).
42. #5247's A8: the report states each calibration's records, fits, GPU node-hours and CPU
    hours, the Ruling of 12-27's against its 60 GPU-hours, each bound's count of skips in
    each search, and each real run's lease (27).
43. #5318 and #5977: on #5287's and #5032's c = 64 cells and the outcomes on record, a
    deployment with none missing, the walk reaches #5032's best, 1P1D P TP1.PP4 + D TEP4,
    as its 6th point at 8 and at 12 GPUs, and #5287's level 8 as its 4th, each round's why
    naming its level and the sides it tries; a cell whose round 1 meets walks as before; a
    cell whose points ran another aiperf than its margins' skips nothing by B1 or B3 and
    says so (28, 29).

By the [Ruling of 2026-12-09](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7537305242), M3 accepts item 22 and, of item 20, a side
pair's law past 5% read as *reuse* with its figures reported; the rest of items 20 and 21,
and items 23 and 24, are backlog.

**Code tasks**, each a module and its tests; estimates in lines, a moved or deleted line
weighing a quarter. By the [Ruling of 2026-12-09](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7537305242), M3 holds one code task and one case,
CPU only; every other task is backlog, each kept as cut here for when it is taken. The
shape and the start landed by #4489 and #4490; the rows and cell X's space file landed as
#4487 and #4488 filed them.

M3:

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| The reuse check admits a side pair's laws | `atom/compass/drive/reuse.py` (a store's `pairs/` entries, each naming its laws' tokens; `_judged` reading a law an entry names as *reuse*, each fold figure past 5% reported in the verdict, not refused or sent to calibrate), `tests/compass/test_advice_reuse.py` | 40 to 80 | 50 to 90 | a law a synthetic `pairs/` entry names, a fold figure past 5%, *reuse* with the run, kind and figure reported; the same law with no entry, *refused* at the head's digest and *calibrate* re-keyed, as before | none |
| The M3 case | none in the tree: the store prep and the runs are a script and a report on #4492 | 0 | 0 | item 22, on the functional-test node's CPU, walked as scenario 14 | the reuse task |

Backlog, in their order: the reproduction, the re-key and its check, is a task of its own,
not the acceptance search's, and its outcome decides which laws the search reads and
whether IRSW4's records are re-recorded. `dsv41.json` is created by the laws task with its
`records` and `fits`; the designs task adds its `design`, then the params task its `params`
and `run_switches`, in that order, and no other task edits it. The params task's `pairs/`
writer writes the entry M3's reuse task reads.

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| The tools moved | `scripts/compass/fit/dsv41_irsw4/` to `scripts/compass/pair/`, its README's paths; `tests/compass/test_fit_dsv41_irsw4.py` to `test_pair_tools.py`; `scripts/compass/ADVICE.md`'s link to the README | about 480, the move | about 260, the move | the moved test file passes at its new path, every fitted value unchanged | none |
| Both sides' laws from a config | `scripts/compass/pair/fit.sh`, in place of `fit_host.sh` and `fit_steps.sh`; `dsv41.json` with its `records` (points, seeds, warm-ups, Store capacities; the check's own record, `check`, `hi`'s c307:900 alone) and `fits`; `tests/compass/test_pair_fit.py` | 150 to 250 | 80 to 140 | the four `compass fit` commands `fit.sh` builds from `dsv41.json` on a synthetic record set, each word for word as IRSW4 ran it (comment 7452110254), under the `TREE` given | the tools moved |
| The designs | `scripts/compass/pair/design.py`, `dsv41.json`'s `design`, `tests/compass/test_pair_design.py` | 250 to 350 | 60 to 120 | from `dsv41.json` and cell X's two sides' arguments, IRSW4's nine segments' traces and their two plans, each by its sha256 | the laws |
| The start inputs derived | `scripts/compass/pair/derive_start.py` (`extract.py`, `convmeta.py`, `wakes.py`), `derive_common.py` (`c2common.py`, whose helpers `wakes.py` and the admit derivation import), `tests/compass/test_pair_derive_start.py` | 300 to 450 | 80 to 140 | on IRSW4's records, the aps exports, conversation sizes and wakes, each equal to the package's uncompressed | the tools moved |
| The admit inputs derived | `scripts/compass/pair/derive_admit.py` (`cohort2.py`, `seg.py`), `tests/compass/test_pair_derive_admit.py` | 300 to 450 | 80 to 140 | on IRSW4's records, the four cohorts and the `real_c64`, `real_c32` and `real_addps` segments, each equal to the package's uncompressed | the start inputs derived |
| The params and `pair.json` | `fit_admit.py`, `fit_loop.py`, `aps_fit.py`, `pwfit.py` and their `mk_*` reading the config; `pair.json`'s writer; `dsv41.json`'s `params` and `run_switches`; `atom/compass/run/__init__.py::p_wake`; `tests/compass/test_pair_params.py`, `test_p_wake.py` | 150 to 250 | 100 to 160 | `COMPASS_P_WAKE` from a file equal to `dsv41_cal1`; `fit_loop.py` on a host-laws entry holding r3kpsC's intake term equal to it on its constants; a `pair.json` from synthetic params | the designs, both derivations |
| The records and the one command | `scripts/compass/pair/record.sh`, `calibrate.sh`, the README's recording section, `tests/compass/test_pair_calibrate.py` | 250 to 400 | 120 to 200 | on a stubbed `deploy.sh` and `client.sh`, `dsv41.json`'s records' points in order with their seeds, the drains, the Store mounted, emptied and shrunk at each point's capacity, the JIT gates, then the fits and `pair.json`, each step in `status`, a killed run resumed | the params |
| The reproduction: IRSW4's laws re-keyed and checked at the head | `scripts/compass/pair/rekey.py` (`STEP_TERMS` beside `HOST_TERMS`, adding the prefill step law's `idle_group_s` to that entry's token alone; the re-keyed store's `pairs/` entry when both conditions hold, by the params task's writer), the 1P1D layout's topology file for the replay, `tests/compass/test_pair_tools.py`; the check's report on its issue: the term and the refit's coefficients beside the shipped ones, each metric of both records and of the replay, and the re-keyed store's path | 80 to 140 | 60 to 100 | item 23, walked as scenario 13; GPU: `record.sh OUT dsv41.json check`, one real `hi` c307:900 record, about 1 node-hour under a whole-node lease, and when either condition fails IRSW4's four records re-recorded, about 4.5 node-hours, about 36 GPU-hours; CPU: the prefill step fit for the term, into a scratch store, the re-key, the replay and, on a failure, the fits | the records and the one command |
| The pair's calibration printed, in place of the one-server commands | `advice/check.py` (`_deploying`, `_deployed` deleted), `drive/lacking.py` (`deployment_calibration` deleted), `drive/reuse.py` (requirement 5), `advice/space.py` (`calibration_config` by name), `tests/compass/test_advice_check.py`, `test_advice_reuse.py`, `test_advice_calibrating.py`, `test_advice_one_calibration.py`, `test_run_lacking_calibration.py`, `test_advice_space.py` | 120 to 200 | 120 to 200 | item 20's printed command | the records and the one command; M3's reuse task |
| A P/D point under its pair's switches | `advice/check.py` (`serving`, the switches of the `pair.json` the reuse check found), `advice/simulate.py`, `advice/space.py` (`topology`), `tests/compass/test_advice_check.py`, `test_advice_simulate.py`, `test_advice_space.py` | 80 to 140 | 100 to 160 | item 21's switches and topology on a step-stub space: a 4p3d point's record of what it ran holding `pair.json`'s switches and `COMPASS_TOPOLOGY`, one with no topology refused by name | the params, the pair's calibration printed |
| A pair's row | `advice/results.py` (`_covered` reading `pair.json`'s `covered`, in place of `cal_v1.sh`'s `plan.json`; each side's verdict and figures past 5% on a pair's laws), `advice/dashboard.py`, `tests/compass/test_advice_results.py`, `test_advice_dashboard.py` | 50 to 90 | 60 to 100 | item 21's row: a 4p3d row's shares beside the covered load its pair's `pair.json` states, and each side's verdict and figures past 5%; a law that leads to no `pair.json`, covered unknown and no figures shown | the switches |
| Cell X's pair config, topologies and guide | `scripts/compass/spaces/deepseek-v4.1-cell-x-mi355x-pit2.json` (`calibration_config` `dsv41`, each shape's `topology`, `store` the re-keyed store the reproduction's report names), a topology file a shape beside it, `scripts/compass/ADVICE.md`'s xPyD section, `tests/compass/test_advice_template_cell_x.py` | 90 to 150 | 40 to 80 | each topology read by `fabric.Topology`, holding its shape's instances, placed by the rule the r8 8P16D deployment of the same per-instance config follows (D122's manifest and its run), which each file names; the guide naming the pair's command, its switches and the topology; the space's `store` the re-keyed one | the switches, the tools moved, the reproduction |
| The acceptance search | none in the tree; its report on #4483 | 0 | 0 | item 24, and the order by throughput per GPU beside the hand-run search's, not gated; GPU: none, the reproduction holding the pair's | every task above, the reproduction's outcome naming the laws |

**D139's code tasks**, each a module and its tests, cut by topic 20 D138's split; estimates
in lines, a moved or deleted line weighing a quarter. Only the wiring waits outside this
table, on results that recommend none; it meets #4869 in a merge, whichever lands second
(*Dependencies*).

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| The `pd` shape and the default SLO | `compass/tools/advice/space.py` (`pd`; its three refusals; `slo` optional where a `pd` candidate is; a `pd` point with no counts), `tests/compass/test_advice_space_pd.py` | 40 to 70 | 60 to 100 | a `pd` space expanding to one candidate a shape pair, its points with no counts; each refusal by name, a bad `deployment`'s keeping the words `test_advice_space.py` matches with `pd` after them; with no `slo`, `max_ttft_p90_s` 5; `test_advice_space.py` unchanged and passing | none |
| The AgentX replay | `compass/tools/advice/replay.py`, `tests/compass/test_advice_replay.py`; the issue for the general fix of its lane values, one home `client.sh` and the replay both read, opened by the task and named in its module | 200 to 300 | 100 to 160 | on the full-length corpus the roof4 grids ran, MiniMax-M3.1-Flash at c = 256 under `cache_aware` with a P cache of 11.46M tokens: the hit at 3 and 4 prefill instances within half a point of the prototype's 78.2% and 84.7%, and Z beside its 17.72 s; the lane values' test red when one of `client.sh --agentx`'s flags changes | none |
| The estimate and its rounds | `compass/tools/advice/size.py` (the inputs it takes, the fixed point, the checks, N*, each round's plan, the lines), `tests/compass/test_advice_size.py` | 250 to 350 | 150 to 250 | on scenario 15's inputs, the replay's hits given, each ratio of its table, N* 20 GPUs and round 1 as listed; on stated outcomes, round 2's three points, and a bracket point meeting the SLO stepping the bracket down, within 8 | the replay |
| The start's sizing record | `compass/engines/atom/runner/overrides.py` (`get_num_blocks` writing each rank's pool record into the start's directory and, under `COMPASS_SIZE_PROBE`, the price of each of its side's designed steps through the installed backend), `tests/compass/test_runner_size_record.py` | 80 to 140 | 80 to 140 | a stub runner under a step-stub backend: the record holding its reply's blocks, block size, block bytes, entries, DP and DCP widths and `max_num_seqs`, and each designed step's price equal to the backend's for that view, a DP side's views carrying the group's `moe_routed_rows`, which the roofline refuses a DP MoE view without; with no probe, no prices; wired by the inputs task | none |
| The inputs from Compass | `compass/engines/atom/advice/size_inputs.py` (a start's records and the recipe read into inputs with their sources, the transfer priced; the backtest's own 1P1D start through `check.serving` and `check.launched` under a probe file its caller writes), `tests/compass/test_advice_size_inputs.py` | 200 to 320 | 150 to 250 | GLM-5.3-Flash TP4 to TP4 and MiniMax-M3.1-Flash PP4 to TP4 on the step roofline, each started at 1P1D by this module on the functional-test node's CPU: each input with its source, mu_P and ITL at 1 and 64 rows beside the prototype's (75.4K and 185K tokens a second; its fits), each difference stated; each missing input refused naming the side, its arguments and the input | the start's sizing record |
| The backtest | `compass/tools/advice/size.py` (`__main__`, `--backtest`), `tests/compass/test_advice_size_backtest.py` | 150 to 250 | 60 to 120 | item 26 on the functional-test node, the starts' and pricings' CPU time stated | the estimate, the inputs |
| DeepSeek-V4.1's decode readings at the head | none in the tree: two `compass measure memory` starts, D TP8's and D DEP8's, each with its side's arguments and variables as the grid ran them, on the head's image (aiter a4be7a9bf: the head does not start at the grid's decode aiter 977531f13, [Ruling on #5068](https://github.com/jgong5/ATOM/issues/5068#issuecomment-7830712310)), published at their own key, then copied by `scripts/compass/pair/rekey.py` into the store the backtest reads DeepSeek-V4.1's readings from, at aiter 977531f13, their terms declared; GPU: one 8-GPU functional-test lease, about 20 GPU-minutes ([Ruling on #5006](https://github.com/jgong5/ATOM/issues/5006#issuecomment-7795434735)) | 0 | 0 | each new entry's KV blocks beside the old one's re-keyed, each start's mono lines, its image's aiter, triton and FlyDSL beside the grid's; the four pairs' 1P1D starts (P DEP4 or DEP2, D TP8 or DEP8) accepted at the tip; item 26 over A1 as the [Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859) restates it, Kimi-K3 and Qwen3.8-Flash-Next out: at least 116 of 122 points and 19 of 20 groups | the backtest |
| Sizing in `compass advice` | `compass/tools/advice/__main__.py` (the replay's lanes and each `pd` candidate's probe file before the check, named in its `size_probe`; the records read through `size_inputs.py`; the rounds; the SLO-only rerun), `compass/engines/atom/advice/check.py` (a `pd` point judged and given its one start, 1P1D under `COMPASS_SIZE_PROBE` from its candidate's `size_probe`, its directory in `STATES`; its refusals), `compass/tools/advice/size.py` (`Search`'s N\*, the rounds from stated outcomes, the pivot's bracket and edge, the lines), `compass/tools/advice/results.py` (`sizing.json` and its lines: N\*, the rounds, each simulated deployment joined with its row's SLO mark, the pivot's bracket and edge, no recommendation), `scripts/compass/ADVICE.md` (`pd`, `slo`'s default, `sizing.json`, a sized search's SLO-only rerun), `tests/compass/test_advice_sizing.py`, `test_advice_size.py` | about 450 | about 290 | on a step-stub space whose start records a fixture states, a `pd` point sized, simulated in two rounds and bracketed, `sizing.json` holding every judged row; a side with no step price refused naming it; on scenario 15's inputs N\* 20 GPUs and round 1 as listed, and on stated outcomes round 2 as scenario 15 walks it, a bracket point meeting the SLO stepping the bracket down, within 8; item 28 | the `pd` shape, the replay, the estimate, the inputs, results that recommend none; #4869 a merge, whichever lands second |
| The acceptance spaces and runs | `scripts/compass/spaces/` (GLM-5.3-Flash's and MiniMax-M3.1-Flash's sized spaces and the refusal space; Kimi-K3's is #5007's task below), `tests/compass/test_advice_template_sized.py`; the runs' report on #4881 | about 75 | about 35 | item 27 and its refusal space on the functional-test node for its two spaces: each search at most 8 points, its smallest simulated deployment meeting TTFT p90 at most 5 s with its bracket simulated, GLM-5.3-Flash's within 16 GPUs; every judged deployment's checks, binding check and inputs' sources printed; the refusal space refused naming the side, its arguments and the input; each search's points and CPU hours stated | the backtest, sizing in `compass advice` |

**D140's code tasks**, each a module and its tests, cut by topic 20 D138's split; estimates
in lines, a moved or deleted line weighing a quarter. The budget space and phase one wait
only for #4887; the cell's search, the wiring and the runs wait for #4893 (*Dependencies*).

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| The budget space and its layouts | `compass/tools/advice/layouts.py` (new: the dimensions and their words, each side's layouts within a node and the budget, the `layouts` rules, the names, the placement on nodes), `compass/tools/advice/space.py` (`budget`, `layouts` and their refusals; phase one's expansion; the searchable sides' pairs as `pd` candidates), `scripts/compass/spaces/` (DeepSeek-V4.1-Flash's and MiniMax-M3.1-Flash's budget spaces at item 29's budgets, their rules the grids' arguments), `tests/compass/test_advice_layouts.py`, `test_advice_template_budget.py` | 250 to 380 | 180 to 280 | each budget space expanded: each grid layout among its side's layouts, its words with the rules' equal to the grid's (`dsv41roof/envR.sh`, `roof4/bin/env_m31.sh`); each refusal by name; TP6, TP6 and TP4 not placed on two nodes though their 16 GPUs fit the count, P DEP4 + D DEP8 placed | #4887 |
| Phase one and the listing | `compass/engines/atom/advice/check.py` (each layout judged once: the resolution batched, the readings verdict and its command, the roofline's classification, layouts ATOM resolves alike grouped; `layouts.json`), `compass/tools/advice/__main__.py` (`--layouts`), `tests/compass/test_advice_check_layouts.py` | 150 to 250 | 150 to 250 | item 29 on the functional-test node, each space's CPU time stated | the budget space |
| The cell's search | `compass/tools/advice/size.py` (`Cell`: its pairs' `Search` objects, the placement through `layouts.py`, the levels, the rounds, the pivot from each simulated point's stated SLO mark and throughput per GPU, the frontier's three nearest when none is stable, the cap, each simulated deployment and why each judged one was not simulated, its record and lines, no answer in either), `tests/compass/test_advice_cell.py` | 150 to 250 | 150 to 250 | on scenario 20's rows given as the estimate's: the levels and round 1 as listed, and on stated outcomes the rounds as walked, a bracket point meeting the SLO with less throughput per GPU than the pivot leaving it the pivot, and two meeting points of equal throughput per GPU leaving the one simulated first; on scenario 22's, its three points and that none meets, and at c = 1024 the frontier's three; each row not simulated with its reason; no plan past 12 points | the budget space, #4893 |
| The budget search in `compass advice` | `compass/tools/advice/__main__.py` (phase two after phase one: the pairs to the check and its starts, a cell a concurrency, the rounds, the SLO-only rerun), `compass/tools/advice/results.py` (each cell's lines, its simulated deployments joined with their result rows; a budget space's results with no recommendation, runner-up or their text), `scripts/compass/ADVICE.md` (the budget space), `tests/compass/test_advice_budget.py` | 150 to 250 | 150 to 250 | on a step-stub budget space whose start records a fixture states: two pairs sized; a cell simulated in rounds, each simulated deployment printed with the GPUs it uses of the budget, its checks, its row's metrics and SLO mark, and nothing as a recommendation, a runner-up or their text; a cell with no stable deployment saying none meets and naming its lowest TTFT p90; item 32 | phase one, the cell's search, #4893 |
| The acceptance runs | `scripts/compass/spaces/` (item 30's budget spaces and reference spaces), `tests/compass/test_advice_template_budget.py`; the runs' report on #5015 | 60 to 120 | 20 to 40 | items 30, 31 and 33 on the functional-test node, both sides of each cell's A2 read from the two outputs' result rows, each search's and reference's points and CPU hours stated; DeepSeek-V4.1's cells after #5006's task | the budget search in `compass advice`, #5006's task |

**#5007's code tasks**, cut by topic 20 D138's split; estimates in lines, a moved or
deleted line weighing a quarter. The backtest's waits only for #5006's task, its code
reached from the backtest's entry point; the field's follows it and #4887; Kimi-K3's space
follows the field, #4893 and #4894 (*Dependencies*).

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| Kimi-K3 in the backtest | `compass/engines/atom/advice/check.py` (`serving`: `--lmcache-offload` from the candidate's `lmcache_offload`), `compass/engines/atom/advice/size_inputs.py` (`_tier`: the connector ATOM selects, the `lmcache_offload` tier, a pipelined one refused), `compass/tools/advice/size.py` (`READ`, `configuration`, `_candidate`, each side's variables where the env script defines `role_env`), `scripts/compass/backtest_points.json` (Kimi-K3's K1 to K3 and the four DeepSeek-V4.1 pairs with a D TP8 or DEP8 side), `tests/compass/test_advice_offload_tier.py` (new), `tests/compass/test_advice_size_backtest.py` (its refused example a run flag no configuration reads, since `--lmcache-offload` is read now) | 60 to 110 | 80 to 140 | item 26 on the functional-test node, the starts' and pricings' CPU time stated; Kimi-K3's pair started once with its run file's entry, its tier 49,367,040 tokens with its source, and each of its points' rebuilt `PREFILL_ENV` and `DECODE_ENV` equal to the `P env:` and `D env:` lines of its `sim.log` | #5006's task |
| The space names the entry | `compass/tools/advice/space.py` (`lmcache_offload` in `BLOCK`, an absolute path, set once a candidate, in the candidate), `scripts/compass/ADVICE.md` (the field beside `mooncake_store`, its refusal row), `tests/compass/test_advice_space_offload.py` (new) | 20 to 40 | 40 to 70 | a space naming the entry expands with it in each candidate and `candidates.json`; a relative path and two blocks naming it apart refused by name; `check.serving`'s commands for a single-node and an xPyD point of it each holding `--lmcache-offload` that file; `test_advice_space.py` unchanged and passing | Kimi-K3 in the backtest, #4887 |
| Kimi-K3's sized space and its A2 run | `scripts/compass/spaces/` (Kimi-K3's: one `pd` candidate, P TP8 DCP8 and D TP8 DCP8 with each side's arguments and variables as `kimi_V22a_c128` ran, the entry, c = 128, no `slo`, no router field), `tests/compass/test_advice_template_sized.py` (its case); the run's report on #4881 | about 70 | about 15 | item 27 for Kimi-K3 on the functional-test node: at most 8 points, the smallest simulated deployment meeting TTFT p90 at most 5 s within 32 GPUs, its bracket simulated, every judged deployment's checks, binding check and inputs' sources printed; each point's CPU hours stated | the space names the entry, #4893, #4894 |

**The Ruling on #4881's code task**, cut by topic 20 D138's split; an estimate in lines, a
moved or deleted line weighing a quarter. It waits on no issue (*Dependencies*).

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| Results that recommend none | `compass/tools/advice/results.py` (no `recommendation`, `runner_up` or `text` in `results.json` or the printed lines; each row's SLO mark in the table), `compass/tools/advice/dashboard.py` (no ring, ring legend or recommendation's section; the mark in the table and hover text), `compass/tools/advice/__main__.py` (its docstring), each guide and skill page that names the recommendation (`scripts/compass/*.md`, `.claude/skills/compass-advice/`), `tests/compass/test_advice_results.py`, `test_advice_dashboard.py`, `test_advice_roofline.py` (the tests asserting the recommendation, the runner-up or their text, and no other) | 120 to 200 | 40 to 90 | item 28 in the CPU gate container; on `test_advice_results.py`'s step-stub search, `results.json` and the printed lines holding no recommendation, runner-up or text, each row's mark met or each bound missed with its value, and `dashboard.html` no ring and no recommendation's section; item 7 | none |

**D140.1's and D140.2's code tasks**, each a module and its tests, cut by topic 20 D138's
split so that each can be built on 2026-12-22 beside the others; estimates in lines, a moved
or deleted line weighing a quarter. A task stacked on another builds against the interface
this decision states and lands after it.

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| The bounded walk | `compass/tools/advice/bounds.py` (new: B1, B3, the stability margin, the lowered prices, `MARGINS` with scenario 26's evidence and kimi_K3_c64's 0.19 as their first sources), `compass/tools/advice/size.py` (`Cell`: the walk over the deployments within the stability margin, the ceiling, each skip and violation in its record), `tests/compass/test_advice_bounds.py` (new), `tests/compass/test_advice_cell.py` | 150 to 250 | 150 to 250 | on scenario 26's rows given as the estimate's and B* 59,505: levels 9 to 12 skipped by B1, level 8's 1P2D and its 1P4D at ratio 1.18 by B3, 20 open and the ceiling named at 12; a deployment at ratio 1.20 skipped with 1 + s; with a level-6 outcome at 75,000 meeting, the walk ending after its first round; a point above its bound marking the cell; no plan past 12 | #5236 |
| The cell's lines and bounded calibration | `compass/tools/advice/__main__.py` (`--roofline`, its refusals; layouts lacking a law paired; each such pair's search from ROOF_OUT's start, lowered), `compass/tools/advice/results.py` (`cells`: each skip, the ceiling, each violation, each layout lacking a law), `tests/compass/test_advice_budget.py` | 150 to 250 | 150 to 250 | on a step-stub budget space whose start records a fixture states, run twice, once as ROOF_OUT: each layout lacking a law bounded out or open, highest bound first, with its pair's command; each skip printed with its bound and inputs; a ROOF_OUT of another head refused by name | the bounded walk |
| The `margins` field | `compass/tools/advice/space.py` (`margins` in `_check`: each key a margin `bounds.MARGINS` names, refused by name where narrower or unknown), `compass/tools/advice/__main__.py` (a rerun changing only the SLO or the margins re-plans each cell from OUT's outcomes), `tests/compass/test_advice_space_margins.py` (new) | 30 to 60 | 50 to 90 | a `margins` narrower than `MARGINS`, or naming another margin, refused by name; a wider one in each cell's bounds and lines with its source; a rerun changing only `margins` re-planning with nothing simulated again; `test_advice_space.py` unchanged and passing | the Store entry by world, the cell's lines and bounded calibration |
| The Store entry by world | `compass/tools/advice/space.py` (`mooncake_store` an object by world, its refusals, each pair's path), `compass/tools/advice/layouts.py` (a layout's writer world), `tests/compass/test_advice_space_store.py` (new) | 40 to 80 | 60 to 100 | the case's budget space naming entries at worlds 1, 2 and 4: each pair's path its prefill's world's (P DEP2 1, P TP2 and TP1.PP2 2, P TP1.PP4 and TP4 4); a key that is not the entry's `world` refused by name; `test_advice_space.py` and `test_advice_layouts.py` unchanged and passing | #5236 |
| V1's law beside the roofline | `compass/engines/atom/validate/bound.py` (`--law`), `tests/compass/test_validate_bound_law.py` (new) | 80 to 140 | 80 to 140 | on a record fixture and a step-stub law: each step's law over roofline, the lowest and where, the margin; a law pricing a step under the roofline named | none |
| V2's report | `compass/tools/advice/margins.py` (new), `tests/compass/test_advice_margins.py` (new) | 120 to 200 | 100 to 160 | on fixtures of a `backtest.json` with its summaries and a budget output: each point's simulated throughput over its estimate and over its B1, the worst of each with its point, and the stability margin, the largest binding ratio less 1 among the points that met the SLO, with its point | the bounded walk |
| MiniMax-M3.1-Flash's side-pair config | `scripts/compass/pair/m31.json` (new), `scripts/compass/pair/README.md` (its section) | 100 to 200 | 0 | on the functional-test node's CPU: `design.py` writes the design of P TP1.PP4 + D DEP2 under the case's recipe, and the tip's `scripts/compass/spaces/minimax-m31-budget-mi355x-pit2.json` with `backend` left out and `calibration_config` naming the new config gives that pair a `pair/calibrate.sh` command, not "no command" | none |
| The guide | `scripts/compass/ADVICE.md`, `.claude/skills/compass-advice/` (the bounds, the stability margin, `--roofline`, `margins`, the Store entry by world) | 0 | 0 | prose only; lands with no gate | the bounded walk, the cell's lines, the `margins` field, the Store entry by world |
| The walk while none meets (#5318) | `compass/tools/advice/size.py` (`Cell.plan`: after a round with no point meeting, and while none does, the open deployments with a side no taken deployment holds first, then the rest, each in the walk's order; such a round's why naming the sides it tries), `tests/compass/test_advice_cell.py` | 30 to 60 | 80 to 140 | item 43: a test on a fixture of #5032's 8-GPU c = 64 rows within 1 + s (pair, counts, estimate, binding ratio, bounds) and scenario 28's outcomes, and both cells replayed at the task's head from #5032's outputs on the functional-test node, as scenario 28 does; with a round-1 point meeting, every round as before; `test_while_none_meets_a_round_takes_the_next_three_across_levels` expecting the rounds the rule orders, the change it makes | none |

**#5977's code tasks**, each a module and its tests, estimates as above.

| Task | Files | Code | Tests | Named result | Depends on |
|---|---|---|---|---|---|
| The walk by levels | `compass/tools/advice/size.py` (`Cell.plan`: round 1 the estimate's three; then a level a round, at the ceiling's pace while none meets and down from the least meeting level once one does, each level's sides not taken first; each round's why naming its level and its rule; `Cell.record`'s levels at the ceiling), `compass/tools/advice/results.py` (each level's points at the ceiling), `scripts/compass/ADVICE.md` and `.claude/skills/compass-advice/` (the walk, the ceiling), `tests/compass/test_advice_cell.py` | 70 to 120 | 120 to 180 | item 43's walk: `Cell.plan` at the task's head over #5032's c = 64 cells, rebuilt from their outputs on the functional-test node, and #5287's, from ROOF_OUT on AAC's mi355-gpu-55, each deployment's outcome from the points on record, its rounds scenario 29's D; a test on a fixture of the 8-GPU cell's rows and outcomes; each existing test whose rounds the change moves named in the PR with the rounds it now expects | none |
| Margins by client | `compass/tools/advice/bounds.py` (each `Margin`'s client; `MARGINS` under aiperf 0.16.0 from V2's report), `compass/tools/advice/size.py` (`Cell.bounded` false where a simulated point ran another client than its margins'), `compass/tools/advice/results.py` (each row's client from its export; the line naming both versions), `compass/tools/advice/margins.py` (one client a margin, a backtest point's named by the caller; a listed search's points beside a budget output's cell), `scripts/compass/ADVICE.md`, `tests/compass/test_advice_bounds.py`, `test_advice_margins.py`, `test_advice_cell.py` | 80 to 150 | 120 to 180 | V2 at the task's head over #5287's ROOF_OUT, spot check and listed points on mi355-gpu-55's NVMe: closed-loop 0.052, estimate 0.218 and stability 0.19, each with its point and client, set in `MARGINS`; on a fixture, a cell whose rows state aiperf 0.12.0 under 0.16.0's margins, and one whose row states no version, each skipping nothing by B1 or B3, with its line; two clients' points refused in one margin | the walk by levels |

**The case's runs**, the acceptance of items 36 to 42 as the owner's Rulings on #5247 set
them (scenario 27), each after the code it names has landed; no code task waits on any of
them. GPU work goes through gpool as the run's constraints state: recordings and real runs
are perf work on perf nodes, a memory reading functional work, each lease released as its
last start ends; fits, simulations and searches run on the functional-test node's CPUs.

| Run | What | GPU | Waits on |
|---|---|---|---|
| V1 | `bound.py --law` over every calibrated law with records present; `MARGINS`' roofline margin set with its report, a one-line PR | none | V1's law beside the roofline |
| V2 | the backtest at the tip (item 26's command) and #5032's budget outputs through `margins.py`; `MARGINS`' closed-loop, estimate and stability margins set with the report, s at least 0.19, a one-line PR | none | V2's report |
| The Store entries | P DEP2 beside D TP4 and P TP2 beside D TP2 records with `OFFLOAD_PROFILE=1`, `fit_offload` on CPU; the entries published, the case's spaces naming them; by the [Ruling on #5287](https://github.com/jgong5/ATOM/issues/5287#issuecomment-8037446844), #5747's three form entries the same way on the case's recipe (D140.2) | a whole perf node a world, about 3 h each; #5747's a node a form, within its 110 GPU-hour cap | none to record but #5747's, the recipe; the Store entry by world, and #5748's by layout, to use them |
| The recipe | #5530: `rr2`'s three settings by [Ruling (c) on #5530](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7998662794), its 3,600 s window check on the 8-GPU 1P1D, P TP1.PP4 beside D TP4.ICP and beside D DEP4; #5284 puts the three in the case's two spaces and pins the case's head; #5578 measures there the readings of the case's prefill layouts at `--max-num-seqs` 24 | one memory reading of P TP1.PP4 at `--max-num-seqs` 24, a 4-GPU functional lease ([Ruling (auto) on #5530](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7988697592)); #5578's readings, one functional node, about 16 GPU-hours leased | the case's two spaces (PR #5525); #5578 the case's head |
| The roofline search | the case's two space files in `scripts/compass/spaces/`, at c = 64 with the entries by world and by prefill layout, the side-pair config and the settled recipe, one with `backend: step_roofline`; at the case's head, that one's search to its last line (ROOF_OUT), its spot check, and its ranking of what the bounds leave by roofline throughput per GPU (#5287) | none | the bounded walk, the cell's lines, the Store entry by world, #5748's by layout, V2, the Store entries, the recipe |
| The calibrations | #5579: #5285's laws moved out of the case's store; P TP1.PP2 + D TP4.ICP, the pair the ranking's top-ranked deployments use, calibrated anew on the case's recipe by its `pair/calibrate.sh` command, two records a side (#5576), fits on CPU, each law passing the reuse check, each law's V1 line | the pair's recordings on pit2's perf nodes, 6-GPU leases, 32.9 GPU-hours | V1, the roofline search's ranking, #5576 |
| The roofline search again | #5996: #5287's space at the head holding #5977's tasks, its walk to its last line, spot check and ranking on AAC, CPU only; #6126: the same at #6112's sizing fix, 30ceefcc3, ROOF_OUT at #5286's head, its ranking, and the roofline prices of #5288's runs at that head, a run it did not simulate priced as a listed candidate of ROOF_SPACE simulated there | none | #5977's tasks; #6126 on #6112 |
| The step-linear search | #5286: the case's step-linear search with `--roofline ROOF_OUT` at #6126's head on #5579's laws to its last line, the recommendation among the layouts with laws; each layout lacking a law bounded out with its bound, past 1 + s, with no bound and why, or open, highest bound first with its pair's command | none | the roofline search again, the calibrations |
| The open pairs calibrated | #6159, then #6160, by the [Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298), item 3: the first open pair of the last listing, highest bound first, by its printed `pair/calibrate.sh` command, recorded and fitted as #5579's, each law passing the reuse check, each law's V1 line; a pair past one node, or with its prefill past GPUs 0 to 3, passed over and named; each followed by the step-linear search again in #5286's OUT, SPACE unchanged, a full run; a layout still open after the second, a ruling request | a whole perf node a pair, the run's only pit2 lease at a time; the top 2 within 60 GPU-hours beyond #5579's 32.9; past it, a ruling request | the step-linear search; #6160 on #6159 |
| The real runs | #5288, by the Ruling of 12-27, item 4: the last step-linear search's recommendation verified against R*, set by runs 1 and 2 under the earlier loop. R*'s deployment is verified by run 1; another runs for real at the search's head, seed 42, at the placement its cell line printed, `deploy.sh OUT record` then `client.sh` at c = 64 for the space's window, and where it meets the SLO R*'s deployment runs again there; with no recommendation nothing runs | at most 6 runs and 90 GPU-hours, runs 1 and 2 included, one lease a run, about 1.75 h each; past either cap, a ruling request | the open pairs calibrated |
| The report | items 36 to 42 on #5247 (#5289), with each run's commit, space, CPU hours and lease | none | every run above |

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D108 | Fitting apart from searching: a candidate is simulated once its law exists; the halves meet only through the store and a calibration's `status` file, the search owning no calibration, fitting, reuse judgement or version management. A user guide, `scripts/compass/ADVICE.md`, exact enough that an agent following it fills the development template's space file, entered by an agent through the `compass` skill, which routes the ask and asks the backend, but not of a search, and followed through the `compass-advice` skill, which asks which of three searches the user wants and recommends from step linear results, a what-if through the `compass-whatif` skill; an agent starts a calibration only on the user's yes. | 2026-11-13 ([#3355](https://github.com/jgong5/ATOM/issues/3355), [#3363](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6845852318)); the skill 2026-12-08 ([ruling on #4533](https://github.com/jgong5/ATOM/pull/4539#issuecomment-7511780917)); the entry skill 2026-12-09 ([#4565](https://github.com/jgong5/ATOM/issues/4565)); the what-if skill 2026-12-18 ([#5087](https://github.com/jgong5/ATOM/issues/5087)); its name `compass-whatif` 2026-12-21 (`23` D170); the three searches and the recommendation 2026-12-26 ([#6047](https://github.com/jgong5/ATOM/issues/6047)) |
| D109 | `compass advice SPACE OUT` checks each candidate (searchable, missing a law, calibrating, refused) and each point's readings (missing readings, with the `measure memory` command `run --check` prints), simulates each searchable point on a fresh server with no step roofline, unless the space names it the backend, which judges no law and names no calibration, and writes the results; it never calibrates, and runs at the integration head, on any host's CPU with no GPU device. Amends `13` D80: it starts the client and takes a workload, and `run --check` resolves a prefill or decode side. | 2026-11-13 (#3355, #3363); any host's CPU with no GPU device 2026-11-24 ([#4006 Ruling](https://github.com/jgong5/ATOM/pull/4006#issuecomment-7130990480)); the step roofline as the backend 2026-12-09 ([#4563](https://github.com/jgong5/ATOM/issues/4563)) |
| D110 | The user provides the space file, by hand or through an agent following the guide from what the user asks for, a recipe or real-run arguments; it names the shared store and, for a frozen search, its commit; it expands deterministically into candidates, each naming its ATOM basis and departures; the templates live in `scripts/compass/spaces/`, no default; it is the search's input, not a level of `13` D79's precedence nor the config file it rejects. Its format: one JSON object, the dimensions' product less the exclusions, each candidate `common`'s block and its values', two blocks setting one thing apart refused; a candidate offloading to a Mooncake Store names its run-file entry, which every point takes, as one offloading through `lmcache_offload` names that entry, handed to every start, its agreement with the instances held by the start; a `backend`, step linear laws or the step roofline alone. | 2026-11-13 (#3355, #3363); D79 settled 2026-11-14 ([#3363](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6871001927)); the format 2026-11-14 (#3448); the `lmcache_server` field, each offloading point's port and the router's flags 2026-11-15 ([#3477](https://github.com/jgong5/ATOM/issues/3477#issuecomment-6887140315)); the `mooncake_store` field 2026-11-24 ([#3670](https://github.com/jgong5/ATOM/issues/3670)); the `backend` field 2026-12-09 ([#4563](https://github.com/jgong5/ATOM/issues/4563)); the `lmcache_offload` field 2026-12-18 ([#5007](https://github.com/jgong5/ATOM/issues/5007), the [Ruling on #4892](https://github.com/jgong5/ATOM/issues/4892#issuecomment-7792980859)) |
| D111 | InferenceX's metrics by #3264's code, and the search's computed-token throughput and P90 end-to-end latency from the same export; the frontier of throughput per GPU against P90 interactivity; the result table, a row per point with its SLO mark, met or each bound missed with its value; no recommendation, runner-up or their text in any space, the user choosing among the rows. A 1P1D point's GPUs are its prefill side's plus its decode side's, each from its own engine record. | 2026-11-13 (#3355); the GPU count 2026-11-14 ([#3454](https://github.com/jgong5/ATOM/issues/3454)); no recommendation and each point's SLO mark 2026-12-18 ([Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)) |
| D112 | Calibrated data serves a candidate only with the same key, not invalidated, enough coverage (a decode vector for every scheduled rung before the search, each point's extrapolated share reported after it) and `08` D47's three figures on each leave-one-run-out fold within #627's 5% gate, a law at the head past it refused, but a side pair's IRSW4 laws, which report theirs under IRSW4's own validation (D123); a law's verdict is reuse or calibrate, a point's readings' reuse or measure, and a tree whose ATOM digest is not the head's, the remote tip's or a frozen commit's, is refused naming both. A store law reaches a later head only checked in re-keyed. A search may mix laws fitted at different commits, each point's provenance naming its law's commit; the showcase's are all fitted at its one frozen commit. | 2026-11-13 (#3355, #3363; the head by ATOM's digest, [#3363](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6854911957); coverage in two parts, [#3363](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6857982216); the accuracy bar, [#3363](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6869501859)); requirement 2's readings taken again by `07` D41's rule, 2026-11-17 ([#2899](https://github.com/jgong5/ATOM/issues/2899)); a P/D prefill side's relay, requirement 5, 2026-12-06 (D123); a side pair's IRSW4 laws reporting their held-out figures, not refused for them, IRSW4's Cell C validation (#4479) standing for requirement 4 on them, every other law keeping the 5% gate, 2026-12-07 ([Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7473817973)); IRSW4's law set re-keyed by `rekey.py` serving cell X's side pair from its own store once one real record at the head checks it, in place of requirement 2's checked-in law file, the same day ([Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711)); memory readings re-keyed by `rekey.py` into a store of their own serving as declared, each member stating `assumed` with the ATOM digest and stack it was measured at or re-keyed from, 2026-12-15 ([Ruling on #4891](https://github.com/jgong5/ATOM/issues/4891#issuecomment-7732950655)) |
| D113 | The step linear backend lists a configuration's missing records, for a missing law or decode rung, as one `calibrate.sh` command, which takes a GPU list, publishes into `STORE` and reports each step in `status`; a readings gap is measured alone; with no top-up in place, a configuration lacking coverage is calibrated again into a new store, the readings of every configuration borrowing its law with it, as is a publish meeting a readings key an older tree's entry holds, and each candidate runs on the latest store holding its store inputs; each calibration is timed per step; a 1P1D configuration takes one command, its records `deploy.sh record`s, publishing into one store and fitting only the sides that store will lack, a side an earlier candidate's calibration publishes there borrowed. | 2026-11-13 (#3355, #3363); the 1P1D calibration due 2026-11-24 ([#3670](https://github.com/jgong5/ATOM/issues/3670)) |
| D114 | Every run writes its per-request split when it ends, apart from `summary.json`; an op-level run's op-family split sums pricing's prices per step phase. Amends `13` D80's outputs of `run`, `record` and `deploy.sh`. | 2026-11-13 (#3355); the format 2026-11-14 ([#3458](https://github.com/jgong5/ATOM/issues/3458)); a `resource_bound` `Par` shown whole 2026-11-18 ([#3707](https://github.com/jgong5/ATOM/pull/3707#issuecomment-6968684379)), host time named beside the DP group's slowest rank the same day ([#3707](https://github.com/jgong5/ATOM/pull/3707#discussion_r4609386973)) |
| D115 | Two static views reading files only: the search's dashboard, a page of Compass's own, each point marked by grading state and method shares, with a reference layer from the file `--reference` names; and every run's `report.html`, a graded cell's grades read from the `grades.json` grading writes into the cell, which renders the cell's reports again. Beside `report.html`, every simulated run's `prometheus.html`: CI's report, `export_report.py` unchanged, over the run's series (`11` D74), marked simulated, the GPU panels predicted, the router's TTFT empty; or `prometheus.txt` with why, the stop not failing. | 2026-11-13 (#3355, #3363); the page Compass's own 2026-11-15 ([#3465](https://github.com/jgong5/ATOM/issues/3465)); the Prometheus report 2026-11-16 ([#3584](https://github.com/jgong5/ATOM/issues/3584)); its query's end and the tools written whole 2026-11-17 ([#3611](https://github.com/jgong5/ATOM/issues/3611)); no reference layer on the development template 2026-11-24 ([#3670](https://github.com/jgong5/ATOM/issues/3670)) |
| D116 | Developed on MiniMax-M3.1-Flash's one-node 1P1D recipe (ROCm/ATOM `b32dca87`) on pit2's MI355X, its held-out points graded by `08` D45.1 as `08` D50's M3 adoption set (`16` D95.3) and every other point ungraded: one PP4 x TP1 prefill with DSpark and a Mooncake Store tier; decode A, TP4 with indexer CP, and decode B, DEP4; each calibrated anew under a gpool lease, B's calibration borrowing A's prefill law, at 1 to 256 clients, each departure from the recipe stated; DeepSeek-V4-Pro's S1, S2, S5, P1 and P3 cut. | 2026-11-13 (#3355); P1 calibrated anew 2026-11-16 ([#3493](https://github.com/jgong5/ATOM/pull/3493#issuecomment-6906479025)); moved to pit2's MI355X and to the MiniMax-M3.1-Flash recipe 2026-11-24 ([#3670](https://github.com/jgong5/ATOM/issues/3670#issuecomment-7127634115), [Ruling](https://github.com/jgong5/ATOM/issues/3670#issuecomment-7130535680)); checked against held-out real runs at ROCm/ATOM `0368ec741`, three spaced rounds a point graded by `08` D45.1, the recommendation the real best or inside the rounds' band, and M3's adoption exit at the commit decodes A and B bind on the integration branch (`16` D95.3), 2026-11-28, 2026-11-30 and 2026-12-02 (#4145, #4171) |
| D117 | Moved to MiniMax-M3 once its Compass features land and #3265 passes, calibrated on the development nodes from #3256's arms at one frozen commit, where its simulations and validation runs run too, every point priced by the step linear law alone, a step past its records extrapolated and reported, and the pricing reopened if #3256's grading fails the law where the step grid passes ([#3363](https://github.com/jgong5/ATOM/pull/3363#issuecomment-6857982216)); the showcase validation runs real two configurations read from the search's rows (the row with the most throughput per GPU meeting the SLO with no refusal, and at its concurrency another configuration's by the same rule), graded by `08` D44, their real order compared with the simulated one, each point's `08` D45.1 verdict beside its grade, not gated. Amends `08` D50. | 2026-11-13 (#3355, #3363); after M3, outside its exit (`16` D95.3), 2026-11-28; its two read from the rows 2026-12-18 ([Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)) |
| D122 | A calibration carried to a CPU machine as one bundle: `store/`, a copy of each entry the run's resolution loads; `inputs/`, each file the command names outside the tree; and `manifest.json`, the command whole with its environment and each entry's and file's digest, restating no key. Written by `compass run --export` and `deploy.sh B export`, and at `calibrate.sh`'s end, refusing op-level and `--coverage` runs, `--on` and a run switch set; checked and replayed by `--bundle B` on `compass run` and `deploy.sh run`, which takes the place of every flag it replays but the per-run ones, the model directory the user's. A carried path is no part of the configuration, the check holding the replay's to the export's key by key. The idle and wake values are held by the laws of the side they price (#4380, #4341), their variables gone, and `--check` names stale a law fitted before that needs one. The image, tree, model, atomesh and workload stay the user's. A deployment's side resolves its laws under the variables its instances start with, `PREFILL_ENV` or `DECODE_ENV` and `--env` over the process's, wherever it resolves, so no side's variables need `--on`; the bundle's check compares the tree's digest before the seal and fails exactly where export refuses, a law's missing decode rungs printed and passing. Amends `13` D80, D81. | 2026-12-01 ([#4334](https://github.com/jgong5/ATOM/issues/4334)); each side's variables and the check's verdict the same day ([#4358](https://github.com/jgong5/ATOM/issues/4358)) |
| D123 | xPyD deployments: a block's `deployment` takes `<x>p<y>d`, every instance of a side taking its block, `per_concurrency` refused above one instance a side; laws looked up by key, which x and y move not, the reuse check judging one instance a side, adding a fifth requirement, a P/D prefill side's `relay` term, and holding a side pair's laws, those its `pair.json` names, to IRSW4's Cell C validation in place of the fourth's 5% gate, their figures reported; cell X's side pair priced by IRSW4's laws re-keyed to the head and checked by one real `hi` c307:900 record, the reproduction, passing when the record is within 5% of IRSW4's own and its replay's TTFT p90 within 7.1% of the record's, the prefill step law gaining the `idle_group_s` the head's fit states on IRSW4's records, IRSW4's four records re-recorded only on a failure; each side pair calibrated by IRSW4 (#4479): designed real 1P1D records of the pair on one node and both sides' fits, recorded and fitted by one command of the tree, `scripts/compass/pair/calibrate.sh`, IRSW4's tools taken beyond DeepSeek-V4.1 by a config a model, which writes the pair's run switches, params and covered load into `pair.json`; `compass advice` printing that command once a side pair, into the shared store or the calibration's own, and no `calibrate.sh` record list; a P/D point run under IRSW4's 2P2D switches from its pair's `pair.json` and under its shape's topology, a block field; each point's C/x and C/y reported beside its side's covered load; the block field `router` optional, left out Compass's flags and atomesh's default policy; one Store a point from prefill instance 0; D111's GPU count over every instance; results D111's, rows naming the shape and router. Amends D109, D110, D111, D112, D113 and `07` D119. | 2026-12-06 ([#4483](https://github.com/jgong5/ATOM/issues/4483), [first Ruling](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7454167831)); IRSW4's calibration the same day ([second Ruling](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129), [#4492](https://github.com/jgong5/ATOM/issues/4492)); a pair's laws against requirement 4, 2026-12-07 ([Ruling on #4492](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7473817973)); cell X's side pair re-keyed from IRSW4's laws and checked by one real record, not recalibrated at the head, the same day ([Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7475138711)); the reproduction as that re-key and check, its band from IRSW4's Cell B validation, re-recording IRSW4's four records outside it, 2026-12-08 ([Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7488043905)); both conditions gated, real against real within 5% and the replay within TTFT p90 ±7.1%, the same day ([Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7508139871)); the prefill step law given one measured term, `idle_group_s`, at the re-key, no coefficient refitted, as #4380 (#4518, landed after the 12-08 Ruling) makes the head refuse it without one, the same day ([Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7509688365)); M3 cut to one code task, the reuse check admitting a side pair's laws, and one CPU case, cell X's 4P4D at c = 512 on IRSW4's re-keyed laws equal to a hand-run `deploy.sh run`, the rest backlog, 2026-12-09 ([Ruling](https://github.com/jgong5/ATOM/issues/4492#issuecomment-7537305242)) |
| D139 | A P/D deployment sized by Compass: `deployment` `pd`, a listed shape pair with no counts, on AgentX alone, `slo` optional there; the replay's lanes write its probe file first, and the check gives it its one start, 1P1D under that probe; the estimate, #4881's checks on inputs read from Compass (the start's pool record and its side's step prices through the backend its run installed, the connector's record and price of a transfer, the recipe, a replay of the space's traces), gives N*; round 1 simulates N*'s stable splits and their one-smaller and one-larger neighbours, later rounds the bracket of the smallest simulated deployment meeting the SLO and one step up a search, at most 8 points a shape pair, each `pd` point showing its simulated deployments with their SLO marks and that one's bracket and edge, recommending none; every judged deployment's checks, binding check and sources written and printed; a backtest command for the grid points. An `lmcache_offload` prefill's tier is the entry's chunks that fit in a rank's LMCache pool less the state tier's bytes, times the chunk size; the backtest rebuilds a grid point with its run file's offload entry and, where its env script defines `role_env`, each side's variables as its sim script exports them. Amends D110 (`slo`), D109 (the SLO-only rerun) and D123's rejected range of x and y, for `pd` alone. | 2026-12-15 ([#4882](https://github.com/jgong5/ATOM/issues/4882), the requirement on [#4881](https://github.com/jgong5/ATOM/issues/4881)); the `lmcache_offload` tier and Kimi-K3's rebuild 2026-12-18 ([#5007](https://github.com/jgong5/ATOM/issues/5007)); the point its rounds read and no recommendation the same day ([Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746)) |
| D140 | A P/D deployment's layouts and counts chosen within a GPU and node budget: a space states `budget` and lists no shapes or counts; each side's layouts generated from ATOM's parallel dimensions, PP at widths 1 to 8 and the others at 1, 2, 4 and 8, within one node and the budget, the recipe's settings by layout from `layouts` rules, each layout once with the recipe's draft where it states one; phase one judges each layout once (ATOM's resolution, the readings, the roofline's classification, layouts ATOM resolves alike grouped), `--layouts` listing them; phase two pairs the searchable sides as `pd` candidates, each judged by its one 1P1D start; each concurrency's cell walks the GPU levels holding a stable deployment from N*, at most three a level by estimated throughput per GPU, then the bracket of its pivot, the simulated point with the most throughput per GPU among those meeting the SLO, the frontier's three nearest where none is stable, at most 12 points, each deployment not simulated with why; any placement on the budget's nodes; each cell's simulated deployments shown with the GPUs each uses of the budget, its checks and its result row, its last line the one meeting the SLO with the most throughput per GPU, every tied one, or that none meets the SLO, with the lowest TTFT p90; nothing else printed as an answer, recommendation or runner-up. Amends D110 (`dimensions`), D109 (`--layouts`), D111 (no recommendation or runner-up) and D139's search, for budget spaces alone. | 2026-12-17 ([#5016](https://github.com/jgong5/ATOM/issues/5016), the requirement on [#5015](https://github.com/jgong5/ATOM/issues/5015)); each cell's simulated deployments shown and none recommended, the same day ([Ruling on #5015](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7800180089), [#5035](https://github.com/jgong5/ATOM/issues/5035)); widths 1, 2, 4 and 8, each layout once with the recipe's MTP, and each cell's last line its SLO-meeting deployment with the most throughput per GPU, 2026-12-21 ([Ruling](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900014043), [Ruling](https://github.com/jgong5/ATOM/issues/5015#issuecomment-7900126890), [#5232](https://github.com/jgong5/ATOM/issues/5232)); PP at every width from 1 to 8, 2026-12-28 ([#6384](https://github.com/jgong5/ATOM/issues/6384)) |
| D140.1 | The budget search pruned only by bounds, on either backend: the closed-loop bound skips a GPU level, the estimate times its validated margin a deployment, both against the best SLO-meeting simulated point, and the estimate's checks a deployment only past the stability margin s V2 measures, at least 0.19; one walk, three open deployments a round: the estimate's three, then a level a round at the ceiling's pace while none meets and down from the least meeting level once one does, the 12-point ceiling named; a bound a point passes printed, its cell's skips unproven; margins in code with their sources and clients, widened only by a space, a cell whose points ran another client skipping nothing by B1 or B3; V1 a law beside the roofline on its records, V2 the estimate and the closed-loop bound against one client's points, aiperf 0.12.0's #4881's and #5032's, 0.16.0's #5287's; on step linear laws each layout lacking a law bounded by the same space's roofline search, its prices lowered by V1's margin, or open, listed highest bound first with its pair's command; within a level the deployments with a side, a layout and its count, not yet taken first. Amends D140's cell and phase two. | 2026-12-21 ([#5248](https://github.com/jgong5/ATOM/issues/5248), the requirement on [#5247](https://github.com/jgong5/ATOM/issues/5247)); the stability margin the same day ([Ruling (c) on #5251](https://github.com/jgong5/ATOM/pull/5251#issuecomment-7915495371)); the sides while none meets 2026-12-22 ([#5318](https://github.com/jgong5/ATOM/issues/5318), [Ruling](https://github.com/jgong5/ATOM/issues/5318#issuecomment-7938688648)); a layout lacking a law open, not calibrated, and A6's re-check against real runs 2026-12-23 ([Ruling on the proposal](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7985098755), [Ruling on A1 and A6](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7990487920)); the comparison's laws calibrated anew for the top-ranked pairs on `rr2`'s recipe, two records a side, the same day ([Ruling on the step-linear comparison](https://github.com/jgong5/ATOM/issues/5247#issuecomment-7998927914), [Ruling (c) on #5530](https://github.com/jgong5/ATOM/issues/5530#issuecomment-7998662794)); the walk by levels and the margins by client 2026-12-26 ([#5977](https://github.com/jgong5/ATOM/issues/5977), Rulings on [#5916](https://github.com/jgong5/ATOM/issues/5916#issuecomment-8082970434) and [#5917](https://github.com/jgong5/ATOM/issues/5917#issuecomment-8082970777)); the case's step-linear search recommending, its open pairs calibrated highest bound first within 60 GPU-hours, and real runs verifying the recommendation against R*, in place of real runs pruning the ranking and the loop's re-check, 2026-12-27 ([Ruling of 12-27](https://github.com/jgong5/ATOM/issues/5247#issuecomment-8110925298)) |
| D140.2 | A Mooncake Store entry per prefill world: a budget space's `mooncake_store` by prefill world and by prefill layout name, each pair taking its layout's entry where named, else its world's, an entry's `world` its key's; worlds 1 and 2 recorded at P DEP2 and P TP2, and the chunk forms of P TP1.PP2, TP2.PP2 and TP4 each at its own layout. Amends D110 for budget spaces. | 2026-12-21 ([#5248](https://github.com/jgong5/ATOM/issues/5248), [#5244](https://github.com/jgong5/ATOM/issues/5244)); the layout key 2026-12-25 ([Ruling (a) on #5745](https://github.com/jgong5/ATOM/issues/5745#issuecomment-8056237041)) |

---

## Open items

T108 to T114, and D122's T138 and T139, registered in [`12_open_items.md`](12_open_items.md)
under *Topic 19*. The second Ruling on #4483 settles T121, a designed calibration of a
1P1D side, by IRSW4's (D123), and the first settles T120 for a P/D side.
