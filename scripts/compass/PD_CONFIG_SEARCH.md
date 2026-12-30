<!-- SPDX-License-Identifier: MIT -->
# Compass P/D ratio and parallel configuration search

This guide takes a P/D-disaggregated recipe to the configurations Compass
simulates for it, each with its SLO mark, for you to choose among: how many
prefill and decode instances to run (the P/D ratio, xPyD) and each instance's
parallel shape. Compass recommends none. It orders the steps of
[ADVICE.md](ADVICE.md), the reference of `compass advice`, for a P/D search, and
walks one complete case,
[DeepSeek-V4.1-Flash at the latest stack](#the-complete-case-deepseek-v41-flash-at-the-latest-stack).
A person and an agent follow the same steps; an agent also loads the
[compass skill](../../.claude/skills/compass/SKILL.md) first, then
[compass-advice](../../.claude/skills/compass-advice/SKILL.md), and keeps
ADVICE.md's [With an agent](ADVICE.md#with-an-agent) rules.
[中文版](PD_CONFIG_SEARCH_zh.md).

## What a search rests on

- **Only the forward pass is predicted.** ATOM's scheduler, prefix cache, API
  server and router run as real code on a simulated clock, and each step costs
  what a step linear law predicts, fitted on records a real server wrote on GPUs
  ([the design](../../atom/compass/design/README.md)). A search runs on CPUs;
  only a calibration takes GPUs. A search with no calibration may price every step
  by the step roofline alone, from each side's memory readings:
  [ROOFLINE.md](ROOFLINE.md) walks one on DeepSeek-V4.1-Flash's P DEP4 and D DEP8,
  with what it leaves uncharged.
- **A law is keyed per instance configuration**: the model, the platform, ATOM's
  source and the instance's engine config (`compass/engines/atom/run/step_grid.py::keyed`:
  TP and DP widths, expert parallel, MoE backend, capture sizes, speculative
  method, the performance variables). No key holds an instance count or a
  concurrency, so every xPyD over one prefill and one decode configuration takes
  that side pair's laws: instance counts cost CPU alone, and each instance shape
  is calibrated once.
- **One search covers both.** The instance counts are the values of one
  dimension and a side's parallel shapes the values of another
  ([step 1](#1-fill-the-space-file)); the candidates are their product, less what
  `exclude` removes.
- **A shape the model refuses is a result.** DeepSeek-V4.1 refuses pipeline and
  context parallel, among others
  (`atom/models/deepseek_v41/config.py::validate_runtime_config`): the check
  prints such a candidate `refused` with ATOM's words, and it stays out.

## 0. Before the first search

Set up as ADVICE.md's [Before the first search](ADVICE.md#before-the-first-search)
does: a container with no GPU device, a clone at the integration head, and the
variables. Above one instance a side the router runs from the clone: build it and
export `ATOMESH`, as ADVICE.md's
[xPyD section](ADVICE.md#xpyd-x-prefill-and-y-decode-instances) shows. When the user
deploys an ATOM tree whose digest is not the head's, read
[Simulating your own ATOM tree](#simulating-your-own-atom-tree) first.

## 1. Fill the space file

ADVICE.md's [step 1](ADVICE.md#1-fill-the-space-file) gives the fields and the
rules that copy a recipe's server command into blocks, and its xPyD section the
P/D ones. For a P/D recipe:

- **Each side's command** goes into `common`: what both sides' commands share
  into its `args` and `env`, what one side alone takes into its `prefill` or
  `decode` block.
- **The instance counts** are one dimension, each value
  `{"deployment": "<x>p<y>d"}`, the shapes the user asks for. The search covers
  those listed and no range.
- **The parallel shapes**, when the user compares them, are a second dimension:
  each value a side's block with the arguments and variables that set the shape
  apart, which then leave `common`. Each value is a side configuration of its
  own, so a calibration of its own:

  ```json
  "dimensions": {
    "p": {
      "dep2": {"prefill": {"args": {"--tensor-parallel-size": 2}}},
      "dep4": {"prefill": {"args": {"--tensor-parallel-size": 4}}}
    },
    "shape": {"1p1d": {"deployment": "1p1d"}, "2p1d": {"deployment": "2p1d"}}
  }
  ```

  gives `dep2-1p1d`, `dep2-2p1d`, `dep4-1p1d` and `dep4-2p1d`. What the recipe
  tunes for each shape, such as its EPLB redundancy or an aiter tuning variable
  (`AITER_MEGA_EP2_LARGE_TUNE` at P DEP2), goes into the same value. A block
  holds no aiter build: a space file reads one platform, at its `machine.stack`
  (`compass/tools/advice/space.py::_check`), and the check finds a side's laws at
  another aiter build, apart from that stack by it alone, as a run reads them
  ([#4516](https://github.com/jgong5/ATOM/issues/4516)). So a shape the recipe
  runs on another aiter build, as it runs P DEP4, stays in the same space file.
- **One candidate per concurrency** where the recipe sets a value apart at each
  concurrency: every candidate of a space runs at each concurrency its `workload`
  lists, and above one instance a side no `per_concurrency` factor states it, so
  write a space file per concurrency.
- **The KV link and the Store.** `machine.network` names the link the KV moves
  over between nodes, and `mooncake_store` the Store's entry, each fitted to a
  1P1D record of the pair ([step 3](#3-calibrate-each-side-pair-by-irsw4)).
- **What an instance takes from its node** departs, with its reason, as ADVICE.md's
  [What a space file leaves out](ADVICE.md#what-a-space-file-leaves-out) says; on
  a multi-node recipe also its addresses, ports, card selection and NIC and
  Mooncake transport variables, as the
  [template](spaces/deepseek-v4.1-flash-pd-latest-mi355x-pit2.json) lists them.
- **What the user decides** is asked, never picked: a value no recipe gives.
- **What the head does not take** is no departure to offer: a setting it refuses,
  such as DeepSeek-V4.1's decode TBO (`--enable-tbo all`,
  [FAQ](#faq-refusals-and-hangs)), or one it does not model, which the check
  passes without a word, such as a decode side's `--api-server-count` above 1
  ([Limits](#limits)). Where the user's deployment runs it, align the tree or
  support it first, as the compass skill's
  [table](../../.claude/skills/compass/SKILL.md#a-refusal-and-what-compass-does-not-support-yet)
  says for its kind. Only the user departs from it, in their own words, each
  decode instance then running one API server.

## 2. Check

```bash
compass advice SPACE OUT
```

With nothing calibrated no point is simulated: each candidate keeps a state of
ADVICE.md's [table](ADVICE.md#each-candidates-state), and each point's row in
the results holds its state, no metrics and no SLO mark. Every shape over one
side pair takes the same verdicts.
Where a P/D candidate's side lacks a law, its `made by:` line is its side
pair's calibration by IRSW4: designed real 1P1D records of the pair, fitted by
IRSW4's tools
([LLM-Booster#799](https://github.com/wuhuikx/LLM-Booster/issues/799),
[D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)).
It prints:

- with both sides on one node's cards and the space naming its
  `calibration_config`, one [`pair/calibrate.sh`](pair/README.md) command
  (ADVICE.md, step 3), which records the pair and fits both sides;
- with the pair wider than one node, `no calibrate.sh command:` and the cards it
  takes beside a node's.

A pair wider than one node, as this page's, is calibrated by hand in step 3. Report each state as printed; a refusal
goes to the [FAQ](#faq-refusals-and-hangs) and to the user.

## 3. Calibrate each side pair by IRSW4

The [Ruling on #4483](https://github.com/jgong5/ATOM/issues/4483#issuecomment-7460119129)
calibrates a P/D side pair by PerryZhang01's IRSW4
([#4479](https://github.com/jgong5/ATOM/issues/4479)): designed real 1P1D records
of the pair, fitted by [pair/](pair/README.md). For a pair on one node's cards,
`compass advice` prints one command that takes them all (step 2); for a wider
pair, as this page's, it prints why none serves, and the runs below are made by
hand. Each takes the
target's GPUs under the team's allocation (on pit2, a `gpool` lease, released
when the run ends). Show the user each run with its cards and the time it took
in the complete case, and start one only on the user's yes.

| Run | Cards | In the complete case |
|---|---|---|
| The target stack's platform readings, as QUICKSTART's [Environment](QUICKSTART.md#environment) says | two idle cards | 2 cards, about 20 min a stack |
| Cell B records: the designed segments on one deployment of the pair | P's on one node, D's on another | 10 cards; two records, 1.0 h and 1.5 h |
| Load records: the pair at a load, 900 s | as above | 10 cards; two, 1.6 h and 1.7 h |
| The decode side's step law: no run, fitted from the records above (item 4) | none | a run of its own: one D server designed by wuhuikx/LLM-Booster#739, 8 cards, 1 h |
| Per concurrency: the pair at it, 900 s | as above | 10 cards, 1.5 to 2.5 h each |
| Each side's memory readings | the side's | the check prints the command once the laws exist |

1. **Cell B records.** The segments come from IRSW4's generator
   (LLM-Booster#799's package, `tools/recording/design/design_b.py`), sized to the
   pair's deployment. One real deployment of the pair serves them one after
   another, each segment's client in its own directory beside the record, holding
   a copy of its `server.json`, and the Store emptied before each segment the
   design starts empty:

   ```bash
   ATOMESH=$ATOMESH $T/scripts/compass/deploy.sh REC/real record --store $STORE \
     --prefill --gpu <P cards> --host <P node> --env <each P variable> -- <P args> \
     --decode --on "<ssh to D's node> docker exec <container>" --gpu <D cards> --host <D node> -- <D args> \
     --router -- <the recipe's router args>
   HARNESS_PYTHON=$REAL_PY MODEL=$MODEL TRACES=<segment>.jsonl $T/scripts/compass/client.sh \
     REC/<segment> --traces 0-<its last> --concurrency <its plan's> --duration 3600
   ```

   The decode side runs one API server: `compass record` refuses more
   ([#4411](https://github.com/jgong5/ATOM/pull/4411)).
2. **Load records**: the same deployment, one agentx client at the load on the
   recipe's traces, `client.sh REC/real --agentx --concurrency C --duration 900
   --stop`.
3. **The prefill side's laws**, on CPUs: `compass fit host` and `compass fit
   steps` on the Cell B and load records with the flags of
   [pair/](pair/README.md)'s `dsv41.json` prefill fits, as `fit.sh` builds them,
   `router_s` and `kv_write_req_s` as stated hops, then its admit,
   start and wake parameters. Behind an encoding ingress, as the recipe's
   tokenizing one in front of the router, the host law is fitted per concurrency
   instead (item 5).
4. **The decode side's step law**, on CPUs: `compass fit steps` on the Cell B
   and load records' `decode/`, as IRSW4's
   [recipe](https://github.com/wuhuikx/LLM-Booster/issues/799#issuecomment-7452110254)
   fitted DeepSeek-V4.1's (`sD_A`, under `COMPASS_FIT_MOE_FOLDS=covered
   COMPASS_PREFILL_LABEL=record COMPASS_FIT_GRADED_ONLY=1`, about 54 min). The
   complete case took it instead from a designed one-server calibration,
   [calib/README.md](calib/README.md)'s steps 1 to 8 under the decode side's
   arguments.
5. **Per concurrency**, from that concurrency's record:
   - behind an encoding ingress, as the recipe's, the ingress term and the
     prefill side's host law: `compass fit ingress` on the stamps the record's
     ingress wrote, then item 3's `compass fit host` with `--ingress` naming that
     term's file. DSV41_MI355.md's
     [encoding ingress](DSV41_MI355.md#the-encoding-ingress-in-front-of-the-router-the-c1228-recipe-3720)
     gives the stamps, the flags and what the fit needs:

     ```bash
     compass fit ingress REC/ingress.stamps --skip N --processes P --workers W \
       --metrics REC/atomesh_end.prom --out FIT/ingress.json
     compass fit host <item 3's records and flags> --ingress FIT/ingress.json --out FIT/prefill-host
     ```
   - the decode side's host laws (`compass fit host`); the printed command fits
     them once, from its records, as [`fit.sh`](pair/README.md#both-sides-laws-from-a-config-fitsh)
     does ([#4685](https://github.com/jgong5/ATOM/issues/4685));
   - the KV link and the Store's entry, which the complete case fitted with tools
     of its own, not in the tree (`/share_nfs/xingjche/c512opt/fitL.sh`);
     `scripts/compass/rdma_link.py` fits a link from a benchmark of the two nodes.

A law is keyed by the ATOM source its records ran, so record and fit at the head.
Which IRSW4 switches a searched point runs under is
[#4693](https://github.com/jgong5/ATOM/issues/4693)'s to state; the
complete case ran each point under the switches its fits wrote.

## 4. Search

Run `compass advice SPACE OUT` again, now or in a later session: each searchable
point is simulated ([ADVICE.md, step 2](ADVICE.md#2-run-the-search)).
Under step linear laws the basis candidate goes first, in a space and an OUT of
its own, and is held to its real run (step 5) before any other point is simulated.
How many points run at once: **The ranks** in ADVICE.md's
[xPyD section](ADVICE.md#xpyd-x-prefill-and-y-decode-instances).

## 5. Before trusting the ranking

- **Each side's extrapolated share.** A row's `extrapolated share of steps`
  counts every rank's steps a law priced past its support;
  `PYTHONPATH=$T python3 -m compass.tools.report.extrapolation OUT/runs/<point>`
  splits it by instance and gives each group step's critical rank. A row's
  `share per instance, beside its covered load` and its `verdict on a side
  pair's laws, figures past 5%` read as **The results** in ADVICE.md's
  [xPyD section](ADVICE.md#xpyd-x-prefill-and-y-decode-instances) says; a side
  whose laws no side pair entry names, as one calibrated by hand, reads
  `covered unknown` and `-`.
- **The basis candidate against its real run.** The recipe's own shape at its
  concurrency has a real run. Against one that `deploy.sh record` made,
  `scripts/compass/one_real.py` prints the point's errors. One the recipe's own
  launcher made holds no engine records: compare its aiperf export with the
  point's by window, as the complete case's `bin/errtab.py` does. A real run that met a fault, such as Store
  read failures ([#4505](https://github.com/jgong5/ATOM/issues/4505)), is graded
  over the windows before it.

## 6. Report

The result table as `compass advice` prints it, each point with its SLO mark
and none picked ([ADVICE.md, step 4](ADVICE.md#4-read-the-results)), each
side's extrapolated share, the basis candidate's errors by window, and each departure and limit the
search met.

## The complete case: DeepSeek-V4.1-Flash at the latest stack

[spaces/deepseek-v4.1-flash-pd-latest-mi355x-pit2.json](spaces/deepseek-v4.1-flash-pd-latest-mi355x-pit2.json)
searches the side pair of the latest stack in ROCm/ATOM's
[`recipes/DeepSeek-V4.1-Flash-PD.md`](https://github.com/ROCm/ATOM/blob/0d1da623a472abc3204f8aa98945573be0ebb5da/recipes/DeepSeek-V4.1-Flash-PD.md#latest-stack-setup-c512-c2048),
P DEP2 and D DEP8, as shapes 1P1D to 6P2D at 512, 768 and 1280 clients. The team
ran that search by hand on an experiment tree, the recipe's ATOM tree with this
branch merged; its files are on the team NFS under `/share_nfs/xingjche/c512opt/`,
named below from there. Its scripts show the parameters, and are not commands to
run; its laws are keyed by that tree's ATOM source, which the head's is not.

**The space file.** By step 1 from the recipe's `start_p` at DEP2 and its D
command. D's command gives `--max-num-batched-tokens` twice; ATOM's parser keeps
the second, 1024. `ATOM_KV_OFFLOAD_EXTRA_CONFIG` is prefill instance 0's, at the
addresses of the case's c512 1P1D record: no block sets one instance apart. The
Store's entry and the link are that record's (`fitsL/recP2D8b_c512/`) at every
concurrency, the entry at 256 GiB, the recipe's Store at c512. The case gave each
concurrency its own record's entry, link and host laws, and set each entry's
capacity to the recipe's Store at that concurrency (`irsw4/simIR.sh`, from
`gridq8.sh`'s `STORE_GIB`): 2 TiB at c768 and c1280, whose records ran 384 GiB
and 640 GiB. A store holds one host law at a side's key, so a search that
follows the case at c768 and c1280 takes a space file per concurrency, each with
its own store and its record's entry with `capacity_bytes` at 2 TiB and, as
`simIR.sh` writes it, no `capacity_by_client_run` or `clear_between_client_runs`:
a run refuses an entry whose `capacity_by_client_run` starts at another size
(`compass/engines/atom/kv/mooncake_store_server.py::check_entry`).

**The check**, at the integration head `bb9941e4f` (2026-12-20), in a CPU
container, on an empty store (`<store>`). Each candidate prints its departures,
then:

```
  looked up in <store>
  law prefill: calibrate, requirement 1: no step linear law at its key, ... platform {'device': 'MI355X gfx950', 'software_stack': 'rocm 7.2.4 / aiter 41d4d8d7e / rccl 2.27.7', ...} at any aiter build, in <store>, ...
  law decode: calibrate, requirement 1: no step linear law at its key, ...
  readings prefill: measure, requirement 1: resolution names its answer: no entry for memory_readings(...)...
  readings decode: measure, requirement 1: resolution names its answer: no entry for memory_readings(...)...
  state: missing a law
    made by: no calibrate.sh command: it records both sides on one node, and they take 10 cards, where a node holds 8; a deployment across two nodes is not one command
```

It ends `0 points searchable`. D's `--api-server-count 4` passes without a word,
though the branch does not model it: a deployment that runs it waits for that
support (step 1).

The platform read is the committed copy's, whose aiter is not the latest stack's,
so the target's platform readings go into the store before the first calibration.
The recipe's P and D run two aiter builds: with `--stack` naming the platform, a
run reads each side's laws at its own build
([#4507](https://github.com/jgong5/ATOM/issues/4507)), which the case's tree did
before the head.

**The calibration**, by step 3 on two nodes but for the decode side's step law (item 3):

1. **Cell B records**, P on two cards of one node and D on all eight of another
   (`gpool acquire -g 2,8`), D with one API server, a 32 GiB Store.
   `perry/ours/goCB.sh` takes the lease and starts the sides and the Store;
   `perry/ours/recCB.sh` runs the record and the segments. `runsL/cbcal1` holds
   the designed segments `sd`, `sp`, `b40`, `b48`, `ldp`, `ldl`, `ldl2` and `pb64`
   (`perry/ours/design_b8.py`) and `pbadd` (`design_pbadd8.py`); `runsL/cbcal1c`
   the agentx segments at c64, c32, c16 and c8, 600 s each, recorded again after
   cbcal1's Store failed to clear before them.
2. **The prefill side's laws**: `perry/ours/fitCB.sh` runs the fits on the Cell B
   records and two load records, `runsL/recP2D8b_c256` and `recP2D8b_c427`:
   `compass fit host` once a concurrency, `--ingress
   fitsL/recP2D8b_c<C>/ingress.json` naming the term for the recipe's
   tokenizing ingress in front of the router, which `fitL.sh` fitted by
   `compass fit ingress` on that record's stamps (`recL.sh` wrote them from the
   ingress's timing lines with `bin/ingress_stamps.py`); `compass fit steps` with
   `COMPASS_FIT_COPY_CONTENTION=load` and without `--keep-peer-tail` (with it,
   `perry/ours/fitout/cbfit2/` fitted `prefill.peer_small` to 2.37 s on these
   records); then the admit parameters.
   Into `perry/ours/fitout/cbfit3/`: step law `0dbfda21825c`, host laws
   `1c27c06439b7`, `6aed8a79fbd7` and `e7b022bef62f` for c512, c768 and c1280, and
   `switches.env`.
3. **The decode side's step law**, `99ebcdbb7777`: a designed one-server
   calibration of one D DEP8 server, where step 3 fits it from the pair's
   records (`calD/calD_go.sh`; record and fit in `calD/calD_f1_080215/`). Each
   concurrency's decode host law, link and Store entry are its 1P1D record's
   (`fitsL/recP2D8b_c<C>/`).
4. **A check against real runs** before the search, each request paired with its
   real one (`perry/ours/val/`): mean TTFT −9.2% on the c427 record and −4.0% on
   the c512 one.

**The results.** `gridq8.sh` ran each point as a 3600 s `deploy.sh run` through
`irsw4/simIR.sh`, under `switches.env`, D at the recipe's four API servers on a
tree that models them (`analysis/perryA_grid_metrics.jsonl`):

| Clients | Shape | GPUs | Throughput per GPU (tok/s) | ITL p50 (ms) | TTFT p50 / p90 (ms) |
|---:|---|---:|---:|---:|---|
| 512 | 1P1D | 10 | 301,548 | 4.43 | 2,414 / 9,471 |
| 512 | 2P1D, the recipe's | 12 | 279,598 | 4.48 | 411 / 894 |
| 512 | 3P1D | 14 | 240,984 | 4.49 | 308 / 618 |
| 512 | 3P2D | 22 | 158,011 | 3.83 | 296 / 619 |
| 512 | 4P2D | 24 | 145,079 | 3.83 | 253 / 511 |
| 512 | 5P2D | 26 | 134,103 | 3.83 | 235 / 464 |
| 768 | 1P1D | 10 | 323,194 | 4.50 | 16,512 / 22,449 |
| 768 | 2P1D, the recipe's | 12 | 407,796 | 5.19 | 639 / 1,447 |
| 768 | 3P1D | 14 | 353,232 | 5.20 | 399 / 767 |
| 768 | 3P2D | 22 | 234,564 | 4.18 | 384 / 761 |
| 768 | 4P2D | 24 | 215,320 | 4.18 | 307 / 608 |
| 768 | 5P2D | 26 | 198,950 | 4.18 | 268 / 527 |
| 1280 | 2P1D | 12 | 551,010 | 6.29 | 5,015 / 12,529 |
| 1280 | 3P1D, the recipe's | 14 | 536,606 | 7.01 | 773 / 1,621 |
| 1280 | 4P1D | 16 | 474,925 | 7.03 | 520 / 953 |
| 1280 | 4P2D | 24 | 346,653 | 4.70 | 507 / 1,012 |
| 1280 | 5P2D | 26 | 320,687 | 4.70 | 400 / 781 |
| 1280 | 6P2D | 28 | 298,624 | 4.71 | 344 / 674 |

Throughput per GPU is highest at 1P1D at 512 clients, 2P1D (the recipe's own)
at 768 and 2P1D at 1280, whose TTFT p90 is 9.5 s, 1.4 s and 12.5 s: a TTFT p90
bound of 5 s marks the first and the last missed, and the shapes meeting it
there have more prefill instances.

Against the recipe's real runs (`analysis/errA*.txt`, simulated over real, less
one): c512 2P1D over the whole run, throughput per GPU −1.1%, ITL p50 +5.5%, TTFT
p50 +9.8%; c1280 3P1D over 0 to 900 s and 900 to 1800 s, −0.4% and −0.2%, +0.5%
both, +8.9% and +7.7%. The real c768 run, and c1280's from about 2,000 s, met
Store read failures ([#4505](https://github.com/jgong5/ATOM/issues/4505)), which
raise their TTFT and which no simulation models.

## Simulating your own ATOM tree

The steps above simulate the ATOM the integration head carries. A law's key holds
the ATOM digest of the tree its records ran (`compass/engines/atom/run/__init__.py::atom_digest`),
so no law serves another ATOM than its records'. The complete case simulated the
recipe's own tree this way. Its record is `ALIGNMENT.md` in the case's directory,
`/share_nfs/xingjche/c512opt/`, from which its files below are named.

**When it applies**: the user's tree prints another digest than the head's.
`scripts/compass/pair/digest.py` computes one without importing ATOM. It
reads a commit's `atom/`, and the LP runtime's and the clock shims' `compass/core/{runtime,time_shim,zmq_shim}.py`
where the commit holds them, as `git archive` ships them into an empty directory `$D`, as
the check reads the head (`compass/engines/atom/run/__init__.py::committed_atom_digest`),
and the `run/__init__.py` whose `COMPASS_ONLY` it leaves out: the tree's own, or the
head's for a tree without Compass:

```bash
mkdir -p $D && git -C $T archive <commit> atom \
  $(git -C $T ls-tree --name-only <commit> -- compass/core/runtime.py compass/core/time_shim.py compass/core/zmq_shim.py) | tar -x -C $D
python3 $T/scripts/compass/pair/digest.py $D/atom $T/compass/engines/atom/run/__init__.py
```

The case's, in a CPU container:

| Tree | Commit | Digest |
|---|---|---|
| the integration head | `8aa293b5d` | `691724f6a2d2…` |
| the recipe's measured tree | `a118d04b8` | `7c7eaa116f95…`, at the head's `COMPASS_ONLY` |
| the recorded and simulated tree | `3ba91c202` | `8b5d3fa5abfa…`, its laws' `source_root` |

**The aligned tree** is the user's tree with the integration branch merged in:
Compass and its hooks on the user's ATOM, and nothing else of the branch.
`git merge-tree` (git 2.38 or later) shows it before it is made, writing no branch:

```bash
git merge-tree --write-tree --name-only --no-messages <commit> origin/feature/atomcompass_new
git diff --name-only <commit> <the tree it prints first> -- . ':!*compass*'
git log --no-merges --format='%h %s' <commit>..origin/feature/atomcompass_new -- <file>
```

The first prints the merged tree, then each conflicting file; the second, each file
outside Compass's paths the merge changes; the third, the branch's commits the user's
tree lacks that changed one. A commit is Compass's when its subject's type or scope
names compass (`compass…:`, `<x>(compass…)`, such as `tests(compass)` or the
router's `atomesh(compass)`) and it merges no ROCm/ATOM, whose code it carries. Then
`git switch -c align-<name> <commit>` and `git merge origin/feature/atomcompass_new`,
where:

- **A conflict** keeps the user's behaviour and Compass's hook, both sides where
  they add apart. The case's: `protocol.py` takes Compass's time shim, the
  Mooncake connector keeps both sides' constants, the MoE and kernel files the user's.
- **A file outside Compass's paths**, by the branch's commits that changed it:
  Compass's alone, kept; others alone, the user's (`git checkout <commit> --
  <file>`, deleted where the user has none); both, Compass's parts kept and the
  rest the user's. Under the last two, a part Compass needs stays. ALIGNMENT.md
  section 2 lists the case's: CAP-2 ([#150](https://github.com/jgong5/ATOM/pull/150)),
  the router's fan-out timeout ([#478](https://github.com/jgong5/ATOM/pull/478)),
  `--spec-decode-acceptance-rates` ([#1523](https://github.com/jgong5/ATOM/pull/1523)),
  the atomesh build stamp ([#1153](https://github.com/jgong5/ATOM/pull/1153)), the
  offload's `lookup_would_defer` clock ([#3759](https://github.com/jgong5/ATOM/issues/3759)),
  the connector factory's lazy import, the V4.1 connector refusal's words, the
  router's load-guard type, the agent-team docs and tests. A file the third command
  lists nothing for changed in a merge's resolution: the case's
  `kv_store/scheduler.py` held Compass's clock reads alone, kept.
- **Then it must start.** Run a CPU smoke of the user's shape and the CPU gate on
  it. Two kinds of test fail by design: a test of a branch feature that went back to
  the user's, not a part Compass needs, and a test of a committed law at the head's
  digest. A test of a part Compass needs that fails shows the alignment dropped it:
  restore that part. Where the user's ATOM moved under Compass, fix Compass in
  its own paths outside the real-run code of the LP runtime and the clock shims, which keeps the digest: the case's `e24b6af82`, `33e0d1fdb` and
  `7c940caa2`, which the head lacks, so a tree with the same features needs their like.
  A wait the user's engine takes on the wall clock, which the gate's clock lint
  (`tests/compass/test_clock_source_lint.py`) names, costs no simulated time: moving
  it onto `compass.core.runtime` moves the digest, so record and simulate at that commit
  (`3ba91c202`).

ALIGNMENT.md sections 2, 4 and 5 hold each of the case's calls. The alignment takes
no GPU; the case's commits span 3.5 hours, `a118d04b8` to `d235a70fb`.

**Calibrating and searching on it.** `compass advice` runs at the head alone: a
space file's `commit` must be one of the branch's, and a tree at another digest
refuses every candidate, `... has ATOM digest <its>, and the head, ..., has
<the head's>: only the head is supported` (`compass/engines/atom/drive/reuse.py::refuse_another_tree`).
So each step runs by its own command, from a `snapshot.sh` tree of the aligned commit:

1. **The calibration** of [step 3](#3-calibrate-each-side-pair-by-irsw4),
   with the cards and times of its table. Each instance's `run.json` states its
   tree's digest (`host_key.atom`), a fit keys its laws by it
   (`compass/pricing/step/fit/samples.py`), and a run looks them up at its own
   (`compass/engines/atom/drive/runfile.py::law_readings`).
2. **A store of its own**, every `--store`, the target's platform readings included:
   the case's `perry/ours/fitout/cbfit3/store`. A variable the user's tree adds and
   `compass/engines/atom/run/step_grid.py::keyed_env` does not key, such as the case's
   `ATOM_MEGA_MOE_QUANT`, moves no key: hold it at one value across a store's records.
3. **Each side's memory readings**, `compass measure memory` on its cards, as the
   case's `recL.sh` ran them: no check prints it here.
4. **Each point**: `compass run --check` on each side, then `deploy.sh run` and
   `client.sh`, as USER_QUICKSTART's [Predict](USER_QUICKSTART.md#predict) runs
   them, each instance a `--prefill` or `--decode`, the laws named by their store
   tokens (`irsw4/simIR.sh`). No result table: the case tabulated its grid's metrics.

**Keeping it current.** A merge that changes only what `COMPASS_ONLY` leaves out, or
neither Python under `atom/` nor the real-run code of the LP runtime and the clock shims in
`compass/core/{runtime,time_shim,zmq_shim}.py`, keeps the digest, so every law at it still serves: run
`digest.py` before and after. The case's `a925f8687` merged `647be38f0`, Compass's
paths only, at `65213876eabd…` both sides; `209a8fcc1` (the decode law's,
`calD/calD_go.sh`) and `4eb110eb5` (the grid's, `gridq8.sh`), Compass's work on
`3ba91c202`, print its `8b5d3fa5abfa…`. A merge bringing other ATOM files takes the
classification above; if the digest still moves, a new calibration.

**Limits the case met.**

- No `compass advice`: no candidate states, SLO marks or dashboard.
- Compass's op-level capture did not follow the user's model code: `compass measure
  ops` and the step roofline do not serve; laws fitted from records do (ALIGNMENT.md
  section 4).
- The router is the aligned tree's `atom/mesh`, built from it, not the user's
  binary (ALIGNMENT.md section 1).

## FAQ: refusals and hangs

| Symptom | Cause | What to do |
|---|---|---|
| `refused: ATOM's config: ValueError: DeepSeek-V4.1 runtime does not support decode TBO` | the model refuses the setting (`atom/models/deepseek_v41/config.py::validate_runtime_config`) | where the user's ATOM runs it, simulate that tree ([Simulating your own ATOM tree](#simulating-your-own-atom-tree)); where it refuses it too, its server never starts: ask which command they really serve |
| `refused: ... does not support pipeline parallel` or `context parallel` | the model refuses the shape | a result: the shape stays out |
| `--api-server-count 4 is among ATOM's arguments; its front-end workers record no response ids, ...` | `compass record` refuses more than one API server ([#4411](https://github.com/jgong5/ATOM/pull/4411)) | record the decode side with one; the branch models no several API servers, which the complete case's tree did, so a deployment that runs several waits for that support ([step 1](#1-fill-the-space-file)), and is calibrated after it |
| `made by: no calibrate.sh command: ... take 10 cards, where a node holds 8` | a printed calibration records the pair on one node | [step 3](#3-calibrate-each-side-pair-by-irsw4), by hand on two nodes |
| a simulated point at 768 clients or more makes no progress; aiperf ends its warmup on connection resets, and the router logs `router LP: released ... has not reached the router` | the router's HTTP listener takes std's backlog of 128 (`atom/mesh/src/server.rs`), which the first sends overrun | the branch has no fix; the complete case's tree asked for 65535 |
| a run refuses `... state 2 stacks, and one run reads one platform` | the sides' laws ran two aiter builds and no `--stack` names the platform (`compass/engines/atom/drive/runfile.py::spec`) | name `--stack`: each side then reads its laws at its own build ([#4507](https://github.com/jgong5/ATOM/issues/4507)) |
| the real run's prefill logs `error: -800` on Store reads | Mooncake Store read failures ([#4505](https://github.com/jgong5/ATOM/issues/4505)) | grade the windows before them ([step 5](#5-before-trusting-the-ranking)) |

ADVICE.md's [Traps](ADVICE.md#traps) list the refusals every search meets.

## Limits

- One API server a side: nothing under `compass/` models a side's several,
  `compass record` refuses an `--api-server-count` above 1
  ([#4411](https://github.com/jgong5/ATOM/pull/4411)), and the check passes one
  without a word. The complete case's tree modeled the recipe's four.
- A printed calibration takes one node; a wider pair prints why none serves
  ([D123](../../atom/compass/design/19_adoption.md#d123-xpyd-deployments-x-prefill-and-y-decode-instances-each-side-priced-by-its-own-designed-calibration)).
- No point under early handoff, which ATOM runs unless `ATOM_PD_EARLY_HANDOFF`
  is 0, the prefill's `enable_chunked_transfer` is on, or the decode TP is no
  multiple of the prefill TP: a deployment that runs it waits for that support
  ([#4426](https://github.com/jgong5/ATOM/issues/4426),
  [#4430](https://github.com/jgong5/ATOM/issues/4430)). By hand, `deploy.sh run`
  simulates it where a router LP runs, under `--dp-aware` or with several
  instances a side; its cached-token counts are then wrong, a 1P1D without
  `--dp-aware` hangs, and a prefill with pipeline stages is refused.
- No setting for one instance apart from its side, no Store capacity that scales
  with the concurrency, and no wall-time estimate before a point runs (ADVICE.md's
  [xPyD section](ADVICE.md#xpyd-x-prefill-and-y-decode-instances)).
- The refusals and hangs of the [FAQ](#faq-refusals-and-hangs), each with its
  issue where one exists.
