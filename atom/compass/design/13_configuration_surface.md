# ATOM Compass — Design Topic 13: The Configuration Surface

**Status:** reviewed and approved, 2026-09-20. Drafted by an AI assistant during a design
interview and reviewed by jgong5 across two review rounds on PR #3. No code has been
written against it yet; implementation follows the execution plan in `16`.

**Revised 2026-10-13 by the owner's rulings on
[#851](https://github.com/jgong5/ATOM/issues/851#issuecomment-6140384791):** D80's
`compass` commands are the toolchain's, each with its inputs and outputs, and the commands
this topic first listed are deprecated; a simulated serve is configured by `compass run`'s
flags, and the run file is the tool's internal transport (D79, settling T96).

**Revised 2026-10-14 by the owner's
[ruling on #937](https://github.com/jgong5/ATOM/pull/937#issuecomment-6161726104), which
[#851](https://github.com/jgong5/ATOM/issues/851)'s decisions carry:** users reach Compass
only through the `compass` commands, and the environment level goes (D79); one `record` or
`run` serves one instance to any number of client runs, and no command starts the client;
`compass measure memory` takes the memory readings a run reads (D78, D80).

**Revised 2026-10-14 by the naming record in
[#952](https://github.com/jgong5/ATOM/issues/952):** the backend flags follow the run-file
keys, `--step-stub`, `--step-linear` and `--step-grid`, and precedence has levels (D79,
D80).

**Revised 2026-10-18 by the owner's ruling on
[#1489](https://github.com/jgong5/ATOM/issues/1489):** `trace ops` captures one
`op_graph` per shape: each decode width and prefill (T, B) it is given, and each step of a
record directory from `record` or `trace steps --out` (#1539); `measure ops` plans its
points from the steps of such directories (#1527),
measures every rank of the layout and writes an `op_measurement` per point; `fit ops`
publishes a `price_list` only (D80).

**Revised 2026-10-19 by the owner's rulings on
[#1031](https://github.com/jgong5/ATOM/issues/1031):** several instances are started by
`scripts/compass/deploy.sh`, outside the CLI, which owns a simulated deployment's Clock
Authority; `run --join` joins it, `record --host` binds a routable host, and a client
finds a deployment through its `server.json` as it finds one server (D80).

**Revised 2026-10-28 by the owner's
[ruling on #2312](https://github.com/jgong5/ATOM/issues/2312#issuecomment-6462166589):**
`run --check` lists every input a run lacks before any server starts (D80).

**Revised 2026-11-03 by [#2716](https://github.com/jgong5/ATOM/issues/2716):** the platform
flags `--device`, `--ptl`, `--stack` and `--network` replace `--machine`, on the commands
that price; `measure device` and `fit device` fill a platform's readings, and a command
whose inputs carry their platform names none; only a run across nodes names a network,
and the router's hop is a host transport cost, a host-law hop (D78, D80, `05` D24, D25).

**Revised 2026-11-03 by
[#2309's Ruling (e)](https://github.com/jgong5/ATOM/issues/2309#issuecomment-6498578963),
as amended that day:** the tokenizer rates and the HTTP intake are `host_laws` terms that
`fit host` fits from what `record` stamps, and `--host-laws` supplies them (D78, D80).

**Revised 2026-11-10 by [#2899](https://github.com/jgong5/ATOM/issues/2899):** `run` reads
the memory readings a law file carries, assumed, when its store holds none; a shipped law
loads only at the tree its host key names, and predicts the host it timed from any CPU
(D80, `07` D41, `09` D54).

**Revised 2026-11-13 by [#3355](https://github.com/jgong5/ATOM/issues/3355):** `advice`
searches a user's space, starting clients and taking a workload; `run --check` resolves a
prefill or decode side and names a step linear law's scheduled decode rungs with no
vector; and every run writes a per-request split and `report.html` when it ends (D80, `19`
D109, D112, D114, D115).

**Revised 2026-11-16 by [#3584](https://github.com/jgong5/ATOM/issues/3584):** a simulated
run also leaves its engine and frontend LPs' series and, beside `report.html`, CI's
Prometheus report, `prometheus.html`, or `prometheus.txt` with why not (D80, `11` D74, `19`
D115).

**Revised 2026-11-17 by [#3121](https://github.com/jgong5/ATOM/issues/3121):** where its
store holds no readings entry at the run's platform, `run` composes the copy committed for
a shipped law's platform, so a host with no GPU runs a shipped law that carries memory
readings (D80, `05` D24).

**Revised 2026-11-19 by [#2678](https://github.com/jgong5/ATOM/issues/2678):**
`measure steps --gpu` runs several benches into one store, each admitted by an agreement
check (`07` D39), and grading takes an op-level run only after its coverage check (D80,
`07` D118).

**Revised 2026-11-19 by the owner's rulings on
[#3762](https://github.com/jgong5/ATOM/issues/3762):** `run --mooncake-store FILE` copies
the `mooncake_store` entry into the run file, for a deployment offloading to a shared
Mooncake Store (D80, `01` D6.2).

**Revised 2026-12-01 by [#4334](https://github.com/jgong5/ATOM/issues/4334):** `run
--export` and `deploy.sh export` write a calibration's bundle on the device machine, and
`--bundle` checks and replays it on a CPU machine; a path a run read an input at is no part
of its configuration; the idle and wake values leave the environment for the laws (D80,
D81, `19` D122).

**Revised 2026-12-01 by [#4358](https://github.com/jgong5/ATOM/issues/4358):** a
deployment's side resolves its laws under the variables its instances start with, in
`deploy.sh run` and in `--check prefill|decode`; `--bundle`'s check fails exactly where
export refuses (D80, `19` D122).

**Revised 2026-12-18 by the [Ruling on #4881](https://github.com/jgong5/ATOM/issues/4881#issuecomment-7800179746):** `advice`
writes no recommendation; its result table marks each point against the SLO (D80, `19`
D111).

**Revised 2026-12-21 by [#5150](https://github.com/jgong5/ATOM/issues/5150):** `run` takes
three new what-if flags, `--host-skip`, `--kv-blocks-factor` and `--device-time-factor`,
beside `--host-additive`, and `run.json` records every key of `23`'s what-if registry a run
sets, which the graders refuse; `--bundle` also
takes the what-if flags and changes that keep its keys (D80, `23` D162 to D169).

**Depends on:** `05_machine_spec_and_probes.md` D24 (the separation rule this extends),
and every other topic, each of which contributed a flag.

**Scope.** What a user types, and where each setting legitimately lives. The original task
asks which key parameters must be specified (关键技术点 1.5); until now the answer was
scattered across five documents with no owner, no precedence rule and no audit of what is
*deliberately* not a flag.

---

## D78. Three homes, and the rule that assigns them

### Problem

A simulated run is configured by three different things — ATOM's own arguments, a machine
specification, and Compass's own switches — and a setting placed in the wrong one is not
merely untidy. A deployment property in the machine spec silently contradicts the engine.
A machine property on the command line is not echoed into the run artifact, so the number
it produced becomes unattributable against a 5% gate.

### The rule

Extends `05` D24, which settled the first boundary. The full form:

> **ATOM's config describes the deployment. The machine spec describes the machine.
> Compass's own flags describe *this run of the simulator* — and nothing else.**

A setting belongs to Compass only if it would be meaningless in a real ATOM run. That is a
sharp test, and it disqualifies most candidates:

| Setting | Meaningful in a real run? | Home |
|---|---|---|
| `tensor_parallel_size`, `max_num_seqs`, `gpu_memory_utilization`, `block_size`, `num_speculative_tokens` | yes | **ATOM config** |
| `--preprocess-pool-width` | yes — ATOM should own it whether or not Compass exists (`05` D24) | **ATOM config** |
| device peaks, capacity and the in-node fabric | yes, but read from the device today | **a device datasheet**, per SKU — because the requirement is that they are *configured*, not probed (`05` D24) |
| derates, bandwidth curve, kernel floor, link latencies, PP carriers | yes, but read from the device today | **a `platform_readings` entry**, per (device, stack, PTL, torch), which `compass fit device` publishes (`05` D26) |
| the scale-out network | yes | **a network file**, per network, which only a run across nodes reads (`05` D25) |
| tokenizer throughput, HTTP intake, the router's hop | yes | **host laws**: the `host_laws` entry's `tokenizer` and `http_intake` terms, which `compass fit host` fits (`05` D25, `07` D38); the hops, the router's `router_s` among them, are its `hops` (`01`, Lookahead sources; `05` D25) |
| the runtime and library memory readings (`03` D14) | yes, read from the device | **not a setting**: a `memory_readings` entry per configuration, which `compass measure memory` takes on the target (`07` D38) |
| where the Clock Authority listens | **no** | **Compass flag** |
| which artifact store to read | **no** | **Compass flag** |
| whether to additionally run on a real GPU and record | **no** | **Compass flag** |

**The consequence worth stating:** Compass's flag surface is *small by construction*. If it
is growing, something has been mis-filed, and the usual mis-filing is an ATOM deployment
property that nobody wanted to add to ATOM.

---

## D79. Precedence, and the refusal that replaces a default

### Problem

Two sources can supply a value — the command line and an artifact — and a silent
precedence order is how a run ends up describing a machine nobody chose. The prior
effort's standing lesson is that a plausible default is worse than an error.

### Decision

```
  explicit CLI flag   >   artifact/spec value   >   REFUSE
```

with three rules on top:

1. **No Compass setting has a silent default if it changes a predicted number.** The
   device, its PTL state and the model are mandatory, and so is the artifact store whenever a key
   names an entry in it; omitting one names it and stops. Settings that cannot change a
   number (log level, output path) may default.
2. **There is no environment level** (2026-10-14, #851). Users reach Compass only through
   the `compass` commands' flags (D80), a container or CI harness included. A variable
   the tool sets to carry what it resolved, as the run file does, is not a setting.
3. **The fully resolved configuration is echoed into every run artifact**, alongside the
   composed machine spec (`05` D25 rule 4). A number whose configuration cannot be recovered from
   its artifact is unattributable, and the KV gate is 5%.

### Why not a Compass config file

Considered and rejected. A fourth source multiplies the precedence matrix, and everything
that is genuinely file-shaped is *already* a file — the device datasheet, the network
file and the artifact store. Compass's remaining settings are few enough to be flags, and if they ever are not,
that is the D78 smell rather than an argument for a config file.

**The run file is not one.** `compass run` resolves its flags, store keys included, into a
run file and hands it to ATOM's API server by `--compass-run` (D80). No user writes it, it
holds only what the flags and the store resolved, and `run.json` keeps it, so it adds no
source to the precedence order.

---

## D80. The flag surface

### Engine-side: what `compass run` hands a server

A simulated serve is configured by `compass run`'s flags, never by a file a user writes.
The tool resolves them, store keys included, into a **run file**, its internal transport:
written from the flags, handed to ATOM's API server by `--compass-run`, and kept in
`run.json` (D79, D81). ATOM's own arguments pass after `--`, unchanged.

```
compass run --device MI355X --ptl disabled --step-grid <key> --store ./compass-store \
    [--host-laws <key|law>] [--coverage <input>...] [--on-refusal mark|abort] --out <dir> \
    -- --model <model> -tp 4 --max-num-seqs 256 ...      # ordinary ATOM, unchanged

# which starts one instance's server as
python -m atom.entrypoints.openai_server <ATOM arguments> \
    --compass-run <run file> [--compass-clock-endpoint tcp://host:port]
```

| `run` flag | Meaning | Default |
|---|---|---|
| `--device` | the device datasheet, by SKU or path (`05` D24) | **none — refuses** |
| `--ptl` | the cards' PTL state, `enabled` or `disabled`, which selects the readings | **none — refuses** |
| `--stack` | the stack and torch of the readings, needed only where the store holds several for the device and PTL state, or none and the committed copies several (`05` D24), and the backend's entries state none, or where step linear laws' entries are apart by the aiter build alone, with no `--step-roofline`; entries that disagree otherwise refuse, naming each (`05` D25 rule 3) | the stack the backend's entries state, else the store's one readings entry's, or with none there the one committed copy's |
| `--network` | the network file, by name or path, which only a run across nodes reads (`05` D25) | none: a run across nodes refuses without one |
| `--step-linear`, `--step-stub`, `--step-grid`, `--op-graph` | the backend, exactly one kind, each named by its run-file key: a step linear law by store key (`KEY` below) or by a law file, which names no fit inputs, at the platform and engine config it states and, a shipped one, only at the tree its host key names (below), its calibration traces kept apart from the graded ones by process (#2594, the [#2698 ruling](https://github.com/jgong5/ATOM/issues/2698#issuecomment-6591251259)), a step stub's stated coefficients by file (its terms declared, never fitted), a step grid bundle by store key (`KEY`, `17` D103), the `op_graph` entries `--store` holds, each leaf priced first from the `price_list` the store holds at the run's model, parallel layout, platform and ATOM tree when there is one (#1715). There is no granularity or method flag. `--step-linear` repeats, one law per engine config: the run file then holds a list, and each process installs the law fitted under its own engine config and refuses when none or several were (the [#973 ruling](https://github.com/jgong5/ATOM/issues/973#issuecomment-6210598012)) | **none — refuses**, as do two kinds, unless `--step-roofline` names the step roofline as the only backend (`08` D120) |
| `--store` | the artifact store keys resolve in, the configuration's `memory_readings` included (`07` D41) | **none — refuses** |
| `--host-laws` | the host laws by store key (`KEY`, `09` D54), or a law file's `host` at the host key it states, so a law re-keyed to the run's ATOM tree runs there (#2594), composed by `01` D4's recurrence; their host CPU is the host the run predicts, on whatever CPU it runs (`09` D54). Repeats, one entry per engine config, each process installing its own config's, as `--step-linear` does (the [#973 ruling](https://github.com/jgong5/ATOM/issues/973#issuecomment-6210598012)) | none: the run charges no host time, tokenizer and HTTP intake included, and records that (`05` D25) |
| `--lmcache` | the `lmcache` entry by file, copied into the run file under that key: the `lmcache server` flags, its `--host` and `--port` among them, the request loop's laws (`01` D6.1) and `lookup_thread`, whether ATOM's lookup driver runs in a thread of its own, false when absent, which `OFFLOAD_MP_LOOKUP_THREAD` must match, as `compass advice` writes it for each point offloading to an lmcache server, the laws those `atom/compass/kv/lmcache_server.py::DECLARED_LAWS` states (`19` D110). A deployment that offloads KV through ATOM's `lmcache_mp` connector refuses without it; one that does not refuses with it | none: the deployment offloads to no lmcache server |
| `--lmcache-offload` | the `lmcache_offload` entry by file, as `step_linear_fit`'s offload form fits it from real runs' server logs (`atom/compass/backends/step_linear_fit.py::fit_offload`), copied into the run file under that key: the chunk size, the replica width (pipeline stages x TP, kept under `tensor_parallel_size`) and chunk bytes the deployment logged, and the lookup, store and load prices (`03` D13.1); the chunk bytes and the store and load prices are one value, or one a rank where the ranks logged different chunk bytes, as a pipeline's stages do; fitted on a Kimi-K3 deployment's logs at pipeline width 1, also its state image bytes and the store and load price of one image (`state_bytes`, `state_store_s`, `state_load_s`), which a `kimi_k3` deployment at pipeline width 1 needs and any other refuses. A deployment that offloads KV through ATOM's `lmcache_offload` connector refuses without it, and with it above DP width 1, at another chunk size or replica width, or as a `kimi_k3` deployment above pipeline width 1; one that does not refuses with it, but for a decode side, which takes it, as a prefill-decode run's file serves both sides | none: the deployment offloads through no `lmcache_offload` |
| `--mooncake-store` | the `mooncake_store` entry by file, copied into the run file under that key: the laws and matched fields `step_linear_fit`'s offload form fits from the Store worker's lines (`03` D13.1), the `mooncake_master` flags and the owners' mounted bytes (`01` D6.2), on `dsv41/dev`. A deployment that offloads KV through ATOM's `mooncake_store` connector refuses without it, and with a protocol, chunk size, pool size, worker count, world or chunk bytes other than the entry's; one that does not refuses with it. No deployment states master flags: the entry carries them, and refuses with any `01` D6.2 refuses (*Refusals*) | none: the deployment offloads to no Mooncake Store |
| `--on-refusal` | `mark`: a step the cost backend refuses charges no device time, its answered terms included, and a segment the host laws refuse 0 s; its reason is recorded, and the run continues. `abort`: stop at the first refusal; the run summary is still written. Either way a refusal makes the run a coverage report (`08` D50.1) | `mark` (`08` D50.1) |
| `--step-roofline` | a switch, named by its run-file key `step_roofline`, with no value: the step roofline has no host bound (the owner's ruling on [#1047](https://github.com/jgong5/ATOM/issues/1047)). On, it composes `StepFallbackBackend`: the step roofline (`10` D64) prices the device time of the steps the backend refuses, with the method its inputs give it. A step grid run composes it without the switch (`17` D102). With no step stub, law, step grid or op graph, it is the run's only backend (`08` D120) | off; `run.json` records it when on |
| `--padding` | `none`, its one value, kept in the run file as `padding`: the step roofline and the op graph price a step at its real rows, not the rows its replayed graph pads to (`10` D64, *Graph padding*) | absent, which the run reads as `executed`: graph padding priced as executed, at the rows its replayed graph pads to (`BatchView.graph_rows`) |
| `--local-grants`, `--no-local-grants` | a switch, named by its run-file key `local_grants`, with no value. On, each grant carries a ceiling below which an LP answers its own clock calls and reports them with its next one, a DP member at its settle (`01` D3, *Local grants*). It changes how many calls a run makes, not its schedule or its sends, and its step table only as `01` D3's *Local grants* says, so the key is per-run and out of the configuration's name | on (the [#3086 ruling](https://github.com/jgong5/ATOM/pull/3086#issuecomment-6739389313)); a run file without the key runs with ceilings |
| `--wide-local-grants`, `--no-wide-local-grants` | a switch, named by its run-file key `wide_local_grants`, with no value, which needs local grants. On, a ceiling's cycle term counts only the LPs that can react before their own next grant, a TAR's grant sends its messages below the ceiling ahead, and LBTS and that cycle follow the LPs' declared channel reactions (`01` D3, *Wide local grants*, and D3.6). Like `--local-grants`, it changes how many calls a run makes, not its schedule or its sends, so the key is per-run | on with local grants, off under `--no-local-grants` ([#3968](https://github.com/jgong5/ATOM/issues/3968) built it off; the owner turned it on, [#4432](https://github.com/jgong5/ATOM/issues/4432)); a run file without the key runs without it |
| `--stream-bypass` | a switch, named by its run-file key `stream_bypass`, with no value, which needs LP `router` (`01` D7, *Stream bypass*). On, a decode stream's events but its last go straight to traffic at the lookahead the router's two hops sum to, and its last, `[DONE]`, through the router. It changes which LPs a stream event passes, and an event's arrival by at most the rounding of the router's two hops against the path's one sum, an ulp or two; it changes the channel table and so the step table, so the key is part of the configuration | off ([#4228](https://github.com/jgong5/ATOM/issues/4228)); a run file without the key runs without it |
| `--decode-lead` | a switch, named by its run-file key `decode_lead`, with no value, which needs wide local grants and LP `router` (`01` D3.7). On, traffic's cancels and a prefill engine's finishing outputs take channels of their own, and traffic, the router, the frontends and the prefill engines declare delays and promises from the run's own laws and cost backend, which LBTS and the local-grant cycle follow; a declaration the run breaks aborts it. A decode frontend takes a relayed cancel after its least intake, which ATOM does not (`01` D3.7, a stated exception). It changes how many calls a run makes and, where cancels fire, when a cancelled request aborts; it adds channels and so changes the step table, so the key is part of the configuration | off ([#4161](https://github.com/jgong5/ATOM/issues/4161)); a run file without the key runs without it |
| `--store-paired`, `--no-store-paired` | a switch, named by its run-file key `store_paired`, with no value, which needs `--decode-lead` and a `mooncake_store` entry (`01` D3.7, decision 12). On, LP `mooncake_store` declares that it answers each call on that call's reverse and sends nothing else, so LBTS holds an LP on the Store only while a call of its own engine is on its way or unanswered, and a reply with no call unanswered aborts the run. It changes how many calls a run makes, not its schedule or its sends, so the key is per-run | on with `--decode-lead` and `--mooncake-store` ([#4748](https://github.com/jgong5/ATOM/issues/4748), as the owner's rule for such switches asks, [#4432](https://github.com/jgong5/ATOM/issues/4432)), off otherwise unless given; a run file without the key runs without it |
| `--decode-idle-floor`, `--no-decode-idle-floor` | a switch, named by its run-file key `decode_idle_floor`, with no value (`01` D3.7, decision 13). On, a decode DP group at a step every rank of it idles, each member owing no send of its own, states a send floor at its members' next metrics push (none under `--dp-load-balance share_cache`, whose backlog report is a send of its own), so LBTS holds another LP on it only to that floor or to a message on its way to it, and any message released to it voids the floor. It changes how many calls a run makes, not its schedule or its sends, so the key is per-run | on ([#5381](https://github.com/jgong5/ATOM/issues/5381), as the owner's rule for such switches asks, [#4432](https://github.com/jgong5/ATOM/issues/4432)); a run file without the key runs without it |
| `--select-serve`, `--no-select-serve` | a switch, named by its run-file key `select_serve`, with no value. On, the Clock Authority's `tcp` serve side reads every LP's connection on one thread through a selector, in place of a reader thread a connection. It serves the same frames, each connection's in the order sent, and two connections' frames in an order their readers could also take, so a run's schedule and sends are those it has without the key, which is per-run; an in-process endpoint has no reader to replace | on ([#4229](https://github.com/jgong5/ATOM/issues/4229) built it off; the owner turned it on, [#4432](https://github.com/jgong5/ATOM/issues/4432)); a run file without the key runs without it |
| `--ids-by-ref`, `--no-ids-by-ref` | a switch, named by its run-file key `ids_by_ref`, with no value, which only a prefill-decode run takes. On, a prefill frontend hands a prompt's ids to decode through a file in a directory the run's authority makes on its host's tmpfs, as one int32 buffer from prefill's Sequence to decode's, never a Python list, and every count of a body's bytes counts them as if inline (`atom/compass/run/handoff.py`); a hand-off whose file cannot be written, its tmpfs full, goes inline. It moves only the wall time of writing, carrying and reading the ids, and what ATOM's `--request-log` shows of them, which no Compass reader reads: prefill's logged response holds none and decode's logged request their int32 array's text. So the key is per-run | on in a `deploy.sh run` that gives no instance `--on`, `--kv-over-network` among them, off where `--on` starts one elsewhere and in a single deployment (the owner, [#4432](https://github.com/jgong5/ATOM/issues/4432)), and off under a chunked transfer (`kv_chunked`), where `run.spec` refuses `--ids-by-ref` ([#4522](https://github.com/jgong5/ATOM/issues/4522)); a run file without the key runs without it |
| `--rare-full-gc` | a switch, named by its run-file key `rare_full_gc`, with no value. On, every process of the run, aiperf's included, raises CPython's generation-2 collection threshold so far that full collections, each of which stalls its LP while it walks the heap the run holds, all but stop; generations 0 and 1 collect as before. It moves when cyclic garbage is reclaimed, so the key is per-run. One event can move with it: a streamed response cancelled while it waits in `BaseHTTPMiddleware`'s send is aborted only by its generator's finalizer, which may then never run, and its engine decodes it to its end ([#4243](https://github.com/jgong5/ATOM/issues/4243), ATOM's side) | off ([#4237](https://github.com/jgong5/ATOM/issues/4237)); a run file without the key runs without it |
| `--skip-head-polls` | a switch, named by its run-file key `skip_head_polls`, with no value (`01` D5.2). On, a pipeline head holding requests passes its KV polls while its passes can act on nothing until a message, its pipeline full or every running request's last token in flight, up to the first instant a pass can act, each passed pass's writes replayed. It changes how many calls a run makes, not its schedule or its sends, so the key is per-run | off ([#6441](https://github.com/jgong5/ATOM/issues/6441)); a run file without the key runs without it |
| `--host-additive` | a switch, named by its run-file key `host_additive`, with no value, which a pipeline stage refuses. On, each forward's device starts no earlier than its launch's end and the forward leaves no earlier than its device's end, so it charges its host segments plus its device time, where `01` D4's recurrence overlaps them. A what-if, as `host.skip` makes one: the graders refuse its runs (`01` D4, *What-ifs*; `23` D162). It changes every forward's charge and so the step table, so the key is part of the configuration | off ([#4920](https://github.com/jgong5/ATOM/issues/4920)); a run file without the key runs without it |
| `--host-skip` | the forward segments, of `compass/engines/atom/runner/overrides.py: SEGMENTS`, that `skip` zeroes in every host entry of the run file, both sides of a deployment alike, comma-separated. A what-if (`23` D165): the graders refuse its runs. Refused beside a run with no host laws, where it takes no effect, and for a segment outside `SEGMENTS`. It changes every forward's charge, so the key is part of the configuration | none: no segment is skipped |
| `--kv-blocks-factor` | `F`, or `prefill=F,decode=G`: each engine's KV pool, the block count ATOM's budget arithmetic gives over the substituted readings, times the factor of its side, or `F` for every engine; a side not named keeps its pool. Each factor above 0 and not 1. A what-if (`23` D166): the graders refuse its runs. A side key on a single server is refused, naming it. It changes admission and the prefix cache, so the key is part of the configuration | none: the pool is ATOM's |
| `--device-time-factor` | `prefill=F`, `decode=G`, or `prefill=F,decode=G`: each forward's device seconds of a kind named times its factor, a kind not named keeping its device time, by a wrapper `build_backend` composes over the run's backend, the scaled terms `declared` and its least output step, the decode lead's included, scaled with them; host segments, hops, the link and the Store keep their prices. Under a deployment each side takes its own factor; on one server each forward its kind's (`23` D167). Each factor above 0 and not 1. A what-if (`23` D167): the graders refuse its runs. It changes every forward's charge, so the key is part of the configuration | none: device time is the backend's |
| `--coverage` | `shape_population` keys and `record` directories the backend's coverage check reads before the run starts. An input whose engine states other scheduler bounds, capture ladder or TP size than ATOM's arguments resolve refuses, naming each field that differs and both values (the [#1294 ruling](https://github.com/jgong5/ATOM/issues/1294)); the step grid's check refuses no step, and counts those it extrapolates or declines to the roofline (`17` D99) | off; `run.json` records the check's result, or that none ran |
| `--acceptance-record` | a speculative `compass record` directory: the per-position rates its accepted-draft histograms give over the run's DP ranks go to ATOM as `--spec-decode-acceptance-rates`, and the run file names the record, so the summary states the acceptance input `measured` (`14` D84, input 1). Refuses a record with no histogram or none for one of the run's DP ranks, one drafted at another width than ATOM's arguments, and ATOM's arguments stating an acceptance of their own | none: the acceptance is the one ATOM's arguments state, `declared` |
| `--out` | a new or empty directory for what the `run` row of the command table below writes; one holding an earlier run's files refuses. Under `--check`, the directory the printed `calibrate.sh` command writes | **none — refuses**, but `--check` writes none, and its `calibrate.sh` command writes `cal` in the current directory |
| `--join` | tool-only: a deployment's run file, which `scripts/compass/deploy.sh` builds from the flags above and hands every instance; the server joins the authority it names instead of co-hosting one, and every flag above but `--out` is refused beside it (below) | off: the server co-hosts its authority |
| `--check` | resolve the run file and the configuration ATOM's arguments give, start no server or authority and write no `--out`, and print every missing or stale input, a step linear law's decode rung the capture ladder schedules with no vector included (`19` D112), each with the refusal the run meets and the command that makes it, for a step linear law, the `calibrate.sh` command of its record list, with its expected time (`19` D113), exiting 1 if any (the [ruling on #2312](https://github.com/jgong5/ATOM/issues/2312#issuecomment-6462166589)). `--check prefill` or `--check decode` checks that side of a `scripts/compass/deploy.sh` deployment, its arguments and environment resolved as `deploy.sh run` starts it (`19` D109), the side's `PREFILL_ENV` or `DECODE_ENV` over the process's (`19` D122); a plain `--check` of a side's arguments refuses, naming that side's value. Coverage gaps and the modules the step roofline leaves unclassified print apart, outside the exit status, as does an op graph's absent price list unless `--coverage` asks for its check, which counts it missing. Refused beside `--join` | off: the run serves |
| `--export` | a new or empty directory B: resolve as `--check` does, start no server, and write there the bundle of this run's calibration, the entries the run reads, the files it names outside the tree and the command whole with its environment, refusing where the run would not start, and `--op-graph`, `--coverage` and a run switch set in its environment, each by name (`19` D122). Refused beside `--join`, `--check` and `--bundle` | off: the run serves |
| `--bundle` | a bundle B: check its seal, then replay its command, its store `B/store`, its files from `B/inputs/` and the model directory the user's, `--model DIR`. It takes the place of every run-file flag it replays, each refused beside it naming both values, as `--join` does; `--out`, `--check` and the flags whose run-file keys are per-run stay the user's, and so do the what-if flags and the ATOM and router arguments a change keeps every key of, a change that moves a key refused naming it (`23` D169). Beside `--check` it checks without serving, a `deploy.sh` bundle's every instance as `deploy.sh run` resolves it, failing exactly where export refuses: a step linear law's scheduled decode rungs with no vector print and pass (`19` D122). A `deploy.sh` bundle takes `--check` alone, `deploy.sh run --bundle` replaying it. Refused beside `--join` | off: the run's flags state its inputs |

`run` reads the `memory_readings` entry for its configuration (`07` D41); when its store
holds none, it reads those the law file it prices by carries, as it reads the file's
`host`, and refuses when neither holds them, naming the configuration; `--check` and
`compass advice`'s reuse check (`19` D112) read them as `run` does. `compass measure
memory` takes them, and `compass carry memory` writes an entry's into a law file. For a
device never measured developer tooling states them (`07` D38),
and a law file carries readings taken on its law's platform, re-keyed with it or taken
again (`07` D41), so a host with no GPU holds a shipped law's memory readings, which the
[#2722 Ruling](https://github.com/jgong5/ATOM/issues/2722#issuecomment-6678010091) found
nothing committed gave. Both are marked assumed: every term built on them is declared,
`run.json` lists each assumption (`memory_readings_assumed`) and grading refuses the run
(below). Its run summary states, as every run's does, its seconds by method, declared
among them, and its refused, extrapolated and fallback steps (`08` D50.1). Such a host's
platform readings follow `05` D24's rule for a shipped law's platform, as below:

```
compass run --device D --ptl P --step-linear LAW --host-laws LAW --store S   (no GPU)

  datasheet          atom/compass/devices/D.json
  platform readings  S's entry at LAW's platform, else
                     scripts/compass/laws/platform_readings/<token>.json, else refused
  step, host laws    LAW, at the tree its host key names, else refused
  memory readings    S's entry for the configuration, else LAW's, assumed, else refused
```

A shipped law and its readings load only at the tree whose `atom` digest their host key
states: each commit of the integration branch that moves the digest re-keys the law, and
its readings with it or takes them again (`07` D41). Another tree, a local patch to
ATOM's Python, a release, or an older checkout given the head's laws, refuses both by
name (T107), though not the platform's copy, whose key holds no ATOM source. Like a
store entry they refuse under another device, software stack, PTL state, torch, model,
parallel layout or engine config, the readings' own: their key holds the capture ladder
and the scheduler's bounds (`atom/compass/run/memory.py::key_fields`), so a run the law
serves at a prefix of its ladder (`09` D54) refuses its readings.

`--compass-clock-endpoint` names a standalone Clock Authority (`01` D3.3); absent, it is
co-hosted in the API-server process. The tool sets it and `--compass-run`, and refuses
both among ATOM's arguments. A client started apart reads the run file, its clock
endpoint included, from the `server.json` the command writes (below). The
run file selects the simulated runner through `Config.runner_qualname`, the seam (`02`
D10).

Two settings of the op-level backend are settled with the toolchain's ops half (`16`
Stage 3d): refusing an uncaptured shape rather than tracing it in-run (`02`), and
`--measure`, which additionally runs on a real GPU and records, and is **never valid in an
acceptance run** (`07` D42).

### Tool-side: the `compass` CLI

One entry with subcommands: the `compass` console script, whose module is
`atom/compass/cli.py`, registered in `pyproject.toml`. A verb with two halves takes `steps`
or `ops`: the steps half is the step-level backends', built for stage 2 (`16` S2.7); the ops
half is the op-level backend's, built by stage 3d (`16` Stage 3d). Each command but
`project`, `advice`, `carry memory` and the two `device` verbs runs one of `07` D38's
phases or fits what a phase measured; `project` prices real runs' steps on a device none
of them ran on (`08` D50.2), `measure device` and `fit device` fill a platform's readings
(`05` D26), `carry memory` writes a `memory_readings` entry into a law file (below), and
`advice` searches a user's configuration space by simulation (`19` D109).

**Users reach Compass only through these commands.** What developers use to check its
quality stays outside the CLI: grading (`python -m atom.compass.validate`, `08`), the
analytical bound check (`python -m atom.compass.validate.bound`, `08` D50.2), the
per-term memory check (`python -m atom.compass.memory.check`, `03` D16).

```
compass record         --gpu G [--host H] [--store S] [--sweep] [--trace] \
                       --out D -- <ATOM args>                                 [GPU]
compass trace steps    <backend> <platform> --out D --store S -- <ATOM args>
compass trace ops      --model M [--tp N] [--width W]... [--prefill T B]... [--whole] \
                       [--population D]... [--symbolic] [--arch A] [--gpu G] --store S \
                       [-- <ATOM args>]
compass trace prewarm  RUN_DIR... [--jobs N] [--store S]
compass measure steps  [<batches>...] [--grid <population>... --grid-definition F] \
                       <sample> [--sampling P] --gpu G... --out D --store S \
                       -- <ATOM args>                                         [GPU]
compass measure ops    [--width W]... [--prefill T B]... [--context C] [--reach F] \
                       --llc-mib M --gpu G --out D --store S -- <ATOM args>   [GPU]
compass measure ops    --plan RECORD [--plan RECORD]... [--reach F] --llc-mib M \
                       --gpu G --out D --store S -- <ATOM args>               [GPU]
compass measure ops    --coverage RECORD [--coverage RECORD]... --out D --store S \
                       -- <ATOM args>
compass measure memory [--beside CMD] --out D --store S -- <ATOM args>       [GPU]
compass measure device --gpu G... [--pp] --out D --store S        [GPU, every card]
compass fit device     RECORD... --out D --store S
compass fit device     --assume-from DEVICE --ptl P [--stack STACK] --device DATASHEET \
                       --out D --store S
compass fit steps      --backend step-linear [--form FORM] \
                       [--moe-routing E,K | --model DIR] [--seed SEED] RECORD... \
                       --client-run RECORD EXPORT... [--ops MEASURED...] --out D --store S
compass fit steps      --backend step-grid --grid <population>... --grid-definition F \
                       [--sessions A:B] [--seed SEED] <targets>... \
                       --client-run INPUT EXPORT... [--ops MEASURED...] --out D --store S
compass fit host       RECORD... --client-run RECORD EXPORT... --out D --store S
compass fit ops        MEASURED... [--reach F]... --out D --store S
compass carry memory   LAW READINGS --assumed NOTE --store S
compass run            <backend> <platform> --out D --store S -- <ATOM args>
compass run            --join RUN_FILE        --out D -- <ATOM args>
compass run            <backend> <platform> --store S --check [prefill|decode] -- <ATOM args>
compass run            <backend> <platform> --store S --export B -- <ATOM args>
compass run            --bundle B (--check | --out D) -- --model DIR
compass project        --model MODEL [--tp N] <platform> --store S RECORD... \
                       [-- RECORD <ATOM args>]...
compass advice         SPACE OUT

<platform>  --device DEV --ptl PTL [--stack STACK] [--network NET] (05 D24); project reads its
            target's readings, assumed for a device never run
RECORD      for fit device, a probe_record by the token its key prints
<backend>   one of --step-linear KEY|LAW, --step-stub FILE, --step-grid KEY, --op-graph, or
            --step-roofline alone; --step-linear repeats, one KEY per engine config, as
            --host-laws does (#973 ruling)
KEY         for --step-linear, --step-grid and --host-laws, the entry a fit published:
            the fit's --out directory, the <kind>.json copy there, or the token the
            fit printed; a copy of another kind, and a directory with no such copy,
            refuse naming the path
<batches>   record directories and shape_population keys, whose batches it replays
--grid      shape_population keys, and record directories, that the step grid's planner
            places its points over, with the nodes and margin --grid-definition states
<targets>   record directories, and step_measurement entries of replayed or ragged
            batches: measure steps' --out directory, whose measurements.json lists
            those its run replayed or composed, held ones included, or their keys
<sample>    --sample N --seed S, or --sample all
READINGS    for carry memory, a memory_readings entry, named by measure memory's --out as
            KEY names a fit's
MEASURED    measure ops --out directories, whose points fit ops reads from --store
```

| Command | Phase (`07` D38) | Device | Reads | Writes |
|---|---|---|---|---|
| `record` | 1c's real runs | GPU | ATOM's arguments; the requests clients send | `--out`: the step record with its cost lines; each served tokenizer call and each request's intake stamps (`07` D38, Phase 1c); `run.json` with the engine's bounds as ATOM resolved them; logs; when `client.sh --stop` stops it, the per-request split, `prometheus.txt` naming CI's collector as a real run's Prometheus report, and `report.html` that script writes (`19` D114, D115) |
| `trace steps` | 0 | none | `run`'s inputs | `--store`: one `shape_population`, keyed by the backend that priced it; `--out`: what `run` writes |
| `trace ops` | 1a | none; with `--gpu`, card G's properties and stepping read, no kernel run | the model at `--tp` under ATOM's engine arguments after `--` (`--enable-dp-attention` traces one DP rank, its peers splitting the rest of the rows the step's MoE gathers, a population step's `moe_rows`), on a declared `--arch` (`gfx942` by default), or with `--gpu` on card G declared as it reads, keyed by its arch; each decode width `--width` names and prefill of T tokens over B sequences `--prefill` names, with `--whole` each traced as one forward where ATOM would split it; with `--population`, every step of a record directory from `record` or `trace steps --out`, under `--enable-tbo` a step its DP group split as its two micro-batches, each prefill traced as one forward, refusing a `shape_population` key; with `--symbolic`, each prefill (T, B), at its width, traced again with the rows its MoE gathers a symbol, as a run traces it lazily (`04` D18), refused without DP or under a drafter; at least one shape | `--store`: one `op_graph` per shape (`07` D38, Phase 1a) |
| `trace prewarm` | 1a, ahead of a run | none | ended op-graph `run --out` directories naming one store, ATOM arguments and device, under the performance environment their engine files state, from a tree with no uncommitted files; a DP run with no drafter refused, whose prefills read graphs that hold G (`trace ops --symbolic`) | `--store`, by default theirs: one `op_graph` per shape their steps hold that it lacks, each traced alone as a run's lazy lookup traces it (`run._trace`), `--jobs` spawned processes at once |
| `measure steps` | 1c, on the bench | GPU | its `<batches>`, and `--grid`'s inputs | `--store`: one `step_measurement` per distinct batch; `--out`: `run.json`, the plan and `measurements.json` |
| `measure ops` | 1b, collectives included | GPU, every rank of the layout | an `op_graph`; with `--plan`, every step of a record directory from `record` or `trace steps --out`, which its planner places each leaf's points over (`07` D37); with `--coverage`, its own record directories of the same kind, the graded runs apart from `--plan`'s, and the `--plan` run's `--out`; with `--reach`, a reach table of the model, EP width, drafts and routings, at whose live reach a decode point of the expert leaf draws its expert ids for each routing it states, EP on or off, a drafter's at a point stating its real rows, and a prefill point of the target's at rows a routing's prefill bin holds, refused where they are not the run's (`09` D61.1); the stated collective entry points (`07` D40) | `--store`: one `op_measurement` per point, cold, with the kernels each leaf launched and its warm-over-cold ratio (`07` D41) |
| `measure memory` | 2 | GPU | ATOM's arguments; the cards' device, stack and PTL state, and torch | `--store`: one `memory_readings` for the configuration; `--out`: `run.json`, logs, a readable copy |
| `measure device` | the platform's (`05` D26) | GPU, every card of a node | the cards | `--store`: one `probe_record` for the node; `--out`: `record.json`, a readable copy of the record, which holds every sample; each probe process's own file and log |
| `fit device` | from probe records | none | `probe_record` entries of one platform; or, with `--assume-from`, another device's `platform_readings` and datasheet, and the datasheet `--device` names | `--store`: one `platform_readings`; `--out`: a readable copy |
| `fit steps` | from 1c's measurements | none | `record` directories, each with the exports of the client runs its server served, and `step_measurement` entries, as the backend accepts; `--ops`, `measure ops --out` directories whose points take the profiler's floor out of a trace run's drafter labels; for `step-linear`, `--moe-routing E,K`, the model's routed experts and top-k, over which each decode rung may adopt a MoE column (`09` D55), or `--model DIR`, the model directory the records served, whose config states them as ATOM loads it, refused unless its config.json is the records' | `--store`: a `step_linear_law` or a step grid bundle, with its report; `--out`: a readable copy |
| `fit host` | from real runs | none | `record` directories only, each with the exports of the client runs its server served | `--store`: `host_laws`, its `tokenizer` and `http_intake` terms included, with its report listing each term it left unfitted |
| `fit ops` | from 1b's measurements | none | `measure ops` `--out` directories, whose `op_measurement` entries it reads from `--store`; with `--reach`, each reach table its points drew at, refusing a point drawn at another and a table no point drew at (`09` D61.1) | `--store`: a `price_list`, interpolating only between same-kernel neighbours, naming each table's digest and `measured` |
| `carry memory` | none: phase 2's readings carried | none | a `memory_readings` entry, and a law file measured under its engine config | the law file: the entry's key and members, each stating `--assumed` |
| `run` | a simulated serve | none | a backend, the platform's datasheet, readings entry, or a shipped law's platform's committed copy (`05` D24), and, for a run across nodes, network file, the configuration's `memory_readings` or its law file's, ATOM's arguments; the requests clients send | `--out`: the step record with its cost lines, the step table, the run summary, `run.json` with the run file and what grading reads (below), logs, each engine and frontend LP's series `metrics-<lp>.om.gz` (`11` D74); when `client.sh --stop` stops it, the per-request split, `prometheus.html` and `prometheus.json` or `prometheus.txt`, and `report.html` that script writes (`19` D114, D115) |
| `project` | none: real runs' steps priced on another device (`08` D50.2) | none | the target's datasheet and readings entry, assumed for a device never run; record directories, each under the ATOM arguments after `--` in its `run.json`'s command line, less the server's and `--model`, or, for a `run.json` naming none, those in its own `-- RECORD` group; the `op_graph`s `--store` holds for the spec's arch | `--store`: one `projection`, keyed as `07` D41 states |
| `advice` | none: a search by simulation (`19` D109) | none | a space file; the store it names and its calibrations' stores; the traces | OUT: each point's run directory, the result table with each point's SLO mark and no recommendation (`19` D111), `dashboard.html` |

**Shared by every command but `advice`, which takes a space file and OUT (`19` D109):**

- **ATOM's arguments after `--`**, verbatim: Compass defines no model flags (D78). A
  command records the configuration ATOM resolved, read back from the engine, never from
  a first parse of the command line (D81).
- **No command but `advice` starts the client or takes a workload** (`19` D109). A
  client started apart drives a `record`, `trace steps` or `run` server. `measure steps`
  keeps `--sessions A:B`, inclusive and counted from 0, as a filter on the batches it reads.
- **Two output layers.** Raw outputs, records and logs go to `--out` and are evidence, not
  store entries. What another command consumes and must be fingerprinted is published to
  the artifact store at `--store` (`07` D41), and a consumer names it by key, never by
  path: a command line gives the key as the token it prints, or as the fit's or
  `measure memory`'s `--out` directory or the copy there, which states the key, or
  `measure steps`' `--out`, whose `measurements.json` lists its batches' keys, so a
  user names a file (the
  [2026-10-18 ruling](https://github.com/jgong5/ATOM/issues/1108#issuecomment-6249403179)).
- **One step-record format**, the parity record's per-DP-rank lines
  (`atom/compass/parity/`): `record`, `trace steps` and `run` write it, and
  `measure steps` reads its batches in it, the planner's points included.
- **`run.json`** in every `--out`: the full command line, the resolved configuration, the
  Compass tree's source digest, the host key, and the device and stack. `measure device`
  serves no model, so has no host key: its `record.json` states the host, device and stack,
  and the entry's provenance the command line and source digests.
- **A GPU command refuses rather than warns** (`07` D42): it names its GPU, with no
  default device; it checks that GPU is quiet before and after, keeping both process
  listings; it records whether it was profiled. `fit` refuses profiled inputs, inputs
  from two machines or two configurations, and inputs that disagree on device, stack, PTL
  state or torch: the platform travels with the data, and the user passes none.

**Instances and client runs:**

- **One invocation, one instance.** One `record` or `run` invocation starts one
  instance's server, prefill, decode or aggregated as ATOM's arguments say. `record` is
  `run`'s launch on a real GPU plus recording; `trace steps` is `run`'s launch plus
  publishing. A server outlives any client and serves any number of client runs until it
  is stopped. Once its `/health` answers, `server.json` in its `--out` names its URL and
  the process id of its server, whose parent is the command, and for a simulated server
  its run file and clock endpoint: a client started apart reads its server there, and a
  simulated client its run file (`scripts/compass/client.sh`). SIGTERM to the command
  stops the server and writes `run.json`.
  A simulated server serves the client runs its run file states, each ending when no
  essential work is left, and the clock waits between them (`01` D3, Client runs).
- **A client run** is one client invocation against a server. Which requests and traces it
  sent comes from the client's export or from the requests (`06`). A step record splits
  per client run by the requests its lines name (`atom/compass/parity/`): a step belongs
  to the client run whose requests it holds, a step holding none to no client run, and a
  step holding two client runs' requests refuses the split. A run summary splits with its
  steps: its step counts (the refusals, the seconds by method,
  `coverage_report`; `01` D3.5) are taken over a client run's steps, while grants, speed
  and detector state stay the server's. Every reader of a record, grading included, takes
  its client runs and traces from this split. A later client run on a server meets the
  prefix cache earlier ones left (`03` D13), so grading pairs each server's first client
  run: every graded run, real or simulated, is a fresh server (`08` D45, D50).
- **A deployment of several instances** is several invocations, started by
  `scripts/compass/deploy.sh` outside the CLI. It starts no client: a client drives a
  deployment through its `server.json` as it drives one server.

  ```
  scripts/compass/deploy.sh D run <run flags> \
      --prefill -- <ATOM args> --decode -- <ATOM args> --router -- <router args>
  ```

  - *Instances.* Each is one `compass run`, or one `compass record` in a real
    deployment, with its own ATOM arguments. The script fills only hosts, ports, KV
    addresses and, simulated, the simulated connector: it adds each instance's
    `--kv-transfer-config` and refuses one among its arguments. The router,
    `atomesh launch`, takes its arguments as given; the script adds its host and ports,
    `--pd-disaggregation` and each instance's URL, read from that instance's
    `server.json`. Simulated, the script refuses `--prefill` or `--decode` among them, a
    worker more to choose, and the limiter `01` D7 leaves out; the caller switches the
    router's detectors off (`01` D5). Whether the router is an LP follows from those
    arguments (`01` D7): under `--dp-aware` it is the run's router LP.
  - *One Clock Authority, the script's.* A simulated deployment shares one standalone
    authority (`01` D3.3). The script builds the deployment's one run file from `run`'s
    flags, as `run` builds its own (`atom/compass/drive/runfile.py::prefill_decode`),
    and the prefill-decode keys from the platform flags, the layout and the host laws:
    each side's DP width from its ATOM arguments, `kv_link` from the layout,
    `intra_node` on one node and `inter_node` across two, and each side's hops from
    the `host_laws` entry fitted under its engine config as each of its instances starts,
    under the process's variables, then `PREFILL_ENV` or `DECODE_ENV`, then the instance's
    `--env`, instances whose picks differ refused (`19` D122), prefill's at the top level,
    `kv_write_req_s` and the router's `router_s` among them (`05` D25), and decode's under
    `decode_hops` (`01`, Lookahead sources). Its `out_dir` is the deployment directory and its
    `clock_endpoint` the authority's. The script starts the authority on it
    (`python -m atom.compass.run`), then each instance as
    `compass run --join RUN_FILE --out D/<side> -- <ATOM args>`.
  - *The join flag.* `--join` is tool-only: the script passes it, and it takes the
    place of every run-file flag, since the run file it names was built from them. The
    server is handed that run file and `--compass-clock-endpoint` from it, so it joins
    the authority rather than co-hosting one, and hands in to the run file's `out_dir`.
    Its `run.json` takes what grading reads from there, where the authority writes the
    step table and the summaries, its own engine's memory readings included. A prefill
    or decode `run` without `--join` refuses, as it shares a clock with its peer, except
    under `--check prefill` or `--check decode`, which starts no server and resolves the
    side as the script does (`19` D109).
  - *The deployment's `server.json`.* Once the router answers, the deployment
    directory holds a `server.json` as `serve` writes one, naming the router's URL and
    the process id of a child of the script that lives as long as the script, and
    adding the run file and clock endpoint. A router LP that leaves when the traffic
    closes its clock connection has ended the run, not failed it: the script serves
    on until the stop.
    SIGTERM to the script stops each instance, the router and the authority, and
    writes the deployment's `run.json`: the script's command line, the run file and the
    router's command; and its per-request split, its Prometheus report and `report.html`
    (`19` D114, D115).
  - *Layout.* The deployment directory is a cell's `real<k>/`, or its simulated run's:

    ```
    server.json run.json report.html   the deployment's, with its per-request split (19 D114)
    prometheus.html prometheus.json    the deployment's Prometheus report, or prometheus.txt (19 D115)
    run_file.json          its one run file; simulated
    prefill/ decode/       each instance's --out: server.json, run.json, steps/, logs
    prefill.sh decode.sh prefill.pid decode.pid   each instance's command, and the process id it writes first
    step_table.txt summary.json client-<k>/ lp-<lp>.json   the authority's; simulated
    metrics-<lp>.om.gz     each frontend's and engine member's series; simulated (11 D74)
    authority.log router.log prefill.log decode.log
    client/ artifacts/     the client's, as beside one server
    ```

  - *A bundle.* `deploy.sh B export <run flags> --prefill ... --decode ... --router --
    <router args>` resolves the deployment as `run` does and writes its calibration's
    bundle into B, refusing `--on` and naming its uses' homes, `--kv-over-network` and the
    side's variables; `deploy.sh D run --bundle B -- --model DIR` replays it,
    no `--prefill`, `--decode` or `--router` beside it, and `compass run --bundle B --check
    -- --model DIR` checks it without serving, as the script takes no `--check` (`19` D122).
  - *Two nodes.* One driver on the router's node starts the other node's instance
    through a command prefix; `record --host` binds an address the router reaches, and
    the cell is `real<k>/{prefill,decode}/` beside the deployment's `server.json`
    ([#1032](https://github.com/jgong5/ATOM/issues/1032)).

**Per command:**

- **`record`** runs at any TP and DP width, one record per DP rank. `run.json`'s `engine`
  entry holds the engine's bounds: the KV block count, block size and ladder,
  `max_num_seqs`, `max_num_batched_tokens` and `max_model_len`. Its `aiter_jit_builds`
  names each JIT compile, aiter's, FlyDSL's, Triton's or Inductor's, outside ATOM's
  per-start compile cache, that the server ran or began after `/health` first answered
  (`atom/compass/drive/aiter_jit.py`), and is absent when there was none. An optional
  `--store` names the store whose per-stack JIT cache library the server's start merges in
  and its stop writes back (`07` D106); without it `record` touches no library. `record` takes no memory
  readings; `measure memory` does. `--host` binds an address other than 127.0.0.1, one a
  router on another node reaches. Steps are timed unprofiled; op times come only from a
  separate profiled pass (`--profile-ops`, ops half), which splits a step and never prices
  one (`07` D42).
- **`trace steps`** takes `run`'s flags, the backend exactly one with no default, and
  publishes the steps its server served as one `shape_population` when it stops. It reads
  shapes only, so any traces may drive it, and the population records the traces it
  served. It needs no GPU device.
- **`measure steps`** replays the batches of its positional inputs, and with `--grid` runs
  the step grid's planner over the shapes of the `shape_population` keys, and the `record`
  directories, it names and measures the points the planner places (`17` D98).
  `--sessions A:B` filters any input; one of `--sample N --seed S` (stratified by step
  kind and rung, or by prefill token band) or `--sample all` draws from the replayed
  batches.
  The workload's request parameters join the key: the one set the inputs' requests
  were sent with, or `--sampling`'s, which each input's requests must match. A
  measurement is keyed by its batch view's digest, so a batch is measured once and a
  stopped invocation resumes; it records the batch's origin, the planner or a record and
  its traces. Its value is `07` D39's bench window, over `17` D98's repeats. `--gpu` names
  the TP width's cards or k times as many, which run k benches over its points into one
  store, each admitted by `07` D39's agreement check.
- **`measure memory`** starts the real engine with ATOM's arguments, reads the memory
  readings once the KV cache is allocated and the graphs are captured, publishes one
  `memory_readings` entry, and exits (`07` D38, Phase 2). `--beside` runs a command the
  start needs, such as the lmcache server an offload connector reaches, between the
  two GPU checks.
- **`fit`**: each backend owns its fit and states the label sources it takes. The step linear
  law and `fit host` take real records only (`09` D54); the step grid takes bench points for
  its grid and real records, bench replays or both for its residual (`17` D98, D100).
  `fit steps --backend step-grid` plans again over the `--grid` inputs and
  `--grid-definition` that `measure steps` planned over, reads each planned point's
  measurement by its batch view, and refuses naming each planned point not measured.
  Its `--sessions A:B` keeps the `--grid` lines `measure steps --sessions A:B` keeps.
  The step stub's coefficients are stated, not fitted, and `--backend step-stub` refuses. A fit copies
  its inputs' provenance into its output, the traces they came from included, and
  identical inputs and arguments give a bit-identical output. A grader refuses a backend
  fitted on the traces it grades (`08` D50).
- **`run`** records in `run.json` what grading reads: whether the step roofline was on,
  `what_if`, each what-if key the run sets (`23` D162), the refusals, the coverage check's result, and the
  backend's provenance, its fitted traces and profiled inputs included, with the
  assumption of each assumed `memory_readings` member an engine read.
  `python -m atom.compass.validate` decides from them whether a client run is gradeable:
  not when the run sets a what-if key, read an assumed `memory_readings` member, priced
  with a backend fitted on the traces it grades or on profiled inputs, ran the step grid or the
  op graph without a coverage check (`07` D118, bar 3), or refused a step of that client run
  (`08` D50.1). A backend fitted
  under another engine configuration refuses to run: that is a mismatch, not a reason.

**Deprecated, and removable.** The commands this topic first listed are deprecated; none
was built, and an entry asked for one refuses, naming where its work went.

| Deprecated | Where its work went |
|---|---|
| `compass plan` | Nowhere as one command (`07` D37). The step grid's planning and coverage check sit beside its backend (`17` D98, D99): `measure steps --grid` runs the planner over a `shape_population`, and `run --coverage` calls the check before the run starts |
| `compass validate` | Grading stays `python -m atom.compass.validate` (`08`), outside the CLI, and decides whether a run is gradeable from what `run.json` records; the analytical bound check is `python -m atom.compass.validate.bound` (`08` D50.2), and a projection `compass project` |
| `compass measure collectives` | `measure ops` (`07` D40) |
| `compass discover` | renamed `trace steps` |
| `compass trace`, alone | renamed `trace ops`; there is no bare `trace`, only `trace steps` and `trace ops` |

### What is deliberately NOT a flag

Audited, because an absent flag is a decision and should be a visible one:

| Not a flag | Why |
|---|---|
| a "simulate / real" mode switch | the runner has no modes (`02` D11). A server handed a run file **is** a simulation; `record` and `run` are two commands, not a mode. |
| output length, `ignore_eos` | already in the OpenAI request schema; duplicating them creates state that can disagree (`06` D28) |
| the simulated arrival timeline | per request, on the wire, not per run (`06` D28) |
| virtual-clock enable/disable | there is no simulated run without one. A switch would create an untested second configuration. |
| per-term memory overrides | a memory term comes from the machine spec or a `memory_readings` entry, where it is echoed and fingerprinted |
| a workload, the client's settings | no command but `advice`, which takes them from its space file (`19` D110), starts the client: a client started apart sends them, and grading reads which traces it served from the client run |
| acceptance rate for speculative decoding | **ATOM's own flag** — `--spec-decode-acceptance-length` / `--spec-decode-acceptance-rate` already exist (`14` D83) |
| thread-pool widths | ATOM's, per `05` D24 |
| the run file's lookaheads and bound | the bound is fixed in code (`atom/compass/drive/runfile.py::FIXED`); the hops come from the `host_laws` entry's `hops`, each a floor where no entry states it (`01`, Lookahead sources); a deployment's `router_s`, the router's hop, is the prefill side's, a host transport cost and no network's, which the law files state at an assumed 1.5 ms (`05` D25), and a router LP's `router_in_s` borrows `ipc_s`, since Atomesh logs no receipt to measure it from, or, where no entry states `router_s`, takes half the floor, the router's hop (`drive/runfile.py::deployment`); `run` always drives the API server, so there is no admission path to choose |
| the model's parameter count, the DP width | read from the model directory and from ATOM's arguments |
| the seconds an idle DP group's dummy step takes, its whole period, a DP member's wake | measured on a real run, so the laws of the side they price hold them, fitted from its records (`19` D122, #4380, #4341): no flag, and no variable, as D79 has no environment level |
| an encoding ingress in front of the router | the `host_laws` entry's `ingress` term, the prefill side's in a prefill-decode run, stated by `compass fit host --ingress FILE` from `compass fit ingress`'s fit of the ingress's stamps (`--form solo-quadratic` adds `per_byte2_s`, the encode's growth past its body's), or a law file's `host.ingress`, the term stating the form of prompt ids it was fitted behind (`ids`), a run whose ingress sends the other, by the ingress's own `ATOM_FRONT_IDS_B64`, refused as its run file is built; the run file's `ingress`, which the traffic LP prices on the HTTP channel (`atom/compass/ingress.py`); absent, no hop (#3720) |

---

## D81. Configuration is part of the artifact key

### Problem

Two runs of "the same" configuration that differ in an engine argument are not comparable,
and the difference is invisible after the fact.

### Decision

The **resolved** configuration — post-precedence, with every value tagged by the precedence level that
supplied it — is written into every run artifact and into every calibration artifact's
fingerprint (`07` D41, D43).

Which parts belong in a *key* rather than merely being recorded differs per artifact and is
already tabulated in `07` D41 — a `price_list` does not depend on `max_num_seqs`, a
`memory_readings` entry does. This decision adds only the rule that **nothing is
recorded by reference**: the artifact carries the values, not a path to a file that may
have changed.

Its converse holds for a run's configuration (`atom/compass/run/__init__.py::configuration`):
**a path the run read an input at is no part of it**, the input standing there by value or
by key, so one configuration reads as one at any path, a bundle's replay and the run it
was exported from included (`19` D122).

### Open issues

- Whether a backend flag should accept a per-leaf override for debugging. Useful, and a
  way to produce a number nobody can reproduce. Currently no.

---

## Decision log

| # | Decision | Date |
|---|---|---|
| D78 | Three homes. A setting is Compass's only if it would be meaningless in a real ATOM run — which keeps the surface small by construction. The machine's values live in its layers: a device datasheet, a `platform_readings` entry and a network file, the host's, the router's hop included, in host laws. The tokenizer and the HTTP intake are the `host_laws` entry's terms. | 2026-09-19; layers 2026-11-03 (#2716); tokenizer and intake 2026-11-03 ([#2309](https://github.com/jgong5/ATOM/issues/2309#issuecomment-6498578963)) |
| D79 | Precedence is CLI > artifact > **refuse**, with no environment level. No silent default for anything that changes a predicted number. The resolved configuration is echoed into every artifact. The run file `compass run` writes is its transport to ATOM, not a config file. | 2026-09-19; run file 2026-10-13 (#851); no environment level 2026-10-14 (#851) |
| D80 | A simulated serve is configured by `compass run`'s flags, handed to ATOM's server in a run file by `--compass-run`. One `compass` entry, the only way users reach Compass, with the toolchain's commands: `record`, `trace steps\|ops`, `measure steps\|ops\|memory\|device`, `fit steps\|ops\|host\|device`, `carry memory` and `run`, sharing ATOM's arguments after `--`, `--out` and `--store`, one step-record format, `run.json` and the GPU refusals, and `advice`, which takes a space file and OUT; no command but `advice` starts the client or takes a workload. One `record` or `run` serves one instance to any number of client runs, and a record splits per client run by its requests. `run` records what grading reads, and grading decides whether a run is gradeable, a step grid or op-level run only after its coverage check; `measure steps --gpu` runs k benches into one store once they agree; every run writes a per-request split and `report.html` when it ends, and a simulated run its Prometheus report beside it. `run` reads a law file's memory readings, assumed, when its store holds none; a shipped law and its readings load only at the tree their host key names, and its host laws predict the host they timed from any CPU. Where its store holds no readings entry at the run's platform, `run` composes a shipped law's platform from its committed copy. `run --export` and `deploy.sh export` write a calibration's bundle, the entries, files and command its run reads, and `--bundle` checks and replays it in place of the flags it holds (`19` D122). The commands first listed are deprecated and removable, each with where its work went; developers' quality tooling stays outside the CLI. Non-flags audited and recorded. | 2026-09-19; revised 2026-10-13 and 2026-10-14 (#851); backend flags named 2026-10-14 (#952); the step roofline setting made a switch 2026-10-15 (#1047); `trace ops` per shape, `op_measurement`, `fit ops` publishes a `price_list` only 2026-10-18 (#1489); several instances started by `scripts/compass/deploy.sh`, `run --join` and `record --host` 2026-10-19 (#1031); `run --check` 2026-10-28 (#2312); `measure device` and `fit device`, and the platform flags in place of `--machine` on the commands that price, 2026-11-03 (#2716); `record` times the served tokenizer and stamps the HTTP intake, which `fit host` fits, 2026-11-03 ([#2309](https://github.com/jgong5/ATOM/issues/2309#issuecomment-6498578963)); `advice`, `run --check` on a prefill or decode side and naming a step linear law's missing decode rungs, and the per-request split and `report.html` every run writes when it ends, 2026-11-13 ([#3355](https://github.com/jgong5/ATOM/issues/3355)); a simulated run's series and Prometheus report, 2026-11-16 ([#3584](https://github.com/jgong5/ATOM/issues/3584)); a law file's readings, the tree a shipped law loads at and the host it predicts 2026-11-10 ([#2899](https://github.com/jgong5/ATOM/issues/2899)); a shipped law's platform readings committed 2026-11-17 ([#3121](https://github.com/jgong5/ATOM/issues/3121)); `measure steps` on several benches, and an op-level run graded only after its coverage check, 2026-11-19 ([#2678](https://github.com/jgong5/ATOM/issues/2678)); `run --mooncake-store` 2026-11-19 ([#3762](https://github.com/jgong5/ATOM/issues/3762)); `run --export`, `deploy.sh export` and `--bundle` 2026-12-01 ([#4334](https://github.com/jgong5/ATOM/issues/4334)); a side's laws under its instances' variables, and `--bundle`'s check failing where export refuses, the same day ([#4358](https://github.com/jgong5/ATOM/issues/4358)); `run` and `trace steps` take a fit's `--out` for the key it published 2026-12-10 ([#4614](https://github.com/jgong5/ATOM/issues/4614)); `fit steps` takes `measure steps`' `--out` for its batches' keys, and `measure steps` its inputs' request parameters, the same day ([#4616](https://github.com/jgong5/ATOM/issues/4616)); `carry memory` writes a `measure memory` entry into a law file, the same day ([#4618](https://github.com/jgong5/ATOM/issues/4618)) |
| D81 | The resolved configuration is part of every artifact, by value and never by reference; a path a run read an input at is no part of the run's configuration. | 2026-09-19; the path 2026-12-01 ([#4334](https://github.com/jgong5/ATOM/issues/4334)) |

---

## TODO register

This topic's items only. The consolidated register across all topics, with the
load-bearing assumptions and their check plans, is [`12_open_items.md`](12_open_items.md).

| # | Item | Why deferred |
|---|---|---|
| ~~T57~~ | ~~Generate the `ATOM_COMPASS_*` environment twins from the flag table rather than hand-writing them~~ — retired 2026-10-14 on #851: there is no environment level (D79) | mechanical; needs the flag table to be final first |
| T58 | Decide whether a per-leaf backend override is worth the reproducibility cost | no demand yet |
| ~~T96~~ | ~~Reconcile D79 and D80 with the run file the code selects a backend by (`--compass-run`, `atom/compass/run/__init__.py::runner`): D79 rejects a Compass config file, the code reads one (`17` D103)~~ — settled 2026-10-13 on #851: `compass run` takes flags only, and the run file is its internal transport (D79, D80) | needs an owner choice between describing the run file here and moving selection to flags |
| ~~T99~~ | ~~A simulated server outlives its client (D80): `01` D3 ends a run when no essential work is left, and must end a client run there instead, the clock then waiting for the next client~~ — settled 2026-10-14 on #966: `01` D3, Client runs | needs a change to `01` D3, not yet designed |
| T107 | Key shipped laws and their readings for a user on another tree, whose run refuses them (D80) | left for after v1 by [#2899](https://github.com/jgong5/ATOM/issues/2899): another tree needs keys of its own |
