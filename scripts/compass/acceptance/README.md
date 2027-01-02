# Compass acceptance scripts

Each script but `engine_tests.sh` checks one acceptance item of the engine-neutral refactor
([topic 20](../../../atom/compass/design/20_engine_neutral_refactor.md#d135-the-acceptance-scripts)).
Each ends with one line, exiting with the code that line prints.

## `mvp_env.sh vllm|sglang`

```
scripts/compass/acceptance/mvp_env.sh vllm
MVP_CONTAINER=my_sglang scripts/compass/acceptance/mvp_env.sh sglang
```

Prints `MVP_ENV_RC=<rc> CONTAINER=<name>`.

Run it on a docker host with git and access to github.com and PyPI. It starts the
engine's ROCm image, pinned by digest, detached and with no GPU device, as the
container `MVP_CONTAINER` names (default `compass_mvp_<engine>`), with the tree
mounted at its own path, leaving no file there owned by the container's root. Into the engine's Python it installs `compass` and
`compass_harness` editable from the tree, and the aiperf `compass_harness` pins.
No package the image ships changes version: these three go in without their
dependencies, since aiperf pins older releases than the images ship (and vLLM's
Python 3.14 is past aiperf's range), and each requirement of the three still
missing is then installed at the versions its distribution declares,
constrained to the image's `pip list`. The `compass` package's distribution is
`compass-sim`, since PyPI's `compass` is an unrelated project. It ends with `import compass, compass_harness` in the
container.

When `jgong5/<engine>` has a branch `compass`, the Python files that branch
changes since the engine's release tag are copied over the installed engine
package, so a framework change reaches the MVP runs. A change under the fork's
root `test/` (SGLang) or `tests/` (vLLM) is skipped. Any other change on the
branch (a file that is not Python, outside the package, or deleted) stops the
script before a container starts, naming the file. Without the branch the
engine is the image's own.

SGLang's container sets `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`, so every
start in it keeps the prefix cache in Python. SGLang's default is Rust, and in this
image a start gives that toolchain's download 10 s, then serves from Python. A later
start that finds it half installed can fail.

A container of that name already present is refused; remove it yourself to
start again. `MVP_RUN_ARGS`, a word list, is added to its `docker run`
(`mvp_compare.sh` passes the GPUs there).

## `mvp.sh vllm|sglang tp1|tp2|dp2`

```
MODEL=<Qwen3-8B dir> TRACES=<traces.jsonl> scripts/compass/acceptance/mvp.sh vllm tp1
MVP_CONTAINER=my_sglang MODEL=... TRACES=... scripts/compass/acceptance/mvp.sh sglang dp2
```

Prints `MVP_RC=<rc> DIGESTS_EQUAL=<0/1> UNHOOKED_TIME_READS=<n>`.

Run it on the docker host. It works in the engine's container, `MVP_CONTAINER`
(default `compass_mvp_<engine>`), which `mvp_env.sh` makes when it is absent;
one already present must import `compass` and `compass_harness` from this tree. First it scans the
engine's installed package with `compass.tools.clock_scan` (into
`clock_scan.txt`; `UNHOOKED_TIME_READS` is its count, `?` when the scan did not
finish). Then it serves Qwen3-8B at the width the second argument names, on the
adapter's simulated worker with no GPU, twice: each time the run's authority
(`python -m compass.tools.authority`), the server, and aiperf under
compass-harness, at concurrency 1 with every trajectory starting at its first
turn, as `roofline_nogpu.sh` drives ATOM. The run is one client run, so every
process leaves at its end, once the step table is written. `DIGESTS_EQUAL` is 1
when both runs wrote the same step table, by sha256. A run in which aiperf cancelled
a request the server never answered fails, with aiperf's counts.

The run file is `roofline_nogpu.sh`'s (`roofline_nogpu/mi308x.json`), for the
engine and with `on_refusal` `abort`, since neither adapter writes a run summary
to mark a refused step in. It carries the readings measured on the engine, one file
a width: `mvp_sglang/`, which `pd` servers share, or `mvp_vllm/`, with one more a
width of a `pd` server and one a `default` start. They are stated at the run's
machine; readings measured on another device are refused. A server
takes a context of 262144 tokens, past Qwen3-8B's 40960, so no turn of a trace
is refused.

`MODEL` is Qwen3-8B's directory; its files but the weights are copied into the
container. Both engines' readings are of one `config.json`, which
`compass/engines/vllm/README.md` says how to make; another is refused by `model`.
`TRACES` is cc-traces-256k's `traces.jsonl`. `SESSIONS` (default
1) and `DURATION_S` (default 60) are aiperf's as in `roofline_nogpu.sh`;
`WAIT_S` (default 600) is how long a server has to start, aiperf has past
`DURATION_S`, and each process has to leave once aiperf has. `OUT` (default a new temporary directory) gets
`clock_scan.txt` and each run's directory, `run1` and `run2`, with its run
file, logs, aiperf's artifacts and step table.

vLLM serves `tp1`, `tp2` and `dp2` with `--enforce-eager
--no-enable-extensible-kv-cache`. `mvp.sh vllm default` serves at TP1 with neither,
as vLLM starts by default, `default_tp2` at TP2 and `default_dp2` at DP2: vLLM then
captures graphs, and sizes its extensible KV cache after warmup. Both runs'
`server.log` states the KV cache size vLLM settles on.
`mvp_compare.sh` takes these too. A `pd` pair takes none of them.

`LAWS`, for `tp1` and for vLLM's `tp2`, `dp2` and `pd tp1`, is a directory with a step law and a host law,
`step_linear.json` and `host.json`, as `<engine>_laws.sh` leaves them (`pd`: in `prefill` and `decode`). The run then prices
the steps by them instead of by the roofline. The run file states the digest of the
container's image, and a law fitted in another image or on other server flags is refused. The
tokenizer costs what the `tokenizer` term of `host.json` states, and a law without one is refused.
A run under them serves more loads after aiperf's, whose requests are in `streams.jsonl`:

- for SGLang, closed loops of 1, 8 and 32 streams, each prompt of 1,000 tokens;
- for both engines, 16 unequal streams of 16 requests. Each prompt has 200 to 3,000 tokens of its
  own, and 32 of the 256, at drawn places, put them behind one of 8 cached texts of 12,000 to 72,000
  tokens. `loops.log` prints the share of decode steps whose longest context is past 2 and past 4
  times the mean;
- for vLLM, last, one request of 140,000 tokens, past where its decode leaves the paged kernel.

### `mvp.sh vllm|sglang pd [tp1|tp2|dp2|dp1dp2]`

```
ATOMESH=<atomesh> MODEL=... TRACES=... scripts/compass/acceptance/mvp.sh vllm pd
ATOMESH=<atomesh> MODEL=... TRACES=... scripts/compass/acceptance/mvp.sh sglang pd dp1dp2
```

The same check of a prefill and a decode server behind atomesh. The third
argument is the width of both servers; `dp1dp2` is a DP1 prefill with a DP2
decode. Without it the four run in turn, each into `OUT/<layout>` and with its
own `MVP_RC` line, and the script exits 0 only when all four do. A layout exits
1 when `DIGESTS_EQUAL` is 0 or `UNHOOKED_TIME_READS` is not 0. vLLM's pair
moves its KV over MoRI-IO in read mode, the one vLLM flow Compass simulates.
The router runs as a process of the simulation, and its hop times in the run
file are stated, not measured. A process that leaves before the pair is up fails
the run, which names it (`prefill`, `decode`, `router` or `authority`) and its
exit code. So do a failed aiperf, a router that leaves before aiperf does, and a
server or authority that fails or is still up `WAIT_S` after aiperf.

`ATOMESH` is an atomesh executable on the docker host that links no Python, so
that it starts in both engines' images. The script copies it into the container,
and refuses one that does not start there, was not built from a clean commit
(`atomesh --version-verbose`, kept as `atomesh_version.txt`), or whose router
source is not this tree's. That last check diffs the tree against the commit, so
`pd` needs the tree to be a git checkout that holds it.

To make one, build the atomesh wheel and take the executable out of it, with
the `BUILD_IMAGE`, `RUST_VERSION`, `MATURIN_VERSION` and `MANYLINUX` that
`.github/workflows/atomesh-release.yaml` sets:

```
export ATOMESH_VERSION=0.0.1.dev0 ATOMESH_COMMIT=$(git rev-parse HEAD)
docker run --rm --ulimit nofile=65536:65536 -e ATOMESH_VERSION -e ATOMESH_COMMIT \
  -e BUILD_IMAGE -e RUST_VERSION -e MATURIN_VERSION -e MANYLINUX \
  -v "$PWD:/src:ro" -v "$PWD/.github/scripts/atomesh_release:/scripts:ro" -v <dir>:/out \
  "$BUILD_IMAGE" bash /scripts/build_wheel.sh
unzip <dir>/*.whl -d <dir>/whl && chmod +x <dir>/whl/atomesh-*.data/scripts/atomesh
```

## `mvp_compare.sh vllm|sglang tp1|tp2|dp2`

```
GPUS=0 MODEL=<Qwen3-8B dir> TRACES=<traces.jsonl> scripts/compass/acceptance/mvp_compare.sh vllm tp1
GPUS=2,3 MVP_CONTAINER=my_sglang MODEL=... TRACES=... scripts/compass/acceptance/mvp_compare.sh sglang dp2
```

Prints a table of TTFT p90, TPOT p90, request throughput and output token
throughput, simulated beside real, then `MVP_COMPARE_RC=<rc>`. No threshold without `LAWS`.

Run it on the docker host of an MI308X node. It first runs `mvp.sh` with the
same arguments; its `run1` is the simulated side. Then it serves Qwen3-8B for
real on the GPUs `GPUS` names (`HIP_VISIBLE_DEVICES`, as many as the width)
in `MVP_GPU_CONTAINER` (default `<MVP_CONTAINER>_gpu`), which `mvp_env.sh`
makes when it is absent, with the GPUs and `MODEL` mounted. `compass` and
`compass_harness` are uninstalled from it, so neither the engine nor aiperf
loads them and aiperf runs on the wall clock. The serve takes `mvp.sh`'s engine
flags and the same traces, and aiperf takes `mvp.sh`'s arguments, so the two
sides differ only in the worker, the clock and the real server's warm-up. Both send the
same prompts and session ids (`_lib.sh`'s `COMPASS_REAL_AIPERF`). The metrics are the ones
`compass.tools.validate.runs` grades; a stat missing from either export, or a
failed request on either side, fails the run.

Before aiperf starts, the real server is warmed. vLLM's takes its pair's prompts and
check, below; past 131072 tokens of context its decode still builds a kernel in a
measured request. SGLang's is warmed in passes.
A pass sends three short prompts, two of them the same, and one of over 8192 tokens,
each once per DP rank. They build SGLang's attention kernels (about two minutes in a
new container) and the Triton kernels that copy KV slot indices, and load the kernel
that copies the inputs of a prefill past 8192 tokens and the PyTorch kernels that
sample with `top_k` and `top_p`: sort, clamp, min, max, bitwise and scatter. Passes
repeat until the server's log shows, for each DP rank, a prefill of over 8192 new
tokens, one of a single new token (a repeated prompt), and copies that start at an
even and at an odd place of its list of free KV slots. After 20 passes without them
the run fails.

For SGLang, alone or as a pair, the script first builds the Triton kernels that copy a
prefill's inputs, before the real servers start, which then load them from the disk
cache. SGLang needs one for each kind of token count, batch size and KV slot offset, and
which ones the prompts above meet depends on how requests batch. A failed build fails
the run and leaves its output in `real/small_copy.log`.

`MODEL` is Qwen3-8B's directory with its weights. Its `config.json` must state
a rope that covers the servers' 262144 tokens, such as YaRN at factor 8 over
32768 positions (`"rope_scaling": {"rope_type": "yarn", "factor": 8.0,
"original_max_position_embeddings": 32768}`, Qwen's long-context recipe); the
script refuses one that does not. Both sides read that file. Without it, a real
vLLM forward past 40960 positions faults the GPU. `TRACES`, `SESSIONS`,
`DURATION_S` and `WAIT_S` are `mvp.sh`'s. `OUT` (default a new temporary
directory) gets `sim`, `mvp.sh`'s output, and `real`, the real run's directory
with its logs and aiperf's artifacts.

Under `mvp.sh`'s `LAWS` the table states each metric's error and the
script exits 3 where one is past its bar, 10%. Before either run it reads the real serve's
card with the host's rocm-smi. It stops, naming `ptl`, where the card's PTL state is not the
step law's. It prints a warning naming both nodes where the laws were recorded on another
node or card, since the errors then hold the two cards' difference. The real server gets one
more request on each DP rank after the load, because vLLM logs a step only once a later one has run.

Under `LAWS`, SGLang's table states those errors for the conversation and for each of `mvp.sh`'s
closed loops, which the real server runs once uncounted before aiperf too. `SIM`, the `sim` of
an earlier run under the same laws and load, is compared instead of a new one.
vLLM's table states them for the conversation and the unequal streams.

### `mvp_compare.sh vllm|sglang pd [tp1|tp2|dp2|dp1dp2]`

```
GPUS=0,1,2,3 ATOMESH=<atomesh> MODEL=... TRACES=... scripts/compass/acceptance/mvp_compare.sh vllm pd
GPUS=0,1,2 ATOMESH=<atomesh> MODEL=... TRACES=... scripts/compass/acceptance/mvp_compare.sh sglang pd dp1dp2
```

The same comparison of `mvp.sh`'s prefill and decode servers behind atomesh.
Without the third argument the four layouts run in turn, each into
`OUT/<layout>` and with its own table and `MVP_COMPARE_RC` line, and the script
exits 0 only when all four do. The real servers take `mvp.sh`'s flags for the
layout without the simulated worker, and the real vLLM pair moves its KV by
MoRI-IO's RDMA read, or under `LAWS` by its xGMI backend: RDMA is not compared there. SGLang's decode servers, simulated and real, take
`--mem-fraction-static 0.75`: the default KV pool leaves an MI308X too little
memory to start at TP2.

`GPUS` names prefill's GPUs, then decode's: two for `tp1`, three for `dp1dp2`,
four for `tp2`, `dp2` or all four layouts. The two servers share none, and GPUs
past a layout's count stay idle. `ATOMESH` is `mvp.sh`'s.

The real pair's container is `<MVP_CONTAINER>_pd_gpu`, apart from the one of
the other configs since it also takes the host's network and IPC,
`/dev/infiniband`, `IPC_LOCK` and unlimited locked memory. One already present
is reused as it is: remove it after a change to `MVP_RUN_ARGS` or to the
engine's `compass` branch.

The real pair of either engine is warmed before aiperf starts, so that no kernel is
built in a measured request. The passes go through atomesh, each prompt once per DP
rank of the server that has more, and end by the engine's own check, or fail the
run after 20:

- SGLang's pair takes the prompts above, and the check above reads the prefill
  server's log. Nothing checks which decode rank took a prompt.
- vLLM's pair takes the three short prompts and one for each kernel its attention
  builds by context length. On both servers, each DP rank's count of prompt tokens
  must grow in one pass by the length of all the prompts together. The count names
  no prompt: a rank that missed some and took others of the same total length twice
  passes.

No chat prompt starts with a warm-up prompt, so none is a prefix hit of one.

A server or router that leaves before the pair is up fails the run, which names
it and its exit code. One that hangs, as vLLM does on a port already taken,
fails it after `WAIT_S`, named too.

**What a host needs to serve** goes in two word lists, which every config takes:

- `MVP_RUN_ARGS`, added to `docker run` when a container is made, such as
  the mount of a NIC's user-space driver or an environment variable;
- `MVP_SERVER_ARGS`, added to the real servers' flags alone, after the script's
  own.

For example, some NICs register no memory region that spans two of the GPU's
allocation blocks, and split a transfer only when told to. There a vLLM pair
needs a KV pool that fits one block, and MoRI-IO's chunking:

```
export MVP_RUN_ARGS="-v <driver file>:<driver file>:ro -v <driver library>:<its path in the image>:ro \
  -e MORI_IO_ENABLE_CHUNKING=1 -e MORI_IO_CHUNK_BYTES=8192 -e MORI_IO_MAX_CHUNKS=4096 \
  -e PYTORCH_ALLOC_CONF=roundup_power2_divisions:2"
export MVP_SERVER_ARGS="--kv-cache-memory-bytes 17179869184 --max-model-len 114688"
```

The simulated pair refuses `mvp.sh`'s readings under that `PYTORCH_ALLOC_CONF`, so make
its container by `mvp_env.sh vllm` before the exports.

The simulated pair keeps `mvp.sh`'s KV pool and context whatever
`MVP_SERVER_ARGS` says. That is a fair comparison only while the load fits both
pools: at the default `SESSIONS` and `DURATION_S` the requests take about 89
thousand tokens together, and the 16 GiB above hold 116 thousand at TP1.

The real SGLang pair needs neither list. It moves its KV by Mooncake, which
copies between two GPUs of one host by HIP and sends the small host buffers by
TCP; each server's log says `HIP transport installed for intra-node GPU P2P`.
Where Mooncake finds a NIC it takes RDMA for the host buffers, and some NICs'
drivers refuse its queue pairs: leave such a driver out of `MVP_RUN_ARGS` for
SGLang, and the log says `Found 0 HCAs`. Should the HIP copies fail,
`MVP_RUN_ARGS="-e MC_FORCE_TCP=1"` sends everything by TCP.

By default those copies wait for the prompt steps the prefill server has queued, a fault of Mooncake's that the
simulated pair does not have ([#7131](https://github.com/jgong5/ATOM/issues/7131)). Compare a pair under load with
`MVP_RUN_ARGS="-e MC_HIP_NUM_STREAMS=1"`, which took the wait away in both serves run so.

At `dp2` the real SGLang prefill server needs a fix that v1.0.0 lacks and v1.0.1
has: without it, the requests its second DP rank takes fail with HTTP 500.
`mvp_env.sh` installs it from the `compass` branch of `jgong5/sglang`, so a container
made before that branch had it must be removed and made again. The other three
layouts do not need it. At `dp1dp2` the prefill server also sees decode's GPUs,
after its own, and uses only its own: HIP lets a process open the second GPU's KV
pool only when it sees two GPUs.

### `sglang_laws.py grade SIM REAL REAL REAL...`

```
PYTHONPATH=. python3 scripts/compass/acceptance/sglang_laws.py grade <OUT>/sim/run1 <OUT1>/real <OUT2>/real <OUT3>/real
```

Grades one simulated run's closed loops against three or more real serves of either engine, for a load on which
two real serves can differ by more than the bar. Each argument is a run's directory of `mvp_compare.sh`, of which
it reads `streams.jsonl` alone. It needs no card, so stored serves can be graded again under later laws. Start the
server anew for each serve: repeats back to back can agree and all be off.

The verdicts are [`compass validate`'s](../../../compass/tools/validate/runs.py), on `mvp_compare.sh`'s metrics, with
its bar of 10%. `ungradeable`, where the serves differ by more than that, is neither met nor missed.

Exits 3 where a metric is `outside`, else 4 where one is `ungradeable`, else 0.

## `vllm_laws.sh [tp1|tp2|dp2|pd] [record|operators|fit|tokenizer|compare|split]...`

```
GPUS=5 OUT=<directory> DURATION_S=87 MODEL=<Qwen3-8B dir> TRACES=<traces.jsonl> \
  scripts/compass/acceptance/vllm_laws.sh
```

Prints each stage's output, then `VLLM_LAWS_RC=<rc>`: 0, 3 where a metric is past
`mvp_compare.sh`'s bar, or the code of the stage that failed.

Run it on the docker host of an MI308X node, with the host's ROCm at `/opt/rocm`. It fits
vLLM's step law and host law at the layout, `tp1` where none is named, on the cards `GPUS`
names, and compares a run they price with a real serve on them. `pd` takes `mvp.sh`'s
`ATOMESH` and fits a pair of laws for each server. `OUT` gets each stage's result and log, and a stage
named alone reads the earlier ones' there:

- `record` serves Qwen3-8B on `mvp_compare.sh`'s flags under vLLM's recorder
  (`compass/engines/vllm/README.md`), warms it as `mvp_compare.sh` does, and sends the load
  at the head of `vllm_laws.py`: sessions of two turns at each concurrency, single
  completions, batches of long and short contexts, prompts under 512 tokens beside 8 to 15
  requests that decode, 120 calls of 2 to 6 longer prompts at once beside 1 to 12, and 80
  prompts of 256 to 3,072 new tokens, each alone behind 25,000 or more cached (#7124). `pd` gets
  none of the last three, but 120 calls of 1 to 12 prompts at once with no cached text, each call
  2,000 to 16,000 tokens split unevenly. Each `dp2` rank gets all but those. It does so once for
  each seed of `SEEDS` (`6588 7588`), and with `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`:
  two long steps in a row can pass a real serve's 300 s;
- `operators` times a layer's matrix products at each row count, and a decode step's, alone
  on the card, in 65 minutes;
- `fit` fits both laws once on all the recordings into `OUT/laws`, and prints their held-out
  errors and the check of a step's elapsed time. It keeps every timed step, those vLLM's defect
  #6924 slows too, and they pull the law for the others (`compass/engines/vllm/README.md`);
- `tokenizer` times the model's tokenizer on this host's CPUs and states it as the `tokenizer`
  term of `OUT/laws/host.json`, which `mvp.sh` carries into the run file: an encode, a whole
  decode and the hash of a prompt's blocks, of the size the law's key states, by their tokens,
  and a streamed answer's detokenization per token. Each call is alone, an encode or a whole
  decode on vLLM's own pool of tokenizer copies. The text is the one aiperf makes cc-traces'
  prompts of, and for an encode also random words, as `pd` sends: a token of theirs has twice the
  characters, and both texts together tell the characters' time from the tokens'. It prints the
  term's error at each length from 500 to 216,000 tokens, and for an encode on each text. It then states
  [`http_intake`](../../../compass/engines/vllm/README.md#request-intake). Run it
  again after `fit`, which writes `OUT/laws` anew;
- `compare` runs `mvp_compare.sh vllm` at the layout under them into `OUT/compare`, and samples the
  card beside its real serve into `OUT/card.json`, and the host into `OUT/host.jsonl`;
- `split` divides the seconds between the two sides, over the turns both finished, into time
  inside the steps both ran, different batches and time outside steps, for TTFT and for
  decode. For each load behind the conversation it prints both sides' steps and seconds by
  kind of step. It states the errors of the loads no bar holds, the card's and the host's state
  over the graded ones, and when KFD stopped the card's queues.

No other process may use the card from the first stage to the last, and its PTL state,
partitions and power cap must stay as they are: `OUT/record-<seed>/node.json` and `OUT/card.json`
state them for the two serves. `vllm_laws.sh` changes none of them.

Every 50 ms the host's state is read beside the recorded serve, the tokenizer's calls and the real
serve, at 3 to 4% of one CPU: how many CPUs are busy, and the clock and NUMA node of the CPU the engine
core runs on, with its sibling thread's busy time. A reading of more than 30 busy CPUs is a burst.
The host law leaves out each free step that met one, `record` warns where bursts take over 3% of the
serve, and `split` prints the real serve's. The laws hold for the state they were recorded in.

`record` of either engine fails as it stops, and writes no `node.json`, where the CPUs an engine core,
a scheduler or a worker may run on are not those it stated at its start: something on the host, such
as `numad`, moved it. A move before that statement, or away and back since, is not seen.
In what `fit` prints, a `numa_nodes` of two nodes in a record's host state, beside stated CPUs of one
in `node`'s `processes`, is such a move; at `dp2` and `pd` the node read may be another scheduler's.
`fit` prints neither for recordings it refuses to pool: fit one of them alone to see them.
`MVP_RUN_ARGS=--cpuset-cpus=<one node's CPUs>`, set before `<MVP_CONTAINER>_rec` is made, starts every
recording on the same CPUs, as the option did for the pair's recordings below.

The recorded serve, the operators and the fit run in `<MVP_CONTAINER>_rec`, which
`mvp_env.sh` makes when it is absent. `MODEL`, `TRACES`, `DURATION_S`, `WAIT_S`,
`MVP_CONTAINER` and `MVP_RUN_ARGS` are `mvp_compare.sh`'s. Give `DURATION_S` a value at which
both sides are inside the same turn, for percentiles over different turns do not compare. A
turn still running 30 s later is cancelled, and the run fails.

**The 10% bar is met on hjbog-srdc-21**, an MI308X node with two Xeon Platinum 8480C, by each of three
valid serves at `2ae4651819`, against one simulated run. The laws are fitted on the recordings of seeds 6588 and
7588; those and the serves are of card `0001:82:00.0`, PTL disabled. The errors of serves 1, 2 and 4, simulated again
on the laws of the next table:

| Load | TTFT p90 | TPOT p90 | Requests/s and output tokens/s |
|---|---|---|---|
| the conversation, 7 turns | +3.9%, +3.8%, +3.9% | +5.6%, +3.2%, +4.7% | -3.7%, -3.0%, -3.2% |
| 16 unequal streams, 256 requests | +3.2% each | +2.7%, +2.8%, +2.8% | +3.4%, +3.3%, +3.4% |

The split of serve 1 and serve 3's errors below are under older laws, with the products
[#6293](https://github.com/jgong5/ATOM/issues/6293) timed.

- **The unequal streams** alone have decodes of more than one row: 89% of the real ones have a longest
  context past 2 times the mean, 80% past 4. In serve 1, decodes with a longest context past 32,768 tokens
  are priced 2.9% low, 2.6 s, other decodes within 3.3%, prompts under 512 new tokens beside 8 or more
  one-token requests 8.5% high, 2.6 s, and other prompts 0.9%. Two steps of several long prompts are 66%
  low, 17.0 s: the recordings hold too few of them. The laws before these
  ([#6626](https://github.com/jgong5/ATOM/issues/6626)) gave +9.3%, +0.9% and +5.5%, where errors
  offset: TPOT p90's move to +2.4% is accepted.
- **Past 131,072 tokens the laws are wrong.** No bar holds the one request of 140,000 tokens. Its TTFT is
  1.5% low, but each decode takes 501 ms and is priced at 19: vLLM leaves its own attention kernel there,
  and no recording holds such a step ([#6877](https://github.com/jgong5/ATOM/issues/6877)). `mvp.sh`
  prints the server's warning of it, `compass step priced far too low`, on stderr.
- **`k` is 16 for decodes and for prompts**, held out 3.0% and 12.9% off at p90 (13.0% and 82.3% at 1).
  A prompt step has both columns of its longest cached text, with `at_once` at 256.
- **Recordings:** #6315's is left out. Its one-request decodes take 19.30 ms at the median, those of seeds
  6588 and 7588 18.27 and 18.53, and those of serves without a recorder 18.1 to 18.3. So the recorder slows
  no step: that one start was slower, for an unknown cause ([#6768](https://github.com/jgong5/ATOM/issues/6768)).
- **Host state:** the laws hold for the core's CPU at 2,900 MHz and about 2 of 224 CPUs busy. A finished serve is void,
  decided before its errors are read, for its CPU's median clock outside 2,850 to 2,950 MHz, bursts in over 3% of it
  (recordings: 1.5%, 1.8%), a process not ours on the card, or a stop of the card's queues by KFD from the first request
  of the uncounted loops to the last answer. A stop before the first loop voids nothing; `card.json` lists every stop.
- **Starts:** four, each in a pause between another job's bursts, never by a result. Serve 3 is void, for 95 ms of
  KFD stop in its uncounted loops. Its errors: +2.4%, +5.4%, -3.2%, and unequal +3.2%, +2.4%, +3.5%.
- **On another node the bar can still be missed.** Nine serves on a second node of the same CPU and card
  read -9.4% to +10.2% on TPOT p90 against #6315's laws. The one past the bar is the quietest of them.
- **What is left on the conversation's TPOT p90:** the laws price a one-request step's launch at 19.3 ms,
  where the valid serves' median step is 18.1 to 18.3 ms.
- Outside steps, `W_post` (0.13 ms a step), `W_loop` (0.06 ms) and the prompt's block hash (13 ms at
  72,000 tokens) are charged, none fitted to a serve above.
- Not modelled: another job's bursts on the host's CPUs, 66 to 82 ms on one turn, seen in one serve
  and inferred in two others, and a prompt's text in the other NUMA node's memory, 16 to 25 ms a turn.

**On cards `0001:a6:00.0` and `0001:ca:00.0` TP2 and the pair meet the bar**, each in one valid serve. DP2 meets it
on the conversation, in each of three valid serves, and its unequal streams are neither met nor missed.
The simulated runs state `http_intake`. The serves of TP2 and DP2, and TP1's above, had a client
that built each body just before its send, so a burst's last request left up to 19 ms after its first. It now builds them
all first, as in the pair's serve.

- **Order of a burst:** at TP1, TP2 and DP2 the simulated server takes a burst in as a real one does: as sent, but for a
  body of three reads or more, over 131,072 bytes, which later ones can pass
  ([#7034](https://github.com/jgong5/ATOM/issues/7034)). This swaps the first requests of the seventh and eighth unequal
  streams. At TP1 and TP2 the swap moves no figure, since one scheduler takes both in one batch. The pair's servers
  do the same, since its router opens a connection for each request its idle ones cannot take
  ([#7060](https://github.com/jgong5/ATOM/issues/7060)). In a stamped serve the real one took the twelve
  prompts of its second step in by another order, which moves no figure: one scheduler takes them in one batch.
- **Laws of the table below:** fitted on recordings of seeds 6588 and 7588 on these cards, with the matrix products
  of a decode step timed on weights of its own for each layer
  ([#6962](https://github.com/jgong5/ATOM/issues/6962)), a decode's launch priced by
  the product its tokens take ([#6941](https://github.com/jgong5/ATOM/issues/6941)), a constant and slopes for each
  request count of decodes ([#7095](https://github.com/jgong5/ATOM/issues/7095)), and both columns of the longest cached text
  ([#7124](https://github.com/jgong5/ATOM/issues/7124)). TP2's and DP2's laws are also
  fitted on 42 timed steps a layout of a short prompt behind a long cached text, the last part of `record`'s load, sent in
  starts of their own. TP1's were on another card, so its laws leave them out.
  Only the pair's recordings hold its calls of prompts without cached text.
- **DP2's unequal streams have no verdict.** Its three valid serves, of one load and the same order, differ by more than
  10% on each graded metric, output tokens/s as requests/s. The router gives a request to the rank with the fewest in
  flight and breaks a tie in turn, so one swap moves every later request. No load shows yet whether DP2's prices hold
  where its two ranks share one ([#7141](https://github.com/jgong5/ATOM/issues/7141)). A price may be off: TTFT p90 is
  below all three serves, and p75 is 12% to 17% low where they agree.

  | `sglang_laws.py grade` | Serves 1, 2, 3 | They differ by | Simulated, and its errors | Verdict |
  |---|---|---|---|---|
  | TTFT p90, ms | 2408, 4877, 1752 | 178% | 1386: -42.4%, -71.6%, -20.9% | `ungradeable` |
  | TPOT p90, ms | 87.9, 98.7, 74.8 | 32% | 74.7: -15.1%, -24.4%, -0.1% | `ungradeable` |
  | Requests/s | 0.696, 0.665, 0.861 | 30% | 0.658: -5.5%, -1.0%, -23.6% | `ungradeable` |
- **The pair's unequal streams** have a TTFT p90 of -0.2% with each of three valid timings of `tokenizer`, and no figure of
  the pair moves by more than 0.6 points between those. Both sides run the streams' first burst in the same steps
  ([#7097](https://github.com/jgong5/ATOM/issues/7097)). The law prices its step of twelve prompts, 8,526 tokens, at 745 ms
  where the real one took 706 ms, and the next, one prompt of 2,449, at 258 where it took 247.
  Prompts without cached text, 2,000 to 10,000 tokens a step, are held out 1.3% off at the median and 4.1% at p90.
- **The pair's law is wrong for short prompts behind cached text**, 512 new tokens at most: held out 6.6% off at the
  median and 34.1% at p90, over 233 steps. Behind more than 4,096 tokens it is 98% high at the median for 1 to 8 new
  tokens and 17% low for 33 to 64. The cause is unknown ([#7178](https://github.com/jgong5/ATOM/issues/7178)). By the step's
  longest cached text:

  | Cached tokens | Steps | Median error | p90 |
  |---|---|---|---|
  | to 4,096 | 128 | 4.9% | 9.3% |
  | 4,097 to 32,768 | 76 | 16.9% | 38.3% |
  | past 32,768 | 29 | 32.3% | 123.4% |
- **The pair's `http_intake`** is of 72 lone calls and 448 in bursts on each server. Over the three timings its constant
  is 1.05 to 1.10 ms and its rate 6.6 to 6.8 ns a byte of text.
- **A KV read of the pair** is priced too short ([#6961](https://github.com/jgong5/ATOM/issues/6961)). Its part in these errors
  is not measured.

| The conversation, then the unequal streams | TTFT p90 | TPOT p90 | Requests/s |
|---|---|---|---|
| TP2 | +1.5%, +2.4% | +2.6%, +2.5% | -2.5%, +2.7% |
| DP2, by serve | -1.4%, -1.3%, -1.3%, `ungradeable` | -0.8%, +3.3%, +4.7%, `ungradeable` | +0.9%, +0.0%, -0.2%, `ungradeable` |
| prefill-decode ([#7140](https://github.com/jgong5/ATOM/issues/7140)) | +2.6%, -0.2% | +1.1%, +0.1% | -1.5%, -2.0% |

## `sglang_laws.sh [tp1|tp2|dp2|pd] [record|operators|fit|tokenizer|compare|stamped|split]...`

```
GPUS=0 OUT=<directory> DURATION_S=130 MODEL=<Qwen3-8B dir> TRACES=<traces.jsonl> \
  scripts/compass/acceptance/sglang_laws.sh
```

`vllm_laws.sh` for SGLang: the same layouts, cards, container, inputs and exit code, with
`SGLANG_LAWS_RC=<rc>` as its last line.

- `record` serves the load `drive` in `sglang_laws.py` draws under SGLang's recorder, once for
  each seed of `SEEDS` (`6203 6204`): completions of 250 to 4,000 prompt tokens, alone and in
  bursts of 8 and 32, for the host law's `http_intake`; decodes of every row count to 34, wider
  ones to past the largest graph, and prompt steps up to SGLang's limit, some beside a running
  decode. Their contexts are cached prompts cut at a few fixed lengths, so that the prefix tree
  stays shallow. Last come 240 lone prompts of 256 to 3,072 new tokens behind 25,000 to 120,000 cached,
  every other one timed; the recordings below are from before these. At `dp2` each DP rank gets a
  load of its own;
- `operators` is `vllm_laws.sh`'s;
- `fit` fits both laws once on all the recordings into `OUT/laws`, prints their held-out errors,
  and the step law's on the prompt steps whose requests all have one new token;
- `tokenizer` is `vllm_laws.sh`'s, on the tokenizer calls SGLang makes: an encode, one in pieces
  for a prompt over 10,000 tokens, and the decode of a batch's new tokens;
- `compare` runs `mvp_compare.sh sglang` at the layout under them into `OUT/compare`: the conversation, then
  closed loops of 1, 8 and 32 streams of 1,000 new prompt tokens and 64 to 192 output tokens. It
  prints the card's and the host's state while they ran, from `OUT/card.json` and `OUT/host.jsonl`.
  `mvp.sh`'s unequal streams come last.
  On both sides a loop's first request leaves 10 ms before the rest: at an equal start, a race on
  the real host decides whether the first prompt batch takes one request or two, and where it
  took two, at 8 streams, the simulated TTFT p90 was 152% and 158% over. Each request comes on a
  connection of its own, so the simulated server takes a burst in as sent, not smallest first, but for
  a body over 131,072 bytes: one later body passes it for each read it needs past its second, as on a
  real server (#7034).
  `loops.log` states each first batch's size. The conversation and the loops are this
  comparison's only loads: cc-traces from end to end is yet to be compared;
- `stamped` records the same serve with its loads, no step held. It is not a compared serve;
- `split` divides each metric's gap between the simulated run and the stamped serve into the step
  law's part, the host law's, the wait in a launch, which no law prices, and the rest, by timing
  the serve's own steps again with one law at a time in place of their own seconds. Its row "the
  replay itself" is near zero by construction, except before an idle card: an error in a step's
  recorded seconds lands in the step law's row.

**The 10% bar is met on hjbog-srdc-21** by each of six valid serves: three at `f953884b63` without the
unequal streams, three at `2ae4651819` with them, each three against one simulated run. Both laws
were fitted once, on the recordings of seeds 6203 and 6204; those, the products and the serves
are of card `0001:82:00.0`, PTL disabled. The largest errors of each three, simulated again under laws #7038 fitted on
the same recordings, with `longest_cached` beside `longest_excess`, since a run refuses a law without both:

| Load | TTFT p90 | TPOT p90 | Requests/s and output tokens/s |
|---|---|---|---|
| the conversation, 8 turns | -1.4%, -1.4% | -1.2%, -1.2% | +1.1%, +1.0% |
| 1 stream | -0.3%, -0.4% | -0.7%, -0.8% | +0.6%, +0.7% |
| 8 streams | +0.8%, +0.8% | -1.4%, -3.6% | +1.4%, +2.2% |
| 32 streams | +1.8%, +1.7% | -0.8%, -1.0% | +0.7%, +0.9% |
| 16 unequal streams, 256 requests | not run, +2.8% | not run, +1.2% | not run, +0.1% |

- **The unequal streams'** steps, as uneven as vLLM's, are not split by kind: offsetting errors would not show.
- **Cache pages:** the pool holds 914,493, one a token. A serve has taken about 0.92 million by the end of
  the conversation and 1.8 million by its own, so every loop runs on pages used before, whose order no
  column holds. No row above shows it.
- **Starts:** a serve is valid by the rule of `vllm_laws.sh` above, decided before its errors are read. Of
  eight, five are void: three for bursts in 5.5% to 14.5% of their time, one for a KFD stop of its
  queues, one for a process on the card not traced to our containers. Their errors are within 2.6%.
  No condition covers other work on the core's sibling thread, which was busy for 37% of one valid
  serve; its errors are like the other two's. The later three starts are all valid.
- **What is left** of the conversation's TTFT p90, on the stamped serve, 127 ms low: the step law is 53 ms low, the
  host law 4 ms high, and the rest 78 ms low. Of that rest, 76 ms is the prompts' preparation, most
  of it one encode: the first prompt of 32,768 characters or more costs a server about 210 ms once,
  while SGLang parses its tokenizer's configuration. No term holds it.
- **Not read apart by these serves:** prompt steps of 512 new tokens or fewer, held out 18% off at p90 on
  seeds 6903 and 6904, and those whose requests all have one new token, 21%. `fit` refuses these two recordings
  together, since their nodes differ in processes, so both figures are of its solve run outside it.

**On cards `0001:a6:00.0` and `0001:ca:00.0` only TP2 meets the bar**, each layout on laws of its own recordings,
seeds 6180 and 7180, the pair's 6180 and 8180. Each serve is valid by the rule above, decided before its errors were
read. These serves and the six above had the client that spaced a burst's sends, as vLLM's had. On the laws before #7038
the pair's simulated requests read the same with either client. TP2's law prices one prompt of 321 to 384 new tokens behind
25,000 or more cached 29% to 36% short: AITER makes more work groups than the card has units, which no law prices
([#7059](https://github.com/jgong5/ATOM/issues/7059)).
Each cell holds the conversation, 1, 8 and 32 streams, and the unequal streams:

| Serve | TTFT p90, % | TPOT p90, % | Requests/s, % |
|---|---|---|---|
| TP2 | -0.7, +3.1, +2.5, +3.5, +5.0 | -2.4, +0.7, -2.5, -1.7, +2.1 | +1.6, -1.0, +2.6, +1.2, -0.3 |
| DP2, 1 | -0.1, -0.1, **+13.1**, +2.8, `ungradeable` | -1.6, -1.2, -2.6, -0.7, `ungradeable` | +1.1, +0.8, +0.1, +0.2, -6.4 |
| DP2, 2 | +0.0, -0.3, **+13.6**, +2.7, `ungradeable` | -1.5, -1.0, -2.6, +2.4, `ungradeable` | +1.0, +0.7, +0.0, -0.1, **-10.7** |
| DP2, 3 | -0.1, -0.2, **+13.3**, +2.7, `ungradeable` | -1.6, -1.0, -2.6, +2.4, `ungradeable` | +1.0, +0.6, -0.0, -0.1, **-10.3** |
| prefill-decode | -0.5, +1.5, +2.4, -7.1, -9.5 | -0.8, +0.3, -2.5, **-15.0**, +0.5 | +0.8, -0.5, -0.0, **+18.6**, +1.0 |
| prefill-decode, `MC_HIP_NUM_STREAMS=1` | +1.5, +1.7, +3.6, **+15.9**, **-16.0** | -0.8, +0.3, -2.1, -7.4, +3.5 | -0.1, -0.5, +1.8, -2.7, -1.2 |

- **DP2 misses the bar on TTFT p90 at 8 streams and on requests/s and output tokens/s of the unequal streams**
  ([#7156](https://github.com/jgong5/ATOM/issues/7156)). Its three valid serves agree there. The simulated run batches the
  first burst as they do, and later requests otherwise. At 8 streams this p90 turns on how many of those wait behind another's
  prompt: one in each serve, two in the simulated run, and none in the valid stamped serve, which reads 274 ms. The unequal
  streams' TTFT and TPOT p90 are neither met nor missed. Serves 2 and 3 ran back to back, so each spread is a lower bound:
  another serve can make a miss `ungradeable`, and cannot make it met.

  | `sglang_laws.py grade` | Serves 1, 2, 3 | They differ by | Simulated, and its errors | Verdict |
  |---|---|---|---|---|
  | 8 streams: TTFT p90, ms | 372.5, 371.0, 371.8 | 0.4% | 421.4: +13.1%, +13.6%, +13.3% | `outside` |
  | TPOT p90, ms | 18.3 each | 0.0% | 17.8: -2.6% each | `within target` |
  | Requests/s | 3.36 each | 0.1% | 3.36: +0.1%, +0.0%, -0.0% | `inside the real spread` |
  | Unequal streams: TTFT p90, ms | 4560, 2279, 4577 | 101% | 4858: +6.5%, +113.2%, +6.1% | `ungradeable` |
  | TPOT p90, ms | 111.0, 104.5, 98.6 | 12.5% | 124.2: +12.0%, +18.9%, +26.0% | `ungradeable` |
  | Requests/s | 1.140, 1.195, 1.190 | 4.8% | 1.068: -6.4%, -10.7%, -10.3% | `outside` |
- **Long prompts behind a long cached prefix** are held out 2% off at p90 at TP2 and DP2, where they were 15% and 10% off
  before `longest_cached` (#7038). TP2's TTFT p90 on the conversation was +8.8%. The column has a cost at TP2: one prompt of
  256 to 3,072 new tokens behind 25,000 or more cached is held out 20% off at p90, 16% before.
- **The pair's misses at 32 streams in the first row are Mooncake's fault**, which Compass does not price
  ([#7131](https://github.com/jgong5/ATOM/issues/7131)). Mooncake spreads a prompt's KV copies over 64 HIP streams, and HIP
  maps those to four hardware queues, one of which runs the prompt steps. So a write ends only with the steps queued before it.
  With one stream for the copies the wait is gone: no prompt batch of the 32 streams has an older write still open, against 18
  of 37. Behind a step of 4,096 to 8,192 new tokens a prompt's first decode pass comes 27 ms after its own step at the
  median, against 0.87 s. Both are of void stamped serves: KFD stopped the queues of the one with the variable, and
  `numad` moved the processes of the three without.
- **The second row's misses are mostly different batches** ([#7132](https://github.com/jgong5/ATOM/issues/7132)): +381 ms of +518 ms
  at 32 streams and -353 ms of -266 ms on the unequal ones, against the stamped serve. Simulated, the first burst of 32 runs
  as 1, 11, 17 and 4 prompts, and as 1, 6, 17 and 9 in both serves run so, whose prompts take longer to encode than the
  law says ([#7127](https://github.com/jgong5/ATOM/issues/7127)).
- **The pair's unequal streams** depend on the order ([#7060](https://github.com/jgong5/ATOM/issues/7060)). Both simulated servers take a burst in as
  sent but for the largest body, in after the one sent next. The real ones, in three void stamped serves, took the
  two largest in after one to three sent later. TTFT p90 meets the bar by the order: smallest first it read +9.3%,
  and three send orders, simulated before as taken in as sent, read -1.4%, +10.2% and +50.0%.

## `engine_tests.sh`

```
MODEL=<Qwen3-8B dir> scripts/compass/acceptance/engine_tests.sh
```

Prints `ENGINE_TESTS_RC=<rc>`.

It checks no acceptance item. It runs `tests/compass/engines/test_<engine>_*.py`
for vLLM and for SGLang, each in its engine's image as `mvp_env.sh` starts it,
which the CPU gate cannot do: no engine is installed there. The exit code is 0
only when both engines ran and every test passed, with none skipped and at least
one collected for each. A failure in one engine still runs the other. It
removes the containers it started, also when TERM, INT or HUP stops it.

Run it on a docker host, which needs no GPU, with access to github.com and PyPI
and with both images or a registry to pull them from. `MODEL` holds `config.json`
and the tokenizer files of `Qwen/Qwen3-8B` on Hugging Face, no weights, as
regular files: the links of a Hub snapshot point outside the mount.

Name a test that needs an engine `test_<engine>_*.py`. `test_engine_core_death.py`
needs none and stays with the CPU gate.

## `roofline_nogpu.sh [--device D]`

```
MODEL=<Qwen3-8B dir> TRACES=<traces.jsonl> HARNESS_PYTHON=<python> \
  scripts/compass/acceptance/roofline_nogpu.sh
MODEL=... TRACES=... HARNESS_PYTHON=... \
  scripts/compass/acceptance/roofline_nogpu.sh --device h100
```

Prints `ROOFLINE_NOGPU_RC=<rc> DIGESTS_EQUAL=<0/1>`.

It needs no GPU, and runs in the CPU gate container. It serves
Qwen3-8B at TP1, one ATOM instance, with every step priced by the step
roofline and no artifact store, twice through `cctraces_sim.sh` (`MODEL`,
`TRACES` and `HARNESS_PYTHON` as that script takes them; `MODEL` needs only
`config.json` and the tokenizer, `TRACES` is cc-traces-256k's
`traces.jsonl`, and `HARNESS_PYTHON` has compass-harness installed).
`DIGESTS_EQUAL` is 1 when both runs wrote the same step table, by sha256.
`OUT` names the directory that gets the run file and both runs, a new
temporary one by default; `FIRST_SESSION`, `SESSIONS` (default
1), `DURATION_S` (default 60) and `AIPERF_EXTRA_ARGS` (default: every
trajectory starts at its first turn) pass through. A turn that outgrows
Qwen3-8B's 40960-token context is refused with a 400. aiperf ends its
trajectory there and keeps the 400 out of its errors and metrics, as a
context overflow.

The run file is `roofline_nogpu/D.json` (default `mi308x`) with its machine
composed from D's datasheet and MI355X's committed platform readings, every
one assumed, as `compass fit device --assume-from MI355X` takes them. The KV
pool is sized from `roofline_nogpu/readings.json`, the readings `compass
measure memory` took of this configuration on an MI308X, each stating
`assumed`; the script keys them at the run's platform and this tree's ATOM, so
they are assumed on every device. `h100.json` runs on the H100 datasheet,
building the model at `build_arch` `gfx942`.

## `standalone.sh`

```
scripts/compass/acceptance/standalone.sh
```

Prints `STANDALONE_RC=<rc>`.

It needs no GPU and no ATOM, and runs in the CPU gate container with access to
PyPI and download.pytorch.org. It makes a fresh virtualenv, installs torch's
CPU wheel into it, then the `compass` distribution (`compass/pyproject.toml`)
from a copy of `compass/`, so the build writes nothing into the tree. With the
tree off `sys.path`, it imports every module under `compass.core`,
`compass.cost` and `compass.pricing`, found by `pkgutil.walk_packages`, and
fails on a module that does not import and on any `atom` module in
`sys.modules`, naming each. A third-party import those modules need and the
distribution does not declare fails the import. `OUT` names the directory that
gets the virtualenv and keeps it; by default it is a new temporary directory,
deleted on exit. Each run first deletes the `venv` and `src` an earlier run left
in `OUT`, so a rerun checks the current tree. An `OUT` holding a `venv` or `src`
no run made (each run marks its own with a `.standalone` file) exits 2 before
deleting anything, keeping both.
