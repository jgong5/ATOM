# Serving vLLM under a Compass run

vLLM v0.35.0 loads Compass through two of its plugin groups, named in
`compass/pyproject.toml`; installing the `compass-sim` distribution registers
both. `scripts/compass/acceptance/mvp_env.sh vllm` starts vLLM's pinned ROCm image
with no GPU device and installs it editable from this tree.

| Group | Entry | Under a run | Without one |
|---|---|---|---|
| `vllm.general_plugins` | `compass.engines.vllm.plugin:general` | installs the clock hooks (`HOOKS.md`) in every process vLLM starts, and the LP runtimes of the API server, each engine core and the DP coordinator | returns at once |
| `vllm.platform_plugins` | `compass.engines.vllm.plugin:platform` | names `Platform`, vLLM's ROCm platform answering the device of the run file's `machine` | returns None |

Where `VLLM_PLUGINS` is set, it names `compass`, or vLLM loads neither entry.

## The run's environment

Every process of the run, the authority and `vllm serve`, reads:

- `ATOM_COMPASS_RUN`: the run file. Its `engine` is `vllm`; its `machine` is
  the machine spec, whose `device.vendor` is `amd`. For a machine with AMD's AINIC
  network cards it must state `interconnect.network_card: ainic` (Step law and host law, below).
- `ATOM_COMPASS_CLOCK_ENDPOINT`: the authority's endpoint, `tcp://host:port`.

The authority starts first, over this adapter's topology:

    python -m compass.tools.authority --compass-run run.json \
        --compass-clock-endpoint tcp://127.0.0.1:5600

Then vLLM serves in the same environment, on the simulated worker:

    vllm serve Qwen/Qwen3-8B --worker-cls compass.engines.vllm.runner.Worker

A trace longer than the model's context, 40960 tokens for Qwen3-8B, also
takes `--max-model-len` with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.

Under a run, `plugin.general` installs each process's LP runtime from
`compass.engines.topology(run)`, connected to the authority, before the
process's loop starts: the API server's (`frontend`) as `vllm serve`
dispatches, so its event loop runs on that LP's clock, each engine core's
(`engine`, or `engine-dp<r>` per DP rank) as the engine core is constructed,
and the DP coordinator's (`coordinator`) as its process starts. The API
server's startup asks its engine cores outside the run, since the traffic
LP joins only once the server listens. As it starts serving, it calls each
engine core's `compass_start_run` utility, whose run starts at the next get
of its input queue, then starts its own run. The coordinator starts its run
once every engine core has subscribed to it. The API server's renderer jobs
(chat template, tokenization, detokenization) run on its loop's executor,
on the frontend LP's clock, at `renderer_num_workers` servers. Under the run
file's `host` entry `tokenizer` term, each encode a job runs is charged the
term's `encode` price over its ids and, by `chars_per_s`, its text's characters
([Encode](#encode)), and each decode its `decode` price, after the term's
backend and `tokenizer.json` fingerprint are checked against the renderer's
tokenizer as the server starts serving. The tokens an engine core
returns are detokenized on the event loop itself, each charged the term's
`decode_stream` ([Output detokenization](#output-detokenization)). An engine core
with prefix caching on hashes each prompt's blocks on its input thread, one prompt
after another and beside its steps, and finds a request once that has taken the
term's `block_hash` price, which holds for the block size of the entry's `key`; an abort
or a refusal behind that prompt waits for it too. The hash's wait for the interpreter
lock (GIL) the steps hold is not modelled. An empty input queue is an engine LP's idle
point.

A TP worker's process holds no runtime. Every rank's worker
(`runner.Worker`) builds the model on the meta device and reads no weight. It
sizes the KV cache from its rank's member of the run file's `memory_readings` entry
whose key is this deployment's ([Memory readings](#memory-readings)), by vLLM's own
arithmetic: `gpu_memory_utilization` of the device's
memory, less the readings' `peak_torch`, `non_torch` and graph pool, or
`--kv-cache-memory-bytes` where set. That is the capacity an extensible KV cache
(vLLM's default on ROCm) reserves; it is then sized by vLLM's own
`measure_kv_cache_bytes` over the memory the readings hold as free after warmup, and
each rank reports its blocks as a real worker does. Each step is priced by the step roofline
(`walk.py` reads the model's modules, `project.py` the scheduler output's rows);
its sampled tokens are all the first of the vocabulary that has text, as a client takes
an empty reply for a failed one, or 0 under `--skip-tokenizer-init`. The engine core
charges the step on its LP's clock once, at the price the output rank's reply carries,
whatever the TP width. The authority's `step_table.txt` records each step.

A TP or DP serve takes its width as vLLM's own flags, `-tp 2` or
`-dp 2 --api-server-count 1`. A TP serve's workers talk over shared memory, so
its container's `/dev/shm` holds more than docker's 64 MiB default
(`mvp_env.sh` starts it with 4 GiB).

The worker captures no graph. Without `--enforce-eager` it prices each step at the
size of the graph vLLM would replay: `project.batch_view` pads it as
`CudaGraphManager.dispatch` does, over vLLM's resolved capture sizes, and a step no
graph holds runs at its own. vLLM runs the LM head outside the graph, so it is priced
on one row a request. Over several TP ranks its all-gather ends in a copy, which costs a
launch floor in every mode, eager too, and is a view where one row is sampled.
`cudagraph_mode` is vLLM's default `FULL_AND_PIECEWISE`, `FULL_DECODE_ONLY`,
`PIECEWISE` or `NONE`.
LongRoPE's rotary embedding costs a launch floor a kernel where vLLM runs
eagerly or its compile backend is `eager`. It joins the rotated Q and K each with the part of
the head left as it was, which is empty where the whole head rotates. vLLM could skip these
two joins there, and the read of its table in each layer, as a kernel that takes the positions,
like the plain rotary embedding's, reads it itself. So none is priced.
Compiled in any mode it costs one where a rank has as many heads of K as of Q, else two, as
read off the code Inductor generates for MiniCPM3-4B and for MiniCPM4.1-8B.
Compiled in any mode one kernel turns Q and another K, each with its norm inside, so the
rope and these norms cost two launch floors together. They cost one where a rank has as
many heads of K as of Q. A norm that takes several groups (K2 Horizon) or follows the
rope (Llama 4) costs its own floor beside those, but the latter none at one row in
`mode` 1. Muse Glimmer's rope and norms cost three.
In `mode` 1 and 2 on one TP rank Inductor makes one kernel more a layer for its K, which is
reshaped twice there and once in the default mode. vLLM could spare it, so it is not priced.
The worker refuses that model.
Where eager each norm and each plain rope costs its own.
Each attention also costs the write of its KV cache. MiniCPM3's costs two launches more,
the pad of V and the cut of its output, each its bytes and at least a launch floor. Where
Inductor gets the attention and the cache write in one graph, it pads V twice, priced once:
`mode` 1 or 2, or the default mode with `use_inductor_graph_partition` or with
`splitting_ops` that name neither op. Empty `splitting_ops` turn the default
`cudagraph_mode` into `FULL`, which the worker refuses, so set another with them. Where
eager they cost 7 floors at least, with the bytes of the pad's fill and of the 4 copies of
Q and K.
Muse Glimmer's and AFMoE's cost their output gate's product, and where eager its sigmoid.
In every compiled mode vLLM hands Inductor the code of its norm and rotary ops, which
Inductor fuses. An `ir_op_priority` that does not start with `native` makes an op a call
that it fuses nothing into. `+rotary_embedding` in `custom_ops`, `all` there without
`-rotary_embedding` and each `pass_config` that fuses the rope do so to the rope. A set
`ir_enable_torch_wrap` does so to both ops in `mode` 1 and 2. The worker refuses all of
these, by name, and where eager one that starts with `native`, which runs a norm or a
rope a kernel an operator.
Where eager these cost at least a launch floor each, and compiled Inductor fuses them:

- Muse Glimmer's scaling of Q, and its copies of Q and K. A step of one row copies neither.
  A compiled layer with no rope launches the scaling too, except on a step of one row in
  `mode` 1.
- InternLM2's copies of Q and K.
- Mistral's scaling of Q, with a `llama_4_scaling` whose `beta` is not 0: 8 floors.
- A Gemma norm's cast of its weight and the addition of 1, which are 2 floors.
- The scaling of K2 Horizon's Q and K after their norms, where a norm takes several groups.
- A model's scaling of its embedding.
- Muse Glimmer's norm of its embedding. A serve that takes images, refused, always does so.
- The additions a decoder layer runs over its hidden states outside its modules, as Muse
  Glimmer's two and Granite's two, and Granite's two scalings.

InternLM2's costs a copy of V in every mode, priced once where Inductor makes two. Over
several TP ranks it also costs an all-gather of Q, K and V, the copy that joins them by
rank, and a launch floor for the copy the gather ends in, which one row does not make.
With one KV head it costs none of these copies.
Each norm of K2 Horizon over several groups costs three launch floors more: the addition
of the residual, which the first norm has not, the fill of a weight of ones, and the
scaling. In the default mode Inductor writes that sum twice, which is waste and not priced.
Where Inductor gets the graph uncut, it also reads earlier outputs again, which is not
priced: an 8192-token Qwen3-8B prefill on MI355X is charged 91.27 ms, and with those reads
would be about 92.69 ms, which is computed, not measured.
Each norm of Q and K its `query_key_norm` turns on costs the fill, that scaling and a copy
into heads. A step of one row makes no copy in `mode` 1 or where eager.
MiniCPM costs the division of its last norm's output in every mode.
A model scales its embedding, by a factor of 1 too, if it holds a `normalizer` (Gemma) or a
true `mup_enabled` (AFMoE), or its config an `embedding_multiplier` (Granite, HyperCLOVAX)
or a `scale_emb` (MiniCPM). Any other launch a model's own `forward` adds outside its
layers is not priced. Four models scale it under other names, and the worker refuses each:

- Gemma 3n: vLLM cannot build it on the meta device.
- HRM-Text: a forward runs its layers several times.
- Ricursive: the walk knows neither its attention nor its activation.
- Granite 4 Vision: its `multimodal_config` is not at vLLM's default. It scales outside the
  part vLLM compiles, so it would launch in every mode.

An AFMoE with experts is refused too: vLLM builds them on a device.

The step roofline charges a kernel its launch and its bytes once, not the loads and
stores it splits the bytes into. These kernels take longer than their charge:

| Kernel | Read, 1 row | Charged | Read, 8192 rows | Charged |
|---|---|---|---|---|
| KV cache write, MiniCPM3-4B | 8.4 us | 1.9 us | 974 us | 57 us |
| KV cache write, Qwen3-8B | 4.9 us | 1.9 us | 268 us | 16 us |
| MiniCPM3's pad of V | | | 54 us | 25 us |
| MiniCPM3's cut of its output | | | 66 us | 20 us |

They were read in a step of 4 layers with dummy weights, on one MI308X under vLLM 0.35.0
in its default compile mode. The split accounts for the write at 8192 rows and for part of
it at one; why the pad and the cut take longer is not known. Computed over all the layers,
not read, the price of an 8192-token prefill leaves out 57 ms for the write and 4.7 ms for
the pad and the cut on MiniCPM3-4B, priced at 370 ms, and 9 ms on Qwen3-8B, priced at
507 ms. The two fitted laws take no roofline, so they do not have this gap.

The worker serves one pipeline stage with no drafter, priced by the step roofline
or by [two fitted laws](#step-law-and-host-law), one instance or a prefill and a
decode one, and refuses any other: PP, PCP or DCP above 1, `cudagraph_mode` `FULL`, speculative decoding,
a compile backend other than `inductor` and `eager` where vLLM compiles, readings
measured on another deployment, named by the fields that differ, a run file priced
by any other backend, a run file that marks refused steps
(`on_refusal` other than `abort`), a model vLLM raises a `RuntimeError` building, as
where it asks for a GPU, named by its architectures with vLLM's message, and a model
with a layer the step roofline does not match, named by its class. On a gfx1250 it refuses
`ROCM_ATTN`, vLLM's default, and `FLASH_ATTN` (`ROCM_AITER_FA`), where a layer would decode
by the kernel each lacks there. It also refuses
each setting the memory readings' key does and, on a run priced by the step roofline, by
name, each environment variable of
vLLM's `envs.compile_factors()` that is off its default or that vLLM cannot parse, as
`VLLM_ROCM_USE_AITER=1`, `VLLM_DISABLED_KERNELS` and `VLLM_BATCH_INVARIANT=1`, which
switch kernels, and each HIP or HSA variable that is not as vLLM's ROCm image has it, as
`HIP_LAUNCH_BLOCKING=1`: only the names `FAMILIES` of `compass/engines/__init__.py` covers
are checked, but for those its `IDLE_ENV` lists.
`STEP_IDLE_ENV` of `memory.py` lists those that leave a step's time alone and pass, each
with its reason, `VLLM_PLUGINS` among them; a real start keeps every variable. The
API server refuses `VLLM_USE_RUST_FRONTEND` on and `--grpc` (each replaces the Python
HTTP server the adapter hooks), `VLLM_SERVER_DEV_MODE` on (the adapter simulates none of
the development routes it adds), `--headless` and `--data-parallel-multi-port-external-lb`
(neither leaves one API server that holds every engine core), an API server count below 1,
a local DP size below the DP size, several API servers, a MoE model's DP (its ranks step in
lockstep waves, which the topology does not declare), `--kv-offloading-size` (no KV
offload is priced), the send floor, and a `host` entry it would not charge: a
list of them, a key other than `key`, `tokenizer`, `http_intake` and, with `laws`, `node`, an `encode_batch` or `segment`
term, a `decode_stream` that states anything but `fixed_s`, a `chars_per_s` on a kind other than
`encode`, or a kind whose price is not
finite and at least 0.

A request for its prompt's logprobs, by `prompt_logprobs`, `prompt_logprob_token_ids`
or `echo` with `logprobs`, stops the run at its first step, and every other request with
it: no LM head over a prompt's rows is priced. A chat request with `echo: true` alone is
refused too: vLLM then sets `prompt_logprobs` to `top_logprobs`, which defaults to 0.

An API server, an engine core or a DP coordinator that refuses midway tells the clock why
before vLLM stops the server, and the traffic client ends on `ClockAbort: <LP> ended the
run: <error>`, such as `engine ended the run: ValueError: prompt_logprobs: ...`. A TP
rank's own error reads `engine member TP rank 1 ended the run: ...`, and the first error
stands. The authority's last error holds the same text, and the server's log the
traceback. A server that ends without an error leaves `<LP> closed its connection`.

The logprobs of an output are stand-ins, as its tokens are: each token has logprob 0.0 and
rank 1, and a list of top tokens holds no other, however many the request asks for.

Their GPU work is priced: where one request of a step asks, vLLM's sampler computes them
for every row of the step. `roofline.logprobs` is a kernel that reads a row's logits for
its score, one that reads them for its rank and, where a request asks for top tokens, a
top-k of the most any asks for, all over the whole vocabulary. No card has measured it.
Under the default `--logprobs-mode` it is a lower bound: the score kernel's second pass over
the logits and the few bytes each row writes are left out, and so is the host work on the
lists. Under `raw_logits` or `processed_logits` vLLM runs no score kernel, and it is too high.

A request with `use_beam_search`, which would search over those lists, is refused with
HTTP 400, and the server keeps serving. So is a request to `/generative_scoring`,
`/v1/decisions` or `/v1/systemone`, which reads the logprobs of label tokens.

## Step law and host law

    step_linear: {..., vllm_key: {...}, node: {host: ..., cards: [...], processes: {...}}}
    host: {key: {...}, node: {...}, laws: {decode: {E: [...], W_launch: [...], W_post: [...]}, prefill: {...}}}
    vllm_image: sha256:...

With both laws the run takes no step roofline. `step_linear` is a step law of the
mixed form (`compass/pricing/step/step_linear.py`) and gives a step's device seconds.
It holds `operators`: the layers, one layer's matrix products' seconds at each row count,
and those of all the products of a step without a prompt at each request count, launched
back to back, each timed alone on the card. One vector prices a step: one of `decode`'s where
it has no prompt, `prefill` where it has prompts alone, and `prefill_ones` where a prompt
runs beside a request of one token. `decode` holds `eager`, fitted on every decode, and a vector
of the same columns for each request count that has more recorded steps than columns, under that
count; `eager` prices the other counts. The law adds the products to that vector's fitted terms:

| Column | What it counts over the step's requests |
|---|---|
| `step`, `rows` | 1, and the requests |
| `tokens` | A prompt step's query tokens |
| `context`, `graph_padding` | A decode step's summed context, and its requests times the longest, less that |
| `slot` | A decode step's contexts, by `slot(k)` |
| `query_square`, `query_cached`, `history` | A prompt step's query tokens squared, those times the cached ones, and the cached ones, each by `slot(k)`, with the requests in order of query tokens, as vLLM runs them |
| `longest_cached` | The most cached tokens of one of a prompt step's requests |
| `longest_excess` | What that exceeds the sum of query times cached tokens over `at_once` by, at least 0 |
| `ones_context` | The cached tokens of the requests of one token beside a prompt, which weigh 0 in the five above |

`slot(k)` says how unevenly the weights fall on every k-th request: with g the greatest
common divisor of the requests and k, it is g times the largest sum over requests g apart.
At `k` = 1 it is the plain sum. `fit` picks `k` by the recorded steps alone, once for
decodes and once for both prompt vectors: it prices each recording by the others and takes
the smallest `k` whose error at p90 no larger one lowers by over a point, over all steps or
over the 100 or more that the two count apart. `slots` in the law states each candidate's
error. One recording alone, or two of under 100 such steps, gives `k` = 1, and `slots` says
why. A `k` holds for the card and model it was recorded on. `at_once`, the query tokens that fill the card,
is picked after it and holds likewise: the least error at p90, and 0 with one recording, as the column then is.

A law fitted before these columns is refused, as is one that states no `operators`, and a
step of more rows than they were timed at.

Each launch waits behind kernels that only read, so its products follow one another as in
the recorded serve's held steps. Under 5 rows torch's `linear`, which times a layer's, picks a
slower kernel than vLLM's function: 7.5 ms against 4.0 for a step of one row. So a decode step's are timed
whole, each layer on weights of its own: one layer's, used for all, stay in the card's 256 MB cache and read
up to 0.7 ms short at TP2. A step with a prompt has too many row counts for that. A TP rank's are timed with
`--tp`; the fitted terms hold its all-reduces.

The three runs that make the laws, in the image they are for:

    python -m compass.engines.vllm.record --gpu G --host H --image DIGEST --out DIR -- MODEL ...
    python -m compass.engines.vllm.operators --gpu G --host H --image DIGEST --model MODEL --out FILE
    python -m compass.engines.vllm.fit DIR ... --operators FILE --out LAWS

The recorded serve's request count, longest and mean context must vary apart: steps of
several request counts, one or two requests with a long context among short ones, at more
than one place in the batch, and all of one length; and prompts of unequal length in one
step. It must also reach the simulated serve's request counts and contexts, or that serve's
steps are extrapolated. Record two such serves, for `fit` to pick `k` by.

**Each request count of decodes has its own constant and slopes**
([#7095](https://github.com/jgong5/ATOM/issues/7095)), as each rung of ATOM's law has: one vector on them all is
wrong at many requests, as [topic 20](../../../atom/compass/design/20_engine_neutral_refactor.md#the-step-laws-columns-on-sglang-and-vllm)
shows. `fit`'s held-out report also prices by `eager` a count with too few steps for a vector once a span is held
out: in the prefill-decode pair's, ten steps of 31 requests, 14.0% high at the median.

Record each request count the simulated serve reaches, in more than six steps, and over its contexts: a count's
vector knows those of its own steps alone, and prices a step outside them too, at times worse than `eager` would
([#7123](https://github.com/jgong5/ATOM/issues/7123)). Every fourth step is held, and only held steps count.

**Keep a prompt with cached text from running beside a longer prompt.** vLLM's prefill kernel
makes the step take up to 8 times its own time, for no result
([#6924](https://github.com/jgong5/ATOM/issues/6924)). No term prices that: 33 such steps read
29% low at the median. `fit` keeps every recorded step, and these pull the law for the others:
26 of them among 668 timed prompt steps moved one serve's TTFT p90 error from +3.7% to +15.3%.

**No term holds vLLM's copies ahead of each Q and K norm,** a defect of vLLM
([#7066](https://github.com/jgong5/ATOM/issues/7066)). From two rows on a decode step runs 72 of them, 0.39 ms
on an MI308X for Qwen3-8B. A count's own vector holds them in its constant. `eager`'s `rows` takes them and overshoots
at many.

`fit` prints, under `vif`, how far the other columns already hold each fitted column of a
vector: 1 where they say nothing of it, 1e15 or more where they give it exactly. It
refuses none. In the hundreds, these columns take each other's cost, so the law can be far
off on another load: record more steps of that vector, some with one long context among
short ones, some of one length. Where every step's request count divides `k`, `slot` is
`context` and `graph_padding` together, whatever the contexts. A column that never varied
has no factor, and is under `equal` in the vector's `hull`. `fit` prints that hull's kind
too: `exact`, or `pairwise`, a looser one, where the vector's columns were not all apart.

`host.laws` gives its host seconds, each a coefficient on the step, its tokens and its
requests: `E` before the launch, `W_launch` over it, `W_post` from when the engine core
takes the step's output. A step with a request of more than one token is a `prefill`,
any other a `decode`. The engine core adds the two up by `laws.launch` and
`laws.charge`: a step launches once the one before has launched, starts its KV reads
there, and ends no earlier than its last kernel is launched. A TP1 engine core, which
runs its worker itself, is held until that launch ends, and takes the output of the
step before no sooner.

**A decode's launch takes one of two times, not a line in rows**
([#6941](https://github.com/jgong5/ATOM/issues/6941)). Its `W_launch` has a fourth coefficient, for a step of over
five tokens, and `fit` leaves its tokens and requests at 0. A law of three is priced as before. Past five tokens
vLLM's `rocm_unquantized_gemm_impl` leaves its own kernel for torch's `linear`, which takes longer to launch. In one
run on an MI308X, steps of 4, 5, 6 and 8 rows launch in 18.7, 18.7, 23.1 and 23.3 ms, and no call is added.

- **Not explained:** the products hold 3.2 ms of the rise. The step's other launches take the rest, 1.3 ms, longer
  too. The coefficient holds both.
- **What is counted:** the tokens one rank multiplies, so the whole step's on a TP rank and its own on a DP rank. A
  step that verifies drafted tokens is a `prefill`, and the laws refuse a start that drafts.
- **Left over:** at the median one row is priced 3.5 to 4.3% high and two rows 1.9 to 3.5% low.

It does not hold where another kernel is picked. A prompt step of five tokens or fewer takes vLLM's kernel, which
the `prefill` law does not know, and no run has timed one. MI355X has a third kernel from ten rows on. A quantized
layer does not call that function. By its source, a card with a cache under 192 MB sends Qwen3-8B's MLP to
`linear` from two rows on.

`fit` lists a launch of over five times its kind's median and leaves the step out: a kernel's first use, 0.3 to 2.7 s
in the recordings so far.

`W_loop` is the rest of the engine core's loop: from a launch's end to the update from the
output it then takes, and from that output's hand-over to the next schedule. A law may leave
it out, as one fitted from an older record does: the run charges 0 s for it
and the worker logs one warning. At a TP or DP width over 1 the worker is a process of its own:
the first part runs from the step's end, or from its launch's where that is later. In four real serves of one request at a time, timed without
the recorder ([#6225](https://github.com/jgong5/ATOM/issues/6225)), the two parts of a decode
step take 0.05 to 0.06 ms and 0.04 to 0.05 ms, the mean of each serve. Each step pays both at
once, with `W_post`, which has two limits:

- An output is handed over late by the second part, 0.04 to 0.05 ms, and so is TTFT. The time
  between decode steps, and so TPOT, holds each part once.
- A step whose device outlasts the launch behind it pays the first part too, though the
  engine core spends some of it while the device still runs: up to 0.06 ms too much. The 40
  such steps of those serves, all prefills, do not show it: from the end of the wait to the
  update they took 0.05 to 0.14 ms, the mean of each serve, and one of them 0.75 ms.

`vllm_image` is the digest of the image the simulated serve runs in. Once the model is
built the worker compares it, and the rest of the start, with each law's key
(`laws.key`), and refuses the run naming each field that differs. The host CPU is the
host law's own and refuses nothing, as is a NUMA binding vLLM took unasked, which a
run without cards never takes: only a run with `--no-numa-bind` refuses it. The host
law's key also states `--disable-log-stats`, without which each step counts its
statistics. Both keys state each variable of `SIZING` (Memory readings, below) off its default:
RCCL's move a TP rank's all-reduces. At a TP width over 1 they also state each variable of
`CHOOSING` that is set, even to an empty value, and refuse `NCCL_NET_DISABLE_INTRA` or
`RCCL_P2P_NET_DISABLE` off its default of `1`.

At 8, 16 and each further multiple of 8 TP ranks both keys also state `network_card: ainic`
where RCCL takes the node's network cards for AMD's AINIC: RCCL 2.30 then gathers another
way. At any other TP width the card counts for nothing. A recording reads its own node, by
RCCL's rule. A simulated start reads only `interconnect.network_card` of the run file's
`machine`, never the node it runs on. The run file of an AINIC machine must state `ainic`:
left out, it means no AINIC, and the run loads a law recorded on other cards, or on none,
without a refusal. Any other value is refused by name at those widths.

A law an older Compass recorded may need recording again. One whose key misses a variable
that was set still prices a start without it. One whose key states a buffer's variable at
its default, such as `RCCL_CE_ALLREDUCE` at `0`, refuses every start.
The start is eager. Refused too: one law without the
other, `step_roofline: true` beside them, laws with no `vllm_image`, laws of two nodes or
of none, and a host law of another kind, segment or number of coefficients. A step of a
kind a law has no vector for ends the run. A start under laws other than by
`vllm serve` is refused.

The run file of a prefill-decode pair lists both sides' laws under `step_linear` and `host`.
Each process takes the one whose key has its `kv_role`, as an ATOM stage does, and refuses none
or two by name before it loads the model. Neither law holds the KV read, which `kv_link` prices.

`node.processes` states the CPUs and memory nodes the recorded serve's engine core and
each worker might use, as Linux lists them, such as
`{engine-dp0: {cpus: "0-7", mems: "0-1", cpu_quota: 8.0, mem_policy: "bind:0"}, ...}`.
`cpu_quota` is the CPUs' worth of time the container may use, or `none`, and `mem_policy`
the memory policy an outer `numactl` or vLLM's own left the process. Each is `unknown`
where Linux does not show it, and absent from a law fitted before it was recorded. Record
with no quota on a parent cgroup, such as a systemd slice or a Kubernetes pod, which reads
`none`. A limit moves the host seconds, and one the simulated serve runs under does not,
so no start is refused for them. In laws fitted from a record
older than this list each process is `null`. Its host law's key states no
`disable_log_stats` either, so every start refuses that law by that name.

The worker logs `compass laws predict node and cards:`, that `node` and the host law's
`numa_bind_auto` once. On every run, laws or not, the engine core logs `compass step batch:`
once a step, with JSON of its `requests`, each one's id, tokens and tokens computed before, and
its `elapsed_s` as vLLM's iteration log times it, any KV read included. A request that
asks for output logprobs has a fourth value, the top tokens it asks for, -1 for the whole
vocabulary. A step priced outside the range its law was fitted on also logs
`compass step extrapolated:` and the price's source.

**Past 131,072 tokens of context a decode's price is far too low.** On an MI308X it takes
501 ms and is priced at 19, outside the 10% bar. There `ROCM_ATTN` leaves its own attention
kernel for a slower one, for every one-token row of a step whose longest context is past that,
and no law is fitted on such a step. The first one a worker prices by the laws logs a warning,
`compass step priced far too low`. To refuse such requests, serve with `--max-model-len 131072`,
which needs memory readings measured at that length.

A step law has no term for the GPU work of output logprobs. A run with one refuses a
request that asks for them with HTTP 400, and the server keeps serving. `fit` refuses a
record with such a step.

## Encode

    tokenizer: {..., encode: {fixed_s: 6.0e-4, tokens_per_s: 2.5e+6, chars_per_s: 2.5e+6}}  # a placeholder, not a measurement

An encode takes `fixed_s`, its ids over `tokens_per_s` and its text's characters over
`chars_per_s`. Most of its time goes by the characters: a token of plain words has about 7.6 and
one of code about 3.5, and takes twice as long. The price is timed on these two and is off outside
them: a text of 1 character a token, such as digits or Chinese, takes about twice its price, and
words of 10 or more take 8% to 20% less than theirs. A term without `chars_per_s`, as one timed on
a single text states, charges every text at that text's characters a token.

A text that repeats few words is priced too long, for the tokenizer keeps the tokens of a word it
has seen.

## Output detokenization

    tokenizer: {..., decode_stream: {fixed_s: 2.0e-6}}  # a placeholder, not a measurement

`decode_stream` is the seconds per output token vLLM's incremental detokenizer
decodes. Each of its updates charges the frontend LP's clock `fixed_s` times the
tokens it decodes. A stop token left out of the text, an update with no token and
a request with `detokenize=False` charge nothing.

`vllm_laws.sh tokenizer` times `fixed_s`, with `encode`, `decode` and `block_hash`
(`scripts/compass/acceptance/README.md`).

The `decode` price is of a whole decode call and never prices an output token. A
kind a stated `tokenizer` term lacks, of `encode`, `decode`, `decode_stream` and
`block_hash`, is charged 0 s, and one warning before the server starts serving names it as
`tokenizer.<kind>`.

Not charged: the few tokens of the prompt's end a new request's detokenizer decodes
once, and the token ids `LogprobsProcessor` decodes for a request that asks for
`logprobs`.

## Request intake

    host: {..., http_intake: {fixed_s: 1.0e-3, per_byte_s: 2.0e-8, idle_s: 1.1e-3, bytes: [820, 970000]}}

`http_intake` is the API server's seconds to take in a completion or chat request, from the call of
its app to its send to the engine core: `idle_s` and `per_byte_s` a byte of its body, or `fixed_s` in
place of `idle_s` behind another request. The server has one event loop, so it takes requests in one
after another, and of those sent at once the shortest first. A `host` entry without the term charges
nothing for it, and a run warns of that. A body outside `bytes` is charged by the same line, with a
warning.

`vllm_laws.sh tokenizer` times it on vLLM's own API server, with a stand-in for its engine core, and
states it. It is the CPU time of the server's event loop for completions sent alone and in bursts: of
text for a prefill-decode pair, whose router takes no token IDs, and of token IDs for any other
server. It leaves out the renderer's pool jobs, whose encodes the `tokenizer` term prices. A byte of
text takes about a third of the time of one of token IDs, so a server sent both is charged too much for
a long text, about 3 ms for 72,000 tokens of code ([#7163](https://github.com/jgong5/ATOM/issues/7163)).

## Memory readings

    python -m compass.engines.vllm.measure --gpu 0 --out DIR -- MODEL

starts `vllm serve` with the arguments after `--` on the rocm-smi GPUs `--gpu` lists,
one a rank, stops it once it serves, and writes `DIR/readings.json`: the `key` and
the `members`, one a rank, that a run file's `memory_readings` entry holds. A member
splits the memory profile vLLM sized its KV cache from; its terms, with the model's
weights and buffers, sum to what vLLM took off its request before the graph pool, its
own `cudagraph_pool_bytes`. Under the extensible KV cache a member also holds, as
`after_warmup`, the terms `measure_kv_cache_bytes` took once the start had warmed up
and captured its graphs, less the memory requested, and the `granularity` the cache
grows by. The command refuses a GPU
another process holds memory of, before the start or after it, a KV cache size vLLM did
not profile (`--kv-cache-memory-bytes`, a startup plan, its ROCm fallback).

The command and the simulated worker, with `--kv-cache-memory-bytes` or without, also
refuse, by name, a start with any vLLM
setting off its default that the key does not hold and that `READ_OR_IDLE` of
`memory.py` does not list as leaving the KV cache size alone: `--enable-prompt-embeds`,
`--enable-lora` or a quantization, for example. `--disable-custom-all-reduce` is refused
only on a device vLLM has custom all-reduce for; on another, MI455X, vLLM sets it itself.
A setting a later vLLM adds is refused until it is listed. With
`--kv-cache-memory-bytes`, `--load-format` and its like pass, but for a format vLLM has no
loader for, `gguf` for example, refused either way.

The key also states each environment variable of vLLM's `envs.compile_factors()` that is
off its default, and each HIP or HSA one off the image's value whose name `FAMILIES` of
`compass/engines/__init__.py` covers, so readings taken with one, `VLLM_ROCM_USE_AITER=1`
for example, are refused by that name for a start without it. `IDLE_ENV` of `memory.py`
lists vLLM's that leave the profile alone, each with its reason, and `IDLE_ENV` of
`compass/engines/__init__.py` lists HIP's and HSA's.
A variable neither lists is stated, `VLLM_PLUGINS` too: measure with the value the
run serves with. So is one off its default that sizes what torch's allocator or RCCL
holds on the device, or chooses RCCL's connections, set in the environment or in a
configuration file of RCCL's: `SIZING` of `compass/cost/measure.py`. No other variable
is checked. RCCL's are stated only of an engine that connects ranks: not at TP1, `-dp 2`
of a dense model included. Take again any readings taken with one of `SIZING` set that
their key does not name, as keys did not at first, and those of one rank whose key names
one of RCCL's. Take again, too, any readings taken with a variable of HIP or HSA off the
image's value that a key states and theirs does not name, as keys did not at first.

The key holds the digest of the model's `config.json`, the widths, vLLM's dtype, length,
batch and block settings and attention backend, the device, its PTL state and the ROCm,
aiter, RCCL and torch versions, and without `--enforce-eager` vLLM's compilation mode,
its compile settings off their defaults, the sizes of its graphs and whether it takes
its estimate of their pool off the KV cache. Under the extensible KV cache it also holds
`max_logprobs` and whether vLLM warms its kernels up, which the warmup follows, so
readings of a start with that cache and one without never stand for each other. A run takes the entry whose key equals its own, so its
`machine` names that stack too. Under a KV connector vLLM picks another attention
backend: readings for a prefill or decode server are measured with
`--attention-backend ROCM_AITER_UNIFIED_ATTN`.

The command reads the cards through `rocm-smi`, which the pinned image does not ship;
a start's container mounts the host's ROCm and links its `rocm-smi` on `PATH`.

`scripts/compass/acceptance/mvp_vllm/` holds the readings `mvp.sh vllm` serves with, of
Qwen3-8B on one MI308X a rank. They stand for a server with `--max-model-len 262144`,
and `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` in its environment, beside the width's flags. All but
`default*.json` also take `--enforce-eager --no-enable-extensible-kv-cache`, and `*_pd.json`
the `--kv-transfer-config` of [a prefill or decode server](#prefill-decode). Their
`config.json`, sha256
`98b38f5b68a5eb93a310c1b3685e96839c427ee56f748e39ec06a96eb9a80803`, is the published one
through

    jq '.rope_scaling = {"rope_type":"yarn","factor":8.0,"original_max_position_embeddings":32768}'

Its `tp1_mi455-b0.json` is for a run file on the machine of
`tests/compass/machines/mi455-b0.json`, where no vLLM has started: MI308X's readings, `assumed`,
for a server with `--attention-backend ROCM_AITER_UNIFIED_ATTN`.

## Prefill-decode

A run whose file states `router_s` serves one prefill and one decode instance behind
atomesh, over MoRI-IO's READ mode. Each `vllm serve` takes the real run's connector
arguments, `kv_role` `kv_producer` on prefill and `kv_consumer` on decode:

    vllm serve Qwen/Qwen3-8B --worker-cls compass.engines.vllm.runner.Worker \
        --enforce-eager --kv-transfer-config '{"kv_connector": "MoRIIOConnector",
        "kv_role": "kv_producer", "kv_connector_extra_config": {"read_mode": true}}'

and atomesh `--pd-disaggregation --backend vllm --vllm-kv-connector moriio-read`.
Beside a one-instance run's keys, the run file states:

| Key | Value |
|---|---|
| `router_s`, `router_in_s` | the router's hops; with `router_in_s`, atomesh is LP `router` |
| `kv_link` | the machine spec's link the reads move on, `intra_node` or `inter_node` |
| `kv_write_req_s` | the hop of a decode rank's `kv_read_done` notice |
| `kv_read_done_address` | `tcp://host:port`; decode rank d and prefill rank p meet at `port` + d x (prefill DP width) + p. `host` is a numeric IPv4 address of the prefill server's own host that decode reaches, not `0.0.0.0`; a loopback address serves only two servers on one host |
| `prefill_data_parallel_size`, `decode_data_parallel_size` | each side's DP width; one not stated is `data_parallel_size`, else 1 |
| `decode_hops` | the decode side's `ipc_s`, `ipc_out_s` and `stream_s` |

vLLM's own MoRI-IO scheduler runs on both sides, and no KV moves (`kv.py`). A decode
step's reads start together, at the step's dispatch or the last read's end, the
later (where vLLM orders them after its compute stream, no earlier than the end of
the step before), each at the link's latency and bandwidth. The step starts at their
last end or the end of the step before, the later. At TP1 without DP vLLM runs the
worker in the engine core, so the reads hold the engine core too. Prefill keeps a
request's blocks until its `kv_read_done` arrives, and reports it sent with the first
step that ends at or after that.

A prefill-decode run refuses WRITE mode, another connector, a side served at a DP width
other than the run file's, unequal TP widths, `COMPASS_KV_CALL_LAW`, a
`kv_read_done_address` with another host or with no port from 1, and a link that states `serve_*` fields or
`nic_bandwidth_bytes_per_s`, which are fitted to ATOM's transfers. `vllm serve`
refuses each of these before it loads the model, except unequal TP widths: no server
knows the other side's until a decode step reads from it.

## The topology

`topology.py` declares the LPs from the run file: `traffic`, `frontend` (the API
server) and `engine`, or `engine-dp<r>` per rank and `coordinator` at
`data_parallel_size` 2 and above. TP workers belong to their engine core's LP. A
dense model's DP ranks step on their own, so no LP has members. Each hop's
lookahead is the run file's `admission_s`, `ipc_s`, `ipc_out_s` or `stream_s`.
On a prefill-decode run each deployment's LPs end in its side, `frontend-P` or
`engine-dp0-D`, traffic reaches them through the router's channels, and each decode
rank has a `kv_read_done` channel to each prefill rank.

## Checking the clock hooks

In the vLLM container:

    python -m compass.tools.clock_scan /usr/local/lib/python3.14/dist-packages/vllm --adapter vllm

prints `UNHOOKED_TIME_READS=0`.
