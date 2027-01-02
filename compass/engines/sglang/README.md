# Serving SGLang under a Compass run

SGLang v1.0.0 loads Compass through two of its plugin groups, named in
`compass/pyproject.toml`; installing the `compass-sim` distribution registers
both. `scripts/compass/acceptance/mvp_env.sh sglang` starts SGLang's pinned ROCm
image with no GPU device and installs Compass editable from this tree.

| Group | Entry | Under a run | Without one |
|---|---|---|---|
| `sglang.srt.plugins` | `compass.engines.sglang.plugin:general` | installs the clock hooks and registers the run's hooks with SGLang's hook registry (`HOOKS.md`) in every process SGLang starts, the DP controller's dispatch check among them | returns at once |
| `sglang.srt.platforms` | `compass.engines.sglang.plugin:platform` | names `Platform`, an out-of-tree platform answering the device of the run file's `machine` | returns None |

Where `SGLANG_PLUGINS` is set, it names `compass`, or SGLang skips the entries.

## The run's environment

Every process of the run, the authority and the SGLang server, reads:

- `ATOM_COMPASS_RUN`: the run file. Its `engine` is `sglang`; its `machine` is
  the machine spec; its `memory_readings` holds the entry measured on this
  deployment ("Memory readings"), whose member for each DP and TP rank sizes
  that rank's KV pool; its `data_parallel_size` is
  the server's `--dp-size`; its `load_balance_method` is the server's
  `--load-balance-method` (of a prefill-decode run, the decode server's),
  `round_robin` where absent. A prefill-decode run states more
  ("A prefill-decode run"), and a run priced by two fitted laws `step_linear`, `host`
  with `laws`, and `sglang_image` ("Step law and host law").
- `ATOM_COMPASS_CLOCK_ENDPOINT`: the authority's endpoint, `tcp://host:port`.

The authority starts first, over this adapter's topology:

    python -m compass.tools.authority --compass-run run.json \
        --compass-clock-endpoint tcp://127.0.0.1:5600

Then SGLang serves in the same environment:

    python -m sglang.launch_server --model-path Qwen/Qwen3-8B --skip-server-warmup

A run refuses a setting it does not simulate, by its name, before the server
starts its other processes, and the server exits (`plugin.check_server`). The
server's warmup request is not the run's traffic, so one of them is a start
without `--skip-server-warmup`. `--dp-size` must be the run file's width.

A run also refuses an SGLang that lacks a function or method Compass hooks.
SGLang itself only logs `Failed to apply hooks to <target>` and serves on
without the hook; under a run the server exits before it starts its other
processes, with an error naming every such target. An error in the adapter's
`general` entry, such as an invalid run file, ends the server the same way, with
its traceback; SGLang alone would log it and serve on without the hooks.

A run can also refuse midway, such as where a prefill has no price. The process
that refuses tells the clock why before SGLang kills its server, and every other
process of the run, the traffic client among them, ends on
`ClockAbort: <LP> ended the run: <error>`, such as `scheduler-D ended the run:
RuntimeError: ...`. The authority's last message is `the run ended before its
finish: <LP> ended the run: <error>`. A TP rank past the first is named after its
scheduler, `scheduler-D member TP rank 1`. The refused server's log has the
traceback. A server that ends without an error leaves `<LP> closed its connection`.

A DP run dispatches by the run file's `load_balance_method`: `round_robin`,
SGLang's default except on a prefill server, or `total_requests` or
`total_tokens`, which pick a rank from the loads the schedulers publish. A server
started with another `--load-balance-method` is refused, and so is a load-aware
method at DP width 1. In a prefill-decode run the method and the width are the
decode server's; a prefill server dispatches by `follow_bootstrap_room` alone.

Under a load-aware method each scheduler sends its loads to the DP controller
over SGLang's ZMQ transport, which a run turns on
(`SGLANG_LOAD_SNAPSHOT_USE_ZMQ`), in place of its default shared memory. On a
prefill server, whose controller reads no loads, a run turns it off. So a
load reaches the controller `ipc_s` after the scheduler publishes it, where
shared memory shows it at once. The difference matters only where the controller
reads within `ipc_s` of the publish, and it refreshes the loads it dispatches by at
most once every 20 ms.
SGLang's `DPBudget.update_budget` skips a load whose timestamp equals the last
one it took from that rank. A second load a rank publishes at the same simulated
time therefore changes nothing if the controller has already taken the first.
SGLang only logs a load it cannot send or read, and goes on dispatching by the
loads it has; under a run the server exits with an error.

## Memory readings

    python -m compass.engines.sglang.measure --gpu 0 --out DIR -- --model-path MODEL

starts `sglang.launch_server` with the arguments after `--` on the rocm-smi GPUs
`--gpu` lists, one a rank, stops it once it serves, and writes
`DIR/readings.json`: the `key` and the `members`, one a rank, that a run file's
`memory_readings` entry holds. A member holds what SGLang sizes its KV pool from:
the device memory free before the model load and after it, each the least over the
scheduler's ranks, the second less the simulated build's weights and buffers. SGLang runs
no forward before it sizes the pool, so a member's forward terms are 0. The command
refuses a GPU another process holds memory of, before the start or after it. SGLang's
image has a working `rocm-smi`, so its container needs no mount for one.

A serve takes the entry at its own key and refuses any other, naming each field that
differs. The key states the digest of the model's `config.json`, the widths, the
platform, and by name each server argument off its default, `--dtype` or
`--load-format` for example. `IDLE` of `memory.py` lists the arguments that leave the
readings alone, which the key does not state: `--mem-fraction-static` is one, so one
entry serves every fraction. The servers of a prefill-decode run take the entries of
their widths. The key also states each environment variable that sizes what torch's
allocator or RCCL holds on the device, or chooses RCCL's connections, off its default or
the value the image or SGLang's launch sets, whether the environment or a configuration
file of RCCL's sets it: `SIZING` of `compass/cost/measure.py`. It states no other:
measure with the environment the run stands for, and SGLang's own variables as its image's.
`compass/engines/vllm/README.md` says which readings to take again.

`scripts/compass/acceptance/mvp_sglang/` holds the readings `mvp.sh sglang` serves with, of
Qwen3-8B at 262144 tokens on one MI308X a rank, with the `config.json` that
`compass/engines/vllm/README.md` describes. Its `tp1_mi455-b0.json` is for a run file on the machine of
`tests/compass/machines/mi455-b0.json`, where no engine has started: MI308X's readings, `assumed`,
for `--attention-backend triton`, whose prefills multiply in fp32 there.

## The simulated serve

A run refuses, by name, a variable of SGLang, AITER, HIP or HSA that is not as SGLang's
ROCm image has it, `SGLANG_USE_AITER=0` or `HIP_LAUNCH_BLOCKING=1` for example: only the
names of SGLang's registry and those `FAMILIES` of `memory.py` covers are checked, but for
those its `IDLE_ENV` lists.
A run serves TP and DP over one pipeline stage with no drafter: it refuses
`--tokenizer-worker-num`, `--detokenizer-worker-num`, `--nnodes`, `--dcp-size`,
`--attn-cp-size`, `--scheduler-recv-interval` or `--pp-size` above 1, `--enable-layernorm-sp`,
`--moe-dense-tp-size` past one TP rank, `--cuda-graph-backend-prefill` `breakable` or `full`
except on a P/D decode server, `--disaggregation-decode-polling-interval` other than 1, DP
attention, speculative decoding, `SGLANG_RUST_SERVER`, `--grpc-port` or `SGLANG_GRPC_PORT`,
`--enable-two-batch-overlap`, LoRA, a KV cache off the device (`--enable-hierarchical-cache`,
`--enable-lmcache`, `--enable-flexkv`, `--enable-hisparse`,
`--enable-unified-cache-external-linker`, `--disaggregation-decode-enable-offload-kvcache`
or `--disaggregation-decode-retraction-backup host_pool`), the attention backend
`fa3`, whose package SGLang's ROCm image lacks, `--enable-symm-mem` past one TP rank,
whose allocator links to `libnccl`, which that image lacks too, and prefills of Sarvam's
MLA models on the attention backend `aiter`, which has no kernel for them, and any but
an MLA model on a gfx1250 with `aiter`, the default, and runs only with the run file's
`on_refusal` `abort`. The scheduler builds `runner.Worker` in
place of SGLang's worker. Its model runner builds the model on the meta device
and reads no weight. It sizes the KV pool by SGLang's own arithmetic over its
rank's memory readings, and holds no KV buffer, attention backend or graph.
In each process the run file's `machine` says, by its `device.arch` and
`device.capability`, whether the card is a gfx95 or a gfx1250 and which
quantization schemes it runs: the host may have no card.
SGLang resolves the server's arguments as on an AMD GPU: its own ROCm branch
picks each model's default attention backend, it scales `mem_fraction_static` by
its own factor for `aiter` where the context is over 8192, and an operator's
`--attention-backend` decides instead. Each step is priced by the step
roofline over the walk (`walk.py`) of the rank's model, or by
[two fitted laws](#step-law-and-host-law), on its DP rank's LP
clock, from the batch's projection (`project.py`). A decode is priced at the
size of the CUDA graph it replays, the smallest captured one that holds the
batch, or at its own size where it replays none. A rank's schedulers past TP
rank 0 step on the input rank 0 broadcasts, so they hold no clock and charge
nothing: rank 0 charges the step once. Every sampled token is the first of the
vocabulary that has text, as a client takes an empty reply for a failed one: only the
output's length, which the scheduler and the client set, is simulated.
A tied model's LM head is its embedding, priced as the head it is and once more as the lookup.
Under `--enable-fp32-lm-head` a head that is not quantized writes fp32 logits, which its all-gather
carries past one TP rank. Its product stays at the bf16 rate.
LongRoPE's rotary embedding costs 10 launches, 12 where it rotates part of the head.
DeepSeek's on a gfx942 or a gfx95 is aiter's: one launch, compiled or not, with the option below or without.
SGLang's own for DeepSeek's kind of `rope_scaling`, which DeepSeek takes on a gfx1250 and Sarvam on any GPU, costs 10, where the KV write does not rotate.
Compiled, SGLang's own costs two, with the option below or without, and one on a DeepSeek decode on a gfx1250, whose KV write rotates too.
A plain attention's KV write is a launch too, but a Qwen3 decode with a plain RoPE or an M-RoPE norms, rotates and writes in one,
and a plain RoPE's prefill norms and rotates in one, or in three under `--no-enable-fused-qk-norm-rope` or `--enable-deterministic-inference`.
Under `--rl-on-policy-target` each operator of a model's RMS norms, SiLU-and-multiply activation and
plain or M-RoPE rotary embedding is a launch, but for those it could skip, listed below. A Qwen3 then fuses none of the above, keeps its embedding and
what its norms write in fp32 and, if tied, casts its head's weight in a launch, unless its logits are fp32. Gemma's own norm stays one kernel,
as do those aiter runs for DeepSeek: its two latents', and one that also quantizes, for blocks under `weight_scale`.
GLM-4 MoE Lite's input norm also quantizes, for blocks under either scale name.
Linears in other blocks quantize their own input. A decode compiled by `--enable-torch-compile` runs its norms, activations and
rotary embeddings in PyTorch with or without the option: a norm or an activation in one launch, and any
rotary embedding but aiter's in two, one where K is as wide as Q.
A Qwen3's kernel that writes K and V stays one. The walk reads the option
from the rotary embedding, so that a model without one, or with LongRoPE's, keeps its price.
On Triton an fp8 one costs two more, with KV scales four or, on a prefill, six; one if compiled.
DeepSeek's two latent norms are one launch, with the bytes of both, but two on a gfx1250 and on a prefill that
multiplies up-projected keys: any on aiter, and on Triton one with nothing cached or in dense fp8.
A model scales its embedding, by a factor of 1 too, if its config holds an `embedding_multiplier` (Granite) or
a `scale_emb` (MiniCPM), or a true `mup_enabled` (AFMoE) or `use_mup` (TeleFLM). That is a launch of its bytes,
but at one TP rank a compiled Granite 4.0 or TeleFLM, whose layers declare stages, scales in the lookup's.
AFMoE's, MiniCPM's and Muse Glimmer's output gates cost their product and their sigmoid.
Past one TP rank the LM head's all-gather ends in a copy, which costs a launch floor in every mode, and is a view
where one row is sampled.
A MiniCPM's division of its last norm's output, over all the step's rows, is a launch of its bytes, compiled or not.
So are, over the sampled rows of the logits:

- A `logit_scale` on the model's logits processor that is not None, a 1 included, as Granite, Granite 4.0 and a TeleFLM
  with `use_mup` set. A compiled decode multiplies in the head's product, unless that writes fp32 logits of two
  rows or more. That is a lower bound: a launch of its own would add 4.6 us to 32 decodes of granite-4.0-350m
  at 512 tokens, at TP1 on one MI308X (0.51%).
- A soft cap, as Muse Glimmer's. It casts the logits to fp32 too, and past one TP rank takes the place of the copy.

An addition a decoder layer runs outside its modules is a launch, as the two of OLMo2, Granite and
Granite 4.0 are, and so is a scaling, as the two of Granite and Granite 4.0. A compiled decode launches
what a model, a layer or an attention writes in its own `forward` as an eager one does, and shares kernels only
inside a module, a layer's stage or a helper: seen on a card for Triton's attention, and read in the source for
aiter's. So a stage's norm runs the addition ahead of it. Granite 4.0 then launches its last addition and its
feed-forward scalings alone, EXAONE-4.0 adds in the norm ahead, and GLM-4 norms an attention's output in the next norm's kernel.
These attentions launch more around their rotary embedding, by the table `AROUND` of `walk.py`:

- EXAONE-4.0, SDAR, MOSS-VL, AFMoE and Muse Glimmer, also in layers that rotate nothing, and a Qwen3
  step that no kernel fuses copy Q and K ahead of their norms, where a step has more than one token.
  A compiled decode fuses all but MOSS-VL's into the norms. A Muse Glimmer whose `use_qk_norm` is false makes none.
- OLMo2 norms Q and K in eight launches each, and copies both first, where a step has more than one
  token: at one TP rank inside the norm, so for a launch and no bytes. Past one rank each is copied for
  the all-gather, and the gathered whole again inside the norm. A compiled decode runs one launch a norm,
  with the copy inside it. The copy ahead of the gather stays a launch.
- MiniCPM casts Q and K to fp32, rotates them in it, and casts them back. An eager step is priced these
  where a hand-written kernel rotates, which reads the table in Q's dtype: in bf16 it would write other numbers.
- Ministral-3 scales Q by its positions, in eight launches, three if compiled. A `llama_4_scaling_beta` of 0.0, as
  Devstral-2-123B's, runs them for nothing: SGLang could skip them, so they are not priced (below).
- MiniCPM3 copies its latents in and out, priced at five launches, or three for one token. SGLang runs
  two more, compiled or not (below).

An M-RoPE of one position a token, a text model's, rotates in 14 launches, unless compiled,
and in 16 where it rotates part of the head.
What a `forward` of any other class launches between its modules is not priced.

Simulated MLA decodes and prefills on Triton are far too fast. For MiniCPM3-4B at TP1
on one MI308X, 32 decodes at 8k context take 0.0110 s where SGLang takes 0.1104 s, and
an 8k prefill 0.725 s where it takes 2.697 s. Most of the gap is SGLang's attention
kernels, which run far below the roofline's rates.

SGLang also runs work that it could skip, the first two for an MLA model on aiter:

- On a gfx95 card it prefills at the next head count in its own table, which lacks
  some that aiter takes: 12 heads run as 16. Priced.
- Over a cached prefix it projects the new tokens' keys and values twice and drops the
  first result, up to 131072 context tokens a batch. Not priced: for DeepSeek-V3 cut to
  4 dense layers on MI355X, 2k tokens over 6k cached would take 0.00017 s more than
  their 0.008520 s.
- It scales Devstral-2-123B's Q by 1, in eight launches a layer, for a `llama_4_scaling_beta` of
  0.0 (#6668). Not priced: at TP1 on one MI308X, a prefill of 8192 tokens would take 8.99 ms more
  (0.19%), and 32 decodes at 8192 tokens, not compiled, 1.27 ms more (2.52%).
- It casts a bf16 head's logits to fp32 in a launch of their own (#6872), where at one TP rank its samplers take
  bf16 ones, and past one the all-gather's copy could cast them. Not priced: at TP1 on one MI308X,
  32 decodes of Qwen3-8B at 512 tokens would take 8.1 us more (0.18%), and of granite-4.0-350m, compiled,
  6.0 us more (0.66%).
- It copies the logits gathered from an fp32 head into its decode graph's buffer (#6872), which the gather could
  write. Not priced: at TP2 on MI308X, 32 decodes of Qwen3-8B at 512 tokens would take 10.2 us more (0.37%).
- It writes MiniCPM3's joins of Q and of K in two launches each, where one `torch.cat` would do. Not
  priced: 32 compiled decodes of MiniCPM3-4B at 512 tokens, at TP1 on one MI308X, would take 217.6 us
  more (4.2%). Its eager steps leave out the same two launches a layer.
- On Triton it writes the up-projected K of a DeepSeek prefill in two launches, where one `torch.cat` would
  do. Not priced: on one MI308X, a prefill of 512 tokens by DeepSeek-V3, cut to 4 dense layers of 12 heads,
  would take 7.0 us more (0.17%).
- On Triton and aiter a DeepSeek prefill copies Q's rotated half back into Q after SGLang's own rotary embedding for a
  `rope_scaling`, whose add could write it there. Not priced: on one MI455X B0, the prefill above would take
  5.8 us more (1.5%). After aiter's, which rotates Q in place, PyTorch launches no such copy.
- aiter's rotary embedding for DeepSeek's kind of `rope_scaling` clones the rotated K on a step of one token, in one
  launch a layer. A decode then joins K into a new tensor, and could read the rotated K itself. Not priced: on one
  MI308X, a decode of one row at 512 tokens by DeepSeek-V3, cut to 3 dense layers, not compiled, would take 5.3 us more (0.6%).
- It joins the rotated Q and K of a LongRoPE or an M-RoPE each with the part of the head left as it was (#6899), which is
  empty where the whole head rotates. Not priced there: 32 decodes of MiniCPM4-8B at 512 tokens, at TP1 on one MI308X,
  not compiled, would take 112.3 us more (2.3%).
  The same holds for a plain rotary embedding under `--rl-on-policy-target` (#6907), whose 32 such decodes of Qwen3-8B
  would take 126.4 us more (1.8%).
- Where it rotates in PyTorch it derives the same cos and sin from the positions in every layer, and casts Q and K, a
  Qwen3's, a MiniCPM's or a DeepSeek's, in launches beside the rotation, which could cast them (#6945, #6958, #6978).
  Not priced: those 32 decodes of MiniCPM4-8B would take 561.6 us more (11.3%), and 256.7 us for the casts (5.2%), and
  those of Qwen3-8B 189.5 us more (2.7%). Nor is one layer's read of the table, 1.8 us a step: a kernel that takes the
  positions, as a plain rotary embedding's does, reads it itself.

A request for its prompt's logprobs, by `return_logprob` with a `logprob_start_len`
inside the prompt or by a completion's `echo` with `logprobs`, stops the run at its
first step, and every other request with it: no LM head over a prompt's rows is
priced. So does a request for output logprobs that SGLang retracts, where its new
prefill reads the LM head over more than one of its output's rows.

The logprobs of an output are stand-ins, as its tokens are: each token has logprob
0.0, and the lists of top tokens and of chosen token ids are empty, whatever the
request asks for. Behind P/D the first token's list of top tokens is not empty: the
decode server fills it from its transfer buffer, with token 0 at logprob 0.0.
A request with a `beam_width` above 1, which would search over those lists, is
refused with HTTP 400, and the server keeps serving. If it asks for a stream, it gets
HTTP 200, then one abort event with status 400.

Their GPU work is priced: where one request of a batch asks, SGLang's sampler computes
them for every row of the batch. `roofline.logprobs` is a log over the row's fp32 logits
and a clamp in place, each reading and writing the whole vocabulary, and, where a request
asks for top tokens, a top-k of the most any asks for. No card has measured it, and the
host work on the lists is not priced. It is too high for a batch whose requests all have
`max_new_tokens: 0`, which runs no clamp, and no log unless one asks for top tokens or ids.

Only chat and completion requests are priced. A request to a scoring, rerank or
embedding endpoint is refused with HTTP 400 naming it, and the server keeps serving.
So are a transcription, `/start_profile`, `/stop_profile`, and a `/pause_generation` in
a mode other than its default, `abort`, which would stop the run's clock.
So is a control request that the run's traffic did not send, such as a user's
`/flush_cache`. `/server_info` answers without asking the schedulers, so its
`internal_states` is empty.

Under SGLang's default overlap schedule the scheduler launches a step before it
reads the last one's result. A step starts at the later of its launch and the
last step's end, and the scheduler reads its result at its own end, so host time
delays a step only where it outlasts the one before. With
`--disable-overlap-schedule` it reads the step it has just launched, so all of its
host time falls between steps.

A run without laws leaves out the host time of SGLang's own work beyond the tokenizer's calls: each
scheduler's intake, scheduling, launch and result processing, its passes that run
nothing or hold a prefill, and the work of the API server, tokenizer manager and
detokenizer. [Measured](https://github.com/jgong5/ATOM/issues/6046#issuecomment-8098131490)
on a real TP1 serve of Qwen3-8B on one MI308X card, at 1, 8 and 32 streams of 1000-token
prompts, each a 221 ms prefill:

- The scheduler spends 2.2 to 2.8 ms a decode and 43 to 56 ms a prefill, nearly all of
  it while the GPU runs. A run misses the rest: 2.7 ms before an idle server's first
  token, and 0.2 to 0.3 ms a decode on average.
- The other processes add about 3.5 ms before that first token, by subtraction. A run
  charges part of it: the run file's hops and, by the `host` entry's `tokenizer` term,
  the detokenizer's decodes. No encode is in it, since the prompts were token ids.

The laws below price the scheduler's part, and the `host` entry's `http_intake` the API
server's part of a chat or completion request. Nothing prices the rest. With
`--sleep-on-idle` a real idle server also wakes about 15 us later than one that spins, by a
[ZMQ loopback probe](https://github.com/jgong5/ATOM/pull/6040#issuecomment-8091871559).

Any run, with laws or without, leaves out a wait on `aiter` with a model other than an MLA one, an
inefficiency of SGLang's that Compass does not price
([#6144](https://github.com/jgong5/ATOM/issues/6144)): launching a prefill waits for the step before it to end.
SGLang pads the KV indices with `masked_fill_`, given the value as a tensor, and PyTorch reads
that value on the host; in a [control](https://github.com/jgong5/ATOM/pull/6149) a fill that
reads nothing there does not wait. As read on the serve above, the launch returns about 39 ms
after that step ends, and only then does the step's result go out. A run without laws charges no
launch and sends the result as the step ends, so the serve sends it about 39 ms later. The host law
charges the launch and not the wait, whose own share, against a launch that does not wait, is
[computed](https://github.com/jgong5/ATOM/issues/6144), not read:

- That step's result is late by a median of 11 to 12 ms if it was a decode and 39 to 40 ms if
  it was a prefill.
- A prefill shorter than its own launch ends late: at one new token, by about 29 ms behind a
  long prefill and 11 to 12 ms behind a decode. The device loses this time at each such
  prefill, so it adds up.

The tokenizer manager, the detokenizer, the DP controller and each DP rank's
scheduler install their LP's runtime as they are constructed; their sockets
carry SGLang's msgpack frames, whatever `SGLANG_USE_PICKLE_IPC` says.

## Step law and host law

    step_linear: {..., sglang_key: {...}, node: {host: ..., cards: [...]}}
    host: {key: {...}, node: {...}, laws: {graph_decode: {E: [...], W_launch: [...], W_post: [...], W_graph: [...]},
           eager_decode: {...}, prefill: {...}, idle: {E: [...]}},
           http_intake: {fixed_s: 0.0010, per_byte_s: 1.0e-8, idle_s: 0.0014, bytes: [1900, 28000]}}
    sglang_image: sha256:...

With both laws a server takes no step roofline, and its scheduler's own time is charged. Three
commands make them, in the image they are for:

    python -m compass.engines.sglang.operators --gpu G --host H --image DIGEST --model MODEL \
        --out FILE SERVER_ARGS
    python -m compass.engines.sglang.record --gpu G --host H --image DIGEST --out DIR -- SERVER_ARGS
    python -m compass.engines.sglang.fit DIR ... --operators FILE --out LAWS

`operators` times a layer's matrix products at each row count, which the step law reads. It
takes the serve's own flags, `--context-length` among them. `record` serves on the card and
times each step on the device and the host until it is stopped; the traffic is yours to send.
`fit` writes `LAWS/step_linear.json` and `LAWS/host.json`, the run file's `step_linear` and `host`.
`record` also reads the host's CPUs, and `fit` leaves a free step that met a burst of them
out of the host law. It fits every free step of a recording without those readings, and says so.

`step_linear` gives a step's device seconds `D`: its products as `operators` states them,
and a fitted price of its rows. It has a vector for a decode that replays a graph, one for a
decode that replays none and one for a step with a prompt, over
[vLLM's columns](../vllm/README.md#step-law-and-host-law) of the same names, a prompt step's as plain
sums, `k` = 1. A decode that replays a graph is priced at the graph's
rows, its padding ones last at one token of context. A run refuses a decode of a kind the
recordings lack, so let them hold batches past the largest graph too, their rows, longest and
mean context drawn apart. A decode's `D` also holds the device's time between two steps back to back,
the median of its kind's, less the recorder's own part. A prompt step's does not. `fit` picks
the decode vectors' one `k` from two recordings or more, and takes 1 with one. `slots` in the law
says why for decodes and prompts.
A prompt step pays for one pass over its longest cached context beside its new times cached tokens, and one too
short to fill the card costs that whole pass. So its vector has two columns: `longest_cached`, that context, and
`longest_excess`, what that context exceeds the step's new times cached tokens over `at_once` by, at least 0. `fit` picks
`at_once` by the held-out errors of two recordings or more; with one it is 0, and so is the column.
A law fitted before these columns or vectors is refused: fit it again. One with no `graph` vector is
refused as a server that replays graphs starts; one from a recording without the time between steps loads and
leaves it out. A step priced outside the recorded range logs
`compass step extrapolated:` and the price's source.

`host.laws` gives the scheduler's seconds, each a coefficient on the step, its tokens and
its requests: `E` of a pass before its launch, intake included, `W_launch` over the launch,
and `W_post` from a result's arrival. SGLang's own loop runs, so a result is read where the
schedule puts it: the step before's under the overlap schedule, the step's own without it.
`W_graph` is the part of `W_launch` before the step's first kernel: its graph, or an eager step's
first after its attention metadata. A step launched on an idle card starts there. A law without
it, as one fitted on an older recording, starts such a step at its launch.

    launch = now + E
    return = launch + W_launch
    end    = max(max(launch + W_graph, end of the step before) + D, return)
    read   = max(return, end of the step read), then W_post

A pass that launches nothing takes one `E` of `idle`: one that only reads, before the read,
and one that holds a prefill (`--enable-prefill-delayer`) with nothing else to run. A server
with nothing to do waits on its clock and is charged nothing.

`host.http_intake` gives the API server's seconds to take in a chat or completion request, from
the call of its app to its send to the scheduler: `idle_s` and `per_byte_s` a byte of its body, or
`fixed_s` in place of `idle_s` behind another request. The server takes requests in one after
another, so a run starts the first of a burst alone on an idle server. A real one started two in
3 of 24 passes (#6046), which no term states. `record` stamps each request, and `fit` states the
term where `DIR` holds enough of two kinds, else prints why not:

- Lone requests with bodies of several sizes, each sent once the one before has ended.
- Bursts of requests sent at once, to a server with nothing running.

The term is the CPU time of the server's event loop. It leaves out a chat template's render, which
SGLang runs in a pool job, the wait for that job, and every encode, which `tokenizer` prices. A
request that sends nothing (`/tokenize`'s, or one refused) or sends more than once is not fitted
on, nor is a request or burst it ran beside. A body outside `bytes` is charged by the same line,
with a warning. `/generate` requests are not stamped, and are charged as the others. Requests over
gRPC are not stamped either, and a run refuses their server.

Nothing charges the render. It grows with the messages, more than with the tokens. One thread of a
Xeon Platinum 8480C renders Qwen3-8B's template in these ms, each the median of 50:

| Prompt tokens | 1 message | 13 | 29 | 99 |
|---|---|---|---|---|
| 1,000 | 0.08 | 0.31 | 0.60 | 1.89 |
| 10,000 | 0.11 | 0.35 | 0.66 | 1.92 |

The conversation `mvp.sh` sends is at 17 messages and 85,000 tokens in its tenth request, the last a
recorded 60 s run has completed, and that render takes 0.6 to 0.7 ms. The job's copies of its messages,
which nothing charges either, add 0.2 ms. By 30 messages and 114,000 tokens the render takes 1.08 ms.
SGLang renders the template once as it starts, so no request pays the 19 ms of its compile.

`sglang_image` is the digest of the image the simulated serve runs in. The server compares
it, and the rest of the start, with each law's key (`laws.key`, `laws.host_key`), and
refuses the run naming each field that differs. Each key states the variables of `SIZING`
(Memory readings, above) off their default. Above one TP rank it also states those of
`CHOOSING` that are set, even to an empty value or unread by SGLang's RCCL, but for
`NCCL_GRAPH_REGISTER` at `0`, which SGLang sets itself, and refuses `NCCL_NET_DISABLE_INTRA`
or `RCCL_P2P_NET_DISABLE` off its default of `1`. Record again a law made above one TP
rank whose key misses one that was set: it still prices a start without it.

The host law's key states the schedule, so
each schedule needs its own recording. Without overlap a graph's step starts on an idle
card and gives no `D`: name that recording first and one of the same server with overlap
after it. `fit` takes `D` from both, and the host law and `http_intake` from the first's
schedule. The host CPU is the host law's own and refuses nothing. Each server of a prefill-decode
pair takes the one entry of `step_linear` and of `host` whose key names its side, so a pair's run
file lists two of each; a side with none or two is refused by name. Refused too: one law without the
other, `step_roofline: true` beside them, laws with no `sglang_image`, and laws of two
nodes or of none.

By these laws a run is still off by the following, of Qwen3-8B on one MI308X:

| Cause | A run is off by |
|---|---|
| A prompt's launch waits for the step before (#6144, above) | The earlier result is early by 11 to 12 ms after a decode and 39 to 40 after a prompt. A short prompt behind a cached prefix ends early too, by the same wait: also where its launch sets its end |
| An idle server's prompt step, beyond the 1.1 ms its `W_graph` states | 0.5 to 1.6 ms early, cause not isolated |
| A prompt step of 5 to 16 tokens on an idle card ([#6890](https://github.com/jgong5/ATOM/issues/6890)) | [2.1 to 2.6 ms early](https://github.com/jgong5/ATOM/issues/6890#issuecomment-8251305215): on this card aiter has a tuned kernel for this model's qkv product at 8 and 16 rows alone, and checks and converts its arguments again at each of the 36 calls, which is most of the error |
| A prompt step of one token on an idle card ([#6928](https://github.com/jgong5/ATOM/issues/6928)) | 2 to 3 ms late: for a checkpoint with a `rope_scaling`, as the recorded one's YaRN, SGLang copies the queries and keys at each layer before it norms them, from two tokens on, 72 launches a step |
| Scattered KV pages ([#6228](https://github.com/jgong5/ATOM/issues/6228)) | Cheap: 46 ms of a 10,137-token prompt's 1,276 |
| The step law's columns say how uneven a batch is, not which kernel ran, [read on three serves of decodes and one of prompts](https://github.com/jgong5/ATOM/issues/6481) | Decode steps 3.1% at p90, those in a graph of over 34 rows 7.5%, prompt steps 13.4% at p90 held out, the slowest tenth of them 8.3%, those whose requests all have one new token 21.7%, and one prompt of 256 to 3,072 new tokens behind 25,000 to 120,000 cached 11.9% |
| A prompt alone in its step costs less for each new token times a cached one the longer it is: 9.1 ns at 641 to 767 new tokens, 6.2 past 3,072. The law has one price, 6.9, by the many of 256 to 3,072 ([#6888](https://github.com/jgong5/ATOM/issues/6888)) | One of over 3,072 new tokens behind 20,000 cached or more is priced 8.4% long at the median, 0.46 s, and 11.0% at most |
| Another card of the same model ([#6171](https://github.com/jgong5/ATOM/issues/6171)) | Decode attention timed alone differed by 3 to 5% between two cards |
| The recording's own slow launches, over 1.3 times their kind's median | They stay in the fit. In one recording they were 8.1% of the graph decodes, 3.2% of the eager and 4.8% of the prompt steps, against 9.9, 2.7 and 3.3% with no step held |
| A recording whose prefix tree is deep | `W_post` of a step that ends a request grows with SGLang's prefix tree, [about 0.05 ms a node](https://github.com/jgong5/ATOM/issues/6203#issuecomment-8141210628), so a law fitted on one reads dear on a serve with a shallow tree |

No law prices the tokenizer: state the `tokenizer` term by hand in the `host` entry, beside
`laws`. A kind it lacks costs 0 s, encodes among them.

## The tokenizer

    host: {key: ..., tokenizer: {backend: fast, fingerprint: ..., encode: ..., encode_batch: ...,
           decode: ..., decode_batch: {fixed_s: 4.0e-6, row_s: 1.5e-6, tokens_per_s: 5.0e+6}}}

The run file's `host` entry's `tokenizer` term charges the calls SGLang makes of its
Hugging Face tokenizer. The API server's advance the frontend LP, in a request's
conversion job or on the event loop; the detokenizer's advance the `detokenizer` LP
before it sends the output; and the scheduler's advance its rank's scheduler LP.

| Kind | What it prices |
|---|---|
| `encode` | one text encoded: a chat prompt, a completion's text, one uncached prompt segment left whole |
| `encode_batch` | several in one call: the pieces of a long chat prompt or segment, several uncached segments, a request's texts under `--enable-tokenizer-batch-encode` |
| `decode` | one row of ids decoded, over the token counts its `tokens` range holds: a one-stream batch, every row under `--disable-tokenizer-batch-decode`, and each decode of the scheduler's |
| `decode_batch` | several rows decoded in one call: `fixed_s`, `row_s` a row, and the ids of all rows at `tokens_per_s`. The detokenizer makes two calls for a batch of streams, one over the ids that surround the new ones and one over those with the new ones |

A kind the term lacks is charged 0 s, and one warning before the server starts names
it. A one-row decode outside `tokens` is charged 0 s; the first one warns. SGLang's own
encodes as its app starts are not charged. Without a term nothing is hooked.

Known gap: the first prompt of 32,768 characters or more costs a server about 210 ms once,
while SGLang builds its plan for splitting prompts. No term holds it. Under a Python chat
template the first chat prompt of any length builds it: 245 ms for 8 characters.

No recorder fits `decode_batch`: time it on the host the entry's `key` names, with
the model's tokenizer, and state it by hand. Time `batch_decode` of 2, 8 and 64 rows of
5 ids and of 10 ids. The slope in the rows gives `row_s`, the slope in the ids
`tokens_per_s`, and the rest is `fixed_s`.

SGLang encodes a Python chat template's prompt in segments, and splits the long ones
whatever the host's speed or `TOKENIZERS_PARALLELISM`. Of other long prompts it times the
first it splits, and splits no more if that batch seems to have run on one CPU. Under a
term a run decides without the timing: it splits these prompts unless
`TOKENIZERS_PARALLELISM` turns the tokenizers library's threads off. So a run splits them
all where a real server with too few free CPUs stops after the first.

With a term stated, a server refuses `--skip-tokenizer-init`,
`--enable-dynamic-batch-tokenizer` and a `--tokenizer-backend` other than `huggingface`.

A scheduler decodes a request's last few ids at each step to look for a stop, and once
more before it streams them, to hold back the start of a stop string. It makes the first
only for a request with stop strings or a stop regex, the second only for one with stop
strings. Every TP rank makes them at once and rank 0 alone holds a clock, so they are
charged once.

## The topology

`topology.py` declares the LPs from the run file: `traffic`, `frontend` (the
HTTP server and its tokenizer manager), `detokenizer`, and `scheduler`, or
`scheduler-dp<r>` per rank and `controller` at `data_parallel_size` 2 and
above. A rank's TP schedulers belong to its LP. A dense model's DP ranks step
on their own, so no LP has members. A scheduler sends its outputs through the
detokenizer, and sends aborts, control replies and health-check answers to the
frontend directly. Each hop's lookahead is the run file's `admission_s`,
`ipc_s`, `ipc_out_s` or `stream_s`. The DP controller hands requests to the
ranks as it dispatches. Under a load-aware `load_balance_method` each rank's
scheduler also has a channel `load#dp<r>` to the controller at `ipc_s`. It is
quiet: the controller reads a load at its next pass, and a load ends its idle
wait only when no other message would. In a prefill-decode run only the decode
server has these channels.

## A prefill-decode run

A run file that states `router_s` describes one prefill server and one decode
server behind `atomesh`, which sends each request to both and runs as LP
`router`. Each server has the LPs above with `-P` or `-D` after the name, and
each scheduler has a KV channel to every scheduler of the other side. Such a
run file states:

- `router_s` and `router_in_s`: the router's hops.
- `kv_write_req_s`: the hop decode's page request takes to prefill.
- `kv_link`: the machine spec's link a KV write is priced on.
- `prefill_data_parallel_size`, `decode_data_parallel_size`: each server's
  `--dp-size`, `data_parallel_size` where absent.
- `prefill_kv_address`, `decode_kv_address`: both or neither. Each is the
  `tcp://host:port` where that server's first DP rank receives KV messages, and
  each further rank takes the next port. `host` is a numeric IPv4 address of the
  server's own host that the other server reaches, not `0.0.0.0`; a loopback
  address serves only two servers on one host. Without them the KV messages
  use Unix sockets, and both servers must run on one host, in one network
  namespace.

Both servers read the one run file, and each takes its side from
`--disaggregation-mode`. On two hosts, `ATOM_COMPASS_CLOCK_ENDPOINT` names the
authority's endpoint at an address both servers, the router and the benchmark
client reach. The KV messages do not use the bootstrap port. A prefill server's
DP controller dispatches by `follow_bootstrap_room`, SGLang's default there; a
decode server's by the run file's `load_balance_method`. `/health` and `/server_info`, which `atomesh`
reads as it registers a server, answer without asking the schedulers.

`kv.py` stands in for the transfer backend. No KV moves: a request's write
starts at prefill's last send, takes the time `compass/cost/kv_transfer.py`
gives its pages, and reaches decode with prefill's metadata row at its end. An
aborted request's pages stay held on decode until prefill acknowledges the
abort, after any write in flight. The metadata row's own bytes are not priced.
A request whose other side does not come fails at SGLang's own timeout, on the
simulated clock: after `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` seconds on
prefill, and `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` seconds after it asked for
its pages on decode, which then tells prefill as an abort does. Both default to
300.

A server refuses a `--disaggregation-transfer-backend` other than `mooncake`,
SGLang's default, `--disaggregation-enable-kv-checksum`,
`--disaggregation-decode-allocation-policy prefill_complete`,
`COMPASS_KV_CALL_LAW`, and a link with `serve_*` fields or
`nic_bandwidth_bytes_per_s`. A prefill server also refuses the settings that
make it poll while a step runs:
`SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING`,
`SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING` and
`SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING`. A run stops where decode
retracts a request and asks prefill to compute it again, which SGLang does over
an HTTP request no channel carries. It also stops where a decode server whose KV pool
is full retracts a request and copies its KV to the host, SGLang's default on AMD: the
error names the options that avoid it.

## Checking the clock hooks

In the SGLang container:

    PYTHONPATH=/sgl-workspace/sglang/python \
        python -m compass.tools.clock_scan /sgl-workspace/sglang/python/sglang --adapter sglang

prints `UNHOOKED_TIME_READS=0`. SGLang is installed editable and `sglang.srt`
has no `__init__.py`, so the scan names its modules only with the source on
`sys.path`.
