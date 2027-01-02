# SPDX-License-Identifier: MIT
"""One rank's meta build, read as the modules the step roofline prices.

`walk(tree)` goes down the tree from its root by ATOM module class, matched by
name so the walk imports none of them, and hands
back one `Module` per module that works on a step, its dims read off the
module's own per-rank parameter shapes and attributes:

- a linear class (`LinearBase`, `torch.nn.Linear`): a GEMM of its weight,
  joining an all-reduce over its TP group when it reduces its result, or
  when the Kimi-K3 layer around it all-reduces its partial sum right after
  it (`_reduced_after`), its
  input width counting both elements of each byte an fp4 weight packs. A
  weight that is not a matrix is the kernel of a depthwise causal convolution
  (GDN keeps its `conv1d` in a column-parallel linear): one pass over its
  channels.
- `VocabParallelEmbedding`, `ParallelLMHead`: a lookup and its all-reduce; a
  GEMM and its all-gather. A target's at TP 1 under a data-parallel group
  that shards its vocabulary on a decode (`_dp_head`) carries that group's
  width and the logits a row its exchange holds. After it, the pick of the ids where
  one TP rank holds the vocabulary (`Sampler`, or `topk_select` on a verify's rows),
  and with a drafter the launch that accepts a verify's drafts (`_verify_ids_kernel`,
  or `RejectionSampler`'s), after the two a sampled one by the probability ratio needs
  before it (`_ratio_sample`): the statistics of the rows its drafts are held to, then
  the draw from one row a request, its bonus or its first refused.
- `RMSNorm`, `GemmaRMSNorm`, `RMSNormGated`, `LayerNorm`: one pass over the
  weight's width; one built with `fused_allreduce` joins its all-reduce
  inside the norm, and so do the norms MiniMax-M3's decoder reduces the
  sub-layer before them in: a decoder layer's two, but the first layer's
  input norm, and the model's final norm.
- `aiter`'s `RotaryEmbedding`: one pass over `rotary_dim`, once for every
  module that holds it.
- `Attention` (not MLA), `LinearAttention`: attention over the step's rows,
  at their own heads and dims, the second with the checkpoint images a prefill
  writes; neither is gone into. An `Attention` with a
  sliding window carries it, and whether a prefill reads its whole context,
  as it does but under unified attention; one whose model plugs in an impl
  other than ATOM's dense `PagedAttentionImpl` is unclassified, but
  MiniMax-M3's dense one (`MiniMaxM3DenseAttentionImpl`), the dense kernels
  on the step's scheduled rows, priced as the dense one, and its sparse one
  (`SparseMHAPagedAttentionImpl`): attention over the
  blocks each query selects, with its indexer's scoring where the layer does
  not reuse an earlier layer's selection, the KV and index keys at their
  caches' formats, an FP4 one (MXFP4 or NVFP4) as FP4, its Q in e4m3 over an
  MXFP4 KV cache; under indexer context parallelism, the group's width,
  over which a decode row scores every index head on a share of its
  context. A layer that reuses the selection runs no indexer norm.
- `Attention` over MLA: its attention kernels, at the rank's heads, the
  heads the decode kernel pads them to, and the latent, rope, no-rope and
  value widths, the KV at the cache's format. Its up-projection linear
  (`kv_b_proj`) is priced as that projection, not as a GEMM: absorbed into
  two batched GEMMs on a decode step, over each request's context on a
  prefill one, gathered out of the cache where the prefill holds cached
  tokens, the cached ones alone past ATOM's `attn_prefill_chunk_size`.
  MLA whose KV is sharded over a decode context-parallel group, with query
  replication, the projection before the merge and the all-to-all merge
  (Kimi-K3's at DCP8, GLM-5.3's at DCP4 and DCP8), carries the group: its
  decode kernel runs the group's heads over this rank's share of the
  entries, its absorbed products run at the group's heads, and its query
  projection (`Module.qrep`) at the group's heads on a decode row and this
  rank's on a prefill one. Sparse MLA in its model's own attention
  (DeepSeek-V3.2's and GLM-5.3's `DeepseekV2MLAAttention`, GLM-5-Next's
  `Glm5NextMLAAttention`, Kimi-K3.1's DSA layers' `KimiFullAttention`)
  carries the top k each query attends, its up-projection too, and under
  that group the bound on a prefill's "kv" transport (`_sparse`), which a
  bf16 cache, Kimi-K3.1's, never takes. Dense MLA runs its prefill
  attention in fp8 where `ATOM_USE_FLYDSL_FP8_PREFILL_ATTN` asks for
  FlyDSL's fp8 kernel and it serves the layer (`_fp8_prefill`), bf16 where
  ATOM falls back; its chunked context path's gather then writes K and V
  in fp8 where FlyDSL's gather serves it (`_kv_out`). MLA under a decode
  context-parallel group in any other form; sparse MLA in any other
  attention, under prefill context parallelism, over the Triton decode or
  the shuffled cache, with its prefill query replicated
  (`ATOM_DCP_PREFILL_QREP`), or with that fp8 prefill asked for; and the
  fp4 form `ATOM_USE_TRITON_MXFP4_BMM` switches on, are unclassified.
- DeepSeek-V3.2's `Indexer` in its own attention (GLM-5.3's too) and in
  Kimi-K3.1's DSA layers, priced and then gone into: its scoring, at its
  heads, head dim and top k, its index cache's format and the decode
  context-parallel group that cache is sharded over, and its top k, a
  kernel of its own (`dsa_topk`). Its key norm
  and rotary run inside its key write where that write is fused
  (`_inside`: GLM-5.3's default, and Kimi-K3.1's NoPE write, which has no
  rotary), else as a norm and a rotary; its cache prices nothing, as
  GLM-5-Next's below. Kimi-K3.1's projects its key and head weights in its
  attention's fused q_a projection (`external_k_weights`), priced as that
  linear, and runs on every DSA layer. One whose layer reuses an earlier
  layer's selection (`skip_topk`) runs nothing; one under prefill context
  parallelism, or in any other attention, is unclassified. An MTP
  drafter's runs in its first pass alone where the later passes share its
  selection (`_mtp_shares_selection`), GLM-5-Next's too.
- `SiluAndMul`, Kimi-K3's `SituAndMul`: the input width of the one
  row-parallel linear beside it.
- Kimi-K3's `KimiKDAAttention` (GLM-5.3-Flash's too), priced and then gone
  into: one causal convolution over its q, k and v channels, and its KDA
  recurrence, at the rank's heads and head dim and the state pool's format.
  Its in-projection is one GEMM, its beta and forget-gate projections folded
  into it after load; its q, k and v convolutions run as the one. Its
  `KimiRMSNormGated` normalizes each head of a token by its gate.
- Kimi-K3's `KimiFullAttention`, priced and then gone into: the sigmoid gate on
  its attention's output (`act`), one launch, which quantizes for an fp8 `o_proj`.
  Qwen3-Next's `Qwen3NextAttention` (Qwen3.5's too) likewise, where it has a gate.
- Qwen3-Next's `Qwen3NextSparseMoeBlock` (Qwen3.5's too), where its shared
  expert runs apart from the routed ones: its output gated and added to theirs
  (`act`), one launch, then gone into.
- The MoE blocks of DeepSeek-V3 (Kimi-K2's and GLM-5.2's too), V4, GLM-4.5,
  GLM-5-Next and MiniMax-M3, where they add a shared expert run apart to the
  routed ones in a launch of its own (`_sums_shared`): that sum (`act`), then
  gone into. Kimi-K3's never do: the next layer's `AttnRes` takes both.
- Kimi-K3's `MergedBF16Linears`, a latent MoE block's `front_proj`: nothing.
  It runs the shared experts' gate-up projection, the router gate and the
  routed down-projection as one BF16 GEMM over their weights stacked by rows
  (upstream PR 3637), and those three, still the block's children, are priced
  as before: the same FLOPs and weight bytes, the input read once, not three
  times.
- Kimi-K3's `AttnRes`: nothing. Its norms and projection are its layer's (or
  the model's) own, priced there; they run in it alone, and the norm that scores
  a mix reads the stored blocks it mixes (`_mixed`). A draft that reads a
  layer's mixture (`KimiK3DSparkGQA`) has the next layer's run once more.
- a plain `torch.nn.Linear` or a `ReplicatedLinear` with fp32 weights (a router
  gate): a GEMM of its weight, its input and output in fp32.
- a torch or transformers activation module, the vision towers and the
  projectors that run on their output alone, a NoPE model's identity rotary,
  and V4's rotary tables: nothing. ATOM's text
  stacks call no bare activation module (GDN holds one it never calls), the
  backend refuses a step with images, and V4 reads its tables inside the
  attention and compressor kernels.
- `PPMissingLayer`, which a pipeline stage holds where another stage runs the
  layer, and a `VocabParallelEmbedding` on any stage but the first, which a
  tied last stage holds only to load its LM head from: nothing.

DeepSeek-V4's modules, each priced and then gone into:

- `DeepseekV4Model`: its `hc_head`, which reduces each row's residual copies
  by the model's own mixing weights before the final norm and the LM head
  (`DeepseekV4ForCausalLM.compute_logits`, a method of the LM head, not a
  module). It and the final norm run in `compute_logits` alone, on a step
  whose LM head samples (`Module.logits`). And the launch that writes the KV
  indices its layers read, once a step, or once a half of a split one, after a
  decode's launch of each row's offset in them. Under an fp8 indexer, whose kernel
  finds a query row's block table by the row's own id, also the copy of each request's
  table to its rows; the fp4 one reads the tables as they stand.
- `Block`: two hyper-connection mixes, one per sub-layer, each folding the
  previous sub-layer's output into the widened residual and reducing it to the
  next input; the block's two norms run inside them.
- `DeepseekV4Attention`: sparse attention over the sliding window and the
  compressed KV, with the indexer's scoring where the layer runs one, at fp4
  where the `Indexer` runs its fp4 path, else fp8; under an fp8 KV cache its
  kernels take Q in fp8 as well. It writes its window in a launch a plane on
  a prefill, in its KV norm's on a decode. Its linears and the
  compressors' are priced as linears, `wo_a` at fp8 activations where it runs
  the fp8 batched GEMM. Before it a launch rotates the attention's output back
  (`_unrotated`).
- `Expert` (the shared expert): its activation, between its two linears.
- `FusedMoE`, not gone into: the top k that picks each row's experts, a kernel that
  reads the gate's output and writes the ids and weights the experts read, and so
  a launch of its own; then the routed experts, at the activation format
  its quant method runs them at, and the exchange around them: the
  data-parallel group's gather and reduce-scatter, MoRI's dispatch and
  combine under expert parallelism, at the formats MoRI sends, or the
  tensor-parallel all-reduce on one data-parallel rank unless its block
  leaves that to the next norm: by its `reduce_results`, or where it has none
  by its model file's `ENABLE_ALLREDUCE_RMSNORM_FUSION`; MiniMax-M3's always
  does. Shared experts the
  kernel runs with them (`num_fused_shared_experts`) take every row, or
  under expert parallelism on one data-parallel rank, where aiter's top-k
  table deals them, a rank's share. aiter's MegaMoE (`--moe-backend mega`)
  runs the routed experts and their expert-parallel exchange over a
  data-parallel group in one kernel: MXFP4 weights, MegaMoE's own copies of
  them, activations at the format its `mega_quant` names, quantized and
  sent at it in the dispatch, and the combine sending bf16 back. An
  expert-parallel MoE over a data-parallel group whose exchange is not MoRI's
  (`--all2all-backend rccl` or `none`, `ATOM_DISABLE_MORI_EP`), one over such
  a group that fuses its shared experts, MegaMoE on one data-parallel rank,
  and experts picked by phase, are unclassified. So is any expert-parallel
  MoE under EPLB (`--eplb-enable`): its logical-to-physical remap and load
  record each step and its expert migrations are priced nowhere.

DeepSeek-V4.1's, each priced and then gone into, the KV and index caches at
the formats ATOM's config states; its attention under a KV cache other than
bf16, fp8 or fp4 is unclassified:

- a linear with native group-32 weights (`native_a8_group_rows`): its
  product quantizes its input to fp8, so it reads fp8 activations, or bf16
  ones where ATOM dequantizes its weight at load (`runs_bf16`).
- `Block`: two hyper-connection mixes, as V4's; its two norms run inside
  them.
- `Attention`: its Q and KV norms in one launch, Q in fp8; the rotation of both,
  in that launch where ATOM fuses it (`fused_attn`, an fp8 pool alone), else in
  one of its own, as then its output's rotation back is (`_unrotated`); its
  window's write, a decode's in the last of those; sparse attention over the
  window and, where its layer compresses, the top k of the compressed KV, which
  its indexer scores where it has one, at most its candidates where an earlier
  layer chose them; the lists of the entries it reads, built once a group of
  layers; and where it compresses, the index keys it writes. Its
  compressor's norm runs inside the pooling, its indexer's key projection and norm
  in those index keys.
- the rotary tables, the vision tower and the runtime's compiled stages,
  which hold the model outside the tree: nothing.
- the final norm, as V4's: in `compute_logits` alone
  (`DeepseekV41RuntimeModel.compute_logits`), on a step whose LM head samples.

GLM-5-Next's (GLM-5.3-Flash's), each priced and then gone into; its KDA
layers are Kimi-K3's, above:

- `Glm5NextDecoderLayer`: two hyper-connection mixes, as V4's `Block`
  (`Glm5NextHyperConnection`: the same mixing layout, aiter's `mhc_pre` and
  `mhc_post`); its two norms run inside them, and the connection, which holds
  no weight, prices nothing itself.
- `Glm5NextMLP`: its clamped SwiGLU (`swiglu_oai_split`, a function), at the
  input width of its down-projection.
- `Glm5NextIndexer`, on its pooled path (`use_kpool`; its unpooled one is
  unclassified): its query's Hadamard rotation and fp8 quantization
  (`fwht128_quant_fp8`), one pass over its heads written in fp8, and
  `sparse_attn_indexer_kpool`, which pools each `index_kpool` tokens' keys
  into the index cache and scores each query against the pooled keys before
  it, at fp8, but for a prefill's queries where its MLA runs dense; its key
  norm, a `LayerNorm`, as a norm; `DeepseekV32IndexerCache`, which only holds
  that cache, nothing.
- its MLA (`Attention` under `Glm5NextMLAAttention`), sparse over the top
  `index_topk` tokens, as the MLA above.

The model's widening of the embedding into its residual copies, as V4's, V4.1's
and Qwen4-Exp's, and its mean of them before the final norm are not priced: launches ATOM
could spare with kernels it has.

Muse Spark Open's (`atom.models.muse_spark`), its residual stream in fp32:

- `MuseRMSNorm`: one pass over its width, the fp32 stream a layer's input
  and feed-forward norms read at bf16's bytes, a lower bound. The MoE
  block's `post_expert_norm`, which `post_expert_combine` runs on each
  token's `top_k` expert outputs before their weighted sum: one pass over a
  token's `top_k` slots, the combine's read of the experts' outputs and the
  write of the copies the experts read, the token's row the copy reads and
  the sum writes left out; where the experts are TP-sharded, after the
  all-reduce of their outputs over the TP group.
- `MuseResidualGate`: the fp32 stream read and written, the sub-layer's
  bf16 output read (`residual_gate`).
- `MuseSparkAttention`, priced and then gone into: its weightless Q and K
  norms, one pass over both, and its output's norm times the sigmoid of its
  gate (`act`).
- `MuseRouter`: an fp32 GEMM, as GLM-5-Next's router gate.
- the routed experts, a top-1 `FusedMoE` that `MuseSparkMoE` runs over each
  token's `top_k` copies: a top-`top_k` MoE over the tokens; where they are
  expert-parallel, the all-reduce of the combined rows over the TP group.
- `MuseSparkLMHead`: an LM head as its base class's, its fp32 logits
  written and gathered at bf16's bytes, a lower bound.

The weightless norms of the embedding and of each attention sub-layer's
output, the casts between the fp32 stream and bf16, the routing's
sigmoid, and the logits' softcap, tensor operations in forwards and no
module's, are left out of this lower bound.

On a prefill that replays its decoder (`replay`), its layers after the first
decoder layer run on each finishing request's last window of rows, the last
layer on its last row past what stores that window's KV and its first mix, and the
first decoder layer on that window but for its first mix and its compression.
The launches that gather those rows run on such a prefill alone; the one that
zeroes the output, on every prefill, and a rank with no request zeroes what its
attentions would write (`_replay_launches`).

Qwen4-Exp's (Qwen3.8-Flash-Next's), each priced and then gone into, but for
the hyper-connections, which are priced whole:

- `Qwen4ExpAttention`: query-sparse attention (`qsa_attention`): the
  indexer's scoring of the complete key groups and the sparse GQA over what
  it selects, at the K/V and compressed-key formats the layer serves; its Q
  and K norms in one launch (`qk_norm`), and its sigmoid output gate
  between the attention and `o_proj`. Its linears, rotary and its indexer's
  projection, norms and rotary are priced as theirs.
- `Qwen4ExpHyperConnection`: its kernels over the `hc_count` streams
  (`hc_mix`) and its low-rank gate's GEMMs. A decoder layer's own mix
  (`fused_hc`) folds the previous sub-layer's combine into its grouped norm,
  and runs its down and inject projections as one GEMM; the drafter's layer
  mixes and combines apart, its norm a pass of its own. The target's last
  mixer folds the last combine into the streams in its forward and mixes in
  `compute_logits`, on every row of a step whose LM head samples, under a
  drafter (`return_hc_state`), else mixes as a layer's; the drafter's mixes
  its head's input on the rows its LM head samples.
- `Qwen4ExpGroupedRMSNorm`: one pass over its whole width;
  `Qwen4ExpRMSNormGated`, GDN's gated output norm, over every value head of
  the rank.
- the PLE layer: its n-gram lookup (`embedding`, `ple_embed_dim` a token,
  the table's ``tp_size`` its all-reduce), its depthwise dilated `Conv1d`
  (`conv`), its gate, its output's sum, the stream add and the pending
  combine it materializes first (`hc_mix`); its projections and norms as
  theirs, and the windows a checkpoint image keeps (`image_copy`).
- the root's `embed_tokens`, its model's held twice (Qwen3-Next's too): nothing.
- `Qwen4ExpSparseMoeBlock` with its shared expert apart: the shared
  expert's gated output added to the routed experts' (`act`).
- the drafter's predictor: its input sum over the streams (`hc_mix`), its
  `fc_hidden` on each stream of a token.

Above TP 1, where ATOM shards a large forward's tokens over the ranks
(`ATOM_QWEN4_EXP_SP_MIN_TOKENS`), the model and its drafter are unclassified
(#4557). Qwen3.8 Mono runs a served verify step's decoder layers as one
program a layer (`atom/models/qwen38/mono/`), the drafter's too, and so the
roofline prices them (`mono_plan.mono_layers`). DeepSeek-V4.1 Mono runs a served
decode's in the kernels `mono_plan.v41_kernels` names, and MiniMax-M3
Mono in those `mono_plan.m3_kernels` names.

`walk` also reads a block drafter's model, `drafter` builds it: DSpark's, as
V4.1 ships it. Its modules carry its block width (`Module.draft`), and the
pass that writes its KV over the target's rows is marked apart (`CONTEXT`):
the stages' KV projections, one fp8 product, their norms and rotation, one
launch, window writes, and the first stage's `main_proj` and `main_norm`.
Launches build the block's first state, decode the fp8 windows a bf16 draft reads
and list what the block attends (`hc_mix`). `DraftAttention` rotates its block's Q and KV, and
attends that and the window before it; the block's LM head, the target's, runs on its
vocabulary shard, and the Markov sampler on that shard, once a position.

DeepSeek-V4's DSpark, whose weights also ship with the target's, is built
from the target's config, as `DSparkProposer` builds it, and laid out as
`DeepseekV4DSpark` runs it. Its pass over the target's rows
(`write_context_kv`): the first stage's `main_proj` and `main_norm` over the
joined taps, then each stage's whole QKV A projection, KV norm and rotation
of its rope dims, and the copy of their last rows to its window; beside a bf16
one, the KV's round trip through fp8, which its block's runs too, as it copies
that window from the ring and joins its own rows to it. Its block: the
block's tokens through the target's embedding; each stage, a V4 block, its
two mixes and its sub-layers as the target's, but its attention over the
block and the window before it, the window at fp8 beside an fp8 KV cache,
else bf16; the last stage's reduction of its residual copies and its norm
on every block row, the target's LM head on each, the Markov sampler over
the whole vocabulary those logits gather to, once a position, and the
confidence head.

It reads a serial drafter's model too, the MTP layer `EagleProposer` runs once
for each draft token: Qwen3.5's, DeepSeek-V3's, DeepSeek-V4's, Qwen3-Next's,
MiMo-V2's, GLM-5-Next's and Qwen4-Exp's (`SERIAL`).
Its modules carry its passes, the config's `num_speculative_tokens`
(`Module.passes`). Each pass runs the first of its MTP layers, since
`EagleProposer` passes no `spec_step_idx`. A drafter that holds no LM head of
its own runs the target's, and its embedding, in each pass (V4's
`share_with_target`), so those of the target's are its modules too, the
head without the target's decode sharding (a draft pass takes none). V4's MTP
block norms its two inputs itself, as a V4 block does not, its hidden-state
norm and `h_proj` on each residual copy of a token; before the LM head it
reduces its residual copies (`hc_head`, by its own mixing weights) and
norms the result, on the rows the head samples alone (`Module.head`,
`DeepseekV4MTPModel._head_input`). Each pass after its first writes the window
list it attends, outside the graph it replays (`prepare_mtp_decode`).
Qwen3.5's and Qwen3-Next's all-gather
their `fc`'s output over the TP group. MiMo-V2's MTP block attends a sliding
window, priced over it as the target's windowed layers are. GLM-5-Next's
MTP layer, a plain residual block with no hyper-connection, runs its indexer
in the first pass alone where its config shares the selection with the later
passes (`index_share_for_mtp_iteration`, `EagleProposer.share_mtp_indices`),
which attend that selection. DeepSeek-V3's and GLM's norm the embedding and the
carried hidden state in one launch, which also embeds and quantizes `eh_proj`'s
input where the embedding is whole on every rank and `eh_proj` is fp8 per token
(`_mtp_prologue`). Where a
data-parallel group shards a draft's argmax (`ATOM_DP_DRAFT_ARGMAX`, a head
at TP 1, its vocabulary split evenly), its LM head carries the group's width
and the most rows it shards (`ParallelLMHead._can_use_dp_sharded_argmax`).

It reads an Eagle3 drafter as a serial one too (`EAGLE3`: one Llama decoder
layer, MiniMax-M3's and Kimi-K2.5's), built from its own config as
`EagleProposer._build_draft_model` builds it. Its `fc`, which projects the
target's aux hidden states, and their norms (`fc_norm`, in one launch) run
once a step, before the first pass (`EagleProposer._propose`'s
`combine_hidden_states`): their passes are 1. Its layer norms the embedding
and the carried hidden state in one launch (`_dual_norm_cat`); its own
embedding, whole on every rank (`ReplicatedEmbedding`), joins no collective;
and where it carries its hidden state unnormed (`norm_output` off), its final
norm runs in `compute_draft_ids`, on the rows its LM head samples alone. The
target's aux capture, the concatenation `fc` reads and, with `norm_output`
off, the plain residual add that ends its forward are left out of this lower
bound. The `ReplicatedEmbedding` reading also classifies GLM-5.2's target and
MTP embeddings (`use_replicated_vocab_embed`) and GLM-5.3's.
Kimi-K2.6's EAGLE 3.1 MLA drafter is not built, and a step under it prices no
draft (#4190).

A standalone DSpark draft (`--draft-model`, as MiniMax-M3.1 serves one) is
built as `DSparkProposer` builds it, from the draft's own config at the
draft's KV format, and laid out as `DSparkDraftModel` runs it. Its pass over
the target's rows (`write_context_kv`): `fc` and `hidden_norm` over the
joined taps, then each GQA layer's K and V rows of its QKV projection, K norm
and rotation, and the write of its K and V, a `kv_write` on its block too.
MiniMax-M3's rotation makes that write, and its projection runs whole, or, where
ATOM joins its layers' K and V rows (`_context_kv_weight`), once over them all, as
does the one launch that then norms, rotates and writes them. A draft that keeps
its window in a ring (`window_ring`, Kimi-K3.1's) runs that pass on the last rows
of a request the ring holds (`Module.most`), picked out of each tap first
(`pick_rows`), and copies the ring into each checkpoint image's slot (`image_copy`).
Its block (`block_backbone`, `head_and_sample`):
the block's tokens through the target's embedding, each layer as a decoder
layer runs it, its attention over the block and the context before it (the
last `sliding_window` keys, or all of them where it has none) at each KV
head, the final norm, the target's LM head on every block row and the
Markov sampler over the whole vocabulary those logits gather to, once a
position, then the confidence head where it has one. Kimi-K3's MLA draft
writes each layer's latent from the whole A projection, its latent norm and
rotation (`write_context_kv_latent`), over the joined taps that
`context_proj` and `context_norm` project; its block attends through each
layer's MLA `Attention`, read as a target's is. A layer of another attention
is unclassified. Under any block drafter a P/D producer runs only the pass
over the target's rows (`Drafter.context_kv_only`), and a pipeline holds
any drafter on its last stage alone.

A module of any other class is gone into when it has children. One without,
or a listed one in a format or layout not priced here, is unclassified: the
first of each class comes back as an `unclassified` module named by class
and path, which the backend refuses. Each module carries the index of the
decoder layer it sits in, read off its path.

A MiniMax-M3 model built for its sequence-parallel prefill
(`ATOM_M3_SP_PREFILL`, `MiniMaxM3Model.sp_state`) is unclassified, and not
gone into: a prefill of `ATOM_M3_SP_MIN_TOKENS` tokens or more runs its
layers on each TP rank's share of the tokens, its two all-reduces an
all-to-all and a reduce-scatter with all-gathers, through each attention's
unsharded `o_proj` copy (`_sp_prefill`).

Under prefill context parallelism (`_pcp`), DeepSeek-V4's split prefill: each
module carries the group's width (`Module.pcp`) but those that run on every
row, the compressors' pooling (their norms), and after the last gather the
LM head and the modules `compute_logits` runs. The walk adds the gathers over
the group (`pcp_gather`), each at the bytes a row it sends: each attention's
extend K and the positions its window write addresses, an fp8 cache's packed
NoPE and bf16 rope (`DeepseekV4Attention._sparse_attention`), a bf16 cache's
KV; each layer's compressor projections, in bf16, where it compresses
(`_pcp_gather_compressor_inputs`); and the residual copies before the LM head
(`DeepseekV4ForCausalLM.forward`). The routed experts, where
`ATOM_PCP_MOE_MERGE` shards them over the group too, gather the group's
routed rows themselves (`_moe`). Any other model under it holds one
unclassified module named for it (`PCP`), and V4 one for each setting its
split prefill is not priced under: a drafter, two-batch overlap.
"""

import contextlib
import dataclasses
import functools
import inspect
import itertools
import os
import tempfile
from math import inf
from types import SimpleNamespace as NS

import torch

from compass.cost.work import ACT, CONTEXT, ELEMENT_BYTES, LAYER, UNCLASSIFIED, Module
from compass.engines import _is, handed
from compass.engines.atom.run.mono_plan import (
    _draft_kv_fp8,
    k3_kernels,
    mono_layers,
    ratio_rule,
)

#: Weight, KV and state formats a module is priced at, by dtype.
FORMATS = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "fp8",
    torch.float8_e4m3fnuz: "fp8",
    torch.float4_e2m1fn_x2: "fp4",
    "bf16": "bf16",
    "fp8": "fp8",
}
#: What MoRI's combine sends back, by `ATOM_MORI_COMBINE_QUANT`.
MORI_COMBINE = {
    "none": "bf16",
    "fp8_direct_cast": "fp8",
    "fp8_blockwise": "fp8",
    "fp4_blockwise": "fp4",
}
#: A module that prices nothing; one to go into.
NOTHING, DESCEND = object(), object()
OPS = "atom.model_ops."
V4 = "atom.models.deepseek_v4."
ROW = OPS + "linear.RowParallelLinear"
#: The impl a non-MLA `Attention` runs unless its model plugs in another, and
#: MiniMax-M3's dense layers' impl, which runs its kernels on the step's
#: scheduled rows, a padded prefill's pads cut off (#2904).
DENSE_MHA = tuple(
    OPS + "attention_mha." + n
    for n in ("PagedAttentionImpl", "MiniMaxM3DenseAttentionImpl")
)
#: MiniMax-M3's sparse impl, and the formats its KV and index caches are
#: priced at: an FP4 one, MXFP4 or NVFP4, as FP4, its scales left out of this
#: lower bound.
SPARSE_MHA = OPS + "attention_mha.SparseMHAPagedAttentionImpl"
SPARSE_CACHES = {"bf16": "bf16", "fp8": "fp8", "fp4": "fp4", "nvfp4": "fp4"}
FP8_MOE = tuple(
    OPS + "moe." + n for n in ("Fp8MoEMethod", "CompressedTensorsFp8MoEMethod")
)
NORMS = tuple(
    OPS + "layernorm." + n
    for n in ("RMSNorm", "GemmaRMSNorm", "RMSNormGated", "LayerNorm")
)
#: Modules that price nothing: activation modules ATOM's text stacks hold and
#: never call, and the vision towers.
SILENT = ("torch.nn.modules.activation", "transformers.activations")
VISION = (
    "atom.models.qwen3_5_vl.Qwen3VisionTransformer",
    "atom.models.kimi_k3_vl.KimiK3VisionTower",
    "atom.models.kimi_k3_vl.KimiK3PatchMergerProjector",
    # MiniMax-M3.1's; its patch merger derives from the projector.
    "atom.models.minimax_m3.vl.MiniMaxM3VisionTower",
    "atom.models.minimax_m3.vl.MiniMaxM3MultiModalProjector",
)
#: The rotary of a model with no positional encoding: its forward returns Q
#: and K as they are (Kimi-K3's MLA layers).
NOPE = OPS + "rotary_embedding.NoPositionalRotaryEmbedding"
#: A pipeline stage's stand-in for a layer another stage runs.
PP_MISSING = "atom.models.utils.PPMissingLayer"
M3 = "atom.models.minimax_m3.model."
M3_SPARSE = M3 + "MiniMaxM3SparseAttention"
#: V4's rotary tables, read inside the attention and compressor kernels.
V4_ROPE = V4 + "_V4RoPE"
V41 = "atom.models.deepseek_v41."
V41_BLOCK, DRAFT_BLOCK = V41 + "model.Block", V41 + "dspark.DraftBlock"
V41_RUNTIME = V41 + "runtime.DeepseekV41RuntimeModel"
#: The models whose final norm runs in `compute_logits`, not in the forward.
NORMED_IN_LOGITS = (V4 + "DeepseekV4Model", V41_RUNTIME)
DRAFT_FINALS = (".shared_head.norm", "drafter.final_norm")  # called by another class
#: What V4.1's last layer runs before it drops to its asked rows (`QueryRows.take`).
WHOLE = (".attn_hc", ".wqkv_a", ".qk_norm", ".rotary_emb", ".window_write", ".tap")
V41_ATTENTION, V41_INDEXER = V41 + "attention.Attention", V41 + "attention.Indexer"
DRAFT_ATTENTION = V41 + "dspark.DraftAttention"
COMPRESSOR = "atom.model_ops.deepseek_v41.compressor.Compressor"
#: The block drafter whose passes the step roofline lays out. Methods of it, of
#: V4's DSpark and of a standalone draft, no module's forward, write the KV of
#: the target's rows and sample.
DSPARK = V41 + "dspark.DeepseekV41DSpark"
#: DeepSeek-V4's DSpark, whose stages are V4 blocks, and a stage.
V4_DSPARK = "atom.models.deepseek_v4_dspark.DeepseekV4DSpark"
V4_DSPARK_LAYER = "atom.models.deepseek_v4_dspark.DSparkLayer"
#: The serial drafters whose passes it lays out, one a draft token.
SERIAL = (
    "atom.models.qwen3_5_mtp.Qwen3_5MTP",
    "atom.models.deepseek_mtp.DeepSeekMTP",
    "atom.models.deepseek_v4_mtp.DeepseekV4MTP",
    "atom.models.qwen3_next_mtp.Qwen3NextMTP",
    "atom.models.mimo_v2_mtp.MiMoV2MTP",
    "atom.models.glm5_next_mtp.Glm5NextMTP",
    "atom.models.qwen4_exp_mtp.Qwen4ExpMTP",
)
#: The predictor of DeepSeek-V3's and GLM's MTP drafters, whose two input norms
#: run in one launch, which may embed and quantize too (`_mtp_prologue`).
MTP_PREDICTOR = "atom.models.deepseek_mtp.DeepSeekMultiTokenPredictor"
#: The Eagle3 drafter whose passes it lays out, serially, and its layer.
EAGLE3 = "atom.models.eagle3_llama.Eagle3LlamaModel"
EAGLE3_LAYER = "atom.models.eagle3_llama.Eagle3LlamaDecoderLayer"
#: Qwen4-Exp's modules, read apart (`_qwen`).
QWEN, QWEN_OPS = "atom.models.qwen4_exp.", "atom.model_ops.qwen4_exp."
QWEN_LAYER, QWEN_MODEL = QWEN + "Qwen4ExpDecoderLayer", QWEN + "Qwen4ExpModel"
#: The roots that hold their model's `embed_tokens` a second time.
QWEN_ROOTS = (
    QWEN + "Qwen4ExpForConditionalGeneration",
    "atom.models.qwen3_next.Qwen3NextForCausalLM",
)
QWEN_MOE = QWEN + "Qwen4ExpSparseMoeBlock"
QWEN_GATED_NORM = QWEN + "Qwen4ExpRMSNormGated"
QWEN_MTP = "atom.models.qwen4_exp_mtp.Qwen4ExpMultiTokenPredictor"
QSA = QWEN_OPS + "qsa_attention.Qwen4ExpAttention"
QWEN_HC = QWEN_OPS + "hyperconnection.Qwen4ExpHyperConnection"
QWEN_NORM = QWEN_OPS + "hyperconnection.Qwen4ExpGroupedRMSNorm"
QWEN_PLE = QWEN_OPS + "ple_layer.Qwen4ExpPLELayer"
QWEN_NGRAM = QWEN_OPS + "ple_layer.Qwen4ExpNGramEmbedding"
#: V4's MTP block, read apart (`walk`), and the MTP layers that all-gather
#: their `fc`'s output: Qwen3.5's and Qwen3-Next's.
V4_MTP_BLOCK = "atom.models.deepseek_v4_mtp.MTPBlock"
GATHERED_FC = (
    "atom.models.qwen3_5_mtp.Qwen3_5MultiTokenPredictor",
    "atom.models.qwen3_next_mtp.Qwen3NextMultiTokenPredictor",
)
#: A standalone DSpark draft, its GQA layer, Kimi-K3's MLA one, and what a
#: draft pool binds a layer's cache onto, which prices nothing.
DRAFT_MODEL = "atom.models.dspark_draft.DSparkDraftModel"
GQA_DRAFT_LAYER = "atom.models.dspark_draft.DSparkGQADecoderLayer"
M3_DRAFT = "atom.models.minimax_m3.dspark.M3DSparkAttention"
MLA_DRAFT_LAYER = "atom.models.kimi_k3_dspark.K3DSparkDecoderLayer"
KV_BINDING = "atom.models.dspark_draft.KVCacheBinding"
#: MiniMax-M3's dense MLP, whose SwiGLU runs in its forward, not a module.
M3_MLP = "atom.models.minimax_m3.model.MiniMaxM3MLP"
#: V4.1's rotary tables, read inside its attention and index kernels, its
#: vision tower, the runtime's compiled stages, and DSpark's Markov tables,
#: priced at the drafter's root, and a standalone draft's cache bindings.
V41_SILENT = (
    "atom.model_ops.deepseek_v41.rotary.RotaryEmbedding",
    V41 + "vision.ViT",
    V41 + "vision.Aligner",
    V41 + "runtime._Stage",
    "atom.models.dspark_draft.DSparkMarkovHead",
    KV_BINDING,
)
#: What the routed experts' kernel reads once for each expert it runs.
HELD = tuple(f"w{w}_{p}" for w in (13, 2) for p in ("weight", "weight_scale", "bias"))
#: The containers a serial drafter's model holds its MTP layers in.
LISTS = (torch.nn.ModuleList, torch.nn.ModuleDict)
K3 = "atom.models.kimi_k3."
#: Kimi-K3's KDA attention, its gated output norm and its activation.
KDA, GATED_NORM = K3 + "model.KimiKDAAttention", K3 + "model.KimiRMSNormGated"
#: Kimi-K3's decoder layer and MoE block, which reduce partial sums their
#: linears leave (`_reduced_after`).
K3_LAYER, K3_MOE = K3 + "model.KimiDecoderLayer", K3 + "model.KimiSparseMoeBlock"
ACTS = (OPS + "activation.SiluAndMul", K3 + "model.SituAndMul")
#: Kimi-K3's merged MoE front, priced as the linears it merges.
K3_FRONT = K3 + "model.MergedBF16Linears"
#: Kimi-K3's attention-residual seam, which runs its holder's norms and score.
K3_SEAM = OPS + "attention_residual.AttnRes"
#: What a KDA layer runs inside its own kernels: one causal convolution over
#: `conv_weight`, the q, k and v kernels concatenated, and the in-projection
#: its beta and forget-gate tails (and GLM-5.3's output gate) fold into after
#: load (`KimiKDAAttention.process_weights_after_loading`).
KDA_HELD = ("q_conv1d", "k_conv1d", "v_conv1d", "b_proj", "f_a_proj")
KDA_HELD += ("g_a_proj", "g_b_proj")
GLM = "atom.models.glm5_next."
#: GLM-5-Next's decoder layer and its hyper-connection, whose mixes fold the
#: layer's two norms; its MLA attention, the k-pool indexer it drives and the
#: index cache that indexer writes; its dense FFN, whose SwiGLU is a function.
GLM_LAYER, GLM_HC = GLM + "Glm5NextDecoderLayer", GLM + "Glm5NextHyperConnection"
GLM_MLA, GLM_INDEXER = GLM + "Glm5NextMLAAttention", GLM + "Glm5NextIndexer"
INDEX_CACHE = "atom.models.deepseek_v2.DeepseekV32IndexerCache"
GLM_MLP = GLM + "Glm5NextMLP"
#: DeepSeek-V3.2's MLA attention and its indexer (GLM-5.3's too), the
#: indexer by its own class: GLM-5-Next's derives from it and pools keys.
DSA_ATTENTION = "atom.models.deepseek_v2.DeepseekV2MLAAttention"
DSA_INDEXER = "atom.models.deepseek_v2.Indexer"
#: Kimi-K3's MLA attention, whose DSA layers (Kimi-K3.1's) build that indexer
#: and run their sparse MLA in it.
K3_MLA = K3 + "model.KimiFullAttention"
NEXT_ATTENTION = "atom.models.qwen3_next.Qwen3NextAttention"
NEXT_MOE = "atom.models.qwen3_next.Qwen3NextSparseMoeBlock"
#: The blocks that hold a shared expert run apart as `shared_experts` and sum it.
SHARED_MOE = (
    "atom.models.deepseek_v2.DeepseekV2MoE",
    "atom.models.glm4_moe.Glm4MoE",
    GLM + "Glm5NextMoE",
    M3 + "MiniMaxM3MoE",
    V4 + "MoE",
)
#: The attentions whose sparse MLA is priced: DeepSeek-V3.2's, GLM-5-Next's
#: and Kimi-K3.1's.
DSA = (DSA_ATTENTION, GLM_MLA, K3_MLA)
#: The module a walk under prefill context parallelism holds, unclassified,
#: for a model whose split prefill is not priced.
PCP = (
    "prefill context parallelism (each rank's share of a split prefill and "
    "the gathers over its group)"
)
#: The model whose split prefill is priced, and its compressor.
V4_ROOT, V4_COMPRESSOR = V4 + "DeepseekV4ForCausalLM", V4 + "Compressor"
#: The bytes of a position, which ATOM holds in int64.
POSITION = 8
MUSE = "atom.models.muse_spark."
#: Muse Spark's MoE block, which runs its top-1 experts over each token's
#: `top_k` copies (`MuseSparkMoE.forward`), and its fp32 router.
MUSE_MOE, MUSE_ROUTER = MUSE + "MuseSparkMoE", MUSE + "MuseRouter"

#: What may quantize an fp8 or fp4 linear's input ahead, by name, the format first where
#: another differs: a norm beside it or up to two modules above, or "", then other
#: switches there, a child's dotted, "a b" both on.
FEEDS = {
    "fused_qkv_a_proj": ("input_layernorm", "fuse_input_norm_quant"),
    "qkv_proj": ("input_layernorm", "fused_hc _attn_input_quant_dtype"),
    "in_proj_qkvz": ("input_layernorm", "fused_hc _attn_input_quant_dtype"),
    "in_proj_qkvzba": ("input_layernorm",),
    "in_proj": ("input_layernorm",),
    "g_proj": ("input_layernorm",),
    "routed_expert_up_proj": ("routed_expert_norm",),
    "gate_up_proj": ("post_attention_layernorm", "hc_ffn_fuse_quant"),
    "q_b_proj": ("q_a_layernorm", "fuse_qknorm_quant", "fuse_qknorm quant_dtype"),
    "wq_b": ("q_norm", "qk_norm", "quantized_q"),
    "wqkv_a": ("", "hc_fuse_quant"),
    "wo_a": ("", "wo_a"),  # quantized with its inverse rotation
    "wo_b": ("", "_fuse_woa_quant"),
    "w2": ("", "use_fused_clamp_act_mul", "w2_takes_silu_and_mul_mxfp8"),
    "down_proj": ("", "fuse_swiglu_mxfp8", "_fuse_act_quant act_fn.fused_quant"),
    "fp4 down_proj": ("", "fused_act_quant"),
    "o_proj": (
        "",
        "use_fused_sigmoid_mul_quant",
        "_attn_qout",
        "fuse_sigmoid_mul_quant",
        "o_norm.quant_type",
        "mla_attn.impl._dcp_fused_quant_dtype",
    ),
    "out_proj": ("norm",),
}

#: The kernel, no norm's, that quantizes for such a linear: its kind, and what its name
#: adds to that of a module above the linear.
KERNELS = {
    "qkv_proj": (("hc_mix", ".attn_hyper_connection.mix"),),
    "in_proj_qkvz": (("hc_mix", ".attn_hyper_connection.mix"),),
    "wqkv_a": (("mhc", "_hc"),),
    "wo_b": (("gemm", ".wo_a"),),
    "gate_up_proj": (("mhc", ""),),
    "w2": (("act", ""),),
    "down_proj": (("act", ".act_fn"), ("act", "")),
    "o_proj": (
        ("act", ".gate"),
        ("mla_attention", ".mla_attn"),
        ("block_sparse_attention", ".attn"),
    ),
}


def walk(tree: torch.nn.Module, drafted=None) -> list[Module]:
    """The modules of `tree` the step roofline prices, in visiting order, then
    those of `drafted`, the model its drafter runs (`drafter`): a block
    drafter's at its block width, a serial drafter's at its passes."""
    found: list[Module] = []
    seen: set[type] = set()
    replay, v41 = _replay(tree), _is(tree, V41_RUNTIME)
    reduced = _reduced_after(tree)
    # The norms that read the routed and the shared output of the MoE before them.
    tp1 = [m for m in tree.modules() if hasattr(m, "tp1_defer")]
    apart = {id(b.input_layernorm) for a, b in itertools.pairwise(tp1) if a.tp1_defer}
    ring = getattr(getattr(drafted, "window_ring", None), "ring_tokens", 0)

    def visit(module, name, parent, draft, passes=0):
        m = _eagle3(module, name, parent) or _mtp_prologue(module, name, parent)
        m = m or _classify(module, name, parent)
        *priced, then = m if isinstance(m, tuple) else (m,)
        if isinstance(then, Module):
            priced, then = [then], NOTHING
        layer = LAYER.search(name)
        layer = int(layer.group(1)) if layer else -1
        for p in priced:
            at, ranks = max(layer, p.layer), reduced.get(id(module), p.ranks)
            p = dataclasses.replace(
                p, layer=at, draft=p.draft or draft, passes=passes, ranks=ranks
            )
            p = dataclasses.replace(p, residual=p.residual + (id(module) in apart))
            if p.mailbox and (p.draft or passes):
                held = min(p.mailbox, _draft_rows(p.draft or 1))
                p = dataclasses.replace(p, mailbox=held)
            rows = 0 if p.draft or passes else _replayed(replay, layer, p)
            if p.draft == CONTEXT and replay:
                rows = replay[2]
            if rows and p.kind == "rotary" and layer == replay[1]:
                # Its queries, not its KV's rows, rotate in a launch of their own.
                write = (p.write[0], p.write[1] - p.write[0])
                p = dataclasses.replace(p, write=write, launches=(0, 1, 1))
            most = ring if p.draft == CONTEXT else 0
            p = dataclasses.replace(p, replay=rows, most=most)
            if v41 and not (p.draft or passes):
                p = dataclasses.replace(p, runs=_runs(p.name, module))
            elif p.draft == CONTEXT and _is(drafted, DSPARK):  # its write cuts them
                p = dataclasses.replace(p, runs=(True, False, False))
            found.append(p)
        if then is DESCEND:
            children = list(module.named_children())
            mtp = getattr(drafted, "model", None)
            if passes and parent is mtp and isinstance(module, LISTS):
                children = children[:1]  # its MTP layers: the first runs
            for child, sub in children:
                inner = CONTEXT if _drafts_kv(sub, module) else draft
                at = f"{name}.{child}" if name else child
                once = passes and _before_passes(sub, module)
                visit(sub, at, module, inner, 1 if once else passes)
        elif (then is None or isinstance(then, str)) and type(module) not in seen:
            seen.add(type(module))
            where = f"{type(module).__name__} at {name or 'the root'}"
            found.append(
                Module(
                    f"{where} ({then})" if then else where, UNCLASSIFIED, draft=draft
                )
            )

    visit(tree, "", None, 0)
    _feed(tree, found)
    if v41:
        found += _replay_launches(tree, drafted)
    from atom.config import get_current_atom_config
    from atom.distributed.pcp_utils import pcp_is_enabled

    if pcp_is_enabled():
        found[:] = _pcp(tree, found)
    found[:] = [_dp_head(m) if m.kind == "lm_head" else m for m in found]
    if any(_is(m, K3_LAYER) for m in tree.modules()):
        found[:] = k3_kernels(tree, found) + _k3_taps(drafted, found)
    # Each on requests' rows alone, for ATOM drops what it picks and accepts on padding.
    # At more ranks the head's own launch can pick the ids (`atom.mono.lm_head`).
    alone = (True, False, False, False)
    head = next((m for m in found if m.kind == "lm_head"), None)
    ratio = getattr(drafted, "supports_lossless_draft", False)
    ratio = ratio and ratio_rule(get_current_atom_config())
    if head and head.ranks == 1:
        dims = head.dims[:1] + (1,) * ratio
        found.append(Module("sampler", "sampler", dims, head=True, runs=alone))
    if drafted is None:
        return mono_layers(tree, drafted, found)
    for kind in ("ratio_stats", "ratio_draw") if head and ratio else ():
        found.append(Module(kind, kind, (head.dims[0] * head.ranks,), runs=alone))
    found.append(Module("accept", "accept", runs=alone))
    if not _is(drafted, *SERIAL, EAGLE3):
        start, width = len(found), _block_width(drafted)
        visit(drafted, "drafter", None, width)
        _feed(drafted, found, "drafter")
        if not _is(drafted, DSPARK):
            # Its block embeds through, and samples from, the target's own,
            # the head unsharded: a draft pass never takes the group's
            # sharded head (`ParallelLMHead._can_use_dp_sharded_head`).
            shared = [m for m in found[:start] if m.kind in ("embedding", "lm_head")]
            found += [
                dataclasses.replace(
                    m, name=f"drafter.{m.name}", layer=-1, draft=width, dims=m.dims[:2]
                )
                for m in shared
            ]
        if _producer():
            # A P/D producer writes the draft's KV and never drafts a block.
            found[start:] = [m for m in found[start:] if m.draft <= 0]
        return mono_layers(tree, drafted, found)
    config = get_current_atom_config()
    passes = config.speculative_config.num_speculative_tokens
    target = list(found)
    if not hasattr(drafted, "share_with_target"):
        # As at load, it embeds through the target's. Its checkpoint settles its heads.
        from atom.spec_decode.drafter import Drafter

        load = NS(model=drafted, speculative_config=config.speculative_config)
        load._share_if_not_loaded = lambda *_: None
        Drafter.attach_to_target(load, tree, set())
    visit(drafted, "drafter", None, 0, passes)
    _feed(drafted, found, "drafter")
    if not any(m.passes and m.kind == "lm_head" for m in found):
        # V4's MTP blocks run the target's (`share_with_target`), a draft's
        # head unsharded by the target's group (`is_draft`).
        shared = [m for m in target if m.kind in ("embedding", "lm_head")]
        found += [
            dataclasses.replace(
                m,
                name=f"drafter, the target's {m.name}",
                passes=passes,
                dims=m.dims[:2],
            )
            for m in shared
        ]
    shards = _dp_argmax(config)
    for i, m in enumerate(found):
        head = m.passes and m.kind == "lm_head" and m.ranks == 1  # at TP 1
        if shards and head and not m.dims[0] % shards[0]:
            found[i] = dataclasses.replace(m, dims=m.dims + shards)
    return mono_layers(tree, drafted, found)


def _on(module, *switches) -> bool:
    """Whether each of `switches` in `module` is on: neither false nor bf16."""
    held = functools.partial(functools.reduce, lambda m, name: getattr(m, name, None))
    values = (held(s.split("."), module) for s in switches)
    values = (v() if inspect.ismethod(v) else v for v in values)
    return all(v and v is not torch.bfloat16 for v in values)


def _feed(tree, found: list[Module], root: str = "") -> None:
    """Settles which launch quantizes each fp8 or fp4 linear's input, and what the kernel
    that does it ahead saves by writing that format."""
    mods = dict(tree.named_modules(prefix=root, remove_duplicate=False))
    norms = {m.name: i for i, m in enumerate(found) if m.kind == "norm"}
    kernels = {(m.kind, m.name): i for i, m in enumerate(found)}
    for i, m in enumerate(found):
        low = m.kind == "gemm" and m.act in ("fp8", "fp4")
        if not low or not m.name.startswith(root):
            continue
        linear, leaf = mods.get(m.name), m.name.rpartition(".")[2]
        paths = [m.name.rsplit(".", n)[0] for n in (1, 2, 3)]
        holds, layer, _ = above = [mods.get(path) for path in paths]
        tp1 = next((a for a in above if getattr(a, "tp1", False)), None)
        norm, *switches = FEEDS.get(f"{m.act} {leaf}") or FEEDS.get(leaf, ("",))
        where = next((w for p in paths if (w := f"{p}.{norm}") in mods), None)
        n, quant = mods.get(where), getattr(linear, "quant_type", None)
        per_token = getattr(quant, "name", None) == "per_Token"
        fed = any(_on(module, *s.split()) for module in above for s in switches)
        # A Gemma norm quantizes per token in one launch only with its all-reduce.
        apart = _on(n, "per_token_quant") and not _on(n, "fused_allreduce")
        fed |= _on(n, "use_fused_fp8_quant") or _on(n, "use_fused_quant") and not apart
        fed |= leaf == "eh_proj" and _fuses_prologue(above[2])
        if m.draft == CONTEXT:  # the copies whose K and V one GEMM writes
            fed = leaf == "qkv_proj" and _on(tree, "_context_kv_weight")
            where = f"{root}.hidden_norm"
        elif leaf == "w2" or _is(n, QWEN_GATED_NORM):
            fed = per_token if n else fed and not per_token
        elif tp1:  # its fused kernels run on every step, a decode's too
            fed = leaf == "down_proj" or _m3_reduces(n, where, tp1)
        elif n and _is(layer, M3 + "MiniMaxM3DecoderLayer"):
            first = leaf == "qkv_proj"
            mxfp8 = layer.input_ar_mxfp8 if first else layer.post_attention_ar_mxfp8
            apart = per_token and (_tp_width() == 1 or first and layer.input_reduced)
            fed = (per_token or mxfp8) and not apart and _m3_reduces(n, where, layer)
        if not fed:
            found[i] = dataclasses.replace(m, quantized=(0, 0, 0))
            continue
        size, some = ELEMENT_BYTES[m.act], _fed_on(holds, layer, m.name, found)
        found[i] = dataclasses.replace(m, **some)
        named = KERNELS.get(leaf, ())
        names = ((kind, path + name) for path in paths for kind, name in named)
        if not some and where in norms:
            at, holder = norms[where], mods[where.rpartition(".")[0]]
            both = _on(holder, "fuse_input_norm_quant", "emit_bf16_for_indexer")
            both |= found[at].fused and _on(mods[where], "fused_quant_emit_bf16")
            both |= _on(mods[where], "write_bf16")
            both |= leaf == "gate_up_proj" and _on(tp1, "is_moe_layer")
            w = found[at].dims[0]
            if m.act == "fp8":
                found[at] = dataclasses.replace(found[at], dims=(w, -w if both else w))
                continue
        elif ahead := next((n for n in names if n in kernels), None):
            at, w = kernels[ahead], m.dims[1]
            # A hyper-connection writes its bf16 output as well.
            both = found[at].kind in ("mhc", "hc_mix")
        else:
            continue
        some = {"quantized": (inf,) * 3, **some}
        some["saves"] = w * (0 if both else 2) - w * size
        found[at] = dataclasses.replace(found[at], **some)


def _fed_on(holds, layer, name: str, found: list[Module]) -> dict:
    """The fields that say on which steps the kernel ahead of the linear `name` quantizes
    its input, none where on every one."""
    path, _, leaf = name.rpartition(".")
    if leaf in ("qkv_proj", "in_proj_qkvz") and _on(layer, "fused_hc"):
        from atom.model_ops.qwen4_exp.hyperconnection import HC_QUANT_ROWS_MAX

        least = layer.attn_hyper_connection.rows_max + 1
        return {"quantized": (HC_QUANT_ROWS_MAX,) * 3 + (least,) * 3}
    if leaf == "o_proj" and _on(holds, "_attn_qout"):
        from atom.model_ops.minimax_m3.attn_qout import ROWS

        return {"quantized": (ROWS[1], 0, 0, ROWS[0], 0, 0)}
    if leaf == "o_proj" and _on(holds, "mla_attn.impl._dcp_fused_quant_dtype"):
        # The merge of the partials, which a dense and a "kv" prefill run none of.
        mla = next((m for m in found if m.name == f"{path}.mla_attn"), Module("", ""))
        # An fp32 merge of a prefill's quantizes none.
        least = 0 if holds.mla_attn.impl.dcp_prefill_merge_bf16_ok else inf
        some = {"mailbox": mla.mailbox, "sparse": mla.sparse}
        return {"quantized": (inf, 0, 0, 0, least, least), **some}
    return {}


def _draft_rows(width: int) -> int:
    """The rows the widest captured draft pass holds, `width` a request; 0
    with `ATOM_DRAFT_CUDAGRAPH` off (`DraftGraph.will_capture`)."""
    from atom.config import get_current_atom_config
    from atom.utils import envs
    from compass.engines.atom.runner.overrides import schedulable_ladder

    ladder = schedulable_ladder(get_current_atom_config())
    return envs.ATOM_DRAFT_CUDAGRAPH * max(ladder, default=0) * width


def _dp_argmax(config) -> tuple[int, ...]:
    """The data-parallel group's width and the most rows of a draft pass it
    shards a TP-1 LM head's argmax over (`ATOM_DP_DRAFT_ARGMAX`,
    `ATOM_DP_DRAFT_ARGMAX_MAX_ROWS`); none on one rank or with it off."""
    from atom.utils import envs

    dp = config.parallel_config.data_parallel_size
    if dp <= 1 or not envs.ATOM_DP_DRAFT_ARGMAX:
        return ()
    return dp, envs.ATOM_DP_DRAFT_ARGMAX_MAX_ROWS


def _k3_taps(drafted, found: list[Module]) -> list[Module]:
    """The norm and score of the residual mixture Kimi-K3's `drafted` reads
    after each target layer it taps (`target_aux_capture_spec`): the next
    layer's, run once more. The mono decode runs them outside its kernels too
    (`K3MonoDecodeRunner._write_aux`), so they name none."""
    if getattr(drafted, "target_aux_capture_spec", None) is None:
        return []
    taps = {i for i in drafted.config.dspark_target_layer_ids if i >= 0}
    return [
        dataclasses.replace(m, name=f"{m.name}, tapped", layer=m.layer - 1)
        for m in found
        if m.layer - 1 in taps and ".self_attention_res_" in m.name
    ]


def _dp_head(head: Module) -> Module:
    """`head`, a target's LM head, carrying its data-parallel group's width
    and the logits a row its exchange holds where the group shards its
    vocabulary on a decode (`ParallelLMHead._can_use_dp_sharded_head`): at
    TP 1, over a group of two or more ranks that divides the vocabulary,
    under `ATOM_DP_LM_HEAD_MODE` all2all, its default, each rank's shard, sent
    to the ranks whose rows it holds, or allgather, the whole vocabulary
    every rank gathers. Else `head`."""
    if head.ranks != 1:
        return head
    from atom.config import get_current_atom_config
    from atom.utils import envs

    vocab = head.dims[0]
    dp = get_current_atom_config().parallel_config.data_parallel_size
    mode = envs.ATOM_DP_LM_HEAD_MODE
    if dp <= 1 or vocab % dp or mode not in ("all2all", "allgather"):
        return head
    width = vocab // dp if mode == "all2all" else vocab
    return dataclasses.replace(head, dims=head.dims + (dp, width))


def _pcp(tree, found: list[Module]) -> list[Module]:
    """`found`, the modules of `tree` on a rank of a prefill context-parallel
    group (module docstring): DeepSeek-V4's split prefill, or an unclassified
    module for each reason it is not priced."""
    from atom.config import get_current_atom_config
    from atom.distributed.pcp_utils import get_pcp_world_size

    if not _is(tree, V4_ROOT):
        return found + [Module(PCP, UNCLASSIFIED)]
    config = get_current_atom_config()
    unpriced = {
        "a drafter": config.speculative_config is not None,
        "two-batch overlap": config.enable_tbo,
    }
    if why := [w for w, on in unpriced.items() if on]:
        return found + [
            Module(f"prefill context parallelism with {w}", UNCLASSIFIED) for w in why
        ]
    width = get_pcp_world_size()
    pooled = {f"{n}.norm" for n, m in tree.named_modules() if _is(m, V4_COMPRESSOR)}

    def split(m: Module) -> Module:
        # On every row: the compressors' pooling, and after the last gather
        # `compute_logits` and the LM head.
        whole = m.logits or m.kind == "lm_head" or m.name in pooled
        return m if whole else dataclasses.replace(m, pcp=width)

    return [split(m) for m in found] + _pcp_gathers(tree, width)


def _pcp_gathers(tree, width: int) -> list[Module]:
    """The gathers of DeepSeek-V4's split prefill over its prefill
    context-parallel group of `width` ranks, each at the bytes a row it sends
    (module docstring)."""
    bf16, found = ELEMENT_BYTES["bf16"], []
    for name, module in tree.named_modules():
        layer = LAYER.search(name)
        at = {"ranks": width, "pcp": width, "layer": int(layer[1]) if layer else -1}
        if _is(module, V4 + "DeepseekV4Model"):
            row = module.hc_mult * module.norm.weight.shape[0] * bf16
            found.append(Module(f"{name}.pcp_gather", "pcp_gather", (row,), **at))
        if not _is(module, V4 + "DeepseekV4Attention"):
            continue
        k = module.head_dim * bf16
        if module.kv_fp8:
            from atom.model_ops.v4_kernels.v4_quant import V4_DIM_QK_PACKED, V4_DIM_ROPE

            k = V4_DIM_QK_PACKED + V4_DIM_ROPE * bf16
        row = k + POSITION
        found.append(Module(f"{name}.pcp_gather", "pcp_gather", (row,), **at))
        pairs = module._compressor_streams()
        if row := sum(c.wkv_gate.weight.shape[0] for c, _ in pairs) * bf16:
            where = f"{name}.compressors.pcp_gather"
            found.append(Module(where, "pcp_gather", (row,), **at))
    return found


def drafter(config):
    """The model `config`'s drafter runs, built on the meta device as a
    simulated run builds its target, its post-load hooks run; None without a
    drafter, on a pipeline stage but the last, which holds none, or for one
    whose passes the step roofline does not lay out: any but DeepSeek-V4.1's
    and DeepSeek-V4's DSpark, whose weights ship with the target's, a
    standalone DSpark draft,
    which `DSparkProposer` builds from the draft's own config, the serial
    drafters of `SERIAL`, which ATOM builds from the target's config, and the
    Eagle3 drafter of `EAGLE3`, which it builds from its own.

    It registers its layers in a copy of ATOM's forward context: ATOM's own
    drafter build registers the same names, and refuses one twice."""
    spec = getattr(config, "speculative_config", None)
    if spec is None or not _last_stage():
        return None
    from atom.spec_decode.drafter import support_draft_model_arch_dict

    arch = spec.draft_model_hf_config.architectures[0]
    built = support_draft_model_arch_dict.get(arch)
    standalone = spec.use_dspark_with_draft()
    if built not in (DSPARK, V4_DSPARK, *SERIAL, EAGLE3) and not standalone:
        return None
    import copy

    from atom.config import CompilationLevel, use_custom_atom_config
    from atom.utils import resolve_obj_by_qualname
    from compass.engines.atom.runner.overrides import (
        FactoriesOnMeta,
        process_weights_after_loading,
        simulated_arch,
    )

    own = copy.copy(config)
    own.compilation_config = copy.copy(config.compilation_config)
    own.compilation_config.static_forward_context = {}
    current, after = own, {}
    if built == EAGLE3:
        # As `EagleProposer._build_draft_model`: its own config, uncompiled,
        # its KV at the draft's dtype, its layer after the target's.
        own.hf_config = spec.draft_model_hf_config
        own.compilation_config.level = CompilationLevel.NO_COMPILATION
        own.kv_cache_dtype = spec.draft_kv_dtype
        after = {"layer_offset": config.hf_config.num_hidden_layers}
    elif standalone:
        # As `DSparkProposer._build_draft_model`: the draft's config at its
        # KV format, uncompiled, its layers numbered after the target's, the
        # engine's config left current: a sliding-window draft sizes its ring by it.
        current = copy.copy(own)
        current.compilation_config = copy.copy(own.compilation_config)
        own.hf_config = spec.draft_model_hf_config
        own.kv_cache_dtype = spec.draft_kv_dtype
        own.compilation_config.level = CompilationLevel.NO_COMPILATION
        after = {"layer_offset": config.hf_config.num_hidden_layers}
    with use_custom_atom_config(current), FactoriesOnMeta(), simulated_arch():
        model = resolve_obj_by_qualname(built)(own, **after)
        process_weights_after_loading(model)
    return model if not standalone or _standalone(model) else None


@contextlib.contextmanager
def _own_all_gather():
    """Put back this process's own `ATOM_USE_CUSTOM_ALL_GATHER`, which
    `driverless.install` turns off for the build and ATOM's Mono plan reads."""
    from atom.process_env import scoped_env

    own = os.environ.get("ATOM_USE_CUSTOM_ALL_GATHER")
    with scoped_env(ATOM_USE_CUSTOM_ALL_GATHER=own):
        yield


@_own_all_gather()
def _build(model: str, tp: int, atom_args, arch: str, tmpdir: str, stage: int = 0):
    """ATOM's config for its arguments, and the model it builds on the meta
    device with no driver, `arch` declared (aiter's MLA planner's arch probe
    too, which an MLA layer asks as it builds under decode context
    parallelism or at few query heads), its quantization config's layer
    names remapped to the model's modules first, as `model_setup.get_model`
    remaps them (GLM-5.3-Flash's KDA in-projection fusion reads them), its
    post-load hooks run as a simulated run's are, under its prefill
    context-parallel group, its key's quantization pinned as a simulated
    runner pins it (`pin_quantization`). Above one pipeline stage, stage
    `stage`'s config and model, built as that stage's ranks build it."""
    from atom.config import set_current_atom_config
    from atom.utils import resolve_obj_by_qualname
    from compass.engines.atom.capture import driverless
    from compass.engines.atom.capture.forward import _config
    from compass.engines.atom.drive import runfile
    from compass.engines.atom.run.step_grid import pin_quantization
    from compass.engines.atom.runner.overrides import (
        FactoriesOnMeta,
        process_weights_after_loading,
    )

    driverless.install(tmpdir, arch)
    driverless._mla_arch_as(arch)
    driverless._prebuilt_kept(arch)
    config = _config(model, tp, atom_args)
    config.parallel_config.pipeline_parallel_rank = stage
    driverless.group(
        config.tensor_parallel_size,
        config.parallel_config.data_parallel_size,
        config.pipeline_parallel_size,
        stage,
        config.prefill_context_parallel_size,
    )
    set_current_atom_config(config)
    from atom.models.registry import support_model_arch_dict

    model_class = resolve_obj_by_qualname(
        support_model_arch_dict[config.hf_config.architectures[0]]
    )
    config.quant_config.remap_layer_name(
        config.hf_config,
        packed_modules_mapping=getattr(model_class, "packed_modules_mapping", {}),
        quant_exclude_name_mapping=getattr(
            model_class, "quant_exclude_name_mapping", {}
        ),
    )
    torch.set_default_dtype(config.torch_dtype)
    with FactoriesOnMeta():
        tree = model_class(config)
        process_weights_after_loading(tree)
    pin_quantization(config)
    # `_config` forces it on, for the capture; the walk reads the server's own.
    config.enforce_eager = runfile._engine_args(atom_args).enforce_eager
    return config, tree


def walked(atom_args, arch: str, stage: int = 0) -> list:
    """The modules `walk` reads off the model a server's ATOM
    arguments `atom_args` build, `arch` declared, and off its block drafter
    (`drafter`), as a simulated run walks them; above one pipeline
    stage, stage `stage`'s, built at its own stage rank (`_build`). It declares
    a device process-wide, so it runs in a process of its own. No KV pool is known
    here, so a kernel ATOM refuses for the pool's size (`mono_plan.under_pool`) stays.
    """
    from compass.engines.atom.drive import runfile

    engine, kept = runfile._engine_args(atom_args), runfile.engine_only(atom_args)
    with tempfile.TemporaryDirectory(prefix="compass-walk-") as tmpdir:
        config, tree = _build(
            engine.model, engine.tensor_parallel_size, kept, arch, tmpdir, stage
        )
        drafted = drafter(config)
    return walk(tree, drafted)


def _standalone(drafted) -> bool:
    """Whether `drafted` is a standalone DSpark draft."""
    return _is(drafted, DRAFT_MODEL) and not _is(drafted, DSPARK, V4_DSPARK)


def _block_width(drafted) -> int:
    """The tokens `drafted` drafts a block of: V4.1's DSpark states its own;
    another's, as `DSparkProposer` resolves it, are the speculative tokens,
    else its config's block size, at most its window where it has one."""
    if _is(drafted, DSPARK):
        return int(drafted.block_size)
    from atom.config import get_current_atom_config

    spec = get_current_atom_config().speculative_config
    hf = spec.draft_model_hf_config
    width = int(spec.num_speculative_tokens or getattr(hf, "dspark_block_size", 0))
    return min(width, int(getattr(drafted, "window_size", None) or width))


def _producer() -> bool:
    """Whether this server is a P/D producer, whose drafter only writes its
    KV (`Drafter.context_kv_only`)."""
    from atom.config import get_current_atom_config
    from atom.kv_transfer.disaggregation import kv_config_has_producer

    return kv_config_has_producer(get_current_atom_config().kv_transfer_config)


def _draft(module, name, width: int):
    """A standalone DSpark draft's work outside its layers' modules: the
    Markov sampler over the whole vocabulary, which the target's LM head
    gathers its logits to, once a position; for each GQA layer its attention
    over the block and the context before it, at the draft's KV format; and
    for each layer the modules that write its KV from the target's rows: a
    GQA layer's QKV projection, its K and V rows alone but for MiniMax-M3's
    (`write_context_kv`), K norm and rotation, or MiniMax-M3's one GEMM and one
    launch over every layer (`_write_context_tail`), an MLA layer's whole A
    projection, latent norm and rotation (`write_context_kv_latent`), whose
    block attends through its MLA `Attention`. A layer of another attention
    is unclassified, by its attention's class."""
    from atom.config import get_current_atom_config

    markov = (module.vocab_size, module.markov_head.rank, width)
    found = [Module(f"{name}.markov", "markov", markov)]
    ring = getattr(module, "window_ring", None)
    window = ring.window if ring else int(getattr(module, "sliding_window", 0) or 0)
    if ring:
        row = module.fc.weight.shape[1]
        taps = {"kernels": row // module.hidden_size, "draft": CONTEXT}
        found.append(Module(f"{name}.taps", "pick_rows", (row, row), **taps))
        copied = (ring.slot_bytes,)
        found.append(Module(f"{name}.ring", "image_copy", copied, draft=CONTEXT))
    joined = getattr(module, "_context_kv_weight", lambda: None)()
    drafted = get_current_atom_config().speculative_config.draft_kv_dtype
    for i, layer in enumerate(module.layers):
        attn, where = layer.self_attn, f"{name}.layers.{i}.self_attn"
        cache = getattr(attn, "mla_attn", attn)
        kv = FORMATS.get(getattr(cache, "kv_cache_dtype", None) or drafted)
        if _is(layer, MLA_DRAFT_LAYER) and kv:
            parts = ("fused_qkv_a_proj", "kv_a_layernorm", "rotary_emb")
            found += _context(attn, where, parts)
            row = cache.impl.kv_lora_rank + cache.impl.qk_rope_head_dim
            if cache.impl._ctx_kv_fusion_enabled:  # its rotation's kernel writes
                stored = (row * ELEMENT_BYTES[kv],) * 2
                found[-1] = dataclasses.replace(found[-1], write=stored)
            else:
                write = Module(f"{where}.kv_write", "kv_write", (1, 1, row // 2), kv)
                found.append(dataclasses.replace(write, draft=CONTEXT))
            continue
        elif _is(layer, GQA_DRAFT_LAYER) and kv:
            dims = (attn.num_heads, attn.head_dim, window, attn.num_kv_heads)
            read = getattr(attn, "block_attn", None)
            fp8 = _is(attn, M3_DRAFT) and kv == "fp8"  # `sparse_pa_per_row`
            act = "fp8" if fp8 or getattr(read, "casts_q", False) else ACT
            found.append(Module(where, "block_attention", dims, kv, act=act))
            if not any(_fused_write(attn)):
                dims = (attn.num_heads, attn.num_kv_heads, attn.head_dim)
                writes = [Module(f"{where}.kv_write", "kv_write", dims, kv)]
                if kv == "fp8":  # K, then V, saturated first (`_write_kv`)
                    both = (2 * attn.num_kv_heads * attn.head_dim,) * 2
                    writes.append(Module(f"{where}.clamp", "hc_mix", both, kernels=2))
                for write in writes:
                    found += [write, dataclasses.replace(write, draft=CONTEXT)]
            parts = ("qkv_proj", "k_norm", "rotary_emb")
        else:
            what = f"{type(attn).__name__} at {where}"
            found.append(Module(what, UNCLASSIFIED, draft=CONTEXT))
            continue
        proj, *rest = _context(attn, where, parts)
        if joined and i:
            continue
        if joined:
            # The caches are one pool's, so one launch writes every layer's.
            n, rope = len(module.layers), rest[-1]
            dims = (n * (rope.dims[0] - _widths([attn.q_norm])),)  # its K norms too
            write = (n * rope.write[0],) * 2
            proj = dataclasses.replace(proj, dims=tuple(joined[0].shape))
            rest = [dataclasses.replace(rope, dims=dims, write=write)]
        elif _is(attn, M3_DRAFT):  # its rope norms K too, and here has no query
            dims = (rest[-1].dims[0] - _widths([attn.q_norm]),)
            rest = [dataclasses.replace(rest[-1], dims=dims)]
        else:
            dims = (2 * attn.kv_size, *proj.dims[1:])
            proj = dataclasses.replace(proj, dims=dims)
        found += [proj, *rest]
    return found


def _context(attn, where: str, parts) -> list[Module]:
    """`attn`'s modules `parts`, each as `_classify` reads it, on the
    target's rows."""
    found = []
    for part in parts:
        m = _classify(getattr(attn, part), f"{where}.{part}", attn)
        if not isinstance(m, Module):
            what = f"{type(getattr(attn, part)).__name__} at {where}.{part}"
            m = Module(what, UNCLASSIFIED)
        found.append(dataclasses.replace(m, draft=CONTEXT))
    return found


def _v4_dspark(module, name, width: int):
    """DeepSeek-V4's DSpark outside its stages' modules: the last stage's
    reduction of its residual copies (`hc_head`), the Markov sampler over the
    whole vocabulary, which the target's LM head gathers its logits to, once a
    position, and the launch that writes each block row's list of KV slots: the
    window's and the block's, of an int32 each."""
    last = module.model.mtp[-1]
    slots = module.model.mtp[0].window_size + width
    dims = (last.hc_mult, last.norm.weight.shape[0])
    markov = (module.vocab_size, module.markov_rank, width)
    return (
        Module(f"{name}.hc_head", "hc_head", dims),
        Module(f"{name}.markov", "markov", markov),
        Module(f"{name}.index_lists", "launch", (2 * slots, 4)),
    )


def _v4_writes(attn, name, most: int) -> list[Module]:
    """A V4 attention's window writes, a plane each, which a decode's KV norm runs
    (`qk_norm_rope_maybe_quant`) but over a DSpark stage's bf16 window."""
    from atom.model_ops.v4_kernels.v4_quant import V4_DIM_QK_PACKED, V4_DIM_ROPE

    fused = not hasattr(attn, "window_kv_dtype")
    rows = (V4_DIM_QK_PACKED, 2 * V4_DIM_ROPE) if attn.kv_fp8 else (2 * attn.head_dim,)
    return [
        Module(f"{name}.window_write", "window_write", (n, most), write=(n * fused, 0))
        for n in rows
    ]


def _unrotated(name, heads: int, dim: int, rope: int, fp8: bool) -> Module:
    """The launch that rotates V4's or V4.1's attention output back before `wo_a`: its
    rope lanes in place, or all of it into the fp8 a quantized `wo_a` reads, whose
    E8M0 scales are left out of this lower bound (`inverse_rope_group_quant`)."""
    dims = (heads * dim, heads * dim // 2) if fp8 else (heads * rope,) * 2
    return Module(f"{name}.wo_inverse_rope", "hc_mix", dims)


def _v4_unrotated(attn, name) -> Module:
    heads, dim, rope = attn.n_local_heads, attn.head_dim, attn.rope_head_dim
    return _unrotated(name, heads, dim, rope, attn._wo_a_mxscale)


def _v4_fake_fp8(attn, name) -> tuple[Module, ...]:
    """The eager operators that pass a DSpark stage's KV, but its rope lanes, through
    fp8 and back (`_fake_fp8_e4m3_inplace`), a launch each: a scale a block of 64."""
    kv = attn.head_dim - attn.rope_head_dim
    fp8, scale = kv // 2, kv // 64  # in bf16 elements
    row, back = (kv, kv), (kv + scale, kv)
    # abs, amax, the scale's own five, div, clamp, to fp8, to bf16, mul, copy_.
    ops = (row, (kv, scale), *[(scale, scale)] * 5, back, row)
    ops += ((kv, fp8), (fp8, kv), back, row)
    return tuple(Module(f"{name}.fake_fp8.{i}", "hc_mix", d) for i, d in enumerate(ops))


def _v4_stage(attn, name, most: int):
    """A DeepSeek-V4 DSpark stage's attention: over the block and the window
    before it, the window at fp8 beside an fp8 KV cache, else bf16
    (`DSparkLayer.dspark_fp8_planned`); then the modules that write the
    window's KV from the target's rows (`_compute_main_kv`): the whole QKV A
    projection, the KV norm and the rotation of its rope dims, which V4's
    rotary tables run inside the kernel that reads them; and the copy of each
    request's last rows into the window (`write_context_kv_rows`), a launch a
    plane, of which an fp8 window has two (`swa_write_2buff_prepacked`). Over a
    bf16 window both pass their KV through fp8 (`_v4_fake_fp8`)."""
    from atom.config import get_current_atom_config

    window = "fp8" if get_current_atom_config().kv_cache_dtype == "fp8" else "bf16"
    dims = (attn.n_local_heads, attn.head_dim, attn.window_size)
    rotary = Module(f"{name}.rotary_emb", "rotary", (attn.rope_head_dim,))
    writes = _v4_writes(attn, name, most)
    if window == "fp8":  # `quantize_bf16_to_v4_2buff_triton`
        packed = (attn.head_dim, sum(w.dims[0] for w in writes) // 2)
        writes.insert(0, Module(f"{name}.quantize", "hc_mix", packed))
    faked, held = () if window == "fp8" else _v4_fake_fp8(attn, name), ()
    if window == "bf16":  # `dspark_paged_window_gather`'s zeros and copy, then the
        # concatenation with the block's rows, `most` with the window's
        k, rows = attn.head_dim, attn.window_size
        passes = {"zeros": (0, k, rows), "gather": (k, k, rows), "join": (k, k, most)}
        held = [Module(f"{name}.window_{n}", "hc_mix", d) for n, d in passes.items()]
    context = (*_context(attn, name, ("wqkv_a", "kv_norm")), rotary, *faked, *writes)
    return (
        Module(name, "block_attention", dims, window),
        _v4_unrotated(attn, name),
        *held,
        *faked,
        *(dataclasses.replace(m, draft=CONTEXT, write=(0, 0)) for m in context),
    )


def _replay(tree):
    """The first decoder layer, the last layer and the window of a V4.1
    `tree` that replays its decoder on a prefill's last rows, else None."""
    if not (_is(tree, V41_RUNTIME) and tree.replay):
        return None
    return tree.decoder_start, tree.last_layer, tree.config.sliding_window


def _replayed(replay, layer: int, m: Module) -> int:
    """`Module.replay` for `m`, a module of `layer`: the decoder's window, the last
    layer's last row past what stores the window's KV (`WHOLE`), and every row
    before the decoder and for the first decoder layer's Engram, first mix and
    compression."""
    if replay is None:
        return 0
    start, last, window = replay
    if layer == last and not m.name.endswith(WHOLE):
        return 1
    before = any(part in m.name for part in (".engram", ".attn_hc", ".compressor"))
    before = before or m.kind == "index_keys"
    return window if layer > start or layer == start and not before else 0


def _runs(name: str, module) -> tuple[bool, bool, bool]:
    """`Module.runs` of the module `name` of a V4.1 target. A rank with no request
    enters neither its attention nor its Engram (`v41_attention`, `v41_engram`), but
    where a token graph replays the attention: it holds the launches outside the eager
    regions, the projections, and the norms and the rotation where they are."""
    from atom.config import get_current_atom_config
    from atom.utils import envs

    if ".attn." not in f"{name}." and ".engram." not in f"{name}.":
        return Module.runs
    pool = get_current_atom_config().kv_cache_dtype
    held = ("wqkv_a", "wq_b", "wo_")
    if not (pool == "fp8" and getattr(module, "fused_attn", False)):
        held += ("qk_norm",)
    if pool == "bf16" or pool == "fp4" and envs.ATOM_DSV41_A8W4_ATTN == "off":
        held += ("rotary_emb",)
    return True, name.partition(".attn.")[2].startswith(held), False


def _replay_launches(tree, drafted=None) -> list[Module]:
    """The launches of a V4.1 `tree` outside its modules: the reduction of the streams
    its last layer hands on (`SinglePassHCState.collapse`), their mean before each
    layer its DSpark `drafted` taps, which reads none of a rank with no request
    (`write_context_kv`), and those of a prefill. On a rank with no request: each
    attention's output zeroed, or where a token graph replays a fused attention its fp8
    planes (`_zero_mxfp8`); and the forward's output zeroed again, its bytes counted
    once (`v41_end_forward`). Each half of a split step runs these, the reduction and the
    last past its last layer's exchange. Of one that replays its decoder: its output
    zeroed, on every row; and where it finishes a prompt (`DecoderGraph.run`, `QueryRows`,
    `_replayed`) the gather of the window's rows, the normed ones, in fp8 and its scales
    too where the first mix quantizes them, and the residual copies; at the last row,
    those of the last layer's Q in fp8 and of its residual, then of its position and its
    index pointers, a few words each; the window's and the last row's own index pointers
    and the latter's lists, a few KiB; and the last row written into the output. A tail
    of padding gathers its rows, residual and position, reduces its streams, and runs
    none of the others."""
    from atom.config import get_current_atom_config

    config, replay, kind = tree.config, _replay(tree), "replay_launch"
    width, copies = config.hidden_size, config.hc_mult * config.hidden_size
    zeros, graph, pads = (False, False, True), (False, True, False), (False, True, True)
    taps = drafted.config.dspark_target_layer_ids if _is(drafted, DSPARK) else ()
    reduced = (copies + width, width)
    end = len(tree.layers)
    found = [Module("end_forward.zeros", kind, (0, 0), layer=end, runs=pads)]
    alone = (True, False, False, False)
    for n, layer in enumerate(tree.layers):
        attn, at = layer.attn, f"layers.{n}"
        own = [Module(f"{at}.attn.zeros", kind, (0, width), layer=n, runs=zeros)]
        if attn.fused_attn and get_current_atom_config().kv_cache_dtype == "fp8":
            # Q's fp8 plane, `q_lora_rank` wide, O's, and the scales, in bf16 elements.
            planes = (0, (config.q_lora_rank + attn.heads * attn.head_dim) * 33 // 64)
            own += [Module(f"{at}.attn.planes", kind, planes, runs=graph, kernels=4)]
        if n in taps:
            own += [Module(f"{at}.tap", "hc_mix", reduced, layer=n, runs=alone)]
        if layer is tree.layers[-1]:
            own += [Module(f"{at}.streams", "hc_mix", reduced, layer=end)]
        found += [dataclasses.replace(m, replay=_replayed(replay, n, m)) for m in own]
    if not replay:
        return found
    start, _, window = replay
    fp8 = width // 2 + width // 64 if _on(tree.layers[start], "hc_fuse_quant") else 0
    gathers = {
        "tail": (width + fp8 + copies, window),
        "query": (config.q_lora_rank // 2, 1),
        "residual": (copies, 1),
        "positions": (0, 1),
        "pointers": (0, 1),
        "tail_indptrs": (0, window),
        "query_indptrs": (0, 1),
        "query_lists": (0, 1),
        "output": (width, 1),
    }
    padded = ("tail", "residual", "positions")
    found.append(Module("replay.zeros", kind, (0, width)))
    return found + [
        Module(
            f"replay.{name}",
            kind,
            (n, n),
            replay=rows,
            runs=(True, name in padded, name in padded),
        )
        for name, (n, rows) in gathers.items()
    ]


def _mixed(norm, parent) -> tuple[int, ...]:
    """A `Module`'s `mixed` for `norm` of `parent`, () where it scores no Kimi-K3
    `AttnRes` or one that has no block to mix yet."""
    for seam in parent.children():
        if not (_is(seam, K3_SEAM) and seam.norm is norm):
            continue
        blocks, ranks, least = seam.num_blocks, 1, 0
        if blocks is None:  # the output mix: every block the layers store
            config = parent.config
            blocks = -(-config.num_hidden_layers // config.attn_res_block_size)
        moe = getattr(parent, "block_sparse_moe", None)
        if seam is getattr(parent, "mlp_attn_res", None) and moe and moe.row_shardable:
            from atom.models.kimi_k3.model import _MOE_ROW_SHARD_MIN_TOKENS

            # The rows `takes_row_tail` shards.
            ranks = moe.tp_size
            least = max(moe._dual_stream_token_threshold + 1, _MOE_ROW_SHARD_MIN_TOKENS)
        return (blocks, ranks, least) if blocks else ()
    return ()


def _reduced_after(tree) -> dict[int, int]:
    """The linears of `tree` built not to reduce their result whose Kimi-K3
    layer all-reduces their partial sum right after them, by `id`, each to
    its TP width: an MoE layer's attention output projection at TP8, handed
    to `kimi_k3_post_attention_forward` (`KimiDecoderLayer.post_attention_op`,
    a KDA layer's and an MLA layer's alike, DCP or not), and a latent MoE's
    shared experts' down projection (`KimiSparseMoeBlock.split_moe_forward`,
    the dual-stream form's on its side stream). A prefill the TP8 tail
    row-shards (`takes_row_tail`, 4096 tokens or more) reduce-scatters each
    and all-gathers what follows it, the attention's into the MoE input, the
    shared experts' into the layer's output: the all-reduce's bytes in one
    link hop more, which this lower bound leaves out. That tail also
    reduce-scatters the routed experts' partial where `moe` prices an
    all-reduce, and runs the routed norm and up projection and the residual
    mix on a rank's eighth of the rows, which are priced on every row but for
    the stored blocks the mix reads (`_mixed`): an over-count on those steps,
    not priced apart here."""
    found = {}
    for module in tree.modules():
        if _is(module, K3_LAYER) and getattr(module, "post_attention_op", False):
            o_proj = module.self_attn.o_proj
            found[id(o_proj)] = o_proj.tp_size
        shared = getattr(module, "shared_experts", None)
        if _is(module, K3_MOE) and module.use_latent_moe and shared is not None:
            down = shared.down_proj
            if not down.reduce_results:
                found[id(down)] = down.tp_size
    return found


def _drafts_kv(module, parent) -> bool:
    """Whether `module` runs in its drafter's pass over the target's rows: a
    V4.1 or V4 stage's `main_proj` and `main_norm`, a standalone draft's
    `fc` and `hidden_norm`, or Kimi-K3's `context_proj` and `context_norm`."""
    held = ()
    if _is(parent, DRAFT_BLOCK, V4_DSPARK_LAYER):
        held = ("main_proj", "main_norm")
    elif _standalone(parent):
        held = ("fc", "hidden_norm", "context_proj", "context_norm")
    return any(module is getattr(parent, h, None) for h in held)


def _before_passes(module, parent) -> bool:
    """Whether `module` runs once a step, in its serial drafter's first pass
    alone: an Eagle3 drafter's `fc` and its aux chunks' norms (`fc_norm`),
    before that pass; an MTP layer's DSA indexer, DeepSeek-V3.2's or
    GLM-5-Next's, where the later passes reuse its selection
    (`_mtp_shares_selection`)."""
    held = ("fc", "fc_norm") if _is(parent, EAGLE3) else ()
    if _is(parent, *DSA) and _mtp_shares_selection(parent):
        held = ("indexer",)
    return any(module is getattr(parent, h, None) for h in held)


def _mtp_shares_selection(attention) -> bool:
    """Whether an MTP drafter's later passes reuse the selection its first
    pass's indexer makes, as `EagleProposer.share_mtp_indices` decides it: the
    MTP method, a draft config with a top k that says so
    (`index_share_for_mtp_iteration`), no decode or prefill context
    parallelism."""
    from atom.config import get_current_atom_config
    from atom.distributed.pcp_utils import pcp_is_enabled

    spec = get_current_atom_config().speculative_config
    draft = spec.draft_model_hf_config
    shares = getattr(draft, "index_share_for_mtp_iteration", False)
    one = _dcp(_dsa_mla(attention).impl) == 1 and not pcp_is_enabled()
    return spec.method == "mtp" and shares and hasattr(draft, "index_topk") and one


def _inside(module, parent) -> bool:
    """Whether `module` runs inside a kernel its V4.1 or GLM-5-Next parent is
    priced as: a block's or a GLM layer's norms in its mixes, an attention's
    Q and KV norms in their one launch, a compressor's norm in its pooling,
    an indexer's key projection and norm in its index keys; or inside a KDA
    layer's convolution or in-projection (`KDA_HELD`); or, Qwen4-Exp's,
    inside its attention's one Q and K norm launch (`qk_norm`); or a DSA
    indexer's key norm and rotary in its fused key write, where
    `Indexer.forward_impl` calls neither (the rope, NoPE and OPUS writers); or
    the norms an attention's rotary embedding runs (`_fused_norms`).
    Or not at all: the indexer norms of a MiniMax-M3 sparse layer that reuses
    an earlier layer's selection, or the indexer of such a DeepSeek-V4 layer."""
    held = ()
    if _is(parent, M3_SPARSE) and parent.skip_index_topk:
        held = ("index_q_norm", "index_k_norm")
    elif _is(parent, V4 + "DeepseekV4Attention") and parent.skip_topk:
        held = ("indexer",)
    elif _is(parent, V41_BLOCK):
        held = ("attn_norm", "ffn_norm")
    elif _is(parent, GLM_LAYER):
        held = ("input_layernorm", "post_attention_layernorm")
    elif _is(parent, V41_ATTENTION):
        held = ("q_norm", "kv_norm")
    elif _is(parent, QSA):
        held = ("q_norm", "k_norm", "qk_norm")
    elif _is(parent, COMPRESSOR):
        held = ("norm",)
    elif _is(parent, V41_INDEXER):
        held = ("wk", "k_norm")
    elif _is(parent, KDA):
        held = KDA_HELD
    elif _exactly(parent, DSA_INDEXER) and (
        parent.use_qk_rope_cache_fusion
        or parent.use_nope_cache_fusion
        or parent._indexer_opus
    ):
        held = ("k_norm", "rotary_emb")
    norms = [getattr(parent, h, None) for h in held] + _fused_norms(parent)
    return any(module is n for n in norms)


def _m3_reduces(module, name, parent) -> bool:
    """Whether `module` is a MiniMax-M3 norm that all-reduces the sub-layer
    output before it: a decoder layer's two, but the first layer's input
    norm, and the model's final norm."""
    if _is(parent, M3 + "MiniMaxM3Model"):
        return module is parent.norm
    if not _is(parent, M3 + "MiniMaxM3DecoderLayer"):
        return False
    if module is parent.input_layernorm:
        return LAYER.search(name).group(1) != "0"
    return module is parent.post_attention_layernorm


def _sp_prefill(model) -> str | None:
    """Why a MiniMax-M3 model is refused where ATOM built it for its
    sequence-parallel prefill (`sp_state.supported`, `ATOM_M3_SP_PREFILL` under
    pure TP, `minimax_m3/sp_prefill.py`): a prefill of `ATOM_M3_SP_MIN_TOKENS`
    tokens or more, each two-batch-overlap micro-batch of
    `ATOM_M3_SP_MIN_UBATCH_TOKENS` or more, runs its layers on each TP rank's
    share of the tokens, its two all-reduces an all-to-all and a reduce-scatter
    with all-gathers, through each attention's unsharded `o_proj` copy, which
    no roofline class prices. None where ATOM built it without."""
    if not getattr(getattr(model, "sp_state", None), "supported", False):
        return None
    from atom.utils import envs

    least = envs.ATOM_M3_SP_MIN_TOKENS
    return (
        f"each TP rank's share of a prefill of {least} tokens or more "
        "(ATOM_M3_SP_PREFILL, ATOM_M3_SP_MIN_TOKENS), its all-reduces an "
        "all-to-all, a reduce-scatter and all-gathers, which no roofline class "
        "prices"
    )


def _tp_width() -> int:
    """The TP group's width."""
    from aiter.dist.parallel_state import get_tensor_model_parallel_world_size

    return get_tensor_model_parallel_world_size()


def _first_stage() -> bool:
    """Whether this rank is its pipeline's first stage, the one that embeds."""
    from aiter.dist.parallel_state import get_pp_group

    return get_pp_group().is_first_rank


def _last_stage() -> bool:
    """Whether this rank is its pipeline's last stage, the one that drafts."""
    from aiter.dist.parallel_state import get_pp_group

    return get_pp_group().is_last_rank


def _exactly(module, name: str) -> bool:
    """Whether `module`'s class is `name` itself."""
    return f"{type(module).__module__}.{type(module).__qualname__}" == name


def _sums_shared(moe, layer) -> bool:
    """Whether `moe`, `layer`'s block, sums its shared expert in a launch of its own."""
    if getattr(moe, "shared_experts", None) is None:
        return False
    if _is(moe, V4 + "MoE"):
        # Above TP1 the all-reduce adds it, on MegaMoE the experts' kernel may.
        return moe.tp_size == 1 and moe.experts._shared_in_expert is None
    # Under TP MegaMoE that kernel adds it; a TP1 producer's next norm may.
    return not (getattr(moe, "tp_mega", False) or getattr(layer, "tp1_defer", False))


def _classify(module, name, parent):
    """`module`'s `Module`, `NOTHING`, `DESCEND`, None if unclassified, or why
    it is refused."""
    if parent is not None and _inside(module, parent):
        return NOTHING
    if _is(module, KDA):
        return (*_kda(module, name), DESCEND)
    if _is(module, K3_MLA):
        width = module.num_local_heads * module.v_head_dim
        return Module(f"{name}.gate", "act", (width,)), DESCEND
    if _is(module, NEXT_ATTENTION) and module.attn_output_gate:
        return Module(f"{name}.gate", "act", (module.q_size,)), DESCEND
    if _is(module, NEXT_MOE) and module.shared_expert is not None:
        hidden = module.experts.hidden_size
        return Module(f"{name}.shared_gate", "act", (hidden,)), DESCEND
    if _is(module, *SHARED_MOE) and _sums_shared(module, parent):
        hidden = module.experts.hidden_size
        return Module(f"{name}.shared_sum", "act", (hidden,)), DESCEND
    if _is(module, GLM_LAYER):
        width = module.input_layernorm.weight.shape[0]
        mix = Module(name, "mhc", (module.hc.hc_mult, width))
        return mix, mix, DESCEND
    if _is(module, GLM_INDEXER):
        found = _kpool_index(module, name)
        return found and (*found, DESCEND)
    if _is(module, GLM_MLP):
        return Module(name, "act", (_in_width(module.down_proj),)), DESCEND
    if _exactly(module, DSA_INDEXER):
        if not _is(parent, DSA_ATTENTION, K3_MLA):
            return None  # another attention's
        # Kimi-K3.1's runs on every DSA layer (`KimiFullAttention._gated_core`).
        if _is(parent, DSA_ATTENTION) and parent.skip_topk:
            return NOTHING
        found = _dsa_index(module, name, parent)
        return found and (*found, DESCEND)
    weight = getattr(module, "weight", None)
    fmt = FORMATS.get(getattr(weight, "dtype", None))
    if (qwen := _qwen(module, name, parent, fmt)) is not None:
        return qwen
    if (muse := _muse(module, name, parent)) is not None:
        return muse
    if _is(module, V4 + "Block"):
        # Its two residual mixes hold its norms, and no module is one (V4.1's too).
        mix = Module(name, "mhc", (module.hc_mult, module.attn_norm.weight.shape[0]))
        if not _is(module, V4_MTP_BLOCK):
            return mix, mix, DESCEND
        head = Module(f"{name}.hc_head", "hc_head", mix.dims, head=True)
        dims = (0, None, module.attn.window_size, 4, 4, 4)
        return mix, mix, head, Module(f"{name}.index_lists", "launch", dims), DESCEND
    if _is(module, V4 + "DeepseekV4Model"):
        # `compute_logits` reduces its residual copies, in no module.
        dims = (module.hc_mult, module.norm.weight.shape[0])
        head = Module(f"{name}.hc_head", "hc_head", dims, logits=True)
        # A window list for each compression ratio, and the entries no indexer picks.
        attns = [block.attn for block in module.layers]
        ratio = max((a.compress_ratio for a in attns if not a.indexer), default=0)
        size = 4 * len({a.compress_ratio for a in attns})
        dims = (ratio, None, attns[0].window_size, size, size, 4)
        lists = Module(
            f"{name}.index_lists", "launch", dims, launches=(1, 0, 0), layer=0
        )
        if all(a.indexer is None or a.indexer._indexer_fp4 for a in attns):
            return head, lists, DESCEND
        from atom.config import get_current_atom_config

        dims = (get_current_atom_config().kv_cache_block_size, None, 0, 4, 4, 4)
        tables = Module(f"{name}.block_tables", "launch", dims, layer=0)
        return head, lists, tables, DESCEND
    if _is(module, V41_BLOCK):
        width = module.attn_norm.weight.shape[0]
        mix = Module(name, "mhc", (module.hc_attn_fn.shape[1] // width, width))
        return dataclasses.replace(mix, name=f"{name}.attn_hc"), mix, DESCEND
    if _is(module, V41_ATTENTION):
        found = _csa2(module, name)
        return found and (*found, DESCEND)
    if _is(module, DSPARK):
        return (*_dspark(module, name), DESCEND)
    if _standalone(module):
        return (*_draft(module, name, _block_width(module)), DESCEND)
    if _is(module, V4_DSPARK):
        return (*_v4_dspark(module, name, _block_width(module)), DESCEND)
    if _is(module, V4 + "DeepseekV4Attention") and _is(parent, V4_DSPARK_LAYER):
        return (*_v4_stage(module, name, parent.write_per_batch), DESCEND)
    if _is(module, M3_MLP):
        return Module(name, "act", (_in_width(module.down_proj),)), DESCEND
    if _is(module, M3 + "MiniMaxM3Model") and (why := _sp_prefill(module)):
        return why
    if _is(module, V4 + "DeepseekV4Attention"):
        # Its forward calls the attention and its window's writes as functions.
        ix = module.indexer
        dims = (module.n_local_heads, module.head_dim, module.window_size)
        dims += (module.compress_ratio,)
        dims += (ix.index_topk, ix.n_heads, ix.head_dim) if ix else (0, 0, 0)
        if module.skip_topk:  # it attends an earlier layer's selection, scoring none
            dims = (*dims[:5], 0, 0)
        # Its int32 index lists, but the top k's where its own indexer writes them.
        dims += (None if dims[5] else 0, 4)
        # ponytail: the KV is read at fp8, its narrowest format; the window
        # rows held in bf16 are left out of this lower bound.
        q = "fp8" if module.kv_fp8 else "bf16"
        index = "fp4" if ix and ix._indexer_fp4 else "fp8"
        attn = Module(name, "sparse_attention", dims, "fp8", act=q, index=index)
        writes = _v4_writes(module, name, module.window_size)
        return attn, *writes, _v4_unrotated(module, name), DESCEND
    if _is(module, V4 + "Expert"):
        # Its activation is a function its forward calls, not a module.
        return Module(name, "act", (_in_width(module.w2),)), DESCEND
    if _is(module, OPS + "moe.FusedMoE"):
        found = _moe(module, name, parent)
        if not isinstance(found, Module):
            return found
        if _is(parent, MUSE_MOE):
            found = _muse_experts(found, parent)
        topk = Module(f"{name}.topk", "launch")
        own = _is(parent, QWEN_MOE) and parent.fuse_shared
        if own and not parent.use_gfx942_tuned_moe and parent._single_token_supported():
            # `moe_decode_single_token` takes a lone row, and picks its experts itself
            # where their weights are normalized.
            found = dataclasses.replace(found, lone=2)
            topk = dataclasses.replace(topk, lone=int(not module.renormalize))
        return topk, found, NOTHING
    if _is(module, OPS + "embed_head.ParallelLMHead"):
        return fmt and Module(name, "lm_head", tuple(weight.shape), fmt, module.tp_size)
    if _is(module, OPS + "embed_head.ReplicatedEmbedding"):
        return Module(name, "embedding", (weight.shape[1],))  # whole: no collective
    if _is(module, OPS + "embed_head.VocabParallelEmbedding"):
        if not _first_stage():
            return NOTHING
        return Module(name, "embedding", (weight.shape[1],), ranks=module.tp_size)
    gates = (
        "torch.nn.modules.linear.Linear",
        MUSE_ROUTER,
        OPS + "linear.ReplicatedLinear",
    )
    if _is(module, *gates) and weight.dtype == torch.float32:
        # Its input cast to fp32, its output fp32 (GLM-5-Next's router gate,
        # Muse Spark's router).
        dims = (weight.shape[0], weight.shape[1])
        return Module(name, "gemm", dims, "fp32", act="fp32")
    if _is(module, OPS + "linear.LinearBase", "torch.nn.modules.linear.Linear"):
        if not fmt:
            return None
        if weight.dim() != 2:
            return Module(name, "conv", (weight.shape[0],), fmt)
        reduces = _is(module, ROW) and module.reduce_results
        ranks = module.tp_size if reduces else 1
        quant = getattr(getattr(module, "quant_type", None), "name", "No")
        # A quantized linear quantizes its input to its weight's format.
        act = "bf16" if quant == "No" else fmt
        if getattr(module, "native_a8_group_rows", None) is not None:
            act = "bf16" if module.runs_bf16 else "fp8"  # its weight dequantized
        if getattr(parent, "_wo_a_mxscale", False) and module is parent.wo_a:
            # V4 quantizes the input to the weight's fp8 for its batched GEMM.
            act = FORMATS.get(parent._wo_a_fp8_dtype)
        if attention := _mla_up_of(module, parent):
            from atom.utils import envs

            if envs.ATOM_USE_TRITON_MXFP4_BMM:
                return None
            mla, kv = attention.impl, FORMATS.get(attention.kv_cache_dtype)
            dims = (mla.num_heads, mla.qk_nope_head_dim, mla.v_head_dim)
            dims += (_in_width(module),)
            if (dcp := _dcp(mla)) > 1:
                dims += (dcp,)
            # A sparse form not priced leaves its attention unclassified.
            sparse = _sparse(mla) or ()
            return kv and Module(
                name,
                "mla_up",
                dims,
                fmt,
                act=act,
                kv=kv,
                kv_out=_kv_out(mla),
                rope=mla.qk_rope_head_dim,
                sparse=sparse,
                **_mla_paths(mla),
            )
        dims = (weight.shape[0], _in_width(module))
        if qrep := _qrep_of(module, parent):
            return Module(name, "gemm", dims, fmt, ranks, act=act, qrep=qrep)
        if _is(parent, V4_MTP_BLOCK) and module is parent.h_proj:
            dims += (parent.hc_mult,)  # each residual copy of each token
        if _is(parent, QWEN_MTP) and module is parent.fc_hidden:
            dims += (parent.hc_count,)  # each stream of each token
        if gathers := _is(parent, *GATHERED_FC) and module is parent.fc:
            ranks = module.tp_size
        return Module(name, "gemm", dims, fmt, ranks, act=act, gathers=gathers)
    if _is(module, *NORMS):
        if _is(parent, V4_MTP_BLOCK) and any(
            module is n for n in (parent.enorm, parent.hnorm, parent.norm)
        ):
            copies = parent.hc_mult if module is parent.hnorm else 1
            head = module is parent.norm  # its LM head's input
            return Module(name, "norm", (copies * weight.shape[0],), head=head)
        mixed = (getattr(parent, "attn_norm", None), getattr(parent, "ffn_norm", None))
        if _is(parent, V4 + "Block") and any(module is n for n in mixed):
            return NOTHING  # it runs in its block's mixes
        fused = getattr(module, "fused_allreduce", False)
        tp = _tp_width() if fused or _m3_reduces(module, name, parent) else 1
        logits = _is(parent, *NORMED_IN_LOGITS) and module is parent.norm
        dims = (weight.shape[0],)
        write = 0
        if _is(parent, V4 + "DeepseekV4Attention") and module is parent.kv_norm:
            write = sum(w.write[0] for w in _v4_writes(parent, name, 0))
        norm = Module(name, "norm", dims, ranks=tp, fused=tp > 1, logits=logits)
        gated = _is(module, "atom.model_ops.layernorm.RMSNormGated")
        adds = 2 if name.endswith(DRAFT_FINALS) else handed(module, name, parent)
        norm = dataclasses.replace(norm, residual=0 if gated else adds)
        return dataclasses.replace(norm, write=(write, 0), mixed=_mixed(module, parent))
    if _is(module, GATED_NORM) and _is(parent, KDA):
        # Each head of each token, its output in fp8 where it fuses o_proj's
        # per-token quant (`rmsnorm_gated`).
        out = FORMATS.get(module.quant_dtype or torch.bfloat16)
        dims = (parent.num_local_heads * weight.shape[0],)
        return out and Module(name, "gated_norm", dims, out)
    if _is(module, "aiter.rotary_embedding.RotaryEmbedding"):
        impl = getattr(getattr(parent, "attn", None), "impl", parent)
        norms, most = _fused_norms(parent), 0
        dense = any(_exactly(impl, n) for n in DENSE_MHA) and not impl.use_triton_attn
        if norms and dense and _is(norms[0], OPS + "layernorm.GemmaRMSNorm"):
            from atom.utils import envs

            # `rope_cache` launches Gemma's norms, the rotation and the write apart past it.
            most = envs.ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS or -1
        dims = (module.rotary_dim + _widths(norms),)
        return Module(name, "rotary", dims, write=_fused_write(impl), chunk=most)
    if _is(module, OPS + "paged_attention.Attention"):
        kv = FORMATS.get(module.kv_cache_dtype)
        if module.use_mla:
            mla = kv and _mla(module.impl, name, kv, _is(parent, *DSA))
            return mla and dataclasses.replace(mla, **_mla_paths(module.impl))
        # An impl a model plugs in, even one derived from the dense one (as
        # MiniMax-M3's sparse attention is), runs a kernel of its own.
        impl = type(module.impl)
        if f"{impl.__module__}.{impl.__qualname__}" == SPARSE_MHA:
            return _m3_sparse(module, name)
        if f"{impl.__module__}.{impl.__qualname__}" not in DENSE_MHA:
            return None
        dims = (module.num_heads, module.num_kv_heads, module.head_dim)
        if (window := getattr(module.impl, "sliding_window", -1)) > 0:
            from atom.utils import envs

            # A prefill reads its window alone only through unified attention
            # (`PagedAttentionImpl.dispatch_backend`), which then runs every
            # decode too (`_dispatch_decode`).
            alone = envs.ATOM_USE_UNIFIED_ATTN or module.impl.use_flash_layout
            dims += (window, int(not alone))
        fp8 = _fp8_products(module.impl, name) if kv == "fp8" else {}
        write = Module(f"{name}.kv_write", "kv_write", dims[:3], kv)
        write = dataclasses.replace(write, write=_fused_write(module.impl))
        return kv and (Module(name, "attention", dims, kv, **fp8), write, NOTHING)
    if _is(module, OPS + "base_attention.LinearAttention"):
        tp, state = module.impl.tp_size, FORMATS.get(module.A_log.dtype)
        if not state:
            return None
        vh, kh = module.num_v_heads // tp, module.num_k_heads // tp
        dk, dv, size = module.head_k_dim, module.head_v_dim, ELEMENT_BYTES[state]
        dims = (vh, kh, dk, dv)
        # Qwen4-Exp's state pool alone follows its config, fp32 by default.
        if _is(parent, QWEN + "Qwen4ExpLinearAttention"):
            dims += (int(_replayssm()),)
            if getattr(parent.config, "mamba_ssm_dtype", "") != "bfloat16":
                state = "fp32"
        image = vh * dk * dv * ELEMENT_BYTES[state]
        image += (parent.conv_kernel_size - 1) * (2 * kh * dk + vh * dv) * size
        images = Module(f"{name}.images", "image_copy", (image,))
        return Module(name, "linear_attention", dims, state), images, NOTHING
    if _is(module, *ACTS):
        down = [c for c in parent.children() if _is(c, ROW)]
        return len(down) == 1 and Module(name, "act", (_in_width(down[0]),)) or None
    if _is(module, *VISION, NOPE, V4_ROPE, PP_MISSING, *V41_SILENT, K3_FRONT, K3_SEAM):
        return NOTHING
    if _is(module, GLM_HC, INDEX_CACHE):
        # Priced in the layer's mixes, and where the indexer writes the cache.
        return NOTHING
    if type(module).__module__.startswith(SILENT):
        return NOTHING
    return DESCEND if next(module.children(), None) is not None else None


def _fused_write(impl) -> tuple[float, float]:
    """The `Module.write` of an attention's `impl` (`rope_cache`), its index key a token
    with it, or of a MiniMax-M3 draft's attention (`_norm_rope_write`)."""
    plain = any(n.endswith("." + type(impl).__name__) for n in DENSE_MHA)
    sparse = _is(impl, SPARSE_MHA)
    whole = sparse or _is(impl, M3_DRAFT)  # one kernel norms, rotates and writes
    if not (plain or whole) or impl.rotary_emb is None:
        return 0, 0
    fused = whole or impl.use_triton_attn or None not in (impl.q_norm, impl.k_norm)
    moved = 2 + ELEMENT_BYTES.get(SPARSE_CACHES.get(impl.kv_cache_dtype), 0)
    moved *= 2 * impl.num_kv_heads * impl.head_dim * fused
    if sparse and not impl.skip_index_topk:
        index = ELEMENT_BYTES.get(SPARSE_CACHES.get(impl.index_cache_dtype), 0)
        moved += impl.index_head_dim * (2 + index)
    return moved, moved


def _fused_norms(attn) -> list:
    """The norms `attn`, a layer's attention, runs in its rotary embedding's launch."""
    impl = getattr(getattr(attn, "attn", None), "impl", attn)
    if not any(_fused_write(impl)) or None in (impl.q_norm, impl.k_norm):
        return []
    norms = [impl.q_norm, impl.k_norm]
    if _is(impl, SPARSE_MHA) and not impl.skip_index_topk:
        norms += [impl.index_q_norm, impl.index_k_norm]
    return norms


def _eagle3(module, name, parent):
    """An Eagle3 drafter's norms that run as one launch or on its head's rows
    alone, as `_classify` reads a module, or None for any other: its layer's
    input norms, over the embedding and the carried hidden state
    (`fused_dual_rmsnorm_cat`); its aux chunks' norms (`fused_group_rmsnorm`);
    and its final norm where `compute_draft_ids` runs it, on the rows the LM
    head samples."""
    if _is(module, EAGLE3_LAYER):
        both = (module.input_layernorm, module.hidden_norm)
        return Module(f"{name}.dual_norm", "norm", (_widths(both),)), DESCEND
    if _is(parent, EAGLE3_LAYER):
        held = (parent.input_layernorm, parent.hidden_norm)
        return NOTHING if any(module is n for n in held) else None
    if not _is(parent, EAGLE3):
        return None
    if module is parent.fc_norm:
        return Module(name, "norm", (_widths(module),))
    if module is parent.norm and not parent.norm_output:
        return Module(name, "norm", (module.weight.shape[0],), head=True)
    return None


def _fuses_prologue(model) -> bool:
    """Whether `model` is a DeepSeek MTP predictor that embeds, norms and
    quantizes `eh_proj`'s input in one launch (its `forward`'s `can_fuse_prologue`)."""
    if not _is(model, MTP_PREDICTOR):
        return False
    proj = next(iter(model.layers.values())).eh_proj
    fp8 = FORMATS.get(proj.weight.dtype) == "fp8"
    per_token = fp8 and proj.quant_type.name == "per_Token"
    whole = _is(model.embed_tokens, OPS + "embed_head.ReplicatedEmbedding")
    return whole and per_token


def _mtp_prologue(module, name, parent):
    """A DeepSeek MTP predictor's `enorm` and `hnorm` as the launch they share
    (`fused_dual_rmsnorm_cat`), which embeds and writes fp8 too where
    `_fuses_prologue`; None for any other module."""
    if _is(module, MTP_PREDICTOR):
        layer = next(iter(module.layers.values()))
        width = _widths((layer.enorm, layer.hnorm))
        dims = (width, width) if _fuses_prologue(module) else (width,)
        return Module(f"{name}.prologue", "norm", dims), DESCEND
    if _is(parent, MTP_PREDICTOR + "Layer") and module in (parent.enorm, parent.hnorm):
        return NOTHING
    held = _fuses_prologue(parent) and module is parent.embed_tokens
    return NOTHING if held else None


def _widths(norms) -> int:
    """The widths of `norms` together."""
    return sum(n.weight.shape[0] for n in norms)


def _muse(module, name, parent):
    """A Muse Spark module's classification, as `_classify` returns one, or
    None for a module of any other model (the module docstring's list): its
    attention, its residual gate and its norms."""
    if _is(module, MUSE + "MuseSparkAttention"):
        # Its Q and K norms hold no weight, and its sigmoid gate is no module.
        q, kv = module.q_size, module.kv_size
        gate = Module(f"{name}.gate", "act", (q,))
        return Module(f"{name}.qk_norm", "norm", (q + kv,)), gate, DESCEND
    if _is(module, MUSE + "MuseResidualGate"):
        # Its scaled add is tensor operations in its forward, in no module.
        return Module(name, "residual_gate", (module.gate.shape[0],))
    if not _is(module, MUSE + "MuseRMSNorm"):
        return None
    width = module.weight.shape[0]
    if _is(parent, MUSE_MOE) and module is parent.post_expert_norm:
        # A TP-sharded expert's slot is a partial sum, all-reduced before it.
        tp = parent.experts.tp_size
        return Module(name, "norm", (parent.top_k * width,), ranks=tp)
    return Module(name, "norm", (width,))


def _muse_experts(moe: Module, block) -> Module:
    """Muse Spark's routed experts, `moe` as `_moe` reads its top-1
    `FusedMoE`, which `block` runs over each token's `top_k` copies: a
    top-`top_k` MoE over the tokens. Where the experts are TP-sharded, their
    all-reduce runs on the slots before the combine (`post_expert_norm`);
    where they are expert-parallel, on the combined rows after it, at
    `moe`'s group."""
    dims = moe.dims[:2] + (block.top_k,) + moe.dims[3:]
    ranks = 1 if block.experts.tp_size > 1 else moe.ranks
    return dataclasses.replace(moe, dims=dims, ranks=ranks)


def _qwen(module, name, parent, fmt):
    """A Qwen4-Exp module's classification, as `_classify` returns one, or
    None for a module of any other model (the module docstring's list), but
    for the embedding Qwen3-Next's root repeats."""
    if _is(module, QSA):
        return _qsa(module, name)
    if _is(module, QWEN_HC):
        found = _hyper_connection(module, name, parent)
        return (*found, NOTHING) if isinstance(found, list) else found
    if _is(module, QWEN_NORM):
        return Module(name, "norm", (module.weight.shape[0],))
    if _is(module, QWEN_GATED_NORM):
        heads = parent.num_v_heads // parent.tp_size
        return Module(name, "norm", (heads * module.weight.shape[0],))
    if _is(module, QWEN_NGRAM):
        table = module.ngram_embedding
        ranks, fmt = getattr(table, "tp_size", 1), FORMATS.get(table.weight.dtype)
        dims = (module.embedding_dim,)
        found = fmt and Module(name, "embedding", dims, fmt, ranks=ranks)
        return found or "a PLE n-gram table in a format no roofline class prices"
    if _is(parent, QWEN_PLE) and module is parent.conv1d:
        conv = fmt and Module(name, "conv", (module.weight.shape[0],), fmt)
        return conv or "a PLE convolution in a format no roofline class prices"
    if _is(module, QWEN_PLE):
        # Its gate over the key, query and value, its output's sum with the
        # convolution's, and in its decoder layer the pending combine folded
        # into the streams before it and its output added to them after.
        wide, w, c = module.hc_hidden_size, module.hidden_size, module.hc_count
        passes = {
            "combine": (wide + w + c, wide),
            "gate": (2 * wide + w, wide),
            "out": (2 * wide, wide),
            "add": (2 * wide, wide),
        }
        if parent.layer_idx == 0:  # no layer before it, no combine pending
            del passes["combine"]
        found = [Module(f"{name}.{k}", "hc_mix", d) for k, d in passes.items()]
        # An image's windows: the convolution's rows and the int64 token ids.
        image = module.conv_state_len * wide * ELEMENT_BYTES[ACT]
        image += (module.ple_embedding.ngram_size - 1) * 8
        found.append(Module(f"{name}.images", "image_copy", (image,)))
        return (*found, DESCEND)
    if _is(module, QWEN_MODEL):
        if module.sp_start_layer < module.end_layer and (why := _token_shards()):
            return why
        return DESCEND
    if _is(parent, *QWEN_ROOTS) and module is parent.embed_tokens:
        return NOTHING  # the model's own embedding, held twice
    if _is(module, QWEN_MOE) and not module.fuse_shared:
        # The shared expert's output, gated by its sigmoid logit, added to
        # the routed experts' (`sigmoid_mul`).
        hidden = module.experts.hidden_size
        return Module(f"{name}.shared_gate", "act", (hidden,)), DESCEND
    if _is(module, QWEN_MTP):
        # Its forward adds the embedding to each stream, in no module.
        if why := _token_shards():
            return why
        wide = module.hc_count * module.hidden_size
        summed = Module(f"{name}.add", "hc_mix", (wide + module.hidden_size, wide))
        return summed, DESCEND
    return None


def _token_shards() -> str | None:
    """Why a Qwen4-Exp model is refused above TP 1: a forward of at least
    `ATOM_QWEN4_EXP_SP_MIN_TOKENS` tokens, past the PLE layer in the target
    and more than 1024 there, runs its hyper-connections, the drafter's input
    norms and projections, and the indexer's scoring on each rank's share of
    the tokens (`_SequenceParallel`), which no roofline class prices. None at
    TP 1, or with it 0."""
    from atom.utils import envs

    least = envs.ATOM_QWEN4_EXP_SP_MIN_TOKENS
    if _tp_width() == 1 or least <= 0:
        return None
    return (
        f"each TP rank's share of a forward of {least} tokens or more "
        "(ATOM_QWEN4_EXP_SP_MIN_TOKENS), which no roofline class prices"
    )


def _qsa(module, name):
    """Qwen4-Exp's attention: its Q and K norms' one launch, QSA at the K/V
    and compressed-key formats it serves, and its sigmoid output gate; or why
    it is refused, under a cache format the roofline does not price."""
    kv, index = FORMATS.get(module.kv_format), FORMATS.get(module.index_format)
    if not (kv and index):
        return (
            f"QSA over a {module.kv_format} K/V and a {module.index_format} "
            "index-key cache, which no roofline class prices"
        )
    ix, heads, kv_heads = module.indexer, module.num_heads, module.num_kv_heads
    dim = module.head_dim
    dims = (heads, kv_heads, dim, ix.token_topk, ix.compress_ratio)
    dims += (ix.index_n_heads, ix.index_head_dim)
    return (
        Module(f"{name}.qk_norm", "norm", ((heads + kv_heads) * dim,)),
        Module(name, "qsa_attention", dims, kv, index=index),
        Module(f"{name}.gate", "act", (heads * dim,)),
        DESCEND,
    )


def _hyper_connection(hc, name, parent):
    """Qwen4-Exp's hyper-connection as the module its parent runs it in
    (module docstring): its kernels over the streams and its GEMMs, or why it
    is refused."""
    c, w = hc.hc_count, hc.hidden_size
    wide, rank = c * w, hc.input_mix_weight_down.weight.shape[0]
    held = getattr(hc.block_inject_weight, "weight", None)
    inject = 0 if held is None else held.shape[0]
    fmt = FORMATS.get(hc.input_mix_weight_up.weight.dtype)
    if not fmt:
        return "a hyper-connection gate in a format no roofline class prices"
    gate = Module(f"{name}.gate", "hc_mix", (rank, rank))  # its scaled SiLU
    up = Module(f"{name}.input_mix_weight_up", "gemm", (wide, rank), fmt)
    mean = Module(f"{name}.mix", "hc_mix", (2 * wide, w))  # the gated mean
    combine = Module(f"{name}.combine", "hc_mix", (wide + w + c, wide))
    drafted = _is(parent, QWEN_MTP)
    logits = _is(parent, QWEN_MODEL) and parent.return_hc_state
    if not (drafted or logits or _is(parent, QWEN_LAYER) and not parent.fused_hc):
        # `mix_fused`: the pending combine and the grouped norm in one kernel,
        # writing the streams and the normed copy, then one GEMM of the down
        # and inject projections. The first layer's attention mix has no
        # combine pending, nor has the PLE layer's, which applies it first:
        # its norm reads the streams and writes the normed copy alone.
        alone = _is(parent, QWEN_LAYER) and hc is parent.attn_hyper_connection
        alone = alone and (parent.layer_idx == 0 or parent.ple is not None)
        dims = (wide, wide) if alone else (wide + w + c, 2 * wide)
        norm = Module(f"{name}.hc_norm", "hc_mix", dims)
        down = Module(
            f"{name}.input_mix_weight_down", "gemm", (rank + inject, wide), fmt
        )
        return [norm, down, gate, up, mean]
    norm = Module(f"{name}.hc_norm", "norm", (wide,))
    down = Module(f"{name}.input_mix_weight_down", "gemm", (rank, wide), fmt)
    mix = [norm, down, gate, up, mean]
    if logits:
        return [combine] + [dataclasses.replace(m, logits=True) for m in mix]
    if drafted:
        return [dataclasses.replace(m, head=True) for m in mix]
    project = Module(f"{name}.block_inject_weight", "gemm", (inject, wide), fmt)
    return [*mix, project, combine]


def _in_width(linear) -> int:
    """`linear`'s input width: an fp4 weight packs two of it to a byte."""
    weight = linear.weight
    return weight.shape[1] * (2 if weight.dtype == torch.float4_e2m1fn_x2 else 1)


def _v41_write(name, stages: int = 0) -> Module:
    """The write of a V4.1 layer's window rows (`V41PoolGeometry`), its norms' or
    rotation's on a decode; or of `stages` DSpark stages', a launch each."""
    from atom.config import get_current_atom_config

    config = get_current_atom_config()
    hf, spec = config.hf_config, config.speculative_config
    bf16 = config.kv_cache_dtype == "bf16"
    row = hf.head_dim * 2 if bf16 else hf.head_dim + hf.head_dim // 32
    slots = hf.sliding_window + (spec and spec.num_speculative_tokens or 0)
    dims, write = (row * (stages or 1), slots), (0 if stages else row, 0)
    n = stages or 1
    return Module(f"{name}.window_write", "window_write", dims, write=write, kernels=n)


def _csa2(module, name):
    """V4.1's attention: its Q and KV norms' one launch; their rotation's, but where
    it is that one (`fused_attn` over an fp8 pool): Q's rope lanes in place, or all
    of an MXFP8 Q, and the KV row at the window's format; its output's rotation back,
    but where the attention's kernel then runs it; a draft's block
    attention, or the sparse attention of its layer's mode; and where it
    compresses, the index keys it writes. The caches are at the formats
    ATOM's config states: the KV pool bf16, fp8 or fp4, a draft's window
    bf16 or, beside an fp8 or fp4 pool, fp8 (`V41PoolGeometry.window_fp8`),
    the index plane fp8 or fp4; an fp8 or fp4 row's E8M0 scales are left
    out of this lower bound. The first layer of an index group builds the group's
    lists: one a layer in a bf16 pool, one in all beside an fp8 window. Over an fp8
    pool the attention's Q is MXFP8
    (`cache.query_fp8`), at fp4 too where ATOM runs A8W4, else bf16; a draft's Q
    and KV are at `draft_kv_dtype`. None under a KV cache of another
    format."""
    from atom.config import get_current_atom_config

    config = get_current_atom_config()
    pool = config.kv_cache_dtype
    if pool not in ("bf16", "fp8", "fp4"):
        return None
    hf, spec, ix = config.hf_config, module.spec, module.indexer
    q, kv = (n.weight.shape[0] for n in (module.q_norm, module.kv_norm))
    found = [Module(f"{name}.qk_norm", "norm", (q + kv, q))]
    dims = (module.heads, module.head_dim, hf.sliding_window)
    drafts = _is(module, DRAFT_ATTENTION)
    window = "bf16" if pool == "bf16" else "fp8"
    if drafts:
        act = kept = "fp8" if _draft_kv_fp8(config) else "bf16"
    else:  # at an fp4 pool ATOM asks its attention's backend, on this card
        query = NS(device=torch.device("cuda"), shape=torch.Size((1, *dims[:2])))
        a8w4 = module._use_a8w4_attention(query, NS(packed=pool == "fp4"))
        act, kept = "fp8" if pool == "fp8" or a8w4 else "bf16", window
    # Q's bytes a token, read and written; the KV row is the pass's elements.
    wide = module.heads * (3 * dims[1] if act == "fp8" else 4 * hf.qk_rope_head_dim)
    if drafts or pool != "fp8" or not module.fused_attn:
        row = (module.head_dim,) * (1 if kept == "bf16" else 2)
        # A bf16 Q's prefill attends a bf16 KV row beside the fp8 one it stores.
        both = wide + (2 * dims[1] if act == "bf16" and kept == "fp8" else 0)
        found.append(Module(f"{name}.rotary_emb", "rotary", row, write=(wide, both)))
        rope, fp8 = hf.qk_rope_head_dim, not module.wo_a.runs_bf16
        found.append(_unrotated(name, *dims[:2], rope, fp8))
    if drafts:
        return found + [Module(name, "block_attention", dims, window)]
    index = "fp4" if config.index_cache_dtype == "fp4" else "fp8"
    dims += (spec.ratio, hf.index_topk if spec.ratio else 0)
    # int32 entries, but int64 where a bf16 Q attends an fp4 pool.
    step = 8 if pool == "fp4" and act == "bf16" else 4
    if spec.layer_id == spec.index_group_start:
        size = step * (spec.index_group_size if window == "bf16" else 1)
        # The step's pointers are a launch of their own, before the first lists.
        n = 1 + (spec.layer_id == 0)
        lists = (*dims[3:], dims[2], size, step)
        found.append(Module(f"{name}.index_lists", "launch", lists, kernels=n))
    dims += (ix.heads, ix.head_dim) if ix else (0, 0)
    scored = ix and spec.candidate_source is not None
    dims += (ix.topk_blocks * ix.block_size if scored else 0, step)
    found.append(Module(name, "sparse_attention", dims, pool, act=act, index=index))
    found.append(_v41_write(name))
    if module.compressor is not None:
        keys = (ix.head_dim, module.head_dim, spec.ratio)
        found.append(Module(f"{name}.indexer", "index_keys", keys, index))
    return found


def _replayssm() -> bool:
    """Whether decode rows run ReplaySSM, as the GDN builder decides it: under
    speculative decoding unless `ATOM_ENABLE_REPLAYSSM` says otherwise."""
    from atom.config import get_current_atom_config
    from atom.utils import envs

    replayssm = envs.ATOM_ENABLE_REPLAYSSM
    if replayssm is None:
        spec = get_current_atom_config().speculative_config
        replayssm = bool(spec and spec.num_speculative_tokens)
    return replayssm


def _kda(module, name):
    """A KDA layer's work outside its linears and norm
    (`KimiKDAAttention._forward_impl`): one causal convolution over its q, k
    and v channels, and the recurrence, at the rank's heads and head dim, its
    state at the pool's format (`GDNStateMixin._state_dtypes`: a KDA model's
    is `ATOM_GDN_SSM_DTYPE`, fp32 by default, a 2-byte one at bf16's bytes);
    then 1 where its decode rows run ReplaySSM (`_replayssm`).
    A prefill also gathers what the recurrence runs again (`_prefill_kda`), and
    writes each checkpoint image, its state and the convolution's window
    (`write_state_checkpoints`)."""
    from atom.utils import envs

    state = "fp32" if envs.ATOM_GDN_SSM_DTYPE == "fp32" else "bf16"
    heads, dim = module.num_local_heads, module.head_dim
    qkv = 3 * module.local_proj_size
    image = heads * dim * dim * ELEMENT_BYTES[state]
    image += (module.conv_kernel_size - 1) * qkv * ELEMENT_BYTES[ACT]
    return (
        Module(f"{name}.conv", "conv", (qkv,)),
        Module(name, "kda", (heads, dim, int(_replayssm())), state),
        # q, k, v, the gate, beta and the states it starts from, a launch each.
        Module(f"{name}.gather", "kda_gather", (heads, dim), state, kernels=6),
        Module(f"{name}.images", "image_copy", (image,)),
    )


def _dspark(module, name):
    """DSpark's work outside its blocks: the pass over the target's rows that
    writes each stage's KV, one fp8 product of the stages' KV projections, one
    launch of their norms and rotation (`fused_draft_kv_tail`), which writes fp8
    windows too, and a bf16 window's write a stage; the launch that builds the block's
    first state, every stream of a row and its fp32 pre-mix, from its request's anchor
    (the noise row they share left out, a lower bound); those before it, which list what
    a block attends and decode the windows it cannot read (`_draft_reads`); the reduction
    of the streams the block's last stage hands on; its LM head, the target's, on this rank's
    vocabulary shard; and the Markov sampler over it."""
    from atom.config import get_current_atom_config

    stages = [block.attn for block in module.mtp]
    tp, hidden = stages[0].wo_b.tp_size, module.config.hidden_size
    vocab = -(-module.vocab_size // tp)
    kv = (sum(a.head_dim for a in stages), hidden)
    bf16 = get_current_atom_config().kv_cache_dtype == "bf16"
    writes = (_v41_write(name, len(stages)),) if bf16 else ()
    tail = Module(f"{name}.context_tail", "rotary", kv[:1] if bf16 else kv[:1] * 2)
    hc_mult, width = module.config.hc_mult, module.block_size
    markov = (vocab, module.mtp[-1].markov_head.rank, width)
    state = (hidden, width * hc_mult * (hidden + 2), 1)
    streams = ((hc_mult + 1) * hidden, hidden)
    return (
        Module(f"{name}.context_kv", "gemm", kv, "fp8", act="fp8", draft=CONTEXT),
        *(dataclasses.replace(m, draft=CONTEXT) for m in (tail, *writes)),
        *_draft_reads(name, stages, width),
        Module(f"{name}.state", "hc_mix", state),
        Module(f"{name}.streams", "hc_mix", streams),
        Module(f"{name}.head", "gemm", (vocab, hidden)),
        Module(f"{name}.markov", "markov", markov, ranks=tp),
    )


def _draft_reads(name, stages: list, width: int) -> tuple:
    """What V4.1's DSpark launches before its block of `width` rows: the decode of the
    whole ring its `stages` attend, where a bf16 draft reads fp8 windows (any other's
    attention can read them in place, by the rows its lists name: ATOM's copy of them is
    not charged); the block's positions, and the index list where its attention reads
    one, but where the first state's launch writes both; and the two-source lists of a
    draft that reads the window and the block apart, their context rows left out, a
    lower bound. No kernel reads the ring slots' positions, nor any other draft's index
    list: neither is charged a byte."""
    from atom.config import get_current_atom_config
    from atom.model_ops.deepseek_v41.dspark import two_source_draft

    fp8 = _draft_kv_fp8(get_current_atom_config())
    kept, ring = _v41_write(name, len(stages)).dims  # bytes a slot
    read = kept if fp8 else 2 * sum(a.head_dim for a in stages)
    apart = fp8 or two_source_draft()
    found = []
    if read != kept:
        found += [("windows", (ring * kept // 2, ring * read // 2, 1))]
    # int32 is two elements of bf16, and the request's int64 anchor four.
    if stages[0].wo_b.tp_size > 1:
        found += [("lists", (4, 2 * width * (2 + (0 if apart else ring + width)), 1))]
    if apart:
        found += [("src_lists", (4, 2 * width * (width + 2), 1))]
    return tuple(Module(f"{name}.{at}", "hc_mix", dims) for at, dims in found)


def _mla(impl, name, kv, dsa=False):
    """MLA attention's `Module` from its `MLAAttention` impl, or None where it
    runs sparse with FlyDSL's fp8 prefill attention asked for
    (`ATOM_USE_FLYDSL_FP8_PREFILL_ATTN`); sparse outside a DSA attention
    priced here (`dsa`: DeepSeek-V3.2's and GLM-5.3's, GLM-5-Next's,
    Kimi-K3.1's) or in a form `_sparse` does not price; or its KV sharded
    over a decode context-parallel group in a form other than Kimi-K3's: the
    decode's query replicated (`_qrep_width`), the output projected before
    the merge (`pbm_enabled`) and the partials merged by one all-to-all
    (`dcp_comm_backend` ``a2a``). Under that group its `ranks` are the group
    and its dims go on with the heads its decode kernel runs
    (`dcp_kernel_num_heads`) and, sparse, those a "q" prefill gathers
    (`dcp_sparse_prefill_num_heads`) and the rows past which its merge goes
    head-major (`_head_major_past`). Dense, where it runs its prefill
    attention in fp8 (`_fp8_prefill`), its `act` is fp8, and `kv_out` the
    format the chunked context path's gather writes (`_kv_out`)."""
    sparse = _sparse(impl) if dsa or not impl.is_sparse_mla else None
    if sparse is None or (sparse and impl.use_flydsl_fp8_prefill_attn):
        return None
    dcp = _dcp(impl)
    if dcp > 1 and not (
        _qrep_width(impl) and impl.pbm_enabled and impl.dcp_comm_backend == "a2a"
    ):
        return None
    dims = (impl.num_heads, impl.padded_num_heads, impl.kv_lora_rank)
    dims += (impl.qk_rope_head_dim, impl.qk_nope_head_dim, impl.v_head_dim)
    if dcp > 1:
        dims += (impl.dcp_kernel_num_heads,)
        if sparse:
            dims += (impl.dcp_sparse_prefill_num_heads, _head_major_past(impl))
    fp8 = {}
    if _fp8_prefill(impl):
        fp8 = {"act": "fp8", "kv_out": _kv_out(impl)}
    return Module(name, "mla_attention", dims, kv, dcp, sparse=sparse, **fp8)


def _fp8_products(impl, name: str) -> dict:
    """The formats a dense impl's prefills and decodes multiply in over an fp8 cache:
    unified attention casts it to Q's bf16, but for the calls it hands FlyDSL's decode
    on a gfx1250 (`_flydsl_takes_decode`), which casts Q to fp8."""
    from atom.config import get_current_atom_config

    config = get_current_atom_config()

    def fp8(n):
        if impl._dispatch_decode(n) != impl.paged_attention_unified:
            return True
        kv = (1, impl.num_kv_heads, impl.head_dim // 16, config.kv_cache_block_size, 16)
        kv = torch.empty(kv, dtype=torch.float8_e4m3fn, device="meta")
        q = (n, impl.num_heads, impl.head_dim)
        q = torch.empty(q, dtype=torch.bfloat16, device="meta")
        # FlyDSL declines a query its block table cannot hold: a block a token is enough.
        ids = torch.empty(1, n, dtype=torch.int32, device="meta")
        step = NS(context_lens=ids[0, :1], block_tables=ids, max_seqlen_q=n)
        return impl._flydsl_takes_decode(q, kv, kv, step)

    spec = config.speculative_config
    lengths = [1 + (spec.num_speculative_tokens if spec else 0)]
    lengths += [1] if "drafter" in name else []
    decodes = [fp8(n) for n in lengths]
    q = torch.empty(0, impl.head_dim, device="meta")
    step = NS(context=NS(is_prefill=True), attn_metadata=None)
    prefill = impl.dispatch_backend(step, q, q, q) == impl.prefill_attention
    prefill &= impl._can_use_fp8_prefill_attention(q, q, q, step)
    return {
        "act": "fp8",
        "backends": tuple((ACT, "fp8")[f] for f in (prefill, *decodes)),
    }


def _fp8_prefill(impl) -> bool:
    """Whether an MLA impl runs its prefill attention in FlyDSL's fp8 kernel,
    as `MLAAttention._check_flydsl_fp8_mha` decides it at its first prefill,
    on the query `_prefill_q` projects at the rank's heads in the model's
    dtype: asked for (`ATOM_USE_FLYDSL_FP8_PREFILL_ATTN`), the kernel
    importable, a bf16 query, no NoPE zero pad, and heads and widths the
    kernel serves on the device (`flydsl_flash_attn_fp8_supported`)."""
    asked = impl.use_flydsl_fp8_prefill_attn and impl.dtype == torch.bfloat16
    if not asked or impl.rope_is_zero_pad:
        return False
    from atom.model_ops import attention_mla as mla

    return mla._FLYDSL_FP8_MHA_AVAILABLE and mla.flydsl_flash_attn_fp8_supported(
        torch.device("cuda"),
        impl.num_heads,
        impl.num_heads,
        impl.qk_head_dim,
        impl.v_head_dim,
    )


def _kv_out(impl) -> str:
    """The format an MLA impl's chunked prefill context path writes the K and
    V it gathers out of the cache in, as `MLAAttention._kv_b_proj_gather`
    writes them: fp8 where its prefill attention runs in fp8 (`_fp8_prefill`)
    and FlyDSL's gather, asked for (`ATOM_USE_FLYDSL_GATHER_KV_B_PROJ`) and
    importable, serves the layer's cache rows, weight and fp8 outputs; else
    bf16, the Triton gather's, which the shuffled cache takes outside a decode
    context-parallel group. aiter's two probes are asked of meta stand-ins,
    one cache entry a page as both the paged cache and a DCP group's gathered
    block are laid out, that read as on the GPU (`_MetaOnDevice`); FlyDSL's
    arch query (`get_rocm_arch`, which reads `FLYDSL_GPU_ARCH` before it asks
    rocminfo) answers the arch `torch.cuda` states, the device's the walk
    prices."""
    if not _fp8_prefill(impl):
        return "bf16"
    from atom.model_ops import attention_mla as mla

    asked = impl.use_flydsl_gather_kv_b_proj and mla._FLYDSL_GATHER_AVAILABLE
    if not asked or (impl.kv_shuffled and _dcp(impl) == 1):
        return "bf16"
    from atom.config import get_current_atom_config, kv_cache_torch_dtype
    from atom.process_env import scoped_env
    from compass.engines.atom.runner.overrides import _MetaOnDevice

    proj = impl.kv_b_proj
    weight = mla._maybe_view_mxfp4_weight_for_gather(proj, proj.weight)
    scale = getattr(proj, "weight_scale", None)
    cache = kv_cache_torch_dtype(get_current_atom_config().kv_cache_dtype)

    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    rows = meta(1, 1, impl.kv_lora_rank + impl.qk_rope_head_dim, dtype=cache)
    k, v = (meta(1, impl.num_heads, w) for w in (impl.qk_head_dim, impl.v_head_dim))
    k8, v8 = (t.to(torch.float8_e4m3fn) for t in (k, v))
    descale = meta(1, dtype=torch.float32)
    arch = torch.cuda.get_device_properties(None).gcnArchName.split(":")[0]
    with scoped_env(FLYDSL_GPU_ARCH=arch), _MetaOnDevice():
        served = mla.gather_kv_b_proj_flydsl_supported(
            rows, weight, scale, k, v
        ) and mla.gather_kv_b_proj_flydsl_fp8_supported(
            rows, weight, scale, k8, v8, k_out_scale=descale, v_out_scale=descale
        )
    return "fp8" if served else "bf16"


def _head_major_past(impl) -> int:
    """The rows past which a "q" sparse prefill's DCP merge sends its
    projection head-major, unpacked, on the route the impl binds
    (`_configure_dcp_prefill_routes`): the bf16 absorb's
    (`_dcp_project_merge_out_prefill`, `ATOM_MLA_ABSORB_BF16`) packs only a
    short tail; 0 where the merge always packs (`_dcp_project_merge_out`,
    the default fp8 absorb's)."""
    if impl._dcp_prefill_merge_out.__name__ != "_dcp_project_merge_out_prefill":
        return 0
    from atom.model_ops.attention_mla import _DCP_BF16_PACKED_TAIL_MAX_ROWS

    return _DCP_BF16_PACKED_TAIL_MAX_ROWS


def _sparse(impl):
    """`Module.sparse` for an `MLAAttention` impl: () for dense; the top k each
    query attends, then under a decode context-parallel group the "kv"
    prefill transport's bound (`_kv_bound`); None for a sparse form not priced
    here: under prefill context parallelism, over the Triton decode
    (`ATOM_USE_TRITON_MLA`) or the shuffled cache (`ATOM_MLA_KV_SHUFFLED`),
    each of which reads its own layout, or under DCP with the prefill's query
    replicated (`ATOM_DCP_PREFILL_QREP`)."""
    if not impl.is_sparse_mla:
        return ()
    from atom.distributed.pcp_utils import pcp_is_enabled

    dcp = _dcp(impl)
    if pcp_is_enabled() or impl.use_triton_mla or impl.kv_shuffled:
        return None
    if dcp > 1 and impl.dcp_prefill_qrep:
        return None
    return (impl.topk_tokens,) + (_kv_bound(impl) if dcp > 1 else ())


def _kv_bound(impl) -> tuple[int, int, int]:
    """The bound under which a sparse prefill over a decode context-parallel
    group takes the "kv" transport, as `AiterMLAMetadataBuilder` resolves
    `ATOM_DCP_SPARSE_PREFILL` and plans each step: its context at most a base
    plus so much a new token (`dcp_sparse_prefill_kv_context_bound`, at the
    rank's heads), and at most the cap
    (`ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS`). Forced "kv" holds to the cap
    alone; "q", or a layout "kv" cannot run (`dcp_sparse_prefill_kv_blocker`:
    the cache's format and the MLA page), never."""
    from atom.model_ops.dcp_ops import (
        DCP_SPARSE_PREFILL_KV_CONTEXT_BASE,
        dcp_sparse_prefill_kv_blocker,
        dcp_sparse_prefill_kv_context_per_new_token,
        dcp_sparse_prefill_kv_max_tokens_env,
        dcp_sparse_prefill_mode_env,
    )
    from atom.utils import envs

    mode = dcp_sparse_prefill_mode_env()
    page = max(envs.ATOM_MLA_PAGE_SIZE, 1)
    if mode == "q" or dcp_sparse_prefill_kv_blocker(impl.kv_cache_dtype, page):
        return (-1, 0, 0)
    cap = dcp_sparse_prefill_kv_max_tokens_env()
    if mode == "kv":
        return (cap, 0, cap)
    per_token = dcp_sparse_prefill_kv_context_per_new_token(impl.num_heads)
    return (DCP_SPARSE_PREFILL_KV_CONTEXT_BASE, per_token, cap)


def _dsa_index(indexer, name, attention):
    """A DSA indexer's `Module`s (`sparse_attn_indexer`): its scoring, at its
    heads, head dim and top k, its index cache's format and the decode
    context-parallel group of its `attention`'s MLA (`_dsa_mla`), and its top
    k; None under prefill context parallelism, whose indexer gathers its keys
    in a form not priced here."""
    from atom.distributed.pcp_utils import pcp_is_enabled

    if pcp_is_enabled():
        return None
    dims = (indexer.n_head, indexer.head_dim, indexer.topk_tokens)
    fmt, dcp = "fp4" if indexer._indexer_fp4 else "fp8", _dcp(_dsa_mla(attention).impl)
    top = (indexer.topk_tokens, dcp)
    scores = Module(name, "dsa_index", dims, fmt, dcp)
    return scores, Module(f"{name}.topk", "dsa_topk", top)


def _dsa_mla(attention):
    """The MLA `Attention` a DSA attention runs its sparse MLA in:
    DeepSeek-V3.2's and GLM-5's `mla_attn`, Kimi-K3.1's `attn`."""
    return attention.attn if _is(attention, K3_MLA) else attention.mla_attn


def _dcp(impl) -> int:
    """The decode context-parallel width an attention impl's KV is sharded
    over."""
    return max(getattr(impl, "dcp_world_size", 1), 1)


def _mla_paths(impl) -> dict:
    """The fields an MLA module's launches are counted from; `mailbox` by the
    config, not the impl: a meta build maps no peer memory. 0 with graphs off."""
    from atom.config import get_current_atom_config
    from atom.model_ops.dcp_ops import _MAILBOX_MAX_ELEMS

    config, row = get_current_atom_config(), impl.num_heads * impl.v_head_dim
    peers = config.dcp_config.comm_backend == "mailbox" and not config.enforce_eager
    return {
        "chunk": config.attn_prefill_chunk_size,
        "block": config.kv_cache_block_size,
        "zero_rope": impl.rope_is_zero_pad,
        "mailbox": peers * _MAILBOX_MAX_ELEMS // (_dcp(impl) * row),
        "splits_rows": _splits_rows(impl),
    }


def _splits_rows(impl) -> bool:
    """Whether an MLA impl's "q" sparse prefill splits rows, which a reduce
    then joins, as `MLAAttention._forward_prefill_mla` runs it."""
    if _dcp(impl) == 1 or not impl.is_sparse_mla or impl.dcp_sparse_prefill_nonps:
        return False
    if not impl.dcp_sparse_prefill_persistent:
        return True
    from atom.model_ops import attention_mla as mla

    dtype = mla.mla_cache_dtype(impl.kv_cache_dtype)
    whole = mla.sparse_prefill_rows_whole(dtype, dtype)
    return not (whole or impl.dcp_sparse_prefill_plan_native)


def _qrep_width(impl) -> int:
    """The decode context-parallel width at which an MLA impl's decode
    projects its query at the group's heads, skipping the query all-gather,
    as `MLAAttention.forward_impl` decides it (`qrep_for_step`: query
    replication on, outside the segmented cache layout); 0 for none."""
    from atom.config import qrep_for_step

    dcp = _dcp(impl)
    qrep = getattr(impl, "qrep_enabled", False)
    seg = getattr(impl, "use_seg_mla", False)
    return dcp if dcp > 1 and qrep_for_step(qrep, seg, False, False) else 0


def _qrep_of(linear, parent) -> int:
    """The decode context-parallel width at which `linear`, the query
    projection of an MLA `Attention` beside it, runs a decode row's query at
    the group's heads (`_qrep_width`), or 0."""
    for sibling in parent.children() if parent is not None else ():
        impl = getattr(sibling, "impl", None)
        if getattr(impl, "q_proj", None) is linear:
            return _qrep_width(impl)
    return 0


def _m3_sparse(attention, name):
    """MiniMax-M3's sparse attention from its `Attention`, or None where its
    KV or index cache is of no format priced here (`SPARSE_CACHES`). A layer
    that reuses an earlier layer's selection (`skip_index_topk`) runs no
    indexer. Its index heads are those a prefill row scores, one a KV head of
    the rank's; under indexer context parallelism the group's width follows,
    every rank projecting every index head. Over an MXFP4 KV cache its Q is
    e4m3 (`rope_cache`); over an fp8 one its kernels cast Q (`sparse_pa_per_row`)."""
    from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE

    impl = attention.impl
    kv, index = (
        SPARSE_CACHES.get(c) for c in (impl.kv_cache_dtype, impl.index_cache_dtype)
    )
    if not (kv and index):
        return None
    cp = impl.indexer_cp_world
    heads = 0 if impl.skip_index_topk else impl.num_idx_heads // cp
    dims = (attention.num_heads, attention.num_kv_heads, attention.head_dim)
    dims += (impl.topk, SPARSE_BLOCK_SIZE, heads, impl.index_head_dim)
    dims += (cp,) if cp > 1 else ()
    act = "fp8" if impl.kv_cache_dtype in ("fp8", "fp4") else "bf16"
    return Module(name, "block_sparse_attention", dims, kv, act=act, index=index)


def _kpool_index(module, name):
    """GLM-5-Next's k-pool indexer outside its linears and key norm
    (`Glm5NextIndexer.forward_impl`): its query's Hadamard rotation and fp8
    quantization (`fwht128_quant_fp8`), a pass over its heads written in fp8;
    and `sparse_attn_indexer_kpool`, at its heads, head dim, pool width and
    the top k (`index_topk`) its attention runs sparse past, its query,
    pooled keys and scores in fp8. None on its unpooled path (`use_kpool`
    off), DeepSeek-V3.2's indexer."""
    if not module.use_kpool():
        return None
    width = module.n_head * module.head_dim
    dims = (module.n_head, module.head_dim, module.index_kpool, module.topk_tokens)
    return (
        Module(f"{name}.fwht", "rotary", (width, width)),
        Module(name, "kpool_index", dims, "fp8"),
    )


def _mla_up_of(linear, parent):
    """The MLA `Attention` beside `linear` that up-projects its latent KV
    through it, or None."""
    for sibling in parent.children() if parent is not None else ():
        if getattr(getattr(sibling, "mla_modules", None), "kv_b_proj", None) is linear:
            return sibling
    return None


#: aiter's MegaMoE method (`--moe-backend mega`), and the copies of the routed
#: experts it runs on, which replace the checkpoint's `w13` and `w2` on load.
MEGA = OPS + "moe.MegaMxfp4MoEMethod"
MEGA_HELD = ("_mega_w1", "_mega_w1_scale", "_mega_w2", "_mega_w2_scale")
#: The activations a MegaMoE instance's products read, by its `mega_quant()`.
MEGA_ACTS = {"a4w4": "fp4", "a8w4": "fp8"}
#: Why an expert-parallel MoE under EPLB is refused: ATOM routes its every step
#: through EPLB (`model_ops/eplb.py`), which the roofline does not price.
EPLB = (
    "EPLB (--eplb-enable): its logical-to-physical expert remap and load "
    "record each step, and the experts it migrates between ranks every "
    "rebalance_interval forwards, which no roofline class prices"
)


def _eplb_on():
    """The run's `--eplb-enable`, read off as when ATOM built the MoE; a walk
    with no ATOM config set, a module built and walked outside a run, reads
    it as off rather than asserting on every expert-parallel MoE."""
    from atom.config import get_current_atom_config

    try:
        config = get_current_atom_config()
    except AssertionError:
        return False
    return bool(getattr(config, "eplb_enable", False))


def _mega(module, name, parent):
    """aiter's MegaMoE, the routed experts and their expert-parallel exchange
    in one kernel, or None if unclassified.

    `_moe`'s dims under expert parallelism over a data-parallel group, with no
    MoRI split send, a local expert's bytes those of MegaMoE's copies.
    The kernel quantizes each bf16 row to its `mega_quant` activation format
    inside the dispatch, sends it at that format, and its combine sends bf16
    back (`wire`); the exchange runs inside the kernel (`fused`). Fused shared
    experts, no expert parallelism, a data-parallel group of one, missing
    copies, and a weight or activation format not priced here are
    unclassified.
    """
    method, config = module.quant_method, module.moe_parallel_config
    attention_tp = getattr(parent, "tp_size", None) or _tp_width()
    held = [getattr(module, p, None) for p in MEGA_HELD]
    if any(t is None for t in held) or not (config.use_ep and attention_tp):
        return None
    if getattr(module, "num_fused_shared_experts", 0):
        return None
    fmt = FORMATS.get(held[0].dtype)
    act = MEGA_ACTS.get(method.mega_quant())
    ranks, local = config.ep_size, module.local_num_experts
    dp = ranks // attention_tp
    if not (fmt and act and dp > 1 and local):
        return None
    dims = (module.global_num_experts, local, module.top_k)
    dims += (method.intermediate_size, module.hidden_size, ranks, dp, 0)
    dims += (sum(t.nbytes for t in held) // local,)
    return Module(name, "moe", dims, fmt, ranks, True, act=act, wire=(act, "bf16"))


def _moe(module, name, parent):
    """The routed experts and their exchange, or None if unclassified.

    `dims` are (experts, local experts, top k, intermediate per rank, hidden,
    group ranks, data-parallel ranks, MoRI's split send and receive, the bytes
    of one local expert's weights, scales and biases), then, where the kernel
    runs shared experts beside the routed ones, how many; the local experts
    count the routed ones only. The data-parallel
    width is the MoE group's over the attention's TP width: the parent MoE
    block's, or the TP group's where the block holds none (MiniMax-M3's,
    Mixtral's), and over the prefill context-parallel width where
    `ATOM_PCP_MOE_MERGE` folds that group into the MoE group's (`merged`).
    Under expert parallelism over a data-parallel group, `wire` is what
    MoRI's dispatch sends, as ATOM resolves it, and what its combine sends
    back; without it, what the group's gather sends, and bf16, which its
    reduce-scatter sends back. A merged MoE's own all-reduce runs over the TP
    group alone.

    The products read activations at the format of the kernel the method runs.
    Its Triton experts under expert parallelism, and its fused SiLU ones
    without, run fp8 or, under `ATOM_USE_TRITON_MOE_A4W4`, fp4 ones; its other
    Triton experts run `act_quant`'s. aiter's run fp8 ones when the method
    asks for them or is an FP8 method, and otherwise `act_quant`'s, or the
    weights' format when it has a quant type: the kernel quantizes them to it.
    The unquantized method's experts read its weights' format. The packed 2-bit
    method's kernels unpack their weights to fp8 and read fp8 activations.
    A method that picks its experts by phase (`ATOM_USE_TRITON_MOE_DECODE`) is
    unclassified. Under expert parallelism with no all-to-all, on one
    data-parallel rank, aiter's top-k table deals each row's fused shared
    experts to rank `row mod ranks`; fused shared experts under expert
    parallelism in any other layout are unclassified. So is a merged MoE on
    MegaMoE, or whose method sends its routed rows in a wire of its own
    (`routed_rows_wire`), and Ulysses SP's fold of its group, whose every
    pass splits. MegaMoE's other layers are `_mega`'s. Under expert
    parallelism with EPLB on it is refused (`EPLB`).
    """
    from aiter.jit.utils.chip_info import get_gfx

    from atom.distributed.pcp_utils import get_pcp_world_size, pcp_is_enabled
    from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
    from atom.utils import envs

    method, w13 = module.quant_method, module.w13_weight
    config = module.moe_parallel_config
    merge = get_pcp_world_size() if getattr(config, "pcp_merge", False) else 1
    sends = getattr(method, "routed_rows_wire", None)
    if merge > 1 and (_is(method, MEGA) or sends or not pcp_is_enabled()):
        return None
    if config.use_ep and _eplb_on():
        return EPLB
    if _is(method, MEGA):
        return _mega(module, name, parent)
    act = getattr(getattr(method, "act_quant", None), "value", None)
    fmt = FORMATS.get(w13.dtype)
    attention_tp = getattr(parent, "tp_size", None) or _tp_width()
    inter = w13.shape[1] // 2
    tp, ep = (getattr(method, f, False) for f in ("use_triton", "use_triton_ep"))
    if getattr(method, "use_triton_decode", False):
        return None
    if tp or ep:
        # Its Triton prep re-lays the weights as bytes, in a layout of its own.
        fmt, inter = FORMATS.get(method.quant_dtype), method.intermediate_size
    elif _is(method, OPS + "moe.Iq2rMoEMethod"):
        if get_gfx() != "gfx950":
            return None  # aiter's kernels run on no other
        # Its weights are flat bytes: neither format nor width is in their shape.
        fmt = act = "fp8"
        inter = method.intermediate_size
    if ep:
        act = "fp4" if envs.ATOM_USE_TRITON_MOE_A4W4 else "fp8"
    elif tp:
        a4w4 = envs.ATOM_USE_TRITON_MOE_A4W4 or act == "fp4"
        act = ("fp4" if a4w4 else "fp8") if module.use_fused_silu_gugu else act
    elif getattr(method, "fp8_activations", False) or _is(method, *FP8_MOE):
        act = "fp8"
    elif getattr(getattr(method, "quant_type", None), "value", 0):
        act = act and fmt
    elif _is(method, OPS + "moe.UnquantizedFusedMoEMethod"):
        act = fmt
    held = sum(t.nbytes for p in HELD if (t := getattr(module, p, None)) is not None)
    if not (act and fmt and attention_tp):
        return None
    shared = getattr(module, "num_fused_shared_experts", 0)
    ranks = config.ep_size if config.use_ep else config.tp_size
    dp = ranks // attention_tp // merge
    legacy = SharedExpertMode.LEGACY_AITER
    if shared and config.use_ep and (dp > 1 or module.expert_layout.mode != legacy):
        return None
    split = int(config.use_ep and config.low_latency)
    dims = (module.global_num_experts, w13.shape[0] - shared, module.top_k)
    dims += (inter, module.hidden_size, ranks, dp, split)
    dims += (held // w13.shape[0],) + ((shared,) if shared else ())
    fused = module._comm_fused_moe is not None
    # The fewest kernels a layer launches. aiter's FLAT ones, for fp8 in blocks of 128 and
    # for fp4 off fp8 rows, route, quantize and multiply in one. On one row, fp4 on
    # fp8 rows and a gfx942's others run gate-up and down alone. The rest sort first.
    quant = getattr(getattr(method, "quant_type", None), "name", "")
    if tp or ep:
        launches = 3
    elif quant == "per_1x128" or fmt == "fp4" and act != "fp8":
        launches = 1
    else:
        launches = 2 if fmt == "fp4" or get_gfx() == "gfx942" else 3
    if not (config.use_ep and dims[6] > 1):
        # A block that does not reduce its output leaves it to the next
        # norm's fused all-reduce; MiniMax-M3's always does. One without
        # `reduce_results` reads its file's switch in its forward.
        leaves = _is(parent, M3 + "MiniMaxM3MoE") or getattr(
            inspect.getmodule(type(parent)), "ENABLE_ALLREDUCE_RMSNORM_FUSION", False
        )
        reduces = dims[6] > 1 or getattr(parent, "reduce_results", not leaves)
        group = ranks // merge if reduces else 1
        wire = (ACT, ACT)
        if dims[6] > 1:
            # A DP gather sends its rows in the method's routed-rows wire, or
            # as the model made them (`pack_routed_rows`).
            gathered = sends.dtype if sends else module.moe_config.in_dtype
            wire = (FORMATS.get(gathered), ACT)
            if not wire[0]:
                return None
        return Module(
            name,
            "moe",
            dims,
            fmt,
            group,
            fused,
            act=act,
            wire=wire,
            merged=merge > 1,
            kernels=launches,
        )
    from atom.model_ops.fused_moe.routed_rows import resolve_routed_rows_wire

    mori = config.requested_all2all_backend in ("auto", "mori") and not (
        envs.ATOM_DISABLE_MORI_EP or envs.ATOM_MORI_V2
    )
    # The method's routed-rows wire, as `_maybe_make_prepare_finalize` takes it.
    sent = sends or resolve_routed_rows_wire(
        module.moe_config.in_dtype, module.hidden_size
    )
    wire = (FORMATS.get(sent.dtype), MORI_COMBINE.get(envs.ATOM_MORI_COMBINE_QUANT))
    if not (mori and all(wire)):
        return None
    return Module(
        name, "moe", dims, fmt, ranks, fused, act=act, wire=wire, kernels=launches
    )
