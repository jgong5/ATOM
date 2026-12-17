# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The step roofline, and the step-level fallback to it.

`StepRooflineBackend` prices a step from `Module`s, plain descriptors of one
rank's modules that `atom.compass.run.modules.walk` reads off the meta build.
Each module's work comes from its per-rank shapes and the batch (`work`), and
the module costs one roofline, `max(t0, F / peak, M / BW(M))`, plus the
collective it joins; a module whose collective runs inside its own kernel
(`fused`) takes the collective inside that max instead. The step is the sum
over modules, device busy time only: host time is the runner's host
recurrence, which composes it with this price. Nothing is fitted.

Rows. A module that runs per token runs at the rows the step's replayed graph
pads to, `capture_rung` rows of the decode rows' query length, or at the real
rows when built with `padded=False` (the run file's ``padding: none``).
Attention and a recurrence run over the real rows, a pad row holding no
context and no state. The LM head
runs on each prefill row's last token (`ParallelLMHead.forward` cuts to
them) and on every row of a decode, a graph's pad rows too, which the runner
hands it (`running_tokens`); on none of a step that produces no output. A
target LM head at TP 1 that its data-parallel group shards (`lm_head`'s group
width) does so on a decode every rank of the group runs, none prefilling
(`ParallelLMHead._can_use_dp_sharded_head`): it gathers every rank's rows,
this rank's times the group's width, multiplies them by its vocabulary shard
and exchanges the logits, all-to-all or all-gathered (`_dp_sharded_logits`);
on a step some rank prefills it runs the whole vocabulary on its own rows. The
modules the model's `compute_logits` runs before it (`Module.logits`: V4's
`hc_head`, which reduces the residual copies, and V4's and V4.1's final
norm) run on every row of a step whose LM head samples, on none of another.
Routed experts run on the real rows among those the data-parallel group's
gather carries (`moe_rows`, `moe_tokens`), on one rank on the step's own
tokens, and under expert parallelism on the busiest rank's expected share of
them (`routing_rows`):
a pad row, a gather's or a graph's, routes to no expert, and one rank's
takes no shared expert either. MoRI's exchange sends a rank's own real
tokens: a graph's pad row, routed to no expert, goes to no rank.

Prefill context parallelism. On a prefill step, which ATOM splits round robin
over a prefill context-parallel group (DeepSeek-V4's), a module with that
group's width (`pcp`) runs on this rank's share of the rows: the step's
tokens padded to a multiple of the width, then divided
(`pcp_round_robin_split`), its TP collectives with them. Its sparse attention
runs the mean rank's share, its queries one in the width of the step's, each
over its request's whole context (`_sparse_attention`). A `pcp_gather` sends
this rank's rows to the group's, padded alike, and writes them in order
(`pcp_allgather_rerange`). The rest run on every row, as every module does on
a step ATOM does not split, a decode. The broadcast of the sampled ids over
the group, outside the forward, is left out. Routed experts the group shards
as well (`merged`, under `ATOM_PCP_MOE_MERGE`) run on the group's rows on a
split prefill: each rank routes its share, gathers the group's routed rows
and reduce-scatters the output back. On any other step each rank runs them on
every row and all-reduces the output over the group
(`FusedMoE._run_experts`). The TP all-reduce follows either way.

Token sharding. A module with `shards` runs in a forward that shards its rows
over the TP group from its least rows on, on a step that replays no graph:
Kimi-K3's row-sharded MoE tail (`KimiDecoderLayer.post_attention_forward`),
which no recording takes (`takes_row_tail`). A decode with a `capture_rung`
replays one, and so does a step some rank prefills that one of `buckets`, the
prefill token-graph buckets the run records, holds (`token_bucket`), unless
the group runs it eagerly.
There it runs on this rank's share of the rows: the forward's rows padded to
a multiple of the width, then divided (`TpRowShard`). A `moe` with `shards`
runs its experts on every row, its input gathered, and reduce-scatters their
output to the shares in place of its all-reduce. ponytail: the tail's fp32
sum of a share's residual and its two branches, and the zeros it hands the
next layer for them, are left out of this lower bound.

A prefill that replays its decoder runs a module with a `replay` on each
request that finishes its prompt, on its last `replay` rows, which attend
only each other as their window; on none when the step samples nothing. A view
does not say which rows finish, so one is counted, the least of every row's:
a lower bound. A step with decode rows, a split or a data-parallel gather
replays nothing.

Drafter. A module with a `draft` width is a block drafter's: after the
target, it runs once for each request that samples, on that many tokens:
every decode row, or on a prefill one finishing row, counted as above. Each
of a block's rows samples, so an `lm_head` there runs on every one. One
whose `draft` is `CONTEXT` runs on the target's rows, writing the drafter's
KV, and replays as the target's modules do. On a step that samples, a decode
step or a prefill that produces output, that pass runs before
`forward_done_event`, inside the target's time.

A module with `passes` is a serial drafter's (MTP or Eagle3), which runs once
for each draft token, or with `passes` 1, once before them (Eagle3's `fc`,
in its first pass). Its first pass runs the step's own rows, unpadded, its MoE
gathering `draft_moe_rows`; on a step that samples nothing that pass alone
runs, writing the drafter's KV. On a step that drafts, one that samples or,
under a data-parallel group, a middle chunk, whose propose runs for the
group's collectives, its LM head samples a row a request in every pass, and
each later pass runs a row a request at its context: at `draft_bs` rows, the
step's `running_bs`, where the view states it, its MoE gathering every
rank's `draft_bs`, or `draft_rows` where a record states those. A module
with `head` (V4's head input, its `hc_head` and `norm`) runs on the rows the
LM head samples alone. Every pass prices among the step's `draft_terms`. Its
LM head's TP group gathers each rank's argmax alone, a (value, id) pair a row
in fp32 (`compute_argmax_token`), not the logits. A head at TP 1 whose
data-parallel group shards the argmax (`ATOM_DP_DRAFT_ARGMAX`) does so on a
later pass of at most its cap of rows, the one pass whose height every rank
states alike: it gathers the group's rows, multiplies them by its vocabulary
shard and gathers each rank's (value, id) pairs (`_dp_sharded_logits`).

Idle group. Built with `idle_group`, the width of a P/D producer's
data-parallel group when the run prices its steps by this backend alone, a
dummy forward that every rank of the group runs (`cost.idle_group`) carries
`IDLE_DP_GROUP`, the treatment under which the host laws' idle-group period
prices it, and runs no drafter module: a producer's drafter never proposes,
and a dummy run writes no draft KV.

Two-batch overlap. A step the data-parallel group split (`tbo_tokens`) runs
this rank's tokens as two micro-batches, cut at the first one's token count,
a cut request's second part attending the first as history. Each layer's
modules are priced per micro-batch and laid on one compute and one comm
stream in ATOM's order (`overlap`); the finish time is the `roofline.tbo`
term. Modules outside the layers run once over the whole step.

Terms. One per module kind, `roofline.<kind>`. A term is `declared`, its
note naming each input, when a spec field one of its modules read for the
bound that won, or for its collective, is neither from a datasheet nor
probed, and `analytical` otherwise. Its `by_bound` holds each module's kernel
seconds under its largest bound and its collectives' as `comm.latency` and
`comm.transfer`, a fused module's under the largest of all (`work.binding`);
``roofline.tbo``'s is empty. A drafter's modules price the step's
`draft_terms`, ``draft roofline.<kind>``, each at 0 s where it runs nothing,
so a step under a drafter always states its draft, but an idle group's
dummy, which states none (Idle group, above); on a step that samples,
its draft-KV pass prices among the target's terms instead, named
``draft_kv roofline.<kind>``; a drafter with no block, a producer's, then
states each of its kinds among the draft's at 0 s.

Pipeline stage. A stage's walk holds only its own layers, a `PPMissingLayer`
pricing nothing, so the roofline prices the stage it was built on.
`stage_share` states that share of the stack's layers, then of its paged
layers, as the step stub's does, for the runner's stage check; it scales
nothing. `all_gather_s` prices the TP all-gather a stage runs on each sharded
tensor it receives: one collective of `hidden` bf16 elements a row over the
`tp` ranks, its link latency and transfer alone.

Refused: a step with image tokens, since nothing here prices the vision
encoder that fills them; any step, while the walk found a module it could not
classify; a step whose modules read a spec field the spec does not state; a
data-parallel MoE step with no `moe_rows`; a step with a collective wider than
the scale-up domain; a split step whose counts name no
single pair for this rank, or whose MoE runs MoRI's split send and receive,
whose overlap no stream carries.

`StepFallbackBackend` asks a backend first and the roofline only for a step
that backend refuses, so a law with no vector for a step still prices it. The
roofline's terms, its draft's too, carry what the first backend declined,
which shows the fall-through in the record; the step is answered unless the
roofline refuses it too. Both backends
are step-level: there is no fallback across granularities, so a first backend
of another granularity is refused at construction. On a pipeline stage it
states the first backend's `stage_share`, since the roofline prices the stage
whichever answers, and none where the first prices a whole step; it prices
the stage's all-gather by the first backend, or by the roofline where the
first prices none.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from itertools import cycle
from math import comb

import numpy as np

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import (
    IDLE_DP_GROUP,
    CostTerm,
    StepCost,
    fold_parts,
    fold_seconds,
    idle_group,
)
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostRefused
from compass.cost.shape import (
    IMAGES,
    BatchView,
    RequestShape,
    sum_context,
    sum_tokens,
    token_bucket,
)
from compass.cost.work import (
    COMM,
    ELEMENT_BYTES,
    KERNEL,
    Work,
    _wider,
    activated_experts,
    all_to_all,
    allgather,
    allreduce,
    attention,
    binding,
    bounds,
    elementwise,
    gemm,
    grouped_gemm,
    max_rank_load,
    parts,
    reduce_scatter,
)

SOURCE = "step-roofline"
#: The activations' format: the models priced here run them in bf16.
ACT = "bf16"
#: Kinds whose work is one pass over `dims[0]` elements a token.
PASSES = ("embedding", "norm", "rotary", "conv")
UNCLASSIFIED = "unclassified"
#: The `draft` of a drafter's module that runs on the target's rows.
CONTEXT = -1
DRAFT = "draft "
DRAFT_KV = "draft_kv "
#: KDA's prefill chunk: aiter's FlashKDA chunk (`flash_kda.FLASH_KDA_CHUNK`),
#: a lower bound on its default pipeline's 64.
KDA_CHUNK = 32


@dataclasses.dataclass(frozen=True)
class Module:
    """One module of one rank, as the walk read it off the meta build.

    `kind` picks its work; `dims` are its per-rank shapes in that kind's order:
    `gemm` (n, k, then the rows it runs a token where more than one; at
    `fmt` fp32, its products at the bf16 rate),
    `lm_head` (n, k, then, where a serial drafter's data-parallel group may
    shard its argmax, that group's width and the most rows it shards; where
    the target's group shards it on a decode, that group's width and the
    logits a row its exchange holds),
    `hc_head` (residual copies, width), a pass (elements a token; a `norm`'s
    second, those of them it writes in fp8), `act` (output
    elements a token), `gated_norm` (elements a token), `residual_gate`
    (elements a token of the fp32 residual stream it mixes the sub-layer's
    bf16 output into), `attention` (heads,
    KV heads, head dim, then where it attends a sliding window, the window and
    1 where a prefill row reads its whole context, 0 where every row reads only
    the keys its queries attend, under unified attention), `linear_attention`
    (value heads, key heads, key dim, value dim), `kda` (heads, head dim, 1
    where its decode rows run ReplaySSM), `mhc`
    (residual copies, width), `sparse_attention` (heads, head dim, window,
    compression ratio, top k, indexer heads and head dim, then optionally the
    most compressed entries the indexer scores), `block_sparse_attention`
    (heads, KV heads, head dim, top-k blocks, block width, indexer heads and
    head dim, no indexer heads where the layer reuses an earlier layer's
    selection, then the indexer's context-parallel width where above 1),
    `mla_attention`
    (heads, the decode kernel's padded heads, latent, rope, no-rope and value
    widths, then, with its KV sharded over a decode context-parallel group of
    `ranks`, the heads its decode kernel runs for the group and, where it runs
    sparse, the heads a "q" prefill gathers for the group and the rows past
    which its merge goes head-major, 0 for none), `mla_up` (heads,
    no-rope and value widths, latent width, then that group's width where
    there is one), `moe`
    as `run.modules` reads it, `index_keys` (index dim, head dim, compression
    ratio), `dsa_index` (heads, head dim, top k), `dsa_topk` (top k, its
    indexer's decode context-parallel width), `kpool_index` (heads, head
    dim, pool width, the top k its attention runs sparse past),
    `block_attention` (heads, head dim, window, 0 for the whole context, then
    a GQA draft's KV heads), `markov` (vocabulary shard, rank, block width),
    `qsa_attention` (heads, KV heads, head dim, the indexer's token budget,
    compression ratio, indexer heads and head dim), `hc_mix` (elements a
    token reads, elements a token writes), `pcp_gather` (bytes a row). `fmt`
    is its weight, KV or state format, `act` the format its matrix products
    read activations in;
    `ranks` the group of the
    collective it joins, 1 for none; `fused` that the collective runs in the
    module's kernel; `layer` the decoder layer it sits in, -1 outside them;
    `wire` the formats a `moe`'s all-to-all dispatch and combine send;
    `index` the format a `sparse_attention`'s or `block_sparse_attention`'s
    indexer scores at; `replay`
    the rows of each finishing request a replayed prefill runs it on, 0 for
    every row; `draft` a drafter's block width, `CONTEXT` for a drafter's
    module on the target's rows, 0 for the target's; `kv` the format of the
    cache an `mla_up` gathers a prefill's context from, and `chunk` the
    cached tokens past which it gathers only those, 0 for none, as an fp8
    prefill's `mla_attention` (`act` fp8) reads them too; `kv_out` the format
    that chunked gather writes the cached K and V in, for both; `passes` a
    serial drafter's passes, one a draft token, 1 for one of its modules that
    runs once before them, 0 for any other module;
    `gathers` that a `gemm`'s collective all-gathers its output shards over
    `ranks` rather than all-reducing its output; `head` that it runs on the
    rows the LM head samples, before it, none where that samples none;
    `logits` that it runs in the model's `compute_logits`, before the LM
    head, on every row of the step, none where that samples none; `qrep` the
    decode context-parallel width a `gemm` (MLA's query projection under
    query replication) runs a decode row's query at, the group's heads, a
    prefill row running this rank's `n / qrep` alone, 0 for none; `sparse`,
    for a sparse MLA's `mla_attention` and `mla_up`, the top k each query
    attends, then, under a decode context-parallel group, the bound under
    which a prefill takes the "kv" transport (`_kv_transport`): its context at
    most a base plus so much a new token, and at most a cap; () for dense MLA;
    `pcp` the width of the prefill context-parallel group over which it runs
    on this rank's share of a split prefill's rows, 1 for one that runs on
    every row; `merged` that a `moe`'s experts are sharded over that group
    too; `shards` the TP width over which the forward it runs in shards its
    rows, and the least rows it shards from (Token sharding, above), () for
    one whose forward never shards. An unclassified module's `name` says what
    it is.
    """

    name: str
    kind: str
    dims: tuple[int, ...] = ()
    fmt: str = ACT
    ranks: int = 1
    fused: bool = False
    act: str = ACT
    layer: int = -1
    wire: tuple[str, str] = (ACT, ACT)
    index: str = "fp8"
    replay: int = 0
    draft: int = 0
    kv: str = "fp8"
    chunk: int = 0
    kv_out: str = ACT
    passes: int = 0
    gathers: bool = False
    head: bool = False
    logits: bool = False
    qrep: int = 0
    sparse: tuple[int, ...] = ()
    pcp: int = 1
    merged: bool = False
    shards: tuple[int, int] = ()


def _token_share(m: Module, view: BatchView, tokens: int, buckets=()) -> int:
    """The TP width over which the forward `m` runs in shards its `tokens`
    rows (`shards`): from its least rows on, on a step that replays no graph,
    neither a decode's rung nor the prefill token graph of `buckets` a step
    some rank prefills replays (`token_bucket`); 1 where every rank runs
    every row."""
    graphed = (view.prefill or view.group_prefills) and token_bucket(view, buckets)
    if not m.shards or view.capture_rung or graphed:
        return 1
    width, least = m.shards
    return width if tokens >= least else 1


def _work(
    m: Module, view: BatchView, tokens: int, sampled: int, share: int = 1
) -> Work | None:
    """`m`'s work on a step of `tokens` executed tokens whose LM head runs on
    `sampled` rows, sharded over `share` ranks (`_token_share`); None if it
    runs none."""
    d, act = m.dims, ELEMENT_BYTES[ACT]
    if (m.head or m.logits) and not sampled:
        return None
    if m.head:
        tokens = sampled
    # This rank's share of a sharded forward's rows, every rank's padded alike.
    tokens = -(-tokens // share)
    if m.kind == "gemm" and m.qrep:
        # MLA's query projection under query replication: a decode row's query
        # at the group's heads (`_q_proj_and_k_up_proj(group=True)`), a prefill
        # row's at this rank's heads alone (`_local_q_proj`, a row view).
        local = sum_tokens(view.prefill)
        work = gemm(local, d[0] // m.qrep, d[1], m.act, m.fmt) if local else Work()
        if decoded := tokens - local:
            work += gemm(decoded, d[0], d[1], m.act, m.fmt)
        return work
    if m.kind == "gemm":
        rows = tokens * (d[2] if len(d) > 2 else 1)
        out = rows * d[0] * act
        comm = (
            allgather(m.ranks, out * m.ranks) if m.gathers else allreduce(m.ranks, out)
        )
        if m.fmt == "fp32":
            # ponytail: no machine spec states an fp32 rate; its products at
            # the bf16 rate, a lower bound, its bytes in fp32 (GLM-5-Next's
            # router gate), as `linear_attention` prices its fp32 state.
            work = gemm(rows, d[0], d[1], m.act, m.fmt, out=m.fmt)
            return Work({ACT: 2 * rows * d[0] * d[1]}, work.bytes) + comm
        return gemm(rows, d[0], d[1], m.act, m.fmt) + comm
    if m.kind == "hc_head":
        # Reduce the widened residual to one row by gates its fp32 projection
        # of the row computes: read the copies, write the row.
        copies, width = d
        moved = tokens * (copies + 1) * width * act
        moved += copies * copies * width * ELEMENT_BYTES["fp32"]
        return Work({ACT: 2 * tokens * copies * copies * width}, moved)
    if m.kind == "mhc":
        # Fold the sub-layer's output into the widened residual and reduce it:
        # read and write both, and the mixing weights' fp32 projection.
        copies, width = d
        mix = (2 + copies) * copies
        moved = 2 * tokens * (copies + 1) * width * act
        moved += mix * copies * width * ELEMENT_BYTES["fp32"]
        return Work({ACT: 2 * tokens * mix * copies * width}, moved)
    if m.kind == "hc_mix":
        # One elementwise kernel over Qwen4-Exp's hyper-connection streams:
        # `d[0]` elements a token read and `d[1]` written, in bf16.
        return Work({}, tokens * (d[0] + d[1]) * act)
    if m.kind == "qsa_attention":
        return _qsa_attention(m, view.requests)
    if m.kind == "sparse_attention":
        return _sparse_attention(m, view.requests, m.pcp if view.prefill else 1)
    if m.kind == "pcp_gather":
        if not view.prefill:
            return None  # a step ATOM does not split gathers nothing
        # This rank's `tokens` rows read once, the group's written once.
        gathered = tokens * m.pcp * d[0]
        return Work({}, tokens * d[0] + gathered) + allgather(m.ranks, gathered)
    if m.kind == "block_sparse_attention":
        return _block_sparse_attention(m, view)
    if m.kind == "index_keys":
        return _index_keys(m, view.requests)
    if m.kind == "dsa_index":
        return _dsa_index(m, view)
    if m.kind == "dsa_topk":
        return _dsa_topk(m, view)
    if m.kind == "kpool_index":
        return _kpool_index(m, view)
    if m.kind == "block_attention":
        return _block_attention(m, view.requests)
    if m.kind == "markov":
        return _markov(m, tokens)
    if m.kind == "mla_attention":
        return _mla_attention(m, view)
    if m.kind == "mla_up":
        return _mla_up(m, view, tokens - sum_tokens(view.prefill))
    if m.kind == "lm_head":
        if not sampled:
            return None
        pair = 2 * ELEMENT_BYTES["fp32"]  # an argmax's (value, id)
        if len(d) > 2 and m.passes:  # the group's sharded argmax (`_serial`)
            dp, rows = d[2], d[2] * sampled
            hidden = allgather(dp, rows * d[1] * act)
            pairs = allgather(dp, dp * rows * pair)
            return gemm(rows, d[0] // dp, d[1], b=m.fmt) + hidden + pairs
        if len(d) > 2 and not (view.prefill or view.group_prefills):
            # The group's sharded head: its rows gathered, multiplied by this
            # rank's vocabulary shard, the logits exchanged at `d[3]` a row,
            # each rank's shard spread over the group (all-to-all) or the
            # whole vocabulary on every rank (all-gather). ponytail: the copy
            # that then lays this rank's rows out for the sampler moves no
            # compulsory byte; it is left out of this lower bound.
            dp, rows = d[2], d[2] * sampled
            hidden = allgather(dp, rows * d[1] * act)
            logits = all_to_all(dp, rows * d[3] * act)
            return gemm(rows, d[0] // dp, d[1], b=m.fmt) + hidden + logits
        gathered = sampled * d[0] * m.ranks * act
        if m.passes:  # a serial drafter's argmax: each rank's (value, id) pair
            gathered = sampled * pair * m.ranks
        return gemm(sampled, *d[:2], b=m.fmt) + allgather(m.ranks, gathered)
    if m.kind in PASSES:
        # ponytail: one pass over the module's own width; a per-head norm or
        # rotary touches heads times that, left out of this lower bound.
        width = tokens * d[0]
        moved = elementwise(width, fmt=m.fmt).bytes
        if len(d) > 1:  # the part it writes in fp8, for the product it feeds
            moved -= tokens * d[1] * (ELEMENT_BYTES[m.fmt] - ELEMENT_BYTES["fp8"])
        return Work({}, moved) + allreduce(m.ranks, width * act)
    if m.kind == "act":
        return elementwise(tokens * d[0], reads=2)
    if m.kind == "gated_norm":
        # Its input and its gate in, the output at `fmt`.
        return Work({}, tokens * d[0] * (2 * act + ELEMENT_BYTES[m.fmt]))
    if m.kind == "residual_gate":
        # The fp32 stream read and written, the sub-layer's output read.
        return Work({}, tokens * d[0] * (2 * ELEMENT_BYTES["fp32"] + act))
    rows = view.requests
    if m.kind == "kda":
        return _kda(m, view)
    if m.kind == "attention" and len(d) > 3:
        return _windowed_attention(m, rows)
    if m.kind == "attention":
        q, kv = [r.query_tokens for r in rows], [r.context_tokens for r in rows]
        return attention(q, kv, d[0], d[2], d[1], kv_fmt=m.fmt)
    # linear_attention: the recurrence reads q, k, v, gate and beta and writes
    # its output once a token, and writes each row's state, reading it where
    # the row has history; two matrix-vector products a token and head.
    vh, kh, dk, dv = d
    real = sum_tokens(rows)
    held = sum(1 for r in rows if r.cached_tokens)
    moved = real * (2 * kh * dk + 2 * vh * dv + 2 * vh) * act
    moved += (len(rows) + held) * vh * dk * dv * ELEMENT_BYTES[m.fmt]
    # ponytail: the state is priced at the bf16 rate, a lower bound on an
    # fp32 accumulation the spec states no rate for.
    return Work({ACT: 4 * real * vh * dk * dv}, moved)


def _kda(m: Module, view: BatchView) -> Work:
    """Kimi-K3's KDA recurrence over the step's real rows, as
    `KimiKDAAttention._forward_impl` runs it.

    A step with a prefill row runs aiter's chunked kernel over every row
    (`chunk_kimi_delta_attn`), one of decode rows alone the fused recurrent
    kernel (`fused_sigmoid_gating_delta_rule_update`), or under ReplaySSM its
    replay kernel (`replayssm_sigmoid_gating_delta_rule`). Each reads q, k,
    the forget gate (a channel) and v, and beta (a head), and writes its
    output, once a token in bf16; reads the gate's `A_log` and `dt_bias`, in
    fp32, once; and reads a row's state where the row has history. The
    chunked kernel writes each row's last state; the fused kernel the state
    after each token, a snapshot a verified position; the replay kernel each
    token's (k, u, g) record, k and u in bf16 and g in fp32, and no state.

    Each token and head runs three products with its state: k against it, its
    rank-1 update, and q against it. The chunked kernel also runs, in each
    chunk of `n` tokens, a head, Q and K against K, the inverse's products
    with K and V, and its intra-chunk output: `2 n^2 (3 K + 2 V)`.

    Kimi-K3 Mono (`ATOM_MONO_ENABLE=1`, its default) runs a decode of at most
    64 rows at TP8 in its own kernels (`atom/models/kimi_k3/mono/`), this
    recurrence inside K1; the roofline still prices it module by module.
    """
    heads, dim, records = m.dims
    rows, act, fp32 = view.requests, ELEMENT_BYTES[ACT], ELEMENT_BYTES["fp32"]
    real = sum_tokens(rows)
    state = heads * dim * dim * ELEMENT_BYTES[m.fmt]
    moved = real * heads * (5 * dim + 1) * act + heads * (dim + 1) * fp32
    moved += sum(1 for r in rows if r.cached_tokens) * state
    flops = 6 * real * heads * dim * dim
    if view.prefill:
        moved += len(rows) * state
        chunks = [divmod(r.query_tokens, KDA_CHUNK) for r in rows]
        squares = sum(n * KDA_CHUNK**2 + tail**2 for n, tail in chunks)
        flops += 10 * heads * dim * squares
    elif records:
        moved += real * heads * dim * (2 * act + fp32)
    else:
        moved += real * state
    # ponytail: a record replayed from the buffer, the checkpoint rewritten
    # when the buffer fills, the triangular inverse, and a prefill's midstep
    # checkpoints (`ScheduledBatch.state_save_all`) are left out of this lower
    # bound: the view states none of them. The state is priced at the bf16
    # rate, a lower bound on an fp32 accumulation the spec states no rate for.
    return Work({ACT: flops}, moved)


def _pairs(rows) -> int:
    """The query-key pairs of causal attention over `rows`."""
    return sum(
        r.query_tokens * (2 * r.context_tokens - r.query_tokens + 1) // 2 for r in rows
    )


def _sparse_prefill(rows, top: int) -> bool:
    """Whether prefill `rows` run a sparse MLA of top k `top`, 0 for dense: where
    some row's keys outnumber it (`attn_metadata.run_sparse`,
    `max_seqlen_k > index_topk`); at or below it top-k selects every key, and
    ATOM runs the prefill dense."""
    return bool(top and rows) and max(r.context_tokens for r in rows) > top


def _mla_attention(m: Module, view: BatchView) -> Work:
    """MLA's attention kernels, as ATOM runs them.

    Decode rows run the latent kernel (`_latent`) at the kernel's padded
    heads. Prefill rows run attention at the rank's heads over the
    up-projected keys and values of each request's context: QK at the no-rope
    and rope widths, PV at the value width, in bf16, or where `act` says so in
    FlyDSL's fp8 kernel, which quantizes what it reads first (`_fp8_bytes`).

    Under decode context parallelism over `ranks` ranks (`dims[6]`, MLA with
    query replication, the projection before the merge and the all-to-all
    merge), a rank holds every request's KV entries one in `ranks`,
    interleaved. A decode row's query arrives at the group's heads, and the
    kernel runs its `dims[6]` heads over the rank's entries; once projected to
    the value width (`mla_up`), the partials merge (`_dcp_merge`). A prefill
    row gathers the cached entries the group holds
    (`_dcp_compute_prefill_context`): its rank's share read and copied out of
    the cache, all-gathered over the group, the attention then running at the
    rank's heads over the whole context as above.

    A sparse MLA's query (DeepSeek-V3.2's, GLM-5.3's, GLM-5-Next's and
    Kimi-K3.1's) attends at most its top k (`sparse`). A prefill whose keys
    outnumber that runs sparse (`_sparse_prefill`), the latent kernel at the
    padded heads, each query a row of its own; else dense, as above. Under
    DCP a sparse prefill takes the "kv" transport (`_kv_transport`): every
    request's context gathered as above, the kernel at the rank's padded
    heads over it (`_dcp_sparse_prefill_kv`); or the "q" transport: the
    rank's query heads all-gathered at the cache's format, the kernel at the
    `dims[7]` heads it pads them to over the rank's share of the selection,
    and the partials merged as a decode's (`_dcp_sparse_prefill`), unpacked
    past `dims[8]` rows (`_dcp_merge`). ponytail: GLM-5-Next's trailing
    partial pool, up to `index_kpool - 1` tokens past the top k, is left out
    of this lower bound.
    """
    heads, padded, latent, rope, nope, v = m.dims[:6]
    dcp, entry, work = m.ranks, (latent + rope) * ELEMENT_BYTES[m.fmt], Work()
    if rows := view.decode:
        if dcp > 1:
            work += _latent(m, rows, m.dims[6], dcp)
            work += _dcp_merge(sum_tokens(rows), heads, dcp, v)
        else:
            work += _latent(m, rows, padded)
    rows, top = view.prefill, m.sparse[0] if m.sparse else 0
    if _sparse_prefill(rows, top):
        if dcp == 1:
            return work + _latent(m, rows, padded)
        if _kv_transport(m, rows):
            held = sum_context(rows)
            work += Work({}, 2 * held / dcp * entry) + allgather(dcp, held * entry)
            return work + _latent(m, rows, padded)
        q, past = sum_tokens(rows), m.dims[8]
        work += allgather(dcp, q * heads * dcp * entry)
        work += _latent(m, rows, m.dims[7], dcp)
        return work + _dcp_merge(q, heads, dcp, v, packed=not past or q <= past)
    if rows:
        width, new, held = nope + rope + v, sum_tokens(rows), sum_context(rows)
        moved = (new + held) * heads * width * ELEMENT_BYTES[ACT]
        if m.act != ACT:
            moved = _fp8_bytes(m, new, held)
        work += Work({m.act: 2 * heads * width * _pairs(rows)}, moved)
        if dcp > 1 and (cached := held - new):
            # This rank's share of the cached entries read and copied out
            # (`dcp_gather_compressed_kv`), then gathered over the group.
            work += Work({}, 2 * cached / dcp * entry)
            work += allgather(dcp, cached * entry)
    return work


def _fp8_bytes(m: Module, new: int, held: int) -> float:
    """The bytes an `mla_attention`'s fp8 prefill moves for `new` new tokens
    over `held` context tokens, the new among them, as
    `MLAAttention._flash_attn_prefill` runs FlyDSL's kernel: Q, K and V read
    at `act`'s byte, O written in bf16. Each is quantized first, read in bf16
    and written at a byte (`fused_qkv_per_tensor_quant`): Q; on the one-pass
    path the K and V gathered of the whole context; else the new tokens' K
    and V, K's rope read once a token (`k_rope`), and the cached tokens'
    where the chunked path's gather writes them in bf16 (`kv_out`).
    ponytail: a large tensor's quantization reads it once more for its amax
    first; that read is left out of this lower bound."""
    heads, _, _, rope, nope, v = m.dims[:6]
    qk, cached = nope + rope, held - new
    low, bf16 = ELEMENT_BYTES[m.act], ELEMENT_BYTES[ACT]
    moved = new * heads * (qk * low + v * bf16) + held * heads * (qk + v) * low
    if cached and not _chunked(m.chunk, cached, m.ranks):
        kv = read = held * heads * (qk + v)
    else:
        kv = (new + (cached if m.kv_out == ACT else 0)) * heads * (qk + v)
        read = kv - new * (heads - 1) * rope
    return moved + (new * heads * qk + read) * bf16 + (new * heads * qk + kv) * low


def _chunked(chunk: int, cached: int, dcp: int) -> bool:
    """Whether a prefill with `cached` cached tokens takes MLA's chunked
    context path, which gathers those alone: past `chunk` of them, or under a
    decode context-parallel group of `dcp` ranks any
    (`_build_mla_chunk_meta_dcp`); else the one-pass path gathers the whole
    context."""
    return bool(cached) and (dcp > 1 or 0 < chunk < cached)


def _latent(m: Module, rows, heads: int, share: int = 1) -> Work:
    """MLA's latent kernel (`mla_decode_fwd`) over `rows` at `heads` kernel
    heads, Q and KV at the cache's format `fmt`: each head scores a key at the
    latent and rope widths and sums values at the latent width. Q and each
    request's entries are read once, the latent output written in bf16. A
    sparse MLA's query attends at most its top k keys, and a request reads at
    most that many entries (`_sparse_reads`). Over a decode context-parallel
    group of `share` ranks, a rank runs its share of the pairs and entries,
    its interleaved one in `share` of each context, the mean a lower bound on
    the busiest, and writes each head's fp32 LSE too."""
    latent, rope = m.dims[2:4]
    if m.sparse:
        pairs, read = _sparse_reads(rows, 0, 1, m.sparse[0])[:2]
    else:
        pairs, read = _pairs(rows), sum_context(rows)
    q, entry = sum_tokens(rows), (latent + rope) * ELEMENT_BYTES[m.fmt]
    out = latent * ELEMENT_BYTES[ACT] + (ELEMENT_BYTES["fp32"] if share > 1 else 0)
    moved = (q * heads + read / share) * entry + q * heads * out
    return Work({m.fmt: 2 * heads * (2 * latent + rope) * pairs / share}, moved)


def _kv_transport(m: Module, rows) -> bool:
    """Whether a sparse MLA's prefill of `rows` under a decode context-parallel
    group takes the "kv" transport (`_dcp_sparse_prefill_kv_plan`): while the
    step's context is at most the base plus so much a new token, and at most
    the cap, `sparse[1:]`. ponytail: each request's padding to whole local
    blocks, which counts against the cap, is left out."""
    base, per_token, cap = m.sparse[1:]
    return sum_context(rows) <= min(base + per_token * sum_tokens(rows), cap)


def _dsa_index(m: Module, view: BatchView) -> Work:
    """A DSA indexer (`sparse_attn_indexer`) over the step's rows, at `fmt`, its
    index cache sharded over a decode context-parallel group of `ranks`.

    Each row's query is read in bf16 and written at `fmt`, every head; each
    new token's key read in bf16 and written to the cache at `fmt` by the rank
    that owns it, by the fused RoPE writer or, for a NoPE indexer's
    (Kimi-K3.1's), `indexer_nope_quant_and_cache`, both norming the key on
    the way. A decode row scores every key before it, one product of the
    head dim a head at `fmt`, each request's keys read once: under DCP each
    rank its own share of them, then the group all-gathers each row's top-k
    scores in fp32 (`dcp_decode_candidate_exchange_fused`). A prefill scores
    only where it runs sparse (`_sparse_prefill`): each row against every key
    before it, each request's keys read once, and each row's logits over its
    keys written in fp32 (`fp8_mqa_logits`), which its top k then reads
    (`_dsa_topk`); under DCP each rank its share of the rows, against every
    key, its own read and copied out of the cache and all-gathered over the
    group, and the group all-gathers the selections, an int32 an entry. A
    decode's logits and top k and the head weights are left out of this
    lower bound.

    Kimi-K3 Mono (`ATOM_MONO_ENABLE=1`, its default) runs a Kimi-K3.1 decode
    of at most 64 rows at TP8 as one launch a DSA layer
    (`atom/mono/dsa_indexer/`), `wq_b` and this scoring in it: under DCP over
    each rank's own keys, as priced here; without, each long row's keys split
    over the TP ranks, where this prices the original path, every rank
    scoring all of them."""
    heads, dim, top = m.dims
    dcp, key = m.ranks, dim * ELEMENT_BYTES[m.fmt]
    q = sum_tokens(view.requests)
    query = heads * dim * ELEMENT_BYTES[m.fmt]
    written = query + heads * dim * ELEMENT_BYTES[ACT]
    work = Work({}, q * written + q / dcp * (dim * ELEMENT_BYTES[ACT] + key))
    if rows := view.decode:
        n = sum_tokens(rows)
        moved = n * query + sum_context(rows) / dcp * key
        work += Work({m.fmt: 2 * heads * dim * _pairs(rows) / dcp}, moved)
        work += allgather(dcp, dcp * n * top * ELEMENT_BYTES["fp32"])
    if _sparse_prefill(rows := view.prefill, top):
        n, held, pairs = sum_tokens(rows), sum_context(rows), _pairs(rows) / dcp
        moved = n / dcp * query + held * key + pairs * ELEMENT_BYTES["fp32"]
        work += Work({m.fmt: 2 * heads * dim * pairs}, moved)
        if dcp > 1:
            work += Work({}, 2 * held / dcp * key) + allgather(dcp, held * key)
            work += allgather(dcp, n * top * ELEMENT_BYTES["fp32"])
    return work


def _dsa_topk(m: Module, view: BatchView) -> Work | None:
    """A DSA indexer's top k on a prefill that scores (`_dsa_index`), its own
    kernel after the scoring (`top_k_per_row_prefill`, or on a DCP prefill's
    packed passes `top_k_per_row_decode`): each scored row's logits read once
    in fp32, and its `top` selections written, an int32 each; under DCP over
    this rank's share of the rows. None on a step with no such prefill: a
    decode's top k is left out of this lower bound, Kimi-K3 Mono's running
    inside its launch."""
    top, dcp = m.dims
    if not _sparse_prefill(rows := view.prefill, top):
        return None
    # A logit and a selection are each four bytes.
    moved = _pairs(rows) + sum_tokens(rows) * top
    return Work({}, moved / dcp * ELEMENT_BYTES["fp32"])


def _dcp_merge(q: int, heads: int, dcp: int, v: int, packed: bool = True) -> Work:
    """The merge of `q` query rows' partial attention over a decode
    context-parallel group of `dcp` ranks, `heads` real heads a rank, each
    partial projected to the value width `v`, by all-to-all: every rank's
    partials of the group's heads, each with its LSE as two bf16 slots,
    exchanged, then read and combined into the rank's own heads. `packed`
    (`cp_lse_a2a`, a decode's and, by default, a "q" sparse prefill's), they
    are first read and written into one buffer; else (a "q" prefill's on the
    bf16 absorb's route past its tail, `cp_lse_a2a_head_major`) they go as
    the projection wrote them, the LSE in fp32, as many bytes."""
    sent = q * heads * dcp * (v + 2) * ELEMENT_BYTES[ACT]
    combined = Work({}, sent + q * heads * v * ELEMENT_BYTES[ACT])
    pack = Work({}, 2 * sent) if packed else Work()
    return pack + all_to_all(dcp, sent) + combined


def _mla_up(m: Module, view: BatchView, decoded: int) -> Work:
    """MLA's up-projection of the latent KV, at `decoded` decode rows.

    A decode step absorbs it into two fp8 batched GEMMs, one weight a head:
    each query's no-rope part into the latent width, and the attention's
    latent output out to the value width. A prefill step with no cached
    tokens runs the linear, at its formats, over its rows. One with cached
    tokens gathers rows out of the cache into one product, the latent read
    at the cache's format `kv`, the product at the wider of that and the
    weight's, bf16 for an fp4 weight: every request's whole context, or past
    `chunk` cached tokens those alone, the new rows running the linear
    (`_chunked`). The one-pass gather writes bf16, the chunked one `kv_out`:
    fp8 where it feeds an fp8 prefill attention through FlyDSL's gather.

    Under a decode context-parallel group (`dims[4]`), with the query
    replicated and the output projected before the merge, a decode absorbs
    at the group's heads (`W_K_qrep`, `W_V_dcp`), and a prefill with cached
    tokens always takes the chunked path (`_build_mla_chunk_meta_dcp`),
    gathering the cached ones alone.

    A sparse prefill (`_sparse_prefill`) absorbs it as a decode does, over its
    new rows at the rank's heads; under DCP the "q" transport
    (`_kv_transport`) projects its output at the group's heads, before the
    merge.
    """
    heads, nope, v, latent = m.dims[:4]
    dcp = m.dims[4] if len(m.dims) > 4 else 1
    work = Work()
    if view.decode:
        work += _absorbed(decoded, heads * dcp, heads * dcp, nope, v, latent)
    if not (rows := view.prefill):
        return work
    if _sparse_prefill(rows, m.sparse[0] if m.sparse else 0):
        out = heads if dcp == 1 or _kv_transport(m, rows) else heads * dcp
        return work + _absorbed(sum_tokens(rows), heads, out, nope, v, latent)
    width, new = heads * (nope + v), sum_tokens(rows)
    cached = sum_context(rows) - new
    chunked = _chunked(m.chunk, cached, dcp)
    linear = new if not cached or chunked else 0
    if linear:
        work += gemm(linear, width, latent, m.act, m.fmt)
    if gathered := cached + new - linear:
        rate = _wider(m.kv, ACT if m.fmt == "fp4" else m.fmt)
        out = m.kv_out if chunked else ACT
        moved = gemm(gathered, width, latent, m.kv, m.fmt, out).bytes
        work += Work({rate: 2 * gathered * width * latent}, moved)
    return work


def _absorbed(rows: int, into: int, out: int, nope: int, v: int, latent: int):
    """The absorbed up-projection's two fp8 batched GEMMs over `rows` rows,
    one weight a head: each query's no-rope part into the latent width at
    `into` heads, the latent output out to the value width at `out`."""
    work = grouped_gemm(rows * into, latent, nope, into, "fp8", "fp8")
    return work + grouped_gemm(rows * out, v, latent, out, "fp8", "fp8")


def _drafter_group(view: BatchView, block, dp: int, width: int) -> BatchView:
    """A block drafter's pass over a data-parallel group of `dp` ranks: each
    rank runs `draft_group_bs` blocks of `width`, so the MoE gather carries
    that many rows from every rank. Where every rank decodes, the blocks of
    the group's decode rows are real, `moe_tokens` over this rank's query
    length a row (DSpark's every row alike); where a rank prefills their
    count is not known here and every gathered row is taken to route."""
    real = None
    if view.moe_tokens is not None and view.decode and not view.group_prefills:
        real = view.moe_tokens // max(r.query_tokens for r in view.decode) * width
    gathered = dp * view.draft_group_bs * width
    return BatchView(block, moe_rows=gathered, moe_tokens=real)


def routing_rows(view: BatchView, rows: int) -> tuple[int, int]:
    """Of `rows` rows the experts are handed, those routed to experts and the
    distinct tokens among them. On one rank (no `moe_rows`), the step's own
    tokens: ATOM runs no expert on a row past them, a graph's pad row.
    Of a data-parallel gather's, its real rows, `moe_tokens`, or all `rows`
    where the view states none. A padded gather's pad rows route to no expert,
    an empty dummy's (`empty_dummies`) among them; a dummy that schedules its
    row (`group_dummies` without `empty_dummies`) routes it, token 0 at
    position 0, so together they reach one token's experts."""
    if view.moe_rows is None:
        real = min(rows, sum_tokens(view.requests))
        return real, real
    if view.moe_tokens is None:
        return rows, rows
    dummies = 0 if view.empty_dummies else max(view.group_dummies - 1, 0)
    return min(rows, view.moe_tokens), min(rows, view.moe_tokens - dummies)


def _moe(
    m: Module, view: BatchView, tokens: int, share: int = 1
) -> tuple[Work, Work, Work]:
    """The exchange before the routed experts, the experts, and the exchange
    after, routing uniform and independent.

    The experts run on the rows that route (`routing_rows`), or under expert
    parallelism on the busiest rank's expected share, in one kernel: it reads
    each expert a row reaches once, weights and scales, and its routes' share
    of the rows' input, output, top-k ids and weights; the gate-up output
    never leaves it.
    On one data-parallel rank the output is all-reduced over the module's
    `ranks`, 1 where its block leaves that to the next norm, or where the
    forward shards its rows over `share` ranks (`_token_share`)
    reduce-scattered to their shares, every rank's padded alike. Over a
    group, the hidden states and router logits are gathered and the output scattered
    back; under expert parallelism MoRI sends each of this rank's real tokens
    once to every rank holding one of its experts, and back: a pad row routes
    to no expert, so it goes to no rank. Merged over a prefill context-parallel
    group, on a split prefill the experts run on the group's rows, each rank's
    `tokens` rows gathered in bf16 with their top-k weights and ids, and the
    output is reduce-scattered back; on any other step they run on the step's
    rows and the output is all-reduced over the group. The all-reduce over
    `ranks` follows.
    """
    experts, local, k, inter, hidden, ranks, dp, _, held = m.dims[:9]
    shared = m.dims[9] if len(m.dims) > 9 else 0
    width = m.pcp if m.merged and view.prefill else 1
    rows, act = view.moe_rows if dp > 1 else tokens * width, ELEMENT_BYTES[ACT]
    real, distinct = routing_rows(view, rows)
    routed, groups = real * k, activated_experts(experts, k, distinct)
    # A gather's pad rows still take the shared experts; one rank's run none.
    dealt = rows if dp > 1 else real
    if local < experts:
        routed, groups = max_rank_load(real, k, experts, ranks), groups / ranks
        # aiter's top-k table deals each row's shared experts to rank
        # `row mod ranks`; each rank holds their weights.
        dealt = -(-dealt // ranks)
    # The rows it is dealt also run through each shared expert it holds.
    picks, groups = routed + dealt * shared, groups + shared
    flops = grouped_gemm(picks, 2 * inter, hidden, groups, m.act, m.fmt)
    flops += grouped_gemm(picks, hidden, inter, groups, m.act, m.fmt)
    ids = 2 * (k + shared) * ELEMENT_BYTES["fp32"]
    row = hidden * (ELEMENT_BYTES[m.wire[0]] + act) + ids
    work = Work(flops.flops_by_format, groups * held + routed / k * row)
    if dp == 1:
        out = allreduce(m.ranks, tokens * hidden * act)
        if share > 1:  # to each rank's share of a sharded forward's rows
            out = reduce_scatter(m.ranks, -(-tokens // share) * share * hidden * act)
        if width > 1:
            gather = allgather(width, rows * (hidden * act + ids))
            return gather, work, reduce_scatter(width, rows * hidden * act) + out
        if m.merged:
            out = allreduce(m.pcp, tokens * hidden * act) + out
        return Work(), work, out
    if local == experts:
        gather = allgather(dp, rows * (hidden + experts) * act)
        return gather, work, reduce_scatter(dp, rows * hidden * act)
    own = sum_tokens(view.requests)
    sent = own * hidden * ranks * (1 - comb(experts - local, k) / comb(experts, k))
    dispatch = all_to_all(ranks, sent * ELEMENT_BYTES[m.wire[0]])
    return dispatch, work, all_to_all(ranks, sent * ELEMENT_BYTES[m.wire[1]])


def _prefix(n: np.ndarray, ratio: int = 1, cap: int | None = None) -> np.ndarray:
    """`sum(min(x // ratio, cap) for x in 1..n)`, for each `n`."""
    if cap is not None:
        edge = cap * ratio - 1
        return _prefix(np.minimum(n, edge), ratio) + cap * np.maximum(0, n - edge)
    whole = n // ratio
    return ratio * whole * (whole - 1) // 2 + whole * (n - whole * ratio + 1)


def _sparse_reads(rows, window: int, ratio: int, top: int | None = None):
    """V4's attention over `rows`: a query at position `p` reads the last
    `window` tokens and the `p // ratio` compressed entries before it, at most
    `top` of them when `top` is set. Returns the new queries' keys and the KV
    entries each request reads once, summed; then the new queries' compressed
    entries, each of which an indexer scores, and each request's, summed."""
    seen = np.array([r.context_tokens for r in rows])
    held = seen - np.array([r.query_tokens for r in rows])

    def span(**k) -> int:
        return int((_prefix(seen, **k) - _prefix(held, **k)).sum())

    keys, read = span(cap=window), int(np.minimum(seen, window).sum())
    if not ratio:
        return keys, read, 0, 0
    entries = seen // ratio
    keys += span(ratio=ratio, cap=top)
    read += int((entries if top is None else np.minimum(entries, top)).sum())
    return keys, read, span(ratio=ratio), int(entries.sum())


def _sparse_products(rows, heads, dim, q, kv, window, ratio, top=None) -> Work:
    """V4's attention products over `rows` (`_sparse_reads`): two of `dim` per
    head and key, at the wider of Q's format `q` and the KV's `kv`, and the KV
    entries each request reads, once each at `dim` in `kv`."""
    keys, read, _, _ = _sparse_reads(rows, window, ratio, top)
    return Work({_wider(q, kv): 4 * heads * dim * keys}, read * dim * ELEMENT_BYTES[kv])


def _index_scores(rows, ratio, heads, dim, fmt, cap=None) -> Work:
    """V4's indexer over `rows`: each new query scored against every
    compressed entry before it, or its last `cap` where V4.1 scores only a
    candidate set, one product of `dim` per head at `fmt`, and each request's
    entries read once at `dim` in `fmt`."""
    if cap:
        scored, entries, _, _ = _sparse_reads(rows, 0, ratio, cap)
    else:
        _, _, scored, entries = _sparse_reads(rows, 0, ratio)
    return Work({fmt: 2 * heads * dim * scored}, entries * dim * ELEMENT_BYTES[fmt])


def _windowed_attention(m: Module, rows) -> Work:
    """Dense attention over a sliding `window`, as `PagedAttentionImpl` runs
    it: a query at position `p` attends the last `min(p, window)` keys, every
    kernel skipping the tiles before them, so the products are
    `_sparse_reads`' over the window, at `attention`'s rate. Q is read and O
    written in bf16, and each request's keys and values read once at `fmt`.
    Under unified attention (not `whole`), which runs every row, each row
    reads the span its first query's window opens. Else a prefill row reads
    its whole context (the CK kernel's new rows, the cached ones gathered
    first by `_gather_prefix_and_concat_kv`), and a decode row its last
    `window`, where the gluon kernel starts: at most what unified attention
    reads past gluon's limit."""
    heads, kv_heads, dim, window, whole = m.dims
    keys, read = _sparse_reads(rows, window, 0)[0], 0
    for r in rows:
        if not whole:
            read += min(r.context_tokens, r.query_tokens + window - 1)
        elif r.decode:
            read += min(r.context_tokens, window)
        else:
            read += r.context_tokens
    moved = sum_tokens(rows) * 2 * heads * ELEMENT_BYTES[ACT]
    moved += read * 2 * kv_heads * ELEMENT_BYTES[m.fmt]
    return Work({_wider(ACT, m.fmt): 4 * heads * dim * keys}, moved * dim)


def _sparse_attention(m: Module, rows, share: int = 1) -> Work:
    """V4's attention (`_sparse_products`) at Q's format `act` and the KV's
    `fmt`, at most the top `k` compressed entries where it has a top k, which
    an indexer scores where it has one, every compressed entry, or at most its
    `cap`, at `index`. Q is read at `act`, O written in bf16.

    On a prefill split over `share` ranks, the mean rank's share of it: its
    queries are one in `share` of the step's, each over its request's whole
    context, so it runs that share of the products and of the Q and O
    traffic. Each request's KV entries, read once on each rank its queries
    reach, are counted at that share too, a lower bound."""
    heads, dim, window, ratio, top, index_heads, index_dim = m.dims[:7]
    cap = m.dims[7] if len(m.dims) > 7 else None
    work = _sparse_products(rows, heads, dim, m.act, m.fmt, window, ratio, top or None)
    if ratio and index_heads:
        work += _index_scores(rows, ratio, index_heads, index_dim, m.index, cap)
    q = sum_tokens(rows) * heads * dim
    work += Work({}, q * (ELEMENT_BYTES[m.act] + ELEMENT_BYTES[ACT]))
    if share == 1:
        return work
    flops = {f: n / share for f, n in work.flops_by_format.items()}
    return Work(flops, work.bytes / share)


def _qsa_attention(m: Module, rows) -> Work:
    """Qwen4-Exp's query-sparse attention, as `Qwen4ExpAttention` runs it.

    The indexer scores each new query against every complete group of `ratio`
    keys before it, its MQA heads at `index` (V4's `_index_scores`). The
    sparse paged GQA then attends what the selection emits, at most
    `budget + ratio - 1` tokens a query (`qsa_selection_widths`): the products
    are `_sparse_reads`' with that width as the window, at `attention`'s rate.
    Q is read and O written in bf16, and each request's keys and values read
    once at `fmt`, with an fp32 scale a token and KV head under an fp8 cache.
    ponytail: the selection is scattered; each request's reads are counted
    as the span its first query's selection reaches, as unified windowed
    attention's are, and the top k and expansion between the two kernels, the
    cache writes and the group pooling are left out of this lower bound."""
    heads, kv_heads, dim, budget, ratio, index_heads, index_dim = m.dims
    width = budget + ratio - 1
    keys = _sparse_reads(rows, width, 0)[0]
    read = sum(min(r.context_tokens, r.query_tokens + width - 1) for r in rows)
    scale = ELEMENT_BYTES["fp32"] if m.fmt == "fp8" else 0
    moved = sum_tokens(rows) * 2 * heads * dim * ELEMENT_BYTES[ACT]
    moved += read * 2 * kv_heads * (dim * ELEMENT_BYTES[m.fmt] + scale)
    work = Work({_wider(ACT, m.fmt): 4 * heads * dim * keys}, moved)
    return work + _index_scores(rows, ratio, index_heads, index_dim, m.index)


def _index_keys(m: Module, rows) -> Work:
    """V4.1's index keys: each compressed entry the step completes projected
    from the head dim to the index dim in bf16, and written once at `fmt`.
    Their norm and rotation are left out of this lower bound."""
    index_dim, head_dim, ratio = m.dims
    made = sum(r.context_tokens // ratio - r.cached_tokens // ratio for r in rows)
    return gemm(made, index_dim, head_dim) + elementwise(
        made * index_dim, reads=0, fmt=m.fmt
    )


def _block_keys(n: np.ndarray, top: int, block: int) -> np.ndarray:
    """The keys a query at each position `1..n` attends over its `top`
    selected `block`-token blocks, summed, for each `n`: every key before it
    while it has at most `top` blocks, else `top - 1` whole blocks and its own,
    `(p - 1) % block + 1` keys. Exact where the selection pins each query's
    own block, as MiniMax-M3's does; the least it can attend otherwise."""
    past = np.maximum(n - top * block, 0)  # positions past the first top blocks
    dropped = past + _prefix(np.maximum(past - 1, 0), block)  # blocks not attended
    return n * (n + 1) // 2 - block * dropped


def _block_sparse_attention(m: Module, view: BatchView) -> Work:
    """MiniMax-M3's sparse attention (`SparseMHAPagedAttentionImpl`) over the
    step's rows, a pad row holding no context.

    Its indexer (`minimax_m3_index_topk`, `minimax_m3_index_topk_decode`)
    scores each new query at each index head against every key before it,
    one product of the index dim at the wider of the index query's format and
    the cache's `index`: the prefill scorer casts the query to the cache's
    format, the decode scorer lifts the key to the query's, which is bf16, or
    e4m3 over an fp4 cache. It reads that query once and each request's index
    keys once. A layer that reuses an earlier layer's selection scores none.
    The top-`top` selection runs no product, and the block scores it reads are
    written inside this module, so they count as no traffic: it adds no work.
    The attention (`sparse_pa_per_row`) attends each query over its selected
    blocks (`_block_keys`), two products of the head dim per head and key at
    the wider of Q's format `act` and the KV's `fmt`. The blocks a request
    reads include those its last query selects, whose K and V are counted
    once at each KV head; Q is read at `act`, O written in bf16.

    Under indexer context parallelism over `dims[7]` ranks, a decode row
    (`_cp_index_topk_decode`) scores the group's index heads, every rank's,
    over this rank's one in that many of its context, the mean a lower bound
    on the busiest, then all-to-alls each head's local top `top`, an int64
    key each, to the rank that owns the head (`exchange_candidates`): its
    mailbox and its all-gather move no less. A prefill row scores as it does
    without it, at this rank's own index heads.
    """
    heads, kv_heads, dim, top, block, index_heads, index_dim = m.dims[:7]
    rows = view.requests
    seen = np.array([r.context_tokens for r in rows])
    held = seen - np.array([r.query_tokens for r in rows])
    upto = _block_keys(seen, top, block)
    keys = int((upto - _block_keys(held, top, block)).sum())
    last = int((upto - _block_keys(np.maximum(seen - 1, 0), top, block)).sum())
    tokens = sum_tokens(rows)
    moved = tokens * heads * dim * (ELEMENT_BYTES[m.act] + ELEMENT_BYTES[ACT])
    moved += last * 2 * kv_heads * dim * ELEMENT_BYTES[m.fmt]
    work = Work({_wider(m.act, m.fmt): 4 * heads * dim * keys}, moved)
    if not index_heads:
        return work
    q = "fp8" if m.index == "fp4" else ACT
    rate = _wider(m.index, "fp8" if view.prefill else q)
    cp = m.dims[7] if len(m.dims) > 7 and not view.prefill else 1
    scored = index_heads * cp
    moved = tokens * scored * index_dim * ELEMENT_BYTES[q]
    moved += sum_context(rows) * index_dim * ELEMENT_BYTES[m.index] / cp
    work += Work({rate: 2 * index_heads * index_dim * _pairs(rows)}, moved)
    if cp > 1:
        work += all_to_all(cp, scored * tokens * top * 8)
    return work


def _kpool_index(m: Module, view: BatchView) -> Work:
    """GLM-5-Next's k-pool indexer over the step's rows
    (`sparse_attn_indexer_kpool`): one key a `pool` tokens, pooled from the
    tokens' keys by their gate. Each token's key and pooling gate are read in
    bf16, once, and the pools the step completes written once, at `fmt`.
    It scores its decode rows, and its prefill rows on a sparse prefill
    (`_sparse_prefill` past top k `top`): each such query against every
    pooled key before it, V4's indexer at ratio `pool` (`_index_scores`), at
    `fmt`, its Q read at `fmt` and each request's pooled keys once. A prefill
    run dense scores nothing, as ATOM stages it no index rows. Its top-k over
    the pools, the selection it writes, the partial pool each request keeps
    and the scores' weights are left out of this lower bound."""
    heads, dim, pool, top = m.dims
    rows = view.requests
    made = sum(r.context_tokens // pool - r.cached_tokens // pool for r in rows)
    moved = sum_tokens(rows) * 2 * dim * ELEMENT_BYTES[ACT]
    work = Work({}, moved + made * dim * ELEMENT_BYTES[m.fmt])
    scored = view.decode
    if _sparse_prefill(view.prefill, top):
        scored += view.prefill
    if not scored:
        return work
    queries = Work({}, sum_tokens(scored) * heads * dim * ELEMENT_BYTES[m.fmt])
    return work + queries + _index_scores(scored, pool, heads, dim, m.fmt)


def _block_attention(m: Module, rows) -> Work:
    """DSpark's draft attention: each request's block of queries attends every
    key of the block and the last `window` tokens of its context before it,
    every one where `window` is 0. V4.1's and V4's: Q, O and the block's
    keys are bf16, the context's one entry a token is read once at `fmt`. A standalone
    draft's GQA (`dims` then holds its KV heads): Q read and O written in
    bf16, and K and V of each key it attends, the block's and the context's,
    read once at each KV head at `fmt`."""
    heads, dim, window = m.dims[:3]
    keys = held = 0
    for r in rows:
        context = min(r.cached_tokens, window) if window else r.cached_tokens
        keys += r.query_tokens * (context + r.query_tokens)
        held += context
    q, act = sum_tokens(rows), ELEMENT_BYTES[ACT]
    if len(m.dims) > 3:
        kv_heads = m.dims[3]
        moved = q * 2 * heads * dim * act
        moved += (held + q) * 2 * kv_heads * dim * ELEMENT_BYTES[m.fmt]
    else:
        moved = q * (2 * heads + 1) * dim * act + held * dim * ELEMENT_BYTES[m.fmt]
    return Work({_wider(ACT, m.fmt): 4 * heads * dim * keys}, moved)


def _markov(m: Module, tokens: int) -> Work:
    """DSpark's sampler over this rank's vocabulary shard, once for each of
    the block's positions: each request's Markov bias, the shard of a
    (vocabulary, rank) table times its previous token's row, added to the LM
    head's logits there and reduced to one (max, id) pair the TP group
    gathers, in fp32."""
    vocab, rank, width = m.dims
    rows, act = tokens // width, ELEMENT_BYTES[ACT]
    moved = (vocab * rank + rows * vocab + rows * rank) * act
    pick = rows * 2 * ELEMENT_BYTES["fp32"] * m.ranks
    position = Work({ACT: 2 * rows * vocab * rank}, moved) + allgather(m.ranks, pick)
    return sum([position] * width, Work())


def _finishing(view: BatchView) -> tuple[RequestShape, ...]:
    """The prefill rows of `view` that finish their prompts, as far as a view
    says: none when the step samples nothing, else one with the fewest tokens
    and the shortest context of any row."""
    if not view.produces_output or not view.prefill:
        return ()
    rows = view.prefill
    least = RequestShape(
        min(r.query_tokens for r in rows), min(r.context_tokens for r in rows), False
    )
    return (least,)


def overlap(layers) -> float:
    """The finish time of two micro-batches' layers on one compute and one
    comm stream, in ATOM's issue order.

    Each layer is pairs of seconds, one per micro-batch, on the compute and
    comm streams in turn from compute: for a layer of modules, the compute
    before the MoE exchange, the exchange in, the routed experts, the exchange
    out. Within a layer every segment is issued for both micro-batches before
    the next; a segment starts when its stream is free and its micro-batch's
    previous segment is done.
    """
    free = {"compute": 0.0, "comm": 0.0}
    done = [0.0, 0.0]
    for layer in layers:
        for segment, stream in zip(layer, cycle(("compute", "comm"))):
            for k in 0, 1:
                free[stream] = done[k] = max(free[stream], done[k]) + segment[k]
    return max(free.values())


def micro_batches(view: BatchView) -> tuple[BatchView, BatchView]:
    """A split step's two micro-batches on this rank, each with the group's
    rows of it as `moe_rows`; a ValueError names a split that gives none.

    This rank's pair is its `dp_rank` slot of `tbo_tokens`, or, unstated, the
    one pair that sums to its tokens. The step is cut at the first one's
    token count, a cut request's second part attending the first as history.
    """
    own = sum_tokens(view.requests)
    pairs = list(zip(*view.tbo_tokens))
    if view.dp_rank is not None:
        pairs = pairs[view.dp_rank : view.dp_rank + 1]
    pairs = list(dict.fromkeys(p for p in pairs if sum(p) == own))
    if len(pairs) != 1:
        raise ValueError(
            f"the two-batch-overlap split {view.tbo_tokens} names no single "
            f"pair of micro-batches for this rank's {own} tokens"
        )
    # ponytail: the micro-batches run their real rows; a split decode
    # graph's padding is left out of this lower bound.
    left, halves = pairs[0][0], ([], [])
    for r in view.requests:
        first = min(left, r.query_tokens)
        left -= first
        if first:
            halves[0].append(RequestShape(first, r.cached_tokens + first, r.decode))
        if r.query_tokens > first:
            rest = r.query_tokens - first
            halves[1].append(RequestShape(rest, r.context_tokens, r.decode))
    a, b = (
        BatchView(tuple(h), moe_rows=sum(t)) for h, t in zip(halves, view.tbo_tokens)
    )
    return a, b


def _reads(work: Work) -> dict[str, list[str]]:
    """The spec fields each bound of `work`'s price reads, as `work.bounds` does."""
    compute = [
        f"device.compute.{f}"
        for fmt in work.flops_by_format
        for f in (f"{fmt}_flops", f"derate.{fmt}")
    ]
    link = "interconnect.intra_node."
    comm = ["domain_devices", "topology", "link_bandwidth_bytes_per_s", "derate"]
    return {
        "floor": ["device.kernel_floor_s"],
        "compute": compute,
        "memory": ["device.memory.bandwidth_curve"],
        "comm": [link + f for f in comm + ["link_latency_s"]] if work.comm else [],
    }


class StepRooflineBackend(CostBackend):
    """A step as the sum of one roofline per module.

    `stage_share` is a pipeline stage's (layer, paged layer) share of the
    stack, None for the whole stack; `tp` and `hidden` the TP group a stage
    all-gathers each sharded tensor it receives over, and that tensor's
    elements a row (`all_gather_s`); `buckets` the prefill token-graph
    buckets the run records (Token sharding), which a simulated runner states
    at capture (`NonAllocatingRunner.capture_cudagraph`), none where it runs
    every prefill eagerly."""

    def __init__(
        self,
        machine,
        modules,
        *,
        padded: bool = True,
        stage_share: tuple[float, float] | None = None,
        tp: int = 1,
        hidden: int = 0,
        idle_group: int | None = None,
        buckets: tuple[int, ...] = (),
    ) -> None:
        self.machine = machine
        self.padded = padded
        self.stage_share = stage_share
        self.tp, self.hidden = tp, hidden
        self.buckets = tuple(buckets)
        #: Alone on a P/D producer of a data-parallel group this wide: its
        #: idle group's dummies carry `IDLE_DP_GROUP` (`_idle`).
        self.idle_group = idle_group
        modules = tuple(modules)
        self.unclassified = [m.name for m in modules if m.kind == UNCLASSIFIED]
        classified = [m for m in modules if m.kind != UNCLASSIFIED]
        target = [m for m in classified if not (m.draft or m.passes)]
        # Modules of one shape price alike: count them, price each shape once.
        self.shapes = Counter(dataclasses.replace(m, name="", layer=-1) for m in target)
        self.outside = Counter(
            dataclasses.replace(m, name="") for m in target if m.layer < 0
        )
        self.layered = [m for m in target if m.layer >= 0]
        self.drafted = Counter(
            dataclasses.replace(m, name="", layer=-1)
            for m in classified
            if m.draft or m.passes
        )
        self.count = len(modules)
        self.name = machine.values.get("name", "")
        self.domain = machine.values.get("interconnect.intra_node.domain_devices")
        self._stated_as: dict[str, str] = {}

    @property
    def granularity(self) -> Granularity:
        return Granularity.STEP

    def _stated(self, path: str) -> str:
        """`path` and its origin when it is neither a datasheet's nor probed."""
        if path not in self._stated_as:
            origin = self.machine.origin(path)["origin"]
            spec = f"{path} {origin} in the machine spec {self.name}"
            self._stated_as[path] = "" if origin in ("datasheet", "probed") else spec
        return self._stated_as[path]

    def _unit(self, m: Module, view: BatchView, tokens: int, sampled: int):
        """`m`'s seconds as (exchange before, the rest, exchange after) with
        the notes of the inputs that decided them and its seconds by bound,
        a refusal's text, or None if `m` runs nothing on this step."""
        if m.kind == "moe" and m.dims[6] > 1 and view.moe_rows is None:
            return f"a MoE over {m.dims[6]} data-parallel ranks, and no moe_rows"
        share = _token_share(m, view, tokens, self.buckets)
        if m.kind == "moe":
            pieces = _moe(m, view, tokens, share)
        else:
            pieces = (Work(), _work(m, view, tokens, sampled, share), Work())
            if pieces[1] is None:
                return None
        work = sum(pieces, Work())
        reads = _reads(work)
        missing = [
            p for ps in reads.values() for p in ps if p not in self.machine.values
        ]
        if missing:
            return (
                f"{m.kind} reads {', '.join(dict.fromkeys(missing))}, "
                "which the machine spec does not state"
            )
        # Its own group's, or a data-parallel group's it joins.
        wide = max([m.ranks, *(c.ranks for c in work.comm)])
        if work.comm and wide > self.domain:
            return (
                f"a {m.kind} collective over {wide} ranks leaves the "
                f"scale-up domain of {self.domain} devices"
            )
        p = parts(work, self.machine)
        kernel = max(KERNEL, key=p.get)
        won = [kernel, "comm"] if p[COMM[0]] + p[COMM[1]] else [kernel]
        notes = [s for w in won for f in reads[w] if (s := self._stated(f))]
        if m.fused:
            by = binding(work, self.machine)
            return (0.0, fold_seconds(by.values()), 0.0), notes, by
        comm = [bounds(w, self.machine)["comm"] if w.comm else 0.0 for w in pieces]
        by = {kernel: p[kernel]} | {k: p[k] for k in COMM if p[k]}
        return (comm[0], p[kernel] + comm[1], comm[2]), notes, by

    def _overlapped(self, view: BatchView, refuse, priced, stated) -> str:
        """Price the layers of a split step as two micro-batches on two
        streams into `priced["tbo"]`, or add why not to `refuse`."""
        if any(m.kind == "moe" and m.dims[7] for m in self.layered):
            refuse.append(
                "a two-batch-overlap step on MoRI's split send and receive "
                "(--all2all-backend low-latency): its transfer in flight lies "
                "on no stream"
            )
            return ""
        try:
            views = micro_batches(view)
        except ValueError as exc:
            refuse.append(str(exc))
            return ""
        layers: dict[int, list[list[float]]] = {}
        units: dict = {}
        notes = stated.setdefault("tbo", [])
        for m in self.layered:
            shape = dataclasses.replace(m, name="", layer=-1)
            segments = layers.setdefault(m.layer, [[0.0, 0.0] for _ in range(4)])
            for k, half in enumerate(views):
                if (shape, k) not in units:
                    unit = self._unit(shape, half, sum_tokens(half.requests), 0)
                    units[shape, k] = unit
                    if isinstance(unit, str):
                        refuse.append(unit)
                    elif unit:
                        notes += unit[1]
                unit = units[shape, k]
                if not unit or isinstance(unit, str):
                    continue
                if m.kind == "moe":
                    for s, seconds in zip(segments[1:], unit[0]):
                        s[k] += seconds
                else:
                    segments[0][k] += sum(unit[0])
        priced["tbo"] = [overlap(layers[n] for n in sorted(layers))]
        return " and ".join(str(sum_tokens(v.requests)) for v in views)

    def price(self, batch_view: BatchView) -> StepCost:
        refuse = []
        if batch_view.image_tokens:
            refuse.append(IMAGES)
        if self.unclassified:
            refuse.append("unclassified modules: " + ", ".join(self.unclassified))
        if refuse:
            raise CostRefused(batch_view, [Refusal(SOURCE, r) for r in refuse])
        rows = batch_view.requests
        tokens = sum_tokens(rows)
        decode = batch_view.decode
        if self.padded and batch_view.capture_rung:
            pad = batch_view.capture_rung - len(decode)
            tokens += pad * max(r.query_tokens for r in decode)
        # The rows the LM head runs on: a prefill's last ones, or a decode's
        # every row, its graph's pad rows too.
        sampled = 0
        if batch_view.produces_output is not False:
            sampled = tokens
            if batch_view.prefill:
                sampled = len(batch_view.prefill) + sum_tokens(decode)
        target: tuple[dict, dict, dict] = ({}, {}, {})
        split = batch_view.tbo_tokens is not None
        for m, count in (self.outside if split else self.shapes).items():
            at = self._at(m, batch_view, tokens)
            self._add(m, count, at, sampled, refuse, target)
        if split:
            split = self._overlapped(batch_view, refuse, target[0], target[2])
        drafts: tuple[dict, dict, dict] = ({}, {}, {})
        kv: tuple[dict, dict, dict] = ({}, {}, {})
        samples = bool(decode or batch_view.produces_output)
        idle = self._idle(batch_view)
        drafting = bool(sampled) or batch_view.moe_rows is not None
        for m, count in ({} if idle else self.drafted).items():
            sums = kv if samples and m.draft == CONTEXT else drafts
            if m.passes:
                for own, at, heads, alike in self._serial(m, batch_view, drafting):
                    self._add(own, count * alike, at, heads, refuse, sums)
                continue
            at = self._at(m, batch_view, tokens)
            # Every row of a block samples: a standalone draft's LM head runs
            # on each.
            block = at[1] if at and m.draft > 0 else 0
            self._add(m, count, at, block, refuse, sums)
        if self.drafted and not drafts[0] and not idle:
            # A drafter that only writes its KV (a P/D producer's) still states
            # its draft, at 0 s, on a step whose KV pass is the target's.
            for m in self.drafted:
                drafts[0].setdefault(m.kind, [])
        if refuse:
            reasons = dict.fromkeys(refuse)
            raise CostRefused(batch_view, [Refusal(SOURCE, r) for r in reasons])
        tbo = {"tbo": f"the layers' two micro-batches of {split} tokens overlapped"}
        terms = self._terms(target, "", f"at {tokens} tokens", tbo)
        terms += self._terms(kv, DRAFT_KV, "of the drafter's KV pass")
        draft = self._terms(drafts, DRAFT, "of the drafter")
        return StepCost(terms, idle, draft_terms=draft)

    def _idle(self, view: BatchView) -> tuple[str, ...]:
        """`IDLE_DP_GROUP` for a dummy of an idle group of `idle_group`
        (`cost.idle_group`), set where the run prices its steps by this
        backend alone on a P/D producer, else none. Its target is priced
        here all the same; the treatment lets the host laws'
        `cost.IDLE_GROUP_PERIOD` give the step its whole measured period,
        as under a step linear law."""
        dp = self.idle_group
        return (IDLE_DP_GROUP,) if dp and idle_group(view, dp) else ()

    def _at(self, m: Module, view: BatchView, tokens: int):
        """The batch `m` runs on in this step and its tokens, or None if it
        runs on none: a drafter's block, this rank's share of a split
        prefill's tokens, a replayed prefill's finishing rows, or the step's
        own."""
        if m.pcp > 1 and view.prefill:
            # The step's tokens padded to a multiple of the group, dealt round
            # robin.
            return view, -(-tokens // m.pcp)
        if m.draft > 0:
            rows = view.decode or _finishing(view)
            if not rows:
                return None
            width = m.draft
            block = tuple(
                RequestShape(width, r.context_tokens + width, True) for r in rows
            )
            dp = m.dims[6] if m.kind == "moe" else 1
            if dp > 1 and view.draft_group_bs is not None:
                return _drafter_group(view, block, dp, width), width * len(rows)
            return BatchView(block), width * len(rows)
        grouped = view.tbo_tokens is not None or view.moe_rows is not None
        if not m.replay or view.decode or grouped:
            return view, tokens
        rows = _finishing(view)
        if not rows:
            return None
        tail = min(rows[0].query_tokens, m.replay)
        return BatchView((RequestShape(tail, tail, False),)), tail

    def _serial(self, m: Module, view: BatchView, drafting: bool):
        """A serial drafter's passes on this step, each as the module it runs
        as, the batch `_at` gives, the rows its LM head samples and how many
        passes run alike: the first, and, where the step drafts, each later
        one (`Drafter` above)."""
        rows = view.requests
        own = m
        if m.kind == "lm_head" and len(m.dims) > 2:  # unsharded, as on the first
            own = dataclasses.replace(m, dims=m.dims[:2])
        first = BatchView(rows, moe_rows=view.draft_moe_rows), sum_tokens(rows)
        if not drafting:
            return [(own, first, 0, 1)]
        width = (self.padded and view.draft_bs) or len(rows)
        runs = [(own, first, width, 1)]
        if m.passes > 1:
            gathered = view.draft_rows
            if gathered is None and view.draft_moe_rows is not None:
                # Every rank's later pass, padded alike; read by a MoE alone.
                gathered = m.dims[6] * width if m.kind == "moe" else None
            later = tuple(RequestShape(1, r.context_tokens, True) for r in rows)
            if own is not m and width <= m.dims[3]:
                own = m  # the group shards its argmax
            at = BatchView(later, moe_rows=gathered), width
            runs.append((own, at, width, m.passes - 1))
        return runs

    def _add(self, m: Module, count: int, at, sampled: int, refuse, sums) -> None:
        """Add `count` times `m`'s price on `at` (`_at`) to `sums`, its
        seconds, seconds by bound and notes by kind, or why not to `refuse`. A
        drafter's kind is added at 0 s where it runs nothing."""
        priced, by, stated = sums
        unit = at and self._unit(m, *at, sampled)
        if isinstance(unit, str):
            refuse.append(unit)
            return
        if m.draft or m.passes:
            priced.setdefault(m.kind, [])
        if unit:
            priced.setdefault(m.kind, []).append(sum(unit[0]) * count)
            by.setdefault(m.kind, []).append({k: s * count for k, s in unit[2].items()})
            stated.setdefault(m.kind, []).extend(unit[1])

    def _terms(self, sums, prefix: str, where: str, details=None) -> list[CostTerm]:
        """One term a kind of `sums` (`_add`), named `prefix` then
        ``roofline.<kind>``, its detail the kind's in `details` if any."""
        priced, by, stated = sums
        none = "; no successor: the roofline is the last step-level source"
        terms = []
        for kind, seconds in priced.items():
            note = "; ".join(dict.fromkeys(stated.get(kind, ())))
            method = Method.DECLARED if note else Method.ANALYTICAL
            detail = (details or {}).get(kind) or f"sum over {kind} modules {where}"
            provenance = Provenance(method, detail, SOURCE, note=note and note + none)
            terms.append(
                CostTerm(
                    f"{prefix}roofline.{kind}",
                    fold_seconds(seconds),
                    provenance,
                    by_bound=fold_parts(by.get(kind, ())),
                )
            )
        return terms

    def all_gather_s(self, rows: int) -> float:
        """One all-gather over the TP group of a `rows`-row tensor, as a
        pipeline stage runs on each sharded tensor it receives: its link
        latency and transfer, no kernel."""
        work = allgather(self.tp, rows * self.hidden * ELEMENT_BYTES[ACT])
        return bounds(work, self.machine)["comm"] if work.comm else 0.0

    def describe(self) -> str:
        share = ""
        if self.stage_share is not None:
            share = ", stage share {:g} of layers, {:g} of paged".format(
                *self.stage_share
            )
        return f"step roofline; {self.count} modules{share}"

    def least_output_step_s(self) -> float:
        """The price of its smallest batch that produces output: one prefill
        row of one token, a data-parallel MoE's gather carrying it alone; 0 s
        where it refuses that batch. No output batch prices below it
        (`tests/compass/test_decode_lead_backends.py`), though one can price
        below a smaller one where a layer replays its decoder on the least
        finishing row."""
        moe = any(m.kind == "moe" and m.dims[6] > 1 for m in self.shapes)
        rows = 1 if moe else None
        one = BatchView(
            (RequestShape(1, 1, False),),
            produces_output=True,
            moe_rows=rows,
            moe_tokens=rows,
        )
        try:
            return self.price(one).seconds
        except CostRefused:
            return 0.0


class StepFallbackBackend(CostBackend):
    """`first`, and the roofline for a step `first` refuses."""

    def __init__(self, first: CostBackend, roofline: StepRooflineBackend) -> None:
        if first.granularity is not roofline.granularity:
            raise ValueError(
                f"a {first.granularity.value}-level backend cannot fall back to "
                f"a {roofline.granularity.value}-level one: fallback runs only "
                "inside one granularity"
            )
        self.first = first
        self.roofline = roofline

    @property
    def granularity(self) -> Granularity:
        return self.first.granularity

    @property
    def stage_share(self) -> tuple[float, float] | None:
        """A pipeline stage's share of the stack, the first backend's; None
        where the first prices a whole step."""
        return getattr(self.first, "stage_share", None)

    @property
    def stage(self) -> tuple[int, int] | None:
        """The pipeline stage the first backend prices, its rank and the
        pipeline's width; None where the first states none."""
        return getattr(self.first, "stage", None)

    def all_gather_s(self, rows: int) -> float:
        """A pipeline stage's all-gather of a sharded tensor, priced by the
        first backend, or by the roofline where the first prices none."""
        return getattr(self.first, "all_gather_s", self.roofline.all_gather_s)(rows)

    def price(self, batch_view: BatchView) -> StepCost:
        """The first backend's step, or the roofline's with the first's
        declines stated on each of its terms that carries seconds. The roofline
        prices some parts at 0 s, such as a drafter's on a step it runs nothing
        on, and a decline stated on a 0-second term reads as a refusal priced at
        nothing (`CostTerm`); a step whose every term is 0 s still raises so."""
        try:
            return self.first.price(batch_view)
        except CostRefused as refused:
            declined, cost = refused.declined, self.roofline.price(batch_view)
        carries = any(t.seconds > 0 for t in (*cost.terms, *cost.draft_terms))

        def stated(term: CostTerm) -> CostTerm:
            if carries and term.seconds <= 0:
                return term
            provenance = dataclasses.replace(term.provenance, refusals=declined)
            return dataclasses.replace(term, provenance=provenance)

        return StepCost(
            [stated(t) for t in cost.terms],
            draft_terms=[stated(t) for t in cost.draft_terms],
        )

    def describe(self) -> str:
        return f"{self.first.describe()}; below it, {self.roofline.describe()}"

    def least_output_step_s(self) -> float:
        """The lesser of its two backends': either may price a step."""
        return min(
            self.first.least_output_step_s(), self.roofline.least_output_step_s()
        )
