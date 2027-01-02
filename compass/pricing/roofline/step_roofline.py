# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""The step roofline.

`StepRooflineBackend` prices a step from `Module`s, plain descriptors of one
rank's modules that `compass.engines.atom.run.modules.walk` reads off the meta build.
Each module's work comes from its per-rank shapes and the batch (`work`), and
the module costs one roofline, `max(kernels t0, F / peak, M / BW(M))`, plus the
collective it joins; a module whose collective runs inside its own kernel
(`fused`) takes the collective inside that max instead. The step is the sum
over modules, device busy time only: host time is the runner's host
recurrence, which composes it with this price. Nothing is fitted.

Rows. A module that runs per token runs at the rows the step's replayed graph
pads to, `BatchView.graph_rows` rows of the decode rows' query length or
`BatchView.graph_tokens` where it replays a prefill's, or at those an eager decode
does: `BatchView.target_bs` requests, or its own with `rectangular`, of the longest
one's query length (`_eager`); where the view states a decode's (`BatchView.decode_tokens`),
at those on either. It runs at the real rows when built with
`padded=False` (the run file's ``padding: none``), or on a decode DeepSeek-V4's
Mono serves, whose pad rows run the head's modules alone.
Attention, a `kv_write` and a recurrence run over the real rows, a pad row holding no
context and no state. The LM head
runs on each prefill row's last token (`ParallelLMHead.forward` cuts to
them) and on every row of a decode, its pad rows too, which the runner
hands it (`running_tokens`), unless the step runs its head outside the graph
(`BatchView.lm_head_unpadded`); on none of a step that produces no output. A
target LM head at TP 1 that its data-parallel group shards (`lm_head`'s group
width) does so on a decode every rank of the group runs, none prefilling
(`ParallelLMHead._can_use_dp_sharded_head`): it gathers every rank's rows,
this rank's times the group's width, multiplies them by its vocabulary shard
and exchanges the logits, all-to-all or all-gathered (`_dp_sharded_logits`);
on a step some rank prefills it runs the whole vocabulary on its own rows. The
modules the model's `compute_logits` runs before it (`Module.logits`: V4's
`hc_head`, which reduces the residual copies, and V4's and V4.1's final
norm) run on every row of a step whose LM head samples, on none of another.
Output logprobs (`BatchView.logprobs`) follow a target LM head as kernels of
their own, one a pass over the whole vocabulary of each row they are computed
for, and one the top-k; the few elements a row a pass gathers or writes beside
them are left out, a lower bound.
Routed experts run on the real rows among those the data-parallel group's
gather carries (`moe_routed_rows`, `moe_tokens`), on one rank on the step's own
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

A prefill that replays its decoder runs a module with a `replay` on each
request that finishes its prompt, on its last `replay` rows, which attend
only each other as their window and the compressed entries of its whole
context; on none when the step samples nothing. A view
does not say which rows finish, so one is counted, the least of every row's:
a lower bound. Under data-parallel attention a rank replays so too
(`bounded_replay.decoder_stages`), its MoE gathering those rows, the least a
gather carries. A rank that finishes none, a dummy or not, runs them on a tail
of padding, as many rows, which routes to no expert, beside a peer that finishes
one (`BatchView.group_tail`) or decodes (`group_decodes`). A step with decode rows
or a split replays nothing, but a decoding rank's MoE there gathers its peers' tails
(`_beside_tails`). `Module.runs` says what runs on padding: that tail, or a
dummy's own row, which a token graph replays where the view states its `graph_tokens`.

Drafter. A module with a `draft` width is a block drafter's: after the
target, it runs once for each request that samples, on that many tokens:
every decode row, or on a prefill one finishing row, counted as above. Each
of a block's rows samples, so an `lm_head` there runs on every one. One
whose `draft` is `CONTEXT` runs on the target's rows, writing the drafter's
KV, but on no dummy and no pad of a prefill's graph, nor of a decode's where
its `runs` leaves them out, V4.1's in ATOM's own modules, and replays as the
target's modules do, or on the last `most` rows of each request, and of its
rows before each checkpoint the forward writes, where it has a `most`. On a
step that samples, a decode step or a prefill that produces output, that pass
runs before `forward_done_event`, inside the target's time.

A module with `passes` is a serial drafter's (MTP or Eagle3), which runs once
for each draft token, or with `passes` 1, once before them (Eagle3's `fc`,
in its first pass). Its first pass runs the step's own rows, unpadded, its MoE
gathering `draft_moe_routed_rows`; on a step that samples nothing that pass alone
runs, writing the drafter's KV. On a step that drafts, one that samples or,
under a data-parallel group, a middle chunk, whose propose runs for the
group's collectives, its LM head samples a row a request in every pass, and
each later pass runs a row a request at its context: at `draft_bs` rows, the
step's `running_bs`, where the view states it, its MoE gathering every
rank's `draft_bs`, or `draft_rows` where a record states those. A module
with `head` (V4's head input, its `hc_head` and `norm`) runs on the rows the
LM head samples alone, and so does the MLP half of the layer Qwen3.8's Mono
wraps on a verify's first pass (`MonoDraftModel.forward_with_head`). Every
pass prices among the step's `draft_terms`. Its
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

Two-batch overlap. A step the data-parallel group split (`BatchView.micro_batch_tokens`) runs
this rank's tokens as two micro-batches, cut as `micro_batches` cuts them,
a cut request's second part attending the first as history. Each layer's
modules are priced per micro-batch and laid on one compute and one comm
stream in ATOM's order (`overlap`), the MoE exchanges and, on one data-parallel
rank, the TP all-reduces on the latter; the finish time is the `roofline.tbo`
term. The embedding and a final norm the forward runs are in each half too; what runs on
both joined, as the LM head and a norm of `compute_logits`, is priced once on the whole step.

Terms. One per module kind, `roofline.<kind>`, and on a decode ATOM's Mono serves one per
kind of its kernels (`_kernels`): Kimi-K3's `roofline.mono_k1` and `roofline.mono_k2`,
DeepSeek-V4's those or `roofline.mono_layer`,
GLM-5.2's and Qwen3.8's `roofline.mono_layer`, DeepSeek-V4.1's all three, and its
`roofline.mono_compress` and `roofline.mono_engram`; its DSpark draft's passes the
first three and `roofline.mono_head`, its draft-KV pass `roofline.mono_context`;
MiniMax-M3's `roofline.mono_layer`, `roofline.mono_pre` and `roofline.mono_post`. A term is `declared`, its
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
data-parallel MoE step with no `moe_routed_rows`; a step with a collective wider than
the scale-up domain; a split step whose counts name no
single pair for this rank, or whose MoE runs MoRI's split send and receive,
whose overlap no stream carries.
"""

from __future__ import annotations

import dataclasses
import functools
from collections import Counter
from math import comb

from compass.cost.base import CostBackend, Granularity
from compass.cost.cost import (
    IDLE_DP_GROUP,
    CostTerm,
    StepCost,
    fold_parts,
    fold_seconds,
    idle_group,
)
from compass.cost.fallback import (
    StepFallbackBackend,  # noqa: F401  # callers import it from here too
)
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostRefused
from compass.cost.shape import (
    IMAGES,
    BatchView,
    Logprobs,
    RequestShape,
    sum_tokens,
)
from compass.cost.work import (
    ACT,
    ANY,
    COMM,
    CONTEXT,
    ELEMENT_BYTES,
    KERNEL,
    UNCLASSIFIED,
    UNPLACED,
    Module,
    Work,
    _block_keys,  # noqa: F401  # callers import it from here too
    _reads,
    _work,
    activated_experts,
    all_to_all,
    allgather,
    allreduce,
    binding,
    bounds,
    grouped_gemm,
    held_bytes,
    max_rank_load,
    micro_batches,
    overlap,
    parts,
    reduce_scatter,
    routing_rows,
)

SOURCE = "step-roofline"
#: Stated on a decode ATOM's Mono would serve, priced without its kernels.
UNREAD = ", module by module: Mono's kernels do not import here"
DRAFT = "draft "
DRAFT_KV = "draft_kv "


def _step(view: BatchView, tokens: int) -> tuple[float, int] | None:
    """A decode's requests, pad rows too, and the tokens each runs, or, not all alike or
    not on as many, its rows and 0; None on another step."""
    each = {r.query_tokens for r in view.requests}
    if view.prefill or not each:
        return None
    if len(each) > 1 or tokens == view.decode_tokens:
        return tokens, 0
    return tokens / min(each), min(each)


def _serves(m: Module, step: tuple[float, int], peer: bool) -> bool:
    """Whether `m`'s `steps` name `step`, beside a rank that prefills by its rows."""
    return ((step[0] * (step[1] or 1),) if peer else step) in m.steps


def _kernel(m: Module, step: tuple[float, int] | None, peer=False) -> str | None:
    """The kernel Mono runs `m` in on `step`, None where alone, "" if unread;
    `peer`, whether another rank prefills, which an `ANY` module's mono refuses."""
    if step is None or peer and m.steps == ANY:
        return None
    if m.steps != ANY and not (_serves(m, step, peer) if m.steps else step[1]):
        return None
    rows = step[0] * (step[1] or 1)
    return next((name for most, name in m.mono if rows <= most), None)


def _launch(kernel: str, run) -> Module:
    """`run`, the modules one `kernel` runs, as one module of its name, `fused`: every
    collective of a module Mono places runs in its kernel."""
    kind, draft = kernel.split(".")[0], run[0].draft
    return Module("", kind, parts=tuple(run), fused=True, draft=draft)


def _drafter_group(view: BatchView, block, dp: int, width: int) -> BatchView:
    """A block drafter's pass over a data-parallel group of `dp` ranks: each
    rank runs `draft_group_bs` blocks of `width`, so the MoE gather carries
    that many rows from every rank. Where every rank decodes, the blocks of
    the group's decode rows are real, as many as the view states at the fewest
    (`draft_blocks`), or on an older record's, `moe_tokens` over this rank's longest
    query a row, or over the group's where the view states its rows; where a rank
    prefills their count is not known here and every gathered row is taken to
    route."""
    real = None
    if view.moe_tokens is not None and view.decode and not view.group_prefills:
        most = max(r.query_tokens for r in view.decode)
        blocks = view.moe_tokens // most
        if view.decode_tokens:
            most = max(most, view.decode_tokens // view.draft_group_bs)
            blocks = -(-view.moe_tokens // most)
        real = (view.draft_blocks or blocks) * width
    gathered = dp * view.draft_group_bs * width
    return BatchView(block, moe_routed_rows=gathered, moe_tokens=real)


def _beside_tails(view: BatchView, tokens: int, tail: int, dp: int) -> BatchView:
    """A decoding rank's batch in a replayed MoE beside a peer that prefills: its own
    `tokens` rows and the fewest its peers can send. The one that prefills sends `tail`
    rows at least; each other, which may decode, its own rows or `tail`, the fewer, and
    one row where the view states none. Of all those rows only one is known to be real,
    where some rank finishes a prompt."""
    each = tokens if tokens == view.graph_tokens else 1
    rows = view.group_rows or [each] * dp
    peers = [min(n, tail) for k, n in enumerate(rows) if k != (view.dp_rank or 0)]
    sent = tokens + tail + sum(sorted(peers)[:-1])
    real = sum_tokens(view.requests) + view.group_tail
    return dataclasses.replace(
        view, moe_routed_rows=sent, moe_tokens=real, group_dummies=0
    )


def _run_order(modules, alone: bool) -> list[Module]:
    """`modules`, in the walk's order, in a split step's run order: a layer's MoE exchange
    last. `alone`, on one data-parallel rank, whose TP all-reduces part a layer too, each
    block's reducing module runs last in it, and the layer's own norms, which the walk
    reads past its blocks, and residual mixes, which it reads ahead of them by the layer's
    one name, each before its block."""
    seen: dict = {}

    def place(m: Module) -> tuple:
        reduces = alone and m.kind == "gemm" and m.ranks > 1 and not m.gathers
        last = m.kind == "moe" or reduces
        path = m.name.partition(f".{m.layer}.")[2].split(".")
        mix = m.kind == "mhc"
        if not alone or path == [""] and not mix:
            return m.layer, 0, False, last
        inner = not mix and (m.kind != "norm" or len(path) > 1)
        blocks = seen.setdefault((m.layer, inner), {})
        block = blocks.setdefault(len(blocks) if mix else path[0], len(blocks) + 1)
        return m.layer, block, inner, last

    return sorted(modules, key=place)


def _moe(m: Module, view: BatchView, tokens: int, inside=False) -> tuple[Work, ...]:
    """The exchange before the routed experts, the experts, and the exchange
    after, routing uniform and independent.

    The experts run on the rows that route (`routing_rows`), or under expert
    parallelism on the busiest rank's expected share: `kernels` that read
    each expert a row reaches once, weights and scales, and its routes' share
    of the rows' input, output, top-k ids and weights; what one leaves the
    next, as the gate-up output, is left out. `inside` a kernel that also
    routes them and sums their output, it reads the weights and scales alone.
    On one data-parallel rank the output is all-reduced over the module's
    `ranks`, 1 where its block leaves that to the next norm. Over a group,
    each row, routed on the rank that holds it, is gathered in `wire`'s first
    format with its top-k weights and ids (`dp_gather_routed_rows`), a
    quantized wire's scales left out, a lower bound, and the output is
    scattered back in bf16; under expert parallelism MoRI sends each of this
    rank's real tokens once to every rank holding one of its experts, and
    back: a pad row routes to no expert, so it goes to no rank. Merged over a
    prefill context-parallel group, on a split prefill the experts run on the
    group's rows, each rank's `tokens` rows gathered in bf16 with their top-k
    weights and ids, and the output is reduce-scattered back; on any other
    step they run on the step's rows and the output is all-reduced over the
    group. The all-reduce over `ranks` follows.
    """
    experts, local, k, inter, hidden, ranks, dp, _, held = m.dims[:9]
    shared = m.dims[9] if len(m.dims) > 9 else 0
    width = m.pcp if m.merged and view.prefill else 1
    rows, act = view.moe_routed_rows if dp > 1 else tokens * width, ELEMENT_BYTES[ACT]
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
    row = 0 if inside else hidden * (ELEMENT_BYTES[m.wire[0]] + act) + ids
    work = Work(flops.flops_by_format, groups * held + routed / k * row)
    if dp == 1:
        out = allreduce(m.ranks, tokens * hidden * act)
        if width > 1:
            gather = allgather(width, rows * (hidden * act + ids))
            return gather, work, reduce_scatter(width, rows * hidden * act) + out
        if m.merged:
            out = allreduce(m.pcp, tokens * hidden * act) + out
        return Work(), work, out
    if local == experts:
        # Every rank sends its graph's rows, pads too; `_beside_tails` counted a
        # `replay` layer's.
        if tokens == view.graph_tokens and not m.replay:
            rows = dp * tokens
        gather = allgather(dp, rows * (hidden * ELEMENT_BYTES[m.wire[0]] + ids))
        return gather, work, reduce_scatter(dp, rows * hidden * act)
    padding = m.replay and view.dp_dummy and view.prefill
    own = 0 if padding else sum_tokens(view.requests)
    sent = own * hidden * ranks * (1 - comb(experts - local, k) / comb(experts, k))
    dispatch = all_to_all(ranks, sent * ELEMENT_BYTES[m.wire[0]])
    return dispatch, work, all_to_all(ranks, sent * ELEMENT_BYTES[m.wire[1]])


def _traffic(m: Module, view: BatchView, tokens: int, sampled: int) -> float:
    """The bytes `m`, a Mono kernel of several modules, moves on `tokens` rows: what each
    module holds, and the hidden state read once and written once. A row of it is a
    hyper-connection's streams, or the widest a linear of the kernel reads, each kernel
    projecting the state itself. The blocks a residual attention mixes are rows too, read
    once where a kernel runs two. V4.1's last MoE output, which its next kernel adds, is
    left out, a lower bound."""
    moved, kinds = 0, {p.kind for p in m.parts}
    for p in m.parts:
        if p.kind == "moe":
            rows = sampled if p.head else tokens
            moved += sum(_moe(p, view, rows, inside=True), Work()).bytes
        else:
            moved += held_bytes(p, view, tokens, sampled)
        if p.kind == "sparse_attention" and "window_write" in kinds:
            # The window it reads holds the rows this kernel stores.
            moved -= sum_tokens(view.requests) * p.dims[1] * ELEMENT_BYTES[p.fmt]
    streams = [p.dims[0] * p.dims[1] for p in m.parts if p.kind == "mhc"]
    linears = [p.dims[1] for p in m.parts if p.kind in ("gemm", "lm_head")]
    width = max(streams or linears)
    # Check a newly placed kernel against its arguments: no branch here refuses it.
    ends = 2
    # It writes KV alone, or ids.
    if m.kind in ("mono_compress", "mono_head", "mono_context"):
        ends = 1
    # MiniMax-M3 and Kimi-K3 hand a layer's output on beside the residual, not added:
    # a row more for the kernel that opens a layer, and for the one that closes it.
    elif "block_sparse_attention" in kinds:
        ends = 4
    elif not streams and m.kind != "mono_layer":
        ends = 3
    ends += max((p.mixed[0] for p in m.parts if p.mixed), default=0)
    return moved + tokens * ends * width * ELEMENT_BYTES[ACT]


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


def _logprobs(head: Module, logprobs: Logprobs) -> list[Module]:
    """The kernels of `logprobs`, over the whole vocabulary `head` gathers."""
    vocab = head.dims[0] * head.ranks
    kernels = [(fmt, (vocab, *moves, 0)) for fmt, *moves in logprobs.passes]
    if logprobs.top:
        top = vocab if logprobs.top < 0 else min(logprobs.top, vocab)
        kernels.append((logprobs.passes[-1][0], (vocab, 1, 0, top)))
    return [Module("", "logprobs", dims, fmt) for fmt, dims in kernels]


class StepRooflineBackend(CostBackend):
    """A step as the sum of one roofline per module.

    `stage_share` is a pipeline stage's (layer, paged layer) share of the
    stack, None for the whole stack; `tp` and `hidden` the TP group a stage
    all-gathers each sharded tensor it receives over, and that tensor's
    elements a row (`all_gather_s`). `rectangular` is `Deployment`'s."""

    def __init__(
        self,
        machine,
        modules,
        *,
        padded: bool = True,
        rectangular: bool = False,
        stage_share: tuple[float, float] | None = None,
        tp: int = 1,
        hidden: int = 0,
        idle_group: int | None = None,
    ) -> None:
        self.machine = machine
        self.padded, self.rectangular = padded, rectangular
        self.stage_share = stage_share
        self.tp, self.hidden = tp, hidden
        #: Alone on a P/D producer of a data-parallel group this wide: its
        #: idle group's dummies carry `IDLE_DP_GROUP` (`_idle`).
        self.idle_group = idle_group
        modules = tuple(modules)
        self.unclassified = [m.name for m in modules if m.kind == UNCLASSIFIED]
        classified = [m for m in modules if m.kind != UNCLASSIFIED]
        target = [m for m in classified if not (m.draft or m.passes)]
        # Modules of one shape price alike: count them, price each shape once.
        plain = {"name": "", "layer": -1, **UNPLACED}
        self.shapes = Counter(dataclasses.replace(m, **plain) for m in target)
        #: Where Mono serves a decode, the target's modules, and by `_step` the
        #: kernels it runs them in (`_kernels`).
        self.mono = [(m, dataclasses.replace(m, **plain)) for m in target]
        self.mono = self.mono if any(m.mono for m in target) else []
        self.live = any(m.live for m in target)
        self.full = {step for m in target if m.full for step in m.steps}
        self.exact = any(m.exact for m in target)
        self.served: dict[tuple, tuple[Counter, str]] = {}
        # Each half of a split step also runs the embedding, and a forward's final norm after
        # its last exchange.
        ends = {"embedding": 0, "norm": 1 + max((m.layer for m in target), default=-1)}
        for i, m in enumerate(target):
            if m.layer < 0 and not m.logits:
                target[i] = dataclasses.replace(m, layer=ends.get(m.kind, -1))
        self.outside = Counter(
            dataclasses.replace(m, name="") for m in target if m.layer < 0
        )
        self.layered = [m for m in target if m.layer >= 0]
        self.drafted = Counter(
            dataclasses.replace(m, name="", layer=-1)
            for m in classified
            if m.draft or m.passes
        )
        blocks = [m for m in classified if m.draft]
        self.blocks = [(m, dataclasses.replace(m, **plain)) for m in blocks]
        self.blocks = self.blocks if any(m.mono for m in blocks) else []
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

    def _unit(self, m: Module, view: BatchView, tokens: int, sampled: int, alone=False):
        """`m`'s seconds as (exchange before, the rest, exchange after) with
        the notes of the inputs that decided them and its seconds by bound,
        a refusal's text, or None if `m` runs nothing on this step. In a micro-batch
        `alone` on its data-parallel group a product's TP all-reduce is the exchange
        after it, and a fused norm's, a launch of its own there, the one before."""
        dp = max((p.dims[6] for p in m.parts or (m,) if p.kind == "moe"), default=1)
        if dp > 1 and view.moe_routed_rows is None:
            return f"a MoE over {dp} data-parallel ranks, and no moe_rows"
        if m.parts:
            works = [
                (
                    sum(_moe(p, view, sampled if p.head else tokens), Work())
                    if p.kind == "moe"
                    else _work(p, view, tokens, sampled) or Work()
                )
                for p in m.parts
            ]
            one = dataclasses.replace(sum(works, Work()), launches=0)
            if len(works) > 1:
                moved = _traffic(m, view, tokens, sampled)
                one = dataclasses.replace(one, bytes=moved)
            pieces = (Work(), one, Work())
        elif m.kind == "moe":
            pieces = _moe(m, view, sampled if m.head else tokens)
        else:
            pieces = (Work(), _work(m, view, tokens, sampled), Work())
            if pieces[1] is None:
                return None
        apart = alone and (m.fused or m.kind == "gemm" and not m.gathers)
        if apart:
            own = dataclasses.replace(pieces[1], comm=())
            reduce = Work(comm=pieces[1].comm)
            pieces = (reduce, own, Work()) if m.fused else (Work(), own, reduce)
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
        rows = sampled if m.head else tokens
        p["floor"] *= m.kernels if m.lone is None or rows != 1 else m.lone
        kernel = max(KERNEL, key=p.get)
        won = [kernel, "comm"] if p[COMM[0]] + p[COMM[1]] else [kernel]
        notes = [s for w in won for f in reads[w] if (s := self._stated(f))]
        if m.fused and not apart:
            by = binding(work, self.machine)
            return (0.0, fold_seconds(by.values()), 0.0), notes, by
        comm = [bounds(w, self.machine)["comm"] if w.comm else 0.0 for w in pieces]
        by = {kernel: p[kernel]} | {k: p[k] for k in COMM if p[k]}
        return (comm[0], p[kernel] + comm[1], comm[2]), notes, by

    def _kernels(
        self, held, shapes: Counter, step, peer=False, wrote=None
    ) -> tuple[Counter, str]:
        """`shapes`, the target's modules or the drafter's; on a `step` Mono serves
        some of `held`, the same modules, on, those one of its kernels runs are one
        module of its name, priced on their summed work but its own `_traffic`: a
        bandwidth curve's times hold a launch each, so dropping their floors alone would
        keep them. And what the price says where Mono's kernels do not import. A drafter's
        KV pass runs on `wrote`, the target's step."""
        if not held or step is None:
            return shapes, ""
        key = held is self.blocks, step, peer, wrote
        if key not in self.served:
            kernels, alone, said = {}, Counter(), ""
            for placed, m in held:
                on = wrote if m.draft == CONTEXT else step
                if placed.other and not _serves(placed, on, peer):
                    placed = placed.other
                at = _kernel(placed, on, peer)
                if at == m.kind:
                    lone = dataclasses.replace(m, ranks=1, fused=False)
                    alone.update(placed.apart or (lone,))
                    continue
                if at and placed.apart:
                    own = (a for a in placed.apart if not a.mono or _kernel(a, step))
                    alone.update(own)
                elif not at or placed.again:
                    alone[m] += 1
                    said = UNREAD if at == "" else said
                if at and placed.again:  # on the input reduced before it
                    dims = placed.again + tuple(map(abs, m.dims[len(placed.again) :]))
                    m = dataclasses.replace(m, dims=dims, ranks=1, fused=False)
                elif at and placed.mono_dims:
                    m = dataclasses.replace(m, dims=placed.mono_dims)
                if at:
                    # No launch quantizes it for the kernel.
                    m = dataclasses.replace(m, mono_fp8=placed.mono_fp8, quantized=())
                    kernels.setdefault(at, []).append(m)
            for at, run in kernels.items():
                alone[_launch(at, run)] += 1
            self.served[key] = alone, said
        return self.served[key]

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
        # Each stream's seconds in turn from compute, a pair a segment: ATOM's halves take
        # turns at an exchange alone.
        run = [[0.0, 0.0]]
        units: dict = {}
        notes = stated.setdefault("tbo", [])
        alone = len(view.micro_batch_tokens[0]) == 1
        for m in _run_order(self.layered, alone):
            shape = dataclasses.replace(m, name="", layer=-1, replay=0)
            if not self._at(shape, view, 0):
                continue
            pieces = []
            for k, half in enumerate(views):
                if (shape, k) not in units:
                    tokens = sum_tokens(half.requests)
                    unit = self._unit(shape, half, tokens, 0, alone)
                    if isinstance(unit, str):
                        refuse.append(unit)
                        unit = None
                    elif unit:
                        notes += unit[1]
                    units[shape, k] = unit[0] if unit else (0.0, 0.0, 0.0)
                pieces.append(units[shape, k])
            before, own, after = map(list, zip(*pieces))
            run += [before, [0.0, 0.0]] if any(before) else []
            run[-1] = [a + b for a, b in zip(run[-1], own)]
            run += [after, [0.0, 0.0]] if any(after) else []
        priced["tbo"] = [overlap([run])]
        return " and ".join(str(sum_tokens(v.requests)) for v in views)

    def price(self, batch_view: BatchView) -> StepCost:
        refuse = []
        if batch_view.image_tokens:
            refuse.append(IMAGES)
        if self.unclassified:
            refuse.append("unclassified modules: " + ", ".join(self.unclassified))
        if refuse:
            raise CostRefused(batch_view, [Refusal(SOURCE, r) for r in refuse])
        batch_view, tokens = self._eager(batch_view)
        rows, decode = batch_view.requests, batch_view.decode
        if self.padded and batch_view.graph_rows:
            pad = batch_view.graph_rows - len(decode)
            tokens += pad * max(r.query_tokens for r in decode)
        if self.padded:
            tokens = batch_view.graph_tokens or batch_view.decode_tokens or tokens
        # The rows the LM head runs on: a prefill's last ones, or a decode's
        # every row, its pad rows too unless the head runs outside its graph.
        sampled = 0
        if batch_view.produces_output is not False:
            sampled = tokens
            if batch_view.prefill or batch_view.lm_head_unpadded:
                sampled = len(batch_view.prefill) + sum_tokens(decode)
        target: tuple[dict, dict, dict] = ({}, {}, {})
        split = batch_view.micro_batch_tokens is not None
        # The step's own tokens, where Mono serves it on those alone (`live`).
        ran = sum_tokens(rows) if self.live else tokens
        step, peer = _step(batch_view, ran), batch_view.group_prefills
        eager_pad = not batch_view.graph_rows and ran > sum_tokens(rows)
        if self.live and batch_view.samples or self.exact and eager_pad:
            step = None
        whole, said = self._kernels(self.mono, self.shapes, step, peer)
        ran = ran if any(m.parts for m in whole) else tokens
        for m, count in (self.outside if split else whole).items():
            at = self._at(m, batch_view, tokens if m.logits else ran)
            self._add(m, count, at, sampled, refuse, target)
        logprobs = batch_view.logprobs
        head = next((m for m in self.shapes if m.kind == "lm_head"), None)
        if logprobs and head:
            for m in _logprobs(head, logprobs):
                self._add(m, 1, (batch_view, tokens), logprobs.rows, refuse, target)
        if split:
            split = self._overlapped(batch_view, refuse, target[0], target[2])
        drafts: tuple[dict, dict, dict] = ({}, {}, {})
        kv: tuple[dict, dict, dict] = ({}, {}, {})
        samples = bool(decode or batch_view.produces_output)
        idle = self._idle(batch_view)
        drafting = bool(sampled) or batch_view.moe_routed_rows is not None
        held: dict[tuple, list] = {}  # by pass, what one kernel of a drafter runs
        wrote, step = step, None
        if self.blocks and (decode or _finishing(batch_view)):
            step = self._draft_bs(batch_view), max(m.draft for m, _ in self.blocks)
        drafted, _ = self._kernels(self.blocks, self.drafted, step, peer, wrote)
        for m, count in ({} if idle else drafted).items():
            sums = kv if samples and m.draft == CONTEXT else drafts
            if m.passes:
                for own, at, heads, alike in self._serial(m, batch_view, drafting):
                    if k := _kernel(own, _step(*at)):
                        held.setdefault((k, at, heads, alike), []).extend([own] * count)
                        for apart in own.apart:
                            self._add(apart, count * alike, at, heads, refuse, sums)
                    else:
                        self._add(own, count * alike, at, heads, refuse, sums)
                continue
            # A prefill graph's pad rows are cut before the drafter's KV pass.
            cut = batch_view.graph_tokens or not m.runs[1]
            at = self._at(m, batch_view, sum_tokens(rows) if cut else tokens)
            if m.draft == CONTEXT and batch_view.dp_dummy:
                at = None  # ATOM writes no context after a dummy
            # Every row of a block samples: a standalone draft's LM head runs
            # on each.
            block = at[1] if at and m.draft > 0 else 0
            self._add(m, count, at, block, refuse, sums)
        for (kernel, at, heads, alike), run in held.items():
            self._add(_launch(kernel, run), alike, at, heads, refuse, drafts)
        if self.drafted and not drafts[0] and not idle:
            # A drafter that only writes its KV (a P/D producer's) still states
            # its draft, at 0 s, on a step whose KV pass is the target's.
            for m in self.drafted:
                drafts[0].setdefault(m.kind, [])
        if refuse:
            reasons = dict.fromkeys(refuse)
            raise CostRefused(batch_view, [Refusal(SOURCE, r) for r in reasons])
        details = {
            "tbo": f"the layers' two micro-batches of {split} tokens overlapped",
            "logprobs": f"output logprobs of {logprobs and logprobs.rows} rows",
        }
        terms = self._terms(target, "", f"at {ran} tokens{said}", details)
        terms += self._terms(kv, DRAFT_KV, "of the drafter's KV pass")
        draft = self._terms(drafts, DRAFT, "of the drafter")
        return StepCost(terms, idle, draft_terms=draft)

    def _eager(self, view: BatchView) -> tuple[BatchView, int]:
        """`view`, its last request whole where a kernel runs it so (`Module.full`),
        and its rows, an eager decode's pad rows among them, a graph's not."""
        rows, own = view.requests, sum_tokens(view.requests)
        bs = view.target_bs or (self.rectangular and len(rows))
        apart = view.prefill or view.group_prefills or view.graph_rows
        if not (self.padded and bs) or apart:
            return view, own
        *earlier, last = rows
        most = max(r.query_tokens for r in rows)
        if (bs, most) in self.full:
            if any(r.query_tokens < most for r in earlier):
                return view, own  # refused by ATOM, so left at its own rows
            context = last.context_tokens + most - last.query_tokens
            last = RequestShape(most, context, True)
            requests = (*earlier, last)
            view = dataclasses.replace(view, requests=requests, decode_tokens=None)
        return view, bs * most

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
        prefill's tokens, a replayed prefill's finishing rows or padding, or the
        step's own, where `m.runs` on them, or with an `m.most` the last of each
        request's and of those before each checkpoint it writes, which
        `pick_rows` alone skips where that is all."""
        if m.most:
            saves = view.checkpoint_offsets
            ends = [r.query_tokens for r in view.requests] + [n for _, n in saves]
            if len(ends) > len(view.requests) or max(ends) > m.most:
                kept = [min(n, m.most) for n in ends]
                rows = tuple(RequestShape(n, n, False) for n in kept)
                return BatchView(rows, checkpoint_offsets=saves), sum(kept)
            if m.kind == "pick_rows":
                return None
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
            dp = max(p.dims[6] if p.kind == "moe" else 1 for p in m.parts or (m,))
            if dp > 1 and view.draft_group_bs is not None:
                return _drafter_group(view, block, dp, width), width * len(rows)
            # An MLA draft's merge takes one kernel where its batch fits.
            fits = self._draft_bs(view) * width <= m.mailbox
            graph = len(rows) if fits else None
            return BatchView(block, graph_rows=graph), width * len(rows)
        if view.decode or view.micro_batch_tokens is not None:
            # Under expert parallelism a rank sends its own real rows alone.
            gathers = m.kind == "moe" and m.dims[0] == m.dims[1]
            if gathers and m.replay and view.group_prefills:
                view = _beside_tails(view, tokens, m.replay, m.dims[6])
            # A split step replays no token graph.
            runs = view.dp_dummy and m.runs[3 if view.decode else 2 :] or m.runs
            return (view, tokens) if runs[0] else None
        rows = () if view.dp_dummy else _finishing(view)
        if not m.replay:
            runs = m.runs[(1 if view.graph_tokens else 2) if view.dp_dummy else 0]
            return (view, tokens) if runs else None
        if not rows:
            if m.draft or not m.runs[2] or not (view.group_tail or view.group_decodes):
                return None
            # Its peer runs one real row at least.
            moe = view.moe_routed_rows is not None
            gather = {"moe_routed_rows": m.replay, "moe_tokens": 1} if moe else {}
            pad = (RequestShape(1, 1, False),)
            return BatchView(pad, dp_dummy=True, **gather), m.replay
        if not m.runs[0]:
            return None
        tail = min(rows[0].query_tokens, m.replay)
        # A data-parallel group's MoE gathers at least this rank's tail rows.
        gathered = tail if view.moe_routed_rows is not None else None
        shape = (RequestShape(tail, rows[0].context_tokens, False),)
        at = BatchView(shape, moe_routed_rows=gathered, moe_tokens=gathered)
        # The attention's window reaches past the rows it runs (`_sparse_attention`).
        whole = m.kind == "sparse_attention"
        return at, rows[0].query_tokens if whole else tail

    def _draft_bs(self, view: BatchView) -> int:
        """The requests of a block drafter's pass, its own pad rows too."""
        bs = view.graph_rows or view.draft_group_bs or view.target_bs
        return (self.padded and bs) or len(view.requests)

    def _serial(self, m: Module, view: BatchView, drafting: bool):
        """A serial drafter's passes on this step, each as the module it runs
        as, the batch `_at` gives, the rows its LM head samples and how many
        passes run alike: the first, and, where the step drafts, each later
        one (`Drafter` above)."""
        rows = view.requests
        own = m
        if m.kind == "lm_head" and len(m.dims) > 2:  # unsharded, as on the first
            own = dataclasses.replace(m, dims=m.dims[:2])
        first = BatchView(rows, moe_routed_rows=view.draft_moe_routed_rows), sum_tokens(
            rows
        )
        width = (self.padded and view.draft_bs) or len(rows)
        # Mono takes a first pass whose rows are its verify's of `width` requests, pads
        # counted, splitting it at its MLP, and runs the layer on every row of another.
        alone, split = own, drafting and not view.prefill and first[1] > width
        if own.steps and not (split and (width, first[1] / width) in own.steps):
            alone = dataclasses.replace(own, mono=(), head=False)
        if not drafting:
            return [(alone, first, 0, 1)]
        runs = [(alone, first, width, 1)]
        if m.passes > 1:
            gathered = view.draft_rows
            if gathered is None and view.draft_moe_routed_rows is not None:
                # Every rank's later pass, padded alike; read by a MoE alone.
                gathered = m.dims[6] * width if m.kind == "moe" else None
            later = tuple(RequestShape(1, r.context_tokens, True) for r in rows)
            if own is not m and width <= m.dims[3]:
                own = m  # the group shards its argmax
            # The first pass always runs eagerly; a later one replays its own graph
            # wherever `m.mailbox` holds its batch: 0 rows with graphs off.
            dp = {"moe_routed_rows": gathered, "dp_dummy": view.dp_dummy}
            at = BatchView(later, graph_rows=width, **dp), width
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
        where it refuses that batch. No output batch prices below it, a decode
        ATOM's Mono serves aside, which no prefill engine runs
        (`tests/compass/test_decode_lead_backends.py`), though one can price
        below a smaller one where a layer replays its decoder on the least
        finishing row."""
        moe = any(m.kind == "moe" and m.dims[6] > 1 for m in self.shapes)
        rows = 1 if moe else None
        one = BatchView(
            (RequestShape(1, 1, False),),
            produces_output=True,
            moe_routed_rows=rows,
            moe_tokens=rows,
        )
        try:
            return self.price(one).seconds
        except CostRefused:
            return 0.0


class DeferredStepRoofline(CostBackend):
    """The step roofline `build()` returns, built on its first step, for a
    site whose modules come of a costly meta build it may never need."""

    granularity = Granularity.STEP

    def __init__(self, build) -> None:
        self.build = build

    @functools.cached_property
    def built(self) -> StepRooflineBackend:
        return self.build()

    def price(self, batch_view: BatchView) -> StepCost:
        return self.built.price(batch_view)

    def all_gather_s(self, rows: int) -> float:
        return self.built.all_gather_s(rows)

    def describe(self) -> str:
        return "step roofline, built on its first step"
