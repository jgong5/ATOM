# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Work primitives, and the attainable-peak roofline price of a piece of work.

A `Work` is what one pricing unit does, counted from its shapes alone: flops
per operand format, the compulsory bytes it moves (each input read once, each
output written once, nothing in between), and the collectives it joins. Works
add, so a unit's work is the sum of its primitives'. The price is

    max((1 + launches) t0, sum over formats of F / peak, M / BW(M), t_comm)

at the machine spec's attainable peaks: a format's rate is its `*_flops` times
its own derate, `BW(M)` reads the bandwidth curve, `t0` is the kernel floor,
and each collective costs one hop of link latency plus the least bytes a rank
must send under any algorithm, over its link bandwidth. A matrix product takes
the rate of its wider operand format. A format the spec states no rate for is
refused by the spec, naming the field. A collective wider than the scale-up
domain is refused.

MoE work is priced in expectation under independent uniform routing:
`activated_experts` is how many of the experts a batch touches, and
`max_rank_load` the busiest expert-parallel rank's routed rows.

`Module` describes one rank's module, and `_work` counts its work on a batch,
with `routing_rows`, `micro_batches` and `overlap` for the rows it runs and
the micro-batches it splits into. The step roofline and the op pricers both
count work through them.
"""

from __future__ import annotations

import bisect
import dataclasses
import functools
import re
from collections.abc import Iterable, Mapping, Sequence
from itertools import cycle
from math import comb, inf

import numpy as np

from compass.cost.shape import BatchView, RequestShape, sum_context, sum_tokens

#: A module path's layer index, `layers.N` in it.
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
#: Bytes per element, and so the width that decides a mixed pair's rate.
ELEMENT_BYTES = {"fp32": 4, "bf16": 2, "fp8": 1, "fp4": 0.5}


def _size(fmt: str) -> float:
    if fmt not in ELEMENT_BYTES:
        raise ValueError(
            f"no element size for format {fmt!r}; known: {', '.join(ELEMENT_BYTES)}"
        )
    return ELEMENT_BYTES[fmt]


def _wider(a: str, b: str) -> str:
    return a if _size(a) >= _size(b) else b


@dataclasses.dataclass(frozen=True)
class Collective:
    """One collective: the ranks in its group, and the least bytes one rank
    sends under any algorithm."""

    ranks: int
    bytes: float


@dataclasses.dataclass(frozen=True)
class Work:
    """Flops by operand format, compulsory bytes, the collectives joined, and the kernels
    launched beyond the first, each a launch floor."""

    flops_by_format: Mapping[str, float] = dataclasses.field(default_factory=dict)
    bytes: float = 0
    comm: tuple[Collective, ...] = ()
    launches: int = 0

    def __add__(self, other: Work) -> Work:
        flops = dict(self.flops_by_format)
        for fmt, f in other.flops_by_format.items():
            flops[fmt] = flops.get(fmt, 0) + f
        launches = self.launches + other.launches
        return Work(flops, self.bytes + other.bytes, self.comm + other.comm, launches)


def gemm(m: int, n: int, k: int, a="bf16", b="bf16", out="bf16") -> Work:
    """`[m, k] @ [k, n]`, operands in formats `a` and `b`."""
    moved = m * k * _size(a) + k * n * _size(b) + m * n * _size(out)
    return Work({_wider(a, b): 2 * m * n * k}, moved)


def grouped_gemm(
    rows: float, n: int, k: int, groups: float, a="bf16", b="bf16", out="bf16"
) -> Work:
    """`rows` routed rows, each through one of `groups` `[k, n]` weights that
    are read once each."""
    moved = rows * k * _size(a) + groups * k * n * _size(b) + rows * n * _size(out)
    return Work({_wider(a, b): 2 * rows * n * k}, moved)


def attention(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    heads: int,
    head_dim: int,
    kv_heads: int | None = None,
    fmt="bf16",
    kv_fmt: str | None = None,
) -> Work:
    """Causal attention, one row per request: its query tokens are the last
    `q` of its `kv` tokens, so query `i` of `q` attends to `kv - q + i + 1`.
    QK and PV are each two flops per multiply-add; Q is read and O written in
    `fmt`, K and V read once in `kv_fmt`."""
    kv_heads = kv_heads or heads
    kv_fmt = kv_fmt or fmt
    pairs = 0
    for q, kv in zip(q_lens, kv_lens, strict=True):
        if not 0 <= q <= kv:
            raise ValueError(f"a row attends {q} queries over {kv} keys")
        pairs += q * kv - q * (q - 1) // 2
    moved = sum(q_lens) * 2 * heads * head_dim * _size(fmt) + sum(
        kv_lens
    ) * 2 * kv_heads * head_dim * _size(kv_fmt)
    return Work({_wider(fmt, kv_fmt): 4 * heads * head_dim * pairs}, moved)


def elementwise(elements: int, reads=1, writes=1, fmt="bf16") -> Work:
    """`reads` inputs and `writes` outputs of `elements` each; no matrix flops."""
    return Work({}, elements * (reads + writes) * _size(fmt))


def _collective(ranks: int, sent: float) -> Work:
    return Work(comm=(Collective(ranks, sent),)) if ranks > 1 else Work()


def allreduce(ranks: int, nbytes: float) -> Work:
    """Each rank's `nbytes` buffer reduced into every rank: a rank sends at
    least `2 (N-1)/N` of it."""
    return _collective(ranks, 2 * (ranks - 1) / ranks * nbytes)


def allgather(ranks: int, nbytes: float) -> Work:
    """A rank sends `(N-1)/N` of `nbytes`: a gathered output of `nbytes` on
    every rank, `1/N` of it from each (all-gather); each rank's `nbytes`
    reduced into `1/N` of it per rank (reduce-scatter); each rank's `nbytes`
    spread evenly over the group (all-to-all)."""
    return _collective(ranks, (ranks - 1) / ranks * nbytes)


reduce_scatter = all_to_all = allgather


def activated_experts(experts: int, top_k: int, rows: float) -> float:
    """The expected number of experts `rows` rows touch, each routed to
    `top_k` distinct experts of `experts`."""
    return experts * (1 - (1 - top_k / experts) ** rows)


@functools.lru_cache(maxsize=256)
def max_rank_load(rows: int, top_k: int, experts: int, ranks: int) -> float:
    """The busiest of `ranks` expert-parallel ranks' routed rows, in
    expectation, the experts split evenly over the ranks.

    One rank's load is a sum of `rows` independent hypergeometric counts, its
    distribution exact by FFT. The ranks' loads are negatively associated (they
    sum to `rows * top_k`), so the product of the marginals bounds the chance
    that every load is at most `t` from above, and the value returned is a
    lower bound on the expected maximum, at least the mean.
    """
    held, rest = divmod(experts, ranks)
    if rest:
        raise ValueError(f"{experts} experts do not split evenly over {ranks} ranks")
    per_row = np.array(
        [
            comb(held, c) * comb(experts - held, top_k - c)
            for c in range(min(held, top_k) + 1)
        ],
        dtype=float,
    ) / comb(experts, top_k)
    size = rows * (len(per_row) - 1) + 1
    load = np.fft.irfft(np.fft.rfft(per_row, size) ** rows, size)
    cdf = np.clip(np.cumsum(load), 0.0, 1.0)
    return float(np.sum(1.0 - cdf**ranks))


def _memory_seconds(nbytes: float, machine) -> float:
    """`nbytes / BW(nbytes)`: the curve's time at each point, linear in bytes
    between points, each end's rate held beyond it."""
    sizes, rates = zip(*machine.value("device.memory.bandwidth_curve"))
    i = bisect.bisect_left(sizes, nbytes)
    if i == 0 or i == len(sizes):
        return nbytes / rates[min(i, len(sizes) - 1)]
    lo, hi = sizes[i - 1] / rates[i - 1], sizes[i] / rates[i]
    return lo + (nbytes - sizes[i - 1]) * (hi - lo) / (sizes[i] - sizes[i - 1])


def _comm_seconds(c: Collective, machine) -> tuple[float, float]:
    """One hop, and the bytes over the rank's scale-up links: a fully connected
    group spreads them over its `N-1` links."""
    domain = machine.value("interconnect.intra_node.domain_devices")
    if c.ranks > domain:
        raise ValueError(
            f"a collective over {c.ranks} ranks leaves the scale-up domain of "
            f"{domain} devices (`interconnect.intra_node.domain_devices`); "
            "only a collective inside it is priced"
        )
    link = "interconnect.intra_node"
    lanes = 1
    if machine.value(f"{link}.topology") == "fully_connected":
        lanes = c.ranks - 1
    rate = machine.value(f"{link}.link_bandwidth_bytes_per_s")
    rate *= machine.value(f"{link}.derate") * lanes
    return machine.value(f"{link}.link_latency_s"), c.bytes / rate


#: A price's parts: the kernel's bounds, then its collectives' hops and bytes.
KERNEL = ("floor", "compute", "memory")
COMM = ("comm.latency", "comm.transfer")


def parts(work: Work, machine) -> dict[str, float]:
    """Each part of the price, by name (`KERNEL`, `COMM`)."""
    hops = [_comm_seconds(c, machine) for c in work.comm]
    compute = sum(
        f
        / (
            machine.value(f"device.compute.{fmt}_flops")
            * machine.value(f"device.compute.derate.{fmt}")
        )
        for fmt, f in work.flops_by_format.items()
    )
    return {
        "floor": (1 + work.launches) * machine.value("device.kernel_floor_s"),
        "compute": compute,
        "memory": _memory_seconds(work.bytes, machine),
        "comm.latency": sum(h for h, _ in hops),
        "comm.transfer": sum(t for _, t in hops),
    }


def _bounds(p: dict[str, float]) -> dict[str, float]:
    return {k: p[k] for k in KERNEL} | {"comm": p[COMM[0]] + p[COMM[1]]}


def bounds(work: Work, machine) -> dict[str, float]:
    """Each term of the price, by name: the kernel's bounds, and `comm`, its
    collectives' parts summed."""
    return _bounds(parts(work, machine))


def binding(work: Work, machine) -> dict[str, float]:
    """The price by the part that set it: its largest bound's seconds, a
    `comm` bound's as its collectives' parts."""
    p = parts(work, machine)
    b = _bounds(p)
    won = max(b, key=b.get)
    return {k: p[k] for k in COMM} if won == "comm" else {won: b[won]}


def price(work: Work, machine) -> float:
    """The seconds one pricing unit takes: the largest of its bounds."""
    return max(bounds(work, machine).values())


#: The activations' format: the models priced here run them in bf16.
ACT = "bf16"
#: Kinds whose work is one pass over `dims[0]` elements a token.
PASSES = ("embedding", "norm", "rotary", "conv")
UNCLASSIFIED = "unclassified"
#: The `draft` of a drafter's module that runs on the target's rows.
CONTEXT = -1
#: The `steps` of a module whose kernel takes a decode's rows however its requests
#: hold them.
ANY = ((0, 0),)
#: KDA's prefill chunk: aiter's FlashKDA chunk (`flash_kda.FLASH_KDA_CHUNK`),
#: a lower bound on its default pipeline's 64.
KDA_CHUNK = 32
#: The cached tokens a batch past which SGLang's Triton prefill attends them in chunks
#: (`SGLANG_MAX_KV_CHUNK_CAPACITY`'s default; a run refuses another).
TRITON_PREFIX_TOKENS = 128 * 1024


@dataclasses.dataclass(frozen=True)
class Module:
    """One module of one rank, as the walk read it off the meta build.

    `kind` picks its work; `dims` are its per-rank shapes in that kind's order:
    `gemm` (n, k, then the rows it runs a token where more than one),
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
    (value heads, key heads, key dim, value dim, then 1 where its decode rows
    are priced under ReplaySSM), `kda` (heads, head dim, 1
    where its decode rows run ReplaySSM), `kda_gather` (heads, head dim),
    `image_copy` (bytes a checkpoint image holds), `mhc`
    (residual copies, width), `sparse_attention` (heads, head dim, window,
    compression ratio, top k, indexer heads and head dim, then optionally the
    most compressed entries the indexer scores, 0 for all, None for all where it also
    writes the top k's index lists, and the bytes an entry of the index lists the
    attention reads, then the ranks that share a request's scoring, and by the
    step's rows, pads too, the counts of its entries past which they start to, or
    stop, None where they share its rows), `block_sparse_attention` (heads, KV heads,
    head dim, top-k blocks, block width, indexer heads and head dim, no indexer heads
    where the layer reuses an earlier layer's selection, then the indexer's
    context-parallel width where above 1),
    `latent_attention` (heads, KV heads, latent, rope: SGLang's latent kernels, on
    prefill and decode rows alike, then the no-rope and value widths where some of
    its prefills run over up-projected keys, then the heads aiter's fp8 prefill
    kernel runs), `mla_attention`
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
    a GQA draft's KV heads), `markov` (vocabulary shard, rank, block width,
    then 1 where one launch runs it with the LM head),
    `qsa_attention` (heads, KV heads, head dim, the indexer's token budget,
    compression ratio, indexer heads and head dim), `hc_mix` (elements a
    token reads, elements a token writes, and the rows a request it runs on where
    not its tokens), `kv_write` (as `attention`),
    `window_write` (bytes a row, copied as stored, and the last rows a request
    writes at most), `launch` (as `hc_mix`, but a third the elements it moves whatever its
    tokens, or none: its floor alone, or index lists: compression ratio, top k, window,
    bytes an entry on a prefill and on a decode, for V4 a compressed one's too), `copy`
    (as `launch`, of a slice
    of each token's row: one token's is contiguous, a view), `replay_launch` (as
    `launch`, on a prefill), `accept` (a verify's drafts, from the ids its head
    picked), `ratio_stats` and `ratio_draw` (vocabulary, on a verify that draws; a top-k
    or top-p filter's own launches stay uncharged, as the statistics' could do their work),
    `sampler` (vocabulary, of each real row the LM head runs on, then 1 where a verify
    that draws has those two in its place), `pick_rows` (as
    `hc_mix`, only where its `most` leaves rows out or repeats some), `pcp_gather` (bytes
    a row),
    `logprobs` (vocabulary, the times it reads and writes it a sampled row, the
    ids its top-k picks a row). `fmt` is its weight, KV or state format, `act`
    the format its matrix products read activations in; `ranks` the group of the
    collective it joins, 1 for none; `fused` that the collective runs in the
    module's kernel; `layer` the decoder layer it sits in, -1 outside them;
    `wire` the formats a `moe`'s all-to-all dispatch and combine send, or its
    data-parallel gather and reduce-scatter;
    `index` the format a `sparse_attention`'s or `block_sparse_attention`'s
    indexer scores at; `replay`
    the rows of each finishing request a replayed prefill runs it on, 0 for
    every row, and `runs` whether requests' rows, token-graph pads, other pads run it,
    then, where not as the first, a dummy's decode;
    `draft` a drafter's block width, `CONTEXT` for a drafter's
    module on the target's rows, 0 for the target's; `kv` the format of the
    cache an `mla_up` gathers a prefill's context from, and `chunk` the
    cached tokens past which it gathers only those, 0 for none, as an
    `mla_attention` reads them too, or the tokens past which a `rotary` that norms Q and
    K too runs in three launches, -1 for any; `kv_out` the format that chunked gather
    writes the cached K and V in, for both; `rope` the width of K's rope, which an
    `mla_up`'s gather copies out of the cache; `block` the KV cache's block;
    `zero_rope` that an `mla_attention`'s rope lanes are all zeros and `mailbox`
    the rows up to which its replayed decode merges in one kernel;
    `splits_rows` that a reduce joins its "q" prefill's partials; `passes` a
    serial drafter's passes, one a draft token, 1 for one of its modules that
    runs once before them, 0 for any other module;
    `gathers` that a `gemm`'s collective all-gathers its output shards over
    `ranks` rather than all-reducing its output, and a `norm`'s its input; `head`
    that it runs on the rows the LM head samples, none where that samples none,
    or with `steps` on every row of a pass Mono does not split (`_serial`);
    `logits` that it runs in the model's `compute_logits`, before the LM
    head, on every row of the step, none where that samples none; `qrep` the
    decode context-parallel width a `gemm` (MLA's query projection under
    query replication) runs a decode row's query at, the group's heads, a
    prefill row running this rank's `n / qrep` alone, 0 for none; `whole` that a
    batch with a prefill runs a `gemm` over each request's whole context, the
    cached prefix included, with `chunk` the most cached tokens of it one launch
    takes, 0 where the new tokens' launch takes them all (`_prefix_chunks`); `sparse`,
    for a sparse MLA's `mla_attention` and `mla_up`, the top k each query
    attends, then, under a decode context-parallel group, the bound under
    which a prefill takes the "kv" transport (`_kv_transport`): its context at
    most a base plus so much a new token, and at most a cap; () for dense MLA;
    `pcp` the width of the prefill context-parallel group over which it runs
    on this rank's share of a split prefill's rows, 1 for one that runs on
    every row; `merged` that a `moe`'s experts are sharded over that group
    too; `backends` the attention backends SGLang runs an `attention`'s or a
    `latent_attention`'s batches with a prefill, and its others, on: `unified` for
    the Triton kernel of deterministic inference; on ATOM and vLLM those batches'
    `attention` products' formats over an fp8 cache, then, for a serial drafter, its
    later passes' (`_attention`); `upcast` that they run on a
    gfx1250 (`_upcast`), and `lean` its `--enable-lean-attention`, None for auto. An
    unclassified module's `name` says what it is.
    `write` holds the K, V and index key bytes a token a `rotary` that runs its layer's
    `kv_write` (a `norm`, `copy`, `window_write`) too moves on a decode and on a prefill, or a
    V4.1 one its query, else 0.
    `kernels` counts those launched in turn where no compiler fuses them, each a launch floor,
    `lone` those on a step of one row, None where as many.
    `mono` names the kernel ATOM's Mono runs it in, after the most rows of a decode it
    does so on, or of a block drafter's pass, the narrowest first (`mono_plan`), None where
    none does, "" where they do not import, a norm's own kind where it launches alone on
    rows the kernel before it reduced, `steps` the decodes' (requests, tokens a
    request), and (rows,) alone for one beside a rank that prefills, () for any whose
    requests run alike, `ANY` for any; `parts` the modules a kernel runs;
    `again` the `dims` that kernel runs it at once more, after its own launch, () where not;
    `apart` what ATOM launches beside that kernel in place of its own launch, one with `mono`
    at the rows it names a launch for alone, () where not;
    `mono_dims` those it runs it at instead of `dims`, which its own launch pads, () where
    alike; `mono_fp8` how many of a linear's weight rows it reads in fp8, the rest at `fmt`;
    `live` whether it runs a decode's own rows alone, not its graph's pad rows, `steps`
    counting requests so, and no decode that samples (`BatchView.samples`).
    `other` is the module as another placement has it on the decodes `steps` leaves out,
    None where it runs alone on those. `full` says a step of `steps` whose last request
    alone is shorter runs that one whole, and one with a shorter one before it nowhere.
    `exact` says no eager decode with a pad row runs in its kernel.
    `eager` is one a compiled step fuses into another module's kernel.
    `residual` is the bf16 values an element a `norm` moves beside its input and output:
    the residual and the shared expert's output it reads and adds, and the sum it writes.
    `mixed` holds, for the `norm` that scores a residual attention's mix, the stored
    blocks the mix reads a token, each a row of the norm's width, the ranks that share
    the rows of a step that replays no graph, 1 where none do, and the fewest tokens of
    such a step. `out` is the format an `lm_head` writes its logits in and gathers them.
    `launches` adds V4.1's rotation of its replayed last layer's query, and
    an SGLang latent attention's, `kv_b_proj`'s or write's past the first: on a
    decode, on a prefill with nothing cached and on one of a cached prefix. `latent_act`
    is the `act` of such a linear's products in latent space, where it is another: on a
    decode and, unless `whole`, over a cached prefix. `most` is the last rows of each
    request it runs on at most, 0 for all.
    A captured decode keeps `captured` outputs in it. `quantized` holds, for those steps,
    the most rows whose input to an fp8 or fp4 linear another kernel quantizes, then the
    fewest, 0 where not given; such a linear reads `mailbox` and `sparse` as the
    `mla_attention` whose merge quantizes for it. That kernel holds the same, and `saves`,
    the bytes a token its output there is under a bf16 one, negative where it writes both.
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
    runs: tuple[bool, ...] = (True, True, True)
    draft: int = 0
    kv: str = "fp8"
    chunk: int = 0
    kv_out: str = ACT
    rope: int = 0
    block: int = 1
    zero_rope: bool = False
    mailbox: int = 0
    splits_rows: bool = False
    passes: int = 0
    gathers: bool = False
    head: bool = False
    logits: bool = False
    qrep: int = 0
    whole: bool = False
    sparse: tuple[int, ...] = ()
    pcp: int = 1
    merged: bool = False
    backends: tuple[str, ...] = ("triton", "triton")
    upcast: bool = False
    lean: bool | None = None
    write: tuple[float, float] = (0, 0)
    kernels: int = 1
    lone: int | None = None
    mono: tuple[tuple[int, str], ...] = ()
    steps: tuple[tuple[int, ...], ...] = ()
    parts: tuple[Module, ...] = ()
    again: tuple[int, ...] = ()
    apart: tuple[Module, ...] = ()
    mono_dims: tuple[int, ...] = ()
    mono_fp8: int = 0
    live: bool = False
    other: Module | None = None
    full: bool = False
    exact: bool = False
    launches: tuple[int, ...] = ()
    latent_act: str = ""
    most: int = 0
    captured: int = 0
    quantized: tuple[float, ...] = ()
    saves: float = 0
    eager: bool = False
    residual: int = 0
    mixed: tuple[int, ...] = ()
    out: str = ACT


#: The fields that place a module in a Mono kernel, as one ATOM launches holds them.
UNPLACED = {"mono": (), "steps": (), "again": (), "apart": ()}
UNPLACED |= {"mono_dims": (), "mono_fp8": 0, "live": False, "other": None}
UNPLACED |= {"full": False, "exact": False}


def _work(m: Module, view: BatchView, tokens: int, sampled: int) -> Work | None:
    """`m`'s work on a step of `tokens` executed tokens whose LM head runs on
    `sampled` rows; None if it runs none."""
    if m.launches or m.quantized:
        cached = sum_context(view.requests) > sum_tokens(view.requests)
        step = 1 + cached if view.prefill else 0
        past = Work(launches=m.launches[step] if m.launches else 0)
        projects = view.prefill and (m.whole or not cached)
        act = m.act if projects else m.latent_act or m.act
        if m.captured and view.graph_rows:
            flops = 2 * tokens * (m.dims[0] - m.captured) * m.dims[1]
            past += Work({act: -flops, m.fmt: flops})
        if m.quantized:
            # A launch of its own hands the product, inside this module, what it writes at
            # `act`: the module reads its input once, in bf16, not at `act` as below.
            most, least, *_ = (*m.quantized, 0, 0, 0)[step::3]
            own = tokens > most or tokens < least
            own |= view.graph_rows is not None and tokens <= m.mailbox
            if m.sparse and least < inf and _sparse_prefill(view.prefill, m.sparse[0]):
                own = _kv_transport(m, view.prefill)
            launches = int(own)
            rows = launches * tokens
            rows *= m.dims[2] if len(m.dims) > 2 else 1  # each copy of each token
            if m.whole and view.prefill:
                launches += _prefix_chunks(view.requests, m.chunk)
                rows += sum_context(view.requests) - sum_tokens(view.requests)
            if m.saves:
                # An attention is priced on its real rows alone.
                real = sum_tokens(view.requests) if "attention" in m.kind else tokens
                launches, moved = 0, (own - 1) * real * m.saves
            else:
                moved = rows * m.dims[1] * (ELEMENT_BYTES[ACT] - ELEMENT_BYTES[act])
            past += Work({}, moved, launches=launches)
        m = dataclasses.replace(m, launches=(), quantized=(), act=act)
        work = _work(m, view, tokens, sampled)
        return work and past + work
    d, act = m.dims, ELEMENT_BYTES[ACT]
    if (m.head or m.logits) and not sampled:
        return None
    if m.head:
        tokens = sampled
    if m.kind == "gemm" and m.qrep:
        # MLA's query projection under query replication: a decode row's query
        # at the group's heads (`_q_proj_and_k_up_proj(group=True)`), a prefill
        # row's at this rank's heads alone (`_local_q_proj`, a row view), a prefill
        # graph's pad row with them.
        local = sum_tokens(view.prefill)
        if view.graph_tokens:
            local = tokens - sum_tokens(view.decode)
        work = gemm(local, d[0] // m.qrep, d[1], m.act, m.fmt) if local else Work()
        if decoded := tokens - local:
            work += gemm(decoded, d[0], d[1], m.act, m.fmt)
        return work
    if m.kind == "gemm":
        launches = 0
        if m.whole and view.prefill:
            tokens = sum_context(view.requests)
            launches = _prefix_chunks(view.requests, m.chunk)
        rows = tokens * (d[2] if len(d) > 2 else 1)
        out = rows * d[0] * act
        comm = (
            allgather(m.ranks, out * m.ranks) if m.gathers else allreduce(m.ranks, out)
        )
        saved = m.mono_fp8 * d[1] * (_size(m.fmt) - _size("fp8"))
        past = Work(bytes=-saved, launches=launches)
        wide = "fp32" if m.fmt == "fp32" else ACT  # a router gate's logits
        return gemm(rows, d[0], d[1], m.act, m.fmt, out=wide) + comm + past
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
    fused = m.write[bool(view.prefill)]
    if m.kind == "kv_write":
        # K and V read in bf16 and stored at `fmt`; a graph's pad row stores none.
        width = 2 * d[1] * d[2] * sum_tokens(view.requests)
        return None if fused else Work({}, width * (act + ELEMENT_BYTES[m.fmt]))
    if m.kind == "window_write":
        rows = sum(min(r.query_tokens, d[1]) for r in view.requests)
        return None if fused else Work({}, 2 * rows * d[0])
    split = view.micro_batch_tokens is not None
    rows, requests = sum_tokens(view.decode), len(view.decode)
    if m.kind == "accept":
        # A row: the head's id and the index of the draft's read, the id kept written.
        return Work({}, 16 * rows) if rows > requests else None
    ratio = rows > requests and view.draws
    if m.kind in ("ratio_stats", "ratio_draw"):
        ids = (rows - requests) * d[0]
        if m.kind == "ratio_draw":
            # A filter leaves a row one tile of 4,096 ids at the fewest: the last, short.
            ids = (view.draws - view.filtered) * d[0]
            ids += view.filtered * (d[0] % 4096 or 4096)
        return Work({}, ids * act) if ratio else None
    if m.kind == "sampler" and ratio and len(d) > 1:
        return None  # `ratio_draw` picks the bonus id
    if m.kind == "sampler":
        rows = min(sampled, len(view.prefill) + sum_tokens(view.decode))
        return Work({}, rows * (d[0] * act + 4))
    if m.kind == "replay_launch" and (view.decode or split):
        return None  # steps ATOM replays no decoder on
    if m.kind == "launch" and len(d) > 4:
        return _index_lists(m, view)
    if m.kind == "copy" and (fused or tokens == 1):
        return None
    if m.kind in ("launch", "copy", "pick_rows", "replay_launch"):
        return Work({}, (tokens * sum(d[:2]) + sum(d[2:])) * act)
    if m.kind == "hc_mix":
        # One elementwise kernel over Qwen4-Exp's hyper-connection streams:
        # `d[0]` elements a token read and `d[1]` written, in bf16.
        rows = len(view.requests) * d[2] if d[2:] else tokens
        return Work({}, rows * (d[0] + d[1]) * act)
    if m.kind == "qsa_attention":
        return _qsa_attention(m, view.requests)
    if m.kind == "sparse_attention":
        share = m.pcp if view.prefill else 1
        return _sparse_attention(m, view, tokens, share)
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
    if m.kind == "latent_attention":
        return _upcast(m, view, _latent_attention(m, view))
    if m.kind == "mla_attention":
        return _mla_attention(m, view) + Work(launches=_mla_launches(m, view, tokens))
    if m.kind == "mla_up":
        return _mla_up(m, view, tokens)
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
        gathered = sampled * d[0] * m.ranks * ELEMENT_BYTES[m.out]
        if m.passes:  # a serial drafter's argmax: each rank's (value, id) pair
            gathered = sampled * pair * m.ranks
        work = gemm(sampled, *d[:2], b=m.fmt, out=m.out)
        return work + allgather(m.ranks, gathered)
    if m.kind == "logprobs":
        size = ELEMENT_BYTES[m.fmt]
        # A top-k writes each id it picks as an int64 beside its value.
        row = d[0] * (d[1] + d[2]) * size + d[3] * (size + 8)
        return Work({}, sampled * row)
    if m.kind in PASSES:
        # ponytail: one pass over the module's own width; a per-head norm or
        # rotary touches heads times that, left out of this lower bound.
        width = tokens * d[0]
        moved = elementwise(width, fmt=m.fmt).bytes
        if len(d) > 1:  # the part it writes in fp8, for the product it feeds
            moved -= tokens * d[1] * (ELEMENT_BYTES[m.fmt] - ELEMENT_BYTES["fp8"])
        moved += width * m.residual * act + fused * sum_tokens(view.requests)
        if m.mixed:
            blocks, ranks, least = m.mixed
            whole = tokens < least or view.graph_rows or view.graph_tokens
            moved += blocks * (tokens if whole else -(-tokens // ranks)) * d[0] * act
        join = allgather if m.gathers else allreduce
        apart = 2 * (0 != m.chunk < tokens)
        return Work({}, moved, launches=apart) + join(m.ranks, width * act)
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
    if m.kind == "kda_gather":
        if not (again := _rerun(view)):
            return None
        runs = (*rows, *again)
        moved = sum_tokens(runs) * d[0] * (4 * d[1] + 1) * act
        moved += len(runs) * d[0] * d[1] ** 2 * ELEMENT_BYTES[m.fmt]
        return Work({}, 2 * moved)
    if m.kind == "image_copy":
        images = len(view.checkpoint_offsets)
        return Work({}, 2 * images * d[0]) if images else None
    if m.kind == "attention":
        return _upcast(m, view, _attention(m, view))
    # linear_attention: the recurrence reads q, k, v, gate and beta and writes
    # its output once a token, and writes each row's state, reading it where
    # the row has history; two matrix-vector products a token and head. A
    # ReplaySSM decode writes each token's (k, u, g) record, reads back those it
    # holds, and writes a state only where a row's buffer fills (`_kda`).
    # The state a GDN prefill's chunks hand on, one a chunk, is left out: it stays
    # inside this module.
    vh, kh, dk, dv, *records = d
    real = sum_tokens(rows)
    held = sum(1 for r in rows if r.cached_tokens)
    moved = real * (2 * kh * dk + 2 * vh * dv + 2 * vh) * act
    state = vh * dk * dv * ELEMENT_BYTES[m.fmt]
    written = len(rows) * state
    if any(records) and not view.prefill:
        read, stores = view.replayssm or (0, 0)
        written = (real + read) * vh * ((dk + dv) * act + ELEMENT_BYTES["fp32"])
        written += stores * state
    moved += held * state + written
    if m.fmt == "fp32":  # an image inside a row stores its fp32 state once more
        moved += len(_rerun(view)) * state
    # A decode's kernel multiplies its state in fp32; its bytes bound it at either rate.
    return Work({ACT: 4 * real * vh * dk * dv}, moved)


def held_bytes(m: Module, view: BatchView, tokens: int, sampled: int) -> float:
    """The bytes `m` moves on a decode in a kernel whose other modules write the rows it
    reads and read those it writes: its weights, and the KV, index keys and recurrent
    state it reads and stores. The context an attention reads holds the step's own rows,
    so one it stores counts once. A pooled KV entry stored, and a KV row whose attention
    another kernel runs and no write here states, are left out, a lower bound. V4.1's
    attention splits its index keys by the `tokens` rows the step runs."""
    if (m.head or m.logits) and not sampled:
        return 0
    d, act, new = m.dims, ELEMENT_BYTES[ACT], sum_tokens(view.requests)
    # On no token, what counts its rows by the step's reads its weights alone; an
    # attention, which counts the requests', its cache alone at no query head. An
    # attention with two leading head counts needs an entry in `queries`. One whose
    # cache lacks the row the step stores needs a branch, as does a new kind that
    # counts the requests' rows and is neither.
    queries, rows = {"mla_attention": 2, "linear_attention": 0}, 0
    n = queries.get(m.kind, int("attention" in m.kind or m.kind == "dsa_index"))
    dims = (0,) * n + d[n:]
    alone = dataclasses.replace(m, head=False, logits=False, write=(0, 0), dims=dims)
    ran = tokens if m.kind == "sparse_attention" else 0
    kept = getattr(_work(alone, view, ran, 0), "bytes", 0)
    if m.kind == "kv_write":
        rows = 2 * d[1] * d[2] * act
    elif m.kind == "lm_head":
        kept = gemm(0, *d[:2], b=m.fmt).bytes
    elif m.kind == "window_write":
        kept /= 2  # read as stored
    elif m.kind == "rotary" and m.draft == CONTEXT:
        rows = -sum(d[1:]) * ELEMENT_BYTES["fp8"]  # the KV it stores in fp8
    elif m.kind == "block_attention":
        rows = d[1] * act
    elif m.kind == "block_sparse_attention" and d[5]:
        q = ELEMENT_BYTES["fp8"] if m.index == "fp4" else act
        for ranks, own in _mono_scored(m, view.requests):
            kept -= ranks * sum_tokens(own) * d[5] * d[6] * q
        rows = -d[6] * ELEMENT_BYTES[m.index]
    elif m.kind == "dsa_index":
        rows = d[1] * act / m.ranks
    elif m.kind == "kda":
        rows = d[0] * (5 * d[1] + 1) * act
    elif m.kind == "linear_attention":
        rows = 2 * (d[1] * d[2] + d[0] * d[3] + d[0]) * act
    elif m.kind == "index_keys":
        for r in view.requests:
            made = r.context_tokens // d[2] - r.cached_tokens // d[2]
            kept -= made * (d[0] + d[1]) * act
    return kept - new * rows


def _rerun(view: BatchView) -> tuple[RequestShape, ...]:
    """The sequences a prefill's KDA recurrence runs again (`midstep_rerun_rows`):
    the tokens before each checkpoint image that ends short of its request's."""
    rows = view.requests
    return tuple(
        RequestShape(n, rows[i].cached_tokens + n, False)
        for i, n in view.checkpoint_offsets
        if n < rows[i].query_tokens
    )


def _kda(m: Module, view: BatchView) -> Work:
    """Kimi-K3's KDA recurrence over the step's real rows and those it runs
    again (`_rerun`), as `KimiKDAAttention._forward_impl` runs it.

    A step with a prefill row runs aiter's chunked kernel over every row
    (`chunk_kimi_delta_attn`), one of decode rows alone the fused recurrent
    kernel (`fused_sigmoid_gating_delta_rule_update`), or under ReplaySSM its
    replay kernel (`replayssm_sigmoid_gating_delta_rule`). Each reads q, k,
    the forget gate (a channel) and v, and beta (a head), and writes its
    output, once a token in bf16; reads the gate's `A_log` and `dt_bias`, in
    fp32, once; and reads a row's state where the row has history. The
    chunked kernel writes each row's last state; the fused kernel the state
    after each token, a snapshot a verified position; the replay kernel each
    token's (k, u, g) record, k and u in bf16 and g in fp32, after reading back
    those its rows hold, and the state of a row whose buffer fills
    (`BatchView.replayssm`).

    Each token and head runs three products with its state: k against it, its
    rank-1 update, and q against it. The chunked kernel also runs, in each
    chunk of `n` tokens, a head, Q and K against K, the inverse's products
    with K and V, and its intra-chunk output: `2 n^2 (3 K + 2 V)`.

    Kimi-K3 Mono (`ATOM_MONO_ENABLE=1`, its default) runs a decode of at most
    64 rows at TP8 in its own kernels (`atom/models/kimi_k3/mono/`), this
    recurrence inside K1; the roofline prices each as one kernel (`Module.mono`).
    """
    heads, dim, records = m.dims
    rows = (*view.requests, *_rerun(view))
    act, fp32 = ELEMENT_BYTES[ACT], ELEMENT_BYTES["fp32"]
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
        read, stores = view.replayssm or (0, 0)
        moved += (real + read) * heads * dim * (2 * act + fp32) + stores * state
    else:
        moved += real * state
    # A lower bound: the triangular inverse is left out.
    # A decode's kernel multiplies its state in fp32; its bytes bound it at either rate.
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
    FlyDSL's fp8 kernel. What that reads is quantized inside this module
    (`MLAAttention._flash_attn_prefill`), so Q, K and V are read once, as they
    reach it: in bf16, but the cached K and V as the chunked path's gather
    writes them (`kv_out`). K's rope reaches it once a token, before the join
    with K spreads it over the heads, but in the cached K ATOM's gather wrote.

    Under decode context parallelism over `ranks` ranks (`dims[6]`, MLA with
    query replication, the projection before the merge and the all-to-all
    merge), a rank holds every request's KV entries one in `ranks`,
    interleaved. A decode row's query arrives at the group's heads, and the
    kernel runs its `dims[6]` heads over the rank's entries; once projected to
    the value width (`mla_up`), the partials merge (`_dcp_merge`). A prefill
    row gathers the cached entries the group holds
    (`_dcp_compute_prefill_context`): its rank's share read from the cache,
    all-gathered over the group, the attention then running at the rank's heads
    over the whole context as above.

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
            work += Work({}, held / dcp * entry) + allgather(dcp, held * entry)
            return work + _latent(m, rows, padded)
        q, past = sum_tokens(rows), m.dims[8]
        work += allgather(dcp, q * heads * dcp * entry)
        work += _latent(m, rows, m.dims[7], dcp)
        return work + _dcp_merge(q, heads, dcp, v, packed=not past or q <= past)
    if rows:
        rope *= not m.zero_rope  # ATOM slices the pad off
        width, new, held = nope + rope + v, sum_tokens(rows), sum_context(rows)
        chunked = _chunked(m, rows, dcp)
        whole = held == new or m.kind == "latent_attention"  # no gather wrote K
        joined = held if whole else new * bool(chunked)
        moved = (new + held) * heads * width - joined * (heads - 1) * rope
        moved *= ELEMENT_BYTES[ACT]
        if chunked:
            saved = ELEMENT_BYTES[ACT] - ELEMENT_BYTES[m.kv_out]
            moved -= (held - new) * heads * width * saved
        work += Work({m.act: 2 * heads * width * _pairs(rows)}, moved)
        if dcp > 1 and (cached := held - new):
            # This rank's share of the cached entries read
            # (`dcp_gather_compressed_kv`), then gathered over the group.
            work += Work({}, cached / dcp * entry)
            work += allgather(dcp, cached * entry)
    return work


def _mla_launches(m: Module, view: BatchView, tokens: int) -> int:
    """The fewest kernels ATOM launches a step for MLA's attention, past the first."""
    split, rows = m.ranks > 1, view.prefill
    # DCP's all-to-all merge, an eager step's, takes two.
    merge = 1 + (view.graph_rows is None or tokens - sum_tokens(rows) > m.mailbox)
    launches = (2 + split * merge if view.decode else 0) - 1  # reduce, DCP merge
    if _sparse_prefill(rows, m.sparse[0] if m.sparse else 0):
        if split and not _kv_transport(m, rows):
            # Attention, split rows' reduce, empty rows' mask, merge (packed in two).
            packed = not m.dims[8] or sum_tokens(rows) <= m.dims[8]
            return launches + 3 + m.splits_rows + packed
        return launches + 1 + (m.fmt != ACT) + split  # a bf16 row needs no reduce
    if not rows:
        return launches
    new, held, fp8 = sum_tokens(rows), sum_context(rows), m.act != ACT
    chunks = _chunked(m, rows, m.ranks)
    values = (new if chunks else held) * m.dims[0] * max(sum(m.dims[3:5]), m.dims[5])
    # The cache write, the attention, and K's join, which a one-pass gather does
    # itself, or fp8's quantization, in two past 8192 values. Zero rope lanes skip the
    # join on gfx1250 alone. MI355X and MI308X still join them: ATOM's own cost, left out.
    joined = not m.zero_rope and (chunks > 0 or held == new)
    launches += 2 + (1 + (values > 8192) if fp8 else joined)
    # A chunk's attention and merge, its quantization, its read of the cache.
    return launches + chunks * (2 + 2 * (fp8 and m.kv_out == ACT) + split)


def _chunked(m: Module, rows, dcp: int) -> int:
    """The chunks prefill `rows` take in MLA's chunked context path, which
    gathers their cached tokens alone: past `m.chunk` of them, or under a
    decode context-parallel group of `dcp` ranks any, a run of whole blocks of
    each request a rank a chunk (`_build_mla_chunk_meta_dcp`); else the one-pass
    path gathers the whole context."""
    cached = [n for r in rows if (n := r.context_tokens - r.query_tokens)]
    if dcp > 1 and cached:
        run = max(m.chunk // (len(cached) * dcp) // m.block, 1) * m.block
        return -(-max(cached) // (run * dcp))
    return -(-sum(cached) // m.chunk) if 0 < m.chunk < sum(cached) else 0


def _latent(m: Module, rows, heads: int, share: int = 1) -> Work:
    """MLA's latent kernel (`mla_decode_fwd`) over `rows` at `heads` kernel
    heads, Q and KV at the cache's format `fmt`: each head scores a key at the
    latent and rope widths and sums values at the latent width. Q and each
    request's entries are read once, the latent output written in bf16. A
    sparse MLA's query attends at most its top k keys, and a request reads at
    most that many entries (`_sparse_reads`). Over a decode context-parallel
    group of `share` ranks, a rank runs its share of the pairs and entries,
    its interleaved one in `share` of each context, the mean a lower bound on
    the busiest; each head's LSE goes to the merge inside the module."""
    latent, rope = m.dims[2:4]
    if m.sparse:
        pairs, read = _sparse_reads(rows, 0, 1, m.sparse[0])[:2]
    else:
        pairs, read = _pairs(rows), sum_context(rows)
    q, entry = sum_tokens(rows), (latent + rope) * ELEMENT_BYTES[m.fmt]
    moved = (q * heads + read / share) * entry
    moved += q * heads * latent * ELEMENT_BYTES[ACT]
    return Work({m.fmt: 2 * heads * (2 * latent + rope) * pairs / share}, moved)


def _prefix_chunks(rows, most: int) -> int:
    """The chunks SGLang's dense fp8 Triton prefill takes a batch's cached prefixes in:
    one of up to `most` tokens, which it attends with the new ones, and past that an
    even share a request in each; 0 where `most` is or nothing is cached."""
    cached = sum_context(rows) - sum_tokens(rows)
    if cached <= most:
        return int(cached > 0)
    return most and -(-max(r.cached_tokens for r in rows) // (most // len(rows)))


def _latent_attention(m: Module, view: BatchView) -> Work:
    """SGLang's latent attention over the step's rows, the KV cache at `fmt`. Where
    the layer also has up-projected keys, a batch with a prefill attends those: on
    aiter every such batch, on Triton one with no cached prefix, and any
    other in fp8 where `act` is. The rest run the backend's latent kernel. aiter's
    multiplies in bf16, at 16 heads or more. On a gfx1250 a decode batch runs aiter's
    Triton kernel, which multiplies the heads in a tile of a power of two (`BLOCK_M`
    of `mla_decode_fwd`).
    Triton's multiplies a decode batch's heads in tiles of 16 (`_GROUPED_BLOCK_H`). In
    Triton's, Q is read in bf16 and cast to the cache's format for its products
    with cached entries, except a decode batch's over the rope
    (`_fwd_grouped_kernel_stage1`). A batch with a prefill (`_fwd_kernel`) reads
    its new tokens' keys as the model wrote them, in bf16, not from the cache; under
    deterministic inference (`_fwd_kernel_unified`), every key from the cache."""
    heads, _, latent, rope, *up = m.dims
    rows, backend = view.requests, m.backends[not view.prefill]
    q, pairs, scored = sum_tokens(rows), _pairs(rows), 2 * latent + rope
    whole = backend == "triton" and sum_context(rows) == q
    if up and view.prefill and (backend == "aiter" or whole or m.act != ACT):
        # A row that decodes in the batch runs as a prefill of its one token.
        rows = tuple(dataclasses.replace(r, decode=False) for r in rows)
        chunks = backend == "triton" and _prefix_chunks(rows, TRITON_PREFIX_TOKENS)
        launches = chunks * (4 if chunks > 1 else 2)  # fetch and cast, attend and merge
        work = _mla_attention(m, BatchView(rows))
        if len(up) > 2:  # aiter's fp8 kernel tiles Q, K and V to these heads, inside
            flops = {f: n // heads * up[2] for f, n in work.flops_by_format.items()}
            work = dataclasses.replace(work, flops_by_format=flops)
        return work + Work(launches=launches)
    own, wide = 0, pairs * rope  # new keys read, and products taken, in bf16
    tiled = backend == "aiter" and m.upcast and not view.prefill
    if backend == "aiter":
        heads, wide = heads if tiled else max(heads, 16), scored * pairs
    elif backend == "unified":
        wide = 0
    elif view.prefill:
        own = q
        wide = scored * sum(r.query_tokens * (r.query_tokens + 1) // 2 for r in rows)
    entries = (q * heads + own) * _size(ACT) + (sum_context(rows) - own) * _size(m.fmt)
    moved = entries * (latent + rope) + q * heads * latent * _size(ACT)
    if backend == "triton" and not view.prefill:
        # The kernel masks a padded head's loads and stores, not its products.
        heads = -(-heads // 16) * 16
    elif tiled:  # it masks the same
        heads = max(16, 1 << (heads - 1).bit_length())
    # Triton's Lean kernel runs a decode's two stages in one.
    two = backend == "triton" and not view.prefill and not _lean(m, view)
    cached = Work({m.fmt: 2 * heads * (scored * pairs - wide)}, moved)
    return cached + Work({ACT: 2 * heads * wide}, launches=int(two))


def _attention(m: Module, view: BatchView) -> Work:
    """A plain attention over the step's rows, the KV cache at `fmt`. Where `act` is
    not bf16, as over an fp8 cache, its kernels multiply in it, but on a batch whose
    `backends` is bf16: its last on a decode of one token a request, as a serial
    drafter's later passes run. Triton's for a batch with a prefill reads the new
    tokens' K and V in bf16, not from the cache, as a latent attention's does.
    On a gfx1250 SGLang's aiter backend runs unified attention alone, which multiplies
    in Q's format: bf16 on a prefill, fp8 on a decode."""
    heads, kv_heads, dim = m.dims[:3]
    rows = view.requests
    q, kv = [r.query_tokens for r in rows], [r.context_tokens for r in rows]
    decode = -1 if all(n == 1 for n in q) else 1
    backend = m.backends[0 if view.prefill else decode]
    work = attention(q, kv, heads, dim, kv_heads, kv_fmt=m.fmt)
    if len(m.dims) > 3:
        work = _windowed_attention(m, rows)
    if ACT in (m.act, backend) or m.upcast and backend == "aiter" and view.prefill:
        return work
    [total] = work.flops_by_format.values()
    if backend != "triton" or not view.prefill:
        return dataclasses.replace(work, flops_by_format={m.act: total})
    [new] = attention(q, q, heads, dim, kv_heads).flops_by_format.values()
    moved = sum(q) * 2 * kv_heads * dim * (_size(ACT) - _size(m.fmt))
    return Work({m.act: total - new, ACT: new}, work.bytes + moved)


def _lean(m: Module, view: BatchView) -> bool:
    """Whether Triton's Lean kernel runs the decode `view`: by `m.lean`, else as
    `lean_capture_policy` has a captured one and `lean_decode_seqlen_gate` an eager."""
    heads, kv_heads, *widths = m.dims[:4]
    rows, graph, width = len(view.requests), view.graph_rows, sum(widths)
    if m.backends[0] == "unified" or width > 128 and width not in (288, 576):
        return False
    if m.lean is not None:
        return m.lean
    mean = sum_context(view.requests) / rows
    if m.kind == "latent_attention":
        return graph >= 8 if graph else rows >= 8 and mean >= 4096
    tiles = -(-heads // min(16, heads // kv_heads))
    if graph:
        return tiles >= 4 and graph >= 16
    base, share = (16384 if tiles >= 16 else 65536, 2) if tiles >= 4 else (131072, 4)
    return mean >= max(4096, base // max(1, rows // share))


def _upcast(m: Module, view: BatchView, work: Work) -> Work:
    """`work`, of an attention, as Triton's kernels multiply on a gfx1250: Q by K in
    bf16, the weights by V in fp32. Its Lean kernel alone keeps the cache's format."""
    rows, prefill = view.requests, bool(view.prefill)
    if not m.upcast or m.backends[not prefill] == "aiter":
        return work
    total = sum(work.flops_by_format.values())
    if not prefill and _lean(m, view):
        flops = {m.fmt: total} if m.kind == "attention" else work.flops_by_format
        return dataclasses.replace(work, flops_by_format=flops)
    _, _, width, rope, *up = (*m.dims, 0) if m.kind == "attention" else m.dims
    fresh = m.backends[0] == "triton" and sum_context(rows) == sum_tokens(rows)
    keys, values = up[:2] if up and prefill and fresh else (width, width)
    each = total / (keys + rope + values)
    flops = {ACT: each * (keys + rope), "fp32": each * values}
    return dataclasses.replace(work, flops_by_format=flops)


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

    Each row's query is read in bf16, every head, its copy at `fmt` staying
    inside; each new token's key read in bf16 and written to the cache at
    `fmt` by the rank that owns it, by the fused RoPE writer or, for a NoPE
    indexer's (Kimi-K3.1's), `indexer_nope_quant_and_cache`, both norming the
    key on the way; the scoring's read of a key this rank wrote stays inside.
    A decode row scores every key before it, one product of the head dim a head
    at `fmt`, each request's keys read once: under DCP each rank its own share
    of them, then the group all-gathers each row's top-k scores in fp32
    (`dcp_decode_candidate_exchange_fused`). A prefill scores
    only where it runs sparse (`_sparse_prefill`): each row against every key
    before it, each request's keys read once, and each row's logits over its
    keys written in fp32 (`fp8_mqa_logits`), which its top k then reads
    (`_dsa_topk`); under DCP each rank its share of the rows, against every
    key, its own read from the cache and all-gathered over the group, and the
    group all-gathers the selections, an int32 an entry. A decode's logits and
    top k and the head weights are left out of this lower bound.

    Kimi-K3 Mono (`ATOM_MONO_ENABLE=1`, its default) runs a Kimi-K3.1 decode
    of at most 64 rows at TP8 as one launch a DSA layer
    (`atom/mono/dsa_indexer/`), `wq_b` and this scoring in it: under DCP over
    each rank's own keys, as priced here; without, each long row's keys split
    over the TP ranks, where this prices the original path, every rank
    scoring all of them."""
    heads, dim, top = m.dims
    dcp, key = m.ranks, dim * ELEMENT_BYTES[m.fmt]
    q = sum_tokens(view.requests)
    query = heads * dim * ELEMENT_BYTES[ACT]
    work = Work({}, q * query + q / dcp * (dim * ELEMENT_BYTES[ACT] + key))
    if rows := view.decode:
        n = sum_tokens(rows)
        moved = (sum_context(rows) - n) / dcp * key
        work += Work({m.fmt: 2 * heads * dim * _pairs(rows) / dcp}, moved)
        work += allgather(dcp, dcp * n * top * ELEMENT_BYTES["fp32"])
    if _sparse_prefill(rows := view.prefill, top):
        n, held, pairs = sum_tokens(rows), sum_context(rows), _pairs(rows) / dcp
        # The other ranks' new keys come in from outside.
        moved = (held - n / dcp) * key + pairs * ELEMENT_BYTES["fp32"]
        work += Work({m.fmt: 2 * heads * dim * pairs}, moved)
        if dcp > 1:
            work += Work({}, (held - n) / dcp * key) + allgather(dcp, held * key)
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
    exchanged, then read, as inputs from the other ranks, and combined into the
    rank's own heads. `packed` (`cp_lse_a2a`, a decode's and, by default, a "q"
    sparse prefill's), they are first read into a send buffer, which stays
    inside, as the attention's fp32 LSE it reads does; else (a "q" prefill's on
    the bf16 absorb's route past its tail, `cp_lse_a2a_head_major`) they go as
    the projection wrote them, the LSE in fp32, as many bytes."""
    sent = q * heads * dcp * (v + 2) * ELEMENT_BYTES[ACT]
    combined = Work({}, sent + q * heads * v * ELEMENT_BYTES[ACT])
    pack = Work({}, q * heads * dcp * v * ELEMENT_BYTES[ACT]) if packed else Work()
    return pack + all_to_all(dcp, sent) + combined


def _mla_up(m: Module, view: BatchView, tokens: int) -> Work:
    """MLA's up-projection of the latent KV, on a step of `tokens` rows.

    A decode step absorbs it into two fp8 batched GEMMs, one weight a head:
    each query's no-rope part into the latent width, and the attention's
    latent output out to the value width. A prefill step with no cached
    tokens runs the linear, at its formats, over its rows, which come in bf16
    from the KV norm: a quantized linear casts them itself. One with cached
    tokens gathers rows out of the cache into one product, the latent read
    at the cache's format `kv`, the product at the wider of that and the
    weight's, bf16 for an fp4 weight: every request's whole context, or past
    `chunk` cached tokens those alone, the new rows running the linear
    (`_chunked`). The one-pass gather writes bf16, the chunked one `kv_out`:
    fp8 where it feeds an fp8 prefill attention through FlyDSL's gather. Either
    also reads each row's rope once and writes it into every head's K, but for the
    zero lanes the attention slices off (`zero_rope`). A prefill's token graph holds
    the linear, on its every row, whatever its attention, outside the graph, gathers
    (`forward_prefill_split`).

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
        decoded = tokens - sum_tokens(view.prefill)
        work += _absorbed(decoded, heads * dcp, heads * dcp, nope, v, latent)
    if not (rows := view.prefill):
        return work
    if _sparse_prefill(rows, m.sparse[0] if m.sparse else 0):
        out = heads if dcp == 1 or _kv_transport(m, rows) else heads * dcp
        return work + _absorbed(sum_tokens(rows), heads, out, nope, v, latent)
    width, new = heads * (nope + v), sum_tokens(rows)
    cached = sum_context(rows) - new
    chunked = _chunked(m, rows, dcp)
    linear = new if not cached or chunked else 0
    gathered = cached + new - linear
    if view.graph_tokens:
        linear = tokens - sum_tokens(view.decode)
    if linear:
        work += gemm(linear, width, latent, m.act, m.fmt)
        unread = linear * latent * (ELEMENT_BYTES[ACT] - ELEMENT_BYTES[m.act])
        work += Work({}, unread, launches=int(m.act != ACT))
    if gathered:
        rate = _wider(m.kv, ACT if m.fmt == "fp4" else m.fmt)
        out = m.kv_out if chunked else ACT
        moved = gemm(gathered, width, latent, m.kv, m.fmt, out).bytes
        rope = gathered * m.rope * (not m.zero_rope)
        moved += rope * (ELEMENT_BYTES[m.kv] + heads * ELEMENT_BYTES[out])
        work += Work({rate: 2 * gathered * width * latent}, moved, launches=chunked)
    return work


def _absorbed(rows: int, into: int, out: int, nope: int, v: int, latent: int):
    """The absorbed up-projection's two fp8 batched GEMMs over `rows` rows,
    one weight a head: each query's no-rope part into the latent width at
    `into` heads, the latent output out to the value width at `out`."""
    work = grouped_gemm(rows * into, latent, nope, into, "fp8", "fp8")
    work += Work(launches=1)
    return work + grouped_gemm(rows * out, v, latent, out, "fp8", "fp8")


def routing_rows(view: BatchView, rows: int) -> tuple[int, int]:
    """Of `rows` rows the experts are handed, those routed to experts and the
    distinct tokens among them. On one rank (no `moe_routed_rows`), the step's own
    tokens: ATOM runs no expert on a row past them, a graph's pad row.
    Of a data-parallel gather's, its real rows, `moe_tokens`, or all `rows`
    where the view states none. A padded gather's pad rows route to no expert,
    an empty dummy's (`empty_dummies`) among them; a dummy that schedules its
    row (`group_dummies` without `empty_dummies`) routes it, token 0 at
    position 0, so together they reach one token's experts."""
    if view.moe_routed_rows is None:
        real = min(rows, sum_tokens(view.requests))
        return real, real
    if view.moe_tokens is None:
        return rows, rows
    dummies = 0 if view.empty_dummies else max(view.group_dummies - 1, 0)
    return min(rows, view.moe_tokens), min(rows, view.moe_tokens - dummies)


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
    entries each request reads once, the window's from its first query's on,
    summed; then the new queries' compressed entries, each of which an indexer
    scores, and each request's, summed."""
    seen = np.array([r.context_tokens for r in rows])
    query = np.array([r.query_tokens for r in rows])
    held = seen - query

    def span(**k) -> int:
        return int((_prefix(seen, **k) - _prefix(held, **k)).sum())

    keys = span(cap=window)
    read = int(np.minimum(seen, query + window - 1).sum()) if window else 0
    if not ratio:
        return keys, read, 0, 0
    entries = seen // ratio
    keys += span(ratio=ratio, cap=top)
    read += int((entries if top is None else np.minimum(entries, top)).sum())
    return keys, read, span(ratio=ratio), int(entries.sum())


def _alone(rows) -> list[RequestShape]:
    """`rows` with nothing cached before them."""
    return [RequestShape(r.query_tokens, r.query_tokens, r.decode) for r in rows]


def _windowed(m: Module, rows):
    """`rows` as the window of `m` sees them: a replayed tail's attend one another."""
    return _alone(rows) if m.replay and not any(r.decode for r in rows) else rows


def _index_lists(m: Module, view: BatchView) -> Work | None:
    """V4.1's index lists for a group of layers: the compressed entries its rows
    selected, their ids read at four bytes each, and the lists written. A prefill writes
    those entries and its windows' cached rows at the group's bytes an entry, and the
    windows' new rows at four. A decode writes one list of both at eight bytes, or two
    at four, the windows' once a step, in the launches that build the step's pointers.
    V4's, once a step, hold no selected entry: each compressed one is written once.
    A serial drafter's first pass reads the step's; each later one writes its own. At
    window 0 it is a request's row of block ids, one a block its `ratio` tokens fill,
    copied to each row of a decode that has more than one.
    A dummy, which attends nothing, builds none."""
    if view.dp_dummy or m.passes and view.graph_rows is None:
        return None
    ratio, top, window, size, step, *once = m.dims
    if not window and (view.prefill or sum_tokens(view.requests) == len(view.requests)):
        return None
    each = once[0] if once else 4 + (size if view.prefill else step)
    rows = _windowed(m, view.requests)
    picked = _sparse_reads(view.requests, 0, ratio, top)[0]
    near = _sparse_reads(rows, window, 0)[0]
    if view.prefill:
        own = _sparse_reads(_alone(rows), window, 0)[0]
        lists = each * picked + size * (near - own) + 4 * own
        return Work({}, lists // m.pcp)
    if step == 4 and m.kernels == 1 and not once:
        near = 0
    return Work({}, each * picked + step * near)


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


def _held_rows(rows, share: int) -> list[list[RequestShape]]:
    """`rows` as a token-parallel step's ranks hold them, `share` query rows each, in
    order, one request's after another's: one that straddles two ranks reads its keys on
    both."""
    ranks, end = {}, 0
    for r in rows:
        start, end = end, end + r.query_tokens
        for rank in range(start // share, (end - 1) // share + 1):
            last = min(end, (rank + 1) * share)
            own = last - max(start, rank * share)
            own = RequestShape(own, r.context_tokens - end + last, r.decode)
            ranks.setdefault(rank, []).append(own)
    return list(ranks.values())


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
    keys, read, _, _ = _sparse_reads(rows, window, 0)
    if whole:
        read = sum(min(r.context_tokens, window if r.decode else inf) for r in rows)
    moved = sum_tokens(rows) * 2 * heads * ELEMENT_BYTES[ACT]
    moved += read * 2 * kv_heads * ELEMENT_BYTES[m.fmt]
    return Work({_wider(ACT, m.fmt): 4 * heads * dim * keys}, moved * dim)


def _sparse_attention(m: Module, view: BatchView, tokens: int, share=1) -> Work:
    """V4's attention (`_sparse_products`) at Q's format `act` and the KV's
    `fmt`, at most the top `k` compressed entries where it has a top k, which
    an indexer scores where it has one, every compressed entry, or at most its
    `cap`, at `index`. Q is read at `act`, O written in bf16. A replayed tail's window
    is the last of its request's `tokens` new rows, its compressed entries its whole
    context's. Each key's id is read off the index lists at `size` bytes, but the top
    k's where this module's indexer writes them (a `cap` of None). V4.1's kernels
    share a request's scoring over `cp` ranks, or stop, past each entry count that
    `edges` holds for the step's rows, its pad rows too, a graph's even where `tokens`
    leaves them out. Where it holds None they share its rows instead, and the rank that
    reads the most is the price.

    On a prefill split over `share` ranks, the mean rank's share of it: its
    queries are one in `share` of the step's, each over its request's whole
    context, so it runs that share of the products and of the Q and O
    traffic. Each request's KV entries, read once on each rank its queries
    reach, are counted at that share too, a lower bound."""
    heads, dim, window, ratio, top, index_heads, index_dim = m.dims[:7]
    cap, size, cp, edges = m.dims[7:] + (0, 0, 1, ())[len(m.dims) - 7 :]
    near = rows = view.requests
    if m.replay and not view.decode:
        near = [RequestShape(rows[0].query_tokens, min(tokens, window), False)]
    work = _sparse_products(near, heads, dim, m.act, m.fmt, window, 0)
    work += _sparse_products(rows, heads, dim, m.act, m.fmt, 0, ratio, top or None)
    if ratio and index_heads:
        ran = (view.graph_rows or len(rows)) * max(r.query_tokens for r in rows)
        ran = view.decode_tokens or max(ran, tokens)  # an eager step's pad rows
        # Priced without its pads, a step may replay a graph Mono has no kernel for.
        at = edges and edges[min(ran, len(edges)) - 1]
        scorer, scored = (ratio, index_heads, index_dim, m.index, cap), rows
        if at is None:
            held = _held_rows(rows, ran // cp if ran <= len(edges) else ran)
            scored = max(held, key=lambda own: _index_scores(own, *scorer).bytes)
            at = ()
        for ranks in dict.fromkeys((1, cp)):
            past = (bisect.bisect_left(at, r.context_tokens // ratio) for r in scored)
            own = [r for r, n in zip(scored, past) if n % 2 == (ranks > 1)]
            if own:
                part = _index_scores(own, *scorer)
                flops = {f: n / ranks for f, n in part.flops_by_format.items()}
                work += Work(flops, part.bytes / ranks)
    if size:
        inside = _sparse_reads(near, window, 0)[0]
        new = near if m.replay else _alone(rows)
        new = 0 if view.decode else _sparse_reads(new, window, 0)[0]
        picked = 0 if cap is None else _sparse_reads(rows, 0, ratio, top or None)[0]
        work += Work({}, size * (picked + inside - new) + 4 * new)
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
    keys, read, _, _ = _sparse_reads(rows, width, 0)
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
    once at each KV head; Q is read at `act`, over fp8 KV in bf16, O written in bf16.

    Under indexer context parallelism over `dims[7]` ranks, a decode row
    (`_cp_index_topk_decode`) scores the group's index heads, every rank's,
    over this rank's one in that many of its context, the mean a lower bound
    on the busiest, then all-to-alls each head's local top `top`, an int64
    key each, to the rank that owns the head (`exchange_candidates`): its
    mailbox and its all-gather move no less. A prefill row scores as it does
    without it, at this rank's own index heads.

    In Mono's layer kernel, which `dims` names by its two more entries, only the
    requests and keys `_mono_scored` gives are scored.
    """
    heads, kv_heads, dim, top, block, index_heads, index_dim = m.dims[:7]
    rows = view.requests
    seen = np.array([r.context_tokens for r in rows])
    held = seen - np.array([r.query_tokens for r in rows])
    upto = _block_keys(seen, top, block)
    keys = int((upto - _block_keys(held, top, block)).sum())
    last = int((upto - _block_keys(np.maximum(seen - 1, 0), top, block)).sum())
    tokens = sum_tokens(rows)
    q = ACT if m.fmt == "fp8" else m.act
    moved = tokens * heads * dim * (ELEMENT_BYTES[q] + ELEMENT_BYTES[ACT])
    moved += last * 2 * kv_heads * dim * ELEMENT_BYTES[m.fmt]
    work = Work({_wider(m.act, m.fmt): 4 * heads * dim * keys}, moved)
    if not index_heads:
        return work
    q = "fp8" if m.index == "fp4" else ACT
    rate = _wider(m.index, "fp8" if view.prefill else q)
    cp = m.dims[7] if len(m.dims) > 7 and not view.prefill else 1
    each = _mono_scored(m, rows) if len(m.dims) > 8 else ((cp, rows),)
    for cp, rows in each:
        scored = index_heads * cp
        tokens = sum_tokens(rows)
        moved = tokens * scored * index_dim * ELEMENT_BYTES[q]
        moved += sum_context(rows) * index_dim * ELEMENT_BYTES[m.index] / cp
        work += Work({rate: 2 * index_heads * index_dim * _pairs(rows)}, moved)
        if cp > 1:
            work += all_to_all(cp, scored * tokens * top * 8)
    return work


def _mono_scored(m: Module, rows) -> Iterable[tuple[int, list]]:
    """The `rows` MiniMax-M3 Mono's layer kernel scores, at the keys it does, by the
    ranks that share those (`step_rows`, `scored_count`): none of a request of at most
    `top` blocks, all of which it attends, nor the last `dims[8]` blocks of another's.
    One past `dims[9]` blocks is shared over the `dims[7]` ranks, any other on this."""
    top, block, cp, pinned, most = (*m.dims[3:5], *m.dims[7:])
    shared: dict[int, list] = {}
    for r in rows:
        blocks = -(-r.context_tokens // block)
        if blocks > top:
            keys = dataclasses.replace(r, context_tokens=(blocks - pinned) * block)
            shared.setdefault(cp if blocks > most else 1, []).append(keys)
    return shared.items()


def _kpool_index(m: Module, view: BatchView) -> Work:
    """GLM-5-Next's k-pool indexer over the step's rows
    (`sparse_attn_indexer_kpool`): one key a `pool` tokens, pooled from the
    tokens' keys by their gate. Each token's key and pooling gate are read in
    bf16, once, and the pools the step completes written once, at `fmt`, the
    scoring's read of them staying inside.
    It scores its decode rows, and its prefill rows on a sparse prefill
    (`_sparse_prefill` past top k `top`): each such query against every
    pooled key before it, V4's indexer at ratio `pool` (`_index_scores`), at
    `fmt`, its Q read at `fmt` and each request's older pooled keys once. A prefill
    run dense scores nothing, as ATOM stages it no index rows. Its top-k over
    the pools, the selection it writes, the partial pool each request keeps
    and the scores' weights are left out of this lower bound."""
    heads, dim, pool, top = m.dims
    rows = view.requests
    scored, dense = view.decode, view.prefill
    if _sparse_prefill(dense, top):
        scored, dense = rows, ()
    # A scored request's keys, written here or read, are all in `_index_scores`.
    made = sum(r.context_tokens // pool - r.cached_tokens // pool for r in dense)
    moved = sum_tokens(rows) * 2 * dim * ELEMENT_BYTES[ACT]
    work = Work({}, moved + made * dim * ELEMENT_BYTES[m.fmt])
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
    return Work({_wider(m.act, m.fmt): 4 * heads * dim * keys}, moved)


def _markov(m: Module, tokens: int) -> Work:
    """DSpark's sampler over this rank's vocabulary shard, once for each of
    the block's positions: each request's Markov bias, the shard of a
    (vocabulary, rank) table times its previous token's row, added to the LM
    head's logits there and reduced to one (max, id) pair the TP group
    gathers, in fp32. A fourth dim: the LM head and every position run in one
    launch, which reads the table once and keeps the logits, so the write that
    the head's own product counts is taken back here."""
    vocab, rank, width, *fused = m.dims
    rows, act = tokens // width, ELEMENT_BYTES[ACT]
    moved = (vocab * rank + rows * vocab + rows * rank) * act
    if fused:
        moved = (vocab * rank / width - rows * vocab + rows * rank) * act
    pick = rows * 2 * ELEMENT_BYTES["fp32"] * m.ranks
    position = Work({ACT: 2 * rows * vocab * rank}, moved) + allgather(m.ranks, pick)
    return sum([position] * width, Work())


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
    rows of it as `moe_routed_rows`; a ValueError names a split that gives none.

    This rank's pair is its `dp_rank` slot of `BatchView.micro_batch_tokens`, or, unstated, the
    one pair that sums to its tokens. The step is cut at the first one's
    token count, a cut request's second part attending the first as history.
    Where one pair is named, a decode's, or a dummy's, may count pad rows past them. A
    prefilling rank pads none, so its pair sums to them exactly. ATOM cuts a padded
    decode at half its `running_bs`, between requests.

    Each holds its real rows alone, a lower bound, or one pad row where it has none,
    in a decode as long as the group's longest verify: it launches every kernel all
    the same. Beside a pad row, which routes to no expert, `moe_tokens` is the fewest
    real rows the group can run there, as long as each rank's verifies have one
    length: a rank of unlike ones can run fewer.
    """
    own, split = sum_tokens(view.requests), view.micro_batch_tokens
    pairs = list(zip(*split))
    if view.dp_rank is not None:
        pairs = pairs[view.dp_rank : view.dp_rank + 1]
    pads = len(pairs) == 1 and (view.dp_dummy or not view.prefill)
    pairs = [p for p in dict.fromkeys(pairs) if sum(p) == own or pads and sum(p) > own]
    if len(pairs) != 1:
        raise ValueError(
            f"the two-batch-overlap split {split} names no single "
            f"pair of micro-batches for this rank's {own} tokens"
        )
    left, halves, pad_tokens = pairs[0][0], ([], []), 1
    if sum(pairs[0]) > own and view.decode:
        bs = view.graph_rows or view.target_bs or len(view.requests)
        left = sum_tokens(view.requests[: bs // 2])
        pad_tokens = sum(pairs[0]) // bs
    for r in view.requests:
        first = min(left, r.query_tokens)
        left -= first
        if first:
            halves[0].append(RequestShape(first, r.cached_tokens + first, r.decode))
        if r.query_tokens > first:
            rest = r.query_tokens - first
            halves[1].append(RequestShape(rest, r.context_tokens, r.decode))
    real = own if len(split[0]) == 1 else view.moe_tokens
    pad = 0 if real is None else sum(map(sum, split)) - real
    a, b = (
        BatchView(
            tuple(h) or (RequestShape(pad_tokens, pad_tokens, not view.prefill),),
            moe_routed_rows=sum(t),
            moe_tokens=max(sum(t) - most, sum_tokens(h)) if pad > 0 else None,
        )
        # A rank fills its first micro-batch first: with verifies of one length, at most
        # half its pad rows are there.
        for h, t, most in zip(halves, split, (pad // 2, pad))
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
