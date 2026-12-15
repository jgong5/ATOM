# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Work primitives, and the attainable-peak roofline price of a piece of work.

A `Work` is what one pricing unit does, counted from its shapes alone: flops
per operand format, the compulsory bytes it moves (each input read once, each
output written once, nothing in between), and the collectives it joins. Works
add, so a unit's work is the sum of its primitives'. The price is

    max(t0, sum over formats of F / peak, M / BW(M), t_comm)

at the machine spec's attainable peaks: a format's rate is its `*_flops` times
its own derate, `BW(M)` reads the bandwidth curve, `t0` is the kernel floor,
and each collective costs one hop of link latency plus the least bytes a rank
must send under any algorithm, over its link bandwidth: the node's own
(`interconnect.intra_node`), or, for a group spanning nodes on a spec that
states it, the hop between a scale-up domain's nodes
(`interconnect.intra_domain`). A group of whole nodes there sends only the
least of its bytes that must leave a node over that hop, and the rest over
the node's own (`_spanning_seconds`). A matrix product takes
the rate of its wider operand format. A format the spec states no rate for is
refused by the spec, naming the field. A collective wider than the scale-up
domain is refused.

MoE work is priced in expectation under independent uniform routing:
`activated_experts` is how many of the experts a batch touches, and
`max_rank_load` the busiest expert-parallel rank's routed rows.
"""

from __future__ import annotations

import bisect
import dataclasses
import functools
from collections.abc import Mapping, Sequence
from math import comb

import numpy as np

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
    """One collective: the ranks in its group, the least bytes one rank sends
    under any algorithm, and its kind, which says how many of those bytes
    must leave a node when the group spans several (`node_share`); empty for
    a kind that says nothing of that, whose bytes all cross."""

    ranks: int
    bytes: float
    kind: str = ""


@dataclasses.dataclass(frozen=True)
class Work:
    """Flops by operand format, compulsory bytes, and the collectives joined."""

    flops_by_format: Mapping[str, float] = dataclasses.field(default_factory=dict)
    bytes: float = 0
    comm: tuple[Collective, ...] = ()

    def __add__(self, other: Work) -> Work:
        flops = dict(self.flops_by_format)
        for fmt, f in other.flops_by_format.items():
            flops[fmt] = flops.get(fmt, 0) + f
        return Work(flops, self.bytes + other.bytes, self.comm + other.comm)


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


def _collective(ranks: int, sent: float, kind: str) -> Work:
    return Work(comm=(Collective(ranks, sent, kind),)) if ranks > 1 else Work()


#: Kinds whose group can combine or share a node's data inside it before
#: any byte leaves the node, and the kind whose every byte has its own
#: destination rank.
GATHERING, EXCHANGE = ("allreduce", "allgather", "reduce_scatter"), "all_to_all"


def allreduce(ranks: int, nbytes: float) -> Work:
    """Each rank's `nbytes` buffer reduced into every rank: a rank sends at
    least `2 (N-1)/N` of it."""
    return _collective(ranks, 2 * (ranks - 1) / ranks * nbytes, "allreduce")


def allgather(ranks: int, nbytes: float) -> Work:
    """A gathered output of `nbytes` on every rank, `1/N` of it from each: a
    rank sends `(N-1)/N` of `nbytes`."""
    return _collective(ranks, (ranks - 1) / ranks * nbytes, "allgather")


def reduce_scatter(ranks: int, nbytes: float) -> Work:
    """Each rank's `nbytes` reduced into `1/N` of it per rank: a rank sends
    `(N-1)/N` of `nbytes`."""
    return _collective(ranks, (ranks - 1) / ranks * nbytes, "reduce_scatter")


def all_to_all(ranks: int, nbytes: float) -> Work:
    """Each rank's `nbytes` spread evenly over the group: a rank sends
    `(N-1)/N` of `nbytes`."""
    return _collective(ranks, (ranks - 1) / ranks * nbytes, EXCHANGE)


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


NODE_HOP = "interconnect.intra_node"
DOMAIN_HOP = "interconnect.intra_domain"


def spans_nodes(ranks: int, machine) -> bool:
    """Whether a group of `ranks` crosses a node boundary of a spec that states
    the hop between its domain's nodes: ATOM numbers ranks with TP innermost,
    so a TP, DCP or EP group, and a data-parallel group at TP 1, is a block of
    consecutive ranks starting at a multiple of its width, and every such
    block sits in one node exactly when the width divides the node's
    `device.count_per_node`. False on a spec with no such hop, which reads
    nothing more."""
    if f"{DOMAIN_HOP}.link_latency_s" not in machine.values:
        return False
    return machine.value("device.count_per_node") % ranks != 0


def _hop(c: Collective, machine) -> str:
    """The link `c` rides: the hop between nodes where its group spans them
    (`spans_nodes`), else the node's own."""
    return DOMAIN_HOP if spans_nodes(c.ranks, machine) else NODE_HOP


def node_share(c: Collective, nodes: int) -> float | None:
    """The share of `c`'s least bytes that must leave a node under any
    algorithm, its group `nodes` whole nodes of `N/G` ranks each; None for a
    kind that says nothing of it (`Collective.kind`).

    A gathering kind's node can first combine (all-reduce, reduce-scatter) or
    share (all-gather) its ranks' data inside it, so it sends out `(G-1)/G` of
    the buffer once, spread over its ranks: per rank `(G-1)/(N-1)` of the
    least bytes. A hierarchical algorithm does exactly that (in-node
    reduce-scatter, the shard all-reduced across nodes, in-node all-gather)
    and sends the flat least in all, so no algorithm sends fewer bytes across
    or in total. An exchange's bytes each have their rank: `(N-N/G)/(N-1)` of
    them are bound for other nodes."""
    if c.kind in GATHERING:
        return (nodes - 1) / (c.ranks - 1)
    if c.kind == EXCHANGE:
        return (c.ranks - c.ranks // nodes) / (c.ranks - 1)
    return None


def _nodes(c: Collective, machine) -> int | None:
    """The whole nodes a group spanning them fills (`spans_nodes`), whose
    bytes `node_share` splits; None for a group that straddles a node
    boundary unevenly, or a kind with no share."""
    per = machine.value("device.count_per_node")
    if c.ranks % per or node_share(c, c.ranks // per) is None:
        return None
    return c.ranks // per


#: A hop's leaves that set its rate, and the one that sets its latency.
RATE, LATENCY = ("link_bandwidth_bytes_per_s", "derate"), "link_latency_s"


def comm_fields(c: Collective, machine) -> list[str]:
    """The spec fields `_comm_seconds` reads to price `c`."""
    reads = [f"{NODE_HOP}.domain_devices"]
    if _hop(c, machine) == DOMAIN_HOP:
        reads.append("device.count_per_node")
        reads += [f"{DOMAIN_HOP}.{f}" for f in (*RATE, LATENCY)]
        if _nodes(c, machine) is not None:
            reads += [f"{NODE_HOP}.{f}" for f in ("topology", *RATE)]
        return reads
    leaves = ("topology", *RATE, LATENCY)
    return reads + [f"{NODE_HOP}.{f}" for f in leaves]


def _rate(link: str, machine, lanes: int = 1) -> float:
    """`link`'s attainable rate over `lanes` of its links."""
    rate = machine.value(f"{link}.link_bandwidth_bytes_per_s")
    return rate * (machine.value(f"{link}.derate") * lanes)


def _spanning_seconds(c: Collective, machine) -> float:
    """The seconds `c`'s bytes take where its group spans nodes.

    A group of whole nodes (`_nodes`) sends the share that must leave a node
    (`node_share`) over the hop between nodes, through its one port, and the
    rest over the node's own hop: through that same port in turn on a
    switched node, whose every send leaves by it, or beside it on a fully
    connected one, over its links to the node's other ranks. Any other group
    sends all its bytes over the hop between nodes."""
    nodes = _nodes(c, machine)
    if nodes is None:
        return c.bytes / _rate(DOMAIN_HOP, machine)
    share = node_share(c, nodes)
    across = c.bytes * share / _rate(DOMAIN_HOP, machine)
    if machine.value(f"{NODE_HOP}.topology") == "fully_connected":
        inside = c.bytes * (1 - share) / _rate(NODE_HOP, machine, c.ranks // nodes - 1)
        return max(across, inside)
    return across + c.bytes * (1 - share) / _rate(NODE_HOP, machine)


def _comm_seconds(c: Collective, machine) -> tuple[float, float]:
    """One hop, and the bytes over the rank's scale-up links: a fully connected
    group spreads them over its `N-1` links. A group spanning nodes pays the
    hop between them once, the farthest any of its bytes goes, and sends its
    bytes as `_spanning_seconds` says (`_hop`)."""
    domain = machine.value("interconnect.intra_node.domain_devices")
    if c.ranks > domain:
        raise ValueError(
            f"a collective over {c.ranks} ranks leaves the scale-up domain of "
            f"{domain} devices (`interconnect.intra_node.domain_devices`); "
            "only a collective inside it is priced"
        )
    link = _hop(c, machine)
    if link == DOMAIN_HOP:
        seconds = _spanning_seconds(c, machine)
    else:
        lanes = 1
        if machine.value(f"{link}.topology") == "fully_connected":
            lanes = c.ranks - 1
        seconds = c.bytes / _rate(link, machine, lanes)
    return machine.value(f"{link}.{LATENCY}"), seconds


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
        "floor": machine.value("device.kernel_floor_s"),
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
