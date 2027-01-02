# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A captured leaf's identity and its exchange between ranks, as `measure ops`
keys its points and `fit ops` reads them back: its `signature`, a collective's
family and message bytes (`exchange`, `exchange_at`), the kernel the DP
all-gather launches (`gatherv_path`), how the DP group's ranks split an
exchange's rows (`rank_rows`, `rest`, `at_rows`), the rows a routed leaf moves
and the top-k it routes (`routed_rows`, `routed_top_k`), which leaf kinds depend on context (`_dependent`), and the
digest of a reach table a point's key holds (`table_digest`)."""

import hashlib
import json
from collections import defaultdict

import torch

from compass.cost.artifacts import Key, Kind
from compass.cost.work import LAYER
from compass.pricing.op.capture.peers import COMM_FUSED, MORI
from compass.pricing.op.op_work import DP_GROUP, GATHERV

#: A window ring's five scalars, which DeepSeek-V4.1's window writes and index
#: builds take as its pool places a layer's ring, the capture's pool its own.
RING = "atom.model_ops.attentions.pool_layout.v4_pool_geometry:WindowParams"
#: The spread of a leaf's cold times across contexts, or a prefill leaf's
#: across rows, over the largest, past which its kind depends on them; a
#: repeat's spread stays within 4%.
CONTEXT_MOVES = 0.10
#: The spread of a leaf's cold times across contexts, or a prefill leaf's
#: across rows, in ns, at or under which its kind does not depend on them
#: whatever its share: one 3.5 us elementwise kernel on MI308X reads in two
#: modes about 0.5 us apart, either one at any shape.
CONTEXT_FLOOR_NS = 1000
#: Leaf kinds that exchange rows between ranks (`exchange`).
COLLECTIVES = (
    "atom.model_ops.moe:",
    "mori.ops.dispatch_combine:",
    "aiter.all_reduce_.",
    "_c10d_functional.all_",
    "_c10d_functional.broadcast.",
    "_c10d_functional.reduce_scatter",
)
# `GATHERV`, the DP all-gather, and `DP_GROUP`, the collectives every ATOM
# caller passes aiter's DP group, are `op_work`'s, which a backend reads.


def _ref(value) -> bool:
    return isinstance(value, dict) and value.keys() in ({"context"}, {"module"})


def signature(op: dict) -> str:
    """A leaf's identity across instances: its operator, arguments and outputs,
    a context key or module path by its kind alone, and so a string that names
    a layer or the call (`_unnamed`), a kernel's arguments less where its
    layer starts in one pool (`_unplaced`), and what the capture states beside
    its arguments when it states anything."""
    kernel = not op["op"].startswith("aten.")
    args = {
        s: _unplaced(_unnamed(s, v)) if kernel else _unnamed(s, v)
        for s, v in op["args"].items()
    }
    leaf = {"op": op["op"], "args": args, "out": op["out"]}
    leaf |= {"stated": op["stated"]} if "stated" in op else {}
    return json.dumps(leaf, sort_keys=True, separators=(",", ":"))


def _unnamed(slot, value):
    """`value`, the argument at `slot`, less the name of where its call runs: a
    context key or module path by its kind alone, and as ``{"layer": None}`` a
    string that holds a layer's path (`LAYER`) or that the call
    passes as ``prefix``, the name ATOM's trace marker (`mark_trace`) gives it,
    which DeepSeek-V4.1's compressor writes make of their layer's index. A
    kernel reaches a layer's state by a context key, which the capture records
    as one, so such a string only names the call; an empty ``prefix`` names
    nothing, and it and any other string, a mode a kernel runs in among them,
    stay as they are."""
    if _ref(value):
        return {k: None for k in value}
    if isinstance(value, str) and value and (slot == "prefix" or LAYER.search(value)):
        return {"layer": None}
    return value


def _unplaced(value):
    """`value`, an argument, less where its layer starts in one pool: each KV
    tensor in it sized None along its widest-strided dimension, the one a pool
    sizes (`_widest`), and a DeepSeek-V4.1 window ring (`RING`) with no
    ``ring_start``. A kernel reaches its KV by index, and DeepSeek-V4's layers
    each view one pool from a base row of their own on, so that size is where a
    layer starts in the pool, as a V4.1 layer's ring starts past the last
    one's: `_kv` binds the view by its layout alone, `_ring` the ring as its
    layer's of the point's pool, and a kernel's work (`op_work`) reads neither.
    An aten operator's KV argument is its whole operand, which `signature`
    keeps."""
    if isinstance(value, list):
        return [_unplaced(v) for v in value]
    if isinstance(value, dict) and value.get("object") == RING:
        state = [[k, None if k == "ring_start" else v] for k, v in value["state"]]
        return value | {"state": state}
    if isinstance(value, dict) and "object" in value:
        return value | {"state": _unplaced(value["state"])}
    if isinstance(value, dict) and value.get("role") == "kv" and value.get("shape"):
        shape = list(value["shape"])
        shape[_widest(shape, value["stride"])] = None
        return value | {"shape": shape}
    return value


def routed_rows(leaf: dict) -> int | None:
    """The rows of the expert ids a routed leaf reads or writes (`Stub._route`,
    `_routed_ids`); None where it has none."""
    ids = _routed_ids(leaf)
    return None if ids is None else ids["shape"][0]


def routed_top_k(leaf: dict) -> int | None:
    """The top-k a routed leaf routes: what it states, where aiter's table
    widens its expert ids with fused shared experts, else its ids' width
    (`_routed_ids`); None where it has none."""
    if (k := leaf.get("stated", {}).get("top_k")) is not None:
        return k
    ids = _routed_ids(leaf)
    return None if ids is None else ids["shape"][1]


def _routed_ids(leaf: dict) -> dict | None:
    """The spec of the expert ids a routed leaf reads or writes: its first
    two-dimensional int32 or int64 activation or metadata argument; None
    where it has none."""
    for _, spec in _specs(leaf["args"]):
        ids = spec["dtype"] in ("torch.int32", "torch.int64")
        if (
            ids
            and spec["role"] in ("activation", "metadata")
            and len(spec["shape"]) == 2
        ):
            return spec
    return None


def _split(context) -> tuple:
    """A point's context and its rows' mean context in permille of it, None
    when its rows hold it alike: a ragged decode point's context is the
    pair."""
    return tuple(context) if isinstance(context, (tuple, list)) else (context, None)


def at_rest(point) -> bool:
    """Whether an idle rank's dummy forward alone asks a `point`, as the plan that
    lists it marks it (`bench.ops.plan`): a busy rank's price is read from no such
    point. A plan from before the mark lists every point as a busy rank's."""
    return bool(point.get("idle"))


def _specs(args):
    """Each tensor argument in `args`, by its slot path."""
    return [(p, v) for p, v in _values(args) if isinstance(v, dict) and "role" in v]


def _values(args, path=""):
    """Each argument value in `args` by its slot path, `slot`, `slot.i` in a
    list, `slot.i.1` for an object's i-th attribute or item."""
    items = args.items() if isinstance(args, dict) else enumerate(args)
    for slot, value in items:
        where = f"{path}.{slot}" if path else str(slot)
        if isinstance(value, dict) and "object" in value:
            value = value["state"]
        if isinstance(value, list):
            yield from _values(value, where)
        else:
            yield where, value


def _mori_counts(op) -> tuple[int, int, int]:
    """MORI's dispatch or combine `op`'s rows from this rank, its ids', its EP
    width and the rows a rank receives at most, a dispatch's output's or a
    combine's input's."""
    args, combines = op["args"], op["op"].endswith(".combine")
    most = args["input"]["shape"][0] if combines else op["out"][0][0]
    return args["indices"]["shape"][0], args["num_ep_ranks"], most


def _widest(shape, stride) -> int:
    """The dimension of the widest stride, on a tie the first of size above one."""
    dims = [(s, n > 1, -i) for i, (n, s) in enumerate(zip(shape, stride))]
    return -max(dims, default=(0, 0, 0))[2]


def _dtype(text: str) -> torch.dtype:
    return getattr(torch, text.removeprefix("torch."))


def rank_rows(op: dict) -> list[int]:
    """Every rank's rows of the DP group's exchange `op` (`DP_GROUP`), in rank
    order: its `sizes`, else its own rows at every rank, as many ranks as its
    side holding every rank's rows holds."""
    if sizes := op["args"].get("sizes"):
        return list(sizes)
    tensors = [s for _, s in _specs(op["args"])]
    own, every = sorted((tensors[0]["shape"][0], op["out"][0][0]))
    return [own] * (every // own)


def rest(split) -> int | None:
    """The rest of `split`, every rank's rows of one DP exchange: the rows its
    ranks but one hold together, where setting that one apart leaves the
    others within a row of each other, the largest rank where that does so,
    else the smallest; None where neither does, a split that states no rest."""
    for odd in (max(split), min(split)):
        others = list(split)
        others.remove(odd)
        if max(others, default=0) - min(others, default=0) <= 1:
            return sum(others)
    return None


def at_rows(op: dict, rows) -> dict:
    """The DP group's exchange `op` (`DP_GROUP`) where its ranks send `rows`,
    each rank's in rank order, as a step's gather sends them: its `sizes`
    those, and its side holding every rank's rows, a gather's outputs or a
    reduce-scatter's input, their sum."""
    every, args = sum(rows), op["args"] | {"sizes": list(rows)}
    if op["op"] == GATHERV:
        return op | {"args": args, "out": [[every, *o[1:]] for o in op["out"]]}
    x = args["x"]
    return op | {"args": args | {"x": x | {"shape": [every, *x["shape"][1:]]}}}


def gatherv_path(op: dict) -> str:
    """The kernel the DP group's `all_gatherv` `op` launches: "aiter", aiter's
    own all-gatherv, while its largest rank's rows (`rank_rows`) times its
    tensors' row bytes are at most aiter's bytes a rank times its ranks; else
    "rccl", which aiter leaves a larger gather to
    (`CustomAllreduce.custom_all_gatherv`). It reads aiter's byte switch
    alone, so it names the kernel only off gfx1250 and on a group of 2, 4 or
    8 ranks: elsewhere aiter has no all-gatherv kernel and RCCL runs every
    gather, which it still names "aiter"."""
    import math

    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    tensors = [s for _, s in _specs(op["args"])]
    sizes = rank_rows(op)
    row = sum(math.prod(t["shape"][1:]) * _dtype(t["dtype"]).itemsize for t in tensors)
    most = CustomAllreduce._ALL_GATHERV_BYTES_PER_RANK * len(sizes)
    return "aiter" if max(sizes) * row <= most else "rccl"


def exchange(op: dict) -> list | None:
    """A collective leaf's family, decode and prefill alike, and its message
    bytes, the axis it is priced over: the family is its kind, each tensor
    argument's dtype and row width, its output rows' widths, its arguments
    neither tensors nor numbers, for the DP group's `all_gatherv` the kernel
    it launches (`gatherv_path`), and for one on RCCL and every
    `reduce_scatterv` the `rest` of its split (`rank_rows`), None where it
    states none: RCCL's time at one size moves with the split; the bytes the
    largest of its tensors and its outputs, at its first tensor's dtype, but a
    MORI combine's its input's, the rows it moves, since it returns MORI's
    whole buffer, as many rows at every width. None for any other leaf."""
    import math

    if not op["op"].startswith(COLLECTIVES):
        return None
    tensors = [s for _, s in _specs(op["args"])]
    size = _dtype(tensors[0]["dtype"]).itemsize
    sized, outs = tensors, op["out"]
    if op["op"] == f"{MORI}.combine":
        sized, outs = [op["args"]["input"]], []
    nbytes = max(
        [math.prod(t["shape"]) * _dtype(t["dtype"]).itemsize for t in sized]
        + [math.prod(o) * size for o in outs]
    )
    fam = {
        "op": op["op"],
        "tensors": [[t["dtype"], t["shape"][1:], t["stride"][1:]] for t in tensors],
        "out": [o[1:] for o in op["out"]],
        "flags": {s: v for s, v in op["args"].items() if isinstance(v, (bool, str))},
    }
    if op["op"] == GATHERV:
        fam["path"] = gatherv_path(op)
    if op["op"] in DP_GROUP and fam.get("path") != "aiter":
        fam["rest"] = rest(rank_rows(op))
    return [json.dumps(["exchange", fam], sort_keys=True), nbytes]


def exchange_at(op: dict, ex: list, gathered, largest=None) -> list:
    """`op`'s `exchange`, `ex`, at a shape whose MoE gathers `gathered` rows,
    G, or states none (None). MORI's dispatch or combine at a G is a family
    of its own (``exchange G``): its ranks send unlike rows, and it takes
    about what its largest sender sends, not G. Its bytes are those of EP
    times that sender's rows: `largest` where the caller states them, a
    run's step its DP group's most tokens, but never under this rank's; else
    the most `peers.split` gives a rank of G, as the capture splits it. `ex`
    for any other leaf or shape, and where `largest` of every rank make up G,
    as the ranks' padded rows of a micro-batch do: they send alike, as at a
    shape stating none."""
    if gathered is None or not op["op"].startswith(MORI):
        return ex
    from compass.pricing.op.capture.peers import split

    rows, ep, most = _mori_counts(op)
    if largest is None:  # the peers split the rest evenly
        largest = max(split(gathered, rows, gathered * ep // most))
    elif largest * ep == most:
        return ex
    fam, nbytes = json.loads(ex[0])[1], ex[1] // most * ep * max(largest, rows)
    return [json.dumps(["exchange G", fam], sort_keys=True), nbytes]


def _dependent(records) -> dict:
    """Whether each leaf kind timed at two contexts of one shape depends on
    context: its kernels differ there, or its cold times by more than
    `CONTEXT_MOVES` of the largest and `CONTEXT_FLOOR_NS`. A decode kind, read
    at two row contexts, is keyed by its name; a prefill kind, read fresh and
    over cached tokens, by ``("prefill", name)``. Keyed ``("rows", name)``,
    whether a prefill kind timed at two row counts of one token count and
    cached tokens moves with its rows, its points there compared by their
    leaves as their family reads them (`fit.ops.prefill_leaf`): ATOM's runner
    sizes a kernel's metadata from the rows, so one family's leaves differ by
    B. An idle rank's points (`at_rest`) judge its own price alone, keyed
    ``("idle", name)``, beside the busy ranks' points."""
    from compass.pricing.op.fit.ops import prefill_leaf, shape_counts

    records = list(records)
    rested = {r["op"] for r in records if at_rest(r)}
    by = defaultdict(list)
    for r in records:
        if "refused" in r:
            continue
        if r["shape"].startswith("decode"):
            if r["op"] in rested:
                by[("idle", r["op"]), r["shape"], r["leaf"]].append(r)
            if not at_rest(r):
                by[r["op"], r["shape"], r["leaf"]].append(r)
        else:
            by[("prefill", r["op"]), r["shape"], r["leaf"]].append(r)
            at = shape_counts(r["shape"])["T"], r["context"]
            leaf = prefill_leaf(json.loads(r["leaf"]), at[0])[0]
            by[("rows", r["op"]), at, json.dumps(leaf, sort_keys=True)].append(r)
    kinds = {}
    for (kind, *_), points in by.items():
        if len(points) > 1:
            cold = [p["cold_ns"] for p in points]
            kernels = {tuple(_launched(p)) for p in points}
            spread = max(cold) - min(cold)
            moved = spread > max(CONTEXT_MOVES * max(cold), CONTEXT_FLOOR_NS)
            kinds[kind] = kinds.get(kind, False) or moved or len(kernels) > 1
    for kind in [k for k in kinds if k[0] == "idle"]:  # read as a busy rank's is
        kinds[kind] |= kinds.get(kind[1], True)
    return kinds


def _launched(point) -> list:
    """The kernels a measured point's leaf launched, each once, in the order
    of its first launch: none at a point timed at 0 ns, whose graph captured
    no device work, so that a kernel its profiles named was another call's, as
    `_together`'s all-reduce can be. How often a kernel launched is no kernel
    change: a banded scorer or top-k launches its kernel once a band, and its
    bands grow with the context (`bench.ops._merged`)."""
    return list(dict.fromkeys(point["kernels"])) if point["cold_ns"] else []


#: How a leaf's `signature`, compact JSON, shows the process group it runs on:
#: an argument naming it, as aiter's all-reduces and fused all-reduce norms and
#: torch's functional collectives each take one; or an operator ATOM runs on
#: its TP group naming none, its all-reduce under two-batch overlap
#: (`atom.model_ops.module_dispatch_ops.tbo_all_reduce`), or aiter's
#: comm-fused MoE on its TP or DP group, which states the group's width alone.
ON_GROUP = ('"group_name":', '"op":"aiter.tbo_all_reduce.', f'"op":"{COMM_FUSED}"')


def on_group(leaf: str, collective=False) -> bool:
    """Whether the leaf of signature `leaf` runs on a process group: a
    `collective` (`exchange`), some of which the capture lifts with their
    group dropped, or one its signature shows on a group (`ON_GROUP`)."""
    return collective or any(mark in leaf for mark in ON_GROUP)


def point_key(
    fields, layout, shape, context, leaf, collective=False, reach=None
) -> Key:
    """The `op_measurement` key of the point `(shape, context, leaf)` measured
    at `fields`, its model, platform and source root, its digest holding the
    parallel `layout` only when the leaf runs on a process group (`on_group`):
    a group is named by its role (`tp:0`), not by its ranks, while any other
    leaf's signature holds the shapes the layout gives it, so its point
    answers at every layout; and `reach`, the digest of the reach table its
    expert ids were drawn at, where they were (`at_reach`)."""
    grouped = on_group(leaf, collective)
    point = point_digest(shape, context, leaf, layout if grouped else None, reach)
    return Key.of(Kind.OP_MEASUREMENT, **fields, point=point)


def point_digest(shape, context, leaf, layout=None, reach=None) -> str:
    """The digest of a point an `op_measurement` key holds, of `layout` and
    `reach` too when they are not None."""
    point = [str(shape), context, leaf] + ([] if layout is None else [layout])
    point += [] if reach is None else [{"reach": reach}]
    text = json.dumps(point, sort_keys=True).encode()
    return "sha256:" + hashlib.sha256(text).hexdigest()


def table_digest(text: str) -> str:
    """The digest of a reach table's JSON `text`, which a point drawn at it
    holds in its key (`point_digest`): its text's sha256."""
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()
