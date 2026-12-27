# SPDX-License-Identifier: MIT
"""`compass fit ops`: a `price_list` from `measure ops`'s measurements.

    compass fit ops DIR... --store S --out D

Each DIR is a `measure ops --out` directory; each point its ops.jsonl, or with
`--plan` each round's and its plan.jsonl, lists as measured is read back from
S, where `measure ops` published it. A `--plan` run resumed into a DIR keeps
the rounds earlier runs wrote there, so DIR lists every run's points, and its
plan.jsonl lists the points it found already in S, measured at any layout
when their leaf runs on no process group (`bench.ops.point_key`). Every point must
name one model, platform and source root, and every line one parallel layout,
the layout of the run that listed it: the price list is published at that
`price_list` key under the readings the points ran under.

A leaf's family is its signature with the integers that follow the shape
masked. Among the points of one phase whose signatures match with every
integer masked, an integer position follows the shape when it holds one value
at each shape, a value not the same at every shape, and that value is a count
the point ran its leaf at or one more (`ran_counts`). Any other integer names
the leaf: the GEMMs of a decode step differ in N and K and share a family per
weight. A prefill that states a width ``W`` past its rows, where a padded step
runs its LM head and its drafter's later passes, ran a leaf that leads with W,
and not with its T or B, at W as its B, where `OpGraphBackend` asks such a
leaf; W is no count of any other leaf's, so points at two widths stay apart.
Where W is that prefill's T too, a leaf that leads with it may have run at
either B: a point its family reads at two places is left out, named in the
params' ``left_out``, and a run prices such a leaf there where either B gives
one answer. A prefill leaf's signature is read first by `prefill_leaf`, so a
leaf whose sizes DeepSeek-V4's sparse prefill derives from T is one family
over its token counts.

A point at a shape stating the rows its DP group's MoE gathers, ``G``, is
keyed by G only where its leaf holds them (`holds_g`): those points are
families of their own, their integers read among themselves. Any other leaf
runs on its own rows, as attention does, and its point is keyed as at the
shape less its G, in one family with the leaf's points at every G and at
none. A prefill point stating its real MoE rows (`measure ops --real`, ``R``)
is keyed apart from the every-row points, its family's head marked ``R``
(`_head`): its pad rows route to no expert, and its real ones drew at their
live reach where the run gave a reach table.

A family's dimensions are the shape's counts its masked integers follow, a
decode's B always, at its T where it states one (a drafter's own leaves at the
rows they ran, the step padded to B), ``G`` among them,
``pad``, the pad rows of a padded decode's MoE, or of a prefill's in its
family apart, where some point of the family states its real rows (`measure
ops`' ``R=``): the rows its ids route (`exchange.routed_rows`) less those, 0
at a point stating none, so a family over every rung lines its every-row
points up along B, and,
for a kind that depends on context as `measure ops`
decides (`exchange._dependent`, a prefill kind read as a prefill's first),
a prefill's B and the context: a decode point's ``context``, its longest
row's, after its rows' mean context in `PERMILLE` of it (``mean``) where some
point of the family has ragged rows, leaving out each uniform point whose rows
the KV pool cut, or a prefill point's rows' mean cached
tokens (`band`); and a prefill's B for a kind its rows move (``("rows",
op)``), its points of one T read across B as their family reads their
leaves (`prefill_leaf`). A decode leaf of such a kind that takes a
compress ``ratio``, a compressor, is read before its context at
``completes``, whether its point's
rows complete a compressed entry, then at ``past``, whether most rows that do
run past it (`completion`): the entry's attention runs only then, and costs
more where its rows go on into the next entry, so the cost alternates with
every row's context against the ratio, and each answer is read from points
alike. A collective's
points name their family themselves, `measure ops`'s `exchange`, but the DP
group's ``all_gatherv``'s and ``reduce_scatterv``'s is read from its leaf,
whatever family it stored, so an ``all_gatherv``'s points split by the kernel
each launched (`exchange.gatherv_path`), and one on RCCL's and a
``reduce_scatterv``'s by the rest of the split their leaf states
(`exchange.rest`), each rest a family of its own; its one
dimension is their message bytes; one apart along it is one row's bytes
(``row_bytes``, a decode's B or a prefill's T being its rows), when every point
moves that many bytes per row. Where ranks' row counts can differ (``all_gatherv``,
``reduce_scatterv``, MORI's dispatch and combine) it is one byte;
``all_gather_with_padding`` and ``reduce_scatter_with_unpadding`` pad every
rank to the same rows and keep one row. A MORI combine's bytes are read from
its leaf (`exchange.exchange`), the rows it moves: a point stored before
`exchange` sized it so keeps MORI's whole buffer. A MORI point at a shape
stating G is a family of its own, over EP times the rows its largest rank
sends (`exchange.exchange_at`), whatever family it stored. A point's kernels
are each kernel it launched, once, in the order of its first launch
(`exchange._launched`): a banded leaf whose context adds bands launches the
same kernels more often, and its time stays on one line. Points at one
coordinate, its other counts or contexts dropped, are one point at their mean
time where they launched the same kernels; else the coordinate is left out
(`fit`). `interpolate` prices a query at a measured point as
that point; between points, multilinearly over the neighbours that bracket it
along each dimension, when they all launched the same kernels. It declines
any other query: outside the measured range, with a neighbour missing, or
between neighbours that launched different kernels, naming the dimension, the
neighbours and their first differing kernel.

The report holds, for each point and dimension along which the point has a
measured neighbour on both sides, not both one away, the price the other
points of that line give it and its error; between neighbours one away, every
query is the point itself. A point that launched other kernels than the
neighbours it is priced from is a hidden band: no check of the neighbours'
kernels can see it. A hidden band or a point that reads over `LIMIT` off its
neighbours declines the two gaps beside it: its family lists the neighbours
under `declined` with its reason, for the price list's reader to answer only
the point between them; the line's other gaps interpolate. Every other
held-out point lists under `brackets` the neighbours it was priced from, and
an answer between them is validated. Per phase and operator the report gives
the median and largest error of the points that decline nothing.

`PriceList` is that reader: a run's first source for each leaf of an
`op_graph` (`backends.op_graph`).
"""

import argparse
import bisect
import functools
import itertools
import json
import re
import statistics
from pathlib import Path

from compass.cost.artifacts import ArtifactStore, Key, Kind
from compass.cost.artifacts.publishing import conditions, op_points, publish
from compass.cost.cost import CostTerm
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostSource
from compass.pricing.op.op_graph import (
    LISTED,
    PERMILLE,
    _ran_at_each,
    band,
    leading_counts,
)

PROG = "compass fit ops"
#: What a masked integer reads as in a family's signature.
MASK = "#"
#: What a prefill leaf's integer equal to its token count, or one more, reads as.
TOKENS = ("T", "T+1")
#: The largest held-out error a point may read and its gaps interpolate.
LIMIT = 0.05
#: The leaves a `PriceList` keeps the signatures of; past it, it forgets them.
SIGNED = 1 << 14
#: The dimensions a bound states by place, as `op_graph.OpGraphBackend._bound`
#: lays them out: (phase, T, B, G, context, last, real, largest, rows, group,
#: finals).
BOUND = (None, "T", "B", "G", "context")
#: Where a bound states its rows, `op_graph.counted_rows`.
ROWS = 8
#: Where a bound states every rank's rows its DP group's gather sends.
GROUP = 9
#: Where a bound states the prompts its DP group finishes (`BatchView.group_finals`).
FINALS = 10
#: The rows of a finishing prompt DeepSeek-V4.1's decoder tail runs, its
#: ``sliding_window`` (`bounded_replay.tail_width`), the real ones among them.
TAIL = 128
#: The held-out error a kind's reads on a path past the family's own points
#: may show, their mean absolute error and their net error, for the list to
#: answer on that path (`path_checks`, #5641's bar, ruled for #5878).
PATH_MEAN, PATH_NET = 0.10, 0.05
#: The fewest held-out reads a kind's verdict on a path stands on: fewer say
#: nothing of its error, and its queries there refuse as before.
PATH_READS = 20
#: How far off the line through its two neighbours, as a factor, a point of a
#: context line may lie before the lookup across kernels leaves it out.
OUTLIER = 2.0
#: The prefill MoE leaf read along its gathered rows (`moe_lines`).
MOE = "aiter.fused_moe_.default"
#: DeepSeek-V4.1's FP8 scorers and top-ks (`bench.ops.BANDED`): a prefill one
#: states its logits plane's width, the longest row's uncached tokens over the
#: compress ratio rounded up, in the arguments `WIDE_ARGS` and its metadata
#: strides, which its family masks (`_widthless`), so one family holds every
#: width over T, B and context.
WIDE_KINDS = (
    (
        "aiter.ops.flydsl.kernels.mqa_logits.fp8_paged_mqa_logits_gfx1250:"
        "flydsl_fp8_paged_mqa_logits_gfx1250"
    ),
    "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits",
    "aiter.ops.flydsl.topk.topk_per_row:flydsl_radix_topk_one_block",
    "aiter.ops.flydsl.topk.topk_per_row:flydsl_top_k_per_row_decode",
    "aiter._top_k_per_row_decode.default",
    "aiter_routed.top_k_per_row_decode.default",
)
WIDE_ARGS = ("max_model_len", "stride0")


class Declined(ValueError):
    """A query the price list does not answer, and why."""


class _Read(tuple):
    """`PriceList._lookup`'s answer past its family's own points: (ns,
    measured, validated), and how it was read."""

    detail = ""


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    p.add_argument("dirs", nargs="+", metavar="DIR", help="measure ops --out")
    p.add_argument("--store", required=True, help="the artifact store's root")
    p.add_argument("--out", required=True, help="where the readable copy goes")
    p.set_defaults(ptl=None)  # every point states its PTL state
    args = p.parse_args(argv)
    points, config, keyed = op_points(ArtifactStore(args.store), map(Path, args.dirs))
    params = fit(points)
    rows = held_out(params)
    report = {"points": len(points), "families": len(params["families"])}
    report |= {"by_op": summary(rows), "held_out": rows, "paths": params["paths"]}
    for op, line in report["by_op"].items():
        print(f"{op}: {line}")
    for path, by in params["paths"].items():
        for op, line in sorted(by.items()):
            print(f"{path} {op}: {line}")
    key = Key.of(Kind.PRICE_LIST, **keyed)
    command = " ".join([PROG, *argv])
    publish(args, command, key, conditions(config), params, report)


def _walk(x, f, n):
    """`x` with each integer replaced by `f(position, value)`, positions counted
    over keys in sorted order."""
    if isinstance(x, bool) or not isinstance(x, (int, dict, list)):
        return x
    if isinstance(x, int):
        n[0] += 1
        return f(n[0] - 1, x)
    if isinstance(x, dict):
        return {k: _walk(x[k], f, n) for k in sorted(x)}
    return [_walk(v, f, n) for v in x]


def _ints(sig) -> list[int]:
    got: list[int] = []
    _walk(sig, lambda i, v: got.append(v), [0])
    return got


def _text(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def prefill_leaf(leaf: dict, tokens: int, at=None, wide=False) -> tuple[dict, set]:
    """A prefill leaf's signature at `tokens` as `measure ops --plan` and `fit
    ops` key its family, and its marks: each metadata size of a kernel's (not an
    aten operator's) masked, as ATOM's runner sizes it from the batch, its value
    a mark; then each integer equal to `tokens` or one more, or with `at` each at
    a position it holds (`_tokens_at`), read as `TOKENS` says, marked "T". With
    `wide`, a banded scorer's or top-k's width is masked too (`_widthless`)."""
    # ponytail: the plan reads every int equal to T or T + 1 so, a stride of 1 at T = 1
    marks, kernel = set(), not leaf.get("op", "").startswith("aten.")
    if wide and leaf.get("op") in WIDE_KINDS:
        leaf = _widthless(leaf)

    def sized(x, inside=False):
        if isinstance(x, list):
            return [sized(v, inside) for v in x]
        if isinstance(x, dict):
            meta = kernel and x.get("role") == "metadata"
            return {k: sized(v, inside or meta and k == "shape") for k, v in x.items()}
        if inside and type(x) is int:
            marks.add(x)
            return MASK
        return x

    def read(i, v):
        if v - tokens not in (0, 1) or at is not None and i not in at:
            return v
        marks.add("T")
        return TOKENS[v - tokens]

    return _walk(sized(leaf), read, [0]), marks


def _widthless(leaf: dict) -> dict:
    """A banded scorer's or top-k's `leaf` (`WIDE_KINDS`) less its logits
    plane's width: its `WIDE_ARGS` and its metadata tensors' strides masked."""
    args = {}
    for k, v in leaf["args"].items():
        if k in WIDE_ARGS and type(v) is int:
            v = MASK
        elif isinstance(v, dict) and v.get("role") == "metadata" and "stride" in v:
            v = v | {"stride": [MASK] * len(v["stride"])}
        args[k] = v
    return leaf | {"args": args}


def _read(shape: str, leaf: str, at=(), wide=False) -> tuple[dict, set]:
    """`leaf`'s signature at `shape` as its family reads it, and its marks."""
    sig = json.loads(leaf)
    if not shape.startswith("prefill"):
        return sig, set()
    return prefill_leaf(sig, shape_counts(shape)["T"], at, wide)


def _tokens_at(members, wide=False) -> list[int]:
    """The positions `prefill_leaf` reads as T in a prefill skeleton's points:
    those whose values differ between shapes and are T or one more at a point
    that ran its leaf at one B (`ran_counts`), so not a constant nor a W."""
    each, held = [], {}
    for p in members:
        v = _ints(_read(p["shape"], p["leaf"], (), wide)[0])
        one = len(ran_counts(p["shape"], json.loads(p["leaf"]))) == 1
        each.append((v, shape_counts(p["shape"])["T"], one))
        held.setdefault(p["shape"], []).append(v)
    return [
        i
        for i in range(len(each[0][0]))
        if len({frozenset(v[i] for v in vs) for vs in held.values()}) > 1
        and any(one and v[i] - t in (0, 1) for v, t, one in each)
    ]


def skeleton(shape: str, leaf: str, at=(), wide=False) -> str:
    """`_head`, and `leaf`'s signature with every integer masked."""
    sig = _walk(_read(shape, leaf, at, wide)[0], lambda i, v: MASK, [0])
    return _text([_head(shape, leaf), sig])


def family(shape: str, leaf: str, free, at=(), wide=False) -> str:
    """`_head`, and `leaf`'s signature with the positions `free` holds
    masked: the integers that follow the shape."""
    sig = _walk(
        _read(shape, leaf, at, wide)[0], lambda i, v: MASK if i in free else v, [0]
    )
    return _text([_head(shape, leaf), sig])


def _head(shape: str, leaf: str) -> str:
    """The phase of `shape`, ``G`` after it where `leaf` holds the G `shape`
    states (`holds_g`), then ``R`` where a prefill `shape` states its real MoE
    rows (`_real_prefill`)."""
    held = holds_g(json.loads(leaf), shape_counts(shape).get("G"))
    return shape.split()[0] + " G" * held + " R" * _real_prefill(shape)


def _real_prefill(shape: str) -> bool:
    """Whether `shape` is a prefill's stating its real MoE rows (`--real`)."""
    return shape.startswith("prefill") and "R" in shape_counts(shape)


def holds_g(leaf: dict, gathered: int | None) -> bool:
    """Whether `leaf`, a leaf or its signature, runs on the `gathered` rows
    its DP group's MoE gathers, G: it leads with G or one more
    (`op_graph.leading_counts`). None states no G."""
    if gathered is None:
        return False
    leads = leading_counts(leaf)
    return any(type(n) is int and n - gathered in (0, 1) for n in leads)


def shape_counts(shape: str) -> dict:
    """The counts `shape` states, ``T`` and ``B`` for a prefill, ``B`` for a
    decode, and ``G`` when it states the rows its MoE gathers."""
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", shape)}


def ran_counts(shape: str, leaf: dict) -> list[dict]:
    """Each set of counts a point at `shape` may have run `leaf` at: `shape`'s,
    less the width ``W`` it states past its rows; a prefill's W, where a padded
    step runs its LM head and its drafter's later passes, is the B of a leaf
    that leads with W and not with its T or B, as `OpGraphBackend` asks such a
    leaf (`op_graph._ran_at`). Where W is the prefill's T too, a leaf that
    leads with it ran at either B (`op_graph._ran_at_each`). The real MoE rows
    ``R`` and the drafts ``V`` a decode's rows verify that a point states are
    none of its counts."""
    n = shape_counts(shape)
    width, _, _ = n.pop("W", None), n.pop("R", None), n.pop("V", None)
    if width is None or shape.startswith("decode"):
        return [n]
    rows, sets = ("prefill", n["T"], n["B"]), ({n["T"], n["B"]}, {width})
    each = _ran_at_each(leaf, (rows, rows[:2] + (width,), rows, sets))
    return [n | {"B": b} for _, _, b in each]


def _context(p) -> int:
    """A point's context: a decode point's ``context``, its longest row's; a
    prefill point's rows' mean cached tokens (`band`), else its ``context``,
    none when it states none."""
    from compass.pricing.op.exchange import _split

    if p["shape"].startswith("decode"):
        return _split(p["context"])[0]
    return band(p["rows"], False)[0] if "rows" in p else p["context"] or 0


def completion(rows, ratio: int) -> tuple[int, int]:
    """Whether some row of `rows`, each its query and context tokens, completes
    a compressed entry at `ratio`, its query tokens crossing a multiple of it,
    and whether more than half of the rows that do run past it, their context
    no multiple of it: 1 or 0 each."""
    done = [c % ratio for q, c, *_ in rows if c // ratio > (c - q) // ratio]
    return int(bool(done)), int(2 * sum(map(bool, done)) > len(done))


def fit(points) -> dict:
    """The price list's params: per skeleton, the integer positions that follow
    the shape, and per family, its dimensions and its points, each its
    coordinates, its cold time in ns and its kernels, and a collective's
    ``row_bytes``, None when its points move other bytes per row or when
    ranks' row counts can differ (``all_gatherv``, ``reduce_scatterv``, MORI's
    dispatch and combine), so a step may hold between two points' rows;
    ``all_gather_with_padding`` and ``reduce_scatter_with_unpadding`` pad
    every rank to the same rows and keep it; and ``left_out``, each point
    whose leaf may have run at two places in its family (`ran_counts`) or a
    compressor's stating no rows, by its shape, operator and why, and each
    coordinate whose points launched other kernels, by its family, operator,
    coordinates and why, a family left with no point dropped, and each point
    that reads 0 ns though its leaf dispatched kernels;
    ``tokens`` (`_tokens_at`); ``g_held_only``, true: G keys a family only
    where its leaf holds G (`_head`), which a list without it did for every
    leaf at a shape stating G; ``gatherv_path``, true: an ``all_gatherv``
    family holds the kernel its points launched, which a list without it
    did not; ``split_rest``, true: the DP group's exchanges on RCCL are
    keyed by their split's rest (`exchange.rest`), which a list without it
    did not; and ``widthless``, true: a prefill banded scorer's or top-k's
    family masks its logits plane's width (`_widthless`), which a list
    without it did not."""
    from compass.pricing.op.capture.peers import MORI
    from compass.pricing.op.exchange import (
        DP_GROUP,
        _dependent,
        _launched,
        _split,
        exchange,
        exchange_at,
        routed_rows,
    )

    # a prefill point at fewer real rows than its leaf's is not its rows' time
    dependent = _dependent(p for p in points if not _real_prefill(p["shape"]))
    groups: dict[str, list] = {}
    free_of, families, left_out = {}, {}, []
    for p in points:
        if "exchange" in p:  # a collective: one family over its message bytes
            fam, nbytes = p["exchange"]
            leaf, counts = json.loads(p["leaf"]), shape_counts(p["shape"])
            if p["op"] == f"{MORI}.combine":  # its input's, whatever it stored
                nbytes = exchange(leaf)[1]
            if p["op"] in DP_GROUP:  # by its kernel and split, whatever it stored
                fam = exchange(leaf)[0]
            # MORI's at a G apart, whatever family it stored
            fam, nbytes = exchange_at(leaf, [fam, nbytes], counts.get("G"))
            f = families.setdefault(
                fam,
                {"op": p["op"], "dims": ["bytes"], "points": {}, "row_bytes": set()},
            )
            f["points"].setdefault((nbytes,), []).append((p["cold_ns"], _launched(p)))
            gathered = p["op"].startswith(DP_GROUP + (MORI,))
            f["row_bytes"].add(
                None if gathered else nbytes / counts.get("T", counts["B"])
            )
        elif p["cold_ns"] == 0 and p.get("kernels"):
            why = "it reads 0 ns though its leaf dispatched kernels: no reading"
            left_out.append({"shape": p["shape"], "op": p["op"], "why": why})
        else:
            groups.setdefault(skeleton(p["shape"], p["leaf"], wide=True), []).append(p)
    # a prefill skeleton splits by where its positions read as T hold it
    t_at, refined = {}, {}
    for skel, members in groups.items():
        if skel.startswith('["prefill'):
            t_at[skel] = _tokens_at(members, wide=True)
        tokens = t_at.get(skel, ())
        for p in members:
            key = skeleton(p["shape"], p["leaf"], tokens, wide=True)
            refined.setdefault(key, (tokens, []))[1].append(p)
    for skel, (tokens, members) in refined.items():
        sigs = [json.loads(p["leaf"]) for p in members]
        ran = [ran_counts(p["shape"], sig) for p, sig in zip(members, sigs)]
        read = [_read(p["shape"], p["leaf"], tokens, wide=True) for p in members]
        at: dict[str, list] = {}
        for p, (sig, _), counts in zip(members, read, ran):
            at.setdefault(p["shape"], []).append((_ints(sig), counts))
        each = [got for vs in at.values() for got in vs]
        free_of[skel] = [
            i
            for i in range(len(each[0][0]))
            if all(len({v[i] for v, _ in vs}) == 1 for vs in at.values())
            and all(
                any(v[i] - c in (0, 1) for n in ns for c in n.values())
                for v, ns in each
            )
            and len({vs[0][0][i] for vs in at.values()}) > 1
        ]
        # a point that may have run its leaf at either B follows either
        follows = {
            k
            for i in free_of[skel]
            for k in ("T", "B", "G")
            if all(any(v[i] - n.get(k, -9) in (0, 1) for n in ns) for v, ns in each)
        } | read[0][1] & {"T"}
        sizes = {}  # a prefill whose masked sizes move at one B follows T too
        for (_, marks), ns in zip(read, ran):
            sizes.setdefault(ns[0].get("B"), set()).add(frozenset(marks - {"T"}))
        follows |= {"T"} if any(len(s) > 1 for s in sizes.values()) else set()
        ragged = {
            family(p["shape"], p["leaf"], free_of[skel], tokens, wide=True)
            for p in members
            if _split(p["context"])[1]
        }
        padded = {
            family(p["shape"], p["leaf"], free_of[skel], tokens, wide=True)
            for p in members
            if "R" in shape_counts(p["shape"])
        }
        for p, sig, ns in zip(members, sigs, ran):
            name = family(p["shape"], p["leaf"], free_of[skel], tokens, wide=True)
            at_p = ns[0] | {"context": _context(p)}
            if p["shape"].startswith("decode") and "T" in at_p:
                at_p["B"] = at_p.pop("T")  # a drafter's own rows, padded to B
            moves = dependent.get(p["op"], True)
            if "T" in at_p:
                moves = dependent.get(("prefill", p["op"]), moves)
            dims = ["B"]  # a decode step's graph is per B
            if "T" in at_p:
                dims = [d for d in ("T", "B") if d in follows or moves]
                if "B" not in dims and dependent.get(("rows", p["op"]), False):
                    dims.append("B")
            dims += ["G"] if "G" in follows else []
            if name in padded:  # a padded decode's MoE: its pad rows, 0 at every row
                dims.append("pad")
                real = shape_counts(p["shape"]).get("R")
                rows = routed_rows(json.loads(p["leaf"]))
                at_p["pad"] = 0 if real is None else rows - real
            if moves and "T" not in at_p:  # a decode point, read at its mean too
                # a uniform point whose rows the KV pool cut holds a mean its
                # context does not name: a family with ragged points leaves it out
                mean = _split(p["context"])[1]
                cut = len({r[1] - r[0] for r in p.get("rows", ())}) > 1
                if not mean and cut and name in ragged:
                    continue
                dims.append("mean")
                at_p["mean"] = mean or PERMILLE
                if ratio := sig["args"].get("ratio"):  # a compressor
                    if "rows" not in p:  # measured before points stated them
                        why = "a compressor's point states no rows to read it at"
                        left_out.append(
                            {"shape": p["shape"], "op": p["op"], "why": why}
                        )
                        continue
                    dims += ["completes", "past"]
                    at_p["completes"], at_p["past"] = completion(p["rows"], ratio)
            dims += ["context"] if moves else []
            if _real_prefill(p["shape"]):  # measured at one B and context
                dims = [d for d in dims if d not in ("B", "context")]
            if len({tuple(n.get(d) for d in dims) for n in ns}) > 1:
                left_out.append(
                    {"shape": p["shape"], "op": p["op"], "why": _either(ns)}
                )
                continue
            f = families.setdefault(name, {"op": p["op"], "dims": dims, "points": {}})
            got = f["points"].setdefault(tuple(at_p[d] for d in dims), [])
            got.append((p["cold_ns"], _launched(p)))
    for name, f in families.items():
        if "mean" in f["dims"]:  # rows measured alike only: read by max alone
            i = f["dims"].index("mean")
            if {c[i] for c in f["points"]} == {PERMILLE}:
                f["dims"].pop(i)
                f["points"] = {c[:i] + c[i + 1 :]: v for c, v in f["points"].items()}
        merged = []
        for c, got in f["points"].items():
            kernels = {tuple(k) for _, k in got}
            if len(kernels) > 1:
                why = (
                    f"its points at {f['dims']} = {list(c)} launched "
                    f"{len(kernels)} kernel sets: no one price stands there"
                )
                gone = {"family": name, "op": f["op"], "at": list(c), "why": why}
                left_out.append(gone)
                continue
            merged.append([list(c), statistics.mean(ns for ns, _ in got), got[0][1]])
        f["points"] = merged
        if "row_bytes" in f:
            one = f["row_bytes"]
            f["row_bytes"] = one.pop() if len(one) == 1 else None
    for name in [n for n, f in families.items() if not f["points"]]:
        del families[name]  # its leaves are priced as an unmeasured signature's
    return {
        "free": free_of,
        "tokens": t_at,
        "g_held_only": True,
        "gatherv_path": True,
        "split_rest": True,
        "widthless": True,
        "families": families,
        "left_out": left_out,
    }


def _either(counts) -> str:
    """Why a leaf that may have run at each of `counts` is read at none."""
    ran = " or ".join(
        " ".join(f"{k}={v}" for k, v in n.items() if v is not None) for n in counts
    )
    return f"it leads with its T, a count of its width too, so it ran at {ran}"


def interpolate(points: dict, at: tuple, dims):
    """The time at `at` over `points`, {coordinates: (ns, kernels)}, and the
    kernels it was priced from, multilinear over `dims` in order."""
    return _interpolate(levels(points), at, dims)


def levels(points: dict):
    """`points`, {coordinates: value}, as nested levels: at no coordinates the
    value, else the first coordinate's values in order and, by each, the level
    of the points that hold it, their coordinates less it."""
    if () in points:
        return points[()]
    by: dict = {}
    for c, p in points.items():
        by.setdefault(c[0], {})[c[1:]] = p
    return sorted(by), {v: levels(line) for v, line in by.items()}


def _interpolate(level, at: tuple, dims):
    """`interpolate` over a family's `levels`."""
    if not dims:
        return level
    (values, lines), x = level, at[0]
    i, j = bisect.bisect_right(values, x), bisect.bisect_left(values, x)
    lo = values[i - 1] if i and values[i - 1] <= x else None
    hi = values[j] if j < len(values) and values[j] >= x else None
    if lo is None or hi is None:
        raise Declined(
            f"{dims[0]} = {x} is outside the measured {values[0]} to {values[-1]}"
        )
    ends = []
    for v in sorted({lo, hi}):
        try:
            ends.append(_interpolate(lines[v], at[1:], dims[1:]))
        except Declined as why:
            raise Declined(f"at {dims[0]} = {v}, {why}") from None
    if len(ends) == 1:
        return ends[0]
    (a, ka), (b, kb) = ends
    if ka != kb:
        first = next(p for p in itertools.zip_longest(ka, kb) if p[0] != p[1])
        raise Declined(
            f"{dims[0]} = {x} lies between {lo} and {hi}, which launched different "
            f"kernels: {first[0]} and {first[1]}"
        )
    w = (x - lo) / (hi - lo)
    return a + (b - a) * w, ka


def held_out(params) -> list[dict]:
    """Each point priced along each dimension by the other points of its line,
    where it has a neighbour on both sides and they are not both one away (a
    collective's `row_bytes` away); a hidden band is a point whose kernels are
    not the ones its neighbours launched. Each family gets its `declined`
    gaps, [dimension, the other coordinates, low, high, reason]: the
    neighbours of a hidden band, of a point with an error over `LIMIT`, or of
    a coordinate `fit` left out for its points' kernels; and
    its `brackets`, [dimension, the other coordinates, low, high], the
    neighbours each other point was priced from. The params get each path past
    a family's own points and how each kind reads on it (`path_checks`)."""
    mixed: dict[str, set] = {}
    for gone in params["left_out"]:
        if "family" in gone:  # its points launched other kernels
            mixed.setdefault(gone["family"], set()).add(tuple(gone["at"]))
    rows = []
    for name, f in params["families"].items():
        points = {tuple(c): (ns, k) for c, ns, k in f["points"]}
        f["declined"], f["brackets"] = [], []
        left = mixed.get(name, set())  # no one price stands there
        for c in [*points, *left]:
            for i, dim in enumerate(f["dims"]):
                rest = c[:i] + c[i + 1 :]
                line = {
                    (x[i],): points[x]
                    for x in points
                    if x != c and x[:i] + x[i + 1 :] == rest
                }
                xs = [x for (x,) in line]
                if not (xs and min(xs) < c[i] < max(xs)):
                    continue
                gap = [dim, list(rest), max(x for x in xs if x < c[i])]
                gap.append(min(x for x in xs if x > c[i]))
                if c in left:
                    why = f"the points at {dim} = {c[i]} launched other kernels"
                    f["declined"].append([*gap, why])
                    continue
                one = f.get("row_bytes") or 1
                if c[i] - one in xs and c[i] + one in xs:
                    continue
                ns, own = points[c]
                row = {"op": f["op"], "phase": json.loads(name)[0], "dim": dim}
                row |= {"at": list(c), "measured_ns": ns}
                try:
                    priced, kernels = interpolate(line, (c[i],), [dim])
                except Declined as e:
                    rows.append(row | {"declined": str(e), "declines": False})
                    continue
                row |= {
                    "priced_ns": priced,
                    "error": priced / ns - 1 if ns else None,
                    "hidden_band": kernels != own,
                }
                bad = row["hidden_band"] and "launched other kernels than"
                if not bad and abs(row["error"] or 0) > LIMIT:
                    bad = f"reads {row['error']:+.1%} off"
                if bad:
                    f["declined"].append([*gap, f"{dim} = {c[i]} {bad} its neighbours"])
                else:
                    f["brackets"].append(gap)
                rows.append(row | {"declines": bool(bad)})
    params["paths"] = path_checks(params)
    return rows


def summary(rows) -> dict:
    """Per phase and operator: points held out, how many were declined between
    kernels or decline the gaps beside them, and the median and largest
    absolute error of the rest."""
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(f"{r['phase']} {r['op']}", []).append(r)
    out = {}
    for name, rs in sorted(by.items()):
        kept = [
            abs(r["error"])
            for r in rs
            if r.get("error") is not None and not r["declines"]
        ]
        out[name] = {"held_out": len(rs), "declined": sum("declined" in r for r in rs)}
        out[name] |= {"declining": sum(r["declines"] for r in rs)}
        if kept:
            out[name] |= {"median_error": statistics.median(kept)}
            out[name] |= {"max_error": max(kept)}
    return out


def _on_line(xs: list, ys: list, x) -> float:
    """The value at `x`, inside `xs`' range, linear between its neighbours."""
    j = bisect.bisect_left(xs, x)
    if xs[j] == x:
        return ys[j]
    w = (x - xs[j - 1]) / (xs[j] - xs[j - 1])
    return ys[j - 1] + (ys[j] - ys[j - 1]) * w


def _sound(line: dict) -> tuple[list, list, list]:
    """A line's coordinates in order and their ns, less each point a factor of
    over `OUTLIER` off the line through its two neighbours, worst first; and
    the coordinates left out."""
    xs = sorted(line)
    ys = [line[x] for x in xs]
    out = []
    while len(xs) > 2:
        off = []
        for i in range(1, len(xs) - 1):
            w = (xs[i] - xs[i - 1]) / (xs[i + 1] - xs[i - 1])
            y = ys[i - 1] + (ys[i + 1] - ys[i - 1]) * w
            off.append(max(y / ys[i], ys[i] / y) if y > 0 and ys[i] > 0 else 1.0)
        worst = max(range(len(off)), key=off.__getitem__)
        if off[worst] <= OUTLIER:
            break
        out.append(xs.pop(worst + 1))
        del ys[worst + 1]
    return xs, ys, out


def _line_dim(dims: list) -> int | None:
    """The index of the dimension a family's context lines are drawn at: its
    T, or a decode's mean; None where it has neither."""
    return next((i for i, d in enumerate(dims) if d in ("T", "mean")), None)


def context_lines(f: dict) -> dict[tuple, list]:
    """A family's lines over context, by its coordinates less its T (its mean)
    and its context: each (T, contexts, ns, contexts left out), by T
    (`_sound`); empty where its last dimension is no context."""
    if f["dims"][-1:] != ["context"]:
        return {}
    i, held = _line_dim(f["dims"]), {}
    for (*rest, x), ns, _ in f["points"]:
        t = 0 if i is None else rest.pop(i)
        held.setdefault(tuple(rest), {}).setdefault(t, {})[x] = ns
    return {
        rest: [(t, *_sound(by[t])) for t in sorted(by)] for rest, by in held.items()
    }


def across(
    lines: list, t, x, skip=None, own=True, cross=True
) -> tuple[float, tuple] | None:
    """The ns at `t` and context `x` off `lines` (`context_lines`, at one set
    of other coordinates), kernels not compared: with `own`, `t`'s own line
    where it holds `x`; else, with `cross`, linear along T between the
    nearest other line either side that holds it; and the lines read. None
    where no two lines hold it, or none outside them: the measured range.
    `skip` leaves a T's line out."""
    j = bisect.bisect_left(lines, t, key=lambda n: n[0])
    mine = lines[j] if j < len(lines) and lines[j][0] == t != skip else None
    if own and mine and mine[1][0] <= x <= mine[1][-1]:
        return _on_line(mine[1], mine[2], x), (mine,)
    if not cross:
        return None
    holds = lambda n: n[0] not in (skip, t) and n[1][0] <= x <= n[1][-1]
    above = next((n for n in lines[j:] if holds(n)), None)
    below = next((n for n in reversed(lines[:j]) if holds(n)), None)
    if above is None or below is None:
        return None
    a, b = _on_line(below[1], below[2], x), _on_line(above[1], above[2], x)
    return a + (b - a) * (t - below[0]) / (above[0] - below[0]), (below, above)


def _moe_rows(leaf) -> int | None:
    """A fused_moe_ leaf's gathered rows: its hidden states' first dimension."""
    try:
        return int(leaf["args"]["hidden_states"]["shape"][0])
    except (KeyError, TypeError, IndexError, ValueError):
        return None


def _moe_class(head: str, leaf: dict, n: int) -> str:
    """A prefill fused_moe_ family's class: its phase and signature, every
    integer equal to its gathered rows `n` masked."""
    return _text([head, _walk(leaf, lambda i, v: "N" if v == n else v, [0])])


def moe_lines(families: dict) -> dict[str, list]:
    """By class (`_moe_class`), the prefill fused_moe_ families' gathered rows
    in order, each with its points' mean ns and the kernels its first point
    launched; a family of real-row points apart (`_head`) holds none."""
    held: dict = {}
    for name, f in families.items():
        if f["op"] != MOE or not name.startswith('["prefill') or not f["points"]:
            continue
        head, leaf = json.loads(name)[:2]
        if head.endswith(" R") or not (n := _moe_rows(leaf)):
            continue
        got = held.setdefault(_moe_class(head, leaf, n), {}).setdefault(n, [])
        got += [(ns, k) for _, ns, k in f["points"]]
    return {
        c: [
            (n, statistics.mean(ns for ns, _ in by[n]), by[n][0][1]) for n in sorted(by)
        ]
        for c, by in held.items()
    }


def along_rows(line: list, n: int, skip=None) -> tuple[float, tuple] | None:
    """The ns at `n` gathered rows on a class's `line` (`moe_lines`), linear
    between its nearest rows either side, and those two; None outside its
    rows. `skip` leaves a row count out."""
    pts = [p for p in line if p[0] != skip]
    j = bisect.bisect_left(pts, n, key=lambda p: p[0])
    if j < len(pts) and pts[j][0] == n:
        return pts[j][1], (pts[j],)
    if j == 0 or j == len(pts):
        return None
    (a, ya, _), (b, yb, _) = pts[j - 1], pts[j]
    return ya + (yb - ya) * (n - a) / (b - a), (pts[j - 1], pts[j])


def path_checks(params) -> dict:
    """By path past a family's own points, each kind's reads with its points
    held out and whether the list answers on that path: ``across``, each line
    of a T (a decode's mean) held out whole and read off the others
    (`across`); ``own``, each point between two of its line's that launched
    other kernels, or inside a gap the fit declined, read off its own line
    less it; ``rows``, each gathered row count of a prefill fused_moe_
    class held out and read along the rest (`along_rows`). A kind answers on
    a path when its reads' mean absolute error is at most `PATH_MEAN` and
    their net error at most `PATH_NET`; each lists its points read, those no
    lines held, and both errors."""
    pairs: dict = {"across": {}, "own": {}, "rows": {}}
    for f in params["families"].values():
        lines, i = context_lines(f), _line_dim(f["dims"])
        raw = {}
        for (*rest, x), ns, kernels in f["points"] if lines else ():
            t = 0 if i is None else rest.pop(i)
            raw.setdefault((tuple(rest), t), {})[x] = ns, kernels
        gaps = [
            (tuple(r), lo, hi)
            for d, r, lo, hi, _ in f.get("declined", ())
            if d == "context"
        ]
        for (rest, t), line in raw.items():
            for x, (ns, _) in line.items():
                got = across(lines[rest], t, x, skip=t)
                pairs["across"].setdefault(f["op"], []).append(got and (got[0], ns))
            at = (*rest[:i], t, *rest[i:]) if i is not None else rest
            xs = sorted(line)
            for lo, x, hi in zip(
                xs, xs[1:], xs[2:]
            ):  # where a same-kernel read declines
                gap = any(r == at and a < x < b for r, a, b in gaps)
                if line[lo][1] == line[hi][1] and not gap:
                    continue
                sx, sy, _ = _sound({y: line[y][0] for y in xs if y != x})
                got = _on_line(sx, sy, x) if sx[0] < x < sx[-1] else None
                read = None if got is None else (got, line[x][0])
                pairs["own"].setdefault(f["op"], []).append(read)
    for line in moe_lines(params["families"]).values():
        for n, ns, _ in line:
            got = along_rows(line, n, skip=n)
            pairs["rows"].setdefault(MOE, []).append(got and (got[0], ns))
    return {
        path: {op: _verdict(read) for op, read in by.items()}
        for path, by in pairs.items()
    }


def _verdict(read: list) -> dict:
    """A kind's held-out reads, each (priced, measured) ns or None where no
    line held it: their count, those unread or reading 0 ns, which no
    relative error holds, their mean absolute and net errors, and whether
    they meet the bar on at least `PATH_READS` reads."""
    got = [r for r in read if r and r[1] > 0]
    if not got:
        return {"points": len(read), "unread": len(read), "answers": False}
    mean = statistics.mean(abs(p / m - 1) for p, m in got)
    net = sum(p for p, _ in got) / sum(m for _, m in got) - 1
    ok = len(got) >= PATH_READS and mean <= PATH_MEAN and abs(net) <= PATH_NET
    out = {"points": len(read), "unread": len(read) - len(got)}
    return out | {"mean_error": mean, "net_error": net, "answers": ok}


def live_rows(bound: tuple, leaf: dict) -> tuple[int, int] | None:
    """(gathered rows, real rows) of a prefill `bound`'s MoE `leaf` where its
    DP group runs it on pad rows: a replayed token graph's recorded part, its
    bound at the bucket stating the group's real gathered rows (``real``,
    `op_graph.OpGraphBackend._bound`), the leaf holding every rank's bucket of
    rows; a step at its own rows stating none, where its group's
    `BatchView.group_rows` are one bucket past them, at every rank's bucket
    (a mixed step's); a finishing prefill's decoder tail, the leaf holding
    `TAIL` rows a request of the group's widest batch on each rank, `TAIL` of
    them real a prompt the group finishes (`FINALS`). None else."""
    from compass.pricing.op.exchange import routed_rows

    group = bound[GROUP] if len(bound) > GROUP else None
    if bound[0] != "prefill" or not group:
        return None
    ranks, ran, real = len(group), routed_rows(leaf) or 0, bound[6]
    if real is not None and ran == ranks * bound[1]:  # a replay's recorded part
        return (ran, real) if real < ran else None
    own = bound[3] or ranks * bound[1]
    if real is None and own <= ran < own + ranks:  # the step's own rows
        bucket = group[0]
        if len(set(group)) == 1 and bound[1] <= bucket and own < ranks * bucket:
            return ranks * bucket, own
        return None
    finals = bound[FINALS] if len(bound) > FINALS else None
    if finals and ran and ran % (ranks * TAIL) == 0:
        return ran, min(TAIL * finals, ran)
    return None


class PriceList(CostSource):
    """`compass fit ops`'s params as a leaf's first source: its family queried
    at the step's count of each of its dimensions, ``context`` the bound's:
    a decode step's rows' max, a prefill's rows' mean cached tokens; ``mean``
    a decode step's rows' mean context over its B in `PERMILLE` of their max,
    where the family was measured on ragged rows; ``pad`` the rows a decode's
    MoE leaf routes less the real ones the bound states, 0 where it
    states none; a prefill `MOE` its group runs on pad rows (`live_rows`), a
    replayed token graph or a finishing decoder tail, in its family of points
    stating real rows (`_head`) at its gathered rows, ``pad`` those less its
    real rows and ``T`` its gathered over its ranks, priced as any other
    leaf where that family is not held or declines it; ``completes`` and
    ``past`` whether the rows the bound states
    last complete a compressed entry at the leaf's ratio and whether most that
    do run past it (`completion`); a collective's family
    (`exchange.exchange`) at its message bytes, MORI's at a step stating G
    its family apart, over EP times the rows its largest rank sends: the most
    tokens a rank of its DP group scheduled, where the bound states them after
    its real rows, else as the capture splits G; the DP group's
    ``all_gatherv`` and ``reduce_scatterv`` as its ranks send every rank's
    rows at the step (`exchange.at_rows`), where the bound states them
    (`GROUP`), else as its leaf's `sizes` state them, one on RCCL in the
    family of their split's rest (`exchange.rest`), declined, naming them,
    where they state none, and where the bound states its rows unknown. Any other leaf at a step
    stating G is read in a family keyed by G only where it holds G
    (`holds_g`), else in its family at its own rows; a list fitted without
    ``g_held_only`` (`fit`) declines one that holds G, one fitted without
    ``gatherv_path`` an ``all_gatherv``, and one fitted without
    ``split_rest`` a DP exchange its split's rest keys. A leaf asked at the list of
    bounds it may have run at (`op_graph._ran_at_each`) takes the answer they
    all give, and is declined, naming them, where they differ. It also
    declines inside a gap the fit declined, and prefill rows whose cached
    tokens from that mean to their max cross into another kernel, unless the
    leaf's kind reads past its family's own points (`path_checks`): a prefill
    `fused_moe_` along its gathered rows, then any kind off its own context
    line or the lines around it, each where its held-out reads meet the bar.
    It takes
    each item of a bound only where its answer reads it, so a caller can
    tell which items an answer read (`op_graph._Read`). An answer
    between points is validated when every line it interpolates along holds
    a bracket (`held_out`) around it; one whose rows' cached tokens differ
    was held out on no line, and is not."""

    name = LISTED

    def __init__(self, params: dict) -> None:
        self.params = params
        # ponytail: bounded by entries, not bytes; a decode query changes every
        # step, so only the last steps' answers come back
        self._family = functools.lru_cache(maxsize=1 << 14)(self._family)
        self._lookup = functools.lru_cache(maxsize=1 << 14)(self._lookup)
        self._term = functools.lru_cache(maxsize=1 << 14)(self._term)
        self._table = functools.cache(self._table)
        self._levels = functools.cache(self._levels)
        self._gaps = functools.cache(self._gaps)
        self._index = functools.cache(self._index)
        self._brackets = functools.cache(self._brackets)
        self._lines = functools.cache(self._lines)
        self._moe_lines = functools.cache(self._moe_lines)
        # By leaf object and rows, each entry holding its leaf so its id names it alone
        self._signed: dict[int, tuple] = {}

    def price(self, request: tuple) -> CostTerm | Refusal:
        from compass.pricing.op.capture.peers import MORI
        from compass.pricing.op.exchange import (
            DP_GROUP,
            GATHERV,
            exchange_at,
            rank_rows,
            routed_rows,
        )

        if isinstance(request[1], list):  # each bound it may have run at
            leaf, bounds, work = request
            got = [self.price((leaf, b, work)) for b in bounds]
            if all(g == got[0] for g in got):
                return got[0]
            ran = _either(dict(zip("TBG", b[1:4])) for b in bounds)
            return self.refuse(f"{leaf['op']}: {ran}")
        leaf, bound, _ = request  # as `BOUND` lays it out
        kind, phase = leaf["op"], bound[0]
        rows = bound[GROUP] if kind in DP_GROUP and len(bound) > GROUP else None
        if rows == ():
            why = "its record states no prefill token-graph bucket, so not the rows "
            return self.refuse(f"{kind}: {why}its ranks sent")
        ex, sig = self._sign(leaf, rows)
        if ex and kind.startswith(MORI) and bound[3] is not None:
            ex = exchange_at(leaf, ex, bound[3], bound[7] if len(bound) > 7 else None)
        if kind == GATHERV and "gatherv_path" not in self.params:
            why = "the price list keys it by no kernel it launched; refit it"
            return self.refuse(f"{kind}: {why}")
        split = json.loads(ex[0])[1] if kind in DP_GROUP else {}
        if "rest" in split and "split_rest" not in self.params:
            why = "the price list keys it by no split of its rows; refit it"
            return self.refuse(f"{kind}: {why}")
        if "rest" in split and split["rest"] is None:
            why = (
                f"its split {list(rows or rank_rows(leaf))} sets no rank apart "
                "from others within a row of each other"
            )
            return self.refuse(f"{kind}: {why}")
        shape = None  # a collective's family is no shape's
        if ex:  # a collective: its family over its message bytes
            name, at = ex[0], {"bytes": ex[1]}
            name = name if name in self.params["families"] else None
        elif phase == "prefill" and "tokens" not in self.params:
            why = "the price list keys prefill families as before; refit it"
            return self.refuse(f"{kind}: {why}")
        elif "g_held_only" not in self.params and holds_g(leaf, bound[3]):
            why = "the price list keys a leaf holding G as before; refit it"
            return self.refuse(f"{kind}: {why}")
        else:
            live = kind == MOE and phase == "prefill" and self._live(leaf, bound, sig)
            if live:  # on its group's pad rows too
                return self._term(kind, *live)
            # `_read`'s T, and G, which keys its family where the leaf holds it
            shape = f"{phase} T={bound[1]}" if phase == "prefill" else phase
            shape += "" if bound[3] is None else f" G={bound[3]}"
            name, at = self._family(shape, sig), {}
        if name is None and (got := self._rows(kind, shape, sig)) is not None:
            return self._term(kind, *got, got.detail)
        if name is None:
            why = "no point of its signature was measured"
            if "rest" in split:
                why = f"no point of its split's rest {split['rest']} was measured"
            return self.refuse(f"{kind}: {why}")
        dims, top = self.params["families"][name]["dims"], None
        at |= {d: bound[i] for i, d in enumerate(BOUND) if d in dims}
        if "pad" in dims:  # the rows it routes past the step's real ones
            real = bound[6:7]
            stated = real[0] if real else None
            at["pad"] = 0 if stated is None else routed_rows(leaf) - stated
        if "completes" in dims:  # a compressor, at how the step's rows complete
            rows = [row for row, n in bound[ROWS] for _ in range(n)]
            at["completes"], at["past"] = completion(rows, leaf["args"]["ratio"])
        if phase == "decode":
            if "mean" in dims:
                at["mean"] = PERMILLE * bound[5] / bound[4]
        elif dims[-1:] == ["context"] and bound[5] != at["context"]:
            top = bound[5]
        got = self._lookup(name, tuple(at[d] for d in dims), top)
        if (isinstance(got, str) or getattr(got, "detail", "")) and (
            rows := self._rows(kind, shape, sig)
        ):
            got = rows  # along its gathered rows before across kernels
        if isinstance(got, str):
            return self.refuse(f"{kind}: {got}")
        return self._term(kind, *got, getattr(got, "detail", ""))

    def _term(self, kind: str, ns: float, measured: bool, validated: bool, detail=""):
        """The term of a leaf of `kind` at `ns`, as `_lookup` read it."""
        method = Method.MEASURED if measured else Method.ESTIMATED
        why = Provenance(method, detail=detail, validated=validated)
        return CostTerm(f"op.{kind}", ns * 1e-9, why)

    def _live(self, leaf: dict, bound: tuple, sig: str) -> tuple | None:
        """`MOE`'s answer at the rows its group runs it on, pad rows among
        them (`live_rows`), off its family of points stating real rows; None
        where it runs its own rows or that family does not answer there."""
        from compass.pricing.op.exchange import routed_rows

        if (rows := live_rows(bound, leaf)) is None:
            return None
        gathered, real = rows
        shape = f"prefill T={bound[1]} G={routed_rows(leaf)} R={real}"
        if (name := self._family(shape, sig)) is None:
            return None
        at = {"T": gathered // len(bound[GROUP]), "G": gathered}
        at |= {"B": bound[2], "pad": gathered - real, "context": bound[4]}
        dims = self.params["families"][name]["dims"]
        got = self._lookup(name, tuple(at[d] for d in dims), None)
        said = f"at its group's {gathered} gathered rows, {real} of them real"
        return None if isinstance(got, str) else (*got, said)

    def _answers(self, path: str, kind: str) -> bool:
        """Whether the list reads `kind` on `path` (`path_checks`): never on
        a list fitted before the paths."""
        got = self.params.get("paths", {}).get(path, {}).get(kind)
        return bool(got and got["answers"])

    def _rows(self, kind: str, shape: str, sig: str) -> _Read | None:
        """A prefill fused_moe_ at a step stating G that no family of its
        own keys or brackets, read along its class's gathered rows
        (`moe_lines`, `along_rows`); None elsewhere, outside the class's rows,
        or for a list whose fused_moe_ reads on that path miss the bar."""
        if kind != MOE or " G=" not in (shape or "") or not self._answers("rows", kind):
            return None
        name = self._candidate(shape, sig)
        head, leaf = json.loads(name)[:2] if name else (None, None)
        n = leaf and _moe_rows(leaf)
        line = n and self._moe_lines().get(_moe_class(head, leaf, n))
        got = line and along_rows(line, n)
        if not got:
            return None
        ns, read = got
        out = _Read((ns, False, False))
        out.detail = "read along its gathered rows between " + " and ".join(
            str(r[0]) for r in read
        )
        if len({tuple(r[2]) for r in read}) > 1:
            out.detail += ", across kernels"
        return out

    def _moe_lines(self) -> dict:
        """The list's `moe_lines`."""
        return moe_lines(self.params["families"])

    def _across(self, name: str, at: tuple) -> _Read | None:
        """The ns at `at` where its family declines it, off its measured lines
        over context at `at`'s other coordinates (`context_lines`, `across`),
        kernels not compared; None where no two lines hold it, or for a list
        whose reads of the family's kind on that path miss the bar: its own
        line's (``own``) and the lines around it (``across``) each."""
        f = self.params["families"][name]
        own, cross = (self._answers(p, f.get("op")) for p in ("own", "across"))
        lines = (own or cross) and self._lines(name)
        if not lines:
            return None
        i = _line_dim(f["dims"])
        *rest, x = at
        t = 0 if i is None else rest.pop(i)
        got = across(lines.get(tuple(rest), []), t, x, own=own, cross=cross)
        if got is None:
            return None
        ns, read = got
        dim = f["dims"][i] if i is not None else "line"
        out = _Read((ns, False, False))
        out.detail = (
            f"read across kernels off the {dim} "
            + " and ".join(str(n[0]) for n in read)
            + f" lines at context {x}"
        )
        for n in read:
            if n[3]:
                out.detail += f", leaving out {dim} {n[0]}'s context {n[3]}"
        return out

    def _lines(self, name: str) -> dict:
        """A family's `context_lines`."""
        return context_lines(self.params["families"][name])

    def _sign(self, leaf: dict, rows=None) -> tuple:
        """`leaf`'s `exchange.exchange`, a DP exchange's where its ranks send
        `rows` when given (`exchange.at_rows`), and its `exchange.signature`
        when it is no collective, kept by leaf object and rows: a run asks
        each leaf of its graphs every step."""
        from compass.pricing.op.exchange import at_rows, exchange, signature

        key = id(leaf), rows
        got = self._signed.get(key)
        if got is None:
            if len(self._signed) >= SIGNED:
                self._signed.clear()
            ex = exchange(leaf if rows is None else at_rows(leaf, rows))
            got = self._signed[key] = (leaf, ex, None if ex else signature(leaf))
        return got[1:]

    def _family(self, shape: str, sig: str) -> str | None:
        """The family of a leaf of signature `sig` at `shape`, or None."""
        name = self._candidate(shape, sig)
        return name if name in self.params["families"] else None

    def _candidate(self, shape: str, sig: str) -> str | None:
        """The family a leaf of signature `sig` at `shape` reads, whether or
        not the list holds it; None where no point shares its skeleton."""
        wide = self.params.get("widthless", False)
        at = self.params.get("tokens", {}).get(skeleton(shape, sig, wide=wide), ())
        free = self.params["free"].get(skeleton(shape, sig, at, wide))
        return None if free is None else family(shape, sig, free, at, wide)

    def _lookup(self, name: str, at: tuple, top) -> tuple[float, bool, bool] | str:
        """The ns at `at`, whether it is a measured point and whether it is a
        validated estimate; or why not."""

        points, axes = self._table(name)
        ends = [at]
        if top is not None:
            inner = [v for v in axes[-1] if at[-1] < v < top]
            ends += [(*at[:-1], v) for v in [*inner, top]]
        try:
            got = [self._at(name, e) for e in ends]
        except Declined as why:
            return self._across(name, at) or str(why)
        other = next((k for _, k in got if k != got[0][1]), None)
        if other is not None and (read := self._across(name, at)) is not None:
            return read
        if other is not None:
            first = next(
                p for p in itertools.zip_longest(got[0][1], other) if p[0] != p[1]
            )
            return (
                f"its rows' cached tokens from {at[-1]} to {top} cross from "
                f"{first[0]} to {first[1]}"
            )
        measured = at in points and top is None
        validated = not measured and top is None and self._validated(name, at)
        return got[0][0], measured, validated

    def _table(self, name: str) -> tuple[dict, list]:
        """A family's points by coordinates, and each dimension's values."""
        f = self.params["families"][name]
        points = {tuple(c): (ns, k) for c, ns, k in f["points"]}
        return points, [sorted({c[i] for c in points}) for i in range(len(f["dims"]))]

    def _levels(self, name: str):
        """A family's points as `levels`, which `_at` interpolates over."""
        return levels(self._table(name)[0])

    def _gaps(self, name: str) -> tuple[dict, list[set]]:
        """A family's declined gaps, each its place in the fit's list, its
        low, high, reason and other coordinates, by its dimension's index and
        those coordinates, which `held_out` writes one per other dimension;
        and each dimension's measured values."""
        f, (_, axes) = self.params["families"][name], self._table(name)
        gaps: dict = {}
        for n, (dim, rest, lo, hi, why) in enumerate(f.get("declined", ())):
            key = f["dims"].index(dim), tuple(rest)
            gaps.setdefault(key, []).append((n, lo, hi, why, rest))
        return gaps, [set(a) for a in axes]

    def _index(self, name: str) -> dict:
        """Per leading coordinates of a family's points, the values its next
        dimension takes there, in order."""
        index: dict = {}
        for c in self._table(name)[0]:
            for i in range(len(c)):
                index.setdefault(c[:i], set()).add(c[i])
        return {lead: sorted(vs) for lead, vs in index.items()}

    def _near(self, name: str, at: tuple) -> list[set]:
        """Per dimension, `at`'s value when measured, else the values either
        side of it, among the points the earlier dimensions' values hold, as
        `interpolate` brackets it."""
        index, near = self._index(name), []
        for x in at:
            leads = itertools.product(*map(sorted, near))
            vs = sorted({v for lead in leads for v in index.get(lead, ())})
            i = bisect.bisect_left(vs, x)
            if i < len(vs) and vs[i] == x:
                near.append({x})
            else:
                near.append({vs[i - 1] if i else x, vs[i] if i < len(vs) else x})
        return near

    def _brackets(self, name: str) -> dict:
        """A family's brackets (`held_out`), each its low and high, by its
        dimension and the other coordinates."""
        held: dict = {}
        for d, rest, lo, hi in self.params["families"][name].get("brackets", ()):
            held.setdefault((d, tuple(rest)), []).append((lo, hi))
        return held

    def _validated(self, name: str, at: tuple) -> bool:
        """Whether every line `at` interpolates along holds a bracket around
        it: a line through `at`'s neighbours in the other dimensions that
        holds no point at `at`."""
        dims, (points, _) = self.params["families"][name]["dims"], self._table(name)
        near, held = self._near(name, at), self._brackets(name)
        return all(
            any(lo < x < hi for lo, hi in held.get((dims[i], rest), ()))
            for i, x in enumerate(at)
            for rest in itertools.product(*near[:i], *near[i + 1 :])
            if (*rest[:i], x, *rest[i:]) not in points
        )

    def _at(self, name: str, at: tuple):
        """`interpolate` at `at`, declining inside a gap the fit declined:
        one along a dimension `at` lies inside off its measured values, whose
        other coordinates are `at`'s, or a value bracketing it; of several,
        the first the fit lists. It reads only the gaps at those coordinates."""

        dims, (gaps, measured) = self.params["families"][name]["dims"], self._gaps(name)
        near, first = None, None
        for i, x in enumerate(at):
            if not gaps or x in measured[i]:
                continue
            if near is None:
                near = self._near(name, at)
            for others in itertools.product(*near[:i], *near[i + 1 :]):
                for n, lo, hi, why, rest in gaps.get((i, others), ()):
                    if lo < x < hi and (first is None or n < first[0]):
                        first = n, i, why, rest
        if first is not None:
            _, i, why, rest = first
            where = "".join(
                f" at {d} = {r}" for d, r in zip(dims[:i] + dims[i + 1 :], rest)
            )
            raise Declined(f"the fit declined {dims[i]}{where}: {why}")
        return _interpolate(self._levels(name), at, dims)
