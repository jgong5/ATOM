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
over its token counts: a size equal to T or one more, and a size a fixed
multiple of T, two or more, where a quarter or more of the skeleton's points
hold one there (`_times_at`), as a ``[1, T, n]`` tensor's stride, an index
buffer of 128 T or a flat buffer of T rows' bytes do.

A family's dimensions are the shape's counts its masked integers follow, a
decode's B always, at its T where it states one (a drafter's own leaves at the
rows they ran, the step padded to B), the rows its MoE gathers, ``G``, where
every point states them and its masked integers follow them: a leaf that does
not read them, as attention does not, is read at any ``G``
(a shape that states no ``G`` gathers every rank's T, and is another family),
``pad``, the pad rows of a padded decode's MoE, where some point of the family
states its real rows (`measure ops`' ``R=``): the rows its ids route
(`bench.ops.routed_rows`) less those, 0 at a point stating none, so a family
over every rung lines its every-row points up along B, and,
for a kind that depends on context as `measure ops`
decides (`bench.ops._dependent`, a prefill kind read as a prefill's first),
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
points name their family themselves, `measure ops`'s `exchange`, and its one
dimension is their message bytes; one apart along it is one row's bytes
(``row_bytes``, a decode's B or a prefill's T being its rows), when every point
moves that many bytes per row. Where ranks' row counts can differ (``all_gatherv``,
``reduce_scatterv``, MORI's dispatch and combine) it is one byte;
``all_gather_with_padding`` and ``reduce_scatter_with_unpadding`` pad every
rank to the same rows and keep one row. A MORI combine's bytes are read from
its leaf (`bench.ops.exchange`), the rows it moves: a point stored before
`exchange` sized it so keeps MORI's whole buffer. A MORI point at a shape
stating G is a family of its own, over EP times the rows its largest rank
sends (`bench.ops.exchange_at`), whatever family it stored. Points at one
coordinate, its other counts or contexts dropped, are one point at their mean
time. `interpolate` prices a query at a measured point as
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

A pass timed in graph order (`measure ops --in-sequence`'s `IN_SEQUENCE`
points), a drafter's or its target's, is no family: the params hold, by a
decode pass's width, each kind's in-sequence over alone ratio
(`in_sequence`), the drafter's under ``in_sequence`` and the target's under
``target_in_sequence``, which a run prices that part's listed decode terms at
(`op_graph.OpGraphBackend`). The target's are read outside its two-stream
regions, whose forks and joins the list prices apart (``par.sync``), and
over its whole pass under ``target_in_sequence_whole``, which no run reads.
A prefill's pass is kept in the store alone: no run prices a prefill at a
ratio.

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
from compass.cost.cost import CostTerm
from compass.cost.provenance import Method, Provenance, Refusal
from compass.cost.resolver import CostSource
from compass.pricing.op.op_graph import (
    IN_SEQUENCE,
    LISTED,
    PERMILLE,
    _ran_at_each,
    band,
)
from compass.pricing.step.fit import publish
from compass.pricing.step.fit.samples import run_fields

PROG = "compass fit ops"
#: What a masked integer reads as in a family's signature.
MASK = "#"
#: What a prefill leaf's integer equal to its token count, or one more, reads as.
TOKENS = ("T", "T+1")
#: The share of a prefill skeleton's points, run at one B with T two or more,
#: that must hold a multiple of T at a position for it to read as one, and of
#: its points that may hold a count they state there, B or G, for it not to
#: (`_times_at`): one instance of a leaf may size a buffer from T beside
#: another's fixed buffer in one skeleton, and G is a multiple of T wherever
#: every DP rank runs T tokens.
TIMES_SHARE = 0.25
#: The largest held-out error a point may read and its gaps interpolate.
LIMIT = 0.05
#: The leaves a `PriceList` keeps the signatures of; past it, it forgets them.
SIGNED = 1 << 14
#: The dimensions a bound states by place, as `op_graph.OpGraphBackend._bound`
#: lays them out: (phase, T, B, G, context, last, real, largest, rows).
BOUND = (None, "T", "B", "G", "context")
#: Where a bound states its rows, `op_graph.counted_rows`.
ROWS = 8
#: Where a bound states every rank's rows its DP group's gather sends.
GROUP = 9


class Declined(ValueError):
    """A query the price list does not answer, and why."""


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    p.add_argument("dirs", nargs="+", metavar="DIR", help="measure ops --out")
    p.add_argument("--store", required=True, help="the artifact store's root")
    p.add_argument("--out", required=True, help="where the readable copy goes")
    p.set_defaults(ptl=None)  # every point states its PTL state
    args = p.parse_args(argv)
    points, config, keyed = read(ArtifactStore(args.store), map(Path, args.dirs))
    params = fit(points)
    rows = held_out(params)
    report = {"points": len(points), "families": len(params["families"])}
    report |= {"by_op": summary(rows), "held_out": rows}
    for op, line in report["by_op"].items():
        print(f"{op}: {line}")
    key = Key.of(Kind.PRICE_LIST, **keyed)
    command = " ".join([PROG, *argv])
    publish.publish(args, command, key, publish.conditions(config), params, report)


def read(store, dirs) -> tuple[list[dict], dict, dict]:
    """The measured points the ops.jsonl of `dirs` list, a `--plan` run's in
    each round<n> and its plan.jsonl, as `store` holds them, their
    configuration, and the `price_list` key fields they name: their model,
    platform and source root at the layout each line states."""
    points, keys, named, config = {}, {}, {}, None
    key_of = store.keys_by_token(Kind.OP_MEASUREMENT)
    for d in dirs:
        run = json.loads((d / "run.json").read_text())
        engine = json.loads((d / "engine.json").read_text())
        config = {**run_fields(run, d / "run.json"), "engine_config": engine}
        config |= {k: run[k] for k in ("stack", "host_key", "ptl")}
        lines = sorted(d.glob("round*/ops.jsonl")) or [d / "ops.jsonl"]
        lines += [d / "plan.jsonl"] if (d / "plan.jsonl").is_file() else []
        for line in itertools.chain(*(f.read_text().splitlines() for f in lines)):
            record = json.loads(line)
            if "refused" in record:
                continue
            if "layout" not in record:
                raise ValueError(
                    f"{d} lists {record['op']} at {record['shape']} with no "
                    "parallel layout: list it again by a `measure ops --plan` "
                    "run, whose plan.jsonl names each point it finds in the store"
                )
            if (token := record["token"]) not in keys:
                keys[token] = key = key_of(token)
                entry = store.read(key)
                rank = entry.topology.ranks()[0]
                points[key] = json.loads(entry.read_member("point", rank, "json"))
            fields = {k: v for k, v in keys[token].values.items() if k != "point"}
            fields |= record["layout"]
            named.setdefault(json.dumps(fields, sort_keys=True), d)
    if not points:
        raise ValueError("these directories list no measured point")
    if len(named) > 1:
        raise ValueError(
            f"the points name {len(named)} price lists, by key fields: "
            + "; ".join(f"{k} in {d}" for k, d in named.items())
        )
    return list(points.values()), config, json.loads(next(iter(named)))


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


def prefill_leaf(leaf: dict, tokens: int, at=None, times=()) -> tuple[dict, set]:
    """A prefill leaf's signature at `tokens` as `measure ops --plan` and `fit
    ops` key its family, and its marks: each metadata size of a kernel's (not an
    aten operator's) masked, as ATOM's runner sizes it from the batch, its value
    a mark; then each integer equal to `tokens` or one more, or with `at` each at
    a position it holds (`_tokens_at`), read as `TOKENS` says, marked "T"; and
    each at a position `times` holds (`_times_at`) that is `tokens` times k, k two
    or more, read as "<k>T", marked "T"."""
    # ponytail: the plan reads every int equal to T or T + 1 so, a stride of 1 at T = 1
    marks, kernel = set(), not leaf.get("op", "").startswith("aten.")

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
        if i in times and tokens and v >= 2 * tokens and v % tokens == 0:
            marks.add("T")
            return f"{v // tokens}T"
        if v - tokens not in (0, 1) or at is not None and i not in at:
            return v
        marks.add("T")
        return TOKENS[v - tokens]

    return _walk(sized(leaf), read, [0]), marks


def _read(shape: str, leaf: str, at=(), times=()) -> tuple[dict, set]:
    """`leaf`'s signature at `shape` as its family reads it, and its marks."""
    sig = json.loads(leaf)
    if not shape.startswith("prefill"):
        return sig, set()
    return prefill_leaf(sig, shape_counts(shape)["T"], at, times)


def _point_ints(members) -> tuple[list, dict]:
    """A prefill skeleton's points' integers, each with its T and the counts
    it may have run its leaf at (`ran_counts`), and by shape the points'
    integers."""
    each, held = [], {}
    for p in members:
        v = _ints(_read(p["shape"], p["leaf"])[0])
        ns = ran_counts(p["shape"], json.loads(p["leaf"]))
        each.append((v, shape_counts(p["shape"])["T"], ns))
        held.setdefault(p["shape"], []).append(v)
    return each, held


def _moving(held, i) -> bool:
    """Whether position `i` holds other values at two shapes."""
    return len({frozenset(v[i] for v in vs) for vs in held.values()}) > 1


def _tokens_at(members) -> list[int]:
    """The positions `prefill_leaf` reads as T in a prefill skeleton's points:
    those whose values differ between shapes and are T or one more at a point
    that ran its leaf at one B (`ran_counts`), so not a constant nor a W."""
    each, held = _point_ints(members)
    return [
        i
        for i in range(len(each[0][0]))
        if _moving(held, i)
        and any(len(ns) == 1 and v[i] - t in (0, 1) for v, t, ns in each)
    ]


def _times_at(members, plain) -> list[int]:
    """The positions `prefill_leaf` reads as a multiple of T in a prefill
    skeleton's points: those not read as T (`plain`), whose values differ
    between shapes and are a multiple of T, two or more, at `TIMES_SHARE` or
    more of its points that ran their leaf at one B with T two or more, and
    hold a count they state, B or G or one more, at fewer than `TIMES_SHARE`
    of its points: that count's. Each point reads such a position where it
    holds a multiple, so an instance whose buffer there is fixed keeps its
    integer."""
    each, held = _point_ints(members)
    out = []
    for i in range(len(each[0][0])):
        if i in plain or not _moving(held, i):
            continue
        at = [(v[i], t) for v, t, ns in each if len(ns) == 1 and t >= 2]
        hits = sum(x >= 2 * t and x % t == 0 for x, t in at)
        counted = sum(
            any(v[i] - c in (0, 1) for n in ns for k, c in n.items() if k != "T")
            for v, _, ns in each
        )
        if at and hits >= TIMES_SHARE * len(at) and counted < TIMES_SHARE * len(each):
            out.append(i)
    return out


def skeleton(shape: str, leaf: str, at=(), times=()) -> str:
    """The phase of `shape` and `leaf`'s signature with every integer masked."""
    sig = _walk(_read(shape, leaf, at, times)[0], lambda i, v: MASK, [0])
    return _text([shape.split()[0], sig])


def family(shape: str, leaf: str, free, at=(), times=()) -> str:
    """The phase of `shape`, ``G`` after it when `shape` states one, and
    `leaf`'s signature with the positions `free` holds masked: the integers
    that follow the shape."""
    sig = _walk(
        _read(shape, leaf, at, times)[0], lambda i, v: MASK if i in free else v, [0]
    )
    head = shape.split()[0] + (" G" if "G" in shape_counts(shape) else "")
    return _text([head, sig])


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
    from compass.engines.atom.bench.ops import _split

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
    coordinate whose points launched other kernels, by its family, operator
    and why (a family left with no point is dropped, its leaves priced as an
    unmeasured signature's); ``tokens`` (`_tokens_at`); and ``times``
    (`_times_at`)."""
    from compass.engines.atom.bench.ops import (
        DP_GROUP,
        _dependent,
        _launched,
        _split,
        exchange,
        exchange_at,
        routed_rows,
    )
    from compass.pricing.op.capture.peers import MORI

    passes = [p for p in points if p["op"] == IN_SEQUENCE]
    points = [p for p in points if p["op"] != IN_SEQUENCE]
    dependent = _dependent(points)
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
        else:
            groups.setdefault(skeleton(p["shape"], p["leaf"]), []).append(p)
    # a prefill skeleton splits by where its positions read as T hold it
    t_at, m_at, refined = {}, {}, {}
    for skel, members in groups.items():
        if skel.startswith('["prefill"'):
            t_at[skel] = _tokens_at(members)
            m_at[skel] = _times_at(members, t_at[skel])
        tokens, times = t_at.get(skel, ()), m_at.get(skel, ())
        for p in members:
            key = skeleton(p["shape"], p["leaf"], tokens, times)
            refined.setdefault(key, (tokens, times, []))[2].append(p)
    for skel, (tokens, times, members) in refined.items():
        sigs = [json.loads(p["leaf"]) for p in members]
        ran = [ran_counts(p["shape"], sig) for p, sig in zip(members, sigs)]
        read = [_read(p["shape"], p["leaf"], tokens, times) for p in members]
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
            family(p["shape"], p["leaf"], free_of[skel], tokens, times)
            for p in members
            if _split(p["context"])[1]
        }
        padded = {
            family(p["shape"], p["leaf"], free_of[skel], tokens, times)
            for p in members
            if "R" in shape_counts(p["shape"])
        }
        for p, sig, ns in zip(members, sigs, ran):
            name = family(p["shape"], p["leaf"], free_of[skel], tokens, times)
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
            if any(k != got[0][1] for _, k in got):  # no one price stands there
                why = (
                    f"its points launched {len({tuple(k) for _, k in got})} kernel "
                    f"sets at {f['dims']} = {list(c)}: no one price stands there"
                )
                left_out.append({"family": name, "op": f["op"], "why": why})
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
        "times": m_at,
        "gatherv_path": True,
        "split_rest": True,
        "split_rows": True,
        "families": families,
        "left_out": left_out,
    } | {
        name: in_sequence(held, outside)
        for name, part, outside in (
            ("in_sequence", "draft", False),
            ("target_in_sequence", "target", True),
            ("target_in_sequence_whole", "target", False),
        )
        if (
            held := [
                p
                for p in passes
                if p.get("part", "draft") == part and p["shape"].startswith("decode")
            ]
        )
    }


def in_sequence(passes, outside=False) -> dict[str, dict[str, float]]:
    """By the width of a decode pass, a drafter's or its target's, each kind's
    in-sequence over alone ratio: of its ns in sequence, the median over the
    rounds, over its ns alone, in the pass's `IN_SEQUENCE` point of `passes`,
    one a width; a kind of no time alone has none. With `outside`, over its
    units outside the pass's two-stream regions alone, less the unit right
    after each join, which in graph order holds the join's wait, and none for
    a kind a region's longest branch runs: the ratios a list that prices the
    regions' forks and joins itself scales by, so no term carries both."""
    got: dict[str, dict[str, float]] = {}
    for p in passes:
        width = str(shape_counts(p["shape"])["B"])
        if width in got:
            raise ValueError(
                f"two in-sequence points of a {p.get('part', 'draft')} decode pass "
                f"at {p['shape']}"
            )
        kinds = _outside(p) if outside else p["kinds"]
        got[width] = {
            kind: statistics.median(k["sequence_ns"]) / k["alone_ns"]
            for kind, k in kinds.items()
            if k["alone_ns"]
        }
    return got


def _outside(point) -> dict[str, dict]:
    """An `IN_SEQUENCE` point's kinds as `in_sequence` reads them, over its
    units (``sequence``: kind, ns alone, each round's ns; a `Par` of no kind)
    outside its regions and not right after a join, less every kind of its
    regions (``regions``)."""
    got: dict[str, dict] = {}
    units = point["sequence"]
    for i, (kind, alone, *rounds) in enumerate(units):
        if kind is None or i and units[i - 1][0] is None:
            continue
        if (name := f"op.{kind}") in point["regions"]:
            continue
        at = got.setdefault(name, {"alone_ns": 0.0, "sequence_ns": [0.0] * len(rounds)})
        at["alone_ns"] += alone
        at["sequence_ns"] = [a + b for a, b in zip(at["sequence_ns"], rounds)]
    return got


def _either(counts) -> str:
    """Why a leaf that may have run at each of `counts` is read at none."""
    ran = " or ".join(
        " ".join(f"{k}={v}" for k, v in n.items() if v is not None) for n in counts
    )
    return f"it leads with its T, a count of its width too, so it ran at {ran}"


def interpolate(points: dict, at: tuple, dims):
    """The time at `at` over `points`, {coordinates: (ns, kernels)}, and the
    kernels it was priced from, multilinear over `dims` in order."""
    if not dims:
        return points[()]
    x, values = at[0], sorted({c[0] for c in points})
    lo = max((v for v in values if v <= x), default=None)
    hi = min((v for v in values if v >= x), default=None)
    if lo is None or hi is None:
        raise Declined(
            f"{dims[0]} = {x} is outside the measured {values[0]} to {values[-1]}"
        )
    ends = []
    for v in sorted({lo, hi}):
        line = {c[1:]: p for c, p in points.items() if c[0] == v}
        try:
            ends.append(interpolate(line, at[1:], dims[1:]))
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
    neighbours of a hidden band or of a point with an error over `LIMIT`; and
    its `brackets`, [dimension, the other coordinates, low, high], the
    neighbours each other point was priced from."""
    rows = []
    for name, f in params["families"].items():
        points = {tuple(c): (ns, k) for c, ns, k in f["points"]}
        f["declined"], f["brackets"] = [], []
        for c, (ns, own) in points.items():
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
                one = f.get("row_bytes") or 1
                if c[i] - one in xs and c[i] + one in xs:
                    continue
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
                gap = [dim, list(rest), max(x for x in xs if x < c[i])]
                gap.append(min(x for x in xs if x > c[i]))
                bad = row["hidden_band"] and "launched other kernels than"
                if not bad and abs(row["error"] or 0) > LIMIT:
                    bad = f"reads {row['error']:+.1%} off"
                if bad:
                    f["declined"].append([*gap, f"{dim} = {c[i]} {bad} its neighbours"])
                else:
                    f["brackets"].append(gap)
                rows.append(row | {"declines": bool(bad)})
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


class PriceList(CostSource):
    """`compass fit ops`'s params as a leaf's first source: its family queried
    at the step's count of each of its dimensions, ``context`` the bound's:
    a decode step's rows' max, a prefill's rows' mean cached tokens; ``mean``
    a decode step's rows' mean context over its B in `PERMILLE` of their max,
    where the family was measured on ragged rows; ``pad`` the rows a decode's
    MoE leaf routes less the real ones the bound states, 0 where it
    states none; ``completes`` and ``past`` whether the rows the bound states
    last complete a compressed entry at the leaf's ratio and whether most that
    do run past it (`completion`); a collective's family
    (`bench.ops.exchange`) at its message bytes, MORI's at a step stating G
    its family apart, over EP times the rows its largest rank sends: the most
    tokens a rank of its DP group scheduled, where the bound states them after
    its real rows, else as the capture splits G. A leaf asked at the list of
    bounds it may have run at (`op_graph._ran_at_each`) takes the answer they
    all give, and is declined, naming them, where they differ. It also
    declines inside a gap the fit declined, and prefill rows whose cached
    tokens from that mean to their max cross into another kernel. It takes
    each item of a bound only where its answer reads it, so a caller can
    tell which items an answer read (`op_graph._Read`). An answer
    between points is validated when every line it interpolates along holds
    a bracket (`held_out`) around it; one whose rows' cached tokens differ
    was held out on no line, and is not."""

    name = LISTED

    def __init__(self, params: dict) -> None:
        self.params = params
        # by a drafter's decode width, and a target's decode rung, each kind's
        # in-sequence ratio (`in_sequence`)
        self.in_sequence, self.target_in_sequence = (
            {int(w): ratios for w, ratios in params.get(name, {}).items()}
            for name in ("in_sequence", "target_in_sequence")
        )
        # ponytail: bounded by entries, not bytes; a decode query changes every
        # step, so only the last steps' answers come back
        self._family = functools.lru_cache(maxsize=1 << 14)(self._family)
        self._lookup = functools.lru_cache(maxsize=1 << 14)(self._lookup)
        self._term = functools.lru_cache(maxsize=1 << 14)(self._term)
        self._table = functools.cache(self._table)
        self._index = functools.cache(self._index)
        self._brackets = functools.cache(self._brackets)
        # By leaf object, which each entry holds so its id names it alone
        self._signed: dict[int, tuple] = {}

    def price(self, request: tuple) -> CostTerm | Refusal:
        from compass.engines.atom.bench.ops import (
            DP_GROUP,
            GATHERV,
            exchange_at,
            rank_rows,
            routed_rows,
        )
        from compass.pricing.op.capture.peers import MORI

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
        unkeyed = "split_rows" not in self.params
        if "rest" in split and split["rest"] is None and unkeyed:
            why = (
                f"its split {list(rows or rank_rows(leaf))} sets no rank apart "
                "from others within a row of each other"
            )
            return self.refuse(f"{kind}: {why}")
        if ex:  # a collective: its family over its message bytes
            name, at = ex[0], {"bytes": ex[1]}
            name = name if name in self.params["families"] else None
        elif phase == "prefill" and "tokens" not in self.params:
            why = "the price list keys prefill families as before; refit it"
            return self.refuse(f"{kind}: {why}")
        else:
            # `_read`'s T
            shape = f"{phase} T={bound[1]}" if phase == "prefill" else phase
            shape += "" if bound[3] is None else f" G={bound[3]}"
            name, at = self._family(shape, sig), {}
        if name is None:
            why = "no point of its signature was measured"
            if "split" in split:
                why = f"no point of its split {split['split']} was measured"
            elif "rest" in split:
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
        if isinstance(got, str):
            return self.refuse(f"{kind}: {got}")
        return self._term(kind, *got)

    def _term(self, kind: str, ns: float, measured: bool, validated: bool):
        """The term of a leaf of `kind` at `ns`, as `_lookup` read it."""
        method = Method.MEASURED if measured else Method.ESTIMATED
        return CostTerm(
            f"op.{kind}", ns * 1e-9, Provenance(method, validated=validated)
        )

    def _sign(self, leaf: dict, rows=None) -> tuple:
        """`leaf`'s `bench.ops.exchange`, a DP exchange's where its ranks send
        `rows` when given (`bench.ops.at_rows`), and its `bench.ops.signature`
        when it is no collective, kept by leaf object and rows: a run asks
        each leaf of its graphs every step."""
        from compass.engines.atom.bench.ops import at_rows, exchange, signature

        key = id(leaf), rows
        got = self._signed.get(key)
        if got is None:
            if len(self._signed) >= SIGNED:
                self._signed.clear()
            ex = exchange(leaf if rows is None else at_rows(leaf, rows))
            got = self._signed[key] = (leaf, ex, None if ex else signature(leaf))
        return got[1:]

    def _family(self, shape: str, sig: str) -> str | None:
        """The family of a leaf of signature `sig` at `shape`, or None; a list
        fitted before ``times`` reads no multiple of T."""
        bare = skeleton(shape, sig)
        at = self.params.get("tokens", {}).get(bare, ())
        times = self.params.get("times", {}).get(bare, ())
        free = self.params["free"].get(skeleton(shape, sig, at, times))
        name = None if free is None else family(shape, sig, free, at, times)
        return name if name in self.params["families"] else None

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
            return str(why)
        other = next((k for _, k in got if k != got[0][1]), None)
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
        other coordinates are `at`'s, or a value bracketing it."""

        f, (points, axes) = self.params["families"][name], self._table(name)
        dims = f["dims"]
        near = self._near(name, at)
        for dim, rest, lo, hi, why in f.get("declined", ()):
            i = dims.index(dim)
            others = [near[j] for j in range(len(dims)) if j != i]
            between = lo < at[i] < hi and at[i] not in axes[i]
            if between and all(r in o for r, o in zip(rest, others)):
                where = "".join(
                    f" at {d} = {r}" for d, r in zip(dims[:i] + dims[i + 1 :], rest)
                )
                raise Declined(f"the fit declined {dim}{where}: {why}")
        return interpolate(points, at, dims)
