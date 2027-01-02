# SPDX-License-Identifier: MIT
"""`compass trace ops`: steps of a model, traced with no device, each shape
published as an `op_graph`.

    compass trace ops --model M [--tp N] [--width B[:V] ...] [--prefill T B ...]
                      [--whole] [--population P ...] [--symbolic] [--arch A]
                      [--gpu I] --store S [-- ATOM args]

A shape is a decode width (`--width`, `:V` where its rows verify V drafts,
fewer than its drafter's), a prefill of T tokens over B sequences
(`--prefill`), or every shape the steps of a record directory hold
(`--population`): a decode step at its CUDA-graph rung when it ran at one, else
at its width, and any other step as a prefill of its query tokens over its
rows, and under DP the rows the step's MoE gathered over the group, its line's
`moe_rows`; under a drafter a decode's drafter also at its rows padded to the
batch its later passes ran at, `draft_bs`, else to that rung, and the rows its
first pass gathered, `draft_moe_rows`, and a sampling prefill's or DP middle
chunk's drafter at its `draft_bs`, a DSpark drafter's at the batch its DP
group ran it at (`records.group_draft_widths`), else at its rows, where that
differs from its target's shape; a step that
replays no graph yet pads past its rows, `target_bs`, at that width. A DP
rank's dummy forward at a step its group prefills is a prefill of one token
over one row at the group's `moe_rows`, unpadded, as the op-level backend
prices that rank (`step_linear.dummy_view`). Under
`--enable-tbo` a step its DP group split is its two
micro-batches, each at its own tokens and the group's rows of it; a population's
prefill is traced as one forward, as it ran, where ATOM would split a step of
its tokens, a micro-batch's MoE on one stream as under overlap, and with
`--whole` each `--width` and `--prefill` too. Each is traced at that
concrete shape (`forward`), decoder layers folded
into `Repeat` and forked streams into `Par` (`graph`). Under DP with no
drafter, `--symbolic` then traces each prefill's (T, B) once more, at its
width, with G a symbol, published at `forward.symbolic_shape` as a run's lookup
traces it (`forward.Tracer.symbolic`), so a run reads it for each G it admits;
without DP, or under a drafter, it refuses before any trace.

An `op_graph` is keyed by structure (`forward.structure`: the model's
architecture and config.json digest, `--arch`, the engine config a step law is
keyed by less its ladder and level (`forward.graph_engine`), which holds ATOM's
engine arguments and this process's performance environment, the TP width, the DP
and EP widths when set, the phase, the mode, whether the step produces
output and whether it is a two-batch-overlap micro-batch), by shape, which
names the rows a DP group's MoE gathers only off its default, every rank at
this one's tokens (`Shape`), and by the torch it was traced under and
the digest of its files (`graph_key`): each file under ATOM's and aiter's roots
and Compass's capture packages (`ROOTS`) its process had run or read when its
step was traced, less FlyDSL's cache, with its own digest (`files_of`). A
lookup reads a graph while each of its files reads here as it did then
(`lookup`), so an edit to a file no trace ran, or to other Compass code,
misses no graph, and a trace whose files read otherwise publishes its graph
beside the old one. The digest holds, and a lookup compares, each property a
declared device states too (`driverless.properties`), or the card, which only a
reader on a card compares.
A prefill shape is published twice, as a middle chunk, which samples nothing,
and as a final one. ATOM's engine arguments after `--`
configure the engine as they would a server's; `--arch` names the declared
device, which the entry also states as its `device` condition: a store holds a
graph per arch of one structure and shape. `--gpu` declares card I of this host
in its place, each property and the stepping as the card reports them
(`driverless.card`), its arch that card's, which an `--arch` beside it must
name: the step still runs no kernel, but picks the kernels it would on that
card. Its members are
``graph`` (`graph.to_json`), ``declared``, what the capture stated in place
of a device and the operators it left out of the graph, each with why, and
``files``. A TP
group's ranks run one graph, so rank 0's is the entry's. The declarations are
process-global, so a process runs one capture, of every shape it was given.
Trace in the environment and torch of the run or bench that reads the graphs:
a reader under another, or one that reads a graph's file otherwise, misses
it, and its refusal names each field and file that differs.
"""

import dataclasses
import datetime
import functools
import hashlib
import json
import os
import pathlib
import sys
from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple

#: The roots whose files an `op_graph` states (`files_of`), by the name it
#: states each under, to the module that locates it: the engine, its kernels,
#: and of Compass the code that traces a step alone.
ROOTS = {
    "atom": "atom",
    "aiter": "aiter",
    "compass/engines/atom/capture": "compass.engines.atom.capture",
    "compass/pricing/op/capture": "compass.pricing.op.capture",
}
#: The kind of the ATOM-source reading of an `op_graph` keyed by its files.
FILES = "files"
#: Beside its files, the properties a trace declared in place of a card.
DEVICE = "device"
#: Or those of the card it read.
CARD = "device/card"


class Source(NamedTuple):
    """The engine source a process traces and reads `op_graph`s under, which
    its engine's adapter reads: its `reading`, an `op_graph`'s
    ``source_root`` when it states no files, `text`, a reader of one of
    its files, ``text(path, relative)``, the bytes `file_reading` digests or
    None for a file the reading leaves out, and `device`, the properties a
    capture declares for an arch here."""

    reading: object
    text: Callable
    device: Callable


class Shape(NamedTuple):
    """A step's shape: `tokens` query tokens over `seqs` sequences, a decode's
    `tokens` its rows, fewer than `seqs` padded to a rung of `seqs`; under DP
    `gathered`, the rows the group's MoE gathers, None at every rank's `tokens`;
    and `width`, the batch a step that replays no graph pads to past its
    rows, None at its rows. `micro_batch` marks a two-batch-overlap
    micro-batch, which its structure names (`forward.structure`), not its text.
    `real` is how many of a padded decode's MoE rows are real, the rest pad
    rows that route to no expert, None at all of them: a `measure ops` point
    states it, and a graph is read at its shape without it. `verifies` is
    the drafts each row of a decode under a drafter verifies where fewer
    than its drafter's, None at its drafter's (`op_graph.verified`): a P/D
    producer's decode step decodes one token a row, and DSpark's confidence
    schedule may cut every row of a step short."""

    phase: str  # "decode" or "prefill"
    tokens: int
    seqs: int
    gathered: int | None = None
    width: int | None = None
    micro_batch: bool = False
    real: int | None = None
    verifies: int | None = None

    def __str__(self) -> str:
        text = f"{self.phase} T={self.tokens} B={self.seqs}"
        if self.phase == "decode" and self.tokens == self.seqs:
            text = f"decode B={self.seqs}"
        text += f" W={self.width}" * bool(self.width)
        text += "" if self.gathered is None else f" G={self.gathered}"
        text += "" if self.verifies is None else f" V={self.verifies}"
        return text + ("" if self.real is None else f" R={self.real}")

    def at(self, dp: int, drafts: int = 0) -> "Shape":
        """This shape in a DP group of `dp` under a drafter of `drafts`:
        `gathered` only off its default (`gathered_off_default`), its rows
        verifying `verifies` drafts where it states them."""
        from compass.pricing.op.op_graph import gathered_off_default

        drafts = drafts if self.verifies is None else self.verifies
        padded = self.phase == "decode" and self.width or self.tokens
        g = gathered_off_default(self.phase, padded, self.gathered, dp, drafts)
        return self._replace(gathered=g)


def decode(width: int, gathered: int | None = None, rows: int | None = None) -> Shape:
    if width < 1:
        raise ValueError(f"a decode width is at least 1, got {width}")
    return _gathering(Shape("decode", rows or width, width, gathered))


def prefill(
    tokens: int, seqs: int, gathered: int | None = None, width: int | None = None
) -> Shape:
    if not 1 <= seqs <= tokens:
        raise ValueError(
            f"a prefill of {tokens} tokens over {seqs} sequences: each sequence "
            "takes at least one token"
        )
    width = None if width == seqs else width
    return _gathering(Shape("prefill", tokens, seqs, gathered, width))


def _gathering(shape: Shape) -> Shape:
    if shape.gathered is not None and shape.gathered < shape.tokens:
        raise ValueError(
            f"a {shape.phase} of {shape.tokens} tokens whose MoE gathers "
            f"{shape.gathered} rows: the gather holds this rank's"
        )
    return shape


def population_shapes(names, tbo=False, run_drafts=0, tbo_decode=False):
    """The shape of each step the record directories `names` hold, a DP
    rank's dummy forward at a step its group prefills or splits among them; under
    two-batch overlap (`tbo`) a split step's two
    micro-batches' (`population_steps`), and its whole step's under a drafter
    of `run_drafts` tokens; each drafter's too."""
    steps = population_steps(
        names, tbo, drafters=True, run_drafts=run_drafts, tbo_decode=tbo_decode
    )
    return [shape for shape, _ in steps]


def population_steps(
    names, tbo=False, drafters=False, stage=0, run_drafts=0, tbo_decode=False
):
    """Each step the record directories `names` hold, of pipeline stage
    `stage` (above 0, its records ``pp<k>.dp<r>.jsonl``),
    as its shape, the one the op-level backend prices it at
    (`op_graph.step_shape`), with the rows its DP group's MoE
    gathered (`moe_rows`), and its step-record line, marked with how many of
    its group's ranks ran the step as a dummy forward (`group_dummies`) and,
    in a DP group, the most tokens a rank of it ran (`group_max_tokens`) and,
    at a step some rank prefills, the rows each rank sends its MoE gather
    (`group_rows`), under the buckets its rank 0 states (`stated_buckets`)
    and `tbo`. A
    decode step verifies as many drafts in each row as the group's longest verify
    it is padded to (`op_graph.ran_rows`). Under two-batch
    overlap (`tbo`, ATOM's `enable_tbo`) a step its ranks split, one rank
    included, a prefill by the rule ATOM's feature provider agrees over every
    rank's line at that step (`FeatureProvider.split`), a decode only under
    `tbo_decode` (ATOM's `enable_tbo_decode`), as its line states (`tbo_tokens`),
    is its two micro-batches (`work.micro_batches`),
    each at its own tokens and the group's rows of it, marked a
    micro-batch (`Shape`), its line holding its own rows and the
    most tokens a rank runs of it and the tokens each runs. With
    `drafters`, a drafter's shape follows it where they differ: a decode's
    at its rows padded to `draft_bs`, else to its rung; a sampling prefill's
    or a DP middle chunk's, where its line states `draft_bs` or the run has a
    drafter, with `draft_bs` as its `width`, a DSpark drafter's group batch
    (`group_draft_widths`) in a DP group, else at its rows, at its G
    (`op_graph.drafter_g`). A target that
    replays no graph yet pads past its rows takes `target_bs` as its `width`.
    A split step's shapes as an unsplit step's come before its micro-batches
    where ATOM runs a part past both on the step's whole rows, read there: a
    decode's LM head, or a drafter of `run_drafts` tokens;
    and a decode step that runs shorter than `run_drafts` and one has its
    shapes and its drafter's state the drafts it verifies
    (`Shape.verifies`). A dummy forward of a rank of a DP group, its
    line holding a prefill row, is one row of one token that samples, in each
    micro-batch of a split step too, at no
    padded width, as the op-level backend prices that rank
    (`step_linear.dummy_view`); one at a decode step its group splits is its two
    micro-batches, as a peer's are; any other dummy forward is no step."""
    from compass.cost.features import provider
    from compass.cost.records import (
        group_draft_widths,
        group_dummies,
        group_peaks,
        group_rows,
        stated_buckets,
        stated_engine,
    )
    from compass.cost.shape import BatchView, RequestShape
    from compass.cost.work import micro_batches
    from compass.pricing.op.op_graph import drafter_g, ran_rows, step_shape, verified

    tbo_split = provider("atom").split
    for name in names:
        path = pathlib.Path(name)
        if not (path / "run.json").is_file():
            raise ValueError(f"{name} is not a record directory: it has no run.json")
        prefix = f"pp{stage}." if stage else ""
        paths = sorted((path / "steps").glob(f"{prefix}dp*[0-9].jsonl"))
        ranks = [[json.loads(t) for t in p.read_text().splitlines()] for p in paths]
        dp, splits, dummies = len(ranks), {}, group_dummies(ranks)
        # a line that states no rows, as a bare dummy run's, runs none
        peaks = group_peaks([s for s in lines if "rows" in s] for lines in ranks)
        buckets = stated_buckets(paths[0], "atom") if dp > 1 else None
        sent = group_rows(ranks, buckets, tbo) if dp > 1 else {}
        widths = group_draft_widths(ranks, stated_engine(paths[0])) if dp > 1 else {}
        if tbo and ranks:
            at = [{s["step"]: s for s in lines} for lines in ranks]
            for step in set.intersection(*map(set, at)):
                splits[step] = tbo_split([r[step] for r in at])
        for rank, line in ((r, s) for r, lines in enumerate(ranks) for s in lines):
            if line["is_dummy_run"]:
                held = line.get("rows")
                if dp < 2 or not held:
                    continue
                if not held[0][2]:
                    line = line | {"rows": [[1, 1, False]], "produces_output": True}
                    line |= {"draft_bs": None, "target_bs": None}
                elif not (tbo_decode and line.get("tbo_tokens")):
                    continue
            line["group_dummies"] = dummies[line["step"]]
            if dp > 1:
                line["group_max_tokens"] = peaks[line["step"]]
                line["group_rows"] = sent.get(line["step"])
            rows = [(row[0], row[2]) for row in line["rows"]]
            width = line["rung"] or line.get("target_bs")
            split = splits.get(line["step"])
            try:
                rows = ran_rows(rows, width, line.get("decode_tokens"), run_drafts)
                drafts = min(q for q, _ in rows) - 1
                # unlike rows are refused under the run's drafter, as the price does
                under = drafts if len(set(rows)) == 1 else run_drafts
                phase, tokens, seqs = step_shape(rows, line["rung"], under)
                if tbo_decode and phase == "decode":
                    split = line.get("tbo_tokens")
                if split:
                    held = [RequestShape(q, c, bool(d)) for q, c, d in line["rows"]]
                    view = BatchView(
                        tuple(held),
                        line["rung"],
                        target_bs=line.get("target_bs"),
                        moe_tokens=line.get("moe_tokens"),
                        micro_batch_tokens=split,
                        dp_rank=rank,
                        dp_dummy=line["is_dummy_run"],
                    )
                    halves = micro_batches(view)
            except ValueError as exc:
                raise ValueError(f"{name} step {line['step']} {exc}") from None
            width, padded = line.get("draft_bs"), line.get("target_bs")
            verifies = verified(rows, run_drafts)
            verifies = None if verifies == run_drafts else verifies
            if phase == "decode":
                target = decode(tokens, line.get("moe_rows"))
                target = target._replace(width=padded, verifies=verifies).at(dp, drafts)
                yield target, line
                draft = decode(width or tokens, line.get("draft_moe_rows"), len(rows))
                draft = draft._replace(verifies=verifies).at(dp, drafts)
                if drafters and (drafts or run_drafts) and draft != target:
                    yield draft, line
            elif not split or run_drafts:
                gathered = line.get("moe_rows")
                target = prefill(tokens, seqs, gathered, padded).at(dp)
                yield target, line
                gathered = drafter_g(phase, gathered, line.get("draft_moe_rows"), width)
                group = widths.get(line["step"])
                draft = prefill(tokens, seqs, gathered, width or group).at(dp)
                ran = (width or run_drafts) and (line.get("produces_output") or dp > 1)
                if drafters and ran and draft != target:
                    yield draft, line
            if split:
                for half, each in zip(halves, split):
                    ran = [(r.query_tokens, r.decode) for r in half.requests]
                    if phase == "decode":  # at the step's length, maybe a peer's
                        ran = rows[:1] * len(ran)
                    _, tokens, seqs = step_shape(ran, None, min(ran)[0] - 1)
                    own = {"rows": [dataclasses.astuple(r) for r in half.requests]}
                    if dp > 1:
                        own |= {
                            "group_max_tokens": max(each),
                            "group_rows": tuple(each),
                        }
                    gathered = half.moe_routed_rows
                    if phase == "decode":
                        shape = decode(tokens, gathered)._replace(verifies=verifies)
                        own |= {"moe_rows": gathered, "moe_tokens": half.moe_tokens}
                        own["group_dummies"] = 0
                    else:
                        shape = prefill(tokens, seqs, gathered)
                    shape = shape.at(dp, drafts)._replace(micro_batch=True)
                    yield shape, line | own


def traced_under(source: Source) -> dict:
    """The engine `source`'s reading and this process's torch, by axis: what
    every `op_graph` it traces is keyed and fingerprinted under, the source
    only for one that states no files, and every one it reads is looked up
    under."""
    import torch

    from compass.cost.artifacts import Reading

    return {"atom_src": source.reading, "torch": Reading.stated(torch.__version__)}


def graph_key(structure: str, shape: str, source: Source, files: dict | None = None):
    """The key of the `op_graph` at `structure` and `shape` traced under this
    process's torch and, with the `files` its trace ran and read (`files_of`),
    their digest (`files_reading`), else the engine `source`'s reading
    (`traced_under`): a graph traced under another torch or source, or whose
    files read otherwise, is another entry."""
    from compass.cost import artifacts as a

    under = traced_under(source)
    source = under["atom_src"] if files is None else files_reading(files)
    return a.Key.of(
        a.Kind.OP_GRAPH,
        structure=structure,
        shape=shape,
        source_root=f"{source.kind}-{source.value}",
        torch=under["torch"].value,
    )


def files_reading(files: dict):
    """The ATOM-source reading of an `op_graph` whose trace ran and read
    `files` (`files_of`): their digest, of kind `FILES`."""
    from compass.cost.artifacts import Reading

    text = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return Reading(FILES, hashlib.sha256(text.encode()).hexdigest())


def files_of(reads, source: Source) -> dict:
    """The files under `ROOTS` this process has run or read, as
    ``{root: {path under it: file_reading}}``: each module it imported, whose
    body ran, and each file of `reads` (`forward.watch_reads`), less FlyDSL's
    cache (`_place`). A module's path is read off its own namespace, past any
    `__getattr__` it defines."""
    modules = [m for m in list(sys.modules.values()) if isinstance(m, ModuleType)]
    paths = [vars(m).get("__file__") for m in modules]
    held = {}
    for path in sorted({p for p in paths if isinstance(p, str)} | set(reads)):
        if (place := _place(path)) and (reading := file_reading(*place, source)):
            held.setdefault(place[0], {})[place[1]] = reading
    return {root: dict(sorted(held[root].items())) for root in sorted(held)}


def _device(declared: dict) -> dict:
    """What a graph's digest holds of the device its trace `declared`: of a
    card, all but its index, since one that reads the same picks the same kernels."""
    if card := declared.get("card"):
        return {CARD: card["props"] | {"revision": card["revision"]}}
    return {DEVICE: declared[DEVICE]} if declared.get(DEVICE) else {}


@functools.cache
def _roots() -> dict:
    """Each of `ROOTS`, its directory resolved, located without importing it."""
    from compass.cost.artifacts import module_root

    return {name: pathlib.Path(module_root(m)).resolve() for name, m in ROOTS.items()}


@functools.cache
def _place(path: str) -> tuple[str, str] | None:
    """The root of `ROOTS` that holds the file at `path`, and its path under
    that root; None for a file of no root, one Python compiled, or one in
    FlyDSL's cache (``FLYDSL_RUNTIME_CACHE_DIR``), which aiter points into its
    own tree: a trace fills it as it compiles kernels from files a graph
    states, so another container of the same image and tree lacks what it
    built."""
    real = pathlib.Path(path).resolve()
    cache = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cache and real.is_relative_to(pathlib.Path(cache).resolve()):
        return None
    for name, root in _roots().items():
        if real.is_relative_to(root) and real.suffix not in (".pyc", ".so"):
            return name, str(real.relative_to(root))
    return None


@functools.cache
def file_reading(root: str, path: str, source: Source) -> str | None:
    """The sha256 of the file at `path` under the root `root` of `ROOTS` here,
    an ATOM file's as the engine `source` reads it (`Source.text`); None for
    a file that reading leaves out, or that is not there. Read once a
    process, which runs the files it read."""
    if (held := _roots().get(root)) is None:
        return None
    try:
        if root == "atom":
            text = source.text(held / path, pathlib.Path(path))
        else:
            text = (held / path).read_bytes()
    except OSError:
        return None
    return None if text is None else hashlib.sha256(text).hexdigest()


def lookup(store, structure: str, shape: str, source: Source):
    """The key of the `op_graph` `store` holds at `structure` and `shape` that
    answers in this process, None for none: one traced under the engine
    `source` and this torch (`graph_key`), else one traced under this torch
    whose files each read here as they did then (`changed`)."""
    key = graph_key(structure, shape, source)
    if store.directory_for(key).exists():
        return key
    return lookup_by_files(store, structure, shape, source)


def lookup_by_files(store, structure: str, shape: str, source: Source, card=None):
    """The key of an `op_graph` `store` holds at `structure` and `shape`,
    traced under this process's torch, whose files each read here as they did
    then (`changed`); None for none. One that declared its device, the one a run
    prices, answers before a card's; graphs of cards that differ refuse."""
    from compass.cost.artifacts import ArtifactRefusal, Rule

    torch = traced_under(source)["torch"].value
    keyed = _keyed_by_files(store).get((structure, shape, torch), ())
    found = [key for key in keyed if not changed(store, key, source, card)]
    cards = {key: _here(str(store.root), key, source, card)[2] for key in found}
    declared = [key for key in found if not cards[key]]
    if not declared and any(held != cards[found[0]] for held in cards.values()):
        raise ArtifactRefusal(
            Rule.INVALIDATED,
            f"op_graphs of cards that differ answer {shape}: "
            + ", ".join(sorted(key.token() for key in found)),
            "compass trace ops --arch traces the declared device's, which "
            "answers before a card's",
        )
    return next(iter(declared or found), None)


def changed(store, key, source: Source, card=None) -> tuple[str, ...]:
    """Each file the `op_graph` at `key` in `store` states whose reading here
    (`file_reading`) is not its trace's, as ``<root>/<path>``, and each of
    `ROOTS` it states no file of; and each property it declared that reads
    otherwise here, as ``device/<name>``, a card's where `card` reads this
    process's."""
    return _here(str(store.root), key, source, card)[1]


def source_of(store, key, source: Source):
    """The source reading the `op_graph` at `key` in `store` loads under here:
    its files' as they read here, for one keyed by them; else the engine
    `source`'s."""
    if key.values["source_root"].startswith(f"{FILES}-"):
        return _here(str(store.root), key, source)[0]
    return traced_under(source)["atom_src"]


@functools.cache
def _here(root: str, key, source: Source, card=None):
    """The reading of the files the `op_graph` at `key` in the store at `root`
    states, as they read here (`files_reading`), each that reads otherwise than
    in its trace (`changed`), and its card's properties, None for one that
    declared its device; read once a process."""
    from compass.cost.artifacts import ArtifactStore, Topology

    entry = ArtifactStore(root).read(key)
    rank = next(iter(Topology().ranks()))
    files = {root: {} for root in ROOTS}
    files |= json.loads(entry.read_member("files", rank, "json"))
    here = {
        r: {p: file_reading(r, p, source) for p in held} for r, held in files.items()
    }
    declared = json.loads(entry.read_member("declared", rank, "json"))
    for name, stated in _device(declared).items():
        if name == DEVICE:
            now = source.device(declared["arch"])
        else:
            now = _device({"card": card()})[CARD] if card else stated
        files[name], here[name] = stated, {p: now.get(p) for p in stated}
    moved = [r for r, held in files.items() if not held]
    moved += [
        f"{r}/{p}" for r, held in files.items() for p in held if here[r][p] != held[p]
    ]
    return files_reading(here), tuple(moved), files.get(CARD)


#: Per `op_graph` folder, its modification time when last listed, the entries
#: listed, and the keys of those keyed by their files (`_keyed_by_files`).
_LISTED: dict = {}


def _keyed_by_files(store) -> dict:
    """The keys of `store`'s `op_graph` entries keyed by their files, by
    structure, shape and torch: each entry's document read once a process,
    from 16 threads, and the folder listed again when its modification time
    moves, as a publish into it moves it."""
    from concurrent.futures import ThreadPoolExecutor

    from compass.cost.artifacts import Kind

    folder = store.root / Kind.OP_GRAPH.value
    try:
        moved = folder.stat().st_mtime_ns
    except FileNotFoundError:
        return {}
    at, seen, keyed = _LISTED.get(folder, (None, set(), {}))
    if moved != at:
        new = [n for n in os.listdir(folder) if not n.startswith(".") and n not in seen]
        with ThreadPoolExecutor(16) as pool:
            for key in filter(None, pool.map(_files_key, (folder / n for n in new))):
                held = key.values
                at_key = held["structure"], held["shape"], held["torch"]
                keyed.setdefault(at_key, []).append(key)
        _LISTED[folder] = moved, seen | set(new), keyed
    return keyed


def _files_key(place: pathlib.Path):
    """The key the entry at `place` restates when it is an `op_graph` keyed by
    its files; None for another, or for no entry."""
    from compass.cost.artifacts import ArtifactRefusal, Key, Kind

    try:
        key = json.loads((place / "entry.json").read_bytes())["key"]
        if str(key.get("source_root")).startswith(f"{FILES}-"):
            return Key.of(Kind.OP_GRAPH, **key)
    except (OSError, ValueError, KeyError, TypeError, ArtifactRefusal):
        pass
    return None


def publish(store, graph, model, declared, tp, atom_args, command, source: Source):
    """Publish `graph` of `model` at TP `tp`, traced under the engine `source`,
    as one `op_graph` in `store`, at its `graph_key`: keyed by the files
    `declared` states its trace ran and read (`files_of`) when it states them,
    which it holds as its ``files`` member, and by its device (`_device`)."""
    from compass.cost import artifacts as a
    from compass.cost.artifacts.keys import NO_PTL
    from compass.cost.artifacts.provenance import host_cpu

    from .graph import to_json

    applicability = graph.applicability
    files = declared.get("files")
    read = files and files | _device(declared)
    key = graph_key(applicability.structure, applicability.shape, source, read)
    under = traced_under(source)
    if files is not None:
        under = under | {"atom_src": files_reading(read)}
    roots = a.roots_for({"atom": "atom", "aiter": "aiter"})
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rank = next(iter(a.Topology().ranks()))
    stated = {name: value for name, value in declared.items() if name != "files"}
    members = {
        a.member_name("graph", rank, "json"): to_json(graph).encode(),
        a.member_name("declared", rank, "json"): json.dumps(stated).encode(),
    }
    if files is not None:
        members[a.member_name("files", rank, "json")] = json.dumps(files).encode()
    store.publish(
        key,
        provenance=a.Provenance(command, now, roots),
        topology=a.Topology(),
        conditions=a.Conditions.of(
            software_stack=a.Reading.of_source_root(roots[1]),
            **under,
            model=model,
            device=declared["arch"],
            ptl=NO_PTL,
            host_cpu=host_cpu(),
            engine_config=json.dumps(
                {"enforce_eager": True, "tp": tp, "atom_args": atom_args}
            ),
        ),
        gates=a.GateState.of(),
        members=members,
    )
    return key
