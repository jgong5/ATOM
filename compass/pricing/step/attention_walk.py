# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The seconds of one launch of SGLang's two attention kernels on an MI308X card:
Composable Kernel's `FmhaBatchPrefill`, which any step with a prompt runs, and AITER's
`paged_attention_ragged` with the kernel that adds up its partitions.

`attention_walk.c` places a launch's work groups on the card. The kernels differ in
their groups, what each group costs and how many a compute unit holds: `Prompt` and
`Decode` make these from times read on the card, and `attention_s` holds both."""

import ctypes
import functools
import math
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist

import numpy as np

#: The kernels, the prompts' then the decodes', as a law's operators name them.
KERNELS = ("FmhaBatchPrefill", "paged_attention_ragged")
#: How the launches were timed that the costs are read from.
TIMED = "each launch behind a kernel that writes nothing"
#: The card the walk is of: its dies, engines a die and units an engine.
CARD = (4, 4, 5)
ENGINES, UNITS = CARD[0] * CARD[1], math.prod(CARD)
#: The most groups a unit holds in the walk.
PLACES = 3
#: The tokens of a request's context in one of a kernel's steps through it.
KEYS, PARTITION = 128, 256
#: The least a prompt's group takes, in seconds.
LEAST = 1e-7
KEPT = 1024


@functools.lru_cache(maxsize=1)
def _built():
    """`attention_walk.c`'s `walk`, compiled once a process."""
    source = Path(__file__).with_name("attention_walk.c")
    command = ["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", str(source)]
    try:
        with tempfile.TemporaryDirectory() as made:
            library = f"{made}/attention_walk.so"
            command += ["-o", library, "-lm"]
            subprocess.run(command, check=True, capture_output=True, text=True)
            walk = ctypes.CDLL(library).walk
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            f"SGLang's attention is priced by {source.name}, which the C compiler "
            f"cc builds, and it failed: {getattr(error, 'stderr', None) or error}"
        ) from error
    floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    kinds = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    numbers = [ctypes.c_int] * 3 + [ctypes.c_double] * 2
    walk.argtypes, walk.restype = [kinds, *numbers, *[floats] * 4], ctypes.c_double
    return walk


def _times(name: str, told, positive: bool = False) -> np.ndarray:
    """`told` as an array of seconds or ratios, refused where one is not finite, is
    below 0, or is 0 and must be `positive`."""
    times = np.array(told, dtype=np.float64)
    if not (np.isfinite(times) & ((times > 0) if positive else (times >= 0))).all():
        raise ValueError(f"the attention's {name} is {told!r}")
    return times


def _curve(name: str, at, *told, positive: bool = False) -> tuple[np.ndarray, ...]:
    """The points `at` and the times `told` there, between which lines are drawn."""
    at, *curves = np.array(at), *(_times(name, times, positive) for times in told)
    if (np.diff(at) <= 0).any() or any(c.shape != at.shape for c in curves):
        raise ValueError(f"the attention's {name} has no time at each of {at.tolist()}")
    return at, *curves


class Prompt:
    """`FmhaBatchPrefill`'s costs: `tiles`, a launch's `COSTS` by its tile's query
    tokens; `speeds`, of the older and the younger of two groups on a unit, one's
    alone being 1; and `spread`, the standard deviation of a group's time over the
    card's engines."""

    #: A launch's own seconds, a group's, one's for each of its query rows, for each
    #: `KEYS` tokens it reads, and more for each of those it checks pixel by pixel,
    #: and the seconds of a group that has no query token.
    COSTS = ("launch", "group", "query_row", "key_tile", "by_pixel", "returning")
    #: The query tokens of a tile: of a launch of one request of up to 128, and of any
    #: other.
    SHORT, TILE = 64, 128

    def __init__(self, costs: Mapping) -> None:
        self.tiles = {
            size: _times(
                f"{size}-token tile", [costs["tiles"][str(size)][c] for c in self.COSTS]
            )
            for size in (self.SHORT, self.TILE)
        }
        older, younger = _times("speeds", costs["speeds"], positive=True)
        self.speed = np.array([[1, 1, 1], [older, younger, 1], [1, 1, 1.0]])
        normal = [NormalDist().inv_cdf((i + 0.5) / ENGINES) for i in range(ENGINES)]
        self.spread = _times("spread", costs["spread"]) * np.array(normal)

    def seconds(
        self, prompts: tuple[tuple[int, int], ...], heads: int, longest: int = 0
    ) -> float:
        """A launch over `prompts`, each request's (query tokens, cached tokens) in
        the batch's order, with the tiles of a query of `longest` tokens if that is more.

        The heads vary fastest over its groups, then the requests, then the query
        tiles from the last of the longest request's. A group reads its request's
        cache and query up to its tile's end. A part-filled tile checks all of it by
        pixel, a full one what lies past its first row's own token."""
        query, cached = np.array(prompts).T
        longest = max(longest, query.max())
        alone = len(prompts) == 1 and longest <= self.TILE
        size = self.SHORT if alone else self.TILE
        launch, group, row, key, pixel, returning = self.tiles[size]
        first = np.arange(-(-longest // size))[::-1, None] * size
        rows = np.clip(query - first, 0, size)
        keys = -(-(cached + np.minimum(query, first + size)) // KEYS)
        plain = np.where(rows == size, (cached + first + 1) // KEYS, 0)
        own = group + row * rows + key * keys + pixel * (keys - plain)
        took = np.where(rows > 0, own, returning).repeat(heads)
        # Each group of an engine takes the next of the spread's quantiles.
        nth = np.arange(took.size)
        quantile = self.spread[(nth + nth // ENGINES) % ENGINES]
        took += np.where((rows > 0).repeat(heads), quantile, 0)
        rest = np.maximum(took, LEAST).repeat(PLACES)
        kinds, none = nth.astype(np.int32), np.zeros(took.size)
        ones = np.ones(UNITS + 1)
        return launch + _built()(
            kinds, nth.size, 1, 2, 0, 0, none, rest, self.speed, ones
        )


class Decode:
    """`paged_attention_ragged`'s costs and its reduce kernel's.

    `load` and `rest` are a group's seconds at `tokens` of context, the rest a list
    by the groups on the unit, and `factor` how many times as long a load takes with
    `units_loading` of the card's units at it. `places` is how many groups a unit
    holds by the kernel's vector registers, of which the served one has `registers`.
    `partitions` is the longest context each count a launch may have takes, any
    longer one the last. `returning_die` and `returning_place` are how long a group
    past its row's end holds its die and its place, `row` a graph row's seconds and
    `launch` a launch's own. `reduce` has the reduce kernel's by the count launched:
    at the `partitions` a row holds, for `one_row` and for `rows_32`."""

    MANY = 32

    def __init__(self, costs: Mapping) -> None:
        self.places = costs["places"].get(str(costs["registers"]))
        if self.places not in range(1, PLACES + 1) or len(costs["rest"]) != PLACES:
            raise ValueError(
                f"the decode kernel has {costs['registers']} vector registers, and the "
                f"operators have costs at {', '.join(costs['places'])}"
            )
        self.tokens, self.load, *self.rest = _curve(
            "load and rest",
            costs["tokens"],
            costs["load"],
            *costs["rest"],
            positive=True,
        )
        units = _curve("factor", costs["units_loading"], costs["factor"], positive=True)
        self.slow = np.interp(np.arange(UNITS + 1), *units)
        self.partitions = [(int(n), most) for n, most in costs["partitions"].items()]
        self.reduce = {
            int(count): _curve(
                *("reduce kernel", told["partitions"], told["one_row"], told["rows_32"])
            )
            for count, told in costs["reduce"].items()
        }
        names = ("launch", "row", "returning_die", "returning_place")
        self.own = tuple(map(float, _times("decode", [costs[name] for name in names])))

    def seconds(self, contexts: tuple[int, ...], kv_heads: int) -> float:
        """A launch over a graph's rows at `contexts`.

        The rows vary fastest over its groups, then the partitions, then the KV
        heads. The reduce kernel takes the longest row's time alone, or all the rows'
        together if that is more."""
        context, rows = np.array(contexts), len(contexts)
        counts = (n for n, most in self.partitions if context.max() <= most)
        count = next(counts, self.partitions[-1][0])
        at, one_row, many = self.reduce[count]
        held = -(-context // PARTITION)
        if held.max() > at[-1]:
            raise ValueError(
                f"a decode row of {context.max()} tokens, and the reduce kernel is "
                f"timed at up to {at[-1] * PARTITION}"
            )
        shared = np.interp(held, at, many).sum() / self.MANY
        reduce = max(np.interp(held.max(), at, one_row), shared)
        # A row's whole partitions are all alike; its part-filled one is its own.
        whole, left = np.divmod(context, PARTITION)
        part = np.arange(count)[:, None]
        last = np.where((part == whole) & (left > 0), np.arange(1, rows + 1), -1)
        kinds = np.where(part < whole, 0, last).astype(np.int32)
        tokens = np.concatenate(([PARTITION], np.maximum(left, 1)))
        load = np.interp(tokens, self.tokens, self.load)
        rest = np.stack([np.interp(tokens, self.tokens, r) for r in self.rest], 1)
        launch, row, die_s, place_s = self.own
        alike = np.ones((PLACES, PLACES))
        rests = np.ascontiguousarray(rest)
        walked = _built()(
            *(kinds, kinds.size, kv_heads, self.places, die_s, place_s),
            *(load, rests, alike, self.slow),
        )
        return float(launch + row * rows + reduce + walked)


class Attention:
    """Both kernels, `prompt_s` and `decode_s` their launches' seconds, from the
    `prompt` and `decode` of a law's `attention_s`."""

    def __init__(self, costs: Mapping, card: Sequence[int]) -> None:
        if tuple(card) != CARD:
            raise ValueError(f"the attention's walk is of a card of {CARD}, not {card}")
        try:
            prompt, decode = Prompt(costs["prompt"]), Decode(costs["decode"])
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                f"the operators' attention_s lacks a cost: {error!r}"
            ) from error
        kept = functools.lru_cache(maxsize=KEPT)
        self.prompt_s, self.decode_s = kept(prompt.seconds), kept(decode.seconds)
        _built()
