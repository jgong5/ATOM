# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The seconds of a layer's matrix products in SGLang and the costs of its two
attention kernels, timed alone on one MI308X card, for the step law's vectors:

    python -m compass.engines.sglang.operators --gpu G --model DIR --host H \\
        --image DIGEST --out FILE --build WORK [the server's own flags]

It runs in the image the law's serves are recorded in, on the free rocm-smi GPU
`--gpu`. `H` is the node's name, `DIGEST` the image's, and the flags are the serve's,
off which `laws.key` makes the ``key``. `WORK` keeps the kernels it compiles.

Every launch runs behind a kernel that only reads, as one behind much written memory
takes longer: the four products of a layer, by the function SGLang's layers call, at
every row count to `--rows`; the prompts `KNOWN` and random ones; the decodes of
`cases` and `alone`. Builds of its own hold more vector registers, leave out the sum
of the partitions or write when each work group ran.

`FILE` gets the ``operators`` a law holds (`step_linear.Operators`), the ``key``, the
``node`` and every pass of the ``launches``. How far the readings spread and what the
prices miss is printed."""

import argparse
import json
import os
import random
import re
import shutil
from statistics import fmean, median
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from compass.cost import node
from compass.engines.sglang import laws
from compass.pricing.step import attention_walk
from compass.pricing.step.attention_walk import ENGINES, PARTITION, Decode, Prompt
from compass.pricing.step.step_linear import Operators

MODEL = "Qwen3ForCausalLM"
#: The heads, KV heads and head size the launches below are laid out for.
HEADS, KV_HEADS, SIZE = 32, 8, 128
PASSES = {"prompts": 15, "decodes": 9}
#: The processes that launch the recording build of the prompts, and each one's passes.
RUNS, RUN_PASSES = 3, 6

#: One launch: each request's (query, cached) tokens, and a longer query whose tiles
#: the launch has too, else 0.
Launch = tuple[tuple[tuple[int, int], ...], int]


def same(n: int, query: int, cached: int = 0, longest: int = 0) -> Launch:
    return ((query, cached),) * n, longest


CACHED = [same(2, 128, c) for c in (0, 500, 1000, 2000, 4000, 8000, 16000)]
#: The one request of a launch whose tiles are the short ones.
SHORT = [
    same(1, *at) for at in product((2, 32, 64, 100, 128), (0, 2000, 8000, 16000, 32000))
]
#: Every launch the prompts' costs are fitted on.
KNOWN = [
    *CACHED,
    *(same(2, q, 16000) for q in (2, 64, 127, 128)),
    *(same(n, 128, 8000) for n in (2, 3, 4, 5, 6, 8, 10, 12, 15, 17, 20)),
    *(same(n, 1, 0, 2) for n in (2, 4, 8, 16, 32, 64, 128)),
    *(same(1, q) for q in (256, 512, 1000, 2000, 4000, 8000, 16000)),
    *(same(7, 1000, 0, most) for most in (1000, 2000, 4000, 8000, 16000)),
    *(same(20, q) for q in (2, 32, 64, 96, 128)),
    *SHORT,
]
#: The launches the law's two speeds are read from, by their groups' own times.
OWN = same(2, 128, 8000), same(5, 128, 8000)
RECORDED = (*CACHED, same(2, 1, 8000), OWN[1])
#: A shorter and a longer request whose groups share units, for the speeds elsewhere.
SHAPES = [((1, c), (1, 16000)) for c in (4000, 8000, 12000)]
SHAPES.append(((128, 8000), (128, 16000)))
#: The seed of the random launches, on which nothing is fitted.
SEED = 62721

#: The tokens a decode group's load and rest are read at.
TOKENS = (1, 65, 129, 193, PARTITION)
#: How many groups a unit holds at each build's vector registers.
PLACES = {"160": 3, "248": 2, "352": 1}
LOADING = (1, 2, 4, 8, 16)
#: The partitions a row holds in the reduce kernel's readings, by those launched.
LENGTHS = {16: (1, 16), 128: (1, 16, 64, 128), 1024: (1, 16, 64, 128, 300, 1024)}
#: Launched and held partitions of many rows, to check the reduce kernel's rule on.
CHECK, MANY_ROWS = ((16, 1), (16, 16), (128, 64), (128, 128)), 512
#: The partitions of the row that shows how many groups an engine holds.
SEEN = (2, 4, 8, 16, 32)


def drawn(count: int = 120, seed: int = SEED) -> list[Launch]:
    """Random launches of up to 16,384 query tokens: a third of the requests in
    decode, the others with none or some of their prompt cached."""
    r, out = random.Random(seed), []
    while len(out) < count:
        ones = [r.random() < 1 / 3 for _ in range(r.randint(1, 17))]
        requests = []
        for one in ones:
            query = 1 if one else int(2 ** r.uniform(1, 14))
            cached = r.randint(1, 16000) if one else r.choice((0, r.randint(1, 16000)))
            requests.append((query, cached))
        if not all(ones) and sum(q for q, _ in requests) <= 16384:
            out.append((tuple(requests), 0))
    return out


def beside(short, long, between: int) -> tuple[Launch, Launch]:
    """The launches of `long` before `short` and after it, with so many requests of 2
    tokens `between` them: one puts their groups on the same units, three on others."""
    rest = ((2, 0),) * between
    return ((long, *rest, short), 0), ((short, *rest, long), 0)


def cases() -> dict[tuple, tuple]:
    """The decode launches the costs are read off, by name: the graph rows' contexts,
    the partitions launched, the build, and how many engines read keys of their own;
    the others read the same `PARTITION` tokens."""

    def few(tokens, rows):  # all the groups that load are on one engine
        return [tokens * (i % ENGINES == 0 and i < ENGINES * rows) for i in at]

    at, all_own, out = range(MANY_ROWS), ENGINES, {}
    for build in PLACES:
        for k in TOKENS:
            for rows in (16, 32):
                out["rate", build, k, rows] = few(k, rows), 1, build, all_own
            out["loads", build, k] = few(k, 32), 1, f"{build}m", all_own
        for p in SEEN:
            rows = [PARTITION * p] + [1] * 15
            out["seen", build, p] = rows, max(p, 16), f"{build}m", all_own
    for n, p in product(LOADING, (32, 96)):
        out["long", n, p] = [PARTITION * p] * ENGINES, 128, "160", n
    for build, p in product(("160", "352"), (512, 1024)):
        out["returning", build, p] = [1] * 32, p, build, all_own
    for build in ("160", "brief"):
        for rows in (16, 256):
            one = [65536 // rows] * rows
            out["alike", build, rows] = one, 256 // rows, build, all_own
        for count, lengths in LENGTHS.items():
            for p, n in product(lengths, (1, Decode.MANY)):
                out["reduce", count, n, p, build] = [PARTITION * p] * n, count, build, 0
        for count, p in CHECK:
            rows = [PARTITION * p if p > 1 else 1] * MANY_ROWS
            out["check", count, p, build] = rows, count, build, 0
    return out


def alone() -> list[tuple[tuple[int, ...], int]]:
    """The contexts of the decode launches whose own cost is fitted, and their
    partitions, 0 for those the server launches."""
    some, out = (1, 8, 16, 32), []
    out += [([1000] * n, 0) for n in (1, 2, 4, 8, 12, 16, 24, 32, 40, 64)]
    out += [([1000] * n + [1] * (16 - n), 0) for n in (1, 4, 8, 12, 13)]
    out += [([1000] * 8 + [1] * n, 0) for n in (4, 8, 16, 24, 32)]
    out += [([30000] + [1] * n, 0) for n in (0, 1, 3, 7, 11, 15, 23, 31, 39)]
    ladder = (1, 256, 257, 1000, 2000, 4096, 8000, 16000, 32768, 50000, 75000)
    out += [([c] * n, 0) for n, c in product((1, 8, 32), ladder)]
    part = (768, 769, 832, 896, 1024, 1025, 1280)
    out += [([c] * n, 0) for n, c in product(some, part)]
    told = ((1000, 16), (1000, 128), (1000, 1024), (4096, 16), (4096, 128))
    told += ((32768, 128), (32768, 1024))
    out += [([c] * n, count) for n, (c, count) in product(some, told)]
    for n, second in ((8, 1), (16, 4), (24, 8), (32, 15), (32, 16), (32, 17), (32, 24)):
        for k in {second, 4}:
            out.append(([30000 if i in (0, k) else 1000 for i in range(n)], 0))
    turns = [*product((8, 16, 32, 64, 117), ((), (1, 17), (4, 20)))]
    for k, at in turns + [(64, (j, j + 16)) for j in (2, 3, 5, 8, 12)]:
        rows = [PARTITION * k if i in at else 1 for i in range(1, 32)]
        out.append(([2 * PARTITION * k, *rows], 0))
    for c in (1, 1000, 4000, 8000, 16000, 30000):
        out += [([30000] + [c] * 7 + [1] * 8, 0), ([30000] + [c] * 23, 0)]
    return list(dict.fromkeys((tuple(contexts), count) for contexts, count in out))


# What a group of a recording build writes, in ticks of 10 ns: its start, its end, its
# unit and when its first keys were in.
TICK = """#define TICK(t) asm volatile("s_waitcnt vmcnt(0)\\n s_memrealtime %0\\n \\
s_waitcnt lgkmcnt(0)" : "=s"(t))
    unsigned long long t0, t1; unsigned hw; TICK(t0);
"""
ROOM = """((long long*)q_scale_ptr + 4 * (threadIdx.x / 64 + 4 * (blockIdx.x +
    (long long)gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))))"""
KEYS_IN = f"""    {{ unsigned long long t;
    asm volatile("s_memrealtime %0\\n s_waitcnt lgkmcnt(0)" : "=s"(t));
    if(threadIdx.x % 64 == 0) {ROOM}[3] = t; }}
"""
ENDED = f"""TICK(t1); asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
    if(threadIdx.x % 64 == 0) {{ long long* o = {ROOM}; o[0] = t0; o[1] = t1; o[2] = hw; }}
"""
#: The register a build claims, for the vector registers it is to hold.
CLAIM = {
    n: f'asm volatile("" ::: "{r}");\n' for n, r in (("248", "a100"), ("352", "a200"))
}
FIRST = "    const int seq_idx       = blockIdx.x;\n"
SCORED = "    __syncthreads(); // sync before writing to shared mem\n"
WHOLE = "num_partitions = DIVIDE_ROUND_UP(context_len, PARTITION_SIZE);"
REDUCE = "_paged_attention_ll4mi_reduce_kernel"

#: The prompt kernel's entry, and one that writes a group's start, end, unit and die
#: where the launch passes room for them after its page lengths. Its stores are scalar:
#: a vector store at a group's end holds its place on the unit for longer.
ENTRY = "    CK_TILE_DEVICE void operator()(Kargs kargs) const\n"
RECORD = r"""    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
        const auto clock = [] {
            uint64_t t;
            asm volatile("s_memrealtime %0\n s_waitcnt lgkmcnt(0)" : "=s"(t));
            return t;
        };
        const uint64_t start = clock();
        run_group(kargs);
        const int32_t* lens = nullptr;
        if constexpr(kKVLookupTable == BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D)
            lens = kargs.page_table.kv_last_page_lens;
        if(lens == nullptr) return;
        const uint64_t end = clock();
        uint32_t hw, xcc;
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
        const uint64_t group = blockIdx.x + gridDim.x * (blockIdx.y + static_cast<uint64_t>(gridDim.y) * blockIdx.z);
        uint64_t* at = reinterpret_cast<uint64_t*>(const_cast<int32_t*>(lens + (gridDim.y + 1) / 2 * 2))
            + 16 * group + 4 * __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        asm volatile("s_store_dwordx2 %0, %4, 0\n s_store_dwordx2 %1, %4, 8\n s_store_dword %2, %4, 16\n"
                     "s_store_dword %3, %4, 24\n s_dcache_wb"
                     : : "s"(start), "s"(end), "s"(hw), "s"(xcc), "s"(at) : "memory");
    }
    CK_TILE_DEVICE void run_group(Kargs kargs) const
"""


def _put(text: str, old: str, new: str) -> str:
    """`text` with its first `old` as `new`."""
    if old not in text:
        raise ValueError(f"the image's kernel has no {old!r} to build ours from")
    return text.replace(old, new, 1)


def decoders(folder: Path) -> tuple[list[str], Callable]:
    """Make AITER compile its decode kernel into `folder` as the build the returned
    list names: "served", its own; a count of `PLACES`; that with an "m", which writes
    its groups' times; or "brief", whose reduce kernel reads one partition a row. With
    it, what reads a build's vector registers by its name and its loops."""
    from csrc.cpp_itfs import utils
    from csrc.cpp_itfs.pa import pa_ragged

    source = Path(utils.AITER_CORE_DIR, "csrc/cpp_itfs/pa")
    kernel = (source / "pa_ragged.cuh").read_text()
    keys, reduce = (source / "pa_kernels.cuh").read_text().split(REDUCE, 1)
    end = kernel.rindex("}", 0, kernel.index("// Grid: (num_heads"))
    for name in (*PLACES, *(f"{n}m" for n in PLACES), "brief"):
        marked, at = name.endswith("m"), folder / "decode" / name
        at.mkdir(parents=True, exist_ok=True)
        one = "num_partitions = 1;" if name == "brief" else WHOLE
        inner = _put(keys, SCORED, SCORED + KEYS_IN * marked) + REDUCE
        (at / "kernels.cuh").write_text(inner + _put(reduce, WHOLE, one))
        text = kernel[:end] + ENDED * marked + kernel[end:]
        text = _put(text, '"pa_kernels.cuh"', f'"{at}/kernels.cuh"')
        first = CLAIM.get(name.removesuffix("m"), "") + TICK * marked + FIRST
        (at / "pa_ragged.cuh").write_text(_put(text, FIRST, first))
    now, compile_op = ["served"], pa_ragged.compile_template_op

    def compiled(template, md_name, includes, **kwargs):
        if (name := now[0]) != "served":
            ours = str(folder / "decode" / name / "pa_ragged.cuh")
            includes = [ours if i.endswith("pa_ragged.cuh") else i for i in includes]
        kwargs["func_name"] = f"compass_{name}_{kwargs['npar_loops']}"
        return compile_op(template, md_name, includes, **kwargs)

    def registers(name, loops):
        library = Path(utils.BUILD_DIR, f"compass_{name}_{loops}", "lib.so")
        return vector_registers(library.read_bytes())

    pa_ragged.compile_template_op = compiled
    return now, registers


def vector_registers(library: bytes) -> int:
    """The vector registers of the decode kernel of a compiled `library`, off its code
    object's metadata, a MessagePack map with its keys in order."""
    of = rb"\.name(?:\xd9.|\xda..|[\xa0-\xbf])(_Z\w+).*?\.vgpr_count(?:\xcc(.)|([\0-\x7f]))"
    read = re.findall(of, library, re.DOTALL)
    counts = {(a or b)[0] for name, a, b in read if REDUCE.encode() not in name}
    if len(counts) != 1:
        raise ValueError(
            f"the decode kernel's library states {counts} vector registers"
        )
    return counts.pop()


def recorder(folder: Path) -> dict[str, str]:
    """The variables under which AITER compiles its prompt kernel into `folder` as one
    that writes each group's times, off a copy of its Composable Kernel."""
    from csrc.cpp_itfs import utils

    copy = folder / "composable_kernel"
    if not copy.exists():
        new = copy.with_suffix(".new")
        shutil.rmtree(new, ignore_errors=True)
        shutil.copytree(Path(utils.AITER_CORE_DIR, "3rdparty", copy.name), new)
        at = new / "include/ck_tile/ops/fmha/kernel/fmha_batch_prefill_kernel.hpp"
        at.write_text(_put(at.read_text(), ENTRY, RECORD))
        new.rename(copy)
    return {"CK_DIR": str(copy), "AITER_JIT_DIR": str(folder / "jit_recorded")}


def _keep_in(folder) -> Path:
    """Have AITER, not imported yet, keep the kernels it compiles in `folder`."""
    folder = Path(folder).absolute()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["AITER_ROOT_DIR"] = str(folder / "aiter")
    os.environ["AITER_JIT_DIR"] = str(folder / "jit")
    return folder


def prompts(slots: int = 300_000) -> Callable:
    """What gives the call of AITER's prompt attention over a `Launch`, as SGLang's
    backend makes it, and the room a recording build writes its groups' times in."""
    import torch
    from aiter import mha_batch_prefill_func

    half = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(16384, HEADS, SIZE, **half)
    keys, values = (torch.randn(slots, KV_HEADS, SIZE, **half) for _ in range(2))

    def launch(requests, longest=0, record=False):
        n, new, held = len(requests), *zip(*((q, q + c) for q, c in requests))
        ends = (torch.tensor([0, *x]).cumsum(0).int().cuda() for x in (new, held))
        pages = torch.arange(sum(held), device="cuda").int()
        longest = max(longest, *new)
        args = query[: sum(new)], keys, values, *ends, pages, longest, max(held)
        extra, room = {"softmax_scale": SIZE**-0.5, "causal": True}, None
        if record:  # every launch recorded has the long tile
            lens, waves = (n + 1) // 2 * 2, 4 * HEADS * n * -(-longest // Prompt.TILE)
            room = torch.zeros(lens + 8 * waves, device="cuda", dtype=torch.int32)
            room[:lens], extra["kv_last_page_lens"], room = 1, room[:n], room[lens:]
        return partial(mha_batch_prefill_func, *args, **extra), room

    return launch


def reader(times: int = 1) -> Callable[[], None]:
    """What launches a kernel that reads 1 GB and writes 8 bytes, `times` over."""
    import torch

    read = torch.ones(1 << 27, device="cuda", dtype=torch.int64)

    def ahead():
        for _ in range(times):
            read.sum()

    return ahead


def groups(room) -> np.ndarray:
    """Each group's start and end, in ticks of 10 ns, its die, engine and unit, in the
    launch's order, from the `room` its four waves wrote."""
    waves = room.cpu().numpy().view(np.int64).reshape(-1, 4, 4)
    start, end, unit = waves[:, :, 0].min(1), waves[:, :, 1].max(1), waves[:, :, 2] >> 8
    place = np.stack((waves[:, :, 3] & 15, unit >> 4 & 15, unit & 15), 1)
    if not start.all() or (place != place[:, :, :1]).any():
        raise ValueError("a group wrote no times, or was on several units")
    return np.stack((start - start.min(), end - start.min(), *place[:, :, 0].T), 1)


def record(out: str, run: int) -> None:
    """Write to `out` the `groups` of each of `RECORDED` in each pass of a `run`."""
    import torch

    from compass.pricing.step import serve_record

    launch, ahead, passes = prompts(), reader(), []
    made = [launch(*of, record=True) for of in RECORDED]
    with torch.inference_mode():
        for n in range(RUN_PASSES):
            order = [*made]
            random.Random(RUN_PASSES * run + n).shuffle(order)
            serve_record.timed({i: call for i, (call, _) in enumerate(order)}, 1, ahead)
            passes.append([groups(room) for _, room in made])
    np.savez(out, *map(np.stack, zip(*passes)))


def unshared(launch: np.ndarray) -> np.ndarray:
    """The seconds of the `groups` of a launch, a row for each turn of the engines, of
    the turns whose every group had its unit to itself."""
    start, end, *place = launch.T
    on = np.all([p[:, None] == p for p in place], 0)
    on &= (start[:, None] < end) & (end[:, None] > start)
    took, held = ((x.reshape(-1, ENGINES)) for x in ((end - start) / 1e8, on.sum(1)))
    return took[(held == 1).all(1)]


def own_speeds(two: np.ndarray, five: np.ndarray) -> tuple[float, float]:
    """The speeds of the older and the younger of two groups on a unit, one's alone
    being 1, from the `groups` of a pass of `OWN`: an engine's first five groups of the
    second launch take a unit each, and its next five join them."""
    alone = np.median(unshared(two), 0)
    took = ((five[:, 1] - five[:, 0]) / 1e8).reshape(2, 5, ENGINES)
    older, younger = np.median(took, 1)
    speeds = alone / older, 1 - (younger - alone) / older
    return tuple(np.median(speeds, 1).tolist())


def shared_speeds(first, second, apart, short) -> tuple[float, float]:
    """The same from the seconds of `beside`'s launches with the longer request `first`
    and `second`, on units `apart`, and of the `short` one's group: a longer group lasts
    ``short (1 - older) / younger`` more when first, else ``short (1 - younger) / older``.
    """
    a, b = (first - apart) / short, (second - apart) / short
    return (1 - a) / (1 - a * b), (1 - b) / (1 - a * b)


def fitted(price, took, costs, steps) -> np.ndarray:
    """The `costs` whose `price` has the least squares of its relative errors on the
    seconds `took`, from those given, by `steps`. It prints each one's variance
    inflation: how far the launches leave it tied to the others."""
    for _ in range(6):  # the walk is linear in its costs between changes of order
        at = price(costs) / took
        moved = [price(costs + step) / took - at for step in np.diag(steps)]
        slope = np.stack(moved, 1) / steps
        costs = costs + np.linalg.lstsq(slope, 1 - at, rcond=None)[0]
        costs = np.maximum(costs, 2e-9)
    tied = np.diag(np.linalg.inv(slope.T @ slope)) * (slope**2).sum(0)
    print("fitted, us", in_us(costs), "variance inflation", tied.round(1), flush=True)
    return costs


def prompt_costs(us: Mapping, speeds: Sequence[float], spread: float) -> dict:
    """`attention_walk.Prompt`'s costs from the median seconds of `KNOWN`, given the
    `speeds` and the `spread`. The launches of `SHORT` are of one request, and leave a
    launch's own cost and a returning group's to the other tile."""

    def told(short, tile):
        tiles = {str(Prompt.SHORT): short, str(Prompt.TILE): tile}
        tiles = {k: dict(zip(Prompt.COSTS, map(float, v))) for k, v in tiles.items()}
        return {"tiles": tiles, "speeds": [*speeds], "spread": spread}

    def fit(launches, of, costs, steps):
        def price(costs):
            walk = Prompt(of(costs))
            return np.array([walk.seconds(r, HEADS, most) for r, most in launches])

        took = np.array([us["prompt", *launch] for launch in launches])
        return fitted(price, took, np.array(costs), np.array(steps))

    steps = (5e-7, 1e-7, 4e-9, 1e-7, 1e-7, 5e-8)
    guess = (5e-6, 2.5e-6, 8e-8, 9.6e-6, 1.6e-6, 5e-7)
    others = [launch for launch in KNOWN if launch not in SHORT]
    tile = fit(others, lambda costs: told(costs, costs), guess, steps)
    of_short = lambda costs: told((tile[0], *costs, tile[5]), tile)  # noqa: E731
    return of_short(fit(SHORT, of_short, tile[1:5], steps[1:5]))


def in_us(seconds) -> np.ndarray:
    return (np.asarray(seconds) * 1e6).round(3)


def first_engine(marks: np.ndarray, contexts: Sequence[int]) -> np.ndarray:
    """When the first engine's groups of the rows as long as the first started, had
    their first keys and ended, in the order they started, from a launch's `marks`."""
    rows = [i for i in range(0, len(contexts), ENGINES) if contexts[i] == contexts[0]]
    own = marks[:, : -(-contexts[0] // PARTITION), rows, 0].reshape(-1, 4)
    return own[np.lexsort((own[:, 3], own[:, 0]))][:, [0, 3, 1]]


def after_load(own: np.ndarray, places: int) -> float:
    """The seconds from a group's first keys to the start of the next at its place, of
    `first_engine`'s groups with `places` on each of its five units."""
    start, loaded, end = own.T
    rest = np.median((end - loaded)[10 * places : -5 * places])
    ends = np.sort(end)[5 * places : -5 * places]
    return float(rest + np.median(start[10 * places :] - ends)) / 1e8


def decode_costs(us: Mapping, marks: Mapping, registers: int, partitions) -> dict:
    """`attention_walk.Decode`'s costs, but for a launch's own, from the median seconds
    `us` of `cases` and the `first_engine` groups of those recorded.

    A unit with all three places taken always has a load to run, so the time between
    two groups' ends is one; with one or two taken, a place has a load and a rest."""

    def less(name, low, high, by=1.0):
        return (us[*name, high] - us[*name, low]) / by

    each = KV_HEADS / 5  # an engine's groups go to its five units
    every, after, seen, reduce = {}, {}, {}, {}
    for b, n in PLACES.items():
        every[b] = [less(("rate", b, k), 16, 32, by=16 * each) for k in TOKENS]
        after[b] = [after_load(marks["loads", b, k], n) for k in TOKENS]
        held = [marks["seen", b, p] for p in SEEN]
        seen[b] = [int((g[:, 0] < g[:, 2].min()).sum()) for g in held]
    long = [less(("long", n), 32, 96, by=64 * each) for n in LOADING]
    load = [*every["160"][:-1], long[0]]
    for b, n in PLACES.items():
        marked = in_us(np.add(load, after[b]) / n)
        print(f"{b} registers, us between ends {in_us(every[b])}, by marks {marked}")
        print(f"  groups an engine, of a row of {SEEN} partitions: {seen[b]}")
    for count, at in LENGTHS.items():
        rows = [[(count, n, p) for p in at] for n in (1, Decode.MANY)]
        read = [[less(("reduce", *x), "brief", "160") for x in xs] for xs in rows]
        one, many = np.maximum(read, 0).tolist()
        reduce[str(count)] = {"partitions": [*at], "one_row": one, "rows_32": many}
        print(f"reduce kernel of {count} at {at}, us, 0 if less: {in_us(read)}")
    row, usual = (less(("alike", b), 16, 256, by=240) for b in ("brief", "160"))
    print(f"a row, us: {in_us(row)}, by the usual build {in_us(usual)}", flush=True)
    die, place = (
        less(("returning", b), 512, 1024, by=512 * 32 * KV_HEADS)
        for b in ("160", "352")
    )
    rest = [
        np.subtract(every["352"], load),
        np.subtract(np.multiply(every["248"], 2), load),
        np.minimum(after["160"], np.multiply(load, 2)),
    ]
    return {
        **{"tokens": [*TOKENS], "load": load, "rest": np.array(rest).tolist()},
        "places": {b: round(at[-1] / 5) for b, at in seen.items()},
        **{"registers": registers, "partitions": partitions},
        "units_loading": [5 * n for n in LOADING],
        "factor": [s / long[0] for s in long],
        **{"reduce": reduce, "row": row},
        "returning_die": die * attention_walk.CARD[0],
        "returning_place": place * attention_walk.UNITS,
    }


def launch_cost(us: Mapping, costs: Mapping) -> float:
    """A decode launch's own seconds: the least squares of the relative errors on the
    seconds `us` of the launches `alone`, beside the other `costs`."""
    off, weight = 0.0, 0.0
    for (contexts, count), took in us.items():
        only = {"launch": 0, "partitions": {str(count): max(contexts)}}
        walked = Decode({**costs, **only}).seconds(contexts, KV_HEADS)
        off, weight = off + (took - walked) / took**2, weight + 1 / took**2
    return max(0.0, off / weight)


def decodes(now: list[str], slots: int = 2_500_000) -> Callable:
    """What gives the call of AITER's decode attention over a graph's rows at some
    contexts, as SGLang's backend makes it, on the build it puts in `now`, and the room
    a recording build writes its groups' times in."""
    import torch
    from csrc.cpp_itfs.pa.pa_ragged import paged_attention_ragged

    half = {"device": "cuda", "dtype": torch.bfloat16}
    ints = {"device": "cuda", "dtype": torch.int32}
    query = torch.randn(MANY_ROWS, HEADS, SIZE, **half)
    keys, values = (torch.randn(slots, 1, KV_HEADS, SIZE, **half) for _ in range(2))
    work = torch.empty(MANY_ROWS * HEADS * 128 * (SIZE + 4), **half)
    last, one = torch.ones(MANY_ROWS, **ints), torch.ones(1, device="cuda")

    def launch(contexts, count, build="served", own=ENGINES):
        n, lens = len(contexts), torch.tensor(contexts, **ints)
        pages, marks = torch.arange(sum(contexts), **ints), None
        theirs = (torch.arange(n, **ints) % ENGINES < own).repeat_interleave(lens)
        pages = torch.where(theirs, pages, pages % PARTITION)
        ends = torch.tensor([0, *contexts], **ints).cumsum(0).int()
        if build.endswith("m"):
            marks = torch.zeros(KV_HEADS, count, n, 4, 4, device="cuda").long()
        args = (
            *(torch.empty_like(query[:n]), work, query[:n], keys, values, SIZE**-0.5),
            *(ends, pages, last, 1, count, None, "auto", "NHD", 0.0, one, one, None),
            *(PARTITION, 1, marks),
        )

        def call():
            now[0] = build
            paged_attention_ragged(*args)

        return call, marks

    return launch


def read_prompts(folder: Path, ahead, timed) -> tuple[dict, dict, dict]:
    """Every pass's seconds of the launches of prompts, on SGLang's own kernel;
    `attention_walk.Prompt`'s costs; and the two speeds in each pass, by the shape of
    the launches they are read from."""
    launch, turns, speeds = prompts(), {}, []
    pairs = {s: [beside(*s, between) for between in (1, 3)] for s in SHAPES}
    known = [*KNOWN, *(x for both in pairs.values() for two in both for x in two)]
    calls = {("prompt", *x): launch(*x)[0] for x in known}
    calls |= {("random", *x): launch(*x)[0] for x in drawn()}
    took = timed(calls, PASSES["prompts"], ahead)
    us = {name: median(s) for name, s in took.items()}
    for run in range(RUNS):
        out = f"{folder}/groups{run}.npz"
        code = f"from {__spec__.name} import record; record({out!r}, {run})"
        env = {**os.environ, **recorder(folder)}
        subprocess.run([sys.executable, "-c", code], env=env, check=True)
        read = dict(zip(RECORDED, np.load(out).values()))
        speeds += map(own_speeds, *(read[x] for x in OWN))
        for x, passes in read.items():
            turns[x, run] = rows = np.concatenate([*map(unshared, passes)])
            dies = (rows - rows.mean(1, keepdims=True)).reshape(-1, 4, 4).mean((0, 1))
            sd = in_us(np.median(rows.std(1)))
            print(
                f"run {run}, {len(x[0])} of {x[0][0]} tokens: spread {sd} us, dies {in_us(dies)}"
            )
    spread = float(np.median(np.concatenate([*turns.values()]).std(1)))
    costs = prompt_costs(us, np.median(speeds, 0).tolist(), spread)
    walk, shapes = Prompt({**costs, "spread": 0.0}), {OWN: speeds}
    for shape, both in pairs.items():
        (first, second), apart = ([took["prompt", *x] for x in two] for two in both)
        short = walk.seconds((shape[0],) * 2, HEADS) - walk.tiles[Prompt.TILE][0]
        passes = zip(first, second, np.mean(apart, 0))
        shapes[shape] = [shared_speeds(*seconds, short) for seconds in passes]
    return took, costs, shapes


def read_decodes(launch, registers, partitions, step, layers, ahead, timed):
    """Every pass's seconds of the decode launches, and `attention_walk.Decode`'s costs.
    Those `alone` are timed in a step's `layers`, each behind the products `step`
    launches, against the same without them."""
    import torch

    cased, passes = cases(), PASSES["decodes"]
    made = {name: launch(*case) for name, case in cased.items()}
    for call, _ in made.values():  # a build's first launch loads it
        call()
    took = timed({name: call for name, (call, _) in made.items()}, passes, ahead)
    marks = {
        name: first_engine(room.cpu().numpy(), cased[name][0])
        for name, (_, room) in made.items()
        if room is not None
    }
    much, alike = torch.ones(1 << 28, device="cuda"), {0: made["alike", "160", 16][0]}

    def written():
        ahead()
        much.zero_()

    behind = [median(timed(alike, passes, by)[0]) for by in (ahead, written)]
    print("us of a launch behind 1 GB read and written", in_us(behind), flush=True)
    if behind[1] <= behind[0]:
        raise ValueError(
            "a launch behind 1 GB written is no dearer than behind it read"
        )

    def every(n, call=lambda: None):
        for _ in range(layers):
            step(n)
            call()

    lone, steps = alone(), {}
    for contexts, count in lone:
        n, most = len(contexts), max(contexts)
        count = count or next(int(c) for c, m in partitions.items() if most <= m)
        steps["step", n] = partial(every, n)
        steps["alone", contexts, count] = partial(every, n, launch(contexts, count)[0])
    took |= timed(steps, passes, reader(12))
    us = {name: median(s) for name, s in took.items()}
    costs = decode_costs(us, marks, registers, partitions)
    own = {x[1:]: (us[x] - us["step", len(x[1])]) / layers for x in steps if x[2:]}
    return took, {**costs, "launch": launch_cost(own, costs)}


def report(operators: Mapping, took: Mapping, shapes: Mapping) -> None:
    """Print what the prices by the `operators` miss of the seconds `took`, of the random
    prompts' means and of the reduce kernel's over many rows, and by how much a step's
    price moves with the speeds read at each of `shapes`."""
    law, costs = Operators(operators), operators["attention_s"]
    means = {x[1]: fmean(s) for x, s in took.items() if x[0] == "random"}
    steps = [*means, ((1, 16000),) * 6]
    rest = [law.products[sum(q for q, _ in requests) - 1] for requests in steps]

    def seconds(**other):
        walk = Prompt({**costs["prompt"], **other})
        return np.array([walk.seconds(requests, HEADS) for requests in steps])

    base, sd = seconds(), costs["prompt"]["spread"]
    for spread in (sd, 7.6e-7, 2.4e-6):
        off = np.abs(seconds(spread=spread)[:-1] / [*means.values()] - 1)
        p50, p90, most = np.percentile(off, (50, 90, 100))
        print(
            f"random prompts at a spread of {in_us(spread)} us: off {p50:.2%} at p50, "
            f"{p90:.2%} at p90, {most:.2%} at most"
        )
    for shape, pairs in shapes.items():
        low, mid, high = np.percentile(pairs, (0, 50, 100), 0)
        moved = [(seconds(speeds=x) - base) / (base + rest) for x in (low, high)]
        print(
            f"speeds at {shape}: {mid.round(3)}, {low.round(3)} to {high.round(3)}, "
            f"which move a step by {np.abs(moved).max():.2%} at most"
        )
    for count, p in CHECK:
        brief, usual = (median(took["check", count, p, b]) for b in ("brief", "160"))
        at, *told = costs["decode"]["reduce"][str(count)].values()
        one, many = (np.interp(p, at, s) for s in told)
        rule, rows = (
            max(one, many * MANY_ROWS / Decode.MANY),
            cases()["check", count, p, "160"][0],
        )
        step = (
            law.attention.decode_s(tuple(rows), KV_HEADS) + law.products[MANY_ROWS - 1]
        )
        print(
            f"reduce kernel, {MANY_ROWS} rows of {p}: {in_us(usual - brief)} us, {in_us(rule)} by "
            f"the rule, {(usual - brief - rule) / step:+.2%} of a step"
        )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], allow_abbrev=False
    )
    node.add_gpu_flag(p)
    p.add_argument("--model", required=True, help="the served model's directory")
    p.add_argument("--host", required=True, help="the node's name")
    p.add_argument("--image", required=True, help="the digest of the image run")
    p.add_argument("--out", required=True, type=Path, help="a new file")
    p.add_argument("--build", required=True, help="the directory of the kernels built")
    p.add_argument("--rows", type=int, default=16384, help="a step's token budget")
    args, flags = p.parse_known_args(argv)
    config = json.loads(Path(args.model, "config.json").read_text())
    names = ("architectures", "num_attention_heads", "num_key_value_heads", "head_dim")
    if [config[n] for n in names] != [[MODEL], HEADS, KV_HEADS, SIZE]:
        p.error(
            f"{args.model} is no {MODEL} of {HEADS} heads of {SIZE}, {KV_HEADS} of keys"
        )
    if len(args.gpu) > 1 or args.out.exists() or args.rows < MANY_ROWS:
        p.error(f"name one GPU, a new --out and {MANY_ROWS} rows or more")
    os.environ["HIP_VISIBLE_DEVICES"] = node.hip_visible(args.gpu)
    folder = _keep_in(args.build)
    import torch
    from aiter.tuned_gemm import tgemm
    from sglang.srt.arg_groups.overrides import resolved_view
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
    from sglang.srt.server_args import prepare_server_args

    from compass.pricing.step import serve_record

    server = prepare_server_args(["--model-path", args.model, *flags])
    server.resolve_once()
    resolved = resolved_view(server)
    key = laws.key(server, resolved, envs, args.image)
    backend = object.__new__(AiterAttnBackend)  # what its partitions follow
    backend.use_mla = backend.use_triton_unified_attention = False
    backend.kv_cache_is_vectorized_5d = False
    backend.max_context_len = resolved.context_length
    backend.max_num_partitions = -(-resolved.context_length // PARTITION)
    buckets = backend._build_decode_partition_buckets()
    partitions = {str(count): limit for _, limit, count in buckets}
    if [*partitions] != [*map(str, LENGTHS)]:
        p.error(f"the server launches {[*partitions]} partitions, not {[*LENGTHS]}")
    # `tgemm.mm` takes its tuned kernel at some row counts.
    linear, ahead, read = partial(tgemm.mm, otype=torch.bfloat16), reader(), []

    def attention(_, units):
        timed = serve_record.timed
        took, prompt, shapes = read_prompts(folder, ahead, timed)
        torch.cuda.empty_cache()
        now, registers = decoders(folder)
        launch = decodes(now)
        for count in LENGTHS:  # the server's own kernel, at each count it launches
            launch([1] * 16, count)[0]()
        held = {n: registers(n, 1) for n in PLACES}
        served = {registers("served", -(-count // 64)) for count in LENGTHS}
        if held != {n: int(n) for n in PLACES} or len(served) != 1:
            raise ValueError(
                f"the kernels hold {held} and the server's {served} registers"
            )
        layers = config["num_hidden_layers"]
        layer = partial(serve_record.products, config, MANY_ROWS, layer=linear)
        more, decode = read_decodes(
            launch, *served, partitions, layer(), layers, ahead, timed
        )
        read.extend((took | more, shapes))
        return took | more, {"prompt": prompt, "decode": decode}

    stated = {
        "attention_kernels": [*attention_walk.KERNELS],
        "attention_timed": attention_walk.TIMED,
    }
    serve_record.time_operators(
        args, config, key, attention, linear, 0, ahead, stated, PASSES
    )
    report(json.loads(args.out.read_text())["operators"], *read)


if __name__ == "__main__":
    main()
