# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The seconds of vLLM's prefill attention, of a layer's matrix products and of a
decode step's, each timed alone on one card, for the step law's vectors:

    python -m compass.engines.vllm.operators --gpu G --model DIR --host H \\
        --image DIGEST --out FILE

It runs in the image the law's serves are recorded in, on the free rocm-smi GPU
`--gpu`. `H` is the node's name and `DIGEST` the image's. It launches the attention
kernel of the ROCm backend over one prompt of each length of `PROMPTS`, over rows of
one token and over the short prompts of `PAST_END`, and the four products of a layer,
together, at every row count to `--rows`. For the decode steps it launches all the
products of a step of each row count to `DECODE_ROWS`, by the function vLLM's layers
call, back to back. They and each attention launch run behind a kernel that outlasts
their launch, as in a step: on an idle card an attention launch takes up to 0.2 ms
more, and one layer's products hold the gaps between them. A pass takes each launch
once, in an order of its own, as some run slow for several launches in a row; a
launch's time is its median over the passes. One that KFD stops the queues of is
dropped and taken again, as is one that outlasts the kernel ahead of it.

`FILE` gets the ``operators`` a law holds (`step_linear.Operators`), whose
attention costs are fitted on those launches (`attention_costs`), the ``key`` of the
start they hold for, their ``node`` and the attention ``launches`` themselves.
"""

import argparse
import collections
import json
import math
import os
import random
import statistics
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import numpy as np

from compass.core.recording import write_whole
from compass.cost import node
from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.records import _file_digest
from compass.pricing.step.step_linear import TILE, Operators, attention_s

ATTENTION_PASSES, PRODUCT_PASSES, DECODE_PASSES = 15, 9, 5
#: The most requests a step of vLLM holds, unless told otherwise.
DECODE_ROWS = 1024
#: One prompt's (query, cached) tokens, to 70 tiles together, and launches of so many
#: rows of one token.
PROMPTS = tuple(
    (TILE * query, TILE * cached)
    for query in (1, 2, 4, 8, 16, 28, 40, 55, 70)
    for cached in (0, 8, 16, 28, 40, 55, 69)
    if query + cached <= 70
)
RETURNING = (1, 4096)
#: Short prompts whose launch has the groups of one of so many tiles, by cached tokens.
PAST_END = tuple(
    (((TILE, cached),) * 16, tiles) for tiles in (1, 11, 21, 41) for cached in (0, 1024)
)
#: Every launch the attention costs are fitted on.
LAUNCHES = (
    *(((prompt,), 0) for prompt in PROMPTS),
    *((((1, 0),) * n, 0) for n in RETURNING),
    *PAST_END,
)
#: The model whose layer's products `products` launches, and its KV cache's block.
MODEL, BLOCK = "Qwen3ForCausalLM", 16

#: Each request's (query, cached) tokens, and `attention_s`'s `tiles`.
Launch = tuple[tuple[tuple[int, int], ...], int]


def card_counts(gpu: int) -> dict[str, int]:
    """The compute dies of the rocm-smi GPU `gpu`, its shader engines a die and its
    compute units an engine."""
    at = node.KFD / f"topology/nodes/{node._nodes((gpu,))[gpu]}/properties"
    held = {k: int(v) for k, v in map(str.split, at.read_text().splitlines())}
    engines = held["array_count"] // held["simd_arrays_per_engine"]
    units = held["simd_count"] // held["simd_per_cu"]
    dies = held["num_xcc"]
    return {"dies": dies, "engines": engines // dies, "units": units // engines}


def held_tiles(gpu: int, config: Mapping) -> float:
    """The cached tiles of a prompt, all its KV heads' keys and values in two bytes
    each, that the level 2 cache of a die of the rocm-smi GPU `gpu` holds."""
    at = node.KFD / f"topology/nodes/{node._nodes((gpu,))[gpu]}/caches"
    read = [p.read_text().splitlines() for p in at.glob("*/properties")]
    caches = [dict(map(str.split, lines)) for lines in read]
    size = next(int(c["size"]) << 10 for c in caches if c["level"] == "2")
    return size / (4 * TILE * config["num_key_value_heads"] * config["head_dim"])


def attention_costs(
    seconds: Mapping[Launch, float],
    heads: int,
    card: tuple[int, int, int],
    share: int,
    held: float,
) -> dict[str, float]:
    """`Operators.COSTS` from the `seconds` of launches of prompts and of rows of
    one token. Such rows' groups all return at once, so what the most of them take
    over one is shared by the card's units; the other costs but the `held` tiles are the
    least squares of the prompts' launches' relative errors. `share` is `attention_s`'s.
    """
    rows = {len(r): s for (r, _), s in seconds.items() if r[-1][0] == 1}
    most = max(rows)
    returning = (rows[most] - rows[1]) * math.prod(card) / ((most - 1) * heads)
    prompts = [launch for launch in seconds if launch[0][-1][0] > 1]
    took = np.array([seconds[launch] for launch in prompts])

    def priced(costs):
        costs = (*costs[:5], returning, *costs[5:], held)
        at = [attention_s(r, heads, card, costs, tiles, share) for r, tiles in prompts]
        return np.array(at) / took

    costs, step = np.array([rows[1], *[1e-5] * 4, 4e-6, 4e-6]), 1e-8
    for _ in range(6):  # the queue is linear in its costs between changes of order
        at = priced(costs)
        slope = [(priced(costs + step * unit) - at) / step for unit in np.eye(7)]
        costs += np.linalg.lstsq(np.stack(slope, 1), 1 - at, rcond=None)[0]
        costs = np.maximum(costs, 0)  # below 0 a group would read faster alone
    costs = (*costs[:5], returning, *costs[5:], held)
    return dict(zip(Operators.COSTS, map(float, costs)))


def timed(
    calls: Mapping[object, Callable], passes: int, ahead: Callable | None = None
) -> dict[object, list[float]]:
    """Each of `calls`' seconds in every pass, by its key; where `ahead` is given, of
    its kernels back to back, launched while the card still runs `ahead`."""
    import torch

    stops = node.KFD / "proc" / node.kfd_pid()

    def stopped():
        return [int(ms.read_text()) for ms in stops.glob("stats_*/evicted_ms")]

    def seconds(call):
        while True:
            before = stopped()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            if ahead:
                ahead()
            start.record()
            call()
            end.record()
            late = ahead and start.query()
            end.synchronize()
            if not late and stopped() == before:
                return start.elapsed_time(end) / 1e3
            print(
                "a launch KFD stopped the queues of, or one that outlasted the kernel "
                "ahead of it, is dropped",
                flush=True,
            )

    out, order = collections.defaultdict(list), list(calls)
    for key in order[:3]:  # the kernels' first launches, which compile them
        calls[key]()
    for i in range(passes):
        random.Random(i).shuffle(order)
        for key in order:
            out[key].append(seconds(calls[key]))
    return out


def attention(config: Mapping, most: int = 16384) -> Callable[[Launch], Callable]:
    """What gives the launch of the ROCm backend's prefill attention kernel over
    requests of up to `most` query tokens, for a model of `config`."""
    import torch
    from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd

    heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
    size = config["head_dim"]
    # Triton compiles a kernel's loads from a storage of up to 2 GiB another way, and
    # a serve's KV cache is larger.
    blocks = 2**31 // (2 * kv * size * BLOCK) + 1
    half = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(most, heads, size, **half)
    key, value = (torch.randn(most, kv, size, **half) for _ in range(2))
    out, scale = torch.zeros_like(query), torch.ones(1, device="cuda")
    keys = torch.randn(blocks, kv, size // 8, BLOCK, 8, **half)
    values = torch.randn(blocks, kv, size, BLOCK, **half)

    def launch(launched):
        requests, tiles = launched
        lens = [q for q, _ in requests]
        ends = torch.tensor([0, *lens], device="cuda").cumsum(0).int()
        context = [q + c for q, c in requests]
        width = -(-max(context) // BLOCK)
        table = torch.arange(width * len(lens), device="cuda") % blocks
        n = sum(lens)
        args = (
            *(query[:n], key[:n], value[:n], out[:n], "auto", keys, values),
            *(table.view(len(lens), width).int(), ends),
            torch.tensor(context, device="cuda").int(),
            *(max(context), max(*lens, TILE * tiles), scale, scale),
        )
        return lambda: context_attention_fwd(*args, skip_decode=True)

    return launch


def products(config: Mapping, rows: int, step: bool = False) -> Callable[[int], None]:
    """What launches the four matrix products of a layer of `config` over a number
    of rows, to `rows`; with `step`, every layer's and the head's, by the function
    vLLM's layers call, which picks the kernel by the rows and the weight."""
    import torch

    hidden, inner = config["hidden_size"], config["intermediate_size"]
    size, kv = config["head_dim"], config["num_key_value_heads"]
    out = config["num_attention_heads"] * size
    half = {"device": "cuda", "dtype": torch.bfloat16}
    weights = [
        torch.randn(shape, **half)
        for shape in (
            (out + 2 * kv * size, hidden),
            (hidden, out),
            (2 * inner, hidden),
            (hidden, inner),
        )
    ]
    product = torch.nn.functional.linear
    if step:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        product = rocm_unquantized_gemm_impl
        weights *= config["num_hidden_layers"]
        weights.append(torch.randn(config["vocab_size"], hidden, **half))
    x = {w.shape[1]: torch.randn(rows, w.shape[1], **half) for w in weights}

    def launch(n):
        for w in weights:
            product(x[w.shape[1]][:n], w)

    return launch


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    node.add_gpu_flag(p)
    p.add_argument("--model", required=True, help="the served model's directory")
    p.add_argument("--host", required=True, help="the node's name")
    p.add_argument("--image", required=True, help="the digest of the image run")
    p.add_argument("--out", required=True, type=Path, help="a new file")
    p.add_argument("--rows", type=int, default=16384, help="a step's token budget")
    args = p.parse_args(argv)
    config = json.loads(Path(args.model, "config.json").read_text())
    if [MODEL] != config["architectures"]:
        p.error(f"{args.model} is a {config['architectures']}, not a {MODEL}")
    if len(args.gpu) > 1 or args.out.exists() or args.rows < 1:
        p.error("name one GPU, a new --out and one row or more")
    (gpu,) = args.gpu
    os.environ["HIP_VISIBLE_DEVICES"] = node.hip_visible(args.gpu)
    import torch

    from compass.cost import measure
    from compass.engines.vllm import record

    platform, (card,) = measure._platform(args.gpu), node._device(args.gpu)
    measure._quiet(args.gpu, "before the launches")
    card, units = record._card(card), card_counts(gpu)
    layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
    began = time.monotonic()

    def median(*timing):
        return {k: statistics.median(s) for k, s in timed(*timing).items()}

    with torch.inference_mode():
        long = torch.randn(12000, 12000, device="cuda", dtype=torch.bfloat16)
        ahead = partial(torch.mm, long, long)
        launch = attention(config)
        took = median({at: launch(at) for at in LAUNCHES}, ATTENTION_PASSES, ahead)
        share = heads // config["num_key_value_heads"]
        held = held_tiles(gpu, config)
        costs = attention_costs(took, heads, tuple(units.values()), share, held)
        print(f"attention costs {json.dumps(costs)}", flush=True)
        product = products(config, args.rows)
        calls = {n: partial(product, n) for n in range(1, args.rows + 1)}
        by_rows = median(calls, PRODUCT_PASSES)
        step = products(config, DECODE_ROWS, step=True)
        steps = {n: partial(step, n) for n in range(1, DECODE_ROWS + 1)}
        decoding = median(steps, DECODE_PASSES, ahead)
    measure._quiet(args.gpu, "after the launches")
    key = {
        "engine": "vllm",
        "image": args.image,
        "model": _file_digest(args.model, "config.json"),
        "dtype": str(torch.bfloat16),
        "kv_cache_dtype": "auto",
        "block_size": BLOCK,
        "attention_backend": ["ROCM_ATTN"],
        "tensor_parallel_size": 1,
        **keyed_platform(Kind.STEP_LINEAR_LAW, platform),
    }
    operators = {"layers": layers, "heads": heads, **units, "attention_s": costs}
    operators["kv_heads"] = config["num_key_value_heads"]
    operators["attention_timed"] = Operators.TIMED
    operators["products_s"] = [by_rows[n] for n in calls]
    operators["step_products_s"] = [decoding[n] for n in steps]
    Operators(operators)  # refuses what no law could hold
    held = {
        "key": key,
        "node": {"host": args.host, "cards": [card]},
        "passes": {
            "attention": ATTENTION_PASSES,
            "products": PRODUCT_PASSES,
            "step_products": DECODE_PASSES,
        },
        "seconds": time.monotonic() - began,
        "launches": [[*at, s] for at, s in took.items()],
        "operators": operators,
    }
    write_whole(args.out, json.dumps(held) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
