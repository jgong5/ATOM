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
import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from compass.cost import node
from compass.cost.records import _file_digest
from compass.pricing.step.step_linear import TILE, Operators, attention_s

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
#: The model whose layer's products `serve_record.products` launches, and its KV
#: cache's block.
MODEL, BLOCK = "Qwen3ForCausalLM", 16

#: Each request's (query, cached) tokens, and `attention_s`'s `tiles`.
Launch = tuple[tuple[tuple[int, int], ...], int]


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
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    from compass.pricing.step import serve_record

    def timed(seconds, units):
        launch, heads = attention(config), config["num_attention_heads"]
        took = seconds({at: launch(at) for at in LAUNCHES})
        share = heads // config["num_key_value_heads"]
        held = held_tiles(gpu, config)
        return took, attention_costs(took, heads, tuple(units.values()), share, held)

    key = {
        "engine": "vllm",
        "image": args.image,
        "model": _file_digest(args.model, "config.json"),
        "dtype": str(torch.bfloat16),
        "kv_cache_dtype": "auto",
        "block_size": BLOCK,
        "attention_backend": ["ROCM_ATTN"],
        "tensor_parallel_size": 1,
    }
    serve_record.time_operators(
        args, config, key, timed, rocm_unquantized_gemm_impl, DECODE_ROWS
    )


if __name__ == "__main__":
    main()
