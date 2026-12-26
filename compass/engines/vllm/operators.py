# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The seconds of vLLM's prefill attention and of a layer's matrix products, each
timed alone on one card, for the step law's vector of the steps with a prompt:

    python -m compass.engines.vllm.operators --gpu G --model DIR --host H \\
        --image DIGEST --out FILE

It runs in the image the law's serves are recorded in, on the free rocm-smi GPU
`--gpu`. `H` is the node's name and `DIGEST` the image's. It launches the attention
kernel of the ROCm backend over one prompt of each length of `PROMPTS` and over rows
of one token, and the four products of a layer, together, at every row count to
`--rows`. A pass takes each launch once, in an order of its own, as some run slow
for several launches in a row; a launch's time is its median over the passes. One
that KFD stops the queues of is dropped and taken again.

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
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from functools import partial
from pathlib import Path

import numpy as np

from compass.core.recording import write_whole
from compass.cost import node
from compass.cost.artifacts import Kind, keyed_platform
from compass.cost.records import _file_digest
from compass.pricing.step.step_linear import TILE, Operators, attention_s

ATTENTION_PASSES, PRODUCT_PASSES = 15, 9
#: One prompt's (query, cached) tokens, to 70 tiles together, and launches of so many
#: rows of one token.
PROMPTS = tuple(
    (TILE * query, TILE * cached)
    for query in (1, 2, 4, 8, 16, 28, 40, 55, 70)
    for cached in (0, 8, 16, 28, 40, 55, 69)
    if query + cached <= 70
)
RETURNING = (1, 64, 256, 1024, 2048, 4096)
#: The model whose layer's products `products` launches, and its KV cache's block.
MODEL, BLOCK = "Qwen3ForCausalLM", 16

Launch = tuple[tuple[int, int], ...]


def card_counts(gpu: int) -> dict[str, int]:
    """The compute dies of the rocm-smi GPU `gpu`, its shader engines a die and its
    compute units an engine."""
    at = node.KFD / f"topology/nodes/{node._nodes((gpu,))[gpu]}/properties"
    held = {k: int(v) for k, v in map(str.split, at.read_text().splitlines())}
    engines = held["array_count"] // held["simd_arrays_per_engine"]
    units = held["simd_count"] // held["simd_per_cu"]
    dies = held["num_xcc"]
    return {"dies": dies, "engines": engines // dies, "units": units // engines}


def attention_costs(
    seconds: Mapping[Launch, float], heads: int, card: tuple[int, int, int]
) -> dict[str, float]:
    """`Operators.COSTS` from the `seconds` of launches of one prompt and of rows
    of one token. Such rows' groups all return at once, so what the most of them
    take over one is shared by the card's units; the other costs are the least
    squares of the one-prompt launches' relative errors."""
    rows = {len(r): s for r, s in seconds.items() if r[-1][0] == 1}
    most = max(rows)
    returning = (rows[most] - rows[1]) * math.prod(card) / ((most - 1) * heads)
    prompts = [r for r in seconds if r[-1][0] > 1]
    took = np.array([seconds[r] for r in prompts])

    def priced(costs):
        costs = (*costs, returning)
        return np.array([attention_s(r, heads, card, costs) for r in prompts]) / took

    costs, step = np.array([rows[1], 1e-5, 1e-5, 1e-5]), 1e-8
    for _ in range(6):  # the queue is linear in its costs between changes of order
        at = priced(costs)
        slope = [(priced(costs + step * unit) - at) / step for unit in np.eye(4)]
        costs += np.linalg.lstsq(np.stack(slope, 1), 1 - at, rcond=None)[0]
    return dict(zip(Operators.COSTS, (*map(float, costs), float(returning))))


def timed(calls: Mapping[object, Callable], passes: int) -> dict[object, list[float]]:
    """Each of `calls`' seconds in every pass, by its key."""
    import torch

    stops = node.KFD / "proc" / node.kfd_pid()

    def stopped():
        return [int(ms.read_text()) for ms in stops.glob("stats_*/evicted_ms")]

    def seconds(call):
        while True:
            before = stopped()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            call()
            end.record()
            end.synchronize()
            if stopped() == before:
                return start.elapsed_time(end) / 1e3
            print("a launch KFD stopped the queues of is dropped", flush=True)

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
    size, blocks = config["head_dim"], 9000
    half = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.randn(most, heads, size, **half)
    key, value = (torch.randn(most, kv, size, **half) for _ in range(2))
    out, scale = torch.zeros_like(query), torch.ones(1, device="cuda")
    keys = torch.randn(blocks, kv, size // 8, BLOCK, 8, **half)
    values = torch.randn(blocks, kv, size, BLOCK, **half)

    def launch(requests):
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
            *(max(context), max(lens), scale, scale),
        )
        return lambda: context_attention_fwd(*args, skip_decode=True)

    return launch


def products(config: Mapping, rows: int) -> Callable[[int], None]:
    """What launches the four matrix products of a layer of `config` over a number
    of rows, to `rows`."""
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
    x = {w.shape[1]: torch.randn(rows, w.shape[1], **half) for w in weights}

    def launch(n):
        for w in weights:
            torch.nn.functional.linear(x[w.shape[1]][:n], w)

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

    def median(calls, passes):
        return {k: statistics.median(s) for k, s in timed(calls, passes).items()}

    with torch.inference_mode():
        launch = attention(config)
        requests = [(prompt,) for prompt in PROMPTS]
        requests += [((1, 0),) * n for n in RETURNING]
        took = median({r: launch(r) for r in requests}, ATTENTION_PASSES)
        costs = attention_costs(took, heads, tuple(units.values()))
        print(f"attention costs {json.dumps(costs)}", flush=True)
        product = products(config, args.rows)
        calls = {n: partial(product, n) for n in range(1, args.rows + 1)}
        clocks, done = [], threading.Event()

        def watch():
            while not done.wait(1):
                with suppress(OSError):  # the driver answers none now and then
                    clocks.append(record._core_mhz(card))

        threading.Thread(target=watch, daemon=True).start()
        by_rows = median(calls, PRODUCT_PASSES)
        done.set()
    measure._quiet(args.gpu, "after the launches")
    loaded = [mhz for mhz in clocks if mhz is not None]
    card["core_mhz"] = statistics.median(loaded) if loaded else None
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
    kv_heads = config["num_key_value_heads"]
    counts = {"layers": layers, "heads": heads, "kv_heads": kv_heads, **units}
    operators = {**counts, "attention_s": costs}
    operators["products_s"] = [by_rows[n] for n in calls]
    Operators(operators)  # refuses what no law could hold
    held = {
        "key": key,
        "node": {"host": args.host, "cards": [card]},
        "passes": {"attention": ATTENTION_PASSES, "products": PRODUCT_PASSES},
        "seconds": time.monotonic() - began,
        "launches": [[r, s] for r, s in took.items()],
        "operators": operators,
    }
    write_whole(args.out, json.dumps(held) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
