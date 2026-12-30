# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The seconds of a layer's matrix products in vLLM and of a decode step's, each timed
alone on one card, for the step law:

    python -m compass.engines.vllm.operators --gpu G --model DIR --host H \\
        --image DIGEST --out FILE

It runs in the image the law's serves are recorded in, on the free rocm-smi GPU
`--gpu`. `H` is the node's name and `DIGEST` the image's. It launches the four products
of a layer, together, at every row count to `--rows`. For the decode steps it launches
all the products of a step of each row count to `DECODE_ROWS`, by the function vLLM's
layers call. Each launch waits behind kernels that outlast it, for on an idle card its
products hold the gaps between them, and that only read, for a launch can pay for memory
the kernel ahead of it wrote. A pass takes each launch
once, in an order of its own, as some run slow for several launches in a row; a
launch's time is its median over the passes. One that KFD stops the queues of is
dropped and taken again, as is one that outlasts the kernel ahead of it.

`FILE` gets the ``operators`` a law holds (`step_linear.Operators`), the ``key`` of the
start they hold for and their ``node``.
"""

import argparse
import json
import os
from pathlib import Path

from compass.cost import node
from compass.cost.records import _file_digest

#: The most requests a step of vLLM holds, unless told otherwise.
DECODE_ROWS = 1024
#: The model whose layer's products `serve_record.products` launches, and its KV
#: cache's block.
MODEL, BLOCK = "Qwen3ForCausalLM", 16
#: How often the kernel ahead of a launch runs, to outlast a layer's and a decode step's.
READS = 8, 64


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
    os.environ["HIP_VISIBLE_DEVICES"] = node.hip_visible(args.gpu)
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    from compass.pricing.step import serve_record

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
    read = torch.ones(1 << 27, device="cuda", dtype=torch.int64)
    reads = READS[0]

    def ahead():
        for _ in range(reads):
            read.sum()  # reads 1 GB, writes 8 bytes

    def product(x, weight):
        """A decode step's, which are launched after the layer's, and untimed first."""
        nonlocal reads
        reads = READS[1]
        rocm_unquantized_gemm_impl(x, weight)

    serve_record.time_operators(args, config, key, product, DECODE_ROWS, ahead)


if __name__ == "__main__":
    main()
