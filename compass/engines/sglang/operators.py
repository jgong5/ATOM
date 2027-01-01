# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The seconds of a layer's matrix products in SGLang, timed alone on one card, for the
step law:

    python -m compass.engines.sglang.operators --gpu G --model DIR --host H \\
        --image DIGEST --out FILE [the server's own flags]

It runs in the image the law's serves are recorded in, on the free rocm-smi GPU
`--gpu`. `H` is the node's name, `DIGEST` the image's, and the flags are the serve's,
off which `laws.key` makes the ``key``; one that states other kernels than those timed
is refused. With `--tp-size` the products are a rank's, as vLLM's command times them. A
file timed without ``--dp-size`` or a ``--disaggregation-mode`` holds for a server with
them, which runs the same products.

It launches the four products of a layer, by the function SGLang's layers call, at every
row count to `--rows`, each behind a kernel that only reads, as one behind much written
memory takes longer.

`FILE` gets the ``operators`` a law holds (`step_linear.Operators`), the ``key`` and the
``node``."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

from compass.cost import node
from compass.cost.artifacts.keys import differ
from compass.engines.sglang import laws

MODEL = "Qwen3ForCausalLM"
#: What of the key the products timed are for: bfloat16 and AITER's kernels.
TIMED = {
    "device": "cuda",
    "dtype": "auto",
    "kv_cache_dtype": "auto",
    "quantization": None,
    "attention_backend": "aiter",
    "prefill_attention_backend": None,
    "decode_attention_backend": None,
    "page_size": 1,
    "disaggregation_mode": "null",
    "disaggregation_transfer_backend": "mooncake",
    "environment": {},
}
#: The rest of the key: the launches follow these, or cost the same under any.
FREE = {
    "engine",
    "image",
    "model",
    "context_length",
    "decode_graphs",
    "disable_cuda_graph_padding",
    "tp_size",
}
#: What of the config a TP rank holds a part of.
SPLIT = ("num_attention_heads", "num_key_value_heads", "intermediate_size")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], allow_abbrev=False
    )
    node.add_gpu_flag(p)
    p.add_argument("--model", required=True, help="the served model's directory")
    p.add_argument("--host", required=True, help="the node's name")
    p.add_argument("--image", required=True, help="the digest of the image run")
    p.add_argument("--out", required=True, type=Path, help="a new file")
    p.add_argument("--rows", type=int, default=16384, help="a step's token budget")
    args, flags = p.parse_known_args(argv)
    config = json.loads(Path(args.model, "config.json").read_text())
    if [MODEL] != config["architectures"]:
        p.error(f"{args.model} is a {config['architectures']}, not a {MODEL}")
    held = config.get("dtype") or config.get("torch_dtype")
    if held != "bfloat16" or config.get("quantization_config"):
        p.error(f"{args.model} is not in plain bfloat16")
    if len(args.gpu) > 1 or args.out.exists() or args.rows < 1:
        p.error("name one GPU, a new --out and one row or more")
    if not args.out.parent.is_dir():
        p.error(f"--out is in {args.out.parent}, which is no directory")
    os.environ["HIP_VISIBLE_DEVICES"] = node.hip_visible(args.gpu)
    import torch
    from aiter.tuned_gemm import tgemm
    from sglang.srt.arg_groups.overrides import resolved_view
    from sglang.srt.environ import envs
    from sglang.srt.server_args import prepare_server_args

    from compass.pricing.step import serve_record

    server = prepare_server_args(["--model-path", args.model, *flags])
    server.resolve_once()
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")  # as SGLang's launch sets it
    resolved = resolved_view(server)
    key = laws.key(server, resolved, envs, args.image)
    # The key holds the device only where `--device` states it.
    asked = {"device": "cuda"} | {n: v for n, v in key.items() if n not in FREE}
    if other := differ(asked, TIMED):
        p.error(f"not what is timed: {({n: asked.get(n) for n in other})}")
    if not resolved.context_length:
        p.error("name the server's --context-length")
    del key["disaggregation_mode"]
    for split in SPLIT:
        if config[split] % server.tp_size:
            p.error(f"--tp-size does not divide {split}, {config[split]}")
        config[split] //= server.tp_size
    # `tgemm.mm` takes its tuned kernel at some row counts.
    linear = partial(tgemm.mm, otype=torch.bfloat16)
    ahead = partial(serve_record.reader(), 8)
    # AITER keeps 4,096 of the shapes it looked up, so a launch looks its products up again
    serve_record.time_operators(args, config, key, linear, 0, ahead)


if __name__ == "__main__":
    main()
