# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's step law: the key a recorded serve, the timed operators and a run that
prices by the law are matched by. It imports no SGLang: its caller hands it over."""

import json
import os

from compass.cost.records import _file_digest
from compass.engines.sglang import memory

#: The arguments the key always states, as SGLang resolves them.
STATED = """
    dtype kv_cache_dtype quantization attention_backend prefill_attention_backend
    decode_attention_backend context_length page_size tp_size
    disable_cuda_graph_padding disaggregation_mode disaggregation_transfer_backend
""".split()
#: Which steps are made, not what a given step costs: a record states them.
RECORDED = {
    *memory.SCHEDULER.split(),
    *("max_running_requests", "mem_fraction_static", "max_total_tokens"),
}
#: The arguments that cannot move a step's time. Any other off its default is in the
#: key, by its name.
IDLE = memory.IDLE - RECORDED - {*STATED, *memory.GRAPHS.split(), "dp_size"}
IDLE_ENV = f"""{memory.IDLE_ENV}
    # Where AITER keeps the kernels it built.
    AITER_ROOT_DIR AITER_JIT_DIR
"""


def key(server_args, resolved, envs, image: str) -> dict:
    """The key, but for its platform, of the step law of a server started with
    `server_args` in the image of digest `image`: `resolved` is SGLang's view of them
    once resolved, and `envs` its registry of variables."""
    stated = {
        "engine": "sglang",
        "image": image,
        "model": _file_digest(server_args.model_path, "config.json"),
        **{name: getattr(resolved, name) for name in STATED},
        "decode_graphs": resolved.cuda_graph_config.decode.bs,
        **memory.off_default(server_args, IDLE | RECORDED | {*STATED}),
        "environment": {
            name: os.environ.get(name) for name in memory.environment(envs, IDLE_ENV)
        },
    }
    return json.loads(json.dumps(stated, sort_keys=True, default=str))
