# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One real SGLang start's memory readings, each rank's as SGLang took them:

    python -m compass.engines.sglang.measure --gpu G --out D -- <server args>

It starts ``sglang.launch_server`` with those arguments, as
`compass.cost.measure.run` says; `plugin.general` hooks `record` into
each rank.
"""

import gc
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from compass.core.recording import write_whole
from compass.cost import measure
from compass.cost.memory.readings import MemoryReadings, ModelTerms
from compass.engines.sglang import memory
from compass.engines.sglang.plugin import MEASURE_ENV

GIB = 1 << 30


def record(orig, self, *args, **kwargs):
    """SGLang's `ModelRunner.alloc_memory_pool`, which sizes the KV pool from the
    memory free before the load and now: this rank's readings are written from
    both first, each read as SGLang reads it, the least over the ranks."""
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.device import get_available_gpu_memory

    from compass.engines.sglang.runner import Runner

    told, p = json.loads(os.environ[MEASURE_ENV]), get_parallel()
    gc.collect()
    now = get_available_gpu_memory(
        self.device,
        self.gpu_id,
        distributed=p.launch_world_size > 1,
        cpu_group=p.world_group.cpu_group,
    )
    before, after = round(self.pre_model_load_memory * GIB), round(now * GIB)
    # A simulated rank subtracts its meta build, and the loaded model may differ from
    # that: under MLA SGLang moves a layer's up-projection out of its parameters.
    built = SimpleNamespace(model_config=self.model_config)
    Runner.load_model(built)
    model = ModelTerms.from_tree(built.model, activations=None)
    capacity = torch.cuda.mem_get_info(self.gpu_id)[1]
    held = {
        "capacity_bytes": capacity,
        "driver_and_collective_reserve_bytes": capacity - before,
        "allocator_retained_after_load_bytes": before
        - after
        - model.weights.nbytes
        - model.buffers.nbytes,
        # SGLang sizes the pool before any forward.
        "persistent_forward_buffer_bytes": 0,
        "activation_bytes": 0,
        "warmup_tokens": 0,
        "cudagraph_pool_bytes": None,
    }
    name = memory.member(self.server_args, p.dp_rank or 0, p.tp_rank)
    key = memory.key(self.server_args, told["platform"])
    write_whole(
        Path(told["out"], name), json.dumps({"key": key.values, "member": held})
    )
    return orig(self, *args, **kwargs)


def main(argv=None) -> None:
    measure.run(
        argv,
        doc=__doc__,
        serve="sglang.launch_server",
        env=MEASURE_ENV,
        command=lambda serve: [sys.executable, "-m", "sglang.launch_server", *serve],
        check=lambda member, name, key: MemoryReadings.from_member(member, name),
    )


if __name__ == "__main__":
    main()
