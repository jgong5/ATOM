# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One real vLLM start's memory readings, each rank's as vLLM took them:

    python -m compass.engines.vllm.measure --gpu G --out D -- <vllm serve args>

It starts ``vllm serve`` with those arguments under `Worker`, as
`compass.cost.memory.measure.run` says.
"""

import json
import os
from pathlib import Path

from vllm.v1.worker import extensible_kv_cache, gpu_worker

from compass.core.recording import write_whole
from compass.cost.artifacts.naming import member_name
from compass.cost.memory import measure
from compass.engines.vllm import memory

WORKER = "compass.engines.vllm.measure.Worker"
#: What the command tells each rank, as `measure.run` says.
ENV = "COMPASS_VLLM_MEASURE"


class Worker(gpu_worker.Worker):
    """vLLM's GPU worker, writing its rank's readings once it has sized its KV
    cache: from a memory profile taken by the device's free memory, or, where
    the cache is extensible, from what is free after warmup."""

    def determine_available_memory(self) -> int:
        cache = self.cache_config
        fallback, took = gpu_worker.maybe_rocm_profiling_fallback, []

        def profiled(profile):
            took.append((profile, fallback(profile)))
            return took[0][1]

        gpu_worker.maybe_rocm_profiling_fallback = profiled
        try:
            available = super().determine_available_memory()
        finally:
            gpu_worker.maybe_rocm_profiling_fallback = fallback
        if cache.kv_cache_memory_bytes:
            raise ValueError(
                f"kv_cache_memory_bytes is {cache.kv_cache_memory_bytes}, from "
                "an argument or a startup plan, so vLLM profiled no memory"
            )
        [(profile, instead)] = took
        if instead is not None:
            raise ValueError(
                "free memory grew during the profile, so vLLM took its ROCm "
                f"fallback of {instead} bytes; another process left the card"
            )
        told = json.loads(os.environ[ENV])
        dp = told["cards"] // self.parallel_config.world_size
        coords = memory.rank_coords(self.vllm_config, dp, self.rank)
        key = memory.key(
            self.vllm_config, told["platform"], coords.topology, self.get_model()
        )
        self.held = {"key": key.values, "member": memory.split(self, profile)}
        self.file = Path(told["out"], member_name("readings", coords, "json"))
        if not cache.enable_extensible_kv_cache:
            write_whole(self.file, json.dumps(self.held))
        return available

    def compile_or_warm_up_model(self):
        if not self.cache_config.enable_extensible_kv_cache:
            return super().compile_or_warm_up_model()
        size, terms = extensible_kv_cache.measure_kv_cache_bytes, {}

        def sized(**taken):
            terms.update(taken)
            return size(**taken)

        extensible_kv_cache.measure_kv_cache_bytes = sized
        try:
            times = super().compile_or_warm_up_model()
        finally:
            extensible_kv_cache.measure_kv_cache_bytes = size
        terms.pop("requested_memory")
        terms["granularity"] = self.model_runner.extensible_kv_cache.buffer.granularity
        self.held["member"][memory.AFTER_WARMUP] = terms
        write_whole(self.file, json.dumps(self.held))
        return times


def check(member: dict, name: str, key: dict) -> None:
    """Refuse a member of a start at `key` the simulated worker cannot read."""
    memory.parts(member, name, memory.EXTENSIBLE in json.loads(key["engine_config"]))


def main(argv=None) -> None:
    measure.run(
        argv,
        doc=__doc__,
        serve="vllm serve",
        env=ENV,
        command=lambda serve: ["vllm", "serve", *serve, "--worker-cls", WORKER],
        check=check,
    )


if __name__ == "__main__":
    main()
