# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM's adapter. vLLM loads it through its own plugin entry points
(`compass.engines.vllm.plugin`), so the engine-neutral core's `compass` logger
hangs under vLLM's `vllm` logger, which holds the process's level and handler."""

import logging

logging.getLogger("compass").parent = logging.getLogger("vllm")


def __getattr__(name: str):
    # `ADAPTER` is built on first read, as ATOM's is; none of its parts
    # imports vLLM.
    if name != "ADAPTER":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global ADAPTER
    from compass.engines import EngineAdapter
    from compass.engines.vllm import project, topology, walk
    from compass.engines.vllm.clock_modules import CLOCK_MODULES

    ADAPTER = EngineAdapter(
        name="vllm",
        topology=topology.topology,
        clock_modules=CLOCK_MODULES,
        project=project.batch_view,
        walk=walk.walk,
        features={},
        kv_connector="compass.engines.vllm.kv",
    )
    return ADAPTER
