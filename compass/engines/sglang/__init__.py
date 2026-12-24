# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang's adapter. SGLang loads it through its own plugin entry point
(`compass.engines.sglang.plugin`), so the engine-neutral core's `compass`
logger hangs under SGLang's `sglang` logger, which holds the process's level
and handler."""

import logging

logging.getLogger("compass").parent = logging.getLogger("sglang")


def __getattr__(name: str):
    # `ADAPTER` is built on first read, as vLLM's is; none of its parts
    # imports SGLang.
    if name != "ADAPTER":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global ADAPTER
    from compass.engines import EngineAdapter
    from compass.engines.sglang import project, topology, walk
    from compass.engines.sglang.clock_modules import CLOCK_MODULES

    ADAPTER = EngineAdapter(
        name="sglang",
        topology=topology.topology,
        clock_modules=CLOCK_MODULES,
        project=project.batch_view,
        walk=walk.walk,
        features={},
        kv_connector="compass.engines.sglang.kv",
    )
    return ADAPTER
