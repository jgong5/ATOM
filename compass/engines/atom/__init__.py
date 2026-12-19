# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's adapter. Every ATOM process Compass simulates imports it (through
`compass.engines.atom.run`), so the engine-neutral core's `compass` logger
hangs under ATOM's `atom` logger, which holds the process's level and console
handler, in the frontend, the engine processes and a standalone run alike."""

import logging

logging.getLogger("compass").parent = logging.getLogger("atom")


def __getattr__(name: str):
    # `ADAPTER` is built on first read: its parts import ATOM and torch, which
    # a process reading only the topology does not hold.
    if name != "ADAPTER":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global ADAPTER
    from compass.engines import EngineAdapter
    from compass.engines.atom import features, run, topology
    from compass.engines.atom.clock_modules import CLOCK_MODULES
    from compass.engines.atom.run import metrics, modules
    from compass.engines.atom.runner import projection

    ADAPTER = EngineAdapter(
        name="atom",
        topology=topology.topology,
        clock_modules=CLOCK_MODULES,
        install=run.runner,
        project=projection.batch_view,
        walk=modules.walk,
        features=features.REGISTRY,
        metrics=metrics.observe,
        kv_connector="compass.engines.atom.kv.connector",
    )
    return ADAPTER
