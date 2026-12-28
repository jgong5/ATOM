# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's adapter. Another engine's process imports it too, to price a step law, so
importing it changes nothing of the process: `compass.engines.atom.run` hangs the
`compass` logger under ATOM's."""


def __getattr__(name: str):
    # `ADAPTER` is built on first read: its parts import ATOM and torch, which
    # a process reading only the topology does not hold.
    if name != "ADAPTER":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global ADAPTER
    from compass.engines import EngineAdapter
    from compass.engines.atom import features, topology
    from compass.engines.atom.clock_modules import CLOCK_MODULES
    from compass.engines.atom.run import metrics, modules
    from compass.engines.atom.runner import projection

    ADAPTER = EngineAdapter(
        name="atom",
        topology=topology.topology,
        clock_modules=CLOCK_MODULES,
        project=projection.batch_view,
        walk=modules.walk,
        features=features.REGISTRY,
        metrics=metrics.observe,
        kv_connector="compass.engines.atom.kv.connector",
    )
    return ADAPTER
