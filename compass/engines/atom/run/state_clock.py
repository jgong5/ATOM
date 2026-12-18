# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The LP clock for the KV state tier's own clock reads, in a simulated run.

ATOM's KV state tier reads the standard library's clock itself, not through
`compass.core.time_shim`:

- `StateOffloadIndex`'s touch, verify and hold ages, in `atom.model_engine.state_offload`;
- the Kimi-K3 joint park's arm and reclaim stamps;
- the Kimi-K3 scheduler's save-stall clock.

`install` rebinds each of those names, in its own process, to the shim's reading
of it. They then age on the clock the simulated run prices on, as
`block_manager.py`'s reads do. The engine is not edited, so its bytes, and
ATOM's digest, stay the ones its records were made with, and a real run reads
exactly what it did.

`atom.compass.kv.lmcache_offload` installs it when it builds a `kimi_k3` state
tier. It lives here, beside the other patches a simulated run installs
(`fe_fastpaths`, `token_ids`), and not in `atom.compass.kv`, whose modules name
no clock at all (`tests/compass/test_kv_simulated_connector.py`).
"""

import importlib

#: The engine modules of the state tier that read the clock themselves. Each
#: entry gives the name the module reads it by, and `compass.core.time_shim`'s
#: name for the reading of it that takes the LP clock (None: the shim module
#: itself).
STATE_CLOCK_READS = (
    ("atom.model_engine.state_offload", "monotonic", "read_monotonic"),
    (
        "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier",
        "monotonic",
        "read_monotonic",
    ),
    ("atom.kv_transfer.offload.hybrid.kimi_k3.connector", "time", None),
)


def install() -> None:
    """Rebind each of `STATE_CLOCK_READS` to its LP-clock reading in this
    process. Each reading takes the standard library's clock while no LP
    runtime is installed, so this is idempotent and harmless in any process.
    A module that no longer reads a name refuses, since its read would then
    age on the wall clock unseen."""
    from compass.core import time_shim

    for module, name, reading in STATE_CLOCK_READS:
        held = importlib.import_module(module)
        if not hasattr(held, name):
            raise RuntimeError(
                f"{module} reads no {name}: the state tier's clock reads moved, "
                "and a simulated run would age them on the wall clock"
            )
        setattr(
            held, name, time_shim if reading is None else getattr(time_shim, reading)
        )
