# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The LP clock for the KV state tier's own clock reads, in a simulated run.

ATOM's KV state tier reads the standard library's clock itself:

- `StateOffloadIndex`'s touch, verify and hold ages, in `atom.model_engine.state_offload`;
- the Kimi-K3 joint park's arm and reclaim stamps;
- the Kimi-K3 scheduler's save-stall clock.

`install` hooks each of those names in its own process (`compass.core.hooks`).
They then age on the clock the simulated run prices on, as `block_manager.py`'s
reads do. They are not in `CLOCK_MODULES`, since `StateOffloadIndex` also
serves an engine that offloads KV without a state tier, whose reads stay real.

`compass.engines.atom.kv.lmcache_offload` installs it when it builds a `kimi_k3` state
tier. It lives here, beside the other patches a simulated run installs
(`fe_fastpaths`, `token_ids`), and not in `compass.engines.atom.kv`, whose modules name
no clock at all (`tests/compass/test_kv_simulated_connector.py`).
"""

from compass.core import hooks

#: The engine modules of the state tier that read the clock themselves, with
#: the names they read it by.
STATE_CLOCK_READS = {
    "atom.model_engine.state_offload": ("monotonic",),
    "atom.kv_transfer.offload.hybrid.kimi_k3.state_tier": ("monotonic",),
    "atom.kv_transfer.offload.hybrid.kimi_k3.connector": ("time",),
}


def install() -> None:
    """Hook each of `STATE_CLOCK_READS` in this process."""
    hooks.install(STATE_CLOCK_READS)
