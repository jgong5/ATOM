# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which KV transfer may move a Qwen3.8 engine's caches.

Kept out of `qsa_cache_rules`, which `offload.config` imports: this module
imports `KVConnectorFactory`, whose module imports `offload.config`. Imports
neither Triton nor AITER, so CPU CI runs its tests.
"""

from atom.kv_transfer.disaggregation.factory import (
    KVConnectorFactory,
    resolve_pd_backend,
)

# The P/D connectors that move a request's GDN and PLE state slots beside its
# QSA pages, as the slot regions `Qwen4ExpMetadataBuilder.get_kv_transfer_tensors`
# publishes. `compass`, Compass's simulated connector, stands in for Mooncake.
# MoRIIO registers the per-request state from the KV cache tensors instead,
# which hold the GDN state but not the PLE windows.
PD_STATE_CONNECTORS = ("mooncake", "compass")


def kv_transfer_leaves(config) -> list[str]:
    return [name for name, _ in KVConnectorFactory.leaf_connectors(config) or ()]


def offload_tier_configured(config) -> bool:
    """Whether a KV offload tier, which reads the PAGE checkpoint image, is
    configured: the one transfer that keeps GDN and PLE checkpoints in PAGE
    units instead of fork slots."""
    return any(
        KVConnectorFactory.is_offload_backend(name)
        for name in kv_transfer_leaves(config)
    )


def pd_state_connector(config) -> str | None:
    """The P/D connector that moves this engine's state slots, else None."""
    return resolve_pd_backend(getattr(config, "kv_transfer_config", None))


def check_kv_transfer(config) -> None:
    """An offload tier must read the PAGE checkpoint image, which carries the
    GDN and PLE state; a P/D connector must move their state slots beside the
    QSA pages, alone and without speculative decoding."""
    leaves = kv_transfer_leaves(config)
    for name in leaves:
        if KVConnectorFactory.is_offload_backend(name):
            if not KVConnectorFactory.reads_page_images(name):
                raise ValueError(
                    "Qwen3.8 offload supports lmcache_offload and lmcache_mp; "
                    f"kv_connector={name!r} does not read the QSA/GDN/PLE PAGE "
                    "checkpoint image."
                )
            continue
        if name not in PD_STATE_CONNECTORS:
            # Any other P/D connector moves the QSA pages alone, and decode
            # would continue from a zero recurrent state: wrong output, no error.
            raise ValueError(
                "Qwen3.8 disaggregated serving runs on the mooncake connector: "
                f"kv_connector={name!r} would transfer the QSA pages without "
                "the GDN and PLE state."
            )
        if len(leaves) > 1:
            raise ValueError(
                f"Qwen3.8 disaggregated serving runs kv_connector={name!r} alone: "
                "with an offload tier beside it the GDN and PLE state would be "
                "checkpointed in PAGE units the P/D transfer does not restore."
            )
        if getattr(config, "speculative_config", None) is not None:
            # A decode with draft tokens holds a GDN state slot per draft
            # token; one request's transfer moves its one final slot.
            raise ValueError(
                "Qwen3.8 disaggregated serving does not support MTP: the "
                "transfer moves one GDN state slot a request, not the rollback "
                "slots a speculative decode keeps."
            )
