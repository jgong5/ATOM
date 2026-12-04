# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4-Pro's KV transfer regions as ATOM builds them, driverless, on
#2341's cell: DPA-TP8, an fp8 cache, the `compass` connector, prefill side.

    python3 spike/regions.py WORKDIR

Run from the tree's root with the tree on PYTHONPATH, in the CPU gate
container. Prints one JSON line: how many regions Mooncake's
`_execute_block_slot_transfer` zips over in its block phase (PAGE regions,
one unit a block; SWA ring regions, one unit a request) and its slot phase
(slot regions, the staging row), their unit bytes, and the plan the runner
publishes for the simulated connector to price.
"""

import json
import pathlib
import shutil
import sys

import torch

TREE = pathlib.Path(__file__).resolve().parents[1]
CELL = [
    "--kv_cache_dtype",
    "fp8",
    "--enable-dp-attention",
    "--block-size",
    "16",
    "--kv-transfer-config",
    json.dumps({"kv_connector": "compass", "kv_role": "kv_producer"}),
]


def main(work: pathlib.Path) -> None:
    (work / "model").mkdir(parents=True, exist_ok=True)
    config_json = TREE / "tests/compass/deepseek_v4_pro_config.json"
    shutil.copy(config_json, work / "model/config.json")
    from atom.compass.capture import driverless

    declared = driverless.install(str(work), "gfx950")
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from atom.compass.capture import forward
    from atom.compass.runner.overrides import _staging_row_bytes, _transferred_slot
    from atom.config import set_current_atom_config

    config = forward._config(str(work / "model"), 8, CELL)
    declared["group"] = driverless.group(1, config.parallel_config.data_parallel_size)
    set_current_atom_config(config)
    fake = driverless.driverless_mode(ShapeEnv())
    recorder = forward._Recorder(config.compilation_config.static_forward_context, fake)
    driverless.on_wait = recorder.wait
    with forward._patches(recorder):
        runner = forward._build_runner(config, fake)
        with fake, torch.inference_mode():
            runner.get_num_blocks()
    with forward._patches(recorder), fake, torch.inference_mode():
        runner.attn_metadata_builder.warmup_per_req_cache = lambda: None
        runner.allocate_kv_cache(runner.pool_plan.paged_entries)
        tt = runner.attn_metadata_builder.get_kv_transfer_tensors()
    plan = runner.pool_plan
    slot, after_blocks = _transferred_slot(runner)
    units = lambda rs: [r.unit_bytes for r in rs]
    print(
        json.dumps(
            {
                "block_size": config.kv_cache_block_size,
                "page_regions": len(tt.block_regions),
                "page_unit_bytes": sum(units(tt.block_regions)),
                "swa_ring_regions": len(tt.swa_block_regions),
                "swa_ring_unit_bytes": sum(units(tt.swa_block_regions)),
                "slot_regions": len(tt.slot_regions),
                "slot_region_unit_bytes": sum(units(tt.slot_regions)),
                "staging_unit_bytes": getattr(tt.staging_region, "unit_bytes", 0),
                "plan": {
                    "block_bytes": plan.entry_bytes[plan.paged_class],
                    "slot_bytes": slot,
                    "slot_after_blocks": after_blocks,
                    "staging_bytes": _staging_row_bytes(runner),
                },
            }
        )
    )


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
