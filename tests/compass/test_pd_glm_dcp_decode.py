# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated GLM-5.3-Flash prefill-decode pair, a TP4 MTP3 prefill into a
TP4 DCP4 MTP3 decode, prices the bytes ATOM's Mooncake pair moves.

Each side is ATOM's own runner for GLM-5.3-Flash's checkpoint config cut to two
layers and its MTP layer (`glm5_3_flash_config.json`), built driverless at TP4
in a process of its own as `compass trace ops` builds one, on the simulated
connector at its role. It publishes what its connector prices; then its fake
KV cache is allocated on Mooncake's config, where ATOM's own
`get_kv_transfer_tensors` states the regions a transfer moves: the MLA and
pooled index pages, and the state slot's KDA state and kpool tail
(`state_slot_regions`). A decode under DCP admits the Mooncake consumer and
holds a quarter of each page's tokens and pools, so a block of its table is
the prefill's block; the prefill stages its index pages for it a pool per
rank in turn, sixteen pools a page (`index_staging_page_rows`).
"""

import json
import pathlib
import shutil

import pytest
from test_pd_planned_block import BUILD, _connector, build_each, served  # noqa: F401

CONFIG = pathlib.Path(__file__).with_name("glm5_3_flash_config.json")
MTP3 = ["--method", "mtp", "--num-speculative-tokens", "3"]


def _cell(role: str, *more: str) -> list[str]:
    """GLM-5.3-Flash at TP4 MTP3 with an fp8 cache, the simulated connector
    in Mooncake's place at `role`."""
    kv = json.dumps({"kv_connector": "compass", "kv_role": role})
    return ["--kv_cache_dtype", "fp8", *MTP3, *more, "--kv-transfer-config", kv]


CELLS = {
    "prefill": _cell("kv_producer"),
    "decode": _cell("kv_consumer", "--decode-context-parallel-size", "4"),
}
CONFIGURED = 'config = forward._config(root + "/model", 8, atom_args)\n'
RECORDER = "recorder = forward._Recorder("
#: The build at TP4, its runner's planned transfer published, then the regions
#: ATOM states for Mooncake at the side's role. The drafter's runner imports
#: inductor, whose decomposition table walks every `torch.ops.aiter` op, so it
#: is imported before the capture's patches replace them, as `forward.Tracer`
#: imports it.
PLAN = (
    BUILD.replace(CONFIGURED, CONFIGURED.replace(", 8,", ", 4,"))
    .replace("driverless.group(1,", "driverless.group(4,")
    .replace(RECORDER, "import torch._inductor.decomposition\n" + RECORDER)
    + """
runner.compass_block_file = pathlib.Path(out)
publish_planned_transfer(runner)
with forward._patches(recorder), fake, torch.inference_mode():
    runner.attn_metadata_builder.warmup_per_req_cache = lambda: None
    config.kv_transfer_config = {**config.kv_transfer_config, "kv_connector": "mooncake"}
    runner.allocate_kv_cache(runner.pool_plan.paged_entries)
    regions = runner.attn_metadata_builder.get_kv_transfer_tensors()
print(json.dumps({
    "dcp": config.decode_context_parallel_size,
    "page_units": sum(r.unit_bytes for r in regions.block_regions),
    "slot_units": sum(r.unit_bytes for r in regions.slot_regions),
    "replicated": sum(regions.slot_region_tp_replicated),
    "tail_layers": int(runner.kpool_tail_cache.shape[0]),
    "cursor": int(bool(runner.attn_metadata_builder.replayssm)),
    "staged": regions.index_staging_region is not None,
    "page_rows": regions.index_staging_page_rows,
}))
"""
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """By side, what ATOM's regions state and the file its runner
    published."""
    assert BUILD.count(CONFIGURED) == BUILD.count("driverless.group(1,") == 1
    assert BUILD.count(RECORDER) == 1
    root = tmp_path_factory.mktemp("glm-pd")
    return {
        side: build_each(root / side, {"glm": CONFIG}, PLAN, cell)["glm"]
        for side, cell in CELLS.items()
    }


def test_both_sides_plan_the_bytes_atom_s_mooncake_regions_move(built):
    """Each side's published block is its PAGE units and its slot the units
    of its state regions, the kpool tail of its two index layers among them
    (the target's and the MTP layer's), replicated over TP as ReplaySSM's
    cursor is; the two sides plan alike, the decode at DCP4. Only the prefill
    stages index pages, at sixteen pools a page."""
    prefill, decode = built["prefill"], built["decode"]
    assert (prefill["dcp"], decode["dcp"]) == (1, 4)
    for side in (prefill, decode):
        published = json.loads(side["published"].read_text())
        assert published["block_bytes"] == side["page_units"]
        assert published["slot_bytes"] == side["slot_units"]
        assert published["slot_after_blocks"]
        assert side["tail_layers"] == side["replicated"] - side["cursor"] == 2
    assert prefill["page_units"] == decode["page_units"]
    assert prefill["slot_units"] == decode["slot_units"]
    assert (prefill["staged"], prefill["page_rows"]) == (True, 16)
    assert not decode["staged"]


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_a_glm_write_into_a_dcp_decode_prices_its_block_and_state_slot(
    served, tmp_path, built, role  # noqa: F811
):
    """Both ends price a write at the prefill's block a decode block and the
    whole state slot after it, the kpool tail included."""
    served()
    shutil.copy(built["prefill"]["published"], tmp_path / "now-engine-P.kv_block")
    shutil.copy(built["decode"]["published"], tmp_path / "now-engine-D.kv_block")
    (transfer,) = _connector(role)._transfer
    assert (transfer.bytes_per_block, transfer.slot_bytes) == (
        built["prefill"]["page_units"],
        built["prefill"]["slot_units"],
    )
    assert transfer.slot_after_blocks
