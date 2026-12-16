# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A simulated prefill-decode transfer of Qwen3.8-Flash-Next moves the
request's QSA pages, then its GDN and PLE state slot in a second write.

On a Mooncake deployment Qwen3.8's attention builder publishes its QSA pages
(K/V and their scales, raw and compressed index keys) and one region per GDN
state cache and layer and per PLE window (`slot_regions`), and Mooncake writes
the pages, then one unit of each slot region. Qwen3.8-Flash-Next
(`qwen3_8_flash_next_config.json`), cut to its first four layers (three GDN,
one QSA; the PLE on the second), is built driverless at TP 1 in a process of
its own as `compass trace ops` builds one, its PLE table's post-load hooks
skipped as a simulated run skips them on meta (`ple_tables_loaded_on_meta`):
a fake table holds no checkpoint scale to check. The runner publishes what
its connector prices, then its fake KV cache is allocated on Mooncake's
config, where ATOM's own `get_kv_transfer_tensors` states the regions.
"""

import json
import pathlib
import shutil

import pytest
from test_pd_planned_block import BUILD, _connector, build_each, served  # noqa: F401

CONFIG = pathlib.Path(__file__).with_name("qwen3_8_flash_next_config.json")
LAYERS = 4
#: Qwen3.8-Flash-Next at TP 1 with an fp8 KV cache, bf16 index keys and
#: 64-token blocks, as its recipe serves it, the simulated connector in
#: Mooncake's place.
CELL = [
    "--kv_cache_dtype",
    "fp8",
    "--index-cache-dtype",
    "bf16",
    "--block-size",
    "64",
    "--kv-transfer-config",
    json.dumps({"kv_connector": "compass", "kv_role": "kv_producer"}),
]
#: A 4096-token prompt in 64-token blocks.
BLOCKS = 64

CONFIGURED = 'config = forward._config(root + "/model", 8, atom_args)\n'
INSTALLED = 'declared = driverless.install(root, "gfx950")\n'
#: The PLE table's hooks, skipped once the arch its imports read is declared.
PLE_UNCHECKED = """
from atom.model_ops.qwen4_exp import ple_layer
for table in (ple_layer._Qwen4ExpFP8Embedding, ple_layer._Qwen4ExpHostEmbedding):
    table.process_weights_after_loading = lambda self: None
"""
#: The build at TP 1.
TP1 = BUILD.replace(CONFIGURED, CONFIGURED.replace(", 8,", ", 1,")).replace(
    INSTALLED, INSTALLED + PLE_UNCHECKED
)
PLAN = TP1 + """
runner.compass_block_file = pathlib.Path(out)
publish_planned_transfer(runner)
with forward._patches(recorder), fake, torch.inference_mode():
    runner.attn_metadata_builder.warmup_per_req_cache = lambda: None
    config.kv_transfer_config = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    runner.allocate_kv_cache(runner.pool_plan.paged_entries)
    regions = runner.attn_metadata_builder.get_kv_transfer_tensors()
print(json.dumps({
    "page_units": sum(r.unit_bytes for r in regions.block_regions),
    "slot_units": sum(r.unit_bytes for r in regions.slot_regions),
    "slot_regions": len(regions.slot_regions),
    "staging_unit": getattr(regions.staging_region, "unit_bytes", 0),
}))
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """What ATOM's regions state and the file its runner published."""
    assert BUILD.count(CONFIGURED) == BUILD.count(INSTALLED) == 1
    hf = json.loads(CONFIG.read_text())
    text = hf["text_config"]
    text["num_hidden_layers"] = LAYERS
    text["layer_types"] = text["layer_types"][:LAYERS]
    config = tmp_path_factory.mktemp("config") / "config.json"
    config.write_text(json.dumps(hf))
    models = {"qwen3.8-flash-next": config}
    return build_each(tmp_path_factory.mktemp("qwen38"), models, PLAN, CELL)[
        "qwen3.8-flash-next"
    ]


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_a_qwen38_transfer_moves_its_gdn_and_ple_slot_after_its_pages(
    served, tmp_path, built, role  # noqa: F811
):
    run = served()
    for engine in ("engine-P", "engine-D"):
        shutil.copy(built["published"], tmp_path / f"now-{engine}.kv_block")
    half = _connector(role)
    (transfer,) = half._transfer
    block, slot = built["page_units"], built["slot_units"]
    # Three GDN layers' conv and SSM caches, then the PLE convolution and
    # n-gram windows.
    assert (built["slot_regions"], built["staging_unit"]) == (3 * 2 + 2, 0)
    assert (transfer.bytes_per_block, transfer.slot_bytes, transfer.staging_bytes) == (
        block,
        slot,
        0,
    )
    assert transfer.slot_after_blocks
    link = run["machine"]["interconnect"]["intra_node"]
    assert half._written(next(iter(half._socks)), 0.0, BLOCKS) == pytest.approx(
        2 * link["link_latency_s"]
        + (BLOCKS * block + slot)
        / (link["link_bandwidth_bytes_per_s"] * link["derate"])
    )
