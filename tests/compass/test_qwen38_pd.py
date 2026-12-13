# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next under prefill-decode disaggregation.

A request's caches are its QSA pages (K/V, raw and compressed index keys,
their scales, rope positions) and its state slot (GDN's conv and SSM state of
every linear-attention layer, the PLE convolution and n-gram windows). On a
Mooncake producer or consumer the builder publishes the pages and one region
per GDN cache and layer and per PLE window, each addressed by the request's
slot (`state_slot_regions`); the engine keeps fork-slot checkpoints, as with
no transfer, since nothing restores a PAGE image there. A DP-attention side
is admitted as a TP 1 one is.

The builder is driven unbound against a runner stub holding the caches, as
`test_qwen4_exp_ple_dp_padding` drives it, so the test needs no GPU.
"""

import math
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("aiter.ops.enum", exc_type=ImportError)

from test_qwen4_exp_ple_dp_padding import _import_engine_modules
from test_qwen38_dpa import DEP, Backend, engine_config

from atom.model_ops.attentions.gdn_attn import GDNStateMixin
from atom.model_ops.qwen4_exp.qsa_kv_transfer import check_kv_transfer

qwen4_exp_attn = _import_engine_modules()[0]
Builder = qwen4_exp_attn.Qwen4ExpMetadataBuilder

MOONCAKE_P = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
MOONCAKE_D = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}
COMPASS_P = {"kv_connector": "compass", "kv_role": "kv_producer"}
LMCACHE_MP = {"kv_connector": "lmcache_mp", "kv_role": "offload"}


@pytest.mark.parametrize("dep", [{}, DEP], ids=["tp1", "dep"])
@pytest.mark.parametrize("transfer", [MOONCAKE_P, MOONCAKE_D])
def test_a_mooncake_side_is_admitted_at_tp1_and_under_dp_attention(dep, transfer):
    Backend.validate_config(engine_config(kv_transfer_config=transfer, **dep))


# --- Which transfer --------------------------------------------------------


@pytest.mark.parametrize("transfer", [MOONCAKE_P, MOONCAKE_D, COMPASS_P])
def test_a_pd_connector_that_moves_the_state_slots_runs(transfer):
    check_kv_transfer(engine_config(kv_transfer_config=transfer))


@pytest.mark.parametrize(
    "changes, refusal",
    [
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "moriio",
                    "kv_role": "kv_producer",
                }
            },
            "kv_connector='moriio' would transfer the QSA pages without",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "multi",
                    "connectors": [MOONCAKE_P, LMCACHE_MP],
                }
            },
            "runs kv_connector='mooncake' alone",
        ),
        (
            {
                "kv_transfer_config": MOONCAKE_D,
                "speculative_config": SimpleNamespace(method="mtp"),
            },
            "does not support MTP",
        ),
    ],
    ids=["moriio", "beside-offload", "mtp"],
)
def test_a_pd_transfer_that_would_drop_state_is_refused_by_name(changes, refusal):
    with pytest.raises(ValueError, match=refusal):
        check_kv_transfer(engine_config(**changes))


@pytest.mark.parametrize(
    "transfer, paged",
    [({}, False), (MOONCAKE_P, False), (COMPASS_P, False), (LMCACHE_MP, True)],
    ids=["none", "mooncake", "compass", "lmcache_mp"],
)
def test_only_an_offload_tier_keeps_page_checkpoints(transfer, paged):
    """A P/D connector moves the slots themselves; PAGE images are what an
    offload tier stores and restores."""
    builder = object.__new__(Builder)
    assert builder._wants_paged_checkpoints(
        engine_config(kv_transfer_config=transfer)
    ) is (paged)


# --- The state slot's regions ----------------------------------------------

LAYERS, SLOTS = 3, 5
#: One slot's GDN conv window and SSM state, and its PLE windows.
CONV, SSM = (12, 3), (2, 4, 4)
PLE_CONV, NGRAM = (16, 6), (2,)


def _runner(kv_transfer_config=None):
    def filled(shape, dtype):
        n = math.prod(shape)
        return torch.arange(n).to(dtype).view(shape)

    return SimpleNamespace(
        mamba_k_cache=filled((LAYERS, SLOTS, *CONV), torch.bfloat16),
        mamba_v_cache=filled((LAYERS, SLOTS, *SSM), torch.float32),
        ple_conv_state=filled((SLOTS, *PLE_CONV), torch.bfloat16),
        ple_ngram_state=filled((SLOTS, *NGRAM), torch.int64),
        config=engine_config(kv_transfer_config=kv_transfer_config or {}),
        state_runtime=SimpleNamespace(checkpoint_spec=None),
    )


def _builder(runner):
    builder = object.__new__(Builder)
    builder.model_runner = runner
    builder.replayssm = False
    planes = qwen4_exp_attn._PlePlane
    builder.__dict__["_ple_planes"] = [
        planes("ple_conv_state", "conv", PLE_CONV, torch.bfloat16, 0),
        planes("ple_ngram_state", "ngram", NGRAM, torch.int64, 2),
    ]
    page = torch.zeros(7, 3, 8, dtype=torch.bfloat16)
    builder.qsa_arena = SimpleNamespace(region_tensors=lambda: [("k.layer_3", page)])
    return builder


def _slot_caches(runner):
    return [
        runner.mamba_k_cache,
        runner.mamba_v_cache,
        runner.ple_conv_state,
        runner.ple_ngram_state,
    ]


def test_a_slot_region_resolves_every_slot_to_that_slot_s_own_bytes():
    """GDN's regions as the shared builder publishes them, then each PLE
    window: a slot's PLE bytes sit at `slot` of a tensor with no layer axis."""
    runner = _runner()
    regions, num_slots = _builder(runner).state_slot_regions()

    assert num_slots == SLOTS
    gdn = GDNStateMixin.state_slot_regions(_builder(runner))[0]
    assert regions[: len(gdn)] == gdn
    assert len(regions) == 2 * LAYERS + 2
    owners = [
        cache[layer] for cache in _slot_caches(runner)[:2] for layer in range(LAYERS)
    ] + _slot_caches(runner)[2:]
    for region, owner in zip(regions, owners, strict=True):
        assert region.total_bytes == SLOTS * region.unit_bytes
        for slot in range(SLOTS):
            assert region.unit_addr(slot) == owner[slot].data_ptr()
            assert region.unit_bytes == owner[slot].numel() * owner.element_size()


def test_the_slot_regions_describe_every_byte_a_relocation_moves():
    """`relocate_state_slots` moves GDN's caches and the PLE windows; a
    transfer that left one out would decode from a stale window."""
    runner = _runner()
    regions, _ = _builder(runner).state_slot_regions()
    moved = sum(c.numel() * c.element_size() for c in _slot_caches(runner))
    assert sum(r.total_bytes for r in regions) == moved


def test_a_ple_window_with_another_slot_count_is_refused():
    runner = _runner()
    runner.ple_ngram_state = torch.zeros(SLOTS + 1, *NGRAM, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="not 5 contiguous slots"):
        _builder(runner).state_slot_regions()


@pytest.mark.parametrize(
    "transfer, slots",
    [(MOONCAKE_P, True), (MOONCAKE_D, True), (LMCACHE_MP, False), ({}, False)],
    ids=["mooncake-p", "mooncake-d", "lmcache_mp", "none"],
)
def test_a_pd_connector_is_handed_the_state_slots_beside_the_pages(transfer, slots):
    runner = _runner(transfer)
    tensors = _builder(runner).get_kv_transfer_tensors()

    assert [r.semantic_role for r in tensors.block_regions] == ["k.layer_3"]
    assert tensors.block_regions[0].unit_bytes == 3 * 8 * 2
    if not slots:
        assert (tensors.slot_regions, tensors.num_slots) == ([], 0)
        return
    expected, _ = _builder(runner).state_slot_regions()
    assert (tensors.slot_regions, tensors.num_slots) == (expected, SLOTS)
    # No split is declared: a decode at another TP is refused per transfer.
    assert tensors.slot_region_tp_segments is None
