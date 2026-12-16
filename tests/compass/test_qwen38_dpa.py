# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next under DP attention.

CoreManager makes each TP rank an engine of its own at TP 1
(`layout_engines`), so QSA, GDN, PLE and the hyper-connections read a rank's
whole request and page metadata, as at TP 1; only the MoE spans the group,
expert-parallel. `Qwen4ExpBackend.validate_config` admits DP attention with
expert parallelism, MTP included, and keeps refusing it without, and PCP, DCP
and TBO.

The backend is imported as `test_qwen4_exp_ple_dp_padding` imports it, so the
test needs no GPU.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("triton")
pytest.importorskip("aiter.ops.enum", exc_type=ImportError)

from test_qwen4_exp_ple_dp_padding import _import_engine_modules

Backend = _import_engine_modules()[0].Qwen4ExpBackend

DEP = {"enable_dp_attention": True, "enable_expert_parallel": True}


def engine_config(**changes):
    """An engine config as `validate_config` reads it: TP 1, no transfer."""
    hf = SimpleNamespace(ple_layer_ids=[2], indexer_compress_ratio=4)
    fields = {
        "speculative_config": None,
        "enable_dp_attention": False,
        "enable_expert_parallel": False,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "kv_transfer_config": {},
        "pipeline_parallel_size": 1,
        "enable_rapidserve": False,
        "hf_config": hf,
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "bf16",
        "kv_cache_block_size": 64,
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "spec", [None, SimpleNamespace(method="mtp")], ids=["alone", "mtp"]
)
def test_dp_attention_with_expert_parallel_is_admitted(spec):
    """An engine CoreManager made of a DEP rank: TP 1, its own requests."""
    Backend.validate_config(engine_config(**DEP, speculative_config=spec))


def test_dp_attention_without_expert_parallel_is_refused_by_name():
    with pytest.raises(ValueError, match="--enable-expert-parallel"):
        Backend.validate_config(engine_config(enable_dp_attention=True))


@pytest.mark.parametrize(
    "changes, refusal",
    [
        ({"prefill_context_parallel_size": 2}, "PCP and DCP"),
        ({"decode_context_parallel_size": 2}, "PCP and DCP"),
        ({"enable_tbo": True}, "TBO"),
        ({"enable_tbo_decode": True}, "TBO"),
    ],
)
def test_context_parallelism_and_tbo_stay_refused_under_dp_attention(changes, refusal):
    with pytest.raises(ValueError, match=refusal):
        Backend.validate_config(engine_config(**DEP, **changes))
