# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over DeepSeek-V4's prefill split over a prefill
context-parallel (PCP) group, at ATOM_PCP_MOE_MERGE=0: each module on this
rank's share of the rows, its TP collectives with them, the sparse attention
at the mean rank's share of the queries, and the gathers over the group; the
compressors' pooling, `compute_logits` and the LM head on every row; a decode,
which ATOM does not split, as without PCP.

Each is checked against a count by hand at PCP 2, TP 1 and TP 2, on a machine
with no kernel floor, once memory-bound and once compute-bound. DeepSeek-V4-
Flash's meta build at -tp 1 -pcp 2 classifies every module, its gathers at
ATOM's formats; the walk names each setting the split is not priced under;
and `validate.bound` refuses a record of another PCP width.
"""

import collections
import json
from types import SimpleNamespace

import pytest
import torch
from test_backend_step_roofline_v4 import BOUND, CONFIG, _module, _price, view
from test_validate_bound import LINES, _main, record

import atom.config
from atom.compass.backends.step_roofline import UNCLASSIFIED, Module
from atom.compass.backends.work import (
    Work,
    activated_experts,
    allgather,
    allreduce,
    gemm,
)
from atom.compass.bench import ops
from atom.compass.run.modules import walk
from atom.compass.validate import bound
from atom.distributed import pcp_utils

#: Two requests of 9 new tokens, padded to 10 and split round robin over two
#: ranks: 5 rows a rank.
PREFILL = view((5, 5, False), (4, 10, False))
DECODE = view((1, 9, True), (1, 7, True))
#: What one rank holds of DeepSeek-V4-Flash's config.json, by the fields it
#: differs in from V4-Pro's: layers 0 and 1 do not compress.
V4_FLASH = {
    "hidden_size": 4096,
    "index_topk": 512,
    "moe_intermediate_size": 2048,
    "n_routed_experts": 256,
    "num_attention_heads": 64,
    "num_hidden_layers": 43,
    "o_groups": 8,
    "q_lora_rank": 1024,
    "routed_scaling_factor": 1.5,
    "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0],
}


def v4(tp: int, pcp: int) -> list[Module]:
    """A V4 layer's modules on a rank of TP `tp`, as the walk reads them under
    a PCP group of `pcp`: each on this rank's share of a split prefill but the
    compressor's norm, `compute_logits`' `hc_head` and the LM head, and the
    gathers of the extend K (an fp8 cache's packed NoPE, bf16 rope and int64
    position, 648 bytes a row) and of the residual's four copies before the
    LM head. Window 4, every 3 tokens compressed, the indexer keeping the top
    2; one routed expert's 816 bytes, each row to 2 of 8."""
    at = {"pcp": pcp}
    moe = (8, 8, 2, 16, 32, tp, 1, 0, 816)
    found = [
        Module("model.embed", "embedding", (16,), ranks=tp, **at),
        Module("layers.0.attn.wo_b", "gemm", (16, 32), ranks=tp, layer=0, **at),
        Module(
            "layers.0.attn",
            "sparse_attention",
            (2, 8, 4, 3, 2, 3, 4),
            "fp8",
            act="fp8",
            layer=0,
            **at,
        ),
        Module("layers.0.attn.compressor.norm", "norm", (8,), layer=0),
        Module("layers.0.ffn.experts", "moe", moe, "fp4", ranks=tp, layer=0, **at),
        Module("model.hc_head", "hc_head", (4, 16), logits=True),
        Module("model.head", "lm_head", (32, 16), ranks=tp),
    ]
    if pcp > 1:
        found += [
            Module(
                "layers.0.attn.pcp_gather",
                "pcp_gather",
                (648,),
                ranks=pcp,
                layer=0,
                **at,
            ),
            Module("model.pcp_gather", "pcp_gather", (4 * 16 * 2,), ranks=pcp, **at),
        ]
    return found


def attended(rows) -> Work:
    """The sparse attention of `v4` over `rows`, whole: each query's window and
    top 2 compressed entries, each scored entry an index product; each
    request's window and top 2 read once at a byte, its index keys once; Q
    read at a byte and O written in bf16."""
    keys = scored = read = index = 0
    for q, kv, _ in rows:
        for p in range(kv - q + 1, kv + 1):
            keys += min(p, 4) + min(p // 3, 2)
            scored += p // 3
        read, index = read + min(kv, 4) + min(kv // 3, 2), index + kv // 3
    tokens = sum(q for q, _, _ in rows)
    flops = 4 * 2 * 8 * keys + 2 * 3 * 4 * scored
    return Work({"fp8": flops}, read * 8 + index * 4 + tokens * 2 * 8 * (1 + 2))


@BOUND
@pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2"])
def test_a_split_v4_prefill_by_hand(spec, tp):
    rows, mine, padded = 9, 5, 10
    whole = attended([(5, 5, False), (4, 10, False)])
    hit = activated_experts(8, 2, mine)
    experts = Work({"bf16": 2 * mine * 2 * (32 + 16) * 32}, hit * 816 + mine * 144)

    def gathered(row):
        # This rank's rows read once and the group's written once, the
        # all-gather sending the other rank's half.
        return _module(
            Work({}, (mine + padded) * row) + allgather(2, padded * row), spec
        )

    # This rank's 5 rows through the embedding, the projection and the
    # experts, each all-reduce at TP 2 over them; half the attention's
    # products and traffic; the pooling's norm and `hc_head` over all 9
    # rows; the LM head on each request's last row.
    assert _price(v4(tp, 2), PREFILL, spec) == pytest.approx(
        {
            "roofline.embedding": _module(
                Work({}, mine * 16 * 2 * 2) + allreduce(tp, mine * 16 * 2), spec
            ),
            "roofline.gemm": _module(
                gemm(mine, 16, 32) + allreduce(tp, mine * 16 * 2), spec
            ),
            "roofline.sparse_attention": _module(
                Work({"fp8": whole.flops_by_format["fp8"] / 2}, whole.bytes / 2), spec
            ),
            "roofline.norm": _module(Work({}, rows * 8 * 2 * 2), spec),
            "roofline.moe": _module(experts + allreduce(tp, mine * 32 * 2), spec),
            "roofline.hc_head": _module(
                Work(
                    {"bf16": 2 * rows * 4 * 4 * 16},
                    rows * 5 * 16 * 2 + 4 * 4 * 16 * 4,
                ),
                spec,
            ),
            "roofline.lm_head": _module(
                gemm(2, 32, 16) + allgather(tp, 2 * 32 * tp * 2), spec
            ),
            "roofline.pcp_gather": gathered(648) + gathered(128),
        }
    )


@BOUND
@pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2"])
def test_a_decode_is_not_split_and_gathers_nothing(spec, tp):
    by_name = _price(v4(tp, 2), DECODE, spec)

    assert by_name == pytest.approx(_price(v4(tp, 1), DECODE, spec))
    assert "roofline.pcp_gather" not in by_name
    # Both rows through the projection.
    assert by_name["roofline.gemm"] == pytest.approx(
        _module(gemm(2, 16, 32) + allreduce(tp, 2 * 16 * 2), spec)
    )


class DeepseekV4ForCausalLM(torch.nn.Module):
    """A V4 root by its name, holding one bf16 linear the walk prices."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 32, dtype=torch.bfloat16, device="meta")


DeepseekV4ForCausalLM.__module__ = "atom.models.deepseek_v4"
MERGED = "the routed experts merged over its group (ATOM_PCP_MOE_MERGE=1)"


@pytest.mark.parametrize(
    "merge, drafter, tbo, named",
    [
        ("0", None, False, []),
        ("1", None, False, [MERGED]),
        ("0", "mtp", False, ["a drafter"]),
        ("0", None, True, ["two-batch overlap"]),
        ("1", "mtp", True, [MERGED, "a drafter", "two-batch overlap"]),
    ],
    ids=["priced", "merged", "drafter", "tbo", "all"],
)
def test_a_v4_walk_under_pcp_names_each_setting_its_split_is_not_priced_under(
    monkeypatch, merge, drafter, tbo, named
):
    monkeypatch.setattr(pcp_utils, "pcp_is_enabled", lambda: True)
    monkeypatch.setattr(pcp_utils, "get_pcp_world_size", lambda: 2)
    monkeypatch.setenv("ATOM_PCP_MOE_MERGE", merge)
    config = SimpleNamespace(speculative_config=drafter, enable_tbo=tbo)
    monkeypatch.setattr(atom.config, "get_current_atom_config", lambda: config)

    modules = walk(DeepseekV4ForCausalLM())

    assert [m.name for m in modules if m.kind == UNCLASSIFIED] == [
        f"prefill context parallelism with {w}" for w in named
    ]
    assert [(m.name, m.pcp) for m in modules if m.kind == "gemm"] == [
        ("proj", 1 if named else 2)
    ]


def test_the_v4_flash_tp1_pcp2_build_classifies_every_module(tmp_path, monkeypatch):
    config = json.loads(CONFIG.read_text()) | V4_FLASH
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setenv("ATOM_PCP_MOE_MERGE", "0")
    args = [
        "--model",
        str(tmp_path),
        "--kv-cache-dtype",
        "fp8",
        "-tp",
        "1",
        "-pcp",
        "2",
    ]

    modules = ops._child(bound.walked, args, "gfx950")

    assert not [m.name for m in modules if m.kind == UNCLASSIFIED]
    # Every row: the compressors' pooling, 21 CSA layers' two and 20 HCA
    # layers' one, and `compute_logits` with the LM head after it.
    whole = [m.name for m in modules if m.pcp == 1]
    assert sum(n.endswith(".compressor.norm") for n in whole) == 2 * 21 + 20
    assert set(whole) - {n for n in whole if n.endswith(".compressor.norm")} == {
        "model.hc_head",
        "model.norm",
        "model.head",
    }
    assert {m.pcp for m in modules} == {1, 2}
    # Each layer's extend K; each compressing layer's projections in bf16,
    # CSA's 2 x 2 x 512 and its indexer's 2 x 2 x 128, HCA's 2 x 512; the
    # residual's four copies of 4096.
    gathers = collections.Counter(
        (m.dims, m.layer >= 0) for m in modules if m.kind == "pcp_gather"
    )
    assert gathers == {
        ((648,), True): 43,
        ((5120,), True): 21,
        ((2048,), True): 20,
        ((32768,), False): 1,
    }
    pooled = {m.layer for m in modules if m.name.endswith(".compressors.pcp_gather")}
    assert pooled == set(range(2, 43))


def test_bound_refuses_a_record_of_another_pcp_width(monkeypatch, tmp_path):
    ran = record(tmp_path / "pcp2", LINES[:3])
    engine = {"tensor_parallel_size": 1, "kv_cache_dtype": "bf16"}
    engine["prefill_context_parallel_size"] = 2
    (ran / "steps" / "dp0.engine.json").write_text(json.dumps(engine))

    with pytest.raises(
        ValueError, match="prefill_context_parallel_size 2 there, 1 here"
    ):
        _main(monkeypatch, tmp_path, [ran])
