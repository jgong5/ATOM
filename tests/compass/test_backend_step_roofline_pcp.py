# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step roofline over DeepSeek-V4's prefill split over a prefill
context-parallel (PCP) group: each module on this rank's share of the rows,
its TP collectives with them, the sparse attention at the mean rank's share of
the queries, and the gathers over the group; the compressors' pooling,
`compute_logits` and the LM head on every row; a decode, which ATOM does not
split, as without PCP. Under ATOM_PCP_MOE_MERGE=1 the routed experts, sharded
over the group too, gather the group's routed rows on a split prefill and
reduce-scatter them back, and all-reduce over the group on a decode.

Each is checked against a count by hand at PCP 2, TP 1 and TP 2, on a machine
with no kernel floor, once memory-bound and once compute-bound. DeepSeek-V4-
Flash's meta build at -tp 1 -pcp 2 classifies every module at either merge,
its gathers at ATOM's formats; the walk names each setting the split is not
priced under, and leaves a merged MoE it does not price unclassified; a model
with a PCP form refuses each kind that reads a request's context and whose share
it does not price, by its kind, and splits all but the modules its form runs on
every row; and `validate.bound` refuses a record of another PCP width.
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
    reduce_scatter,
)
from atom.compass.bench import ops
from atom.compass.run import modules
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


def v4(tp: int, pcp: int, merged: bool = False) -> list[Module]:
    """A V4 layer's modules on a rank of TP `tp`, as the walk reads them under
    a PCP group of `pcp`: each on this rank's share of a split prefill but the
    compressor's norm, `compute_logits`' `hc_head` and the LM head, and the
    gathers of the extend K (an fp8 cache's packed NoPE, bf16 rope and int64
    position, 648 bytes a row) and of the residual's four copies before the
    LM head. Window 4, every 3 tokens compressed, the indexer keeping the top
    2; one routed expert's 816 bytes, each row to 2 of 8, or, `merged` over
    the group, half its intermediate and bytes over a MoE group `pcp` times
    the TP group's width."""
    at = {"pcp": pcp}
    moe = (8, 8, 2, 16, 32, tp, 1, 0, 816)
    if merged:
        moe = (8, 8, 2, 16 // pcp, 32, tp * pcp, 1, 0, 816 // pcp)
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
        Module(
            "layers.0.ffn.experts",
            "moe",
            moe,
            "fp4",
            ranks=tp,
            layer=0,
            merged=merged,
            **at,
        ),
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


@BOUND
@pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("split", [True, False], ids=["prefill", "decode"])
def test_a_merged_moe_by_hand(spec, tp, split):
    step, rows = (PREFILL, 9) if split else (DECODE, 2)
    # The experts on the step's real rows, at half the intermediate and half
    # an expert's bytes, each row read in bf16 with its two top-k weights and
    # ids and written in bf16.
    experts = Work(
        {"bf16": 2 * rows * 2 * (16 + 8) * 32},
        activated_experts(8, 2, rows) * 408 + rows * 144,
    )
    if split:
        # Each rank's 5 rows gathered, bf16 hidden states with fp32 weights
        # and int32 ids; the group's 10 reduce-scattered back; this rank's 5
        # all-reduced over TP.
        exchange = allgather(2, 10 * (32 * 2 + 16))
        exchange += reduce_scatter(2, 10 * 32 * 2) + allreduce(tp, 5 * 32 * 2)
    else:
        # Both rows on each rank, all-reduced over the group, then over TP.
        exchange = allreduce(2, 2 * 32 * 2) + allreduce(tp, 2 * 32 * 2)
    by_name = _price(v4(tp, 2, merged=True), step, spec)
    unmerged = _price(v4(tp, 2), step, spec)

    assert by_name.pop("roofline.moe") == pytest.approx(
        _module(experts + exchange, spec)
    )
    del unmerged["roofline.moe"]
    assert by_name == pytest.approx(unmerged)


class FusedMoE(torch.nn.Module):
    """ATOM's routed experts by their name."""


class MegaMxfp4MoEMethod(SimpleNamespace):
    """aiter's MegaMoE method by its name."""


for cls in FusedMoE, MegaMxfp4MoEMethod:
    cls.__module__ = "atom.model_ops.moe"


@pytest.mark.parametrize(
    "method, wire, sp, walked",
    [
        (SimpleNamespace, None, False, ("moe", (4, 4, 2, 8, 32, 4, 1, 0, 1024), 2)),
        (SimpleNamespace, "mxfp8", False, None),
        (MegaMxfp4MoEMethod, None, False, None),
        (SimpleNamespace, None, True, None),
    ],
    ids=["priced", "routed-rows-wire", "mega", "ulysses-sp"],
)
def test_a_merged_moe_walks_its_pcp_width_apart_from_dp(
    monkeypatch, method, wire, sp, walked
):
    monkeypatch.setattr(pcp_utils, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(pcp_utils, "pcp_is_enabled", lambda: not sp)
    # Four bf16 experts, each row to 2, intermediate 16 over a MoE group of
    # 4: TP 2 folded with PCP 2 (`FusedMoEParallelConfig.make`). As MegaMoE
    # it holds its copies of two of them, expert-parallel over the 4.
    moe = FusedMoE()
    moe.quant_method = method(
        act_quant=SimpleNamespace(value="bf16"),
        routed_rows_wire=wire,
        mega_quant=lambda: "a8w4",
        intermediate_size=8,
    )
    moe.w13_weight = torch.empty(4, 16, 32, dtype=torch.bfloat16, device="meta")
    moe.global_num_experts, moe.top_k, moe.hidden_size = 4, 2, 32
    moe._comm_fused_moe, moe.local_num_experts = None, 2
    for held in ("_mega_w1", "_mega_w1_scale", "_mega_w2", "_mega_w2_scale"):
        setattr(moe, held, torch.empty(2, 8, dtype=torch.bfloat16, device="meta"))
    mega = method is MegaMxfp4MoEMethod
    moe.moe_parallel_config = SimpleNamespace(
        use_ep=mega, ep_size=4, tp_size=4, low_latency=False, pcp_merge=True
    )
    block = torch.nn.Module()
    block.tp_size, block.experts = 2, moe

    (found,) = [m for m in walk(block) if m.name.endswith("experts")]

    if walked is None:
        assert (found.kind, found.name) == (UNCLASSIFIED, "FusedMoE at experts")
    else:
        # One data-parallel rank; the all-reduce over TP alone.
        assert (found.kind, found.dims, found.ranks) == walked
        assert found.merged


class DeepseekV4ForCausalLM(torch.nn.Module):
    """A V4 root by its name, holding one bf16 linear the walk prices."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 32, dtype=torch.bfloat16, device="meta")


DeepseekV4ForCausalLM.__module__ = "atom.models.deepseek_v4"


@pytest.mark.parametrize(
    "merge, drafter, tbo, named",
    [
        ("0", None, False, []),
        ("1", None, False, []),
        ("0", "mtp", False, ["a drafter"]),
        ("0", None, True, ["two-batch overlap"]),
        ("1", "mtp", True, ["a drafter", "two-batch overlap"]),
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


def _split_under_pcp2(monkeypatch, tree, found):
    """`found`, the walk's modules of `tree`, as `_pcp` lays them out on a rank
    of a PCP group of 2 with no drafter and no two-batch overlap."""
    monkeypatch.setattr(pcp_utils, "get_pcp_world_size", lambda: 2)
    config = SimpleNamespace(speculative_config=None, enable_tbo=False)
    monkeypatch.setattr(atom.config, "get_current_atom_config", lambda: config)
    return modules._pcp(tree, found)


def test_a_model_with_a_form_refuses_each_context_kind_it_prices_no_share_of(
    monkeypatch,
):
    found = [
        Module("attn", "sparse_attention", (4, 8, 4, 0, 0, 0, 0)),
        Module("kda", "kda", (4, 8, 0)),
        Module("kda2", "kda", (4, 8, 0)),
        Module("m3", "block_sparse_attention", (4, 8)),
    ]

    split = _split_under_pcp2(monkeypatch, DeepseekV4ForCausalLM(), found)

    assert [m.name for m in split if m.kind == UNCLASSIFIED] == [
        f"prefill context parallelism over {kind}, whose share of a split "
        "prefill is not priced"
        for kind in ("kda", "block_sparse_attention")
    ]


def test_a_model_s_form_names_its_rows_and_gathers_the_rest_split(monkeypatch):
    """A form registered for a root: its every-row modules and its gathers, the
    LM head and `compute_logits` on every row, the rest on the rank's share."""
    gather = Module("pcp_gather", "pcp_gather", (64,), ranks=2, pcp=2)
    form = {"torch.nn.modules.container.Sequential": lambda tree, w: ({"0"}, [gather])}
    monkeypatch.setattr(modules, "PCP_FORMS", modules.PCP_FORMS | form)
    found = [
        Module("0", "norm", (16,)),
        Module("1", "gemm", (32, 16)),
        Module("head", "lm_head", (64, 16)),
        Module("final", "norm", (16,), logits=True),
    ]

    split = _split_under_pcp2(monkeypatch, torch.nn.Sequential(), found)

    assert [(m.name, m.pcp) for m in split] == [
        ("0", 1),
        ("1", 2),
        ("head", 1),
        ("final", 1),
        ("pcp_gather", 2),
    ]


@pytest.mark.parametrize("merge", ["0", "1"])
def test_the_v4_flash_tp1_pcp2_build_classifies_every_module(
    tmp_path, monkeypatch, merge
):
    config = json.loads(CONFIG.read_text()) | V4_FLASH
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setenv("ATOM_PCP_MOE_MERGE", merge)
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
    # The routed experts' intermediate, MoE group and data-parallel widths:
    # merged, the 2048 sharded over the group, one data-parallel rank and no
    # TP all-reduce; at merge 0 whole on each rank.
    moes = {
        (m.dims[3], m.dims[5:7], m.ranks, m.merged) for m in modules if m.kind == "moe"
    }
    merged = (1024, (2, 1), 1, True) if merge == "1" else (2048, (1, 1), 1, False)
    assert moes == {merged}


def test_bound_refuses_a_record_of_another_pcp_width(monkeypatch, tmp_path):
    ran = record(tmp_path / "pcp2", LINES[:3])
    engine = {"tensor_parallel_size": 1, "kv_cache_dtype": "bf16"}
    engine["prefill_context_parallel_size"] = 2
    (ran / "steps" / "dp0.engine.json").write_text(json.dumps(engine))

    with pytest.raises(
        ValueError, match="prefill_context_parallel_size 2 there, 1 here"
    ):
        _main(monkeypatch, tmp_path, [ran])
