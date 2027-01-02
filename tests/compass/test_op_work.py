# SPDX-License-Identifier: MIT
"""A captured leaf's work, by op kind.

The GEMM and attention leaves match hand counts at a decode and a prefill
shape, their arguments as the Qwen3.8-27B capture records them; each other
extractor matches a hand count on one shape; a dtype view launches nothing,
though a cast of the same tensor copies; a kind with no extractor, or a
dtype with no operand format, is refused by name; and every leaf of the
27B's captures at TP1 and TP2, and of a DeepSeek-V3.2's of two layers, has
work that `price` prices.
"""

import json
import math
import pathlib

import pytest
from test_capture_ir import WIDTH_2, _ops, capture
from test_work import SPEC

from compass.cost.resolver import CostRefused
from compass.cost.shape import BatchView, RequestShape
from compass.cost.work import Collective, Work, attention, price
from compass.engines.atom.bench.ops import leaves
from compass.pricing.op.op_work import work

BF16, I32, F32, F16 = "torch.bfloat16", "torch.int32", "torch.float32", "torch.float16"
I64, BOOL = "torch.int64", "torch.bool"


def t(shape, dtype=BF16, stride=None, role="activation"):
    if stride is None:
        stride = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            stride[i] = stride[i + 1] * shape[i + 1]
    return {"shape": list(shape), "dtype": dtype, "stride": stride, "role": role}


def leaf(name, outs=(), /, **args):
    return {
        "op": name,
        "kind": "opaque_leaf",
        "args": args,
        "out": [list(s) for s in outs],
    }


def rows(*pairs, decode=True):
    return BatchView(tuple(RequestShape(q, kv, decode) for q, kv in pairs))


DECODE = rows((1, 5), (1, 9))
PREFILL = rows((3, 3), (2, 6), decode=False)
ONE = rows((1, 1))


@pytest.mark.parametrize("m, bias", [(256, 0), (8192, 16480)])
def test_a_gemm_is_2mnk_over_its_operands_bias_and_output(m, bias):
    a = t([m, 5120])
    b = t([16480, 5120], role="weight")
    c = bias and t([bias], role="weight")
    op = leaf("aiter.gemm_a16w16.default", [[m, 16480]], A=a, B=b, bias=c, otype=BF16)

    assert work(op, ONE, 1, "bf16") == Work(
        {"bf16": 2 * m * 16480 * 5120},
        (m * 5120 + 16480 * 5120 + m * 16480 + bias) * 2,
    )


@pytest.mark.parametrize(
    "view, tokens, pairs, keys, kv, width",
    [
        # Rows (1 of 5) and (1 of 9): 5 + 9 query-key pairs, 14 keys read.
        (DECODE, 2, 14, 14, "bf16", 2),
        # Rows (3 of 3) and (2 of 6): (1 + 2 + 3) + (5 + 6) pairs, 9 keys read.
        (PREFILL, 5, 17, 9, "bf16", 2),
        # An fp8 cache: the cached keys and values at its width, not `k`'s.
        (DECODE, 2, 14, 14, "fp8", 1),
    ],
)
def test_attention_counts_the_view_s_rows_over_the_leaf_s_head_widths(
    view, tokens, pairs, keys, kv, width
):
    q, k, v = t([tokens, 6144]), t([tokens, 1024]), t([tokens, 1024], stride=[14336, 1])
    ref = {"context": "language_model.model.layers.3.self_attn"}
    op = leaf(
        "aiter.unified_attention_with_output_base.default",
        [[tokens, 6144]],
        q=q,
        q_scale=None,
        k=k,
        v=v,
        positions=None,
        layer_name=ref,
        use_mla=False,
        qkv=None,
    )

    # 24 heads x 256 and 4 KV heads x 256; Q read and O written, K and V read.
    assert work(op, view, 1, kv) == Work(
        {"bf16": 4 * 6144 * pairs}, tokens * 2 * 6144 * 2 + keys * 2 * 1024 * width
    )


#: Two rows, each verifying two drafts and their bonus token.
VERIFY_2 = rows((3, 90), (3, 9))
ATTENTION = "aiter.unified_attention_with_output_base.default"


def _at(op, per_row):
    """The attention leaf `op`'s work over `VERIFY_2` at `per_row` queries a row."""
    q, k = (math.prod(op["args"][s]["shape"][1:]) for s in "qk")
    return attention([per_row] * 2, [90, 9], q, 1, k)


@pytest.mark.parametrize("tokens, per_row", [(6, 3), (2, 1)], ids=["first", "later"])
def test_a_drafter_s_later_pass_attends_one_query_token_a_row(tokens, per_row):
    # A drafter's first pass runs every verified token; each later pass, whose
    # Q holds fewer tokens than the rows query, one token a row.
    op = leaf(
        ATTENTION,
        [[tokens, 6144]],
        q=t([tokens, 6144]),
        k=t([tokens, 1024]),
        v=t([tokens, 1024]),
        layer_name={"context": "mtp.layers.0.self_attn"},
    )

    assert work(op, VERIFY_2, 1, "bf16") == _at(op, per_row)


def test_a_captured_drafter_attends_each_pass_after_its_first_at_one_token(
    tmp_path_factory,
):
    # MTP2 at width 2, traced through ATOM's EagleProposer.propose.
    from test_op_graph_drafter import capture as drafted  # it imports this module

    _, graphs = drafted(2, tmp_path_factory)
    [drafter] = [graph for key, graph in graphs.items() if key.endswith(" draft")]
    first, later = [op for op in _ops(drafter["region"]) if op["op"] == ATTENTION]

    assert work(first, VERIFY_2, 1, "bf16") == _at(first, 3)
    assert work(later, VERIFY_2, 1, "bf16") == _at(later, 1)


def test_linear_attention_counts_the_recurrence_and_each_row_s_state():
    op = leaf(
        "aiter.linear_attention_with_output_base.default",
        [[2, 48, 128]],
        mixed_qkv=t([2, 10240], stride=[16480, 1]),
        b=t([2, 48], stride=[16480, 1]),
        a=t([2, 48], stride=[16480, 1]),
        core_attn_out=t([2, 48, 128]),
        layer_name={"context": "language_model.model.layers.0.linear_attn"},
    )

    # 48 value heads of 128, 16 key heads of 128; both rows hold history, so
    # each state of 48 x 128 x 128 is read and written.
    per_token = 2 * 16 * 128 + 2 * 48 * 128 + 2 * 48
    state = 48 * 128 * 128
    assert work(op, DECODE, 1, "bf16") == Work(
        {"bf16": 4 * 2 * state}, (2 * per_token + 4 * state) * 2
    )


@pytest.mark.parametrize(
    "name, table, index",
    [
        ("aiter.masked_embedding.default", "weight", "x"),
        ("aiter.replicated_embedding.default", "weight", "x"),
        ("aten.embedding.default", "weight", "indices"),
        ("aten.index.Tensor", "self", "indices"),
        ("aten.index_select.default", "self", "index"),
        ("aten.index_select.out", "self", "index"),
    ],
)
def test_a_lookup_counts_the_indices_and_the_rows_it_writes(name, table, index):
    args = {table: t([124160, 5120], role="weight"), index: t([64], I32)}
    # The rows once, where the leaf takes the tensor they go to as well.
    args |= {"out": t([64, 5120])} if name.endswith(".out") else {}
    args |= {"dim": 0} if "index_select" in name else {}
    op = leaf(name, [[64, 5120]], **args)

    assert work(op, ONE, 1, "bf16") == Work({}, 64 * 4 + 64 * 5120 * 2)


LAST_ROW = {"self": t([512, 5120]), "indices": [t([1], I32)], "values": t([5120])}
GRID = {"self": t([8, 16]), "values": t([1])}
NEXT_TOKEN = {"self": t([16], I32), "dim": 0, "index": t([4], I32)}


@pytest.mark.parametrize(
    "name, args, moved",
    [
        # A token's row of a prefill's output: the index, the row read and written.
        ("index_put_.default", LAST_ROW, 4 + 2 * 10240),
        ("index_put_.default", LAST_ROW | {"accumulate": True}, 4 + 3 * 10240),
        # Three columns of 8 rows, and a 4 x 3 block, all from one element.
        ("index_put_.default", GRID | {"indices": [None, t([3], I64)]}, 24 + 2 + 48),
        (
            "index_put_.default",
            GRID | {"indices": [t([4, 1], I64), t([3], I64)]},
            (4 + 3) * 8 + 2 + 4 * 3 * 2,
        ),
        # A mask states no count, so the whole of `self` is charged.
        ("index_put_.default", GRID | {"indices": [t([8], BOOL)]}, 8 + 2 + 256),
        ("scatter_.src", NEXT_TOKEN | {"src": t([4], I32)}, 3 * 16),
        # A source past its index is not read, and `self` is written once over.
        ("scatter_.src", NEXT_TOKEN | {"src": t([8], I32)}, 3 * 16),
        (
            "scatter_.src",
            NEXT_TOKEN | {"index": t([32], I64), "src": t([32], I32)},
            32 * 8 + 32 * 4 + 16 * 4,
        ),
        ("scatter_.value", NEXT_TOKEN | {"value": 0}, 2 * 16),
        (
            "scatter_.reduce",
            NEXT_TOKEN | {"src": t([4], I32), "reduce": "add"},
            4 * 16,
        ),
        ("scatter_.value_reduce", NEXT_TOKEN | {"value": 2, "reduce": "add"}, 3 * 16),
        (
            "gather.default",
            {"self": t([4, 4], I32), "dim": 1, "index": t([4, 1], I64)},
            4 * 8 + 4 * 4,
        ),
    ],
)
def test_a_pick_counts_its_index_and_the_elements_it_moves(name, args, moved):
    out = args["index" if name.startswith("gather") else "self"]["shape"]
    assert work(leaf(f"aten.{name}", [out], **args), ONE, 1, "bf16") == Work({}, moved)


def test_a_broadcast_dimension_is_read_once():
    op = leaf(
        "aiter.mixed_sample_outer_exponential.default",
        out=t([4], I32),
        input=t([4, 248320]),
        exponentials=t([4, 248320], F32, stride=[0, 1]),
        temperature=t([4], F32),
    )

    assert work(op, ONE, 1, "bf16").bytes == 4 * 4 + 4 * 248320 * 2 + 248320 * 4 + 4 * 4


def test_the_lm_head_pick_reads_its_logits_and_writes_a_packed_fp32_pair_a_row():
    op = leaf(
        "aiter.lm_head_argmax_pack.default",
        [[3, 2]],
        logits=t([3, 16160]),
        vocab_start_idx=16160,
    )

    # The shard's bf16 logits read once; each row's value and index in fp32.
    assert work(op, ONE, 8, "bf16") == Work({}, 3 * 16160 * 2 + 3 * 2 * 4)


@pytest.mark.parametrize(
    "kind, tokens, bias, moved",
    [
        # 4,096 B of logits, 512 of bias, the row count's 4, 256 each of weights and ids
        ("biased_grouped_topk", 8, {"correction_bias": t([256])}, 5_124),
        ("biased_grouped_topk", 1024, {"correction_bias": t([256])}, 590_340),
        ("grouped_topk", 8, {}, 4_612),
    ],
    ids=["decode", "prefill", "no-bias"],
)
def test_a_grouped_top_k_writes_each_row_s_picks_but_not_its_shared_expert(
    kind, tokens, bias, moved
):
    # DeepSeek-V3's: 8 of 256 experts a row, its shared expert in a ninth column.
    op = leaf(
        f"aiter.rocm_aiter_{kind}_impl.default",
        [[tokens, 9], [tokens, 9]],
        gating_output=t([tokens, 256]),
        **bias,
        topk=8,
        num_fused_shared_experts=1,
        num_valid_rows=t([1], I32, role="metadata"),
    )

    assert work(op, ONE, 2, "bf16") == Work({}, moved)


def test_the_verify_head_s_pick_reads_its_logits_and_writes_a_packed_fp32_pair_a_row():
    draw = {"object": "atom.model_ops.verify_ids:HeadDraw", "state": [["rq", 3]]}
    op = leaf(
        "atom.model_ops.lm_head_argmax:_pack",
        logits=t([6, 16160]),
        vocab_start_idx=16160,
        draw=draw,
        vocab_total=64640,
    )

    # The lifted leaf records no output: the pairs it writes are counted.
    assert work(op, ONE, 8, "bf16") == Work({}, 6 * 16160 * 2 + 6 * 2 * 4)


def test_a_verify_from_head_ids_reads_the_step_s_rows_not_its_whole_buffer():
    verifier = {
        "object": "atom.model_ops.verify_ids:IdVerifier",
        "state": [
            ["requests", 2],
            ["rq", 3],
            ["cond_rates", None],
            ["out", t([2, 3], I32)],
            ["spec_status", t([3, 2], I32)],
            ["cu", t([2], I32)],
            ["target", t([4], "torch.int64")],
            ["bonus", t([2], "torch.int64")],
        ],
    }
    op = leaf(
        "atom.model_ops.verify_ids:IdVerifier.launch",
        self=verifier,
        head_ids=t([6], I32),
        input_ids=t([16385], I32),
    )

    # 6 head ids and 6 of the step's ids, the row tables, then the verdicts
    # and the status words.
    tables = 2 * 4 + 4 * 8 + 2 * 8
    assert work(op, ONE, 1, "bf16") == Work({}, 6 * 4 + 6 * 4 + tables + 6 * 4 + 6 * 4)


def test_a_fused_mixed_sample_reads_logits_noise_and_temperatures_and_writes_ids():
    op = leaf(
        "aiter.ops.triton.fusions.fused_mixed_sample:fused_mixed_sample",
        input=t([4, 248320]),
        exponentials=t([4, 248320], F32, stride=[0, 1]),
        temperatures=t([4], F32),
        eps=1e-10,
        greedy_eps=1e-10,
        out=None,
    )

    # The noise is one broadcast row; each row's id is written as int32.
    read = 4 * 248320 * 2 + 248320 * 4 + 4 * 4
    assert work(op, ONE, 1, "bf16") == Work({}, read + 4 * 4)


def test_an_in_place_leaf_writes_what_it_reads():
    q, k = t([2, 24, 256], stride=[14336, 256, 1]), t(
        [2, 4, 256], stride=[14336, 256, 1]
    )
    w = t([256], role="weight")
    op = leaf(
        "atom.model_ops.layernorm:fused_qk_norm",
        q=q,
        k=k,
        q_weight=w,
        k_weight=w,
        eps=1e-6,
        add_unit_offset=True,
    )

    # The strided views count their own elements, not the qkv rows they sit in.
    assert work(op, ONE, 1, "bf16") == Work({}, (2 * 2 * (24 + 4) * 256 + 2 * 256) * 2)


def test_an_aten_operator_takes_torch_s_flop_formula_and_its_boundary():
    mm = leaf("aten.mm.default", [[4, 6]], self=t([4, 8]), mat2=t([8, 6]))
    copy = leaf("aten.copy_.default", [[257]], self=t([257], I32), src=t([257], I32))
    cast = leaf("aten.to.dtype", [[4]], self=t([4], I32), dtype="torch.int64")
    eq = leaf("aten.eq.Scalar", [[2**20]], self=t([2**20], "torch.int64"), other=0)

    assert work(mm, ONE, 1, "bf16") == Work({"bf16": 2 * 4 * 6 * 8}, (32 + 48 + 24) * 2)
    # In place: the destination is written once, not read and written again.
    assert work(copy, ONE, 1, "bf16") == Work({}, 2 * 257 * 4)
    # A cast aliases nothing it returns: it reads int32 and writes int64.
    assert work(cast, ONE, 1, "bf16") == Work({}, 4 * 4 + 4 * 8)
    # No `dtype` slot: each output in the dtype a meta call returns, bool here.
    assert work(eq, ONE, 1, "bf16") == Work({}, 2**20 * 8 + 2**20 * 1)


@pytest.mark.parametrize(
    "op",
    [
        leaf("aten.view.default", [[2, 3]], self=t([6]), size=[2, 3]),
        leaf(
            "aten.split_with_sizes.default", [[2], [4]], self=t([6]), split_sizes=[2, 4]
        ),
        leaf("aten.empty.memory_format", [[6]], size=[6], dtype=BF16),
        leaf("aten.new_empty.default", [[8, 6]], self=t([2, 6]), size=[8, 6]),
        leaf("_c10d_functional.wait_tensor.default", [[6]], tensor=t([6])),
        # It writes no element, whatever its source holds.
        leaf("aten.fill_.Scalar", [[0]], self=t([0], I32), value=-1),
        leaf("aten.copy_.default", [[0]], self=t([0], I32), src=t([1], I32)),
    ],
)
def test_a_leaf_that_launches_no_kernel_has_no_work(op):
    assert work(op, ONE, 2, "bf16") is None


@pytest.mark.parametrize(
    "name", ["aten.item.default", "aten._local_scalar_dense.default"]
)
def test_a_read_of_one_element_to_the_host_launches_no_kernel(name):
    # A capture records a device tensor's `tolist` as one `item` an element,
    # as a P/D producer reads its sampled ids back; a meta tensor has no
    # element to read, so a meta-device call of it would raise.
    assert work(leaf(name, [], self=t([], I32)), ONE, 2, "bf16") is None


@pytest.mark.parametrize("dtype, size", [("torch.float8_e4m3fn", 1), (F32, 4)])
def test_a_dtype_view_launches_nothing_where_a_cast_of_the_same_plane_copies(
    dtype, size
):
    # V4.1's index writer reads its flat uint8 index plane as fp8 and as fp32:
    # the same bytes, seen as other elements. A cast reads the plane and
    # writes it anew in the new dtype.
    plane = t([4096], "torch.uint8", role="KV")
    view = leaf("aten.view.dtype", [[4096 // size]], self=plane, dtype=dtype)
    cast = leaf("aten.to.dtype", [[4096]], self=plane, dtype=dtype)

    assert work(view, ONE, 1, "bf16") is None
    assert work(cast, ONE, 1, "bf16") == Work({}, 4096 + 4096 * size)


def test_a_collective_spans_its_group():
    tensor = t([64, 5120])
    reduce = leaf(
        "aiter.all_reduce_.default", [[64, 5120]], tensor=tensor, group_name="tp:0"
    )
    gather = leaf(
        "_c10d_functional.all_gather_into_tensor.default",
        [[8, 124160]],
        input=t([4, 124160]),
        group_size=2,
        group_name="3",
    )
    cast = leaf("_c10d_functional.broadcast.default", [[64]], input=t([64], I32), src=0)
    buffer = 64 * 5120 * 2

    assert work(reduce, ONE, 2, "bf16") == Work(
        {}, 2 * buffer, (Collective(2, buffer),)
    )
    assert work(reduce, ONE, 1, "bf16").comm == ()
    assert work(gather, ONE, 1, "bf16").comm == (Collective(2, 4 * 124160 * 2),)
    assert work(cast, ONE, 2, "bf16").comm == (Collective(2, 64 * 4),)


@pytest.mark.parametrize(
    "kind, x, scales, reduces",
    [
        ("aiter.fused_allreduce_rmsnorm_.default", "inp", [], True),
        (
            "aiter.fused_allreduce_rmsnorm_quant_per_group_.default",
            "inp",
            [[64, 40]],
            True,
        ),
        ("aiter.tbo_fused_allreduce_rmsnorm.default", "x", [], True),
        ("aiter.tbo_fused_allreduce_rmsnorm_quant.default", "x", [[64, 40], [0]], True),
        ("atom.model_ops.layernorm:add_rms_norm", "x", [], False),
        (
            "atom.model_ops.layernorm:add_rms_norm_fp8_quant",
            "x",
            [[64, 40], [0]],
            False,
        ),
    ],
    ids=[
        "aiter",
        "aiter-quant",
        "tbo",
        "tbo-quant",
        "after-tbo-reduce",
        "after-tbo-reduce-quant",
    ],
)
def test_a_fused_all_reduce_norm_reduces_its_input_and_moves_each_tensor_once(
    kind, x, scales, reduces
):
    # A row-parallel reduce fused with the residual add and RMSNorm after it:
    # the input all-reduced, it, the residual and the weight read, and the normed
    # rows and the new residual written, each once. One that quantizes writes the
    # rows in fp8 with an fp32 scale for each 128 of a row, and no bf16 ones.
    # A micro-batch's all-reduce is a launch before the norm.
    op = leaf(
        kind,
        [[64, 5120], [64, 5120], *scales],
        **{x: t([64, 5120])},
        residual=t([64, 5120]),
        weight=t([5120], role="weight"),
        eps=1e-6,
    )
    buffer = 64 * 5120 * 2
    written = 3 * 64 * 5120 + 64 * 40 * 4 if scales else 2 * buffer

    assert work(op, ONE, 2, "bf16") == Work(
        {}, 2 * buffer + 5120 * 2 + written, (Collective(2, buffer),) * reduces
    )
    assert work(op, ONE, 1, "bf16").comm == ()


FP8, K_NORM = "torch.float8_e4m3fn", {"x2": t([8, 512]), "x2_weight": t([512])}


@pytest.mark.parametrize(
    "given, outs, written",
    [
        # fp8 Q with an fp32 scale for each 128 of a row, then bf16 K
        (K_NORM | {"quant_type": 4}, [[8, 12], [8, 512]], 12_288 + 384 + 8_192),
        (
            K_NORM | {"quant_type": 4, "e8m0_scale": True},
            [[8, 12], [8, 512]],
            12_288 + 96 + 8_192,
        ),
        (K_NORM, [[8, 512]], 24_576 + 8_192),
        (K_NORM | {"quant_type": 0}, [[8, 512]], 24_576 + 8_192),
        # no K: the scales, the normed rows kept in bf16, the new residual
        (
            {"quant_type": 4, "res1": t([8, 1536])},
            [[8, 12], [8, 1536], [8, 1536]],
            12_288 + 384 + 2 * 24_576,
        ),
    ],
    ids=["decode", "e8m0", "no-quant", "quant-type-no", "residual"],
)
def test_mla_s_norm_writes_q_s_scales_only_where_it_quantizes(given, outs, written):
    op = leaf(
        "aiter._fused_rms_fp8_quant.default",
        [[8, 1536], *outs],
        x1=t([8, 1536]),
        x1_weight=t([1536], role="weight"),
        dtype_quant=FP8,
        **given,
    )
    # Q and its weight, then K and its own or the residual
    read = 24_576 + 3_072 + (8_192 + 1_024 if "x2" in given else 24_576)

    assert work(op, ONE, 2, "bf16") == Work({}, read + written)


def test_mla_s_decode_metadata_counts_its_row_tables_and_what_it_fills_whole():
    # An 8-row decode of DeepSeek-V3; the other outputs are filled as far as the
    # split over the compute units goes, so only these are counted.
    op = leaf(
        "aiter._get_mla_metadata_v1_impl.default",
        seqlens_qo_indptr=t([9], I32),
        seqlens_kv_indptr=t([9], I32),
        kv_last_page_lens=t([8], I32),
        work_metadata_ptrs=t([2], "torch.uint64"),
        work_info_set=t([767, 8], I32),
        work_indptr=t([257], I32),
        reduce_indptr=t([513], I32),
        reduce_final_map=t([512, 2], I32),
        reduce_partial_map=t([510], I32),
    )

    assert work(op, ONE, 2, "bf16") == Work({}, (9 + 9 + 8) * 4 + 2 * 8 + 513 * 4)


def test_the_tbo_all_reduce_is_priced_as_aiter_s_all_reduce_over_its_x():
    # ATOM's TP all-reduce under two-batch overlap, out of place: `x` reduced
    # over the group, read once, and the sum written once.
    x = t([64, 7168])
    tbo = leaf("aiter.tbo_all_reduce.default", [[64, 7168]], x=x)
    reduce = leaf("aiter.all_reduce_.default", [[64, 7168]], tensor=x)
    buffer = 64 * 7168 * 2

    assert work(tbo, ONE, 8, "bf16") == work(reduce, ONE, 8, "bf16")
    assert work(tbo, ONE, 8, "bf16") == Work(
        {}, 2 * buffer, (Collective(8, 2 * 7 / 8 * buffer),)
    )
    assert work(tbo, ONE, 1, "bf16").comm == ()


def test_a_kind_with_no_extractor_is_refused_by_name():
    op = leaf("aiter.gemm_a8w8.default", [[4, 6]], XQ=t([4, 8], "torch.float8_e4m3fn"))

    with pytest.raises(
        CostRefused, match="no extractor for the op kind aiter.gemm_a8w8"
    ):
        work(op, ONE, 1, "bf16")


def test_kv_indices_counts_its_row_offsets_only():
    op = leaf(
        "atom.utils.block_convert:kv_indices_generate_triton",
        block_tables=t([256, 4096], I32, role="metadata"),
        kv_indices_convert=t([1 << 20], I32, role="metadata"),
        kv_indptr_convert=t([257], I32, role="metadata"),
        ratio=16,
        max_ctx_len=65536,
    )

    assert work(op, ONE, 1, "bf16") == Work({}, 257 * 4)


def test_a_dtype_with_no_operand_format_is_refused_by_kind():
    op = leaf("aten.mm.default", [[4, 6]], self=t([4, 8], F16), mat2=t([8, 6], F16))

    with pytest.raises(CostRefused, match="aten.mm.default: no operand format for"):
        work(op, ONE, 1, "bf16")


def _view(shape: str) -> BatchView:
    """The capture's own rows, each decode row over 1024 tokens of context."""
    sizes = dict(part.split("=") for part in shape.split()[1:])
    if shape.startswith("decode"):
        return rows(*[(1, 1024)] * int(sizes["B"]))
    per, extra = divmod(int(sizes["T"]), int(sizes["B"]))
    counts = [per + (i < extra) for i in range(int(sizes["B"]))]
    return rows(*[(n, n) for n in counts], decode=False)


@pytest.mark.parametrize(
    "tp, shapes", [(1, WIDTH_2), (2, WIDTH_2), (1, "--prefill 512 2 --prefill 300 3")]
)
def test_every_leaf_of_the_27b_captures_has_work_that_prices(
    tp, shapes, tmp_path_factory
):
    kinds, priced = set(), set()
    for shape, (graph, _) in capture(tp, shapes, tmp_path_factory).items():
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            kinds.add(op["op"])
            w = work(op, view, tp, "bf16")
            if w is not None and price(w, SPEC) > 0:
                priced.add(op["op"])

    assert {"aiter.gemm_a16w16.default", "aten.mul.Tensor"} <= priced
    assert len(priced) < len(kinds)  # views among them launch no kernel


V3_2_SHAPES = "--width 8 --prefill 1024 1 --prefill 3000 1 --arch gfx950"
INDEXER = "aiter.sparse_attn_indexer.default"
NORM = "aiter.fused_allreduce_rmsnorm_quant_per_group_emit_bf16_.default"


@pytest.fixture(scope="module")
def v3_2(tmp_path_factory):
    """The leaves of a DeepSeek-V3.2 of a dense and a MoE layer at TP2, by shape."""
    config = json.loads(
        pathlib.Path(__file__).with_name("deepseek_v3_2_config.json").read_text()
    )
    config["num_hidden_layers"], config["first_k_dense_replace"] = 2, 1
    path = tmp_path_factory.mktemp("config") / "v3_2.json"
    path.write_text(json.dumps(config))
    graphs = capture(2, V3_2_SHAPES, tmp_path_factory, path)
    return {
        k: [op for op, _ in leaves(g["region"]).values()]
        for k, (g, _) in graphs.items()
    }


#: MLA's leaf a layer, its projections fp8: the query's [12288, 1536], V's and K's of
#: [128, 512] a head over 64 heads, and the output's [7168, 8192]. A decode's 8 rows:
PROJECTIONS = 2 * 8 * (12288 * 1536 + 2 * 64 * 128 * 512 + 7168 * 8192)
#: the projections' weights and rows, the rope, and the attention's Q and output
MOVED = 19_083_264 + 9_371_648 + 58_966_016 + 2_048 + 8 * 64 * (576 + 512) * 2
#: a key's flops over the heads in bf16: scored at 512 + 64, its 512 summed
KEY = 64 * 2 * (576 + 512)
PAIRS = 1024 * 1025 // 2
MLA = Work({"fp8": PROJECTIONS, "bf16": 720 * KEY}, MOVED + 720 * 576 * 2, launches=7)


@pytest.mark.parametrize(
    "shape, kind, view, counted",
    [
        ("decode B=8", ATTENTION, rows(*[(1, 90)] * 8), MLA),
        # A row attends its top 2,048 keys.
        (
            "decode B=8",
            ATTENTION,
            rows(*[(1, 5000)] * 8),
            Work(
                {"fp8": PROJECTIONS, "bf16": 8 * 2048 * KEY},
                MOVED + 8 * 2048 * 576 * 2,
                launches=7,
            ),
        ),
        # A drafter's pass after its first decodes one token a row.
        ("decode B=8", ATTENTION, rows(*[(90, 90)] * 8, decode=False), MLA),
        # No more keys than the top k: every one, over K and V of 192 + 128 a head.
        (
            "prefill T=1024 B=1",
            ATTENTION,
            rows((1024, 1024), decode=False),
            Work(
                {"fp8": 128 * PROJECTIONS, "bf16": PAIRS * 64 * 2 * 320},
                45_613_056 + 42_991_616 + 90_177_536 + 262_144 + 75_628_544,
                launches=8,
            ),
        ),
        # Q, the new keys read and written, and the cached keys: the rows' 720, not
        # the buffer's 8,064.
        (
            "decode B=8",
            INDEXER,
            rows(*[(1, 90)] * 8),
            Work({"fp8": 720 * 2 * 64 * 128}, 131_072 + 3_072 + 712 * 128, launches=1),
        ),
        # A dense prefill writes its keys and scores none.
        (
            "prefill T=1024 B=1",
            INDEXER,
            rows((1024, 1024), decode=False),
            Work({}, 1024 * (16_384 + 384)),
        ),
        # One past the top k: the scores, 4 B each, written and read, and 2,048 ids
        # of 4 B a row.
        (
            "prefill T=3000 B=1",
            INDEXER,
            rows((3000, 3000), decode=False),
            Work(
                {"fp8": 4_501_500 * 2 * 64 * 128},
                3000 * (16_384 + 384) + 2 * 4 * 4_501_500 + 3000 * 2048 * 4,
                launches=2,
            ),
        ),
        # bf16 rows, residual and weight, then the rows in fp8 with 56 fp32 scales,
        # the residual and the normed rows in bf16.
        (
            "decode B=8",
            NORM,
            rows(*[(1, 90)] * 8),
            Work(
                {},
                2 * 114_688 + 14_336 + 57_344 + 1_792 + 2 * 114_688,
                (Collective(2, 114_688),),
            ),
        ),
    ],
    ids=[
        "mla",
        "mla-past-top-k",
        "mla-later-pass",
        "mla-prefill",
        "indexer",
        "indexer-dense-prefill",
        "indexer-prefill",
        "norm",
    ],
)
def test_a_deepseek_v3_2_s_fused_leaves_match_hand_counts(
    v3_2, shape, kind, view, counted
):
    found = [op for op in v3_2[shape] if op["op"] == kind]

    assert found
    for op in found:
        assert work(op, view, 2, "bf16") == counted


def test_every_leaf_of_a_deepseek_v3_2_has_work_that_prices(v3_2):
    for shape, ops in v3_2.items():
        for op in ops:
            w = work(op, _view(shape), 2, "bf16")
            assert w is None or price(w, SPEC) > 0


@pytest.mark.parametrize(
    "stated, refusal",
    [
        ({}, "states no modules .* trace its graph again"),
        (
            {"modules": [[["name", "q_b_proj (Odd)"], ["kind", "unclassified"]]]},
            r"no class for q_b_proj \(Odd\)",
        ),
    ],
    ids=["unstated", "unclassified"],
)
def test_an_mla_leaf_lacking_a_module_is_refused_by_name(v3_2, stated, refusal):
    [op, *_] = [op for op in v3_2["decode B=8"] if op["op"] == ATTENTION]

    with pytest.raises(CostRefused, match=refusal):
        work(op | {"stated": stated}, DECODE, 2, "bf16")
