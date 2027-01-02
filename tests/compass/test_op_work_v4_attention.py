# SPDX-License-Identifier: MIT
"""DeepSeek-V4-Pro's attention kernels, priced from each leaf's own arguments.

Each extractor matches a hand count on one shape: what a leaf reaches by index
(the rotary cache) stays out of its bytes, and the attention, whose lists are sized
for a decode's longest row or a prefill with nothing cached, and the indexer run
over the entries the layer geometry their leaves state gives each row.
"""

import pytest
from test_op_work import I32, ONE, leaf, rows, t

from compass.cost.resolver import CostRefused
from compass.cost.work import Work
from compass.pricing.op.op_work import work

FP8, F32, U8 = "torch.float8_e4m3fn", "torch.float32", "torch.uint8"
I64 = "torch.int64"
V4 = "atom.model_ops.v4_kernels."
POOL = 1 << 20


def test_the_grouped_output_projection_reads_each_group_s_weights_once():
    op = leaf(
        "aiter.batched_gemm_a8w8_mxscale.default",
        [[3, 2, 8]],
        x=t([3, 2, 64], FP8),
        wo_a=t([2, 8, 64], FP8, role="weight"),
        x_scale=t([3, 2, 2], U8),
        w_scale=t([2, 1, 2], U8, role="weight"),
    )

    # Per group: x [3, 64] read, [8, 64] weights read, [3, 8] written, all fp8.
    moved = 2 * (3 * 64 + 8 * 64 + 3 * 8) + 3 * 2 * 2 + 2 * 2
    assert work(op, ONE, 1, "fp8") == Work({"fp8": 2 * 2 * 3 * 8 * 64}, moved)


def test_a_fused_qk_norm_leaves_the_pools_it_writes_by_row_out():
    op = leaf(
        "aiter._fused_qk_norm_rope_group_quant_kernel.default",
        q=t([2, 4, 16]),
        kv=t([2, 16]),
        k_weight=t([16], role="weight"),
        positions=t([2], I64, role="metadata"),
        cos_cache=t([POOL, 8], role="weight"),
        sin_cache=t([POOL, 8], role="weight"),
        q_nope_scale_buff=t([2, 4, 16], FP8),
        q_rope_buff=t([2, 4, 4]),
        k_nope_scale_buff=t([2, 1, 16], FP8),
        k_rope_buff=t([2, 1, 4]),
        swa_nope_scale_buff=t([POOL, 16], FP8, role="kv"),
        swa_rope_buff=t([POOL, 4], role="kv"),
    )

    read = 2 * 4 * 16 * 2 + 2 * 16 * 2 + 16 * 2 + 2 * 8
    written = 2 * 4 * 16 + 2 * 4 * 4 * 2 + 2 * 16 + 2 * 4 * 2
    assert work(op, ONE, 1, "fp8") == Work({}, read + written)


def test_a_fused_rms_quant_writes_its_values_and_scales_in_their_formats():
    op = leaf(
        "aiter._aiter_rms_quant.default",
        [[2, 256], [2, 2]],
        x=t([2, 256]),
        weight=t([256], role="weight"),
        eps=1e-6,
        value_dtype=FP8,
        e8m0_scale=True,
    )

    moved = 2 * 256 * 2 + 256 * 2 + 2 * 256 + 2 * 2
    assert work(op, ONE, 1, "fp8") == Work({}, moved)


@pytest.mark.parametrize(
    "kind",
    [
        "aiter.pa_sparse_prefill_fp8_opus.default",
        "aiter.mla_sparse_prefill_fp8_asm.default",
    ],
)
@pytest.mark.parametrize("context, keys, read", [(9, 4 * 3 + 3, 6 + 1), (3, 6, 3)])
def test_a_prefill_attends_its_cached_entries_past_what_its_lists_name(
    kind, context, keys, read
):
    op = leaf(
        kind,
        [[3, 2, 16]],
        q_nope=t([3, 2, 16], FP8),
        q_rope=t([3, 2, 4]),
        unified_kv_nope=t([POOL, 16], FP8, role="kv"),
        unified_kv_rope=t([POOL, 4], role="kv"),
        kv_indices_prefix=t([5], I32, role="metadata"),
        kv_indptr_prefix=t([4], I32, role="metadata"),
        kv_nope=t([3, 16], FP8),
        kv_rope=t([3, 4]),
        kv_indices_extend=t([6], I32, role="metadata"),
        kv_indptr_extend=t([4], I32, role="metadata"),
        attn_sink=t([2], F32, role="weight"),
        softmax_scale=0.25,
    )
    view = rows((3, context), decode=False)

    # Queries at 7, 8 and 9 over 2 heads of width 16: the last 4 tokens each,
    # and one of their 1, 2 and 2 compressed entries; a first chunk's: 1, 2 and 3
    # tokens. Q, its rotary part, the sink and a 4-byte index a key read, O written
    # in bf16, and the tokens 4 to 9, or 1 to 3, and the one entry read once.
    q = 3 * 2 * 16 + 3 * 2 * 4 * 2
    moved = q + 2 * 4 + 3 * 2 * 16 * 2 + read * 16 + 4 * keys
    stated = {"window_size": 4, "compress_ratio": 4, "index_topk": 1}
    assert work(op | {"stated": stated}, view, 1, "fp8") == Work(
        {"fp8": 4 * 2 * 16 * keys}, moved
    )

    # A graph traced before the leaf stated its window holds the ratio alone.
    older = op | {"stated": {"compress_ratio": 4}}
    with pytest.raises(CostRefused, match="no window_size, index_topk .* trace its"):
        work(older, view, 1, "fp8")


def decode(n=2, **stated):
    """A paged decode over `n` rows of 4 heads of width 16, stating `stated`."""
    op = leaf(
        "aiter.mla:mla_decode_fwd_v4_nm",
        [],
        q=t([n, 4, 16], FP8),
        qrope=t([n, 4, 4]),
        kv_buffer=t([POOL, 1, 1, 16], FP8, role="kv"),
        kvrope=t([POOL, 1, 1, 4], role="kv"),
        output=t([n, 4, 16]),
        kv_indptr=t([n + 1], I32, role="metadata"),
        kv_page_indices=t([POOL], I32, role="metadata"),
        sink=t([4], F32, role="weight"),
        num_kv_splits=16,
    )
    return op | ({"stated": stated} if stated else {})


@pytest.mark.parametrize(
    "query, ratio, top, keys, read",
    [
        # Rows at 9 and 300: the last 4 tokens each, and 9 // 4 = 2 and
        # 300 // 4 = 75 compressed entries, at most 16.
        (1, 4, 16, 4 + 2 + 4 + 16, 4 + 2 + 4 + 16),
        # No indexer: every entry, 9 // 8 = 1 and 300 // 8 = 37.
        (1, 8, None, 4 + 1 + 4 + 37, 4 + 1 + 4 + 37),
        # The window alone.
        (1, 0, None, 4 + 4, 4 + 4),
        # Each row's 3 tokens: 3 windows of 4 over 6 tokens, 1 + 2 + 2 of the
        # first row's 2 entries and 16 of the other's for each.
        (3, 4, 16, 12 + 5 + 12 + 48, 6 + 2 + 6 + 16),
    ],
    ids=["csa", "hca", "window", "csa-verify"],
)
def test_a_decode_reads_each_row_s_window_and_compressed_entries(
    query, ratio, top, keys, read
):
    n = 2 * query
    op = decode(n, window_size=4, compress_ratio=ratio, index_topk=top)

    # Q, its rotary part, the sink and a 4-byte index a key read, O written in
    # bf16; each entry's 16 fp8 values read once, and two products of width 16
    # per head and key.
    moved = n * 4 * 16 + n * 4 * 4 * 2 + 4 * 4 + n * 4 * 16 * 2 + read * 16 + 4 * keys
    assert work(op, rows((query, 9), (query, 300)), 1, "fp8") == Work(
        {"fp8": 4 * 4 * 16 * keys}, moved
    )


def indexer(tokens):
    op = leaf(
        "aiter.indexer_score_topk.default",
        [[tokens, 16]],
        q_quant=t([tokens, 4, 16], FP8),
        weights=t([tokens, 4]),
        layer_name={"context": "layers.2.attn.indexer"},
        topk=16,
    )
    return op | {"stated": {"compress_ratio": 4}}


@pytest.mark.parametrize(
    "op",
    [decode(window_size=4, compress_ratio=4, index_topk=16), indexer(2)],
    ids=["decode", "indexer"],
)
def test_a_drafter_s_later_pass_reads_one_query_token_a_row(op):
    # Q of 2 tokens over two rows each verifying two drafts: a later draft pass.
    later = work(op, rows((3, 9), (3, 300)), 1, "fp8")

    assert later == work(op, rows((1, 9), (1, 300)), 1, "fp8")


def test_a_decode_stating_no_geometry_is_refused_by_name():
    with pytest.raises(CostRefused, match="states no window_size, compress_ratio"):
        work(decode(), rows((1, 9)), 1, "fp8")


@pytest.mark.parametrize(
    "q, scale, fmt",
    [(t([4, 4, 8], U8), t([4, 1, 1], U8), "fp4"), (t([4, 4, 16], FP8), None, "fp8")],
    ids=["fp4", "fp8"],
)
def test_the_indexer_scores_each_new_query_against_every_entry_before_it(q, scale, fmt):
    op = leaf(
        "aiter.indexer_score_topk.default",
        [[4, 16]],
        q_quant=q,
        weights=t([4, 4]),
        q_scale=scale,
        layer_name={"context": "layers.2.attn.indexer"},
        topk=16,
    )
    op["stated"] = {"compress_ratio": 4}

    # 4 new tokens at positions 9 to 12 over 4 heads of width 16, packed two
    # to a byte in fp4: 2 + 2 + 2 + 3 entries scored, the row's 12 // 4 read.
    size = {"fp4": 0.5, "fp8": 1}[fmt]
    boundary = 4 * 4 * 16 * size + 4 * 4 * 2 + 4 * 16 * 1 + (4 if scale else 0)
    assert work(op, rows((4, 12), decode=False), 1, "fp8") == Work(
        {fmt: 2 * 4 * 16 * 9}, boundary + 3 * 16 * size
    )


def test_a_compressor_state_update_counts_no_kv_or_score_row():
    # A 4096-token chunk at ratio 4 with overlap: the plan names 8 rows per
    # sequence, so the kernel reads 8 of the 4096 kv and score rows.
    op = leaf(
        V4 + "state_writes:update_compressor_states",
        kv=t([4096, 512], F32),
        score=t([4096, 512], F32),
        ape=t([4, 512], F32, role="weight"),
        kv_state=t([POOL, 8, 512], F32, role="kv"),
        score_state=t([POOL, 8, 512], F32, role="kv"),
        write_plan=t([8, 4], I32, role="metadata"),
        state_slot_mapping=t([1], I32, role="metadata"),
        ratio=4,
        overlap=True,
    )

    moved = 4 * 512 * 4 + 4
    assert work(op, rows((4096, 4096), decode=False), 1, "fp8") == Work({}, moved)


#: A bf16 cache, and a packed fp4 one whose rows the attention reads unpacked.
@pytest.mark.parametrize("cache", ["bf16", "fp4"])
@pytest.mark.parametrize(
    "kind",
    [
        V4 + "paged_decode:_sparse_attn_v4_paged_decode_triton",
        "aiter.ops.triton.attention.pa_decode_sparse:pa_decode_sparse",
    ],
)
def test_a_bf16_cache_s_decode_reads_the_same_entries_at_its_width(kind, cache):
    op = leaf(
        kind,
        [],
        q=t([2, 4, 16]),
        unified_kv=t([POOL, 16], role="kv"),
        kv_indices=t([POOL], I32, role="metadata"),
        kv_indptr=t([3], I32, role="metadata"),
        attn_sink=t([4], F32, role="weight"),
        softmax_scale=0.25,
    ) | {"stated": {"window_size": 4, "compress_ratio": 8, "index_topk": None}}

    # Q read, an output as wide written, which a leaf that returns it does not
    # hold, and the sink read; each of 4 + 1 + 4 + 37 entries' 16 bf16 values and its
    # 4-byte index read once, two products of width 16 per head and entry.
    entries = 4 + 1 + 4 + 37
    moved = 2 * 2 * 4 * 16 * 2 + 4 * 4 + entries * (16 * 2 + 4)
    assert work(op, rows((1, 9), (1, 300)), 1, cache) == Work(
        {"bf16": 4 * 4 * 16 * entries}, moved
    )


@pytest.mark.parametrize(
    "ratio, top, keys", [(0, None, 128), (1, 512, 640), (2, 512, 640)]
)
def test_v41_s_triton_decode_reads_its_fp8_planes_at_a_byte_a_value(ratio, top, keys):
    planes = [t([POOL, 512], U8, role="kv"), t([POOL, 16], U8, role="kv")]
    op = leaf(
        "atom.model_ops.attentions.deepseek_v41.fp8_sparse_attention:"
        "sparse_attn_v41_paged_2src_fp8kv",
        [],
        query=t([16, 16, 512]),
        pool=planes,
        kv=planes,
        attn_sink=t([16], F32, role="weight"),
        out=t([16, 16, 512]),
    ) | {"stated": {"window_size": 128, "compress_ratio": ratio, "index_topk": top}}

    # Each of 16 rows at 5,000 attends its window of 128 and at most 512
    # compressed entries: 512 fp8 values and a 4-byte index each, their 16
    # block scales left out; bf16 Q and output, and the sink. Two products of
    # width 512 per head and entry, in Q's bf16.
    entries = 16 * keys
    moved = 2 * 16 * 16 * 512 * 2 + 16 * 4 + entries * (512 + 4)
    assert work(op, rows(*[(1, 5000)] * 16), 4, "fp8") == Work(
        {"bf16": 4 * 16 * 512 * entries}, moved
    )


@pytest.mark.parametrize("cache", ["bf16", "fp4"])
@pytest.mark.parametrize(
    "kind",
    [
        "aiter.ops.triton.attention.pa_prefill_sparse:pa_prefill_sparse",
        V4 + "paged_2src:_sparse_attn_v4_paged_2src_triton",
    ],
)
@pytest.mark.parametrize("out", [{"out": t([3, 2, 16])}, {}], ids=["out", "returned"])
def test_a_bf16_cache_s_triton_prefill_prices_as_the_one_it_replaces(kind, out, cache):
    args = {"q": t([3, 2, 16]), "attn_sink": t([2], F32, role="weight")}
    args |= {"unified_kv": t([POOL, 16], role="kv"), "kv": t([3, 16])}
    stated = {"stated": {"window_size": 4, "compress_ratio": 4, "index_topk": 1}}
    view = rows((3, 9), decode=False)
    triton, opus = (
        work(leaf(k, [], **args, **o) | stated, view, 1, cache)
        for k, o in (
            (kind, out),
            ("aiter.pa_sparse_prefill_opus.default", {"out": t([3, 2, 16])}),
        )
    )

    # The queries at 7, 8 and 9 attend 4 tokens and 1 compressed entry each, 7
    # entries of 16 bf16 values read once between them; Q, its output and the sink.
    keys, entries = 3 * (4 + 1), 6 + 1
    moved = 2 * 3 * 2 * 16 * 2 + 2 * 4 + keys * 4 + entries * 16 * 2
    assert triton == opus == Work({"bf16": 4 * 2 * 16 * keys}, moved)


FLYDSL = "aiter.ops.flydsl.kernels."
GROUPED = {
    "x": t([3, 2, 64], FP8),
    "wo_a": t([2, 8, 64], FP8, role="weight"),
    "x_scale": t([3, 2, 2], U8),
    "w_scale": t([2, 1, 2], U8, role="weight"),
}
COMPRESSOR = {s: t([3, 16]) for s in ("kv_in", "score_in", "ape", "rms_weight")}
SCHEDULE = FLYDSL + "mqa_logits.pa_mqa_logits_fp4_prefill:compute_prefill_schedule"


@pytest.mark.parametrize(
    "kind, sibling, args",
    [
        (
            "aiter.batched_gemm_a8w8_mxscale_bpreshuffle.default",
            "aiter.batched_gemm_a8w8_mxscale.default",
            GROUPED,
        ),
        (
            FLYDSL + "fused_compress_attn_gfx1250:flydsl_fused_compress_attn_gfx1250",
            FLYDSL + "fused_compress_attn:flydsl_fused_compress_attn",
            COMPRESSOR,
        ),
        (
            FLYDSL + "fused_compress_attn_hca_gfx1250:flydsl_hca_compress_attn_gfx1250",
            FLYDSL + "fused_compress_attn_hca:flydsl_hca_compress_attn",
            COMPRESSOR,
        ),
        ("aiter._build_tiles_raw.default", SCHEDULE, {}),
        ("aiter._build_sched_raw.default", SCHEDULE, {}),
    ],
)
def test_a_gfx1250_kernel_prices_as_its_gfx950_sibling(kind, sibling, args):
    gfx1250, gfx950 = (
        work(leaf(k, [[3, 2, 16]], **args), ONE, 1, "fp8") for k in (kind, sibling)
    )

    assert gfx1250 == gfx950


def test_the_asm_kernel_launched_alone_reads_what_its_wrapper_reads():
    nm = decode(window_size=4, compress_ratio=4, index_topk=16)
    args = nm["args"]
    asm = leaf(
        "aiter.mla_decode_v4_asm.default",
        [],
        Q=args["q"],
        qrope=args["qrope"],
        KV=args["kv_buffer"],
        kvrope=args["kvrope"],
        kv_indptr=args["kv_indptr"],
        kv_page_indices=args["kv_page_indices"],
        sink=args["sink"],
        output=args["output"],
        num_kv_splits=1,
    ) | {"stated": nm["stated"]}

    # At the rows' own pass and at a drafter's later pass alike.
    for view in (rows((1, 9), (1, 300)), rows((3, 9), (3, 300))):
        assert work(asm, view, 1, "fp8") == work(nm, view, 1, "fp8")
