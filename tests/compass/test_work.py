# SPDX-License-Identifier: MIT
"""Work primitives and the attainable-peak roofline price.

Each primitive matches a hand count on one shape, and the MoE expectations
under uniform routing a closed form and a simulation; the price is monotone in each
of its terms, takes a mixed pair's wider rate, reads the bandwidth curve and the
links the spec states, and refuses by name a format the spec has no rate for,
a missing curve, and a collective wider than the scale-up domain.
The named result prices one TP2 decode layer by hand and by `price`.
"""

import dataclasses
import random

import pytest
from test_spec_schema import document

from compass.cost.shape import BatchView, RequestShape
from compass.cost.spec import MachineSpec
from compass.cost.spec.rules import SpecRefusal
from compass.cost.work import (
    Collective,
    Module,
    Work,
    _work,
    activated_experts,
    all_to_all,
    allgather,
    allreduce,
    attention,
    bounds,
    elementwise,
    gemm,
    grouped_gemm,
    max_rank_load,
    price,
    reduce_scatter,
)

#: The MI308X spec's numbers, written here so a probe that moves the
#: shipped file does not move the hand count.
BF16 = 344e12 * 0.7
CURVE = [[4096, 1.1e11], [4294967296, 4.505e12]]
FLOOR = 2e-6
LINK, LATENCY = 64e9 * 0.8, 2e-6


def machine(curve=True, **compute):
    written = document()
    device = written["device"]
    device["compute"].update(bf16_flops=344e12, fp8_flops=688e12, **compute)
    device["compute"]["derate"] = {"bf16": 0.7, "fp8": 0.7}
    for fmt, share in (("fp4", 0.6), ("fp32", 0.9)):
        if f"{fmt}_flops" in compute:
            device["compute"]["derate"][fmt] = share
    if curve:
        device["memory"]["bandwidth_curve"] = CURVE
    device["kernel_floor_s"] = FLOOR
    written["interconnect"]["intra_node"]["link_bandwidth_bytes_per_s"] = 64e9
    return MachineSpec.from_mapping(written)


SPEC = machine(fp32_flops=43e12)


def test_each_primitive_matches_a_hand_count():
    # [4, 8] bf16 @ [8, 6] fp8 -> [4, 6] bf16: 2*4*6*8 flops at the bf16 rate.
    assert gemm(4, 6, 8, "bf16", "fp8") == Work({"bf16": 384}, 64 + 48 + 48)
    # 3 rows of 5 fp8 through 2 fp4 [5, 4] weights, out bf16.
    assert grouped_gemm(3, 4, 5, 2, "fp8", "fp4") == Work({"fp8": 120}, 15 + 20 + 24)
    # Rows (q=1, kv=5) and (q=3, kv=4): 5 + (2 + 3 + 4) = 14 query-key pairs.
    # Q and O: 4 queries * 4 heads * 8 * 2 B each; K and V: 9 keys * 2 heads * 8 * 1 B each.
    assert attention([1, 3], [5, 4], 4, 8, kv_heads=2, kv_fmt="fp8") == Work(
        {"bf16": 4 * 4 * 8 * 14}, 2 * 4 * 4 * 8 * 2 + 2 * 9 * 2 * 8
    )
    assert elementwise(10, reads=2) == Work({}, 10 * 3 * 2)


def test_each_collective_sends_the_least_any_algorithm_sends():
    assert allreduce(4, 1000).comm == (Collective(4, 1500),)
    for collective in (allgather, reduce_scatter, all_to_all):
        assert collective(4, 1000).comm == (Collective(4, 750),)
    assert allreduce(1, 1000) == Work()


def test_works_add_by_format():
    total = gemm(1, 1, 1) + gemm(1, 1, 1, "fp8", "fp8") + allreduce(2, 8)
    assert total == Work({"bf16": 2, "fp8": 2}, 6 + 4, (Collective(2, 8),))


def test_moe_routing_in_expectation():
    # Two rows, two of eight experts each: an expert escapes both with (6/8)^2.
    assert activated_experts(8, 2, 2) == pytest.approx(8 * (1 - (6 / 8) ** 2))
    # One row to one of two experts on two ranks: the busiest rank always has
    # it, and the bound from independent marginals is 1 - (1/2)^2.
    assert max_rank_load(1, 1, 2, 2) == pytest.approx(0.75)
    assert max_rank_load(64, 8, 256, 1) == pytest.approx(64 * 8)
    with pytest.raises(ValueError, match="do not split evenly"):
        max_rank_load(4, 2, 10, 4)


def test_the_expected_busiest_rank_is_bounded_below_and_close():
    rows, top_k, experts, ranks = 64, 8, 256, 8
    draw = random.Random(0)
    loads = []
    for _ in range(2000):
        counts = [0] * ranks
        for _ in range(rows):
            for e in draw.sample(range(experts), top_k):
                counts[e // (experts // ranks)] += 1
        loads.append(max(counts))
    simulated = sum(loads) / len(loads)
    bound = max_rank_load(rows, top_k, experts, ranks)
    assert rows * top_k / ranks < bound <= simulated
    assert bound > 0.97 * simulated


def test_a_mixed_pair_takes_the_wider_rate():
    m, n, k = 4096, 4096, 4096
    assert bounds(gemm(m, n, k, "bf16", "fp8"), SPEC)["compute"] == pytest.approx(
        2 * m * n * k / BF16
    )
    assert bounds(gemm(m, n, k, "fp8", "fp8"), SPEC)["compute"] == pytest.approx(
        2 * m * n * k / (688e12 * 0.7)
    )


def test_the_memory_term_reads_the_curve():
    def seconds(nbytes, spec=SPEC):
        return bounds(Work({}, nbytes), spec)["memory"]

    # Below and above the curve, its end rate; between, time linear in bytes.
    assert seconds(1024) == pytest.approx(1024 / 1.1e11)
    assert seconds(2**33) == pytest.approx(2**33 / 4.505e12)
    lo, hi = 4096 / 1.1e11, 4294967296 / 4.505e12
    mid = (4096 + 4294967296) // 2
    assert seconds(mid) == pytest.approx((lo + hi) / 2)
    with pytest.raises(SpecRefusal, match="device.memory.bandwidth_curve"):
        price(Work(), machine(curve=False))


def test_a_collective_rides_its_links():
    # TP8 on the fully connected domain: one hop, the bytes over seven links.
    assert bounds(allreduce(8, 8e6), SPEC)["comm"] == pytest.approx(
        LATENCY + 2 * 7 / 8 * 8e6 / (7 * LINK)
    )
    # Sixteen ranks leave the eight-device scale-up domain.
    with pytest.raises(ValueError, match="interconnect.intra_node.domain_devices"):
        price(allreduce(16, 8e6), SPEC)


@pytest.mark.parametrize(
    "grow",
    [
        lambda w: w + gemm(64, 64, 64),
        lambda w: w + Work({"fp8": 10**15}),
        lambda w: w + elementwise(10**9),
        lambda w: w + allreduce(2, 10**6),
    ],
    ids=["compute", "fp8", "memory", "comm"],
)
@pytest.mark.parametrize(
    "base",
    [Work(), gemm(8192, 8192, 8192), elementwise(10**10), allreduce(8, 10**9)],
    ids=["empty", "compute-bound", "memory-bound", "comm-bound"],
)
def test_the_price_is_monotone_in_each_term(base, grow):
    assert price(grow(base), SPEC) >= price(base, SPEC)
    for name, seconds in bounds(grow(base), SPEC).items():
        assert seconds >= bounds(base, SPEC)[name]
    assert price(Work(), SPEC) == FLOOR


def test_a_format_the_spec_lacks_is_refused_by_name():
    with pytest.raises(SpecRefusal, match="fp4_flops"):
        price(gemm(8, 64, 64, "fp4", "fp4"), SPEC)
    with pytest.raises(SpecRefusal, match="fp32_flops"):
        price(gemm(8, 8, 8, "fp32", "bf16"), machine())
    with pytest.raises(ValueError, match="'int4'"):
        gemm(8, 8, 8, "int4", "bf16")
    fp4 = machine(fp4_flops=1e15)
    assert bounds(gemm(8, 8, 8, "fp4", "fp4"), fp4)["compute"] == 1024 / (1e15 * 0.6)


@pytest.mark.parametrize("window, keys", [((), 4096), ((128, 1), 128)])
@pytest.mark.parametrize("formats", [("bf16", "fp8"), ("fp8", "bf16")])
def test_an_fp8_cache_is_multiplied_in_its_batchs_format(window, keys, formats):
    today = Module("", "attention", (64, 8, 64, *window), "fp8")
    m = dataclasses.replace(today, act="fp8", backends=formats)
    decode = BatchView((RequestShape(1, 4096, decode=True),) * 4)
    # Its prefill's queries attend the whole of a window, or the prefix and half of
    # themselves; one with a decode beside it runs the prefill's kernel.
    prefill = BatchView((RequestShape(2048, 4096, False), *decode.requests[:1]))
    pairs = 2048 * (128 if window else 2048) + (0 if window else 2048 * 2049 // 2)
    for step, fmt, n in (
        (prefill, formats[0], pairs + keys),
        (decode, formats[1], 4 * keys),
    ):
        work = _work(m, step, 0, 0)
        assert work.flops_by_format == {fmt: 4 * 64 * 64 * n}
        assert work.bytes == _work(today, step, 0, 0).bytes


def test_sglangs_aiter_backend_on_a_gfx1250_multiplies_a_decode_alone_in_fp8():
    m = Module("", "attention", (64, 8, 64), "fp8", act="fp8", upcast=True)
    m = dataclasses.replace(m, backends=("aiter", "aiter"))
    prefill = RequestShape(2048, 4096, False)
    decode = RequestShape(1, 4096, decode=True)
    for batch, fmt in (
        ((prefill,), "bf16"),
        ((prefill, decode), "bf16"),
        ((decode,), "fp8"),
    ):
        assert list(_work(m, BatchView(batch), 0, 0).flops_by_format) == [fmt]


def test_one_tp2_decode_layer_priced_by_hand():
    """A dense layer at Qwen3.8-27B's widths, its full-attention layer without
    the output gate: hidden 5120, intermediate 17408, 24 query heads and 4 KV
    heads of 256, all bf16. TP2 halves the heads and the intermediate; eight
    decode rows, each over 4096 tokens of context."""
    rows, hidden, inter, heads, kv_heads, dim = 8, 5120, 17408 // 2, 12, 2, 256
    qkv = (heads + 2 * kv_heads) * dim
    units = {
        "input_norm": elementwise(rows * hidden) + elementwise(hidden, writes=0),
        "qkv_proj": gemm(rows, qkv, hidden),
        "attention": attention([1] * rows, [4096] * rows, heads, dim, kv_heads),
        "o_proj": gemm(rows, hidden, heads * dim),
        "o_allreduce": allreduce(2, rows * hidden * 2),
        "post_norm": elementwise(rows * hidden) + elementwise(hidden, writes=0),
        "gate_up_proj": gemm(rows, 2 * inter, hidden),
        "silu_and_mul": elementwise(rows * inter, reads=2),
        "down_proj": gemm(rows, hidden, inter),
        "down_allreduce": allreduce(2, rows * hidden * 2),
    }

    def memory(nbytes):  # the curve's two points, time linear in bytes
        lo, hi = 4096 / 1.1e11, 4294967296 / 4.505e12
        return lo + (nbytes - 4096) * (hi - lo) / (4294967296 - 4096)

    # (flops, bytes, collective bytes per rank), counted by hand.
    hand = {
        "input_norm": (0, 40960 * 2 * 2 + 5120 * 2, 0),
        "qkv_proj": (2 * 8 * 4096 * 5120, (8 * 5120 + 5120 * 4096 + 8 * 4096) * 2, 0),
        "attention": (
            4 * 12 * 256 * 8 * 4096,
            8 * 2 * 12 * 256 * 2 + 8 * 4096 * 2 * 2 * 256 * 2,
            0,
        ),
        "o_proj": (2 * 8 * 5120 * 3072, (8 * 3072 + 3072 * 5120 + 8 * 5120) * 2, 0),
        "o_allreduce": (0, 0, 81920),
        "post_norm": (0, 40960 * 2 * 2 + 5120 * 2, 0),
        "gate_up_proj": (
            2 * 8 * 17408 * 5120,
            (8 * 5120 + 5120 * 17408 + 8 * 17408) * 2,
            0,
        ),
        "silu_and_mul": (0, 69632 * 3 * 2, 0),
        "down_proj": (2 * 8 * 5120 * 8704, (8 * 8704 + 8704 * 5120 + 8 * 5120) * 2, 0),
        "down_allreduce": (0, 0, 81920),
    }
    by_hand = {
        name: max(
            FLOOR,
            flops / BF16,
            memory(nbytes) if nbytes else 0,
            LATENCY + sent / LINK if sent else 0,
        )
        for name, (flops, nbytes, sent) in hand.items()
    }
    by_price = {name: price(work, SPEC) for name, work in units.items()}
    assert by_price == pytest.approx(by_hand, rel=1e-12)
    assert sum(by_price.values()) == pytest.approx(sum(by_hand.values()), rel=1e-12)


@pytest.mark.parametrize(
    "residual, dims, bytes_a_value",
    # A bf16 value read and one written; then the residual read and the sum written too;
    # then an fp8 output in place of the bf16 one.
    [(0, (16,), 4), (2, (16,), 8), (2, (16, 16), 7)],
)
def test_a_norm_that_adds_its_residual_reads_and_writes_it_beside_its_own(
    residual, dims, bytes_a_value
):
    m = Module("x", "norm", dims, residual=residual)
    step = BatchView((RequestShape(8, 8, False),))
    assert _work(m, step, 8, 8).bytes == 8 * 16 * bytes_a_value
