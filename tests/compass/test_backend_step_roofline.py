# SPDX-License-Identifier: MIT
"""The step roofline, one roofline per module summed, and the step-level
fallback to it: a step the law cannot price is priced by the roofline.

A module costs `max(t0, F/peak, M/BW(M))` plus the collective it joins, or
the collective inside that max when it is fused. The answer is declared when
an input a module read for its winning bound is stated, naming each such
input, and carries what the law declined. Steps reach the backends through
the runner's own `dummy_execution`, and the backends reach the runner through
`run.runner` from a run file's `step_linear`, `step_roofline` and `padding`
keys.
"""

import copy
import dataclasses

import pytest
import torch
from test_backend_step_linear import IN_HULL, _installed, backend, graphed, law, view
from test_memory_readings import DOCUMENT

from compass.cost.shape import Logprobs
from compass.cost.spec import MachineSpec
from compass.cost.work import Work, attention, bounds, elementwise, gemm
from compass.engines.atom.run.modules import walk
from compass.pricing import (
    BatchView,
    CostRefused,
    CostTerm,
    Granularity,
    Method,
    Provenance,
    ProvenanceMix,
    Refusal,
    RequestShape,
    StepCost,
    StepLinearBackend,
)
from compass.pricing.roofline.step_roofline import (
    Module,
    StepFallbackBackend,
    StepRooflineBackend,
)

ROOFLINE = copy.deepcopy(DOCUMENT)
ROOFLINE["device"]["kernel_floor_s"] = 2e-6
ROOFLINE["device"]["memory"]["bandwidth_curve"] = [[4096, 1.1e11], [2**32, 6.8e12]]
MACHINE = MachineSpec.from_mapping(ROOFLINE)
#: A stack of one kind, so the roofline answers in one term.
STACK = [Module(f"layers.{i}.proj", "gemm", (4096, 4096)) for i in range(8)]
#: One TP2 dense layer: a row-parallel GEMM that reduces, a norm that fuses
#: the all-reduce, and attention.
LAYER = [
    Module("o_proj", "gemm", (4096, 2048), ranks=2),
    Module("norm", "norm", (4096,), ranks=2, fused=True),
    Module("attn", "attention", (16, 4, 128)),
]


def _named(path, **attrs):
    """A module of the class at `path`, with `attrs`."""
    where, _, name = path.rpartition(".")
    module = type(name, (torch.nn.Module,), {"__module__": where})()
    vars(module).update(attrs)
    return module


def roofline():
    return StepRooflineBackend(MACHINE, STACK)


def fallback():
    return StepFallbackBackend(backend(), roofline())


def _module(work, fused=False):
    """One module's price by hand from its bounds."""
    b = bounds(work, MACHINE)
    kernel = max(b["floor"], b["compute"], b["memory"])
    return max(kernel, b["comm"]) if fused else kernel + b["comm"]


def test_output_logprobs_are_the_samplers_kernels_over_the_whole_vocabulary():
    head = Module("lm_head", "lm_head", (10**7, 64), ranks=2)
    priced = StepRooflineBackend(MACHINE, [*STACK, head])
    vocab = 2 * 10**7
    rows = (RequestShape(1, 900, True),) * 3

    def step(passes, top=0):
        asked = Logprobs(3, passes, top)
        return priced.price(BatchView(rows, logprobs=asked))

    def kernel(moved):
        return _module(Work({}, 3 * moved))

    none = priced.price(BatchView(rows))
    assert "roofline.logprobs" not in {t.name for t in none.terms}
    # `vocab` values a row over both ranks' slices, enough to pass the kernel floor: one
    # kernel reads them, one reads and writes them.
    passes = (("bf16", 1, 0), ("fp32", 1, 1))
    kernels = kernel(vocab * 2) + kernel(2 * vocab * 4)
    # A top-k reads the last kernel's values, and writes each it takes and its id.
    for top, taken in ((0, 0), (5, 5), (-1, vocab), (3 * vocab, vocab)):
        topk = kernel(vocab * 4 + taken * (4 + 8)) if taken else 0.0
        asked = step(passes, top)
        [term] = [t for t in asked.terms if t.name == "roofline.logprobs"]
        assert term.seconds == pytest.approx(kernels + topk)
        assert asked.seconds == pytest.approx(none.seconds + term.seconds)
    # A rank with no LM head, such as a pipeline's first, samples nothing.
    view = BatchView(rows, logprobs=Logprobs(3, passes, 5))
    assert roofline().price(view) == roofline().price(BatchView(rows))


def test_a_step_is_one_roofline_per_module_summed_with_its_collective():
    rows = [(1, 900, True), (1, 300, True)]
    cost = StepRooflineBackend(MACHINE, LAYER).price(view(*rows))
    by_name = {t.name: t.seconds for t in cost.terms}
    # The all-reduce each rank joins: 2 (N-1)/N of 2 rows of 4096 bf16.
    sent = 2 * 4096 * 2
    comm = 2e-6 + sent / (1.0e12 * 0.80)

    assert by_name["roofline.gemm"] == _module(gemm(2, 4096, 2048)) + comm
    assert by_name["roofline.norm"] == max(_module(elementwise(2 * 4096)), comm)
    assert by_name["roofline.attention"] == _module(
        attention([1, 1], [900, 300], 16, 128, 4)
    )
    assert cost.seconds == sum(by_name.values())
    assert roofline().granularity is Granularity.STEP


@pytest.mark.parametrize("n", [8, 8192], ids=["launch-bound", "memory-bound"])
def test_a_gemm_quantizing_its_input_adds_a_launch_and_reads_it_once_in_bf16(n):
    proj = Module("proj", "gemm", (512, 1024, 4), "fp8", act="fp8", quantized=(0, 0, 0))
    (term,) = StepRooflineBackend(MACHINE, [proj]).price(view((n, n, False))).terms

    # The weights at a byte, and the input and the output at two each: two bytes a value
    # of the input less than its fp8 copy written and read back too.
    moved = 512 * 1024 + n * 4 * (1024 + 512) * 2
    kernel = Work({"fp8": 2 * n * 4 * 512 * 1024}, moved)
    copied = gemm(n * 4, 512, 1024, "fp8", "fp8").bytes + 3 * n * 4 * 1024
    assert copied - kernel.bytes == 2 * n * 4 * 1024
    assert term.seconds == pytest.approx(_module(kernel + Work({}, 0, launches=1)))


RMS, GEMMA = "RMSNorm", "GemmaRMSNorm"


def _attention_layer(monkeypatch, norm, handed, triton, cache="bf16"):
    """A layer's attention with `norm`s, which its impl holds too where `handed`."""
    config = _named("Config", speculative_config=None)
    monkeypatch.setattr("atom.config._current_atom_config", config)
    # What the walk asks of an fp8 cache's impl: which kernels it dispatches.
    asked = ("_dispatch_decode", "dispatch_backend", "_can_use_fp8_prefill_attention")
    asked += ("paged_attention_unified", "prefill_attention")
    tree, heads = torch.nn.Module(), {"num_kv_heads": 4, "head_dim": 128}
    heads["kv_cache_dtype"] = cache
    tree.rotary_emb = _named("aiter.rotary_embedding.RotaryEmbedding", rotary_dim=128)
    for name in ("q_norm", "k_norm"):
        module = _named(f"atom.model_ops.layernorm.{norm}", weight=torch.empty(128))
        setattr(tree, name, module)
    held = [tree.q_norm, tree.k_norm] if handed else [None, None]
    norms = dict(zip(("q_norm", "k_norm"), held), rotary_emb=tree.rotary_emb)
    path = "atom.model_ops.attention_mha.PagedAttentionImpl"
    norms.update(dict.fromkeys(asked, lambda *_: False), use_triton_attn=triton)
    impl = _named(path, **norms, **heads)
    path = "atom.model_ops.paged_attention.Attention"
    tree.attn = _named(path, num_heads=16, use_mla=False, impl=impl, **heads)
    return tree


def _around_attention(tree, n):
    """The seconds a kind of a prefill of `n` tokens of `tree`, its attention's aside."""
    terms = StepRooflineBackend(MACHINE, walk(tree)).price(view((n, n, False))).terms
    return {
        t.name.partition(".")[2]: t.seconds
        for t in terms
        if t.name != "roofline.attention"
    }


@pytest.mark.parametrize(("cache", "stored"), [("bf16", 2), ("fp8", 1)])
@pytest.mark.parametrize(
    ("handed", "triton"), [(False, False), (False, True), (True, False)]
)
def test_a_rotary_embeddings_kernel_moves_the_bytes_of_every_module_it_runs(
    cache, stored, handed, triton, monkeypatch
):
    n = 2**16  # enough for each kernel to pass the kernel floor
    tree = _attention_layer(monkeypatch, RMS, handed, triton, cache)
    one, write = n * 128 * 4, n * 2 * 4 * 128 * (2 + stored)
    if handed:
        want = {"rotary": _module(Work({}, 3 * one + write))}
    else:
        want = {"norm": 2 * _module(Work({}, one))}
        want["rotary"] = _module(Work({}, one + triton * write))
        if not triton:
            want["kv_write"] = _module(Work({}, write))
    assert _around_attention(tree, n) == pytest.approx(want)


@pytest.mark.parametrize(
    ("norm", "handed", "triton", "most", "n", "launches"),
    [
        (RMS, True, False, 8, 9, 1),
        (GEMMA, True, False, 8, 8, 1),
        (GEMMA, True, False, 8, 9, 3),
        (GEMMA, True, False, 0, 1, 3),
        (GEMMA, True, True, 8, 9, 1),
    ],
)
def test_a_layers_norms_rotation_and_kv_write_are_the_launches_its_impl_runs(
    norm, handed, triton, most, n, launches, monkeypatch
):
    monkeypatch.setenv("ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS", str(most))
    tree = _attention_layer(monkeypatch, norm, handed, triton)
    floor = MACHINE.value("device.kernel_floor_s")
    seconds = sum(_around_attention(tree, n).values())
    assert seconds == pytest.approx(launches * floor)


def test_modules_of_one_shape_are_counted_once_and_priced_by_their_count():
    (term,) = roofline().price(view((8192, 8192, False))).terms

    assert term.seconds == pytest.approx(8 * _module(gemm(8192, 4096, 4096)))


@pytest.mark.parametrize("padded,tokens", [(True, 8), (False, 3)])
def test_a_graph_step_prices_the_rows_it_pads_to_unless_padding_is_none(padded, tokens):
    rows = [(1, 900, True)] * 3
    backend = StepRooflineBackend(MACHINE, LAYER, padded=padded)
    by_name = {t.name: t.seconds for t in backend.price(view(*rows, rung=8)).terms}
    comm = 2e-6 + 2 * tokens * 4096 / (1.0e12 * 0.80)

    assert by_name["roofline.gemm"] == _module(gemm(tokens, 4096, 2048)) + comm
    assert by_name["roofline.attention"] == _module(
        attention([1] * 3, [900] * 3, 16, 128, 4)
    )


@pytest.mark.parametrize(
    "rows,produces,sampled",
    [
        ([(512, 512, False), (8, 1000, False), (1, 40, True)], True, 3),
        ([(2, 40, True), (2, 90, True)], None, 4),
        ([(512, 512, False)], False, 0),
    ],
    ids=["mixed", "two-token-decode", "middle-chunk"],
)
def test_the_lm_head_runs_on_each_prefill_rows_last_token_and_each_decode_token(
    rows, produces, sampled
):
    head = STACK[:1] + [Module("lm_head", "lm_head", (1000, 64), ranks=2)]
    view = BatchView(tuple(RequestShape(*r) for r in rows), produces_output=produces)
    terms = StepRooflineBackend(MACHINE, head).price(view).terms
    gathered = sampled * 1000 * 2 * 2
    comm = 2e-6 + gathered / 2 / (1.0e12 * 0.80)
    priced = [_module(gemm(sampled, 1000, 64)) + comm] if sampled else []

    assert [t.seconds for t in terms if t.name == "roofline.lm_head"] == priced


@pytest.mark.parametrize("padded,rows", [(True, 8), (False, 4)])
def test_a_decode_graphs_lm_head_runs_on_its_pad_rows_unless_padding_is_none(
    padded, rows
):
    """The runner hands the LM head a graph's `running_tokens`, its pad rows
    included; `ParallelLMHead.forward` cuts a prefill alone."""
    head = [Module("lm_head", "lm_head", (1000, 64), ranks=2)]
    # Two decode rows of 2 tokens in a rung-4 graph: 2 pad rows of 2.
    step = view((2, 40, True), (2, 90, True), rung=4)
    backend = StepRooflineBackend(MACHINE, head, padded=padded)
    (term,) = backend.price(step).terms
    # Each rank's logits shard of 1000 bf16 a row, gathered over the 2 ranks.
    comm = 2e-6 + rows * 1000 * 2 * 2 / 2 / (1.0e12 * 0.80)

    assert term.seconds == _module(gemm(rows, 1000, 64)) + comm


def _sharded(rows, exchanged=250):
    """A data-parallel group of 4's sharded LM head by hand on `rows`
    gathered rows: a quarter of the 1000-row vocabulary over them, then the
    rows of 64 gathered and the logits exchanged at `exchanged` a row, in
    bf16, each collective one hop and 3/4 of its bytes over 3 links."""
    sent = 3 / 4 * rows * (64 + exchanged) * 2
    return _module(gemm(rows, 250, 64)) + 2 * 2e-6 + sent / (3 * 1.0e12 * 0.80)


DECODE = ((1, 40, True), (1, 90, True))


@pytest.mark.parametrize(
    "dims,padded,step,price",
    [
        ((250,), True, view(*DECODE, rung=4), lambda: _sharded(16)),
        (
            (250,),
            True,
            view((3, 40, True), (3, 90, True), rung=4),
            lambda: _sharded(48),
        ),
        ((250,), False, view(*DECODE, rung=4), lambda: _sharded(8)),
        ((1000,), True, view(*DECODE, rung=4), lambda: _sharded(16, 1000)),
        (
            (250,),
            True,
            BatchView(tuple(RequestShape(*r) for r in DECODE), group_prefills=True),
            lambda: _module(gemm(2, 1000, 64)),
        ),
        ((250,), True, view((512, 512, False)), lambda: _module(gemm(1, 1000, 64))),
        (
            (250,),
            True,
            BatchView((RequestShape(512, 512, False),), produces_output=False),
            lambda: None,
        ),
    ],
    ids=[
        "decode",
        "verify",
        "padding-none",
        "allgather",
        "beside-a-prefilling-peer",
        "prefill",
        "middle-chunk",
    ],
)
def test_a_tp1_lm_head_its_data_parallel_group_shards_runs_sharded_on_its_decodes(
    dims, padded, step, price
):
    """`ParallelLMHead._can_use_dp_sharded_head`: on a decode every rank of
    the group runs, a verify's too, the group's rows gathered (4 ranks of a
    rung-4 graph's rows, or of the real rows under ``padding: none``), a
    quarter of the vocabulary over them and the logits exchanged all-to-all,
    or all-gathered under `ATOM_DP_LM_HEAD_MODE` allgather; beside a
    prefilling peer, and on a prefill, the whole vocabulary on this rank's
    rows; on a middle chunk none."""
    head = Module("lm_head", "lm_head", (1000, 64, 4, *dims))
    backend = StepRooflineBackend(MACHINE, STACK[:1] + [head], padded=padded)
    terms = {t.name: t.seconds for t in backend.price(step).terms}
    expected = price()

    assert terms.get("roofline.lm_head") == (
        expected and pytest.approx(expected, rel=1e-12)
    )


@pytest.mark.parametrize("bf16", [2.5e15, 1e9], ids=["memory-bound", "compute-bound"])
def test_linear_attention_and_act_on_a_padded_two_token_decode_step_by_hand(bf16):
    document = copy.deepcopy(ROOFLINE)
    document["device"]["kernel_floor_s"] = 1e-12
    document["device"]["memory"]["bandwidth_curve"] = [[1, 1e12], [2**40, 1e12]]
    document["device"]["compute"]["bf16_flops"] = bf16
    modules = [
        Module("gdn", "linear_attention", (4, 2, 8, 16)),
        Module("act", "act", (64,)),
    ]
    # A fresh prefill row, and two two-token decode rows in a rung-4 graph.
    step = view((5, 5, False), (2, 50, True), (2, 90, True), rung=4)
    backend = StepRooflineBackend(MachineSpec.from_mapping(document), modules)
    by_name = {t.name: t.seconds for t in backend.price(step).terms}
    # 9 real tokens read q and k (2 heads of 8), v (4 heads of 16), gate and
    # beta (4 heads) and write o (4 heads of 16); the 3 rows write their 4x8x16
    # state and the 2 with history read it; two products a token and head.
    moved = 9 * (2 * 2 * 8 + 2 * 4 * 16 + 2 * 4) * 2 + (3 + 2) * 4 * 8 * 16 * 2
    flops = 9 * 4 * 2 * (2 * 8 * 16)
    # 9 real tokens and 2 pad rows of 2: two 64-wide inputs read, one written.
    act = (9 + 2 * 2) * 64 * 3 * 2

    assert by_name["roofline.linear_attention"] == pytest.approx(
        max(moved / 1e12, flops / (bf16 * 0.70))
    )
    assert by_name["roofline.act"] == pytest.approx(act / 1e12)


#: 4 heads over 2 KV heads of 8, a window of 16: a fresh 40-token prefill, an
#: 8-token chunk at context 100, a 2-token verify at context 50 and a decode
#: at context 10.
WINDOW_ROWS = [(40, 40, False), (8, 100, False), (2, 50, True), (1, 10, True)]


@pytest.mark.parametrize("bf16", [2.5e15, 1e9], ids=["memory-bound", "compute-bound"])
@pytest.mark.parametrize(
    "whole,keys", [(1, 40 + 100 + 16 + 10), (0, 40 + 23 + 17 + 10)]
)
def test_a_windowed_attention_layer_prices_its_window_by_hand(bf16, whole, keys):
    document = copy.deepcopy(ROOFLINE)
    document["device"]["kernel_floor_s"] = 1e-12
    document["device"]["memory"]["bandwidth_curve"] = [[1, 1e12], [2**40, 1e12]]
    document["device"]["compute"]["bf16_flops"] = bf16
    machine = MachineSpec.from_mapping(document)
    windowed = Module("swa", "attention", (4, 2, 8, 16, whole))
    terms = StepRooflineBackend(machine, [windowed]).price(view(*WINDOW_ROWS)).terms
    # Each query scores min(position, 16) keys: 1 + .. + 16 and 24 more 16s,
    # 8 queries past 16, the verify's two 16s and the decode's 10.
    pairs = (16 * 17 // 2 + 24 * 16) + 8 * 16 + 2 * 16 + 10
    flops = 4 * 4 * 8 * pairs
    # 51 queries read and written at 4 heads of 8; the keys and values each
    # request reads: a prefill's whole context and a decode's last 16, or,
    # under unified attention, the span its first query's window opens: the
    # chunk's 8 + 16 - 1 and the verify's 2 + 16 - 1.
    moved = 51 * 2 * 4 * 8 * 2 + keys * 2 * 2 * 8 * 2

    assert pairs == 690
    assert [t.seconds for t in terms] == [
        pytest.approx(max(moved / 1e12, flops / (bf16 * 0.70)))
    ]
    # A window no context outgrows prices as the layer without one.
    wide = dataclasses.replace(windowed, dims=(4, 2, 8, 100, whole))
    dense = Module("full", "attention", (4, 2, 8))
    priced = [
        StepRooflineBackend(machine, [m]).price(view(*WINDOW_ROWS)).seconds
        for m in (wide, dense)
    ]
    assert priced[0] == pytest.approx(priced[1], rel=1e-12)


def test_an_unclassified_module_refuses_every_step_by_name():
    tree = torch.nn.Sequential(
        torch.nn.Linear(16, 32, dtype=torch.bfloat16, device="meta"),
        torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Dropout()),
    )
    modules = walk(tree)

    assert [(m.kind, m.dims) for m in modules] == [
        ("gemm", (32, 16)),
        ("unclassified", ()),
    ]
    with pytest.raises(CostRefused, match=r"unclassified modules: Dropout at 1\.0\)$"):
        StepRooflineBackend(MACHINE, modules).price(view((1, 9, True)))


def test_a_spec_field_a_module_reads_and_the_spec_lacks_refuses_naming_it():
    document = copy.deepcopy(ROOFLINE)
    del document["device"]["kernel_floor_s"]
    lacking = StepRooflineBackend(MachineSpec.from_mapping(document), STACK)

    with pytest.raises(CostRefused, match="gemm reads device.kernel_floor_s, which"):
        lacking.price(view((1, 9, True)))


@pytest.mark.parametrize(
    "module",
    [
        Module("o_proj", "gemm", (64, 8), ranks=16),
        Module("lm_head", "lm_head", (1024, 64, 16, 64)),
    ],
    ids=["tp", "data-parallel-head"],
)
def test_a_collective_wider_than_the_scale_up_domain_refuses_naming_it(module):
    wide = StepRooflineBackend(MACHINE, [module])

    with pytest.raises(CostRefused, match="over 16 ranks leaves the scale-up domain"):
        wide.price(view((1, 9, True)))


def _spec(origin, origins=None):
    document = copy.deepcopy(ROOFLINE)
    document["provenance"]["origin"] = origin
    if origins is not None:
        document["provenance"]["origins"] = origins
    return MachineSpec.from_mapping(document)


#: The fields a memory-bound decode step's GEMMs read for their bound.
MEMORY = ("device.memory.bandwidth_curve",)
#: And a compute-bound prefill's.
COMPUTE = ("device.compute.bf16_flops", "device.compute.derate.bf16")


@pytest.mark.parametrize(
    "batch,reads",
    [(view((1, 900, True)), MEMORY), (view((8192, 8192, False)), COMPUTE)],
    ids=["memory", "compute"],
)
@pytest.mark.parametrize(
    "spec,named",
    [
        (_spec("datasheet"), ()),
        (_spec("probed"), ()),
        (_spec("assumed"), MEMORY + COMPUTE),
        *[
            (
                _spec(
                    "mixed",
                    {p: {"origin": "datasheet"} for p in MEMORY + COMPUTE}
                    | {"device.kernel_floor_s": {"origin": "datasheet"}}
                    | {path: {"origin": "assumed"}},
                ),
                (path,),
            )
            for path in MEMORY + COMPUTE
        ],
    ],
    ids=["datasheet", "probed", "assumed"] + [f"{p}-assumed" for p in MEMORY + COMPUTE],
)
def test_a_term_is_declared_iff_a_field_its_winning_bound_reads_is_stated(
    spec, named, batch, reads
):
    (term,) = StepRooflineBackend(spec, STACK).price(batch).terms
    note = term.provenance.note
    stated = [p for p in reads if p in named]

    assert term.provenance.method is (Method.DECLARED if stated else Method.ANALYTICAL)
    assert [p for p in MEMORY + COMPUTE if p in note] == stated


@pytest.mark.parametrize("batch", IN_HULL, ids=range(len(IN_HULL)))
def test_a_step_the_law_prices_is_the_laws_answer(batch):
    assert fallback().price(batch) == backend().price(batch)
    assert fallback().granularity is Granularity.STEP


@pytest.mark.parametrize(
    "batch",
    [view((1, 10, True), rung=4), view((8, 8, False), (1, 10, True))],
    ids=["no-rung", "mixed"],
)
def test_a_step_the_law_refuses_is_priced_by_the_roofline_naming_what_declined(batch):
    with pytest.raises(CostRefused) as refused:
        backend().price(batch)
    cost = fallback().price(batch)
    mix = ProvenanceMix()
    mix.record(cost)

    assert cost.seconds == roofline().price(batch).seconds
    assert cost.refusals == refused.value.declined
    assert mix.seconds_by_method() == {(Method.DECLARED, False): cost.seconds}


def test_a_fallback_across_granularities_is_refused():
    class OpLevel(StepLinearBackend):
        @property
        def granularity(self):
            return Granularity.OP

    with pytest.raises(ValueError, match="inside one granularity"):
        StepFallbackBackend(OpLevel(backend().law), roofline())


#: What `Declines` states for every step.
DECLINED = (Refusal("first", "declines every step"),)


class Declines(StepLinearBackend):
    """A first backend that declines every step."""

    def price(self, batch_view):
        raise CostRefused(batch_view, DECLINED)


class PricesNothing(StepRooflineBackend):
    """A roofline stand-in pricing every part of a step at 0 s."""

    def price(self, batch_view):
        p = Provenance(Method.ANALYTICAL, "stand-in")
        return StepCost(
            (CostTerm("roofline.t", 0.0, p),),
            draft_terms=(CostTerm("roofline.markov", 0.0, p),),
        )


def test_a_declined_step_states_its_decline_on_the_terms_that_carry_seconds():
    """The step roofline prices a drafter's kind at 0 s on a step it runs
    nothing on, a middle prefill chunk, which samples nothing. A declined such
    step is the roofline's, fallen back, the decline stated on each term that
    carries seconds and the 0-second part keeping the roofline's provenance: a
    decline stated there reads as a refusal priced at nothing, which ended a
    DSpark MiniMax-M3.1 run's engine (#4934)."""
    drafted = [
        Module("layers.0.proj", "gemm", (4096, 4096)),
        Module("draft.markov", "markov", (1024, 64, 8), draft=8),
    ]
    floor = StepRooflineBackend(MACHINE, drafted)
    middle = BatchView((RequestShape(512, 512, False),), produces_output=False)
    cost = floor.price(middle)
    assert [t.seconds for t in cost.draft_terms] == [0.0]

    priced = StepFallbackBackend(Declines(backend().law), floor).price(middle)

    assert priced.seconds == cost.seconds and priced.fell_back
    assert [t.refusals for t in priced.terms] == [DECLINED] * len(cost.terms)
    assert [t.refusals for t in priced.draft_terms] == [()]


def test_a_declined_step_the_roofline_prices_at_nothing_still_raises():
    """A step whose every term is 0 s keeps the decline on each, which
    `CostTerm` refuses: a fallback priced at nothing would drop the step from
    the schedule while reporting it priced."""
    fallback = StepFallbackBackend(
        Declines(backend().law), PricesNothing(MACHINE, STACK)
    )

    with pytest.raises(ValueError, match="a refusal was priced at 0.0 s"):
        fallback.price(view((1, 10, True), rung=4))


def test_a_runner_whose_law_lacks_its_rung_prices_the_step_by_the_roofline():
    priced = graphed(fallback()).dummy_execution().predicted_s

    assert priced == roofline().price(view((1, 1, True), rung=1)).seconds


@pytest.mark.parametrize("padding,padded", [({}, True), ({"padding": "none"}, False)])
def test_a_run_file_step_roofline_puts_the_roofline_under_the_law(
    monkeypatch, tmp_path, padding, padded
):
    installed = _installed(
        monkeypatch, tmp_path, step_linear=law(), step_roofline=True, **padding
    )

    assert isinstance(installed, StepFallbackBackend)
    assert isinstance(installed.first, StepLinearBackend)
    assert installed.roofline.padded is padded


def test_a_run_file_padding_other_than_none_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="padding is 'executed!'; it is none"):
        _installed(
            monkeypatch,
            tmp_path,
            step_linear=law(),
            step_roofline=True,
            padding="executed!",
        )


def test_a_run_file_step_roofline_false_leaves_the_law_alone(monkeypatch, tmp_path):
    installed = _installed(
        monkeypatch, tmp_path, step_linear=law(), step_roofline=False
    )

    assert isinstance(installed, StepLinearBackend)


@pytest.mark.parametrize("value", [0.004, 1, "true", None])
def test_a_run_file_step_roofline_that_is_not_a_bool_is_refused(
    monkeypatch, tmp_path, value
):
    with pytest.raises(TypeError, match=f"step_roofline is {value!r}"):
        _installed(monkeypatch, tmp_path, step_linear=law(), step_roofline=value)


def test_a_run_file_roofline_floor_is_refused_naming_step_roofline(
    monkeypatch, tmp_path
):
    with pytest.raises(
        ValueError, match=r"renamed: roofline_floor_s \(now step_roofline\)"
    ):
        _installed(monkeypatch, tmp_path, step_linear=law(), roofline_floor_s=0.004)
