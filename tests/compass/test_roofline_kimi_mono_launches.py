# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode Kimi-K3 Mono serves, priced by the kernels Mono runs it in: the
layers and widths ATOM's binders fold, one launch a kernel, and every other
step as its modules price alone.

The build owns its process because the driverless declarations are
process-global.
"""

import base64
import collections
import dataclasses
import functools
import json
import pickle
import re

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v4 import _module
from test_run_modules_kimi_k3 import CONFIG, CONFIGURED, VISION

from compass.cost.shape import sum_tokens
from compass.cost.spec import MachineSpec
from compass.cost.work import Module, Work, _work, bounds
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import (
    StepRooflineBackend,
    _launch,
    _moe,
    _traffic,
)
from compass.pricing.roofline.step_roofline import _step as _split

#: The online fp8 quantization the MLA folds need, over the experts' own format.
SKIP = "lm_head model.embed_tokens *conv1d* *.experts* *routed_expert_* *vision* *mm_*"
#: The walk as built, with a fold off, with a seam of more blocks than K2 stages,
#: and where Mono's kernels do not import.
WALKS = """
import base64, dataclasses, os, pickle
from atom.models.kimi_k3.mono import folds
walks = {"folded": walk(tree)}
os.environ["ATOM_MONO_MLA_POST"] = "0"
walks["no post"] = walk(tree)
del os.environ["ATOM_MONO_MLA_POST"]
bind = folds.bind_mla_prep
folds.bind_mla_prep = lambda *a: dataclasses.replace(bind(*a), blocks=99)
walks["99 blocks"] = walk(tree)
sys.modules["atom.models.kimi_k3.mono.folds"] = None
walks["no import"] = walk(tree)
print(base64.b64encode(pickle.dumps(walks)).decode())
"""


@functools.cache
def _walks(
    dcp: int = 1,
    skip: str = SKIP,
    fused: bool = True,
    online: bool = True,
    layers: int = 4,
) -> dict:
    """Kimi-K3's first `layers` layers at TP8, KDA ones but the third, a full
    attention one, the first with a dense MLP, walked each way of `WALKS`, over
    `dcp` decode context-parallel ranks. Not `fused`: without the clamp its
    MLPs' fused activation quantizes with, and `o_proj` per block.
    Not `online`: without the online quantization."""
    linear = {**CONFIG["text_config"]["linear_attn_config"]}
    linear |= {"kda_layers": [1, 2, *range(4, layers + 1)], "full_attn_layers": [3]}
    text = {"num_hidden_layers": layers, "linear_attn_config": linear}
    text = {**CONFIG["text_config"], **text}
    if skip != SKIP:
        del text["quantization_config"]  # its experts' fp4 is no source for fp8
    config = {**CONFIG, "text_config": text}
    quant = {"global_quant_config": "ptpc_fp8", "exclude_layer": skip.split()}
    if not fused:
        text["activation_situ_linear_beta"] = None
        quant["layer_quant_config"] = {"*o_proj": "per_block_fp8"}
    script = mla.BUILD.replace(CONFIGURED, CONFIGURED + VISION)
    stated = f"online_quant_config={quant if online else None}, "
    stated += f"decode_context_parallel_size={dcp}, "
    # A DCP MLA layer asks the device's arch as it builds.
    declared = 'driverless.install(str(root), "gfx950")\n'
    script = script.replace(declared, declared + 'driverless._mla_arch_as("gfx950")\n')
    script = script.replace("dpa = dict(", f"dpa = dict({stated}")
    script = script[: script.index("walked = ")] + WALKS
    return pickle.loads(base64.b64decode(mla._printed(script, "tp8", config)))


def _walk(name: str) -> list:
    if name == "bf16":
        return _walks(online=False)["folded"]
    return _walks(8)["folded"] if name == "dcp8" else _walks()[name]


#: What K1 runs of a KDA layer, K2 of any, and the folds, or no kernel, of an MLA one,
#: the MoE block one name.
SEAM = {"input_layernorm", "self_attention_res_norm", "self_attention_res_proj"}
K1 = {"self_attn" + s for s in ("", ".conv", ".in_proj", ".f_b_proj", ".o_norm")} | SEAM
K1 |= {"self_attn.gather", "self_attn.images"}  # no work on a decode
K2 = {"self_attn.o_proj", "post_attention_layernorm", "mlp_res_norm", "mlp_res_proj"}
K2 |= {"block_sparse_moe"}
PREP = {f"self_attn.{s}" for s in ("fused_qkv_a_proj", "q_b_proj", "q_a_layernorm")}
PREP |= {"self_attn.kv_a_layernorm"} | SEAM
UP, GATE, ATTENTION = {"self_attn.kv_b_proj"}, {"self_attn.g_proj"}, {"self_attn.attn"}


def _of(layer: int, names: set) -> set:
    return {f"{layer}.{name}" for name in names}


@pytest.mark.parametrize(
    "walk,rows,prep,post,up,alone",
    [
        ("folded", 16, PREP, UP | GATE, set(), ATTENTION),
        ("folded", 17, set(), set(), set(), ATTENTION | PREP | UP | GATE),
        ("no post", 16, PREP, set(), UP, ATTENTION | GATE),
        ("99 blocks", 16, set(), GATE, UP, ATTENTION | PREP),
        ("dcp8", 1, set(), set(), set(), ATTENTION | PREP | UP | GATE),
    ],
)
def test_atoms_binders_place_each_module_in_its_kernel(
    walk, rows, prep, post, up, alone
):
    placed = collections.defaultdict(set)
    for m in _walk(walk):
        if m.layer > 0 or m.mono:
            kernel = next((name for most, name in m.mono if rows <= most), None)
            name = m.name.split("layers.")[1]
            placed[kernel].add(re.sub("(moe)\\..*", r"\1", name))
    # The sigmoid runs where `g_proj` folds into K2, else in a launch of its own.
    placed["mono_k2.2" if post else "mla_gate.2"].remove("2.self_attn.gate")
    placed = {kernel: names for kernel, names in placed.items() if names}
    assert placed == {
        "mono_k1.1": _of(1, K1),
        "mono_k2.1": _of(1, K2) | _of(2, prep),
        "mono_k2.2": _of(2, K2 | post),
        "mono_k1.3": _of(3, K1),
        "mono_k2.3": _of(3, K2),
        None: _of(2, alone),
    } | ({"mla_up.2": _of(2, up)} if up else {})


@pytest.mark.parametrize(
    "walk, norm, every",
    [
        ({}, set(), set()),
        ({"fused": False}, set(), {"o_proj", "down_proj"}),
        (
            {"skip": SKIP.replace("*routed_expert_*", "")},
            {"routed_expert_norm"},
            set(),
        ),
    ],
)
def test_a_kernel_ahead_quantizes_every_input_but_these(walk, norm, every):
    own, wrote = collections.defaultdict(set), collections.defaultdict(set)
    for m in _walks(**walk)["folded"]:
        name = m.name.rpartition(".")[2]
        if m.kind == "gemm" and m.quantized:
            own[m.layer].add(name)
        elif m.kind == "norm" and m.dims[1:] == m.dims[:1]:
            wrote[m.layer].add(name)
    # The shared experts and the routed ones, fp4 or fp8, read the MoE layers' bf16 rows.
    moe = {"gate_up_proj", "routed_expert_down_proj"} | every
    kda = {"f_b_proj"} | every
    norms = {"input_layernorm"} | norm
    # The MLA gate, unlike the KDA norm, quantizes per block for its `o_proj`.
    mla = moe - {"o_proj"}
    assert own == {0: kda, 1: kda | moe, 2: mla, 3: kda | moe}
    dense = {"input_layernorm", "post_attention_layernorm"}
    assert wrote == {0: dense, 1: norms, 2: norms | {"q_a_layernorm"}, 3: norms}


def _bare(walked) -> list:
    return [dataclasses.replace(m, mono=()) for m in walked]


def _machine():
    return MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))


def kernel_seconds(work: Work) -> float:
    """One kernel's price on its modules' summed `work`: one floor, and its
    all-reduces one more bound of it."""
    own = dataclasses.replace(work, launches=0, comm=())
    return max(_module(w, _machine()) for w in (own, Work(comm=work.comm)))


def _held(backend, step, tokens: int):
    """The target's modules on `step`, by the kernel that runs them, and how often."""
    split = _split(step, tokens)
    return backend._kernels(backend.mono, backend.shapes, split)[0].items()


def _step(*rows) -> BatchView:
    return BatchView(tuple(RequestShape(*r) for r in rows), produces_output=True)


def one_kernel(kernel: str, held: list, step) -> Work:
    """The summed work of `held` on `step`, a `head` one on a row a request, as the one
    `kernel` that runs them does it: without a floor, over its own traffic."""
    tokens, sampled, work = sum_tokens(step.requests), len(step.requests), Work()
    for m in held:
        moe = m.kind == "moe" and _moe(m, step, sampled if m.head else tokens)
        work += sum(moe, Work()) if moe else _work(m, step, tokens, sampled) or Work()
    own = _traffic(_launch(kernel, held), step, tokens, sampled) if held[1:] else 0
    return dataclasses.replace(work, launches=0, bytes=own or work.bytes)


def moves(walked, kernel: str, step, moved: float) -> None:
    """Of `walked`, what runs in `kernel` on `step` is priced to move `moved` bytes."""
    rows, held = sum_tokens(step.requests), []
    for m in walked:
        rows_of = rows * max(m.draft, 1)  # a drafted block for each request
        if kernel == next((name for most, name in m.mono if rows_of <= most), None):
            held.append(m)
    cost = StepRooflineBackend(_machine(), held).price(step)
    (term,) = [t for t in (*cost.terms, *cost.draft_terms) if "mono_" in t.name]
    memory = bounds(Work({}, moved), _machine())["memory"]
    assert term.by_bound["memory"] == pytest.approx(memory, rel=1e-9)


def reached(experts: int, top: int, rows: int) -> float:
    """The experts that `rows` tokens, each routed to `top`, reach."""
    return experts * (1 - (1 - top / experts) ** rows)


def expert(inter: int, hidden: int, pad: int = 0) -> float:
    """The bytes of an fp4 expert's three matrices and of a scale for each 32 values,
    the last matrix's `pad` longer a row."""
    return 3 * inter * hidden * (1 / 2 + 1 / 32) + pad * hidden


@pytest.mark.parametrize("rows", [1, 16])
def test_a_kernel_moves_its_weights_its_state_and_the_row_it_takes_and_hands_on(rows):
    """No row one of its modules writes for the next. K1 reads the last layer's output
    beside the residual, and K2 writes its own beside it. K2 runs the next layer's query
    fold too, and its attention another launch, which reads the KV. Each reads the blocks
    its residual attention mixes, once: the first layer's, and past layer 12 that one's.
    """
    walked, step, hidden = _walk("folded"), _step(*[(1, 1024, True)] * rows), 7168
    row = rows * hidden * 2
    in_proj, f_b, res, gates = 6288 * hidden, 1536 * 128, hidden * 2, 12 * 129 * 4
    state = rows * 12 * 128 * 128 * 4
    k1 = in_proj + f_b + res + gates + 2 * state + 4 * row
    o_proj, router, latent = hidden * 1536, 896 * hidden * 2, 2 * 3584 * hidden / 2
    k2 = o_proj + router + latent + 3 * 768 * hidden + res
    k2 += reached(896, 16, rows) * expert(384, 3584, pad=4)
    prep = 2112 * hidden + 2304 * 1536 + res
    moves(walked, "mono_k1.1", step, k1)
    moves(walked, "mono_k2.1", step, k2 + prep + 4 * row)
    moves(walked, "mono_k2.3", step, k2 + 4 * row)
    moves(_walks(layers=13)["folded"], "mono_k2.12", step, k2 + 5 * row)


@pytest.mark.parametrize(
    "tokens, graph, share",
    [
        (1, None, 1),
        (4095, None, 4095),
        (4096, None, 512),
        (4097, None, 513),
        (4096, 4096, 4096),
    ],
)
def test_a_residual_attention_reads_the_blocks_stored_before_it(tokens, graph, share):
    """Layers 0 and 12 each store a block, which their MLP's mix is the first to read.
    An MoE layer's mixes `share` rows, a rank's eighth of an eager step of 4096 tokens.
    """
    prompt = (RequestShape(tokens, tokens, False),)
    step = BatchView(prompt, produces_output=True, graph_tokens=graph)
    read = {(n, "self_attention_res_norm"): tokens for n in range(1, 13)}
    read |= {(n, "mlp_res_norm"): share for n in range(1, 12)}
    read |= {(0, "self_attention_res_norm"): 0, (0, "mlp_res_norm"): tokens}
    read |= {(12, "mlp_res_norm"): 2 * share, (-1, "output_attn_res_norm"): 2 * tokens}
    for m in _bare(_walks(layers=13)["folded"]):
        if (rows := read.pop((m.layer, m.name.rpartition(".")[2]), None)) is not None:
            # The norm's own row in and out, and the blocks, 7168 wide in bf16.
            moved = Work({}, (2 * tokens + rows) * 7168 * 2)
            price = StepRooflineBackend(_machine(), [m]).price(step).seconds
            assert price == pytest.approx(_module(moved, _machine())), m.name
        else:
            assert not m.mixed, m.name
    assert not read


@pytest.mark.parametrize("walk", ["folded", "dcp8"])
def test_a_decode_prices_each_kernel_as_one_launch_and_moves_no_work(walk):
    walked, step = _walk(walk), _step((1, 1024, True))
    backend = StepRooflineBackend(_machine(), walked)
    cost = backend.price(step)
    by_name = {t.name: t.seconds for t in cost.terms}
    ran, runs = collections.defaultdict(list), []
    for m in walked:
        # A refused fold's width is 0.
        if kernel := next((name for most, name in m.mono if most), None):
            m = dataclasses.replace(m, dims=m.mono_dims or m.dims, quantized=())
            ran[kernel].append(m)
        runs.append(m)

    for kernel in ("mono_k1", "mono_k2"):
        works = [one_kernel(k, own, step) for k, own in ran.items() if kernel in k]
        price = sum(map(kernel_seconds, works))
        assert by_name[f"roofline.{kernel}"] == pytest.approx(price)
        assert any(w.comm for w in works) == (kernel == "mono_k2")
    held = collections.Counter()
    for m, count in _held(backend, step, 1):
        for part in m.parts or [m]:
            held[part] += count
    opening = Module("", "launch")  # which every kernel of the step waits at, a floor
    assert held - StepRooflineBackend(_machine(), runs).shapes == {opening: 1}
    assert by_name["roofline.launch"] * 1e6 == pytest.approx(1.458, abs=0.001)
    bare = StepRooflineBackend(_machine(), _bare(walked)).price(step)
    assert cost.seconds < bare.seconds


@pytest.mark.parametrize(
    "walk,step,out",
    [
        ("folded", _step((32, 32, False)), 1),
        ("bf16", _step((32, 32, False)), 2),
        ("folded", _step(*[(1, 1024, True)] * 65), 1),
        ("folded", _step(*[(1, 1024, True)] * 17), 2),  # Mono's, past the fold
        ("dcp8", _step((1, 1024, True)), 2),
    ],
)
def test_the_mla_gate_is_a_launch_that_writes_what_o_proj_reads(walk, step, out):
    gate = [m for m in _walk(walk) if m.name.endswith(".self_attn.gate")]
    price = StepRooflineBackend(_machine(), gate).price(step).seconds
    # The output of 12 heads of 128 and its gate read in bf16, `out` bytes written.
    moved = sum(r.query_tokens for r in step.requests) * 1536 * (2 * 2 + out)
    assert price == pytest.approx(_module(Work({}, moved), _machine()))


@pytest.mark.parametrize(
    "walk,rows,read",
    [
        ("folded", 16, {6400: 1, 6288: 2, 2112: 1}),
        ("folded", 17, {6400: 1, 6288: 2, 2176: 1}),
        ("folded", 65, {6400: 3, 2176: 1}),
        ("99 blocks", 1, {6400: 1, 6288: 2, 2176: 1}),
        ("dcp8", 1, {6400: 1, 6288: 2, 2176: 1}),
        ("bf16", 1, {6284: 3, 2112: 1}),
    ],
)
def test_a_kernel_reads_a_projection_without_what_pads_its_own_launch(walk, rows, read):
    # The first layer, whose MLP is dense, runs no kernel.
    backend, held = StepRooflineBackend(_machine(), _walk(walk)), collections.Counter()
    step = _step(*[(1, 1024, True)] * rows)
    for m, count in _held(backend, step, rows):
        for part in m.parts or [m]:
            if part.dims and part.dims[0] in (6400, 6288, 6284, 2176, 2112):
                held[part.dims[0]] += count
    assert held == read


@pytest.mark.parametrize(
    "walk,step",
    [
        ("folded", _step(*[(8, 1024, True)] * 9)),
        ("folded", _step((4, 1024, True), (3, 1024, True))),
        ("folded", _step((32, 32, False))),
        ("folded", _step((1, 1024, False), (1, 1024, True))),
        ("folded", dataclasses.replace(_step(*[(4, 1024, True)] * 3), target_bs=4)),
        ("no import", _step((1, 1024, True))),
    ],
    ids=["72 rows", "uneven", "prefill", "mixed", "eager pad", "no import"],
)
def test_a_step_mono_does_not_run_prices_its_modules_alone(walk, step):
    walked = _walk(walk)
    cost = StepRooflineBackend(_machine(), walked).price(step)
    bare = StepRooflineBackend(_machine(), _bare(walked)).price(step)
    said = {"kernels do not import" in t.provenance.detail for t in cost.terms}

    assert [(t.name, t.seconds) for t in cost.terms] == [
        (t.name, t.seconds) for t in bare.terms
    ]
    assert said == {walk == "no import"}


def test_a_graph_with_a_pad_row_stays_in_mono():
    step = dataclasses.replace(_step(*[(4, 1024, True)] * 3), graph_rows=4)
    cost = StepRooflineBackend(_machine(), _walk("folded")).price(step)
    assert {"roofline.mono_k1", "roofline.mono_k2"} <= {t.name for t in cost.terms}
