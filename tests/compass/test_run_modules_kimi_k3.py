# SPDX-License-Identifier: MIT
"""Kimi-K3's meta build: every module classified, its KDA layer priced as
ATOM runs it, and a step priced by the step roofline alone, the KDA
recurrence by hand; at TP8 and TP4 each layer's attention and shared
experts' partial sums all-reduced wherever the layer reduces them, the
reduce an MoE layer's attention hands its decoder at TP8 by hand.

The build owns its process because the driverless declarations are
process-global.
"""

import collections
import functools
import json
import pathlib
from types import SimpleNamespace

import pytest
import test_backend_step_roofline_mla as mla
from test_backend_step_roofline_v4 import _module
from test_backend_step_roofline_v4 import machine as bound_by_memory

from compass.cost.spec import MachineSpec
from compass.cost.work import Work, allreduce, gemm
from compass.engines.atom.run.modules import _graph_copies
from compass.pricing import BatchView, RequestShape
from compass.pricing.roofline.step_roofline import StepRooflineBackend

#: The published Kimi-K3 config (`kimi_k3_config.json`).
CONFIG = json.loads(pathlib.Path(__file__).with_name("kimi_k3_config.json").read_text())
CONFIGURED = "set_current_atom_config(config)\n"
#: The vision tower's config, which ATOM reads through the checkpoint's own
#: configuration code, taken from config.json, as `test_pd_kda_slot.py` takes it.
VISION = """
from types import SimpleNamespace
raw = json.loads((root / "model" / "config.json").read_text())
config.multimodal_config = SimpleNamespace(
    vision_config=SimpleNamespace(**raw["vision_config"])
)
"""
ATTENTION = "language_model.model.layers.0.self_attn"


@functools.cache
def _k3(mode: str = "tp8", kda: tuple = (1,), more: str = "") -> tuple:
    """Kimi-K3 cut to its KDA layers `kda` (one-based) then a full attention
    one, built at `mode` with its vision tower: by default its first two
    layers, a KDA one with the dense MLP, then an MoE one. `more` is run on its
    config."""
    assert mla.BUILD.count(CONFIGURED) == 1
    built = mla.BUILD.replace(CONFIGURED, CONFIGURED + VISION + more)
    text, full = CONFIG["text_config"], len(kda) + 1
    cut = {"kda_layers": list(kda), "full_attn_layers": [full]}
    cut = {**text["linear_attn_config"], **cut}
    text = {**text, "num_hidden_layers": full, "linear_attn_config": cut}
    saved, mla.BUILD = mla.BUILD, built
    try:
        return mla._build(mode, {**CONFIG, "text_config": text})
    finally:
        mla.BUILD = saved


def test_every_module_is_classified_and_the_kda_layer_is_priced_as_atom_runs_it():
    walked = _k3()
    layer = {
        (m.name.removeprefix(ATTENTION), m.kind, m.dims, m.fmt, m.ranks)
        for m in walked
        if m.name.startswith(ATTENTION)
    }

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # 12 of the 96 heads of 128 a rank, the state in fp32: no speculative
    # decoding, so no ReplaySSM. One convolution over q, k and v; one
    # in-projection of q, k, v, the output gate, beta and the forget gate's
    # first factor; the norm over each token's 12 heads.
    assert layer == {
        ("", "kda", (12, 128, 0), "fp32", 1),
        (".conv", "conv", (3 * 1536,), "bf16", 1),
        # A prefill's gather for the tokens run again, and an image: state and window.
        (".gather", "kda_gather", (12, 128), "fp32", 1),
        (".images", "image_copy", (12 * 128 * 128 * 4 + 3 * 4608 * 2,), "bf16", 1),
        (".in_proj", "gemm", (4 * 1536 + 12 + 128, 7168), "bf16", 1),
        (".f_b_proj", "gemm", (1536, 128), "bf16", 1),
        (".o_norm", "gated_norm", (1536,), "bf16", 1),
        (".o_proj", "gemm", (7168, 1536), "bf16", 8),
    }
    # SiTU before the dense MLP's padded 4224 and the shared experts' 768, and the
    # MLA layer's output gate.
    acts = sorted(m.dims for m in walked if m.kind == "act")
    assert acts == [(768,), (1536,), (4224,)]
    tower = ("vision_tower", "mm_projector")
    assert not [m for m in walked if m.name.startswith(tower)]


def test_each_attention_residual_seam_is_priced_once():
    # A layer mixes before its attention and before its MLP, and the model
    # once at its output: a norm and a score of the mixed rows, and the norm
    # of the mix. The layer and its `AttnRes` both hold each of them.
    width = CONFIG["text_config"]["hidden_size"]
    seam = {("norm", (width,)): 2, ("gemm", (1, width)): 1}
    counted = collections.Counter(
        (m.layer, m.kind, m.dims) for m in _k3() if (m.kind, m.dims) in seam
    )

    assert counted == {
        (layer, *part): seams * n
        for layer, seams in ((0, 2), (1, 2), (-1, 1))
        for part, n in seam.items()
    }


def test_a_decode_step_prices_the_kda_recurrence_by_hand():
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, graph_rows=64)
    cost = StepRooflineBackend(machine, _k3()).price(step)
    by_name = {t.name: t.seconds for t in cost.terms}
    print(f"\n{by_name}")
    # 64 tokens read q, k, the gate and v at 12 x 128 and beta at 12, and
    # write o, in bf16; A_log and dt_bias once in fp32; each row reads its
    # 12 x 128 x 128 fp32 state and writes it back. Three products a token
    # and head.
    state = 12 * 128 * 128 * 4
    moved = 64 * 12 * (5 * 128 + 1) * 2 + 12 * 129 * 4 + 2 * 64 * state
    recurrence = Work({"bf16": 6 * 64 * 12 * 128 * 128}, moved)

    assert moved == 101_654_064
    assert by_name["roofline.kda"] == pytest.approx(_module(recurrence, machine))
    assert {"roofline.conv", "roofline.gated_norm", "roofline.act"} <= set(by_name)


def test_a_replaying_decode_moves_the_records_it_holds_and_the_states_it_stores(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", "1")
    (kda,) = [m for m in _k3.__wrapped__() if m.kind == "kda"]
    spec, rows = bound_by_memory(1e18), (RequestShape(4, 4096, True),) * 64
    # The tokens' q, k, gate, v, beta and o, the gate's weights and each row's
    # state read; each token's record, k and u in bf16 and g in fp32, written.
    state, record = 12 * 128 * 128 * 4, 12 * 128 * (2 * 2 + 4)
    moved = 256 * 12 * (5 * 128 + 1) * 2 + 12 * 129 * 4 + 64 * state + 256 * record
    for totals, more in (
        (None, 0),
        ((64 * 8, 0), 512 * record),
        ((64 * 12, 64), 768 * record + 64 * state),
    ):
        step = BatchView(rows, graph_rows=64, replayssm=totals)
        (term,) = StepRooflineBackend(spec, [kda]).price(step).terms
        assert term.seconds == pytest.approx(_module(Work({}, moved + more), spec))


#: The linears whose partial sums the layers reduce, by layer and name.
REDUCED = ("self_attn.o_proj", "mlp.down_proj", "shared_experts.down_proj")


def _reduces(walked) -> dict:
    """Each of `REDUCED`'s linears' all-reduce group, by layer and name."""
    return {
        (m.layer, m.name.split(f"layers.{m.layer}.", 1)[1]): m.ranks
        for m in walked
        if m.name.endswith(REDUCED)
    }


@pytest.mark.parametrize("tp", [8, 4])
def test_each_layer_all_reduces_its_attention_and_shared_experts_output(tp):
    walked = _k3(f"tp{tp}", kda=(1, 2))

    assert not [m.name for m in walked if m.kind == "unclassified"]
    # The KDA layer with the dense MLP reduces its attention output in
    # `o_proj` and its MLP's in `down_proj`. At TP8 an MoE layer, KDA or MLA,
    # hands its attention's partial sum to `kimi_k3_post_attention_forward`,
    # which all-reduces it; at TP4 `o_proj` reduces it itself. The latent
    # MoE's shared experts' partial sum is all-reduced after them at either.
    moe = {"self_attn.o_proj": tp, "block_sparse_moe.shared_experts.down_proj": tp}
    assert _reduces(walked) == {
        (0, "self_attn.o_proj"): tp,
        (0, "mlp.down_proj"): tp,
    } | {(layer, name): r for layer in (1, 2) for name, r in moe.items()}


#: A decode that replays a token graph.
HYBRID = """
from atom.config import CUDAGraphMode
config.compilation_config.cudagraph_mode = CUDAGraphMode.TR_HYBRID
"""


@pytest.mark.parametrize("tp,copied", [(8, (0,)), (4, (0, 1))])
def test_a_decodes_token_graph_copies_what_a_kda_layers_own_reduce_returns(tp, copied):
    # Layer 2's MLA projects past its region, and at TP8 an MoE layer's reduce is.
    walked = _k3(f"tp{tp}", (1, 2), HYBRID)
    assert [(m.name, m.dims) for m in walked if m.kind == "graph_copy"] == [
        (ATTENTION.replace(".0.", f".{n}.") + ".copy", (7168, 7168)) for n in copied
    ]
    full = _k3(f"tp{tp}", (1, 2))
    assert full == tuple(m for m in walked if m.kind != "graph_copy")


@pytest.mark.parametrize(
    "quant,reduces,padded,copies",
    [
        *(("No", False, False, 0), ("per_Token", False, False, 0)),
        *(("per_Tensor", False, False, 0), ("per_1x32", False, False, 1)),
        *(("No", True, False, 1), ("per_Token", False, True, 1)),
    ],
)
def test_a_projection_whose_gemm_takes_no_destination_is_copied(
    quant, reduces, padded, copies
):
    o = SimpleNamespace(output_size=8, tp_size=2, supports_out=lambda: quant == "No")
    o.reduce_results, o.is_output_padded = reduces, padded
    o.quant_type = SimpleNamespace(name=quant)
    attn = SimpleNamespace(impl=SimpleNamespace(o_proj=o))
    tree = SimpleNamespace(named_modules=lambda: [("attn", attn)])
    assert len(_graph_copies(tree, [])) == copies


def test_a_decode_step_prices_the_handed_off_reduce_by_hand():
    machine = MachineSpec.from_mapping(json.loads(mla.MI355X.read_text()))
    step = BatchView((RequestShape(1, 4096, True),) * 64, graph_rows=64)
    (o_proj,) = [m for m in _k3() if m.name.endswith("layers.1.self_attn.o_proj")]
    priced = StepRooflineBackend(machine, [o_proj]).price(step).terms
    # The MLA layer's 12 heads of 128 projected to 7168, then the 64 rows'
    # 7168 bf16 elements all-reduced over TP8.
    work = gemm(64, 7168, 12 * 128) + allreduce(8, 64 * 7168 * 2)

    assert [t.seconds for t in priced] == [pytest.approx(_module(work, machine))]
